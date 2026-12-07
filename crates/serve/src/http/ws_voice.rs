#![forbid(unsafe_code)]
//! Lowatt `HaruBackend`-compatible WebSocket voice seam (`/ws`).
//!
//! Wire protocol matches `Lowatt/crates/lowatt-voice/src/haru.rs`:
//! - Inbound JSON frames: `session.start`, `say`, `context_cue`, `barge_in`, `approval_state`.
//! - Inbound binary frames: `24 kHz` mono Int16 LE PCM audio bytes.
//! - Outbound JSON frames: `user.partial`, `user.final`, `assistant.transcript`, `state`, `barge_in`.
//! - Outbound binary frames: `24 kHz` mono Int16 LE PCM audio bytes.
//!
//! Each connected WebSocket session acquires a [`ModelLease`] from a [`LazyModelHost`] for the
//! entire call duration so the underlying voice engine cannot be unloaded mid-call, and drops
//! the lease on disconnect so the idle reaper can reclaim memory.

use std::future::Future;
use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use chat::types::ApiError;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::cli::ApiKey;
use crate::http::{auth, error};
use crate::lazy_host::{LazyModelHost, ModelLease};

/// Default audio sample rate in Hz (`24 kHz` mono Int16 LE PCM).
pub const DEFAULT_VOICE_SAMPLE_RATE_HZ: u32 = 24_000;

/// Default frame size in samples (`3200` samples = `133.3 ms` @ `24 kHz` / `7.5 Hz`).
pub const DEFAULT_VOICE_FRAME_SAMPLES: usize = 3_200;

/// Outbound per-session event channel capacity.
const OUTBOUND_CHANNEL_CAPACITY: usize = 256;

fn default_sample_rate() -> u32 {
    DEFAULT_VOICE_SAMPLE_RATE_HZ
}

fn default_frame_samples() -> usize {
    DEFAULT_VOICE_FRAME_SAMPLES
}

/// Bot identity carried inside `session.start`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceBotInfo {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
}

/// Team roster member carried inside `session.start`.
///
/// Serializes in `camelCase` to match Lowatt's `VoiceTeamMember`, while also accepting
/// `snake_case` aliases on deserialize.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceTeamMember {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub role: String,
    #[serde(default, alias = "is_coordinator")]
    pub is_coordinator: bool,
    #[serde(default, alias = "workspace_paths")]
    pub workspace_paths: Vec<String>,
}

/// Payload for an inbound `{"type":"session.start", ...}` frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionStart {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_frame_samples")]
    pub frame_samples: usize,
    #[serde(default)]
    pub character_card: String,
    #[serde(default)]
    pub voice_preset: Option<String>,
    #[serde(default)]
    pub bot: VoiceBotInfo,
    #[serde(default)]
    pub team: Vec<VoiceTeamMember>,
    #[serde(
        default,
        rename = "sttLanguages",
        alias = "stt_languages",
        skip_serializing_if = "Option::is_none"
    )]
    pub stt_languages: Option<Vec<String>>,
}

impl Default for SessionStart {
    fn default() -> Self {
        Self {
            model: None,
            sample_rate: DEFAULT_VOICE_SAMPLE_RATE_HZ,
            frame_samples: DEFAULT_VOICE_FRAME_SAMPLES,
            character_card: String::new(),
            voice_preset: None,
            bot: VoiceBotInfo::default(),
            team: Vec::new(),
            stt_languages: None,
        }
    }
}

/// Payload for an inbound `{"type":"say", ...}` or `{"type":"context_cue", ...}` utterance frame.
///
/// Optional per-line `voice`, `speed`, `persona`, and `seed` fields allow multi-persona voices
/// and deterministic seed pinning inside a single WebSocket session while staying 100%
/// backward-compatible with legacy `{"text": ...}` frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SayRequest {
    pub text: String,
    #[serde(default, alias = "voice_preset", alias = "voicePreset")]
    pub voice: Option<String>,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub persona: Option<String>,
    #[serde(default)]
    pub seed: Option<u64>,
}

impl SayRequest {
    /// Construct a plain utterance request using the session's default voice and speed.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: None,
            speed: None,
            persona: None,
            seed: None,
        }
    }
}

/// Inbound JSON control frames accepted from a `HaruBackend` client.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type")]
pub enum InboundVoiceCommand {
    #[serde(rename = "session.start")]
    SessionStart(SessionStart),
    #[serde(rename = "say")]
    Say(SayRequest),
    #[serde(rename = "context_cue")]
    ContextCue(SayRequest),
    #[serde(rename = "barge_in")]
    BargeIn,
    #[serde(rename = "approval_state")]
    ApprovalState { pending: bool },
}

// Custom `Deserialize` avoids `serde`'s internal `Content` buffering on `#[serde(tag = "type")]`,
// which breaks floating-point fields (`SayRequest::speed: Option<f32>`) when `serde_json` is
// compiled with `arbitrary_precision`.
impl<'de> Deserialize<'de> for InboundVoiceCommand {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct ApprovalPayload {
            pending: bool,
        }

        let value = serde_json::Value::deserialize(deserializer)?;
        let kind = value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| serde::de::Error::missing_field("type"))?;
        match kind {
            "session.start" => serde_json::from_value::<SessionStart>(value)
                .map(Self::SessionStart)
                .map_err(serde::de::Error::custom),
            "say" => serde_json::from_value::<SayRequest>(value)
                .map(Self::Say)
                .map_err(serde::de::Error::custom),
            "context_cue" => serde_json::from_value::<SayRequest>(value)
                .map(Self::ContextCue)
                .map_err(serde::de::Error::custom),
            "barge_in" => Ok(Self::BargeIn),
            "approval_state" => serde_json::from_value::<ApprovalPayload>(value)
                .map(|p| Self::ApprovalState { pending: p.pending })
                .map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &[
                    "session.start",
                    "say",
                    "context_cue",
                    "barge_in",
                    "approval_state",
                ],
            )),
        }
    }
}

/// Voice session activity state reported in `{"type":"state","state":...}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceState {
    Listening,
    Speaking,
}

/// Outbound frames emitted to a `HaruBackend` client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutboundVoiceEvent {
    /// Raw `24 kHz` mono Int16 LE PCM bytes (sent as a WebSocket binary frame).
    AudioPcm(Vec<u8>),
    /// `{"type":"user.partial","text":...}`
    UserPartial { text: String },
    /// `{"type":"user.final","text":...,"dispatch_brain":bool}`
    UserFinal { text: String, dispatch_brain: bool },
    /// `{"type":"assistant.transcript","text":...,"is_final":bool}`
    AssistantTranscript { text: String, is_final: bool },
    /// `{"type":"state","state":"listening"|"speaking"}`
    State { state: VoiceState },
    /// `{"type":"barge_in"}`
    BargeIn,
}

#[derive(Serialize)]
#[serde(tag = "type")]
enum OutboundJsonFrame<'a> {
    #[serde(rename = "user.partial")]
    UserPartial { text: &'a str },
    #[serde(rename = "user.final")]
    UserFinal { text: &'a str, dispatch_brain: bool },
    #[serde(rename = "assistant.transcript")]
    AssistantTranscript { text: &'a str, is_final: bool },
    #[serde(rename = "state")]
    State { state: VoiceState },
    #[serde(rename = "barge_in")]
    BargeIn,
}

impl OutboundVoiceEvent {
    /// Encode a JSON outbound event to its wire JSON string, or `None` for binary PCM.
    pub fn to_json_text(&self) -> Option<String> {
        let frame = match self {
            Self::AudioPcm(_) => return None,
            Self::UserPartial { text } => OutboundJsonFrame::UserPartial { text },
            Self::UserFinal {
                text,
                dispatch_brain,
            } => OutboundJsonFrame::UserFinal {
                text,
                dispatch_brain: *dispatch_brain,
            },
            Self::AssistantTranscript { text, is_final } => {
                OutboundJsonFrame::AssistantTranscript {
                    text,
                    is_final: *is_final,
                }
            }
            Self::State { state } => OutboundJsonFrame::State { state: *state },
            Self::BargeIn => OutboundJsonFrame::BargeIn,
        };
        serde_json::to_string(&frame).ok()
    }

    fn into_ws_message(self) -> Message {
        match self {
            Self::AudioPcm(pcm) => Message::Binary(pcm.into()),
            other => {
                let text = other
                    .to_json_text()
                    .expect("OutboundVoiceEvent JSON serialization cannot fail");
                Message::Text(text.into())
            }
        }
    }
}

/// Sender handle passed to [`VoiceSessionEngine::start_session`] for pushing outbound frames.
#[derive(Clone)]
pub struct VoiceOutbound {
    tx: mpsc::Sender<OutboundVoiceEvent>,
}

impl VoiceOutbound {
    pub fn new(tx: mpsc::Sender<OutboundVoiceEvent>) -> Self {
        Self { tx }
    }

    /// Send an outbound event, awaiting channel capacity.
    pub async fn send(&self, event: OutboundVoiceEvent) -> Result<(), String> {
        self.tx
            .send(event)
            .await
            .map_err(|_| "voice websocket outbound channel closed".to_owned())
    }

    /// Non-blocking send suitable for real-time PCM frames where dropping beats stalling.
    pub fn try_send(
        &self,
        event: OutboundVoiceEvent,
    ) -> Result<(), mpsc::error::TrySendError<OutboundVoiceEvent>> {
        self.tx.try_send(event)
    }

    pub async fn send_pcm(&self, pcm_le_bytes: Vec<u8>) -> Result<(), String> {
        self.send(OutboundVoiceEvent::AudioPcm(pcm_le_bytes)).await
    }

    pub async fn send_user_partial(&self, text: impl Into<String>) -> Result<(), String> {
        self.send(OutboundVoiceEvent::UserPartial { text: text.into() })
            .await
    }

    pub async fn send_user_final(
        &self,
        text: impl Into<String>,
        dispatch_brain: bool,
    ) -> Result<(), String> {
        self.send(OutboundVoiceEvent::UserFinal {
            text: text.into(),
            dispatch_brain,
        })
        .await
    }

    pub async fn send_assistant_transcript(
        &self,
        text: impl Into<String>,
        is_final: bool,
    ) -> Result<(), String> {
        self.send(OutboundVoiceEvent::AssistantTranscript {
            text: text.into(),
            is_final,
        })
        .await
    }

    pub async fn send_state(&self, state: VoiceState) -> Result<(), String> {
        self.send(OutboundVoiceEvent::State { state }).await
    }

    pub async fn send_barge_in(&self) -> Result<(), String> {
        self.send(OutboundVoiceEvent::BargeIn).await
    }
}

/// Per-connection voice session created after `session.start`.
pub trait VoiceSession: Send + 'static {
    /// Handle an inbound `24 kHz` mono Int16 LE PCM audio chunk.
    fn on_pcm(&mut self, pcm_le_bytes: Vec<u8>) -> impl Future<Output = Result<(), String>> + Send;

    /// Handle an inbound `{"type":"say","text":...}` utterance request (with optional per-line
    /// `voice`, `speed`, and `persona` overrides).
    fn on_say(&mut self, req: SayRequest) -> impl Future<Output = Result<(), String>> + Send;

    /// Handle an inbound `{"type":"context_cue","text":...}` side-channel cue (with optional
    /// per-line `voice`, `speed`, and `persona` overrides).
    fn on_context_cue(
        &mut self,
        req: SayRequest,
    ) -> impl Future<Output = Result<(), String>> + Send;

    /// Handle an inbound `{"type":"barge_in"}` interruption signal.
    fn on_barge_in(&mut self) -> impl Future<Output = Result<(), String>> + Send;

    /// Handle an inbound `{"type":"approval_state","pending":bool}` update.
    fn on_approval_state(
        &mut self,
        pending: bool,
    ) -> impl Future<Output = Result<(), String>> + Send;

    /// Called once when the WebSocket disconnects or a new `session.start` replaces this session.
    fn on_close(&mut self) -> impl Future<Output = ()> + Send {
        async {}
    }
}

/// Hosted voice engine (e.g. Haru-4B or Live Ear + Kokoro Mouth) managed by [`LazyModelHost`].
pub trait VoiceSessionEngine: Send + Sync + 'static {
    type Session: VoiceSession;

    /// Start a new per-connection voice session from `session.start`.
    fn start_session(
        &self,
        start: SessionStart,
        outbound: VoiceOutbound,
    ) -> impl Future<Output = Result<Self::Session, String>> + Send;
}

/// Mount the Lowatt `HaruBackend`-compatible `/ws` endpoint backed by `host`.
///
/// Each connected client acquires a [`ModelLease`] before upgrading and holds it until
/// the WebSocket closes, preventing idle unload mid-call.
pub fn voice_ws_router<E: VoiceSessionEngine>(host: Arc<LazyModelHost<E>>) -> Router {
    voice_ws_router_with_auth(host, None)
}

struct WsAuthState<E: VoiceSessionEngine> {
    host: Arc<LazyModelHost<E>>,
    key: Option<ApiKey>,
}

/// Mount `/ws` backed by `host` with optional Bearer API-key authentication (`--api-key-env`).
pub fn voice_ws_router_with_auth<E: VoiceSessionEngine>(
    host: Arc<LazyModelHost<E>>,
    key: Option<ApiKey>,
) -> Router {
    let state = Arc::new(WsAuthState { host, key });
    Router::new()
        .route("/ws", get(ws_upgrade_handler::<E>))
        .with_state(state)
}

async fn ws_upgrade_handler<E: VoiceSessionEngine>(
    ws: WebSocketUpgrade,
    headers: HeaderMap,
    State(state): State<Arc<WsAuthState<E>>>,
) -> Response {
    if !auth::authorized(state.key.as_ref(), &headers) {
        return error::response(&ApiError::invalid_api_key());
    }
    let lease = match state.host.acquire().await {
        Ok(lease) => lease,
        Err(err) => {
            let body = serde_json::json!({
                "error": {
                    "type": "model_load_error",
                    "message": err,
                }
            });
            return (StatusCode::SERVICE_UNAVAILABLE, axum::Json(body)).into_response();
        }
    };
    ws.on_upgrade(move |socket| handle_voice_socket(socket, lease))
}

async fn handle_voice_socket<E: VoiceSessionEngine>(mut socket: WebSocket, lease: ModelLease<E>) {
    let (tx, mut rx) = mpsc::channel::<OutboundVoiceEvent>(OUTBOUND_CHANNEL_CAPACITY);
    let outbound = VoiceOutbound::new(tx);
    let mut session: Option<E::Session> = None;

    loop {
        tokio::select! {
            biased;
            maybe_out = rx.recv() => {
                let Some(ev) = maybe_out else {
                    break;
                };
                if socket.send(ev.into_ws_message()).await.is_err() {
                    break;
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    None | Some(Err(_)) | Some(Ok(Message::Close(_))) => break,
                    Some(Ok(Message::Binary(bytes))) => {
                        if let Some(sess) = session.as_mut()
                            && sess.on_pcm(bytes.to_vec()).await.is_err()
                        {
                            break;
                        }
                    }
                    Some(Ok(Message::Text(text))) => {
                        let Ok(cmd) = serde_json::from_str::<InboundVoiceCommand>(text.as_str()) else {
                            // Ignore unknown or malformed control frames rather than tearing down
                            // an active voice call.
                            continue;
                        };
                        match cmd {
                            InboundVoiceCommand::SessionStart(start) => {
                                if let Some(mut prev) = session.take() {
                                    prev.on_close().await;
                                }
                                match lease.start_session(start, outbound.clone()).await {
                                    Ok(new_sess) => session = Some(new_sess),
                                    Err(_) => break,
                                }
                            }
                            InboundVoiceCommand::Say(req) => {
                                if let Some(sess) = session.as_mut()
                                    && sess.on_say(req).await.is_err()
                                {
                                    break;
                                }
                            }
                            InboundVoiceCommand::ContextCue(req) => {
                                if let Some(sess) = session.as_mut()
                                    && sess.on_context_cue(req).await.is_err()
                                {
                                    break;
                                }
                            }
                            InboundVoiceCommand::BargeIn => {
                                if let Some(sess) = session.as_mut()
                                    && sess.on_barge_in().await.is_err()
                                {
                                    break;
                                }
                            }
                            InboundVoiceCommand::ApprovalState { pending } => {
                                if let Some(sess) = session.as_mut()
                                    && sess.on_approval_state(pending).await.is_err()
                                {
                                    break;
                                }
                            }
                        }
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                }
            }
        }
    }

    if let Some(mut sess) = session.take() {
        sess.on_close().await;
    }
    // `outbound` and `socket` drop here; `lease` drops last, releasing the model pin so the
    // idle reaper can unload the engine after `idle_unload`.
    drop(outbound);
    drop(socket);
    drop(lease);
}
