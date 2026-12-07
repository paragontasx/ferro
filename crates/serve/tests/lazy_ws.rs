#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use serve::http::ws_voice::{
    DEFAULT_VOICE_FRAME_SAMPLES, DEFAULT_VOICE_SAMPLE_RATE_HZ, InboundVoiceCommand,
    OutboundVoiceEvent, SayRequest, SessionStart, VoiceBotInfo, VoiceOutbound, VoiceSession,
    VoiceSessionEngine, VoiceState, VoiceTeamMember, voice_ws_router,
};
use serve::lazy_host::{LazyHostConfig, LazyHostStatus, LazyModelHost};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, Notify, watch};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;

/// Tracked dummy model that increments `drops` when its `Arc` hits zero.
struct TrackedModel {
    id: usize,
    drops: Arc<AtomicUsize>,
}

impl Drop for TrackedModel {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn lazy_host_coalesces_concurrent_cold_starts() {
    let load_calls = Arc::new(AtomicUsize::new(0));
    let drops = Arc::new(AtomicUsize::new(0));
    let load_started = Arc::new(Notify::new());
    let allow_finish = Arc::new(Notify::new());

    let host = Arc::new(LazyModelHost::new(
        LazyHostConfig::lazy(Some(Duration::from_secs(60))),
        {
            let load_calls = Arc::clone(&load_calls);
            let drops = Arc::clone(&drops);
            let load_started = Arc::clone(&load_started);
            let allow_finish = Arc::clone(&allow_finish);
            move || {
                let load_calls = Arc::clone(&load_calls);
                let drops = Arc::clone(&drops);
                let load_started = Arc::clone(&load_started);
                let allow_finish = Arc::clone(&allow_finish);
                async move {
                    let n = load_calls.fetch_add(1, Ordering::SeqCst) + 1;
                    load_started.notify_one();
                    allow_finish.notified().await;
                    Ok(TrackedModel { id: n, drops })
                }
            }
        },
    ));

    let initial = host.status();
    assert!(!initial.loaded);
    assert!(initial.lazy);
    assert_eq!(initial.idle_unload_secs, Some(60));
    assert_eq!(initial.active_leases, 0);
    assert_eq!(initial.load_count, 0);
    assert_eq!(initial.unload_count, 0);
    assert_eq!(initial.last_error, None);

    // Spawn 8 concurrent cold-start callers.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let h = Arc::clone(&host);
        handles.push(tokio::spawn(async move { h.acquire().await.unwrap() }));
    }

    // Wait until the single loader starts, give peers a moment to pile up behind `load_lock`,
    // then release the loader.
    load_started.notified().await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(load_calls.load(Ordering::SeqCst), 1);
    allow_finish.notify_one();

    let mut leases = Vec::new();
    for handle in handles {
        leases.push(handle.await.unwrap());
    }

    assert_eq!(load_calls.load(Ordering::SeqCst), 1);
    for lease in &leases {
        assert_eq!(lease.id, 1);
    }

    let st = host.status();
    assert!(st.loaded);
    assert_eq!(st.active_leases, 8);
    assert_eq!(st.load_count, 1);
    assert_eq!(st.unload_count, 0);

    drop(leases);
    let st = host.status();
    assert!(st.loaded);
    assert_eq!(st.active_leases, 0);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn lazy_host_pin_idle_unload_and_clean_reload() {
    let next_id = Arc::new(AtomicUsize::new(0));
    let drops = Arc::new(AtomicUsize::new(0));
    let timeout = Duration::from_secs(5);

    let host = LazyModelHost::new_blocking(LazyHostConfig::lazy(Some(timeout)), {
        let next_id = Arc::clone(&next_id);
        let drops = Arc::clone(&drops);
        move || {
            let id = next_id.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(TrackedModel {
                id,
                drops: Arc::clone(&drops),
            })
        }
    });

    // Cold load.
    let lease1 = host.acquire().await.unwrap();
    assert_eq!(lease1.id, 1);
    assert_eq!(host.status().active_leases, 1);

    // Active lease pins the model even far past `idle_unload`.
    assert!(!host.try_unload_if_idle(Instant::now() + Duration::from_secs(3600)));
    assert!(host.status().loaded);
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    // Drop lease: before timeout it stays loaded; at/after timeout it unloads synchronously.
    drop(lease1);
    assert_eq!(host.status().active_leases, 0);
    assert!(!host.try_unload_if_idle(Instant::now()));
    assert!(host.status().loaded);

    assert!(host.try_unload_if_idle(Instant::now() + timeout + Duration::from_millis(1)));
    let st = host.status();
    assert!(!st.loaded);
    assert_eq!(st.load_count, 1);
    assert_eq!(st.unload_count, 1);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // Second unload is a no-op.
    assert!(!host.try_unload_if_idle(Instant::now() + Duration::from_secs(100)));

    // Next request cleanly reloads a fresh model instance.
    let lease2 = host.acquire().await.unwrap();
    assert_eq!(lease2.id, 2);
    let st = host.status();
    assert!(st.loaded);
    assert_eq!(st.load_count, 2);
    assert_eq!(st.unload_count, 1);
    assert_eq!(st.active_leases, 1);
}

#[tokio::test]
async fn lazy_host_surfaces_errors_and_serializes_status_for_health() {
    let should_fail = Arc::new(AtomicBool::new(true));

    let host = LazyModelHost::new(LazyHostConfig::lazy(Some(Duration::from_secs(180))), {
        let should_fail = Arc::clone(&should_fail);
        move || {
            let should_fail = Arc::clone(&should_fail);
            async move {
                if should_fail.load(Ordering::SeqCst) {
                    Err("pack missing config.json".to_owned())
                } else {
                    Ok("loaded-model".to_owned())
                }
            }
        }
    });

    let err = host.acquire().await.err().expect("expected load error");
    assert_eq!(err, "pack missing config.json");

    let st = host.status();
    assert!(!st.loaded);
    assert_eq!(st.load_count, 0);
    assert_eq!(st.last_error.as_deref(), Some("pack missing config.json"));

    // Verify JSON schema for `/health`.
    let json_val: Value = serde_json::to_value(&st).unwrap();
    assert_eq!(json_val["loaded"], false);
    assert_eq!(json_val["lazy"], true);
    assert_eq!(json_val["idle_unload_secs"], 180);
    assert_eq!(json_val["active_leases"], 0);
    assert_eq!(json_val["load_count"], 0);
    assert_eq!(json_val["unload_count"], 0);
    assert_eq!(json_val["last_error"], "pack missing config.json");
    let roundtrip: LazyHostStatus = serde_json::from_value(json_val).unwrap();
    assert_eq!(roundtrip, st);

    // Subsequent successful load clears `last_error`.
    should_fail.store(false, Ordering::SeqCst);
    let lease = host.acquire().await.unwrap();
    assert_eq!(lease.as_str(), "loaded-model");
    let ok_st = host.status();
    assert!(ok_st.loaded);
    assert_eq!(ok_st.load_count, 1);
    assert_eq!(ok_st.last_error, None);
}

#[test]
fn haru_wire_protocol_matches_lowatt_haru_rs() {
    // Exact payload shape from `Lowatt/crates/lowatt-voice/src/haru.rs::build_haru_init_payload`.
    let init_json = json!({
        "type": "session.start",
        "model": "Haru-4B",
        "sample_rate": DEFAULT_VOICE_SAMPLE_RATE_HZ,
        "frame_samples": DEFAULT_VOICE_FRAME_SAMPLES,
        "character_card": "You are Relay.",
        "voice_preset": "haru-warm",
        "bot": {
            "id": "relay",
            "name": "Relay",
        },
        "team": [{
            "id": "builder",
            "name": "Builder",
            "role": "Engineering coworker",
            "isCoordinator": false,
            "workspacePaths": ["/tmp/repo"],
        }],
    });

    let cmd: InboundVoiceCommand = serde_json::from_value(init_json).unwrap();
    assert_eq!(
        cmd,
        InboundVoiceCommand::SessionStart(SessionStart {
            model: Some("Haru-4B".to_owned()),
            sample_rate: 24_000,
            frame_samples: 3_200,
            character_card: "You are Relay.".to_owned(),
            voice_preset: Some("haru-warm".to_owned()),
            bot: VoiceBotInfo {
                id: "relay".to_owned(),
                name: "Relay".to_owned(),
            },
            team: vec![VoiceTeamMember {
                id: "builder".to_owned(),
                name: "Builder".to_owned(),
                role: "Engineering coworker".to_owned(),
                is_coordinator: false,
                workspace_paths: vec!["/tmp/repo".to_owned()],
            }],
            stt_languages: None,
        })
    );

    // `session.start` accepts optional `sttLanguages` (camelCase), `stt_languages` alias, and
    // ignores unknown fields.
    let with_langs = json!({
        "type": "session.start",
        "sttLanguages": ["en", "el"],
        "unknownFutureField": { "keep": "ignoring" }
    });
    assert_eq!(
        serde_json::from_value::<InboundVoiceCommand>(with_langs).unwrap(),
        InboundVoiceCommand::SessionStart(SessionStart {
            stt_languages: Some(vec!["en".to_owned(), "el".to_owned()]),
            ..SessionStart::default()
        })
    );
    let with_snake = json!({
        "type": "session.start",
        "stt_languages": ["en"]
    });
    assert_eq!(
        serde_json::from_value::<InboundVoiceCommand>(with_snake).unwrap(),
        InboundVoiceCommand::SessionStart(SessionStart {
            stt_languages: Some(vec!["en".to_owned()]),
            ..SessionStart::default()
        })
    );
    let ser = serde_json::to_value(SessionStart {
        stt_languages: Some(vec!["en".to_owned(), "el".to_owned()]),
        ..SessionStart::default()
    })
    .unwrap();
    assert_eq!(ser["sttLanguages"], json!(["en", "el"]));
    let ser_none = serde_json::to_value(SessionStart::default()).unwrap();
    assert!(ser_none.get("sttLanguages").is_none());

    // Control frames (legacy minimal payloads remain 100% backward-compatible).
    assert_eq!(
        serde_json::from_str::<InboundVoiceCommand>(r#"{"type":"say","text":"Hi"}"#).unwrap(),
        InboundVoiceCommand::Say(SayRequest::text("Hi"))
    );
    assert_eq!(
        serde_json::from_str::<InboundVoiceCommand>(r#"{"type":"context_cue","text":"PR merged"}"#)
            .unwrap(),
        InboundVoiceCommand::ContextCue(SayRequest::text("PR merged"))
    );
    // Per-line persona overrides on `say` and `context_cue` (including `voice_preset` / `voicePreset` aliases).
    assert_eq!(
        serde_json::from_str::<InboundVoiceCommand>(
            r#"{"type":"say","text":"Got it.","voice":"af_nicole:0.7,af_heart:0.3","speed":1.05,"persona":"Nova"}"#,
        )
        .unwrap(),
        InboundVoiceCommand::Say(SayRequest {
            text: "Got it.".to_owned(),
            voice: Some("af_nicole:0.7,af_heart:0.3".to_owned()),
            speed: Some(1.05),
            persona: Some("Nova".to_owned()),
            seed: None,
        })
    );
    assert_eq!(
        serde_json::from_str::<InboundVoiceCommand>(
            r#"{"type":"context_cue","text":"Checks green.","voice_preset":"am_michael","speed":0.92,"persona":"Atlas"}"#,
        )
        .unwrap(),
        InboundVoiceCommand::ContextCue(SayRequest {
            text: "Checks green.".to_owned(),
            voice: Some("am_michael".to_owned()),
            speed: Some(0.92),
            persona: Some("Atlas".to_owned()),
            seed: None,
        })
    );
    assert_eq!(
        serde_json::from_str::<InboundVoiceCommand>(
            r#"{"type":"say","text":"On it.","voicePreset":"af_heart"}"#,
        )
        .unwrap(),
        InboundVoiceCommand::Say(SayRequest {
            text: "On it.".to_owned(),
            voice: Some("af_heart".to_owned()),
            speed: None,
            persona: None,
            seed: None,
        })
    );
    assert_eq!(
        serde_json::from_str::<InboundVoiceCommand>(
            r#"{"type":"say","text":"Pinned seed.","seed":42}"#,
        )
        .unwrap(),
        InboundVoiceCommand::Say(SayRequest {
            text: "Pinned seed.".to_owned(),
            voice: None,
            speed: None,
            persona: None,
            seed: Some(42),
        })
    );
    assert_eq!(
        serde_json::from_str::<InboundVoiceCommand>(r#"{"type":"barge_in"}"#).unwrap(),
        InboundVoiceCommand::BargeIn
    );
    assert_eq!(
        serde_json::from_str::<InboundVoiceCommand>(r#"{"type":"approval_state","pending":true}"#)
            .unwrap(),
        InboundVoiceCommand::ApprovalState { pending: true }
    );

    // Outbound JSON frames match `parse_haru_text_event`.
    let partial: Value = serde_json::from_str(
        &OutboundVoiceEvent::UserPartial {
            text: "Hey Relay".to_owned(),
        }
        .to_json_text()
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        partial,
        json!({"type": "user.partial", "text": "Hey Relay"})
    );

    let final_u: Value = serde_json::from_str(
        &OutboundVoiceEvent::UserFinal {
            text: "Hey Relay!".to_owned(),
            dispatch_brain: true,
        }
        .to_json_text()
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        final_u,
        json!({"type": "user.final", "text": "Hey Relay!", "dispatch_brain": true})
    );

    let asst: Value = serde_json::from_str(
        &OutboundVoiceEvent::AssistantTranscript {
            text: "Hello!".to_owned(),
            is_final: true,
        }
        .to_json_text()
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        asst,
        json!({"type": "assistant.transcript", "text": "Hello!", "is_final": true})
    );

    let st_listen: Value = serde_json::from_str(
        &OutboundVoiceEvent::State {
            state: VoiceState::Listening,
        }
        .to_json_text()
        .unwrap(),
    )
    .unwrap();
    assert_eq!(st_listen, json!({"type": "state", "state": "listening"}));

    let st_speak: Value = serde_json::from_str(
        &OutboundVoiceEvent::State {
            state: VoiceState::Speaking,
        }
        .to_json_text()
        .unwrap(),
    )
    .unwrap();
    assert_eq!(st_speak, json!({"type": "state", "state": "speaking"}));

    let barge: Value =
        serde_json::from_str(&OutboundVoiceEvent::BargeIn.to_json_text().unwrap()).unwrap();
    assert_eq!(barge, json!({"type": "barge_in"}));

    assert!(
        OutboundVoiceEvent::AudioPcm(vec![1, 2, 3, 4])
            .to_json_text()
            .is_none()
    );
}

// ---------------------------------------------------------------------------
// Test-only EchoVoiceEngine for real loopback Axum WebSocket end-to-end test
// ---------------------------------------------------------------------------

#[derive(Default)]
struct EchoLog {
    starts: Vec<SessionStart>,
    says: Vec<SayRequest>,
    cues: Vec<SayRequest>,
    approvals: Vec<bool>,
    closed: usize,
}

struct EchoVoiceEngine {
    log: Arc<Mutex<EchoLog>>,
    drops: Arc<AtomicUsize>,
}

impl Drop for EchoVoiceEngine {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

struct EchoVoiceSession {
    outbound: VoiceOutbound,
    log: Arc<Mutex<EchoLog>>,
}

impl VoiceSession for EchoVoiceSession {
    async fn on_pcm(&mut self, pcm_le_bytes: Vec<u8>) -> Result<(), String> {
        let sample_count = pcm_le_bytes.len() / 2;
        self.outbound.send_pcm(pcm_le_bytes).await?;
        self.outbound
            .send_user_partial(format!("pcm:{sample_count}"))
            .await?;
        self.outbound
            .send_user_final(format!("pcm:{sample_count}"), true)
            .await
    }

    async fn on_say(&mut self, req: SayRequest) -> Result<(), String> {
        let text = req.text.clone();
        self.log.lock().await.says.push(req);
        self.outbound.send_state(VoiceState::Speaking).await?;
        self.outbound.send_assistant_transcript(text, true).await?;
        self.outbound.send_state(VoiceState::Listening).await
    }

    async fn on_context_cue(&mut self, req: SayRequest) -> Result<(), String> {
        self.log.lock().await.cues.push(req);
        Ok(())
    }

    async fn on_barge_in(&mut self) -> Result<(), String> {
        self.outbound.send_barge_in().await?;
        self.outbound.send_state(VoiceState::Listening).await
    }

    async fn on_approval_state(&mut self, pending: bool) -> Result<(), String> {
        self.log.lock().await.approvals.push(pending);
        Ok(())
    }

    async fn on_close(&mut self) {
        self.log.lock().await.closed += 1;
    }
}

impl VoiceSessionEngine for EchoVoiceEngine {
    type Session = EchoVoiceSession;

    async fn start_session(
        &self,
        start: SessionStart,
        outbound: VoiceOutbound,
    ) -> Result<Self::Session, String> {
        self.log.lock().await.starts.push(start);
        outbound.send_state(VoiceState::Listening).await?;
        Ok(EchoVoiceSession {
            outbound,
            log: Arc::clone(&self.log),
        })
    }
}

async fn recv_json(
    ws: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
) -> Value {
    let frame = tokio::time::timeout(Duration::from_secs(3), ws.next())
        .await
        .expect("timed out waiting for WS JSON frame")
        .expect("WS stream ended unexpectedly")
        .expect("WS read error");
    match frame {
        WsMessage::Text(txt) => serde_json::from_str(txt.as_str()).expect("invalid JSON"),
        other => panic!("expected Text frame, got {other:?}"),
    }
}

#[tokio::test]
async fn voice_ws_loopback_lazy_load_roundtrip_and_idle_reaper_unload() {
    let log = Arc::new(Mutex::new(EchoLog::default()));
    let drops = Arc::new(AtomicUsize::new(0));
    let idle_unload = Duration::from_millis(80);

    let host = Arc::new(LazyModelHost::new(
        LazyHostConfig::lazy(Some(idle_unload)),
        {
            let log = Arc::clone(&log);
            let drops = Arc::clone(&drops);
            move || {
                let log = Arc::clone(&log);
                let drops = Arc::clone(&drops);
                async move { Ok(EchoVoiceEngine { log, drops }) }
            }
        },
    ));

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let reaper = host.spawn_reaper(Duration::from_millis(15), shutdown_rx);

    let app = voice_ws_router(Arc::clone(&host));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Before connection: model is not loaded.
    assert!(!host.status().loaded);
    assert_eq!(host.status().load_count, 0);

    // Connect over real loopback TCP -> triggers lazy load & acquires lease.
    let url = format!("ws://{addr}/ws");
    let (mut ws, _resp) = connect_async(&url).await.expect("WS connect failed");

    let st = host.status();
    assert!(st.loaded);
    assert_eq!(st.load_count, 1);
    assert_eq!(st.active_leases, 1);

    // Stay connected longer than `idle_unload` -> lease keeps engine pinned.
    tokio::time::sleep(Duration::from_millis(140)).await;
    assert!(host.status().loaded);
    assert_eq!(host.status().unload_count, 0);
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    // 1. Send `session.start` -> expect `{"type":"state","state":"listening"}`.
    let start_payload = json!({
        "type": "session.start",
        "model": "Haru-4B",
        "sample_rate": 24_000,
        "frame_samples": 3_200,
        "character_card": "You are Relay.",
        "voice_preset": "haru-warm",
        "bot": { "id": "relay", "name": "Relay" },
        "team": [{
            "id": "builder",
            "name": "Builder",
            "role": "Engineering coworker",
            "isCoordinator": false,
            "workspacePaths": ["/tmp/repo"]
        }]
    });
    ws.send(WsMessage::Text(start_payload.to_string().into()))
        .await
        .unwrap();
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "state", "state": "listening"})
    );

    // 2. Binary 24 kHz mono Int16 LE PCM round-trip + user.partial + user.final.
    let pcm_samples: [i16; 4] = [0, 1024, -2048, 32767];
    let mut pcm_bytes = Vec::with_capacity(pcm_samples.len() * 2);
    for s in pcm_samples {
        pcm_bytes.extend_from_slice(&s.to_le_bytes());
    }
    ws.send(WsMessage::Binary(pcm_bytes.clone().into()))
        .await
        .unwrap();

    let bin_frame = tokio::time::timeout(Duration::from_secs(3), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match bin_frame {
        WsMessage::Binary(got) => assert_eq!(got.as_ref(), pcm_bytes.as_slice()),
        other => panic!("expected Binary PCM frame, got {other:?}"),
    }
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "user.partial", "text": "pcm:4"})
    );
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "user.final", "text": "pcm:4", "dispatch_brain": true})
    );

    // 3. Side-channel `context_cue` and `approval_state`.
    ws.send(WsMessage::Text(
        json!({"type": "context_cue", "text": "Build succeeded"})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    ws.send(WsMessage::Text(
        json!({"type": "approval_state", "pending": true})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();

    // 4. `say` -> `state: speaking` -> `assistant.transcript` -> `state: listening`
    //    (both legacy payload and per-line persona override payload).
    ws.send(WsMessage::Text(
        json!({"type": "say", "text": "Hello from Ferro!"})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "state", "state": "speaking"})
    );
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "assistant.transcript", "text": "Hello from Ferro!", "is_final": true})
    );
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "state", "state": "listening"})
    );

    ws.send(WsMessage::Text(
        json!({
            "type": "say",
            "text": "Got it.",
            "voice": "af_nicole:0.7,af_heart:0.3",
            "speed": 1.05,
            "persona": "Nova"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "state", "state": "speaking"})
    );
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "assistant.transcript", "text": "Got it.", "is_final": true})
    );
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "state", "state": "listening"})
    );

    // 5. `barge_in` -> `barge_in` + `state: listening`.
    ws.send(WsMessage::Text(
        json!({"type": "barge_in"}).to_string().into(),
    ))
    .await
    .unwrap();
    assert_eq!(recv_json(&mut ws).await, json!({"type": "barge_in"}));
    assert_eq!(
        recv_json(&mut ws).await,
        json!({"type": "state", "state": "listening"})
    );

    // 6. Disconnect -> lease drops -> background idle reaper unloads the engine.
    ws.close(None).await.unwrap();
    drop(ws);

    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if !host.status().loaded && drops.load(Ordering::SeqCst) == 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "idle reaper did not unload engine in time; status={:?}",
            host.status()
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    let final_st = host.status();
    assert!(!final_st.loaded);
    assert_eq!(final_st.active_leases, 0);
    assert_eq!(final_st.load_count, 1);
    assert_eq!(final_st.unload_count, 1);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    let recorded = log.lock().await;
    assert_eq!(recorded.starts.len(), 1);
    assert_eq!(recorded.starts[0].bot.id, "relay");
    assert_eq!(recorded.starts[0].team.len(), 1);
    assert_eq!(
        recorded.says,
        vec![
            SayRequest::text("Hello from Ferro!"),
            SayRequest {
                text: "Got it.".to_owned(),
                voice: Some("af_nicole:0.7,af_heart:0.3".to_owned()),
                speed: Some(1.05),
                persona: Some("Nova".to_owned()),
                seed: None,
            },
        ]
    );
    assert_eq!(recorded.cues, vec![SayRequest::text("Build succeeded")]);
    assert_eq!(recorded.approvals, vec![true]);
    assert_eq!(recorded.closed, 1);

    let _ = shutdown_tx.send(true);
    let _ = reaper.await;
    server.abort();
}

#[tokio::test]
async fn voice_ws_returns_503_when_lazy_load_fails() {
    let host = Arc::new(LazyModelHost::<EchoVoiceEngine>::new(
        LazyHostConfig::lazy(None),
        || async { Err("voice weights unavailable".to_owned()) },
    ));

    let app = voice_ws_router(Arc::clone(&host));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let err = connect_async(format!("ws://{addr}/ws"))
        .await
        .expect_err("expected 503 handshake error");
    match err {
        tokio_tungstenite::tungstenite::Error::Http(resp) => {
            assert_eq!(resp.status().as_u16(), 503);
        }
        other => panic!("expected HTTP 503 error, got {other:?}"),
    }

    let st = host.status();
    assert!(!st.loaded);
    assert_eq!(st.last_error.as_deref(), Some("voice weights unavailable"));

    server.abort();
}
