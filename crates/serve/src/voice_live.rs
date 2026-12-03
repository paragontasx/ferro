#![forbid(unsafe_code)]
//! 4-model Live Voice serving core (`--voice-live`):
//! Silero VAD (`vad_16k`) + Smart-Turn v3 + Parakeet-TDT-0.6B-v2 BF16 + Kokoro-82M.
//!
//! Drop-in zero-Python replacement for Lowatt's `:8998` live voice sidecar:
//! - `/ws`: Lowatt `HaruBackend` WebSocket protocol with always-on Silero VAD, 512 ms pre-speech
//!   roll, adaptive speech barge-in (`>= 6` chunks / `~192 ms`), 2-stage Smart-Turn v3
//!   endpointing (`384 ms -> 1216 ms -> 2560 ms` hard cap) + dangling-tail guard, Parakeet-TDT
//!   partials & finals, and Kokoro-82M paced `24 kHz` Int16 LE streaming playback.
//! - `POST /v1/audio/speech`, `GET /health`, `GET /v1/models`, `GET /metrics` mounted on the
//!   same Axum router sharing the single [`LazyModelHost<LiveVoiceBundle>`].

use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use audio_dsp::resample::RationalResampler;
use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, Response, header};
use chat::types::ApiError;
use gpu_rt::MetalBackend;
use serde_json::json;
use speech_conformer::{ParakeetBillParams, ParakeetTdtEngine};
use tokio::sync::{Notify, Semaphore, watch};
use tokio::task::JoinHandle;
use tts_frontend::audio_shape::{
    DEFAULT_BREATH_PAUSE_MS, KOKORO_SAMPLE_RATE, f32_to_pcm16_le, join_segments_with_breath_pause,
};
use tts_frontend::speech_norm::is_valid_kokoro_voice_spec;
use tts_kokoro::{KokoroEngine, KokoroPrecision, admit_kokoro_dir, parse_voice_spec};
use voice_ear_vad::{
    SILERO_CHUNK_SAMPLES, SMART_TURN_MAX_SAMPLES, SileroVad, SileroVadState, SmartTurnV3,
    admit_silero, admit_smart_turn,
};

use crate::cli::{ApiKey, MAX_LIVE_SPEED, MIN_LIVE_SPEED};
use crate::http::speech::{
    model_row, parse_speech_body, speech_audio_response, tts_error_response,
};
use crate::http::ws_voice::{
    SayRequest, SessionStart, VoiceOutbound, VoiceSession, VoiceSessionEngine, VoiceState,
    voice_ws_router_with_auth,
};
use crate::http::{BODY_LIMIT, auth, body_read_error, error, json_response};
use crate::lazy_host::{LazyHostConfig, LazyHostStatus, LazyModelHost};
use crate::metrics::PROMETHEUS_CONTENT_TYPE;
use crate::tts_core::{
    SpeechInputFormat, SpeechOutput, SpeechRequest, TtsError, TtsMetrics, encode_speech_output,
    prepare_speech_spans, synthesize_kokoro_spans, validate_voice_spec_available,
};

// ---------------------------------------------------------------------------
// Production Lowatt live voice timing & threshold constants
// ---------------------------------------------------------------------------

/// `512` samples @ `16 kHz` = `32 ms` per Silero VAD chunk.
pub const VAD_CHUNK_SAMPLES: usize = SILERO_CHUNK_SAMPLES;
/// Pre-speech roll buffer capacity: `16 * 32 ms = 512 ms` (`8,192` samples @ `16 kHz`).
pub const PRE_ROLL_CHUNKS: usize = 16;
/// Speaking roll buffer capacity for barge-in lead-in: `12 * 32 ms = 384 ms`.
pub const SPEAKING_ROLL_CHUNKS: usize = 12;
/// Adaptive speech barge-in thresholds during TTS playback.
pub const BARGE_IN_PROB_THRESHOLD: f32 = 0.65;
pub const BARGE_IN_RMS_THRESHOLD: f32 = 0.015;
pub const BARGE_IN_MIN_HITS: usize = 6; // ~192 ms
/// Speech onset thresholds while idle/listening.
pub const ONSET_PROB_THRESHOLD: f32 = 0.50;
pub const ONSET_RMS_THRESHOLD: f32 = 0.008;
pub const ONSET_MIN_HITS: usize = 2; // 64 ms
/// Ongoing voice activity thresholds inside an active turn.
pub const VOICE_CONT_PROB_THRESHOLD: f32 = 0.45;
pub const VOICE_CONT_RMS_THRESHOLD: f32 = 0.006;
/// Emit live `user.partial` every `24` active chunks (`768 ms`).
pub const PARTIAL_INTERVAL_CHUNKS: usize = 24;
/// Bound single-turn audio capture to `~30 s` (`940 * 32 ms`).
pub const MAX_TURN_CHUNKS: usize = 940;
/// Stage 1 Smart-Turn silence check (`12 * 32 ms = 384 ms`), requires `prob >= 0.50` & non-dangling.
pub const STAGE1_SILENCE_CHUNKS: usize = 12;
pub const STAGE1_EOT_THRESHOLD: f32 = 0.50;
/// Stage 2 Smart-Turn silence check (`38 * 32 ms = 1216 ms`), requires `prob >= 0.30`.
pub const STAGE2_SILENCE_CHUNKS: usize = 38;
pub const STAGE2_EOT_THRESHOLD: f32 = 0.30;
/// Hard silence cap (`80 * 32 ms = 2560 ms`).
pub const MAX_SILENCE_CHUNKS: usize = 80;
/// Edge silence padding preserved for Parakeet ASR (`100 ms` @ `16 kHz`).
pub const ASR_TRIM_PAD_SAMPLES: usize = 1_600;
/// Coalesce queued `say` / `context_cue` items up to `280` chars.
pub const SAY_COALESCE_MAX_CHARS: usize = 280;
/// Maximum difference in effective speaking speed treated as matching for say-coalescing.
pub const SAY_SPEED_EPSILON: f32 = 1e-4;
/// Maximum spoken word count considered a very short reply eligible for leading silence.
pub const SHORT_LINE_MAX_WORDS: usize = 6;
/// Leading silence duration prepended to very short replies (`160 ms` @ `24 kHz`).
pub const SHORT_LINE_LEAD_SILENCE_MS: u32 = 160;
/// Exact leading silence sample count at `24 kHz` (`24_000 * 160 / 1000 = 3,840`).
pub const SHORT_LINE_LEAD_SILENCE_SAMPLES: usize =
    (KOKORO_SAMPLE_RATE as usize) * (SHORT_LINE_LEAD_SILENCE_MS as usize) / 1_000;
/// Default outbound TTS frame size (`1,920` samples = `80 ms` @ `24 kHz`).
pub const DEFAULT_TTS_STREAM_FRAME_SAMPLES: usize = 1_920;

const DANGLING_TAIL_WORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "so", "because", "if", "when", "while", "to", "for",
    "of", "in", "on", "at", "by", "from", "with", "into", "about", "that", "which", "who", "any",
    "new", "some", "have", "has", "had", "do", "did", "does", "my", "our", "your", "their", "this",
    "these", "those",
];

/// Returns `true` if `text` ends with a dangling function/conjunction word suggesting the
/// speaker is mid-thought (prevents premature Stage-1 turn cutoff).
pub fn has_dangling_tail(text: &str) -> bool {
    let clean = text
        .trim()
        .trim_end_matches(['.', '?', '!', ',', ';', ':', '-'])
        .trim();
    if clean.is_empty() {
        return false;
    }
    let Some(last) = clean.split_whitespace().last() else {
        return false;
    };
    let word = last
        .trim_matches(['.', ',', '?', '!', '"', '\''])
        .to_ascii_lowercase();
    DANGLING_TAIL_WORDS.contains(&word.as_str())
}

/// Trim outer dead silence while preserving `>= 100 ms` edge padding for crisp Parakeet ASR.
pub fn trim_silence_for_asr(audio_16k: &[f32], pad_samples: usize) -> &[f32] {
    if audio_16k.len() <= pad_samples.saturating_mul(2) {
        return audio_16k;
    }
    let Some(first) = audio_16k.iter().position(|&s| s.abs() > 0.005) else {
        return audio_16k;
    };
    let last = audio_16k
        .iter()
        .rposition(|&s| s.abs() > 0.005)
        .unwrap_or(first);
    let mut start = first.saturating_sub(pad_samples);
    let mut end = (last + 1 + pad_samples).min(audio_16k.len());
    if end - start < 3_200 {
        end = (start + 3_200).min(audio_16k.len());
        start = end.saturating_sub(3_200);
    }
    &audio_16k[start..end]
}

/// Resolve an optional per-line Kokoro voice override against `session_voice`.
///
/// Validates syntax via [`is_valid_kokoro_voice_spec`] and blend weight parsing via
/// [`parse_voice_spec`]; when `available_voices` is `Some`, also verifies every referenced voice
/// exists in the loaded Kokoro pack. Invalid or omitted values fall back cleanly to
/// `session_voice`.
pub fn resolve_line_voice(
    override_voice: Option<&str>,
    session_voice: &str,
    available_voices: Option<&BTreeSet<String>>,
) -> String {
    if let Some(raw) = override_voice {
        let spec = raw.trim();
        if !spec.is_empty() && is_valid_kokoro_voice_spec(spec) {
            let valid = match available_voices {
                Some(avail) => validate_voice_spec_available(spec, avail).is_ok(),
                None => parse_voice_spec(spec).is_ok(),
            };
            if valid {
                return spec.to_owned();
            }
        }
    }
    session_voice.to_owned()
}

/// Resolve an optional per-line speaking speed override against `session_speed`.
///
/// Finite overrides are clamped into `MIN_LIVE_SPEED..=MAX_LIVE_SPEED` (`0.5..=2.0`); missing or
/// non-finite overrides fall back to `session_speed` (also clamped).
pub fn resolve_line_speed(override_speed: Option<f32>, session_speed: f32) -> f32 {
    match override_speed {
        Some(s) if s.is_finite() => s.clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED),
        _ => session_speed.clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED),
    }
}

/// A resolved utterance queued for Kokoro synthesis with its effective `(voice, speed)`.
#[derive(Clone, Debug, PartialEq)]
pub struct QueuedUtterance {
    pub text: String,
    pub voice: String,
    pub speed: f32,
}

impl QueuedUtterance {
    /// Resolve a [`SayRequest`] against session defaults (and optional loaded voice inventory).
    ///
    /// Returns `None` if `req.text` contains no non-whitespace characters.
    pub fn from_request(
        req: &SayRequest,
        session_voice: &str,
        session_speed: f32,
        available_voices: Option<&BTreeSet<String>>,
    ) -> Option<Self> {
        let clean = req.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if clean.is_empty() {
            return None;
        }
        Some(Self {
            text: clean,
            voice: resolve_line_voice(req.voice.as_deref(), session_voice, available_voices),
            speed: resolve_line_speed(req.speed, session_speed),
        })
    }

    /// Returns `true` when two queued utterances share the exact same effective voice and speed
    /// and are safe to coalesce into a single Kokoro synthesis pass.
    #[inline]
    pub fn same_persona(&self, other: &Self) -> bool {
        self.voice == other.voice && (self.speed - other.speed).abs() < SAY_SPEED_EPSILON
    }
}

/// Pop the next utterance from `queue`, coalescing subsequent adjacent queued items ONLY while
/// they share the exact same effective `(voice, speed)` and the combined length stays
/// `<= max_chars` (matching Lowatt's `<= 280` char persona-safe intonation coalescing).
pub fn pop_coalesced_utterance(
    queue: &mut VecDeque<QueuedUtterance>,
    max_chars: usize,
) -> Option<QueuedUtterance> {
    let mut head = queue.pop_front()?;
    let limit = max_chars.max(1);
    while let Some(next) = queue.front() {
        if head.same_persona(next)
            && head.text.chars().count() + 1 + next.text.chars().count() <= limit
        {
            let nxt = queue.pop_front().expect("front exists");
            head.text.push(' ');
            head.text.push_str(&nxt.text);
        } else {
            break;
        }
    }
    Some(head)
}

/// Count spoken words in `text` (whitespace-separated tokens containing at least one alphanumeric
/// character, ignoring standalone punctuation tokens).
pub fn count_spoken_words(text: &str) -> usize {
    text.split_whitespace()
        .filter(|tok| tok.chars().any(char::is_alphanumeric))
        .count()
}

/// Number of `24 kHz` leading silence samples to prepend for `text` (`3,840` = `160 ms` for
/// `1..=6` spoken words, `0` otherwise).
#[inline]
pub fn short_line_lead_silence_samples(text: &str) -> usize {
    let words = count_spoken_words(text);
    if words > 0 && words <= SHORT_LINE_MAX_WORDS {
        SHORT_LINE_LEAD_SILENCE_SAMPLES
    } else {
        0
    }
}

/// Prepend `160 ms` (`3,840` zero `f32` samples @ `24 kHz`) before `pcm` when `text` has `1..=6`
/// spoken words; returns `pcm` unchanged for empty/punctuation-only or `>= 7`-word lines.
pub fn apply_short_line_lead_silence(text: &str, pcm: Vec<f32>) -> Vec<f32> {
    let lead = short_line_lead_silence_samples(text);
    if lead == 0 || pcm.is_empty() {
        return pcm;
    }
    let mut out = Vec::with_capacity(lead + pcm.len());
    out.resize(lead, 0.0);
    out.extend_from_slice(&pcm);
    out
}

/// Compute root-mean-square amplitude of a chunk.
#[inline]
pub fn chunk_rms(chunk: &[f32]) -> f32 {
    if chunk.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = chunk
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / (chunk.len() as f64)).sqrt() as f32
}

// ---------------------------------------------------------------------------
// Deterministic Ear state machine (unit-testable with fake VAD/EOT/ASR)
// ---------------------------------------------------------------------------

/// Action requested by [`LiveEarMachine::step_chunk`] after ingesting one `32 ms` (`512`-sample) chunk.
#[derive(Clone, Debug, PartialEq)]
pub enum EarChunkAction {
    /// No external action required on this chunk.
    None,
    /// Speech barge-in triggered (`>= 6` chunks): playback should be flushed and client notified.
    BargeIn,
    /// Periodic live partial transcript requested while user continues speaking.
    RequestPartial { audio_16k: Vec<f32> },
    /// Stage 1 silence (`384 ms`): run Smart-Turn + Parakeet and feed into [`LiveEarMachine::decide_stage1`].
    CheckStage1 { audio_16k: Vec<f32> },
    /// Stage 2 silence (`1216 ms`): run Smart-Turn and feed into [`LiveEarMachine::decide_stage2`].
    CheckStage2 { audio_16k: Vec<f32> },
    /// Hard silence cap (`2560 ms`): turn state already reset; transcribe and emit `user.final`.
    FinalizeCap { audio_16k: Vec<f32> },
}

/// Decision returned by [`LiveEarMachine::decide_stage1`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage1Decision {
    Finalize,
    HoldDanglingTail,
    HoldSmartTurn,
}

/// Pure, deterministic Ear state machine implementing Lowatt's exact pre-roll, barge-in,
/// partial-update, and 2-stage Smart-Turn endpointing rules.
#[derive(Clone, Debug, Default)]
pub struct LiveEarMachine {
    pre_roll: VecDeque<[f32; VAD_CHUNK_SAMPLES]>,
    speaking_roll: VecDeque<[f32; VAD_CHUNK_SAMPLES]>,
    turn_chunks: VecDeque<[f32; VAD_CHUNK_SAMPLES]>,
    in_speech: bool,
    onset_hits: usize,
    barge_hits: usize,
    silence_chunks: usize,
    stage1_checked: bool,
    stage2_checked: bool,
    chunks_since_partial: usize,
}

impl LiveEarMachine {
    pub fn new() -> Self {
        Self {
            pre_roll: VecDeque::with_capacity(PRE_ROLL_CHUNKS),
            speaking_roll: VecDeque::with_capacity(SPEAKING_ROLL_CHUNKS),
            turn_chunks: VecDeque::new(),
            in_speech: false,
            onset_hits: 0,
            barge_hits: 0,
            silence_chunks: 0,
            stage1_checked: false,
            stage2_checked: false,
            chunks_since_partial: 0,
        }
    }

    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    pub fn pre_roll_len(&self) -> usize {
        self.pre_roll.len()
    }

    pub fn turn_chunks_len(&self) -> usize {
        self.turn_chunks.len()
    }

    pub fn barge_hits(&self) -> usize {
        self.barge_hits
    }

    pub fn reset_barge_hits(&mut self) {
        self.barge_hits = 0;
    }

    fn snapshot_turn_audio(&self) -> Vec<f32> {
        let mut audio = Vec::with_capacity(self.turn_chunks.len() * VAD_CHUNK_SAMPLES);
        for chunk in &self.turn_chunks {
            audio.extend_from_slice(chunk);
        }
        audio
    }

    fn reset_turn(&mut self) -> Vec<f32> {
        let audio = self.snapshot_turn_audio();
        self.turn_chunks.clear();
        self.in_speech = false;
        self.onset_hits = 0;
        self.silence_chunks = 0;
        self.stage1_checked = false;
        self.stage2_checked = false;
        self.chunks_since_partial = 0;
        audio
    }

    /// Advance the Ear state machine by one `512`-sample (`32 ms` @ `16 kHz`) chunk given its
    /// Silero speech probability `prob` and whether TTS audio is currently `speaking`.
    pub fn step_chunk(
        &mut self,
        chunk: [f32; VAD_CHUNK_SAMPLES],
        prob: f32,
        speaking: bool,
    ) -> EarChunkAction {
        let rms = chunk_rms(&chunk);
        self.step_chunk_with_rms(chunk, prob, rms, speaking)
    }

    /// Same as [`Self::step_chunk`] with an explicit `rms` (convenient for unit tests).
    pub fn step_chunk_with_rms(
        &mut self,
        chunk: [f32; VAD_CHUNK_SAMPLES],
        prob: f32,
        rms: f32,
        speaking: bool,
    ) -> EarChunkAction {
        if speaking {
            if self.speaking_roll.len() >= SPEAKING_ROLL_CHUNKS {
                self.speaking_roll.pop_front();
            }
            self.speaking_roll.push_back(chunk);
            if prob >= BARGE_IN_PROB_THRESHOLD && rms >= BARGE_IN_RMS_THRESHOLD {
                self.barge_hits += 1;
                if self.barge_hits >= BARGE_IN_MIN_HITS {
                    self.barge_hits = 0;
                    self.in_speech = true;
                    self.onset_hits = 0;
                    self.silence_chunks = 0;
                    self.stage1_checked = false;
                    self.stage2_checked = false;
                    self.chunks_since_partial = 0;
                    self.turn_chunks.clear();
                    self.turn_chunks.extend(self.speaking_roll.drain(..));
                    return EarChunkAction::BargeIn;
                }
            } else {
                self.barge_hits = self.barge_hits.saturating_sub(1);
            }
            return EarChunkAction::None;
        }

        if !self.in_speech {
            if self.pre_roll.len() >= PRE_ROLL_CHUNKS {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(chunk);
            if prob >= ONSET_PROB_THRESHOLD && rms >= ONSET_RMS_THRESHOLD {
                self.onset_hits += 1;
                if self.onset_hits >= ONSET_MIN_HITS {
                    self.in_speech = true;
                    self.onset_hits = 0;
                    self.silence_chunks = 0;
                    self.stage1_checked = false;
                    self.stage2_checked = false;
                    self.chunks_since_partial = 0;
                    self.turn_chunks.clear();
                    self.turn_chunks.extend(self.pre_roll.drain(..));
                }
            } else {
                self.onset_hits = 0;
            }
            return EarChunkAction::None;
        }

        // Active user speech capture.
        self.turn_chunks.push_back(chunk);
        if self.turn_chunks.len() > MAX_TURN_CHUNKS {
            self.turn_chunks.pop_front();
        }

        let is_voice = prob >= VOICE_CONT_PROB_THRESHOLD && rms >= VOICE_CONT_RMS_THRESHOLD;
        if is_voice {
            self.silence_chunks = 0;
            self.stage1_checked = false;
            self.stage2_checked = false;
            self.chunks_since_partial += 1;
            if self.chunks_since_partial >= PARTIAL_INTERVAL_CHUNKS
                && self.turn_chunks.len() >= PARTIAL_INTERVAL_CHUNKS
            {
                self.chunks_since_partial = 0;
                return EarChunkAction::RequestPartial {
                    audio_16k: self.snapshot_turn_audio(),
                };
            }
            EarChunkAction::None
        } else {
            self.silence_chunks += 1;
            if self.silence_chunks >= MAX_SILENCE_CHUNKS {
                let audio_16k = self.reset_turn();
                EarChunkAction::FinalizeCap { audio_16k }
            } else if self.silence_chunks >= STAGE2_SILENCE_CHUNKS && !self.stage2_checked {
                self.stage2_checked = true;
                EarChunkAction::CheckStage2 {
                    audio_16k: self.snapshot_turn_audio(),
                }
            } else if self.silence_chunks >= STAGE1_SILENCE_CHUNKS && !self.stage1_checked {
                self.stage1_checked = true;
                EarChunkAction::CheckStage1 {
                    audio_16k: self.snapshot_turn_audio(),
                }
            } else {
                EarChunkAction::None
            }
        }
    }

    /// Apply the Stage-1 Smart-Turn probability and partial transcript.
    ///
    /// Finalizes and clears the turn buffer if `eot_prob >= 0.50` and the partial transcript
    /// does not end with a dangling tail word.
    pub fn decide_stage1(&mut self, eot_prob: f32, partial_text: &str) -> Stage1Decision {
        let dangling = has_dangling_tail(partial_text);
        if eot_prob >= STAGE1_EOT_THRESHOLD && !dangling {
            let _ = self.reset_turn();
            Stage1Decision::Finalize
        } else if dangling {
            Stage1Decision::HoldDanglingTail
        } else {
            Stage1Decision::HoldSmartTurn
        }
    }

    /// Apply the Stage-2 Smart-Turn probability; returns `true` (and resets the turn) when
    /// `eot_prob >= 0.30`.
    pub fn decide_stage2(&mut self, eot_prob: f32) -> bool {
        if eot_prob >= STAGE2_EOT_THRESHOLD {
            let _ = self.reset_turn();
            true
        } else {
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Live Voice metrics, config, bundle, and core
// ---------------------------------------------------------------------------

/// Atomic Prometheus counters for Live Voice sessions and turns.
#[derive(Debug, Default)]
pub struct LiveVoiceMetrics {
    sessions_total: AtomicU64,
    turns_total: AtomicU64,
    barge_ins_total: AtomicU64,
}

impl LiveVoiceMetrics {
    pub fn record_session(&self) {
        self.sessions_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_turn(&self) {
        self.turns_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_barge_in(&self) {
        self.barge_ins_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self, tts: &TtsMetrics, loaded: bool) -> String {
        let mut out = tts.render_prometheus(loaded);
        let loaded_v = u8::from(loaded);
        let _ = writeln!(
            out,
            "# HELP voice_sessions_total Total Live Voice WebSocket sessions started."
        );
        let _ = writeln!(out, "# TYPE voice_sessions_total counter");
        let _ = writeln!(
            out,
            "voice_sessions_total {}",
            self.sessions_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP voice_turns_total Total finalized user speech turns transcribed."
        );
        let _ = writeln!(out, "# TYPE voice_turns_total counter");
        let _ = writeln!(
            out,
            "voice_turns_total {}",
            self.turns_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP voice_barge_ins_total Total barge-in interruptions (VAD or bridge command)."
        );
        let _ = writeln!(out, "# TYPE voice_barge_ins_total counter");
        let _ = writeln!(
            out,
            "voice_barge_ins_total {}",
            self.barge_ins_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP voice_loaded Whether all 4 Live Voice models are resident (0 or 1)."
        );
        let _ = writeln!(out, "# TYPE voice_loaded gauge");
        let _ = writeln!(out, "voice_loaded {loaded_v}");
        out
    }
}

/// Configuration for [`LiveVoiceCore`].
#[derive(Clone, Debug)]
pub struct LiveVoiceConfig {
    pub vad_dir: PathBuf,
    pub turn_dir: PathBuf,
    pub asr_dir: PathBuf,
    pub tts_dir: PathBuf,
    pub served_id: String,
    pub default_voice: String,
    pub default_speed: f32,
    pub tts_precision: KokoroPrecision,
    pub lazy: LazyHostConfig,
}

/// All 4 Live Voice models loaded together under one [`LazyModelHost`].
pub struct LiveVoiceBundle {
    pub silero: Arc<SileroVad>,
    pub smart_turn: Arc<SmartTurnV3<MetalBackend>>,
    pub parakeet: Arc<ParakeetTdtEngine<MetalBackend>>,
    pub kokoro: Arc<KokoroEngine<MetalBackend>>,
    pub gpu_gate: Arc<Semaphore>,
    pub default_voice: String,
    pub default_speed: f32,
    pub available_voices: Arc<BTreeSet<String>>,
    pub tts_metrics: Arc<TtsMetrics>,
    pub voice_metrics: Arc<LiveVoiceMetrics>,
    pub seed_counter: Arc<AtomicU64>,
    pub init_ms: f64,
}

impl LiveVoiceBundle {
    fn resolve_session_voice(&self, preset: Option<&str>) -> Option<String> {
        let spec = preset?.trim();
        if spec.is_empty() || !is_valid_kokoro_voice_spec(spec) {
            return None;
        }
        validate_voice_spec_available(spec, &self.available_voices)
            .ok()
            .map(|()| spec.to_owned())
    }
}

/// Shared playback control between `LiveVoiceSession` (inbound commands/VAD) and the background
/// Kokoro synthesis + real-time PCM streaming task.
struct PlaybackControl {
    speaking: AtomicBool,
    speak_gen: AtomicU64,
    queue: StdMutex<VecDeque<QueuedUtterance>>,
    cancel_notify: Notify,
}

impl PlaybackControl {
    fn new() -> Self {
        Self {
            speaking: AtomicBool::new(false),
            speak_gen: AtomicU64::new(0),
            queue: StdMutex::new(VecDeque::new()),
            cancel_notify: Notify::new(),
        }
    }

    fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::Acquire)
    }

    /// Flush queued utterances and cancel any active synthesis/streaming; returns `true` if
    /// playback was active at the moment of flush.
    fn flush(&self) -> bool {
        self.speak_gen.fetch_add(1, Ordering::SeqCst);
        {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.clear();
        }
        let was_active = self.speaking.swap(false, Ordering::SeqCst);
        self.cancel_notify.notify_waiters();
        was_active
    }
}

/// Active per-WebSocket Live Voice session implementing [`VoiceSession`].
pub struct LiveVoiceSession {
    silero: Arc<SileroVad>,
    smart_turn: Arc<SmartTurnV3<MetalBackend>>,
    parakeet: Arc<ParakeetTdtEngine<MetalBackend>>,
    kokoro: Arc<KokoroEngine<MetalBackend>>,
    gpu_gate: Arc<Semaphore>,
    tts_metrics: Arc<TtsMetrics>,
    voice_metrics: Arc<LiveVoiceMetrics>,
    seed_counter: Arc<AtomicU64>,
    outbound: VoiceOutbound,
    resampler: RationalResampler,
    pcm_16k_remainder: Vec<f32>,
    vad_state: SileroVadState,
    ear: LiveEarMachine,
    playback: Arc<PlaybackControl>,
    speak_task: Option<JoinHandle<()>>,
    active_voice: String,
    available_voices: Arc<BTreeSet<String>>,
    speed: f32,
    frame_samples: usize,
}

impl LiveVoiceSession {
    async fn flush_playback(&mut self, notify_client: bool) -> Result<(), String> {
        let was_active = self.playback.flush();
        self.ear.reset_barge_hits();
        if notify_client && was_active {
            self.voice_metrics.record_barge_in();
            self.outbound.send_barge_in().await?;
            self.outbound.send_state(VoiceState::Listening).await?;
        }
        Ok(())
    }

    fn enqueue_say(&mut self, req: SayRequest) {
        let Some(utterance) = QueuedUtterance::from_request(
            &req,
            &self.active_voice,
            self.speed,
            Some(&self.available_voices),
        ) else {
            return;
        };
        {
            let mut q = self
                .playback
                .queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            q.push_back(utterance);
        }
        let needs_spawn = self
            .speak_task
            .as_ref()
            .is_none_or(tokio::task::JoinHandle::is_finished);
        if needs_spawn {
            let playback = Arc::clone(&self.playback);
            let kokoro = Arc::clone(&self.kokoro);
            let gpu_gate = Arc::clone(&self.gpu_gate);
            let tts_metrics = Arc::clone(&self.tts_metrics);
            let seed_counter = Arc::clone(&self.seed_counter);
            let outbound = self.outbound.clone();
            let frame_samples = self.frame_samples;
            self.speak_task = Some(tokio::spawn(async move {
                drain_say_queue(
                    playback,
                    kokoro,
                    gpu_gate,
                    tts_metrics,
                    seed_counter,
                    outbound,
                    frame_samples,
                )
                .await;
            }));
        }
    }

    async fn run_smart_turn(&self, audio_16k: Vec<f32>) -> Result<f32, String> {
        let _permit = self
            .gpu_gate
            .acquire()
            .await
            .map_err(|_| "live voice GPU gate closed".to_owned())?;
        let smart_turn = Arc::clone(&self.smart_turn);
        tokio::task::spawn_blocking(move || {
            let start = audio_16k.len().saturating_sub(SMART_TURN_MAX_SAMPLES);
            let tail = &audio_16k[start..];
            smart_turn
                .predict_audio(tail)
                .map(|p| p.probability)
                .map_err(|e| format!("Smart-Turn v3 failed: {e}"))
        })
        .await
        .map_err(|e| format!("Smart-Turn worker failed: {e}"))?
    }

    async fn run_parakeet(&self, audio_16k: Vec<f32>) -> Result<String, String> {
        let _permit = self
            .gpu_gate
            .acquire()
            .await
            .map_err(|_| "live voice GPU gate closed".to_owned())?;
        let parakeet = Arc::clone(&self.parakeet);
        tokio::task::spawn_blocking(move || {
            let clipped = trim_silence_for_asr(&audio_16k, ASR_TRIM_PAD_SAMPLES);
            if clipped.is_empty() {
                return Ok(String::new());
            }
            parakeet
                .transcribe_16k(clipped)
                .map(|r| r.text.split_whitespace().collect::<Vec<_>>().join(" "))
                .map_err(|e| format!("Parakeet ASR failed: {e}"))
        })
        .await
        .map_err(|e| format!("Parakeet worker failed: {e}"))?
    }
}

async fn drain_say_queue(
    playback: Arc<PlaybackControl>,
    kokoro: Arc<KokoroEngine<MetalBackend>>,
    gpu_gate: Arc<Semaphore>,
    tts_metrics: Arc<TtsMetrics>,
    seed_counter: Arc<AtomicU64>,
    outbound: VoiceOutbound,
    frame_samples: usize,
) {
    let mut last_gen = playback.speak_gen.load(Ordering::SeqCst);
    let frame_dur = Duration::from_secs_f64(frame_samples as f64 / f64::from(KOKORO_SAMPLE_RATE));

    loop {
        let next_utt = {
            let mut q = playback.queue.lock().unwrap_or_else(|e| e.into_inner());
            pop_coalesced_utterance(&mut q, SAY_COALESCE_MAX_CHARS)
        };
        let Some(utt) = next_utt else {
            break;
        };

        let my_gen = playback.speak_gen.load(Ordering::SeqCst);
        last_gen = my_gen;
        playback.speaking.store(true, Ordering::SeqCst);

        if outbound.send_state(VoiceState::Speaking).await.is_err() {
            playback.speaking.store(false, Ordering::SeqCst);
            return;
        }
        if outbound
            .send_assistant_transcript(utt.text.clone(), true)
            .await
            .is_err()
        {
            playback.speaking.store(false, Ordering::SeqCst);
            return;
        }

        let Ok((phoneme_spans, spoken)) =
            prepare_speech_spans(&utt.text, utt.speed, SpeechInputFormat::Text, true)
        else {
            continue;
        };

        let segments = {
            let Ok(_permit) = gpu_gate.acquire().await else {
                playback.speaking.store(false, Ordering::SeqCst);
                return;
            };
            if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                continue;
            }
            let kokoro = Arc::clone(&kokoro);
            let voice = utt.voice.clone();
            let seed_base = seed_counter.fetch_add(1, Ordering::Relaxed);
            match tokio::task::spawn_blocking(move || {
                synthesize_kokoro_spans(&kokoro, &phoneme_spans, &voice, seed_base)
            })
            .await
            {
                Ok(Ok(segs)) => segs,
                _ => continue,
            }
        };

        if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
            continue;
        }
        if segments.is_empty() {
            continue;
        }

        let joined = apply_short_line_lead_silence(
            &spoken,
            join_segments_with_breath_pause(&segments, KOKORO_SAMPLE_RATE, DEFAULT_BREATH_PAUSE_MS),
        );
        tts_metrics.record_request(joined.len());

        let mut frames_sent: usize = 0;
        let mut next_deadline = Instant::now();
        let mut padded_chunk = vec![0.0_f32; frame_samples];

        for chunk in joined.chunks(frame_samples) {
            if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                break;
            }

            if frames_sent >= 2 {
                let now = Instant::now();
                if next_deadline > now {
                    let delay = next_deadline - now;
                    tokio::select! {
                        biased;
                        _ = playback.cancel_notify.notified() => {
                            if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                                break;
                            }
                        }
                        _ = tokio::time::sleep(delay) => {}
                    }
                    if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                        break;
                    }
                }
                let now_after = Instant::now();
                next_deadline = (next_deadline + frame_dur).max(now_after);
            }

            let bytes = if chunk.len() == frame_samples {
                f32_to_pcm16_le(chunk)
            } else {
                padded_chunk[..chunk.len()].copy_from_slice(chunk);
                padded_chunk[chunk.len()..].fill(0.0);
                f32_to_pcm16_le(&padded_chunk)
            };

            if outbound.send_pcm(bytes).await.is_err() {
                playback.speaking.store(false, Ordering::SeqCst);
                return;
            }
            frames_sent += 1;
            if frames_sent == 2 {
                // Lead-in burst of 2 frames fills client AudioWorklet prebuffer;
                // subsequent frames pace strictly at 1.0x real-time.
                next_deadline = Instant::now() + frame_dur;
            }
        }

        if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
            break;
        }
    }

    let queue_empty = playback
        .queue
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_empty();
    if queue_empty && playback.speak_gen.load(Ordering::SeqCst) == last_gen {
        playback.speaking.store(false, Ordering::SeqCst);
        let _ = outbound.send_state(VoiceState::Listening).await;
    }
}

impl VoiceSession for LiveVoiceSession {
    async fn on_pcm(&mut self, pcm_le_bytes: Vec<u8>) -> Result<(), String> {
        if pcm_le_bytes.len() < 2 {
            return Ok(());
        }
        let sample_count = pcm_le_bytes.len() / 2;
        let mut f24 = Vec::with_capacity(sample_count);
        let (pairs, _) = pcm_le_bytes[..sample_count * 2].as_chunks::<2>();
        for &pair in pairs {
            let s = i16::from_le_bytes(pair);
            f24.push(f32::from(s) / 32_768.0);
        }
        self.resampler
            .process_chunk_into(&f24, &mut self.pcm_16k_remainder);

        let mut offset = 0usize;
        while offset + VAD_CHUNK_SAMPLES <= self.pcm_16k_remainder.len() {
            let chunk: [f32; VAD_CHUNK_SAMPLES] = self.pcm_16k_remainder
                [offset..offset + VAD_CHUNK_SAMPLES]
                .try_into()
                .expect("exact 512 slice");
            offset += VAD_CHUNK_SAMPLES;

            let prob = self.silero.step_frame_512(&mut self.vad_state, &chunk);
            let speaking = self.playback.is_speaking();
            let action = self.ear.step_chunk(chunk, prob, speaking);

            match action {
                EarChunkAction::None => {}
                EarChunkAction::BargeIn => {
                    self.flush_playback(true).await?;
                }
                EarChunkAction::RequestPartial { audio_16k } => {
                    let partial = self.run_parakeet(audio_16k).await?;
                    if !partial.is_empty() {
                        self.outbound.send_user_partial(partial).await?;
                    }
                }
                EarChunkAction::CheckStage1 { audio_16k } => {
                    let eot_prob = self.run_smart_turn(audio_16k.clone()).await?;
                    let partial = self.run_parakeet(audio_16k).await?;
                    match self.ear.decide_stage1(eot_prob, &partial) {
                        Stage1Decision::Finalize => {
                            if !partial.is_empty() {
                                self.voice_metrics.record_turn();
                                self.outbound.send_user_final(partial, true).await?;
                            }
                        }
                        Stage1Decision::HoldDanglingTail | Stage1Decision::HoldSmartTurn => {
                            if !partial.is_empty() {
                                self.outbound.send_user_partial(partial).await?;
                            }
                        }
                    }
                }
                EarChunkAction::CheckStage2 { audio_16k } => {
                    let eot_prob = self.run_smart_turn(audio_16k.clone()).await?;
                    if self.ear.decide_stage2(eot_prob) {
                        let text = self.run_parakeet(audio_16k).await?;
                        if !text.is_empty() {
                            self.voice_metrics.record_turn();
                            self.outbound.send_user_final(text, true).await?;
                        }
                    }
                }
                EarChunkAction::FinalizeCap { audio_16k } => {
                    let text = self.run_parakeet(audio_16k).await?;
                    if !text.is_empty() {
                        self.voice_metrics.record_turn();
                        self.outbound.send_user_final(text, true).await?;
                    }
                }
            }
        }
        if offset > 0 {
            self.pcm_16k_remainder.drain(..offset);
        }
        Ok(())
    }

    async fn on_say(&mut self, req: SayRequest) -> Result<(), String> {
        self.enqueue_say(req);
        Ok(())
    }

    async fn on_context_cue(&mut self, req: SayRequest) -> Result<(), String> {
        self.enqueue_say(req);
        Ok(())
    }

    async fn on_barge_in(&mut self) -> Result<(), String> {
        self.flush_playback(true).await
    }

    async fn on_approval_state(&mut self, _pending: bool) -> Result<(), String> {
        Ok(())
    }

    async fn on_close(&mut self) {
        let _ = self.playback.flush();
        if let Some(handle) = self.speak_task.take() {
            handle.abort();
            let _ = handle.await;
        }
    }
}

impl VoiceSessionEngine for LiveVoiceBundle {
    type Session = LiveVoiceSession;

    async fn start_session(
        &self,
        start: SessionStart,
        outbound: VoiceOutbound,
    ) -> Result<Self::Session, String> {
        let in_rate = if start.sample_rate == 0 {
            KOKORO_SAMPLE_RATE
        } else {
            start.sample_rate
        };
        let resampler = RationalResampler::from_rates(in_rate, 16_000)
            .map_err(|e| format!("invalid session sample_rate {in_rate}: {e}"))?;
        let active_voice = self
            .resolve_session_voice(start.voice_preset.as_deref())
            .unwrap_or_else(|| self.default_voice.clone());
        let frame_samples = if start.frame_samples == 0 {
            DEFAULT_TTS_STREAM_FRAME_SAMPLES
        } else {
            start.frame_samples.clamp(480, 4_800)
        };

        self.voice_metrics.record_session();
        outbound.send_state(VoiceState::Listening).await?;

        Ok(LiveVoiceSession {
            silero: Arc::clone(&self.silero),
            smart_turn: Arc::clone(&self.smart_turn),
            parakeet: Arc::clone(&self.parakeet),
            kokoro: Arc::clone(&self.kokoro),
            gpu_gate: Arc::clone(&self.gpu_gate),
            tts_metrics: Arc::clone(&self.tts_metrics),
            voice_metrics: Arc::clone(&self.voice_metrics),
            seed_counter: Arc::clone(&self.seed_counter),
            outbound,
            resampler,
            pcm_16k_remainder: Vec::with_capacity(VAD_CHUNK_SAMPLES * 4),
            vad_state: SileroVadState::new(),
            ear: LiveEarMachine::new(),
            playback: Arc::new(PlaybackControl::new()),
            speak_task: None,
            active_voice,
            available_voices: Arc::clone(&self.available_voices),
            speed: self.default_speed,
            frame_samples,
        })
    }
}

/// Lifecycle-managed 4-model Live Voice serving core (`/ws` + `/v1/audio/speech` + `/health`).
pub struct LiveVoiceCore {
    served_id: String,
    default_voice: String,
    default_speed: f32,
    tts_precision: KokoroPrecision,
    available_voices: Arc<BTreeSet<String>>,
    host: Arc<LazyModelHost<LiveVoiceBundle>>,
    tts_metrics: Arc<TtsMetrics>,
    voice_metrics: Arc<LiveVoiceMetrics>,
    stopping: AtomicBool,
}

impl LiveVoiceCore {
    /// Admit all 4 packs header-only and construct a lazy/eager [`LiveVoiceCore`] without
    /// loading weights yet.
    pub fn from_config(cfg: LiveVoiceConfig) -> Result<Self, String> {
        admit_silero(&cfg.vad_dir).map_err(|e| format!("--vad pack refused: {e}"))?;
        admit_smart_turn(&cfg.turn_dir).map_err(|e| format!("--turn pack refused: {e}"))?;
        speech_conformer::bill_dir(&cfg.asr_dir, ParakeetBillParams::default())
            .map_err(|e| format!("--asr pack refused: {e}"))?;
        let kokoro_adm =
            admit_kokoro_dir(&cfg.tts_dir).map_err(|e| format!("--tts pack refused: {e}"))?;

        let available_voices: Arc<BTreeSet<String>> =
            Arc::new(kokoro_adm.voice_names.iter().cloned().collect());
        validate_voice_spec_available(&cfg.default_voice, &available_voices)
            .map_err(|e| format!("invalid --live-voice: {e}"))?;

        let default_speed = cfg.default_speed.clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED);
        let tts_metrics = Arc::new(TtsMetrics::default());
        let voice_metrics = Arc::new(LiveVoiceMetrics::default());
        let seed_counter = Arc::new(AtomicU64::new(0x11CE_2026_1203));

        let vad_dir = cfg.vad_dir.clone();
        let turn_dir = cfg.turn_dir.clone();
        let asr_dir = cfg.asr_dir.clone();
        let tts_dir = cfg.tts_dir.clone();
        let tts_precision = cfg.tts_precision;
        let loader_voice = cfg.default_voice.clone();
        let loader_voices = Arc::clone(&available_voices);
        let loader_tts_metrics = Arc::clone(&tts_metrics);
        let loader_voice_metrics = Arc::clone(&voice_metrics);
        let loader_seed = Arc::clone(&seed_counter);

        let host = Arc::new(LazyModelHost::new_blocking(cfg.lazy, move || {
            let t0 = Instant::now();
            let backend =
                Arc::new(gpu_rt::metal().map_err(|e| format!("Metal backend init failed: {e}"))?);
            let silero = Arc::new(
                SileroVad::load(&vad_dir).map_err(|e| format!("Silero VAD load failed: {e}"))?,
            );
            let smart_turn = Arc::new(
                SmartTurnV3::load(&turn_dir, Arc::clone(&backend))
                    .map_err(|e| format!("Smart-Turn v3 load failed: {e}"))?,
            );
            let parakeet = Arc::new(
                ParakeetTdtEngine::load_bf16(&asr_dir, Arc::clone(&backend))
                    .map_err(|e| format!("Parakeet-TDT load failed: {e}"))?,
            );
            let kokoro = Arc::new(
                KokoroEngine::load(&tts_dir, tts_precision, backend)
                    .map_err(|e| format!("Kokoro-82M load failed: {e}"))?,
            );
            let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
            Ok(LiveVoiceBundle {
                silero,
                smart_turn,
                parakeet,
                kokoro,
                gpu_gate: Arc::new(Semaphore::new(1)),
                default_voice: loader_voice.clone(),
                default_speed,
                available_voices: Arc::clone(&loader_voices),
                tts_metrics: Arc::clone(&loader_tts_metrics),
                voice_metrics: Arc::clone(&loader_voice_metrics),
                seed_counter: Arc::clone(&loader_seed),
                init_ms,
            })
        }));

        Ok(Self {
            served_id: cfg.served_id,
            default_voice: cfg.default_voice,
            default_speed,
            tts_precision,
            available_voices,
            host,
            tts_metrics,
            voice_metrics,
            stopping: AtomicBool::new(false),
        })
    }

    pub fn served_id(&self) -> &str {
        &self.served_id
    }

    pub fn default_voice(&self) -> &str {
        &self.default_voice
    }

    pub fn default_speed(&self) -> f32 {
        self.default_speed
    }

    pub fn tts_precision_str(&self) -> &'static str {
        match self.tts_precision {
            KokoroPrecision::Bf16 => "bf16",
            KokoroPrecision::F32 => "f32",
        }
    }

    pub fn host(&self) -> &Arc<LazyModelHost<LiveVoiceBundle>> {
        &self.host
    }

    pub fn status(&self) -> LazyHostStatus {
        self.host.status()
    }

    pub async fn warm_if_eager(&self) -> Result<(), String> {
        self.host.warm_if_eager().await
    }

    pub fn spawn_reaper(
        &self,
        poll_interval: Duration,
        shutdown_rx: watch::Receiver<bool>,
    ) -> JoinHandle<()> {
        self.host.spawn_reaper(poll_interval, shutdown_rx)
    }

    pub fn set_stopping(&self) {
        self.stopping.store(true, Ordering::Release);
    }

    pub fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    pub fn force_unload(&self) -> bool {
        self.host.force_unload()
    }

    pub fn render_prometheus(&self) -> String {
        self.voice_metrics
            .render_prometheus(&self.tts_metrics, self.host.status().loaded)
    }

    /// Synthesize speech through the shared `LiveVoiceBundle.kokoro` for `POST /v1/audio/speech`.
    pub async fn synthesize_speech(&self, req: SpeechRequest) -> Result<SpeechOutput, TtsError> {
        if self.is_stopping() {
            return Err(TtsError::ShuttingDown);
        }
        let voice = req
            .voice
            .as_deref()
            .unwrap_or(&self.default_voice)
            .trim()
            .to_owned();
        validate_voice_spec_available(&voice, &self.available_voices)?;

        let speed = req
            .speed
            .unwrap_or(self.default_speed)
            .clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED);
        let (phoneme_spans, spoken_text) =
            prepare_speech_spans(&req.input, speed, req.input_format, req.normalize)?;

        let lease = self.host.acquire().await.map_err(TtsError::Engine)?;
        let gpu_gate = Arc::clone(&lease.gpu_gate);
        let _permit = gpu_gate
            .acquire()
            .await
            .map_err(|_| TtsError::ShuttingDown)?;

        let seed_base = lease.seed_counter.fetch_add(1, Ordering::Relaxed);
        let response_format = req.response_format;
        let kokoro = Arc::clone(&lease.kokoro);
        let output = tokio::task::spawn_blocking(move || -> Result<SpeechOutput, TtsError> {
            let segments = synthesize_kokoro_spans(&kokoro, &phoneme_spans, &voice, seed_base)?;
            Ok(encode_speech_output(
                &segments,
                response_format,
                spoken_text,
            ))
        })
        .await
        .map_err(|e| TtsError::Engine(format!("TTS worker task failed: {e}")))??;

        self.tts_metrics.record_request(output.samples_count);
        Ok(output)
    }
}

// ---------------------------------------------------------------------------
// Combined HTTP + WebSocket router for `--voice-live`
// ---------------------------------------------------------------------------

/// Shared Axum state for `--voice-live` HTTP routes.
pub struct LiveVoiceAppState {
    pub core: Arc<LiveVoiceCore>,
    pub key: Option<ApiKey>,
    pub max_body_bytes: usize,
}

impl LiveVoiceAppState {
    pub fn new(core: Arc<LiveVoiceCore>, key: Option<ApiKey>) -> Self {
        Self {
            core,
            key,
            max_body_bytes: BODY_LIMIT,
        }
    }

    pub fn with_max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.max_body_bytes = max_body_bytes;
        self
    }
}

/// Build the combined `--voice-live` Axum router mounting `/ws` alongside
/// `POST /v1/audio/speech`, `GET /health`, `GET /v1/models`, and `GET /metrics`.
pub fn live_voice_router(state: Arc<LiveVoiceAppState>) -> Router {
    let ws = voice_ws_router_with_auth(Arc::clone(state.core.host()), state.key.clone());
    ws.merge(Router::new().fallback(dispatch_http).with_state(state))
}

enum LiveHttpRoute {
    Health,
    Models,
    Model(String),
    Speech,
    Metrics,
}

async fn dispatch_http(
    State(state): State<Arc<LiveVoiceAppState>>,
    req: Request,
) -> Response<Body> {
    if !auth::authorized(state.key.as_ref(), req.headers()) {
        let mut resp = error::response(&ApiError::invalid_api_key());
        if *req.method() == Method::HEAD {
            *resp.body_mut() = Body::empty();
        }
        return resp;
    }

    let path = req.uri().path().to_owned();
    let method = req.method().clone();
    let (allow, route) = match path.as_str() {
        "/health" => ("GET", LiveHttpRoute::Health),
        "/v1/models" => ("GET", LiveHttpRoute::Models),
        "/v1/audio/speech" => ("POST", LiveHttpRoute::Speech),
        "/metrics" => ("GET", LiveHttpRoute::Metrics),
        p if p.starts_with("/v1/models/") && p.len() > "/v1/models/".len() => (
            "GET",
            LiveHttpRoute::Model(p["/v1/models/".len()..].to_owned()),
        ),
        _ => return error::response(&ApiError::not_found(&path)),
    };

    if method.as_str() != allow {
        return error::method_not_allowed(method.as_str(), allow);
    }

    match route {
        LiveHttpRoute::Health => {
            let st = state.core.status();
            let body = json!({
                "ok": st.last_error.is_none(),
                "mode": "live",
                "model": state.core.served_id(),
                "voice": state.core.default_voice(),
                "speed": state.core.default_speed(),
                "ttsDtype": state.core.tts_precision_str(),
                "loaded": st.loaded,
                "lazy": st.lazy,
                "idleUnloadSecs": st.idle_unload_secs.unwrap_or(0),
                "activeLeases": st.active_leases,
                "loadCount": st.load_count,
                "unloadCount": st.unload_count,
                "error": st.last_error,
            });
            json_response(200, &body)
        }
        LiveHttpRoute::Models => {
            let body = json!({
                "object": "list",
                "data": [model_row(state.core.served_id())],
            });
            json_response(200, &body)
        }
        LiveHttpRoute::Model(id) => {
            if id == state.core.served_id() {
                json_response(200, &model_row(state.core.served_id()))
            } else {
                error::response(&ApiError::model_not_found(&id))
            }
        }
        LiveHttpRoute::Metrics => {
            let page = state.core.render_prometheus();
            let mut resp = Response::new(Body::from(page));
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
            );
            resp
        }
        LiveHttpRoute::Speech => {
            let limit = state.max_body_bytes;
            let body = match axum::body::to_bytes(req.into_body(), limit).await {
                Ok(b) => b,
                Err(e) => return error::response(&body_read_error(&e, limit)),
            };
            let parsed = match parse_speech_body(&body) {
                Ok(p) => p,
                Err(e) => return error::response(&e),
            };
            match state.core.synthesize_speech(parsed.req).await {
                Ok(out) => speech_audio_response(out),
                Err(e) => tts_error_response(e),
            }
        }
    }
}
