#![forbid(unsafe_code)]
//! 4-model Live Voice serving core (`--voice-live`):
//! Silero VAD (`vad_16k`) + Smart-Turn v3 + Parakeet-TDT-0.6B-v2 BF16 + Kokoro-82M.
//!
//! Drop-in zero-Python replacement for Lowatt's `:8998` live voice sidecar:
//! - `/ws`: Lowatt `HaruBackend` WebSocket protocol with always-on Silero VAD, 512 ms pre-speech
//!   roll, adaptive speech barge-in (`>= 6` chunks / `~192 ms`), 2-stage Smart-Turn v3
//!   endpointing (`384 ms` / `480 ms` adaptive Stage-1 -> `1216 ms` -> `2560 ms` hard cap) +
//!   dangling-punctuation/tail guard, atomic `voice-trace.jsonl` telemetry, Parakeet-TDT partials
//!   & finals, and Kokoro-82M paced `24 kHz` Int16 LE streaming playback.
//! - `POST /v1/audio/speech`, `GET /health`, `GET /v1/models`, `GET /metrics` mounted on the
//!   same Axum router sharing the single [`LazyModelHost<LiveVoiceBundle>`].

use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use audio_dsp::resample::RationalResampler;
use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, Response, header};
use chat::types::ApiError;
use gpu_rt::MetalBackend;
use serde_json::{Value, json};
use speech_conformer::{ParakeetBillParams, ParakeetTdtEngine, TokenScriptMask};
use tokio::sync::{Notify, Semaphore, mpsc, watch};
use tokio::task::JoinHandle;
use tts_drama3::{
    DEFAULT_FIRST_CHUNK_FRAMES as DRAMA3_DEFAULT_FIRST_CHUNK_FRAMES,
    DEFAULT_STREAMING_INTERVAL_SECS as DRAMA3_DEFAULT_STREAMING_INTERVAL_SECS,
    DEFAULT_VOICE_NAME as DRAMA3_DEFAULT_VOICE_NAME, Drama3Engine, Drama3Request, Drama3Sampling,
    LIVE_SAMPLE_RATE as DRAMA3_LIVE_SAMPLE_RATE, NATIVE_SAMPLE_RATE as DRAMA3_NATIVE_SAMPLE_RATE,
    VoiceSpec as Drama3VoiceSpec, admit_drama3_dir,
    is_legacy_preset_alias as is_drama3_legacy_alias,
};
use tts_frontend::audio_shape::{
    DEFAULT_BREATH_PAUSE_MS, KOKORO_SAMPLE_RATE, f32_to_pcm16_le, join_segments_with_breath_pause,
};
use tts_frontend::speech_norm::is_valid_kokoro_voice_spec;
use tts_kokoro::{KokoroEngine, KokoroPrecision, admit_kokoro_dir, parse_voice_spec};
use tts_qwen3::{
    Qwen3SynthParams, Qwen3TtsEngine, SamplingConfig, VocoderPrecision, admit_qwen3_tts_dir,
};
use voice_ear_vad::{
    LiveKitTurnDetector, SILERO_CHUNK_SAMPLES, SMART_TURN_MAX_SAMPLES, SileroVad, SileroVadState,
    SmartTurnV3, TurnMessage, admit_livekit_eot, admit_silero, admit_smart_turn,
};

use crate::cli::{
    ApiKey, DEFAULT_TTS_STREAM_INTERVAL_SECS, MAX_LIVE_SPEED, MAX_TTS_STREAM_INTERVAL_SECS,
    MIN_LIVE_SPEED, MIN_TTS_STREAM_INTERVAL_SECS,
};
use crate::http::speech::{
    model_row, parse_speech_body, speech_audio_response, speech_stream_response, tts_error_response,
};
use crate::http::ws_voice::{
    SayRequest, SessionStart, VoiceOutbound, VoiceSession, VoiceSessionEngine, VoiceState,
    voice_ws_router_with_auth,
};
use crate::http::{BODY_LIMIT, auth, body_read_error, error, json_response};
use crate::lazy_host::{LazyHostConfig, LazyHostStatus, LazyModelHost};
use crate::metrics::PROMETHEUS_CONTENT_TYPE;
use crate::tts_core::{
    SpeechInputFormat, SpeechOutput, SpeechRequest, SpeechResponseFormat, TtsError, TtsMetrics,
    encode_speech_output, encode_speech_output_at_rate, prepare_drama3_text_spans,
    prepare_qwen3_text_spans, prepare_speech_spans, resolve_drama3_voice, resolve_qwen3_speaker,
    synthesize_drama3_spans, synthesize_kokoro_spans, synthesize_qwen3_spans,
    validate_qwen3_speaker_available, validate_voice_spec_available,
};

// ---------------------------------------------------------------------------
// Production Lowatt live voice timing & threshold constants
// ---------------------------------------------------------------------------

/// `512` samples @ `16 kHz` = `32 ms` per Silero VAD chunk.
pub const VAD_CHUNK_SAMPLES: usize = SILERO_CHUNK_SAMPLES;
/// Exact duration of one Silero VAD chunk in milliseconds (`512 / 16_000 s = 32 ms`).
pub const VAD_CHUNK_MS: u64 = 32;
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
/// Active utterance duration threshold (`3.0 s` = `48,000` samples @ `16 kHz`, excluding the
/// `512 ms` pre-speech roll and trailing silence) above which Stage-1 silence wait widens from
/// [`STAGE1_SILENCE_CHUNKS`] (`384 ms`) to [`STAGE1_LONG_TURN_SILENCE_CHUNKS`] (`480 ms`).
pub const STAGE1_LONG_TURN_SAMPLES: usize = 48_000;
/// Stage 1 Smart-Turn silence check for short turns (`<= 3.0 s` active audio: `12 * 32 ms = 384 ms`),
/// requires `prob >= 0.50` & non-dangling.
pub const STAGE1_SILENCE_CHUNKS: usize = 12;
/// Stage 1 Smart-Turn silence check for longer turns (`> 3.0 s` active audio: `15 * 32 ms = 480 ms`),
/// requires `prob >= 0.50` & non-dangling.
pub const STAGE1_LONG_TURN_SILENCE_CHUNKS: usize = 15;
pub const STAGE1_EOT_THRESHOLD: f32 = 0.50;
/// Stage 2 Smart-Turn silence check (`38 * 32 ms = 1216 ms`), requires `prob >= 0.30`.
pub const STAGE2_SILENCE_CHUNKS: usize = 38;
pub const STAGE2_EOT_THRESHOLD: f32 = 0.30;
/// Stage 1 Dual-EOT silence check (`12 * 32 ms = 384 ms`) when LiveKit EOT is active.
pub const DUAL_EOT_STAGE1_SILENCE_CHUNKS: usize = 12;
/// Stage 2 Dual-EOT silence check (`44 * 32 ms = 1408 ms`) when LiveKit EOT is active.
pub const DUAL_EOT_STAGE2_SILENCE_CHUNKS: usize = 44;
/// Dual-EOT Stage 1 strong LiveKit shortcut (`lk_prob >= 0.15 && eot_prob >= 0.25 && !dangling`).
pub const DUAL_EOT_STRONG_LK_PROB: f32 = 0.15;
pub const DUAL_EOT_STRONG_LK_MIN_ST: f32 = 0.25;
/// Dual-EOT Stage 2 Smart-Turn acoustic override (`eot_prob >= 0.65`).
pub const DUAL_EOT_STAGE2_ST_OVERRIDE: f32 = 0.65;
/// Rolling turn history capacity per WebSocket session for LiveKit EOT context (`4` turns).
pub const LIVEKIT_RECENT_TURNS_CAP: usize = 4;
/// Maximum prior turns included before the current user partial in LiveKit EOT context (`3` turns).
pub const LIVEKIT_CONTEXT_HISTORY_TURNS: usize = 3;
/// Hard silence cap (`80 * 32 ms = 2560 ms`).
pub const MAX_SILENCE_CHUNKS: usize = 80;
/// Environment variable overriding the default `$HOME/.lowatt/logs/latest/voice-trace.jsonl` path.
pub const LOWATT_VOICE_TRACE_PATH_ENV: &str = "LOWATT_VOICE_TRACE_PATH";
/// `"source"` field emitted in Ferro live-voice `voice-trace.jsonl` records.
pub const VOICE_TRACE_SOURCE: &str = "ferro_live";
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
/// Default outbound TTS frame size for Fish Audio Drama 3 (`3,200` samples = `133.3 ms` @ `24 kHz`).
pub const DRAMA3_DEFAULT_FRAME_SAMPLES: usize = 3_200;

const DANGLING_TAIL_WORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "so", "because", "if", "when", "while", "to", "for",
    "of", "in", "on", "at", "by", "from", "with", "into", "about", "that", "which", "who", "any",
    "new", "some", "have", "has", "had", "do", "did", "does", "my", "our", "your", "their", "this",
    "these", "those", "uh", "um", "er", "erm", "like",
];

/// Returns `true` if `text` ends with incomplete punctuation (`,`, `-`, `–`, `—`, `...`, `…`, `;`,
/// `:`) or a dangling function/conjunction/filler word suggesting the speaker is mid-thought
/// (prevents premature Stage-1 turn cutoff).
pub fn has_dangling_tail(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }

    // Check trailing incomplete punctuation BEFORE trimming punctuation.
    let punct_probe = trimmed
        .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '”' | '’'));
    if punct_probe.is_empty() {
        return false;
    }
    if punct_probe.ends_with("...") || punct_probe.ends_with([',', '-', '–', '—', '…', ';', ':'])
    {
        return true;
    }

    let clean = punct_probe
        .trim_end_matches(['.', '?', '!', ',', ';', ':', '-', '–', '—', '…'])
        .trim();
    if clean.is_empty() {
        return false;
    }
    let Some(last) = clean.split_whitespace().last() else {
        return false;
    };
    let word = last
        .trim_matches(['.', ',', '?', '!', '"', '\'', '“', '”', '‘', '’'])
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

/// Returns `true` when `path` resolves to a Smart-Turn v3.2 ONNX model (`.onnx` file or directory
/// containing an `.onnx` model without `model.safetensors`).
pub fn is_smart_turn_v32_path(path: &Path) -> bool {
    if path.is_file() {
        return path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("onnx"));
    }
    if !path.is_dir() {
        return false;
    }
    if path.join("model.safetensors").is_file()
        || path.join("model.safetensors.index.json").is_file()
    {
        return false;
    }
    if path.join("smart-turn-v3.2-cpu.onnx").is_file() {
        return true;
    }
    std::fs::read_dir(path).ok().is_some_and(|rd| {
        rd.filter_map(Result::ok).any(|e| {
            let p = e.path();
            p.is_file()
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
        })
    })
}

/// Append a non-empty conversation turn into the session's rolling 4-turn buffer.
pub fn push_recent_turn(turns: &mut VecDeque<TurnMessage>, role: &str, content: &str) {
    let clean = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.is_empty() {
        return;
    }
    turns.push_back(TurnMessage::new(role, clean));
    while turns.len() > LIVEKIT_RECENT_TURNS_CAP {
        turns.pop_front();
    }
}

/// Build the LiveKit Turn Detector message list: last `<= 3` turns from `recent_turns` followed
/// by `TurnMessage { role: "user", content: partial_txt }`.
pub fn build_livekit_context(
    recent_turns: &VecDeque<TurnMessage>,
    partial_txt: &str,
) -> Vec<TurnMessage> {
    let skip = recent_turns
        .len()
        .saturating_sub(LIVEKIT_CONTEXT_HISTORY_TURNS);
    let mut ctx: Vec<TurnMessage> = recent_turns.iter().skip(skip).cloned().collect();
    ctx.push(TurnMessage::new("user", partial_txt.trim()));
    ctx
}

/// A resolved utterance queued for TTS synthesis with its effective `(voice, speed, persona, seed)`.
#[derive(Clone, Debug, PartialEq)]
pub struct QueuedUtterance {
    pub text: String,
    pub voice: String,
    pub speed: f32,
    pub persona: Option<String>,
    pub seed: Option<u64>,
}

impl QueuedUtterance {
    /// Resolve a [`SayRequest`] for Kokoro against session defaults (and optional loaded voice
    /// inventory). Returns `None` if `req.text` contains no non-whitespace characters.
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
        let persona = req
            .persona
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        Some(Self {
            text: clean,
            voice: resolve_line_voice(req.voice.as_deref(), session_voice, available_voices),
            speed: resolve_line_speed(req.speed, session_speed),
            persona,
            seed: req.seed,
        })
    }

    /// Resolve a [`SayRequest`] for Qwen3-TTS against session defaults and speaker inventory.
    pub fn from_request_qwen3(
        req: &SayRequest,
        session_voice: &str,
        session_speed: f32,
        available_speakers: &BTreeSet<String>,
    ) -> Option<Self> {
        let clean = req.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if clean.is_empty() {
            return None;
        }
        let persona = req
            .persona
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let voice = if available_speakers.is_empty() {
            resolve_drama3_voice(req.voice.as_deref(), session_voice)
        } else {
            resolve_qwen3_speaker(req.voice.as_deref(), session_voice, available_speakers)
        };
        Some(Self {
            text: clean,
            voice,
            speed: resolve_line_speed(req.speed, session_speed),
            persona,
            seed: req.seed,
        })
    }

    /// Resolve a [`SayRequest`] for Fish Audio Drama 3 against `session_voice` (`--live-voice`),
    /// mapping legacy `haru-warm` / `af_*` / `serena` / `default` presets to `session_voice`.
    pub fn from_request_drama3(
        req: &SayRequest,
        session_voice: &str,
        session_speed: f32,
    ) -> Option<Self> {
        let clean = req.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if clean.is_empty() {
            return None;
        }
        let persona = req
            .persona
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        Some(Self {
            text: clean,
            voice: resolve_drama3_voice(req.voice.as_deref(), session_voice),
            speed: resolve_line_speed(req.speed, session_speed),
            persona,
            seed: req.seed,
        })
    }

    /// Returns `true` when two queued utterances share the exact same effective
    /// `(voice, speed, persona)`, neither pins an explicit `seed`, and they are safe to coalesce
    /// into a single synthesis pass.
    #[inline]
    pub fn same_persona(&self, other: &Self) -> bool {
        let persona_eq = match (self.persona.as_deref(), other.persona.as_deref()) {
            (None, None) => true,
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
            _ => false,
        };
        self.voice == other.voice
            && (self.speed - other.speed).abs() < SAY_SPEED_EPSILON
            && persona_eq
            && self.seed.is_none()
            && other.seed.is_none()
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
// Atomic voice-trace.jsonl logging (Lowatt contract, single-syscall O_APPEND)
// ---------------------------------------------------------------------------

/// Format `time` as an RFC-3339 / ISO-8601 UTC timestamp with millisecond precision
/// (`YYYY-MM-DDTHH:MM:SS.mmmZ`) using pure Rust `std::time` (zero external dependencies).
pub fn format_utc_iso8601(time: SystemTime) -> String {
    let dur = time.duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
    let total_secs = dur.as_secs();
    let millis = dur.subsec_millis();

    let days_since_epoch = (total_secs / 86_400) as i64;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Proleptic Gregorian civil date from Unix epoch days (1970-01-01 = day 0).
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// Snapshot of active turn timing used for EOT decisions and `turn.eot` trace records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EarTurnTiming {
    pub silence_ms: u64,
    pub speech_ms: u64,
    pub stage1_threshold_ms: u64,
}

/// Fields serialized into the `"data"` object of a `turn.eot` JSONL trace record.
#[derive(Clone, Debug, PartialEq)]
pub struct TurnEotRecord<'a> {
    pub reason: &'a str,
    pub prob: f32,
    pub eot_ms: Option<f64>,
    pub lk_prob: Option<f32>,
    pub lk_ms: Option<f64>,
    pub prediction: u8,
    pub dangling: bool,
    pub silence_ms: u64,
    pub speech_ms: u64,
    pub stage1_threshold_ms: u64,
    pub livekit_eot: bool,
    pub smart_turn_v32: bool,
    pub text: &'a str,
}

#[derive(Clone, Debug)]
enum TraceTarget {
    /// Follow `LOWATT_VOICE_TRACE_PATH` if non-empty, else `$HOME/.lowatt/logs/latest/voice-trace.jsonl`.
    Default,
    /// Write to an explicit file path (only if its parent directory already exists).
    Path(PathBuf),
    /// No-op writer; never touches the filesystem.
    Disabled,
}

/// Single-syscall atomic `O_APPEND` JSONL writer for Lowatt's `voice-trace.jsonl`.
///
/// Matches `sidecars/voice-haru/server.py` and `lowattd`'s `bridge.rs` concurrency contract:
/// - Never creates missing parent directories (`~/.lowatt/logs/latest` must already exist).
/// - Never fails or propagates I/O errors into live voice handling.
/// - Serializes one complete `\n`-terminated JSON line and writes it via a single unbuffered
///   `O_APPEND` `write_all` call so concurrent appenders never interleave.
#[derive(Clone, Debug)]
pub struct VoiceTraceWriter {
    target: TraceTarget,
}

impl Default for VoiceTraceWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceTraceWriter {
    /// Production trace writer following `LOWATT_VOICE_TRACE_PATH` or
    /// `$HOME/.lowatt/logs/latest/voice-trace.jsonl`.
    pub fn new() -> Self {
        Self {
            target: TraceTarget::Default,
        }
    }

    /// Explicit-path trace writer for deterministic tests without touching `~/.lowatt`.
    pub fn with_path(path: impl Into<PathBuf>) -> Self {
        Self {
            target: TraceTarget::Path(path.into()),
        }
    }

    /// Disabled no-op trace writer.
    pub fn disabled() -> Self {
        Self {
            target: TraceTarget::Disabled,
        }
    }

    fn resolve_path(&self) -> Option<PathBuf> {
        match &self.target {
            TraceTarget::Disabled => None,
            TraceTarget::Path(p) => Some(p.clone()),
            TraceTarget::Default => {
                if let Some(env_path) = std::env::var_os(LOWATT_VOICE_TRACE_PATH_ENV)
                    && !env_path.is_empty()
                {
                    return Some(PathBuf::from(env_path));
                }
                let home = std::env::var_os("HOME")?;
                if home.is_empty() {
                    return None;
                }
                Some(
                    PathBuf::from(home)
                        .join(".lowatt")
                        .join("logs")
                        .join("latest")
                        .join("voice-trace.jsonl"),
                )
            }
        }
    }

    /// Append one structured JSONL event record atomically. Silently no-ops if disabled, if the
    /// parent directory does not exist, or on any I/O error.
    pub fn write_event(&self, event: &str, data: Value) {
        let Some(path) = self.resolve_path() else {
            return;
        };
        if !path.parent().is_some_and(Path::is_dir) {
            return;
        }
        let entry = json!({
            "ts": format_utc_iso8601(SystemTime::now()),
            "source": VOICE_TRACE_SOURCE,
            "event": event,
            "data": data,
        });
        let Ok(mut payload) = serde_json::to_vec(&entry) else {
            return;
        };
        payload.push(b'\n');

        let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) else {
            return;
        };
        let _ = file.write_all(&payload);
    }

    /// Emit a `turn.eot` trace record matching Lowatt's schema (with Dual-EOT v2 fields).
    pub fn record_turn_eot(&self, rec: &TurnEotRecord<'_>) {
        let round4 = |v: f32| -> f64 {
            if v.is_finite() {
                (f64::from(v) * 10_000.0).round() / 10_000.0
            } else {
                0.0
            }
        };
        let round1 = |v: f64| -> f64 {
            if v.is_finite() {
                (v * 10.0).round() / 10.0
            } else {
                0.0
            }
        };
        let prob = round4(rec.prob);
        let eot_ms = rec.eot_ms.map(round1);
        let lk_prob = rec.lk_prob.map(round4);
        let lk_ms = rec.lk_ms.map(round1);
        self.write_event(
            "turn.eot",
            json!({
                "reason": rec.reason,
                "prob": prob,
                "eotProb": prob,
                "eotMs": eot_ms,
                "lkProb": lk_prob,
                "lkMs": lk_ms,
                "prediction": rec.prediction,
                "dangling": rec.dangling,
                "silenceMs": rec.silence_ms,
                "speechMs": rec.speech_ms,
                "stage1ThresholdMs": rec.stage1_threshold_ms,
                "livekitEot": rec.livekit_eot,
                "smartTurnV32": rec.smart_turn_v32,
                "text": rec.text,
            }),
        );
    }

    /// Emit a `session.start` trace record (legacy signature; delegates to [`Self::record_session_start_v2`]).
    #[allow(clippy::too_many_arguments)]
    pub fn record_session_start(
        &self,
        bot_id: Option<&str>,
        bot_name: Option<&str>,
        voice: &str,
        speed: f32,
        sample_rate: u32,
        frame_samples: usize,
        init_ms: f64,
    ) {
        self.record_session_start_v2(
            bot_id,
            bot_name,
            voice,
            speed,
            sample_rate,
            frame_samples,
            init_ms,
            false,
            false,
            "kokoro",
        );
    }

    /// Emit a `session.start` trace record including Voice v2 capability metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn record_session_start_v2(
        &self,
        bot_id: Option<&str>,
        bot_name: Option<&str>,
        voice: &str,
        speed: f32,
        sample_rate: u32,
        frame_samples: usize,
        init_ms: f64,
        livekit_eot: bool,
        smart_turn_v32: bool,
        tts_engine: &str,
    ) {
        self.record_session_start_v3(
            bot_id,
            bot_name,
            voice,
            speed,
            sample_rate,
            frame_samples,
            init_ms,
            livekit_eot,
            smart_turn_v32,
            tts_engine,
            None,
            0,
        );
    }

    /// Emit a `session.start` trace record including Voice v2 capabilities and optional STT
    /// language script-mask metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn record_session_start_v3(
        &self,
        bot_id: Option<&str>,
        bot_name: Option<&str>,
        voice: &str,
        speed: f32,
        sample_rate: u32,
        frame_samples: usize,
        init_ms: f64,
        livekit_eot: bool,
        smart_turn_v32: bool,
        tts_engine: &str,
        stt_languages: Option<&[String]>,
        stt_masked_tokens: usize,
    ) {
        let init_ms_rounded = if init_ms.is_finite() {
            (init_ms * 10.0).round() / 10.0
        } else {
            0.0
        };
        let speed_rounded = if speed.is_finite() {
            (f64::from(speed) * 1_000.0).round() / 1_000.0
        } else {
            1.0
        };
        self.write_event(
            "session.start",
            json!({
                "botId": bot_id,
                "botName": bot_name,
                "mode": "live",
                "voice": voice,
                "speed": speed_rounded,
                "sampleRate": sample_rate,
                "frameSamples": frame_samples,
                "initMs": init_ms_rounded,
                "livekitEot": livekit_eot,
                "smartTurnV32": smart_turn_v32,
                "ttsEngine": tts_engine,
                "sttLanguages": stt_languages,
                "sttMaskedTokens": stt_masked_tokens,
            }),
        );
    }

    /// Emit a `tts.done` trace record with TTFA and engine metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn record_tts_done(
        &self,
        tts_engine: &str,
        voice: &str,
        persona: Option<&str>,
        ttfa_ms: Option<f64>,
        total_ms: f64,
        samples: usize,
        frames_sent: usize,
        cancelled: bool,
        livekit_eot: bool,
        smart_turn_v32: bool,
        text: &str,
    ) {
        let round1 = |v: f64| -> f64 {
            if v.is_finite() {
                (v * 10.0).round() / 10.0
            } else {
                0.0
            }
        };
        self.write_event(
            "tts.done",
            json!({
                "ttsEngine": tts_engine,
                "voice": voice,
                "persona": persona,
                "ttfaMs": ttfa_ms.map(round1),
                "totalMs": round1(total_ms),
                "samples": samples,
                "framesSent": frames_sent,
                "cancelled": cancelled,
                "livekitEot": livekit_eot,
                "smartTurnV32": smart_turn_v32,
                "text": text,
            }),
        );
    }

    /// Emit a `barge_in` trace record.
    pub fn record_barge_in(&self, initiator: &str, was_active: bool) {
        self.write_event(
            "barge_in",
            json!({
                "initiator": initiator,
                "wasActive": was_active,
            }),
        );
    }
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
    /// Stage 1 silence (`384 ms` for short turns `<= 3.0 s`, `480 ms` for longer turns `> 3.0 s`):
    /// run Smart-Turn + Parakeet and feed into [`LiveEarMachine::decide_stage1`].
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

/// Decision returned by [`LiveEarMachine::decide_dual_stage1`] when LiveKit EOT is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualStage1Decision {
    Finalize,
    HoldDanglingTail,
    HoldLiveKit,
    HoldSmartTurn,
}

/// Pure, deterministic Ear state machine implementing Lowatt's exact pre-roll, barge-in,
/// partial-update, Smart-Turn / Dual-EOT (Smart-Turn v3.2 + LiveKit) endpointing, and atomic
/// `turn.eot` trace logging.
#[derive(Clone, Debug)]
pub struct LiveEarMachine {
    pre_roll: VecDeque<[f32; VAD_CHUNK_SAMPLES]>,
    speaking_roll: VecDeque<[f32; VAD_CHUNK_SAMPLES]>,
    turn_chunks: VecDeque<[f32; VAD_CHUNK_SAMPLES]>,
    in_speech: bool,
    onset_hits: usize,
    barge_hits: usize,
    active_speech_chunks: usize,
    silence_chunks: usize,
    stage1_checked: bool,
    stage2_checked: bool,
    chunks_since_partial: usize,
    last_finalized_timing: EarTurnTiming,
    dual_eot_mode: bool,
    smart_turn_v32: bool,
    trace: VoiceTraceWriter,
}

impl Default for LiveEarMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveEarMachine {
    /// Create a fresh Ear state machine with filesystem tracing disabled (safe for unit tests).
    pub fn new() -> Self {
        Self::with_trace(VoiceTraceWriter::disabled())
    }

    /// Create a fresh Ear state machine emitting `turn.eot` records to `trace`.
    pub fn with_trace(trace: VoiceTraceWriter) -> Self {
        Self {
            pre_roll: VecDeque::with_capacity(PRE_ROLL_CHUNKS),
            speaking_roll: VecDeque::with_capacity(SPEAKING_ROLL_CHUNKS),
            turn_chunks: VecDeque::new(),
            in_speech: false,
            onset_hits: 0,
            barge_hits: 0,
            active_speech_chunks: 0,
            silence_chunks: 0,
            stage1_checked: false,
            stage2_checked: false,
            chunks_since_partial: 0,
            last_finalized_timing: EarTurnTiming::default(),
            dual_eot_mode: false,
            smart_turn_v32: false,
            trace,
        }
    }

    /// Enable or disable Dual-EOT mode (Stage-1 = `12` chunks / `384 ms`, Stage-2 = `44` chunks /
    /// `1,408 ms`, hard cap = `80` chunks / `2,560 ms`, `reason = "max_silence_cap"`) and record
    /// whether Smart-Turn v3.2 is active.
    pub fn with_dual_eot(mut self, dual_eot_mode: bool, smart_turn_v32: bool) -> Self {
        self.dual_eot_mode = dual_eot_mode;
        self.smart_turn_v32 = smart_turn_v32;
        self
    }

    pub fn dual_eot_mode(&self) -> bool {
        self.dual_eot_mode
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

    /// Active utterance chunks accumulated since speech onset (excluding pre-speech roll silence
    /// and current trailing silence).
    pub fn active_speech_chunks(&self) -> usize {
        self.active_speech_chunks
    }

    /// Active utterance audio samples at `16 kHz` (excluding pre-speech roll and trailing silence).
    pub fn active_speech_samples(&self) -> usize {
        self.active_speech_chunks.saturating_mul(VAD_CHUNK_SAMPLES)
    }

    /// Current Stage-1 silence threshold in `32 ms` chunks:
    /// - In Dual-EOT mode (`--livekit-eot` enabled): `12` (`384 ms`).
    /// - In Smart-Turn-only mode: `12` (`384 ms`) for short turns (`<= 48,000` samples / `<= 3.0 s`),
    ///   `15` (`480 ms`) for longer turns (`> 48,000` samples / `> 3.0 s`).
    pub fn stage1_silence_chunks(&self) -> usize {
        if self.dual_eot_mode {
            DUAL_EOT_STAGE1_SILENCE_CHUNKS
        } else if self.active_speech_samples() > STAGE1_LONG_TURN_SAMPLES {
            STAGE1_LONG_TURN_SILENCE_CHUNKS
        } else {
            STAGE1_SILENCE_CHUNKS
        }
    }

    /// Current Stage-2 silence threshold in `32 ms` chunks:
    /// `44` (`1,408 ms`) in Dual-EOT mode, `38` (`1,216 ms`) in Smart-Turn-only mode.
    pub fn stage2_silence_chunks(&self) -> usize {
        if self.dual_eot_mode {
            DUAL_EOT_STAGE2_SILENCE_CHUNKS
        } else {
            STAGE2_SILENCE_CHUNKS
        }
    }

    /// Snapshot of the current active turn's silence, speech, and Stage-1 threshold durations (ms).
    pub fn turn_timing(&self) -> EarTurnTiming {
        EarTurnTiming {
            silence_ms: (self.silence_chunks as u64).saturating_mul(VAD_CHUNK_MS),
            speech_ms: (self.active_speech_chunks as u64).saturating_mul(VAD_CHUNK_MS),
            stage1_threshold_ms: (self.stage1_silence_chunks() as u64).saturating_mul(VAD_CHUNK_MS),
        }
    }

    /// Timing captured immediately before the most recent turn reset (e.g. [`EarChunkAction::FinalizeCap`]).
    pub fn last_finalized_timing(&self) -> EarTurnTiming {
        self.last_finalized_timing
    }

    /// Emit the `turn.eot` trace record for a hard-cap finalization (`"max_silence_cap"` in
    /// Dual-EOT mode, `"hard_cap"` in Smart-Turn-only mode).
    pub fn trace_hard_cap(&self, text: &str) {
        let timing = self.last_finalized_timing;
        let reason = if self.dual_eot_mode {
            "max_silence_cap"
        } else {
            "hard_cap"
        };
        self.trace.record_turn_eot(&TurnEotRecord {
            reason,
            prob: 1.0,
            eot_ms: None,
            lk_prob: None,
            lk_ms: None,
            prediction: 1,
            dangling: has_dangling_tail(text),
            silence_ms: timing.silence_ms,
            speech_ms: timing.speech_ms,
            stage1_threshold_ms: timing.stage1_threshold_ms,
            livekit_eot: self.dual_eot_mode,
            smart_turn_v32: self.smart_turn_v32,
            text,
        });
    }

    fn snapshot_turn_audio(&self) -> Vec<f32> {
        let mut audio = Vec::with_capacity(self.turn_chunks.len() * VAD_CHUNK_SAMPLES);
        for chunk in &self.turn_chunks {
            audio.extend_from_slice(chunk);
        }
        audio
    }

    fn reset_turn(&mut self) -> Vec<f32> {
        self.last_finalized_timing = self.turn_timing();
        let audio = self.snapshot_turn_audio();
        self.turn_chunks.clear();
        self.in_speech = false;
        self.onset_hits = 0;
        self.active_speech_chunks = 0;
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
                    self.active_speech_chunks = BARGE_IN_MIN_HITS;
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
                    self.active_speech_chunks = ONSET_MIN_HITS;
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
            self.active_speech_chunks = self
                .active_speech_chunks
                .saturating_add(self.silence_chunks.saturating_add(1))
                .min(MAX_TURN_CHUNKS);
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
            let stage1_chunks = self.stage1_silence_chunks();
            let stage2_chunks = self.stage2_silence_chunks();
            if self.silence_chunks >= MAX_SILENCE_CHUNKS {
                let audio_16k = self.reset_turn();
                EarChunkAction::FinalizeCap { audio_16k }
            } else if self.silence_chunks >= stage2_chunks && !self.stage2_checked {
                self.stage2_checked = true;
                EarChunkAction::CheckStage2 {
                    audio_16k: self.snapshot_turn_audio(),
                }
            } else if self.silence_chunks >= stage1_chunks && !self.stage1_checked {
                self.stage1_checked = true;
                EarChunkAction::CheckStage1 {
                    audio_16k: self.snapshot_turn_audio(),
                }
            } else {
                EarChunkAction::None
            }
        }
    }

    /// Apply the Stage-1 Smart-Turn probability and partial transcript, emitting a `turn.eot`
    /// trace record for both commit (`stage1_smart_turn`) and hold (`stage1_dangling` /
    /// `stage1_eot_wait`) decisions.
    ///
    /// Finalizes and clears the turn buffer if `eot_prob >= 0.50` and the partial transcript
    /// does not end with incomplete punctuation or a dangling tail word.
    pub fn decide_stage1(&mut self, eot_prob: f32, partial_text: &str) -> Stage1Decision {
        self.decide_stage1_timed(eot_prob, None, partial_text)
    }

    /// Same as [`Self::decide_stage1`] with optional Smart-Turn inference latency (`eot_ms`).
    pub fn decide_stage1_timed(
        &mut self,
        eot_prob: f32,
        eot_ms: Option<f64>,
        partial_text: &str,
    ) -> Stage1Decision {
        let timing = self.turn_timing();
        let dangling = has_dangling_tail(partial_text);
        let prediction = u8::from(eot_prob >= STAGE1_EOT_THRESHOLD);
        let (decision, reason) = if eot_prob >= STAGE1_EOT_THRESHOLD && !dangling {
            let _ = self.reset_turn();
            (Stage1Decision::Finalize, "stage1_smart_turn")
        } else if dangling {
            (Stage1Decision::HoldDanglingTail, "stage1_dangling")
        } else {
            (Stage1Decision::HoldSmartTurn, "stage1_eot_wait")
        };
        self.trace.record_turn_eot(&TurnEotRecord {
            reason,
            prob: eot_prob,
            eot_ms,
            lk_prob: None,
            lk_ms: None,
            prediction,
            dangling,
            silence_ms: timing.silence_ms,
            speech_ms: timing.speech_ms,
            stage1_threshold_ms: timing.stage1_threshold_ms,
            livekit_eot: false,
            smart_turn_v32: self.smart_turn_v32,
            text: partial_text,
        });
        decision
    }

    /// Apply Dual-EOT Stage-1 gating (Smart-Turn v3.2 + LiveKit Turn Detector):
    /// - Finalizes (`"smart_turn_livekit_stage1"`) if `!dangling` AND
    ///   `(eot_prob >= 0.50 && lk_prob >= lk_threshold)` OR
    ///   `(lk_prob >= 0.15 && eot_prob >= 0.25)`.
    /// - Otherwise holds with `"dangling_tail"` | `"livekit_hold"` | `"smart_turn_hold"`.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_dual_stage1(
        &mut self,
        eot_prob: f32,
        eot_ms: Option<f64>,
        lk_prob: f32,
        lk_ms: Option<f64>,
        lk_threshold: f32,
        partial_text: &str,
    ) -> DualStage1Decision {
        let timing = self.turn_timing();
        let dangling = has_dangling_tail(partial_text);
        let should_finalize = !dangling
            && ((eot_prob >= STAGE1_EOT_THRESHOLD && lk_prob >= lk_threshold)
                || (lk_prob >= DUAL_EOT_STRONG_LK_PROB && eot_prob >= DUAL_EOT_STRONG_LK_MIN_ST));
        let prediction = u8::from(should_finalize);
        let (decision, reason) = if should_finalize {
            let _ = self.reset_turn();
            (DualStage1Decision::Finalize, "smart_turn_livekit_stage1")
        } else if dangling {
            (DualStage1Decision::HoldDanglingTail, "dangling_tail")
        } else if eot_prob >= STAGE1_EOT_THRESHOLD && lk_prob < lk_threshold {
            (DualStage1Decision::HoldLiveKit, "livekit_hold")
        } else {
            (DualStage1Decision::HoldSmartTurn, "smart_turn_hold")
        };
        self.trace.record_turn_eot(&TurnEotRecord {
            reason,
            prob: eot_prob,
            eot_ms,
            lk_prob: Some(lk_prob),
            lk_ms,
            prediction,
            dangling,
            silence_ms: timing.silence_ms,
            speech_ms: timing.speech_ms,
            stage1_threshold_ms: timing.stage1_threshold_ms,
            livekit_eot: true,
            smart_turn_v32: self.smart_turn_v32,
            text: partial_text,
        });
        decision
    }

    /// Apply the Stage-2 Smart-Turn probability; returns `true` (and resets the turn) when
    /// `eot_prob >= 0.30`. Emits a `turn.eot` trace record with empty text (use
    /// [`Self::decide_stage2_with_text`] when a transcript is available).
    pub fn decide_stage2(&mut self, eot_prob: f32) -> bool {
        self.decide_stage2_with_text(eot_prob, "")
    }

    /// Apply the Stage-2 Smart-Turn probability and record `turn.eot` with `text`
    /// (`stage2_smart_turn` on commit, `stage2_eot_wait` on hold).
    pub fn decide_stage2_with_text(&mut self, eot_prob: f32, text: &str) -> bool {
        self.decide_stage2_timed(eot_prob, None, text)
    }

    /// Same as [`Self::decide_stage2_with_text`] with optional Smart-Turn inference latency (`eot_ms`).
    pub fn decide_stage2_timed(&mut self, eot_prob: f32, eot_ms: Option<f64>, text: &str) -> bool {
        let timing = self.turn_timing();
        let prediction = u8::from(eot_prob >= STAGE2_EOT_THRESHOLD);
        let committed = eot_prob >= STAGE2_EOT_THRESHOLD;
        let reason = if committed {
            let _ = self.reset_turn();
            "stage2_smart_turn"
        } else {
            "stage2_eot_wait"
        };
        self.trace.record_turn_eot(&TurnEotRecord {
            reason,
            prob: eot_prob,
            eot_ms,
            lk_prob: None,
            lk_ms: None,
            prediction,
            dangling: has_dangling_tail(text),
            silence_ms: timing.silence_ms,
            speech_ms: timing.speech_ms,
            stage1_threshold_ms: timing.stage1_threshold_ms,
            livekit_eot: false,
            smart_turn_v32: self.smart_turn_v32,
            text,
        });
        committed
    }

    /// Apply Dual-EOT Stage-2 gating (`44` silence chunks ≈ `1.408 s`):
    /// - Finalizes (`"smart_turn_livekit_stage2"`) if `(eot_prob >= 0.30 && lk_prob >= lk_threshold * 0.5)`
    ///   OR `eot_prob >= 0.65`.
    /// - Otherwise holds with `"stage2_hold"`.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_dual_stage2(
        &mut self,
        eot_prob: f32,
        eot_ms: Option<f64>,
        lk_prob: f32,
        lk_ms: Option<f64>,
        lk_threshold: f32,
        text: &str,
    ) -> bool {
        let timing = self.turn_timing();
        let committed = (eot_prob >= STAGE2_EOT_THRESHOLD && lk_prob >= lk_threshold * 0.5)
            || eot_prob >= DUAL_EOT_STAGE2_ST_OVERRIDE;
        let prediction = u8::from(committed);
        let reason = if committed {
            let _ = self.reset_turn();
            "smart_turn_livekit_stage2"
        } else {
            "stage2_hold"
        };
        self.trace.record_turn_eot(&TurnEotRecord {
            reason,
            prob: eot_prob,
            eot_ms,
            lk_prob: Some(lk_prob),
            lk_ms,
            prediction,
            dangling: has_dangling_tail(text),
            silence_ms: timing.silence_ms,
            speech_ms: timing.speech_ms,
            stage1_threshold_ms: timing.stage1_threshold_ms,
            livekit_eot: true,
            smart_turn_v32: self.smart_turn_v32,
            text,
        });
        committed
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

/// TTS backend hosted inside [`LiveVoiceBundle`]: Fish Audio Drama 3, streaming Qwen3-TTS, or Kokoro-82M.
#[derive(Clone)]
pub enum LiveTtsEngine {
    Kokoro(Arc<KokoroEngine<MetalBackend>>),
    Qwen3(Arc<StdMutex<Qwen3TtsEngine<MetalBackend>>>),
    Drama3(Arc<StdMutex<Drama3Engine<MetalBackend>>>),
}

impl LiveTtsEngine {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Kokoro(_) => "kokoro",
            Self::Qwen3(_) => "qwen3_tts",
            Self::Drama3(_) => "fish_drama3",
        }
    }

    pub fn is_qwen3(&self) -> bool {
        matches!(self, Self::Qwen3(_))
    }

    pub fn is_drama3(&self) -> bool {
        matches!(self, Self::Drama3(_))
    }

    pub fn tts_kind(&self) -> crate::boot::TtsKind {
        match self {
            Self::Drama3(_) => crate::boot::TtsKind::Drama3,
            Self::Qwen3(_) => crate::boot::TtsKind::Qwen3Tts,
            Self::Kokoro(_) => crate::boot::TtsKind::Kokoro,
        }
    }
}

/// Configuration for [`LiveVoiceCore`].
#[derive(Clone, Debug)]
pub struct LiveVoiceConfig {
    pub vad_dir: PathBuf,
    pub turn_dir: PathBuf,
    pub livekit_eot_dir: Option<PathBuf>,
    pub asr_dir: PathBuf,
    pub tts_dir: PathBuf,
    pub served_id: String,
    pub default_voice: String,
    pub default_speed: f32,
    pub tts_precision: KokoroPrecision,
    pub qwen3_vocoder_precision: VocoderPrecision,
    pub tts_stream_interval_secs: f32,
    pub trace_path: Option<PathBuf>,
    pub lazy: LazyHostConfig,
}

/// All Live Voice models loaded together under one [`LazyModelHost`].
pub struct LiveVoiceBundle {
    pub silero: Arc<SileroVad>,
    pub smart_turn: Arc<SmartTurnV3<MetalBackend>>,
    pub livekit_eot: Option<Arc<LiveKitTurnDetector<MetalBackend>>>,
    pub parakeet: Arc<ParakeetTdtEngine<MetalBackend>>,
    pub tts: LiveTtsEngine,
    pub gpu_gate: Arc<Semaphore>,
    pub default_voice: String,
    pub default_speed: f32,
    pub tts_stream_interval_secs: f32,
    pub smart_turn_v32: bool,
    pub available_voices: Arc<BTreeSet<String>>,
    pub tts_metrics: Arc<TtsMetrics>,
    pub voice_metrics: Arc<LiveVoiceMetrics>,
    pub seed_counter: Arc<AtomicU64>,
    pub trace: VoiceTraceWriter,
    pub init_ms: f64,
}

impl LiveVoiceBundle {
    fn resolve_session_voice(&self, preset: Option<&str>) -> Option<String> {
        let spec = preset?.trim();
        if spec.is_empty() {
            return None;
        }
        match &self.tts {
            LiveTtsEngine::Drama3(_) => {
                if spec.contains(':') || spec.contains(',') || is_drama3_legacy_alias(spec) {
                    None
                } else {
                    Some(spec.to_owned())
                }
            }
            LiveTtsEngine::Qwen3(_) => {
                if self.available_voices.is_empty() {
                    if spec.contains(':') || spec.contains(',') || is_drama3_legacy_alias(spec) {
                        None
                    } else {
                        Some(spec.to_owned())
                    }
                } else {
                    validate_qwen3_speaker_available(spec, &self.available_voices).ok()
                }
            }
            LiveTtsEngine::Kokoro(_) => {
                if !is_valid_kokoro_voice_spec(spec) {
                    return None;
                }
                validate_voice_spec_available(spec, &self.available_voices)
                    .ok()
                    .map(|()| spec.to_owned())
            }
        }
    }
}

/// Shared playback control between `LiveVoiceSession` (inbound commands/VAD) and the background
/// TTS synthesis + real-time PCM streaming task.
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
    livekit_eot: Option<Arc<LiveKitTurnDetector<MetalBackend>>>,
    parakeet: Arc<ParakeetTdtEngine<MetalBackend>>,
    stt_mask: Option<Arc<TokenScriptMask>>,
    tts: LiveTtsEngine,
    gpu_gate: Arc<Semaphore>,
    tts_metrics: Arc<TtsMetrics>,
    voice_metrics: Arc<LiveVoiceMetrics>,
    seed_counter: Arc<AtomicU64>,
    outbound: VoiceOutbound,
    resampler: RationalResampler,
    pcm_16k_remainder: Vec<f32>,
    vad_state: SileroVadState,
    ear: LiveEarMachine,
    recent_turns: Arc<StdMutex<VecDeque<TurnMessage>>>,
    playback: Arc<PlaybackControl>,
    speak_task: Option<JoinHandle<()>>,
    active_voice: String,
    available_voices: Arc<BTreeSet<String>>,
    speed: f32,
    tts_stream_interval_secs: f32,
    smart_turn_v32: bool,
    frame_samples: usize,
    trace: VoiceTraceWriter,
}

impl LiveVoiceSession {
    async fn flush_playback(&mut self, notify_client: bool, initiator: &str) -> Result<(), String> {
        let was_active = self.playback.flush();
        self.ear.reset_barge_hits();
        self.trace.record_barge_in(initiator, was_active);
        if notify_client && was_active {
            self.voice_metrics.record_barge_in();
            self.outbound.send_barge_in().await?;
            self.outbound.send_state(VoiceState::Listening).await?;
        }
        Ok(())
    }

    fn record_user_turn(&self, text: &str) {
        let mut turns = self.recent_turns.lock().unwrap_or_else(|e| e.into_inner());
        push_recent_turn(&mut turns, "user", text);
    }

    fn enqueue_say(&mut self, req: SayRequest) {
        let maybe_utt = match &self.tts {
            LiveTtsEngine::Drama3(_) => {
                QueuedUtterance::from_request_drama3(&req, &self.active_voice, self.speed)
            }
            LiveTtsEngine::Qwen3(_) => QueuedUtterance::from_request_qwen3(
                &req,
                &self.active_voice,
                self.speed,
                &self.available_voices,
            ),
            LiveTtsEngine::Kokoro(_) => QueuedUtterance::from_request(
                &req,
                &self.active_voice,
                self.speed,
                Some(&self.available_voices),
            ),
        };
        let Some(utterance) = maybe_utt else {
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
            let tts = self.tts.clone();
            let gpu_gate = Arc::clone(&self.gpu_gate);
            let tts_metrics = Arc::clone(&self.tts_metrics);
            let seed_counter = Arc::clone(&self.seed_counter);
            let recent_turns = Arc::clone(&self.recent_turns);
            let outbound = self.outbound.clone();
            let trace = self.trace.clone();
            let frame_samples = self.frame_samples;
            let stream_interval_secs = self.tts_stream_interval_secs;
            let has_livekit = self.livekit_eot.is_some();
            let smart_turn_v32 = self.smart_turn_v32;
            self.speak_task = Some(tokio::spawn(async move {
                drain_say_queue(
                    playback,
                    tts,
                    gpu_gate,
                    tts_metrics,
                    seed_counter,
                    recent_turns,
                    outbound,
                    trace,
                    frame_samples,
                    stream_interval_secs,
                    has_livekit,
                    smart_turn_v32,
                )
                .await;
            }));
        }
    }

    async fn run_smart_turn(&self, audio_16k: Vec<f32>) -> Result<(f32, f64), String> {
        let _permit = self
            .gpu_gate
            .acquire()
            .await
            .map_err(|_| "live voice GPU gate closed".to_owned())?;
        let smart_turn = Arc::clone(&self.smart_turn);
        tokio::task::spawn_blocking(move || {
            let t0 = Instant::now();
            let start = audio_16k.len().saturating_sub(SMART_TURN_MAX_SAMPLES);
            let tail = &audio_16k[start..];
            let pred = smart_turn
                .predict_audio(tail)
                .map_err(|e| format!("Smart-Turn v3 failed: {e}"))?;
            Ok((pred.probability, t0.elapsed().as_secs_f64() * 1000.0))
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
        let stt_mask = self.stt_mask.as_ref().map(Arc::clone);
        tokio::task::spawn_blocking(move || {
            let clipped = trim_silence_for_asr(&audio_16k, ASR_TRIM_PAD_SAMPLES);
            if clipped.is_empty() {
                return Ok(String::new());
            }
            parakeet
                .transcribe_16k_with_mask(clipped, stt_mask.as_deref())
                .map(|r| r.text.split_whitespace().collect::<Vec<_>>().join(" "))
                .map_err(|e| format!("Parakeet ASR failed: {e}"))
        })
        .await
        .map_err(|e| format!("Parakeet worker failed: {e}"))?
    }

    /// Run Smart-Turn v3.2 + Parakeet ASR + LiveKit Turn Detector cleanly in a single GPU-gated
    /// blocking task (overlapping CPU mel extraction with zero extra thread hops).
    async fn run_dual_eot_eval(
        &self,
        audio_16k: Vec<f32>,
        livekit: Arc<LiveKitTurnDetector<MetalBackend>>,
    ) -> Result<(f32, f64, String, f32, f64, f32), String> {
        let history: Vec<TurnMessage> = {
            let turns = self.recent_turns.lock().unwrap_or_else(|e| e.into_inner());
            let skip = turns.len().saturating_sub(LIVEKIT_CONTEXT_HISTORY_TURNS);
            turns.iter().skip(skip).cloned().collect()
        };
        let _permit = self
            .gpu_gate
            .acquire()
            .await
            .map_err(|_| "live voice GPU gate closed".to_owned())?;
        let smart_turn = Arc::clone(&self.smart_turn);
        let parakeet = Arc::clone(&self.parakeet);
        let stt_mask = self.stt_mask.as_ref().map(Arc::clone);
        tokio::task::spawn_blocking(move || {
            let t_st = Instant::now();
            let start = audio_16k.len().saturating_sub(SMART_TURN_MAX_SAMPLES);
            let tail = &audio_16k[start..];
            let st_pred = smart_turn
                .predict_audio(tail)
                .map_err(|e| format!("Smart-Turn failed: {e}"))?;
            let eot_ms = t_st.elapsed().as_secs_f64() * 1000.0;

            let clipped = trim_silence_for_asr(&audio_16k, ASR_TRIM_PAD_SAMPLES);
            let partial = if clipped.is_empty() {
                String::new()
            } else {
                parakeet
                    .transcribe_16k_with_mask(clipped, stt_mask.as_deref())
                    .map(|r| r.text.split_whitespace().collect::<Vec<_>>().join(" "))
                    .map_err(|e| format!("Parakeet ASR failed: {e}"))?
            };

            let lk_thr = livekit.default_threshold();
            let (lk_prob, lk_ms) = if partial.is_empty() {
                (0.0_f32, 0.0_f64)
            } else {
                let mut msgs = history;
                msgs.push(TurnMessage::new("user", partial.as_str()));
                let lk_pred = livekit
                    .predict_turn_probability(&msgs)
                    .map_err(|e| format!("LiveKit EOT failed: {e}"))?;
                (lk_pred.probability, lk_pred.elapsed_ms)
            };

            Ok((st_pred.probability, eot_ms, partial, lk_prob, lk_ms, lk_thr))
        })
        .await
        .map_err(|e| format!("Dual-EOT worker failed: {e}"))?
    }
}

/// Pace and send one `frame_samples`-long PCM slice onto `outbound` (2-frame lead-in burst
/// immediately, then 1.0x real-time pacing checking `speak_gen` before every frame).
///
/// Returns `Ok(true)` if sent, `Ok(false)` if cancelled by `barge_in`, or `Err(())` if WS closed.
#[allow(clippy::too_many_arguments)]
async fn pace_and_send_pcm_frame(
    frame: &[f32],
    frame_samples: usize,
    padded_chunk: &mut [f32],
    playback: &PlaybackControl,
    my_gen: u64,
    outbound: &VoiceOutbound,
    frames_sent: &mut usize,
    next_deadline: &mut Instant,
    frame_dur: Duration,
) -> Result<bool, ()> {
    if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
        return Ok(false);
    }

    if *frames_sent >= 2 {
        let now = Instant::now();
        if *next_deadline > now {
            let delay = *next_deadline - now;
            tokio::select! {
                biased;
                _ = playback.cancel_notify.notified() => {
                    if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                        return Ok(false);
                    }
                }
                _ = tokio::time::sleep(delay) => {}
            }
            if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                return Ok(false);
            }
        }
        let now_after = Instant::now();
        *next_deadline = (*next_deadline + frame_dur).max(now_after);
    }

    let bytes = if frame.len() == frame_samples {
        f32_to_pcm16_le(frame)
    } else {
        padded_chunk[..frame.len()].copy_from_slice(frame);
        padded_chunk[frame.len()..].fill(0.0);
        f32_to_pcm16_le(padded_chunk)
    };

    if outbound.send_pcm(bytes).await.is_err() {
        return Err(());
    }
    *frames_sent += 1;
    if *frames_sent == 2 {
        // Lead-in burst of 2 frames fills client AudioWorklet prebuffer;
        // subsequent frames pace strictly at 1.0x real-time.
        *next_deadline = Instant::now() + frame_dur;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
async fn drain_say_queue(
    playback: Arc<PlaybackControl>,
    tts: LiveTtsEngine,
    gpu_gate: Arc<Semaphore>,
    tts_metrics: Arc<TtsMetrics>,
    seed_counter: Arc<AtomicU64>,
    recent_turns: Arc<StdMutex<VecDeque<TurnMessage>>>,
    outbound: VoiceOutbound,
    trace: VoiceTraceWriter,
    frame_samples: usize,
    stream_interval_secs: f32,
    has_livekit: bool,
    smart_turn_v32: bool,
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

        let t_say = Instant::now();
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
        {
            let mut turns = recent_turns.lock().unwrap_or_else(|e| e.into_inner());
            push_recent_turn(&mut turns, "assistant", &utt.text);
        }

        let mut frames_sent: usize = 0;
        let mut next_deadline = Instant::now();
        let mut padded_chunk = vec![0.0_f32; frame_samples];

        match &tts {
            LiveTtsEngine::Drama3(drama3) => {
                let Ok((text_spans, spoken)) =
                    prepare_drama3_text_spans(&utt.text, SpeechInputFormat::Text, true)
                else {
                    continue;
                };
                let lead_silence = short_line_lead_silence_samples(&spoken);

                let Ok(permit) = Arc::clone(&gpu_gate).acquire_owned().await else {
                    playback.speaking.store(false, Ordering::SeqCst);
                    return;
                };
                if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                    drop(permit);
                    continue;
                }

                let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel::<Vec<f32>>();
                let drama3_worker = Arc::clone(drama3);
                let playback_worker = Arc::clone(&playback);
                let voice = utt.voice.clone();
                let seed_base = utt
                    .seed
                    .unwrap_or_else(|| seed_counter.fetch_add(1, Ordering::Relaxed));
                let interval = if stream_interval_secs.is_finite() {
                    stream_interval_secs
                        .clamp(MIN_TTS_STREAM_INTERVAL_SECS, MAX_TTS_STREAM_INTERVAL_SECS)
                } else {
                    DRAMA3_DEFAULT_STREAMING_INTERVAL_SECS
                };

                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let mut eng = drama3_worker.lock().unwrap_or_else(|e| e.into_inner());
                    for (idx, span_text) in text_spans.iter().enumerate() {
                        if playback_worker.speak_gen.load(Ordering::Acquire) != my_gen {
                            break;
                        }
                        let seed = seed_base
                            .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        let mut dreq = Drama3Request::new(span_text.clone());
                        dreq.voice = Drama3VoiceSpec::Named(voice.clone());
                        dreq.sample_rate = DRAMA3_LIVE_SAMPLE_RATE;
                        dreq.first_chunk_frames = DRAMA3_DEFAULT_FIRST_CHUNK_FRAMES;
                        dreq.streaming_interval_secs = interval;
                        dreq.sampling = Drama3Sampling {
                            seed,
                            ..Default::default()
                        };
                        let cancel_pb = Arc::clone(&playback_worker);
                        let res = eng.synthesize_streaming(
                            &dreq,
                            |pcm_chunk| {
                                if pcm_chunk.is_empty() {
                                    return true;
                                }
                                chunk_tx.send(pcm_chunk.to_vec()).is_ok()
                            },
                            move || cancel_pb.speak_gen.load(Ordering::Acquire) != my_gen,
                        );
                        if res.is_err()
                            || playback_worker.speak_gen.load(Ordering::Acquire) != my_gen
                        {
                            break;
                        }
                        if idx + 1 < text_spans.len() {
                            let pause_samples = (DRAMA3_LIVE_SAMPLE_RATE as usize)
                                * (DEFAULT_BREATH_PAUSE_MS as usize)
                                / 1_000;
                            if chunk_tx.send(vec![0.0_f32; pause_samples]).is_err() {
                                break;
                            }
                        }
                    }
                });

                let mut sample_buf: Vec<f32> = Vec::with_capacity(frame_samples * 8);
                let mut prepended_lead = false;
                let mut ttfa_ms: Option<f64> = None;
                let mut total_samples: usize = 0;
                let mut cancelled = false;
                let mut ws_closed = false;

                loop {
                    if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                        cancelled = true;
                        break;
                    }
                    let maybe_chunk = tokio::select! {
                        biased;
                        _ = playback.cancel_notify.notified() => {
                            if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                                cancelled = true;
                                break;
                            }
                            continue;
                        }
                        msg = chunk_rx.recv() => msg,
                    };
                    let Some(chunk) = maybe_chunk else {
                        break;
                    };
                    if !prepended_lead {
                        prepended_lead = true;
                        if lead_silence > 0 {
                            sample_buf.resize(lead_silence, 0.0);
                        }
                    }
                    sample_buf.extend_from_slice(&chunk);

                    let mut offset = 0usize;
                    while offset + frame_samples <= sample_buf.len() {
                        match pace_and_send_pcm_frame(
                            &sample_buf[offset..offset + frame_samples],
                            frame_samples,
                            &mut padded_chunk,
                            &playback,
                            my_gen,
                            &outbound,
                            &mut frames_sent,
                            &mut next_deadline,
                            frame_dur,
                        )
                        .await
                        {
                            Ok(true) => {
                                if ttfa_ms.is_none() {
                                    ttfa_ms = Some(t_say.elapsed().as_secs_f64() * 1000.0);
                                }
                                total_samples += frame_samples;
                                offset += frame_samples;
                            }
                            Ok(false) => {
                                cancelled = true;
                                break;
                            }
                            Err(()) => {
                                ws_closed = true;
                                break;
                            }
                        }
                    }
                    if offset > 0 {
                        sample_buf.drain(..offset);
                    }
                    if cancelled || ws_closed {
                        break;
                    }
                }

                drop(chunk_rx);

                if !cancelled && !ws_closed && !sample_buf.is_empty() {
                    match pace_and_send_pcm_frame(
                        &sample_buf,
                        frame_samples,
                        &mut padded_chunk,
                        &playback,
                        my_gen,
                        &outbound,
                        &mut frames_sent,
                        &mut next_deadline,
                        frame_dur,
                    )
                    .await
                    {
                        Ok(true) => {
                            if ttfa_ms.is_none() {
                                ttfa_ms = Some(t_say.elapsed().as_secs_f64() * 1000.0);
                            }
                            total_samples += sample_buf.len();
                        }
                        Ok(false) => cancelled = true,
                        Err(()) => ws_closed = true,
                    }
                }

                if total_samples > 0 {
                    tts_metrics.record_request(total_samples);
                }
                trace.record_tts_done(
                    "fish_drama3",
                    &utt.voice,
                    utt.persona.as_deref(),
                    ttfa_ms,
                    t_say.elapsed().as_secs_f64() * 1000.0,
                    total_samples,
                    frames_sent,
                    cancelled,
                    has_livekit,
                    smart_turn_v32,
                    &utt.text,
                );

                if ws_closed {
                    playback.speaking.store(false, Ordering::SeqCst);
                    return;
                }
                if cancelled || playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                    break;
                }
            }
            LiveTtsEngine::Qwen3(qwen3) => {
                let Ok((text_spans, spoken)) =
                    prepare_qwen3_text_spans(&utt.text, SpeechInputFormat::Text, true)
                else {
                    continue;
                };
                let lead_silence = short_line_lead_silence_samples(&spoken);

                let Ok(permit) = Arc::clone(&gpu_gate).acquire_owned().await else {
                    playback.speaking.store(false, Ordering::SeqCst);
                    return;
                };
                if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                    drop(permit);
                    continue;
                }

                let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel::<Vec<f32>>();
                let qwen3_worker = Arc::clone(qwen3);
                let playback_worker = Arc::clone(&playback);
                let speaker = utt.voice.clone();
                let persona = utt.persona.clone();
                let seed_base = utt
                    .seed
                    .unwrap_or_else(|| seed_counter.fetch_add(1, Ordering::Relaxed));
                let interval = if stream_interval_secs.is_finite() {
                    stream_interval_secs
                        .clamp(MIN_TTS_STREAM_INTERVAL_SECS, MAX_TTS_STREAM_INTERVAL_SECS)
                } else {
                    DEFAULT_TTS_STREAM_INTERVAL_SECS
                };

                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let mut eng = qwen3_worker.lock().unwrap_or_else(|e| e.into_inner());
                    for (idx, span_text) in text_spans.iter().enumerate() {
                        if playback_worker.speak_gen.load(Ordering::Acquire) != my_gen {
                            break;
                        }
                        let seed = seed_base
                            .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        let mut params = Qwen3SynthParams::new(span_text.clone());
                        params.speaker = speaker.clone();
                        params.persona = persona.clone();
                        params.streaming_interval_secs = interval;
                        params.sampling = SamplingConfig::natural(seed);
                        let cancel_pb = Arc::clone(&playback_worker);
                        let res = eng.synthesize_streaming(
                            &params,
                            move || cancel_pb.speak_gen.load(Ordering::Acquire) != my_gen,
                            |pcm_chunk| {
                                if pcm_chunk.is_empty() {
                                    return true;
                                }
                                chunk_tx.send(pcm_chunk.to_vec()).is_ok()
                            },
                        );
                        if res.is_err()
                            || playback_worker.speak_gen.load(Ordering::Acquire) != my_gen
                        {
                            break;
                        }
                        if idx + 1 < text_spans.len() {
                            let pause_samples = (KOKORO_SAMPLE_RATE as usize)
                                * (DEFAULT_BREATH_PAUSE_MS as usize)
                                / 1_000;
                            if chunk_tx.send(vec![0.0_f32; pause_samples]).is_err() {
                                break;
                            }
                        }
                    }
                });

                let mut sample_buf: Vec<f32> = Vec::with_capacity(frame_samples * 8);
                let mut prepended_lead = false;
                let mut ttfa_ms: Option<f64> = None;
                let mut total_samples: usize = 0;
                let mut cancelled = false;
                let mut ws_closed = false;

                loop {
                    if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                        cancelled = true;
                        break;
                    }
                    let maybe_chunk = tokio::select! {
                        biased;
                        _ = playback.cancel_notify.notified() => {
                            if playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                                cancelled = true;
                                break;
                            }
                            continue;
                        }
                        msg = chunk_rx.recv() => msg,
                    };
                    let Some(chunk) = maybe_chunk else {
                        break;
                    };
                    if !prepended_lead {
                        prepended_lead = true;
                        if lead_silence > 0 {
                            sample_buf.resize(lead_silence, 0.0);
                        }
                    }
                    sample_buf.extend_from_slice(&chunk);

                    let mut offset = 0usize;
                    while offset + frame_samples <= sample_buf.len() {
                        match pace_and_send_pcm_frame(
                            &sample_buf[offset..offset + frame_samples],
                            frame_samples,
                            &mut padded_chunk,
                            &playback,
                            my_gen,
                            &outbound,
                            &mut frames_sent,
                            &mut next_deadline,
                            frame_dur,
                        )
                        .await
                        {
                            Ok(true) => {
                                if ttfa_ms.is_none() {
                                    ttfa_ms = Some(t_say.elapsed().as_secs_f64() * 1000.0);
                                }
                                total_samples += frame_samples;
                                offset += frame_samples;
                            }
                            Ok(false) => {
                                cancelled = true;
                                break;
                            }
                            Err(()) => {
                                ws_closed = true;
                                break;
                            }
                        }
                    }
                    if offset > 0 {
                        sample_buf.drain(..offset);
                    }
                    if cancelled || ws_closed {
                        break;
                    }
                }

                drop(chunk_rx);

                if !cancelled && !ws_closed && !sample_buf.is_empty() {
                    match pace_and_send_pcm_frame(
                        &sample_buf,
                        frame_samples,
                        &mut padded_chunk,
                        &playback,
                        my_gen,
                        &outbound,
                        &mut frames_sent,
                        &mut next_deadline,
                        frame_dur,
                    )
                    .await
                    {
                        Ok(true) => {
                            if ttfa_ms.is_none() {
                                ttfa_ms = Some(t_say.elapsed().as_secs_f64() * 1000.0);
                            }
                            total_samples += sample_buf.len();
                        }
                        Ok(false) => cancelled = true,
                        Err(()) => ws_closed = true,
                    }
                }

                if total_samples > 0 {
                    tts_metrics.record_request(total_samples);
                }
                trace.record_tts_done(
                    "qwen3_tts",
                    &utt.voice,
                    utt.persona.as_deref(),
                    ttfa_ms,
                    t_say.elapsed().as_secs_f64() * 1000.0,
                    total_samples,
                    frames_sent,
                    cancelled,
                    has_livekit,
                    smart_turn_v32,
                    &utt.text,
                );

                if ws_closed {
                    playback.speaking.store(false, Ordering::SeqCst);
                    return;
                }
                if cancelled || playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                    break;
                }
            }
            LiveTtsEngine::Kokoro(kokoro) => {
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
                    let kokoro = Arc::clone(kokoro);
                    let voice = utt.voice.clone();
                    let seed_base = utt
                        .seed
                        .unwrap_or_else(|| seed_counter.fetch_add(1, Ordering::Relaxed));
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
                    join_segments_with_breath_pause(
                        &segments,
                        KOKORO_SAMPLE_RATE,
                        DEFAULT_BREATH_PAUSE_MS,
                    ),
                );
                tts_metrics.record_request(joined.len());

                let mut ttfa_ms: Option<f64> = None;
                let mut cancelled = false;
                let mut ws_closed = false;
                for chunk in joined.chunks(frame_samples) {
                    match pace_and_send_pcm_frame(
                        chunk,
                        frame_samples,
                        &mut padded_chunk,
                        &playback,
                        my_gen,
                        &outbound,
                        &mut frames_sent,
                        &mut next_deadline,
                        frame_dur,
                    )
                    .await
                    {
                        Ok(true) => {
                            if ttfa_ms.is_none() {
                                ttfa_ms = Some(t_say.elapsed().as_secs_f64() * 1000.0);
                            }
                        }
                        Ok(false) => {
                            cancelled = true;
                            break;
                        }
                        Err(()) => {
                            ws_closed = true;
                            break;
                        }
                    }
                }

                trace.record_tts_done(
                    "kokoro",
                    &utt.voice,
                    utt.persona.as_deref(),
                    ttfa_ms,
                    t_say.elapsed().as_secs_f64() * 1000.0,
                    joined.len(),
                    frames_sent,
                    cancelled,
                    has_livekit,
                    smart_turn_v32,
                    &utt.text,
                );

                if ws_closed {
                    playback.speaking.store(false, Ordering::SeqCst);
                    return;
                }
                if cancelled || playback.speak_gen.load(Ordering::SeqCst) != my_gen {
                    break;
                }
            }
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
                    self.flush_playback(true, "vad").await?;
                }
                EarChunkAction::RequestPartial { audio_16k } => {
                    let partial = self.run_parakeet(audio_16k).await?;
                    if !partial.is_empty() {
                        self.outbound.send_user_partial(partial).await?;
                    }
                }
                EarChunkAction::CheckStage1 { audio_16k } => {
                    if let Some(lk) = self.livekit_eot.as_ref().map(Arc::clone) {
                        let (eot_prob, eot_ms, partial, lk_prob, lk_ms, lk_thr) =
                            self.run_dual_eot_eval(audio_16k, lk).await?;
                        match self.ear.decide_dual_stage1(
                            eot_prob,
                            Some(eot_ms),
                            lk_prob,
                            Some(lk_ms),
                            lk_thr,
                            &partial,
                        ) {
                            DualStage1Decision::Finalize => {
                                if !partial.is_empty() {
                                    self.record_user_turn(&partial);
                                    self.voice_metrics.record_turn();
                                    self.outbound.send_user_final(partial, true).await?;
                                }
                            }
                            DualStage1Decision::HoldDanglingTail
                            | DualStage1Decision::HoldLiveKit
                            | DualStage1Decision::HoldSmartTurn => {
                                if !partial.is_empty() {
                                    self.outbound.send_user_partial(partial).await?;
                                }
                            }
                        }
                    } else {
                        let (eot_prob, eot_ms) = self.run_smart_turn(audio_16k.clone()).await?;
                        let partial = self.run_parakeet(audio_16k).await?;
                        match self
                            .ear
                            .decide_stage1_timed(eot_prob, Some(eot_ms), &partial)
                        {
                            Stage1Decision::Finalize => {
                                if !partial.is_empty() {
                                    self.record_user_turn(&partial);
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
                }
                EarChunkAction::CheckStage2 { audio_16k } => {
                    if let Some(lk) = self.livekit_eot.as_ref().map(Arc::clone) {
                        let (eot_prob, eot_ms, partial, lk_prob, lk_ms, lk_thr) =
                            self.run_dual_eot_eval(audio_16k, lk).await?;
                        let committed = self.ear.decide_dual_stage2(
                            eot_prob,
                            Some(eot_ms),
                            lk_prob,
                            Some(lk_ms),
                            lk_thr,
                            &partial,
                        );
                        if committed {
                            if !partial.is_empty() {
                                self.record_user_turn(&partial);
                                self.voice_metrics.record_turn();
                                self.outbound.send_user_final(partial, true).await?;
                            }
                        } else if !partial.is_empty() {
                            self.outbound.send_user_partial(partial).await?;
                        }
                    } else {
                        let (eot_prob, eot_ms) = self.run_smart_turn(audio_16k.clone()).await?;
                        if eot_prob >= STAGE2_EOT_THRESHOLD {
                            let text = self.run_parakeet(audio_16k).await?;
                            self.ear.decide_stage2_timed(eot_prob, Some(eot_ms), &text);
                            if !text.is_empty() {
                                self.record_user_turn(&text);
                                self.voice_metrics.record_turn();
                                self.outbound.send_user_final(text, true).await?;
                            }
                        } else {
                            self.ear.decide_stage2_timed(eot_prob, Some(eot_ms), "");
                        }
                    }
                }
                EarChunkAction::FinalizeCap { audio_16k } => {
                    let text = self.run_parakeet(audio_16k).await?;
                    self.ear.trace_hard_cap(&text);
                    if !text.is_empty() {
                        self.record_user_turn(&text);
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
        self.flush_playback(true, "bridge").await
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
            if self.tts.is_drama3() {
                DRAMA3_DEFAULT_FRAME_SAMPLES
            } else {
                DEFAULT_TTS_STREAM_FRAME_SAMPLES
            }
        } else {
            start.frame_samples.clamp(480, 4_800)
        };

        let stt_mask = start
            .stt_languages
            .as_deref()
            .and_then(|langs| self.parakeet.build_language_mask(langs))
            .map(Arc::new);
        let stt_masked_tokens = stt_mask.as_deref().map_or(0, TokenScriptMask::masked_count);

        let trace = self.trace.clone();
        let has_livekit = self.livekit_eot.is_some();
        let bot_id = (!start.bot.id.is_empty()).then_some(start.bot.id.as_str());
        let bot_name = (!start.bot.name.is_empty()).then_some(start.bot.name.as_str());
        trace.record_session_start_v3(
            bot_id,
            bot_name,
            &active_voice,
            self.default_speed,
            in_rate,
            frame_samples,
            self.init_ms,
            has_livekit,
            self.smart_turn_v32,
            self.tts.name(),
            start.stt_languages.as_deref(),
            stt_masked_tokens,
        );

        self.voice_metrics.record_session();
        outbound.send_state(VoiceState::Listening).await?;

        Ok(LiveVoiceSession {
            silero: Arc::clone(&self.silero),
            smart_turn: Arc::clone(&self.smart_turn),
            livekit_eot: self.livekit_eot.as_ref().map(Arc::clone),
            parakeet: Arc::clone(&self.parakeet),
            stt_mask,
            tts: self.tts.clone(),
            gpu_gate: Arc::clone(&self.gpu_gate),
            tts_metrics: Arc::clone(&self.tts_metrics),
            voice_metrics: Arc::clone(&self.voice_metrics),
            seed_counter: Arc::clone(&self.seed_counter),
            outbound,
            resampler,
            pcm_16k_remainder: Vec::with_capacity(VAD_CHUNK_SAMPLES * 4),
            vad_state: SileroVadState::new(),
            ear: LiveEarMachine::with_trace(trace.clone())
                .with_dual_eot(has_livekit, self.smart_turn_v32),
            recent_turns: Arc::new(StdMutex::new(VecDeque::with_capacity(
                LIVEKIT_RECENT_TURNS_CAP,
            ))),
            playback: Arc::new(PlaybackControl::new()),
            speak_task: None,
            active_voice,
            available_voices: Arc::clone(&self.available_voices),
            speed: self.default_speed,
            tts_stream_interval_secs: self.tts_stream_interval_secs,
            smart_turn_v32: self.smart_turn_v32,
            frame_samples,
            trace,
        })
    }
}

/// Lifecycle-managed Live Voice serving core (`/ws` + `/v1/audio/speech` + `/health`).
pub struct LiveVoiceCore {
    served_id: String,
    tts_kind: crate::boot::TtsKind,
    drama3_pack_kind: Option<&'static str>,
    livekit_eot_enabled: bool,
    smart_turn_v32: bool,
    default_voice: String,
    default_speed: f32,
    tts_precision: KokoroPrecision,
    qwen3_vocoder_precision: VocoderPrecision,
    tts_stream_interval_secs: f32,
    available_voices: Arc<BTreeSet<String>>,
    host: Arc<LazyModelHost<LiveVoiceBundle>>,
    tts_metrics: Arc<TtsMetrics>,
    voice_metrics: Arc<LiveVoiceMetrics>,
    stopping: AtomicBool,
}

impl LiveVoiceCore {
    /// Admit all packs header-only and construct a lazy/eager [`LiveVoiceCore`] without
    /// loading weights yet.
    pub fn from_config(cfg: LiveVoiceConfig) -> Result<Self, String> {
        admit_silero(&cfg.vad_dir).map_err(|e| format!("--vad pack refused: {e}"))?;
        admit_smart_turn(&cfg.turn_dir).map_err(|e| format!("--turn pack refused: {e}"))?;
        if let Some(lk_dir) = cfg.livekit_eot_dir.as_deref() {
            admit_livekit_eot(lk_dir).map_err(|e| format!("--livekit-eot pack refused: {e}"))?;
        }
        speech_conformer::bill_dir(&cfg.asr_dir, ParakeetBillParams::default())
            .map_err(|e| format!("--asr pack refused: {e}"))?;

        let tts_kind = crate::boot::detect_tts_kind(&cfg.tts_dir);
        let livekit_eot_enabled = cfg.livekit_eot_dir.is_some();
        let smart_turn_v32 = is_smart_turn_v32_path(&cfg.turn_dir);

        let (available_voices, default_voice, drama3_pack_kind, qwen3_is_base) = match tts_kind {
            crate::boot::TtsKind::Drama3 => {
                let adm = admit_drama3_dir(&cfg.tts_dir)
                    .map_err(|e| format!("--tts Fish Audio Drama 3 pack refused: {e}"))?;
                let resolved =
                    resolve_drama3_voice(Some(&cfg.default_voice), DRAMA3_DEFAULT_VOICE_NAME);
                (
                    Arc::new(BTreeSet::new()),
                    resolved,
                    Some(adm.pack_kind_str()),
                    false,
                )
            }
            crate::boot::TtsKind::Qwen3Tts => {
                let adm = admit_qwen3_tts_dir(&cfg.tts_dir)
                    .map_err(|e| format!("--tts Qwen3-TTS pack refused: {e}"))?;
                let is_base = adm.config.is_base();
                let speakers: BTreeSet<String> = adm
                    .config
                    .talker_config
                    .spk_id
                    .keys()
                    .map(|s| s.to_ascii_lowercase())
                    .collect();
                let resolved = if is_base {
                    resolve_drama3_voice(Some(&cfg.default_voice), DRAMA3_DEFAULT_VOICE_NAME)
                } else {
                    resolve_qwen3_speaker(None, &cfg.default_voice, &speakers)
                };
                (Arc::new(speakers), resolved, None, is_base)
            }
            crate::boot::TtsKind::Kokoro => {
                let kokoro_adm = admit_kokoro_dir(&cfg.tts_dir)
                    .map_err(|e| format!("--tts Kokoro pack refused: {e}"))?;
                let available: BTreeSet<String> = kokoro_adm.voice_names.iter().cloned().collect();
                validate_voice_spec_available(&cfg.default_voice, &available)
                    .map_err(|e| format!("invalid --live-voice: {e}"))?;
                (Arc::new(available), cfg.default_voice.clone(), None, false)
            }
        };

        let default_speed = cfg.default_speed.clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED);
        let tts_stream_interval_secs = if cfg.tts_stream_interval_secs.is_finite() {
            cfg.tts_stream_interval_secs
                .clamp(MIN_TTS_STREAM_INTERVAL_SECS, MAX_TTS_STREAM_INTERVAL_SECS)
        } else if tts_kind == crate::boot::TtsKind::Drama3 {
            DRAMA3_DEFAULT_STREAMING_INTERVAL_SECS
        } else {
            DEFAULT_TTS_STREAM_INTERVAL_SECS
        };
        let trace = match cfg.trace_path {
            Some(p) => VoiceTraceWriter::with_path(p),
            None => VoiceTraceWriter::new(),
        };

        let tts_metrics = Arc::new(TtsMetrics::default());
        let voice_metrics = Arc::new(LiveVoiceMetrics::default());
        let seed_counter = Arc::new(AtomicU64::new(0x11CE_2026_1203));

        let vad_dir = cfg.vad_dir.clone();
        let turn_dir = cfg.turn_dir.clone();
        let livekit_eot_dir = cfg.livekit_eot_dir.clone();
        let asr_dir = cfg.asr_dir.clone();
        let tts_dir = cfg.tts_dir.clone();
        let tts_precision = cfg.tts_precision;
        let qwen3_vocoder_precision = cfg.qwen3_vocoder_precision;
        let loader_voice = default_voice.clone();
        let loader_voices = Arc::clone(&available_voices);
        let loader_tts_metrics = Arc::clone(&tts_metrics);
        let loader_voice_metrics = Arc::clone(&voice_metrics);
        let loader_seed = Arc::clone(&seed_counter);
        let loader_trace = trace;

        let host = Arc::new(LazyModelHost::new_blocking(cfg.lazy, move || {
            let t0 = Instant::now();
            let backend =
                Arc::new(gpu_rt::metal().map_err(|e| format!("Metal backend init failed: {e}"))?);
            let silero = Arc::new(
                SileroVad::load(&vad_dir).map_err(|e| format!("Silero VAD load failed: {e}"))?,
            );
            let smart_turn = Arc::new(
                SmartTurnV3::load(&turn_dir, Arc::clone(&backend))
                    .map_err(|e| format!("Smart-Turn load failed: {e}"))?,
            );
            let livekit_eot = match livekit_eot_dir.as_deref() {
                Some(dir) => Some(Arc::new(
                    LiveKitTurnDetector::load(dir, Arc::clone(&backend))
                        .map_err(|e| format!("LiveKit EOT load failed: {e}"))?,
                )),
                None => None,
            };
            let parakeet = Arc::new(
                ParakeetTdtEngine::load_bf16(&asr_dir, Arc::clone(&backend))
                    .map_err(|e| format!("Parakeet-TDT load failed: {e}"))?,
            );
            let tts = match tts_kind {
                crate::boot::TtsKind::Drama3 => {
                    let mut eng = Drama3Engine::load(backend, &tts_dir)
                        .map_err(|e| format!("Fish Audio Drama 3 load failed: {e}"))?;
                    eng.set_default_voice(&loader_voice);
                    let _ = eng.warm_voice(&Drama3VoiceSpec::Named(loader_voice.clone()));
                    LiveTtsEngine::Drama3(Arc::new(StdMutex::new(eng)))
                }
                crate::boot::TtsKind::Qwen3Tts => {
                    let mut eng = Qwen3TtsEngine::load(backend, &tts_dir, qwen3_vocoder_precision)
                        .map_err(|e| format!("Qwen3-TTS load failed: {e}"))?;
                    if qwen3_is_base
                        && let Some(wav) =
                            tts_qwen3::speaker_encoder::resolve_base_voice_wav(&loader_voice, None)
                    {
                        let _ = eng.warm_voice_clone(&wav);
                    }
                    LiveTtsEngine::Qwen3(Arc::new(StdMutex::new(eng)))
                }
                crate::boot::TtsKind::Kokoro => {
                    let eng = KokoroEngine::load(&tts_dir, tts_precision, backend)
                        .map_err(|e| format!("Kokoro-82M load failed: {e}"))?;
                    LiveTtsEngine::Kokoro(Arc::new(eng))
                }
            };
            let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
            Ok(LiveVoiceBundle {
                silero,
                smart_turn,
                livekit_eot,
                parakeet,
                tts,
                gpu_gate: Arc::new(Semaphore::new(1)),
                default_voice: loader_voice.clone(),
                default_speed,
                tts_stream_interval_secs,
                smart_turn_v32,
                available_voices: Arc::clone(&loader_voices),
                tts_metrics: Arc::clone(&loader_tts_metrics),
                voice_metrics: Arc::clone(&loader_voice_metrics),
                seed_counter: Arc::clone(&loader_seed),
                trace: loader_trace.clone(),
                init_ms,
            })
        }));

        Ok(Self {
            served_id: cfg.served_id,
            tts_kind,
            drama3_pack_kind,
            livekit_eot_enabled,
            smart_turn_v32,
            default_voice,
            default_speed,
            tts_precision,
            qwen3_vocoder_precision,
            tts_stream_interval_secs,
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

    pub fn tts_kind(&self) -> crate::boot::TtsKind {
        self.tts_kind
    }

    pub fn tts_engine_str(&self) -> &'static str {
        self.tts_kind.as_str()
    }

    pub fn livekit_eot_enabled(&self) -> bool {
        self.livekit_eot_enabled
    }

    pub fn smart_turn_v32(&self) -> bool {
        self.smart_turn_v32
    }

    pub fn tts_stream_interval_secs(&self) -> f32 {
        self.tts_stream_interval_secs
    }

    pub fn default_voice(&self) -> &str {
        &self.default_voice
    }

    pub fn default_speed(&self) -> f32 {
        self.default_speed
    }

    pub fn tts_precision_str(&self) -> &'static str {
        match self.tts_kind {
            crate::boot::TtsKind::Drama3 => self.drama3_pack_kind.unwrap_or("exl3"),
            crate::boot::TtsKind::Qwen3Tts => match self.qwen3_vocoder_precision {
                VocoderPrecision::Bf16 => "bf16",
                VocoderPrecision::F32 => "f32",
            },
            crate::boot::TtsKind::Kokoro => match self.tts_precision {
                KokoroPrecision::Bf16 => "bf16",
                KokoroPrecision::F32 => "f32",
            },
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

    /// Synthesize speech through the shared `LiveVoiceBundle.tts` for `POST /v1/audio/speech`.
    pub async fn synthesize_speech(&self, req: SpeechRequest) -> Result<SpeechOutput, TtsError> {
        if self.is_stopping() {
            return Err(TtsError::ShuttingDown);
        }

        match self.tts_kind {
            crate::boot::TtsKind::Drama3 => {
                let sample_rate = req.sample_rate.unwrap_or(DRAMA3_LIVE_SAMPLE_RATE);
                if sample_rate != DRAMA3_LIVE_SAMPLE_RATE
                    && sample_rate != DRAMA3_NATIVE_SAMPLE_RATE
                {
                    return Err(TtsError::InvalidInput(format!(
                        "unsupported sample_rate {sample_rate} (expected 24000 or 44100)"
                    )));
                }
                let voice = resolve_drama3_voice(req.voice.as_deref(), &self.default_voice);
                let (text_spans, spoken_text) =
                    prepare_drama3_text_spans(&req.input, req.input_format, req.normalize)?;

                let lease = self.host.acquire().await.map_err(TtsError::Engine)?;
                let gpu_gate = Arc::clone(&lease.gpu_gate);
                let _permit = gpu_gate
                    .acquire()
                    .await
                    .map_err(|_| TtsError::ShuttingDown)?;

                let seed_base = req
                    .seed
                    .unwrap_or_else(|| lease.seed_counter.fetch_add(1, Ordering::Relaxed));
                let response_format = req.response_format;
                let stream_interval = self.tts_stream_interval_secs;
                let LiveTtsEngine::Drama3(ref drama3_arc) = lease.tts else {
                    return Err(TtsError::Engine(
                        "unexpected TTS backend variant".to_owned(),
                    ));
                };
                let drama3 = Arc::clone(drama3_arc);
                let output =
                    tokio::task::spawn_blocking(move || -> Result<SpeechOutput, TtsError> {
                        let mut eng = drama3.lock().unwrap_or_else(|e| e.into_inner());
                        let segments = synthesize_drama3_spans(
                            &mut eng,
                            &text_spans,
                            &voice,
                            sample_rate,
                            stream_interval,
                            seed_base,
                        )?;
                        Ok(encode_speech_output_at_rate(
                            &segments,
                            sample_rate,
                            response_format,
                            spoken_text,
                        ))
                    })
                    .await
                    .map_err(|e| TtsError::Engine(format!("TTS worker task failed: {e}")))??;

                self.tts_metrics.record_request(output.samples_count);
                Ok(output)
            }
            crate::boot::TtsKind::Qwen3Tts => {
                if let Some(sr) = req.sample_rate
                    && sr != KOKORO_SAMPLE_RATE
                {
                    return Err(TtsError::InvalidInput(format!(
                        "Qwen3-TTS only supports sample_rate 24000, got {sr}"
                    )));
                }
                let speaker = match req.voice.as_deref() {
                    Some(v) => validate_qwen3_speaker_available(v, &self.available_voices)?,
                    None => self.default_voice.clone(),
                };
                let (text_spans, spoken_text) =
                    prepare_qwen3_text_spans(&req.input, req.input_format, req.normalize)?;

                let lease = self.host.acquire().await.map_err(TtsError::Engine)?;
                let gpu_gate = Arc::clone(&lease.gpu_gate);
                let _permit = gpu_gate
                    .acquire()
                    .await
                    .map_err(|_| TtsError::ShuttingDown)?;

                let seed_base = req
                    .seed
                    .unwrap_or_else(|| lease.seed_counter.fetch_add(1, Ordering::Relaxed));
                let response_format = req.response_format;
                let persona = req.persona;
                let instruct = req.instruct;
                let stream_interval = self.tts_stream_interval_secs;
                let LiveTtsEngine::Qwen3(ref qwen3_arc) = lease.tts else {
                    return Err(TtsError::Engine(
                        "unexpected TTS backend variant".to_owned(),
                    ));
                };
                let qwen3 = Arc::clone(qwen3_arc);
                let output =
                    tokio::task::spawn_blocking(move || -> Result<SpeechOutput, TtsError> {
                        let mut eng = qwen3.lock().unwrap_or_else(|e| e.into_inner());
                        let segments = synthesize_qwen3_spans(
                            &mut eng,
                            &text_spans,
                            &speaker,
                            persona.as_deref(),
                            instruct.as_deref(),
                            stream_interval,
                            seed_base,
                        )?;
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
            crate::boot::TtsKind::Kokoro => {
                if let Some(sr) = req.sample_rate
                    && sr != KOKORO_SAMPLE_RATE
                {
                    return Err(TtsError::InvalidInput(format!(
                        "Kokoro only supports sample_rate 24000, got {sr}"
                    )));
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

                let seed_base = req
                    .seed
                    .unwrap_or_else(|| lease.seed_counter.fetch_add(1, Ordering::Relaxed));
                let response_format = req.response_format;
                let LiveTtsEngine::Kokoro(ref kokoro_arc) = lease.tts else {
                    return Err(TtsError::Engine(
                        "unexpected TTS backend variant".to_owned(),
                    ));
                };
                let kokoro = Arc::clone(kokoro_arc);
                let output =
                    tokio::task::spawn_blocking(move || -> Result<SpeechOutput, TtsError> {
                        let segments =
                            synthesize_kokoro_spans(&kokoro, &phoneme_spans, &voice, seed_base)?;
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
    }

    /// Stream raw Int16 LE PCM chunks over HTTP (`stream: true`, `response_format: "pcm"|"pcm16"`).
    pub async fn synthesize_speech_pcm_stream(
        &self,
        req: SpeechRequest,
    ) -> Result<
        (
            mpsc::UnboundedReceiver<Result<Vec<u8>, std::io::Error>>,
            u32,
        ),
        TtsError,
    > {
        if self.is_stopping() {
            return Err(TtsError::ShuttingDown);
        }

        match self.tts_kind {
            crate::boot::TtsKind::Drama3 => {
                let sample_rate = req.sample_rate.unwrap_or(DRAMA3_LIVE_SAMPLE_RATE);
                if sample_rate != DRAMA3_LIVE_SAMPLE_RATE
                    && sample_rate != DRAMA3_NATIVE_SAMPLE_RATE
                {
                    return Err(TtsError::InvalidInput(format!(
                        "unsupported sample_rate {sample_rate} (expected 24000 or 44100)"
                    )));
                }
                let voice = resolve_drama3_voice(req.voice.as_deref(), &self.default_voice);
                let (text_spans, _spoken) =
                    prepare_drama3_text_spans(&req.input, req.input_format, req.normalize)?;

                let lease = self.host.acquire().await.map_err(TtsError::Engine)?;
                let permit = Arc::clone(&lease.gpu_gate)
                    .acquire_owned()
                    .await
                    .map_err(|_| TtsError::ShuttingDown)?;
                let seed_base = req
                    .seed
                    .unwrap_or_else(|| lease.seed_counter.fetch_add(1, Ordering::Relaxed));
                let stream_interval = self.tts_stream_interval_secs;
                let tts_metrics = Arc::clone(&self.tts_metrics);

                let (tx, rx) = mpsc::unbounded_channel();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let LiveTtsEngine::Drama3(ref drama3_arc) = lease.tts else {
                        let _ =
                            tx.send(Err(std::io::Error::other("unexpected TTS backend variant")));
                        return;
                    };
                    let mut eng = drama3_arc.lock().unwrap_or_else(|e| e.into_inner());
                    let mut total_samples = 0usize;
                    let pause_samples =
                        (sample_rate as usize) * (DEFAULT_BREATH_PAUSE_MS as usize) / 1_000;
                    for (idx, span) in text_spans.iter().enumerate() {
                        let seed = seed_base
                            .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        let mut dreq = Drama3Request::new(span.clone());
                        dreq.voice = Drama3VoiceSpec::Named(voice.clone());
                        dreq.sample_rate = sample_rate;
                        dreq.first_chunk_frames = DRAMA3_DEFAULT_FIRST_CHUNK_FRAMES;
                        dreq.streaming_interval_secs = stream_interval;
                        dreq.sampling = Drama3Sampling {
                            seed,
                            ..Default::default()
                        };
                        let tx_ref = &tx;
                        let res = eng.synthesize_streaming(
                            &dreq,
                            |chunk| {
                                if chunk.is_empty() {
                                    return true;
                                }
                                total_samples += chunk.len();
                                tx_ref.send(Ok(f32_to_pcm16_le(chunk))).is_ok()
                            },
                            || tx_ref.is_closed(),
                        );
                        if let Err(e) = res {
                            let _ = tx.send(Err(std::io::Error::other(format!(
                                "Fish Audio Drama 3 synthesis failed: {e}"
                            ))));
                            break;
                        }
                        if idx + 1 < text_spans.len() && pause_samples > 0 {
                            total_samples += pause_samples;
                            if tx.send(Ok(vec![0u8; pause_samples * 2])).is_err() {
                                break;
                            }
                        }
                    }
                    if total_samples > 0 {
                        tts_metrics.record_request(total_samples);
                    }
                });
                Ok((rx, sample_rate))
            }
            crate::boot::TtsKind::Qwen3Tts => {
                if let Some(sr) = req.sample_rate
                    && sr != KOKORO_SAMPLE_RATE
                {
                    return Err(TtsError::InvalidInput(format!(
                        "Qwen3-TTS only supports sample_rate 24000, got {sr}"
                    )));
                }
                let speaker = match req.voice.as_deref() {
                    Some(v) => validate_qwen3_speaker_available(v, &self.available_voices)?,
                    None => self.default_voice.clone(),
                };
                let (text_spans, _spoken) =
                    prepare_qwen3_text_spans(&req.input, req.input_format, req.normalize)?;

                let lease = self.host.acquire().await.map_err(TtsError::Engine)?;
                let permit = Arc::clone(&lease.gpu_gate)
                    .acquire_owned()
                    .await
                    .map_err(|_| TtsError::ShuttingDown)?;
                let seed_base = req
                    .seed
                    .unwrap_or_else(|| lease.seed_counter.fetch_add(1, Ordering::Relaxed));
                let persona = req.persona;
                let instruct = req.instruct;
                let stream_interval = self.tts_stream_interval_secs;
                let tts_metrics = Arc::clone(&self.tts_metrics);

                let (tx, rx) = mpsc::unbounded_channel();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let LiveTtsEngine::Qwen3(ref qwen3_arc) = lease.tts else {
                        let _ =
                            tx.send(Err(std::io::Error::other("unexpected TTS backend variant")));
                        return;
                    };
                    let mut eng = qwen3_arc.lock().unwrap_or_else(|e| e.into_inner());
                    let mut total_samples = 0usize;
                    let pause_samples =
                        (KOKORO_SAMPLE_RATE as usize) * (DEFAULT_BREATH_PAUSE_MS as usize) / 1_000;
                    for (idx, span) in text_spans.iter().enumerate() {
                        let seed = seed_base
                            .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        let mut params = Qwen3SynthParams::new(span.clone());
                        params.speaker = speaker.clone();
                        params.persona = persona.clone();
                        params.instruct = instruct.clone();
                        params.streaming_interval_secs = stream_interval;
                        params.sampling = SamplingConfig::natural(seed);
                        let tx_ref = &tx;
                        let res = eng.synthesize_streaming(
                            &params,
                            || tx_ref.is_closed(),
                            |chunk| {
                                if chunk.is_empty() {
                                    return true;
                                }
                                total_samples += chunk.len();
                                tx_ref.send(Ok(f32_to_pcm16_le(chunk))).is_ok()
                            },
                        );
                        if let Err(e) = res {
                            let _ = tx.send(Err(std::io::Error::other(format!(
                                "Qwen3-TTS synthesis failed: {e}"
                            ))));
                            break;
                        }
                        if idx + 1 < text_spans.len() && pause_samples > 0 {
                            total_samples += pause_samples;
                            if tx.send(Ok(vec![0u8; pause_samples * 2])).is_err() {
                                break;
                            }
                        }
                    }
                    if total_samples > 0 {
                        tts_metrics.record_request(total_samples);
                    }
                });
                Ok((rx, KOKORO_SAMPLE_RATE))
            }
            crate::boot::TtsKind::Kokoro => {
                let mut buffered_req = req;
                buffered_req.response_format = SpeechResponseFormat::Pcm;
                let out = self.synthesize_speech(buffered_req).await?;
                let (tx, rx) = mpsc::unbounded_channel();
                let _ = tx.send(Ok(out.audio_bytes));
                Ok((rx, out.sample_rate))
            }
        }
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
                "ttsEngine": state.core.tts_engine_str(),
                "livekitEot": state.core.livekit_eot_enabled(),
                "smartTurnV32": state.core.smart_turn_v32(),
                "streamIntervalSecs": (f64::from(state.core.tts_stream_interval_secs()) * 1_000.0).round() / 1_000.0,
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
            if parsed.req.stream && parsed.req.response_format == SpeechResponseFormat::Pcm {
                return match state.core.synthesize_speech_pcm_stream(parsed.req).await {
                    Ok((rx, sr)) => speech_stream_response(rx, sr),
                    Err(e) => tts_error_response(e),
                };
            }
            match state.core.synthesize_speech(parsed.req).await {
                Ok(out) => speech_audio_response(out),
                Err(e) => tts_error_response(e),
            }
        }
    }
}
