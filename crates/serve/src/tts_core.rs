#![forbid(unsafe_code)]
//! Serving core for Kokoro-82M neural TTS: lazy load + idle unload via [`LazyModelHost`],
//! serialized Metal execution on Tokio's blocking pool, `tts-frontend` normalization/G2P/shaping,
//! WAV & raw 24 kHz PCM16 LE encoding, and Prometheus metrics.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use gpu_rt::MetalBackend;
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinHandle;
use tts_frontend::audio_shape::{
    DEFAULT_BREATH_PAUSE_MS, KOKORO_SAMPLE_RATE, encode_wav_pcm16, f32_to_pcm16_le,
    join_segments_with_breath_pause, shape_tts_segment,
};
use tts_frontend::g2p::{phonemize, phonemize_or_raw};
use tts_frontend::speech_norm::{
    DEFAULT_MAX_SPAN_CHARS, normalize_for_speech_spans, split_and_coalesce_spans,
};
use tts_frontend::vocab::MAX_PHONEME_LEN;
use tts_kokoro::{
    KokoroEngine, KokoroError, KokoroPrecision, SourceMode, admit_kokoro_dir, parse_voice_spec,
};
use tts_qwen3::{
    DEFAULT_SPEAKER as QWEN3_DEFAULT_SPEAKER, Qwen3SynthParams, Qwen3TtsEngine, Qwen3TtsError,
    SamplingConfig, VocoderPrecision, admit_qwen3_tts_dir,
};

use crate::cli::{
    DEFAULT_TTS_STREAM_INTERVAL_SECS, MAX_LIVE_SPEED, MAX_TTS_STREAM_INTERVAL_SECS, MIN_LIVE_SPEED,
    MIN_TTS_STREAM_INTERVAL_SECS,
};
use crate::lazy_host::{LazyHostConfig, LazyHostStatus, LazyModelHost};

/// Safe per-call phoneme ceiling (strictly under Kokoro's 510-row voice style table).
const SAFE_PHONEME_CHUNK_CHARS: usize = MAX_PHONEME_LEN - 10;

/// Configuration for [`TtsCore`] (supports both Kokoro-82M and Qwen3-TTS auto-detected from `model_dir`).
#[derive(Clone, Debug)]
pub struct TtsConfig {
    pub model_dir: PathBuf,
    pub served_id: String,
    pub default_voice: String,
    pub default_speed: f32,
    pub precision: KokoroPrecision,
    pub qwen3_vocoder_precision: VocoderPrecision,
    pub stream_interval_secs: f32,
    pub lazy: LazyHostConfig,
}

/// How `input` is interpreted by `POST /v1/audio/speech`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpeechInputFormat {
    #[default]
    Text,
    Phonemes,
}

/// Output wire container for `POST /v1/audio/speech`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpeechResponseFormat {
    #[default]
    Wav,
    Pcm,
}

impl SpeechResponseFormat {
    pub const fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
        }
    }
}

/// Request payload handed to [`TtsCore::synthesize`] or the live-voice speech endpoint.
#[derive(Clone, Debug)]
pub struct SpeechRequest {
    pub input: String,
    pub voice: Option<String>,
    pub speed: Option<f32>,
    pub persona: Option<String>,
    pub instruct: Option<String>,
    pub seed: Option<u64>,
    pub response_format: SpeechResponseFormat,
    pub input_format: SpeechInputFormat,
    pub normalize: bool,
}

/// Encoded audio payload returned from synthesis.
#[derive(Clone, Debug)]
pub struct SpeechOutput {
    pub audio_bytes: Vec<u8>,
    pub content_type: &'static str,
    pub sample_rate: u32,
    pub samples_count: usize,
    pub spoken_text: String,
}

/// Errors produced by [`TtsCore`], mapped cleanly to HTTP status codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TtsError {
    /// Client supplied invalid text, phonemes, voice spec, speed, or format (HTTP 400).
    InvalidInput(String),
    /// Server is shutting down and rejecting new speech requests (HTTP 503).
    ShuttingDown,
    /// Model loading or Metal synthesis failed (HTTP 500).
    Engine(String),
}

impl std::fmt::Display for TtsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => f.write_str(msg),
            Self::ShuttingDown => f.write_str("server is shutting down"),
            Self::Engine(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for TtsError {}

/// Atomic Prometheus counters for Kokoro TTS serving.
#[derive(Debug, Default)]
pub struct TtsMetrics {
    requests_total: AtomicU64,
    audio_samples_total: AtomicU64,
}

impl TtsMetrics {
    pub fn record_request(&self, samples: usize) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.audio_samples_total
            .fetch_add(samples as u64, Ordering::Relaxed);
    }

    pub fn requests_total(&self) -> u64 {
        self.requests_total.load(Ordering::Relaxed)
    }

    pub fn audio_samples_total(&self) -> u64 {
        self.audio_samples_total.load(Ordering::Relaxed)
    }

    /// Render Prometheus text exposition (`text/plain; version=0.0.4`).
    pub fn render_prometheus(&self, loaded: bool) -> String {
        let mut out = String::with_capacity(512);
        let reqs = self.requests_total();
        let samples = self.audio_samples_total();
        let loaded_v = u8::from(loaded);
        let mem_mb = crate::mem::footprint().map_or(0.0, |b| b as f64 / (1024.0 * 1024.0));

        let _ = writeln!(out, "# HELP tts_requests_total Completed TTS requests.");
        let _ = writeln!(out, "# TYPE tts_requests_total counter");
        let _ = writeln!(out, "tts_requests_total {reqs}");

        let _ = writeln!(
            out,
            "# HELP tts_audio_samples_total Total 24 kHz audio samples synthesized."
        );
        let _ = writeln!(out, "# TYPE tts_audio_samples_total counter");
        let _ = writeln!(out, "tts_audio_samples_total {samples}");

        let _ = writeln!(
            out,
            "# HELP tts_loaded Whether the TTS model weights are currently resident on GPU (0 or 1)."
        );
        let _ = writeln!(out, "# TYPE tts_loaded gauge");
        let _ = writeln!(out, "tts_loaded {loaded_v}");

        let _ = writeln!(
            out,
            "# HELP hivengine:memory_mb Resident memory reported by the engine in MiB."
        );
        let _ = writeln!(out, "# TYPE hivengine:memory_mb gauge");
        let _ = writeln!(out, "hivengine:memory_mb {mem_mb:.2}");

        out
    }
}

/// Validate a voice specification against the discovered voice pack set.
pub fn validate_voice_spec_available(
    voice_spec: &str,
    available_voices: &BTreeSet<String>,
) -> Result<(), TtsError> {
    let parsed = parse_voice_spec(voice_spec)
        .map_err(|e| TtsError::InvalidInput(format!("invalid voice spec: {e}")))?;
    for (name, _) in parsed {
        if !available_voices.contains(&name) {
            return Err(TtsError::InvalidInput(format!(
                "unknown Kokoro voice `{name}`"
            )));
        }
    }
    Ok(())
}

/// Split an overlong Kokoro IPA phoneme string into chunks of at most `max_chars` characters,
/// breaking at whitespace/punctuation when possible so voice-pack indexing never overflows.
pub fn split_phoneme_chunks(phonemes: &str, max_chars: usize) -> Vec<String> {
    let trimmed = phonemes.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let limit = max_chars.max(1);
    if trimmed.chars().count() <= limit {
        return vec![trimmed.to_owned()];
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut cur_len = 0usize;
    for word in trimmed.split_whitespace() {
        let w_len = word.chars().count();
        if cur_len > 0 && cur_len + 1 + w_len > limit {
            chunks.push(std::mem::take(&mut current));
            cur_len = 0;
        }
        if w_len > limit {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
                cur_len = 0;
            }
            let mut sub = String::new();
            let mut sub_len = 0usize;
            for ch in word.chars() {
                if sub_len >= limit {
                    chunks.push(std::mem::take(&mut sub));
                    sub_len = 0;
                }
                sub.push(ch);
                sub_len += 1;
            }
            if !sub.is_empty() {
                current = sub;
                cur_len = sub_len;
            }
        } else {
            if !current.is_empty() {
                current.push(' ');
                cur_len += 1;
            }
            current.push_str(word);
            cur_len += w_len;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Prepare `(phonemes, effective_speed)` spans plus joined spoken text from a [`SpeechRequest`].
///
/// Validates input before any GPU load occurs so malformed requests never trigger a cold start.
pub fn prepare_speech_spans(
    input: &str,
    base_speed: f32,
    input_format: SpeechInputFormat,
    normalize: bool,
) -> Result<(Vec<(String, f32)>, String), TtsError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(TtsError::InvalidInput("input must not be empty".to_owned()));
    }
    let clamped_speed = base_speed.clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED);

    let mut phoneme_spans: Vec<(String, f32)> = Vec::new();
    let spoken_text: String;

    match input_format {
        SpeechInputFormat::Phonemes => {
            let clean = phonemize_or_raw(trimmed, true);
            if clean.is_empty() {
                return Err(TtsError::InvalidInput(
                    "phoneme input produced no valid Kokoro symbols".to_owned(),
                ));
            }
            for chunk in split_phoneme_chunks(&clean, SAFE_PHONEME_CHUNK_CHARS) {
                phoneme_spans.push((chunk, clamped_speed));
            }
            spoken_text = clean;
        }
        SpeechInputFormat::Text => {
            let text_spans: Vec<(String, f32)> = if normalize {
                normalize_for_speech_spans(trimmed, true)
            } else {
                split_and_coalesce_spans(trimmed, DEFAULT_MAX_SPAN_CHARS)
                    .into_iter()
                    .map(|s| (s, 1.0))
                    .collect()
            };
            if text_spans.is_empty() {
                return Err(TtsError::InvalidInput(
                    "input produced no speakable text".to_owned(),
                ));
            }
            spoken_text = text_spans
                .iter()
                .map(|(s, _)| s.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            for (span_text, speed_scale) in text_spans {
                let ipa = phonemize(&span_text);
                if ipa.is_empty() {
                    continue;
                }
                let eff_speed = (clamped_speed * speed_scale).clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED);
                for chunk in split_phoneme_chunks(&ipa, SAFE_PHONEME_CHUNK_CHARS) {
                    phoneme_spans.push((chunk, eff_speed));
                }
            }
            if phoneme_spans.is_empty() {
                return Err(TtsError::InvalidInput(
                    "input produced no speakable phonemes".to_owned(),
                ));
            }
        }
    }

    Ok((phoneme_spans, spoken_text))
}

/// Run Kokoro neural synthesis over prepared `(phonemes, speed)` spans, applying `8 ms` edge
/// fades to each segment and returning shaped `24 kHz` mono `f32` segments.
pub fn synthesize_kokoro_spans(
    engine: &KokoroEngine<MetalBackend>,
    phoneme_spans: &[(String, f32)],
    voice_spec: &str,
    seed_base: u64,
) -> Result<Vec<Vec<f32>>, TtsError> {
    let mut segments = Vec::with_capacity(phoneme_spans.len());
    for (idx, (phonemes, speed)) in phoneme_spans.iter().enumerate() {
        let seed = seed_base.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut audio = engine
            .synthesize_phonemes(
                phonemes,
                voice_spec,
                *speed,
                SourceMode::Stochastic { seed },
            )
            .map_err(|e| match e {
                KokoroError::Input(msg) | KokoroError::Voice(msg) => TtsError::InvalidInput(msg),
                other => TtsError::Engine(format!("Kokoro synthesis failed: {other}")),
            })?;
        if !audio.samples.is_empty() {
            shape_tts_segment(&mut audio.samples, KOKORO_SAMPLE_RATE);
            segments.push(audio.samples);
        }
    }
    Ok(segments)
}

/// Join shaped `24 kHz` segments with `90 ms` breath pauses and encode as WAV or raw PCM16 LE.
pub fn encode_speech_output(
    segments: &[Vec<f32>],
    format: SpeechResponseFormat,
    spoken_text: String,
) -> SpeechOutput {
    let joined =
        join_segments_with_breath_pause(segments, KOKORO_SAMPLE_RATE, DEFAULT_BREATH_PAUSE_MS);
    let samples_count = joined.len();
    let audio_bytes = match format {
        SpeechResponseFormat::Wav => encode_wav_pcm16(&joined, KOKORO_SAMPLE_RATE),
        SpeechResponseFormat::Pcm => f32_to_pcm16_le(&joined),
    };
    SpeechOutput {
        audio_bytes,
        content_type: format.content_type(),
        sample_rate: KOKORO_SAMPLE_RATE,
        samples_count,
        spoken_text,
    }
}

/// Validate a Qwen3-TTS speaker name against the pack's speaker set (case-insensitive).
pub fn validate_qwen3_speaker_available(
    speaker: &str,
    available_speakers: &BTreeSet<String>,
) -> Result<String, TtsError> {
    let key = speaker.trim().to_ascii_lowercase();
    if key.is_empty() || key.contains(':') || key.contains(',') {
        return Err(TtsError::InvalidInput(format!(
            "invalid Qwen3-TTS speaker `{speaker}`"
        )));
    }
    if available_speakers.contains(&key) {
        return Ok(key);
    }
    Err(TtsError::InvalidInput(format!(
        "unknown Qwen3-TTS speaker `{speaker}`"
    )))
}

/// Resolve an optional Qwen3-TTS speaker override with clean fallback to `fallback_speaker` or `"serena"`.
pub fn resolve_qwen3_speaker(
    override_voice: Option<&str>,
    fallback_speaker: &str,
    available_speakers: &BTreeSet<String>,
) -> String {
    if let Some(raw) = override_voice
        && let Ok(valid) = validate_qwen3_speaker_available(raw, available_speakers)
    {
        return valid;
    }
    if let Ok(valid) = validate_qwen3_speaker_available(fallback_speaker, available_speakers) {
        return valid;
    }
    QWEN3_DEFAULT_SPEAKER.to_owned()
}

/// Prepare normalized plain-English spans for Qwen3-TTS (`kokoro_ipa = false`).
pub fn prepare_qwen3_text_spans(
    input: &str,
    input_format: SpeechInputFormat,
    normalize: bool,
) -> Result<(Vec<String>, String), TtsError> {
    if input_format == SpeechInputFormat::Phonemes {
        return Err(TtsError::InvalidInput(
            "Qwen3-TTS does not accept raw Kokoro IPA phoneme input".to_owned(),
        ));
    }
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(TtsError::InvalidInput("input must not be empty".to_owned()));
    }
    let spans: Vec<String> = if normalize {
        normalize_for_speech_spans(trimmed, false)
            .into_iter()
            .map(|(s, _)| s)
            .filter(|s| !s.trim().is_empty())
            .collect()
    } else {
        split_and_coalesce_spans(trimmed, DEFAULT_MAX_SPAN_CHARS)
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .collect()
    };
    if spans.is_empty() {
        return Err(TtsError::InvalidInput(
            "input produced no speakable text".to_owned(),
        ));
    }
    let spoken = spans.join(" ");
    Ok((spans, spoken))
}

/// Run Qwen3-TTS synthesis over prepared text spans, returning `24 kHz` mono `f32` segments.
pub fn synthesize_qwen3_spans(
    engine: &mut Qwen3TtsEngine<MetalBackend>,
    text_spans: &[String],
    speaker: &str,
    persona: Option<&str>,
    instruct: Option<&str>,
    stream_interval_secs: f32,
    seed_base: u64,
) -> Result<Vec<Vec<f32>>, TtsError> {
    let interval = if stream_interval_secs.is_finite() {
        stream_interval_secs.clamp(MIN_TTS_STREAM_INTERVAL_SECS, MAX_TTS_STREAM_INTERVAL_SECS)
    } else {
        DEFAULT_TTS_STREAM_INTERVAL_SECS
    };
    let mut segments = Vec::with_capacity(text_spans.len());
    for (idx, text) in text_spans.iter().enumerate() {
        let seed = seed_base.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut params = Qwen3SynthParams::new(text.clone());
        params.speaker = speaker.to_owned();
        params.persona = persona.map(str::to_owned);
        params.instruct = instruct.map(str::to_owned);
        params.streaming_interval_secs = interval;
        params.sampling = SamplingConfig::natural(seed);
        let mut pcm = Vec::new();
        engine
            .synthesize_streaming(
                &params,
                || false,
                |chunk| {
                    pcm.extend_from_slice(chunk);
                    true
                },
            )
            .map_err(|e| match e {
                Qwen3TtsError::InvalidInput(msg) => TtsError::InvalidInput(msg),
                other => TtsError::Engine(format!("Qwen3-TTS synthesis failed: {other}")),
            })?;
        if !pcm.is_empty() {
            segments.push(pcm);
        }
    }
    Ok(segments)
}

/// Standalone TTS backend hosted by [`TtsCore`].
pub enum StandaloneTtsEngine {
    Kokoro(Box<KokoroEngine<MetalBackend>>),
    Qwen3(Box<StdMutex<Qwen3TtsEngine<MetalBackend>>>),
}

/// Lifecycle-managed standalone TTS serving core (auto-detects Qwen3-TTS vs Kokoro-82M).
pub struct TtsCore {
    served_id: String,
    is_qwen3_tts: bool,
    default_voice: String,
    default_speed: f32,
    precision: KokoroPrecision,
    qwen3_vocoder_precision: VocoderPrecision,
    stream_interval_secs: f32,
    available_voices: BTreeSet<String>,
    host: Arc<LazyModelHost<StandaloneTtsEngine>>,
    gpu_gate: Arc<Semaphore>,
    metrics: Arc<TtsMetrics>,
    seed_counter: AtomicU64,
    stopping: AtomicBool,
}

impl TtsCore {
    /// Validate TTS pack headers (`Qwen3-TTS` or `Kokoro-82M`) and construct a lazy/eager
    /// [`TtsCore`] without loading weights yet.
    pub fn from_config(cfg: TtsConfig) -> Result<Self, String> {
        let is_qwen3_tts = crate::boot::is_qwen3_tts_pack(&cfg.model_dir);
        let default_speed = cfg.default_speed.clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED);
        let stream_interval_secs = if cfg.stream_interval_secs.is_finite() {
            cfg.stream_interval_secs
                .clamp(MIN_TTS_STREAM_INTERVAL_SECS, MAX_TTS_STREAM_INTERVAL_SECS)
        } else {
            DEFAULT_TTS_STREAM_INTERVAL_SECS
        };

        let (available_voices, default_voice, host) = if is_qwen3_tts {
            let adm = admit_qwen3_tts_dir(&cfg.model_dir)
                .map_err(|e| format!("Qwen3-TTS pack refused: {e}"))?;
            let speakers: BTreeSet<String> = adm
                .config
                .talker_config
                .spk_id
                .keys()
                .map(|s| s.to_ascii_lowercase())
                .collect();
            let resolved_voice = resolve_qwen3_speaker(None, &cfg.default_voice, &speakers);
            let load_dir = cfg.model_dir.clone();
            let vocoder_precision = cfg.qwen3_vocoder_precision;
            let host = Arc::new(LazyModelHost::new_blocking(cfg.lazy, move || {
                let backend =
                    gpu_rt::metal().map_err(|e| format!("Metal backend init failed: {e}"))?;
                let engine = Qwen3TtsEngine::load(Arc::new(backend), &load_dir, vocoder_precision)
                    .map_err(|e| format!("Qwen3-TTS load failed: {e}"))?;
                Ok(StandaloneTtsEngine::Qwen3(Box::new(StdMutex::new(engine))))
            }));
            (speakers, resolved_voice, host)
        } else {
            let adm = admit_kokoro_dir(&cfg.model_dir)
                .map_err(|e| format!("Kokoro pack refused: {e}"))?;
            let available_voices: BTreeSet<String> = adm.voice_names.iter().cloned().collect();
            validate_voice_spec_available(&cfg.default_voice, &available_voices)
                .map_err(|e| format!("invalid --live-voice: {e}"))?;
            let load_dir = cfg.model_dir.clone();
            let precision = cfg.precision;
            let host = Arc::new(LazyModelHost::new_blocking(cfg.lazy, move || {
                let backend =
                    gpu_rt::metal().map_err(|e| format!("Metal backend init failed: {e}"))?;
                let engine = KokoroEngine::load(&load_dir, precision, Arc::new(backend))
                    .map_err(|e| format!("Kokoro load failed: {e}"))?;
                Ok(StandaloneTtsEngine::Kokoro(Box::new(engine)))
            }));
            (available_voices, cfg.default_voice, host)
        };

        Ok(Self {
            served_id: cfg.served_id,
            is_qwen3_tts,
            default_voice,
            default_speed,
            precision: cfg.precision,
            qwen3_vocoder_precision: cfg.qwen3_vocoder_precision,
            stream_interval_secs,
            available_voices,
            host,
            gpu_gate: Arc::new(Semaphore::new(1)),
            metrics: Arc::new(TtsMetrics::default()),
            seed_counter: AtomicU64::new(0xC0C0_2026_1203),
            stopping: AtomicBool::new(false),
        })
    }

    pub fn served_id(&self) -> &str {
        &self.served_id
    }

    pub fn tts_engine_str(&self) -> &'static str {
        if self.is_qwen3_tts {
            "qwen3_tts"
        } else {
            "kokoro"
        }
    }

    pub fn default_voice(&self) -> &str {
        &self.default_voice
    }

    pub fn default_speed(&self) -> f32 {
        self.default_speed
    }

    pub fn precision(&self) -> KokoroPrecision {
        self.precision
    }

    pub fn precision_str(&self) -> &'static str {
        if self.is_qwen3_tts {
            match self.qwen3_vocoder_precision {
                VocoderPrecision::Bf16 => "bf16",
                VocoderPrecision::F32 => "f32",
            }
        } else {
            match self.precision {
                KokoroPrecision::Bf16 => "bf16",
                KokoroPrecision::F32 => "f32",
            }
        }
    }

    pub fn available_voices(&self) -> &BTreeSet<String> {
        &self.available_voices
    }

    pub fn host(&self) -> &Arc<LazyModelHost<StandaloneTtsEngine>> {
        &self.host
    }

    pub fn metrics(&self) -> &Arc<TtsMetrics> {
        &self.metrics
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
        self.metrics.render_prometheus(self.host.status().loaded)
    }

    /// Validate, lazily load if needed, and synthesize speech via Qwen3-TTS or Kokoro-82M.
    pub async fn synthesize(&self, req: SpeechRequest) -> Result<SpeechOutput, TtsError> {
        if self.is_stopping() {
            return Err(TtsError::ShuttingDown);
        }

        if self.is_qwen3_tts {
            let speaker = match req.voice.as_deref() {
                Some(v) => validate_qwen3_speaker_available(v, &self.available_voices)?,
                None => self.default_voice.clone(),
            };
            let (text_spans, spoken_text) =
                prepare_qwen3_text_spans(&req.input, req.input_format, req.normalize)?;

            let lease = self.host.acquire().await.map_err(TtsError::Engine)?;
            let _permit = self
                .gpu_gate
                .acquire()
                .await
                .map_err(|_| TtsError::ShuttingDown)?;

            let seed_base = req
                .seed
                .unwrap_or_else(|| self.seed_counter.fetch_add(1, Ordering::Relaxed));
            let response_format = req.response_format;
            let persona = req.persona;
            let instruct = req.instruct;
            let stream_interval = self.stream_interval_secs;
            let output = tokio::task::spawn_blocking(move || -> Result<SpeechOutput, TtsError> {
                let StandaloneTtsEngine::Qwen3(ref guard) = *lease.get() else {
                    return Err(TtsError::Engine(
                        "unexpected TTS backend variant".to_owned(),
                    ));
                };
                let mut eng = guard.lock().unwrap_or_else(|e| e.into_inner());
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

            self.metrics.record_request(output.samples_count);
            return Ok(output);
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
        let _permit = self
            .gpu_gate
            .acquire()
            .await
            .map_err(|_| TtsError::ShuttingDown)?;

        let seed_base = req
            .seed
            .unwrap_or_else(|| self.seed_counter.fetch_add(1, Ordering::Relaxed));
        let response_format = req.response_format;
        let output = tokio::task::spawn_blocking(move || -> Result<SpeechOutput, TtsError> {
            let StandaloneTtsEngine::Kokoro(ref kokoro) = *lease.get() else {
                return Err(TtsError::Engine(
                    "unexpected TTS backend variant".to_owned(),
                ));
            };
            let segments = synthesize_kokoro_spans(kokoro, &phoneme_spans, &voice, seed_base)?;
            Ok(encode_speech_output(
                &segments,
                response_format,
                spoken_text,
            ))
        })
        .await
        .map_err(|e| TtsError::Engine(format!("TTS worker task failed: {e}")))??;

        self.metrics.record_request(output.samples_count);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phoneme_chunk_splitter_keeps_chunks_bounded() {
        let long = "həlˈO ".repeat(120);
        let chunks = split_phoneme_chunks(&long, 50);
        assert!(chunks.len() > 1);
        for c in &chunks {
            assert!(c.chars().count() <= 50, "chunk too long: {}", c.len());
            assert!(!c.is_empty());
        }
    }

    #[test]
    fn prepare_speech_spans_normalizes_and_validates() {
        let (spans, spoken) = prepare_speech_spans(
            "The RTX 5090 costs $2000.",
            0.97,
            SpeechInputFormat::Text,
            true,
        )
        .expect("prepare");
        assert!(!spans.is_empty());
        assert!(spoken.to_lowercase().contains("dollar"), "spoken={spoken}");

        let (raw_spans, raw_spoken) =
            prepare_speech_spans("həlˈO wˈɜːld", 1.0, SpeechInputFormat::Phonemes, true)
                .expect("raw phonemes");
        assert_eq!(raw_spans.len(), 1);
        assert!(!raw_spoken.is_empty());

        assert!(matches!(
            prepare_speech_spans("   ", 1.0, SpeechInputFormat::Text, true),
            Err(TtsError::InvalidInput(_))
        ));
    }
}
