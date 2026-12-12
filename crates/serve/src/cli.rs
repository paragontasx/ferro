//! Hand-written `--serve` command-line parser.
//!
//! Fixes the exact refusal lines and exit code (2) for `--serve` mode by parsing argv directly in
//! two passes rather than going through `clap`.

use std::fmt;
use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};

use crate::exit::EXIT_USAGE;

/// Default bind host when `--host` is absent (C2).
pub const DEFAULT_HOST: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

/// Default per-slot context size in `--serve` mode (E4-D13).
pub const DEFAULT_CTX_SIZE: u64 = 32_768;

/// Default idle prefill chunk rows in `--serve`, `preflight`, and `load` (`2048`, `4096`, or `8192`).
pub const DEFAULT_PREFILL_CHUNK: u32 = 2048;

/// Inclusive range of `--ctx-size` (C2, §5.1).
pub const MIN_CTX_SIZE: u64 = 1;
pub const MAX_CTX_SIZE: u64 = 1_048_576;

/// Default and inclusive range of `--max-concurrent` (C2, §5.1).
pub const DEFAULT_MAX_CONCURRENT: usize = 1;
pub const MIN_MAX_CONCURRENT: usize = 1;
pub const MAX_MAX_CONCURRENT: usize = 64;

/// Inclusive range of `--max-resident-mem <n>GB` in GiB (C2, §5.1).
pub const MIN_MAX_RESIDENT_MEM_GIB: u64 = 1;
pub const MAX_MAX_RESIDENT_MEM_GIB: u64 = 4096;

/// Bytes per GiB (`GB` in `--max-resident-mem <n>GB`, C2).
pub const GIB: u64 = 1 << 30;

/// Bytes per MiB (`--max-body-mib <n>`).
pub const MIB: usize = 1 << 20;

/// Default and inclusive range of `--max-body-mib` in MiB.
pub const DEFAULT_MAX_BODY_MIB: usize = 256;
pub const MIN_MAX_BODY_MIB: usize = 1;
pub const MAX_MAX_BODY_MIB: usize = 1024;

/// Inclusive range of `--prefix-cache-disk <n>GB` in GiB (HR-NAX F6).
pub const MIN_PREFIX_CACHE_DISK_GIB: u64 = 1;
pub const MAX_PREFIX_CACHE_DISK_GIB: u64 = 64;

/// Default and inclusive range of `--dimensions` for EmbeddingGemma 2 (`64..=768`).
pub const DEFAULT_EMBEDDING_DIMENSIONS: usize = model_embeddinggemma2::DEFAULT_EMBEDDING_DIM;
pub const MIN_EMBEDDING_DIMENSIONS: usize = model_embeddinggemma2::MIN_MATRYOSHKA_DIM;
pub const MAX_EMBEDDING_DIMENSIONS: usize = model_embeddinggemma2::DEFAULT_EMBEDDING_DIM;

/// Default `--idle-unload-secs` (`0` = disabled).
pub const DEFAULT_IDLE_UNLOAD_SECS: u64 = 0;

/// Default and minimum active `--default-thinking-budget` (`0` = off; `>= 64` = active).
pub const DEFAULT_THINKING_BUDGET: u32 = 0;
pub const MIN_THINKING_BUDGET: u32 = chat::api::MIN_THINKING_BUDGET;

/// Default and minimum `--think-warn1-cap` (Stage 1 threshold cap).
pub const DEFAULT_THINK_WARN1_CAP: u32 = 32_768;
pub const MIN_THINK_WARN1_CAP: u32 = 32;

/// Default and minimum `--think-reserve-answer` (tokens reserved for the final answer/tool call).
pub const DEFAULT_THINK_RESERVE_ANSWER: u32 = 2_048;
pub const MIN_THINK_RESERVE_ANSWER: u32 = 64;

/// Default and inclusive range of `--iq-max-lanes` (Wave 4 `T5`).
pub const DEFAULT_IQ_MAX_LANES: usize = 4;
pub const MIN_IQ_MAX_LANES: usize = 2;
pub const MAX_IQ_MAX_LANES: usize = 16;

/// Default and minimum `--iq-tool-rtok` reasoning-token fast-path threshold (Wave 4 `T5`).
pub const DEFAULT_IQ_TOOL_RTOK: u64 = 6_000;
pub const MIN_IQ_TOOL_RTOK: u64 = 1;

/// Default `--iq-conf-mean` mean reasoning logprob gate (Wave 4 `T5`).
pub const DEFAULT_IQ_CONF_MEAN: f32 = -0.95;

/// Default `--iq-conf-tail` tail-512 reasoning logprob gate (Wave 4 `T5`).
pub const DEFAULT_IQ_CONF_TAIL: f32 = -1.15;

/// Default `--iq-beta` inverse-temperature for confidence-weighted voting (Wave 4 `T5`).
pub const DEFAULT_IQ_BETA: f32 = 4.0;

/// Default Kokoro voice blend specification (`--live-voice`).
pub const DEFAULT_LIVE_VOICE: &str = "af_heart:0.7,af_bella:0.3";

/// Default Qwen3-TTS CustomVoice speaker (`--live-voice` when omitted with Qwen3-TTS).
pub const DEFAULT_QWEN3_VOICE: &str = tts_qwen3::DEFAULT_SPEAKER;

/// Default Fish Audio Drama 3 voice preset (`--live-voice` when omitted with Drama 3).
pub const DEFAULT_DRAMA3_VOICE: &str = tts_drama3::DEFAULT_VOICE_NAME;

/// Tiered Mouth auto-selection policy (`--tts-tier`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum TtsTier {
    #[default]
    #[value(name = "auto")]
    Auto,
    #[value(name = "drama3-3bit")]
    Drama3_3Bit,
    #[value(name = "drama3-2bpw")]
    Drama3_2Bpw,
    #[value(name = "qwen3-1.7b")]
    Qwen3_1_7B,
    #[value(name = "qwen3-0.6b")]
    Qwen3_0_6B,
    #[value(name = "kokoro")]
    Kokoro,
}

impl TtsTier {
    pub fn from_flag(val: &str) -> Option<Self> {
        match val.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "drama3-3bit" => Some(Self::Drama3_3Bit),
            "drama3-2bpw" | "drama3-exl3" | "drama3-2.5bpw" => Some(Self::Drama3_2Bpw),
            "qwen3-1.7b" | "qwen3-1b7" => Some(Self::Qwen3_1_7B),
            "qwen3-0.6b" | "qwen3-0b6" => Some(Self::Qwen3_0_6B),
            "kokoro" => Some(Self::Kokoro),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Drama3_3Bit => "drama3-3bit",
            Self::Drama3_2Bpw => "drama3-2bpw",
            Self::Qwen3_1_7B => "qwen3-1.7b",
            Self::Qwen3_0_6B => "qwen3-0.6b",
            Self::Kokoro => "kokoro",
        }
    }
}

/// Built-in Qwen3-TTS CustomVoice speaker names.
pub const QWEN3_SPEAKERS: &[&str] = &[
    "serena", "vivian", "ryan", "aiden", "eric", "dylan", "uncle_fu", "ono_anna", "sohee",
];

/// Default Kokoro speech speed multiplier (`--live-speed`).
pub const DEFAULT_LIVE_SPEED: f32 = 0.97;

/// Inclusive clamp range for `--live-speed`.
pub const MIN_LIVE_SPEED: f32 = 0.5;
pub const MAX_LIVE_SPEED: f32 = 2.0;

/// Default Qwen3-TTS streaming chunk interval in seconds (`--tts-stream-interval`).
pub const DEFAULT_TTS_STREAM_INTERVAL_SECS: f32 = tts_qwen3::DEFAULT_STREAMING_INTERVAL_SECS;

/// Inclusive clamp range for `--tts-stream-interval` in seconds.
pub const MIN_TTS_STREAM_INTERVAL_SECS: f32 = 0.1;
pub const MAX_TTS_STREAM_INTERVAL_SECS: f32 = 2.0;

/// Returns `true` if `name` matches one of the built-in Qwen3-TTS CustomVoice speakers
/// (case-insensitive, trimmed).
pub fn is_qwen3_speaker(name: &str) -> bool {
    let key = name.trim();
    !key.is_empty() && QWEN3_SPEAKERS.iter().any(|s| s.eq_ignore_ascii_case(key))
}

/// Resolve the effective default voice for either Qwen3-TTS or Kokoro given the parsed
/// `--live-voice` value and whether `--live-voice` was explicitly provided on the CLI.
///
/// - When `is_qwen3_tts == true`:
///   - Omitted (`!explicit`) -> `"serena"`.
///   - Explicit Kokoro blend (contains `:` or `,`) or unrecognized speaker -> falls back cleanly
///     to `"serena"`.
///   - Explicit known Qwen3 speaker -> normalized lowercase speaker name.
/// - When `is_qwen3_tts == false` (Kokoro):
///   - Preserves `raw` (which defaults to `"af_heart:0.7,af_bella:0.3"`).
pub fn resolve_default_live_voice(raw: &str, explicit: bool, is_qwen3_tts: bool) -> String {
    if !is_qwen3_tts {
        return raw.to_owned();
    }
    if !explicit {
        return DEFAULT_QWEN3_VOICE.to_owned();
    }
    let trimmed = raw.trim();
    if trimmed.contains(':') || trimmed.contains(',') || !is_qwen3_speaker(trimmed) {
        return DEFAULT_QWEN3_VOICE.to_owned();
    }
    trimmed.to_ascii_lowercase()
}

/// Resolve the effective default voice for Drama 3, Qwen3-TTS, or Kokoro.
pub fn resolve_default_live_voice_for_kind(
    raw: &str,
    explicit: bool,
    kind: crate::boot::TtsKind,
) -> String {
    match kind {
        crate::boot::TtsKind::Drama3 => {
            if !explicit {
                return DEFAULT_DRAMA3_VOICE.to_owned();
            }
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || trimmed.contains(':')
                || trimmed.contains(',')
                || tts_drama3::is_legacy_preset_alias(trimmed)
            {
                return DEFAULT_DRAMA3_VOICE.to_owned();
            }
            trimmed.to_owned()
        }
        crate::boot::TtsKind::Qwen3Tts => resolve_default_live_voice(raw, explicit, true),
        crate::boot::TtsKind::Kokoro => raw.to_owned(),
    }
}

/// Validates a `--live-voice` argument (accepts Kokoro blend specs AND named presets like `relay-drama3`).
fn is_valid_live_voice_flag(val: &str) -> bool {
    let trimmed = val.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return false;
    }
    if tts_kokoro::parse_voice_spec(trimmed).is_ok() {
        return true;
    }
    // Named preset (e.g. `relay-drama3`, `haru-warm`) for Drama 3 or Qwen3-1.7B-Base.
    trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Parse and clamp `--tts-stream-interval <SECS>` (finite, `> 0.0`, clamped `0.1..=2.0`).
pub fn parse_tts_stream_interval(val: &str) -> Option<f32> {
    val.parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.clamp(MIN_TTS_STREAM_INTERVAL_SECS, MAX_TTS_STREAM_INTERVAL_SECS))
}

/// Clap `value_parser` for `--tts-stream-interval <SECS>`.
pub fn parse_tts_stream_interval_clap(s: &str) -> Result<f32, String> {
    parse_tts_stream_interval(s).ok_or_else(|| {
        format!("expected a finite positive number in seconds (clamped 0.1..=2.0), got {s:?}")
    })
}

/// Weight storage precision for Kokoro-82M / Qwen3-TTS vocoder (`--tts-dtype bf16|f32`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum TtsDtype {
    #[default]
    #[value(name = "bf16")]
    Bf16,
    #[value(name = "f32")]
    F32,
}

impl TtsDtype {
    pub fn from_flag(val: &str) -> Option<Self> {
        match val {
            "bf16" => Some(Self::Bf16),
            "f32" => Some(Self::F32),
            _ => None,
        }
    }

    pub fn to_kokoro(self) -> tts_kokoro::KokoroPrecision {
        match self {
            Self::Bf16 => tts_kokoro::KokoroPrecision::Bf16,
            Self::F32 => tts_kokoro::KokoroPrecision::F32,
        }
    }

    pub fn to_qwen3_vocoder(self) -> tts_qwen3::VocoderPrecision {
        match self {
            Self::Bf16 => tts_qwen3::VocoderPrecision::Bf16,
            Self::F32 => tts_qwen3::VocoderPrecision::F32,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }
}

/// KV cache storage precision (`--kv-dtype bf16|f16|f32|q8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum KvDtype {
    #[value(name = "bf16")]
    Bf16,
    #[value(name = "f16", alias = "fp16")]
    F16,
    #[value(name = "f32")]
    F32,
    #[value(name = "q8")]
    Q8,
}

impl KvDtype {
    pub fn from_flag(val: &str) -> Option<Self> {
        match val {
            "bf16" => Some(Self::Bf16),
            "f16" | "fp16" => Some(Self::F16),
            "f32" => Some(Self::F32),
            "q8" => Some(Self::Q8),
            _ => None,
        }
    }

    pub fn to_elem(self) -> gpu_rt::Elem {
        match self {
            Self::Bf16 => gpu_rt::Elem::BF16,
            Self::F16 => gpu_rt::Elem::F16,
            Self::F32 => gpu_rt::Elem::F32,
            Self::Q8 => gpu_rt::Elem::U8,
        }
    }

    pub fn bits(self) -> u32 {
        match self {
            Self::Bf16 | Self::F16 => 16,
            Self::F32 => 32,
            Self::Q8 => 8,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::Q8 => "q8",
        }
    }
}

/// Activation precision for exact BF16 attention linears and native NVFP4/MXFP8 routed experts
/// (`--act-dtype f16|f32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ActDtype {
    #[value(name = "f16")]
    F16,
    #[value(name = "f32")]
    F32,
}

impl ActDtype {
    pub fn from_flag(val: &str) -> Option<Self> {
        match val {
            "f16" => Some(Self::F16),
            "f32" => Some(Self::F32),
            _ => None,
        }
    }

    pub fn to_elem(self) -> gpu_rt::Elem {
        match self {
            Self::F16 => gpu_rt::Elem::F16,
            Self::F32 => gpu_rt::Elem::F32,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }
}

/// PLE n-gram embedding table residency mode for Qwen4 (`--ple-mode mmap|resident`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum PleMode {
    #[default]
    #[value(name = "mmap")]
    Mmap,
    #[value(name = "resident")]
    Resident,
}

impl PleMode {
    pub fn from_flag(val: &str) -> Option<Self> {
        match val {
            "mmap" => Some(Self::Mmap),
            "resident" => Some(Self::Resident),
            _ => None,
        }
    }

    pub fn to_qwen4(self) -> model_qwen4::PleMode {
        match self {
            Self::Mmap => model_qwen4::PleMode::Mmap,
            Self::Resident => model_qwen4::PleMode::Resident,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mmap => "mmap",
            Self::Resident => "resident",
        }
    }
}

/// EXL3/EXLR8 dense trunk BF16 unpack policy (`--exl3-unpack-trunk auto|bf16|off`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Exl3TrunkMode {
    #[default]
    #[value(name = "auto")]
    Auto,
    #[value(name = "bf16")]
    Bf16,
    #[value(name = "off")]
    Off,
}

impl Exl3TrunkMode {
    pub fn from_flag(val: &str) -> Option<Self> {
        match val {
            "auto" => Some(Self::Auto),
            "bf16" => Some(Self::Bf16),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn to_qwen4(self) -> model_qwen4::Exl3TrunkMode {
        match self {
            Self::Auto => model_qwen4::Exl3TrunkMode::Auto,
            Self::Bf16 => model_qwen4::Exl3TrunkMode::Bf16,
            Self::Off => model_qwen4::Exl3TrunkMode::Off,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Off => "off",
        }
    }
}

/// Disk `MTLBinaryArchive` pipeline cache policy (`--pipeline-cache auto|off|PATH`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum PipelineCacheMode {
    /// Default: `~/Library/Caches/ferro/pso-<gpu>-<os_build>-<git_hash>.bin`
    /// (overridden if `FERRO_PIPELINE_CACHE` is set).
    #[default]
    Auto,
    /// Disable disk `MTLBinaryArchive` caching (`--pipeline-cache off`).
    Off,
    /// Explicit archive file path (`--pipeline-cache <PATH>`).
    Path(PathBuf),
}

impl PipelineCacheMode {
    pub fn from_flag(val: &str) -> Option<Self> {
        if val.is_empty() || val.contains('\0') {
            return None;
        }
        match val {
            "auto" => Some(Self::Auto),
            "off" => Some(Self::Off),
            other => Some(Self::Path(PathBuf::from(other))),
        }
    }

    #[cfg(target_os = "macos")]
    pub fn to_gpu_rt(&self) -> gpu_rt::metal::PipelineCacheMode {
        match self {
            Self::Auto => gpu_rt::metal::PipelineCacheMode::Auto,
            Self::Off => gpu_rt::metal::PipelineCacheMode::Off,
            Self::Path(p) => gpu_rt::metal::PipelineCacheMode::Path(p.clone()),
        }
    }
}

/// Initializes `gpu-rt`'s `MTLBinaryArchive` fingerprint and cache mode from process argv
/// before any [`gpu_rt::MetalBackend`] is opened.
#[cfg(target_os = "macos")]
pub fn init_pipeline_cache_from_argv(args: &[String]) {
    gpu_rt::metal::set_pipeline_fingerprint(env!("HIVENGINE_GIT_HASH"));
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--pipeline-cache"
            && let Some(val) = args.get(i + 1)
            && !val.starts_with("--")
        {
            if let Some(mode) = PipelineCacheMode::from_flag(val) {
                gpu_rt::metal::set_pipeline_cache_mode(mode.to_gpu_rt());
            }
            i += 2;
            continue;
        }
        i += 1;
    }
}

#[cfg(not(target_os = "macos"))]
pub fn init_pipeline_cache_from_argv(_args: &[String]) {}

/// Device weight precision for DFlash2 drafter layer projections and `fc` (`--drafter-dtype i8|bf16`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DrafterDtype {
    #[default]
    #[value(name = "i8", alias = "int8")]
    I8,
    #[value(name = "bf16")]
    Bf16,
}

impl DrafterDtype {
    pub fn from_flag(val: &str) -> Option<Self> {
        match val {
            "i8" | "int8" => Some(Self::I8),
            "bf16" => Some(Self::Bf16),
            _ => None,
        }
    }

    pub fn to_dflash(self) -> dflash::DrafterWeightDtype {
        match self {
            Self::I8 => dflash::DrafterWeightDtype::Int8,
            Self::Bf16 => dflash::DrafterWeightDtype::Bf16,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::Bf16 => "bf16",
        }
    }
}

/// Secret API key read once from the variable named by `--api-key-env` (C2, C3, §5.4).
///
/// Both [`fmt::Debug`] and [`fmt::Display`] are redacted and never print the secret value.
#[derive(Clone)]
pub struct ApiKey(String);

impl ApiKey {
    /// Wrap a non-empty secret key value.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Secret key bytes for authentication checks.
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }

    /// Secret key as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Constant-time equality check for `Authorization: Bearer <key>` (§5.4).
    pub fn ct_eq(&self, candidate: &[u8]) -> bool {
        let a = self.0.as_bytes();
        let b = candidate;
        let max_len = a.len().max(b.len());
        let mut diff: u8 = u8::from(a.len() != b.len());
        for i in 0..max_len {
            let x = if i < a.len() { a[i] } else { 0 };
            let y = if i < b.len() { b[i] } else { 0 };
            diff |= x ^ y;
        }
        std::hint::black_box(diff) == 0
    }
}

impl PartialEq for ApiKey {
    fn eq(&self, other: &Self) -> bool {
        self.ct_eq(other.as_bytes())
    }
}

impl Eq for ApiKey {}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

impl fmt::Display for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

/// Validated `--serve` arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct ServeArgs {
    /// Exact `--model` path string as given (never canonicalized, C2). Empty when `--voice-live`
    /// is set without `--model`.
    pub model: PathBuf,
    /// Served model id: the last path component of `model` as given (without resolving symlinks),
    /// or `"voice-live"` when `--voice-live` is set without `--model`.
    pub served_id: String,
    /// Bind IP literal (default `127.0.0.1`).
    pub host: IpAddr,
    /// Bind TCP port (`1..=65535`).
    pub port: u16,
    /// Environment variable name passed to `--api-key-env`, if any.
    pub api_key_env: Option<String>,
    /// Secret API key read once from `api_key_env`, if any (redacted in `Debug`).
    pub api_key: Option<ApiKey>,
    /// Context tokens per request slot (`1..=1_048_576`, default `32_768`).
    pub ctx_size: u64,
    /// Default completion length when a request omits one (`>= 1`, optional).
    pub max_tokens: Option<u64>,
    /// Concurrent request slots (`1..=64`, default `1`).
    pub max_concurrent: usize,
    /// Upper bound on resident memory in bytes (`n * 2^30`, `n` in `1..=4096`), optional.
    pub max_resident_mem_bytes: Option<u64>,
    /// Disable the DFlash2 speculative drafter even if `<pack>/dflash2/` is present (EI-D6, §9.5).
    pub no_drafter: bool,
    /// Checkpoint and reuse decoded (generated) token rows across turns (`true` by default in
    /// `--serve`; pass `--no-reuse-decode-prefix` or `--strict-prefill-prefix` for strict 0-ULP
    /// X1 prefill-only parity).
    pub reuse_decode_prefix: bool,
    /// Disk prefix cache byte budget from `--prefix-cache-disk <n>GB` (`n` in `1..=64`), optional.
    pub prefix_cache_disk_bytes: Option<u64>,
    /// Optional override folder for the disk prefix cache (`--prefix-cache-disk-dir <PATH>`).
    pub prefix_cache_disk_dir: Option<PathBuf>,
    /// Optional KV cache precision override (`--kv-dtype bf16|f16|f32|q8`); defaults from pack (`f32` on N1, `bf16` on Q1/N0).
    pub kv_dtype: Option<KvDtype>,
    /// Optional activation precision override (`--act-dtype f16|f32`); defaults from pack (`f32` on N1, `f16` on Q1/N0).
    pub act_dtype: Option<ActDtype>,
    /// Optional drafter weight precision (`--drafter-dtype i8|bf16`); defaults to `i8`.
    pub drafter_dtype: Option<DrafterDtype>,
    /// Optional standalone DFlash2 drafter directory path (`--drafter-path <PATH>`), used when
    /// the drafter is stored outside `<pack>/dflash2/`.
    pub drafter_path: Option<PathBuf>,
    /// Maximum tokens per idle prefill chunk (`--prefill-chunk 2048|4096|8192`, default `2048`;
    /// Qwen4 auto-sizes up to `4096` on `>= 64 GiB` hosts when omitted).
    pub prefill_chunk: u32,
    /// True when `--prefill-chunk` was explicitly provided on the CLI.
    pub prefill_chunk_explicit: bool,
    /// Maximum HTTP request body size in MiB (`--max-body-mib 1..=1024`, default `256`).
    pub max_body_mib: usize,
    /// Default Matryoshka output dimensions for embedding models (`--dimensions 64..=768`, default `768`).
    pub dimensions: usize,
    /// Skip vision tower weights/scratch (`--disable-vision`, default `true` for text-only EmbeddingGemma 2).
    pub disable_vision: bool,
    /// True when `--disable-vision` was explicitly provided on the CLI (used by multimodal models like Qwen4).
    pub disable_vision_explicit: bool,
    /// Skip audio tower weights/scratch (`--disable-audio`, default `true` for text-only EmbeddingGemma 2).
    pub disable_audio: bool,
    /// Defer model loading until the first request (`--lazy`, default `false`).
    pub lazy: bool,
    /// Unload idle model weights after `N` seconds (`--idle-unload-secs <N>`, `0` = disabled).
    pub idle_unload_secs: u64,
    /// Default TTS voice or blend spec (`--live-voice`, default `"af_heart:0.7,af_bella:0.3"` for
    /// Kokoro or `"serena"` when omitted with Qwen3-TTS).
    pub live_voice: String,
    /// True when `--live-voice` was explicitly provided on the CLI.
    pub live_voice_explicit: bool,
    /// Default Kokoro speech speed multiplier (`--live-speed`, default `0.97`, clamped `0.5..=2.0`).
    pub live_speed: f32,
    /// TTS weight precision (`--tts-dtype bf16|f32`, default `bf16` for Kokoro, `f32` for Qwen3-TTS vocoder).
    pub tts_dtype: TtsDtype,
    /// True when `--tts-dtype` was explicitly provided on the CLI.
    pub tts_dtype_explicit: bool,
    /// Qwen3-TTS / Drama 3 streaming chunk interval in seconds (`--tts-stream-interval`, default `0.4` for Qwen3 / `0.32` for Drama 3, clamped `0.1..=2.0`).
    pub tts_stream_interval: f32,
    /// True when `--tts-stream-interval` was explicitly provided on the CLI.
    pub tts_stream_interval_explicit: bool,
    /// Enable Live Voice serving mode (`--voice-live`).
    pub voice_live: bool,
    /// Silero VAD pack directory (`--vad <DIR>`, required with `--voice-live`).
    pub vad: Option<PathBuf>,
    /// Smart-Turn v3 / v3.2 pack directory or ONNX path (`--turn <PATH>`, required with `--voice-live`).
    pub turn: Option<PathBuf>,
    /// Optional LiveKit Turn Detector (`v0.4.1-intl`) snapshot directory (`--livekit-eot <DIR>`).
    pub livekit_eot: Option<PathBuf>,
    /// Parakeet-TDT-0.6B (v2 or v3) pack directory (`--asr <DIR>`, required with `--voice-live`).
    pub asr: Option<PathBuf>,
    /// Qwen3-TTS, Drama 3, or Kokoro-82M pack directory (`--tts <DIR>`, or auto-resolved by `--tts-tier`).
    pub tts: Option<PathBuf>,
    /// Tiered Mouth auto-selection (`--tts-tier auto|drama3-3bit|drama3-2bpw|qwen3-1.7b|qwen3-0.6b|kokoro`).
    pub tts_tier: TtsTier,
    /// True when `--tts-tier` was explicitly provided on the CLI.
    pub tts_tier_explicit: bool,
    /// Qwen4 PLE n-gram table residency mode (`--ple-mode mmap|resident`, default `mmap`).
    pub ple_mode: PleMode,
    /// Optional standalone lossless Q8/BF16 PLE n-gram table path (`--ple-path <PATH>`).
    pub ple_path: Option<PathBuf>,
    /// Allow lossy `< 8`-bit PLE tables in Qwen4 packs (`--allow-lossy-ple`, default `false`).
    pub allow_lossy_ple: bool,
    /// EXL3/EXLR8 dense trunk BF16 unpack policy (`--exl3-unpack-trunk auto|bf16|off`, default `auto`).
    pub exl3_unpack_trunk: Exl3TrunkMode,
    /// Optional explicit override for the embedded macOS menu bar icon (`--menubar` / `--no-menubar`).
    /// `None` enables it automatically in macOS GUI sessions for non-toy chat LLM packs.
    pub menubar: Option<bool>,
    /// Default per-request reasoning token budget (`--default-thinking-budget <N>`, `0` = off, or `>= 64`).
    pub default_thinking_budget: u32,
    /// Cap on Stage 1 soft-landing warning threshold (`--think-warn1-cap <N>`, default `32768`, `>= 32`).
    pub think_warn1_cap: u32,
    /// Answer-token reserve kept inside `max_tokens` when soft thinking landing is active
    /// (`--think-reserve-answer <N>`, default `2048`, `>= 64`).
    pub think_reserve_answer: u32,
    /// Auto-derive a thinking budget from `max_tokens` when the caller omits `thinking_budget`
    /// (`--soft-think-landing`, default `false`).
    pub soft_think_landing: bool,
    /// Enable in-engine real-time reasoning loop-guard (`--loop-guard`, default `false`).
    pub loop_guard: bool,
    /// Enable hysteresis prefix-preserving context compaction (`--context-compact`, default `false`).
    pub context_compact: bool,
    /// Enable adaptive IQ quorum/consensus routing for bare `<model>` requests (`--iq-default`, default `false`).
    pub iq_default: bool,
    /// Maximum total lanes (Lane 0 + siblings) for IQ escalation (`--iq-max-lanes 2..=16`, default `4`).
    pub iq_max_lanes: usize,
    /// Reasoning-token threshold above which Lane 0 escalates (`--iq-tool-rtok <N>`, default `6000`, `>= 1`).
    pub iq_tool_rtok: u64,
    /// Minimum mean reasoning logprob for Lane 0 fast accept (`--iq-conf-mean <f32>`, default `-0.95`, `<= 0.0`).
    pub iq_conf_mean: f32,
    /// Minimum tail-512 reasoning logprob for Lane 0 fast accept (`--iq-conf-tail <f32>`, default `-1.15`, `<= 0.0`).
    pub iq_conf_tail: f32,
    /// Confidence weighting exponent scale (`--iq-beta <f32>`, default `4.0`, `> 0.0`).
    pub iq_beta: f32,
    /// Disk `MTLBinaryArchive` pipeline cache policy (`--pipeline-cache auto|off|PATH`, default `auto`).
    pub pipeline_cache: PipelineCacheMode,
}

impl ServeArgs {
    /// Upper bound on resident memory in GiB, if `--max-resident-mem` was provided.
    pub fn max_resident_mem_gib(&self) -> Option<u64> {
        self.max_resident_mem_bytes.map(|b| b / GIB)
    }

    /// Maximum HTTP request body size in bytes (`max_body_mib * 2^20`).
    pub fn max_body_bytes(&self) -> usize {
        self.max_body_mib * MIB
    }

    /// Resolve the effective default voice for Qwen3-TTS vs Kokoro.
    pub fn resolve_default_voice(&self, is_qwen3_tts: bool) -> String {
        resolve_default_live_voice(&self.live_voice, self.live_voice_explicit, is_qwen3_tts)
    }

    /// Resolve the effective default voice for Drama 3, Qwen3-TTS, or Kokoro.
    pub fn resolve_default_voice_for_kind(&self, kind: crate::boot::TtsKind) -> String {
        resolve_default_live_voice_for_kind(&self.live_voice, self.live_voice_explicit, kind)
    }

    /// Resolve the effective streaming interval in seconds (`0.32` default for Drama 3, `0.4` default for Qwen3-TTS).
    pub fn resolve_tts_stream_interval(&self, kind: crate::boot::TtsKind) -> f32 {
        if self.tts_stream_interval_explicit {
            self.tts_stream_interval
        } else {
            match kind {
                crate::boot::TtsKind::Drama3 => tts_drama3::DEFAULT_STREAMING_INTERVAL_SECS,
                crate::boot::TtsKind::Qwen3Tts | crate::boot::TtsKind::Kokoro => {
                    DEFAULT_TTS_STREAM_INTERVAL_SECS
                }
            }
        }
    }

    /// Resolve the Qwen3-TTS vocoder precision (`F32` by default unless `--tts-dtype` was passed).
    pub fn qwen3_vocoder_precision(&self) -> tts_qwen3::VocoderPrecision {
        if self.tts_dtype_explicit {
            self.tts_dtype.to_qwen3_vocoder()
        } else {
            tts_qwen3::VocoderPrecision::F32
        }
    }
}

/// CLI refusal error for `--serve` mode; every variant maps to exit code 2 (C2, C7, X5).
///
/// Never stores an environment variable's secret value, so neither `Display` nor `Debug` can leak
/// the API key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliError {
    /// Unknown flag, reserved flag name, `--flag=value`, or stray non-flag/non-value word.
    UnknownFlag(String),
    /// Recognized later-milestone flag (`--kv-quant`, `--prefix-cache-mem`, `--prefix-cache-disk`,
    /// `--no-drafter`) not supported by this E4 build.
    UnsupportedFlag(String),
    /// Missing, repeated, or out-of-range value; missing required flag; non-loopback `--host`
    /// without `--api-key-env`; or unset/empty `--api-key-env` variable.
    BadValue(String),
}

impl CliError {
    /// Contract C7 exit code for all CLI usage errors (`2`).
    pub fn exit_code(&self) -> u8 {
        EXIT_USAGE
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::UnknownFlag(flag) => write!(f, "hivengine: unknown flag {flag}"),
            CliError::UnsupportedFlag(flag) => {
                write!(f, "hivengine: {flag} is not supported by this build")
            }
            CliError::BadValue(flag) => write!(f, "hivengine: bad value for {flag}"),
        }
    }
}

impl std::error::Error for CliError {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlagKind {
    /// `--serve`, `--no-drafter`, `--reuse-decode-prefix`, `--no-reuse-decode-prefix`,
    /// `--strict-prefill-prefix`
    BoolE4,
    /// `--model`, `--host`, `--port`, `--api-key-env`, `--ctx-size`, `--max-tokens`,
    /// `--max-concurrent`, `--max-resident-mem`, `--prefix-cache-disk`, `--prefix-cache-disk-dir`
    ValueE4,
    /// `--kv-quant`, `--prefix-cache-mem`
    UnsupportedLaterMilestone,
}

fn classify_flag(word: &str) -> Option<FlagKind> {
    match word {
        "--serve"
        | "--no-drafter"
        | "--reuse-decode-prefix"
        | "--no-reuse-decode-prefix"
        | "--strict-prefill-prefix"
        | "--disable-vision"
        | "--disable-audio"
        | "--lazy"
        | "--voice-live"
        | "--allow-lossy-ple"
        | "--menubar"
        | "--no-menubar"
        | "--soft-think-landing"
        | "--loop-guard"
        | "--context-compact"
        | "--iq-default" => Some(FlagKind::BoolE4),
        "--model"
        | "--host"
        | "--port"
        | "--api-key-env"
        | "--ctx-size"
        | "--max-tokens"
        | "--max-concurrent"
        | "--max-resident-mem"
        | "--max-body-mib"
        | "--prefix-cache-disk"
        | "--prefix-cache-disk-dir"
        | "--kv-dtype"
        | "--act-dtype"
        | "--drafter-dtype"
        | "--drafter-path"
        | "--prefill-chunk"
        | "--dimensions"
        | "--idle-unload-secs"
        | "--live-voice"
        | "--live-speed"
        | "--tts-dtype"
        | "--tts-stream-interval"
        | "--vad"
        | "--turn"
        | "--livekit-eot"
        | "--asr"
        | "--tts"
        | "--tts-tier"
        | "--ple-mode"
        | "--ple-path"
        | "--exl3-unpack-trunk"
        | "--default-thinking-budget"
        | "--think-warn1-cap"
        | "--think-reserve-answer"
        | "--iq-max-lanes"
        | "--iq-tool-rtok"
        | "--iq-conf-mean"
        | "--iq-conf-tail"
        | "--iq-beta"
        | "--pipeline-cache" => Some(FlagKind::ValueE4),
        "--kv-quant" | "--prefix-cache-mem" => Some(FlagKind::UnsupportedLaterMilestone),
        // Reserved names (`--api-key`, `--drafter`, `--model-dir`, `--config-overrides`,
        // `--skip-mem-preflight`, `--no-metrics`), `--flag=value`, unknown flags, and stray words
        // all classify as `None` -> `UnknownFlag`.
        _ => None,
    }
}

/// Parse `<n>GB` with `n` in `range` into bytes (`n * 2^30`).
fn parse_gb(val: &str, range: std::ops::RangeInclusive<u64>) -> Option<u64> {
    val.strip_suffix("GB")
        .and_then(parse_strict_u64)
        .filter(|n| range.contains(n))
        .map(|n| n * GIB)
}

/// Parse strictly unsigned base-10 ASCII digits (rejects `+`, `-`, whitespace, underscores).
fn parse_strict_u64(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u64>().ok()
}

/// Parse `--prefill-chunk` strictly: accepts `"2048"`, `"4096"`, or `"8192"`.
pub fn parse_prefill_chunk(s: &str) -> Option<u32> {
    match s {
        "2048" => Some(2048),
        "4096" => Some(4096),
        "8192" => Some(8192),
        _ => None,
    }
}

/// Clap `value_parser` for `--prefill-chunk <2048|4096|8192>`.
pub fn parse_prefill_chunk_clap(s: &str) -> Result<u32, String> {
    parse_prefill_chunk(s).ok_or_else(|| format!("expected 2048, 4096, or 8192, got {s:?}"))
}

/// Extract the served model id as the last path component of `raw` WITHOUT resolving symlinks.
fn served_id_from_raw(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let name = Path::new(raw).file_name()?.to_str()?;
    if name.is_empty() {
        return None;
    }
    Some(name.to_owned())
}

/// Parse `--serve` arguments using the process environment (`std::env::var`).
///
/// Reads only the variable named by `--api-key-env` (if present) and never modifies the process
/// environment (C3).
pub fn parse_serve<S: AsRef<str>>(args: &[S]) -> Result<ServeArgs, CliError> {
    parse_serve_with_env(args, |name| std::env::var(name).ok())
}

/// Parse `--serve` arguments with an injectable environment lookup (for tests that must not mutate
/// process environment variables).
///
/// Implements the exact two-pass order of §5.1:
/// 1. Pass 1 (Names): rejects unknown flags, reserved flags, `--flag=value`, stray words, and
///    later-milestone flags (`--kv-quant`, `--prefix-cache-mem`, `--prefix-cache-disk`,
///    `--no-drafter`) in argument order before inspecting any value.
/// 2. Pass 2 (Values): checks missing, repeated, and out-of-range values, required flags,
///    `--api-key-env` lookup (X5), and loopback requirement without a key.
pub fn parse_serve_with_env<S, F>(args: &[S], mut env_lookup: F) -> Result<ServeArgs, CliError>
where
    S: AsRef<str>,
    F: FnMut(&str) -> Option<String>,
{
    // Pass 1: Names only, left-to-right.
    let mut i = 0;
    while i < args.len() {
        let word = args[i].as_ref();
        match classify_flag(word) {
            Some(FlagKind::BoolE4) => {
                i += 1;
            }
            Some(FlagKind::ValueE4) => {
                // Consume the following word as this flag's value unless it looks like another
                // `--...` flag (which lets Pass 1 still inspect that flag's name and lets Pass 2
                // report the missing value for `word`).
                if i + 1 < args.len() && !args[i + 1].as_ref().starts_with("--") {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            Some(FlagKind::UnsupportedLaterMilestone) => {
                return Err(CliError::UnsupportedFlag(word.to_owned()));
            }
            None => {
                return Err(CliError::UnknownFlag(word.to_owned()));
            }
        }
    }

    // Pass 2: Values, duplicates, ranges, and cross-flag checks, left-to-right.
    let mut saw_serve = false;
    let mut no_drafter = false;
    let mut reuse_decode_prefix: Option<bool> = None;
    let mut model: Option<(PathBuf, String)> = None;
    let mut host: Option<IpAddr> = None;
    let mut port: Option<u16> = None;
    let mut api_key_env: Option<(String, ApiKey)> = None;
    let mut ctx_size: Option<u64> = None;
    let mut max_tokens: Option<u64> = None;
    let mut max_concurrent: Option<usize> = None;
    let mut max_resident_mem_bytes: Option<u64> = None;
    let mut prefix_cache_disk_bytes: Option<u64> = None;
    let mut prefix_cache_disk_dir: Option<PathBuf> = None;
    let mut kv_dtype: Option<KvDtype> = None;
    let mut act_dtype: Option<ActDtype> = None;
    let mut drafter_dtype: Option<DrafterDtype> = None;
    let mut drafter_path: Option<PathBuf> = None;
    let mut prefill_chunk: Option<u32> = None;
    let mut max_body_mib: Option<usize> = None;
    let mut dimensions: Option<usize> = None;
    let mut saw_disable_vision = false;
    let mut saw_disable_audio = false;
    let mut lazy = false;
    let mut idle_unload_secs: Option<u64> = None;
    let mut live_voice: Option<String> = None;
    let mut live_speed: Option<f32> = None;
    let mut tts_dtype: Option<TtsDtype> = None;
    let mut tts_stream_interval: Option<f32> = None;
    let mut voice_live = false;
    let mut vad: Option<PathBuf> = None;
    let mut turn: Option<PathBuf> = None;
    let mut livekit_eot: Option<PathBuf> = None;
    let mut asr: Option<PathBuf> = None;
    let mut tts: Option<PathBuf> = None;
    let mut tts_tier: Option<TtsTier> = None;
    let mut ple_mode: Option<PleMode> = None;
    let mut ple_path: Option<PathBuf> = None;
    let mut allow_lossy_ple = false;
    let mut exl3_unpack_trunk: Option<Exl3TrunkMode> = None;
    let mut menubar: Option<bool> = None;
    let mut default_thinking_budget: Option<u32> = None;
    let mut think_warn1_cap: Option<u32> = None;
    let mut think_reserve_answer: Option<u32> = None;
    let mut soft_think_landing = false;
    let mut loop_guard = false;
    let mut context_compact = false;
    let mut iq_default = false;
    let mut iq_max_lanes: Option<usize> = None;
    let mut iq_tool_rtok: Option<u64> = None;
    let mut iq_conf_mean: Option<f32> = None;
    let mut iq_conf_tail: Option<f32> = None;
    let mut iq_beta: Option<f32> = None;
    let mut pipeline_cache: Option<PipelineCacheMode> = None;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_ref();
        if flag == "--serve" {
            if saw_serve {
                return Err(CliError::BadValue("--serve".to_owned()));
            }
            saw_serve = true;
            i += 1;
            continue;
        }
        if flag == "--no-drafter" {
            if no_drafter {
                return Err(CliError::BadValue("--no-drafter".to_owned()));
            }
            no_drafter = true;
            i += 1;
            continue;
        }
        if flag == "--reuse-decode-prefix" {
            if reuse_decode_prefix.is_some() {
                return Err(CliError::BadValue("--reuse-decode-prefix".to_owned()));
            }
            reuse_decode_prefix = Some(true);
            i += 1;
            continue;
        }
        if flag == "--no-reuse-decode-prefix" || flag == "--strict-prefill-prefix" {
            if reuse_decode_prefix.is_some() {
                return Err(CliError::BadValue(flag.to_owned()));
            }
            reuse_decode_prefix = Some(false);
            i += 1;
            continue;
        }
        if flag == "--disable-vision" {
            if saw_disable_vision {
                return Err(CliError::BadValue("--disable-vision".to_owned()));
            }
            saw_disable_vision = true;
            i += 1;
            continue;
        }
        if flag == "--disable-audio" {
            if saw_disable_audio {
                return Err(CliError::BadValue("--disable-audio".to_owned()));
            }
            saw_disable_audio = true;
            i += 1;
            continue;
        }
        if flag == "--lazy" {
            if lazy {
                return Err(CliError::BadValue("--lazy".to_owned()));
            }
            lazy = true;
            i += 1;
            continue;
        }
        if flag == "--voice-live" {
            if voice_live {
                return Err(CliError::BadValue("--voice-live".to_owned()));
            }
            voice_live = true;
            i += 1;
            continue;
        }
        if flag == "--allow-lossy-ple" {
            if allow_lossy_ple {
                return Err(CliError::BadValue("--allow-lossy-ple".to_owned()));
            }
            allow_lossy_ple = true;
            i += 1;
            continue;
        }
        if flag == "--menubar" {
            if menubar.is_some() {
                return Err(CliError::BadValue("--menubar".to_owned()));
            }
            menubar = Some(true);
            i += 1;
            continue;
        }
        if flag == "--no-menubar" {
            if menubar.is_some() {
                return Err(CliError::BadValue("--no-menubar".to_owned()));
            }
            menubar = Some(false);
            i += 1;
            continue;
        }
        if flag == "--soft-think-landing" {
            if soft_think_landing {
                return Err(CliError::BadValue("--soft-think-landing".to_owned()));
            }
            soft_think_landing = true;
            i += 1;
            continue;
        }
        if flag == "--loop-guard" {
            if loop_guard {
                return Err(CliError::BadValue("--loop-guard".to_owned()));
            }
            loop_guard = true;
            i += 1;
            continue;
        }
        if flag == "--context-compact" {
            if context_compact {
                return Err(CliError::BadValue("--context-compact".to_owned()));
            }
            context_compact = true;
            i += 1;
            continue;
        }
        if flag == "--iq-default" {
            if iq_default {
                return Err(CliError::BadValue("--iq-default".to_owned()));
            }
            iq_default = true;
            i += 1;
            continue;
        }

        // All remaining recognized flags in Pass 2 take one value.
        let val = args
            .get(i + 1)
            .map(AsRef::as_ref)
            .filter(|v| !v.starts_with("--"))
            .ok_or_else(|| CliError::BadValue(flag.to_owned()))?;
        i += 2;

        match flag {
            "--model" => {
                if model.is_some() {
                    return Err(CliError::BadValue("--model".to_owned()));
                }
                let served_id = served_id_from_raw(val)
                    .ok_or_else(|| CliError::BadValue("--model".to_owned()))?;
                model = Some((PathBuf::from(val), served_id));
            }
            "--host" => {
                if host.is_some() {
                    return Err(CliError::BadValue("--host".to_owned()));
                }
                let parsed: IpAddr = val
                    .parse()
                    .map_err(|_| CliError::BadValue("--host".to_owned()))?;
                host = Some(parsed);
            }
            "--port" => {
                if port.is_some() {
                    return Err(CliError::BadValue("--port".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| (1..=u64::from(u16::MAX)).contains(&n))
                    .ok_or_else(|| CliError::BadValue("--port".to_owned()))?;
                port = Some(n as u16);
            }
            "--api-key-env" => {
                if api_key_env.is_some() {
                    return Err(CliError::BadValue("--api-key-env".to_owned()));
                }
                if val.is_empty() || val.contains('=') || val.contains('\0') {
                    return Err(CliError::BadValue("--api-key-env".to_owned()));
                }
                let secret = env_lookup(val)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| CliError::BadValue("--api-key-env".to_owned()))?;
                api_key_env = Some((val.to_owned(), ApiKey::new(secret)));
            }
            "--ctx-size" => {
                if ctx_size.is_some() {
                    return Err(CliError::BadValue("--ctx-size".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| (MIN_CTX_SIZE..=MAX_CTX_SIZE).contains(&n))
                    .ok_or_else(|| CliError::BadValue("--ctx-size".to_owned()))?;
                ctx_size = Some(n);
            }
            "--max-tokens" => {
                if max_tokens.is_some() {
                    return Err(CliError::BadValue("--max-tokens".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| CliError::BadValue("--max-tokens".to_owned()))?;
                max_tokens = Some(n);
            }
            "--max-concurrent" => {
                if max_concurrent.is_some() {
                    return Err(CliError::BadValue("--max-concurrent".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| {
                        (MIN_MAX_CONCURRENT as u64..=MAX_MAX_CONCURRENT as u64).contains(&n)
                    })
                    .ok_or_else(|| CliError::BadValue("--max-concurrent".to_owned()))?;
                max_concurrent = Some(n as usize);
            }
            "--max-resident-mem" => {
                if max_resident_mem_bytes.is_some() {
                    return Err(CliError::BadValue("--max-resident-mem".to_owned()));
                }
                let bytes = parse_gb(val, MIN_MAX_RESIDENT_MEM_GIB..=MAX_MAX_RESIDENT_MEM_GIB)
                    .ok_or_else(|| CliError::BadValue("--max-resident-mem".to_owned()))?;
                max_resident_mem_bytes = Some(bytes);
            }
            "--prefix-cache-disk" => {
                if prefix_cache_disk_bytes.is_some() {
                    return Err(CliError::BadValue("--prefix-cache-disk".to_owned()));
                }
                let bytes = parse_gb(val, MIN_PREFIX_CACHE_DISK_GIB..=MAX_PREFIX_CACHE_DISK_GIB)
                    .ok_or_else(|| CliError::BadValue("--prefix-cache-disk".to_owned()))?;
                prefix_cache_disk_bytes = Some(bytes);
            }
            "--prefix-cache-disk-dir" => {
                if prefix_cache_disk_dir.is_some() || val.is_empty() || val.contains('\0') {
                    return Err(CliError::BadValue("--prefix-cache-disk-dir".to_owned()));
                }
                prefix_cache_disk_dir = Some(PathBuf::from(val));
            }
            "--kv-dtype" => {
                if kv_dtype.is_some() {
                    return Err(CliError::BadValue("--kv-dtype".to_owned()));
                }
                let parsed = KvDtype::from_flag(val)
                    .ok_or_else(|| CliError::BadValue("--kv-dtype".to_owned()))?;
                kv_dtype = Some(parsed);
            }
            "--act-dtype" => {
                if act_dtype.is_some() {
                    return Err(CliError::BadValue("--act-dtype".to_owned()));
                }
                let parsed = ActDtype::from_flag(val)
                    .ok_or_else(|| CliError::BadValue("--act-dtype".to_owned()))?;
                act_dtype = Some(parsed);
            }
            "--drafter-dtype" => {
                if drafter_dtype.is_some() {
                    return Err(CliError::BadValue("--drafter-dtype".to_owned()));
                }
                let parsed = DrafterDtype::from_flag(val)
                    .ok_or_else(|| CliError::BadValue("--drafter-dtype".to_owned()))?;
                drafter_dtype = Some(parsed);
            }
            "--drafter-path" => {
                if drafter_path.is_some() || val.is_empty() || val.contains('\0') {
                    return Err(CliError::BadValue("--drafter-path".to_owned()));
                }
                drafter_path = Some(PathBuf::from(val));
            }
            "--prefill-chunk" => {
                if prefill_chunk.is_some() {
                    return Err(CliError::BadValue("--prefill-chunk".to_owned()));
                }
                let parsed = parse_prefill_chunk(val)
                    .ok_or_else(|| CliError::BadValue("--prefill-chunk".to_owned()))?;
                prefill_chunk = Some(parsed);
            }
            "--max-body-mib" => {
                if max_body_mib.is_some() {
                    return Err(CliError::BadValue("--max-body-mib".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| (MIN_MAX_BODY_MIB as u64..=MAX_MAX_BODY_MIB as u64).contains(&n))
                    .ok_or_else(|| CliError::BadValue("--max-body-mib".to_owned()))?;
                max_body_mib = Some(n as usize);
            }
            "--dimensions" => {
                if dimensions.is_some() {
                    return Err(CliError::BadValue("--dimensions".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| {
                        (MIN_EMBEDDING_DIMENSIONS as u64..=MAX_EMBEDDING_DIMENSIONS as u64)
                            .contains(&n)
                    })
                    .ok_or_else(|| CliError::BadValue("--dimensions".to_owned()))?;
                dimensions = Some(n as usize);
            }
            "--idle-unload-secs" => {
                if idle_unload_secs.is_some() {
                    return Err(CliError::BadValue("--idle-unload-secs".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .ok_or_else(|| CliError::BadValue("--idle-unload-secs".to_owned()))?;
                idle_unload_secs = Some(n);
            }
            "--pipeline-cache" => {
                if pipeline_cache.is_some() {
                    return Err(CliError::BadValue("--pipeline-cache".to_owned()));
                }
                let parsed = PipelineCacheMode::from_flag(val)
                    .ok_or_else(|| CliError::BadValue("--pipeline-cache".to_owned()))?;
                pipeline_cache = Some(parsed);
            }
            "--live-voice" => {
                if live_voice.is_some() || !is_valid_live_voice_flag(val) {
                    return Err(CliError::BadValue("--live-voice".to_owned()));
                }
                live_voice = Some(val.trim().to_owned());
            }
            "--live-speed" => {
                if live_speed.is_some() {
                    return Err(CliError::BadValue("--live-speed".to_owned()));
                }
                let parsed: f32 = val
                    .parse()
                    .ok()
                    .filter(|v: &f32| v.is_finite() && *v > 0.0)
                    .ok_or_else(|| CliError::BadValue("--live-speed".to_owned()))?;
                live_speed = Some(parsed.clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED));
            }
            "--tts-dtype" => {
                if tts_dtype.is_some() {
                    return Err(CliError::BadValue("--tts-dtype".to_owned()));
                }
                let parsed = TtsDtype::from_flag(val)
                    .ok_or_else(|| CliError::BadValue("--tts-dtype".to_owned()))?;
                tts_dtype = Some(parsed);
            }
            "--tts-stream-interval" => {
                if tts_stream_interval.is_some() {
                    return Err(CliError::BadValue("--tts-stream-interval".to_owned()));
                }
                let parsed = parse_tts_stream_interval(val)
                    .ok_or_else(|| CliError::BadValue("--tts-stream-interval".to_owned()))?;
                tts_stream_interval = Some(parsed);
            }
            "--vad" => {
                if vad.is_some() || val.is_empty() || val.contains('\0') {
                    return Err(CliError::BadValue("--vad".to_owned()));
                }
                vad = Some(PathBuf::from(val));
            }
            "--turn" => {
                if turn.is_some() || val.is_empty() || val.contains('\0') {
                    return Err(CliError::BadValue("--turn".to_owned()));
                }
                turn = Some(PathBuf::from(val));
            }
            "--livekit-eot" => {
                if livekit_eot.is_some() || val.is_empty() || val.contains('\0') {
                    return Err(CliError::BadValue("--livekit-eot".to_owned()));
                }
                livekit_eot = Some(PathBuf::from(val));
            }
            "--asr" => {
                if asr.is_some() || val.is_empty() || val.contains('\0') {
                    return Err(CliError::BadValue("--asr".to_owned()));
                }
                asr = Some(PathBuf::from(val));
            }
            "--tts" => {
                if tts.is_some() || val.is_empty() || val.contains('\0') {
                    return Err(CliError::BadValue("--tts".to_owned()));
                }
                tts = Some(PathBuf::from(val));
            }
            "--tts-tier" => {
                if tts_tier.is_some() {
                    return Err(CliError::BadValue("--tts-tier".to_owned()));
                }
                let parsed = TtsTier::from_flag(val)
                    .ok_or_else(|| CliError::BadValue("--tts-tier".to_owned()))?;
                tts_tier = Some(parsed);
            }
            "--ple-mode" => {
                if ple_mode.is_some() {
                    return Err(CliError::BadValue("--ple-mode".to_owned()));
                }
                let parsed = PleMode::from_flag(val)
                    .ok_or_else(|| CliError::BadValue("--ple-mode".to_owned()))?;
                ple_mode = Some(parsed);
            }
            "--ple-path" => {
                if ple_path.is_some() || val.is_empty() || val.contains('\0') {
                    return Err(CliError::BadValue("--ple-path".to_owned()));
                }
                ple_path = Some(PathBuf::from(val));
            }
            "--exl3-unpack-trunk" => {
                if exl3_unpack_trunk.is_some() {
                    return Err(CliError::BadValue("--exl3-unpack-trunk".to_owned()));
                }
                let parsed = Exl3TrunkMode::from_flag(val)
                    .ok_or_else(|| CliError::BadValue("--exl3-unpack-trunk".to_owned()))?;
                exl3_unpack_trunk = Some(parsed);
            }
            "--default-thinking-budget" => {
                if default_thinking_budget.is_some() {
                    return Err(CliError::BadValue("--default-thinking-budget".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| {
                        n <= u64::from(u32::MAX) && (n == 0 || n >= u64::from(MIN_THINKING_BUDGET))
                    })
                    .ok_or_else(|| CliError::BadValue("--default-thinking-budget".to_owned()))?;
                default_thinking_budget = Some(n as u32);
            }
            "--think-warn1-cap" => {
                if think_warn1_cap.is_some() {
                    return Err(CliError::BadValue("--think-warn1-cap".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| {
                        (u64::from(MIN_THINK_WARN1_CAP)..=u64::from(u32::MAX)).contains(&n)
                    })
                    .ok_or_else(|| CliError::BadValue("--think-warn1-cap".to_owned()))?;
                think_warn1_cap = Some(n as u32);
            }
            "--think-reserve-answer" => {
                if think_reserve_answer.is_some() {
                    return Err(CliError::BadValue("--think-reserve-answer".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| {
                        (u64::from(MIN_THINK_RESERVE_ANSWER)..=u64::from(u32::MAX)).contains(&n)
                    })
                    .ok_or_else(|| CliError::BadValue("--think-reserve-answer".to_owned()))?;
                think_reserve_answer = Some(n as u32);
            }
            "--iq-max-lanes" => {
                if iq_max_lanes.is_some() {
                    return Err(CliError::BadValue("--iq-max-lanes".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| (MIN_IQ_MAX_LANES as u64..=MAX_IQ_MAX_LANES as u64).contains(&n))
                    .ok_or_else(|| CliError::BadValue("--iq-max-lanes".to_owned()))?;
                iq_max_lanes = Some(n as usize);
            }
            "--iq-tool-rtok" => {
                if iq_tool_rtok.is_some() {
                    return Err(CliError::BadValue("--iq-tool-rtok".to_owned()));
                }
                let n = parse_strict_u64(val)
                    .filter(|&n| n >= MIN_IQ_TOOL_RTOK)
                    .ok_or_else(|| CliError::BadValue("--iq-tool-rtok".to_owned()))?;
                iq_tool_rtok = Some(n);
            }
            "--iq-conf-mean" => {
                if iq_conf_mean.is_some() {
                    return Err(CliError::BadValue("--iq-conf-mean".to_owned()));
                }
                let parsed: f32 = val
                    .parse()
                    .ok()
                    .filter(|v: &f32| v.is_finite() && *v <= 0.0)
                    .ok_or_else(|| CliError::BadValue("--iq-conf-mean".to_owned()))?;
                iq_conf_mean = Some(parsed);
            }
            "--iq-conf-tail" => {
                if iq_conf_tail.is_some() {
                    return Err(CliError::BadValue("--iq-conf-tail".to_owned()));
                }
                let parsed: f32 = val
                    .parse()
                    .ok()
                    .filter(|v: &f32| v.is_finite() && *v <= 0.0)
                    .ok_or_else(|| CliError::BadValue("--iq-conf-tail".to_owned()))?;
                iq_conf_tail = Some(parsed);
            }
            "--iq-beta" => {
                if iq_beta.is_some() {
                    return Err(CliError::BadValue("--iq-beta".to_owned()));
                }
                let parsed: f32 = val
                    .parse()
                    .ok()
                    .filter(|v: &f32| v.is_finite() && *v > 0.0)
                    .ok_or_else(|| CliError::BadValue("--iq-beta".to_owned()))?;
                iq_beta = Some(parsed);
            }
            _ => unreachable!("Pass 1 already validated all flag names"),
        }
    }

    if !saw_serve {
        return Err(CliError::BadValue("--serve".to_owned()));
    }
    let (model, served_id) = if voice_live {
        if vad.is_none() {
            return Err(CliError::BadValue("--vad".to_owned()));
        }
        if turn.is_none() {
            return Err(CliError::BadValue("--turn".to_owned()));
        }
        if asr.is_none() {
            return Err(CliError::BadValue("--asr".to_owned()));
        }
        if tts.is_none() && tts_tier.is_none() {
            return Err(CliError::BadValue("--tts".to_owned()));
        }
        model.unwrap_or_else(|| (PathBuf::new(), "voice-live".to_owned()))
    } else {
        if vad.is_some() {
            return Err(CliError::BadValue("--vad".to_owned()));
        }
        if turn.is_some() {
            return Err(CliError::BadValue("--turn".to_owned()));
        }
        if livekit_eot.is_some() {
            return Err(CliError::BadValue("--livekit-eot".to_owned()));
        }
        if asr.is_some() {
            return Err(CliError::BadValue("--asr".to_owned()));
        }
        if tts.is_some() {
            return Err(CliError::BadValue("--tts".to_owned()));
        }
        match model {
            Some(m) => m,
            None if tts_tier.is_some() => (
                PathBuf::new(),
                format!("tts-{}", tts_tier.unwrap_or_default().as_str()),
            ),
            None => return Err(CliError::BadValue("--model".to_owned())),
        }
    };
    let port = port.ok_or_else(|| CliError::BadValue("--port".to_owned()))?;
    let host = host.unwrap_or(DEFAULT_HOST);

    if !host.is_loopback() && api_key_env.is_none() {
        return Err(CliError::BadValue("--host".to_owned()));
    }
    if prefix_cache_disk_dir.is_some() && prefix_cache_disk_bytes.is_none() {
        return Err(CliError::BadValue("--prefix-cache-disk-dir".to_owned()));
    }

    let (api_key_env, api_key) = match api_key_env {
        Some((name, key)) => (Some(name), Some(key)),
        None => (None, None),
    };
    let live_voice_explicit = live_voice.is_some();
    let tts_dtype_explicit = tts_dtype.is_some();
    let tts_stream_interval_explicit = tts_stream_interval.is_some();
    let tts_tier_explicit = tts_tier.is_some();

    Ok(ServeArgs {
        model,
        served_id,
        host,
        port,
        api_key_env,
        api_key,
        ctx_size: ctx_size.unwrap_or(DEFAULT_CTX_SIZE),
        max_tokens,
        max_concurrent: max_concurrent.unwrap_or(DEFAULT_MAX_CONCURRENT),
        max_resident_mem_bytes,
        no_drafter,
        reuse_decode_prefix: reuse_decode_prefix.unwrap_or(true),
        prefix_cache_disk_bytes,
        prefix_cache_disk_dir,
        kv_dtype,
        act_dtype,
        drafter_dtype,
        drafter_path,
        prefill_chunk: prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK),
        prefill_chunk_explicit: prefill_chunk.is_some(),
        max_body_mib: max_body_mib.unwrap_or(DEFAULT_MAX_BODY_MIB),
        dimensions: dimensions.unwrap_or(DEFAULT_EMBEDDING_DIMENSIONS),
        disable_vision: true,
        disable_vision_explicit: saw_disable_vision,
        disable_audio: true,
        lazy,
        idle_unload_secs: idle_unload_secs.unwrap_or(DEFAULT_IDLE_UNLOAD_SECS),
        live_voice: live_voice.unwrap_or_else(|| DEFAULT_LIVE_VOICE.to_owned()),
        live_voice_explicit,
        live_speed: live_speed.unwrap_or(DEFAULT_LIVE_SPEED),
        tts_dtype: tts_dtype.unwrap_or_default(),
        tts_dtype_explicit,
        tts_stream_interval: tts_stream_interval.unwrap_or(DEFAULT_TTS_STREAM_INTERVAL_SECS),
        tts_stream_interval_explicit,
        voice_live,
        vad,
        turn,
        livekit_eot,
        asr,
        tts,
        tts_tier: tts_tier.unwrap_or_default(),
        tts_tier_explicit,
        ple_mode: ple_mode.unwrap_or_default(),
        ple_path,
        allow_lossy_ple,
        exl3_unpack_trunk: exl3_unpack_trunk.unwrap_or_default(),
        menubar,
        default_thinking_budget: default_thinking_budget.unwrap_or(DEFAULT_THINKING_BUDGET),
        think_warn1_cap: think_warn1_cap.unwrap_or(DEFAULT_THINK_WARN1_CAP),
        think_reserve_answer: think_reserve_answer.unwrap_or(DEFAULT_THINK_RESERVE_ANSWER),
        soft_think_landing,
        loop_guard,
        context_compact,
        iq_default,
        iq_max_lanes: iq_max_lanes.unwrap_or(DEFAULT_IQ_MAX_LANES),
        iq_tool_rtok: iq_tool_rtok.unwrap_or(DEFAULT_IQ_TOOL_RTOK),
        iq_conf_mean: iq_conf_mean.unwrap_or(DEFAULT_IQ_CONF_MEAN),
        iq_conf_tail: iq_conf_tail.unwrap_or(DEFAULT_IQ_CONF_TAIL),
        iq_beta: iq_beta.unwrap_or(DEFAULT_IQ_BETA),
        pipeline_cache: pipeline_cache.unwrap_or_default(),
    })
}
