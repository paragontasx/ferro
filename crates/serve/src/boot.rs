//! The startup sequence after the listener is bound.
//!
//! | step | what | on failure |
//! |---|---|---|
//! | 2 | the path is a directory, `config.json` is JSON, `model_type` is `inkling2_loop` | 78 |
//! | 4 | tokenizer, stop ids, template and its self-test; the pack admits in full | 78, naming the file or tensor |
//! | 5 | bill: weights + slots × state(ctx) + scratch + safety, against the bound and the machine | 75 |
//! | 6 | streamed load under the device limit, then **every** slot allocated | 78 / 75 / 1 |
//! | 7 | warm-up on slot 0 through the request path, not counted in any metric | 1 |
//! | 8 | ready: `model ready` and one line with the load times and `phys_footprint` | — |
//!
//! Steps 4–7 run on the engine thread (the model is not `Send`) and never block the listener.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gpu_rt::Backend;
use serde_json::Value;

use crate::cli::{GIB, ServeArgs};
use crate::engine_thread::EngineHandle;
use crate::exit::{
    EXIT_ERR, EXIT_NO_FIT, EXIT_PACK_REFUSED, EXIT_USAGE, format_does_not_fit, format_pack_refused,
};
use crate::http::PromptKit;
use crate::inkling_prefix_disk::{
    DiskOpts, InklingDiskTier, InklingFingerprintParts, default_folder, probe_writable,
};
use crate::mem::footprint;
use crate::metrics::Metrics;
use crate::sched::SchedConfig;
use crate::seam::{Argmax, Core, CoreError, Keep, Step, Walk, WalkNext, WalkStep};

/// `model_type` of an Inkling 2 pack.
pub const INKLING2_MODEL_TYPE: &str = "inkling2_loop";

/// `model_type` of an EmbeddingGemma 2 pack.
pub const EMBEDDING_GEMMA2_MODEL_TYPE: &str = "embedding_gemma2";

/// `model_type` of a Qwen3-TTS pack.
pub const QWEN3_TTS_MODEL_TYPE: &str = "qwen3_tts";

/// `model_type` of a Fish Audio Drama 3 pack.
pub const DRAMA3_TTS_MODEL_TYPE: &str = "fish_drama3";

/// `model_type` of a Qwen4 multimodal/text MoE pack.
pub const QWEN4_MODEL_TYPE: &str = "qwen4_moe";

/// `model_type` of a text-only Qwen4 MoE pack.
pub const QWEN4_TEXT_MODEL_TYPE: &str = "qwen4_moe_text";

/// Weights filename of a Kokoro-82M pack.
pub const KOKORO_MODEL_FILENAME: &str = tts_kokoro::admit::MODEL_FILENAME;

/// True when `dir/config.json` declares `"model_type": "embedding_gemma2"`.
pub fn is_embedding_gemma2(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("model_type")?.as_str().map(str::to_owned))
        .is_some_and(|m| m == EMBEDDING_GEMMA2_MODEL_TYPE)
}

/// True when `dir/config.json` declares `"model_type": "qwen3_tts"`.
pub fn is_qwen3_tts_pack(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("model_type")?.as_str().map(str::to_owned))
        .is_some_and(|m| m == QWEN3_TTS_MODEL_TYPE)
}

/// True when `dir/config.json` declares `"model_type": "fish_drama3"`.
pub fn is_drama3_pack(dir: &Path) -> bool {
    tts_drama3::is_drama3_pack(dir)
}

/// Which TTS engine family a `--tts` / standalone TTS pack directory belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TtsKind {
    Drama3,
    Qwen3Tts,
    Kokoro,
}

impl TtsKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Drama3 => "fish_drama3",
            Self::Qwen3Tts => "qwen3_tts",
            Self::Kokoro => "kokoro",
        }
    }
}

/// Auto-detects the TTS engine family for `dir` (`fish_drama3` -> `qwen3_tts` -> `kokoro`).
pub fn detect_tts_kind(dir: &Path) -> TtsKind {
    if is_drama3_pack(dir) {
        TtsKind::Drama3
    } else if is_qwen3_tts_pack(dir) {
        TtsKind::Qwen3Tts
    } else {
        TtsKind::Kokoro
    }
}

/// Returns total physical system RAM in GiB (via `sysconf(_SC_PHYS_PAGES)`), defaulting to 32 GiB.
pub fn system_ram_gib() -> u64 {
    #[cfg(unix)]
    {
        // Prefer `crate::mem::physical_memory_bytes()` if available, or `gpu_rt::metal()` working set.
        if let Ok(b) = gpu_rt::metal() {
            let ws = gpu_rt::Backend::caps(&b).recommended_working_set;
            if ws > 0 {
                // Apple Silicon recommended working set is ~75% of unified memory.
                return ((ws as f64 / 0.75) / (GIB as f64)).round() as u64;
            }
        }
        32
    }
    #[cfg(not(unix))]
    {
        32
    }
}

fn find_hf_snapshot(
    hub_dir: &Path,
    repo_prefix: &str,
    predicate: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let entries = std::fs::read_dir(hub_dir).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                n.to_ascii_lowercase()
                    .contains(&repo_prefix.to_ascii_lowercase())
            })
        })
        .collect();
    dirs.sort();
    for repo in dirs {
        let snaps = repo.join("snapshots");
        if let Ok(sd) = std::fs::read_dir(&snaps) {
            let mut snap_paths: Vec<PathBuf> = sd.flatten().map(|e| e.path()).collect();
            snap_paths.sort();
            for sp in snap_paths.into_iter().rev() {
                if sp.is_dir() && predicate(&sp) {
                    return Some(sp);
                }
            }
        }
    }
    None
}

fn discover_pack_for_tier(
    tier: crate::cli::TtsTier,
    packs_dir: &Path,
    hf_hub_dir: &Path,
) -> Option<PathBuf> {
    use crate::cli::TtsTier;
    match tier {
        TtsTier::Drama3_3Bit => {
            let direct = packs_dir.join("fish-audio-drama-3-3bit");
            if is_drama3_pack(&direct) {
                return Some(direct);
            }
            find_hf_snapshot(hf_hub_dir, "fish-audio-drama-3-3bit", is_drama3_pack)
        }
        TtsTier::Drama3_2Bpw => {
            let preferred = packs_dir.join("drama3-exl3-k192-2.5bpw");
            if is_drama3_pack(&preferred) {
                return Some(preferred);
            }
            if let Ok(rd) = std::fs::read_dir(packs_dir) {
                let mut cands: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                cands.sort();
                for p in cands {
                    if is_drama3_pack(&p)
                        && tts_drama3::admit_drama3_dir(&p).is_ok_and(|a| a.is_compact_tier())
                    {
                        return Some(p);
                    }
                }
            }
            find_hf_snapshot(hf_hub_dir, "drama-3", |p| {
                is_drama3_pack(p)
                    && tts_drama3::admit_drama3_dir(p).is_ok_and(|a| a.is_compact_tier())
            })
        }
        TtsTier::Qwen3_1_7B => {
            let is_1b7 = |p: &Path| {
                is_qwen3_tts_pack(p)
                    && tts_qwen3::Qwen3TtsConfig::from_file(&p.join("config.json"))
                        .is_ok_and(|c| c.is_1b7())
            };
            if let Ok(rd) = std::fs::read_dir(packs_dir) {
                for p in rd.flatten().map(|e| e.path()) {
                    if is_1b7(&p) {
                        return Some(p);
                    }
                }
            }
            find_hf_snapshot(hf_hub_dir, "qwen3-tts-12hz-1.7b", is_1b7)
        }
        TtsTier::Qwen3_0_6B => {
            let is_0b6 = |p: &Path| {
                is_qwen3_tts_pack(p)
                    && tts_qwen3::Qwen3TtsConfig::from_file(&p.join("config.json"))
                        .is_ok_and(|c| c.is_0b6())
            };
            if let Ok(rd) = std::fs::read_dir(packs_dir) {
                for p in rd.flatten().map(|e| e.path()) {
                    if is_0b6(&p) {
                        return Some(p);
                    }
                }
            }
            find_hf_snapshot(hf_hub_dir, "qwen3-tts-12hz-0.6b", is_0b6)
        }
        TtsTier::Kokoro => {
            if let Ok(rd) = std::fs::read_dir(packs_dir) {
                for p in rd.flatten().map(|e| e.path()) {
                    if is_kokoro_pack(&p) {
                        return Some(p);
                    }
                }
            }
            find_hf_snapshot(hf_hub_dir, "kokoro-82m", is_kokoro_pack)
        }
        TtsTier::Auto => None,
    }
}

/// Ordered tier cascade for `--tts-tier auto` given effective unified RAM in GiB.
pub fn auto_tier_order(ram_gib: u64) -> &'static [crate::cli::TtsTier] {
    use crate::cli::TtsTier;
    if ram_gib >= 48 {
        &[
            TtsTier::Drama3_3Bit,
            TtsTier::Drama3_2Bpw,
            TtsTier::Qwen3_1_7B,
            TtsTier::Qwen3_0_6B,
            TtsTier::Kokoro,
        ]
    } else if ram_gib >= 24 {
        &[
            TtsTier::Drama3_2Bpw,
            TtsTier::Qwen3_1_7B,
            TtsTier::Qwen3_0_6B,
            TtsTier::Kokoro,
        ]
    } else if ram_gib >= 16 {
        &[TtsTier::Qwen3_0_6B, TtsTier::Kokoro]
    } else {
        &[TtsTier::Kokoro]
    }
}

/// Resolves the effective TTS pack directory from explicit `--tts <PATH>` and/or `--tts-tier`.
pub fn resolve_tts_tier_path(
    tier: crate::cli::TtsTier,
    explicit_tts: Option<&Path>,
    max_resident_mem_bytes: Option<u64>,
) -> Result<(PathBuf, crate::cli::TtsTier), String> {
    if let Some(p) = explicit_tts {
        return Ok((p.to_path_buf(), tier));
    }
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    let packs_dir = home.join("hive-exl3-data").join("packs");
    let hf_hub_dir = home.join(".cache").join("huggingface").join("hub");
    resolve_tts_tier_in_roots(tier, &packs_dir, &hf_hub_dir, max_resident_mem_bytes)
}

/// Testable tier resolution against explicit `packs_dir` and `hf_hub_dir` roots.
pub fn resolve_tts_tier_in_roots(
    tier: crate::cli::TtsTier,
    packs_dir: &Path,
    hf_hub_dir: &Path,
    max_resident_mem_bytes: Option<u64>,
) -> Result<(PathBuf, crate::cli::TtsTier), String> {
    if tier != crate::cli::TtsTier::Auto {
        return discover_pack_for_tier(tier, packs_dir, hf_hub_dir)
            .map(|p| (p, tier))
            .ok_or_else(|| {
                format!(
                    "no local pack found for --tts-tier {} in {} or {}",
                    tier.as_str(),
                    packs_dir.display(),
                    hf_hub_dir.display()
                )
            });
    }
    let ram_gib = max_resident_mem_bytes
        .map(|b| b / GIB)
        .unwrap_or_else(system_ram_gib);
    for &cand in auto_tier_order(ram_gib) {
        if let Some(p) = discover_pack_for_tier(cand, packs_dir, hf_hub_dir) {
            return Ok((p, cand));
        }
    }
    Err(format!(
        "no local TTS pack found for --tts-tier auto ({ram_gib} GiB) in {} or {}",
        packs_dir.display(),
        hf_hub_dir.display()
    ))
}

/// True when `dir/config.json` declares `"model_type": "qwen4_moe"` or `"qwen4_moe_text"`.
pub fn is_qwen4_pack(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("model_type")?.as_str().map(str::to_owned))
        .is_some_and(|m| m == QWEN4_MODEL_TYPE || m == QWEN4_TEXT_MODEL_TYPE)
}

/// True when `dir` holds `kokoro-v1_0.safetensors` and a `config.json` containing both
/// `"istftnet"` and `"plbert"`.
pub fn is_kokoro_pack(dir: &Path) -> bool {
    if !dir.is_dir() || !dir.join(KOKORO_MODEL_FILENAME).is_file() {
        return false;
    }
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .is_some_and(|v| v.get("istftnet").is_some() && v.get("plbert").is_some())
}

/// Tokens the warm-up decodes.
pub const WARM_UP_TOKENS: usize = 8;

/// Which core a pack selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackKind {
    /// Inkling 2 Mini HR-NAX.
    Inkling2,
    /// EmbeddingGemma 2 bidirectional text encoder.
    EmbeddingGemma2,
    /// Kokoro-82M neural TTS.
    Kokoro,
    /// Qwen3-TTS-12Hz streaming neural TTS.
    Qwen3Tts,
    /// Fish Audio Drama 3 streaming MoE TTS.
    Drama3Tts,
    /// Qwen4 (`Qwen4-35B-A3B`) hybrid GatedDeltaNet + QSA + PLE MoE text engine.
    Qwen4,
    /// The scripted core for integration tests; only in a build with `script-engine`.
    #[cfg(feature = "script-engine")]
    Script,
}

/// A start that cannot succeed: the exit code and the one line printed before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootError {
    pub code: u8,
    pub line: String,
}

impl BootError {
    pub fn pack_refused(reason: impl AsRef<str>) -> Self {
        Self {
            code: EXIT_PACK_REFUSED,
            line: format_pack_refused(reason.as_ref()),
        }
    }

    /// A panic on the boot thread: exit 1 with `hivengine: <reason>`.
    pub fn panicked(reason: &str) -> Self {
        Self::other(reason)
    }

    fn other(reason: impl AsRef<str>) -> Self {
        Self {
            code: EXIT_ERR,
            line: crate::exit::format_line(reason.as_ref()),
        }
    }
}

/// Step 2, in milliseconds: the directory, its `config.json`, the architecture (exit 78 on mismatch).
pub fn check_pack(dir: &Path) -> Result<PackKind, BootError> {
    pack_kind(dir)
}

/// Which family `dir`'s `config.json` `model_type` selects; any other `model_type` is refused (exit 78).
pub fn pack_kind(dir: &Path) -> Result<PackKind, BootError> {
    if !dir.is_dir() {
        return Err(BootError::pack_refused(format!(
            "{} is not a directory",
            dir.display()
        )));
    }
    let text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| BootError::pack_refused(format!("config.json: {e}")))?;
    let cfg: Value = serde_json::from_str(&text)
        .map_err(|e| BootError::pack_refused(format!("config.json is not JSON: {e}")))?;
    match cfg.get("model_type").and_then(Value::as_str) {
        Some(INKLING2_MODEL_TYPE) => Ok(PackKind::Inkling2),
        Some(EMBEDDING_GEMMA2_MODEL_TYPE) => Ok(PackKind::EmbeddingGemma2),
        Some(QWEN3_TTS_MODEL_TYPE) => Ok(PackKind::Qwen3Tts),
        Some(DRAMA3_TTS_MODEL_TYPE) => Ok(PackKind::Drama3Tts),
        Some(QWEN4_MODEL_TYPE | QWEN4_TEXT_MODEL_TYPE) => Ok(PackKind::Qwen4),
        #[cfg(feature = "script-engine")]
        Some(crate::script_core::SCRIPT_MODEL_TYPE) => Ok(PackKind::Script),
        Some("kokoro")
            if cfg.get("istftnet").is_some()
                && cfg.get("plbert").is_some()
                && dir.join(KOKORO_MODEL_FILENAME).is_file() =>
        {
            Ok(PackKind::Kokoro)
        }
        Some(other) => Err(BootError::pack_refused(format!(
            "wrong architecture: model_type {other:?}, this engine serves {INKLING2_MODEL_TYPE:?}, {QWEN4_MODEL_TYPE:?}, {EMBEDDING_GEMMA2_MODEL_TYPE:?}, {QWEN3_TTS_MODEL_TYPE:?}, {DRAMA3_TTS_MODEL_TYPE:?}, or kokoro"
        ))),
        None if cfg.get("istftnet").is_some()
            && cfg.get("plbert").is_some()
            && dir.join(KOKORO_MODEL_FILENAME).is_file() =>
        {
            Ok(PackKind::Kokoro)
        }
        None => Err(BootError::pack_refused(
            "wrong architecture: config.json has no model_type",
        )),
    }
}

fn gib(b: u64) -> f64 {
    b as f64 / GIB as f64
}

/// Step 5: the bill of `slots` slots against the bound and the machine.
pub fn check_bill(required: u64, bound: Option<u64>) -> Result<(), BootError> {
    let (readings, _) = crate::preflight::machine_readings();
    let over_bound = bound.is_some_and(|b| required > b);
    let host_short = readings.host_available.is_some_and(|a| a < required);
    let metal_short = readings.metal_headroom.is_some_and(|h| h < required);
    if !(over_bound || host_short || metal_short) {
        return Ok(());
    }
    let avail = if host_short || metal_short {
        let a = match (readings.host_available, readings.metal_headroom) {
            (Some(a), Some(h)) => a.min(h),
            (Some(a), None) => a,
            (None, Some(h)) => h,
            (None, None) => 0,
        };
        Some(gib(a))
    } else {
        None
    };
    Err(BootError {
        code: EXIT_NO_FIT,
        line: format_does_not_fit(gib(required), bound.map(gib), avail),
    })
}

/// What a finished boot hands the process: the engine, the prompt side, the lines of step 8.
pub struct Ready {
    pub engine: EngineHandle,
    pub kit: PromptKit,
    /// `hivengine: …` lines printed at ready (after `model ready`).
    pub lines: Vec<String>,
    /// Resolved dtypes, drafter and memory bill for `/stats` (`None` for the scripted core).
    pub info: Option<crate::http::stats::BootInfo>,
}

/// What builds the core on the engine thread.
type CoreFactory = Box<dyn FnOnce() -> Result<Box<dyn Core>, CoreError> + Send>;

/// Exact error message when the disk prefix cache directory cannot be created or written (exit 1).
pub const PREFIX_FOLDER_NOT_WRITABLE: &str = "prefix cache folder is not writable";

/// Resolve and validate `--prefix-cache-disk` before the listener binds: returns `Ok(Some((base_dir,
/// budget)))` when enabled for an Inkling 2 or Qwen4 pack, `Ok(None)` when disabled, exit 2 on
/// unsupported packs, or exit 1 if the folder is not writable.
pub fn check_prefix_disk(
    args: &ServeArgs,
    kind: PackKind,
    home: Option<&std::ffi::OsStr>,
) -> Result<Option<(PathBuf, u64)>, BootError> {
    let Some(budget) = args.prefix_cache_disk_bytes else {
        return Ok(None);
    };
    if kind != PackKind::Inkling2 && kind != PackKind::Qwen4 {
        return Err(BootError {
            code: EXIT_USAGE,
            line: crate::exit::format_line(
                "--prefix-cache-disk is only supported for Inkling 2 and Qwen4 packs in this build",
            ),
        });
    }
    let refuse = || BootError::other(PREFIX_FOLDER_NOT_WRITABLE);
    let base_dir = match &args.prefix_cache_disk_dir {
        Some(dir) => dir.clone(),
        None => {
            let home = home
                .filter(|h| !h.is_empty())
                .map(Path::new)
                .ok_or_else(refuse)?;
            if !home.is_absolute() {
                return Err(refuse());
            }
            match kind {
                PackKind::Qwen4 => crate::qwen4_prefix_cache::default_folder(home),
                _ => default_folder(home),
            }
        }
    };
    probe_writable(&base_dir).map_err(|_| refuse())?;
    Ok(Some((base_dir, budget)))
}

/// Times of steps 4–7, filled on the engine thread.
#[derive(Clone, Debug, Default)]
struct Times {
    admit: f64,
    warm: f64,
    upload: f64,
    warm_up: f64,
    precision_log: Option<String>,
    drafter_log: Option<String>,
    mem_breakdown: Option<String>,
    prefix_disk_log: Option<String>,
    boot_info: Option<crate::http::stats::BootInfo>,
}

/// Step 7 on any core: minimal prompt for `Hello`, 8 greedy tokens through the request path
/// (`begin`, chunked `prefill`, `decode` / `decode_walk` when drafting), then `end`. No metric
/// moves: the scheduler is not used.
pub fn warm_up(core: &mut dyn Core, prompt: &[u32]) -> Result<f64, CoreError> {
    struct WarmWalk {
        remaining: u32,
    }
    impl Walk for WarmWalk {
        fn decided(&mut self, _id: u32) -> WalkNext {
            self.remaining = self.remaining.saturating_sub(1);
            if self.remaining == 0 {
                WalkNext::Stop
            } else {
                WalkNext::Free
            }
        }
        fn remaining_budget(&self) -> u32 {
            self.remaining
        }
    }

    let started = Instant::now();
    let chunk = core.info().chunk.max(1) as usize;
    core.begin(0, prompt)?;
    let mut fed = 0;
    while fed < prompt.len() {
        let end = (fed + chunk).min(prompt.len());
        core.prefill(0, &prompt[fed..end], end == prompt.len())?;
        fed = end;
    }
    let mut prior = Vec::new();
    if core.has_drafter() {
        while prior.len() < WARM_UP_TOKENS {
            let mut walk = WarmWalk {
                remaining: (WARM_UP_TOKENS - prior.len()) as u32,
            };
            let out = core.decode_walk(
                0,
                WalkStep {
                    chooser: &Argmax,
                    prior: &prior,
                    pos: prior.len() as u64,
                    draft: true,
                    walk: &mut walk,
                },
            )?;
            if out.run.is_empty() {
                break;
            }
            prior.extend(out.run);
        }
    } else {
        for pos in 0..WARM_UP_TOKENS {
            let run = core.decode(
                0,
                Step::Choose {
                    chooser: &Argmax,
                    prior: &prior,
                    pos: pos as u64,
                },
            )?;
            prior.extend(run);
        }
    }
    if core.has_drafter() {
        core.warm_spec_pipelines()?;
    }
    core.warm_attn_pipelines()?;
    core.end(0, Keep::Nothing)?;
    Ok(started.elapsed().as_secs_f64())
}

/// Steps 4–8 for `args` (blocking; run off the listener's threads).
pub fn load(args: &ServeArgs, kind: PackKind, metrics: Arc<Metrics>) -> Result<Ready, BootError> {
    let dir = args.model.clone();
    let ctx = args.ctx_size;
    let slots = args.max_concurrent;
    let bound = args.max_resident_mem_bytes;
    let no_drafter = args.no_drafter;
    let reuse_decode_prefix = args.reuse_decode_prefix;
    let precision = crate::inkling::PrecisionArgs {
        kv_dtype: args.kv_dtype,
        act_dtype: args.act_dtype,
        drafter_dtype: args.drafter_dtype,
    };
    let prefill_chunk = args.prefill_chunk;
    let max_tokens = args.max_tokens.map(|m| m.min(u64::from(u32::MAX)) as u32);

    // Step 4 (the prompt side): tokenizer, stop ids, template, self-test; the warm-up prompt is
    // the family's minimal prompt for `Hello`.
    let family: &'static dyn chat::family::ChatFamily = match kind {
        PackKind::Qwen4 => &chat::family::Qwen4,
        _ => &chat::family::Inkling2,
    };
    let mut kit = PromptKit::from_pack_dir_for(&dir, ctx, max_tokens, family)
        .map_err(|e| BootError::pack_refused(e.to_string()))?;
    kit.think_landing = crate::http::ThinkLandingConfig {
        default_thinking_budget: args.default_thinking_budget,
        warn1_cap: args.think_warn1_cap,
        reserve_answer: args.think_reserve_answer,
        auto_landing: args.soft_think_landing,
    };
    kit.loop_guard = args.loop_guard;
    kit.context_compact = args.context_compact;
    kit.iq = crate::http::iq::IqConfig {
        default_enabled: args.iq_default,
        max_lanes: args.iq_max_lanes,
        tool_rtok: args.iq_tool_rtok,
        conf_mean: args.iq_conf_mean,
        conf_tail: args.iq_conf_tail,
        beta: args.iq_beta,
    };
    if kind == PackKind::Qwen4 && args.disable_vision_explicit {
        kit.media_spec = crate::media::MediaSpec::Qwen4(None);
    }
    let warm_prompt =
        crate::inkling::minimal_prompt(&kit, "Hello", None).map_err(BootError::other)?;
    let defined_vocab = kit.specials.defined_vocab;
    let stop_ids = kit.specials.eos_ids.clone();

    let disk_cfg = check_prefix_disk(args, kind, std::env::var_os("HOME").as_deref())?;
    let outcome: Arc<Mutex<Result<Times, BootError>>> = Arc::new(Mutex::new(Err(
        BootError::other("the engine thread did not start"),
    )));
    let out = Arc::clone(&outcome);
    let (config, factory): (SchedConfig, CoreFactory) = match kind {
        PackKind::Inkling2 => {
            let dir = dir.clone();
            let metrics_bg = Arc::clone(&metrics);
            let lookup_tok = |text: &str| {
                kit.specials
                    .added_tokens
                    .iter()
                    .find(|(s, _)| s == text)
                    .map(|&(_, id)| id)
            };
            let prefix_opts = crate::inkling::InklingPrefixOpts {
                anchor_token: lookup_tok(chat::family::inkling2::TOK_MESSAGE_USER),
                reuse_decode_prefix,
                thinking_tokens: lookup_tok(chat::family::inkling2::TOK_CONTENT_THINKING)
                    .zip(lookup_tok(chat::family::inkling2::TOK_END_MESSAGE)),
            };
            (
                SchedConfig::default(),
                Box::new(move || {
                    let r = inkling_factory(
                        &dir,
                        ctx,
                        slots,
                        bound,
                        no_drafter,
                        precision,
                        defined_vocab,
                        stop_ids,
                        &warm_prompt,
                        prefix_opts,
                        prefill_chunk,
                        disk_cfg,
                        metrics_bg,
                    );
                    let (res, core) = match r {
                        Ok((t, core)) => (Ok(t), Some(core)),
                        Err(e) => (Err(e), None),
                    };
                    *out.lock().unwrap_or_else(|e| e.into_inner()) = res;
                    core.ok_or_else(|| CoreError::Backend("boot failed".into()))
                }),
            )
        }
        PackKind::Qwen4 => {
            let dir = dir.clone();
            let metrics_bg = Arc::clone(&metrics);
            let kv_dtype_cli = args.kv_dtype;
            let ple_mode = args.ple_mode.to_qwen4();
            let ple_path = args.ple_path.clone();
            let allow_lossy_ple = args.allow_lossy_ple;
            let exl3_trunk_mode = args.exl3_unpack_trunk.to_qwen4();
            let disable_vision = args.disable_vision_explicit;
            let drafter_path = args.drafter_path.clone();
            let drafter_dtype_cli = args.drafter_dtype;
            let prefill_chunk_explicit = args.prefill_chunk_explicit;
            let lookup_tok = |text: &str| {
                kit.specials
                    .added_tokens
                    .iter()
                    .find(|(s, _)| s == text)
                    .map(|&(_, id)| id)
            };
            let im_start = lookup_tok(chat::family::qwen4::TOK_IM_START);
            let im_end = lookup_tok(chat::family::qwen4::TOK_IM_END);
            let mut anchor_user_pattern = Vec::new();
            if let Some(im_s) = im_start
                && let Ok(user_ids) = kit.encoder.encode_text_no_added("user\n")
                && !user_ids.is_empty()
            {
                anchor_user_pattern.push(im_s);
                anchor_user_pattern.extend_from_slice(&user_ids);
            }
            let prefix_policy = crate::qwen4_prefix_cache::Qwen4PrefixPolicy {
                reuse_decode_prefix,
                // When `--prefix-cache-disk` is enabled, keep prefix checkpoints on disk rather
                // than reserving a 2 GiB host-RAM LRU pool (`0 B` persistent RAM pool).
                ram_budget_bytes: if disk_cfg.is_some() {
                    0
                } else {
                    crate::qwen4_prefix_cache::DEFAULT_RAM_BUDGET_BYTES
                },
                anchor_user_pattern,
                im_end_token: im_end,
                thinking_tokens: lookup_tok(chat::family::qwen4::TOK_THINK_OPEN)
                    .zip(lookup_tok(chat::family::qwen4::TOK_THINK_CLOSE)),
                ..crate::qwen4_prefix_cache::Qwen4PrefixPolicy::default()
            };
            (
                SchedConfig::default(),
                Box::new(move || {
                    let r = qwen4_factory(
                        &dir,
                        ctx,
                        slots,
                        bound,
                        kv_dtype_cli,
                        ple_mode,
                        ple_path,
                        allow_lossy_ple,
                        exl3_trunk_mode,
                        disable_vision,
                        no_drafter,
                        drafter_path,
                        drafter_dtype_cli,
                        defined_vocab,
                        stop_ids,
                        &warm_prompt,
                        prefix_policy,
                        prefill_chunk,
                        prefill_chunk_explicit,
                        disk_cfg,
                        metrics_bg,
                    );
                    let (res, core) = match r {
                        Ok((t, core)) => (Ok(t), Some(core)),
                        Err(e) => (Err(e), None),
                    };
                    *out.lock().unwrap_or_else(|e| e.into_inner()) = res;
                    core.ok_or_else(|| CoreError::Backend("boot failed".into()))
                }),
            )
        }
        PackKind::EmbeddingGemma2 => {
            return Err(BootError::other(
                "embedding_gemma2 packs run via embed_core rather than Core::load",
            ));
        }
        PackKind::Kokoro => {
            return Err(BootError::other(
                "kokoro packs run via tts_core rather than Core::load",
            ));
        }
        PackKind::Qwen3Tts => {
            return Err(BootError::other(
                "qwen3_tts packs run via tts_core rather than Core::load",
            ));
        }
        PackKind::Drama3Tts => {
            return Err(BootError::other(
                "fish_drama3 packs run via tts_core rather than Core::load",
            ));
        }
        #[cfg(feature = "script-engine")]
        PackKind::Script => {
            let core = crate::script_core::ScriptCore::from_pack_dir(&dir, ctx, slots)
                .map_err(|e| BootError::pack_refused(e.to_string()))?;
            let planned = core.spec().planned_bytes;
            if let Some(b) = bound
                && planned > b
            {
                return Err(BootError {
                    code: EXIT_NO_FIT,
                    line: format_does_not_fit(gib(planned), Some(gib(b)), None),
                });
            }
            let config = core.sched_config();
            let warm = warm_prompt.clone();
            (
                config,
                Box::new(move || {
                    let mut core: Box<dyn Core> = Box::new(core);
                    let res = warm_up(core.as_mut(), &warm)
                        .map(|w| Times {
                            warm_up: w,
                            ..Times::default()
                        })
                        .map_err(|e| BootError::other(format!("warm-up failed: {e}")));
                    let ok = res.is_ok();
                    *out.lock().unwrap_or_else(|e| e.into_inner()) = res;
                    if ok {
                        Ok(core)
                    } else {
                        Err(CoreError::Backend("boot failed".into()))
                    }
                }),
            )
        }
    };

    let spawned = EngineHandle::spawn(factory, config, metrics);
    let times = std::mem::replace(
        &mut *outcome.lock().unwrap_or_else(|e| e.into_inner()),
        Err(BootError::other("taken")),
    );
    let engine = match (spawned, times) {
        (Ok(engine), Ok(t)) => {
            let mut lines = Vec::new();
            if let Some(pl) = t.precision_log {
                lines.push(crate::exit::format_line(&pl));
            }
            if let Some(dl) = t.drafter_log {
                lines.push(dl);
            }
            lines.push(crate::exit::format_line(&format!(
                "warm-up {:.2} s",
                t.warm_up
            )));
            lines.push(crate::exit::format_line(&format!(
                "load: admit {:.1} s, warm {:.1} s, upload {:.1} s, warm-up {:.2} s; phys_footprint {}",
                t.admit,
                t.warm,
                t.upload,
                t.warm_up,
                footprint().map_or("unread".to_owned(), |b| format!("{:.2} GiB", gib(b))),
            )));
            if let Some(mb) = t.mem_breakdown {
                lines.push(crate::exit::format_line(&mb));
            }
            if let Some(pd) = t.prefix_disk_log {
                lines.push(crate::exit::format_line(&pd));
            }
            if kind == PackKind::Inkling2 || kind == PackKind::Qwen4 {
                lines.push(crate::exit::format_line(if reuse_decode_prefix {
                    "prefix: reuse-decode-prefix on (default; --no-reuse-decode-prefix for strict 0-ULP X1)"
                } else {
                    "prefix: reuse-decode-prefix off (strict 0-ULP X1)"
                }));
            }
            let ready = Ready {
                engine,
                kit,
                lines,
                info: t.boot_info,
            };
            return Ok(ready);
        }
        (_, Err(e)) => e,
        (Err(e), Ok(_)) => BootError::other(e.to_string()),
    };
    Err(engine)
}

/// Steps 4–7 for an Inkling 2 HR-NAX pack, on the engine thread:
/// admission in full (plus `<pack>/dflash2/` when present and not disabled by `--no-drafter`), the
/// family's bill of every slot (`model_inkling2::bill`) against the bound and the machine, the
/// streamed load under the device limit, the core (`inkling::inkling_core_for_with_opts`), the
/// warm-up (unseen by the disk cache), then optional disk tier attachment.
#[allow(clippy::too_many_arguments)]
fn inkling_factory(
    dir: &Path,
    ctx: u64,
    slots: usize,
    bound: Option<u64>,
    no_drafter: bool,
    precision: crate::inkling::PrecisionArgs,
    defined_vocab: u32,
    stop_ids: Vec<u32>,
    warm_prompt: &[u32],
    prefix_opts: crate::inkling::InklingPrefixOpts,
    prefill_chunk: u32,
    disk_cfg: Option<(PathBuf, u64)>,
    metrics: Arc<Metrics>,
) -> Result<(Times, Box<dyn Core>), BootError> {
    let loaded = crate::inkling::load_model_with_precision_and_chunk(
        dir,
        ctx,
        slots as u64,
        bound.unwrap_or(u64::MAX),
        no_drafter,
        precision,
        prefill_chunk,
    )
    .map_err(|e| match e {
        crate::inkling::InkLoadError::Open(m) => BootError::pack_refused(m),
        crate::inkling::InkLoadError::Refused(line) => BootError {
            code: EXIT_NO_FIT,
            line: crate::exit::format_line(&format!("does not fit: {line}")),
        },
        crate::inkling::InkLoadError::Model(m) => BootError::other(m),
    })?;
    let bk = Arc::clone(loaded.model.cx.backend());
    let bill_total = loaded.bill.total();
    let bill_perm =
        bill_total.saturating_sub(loaded.bill.sum_of("scratch.") + loaded.bill.sum_of("safety"));
    let m_load = bk.memory();
    let fp_load = footprint();
    let drafter_id = loaded.drafter_id.clone();
    let resolved_opts = loaded.model.opts;
    let mut times = Times {
        admit: loaded.report.seconds_admit,
        warm: 0.0,
        upload: loaded.report.seconds_upload,
        warm_up: 0.0,
        precision_log: Some(format!(
            "precision: kv={} act={}",
            crate::inkling::kv_name_of(resolved_opts.kv),
            crate::inkling::act_name_of(resolved_opts.act),
        )),
        drafter_log: Some(loaded.drafter_log),
        mem_breakdown: None,
        prefix_disk_log: None,
        boot_info: Some(crate::http::stats::BootInfo {
            kv_dtype: Some(crate::inkling::kv_name_of(resolved_opts.kv)),
            act_dtype: Some(crate::inkling::act_name_of(resolved_opts.act)),
            drafter_dtype: loaded
                .drafter
                .is_some()
                .then(|| precision.drafter_dtype.unwrap_or_default().as_str()),
            drafter: loaded.drafter.is_some(),
            bill: Some(crate::http::stats::MemBill::from_terms(
                loaded.bill.terms.iter().map(|t| (t.name, t.bytes)),
            )),
        }),
    };
    let mut core = crate::inkling::inkling_core_for_with_opts(
        loaded.model,
        loaded.vision,
        ctx,
        slots,
        defined_vocab,
        stop_ids,
        loaded.drafter,
        prefix_opts,
    )
    .map_err(BootError::other)?
    .with_prefill_chunk(prefill_chunk);
    let m_slots = bk.memory();
    let fp_slots = footprint();
    times.warm_up = warm_up(&mut core, warm_prompt)
        .map_err(|e| BootError::other(format!("warm-up failed: {e}")))?;
    if let Some((base_dir, budget)) = disk_cfg {
        let kv_bits = crate::inkling::kv_bits_of(core.model().opts.kv);
        let kv_dtype = crate::inkling::kv_name_of(core.model().opts.kv);
        let act_dtype = crate::inkling::act_name_of(core.model().opts.act);
        let parts =
            InklingFingerprintParts::new(dir, kv_bits, kv_dtype, act_dtype, drafter_id.as_deref())
                .map_err(|e| BootError::pack_refused(e.to_string()))?;
        let tier = InklingDiskTier::open(&base_dir, budget, parts, DiskOpts::default())
            .map_err(|_| BootError::other(PREFIX_FOLDER_NOT_WRITABLE))?;
        let entries = tier.entries().len();
        let used_mib = tier.total_bytes() as f64 / (1u64 << 20) as f64;
        times.prefix_disk_log = Some(format!(
            "prefix disk: {} (budget {:.1} GiB, {entries} entries, {used_mib:.1} MiB)",
            tier.root().display(),
            gib(budget),
        ));
        metrics.attach_prefix_disk(tier.stats_reader());
        core.set_disk_tier(tier);
    }
    let m_ready = bk.memory();
    let fp_ready = footprint();
    let fp_peak = crate::mem::peak_footprint();
    let fmt_fp = |v: Option<u64>| v.map_or("unread".to_owned(), |b| format!("{:.2}", gib(b)));
    times.mem_breakdown = Some(format!(
        "memory: bill {:.2} GiB (perm {:.2}) | load dev {:.2} fp {} | slots dev {:.2} (scratch {:.2}) fp {} | ready dev {:.2} (scratch {:.2}) fp {} peak {}",
        gib(bill_total),
        gib(bill_perm),
        gib(m_load.device_allocated),
        fmt_fp(fp_load),
        gib(m_slots.device_allocated),
        gib(m_slots.scratch_bytes),
        fmt_fp(fp_slots),
        gib(m_ready.device_allocated),
        gib(m_ready.scratch_bytes),
        fmt_fp(fp_ready),
        fmt_fp(fp_peak),
    ));
    Ok((times, Box::new(core)))
}

/// Steps 4–7 for a Qwen4 pack on the engine thread: strict admission (lossless PLE guard +
/// optional `--ple-path` + optional DFlash2 drafter), exact `Qwen4Bill` check against
/// `--max-resident-mem` and machine RAM, streamed Metal load under the device limit, full slot
/// allocation, and warm-up on slot 0.
#[allow(clippy::too_many_arguments)]
fn qwen4_factory(
    dir: &Path,
    ctx: u64,
    slots: usize,
    bound: Option<u64>,
    kv_dtype_cli: Option<crate::cli::KvDtype>,
    ple_mode: model_qwen4::PleMode,
    ple_path: Option<PathBuf>,
    allow_lossy_ple: bool,
    exl3_trunk_mode: model_qwen4::Exl3TrunkMode,
    disable_vision: bool,
    no_drafter: bool,
    drafter_path: Option<PathBuf>,
    drafter_dtype_cli: Option<crate::cli::DrafterDtype>,
    defined_vocab: u32,
    stop_ids: Vec<u32>,
    warm_prompt: &[u32],
    prefix_policy: crate::qwen4_prefix_cache::Qwen4PrefixPolicy,
    prefill_chunk: u32,
    prefill_chunk_explicit: bool,
    disk_cfg: Option<(PathBuf, u64)>,
    metrics: Arc<Metrics>,
) -> Result<(Times, Box<dyn Core>), BootError> {
    let t_admit = Instant::now();
    let kv_dtype = crate::qwen4::resolve_kv_dtype(kv_dtype_cli).map_err(|msg| BootError {
        code: EXIT_USAGE,
        line: crate::exit::format_line(&msg),
    })?;
    let admit_opts = model_qwen4::AdmitOpts {
        ple_path: ple_path.clone(),
        allow_lossy_ple,
        disable_vision,
        disable_mtp: true,
    };
    let report = model_qwen4::admit_dir(dir, &admit_opts).map_err(|e| match e {
        model_qwen4::Qwen4Error::Admit(_)
        | model_qwen4::Qwen4Error::Config(_)
        | model_qwen4::Qwen4Error::LossyPleRefused { .. } => BootError::pack_refused(e.to_string()),
        other => BootError::pack_refused(other.to_string()),
    })?;

    // Discover & admit DFlash2 drafter (`--drafter-path` or `<pack>/dflash2/`) before memory bill
    // so any corrupt drafter exits 78 by name.
    let df_dtype_cli = drafter_dtype_cli.unwrap_or_default();
    let df_dtype = df_dtype_cli.to_dflash();
    let slots_u32 = u32::try_from(slots).unwrap_or(u32::MAX).max(1);
    let (loaded_df, drafter_log, drafter_bill_bytes) = crate::qwen4::discover_and_admit_drafter(
        dir,
        &report.config,
        no_drafter,
        drafter_path.as_deref(),
        df_dtype,
        slots_u32,
    )
    .map_err(BootError::pack_refused)?;
    let has_drafter = loaded_df.is_some();
    let drafter_id = loaded_df.as_ref().map(|ld| ld.id.clone());
    let admit_secs = t_admit.elapsed().as_secs_f64();

    let max_ctx = u32::try_from(ctx).unwrap_or(u32::MAX).max(1);
    let total_ram = crate::mem::host_total().unwrap_or(0);
    let eff_chunk = crate::qwen4::resolve_qwen4_prefill_chunk(
        prefill_chunk,
        prefill_chunk_explicit,
        bound,
        total_ram,
        max_ctx,
    );
    let mut bill_params = crate::qwen4::bill_params_for_with_options(
        &report,
        slots_u32,
        max_ctx,
        kv_dtype,
        ple_mode,
        eff_chunk,
        report.has_vision,
        has_drafter,
    );
    bill_params.exl3_trunk_mode = exl3_trunk_mode;
    let bill = model_qwen4::bill_from_report(&report, drafter_bill_bytes, bill_params);
    check_bill(bill.total_wired_bytes(), bound)?;

    let bk = Arc::new(gpu_rt::metal().map_err(|e| BootError::other(e.to_string()))?);
    if let Some(b) = bound {
        bk.set_limit(Some(b));
    }

    let load_opts = model_qwen4::Qwen4LoadOpts {
        ple_mode,
        ple_path: ple_path.clone(),
        allow_lossy_ple,
        kv_dtype,
        max_ctx,
        max_chunk: eff_chunk,
        exl3_trunk_mode,
    };
    let t_upload = Instant::now();
    let model = model_qwen4::Qwen4Model::load_arc_with_vision(
        Arc::clone(&bk),
        dir,
        &load_opts,
        disable_vision,
    )
    .map_err(|e| BootError::other(e.to_string()))?;
    let gpu_drafter = match loaded_df {
        Some(loaded) => {
            let dw = dflash::DeviceWeights::from_loaded_with_dtype(bk.as_ref(), &loaded, df_dtype)
                .map_err(|e| BootError::other(format!("dflash2 upload: {e}")))?;
            let (df_cfg, hot_vocab) = loaded.into_parts_releasing_pages();
            let kit = dflash::Kit::new(Arc::clone(model.ops()));
            let mut gd = dflash::GpuDrafter::new(kit, df_cfg, dw);
            if let Some(hv) = hot_vocab {
                let hh = model_qwen4::Qwen4HotDraftHead::build(&model, hv.ids())
                    .map_err(|e| BootError::other(format!("dflash2 hot head: {e}")))?;
                gd = gd.with_hot_head(Arc::new(hh));
            }
            Some(Arc::new(gd))
        }
        None => None,
    };
    let upload_secs = t_upload.elapsed().as_secs_f64();

    let m_load = bk.memory();
    let fp_load = footprint();

    let mut core = match gpu_drafter {
        Some(drafter) => crate::qwen4::Qwen4Core::with_gpu_drafter(
            model,
            ctx,
            slots,
            defined_vocab,
            stop_ids,
            drafter,
        )
        .map_err(|e| BootError::other(e.to_string()))?,
        None => crate::qwen4::Qwen4Core::new(model, ctx, slots, defined_vocab, stop_ids)
            .map_err(|e| BootError::other(e.to_string()))?,
    }
    .with_prefix_policy(prefix_policy)
    .with_prefill_chunk(eff_chunk);
    let m_slots = bk.memory();
    let fp_slots = footprint();

    let warm_up_secs = warm_up(&mut core, warm_prompt)
        .map_err(|e| BootError::other(format!("warm-up failed: {e}")))?;
    core.clear_prefix_cache();

    let act_dtype_str = match core.model().act_dtype() {
        gpu_rt::Elem::F32 => "f32",
        gpu_rt::Elem::F16 => "f16",
        _ => "bf16",
    };

    let mut prefix_disk_log = None;
    if let Some((base_dir, budget)) = disk_cfg {
        let parts = crate::qwen4_prefix_cache::Qwen4FingerprintParts::new(
            dir,
            ple_path.as_deref(),
            crate::qwen4::kv_dtype_name(kv_dtype),
            act_dtype_str,
            drafter_id.as_deref(),
        )
        .map_err(|e| BootError::pack_refused(e.to_string()))?;
        let tier = crate::qwen4_prefix_cache::Qwen4DiskTier::open(
            &base_dir,
            budget,
            parts,
            crate::qwen4_prefix_cache::Qwen4DiskOpts::default(),
        )
        .map_err(|_| BootError::other(PREFIX_FOLDER_NOT_WRITABLE))?;
        let entries = tier.entries().len();
        let used_mib = tier.total_bytes() as f64 / (1u64 << 20) as f64;
        prefix_disk_log = Some(format!(
            "prefix disk: {} (budget {:.1} GiB, ram pool 0 B, {entries} entries, {used_mib:.1} MiB)",
            tier.root().display(),
            gib(budget),
        ));
        metrics.attach_prefix_disk(tier.stats_reader());
        core.set_disk_tier(tier);
    }

    let m_ready = bk.memory();
    let fp_ready = footprint();
    let fp_peak = crate::mem::peak_footprint();
    let fmt_fp = |v: Option<u64>| v.map_or("unread".to_owned(), |b| format!("{:.2}", gib(b)));

    let bill_total = bill.total_wired_bytes();
    let bill_perm = bill_total.saturating_sub(bill.scratch_and_safety_bytes);
    let times = Times {
        admit: admit_secs,
        warm: 0.0,
        upload: upload_secs,
        warm_up: warm_up_secs,
        precision_log: Some(format!(
            "precision: kv={} ple={}",
            crate::qwen4::kv_dtype_name(kv_dtype),
            crate::qwen4::ple_mode_name(ple_mode),
        )),
        drafter_log: Some(drafter_log),
        mem_breakdown: Some(format!(
            "memory: bill {:.2} GiB (perm {:.2}, ple_disk {:.2}) | load dev {:.2} fp {} | slots dev {:.2} (scratch {:.2}) fp {} | ready dev {:.2} (scratch {:.2}) fp {} peak {}",
            gib(bill_total),
            gib(bill_perm),
            gib(bill.ple_disk_bytes),
            gib(m_load.device_allocated),
            fmt_fp(fp_load),
            gib(m_slots.device_allocated),
            gib(m_slots.scratch_bytes),
            fmt_fp(fp_slots),
            gib(m_ready.device_allocated),
            gib(m_ready.scratch_bytes),
            fmt_fp(fp_ready),
            fmt_fp(fp_peak),
        )),
        prefix_disk_log,
        boot_info: Some(crate::http::stats::BootInfo {
            kv_dtype: Some(crate::qwen4::kv_dtype_name(kv_dtype)),
            act_dtype: Some(act_dtype_str),
            drafter_dtype: has_drafter.then(|| df_dtype_cli.as_str()),
            drafter: has_drafter,
            bill: Some(crate::qwen4::as_stats_bill(&bill)),
        }),
    };
    Ok((times, Box::new(core)))
}
