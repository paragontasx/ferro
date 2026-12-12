//! Qwen4 (`Qwen4-35B-A3B`) serving core, DFlash2 speculative decoding (`Pin::QWEN4_35B_A3B`),
//! preflight memory bill, and CLI `preflight`/`load` entry points over
//! `model_qwen4::Qwen4Model<gpu_rt::MetalBackend>`.

#![forbid(unsafe_code)]

use std::cell::{Cell, OnceCell};
use std::io::Write as _;
use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use chat::sampler::BlockVerifyResult;
use dflash::{
    AcceptanceModel, ChainSource, CostModel, DeviceWeights, Discovery, DraftBufs,
    DrafterWeightDtype, GpuDrafter, GpuRing, Kit as DFlashKit, Loaded as LoadedDrafter,
    PairDraftIn, Pin, TargetFacts, build_tree, ring_bytes_per_token,
};
use gpu_rt::{Backend, Elem, MetalBackend, metal};
use hrnax_eval::capture::{
    Capture, CaptureWriter, Geometry, Manifest, PackInfo, Producer, PromptRecord, SCHEMA, Settings,
};
use hrnax_eval::metrics::{Aggregator, compare_row};
use model_qwen4::{
    AdmissionReport, AdmitOpts, EncodedImage, Exl3TrunkMode as Qwen4Exl3TrunkMode, GIB,
    KvDtype as Qwen4KvDtype, MAX_VERIFY_CHAIN_ROWS, MAX_VERIFY_TREE_ROWS, MIB,
    PleMode as Qwen4PleMode, Qwen4BatchCommitIn, Qwen4BatchDecodeIn, Qwen4BatchVerifyIn, Qwen4Bill,
    Qwen4BillParams, Qwen4Config, Qwen4DraftTarget, Qwen4Error, Qwen4LoadOpts, Qwen4Model,
    Qwen4ReadoutMode, Qwen4RecurrentSnapshot, Qwen4State, Qwen4TapBufs, Qwen4TapMode,
    Qwen4TreeSpec, Qwen4VerifyStep, Qwen4VocabTailStats, RgbImage, TextConfig, VisionConfig,
    WeightFormat, admit_dir, bill_from_report, compute_3d_position_ids, merged_image_tokens,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::cli::{ActDtype, KvDtype};
use crate::draft_round::{WalkSamplingMode, build_tree_sampling};
use crate::evalcmd::{AgreeArgs, Qwen4CaptureArgs};
use crate::exit::{EXIT_ERR, EXIT_NO_FIT, EXIT_PACK_REFUSED, EXIT_USAGE};
use crate::inkling_core::{SlotClock, slot_eviction_score};
use crate::load::LoadArgs;
use crate::mem::Bill;
use crate::preflight::{self, PreflightArgs};
use crate::qwen4_prefix_cache::{
    FileKind, KvSegEntry, KvSegKey, NewRamCheckpoint, Qwen4DiskTier, Qwen4ImageSpan,
    Qwen4PrefixPolicy, Qwen4RamPool, Qwen4RestorePart, Qwen4Restored, common_prefix_with_spans,
    decode_qwen4_ckpt_file, encode_qwen4_ckpt_file, pos_splits_span, prefix_digest, spans_upto,
};
use crate::seam::{
    Chooser, Core, CoreError, CoreInfo, IdleWork, Keep, MediaItem, Row, Run, SpecStep, Step,
    WalkNext, WalkOutcome, WalkStep,
};

/// Default DeltaNet / QSA internal chunk size for [`Qwen4Model`] prefill (matches
/// [`QWEN4_CORE_CHUNK`] so 2048-token scheduler ticks run in one NAX + bucketed-MoE batch
/// with bounded `LayerArena` + BF16 activations + per-2L scratch flushes).
pub const QWEN4_MODEL_CHUNK: u32 = 2048;

/// Maximum prompt rows handed to `Qwen4Core::prefill` per scheduler tick.
pub const QWEN4_CORE_CHUNK: u32 = 2048;

/// Maximum draft tokens verified per DFlash2 chain round (`1` root + up to `7` drafts = `8` rows).
pub const QWEN4_MAX_CHAIN_DRAFTS: usize = MAX_VERIFY_CHAIN_ROWS - 1;

/// Fixed DFlash2 pin for compact synthetic toy Qwen4 packs used in tests (`num_hidden_layers < 20`
/// and `hidden_size < 1024`). Real `Qwen4-35B-A3B` packs ALWAYS enforce [`Pin::QWEN4_35B_A3B`].
pub const QWEN4_TOY_PIN: Pin = Pin {
    name: "toy-qwen4-dflash2",
    num_layers: 2,
    heads: 4,
    kv_heads: 2,
    head_dim: 16,
    intermediate: 96,
    sliding_window: 64,
    rope_theta: 10_000.0,
    rms_eps: 1e-6,
    block_size: 8,
    conv_group: 16,
    selector_rank: 8,
    selector_top_k: 4,
};

/// Resolve `--kv-dtype` for Qwen4 (`q8` default, `f16`/`fp16` supported; `bf16`/`f32` refused).
pub fn resolve_kv_dtype(cli: Option<KvDtype>) -> Result<Qwen4KvDtype, String> {
    match cli {
        None | Some(KvDtype::Q8) => Ok(Qwen4KvDtype::Q8),
        Some(KvDtype::F16) => Ok(Qwen4KvDtype::Fp16),
        Some(other) => Err(format!(
            "Qwen4 supports --kv-dtype q8 or f16/fp16, got {}",
            other.as_str()
        )),
    }
}

/// Human-readable label for [`Qwen4KvDtype`].
pub fn kv_dtype_name(kv: Qwen4KvDtype) -> &'static str {
    match kv {
        Qwen4KvDtype::Q8 => "q8",
        Qwen4KvDtype::Fp16 => "f16",
    }
}

/// Human-readable label for [`Qwen4PleMode`].
pub fn ple_mode_name(mode: Qwen4PleMode) -> &'static str {
    match mode {
        Qwen4PleMode::Mmap => "mmap",
        Qwen4PleMode::Resident => "resident",
    }
}

/// Returns `(Pin, TargetFacts)` for admitting a Qwen4 DFlash2 drafter.
///
/// Full-scale `Qwen4-35B-A3B` packs strictly enforce [`Pin::QWEN4_35B_A3B`] and
/// [`Qwen4Config::dflash_target_facts`] (`tap_ids = [19, 23, 27, 31, 35]`, `mask_id = 248_077`,
/// `softcap = None`, `Embedding::Raw`). Compact synthetic toy configs use [`QWEN4_TOY_PIN`] with
/// `tap_ids = 0..num_hidden_layers` and `mask_id = vocab_size - 1`.
pub fn qwen4_drafter_pin_and_facts(cfg: &Qwen4Config) -> (Pin, TargetFacts) {
    let tc = &cfg.text_config;
    if tc.num_hidden_layers >= 20 && tc.hidden_size >= 1024 {
        (Pin::QWEN4_35B_A3B, cfg.dflash_target_facts())
    } else {
        let tap_ids: Vec<u32> = (0..tc.num_hidden_layers).collect();
        let mask_id = tc.vocab_size.saturating_sub(1);
        (
            QWEN4_TOY_PIN,
            cfg.dflash_target_facts_with(tap_ids, mask_id),
        )
    }
}

/// Resolve the DFlash2 drafter folder for a Qwen4 pack:
/// - `--no-drafter` => [`Discovery::Off`]
/// - `--drafter-path <PATH>` => [`Discovery::Present(PATH)`]
/// - otherwise => [`dflash::discover(model_dir, false)`] (auto-discovers `<pack>/dflash2/`).
pub fn discover_drafter(
    model_dir: &Path,
    no_drafter: bool,
    drafter_path: Option<&Path>,
) -> Discovery {
    if no_drafter {
        return Discovery::Off;
    }
    if let Some(p) = drafter_path {
        return Discovery::Present(p.to_path_buf());
    }
    dflash::discover(model_dir, false)
}

/// Exact device bytes billed for an admitted DFlash2 drafter: device weights (BF16 or INT8),
/// optional mid-riser Q4 hot-vocab draft head (`w + s + ids`), and per-slot sliding-window K/V
/// ring buffers across `slots` slots.
pub fn drafter_bill_bytes(loaded: &LoadedDrafter, dtype: DrafterWeightDtype, slots: u32) -> u64 {
    let weight_bytes = loaded.device_weight_bytes(dtype);
    let hot_head_bytes = loaded.hot_vocab.as_ref().map_or(0, |hv| {
        model_qwen4::Qwen4HotDraftHead::<MetalBackend>::device_bytes(
            hv.len(),
            loaded.config.hidden as u32,
        )
    });
    let ring_per_slot =
        (loaded.config.ring_rows() as u64) * (ring_bytes_per_token(&loaded.config) as u64);
    weight_bytes
        .saturating_add(hot_head_bytes)
        .saturating_add(u64::from(slots.max(1)).saturating_mul(ring_per_slot))
}

/// Discover and strictly admit a Qwen4 DFlash2 drafter (if enabled and present), returning
/// `(Option<Loaded>, log_line, drafter_bill_bytes)`.
pub fn discover_and_admit_drafter(
    model_dir: &Path,
    cfg: &Qwen4Config,
    no_drafter: bool,
    drafter_path: Option<&Path>,
    dtype: DrafterWeightDtype,
    slots: u32,
) -> Result<(Option<LoadedDrafter>, String, u64), String> {
    match discover_drafter(model_dir, no_drafter, drafter_path) {
        Discovery::Off => Ok((
            None,
            Discovery::Off.log_line().expect("Off log line").to_owned(),
            0,
        )),
        Discovery::Absent => Ok((
            None,
            Discovery::Absent
                .log_line()
                .expect("Absent log line")
                .to_owned(),
            0,
        )),
        Discovery::Present(ddir) => {
            let (pin, facts) = qwen4_drafter_pin_and_facts(cfg);
            let loaded = dflash::load(&ddir, &pin, &facts).map_err(|e| e.to_string())?;
            let line = loaded.log_line_with(dtype);
            let bytes = drafter_bill_bytes(&loaded, dtype, slots);
            Ok((Some(loaded), line, bytes))
        }
    }
}

/// Resolve the effective Qwen4 prefill chunk size (`2048`, `4096`, or `8192`):
/// - When `--prefill-chunk` was passed explicitly, honors `cli_chunk` (clamped to `1..=max_ctx`).
/// - When omitted, auto-sizes to `4096` on hosts with `>= 64 GiB` effective memory budget (e.g.
///   64/128 GiB Macs where compact `LayerArena` + `F16 mid_pre/dn_sorted` fits with wide margin),
///   and stays at `2048` (`QWEN4_MODEL_CHUNK`) on 32 GiB hosts or tight `--max-resident-mem` caps.
pub fn resolve_qwen4_prefill_chunk(
    cli_chunk: u32,
    explicit: bool,
    budget_bytes: Option<u64>,
    total_ram_bytes: u64,
    max_ctx: u32,
) -> u32 {
    let ctx_cap = max_ctx.max(1);
    let chosen = if explicit {
        cli_chunk.max(1)
    } else {
        let eff_mem = budget_bytes.map_or(total_ram_bytes, |b| b.min(total_ram_bytes));
        if eff_mem >= 64 * GIB {
            4096
        } else {
            QWEN4_MODEL_CHUNK
        }
    };
    chosen.min(ctx_cap)
}

/// Compute activation scratch + runtime safety margin bytes for a Qwen4 config (`PLAN §2.3`).
///
/// Full-scale `35B-A3B` profiles use the locked `PLAN §2.3` margins (`1.20`–`2.50 GiB`) at
/// `max_chunk <= 2048`, plus bounded slab headroom for larger chunks (`4096`: `+0.50 GiB`,
/// `8192`: `+1.80 GiB`); compact synthetic toy configs scale proportionally to their geometry.
pub fn scratch_and_safety_bytes(
    tc: &TextConfig,
    max_ctx: u32,
    ple_mode: Qwen4PleMode,
    core_bytes: u64,
    max_chunk: u32,
) -> u64 {
    if tc.num_hidden_layers >= 20 && tc.hidden_size >= 1024 {
        let base_gib = if max_ctx > 262_144 {
            2.50
        } else if max_ctx > 131_072 || ple_mode == Qwen4PleMode::Resident {
            2.00
        } else if core_bytes >= 40 * GIB {
            // Milestone M1a full-fat BF16 oracle profile (`PLAN §2.3` P0).
            1.50
        } else {
            // Compact 32G profile (`PLAN §2.3` P1).
            1.20
        };
        let chunk_extra_gib = if max_chunk > 4096 {
            1.80
        } else if max_chunk > 2048 {
            0.50
        } else {
            0.0
        };
        ((base_gib + chunk_extra_gib) * GIB as f64).round() as u64
    } else {
        let chunk = u64::from(max_chunk.max(1));
        let hc_w = u64::from(tc.hc_width());
        let vocab = u64::from(tc.vocab_size);
        let act = chunk
            .saturating_mul(hc_w)
            .saturating_mul(24 * 4)
            .saturating_add(vocab.saturating_mul(4));
        act.saturating_add(16 * MIB)
    }
}

/// Build [`Qwen4BillParams`] for text-only serving without a drafter.
pub fn bill_params_for(
    report: &AdmissionReport,
    slots: u32,
    max_ctx: u32,
    kv_dtype: Qwen4KvDtype,
    ple_mode: Qwen4PleMode,
    max_chunk: u32,
) -> Qwen4BillParams {
    bill_params_for_with_drafter(report, slots, max_ctx, kv_dtype, ple_mode, max_chunk, false)
}

/// Build [`Qwen4BillParams`] for Qwen4 serving with optional DFlash2 drafter + rollback snapshot.
pub fn bill_params_for_with_drafter(
    report: &AdmissionReport,
    slots: u32,
    max_ctx: u32,
    kv_dtype: Qwen4KvDtype,
    ple_mode: Qwen4PleMode,
    max_chunk: u32,
    include_drafter: bool,
) -> Qwen4BillParams {
    bill_params_for_with_options(
        report,
        slots,
        max_ctx,
        kv_dtype,
        ple_mode,
        max_chunk,
        report.has_vision,
        include_drafter,
    )
}

/// Build [`Qwen4BillParams`] for Qwen4 serving with explicit vision and DFlash2 drafter toggles.
#[allow(clippy::too_many_arguments)]
pub fn bill_params_for_with_options(
    report: &AdmissionReport,
    slots: u32,
    max_ctx: u32,
    kv_dtype: Qwen4KvDtype,
    ple_mode: Qwen4PleMode,
    max_chunk: u32,
    include_vision: bool,
    include_drafter: bool,
) -> Qwen4BillParams {
    let mut scratch_and_safety_bytes = scratch_and_safety_bytes(
        &report.config.text_config,
        max_ctx,
        ple_mode,
        report.core_bytes,
        max_chunk,
    );
    if (include_drafter || include_vision)
        && report.config.text_config.num_hidden_layers >= 20
        && report.config.text_config.hidden_size >= 1024
        && max_ctx <= 131_072
        && ple_mode == Qwen4PleMode::Mmap
        && report.core_bytes < 40 * GIB
    {
        // Compact 32G Vision/Draft profile (`PLAN §2.3` P2): 1.30 GiB scratch margin at <= 2048,
        // plus bounded slab headroom for larger prefill chunks.
        let chunk_extra_gib = if max_chunk > 4096 {
            1.80
        } else if max_chunk > 2048 {
            0.50
        } else {
            0.0
        };
        scratch_and_safety_bytes = ((1.30 + chunk_extra_gib) * GIB as f64).round() as u64;
    }
    Qwen4BillParams {
        slots: slots.max(1),
        max_context: max_ctx.max(1),
        kv_dtype,
        ple_mode,
        include_vision,
        include_drafter,
        scratch_and_safety_bytes,
        exl3_trunk_mode: Qwen4Exl3TrunkMode::Auto,
    }
}

/// Largest individual tensor buffer that will be uploaded to Metal (excludes mmap PLE shards).
pub fn largest_gpu_buffer(
    dir: &Path,
    report: &AdmissionReport,
    ple_mode: Qwen4PleMode,
) -> Result<u64, String> {
    let pack = safetensors_mmap::Pack::open(dir).map_err(|e| e.to_string())?;
    let mut largest = 0u64;
    for (canon, raw) in &report.canonical_to_raw {
        let is_ple_table = canon.contains(".ple.ngram_embedding.")
            || canon.contains(".ple.shard_")
            || canon.contains(".ple.shards.");
        if is_ple_table && ple_mode == Qwen4PleMode::Mmap {
            continue;
        }
        if let Some(id) = pack.find(raw) {
            largest = largest.max(pack.entry(id).len());
        }
    }
    if report.has_vision {
        for raw in report.vision_canonical_to_raw.values() {
            if let Some(id) = pack.find(raw) {
                largest = largest.max(pack.entry(id).len());
            }
        }
    }
    Ok(largest)
}

/// Convert a [`Qwen4Bill`] into the four-bucket [`crate::mem::Bill`] expected by `preflight::decide`.
pub fn as_mem_bill(b: &Qwen4Bill) -> Bill {
    let weights = b.gpu_weights_bytes + b.ple_wired_bytes;
    let state = b.recurrent_state_bytes + b.kv_and_indexer_bytes + b.rollback_snapshot_bytes;
    let scratch = b.scratch_and_safety_bytes;
    Bill {
        weights,
        state,
        scratch,
        safety: 0,
        required: b.total_wired_bytes(),
    }
}

/// Convert a [`Qwen4Bill`] into dashboard [`crate::http::stats::MemBill`].
pub fn as_stats_bill(b: &Qwen4Bill) -> crate::http::stats::MemBill {
    crate::http::stats::MemBill::from_terms([
        ("weights.text", b.gpu_weights_bytes),
        ("weights.ple", b.ple_wired_bytes),
        ("kv.recurrent", b.recurrent_state_bytes),
        ("kv.qsa", b.kv_and_indexer_bytes),
        ("kv.snapshot", b.rollback_snapshot_bytes),
        ("scratch.text", b.scratch_and_safety_bytes),
    ])
}

/// `hivengine preflight --model <qwen4-dir>`: exact [`Qwen4Bill`] (including optional DFlash2
/// drafter weights, ring, and `63.11 MiB`/slot rollback snapshot) against `--max-resident-mem`
/// and machine readings, exiting `75` (`EXIT_NO_FIT`) when it does not fit or `78` on pack refusal.
pub fn run_preflight(args: &PreflightArgs, dir: &Path) -> ExitCode {
    let Some(budget) = preflight::parse_size(&args.max_resident_mem) else {
        eprintln!(
            "hivengine preflight: --max-resident-mem {}: not a size",
            args.max_resident_mem
        );
        return ExitCode::from(EXIT_USAGE);
    };
    if args.slots == 0 {
        eprintln!("hivengine preflight: --slots must be at least 1");
        return ExitCode::from(EXIT_USAGE);
    }
    let kv_dtype = match resolve_kv_dtype(args.kv_dtype) {
        Ok(k) => k,
        Err(msg) => {
            eprintln!("hivengine preflight: {msg}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    let ple_mode = args.ple_mode.to_qwen4();
    let admit_opts = AdmitOpts {
        ple_path: args.ple_path.clone(),
        allow_lossy_ple: args.allow_lossy_ple,
        disable_vision: args.disable_vision,
        disable_mtp: true,
    };
    let report = match admit_dir(dir, &admit_opts) {
        Ok(r) => r,
        Err(
            e @ (Qwen4Error::Admit(_) | Qwen4Error::Config(_) | Qwen4Error::LossyPleRefused { .. }),
        ) => {
            eprintln!("hivengine preflight: {e}");
            return ExitCode::from(EXIT_PACK_REFUSED);
        }
        Err(e) => {
            eprintln!("hivengine preflight: {e}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    let slots = u32::try_from(args.slots).unwrap_or(u32::MAX);
    let max_ctx = u32::try_from(args.ctx_size).unwrap_or(u32::MAX);
    let df_dtype = args.drafter_dtype.unwrap_or_default().to_dflash();
    let (loaded_df, drafter_log, drafter_bytes) = match discover_and_admit_drafter(
        dir,
        &report.config,
        args.no_drafter,
        args.drafter_path.as_deref(),
        df_dtype,
        slots,
    ) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("hivengine preflight: {msg}");
            return ExitCode::from(EXIT_PACK_REFUSED);
        }
    };
    let exl3_trunk_mode = args.exl3_unpack_trunk.to_qwen4();
    let has_drafter = loaded_df.is_some();
    let max_chunk = args.prefill_chunk.max(1).min(max_ctx);
    let mut params = bill_params_for_with_drafter(
        &report,
        slots,
        max_ctx,
        kv_dtype,
        ple_mode,
        max_chunk,
        has_drafter,
    );
    params.exl3_trunk_mode = exl3_trunk_mode;
    let bill = bill_from_report(&report, drafter_bytes, params);
    let mut largest = match largest_gpu_buffer(dir, &report, ple_mode) {
        Ok(n) => n,
        Err(msg) => {
            eprintln!("hivengine preflight: {msg}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    if report.weight_format == WeightFormat::Exl3 && exl3_trunk_mode != Qwen4Exl3TrunkMode::Off {
        let vocab_bf16 = u64::from(report.config.text_config.vocab_size)
            * u64::from(report.config.text_config.hidden_size)
            * 2;
        largest = largest.max(vocab_bf16);
    }
    if let Some(ref ld) = loaded_df {
        for t in &ld.manifest.tensors {
            let t_bytes = 2 * t.shape.iter().product::<u64>();
            largest = largest.max(t_bytes);
        }
    }

    const GIB_F: f64 = GIB as f64;
    const MIB_F: f64 = MIB as f64;
    let (t4_codec_s, t3_codec_s) = report
        .config
        .hrnax_config()
        .ok()
        .flatten()
        .map_or(("none", "none"), |hc| {
            (hc.t4_codec.name(), hc.t3_codec.map_or("none", |c| c.name()))
        });
    println!(
        "plan: model_type={} dialect={:?} weights={:?} t4_codec={} t3_codec={} ple={:?} ({}) kv={} slots={} ctx={}",
        report.config.model_type,
        report.dialect,
        report.weight_format,
        t4_codec_s,
        t3_codec_s,
        report.ple_format,
        ple_mode_name(ple_mode),
        kv_dtype_name(kv_dtype),
        slots,
        max_ctx,
    );
    println!("{drafter_log}");
    println!(
        "bill: gpu_weights {:.3} GiB + ple_wired {:.3} GiB (disk {:.3} GiB) + recurrent {:.2} MiB + rollback_snap {:.2} MiB + kv_qsa {:.3} GiB + scratch {:.3} GiB = {:.3} GiB",
        bill.gpu_weights_bytes as f64 / GIB_F,
        bill.ple_wired_bytes as f64 / GIB_F,
        bill.ple_disk_bytes as f64 / GIB_F,
        bill.recurrent_state_bytes as f64 / MIB_F,
        bill.rollback_snapshot_bytes as f64 / MIB_F,
        bill.kv_and_indexer_bytes as f64 / GIB_F,
        bill.scratch_and_safety_bytes as f64 / GIB_F,
        bill.total_wired_bytes() as f64 / GIB_F,
    );

    let mb = as_mem_bill(&bill);
    let (readings, max_buffer) = preflight::machine_readings();
    println!(
        "{}",
        preflight::readings_line(&readings, largest, max_buffer)
    );
    for l in preflight::heavy_report_lines() {
        println!("{l}");
    }
    match preflight::decide(&mb, &readings, largest, max_buffer, budget) {
        Ok(()) => {
            println!("PREFLIGHT OK");
            ExitCode::SUCCESS
        }
        Err(line) => {
            eprintln!("{line}");
            ExitCode::from(EXIT_NO_FIT)
        }
    }
}

/// `hivengine load --model <qwen4-dir>`: admit (plus optional DFlash2 drafter), preflight bill,
/// streamed Metal upload, and single-slot state allocation.
pub fn run_load(args: &LoadArgs) -> ExitCode {
    let Some(budget) = preflight::parse_size(&args.max_resident_mem) else {
        eprintln!(
            "hivengine load: --max-resident-mem {}: not a size like 32GB",
            args.max_resident_mem
        );
        return ExitCode::from(EXIT_USAGE);
    };
    let kv_dtype = match resolve_kv_dtype(args.kv_dtype) {
        Ok(k) => k,
        Err(msg) => {
            eprintln!("hivengine load: {msg}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    let ple_mode = args.ple_mode.to_qwen4();
    let max_ctx = u32::try_from(args.ctx_size).unwrap_or(u32::MAX).max(1);
    let t_admit = Instant::now();
    let admit_opts = AdmitOpts {
        ple_path: args.ple_path.clone(),
        allow_lossy_ple: args.allow_lossy_ple,
        disable_vision: args.disable_vision,
        disable_mtp: true,
    };
    let report = match admit_dir(&args.model, &admit_opts) {
        Ok(r) => r,
        Err(
            e @ (Qwen4Error::Admit(_) | Qwen4Error::Config(_) | Qwen4Error::LossyPleRefused { .. }),
        ) => {
            eprintln!("hivengine load: {e}");
            return ExitCode::from(EXIT_PACK_REFUSED);
        }
        Err(e) => {
            eprintln!("hivengine load: {e}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    let df_dtype = args.drafter_dtype.unwrap_or_default().to_dflash();
    let (loaded_df, drafter_log, drafter_bytes) = match discover_and_admit_drafter(
        &args.model,
        &report.config,
        args.no_drafter,
        args.drafter_path.as_deref(),
        df_dtype,
        1,
    ) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("hivengine load: {msg}");
            return ExitCode::from(EXIT_PACK_REFUSED);
        }
    };
    let exl3_trunk_mode = args.exl3_unpack_trunk.to_qwen4();
    let has_drafter = loaded_df.is_some();
    let secs_admit = t_admit.elapsed().as_secs_f64();

    let max_chunk = args.prefill_chunk.max(1).min(max_ctx);
    let mut params = bill_params_for_with_drafter(
        &report,
        1,
        max_ctx,
        kv_dtype,
        ple_mode,
        max_chunk,
        has_drafter,
    );
    params.exl3_trunk_mode = exl3_trunk_mode;
    let bill = bill_from_report(&report, drafter_bytes, params);
    let mut largest = match largest_gpu_buffer(&args.model, &report, ple_mode) {
        Ok(n) => n,
        Err(msg) => {
            eprintln!("hivengine load: {msg}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    if report.weight_format == WeightFormat::Exl3 && exl3_trunk_mode != Qwen4Exl3TrunkMode::Off {
        let vocab_bf16 = u64::from(report.config.text_config.vocab_size)
            * u64::from(report.config.text_config.hidden_size)
            * 2;
        largest = largest.max(vocab_bf16);
    }
    if let Some(ref ld) = loaded_df {
        for t in &ld.manifest.tensors {
            largest = largest.max(2 * t.shape.iter().product::<u64>());
        }
    }
    let mb = as_mem_bill(&bill);
    let (readings, max_buffer) = preflight::machine_readings();
    if let Err(line) = preflight::decide(&mb, &readings, largest, max_buffer, budget) {
        eprintln!("{line}");
        return ExitCode::from(EXIT_NO_FIT);
    }

    let backend = match metal() {
        Ok(b) => Arc::new(b),
        Err(e) => {
            eprintln!("hivengine load: metal: {e}");
            return ExitCode::from(EXIT_ERR);
        }
    };
    backend.set_limit(Some(budget));

    let load_opts = Qwen4LoadOpts {
        ple_mode,
        ple_path: args.ple_path.clone(),
        allow_lossy_ple: args.allow_lossy_ple,
        kv_dtype,
        max_ctx,
        max_chunk,
        exl3_trunk_mode,
    };
    let t_upload = Instant::now();
    let model = match Qwen4Model::load_arc_with_vision(
        Arc::clone(&backend),
        &args.model,
        &load_opts,
        args.disable_vision,
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("hivengine load: {e}");
            return ExitCode::from(EXIT_ERR);
        }
    };
    let _gpu_drafter = match loaded_df {
        Some(loaded) => {
            let dw =
                match DeviceWeights::from_loaded_with_dtype(backend.as_ref(), &loaded, df_dtype) {
                    Ok(w) => w,
                    Err(e) => {
                        eprintln!("hivengine load: dflash2 upload: {e}");
                        return ExitCode::from(EXIT_ERR);
                    }
                };
            let (df_cfg, hot_vocab) = loaded.into_parts_releasing_pages();
            let kit = DFlashKit::new(Arc::clone(model.ops()));
            let mut gd = GpuDrafter::new(kit, df_cfg, dw);
            if let Some(hv) = hot_vocab {
                let hh = match model_qwen4::Qwen4HotDraftHead::build(&model, hv.ids()) {
                    Ok(h) => h,
                    Err(e) => {
                        eprintln!("hivengine load: dflash2 hot head: {e}");
                        return ExitCode::from(EXIT_ERR);
                    }
                };
                gd = gd.with_hot_head(Arc::new(hh));
            }
            Some(gd)
        }
        None => None,
    };
    let secs_upload = t_upload.elapsed().as_secs_f64();

    let state = match model.new_state(max_ctx) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("hivengine load: slot: {e}");
            return ExitCode::from(EXIT_ERR);
        }
    };
    let _snap = if has_drafter {
        match model.alloc_recurrent_snapshot(&state) {
            Ok(sn) => Some(sn),
            Err(e) => {
                eprintln!("hivengine load: snapshot: {e}");
                return ExitCode::from(EXIT_ERR);
            }
        }
    } else {
        None
    };
    let m = backend.memory();
    eprintln!("{drafter_log}");
    eprintln!(
        "LOADED qwen4: {} layers (kv={}, ple={}, drafter={}), admit {:.2} s, upload {:.2} s, dev {:.3} GiB (bill {:.3} GiB)",
        model.config().text_config.num_hidden_layers,
        kv_dtype_name(kv_dtype),
        ple_mode_name(ple_mode),
        has_drafter,
        secs_admit,
        secs_upload,
        m.device_allocated as f64 / GIB as f64,
        bill.total_wired_gib(),
    );
    ExitCode::SUCCESS
}

fn to_chat_stats(s: Qwen4VocabTailStats) -> chat::sampler::VocabTailStats {
    chat::sampler::VocabTailStats {
        max_logit: s.max_logit,
        sum_exp_t1: s.sum_exp_t1,
        sum_exp_t2: s.sum_exp_t2,
    }
}

/// Pure greedy requests without logprobs or confidence stay on fast `ops.argmax`; sampled
/// (`temp > 0`), penalized/biased, `logprobs`, or `agentic-iq` confidence requests run fused GPU
/// `ops.topk_vocab_with_stats` (`K = 64`) in the same command buffer.
fn readout_for_chooser(chooser: &dyn Chooser) -> Qwen4ReadoutMode {
    if chooser.wants_logprobs() {
        return Qwen4ReadoutMode::TopkStats;
    }
    match chooser.draft_hint() {
        Some(sampler) if !sampler.is_plain_greedy() => Qwen4ReadoutMode::TopkStats,
        _ => Qwen4ReadoutMode::Argmax,
    }
}

/// Read-only logits row view over a [`Qwen4State`] supporting 4-byte GPU argmax, precomputed
/// GPU top-64 + tail stats, and lazy host FP32 logits readback into a caller-reused scratch buffer.
struct Qwen4Row<'a> {
    model: &'a Qwen4Model<MetalBackend>,
    state: &'a Qwen4State<MetalBackend>,
    scratch_pool: &'a Cell<Vec<f32>>,
    logits: OnceCell<Vec<f32>>,
}

impl<'a> Qwen4Row<'a> {
    fn new(
        model: &'a Qwen4Model<MetalBackend>,
        state: &'a Qwen4State<MetalBackend>,
        scratch_pool: &'a Cell<Vec<f32>>,
    ) -> Self {
        Self {
            model,
            state,
            scratch_pool,
            logits: OnceCell::new(),
        }
    }
}

impl Drop for Qwen4Row<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.logits.take() {
            self.scratch_pool.set(buf);
        }
    }
}

impl Row for Qwen4Row<'_> {
    fn argmax(&self) -> Result<u32, CoreError> {
        self.model
            .argmax(self.state)
            .map_err(|e| CoreError::Backend(e.to_string()))
    }

    fn topk(&self) -> Option<&[(u32, f32)]> {
        self.state.topk()
    }

    fn topk_stats(&self) -> Option<chat::sampler::VocabTailStats> {
        self.state.topk_stats().map(to_chat_stats)
    }

    fn logits(&self) -> Result<&[f32], CoreError> {
        if let Some(v) = self.logits.get() {
            return Ok(v.as_slice());
        }
        let mut v = self.scratch_pool.take();
        if let Err(e) = self.model.read_logits_f32(self.state, &mut v) {
            self.scratch_pool.set(v);
            return Err(CoreError::Backend(e.to_string()));
        }
        let _ = self.logits.set(v);
        Ok(self.logits.get().expect("logits just set").as_slice())
    }
}

/// Read-only logits row view over one row of a multi-token [`Qwen4VerifyStep`]: uses precomputed
/// GPU argmax / GPU top-64 + tail stats (zero extra GPU work) and lazily reads FP32 logits into a
/// caller-reused scratch buffer only on rare wide-tail fallback.
struct Qwen4VerifyRow<'a> {
    model: &'a Qwen4Model<MetalBackend>,
    verify: &'a Qwen4VerifyStep<MetalBackend>,
    row_idx: u32,
    scratch_pool: &'a Cell<Vec<f32>>,
    logits: OnceCell<Vec<f32>>,
}

impl<'a> Qwen4VerifyRow<'a> {
    fn new(
        model: &'a Qwen4Model<MetalBackend>,
        verify: &'a Qwen4VerifyStep<MetalBackend>,
        row_idx: u32,
        scratch_pool: &'a Cell<Vec<f32>>,
    ) -> Self {
        Self {
            model,
            verify,
            row_idx,
            scratch_pool,
            logits: OnceCell::new(),
        }
    }
}

impl Drop for Qwen4VerifyRow<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.logits.take() {
            self.scratch_pool.set(buf);
        }
    }
}

impl Row for Qwen4VerifyRow<'_> {
    fn argmax(&self) -> Result<u32, CoreError> {
        self.verify.argmax(self.row_idx).ok_or_else(|| {
            CoreError::Backend(format!("missing verify argmax row {}", self.row_idx))
        })
    }

    fn topk(&self) -> Option<&[(u32, f32)]> {
        self.verify.topk(self.row_idx)
    }

    fn topk_stats(&self) -> Option<chat::sampler::VocabTailStats> {
        self.verify.topk_stats(self.row_idx).map(to_chat_stats)
    }

    fn logits(&self) -> Result<&[f32], CoreError> {
        if let Some(v) = self.logits.get() {
            return Ok(v.as_slice());
        }
        let mut v = self.scratch_pool.take();
        if let Err(e) =
            self.verify
                .read_logits_row_f32(self.model.backend().as_ref(), self.row_idx, &mut v)
        {
            self.scratch_pool.set(v);
            return Err(CoreError::Backend(e.to_string()));
        }
        let _ = self.logits.set(v);
        Ok(self.logits.get().expect("logits just set").as_slice())
    }
}

/// Per-request speculative decoding counters for one [`Qwen4Slot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Qwen4SpecStats {
    rounds: u64,
    drafted: u64,
    accepted: u64,
    branched_rounds: u64,
    plain_ticks: u64,
}

fn qwen4_tree_verify_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("FERRO_QWEN4_TREE_VERIFY").as_deref(),
            Ok("0") | Ok("false") | Ok("FALSE")
        )
    })
}

fn qwen4_tree_vcap_override() -> Option<usize> {
    static VCAP: OnceLock<Option<usize>> = OnceLock::new();
    *VCAP.get_or_init(|| {
        std::env::var("FERRO_QWEN4_TREE_VCAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(2, MAX_VERIFY_TREE_ROWS))
    })
}

enum Qwen4DraftKind {
    Gpu {
        drafter: Arc<GpuDrafter<MetalBackend>>,
        ring: GpuRing<MetalBackend>,
        taps: Qwen4TapBufs<MetalBackend>,
        bufs: Box<DraftBufs<MetalBackend>>,
    },
    Host {
        source: Box<dyn ChainSource>,
    },
}

struct Qwen4SlotDraft {
    enabled: bool,
    stats: Qwen4SpecStats,
    /// Pre-allocated `~63.11 MiB` recurrent snapshot reused across rounds with zero per-round allocs.
    snap: Qwen4RecurrentSnapshot<MetalBackend>,
    /// In-flight async `commit_accepted_with_ring_async` Metal ticket overlapped with the next
    /// round's `draft_chain_into_after` (eliminating the inter-round CPU-GPU bubble).
    pending_commit: Option<<MetalBackend as gpu_rt::Backend>::Ticket>,
    accept_model: AcceptanceModel,
    cost_model: CostModel,
    kind: Qwen4DraftKind,
}

impl Qwen4SlotDraft {
    fn drain_pending_commit(&mut self, bk: &MetalBackend) -> Result<(), CoreError> {
        if let Some(ticket) = self.pending_commit.take() {
            gpu_rt::Backend::wait(bk, ticket).map_err(|e| CoreError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    fn new_gpu(
        model: &Qwen4Model<MetalBackend>,
        state: &Qwen4State<MetalBackend>,
        drafter: Arc<GpuDrafter<MetalBackend>>,
    ) -> Result<Self, Qwen4Error> {
        let bk = model.backend();
        let ring = drafter.new_ring()?;
        let tap_rows = model.opts().max_chunk.max(MAX_VERIFY_TREE_ROWS as u32);
        let taps = Qwen4TapBufs::for_drafter(bk.as_ref(), &drafter.cfg, tap_rows)?;
        let bufs = Box::new(DraftBufs::alloc(bk.as_ref(), &drafter.cfg)?);
        let snap = model.alloc_recurrent_snapshot(state)?;
        Ok(Self {
            enabled: true,
            stats: Qwen4SpecStats::default(),
            snap,
            pending_commit: None,
            accept_model: AcceptanceModel::default(),
            cost_model: CostModel::default(),
            kind: Qwen4DraftKind::Gpu {
                drafter,
                ring,
                taps,
                bufs,
            },
        })
    }

    fn new_host(
        model: &Qwen4Model<MetalBackend>,
        state: &Qwen4State<MetalBackend>,
        source: Box<dyn ChainSource>,
    ) -> Result<Self, Qwen4Error> {
        let snap = model.alloc_recurrent_snapshot(state)?;
        Ok(Self {
            enabled: true,
            stats: Qwen4SpecStats::default(),
            snap,
            pending_commit: None,
            accept_model: AcceptanceModel::default(),
            cost_model: CostModel::default(),
            kind: Qwen4DraftKind::Host { source },
        })
    }

    fn max_draft(&self) -> usize {
        match &self.kind {
            Qwen4DraftKind::Gpu { drafter, .. } => drafter
                .cfg
                .block_size
                .saturating_sub(1)
                .min(QWEN4_MAX_CHAIN_DRAFTS),
            Qwen4DraftKind::Host { source } => source.max_draft().min(QWEN4_MAX_CHAIN_DRAFTS),
        }
    }

    fn on_begin(&mut self, prompt_len: usize) {
        self.enabled = true;
        self.stats = Qwen4SpecStats::default();
        self.accept_model.reset();
        self.cost_model = CostModel::default();
        match &mut self.kind {
            Qwen4DraftKind::Gpu { ring, .. } => ring.clear(),
            Qwen4DraftKind::Host { source } => source.on_begin(prompt_len),
        }
    }

    fn on_begin_reused(
        &mut self,
        prompt_len: usize,
        reused: u32,
        ring_bytes: Option<&[u8]>,
        keep_in_slot_ring: bool,
    ) -> Result<(), CoreError> {
        self.enabled = true;
        self.stats = Qwen4SpecStats::default();
        self.accept_model.reset();
        self.cost_model = CostModel::default();
        match &mut self.kind {
            Qwen4DraftKind::Gpu { drafter, ring, .. } => {
                if let Some(bytes) = ring_bytes {
                    ring.from_host(&drafter.kit, bytes)
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                } else if !keep_in_slot_ring || ring.end() != u64::from(reused) {
                    ring.clear();
                }
            }
            Qwen4DraftKind::Host { source } => source.on_begin(prompt_len),
        }
        Ok(())
    }

    fn is_gpu(&self) -> bool {
        matches!(self.kind, Qwen4DraftKind::Gpu { .. })
    }

    fn ring_to_host(&self) -> Result<Option<Vec<u8>>, CoreError> {
        if !self.enabled {
            return Ok(None);
        }
        match &self.kind {
            Qwen4DraftKind::Gpu { drafter, ring, .. } => ring
                .to_host(&drafter.kit)
                .map(Some)
                .map_err(|e| CoreError::Backend(e.to_string())),
            Qwen4DraftKind::Host { .. } => Ok(None),
        }
    }

    fn on_reset(&mut self) {
        if let Qwen4DraftKind::Gpu { ring, .. } = &mut self.kind {
            ring.clear();
        }
    }

    fn summary_line(&self) -> Option<String> {
        if !self.enabled || (self.stats.rounds == 0 && self.stats.plain_ticks == 0) {
            return None;
        }
        Some(format!(
            "spec: rounds {} drafted {} accepted {} plain {}",
            self.stats.rounds, self.stats.drafted, self.stats.accepted, self.stats.plain_ticks,
        ))
    }
}

struct Qwen4Slot {
    state: Qwen4State<MetalBackend>,
    /// Last decided token waiting to be fed on the next decode step (lazy feeding).
    pending: Option<u32>,
    active: bool,
    draft: Option<Qwen4SlotDraft>,
    /// Full prompt token IDs from `Core::begin` (used to compute 3D mRoPE positions in `Core::media`).
    prompt_ids: Vec<u32>,
    /// GPU-encoded images for the active multimodal request (`(abs_first_pos, EncodedImage)`).
    encoded_media: Vec<(u32, EncodedImage<MetalBackend>)>,
    /// Precomputed 3D mRoPE `[t, h, w]` positions across `prompt_ids[pos3d_base..]` when un-reused
    /// images are present.
    pos3d: Option<Vec<[u32; 3]>>,
    /// Absolute prompt index corresponding to `pos3d[0]` (`== reused` from `begin_with_media`).
    pos3d_base: u32,
    /// Exact next text `rope_pos` after the entire multimodal prompt finishes prefill.
    final_rope_pos: u32,
    /// Exact token IDs currently committed in `self.state` (`len == self.state.seq_len()` while `!failed`).
    committed_tokens: Vec<u32>,
    /// Exact image spans committed in `self.state` (`span.end <= self.state.seq_len()`).
    committed_spans: Vec<Qwen4ImageSpan>,
    /// `seq_len` at the end of the current/last request's prefill (`0` when empty/wiped).
    last_prefill_end: u32,
    /// True if a GPU error invalidated `self.state` (forces full reset on next `begin`).
    failed: bool,
    /// Monotonic recency stamp (`0` when empty/wiped); drives LRU tie-breaking in `choose_slot`.
    last_used: u64,
    /// Monotonic timestamp of the slot's last activity (`None` when empty/wiped).
    last_used_at: Option<Instant>,
    /// Validated image spans of the active request (set in `begin_with_media`).
    active_spans: Vec<Qwen4ImageSpan>,
    /// Pinned anchor boundary positions for the active request (ascending).
    anchor_positions: Vec<u32>,
    /// Newly created RAM-pool checkpoint IDs during the active turn (removed on `Keep::Nothing`).
    turn_ckpt_ids: Vec<u64>,
    /// Mid-decode thinking-block checkpoint state (`<think>...</think>`).
    saw_thinking: bool,
    saved_thinking_ckpt: bool,
}

/// Serving [`Core`] implementation backed by [`Qwen4Model<MetalBackend>`] with optional DFlash2
/// GPU or host speculative decoding and two-tier hybrid DeltaNet + PLE + QSA prefix caching
/// (`PL-1f`: Tier 1 in-slot + host-RAM LRU checkpoint pool, Tier 2 optional `--prefix-cache-disk`).
pub struct Qwen4Core {
    model: Qwen4Model<MetalBackend>,
    slots: Vec<Qwen4Slot>,
    info: CoreInfo,
    /// In-flight async batch commit + ring-append ticket from [`Self::decode_walk_batch`].
    pending_batch_commit: Option<<MetalBackend as Backend>::Ticket>,
    /// Tier 1 prefix-caching policy (`enabled = true` by default).
    policy: Qwen4PrefixPolicy,
    /// Shared host-RAM LRU checkpoint pool (`0 B` extra GPU VRAM).
    ram_pool: Qwen4RamPool,
    /// Optional Tier 2 persistent CRC-32C disk prefix cache (`--prefix-cache-disk`).
    disk: Option<Qwen4DiskTier>,
    /// Monotonic counter incremented on slot activity for LRU tie-breaking in `choose_slot`.
    clock: u64,
    /// Optional monotonic clock override for deterministic idle-decay tests.
    clock_now: Option<SlotClock>,
    /// Reusable single-row host FP32 logits buffer shared across decode/verify walks (lazily
    /// allocated on first sampled/logprobs row; `0 B` on pure greedy runs).
    logits_scratch: Cell<Vec<f32>>,
}

impl Qwen4Core {
    /// Allocate `slots` independent [`Qwen4State`] instances for `ctx_size` tokens (no drafter).
    pub fn new(
        model: Qwen4Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
    ) -> Result<Self, Qwen4Error> {
        Self::build(model, ctx_size, slots, defined_vocab, stop_ids, |_, _| {
            Ok(None)
        })
    }

    /// Allocate `slots` independent [`Qwen4State`] instances armed with a live GPU
    /// [`dflash::GpuDrafter`] (per-slot `GpuRing`, `Qwen4TapBufs`, `DraftBufs`, and pre-allocated
    /// `63.11 MiB` recurrent rollback snapshot).
    pub fn with_gpu_drafter(
        model: Qwen4Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
        drafter: Arc<GpuDrafter<MetalBackend>>,
    ) -> Result<Self, Qwen4Error> {
        Self::build(model, ctx_size, slots, defined_vocab, stop_ids, |m, st| {
            Ok(Some(Qwen4SlotDraft::new_gpu(m, st, Arc::clone(&drafter))?))
        })
    }

    /// Allocate `slots` independent [`Qwen4State`] instances armed with a host [`ChainSource`]
    /// factory (for deterministic scripted/oracle/random speculative equivalence tests).
    pub fn with_host_drafter(
        model: Qwen4Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
        mut make_source: impl FnMut(usize) -> Box<dyn ChainSource>,
    ) -> Result<Self, Qwen4Error> {
        let mut idx = 0usize;
        Self::build(model, ctx_size, slots, defined_vocab, stop_ids, |m, st| {
            let src = make_source(idx);
            idx += 1;
            Ok(Some(Qwen4SlotDraft::new_host(m, st, src)?))
        })
    }

    fn build(
        model: Qwen4Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
        mut make_draft: impl FnMut(
            &Qwen4Model<MetalBackend>,
            &Qwen4State<MetalBackend>,
        ) -> Result<Option<Qwen4SlotDraft>, Qwen4Error>,
    ) -> Result<Self, Qwen4Error> {
        let policy = Qwen4PrefixPolicy::default();
        let ram_pool = Qwen4RamPool::new(
            policy.ram_budget_bytes,
            policy.max_checkpoints,
            policy.grid.max(1),
        );
        let max_ctx = u32::try_from(ctx_size).unwrap_or(u32::MAX).max(1);
        let vocab_rows = model.config().text_config.vocab_size;
        let mut slot_vec = Vec::with_capacity(slots);
        for _ in 0..slots {
            let state = model.new_state(max_ctx)?;
            let draft = make_draft(&model, &state)?;
            slot_vec.push(Qwen4Slot {
                state,
                pending: None,
                active: false,
                draft,
                prompt_ids: Vec::new(),
                encoded_media: Vec::new(),
                pos3d: None,
                pos3d_base: 0,
                final_rope_pos: 0,
                committed_tokens: Vec::new(),
                committed_spans: Vec::new(),
                last_prefill_end: 0,
                failed: false,
                last_used: 0,
                last_used_at: None,
                active_spans: Vec::new(),
                anchor_positions: Vec::new(),
                turn_ckpt_ids: Vec::new(),
                saw_thinking: false,
                saved_thinking_ckpt: false,
            });
        }
        let chunk = QWEN4_CORE_CHUNK
            .max(model.opts().max_chunk.max(1))
            .min(max_ctx);
        let info = CoreInfo {
            vocab_rows,
            defined_vocab: defined_vocab.min(vocab_rows),
            ctx_size: u64::from(max_ctx),
            slots,
            chunk,
            stop_ids,
        };
        Ok(Self {
            model,
            slots: slot_vec,
            info,
            pending_batch_commit: None,
            policy,
            ram_pool,
            disk: None,
            clock: 0,
            clock_now: None,
            logits_scratch: Cell::new(Vec::new()),
        })
    }

    pub fn spec_branched_rounds(&self, slot: usize) -> u64 {
        self.slots
            .get(slot)
            .and_then(|s| s.draft.as_ref())
            .map_or(0, |d| d.stats.branched_rounds)
    }

    pub fn model(&self) -> &Qwen4Model<MetalBackend> {
        &self.model
    }

    /// Configures the Tier 1 prefix-caching policy and resizes the host-RAM LRU checkpoint pool.
    pub fn with_prefix_policy(mut self, policy: Qwen4PrefixPolicy) -> Self {
        self.ram_pool = Qwen4RamPool::new(
            policy.ram_budget_bytes,
            policy.max_checkpoints,
            policy.grid.max(1),
        );
        self.policy = policy;
        self
    }

    /// Enable or disable decode-prefix reuse across turns (`true` by default; `false` for strict
    /// prefill-only X1 parity).
    pub fn with_reuse_decode_prefix(mut self, enable: bool) -> Self {
        self.policy.reuse_decode_prefix = enable;
        self
    }

    /// Override the prefill chunk size (`info.chunk`).
    pub fn with_prefill_chunk(mut self, chunk: u32) -> Self {
        let max_ctx = u32::try_from(self.info.ctx_size).unwrap_or(u32::MAX).max(1);
        self.info.chunk = chunk.max(1).min(max_ctx);
        self
    }

    /// Override the monotonic clock used for slot idle-time decay in `choose_slot` (tests).
    pub fn with_clock(mut self, clock: SlotClock) -> Self {
        self.clock_now = Some(clock);
        self
    }

    /// Attach a Tier 2 persistent disk prefix cache (`--prefix-cache-disk`).
    pub fn with_disk_tier(mut self, tier: Qwen4DiskTier) -> Self {
        self.disk = Some(tier);
        self
    }

    /// Install a Tier 2 persistent disk prefix cache after startup warm-up.
    pub fn set_disk_tier(&mut self, tier: Qwen4DiskTier) {
        self.disk = Some(tier);
    }

    /// Attached Tier 2 disk prefix cache, if enabled.
    pub fn disk_tier(&self) -> Option<&Qwen4DiskTier> {
        self.disk.as_ref()
    }

    /// Active Tier 1 prefix-caching policy.
    pub fn prefix_policy(&self) -> &Qwen4PrefixPolicy {
        &self.policy
    }

    /// Live host-RAM bytes currently held by the shared LRU checkpoint pool.
    pub fn ram_pool_bytes(&self) -> u64 {
        self.ram_pool.total_bytes()
    }

    /// Sorted checkpoint positions currently stored in the shared host-RAM LRU pool.
    pub fn ram_pool_checkpoints(&self) -> Vec<u32> {
        self.ram_pool.positions()
    }

    /// Number of host-RAM LRU checkpoint evictions performed so far.
    pub fn ram_pool_evictions(&self) -> u64 {
        self.ram_pool.evictions()
    }

    /// Clears all in-slot cached states, per-slot disk staging files, and the host-RAM LRU pool
    /// (used after startup warm-up).
    pub fn clear_prefix_cache(&mut self) {
        let n = self.slots.len();
        for s in 0..n {
            let _ = self.reset_slot(s);
        }
        self.ram_pool.clear();
        if let Some(t) = &mut self.disk {
            t.clear_all_staged();
        }
        self.model.backend().flush_pipeline_archive();
    }

    /// Drains all pending idle disk staging jobs and waits for the background writer thread.
    pub fn flush_disk(&mut self) {
        loop {
            match self.idle_work() {
                IdleWork::Did => {}
                IdleWork::Blocked => {
                    if let Some(t) = self.disk.as_ref() {
                        t.sync();
                    }
                }
                IdleWork::Nothing => break,
            }
        }
        if let Some(t) = self.disk.as_ref() {
            t.sync();
        }
    }

    /// Configures the Hyper-Connection tap extraction mode (`PostLayerStreamMean`,
    /// `NextAttnHcMixed`, or `PostLayerStream0`) across all GPU-drafter slots.
    pub fn set_tap_mode(&mut self, mode: Qwen4TapMode) {
        for s in &mut self.slots {
            if let Some(d) = &mut s.draft
                && let Qwen4DraftKind::Gpu { taps, .. } = &mut d.kind
            {
                taps.set_mode(mode);
            }
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn now(&self) -> Instant {
        self.clock_now.as_ref().map_or_else(Instant::now, |f| f())
    }

    fn compute_anchor_positions(&self, prompt: &[u32], spans: &[Qwen4ImageSpan]) -> Vec<u32> {
        if !self.policy.enabled || prompt.len() <= 1 {
            return Vec::new();
        }
        let min_anchor = (self.policy.min_anchor_tokens as usize).max(1);
        let mut out = Vec::new();
        if !self.policy.anchor_user_pattern.is_empty() {
            let pat = &self.policy.anchor_user_pattern;
            if let Some(idx) = prompt.windows(pat.len()).position(|w| w == pat.as_slice())
                && idx >= min_anchor
                && idx < prompt.len()
                && !pos_splits_span(idx as u64, spans)
                && let Ok(p) = u32::try_from(idx)
            {
                out.push(p);
            }
        }
        if let Some(im_end) = self.policy.im_end_token
            && let Some(idx) = prompt.iter().position(|&id| id == im_end)
        {
            let after = idx + 1;
            if after >= min_anchor
                && after < prompt.len()
                && !pos_splits_span(after as u64, spans)
                && let Ok(p) = u32::try_from(after)
                && !out.contains(&p)
            {
                out.push(p);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    fn drain_pending_batch_commit(&mut self) -> Result<(), CoreError> {
        if let Some(ticket) = self.pending_batch_commit.take() {
            gpu_rt::Backend::wait(self.model.backend().as_ref(), ticket)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    fn slot_mut(&mut self, slot: usize) -> Result<&mut Qwen4Slot, CoreError> {
        self.slots.get_mut(slot).ok_or(CoreError::InvalidSlot(slot))
    }

    /// Captures the current committed state of `slot`.
    /// - When `ram_pool.budget_bytes() > 0`: stores into the shared host-RAM LRU pool (`0 B` GPU
    ///   VRAM), reusing immutable `seg_grid` QSA KV segments already in `self.ram_pool`.
    /// - When `ram_pool.budget_bytes() == 0` and Tier 2 disk is attached (disk-only mode): writes
    ///   only the `Q4CF` recurrent + drafter-ring checkpoint directly to `<root>/.staging-s<slot>/`
    ///   (`0 B` persistent host RAM, `0 B` QSA KV copy during prefill).
    fn capture_checkpoint_for_slot(
        &mut self,
        slot: usize,
        from_prefill: bool,
        pinned_anchor: bool,
    ) -> Result<Option<u64>, CoreError> {
        if !self.policy.enabled || (self.ram_pool.budget_bytes() == 0 && self.disk.is_none()) {
            return Ok(None);
        }
        self.drain_pending_batch_commit()?;
        let (pos, rope_pos, kv_dtype, tokens, spans, drafter_ring) = {
            let s = self
                .slots
                .get_mut(slot)
                .ok_or(CoreError::InvalidSlot(slot))?;
            if let Some(d) = &mut s.draft {
                d.drain_pending_commit(self.model.backend().as_ref())?;
            }
            let pos = s.state.seq_len();
            if s.failed
                || pos == 0
                || s.committed_tokens.len() != pos as usize
                || pos_splits_span(u64::from(pos), &s.committed_spans)
            {
                return Ok(None);
            }
            let ring_bytes = match &s.draft {
                Some(d) => d.ring_to_host()?,
                None => None,
            };
            (
                pos,
                s.state.rope_pos(),
                s.state.kv_dtype(),
                s.committed_tokens.clone(),
                spans_upto(&s.committed_spans, u64::from(pos)),
                ring_bytes,
            )
        };

        // Disk-only mode (`ram_budget == 0`): stage only the recurrent + drafter-ring checkpoint
        // directly to disk (0 B persistent RAM; QSA KV stays in GPU VRAM until idle_work flushes it).
        if self.ram_pool.budget_bytes() == 0 {
            let recurrent_bytes = self
                .model
                .recurrent_to_host(&self.slots[slot].state)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
            let encoded = encode_qwen4_ckpt_file(pos, &recurrent_bytes, drafter_ring.as_deref());
            if let Some(tier) = &mut self.disk {
                tier.stage_slot_ckpt(slot, pos, kv_dtype, &tokens, &spans, from_prefill, &encoded);
            }
            return Ok(None);
        }

        let p_hash = prefix_digest(kv_dtype, &tokens, &spans);
        let seg_grid = self.ram_pool.seg_grid().max(1);
        let mut kv_segments = Vec::with_capacity((pos.div_ceil(seg_grid)) as usize);
        let mut start = 0u32;
        while start < pos {
            let end = start.saturating_add(seg_grid).min(pos);
            let seg_hash = if end == pos {
                p_hash
            } else {
                prefix_digest(kv_dtype, &tokens[..end as usize], &spans)
            };
            let key = KvSegKey {
                prefix_hash_at_end: seg_hash,
                start,
                end,
            };
            if let Some(existing) = self.ram_pool.get_segment(&key) {
                kv_segments.push(existing);
            } else {
                let bytes = self
                    .model
                    .qsa_kv_segment_to_host(&self.slots[slot].state, start, end)
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
                kv_segments.push(Arc::new(KvSegEntry {
                    key,
                    start,
                    end,
                    bytes,
                }));
            }
            start = end;
        }

        let recurrent_bytes = self
            .model
            .recurrent_to_host(&self.slots[slot].state)
            .map_err(|e| CoreError::Backend(e.to_string()))?;

        let (id, created) = self.ram_pool.insert(NewRamCheckpoint {
            pos,
            rope_pos,
            tokens,
            spans,
            prefix_hash: p_hash,
            recurrent_bytes,
            drafter_ring_bytes: drafter_ring,
            kv_segments,
            from_prefill,
            pinned_anchor,
        });
        if created && let Some(ck_id) = id {
            self.slots[slot].turn_ckpt_ids.push(ck_id);
        }
        Ok(id)
    }

    fn plan_slot_disk_stage(&mut self, slot: usize) {
        let Some(tier) = self.disk.as_mut() else {
            return;
        };
        let Some(s) = self.slots.get(slot) else {
            return;
        };
        if s.failed || !self.policy.enabled {
            tier.drop_stage(slot);
            return;
        }
        let limit = if self.policy.reuse_decode_prefix {
            s.committed_tokens.len().min(s.state.seq_len() as usize)
        } else {
            (s.last_prefill_end as usize)
                .min(s.committed_tokens.len())
                .min(s.state.seq_len() as usize)
        };
        if limit == 0 || limit < tier.min_tokens() as usize {
            tier.drop_stage(slot);
            return;
        }
        let matched = self.ram_pool.matching_positions(
            &s.committed_tokens,
            &s.committed_spans,
            limit as u32,
            self.policy.reuse_decode_prefix,
        );
        let mut cks: Vec<u64> = matched.into_iter().map(|(p, _)| u64::from(p)).collect();
        let staged_matched = tier.staged_positions_matching(
            slot,
            s.state.kv_dtype(),
            &s.committed_tokens,
            &s.committed_spans,
            limit as u32,
            self.policy.reuse_decode_prefix,
        );
        for p in staged_matched {
            cks.push(u64::from(p));
        }
        cks.sort_unstable();
        cks.dedup();
        // If neither RAM nor staging held a checkpoint, still allow staging the live tip.
        if cks.is_empty()
            && limit == s.state.seq_len() as usize
            && !pos_splits_span(limit as u64, &s.committed_spans)
        {
            cks.push(limit as u64);
        }
        if cks.is_empty() {
            return;
        }
        tier.plan_stage(slot, &s.committed_tokens[..limit], &s.committed_spans, &cks);
    }

    /// Saves a mid-decode checkpoint right after `</think>` commits (when `reuse_decode_prefix`
    /// and `thinking_tokens` are active) so thinking tokens stay cached even if downstream
    /// tool-call JSON re-canonicalizes on the next turn.
    fn maybe_save_thinking_checkpoint(
        &mut self,
        slot: usize,
        newly_committed: &[u32],
    ) -> Result<(), CoreError> {
        if !self.policy.enabled || !self.policy.reuse_decode_prefix || newly_committed.is_empty() {
            return Ok(());
        }
        let Some((think_open, think_close)) = self.policy.thinking_tokens else {
            return Ok(());
        };
        let trigger = {
            let s = self
                .slots
                .get_mut(slot)
                .ok_or(CoreError::InvalidSlot(slot))?;
            if s.saved_thinking_ckpt || s.failed {
                false
            } else {
                let mut closed = false;
                for &tok in newly_committed {
                    if !s.saw_thinking {
                        if tok == think_open {
                            s.saw_thinking = true;
                        }
                    } else if tok == think_close {
                        closed = true;
                        break;
                    }
                }
                closed
            }
        };
        if trigger {
            self.capture_checkpoint_for_slot(slot, false, false)?;
            self.slots[slot].saved_thinking_ckpt = true;
        }
        Ok(())
    }

    fn feed_pending(&mut self, slot: usize) -> Result<(), CoreError> {
        self.feed_pending_with_readout(slot, Qwen4ReadoutMode::Argmax)
    }

    fn feed_pending_with_readout(
        &mut self,
        slot: usize,
        readout: Qwen4ReadoutMode,
    ) -> Result<(), CoreError> {
        self.drain_pending_batch_commit()?;
        let ctx_size = self.info.ctx_size;
        let fed_tok = {
            let s = self
                .slots
                .get_mut(slot)
                .ok_or(CoreError::InvalidSlot(slot))?;
            if let Some(d) = &mut s.draft {
                d.drain_pending_commit(self.model.backend())?;
            }
            if let Some(tok) = s.pending.take() {
                let have = u64::from(s.state.seq_len());
                if have >= ctx_size {
                    return Err(CoreError::ContextExceeded {
                        slot,
                        have,
                        add: 1,
                        ctx_size,
                    });
                }
                let res = if let Some(d) = &mut s.draft
                    && d.enabled
                    && let Qwen4DraftKind::Gpu {
                        drafter,
                        ring,
                        taps,
                        ..
                    } = &mut d.kind
                {
                    self.model.decode_step_with_ring_readout(
                        &mut s.state,
                        tok,
                        drafter,
                        ring,
                        taps,
                        readout,
                    )
                } else {
                    self.model
                        .decode_step_with_readout(&mut s.state, tok, readout)
                };
                if let Err(e) = res {
                    s.failed = true;
                    return Err(CoreError::Backend(e.to_string()));
                }
                s.committed_tokens.push(tok);
                Some(tok)
            } else {
                if readout == Qwen4ReadoutMode::TopkStats
                    && s.state.has_logits()
                    && s.state.topk().is_none()
                    && let Err(e) = self.model.compute_topk_stats(&mut s.state)
                {
                    s.failed = true;
                    return Err(CoreError::Backend(e.to_string()));
                }
                None
            }
        };
        if let Some(tok) = fed_tok {
            self.maybe_save_thinking_checkpoint(slot, &[tok])?;
        }
        Ok(())
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), CoreError> {
        self.drain_pending_batch_commit()?;
        if let Some(t) = &mut self.disk {
            t.drop_stage(slot);
            t.clear_staged(slot);
        }
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(CoreError::InvalidSlot(slot))?;
        if let Some(d) = &mut s.draft {
            let _ = d.drain_pending_commit(self.model.backend());
        }
        self.model
            .reset_state(&mut s.state)
            .map_err(|e| CoreError::Backend(e.to_string()))?;
        s.pending = None;
        s.active = false;
        s.prompt_ids.clear();
        s.encoded_media.clear();
        s.pos3d = None;
        s.pos3d_base = 0;
        s.final_rope_pos = 0;
        s.committed_tokens.clear();
        s.committed_spans.clear();
        s.last_prefill_end = 0;
        s.failed = false;
        s.last_used = 0;
        s.last_used_at = None;
        s.active_spans.clear();
        s.anchor_positions.clear();
        s.turn_ckpt_ids.clear();
        s.saw_thinking = false;
        s.saved_thinking_ckpt = false;
        if let Some(d) = &mut s.draft {
            d.on_reset();
        }
        Ok(())
    }

    /// Restores `entry` at checkpoint `pos` from Tier 2 disk into `slot` (skipping `seg-*.bin`
    /// reads when `kv_already_resident` is `true`). Returns `Ok(true)` on verified restore, or
    /// `Ok(false)` on damage/refusal (caller resets slot cleanly).
    #[allow(clippy::too_many_arguments)]
    fn restore_from_disk(
        &mut self,
        slot: usize,
        entry: u64,
        pos: u32,
        prompt: &[u32],
        spans: &[Qwen4ImageSpan],
        anchor_positions: &[u32],
        kv_already_resident: bool,
        tick: u64,
        now: Instant,
    ) -> Result<bool, CoreError> {
        let Some(tier) = self.disk.as_ref() else {
            return Ok(false);
        };
        let model = &self.model;
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(CoreError::InvalidSlot(slot))?;
        if !kv_already_resident && s.failed {
            model
                .reset_state(&mut s.state)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
            s.failed = false;
        }
        let kv_dtype = s.state.kv_dtype();
        let has_gpu_drafter = s.draft.as_ref().is_some_and(Qwen4SlotDraft::is_gpu);
        let mut promoted_segs: Vec<Arc<KvSegEntry>> = Vec::new();
        let mut promoted_exact_segs = !kv_already_resident;
        let mut promoted_rec: Option<Vec<u8>> = None;
        let mut promoted_ring: Option<Vec<u8>> = None;

        let res = tier.restore_with_opts(
            entry,
            u64::from(pos),
            prompt,
            spans,
            kv_already_resident,
            |part| match part {
                Qwen4RestorePart::Seg {
                    start,
                    end,
                    upto,
                    bytes,
                } => {
                    let start_u32 =
                        u32::try_from(start).map_err(|_| "segment start overflow".to_owned())?;
                    let end_u32 =
                        u32::try_from(end).map_err(|_| "segment end overflow".to_owned())?;
                    let upto_u32 = u32::try_from(upto.min(end))
                        .map_err(|_| "segment upto overflow".to_owned())?;
                    model
                        .qsa_kv_segment_from_host_prefix(
                            &mut s.state,
                            start_u32,
                            end_u32,
                            upto_u32,
                            bytes,
                        )
                        .map_err(|e| e.to_string())?;
                    if self.ram_pool.budget_bytes() > 0
                        && end_u32 == upto_u32
                        && (end_u32 as usize) <= prompt.len()
                    {
                        let seg_hash = prefix_digest(kv_dtype, &prompt[..end_u32 as usize], spans);
                        let key = KvSegKey {
                            prefix_hash_at_end: seg_hash,
                            start: start_u32,
                            end: end_u32,
                        };
                        promoted_segs.push(Arc::new(KvSegEntry {
                            key,
                            start: start_u32,
                            end: end_u32,
                            bytes: bytes.to_vec(),
                        }));
                    } else {
                        promoted_exact_segs = false;
                    }
                    Ok(())
                }
                Qwen4RestorePart::Ck {
                    pos: ck_pos,
                    recurrent_bytes,
                    drafter_bytes,
                } => {
                    if has_gpu_drafter && drafter_bytes.is_none() {
                        return Err("disk checkpoint missing drafter ring".to_owned());
                    }
                    model
                        .recurrent_from_host(&mut s.state, ck_pos, recurrent_bytes)
                        .map_err(|e| e.to_string())?;
                    if let Some(d) = &mut s.draft {
                        d.on_begin_reused(prompt.len(), ck_pos, drafter_bytes, false)
                            .map_err(|e| e.to_string())?;
                    }
                    if self.ram_pool.budget_bytes() > 0 {
                        promoted_rec = Some(recurrent_bytes.to_vec());
                        promoted_ring = drafter_bytes.map(<[u8]>::to_vec);
                    }
                    Ok(())
                }
            },
        );
        if res != Qwen4Restored::Ok {
            return Ok(false);
        }

        let restored_spans = spans_upto(spans, u64::from(pos));
        let rope_pos = s.state.rope_pos();
        s.committed_tokens = prompt[..pos as usize].to_vec();
        s.committed_spans = restored_spans.clone();
        s.last_prefill_end = pos;
        s.failed = false;
        s.last_used = tick;
        s.last_used_at = Some(now);
        s.active = true;
        s.prompt_ids = prompt.to_vec();
        s.active_spans = spans.to_vec();
        s.anchor_positions = anchor_positions.to_vec();
        s.saw_thinking = self
            .policy
            .thinking_tokens
            .is_some_and(|(open, _)| prompt.last() == Some(&open));

        if let Some(tier) = &mut self.disk {
            if kv_already_resident {
                tier.prune_staged_above(slot, pos);
            } else {
                tier.clear_staged(slot);
            }
        }

        // Promote restored checkpoint into host-RAM LRU pool so subsequent turns hit RAM directly.
        if promoted_exact_segs
            && let Some(rec) = promoted_rec
            && self.ram_pool.budget_bytes() > 0
        {
            let p_hash = prefix_digest(kv_dtype, &prompt[..pos as usize], &restored_spans);
            let _ = self.ram_pool.insert(NewRamCheckpoint {
                pos,
                rope_pos,
                tokens: prompt[..pos as usize].to_vec(),
                spans: restored_spans,
                prefix_hash: p_hash,
                recurrent_bytes: rec,
                drafter_ring_bytes: promoted_ring,
                kv_segments: promoted_segs,
                from_prefill: !self.policy.reuse_decode_prefix,
                pinned_anchor: anchor_positions.contains(&pos),
            });
        }
        Ok(true)
    }

    fn begin_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        spans: &[Qwen4ImageSpan],
    ) -> Result<usize, CoreError> {
        self.drain_pending_batch_commit()?;
        if let Some(t) = &mut self.disk {
            t.drop_stage(slot);
        }
        let max_ctx = u32::try_from(self.info.ctx_size).unwrap_or(u32::MAX);
        let anchor_positions = self.compute_anchor_positions(prompt, spans);
        let tick = self.next_tick();
        let now = self.now();
        let saw_thinking_prompt = self
            .policy
            .thinking_tokens
            .is_some_and(|(open, _)| prompt.last() == Some(&open));

        {
            let backend = self.model.backend();
            let s = self
                .slots
                .get_mut(slot)
                .ok_or(CoreError::InvalidSlot(slot))?;
            if let Some(d) = &mut s.draft
                && d.drain_pending_commit(backend.as_ref()).is_err()
            {
                s.failed = true;
            }
            s.pending = None;
            s.encoded_media.clear();
            s.pos3d = None;
            s.pos3d_base = 0;
            s.final_rope_pos = 0;
            s.turn_ckpt_ids.clear();
            s.saved_thinking_ckpt = false;
            s.saw_thinking = saw_thinking_prompt;
            s.prompt_ids.clear();
            s.prompt_ids.extend_from_slice(prompt);
            s.active_spans = spans.to_vec();
            s.anchor_positions = anchor_positions.clone();
            s.active = true;
        }

        if !self.policy.enabled || prompt.len() <= 1 {
            self.reset_slot(slot)?;
            let s = self.slot_mut(slot)?;
            s.active = true;
            s.prompt_ids.extend_from_slice(prompt);
            s.active_spans = spans.to_vec();
            s.anchor_positions = anchor_positions;
            s.saw_thinking = saw_thinking_prompt;
            s.last_used = tick;
            s.last_used_at = Some(now);
            if let Some(d) = &mut s.draft {
                d.on_begin(prompt.len());
            }
            return Ok(0);
        }

        let allow_decode = self.policy.reuse_decode_prefix;

        // Candidate 1: Fast Path A — exact in-slot tip continuation (`0 B` copied, `0.00 ms`).
        let in_slot_tip: Option<u32> = {
            let s = &self.slots[slot];
            let tip = s.state.seq_len();
            if !s.failed
                && tip > 0
                && tip <= max_ctx
                && (tip as usize) < prompt.len()
                && (allow_decode || tip <= s.last_prefill_end)
                && s.committed_tokens.len() == tip as usize
                && !pos_splits_span(u64::from(tip), spans)
                && common_prefix_with_spans(&s.committed_tokens, &s.committed_spans, prompt, spans)
                    >= tip as usize
            {
                Some(tip)
            } else {
                None
            }
        };

        // Candidate 2: Tier 1 shared host-RAM LRU checkpoint pool (`0 B` GPU VRAM).
        let ram_cand = self
            .ram_pool
            .best_match(prompt, spans, max_ctx, allow_decode);

        // Candidate 2b: Same-slot disk-staged checkpoint (0 B persistent RAM, 0 B KV copy).
        let staged_cand: Option<u32> = {
            let s = &self.slots[slot];
            if !s.failed && s.state.seq_len() > 0 {
                self.disk.as_ref().and_then(|t| {
                    t.best_staged_match(
                        slot,
                        s.state.kv_dtype(),
                        &s.committed_tokens,
                        &s.committed_spans,
                        prompt,
                        spans,
                        max_ctx,
                        allow_decode,
                    )
                    .filter(|&p| p <= s.state.seq_len())
                })
            } else {
                None
            }
        };

        // Candidate 3: Tier 2 persistent disk prefix cache (`--prefix-cache-disk`).
        let disk_cand = self
            .disk
            .as_ref()
            .and_then(|t| t.best(prompt, spans))
            .filter(|&(_, reach)| reach <= u64::from(max_ctx) && !pos_splits_span(reach, spans))
            .and_then(|(id, reach)| u32::try_from(reach).ok().map(|r| (id, r)));

        let best_local = in_slot_tip
            .unwrap_or(0)
            .max(ram_cand.map_or(0, |(_, p)| p))
            .max(staged_cand.unwrap_or(0));

        // Prefer permanent disk ONLY when strictly longer than every in-slot, staged, and RAM hit.
        if let Some((entry_id, disk_pos)) = disk_cand
            && disk_pos > best_local
        {
            let kv_already_resident = {
                let s = &self.slots[slot];
                !s.failed
                    && s.committed_tokens.len() >= disk_pos as usize
                    && s.state.seq_len() >= disk_pos
                    && common_prefix_with_spans(
                        &s.committed_tokens[..disk_pos as usize],
                        &s.committed_spans,
                        prompt,
                        spans,
                    ) >= disk_pos as usize
            };
            if self.restore_from_disk(
                slot,
                entry_id,
                disk_pos,
                prompt,
                spans,
                &anchor_positions,
                kv_already_resident,
                tick,
                now,
            )? {
                return Ok(disk_pos as usize);
            }
            // Damaged or refused disk entry: record miss, wipe slot cleanly, and fall back to RAM/cold.
            if let Some(t) = self.disk.as_ref() {
                t.record_miss();
            }
            self.reset_slot(slot)?;
            let s = self.slot_mut(slot)?;
            s.active = true;
            s.prompt_ids.extend_from_slice(prompt);
            s.active_spans = spans.to_vec();
            s.anchor_positions = anchor_positions.clone();
            s.saw_thinking = saw_thinking_prompt;
            s.last_used = tick;
            s.last_used_at = Some(now);
            // Fall through to RAM pool if available (in-slot state was wiped by reset_slot).
            if let Some((ck_id, ram_pos)) = ram_cand {
                return self
                    .restore_from_ram_pool(slot, ck_id, ram_pos, prompt, spans, false, tick, now);
            }
            if let Some(d) = &mut self.slots[slot].draft {
                d.on_begin(prompt.len());
            }
            return Ok(0);
        } else if let Some(t) = self.disk.as_ref() {
            t.record_miss();
        }

        // Fast Path A: in-slot exact tip >= best RAM/staged checkpoint (`0 B` copied!).
        if let Some(tip) = in_slot_tip
            && tip >= best_local
        {
            let s = self.slot_mut(slot)?;
            s.state.clear_logits();
            s.last_prefill_end = tip;
            s.last_used = tick;
            s.last_used_at = Some(now);
            if let Some(d) = &mut s.draft {
                d.on_begin_reused(prompt.len(), tip, None, true)?;
            }
            return Ok(tip as usize);
        }

        // Fast Path B (disk-only rewind): reuse resident GPU QSA KV `[0..staged_pos)` and restore
        // ONLY the `Q4CF` recurrent + drafter-ring file from `<root>/.staging-s<slot>/` (`0 B` RAM).
        if let Some(staged_pos) = staged_cand
            && staged_pos >= ram_cand.map_or(0, |(_, p)| p)
            && let Some(raw) = self
                .disk
                .as_ref()
                .and_then(|t| t.read_staged_raw(slot, staged_pos))
            && let Some((rec_bytes, ring_bytes)) = decode_qwen4_ckpt_file(&raw, staged_pos)
        {
            let has_gpu_drafter = self.slots[slot]
                .draft
                .as_ref()
                .is_some_and(Qwen4SlotDraft::is_gpu);
            if !has_gpu_drafter || ring_bytes.is_some() {
                let restore_res = (|| -> Result<(), CoreError> {
                    let s = self
                        .slots
                        .get_mut(slot)
                        .ok_or(CoreError::InvalidSlot(slot))?;
                    self.model
                        .recurrent_from_host(&mut s.state, staged_pos, rec_bytes)
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                    if let Some(d) = &mut s.draft {
                        d.on_begin_reused(prompt.len(), staged_pos, ring_bytes, false)?;
                    }
                    s.committed_tokens = prompt[..staged_pos as usize].to_vec();
                    s.committed_spans = spans_upto(spans, u64::from(staged_pos));
                    s.last_prefill_end = staged_pos;
                    s.failed = false;
                    s.last_used = tick;
                    s.last_used_at = Some(now);
                    Ok(())
                })();
                if let Err(e) = restore_res {
                    let _ = self.reset_slot(slot);
                    return Err(e);
                }
                if let Some(t) = &mut self.disk {
                    t.prune_staged_above(slot, staged_pos);
                }
                return Ok(staged_pos as usize);
            }
        }

        // Fast Path B / C: host-RAM LRU checkpoint pool restore (skipping QSA KV write when the
        // slot ALREADY holds matching KV rows `[0..ram_pos)`!).
        if let Some((ck_id, ram_pos)) = ram_cand {
            let kv_already_resident = {
                let s = &self.slots[slot];
                !s.failed
                    && s.committed_tokens.len() >= ram_pos as usize
                    && s.state.seq_len() >= ram_pos
                    && common_prefix_with_spans(
                        &s.committed_tokens[..ram_pos as usize],
                        &s.committed_spans,
                        prompt,
                        spans,
                    ) >= ram_pos as usize
            };
            return self.restore_from_ram_pool(
                slot,
                ck_id,
                ram_pos,
                prompt,
                spans,
                kv_already_resident,
                tick,
                now,
            );
        }

        // Cold miss: reset slot completely.
        self.reset_slot(slot)?;
        let s = self.slot_mut(slot)?;
        s.active = true;
        s.prompt_ids.extend_from_slice(prompt);
        s.active_spans = spans.to_vec();
        s.anchor_positions = anchor_positions;
        s.saw_thinking = saw_thinking_prompt;
        s.last_used = tick;
        s.last_used_at = Some(now);
        if let Some(d) = &mut s.draft {
            d.on_begin(prompt.len());
        }
        Ok(0)
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_from_ram_pool(
        &mut self,
        slot: usize,
        ck_id: u64,
        pos: u32,
        prompt: &[u32],
        spans: &[Qwen4ImageSpan],
        kv_already_resident: bool,
        tick: u64,
        now: Instant,
    ) -> Result<usize, CoreError> {
        let Some(ck) = self.ram_pool.get(ck_id).cloned() else {
            self.reset_slot(slot)?;
            let s = self.slot_mut(slot)?;
            s.active = true;
            s.prompt_ids.extend_from_slice(prompt);
            s.active_spans = spans.to_vec();
            s.last_used = tick;
            s.last_used_at = Some(now);
            if let Some(d) = &mut s.draft {
                d.on_begin(prompt.len());
            }
            return Ok(0);
        };
        let restore_res = (|| -> Result<(), CoreError> {
            let s = self
                .slots
                .get_mut(slot)
                .ok_or(CoreError::InvalidSlot(slot))?;
            if !kv_already_resident {
                if s.failed {
                    self.model
                        .reset_state(&mut s.state)
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                    s.failed = false;
                }
                for seg in &ck.kv_segments {
                    self.model
                        .qsa_kv_segment_from_host_prefix(
                            &mut s.state,
                            seg.start,
                            seg.end,
                            seg.end.min(pos),
                            &seg.bytes,
                        )
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                }
            }
            self.model
                .recurrent_from_host(&mut s.state, pos, &ck.recurrent_bytes)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
            if let Some(d) = &mut s.draft {
                d.on_begin_reused(prompt.len(), pos, ck.drafter_ring_bytes.as_deref(), false)?;
            }
            s.committed_tokens = prompt[..pos as usize].to_vec();
            s.committed_spans = spans_upto(spans, u64::from(pos));
            s.last_prefill_end = pos;
            s.failed = false;
            s.last_used = tick;
            s.last_used_at = Some(now);
            Ok(())
        })();
        if let Err(e) = restore_res {
            let _ = self.reset_slot(slot);
            return Err(e);
        }
        self.ram_pool.touch(ck_id);
        Ok(pos as usize)
    }
}

fn validate_qwen4_media_items(
    slot: usize,
    items: &[MediaItem],
    max_pos: u64,
    vc: &VisionConfig,
) -> Result<Vec<Qwen4ImageSpan>, CoreError> {
    let mut spans = Vec::with_capacity(items.len());
    let mut prev_end = 0u64;
    for (idx, item) in items.iter().enumerate() {
        let px_count = (item.rows as usize)
            .checked_mul(item.cols as usize)
            .ok_or_else(|| {
                CoreError::Backend(format!("slot {slot}: image[{idx}] pixel count overflow"))
            })?;
        let expected_rgb = px_count.checked_mul(3);
        let expected_rgba = px_count.checked_mul(4);
        if Some(item.pixels.len()) != expected_rgb && Some(item.pixels.len()) != expected_rgba {
            return Err(CoreError::Backend(format!(
                "slot {slot}: unexpected image pixel byte count {} for {}x{}",
                item.pixels.len(),
                item.rows,
                item.cols
            )));
        }
        let n_toks = merged_image_tokens(item.rows, item.cols, vc)
            .map_err(|e| CoreError::Backend(format!("slot {slot}: image[{idx}]: {e}")))?;
        let len = u64::from(n_toks);
        let span_end = item.first_pos.checked_add(len).ok_or_else(|| {
            CoreError::Backend(format!("slot {slot}: image[{idx}] span overflow"))
        })?;
        if item.first_pos < prev_end || span_end > max_pos {
            return Err(CoreError::Backend(format!(
                "slot {slot}: image span {}..{span_end} out of order or exceeds bound {max_pos}",
                item.first_pos
            )));
        }
        prev_end = span_end;
        spans.push(Qwen4ImageSpan {
            first: item.first_pos,
            len,
            hash: Some(item.sha256),
        });
    }
    Ok(spans)
}

/// Safely borrows strictly increasing disjoint slot indices from `slots` with zero `unsafe`.
fn borrow_disjoint_slots<'a>(
    slots: &'a mut [Qwen4Slot],
    sorted_sids: &[usize],
) -> Vec<&'a mut Qwen4Slot> {
    let mut out = Vec::with_capacity(sorted_sids.len());
    let mut rem = slots;
    let mut base = 0usize;
    for &sid in sorted_sids {
        debug_assert!(sid >= base);
        let (_, tail) = rem.split_at_mut(sid - base);
        let (head, rest) = tail.split_at_mut(1);
        out.push(&mut head[0]);
        rem = rest;
        base = sid + 1;
    }
    out
}

impl Drop for Qwen4Core {
    fn drop(&mut self) {
        self.model.backend().flush_pipeline_archive();
    }
}

impl Core for Qwen4Core {
    fn info(&self) -> CoreInfo {
        self.info.clone()
    }

    fn has_drafter(&self) -> bool {
        self.slots.iter().any(|s| s.draft.is_some())
    }

    fn set_draft(&mut self, slot: usize, enable: bool) {
        if let Some(s) = self.slots.get_mut(slot)
            && let Some(d) = &mut s.draft
        {
            d.enabled = enable;
        }
    }

    fn spec_summary(&self, slot: usize) -> Option<String> {
        self.slots
            .get(slot)
            .and_then(|s| s.draft.as_ref())
            .and_then(Qwen4SlotDraft::summary_line)
    }

    fn warm_spec_pipelines(&mut self) -> Result<(), CoreError> {
        for s in &self.slots {
            if let Some(d) = &s.draft
                && let Qwen4DraftKind::Gpu { drafter, .. } = &d.kind
            {
                drafter
                    .warm_decode_pipelines()
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
                break;
            }
        }
        self.model.backend().flush_pipeline_archive();
        Ok(())
    }

    fn begin(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
        self.begin_inner(slot, prompt, &[])
    }

    fn begin_with_media(
        &mut self,
        slot: usize,
        prompt: &[u32],
        items: &[MediaItem],
    ) -> Result<usize, CoreError> {
        if slot >= self.slots.len() {
            return Err(CoreError::InvalidSlot(slot));
        }
        if items.is_empty() {
            return self.begin_inner(slot, prompt, &[]);
        }
        let Some(vc) = self.model.vision_config().cloned() else {
            return Err(CoreError::MediaUnsupported {
                slot,
                count: items.len(),
            });
        };
        let max_pos = (prompt.len() as u64).min(self.info.ctx_size);
        let spans = validate_qwen4_media_items(slot, items, max_pos, &vc)?;
        let reused = self.begin_inner(slot, prompt, &spans)?;
        if let Err(e) = self.media(slot, items) {
            let _ = self.reset_slot(slot);
            return Err(e);
        }
        Ok(reused)
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], last: bool) -> Result<(), CoreError> {
        self.drain_pending_batch_commit()?;
        if ids.is_empty() {
            if last && let Some(s) = self.slots.get_mut(slot) {
                s.encoded_media.clear();
                s.pos3d = None;
                s.pos3d_base = 0;
                s.prompt_ids.clear();
            }
            return Ok(());
        }
        let ctx_size = self.info.ctx_size;
        {
            let s = self.slots.get(slot).ok_or(CoreError::InvalidSlot(slot))?;
            let have = u64::from(s.state.seq_len());
            let add = ids.len() as u64;
            if have.saturating_add(add) > ctx_size {
                return Err(CoreError::ContextExceeded {
                    slot,
                    have,
                    add,
                    ctx_size,
                });
            }
        }

        let grid = if self.policy.enabled {
            self.policy.grid
        } else {
            0
        };
        let mut rest = ids;
        while !rest.is_empty() {
            let (piece_len, is_anchor_end, piece_spans) = {
                let s = &self.slots[slot];
                let pos = s.state.seq_len();
                let mut step = if grid > 0 {
                    (grid - pos % grid) as usize
                } else {
                    rest.len()
                };
                for &ap in &s.anchor_positions {
                    if ap > pos {
                        step = step.min((ap - pos) as usize);
                        break;
                    }
                }
                step = step.min(rest.len());
                // Never split a prefill piece strictly inside an image span.
                let cand_end = u64::from(pos) + step as u64;
                if let Some(sp) = s
                    .active_spans
                    .iter()
                    .find(|sp| sp.first < cand_end && cand_end < sp.first + sp.len)
                {
                    let span_end = sp.first + sp.len;
                    let advance = (span_end - u64::from(pos)) as usize;
                    step = advance.min(rest.len());
                }
                let piece_start = u64::from(pos);
                let piece_end = piece_start + step as u64;
                let p_spans: Vec<Qwen4ImageSpan> = s
                    .active_spans
                    .iter()
                    .filter(|sp| sp.first >= piece_start && sp.first + sp.len <= piece_end)
                    .cloned()
                    .collect();
                let is_anchor = s
                    .anchor_positions
                    .contains(&(pos.saturating_add(step as u32)));
                (step, is_anchor, p_spans)
            };

            let (piece, tail) = rest.split_at(piece_len);
            let final_piece = tail.is_empty();
            let piece_last = last && final_piece;

            let run_res = {
                let s = &mut self.slots[slot];
                if let Some(ref pos3d_all) = s.pos3d {
                    let p0 = (s.state.seq_len().saturating_sub(s.pos3d_base)) as usize;
                    let p1 = p0 + piece.len();
                    if p1 > pos3d_all.len() {
                        Err(CoreError::Backend(format!(
                            "slot {slot}: multimodal prefill range {p0}..{p1} exceeds suffix pos3d len {}",
                            pos3d_all.len()
                        )))
                    } else {
                        let chunk_pos3d = &pos3d_all[p0..p1];
                        let next_rope = if p1 < pos3d_all.len() {
                            pos3d_all[p1][0]
                        } else {
                            s.final_rope_pos
                        };
                        let abs_placements: Vec<(u32, &EncodedImage<MetalBackend>)> =
                            s.encoded_media.iter().map(|(fp, img)| (*fp, img)).collect();
                        if let Some(d) = &mut s.draft
                            && d.enabled
                            && let Qwen4DraftKind::Gpu {
                                drafter,
                                ring,
                                taps,
                                ..
                            } = &mut d.kind
                        {
                            self.model
                                .prefill_slice_with_pos3d_and_ring(
                                    &mut s.state,
                                    piece,
                                    chunk_pos3d,
                                    next_rope,
                                    &abs_placements,
                                    piece_last,
                                    drafter,
                                    ring,
                                    taps,
                                )
                                .map_err(|e| CoreError::Backend(e.to_string()))
                        } else {
                            self.model
                                .prefill_slice_with_pos3d(
                                    &mut s.state,
                                    piece,
                                    chunk_pos3d,
                                    next_rope,
                                    &abs_placements,
                                    piece_last,
                                )
                                .map_err(|e| CoreError::Backend(e.to_string()))
                        }
                    }
                } else if let Some(d) = &mut s.draft
                    && d.enabled
                    && let Qwen4DraftKind::Gpu {
                        drafter,
                        ring,
                        taps,
                        ..
                    } = &mut d.kind
                {
                    self.model
                        .prefill_with_ring(&mut s.state, piece, piece_last, drafter, ring, taps)
                        .map_err(|e| CoreError::Backend(e.to_string()))
                } else {
                    self.model
                        .prefill_slice(&mut s.state, piece, piece_last)
                        .map_err(|e| CoreError::Backend(e.to_string()))
                }
            };
            if let Err(e) = run_res {
                self.slots[slot].failed = true;
                return Err(e);
            }

            let new_pos = {
                let s = &mut self.slots[slot];
                s.committed_tokens.extend_from_slice(piece);
                for sp in piece_spans {
                    if !s.committed_spans.contains(&sp) {
                        s.committed_spans.push(sp);
                    }
                }
                let np = s.state.seq_len();
                s.last_prefill_end = np;
                np
            };

            let on_grid = grid > 0 && new_pos.is_multiple_of(grid);
            if self.policy.enabled && (is_anchor_end || on_grid || piece_last) {
                self.capture_checkpoint_for_slot(slot, true, is_anchor_end)?;
            }
            if piece_last {
                self.plan_slot_disk_stage(slot);
            }
            rest = tail;
        }

        if last {
            let s = &mut self.slots[slot];
            s.encoded_media.clear();
            s.pos3d = None;
            s.pos3d_base = 0;
            s.prompt_ids.clear();
        }
        Ok(())
    }

    fn decode(&mut self, slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
        match step {
            Step::Force(ids) => {
                let mut run = Vec::with_capacity(ids.len());
                for &id in ids {
                    if id >= self.info.vocab_rows {
                        return Err(CoreError::Backend(format!(
                            "forced id {id} is outside the head's {} rows",
                            self.info.vocab_rows
                        )));
                    }
                    self.feed_pending(slot)?;
                    self.slot_mut(slot)?.pending = Some(id);
                    run.push(id);
                }
                Ok(run)
            }
            Step::Choose {
                chooser,
                prior,
                pos,
            } => {
                let readout = readout_for_chooser(chooser);
                self.feed_pending_with_readout(slot, readout)?;
                let s = self.slots.get(slot).ok_or(CoreError::InvalidSlot(slot))?;
                if !s.state.has_logits() {
                    return Err(CoreError::NoLogits(slot));
                }
                let row = Qwen4Row::new(&self.model, &s.state, &self.logits_scratch);
                let tok = chooser.choose(pos, prior, &row)?;
                drop(row);
                self.slot_mut(slot)?.pending = Some(tok);
                Ok(vec![tok])
            }
        }
    }

    fn decode_walk(&mut self, slot: usize, step: WalkStep<'_>) -> Result<WalkOutcome, CoreError> {
        self.drain_pending_batch_commit()?;
        let ctx_size = self.info.ctx_size;
        let vocab_rows = self.info.vocab_rows;

        let readout = readout_for_chooser(step.chooser);
        let armed = {
            let s = self.slots.get(slot).ok_or(CoreError::InvalidSlot(slot))?;
            s.draft.as_ref().is_some_and(|d| d.enabled) && step.draft
        };
        if !armed {
            self.feed_pending_with_readout(slot, readout)?;
            let s = self.slots.get(slot).ok_or(CoreError::InvalidSlot(slot))?;
            if !s.state.has_logits() {
                return Err(CoreError::NoLogits(slot));
            }
            let row = Qwen4Row::new(&self.model, &s.state, &self.logits_scratch);
            let (tok, lp) = step
                .chooser
                .choose_with_logprob(step.pos, step.prior, &row)?;
            drop(row);
            let _ = step.walk.decided_with_logprob(tok, lp);
            self.slot_mut(slot)?.pending = Some(tok);
            return Ok(WalkOutcome {
                run: vec![tok],
                spec: SpecStep::default(),
            });
        }

        let mut prior_ext: Vec<u32> = step.prior.to_vec();
        let mut next_pos: u64 = step.pos;
        let mut delivered: Vec<u32> = Vec::new();

        // 1. Obtain the root token `r`: either already decided (`pending`), or chosen now from
        //    the current post-prefill logits row and delivered immediately to `walk.decided`.
        let root = {
            let s = self
                .slots
                .get_mut(slot)
                .ok_or(CoreError::InvalidSlot(slot))?;
            match s.pending.take() {
                Some(r) => r,
                None => {
                    if let Some(d) = &mut s.draft {
                        d.drain_pending_commit(self.model.backend())?;
                    }
                    if !s.state.has_logits() {
                        return Err(CoreError::NoLogits(slot));
                    }
                    if readout == Qwen4ReadoutMode::TopkStats
                        && s.state.topk().is_none()
                        && let Err(e) = self.model.compute_topk_stats(&mut s.state)
                    {
                        s.failed = true;
                        return Err(CoreError::Backend(e.to_string()));
                    }
                    let row = Qwen4Row::new(&self.model, &s.state, &self.logits_scratch);
                    let (r, lp) = step
                        .chooser
                        .choose_with_logprob(next_pos, &prior_ext, &row)?;
                    drop(row);
                    let wn = step.walk.decided_with_logprob(r, lp);
                    delivered.push(r);
                    prior_ext.push(r);
                    next_pos += 1;
                    if wn == WalkNext::Stop {
                        s.pending = Some(r);
                        return Ok(WalkOutcome {
                            run: delivered,
                            spec: SpecStep::default(),
                        });
                    }
                    r
                }
            }
        };

        let s = self
            .slots
            .get_mut(slot)
            .ok_or(CoreError::InvalidSlot(slot))?;
        let have = s.state.pos();
        if u64::from(have) + 1 > ctx_size {
            s.pending = Some(root);
            return Err(CoreError::ContextExceeded {
                slot,
                have: u64::from(have),
                add: 1,
                ctx_size,
            });
        }

        let rem_budget = step.walk.remaining_budget();
        if rem_budget == 0 {
            s.pending = Some(root);
            return Ok(WalkOutcome {
                run: delivered,
                spec: SpecStep::default(),
            });
        }

        let d = s.draft.as_mut().expect("checked armed");

        if qwen4_tree_verify_enabled()
            && matches!(d.kind, Qwen4DraftKind::Gpu { .. })
            && !s.state.has_3d_indexer_tail()
        {
            let ctx_rem = (ctx_size - u64::from(have)) as usize;
            let kv_is_q8 = s.state.kv_dtype() == Qwen4KvDtype::Q8;
            let vcap = qwen4_tree_vcap_override().unwrap_or_else(|| {
                dflash::tree::solo_vcap_at(MAX_VERIFY_TREE_ROWS, u64::from(have), kv_is_q8, false)
            });
            let max_rows = vcap.min(ctx_rem);
            let max_depth = (rem_budget as usize)
                .saturating_sub(1)
                .min(max_rows.saturating_sub(1));

            if max_rows < 2 || max_depth == 0 {
                d.drain_pending_commit(self.model.backend())?;
                let res = match &mut d.kind {
                    Qwen4DraftKind::Gpu {
                        drafter,
                        ring,
                        taps,
                        ..
                    } => self.model.decode_step_with_ring_readout(
                        &mut s.state,
                        root,
                        drafter,
                        ring,
                        taps,
                        readout,
                    ),
                    Qwen4DraftKind::Host { .. } => unreachable!(),
                };
                if let Err(e) = res {
                    s.failed = true;
                    return Err(CoreError::Backend(e.to_string()));
                }
                s.committed_tokens.push(root);
                let row = Qwen4Row::new(&self.model, &s.state, &self.logits_scratch);
                let (tok, lp) = step
                    .chooser
                    .choose_with_logprob(next_pos, &prior_ext, &row)?;
                drop(row);
                let _ = step.walk.decided_with_logprob(tok, lp);
                delivered.push(tok);
                s.pending = Some(tok);
                d.stats.plain_ticks = d.stats.plain_ticks.saturating_add(1);
                self.maybe_save_thinking_checkpoint(slot, &[root])?;
                return Ok(WalkOutcome {
                    run: delivered,
                    spec: SpecStep {
                        plain_ticks: 1,
                        ..SpecStep::default()
                    },
                });
            }

            let mut uniforms = [0.0_f64; 16];
            let (sampling_mode, walk_mode) =
                build_tree_sampling(step.chooser, &prior_ext, next_pos, max_depth, &mut uniforms);

            let prev_commit = d.pending_commit.take();
            let lat = {
                let Qwen4DraftKind::Gpu {
                    drafter,
                    ring,
                    bufs,
                    ..
                } = &mut d.kind
                else {
                    unreachable!()
                };
                let draft_m = max_depth
                    .min(drafter.cfg.block_size.saturating_sub(1))
                    .min(bufs.max_m);
                let target = Qwen4DraftTarget::from_drafter_cfg(&self.model, &drafter.cfg);
                let (lat, wall_s, prev_res) = drafter
                    .draft_lattice_into_after(
                        &target,
                        ring,
                        bufs,
                        root,
                        u64::from(have),
                        draft_m,
                        prev_commit,
                    )
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
                prev_res.map_err(|e| CoreError::Backend(e.to_string()))?;
                d.cost_model.record_draft(wall_s * 1000.0);
                lat
            };

            let tree_cost = d.cost_model.tree_cost_at(true, u64::from(have));
            let draft_tree = build_tree(
                root,
                Some(&lat),
                None,
                max_rows,
                max_depth,
                &sampling_mode,
                &d.accept_model,
                tree_cost,
                vocab_rows,
            );

            if draft_tree.ids.len() <= 1 {
                let res = match &mut d.kind {
                    Qwen4DraftKind::Gpu {
                        drafter,
                        ring,
                        taps,
                        ..
                    } => self.model.decode_step_with_ring_readout(
                        &mut s.state,
                        root,
                        drafter,
                        ring,
                        taps,
                        readout,
                    ),
                    Qwen4DraftKind::Host { .. } => unreachable!(),
                };
                if let Err(e) = res {
                    s.failed = true;
                    return Err(CoreError::Backend(e.to_string()));
                }
                s.committed_tokens.push(root);
                let row = Qwen4Row::new(&self.model, &s.state, &self.logits_scratch);
                let (tok, lp) = step
                    .chooser
                    .choose_with_logprob(next_pos, &prior_ext, &row)?;
                drop(row);
                let _ = step.walk.decided_with_logprob(tok, lp);
                delivered.push(tok);
                s.pending = Some(tok);
                d.stats.plain_ticks = d.stats.plain_ticks.saturating_add(1);
                self.maybe_save_thinking_checkpoint(slot, &[root])?;
                return Ok(WalkOutcome {
                    run: delivered,
                    spec: SpecStep {
                        plain_ticks: 1,
                        ..SpecStep::default()
                    },
                });
            }

            let tree_spec = Qwen4TreeSpec::from_parents(&draft_tree.parents)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
            let verify = match &mut d.kind {
                Qwen4DraftKind::Gpu { taps, .. } => self.model.verify_tree_into_with_readout(
                    &mut s.state,
                    &mut d.snap,
                    &draft_tree.ids,
                    &tree_spec,
                    Some(taps),
                    readout,
                ),
                Qwen4DraftKind::Host { .. } => unreachable!(),
            };
            let verify = match verify {
                Ok(v) => v,
                Err(e) => {
                    s.failed = true;
                    return Err(CoreError::Backend(e.to_string()));
                }
            };

            let mut accepted: u64 = 0;
            let mut accepted_path: Vec<u32> = Vec::with_capacity(draft_tree.ids.len());
            let mut cur_row: usize = 0;
            let next_pending: u32;

            if walk_mode == WalkSamplingMode::Lossless
                && let Some(sampler) = step.chooser.draft_hint()
            {
                'bv_outer: loop {
                    let mut chain_parents: Vec<usize> = Vec::with_capacity(draft_tree.ids.len());
                    let mut chain_nodes: Vec<usize> = Vec::with_capacity(draft_tree.ids.len());
                    let mut walk_row = cur_row;
                    while let Some(&primary_child) = draft_tree.children_of[walk_row].first() {
                        chain_parents.push(walk_row);
                        chain_nodes.push(primary_child);
                        walk_row = primary_child;
                    }

                    if chain_nodes.is_empty() {
                        accepted_path.push(cur_row as u32);
                        let row = Qwen4VerifyRow::new(
                            &self.model,
                            &verify,
                            cur_row as u32,
                            &self.logits_scratch,
                        );
                        let (chosen, lp) =
                            match step.chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
                                Ok(v) => v,
                                Err(e) => {
                                    s.failed = true;
                                    return Err(e);
                                }
                            };
                        let _ = step.walk.decided_with_logprob(chosen, lp);
                        delivered.push(chosen);
                        next_pending = chosen;
                        break 'bv_outer;
                    }

                    let gamma = chain_nodes.len();
                    let mut target_ps: Vec<Vec<(u32, f64)>> = Vec::with_capacity(gamma);
                    let mut chain_prior = prior_ext.clone();
                    for (idx, &parent_row) in chain_parents.iter().enumerate() {
                        let row = Qwen4VerifyRow::new(
                            &self.model,
                            &verify,
                            parent_row as u32,
                            &self.logits_scratch,
                        );
                        let dist = if let Some(pairs) = row.topk()
                            && let Some(d_topk) = sampler.try_dist_from_topk_with_stats(
                                &chain_prior,
                                pairs,
                                row.topk_stats(),
                            ) {
                            d_topk
                        } else {
                            let logits = match row.logits() {
                                Ok(l) => l,
                                Err(e) => {
                                    s.failed = true;
                                    return Err(e);
                                }
                            };
                            sampler.dist_from_logits(&chain_prior, logits)
                        };
                        target_ps.push(dist);
                        chain_prior.push(draft_tree.ids[chain_nodes[idx]]);
                    }

                    let draft_ids: Vec<u32> =
                        chain_nodes.iter().map(|&c| draft_tree.ids[c]).collect();
                    let proposal_qs: Vec<&[(u32, f64)]> = chain_nodes
                        .iter()
                        .map(|&c| draft_tree.proposal_q[c].as_slice())
                        .collect();
                    let target_slices: Vec<&[(u32, f64)]> =
                        target_ps.iter().map(Vec::as_slice).collect();

                    let (tau, residual_opt) = match sampler.verify_lossless_block(
                        next_pos,
                        &draft_ids,
                        &proposal_qs,
                        &target_slices,
                    ) {
                        BlockVerifyResult::AcceptAll => (gamma, None),
                        BlockVerifyResult::AcceptPrefix {
                            accepted: t,
                            residual,
                        } => (t, Some(residual)),
                    };

                    accepted_path.push(cur_row as u32);
                    for (idx, &c) in chain_nodes[..tau].iter().enumerate() {
                        let tok = draft_tree.ids[c];
                        let parent_row = chain_parents[idx] as u32;
                        let row = Qwen4VerifyRow::new(
                            &self.model,
                            &verify,
                            parent_row,
                            &self.logits_scratch,
                        );
                        let lp = match step.chooser.logprob_for_token(tok, &row) {
                            Ok(v) => v,
                            Err(e) => {
                                s.failed = true;
                                return Err(e);
                            }
                        };
                        let wn = step.walk.decided_with_logprob(tok, lp);
                        delivered.push(tok);
                        prior_ext.push(tok);
                        next_pos += 1;
                        accepted += 1;
                        let rp = draft_tree.raw_prob[c];
                        if rp > 0.0 {
                            let slot_d = (draft_tree.depth[c] as usize).saturating_sub(1);
                            d.accept_model.observe_lossless(rp, slot_d, true);
                        }
                        if wn == WalkNext::Stop {
                            next_pending = tok;
                            break 'bv_outer;
                        }
                        accepted_path.push(c as u32);
                    }

                    if tau == gamma {
                        let row = Qwen4VerifyRow::new(
                            &self.model,
                            &verify,
                            walk_row as u32,
                            &self.logits_scratch,
                        );
                        let (bonus, lp) =
                            match step.chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
                                Ok(v) => v,
                                Err(e) => {
                                    s.failed = true;
                                    return Err(e);
                                }
                            };
                        let _ = step.walk.decided_with_logprob(bonus, lp);
                        delivered.push(bonus);
                        next_pending = bonus;
                        break 'bv_outer;
                    }

                    let reject_parent = chain_parents[tau];
                    let rejected_c = chain_nodes[tau];
                    let rp_rej = draft_tree.raw_prob[rejected_c];
                    if rp_rej > 0.0 {
                        let slot_d = (draft_tree.depth[rejected_c] as usize).saturating_sub(1);
                        d.accept_model.observe_lossless(rp_rej, slot_d, false);
                    }

                    let residual = residual_opt.expect("AcceptPrefix carries residual");
                    let siblings = &draft_tree.children_of[reject_parent][1..];
                    if siblings.is_empty() {
                        let rec = sampler.sample_from_dist(next_pos, &residual);
                        let row = Qwen4VerifyRow::new(
                            &self.model,
                            &verify,
                            reject_parent as u32,
                            &self.logits_scratch,
                        );
                        let lp = match step.chooser.logprob_for_token(rec, &row) {
                            Ok(v) => v,
                            Err(e) => {
                                s.failed = true;
                                return Err(e);
                            }
                        };
                        let _ = step.walk.decided_with_logprob(rec, lp);
                        delivered.push(rec);
                        next_pending = rec;
                        break 'bv_outer;
                    }

                    let sib_proposals: Vec<(u32, &[(u32, f64)])> = siblings
                        .iter()
                        .map(|&s_idx| {
                            (
                                draft_tree.ids[s_idx],
                                draft_tree.proposal_q[s_idx].as_slice(),
                            )
                        })
                        .collect();
                    let (matched_sib_idx, tok) =
                        sampler.verify_lossless_children(next_pos, &residual, &sib_proposals);

                    let row = Qwen4VerifyRow::new(
                        &self.model,
                        &verify,
                        reject_parent as u32,
                        &self.logits_scratch,
                    );
                    let lp = match step.chooser.logprob_for_token(tok, &row) {
                        Ok(v) => v,
                        Err(e) => {
                            s.failed = true;
                            return Err(e);
                        }
                    };
                    let wn = step.walk.decided_with_logprob(tok, lp);
                    delivered.push(tok);
                    prior_ext.push(tok);
                    next_pos += 1;

                    if let Some(sib_pos) = matched_sib_idx {
                        let sib_row = siblings[sib_pos];
                        accepted += 1;
                        if wn == WalkNext::Stop {
                            next_pending = tok;
                            break 'bv_outer;
                        }
                        cur_row = sib_row;
                    } else {
                        next_pending = tok;
                        break 'bv_outer;
                    }
                }
            } else {
                loop {
                    accepted_path.push(cur_row as u32);
                    let row = Qwen4VerifyRow::new(
                        &self.model,
                        &verify,
                        cur_row as u32,
                        &self.logits_scratch,
                    );
                    let children = &draft_tree.children_of[cur_row];

                    let (tok, lp) =
                        match step.chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
                            Ok(v) => v,
                            Err(e) => {
                                s.failed = true;
                                return Err(e);
                            }
                        };
                    let matched_child =
                        children.iter().copied().find(|&c| draft_tree.ids[c] == tok);

                    let wn = step.walk.decided_with_logprob(tok, lp);
                    delivered.push(tok);
                    prior_ext.push(tok);
                    next_pos += 1;

                    if children.is_empty() {
                        next_pending = tok;
                        break;
                    }

                    for &c in children {
                        let hit = matched_child == Some(c);
                        let slot_d = (draft_tree.depth[c] as usize).saturating_sub(1);
                        let rp = draft_tree.raw_prob[c];
                        if rp > 0.0 {
                            match walk_mode {
                                WalkSamplingMode::CoupledSampled => {
                                    d.accept_model.observe_sampled(rp, slot_d, hit);
                                }
                                WalkSamplingMode::Greedy => {
                                    d.accept_model.observe_greedy(rp, slot_d, hit);
                                }
                                WalkSamplingMode::Lossless => unreachable!("handled above"),
                            }
                        }
                    }

                    if let Some(child_row) = matched_child {
                        accepted += 1;
                        if wn == WalkNext::Stop {
                            next_pending = tok;
                            break;
                        }
                        cur_row = child_row;
                    } else {
                        next_pending = tok;
                        break;
                    }
                }
            }

            let accepted_tokens: Vec<u32> = accepted_path
                .iter()
                .map(|&idx| draft_tree.ids[idx as usize])
                .collect();
            let commit_res = match &mut d.kind {
                Qwen4DraftKind::Gpu {
                    drafter,
                    ring,
                    taps,
                    ..
                } => self
                    .model
                    .commit_accepted_path_with_ring_async(
                        &mut s.state,
                        &d.snap,
                        have,
                        &accepted_path,
                        &accepted_tokens,
                        drafter,
                        ring,
                        taps,
                    )
                    .map(|ticket| {
                        d.pending_commit = ticket;
                    }),
                Qwen4DraftKind::Host { .. } => unreachable!(),
            };
            if let Err(e) = commit_res {
                s.failed = true;
                return Err(CoreError::Backend(e.to_string()));
            }

            s.committed_tokens.extend_from_slice(&accepted_tokens);
            s.pending = Some(next_pending);
            let drafted_u64 = (draft_tree.ids.len() - 1) as u64;
            d.stats.rounds = d.stats.rounds.saturating_add(1);
            d.stats.drafted = d.stats.drafted.saturating_add(drafted_u64);
            d.stats.accepted = d.stats.accepted.saturating_add(accepted);
            if !draft_tree.is_chain() {
                d.stats.branched_rounds = d.stats.branched_rounds.saturating_add(1);
            }
            self.maybe_save_thinking_checkpoint(slot, &accepted_tokens)?;

            return Ok(WalkOutcome {
                run: delivered,
                spec: SpecStep {
                    rounds: 1,
                    drafted: drafted_u64,
                    accepted,
                    plain_ticks: 0,
                },
            });
        }

        let ctx_room_for_drafts = (ctx_size - u64::from(have) - 1) as usize;
        let budget_for_drafts = (rem_budget as usize).saturating_sub(1);
        let max_m = d
            .max_draft()
            .min(ctx_room_for_drafts)
            .min(budget_for_drafts);

        // 2. Propose `1..=max_m` draft tokens (or fall back to a plain 1-token feed if `max_m == 0`).
        //    When a prior round's async `commit_accepted_with_ring_async` is still in flight,
        //    `draft_chain_into_after` submits this draft batch BEFORE waiting on `prev_commit`,
        //    removing the inter-round CPU-GPU bubble.
        let mut drafts: Vec<u32> = if max_m == 0 {
            d.drain_pending_commit(self.model.backend())?;
            Vec::new()
        } else {
            let prev_commit = d.pending_commit.take();
            match &mut d.kind {
                Qwen4DraftKind::Gpu {
                    drafter,
                    ring,
                    bufs,
                    ..
                } => {
                    let target = Qwen4DraftTarget::from_drafter_cfg(&self.model, &drafter.cfg);
                    let (toks, _wall, prev_res) = drafter
                        .draft_chain_into_after(
                            &target,
                            ring,
                            bufs,
                            root,
                            u64::from(have),
                            max_m,
                            prev_commit,
                        )
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                    prev_res.map_err(|e| CoreError::Backend(e.to_string()))?;
                    toks
                }
                Qwen4DraftKind::Host { source } => {
                    if let Some(ticket) = prev_commit {
                        gpu_rt::Backend::wait(self.model.backend().as_ref(), ticket)
                            .map_err(|e| CoreError::Backend(e.to_string()))?;
                    }
                    source.propose(root, u64::from(have), max_m)
                }
            }
        };
        // Truncate before any invalid token ID (protects against adversarial host draft sources).
        if let Some(bad_idx) = drafts.iter().position(|&t| t >= vocab_rows) {
            drafts.truncate(bad_idx);
        }
        drafts.truncate(max_m);

        if drafts.is_empty() {
            // Plain 1-token feed of `root` (keeping GPU drafter ring up to date).
            let res = match &mut d.kind {
                Qwen4DraftKind::Gpu {
                    drafter,
                    ring,
                    taps,
                    ..
                } => self.model.decode_step_with_ring_readout(
                    &mut s.state,
                    root,
                    drafter,
                    ring,
                    taps,
                    readout,
                ),
                Qwen4DraftKind::Host { .. } => {
                    self.model
                        .decode_step_with_readout(&mut s.state, root, readout)
                }
            };
            if let Err(e) = res {
                s.failed = true;
                return Err(CoreError::Backend(e.to_string()));
            }
            s.committed_tokens.push(root);
            let row = Qwen4Row::new(&self.model, &s.state, &self.logits_scratch);
            let (tok, lp) = step
                .chooser
                .choose_with_logprob(next_pos, &prior_ext, &row)?;
            drop(row);
            let _ = step.walk.decided_with_logprob(tok, lp);
            delivered.push(tok);
            s.pending = Some(tok);
            d.stats.plain_ticks = d.stats.plain_ticks.saturating_add(1);
            self.maybe_save_thinking_checkpoint(slot, &[root])?;
            return Ok(WalkOutcome {
                run: delivered,
                spec: SpecStep {
                    plain_ticks: 1,
                    ..SpecStep::default()
                },
            });
        }

        // 3. Multi-token tentative verify of `[root, d_1..=d_m]` with recurrent snapshot + taps.
        let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
        verify_tokens.push(root);
        verify_tokens.extend_from_slice(&drafts);

        let verify = match &mut d.kind {
            Qwen4DraftKind::Gpu { taps, .. } => self.model.verify_chain_into_with_readout(
                &mut s.state,
                &mut d.snap,
                &verify_tokens,
                Some(taps),
                readout,
            ),
            Qwen4DraftKind::Host { .. } => self.model.verify_chain_into_with_readout(
                &mut s.state,
                &mut d.snap,
                &verify_tokens,
                None,
                readout,
            ),
        };
        let verify = match verify {
            Ok(v) => v,
            Err(e) => {
                s.failed = true;
                return Err(CoreError::Backend(e.to_string()));
            }
        };

        // 4. Sequential lossless acceptance walk: `chooser` + `walk.decided` in strict position order.
        let mut accepted: usize = 0;
        let mut keep: usize = 1;
        let mut last_decided: u32 = root;
        let mut early_stop = false;

        for (j, &draft_tok) in drafts.iter().enumerate() {
            let row = Qwen4VerifyRow::new(&self.model, &verify, j as u32, &self.logits_scratch);
            let (chosen, lp) = match step.chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
                Ok(v) => v,
                Err(e) => {
                    s.failed = true;
                    return Err(e);
                }
            };
            let wn = step.walk.decided_with_logprob(chosen, lp);
            delivered.push(chosen);
            prior_ext.push(chosen);
            next_pos += 1;
            last_decided = chosen;

            if chosen == draft_tok {
                accepted += 1;
                if wn == WalkNext::Stop {
                    keep = 1 + j;
                    early_stop = true;
                    break;
                }
            } else {
                keep = 1 + j;
                early_stop = true;
                break;
            }
        }

        if !early_stop {
            // Every draft token matched and `walk` remained `Free`: choose the bonus token from
            // `row[drafts.len()]` and commit ALL verified tokens with zero rollback!
            let row = Qwen4VerifyRow::new(
                &self.model,
                &verify,
                drafts.len() as u32,
                &self.logits_scratch,
            );
            let (bonus, lp) = match step.chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
                Ok(v) => v,
                Err(e) => {
                    s.failed = true;
                    return Err(e);
                }
            };
            let _ = step.walk.decided_with_logprob(bonus, lp);
            delivered.push(bonus);
            last_decided = bonus;
            keep = verify_tokens.len();
        }

        // 5. Commit accepted prefix (zero-matmul recurrent-only replay on partial accept; zero
        //    rollback on full accept) fused with GPU drafter ring append in one command buffer.
        //    For GPU DFlash2, submit asynchronously so the next round's `draft_chain_into_after`
        //    overlaps CPU draft encoding and GPU commit execution with zero CPU-GPU bubble!
        let commit_res = match &mut d.kind {
            Qwen4DraftKind::Gpu {
                drafter,
                ring,
                taps,
                ..
            } => self
                .model
                .commit_accepted_with_ring_async(
                    &mut s.state,
                    &d.snap,
                    have,
                    &verify_tokens[..keep],
                    drafter,
                    ring,
                    taps,
                )
                .map(|ticket| {
                    d.pending_commit = ticket;
                }),
            Qwen4DraftKind::Host { .. } => {
                self.model
                    .commit_accepted(&mut s.state, &d.snap, have, &verify_tokens[..keep])
            }
        };
        if let Err(e) = commit_res {
            s.failed = true;
            return Err(CoreError::Backend(e.to_string()));
        }

        s.committed_tokens.extend_from_slice(&verify_tokens[..keep]);
        s.pending = Some(last_decided);
        let drafted_u64 = drafts.len() as u64;
        let accepted_u64 = accepted as u64;
        d.stats.rounds = d.stats.rounds.saturating_add(1);
        d.stats.drafted = d.stats.drafted.saturating_add(drafted_u64);
        d.stats.accepted = d.stats.accepted.saturating_add(accepted_u64);
        self.maybe_save_thinking_checkpoint(slot, &verify_tokens[..keep])?;

        Ok(WalkOutcome {
            run: delivered,
            spec: SpecStep {
                rounds: 1,
                drafted: drafted_u64,
                accepted: accepted_u64,
                plain_ticks: 0,
            },
        })
    }

    fn supports_pair_walk(&self) -> bool {
        true
    }

    fn decode_walk_pair(
        &mut self,
        slot_a: usize,
        step_a: WalkStep<'_>,
        slot_b: usize,
        step_b: WalkStep<'_>,
    ) -> (
        Result<WalkOutcome, CoreError>,
        Result<WalkOutcome, CoreError>,
    ) {
        let sa = WalkStep {
            chooser: step_a.chooser,
            prior: step_a.prior,
            pos: step_a.pos,
            draft: step_a.draft,
            walk: &mut *step_a.walk,
        };
        let sb = WalkStep {
            chooser: step_b.chooser,
            prior: step_b.prior,
            pos: step_b.pos,
            draft: step_b.draft,
            walk: &mut *step_b.walk,
        };
        let mut outs = self.decode_walk_batch(vec![(slot_a, sa), (slot_b, sb)]);
        let rb = outs.pop().expect("len 2");
        let ra = outs.pop().expect("len 2");
        (ra, rb)
    }

    fn decode_walk_batch(
        &mut self,
        slots: Vec<(usize, WalkStep<'_>)>,
    ) -> Vec<Result<WalkOutcome, CoreError>> {
        let n = slots.len();
        if n <= 1 {
            return slots
                .into_iter()
                .map(|(s, st)| self.decode_walk(s, st))
                .collect();
        }
        let n_slots = self.slots.len();
        let mut seen = Vec::with_capacity(n);
        let mut valid_unique = true;
        for &(sid, _) in &slots {
            if sid >= n_slots || seen.contains(&sid) {
                valid_unique = false;
                break;
            }
            seen.push(sid);
        }
        if !valid_unique {
            return slots
                .into_iter()
                .map(|(s, st)| self.decode_walk(s, st))
                .collect();
        }

        let ctx_size = self.info.ctx_size;
        let vocab_rows = self.info.vocab_rows;
        let mut results: Vec<Option<Result<WalkOutcome, CoreError>>> =
            (0..n).map(|_| None).collect();

        let mut plain_group: Vec<(usize, usize, WalkStep<'_>)> = Vec::new();
        let mut gpu_group: Vec<(usize, usize, WalkStep<'_>)> = Vec::new();
        let mut solo_group: Vec<(usize, usize, WalkStep<'_>)> = Vec::new();

        for (orig_i, (sid, st)) in slots.into_iter().enumerate() {
            let s = &self.slots[sid];
            let armed = s.draft.as_ref().is_some_and(|d| d.enabled) && st.draft;
            if !armed && s.pending.is_some() && u64::from(s.state.seq_len()) < ctx_size {
                plain_group.push((orig_i, sid, st));
            } else if armed
                && s.draft
                    .as_ref()
                    .is_some_and(|d| matches!(d.kind, Qwen4DraftKind::Gpu { .. }))
            {
                gpu_group.push((orig_i, sid, st));
            } else {
                solo_group.push((orig_i, sid, st));
            }
        }

        if plain_group.len() == 1 {
            solo_group.push(plain_group.pop().expect("len 1"));
        }
        if gpu_group.len() == 1 {
            solo_group.push(gpu_group.pop().expect("len 1"));
        }

        // 1. Batched plain decode (`--no-drafter` or `enable_drafter=false`): 1 token/slot in ONE
        //    shared GPU forward pass.
        if plain_group.len() >= 2 {
            if let Err(e) = self.drain_pending_batch_commit() {
                for (orig_i, _, _) in plain_group {
                    results[orig_i] = Some(Err(CoreError::Backend(e.to_string())));
                }
            } else {
                plain_group.sort_by_key(|&(_, sid, _)| sid);
                let mut healthy: Vec<(usize, usize, WalkStep<'_>)> =
                    Vec::with_capacity(plain_group.len());
                for (orig_i, sid, st) in plain_group {
                    if let Some(d) = self.slots[sid].draft.as_mut()
                        && let Err(e) = d.drain_pending_commit(self.model.backend().as_ref())
                    {
                        results[orig_i] = Some(Err(e));
                        continue;
                    }
                    healthy.push((orig_i, sid, st));
                }
                if healthy.len() <= 1 {
                    solo_group.extend(healthy);
                } else {
                    let tokens: Vec<u32> = healthy
                        .iter()
                        .map(|&(_, sid, _)| {
                            self.slots[sid].pending.take().expect("checked pending")
                        })
                        .collect();
                    let readouts: Vec<Qwen4ReadoutMode> = healthy
                        .iter()
                        .map(|(_, _, st)| readout_for_chooser(st.chooser))
                        .collect();
                    let batch_res = {
                        let mut slot_refs = borrow_disjoint_slots(
                            &mut self.slots,
                            &healthy.iter().map(|&(_, sid, _)| sid).collect::<Vec<_>>(),
                        );
                        let mut decode_items: Vec<Qwen4BatchDecodeIn<'_, MetalBackend>> = slot_refs
                            .iter_mut()
                            .zip(tokens.iter())
                            .map(|(sl, &tok)| Qwen4BatchDecodeIn {
                                state: &mut sl.state,
                                token: tok,
                                taps: None,
                            })
                            .collect();
                        self.model
                            .decode_steps_batch_with_readout(&mut decode_items, &readouts)
                    };
                    match batch_res {
                        Ok(()) => {
                            for ((orig_i, sid, st), fed_tok) in healthy.into_iter().zip(tokens) {
                                self.slots[sid].committed_tokens.push(fed_tok);
                                let res = (|| -> Result<WalkOutcome, CoreError> {
                                    let s = &self.slots[sid];
                                    if !s.state.has_logits() {
                                        return Err(CoreError::NoLogits(sid));
                                    }
                                    let row =
                                        Qwen4Row::new(&self.model, &s.state, &self.logits_scratch);
                                    let (tok, lp) =
                                        st.chooser.choose_with_logprob(st.pos, st.prior, &row)?;
                                    drop(row);
                                    let _ = st.walk.decided_with_logprob(tok, lp);
                                    self.slots[sid].pending = Some(tok);
                                    self.maybe_save_thinking_checkpoint(sid, &[fed_tok])?;
                                    Ok(WalkOutcome {
                                        run: vec![tok],
                                        spec: SpecStep::default(),
                                    })
                                })();
                                results[orig_i] = Some(res);
                            }
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            for (orig_i, sid, _) in healthy {
                                self.slots[sid].failed = true;
                                results[orig_i] = Some(Err(CoreError::Backend(msg.clone())));
                            }
                        }
                    }
                }
            }
        }

        // 2. Batched GPU DFlash2 speculative verify across all armed GPU-drafter slots:
        //    ONE shared batched draft (`draft_lattices_batch_into_after`), ONE shared 40L target
        //    verify (`verify_chains_batch_into`), and ONE fused async commit + ring append
        //    (`commit_accepted_batch_async`)!
        if gpu_group.len() >= 2 {
            gpu_group.sort_by_key(|&(_, sid, _)| sid);

            struct ReadyGpuSlot<'a> {
                orig_i: usize,
                sid: usize,
                step: WalkStep<'a>,
                root: u32,
                have: u32,
                max_m: usize,
                prior_ext: Vec<u32>,
                next_pos: u64,
                delivered: Vec<u32>,
            }

            let mut ready: Vec<ReadyGpuSlot<'_>> = Vec::with_capacity(gpu_group.len());
            for (orig_i, sid, step) in gpu_group {
                let mut prior_ext = step.prior.to_vec();
                let mut next_pos = step.pos;
                let mut delivered = Vec::new();

                // Obtain root token (`pending` or first post-prefill token).
                let root_opt: Result<Option<u32>, CoreError> = {
                    let s = &mut self.slots[sid];
                    match s.pending.take() {
                        Some(r) => Ok(Some(r)),
                        None => {
                            if let Some(d) = &mut s.draft
                                && let Err(e) =
                                    d.drain_pending_commit(self.model.backend().as_ref())
                            {
                                Err(e)
                            } else if !s.state.has_logits() {
                                Err(CoreError::NoLogits(sid))
                            } else {
                                let topk_res = if readout_for_chooser(step.chooser)
                                    == Qwen4ReadoutMode::TopkStats
                                    && s.state.topk().is_none()
                                {
                                    self.model
                                        .compute_topk_stats(&mut s.state)
                                        .map_err(|e| CoreError::Backend(e.to_string()))
                                } else {
                                    Ok(())
                                };
                                match topk_res {
                                    Err(e) => {
                                        s.failed = true;
                                        Err(e)
                                    }
                                    Ok(()) => {
                                        let row = Qwen4Row::new(
                                            &self.model,
                                            &s.state,
                                            &self.logits_scratch,
                                        );
                                        match step
                                            .chooser
                                            .choose_with_logprob(next_pos, &prior_ext, &row)
                                        {
                                            Ok((r, lp)) => {
                                                let wn = step.walk.decided_with_logprob(r, lp);
                                                delivered.push(r);
                                                prior_ext.push(r);
                                                next_pos += 1;
                                                if wn == WalkNext::Stop {
                                                    s.pending = Some(r);
                                                    Ok(None)
                                                } else {
                                                    Ok(Some(r))
                                                }
                                            }
                                            Err(e) => Err(e),
                                        }
                                    }
                                }
                            }
                        }
                    }
                };

                let root = match root_opt {
                    Ok(Some(r)) => r,
                    Ok(None) => {
                        results[orig_i] = Some(Ok(WalkOutcome {
                            run: delivered,
                            spec: SpecStep::default(),
                        }));
                        continue;
                    }
                    Err(e) => {
                        results[orig_i] = Some(Err(e));
                        continue;
                    }
                };

                let have = self.slots[sid].state.pos();
                if u64::from(have) + 1 > ctx_size {
                    self.slots[sid].pending = Some(root);
                    results[orig_i] = Some(Err(CoreError::ContextExceeded {
                        slot: sid,
                        have: u64::from(have),
                        add: 1,
                        ctx_size,
                    }));
                    continue;
                }
                let rem_budget = step.walk.remaining_budget();
                if rem_budget == 0 {
                    self.slots[sid].pending = Some(root);
                    results[orig_i] = Some(Ok(WalkOutcome {
                        run: delivered,
                        spec: SpecStep::default(),
                    }));
                    continue;
                }
                let max_m = self.slots[sid]
                    .draft
                    .as_ref()
                    .expect("checked armed")
                    .max_draft()
                    .min((ctx_size - u64::from(have) - 1) as usize)
                    .min((rem_budget as usize).saturating_sub(1));

                if max_m == 0 {
                    // Edge case: 1 token left in budget/context; run plain 1-token feed inline.
                    let plain_res = (|| -> Result<WalkOutcome, CoreError> {
                        self.drain_pending_batch_commit()?;
                        let s = &mut self.slots[sid];
                        if let Some(d) = &mut s.draft {
                            d.drain_pending_commit(self.model.backend().as_ref())?;
                            if let Qwen4DraftKind::Gpu {
                                drafter,
                                ring,
                                taps,
                                ..
                            } = &mut d.kind
                                && let Err(e) = self.model.decode_step_with_ring_readout(
                                    &mut s.state,
                                    root,
                                    drafter,
                                    ring,
                                    taps,
                                    readout_for_chooser(step.chooser),
                                )
                            {
                                s.failed = true;
                                return Err(CoreError::Backend(e.to_string()));
                            }
                            s.committed_tokens.push(root);
                            d.stats.plain_ticks = d.stats.plain_ticks.saturating_add(1);
                        }
                        let row = Qwen4Row::new(
                            &self.model,
                            &self.slots[sid].state,
                            &self.logits_scratch,
                        );
                        let (tok, lp) = step
                            .chooser
                            .choose_with_logprob(next_pos, &prior_ext, &row)?;
                        drop(row);
                        let _ = step.walk.decided_with_logprob(tok, lp);
                        delivered.push(tok);
                        self.slots[sid].pending = Some(tok);
                        self.maybe_save_thinking_checkpoint(sid, &[root])?;
                        Ok(WalkOutcome {
                            run: delivered,
                            spec: SpecStep {
                                plain_ticks: 1,
                                ..SpecStep::default()
                            },
                        })
                    })();
                    results[orig_i] = Some(plain_res);
                    continue;
                }

                ready.push(ReadyGpuSlot {
                    orig_i,
                    sid,
                    step,
                    root,
                    have,
                    max_m,
                    prior_ext,
                    next_pos,
                    delivered,
                });
            }

            if !ready.is_empty() {
                let drafter = match &self.slots[ready[0].sid]
                    .draft
                    .as_ref()
                    .expect("checked armed")
                    .kind
                {
                    Qwen4DraftKind::Gpu { drafter, .. } => Arc::clone(drafter),
                    Qwen4DraftKind::Host { .. } => unreachable!("filtered to GPU drafter"),
                };
                let target = Qwen4DraftTarget::from_drafter_cfg(&self.model, &drafter.cfg);

                // Collect any pending async tickets; if slot 0 already has a per-slot ticket,
                // drain `pending_batch_commit` first so no ticket is dropped unwaited.
                let mut batch_prev = self.pending_batch_commit.take();
                if batch_prev.is_some()
                    && ready.iter().all(|r| {
                        self.slots[r.sid]
                            .draft
                            .as_ref()
                            .is_some_and(|d| d.pending_commit.is_some())
                    })
                    && let Some(t) = batch_prev.take()
                    && let Err(e) = gpu_rt::Backend::wait(self.model.backend().as_ref(), t)
                {
                    let msg = e.to_string();
                    for r in ready {
                        self.slots[r.sid].pending = Some(r.root);
                        results[r.orig_i] = Some(Err(CoreError::Backend(msg.clone())));
                    }
                    for (orig_i, sid, st) in solo_group {
                        results[orig_i] = Some(self.decode_walk(sid, st));
                    }
                    return results.into_iter().map(|r| r.expect("filled")).collect();
                }

                // 2a. Batched DFlash2 drafting across all `ready.len()` slots (1 shared GPU pass).
                let ready_sids: Vec<usize> = ready.iter().map(|r| r.sid).collect();
                let draft_res = {
                    let mut slot_refs = borrow_disjoint_slots(&mut self.slots, &ready_sids);
                    let mut pair_items: Vec<PairDraftIn<'_, MetalBackend>> =
                        Vec::with_capacity(ready.len());
                    for (r, sl) in ready.iter().zip(slot_refs.iter_mut()) {
                        let d = sl.draft.as_mut().expect("checked armed");
                        let prev = d.pending_commit.take().or_else(|| batch_prev.take());
                        match &d.kind {
                            Qwen4DraftKind::Gpu { ring, bufs, .. } => {
                                pair_items.push(PairDraftIn {
                                    ring,
                                    bufs,
                                    root: r.root,
                                    anchor: u64::from(r.have),
                                    m: r.max_m,
                                    prev,
                                });
                            }
                            Qwen4DraftKind::Host { .. } => unreachable!("filtered to GPU drafter"),
                        }
                    }
                    drafter.draft_lattices_batch_into_after(&target, pair_items)
                };

                let lattices = match draft_res {
                    Ok((lats, _wall, prev_res)) => {
                        if let Some(Err(e)) = prev_res.into_iter().find(Result::is_err) {
                            let msg = e.to_string();
                            for r in ready.drain(..) {
                                self.slots[r.sid].pending = Some(r.root);
                                results[r.orig_i] = Some(Err(CoreError::Backend(msg.clone())));
                            }
                            Vec::new()
                        } else {
                            lats
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        for r in ready.drain(..) {
                            self.slots[r.sid].pending = Some(r.root);
                            results[r.orig_i] = Some(Err(CoreError::Backend(msg.clone())));
                        }
                        Vec::new()
                    }
                };

                if !lattices.is_empty() {
                    // 2b. Build per-slot verify token chains `[root, d_1..=d_m]` and run ONE
                    //     shared 40-layer Qwen4 batched verification forward pass!
                    let mut all_drafts: Vec<Vec<u32>> = Vec::with_capacity(ready.len());
                    let mut all_verify_tokens: Vec<Vec<u32>> = Vec::with_capacity(ready.len());
                    for (r, lat) in ready.iter().zip(lattices.iter()) {
                        let mut drafts = lat.best_chain().tokens;
                        if let Some(bad_idx) = drafts.iter().position(|&t| t >= vocab_rows) {
                            drafts.truncate(bad_idx);
                        }
                        drafts.truncate(r.max_m);
                        let mut vt = Vec::with_capacity(1 + drafts.len());
                        vt.push(r.root);
                        vt.extend_from_slice(&drafts);
                        all_drafts.push(drafts);
                        all_verify_tokens.push(vt);
                    }

                    let readouts: Vec<Qwen4ReadoutMode> = ready
                        .iter()
                        .map(|r| readout_for_chooser(r.step.chooser))
                        .collect();
                    let verify_res = {
                        let mut slot_refs = borrow_disjoint_slots(&mut self.slots, &ready_sids);
                        let mut verify_items: Vec<Qwen4BatchVerifyIn<'_, MetalBackend>> =
                            Vec::with_capacity(ready.len());
                        for (sl, vt) in slot_refs.iter_mut().zip(all_verify_tokens.iter()) {
                            let d = sl.draft.as_mut().expect("checked armed");
                            let taps = match &mut d.kind {
                                Qwen4DraftKind::Gpu { taps, .. } => Some(taps),
                                Qwen4DraftKind::Host { .. } => unreachable!(),
                            };
                            verify_items.push(Qwen4BatchVerifyIn {
                                state: &mut sl.state,
                                snap: &mut d.snap,
                                tokens: vt.as_slice(),
                                taps,
                            });
                        }
                        self.model
                            .verify_chains_batch_into_with_readout(&mut verify_items, &readouts)
                    };

                    match verify_res {
                        Ok(verifies) => {
                            // 2c. Exact lossless sequential acceptance walk per slot.
                            struct CommitPlan {
                                orig_i: usize,
                                sid: usize,
                                have: u32,
                                keep: usize,
                                last_decided: u32,
                                drafted: u64,
                                accepted: u64,
                                delivered: Vec<u32>,
                                verify_tokens: Vec<u32>,
                            }
                            let mut commit_plans: Vec<CommitPlan> = Vec::with_capacity(ready.len());

                            for (((mut r, drafts), vt), verify) in ready
                                .into_iter()
                                .zip(all_drafts)
                                .zip(all_verify_tokens)
                                .zip(verifies)
                            {
                                let walk_res = (|| -> Result<CommitPlan, CoreError> {
                                    let mut accepted: usize = 0;
                                    let mut keep: usize = 1;
                                    let mut last_decided: u32 = r.root;
                                    let mut early_stop = false;

                                    for (j, &draft_tok) in drafts.iter().enumerate() {
                                        let row = Qwen4VerifyRow::new(
                                            &self.model,
                                            &verify,
                                            j as u32,
                                            &self.logits_scratch,
                                        );
                                        let (chosen, lp) = r.step.chooser.choose_with_logprob(
                                            r.next_pos,
                                            &r.prior_ext,
                                            &row,
                                        )?;
                                        let wn = r.step.walk.decided_with_logprob(chosen, lp);
                                        r.delivered.push(chosen);
                                        r.prior_ext.push(chosen);
                                        r.next_pos += 1;
                                        last_decided = chosen;

                                        if chosen == draft_tok {
                                            accepted += 1;
                                            if wn == WalkNext::Stop {
                                                keep = 1 + j;
                                                early_stop = true;
                                                break;
                                            }
                                        } else {
                                            keep = 1 + j;
                                            early_stop = true;
                                            break;
                                        }
                                    }

                                    if !early_stop {
                                        let row = Qwen4VerifyRow::new(
                                            &self.model,
                                            &verify,
                                            drafts.len() as u32,
                                            &self.logits_scratch,
                                        );
                                        let (bonus, lp) = r.step.chooser.choose_with_logprob(
                                            r.next_pos,
                                            &r.prior_ext,
                                            &row,
                                        )?;
                                        let _ = r.step.walk.decided_with_logprob(bonus, lp);
                                        r.delivered.push(bonus);
                                        last_decided = bonus;
                                        keep = vt.len();
                                    }

                                    Ok(CommitPlan {
                                        orig_i: r.orig_i,
                                        sid: r.sid,
                                        have: r.have,
                                        keep,
                                        last_decided,
                                        drafted: drafts.len() as u64,
                                        accepted: accepted as u64,
                                        delivered: r.delivered,
                                        verify_tokens: vt,
                                    })
                                })();

                                match walk_res {
                                    Ok(plan) => commit_plans.push(plan),
                                    Err(e) => {
                                        self.slots[r.sid].failed = true;
                                        results[r.orig_i] = Some(Err(e));
                                    }
                                }
                            }

                            // 2d. ONE fused async commit + ring-append command buffer across all
                            //     surviving slots!
                            if !commit_plans.is_empty() {
                                let commit_sids: Vec<usize> =
                                    commit_plans.iter().map(|p| p.sid).collect();
                                let commit_res = {
                                    let mut slot_refs =
                                        borrow_disjoint_slots(&mut self.slots, &commit_sids);
                                    let mut commit_items: Vec<
                                        Qwen4BatchCommitIn<'_, MetalBackend>,
                                    > = Vec::with_capacity(commit_plans.len());
                                    for (sl, p) in slot_refs.iter_mut().zip(commit_plans.iter()) {
                                        let d = sl.draft.as_mut().expect("checked armed");
                                        let ring_arg = match &mut d.kind {
                                            Qwen4DraftKind::Gpu { ring, taps, .. } => {
                                                Some((drafter.as_ref(), ring, &*taps))
                                            }
                                            Qwen4DraftKind::Host { .. } => None,
                                        };
                                        commit_items.push(Qwen4BatchCommitIn {
                                            state: &mut sl.state,
                                            snap: &d.snap,
                                            kv_pos_before: p.have,
                                            accepted_tokens: &p.verify_tokens[..p.keep],
                                            ring: ring_arg,
                                        });
                                    }
                                    self.model.commit_accepted_batch_async(&mut commit_items)
                                };

                                match commit_res {
                                    Ok(ticket) => {
                                        self.pending_batch_commit = ticket;
                                        let mut think_checks: Vec<(usize, Vec<u32>)> = Vec::new();
                                        for p in commit_plans {
                                            let accepted_slice = p.verify_tokens[..p.keep].to_vec();
                                            let sl = &mut self.slots[p.sid];
                                            sl.committed_tokens.extend_from_slice(&accepted_slice);
                                            sl.pending = Some(p.last_decided);
                                            if let Some(d) = sl.draft.as_mut() {
                                                d.stats.rounds = d.stats.rounds.saturating_add(1);
                                                d.stats.drafted =
                                                    d.stats.drafted.saturating_add(p.drafted);
                                                d.stats.accepted =
                                                    d.stats.accepted.saturating_add(p.accepted);
                                            }
                                            if self.policy.thinking_tokens.is_some()
                                                && !sl.saved_thinking_ckpt
                                            {
                                                think_checks.push((p.sid, accepted_slice));
                                            }
                                            results[p.orig_i] = Some(Ok(WalkOutcome {
                                                run: p.delivered,
                                                spec: SpecStep {
                                                    rounds: 1,
                                                    drafted: p.drafted,
                                                    accepted: p.accepted,
                                                    plain_ticks: 0,
                                                },
                                            }));
                                        }
                                        for (sid, slice) in think_checks {
                                            let _ =
                                                self.maybe_save_thinking_checkpoint(sid, &slice);
                                        }
                                    }
                                    Err(e) => {
                                        let msg = e.to_string();
                                        for p in commit_plans {
                                            self.slots[p.sid].failed = true;
                                            results[p.orig_i] =
                                                Some(Err(CoreError::Backend(msg.clone())));
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            for r in ready {
                                self.slots[r.sid].failed = true;
                                self.slots[r.sid].pending = Some(r.root);
                                results[r.orig_i] = Some(Err(CoreError::Backend(msg.clone())));
                            }
                        }
                    }
                }
            }
        }

        // 3. Remaining solo slots (host drafter, singletons, first-token unarmed).
        for (orig_i, sid, st) in solo_group {
            results[orig_i] = Some(self.decode_walk(sid, st));
        }

        results.into_iter().map(|r| r.expect("filled")).collect()
    }

    fn end(&mut self, slot: usize, keep: Keep) -> Result<(), CoreError> {
        self.drain_pending_batch_commit()?;
        let tick = self.next_tick();
        let now = self.now();
        {
            let backend = self.model.backend();
            let s = self
                .slots
                .get_mut(slot)
                .ok_or(CoreError::InvalidSlot(slot))?;
            if let Some(d) = &mut s.draft
                && d.drain_pending_commit(backend.as_ref()).is_err()
            {
                s.failed = true;
            }
            if s.committed_tokens.len() != s.state.seq_len() as usize {
                s.failed = true;
            }
        }

        let failed = self.slots[slot].failed;
        if keep == Keep::Nothing || failed || !self.policy.enabled {
            let discard_ids = std::mem::take(&mut self.slots[slot].turn_ckpt_ids);
            for id in discard_ids {
                self.ram_pool.remove(id);
            }
            return self.reset_slot(slot);
        }

        // Keep::Prefix: capture end-of-turn checkpoint when decode-prefix reuse is enabled and
        // decoded tokens were committed beyond `last_prefill_end`.
        let seq_len = self.slots[slot].state.seq_len();
        let last_prefill_end = self.slots[slot].last_prefill_end;
        if self.policy.reuse_decode_prefix
            && seq_len > last_prefill_end
            && let Err(e) = self.capture_checkpoint_for_slot(slot, false, false)
        {
            let _ = self.reset_slot(slot);
            return Err(e);
        }

        {
            let s = self.slot_mut(slot)?;
            s.pending = None;
            s.active = false;
            s.prompt_ids.clear();
            s.encoded_media.clear();
            s.pos3d = None;
            s.pos3d_base = 0;
            s.final_rope_pos = 0;
            s.active_spans.clear();
            s.anchor_positions.clear();
            s.turn_ckpt_ids.clear();
            s.saw_thinking = false;
            s.saved_thinking_ckpt = false;
            s.last_used = tick;
            s.last_used_at = Some(now);
            if let Some(d) = &mut s.draft {
                d.enabled = true;
            }
        }
        self.plan_slot_disk_stage(slot);
        Ok(())
    }

    fn held(&self, slot: usize) -> u64 {
        self.slots.get(slot).map_or(0, |s| {
            if s.failed {
                0
            } else if s.active || self.policy.reuse_decode_prefix {
                u64::from(s.state.seq_len())
            } else {
                u64::from(s.last_prefill_end.min(s.state.seq_len()))
            }
        })
    }

    fn keeps_prefix(&self) -> bool {
        self.policy.enabled
    }

    fn choose_slot(&self, free: &[usize], prompt: &[u32], items: &[MediaItem]) -> usize {
        if free.len() <= 1 || !self.policy.enabled {
            return free.first().copied().unwrap_or(0);
        }
        let spans = if items.is_empty() {
            Vec::new()
        } else {
            let Some(vc) = self.model.vision_config() else {
                return free[0];
            };
            let max_pos = (prompt.len() as u64).min(self.info.ctx_size);
            match validate_qwen4_media_items(0, items, max_pos, vc) {
                Ok(sp) => sp,
                Err(_) => return free[0],
            }
        };
        let max_ctx = u32::try_from(self.info.ctx_size).unwrap_or(u32::MAX);
        let allow_decode = self.policy.reuse_decode_prefix;

        let best_pool_r = self
            .ram_pool
            .best_match(prompt, &spans, max_ctx, allow_decode)
            .map_or(0, |(_, p)| p);
        let best_disk_r = self
            .disk
            .as_ref()
            .and_then(|t| t.best(prompt, &spans))
            .filter(|&(_, r)| r <= u64::from(max_ctx) && !pos_splits_span(r, &spans))
            .and_then(|(_, r)| u32::try_from(r).ok())
            .unwrap_or(0);

        let mut best_tip_r = 0u32;
        let mut best_staged_r = 0u32;
        for &sid in free {
            if let Some(s) = self.slots.get(sid) {
                let tip = s.state.seq_len();
                if !s.failed
                    && tip > 0
                    && tip <= max_ctx
                    && (tip as usize) < prompt.len()
                    && (allow_decode || tip <= s.last_prefill_end)
                    && s.committed_tokens.len() == tip as usize
                    && !pos_splits_span(u64::from(tip), &spans)
                    && common_prefix_with_spans(
                        &s.committed_tokens,
                        &s.committed_spans,
                        prompt,
                        &spans,
                    ) >= tip as usize
                {
                    best_tip_r = best_tip_r.max(tip);
                }
                if !s.failed
                    && tip > 0
                    && let Some(sp) = self.disk.as_ref().and_then(|t| {
                        t.best_staged_match(
                            sid,
                            s.state.kv_dtype(),
                            &s.committed_tokens,
                            &s.committed_spans,
                            prompt,
                            &spans,
                            max_ctx,
                            allow_decode,
                        )
                        .filter(|&p| p <= tip)
                    })
                {
                    best_staged_r = best_staged_r.max(sp);
                }
            }
        }
        let best_any_r = best_tip_r
            .max(best_pool_r)
            .max(best_staged_r)
            .max(best_disk_r);

        // 1. Prefer an exact in-slot tip continuation matching `>= best_any_r` (`0 B` copied!).
        let mut best_exact: Option<(usize, u32)> = None;
        let mut best_kv_reuse: Option<(usize, u32, u64)> = None;
        for &sid in free {
            let Some(s) = self.slots.get(sid) else {
                continue;
            };
            if s.failed || s.state.seq_len() == 0 {
                continue;
            }
            let tip = s.state.seq_len();
            if tip <= max_ctx
                && (tip as usize) < prompt.len()
                && (allow_decode || tip <= s.last_prefill_end)
                && s.committed_tokens.len() == tip as usize
                && !pos_splits_span(u64::from(tip), &spans)
                && common_prefix_with_spans(&s.committed_tokens, &s.committed_spans, prompt, &spans)
                    >= tip as usize
                && tip >= best_any_r
                && best_exact.is_none_or(|(_, br)| tip > br)
            {
                best_exact = Some((sid, tip));
            }
            // In-slot QSA KV reuse for a RAM-pool, disk-staged, or permanent-disk hit (`0 B` KV copied).
            let slot_staged_r = self
                .disk
                .as_ref()
                .and_then(|t| {
                    t.best_staged_match(
                        sid,
                        s.state.kv_dtype(),
                        &s.committed_tokens,
                        &s.committed_spans,
                        prompt,
                        &spans,
                        max_ctx,
                        allow_decode,
                    )
                    .filter(|&p| p <= tip)
                })
                .unwrap_or(0);
            let target_r = best_pool_r.max(slot_staged_r).max(best_disk_r);
            if target_r > 0
                && target_r >= best_any_r
                && tip >= target_r
                && s.committed_tokens.len() >= target_r as usize
                && common_prefix_with_spans(
                    &s.committed_tokens[..target_r as usize],
                    &s.committed_spans,
                    prompt,
                    &spans,
                ) >= target_r as usize
                && best_kv_reuse.is_none_or(|(_, br, blu)| {
                    target_r > br || (target_r == br && s.last_used < blu)
                })
            {
                best_kv_reuse = Some((sid, target_r, s.last_used));
            }
        }
        if let Some((sid, _)) = best_exact {
            return sid;
        }
        if let Some((sid, _, _)) = best_kv_reuse {
            return sid;
        }

        // 2. Prefer an empty or failed free slot so restoring from host-RAM/disk does not stomp a warm slot.
        for &sid in free {
            if let Some(s) = self.slots.get(sid)
                && (s.failed || s.state.seq_len() == 0)
            {
                return sid;
            }
        }

        // 3. Otherwise evict the free slot with the lowest depth-weighted score `held / (1 + idle_secs / 30)`.
        let now = self.now();
        *free
            .iter()
            .min_by_key(|&&sid| {
                let s = &self.slots[sid];
                let held = if allow_decode {
                    s.state.seq_len()
                } else {
                    s.last_prefill_end.min(s.state.seq_len())
                };
                let idle_secs = s
                    .last_used_at
                    .map_or(u64::MAX, |t| now.saturating_duration_since(t).as_secs());
                let score = slot_eviction_score(held, idle_secs);
                (score, s.last_used, held, sid)
            })
            .expect("free is non-empty")
    }

    fn idle_touch(&mut self) {
        self.model.backend().keep_alive();
    }

    fn idle_work(&mut self) -> IdleWork {
        if self.disk.is_none() {
            return IdleWork::Nothing;
        }
        loop {
            let (slot, kind) = {
                let Some(tier) = self.disk.as_mut() else {
                    return IdleWork::Nothing;
                };
                match tier.next_stage() {
                    Some(next) => next,
                    None => return IdleWork::Nothing,
                }
            };
            let Some(s) = self.slots.get(slot) else {
                if let Some(tier) = self.disk.as_mut() {
                    tier.drop_stage(slot);
                }
                continue;
            };
            let kv_dtype = s.state.kv_dtype();
            let (job_tokens, job_spans) = {
                let Some(tier) = self.disk.as_ref() else {
                    return IdleWork::Nothing;
                };
                match tier.front_tokens_and_spans() {
                    Some((t, sp)) => (t.to_vec(), sp.to_vec()),
                    None => continue,
                }
            };
            let slot_matches = |end: u32| -> bool {
                !s.active
                    && !s.failed
                    && s.state.seq_len() >= end
                    && s.committed_tokens.len() >= end as usize
                    && job_tokens.len() >= end as usize
                    && s.committed_tokens[..end as usize] == job_tokens[..end as usize]
            };

            let payload: Option<Result<Vec<u8>, String>> = match kind {
                FileKind::Tokens => {
                    let bytes = self.disk.as_ref().expect("checked").tokens_bytes();
                    Some(Ok(bytes))
                }
                FileKind::Seg { start, end } => {
                    let Ok(start_u32) = u32::try_from(start) else {
                        self.disk.as_mut().expect("checked").drop_stage(slot);
                        continue;
                    };
                    let Ok(end_u32) = u32::try_from(end) else {
                        self.disk.as_mut().expect("checked").drop_stage(slot);
                        continue;
                    };
                    let key = if (end_u32 as usize) <= job_tokens.len() {
                        Some(KvSegKey {
                            prefix_hash_at_end: prefix_digest(
                                kv_dtype,
                                &job_tokens[..end_u32 as usize],
                                &job_spans,
                            ),
                            start: start_u32,
                            end: end_u32,
                        })
                    } else {
                        None
                    };
                    if let Some(ref k) = key
                        && let Some(seg) = self.ram_pool.get_segment(k)
                    {
                        Some(Ok(seg.bytes.clone()))
                    } else if slot_matches(end_u32) {
                        Some(
                            self.model
                                .qsa_kv_segment_to_host(&s.state, start_u32, end_u32)
                                .map_err(|e| e.to_string()),
                        )
                    } else {
                        None
                    }
                }
                FileKind::Ck { pos } => {
                    let Ok(pos_u32) = u32::try_from(pos) else {
                        self.disk.as_mut().expect("checked").skip();
                        continue;
                    };
                    // Prefer already-serialized host-RAM checkpoint (0 GPU work, safe even if slot changed).
                    let from_ram = self
                        .ram_pool
                        .matching_positions(
                            &job_tokens,
                            &job_spans,
                            pos_u32,
                            self.policy.reuse_decode_prefix,
                        )
                        .into_iter()
                        .find(|&(p, _)| p == pos_u32)
                        .and_then(|(_, id)| self.ram_pool.get(id))
                        .map(|ck| {
                            encode_qwen4_ckpt_file(
                                pos_u32,
                                &ck.recurrent_bytes,
                                ck.drafter_ring_bytes.as_deref(),
                            )
                        });
                    if let Some(bytes) = from_ram {
                        Some(Ok(bytes))
                    } else if let Some(bytes) = self
                        .disk
                        .as_ref()
                        .and_then(|t| t.read_staged_raw(slot, pos_u32))
                    {
                        Some(Ok(bytes))
                    } else if slot_matches(pos_u32) && s.state.seq_len() == pos_u32 {
                        let rec = self
                            .model
                            .recurrent_to_host(&s.state)
                            .map_err(|e| e.to_string());
                        let ring = match &s.draft {
                            Some(d) => d.ring_to_host().map_err(|e| e.to_string()),
                            None => Ok(None),
                        };
                        Some(rec.and_then(|r| {
                            ring.map(|db| encode_qwen4_ckpt_file(pos_u32, &r, db.as_deref()))
                        }))
                    } else {
                        self.disk.as_mut().expect("checked").skip();
                        continue;
                    }
                }
            };

            let Some(payload) = payload else {
                self.disk.as_mut().expect("checked").drop_stage(slot);
                continue;
            };
            let tier = self.disk.as_mut().expect("checked");
            match payload {
                Ok(bytes) => {
                    let size = bytes.len() as u64;
                    let queued = tier.queued();
                    if queued > 0 && queued.saturating_add(size) > tier.stage_max() {
                        return IdleWork::Blocked;
                    }
                    tier.submit(bytes);
                    return IdleWork::Did;
                }
                Err(_) => {
                    tier.drop_stage(slot);
                    return IdleWork::Nothing;
                }
            }
        }
    }

    fn media(&mut self, slot: usize, items: &[MediaItem]) -> Result<(), CoreError> {
        if slot >= self.slots.len() {
            return Err(CoreError::InvalidSlot(slot));
        }
        {
            let s = &mut self.slots[slot];
            s.encoded_media.clear();
            s.pos3d = None;
            s.pos3d_base = 0;
            s.final_rope_pos = 0;
        }
        if items.is_empty() {
            return Ok(());
        }
        let Some(vc) = self.model.vision_config().cloned() else {
            return Err(CoreError::MediaUnsupported {
                slot,
                count: items.len(),
            });
        };

        let ctx_size = self.info.ctx_size;
        let spans = validate_qwen4_media_items(slot, items, ctx_size, &vc)?;
        let reused = u64::from(self.slots[slot].state.seq_len());

        let mut encoded = Vec::with_capacity(items.len());
        let mut suffix_grids = Vec::with_capacity(items.len());

        for (item, span) in items.iter().zip(spans.iter()) {
            if span.first < reused && !self.slots[slot].committed_spans.contains(span) {
                return Err(CoreError::Backend(format!(
                    "slot {slot}: image at {}..{} overlaps reused prefix 0..{reused}; call begin_with_media",
                    span.first,
                    span.first + span.len
                )));
            }
            if span.first + span.len <= reused {
                // Already encoded and baked into the restored prefix state!
                continue;
            }
            let expected_rgb = (item.rows as usize)
                .saturating_mul(item.cols as usize)
                .saturating_mul(3);
            let rgb = if item.pixels.len() == expected_rgb {
                RgbImage::from_rgb(item.rows, item.cols, item.pixels.clone())
            } else {
                RgbImage::from_rgba(item.rows, item.cols, &item.pixels)
            }
            .map_err(|e| CoreError::Backend(e.to_string()))?;

            let enc = self
                .model
                .encode_image(&rgb)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
            if u64::from(enc.num_tokens) != span.len {
                return Err(CoreError::Backend(format!(
                    "slot {slot}: encoded image token count {} != expected {}",
                    enc.num_tokens, span.len
                )));
            }
            suffix_grids.push(enc.grid_thw);
            encoded.push((item.first_pos as u32, enc));
        }

        let cfg = self.model.config();
        let s = &mut self.slots[slot];
        s.active_spans = spans;
        if !encoded.is_empty() && !s.prompt_ids.is_empty() {
            let base = reused as usize;
            let start_rope_pos = s.state.rope_pos();
            let ([pt, ph, pw], final_rope_pos) = compute_3d_position_ids(
                &s.prompt_ids[base..],
                cfg.image_token_id,
                cfg.video_token_id,
                &suffix_grids,
                vc.spatial_merge_size,
                start_rope_pos,
            )
            .map_err(|e| CoreError::Backend(e.to_string()))?;
            let pos3d: Vec<[u32; 3]> = (0..pt.len()).map(|i| [pt[i], ph[i], pw[i]]).collect();
            s.pos3d = Some(pos3d);
            s.pos3d_base = reused as u32;
            s.final_rope_pos = final_rope_pos;
        }
        s.encoded_media = encoded;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Formal Local Sealed Oracle Capture (`hivengine qwen4-capture` / `capture`)
// & Whole-Model Teacher-Forced Agreement (`hivengine agree` on Qwen4 packs)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct Qwen4PromptSpec {
    name: String,
    #[serde(default = "default_prompt_kind")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    ids: Option<Vec<u32>>,
    #[serde(default)]
    max_tokens: Option<u32>,
}

fn default_prompt_kind() -> String {
    "raw".to_owned()
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Qwen4PromptFile {
    List(Vec<Qwen4PromptSpec>),
    Wrapped { prompts: Vec<Qwen4PromptSpec> },
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn current_binary_sha256() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .map(|b| sha256_hex_bytes(&b))
        .unwrap_or_else(|| "0".repeat(64))
}

fn resolve_qwen4_act_dtype(cli: Option<ActDtype>) -> Result<Elem, String> {
    match cli {
        None => Ok(Elem::BF16),
        Some(ActDtype::F32) => Ok(Elem::F32),
        Some(ActDtype::F16) => Err(
            "Qwen4 uses BF16 activations by default (pass no --act-dtype for bf16, or --act-dtype f32)"
                .into(),
        ),
    }
}

/// Extracts exact top-`k` `(token_id, logit_f32)` pairs sorted descending (ties -> lowest id).
fn top_k_pairs(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let keep = k.min(logits.len());
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(keep + 1);
    for (idx, &val) in logits.iter().enumerate() {
        let id = idx as u32;
        let pos = best
            .iter()
            .position(|&(bi, bv)| val > bv || (val == bv && id < bi));
        match pos {
            Some(at) if at < keep => {
                best.insert(at, (id, val));
                if best.len() > keep {
                    best.truncate(keep);
                }
            }
            None if best.len() < keep => best.push((id, val)),
            _ => {}
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn load_qwen4_for_eval(
    model_dir: &Path,
    ctx_size: u64,
    chunk: u32,
    max_resident_mem: &str,
    kv_dtype: Qwen4KvDtype,
    act_dtype: Elem,
    ple_mode: Qwen4PleMode,
    ple_path: Option<std::path::PathBuf>,
    allow_lossy_ple: bool,
    disable_vision: bool,
    exl3_trunk_mode: Qwen4Exl3TrunkMode,
) -> Result<(Qwen4Model<MetalBackend>, AdmissionReport), (u8, String)> {
    let budget = preflight::parse_size(max_resident_mem).ok_or_else(|| {
        (
            EXIT_USAGE,
            format!("--max-resident-mem {max_resident_mem}: not a valid size"),
        )
    })?;
    let max_ctx = u32::try_from(ctx_size).map_err(|_| {
        (
            EXIT_USAGE,
            format!("--ctx-size {ctx_size}: exceeds u32::MAX"),
        )
    })?;
    let max_chunk = chunk.max(1);
    let admit_opts = AdmitOpts {
        ple_path: ple_path.clone(),
        allow_lossy_ple,
        disable_vision,
        disable_mtp: true,
    };
    let report = admit_dir(model_dir, &admit_opts)
        .map_err(|e| (EXIT_PACK_REFUSED, format!("admit failed: {e}")))?;

    let mut params = bill_params_for(&report, 1, max_ctx, kv_dtype, ple_mode, max_chunk);
    params.exl3_trunk_mode = exl3_trunk_mode;
    let bill = bill_from_report(&report, 0, params);
    let mut largest =
        largest_gpu_buffer(model_dir, &report, ple_mode).map_err(|m| (EXIT_USAGE, m))?;
    if report.weight_format == WeightFormat::Exl3 && exl3_trunk_mode != Qwen4Exl3TrunkMode::Off {
        let vocab_bf16 = u64::from(report.config.text_config.vocab_size)
            * u64::from(report.config.text_config.hidden_size)
            * 2;
        largest = largest.max(vocab_bf16);
    }
    let mb = as_mem_bill(&bill);
    let (readings, max_buffer) = preflight::machine_readings();
    if let Err(line) = preflight::decide(&mb, &readings, largest, max_buffer, budget) {
        return Err((EXIT_NO_FIT, line));
    }

    let backend = Arc::new(metal().map_err(|e| (EXIT_ERR, format!("metal: {e}")))?);
    backend.set_limit(Some(budget));
    let load_opts = Qwen4LoadOpts {
        ple_mode,
        ple_path,
        allow_lossy_ple,
        kv_dtype,
        max_ctx,
        max_chunk,
        exl3_trunk_mode,
    };
    let model =
        Qwen4Model::load_with_act_dtype(backend, model_dir, &load_opts, disable_vision, act_dtype)
            .map_err(|e| (EXIT_ERR, format!("load failed: {e}")))?;
    Ok((model, report))
}

/// CLI entry point for `hivengine qwen4-capture` (alias `capture`).
pub fn run_capture(args: &Qwen4CaptureArgs) -> ExitCode {
    match capture_qwen4(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, msg)) => {
            eprintln!("hivengine qwen4-capture: {msg}");
            ExitCode::from(code)
        }
    }
}

/// Runs a deterministic greedy `hivengine-capture-v1` teacher capture on a Qwen4 pack
/// (BF16, MLX affine, or `hrnax-v6`, with `--ple-path` and `--ple-mode mmap|resident`).
pub fn capture_qwen4(args: &Qwen4CaptureArgs) -> Result<(), (u8, String)> {
    let raw_prompts = std::fs::read_to_string(&args.prompts)
        .map_err(|e| (EXIT_USAGE, format!("{}: {e}", args.prompts.display())))?;
    let parsed: Qwen4PromptFile = serde_json::from_str(&raw_prompts).map_err(|e| {
        (
            EXIT_USAGE,
            format!("{}: invalid JSON: {e}", args.prompts.display()),
        )
    })?;
    let specs = match parsed {
        Qwen4PromptFile::List(v) | Qwen4PromptFile::Wrapped { prompts: v } => v,
    };
    if specs.is_empty() {
        return Err((EXIT_USAGE, "prompt file has 0 prompts".into()));
    }

    let kv_dtype = match args.kv_dtype {
        None => Qwen4KvDtype::Fp16,
        Some(k) => resolve_kv_dtype(Some(k)).map_err(|m| (EXIT_USAGE, m))?,
    };
    let act_dtype = resolve_qwen4_act_dtype(args.act_dtype).map_err(|m| (EXIT_USAGE, m))?;
    let ple_mode = args.ple_mode.to_qwen4();

    // Open tokenizer lazily only if any prompt omits explicit `ids`.
    let needs_tok = specs.iter().any(|s| s.ids.is_none());
    let encoder = if needs_tok {
        Some(
            crate::tokenizer::PackTokenizer::from_dir(&args.model)
                .map_err(|e| (EXIT_USAGE, format!("tokenizer open: {e}")))?,
        )
    } else {
        None
    };

    let mut prepared: Vec<(String, String, String, Vec<u32>, u32)> =
        Vec::with_capacity(specs.len());
    let mut max_needed_ctx = 0u64;
    for s in specs {
        let ids = match s.ids {
            Some(v) => v,
            None => {
                let text = s.text.as_deref().ok_or_else(|| {
                    (
                        EXIT_USAGE,
                        format!("prompt {:?}: must provide either `ids` or `text`", s.name),
                    )
                })?;
                let enc = encoder.as_ref().expect("opened above");
                enc.encode(text)
                    .map_err(|e| (EXIT_USAGE, format!("prompt {:?}: tokenize: {e}", s.name)))?
            }
        };
        if ids.is_empty() {
            return Err((
                EXIT_USAGE,
                format!("prompt {:?}: encoded to 0 tokens", s.name),
            ));
        }
        let max_tok = s.max_tokens.unwrap_or(args.max_tokens).max(1);
        let text = match s.text {
            Some(t) if !t.is_empty() => t,
            _ => format!("ids:{ids:?}\n"),
        };
        max_needed_ctx = max_needed_ctx.max(ids.len() as u64 + u64::from(max_tok));
        prepared.push((s.name, s.kind, text, ids, max_tok));
    }

    if max_needed_ctx > args.ctx_size {
        return Err((
            EXIT_USAGE,
            format!(
                "--ctx-size {} is smaller than longest prompt+gen ({max_needed_ctx})",
                args.ctx_size
            ),
        ));
    }

    let (model, _report) = load_qwen4_for_eval(
        &args.model,
        args.ctx_size,
        args.chunk,
        &args.max_resident_mem,
        kv_dtype,
        act_dtype,
        ple_mode,
        args.ple_path.clone(),
        args.allow_lossy_ple,
        args.disable_vision,
        args.exl3_unpack_trunk.to_qwen4(),
    )?;

    let cfg = model.config();
    let tc = &cfg.text_config;
    let max_ctx = args.ctx_size as u32;
    let mut state = model
        .new_state(max_ctx)
        .map_err(|e| (EXIT_ERR, format!("new_state: {e}")))?;

    let mut writer =
        CaptureWriter::create(&args.out).map_err(|e| (EXIT_ERR, format!("create capture: {e}")))?;
    let mut top64_file = match &args.top64_out {
        Some(p) => {
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| (EXIT_ERR, format!("{}: {e}", parent.display())))?;
            }
            Some(
                std::fs::File::create(p)
                    .map_err(|e| (EXIT_ERR, format!("{}: {e}", p.display())))?,
            )
        }
        None => None,
    };

    let mut prompt_records = Vec::with_capacity(prepared.len());
    let t_start = Instant::now();
    for (name, kind, text, ids, max_tok) in &prepared {
        model
            .reset_state(&mut state)
            .map_err(|e| (EXIT_ERR, format!("reset_state: {e}")))?;
        writer
            .begin_prompt(name, false)
            .map_err(|e| (EXIT_ERR, e.to_string()))?;
        writer
            .write_prompt_text(name, text)
            .map_err(|e| (EXIT_ERR, e.to_string()))?;
        writer
            .write_ids(name, ids)
            .map_err(|e| (EXIT_ERR, e.to_string()))?;

        model
            .prefill(&mut state, ids)
            .map_err(|e| (EXIT_ERR, format!("prompt {name} prefill: {e}")))?;

        let mut gen_ids = Vec::with_capacity(*max_tok as usize);
        let mut stop = "budget";
        for step in 0..*max_tok {
            let logits = model
                .logits_f32(&state)
                .map_err(|e| (EXIT_ERR, format!("prompt {name} logits: {e}")))?;
            let tok = model
                .argmax(&state)
                .map_err(|e| (EXIT_ERR, format!("prompt {name} argmax: {e}")))?;
            writer
                .append_logits_row(name, &logits)
                .map_err(|e| (EXIT_ERR, e.to_string()))?;
            if let Some(ref mut f) = top64_file {
                let top64 = top_k_pairs(&logits, 64);
                let top_ids: Vec<u32> = top64.iter().map(|&(i, _)| i).collect();
                let top_vals: Vec<f32> = top64.iter().map(|&(_, v)| v).collect();
                let line = serde_json::json!({
                    "prompt": name,
                    "row": step,
                    "argmax": tok,
                    "top64_ids": top_ids,
                    "top64_logits": top_vals,
                });
                writeln!(f, "{line}").map_err(|e| (EXIT_ERR, format!("top64 write: {e}")))?;
            }
            gen_ids.push(tok);
            if cfg.eos_token_ids.contains(&tok) {
                stop = "eos";
                break;
            }
            if step + 1 < *max_tok {
                model
                    .decode_step(&mut state, tok)
                    .map_err(|e| (EXIT_ERR, format!("prompt {name} decode step {step}: {e}")))?;
            }
        }
        writer
            .append_gen(name, &gen_ids)
            .map_err(|e| (EXIT_ERR, e.to_string()))?;
        let gen_len = gen_ids.len() as u32;
        prompt_records.push(PromptRecord {
            name: name.clone(),
            kind: kind.clone(),
            prompt_tokens: ids.len() as u32,
            generated: gen_len,
            logits_rows: gen_len,
            layers: false,
            masked_changes: 0,
            stop: stop.to_owned(),
            cut_from: 0,
        });
    }

    let config_sha256 = std::fs::read(args.model.join("config.json"))
        .map(|b| sha256_hex_bytes(&b))
        .unwrap_or_else(|_| "0".repeat(64));
    let pack_name = args
        .model
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("qwen4")
        .to_owned();
    let manifest = Manifest {
        schema: SCHEMA.to_owned(),
        producer: Producer {
            engine: "hivengine".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            commit: env!("HIVENGINE_GIT_HASH").to_owned(),
            binary_sha256: current_binary_sha256(),
        },
        pack: PackInfo {
            name: pack_name,
            config_sha256,
        },
        settings: Settings {
            latent_bits: if act_dtype == Elem::F32 { 32 } else { 16 },
            drafter: false,
            vision: false,
            chunk: args.chunk.max(1),
            effort: "none".to_owned(),
        },
        geometry: Geometry {
            vocab: tc.vocab_size,
            hidden: tc.hidden_size,
            streams: tc.hc_count,
            layers: tc.num_hidden_layers,
            experts: tc.num_experts,
            topk: tc.num_experts_per_tok,
        },
        prompts: prompt_records,
        walks: Vec::new(),
        complete: true,
    };
    writer
        .finish(&manifest)
        .map_err(|e| (EXIT_ERR, format!("finish capture: {e}")))?;
    println!(
        "qwen4-capture: wrote {} prompts to {} in {:.2}s (kv={}, act={:?}, ple={})",
        manifest.prompts.len(),
        args.out.display(),
        t_start.elapsed().as_secs_f64(),
        kv_dtype_name(kv_dtype),
        act_dtype,
        ple_mode_name(ple_mode),
    );
    Ok(())
}

/// Summary returned by [`agree_qwen4`] for programmatic inspection and unit tests.
#[derive(Debug, Clone)]
pub struct Qwen4AgreeSummary {
    pub positions: u64,
    pub top1_share: f64,
    pub top5_share: f64,
    pub mean_kl: f64,
    pub nonfinite: u64,
    pub chunk_check_kl: Option<f64>,
    pub row_check_zero_ulp: Option<bool>,
}

/// CLI entry point for `hivengine agree` when `--model` is a Qwen4 pack.
pub fn run_agree(args: &AgreeArgs) -> ExitCode {
    match agree_qwen4(args) {
        Ok(sum) => {
            if sum.nonfinite == 0 && sum.row_check_zero_ulp.unwrap_or(true) {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err((code, msg)) => {
            eprintln!("hivengine agree: {msg}");
            ExitCode::from(code)
        }
    }
}

/// Teacher-forced agreement evaluation of a Qwen4 pack (BF16, MLX affine, or `hrnax-v6`)
/// against a `hivengine-capture-v1` reference capture.
pub fn agree_qwen4(args: &AgreeArgs) -> Result<Qwen4AgreeSummary, (u8, String)> {
    let cap = Capture::open(&args.capture)
        .map_err(|e| (EXIT_USAGE, format!("{}: {e}", args.capture.display())))?;
    let cfg = Qwen4Config::from_dir(&args.model)
        .map_err(|e| (EXIT_PACK_REFUSED, format!("config.json: {e}")))?;
    let tc = &cfg.text_config;
    let g = &cap.manifest().geometry;
    if g.vocab != tc.vocab_size
        || g.hidden != tc.hidden_size
        || g.streams != tc.hc_count
        || g.layers != tc.num_hidden_layers
        || g.experts != tc.num_experts
        || g.topk != tc.num_experts_per_tok
    {
        return Err((
            EXIT_USAGE,
            format!(
                "capture geometry (vocab={}, hidden={}, streams={}, layers={}, experts={}, topk={}) \
                 does not match model (vocab={}, hidden={}, streams={}, layers={}, experts={}, topk={})",
                g.vocab,
                g.hidden,
                g.streams,
                g.layers,
                g.experts,
                g.topk,
                tc.vocab_size,
                tc.hidden_size,
                tc.hc_count,
                tc.num_hidden_layers,
                tc.num_experts,
                tc.num_experts_per_tok,
            ),
        ));
    }

    let need = cap
        .manifest()
        .prompts
        .iter()
        .map(|p| u64::from(p.prompt_tokens) + u64::from(p.generated))
        .max()
        .unwrap_or(0);
    if need > args.ctx_size {
        return Err((
            EXIT_USAGE,
            format!(
                "--ctx-size {}: capture needs {need} rows (prompt + continuation)",
                args.ctx_size
            ),
        ));
    }
    let prompts: Vec<_> = cap
        .manifest()
        .prompts
        .iter()
        .filter(|p| args.prompt.as_deref().is_none_or(|w| p.name == w))
        .cloned()
        .collect();
    if prompts.is_empty() {
        return Err((
            EXIT_USAGE,
            format!("prompt {:?} not in capture", args.prompt),
        ));
    }

    let kv_dtype = resolve_kv_dtype(args.kv_dtype).map_err(|m| (EXIT_USAGE, m))?;
    let act_dtype = resolve_qwen4_act_dtype(args.act_dtype).map_err(|m| (EXIT_USAGE, m))?;
    let ple_mode = args.ple_mode.to_qwen4();

    let (model, report) = load_qwen4_for_eval(
        &args.model,
        args.ctx_size,
        args.chunk,
        &args.max_resident_mem,
        kv_dtype,
        act_dtype,
        ple_mode,
        args.ple_path.clone(),
        args.allow_lossy_ple,
        args.disable_vision,
        args.exl3_unpack_trunk.to_qwen4(),
    )?;

    let max_ctx = args.ctx_size as u32;
    let mut state = model
        .new_state(max_ctx)
        .map_err(|e| (EXIT_ERR, format!("new_state: {e}")))?;

    let mut agg = Aggregator::new(5);
    let t0 = Instant::now();
    for p in &prompts {
        let ids = cap
            .read_ids(&p.name)
            .map_err(|e| (EXIT_ERR, e.to_string()))?;
        let out_ids = cap
            .read_gen(&p.name)
            .map_err(|e| (EXIT_ERR, e.to_string()))?;
        let k = p.generated.min(p.logits_rows) as usize;
        if k == 0 {
            continue;
        }
        model
            .reset_state(&mut state)
            .map_err(|e| (EXIT_ERR, format!("reset_state: {e}")))?;
        model
            .prefill(&mut state, &ids)
            .map_err(|e| (EXIT_ERR, format!("prompt {} prefill: {e}", p.name)))?;

        agg.begin_prompt(&p.name);
        for j in 0..k {
            if j > 0 {
                model
                    .decode_step(&mut state, out_ids[j - 1])
                    .map_err(|e| (EXIT_ERR, format!("prompt {} decode {j}: {e}", p.name)))?;
            }
            let ours = model
                .logits_f32(&state)
                .map_err(|e| (EXIT_ERR, format!("prompt {} logits {j}: {e}", p.name)))?;
            let reference = cap
                .read_logits_row(&p.name, j)
                .map_err(|e| (EXIT_ERR, e.to_string()))?;
            let verdict = agg.add_row(&reference, &ours);
            if args.verbose && !verdict.top1_agrees {
                eprintln!(
                    "  miss prompt={} row={j} ref_top1={} our_top1={} kl={:.5}",
                    p.name,
                    model_qwen4::argmax(&reference),
                    model_qwen4::argmax(&ours),
                    verdict.kl.unwrap_or(f64::NAN),
                );
            }
        }
        agg.end_prompt();
    }

    // Optional chunk-size invariance check (`--chunk-check <N>` vs `--chunk`).
    let chunk_check_kl = if let Some(alt_chunk) = args.chunk_check {
        let target_name = prompts
            .iter()
            .find(|p| p.name == args.chunk_check_prompt)
            .map(|p| p.name.as_str())
            .unwrap_or_else(|| prompts[0].name.as_str());
        let ids = cap
            .read_ids(target_name)
            .map_err(|e| (EXIT_ERR, e.to_string()))?;
        model
            .reset_state(&mut state)
            .map_err(|e| (EXIT_ERR, format!("chunk-check reset: {e}")))?;
        model
            .prefill(&mut state, &ids)
            .map_err(|e| (EXIT_ERR, format!("chunk-check ref prefill: {e}")))?;
        let base_logits = model
            .logits_f32(&state)
            .map_err(|e| (EXIT_ERR, format!("chunk-check ref logits: {e}")))?;

        let (alt_model, _) = load_qwen4_for_eval(
            &args.model,
            args.ctx_size,
            alt_chunk,
            &args.max_resident_mem,
            kv_dtype,
            act_dtype,
            ple_mode,
            args.ple_path.clone(),
            args.allow_lossy_ple,
            args.disable_vision,
            args.exl3_unpack_trunk.to_qwen4(),
        )?;
        let mut alt_state = alt_model
            .new_state(max_ctx)
            .map_err(|e| (EXIT_ERR, format!("chunk-check alt state: {e}")))?;
        alt_model
            .prefill(&mut alt_state, &ids)
            .map_err(|e| (EXIT_ERR, format!("chunk-check alt prefill: {e}")))?;
        let alt_logits = alt_model
            .logits_f32(&alt_state)
            .map_err(|e| (EXIT_ERR, format!("chunk-check alt logits: {e}")))?;
        let v = compare_row(&base_logits, &alt_logits, 5);
        let max_abs = model_qwen4::max_abs_diff(&base_logits, &alt_logits);
        let kl = v.kl.unwrap_or(f64::INFINITY);
        println!(
            "qwen4-chunk-check: prompt={target_name} chunk={} vs {} max_abs={max_abs:.4e} kl={kl:.6} top1_agree={}",
            args.chunk, alt_chunk, v.top1_agrees
        );
        Some(kl)
    } else {
        None
    };

    // Optional strict 0-ULP multi-row decode invariance check (`M=1` vs `M=2, 4, 8`).
    let row_check_zero_ulp = if args.row_check {
        let target_name = args
            .row_check_prompt
            .as_deref()
            .and_then(|w| {
                prompts
                    .iter()
                    .find(|p| p.name == w)
                    .map(|p| p.name.as_str())
            })
            .unwrap_or_else(|| prompts[0].name.as_str());
        let ids = cap
            .read_ids(target_name)
            .map_err(|e| (EXIT_ERR, e.to_string()))?;
        let out_ids = cap
            .read_gen(target_name)
            .map_err(|e| (EXIT_ERR, e.to_string()))?;
        let chain_src: Vec<u32> = if out_ids.len() >= 8 {
            out_ids[..8].to_vec()
        } else {
            (0..8u32)
                .map(|i| {
                    out_ids
                        .get(i as usize)
                        .copied()
                        .unwrap_or((i + 3) % tc.vocab_size)
                })
                .collect()
        };

        let mut all_ok = true;
        for m in [2usize, 4, 8] {
            let mut ref_st = model
                .new_state(max_ctx)
                .map_err(|e| (EXIT_ERR, format!("row-check ref state: {e}")))?;
            let mut ver_st = model
                .new_state(max_ctx)
                .map_err(|e| (EXIT_ERR, format!("row-check ver state: {e}")))?;
            model
                .prefill(&mut ref_st, &ids)
                .map_err(|e| (EXIT_ERR, format!("row-check ref prefill: {e}")))?;
            model
                .prefill(&mut ver_st, &ids)
                .map_err(|e| (EXIT_ERR, format!("row-check ver prefill: {e}")))?;
            let chain = &chain_src[..m];
            let ver_out = model
                .verify_chain(&mut ver_st, chain, None)
                .map_err(|e| (EXIT_ERR, format!("row-check verify M={m}: {e}")))?;
            for (j, &tok) in chain.iter().enumerate() {
                model
                    .decode_step(&mut ref_st, tok)
                    .map_err(|e| (EXIT_ERR, format!("row-check decode M={m} j={j}: {e}")))?;
                let ref_bits: Vec<u32> = model
                    .logits_f32(&ref_st)
                    .map_err(|e| (EXIT_ERR, e.to_string()))?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let ver_bits: Vec<u32> = ver_out
                    .logits_row_f32(model.backend().as_ref(), j as u32)
                    .map_err(|e| (EXIT_ERR, e.to_string()))?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                if ref_bits != ver_bits {
                    all_ok = false;
                    eprintln!("qwen4-row-check FAIL: M={m} row={j} differed from M=1 decode");
                }
            }
        }
        println!(
            "qwen4-row-check: prompt={target_name} M=1==2==4==8 zero_ulp={}",
            if all_ok { "PASS" } else { "FAIL" }
        );
        Some(all_ok)
    } else {
        None
    };

    let totals = agg.totals();
    println!(
        "qwen4-agree: format={:?} kv={} act={:?} ple={} rows={} top1={:.2}% top5={:.2}% mean_kl={:.6} prefill_kl={:.6} decode_kl={:.6} nonfinite={} elapsed={:.2}s",
        report.weight_format,
        kv_dtype_name(kv_dtype),
        act_dtype,
        ple_mode_name(ple_mode),
        totals.positions,
        totals.top1_share() * 100.0,
        totals.top1_in_top_k_share() * 100.0,
        totals.mean_kl(),
        agg.first_position_totals().mean_kl(),
        agg.decode_totals().mean_kl(),
        totals.nonfinite,
        t0.elapsed().as_secs_f64(),
    );

    Ok(Qwen4AgreeSummary {
        positions: totals.positions,
        top1_share: totals.top1_share(),
        top5_share: totals.top1_in_top_k_share(),
        mean_kl: totals.mean_kl(),
        nonfinite: totals.nonfinite,
        chunk_check_kl,
        row_check_zero_ulp,
    })
}

#[cfg(test)]
mod capture_agree_tests {
    use super::*;
    use model_qwen4::{
        AttnTier, HeadTier, ModelFamily, ToyPackKind, V6Layout, generate_hrnax_v6_toy_pack,
        generate_toy_pack,
    };

    #[test]
    fn qwen4_capture_and_agree_roundtrip_bf16_and_hrnax_v6() {
        let cfg = Qwen4Config::tiny_hrnax();
        let bf16_pack =
            generate_toy_pack(&cfg, ToyPackKind::HfBf16, 0xCA97_0001).expect("gen bf16 toypack");
        let s1_layout = V6Layout {
            model_family: ModelFamily::Qwen4,
            expert_tier_counts: vec![[1, 2, 5, 0], [1, 2, 5, 0], [1, 2, 5, 0], [2, 6, 0, 0]],
            expert_gu_tier_counts: Vec::new(),
            expert_dn_tier_counts: Vec::new(),
            attn_tiers: vec![AttnTier::T8; 4],
            shared_expert_tier: Some(AttnTier::T8),
            head_tier: HeadTier::ZipfT8T4,
            head_t8_rows: Some(128),
            int8_embed: true,
            act_dtype: "bfloat16".to_owned(),
            kv_dtype: Some("q8".to_owned()),
            ple_format: Some("external_q8_mmap".to_owned()),
            t4_codec: model_qwen4::BaseExpertCodec::T4,
            t3_codec: None,
        };
        let hrnax_pack = generate_hrnax_v6_toy_pack(&cfg, &s1_layout, 0xCA97_0001, true)
            .expect("gen hrnax-v6 s1 toypack with external q8 ple");

        let work = tempfile::tempdir().expect("tempdir");
        let prompts_json = work.path().join("prompts.json");
        std::fs::write(
            &prompts_json,
            serde_json::json!({
                "prompts": [
                    { "name": "p_short", "kind": "raw", "ids": [5, 11, 23, 37, 41, 53], "max_tokens": 4 },
                    { "name": "p_long", "kind": "raw", "ids": [7, 13, 19, 29, 31, 43, 47, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109], "max_tokens": 4 }
                ]
            })
            .to_string(),
        )
        .expect("write prompts.json");

        let capture_dir = work.path().join("sealed_bf16_capture");
        let top64_path = work.path().join("top64.jsonl");
        let cap_args = Qwen4CaptureArgs {
            model: bf16_pack.path().to_path_buf(),
            prompts: prompts_json,
            out: capture_dir.clone(),
            top64_out: Some(top64_path.clone()),
            max_tokens: 4,
            ctx_size: 128,
            chunk: 32,
            max_resident_mem: "32GB".to_owned(),
            kv_dtype: Some(KvDtype::F16),
            act_dtype: None,
            ple_mode: crate::cli::PleMode::Mmap,
            ple_path: None,
            allow_lossy_ple: false,
            disable_vision: true,
            exl3_unpack_trunk: crate::cli::Exl3TrunkMode::Auto,
        };
        capture_qwen4(&cap_args).expect("qwen4-capture on BF16 pack");

        // Validate capture directory passes `hivengine-capture-v1` schema with zero problems.
        let cap = Capture::open(&capture_dir).expect("Capture::open validates cleanly");
        assert_eq!(cap.manifest().prompts.len(), 2);
        let top64_lines: Vec<String> = std::fs::read_to_string(&top64_path)
            .expect("read top64.jsonl")
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(top64_lines.len(), 8, "2 prompts × 4 decision rows");
        let first_rec: serde_json::Value =
            serde_json::from_str(&top64_lines[0]).expect("valid top64 jsonl");
        assert_eq!(first_rec["top64_ids"].as_array().unwrap().len(), 64);

        // 1. Self-agree on BF16 pack (with chunk-check and 0-ULP row-check!).
        let self_agree_args = AgreeArgs {
            model: bf16_pack.path().to_path_buf(),
            capture: capture_dir.clone(),
            ctx_size: 128,
            chunk: 32,
            max_resident_mem: "32GB".to_owned(),
            prompt: None,
            verbose: false,
            chunk_check: Some(8),
            chunk_check_prompt: "p_long".to_owned(),
            scratch_probe: false,
            prompts: None,
            extra: None,
            row_check: true,
            row_check_prompt: Some("p_short".to_owned()),
            kv_dtype: Some(KvDtype::F16),
            act_dtype: None,
            ple_mode: crate::cli::PleMode::Mmap,
            ple_path: None,
            allow_lossy_ple: false,
            disable_vision: true,
            exl3_unpack_trunk: crate::cli::Exl3TrunkMode::Auto,
        };
        let self_sum = agree_qwen4(&self_agree_args).expect("BF16 self-agree");
        assert_eq!(self_sum.positions, 8);
        assert_eq!(self_sum.nonfinite, 0);
        assert!(
            (self_sum.top1_share - 1.0).abs() < 1e-9,
            "self-agree top1 must be 100%, got {}",
            self_sum.top1_share
        );
        assert!(
            self_sum.mean_kl < 1e-9,
            "self-agree mean_kl must be ~0, got {}",
            self_sum.mean_kl
        );
        assert_eq!(self_sum.row_check_zero_ulp, Some(true));
        assert!(
            self_sum.chunk_check_kl.unwrap_or(1.0) < 1e-3,
            "chunk-check kl too large: {:?}",
            self_sum.chunk_check_kl
        );

        // 2. Agree `hrnax-v6` S1 pack (with external Q8 `--ple-path` + `--ple-mode mmap` + Q8 KV + 0-ULP row-check!).
        let hrnax_agree_args = AgreeArgs {
            model: hrnax_pack.path().to_path_buf(),
            capture: capture_dir,
            ctx_size: 128,
            chunk: 32,
            max_resident_mem: "32GB".to_owned(),
            prompt: None,
            verbose: false,
            chunk_check: Some(8),
            chunk_check_prompt: "p_long".to_owned(),
            scratch_probe: false,
            prompts: None,
            extra: None,
            row_check: true,
            row_check_prompt: Some("p_short".to_owned()),
            kv_dtype: Some(KvDtype::Q8),
            act_dtype: None,
            ple_mode: crate::cli::PleMode::Mmap,
            ple_path: hrnax_pack.external_ple_path.clone(),
            allow_lossy_ple: false,
            disable_vision: true,
            exl3_unpack_trunk: crate::cli::Exl3TrunkMode::Auto,
        };
        let hrnax_sum = agree_qwen4(&hrnax_agree_args).expect("hrnax-v6 S1 agree");
        assert_eq!(hrnax_sum.positions, 8);
        assert_eq!(hrnax_sum.nonfinite, 0);
        assert!(hrnax_sum.mean_kl.is_finite());
        assert_eq!(
            hrnax_sum.row_check_zero_ulp,
            Some(true),
            "hrnax-v6 S1 must be 0-ULP row-invariant across M=1,2,4,8"
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod topk_readout_serve_tests {
    use std::cell::Cell;

    use chat::sampler::{Sampler, VocabTailStats};
    use chat::types::{Params, RawTokenLogprob};
    use dflash::ChainSource;
    use model_qwen4::{QWEN4_DECODE_TOPK, ToyPackKind, generate_toy_pack};

    fn next_normal_f32(state: &mut u64) -> f32 {
        let mut next_u64 = || -> u64 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let u1 = (((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
        let u2 = ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    use super::*;
    use crate::seam::{Row, Walk, WalkNext, WalkStep};
    use crate::turn::SamplerChooser;

    struct CollectWalk {
        tokens: Vec<u32>,
        lps: Vec<Option<RawTokenLogprob>>,
        budget: u32,
    }

    impl Walk for CollectWalk {
        fn decided(&mut self, id: u32) -> WalkNext {
            self.decided_with_logprob(id, None)
        }
        fn decided_with_logprob(&mut self, id: u32, lp: Option<RawTokenLogprob>) -> WalkNext {
            self.tokens.push(id);
            self.lps.push(lp);
            self.budget = self.budget.saturating_sub(1);
            if self.budget == 0 {
                WalkNext::Stop
            } else {
                WalkNext::Free
            }
        }
        fn remaining_budget(&self) -> u32 {
            self.budget
        }
    }

    struct FixedHostDrafter {
        drafts: Vec<u32>,
    }

    impl ChainSource for FixedHostDrafter {
        fn max_draft(&self) -> usize {
            self.drafts.len()
        }
        fn propose(&mut self, _root: u32, _pos: u64, max_m: usize) -> Vec<u32> {
            self.drafts.iter().copied().take(max_m).collect()
        }
    }

    /// Wrapper chooser that strips `row.topk()` / `row.topk_stats()` to force the full-vocab
    /// `row.logits()` fallback path as ground-truth reference.
    struct FullVocabOnlyChooser<'a> {
        inner: &'a SamplerChooser,
    }

    struct StripTopkRow<'a> {
        inner: &'a dyn Row,
    }

    impl Row for StripTopkRow<'_> {
        fn argmax(&self) -> Result<u32, CoreError> {
            self.inner.argmax()
        }
        fn logits(&self) -> Result<&[f32], CoreError> {
            self.inner.logits()
        }
    }

    impl Chooser for FullVocabOnlyChooser<'_> {
        fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
            let stripped = StripTopkRow { inner: row };
            self.inner.choose(pos, prior, &stripped)
        }
        fn choose_with_logprob(
            &self,
            pos: u64,
            prior: &[u32],
            row: &dyn Row,
        ) -> Result<(u32, Option<RawTokenLogprob>), CoreError> {
            let stripped = StripTopkRow { inner: row };
            self.inner.choose_with_logprob(pos, prior, &stripped)
        }
        fn wants_wire_logprobs(&self) -> bool {
            self.inner.wants_wire_logprobs()
        }
        fn wants_logprobs(&self) -> bool {
            self.inner.wants_logprobs()
        }
        fn draft_hint(&self) -> Option<&Sampler> {
            self.inner.draft_hint()
        }
    }

    fn load_toy_core(slots: usize, with_drafter: bool) -> (Qwen4Core, model_qwen4::ToyPack) {
        let cfg = Qwen4Config::tiny_toy();
        let vocab = cfg.text_config.vocab_size;
        let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, 0x5E75_709B).expect("gen toy");
        let opts = Qwen4LoadOpts {
            ple_mode: Qwen4PleMode::Mmap,
            kv_dtype: Qwen4KvDtype::Q8,
            max_ctx: 64,
            max_chunk: 32,
            ..Qwen4LoadOpts::default()
        };
        let model = Qwen4Model::load(metal().expect("metal"), pack.path(), &opts).expect("load");
        let core = if with_drafter {
            Qwen4Core::with_host_drafter(model, 64, slots, vocab, vec![], |_| {
                Box::new(FixedHostDrafter {
                    drafts: vec![1, 2, 3],
                })
            })
            .expect("core")
        } else {
            Qwen4Core::new(model, 64, slots, vocab, vec![]).expect("core")
        };
        (core, pack)
    }

    #[test]
    fn qwen4_core_greedy_guard_confidence_and_sampled_logprob_parity() {
        let (mut core_fast, _pack1) = load_toy_core(2, true);
        let (mut core_ref, _pack2) = load_toy_core(2, true);
        let vocab = core_fast.info().vocab_rows;
        let prompt = [3u32, 7, 11, 15, 19];

        // 1. Pure greedy (`temp = 0.0`, no logprobs, no confidence): MUST stay on `ops_argmax`!
        let greedy_chooser = SamplerChooser::new(Sampler::new(
            Params {
                temperature: 0.0,
                ..Params::default()
            },
            42,
            vocab,
            vec![],
        ));
        assert_eq!(
            readout_for_chooser(&greedy_chooser),
            Qwen4ReadoutMode::Argmax
        );

        core_fast.begin(0, &prompt).unwrap();
        core_fast.prefill(0, &prompt, true).unwrap();
        let _ = core_fast.model().take_launch_counts();
        let mut prior = prompt.to_vec();
        let mut w_g = CollectWalk {
            tokens: Vec::new(),
            lps: Vec::new(),
            budget: 6,
        };
        while w_g.budget > 0 {
            let pos = prior.len() as u64;
            let out = core_fast
                .decode_walk(
                    0,
                    WalkStep {
                        chooser: &greedy_chooser,
                        prior: &prior,
                        pos,
                        draft: true,
                        walk: &mut w_g,
                    },
                )
                .unwrap();
            prior.extend_from_slice(&out.run);
        }
        let (_, _, ops_g) = core_fast.model().take_launch_counts();
        assert!(
            ops_g.get("ops_argmax").copied().unwrap_or(0) > 0,
            "pure greedy Qwen4Core must use ops_argmax"
        );
        assert_eq!(
            ops_g.get("ops_topk_vocab_part").copied().unwrap_or(0),
            0,
            "pure greedy Qwen4Core must NOT run ops_topk_vocab_part"
        );
        assert!(w_g.lps.iter().all(Option::is_none));
        core_fast.end(0, Keep::Nothing).unwrap();

        // 2. Greedy + `enable_confidence()` (`--soft-think-landing` / `iq-quorum`): MUST switch
        //    to `TopkStats` and emit exact logprobs matching full-vocab fallback <= 1e-5!
        let mut conf_chooser = SamplerChooser::new(Sampler::new(
            Params {
                temperature: 0.0,
                ..Params::default()
            },
            42,
            vocab,
            vec![],
        ));
        conf_chooser.enable_confidence();
        assert_eq!(
            readout_for_chooser(&conf_chooser),
            Qwen4ReadoutMode::TopkStats
        );
        let conf_ref_chooser = FullVocabOnlyChooser {
            inner: &conf_chooser,
        };
        core_fast.begin(0, &prompt).unwrap();
        core_fast.prefill(0, &prompt, true).unwrap();
        core_ref.begin(0, &prompt).unwrap();
        core_ref.prefill(0, &prompt, true).unwrap();
        let _ = core_fast.model().take_launch_counts();
        let mut pc_fast = prompt.to_vec();
        let mut pc_ref = prompt.to_vec();
        let mut wc_fast = CollectWalk {
            tokens: Vec::new(),
            lps: Vec::new(),
            budget: 5,
        };
        let mut wc_ref = CollectWalk {
            tokens: Vec::new(),
            lps: Vec::new(),
            budget: 5,
        };
        while wc_fast.budget > 0 {
            let pos = pc_fast.len() as u64;
            let o = core_fast
                .decode_walk(
                    0,
                    WalkStep {
                        chooser: &conf_chooser,
                        prior: &pc_fast,
                        pos,
                        draft: true,
                        walk: &mut wc_fast,
                    },
                )
                .unwrap();
            pc_fast.extend_from_slice(&o.run);
        }
        let (_, _, ops_c) = core_fast.model().take_launch_counts();
        assert!(
            ops_c.get("ops_topk_vocab_part").copied().unwrap_or(0) > 0,
            "greedy + confidence must run ops_topk_vocab_part"
        );
        assert_eq!(
            ops_c.get("ops_argmax").copied().unwrap_or(0),
            0,
            "greedy + confidence must NOT run redundant ops_argmax"
        );
        while wc_ref.budget > 0 {
            let pos = pc_ref.len() as u64;
            let o = core_ref
                .decode_walk(
                    0,
                    WalkStep {
                        chooser: &conf_ref_chooser,
                        prior: &pc_ref,
                        pos,
                        draft: true,
                        walk: &mut wc_ref,
                    },
                )
                .unwrap();
            pc_ref.extend_from_slice(&o.run);
        }
        assert_eq!(
            wc_fast.tokens, wc_ref.tokens,
            "confidence greedy tokens mismatch"
        );
        for (i, (lf, lr)) in wc_fast.lps.iter().zip(wc_ref.lps.iter()).enumerate() {
            let lf = lf.as_ref().expect("confidence fast logprob");
            let lr = lr.as_ref().expect("confidence ref logprob");
            assert!(
                (lf.logprob - lr.logprob).abs() <= 1e-5,
                "conf step {i}: logprob {} vs {} diff > 1e-5",
                lf.logprob,
                lr.logprob
            );
        }
        core_fast.end(0, Keep::Nothing).unwrap();
        core_ref.end(0, Keep::Nothing).unwrap();

        // 3. Seeded sampled (`temp = 0.7, top_p = 0.95`, `logprobs = true, top_logprobs = 5`)
        //    via `Qwen4Core` (GPU top-64 + stats) vs full-vocab-only fallback across single-slot
        //    verify AND batched plain decode (`decode_walk_batch`).
        let sampled_chooser = SamplerChooser::new(Sampler::new(
            Params {
                temperature: 0.7,
                top_p: 0.95,
                ..Params::default()
            },
            0x5EED_0007,
            vocab,
            vec![],
        ))
        .with_logprobs(true, 5);
        assert_eq!(
            readout_for_chooser(&sampled_chooser),
            Qwen4ReadoutMode::TopkStats
        );

        let full_only = FullVocabOnlyChooser {
            inner: &sampled_chooser,
        };

        core_fast.begin(0, &prompt).unwrap();
        core_fast.prefill(0, &prompt, true).unwrap();
        core_ref.begin(0, &prompt).unwrap();
        core_ref.prefill(0, &prompt, true).unwrap();

        let _ = core_fast.model().take_launch_counts();
        let mut p_fast = prompt.to_vec();
        let mut p_ref = prompt.to_vec();
        let mut w_fast = CollectWalk {
            tokens: Vec::new(),
            lps: Vec::new(),
            budget: 8,
        };
        let mut w_ref = CollectWalk {
            tokens: Vec::new(),
            lps: Vec::new(),
            budget: 8,
        };
        while w_fast.budget > 0 {
            let pos = p_fast.len() as u64;
            let o1 = core_fast
                .decode_walk(
                    0,
                    WalkStep {
                        chooser: &sampled_chooser,
                        prior: &p_fast,
                        pos,
                        draft: true,
                        walk: &mut w_fast,
                    },
                )
                .unwrap();
            p_fast.extend_from_slice(&o1.run);
        }
        let (_, _, ops_s) = core_fast.model().take_launch_counts();
        assert!(ops_s.get("ops_topk_vocab_part").copied().unwrap_or(0) > 0);
        assert_eq!(
            ops_s.get("ops_argmax").copied().unwrap_or(0),
            0,
            "sampled Qwen4Core verify must NOT run redundant ops_argmax"
        );

        while w_ref.budget > 0 {
            let pos = p_ref.len() as u64;
            let o2 = core_ref
                .decode_walk(
                    0,
                    WalkStep {
                        chooser: &full_only,
                        prior: &p_ref,
                        pos,
                        draft: true,
                        walk: &mut w_ref,
                    },
                )
                .unwrap();
            p_ref.extend_from_slice(&o2.run);
        }

        assert_eq!(
            w_fast.tokens, w_ref.tokens,
            "sampled verify tokens mismatch"
        );
        for (i, (lf, lr)) in w_fast.lps.iter().zip(w_ref.lps.iter()).enumerate() {
            let lf = lf.as_ref().expect("fast logprob");
            let lr = lr.as_ref().expect("ref logprob");
            assert!(
                (lf.logprob - lr.logprob).abs() <= 1e-5,
                "step {i}: logprob {} vs {} diff > 1e-5",
                lf.logprob,
                lr.logprob
            );
            assert_eq!(lf.top_logprobs.len(), lr.top_logprobs.len());
            for ((tid_f, lp_f), (tid_r, lp_r)) in lf.top_logprobs.iter().zip(lr.top_logprobs.iter())
            {
                assert_eq!(tid_f, tid_r, "step {i}: top_logprobs id mismatch");
                assert!(
                    (lp_f - lp_r).abs() <= 1e-5,
                    "step {i}: top_logprobs val {} vs {}",
                    lp_f,
                    lp_r
                );
            }
        }
        core_fast.end(0, Keep::Nothing).unwrap();
        core_ref.end(0, Keep::Nothing).unwrap();

        // 3b. Batched `decode_walk_batch` (2 slots: one pure greedy, one sampled + logprobs)
        //     must match single-slot full-vocab reference token-for-token and logprobs <= 1e-5.
        let (mut core_plain, _pack3) = load_toy_core(2, false);
        let prompt_b = [5u32, 9, 13, 17, 21];
        core_plain.begin(0, &prompt).unwrap();
        core_plain.prefill(0, &prompt, true).unwrap();
        core_plain.begin(1, &prompt_b).unwrap();
        core_plain.prefill(1, &prompt_b, true).unwrap();
        let mut pb0 = prompt.to_vec();
        let mut pb1 = prompt_b.to_vec();
        let mut wb0 = CollectWalk {
            tokens: Vec::new(),
            lps: Vec::new(),
            budget: 4,
        };
        let mut wb1 = CollectWalk {
            tokens: Vec::new(),
            lps: Vec::new(),
            budget: 4,
        };
        while wb0.budget > 0 && wb1.budget > 0 {
            let p0 = pb0.len() as u64;
            let p1 = pb1.len() as u64;
            let outs = core_plain.decode_walk_batch(vec![
                (
                    0,
                    WalkStep {
                        chooser: &greedy_chooser,
                        prior: &pb0,
                        pos: p0,
                        draft: false,
                        walk: &mut wb0,
                    },
                ),
                (
                    1,
                    WalkStep {
                        chooser: &sampled_chooser,
                        prior: &pb1,
                        pos: p1,
                        draft: false,
                        walk: &mut wb1,
                    },
                ),
            ]);
            pb0.extend_from_slice(&outs[0].as_ref().unwrap().run);
            pb1.extend_from_slice(&outs[1].as_ref().unwrap().run);
        }
        // Check slot 0 matches pure greedy (`w_g[..4]`) and slot 1 matches full-vocab reference.
        assert_eq!(wb0.tokens, w_g.tokens[..4], "batch slot 0 greedy mismatch");
        assert!(wb0.lps.iter().all(Option::is_none));
        core_ref.begin(1, &prompt_b).unwrap();
        core_ref.prefill(1, &prompt_b, true).unwrap();
        let mut pb1_ref = prompt_b.to_vec();
        let mut wb1_ref = CollectWalk {
            tokens: Vec::new(),
            lps: Vec::new(),
            budget: 4,
        };
        while wb1_ref.budget > 0 {
            let p1 = pb1_ref.len() as u64;
            let o = core_ref
                .decode_walk(
                    1,
                    WalkStep {
                        chooser: &full_only,
                        prior: &pb1_ref,
                        pos: p1,
                        draft: false,
                        walk: &mut wb1_ref,
                    },
                )
                .unwrap();
            pb1_ref.extend_from_slice(&o.run);
        }
        assert_eq!(
            wb1.tokens, wb1_ref.tokens,
            "batch slot 1 sampled tokens mismatch"
        );
        for (i, (lf, lr)) in wb1.lps.iter().zip(wb1_ref.lps.iter()).enumerate() {
            let lf = lf.as_ref().expect("batch fast lp");
            let lr = lr.as_ref().expect("batch ref lp");
            assert!(
                (lf.logprob - lr.logprob).abs() <= 1e-5,
                "batch step {i} lp diff"
            );
        }

        // 4. Direct peaked-distribution check at full Qwen4 vocab width (`V = 248,320`) verifying
        //    `SamplerChooser::choose_with_logprob` performs ZERO full-vocab `row.logits()` reads!
        struct CountingTopkRow {
            logits_ref: Vec<f32>,
            topk: Vec<(u32, f32)>,
            stats: VocabTailStats,
            logits_reads: Cell<usize>,
        }
        impl Row for CountingTopkRow {
            fn argmax(&self) -> Result<u32, CoreError> {
                Ok(self.topk[0].0)
            }
            fn topk(&self) -> Option<&[(u32, f32)]> {
                Some(&self.topk)
            }
            fn topk_stats(&self) -> Option<VocabTailStats> {
                Some(self.stats)
            }
            fn logits(&self) -> Result<&[f32], CoreError> {
                self.logits_reads.set(self.logits_reads.get() + 1);
                Ok(&self.logits_ref)
            }
        }

        let full_v = 248_320usize;
        let k = QWEN4_DECODE_TOPK as usize;
        let mut rng_state = 0xC0FF_EE24_8320u64;
        let mut logits: Vec<f32> = (0..full_v)
            .map(|_| -9.0 + next_normal_f32(&mut rng_state) * 1.1)
            .collect();
        for rank in 0..32usize {
            let idx = (rank * 7919 + 42) % full_v;
            logits[idx] = 17.5 - (rank as f32) * 0.5;
        }
        let bk = core_fast.model().backend();
        let xv = gpu_rt::View::new(
            bk.alloc((full_v * 4) as u64, gpu_rt::BufKind::Scratch)
                .unwrap(),
            Elem::F32,
            full_v as u64,
        );
        bk.write(
            &xv.buf,
            0,
            &gpu_rt::elem::host::encode_f32(Elem::F32, &logits),
        )
        .unwrap();
        let ids_v = gpu_rt::View::new(
            bk.alloc((k * 4) as u64, gpu_rt::BufKind::Scratch).unwrap(),
            Elem::U32,
            k as u64,
        );
        let vals_v = gpu_rt::View::new(
            bk.alloc((k * 4) as u64, gpu_rt::BufKind::Scratch).unwrap(),
            Elem::F32,
            k as u64,
        );
        let st_v = gpu_rt::View::new(
            bk.alloc(12, gpu_rt::BufKind::Scratch).unwrap(),
            Elem::F32,
            3,
        );
        let mut batch = bk.begin();
        core_fast
            .model()
            .ops()
            .topk_vocab_with_stats(
                &mut batch,
                &xv,
                1,
                full_v as u32,
                full_v as u32,
                k as u32,
                &ids_v,
                &vals_v,
                &st_v,
            )
            .unwrap();
        bk.wait(bk.commit(batch)).unwrap();
        let mut r_ids = vec![0u8; k * 4];
        let mut r_vals = vec![0u8; k * 4];
        let mut r_st = vec![0u8; 12];
        bk.read(&ids_v.buf, 0, &mut r_ids).unwrap();
        bk.read(&vals_v.buf, 0, &mut r_vals).unwrap();
        bk.read(&st_v.buf, 0, &mut r_st).unwrap();
        let pairs: Vec<(u32, f32)> = gpu_rt::elem::host::bytes_u32(&r_ids)
            .into_iter()
            .zip(gpu_rt::elem::host::decode_f32(Elem::F32, &r_vals))
            .collect();
        let st_f = gpu_rt::elem::host::decode_f32(Elem::F32, &r_st);
        let row = CountingTopkRow {
            logits_ref: logits,
            topk: pairs,
            stats: VocabTailStats {
                max_logit: st_f[0],
                sum_exp_t1: st_f[1],
                sum_exp_t2: st_f[2],
            },
            logits_reads: Cell::new(0),
        };

        let ch_248k = SamplerChooser::new(Sampler::new(
            Params {
                temperature: 0.7,
                top_p: 0.95,
                ..Params::default()
            },
            0x248320,
            full_v as u32,
            vec![],
        ))
        .with_logprobs(true, 5);
        let ref_248k = FullVocabOnlyChooser { inner: &ch_248k };

        for pos in 0..8u64 {
            let (tok_g, lp_g) = ch_248k.choose_with_logprob(pos, &[], &row).unwrap();
            assert_eq!(
                row.logits_reads.get(),
                0,
                "peaked 248K sampled choose_with_logprob must do ZERO full-vocab reads"
            );
            let (tok_r, lp_r) = ref_248k.choose_with_logprob(pos, &[], &row).unwrap();
            assert_eq!(tok_g, tok_r, "pos {pos}: sampled token mismatch");
            let lp_g = lp_g.expect("fast lp");
            let lp_r = lp_r.expect("ref lp");
            assert!(
                (lp_g.logprob - lp_r.logprob).abs() <= 1e-5,
                "pos {pos}: logprob diff {:e}",
                (lp_g.logprob - lp_r.logprob).abs()
            );
            row.logits_reads.set(0);
        }
    }
}
