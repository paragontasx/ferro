//! Qwen4 (`Qwen4-35B-A3B`) serving core, DFlash2 speculative decoding (`Pin::QWEN4_35B_A3B`),
//! preflight memory bill, and CLI `preflight`/`load` entry points over
//! `model_qwen4::Qwen4Model<gpu_rt::MetalBackend>`.

#![forbid(unsafe_code)]

use std::cell::OnceCell;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use dflash::{
    ChainSource, DeviceWeights, Discovery, DraftBufs, DrafterWeightDtype, GpuDrafter, GpuRing,
    Kit as DFlashKit, Loaded as LoadedDrafter, Pin, TargetFacts, ring_bytes_per_token,
};
use gpu_rt::{Backend, MetalBackend, metal};
use model_qwen4::{
    AdmissionReport, AdmitOpts, EncodedImage, GIB, KvDtype as Qwen4KvDtype, MAX_VERIFY_CHAIN_ROWS,
    MIB, PleMode as Qwen4PleMode, Qwen4Bill, Qwen4BillParams, Qwen4Config, Qwen4DraftTarget,
    Qwen4Error, Qwen4LoadOpts, Qwen4Model, Qwen4RecurrentSnapshot, Qwen4State, Qwen4TapBufs,
    Qwen4TapMode, Qwen4VerifyStep, RgbImage, TextConfig, admit_dir, bill_from_report,
    compute_3d_position_ids,
};

use crate::cli::KvDtype;
use crate::exit::{EXIT_ERR, EXIT_NO_FIT, EXIT_PACK_REFUSED, EXIT_USAGE};
use crate::load::LoadArgs;
use crate::mem::Bill;
use crate::preflight::{self, PreflightArgs};
use crate::seam::{
    Core, CoreError, CoreInfo, Keep, MediaItem, Row, Run, SpecStep, Step, WalkNext, WalkOutcome,
    WalkStep,
};

/// Default DeltaNet / QSA internal chunk size for [`Qwen4Model`] prefill (matches
/// [`QWEN4_CORE_CHUNK`] so 512-token scheduler ticks run in one NAX + bucketed-MoE batch).
pub const QWEN4_MODEL_CHUNK: u32 = 512;

/// Maximum prompt rows handed to `Qwen4Core::prefill` per scheduler tick.
pub const QWEN4_CORE_CHUNK: u32 = 512;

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

/// Exact device bytes billed for an admitted DFlash2 drafter: device weights (BF16 or INT8)
/// plus per-slot sliding-window K/V ring buffers across `slots` slots.
pub fn drafter_bill_bytes(loaded: &LoadedDrafter, dtype: DrafterWeightDtype, slots: u32) -> u64 {
    let weight_bytes = loaded.device_weight_bytes(dtype);
    let ring_per_slot =
        (loaded.config.ring_rows() as u64) * (ring_bytes_per_token(&loaded.config) as u64);
    weight_bytes.saturating_add(u64::from(slots.max(1)).saturating_mul(ring_per_slot))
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

/// Compute activation scratch + runtime safety margin bytes for a Qwen4 config (`PLAN §2.3`).
///
/// Full-scale `35B-A3B` profiles use the locked `PLAN §2.3` margins (`1.20`–`2.50 GiB`); compact
/// synthetic toy configs scale proportionally to their geometry so toy preflight tests accurately
/// reflect real memory needs.
pub fn scratch_and_safety_bytes(
    tc: &TextConfig,
    max_ctx: u32,
    ple_mode: Qwen4PleMode,
    core_bytes: u64,
    max_chunk: u32,
) -> u64 {
    if tc.num_hidden_layers >= 20 && tc.hidden_size >= 1024 {
        let gib_mult = if max_ctx > 262_144 {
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
        (gib_mult * GIB as f64).round() as u64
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
        // Compact 32G Vision/Draft profile (`PLAN §2.3` P2): 1.30 GiB scratch margin.
        scratch_and_safety_bytes = (1.30 * GIB as f64).round() as u64;
    }
    Qwen4BillParams {
        slots: slots.max(1),
        max_context: max_ctx.max(1),
        kv_dtype,
        ple_mode,
        include_vision,
        include_drafter,
        scratch_and_safety_bytes,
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
    let has_drafter = loaded_df.is_some();
    let params = bill_params_for_with_drafter(
        &report,
        slots,
        max_ctx,
        kv_dtype,
        ple_mode,
        QWEN4_MODEL_CHUNK,
        has_drafter,
    );
    let bill = bill_from_report(&report, drafter_bytes, params);
    let mut largest = match largest_gpu_buffer(dir, &report, ple_mode) {
        Ok(n) => n,
        Err(msg) => {
            eprintln!("hivengine preflight: {msg}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    if let Some(ref ld) = loaded_df {
        for t in &ld.manifest.tensors {
            let t_bytes = 2 * t.shape.iter().product::<u64>();
            largest = largest.max(t_bytes);
        }
    }

    const GIB_F: f64 = GIB as f64;
    const MIB_F: f64 = MIB as f64;
    println!(
        "plan: model_type={} dialect={:?} weights={:?} ple={:?} ({}) kv={} slots={} ctx={}",
        report.config.model_type,
        report.dialect,
        report.weight_format,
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
    let has_drafter = loaded_df.is_some();
    let secs_admit = t_admit.elapsed().as_secs_f64();

    let params = bill_params_for_with_drafter(
        &report,
        1,
        max_ctx,
        kv_dtype,
        ple_mode,
        QWEN4_MODEL_CHUNK,
        has_drafter,
    );
    let bill = bill_from_report(&report, drafter_bytes, params);
    let mut largest = match largest_gpu_buffer(&args.model, &report, ple_mode) {
        Ok(n) => n,
        Err(msg) => {
            eprintln!("hivengine load: {msg}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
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
        max_chunk: QWEN4_MODEL_CHUNK,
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
            let (df_cfg, _) = loaded.into_parts_releasing_pages();
            let kit = DFlashKit::new(Arc::clone(model.ops()));
            Some(GpuDrafter::new(kit, df_cfg, dw))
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

/// Read-only logits row view over a [`Qwen4State`] supporting 4-byte GPU argmax and lazy host
/// FP32 logits readback.
struct Qwen4Row<'a> {
    model: &'a Qwen4Model<MetalBackend>,
    state: &'a Qwen4State<MetalBackend>,
    logits: OnceCell<Vec<f32>>,
}

impl<'a> Qwen4Row<'a> {
    fn new(model: &'a Qwen4Model<MetalBackend>, state: &'a Qwen4State<MetalBackend>) -> Self {
        Self {
            model,
            state,
            logits: OnceCell::new(),
        }
    }
}

impl Row for Qwen4Row<'_> {
    fn argmax(&self) -> Result<u32, CoreError> {
        self.model
            .argmax(self.state)
            .map_err(|e| CoreError::Backend(e.to_string()))
    }

    fn logits(&self) -> Result<&[f32], CoreError> {
        if let Some(v) = self.logits.get() {
            return Ok(v.as_slice());
        }
        let v = self
            .model
            .logits_f32(self.state)
            .map_err(|e| CoreError::Backend(e.to_string()))?;
        let _ = self.logits.set(v);
        Ok(self.logits.get().expect("logits just set").as_slice())
    }
}

/// Read-only logits row view over one row of a multi-token [`Qwen4VerifyStep`]: uses the
/// precomputed GPU argmax (zero extra GPU work) and lazily reads FP32 logits for sampling.
struct Qwen4VerifyRow<'a> {
    model: &'a Qwen4Model<MetalBackend>,
    verify: &'a Qwen4VerifyStep<MetalBackend>,
    row_idx: u32,
    logits: OnceCell<Vec<f32>>,
}

impl<'a> Qwen4VerifyRow<'a> {
    fn new(
        model: &'a Qwen4Model<MetalBackend>,
        verify: &'a Qwen4VerifyStep<MetalBackend>,
        row_idx: u32,
    ) -> Self {
        Self {
            model,
            verify,
            row_idx,
            logits: OnceCell::new(),
        }
    }
}

impl Row for Qwen4VerifyRow<'_> {
    fn argmax(&self) -> Result<u32, CoreError> {
        self.verify.argmax(self.row_idx).ok_or_else(|| {
            CoreError::Backend(format!("missing verify argmax row {}", self.row_idx))
        })
    }

    fn logits(&self) -> Result<&[f32], CoreError> {
        if let Some(v) = self.logits.get() {
            return Ok(v.as_slice());
        }
        let v = self
            .verify
            .logits_row_f32(self.model.backend().as_ref(), self.row_idx)
            .map_err(|e| CoreError::Backend(e.to_string()))?;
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
    plain_ticks: u64,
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
    kind: Qwen4DraftKind,
}

impl Qwen4SlotDraft {
    fn new_gpu(
        model: &Qwen4Model<MetalBackend>,
        state: &Qwen4State<MetalBackend>,
        drafter: Arc<GpuDrafter<MetalBackend>>,
    ) -> Result<Self, Qwen4Error> {
        let bk = model.backend();
        let ring = drafter.new_ring()?;
        let tap_rows = model.opts().max_chunk.max(MAX_VERIFY_CHAIN_ROWS as u32);
        let taps = Qwen4TapBufs::for_drafter(bk.as_ref(), &drafter.cfg, tap_rows)?;
        let bufs = Box::new(DraftBufs::alloc(bk.as_ref(), &drafter.cfg)?);
        let snap = model.alloc_recurrent_snapshot(state)?;
        Ok(Self {
            enabled: true,
            stats: Qwen4SpecStats::default(),
            snap,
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
        match &mut self.kind {
            Qwen4DraftKind::Gpu { ring, .. } => ring.clear(),
            Qwen4DraftKind::Host { source } => source.on_begin(prompt_len),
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
    /// Precomputed 3D mRoPE `[t, h, w]` positions across `prompt_ids` when images are present.
    pos3d: Option<Vec<[u32; 3]>>,
    /// Exact next text `rope_pos` after the entire multimodal prompt finishes prefill.
    final_rope_pos: u32,
}

/// Serving [`Core`] implementation backed by [`Qwen4Model<MetalBackend>`] with optional DFlash2
/// GPU or host speculative decoding.
pub struct Qwen4Core {
    model: Qwen4Model<MetalBackend>,
    slots: Vec<Qwen4Slot>,
    info: CoreInfo,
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
                final_rope_pos: 0,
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
        })
    }

    pub fn model(&self) -> &Qwen4Model<MetalBackend> {
        &self.model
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

    fn slot_mut(&mut self, slot: usize) -> Result<&mut Qwen4Slot, CoreError> {
        self.slots.get_mut(slot).ok_or(CoreError::InvalidSlot(slot))
    }

    fn feed_pending(&mut self, slot: usize) -> Result<(), CoreError> {
        let ctx_size = self.info.ctx_size;
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(CoreError::InvalidSlot(slot))?;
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
                    .decode_step_with_ring(&mut s.state, tok, drafter, ring, taps)
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
            } else {
                self.model
                    .decode_step(&mut s.state, tok)
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
            }
        }
        Ok(())
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), CoreError> {
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(CoreError::InvalidSlot(slot))?;
        self.model
            .reset_state(&mut s.state)
            .map_err(|e| CoreError::Backend(e.to_string()))?;
        s.pending = None;
        s.active = false;
        s.prompt_ids.clear();
        s.encoded_media.clear();
        s.pos3d = None;
        s.final_rope_pos = 0;
        if let Some(d) = &mut s.draft {
            d.on_reset();
        }
        Ok(())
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
        Ok(())
    }

    fn begin(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
        self.reset_slot(slot)?;
        let s = self.slot_mut(slot)?;
        s.active = true;
        s.prompt_ids.clear();
        s.prompt_ids.extend_from_slice(prompt);
        if let Some(d) = &mut s.draft {
            d.on_begin(prompt.len());
        }
        Ok(0)
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], last: bool) -> Result<(), CoreError> {
        if ids.is_empty() {
            if last && let Some(s) = self.slots.get_mut(slot) {
                s.encoded_media.clear();
                s.pos3d = None;
                s.prompt_ids.clear();
            }
            return Ok(());
        }
        let ctx_size = self.info.ctx_size;
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(CoreError::InvalidSlot(slot))?;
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
        if let Some(ref pos3d_all) = s.pos3d {
            let p0 = s.state.seq_len() as usize;
            let p1 = p0 + ids.len();
            if p1 > pos3d_all.len() {
                return Err(CoreError::Backend(format!(
                    "slot {slot}: multimodal prefill range {p0}..{p1} exceeds prompt len {}",
                    pos3d_all.len()
                )));
            }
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
                        ids,
                        chunk_pos3d,
                        next_rope,
                        &abs_placements,
                        last,
                        drafter,
                        ring,
                        taps,
                    )
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
            } else {
                self.model
                    .prefill_slice_with_pos3d(
                        &mut s.state,
                        ids,
                        chunk_pos3d,
                        next_rope,
                        &abs_placements,
                        last,
                    )
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
            }
            if last {
                s.encoded_media.clear();
                s.pos3d = None;
                s.prompt_ids.clear();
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
                .prefill_with_ring(&mut s.state, ids, last, drafter, ring, taps)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
        } else {
            self.model
                .prefill(&mut s.state, ids)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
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
                self.feed_pending(slot)?;
                let s = self.slots.get(slot).ok_or(CoreError::InvalidSlot(slot))?;
                if !s.state.has_logits() {
                    return Err(CoreError::NoLogits(slot));
                }
                let row = Qwen4Row::new(&self.model, &s.state);
                let tok = chooser.choose(pos, prior, &row)?;
                self.slot_mut(slot)?.pending = Some(tok);
                Ok(vec![tok])
            }
        }
    }

    fn decode_walk(&mut self, slot: usize, step: WalkStep<'_>) -> Result<WalkOutcome, CoreError> {
        let ctx_size = self.info.ctx_size;
        let vocab_rows = self.info.vocab_rows;

        let armed = {
            let s = self.slots.get(slot).ok_or(CoreError::InvalidSlot(slot))?;
            s.draft.as_ref().is_some_and(|d| d.enabled) && step.draft
        };
        if !armed {
            self.feed_pending(slot)?;
            let s = self.slots.get(slot).ok_or(CoreError::InvalidSlot(slot))?;
            if !s.state.has_logits() {
                return Err(CoreError::NoLogits(slot));
            }
            let row = Qwen4Row::new(&self.model, &s.state);
            let tok = step.chooser.choose(step.pos, step.prior, &row)?;
            let _ = step.walk.decided(tok);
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
                    if !s.state.has_logits() {
                        return Err(CoreError::NoLogits(slot));
                    }
                    let row = Qwen4Row::new(&self.model, &s.state);
                    let r = step.chooser.choose(next_pos, &prior_ext, &row)?;
                    let wn = step.walk.decided(r);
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
        let ctx_room_for_drafts = (ctx_size - u64::from(have) - 1) as usize;
        let budget_for_drafts = (rem_budget as usize).saturating_sub(1);
        let max_m = d
            .max_draft()
            .min(ctx_room_for_drafts)
            .min(budget_for_drafts);

        // 2. Propose `1..=max_m` draft tokens (or fall back to a plain 1-token feed if `max_m == 0`).
        let mut drafts: Vec<u32> = if max_m == 0 {
            Vec::new()
        } else {
            match &mut d.kind {
                Qwen4DraftKind::Gpu {
                    drafter,
                    ring,
                    bufs,
                    ..
                } => {
                    let target = Qwen4DraftTarget::from_drafter_cfg(&self.model, &drafter.cfg);
                    let (toks, _wall) = drafter
                        .draft_chain_into(&target, ring, bufs, root, u64::from(have), max_m)
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                    toks
                }
                Qwen4DraftKind::Host { source } => source.propose(root, u64::from(have), max_m),
            }
        };
        // Truncate before any invalid token ID (protects against adversarial host draft sources).
        if let Some(bad_idx) = drafts.iter().position(|&t| t >= vocab_rows) {
            drafts.truncate(bad_idx);
        }
        drafts.truncate(max_m);

        if drafts.is_empty() {
            // Plain 1-token feed of `root` (keeping GPU drafter ring up to date).
            match &mut d.kind {
                Qwen4DraftKind::Gpu {
                    drafter,
                    ring,
                    taps,
                    ..
                } => {
                    self.model
                        .decode_step_with_ring(&mut s.state, root, drafter, ring, taps)
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                }
                Qwen4DraftKind::Host { .. } => {
                    self.model
                        .decode_step(&mut s.state, root)
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                }
            }
            let row = Qwen4Row::new(&self.model, &s.state);
            let tok = step.chooser.choose(next_pos, &prior_ext, &row)?;
            let _ = step.walk.decided(tok);
            delivered.push(tok);
            s.pending = Some(tok);
            d.stats.plain_ticks = d.stats.plain_ticks.saturating_add(1);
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
            Qwen4DraftKind::Gpu { taps, .. } => self
                .model
                .verify_chain_into(&mut s.state, &mut d.snap, &verify_tokens, Some(taps))
                .map_err(|e| CoreError::Backend(e.to_string()))?,
            Qwen4DraftKind::Host { .. } => self
                .model
                .verify_chain_into(&mut s.state, &mut d.snap, &verify_tokens, None)
                .map_err(|e| CoreError::Backend(e.to_string()))?,
        };

        // 4. Sequential lossless acceptance walk: `chooser` + `walk.decided` in strict position order.
        let mut accepted: usize = 0;
        let mut keep: usize = 1;
        let mut last_decided: u32 = root;
        let mut early_stop = false;

        for (j, &draft_tok) in drafts.iter().enumerate() {
            let row = Qwen4VerifyRow::new(&self.model, &verify, j as u32);
            let chosen = step.chooser.choose(next_pos, &prior_ext, &row)?;
            let wn = step.walk.decided(chosen);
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
            let row = Qwen4VerifyRow::new(&self.model, &verify, drafts.len() as u32);
            let bonus = step.chooser.choose(next_pos, &prior_ext, &row)?;
            let _ = step.walk.decided(bonus);
            delivered.push(bonus);
            last_decided = bonus;
            keep = verify_tokens.len();
        }

        // 5. Commit accepted prefix (zero-matmul recurrent-only replay on partial accept; zero
        //    rollback on full accept) fused with GPU drafter ring append in one command buffer.
        match &mut d.kind {
            Qwen4DraftKind::Gpu {
                drafter,
                ring,
                taps,
                ..
            } => {
                self.model
                    .commit_accepted_with_ring(
                        &mut s.state,
                        &d.snap,
                        have,
                        &verify_tokens[..keep],
                        drafter,
                        ring,
                        taps,
                    )
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
            }
            Qwen4DraftKind::Host { .. } => {
                self.model
                    .commit_accepted(&mut s.state, &d.snap, have, &verify_tokens[..keep])
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
            }
        }

        s.pending = Some(last_decided);
        let drafted_u64 = drafts.len() as u64;
        let accepted_u64 = accepted as u64;
        d.stats.rounds = d.stats.rounds.saturating_add(1);
        d.stats.drafted = d.stats.drafted.saturating_add(drafted_u64);
        d.stats.accepted = d.stats.accepted.saturating_add(accepted_u64);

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

    fn end(&mut self, slot: usize, _keep: Keep) -> Result<(), CoreError> {
        self.reset_slot(slot)
    }

    fn held(&self, slot: usize) -> u64 {
        self.slots
            .get(slot)
            .map_or(0, |s| u64::from(s.state.seq_len()))
    }

    fn media(&mut self, slot: usize, items: &[MediaItem]) -> Result<(), CoreError> {
        if slot >= self.slots.len() {
            return Err(CoreError::InvalidSlot(slot));
        }
        {
            let s = &mut self.slots[slot];
            s.encoded_media.clear();
            s.pos3d = None;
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
        let mut encoded = Vec::with_capacity(items.len());
        let mut grids = Vec::with_capacity(items.len());
        let mut prev_end = 0u64;

        for item in items {
            let expected_rgb = (item.rows as usize)
                .saturating_mul(item.cols as usize)
                .saturating_mul(3);
            let expected_rgba = (item.rows as usize)
                .saturating_mul(item.cols as usize)
                .saturating_mul(4);
            let rgb = if item.pixels.len() == expected_rgb {
                RgbImage::from_rgb(item.rows, item.cols, item.pixels.clone())
            } else if item.pixels.len() == expected_rgba {
                RgbImage::from_rgba(item.rows, item.cols, &item.pixels)
            } else {
                return Err(CoreError::Backend(format!(
                    "slot {slot}: unexpected image pixel byte count {} for {}x{}",
                    item.pixels.len(),
                    item.rows,
                    item.cols
                )));
            }
            .map_err(|e| CoreError::Backend(e.to_string()))?;

            let enc = self
                .model
                .encode_image(&rgb)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
            let span_end = item.first_pos.saturating_add(u64::from(enc.num_tokens));
            if item.first_pos < prev_end || span_end > ctx_size {
                return Err(CoreError::Backend(format!(
                    "slot {slot}: image span {}..{span_end} out of order or exceeds ctx {ctx_size}",
                    item.first_pos
                )));
            }
            prev_end = span_end;
            grids.push(enc.grid_thw);
            encoded.push((item.first_pos as u32, enc));
        }

        let cfg = self.model.config();
        let s = &mut self.slots[slot];
        if !s.prompt_ids.is_empty() {
            let ([pt, ph, pw], final_rope_pos) = compute_3d_position_ids(
                &s.prompt_ids,
                cfg.image_token_id,
                cfg.video_token_id,
                &grids,
                vc.spatial_merge_size,
                0,
            )
            .map_err(|e| CoreError::Backend(e.to_string()))?;
            let pos3d: Vec<[u32; 3]> = (0..s.prompt_ids.len())
                .map(|i| [pt[i], ph[i], pw[i]])
                .collect();
            s.pos3d = Some(pos3d);
            s.final_rope_pos = final_rope_pos;
        }
        s.encoded_media = encoded;
        Ok(())
    }
}
