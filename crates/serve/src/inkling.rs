//! Inkling 2 Mini HR-NAX packs in `serve`: open and admit, memory billing (`model_inkling2::bill`),
//! preflight printout, streamed Metal upload, serving core construction, and CLI subcommands
//! (`preflight`, `load`, `generate`, `agree`).
//!
//! What is loaded: every `model.llm.*` and `model.visual.*` tensor through `model_inkling2::HrnaxPackSource`
//! (the trunk shards, streamed straight from the mapped files). `mtp.safetensors` is never opened for data
//! (the pack reader lists it as skipped). The optional DFlash2 drafter (`dflash2/`) is discovered,
//! billed, and loaded when present unless `--no-drafter` is passed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use chat::family::inkling2::{Inkling2, TOK_IMAGE_PLACEHOLDER};
use chat::output::OutputConfig;
use chat::sampler::Sampler;
use chat::types::{Event, Next, Params};
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_eval::capture::Capture;
use hrnax_eval::metrics::{Aggregator, Counters, relative_rms};
use hrnax_format::{HrnaxConfig, HrnaxPack};
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::{Cx, Uploader};
use model_inkling2::bill::{self, Bill, DrafterFacts, Params as BillParams};
use model_inkling2::vision::{
    self, MAX_SIDE, Rgb, Tiles, VisionScratch, VisionTower, image_tokens, tower_rows,
};
use model_inkling2::{
    Config, HrnaxPackSource, Input, Logits, Model, ModelOpts, RowPatch, Slot, TextConfig,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::evalcmd::AgreeArgs;
use crate::generate::GenerateArgs;
use crate::http::PromptKit;
use crate::load::LoadArgs;
use crate::mem;
use crate::preflight::{self, PreflightArgs};
use crate::seam::Core;

/// The model is Inkling 2: `config.json` says `inkling2_loop` (EI-D4).
pub fn is_inkling(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("model_type")?.as_str().map(str::to_owned))
        .is_some_and(|m| m == model_inkling2::MODEL_TYPE)
}

/// True when `dir/config.json` declares `quantization_config.quant_method == "hrnax"`.
pub fn is_hrnax_config(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| {
            v.get("quantization_config")?
                .get("quant_method")?
                .as_str()
                .map(|s| s == "hrnax")
        })
        .unwrap_or(false)
}

/// True once `InklingCore` (T17b) is wired into [`core_for`]; until then `--serve` refuses an Inkling pack before
/// the listener (exit 78). The by-hand commands do not need it.
pub const CORE_BUILT: bool = true;

/// The serving core over a loaded Inkling 2 model and vision tower.
///
/// The vision workspace is bounded by `min(image_tokens(4096, 4096), ctx)` (images with more
/// tokens than `ctx` are rejected as `context_length_exceeded` before reaching `Core::media`).
pub fn core_for(
    model: Model<MetalBackend>,
    vision: VisionTower<MetalBackend>,
    ctx: u64,
    slots: usize,
    defined_vocab: u32,
    stop_ids: Vec<u32>,
) -> Result<Box<dyn Core>, String> {
    core_for_with_drafter(model, vision, ctx, slots, defined_vocab, stop_ids, None)
}

/// Serving-time prefix cache options passed into [`crate::inkling_core::InklingCore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InklingPrefixOpts {
    /// Boundary token id (e.g. `<|message_user|>`) before which a pinned early anchor checkpoint is saved.
    pub anchor_token: Option<u32>,
    /// Checkpoint and reuse decoded token rows across turns (default on in `--serve`; off in
    /// `core_for*` unless enabled).
    pub reuse_decode_prefix: bool,
    /// `(thinking_open_id, end_message_id)` for saving a mid-decode checkpoint after thinking closes.
    pub thinking_tokens: Option<(u32, u32)>,
}

/// [`core_for`] with an optional loaded [`dflash::GpuDrafter`].
pub fn core_for_with_drafter(
    model: Model<MetalBackend>,
    vision: VisionTower<MetalBackend>,
    ctx: u64,
    slots: usize,
    defined_vocab: u32,
    stop_ids: Vec<u32>,
    drafter: Option<Arc<dflash::GpuDrafter<MetalBackend>>>,
) -> Result<Box<dyn Core>, String> {
    core_for_with_opts(
        model,
        vision,
        ctx,
        slots,
        defined_vocab,
        stop_ids,
        drafter,
        InklingPrefixOpts::default(),
    )
}

/// [`core_for_with_drafter`] with explicit prefix-cache options (pinned anchor + opt-in decode reuse).
#[allow(clippy::too_many_arguments)]
pub fn core_for_with_opts(
    model: Model<MetalBackend>,
    vision: VisionTower<MetalBackend>,
    ctx: u64,
    slots: usize,
    defined_vocab: u32,
    stop_ids: Vec<u32>,
    drafter: Option<Arc<dflash::GpuDrafter<MetalBackend>>>,
    prefix: InklingPrefixOpts,
) -> Result<Box<dyn Core>, String> {
    inkling_core_for_with_opts(
        model,
        vision,
        ctx,
        slots,
        defined_vocab,
        stop_ids,
        drafter,
        prefix,
    )
    .map(|c| Box::new(c) as Box<dyn Core>)
}

/// Concrete [`crate::inkling_core::InklingCore`] constructor (lets `boot` attach the disk tier
/// after `warm_up` so warm-up stays unseen by the disk cache).
#[allow(clippy::too_many_arguments)]
pub fn inkling_core_for_with_opts(
    model: Model<MetalBackend>,
    vision: VisionTower<MetalBackend>,
    ctx: u64,
    slots: usize,
    defined_vocab: u32,
    stop_ids: Vec<u32>,
    drafter: Option<Arc<dflash::GpuDrafter<MetalBackend>>>,
    prefix: InklingPrefixOpts,
) -> Result<crate::inkling_core::InklingCore, String> {
    let b = Arc::clone(model.cx.backend());
    let max_tokens = image_tokens(MAX_SIDE, MAX_SIDE)
        .min(u32::try_from(ctx).unwrap_or(u32::MAX))
        .max(1);
    let scratch = VisionScratch::new(&b, &vision.cfg, max_tokens, Tiles::default())
        .map_err(|e| e.to_string())?;
    let policy = model_inkling2::ckpt::Policy::for_kv(model.opts.kv);
    let core = match drafter {
        Some(d) => crate::inkling_core::InklingCore::with_drafter(
            model,
            ctx,
            slots,
            defined_vocab,
            stop_ids,
            policy,
            d,
        ),
        None => crate::inkling_core::InklingCore::new(model, ctx, slots, defined_vocab, stop_ids),
    };
    core.and_then(|c| c.with_vision(vision, scratch))
        .map(|c| {
            let mut c = c
                .with_anchor_token(prefix.anchor_token)
                .with_reuse_decode_prefix(prefix.reuse_decode_prefix);
            if let Some((open, end)) = prefix.thinking_tokens {
                c = c.with_thinking_tokens(open, end);
            }
            c
        })
        .map_err(|e| e.to_string())
}

/// An opened, admitted Inkling 2 `hrnax-v1` pack.
pub struct Opened {
    pub dir: PathBuf,
    pub pack: HrnaxPack,
    pub qcfg: HrnaxConfig,
    pub cfg: Config,
    pub text: TextConfig,
    /// A toy pack (its config was read without pins; `testkit` builds only).
    pub toy: bool,
}

/// The config of `dir`: pinned for `hrnax-v1` (`quant_method == "hrnax"`). A `testkit` build of
/// `model-inkling2` (tests) reads a toy pack's unpinned config beside its marker; the release
/// binary never does.
fn read_config(dir: &Path) -> Result<(Config, TextConfig, bool), String> {
    let text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("config.json: {e}"))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
    let (cfg, toy) = match Config::from_json(&text) {
        Ok(c) => (c, false),
        Err(_) if model_inkling2::TOY_READS && dir.join(model_inkling2::TOY_MARKER).is_file() => (
            Config::parse(&text).map_err(|e| format!("config.json: {e}"))?,
            true,
        ),
        Err(e) => return Err(format!("config.json: {e}")),
    };
    let tc = TextConfig::from_json(&v["text_config"]).map_err(|e| format!("config.json: {e}"))?;
    Ok((cfg, tc, toy))
}

/// Open, strictly admit under `hrnax-v1`, parse and pin the config, and validate the Inkling 2 pack.
pub fn open(dir: &Path) -> Result<Opened, String> {
    let (cfg, text, toy) = read_config(dir)?;
    let pack = HrnaxPack::open(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    model_inkling2::pack::validate_hrnax_pack(&cfg, &pack).map_err(|e| e.to_string())?;
    let qcfg = pack
        .config()
        .cloned()
        .ok_or_else(|| format!("{}: hrnax pack missing quantization_config", dir.display()))?;
    Ok(Opened {
        dir: dir.to_path_buf(),
        pack,
        qcfg,
        cfg,
        text,
        toy,
    })
}

/// Optional CLI precision overrides (`--kv-dtype`, `--act-dtype`, `--drafter-dtype`); `None` uses
/// the pack's default (`f32`/`f32` on N1 packs with BF16 attention, `bf16`/`f16` on Q1/N0 packs; `i8` drafter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrecisionArgs {
    pub kv_dtype: Option<crate::cli::KvDtype>,
    pub act_dtype: Option<crate::cli::ActDtype>,
    pub drafter_dtype: Option<crate::cli::DrafterDtype>,
}

/// Resolves [`ModelOpts`] for `pack`, applying any explicit CLI overrides.
pub fn resolve_model_opts(pack: &HrnaxPack, prec: PrecisionArgs) -> ModelOpts {
    let mut opts = ModelOpts::default_for_pack(pack);
    if let Some(kv) = prec.kv_dtype {
        opts.kv = kv.to_elem();
    }
    if let Some(act) = prec.act_dtype {
        opts.act = act.to_elem();
    }
    opts
}

pub fn kv_bits_of(elem: Elem) -> u32 {
    match elem {
        Elem::U8 => 8,
        Elem::F32 => 32,
        _ => 16,
    }
}

pub fn kv_name_of(elem: Elem) -> &'static str {
    match elem {
        Elem::U8 => "q8",
        Elem::F16 => "f16",
        Elem::F32 => "f32",
        _ => "bf16",
    }
}

pub fn act_name_of(elem: Elem) -> &'static str {
    match elem {
        Elem::F32 => "f32",
        _ => "f16",
    }
}

/// The serving parameters of the bill: vision billed, the drafter when `dflash2/` is present.
pub fn bill_params(
    dir: &Path,
    ctx: u64,
    slots: u64,
    no_drafter: bool,
) -> Result<BillParams, String> {
    bill_params_with_kv(dir, ctx, slots, no_drafter, 16)
}

/// [`bill_params`] with explicit `kv_bits` (16 for BF16, 32 for F32), `act_f32`, and `drafter_int8`.
pub fn bill_params_with_precision_and_drafter(
    dir: &Path,
    ctx: u64,
    slots: u64,
    no_drafter: bool,
    kv_bits: u32,
    act_f32: bool,
    drafter_int8: bool,
) -> Result<BillParams, String> {
    bill_params_full(
        dir,
        ctx,
        slots,
        no_drafter,
        kv_bits,
        act_f32,
        drafter_int8,
        crate::cli::DEFAULT_PREFILL_CHUNK,
    )
}

/// [`bill_params_with_precision_and_drafter`] with explicit `prefill_chunk` (`2048` or `4096`).
#[allow(clippy::too_many_arguments)]
pub fn bill_params_full(
    dir: &Path,
    ctx: u64,
    slots: u64,
    no_drafter: bool,
    kv_bits: u32,
    act_f32: bool,
    drafter_int8: bool,
    prefill_chunk: u32,
) -> Result<BillParams, String> {
    let ddir = dir.join("dflash2");
    let drafter = if !no_drafter && ddir.symlink_metadata().is_ok() {
        Some(
            DrafterFacts::read_with_dtype(&ddir, drafter_int8)
                .map_err(|e| format!("dflash2: {e}"))?,
        )
    } else {
        None
    };
    Ok(BillParams {
        ctx,
        slots,
        kv_bits,
        act_f32,
        vision: true,
        drafter,
        prefill_chunk,
    })
}

/// [`bill_params`] with an explicit `kv_bits` (16 for BF16, 32 for F32) and `act_f32` flag.
pub fn bill_params_with_precision(
    dir: &Path,
    ctx: u64,
    slots: u64,
    no_drafter: bool,
    kv_bits: u32,
    act_f32: bool,
) -> Result<BillParams, String> {
    bill_params_with_precision_and_drafter(dir, ctx, slots, no_drafter, kv_bits, act_f32, true)
}

/// [`bill_params`] with an explicit `kv_bits` (16 for BF16, 32 for F32).
pub fn bill_params_with_kv(
    dir: &Path,
    ctx: u64,
    slots: u64,
    no_drafter: bool,
    kv_bits: u32,
) -> Result<BillParams, String> {
    bill_params_with_precision(dir, ctx, slots, no_drafter, kv_bits, false)
}

/// The family's bill of `op` at `ctx` × `slots` using the pack's default precision.
pub fn bill_of(op: &Opened, ctx: u64, slots: u64) -> Result<Bill, String> {
    bill_of_opts(op, ctx, slots, false)
}

/// [`bill_of`] with an explicit `no_drafter` flag (uses the pack's default precision).
pub fn bill_of_opts(op: &Opened, ctx: u64, slots: u64, no_drafter: bool) -> Result<Bill, String> {
    let opts = ModelOpts::default_for_pack(&op.pack);
    bill_of_precision(op, ctx, slots, no_drafter, opts)
}

/// [`bill_of_opts`] with explicit resolved [`ModelOpts`] (`kv` and `act` precision drive KV, checkpoint, and scratch sizing).
pub fn bill_of_precision(
    op: &Opened,
    ctx: u64,
    slots: u64,
    no_drafter: bool,
    opts: ModelOpts,
) -> Result<Bill, String> {
    bill_of_precision_and_drafter(op, ctx, slots, no_drafter, opts, true)
}

/// [`bill_of_precision`] with explicit `drafter_int8` (`true` = INT8 drafter + optional hot head).
pub fn bill_of_precision_and_drafter(
    op: &Opened,
    ctx: u64,
    slots: u64,
    no_drafter: bool,
    opts: ModelOpts,
    drafter_int8: bool,
) -> Result<Bill, String> {
    bill_of_precision_drafter_chunk(
        op,
        ctx,
        slots,
        no_drafter,
        opts,
        drafter_int8,
        crate::cli::DEFAULT_PREFILL_CHUNK,
    )
}

/// [`bill_of_precision_and_drafter`] with explicit `prefill_chunk` (`<= 2048` vs `> 2048`).
pub fn bill_of_precision_drafter_chunk(
    op: &Opened,
    ctx: u64,
    slots: u64,
    no_drafter: bool,
    opts: ModelOpts,
    drafter_int8: bool,
    prefill_chunk: u32,
) -> Result<Bill, String> {
    let params = bill_params_full(
        &op.dir,
        ctx,
        slots,
        no_drafter,
        kv_bits_of(opts.kv),
        opts.act == gpu_rt::Elem::F32,
        drafter_int8,
        prefill_chunk,
    )?;
    bill::bill_hrnax_elem(&op.cfg, &op.text, &op.pack, &params, opts.kv)
}

fn largest_buffer_of(op: &Opened) -> u64 {
    bill::largest_buffer_hrnax(&op.pack)
}

/// The bill summarized into four totals for the preflight decision.
pub fn as_mem_bill(b: &Bill) -> mem::Bill {
    let weights = b.sum_of("weights.") + b.sum_of("drafter.weights");
    let state = b.sum_of("kv.") + b.sum_of("drafter.rings") + b.sum_of("checkpoints");
    let scratch = b.sum_of("scratch.");
    let safety = b.sum_of("safety");
    mem::Bill {
        weights,
        state,
        scratch,
        safety,
        required: b.total(),
    }
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// Lines about what is skipped and what is loaded.
fn plan_lines(op: &Opened, opts: ModelOpts) -> Vec<String> {
    let mut out = Vec::new();
    for s in op.pack.pack().skipped() {
        out.push(format!(
            "skipped: {} ({} tensors, {:.2} GiB): {}; never opened for data",
            s.file_name,
            s.tensors,
            gib(s.file_len),
            s.reason
        ));
    }
    let s = op.pack.summary();
    let t8_layers: Vec<u32> = op.qcfg.t8_expert_layers.iter().copied().collect();
    let mut parts = Vec::new();
    if s.t4_expert_banks > 0 || (t8_layers.is_empty() && !op.qcfg.is_v3()) {
        parts.push(format!("T4 experts ({})", s.t4_expert_banks));
    }
    if !t8_layers.is_empty() {
        parts.push(format!(
            "T8 experts ({}, layers {:?})",
            s.t8_expert_banks, t8_layers
        ));
    }
    if op.qcfg.is_v3() {
        let layers_of = |t: hrnax_format::ExpertTier| -> Vec<u32> {
            (0..op.text.layers as u32)
                .filter(|&l| op.qcfg.expert_tier(l) == Some(t))
                .collect()
        };
        let nv = layers_of(hrnax_format::ExpertTier::Nvfp4);
        if !nv.is_empty() {
            parts.push(format!(
                "NVFP4 experts ({}, layers {nv:?})",
                s.nvfp4_expert_banks
            ));
        }
        let mx = layers_of(hrnax_format::ExpertTier::Mxfp8);
        if !mx.is_empty() {
            parts.push(format!(
                "MXFP8 experts ({}, layers {mx:?}, {} rows with exponent span > 15: bfloat prefill tile)",
                s.mxfp8_expert_banks, s.mxfp8_wide_rows
            ));
        }
    }
    // Exact BF16 attention (`hrnax-v3` `attn_tiers = bf16`, hrnax-n-dense) and T4 attention (`hrnax-v4`).
    let bf16_attn: Vec<u32> = (0..op.text.layers as u32)
        .filter(|&l| op.qcfg.attn_tier(l) == Some(hrnax_format::AttnTier::Bf16))
        .collect();
    let t4_attn: Vec<u32> = (0..op.text.layers as u32)
        .filter(|&l| op.qcfg.attn_tier(l) == Some(hrnax_format::AttnTier::T4))
        .collect();
    let mut attn = if bf16_attn.is_empty() {
        String::new()
    } else {
        format!(
            ", BF16 attn {} (layers {bf16_attn:?}, {:.3} GiB)",
            op.pack.admission().dense_bf16.len(),
            gib(op
                .pack
                .admission()
                .dense_bf16
                .iter()
                .map(|g| op.pack.entry(g.w).len())
                .sum::<u64>())
        )
    };
    if !t4_attn.is_empty() {
        attn.push_str(&format!(", T4 attn layers {t4_attn:?}"));
    }
    if let Some(z) = op.pack.zipf_head() {
        attn.push_str(&format!(
            ", Zipf head ({} T8 / {} T4)",
            z.t8_rows, z.t4_rows
        ));
    }
    out.push(format!(
        "plan: family=inkling2 format=hrnax-v{} (T8 attn/head {}{attn}, {}) kv={} act={} tensors {}, plain {}, toy {}",
        op.qcfg.format_version,
        s.dense_groups,
        parts.join(", "),
        kv_name_of(opts.kv),
        act_name_of(opts.act),
        s.tensors,
        s.plain_tensors,
        op.toy
    ));
    out
}

/// `hivengine preflight` for an Inkling 2 HR-NAX pack.
pub fn run_preflight(args: &PreflightArgs) -> ExitCode {
    let r = (|| -> Result<ExitCode, String> {
        let budget = preflight::parse_size(&args.max_resident_mem)
            .ok_or_else(|| format!("--max-resident-mem {}: not a size", args.max_resident_mem))?;
        if args.slots == 0 {
            return Err("--slots must be at least 1".into());
        }
        let dir = args.model.as_ref().expect("model: required unless --need");
        let _ = args.plan_only; // `HrnaxPack::open` inspects headers and config without reading bodies.
        let op = open(dir)?;
        let opts = resolve_model_opts(
            &op.pack,
            PrecisionArgs {
                kv_dtype: args.kv_dtype,
                act_dtype: args.act_dtype,
                drafter_dtype: args.drafter_dtype,
            },
        );
        let drafter_int8 = args.drafter_dtype.unwrap_or_default() == crate::cli::DrafterDtype::I8;
        let b = bill_of_precision_drafter_chunk(
            &op,
            args.ctx_size,
            args.slots,
            false,
            opts,
            drafter_int8,
            args.prefill_chunk,
        )?;
        for l in plan_lines(&op, opts) {
            println!("{l}");
        }
        for l in b.lines() {
            println!("{l}");
        }
        let mb = as_mem_bill(&b);
        let largest = largest_buffer_of(&op);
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
                Ok(ExitCode::SUCCESS)
            }
            Err(line) => {
                eprintln!("{line}");
                Ok(ExitCode::from(3))
            }
        }
    })();
    r.unwrap_or_else(|msg| {
        eprintln!("hivengine preflight: {msg}");
        ExitCode::from(2)
    })
}

/// A loaded Inkling text model, vision tower, and optional DFlash2 drafter, plus what their load measured.
pub struct LoadedInk {
    pub model: Model<MetalBackend>,
    pub vision: VisionTower<MetalBackend>,
    pub drafter: Option<Arc<dflash::GpuDrafter<MetalBackend>>>,
    /// Admitted DFlash2 drafter identity (`dflash::Loaded::id`, 8 hex digits) when a drafter is loaded.
    pub drafter_id: Option<String>,
    /// The drafter status line (`hivengine: drafter: ...`).
    pub drafter_log: String,
    pub bill: Bill,
    pub report: InkReport,
}

/// What the load measured.
#[derive(Clone, Debug)]
pub struct InkReport {
    /// Open, admit, config, bill, and the machine check.
    pub seconds_admit: f64,
    /// `Model::load` + `VisionTower::load`: the streamed upload.
    pub seconds_upload: f64,
    /// The text model's weights on the device (the delta across `Model::load`).
    pub weights_bytes: u64,
    pub buffers: u64,
    /// The vision tower's weights on the device (the delta across `VisionTower::load`).
    pub vision_weights_bytes: u64,
    pub vision_buffers: u64,
    /// The DFlash2 drafter + optional hot-vocab head weights on the device.
    pub drafter_weights_bytes: u64,
    pub drafter_buffers: u64,
    /// The device's own total after the load.
    pub device_allocated: u64,
}

/// Why a load did not happen.
#[derive(Debug)]
pub enum InkLoadError {
    /// The pack or its config does not open or admit (exit 2; `--serve`: 78).
    Open(String),
    /// The preflight refused (exit 3; `--serve`: 75).
    Refused(String),
    /// The model failed to load (exit 1).
    Model(String),
}

impl std::fmt::Display for InkLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InkLoadError::Open(m) | InkLoadError::Refused(m) | InkLoadError::Model(m) => {
                f.write_str(m)
            }
        }
    }
}

/// A fresh Metal context with the device limit set before the first allocation, sharing one fine-class
/// scratch pool across `HrnaxKernels` and `Ops` to trim peak 2,048-row prefill scratch.
fn metal_cx(limit: u64) -> Result<Cx<MetalBackend>, String> {
    let b = Arc::new(metal().map_err(|e| e.to_string())?);
    b.set_limit(Some(limit));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .map_err(|e| e.to_string())?,
    );
    let ops = Arc::new(ops::Ops::new(b, pool).map_err(|e| e.to_string())?);
    Ok(Cx::new(ops).with_hrnax(hrnax))
}

/// Pin and target facts for admitting `<pack>/dflash2/`. Release builds ALWAYS pin the published
/// Inkling-2-Mini-DFlash2 shape; `testkit` builds accept the toy drafter shape on toy packs only.
fn drafter_pin_and_facts(op: &Opened) -> (dflash::Pin, dflash::TargetFacts) {
    if model_inkling2::TOY_READS && op.toy {
        let pin = dflash::Pin {
            name: "toy-inkling-dflash2",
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
        let nv = op.text.visits().len() as u32;
        let facts = model_inkling2::taps::target_facts(
            &op.text,
            vec![1, 3, 5, nv],
            model_inkling2::INKLING2_MASK_ID,
        );
        (pin, facts)
    } else {
        (
            dflash::Pin::INKLING2_MINI,
            model_inkling2::taps::inkling2_target_facts(&op.text),
        )
    }
}

/// The full load: open and admit (marker values read), bill `slots` × `ctx`, print the bill and the readings, refuse
/// when short, then upload under the device limit `budget`. Prints to stderr as it runs.
pub fn load_model(
    dir: &Path,
    ctx: u64,
    slots: u64,
    budget: u64,
) -> Result<LoadedInk, InkLoadError> {
    load_model_with_opts(dir, ctx, slots, budget, false)
}

/// [`load_model`] with explicit `no_drafter` (EI-D6: discover `<pack>/dflash2/`, admit or exit 78
/// when present and invalid, skip when `--no-drafter` or absent) and pack-default precision.
pub fn load_model_with_opts(
    dir: &Path,
    ctx: u64,
    slots: u64,
    budget: u64,
    no_drafter: bool,
) -> Result<LoadedInk, InkLoadError> {
    load_model_with_precision(
        dir,
        ctx,
        slots,
        budget,
        no_drafter,
        PrecisionArgs::default(),
    )
}

/// [`load_model_with_opts`] with explicit optional `--kv-dtype` / `--act-dtype` overrides.
pub fn load_model_with_precision(
    dir: &Path,
    ctx: u64,
    slots: u64,
    budget: u64,
    no_drafter: bool,
    prec: PrecisionArgs,
) -> Result<LoadedInk, InkLoadError> {
    load_model_with_precision_and_chunk(
        dir,
        ctx,
        slots,
        budget,
        no_drafter,
        prec,
        crate::cli::DEFAULT_PREFILL_CHUNK,
    )
}

/// [`load_model_with_precision`] with explicit `prefill_chunk` for scratch billing.
pub fn load_model_with_precision_and_chunk(
    dir: &Path,
    ctx: u64,
    slots: u64,
    budget: u64,
    no_drafter: bool,
    prec: PrecisionArgs,
    prefill_chunk: u32,
) -> Result<LoadedInk, InkLoadError> {
    let started = Instant::now();
    let op = open(dir).map_err(InkLoadError::Open)?;
    let opts = resolve_model_opts(&op.pack, prec);
    let df_dtype = prec.drafter_dtype.unwrap_or_default().to_dflash();
    let drafter_int8 = df_dtype == dflash::DrafterWeightDtype::Int8;
    // Discover and admit `<pack>/dflash2/` BEFORE the memory bill so a corrupt drafter exits 78 by name.
    let (loaded_df, drafter_log) = match dflash::discover(dir, no_drafter) {
        dflash::Discovery::Off => (
            None,
            dflash::Discovery::Off
                .log_line()
                .expect("Off log line")
                .to_owned(),
        ),
        dflash::Discovery::Absent => (
            None,
            dflash::Discovery::Absent
                .log_line()
                .expect("Absent log line")
                .to_owned(),
        ),
        dflash::Discovery::Present(ddir) => {
            let (pin, facts) = drafter_pin_and_facts(&op);
            let loaded =
                dflash::load(&ddir, &pin, &facts).map_err(|e| InkLoadError::Open(e.to_string()))?;
            let line = loaded.log_line_with(df_dtype);
            (Some(loaded), line)
        }
    };
    let b = bill_of_precision_drafter_chunk(
        &op,
        ctx,
        slots,
        no_drafter,
        opts,
        drafter_int8,
        prefill_chunk,
    )
    .map_err(InkLoadError::Open)?;
    for l in plan_lines(&op, opts) {
        eprintln!("{l}");
    }
    eprintln!("{drafter_log}");
    for l in b.lines() {
        eprintln!("{l}");
    }
    let mb = as_mem_bill(&b);
    let largest = largest_buffer_of(&op);
    let (readings, max_buffer) = preflight::machine_readings();
    eprintln!(
        "{}",
        preflight::readings_line(&readings, largest, max_buffer)
    );
    if let Err(line) = preflight::decide(&mb, &readings, largest, max_buffer, budget) {
        for hl in preflight::heavy_report_lines() {
            eprintln!("{hl}");
        }
        eprintln!("{line}");
        return Err(InkLoadError::Refused(line));
    }
    eprintln!("PREFLIGHT OK");
    let seconds_admit = started.elapsed().as_secs_f64();
    let cx = metal_cx(budget).map_err(InkLoadError::Model)?;
    let scratch_cap = b
        .term("scratch.text")
        .map_or(model_inkling2::bill::SCRATCH_TEXT, |t| t.bytes);
    cx.ops.pool().set_cap(Some(scratch_cap));
    let bk = Arc::clone(cx.backend());
    let before = bk.memory();
    let up = Instant::now();
    let src =
        HrnaxPackSource::new(&op.cfg, &op.pack).map_err(|e| InkLoadError::Open(e.to_string()))?;
    let model = Model::load(op.text.clone(), &src, cx, opts)
        .map_err(|e| InkLoadError::Model(e.to_string()))?;
    let after_text = bk.memory();
    let up_vis = Uploader::new(Arc::clone(&bk));
    let vision = VisionTower::load(&op.cfg.vision, &src, &up_vis, &bk)
        .map_err(|e| InkLoadError::Model(e.to_string()))?;
    let after_vis = bk.memory();
    op.pack.release_pages();
    // Unmap the trunk + vision shards before uploading drafter weights or allocating KV slots
    // so mapped shard pages never overlap with device allocations in macOS `phys_footprint`.
    drop(op);
    let (drafter, drafter_id) = match loaded_df {
        Some(df) => {
            let id = df.id.clone();
            let dw = dflash::DeviceWeights::from_loaded_with_dtype(bk.as_ref(), &df, df_dtype)
                .map_err(|e| InkLoadError::Model(format!("drafter upload: {e}")))?;
            let (cfg, hot_vocab) = df.into_parts_releasing_pages();
            let kit = dflash::Kit::new(Arc::clone(&model.cx.ops));
            let mut gd = dflash::GpuDrafter::new(kit, cfg, dw);
            if let Some(hv) = hot_vocab {
                let hh = model_inkling2::taps::HotDraftHead::build(&model, hv.ids())
                    .map_err(|e| InkLoadError::Model(format!("drafter hot head: {e}")))?;
                gd = gd.with_hot_head(Arc::new(hh));
            }
            (Some(Arc::new(gd)), Some(id))
        }
        None => (None, None),
    };
    let seconds_upload = up.elapsed().as_secs_f64();
    let after = bk.memory();
    Ok(LoadedInk {
        model,
        vision,
        drafter,
        drafter_id,
        drafter_log,
        bill: b,
        report: InkReport {
            seconds_admit,
            seconds_upload,
            weights_bytes: after_text.weights_bytes - before.weights_bytes,
            buffers: after_text.buffers - before.buffers,
            vision_weights_bytes: after_vis.weights_bytes - after_text.weights_bytes,
            vision_buffers: after_vis.buffers - after_text.buffers,
            drafter_weights_bytes: after.weights_bytes - after_vis.weights_bytes,
            drafter_buffers: after.buffers - after_vis.buffers,
            device_allocated: after.device_allocated,
        },
    })
}

/// The post-load lines: times, measured weights against the bill's, the footprint.
pub fn load_lines(l: &LoadedInk) -> Vec<String> {
    let r = &l.report;
    let wt = l.bill.term("weights.text").expect("a weights.text term");
    let wv = l
        .bill
        .term("weights.vision")
        .expect("a weights.vision term");
    let wd = l
        .bill
        .term("drafter.weights")
        .expect("a drafter.weights term");
    let total_weights = r.weights_bytes + r.vision_weights_bytes + r.drafter_weights_bytes;
    let mut lines = vec![
        format!(
            "load: admit {:.1} s, upload {:.1} s ({:.2} GiB/s)",
            r.seconds_admit,
            r.seconds_upload,
            if r.seconds_upload > 0.0 {
                gib(total_weights) / r.seconds_upload
            } else {
                0.0
            }
        ),
        format!(
            "memory: weights.text {} B measured vs {} B billed exact ({}), buffers {} vs {}",
            r.weights_bytes,
            wt.exact,
            if r.weights_bytes == wt.exact {
                "equal"
            } else {
                "DIFFER"
            },
            r.buffers,
            wt.buffers,
        ),
        format!(
            "memory: weights.vision {} B measured vs {} B billed exact ({}), buffers {} vs {}, device allocated {:.2} GiB, phys_footprint {}",
            r.vision_weights_bytes,
            wv.exact,
            if r.vision_weights_bytes == wv.exact {
                "equal"
            } else {
                "DIFFER"
            },
            r.vision_buffers,
            wv.buffers,
            gib(r.device_allocated),
            mem::footprint().map_or("unread".into(), |b| format!("{:.2} GiB", gib(b))),
        ),
    ];
    if wd.buffers > 0 || r.drafter_buffers > 0 {
        lines.push(format!(
            "memory: drafter.weights {} B measured vs {} B billed exact ({}), buffers {} vs {}",
            r.drafter_weights_bytes,
            wd.exact,
            if r.drafter_weights_bytes == wd.exact {
                "equal"
            } else {
                "DIFFER"
            },
            r.drafter_buffers,
            wd.buffers,
        ));
    }
    lines
}

/// `hivengine load` for an Inkling 2 HR-NAX pack.
pub fn run_load(args: &LoadArgs) -> ExitCode {
    let Some(budget) = preflight::parse_size(&args.max_resident_mem) else {
        eprintln!(
            "hivengine load: --max-resident-mem {}: not a size like 32GB",
            args.max_resident_mem
        );
        return ExitCode::from(2);
    };
    match load_model_with_precision_and_chunk(
        &args.model,
        args.ctx_size,
        1,
        budget,
        false,
        PrecisionArgs {
            kv_dtype: args.kv_dtype,
            act_dtype: args.act_dtype,
            drafter_dtype: args.drafter_dtype,
        },
        args.prefill_chunk,
    ) {
        Ok(l) => {
            for line in load_lines(&l) {
                eprintln!("{line}");
            }
            let slot = l.model.new_slot(ctx_u32(args.ctx_size));
            match slot {
                Ok(s) => eprintln!(
                    "state: one slot of {} tokens, {} B (bill kv.* {} B)",
                    args.ctx_size,
                    s.bytes(),
                    l.bill.sum_of("kv.")
                ),
                Err(e) => {
                    eprintln!("hivengine load: slot: {e}");
                    return ExitCode::from(1);
                }
            }
            eprintln!(
                "LOADED inkling2: {} layers, {} visits, {} vision layers, {} buffers",
                l.model.cfg.layers,
                l.model.visits.len(),
                l.vision.cfg.num_hidden_layers,
                l.report.buffers + l.report.vision_buffers
            );
            ExitCode::SUCCESS
        }
        Err(e) => exit_of(e, "load"),
    }
}

fn exit_of(e: InkLoadError, tool: &str) -> ExitCode {
    match e {
        // The refusal and the bill were printed where they happened.
        InkLoadError::Refused(_) => ExitCode::from(3),
        InkLoadError::Open(m) => {
            eprintln!("hivengine {tool}: {m}");
            ExitCode::from(2)
        }
        InkLoadError::Model(m) => {
            eprintln!("hivengine {tool}: {m}");
            ExitCode::from(1)
        }
    }
}

fn ctx_u32(ctx: u64) -> u32 {
    ctx.min(u64::from(u32::MAX)) as u32
}

/// Prefill `ids` into `slot` in chunks of `chunk` rows; the last row's logits.
pub fn prefill_chunks(
    m: &Model<MetalBackend>,
    slot: &mut Slot<MetalBackend>,
    ids: &[u32],
    chunk: usize,
) -> Result<Vec<f32>, String> {
    prefill_chunks_patched(m, slot, ids, &[], chunk)
}

/// Prefill `ids` into `slot` in chunks of `chunk` rows, splicing any `(first_pos, rows)` image
/// patches across chunk boundaries.
pub fn prefill_chunks_patched(
    m: &Model<MetalBackend>,
    slot: &mut Slot<MetalBackend>,
    ids: &[u32],
    patches: &[(usize, &View<MetalBackend>)],
    chunk: usize,
) -> Result<Vec<f32>, String> {
    let chunk = chunk.clamp(1, model_inkling2::attend::MAX_PREFILL_ROWS as usize);
    let d = m.cfg.hidden;
    let mut fed = 0;
    let mut last = None;
    while fed < ids.len() {
        let end = (fed + chunk).min(ids.len());
        let want = if end == ids.len() {
            Logits::Last
        } else {
            Logits::None
        };
        let mut sliced: Vec<(u32, View<MetalBackend>)> = Vec::new();
        for &(first_pos, full) in patches {
            let tokens = (full.len as usize) / d;
            let img_end = first_pos + tokens;
            let lo = fed.max(first_pos);
            let hi = end.min(img_end);
            if lo < hi {
                let at = (lo - fed) as u32;
                let off = ((lo - first_pos) * d) as u64;
                let len = ((hi - lo) * d) as u64;
                sliced.push((at, full.slice(off, len)));
            }
        }
        let row_patches: Vec<RowPatch<'_, MetalBackend>> = sliced
            .iter()
            .map(|(at, v)| RowPatch { at: *at, rows: v })
            .collect();
        let input = Input {
            ids: &ids[fed..end],
            patches: &row_patches,
        };
        last = m
            .prefill(slot, &input, want, None)
            .map_err(|e| format!("prefill at {fed}: {e}"))?;
        fed = end;
    }
    let v = last.ok_or("an empty prompt")?;
    m.read(&v).map_err(|e| e.to_string())
}

/// Encode one decoded RGB image through the loaded vision tower into an F32 `[tokens][hidden]` view.
pub fn encode_rgb_image(
    l: &LoadedInk,
    ws: &VisionScratch<MetalBackend>,
    rgb: &Rgb,
) -> Result<View<MetalBackend>, String> {
    let px = vision::preprocess(rgb);
    let b = l.model.cx.backend();
    let elem_len = u64::from(px.tokens()) * u64::from(l.vision.cfg.text_hidden_size);
    let buf = b
        .alloc((elem_len * 4).max(4), BufKind::Scratch)
        .map_err(|e| e.to_string())?;
    let out = View::new(buf, Elem::F32, elem_len);
    l.vision
        .encode(&l.model.cx, ws, &px, &out, None)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

/// One decode row: feed `id`, the next logits.
pub fn decode_one(
    m: &Model<MetalBackend>,
    slot: &mut Slot<MetalBackend>,
    id: u32,
) -> Result<Vec<f32>, String> {
    let v = m.decode(slot, &[id]).map_err(|e| e.to_string())?;
    m.read(&v).map_err(|e| e.to_string())
}

/// The canary of §11: `19×23 → 437` (the prompt is fixed here and never printed).
pub const CANARY_USER: &str = "What is 19 × 23? Reply with the number only.";
/// The vision canary of §11: image of `"437"` read back (matches `fixtures/prompts/ei-v1/img-digits.json`).
pub const VISION_CANARY_USER: &str =
    "What number is written in this image? Answer with the number only.";
pub const CANARY_ANSWER: &str = "437";

/// One user message with one leading image, rendered by Inkling's template with placeholder expanded
/// to `image_tokens(rgb.height, rgb.width)` ids; returns `(ids, first_pos)`.
pub fn minimal_image_prompt(
    kit: &PromptKit,
    user: &str,
    rgb: &Rgb,
    effort: Option<Value>,
) -> Result<(Vec<u32>, usize), String> {
    let mut body = json!({
        "model": "inkling2",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": user},
            ],
        }],
    });
    if let Some(e) = effort {
        body["reasoning_effort"] = e;
    }
    let req = chat::api::check_chat_for(&body, &kit.limits, kit.family).map_err(|e| e.message)?;
    let rendered = kit
        .family
        .render(&kit.template, &req)
        .map_err(|e| e.message)?;
    let raw_ids = kit
        .encoder
        .encode_rendered(&rendered)
        .map_err(|e| e.message)?;
    let ph_id = kit
        .specials
        .added_tokens
        .iter()
        .find(|(s, _)| s == TOK_IMAGE_PLACEHOLDER)
        .map(|&(_, id)| id)
        .ok_or_else(|| format!("tokenizer lacks {TOK_IMAGE_PLACEHOLDER}"))?;
    let tokens = image_tokens(rgb.height, rgb.width) as usize;
    let mut expanded = Vec::with_capacity(raw_ids.len() + tokens);
    let mut first_pos = None;
    for id in raw_ids {
        if id == ph_id {
            if first_pos.is_some() {
                return Err("template emitted more than one image placeholder".into());
            }
            first_pos = Some(expanded.len());
            expanded.resize(expanded.len() + tokens, ph_id);
        } else {
            expanded.push(id);
        }
    }
    let first_pos = first_pos.ok_or("template emitted no image placeholder")?;
    Ok((expanded, first_pos))
}

struct PromptInput {
    ids: Vec<u32>,
    image: Option<(Rgb, usize)>,
}

/// The prompt ids (and optional decoded image + placeholder start) of `--user`, `--prompt`,
/// `--ids-file`, or `--canary` (with optional `--image`).
fn prompt_input(args: &GenerateArgs, kit: &PromptKit) -> Result<PromptInput, String> {
    let sources = usize::from(args.user.is_some())
        + usize::from(args.prompt.is_some())
        + usize::from(args.ids_file.is_some())
        + usize::from(args.canary);
    if sources != 1 {
        return Err("pass exactly one of --user, --prompt, --ids-file or --canary".into());
    }
    if let Some(img_path) = &args.image {
        if args.prompt.is_some() || args.ids_file.is_some() {
            return Err("--image can only be combined with --user or --canary".into());
        }
        let bytes = std::fs::read(img_path).map_err(|e| format!("{}: {e}", img_path.display()))?;
        let rgb = vision::decode(&bytes).map_err(|e| format!("{}: {e}", img_path.display()))?;
        let user = if args.canary {
            VISION_CANARY_USER
        } else {
            args.user.as_deref().expect("user or canary")
        };
        let effort = match &args.effort {
            Some(e) => Some(match e.parse::<f64>() {
                Ok(x) => json!(x),
                Err(_) => json!(e),
            }),
            None if args.canary => Some(json!(0.0)),
            None => None,
        };
        let (ids, first_pos) = minimal_image_prompt(kit, user, &rgb, effort)?;
        return Ok(PromptInput {
            ids,
            image: Some((rgb, first_pos)),
        });
    }
    if let Some(p) = &args.ids_file {
        return Ok(PromptInput {
            ids: crate::tokenizer::read_ids_file(p).map_err(|e| e.to_string())?,
            image: None,
        });
    }
    if let Some(raw) = &args.prompt {
        return Ok(PromptInput {
            ids: kit.encoder.encode_plain(raw).map_err(|e| e.message)?,
            image: None,
        });
    }
    let user = if args.canary {
        CANARY_USER
    } else {
        args.user.as_deref().expect("one source")
    };
    let effort = match &args.effort {
        Some(e) => Some(match e.parse::<f64>() {
            Ok(x) => json!(x),
            Err(_) => json!(e),
        }),
        None if args.canary => Some(json!(0.0)),
        None => None,
    };
    Ok(PromptInput {
        ids: minimal_prompt(kit, user, effort)?,
        image: None,
    })
}

/// One user message rendered by the family's template (effort: the template's default 0.9 when `None`) and encoded.
pub fn minimal_prompt(
    kit: &PromptKit,
    user: &str,
    effort: Option<Value>,
) -> Result<Vec<u32>, String> {
    let mut body = json!({
        "model": "inkling2",
        "messages": [{"role": "user", "content": user}],
    });
    if let Some(e) = effort {
        body["reasoning_effort"] = e;
    }
    let req = chat::api::check_chat_for(&body, &kit.limits, kit.family).map_err(|e| e.message)?;
    let rendered = kit
        .family
        .render(&kit.template, &req)
        .map_err(|e| e.message)?;
    kit.encoder
        .encode_rendered(&rendered)
        .map_err(|e| e.message)
}

/// `hivengine generate` for an Inkling 2 HR-NAX pack: sampling as `generation_config.json` says with `--seed` (default 0),
/// or `--greedy`; the output machine splits thinking from the answer; `--canary` checks `437`.
pub fn run_generate(args: &GenerateArgs) -> ExitCode {
    match generate(args) {
        Ok(code) => code,
        Err((code, msg)) => {
            eprintln!("hivengine generate: {msg}");
            ExitCode::from(code)
        }
    }
}

fn generate(args: &GenerateArgs) -> Result<ExitCode, (u8, String)> {
    let budget = preflight::parse_size(&args.max_resident_mem).ok_or_else(|| {
        (
            2,
            format!("--max-resident-mem {}: not a size", args.max_resident_mem),
        )
    })?;
    let kit = PromptKit::from_pack_dir_for(&args.model, args.ctx_size, None, &Inkling2)
        .map_err(|e| (2, e.to_string()))?;
    let PromptInput {
        ids,
        image: image_input,
    } = prompt_input(args, &kit).map_err(|e| (2, e))?;
    let n_images = usize::from(image_input.is_some());
    if ids.is_empty() || ids.len() as u64 + u64::from(args.max_new) > args.ctx_size {
        return Err((
            2,
            format!(
                "prompt {} + max-new {} does not fit --ctx-size {}",
                ids.len(),
                args.max_new,
                args.ctx_size
            ),
        ));
    }
    if let Some(p) = &args.dump_ids {
        let b: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        std::fs::write(p, b).map_err(|e| (1, format!("{}: {e}", p.display())))?;
    }
    let prefill_chunk = args
        .chunk
        .clamp(1, model_inkling2::attend::MAX_PREFILL_ROWS);
    let l = load_model_with_precision_and_chunk(
        &args.model,
        args.ctx_size,
        1,
        budget,
        false,
        PrecisionArgs {
            kv_dtype: args.kv_dtype,
            act_dtype: args.act_dtype,
            drafter_dtype: args.drafter_dtype,
        },
        prefill_chunk,
    )
    .map_err(|e| match e {
        InkLoadError::Refused(m) => (3, m),
        InkLoadError::Open(m) => (2, m),
        InkLoadError::Model(m) => (1, m),
    })?;
    for line in load_lines(&l) {
        eprintln!("{line}");
    }
    let m = &l.model;
    let mut params = Params {
        temperature: kit.limits.default_temperature,
        top_p: kit.limits.default_top_p,
        seed: Some(args.seed),
        ..Params::default()
    };
    if args.greedy || args.canary {
        params.temperature = 0.0;
    }
    let sampler = Sampler::new(
        params.clone(),
        args.seed,
        kit.specials.defined_vocab,
        kit.specials.masked_special_ids.clone(),
    );
    let mut out = kit.family.output(
        Arc::clone(&kit.specials),
        Arc::clone(&kit.table),
        OutputConfig::chat(),
    );
    let mut slot = m
        .new_slot(ctx_u32(args.ctx_size))
        .map_err(|e| (1, e.to_string()))?;
    let img_patch = if let Some((ref rgb, first_pos)) = image_input {
        let tokens = image_tokens(rgb.height, rgb.width);
        let b = Arc::clone(m.cx.backend());
        let tv = Instant::now();
        let ws = VisionScratch::new(&b, &l.vision.cfg, tokens, Tiles::default())
            .map_err(|e| (1, e.to_string()))?;
        let view = encode_rgb_image(&l, &ws, rgb).map_err(|e| (1, e))?;
        eprintln!(
            "vision: {}x{} ({tokens} tokens) encoded in {:.2} s (ws {:.2} MiB)",
            rgb.height,
            rgb.width,
            tv.elapsed().as_secs_f64(),
            ws.bytes() as f64 / (1u64 << 20) as f64,
        );
        Some((first_pos, view))
    } else {
        None
    };
    let t0 = Instant::now();
    let patch_slice: Vec<(usize, &View<MetalBackend>)> = img_patch
        .as_ref()
        .map(|(p, v)| vec![(*p, v)])
        .unwrap_or_default();
    let mut logits = prefill_chunks_patched(m, &mut slot, &ids, &patch_slice, args.chunk as usize)
        .map_err(|e| (1, e))?;
    drop(img_patch);
    let prefill_s = t0.elapsed().as_secs_f64();
    let first_logits = logits.clone();
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut out_ids = Vec::new();
    let mut nonfinite = 0usize;
    let t1 = Instant::now();
    let mut finish = None;
    for pos in 0..args.max_new {
        nonfinite += logits.iter().filter(|x| !x.is_finite()).count();
        let id = match out.next() {
            Next::End => break,
            Next::Force(id) => id,
            Next::Free => sampler.choose_from_logits(u64::from(pos), &out_ids, &logits),
        };
        out_ids.push(id);
        for e in out.push(id) {
            match e {
                Event::Reasoning(s) => reasoning.push_str(&s),
                Event::Content(s) => content.push_str(&s),
                Event::End(f) => finish = Some(f),
                _ => {}
            }
        }
        if finish.is_some() || matches!(out.next(), Next::End) {
            break;
        }
        logits = decode_one(m, &mut slot, id).map_err(|e| (1, e))?;
    }
    let decode_s = t1.elapsed().as_secs_f64();
    if finish.is_none() {
        for e in out.finish(chat::types::Finish::Length) {
            if let Event::Content(s) = e {
                content.push_str(&s);
            }
        }
    }
    if let Some(p) = &args.dump_logits {
        let b: Vec<u8> = first_logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(p, b).map_err(|e| (1, format!("{}: {e}", p.display())))?;
    }
    let tag = format!(
        "family=inkling2 drafter=none kv={} act={} images={n_images} sampling={}",
        kv_bits_of(m.opts.kv),
        act_name_of(m.opts.act),
        if params.temperature == 0.0 {
            "greedy".to_string()
        } else {
            format!("t{} seed {}", params.temperature, args.seed)
        }
    );
    let report = json!({
        "tag": tag,
        "prompt_tokens": ids.len(),
        "generated": out_ids.len(),
        "ids": out_ids,
        "prefill_seconds": prefill_s,
        "prefill_tok_s": ids.len() as f64 / prefill_s.max(1e-9),
        "decode_tok_s": (out_ids.len().saturating_sub(1)) as f64 / decode_s.max(1e-9),
        "nonfinite": nonfinite,
        "reasoning_chars": reasoning.chars().count(),
        "finish": finish.map(|f| format!("{f:?}")),
    });
    if args.json {
        let mut r = report.clone();
        r["reasoning"] = json!(reasoning);
        r["content"] = json!(content);
        println!("{r}");
    } else {
        println!("{tag}");
        println!(
            "prompt {} tokens, generated {}, prefill {:.0} tok/s, decode {:.1} tok/s, nonfinite {nonfinite}",
            ids.len(),
            out_ids.len(),
            report["prefill_tok_s"].as_f64().unwrap_or(0.0),
            report["decode_tok_s"].as_f64().unwrap_or(0.0),
        );
        println!("--- reasoning ({} chars)", reasoning.chars().count());
        println!("{reasoning}");
        println!("--- content");
        println!("{content}");
    }
    let footprint = mem::footprint().map_or("unread".into(), |b| format!("{:.2} GiB", gib(b)));
    eprintln!("peak phys_footprint {}, now {footprint}", peak_line());
    if args.canary {
        let ok = content.contains(CANARY_ANSWER);
        let label = if n_images > 0 {
            "image \"437\""
        } else {
            "19×23"
        };
        println!(
            "CANARY {}: {label} → {} (answer {:?})",
            if ok { "PASS" } else { "FAIL" },
            CANARY_ANSWER,
            content.trim()
        );
        return Ok(if ok && nonfinite == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        });
    }
    Ok(if nonfinite == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn peak_line() -> String {
    mem::peak_footprint().map_or("unread".into(), |b| format!("{:.2} GiB", gib(b)))
}

/// Initial qualification agreement bars of §11 (EI-O5, proposed): top-1 ≥ 96.0% overall and
/// ≥ 92.0% per prompt; mean KLD ≤ 0.020 overall and ≤ 0.045 per prompt; ref top-1 in top-5 ≥ 99.0%;
/// non-finite 0.
pub struct EiBars;

impl EiBars {
    pub const TOP1_OVERALL: f64 = 0.960;
    pub const TOP1_PROMPT: f64 = 0.920;
    pub const KLD_OVERALL: f64 = 0.020;
    pub const KLD_PROMPT: f64 = 0.045;
    pub const TOP5_OVERALL: f64 = 0.990;
}

/// Frozen W1/W2 regression bars (1.5× rule).
#[derive(Clone, Copy, Debug)]
pub struct EiRegressionBars {
    pub label: &'static str,
    pub top1_overall: f64,
    pub top1_prompt: f64,
    pub kld_overall: f64,
    pub kld_prompt: f64,
    pub top5_overall: f64,
    pub image_row_rms_max: Option<f64>,
}

impl EiRegressionBars {
    pub const TEXT: Self = Self {
        label: "frozen W1 text",
        top1_overall: 0.9581,
        top1_prompt: 0.920,
        kld_overall: 0.0099,
        kld_prompt: 0.0230,
        top5_overall: 0.990,
        image_row_rms_max: None,
    };

    pub const VISION: Self = Self {
        label: "frozen W2 vision",
        top1_overall: 0.9625,
        top1_prompt: 0.920,
        kld_overall: 0.0107,
        kld_prompt: 0.0219,
        top5_overall: 0.990,
        image_row_rms_max: Some(0.0642),
    };

    pub fn for_mode(is_vision: bool) -> Self {
        if is_vision { Self::VISION } else { Self::TEXT }
    }
}

/// Required prompt set for a full Inkling 2 Mini text agreement capture (`ei-v1/text`).
pub const REQUIRED_TEXT_PROMPTS: [&str; 7] = [
    "chat-code",
    "chat-greek",
    "chat-long",
    "chat-maths",
    "chat-prose",
    "chat-tool",
    "raw-code",
];

/// Required prompt set for a full Inkling 2 Mini vision agreement capture (`ei-v1/image`).
pub const REQUIRED_VISION_PROMPTS: [&str; 3] = ["img-blocks", "img-chart", "img-digits"];

/// The verdict of one set of counters against [`EiBars`] (`overall` picks the overall bars).
pub fn ei_verdict(c: &Counters, overall: bool) -> (bool, bool, bool, bool) {
    let (t1, kl) = if overall {
        (EiBars::TOP1_OVERALL, EiBars::KLD_OVERALL)
    } else {
        (EiBars::TOP1_PROMPT, EiBars::KLD_PROMPT)
    };
    let top1 = c.positions > 0 && c.top1_share() >= t1;
    let kld = c.kl_positions > 0 && c.mean_kl().is_finite() && c.mean_kl() <= kl;
    let top5 = !overall || (c.positions > 0 && c.top1_in_top_k_share() >= EiBars::TOP5_OVERALL);
    let fin = c.nonfinite == 0;
    (top1, kld, top5, fin)
}

/// The verdict of one set of counters against frozen [`EiRegressionBars`].
pub fn ei_regression_verdict(
    c: &Counters,
    overall: bool,
    reg: &EiRegressionBars,
) -> (bool, bool, bool, bool) {
    let (t1, kl) = if overall {
        (reg.top1_overall, reg.kld_overall)
    } else {
        (reg.top1_prompt, reg.kld_prompt)
    };
    let top1 = c.positions > 0 && c.top1_share() >= t1;
    let kld = c.kl_positions > 0 && c.mean_kl().is_finite() && c.mean_kl() <= kl;
    let top5 = !overall || (c.positions > 0 && c.top1_in_top_k_share() >= reg.top5_overall);
    let fin = c.nonfinite == 0;
    (top1, kld, top5, fin)
}

fn mark(ok: bool) -> &'static str {
    if ok { "met" } else { "MISSED" }
}

/// The agreement lines: per prompt and overall, printing both initial qualification (§11) and
/// frozen W1/W2 regression verdicts. Returns `(lines, qualification_met, regression_met)`.
pub fn agree_report_lines(agg: &Aggregator, is_vision: bool) -> (Vec<String>, bool, bool) {
    let reg = EiRegressionBars::for_mode(is_vision);
    let mut lines = Vec::new();
    let mut qual_all = true;
    let mut reg_all = true;
    for p in agg.prompts() {
        let c = &p.counters;
        let (qa, qb, _, qd) = ei_verdict(c, false);
        let (ra, rb, _, rd) = ei_regression_verdict(c, false, &reg);
        qual_all &= qa && qb && qd;
        reg_all &= ra && rb && rd;
        lines.push(format!(
            "prompt {:<11} pos {:>3}  top1 {:6.2}% ({}, bar ≥ 92.0)  kld {:.4} (qual {}, ≤ 0.045; reg {}, ≤ {:.4})  top5 {:6.2}%  nonfinite {} ({})",
            p.name,
            c.positions,
            100.0 * c.top1_share(),
            mark(qa && ra),
            c.mean_kl(),
            mark(qb),
            mark(rb),
            reg.kld_prompt,
            100.0 * c.top1_in_top_k_share(),
            c.nonfinite,
            mark(qd),
        ));
    }
    let c = agg.totals();
    let (qa, qb, qt5, qd) = ei_verdict(c, true);
    let (ra, rb, rt5, rd) = ei_regression_verdict(c, true, &reg);
    qual_all &= qa && qb && qt5 && qd;
    reg_all &= ra && rb && rt5 && rd;
    let fp = agg.first_position_totals();
    let dc = agg.decode_totals();
    lines.push(format!(
        "split prefill row  pos {:>3}  top1 {:6.2}%  kld {:.4}  top5 {:6.2}%",
        fp.positions,
        100.0 * fp.top1_share(),
        fp.mean_kl(),
        100.0 * fp.top1_in_top_k_share()
    ));
    lines.push(format!(
        "split decode rows  pos {:>3}  top1 {:6.2}%  kld {:.4}  top5 {:6.2}%",
        dc.positions,
        100.0 * dc.top1_share(),
        dc.mean_kl(),
        100.0 * dc.top1_in_top_k_share()
    ));
    lines.push(format!(
        "overall            pos {:>3}  top1 {:6.2}% (qual {} ≥ 96.0; reg {} ≥ {:.2})  kld {:.4} (qual {} ≤ 0.020; reg {} ≤ {:.4})  top5 {:6.2}% ({}, bar ≥ 99.0)  nonfinite {} ({})",
        c.positions,
        100.0 * c.top1_share(),
        mark(qa),
        mark(ra),
        100.0 * reg.top1_overall,
        c.mean_kl(),
        mark(qb),
        mark(rb),
        reg.kld_overall,
        100.0 * c.top1_in_top_k_share(),
        mark(qt5 && rt5),
        c.nonfinite,
        mark(qd),
    ));
    lines.push(format!(
        "AGREE QUALIFICATION {} (proposed §11 bars)",
        if qual_all { "MET" } else { "MISSED" }
    ));
    lines.push(format!(
        "AGREE REGRESSION {} ({} 1.5x bars)",
        if reg_all { "MET" } else { "MISSED" },
        reg.label,
    ));
    lines.push(format!(
        "AGREE {} (requires both qualification and {} regression bars)",
        if qual_all && reg_all { "MET" } else { "MISSED" },
        reg.label,
    ));
    (lines, qual_all, reg_all)
}

/// Backward-compatible wrapper returning text agreement lines and combined pass verdict.
pub fn agree_lines(agg: &Aggregator) -> (Vec<String>, bool) {
    let (lines, q, r) = agree_report_lines(agg, false);
    (lines, q && r)
}

/// What keeps a capture from being this model's reference: its geometry, its settings, and (when
/// `enforce_suite` is true, i.e., every non-toy pack) the full required 7-text or 3-vision case set.
pub fn capture_problems_for(text: &TextConfig, cap: &Capture, enforce_suite: bool) -> Vec<String> {
    let m = cap.manifest();
    let mut p = Vec::new();
    if !matches!(m.producer.engine.as_str(), "mlx-lm" | "torch-fp32") {
        p.push(format!(
            "producer {:?}, not mlx-lm or torch-fp32",
            m.producer.engine
        ));
    }
    if m.geometry.vocab as usize != text.unpadded_vocab {
        p.push(format!(
            "geometry.vocab {} ≠ the model's {}",
            m.geometry.vocab, text.unpadded_vocab
        ));
    }
    if m.geometry.hidden as usize != text.hidden || m.geometry.layers as usize != text.layers {
        p.push(format!(
            "geometry hidden {} layers {} ≠ the model's {} and {}",
            m.geometry.hidden, m.geometry.layers, text.hidden, text.layers
        ));
    }
    if !m.complete {
        p.push("the capture is not complete".into());
    }
    if enforce_suite {
        let want: std::collections::BTreeSet<&str> = if m.settings.vision {
            REQUIRED_VISION_PROMPTS.iter().copied().collect()
        } else {
            REQUIRED_TEXT_PROMPTS.iter().copied().collect()
        };
        let have: std::collections::BTreeSet<&str> =
            m.prompts.iter().map(|r| r.name.as_str()).collect();
        if have != want {
            let missing: Vec<&str> = want.difference(&have).copied().collect();
            let extra: Vec<&str> = have.difference(&want).copied().collect();
            p.push(format!(
                "capture prompt set mismatch (missing {missing:?}, unexpected {extra:?})"
            ));
        }
    }
    p
}

/// Full capture validation including the required 7-text / 3-vision suite check.
pub fn capture_problems(text: &TextConfig, cap: &Capture) -> Vec<String> {
    capture_problems_for(text, cap, true)
}

/// Proposed §11 flag threshold for vision image-row relative RMS vs mlx-lm reference (`[E]`).
pub const IMAGE_ROW_RMS_FLAG: f64 = 0.05;

struct VisionPromptInput {
    rgb: Rgb,
    first_pos: usize,
    tokens: u32,
    pixels_sha256: String,
    ref_rows_path: PathBuf,
}

/// Load and verify the image inputs and reference image-row metadata for a vision capture
/// (`manifest.settings.vision == true`).
fn load_vision_capture_inputs(
    args: &AgreeArgs,
    text: &TextConfig,
    prompt_names: &[String],
) -> Result<HashMap<String, VisionPromptInput>, (u8, String)> {
    let prompts_path = args.prompts.as_deref().ok_or_else(|| {
        (
            2,
            "vision capture requires --prompts <path/to/ei-v1.json> to locate its images".into(),
        )
    })?;
    let prompts_raw = std::fs::read_to_string(prompts_path)
        .map_err(|e| (2, format!("{}: {e}", prompts_path.display())))?;
    let prompts_doc: Value = serde_json::from_str(&prompts_raw)
        .map_err(|e| (2, format!("{}: {e}", prompts_path.display())))?;
    if !matches!(
        prompts_doc.get("schema").and_then(Value::as_str),
        Some("hivengine-prompts-ei-v1" | "hive-exl3-prompts-ei-v1")
    ) {
        return Err((
            2,
            format!(
                "{}: not a hivengine-prompts-ei-v1 file",
                prompts_path.display()
            ),
        ));
    }
    let prompts_base = prompts_path.parent().unwrap_or(Path::new("."));
    let mut img_files: HashMap<String, (PathBuf, String)> = HashMap::new();
    for entry in prompts_doc["prompts"].as_array().into_iter().flatten() {
        let Some(name) = entry.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(imgs) = entry.get("images").and_then(Value::as_array) else {
            continue;
        };
        if imgs.len() == 1
            && let (Some(f), Some(sha)) = (
                imgs[0].get("file").and_then(Value::as_str),
                imgs[0].get("sha256").and_then(Value::as_str),
            )
        {
            img_files.insert(name.to_owned(), (prompts_base.join(f), sha.to_owned()));
        }
    }

    let extra_dir = args.extra.clone().unwrap_or_else(|| {
        args.capture
            .parent()
            .unwrap_or(Path::new("."))
            .join("extra")
    });
    let extra_json_path = extra_dir.join("extra.json");
    let extra_raw = std::fs::read_to_string(&extra_json_path)
        .map_err(|e| (2, format!("{}: {e}", extra_json_path.display())))?;
    let extra_doc: Value = serde_json::from_str(&extra_raw)
        .map_err(|e| (2, format!("{}: {e}", extra_json_path.display())))?;
    if !matches!(
        extra_doc.get("schema").and_then(Value::as_str),
        Some("hivengine-ei-extra-v1" | "hive-exl3-ei-extra-v1")
    ) {
        return Err((
            2,
            format!(
                "{}: not a hivengine-ei-extra-v1 file",
                extra_json_path.display()
            ),
        ));
    }
    if extra_doc.get("complete").and_then(Value::as_bool) != Some(true) {
        return Err((
            2,
            format!(
                "{}: extra capture is not complete",
                extra_json_path.display()
            ),
        ));
    }
    let extra_hidden = extra_doc.get("hidden").and_then(Value::as_u64).unwrap_or(0) as usize;
    if extra_hidden != text.hidden {
        return Err((
            2,
            format!("extra hidden {extra_hidden} ≠ model hidden {}", text.hidden),
        ));
    }
    let extra_imgs = extra_doc["images"]["prompts"].as_object().ok_or_else(|| {
        (
            2,
            format!("{}: missing images.prompts", extra_json_path.display()),
        )
    })?;

    let mut out = HashMap::new();
    for name in prompt_names {
        let (path, file_sha) = img_files.get(name).ok_or_else(|| {
            (
                2,
                format!(
                    "prompt {name} has no image entry in {}",
                    prompts_path.display()
                ),
            )
        })?;
        let png_bytes = std::fs::read(path).map_err(|e| (2, format!("{}: {e}", path.display())))?;
        let got_file_sha = sha_hex(&png_bytes);
        if got_file_sha != *file_sha {
            return Err((
                2,
                format!(
                    "{}: SHA-256 {got_file_sha} ≠ prompt set {file_sha}",
                    path.display()
                ),
            ));
        }
        let rgb =
            vision::decode(&png_bytes).map_err(|e| (2, format!("{}: {e}", path.display())))?;
        let rec = extra_imgs.get(name).ok_or_else(|| {
            (
                2,
                format!("prompt {name} missing in {}", extra_json_path.display()),
            )
        })?;
        let tokens = rec["tokens"].as_u64().unwrap_or(0) as u32;
        let first_pos = rec["first_pos"].as_u64().unwrap_or(0) as usize;
        let width = rec["width"].as_u64().unwrap_or(0) as u32;
        let height = rec["height"].as_u64().unwrap_or(0) as u32;
        let pixels_sha256 = rec["pixels_sha256"].as_str().unwrap_or("").to_owned();
        let rel_file = rec["file"]
            .as_str()
            .ok_or_else(|| (2, format!("prompt {name}: missing extra image_rows file")))?;
        if rgb.height != height
            || rgb.width != width
            || image_tokens(rgb.height, rgb.width) != tokens
        {
            return Err((
                2,
                format!(
                    "prompt {name}: decoded {}x{} ({} tok) ≠ capture {height}x{width} ({tokens} tok)",
                    rgb.height,
                    rgb.width,
                    image_tokens(rgb.height, rgb.width)
                ),
            ));
        }
        let got_px_sha = sha_hex(&rgb.data);
        if got_px_sha != pixels_sha256 {
            return Err((
                2,
                format!(
                    "prompt {name}: decoded RGB SHA-256 {got_px_sha} ≠ reference {pixels_sha256}"
                ),
            ));
        }
        out.insert(
            name.clone(),
            VisionPromptInput {
                rgb,
                first_pos,
                tokens,
                pixels_sha256,
                ref_rows_path: extra_dir.join(rel_file),
            },
        );
    }
    Ok(out)
}

fn read_f32_le(path: &Path, expected_len: usize) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() != expected_len * 4 {
        return Err(format!(
            "{}: {} B, expected {} B ({expected_len} f32s)",
            path.display(),
            bytes.len(),
            expected_len * 4
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// `hivengine agree` for an Inkling 2 HR-NAX pack: teacher-forced over every prompt of the capture (row 0 = the prefill's last
/// row, row j = after feeding the reference's `gen[j−1]`), then the chunk check and the scratch probe when asked.
/// Handles both text captures (`vision=false`, W1) and vision captures (`vision=true`, W2).
pub fn run_agree(args: &AgreeArgs) -> ExitCode {
    match agree(args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err((code, msg)) => {
            eprintln!("hivengine agree: {msg}");
            ExitCode::from(code)
        }
    }
}

fn sha_hex(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

fn agree(args: &AgreeArgs) -> Result<bool, (u8, String)> {
    let budget = preflight::parse_size(&args.max_resident_mem).ok_or_else(|| {
        (
            2,
            format!("--max-resident-mem {}: not a size", args.max_resident_mem),
        )
    })?;
    let cap = Capture::open(&args.capture)
        .map_err(|e| (2, format!("{}: {e}", args.capture.display())))?;
    let (_, text, toy) = read_config(&args.model).map_err(|e| (2, e))?;
    let problems = capture_problems_for(&text, &cap, !toy);
    if !problems.is_empty() {
        println!("AGREE REFUSED: {}", problems.join("; "));
        return Ok(false);
    }
    let manifest_sha = std::fs::read(args.capture.join("manifest.json"))
        .map(|b| sha_hex(&b))
        .unwrap_or_else(|_| "unread".into());
    {
        let m = cap.manifest();
        println!(
            "agree-ref: bin={} producer={} {} ({}) bin_sha256={} pack={:?} config_sha256={} manifest_sha256={} vision={} prompts={}",
            crate::version_line(),
            m.producer.engine,
            m.producer.version,
            m.producer.commit,
            m.producer.binary_sha256,
            m.pack.name,
            m.pack.config_sha256,
            manifest_sha,
            m.settings.vision,
            m.prompts.len(),
        );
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
            2,
            format!(
                "--ctx-size {}: the capture needs {need} rows (prompt + continuation)",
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
        return Err((2, format!("prompt {:?} not in the capture", args.prompt)));
    }
    let is_vision = cap.manifest().settings.vision;
    let vision_inputs = if is_vision {
        let mut names: Vec<String> = prompts.iter().map(|p| p.name.clone()).collect();
        if args.chunk_check.is_some() && !names.contains(&args.chunk_check_prompt) {
            names.push(args.chunk_check_prompt.clone());
        }
        Some(load_vision_capture_inputs(args, &text, &names)?)
    } else {
        None
    };

    let prefill_chunk = args
        .chunk
        .clamp(1, model_inkling2::attend::MAX_PREFILL_ROWS);
    let l = load_model_with_precision_and_chunk(
        &args.model,
        args.ctx_size,
        1,
        budget,
        false,
        PrecisionArgs {
            kv_dtype: args.kv_dtype,
            act_dtype: args.act_dtype,
            drafter_dtype: None,
        },
        prefill_chunk,
    )
    .map_err(|e| match e {
        InkLoadError::Refused(m) => (3, m),
        InkLoadError::Open(m) => (2, m),
        InkLoadError::Model(m) => (1, m),
    })?;
    for line in load_lines(&l) {
        eprintln!("{line}");
    }
    let m = &l.model;
    let mut slot = m
        .new_slot(ctx_u32(args.ctx_size))
        .map_err(|e| (1, e.to_string()))?;
    let mut vis_ws = if let Some(ref vi) = vision_inputs {
        let max_tok = vi.values().map(|v| v.tokens).max().unwrap_or(1).max(1);
        let b = Arc::clone(m.cx.backend());
        Some(
            VisionScratch::new(&b, &l.vision.cfg, max_tok, Tiles::default())
                .map_err(|e| (1, e.to_string()))?,
        )
    } else {
        None
    };
    let mut encoded_views: HashMap<String, (usize, View<MetalBackend>)> = HashMap::new();
    let mut vision_rows_ok = true;

    let mut agg = Aggregator::new(5);
    let t0 = Instant::now();
    for p in &prompts {
        let ids = cap.read_ids(&p.name).map_err(|e| (1, e.to_string()))?;
        let out_ids = cap.read_gen(&p.name).map_err(|e| (1, e.to_string()))?;
        let k = p.generated.min(p.logits_rows) as usize;
        if k == 0 {
            continue;
        }
        let img_patch = if let Some(ref vi) = vision_inputs {
            let vinfo = &vi[&p.name];
            let ws = vis_ws.as_ref().expect("vision scratch allocated");
            let tv = Instant::now();
            let view = encode_rgb_image(&l, ws, &vinfo.rgb)
                .map_err(|e| (1, format!("{}: vision encode: {e}", p.name)))?;
            let enc_s = tv.elapsed().as_secs_f64();
            let ours_rows = m.read(&view).map_err(|e| (1, e.to_string()))?;
            let ref_rows = read_f32_le(&vinfo.ref_rows_path, ours_rows.len())
                .map_err(|e| (1, format!("{}: {e}", p.name)))?;
            let nonfinite = ours_rows.iter().filter(|x| !x.is_finite()).count();
            let rrms =
                relative_rms(&ours_rows, &ref_rows).map_err(|e| (1, format!("{}: {e}", p.name)))?;
            let reg_rms_max = EiRegressionBars::VISION
                .image_row_rms_max
                .unwrap_or(f64::INFINITY);
            let status = if nonfinite > 0 {
                vision_rows_ok = false;
                "NON-FINITE"
            } else if !rrms.is_finite() || rrms > reg_rms_max {
                vision_rows_ok = false;
                "MISSED > 0.0642"
            } else if rrms > IMAGE_ROW_RMS_FLAG {
                "FLAGGED > 0.05"
            } else {
                "OK"
            };
            println!(
                "image-rows {:<11} {}x{} ({:>3} tok)  pixels_sha256 {}.. OK  rel_rms {:.4} ({status}, flag > {IMAGE_ROW_RMS_FLAG:.2}, reg ≤ {reg_rms_max:.4})  nonfinite {nonfinite}  ({enc_s:.2} s)",
                p.name,
                vinfo.rgb.height,
                vinfo.rgb.width,
                vinfo.tokens,
                &vinfo.pixels_sha256[..12],
                rrms,
            );
            encoded_views.insert(p.name.clone(), (vinfo.first_pos, view));
            Some(p.name.as_str())
        } else {
            None
        };

        m.reset(&mut slot).map_err(|e| (1, e.to_string()))?;
        agg.begin_prompt(&p.name);
        let started = Instant::now();
        let patch_vec: Vec<(usize, &View<MetalBackend>)> = img_patch
            .and_then(|n| encoded_views.get(n))
            .map(|(fp, v)| vec![(*fp, v)])
            .unwrap_or_default();
        let mut ours = prefill_chunks_patched(m, &mut slot, &ids, &patch_vec, args.chunk as usize)
            .map_err(|e| (1, format!("{}: {e}", p.name)))?;
        for j in 0..k {
            if j > 0 {
                ours = decode_one(m, &mut slot, out_ids[j - 1])
                    .map_err(|e| (1, format!("{}: decode {j}: {e}", p.name)))?;
            }
            let reference = cap
                .read_logits_row(&p.name, j)
                .map_err(|e| (1, e.to_string()))?;
            let v = agg.add_row(&reference, &ours);
            if args.verbose && !v.top1_agrees {
                println!(
                    "  MISS {} pos {j:>3}: kld {:.4}",
                    p.name,
                    v.kl.unwrap_or(f64::NAN)
                );
            }
        }
        agg.end_prompt();
        eprintln!(
            "agree: {} {} + {k} rows in {:.1} s",
            p.name,
            ids.len(),
            started.elapsed().as_secs_f64()
        );
    }
    let (lines, qual_all, reg_all) = agree_report_lines(&agg, is_vision);
    for line in &lines {
        match &args.prompt {
            Some(p) => println!("{line}   [PARTIAL: prompt {p} only]"),
            None => println!("{line}"),
        }
    }
    eprintln!("agree: {:.1} s in all", t0.elapsed().as_secs_f64());

    let mut ok = qual_all && reg_all && vision_rows_ok && args.prompt.is_none();
    if let Some(small) = args.chunk_check {
        let name = args.chunk_check_prompt.as_str();
        let ids = cap
            .read_ids(name)
            .map_err(|e| (1, format!("chunk check: {name}: {e}")))?;
        let patch_vec: Vec<(usize, &View<MetalBackend>)> = if is_vision {
            if !encoded_views.contains_key(name)
                && let Some(ref vi) = vision_inputs
                && let Some(vinfo) = vi.get(name)
            {
                let ws = vis_ws.as_ref().expect("vision scratch");
                let view = encode_rgb_image(&l, ws, &vinfo.rgb)
                    .map_err(|e| (1, format!("chunk check vision encode: {e}")))?;
                encoded_views.insert(name.to_owned(), (vinfo.first_pos, view));
            }
            encoded_views
                .get(name)
                .map(|(fp, v)| vec![(*fp, v)])
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let pass = chunk_check_patched(
            m,
            &mut slot,
            &ids,
            &patch_vec,
            args.chunk as usize,
            small as usize,
        )
        .map_err(|e| (1, format!("chunk check: {e}")))?;
        ok &= pass;
    }
    if args.row_check {
        let name = args
            .row_check_prompt
            .as_deref()
            .or_else(|| {
                cap.manifest()
                    .prompts
                    .iter()
                    .find(|p| p.name == "chat-code")
                    .map(|p| p.name.as_str())
            })
            .or_else(|| cap.manifest().prompts.first().map(|p| p.name.as_str()))
            .ok_or_else(|| (1, "row check: capture has no prompts".to_owned()))?;
        let ids = cap
            .read_ids(name)
            .map_err(|e| (1, format!("row check: {name}: {e}")))?;
        let gen_ids = cap
            .read_gen(name)
            .map_err(|e| (1, format!("row check: {name}: {e}")))?;
        let pass = row_check(m, &mut slot, name, &ids, &gen_ids, args.chunk as usize)
            .map_err(|e| (1, format!("row check: {e}")))?;
        ok &= pass;
    }
    // Release tiny capture views & workspace before running the maximal vision scratch probe.
    encoded_views.clear();
    vis_ws.take();
    if args.scratch_probe {
        if is_vision {
            vision_scratch_probe(&l, &mut slot)
                .map_err(|e| (1, format!("vision scratch probe: {e}")))?;
        } else {
            scratch_probe(&l, &mut slot, &cap, args)
                .map_err(|e| (1, format!("scratch probe: {e}")))?;
        }
    }
    Ok(ok)
}

/// §11's row rule for prefill: the prompt prefilled at `big` rows a chunk and at `small` rows a chunk gives the same
/// last-row logits bytes and the same state bytes.
pub fn chunk_check(
    m: &Model<MetalBackend>,
    slot: &mut Slot<MetalBackend>,
    ids: &[u32],
    big: usize,
    small: usize,
) -> Result<bool, String> {
    chunk_check_patched(m, slot, ids, &[], big, small)
}

/// [`chunk_check`] with optional image [`RowPatch`]es spliced across chunk boundaries.
pub fn chunk_check_patched(
    m: &Model<MetalBackend>,
    slot: &mut Slot<MetalBackend>,
    ids: &[u32],
    patches: &[(usize, &View<MetalBackend>)],
    big: usize,
    small: usize,
) -> Result<bool, String> {
    let b = Arc::clone(m.cx.backend());
    let mut run = |chunk: usize| -> Result<(String, Vec<(String, String)>), String> {
        m.reset(slot).map_err(|e| e.to_string())?;
        let logits = prefill_chunks_patched(m, slot, ids, patches, chunk)?;
        let lb: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        let snap = slot.snapshot(b.as_ref()).map_err(|e| e.to_string())?;
        Ok((
            sha_hex(&lb),
            snap.into_iter()
                .map(|(n, bytes)| (n, sha_hex(&bytes)))
                .collect(),
        ))
    };
    let t = Instant::now();
    let (la, sa) = run(big)?;
    let (lb, sb) = run(small)?;
    let differ: Vec<&str> = sa
        .iter()
        .zip(&sb)
        .filter(|(a, b)| a.1 != b.1)
        .map(|(a, _)| a.0.as_str())
        .collect();
    let pass = la == lb && differ.is_empty();
    println!(
        "CHUNK CHECK {}: {} rows at {big} vs {small} rows a chunk: logits {}, state parts {} of {} differ{}  ({:.1} s)",
        if pass { "PASS" } else { "FAIL" },
        ids.len(),
        if la == lb { "byte-equal" } else { "DIFFER" },
        differ.len(),
        sa.len(),
        if differ.is_empty() {
            String::new()
        } else {
            format!(" (first {})", differ[0])
        },
        t.elapsed().as_secs_f64()
    );
    Ok(pass)
}

/// Real-pack multi-row decode identity check (`EI-acceptance.md` item 3): runs 1-row, 2-row chain,
/// 7-row tree, 15-row chain, and 16-row tree tentative decode steps (plus a non-contiguous
/// side-branch `commit_path` and 1 follow-up token) on the single already-allocated `slot`, and
/// checks every single row's raw FP32 logits bytes and GPU argmax against 1-token-at-a-time plain
/// decode. Uses zero additional KV slots.
pub fn row_check(
    m: &Model<MetalBackend>,
    slot: &mut Slot<MetalBackend>,
    prompt_name: &str,
    prompt_ids: &[u32],
    gen_ids: &[u32],
    chunk: usize,
) -> Result<bool, String> {
    use model_inkling2::tree::VerifyTree;

    let t = Instant::now();
    let b = Arc::clone(m.cx.backend());
    let vocab = m.cfg.unpadded_vocab;
    let row_bytes = vocab * 4;
    // Build 17 deterministic in-vocab candidate tokens (preferring the capture's own continuation).
    let mut cand: Vec<u32> = gen_ids
        .iter()
        .copied()
        .filter(|&id| (id as usize) < vocab)
        .take(17)
        .collect();
    while cand.len() < 17 {
        let i = cand.len() as u32;
        cand.push((100 + i * 37) % (vocab as u32));
    }
    let follow_tok = cand[16];

    struct Case {
        label: &'static str,
        parents: &'static [u32],
        side_commit: Option<&'static [u32]>,
    }
    const R: u32 = u32::MAX;
    const P1: [u32; 1] = [R];
    const P2: [u32; 2] = [R, 0];
    const P7: [u32; 7] = [R, 0, 1, 2, 0, 4, 1];
    const P15: [u32; 15] = [R, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    const P16: [u32; 16] = [R, 0, 1, 2, 3, 4, 0, 6, 7, 1, 9, 10, 2, 12, 6, 14];
    const SIDE16: [u32; 5] = [0, 1, 9, 10, 11];
    let cases = [
        Case {
            label: "1-row",
            parents: &P1,
            side_commit: None,
        },
        Case {
            label: "2-chain",
            parents: &P2,
            side_commit: None,
        },
        Case {
            label: "7-tree",
            parents: &P7,
            side_commit: None,
        },
        Case {
            label: "15-chain",
            parents: &P15,
            side_commit: None,
        },
        Case {
            label: "16-tree",
            parents: &P16,
            side_commit: Some(&SIDE16),
        },
    ];

    let mut total_rows = 0usize;
    let mut matched_rows = 0usize;
    let mut first_diff: Option<String> = None;
    let mut side_ok = true;

    for c in &cases {
        let n = c.parents.len();
        let tree = VerifyTree::from_parents(c.parents).map_err(|e| e.to_string())?;
        let ids = &cand[..n];

        // 1. Single multi-row verify forward on `slot`.
        m.reset(slot).map_err(|e| e.to_string())?;
        let _ = prefill_chunks(m, slot, prompt_ids, chunk)?;
        let tree_opt = if tree.is_chain() { None } else { Some(&tree) };
        let (logits_v, argmaxes) = m
            .step_tree_with_argmax(slot, &Input::text(ids), tree_opt, None)
            .map_err(|e| e.to_string())?;
        let mut multi_bytes = vec![0u8; logits_v.bytes() as usize];
        b.read(&logits_v.buf, logits_v.offset, &mut multi_bytes)
            .map_err(|e| e.to_string())?;

        // Optionally commit a non-contiguous side branch and decode 1 follow-up token.
        let side_follow_bytes = if let Some(path) = c.side_commit {
            let ticket = m
                .commit_path_with_async(slot, path, |_, _| Ok(()))
                .map_err(|e| e.to_string())?;
            b.wait(ticket).map_err(|e| e.to_string())?;
            let fv = m.decode(slot, &[follow_tok]).map_err(|e| e.to_string())?;
            let mut fb = vec![0u8; fv.bytes() as usize];
            b.read(&fv.buf, fv.offset, &mut fb)
                .map_err(|e| e.to_string())?;
            Some((path, fb))
        } else {
            None
        };

        // 2. Enumerate root-to-leaf paths (covering every node 0..n) and compare each node
        //    byte-for-byte against pure 1-token-at-a-time plain decode.
        let mut has_child = vec![false; n];
        for &par in c.parents.iter().skip(1) {
            has_child[par as usize] = true;
        }
        let mut checked = vec![false; n];
        for (leaf, &is_parent) in has_child.iter().enumerate() {
            if is_parent {
                continue;
            }
            let mut path = Vec::new();
            let mut cur = leaf;
            loop {
                path.push(cur);
                let par = c.parents[cur];
                if par == u32::MAX {
                    break;
                }
                cur = par as usize;
            }
            path.reverse();

            m.reset(slot).map_err(|e| e.to_string())?;
            let _ = prefill_chunks(m, slot, prompt_ids, chunk)?;
            for &node in &path {
                let rv = m.decode(slot, &[ids[node]]).map_err(|e| e.to_string())?;
                let mut ref_row = vec![0u8; rv.bytes() as usize];
                b.read(&rv.buf, rv.offset, &mut ref_row)
                    .map_err(|e| e.to_string())?;
                if !checked[node] {
                    checked[node] = true;
                    total_rows += 1;
                    let got_row = &multi_bytes[node * row_bytes..(node + 1) * row_bytes];
                    let ref_f = gpu_rt::elem::host::decode_f32(Elem::F32, &ref_row);
                    let want_am = ops::cpu::argmax(&ref_f, 1, ref_f.len())[0];
                    if got_row == ref_row.as_slice() && argmaxes[node] == want_am {
                        matched_rows += 1;
                    } else if first_diff.is_none() {
                        first_diff = Some(format!(
                            "{} node {node} (logits_eq={}, argmax {} vs {})",
                            c.label,
                            got_row == ref_row.as_slice(),
                            argmaxes[node],
                            want_am
                        ));
                    }
                }
            }
            if let Some((side_path, ref want_follow)) = side_follow_bytes {
                let matches_side = path.len() == side_path.len()
                    && path.iter().zip(side_path).all(|(&a, &b)| a == b as usize);
                if matches_side {
                    let fv = m.decode(slot, &[follow_tok]).map_err(|e| e.to_string())?;
                    let mut ref_follow = vec![0u8; fv.bytes() as usize];
                    b.read(&fv.buf, fv.offset, &mut ref_follow)
                        .map_err(|e| e.to_string())?;
                    if ref_follow != *want_follow {
                        side_ok = false;
                        if first_diff.is_none() {
                            first_diff =
                                Some(format!("{} side-branch follow-up logits DIFFER", c.label));
                        }
                    }
                }
            }
        }
        assert!(checked.iter().all(|&x| x), "{}: unchecked node", c.label);
    }

    let pass = matched_rows == total_rows && side_ok;
    println!(
        "ROW CHECK {}: prompt {prompt_name} ({} tok), 1/2/7/15/16 rows: {matched_rows}/{total_rows} rows & argmax byte-equal, side-branch commit {}{} ({:.1} s)",
        if pass { "PASS" } else { "FAIL" },
        prompt_ids.len(),
        if side_ok { "byte-equal" } else { "DIFFER" },
        first_diff
            .as_deref()
            .map_or(String::new(), |d| format!(" (first {d})")),
        t.elapsed().as_secs_f64()
    );
    Ok(pass)
}

/// The vision scratch probe: allocates the maximal
/// 4096 × 4096 `VisionScratch` once and encodes a synthetic `1024 × 1024` (676 tokens) and a
/// synthetic `4096 × 4096` (10,609 tokens, 42,437 tower rows) image sequentially, reporting exact
/// workspace bytes, runtime scratch pool, device allocated, and peak `phys_footprint` against the
/// `scratch.vision` bill.
fn vision_scratch_probe(l: &LoadedInk, slot: &mut Slot<MetalBackend>) -> Result<(), String> {
    let b = Arc::clone(l.model.cx.backend());
    let before = b.memory();
    let ws = VisionScratch::for_max_image(&b, &l.vision.cfg, Tiles::default())
        .map_err(|e| e.to_string())?;
    let ws_bytes = ws.bytes();
    let weights = l.report.weights_bytes + l.report.vision_weights_bytes;
    let state = slot.bytes();
    let merge = l.vision.cfg.adapter_merge_size;

    for side in [1024u32, MAX_SIDE] {
        let tokens = image_tokens(side, side);
        let rows = tower_rows(tokens, merge);
        let mut data = vec![0u8; side as usize * side as usize * 3];
        for (i, byte) in data.iter_mut().enumerate() {
            *byte = ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8;
        }
        let rgb = Rgb {
            height: side,
            width: side,
            data,
        };
        let t = Instant::now();
        let out = encode_rgb_image(l, &ws, &rgb)?;
        let elapsed = t.elapsed().as_secs_f64();
        let out_bytes = out.bytes();
        let after = b.memory();
        drop(out);
        let peak = mem::peak_footprint();
        println!(
            "VISION SCRATCH PROBE: {side}x{side} ({tokens} tok, {rows} rows, {elapsed:.2} s): ws {:.3} GiB ({ws_bytes} B), out {:.3} GiB ({out_bytes} B), scratch pool {:.3} GiB (before ws {:.3}, delta {:.3} GiB), device allocated {:.2} GiB, weights {:.2} GiB, state {:.3} GiB, peak phys_footprint {} (bill scratch.vision {:.2} GiB [E])",
            gib(ws_bytes),
            gib(out_bytes),
            gib(after.scratch_bytes),
            gib(before.scratch_bytes),
            gib(after.scratch_bytes.saturating_sub(before.scratch_bytes)),
            gib(after.device_allocated),
            gib(weights),
            gib(state),
            peak.map_or("unread".into(), |p| format!("{:.2} GiB", gib(p))),
            gib(l.bill.sum_of("scratch.vision")),
        );
    }
    Ok(())
}

/// The scratch probe (U12, text): the longest prompt of the capture prefilled at `--chunk` rows on a fresh slot;
/// prints the runtime's scratch pool, the device's total and the process's lifetime peak footprint against the bill.
fn scratch_probe(
    l: &LoadedInk,
    slot: &mut Slot<MetalBackend>,
    cap: &Capture,
    args: &AgreeArgs,
) -> Result<(), String> {
    let m = &l.model;
    let longest = cap
        .manifest()
        .prompts
        .iter()
        .max_by_key(|p| p.prompt_tokens)
        .ok_or("no prompt")?;
    let ids = cap.read_ids(&longest.name).map_err(|e| e.to_string())?;
    m.reset(slot).map_err(|e| e.to_string())?;
    let b = m.cx.backend();
    let before = b.memory();
    let t = Instant::now();
    prefill_chunks(m, slot, &ids, args.chunk as usize)?;
    let s = t.elapsed().as_secs_f64();
    let after = b.memory();
    let weights = l.report.weights_bytes + l.report.vision_weights_bytes;
    let state = slot.bytes();
    let peak = mem::peak_footprint();
    println!(
        "SCRATCH PROBE: {} ({} rows at {} a chunk, {:.0} tok/s): scratch pool {:.3} GiB (before {:.3}), device allocated {:.2} GiB, weights {:.2} GiB, state {:.3} GiB, peak phys_footprint {}, scratch above weights + state {} (bill scratch.text {:.2} GiB [E])",
        longest.name,
        ids.len(),
        args.chunk,
        ids.len() as f64 / s.max(1e-9),
        gib(after.scratch_bytes),
        gib(before.scratch_bytes),
        gib(after.device_allocated),
        gib(weights),
        gib(state),
        peak.map_or("unread".into(), |p| format!("{:.2} GiB", gib(p))),
        peak.map_or("unread".into(), |p| format!(
            "{:.3} GiB",
            gib(p.saturating_sub(weights + state))
        )),
        gib(l.bill.sum_of("scratch.text")),
    );
    Ok(())
}
