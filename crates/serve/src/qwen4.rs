//! Qwen4 (`Qwen4-35B-A3B`) serving core, preflight memory bill, and CLI `preflight`/`load`
//! entry points over `model_qwen4::Qwen4Model<gpu_rt::MetalBackend>`.

#![forbid(unsafe_code)]

use std::cell::OnceCell;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use gpu_rt::{Backend, MetalBackend, metal};
use model_qwen4::{
    AdmissionReport, AdmitOpts, GIB, KvDtype as Qwen4KvDtype, MIB, PleMode as Qwen4PleMode,
    Qwen4Bill, Qwen4BillParams, Qwen4Error, Qwen4LoadOpts, Qwen4Model, Qwen4State, TextConfig,
    admit_dir, bill_from_report,
};

use crate::cli::KvDtype;
use crate::exit::{EXIT_ERR, EXIT_NO_FIT, EXIT_PACK_REFUSED, EXIT_USAGE};
use crate::load::LoadArgs;
use crate::mem::Bill;
use crate::preflight::{self, PreflightArgs};
use crate::seam::{Core, CoreError, CoreInfo, Keep, MediaItem, Row, Run, Step};

/// Default DeltaNet / QSA internal chunk size for [`Qwen4Model`] prefill (`PLAN §3.3`).
pub const QWEN4_MODEL_CHUNK: u32 = 64;

/// Maximum prompt rows handed to `Qwen4Core::prefill` per scheduler tick (`8 × 64` internal chunks).
pub const QWEN4_CORE_CHUNK: u32 = 512;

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

/// Build [`Qwen4BillParams`] for text-only serving from runtime parameters.
pub fn bill_params_for(
    report: &AdmissionReport,
    slots: u32,
    max_ctx: u32,
    kv_dtype: Qwen4KvDtype,
    ple_mode: Qwen4PleMode,
    max_chunk: u32,
) -> Qwen4BillParams {
    let scratch_and_safety_bytes = scratch_and_safety_bytes(
        &report.config.text_config,
        max_ctx,
        ple_mode,
        report.core_bytes,
        max_chunk,
    );
    Qwen4BillParams {
        slots: slots.max(1),
        max_context: max_ctx.max(1),
        kv_dtype,
        ple_mode,
        include_vision: false,
        include_drafter: false,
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

/// `hivengine preflight --model <qwen4-dir>`: exact [`Qwen4Bill`] against `--max-resident-mem`
/// and machine readings, exiting `75` (`EXIT_NO_FIT`) when it does not fit.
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
        disable_vision: true,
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
    let params = bill_params_for(
        &report,
        slots,
        max_ctx,
        kv_dtype,
        ple_mode,
        QWEN4_MODEL_CHUNK,
    );
    let bill = bill_from_report(&report, 0, params);
    let largest = match largest_gpu_buffer(dir, &report, ple_mode) {
        Ok(n) => n,
        Err(msg) => {
            eprintln!("hivengine preflight: {msg}");
            return ExitCode::from(EXIT_USAGE);
        }
    };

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
    println!(
        "bill: gpu_weights {:.3} GiB + ple_wired {:.3} GiB (disk {:.3} GiB) + recurrent {:.2} MiB + kv_qsa {:.3} GiB + scratch {:.3} GiB = {:.3} GiB",
        bill.gpu_weights_bytes as f64 / GIB_F,
        bill.ple_wired_bytes as f64 / GIB_F,
        bill.ple_disk_bytes as f64 / GIB_F,
        bill.recurrent_state_bytes as f64 / MIB_F,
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

/// `hivengine load --model <qwen4-dir>`: admit, preflight bill, streamed Metal upload, and
/// single-slot state allocation.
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
        disable_vision: true,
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
    let secs_admit = t_admit.elapsed().as_secs_f64();

    let params = bill_params_for(&report, 1, max_ctx, kv_dtype, ple_mode, QWEN4_MODEL_CHUNK);
    let bill = bill_from_report(&report, 0, params);
    let largest = match largest_gpu_buffer(&args.model, &report, ple_mode) {
        Ok(n) => n,
        Err(msg) => {
            eprintln!("hivengine load: {msg}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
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
    let model = match Qwen4Model::load_arc(Arc::clone(&backend), &args.model, &load_opts) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("hivengine load: {e}");
            return ExitCode::from(EXIT_ERR);
        }
    };
    let secs_upload = t_upload.elapsed().as_secs_f64();

    let _state = match model.new_state(max_ctx) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("hivengine load: slot: {e}");
            return ExitCode::from(EXIT_ERR);
        }
    };
    let m = backend.memory();
    eprintln!(
        "LOADED qwen4: {} layers (kv={}, ple={}), admit {:.2} s, upload {:.2} s, dev {:.3} GiB (bill {:.3} GiB)",
        model.config().text_config.num_hidden_layers,
        kv_dtype_name(kv_dtype),
        ple_mode_name(ple_mode),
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

struct Qwen4Slot {
    state: Qwen4State<MetalBackend>,
    /// Last decided token waiting to be fed on the next decode step (lazy feeding).
    pending: Option<u32>,
    active: bool,
}

/// Serving [`Core`] implementation backed by [`Qwen4Model<MetalBackend>`].
pub struct Qwen4Core {
    model: Qwen4Model<MetalBackend>,
    slots: Vec<Qwen4Slot>,
    info: CoreInfo,
}

impl Qwen4Core {
    /// Allocate `slots` independent [`Qwen4State`] instances for `ctx_size` tokens.
    pub fn new(
        model: Qwen4Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
    ) -> Result<Self, Qwen4Error> {
        let max_ctx = u32::try_from(ctx_size).unwrap_or(u32::MAX).max(1);
        let vocab_rows = model.config().text_config.vocab_size;
        let mut slot_vec = Vec::with_capacity(slots);
        for _ in 0..slots {
            let state = model.new_state(max_ctx)?;
            slot_vec.push(Qwen4Slot {
                state,
                pending: None,
                active: false,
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
            self.model
                .decode_step(&mut s.state, tok)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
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
        Ok(())
    }
}

impl Core for Qwen4Core {
    fn info(&self) -> CoreInfo {
        self.info.clone()
    }

    fn begin(&mut self, slot: usize, _prompt: &[u32]) -> Result<usize, CoreError> {
        self.reset_slot(slot)?;
        self.slot_mut(slot)?.active = true;
        Ok(0)
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], _last: bool) -> Result<(), CoreError> {
        if ids.is_empty() {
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
        self.model
            .prefill(&mut s.state, ids)
            .map_err(|e| CoreError::Backend(e.to_string()))?;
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

    fn end(&mut self, slot: usize, _keep: Keep) -> Result<(), CoreError> {
        self.reset_slot(slot)
    }

    fn held(&self, slot: usize) -> u64 {
        self.slots
            .get(slot)
            .map_or(0, |s| u64::from(s.state.seq_len()))
    }

    fn media(&mut self, slot: usize, items: &[MediaItem]) -> Result<(), CoreError> {
        if items.is_empty() {
            Ok(())
        } else {
            Err(CoreError::MediaUnsupported {
                slot,
                count: items.len(),
            })
        }
    }
}
