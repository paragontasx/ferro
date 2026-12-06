//! DFlash2 tap capture (`Qwen4TapMode`, `Qwen4TapBufs`) and [`dflash::DraftTarget`] /
//! [`dflash::DraftTargetGpu`] implementation (`Qwen4DraftTarget`) for Qwen4 (`Qwen4-35B-A3B`,
//! targeting `RadixArk/Qwen4-35B-A3B-Dflash2`).
//!
//! Taps are captured read-only directly into row-major BF16 `[rows, num_taps * hidden]` so any
//! accepted prefix `0..keep` slices zero-copy into [`dflash::GpuDrafter::append`]. Capturing taps
//! mutates no byte of the target hidden state or logits.

use dflash::{DraftTarget, DraftTargetGpu, Embedding, TargetFacts};
use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, BufKind, Elem, View};
use ops::{Ops, OpsError};

use crate::config::Qwen4Config;
use crate::error::{Qwen4Error, Result};
use crate::gpu::{K, Kit, flag};
use crate::gpu_weights::{GpuEmbed, GpuLinear};
use crate::model::Qwen4Model;
use crate::weights_hrnax::embed_int8_block128;

/// Verified `RadixArk/Qwen4-35B-A3B-Dflash2` target tap layer IDs (`PLAN-qwen4-35b-a3b.md §1.1`).
pub const QWEN4_35B_TAP_IDS: [u32; 5] = [19, 23, 27, 31, 35];

/// Verified `RadixArk/Qwen4-35B-A3B-Dflash2` mask token ID (`PLAN-qwen4-35b-a3b.md §1.1`).
pub const QWEN4_35B_MASK_ID: u32 = 248_077;

const TAPS_MSL: &str = include_str!("../msl/qwen4_taps.metal");

const TAP_HC_EXTRACT: K = K {
    name: "qwen4_tap_hc_extract",
    header: "#define QWEN4_TAP_HC_EXTRACT 1\n",
    body: TAPS_MSL,
    inputs: &[
        "h",
        "num_rows",
        "chunk_row_start",
        "dst_row_offset",
        "tap_slot",
        "num_taps",
        "hc_count",
        "hidden",
        "inv_hc",
    ],
    outputs: &["out"],
};

const TAP_COPY_HIDDEN: K = K {
    name: "qwen4_tap_copy_hidden",
    header: "#define QWEN4_TAP_COPY_HIDDEN 1\n",
    body: TAPS_MSL,
    inputs: &[
        "x",
        "num_rows",
        "chunk_row_start",
        "dst_row_offset",
        "tap_slot",
        "num_taps",
        "hidden",
    ],
    outputs: &["out"],
};

/// How a single `[hidden]` tap vector is extracted from Qwen4's 4-stream Hyper-Connection state
/// at each `target_layer_id`.
///
/// Configurable at runtime so real-model bring-up (Window W-Q2) can lock the exact SGLang/RadixArk
/// tap convention with zero code changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Qwen4TapMode {
    /// Mean across the `hc_count` (4) Hyper-Connection streams immediately after layer `id`:
    /// `tap[t, j] = mean_{s=0..hc_count}(H[t, s, j])`.
    PostLayerStreamMean,
    /// Collapsed hidden input `x_attn [rows, hidden]` produced by layer `id + 1`'s
    /// `attn_hyper_connection.pre_block` (or `final_hc_mixer.pre_block` when `id + 1 == num_layers`).
    ///
    /// Default for `RadixArk/Qwen4-35B-A3B-Dflash2` (verified cross-engine: `+25%` acceptance vs
    /// stream mean).
    #[default]
    NextAttnHcMixed,
    /// Stream `0` slice of the Hyper-Connection state immediately after layer `id`:
    /// `tap[t, j] = H[t, 0, j]`.
    PostLayerStream0,
}

impl Qwen4Config {
    /// [`TargetFacts`] for `Qwen/Qwen4-35B-A3B` paired with `RadixArk/Qwen4-35B-A3B-Dflash2`
    /// (`tap_ids = [19, 23, 27, 31, 35]`, `mask_id = 248_077`, `softcap = None`, `Embedding::Raw`).
    pub fn dflash_target_facts(&self) -> TargetFacts {
        self.dflash_target_facts_with(QWEN4_35B_TAP_IDS.to_vec(), QWEN4_35B_MASK_ID)
    }

    /// [`TargetFacts`] for a Qwen4 config (including compact synthetic toy packs) with custom
    /// `tap_ids` and `mask_id` (`softcap = None`, `Embedding::Raw`).
    pub fn dflash_target_facts_with(&self, tap_ids: Vec<u32>, mask_id: u32) -> TargetFacts {
        let h = self.text_config.hidden_size as usize;
        let v = self.text_config.vocab_size as usize;
        TargetFacts {
            tap_ids,
            tap_width: h,
            hidden: h,
            vocab_rows: v,
            valid_vocab: v,
            mask_id,
            softcap: None,
            embedding: Embedding::Raw,
        }
    }
}

/// Reusable GPU buffer capturing Qwen4 DFlash2 taps directly in row-major BF16
/// `[rows, tap_ids.len() * hidden]` for `prefill_with_taps`, `prefill_with_ring`, and `verify_chain`.
pub struct Qwen4TapBufs<B: Backend> {
    tap_ids: Vec<u32>,
    hidden: u32,
    max_rows: u32,
    mode: Qwen4TapMode,
    /// Row-major BF16 `[max_rows, tap_ids.len() * hidden]`.
    buf: View<B>,
}

impl<B: Backend> Qwen4TapBufs<B> {
    /// Allocates a reusable BF16 tap buffer holding up to `max_rows` rows of
    /// `tap_ids.len() * hidden` elements.
    pub fn alloc(
        backend: &B,
        tap_ids: Vec<u32>,
        hidden: u32,
        max_rows: u32,
        mode: Qwen4TapMode,
    ) -> Result<Self> {
        if tap_ids.is_empty() || hidden == 0 || max_rows == 0 {
            return Err(Qwen4Error::InvalidInput(format!(
                "Qwen4TapBufs::alloc requires non-empty tap_ids ({}), hidden ({hidden}), max_rows ({max_rows})",
                tap_ids.len()
            )));
        }
        let len = u64::from(max_rows) * (tap_ids.len() as u64) * u64::from(hidden);
        let raw = backend.alloc((len * 2).max(4), BufKind::Scratch)?;
        Ok(Self {
            tap_ids,
            hidden,
            max_rows,
            mode,
            buf: View::new(raw, Elem::BF16, len),
        })
    }

    /// Allocates a buffer sized for `drafter_cfg` using the default [`Qwen4TapMode::NextAttnHcMixed`].
    pub fn for_drafter(backend: &B, cfg: &dflash::DrafterConfig, max_rows: u32) -> Result<Self> {
        Self::alloc(
            backend,
            cfg.tap_ids.clone(),
            cfg.hidden as u32,
            max_rows,
            Qwen4TapMode::default(),
        )
    }

    pub fn tap_ids(&self) -> &[u32] {
        &self.tap_ids
    }

    pub fn num_taps(&self) -> u32 {
        self.tap_ids.len() as u32
    }

    pub fn hidden(&self) -> u32 {
        self.hidden
    }

    pub fn max_rows(&self) -> u32 {
        self.max_rows
    }

    pub fn mode(&self) -> Qwen4TapMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: Qwen4TapMode) {
        self.mode = mode;
    }

    /// Width of one token's concatenated taps (`num_taps * hidden`).
    pub fn tap_row_width(&self) -> u64 {
        (self.tap_ids.len() as u64) * u64::from(self.hidden)
    }

    /// Zero-copy BF16 slice `[rows, num_taps * hidden]` ready for [`dflash::GpuDrafter::append`].
    pub fn view_for(&self, rows: u32) -> Result<View<B>> {
        if rows > self.max_rows {
            return Err(Qwen4Error::InvalidInput(format!(
                "Qwen4TapBufs: requested {rows} rows > capacity {}",
                self.max_rows
            )));
        }
        Ok(self.buf.slice(0, u64::from(rows) * self.tap_row_width()))
    }

    /// Alias for [`Self::view_for`]: zero-copy BF16 view of the first `keep` accepted rows.
    pub fn prefix(&self, keep: u32) -> Result<View<B>> {
        self.view_for(keep)
    }

    /// Reads the first `rows` captured BF16 tap rows back to the host as exact FP32 values.
    pub fn read_f32(&self, backend: &B, rows: u32) -> Result<Vec<f32>> {
        let view = self.view_for(rows)?;
        let mut bytes = vec![0u8; view.bytes() as usize];
        if !bytes.is_empty() {
            backend.read(&view.buf, view.offset, &mut bytes)?;
        }
        Ok(host::decode_f32(Elem::BF16, &bytes))
    }
}

/// Internal descriptor passed into `run_chunk_internal` to capture selected rows into a
/// BF16 `[total_rows, tap_ids.len() * hidden]` destination buffer.
pub(crate) struct TapCapture<'a, B: Backend> {
    pub tap_ids: &'a [u32],
    pub mode: Qwen4TapMode,
    pub dst: &'a View<B>,
    /// Row index inside `dst` where the first captured row from this chunk is written.
    pub dst_row_offset: u32,
    /// First row within this chunk (`0..rows`) to capture (supports tail-only prefill capture).
    pub chunk_row_start: u32,
}

impl<B: Backend> TapCapture<'_, B> {
    /// Captures a tap from `H [rows, hc_count, hidden]` (`PostLayerStreamMean` or `PostLayerStream0`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_hc_state(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        h: &View<B>,
        rows: u32,
        hc_count: u32,
        hidden: u32,
        tap_slot: u32,
    ) -> Result<()> {
        if self.chunk_row_start >= rows {
            return Ok(());
        }
        let num_rows = rows - self.chunk_row_start;
        self.record_hc_state_range(
            kit,
            batch,
            h,
            self.chunk_row_start,
            num_rows,
            hc_count,
            hidden,
            tap_slot,
        )
    }

    /// Captures `num_rows` rows starting at `row_start` from `H [total_rows, hc_count, hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_hc_state_range(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        h: &View<B>,
        row_start: u32,
        num_rows: u32,
        hc_count: u32,
        hidden: u32,
        tap_slot: u32,
    ) -> Result<()> {
        if num_rows == 0 {
            return Ok(());
        }
        let stream0_only = matches!(self.mode, Qwen4TapMode::PostLayerStream0);
        let inv_hc = 1.0f32 / (hc_count as f32);
        TAP_HC_EXTRACT.run(
            kit,
            batch,
            &[("STREAM0_ONLY", flag(stream0_only))],
            &[
                Arg::Buf(h),
                Arg::scalar_u32(num_rows),
                Arg::scalar_u32(row_start),
                Arg::scalar_u32(self.dst_row_offset),
                Arg::scalar_u32(tap_slot),
                Arg::scalar_u32(self.tap_ids.len() as u32),
                Arg::scalar_u32(hc_count),
                Arg::scalar_u32(hidden),
                Arg::scalar_f32(inv_hc),
            ],
            &[self.dst],
            [hidden, num_rows, 1],
            [256, 1, 1],
        )
    }

    /// Captures a tap from an already-collapsed hidden tensor `x [rows, hidden]` (`NextAttnHcMixed`
    /// or final mixer output).
    #[allow(clippy::too_many_arguments)]
    pub fn record_hidden(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        hidden: u32,
        tap_slot: u32,
    ) -> Result<()> {
        if self.chunk_row_start >= rows {
            return Ok(());
        }
        let num_rows = rows - self.chunk_row_start;
        self.record_hidden_range(
            kit,
            batch,
            x,
            self.chunk_row_start,
            num_rows,
            hidden,
            tap_slot,
        )
    }

    /// Captures `num_rows` rows starting at `row_start` from collapsed hidden `x [total_rows, hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_hidden_range(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        row_start: u32,
        num_rows: u32,
        hidden: u32,
        tap_slot: u32,
    ) -> Result<()> {
        if num_rows == 0 {
            return Ok(());
        }
        TAP_COPY_HIDDEN.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(x),
                Arg::scalar_u32(num_rows),
                Arg::scalar_u32(row_start),
                Arg::scalar_u32(self.dst_row_offset),
                Arg::scalar_u32(tap_slot),
                Arg::scalar_u32(self.tap_ids.len() as u32),
                Arg::scalar_u32(hidden),
            ],
            &[self.dst],
            [hidden, num_rows, 1],
            [256, 1, 1],
        )
    }
}

/// Adapts a loaded [`Qwen4Model`] to [`dflash::DraftTarget`] and [`dflash::DraftTargetGpu`]
/// (`Embedding::Raw` via `embed_tokens`, uncapped `lm_head` with `softcap: None`).
pub struct Qwen4DraftTarget<'a, B: Backend> {
    model: &'a Qwen4Model<B>,
    facts: TargetFacts,
}

impl<'a, B: Backend> Qwen4DraftTarget<'a, B> {
    /// Creates a [`Qwen4DraftTarget`] using explicit `tap_ids` and `mask_id`.
    pub fn new(model: &'a Qwen4Model<B>, tap_ids: Vec<u32>, mask_id: u32) -> Self {
        let facts = model.config().dflash_target_facts_with(tap_ids, mask_id);
        Self { model, facts }
    }

    /// Creates a [`Qwen4DraftTarget`] matching an admitted [`dflash::DrafterConfig`].
    pub fn from_drafter_cfg(model: &'a Qwen4Model<B>, cfg: &dflash::DrafterConfig) -> Self {
        Self::new(model, cfg.tap_ids.clone(), cfg.mask_id)
    }

    pub fn model(&self) -> &'a Qwen4Model<B> {
        self.model
    }
}

impl<B: Backend> DraftTarget for Qwen4DraftTarget<'_, B> {
    fn facts(&self) -> &TargetFacts {
        &self.facts
    }

    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let b = self.model.backend();
        let h = self.facts.hidden;
        let len = (ids.len() * h) as u64;
        if len == 0 {
            return Vec::new();
        }
        let out = View::new(
            b.alloc((len * 2).max(4), BufKind::Scratch)
                .expect("embed scratch"),
            Elem::BF16,
            len,
        );
        let mut batch = b.begin();
        self.embed_gpu(self.model.ops(), &mut batch, ids, &out)
            .expect("Qwen4DraftTarget::embed_gpu");
        b.wait(b.commit(batch)).expect("embed batch wait");
        let mut raw = vec![0u8; out.bytes() as usize];
        b.read(&out.buf, out.offset, &mut raw)
            .expect("read embed out");
        host::decode_f32(Elem::BF16, &raw)
    }

    fn head_logits(&self, rows: &[f32], n: usize) -> Vec<f32> {
        let b = self.model.backend();
        let h = self.facts.hidden;
        let v = self.facts.valid_vocab;
        if n == 0 {
            return Vec::new();
        }
        let in_bytes = host::encode_f32(Elem::BF16, rows);
        let in_buf = b
            .alloc((in_bytes.len() as u64).max(4), BufKind::Scratch)
            .expect("head in scratch");
        b.write(&in_buf, 0, &in_bytes).expect("write head in");
        let x = View::new(in_buf, Elem::BF16, (n * h) as u64);

        let out_len = (n * v) as u64;
        let logits = View::new(
            b.alloc((out_len * 4).max(4), BufKind::Scratch)
                .expect("head out scratch"),
            Elem::F32,
            out_len,
        );
        let mut batch = b.begin();
        self.head_gpu(self.model.ops(), &mut batch, &x, n as u32, &logits)
            .expect("Qwen4DraftTarget::head_gpu");
        b.wait(b.commit(batch)).expect("head batch wait");
        let mut raw = vec![0u8; logits.bytes() as usize];
        b.read(&logits.buf, logits.offset, &mut raw)
            .expect("read head logits");
        host::decode_f32(Elem::F32, &raw)
    }
}

impl<B: Backend> DraftTargetGpu<B> for Qwen4DraftTarget<'_, B> {
    fn embed_gpu(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        ids: &[u32],
        out: &View<B>,
    ) -> std::result::Result<(), OpsError> {
        let n = ids.len() as u32;
        let d = self.model.config().text_config.hidden_size;
        let nd = u64::from(n) * u64::from(d);
        if out.elem != Elem::BF16 || out.len != nd {
            return Err(OpsError::ViewMismatch {
                what: "qwen4 embed_gpu out",
                detail: format!("{:?} × {}, want BF16 × {nd}", out.elem, out.len),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let b = ops.backend();
        let idv = ops.scratch(batch, Elem::U32, u64::from(n))?;
        b.write(&idv.buf, idv.offset, &host::u32_bytes(ids))?;
        match self.model.embed_tokens() {
            GpuEmbed::Bf16 {
                table, hidden_size, ..
            } => {
                if table.elem == Elem::BF16 {
                    ops.gather_rows(batch, table, *hidden_size, &idv, 1, out)
                } else {
                    let tmp = ops.scratch(batch, table.elem, nd)?;
                    ops.gather_rows(batch, table, *hidden_size, &idv, 1, &tmp)?;
                    ops.cast(batch, &tmp, out)
                }
            }
            GpuEmbed::MlxAffine(qw) => ops.embed_q_affine(batch, qw, &idv, out),
            GpuEmbed::Int8Block128 {
                weight_i8,
                scales_f16,
                hidden_size,
                ..
            } => embed_int8_block128(
                self.model.kit(),
                batch,
                weight_i8,
                scales_f16,
                &idv,
                n,
                1,
                *hidden_size,
                out,
            )
            .map_err(|e| match e {
                Qwen4Error::Gpu(g) => OpsError::Gpu(g),
                Qwen4Error::Ops(o) => o,
                other => OpsError::Shape(other.to_string()),
            }),
        }
    }

    fn head_gpu(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> std::result::Result<(), OpsError> {
        let d = self.model.config().text_config.hidden_size;
        let v = self.model.config().text_config.vocab_size;
        if rows.elem != Elem::BF16 || rows.len != u64::from(n) * u64::from(d) {
            return Err(OpsError::ViewMismatch {
                what: "qwen4 head_gpu rows",
                detail: format!(
                    "{:?} × {}, want BF16 × {}",
                    rows.elem,
                    rows.len,
                    u64::from(n) * u64::from(d)
                ),
            });
        }
        if logits.elem != Elem::F32 || logits.len != u64::from(n) * u64::from(v) {
            return Err(OpsError::ViewMismatch {
                what: "qwen4 head_gpu logits",
                detail: format!(
                    "{:?} × {}, want F32 × {}",
                    logits.elem,
                    logits.len,
                    u64::from(n) * u64::from(v)
                ),
            });
        }
        if n == 0 {
            return Ok(());
        }
        if let Some(bf) = self.model.lm_head().as_bf16_dense() {
            return self
                .model
                .kit()
                .hrnax
                .bf16_project(batch, &bf, rows, n, logits)
                .map_err(|e| match e {
                    hrnax_kernels::KernelError::Gpu(g) => OpsError::Gpu(g),
                    other => OpsError::Shape(other.to_string()),
                });
        }
        match self.model.lm_head() {
            GpuLinear::Bf16(pw) => ops.matmul(batch, pw, rows, n, logits),
            GpuLinear::MlxAffine(qw) => ops.linear_q_affine(batch, qw, rows, n, logits),
            GpuLinear::Hrnax { .. }
            | GpuLinear::HrnaxT6 { .. }
            | GpuLinear::HrnaxZipfHead(_)
            | GpuLinear::Exl3(_) => self
                .model
                .lm_head()
                .forward(self.model.kit(), batch, rows, n, logits)
                .map_err(|e| match e {
                    Qwen4Error::Gpu(g) => OpsError::Gpu(g),
                    Qwen4Error::Ops(o) => o,
                    other => OpsError::Shape(other.to_string()),
                }),
        }
    }
}
