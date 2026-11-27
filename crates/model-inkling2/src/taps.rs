//! Drafter taps, tap packing, and the [`dflash::DraftTargetGpu`] implementation for Inkling 2
//!.
//!
//! During a target forward (`Model::prefill` or `Model::step`), [`crate::Taps`] copies the stream
//! entering visits `5, 23, 41` and the final-norm output (`48`) as read-only copies into FP32
//! `[num_taps][rows][hidden]`. Turning taps on changes no byte of the target (test
//! `taps_change_no_byte`). [`pack_taps`] repacks a contiguous slice of those rows into BF16
//! `[keep_rows][num_taps * hidden]` for [`dflash::GpuDrafter::append`].
//!
//! [`InklingDraftTarget`] exposes the target's normed input embedding (`embed_norm(embed(ids))`)
//! and uncapped head over `0..unpadded_vocab` to `dflash` without duplicating weights.

use dflash::{DraftTarget, DraftTargetGpu, Embedding, Softcap, SoftcapMode, TargetFacts};
use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, BufKind, Elem, View};
use model_common::{Phase, Result as ModelResult};
use ops::{Ops, OpsError};

use crate::attend::MAX_DECODE_ROWS;
use crate::gpu::{K, Kit, Result, count, exact, shape};
use crate::model::Model;
use crate::twin::TextConfig;

/// The published `Inkling-2-Mini-DFlash2` capture ids: streams entering visits 5, 23, 41, plus
/// the output after the final norm (48 = visit count; `docs/dflash2-notes.md` §3).
pub const INKLING2_TAP_IDS: [u32; 4] = [5, 23, 41, 48];

/// The published `Inkling-2-Mini-DFlash2` mask token id (`<|unused_200056|>`).
pub const INKLING2_MASK_ID: u32 = 200_056;

/// Maximum prefill tail positions kept in the drafter ring (`sliding_window - 1`, §9.3).
pub const MAX_PREFILL_TAP_ROWS: usize = 2_047;

const PACK_TAPS: K = K {
    name: "ik_pack_taps",
    header: "",
    body: include_str!("../msl/pack_taps.metal"),
    inputs: &[
        "src",
        "path",
        "num_taps",
        "total_rows",
        "row_start",
        "keep_rows",
        "hidden",
    ],
    outputs: &["out"],
};

const SLICE_COLS: K = K {
    name: "ik_slice_cols",
    header: "",
    body: include_str!("../msl/slice_cols.metal"),
    inputs: &["x", "rows", "V", "keep"],
    outputs: &["out"],
};

/// Build [`TargetFacts`] for an Inkling [`TextConfig`] with the given `tap_ids` and `mask_id`.
pub fn target_facts(cfg: &TextConfig, tap_ids: Vec<u32>, mask_id: u32) -> TargetFacts {
    TargetFacts {
        tap_ids,
        tap_width: cfg.hidden,
        hidden: cfg.hidden,
        vocab_rows: cfg.vocab,
        valid_vocab: cfg.unpadded_vocab,
        mask_id,
        softcap: Some(Softcap {
            cap: cfg.logit_cap as f32,
            mode: SoftcapMode::AfterCorrection,
        }),
        embedding: Embedding::Normed,
    }
}

/// [`TargetFacts`] for the published Inkling 2 Mini model and `Inkling-2-Mini-DFlash2` drafter.
pub fn inkling2_target_facts(cfg: &TextConfig) -> TargetFacts {
    target_facts(cfg, INKLING2_TAP_IDS.to_vec(), INKLING2_MASK_ID)
}

/// Repack captured taps from tap-major FP32 `[num_taps][total_rows][hidden]` into row-major BF16
/// `[keep_rows][num_taps * hidden]` for rows `row_start .. row_start + keep_rows`.
#[allow(clippy::too_many_arguments)]
pub fn pack_taps<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    src: &View<B>,
    num_taps: u32,
    total_rows: u32,
    row_start: u32,
    keep_rows: u32,
    hidden: u32,
    dst: &View<B>,
) -> Result<()> {
    pack_taps_inner(
        kit, batch, src, None, num_taps, total_rows, row_start, keep_rows, hidden, dst,
    )
}

/// [`pack_taps`] gathering non-contiguous accepted rows `path[0..keep_rows]` (U32, T21 F4).
#[allow(clippy::too_many_arguments)]
pub fn pack_taps_path<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    src: &View<B>,
    path: &View<B>,
    num_taps: u32,
    total_rows: u32,
    keep_rows: u32,
    hidden: u32,
    dst: &View<B>,
) -> Result<()> {
    pack_taps_inner(
        kit,
        batch,
        src,
        Some(path),
        num_taps,
        total_rows,
        0,
        keep_rows,
        hidden,
        dst,
    )
}

#[allow(clippy::too_many_arguments)]
fn pack_taps_inner<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    src: &View<B>,
    path: Option<&View<B>>,
    num_taps: u32,
    total_rows: u32,
    row_start: u32,
    keep_rows: u32,
    hidden: u32,
    dst: &View<B>,
) -> Result<()> {
    if num_taps == 0
        || hidden == 0
        || total_rows == 0
        || (path.is_none() && row_start + keep_rows > total_rows)
        || keep_rows > total_rows
    {
        return Err(shape(format!(
            "pack_taps: taps={num_taps} total={total_rows} start={row_start} keep={keep_rows} hidden={hidden}"
        )));
    }
    exact(
        "pack_taps.src",
        src,
        Elem::F32,
        u64::from(num_taps) * u64::from(total_rows) * u64::from(hidden),
    )?;
    exact(
        "pack_taps.dst",
        dst,
        Elem::BF16,
        u64::from(keep_rows) * u64::from(num_taps) * u64::from(hidden),
    )?;
    if keep_rows == 0 {
        return Ok(());
    }
    let tap_row = count("pack_taps tap_row", u64::from(num_taps) * u64::from(hidden))?;
    let has_path = path.is_some();
    let pview = path.unwrap_or(src);
    PACK_TAPS.run(
        kit,
        batch,
        &[("PATH", gpu_rt::TemplateValue::Bool(has_path))],
        &[
            Arg::Buf(src),
            Arg::Buf(pview),
            Arg::scalar_u32(num_taps),
            Arg::scalar_u32(total_rows),
            Arg::scalar_u32(row_start),
            Arg::scalar_u32(keep_rows),
            Arg::scalar_u32(hidden),
        ],
        &[dst],
        [tap_row, keep_rows, 1],
        [64, 1, 1],
    )
}

/// Copy the first `keep` FP32 columns of each row from `x` `[rows][v_in]` into `out` `[rows][keep]`.
pub fn slice_cols<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    v_in: u32,
    keep: u32,
    out: &View<B>,
) -> Result<()> {
    if rows == 0 || keep == 0 || keep > v_in {
        return Err(shape(format!(
            "slice_cols: rows={rows} v_in={v_in} keep={keep}"
        )));
    }
    exact(
        "slice_cols.x",
        x,
        Elem::F32,
        u64::from(rows) * u64::from(v_in),
    )?;
    exact(
        "slice_cols.out",
        out,
        Elem::F32,
        u64::from(rows) * u64::from(keep),
    )?;
    SLICE_COLS.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(x),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(v_in),
            Arg::scalar_u32(keep),
        ],
        &[out],
        [count("slice_cols keep", u64::from(keep))?, rows, 1],
        [64, 1, 1],
    )
}

/// Reusable device buffers for capturing and packing decode-step taps (up to [`MAX_DECODE_ROWS`] = 8
/// rows) without per-round allocations.
pub struct TapBufs<B: Backend> {
    pub num_taps: u32,
    pub hidden: u32,
    /// FP32 `[num_taps][MAX_DECODE_ROWS][hidden]`
    raw: View<B>,
    /// BF16 `[MAX_DECODE_ROWS][num_taps * hidden]`
    packed: View<B>,
}

impl<B: Backend> TapBufs<B> {
    pub fn alloc(b: &B, num_taps: u32, hidden: u32) -> ModelResult<Self> {
        let max_len = u64::from(num_taps) * u64::from(MAX_DECODE_ROWS) * u64::from(hidden);
        let raw_buf = b.alloc((max_len * 4).max(4), BufKind::Scratch)?;
        let packed_buf = b.alloc((max_len * 2).max(4), BufKind::Scratch)?;
        Ok(Self {
            num_taps,
            hidden,
            raw: View::new(raw_buf, Elem::F32, max_len),
            packed: View::new(packed_buf, Elem::BF16, max_len),
        })
    }

    /// FP32 tap capture view sized for `rows` (`1..=MAX_DECODE_ROWS`).
    pub fn raw_for(&self, rows: u32) -> View<B> {
        assert!((1..=MAX_DECODE_ROWS).contains(&rows));
        self.raw.slice(
            0,
            u64::from(self.num_taps) * u64::from(rows) * u64::from(self.hidden),
        )
    }

    /// BF16 packed view sized for `rows` (`1..=MAX_DECODE_ROWS`).
    pub fn packed_for(&self, rows: u32) -> View<B> {
        assert!((1..=MAX_DECODE_ROWS).contains(&rows));
        self.packed.slice(
            0,
            u64::from(rows) * u64::from(self.num_taps) * u64::from(self.hidden),
        )
    }
}

/// Adapts a loaded Inkling [`Model`] to [`dflash::DraftTargetGpu`] (normed input embedding, uncapped
/// head over `0..unpadded_vocab`).
pub struct InklingDraftTarget<'a, B: Backend> {
    model: &'a Model<B>,
    facts: TargetFacts,
}

impl<'a, B: Backend> InklingDraftTarget<'a, B> {
    pub fn new(model: &'a Model<B>, tap_ids: Vec<u32>, mask_id: u32) -> Self {
        let facts = target_facts(&model.cfg, tap_ids, mask_id);
        Self { model, facts }
    }

    pub fn from_drafter_cfg(model: &'a Model<B>, cfg: &dflash::DrafterConfig) -> Self {
        Self::new(model, cfg.tap_ids.clone(), cfg.mask_id)
    }

    pub fn model(&self) -> &'a Model<B> {
        self.model
    }
}

impl<B: Backend> DraftTarget for InklingDraftTarget<'_, B> {
    fn facts(&self) -> &TargetFacts {
        &self.facts
    }

    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let b = self.model.cx.backend();
        let h = self.facts.hidden;
        let len = (ids.len() * h) as u64;
        let out = View::new(
            b.alloc((len * 2).max(4), BufKind::Scratch)
                .expect("embed scratch"),
            Elem::BF16,
            len,
        );
        let mut batch = b.begin();
        self.embed_gpu(&self.model.cx.ops, &mut batch, ids, &out)
            .expect("embed_gpu");
        b.wait(b.commit(batch)).expect("embed batch");
        self.model.read(&out).expect("read embed")
    }

    fn head_logits(&self, rows: &[f32], n: usize) -> Vec<f32> {
        let b = self.model.cx.backend();
        let h = self.facts.hidden;
        let v = self.facts.valid_vocab;
        let in_bytes = host::encode_f32(Elem::BF16, rows);
        let in_buf = b
            .alloc((in_bytes.len() as u64).max(4), BufKind::Scratch)
            .expect("head in");
        b.write(&in_buf, 0, &in_bytes).expect("write head in");
        let x = View::new(in_buf, Elem::BF16, (n * h) as u64);
        let out_len = (n * v) as u64;
        let logits = View::new(
            b.alloc((out_len * 4).max(4), BufKind::Scratch)
                .expect("head out"),
            Elem::F32,
            out_len,
        );
        let mut batch = b.begin();
        self.head_gpu(&self.model.cx.ops, &mut batch, &x, n as u32, &logits)
            .expect("head_gpu");
        b.wait(b.commit(batch)).expect("head batch");
        self.model.read(&logits).expect("read head logits")
    }
}

impl<B: Backend> DraftTargetGpu<B> for InklingDraftTarget<'_, B> {
    fn embed_gpu(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        ids: &[u32],
        out: &View<B>,
    ) -> std::result::Result<(), OpsError> {
        let n = ids.len() as u32;
        let d = self.model.cfg.hidden as u32;
        let nd = u64::from(n) * u64::from(d);
        exact("embed_gpu.out", out, Elem::BF16, nd)?;
        if n == 0 {
            return Ok(());
        }
        let b = ops.backend();
        let id_bytes = host::u32_bytes(ids);
        let idv = ops.scratch(batch, Elem::U32, u64::from(n))?;
        b.write(&idv.buf, idv.offset, &id_bytes)?;
        let emb = ops.scratch(batch, self.model.embed.elem, nd)?;
        ops.gather_rows(batch, &self.model.embed, d, &idv, 1, &emb)?;
        ops.rms_norm(
            batch,
            &emb,
            n,
            d,
            Some(&self.model.embed_norm),
            self.model.cfg.eps as f32,
            out,
        )
    }

    fn head_gpu(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> std::result::Result<(), OpsError> {
        let d = self.model.cfg.hidden as u32;
        let valid = self.model.cfg.unpadded_vocab as u32;
        exact(
            "head_gpu.rows",
            rows,
            Elem::BF16,
            u64::from(n) * u64::from(d),
        )?;
        exact(
            "head_gpu.logits",
            logits,
            Elem::F32,
            u64::from(n) * u64::from(valid),
        )?;
        if n == 0 {
            return Ok(());
        }
        let map_err = |e: model_common::ModelError| match e {
            model_common::ModelError::Ops(oe) => oe,
            model_common::ModelError::Gpu(ge) => OpsError::Gpu(ge),
            other => OpsError::Shape(other.to_string()),
        };
        if self.model.head_out == valid {
            self.model
                .head
                .apply(&self.model.cx, batch, rows, n, Phase::Decode, logits)
                .map_err(map_err)
        } else {
            let raw = ops.scratch(
                batch,
                Elem::F32,
                u64::from(n) * u64::from(self.model.head_out),
            )?;
            self.model
                .head
                .apply(&self.model.cx, batch, rows, n, Phase::Decode, &raw)
                .map_err(map_err)?;
            slice_cols(
                &self.model.kit,
                batch,
                &raw,
                n,
                self.model.head_out,
                valid,
                logits,
            )
        }
    }

    fn head_stride(&self) -> usize {
        self.model.head_out as usize
    }

    fn head_gpu_strided(
        &self,
        _ops: &Ops<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> std::result::Result<(), OpsError> {
        let d = self.model.cfg.hidden as u32;
        exact(
            "head_gpu_strided.rows",
            rows,
            Elem::BF16,
            u64::from(n) * u64::from(d),
        )?;
        exact(
            "head_gpu_strided.logits",
            logits,
            Elem::F32,
            u64::from(n) * u64::from(self.model.head_out),
        )?;
        if n == 0 {
            return Ok(());
        }
        self.model
            .head
            .apply(&self.model.cx, batch, rows, n, Phase::Decode, logits)
            .map_err(|e| match e {
                model_common::ModelError::Ops(oe) => oe,
                model_common::ModelError::Gpu(ge) => OpsError::Gpu(ge),
                other => OpsError::Shape(other.to_string()),
            })
    }
}
