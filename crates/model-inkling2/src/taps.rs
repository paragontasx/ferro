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

use std::sync::Arc;

use dflash::{DraftTarget, DraftTargetGpu, Embedding, HotHead, Softcap, SoftcapMode, TargetFacts};
use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, BufKind, Elem, View};
use hrnax_format::Tier;
use hrnax_kernels::HrnaxKernels;
use model_common::{Linear, Phase, Result as ModelResult};
use ops::{Ops, OpsError};

use crate::attend::MAX_BATCH_DECODE_ROWS;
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

/// Reusable device buffers for capturing and packing decode-step taps (up to
/// [`MAX_BATCH_DECODE_ROWS`] = 64 rows) without per-round allocations.
pub struct TapBufs<B: Backend> {
    pub num_taps: u32,
    pub hidden: u32,
    /// FP32 `[num_taps][MAX_BATCH_DECODE_ROWS][hidden]`
    raw: View<B>,
    /// BF16 `[MAX_BATCH_DECODE_ROWS][num_taps * hidden]`
    packed: View<B>,
}

impl<B: Backend> TapBufs<B> {
    pub fn alloc(b: &B, num_taps: u32, hidden: u32) -> ModelResult<Self> {
        let max_len = u64::from(num_taps) * u64::from(MAX_BATCH_DECODE_ROWS) * u64::from(hidden);
        let raw_buf = b.alloc((max_len * 4).max(4), BufKind::Scratch)?;
        let packed_buf = b.alloc((max_len * 2).max(4), BufKind::Scratch)?;
        Ok(Self {
            num_taps,
            hidden,
            raw: View::new(raw_buf, Elem::F32, max_len),
            packed: View::new(packed_buf, Elem::BF16, max_len),
        })
    }

    /// FP32 tap capture view sized for `rows` (`1..=MAX_BATCH_DECODE_ROWS`).
    pub fn raw_for(&self, rows: u32) -> View<B> {
        assert!((1..=MAX_BATCH_DECODE_ROWS).contains(&rows));
        self.raw.slice(
            0,
            u64::from(self.num_taps) * u64::from(rows) * u64::from(self.hidden),
        )
    }

    /// BF16 packed view sized for `rows` (`1..=MAX_BATCH_DECODE_ROWS`).
    pub fn packed_for(&self, rows: u32) -> View<B> {
        assert!((1..=MAX_BATCH_DECODE_ROWS).contains(&rows));
        self.packed.slice(
            0,
            u64::from(rows) * u64::from(self.num_taps) * u64::from(self.hidden),
        )
    }
}

/// Per-row mid-riser Q4 hot-vocab draft head built on load from `model.head` and `hot_ids`.
/// Supports `Linear::Hrnax` (`T8` or `T4`, sharing `hrq_su` with zero duplication), `Linear::Bf16`,
/// and `Linear::Plain`.
pub struct HotDraftHead<B: Backend> {
    pub w: View<B>,
    pub s: View<B>,
    pub ids: View<B>,
    pub su: Option<View<B>>,
    hrnax: Option<Arc<HrnaxKernels<B>>>,
    kit: dflash::Kit<B>,
    pub hot_n: usize,
    pub in_features: u32,
}

fn quantize_row_mid_riser_q4(row: &[f32], w_out: &mut Vec<u8>, s_out: &mut Vec<u8>) {
    let mut max_abs = 0.0f32;
    for &v in row {
        max_abs = max_abs.max(v.abs());
    }
    let scale_f32 = if max_abs == 0.0 { 0.0 } else { max_abs / 7.5 };
    let mut s_le = host::encode_f32(Elem::F16, &[scale_f32]);
    let mut scale_q = host::decode_f32(Elem::F16, &s_le)[0];
    if max_abs > 0.0 && scale_q == 0.0 {
        s_le = vec![0x01, 0x00];
        scale_q = host::decode_f32(Elem::F16, &s_le)[0];
    }
    s_out.extend_from_slice(&s_le);
    let inv_s = if scale_q == 0.0 { 0.0 } else { 1.0 / scale_q };
    for pair in row.as_chunks::<2>().0 {
        let q0 = if scale_q == 0.0 {
            0i8
        } else {
            ((pair[0] * inv_s) - 0.5).round().clamp(-8.0, 7.0) as i8
        };
        let q1 = if scale_q == 0.0 {
            0i8
        } else {
            ((pair[1] * inv_s) - 0.5).round().clamp(-8.0, 7.0) as i8
        };
        let n0 = (q0 + 8) as u8;
        let n1 = (q1 + 8) as u8;
        w_out.push((n0 & 0x0F) | ((n1 & 0x0F) << 4));
    }
}

impl<B: Backend> HotDraftHead<B> {
    /// Build a quantized `Q4` hot-vocab draft head from `model.head` for the admitted `hot_ids`.
    pub fn build(model: &Model<B>, hot_ids: &[u32]) -> std::result::Result<Self, OpsError> {
        let hot_n = hot_ids.len();
        let valid = model.cfg.unpadded_vocab;
        if hot_n == 0 || hot_n > valid {
            return Err(OpsError::Shape(format!(
                "HotDraftHead: invalid hot_n={hot_n} (valid_vocab={valid})"
            )));
        }
        let d = model.head.in_features();
        if d == 0 || !d.is_multiple_of(2) {
            return Err(OpsError::Shape(format!(
                "HotDraftHead: hidden {d} must be a positive multiple of 2"
            )));
        }
        for &id in hot_ids {
            if id as usize >= valid {
                return Err(OpsError::Shape(format!(
                    "HotDraftHead: token id {id} >= valid_vocab {valid}"
                )));
            }
        }

        let b = model.cx.backend();
        let d_us = d as usize;
        let mut w_q4 = Vec::with_capacity(hot_n * (d_us / 2));
        let mut s_q4 = Vec::with_capacity(hot_n * 2);
        let mut row_f32 = vec![0.0f32; d_us];

        let (su, hrnax) = match &model.head {
            Linear::Hrnax(h) => {
                h.check().map_err(|e| OpsError::Shape(e.to_string()))?;
                let hrnax = model
                    .cx
                    .hrnax()
                    .map_err(|e| OpsError::Shape(e.to_string()))?;
                let mut s_bytes = vec![0u8; h.s.bytes() as usize];
                b.read(&h.s.buf, h.s.offset, &mut s_bytes)?;
                let scales = host::decode_f32(Elem::F16, &s_bytes);
                let row_bytes = h.tier.row_bytes(d) as usize;
                let mut row_buf = vec![0u8; row_bytes];
                for &id in hot_ids {
                    let v = id as usize;
                    let s_row = scales[v];
                    b.read(
                        &h.w.buf,
                        h.w.offset + u64::from(id) * row_bytes as u64,
                        &mut row_buf,
                    )?;
                    match h.tier {
                        Tier::T8 => {
                            for (dst, &qb) in row_f32.iter_mut().zip(&row_buf) {
                                *dst = s_row * (f32::from(qb as i8) + 0.5);
                            }
                        }
                        Tier::T4 => {
                            for (j, &byte) in row_buf.iter().enumerate() {
                                let lo = ((byte & 0x0F) as i8) << 4 >> 4;
                                let hi = ((byte >> 4) as i8) << 4 >> 4;
                                row_f32[2 * j] = s_row * (f32::from(lo) + 0.5);
                                row_f32[2 * j + 1] = s_row * (f32::from(hi) + 0.5);
                            }
                        }
                    }
                    quantize_row_mid_riser_q4(&row_f32, &mut w_q4, &mut s_q4);
                }
                (Some(h.su.clone()), Some(Arc::clone(hrnax)))
            }
            Linear::Bf16(bf) => {
                let row_bytes = d_us * 2;
                let mut row_buf = vec![0u8; row_bytes];
                for &id in hot_ids {
                    b.read(
                        &bf.lin.w.buf,
                        bf.lin.w.offset + u64::from(id) * row_bytes as u64,
                        &mut row_buf,
                    )?;
                    let vals = host::decode_f32(Elem::BF16, &row_buf);
                    quantize_row_mid_riser_q4(&vals, &mut w_q4, &mut s_q4);
                }
                (None, None)
            }
            Linear::Zipf(z) => {
                z.check().map_err(|e| OpsError::Shape(e.to_string()))?;
                let hrnax = model
                    .cx
                    .hrnax()
                    .map_err(|e| OpsError::Shape(e.to_string()))?;
                let mut perm_bytes = vec![0u8; z.vocab_perm.bytes() as usize];
                b.read(&z.vocab_perm.buf, z.vocab_perm.offset, &mut perm_bytes)?;
                let vocab_perm = host::bytes_u32(&perm_bytes);
                let mut inv_perm = vec![u32::MAX; vocab_perm.len()];
                for (perm_idx, &tok_id) in vocab_perm.iter().enumerate() {
                    if (tok_id as usize) < inv_perm.len() {
                        inv_perm[tok_id as usize] = perm_idx as u32;
                    }
                }
                let mut s8_bytes = vec![0u8; z.s_t8.bytes() as usize];
                if !s8_bytes.is_empty() {
                    b.read(&z.s_t8.buf, z.s_t8.offset, &mut s8_bytes)?;
                }
                let scales_t8 = host::decode_f32(Elem::F16, &s8_bytes);
                let mut s4_bytes = vec![0u8; z.s_t4.bytes() as usize];
                if !s4_bytes.is_empty() {
                    b.read(&z.s_t4.buf, z.s_t4.offset, &mut s4_bytes)?;
                }
                let scales_t4 = host::decode_f32(Elem::F16, &s4_bytes);
                let rb8 = Tier::T8.row_bytes(d) as usize;
                let rb4 = Tier::T4.row_bytes(d) as usize;
                let mut row8 = vec![0u8; rb8];
                let mut row4 = vec![0u8; rb4];
                for &id in hot_ids {
                    let p = *inv_perm.get(id as usize).unwrap_or(&u32::MAX);
                    if p == u32::MAX {
                        return Err(OpsError::Shape(format!(
                            "HotDraftHead: token id {id} missing from Zipf vocab_perm"
                        )));
                    }
                    if p < z.t8_rows {
                        let s_row = scales_t8[p as usize];
                        b.read(
                            &z.w_t8.buf,
                            z.w_t8.offset + u64::from(p) * rb8 as u64,
                            &mut row8,
                        )?;
                        for (dst, &qb) in row_f32.iter_mut().zip(&row8) {
                            *dst = s_row * (f32::from(qb as i8) + 0.5);
                        }
                    } else {
                        let q = p - z.t8_rows;
                        let s_row = scales_t4[q as usize];
                        b.read(
                            &z.w_t4.buf,
                            z.w_t4.offset + u64::from(q) * rb4 as u64,
                            &mut row4,
                        )?;
                        for (j, &byte) in row4.iter().enumerate() {
                            let lo = ((byte & 0x0F) as i8) << 4 >> 4;
                            let hi = ((byte >> 4) as i8) << 4 >> 4;
                            row_f32[2 * j] = s_row * (f32::from(lo) + 0.5);
                            row_f32[2 * j + 1] = s_row * (f32::from(hi) + 0.5);
                        }
                    }
                    quantize_row_mid_riser_q4(&row_f32, &mut w_q4, &mut s_q4);
                }
                (Some(z.su.clone()), Some(Arc::clone(hrnax)))
            }
            Linear::Plain(p) => {
                let row_bytes = d_us * p.w.elem.size();
                let mut row_buf = vec![0u8; row_bytes];
                for &id in hot_ids {
                    b.read(
                        &p.w.buf,
                        p.w.offset + u64::from(id) * row_bytes as u64,
                        &mut row_buf,
                    )?;
                    let vals = host::decode_f32(p.w.elem, &row_buf);
                    quantize_row_mid_riser_q4(&vals, &mut w_q4, &mut s_q4);
                }
                (None, None)
            }
        };

        let w_buf = b.alloc((w_q4.len() as u64).max(4), BufKind::Weights)?;
        b.write(&w_buf, 0, &w_q4)?;
        let s_buf = b.alloc((s_q4.len() as u64).max(4), BufKind::Weights)?;
        b.write(&s_buf, 0, &s_q4)?;
        let id_bytes = host::u32_bytes(hot_ids);
        let ids_buf = b.alloc((id_bytes.len() as u64).max(4), BufKind::Weights)?;
        b.write(&ids_buf, 0, &id_bytes)?;

        Ok(Self {
            w: View::new(w_buf, Elem::U8, w_q4.len() as u64),
            s: View::new(s_buf, Elem::F16, hot_n as u64),
            ids: View::new(ids_buf, Elem::U32, hot_n as u64),
            su,
            hrnax,
            kit: dflash::Kit::new(Arc::clone(&model.cx.ops)),
            hot_n,
            in_features: d,
        })
    }

    /// Evaluate the hot-vocab quantized head over `rows` (`BF16 [n, in_features]`) into `logits`
    /// (`FP32 [n, hot_n]`).
    pub fn forward(
        &self,
        kit: &dflash::Kit<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> std::result::Result<(), OpsError> {
        exact(
            "hot_head.rows",
            rows,
            Elem::BF16,
            u64::from(n) * u64::from(self.in_features),
        )?;
        exact(
            "hot_head.logits",
            logits,
            Elem::F32,
            u64::from(n) * self.hot_n as u64,
        )?;
        if n == 0 {
            return Ok(());
        }
        if let (Some(hrnax), Some(su)) = (&self.hrnax, &self.su) {
            let x_rot = hrnax
                .scratch(batch, Elem::F16, u64::from(n) * u64::from(self.in_features))
                .map_err(|e| OpsError::Shape(e.to_string()))?;
            let c = hrnax
                .scratch(batch, Elem::F32, u64::from(n))
                .map_err(|e| OpsError::Shape(e.to_string()))?;
            hrnax
                .hfull_only(batch, rows, su, n, self.in_features, &x_rot, &c)
                .map_err(|e| OpsError::Shape(e.to_string()))?;
            dflash::kernels::head_q4_hot(
                kit,
                batch,
                &self.w,
                &self.s,
                self.hot_n as u32,
                self.in_features,
                &x_rot,
                n,
                logits,
            )
        } else {
            dflash::kernels::head_q4_hot(
                kit,
                batch,
                &self.w,
                &self.s,
                self.hot_n as u32,
                self.in_features,
                rows,
                n,
                logits,
            )
        }
    }
}

impl<B: Backend> HotHead<B> for HotDraftHead<B> {
    fn hot_vocab_len(&self) -> usize {
        self.hot_n
    }

    fn hot_vocab_ids(&self) -> &View<B> {
        &self.ids
    }

    fn head_hot_gpu(
        &self,
        kit: &dflash::Kit<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> std::result::Result<(), OpsError> {
        self.forward(kit, batch, rows, n, logits)
    }

    fn warm_pipelines(&self, kit: &dflash::Kit<B>) -> std::result::Result<(), OpsError> {
        let b = kit.backend();
        let x_elem = if self.su.is_some() {
            Elem::F16
        } else {
            Elem::BF16
        };
        let max_r = 8u64;
        let x_buf = b.alloc(
            (max_r * u64::from(self.in_features) * x_elem.size() as u64).max(4),
            BufKind::Scratch,
        )?;
        let y_buf = b.alloc((max_r * self.hot_n as u64 * 4).max(4), BufKind::Scratch)?;
        let x_view = View::new(x_buf, x_elem, max_r * u64::from(self.in_features));
        let y_view = View::new(y_buf, Elem::F32, max_r * self.hot_n as u64);
        let id_buf = b.alloc((max_r * 16 * 4).max(4), BufKind::Scratch)?;
        let out_id_buf = b.alloc((max_r * 16 * 4).max(4), BufKind::Scratch)?;
        let id_view = View::new(id_buf, Elem::U32, max_r * 16);
        let out_id_view = View::new(out_id_buf, Elem::U32, max_r * 16);
        for r in 1u32..=8 {
            let mut batch = b.begin();
            let xv = x_view.slice(0, u64::from(r) * u64::from(self.in_features));
            let yv = y_view.slice(0, u64::from(r) * self.hot_n as u64);
            dflash::kernels::head_q4_hot(
                kit,
                &mut batch,
                &self.w,
                &self.s,
                self.hot_n as u32,
                self.in_features,
                &xv,
                r,
                &yv,
            )?;
            let iv = id_view.slice(0, u64::from(r));
            let ov = out_id_view.slice(0, u64::from(r));
            dflash::kernels::remap_ids(kit, &mut batch, &iv, &self.ids, r, self.hot_n as u32, &ov)?;
            drop(batch);
        }
        Ok(())
    }
}

/// Adapts a loaded Inkling [`Model`] to [`dflash::DraftTargetGpu`] (normed input embedding, uncapped
/// head over `0..unpadded_vocab`, plus optional [`HotDraftHead`]).
pub struct InklingDraftTarget<'a, B: Backend> {
    model: &'a Model<B>,
    facts: TargetFacts,
    hot: Option<&'a HotDraftHead<B>>,
}

impl<'a, B: Backend> InklingDraftTarget<'a, B> {
    pub fn new(model: &'a Model<B>, tap_ids: Vec<u32>, mask_id: u32) -> Self {
        let facts = target_facts(&model.cfg, tap_ids, mask_id);
        Self {
            model,
            facts,
            hot: None,
        }
    }

    pub fn from_drafter_cfg(model: &'a Model<B>, cfg: &dflash::DrafterConfig) -> Self {
        Self::new(model, cfg.tap_ids.clone(), cfg.mask_id)
    }

    /// Attach an optional pre-built [`HotDraftHead`] so `DraftTargetGpu::head_hot_gpu` is used.
    pub fn with_hot_head(mut self, hot: &'a HotDraftHead<B>) -> Self {
        self.hot = Some(hot);
        self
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

    fn hot_vocab_len(&self) -> Option<usize> {
        self.hot.map(|h| h.hot_n)
    }

    fn hot_vocab_ids(&self) -> Option<&View<B>> {
        self.hot.map(|h| &h.ids)
    }

    fn head_hot_gpu(
        &self,
        _ops: &Ops<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> std::result::Result<(), OpsError> {
        let Some(hot) = self.hot else {
            return Err(OpsError::Shape("hot draft head not attached".into()));
        };
        hot.forward(&hot.kit, batch, rows, n, logits)
    }
}
