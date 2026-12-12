//! DFlash2 tap capture (`Qwen4TapMode`, `Qwen4TapBufs`) and [`dflash::DraftTarget`] /
//! [`dflash::DraftTargetGpu`] implementation (`Qwen4DraftTarget`) for Qwen4 (`Qwen4-35B-A3B`,
//! targeting `RadixArk/Qwen4-35B-A3B-Dflash2`).
//!
//! Taps are captured read-only directly into row-major BF16 `[rows, num_taps * hidden]` so any
//! accepted prefix `0..keep` slices zero-copy into [`dflash::GpuDrafter::append`]. Capturing taps
//! mutates no byte of the target hidden state or logits.

use std::sync::Arc;

use dflash::{DraftTarget, DraftTargetGpu, Embedding, HotHead, TargetFacts};
use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, BufKind, Elem, View};
use hrnax_format::Tier;
use hrnax_kernels::HrnaxKernels;
use ops::{Ops, OpsError};
use safetensors_mmap::Dtype as StDtype;

use crate::config::Qwen4Config;
use crate::error::{Qwen4Error, Result};
use crate::gpu::{K, Kit, flag};
use crate::gpu_weights::{GpuEmbed, GpuLinear};
use crate::model::Qwen4Model;
use crate::weights::dequant_mlx_affine_bytes;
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

/// Quantize one row of FP32 weights to per-row mid-riser Q4 matching
/// `crates/dflash/msl/head_q4_hot_nax.metal` (`w_q = s * (float(nibble) - 7.5)`).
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

fn elem_to_st_dtype(elem: Elem) -> std::result::Result<StDtype, OpsError> {
    match elem {
        Elem::BF16 => Ok(StDtype::BF16),
        Elem::F16 => Ok(StDtype::F16),
        Elem::F32 => Ok(StDtype::F32),
        other => Err(OpsError::BadType {
            what: "mlx_affine scale/bias",
            elem: other,
        }),
    }
}

/// Per-row mid-riser Q4 hot-vocab draft head (`PL-1c`) built on load from `Qwen4Model::lm_head`
/// for an admitted `hot_vocab.json` shortlist. Supports every Qwen4 `GpuLinear` variant (`Bf16`,
/// `Hrnax` `T8`/`T4`, `HrnaxT6`, `HrnaxZipfHead`, `MlxAffine`, and `Exl3`), sharing `hrq_su` on
/// HR-NAX packs with zero extra rotation table duplication.
pub struct Qwen4HotDraftHead<B: Backend> {
    pub w: View<B>,
    pub s: View<B>,
    pub ids: View<B>,
    pub su: Option<View<B>>,
    hrnax: Option<Arc<HrnaxKernels<B>>>,
    kit: dflash::Kit<B>,
    pub hot_n: usize,
    pub in_features: u32,
}

impl<B: Backend> Qwen4HotDraftHead<B> {
    /// Exact device bytes allocated for a `hot_n`-row mid-riser Q4 hot draft head (`w + s + ids`).
    pub const fn device_bytes(hot_n: usize, hidden: u32) -> u64 {
        (hot_n as u64) * ((hidden as u64) / 2 + 6)
    }

    /// Build a quantized mid-riser `Q4` hot-vocab draft head from `model.lm_head()` for `hot_ids`.
    pub fn build(model: &Qwen4Model<B>, hot_ids: &[u32]) -> std::result::Result<Self, OpsError> {
        let hot_n = hot_ids.len();
        let valid = model.config().text_config.vocab_size as usize;
        if hot_n == 0 || hot_n > valid {
            return Err(OpsError::Shape(format!(
                "Qwen4HotDraftHead: invalid hot_n={hot_n} (vocab_size={valid})"
            )));
        }
        let d = model.lm_head().in_features();
        if d == 0 || !d.is_multiple_of(2) {
            return Err(OpsError::Shape(format!(
                "Qwen4HotDraftHead: hidden {d} must be a positive multiple of 2"
            )));
        }
        for &id in hot_ids {
            if id as usize >= valid {
                return Err(OpsError::Shape(format!(
                    "Qwen4HotDraftHead: token id {id} >= vocab_size {valid}"
                )));
            }
        }

        let b = model.backend();
        let d_us = d as usize;
        let mut w_q4 = Vec::with_capacity(hot_n * (d_us / 2));
        let mut s_q4 = Vec::with_capacity(hot_n * 2);
        let mut row_f32 = vec![0.0f32; d_us];

        let (su, hrnax) = match model.lm_head() {
            GpuLinear::Bf16(p) => {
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
            GpuLinear::Hrnax { lin, .. } => {
                lin.check().map_err(|e| OpsError::Shape(e.to_string()))?;
                let mut s_bytes = vec![0u8; lin.s.bytes() as usize];
                b.read(&lin.s.buf, lin.s.offset, &mut s_bytes)?;
                let scales = host::decode_f32(Elem::F16, &s_bytes);
                let row_bytes = lin.tier.row_bytes(d) as usize;
                let mut row_buf = vec![0u8; row_bytes];
                for &id in hot_ids {
                    let s_row = scales[id as usize];
                    b.read(
                        &lin.w.buf,
                        lin.w.offset + u64::from(id) * row_bytes as u64,
                        &mut row_buf,
                    )?;
                    match lin.tier {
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
                (Some(lin.su.clone()), Some(Arc::clone(&model.kit().hrnax)))
            }
            GpuLinear::HrnaxT6 { lin, .. } => {
                lin.check().map_err(|e| OpsError::Shape(e.to_string()))?;
                let mut s_bytes = vec![0u8; lin.s.bytes() as usize];
                b.read(&lin.s.buf, lin.s.offset, &mut s_bytes)?;
                let scales = host::decode_f32(Elem::F16, &s_bytes);
                let hi_bytes = d_us / 2;
                let lo_bytes = d_us / 4;
                let mut row_hi = vec![0u8; hi_bytes];
                let mut row_lo = vec![0u8; lo_bytes];
                for &id in hot_ids {
                    let s_row = scales[id as usize];
                    b.read(
                        &lin.w_hi.buf,
                        lin.w_hi.offset + u64::from(id) * hi_bytes as u64,
                        &mut row_hi,
                    )?;
                    b.read(
                        &lin.w_lo.buf,
                        lin.w_lo.offset + u64::from(id) * lo_bytes as u64,
                        &mut row_lo,
                    )?;
                    let q6 = hrnax_ref::unpack_t6_le(&row_hi, &row_lo);
                    for (dst, &q) in row_f32.iter_mut().zip(&q6) {
                        *dst = s_row * (f32::from(q) + 0.5);
                    }
                    quantize_row_mid_riser_q4(&row_f32, &mut w_q4, &mut s_q4);
                }
                (Some(lin.su.clone()), Some(Arc::clone(&model.kit().hrnax)))
            }
            GpuLinear::HrnaxZipfHead(z) => {
                z.check().map_err(|e| OpsError::Shape(e.to_string()))?;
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
                let rb_tail = if z.tail_codec.is_dl1() {
                    z.tail_codec.row_bytes(u64::from(d)) as usize
                } else {
                    Tier::T4.row_bytes(d) as usize
                };
                let mut row8 = vec![0u8; rb8];
                let mut row_tail = vec![0u8; rb_tail];
                for &id in hot_ids {
                    let p = *inv_perm.get(id as usize).unwrap_or(&u32::MAX);
                    if p == u32::MAX {
                        return Err(OpsError::Shape(format!(
                            "Qwen4HotDraftHead: token id {id} missing from Zipf vocab_perm"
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
                            z.w_t4.offset + u64::from(q) * rb_tail as u64,
                            &mut row_tail,
                        )?;
                        if z.tail_codec.is_dl1() {
                            let dec = hrnax_ref::dequant_dl1_rows_f64(
                                z.tail_codec,
                                &row_tail,
                                &[f64::from(s_row)],
                                1,
                                d_us,
                            );
                            for (dst, &v) in row_f32.iter_mut().zip(&dec) {
                                *dst = v as f32;
                            }
                        } else {
                            for (j, &byte) in row_tail.iter().enumerate() {
                                let lo = ((byte & 0x0F) as i8) << 4 >> 4;
                                let hi = ((byte >> 4) as i8) << 4 >> 4;
                                row_f32[2 * j] = s_row * (f32::from(lo) + 0.5);
                                row_f32[2 * j + 1] = s_row * (f32::from(hi) + 0.5);
                            }
                        }
                    }
                    quantize_row_mid_riser_q4(&row_f32, &mut w_q4, &mut s_q4);
                }
                (Some(z.su.clone()), Some(Arc::clone(&model.kit().hrnax)))
            }
            GpuLinear::MlxAffine(qw) => {
                let bits = qw.bits as u32;
                let gs = qw.group_size.group_size();
                let s_dtype = elem_to_st_dtype(qw.scales.elem)?;
                let b_dtype = elem_to_st_dtype(qw.biases.elem)?;
                let w_row_bytes = ((d_us * bits as usize) / 32) * 4;
                let g_per_row = d_us / gs as usize;
                let s_row_bytes = g_per_row * qw.scales.elem.size();
                let b_row_bytes = g_per_row * qw.biases.elem.size();
                let mut w_row = vec![0u8; w_row_bytes];
                let mut s_row = vec![0u8; s_row_bytes];
                let mut b_row = vec![0u8; b_row_bytes];
                for &id in hot_ids {
                    b.read(
                        &qw.weight.buf,
                        qw.weight.offset + u64::from(id) * w_row_bytes as u64,
                        &mut w_row,
                    )?;
                    b.read(
                        &qw.scales.buf,
                        qw.scales.offset + u64::from(id) * s_row_bytes as u64,
                        &mut s_row,
                    )?;
                    b.read(
                        &qw.biases.buf,
                        qw.biases.offset + u64::from(id) * b_row_bytes as u64,
                        &mut b_row,
                    )?;
                    let vals = dequant_mlx_affine_bytes(
                        &w_row, &s_row, s_dtype, &b_row, b_dtype, 1, d_us, bits, gs,
                    )
                    .map_err(|e| OpsError::Shape(e.to_string()))?;
                    quantize_row_mid_riser_q4(&vals, &mut w_q4, &mut s_q4);
                }
                (None, None)
            }
            GpuLinear::Exl3(lin) => {
                let bf16 = model
                    .kit()
                    .exl3
                    .unpack_public_bf16(
                        &lin.trellis,
                        &lin.suh,
                        &lin.svh,
                        lin.in_features,
                        lin.out_features,
                        lin.k_bpw,
                        lin.codebook,
                    )
                    .map_err(|e| OpsError::Shape(format!("Qwen4HotDraftHead exl3 unpack: {e}")))?;
                let row_bytes = d_us * 2;
                let mut row_buf = vec![0u8; row_bytes];
                for &id in hot_ids {
                    b.read(
                        &bf16.buf,
                        bf16.offset + u64::from(id) * row_bytes as u64,
                        &mut row_buf,
                    )?;
                    let vals = host::decode_f32(Elem::BF16, &row_buf);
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
            kit: dflash::Kit::new(Arc::clone(model.ops())),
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
        let want_in = u64::from(n) * u64::from(self.in_features);
        if rows.elem != Elem::BF16 || rows.len != want_in {
            return Err(OpsError::ViewMismatch {
                what: "qwen4 hot_head rows",
                detail: format!("{:?} × {}, want BF16 × {want_in}", rows.elem, rows.len),
            });
        }
        let want_out = u64::from(n) * self.hot_n as u64;
        if logits.elem != Elem::F32 || logits.len != want_out {
            return Err(OpsError::ViewMismatch {
                what: "qwen4 hot_head logits",
                detail: format!("{:?} × {}, want F32 × {want_out}", logits.elem, logits.len),
            });
        }
        if n == 0 {
            return Ok(());
        }
        if let (Some(hrnax), Some(su)) = (&self.hrnax, &self.su) {
            let x_rot = hrnax
                .scratch(batch, Elem::F16, want_in)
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

impl<B: Backend> HotHead<B> for Qwen4HotDraftHead<B> {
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
        let max_r = 16u64;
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
        let bf_view = if self.su.is_some() {
            let bf_buf = b.alloc(
                (max_r * u64::from(self.in_features) * 2).max(4),
                BufKind::Scratch,
            )?;
            Some(View::new(
                bf_buf,
                Elem::BF16,
                max_r * u64::from(self.in_features),
            ))
        } else {
            None
        };
        let c_view = if self.su.is_some() {
            let c_buf = b.alloc((max_r * 4).max(4), BufKind::Scratch)?;
            Some(View::new(c_buf, Elem::F32, max_r))
        } else {
            None
        };
        for r in [1u32, 2, 3, 4, 5, 6, 7, 8, 16] {
            let mut batch = b.begin();
            let xv = x_view.slice(0, u64::from(r) * u64::from(self.in_features));
            let yv = y_view.slice(0, u64::from(r) * self.hot_n as u64);
            if let (Some(hrnax), Some(su), Some(bfv), Some(cv)) =
                (&self.hrnax, &self.su, &bf_view, &c_view)
            {
                let b_slice = bfv.slice(0, u64::from(r) * u64::from(self.in_features));
                let c_slice = cv.slice(0, u64::from(r));
                hrnax
                    .hfull_only(&mut batch, &b_slice, su, r, self.in_features, &xv, &c_slice)
                    .map_err(|e| OpsError::Shape(e.to_string()))?;
            }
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

/// Adapts a loaded [`Qwen4Model`] to [`dflash::DraftTarget`] and [`dflash::DraftTargetGpu`]
/// (`Embedding::Raw` via `embed_tokens`, uncapped `lm_head` with `softcap: None`, plus optional
/// [`Qwen4HotDraftHead`]).
pub struct Qwen4DraftTarget<'a, B: Backend> {
    model: &'a Qwen4Model<B>,
    facts: TargetFacts,
    hot: Option<&'a Qwen4HotDraftHead<B>>,
}

impl<'a, B: Backend> Qwen4DraftTarget<'a, B> {
    /// Creates a [`Qwen4DraftTarget`] using explicit `tap_ids` and `mask_id`.
    pub fn new(model: &'a Qwen4Model<B>, tap_ids: Vec<u32>, mask_id: u32) -> Self {
        let facts = model.config().dflash_target_facts_with(tap_ids, mask_id);
        Self {
            model,
            facts,
            hot: None,
        }
    }

    /// Creates a [`Qwen4DraftTarget`] matching an admitted [`dflash::DrafterConfig`].
    pub fn from_drafter_cfg(model: &'a Qwen4Model<B>, cfg: &dflash::DrafterConfig) -> Self {
        Self::new(model, cfg.tap_ids.clone(), cfg.mask_id)
    }

    /// Attach an optional pre-built [`Qwen4HotDraftHead`] so `DraftTargetGpu::head_hot_gpu` is used.
    pub fn with_hot_head(mut self, hot: &'a Qwen4HotDraftHead<B>) -> Self {
        self.hot = Some(hot);
        self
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
            return Err(OpsError::Shape("hot draft head not configured".into()));
        };
        hot.forward(&hot.kit, batch, rows, n, logits)
    }
}
