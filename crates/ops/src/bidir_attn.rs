//! Tiled bidirectional scaled dot-product attention (`softmax((Q K^T) * scale) V`) with no
//! causal mask, GQA, optional symmetric sliding window (`|i - j| <= r`), and per-batch padding
//! masks (`seq_lens`).
//!
//! Layout convention (matching `crates/ops` and projection outputs without transposes):
//! - `q`: `[B, T, H_q, D]`
//! - `k`: `[B, T, H_kv, D]`
//! - `v`: `[B, T, H_kv, D]`
//! - `seq_lens`: `[B]` (`Elem::U32`)
//! - `out`: `[B, T, H_q, D]`

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::cpu;
use crate::ctx::{Kdef, Ops, check, check_float, count, ty};
use crate::error::{OpsError, Result};

/// Maximum supported head dimension for [`Ops::bidir_attn`].
pub const BIDIR_ATTN_MAX_HEAD_DIM: u32 = 1024;

pub(crate) const BIDIR_ATTN: Kdef = Kdef {
    name: "ops_bidir_attn",
    header: "",
    body: include_str!("../msl/bidir_attn.metal"),
    inputs: &[
        "q",
        "k",
        "v",
        "seq_lens",
        "seq_len",
        "num_q_heads",
        "num_kv_heads",
        "scale",
        "window",
    ],
    outputs: &["out"],
};

fn int(v: u32) -> TemplateValue {
    TemplateValue::Int(v as i32)
}

/// Configuration for [`Ops::bidir_attn`] and [`bidir_attn_cpu`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BidirAttnParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Sequence length `T` (padded stride along the time dimension).
    pub seq_len: u32,
    /// Number of query heads `H_q`.
    pub num_q_heads: u32,
    /// Number of key/value heads `H_kv` (`num_q_heads % num_kv_heads == 0`).
    pub num_kv_heads: u32,
    /// Per-head dimension `D` (`1 <= D <= BIDIR_ATTN_MAX_HEAD_DIM`).
    pub head_dim: u32,
    /// Attention logit scale factor (typically `1.0 / (head_dim as f32).sqrt()`).
    pub scale: f32,
    /// Optional symmetric sliding window radius `r` where key `j` is visible to query `i` iff
    /// `|i - j| <= r`. `None` enables full bidirectional attention across `0..seq_lens[b]`.
    pub window: Option<u32>,
}

impl BidirAttnParams {
    /// Validates shape invariants.
    pub fn check(&self) -> Result<()> {
        if self.batch == 0
            || self.seq_len == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.head_dim > BIDIR_ATTN_MAX_HEAD_DIM
            || !self.num_q_heads.is_multiple_of(self.num_kv_heads)
        {
            return Err(OpsError::Shape(format!(
                "bidir_attn: B={}, T={}, H_q={}, H_kv={}, D={} (max D={BIDIR_ATTN_MAX_HEAD_DIM})",
                self.batch, self.seq_len, self.num_q_heads, self.num_kv_heads, self.head_dim
            )));
        }
        if !self.scale.is_finite() {
            return Err(OpsError::Shape(format!(
                "bidir_attn: non-finite scale {}",
                self.scale
            )));
        }
        Ok(())
    }
}

/// Chooses the K/V tile size `KT` so threadgroup staging stays within 16 KiB (`4096` floats).
fn choose_kt(head_dim: u32) -> u32 {
    let max_kt = (4096 / head_dim.max(1)).clamp(1, 32);
    if max_kt >= 32 {
        32
    } else if max_kt >= 16 {
        16
    } else if max_kt >= 8 {
        8
    } else if max_kt >= 4 {
        4
    } else {
        max_kt
    }
}

/// Chooses simdgroups per threadgroup (`NSG`) to keep register usage comfortable at large `D`.
fn choose_nsg(head_dim: u32) -> u32 {
    if head_dim <= 256 { 8 } else { 4 }
}

impl<B: Backend> Ops<B> {
    /// Bidirectional scaled dot-product attention in `[B, T, H, D]` layout.
    ///
    /// - `q`: `[B, T, H_q, D]` (`F16`, `BF16`, or `F32`)
    /// - `k`: `[B, T, H_kv, D]` (`F16`, `BF16`, or `F32`)
    /// - `v`: `[B, T, H_kv, D]` (`F16`, `BF16`, or `F32`)
    /// - `seq_lens`: `[B]` (`U32`) — per-batch valid sequence length; keys at `j >= seq_lens[b]` are
    ///   masked to `-inf`, and padded queries at `i >= seq_lens[b]` write `0.0`.
    /// - `out`: `[B, T, H_q, D]` (`F16`, `BF16`, or `F32`)
    #[allow(clippy::too_many_arguments)]
    pub fn bidir_attn(
        &self,
        batch: &mut B::Batch,
        q: &View<B>,
        k: &View<B>,
        v: &View<B>,
        seq_lens: &View<B>,
        params: &BidirAttnParams,
        out: &View<B>,
    ) -> Result<()> {
        params.check()?;
        let bt = u64::from(params.batch) * u64::from(params.seq_len);
        let q_len = bt * u64::from(params.num_q_heads) * u64::from(params.head_dim);
        let kv_len = bt * u64::from(params.num_kv_heads) * u64::from(params.head_dim);
        let qe = check_float("q", q, q_len)?;
        let ke = check_float("k", k, kv_len)?;
        let ve = check_float("v", v, kv_len)?;
        check("seq_lens", seq_lens, Elem::U32, u64::from(params.batch))?;
        let oe = check_float("out", out, q_len)?;

        let kt = choose_kt(params.head_dim);
        let nsg = choose_nsg(params.head_dim);
        let tg_threads = nsg * 32;
        let q_tiles = params.seq_len.div_ceil(nsg);
        let gx = count(
            "bidir_attn query threads",
            u64::from(q_tiles) * u64::from(tg_threads),
        )?;

        let p = self.pipe(
            &BIDIR_ATTN,
            &[
                ("OutT", ty(oe)),
                ("HD", int(params.head_dim)),
                ("KT", int(kt)),
                ("NSG", int(nsg)),
                ("HAS_WINDOW", TemplateValue::Bool(params.window.is_some())),
            ],
            &[
                (qe, false),
                (ke, false),
                (ve, false),
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::U32, true),
            ],
            &[oe],
        )?;
        self.launch(
            batch,
            &BIDIR_ATTN,
            &p,
            &[
                Arg::Buf(q),
                Arg::Buf(k),
                Arg::Buf(v),
                Arg::Buf(seq_lens),
                Arg::scalar_u32(params.seq_len),
                Arg::scalar_u32(params.num_q_heads),
                Arg::scalar_u32(params.num_kv_heads),
                Arg::scalar_f32(params.scale),
                Arg::scalar_u32(params.window.unwrap_or(0)),
            ],
            &[out],
            [gx, params.num_q_heads, params.batch],
            [tg_threads, 1, 1],
        )
    }
}

/// Exact FP32 CPU twin for [`Ops::bidir_attn`] in `[B, T, H, D]` layout.
pub fn bidir_attn_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_lens: &[u32],
    params: &BidirAttnParams,
    out_elem: Elem,
) -> Vec<f32> {
    params.check().expect("bidir_attn_cpu: invalid params");
    let b_sz = params.batch as usize;
    let t_sz = params.seq_len as usize;
    let hq = params.num_q_heads as usize;
    let hkv = params.num_kv_heads as usize;
    let hd = params.head_dim as usize;
    let gqa = hq / hkv;
    assert_eq!(q.len(), b_sz * t_sz * hq * hd);
    assert_eq!(k.len(), b_sz * t_sz * hkv * hd);
    assert_eq!(v.len(), b_sz * t_sz * hkv * hd);
    assert_eq!(seq_lens.len(), b_sz);

    let mut out = vec![0.0f32; b_sz * t_sz * hq * hd];
    let mut scores = Vec::with_capacity(t_sz);

    for (b, &raw_len) in seq_lens.iter().enumerate() {
        let valid_len = (raw_len as usize).min(t_sz);
        for qi in 0..valid_len {
            let (j_start, j_end) = match params.window {
                Some(r) => {
                    let r = (r as usize).min(t_sz);
                    (qi.saturating_sub(r), (qi + r + 1).min(valid_len))
                }
                None => (0, valid_len),
            };
            if j_start >= j_end {
                continue;
            }
            for qh in 0..hq {
                let kvh = qh / gqa;
                let q_off = ((b * t_sz + qi) * hq + qh) * hd;
                let q_row = &q[q_off..q_off + hd];

                scores.clear();
                let mut m = f32::NEG_INFINITY;
                for j in j_start..j_end {
                    let k_off = ((b * t_sz + j) * hkv + kvh) * hd;
                    let k_row = &k[k_off..k_off + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_row[d] * k_row[d];
                    }
                    let s = dot * params.scale;
                    m = m.max(s);
                    scores.push(s);
                }

                let mut l = 0.0f32;
                for s in &mut scores {
                    let p = (*s - m).exp();
                    *s = p;
                    l += p;
                }

                let o_off = ((b * t_sz + qi) * hq + qh) * hd;
                if l > 0.0 {
                    let inv_l = 1.0f32 / l;
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for (idx, &p) in scores.iter().enumerate() {
                            let j = j_start + idx;
                            let v_off = ((b * t_sz + j) * hkv + kvh) * hd;
                            acc += p * v[v_off + d];
                        }
                        out[o_off + d] = cpu::round(out_elem, acc * inv_l);
                    }
                }
            }
        }
    }
    out
}
