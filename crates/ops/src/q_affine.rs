//! MLX-compatible unsigned affine quantized operations (`bits ∈ {3, 4, 6, 8}`,
//! `group_size ∈ {32, 64, 128}`) for dense linear, embedding lookup, and batched routed MoE
//! (`switch_mlp`).
//!
//! Bit packing (little-endian `u32` words; `in_features` is always a nonzero multiple of
//! `group_size`, hence always divisible by 32):
//! - `B3`: 32 unsigned 3-bit values tightly packed into 3 `u32` words (96-bit little-endian
//!   stream: 8 values per 24 bits), `packed_k = (K / 32) * 3`.
//! - `B4`: 8 unsigned 4-bit values per `u32` (`(word >> (4 * i)) & 0xF`), `packed_k = K / 8`.
//! - `B6`: 32 unsigned 6-bit values tightly packed into 6 `u32` words (192-bit little-endian
//!   stream: element `j ∈ 0..32` starts at bit `b = 6 * j`, `word_idx = b / 32`,
//!   `shift = b % 32`, spanning `w[word_idx]` and `w[word_idx + 1]` when `shift > 26`),
//!   `packed_k = (K / 32) * 6`.
//! - `B8`: 4 unsigned 8-bit values per `u32` (`(word >> (8 * i)) & 0xFF`), `packed_k = K / 4`.
//!
//! Scales and biases share dtype (`Elem::BF16` or `Elem::F32`) with shape
//! `[..., out_features, in_features / group_size]`. Dequantized weights are computed in FP32 as
//! `w = float(q) * float(scale) + float(bias)`.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::cpu;
use crate::ctx::{Kdef, Ops, check, check_float, count, flag, int, only, ty};
use crate::error::{OpsError, Result};

/// Supported unsigned affine bit widths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QAffineBits {
    B3 = 3,
    B4 = 4,
    B6 = 6,
    B8 = 8,
}

impl QAffineBits {
    /// All supported bit widths in ascending order.
    pub const ALL: [QAffineBits; 4] = [
        QAffineBits::B3,
        QAffineBits::B4,
        QAffineBits::B6,
        QAffineBits::B8,
    ];

    /// Bit width as `u32` (`3`, `4`, `6`, or `8`).
    pub const fn bits(self) -> u32 {
        self as u32
    }

    /// Converts a numeric bit width (`3`, `4`, `6`, or `8`) into [`QAffineBits`].
    pub const fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            3 => Some(QAffineBits::B3),
            4 => Some(QAffineBits::B4),
            6 => Some(QAffineBits::B6),
            8 => Some(QAffineBits::B8),
            _ => None,
        }
    }

    /// Maximum unsigned quantized integer (`7`, `15`, `63`, or `255`).
    pub const fn max_q(self) -> u32 {
        (1u32 << self.bits()) - 1
    }

    /// Number of packed `u32` words per row for `in_features` (must be divisible by 32).
    pub const fn packed_words(self, in_features: u32) -> u32 {
        match self {
            QAffineBits::B3 => (in_features / 32) * 3,
            QAffineBits::B4 => in_features / 8,
            QAffineBits::B6 => (in_features / 32) * 6,
            QAffineBits::B8 => in_features / 4,
        }
    }
}

/// Supported affine quantization group sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QAffineGroup {
    G32 = 32,
    G64 = 64,
    G128 = 128,
}

impl QAffineGroup {
    /// All supported group sizes in ascending order.
    pub const ALL: [QAffineGroup; 3] = [QAffineGroup::G32, QAffineGroup::G64, QAffineGroup::G128];

    /// Group size as `u32` (`32`, `64`, or `128`).
    pub const fn group_size(self) -> u32 {
        self as u32
    }

    /// Converts a numeric group size (`32`, `64`, or `128`) into [`QAffineGroup`].
    pub const fn from_group_size(group_size: u32) -> Option<Self> {
        match group_size {
            32 => Some(QAffineGroup::G32),
            64 => Some(QAffineGroup::G64),
            128 => Some(QAffineGroup::G128),
            _ => None,
        }
    }

    /// `log2(group_size)` (`5`, `6`, or `7`).
    pub const fn group_shift(self) -> u32 {
        match self {
            QAffineGroup::G32 => 5,
            QAffineGroup::G64 => 6,
            QAffineGroup::G128 => 7,
        }
    }
}

pub(crate) const LINEAR_Q_AFFINE: Kdef = Kdef {
    name: "ops_linear_q_affine",
    header: "",
    body: include_str!("../msl/q_affine.metal"),
    inputs: &[
        "weight",
        "scales",
        "biases",
        "x",
        "rows",
        "out_features",
        "in_features",
    ],
    outputs: &["y"],
};

pub(crate) const EMBED_Q_AFFINE: Kdef = Kdef {
    name: "ops_embed_q_affine",
    header: "#define Q_AFFINE_EMBED 1\n",
    body: include_str!("../msl/q_affine.metal"),
    inputs: &["weight", "scales", "biases", "ids", "vocab", "dim", "rows"],
    outputs: &["out"],
};

pub(crate) const MOE_LINEAR_Q_AFFINE: Kdef = Kdef {
    name: "ops_moe_linear_q_affine",
    header: "#define Q_AFFINE_MOE 1\n",
    body: include_str!("../msl/q_affine.metal"),
    inputs: &[
        "weight",
        "scales",
        "biases",
        "x",
        "expert_ids",
        "num_experts",
        "rows",
        "top_k",
        "out_features",
        "in_features",
    ],
    outputs: &["y"],
};

/// An MLX-compatible affine quantized weight matrix on the device: `[out_features, in_features]`.
pub struct QAffineWeight<B: Backend> {
    /// Packed little-endian `u32` words: `U32 [out_features, bits.packed_words(in_features)]`.
    pub weight: View<B>,
    /// Per-group affine scales: `BF16` or `F32 [out_features, in_features / group_size]`.
    pub scales: View<B>,
    /// Per-group affine biases: same dtype as `scales`, `[out_features, in_features / group_size]`.
    pub biases: View<B>,
    pub out_features: u32,
    pub in_features: u32,
    pub bits: QAffineBits,
    pub group_size: QAffineGroup,
}

impl<B: Backend> Clone for QAffineWeight<B> {
    fn clone(&self) -> Self {
        QAffineWeight {
            weight: self.weight.clone(),
            scales: self.scales.clone(),
            biases: self.biases.clone(),
            out_features: self.out_features,
            in_features: self.in_features,
            bits: self.bits,
            group_size: self.group_size,
        }
    }
}

impl<B: Backend> QAffineWeight<B> {
    /// Validates shapes and element types of `weight`, `scales`, and `biases`.
    pub fn check(&self) -> Result<()> {
        let g = self.group_size.group_size();
        if self.out_features == 0 || self.in_features == 0 || !self.in_features.is_multiple_of(g) {
            return Err(OpsError::Shape(format!(
                "q_affine weight {}x{} (bits={}, group_size={g}: in_features must be a nonzero multiple of {g})",
                self.out_features,
                self.in_features,
                self.bits.bits()
            )));
        }
        let n = u64::from(self.out_features);
        let words = u64::from(self.bits.packed_words(self.in_features));
        let groups = u64::from(self.in_features / g);
        check("weight", &self.weight, Elem::U32, n * words)?;
        let se = check_float("scales", &self.scales, n * groups)?;
        only("scales", se, &[Elem::BF16, Elem::F32])?;
        let be = check_float("biases", &self.biases, n * groups)?;
        only("biases", be, &[Elem::BF16, Elem::F32])?;
        if se != be {
            return Err(OpsError::BadType {
                what: "biases",
                elem: be,
            });
        }
        Ok(())
    }
}

/// An MLX-compatible affine quantized routed MoE expert bank on the device:
/// `[num_experts, out_features, in_features]`.
pub struct QAffineMoeWeight<B: Backend> {
    /// Packed `U32 [num_experts, out_features, bits.packed_words(in_features)]`.
    pub weight: View<B>,
    /// Per-group affine scales: `BF16` or `F32 [num_experts, out_features, in_features / group_size]`.
    pub scales: View<B>,
    /// Per-group affine biases: same dtype as `scales`, `[num_experts, out_features, in_features / group_size]`.
    pub biases: View<B>,
    pub num_experts: u32,
    pub out_features: u32,
    pub in_features: u32,
    pub bits: QAffineBits,
    pub group_size: QAffineGroup,
}

impl<B: Backend> Clone for QAffineMoeWeight<B> {
    fn clone(&self) -> Self {
        QAffineMoeWeight {
            weight: self.weight.clone(),
            scales: self.scales.clone(),
            biases: self.biases.clone(),
            num_experts: self.num_experts,
            out_features: self.out_features,
            in_features: self.in_features,
            bits: self.bits,
            group_size: self.group_size,
        }
    }
}

impl<B: Backend> QAffineMoeWeight<B> {
    /// Validates shapes and element types of `weight`, `scales`, and `biases`.
    pub fn check(&self) -> Result<()> {
        let g = self.group_size.group_size();
        if self.num_experts == 0
            || self.out_features == 0
            || self.in_features == 0
            || !self.in_features.is_multiple_of(g)
        {
            return Err(OpsError::Shape(format!(
                "q_affine moe weight {}x{}x{} (bits={}, group_size={g}: dimensions must be nonzero and in_features a multiple of {g})",
                self.num_experts,
                self.out_features,
                self.in_features,
                self.bits.bits()
            )));
        }
        let en = u64::from(self.num_experts) * u64::from(self.out_features);
        let words = u64::from(self.bits.packed_words(self.in_features));
        let groups = u64::from(self.in_features / g);
        check("weight", &self.weight, Elem::U32, en * words)?;
        let se = check_float("scales", &self.scales, en * groups)?;
        only("scales", se, &[Elem::BF16, Elem::F32])?;
        let be = check_float("biases", &self.biases, en * groups)?;
        only("biases", be, &[Elem::BF16, Elem::F32])?;
        if se != be {
            return Err(OpsError::BadType {
                what: "biases",
                elem: be,
            });
        }
        Ok(())
    }
}

/// Input layout for [`Ops::moe_linear_q_affine`].
pub enum QAffineMoeInput<'a, B: Backend> {
    /// Shared input per token `[rows, in_features]`, broadcast across all `top_k` slots
    /// (e.g. `gate_proj` / `up_proj`).
    Shared(&'a View<B>),
    /// Per-slot input `[rows, top_k, in_features]` (e.g. `down_proj`).
    Slotted(&'a View<B>),
}

impl<'a, B: Backend> Clone for QAffineMoeInput<'a, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, B: Backend> Copy for QAffineMoeInput<'a, B> {}

/// The `(rows, outputs)` tile one simdgroup owns in `linear_q_affine`, chosen by row count.
pub fn q_affine_tile(rows: u32) -> (u32, u32) {
    match rows {
        1 => (1, 4),
        2 => (2, 4),
        3 | 4 => (4, 4),
        _ => (8, 4),
    }
}

impl<B: Backend> Ops<B> {
    /// Quantized affine linear layer: `y[m, n] = OutT(sum_k x[m, k] * w[n, k])` in FP32.
    ///
    /// - `w`: affine quantized weight `[out_features, in_features]` (`bits ∈ {4, 6, 8}`,
    ///   `group_size ∈ {32, 64, 128}`, `scales`/`biases` in `BF16` or `F32`)
    /// - `x`: `[rows, in_features]` (`BF16` or `F32`)
    /// - `y`: `[rows, out_features]` (`BF16` or `F32`)
    ///
    /// Guarantees 0-ULP row invariance across `rows`.
    pub fn linear_q_affine(
        &self,
        batch: &mut B::Batch,
        w: &QAffineWeight<B>,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<()> {
        w.check()?;
        if rows == 0 {
            return Err(OpsError::Shape("linear_q_affine of zero rows".into()));
        }
        let xe = check_float("x", x, u64::from(rows) * u64::from(w.in_features))?;
        only("x", xe, &[Elem::BF16, Elem::F32])?;
        let ye = check_float("y", y, u64::from(rows) * u64::from(w.out_features))?;
        only("y", ye, &[Elem::BF16, Elem::F32])?;
        let (tr, to) = q_affine_tile(rows);
        let gx = count(
            "linear_q_affine outputs",
            u64::from(w.out_features.div_ceil(to)) * 32,
        )?;
        let p = self.pipe(
            &LINEAR_Q_AFFINE,
            &[
                ("OutT", ty(ye)),
                ("BITS", int(w.bits.bits())),
                ("GROUP_SHIFT", int(w.group_size.group_shift())),
                ("TR", int(tr)),
                ("TO", int(to)),
            ],
            &[
                (Elem::U32, false),
                (w.scales.elem, false),
                (w.biases.elem, false),
                (xe, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[ye],
        )?;
        self.launch(
            batch,
            &LINEAR_Q_AFFINE,
            &p,
            &[
                Arg::Buf(&w.weight),
                Arg::Buf(&w.scales),
                Arg::Buf(&w.biases),
                Arg::Buf(x),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(w.out_features),
                Arg::scalar_u32(w.in_features),
            ],
            &[y],
            [gx, rows.div_ceil(tr), 1],
            [256, 1, 1],
        )
    }

    /// Quantized embedding lookup: `out[m, d] = OutT(w[ids[m], d])`.
    ///
    /// - `table`: affine quantized weight with `out_features = vocab_size`, `in_features = dim`
    /// - `ids`: `U32 [rows]` (ids `>= vocab_size` write a zero row)
    /// - `out`: `[rows, dim]` (`BF16` or `F32`)
    pub fn embed_q_affine(
        &self,
        batch: &mut B::Batch,
        table: &QAffineWeight<B>,
        ids: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        table.check()?;
        let rows = count("embed_q_affine rows", ids.len)?;
        check("ids", ids, Elem::U32, ids.len)?;
        let oe = check_float("out", out, u64::from(rows) * u64::from(table.in_features))?;
        only("out", oe, &[Elem::BF16, Elem::F32])?;
        let chunks = match table.bits {
            QAffineBits::B3 | QAffineBits::B4 => table.in_features / 8,
            QAffineBits::B6 | QAffineBits::B8 => table.in_features / 4,
        };
        let p = self.pipe(
            &EMBED_Q_AFFINE,
            &[
                ("OutT", ty(oe)),
                ("BITS", int(table.bits.bits())),
                ("GROUP_SHIFT", int(table.group_size.group_shift())),
            ],
            &[
                (Elem::U32, false),
                (table.scales.elem, false),
                (table.biases.elem, false),
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[oe],
        )?;
        self.launch(
            batch,
            &EMBED_Q_AFFINE,
            &p,
            &[
                Arg::Buf(&table.weight),
                Arg::Buf(&table.scales),
                Arg::Buf(&table.biases),
                Arg::Buf(ids),
                Arg::scalar_u32(table.out_features),
                Arg::scalar_u32(table.in_features),
                Arg::scalar_u32(rows),
            ],
            &[out],
            [chunks, rows, 1],
            [256, 1, 1],
        )
    }

    /// Batched routed MoE quantized linear (`switch_mlp` gather-GEMV/GEMM):
    /// `y[m, slot, n] = OutT(sum_k x_in * w[expert_ids[m, slot], n, k])` in FP32.
    ///
    /// - `w`: expert bank `[num_experts, out_features, in_features]`
    /// - `input`: [`QAffineMoeInput::Shared`] (`[rows, in_features]`) or
    ///   [`QAffineMoeInput::Slotted`] (`[rows, top_k, in_features]`), `BF16` or `F32`
    /// - `expert_ids`: `U32 [rows, top_k]` (ids `>= num_experts` write zeros)
    /// - `y`: `[rows, top_k, out_features]` (`BF16` or `F32`)
    ///
    /// Guarantees 0-ULP row invariance across `rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_linear_q_affine(
        &self,
        batch: &mut B::Batch,
        w: &QAffineMoeWeight<B>,
        input: QAffineMoeInput<'_, B>,
        expert_ids: &View<B>,
        rows: u32,
        top_k: u32,
        y: &View<B>,
    ) -> Result<()> {
        w.check()?;
        if rows == 0 || top_k == 0 {
            return Err(OpsError::Shape(format!(
                "moe_linear_q_affine: invalid rows={rows} top_k={top_k}"
            )));
        }
        let total_slots = u64::from(rows) * u64::from(top_k);
        check("expert_ids", expert_ids, Elem::U32, total_slots)?;
        let (x, slotted, x_expected) = match input {
            QAffineMoeInput::Shared(x) => (x, false, u64::from(rows) * u64::from(w.in_features)),
            QAffineMoeInput::Slotted(x) => (x, true, total_slots * u64::from(w.in_features)),
        };
        let xe = check_float("x", x, x_expected)?;
        only("x", xe, &[Elem::BF16, Elem::F32])?;
        let ye = check_float("y", y, total_slots * u64::from(w.out_features))?;
        only("y", ye, &[Elem::BF16, Elem::F32])?;

        let to = 4u32;
        let gx = count(
            "moe_linear_q_affine outputs",
            u64::from(w.out_features.div_ceil(to)) * 32,
        )?;
        let p = self.pipe(
            &MOE_LINEAR_Q_AFFINE,
            &[
                ("OutT", ty(ye)),
                ("BITS", int(w.bits.bits())),
                ("GROUP_SHIFT", int(w.group_size.group_shift())),
                ("TO", int(to)),
                ("SLOTTED", flag(slotted)),
            ],
            &[
                (Elem::U32, false),
                (w.scales.elem, false),
                (w.biases.elem, false),
                (xe, false),
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[ye],
        )?;
        self.launch(
            batch,
            &MOE_LINEAR_Q_AFFINE,
            &p,
            &[
                Arg::Buf(&w.weight),
                Arg::Buf(&w.scales),
                Arg::Buf(&w.biases),
                Arg::Buf(x),
                Arg::Buf(expert_ids),
                Arg::scalar_u32(w.num_experts),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(top_k),
                Arg::scalar_u32(w.out_features),
                Arg::scalar_u32(w.in_features),
            ],
            &[y],
            [gx, top_k, rows],
            [256, 1, 1],
        )
    }

    /// Convenience wrapper for [`Ops::moe_linear_q_affine`] with shared per-token input `[rows, K]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_linear_q_affine_shared(
        &self,
        batch: &mut B::Batch,
        w: &QAffineMoeWeight<B>,
        x: &View<B>,
        expert_ids: &View<B>,
        rows: u32,
        top_k: u32,
        y: &View<B>,
    ) -> Result<()> {
        self.moe_linear_q_affine(
            batch,
            w,
            QAffineMoeInput::Shared(x),
            expert_ids,
            rows,
            top_k,
            y,
        )
    }

    /// Convenience wrapper for [`Ops::moe_linear_q_affine`] with per-slot input `[rows, top_k, K]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_linear_q_affine_slotted(
        &self,
        batch: &mut B::Batch,
        w: &QAffineMoeWeight<B>,
        x: &View<B>,
        expert_ids: &View<B>,
        rows: u32,
        top_k: u32,
        y: &View<B>,
    ) -> Result<()> {
        self.moe_linear_q_affine(
            batch,
            w,
            QAffineMoeInput::Slotted(x),
            expert_ids,
            rows,
            top_k,
            y,
        )
    }
}

/// Host-side packed affine quantized weight matrix (for deterministic testing and CPU twins).
#[derive(Clone, Debug)]
pub struct PackedQAffine {
    /// Packed `u32` words `[out_features, bits.packed_words(in_features)]`.
    pub weight: Vec<u32>,
    /// Scales `[out_features, in_features / group_size]`, exact values of `param_elem`.
    pub scales: Vec<f32>,
    /// Biases `[out_features, in_features / group_size]`, exact values of `param_elem`.
    pub biases: Vec<f32>,
    pub out_features: usize,
    pub in_features: usize,
    pub bits: QAffineBits,
    pub group_size: QAffineGroup,
    pub param_elem: Elem,
}

/// Host-side packed affine quantized MoE expert bank `[num_experts, out_features, in_features]`.
#[derive(Clone, Debug)]
pub struct PackedQAffineMoe {
    /// Packed `u32` words `[num_experts, out_features, bits.packed_words(in_features)]`.
    pub weight: Vec<u32>,
    /// Scales `[num_experts, out_features, in_features / group_size]`, exact values of `param_elem`.
    pub scales: Vec<f32>,
    /// Biases `[num_experts, out_features, in_features / group_size]`, exact values of `param_elem`.
    pub biases: Vec<f32>,
    pub num_experts: usize,
    pub out_features: usize,
    pub in_features: usize,
    pub bits: QAffineBits,
    pub group_size: QAffineGroup,
    pub param_elem: Elem,
}

#[inline]
fn quantize_val(v: f32, bias: f32, scale: f32, max_q: f32) -> u32 {
    if scale == 0.0 {
        0u32
    } else {
        ((v - bias) / scale).round().clamp(0.0, max_q) as u32
    }
}

/// Packs a dense FP32 matrix `[out_features, in_features]` into MLX-compatible affine format
/// (`bits ∈ {4, 6, 8}`, `group_size ∈ {32, 64, 128}`, `param_elem ∈ {BF16, F32}`).
pub fn pack_q_affine(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    bits: QAffineBits,
    group_size: QAffineGroup,
    param_elem: Elem,
) -> PackedQAffine {
    let g_size = group_size.group_size() as usize;
    assert!(
        out_features > 0 && in_features > 0 && in_features.is_multiple_of(g_size),
        "pack_q_affine: invalid shape {out_features}x{in_features} for group_size {g_size}"
    );
    assert!(
        matches!(param_elem, Elem::BF16 | Elem::F32),
        "pack_q_affine: unsupported param_elem {param_elem:?}"
    );
    assert_eq!(
        weights.len(),
        out_features * in_features,
        "pack_q_affine: weight length mismatch"
    );

    let words_per_row = bits.packed_words(in_features as u32) as usize;
    let groups_per_row = in_features / g_size;
    let max_q = bits.max_q() as f32;
    let mut weight = Vec::with_capacity(out_features * words_per_row);
    let mut scales = Vec::with_capacity(out_features * groups_per_row);
    let mut biases = Vec::with_capacity(out_features * groups_per_row);

    for n in 0..out_features {
        let row = &weights[n * in_features..(n + 1) * in_features];
        for g in 0..groups_per_row {
            let grp = &row[g * g_size..(g + 1) * g_size];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in grp {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let span = max_v - min_v;
            let raw_scale = if span == 0.0 { 0.0 } else { span / max_q };
            let scale = cpu::round(param_elem, raw_scale);
            let bias = cpu::round(param_elem, min_v);
            scales.push(scale);
            biases.push(bias);

            match bits {
                QAffineBits::B3 => {
                    for blk in 0..(g_size / 32) {
                        let mut words = [0u32; 3];
                        for j in 0..32 {
                            let q = quantize_val(grp[blk * 32 + j], bias, scale, max_q) & 0x7;
                            let bit = 3 * j;
                            let w_idx = bit / 32;
                            let shift = bit % 32;
                            words[w_idx] |= q << shift;
                            if shift > 29 {
                                words[w_idx + 1] |= q >> (32 - shift);
                            }
                        }
                        weight.extend_from_slice(&words);
                    }
                }
                QAffineBits::B4 => {
                    for w in 0..(g_size / 8) {
                        let mut packed = 0u32;
                        for i in 0..8 {
                            let q = quantize_val(grp[w * 8 + i], bias, scale, max_q);
                            packed |= (q & 0xF) << (i * 4);
                        }
                        weight.push(packed);
                    }
                }
                QAffineBits::B6 => {
                    for blk in 0..(g_size / 32) {
                        let mut words = [0u32; 6];
                        for j in 0..32 {
                            let q = quantize_val(grp[blk * 32 + j], bias, scale, max_q) & 0x3F;
                            let bit = 6 * j;
                            let w_idx = bit / 32;
                            let shift = bit % 32;
                            words[w_idx] |= q << shift;
                            if shift > 26 {
                                words[w_idx + 1] |= q >> (32 - shift);
                            }
                        }
                        weight.extend_from_slice(&words);
                    }
                }
                QAffineBits::B8 => {
                    for w in 0..(g_size / 4) {
                        let mut packed = 0u32;
                        for i in 0..4 {
                            let q = quantize_val(grp[w * 4 + i], bias, scale, max_q);
                            packed |= (q & 0xFF) << (i * 8);
                        }
                        weight.push(packed);
                    }
                }
            }
        }
    }

    PackedQAffine {
        weight,
        scales,
        biases,
        out_features,
        in_features,
        bits,
        group_size,
        param_elem,
    }
}

/// Packs a dense FP32 expert bank `[num_experts, out_features, in_features]` into MLX-compatible
/// affine format.
pub fn pack_q_affine_moe(
    weights: &[f32],
    num_experts: usize,
    out_features: usize,
    in_features: usize,
    bits: QAffineBits,
    group_size: QAffineGroup,
    param_elem: Elem,
) -> PackedQAffineMoe {
    assert!(
        num_experts > 0,
        "pack_q_affine_moe: num_experts must be > 0"
    );
    assert_eq!(
        weights.len(),
        num_experts * out_features * in_features,
        "pack_q_affine_moe: weight length mismatch"
    );
    let packed = pack_q_affine(
        weights,
        num_experts * out_features,
        in_features,
        bits,
        group_size,
        param_elem,
    );
    PackedQAffineMoe {
        weight: packed.weight,
        scales: packed.scales,
        biases: packed.biases,
        num_experts,
        out_features,
        in_features,
        bits,
        group_size,
        param_elem,
    }
}

/// Dequantizes an affine weight matrix `[out_features, in_features]` to FP32.
pub fn dequant_q_affine_cpu(
    weight: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
    bits: QAffineBits,
    group_size: QAffineGroup,
) -> Vec<f32> {
    let g_size = group_size.group_size() as usize;
    assert!(out_features > 0 && in_features > 0 && in_features.is_multiple_of(g_size));
    let words_per_row = bits.packed_words(in_features as u32) as usize;
    let groups_per_row = in_features / g_size;
    let g_shift = group_size.group_shift() as usize;
    assert_eq!(weight.len(), out_features * words_per_row);
    assert_eq!(scales.len(), out_features * groups_per_row);
    assert_eq!(biases.len(), out_features * groups_per_row);

    let mut out = Vec::with_capacity(out_features * in_features);
    for n in 0..out_features {
        let wb = n * words_per_row;
        let sb = n * groups_per_row;
        match bits {
            QAffineBits::B3 => {
                let chunks = in_features / 8;
                for c in 0..chunks {
                    let g = c >> (g_shift - 3);
                    let base = wb + (c >> 2) * 3;
                    let bits24 = match c & 3 {
                        0 => weight[base],
                        1 => (weight[base] >> 24) | (weight[base + 1] << 8),
                        2 => (weight[base + 1] >> 16) | (weight[base + 2] << 16),
                        _ => weight[base + 2] >> 8,
                    };
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    for i in 0..8 {
                        let q = ((bits24 >> (i * 3)) & 0x7) as f32;
                        out.push(cpu::fadd(cpu::fmul(q, sc), bi));
                    }
                }
            }
            QAffineBits::B4 => {
                for w_idx in 0..words_per_row {
                    let g = w_idx >> (g_shift - 3);
                    let packed = weight[wb + w_idx];
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    for i in 0..8 {
                        let q = ((packed >> (i * 4)) & 0xF) as f32;
                        out.push(cpu::fadd(cpu::fmul(q, sc), bi));
                    }
                }
            }
            QAffineBits::B6 => {
                let chunks = in_features / 4;
                for c in 0..chunks {
                    let g = c >> (g_shift - 2);
                    let base = wb + (c >> 2) * 3;
                    let bits24 = match c & 3 {
                        0 => weight[base],
                        1 => (weight[base] >> 24) | (weight[base + 1] << 8),
                        2 => (weight[base + 1] >> 16) | (weight[base + 2] << 16),
                        _ => weight[base + 2] >> 8,
                    };
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    for i in 0..4 {
                        let q = ((bits24 >> (i * 6)) & 0x3F) as f32;
                        out.push(cpu::fadd(cpu::fmul(q, sc), bi));
                    }
                }
            }
            QAffineBits::B8 => {
                for w_idx in 0..words_per_row {
                    let g = w_idx >> (g_shift - 2);
                    let packed = weight[wb + w_idx];
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    for i in 0..4 {
                        let q = ((packed >> (i * 8)) & 0xFF) as f32;
                        out.push(cpu::fadd(cpu::fmul(q, sc), bi));
                    }
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dot_row_q_affine_cpu(
    weight: &[u32],
    scales: &[f32],
    biases: &[f32],
    wb: usize,
    sb: usize,
    in_features: usize,
    words_per_row: usize,
    bits: QAffineBits,
    g_shift: usize,
    xr: &[f32],
) -> f32 {
    let lanes: [f32; 32] = std::array::from_fn(|lane| {
        let mut acc = 0.0f32;
        match bits {
            QAffineBits::B3 => {
                let chunks = in_features / 8;
                let mut c = lane;
                while c < chunks {
                    let g = c >> (g_shift - 3);
                    let base = wb + (c >> 2) * 3;
                    let bits24 = match c & 3 {
                        0 => weight[base],
                        1 => (weight[base] >> 24) | (weight[base + 1] << 8),
                        2 => (weight[base + 1] >> 16) | (weight[base + 2] << 16),
                        _ => weight[base + 2] >> 8,
                    };
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    let k0 = c * 8;
                    for i in 0..8 {
                        let q = ((bits24 >> (i * 3)) & 0x7) as f32;
                        let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                        acc = cpu::fadd(acc, cpu::fmul(wv, xr[k0 + i]));
                    }
                    c += 32;
                }
            }
            QAffineBits::B4 => {
                let mut w_idx = lane;
                while w_idx < words_per_row {
                    let g = w_idx >> (g_shift - 3);
                    let packed = weight[wb + w_idx];
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    let k0 = w_idx * 8;
                    for i in 0..8 {
                        let q = ((packed >> (i * 4)) & 0xF) as f32;
                        let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                        acc = cpu::fadd(acc, cpu::fmul(wv, xr[k0 + i]));
                    }
                    w_idx += 32;
                }
            }
            QAffineBits::B6 => {
                let chunks = in_features / 4;
                let mut c = lane;
                while c < chunks {
                    let g = c >> (g_shift - 2);
                    let base = wb + (c >> 2) * 3;
                    let bits24 = match c & 3 {
                        0 => weight[base],
                        1 => (weight[base] >> 24) | (weight[base + 1] << 8),
                        2 => (weight[base + 1] >> 16) | (weight[base + 2] << 16),
                        _ => weight[base + 2] >> 8,
                    };
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    let k0 = c * 4;
                    for i in 0..4 {
                        let q = ((bits24 >> (i * 6)) & 0x3F) as f32;
                        let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                        acc = cpu::fadd(acc, cpu::fmul(wv, xr[k0 + i]));
                    }
                    c += 32;
                }
            }
            QAffineBits::B8 => {
                let mut w_idx = lane;
                while w_idx < words_per_row {
                    let g = w_idx >> (g_shift - 2);
                    let packed = weight[wb + w_idx];
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    let k0 = w_idx * 4;
                    for i in 0..4 {
                        let q = ((packed >> (i * 8)) & 0xFF) as f32;
                        let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                        acc = cpu::fadd(acc, cpu::fmul(wv, xr[k0 + i]));
                    }
                    w_idx += 32;
                }
            }
        }
        acc
    });
    cpu::simd_sum(&lanes)
}

/// CPU twin for [`Ops::linear_q_affine`]: exact FP32 dequantization and 32-lane `simd_sum` order.
#[allow(clippy::too_many_arguments)]
pub fn linear_q_affine_cpu(
    weight: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
    bits: QAffineBits,
    group_size: QAffineGroup,
    x: &[f32],
    rows: usize,
    out_elem: Elem,
) -> Vec<f32> {
    let g_size = group_size.group_size() as usize;
    assert!(out_features > 0 && in_features > 0 && in_features.is_multiple_of(g_size));
    let words_per_row = bits.packed_words(in_features as u32) as usize;
    let groups_per_row = in_features / g_size;
    let g_shift = group_size.group_shift() as usize;
    assert_eq!(weight.len(), out_features * words_per_row);
    assert_eq!(scales.len(), out_features * groups_per_row);
    assert_eq!(biases.len(), out_features * groups_per_row);
    assert_eq!(x.len(), rows * in_features);

    let mut out = Vec::with_capacity(rows * out_features);
    for r in 0..rows {
        let xr = &x[r * in_features..(r + 1) * in_features];
        for n in 0..out_features {
            let s = dot_row_q_affine_cpu(
                weight,
                scales,
                biases,
                n * words_per_row,
                n * groups_per_row,
                in_features,
                words_per_row,
                bits,
                g_shift,
                xr,
            );
            out.push(cpu::round(out_elem, s));
        }
    }
    out
}

/// CPU twin for [`Ops::embed_q_affine`]: dequantizes rows indexed by `ids` (`id >= vocab_size` -> 0).
#[allow(clippy::too_many_arguments)]
pub fn embed_q_affine_cpu(
    weight: &[u32],
    scales: &[f32],
    biases: &[f32],
    vocab_size: usize,
    dim: usize,
    bits: QAffineBits,
    group_size: QAffineGroup,
    ids: &[u32],
    out_elem: Elem,
) -> Vec<f32> {
    let g_size = group_size.group_size() as usize;
    assert!(vocab_size > 0 && dim > 0 && dim.is_multiple_of(g_size));
    let words_per_row = bits.packed_words(dim as u32) as usize;
    let groups_per_row = dim / g_size;
    let g_shift = group_size.group_shift() as usize;
    assert_eq!(weight.len(), vocab_size * words_per_row);
    assert_eq!(scales.len(), vocab_size * groups_per_row);
    assert_eq!(biases.len(), vocab_size * groups_per_row);

    let mut out = Vec::with_capacity(ids.len() * dim);
    for &id in ids {
        let idx = id as usize;
        if idx >= vocab_size {
            out.extend(std::iter::repeat_n(0.0f32, dim));
            continue;
        }
        let wb = idx * words_per_row;
        let sb = idx * groups_per_row;
        match bits {
            QAffineBits::B3 => {
                let chunks = dim / 8;
                for c in 0..chunks {
                    let g = c >> (g_shift - 3);
                    let base = wb + (c >> 2) * 3;
                    let bits24 = match c & 3 {
                        0 => weight[base],
                        1 => (weight[base] >> 24) | (weight[base + 1] << 8),
                        2 => (weight[base + 1] >> 16) | (weight[base + 2] << 16),
                        _ => weight[base + 2] >> 8,
                    };
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    for i in 0..8 {
                        let q = ((bits24 >> (i * 3)) & 0x7) as f32;
                        let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                        out.push(cpu::round(out_elem, wv));
                    }
                }
            }
            QAffineBits::B4 => {
                for w_idx in 0..words_per_row {
                    let g = w_idx >> (g_shift - 3);
                    let packed = weight[wb + w_idx];
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    for i in 0..8 {
                        let q = ((packed >> (i * 4)) & 0xF) as f32;
                        let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                        out.push(cpu::round(out_elem, wv));
                    }
                }
            }
            QAffineBits::B6 => {
                let chunks = dim / 4;
                for c in 0..chunks {
                    let g = c >> (g_shift - 2);
                    let base = wb + (c >> 2) * 3;
                    let bits24 = match c & 3 {
                        0 => weight[base],
                        1 => (weight[base] >> 24) | (weight[base + 1] << 8),
                        2 => (weight[base + 1] >> 16) | (weight[base + 2] << 16),
                        _ => weight[base + 2] >> 8,
                    };
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    for i in 0..4 {
                        let q = ((bits24 >> (i * 6)) & 0x3F) as f32;
                        let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                        out.push(cpu::round(out_elem, wv));
                    }
                }
            }
            QAffineBits::B8 => {
                for w_idx in 0..words_per_row {
                    let g = w_idx >> (g_shift - 2);
                    let packed = weight[wb + w_idx];
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    for i in 0..4 {
                        let q = ((packed >> (i * 8)) & 0xFF) as f32;
                        let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                        out.push(cpu::round(out_elem, wv));
                    }
                }
            }
        }
    }
    out
}

/// CPU twin for [`Ops::moe_linear_q_affine`]: exact FP32 dequantization and 32-lane `simd_sum`
/// order, matching Metal bit for bit. Out-of-range `expert_ids[m, slot] >= num_experts` write zeros.
#[allow(clippy::too_many_arguments)]
pub fn moe_linear_q_affine_cpu(
    weight: &[u32],
    scales: &[f32],
    biases: &[f32],
    num_experts: usize,
    out_features: usize,
    in_features: usize,
    bits: QAffineBits,
    group_size: QAffineGroup,
    x: &[f32],
    slotted: bool,
    expert_ids: &[u32],
    rows: usize,
    top_k: usize,
    out_elem: Elem,
) -> Vec<f32> {
    let g_size = group_size.group_size() as usize;
    assert!(
        num_experts > 0
            && out_features > 0
            && in_features > 0
            && in_features.is_multiple_of(g_size)
            && rows > 0
            && top_k > 0
    );
    let words_per_row = bits.packed_words(in_features as u32) as usize;
    let groups_per_row = in_features / g_size;
    let g_shift = group_size.group_shift() as usize;
    assert_eq!(weight.len(), num_experts * out_features * words_per_row);
    assert_eq!(scales.len(), num_experts * out_features * groups_per_row);
    assert_eq!(biases.len(), num_experts * out_features * groups_per_row);
    assert_eq!(expert_ids.len(), rows * top_k);
    if slotted {
        assert_eq!(x.len(), rows * top_k * in_features);
    } else {
        assert_eq!(x.len(), rows * in_features);
    }

    let mut out = Vec::with_capacity(rows * top_k * out_features);
    for m in 0..rows {
        for slot in 0..top_k {
            let slot_idx = m * top_k + slot;
            let eid = expert_ids[slot_idx] as usize;
            if eid >= num_experts {
                out.extend(std::iter::repeat_n(0.0f32, out_features));
                continue;
            }
            let xr = if slotted {
                &x[slot_idx * in_features..(slot_idx + 1) * in_features]
            } else {
                &x[m * in_features..(m + 1) * in_features]
            };
            let ew = eid * out_features * words_per_row;
            let es = eid * out_features * groups_per_row;
            for n in 0..out_features {
                let s = dot_row_q_affine_cpu(
                    weight,
                    scales,
                    biases,
                    ew + n * words_per_row,
                    es + n * groups_per_row,
                    in_features,
                    words_per_row,
                    bits,
                    g_shift,
                    xr,
                );
                out.push(cpu::round(out_elem, s));
            }
        }
    }
    out
}
