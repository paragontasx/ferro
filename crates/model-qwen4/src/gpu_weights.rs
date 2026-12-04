//! Streamed GPU weight backend for `model-qwen4`: BF16/F16/F32 plain weights and MLX affine
//! quantized weights (`bits ∈ {4, 6, 8}`, `group_size ∈ {32, 64, 128}`, fused & split MoE).
//!
//! Uploads one tensor at a time directly from `safetensors-mmap` into `BufKind::Weights` buffers
//! so 65+ GiB BF16 models load within unified RAM without duplicating the model on the CPU.

use std::collections::BTreeMap;

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, View};
use half::bf16;
use hrnax_kernels::{Bf16DenseLinear, Bf16Proj};
use ops::{PlainWeight, QAffineBits, QAffineGroup, QAffineMoeWeight, QAffineWeight};
use safetensors_mmap::{Dtype, Pack, TensorEntry};

use crate::admit::{AdmissionReport, ExpertLayout, validate_mlx_affine_nd};
use crate::config::TextConfig;
use crate::error::{Qwen4Error, Result};
use crate::gpu::Kit;
use crate::weights::{
    NormWeightMode, decode_float_bytes, dequant_mlx_affine_bytes, detect_norm_weight_mode,
};

/// A 2D linear projection weight `[out_features, in_features]` on the GPU.
pub enum GpuLinear<B: Backend> {
    /// Unquantized floating-point weight (`BF16`, `F16`, or `F32`), executed via `ops::Ops::matmul`.
    Bf16(PlainWeight<B>),
    /// MLX affine quantized weight (`bits ∈ {4, 6, 8}`, `group_size ∈ {32, 64, 128}`), executed via
    /// `ops::Ops::linear_q_affine`.
    MlxAffine(QAffineWeight<B>),
}

impl<B: Backend> Clone for GpuLinear<B> {
    fn clone(&self) -> Self {
        match self {
            GpuLinear::Bf16(w) => GpuLinear::Bf16(w.clone()),
            GpuLinear::MlxAffine(w) => GpuLinear::MlxAffine(w.clone()),
        }
    }
}

impl<B: Backend> GpuLinear<B> {
    pub fn out_features(&self) -> u32 {
        match self {
            GpuLinear::Bf16(w) => w.out_features,
            GpuLinear::MlxAffine(w) => w.out_features,
        }
    }

    pub fn in_features(&self) -> u32 {
        match self {
            GpuLinear::Bf16(w) => w.in_features,
            GpuLinear::MlxAffine(w) => w.in_features,
        }
    }

    /// Zero-copy [`Bf16DenseLinear`] view when this weight is a single-group `BF16` matrix whose
    /// `in_features` is a non-zero multiple of `128` (eligible for vectorized `uint4` decode and
    /// Metal 4 NAX `matmul2d` prefill via `hrnax-kernels`).
    pub(crate) fn as_bf16_dense(&self) -> Option<Bf16DenseLinear<B>> {
        match self {
            GpuLinear::Bf16(w)
                if w.w.elem == Elem::BF16
                    && w.groups == 1
                    && w.in_features > 0
                    && w.in_features.is_multiple_of(128) =>
            {
                let byte_len = u64::from(w.out_features) * u64::from(w.in_features) * 2;
                Some(Bf16DenseLinear {
                    w: View {
                        buf: w.w.buf.clone(),
                        offset: w.w.offset,
                        elem: Elem::U8,
                        len: byte_len,
                    },
                    in_features: w.in_features,
                    out_features: w.out_features,
                })
            }
            _ => None,
        }
    }

    /// Executes `y = x @ W^T` for `rows` tokens (`x: [rows, in]`, `y: [rows, out]`).
    ///
    /// Uses `hrnax-kernels::bf16_project` (vectorized `uint4` sub-warp GEMV with strict 0-ULP
    /// row invariance for `rows <= 16`, Metal 4 NAX `matmul2d` for `rows > 16`) when the weight
    /// is BF16 with `in_features % 128 == 0`, falling back to `ops::matmul` or `linear_q_affine`.
    pub fn forward(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<()> {
        if let Some(bf) = self.as_bf16_dense()
            && matches!(x.elem, Elem::F32 | Elem::F16 | Elem::BF16)
            && y.elem.is_float()
        {
            return Ok(kit.hrnax.bf16_project(batch, &bf, x, rows, y)?);
        }
        match self {
            GpuLinear::Bf16(w) => Ok(kit.ops.matmul(batch, w, x, rows, y)?),
            GpuLinear::MlxAffine(w) => Ok(kit.ops.linear_q_affine(batch, w, x, rows, y)?),
        }
    }

    /// Executes `2..=8` projections sharing one input `x [rows, in_features]` in a single fused
    /// dispatch when all projections are eligible `BF16` matrices (`0-ULP` identical to sequential
    /// [`Self::forward`], plus deduplicated activation plane splitting during NAX prefill).
    pub fn forward_multi(
        kit: &Kit<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        projs: &[(&GpuLinear<B>, &View<B>)],
    ) -> Result<()> {
        if projs.is_empty() {
            return Ok(());
        }
        if (2..=8).contains(&projs.len())
            && matches!(x.elem, Elem::F32 | Elem::F16 | Elem::BF16)
            && projs.iter().all(|(_, y)| y.elem.is_float())
        {
            let mut dense = Vec::with_capacity(projs.len());
            for &(lin, _) in projs {
                if let Some(bf) = lin.as_bf16_dense() {
                    dense.push(bf);
                } else {
                    dense.clear();
                    break;
                }
            }
            if dense.len() == projs.len() {
                let refs: Vec<Bf16Proj<'_, B>> = dense
                    .iter()
                    .zip(projs.iter())
                    .map(|(bf, (_, y))| Bf16Proj { lin: bf, x, out: y })
                    .collect();
                return Ok(kit.hrnax.bf16_project_multi(batch, &refs, rows)?);
            }
        }
        for &(lin, y) in projs {
            lin.forward(kit, batch, x, rows, y)?;
        }
        Ok(())
    }
}

/// Token embedding table `[vocab_size, hidden_size]` on the GPU.
pub enum GpuEmbed<B: Backend> {
    /// Unquantized float embedding table (`BF16`/`F16`/`F32`), gathered via `ops::Ops::gather_rows`.
    Bf16 {
        table: View<B>,
        vocab_size: u32,
        hidden_size: u32,
    },
    /// MLX affine quantized embedding table, gathered via `ops::Ops::embed_q_affine`.
    MlxAffine(QAffineWeight<B>),
}

impl<B: Backend> Clone for GpuEmbed<B> {
    fn clone(&self) -> Self {
        match self {
            GpuEmbed::Bf16 {
                table,
                vocab_size,
                hidden_size,
            } => GpuEmbed::Bf16 {
                table: table.clone(),
                vocab_size: *vocab_size,
                hidden_size: *hidden_size,
            },
            GpuEmbed::MlxAffine(w) => GpuEmbed::MlxAffine(w.clone()),
        }
    }
}

impl<B: Backend> GpuEmbed<B> {
    /// Converts this embedding table into a [`GpuLinear`] (used when `tie_word_embeddings` is set).
    pub fn as_tied_lm_head(&self) -> GpuLinear<B> {
        match self {
            GpuEmbed::Bf16 {
                table,
                vocab_size,
                hidden_size,
            } => GpuLinear::Bf16(PlainWeight {
                w: table.clone(),
                groups: 1,
                out_features: *vocab_size,
                in_features: *hidden_size,
            }),
            GpuEmbed::MlxAffine(w) => GpuLinear::MlxAffine(w.clone()),
        }
    }
}

/// One 3D routed MoE expert matrix `[num_experts, out_features, in_features]` on the GPU.
pub enum GpuExpertProj<B: Backend> {
    Bf16 {
        weight: View<B>,
        num_experts: u32,
        out_features: u32,
        in_features: u32,
    },
    MlxAffine(QAffineMoeWeight<B>),
}

impl<B: Backend> Clone for GpuExpertProj<B> {
    fn clone(&self) -> Self {
        match self {
            GpuExpertProj::Bf16 {
                weight,
                num_experts,
                out_features,
                in_features,
            } => GpuExpertProj::Bf16 {
                weight: weight.clone(),
                num_experts: *num_experts,
                out_features: *out_features,
                in_features: *in_features,
            },
            GpuExpertProj::MlxAffine(w) => GpuExpertProj::MlxAffine(w.clone()),
        }
    }
}

/// Routed MoE expert bank on the GPU supporting BF16 & MLX affine, fused & split layouts, plus
/// mixed precision (e.g. quantized `gate`/`up` with BF16 `down`).
pub enum GpuExperts<B: Backend> {
    /// Official HF BF16 fused `gate_up` (`[E, 2*inter, d]`) + `down` (`[E, d, inter]`).
    Bf16Fused {
        gate_up: View<B>,
        down: View<B>,
        num_experts: u32,
        inter: u32,
        hidden: u32,
    },
    /// Unquantized BF16 split `gate` (`[E, inter, d]`), `up` (`[E, inter, d]`), `down` (`[E, d, inter]`).
    Bf16Split {
        gate: View<B>,
        up: View<B>,
        down: View<B>,
        num_experts: u32,
        inter: u32,
        hidden: u32,
    },
    /// MLX affine split `switch_mlp.{gate,up,down}_proj`.
    MlxAffineSplit {
        gate: QAffineMoeWeight<B>,
        up: QAffineMoeWeight<B>,
        down: QAffineMoeWeight<B>,
    },
    /// MLX affine fused `gate_up` (`[E, 2*inter, d]`) + `down` (`[E, d, inter]`).
    MlxAffineFused {
        gate_up: QAffineMoeWeight<B>,
        down: QAffineMoeWeight<B>,
        inter: u32,
    },
    /// Mixed split projections (e.g. MLX affine `gate`/`up` paired with BF16 `down`).
    MixedSplit {
        gate: GpuExpertProj<B>,
        up: GpuExpertProj<B>,
        down: GpuExpertProj<B>,
        num_experts: u32,
        inter: u32,
        hidden: u32,
    },
    /// Mixed fused projections (e.g. MLX affine `gate_up` paired with BF16 `down`).
    MixedFused {
        gate_up: GpuExpertProj<B>,
        down: GpuExpertProj<B>,
        num_experts: u32,
        inter: u32,
        hidden: u32,
    },
}

/// Streamed GPU weight uploader backed by an opened [`Pack`] and its [`AdmissionReport`].
pub(crate) struct GpuPackLoader<'a, B: Backend> {
    pub pack: &'a Pack,
    pub report: &'a AdmissionReport,
    pub map: &'a BTreeMap<String, String>,
    pub kit: &'a Kit<B>,
    pub norm_mode: NormWeightMode,
}

impl<'a, B: Backend> GpuPackLoader<'a, B> {
    pub fn open(pack: &'a Pack, report: &'a AdmissionReport, kit: &'a Kit<B>) -> Result<Self> {
        let norm_mode = detect_norm_weight_mode(pack, report)?;
        Ok(Self {
            pack,
            report,
            map: &report.canonical_to_raw,
            kit,
            norm_mode,
        })
    }

    pub fn new_vision(pack: &'a Pack, report: &'a AdmissionReport, kit: &'a Kit<B>) -> Self {
        Self {
            pack,
            report,
            map: &report.vision_canonical_to_raw,
            kit,
            norm_mode: NormWeightMode::DeltaZeroCentered,
        }
    }

    pub fn get_raw(&self, canonical: &str) -> Result<(&TensorEntry, &[u8])> {
        let raw = self
            .map
            .get(canonical)
            .ok_or_else(|| Qwen4Error::Weight(format!("missing tensor `{canonical}`")))?;
        let id = self
            .pack
            .find(raw)
            .ok_or_else(|| Qwen4Error::Weight(format!("pack missing raw tensor `{raw}`")))?;
        Ok((self.pack.entry(id), self.pack.bytes(id)))
    }

    fn get_opt(&self, canonical: &str) -> Option<(&TensorEntry, &[u8])> {
        let raw = self.map.get(canonical)?;
        let id = self.pack.find(raw)?;
        Some((self.pack.entry(id), self.pack.bytes(id)))
    }

    /// Uploads a 1D float tensor (norm weight, `A_log`, `dt_bias`) as `Elem::F32`.
    pub fn load_1d_f32(&self, canonical: &str, expected_len: usize) -> Result<View<B>> {
        let (e, bytes) = self.get_raw(canonical)?;
        let dt = e
            .dtype
            .ok_or_else(|| Qwen4Error::Weight(format!("unknown dtype on `{canonical}`")))?;
        let vals = decode_float_bytes(bytes, dt)?;
        if vals.len() != expected_len {
            return Err(Qwen4Error::Weight(format!(
                "`{canonical}` len {} != {expected_len}",
                vals.len()
            )));
        }
        self.kit.upload_weights_f32(&vals)
    }

    /// Uploads one of the 8 non-gated `Qwen4MoeTextRMSNorm` weights as `Elem::F32`, recentering
    /// pre-folded (`mlx-lm`) weights by `- 1.0f32` so `(1.0 + weight)` kernels stay exact.
    pub fn load_delta_norm_f32(&self, canonical: &str, expected_len: usize) -> Result<View<B>> {
        let (e, bytes) = self.get_raw(canonical)?;
        let dt = e
            .dtype
            .ok_or_else(|| Qwen4Error::Weight(format!("unknown dtype on `{canonical}`")))?;
        let mut vals = decode_float_bytes(bytes, dt)?;
        if vals.len() != expected_len {
            return Err(Qwen4Error::Weight(format!(
                "`{canonical}` len {} != {expected_len}",
                vals.len()
            )));
        }
        if self.norm_mode == NormWeightMode::FoldedScale {
            for v in &mut vals {
                *v -= 1.0;
            }
        }
        self.kit.upload_weights_f32(&vals)
    }

    /// Uploads a depthwise conv1d weight (`[C, 1, K]` or `[C, K, 1]`) as `Elem::F32 [C * K]`.
    pub fn load_conv1d_f32(
        &self,
        canonical: &str,
        channels: usize,
        kernel: usize,
    ) -> Result<View<B>> {
        let (e, bytes) = self.get_raw(canonical)?;
        let dt = e
            .dtype
            .ok_or_else(|| Qwen4Error::Weight(format!("unknown dtype on `{canonical}`")))?;
        let vals = decode_float_bytes(bytes, dt)?;
        if vals.len() != channels * kernel {
            return Err(Qwen4Error::Weight(format!(
                "`{canonical}` conv1d len {} != {channels} * {kernel}",
                vals.len()
            )));
        }
        self.kit.upload_weights_f32(&vals)
    }

    /// Streams raw float bytes directly into GPU weights (zero CPU copy for BF16/F16/F32).
    fn upload_float_raw(
        &self,
        entry: &TensorEntry,
        bytes: &[u8],
        expected_elems: u64,
    ) -> Result<View<B>> {
        let elem = match entry.dtype {
            Some(Dtype::BF16) => Elem::BF16,
            Some(Dtype::F16) => Elem::F16,
            Some(Dtype::F32) => Elem::F32,
            other => {
                return Err(Qwen4Error::Weight(format!(
                    "`{}` expected BF16/F16/F32, got {:?}",
                    entry.name, other
                )));
            }
        };
        self.kit.upload_weights(elem, expected_elems, bytes)
    }

    /// Uploads scales/biases for `ops::q_affine` (must be `Elem::BF16` or `Elem::F32`).
    /// Streams raw bytes for BF16/F32; widens F16 to F32 losslessly if a pack uses F16 params.
    fn upload_affine_params(
        &self,
        s_e: &TensorEntry,
        s_b: &[u8],
        b_e: &TensorEntry,
        b_b: &[u8],
        expected_elems: u64,
    ) -> Result<(View<B>, View<B>)> {
        match (s_e.dtype, b_e.dtype) {
            (Some(Dtype::BF16), Some(Dtype::BF16)) => {
                let sv = self.kit.upload_weights(Elem::BF16, expected_elems, s_b)?;
                let bv = self.kit.upload_weights(Elem::BF16, expected_elems, b_b)?;
                Ok((sv, bv))
            }
            (Some(Dtype::F32), Some(Dtype::F32)) => {
                let sv = self.kit.upload_weights(Elem::F32, expected_elems, s_b)?;
                let bv = self.kit.upload_weights(Elem::F32, expected_elems, b_b)?;
                Ok((sv, bv))
            }
            (Some(sdt), Some(bdt)) => {
                let sv = decode_float_bytes(s_b, sdt)?;
                let bv = decode_float_bytes(b_b, bdt)?;
                if sv.len() as u64 != expected_elems || bv.len() as u64 != expected_elems {
                    return Err(Qwen4Error::Weight(format!(
                        "affine scales/biases len mismatch: {}/{} vs {expected_elems}",
                        sv.len(),
                        bv.len()
                    )));
                }
                Ok((
                    self.kit.upload_weights_f32(&sv)?,
                    self.kit.upload_weights_f32(&bv)?,
                ))
            }
            _ => Err(Qwen4Error::Weight(
                "affine scales/biases have unknown dtype".into(),
            )),
        }
    }

    /// Loads a 2D linear projection `[out_features, in_features]` directly to GPU.
    pub fn load_linear_2d(
        &self,
        prefix: &str,
        out_features: u32,
        in_features: u32,
    ) -> Result<GpuLinear<B>> {
        let w_key = format!("{prefix}.weight");
        let (w_e, w_b) = if let Some(pair) = self.get_opt(&w_key) {
            pair
        } else {
            self.get_raw(prefix)?
        };
        let s_opt = self.get_opt(&format!("{prefix}.scales"));
        let b_opt = self.get_opt(&format!("{prefix}.biases"));

        match (w_e.dtype, s_opt, b_opt) {
            (Some(Dtype::U32), Some((s_e, s_b)), Some((b_e, b_b))) => {
                let (bits, gs) = validate_mlx_affine_nd(
                    prefix,
                    w_e,
                    s_e,
                    b_e,
                    &[u64::from(out_features)],
                    u64::from(in_features),
                )?;
                if let (Some(q_bits), Some(q_gs)) = (
                    QAffineBits::from_bits(bits),
                    QAffineGroup::from_group_size(gs),
                ) {
                    let words =
                        u64::from(out_features) * u64::from(q_bits.packed_words(in_features));
                    let groups = u64::from(out_features) * u64::from(in_features / gs);
                    let w_view = self.kit.upload_weights(Elem::U32, words, w_b)?;
                    let (s_view, b_view) = self.upload_affine_params(s_e, s_b, b_e, b_b, groups)?;
                    let qw = QAffineWeight {
                        weight: w_view,
                        scales: s_view,
                        biases: b_view,
                        out_features,
                        in_features,
                        bits: q_bits,
                        group_size: q_gs,
                    };
                    qw.check()?;
                    Ok(GpuLinear::MlxAffine(qw))
                } else {
                    // Small synthetic group_size (e.g. 8 or 16) not in ops::q_affine: dequant to BF16.
                    let vals = dequant_mlx_affine_bytes(
                        w_b,
                        s_b,
                        s_e.dtype.expect("validated"),
                        b_b,
                        b_e.dtype.expect("validated"),
                        out_features as usize,
                        in_features as usize,
                        bits,
                        gs,
                    )?;
                    let bf_bytes = encode_bf16(&vals);
                    let view = self.kit.upload_weights(
                        Elem::BF16,
                        u64::from(out_features) * u64::from(in_features),
                        &bf_bytes,
                    )?;
                    Ok(GpuLinear::Bf16(PlainWeight {
                        w: view,
                        groups: 1,
                        out_features,
                        in_features,
                    }))
                }
            }
            (Some(_), None, None) => {
                let elems = u64::from(out_features) * u64::from(in_features);
                let view = self.upload_float_raw(w_e, w_b, elems)?;
                let pw = PlainWeight {
                    w: view,
                    groups: 1,
                    out_features,
                    in_features,
                };
                pw.check()?;
                Ok(GpuLinear::Bf16(pw))
            }
            _ => Err(Qwen4Error::Weight(format!(
                "`{prefix}` unsupported GPU linear weight storage"
            ))),
        }
    }

    /// Loads Hyper-Connection `input_mix_weight_down` (`[lowrank, hc_w]`) and optional
    /// `block_inject_weight` (`[hc_count, hc_w]`), splitting fused `[lowrank + hc_count, hc_w]`
    /// tensors along output rows while preserving their exact per-tensor MLX affine `(bits, gs)`!
    pub fn load_hc_down_and_inject(
        &self,
        prefix: &str,
        lowrank: u32,
        hc_count: u32,
        hc_w: u32,
        with_inject: bool,
    ) -> Result<(GpuLinear<B>, Option<GpuLinear<B>>)> {
        let down_prefix = format!("{prefix}.input_mix_weight_down");
        if !with_inject {
            return Ok((self.load_linear_2d(&down_prefix, lowrank, hc_w)?, None));
        }
        let inj_prefix = format!("{prefix}.block_inject_weight");
        let has_separate = self.get_opt(&format!("{inj_prefix}.weight")).is_some()
            || self.get_opt(&inj_prefix).is_some();
        if has_separate {
            let down = self.load_linear_2d(&down_prefix, lowrank, hc_w)?;
            let inj = self.load_linear_2d(&inj_prefix, hc_count, hc_w)?;
            return Ok((down, Some(inj)));
        }

        // Fused `[lowrank + hc_count, hc_w]`: slice rows directly in storage representation.
        let total_rows = lowrank + hc_count;
        let w_key = format!("{down_prefix}.weight");
        let (w_e, w_b) = if let Some(pair) = self.get_opt(&w_key) {
            pair
        } else {
            self.get_raw(&down_prefix)?
        };
        let s_opt = self.get_opt(&format!("{down_prefix}.scales"));
        let b_opt = self.get_opt(&format!("{down_prefix}.biases"));

        match (w_e.dtype, s_opt, b_opt) {
            (Some(Dtype::U32), Some((s_e, s_b)), Some((b_e, b_b))) => {
                let (bits, gs) = validate_mlx_affine_nd(
                    &down_prefix,
                    w_e,
                    s_e,
                    b_e,
                    &[u64::from(total_rows)],
                    u64::from(hc_w),
                )?;
                let w_row_words = (u64::from(hc_w) * u64::from(bits)) / 32;
                let w_split = (u64::from(lowrank) * w_row_words * 4) as usize;
                let s_elem_bytes = float_dtype_bytes(s_e.dtype)?;
                let b_elem_bytes = float_dtype_bytes(b_e.dtype)?;
                let groups_per_row = u64::from(hc_w / gs);
                let s_split = (u64::from(lowrank) * groups_per_row * s_elem_bytes) as usize;
                let b_split = (u64::from(lowrank) * groups_per_row * b_elem_bytes) as usize;

                let upload_slice =
                    |out_r: u32, wb: &[u8], sb: &[u8], bb: &[u8]| -> Result<GpuLinear<B>> {
                        if let (Some(q_bits), Some(q_gs)) = (
                            QAffineBits::from_bits(bits),
                            QAffineGroup::from_group_size(gs),
                        ) {
                            let words = u64::from(out_r) * u64::from(q_bits.packed_words(hc_w));
                            let groups = u64::from(out_r) * groups_per_row;
                            let w_view = self.kit.upload_weights(Elem::U32, words, wb)?;
                            let (s_view, b_view) =
                                self.upload_affine_params(s_e, sb, b_e, bb, groups)?;
                            let qw = QAffineWeight {
                                weight: w_view,
                                scales: s_view,
                                biases: b_view,
                                out_features: out_r,
                                in_features: hc_w,
                                bits: q_bits,
                                group_size: q_gs,
                            };
                            qw.check()?;
                            Ok(GpuLinear::MlxAffine(qw))
                        } else {
                            let vals = dequant_mlx_affine_bytes(
                                wb,
                                sb,
                                s_e.dtype.expect("validated"),
                                bb,
                                b_e.dtype.expect("validated"),
                                out_r as usize,
                                hc_w as usize,
                                bits,
                                gs,
                            )?;
                            let bf_bytes = encode_bf16(&vals);
                            let view = self.kit.upload_weights(
                                Elem::BF16,
                                u64::from(out_r) * u64::from(hc_w),
                                &bf_bytes,
                            )?;
                            Ok(GpuLinear::Bf16(PlainWeight {
                                w: view,
                                groups: 1,
                                out_features: out_r,
                                in_features: hc_w,
                            }))
                        }
                    };
                let down =
                    upload_slice(lowrank, &w_b[..w_split], &s_b[..s_split], &b_b[..b_split])?;
                let inj =
                    upload_slice(hc_count, &w_b[w_split..], &s_b[s_split..], &b_b[b_split..])?;
                Ok((down, Some(inj)))
            }
            (Some(dt), None, None) => {
                let elem_bytes = float_dtype_bytes(Some(dt))?;
                let split = (u64::from(lowrank) * u64::from(hc_w) * elem_bytes) as usize;
                let down_view = self.upload_float_raw(
                    w_e,
                    &w_b[..split],
                    u64::from(lowrank) * u64::from(hc_w),
                )?;
                let inj_view = self.upload_float_raw(
                    w_e,
                    &w_b[split..],
                    u64::from(hc_count) * u64::from(hc_w),
                )?;
                let down_pw = PlainWeight {
                    w: down_view,
                    groups: 1,
                    out_features: lowrank,
                    in_features: hc_w,
                };
                let inj_pw = PlainWeight {
                    w: inj_view,
                    groups: 1,
                    out_features: hc_count,
                    in_features: hc_w,
                };
                down_pw.check()?;
                inj_pw.check()?;
                Ok((GpuLinear::Bf16(down_pw), Some(GpuLinear::Bf16(inj_pw))))
            }
            _ => Err(Qwen4Error::Weight(format!(
                "`{down_prefix}` unsupported fused HC down+inject weight storage"
            ))),
        }
    }

    /// Loads `embed_tokens` `[vocab_size, hidden_size]` directly to GPU.
    pub fn load_embed(&self, vocab_size: u32, hidden_size: u32) -> Result<GpuEmbed<B>> {
        match self.load_linear_2d("embed_tokens", vocab_size, hidden_size)? {
            GpuLinear::Bf16(pw) => Ok(GpuEmbed::Bf16 {
                table: pw.w,
                vocab_size,
                hidden_size,
            }),
            GpuLinear::MlxAffine(qw) => Ok(GpuEmbed::MlxAffine(qw)),
        }
    }

    /// Loads a 3D batched expert tensor `[num_experts, out_features, in_features]` directly to GPU.
    fn load_expert_proj(
        &self,
        prefix: &str,
        num_experts: u32,
        out_features: u32,
        in_features: u32,
    ) -> Result<GpuExpertProj<B>> {
        let w_key = format!("{prefix}.weight");
        let (w_e, w_b) = if let Some(pair) = self.get_opt(&w_key) {
            pair
        } else {
            self.get_raw(prefix)?
        };
        let s_opt = self.get_opt(&format!("{prefix}.scales"));
        let b_opt = self.get_opt(&format!("{prefix}.biases"));

        match (w_e.dtype, s_opt, b_opt) {
            (Some(Dtype::U32), Some((s_e, s_b)), Some((b_e, b_b))) => {
                let (bits, gs) = validate_mlx_affine_nd(
                    prefix,
                    w_e,
                    s_e,
                    b_e,
                    &[u64::from(num_experts), u64::from(out_features)],
                    u64::from(in_features),
                )?;
                if let (Some(q_bits), Some(q_gs)) = (
                    QAffineBits::from_bits(bits),
                    QAffineGroup::from_group_size(gs),
                ) {
                    let en = u64::from(num_experts) * u64::from(out_features);
                    let words = en * u64::from(q_bits.packed_words(in_features));
                    let groups = en * u64::from(in_features / gs);
                    let w_view = self.kit.upload_weights(Elem::U32, words, w_b)?;
                    let (s_view, b_view) = self.upload_affine_params(s_e, s_b, b_e, b_b, groups)?;
                    let qw = QAffineMoeWeight {
                        weight: w_view,
                        scales: s_view,
                        biases: b_view,
                        num_experts,
                        out_features,
                        in_features,
                        bits: q_bits,
                        group_size: q_gs,
                    };
                    qw.check()?;
                    Ok(GpuExpertProj::MlxAffine(qw))
                } else {
                    let vals = dequant_mlx_affine_bytes(
                        w_b,
                        s_b,
                        s_e.dtype.expect("validated"),
                        b_b,
                        b_e.dtype.expect("validated"),
                        (num_experts * out_features) as usize,
                        in_features as usize,
                        bits,
                        gs,
                    )?;
                    let bf_bytes = encode_bf16(&vals);
                    let view = self.kit.upload_weights(
                        Elem::BF16,
                        u64::from(num_experts) * u64::from(out_features) * u64::from(in_features),
                        &bf_bytes,
                    )?;
                    Ok(GpuExpertProj::Bf16 {
                        weight: view,
                        num_experts,
                        out_features,
                        in_features,
                    })
                }
            }
            (Some(_), None, None) => {
                let elems =
                    u64::from(num_experts) * u64::from(out_features) * u64::from(in_features);
                let view = self.upload_float_raw(w_e, w_b, elems)?;
                Ok(GpuExpertProj::Bf16 {
                    weight: view,
                    num_experts,
                    out_features,
                    in_features,
                })
            }
            _ => Err(Qwen4Error::Weight(format!(
                "`{prefix}` unsupported GPU expert weight storage"
            ))),
        }
    }

    /// Loads routed experts for `layer_idx` in their native storage layout (fused or split, BF16 or MLX affine).
    pub fn load_experts(&self, layer_idx: usize, tc: &TextConfig) -> Result<GpuExperts<B>> {
        let num_e = tc.num_experts;
        let h = tc.hidden_size;
        let inter = tc.moe_intermediate_size;
        let mlp = format!("layers.{layer_idx}.mlp");

        match self.report.expert_layout {
            ExpertLayout::FusedGateUp => {
                let gu = self.load_expert_proj(
                    &format!("{mlp}.experts.gate_up_proj"),
                    num_e,
                    2 * inter,
                    h,
                )?;
                let dn =
                    self.load_expert_proj(&format!("{mlp}.experts.down_proj"), num_e, h, inter)?;
                match (gu, dn) {
                    (
                        GpuExpertProj::Bf16 {
                            weight: gate_up, ..
                        },
                        GpuExpertProj::Bf16 { weight: down, .. },
                    ) => Ok(GpuExperts::Bf16Fused {
                        gate_up,
                        down,
                        num_experts: num_e,
                        inter,
                        hidden: h,
                    }),
                    (GpuExpertProj::MlxAffine(gate_up), GpuExpertProj::MlxAffine(down)) => {
                        Ok(GpuExperts::MlxAffineFused {
                            gate_up,
                            down,
                            inter,
                        })
                    }
                    (gate_up, down) => Ok(GpuExperts::MixedFused {
                        gate_up,
                        down,
                        num_experts: num_e,
                        inter,
                        hidden: h,
                    }),
                }
            }
            ExpertLayout::SplitSwitchMlp => {
                let g =
                    self.load_expert_proj(&format!("{mlp}.switch_mlp.gate_proj"), num_e, inter, h)?;
                let u =
                    self.load_expert_proj(&format!("{mlp}.switch_mlp.up_proj"), num_e, inter, h)?;
                let d =
                    self.load_expert_proj(&format!("{mlp}.switch_mlp.down_proj"), num_e, h, inter)?;
                match (g, u, d) {
                    (
                        GpuExpertProj::Bf16 { weight: gate, .. },
                        GpuExpertProj::Bf16 { weight: up, .. },
                        GpuExpertProj::Bf16 { weight: down, .. },
                    ) => Ok(GpuExperts::Bf16Split {
                        gate,
                        up,
                        down,
                        num_experts: num_e,
                        inter,
                        hidden: h,
                    }),
                    (
                        GpuExpertProj::MlxAffine(gate),
                        GpuExpertProj::MlxAffine(up),
                        GpuExpertProj::MlxAffine(down),
                    ) => Ok(GpuExperts::MlxAffineSplit { gate, up, down }),
                    (gate, up, down) => Ok(GpuExperts::MixedSplit {
                        gate,
                        up,
                        down,
                        num_experts: num_e,
                        inter,
                        hidden: h,
                    }),
                }
            }
        }
    }

    /// Uploads a raw `host::encode_f32` vector (helper for RoPE `inv_freq`).
    pub fn upload_f32_vec(&self, vals: &[f32]) -> Result<View<B>> {
        let bytes = host::encode_f32(Elem::F32, vals);
        self.kit
            .upload_weights(Elem::F32, vals.len() as u64, &bytes)
    }
}

fn float_dtype_bytes(dtype: Option<Dtype>) -> Result<u64> {
    match dtype {
        Some(Dtype::BF16 | Dtype::F16) => Ok(2),
        Some(Dtype::F32) => Ok(4),
        other => Err(Qwen4Error::Weight(format!(
            "expected float dtype BF16/F16/F32, got {other:?}"
        ))),
    }
}

fn encode_bf16(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}
