//! Streamed GPU weight backend for `model-qwen4`: BF16/F16/F32 plain weights and MLX affine
//! quantized weights (`bits ∈ {4, 6, 8}`, `group_size ∈ {32, 64, 128}`, fused & split MoE).
//!
//! Uploads one tensor at a time directly from `safetensors-mmap` into `BufKind::Weights` buffers
//! so 65+ GiB BF16 models load within unified RAM without duplicating the model on the CPU.

use std::cell::RefCell;
use std::collections::BTreeMap;

use exl3_kernels::{Exl3DenseLinear, Exl3ExpertProjBank};
use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, View};
use half::bf16;
use hrnax_format::{BaseExpertCodec, Tier};
use hrnax_kernels::{
    Bf16DenseLinear, Bf16Proj, HfullGroup, HrnaxDenseLinear, HrnaxSplitExpertBank, HrnaxSplitProj,
    HrnaxT6DenseLinear, HrnaxZipfHead, Phase, RotatedInput, WaveProj,
};
use ops::{PlainWeight, QAffineBits, QAffineGroup, QAffineMoeWeight, QAffineWeight};
use safetensors_mmap::{Dtype, Pack, TensorEntry};

use crate::admit::{AdmissionReport, ExpertLayout, validate_mlx_affine_nd};
use crate::bill::Exl3TrunkMode;
use crate::config::TextConfig;
use crate::error::{Qwen4Error, Result};
use crate::gpu::Kit;
use crate::weights::{
    NormWeightMode, decode_float_bytes, dequant_mlx_affine_bytes, detect_norm_weight_mode,
    exl3_codebook_for, exl3_infer_trellis_u16, exl3_side_f16,
};
use crate::weights_hrnax::{
    shared_su_key_for_prefix, validate_f16_scales, validate_f16_su, validate_vocab_perm_bytes,
};

/// A 2D linear projection weight `[out_features, in_features]` on the GPU.
pub enum GpuLinear<B: Backend> {
    /// Unquantized floating-point weight (`BF16`, `F16`, or `F32`), executed via `ops::Ops::matmul`
    /// or `hrnax_kernels::bf16_project`.
    Bf16(PlainWeight<B>),
    /// MLX affine quantized weight (`bits ∈ {4, 6, 8}`, `group_size ∈ {32, 64, 128}`), executed via
    /// `ops::Ops::linear_q_affine`.
    MlxAffine(QAffineWeight<B>),
    /// `hrnax-v6` dense `T8` or `T4` linear projection, with optional shared-`su` group ID so
    /// sibling projections (`in_proj_qkv`/`in_proj_z`, `q`/`k`/`v`, `shared_gate`/`shared_up`)
    /// fuse onto one `hfull_only` rotation and one `project_wave_prerotated` dispatch.
    Hrnax {
        lin: HrnaxDenseLinear<B>,
        su_group: Option<u64>,
    },
    /// `hrnax-v6` dense `T6` linear projection (`w_hi` + `w_lo`).
    HrnaxT6 {
        lin: HrnaxT6DenseLinear<B>,
        su_group: Option<u64>,
    },
    /// `hrnax-v6` Zipf-split `T8`/`T4` `lm_head` (`softcap = 0.0`, canonical `vocab_perm` scatter).
    HrnaxZipfHead(HrnaxZipfHead<B>),
    /// Clean-room native EXL3/EXLR8 trellis projection.
    Exl3(Exl3DenseLinear<B>),
}

impl<B: Backend> Clone for GpuLinear<B> {
    fn clone(&self) -> Self {
        match self {
            GpuLinear::Bf16(w) => GpuLinear::Bf16(w.clone()),
            GpuLinear::MlxAffine(w) => GpuLinear::MlxAffine(w.clone()),
            GpuLinear::Hrnax { lin, su_group } => GpuLinear::Hrnax {
                lin: HrnaxDenseLinear {
                    w: lin.w.clone(),
                    s: lin.s.clone(),
                    su: lin.su.clone(),
                    in_features: lin.in_features,
                    out_features: lin.out_features,
                    tier: lin.tier,
                },
                su_group: *su_group,
            },
            GpuLinear::HrnaxT6 { lin, su_group } => GpuLinear::HrnaxT6 {
                lin: HrnaxT6DenseLinear {
                    w_hi: lin.w_hi.clone(),
                    w_lo: lin.w_lo.clone(),
                    s: lin.s.clone(),
                    su: lin.su.clone(),
                    in_features: lin.in_features,
                    out_features: lin.out_features,
                },
                su_group: *su_group,
            },
            GpuLinear::HrnaxZipfHead(h) => GpuLinear::HrnaxZipfHead(HrnaxZipfHead {
                w_t8: h.w_t8.clone(),
                s_t8: h.s_t8.clone(),
                w_t4: h.w_t4.clone(),
                s_t4: h.s_t4.clone(),
                su: h.su.clone(),
                vocab_perm: h.vocab_perm.clone(),
                in_features: h.in_features,
                vocab_size: h.vocab_size,
                t8_rows: h.t8_rows,
                t4_rows: h.t4_rows,
                tail_codec: h.tail_codec,
            }),
            GpuLinear::Exl3(lin) => GpuLinear::Exl3(Exl3DenseLinear {
                trellis: lin.trellis.clone(),
                suh: lin.suh.clone(),
                svh: lin.svh.clone(),
                in_features: lin.in_features,
                out_features: lin.out_features,
                k_bpw: lin.k_bpw,
                codebook: lin.codebook,
            }),
        }
    }
}

impl<B: Backend> GpuLinear<B> {
    pub fn out_features(&self) -> u32 {
        match self {
            GpuLinear::Bf16(w) => w.out_features,
            GpuLinear::MlxAffine(w) => w.out_features,
            GpuLinear::Hrnax { lin, .. } => lin.out_features,
            GpuLinear::HrnaxT6 { lin, .. } => lin.out_features,
            GpuLinear::HrnaxZipfHead(h) => h.vocab_size,
            GpuLinear::Exl3(lin) => lin.out_features,
        }
    }

    pub fn in_features(&self) -> u32 {
        match self {
            GpuLinear::Bf16(w) => w.in_features,
            GpuLinear::MlxAffine(w) => w.in_features,
            GpuLinear::Hrnax { lin, .. } => lin.in_features,
            GpuLinear::HrnaxT6 { lin, .. } => lin.in_features,
            GpuLinear::HrnaxZipfHead(h) => h.in_features,
            GpuLinear::Exl3(lin) => lin.in_features,
        }
    }

    /// True if this projection runs through HR-NAX rotated `F16` activations.
    pub fn is_hrnax(&self) -> bool {
        matches!(
            self,
            GpuLinear::Hrnax { .. } | GpuLinear::HrnaxT6 { .. } | GpuLinear::HrnaxZipfHead(_)
        )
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
    /// - `Bf16` (`in_features % 128 == 0`): `hrnax-kernels::bf16_project` (0-ULP decode / NAX prefill)
    /// - `Hrnax` / `HrnaxT6` / `HrnaxZipfHead`: `hrnax-kernels` (`Phase::Decode` for `rows <= 16`
    ///   with strict 0-ULP row invariance; `Phase::Prefill` for `rows > 16`)
    /// - `MlxAffine` / unaligned `Bf16`: `ops::linear_q_affine` / `ops::matmul`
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
        let phase = if rows > 16 {
            Phase::Prefill
        } else {
            Phase::Decode
        };
        match self {
            GpuLinear::Bf16(w) => Ok(kit.ops.matmul(batch, w, x, rows, y)?),
            GpuLinear::MlxAffine(w) => Ok(kit.ops.linear_q_affine(batch, w, x, rows, y)?),
            GpuLinear::Hrnax { lin, .. } => {
                let k = lin.in_features;
                let x_rot = kit.scratch(batch, Elem::F16, u64::from(rows) * u64::from(k))?;
                let c = kit.scratch(batch, Elem::F32, u64::from(rows))?;
                kit.hrnax
                    .hfull_only(batch, x, &lin.su, rows, k, &x_rot, &c)?;
                Ok(kit.hrnax.project_prerotated(
                    batch,
                    lin,
                    RotatedInput {
                        x_rot: &x_rot,
                        c: &c,
                    },
                    rows,
                    phase,
                    y,
                )?)
            }
            GpuLinear::HrnaxT6 { lin, .. } => {
                let k = lin.in_features;
                let x_rot = kit.scratch(batch, Elem::F16, u64::from(rows) * u64::from(k))?;
                let c = kit.scratch(batch, Elem::F32, u64::from(rows))?;
                kit.hrnax
                    .hfull_only(batch, x, &lin.su, rows, k, &x_rot, &c)?;
                Ok(kit.hrnax.project_t6_prerotated(
                    batch,
                    lin,
                    RotatedInput {
                        x_rot: &x_rot,
                        c: &c,
                    },
                    rows,
                    phase,
                    y,
                )?)
            }
            GpuLinear::HrnaxZipfHead(head) => {
                let k = head.in_features;
                let x_rot = kit.scratch(batch, Elem::F16, u64::from(rows) * u64::from(k))?;
                let c = kit.scratch(batch, Elem::F32, u64::from(rows))?;
                kit.hrnax
                    .hfull_only(batch, x, &head.su, rows, k, &x_rot, &c)?;
                Ok(kit.hrnax.project_zipf_head_prerotated(
                    batch,
                    head,
                    RotatedInput {
                        x_rot: &x_rot,
                        c: &c,
                    },
                    rows,
                    phase,
                    head.vocab_size,
                    0.0,
                    y,
                )?)
            }
            GpuLinear::Exl3(lin) => {
                if rows > 16 && kit.exl3.hw_class() == exl3_kernels::HwClass::Nax {
                    let x_rot = kit.scratch(
                        batch,
                        Elem::F16,
                        u64::from(rows) * u64::from(lin.in_features),
                    )?;
                    let w_elem = if lin.codebook.is_e4m3() {
                        Elem::U8
                    } else {
                        Elem::F16
                    };
                    let w_t = kit.scratch(
                        batch,
                        w_elem,
                        u64::from(lin.out_features) * u64::from(lin.in_features),
                    )?;
                    Ok(kit.exl3.forward_dense_with_scratch(
                        batch,
                        lin,
                        x,
                        rows,
                        y,
                        Some(&x_rot),
                        Some(&w_t),
                    )?)
                } else {
                    let k_splits = exl3_kernels::choose_dense_k_splits(
                        lin.in_features,
                        lin.out_features,
                        lin.codebook,
                    );
                    let c_rows = rows.min(8);
                    let x_rot = kit.scratch(
                        batch,
                        Elem::F32,
                        u64::from(c_rows) * u64::from(lin.in_features),
                    )?;
                    let part = kit.scratch(
                        batch,
                        Elem::F32,
                        u64::from(k_splits) * u64::from(c_rows) * u64::from(lin.out_features),
                    )?;
                    Ok(kit.exl3.forward_dense_decode_with_scratch(
                        batch,
                        lin,
                        x,
                        rows,
                        y,
                        Some(&x_rot),
                        Some(&part),
                    )?)
                }
            }
        }
    }

    /// Executes `1..=8` projections sharing one input `x [rows, in_features]`:
    /// - Eligible `BF16` projections fuse into one `bf16_project_multi` dispatch (`0-ULP` identical).
    /// - `hrnax-v6` `T8`/`T4` projections deduplicate shared `in.hrq_su` rotations into ONE
    ///   `hfull_only` (or `hfull_only_batch`) and fuse into one `project_wave_prerotated` dispatch
    ///   on decode (`rows <= 16`).
    /// - Mixed sets (e.g. `T8` `in_proj_qkv`/`in_proj_z` + `BF16` `in_proj_a`/`in_proj_b`) fuse
    ///   each family cleanly in parallel!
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
        let x_float = matches!(x.elem, Elem::F32 | Elem::F16 | Elem::BF16);
        let phase = if rows > 16 {
            Phase::Prefill
        } else {
            Phase::Decode
        };

        let mut bf16_dense: Vec<(Bf16DenseLinear<B>, &View<B>)> = Vec::new();
        let mut hrnax_projs: Vec<(&HrnaxDenseLinear<B>, Option<u64>, &View<B>)> = Vec::new();
        let mut fallback: Vec<(&GpuLinear<B>, &View<B>)> = Vec::new();

        for &(lin, y) in projs {
            if x_float && y.elem.is_float() {
                if let Some(bf) = lin.as_bf16_dense() {
                    bf16_dense.push((bf, y));
                    continue;
                }
                if let GpuLinear::Hrnax { lin: hl, su_group } = lin {
                    hrnax_projs.push((hl, *su_group, y));
                    continue;
                }
            }
            fallback.push((lin, y));
        }

        // 1. Fused BF16 dense projections, grouped by output `Elem` so mixed `BF16`/`F32` sets
        //    (e.g. `qkv`/`z` BF16 + `a`/`b` F32) still fuse within each output dtype on decode.
        if !bf16_dense.is_empty() {
            let mut by_elem: Vec<(Elem, Vec<usize>)> = Vec::new();
            for (idx, (_, y)) in bf16_dense.iter().enumerate() {
                if let Some((_, list)) = by_elem.iter_mut().find(|(e, _)| *e == y.elem) {
                    list.push(idx);
                } else {
                    by_elem.push((y.elem, vec![idx]));
                }
            }
            for (_, idxs) in by_elem {
                if (2..=8).contains(&idxs.len()) {
                    let refs: Vec<Bf16Proj<'_, B>> = idxs
                        .iter()
                        .map(|&i| Bf16Proj {
                            lin: &bf16_dense[i].0,
                            x,
                            out: bf16_dense[i].1,
                        })
                        .collect();
                    kit.hrnax.bf16_project_multi(batch, &refs, rows)?;
                } else {
                    for &i in &idxs {
                        kit.hrnax.bf16_project(
                            batch,
                            &bf16_dense[i].0,
                            x,
                            rows,
                            bf16_dense[i].1,
                        )?;
                    }
                }
            }
        }

        // 2. Deduplicated shared-`su` HR-NAX wave.
        if !hrnax_projs.is_empty() {
            let k = hrnax_projs[0].0.in_features;
            type SuGroupSlot<'a, B> = (Option<u64>, &'a View<B>, View<B>, View<B>);
            let mut unique_su: Vec<SuGroupSlot<'_, B>> = Vec::new();
            let mut rot_idx: Vec<usize> = Vec::with_capacity(hrnax_projs.len());
            for &(hl, sg, _) in &hrnax_projs {
                let existing =
                    sg.and_then(|id| unique_su.iter().position(|(g, _, _, _)| *g == Some(id)));
                if let Some(idx) = existing {
                    rot_idx.push(idx);
                } else {
                    let x_rot = kit.scratch(batch, Elem::F16, u64::from(rows) * u64::from(k))?;
                    let c = kit.scratch(batch, Elem::F32, u64::from(rows))?;
                    rot_idx.push(unique_su.len());
                    unique_su.push((sg, &hl.su, x_rot, c));
                }
            }
            let hfull_groups: Vec<HfullGroup<'_, B>> = unique_su
                .iter()
                .map(|(_, su_v, xr, cv)| HfullGroup {
                    x,
                    su_inv: su_v,
                    x_rot_out: xr,
                    c_out: cv,
                })
                .collect();
            kit.hrnax.hfull_only_batch(batch, &hfull_groups, rows, k)?;

            let wave: Vec<WaveProj<'_, B>> = hrnax_projs
                .iter()
                .zip(rot_idx.iter())
                .map(|(&(hl, _, y), &ri)| WaveProj {
                    lin: hl,
                    rot: RotatedInput {
                        x_rot: &unique_su[ri].2,
                        c: &unique_su[ri].3,
                    },
                    out: y,
                })
                .collect();
            kit.hrnax
                .project_wave_prerotated(batch, &wave, rows, phase)?;
        }

        // 3. Remaining non-fusable projections.
        for (lin, y) in fallback {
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
    /// `hrnax-v6` non-rotated block-128 symmetric mid-riser `INT8` embedding table.
    Int8Block128 {
        /// `Elem::U8` (`vocab_size * hidden_size` raw signed `i8` bytes).
        weight_i8: View<B>,
        /// `Elem::F16` (`vocab_size * (hidden_size / 128)` block scales).
        scales_f16: View<B>,
        vocab_size: u32,
        hidden_size: u32,
    },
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
            GpuEmbed::Int8Block128 {
                weight_i8,
                scales_f16,
                vocab_size,
                hidden_size,
            } => GpuEmbed::Int8Block128 {
                weight_i8: weight_i8.clone(),
                scales_f16: scales_f16.clone(),
                vocab_size: *vocab_size,
                hidden_size: *hidden_size,
            },
        }
    }
}

impl<B: Backend> GpuEmbed<B> {
    /// Converts this embedding table into a [`GpuLinear`] (used when `tie_word_embeddings` is set).
    pub fn as_tied_lm_head(&self) -> Result<GpuLinear<B>> {
        match self {
            GpuEmbed::Bf16 {
                table,
                vocab_size,
                hidden_size,
            } => Ok(GpuLinear::Bf16(PlainWeight {
                w: table.clone(),
                groups: 1,
                out_features: *vocab_size,
                in_features: *hidden_size,
            })),
            GpuEmbed::MlxAffine(w) => Ok(GpuLinear::MlxAffine(w.clone())),
            GpuEmbed::Int8Block128 { .. } => Err(Qwen4Error::Weight(
                "hrnax-v6 Int8Block128 embed_tokens cannot be tied as lm_head".into(),
            )),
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
    /// `hrnax-v6` contiguous 3-tier `SplitT8T6T4` routed-expert bank (symmetric or asymmetric
    /// `gate_up` vs `down` counts).
    HrnaxSplit(HrnaxSplitExpertBank<B>),
    /// Coalesced clean-room EXL3/EXLR8 per-expert banks for `gate`, `up`, `down`.
    Exl3Split {
        gate: Exl3ExpertProjBank<B>,
        up: Exl3ExpertProjBank<B>,
        down: Exl3ExpertProjBank<B>,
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
    pub exl3_trunk_mode: Exl3TrunkMode,
    /// Deduplicated cache of shared `hrq_su` device views keyed by canonical tensor name, paired
    /// with a unique group ID so sibling projections share one GPU buffer and one `hfull_only`.
    su_cache: RefCell<BTreeMap<String, (u64, View<B>)>>,
}

impl<'a, B: Backend> GpuPackLoader<'a, B> {
    pub fn open_with_opts(
        pack: &'a Pack,
        report: &'a AdmissionReport,
        kit: &'a Kit<B>,
        exl3_trunk_mode: Exl3TrunkMode,
    ) -> Result<Self> {
        let norm_mode = detect_norm_weight_mode(pack, report)?;
        Ok(Self {
            pack,
            report,
            map: &report.canonical_to_raw,
            kit,
            norm_mode,
            exl3_trunk_mode,
            su_cache: RefCell::new(BTreeMap::new()),
        })
    }

    pub fn new_vision(pack: &'a Pack, report: &'a AdmissionReport, kit: &'a Kit<B>) -> Self {
        Self {
            pack,
            report,
            map: &report.vision_canonical_to_raw,
            kit,
            norm_mode: NormWeightMode::DeltaZeroCentered,
            exl3_trunk_mode: Exl3TrunkMode::Auto,
            su_cache: RefCell::new(BTreeMap::new()),
        }
    }

    fn load_hrnax_su_cached(&self, su_key: &str, k: u32) -> Result<(u64, View<B>)> {
        if let Some((gid, v)) = self.su_cache.borrow().get(su_key) {
            return Ok((*gid, v.clone()));
        }
        let (_, su_b) = self.get_raw(su_key)?;
        validate_f16_su(su_key, su_b, k as usize)?;
        let view = self.kit.upload_weights(Elem::F16, u64::from(k), su_b)?;
        let mut cache = self.su_cache.borrow_mut();
        let gid = (cache.len() as u64) + 1;
        cache.insert(su_key.to_string(), (gid, view.clone()));
        Ok((gid, view))
    }

    fn resolve_hrnax_su_cached(&self, prefix: &str, k: u32) -> Result<(Option<u64>, View<B>)> {
        let own = format!("{prefix}.hrq_su");
        if self.get_opt(&own).is_some() {
            let (gid, v) = self.load_hrnax_su_cached(&own, k)?;
            return Ok((Some(gid), v));
        }
        if let Some(shared) = shared_su_key_for_prefix(prefix)
            && self.get_opt(&shared).is_some()
        {
            let (gid, v) = self.load_hrnax_su_cached(&shared, k)?;
            return Ok((Some(gid), v));
        }
        Err(Qwen4Error::Weight(format!(
            "missing hrnax input rotation `{own}`"
        )))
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

    /// Loads a 2D linear projection `[out_features, in_features]` directly to GPU
    /// (supporting BF16/F16/F32, MLX affine, and `hrnax-v6` `T8`/`T6`/`T4`/`ZipfT8T4`).
    pub fn load_linear_2d(
        &self,
        prefix: &str,
        out_features: u32,
        in_features: u32,
    ) -> Result<GpuLinear<B>> {
        // 1. `hrnax-v6` Zipf-split T8/T4 `lm_head`.
        if let (
            Some((w8_e, w8_b)),
            Some((_, s8_b)),
            Some((_, w4_b)),
            Some((_, s4_b)),
            Some((_, su_b)),
            Some((_, perm_b)),
        ) = (
            self.get_opt(&format!("{prefix}.hrq_w_t8")),
            self.get_opt(&format!("{prefix}.hrq_s_t8")),
            self.get_opt(&format!("{prefix}.hrq_w_t4")),
            self.get_opt(&format!("{prefix}.hrq_s_t4")),
            self.get_opt(&format!("{prefix}.hrq_su")),
            self.get_opt(&format!("{prefix}.hrq_vocab_perm")),
        ) {
            let t8_rows = w8_e.shape.first().copied().unwrap_or(0) as u32;
            let t4_rows = out_features.saturating_sub(t8_rows);
            validate_f16_scales(&format!("{prefix}.hrq_s_t8"), s8_b, t8_rows as usize)?;
            validate_f16_scales(&format!("{prefix}.hrq_s_t4"), s4_b, t4_rows as usize)?;
            validate_f16_su(&format!("{prefix}.hrq_su"), su_b, in_features as usize)?;
            validate_vocab_perm_bytes(perm_b, out_features as usize)?;
            let tail_codec = self
                .report
                .config
                .hrnax_config()?
                .map(|hc| hc.head_tail_codec)
                .unwrap_or_default();
            let k = u64::from(in_features);
            let head = HrnaxZipfHead {
                w_t8: self
                    .kit
                    .upload_weights(Elem::U8, u64::from(t8_rows) * k, w8_b)?,
                s_t8: self
                    .kit
                    .upload_weights(Elem::F16, u64::from(t8_rows), s8_b)?,
                w_t4: self
                    .kit
                    .upload_weights(Elem::U8, u64::from(t4_rows) * (k / 2), w4_b)?,
                s_t4: self
                    .kit
                    .upload_weights(Elem::F16, u64::from(t4_rows), s4_b)?,
                su: self.kit.upload_weights(Elem::F16, k, su_b)?,
                vocab_perm: self
                    .kit
                    .upload_weights(Elem::U32, u64::from(out_features), perm_b)?,
                in_features,
                vocab_size: out_features,
                t8_rows,
                t4_rows,
                tail_codec,
            };
            head.check()?;
            return Ok(GpuLinear::HrnaxZipfHead(head));
        }

        // 2. `hrnax-v6` dense `T6` linear.
        if let (Some((_, wh_b)), Some((_, wl_b)), Some((_, s_b))) = (
            self.get_opt(&format!("{prefix}.hrq_w_hi")),
            self.get_opt(&format!("{prefix}.hrq_w_lo")),
            self.get_opt(&format!("{prefix}.hrq_s")),
        ) {
            validate_f16_scales(&format!("{prefix}.hrq_s"), s_b, out_features as usize)?;
            let (su_group, su) = self.resolve_hrnax_su_cached(prefix, in_features)?;
            let n = u64::from(out_features);
            let k = u64::from(in_features);
            let lin = HrnaxT6DenseLinear {
                w_hi: self.kit.upload_weights(Elem::U8, n * (k / 2), wh_b)?,
                w_lo: self.kit.upload_weights(Elem::U8, n * (k / 4), wl_b)?,
                s: self.kit.upload_weights(Elem::F16, n, s_b)?,
                su,
                in_features,
                out_features,
            };
            lin.check()?;
            return Ok(GpuLinear::HrnaxT6 { lin, su_group });
        }

        // 3. `hrnax-v6` dense `T8` or `T4` linear.
        if let (Some((w_e, w_b)), Some((_, s_b))) = (
            self.get_opt(&format!("{prefix}.hrq_w")),
            self.get_opt(&format!("{prefix}.hrq_s")),
        ) {
            let tier = match w_e.dtype {
                Some(Dtype::I8) => Tier::T8,
                Some(Dtype::U8) => Tier::T4,
                other => {
                    return Err(Qwen4Error::Weight(format!(
                        "`{prefix}.hrq_w` unsupported dtype {other:?}"
                    )));
                }
            };
            validate_f16_scales(&format!("{prefix}.hrq_s"), s_b, out_features as usize)?;
            let (su_group, su) = self.resolve_hrnax_su_cached(prefix, in_features)?;
            let n = u64::from(out_features);
            let w_bytes = n * tier.row_bytes(in_features);
            let lin = HrnaxDenseLinear {
                w: self.kit.upload_weights(Elem::U8, w_bytes, w_b)?,
                s: self.kit.upload_weights(Elem::F16, n, s_b)?,
                su,
                in_features,
                out_features,
                tier,
            };
            lin.check()?;
            return Ok(GpuLinear::Hrnax { lin, su_group });
        }

        // 4. Native EXL3/EXLR8 dense linear (optional load-time lossless BF16 unpack).
        if let Some((tr_e, tr_b)) = self.get_opt(&format!("{prefix}.trellis")) {
            let (k_bpw, trellis_u16) =
                exl3_infer_trellis_u16(tr_e, tr_b, in_features as usize, out_features as usize)?;
            let suh = exl3_side_f16(
                prefix,
                self.get_opt(&format!("{prefix}.suh")),
                self.get_opt(&format!("{prefix}.su")),
                in_features as usize,
            )?;
            let svh = exl3_side_f16(
                prefix,
                self.get_opt(&format!("{prefix}.svh")),
                self.get_opt(&format!("{prefix}.sv")),
                out_features as usize,
            )?;
            let cb = exl3_codebook_for(
                self.get_opt(&format!("{prefix}.mul1")).is_some(),
                self.get_opt(&format!("{prefix}.mcg")).is_some(),
                self.report.config.exlr8_e4m3,
            );
            let tr_bytes: Vec<u8> = trellis_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let su_bytes: Vec<u8> = suh.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            let sv_bytes: Vec<u8> = svh.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            let tr_v =
                self.kit
                    .upload_weights(Elem::U32, (trellis_u16.len() / 2) as u64, &tr_bytes)?;
            let su_v = self
                .kit
                .upload_weights(Elem::F16, suh.len() as u64, &su_bytes)?;
            let sv_v = self
                .kit
                .upload_weights(Elem::F16, svh.len() as u64, &sv_bytes)?;

            let unpack = matches!(self.exl3_trunk_mode, Exl3TrunkMode::Bf16)
                || (self.exl3_trunk_mode == Exl3TrunkMode::Auto && k_bpw >= 8);
            if unpack {
                let w = self.kit.exl3.unpack_public_bf16(
                    &tr_v,
                    &su_v,
                    &sv_v,
                    in_features,
                    out_features,
                    k_bpw as u32,
                    cb,
                )?;
                drop((tr_v, su_v, sv_v));
                let pw = PlainWeight {
                    w,
                    groups: 1,
                    out_features,
                    in_features,
                };
                pw.check()?;
                return Ok(GpuLinear::Bf16(pw));
            }
            return Ok(GpuLinear::Exl3(Exl3DenseLinear {
                trellis: tr_v,
                suh: su_v,
                svh: sv_v,
                in_features,
                out_features,
                k_bpw: k_bpw as u32,
                codebook: cb,
            }));
        }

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

    /// Loads `embed_tokens` `[vocab_size, hidden_size]` directly to GPU
    /// (supports BF16/F16/F32, MLX affine, and `hrnax-v6` `INT8 block_128`).
    pub fn load_embed(&self, vocab_size: u32, hidden_size: u32) -> Result<GpuEmbed<B>> {
        if let (Some((_, w_b)), Some((_, s_b))) = (
            self.get_opt("embed_tokens.weight_i8"),
            self.get_opt("embed_tokens.scales_f16"),
        ) {
            let nb = hidden_size / 128;
            validate_f16_scales(
                "embed_tokens.scales_f16",
                s_b,
                (vocab_size as usize) * (nb as usize),
            )?;
            let weight_i8 = self.kit.upload_weights(
                Elem::U8,
                u64::from(vocab_size) * u64::from(hidden_size),
                w_b,
            )?;
            let scales_f16 =
                self.kit
                    .upload_weights(Elem::F16, u64::from(vocab_size) * u64::from(nb), s_b)?;
            return Ok(GpuEmbed::Int8Block128 {
                weight_i8,
                scales_f16,
                vocab_size,
                hidden_size,
            });
        }
        match self.load_linear_2d("embed_tokens", vocab_size, hidden_size)? {
            GpuLinear::Bf16(pw) => Ok(GpuEmbed::Bf16 {
                table: pw.w,
                vocab_size,
                hidden_size,
            }),
            GpuLinear::MlxAffine(qw) => Ok(GpuEmbed::MlxAffine(qw)),
            _ => Err(Qwen4Error::Weight(
                "embed_tokens has unsupported hrnax linear format".into(),
            )),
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
            ExpertLayout::HrnaxSplit => {
                let hc = self.report.config.hrnax_config()?.ok_or_else(|| {
                    Qwen4Error::Weight(
                        "HrnaxSplit experts require hrnax quantization_config".into(),
                    )
                })?;
                let gu_c = hc.gu_tier_counts(layer_idx as u32).ok_or_else(|| {
                    Qwen4Error::Weight(format!("missing hrnax gate_up counts at layer {layer_idx}"))
                })?;
                let dn_c = hc.dn_tier_counts(layer_idx as u32).ok_or_else(|| {
                    Qwen4Error::Weight(format!("missing hrnax down counts at layer {layer_idx}"))
                })?;
                let exp = format!("{mlp}.experts");
                let gu_proj = self.load_hrnax_split_proj(
                    &format!("{exp}.gate_up"),
                    gu_c,
                    hc.t4_codec,
                    hc.t3_codec,
                    num_e,
                    2 * inter,
                    h,
                )?;
                let gu_su_key = format!("{exp}.gate_up.hrq_su");
                let (_, gu_su_b) = self.get_raw(&gu_su_key)?;
                validate_f16_su(&gu_su_key, gu_su_b, h as usize)?;
                let gate_up_su = self.kit.upload_weights(Elem::F16, u64::from(h), gu_su_b)?;

                let dn_proj = self.load_hrnax_split_proj(
                    &format!("{exp}.down"),
                    dn_c,
                    hc.t4_codec,
                    hc.t3_codec,
                    num_e,
                    h,
                    inter,
                )?;
                let dn_su_key = format!("{exp}.down.hrq_su");
                let (_, dn_su_b) = self.get_raw(&dn_su_key)?;
                validate_f16_su(&dn_su_key, dn_su_b, (num_e as usize) * (inter as usize))?;
                let down_su = self.kit.upload_weights(
                    Elem::F16,
                    u64::from(num_e) * u64::from(inter),
                    dn_su_b,
                )?;

                let bank = HrnaxSplitExpertBank {
                    experts: num_e,
                    hidden: h,
                    inter,
                    gate_up: gu_proj,
                    gate_up_su,
                    down: dn_proj,
                    down_su,
                };
                bank.check()?;
                Ok(GpuExperts::HrnaxSplit(bank))
            }
            ExpertLayout::Exl3PerExpert => {
                let gate = self.load_exl3_expert_bank(layer_idx, num_e, "gate_proj", inter, h)?;
                let up = self.load_exl3_expert_bank(layer_idx, num_e, "up_proj", inter, h)?;
                let down = self.load_exl3_expert_bank(layer_idx, num_e, "down_proj", h, inter)?;
                Ok(GpuExperts::Exl3Split {
                    gate,
                    up,
                    down,
                    num_experts: num_e,
                    inter,
                    hidden: h,
                })
            }
        }
    }

    fn load_exl3_expert_bank(
        &self,
        layer_idx: usize,
        num_experts: u32,
        role: &str,
        out_features: u32,
        in_features: u32,
    ) -> Result<Exl3ExpertProjBank<B>> {
        let mut tr_bytes = Vec::<u8>::new();
        let mut su_bytes = Vec::<u8>::new();
        let mut sv_bytes = Vec::<u8>::new();
        let mut meta_u32 = Vec::<u32>::with_capacity(num_experts as usize * 8);
        let mut uniform_k_bpw: Option<Option<u32>> = None;
        let mut uniform_cb: Option<Option<exl3_ref::Codebook>> = None;

        for e in 0..num_experts {
            let ep = format!("layers.{layer_idx}.mlp.experts.{e}.{role}");
            let (tr_e, tr_b) = self.get_raw(&format!("{ep}.trellis"))?;
            let (k_bpw, tr_u16) =
                exl3_infer_trellis_u16(tr_e, tr_b, in_features as usize, out_features as usize)?;
            let suh = exl3_side_f16(
                &ep,
                self.get_opt(&format!("{ep}.suh")),
                self.get_opt(&format!("{ep}.su")),
                in_features as usize,
            )?;
            let svh = exl3_side_f16(
                &ep,
                self.get_opt(&format!("{ep}.svh")),
                self.get_opt(&format!("{ep}.sv")),
                out_features as usize,
            )?;
            let cb = exl3_codebook_for(
                self.get_opt(&format!("{ep}.mul1")).is_some(),
                self.get_opt(&format!("{ep}.mcg")).is_some(),
                self.report.config.exlr8_e4m3,
            );
            uniform_k_bpw = Some(match uniform_k_bpw {
                None => Some(k_bpw as u32),
                Some(Some(prev)) if prev == k_bpw as u32 => Some(prev),
                _ => None,
            });
            uniform_cb = Some(match uniform_cb {
                None => Some(cb),
                Some(Some(prev)) if prev == cb => Some(prev),
                _ => None,
            });

            let t_off_words = (tr_bytes.len() / 4) as u64;
            let su_off = (su_bytes.len() / 2) as u64;
            let sv_off = (sv_bytes.len() / 2) as u64;
            meta_u32.extend_from_slice(&[
                t_off_words as u32,
                (t_off_words >> 32) as u32,
                su_off as u32,
                (su_off >> 32) as u32,
                sv_off as u32,
                (sv_off >> 32) as u32,
                k_bpw as u32,
                cb.as_i32() as u32,
            ]);

            for w in tr_u16 {
                tr_bytes.extend_from_slice(&w.to_le_bytes());
            }
            for s in suh {
                su_bytes.extend_from_slice(&s.to_bits().to_le_bytes());
            }
            for s in svh {
                sv_bytes.extend_from_slice(&s.to_bits().to_le_bytes());
            }
        }

        let meta_bytes: Vec<u8> = meta_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Exl3ExpertProjBank {
            trellis_bank: self.kit.upload_weights(
                Elem::U32,
                (tr_bytes.len() / 4) as u64,
                &tr_bytes,
            )?,
            suh_bank: self
                .kit
                .upload_weights(Elem::F16, (su_bytes.len() / 2) as u64, &su_bytes)?,
            svh_bank: self
                .kit
                .upload_weights(Elem::F16, (sv_bytes.len() / 2) as u64, &sv_bytes)?,
            expert_meta: self
                .kit
                .upload_weights(Elem::U32, meta_u32.len() as u64, &meta_bytes)?,
            num_experts,
            in_features,
            out_features,
            uniform_k_bpw: uniform_k_bpw.flatten(),
            uniform_cb: uniform_cb.flatten(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_hrnax_split_proj(
        &self,
        prefix: &str,
        counts: [u32; 4],
        t4_codec: BaseExpertCodec,
        t3_codec: Option<BaseExpertCodec>,
        num_experts: u32,
        out_features: u32,
        in_features: u32,
    ) -> Result<HrnaxSplitProj<B>> {
        let [n8, n6, n4, n3] = counts;
        let n = u64::from(out_features);
        let k = u64::from(in_features);
        let w_t8 = if n8 > 0 {
            let (_, b) = self.get_raw(&format!("{prefix}.hrq_w_t8"))?;
            Some(
                self.kit
                    .upload_weights(Elem::U8, u64::from(n8) * n * k, b)?,
            )
        } else {
            None
        };
        let (w_t6_hi, w_t6_lo) = if n6 > 0 {
            let (_, bh) = self.get_raw(&format!("{prefix}.hrq_w_t6_hi"))?;
            let (_, bl) = self.get_raw(&format!("{prefix}.hrq_w_t6_lo"))?;
            (
                Some(
                    self.kit
                        .upload_weights(Elem::U8, u64::from(n6) * n * (k / 2), bh)?,
                ),
                Some(
                    self.kit
                        .upload_weights(Elem::U8, u64::from(n6) * n * (k / 4), bl)?,
                ),
            )
        } else {
            (None, None)
        };
        let w_t4 = if n4 > 0 {
            let (_, b) = self.get_raw(&format!("{prefix}.hrq_w_t4"))?;
            Some(
                self.kit
                    .upload_weights(Elem::U8, u64::from(n4) * n * t4_codec.row_bytes(k), b)?,
            )
        } else {
            None
        };
        let w_t3 = if n3 > 0 {
            let c3 = t3_codec
                .ok_or_else(|| Qwen4Error::Weight(format!("{prefix}: n3={n3} without t3_codec")))?;
            let (_, b) = self.get_raw(&format!("{prefix}.hrq_w_t3"))?;
            Some(
                self.kit
                    .upload_weights(Elem::U8, u64::from(n3) * n * c3.row_bytes(k), b)?,
            )
        } else {
            None
        };
        let s_key = format!("{prefix}.hrq_s");
        let (_, sb) = self.get_raw(&s_key)?;
        validate_f16_scales(&s_key, sb, (num_experts as usize) * (out_features as usize))?;
        let s = self
            .kit
            .upload_weights(Elem::F16, u64::from(num_experts) * n, sb)?;
        Ok(HrnaxSplitProj {
            counts,
            w_t8,
            w_t6_hi,
            w_t6_lo,
            w_t4,
            w_t3,
            t4_codec,
            t3_codec,
            s,
        })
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
