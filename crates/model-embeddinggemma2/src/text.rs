//! EmbeddingGemma 2 text backbone: CPU twin and Metal engine (`24L` bidirectional Gemma 4 + PLE).
//!
//! Reuses `ops::q8_g64` (8-bit group-64 affine linear & embedding), `ops::bidir_attn` (tiled
//! bidirectional FlashAttention with `scale = 1.0`, full + symmetric sliding `r = 512`), and
//! `ops::rms_norm` (direct `w` zero-shift RMSNorm + weightless `v_norm`).

use std::path::Path;
use std::sync::{Arc, Mutex};

use gpu_rt::elem::host;
use gpu_rt::{
    Arg, Backend, BufKind, Elem, Instance, KernelDef, Lang, Launch, PipeCache, ScratchPool,
    TemplateValue, View,
};
use half::{bf16, f16};
use ops::{BidirAttnParams, Ops, PlainWeight, Q8G64Weight};
use safetensors_mmap::{Dtype, Pack, TensorId};

use crate::admit::{AdmitOptions, AdmitReport, admit_pack, resolve_tensor};
use crate::config::{Eg2Config, PoolingConfig, TextConfig};
use crate::error::{Eg2Error, Result};
use crate::pool::{matryoshka_l2_normalize, mean_pool_cpu, validate_matryoshka_dims};
use crate::prompts::PromptRegistry;
use crate::tokenizer::Eg2Tokenizer;

const ROPE_HALF_BODY: &str = include_str!("../msl/rope_half.metal");
const GEGLU_TANH_BODY: &str = include_str!("../msl/geglu_tanh.metal");
const MASK_MEAN_POOL_BODY: &str = include_str!("../msl/mask_mean_pool.metal");
const EG2_Q8_LINEAR_BODY: &str = include_str!("../msl/eg2_q8_linear.metal");
const EG2_FUSED_OPS_BODY: &str = include_str!("../msl/eg2_fused_ops.metal");

/// Default sequence truncation limit for `embed_texts` (matches EmbeddingGemma 2 serving cap).
pub const DEFAULT_MAX_SEQ_LEN: usize = 8192;

fn rope_half_def() -> KernelDef {
    KernelDef {
        name: "eg2_rope_half",
        lang: Lang::Msl,
        header: String::new(),
        body: ROPE_HALF_BODY.to_string(),
        inputs: vec![
            "x",
            "seq_len",
            "num_heads",
            "head_dim",
            "total_rows",
            "rope_theta",
        ],
        outputs: vec!["out"],
    }
}

fn geglu_tanh_def() -> KernelDef {
    KernelDef {
        name: "eg2_geglu_tanh",
        lang: Lang::Msl,
        header: String::new(),
        body: GEGLU_TANH_BODY.to_string(),
        inputs: vec!["gate", "up", "n"],
        outputs: vec!["out"],
    }
}

fn mask_mean_pool_def() -> KernelDef {
    KernelDef {
        name: "eg2_mask_mean_pool",
        lang: Lang::Msl,
        header: String::new(),
        body: MASK_MEAN_POOL_BODY.to_string(),
        inputs: vec!["x", "seq_lens", "seq_len", "dim", "batch"],
        outputs: vec!["out"],
    }
}

// ---------------------------------------------------------------------------
// CPU helper ops (exact twins of our 3 custom Metal kernels)
// ---------------------------------------------------------------------------

/// CPU twin for `eg2_rope_half`: half-split `rotate_half` RoPE on `[B, L, H, D]`.
pub fn rope_half_cpu(
    x: &[f32],
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    out_elem: Elem,
) -> Vec<f32> {
    assert!(head_dim.is_multiple_of(2));
    let half_d = head_dim / 2;
    let total_rows = batch * seq_len;
    assert_eq!(x.len(), total_rows * num_heads * head_dim);

    let inv_freq: Vec<f32> = (0..half_d)
        .map(|k| 1.0f32 / rope_theta.powf((2 * k) as f32 / head_dim as f32))
        .collect();

    let mut out = vec![0.0f32; x.len()];
    for row in 0..total_rows {
        let pos = (row % seq_len) as f32;
        for h in 0..num_heads {
            let base = (row * num_heads + h) * head_dim;
            for k in 0..half_d {
                let angle = pos * inv_freq[k];
                let c = ops::cpu::round(out_elem, angle.cos());
                let s = ops::cpu::round(out_elem, angle.sin());
                let x0 = x[base + k];
                let x1 = x[base + half_d + k];
                out[base + k] = ops::cpu::round(out_elem, x0 * c - x1 * s);
                out[base + half_d + k] = ops::cpu::round(out_elem, x1 * c + x0 * s);
            }
        }
    }
    out
}

/// CPU twin for `eg2_geglu_tanh`: `OutT(f32(OutT(gelu_pytorch_tanh(f32(gate)))) * f32(up))`.
pub fn geglu_tanh_cpu(gate: &[f32], up: &[f32], out_elem: Elem) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    const SQRT_2_OVER_PI: f32 = 0.797_884_6_f32;
    gate.iter()
        .zip(up.iter())
        .map(|(&u, &v)| {
            let inner = (SQRT_2_OVER_PI * (u + 0.044_715_f32 * u * u * u)).clamp(-15.0, 15.0);
            let g = 0.5f32 * u * (1.0f32 + inner.tanh());
            let g_q = ops::cpu::round(out_elem, g);
            ops::cpu::round(out_elem, g_q * v)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Pack tensor decode & upload helpers
// ---------------------------------------------------------------------------

fn dtype_to_elem(dt: Option<Dtype>, raw: &str) -> Result<Elem> {
    match dt {
        Some(Dtype::U32) => Ok(Elem::U32),
        Some(Dtype::BF16) => Ok(Elem::BF16),
        Some(Dtype::F16) => Ok(Elem::F16),
        Some(Dtype::F32) => Ok(Elem::F32),
        _ => Err(Eg2Error::Admit(format!(
            "unsupported tensor dtype {raw} for Metal upload"
        ))),
    }
}

fn decode_float_tensor_f32(pack: &Pack, id: TensorId) -> Result<Vec<f32>> {
    let e = pack.entry(id);
    let bytes = pack.bytes(id);
    match e.dtype {
        Some(Dtype::BF16) => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        Some(Dtype::F16) => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()),
        Some(Dtype::F32) => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        _ => Err(Eg2Error::Admit(format!(
            "expected float tensor for `{}`, got {}",
            e.name, e.dtype_raw
        ))),
    }
}

fn decode_u32_tensor(pack: &Pack, id: TensorId) -> Result<Vec<u32>> {
    let e = pack.entry(id);
    if e.dtype != Some(Dtype::U32) {
        return Err(Eg2Error::Admit(format!(
            "expected U32 tensor for `{}`, got {}",
            e.name, e.dtype_raw
        )));
    }
    let bytes = pack.bytes(id);
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

fn read_scalar_f32(pack: &Pack, id: TensorId) -> Result<f32> {
    let vals = decode_float_tensor_f32(pack, id)?;
    if vals.len() != 1 {
        return Err(Eg2Error::Admit(format!(
            "expected 1-element scalar for `{}`, got {}",
            pack.entry(id).name,
            vals.len()
        )));
    }
    Ok(vals[0])
}

fn upload_tensor<B: Backend>(backend: &B, pack: &Pack, id: TensorId) -> Result<View<B>> {
    let e = pack.entry(id);
    let elem = dtype_to_elem(e.dtype, &e.dtype_raw)?;
    let bytes = pack.bytes(id);
    let len = (bytes.len() / elem.size()) as u64;
    let buf = backend.alloc(bytes.len() as u64, BufKind::Weights)?;
    backend.write(&buf, 0, bytes)?;
    Ok(View::new(buf, elem, len))
}

fn upload_stacked_tensors<B: Backend>(
    backend: &B,
    pack: &Pack,
    ids: &[TensorId],
) -> Result<View<B>> {
    assert!(!ids.is_empty());
    let first = pack.entry(ids[0]);
    let elem = dtype_to_elem(first.dtype, &first.dtype_raw)?;
    let mut total_bytes = 0usize;
    for &id in ids {
        let e = pack.entry(id);
        let el = dtype_to_elem(e.dtype, &e.dtype_raw)?;
        if el != elem {
            return Err(Eg2Error::Admit(format!(
                "stacked tensor dtype mismatch for `{}`: expected {elem:?}, got {el:?}",
                e.name
            )));
        }
        total_bytes += pack.bytes(id).len();
    }
    let buf = backend.alloc(total_bytes as u64, BufKind::Weights)?;
    let mut offset = 0u64;
    for &id in ids {
        let bytes = pack.bytes(id);
        backend.write(&buf, offset, bytes)?;
        offset += bytes.len() as u64;
    }
    let len = (total_bytes / elem.size()) as u64;
    Ok(View::new(buf, elem, len))
}

fn upload_stacked_tensors_xor80<B: Backend>(
    backend: &B,
    pack: &Pack,
    ids: &[TensorId],
) -> Result<View<B>> {
    assert!(!ids.is_empty());
    let first = pack.entry(ids[0]);
    let elem = dtype_to_elem(first.dtype, &first.dtype_raw)?;
    let mut total_bytes = 0usize;
    for &id in ids {
        total_bytes += pack.bytes(id).len();
    }
    let buf = backend.alloc(total_bytes as u64, BufKind::Weights)?;
    let mut offset = 0u64;
    let mut chunk_buf = vec![0u8; 64 * 1024];
    for &id in ids {
        let bytes = pack.bytes(id);
        for chunk in bytes.chunks(chunk_buf.len()) {
            let dst = &mut chunk_buf[..chunk.len()];
            for (d, &s) in dst.iter_mut().zip(chunk.iter()) {
                *d = s ^ 0x80;
            }
            backend.write(&buf, offset, dst)?;
            offset += chunk.len() as u64;
        }
    }
    let len = (total_bytes / elem.size()) as u64;
    Ok(View::new(buf, elem, len))
}

fn upload_packed_sb<B: Backend>(
    backend: &B,
    pack: &Pack,
    s_ids: &[TensorId],
    b_ids: &[TensorId],
) -> Result<View<B>> {
    assert_eq!(s_ids.len(), b_ids.len());
    let mut total_groups = 0usize;
    for &id in s_ids {
        let e = pack.entry(id);
        let elem = dtype_to_elem(e.dtype, &e.dtype_raw)?;
        total_groups += pack.bytes(id).len() / elem.size();
    }
    let total_halves = total_groups * 2;
    let buf = backend.alloc((total_halves * 2) as u64, BufKind::Weights)?;
    let mut offset = 0u64;
    let mut chunk_out = Vec::<u8>::with_capacity(64 * 1024);
    for (&sid, &bid) in s_ids.iter().zip(b_ids.iter()) {
        let se = pack.entry(sid);
        let be = pack.entry(bid);
        let sb_bytes = pack.bytes(sid);
        let bb_bytes = pack.bytes(bid);
        let s_elem = dtype_to_elem(se.dtype, &se.dtype_raw)?;
        let b_elem = dtype_to_elem(be.dtype, &be.dtype_raw)?;
        let s_sz = s_elem.size();
        let b_sz = b_elem.size();
        let count = sb_bytes.len() / s_sz;
        assert_eq!(count, bb_bytes.len() / b_sz);
        let decode_one = |elem: Elem, raw: &[u8]| -> f32 {
            match elem {
                Elem::BF16 => bf16::from_le_bytes([raw[0], raw[1]]).to_f32(),
                Elem::F16 => f16::from_le_bytes([raw[0], raw[1]]).to_f32(),
                Elem::F32 => f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                _ => 0.0,
            }
        };
        chunk_out.clear();
        for i in 0..count {
            let sc = decode_one(s_elem, &sb_bytes[i * s_sz..(i + 1) * s_sz]);
            let bi = decode_one(b_elem, &bb_bytes[i * b_sz..(i + 1) * b_sz]);
            let sx = f16::from_f32(sc * 128.0f32).to_le_bytes();
            let sy = f16::from_f32(128.0f32.mul_add(sc, bi)).to_le_bytes();
            chunk_out.extend_from_slice(&sx);
            chunk_out.extend_from_slice(&sy);
            if chunk_out.len() >= 64 * 1024 {
                backend.write(&buf, offset, &chunk_out)?;
                offset += chunk_out.len() as u64;
                chunk_out.clear();
            }
        }
        if !chunk_out.is_empty() {
            backend.write(&buf, offset, &chunk_out)?;
            offset += chunk_out.len() as u64;
        }
    }
    Ok(View::new(buf, Elem::F16, total_halves as u64))
}

fn upload_rope_inv_freq<B: Backend>(
    backend: &B,
    head_dim: u32,
    rope_theta: f32,
) -> Result<View<B>> {
    let half_d = (head_dim / 2) as usize;
    let mut raw = Vec::with_capacity(half_d * 4);
    for k in 0..half_d {
        let inv = 1.0f32 / rope_theta.powf((2 * k) as f32 / head_dim as f32);
        raw.extend_from_slice(&inv.to_le_bytes());
    }
    let buf = backend.alloc(raw.len() as u64, BufKind::Weights)?;
    backend.write(&buf, 0, &raw)?;
    Ok(View::new(buf, Elem::F32, half_d as u64))
}

fn require_id(pack: &Pack, canonical: &str, stripped_prefix: bool) -> Result<TensorId> {
    resolve_tensor(pack, canonical, stripped_prefix)
        .ok_or_else(|| Eg2Error::Admit(format!("missing tensor `{canonical}`")))
}

// ---------------------------------------------------------------------------
// CPU Twin (full 24-layer EmbeddingGemma 2 reference in pure Rust)
// ---------------------------------------------------------------------------

/// A linear or embedding matrix on CPU (either Q8G64 affine or dense BF16/F16/F32).
#[derive(Clone, Debug)]
pub enum CpuLinear {
    Q8G64 {
        weight: Vec<u32>,
        scales: Vec<f32>,
        biases: Vec<f32>,
        out_features: usize,
        in_features: usize,
    },
    Dense {
        weight: Vec<f32>,
        out_features: usize,
        in_features: usize,
    },
}

impl CpuLinear {
    fn load(
        pack: &Pack,
        prefix: &str,
        out_features: u32,
        in_features: u32,
        quantized: bool,
        stripped_prefix: bool,
    ) -> Result<Self> {
        let w_id = require_id(pack, &format!("{prefix}.weight"), stripped_prefix)?;
        if quantized {
            let s_id = require_id(pack, &format!("{prefix}.scales"), stripped_prefix)?;
            let b_id = require_id(pack, &format!("{prefix}.biases"), stripped_prefix)?;
            Ok(CpuLinear::Q8G64 {
                weight: decode_u32_tensor(pack, w_id)?,
                scales: decode_float_tensor_f32(pack, s_id)?,
                biases: decode_float_tensor_f32(pack, b_id)?,
                out_features: out_features as usize,
                in_features: in_features as usize,
            })
        } else {
            Ok(CpuLinear::Dense {
                weight: decode_float_tensor_f32(pack, w_id)?,
                out_features: out_features as usize,
                in_features: in_features as usize,
            })
        }
    }

    fn forward(&self, x: &[f32], rows: usize, out_elem: Elem) -> Vec<f32> {
        match self {
            CpuLinear::Q8G64 {
                weight,
                scales,
                biases,
                out_features,
                in_features,
            } => ops::q8_g64::linear_q8_g64_cpu(
                weight,
                scales,
                biases,
                *out_features,
                *in_features,
                x,
                rows,
                out_elem,
            ),
            CpuLinear::Dense {
                weight,
                out_features,
                in_features,
            } => ops::cpu::matmul(weight, 1, *out_features, *in_features, x, rows, out_elem),
        }
    }

    /// Evaluates rows `row_start..row_start + row_count` of this linear matrix.
    fn forward_row_slice(
        &self,
        row_start: usize,
        row_count: usize,
        x: &[f32],
        rows: usize,
        out_elem: Elem,
    ) -> Vec<f32> {
        match self {
            CpuLinear::Q8G64 {
                weight,
                scales,
                biases,
                in_features,
                ..
            } => {
                let wpr = in_features / 4;
                let gpr = in_features / 64;
                let w_slice = &weight[row_start * wpr..(row_start + row_count) * wpr];
                let s_slice = &scales[row_start * gpr..(row_start + row_count) * gpr];
                let b_slice = &biases[row_start * gpr..(row_start + row_count) * gpr];
                ops::q8_g64::linear_q8_g64_cpu(
                    w_slice,
                    s_slice,
                    b_slice,
                    row_count,
                    *in_features,
                    x,
                    rows,
                    out_elem,
                )
            }
            CpuLinear::Dense {
                weight,
                in_features,
                ..
            } => {
                let w_slice =
                    &weight[row_start * in_features..(row_start + row_count) * in_features];
                ops::cpu::matmul(w_slice, 1, row_count, *in_features, x, rows, out_elem)
            }
        }
    }

    fn embed(&self, ids: &[u32], out_elem: Elem) -> Vec<f32> {
        match self {
            CpuLinear::Q8G64 {
                weight,
                scales,
                biases,
                out_features,
                in_features,
            } => ops::q8_g64::embed_q8_g64_cpu(
                weight,
                scales,
                biases,
                *out_features,
                *in_features,
                ids,
                out_elem,
            ),
            CpuLinear::Dense {
                weight,
                in_features,
                ..
            } => ops::cpu::gather_rows(weight, *in_features, ids, 1)
                .into_iter()
                .map(|v| ops::cpu::round(out_elem, v))
                .collect(),
        }
    }
}

/// CPU weights for one EmbeddingGemma 2 encoder layer.
#[derive(Clone, Debug)]
pub struct CpuLayerWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub pre_feedforward_layernorm: Vec<f32>,
    pub post_feedforward_layernorm: Vec<f32>,
    pub layer_scalar: f32,
    pub q_proj: CpuLinear,
    pub k_proj: CpuLinear,
    pub v_proj: CpuLinear,
    pub o_proj: CpuLinear,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate_proj: CpuLinear,
    pub up_proj: CpuLinear,
    pub down_proj: CpuLinear,
    pub per_layer_input_gate: CpuLinear,
    pub per_layer_projection: CpuLinear,
    pub post_per_layer_input_norm: Vec<f32>,
}

/// Step-by-step CPU intermediates for oracle debugging.
#[derive(Clone, Debug)]
pub struct SingleDiagnostics {
    pub after_embed_raw: Vec<f32>,
    pub after_embed_scaled: Vec<f32>,
    pub after_ple_l0: Vec<f32>,
    pub after_layer_0: Vec<f32>,
    pub after_layer_5: Vec<f32>,
    pub after_layer_23: Vec<f32>,
    pub after_final_norm: Vec<f32>,
    pub after_embedding_projection: Vec<f32>,
    pub pooled_pre_l2: Vec<f32>,
}

/// CPU twin of the EmbeddingGemma 2 text backbone.
#[derive(Clone, Debug)]
pub struct CpuTextModel {
    pub config: Eg2Config,
    pub embed_tokens: CpuLinear,
    pub per_layer_model_projection: CpuLinear,
    pub per_layer_projection_norm: Vec<f32>,
    pub layers: Vec<CpuLayerWeights>,
    pub final_norm: Vec<f32>,
    pub embedding_projection: CpuLinear,
}

impl CpuTextModel {
    /// Loads the CPU twin from a pack directory (strictly admitted first).
    pub fn load(dir: &Path) -> Result<Self> {
        let config = Eg2Config::from_dir(dir)?;
        let pooling = PoolingConfig::from_dir_optional(dir)?;
        let pack = Pack::open(dir)?;
        let report = admit_pack(&config, pooling, &pack, AdmitOptions::text_only())?;
        Self::from_pack(&report, &pack)
    }

    /// Loads the CPU twin from an admitted [`Pack`].
    pub fn from_pack(report: &AdmitReport, pack: &Pack) -> Result<Self> {
        let tc = &report.config.text_config;
        let quant = report.config.quantization.is_some();
        let sp = report.stripped_model_prefix;

        let load_norm = |name: &str| -> Result<Vec<f32>> {
            decode_float_tensor_f32(pack, require_id(pack, name, sp)?)
        };

        let embed_tokens = CpuLinear::load(
            pack,
            "language_model.embed_tokens",
            tc.vocab_size,
            tc.hidden_size,
            quant,
            sp,
        )?;
        let per_layer_model_projection = CpuLinear::load(
            pack,
            "language_model.ple.per_layer_model_projection",
            tc.num_hidden_layers * tc.hidden_size_per_layer_input,
            tc.hidden_size,
            quant,
            sp,
        )?;
        let per_layer_projection_norm =
            load_norm("language_model.ple.per_layer_projection_norm.weight")?;
        let final_norm = load_norm("language_model.norm.weight")?;
        let embedding_projection = CpuLinear::load(
            pack,
            "language_model.embedding_projection",
            tc.embedding_dim,
            tc.hidden_size,
            quant,
            sp,
        )?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
        for i in 0..tc.num_hidden_layers as usize {
            let base = format!("language_model.layers.{i}");
            let q_dim = tc.layer_q_dim(i);
            let kv_dim = tc.layer_kv_dim(i);
            let h = tc.hidden_size;
            let inter = tc.intermediate_size;
            let ple_d = tc.hidden_size_per_layer_input;

            layers.push(CpuLayerWeights {
                input_layernorm: load_norm(&format!("{base}.input_layernorm.weight"))?,
                post_attention_layernorm: load_norm(&format!(
                    "{base}.post_attention_layernorm.weight"
                ))?,
                pre_feedforward_layernorm: load_norm(&format!(
                    "{base}.pre_feedforward_layernorm.weight"
                ))?,
                post_feedforward_layernorm: load_norm(&format!(
                    "{base}.post_feedforward_layernorm.weight"
                ))?,
                layer_scalar: read_scalar_f32(
                    pack,
                    require_id(pack, &format!("{base}.layer_scalar"), sp)?,
                )?,
                q_proj: CpuLinear::load(
                    pack,
                    &format!("{base}.self_attn.q_proj"),
                    q_dim,
                    h,
                    quant,
                    sp,
                )?,
                k_proj: CpuLinear::load(
                    pack,
                    &format!("{base}.self_attn.k_proj"),
                    kv_dim,
                    h,
                    quant,
                    sp,
                )?,
                v_proj: CpuLinear::load(
                    pack,
                    &format!("{base}.self_attn.v_proj"),
                    kv_dim,
                    h,
                    quant,
                    sp,
                )?,
                o_proj: CpuLinear::load(
                    pack,
                    &format!("{base}.self_attn.o_proj"),
                    h,
                    q_dim,
                    quant,
                    sp,
                )?,
                q_norm: load_norm(&format!("{base}.self_attn.q_norm.weight"))?,
                k_norm: load_norm(&format!("{base}.self_attn.k_norm.weight"))?,
                gate_proj: CpuLinear::load(
                    pack,
                    &format!("{base}.mlp.gate_proj"),
                    inter,
                    h,
                    quant,
                    sp,
                )?,
                up_proj: CpuLinear::load(
                    pack,
                    &format!("{base}.mlp.up_proj"),
                    inter,
                    h,
                    quant,
                    sp,
                )?,
                down_proj: CpuLinear::load(
                    pack,
                    &format!("{base}.mlp.down_proj"),
                    h,
                    inter,
                    quant,
                    sp,
                )?,
                per_layer_input_gate: CpuLinear::load(
                    pack,
                    &format!("{base}.ple_block.per_layer_input_gate"),
                    ple_d,
                    h,
                    quant,
                    sp,
                )?,
                per_layer_projection: CpuLinear::load(
                    pack,
                    &format!("{base}.ple_block.per_layer_projection"),
                    h,
                    ple_d,
                    quant,
                    sp,
                )?,
                post_per_layer_input_norm: load_norm(&format!(
                    "{base}.ple_block.post_per_layer_input_norm.weight"
                ))?,
            });
        }

        Ok(CpuTextModel {
            config: report.config.clone(),
            embed_tokens,
            per_layer_model_projection,
            per_layer_projection_norm,
            layers,
            final_norm,
            embedding_projection,
        })
    }

    /// Runs the exact BF16-rounded CPU forward pass and returns FP32 pre-L2 mean-pooled vectors
    /// `[batch * embedding_dim]` (along with `last_hidden_state` `[batch * seq_len * embedding_dim]`).
    pub fn forward_pooled_and_hidden(
        &self,
        batch_ids: &[Vec<u32>],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let tc = &self.config.text_config;
        let (padded_ids, seq_lens, batch, seq_len) = pad_batch(batch_ids, tc.pad_token_id)?;
        let n = batch * seq_len;
        let h = tc.hidden_size as usize;
        let ple_d = tc.hidden_size_per_layer_input as usize;
        let eps = tc.rms_norm_eps;
        let act = Elem::F32;

        // 1. Embed + bf16(sqrt(hidden_size)) scaling.
        let embed_scale = ops::cpu::round(Elem::BF16, (tc.hidden_size as f32).sqrt());
        let raw_embed = self.embed_tokens.embed(&padded_ids, act);
        let inputs_embeds = ops::cpu::scale(&raw_embed, embed_scale, act);
        let ple_scale = (tc.hidden_size as f32).powf(-0.5);

        let mut x = inputs_embeds.clone();

        for (i, layer) in self.layers.iter().enumerate() {
            let nq = tc.num_attention_heads as usize;
            let nkv = tc.layer_num_kv_heads(i) as usize;
            let hd = tc.layer_head_dim(i) as usize;
            let theta = tc.layer_rope_theta(i);

            // (a) Self-attention residual
            let h_in = ops::cpu::rms_norm(&x, n, h, Some(&layer.input_layernorm), eps, act);
            let q_raw = layer.q_proj.forward(&h_in, n, act);
            let k_raw = layer.k_proj.forward(&h_in, n, act);
            let v_raw = layer.v_proj.forward(&h_in, n, act);

            let q_n = ops::cpu::rms_norm(&q_raw, n * nq, hd, Some(&layer.q_norm), eps, act);
            let k_n = ops::cpu::rms_norm(&k_raw, n * nkv, hd, Some(&layer.k_norm), eps, act);
            let v_n = ops::cpu::rms_norm(&v_raw, n * nkv, hd, None, eps, act);

            let q_rot = rope_half_cpu(&q_n, batch, seq_len, nq, hd, theta, act);
            let k_rot = rope_half_cpu(&k_n, batch, seq_len, nkv, hd, theta, act);

            let attn_params = BidirAttnParams {
                batch: batch as u32,
                seq_len: seq_len as u32,
                num_q_heads: nq as u32,
                num_kv_heads: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0,
                window: tc.layer_window(i),
            };
            let attn_out =
                ops::bidir_attn::bidir_attn_cpu(&q_rot, &k_rot, &v_n, &seq_lens, &attn_params, act);
            let o = layer.o_proj.forward(&attn_out, n, act);
            let o_n = ops::cpu::rms_norm(&o, n, h, Some(&layer.post_attention_layernorm), eps, act);
            x = ops::cpu::add(&x, &o_n, act);

            // (b) GeGLU MLP residual
            let mlp_in =
                ops::cpu::rms_norm(&x, n, h, Some(&layer.pre_feedforward_layernorm), eps, act);
            let gate = layer.gate_proj.forward(&mlp_in, n, act);
            let up = layer.up_proj.forward(&mlp_in, n, act);
            let act_mlp = geglu_tanh_cpu(&gate, &up, act);
            let down = layer.down_proj.forward(&act_mlp, n, act);
            let down_n = ops::cpu::rms_norm(
                &down,
                n,
                h,
                Some(&layer.post_feedforward_layernorm),
                eps,
                act,
            );
            x = ops::cpu::add(&x, &down_n, act);

            // (c) PLE block residual (per-layer slice of per_layer_model_projection)
            let ple_raw = self.per_layer_model_projection.forward_row_slice(
                i * ple_d,
                ple_d,
                &inputs_embeds,
                n,
                act,
            );
            let ple_scaled = ops::cpu::scale(&ple_raw, ple_scale, act);
            let ple_i = ops::cpu::rms_norm(
                &ple_scaled,
                n,
                ple_d,
                Some(&self.per_layer_projection_norm),
                eps,
                act,
            );
            let ple_gate = layer.per_layer_input_gate.forward(&x, n, act);
            let ple_act = geglu_tanh_cpu(&ple_gate, &ple_i, act);
            let ple_proj = layer.per_layer_projection.forward(&ple_act, n, act);
            let ple_n = ops::cpu::rms_norm(
                &ple_proj,
                n,
                h,
                Some(&layer.post_per_layer_input_norm),
                eps,
                act,
            );
            x = ops::cpu::add(&x, &ple_n, act);

            // (d) Per-layer scalar at the very end of the layer
            x = ops::cpu::scale(&x, layer.layer_scalar, act);
        }

        // Final norm -> embedding_projection -> FP32 mask-aware mean pooling
        let h_norm = ops::cpu::rms_norm(&x, n, h, Some(&self.final_norm), eps, act);
        let h_proj = self.embedding_projection.forward(&h_norm, n, act);
        let pooled = mean_pool_cpu(
            &h_proj,
            &seq_lens,
            batch,
            seq_len,
            tc.embedding_dim as usize,
        );
        Ok((pooled, h_proj))
    }

    /// Runs the CPU twin on a single sequence and returns intermediate activations for oracle
    /// diagnostics (`after_embed_raw`, `after_embed_scaled`, `after_ple_layer0`, `after_layer_0`,
    /// `after_layer_5`, `after_layer_23`, `after_final_norm`, `after_embedding_projection`,
    /// `pooled_pre_l2`).
    pub fn forward_single_diagnostics(&self, ids: &[u32]) -> Result<SingleDiagnostics> {
        let tc = &self.config.text_config;
        let seq_len = ids.len();
        let n = seq_len;
        let h = tc.hidden_size as usize;
        let ple_d = tc.hidden_size_per_layer_input as usize;
        let eps = tc.rms_norm_eps;
        let act = Elem::F32;

        let embed_scale = ops::cpu::round(Elem::BF16, (tc.hidden_size as f32).sqrt());
        let after_embed_raw = self.embed_tokens.embed(ids, act);
        let after_embed_scaled = ops::cpu::scale(&after_embed_raw, embed_scale, act);
        let ple_scale = (tc.hidden_size as f32).powf(-0.5);

        let mut x = after_embed_scaled.clone();
        let mut after_ple_l0 = Vec::new();
        let mut after_layer_0 = Vec::new();
        let mut after_layer_5 = Vec::new();
        let mut after_layer_23 = Vec::new();
        let seq_lens = [seq_len as u32];

        for (i, layer) in self.layers.iter().enumerate() {
            let nq = tc.num_attention_heads as usize;
            let nkv = tc.layer_num_kv_heads(i) as usize;
            let hd = tc.layer_head_dim(i) as usize;
            let theta = tc.layer_rope_theta(i);

            let h_in = ops::cpu::rms_norm(&x, n, h, Some(&layer.input_layernorm), eps, act);
            let q_raw = layer.q_proj.forward(&h_in, n, act);
            let k_raw = layer.k_proj.forward(&h_in, n, act);
            let v_raw = layer.v_proj.forward(&h_in, n, act);

            let q_n = ops::cpu::rms_norm(&q_raw, n * nq, hd, Some(&layer.q_norm), eps, act);
            let k_n = ops::cpu::rms_norm(&k_raw, n * nkv, hd, Some(&layer.k_norm), eps, act);
            let v_n = ops::cpu::rms_norm(&v_raw, n * nkv, hd, None, eps, act);

            let q_rot = rope_half_cpu(&q_n, 1, seq_len, nq, hd, theta, act);
            let k_rot = rope_half_cpu(&k_n, 1, seq_len, nkv, hd, theta, act);

            let attn_params = BidirAttnParams {
                batch: 1,
                seq_len: seq_len as u32,
                num_q_heads: nq as u32,
                num_kv_heads: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0,
                window: tc.layer_window(i),
            };
            let attn_out =
                ops::bidir_attn::bidir_attn_cpu(&q_rot, &k_rot, &v_n, &seq_lens, &attn_params, act);
            let o = layer.o_proj.forward(&attn_out, n, act);
            let o_n = ops::cpu::rms_norm(&o, n, h, Some(&layer.post_attention_layernorm), eps, act);
            x = ops::cpu::add(&x, &o_n, act);

            let mlp_in =
                ops::cpu::rms_norm(&x, n, h, Some(&layer.pre_feedforward_layernorm), eps, act);
            let gate = layer.gate_proj.forward(&mlp_in, n, act);
            let up = layer.up_proj.forward(&mlp_in, n, act);
            let act_mlp = geglu_tanh_cpu(&gate, &up, act);
            let down = layer.down_proj.forward(&act_mlp, n, act);
            let down_n = ops::cpu::rms_norm(
                &down,
                n,
                h,
                Some(&layer.post_feedforward_layernorm),
                eps,
                act,
            );
            x = ops::cpu::add(&x, &down_n, act);

            let ple_raw = self.per_layer_model_projection.forward_row_slice(
                i * ple_d,
                ple_d,
                &after_embed_scaled,
                n,
                act,
            );
            let ple_scaled = ops::cpu::scale(&ple_raw, ple_scale, act);
            let ple_i = ops::cpu::rms_norm(
                &ple_scaled,
                n,
                ple_d,
                Some(&self.per_layer_projection_norm),
                eps,
                act,
            );
            if i == 0 {
                after_ple_l0 = ple_i.clone();
            }
            let ple_gate = layer.per_layer_input_gate.forward(&x, n, act);
            let ple_act = geglu_tanh_cpu(&ple_gate, &ple_i, act);
            let ple_proj = layer.per_layer_projection.forward(&ple_act, n, act);
            let ple_n = ops::cpu::rms_norm(
                &ple_proj,
                n,
                h,
                Some(&layer.post_per_layer_input_norm),
                eps,
                act,
            );
            x = ops::cpu::add(&x, &ple_n, act);
            x = ops::cpu::scale(&x, layer.layer_scalar, act);

            if i == 0 {
                after_layer_0 = x.clone();
            } else if i == 5 {
                after_layer_5 = x.clone();
            } else if i == 23 {
                after_layer_23 = x.clone();
            }
        }

        let after_final_norm = ops::cpu::rms_norm(&x, n, h, Some(&self.final_norm), eps, act);
        let after_embedding_projection =
            self.embedding_projection.forward(&after_final_norm, n, act);
        let pooled_pre_l2 = mean_pool_cpu(
            &after_embedding_projection,
            &seq_lens,
            1,
            seq_len,
            tc.embedding_dim as usize,
        );
        Ok(SingleDiagnostics {
            after_embed_raw,
            after_embed_scaled,
            after_ple_l0,
            after_layer_0,
            after_layer_5,
            after_layer_23,
            after_final_norm,
            after_embedding_projection,
            pooled_pre_l2,
        })
    }

    /// Runs the CPU twin and returns Matryoshka-sliced, FP32 L2-normalized embeddings.
    pub fn embed_tokens(&self, batch_ids: &[Vec<u32>], dims: usize) -> Result<Vec<Vec<f32>>> {
        let emb_dim = self.config.text_config.embedding_dim as usize;
        validate_matryoshka_dims(dims, emb_dim)?;
        if batch_ids.is_empty() {
            return Ok(Vec::new());
        }
        let (pooled, _) = self.forward_pooled_and_hidden(batch_ids)?;
        matryoshka_l2_normalize(&pooled, batch_ids.len(), emb_dim, dims)
    }
}

// ---------------------------------------------------------------------------
// Device weights & Metal EmbeddingGemma2Engine
// ---------------------------------------------------------------------------

/// Pre-XORed Q8G64 weight (`q ^ 0x80`) with packed `float2(sc * 128.0, bi + 128.0 * sc)` params.
struct PackedQ8Weight<B: Backend> {
    weight: View<B>,
    sb: View<B>,
    out_features: u32,
    in_features: u32,
}

enum DeviceLinear<B: Backend> {
    Q8G64(Q8G64Weight<B>),
    Q8Packed(PackedQ8Weight<B>),
    Plain(PlainWeight<B>),
}

impl<B: Backend> DeviceLinear<B> {
    fn load(
        backend: &B,
        pack: &Pack,
        prefix: &str,
        out_features: u32,
        in_features: u32,
        quantized: bool,
        stripped_prefix: bool,
    ) -> Result<Self> {
        let w_id = require_id(pack, &format!("{prefix}.weight"), stripped_prefix)?;
        if quantized {
            let s_id = require_id(pack, &format!("{prefix}.scales"), stripped_prefix)?;
            let b_id = require_id(pack, &format!("{prefix}.biases"), stripped_prefix)?;
            let w = Q8G64Weight {
                weight: upload_tensor(backend, pack, w_id)?,
                scales: upload_tensor(backend, pack, s_id)?,
                biases: upload_tensor(backend, pack, b_id)?,
                out_features,
                in_features,
            };
            w.check()?;
            Ok(DeviceLinear::Q8G64(w))
        } else {
            let w = PlainWeight {
                w: upload_tensor(backend, pack, w_id)?,
                groups: 1,
                out_features,
                in_features,
            };
            w.check()?;
            Ok(DeviceLinear::Plain(w))
        }
    }

    fn load_packed_or_plain(
        backend: &B,
        pack: &Pack,
        prefixes: &[(&str, u32)],
        in_features: u32,
        quantized: bool,
        pack_fast: bool,
        stripped_prefix: bool,
    ) -> Result<Self> {
        let total_out: u32 = prefixes.iter().map(|&(_, n)| n).sum();
        let mut w_ids = Vec::with_capacity(prefixes.len());
        for &(p, _) in prefixes {
            w_ids.push(require_id(pack, &format!("{p}.weight"), stripped_prefix)?);
        }
        if quantized && pack_fast {
            let mut s_ids = Vec::with_capacity(prefixes.len());
            let mut b_ids = Vec::with_capacity(prefixes.len());
            for &(p, _) in prefixes {
                s_ids.push(require_id(pack, &format!("{p}.scales"), stripped_prefix)?);
                b_ids.push(require_id(pack, &format!("{p}.biases"), stripped_prefix)?);
            }
            Ok(DeviceLinear::Q8Packed(PackedQ8Weight {
                weight: upload_stacked_tensors_xor80(backend, pack, &w_ids)?,
                sb: upload_packed_sb(backend, pack, &s_ids, &b_ids)?,
                out_features: total_out,
                in_features,
            }))
        } else if quantized {
            let mut s_ids = Vec::with_capacity(prefixes.len());
            let mut b_ids = Vec::with_capacity(prefixes.len());
            for &(p, _) in prefixes {
                s_ids.push(require_id(pack, &format!("{p}.scales"), stripped_prefix)?);
                b_ids.push(require_id(pack, &format!("{p}.biases"), stripped_prefix)?);
            }
            let w = Q8G64Weight {
                weight: upload_stacked_tensors(backend, pack, &w_ids)?,
                scales: upload_stacked_tensors(backend, pack, &s_ids)?,
                biases: upload_stacked_tensors(backend, pack, &b_ids)?,
                out_features: total_out,
                in_features,
            };
            w.check()?;
            Ok(DeviceLinear::Q8G64(w))
        } else {
            let w = PlainWeight {
                w: upload_stacked_tensors(backend, pack, &w_ids)?,
                groups: 1,
                out_features: total_out,
                in_features,
            };
            w.check()?;
            Ok(DeviceLinear::Plain(w))
        }
    }

    fn as_q8(&self) -> Option<&Q8G64Weight<B>> {
        match self {
            DeviceLinear::Q8G64(w) => Some(w),
            _ => None,
        }
    }

    fn as_packed(&self) -> Option<&PackedQ8Weight<B>> {
        match self {
            DeviceLinear::Q8Packed(w) => Some(w),
            _ => None,
        }
    }

    fn forward(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<()> {
        match self {
            DeviceLinear::Q8G64(w) => ops.linear_q8_g64(batch, w, x, rows, y)?,
            DeviceLinear::Plain(w) => ops.matmul(batch, w, x, rows, y)?,
            DeviceLinear::Q8Packed(_) => {
                return Err(Eg2Error::Admit(
                    "Q8Packed weight must execute via fast path".into(),
                ));
            }
        }
        Ok(())
    }

    /// Slices rows `row_start..row_start + row_count` of this matrix and evaluates it.
    #[allow(clippy::too_many_arguments)]
    fn forward_row_slice(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        row_start: u32,
        row_count: u32,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<()> {
        match self {
            DeviceLinear::Q8G64(w) => {
                let wpr = u64::from(w.in_features / 4);
                let gpr = u64::from(w.in_features / ops::Q8_G64_GROUP_SIZE);
                let rs = u64::from(row_start);
                let rc = u64::from(row_count);
                let sliced = Q8G64Weight {
                    weight: w.weight.slice(rs * wpr, rc * wpr),
                    scales: w.scales.slice(rs * gpr, rc * gpr),
                    biases: w.biases.slice(rs * gpr, rc * gpr),
                    out_features: row_count,
                    in_features: w.in_features,
                };
                ops.linear_q8_g64(batch, &sliced, x, rows, y)?;
            }
            DeviceLinear::Plain(w) => {
                let inf = u64::from(w.in_features);
                let rs = u64::from(row_start);
                let rc = u64::from(row_count);
                let sliced = PlainWeight {
                    w: w.w.slice(rs * inf, rc * inf),
                    groups: 1,
                    out_features: row_count,
                    in_features: w.in_features,
                };
                ops.matmul(batch, &sliced, x, rows, y)?;
            }
            DeviceLinear::Q8Packed(_) => {
                return Err(Eg2Error::Admit(
                    "Q8Packed weight must execute via fast path".into(),
                ));
            }
        }
        Ok(())
    }

    fn embed(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        ids: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        match self {
            DeviceLinear::Q8G64(w) => ops.embed_q8_g64(batch, w, ids, out)?,
            DeviceLinear::Plain(w) => {
                if w.w.elem == out.elem {
                    ops.gather_rows(batch, &w.w, w.in_features, ids, 1, out)?;
                } else {
                    let tmp = ops.scratch(batch, w.w.elem, ids.len * u64::from(w.in_features))?;
                    ops.gather_rows(batch, &w.w, w.in_features, ids, 1, &tmp)?;
                    ops.cast(batch, &tmp, out)?;
                }
            }
            DeviceLinear::Q8Packed(_) => {
                return Err(Eg2Error::Admit("embed_tokens cannot be Q8Packed".into()));
            }
        }
        Ok(())
    }
}

struct DeviceLayer<B: Backend> {
    input_layernorm: View<B>,
    post_attention_layernorm: View<B>,
    pre_feedforward_layernorm: View<B>,
    post_feedforward_layernorm: View<B>,
    layer_scalar: f32,
    /// Stacked `[q_proj; k_proj; v_proj]` of shape `[q_dim + 2 * kv_dim, H]`.
    qkv_proj: DeviceLinear<B>,
    o_proj: DeviceLinear<B>,
    q_norm: View<B>,
    k_norm: View<B>,
    /// Stacked `[gate_proj; up_proj]` of shape `[2 * inter, H]`.
    gate_up_proj: DeviceLinear<B>,
    down_proj: DeviceLinear<B>,
    per_layer_input_gate: DeviceLinear<B>,
    per_layer_projection: DeviceLinear<B>,
    post_per_layer_input_norm: View<B>,
}

/// Pre-compiled pipelines and RoPE tables for the fast fused Q8G64 forward path.
struct FastPipes<B: Backend> {
    embed_scaled_ln0: B::Pipeline,
    ple_scale_norm_transpose: B::Pipeline,
    qkv_norm_rope: B::Pipeline,
    bidir_attn_short_256: B::Pipeline,
    bidir_attn_short_512: B::Pipeline,
    norm_resid_scale_norm: B::Pipeline,
    norm_resid_f16: B::Pipeline,
    geglu_split: B::Pipeline,
    mask_mean_pool: B::Pipeline,
    /// `[NSG=1, NSG=2, NSG=4, NSG=8]` plain packed-Q8G64 linear (`LPR=16, RPSG=4`, `N < 2048`).
    q8_small_plain_l16: [B::Pipeline; 4],
    /// `[NSG=1, NSG=2, NSG=4, NSG=8]` plain packed-Q8G64 linear (`LPR=4, RPSG=4`, `N >= 2048`).
    q8_small_plain_l4: [B::Pipeline; 4],
    /// `[NSG=1, NSG=2, NSG=4, NSG=8]` fused `gate_up` GeGLU (`LPR=4, RPSG=4`, `F16 -> F16`).
    q8_small_geglu: [B::Pipeline; 4],
    /// `[NSG=1, NSG=2, NSG=4, NSG=8]` fused `ple_gate * ple_i` GeGLU (`LPR=16, RPSG=4`, `F16 -> F16`).
    q8_small_ple_geglu: [B::Pipeline; 4],
    /// Large-batch (`M > 32`) tiled `simdgroup_float8x8` packed-Q8G64 GEMM (`F16 -> F32`).
    q8_gemm: B::Pipeline,
    /// Precomputed RoPE `inv_freq` `[hd / 2]` per layer (indexed by layer index).
    layer_inv_freq: Vec<View<B>>,
}

impl<B: Backend> FastPipes<B> {
    fn compile(
        backend: &B,
        tc: &TextConfig,
        embed_param_elem: Elem,
        norm_elem: Elem,
    ) -> Result<Self> {
        let compile_one = |def: KernelDef,
                           templates: &[(&str, TemplateValue)],
                           ins: &[(Elem, bool)],
                           outs: &[Elem]|
         -> Result<B::Pipeline> {
            Ok(backend.pipeline(
                &def,
                &Instance {
                    templates,
                    inputs: ins,
                    outputs: outs,
                },
            )?)
        };

        let embed_scaled_ln0 = compile_one(
            KernelDef {
                name: "eg2_embed_scaled_ln0",
                lang: Lang::Msl,
                header: "#define EG2_EMBED_SCALED_LN0 1\n".into(),
                body: EG2_FUSED_OPS_BODY.into(),
                inputs: vec![
                    "weight",
                    "scales",
                    "biases",
                    "ids",
                    "ln_w",
                    "vocab",
                    "dim",
                    "rows",
                    "embed_scale",
                    "eps",
                ],
                outputs: vec!["inputs_embeds_f16", "x_curr_f32", "h_ln0_f16"],
            },
            &[],
            &[
                (Elem::U32, false),
                (embed_param_elem, false),
                (embed_param_elem, false),
                (Elem::U32, false),
                (norm_elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[Elem::F16, Elem::F32, Elem::F16],
        )?;

        let ple_scale_norm_transpose = compile_one(
            KernelDef {
                name: "eg2_ple_scale_norm_transpose",
                lang: Lang::Msl,
                header: "#define EG2_PLE_SCALE_NORM_TRANSPOSE 1\n".into(),
                body: EG2_FUSED_OPS_BODY.into(),
                inputs: vec![
                    "ple_raw",
                    "norm_w",
                    "rows",
                    "num_layers",
                    "ple_d",
                    "ple_scale",
                    "eps",
                ],
                outputs: vec!["ple_out"],
            },
            &[],
            &[
                (Elem::F32, false),
                (norm_elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[Elem::F16],
        )?;

        let qkv_norm_rope = compile_one(
            KernelDef {
                name: "eg2_qkv_norm_rope",
                lang: Lang::Msl,
                header: "#define EG2_QKV_NORM_ROPE 1\n".into(),
                body: EG2_FUSED_OPS_BODY.into(),
                inputs: vec![
                    "qkv", "q_norm_w", "k_norm_w", "inv_freq", "seq_len", "nq", "nkv", "hd",
                    "rows", "eps",
                ],
                outputs: vec!["q_out", "k_out", "v_out"],
            },
            &[],
            &[
                (Elem::F32, false),
                (norm_elem, false),
                (norm_elem, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[Elem::F16, Elem::F16, Elem::F16],
        )?;

        let attn_short_ins = [
            (Elem::F16, false),
            (Elem::F16, false),
            (Elem::F16, false),
            (Elem::U32, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
        ];
        let bidir_attn_short_256 = compile_one(
            KernelDef {
                name: "eg2_bidir_attn_short",
                lang: Lang::Msl,
                header: "#define EG2_BIDIR_ATTN_SHORT 1\n".into(),
                body: EG2_FUSED_OPS_BODY.into(),
                inputs: vec![
                    "q",
                    "k",
                    "v",
                    "seq_lens",
                    "seq_len",
                    "num_q_heads",
                    "num_kv_heads",
                ],
                outputs: vec!["out"],
            },
            &[("HD", TemplateValue::Int(256))],
            &attn_short_ins,
            &[Elem::F16],
        )?;
        let bidir_attn_short_512 = compile_one(
            KernelDef {
                name: "eg2_bidir_attn_short",
                lang: Lang::Msl,
                header: "#define EG2_BIDIR_ATTN_SHORT 1\n".into(),
                body: EG2_FUSED_OPS_BODY.into(),
                inputs: vec![
                    "q",
                    "k",
                    "v",
                    "seq_lens",
                    "seq_len",
                    "num_q_heads",
                    "num_kv_heads",
                ],
                outputs: vec!["out"],
            },
            &[("HD", TemplateValue::Int(512))],
            &attn_short_ins,
            &[Elem::F16],
        )?;

        let norm_resid_scale_norm = compile_one(
            KernelDef {
                name: "eg2_norm_resid_scale_norm",
                lang: Lang::Msl,
                header: "#define EG2_NORM_RESID_SCALE_NORM 1\n".into(),
                body: EG2_FUSED_OPS_BODY.into(),
                inputs: vec![
                    "y",
                    "x_in",
                    "post_w",
                    "next_w",
                    "dim",
                    "rows",
                    "scale_val",
                    "eps",
                ],
                outputs: vec!["x_out", "norm_out"],
            },
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (norm_elem, false),
                (norm_elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[Elem::F32, Elem::F16],
        )?;

        let norm_resid_f16 = compile_one(
            KernelDef {
                name: "eg2_norm_resid_f16",
                lang: Lang::Msl,
                header: "#define EG2_NORM_RESID_F16 1\n".into(),
                body: EG2_FUSED_OPS_BODY.into(),
                inputs: vec!["y", "x_in", "post_w", "dim", "rows", "eps"],
                outputs: vec!["x_out", "x_f16"],
            },
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (norm_elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[Elem::F32, Elem::F16],
        )?;

        let geglu_split = compile_one(
            KernelDef {
                name: "eg2_geglu_split",
                lang: Lang::Msl,
                header: "#define EG2_GEGLU_SPLIT 1\n".into(),
                body: EG2_FUSED_OPS_BODY.into(),
                inputs: vec!["gate_up", "inter", "rows"],
                outputs: vec!["out"],
            },
            &[],
            &[(Elem::F32, false), (Elem::U32, true), (Elem::U32, true)],
            &[Elem::F16],
        )?;

        let mask_mean_pool = compile_one(
            mask_mean_pool_def(),
            &[],
            &[
                (Elem::F32, false),
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;

        let q8_ins = [
            (Elem::U32, false),
            (Elem::F16, false),
            (Elem::F16, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
        ];
        let q8_ple_ins = [
            (Elem::U32, false),
            (Elem::F16, false),
            (Elem::F16, false),
            (Elem::F16, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
        ];
        let nsg_vals = [1i32, 2, 4, 8];
        let mut q8_small_plain_l16_v = Vec::with_capacity(4);
        let mut q8_small_plain_l4_v = Vec::with_capacity(4);
        let mut q8_small_geglu_v = Vec::with_capacity(4);
        let mut q8_small_ple_geglu_v = Vec::with_capacity(4);
        for nsg in nsg_vals {
            q8_small_plain_l16_v.push(compile_one(
                KernelDef {
                    name: "eg2_q8_small_plain",
                    lang: Lang::Msl,
                    header: "#define EG2_Q8_SMALL 1\n".into(),
                    body: EG2_Q8_LINEAR_BODY.into(),
                    inputs: vec!["weight", "sb", "x", "rows", "out_features", "in_features"],
                    outputs: vec!["y"],
                },
                &[
                    ("OutT", TemplateValue::Type(Elem::F32)),
                    ("LPR", TemplateValue::Int(16)),
                    ("ROWS_PER_SG", TemplateValue::Int(Self::SMALL_RPSG as i32)),
                    ("NSG", TemplateValue::Int(nsg)),
                    ("EPILOGUE", TemplateValue::Int(0)),
                    ("TO", TemplateValue::Int(1)),
                ],
                &q8_ins,
                &[Elem::F32],
            )?);
            q8_small_plain_l4_v.push(compile_one(
                KernelDef {
                    name: "eg2_q8_small_plain",
                    lang: Lang::Msl,
                    header: "#define EG2_Q8_SMALL 1\n".into(),
                    body: EG2_Q8_LINEAR_BODY.into(),
                    inputs: vec!["weight", "sb", "x", "rows", "out_features", "in_features"],
                    outputs: vec!["y"],
                },
                &[
                    ("OutT", TemplateValue::Type(Elem::F32)),
                    ("LPR", TemplateValue::Int(4)),
                    ("ROWS_PER_SG", TemplateValue::Int(Self::SMALL_RPSG as i32)),
                    ("NSG", TemplateValue::Int(nsg)),
                    ("EPILOGUE", TemplateValue::Int(0)),
                    ("TO", TemplateValue::Int(1)),
                ],
                &q8_ins,
                &[Elem::F32],
            )?);
            q8_small_geglu_v.push(compile_one(
                KernelDef {
                    name: "eg2_q8_small_geglu",
                    lang: Lang::Msl,
                    header: "#define EG2_Q8_SMALL 1\n".into(),
                    body: EG2_Q8_LINEAR_BODY.into(),
                    inputs: vec!["weight", "sb", "x", "rows", "out_features", "in_features"],
                    outputs: vec!["y"],
                },
                &[
                    ("OutT", TemplateValue::Type(Elem::F16)),
                    ("LPR", TemplateValue::Int(4)),
                    ("ROWS_PER_SG", TemplateValue::Int(Self::SMALL_RPSG as i32)),
                    ("NSG", TemplateValue::Int(nsg)),
                    ("EPILOGUE", TemplateValue::Int(1)),
                    ("TO", TemplateValue::Int(1)),
                ],
                &q8_ins,
                &[Elem::F16],
            )?);
            q8_small_ple_geglu_v.push(compile_one(
                KernelDef {
                    name: "eg2_q8_small_ple_geglu",
                    lang: Lang::Msl,
                    header: "#define EG2_Q8_SMALL 1\n#define EG2_HAS_AUX 1\n".into(),
                    body: EG2_Q8_LINEAR_BODY.into(),
                    inputs: vec![
                        "weight",
                        "sb",
                        "x",
                        "aux",
                        "rows",
                        "out_features",
                        "in_features",
                    ],
                    outputs: vec!["y"],
                },
                &[
                    ("OutT", TemplateValue::Type(Elem::F16)),
                    ("LPR", TemplateValue::Int(16)),
                    ("ROWS_PER_SG", TemplateValue::Int(Self::SMALL_RPSG as i32)),
                    ("NSG", TemplateValue::Int(nsg)),
                    ("EPILOGUE", TemplateValue::Int(2)),
                    ("TO", TemplateValue::Int(1)),
                ],
                &q8_ple_ins,
                &[Elem::F16],
            )?);
        }

        let q8_gemm = compile_one(
            KernelDef {
                name: "eg2_q8_gemm",
                lang: Lang::Msl,
                header: String::new(),
                body: EG2_Q8_LINEAR_BODY.into(),
                inputs: vec!["weight", "sb", "x", "rows", "out_features", "in_features"],
                outputs: vec!["y"],
            },
            &[
                ("OutT", TemplateValue::Type(Elem::F32)),
                ("BM", TemplateValue::Int(32)),
                ("BN", TemplateValue::Int(32)),
                ("SG_M", TemplateValue::Int(2)),
                ("SG_N", TemplateValue::Int(2)),
            ],
            &q8_ins,
            &[Elem::F32],
        )?;

        // Precompute RoPE inv_freq once per unique (head_dim, theta_bits) pair.
        let mut cache: std::collections::HashMap<(u32, u32), View<B>> =
            std::collections::HashMap::new();
        let mut layer_inv_freq = Vec::with_capacity(tc.num_hidden_layers as usize);
        for i in 0..tc.num_hidden_layers as usize {
            let hd = tc.layer_head_dim(i);
            let theta = tc.layer_rope_theta(i);
            let key = (hd, theta.to_bits());
            let v = match cache.get(&key) {
                Some(v) => v.clone(),
                None => {
                    let v = upload_rope_inv_freq(backend, hd, theta)?;
                    cache.insert(key, v.clone());
                    v
                }
            };
            layer_inv_freq.push(v);
        }

        Ok(FastPipes {
            embed_scaled_ln0,
            ple_scale_norm_transpose,
            qkv_norm_rope,
            bidir_attn_short_256,
            bidir_attn_short_512,
            norm_resid_scale_norm,
            norm_resid_f16,
            geglu_split,
            mask_mean_pool,
            q8_small_plain_l16: q8_small_plain_l16_v.try_into().ok().expect("4 pipes"),
            q8_small_plain_l4: q8_small_plain_l4_v.try_into().ok().expect("4 pipes"),
            q8_small_geglu: q8_small_geglu_v.try_into().ok().expect("4 pipes"),
            q8_small_ple_geglu: q8_small_ple_geglu_v.try_into().ok().expect("4 pipes"),
            q8_gemm,
            layer_inv_freq,
        })
    }

    const SMALL_RPSG: u32 = 4;

    #[inline]
    fn small_bucket(rows: u32) -> (usize, u32) {
        let sgs_needed = rows.div_ceil(Self::SMALL_RPSG);
        match sgs_needed {
            0..=1 => (0, 1),
            2 => (1, 2),
            3..=4 => (2, 4),
            _ => (3, 8),
        }
    }
}

/// Pre-allocated single-buffer scratch arena for short/single-query fast-path calls (`n <= 32`).
/// Eliminates 13 `ScratchPool` mutex locks + buffer lease parks per request; dropped automatically
/// when `EmbeddingGemma2Engine` unloads.
struct FastScratch<B: Backend> {
    ids: View<B>,
    seq_lens: View<B>,
    inputs_embeds_f16: View<B>,
    x_curr: View<B>,
    x_next: View<B>,
    h_f16: View<B>,
    h_f32: View<B>,
    wide_f32: View<B>,
    wide_f16_a: View<B>,
    wide_f16_b: View<B>,
    k_f16: View<B>,
    v_f16: View<B>,
    ple_raw: View<B>,
    ple_all_f16: View<B>,
    pooled_view: View<B>,
}

impl<B: Backend> FastScratch<B> {
    const MAX_N: u32 = 32;

    fn alloc(backend: &B, tc: &TextConfig) -> Result<Self> {
        let n64 = u64::from(Self::MAX_N);
        let h = u64::from(tc.hidden_size);
        let ple_d = u64::from(tc.hidden_size_per_layer_input);
        let inter = u64::from(tc.intermediate_size);
        let emb_dim = u64::from(tc.embedding_dim);
        let num_layers = u64::from(tc.num_hidden_layers);
        let max_q = u64::from(tc.max_q_dim());
        let max_kv = u64::from(tc.max_kv_dim());
        let max_qkv = (0..tc.num_hidden_layers as usize)
            .map(|i| u64::from(tc.layer_q_dim(i) + 2 * tc.layer_kv_dim(i)))
            .max()
            .unwrap_or(0);
        let wide_f32_cols = max_qkv.max(2 * inter).max(emb_dim).max(ple_d);
        let wide_f16_cols = max_q.max(inter).max(ple_d);

        let align256 = |x: u64| (x + 255) & !255;
        let specs = [
            (Elem::U32, n64),
            (Elem::U32, n64),
            (Elem::F16, n64 * h),
            (Elem::F32, n64 * h),
            (Elem::F32, n64 * h),
            (Elem::F16, n64 * h),
            (Elem::F32, n64 * h),
            (Elem::F32, n64 * wide_f32_cols),
            (Elem::F16, n64 * wide_f16_cols),
            (Elem::F16, n64 * max_q),
            (Elem::F16, n64 * max_kv),
            (Elem::F16, n64 * max_kv),
            (Elem::F32, n64 * num_layers * ple_d),
            (Elem::F16, num_layers * n64 * ple_d),
            (Elem::F32, n64 * emb_dim),
        ];
        let mut offsets = [0u64; 15];
        let mut cursor = 0u64;
        for (i, &(elem, len)) in specs.iter().enumerate() {
            offsets[i] = cursor;
            cursor = align256(cursor + len * elem.size() as u64);
        }
        let buf = backend.alloc(cursor.max(256), BufKind::Scratch)?;
        let mk = |i: usize| -> View<B> {
            let (elem, len) = specs[i];
            View {
                buf: buf.clone(),
                offset: offsets[i],
                len,
                elem,
            }
        };
        Ok(Self {
            ids: mk(0),
            seq_lens: mk(1),
            inputs_embeds_f16: mk(2),
            x_curr: mk(3),
            x_next: mk(4),
            h_f16: mk(5),
            h_f32: mk(6),
            wide_f32: mk(7),
            wide_f16_a: mk(8),
            wide_f16_b: mk(9),
            k_f16: mk(10),
            v_f16: mk(11),
            ple_raw: mk(12),
            ple_all_f16: mk(13),
            pooled_view: mk(14),
        })
    }
}

/// GPU-accelerated EmbeddingGemma 2 text-only inference engine.
pub struct EmbeddingGemma2Engine<B: Backend> {
    backend: Arc<B>,
    ops: Ops<B>,
    pipes: PipeCache<B>,
    fast_pipes: Option<FastPipes<B>>,
    fast_scratch: Mutex<Option<FastScratch<B>>>,
    config: Eg2Config,
    pooling: Option<PoolingConfig>,
    prompts: PromptRegistry,
    tokenizer: Option<Eg2Tokenizer>,
    admit: AdmitReport,
    max_seq_len: usize,
    embed_tokens: DeviceLinear<B>,
    per_layer_model_projection: DeviceLinear<B>,
    per_layer_projection_norm: View<B>,
    layers: Vec<DeviceLayer<B>>,
    final_norm: View<B>,
    embedding_projection: DeviceLinear<B>,
}

impl<B: Backend> EmbeddingGemma2Engine<B> {
    /// Loads an EmbeddingGemma 2 pack directory in text-only mode (`language_model.*` only;
    /// skips vision and audio towers cleanly).
    pub fn load_text_only(dir: &Path, backend: Arc<B>) -> Result<Self> {
        let config = Eg2Config::from_dir(dir)?;
        let pooling = PoolingConfig::from_dir_optional(dir)?;
        let prompts = PromptRegistry::from_dir_or_default(dir)?;
        let pack = Pack::open(dir)?;
        let admit = admit_pack(&config, pooling.clone(), &pack, AdmitOptions::text_only())?;

        let tok_path = dir.join("tokenizer.json");
        let tokenizer = if tok_path.exists() {
            Some(Eg2Tokenizer::from_file(&tok_path)?)
        } else {
            None
        };

        let pool = ScratchPool::fine();
        let ops = Ops::new(Arc::clone(&backend), pool)?;
        let pipes = PipeCache::new(Arc::clone(&backend));

        let tc = &config.text_config;
        let quant = config.quantization.is_some();
        let sp = admit.stripped_model_prefix;

        let upload_norm = |name: &str| -> Result<View<B>> {
            upload_tensor(&*backend, &pack, require_id(&pack, name, sp)?)
        };

        let embed_tokens = DeviceLinear::load(
            &*backend,
            &pack,
            "language_model.embed_tokens",
            tc.vocab_size,
            tc.hidden_size,
            quant,
            sp,
        )?;
        let per_layer_projection_norm =
            upload_norm("language_model.ple.per_layer_projection_norm.weight")?;
        let final_norm = upload_norm("language_model.norm.weight")?;

        let norm_elem = final_norm.elem;
        let embed_param_elem = embed_tokens
            .as_q8()
            .map(|w| w.scales.elem)
            .unwrap_or(Elem::BF16);

        // Decide up front whether to pack active linears for the fast fused Q8G64 path.
        let use_fast = quant
            && tc.hidden_size.is_multiple_of(512)
            && tc.hidden_size_per_layer_input.is_multiple_of(512)
            && tc.intermediate_size.is_multiple_of(512)
            && per_layer_projection_norm.elem == norm_elem
            && embed_tokens.as_q8().is_some_and(|w| {
                w.scales.elem == embed_param_elem && w.biases.elem == embed_param_elem
            })
            && (0..tc.num_hidden_layers as usize).all(|i| tc.layer_q_dim(i).is_multiple_of(512));

        let per_layer_model_projection = DeviceLinear::load_packed_or_plain(
            &*backend,
            &pack,
            &[(
                "language_model.ple.per_layer_model_projection",
                tc.num_hidden_layers * tc.hidden_size_per_layer_input,
            )],
            tc.hidden_size,
            quant,
            use_fast,
            sp,
        )?;
        let embedding_projection = DeviceLinear::load_packed_or_plain(
            &*backend,
            &pack,
            &[("language_model.embedding_projection", tc.embedding_dim)],
            tc.hidden_size,
            quant,
            use_fast,
            sp,
        )?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
        for i in 0..tc.num_hidden_layers as usize {
            let base = format!("language_model.layers.{i}");
            let q_dim = tc.layer_q_dim(i);
            let kv_dim = tc.layer_kv_dim(i);
            let h = tc.hidden_size;
            let inter = tc.intermediate_size;
            let ple_d = tc.hidden_size_per_layer_input;

            let q_prefix = format!("{base}.self_attn.q_proj");
            let k_prefix = format!("{base}.self_attn.k_proj");
            let v_prefix = format!("{base}.self_attn.v_proj");
            let o_prefix = format!("{base}.self_attn.o_proj");
            let gate_prefix = format!("{base}.mlp.gate_proj");
            let up_prefix = format!("{base}.mlp.up_proj");
            let down_prefix = format!("{base}.mlp.down_proj");
            let ple_g_prefix = format!("{base}.ple_block.per_layer_input_gate");
            let ple_p_prefix = format!("{base}.ple_block.per_layer_projection");

            layers.push(DeviceLayer {
                input_layernorm: upload_norm(&format!("{base}.input_layernorm.weight"))?,
                post_attention_layernorm: upload_norm(&format!(
                    "{base}.post_attention_layernorm.weight"
                ))?,
                pre_feedforward_layernorm: upload_norm(&format!(
                    "{base}.pre_feedforward_layernorm.weight"
                ))?,
                post_feedforward_layernorm: upload_norm(&format!(
                    "{base}.post_feedforward_layernorm.weight"
                ))?,
                layer_scalar: read_scalar_f32(
                    &pack,
                    require_id(&pack, &format!("{base}.layer_scalar"), sp)?,
                )?,
                qkv_proj: DeviceLinear::load_packed_or_plain(
                    &*backend,
                    &pack,
                    &[(&q_prefix, q_dim), (&k_prefix, kv_dim), (&v_prefix, kv_dim)],
                    h,
                    quant,
                    use_fast,
                    sp,
                )?,
                o_proj: DeviceLinear::load_packed_or_plain(
                    &*backend,
                    &pack,
                    &[(&o_prefix, h)],
                    q_dim,
                    quant,
                    use_fast,
                    sp,
                )?,
                q_norm: upload_norm(&format!("{base}.self_attn.q_norm.weight"))?,
                k_norm: upload_norm(&format!("{base}.self_attn.k_norm.weight"))?,
                gate_up_proj: DeviceLinear::load_packed_or_plain(
                    &*backend,
                    &pack,
                    &[(&gate_prefix, inter), (&up_prefix, inter)],
                    h,
                    quant,
                    use_fast,
                    sp,
                )?,
                down_proj: DeviceLinear::load_packed_or_plain(
                    &*backend,
                    &pack,
                    &[(&down_prefix, h)],
                    inter,
                    quant,
                    use_fast,
                    sp,
                )?,
                per_layer_input_gate: DeviceLinear::load_packed_or_plain(
                    &*backend,
                    &pack,
                    &[(&ple_g_prefix, ple_d)],
                    h,
                    quant,
                    use_fast,
                    sp,
                )?,
                per_layer_projection: DeviceLinear::load_packed_or_plain(
                    &*backend,
                    &pack,
                    &[(&ple_p_prefix, h)],
                    ple_d,
                    quant,
                    use_fast,
                    sp,
                )?,
                post_per_layer_input_norm: upload_norm(&format!(
                    "{base}.ple_block.post_per_layer_input_norm.weight"
                ))?,
            });
        }

        // Release mapped pages from host page cache once all weights are on Metal.
        pack.release_pages();

        let fast_pipes = if use_fast
            && layers.iter().all(|l| {
                l.input_layernorm.elem == norm_elem
                    && l.post_attention_layernorm.elem == norm_elem
                    && l.pre_feedforward_layernorm.elem == norm_elem
                    && l.post_feedforward_layernorm.elem == norm_elem
                    && l.q_norm.elem == norm_elem
                    && l.k_norm.elem == norm_elem
                    && l.post_per_layer_input_norm.elem == norm_elem
            }) {
            Some(FastPipes::compile(
                &*backend,
                tc,
                embed_param_elem,
                norm_elem,
            )?)
        } else {
            None
        };

        let max_seq_len = (tc.max_position_embeddings as usize).min(DEFAULT_MAX_SEQ_LEN);

        Ok(EmbeddingGemma2Engine {
            backend,
            ops,
            pipes,
            fast_pipes,
            fast_scratch: Mutex::new(None),
            config,
            pooling,
            prompts,
            tokenizer,
            admit,
            max_seq_len,
            embed_tokens,
            per_layer_model_projection,
            per_layer_projection_norm,
            layers,
            final_norm,
            embedding_projection,
        })
    }

    pub fn config(&self) -> &Eg2Config {
        &self.config
    }

    pub fn text_config(&self) -> &TextConfig {
        &self.config.text_config
    }

    pub fn pooling_config(&self) -> Option<&PoolingConfig> {
        self.pooling.as_ref()
    }

    pub fn prompts(&self) -> &PromptRegistry {
        &self.prompts
    }

    pub fn admit_report(&self) -> &AdmitReport {
        &self.admit
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    /// Default full embedding dimension (`768` on EmbeddingGemma 2).
    pub fn embedding_dim(&self) -> usize {
        self.config.text_config.embedding_dim as usize
    }

    /// Tokenizes texts using the loaded `tokenizer.json` (adding `<bos>` and `<eos>` via the
    /// tokenizer's template post-processor, truncating to `max_seq_len`).
    pub fn tokenize(&self, texts: &[&str]) -> Result<Vec<Vec<u32>>> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            Eg2Error::Tokenizer("tokenizer.json was not found in pack dir".into())
        })?;
        let eos = self.config.text_config.eos_token_id;
        let mut out = Vec::with_capacity(texts.len());
        for &text in texts {
            let mut ids = tok.encode_ids(text, true)?;
            if ids.len() > self.max_seq_len {
                let ended_with_eos = ids.last().copied() == Some(eos);
                ids.truncate(self.max_seq_len);
                if ended_with_eos && let Some(last) = ids.last_mut() {
                    *last = eos;
                }
            }
            if ids.is_empty() {
                ids.push(self.config.text_config.bos_token_id);
                ids.push(eos);
            }
            out.push(ids);
        }
        Ok(out)
    }

    /// Computes Matryoshka-truncated, FP32 L2-normalized embeddings for a batch of token ID
    /// sequences. Each inner slice is an unpadded token sequence (`[bos, ..., eos]`).
    pub fn embed_tokens(&self, batch_ids: &[Vec<u32>], dims: usize) -> Result<Vec<Vec<f32>>> {
        let emb_dim = self.embedding_dim();
        validate_matryoshka_dims(dims, emb_dim)?;
        if batch_ids.is_empty() {
            return Ok(Vec::new());
        }
        let pooled = self.forward_pooled(batch_ids)?;
        matryoshka_l2_normalize(&pooled, batch_ids.len(), emb_dim, dims)
    }

    /// Tokenizes `texts` and computes Matryoshka-truncated, FP32 L2-normalized embeddings.
    pub fn embed_texts(&self, texts: &[&str], dims: usize) -> Result<Vec<Vec<f32>>> {
        let emb_dim = self.embedding_dim();
        validate_matryoshka_dims(dims, emb_dim)?;
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let batch_ids = self.tokenize(texts)?;
        self.embed_tokens(&batch_ids, dims)
    }

    /// Runs the full 24-layer Metal forward pass + `norm` + `embedding_projection` + FP32
    /// mask-aware mean pooling, returning the raw pre-L2 `[batch * embedding_dim]` F32 buffer.
    pub fn forward_pooled(&self, batch_ids: &[Vec<u32>]) -> Result<Vec<f32>> {
        if let Some(fp) = &self.fast_pipes {
            return self.forward_pooled_fast(batch_ids, fp);
        }
        self.forward_pooled_generic(batch_ids)
    }

    /// Fast fused Q8G64 forward pass:
    /// - Stacked `qkv_proj` + fused `eg2_qkv_norm_rope`
    /// - Fused `gate_up_geglu` and `ple_gate_geglu` (`M <= 32`) / `simdgroup_float8x8` GEMM (`M > 32`)
    /// - Precomputed batched `per_layer_model_projection` (`N <= 2048`) + fused scale/norm/transpose
    /// - Fused `norm_resid_scale_norm` & `norm_resid_f16` (FP32 residuals, FP16 linear/attn inputs)
    /// - Pre-compiled lock-free `FastPipes` direct dispatches (~268 dispatches vs 702 baseline).
    fn forward_pooled_fast(&self, batch_ids: &[Vec<u32>], fp: &FastPipes<B>) -> Result<Vec<f32>> {
        let tc = &self.config.text_config;
        let (padded_ids, seq_lens, batch_sz, seq_len) = pad_batch(batch_ids, tc.pad_token_id)?;
        let n = (batch_sz * seq_len) as u32;
        let n64 = u64::from(n);
        let h = tc.hidden_size;
        let ple_d = tc.hidden_size_per_layer_input;
        let inter = tc.intermediate_size;
        let emb_dim = tc.embedding_dim;
        let num_layers = tc.num_hidden_layers;
        let max_q = tc.max_q_dim();
        let max_kv = tc.max_kv_dim();
        let max_qkv = (0..num_layers as usize)
            .map(|i| tc.layer_q_dim(i) + 2 * tc.layer_kv_dim(i))
            .max()
            .unwrap_or(0);
        let wide_f32_cols = max_qkv.max(2 * inter).max(emb_dim).max(ple_d);
        let wide_f16_cols = max_q.max(inter).max(ple_d);
        let eps = tc.rms_norm_eps;
        let embed_scale = ops::cpu::round(Elem::BF16, (h as f32).sqrt());
        let ple_scale = (h as f32).powf(-0.5);
        let precompute_ple = n <= 2048;

        // Reuse a single pre-allocated scratch arena for short requests (n <= 32) to skip 13
        // ScratchPool mutex locks & buffer lease parks per call; falls back seamlessly if contended.
        let mut scratch_guard = if n <= FastScratch::<B>::MAX_N {
            self.fast_scratch.try_lock().ok()
        } else {
            None
        };
        if let Some(ref mut slot) = scratch_guard
            && slot.is_none()
        {
            **slot = Some(FastScratch::alloc(&*self.backend, tc)?);
        }

        let mut cmd = self.backend.begin();

        let (
            ids_view,
            seq_lens_view,
            inputs_embeds_f16,
            mut x_curr,
            mut x_next,
            h_f16,
            h_f32,
            wide_f32,
            wide_f16_a,
            wide_f16_b,
            k_f16,
            v_f16,
            ple_all_f16,
            pooled_view,
            ple_raw_fixed,
        ) = if let Some(fs) = scratch_guard.as_ref().and_then(|g| g.as_ref()) {
            (
                fs.ids.slice(0, n64),
                fs.seq_lens.slice(0, batch_sz as u64),
                fs.inputs_embeds_f16.slice(0, n64 * u64::from(h)),
                fs.x_curr.slice(0, n64 * u64::from(h)),
                fs.x_next.slice(0, n64 * u64::from(h)),
                fs.h_f16.slice(0, n64 * u64::from(h)),
                fs.h_f32.slice(0, n64 * u64::from(h)),
                fs.wide_f32.slice(0, n64 * u64::from(wide_f32_cols)),
                fs.wide_f16_a.slice(0, n64 * u64::from(wide_f16_cols)),
                fs.wide_f16_b.slice(0, n64 * u64::from(max_q)),
                fs.k_f16.slice(0, n64 * u64::from(max_kv)),
                fs.v_f16.slice(0, n64 * u64::from(max_kv)),
                fs.ple_all_f16
                    .slice(0, u64::from(num_layers) * n64 * u64::from(ple_d)),
                fs.pooled_view
                    .slice(0, batch_sz as u64 * u64::from(emb_dim)),
                Some(
                    fs.ple_raw
                        .slice(0, n64 * u64::from(num_layers) * u64::from(ple_d)),
                ),
            )
        } else {
            (
                self.ops.scratch(&mut cmd, Elem::U32, n64)?,
                self.ops.scratch(&mut cmd, Elem::U32, batch_sz as u64)?,
                self.ops.scratch(&mut cmd, Elem::F16, n64 * u64::from(h))?,
                self.ops.scratch(&mut cmd, Elem::F32, n64 * u64::from(h))?,
                self.ops.scratch(&mut cmd, Elem::F32, n64 * u64::from(h))?,
                self.ops.scratch(&mut cmd, Elem::F16, n64 * u64::from(h))?,
                self.ops.scratch(&mut cmd, Elem::F32, n64 * u64::from(h))?,
                self.ops
                    .scratch(&mut cmd, Elem::F32, n64 * u64::from(wide_f32_cols))?,
                self.ops
                    .scratch(&mut cmd, Elem::F16, n64 * u64::from(wide_f16_cols))?,
                self.ops
                    .scratch(&mut cmd, Elem::F16, n64 * u64::from(max_q))?,
                self.ops
                    .scratch(&mut cmd, Elem::F16, n64 * u64::from(max_kv))?,
                self.ops
                    .scratch(&mut cmd, Elem::F16, n64 * u64::from(max_kv))?,
                if precompute_ple {
                    self.ops.scratch(
                        &mut cmd,
                        Elem::F16,
                        u64::from(num_layers) * n64 * u64::from(ple_d),
                    )?
                } else {
                    self.ops
                        .scratch(&mut cmd, Elem::F16, n64 * u64::from(ple_d))?
                },
                self.ops
                    .scratch(&mut cmd, Elem::F32, batch_sz as u64 * u64::from(emb_dim))?,
                None,
            )
        };
        self.backend.write(
            &ids_view.buf,
            ids_view.offset,
            &host::u32_bytes(&padded_ids),
        )?;
        self.backend.write(
            &seq_lens_view.buf,
            seq_lens_view.offset,
            &host::u32_bytes(&seq_lens),
        )?;

        let launch_plain =
            |cmd: &mut B::Batch, w: &PackedQ8Weight<B>, x: &View<B>, y: &View<B>| -> Result<()> {
                if n <= 32 {
                    let (bi, nsg) = FastPipes::<B>::small_bucket(n);
                    let tg = nsg * 32;
                    let (pipe, outs_per_tg) = if w.out_features >= 2048 {
                        (&fp.q8_small_plain_l4[bi], 8u32)
                    } else {
                        (&fp.q8_small_plain_l16[bi], 2u32)
                    };
                    let gx = w.out_features.div_ceil(outs_per_tg) * tg;
                    let gy = n.div_ceil(nsg * FastPipes::<B>::SMALL_RPSG);
                    self.backend.dispatch(
                        cmd,
                        &Launch {
                            pipeline: pipe,
                            inputs: &[
                                Arg::Buf(&w.weight),
                                Arg::Buf(&w.sb),
                                Arg::Buf(x),
                                Arg::scalar_u32(n),
                                Arg::scalar_u32(w.out_features),
                                Arg::scalar_u32(w.in_features),
                            ],
                            outputs: &[y],
                            grid: [gx, gy, 1],
                            group: [tg, 1, 1],
                        },
                    )?;
                } else {
                    let gx = w.out_features.div_ceil(32) * 128;
                    let gy = n.div_ceil(32);
                    self.backend.dispatch(
                        cmd,
                        &Launch {
                            pipeline: &fp.q8_gemm,
                            inputs: &[
                                Arg::Buf(&w.weight),
                                Arg::Buf(&w.sb),
                                Arg::Buf(x),
                                Arg::scalar_u32(n),
                                Arg::scalar_u32(w.out_features),
                                Arg::scalar_u32(w.in_features),
                            ],
                            outputs: &[y],
                            grid: [gx, gy, 1],
                            group: [128, 1, 1],
                        },
                    )?;
                }
                Ok(())
            };

        // 1. Fused embed_q8_g64 + embed_scale + layer 0 input_layernorm (128 threads/row).
        let emb_q8 = self.embed_tokens.as_q8().expect("fast path requires Q8G64");
        self.backend.dispatch(
            &mut cmd,
            &Launch {
                pipeline: &fp.embed_scaled_ln0,
                inputs: &[
                    Arg::Buf(&emb_q8.weight),
                    Arg::Buf(&emb_q8.scales),
                    Arg::Buf(&emb_q8.biases),
                    Arg::Buf(&ids_view),
                    Arg::Buf(&self.layers[0].input_layernorm),
                    Arg::scalar_u32(emb_q8.out_features),
                    Arg::scalar_u32(h),
                    Arg::scalar_u32(n),
                    Arg::scalar_f32(embed_scale),
                    Arg::scalar_f32(eps),
                ],
                outputs: &[&inputs_embeds_f16, &x_curr, &h_f16],
                grid: [n * 128, 1, 1],
                group: [128, 1, 1],
            },
        )?;

        // 2. Precompute all 24 PLE projections in 2 dispatches when N <= 2048.
        let ple_proj_w = self
            .per_layer_model_projection
            .as_packed()
            .expect("fast path requires Q8Packed");
        let ple_raw_opt = if precompute_ple {
            let ple_raw = match ple_raw_fixed {
                Some(v) => v,
                None => self.ops.scratch(
                    &mut cmd,
                    Elem::F32,
                    n64 * u64::from(num_layers) * u64::from(ple_d),
                )?,
            };
            launch_plain(&mut cmd, ple_proj_w, &inputs_embeds_f16, &ple_raw)?;
            Some(ple_raw)
        } else {
            None
        };

        // 3. 24 fused bidirectional Gemma 4 + PLE encoder layers.
        for (i, layer) in self.layers.iter().enumerate() {
            let nq = tc.num_attention_heads;
            let nkv = tc.layer_num_kv_heads(i);
            let hd = tc.layer_head_dim(i);
            let q_dim = tc.layer_q_dim(i);
            let kv_dim = tc.layer_kv_dim(i);
            let qkv_dim = q_dim + 2 * kv_dim;

            // (a) Self-attention: stacked qkv_proj -> fused qkv_norm_rope -> bidir_attn -> o_proj
            //     -> fused post_attn_ln + resid + pre_ff_ln.
            let qkv_out = wide_f32.slice(0, n64 * u64::from(qkv_dim));
            let q_rot = wide_f16_a.slice(0, n64 * u64::from(q_dim));
            let k_rot = k_f16.slice(0, n64 * u64::from(kv_dim));
            let v_norm = v_f16.slice(0, n64 * u64::from(kv_dim));
            let attn_out = wide_f16_b.slice(0, n64 * u64::from(q_dim));

            // On layer 0, qkv_proj runs CONCURRENTLY with per_layer_model_projection (zero overlap)!
            launch_plain(
                &mut cmd,
                layer.qkv_proj.as_packed().expect("Q8Packed"),
                &h_f16,
                &qkv_out,
            )?;

            self.backend.dispatch(
                &mut cmd,
                &Launch {
                    pipeline: &fp.qkv_norm_rope,
                    inputs: &[
                        Arg::Buf(&qkv_out),
                        Arg::Buf(&layer.q_norm),
                        Arg::Buf(&layer.k_norm),
                        Arg::Buf(&fp.layer_inv_freq[i]),
                        Arg::scalar_u32(seq_len as u32),
                        Arg::scalar_u32(nq),
                        Arg::scalar_u32(nkv),
                        Arg::scalar_u32(hd),
                        Arg::scalar_u32(n),
                        Arg::scalar_f32(eps),
                    ],
                    outputs: &[&q_rot, &k_rot, &v_norm],
                    grid: [(nq + 2 * nkv) * 128, n, 1],
                    group: [128, 1, 1],
                },
            )?;
            let win = tc.layer_window(i);
            let use_short_attn = seq_len <= 64
                && win.is_none_or(|w| (w as usize) >= seq_len)
                && (hd == 256 || hd == 512);
            if use_short_attn {
                let attn_pipe = if hd == 256 {
                    &fp.bidir_attn_short_256
                } else {
                    &fp.bidir_attn_short_512
                };
                self.backend.dispatch(
                    &mut cmd,
                    &Launch {
                        pipeline: attn_pipe,
                        inputs: &[
                            Arg::Buf(&q_rot),
                            Arg::Buf(&k_rot),
                            Arg::Buf(&v_norm),
                            Arg::Buf(&seq_lens_view),
                            Arg::scalar_u32(seq_len as u32),
                            Arg::scalar_u32(nq),
                            Arg::scalar_u32(nkv),
                        ],
                        outputs: &[&attn_out],
                        grid: [(seq_len as u32) * 32, nq, batch_sz as u32],
                        group: [32, 1, 1],
                    },
                )?;
            } else {
                let attn_params = BidirAttnParams {
                    batch: batch_sz as u32,
                    seq_len: seq_len as u32,
                    num_q_heads: nq,
                    num_kv_heads: nkv,
                    head_dim: hd,
                    scale: 1.0,
                    window: win,
                };
                self.ops.bidir_attn(
                    &mut cmd,
                    &q_rot,
                    &k_rot,
                    &v_norm,
                    &seq_lens_view,
                    &attn_params,
                    &attn_out,
                )?;
            }

            launch_plain(
                &mut cmd,
                layer.o_proj.as_packed().expect("Q8Packed"),
                &attn_out,
                &h_f32,
            )?;
            self.backend.dispatch(
                &mut cmd,
                &Launch {
                    pipeline: &fp.norm_resid_scale_norm,
                    inputs: &[
                        Arg::Buf(&h_f32),
                        Arg::Buf(&x_curr),
                        Arg::Buf(&layer.post_attention_layernorm),
                        Arg::Buf(&layer.pre_feedforward_layernorm),
                        Arg::scalar_u32(h),
                        Arg::scalar_u32(n),
                        Arg::scalar_f32(1.0f32),
                        Arg::scalar_f32(eps),
                    ],
                    outputs: &[&x_next, &h_f16],
                    grid: [n * 128, 1, 1],
                    group: [128, 1, 1],
                },
            )?;
            std::mem::swap(&mut x_curr, &mut x_next);

            // (b) GeGLU MLP: fused gate_up_geglu -> down_proj -> fused post_ff_ln + resid -> F16.
            let m_act = wide_f16_a.slice(0, n64 * u64::from(inter));
            let gu_w = layer.gate_up_proj.as_packed().expect("Q8Packed");
            if n <= 32 {
                let (bi, nsg) = FastPipes::<B>::small_bucket(n);
                let tg = nsg * 32;
                let gx = inter.div_ceil(8) * tg;
                let gy = n.div_ceil(nsg * FastPipes::<B>::SMALL_RPSG);
                self.backend.dispatch(
                    &mut cmd,
                    &Launch {
                        pipeline: &fp.q8_small_geglu[bi],
                        inputs: &[
                            Arg::Buf(&gu_w.weight),
                            Arg::Buf(&gu_w.sb),
                            Arg::Buf(&h_f16),
                            Arg::scalar_u32(n),
                            Arg::scalar_u32(inter),
                            Arg::scalar_u32(gu_w.in_features),
                        ],
                        outputs: &[&m_act],
                        grid: [gx, gy, 1],
                        group: [tg, 1, 1],
                    },
                )?;
            } else {
                let gu_out = wide_f32.slice(0, n64 * u64::from(2 * inter));
                launch_plain(&mut cmd, gu_w, &h_f16, &gu_out)?;
                self.backend.dispatch(
                    &mut cmd,
                    &Launch {
                        pipeline: &fp.geglu_split,
                        inputs: &[
                            Arg::Buf(&gu_out),
                            Arg::scalar_u32(inter),
                            Arg::scalar_u32(n),
                        ],
                        outputs: &[&m_act],
                        grid: [inter, n, 1],
                        group: [256, 1, 1],
                    },
                )?;
            }

            launch_plain(
                &mut cmd,
                layer.down_proj.as_packed().expect("Q8Packed"),
                &m_act,
                &h_f32,
            )?;
            self.backend.dispatch(
                &mut cmd,
                &Launch {
                    pipeline: &fp.norm_resid_f16,
                    inputs: &[
                        Arg::Buf(&h_f32),
                        Arg::Buf(&x_curr),
                        Arg::Buf(&layer.post_feedforward_layernorm),
                        Arg::scalar_u32(h),
                        Arg::scalar_u32(n),
                        Arg::scalar_f32(eps),
                    ],
                    outputs: &[&x_next, &h_f16],
                    grid: [n * 128, 1, 1],
                    group: [128, 1, 1],
                },
            )?;
            std::mem::swap(&mut x_curr, &mut x_next);

            // (c) PLE block: fused ple_gate * ple_i -> ple_proj -> fused post_ple_ln + resid
            //     + layer_scalar + next layer's input_layernorm (or final_norm on layer 23).
            if i == 0
                && let Some(ple_raw) = &ple_raw_opt
            {
                // Deferred until right before layer-0 ple_gate so per_layer_model_projection
                // overlaps with all of layer-0's attention + MLP!
                self.backend.dispatch(
                    &mut cmd,
                    &Launch {
                        pipeline: &fp.ple_scale_norm_transpose,
                        inputs: &[
                            Arg::Buf(ple_raw),
                            Arg::Buf(&self.per_layer_projection_norm),
                            Arg::scalar_u32(n),
                            Arg::scalar_u32(num_layers),
                            Arg::scalar_u32(ple_d),
                            Arg::scalar_f32(ple_scale),
                            Arg::scalar_f32(eps),
                        ],
                        outputs: &[&ple_all_f16],
                        grid: [n * 128, num_layers, 1],
                        group: [128, 1, 1],
                    },
                )?;
            }
            let ple_i = if precompute_ple {
                ple_all_f16.slice((i as u64) * n64 * u64::from(ple_d), n64 * u64::from(ple_d))
            } else {
                let wpr = u64::from(ple_proj_w.in_features / 4);
                let gpr = u64::from(ple_proj_w.in_features / ops::Q8_G64_GROUP_SIZE);
                let rs = u64::from((i as u32) * ple_d);
                let rc = u64::from(ple_d);
                let sliced = PackedQ8Weight {
                    weight: ple_proj_w.weight.slice(rs * wpr, rc * wpr),
                    sb: ple_proj_w.sb.slice(rs * gpr * 2, rc * gpr * 2),
                    out_features: ple_d,
                    in_features: ple_proj_w.in_features,
                };
                let ple_raw_i = wide_f32.slice(0, n64 * u64::from(ple_d));
                launch_plain(&mut cmd, &sliced, &inputs_embeds_f16, &ple_raw_i)?;
                self.backend.dispatch(
                    &mut cmd,
                    &Launch {
                        pipeline: &fp.ple_scale_norm_transpose,
                        inputs: &[
                            Arg::Buf(&ple_raw_i),
                            Arg::Buf(&self.per_layer_projection_norm),
                            Arg::scalar_u32(n),
                            Arg::scalar_u32(1),
                            Arg::scalar_u32(ple_d),
                            Arg::scalar_f32(ple_scale),
                            Arg::scalar_f32(eps),
                        ],
                        outputs: &[&ple_all_f16],
                        grid: [n * 128, 1, 1],
                        group: [128, 1, 1],
                    },
                )?;
                ple_all_f16.clone()
            };

            let next_ln_w = if i + 1 < self.layers.len() {
                &self.layers[i + 1].input_layernorm
            } else {
                &self.final_norm
            };
            let pg_w = layer.per_layer_input_gate.as_packed().expect("Q8Packed");
            let pp_w = layer.per_layer_projection.as_packed().expect("Q8Packed");
            let ple_act = wide_f16_a.slice(0, n64 * u64::from(ple_d));
            if n <= 32 {
                let (bi, nsg) = FastPipes::<B>::small_bucket(n);
                let tg = nsg * 32;
                let gx = ple_d.div_ceil(2) * tg;
                let gy = n.div_ceil(nsg * FastPipes::<B>::SMALL_RPSG);
                self.backend.dispatch(
                    &mut cmd,
                    &Launch {
                        pipeline: &fp.q8_small_ple_geglu[bi],
                        inputs: &[
                            Arg::Buf(&pg_w.weight),
                            Arg::Buf(&pg_w.sb),
                            Arg::Buf(&h_f16),
                            Arg::Buf(&ple_i),
                            Arg::scalar_u32(n),
                            Arg::scalar_u32(ple_d),
                            Arg::scalar_u32(pg_w.in_features),
                        ],
                        outputs: &[&ple_act],
                        grid: [gx, gy, 1],
                        group: [tg, 1, 1],
                    },
                )?;
            } else {
                let ple_gate_f32 = wide_f32.slice(0, n64 * u64::from(ple_d));
                launch_plain(&mut cmd, pg_w, &h_f16, &ple_gate_f32)?;
                self.dispatch_geglu_tanh(&mut cmd, &ple_gate_f32, &ple_i, &ple_act)?;
            }

            launch_plain(&mut cmd, pp_w, &ple_act, &h_f32)?;
            self.backend.dispatch(
                &mut cmd,
                &Launch {
                    pipeline: &fp.norm_resid_scale_norm,
                    inputs: &[
                        Arg::Buf(&h_f32),
                        Arg::Buf(&x_curr),
                        Arg::Buf(&layer.post_per_layer_input_norm),
                        Arg::Buf(next_ln_w),
                        Arg::scalar_u32(h),
                        Arg::scalar_u32(n),
                        Arg::scalar_f32(layer.layer_scalar),
                        Arg::scalar_f32(eps),
                    ],
                    outputs: &[&x_next, &h_f16],
                    grid: [n * 128, 1, 1],
                    group: [128, 1, 1],
                },
            )?;
            std::mem::swap(&mut x_curr, &mut x_next);
        }

        // 4. embedding_projection (h_f16 already holds final_norm(x_curr)!) -> mask_mean_pool.
        let proj_view = wide_f32.slice(0, n64 * u64::from(emb_dim));
        launch_plain(
            &mut cmd,
            self.embedding_projection.as_packed().expect("Q8Packed"),
            &h_f16,
            &proj_view,
        )?;
        self.backend.dispatch(
            &mut cmd,
            &Launch {
                pipeline: &fp.mask_mean_pool,
                inputs: &[
                    Arg::Buf(&proj_view),
                    Arg::Buf(&seq_lens_view),
                    Arg::scalar_u32(seq_len as u32),
                    Arg::scalar_u32(emb_dim),
                    Arg::scalar_u32(batch_sz as u32),
                ],
                outputs: &[&pooled_view],
                grid: [emb_dim, batch_sz as u32, 1],
                group: [256, 1, 1],
            },
        )?;

        let ticket = self.backend.commit(cmd);
        self.backend.wait(ticket)?;

        let mut raw = vec![0u8; batch_sz * emb_dim as usize * 4];
        self.backend
            .read(&pooled_view.buf, pooled_view.offset, &mut raw)?;
        Ok(host::decode_f32(Elem::F32, &raw))
    }

    fn forward_pooled_generic(&self, batch_ids: &[Vec<u32>]) -> Result<Vec<f32>> {
        let tc = &self.config.text_config;
        let (padded_ids, seq_lens, batch_sz, seq_len) = pad_batch(batch_ids, tc.pad_token_id)?;
        let n = (batch_sz * seq_len) as u32;
        let n64 = u64::from(n);
        let h = tc.hidden_size;
        let ple_d = tc.hidden_size_per_layer_input;
        let inter = tc.intermediate_size;
        let emb_dim = tc.embedding_dim;
        let wide = tc.max_q_dim().max(inter).max(emb_dim).max(ple_d);
        let max_kv = tc.max_kv_dim();
        let eps = tc.rms_norm_eps;
        let act = Elem::F32;

        let mut cmd = self.backend.begin();

        // Lease all scratch buffers once for the entire 24-layer pass (zero churn, zero aliasing).
        let ids_view = self.ops.scratch(&mut cmd, Elem::U32, n64)?;
        let seq_lens_view = self.ops.scratch(&mut cmd, Elem::U32, batch_sz as u64)?;
        self.backend.write(
            &ids_view.buf,
            ids_view.offset,
            &host::u32_bytes(&padded_ids),
        )?;
        self.backend.write(
            &seq_lens_view.buf,
            seq_lens_view.offset,
            &host::u32_bytes(&seq_lens),
        )?;

        let inputs_embeds = self.ops.scratch(&mut cmd, act, n64 * u64::from(h))?;
        let mut x_curr = self.ops.scratch(&mut cmd, act, n64 * u64::from(h))?;
        let mut x_next = self.ops.scratch(&mut cmd, act, n64 * u64::from(h))?;
        let h_a = self.ops.scratch(&mut cmd, act, n64 * u64::from(h))?;
        let h_b = self.ops.scratch(&mut cmd, act, n64 * u64::from(h))?;
        let wide_a = self.ops.scratch(&mut cmd, act, n64 * u64::from(wide))?;
        let wide_b = self.ops.scratch(&mut cmd, act, n64 * u64::from(wide))?;
        let kv_a = self.ops.scratch(&mut cmd, act, n64 * u64::from(max_kv))?;
        let kv_b = self.ops.scratch(&mut cmd, act, n64 * u64::from(max_kv))?;
        let kv_extra = if max_kv > h {
            Some(self.ops.scratch(&mut cmd, act, n64 * u64::from(max_kv))?)
        } else {
            None
        };
        let pooled_view =
            self.ops
                .scratch(&mut cmd, Elem::F32, batch_sz as u64 * u64::from(emb_dim))?;

        // 1. Token embeddings * bf16(sqrt(hidden_size)).
        let embed_scale = ops::cpu::round(Elem::BF16, (h as f32).sqrt());
        let ple_scale = (h as f32).powf(-0.5);
        self.embed_tokens
            .embed(&self.ops, &mut cmd, &ids_view, &h_a)?;
        self.ops
            .scale(&mut cmd, &h_a, embed_scale, &inputs_embeds)?;
        self.ops.copy(&mut cmd, &inputs_embeds, &x_curr)?;

        // 2. 24 bidirectional Gemma 4 + PLE encoder layers.
        for (i, layer) in self.layers.iter().enumerate() {
            let nq = tc.num_attention_heads;
            let nkv = tc.layer_num_kv_heads(i);
            let hd = tc.layer_head_dim(i);
            let q_dim = tc.layer_q_dim(i);
            let kv_dim = tc.layer_kv_dim(i);
            let theta = tc.layer_rope_theta(i);

            let q_a = wide_a.slice(0, n64 * u64::from(q_dim));
            let q_b = wide_b.slice(0, n64 * u64::from(q_dim));
            let k_a = kv_a.slice(0, n64 * u64::from(kv_dim));
            let k_b = kv_b.slice(0, n64 * u64::from(kv_dim));
            let v_out = match &kv_extra {
                Some(buf) => buf.slice(0, n64 * u64::from(kv_dim)),
                None => h_b.slice(0, n64 * u64::from(kv_dim)),
            };

            // (a) Self-attention residual
            self.ops.rms_norm(
                &mut cmd,
                &x_curr,
                n,
                h,
                Some(&layer.input_layernorm),
                eps,
                &h_a,
            )?;

            layer
                .qkv_proj
                .forward_row_slice(&self.ops, &mut cmd, 0, q_dim, &h_a, n, &q_a)?;
            self.ops
                .rms_norm(&mut cmd, &q_a, n * nq, hd, Some(&layer.q_norm), eps, &q_b)?;
            self.dispatch_rope_half(&mut cmd, &q_b, seq_len as u32, nq, hd, n, theta, &q_a)?;

            layer
                .qkv_proj
                .forward_row_slice(&self.ops, &mut cmd, q_dim, kv_dim, &h_a, n, &k_a)?;
            self.ops
                .rms_norm(&mut cmd, &k_a, n * nkv, hd, Some(&layer.k_norm), eps, &k_b)?;
            self.dispatch_rope_half(&mut cmd, &k_b, seq_len as u32, nkv, hd, n, theta, &k_a)?;

            layer.qkv_proj.forward_row_slice(
                &self.ops,
                &mut cmd,
                q_dim + kv_dim,
                kv_dim,
                &h_a,
                n,
                &k_b,
            )?;
            // Parameterless v_norm (RMSNormNoScale)
            self.ops
                .rms_norm(&mut cmd, &k_b, n * nkv, hd, None, eps, &v_out)?;

            let attn_params = BidirAttnParams {
                batch: batch_sz as u32,
                seq_len: seq_len as u32,
                num_q_heads: nq,
                num_kv_heads: nkv,
                head_dim: hd,
                scale: 1.0,
                window: tc.layer_window(i),
            };
            self.ops.bidir_attn(
                &mut cmd,
                &q_a,
                &k_a,
                &v_out,
                &seq_lens_view,
                &attn_params,
                &q_b,
            )?;

            layer.o_proj.forward(&self.ops, &mut cmd, &q_b, n, &h_a)?;
            self.ops.rms_norm(
                &mut cmd,
                &h_a,
                n,
                h,
                Some(&layer.post_attention_layernorm),
                eps,
                &h_b,
            )?;
            self.ops.add(&mut cmd, &x_curr, &h_b, &x_next)?;
            std::mem::swap(&mut x_curr, &mut x_next);

            // (b) GeGLU MLP residual
            let m_a = wide_a.slice(0, n64 * u64::from(inter));
            let m_b = wide_b.slice(0, n64 * u64::from(inter));
            self.ops.rms_norm(
                &mut cmd,
                &x_curr,
                n,
                h,
                Some(&layer.pre_feedforward_layernorm),
                eps,
                &h_a,
            )?;
            layer
                .gate_up_proj
                .forward_row_slice(&self.ops, &mut cmd, 0, inter, &h_a, n, &m_a)?;
            layer
                .gate_up_proj
                .forward_row_slice(&self.ops, &mut cmd, inter, inter, &h_a, n, &m_b)?;
            self.dispatch_geglu_tanh(&mut cmd, &m_a, &m_b, &m_a)?;
            layer
                .down_proj
                .forward(&self.ops, &mut cmd, &m_a, n, &h_a)?;
            self.ops.rms_norm(
                &mut cmd,
                &h_a,
                n,
                h,
                Some(&layer.post_feedforward_layernorm),
                eps,
                &h_b,
            )?;
            self.ops.add(&mut cmd, &x_curr, &h_b, &x_next)?;
            std::mem::swap(&mut x_curr, &mut x_next);

            // (c) PLE block residual (on-the-fly row slice of per_layer_model_projection,
            // reusing wide_a/wide_b which are dead here).
            let ple_a = wide_a.slice(0, n64 * u64::from(ple_d));
            let ple_b = wide_b.slice(0, n64 * u64::from(ple_d));
            self.per_layer_model_projection.forward_row_slice(
                &self.ops,
                &mut cmd,
                (i as u32) * ple_d,
                ple_d,
                &inputs_embeds,
                n,
                &ple_a,
            )?;
            self.ops.scale(&mut cmd, &ple_a, ple_scale, &ple_b)?;
            self.ops.rms_norm(
                &mut cmd,
                &ple_b,
                n,
                ple_d,
                Some(&self.per_layer_projection_norm),
                eps,
                &ple_a,
            )?;
            layer
                .per_layer_input_gate
                .forward(&self.ops, &mut cmd, &x_curr, n, &ple_b)?;
            self.dispatch_geglu_tanh(&mut cmd, &ple_b, &ple_a, &ple_b)?;
            layer
                .per_layer_projection
                .forward(&self.ops, &mut cmd, &ple_b, n, &h_a)?;
            self.ops.rms_norm(
                &mut cmd,
                &h_a,
                n,
                h,
                Some(&layer.post_per_layer_input_norm),
                eps,
                &h_b,
            )?;
            self.ops.add(&mut cmd, &x_curr, &h_b, &x_next)?;
            std::mem::swap(&mut x_curr, &mut x_next);

            // (d) Per-layer scalar at the very end of the layer
            self.ops
                .scale(&mut cmd, &x_curr, layer.layer_scalar, &x_next)?;
            std::mem::swap(&mut x_curr, &mut x_next);
        }

        // 3. Final norm -> embedding_projection (512 -> 768) -> FP32 mask-aware mean pooling.
        self.ops
            .rms_norm(&mut cmd, &x_curr, n, h, Some(&self.final_norm), eps, &h_a)?;
        let proj_view = wide_a.slice(0, n64 * u64::from(emb_dim));
        self.embedding_projection
            .forward(&self.ops, &mut cmd, &h_a, n, &proj_view)?;
        self.dispatch_mask_mean_pool(
            &mut cmd,
            &proj_view,
            &seq_lens_view,
            seq_len as u32,
            emb_dim,
            batch_sz as u32,
            &pooled_view,
        )?;

        let ticket = self.backend.commit(cmd);
        self.backend.wait(ticket)?;

        let mut raw = vec![0u8; batch_sz * emb_dim as usize * 4];
        self.backend
            .read(&pooled_view.buf, pooled_view.offset, &mut raw)?;
        Ok(host::decode_f32(Elem::F32, &raw))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_rope_half(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        total_rows: u32,
        rope_theta: f32,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipes.pipe(
            "eg2_rope_half",
            None,
            rope_half_def,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (x.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
        )?;
        self.pipes.launch(
            batch,
            "eg2_rope_half",
            &p,
            &[
                Arg::Buf(x),
                Arg::scalar_u32(seq_len),
                Arg::scalar_u32(num_heads),
                Arg::scalar_u32(head_dim),
                Arg::scalar_u32(total_rows),
                Arg::scalar_f32(rope_theta),
            ],
            &[out],
            [head_dim / 2, num_heads, total_rows],
            [256, 1, 1],
        )?;
        Ok(())
    }

    fn dispatch_geglu_tanh(
        &self,
        batch: &mut B::Batch,
        gate: &View<B>,
        up: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        let n = gate.len as u32;
        let p = self.pipes.pipe(
            "eg2_geglu_tanh",
            None,
            geglu_tanh_def,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[(gate.elem, false), (up.elem, false), (Elem::U32, true)],
            &[out.elem],
        )?;
        self.pipes.launch(
            batch,
            "eg2_geglu_tanh",
            &p,
            &[Arg::Buf(gate), Arg::Buf(up), Arg::scalar_u32(n)],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_mask_mean_pool(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        seq_lens: &View<B>,
        seq_len: u32,
        dim: u32,
        batch_sz: u32,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipes.pipe(
            "eg2_mask_mean_pool",
            None,
            mask_mean_pool_def,
            &[],
            &[
                (x.elem, false),
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            "eg2_mask_mean_pool",
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(seq_lens),
                Arg::scalar_u32(seq_len),
                Arg::scalar_u32(dim),
                Arg::scalar_u32(batch_sz),
            ],
            &[out],
            [dim, batch_sz, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }
}

/// Right-pads variable-length token ID sequences to `max_len` with `pad_id`, returning
/// `(flat_ids, seq_lens, batch, max_len)`.
pub(crate) fn pad_batch(
    batch_ids: &[Vec<u32>],
    pad_id: u32,
) -> Result<(Vec<u32>, Vec<u32>, usize, usize)> {
    if batch_ids.is_empty() {
        return Err(Eg2Error::InvalidInput("empty token batch".into()));
    }
    let mut max_len = 0usize;
    let mut seq_lens = Vec::with_capacity(batch_ids.len());
    for (idx, seq) in batch_ids.iter().enumerate() {
        if seq.is_empty() {
            return Err(Eg2Error::InvalidInput(format!(
                "sequence {idx} in batch is empty"
            )));
        }
        max_len = max_len.max(seq.len());
        seq_lens.push(seq.len() as u32);
    }
    let batch = batch_ids.len();
    let mut padded = vec![pad_id; batch * max_len];
    for (b, seq) in batch_ids.iter().enumerate() {
        padded[b * max_len..b * max_len + seq.len()].copy_from_slice(seq);
    }
    Ok((padded, seq_lens, batch, max_len))
}
