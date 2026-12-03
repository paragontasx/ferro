//! Clean-room native Metal LiveKit Turn Detector (`livekit/turn-detector` v0.4.1-intl,
//! `Qwen2ForCausalLM` pruned FFN: 24L, H=896, inter=1216, 14Q/2KV, head_dim=64, V=151936).
//!
//! Architecture & execution:
//! - Loads `config.json`, `languages.json`, `tokenizer.json`, and weights from
//!   `onnx/model_q8.onnx` (symmetric per-tensor INT8 linear weights + asymmetric UINT8 CPU
//!   embeddings) or `model.safetensors`.
//! - Keeps `embed_tokens` (`UINT8 [V, H]`) on CPU so only `L` rows are dequantized per call
//!   (saving `~136 MiB` VRAM).
//! - Runs all 24 causal Qwen2 layers + last-token-only final RMSNorm + `lm_head` + 2-pass FP32
//!   `Softmax(logits)[eos_token_id]` in **one single Metal command buffer** with 4-byte readback.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use gpu_rt::{
    Arg, Backend, BufKind, Elem, KernelDef, Lang, PipeCache, ScratchPool, TemplateValue, View,
};
use ops::{Ops, PlainWeight};
use safetensors_mmap::{Dtype, Pack};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::error::{EarError, Result};
use crate::onnx_proto::{OnnxDataType, OnnxGraph};

/// Default LiveKit EOT maximum sequence length (left-truncated).
pub const LIVEKIT_MAX_TOKENS: usize = 512;
/// Default English EOT probability threshold from `languages.json`.
pub const LIVEKIT_DEFAULT_EN_THRESHOLD: f32 = 0.011;
/// Default `<|im_end|>` EOS token ID for Qwen2.5 ChatML.
pub const LIVEKIT_EOS_TOKEN_ID: u32 = 151_645;

const METAL_PAGE_ROUND: u64 = 16 << 10;
const LIVEKIT_SCRATCH_BYTES: u64 = 16 << 20;
const EOS_PROB_CHUNKS: u32 = 256;

struct Kdef {
    name: &'static str,
    header: &'static str,
    body: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
}

impl Kdef {
    fn def(&self) -> KernelDef {
        KernelDef {
            name: self.name,
            lang: Lang::Msl,
            header: self.header.to_string(),
            body: self.body.to_string(),
            inputs: self.inputs.to_vec(),
            outputs: self.outputs.to_vec(),
        }
    }
}

const QWEN2_I8_LINEAR_KERNEL: Kdef = Kdef {
    name: "ear_lk_qwen2_i8_linear",
    header: "",
    body: include_str!("../msl/qwen2_i8_linear.metal"),
    inputs: &[
        "weight",
        "x",
        "bias",
        "res",
        "scale",
        "rows",
        "out_features",
        "in_features",
    ],
    outputs: &["y"],
};

const QWEN2_ROPE_KERNEL: Kdef = Kdef {
    name: "ear_lk_qwen2_rope",
    header: "",
    body: include_str!("../msl/qwen2_rope.metal"),
    inputs: &[
        "x",
        "cos_tab",
        "sin_tab",
        "seq_len",
        "num_heads",
        "head_dim",
    ],
    outputs: &["out"],
};

const QWEN2_CAUSAL_ATTN_KERNEL: Kdef = Kdef {
    name: "ear_lk_qwen2_causal_attn",
    header: "",
    body: include_str!("../msl/qwen2_causal_attn.metal"),
    inputs: &[
        "q",
        "k",
        "v",
        "seq_len",
        "num_q_heads",
        "num_kv_heads",
        "scale",
    ],
    outputs: &["out"],
};

const QWEN2_SWIGLU_KERNEL: Kdef = Kdef {
    name: "ear_lk_qwen2_swiglu",
    header: "",
    body: include_str!("../msl/qwen2_swiglu.metal"),
    inputs: &["gate", "up", "n"],
    outputs: &["out"],
};

const QWEN2_EOS_PROB_P1_KERNEL: Kdef = Kdef {
    name: "ear_lk_qwen2_eos_prob_p1",
    header: "",
    body: include_str!("../msl/qwen2_eos_prob.metal"),
    inputs: &["logits", "vocab_size", "num_chunks"],
    outputs: &["partial_max", "partial_sum"],
};

const QWEN2_EOS_PROB_P2_KERNEL: Kdef = Kdef {
    name: "ear_lk_qwen2_eos_prob_p2",
    header: "#define EOS_PROB_PASS2 1\n",
    body: include_str!("../msl/qwen2_eos_prob.metal"),
    inputs: &[
        "logits",
        "partial_max",
        "partial_sum",
        "eos_id",
        "num_chunks",
    ],
    outputs: &["out"],
};

const QWEN2_BIAS_RES_KERNEL: Kdef = Kdef {
    name: "ear_lk_bias_res",
    header: "",
    body: include_str!("../msl/bias_act.metal"),
    inputs: &["x", "bias", "res", "d", "n"],
    outputs: &["out"],
};

/// One conversation message passed to the LiveKit Turn Detector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnMessage {
    pub role: String,
    pub content: String,
}

impl TurnMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        TurnMessage {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// End-of-turn prediction returned by [`LiveKitTurnDetector`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveKitPrediction {
    pub probability: f32,
    pub threshold: f32,
    pub is_complete: bool,
    pub token_count: usize,
    pub elapsed_ms: f64,
}

/// Parsed Qwen2 model configuration for LiveKit Turn Detector.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveKitConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub max_tokens: usize,
}

/// Header-only admission report for a LiveKit Turn Detector snapshot directory.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveKitAdmitReport {
    pub config: LiveKitConfig,
    pub weight_format: String,
    pub default_en_threshold: f32,
    pub languages_count: usize,
    pub cpu_embed_bytes: u64,
    pub gpu_raw_weight_bytes: u64,
}

/// Memory bill for LiveKit Turn Detector (CPU embeddings + GPU device buffers + scratch).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveKitBill {
    pub cpu_embed_bytes: u64,
    pub gpu_raw_weight_bytes: u64,
    pub gpu_weight_bytes: u64,
    pub gpu_scratch_bytes: u64,
    pub gpu_total_bytes: u64,
}

#[derive(Deserialize)]
struct RawQwen2Config {
    model_type: Option<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    vocab_size: usize,
    eos_token_id: Option<u32>,
    rms_norm_eps: Option<f32>,
    rope_theta: Option<f64>,
}

#[derive(Deserialize)]
struct RawLanguageEntry {
    threshold: f32,
}

/// Formats conversation messages into LiveKit's exact Qwen2.5 ChatML prompt for EOT prediction:
///
/// 1. Concatenates `<|im_start|>{role}\n{content}<|im_end|>\n` for every message.
/// 2. Strips the trailing `<|im_end|>` (via `rfind`) and everything after it so the prompt ends
///    immediately after the last utterance without a closing `<|im_end|>\n`.
pub fn format_chatml_for_eot(messages: &[TurnMessage]) -> String {
    let mut text = String::new();
    for m in messages {
        text.push_str("<|im_start|>");
        text.push_str(&m.role);
        text.push('\n');
        text.push_str(&m.content);
        text.push_str("<|im_end|>\n");
    }
    if let Some(ix) = text.rfind("<|im_end|>") {
        text.truncate(ix);
    }
    text
}

fn read_livekit_config(dir: &Path) -> Result<LiveKitConfig> {
    let cfg_path = dir.join("config.json");
    let text = std::fs::read_to_string(&cfg_path).map_err(|e| EarError::io(&cfg_path, e))?;
    let raw: RawQwen2Config = serde_json::from_str(&text).map_err(|e| EarError::ConfigJson {
        path: cfg_path.clone(),
        message: e.to_string(),
    })?;
    if let Some(mt) = &raw.model_type
        && mt != "qwen2"
    {
        return Err(EarError::Admit(format!(
            "LiveKit config.json model_type is `{mt}`, expected `qwen2`"
        )));
    }
    if raw.hidden_size == 0
        || raw.intermediate_size == 0
        || raw.num_hidden_layers == 0
        || raw.num_attention_heads == 0
        || raw.num_key_value_heads == 0
        || raw.vocab_size == 0
    {
        return Err(EarError::Admit(
            "LiveKit config.json contains zero dimension".into(),
        ));
    }
    if !raw.hidden_size.is_multiple_of(raw.num_attention_heads) {
        return Err(EarError::Admit(format!(
            "hidden_size {} not divisible by num_attention_heads {}",
            raw.hidden_size, raw.num_attention_heads
        )));
    }
    if !raw
        .num_attention_heads
        .is_multiple_of(raw.num_key_value_heads)
    {
        return Err(EarError::Admit(format!(
            "num_attention_heads {} not divisible by num_key_value_heads {}",
            raw.num_attention_heads, raw.num_key_value_heads
        )));
    }
    if !raw.hidden_size.is_multiple_of(4) || !raw.intermediate_size.is_multiple_of(4) {
        return Err(EarError::Admit(format!(
            "hidden_size {} and intermediate_size {} must be multiples of 4",
            raw.hidden_size, raw.intermediate_size
        )));
    }
    let head_dim = raw.hidden_size / raw.num_attention_heads;
    if !head_dim.is_multiple_of(2) {
        return Err(EarError::Admit(format!(
            "head_dim {head_dim} must be even for RoPE"
        )));
    }
    let eos_token_id = raw.eos_token_id.unwrap_or(LIVEKIT_EOS_TOKEN_ID);
    if (eos_token_id as usize) >= raw.vocab_size {
        return Err(EarError::Admit(format!(
            "eos_token_id {eos_token_id} >= vocab_size {}",
            raw.vocab_size
        )));
    }
    Ok(LiveKitConfig {
        hidden_size: raw.hidden_size,
        intermediate_size: raw.intermediate_size,
        num_hidden_layers: raw.num_hidden_layers,
        num_attention_heads: raw.num_attention_heads,
        num_key_value_heads: raw.num_key_value_heads,
        head_dim,
        vocab_size: raw.vocab_size,
        eos_token_id,
        rms_norm_eps: raw.rms_norm_eps.unwrap_or(1e-6),
        rope_theta: raw.rope_theta.unwrap_or(1_000_000.0),
        max_tokens: LIVEKIT_MAX_TOKENS,
    })
}

fn read_languages_map(dir: &Path) -> Result<HashMap<String, f32>> {
    let lang_path = dir.join("languages.json");
    if !lang_path.is_file() {
        let mut map = HashMap::new();
        map.insert("en".into(), LIVEKIT_DEFAULT_EN_THRESHOLD);
        return Ok(map);
    }
    let text = std::fs::read_to_string(&lang_path).map_err(|e| EarError::io(&lang_path, e))?;
    let raw: HashMap<String, RawLanguageEntry> =
        serde_json::from_str(&text).map_err(|e| EarError::ConfigJson {
            path: lang_path.clone(),
            message: e.to_string(),
        })?;
    let mut out = HashMap::with_capacity(raw.len());
    for (k, v) in raw {
        if !v.threshold.is_finite() || !(0.0..=1.0).contains(&v.threshold) {
            return Err(EarError::Admit(format!(
                "languages.json threshold for `{k}` out of [0, 1]: {}",
                v.threshold
            )));
        }
        out.insert(k.to_ascii_lowercase(), v.threshold);
    }
    Ok(out)
}

enum LiveKitWeightSource {
    Onnx(PathBuf),
    Safetensors(PathBuf),
}

fn resolve_livekit_weight_source(dir: &Path) -> Result<LiveKitWeightSource> {
    let onnx_q8 = dir.join("onnx").join("model_q8.onnx");
    if onnx_q8.is_file() {
        return Ok(LiveKitWeightSource::Onnx(onnx_q8));
    }
    let onnx_root = dir.join("model_q8.onnx");
    if onnx_root.is_file() {
        return Ok(LiveKitWeightSource::Onnx(onnx_root));
    }
    if dir.join("model.safetensors").is_file() || dir.join("model.safetensors.index.json").is_file()
    {
        return Ok(LiveKitWeightSource::Safetensors(dir.to_path_buf()));
    }
    Err(EarError::Admit(format!(
        "LiveKit Turn Detector directory `{}` missing `onnx/model_q8.onnx` and `model.safetensors`",
        dir.display()
    )))
}

fn matmul_int_weight_name<'a>(graph: &'a OnnxGraph<'a>, node_name: &str) -> Result<&'a str> {
    let node = graph.require_node(node_name)?;
    if node.op_type != "MatMulInteger" {
        return Err(EarError::Admit(format!(
            "ONNX node `{node_name}` has op_type `{}`, expected `MatMulInteger`",
            node.op_type
        )));
    }
    node.inputs.get(1).map(String::as_str).ok_or_else(|| {
        EarError::Admit(format!(
            "ONNX MatMulInteger node `{node_name}` missing input[1]"
        ))
    })
}

fn matmul_scale_and_check_zp(graph: &OnnxGraph<'_>, q_name: &str) -> Result<f32> {
    let stem = q_name.strip_suffix("_quantized").ok_or_else(|| {
        EarError::Admit(format!(
            "ONNX quantized weight `{q_name}` does not end with `_quantized`"
        ))
    })?;
    let sc = graph
        .require_initializer(&format!("{stem}_scale"))?
        .scalar_f32()?;
    if let Some(zp_t) = graph.initializer(&format!("{stem}_zero_point")) {
        let zp = zp_t.scalar_i32()?;
        if zp != 0 {
            return Err(EarError::Admit(format!(
                "ONNX weight `{q_name}` has non-zero zero_point {zp} (expected symmetric INT8 zp=0)"
            )));
        }
    }
    Ok(sc)
}

/// Validates a LiveKit Turn Detector directory (`config.json`, `languages.json`, `tokenizer.json`,
/// and `onnx/model_q8.onnx` or `model.safetensors`).
pub fn admit_livekit_eot(dir: &Path) -> Result<LiveKitAdmitReport> {
    let cfg = read_livekit_config(dir)?;
    let langs = read_languages_map(dir)?;
    let tok_path = dir.join("tokenizer.json");
    if !tok_path.is_file() {
        return Err(EarError::Admit(format!(
            "missing tokenizer.json at {}",
            tok_path.display()
        )));
    }
    let default_en_threshold = langs
        .get("en")
        .copied()
        .unwrap_or(LIVEKIT_DEFAULT_EN_THRESHOLD);

    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let v = cfg.vocab_size;

    match resolve_livekit_weight_source(dir)? {
        LiveKitWeightSource::Onnx(onnx_path) => {
            let bytes = std::fs::read(&onnx_path).map_err(|e| EarError::io(&onnx_path, e))?;
            let graph = OnnxGraph::parse(&bytes)?;

            // Check embed_tokens (UINT8 [V, H]).
            let emb = graph.require_initializer("model.model.embed_tokens.weight_quantized")?;
            if emb.data_type != OnnxDataType::U8 || emb.dims != [v as i64, h as i64] {
                return Err(EarError::Admit(format!(
                    "embed_tokens expected U8 [{v}, {h}], got {:?} {:?}",
                    emb.data_type, emb.dims
                )));
            }
            let _ = graph
                .require_initializer("model.model.embed_tokens.weight_scale")?
                .scalar_f32()?;
            let _ = graph
                .require_initializer("model.model.embed_tokens.weight_zero_point")?
                .scalar_i32()?;

            let mut gpu_raw = 0u64;
            let check_mm = |node_name: &str, in_d: usize, out_d: usize| -> Result<u64> {
                let w_name = matmul_int_weight_name(&graph, node_name)?;
                let t = graph.require_initializer(w_name)?;
                if t.data_type != OnnxDataType::I8 || t.dims != [in_d as i64, out_d as i64] {
                    return Err(EarError::Admit(format!(
                        "{node_name} weight `{w_name}` expected I8 [{in_d}, {out_d}], got {:?} {:?}",
                        t.data_type, t.dims
                    )));
                }
                let _ = matmul_scale_and_check_zp(&graph, w_name)?;
                Ok((in_d * out_d) as u64)
            };

            for i in 0..cfg.num_hidden_layers {
                gpu_raw += check_mm(
                    &format!("/model/model/layers.{i}/self_attn/q_proj/MatMul_quant"),
                    h,
                    h,
                )?;
                gpu_raw += check_mm(
                    &format!("/model/model/layers.{i}/self_attn/k_proj/MatMul_quant"),
                    h,
                    kv_dim,
                )?;
                gpu_raw += check_mm(
                    &format!("/model/model/layers.{i}/self_attn/v_proj/MatMul_quant"),
                    h,
                    kv_dim,
                )?;
                gpu_raw += check_mm(
                    &format!("/model/model/layers.{i}/self_attn/o_proj/MatMul_quant"),
                    h,
                    h,
                )?;
                gpu_raw += check_mm(
                    &format!("/model/model/layers.{i}/mlp/gate_proj/MatMul_quant"),
                    h,
                    inter,
                )?;
                gpu_raw += check_mm(
                    &format!("/model/model/layers.{i}/mlp/up_proj/MatMul_quant"),
                    h,
                    inter,
                )?;
                gpu_raw += check_mm(
                    &format!("/model/model/layers.{i}/mlp/down_proj/MatMul_quant"),
                    inter,
                    h,
                )?;
                for (name, len) in [
                    (format!("model.model.layers.{i}.input_layernorm.weight"), h),
                    (
                        format!("model.model.layers.{i}.post_attention_layernorm.weight"),
                        h,
                    ),
                    (format!("model.model.layers.{i}.self_attn.q_proj.bias"), h),
                    (
                        format!("model.model.layers.{i}.self_attn.k_proj.bias"),
                        kv_dim,
                    ),
                    (
                        format!("model.model.layers.{i}.self_attn.v_proj.bias"),
                        kv_dim,
                    ),
                ] {
                    let t = graph.require_initializer(&name)?;
                    if t.dims != [len as i64] {
                        return Err(EarError::Admit(format!(
                            "tensor `{name}` expected shape [{len}], got {:?}",
                            t.dims
                        )));
                    }
                    gpu_raw += (len * 4) as u64;
                }
            }

            let norm = graph.require_initializer("model.model.norm.weight")?;
            if norm.dims != [h as i64] {
                return Err(EarError::Admit(format!(
                    "model.model.norm.weight expected [{h}], got {:?}",
                    norm.dims
                )));
            }
            gpu_raw += (h * 4) as u64;
            gpu_raw += check_mm("/model/lm_head/MatMul_quant", h, v)?;

            Ok(LiveKitAdmitReport {
                config: cfg,
                weight_format: "onnx_q8".into(),
                default_en_threshold,
                languages_count: langs.len(),
                cpu_embed_bytes: (v * h) as u64,
                gpu_raw_weight_bytes: gpu_raw,
            })
        }
        LiveKitWeightSource::Safetensors(st_dir) => {
            let pack = Pack::open(&st_dir)?;
            let mut gpu_raw = 0u64;
            let mut cpu_embed = 0u64;
            for id in pack.ids() {
                let ent = pack.entry(id);
                if ent.name == "model.embed_tokens.weight" {
                    cpu_embed = ent.len();
                } else {
                    gpu_raw += ent.len();
                }
            }
            if cpu_embed == 0 {
                return Err(EarError::Admit(
                    "safetensors missing `model.embed_tokens.weight`".into(),
                ));
            }
            Ok(LiveKitAdmitReport {
                config: cfg,
                weight_format: "safetensors".into(),
                default_en_threshold,
                languages_count: langs.len(),
                cpu_embed_bytes: cpu_embed,
                gpu_raw_weight_bytes: gpu_raw,
            })
        }
    }
}

/// Computes the LiveKit Turn Detector memory bill (CPU embeddings + Metal GPU weights + scratch).
pub fn bill_livekit_eot(dir: &Path) -> Result<LiveKitBill> {
    let report = admit_livekit_eot(dir)?;
    let cfg = &report.config;
    let h = cfg.hidden_size as u64;
    let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u64;
    let inter = cfg.intermediate_size as u64;
    let v = cfg.vocab_size as u64;
    let elem_bytes = if report.weight_format == "onnx_q8" {
        1u64
    } else {
        4u64
    };
    let round = |n: u64| n.max(4).div_ceil(METAL_PAGE_ROUND) * METAL_PAGE_ROUND;

    let mut gpu_weight_bytes = 0u64;
    for _ in 0..cfg.num_hidden_layers {
        gpu_weight_bytes += round(h * h * elem_bytes); // q
        gpu_weight_bytes += round(h * kv_dim * elem_bytes); // k
        gpu_weight_bytes += round(h * kv_dim * elem_bytes); // v
        gpu_weight_bytes += round(h * h * elem_bytes); // o
        gpu_weight_bytes += round(h * inter * elem_bytes); // gate
        gpu_weight_bytes += round(h * inter * elem_bytes); // up
        gpu_weight_bytes += round(inter * h * elem_bytes); // down
        gpu_weight_bytes += round(h * 4) * 3; // 2 norms + q_bias
        gpu_weight_bytes += round(kv_dim * 4) * 2; // k_bias + v_bias
    }
    gpu_weight_bytes += round(h * 4); // final norm
    gpu_weight_bytes += round(h * v * elem_bytes); // lm_head
    gpu_weight_bytes += round((cfg.max_tokens * (cfg.head_dim / 2) * 4) as u64) * 2; // rope cos/sin

    Ok(LiveKitBill {
        cpu_embed_bytes: report.cpu_embed_bytes,
        gpu_raw_weight_bytes: report.gpu_raw_weight_bytes,
        gpu_weight_bytes,
        gpu_scratch_bytes: LIVEKIT_SCRATCH_BYTES,
        gpu_total_bytes: gpu_weight_bytes + LIVEKIT_SCRATCH_BYTES,
    })
}

/// CPU embedding storage (either asymmetric UINT8 or dense F32).
#[derive(Clone, Debug)]
pub enum CpuEmbeddingTable {
    Uint8 {
        data: Vec<u8>,
        scale: f32,
        zero_point: u8,
        vocab_size: usize,
        hidden_size: usize,
    },
    F32 {
        data: Vec<f32>,
        vocab_size: usize,
        hidden_size: usize,
    },
}

impl CpuEmbeddingTable {
    pub fn embed_ids(&self, ids: &[u32]) -> Result<Vec<f32>> {
        match self {
            CpuEmbeddingTable::Uint8 {
                data,
                scale,
                zero_point,
                vocab_size,
                hidden_size,
            } => {
                let mut out = Vec::with_capacity(ids.len() * hidden_size);
                let zp = f32::from(*zero_point);
                let sc = *scale;
                for &id in ids {
                    let idx = id as usize;
                    if idx >= *vocab_size {
                        return Err(EarError::Shape(format!(
                            "token id {id} >= vocab_size {vocab_size}"
                        )));
                    }
                    let row = &data[idx * hidden_size..(idx + 1) * hidden_size];
                    for &q in row {
                        out.push((f32::from(q) - zp) * sc);
                    }
                }
                Ok(out)
            }
            CpuEmbeddingTable::F32 {
                data,
                vocab_size,
                hidden_size,
            } => {
                let mut out = Vec::with_capacity(ids.len() * hidden_size);
                for &id in ids {
                    let idx = id as usize;
                    if idx >= *vocab_size {
                        return Err(EarError::Shape(format!(
                            "token id {id} >= vocab_size {vocab_size}"
                        )));
                    }
                    out.extend_from_slice(&data[idx * hidden_size..(idx + 1) * hidden_size]);
                }
                Ok(out)
            }
        }
    }
}

/// Symmetric per-tensor INT8 linear weight stored row-major `[out_features, in_features]`
/// (for both CPU twin and GPU upload).
#[derive(Clone, Debug)]
pub struct Int8SymWeightCpu {
    pub data_i8: Vec<i8>,
    pub scale: f32,
    pub out_features: usize,
    pub in_features: usize,
}

impl Int8SymWeightCpu {
    /// Packs `[out_features, in_features]` signed `i8` values into `[out_features, in_features/4]`
    /// little-endian `u32` words for Metal `qwen2_i8_linear`.
    fn pack_u32_bytes(&self) -> Vec<u8> {
        debug_assert!(self.in_features.is_multiple_of(4));
        self.data_i8.iter().map(|&v| v as u8).collect()
    }
}

/// Cache-friendly tiled transpose `[in_dim, out_dim]` -> `[out_dim, in_dim]` of raw `i8` bytes.
fn transpose_i8_blocked(raw: &[u8], in_dim: usize, out_dim: usize) -> Result<Vec<i8>> {
    if raw.len() != in_dim * out_dim {
        return Err(EarError::Shape(format!(
            "transpose_i8_blocked: len {} != {in_dim}x{out_dim}",
            raw.len()
        )));
    }
    let mut dst = vec![0i8; in_dim * out_dim];
    const BLK: usize = 32;
    for r0 in (0..in_dim).step_by(BLK) {
        let r_end = (r0 + BLK).min(in_dim);
        for c0 in (0..out_dim).step_by(BLK) {
            let c_end = (c0 + BLK).min(out_dim);
            for r in r0..r_end {
                let src_row = &raw[r * out_dim..];
                for c in c0..c_end {
                    dst[c * in_dim + r] = src_row[c] as i8;
                }
            }
        }
    }
    Ok(dst)
}

/// One Qwen2 layer's INT8-symmetric weights + F32 norms/biases on CPU (for CPU twin & tests).
#[derive(Clone, Debug)]
pub struct Qwen2LayerWeightsCpu {
    pub input_norm_w: Vec<f32>,
    pub q_w: Int8SymWeightCpu,
    pub q_b: Vec<f32>,
    pub k_w: Int8SymWeightCpu,
    pub k_b: Vec<f32>,
    pub v_w: Int8SymWeightCpu,
    pub v_b: Vec<f32>,
    pub o_w: Int8SymWeightCpu,
    pub post_norm_w: Vec<f32>,
    pub gate_w: Int8SymWeightCpu,
    pub up_w: Int8SymWeightCpu,
    pub down_w: Int8SymWeightCpu,
}

/// Complete Qwen2 weights on CPU (used for synthetic CPU-vs-Metal parity tests).
#[derive(Clone, Debug)]
pub struct LiveKitWeightsCpu {
    pub config: LiveKitConfig,
    pub embed: CpuEmbeddingTable,
    pub layers: Vec<Qwen2LayerWeightsCpu>,
    pub final_norm_w: Vec<f32>,
    pub lm_head_w: Int8SymWeightCpu,
}

fn build_rope_tables(max_seq: usize, head_dim: usize, rope_theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|j| rope_theta.powf(-2.0 * (j as f64) / (head_dim as f64)))
        .collect();
    let mut cos_tab = Vec::with_capacity(max_seq * half);
    let mut sin_tab = Vec::with_capacity(max_seq * half);
    for pos in 0..max_seq {
        for &freq in &inv_freq {
            let ang = (pos as f64) * freq;
            cos_tab.push(ang.cos() as f32);
            sin_tab.push(ang.sin() as f32);
        }
    }
    (cos_tab, sin_tab)
}

fn rms_norm_cpu(x: &[f32], rows: usize, d: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    let inv_d = 1.0_f32 / (d as f32);
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let mut sq = 0.0_f32;
        for &v in xr {
            sq += v * v;
        }
        let inv = 1.0_f32 / (sq * inv_d + eps).sqrt();
        let yr = &mut out[r * d..(r + 1) * d];
        for c in 0..d {
            yr[c] = xr[c] * inv * w[c];
        }
    }
    out
}

fn linear_i8_cpu(
    x: &[f32],
    rows: usize,
    w: &Int8SymWeightCpu,
    bias: Option<&[f32]>,
    res: Option<&[f32]>,
) -> Vec<f32> {
    let k = w.in_features;
    let n = w.out_features;
    let mut out = vec![0.0_f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let yr = &mut out[r * n..(r + 1) * n];
        for o in 0..n {
            let wr = &w.data_i8[o * k..(o + 1) * k];
            let mut acc = 0.0_f32;
            for i in 0..k {
                acc += f32::from(wr[i]) * xr[i];
            }
            let mut v = acc * w.scale;
            if let Some(b) = bias {
                v += b[o];
            }
            if let Some(rs) = res {
                v += rs[r * n + o];
            }
            yr[o] = v;
        }
    }
    out
}

fn apply_rope_cpu(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    cos_tab: &[f32],
    sin_tab: &[f32],
) {
    let half = head_dim / 2;
    for pos in 0..seq_len {
        let c_row = &cos_tab[pos * half..(pos + 1) * half];
        let s_row = &sin_tab[pos * half..(pos + 1) * half];
        for h in 0..num_heads {
            let base = (pos * num_heads + h) * head_dim;
            for j in 0..half {
                let x1 = x[base + j];
                let x2 = x[base + j + half];
                let c = c_row[j];
                let s = s_row[j];
                x[base + j] = x1 * c - x2 * s;
                x[base + j + half] = x2 * c + x1 * s;
            }
        }
    }
}

/// Exact FP32 CPU reference twin of [`LiveKitTurnDetector`] (for synthetic parity tests).
pub struct LiveKitTurnDetectorCpu {
    weights: LiveKitWeightsCpu,
    cos_tab: Vec<f32>,
    sin_tab: Vec<f32>,
}

impl LiveKitTurnDetectorCpu {
    pub fn from_weights(weights: LiveKitWeightsCpu) -> Self {
        let (cos_tab, sin_tab) = build_rope_tables(
            weights.config.max_tokens,
            weights.config.head_dim,
            weights.config.rope_theta,
        );
        LiveKitTurnDetectorCpu {
            weights,
            cos_tab,
            sin_tab,
        }
    }

    /// Runs exact FP32 forward on `token_ids` and returns `P(eos_token_id)` at the last position.
    pub fn forward_token_ids(&self, token_ids: &[u32]) -> Result<f32> {
        if token_ids.is_empty() {
            return Err(EarError::Shape("token_ids must be non-empty".into()));
        }
        let cfg = &self.weights.config;
        let l = token_ids.len();
        if l > cfg.max_tokens {
            return Err(EarError::Shape(format!(
                "token_ids len {l} > max_tokens {}",
                cfg.max_tokens
            )));
        }
        let h = cfg.hidden_size;
        let hq = cfg.num_attention_heads;
        let hkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let gqa = hq / hkv;
        let attn_scale = 1.0_f32 / (hd as f32).sqrt();

        let mut x = self.weights.embed.embed_ids(token_ids)?;
        for layer in &self.weights.layers {
            let xn = rms_norm_cpu(&x, l, h, &layer.input_norm_w, cfg.rms_norm_eps);
            let mut q = linear_i8_cpu(&xn, l, &layer.q_w, Some(&layer.q_b), None);
            let mut k = linear_i8_cpu(&xn, l, &layer.k_w, Some(&layer.k_b), None);
            let v = linear_i8_cpu(&xn, l, &layer.v_w, Some(&layer.v_b), None);

            apply_rope_cpu(&mut q, l, hq, hd, &self.cos_tab, &self.sin_tab);
            apply_rope_cpu(&mut k, l, hkv, hd, &self.cos_tab, &self.sin_tab);

            let mut attn = vec![0.0_f32; l * h];
            for qi in 0..l {
                for qh in 0..hq {
                    let kvh = qh / gqa;
                    let q_vec = &q[(qi * hq + qh) * hd..(qi * hq + qh + 1) * hd];
                    let mut scores = Vec::with_capacity(qi + 1);
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..=qi {
                        let k_vec = &k[(j * hkv + kvh) * hd..(j * hkv + kvh + 1) * hd];
                        let mut dot = 0.0_f32;
                        for d in 0..hd {
                            dot += q_vec[d] * k_vec[d];
                        }
                        let s = dot * attn_scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let mut sum_e = 0.0_f32;
                    let dst = &mut attn[(qi * hq + qh) * hd..(qi * hq + qh + 1) * hd];
                    for (j, &s) in scores.iter().enumerate() {
                        let e = (s - max_s).exp();
                        sum_e += e;
                        let v_vec = &v[(j * hkv + kvh) * hd..(j * hkv + kvh + 1) * hd];
                        for d in 0..hd {
                            dst[d] += e * v_vec[d];
                        }
                    }
                    let inv = 1.0_f32 / sum_e;
                    for v_out in dst.iter_mut() {
                        *v_out *= inv;
                    }
                }
            }

            x = linear_i8_cpu(&attn, l, &layer.o_w, None, Some(&x));

            let xn2 = rms_norm_cpu(&x, l, h, &layer.post_norm_w, cfg.rms_norm_eps);
            let gate = linear_i8_cpu(&xn2, l, &layer.gate_w, None, None);
            let up = linear_i8_cpu(&xn2, l, &layer.up_w, None, None);
            let mut swiglu = Vec::with_capacity(gate.len());
            for (&g, &u) in gate.iter().zip(up.iter()) {
                swiglu.push((g / (1.0 + (-g).exp())) * u);
            }
            x = linear_i8_cpu(&swiglu, l, &layer.down_w, None, Some(&x));
        }

        let last_row = &x[(l - 1) * h..l * h];
        let last_norm = rms_norm_cpu(last_row, 1, h, &self.weights.final_norm_w, cfg.rms_norm_eps);
        let logits = linear_i8_cpu(&last_norm, 1, &self.weights.lm_head_w, None, None);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f32 = logits.iter().map(|&v| (v - max_l).exp()).sum();
        let eos_l = logits[cfg.eos_token_id as usize];
        Ok((eos_l - max_l).exp() / sum_e)
    }
}

enum LinearWeightDevice<B: Backend> {
    Int8Sym {
        packed: View<B>,
        scale: f32,
        out_features: u32,
        in_features: u32,
    },
    Plain(PlainWeight<B>),
}

struct Qwen2LayerDevice<B: Backend> {
    input_norm_w: View<B>,
    q_w: LinearWeightDevice<B>,
    q_b: View<B>,
    k_w: LinearWeightDevice<B>,
    k_b: View<B>,
    v_w: LinearWeightDevice<B>,
    v_b: View<B>,
    o_w: LinearWeightDevice<B>,
    post_norm_w: View<B>,
    gate_w: LinearWeightDevice<B>,
    up_w: LinearWeightDevice<B>,
    down_w: LinearWeightDevice<B>,
}

struct LiveKitDeviceWeights<B: Backend> {
    layers: Vec<Qwen2LayerDevice<B>>,
    final_norm_w: View<B>,
    lm_head_w: LinearWeightDevice<B>,
    rope_cos: View<B>,
    rope_sin: View<B>,
    zero_dummy: View<B>,
}

fn upload_f32<B: Backend>(dev: &B, data: &[f32]) -> Result<View<B>> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let buf = dev.alloc(bytes.len() as u64, BufKind::Weights)?;
    dev.write(&buf, 0, &bytes)?;
    Ok(View::new(buf, Elem::F32, data.len() as u64))
}

fn upload_i8_sym_raw<B: Backend>(
    dev: &B,
    packed_bytes: &[u8],
    scale: f32,
    out_features: usize,
    in_features: usize,
) -> Result<LinearWeightDevice<B>> {
    if !in_features.is_multiple_of(4) || packed_bytes.len() != out_features * in_features {
        return Err(EarError::Shape(format!(
            "upload_i8_sym_raw: invalid {out_features}x{in_features} bytes {}",
            packed_bytes.len()
        )));
    }
    let buf = dev.alloc(packed_bytes.len() as u64, BufKind::Weights)?;
    dev.write(&buf, 0, packed_bytes)?;
    let words = (out_features * (in_features / 4)) as u64;
    Ok(LinearWeightDevice::Int8Sym {
        packed: View::new(buf, Elem::U32, words),
        scale,
        out_features: out_features as u32,
        in_features: in_features as u32,
    })
}

fn upload_plain_f32<B: Backend>(
    dev: &B,
    data: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<LinearWeightDevice<B>> {
    let w = upload_f32(dev, data)?;
    Ok(LinearWeightDevice::Plain(PlainWeight {
        w,
        groups: 1,
        out_features: out_features as u32,
        in_features: in_features as u32,
    }))
}

fn i8_tile(rows: u32) -> (u32, u32) {
    match rows {
        1 => (1, 4),
        2 => (2, 4),
        3 | 4 => (4, 4),
        _ => (8, 4),
    }
}

fn read_pack_f32(pack: &Pack, name: &str) -> Result<Vec<f32>> {
    let id = pack
        .find(name)
        .ok_or_else(|| EarError::Admit(format!("safetensors missing `{name}`")))?;
    let ent = pack.entry(id);
    let bytes = pack.bytes(id);
    match ent.dtype {
        Some(Dtype::F32) => {
            let (chunks, _) = bytes.as_chunks::<4>();
            Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
        }
        Some(Dtype::BF16) => Ok(gpu_rt::elem::host::decode_f32(Elem::BF16, bytes)),
        Some(Dtype::F16) => Ok(gpu_rt::elem::host::decode_f32(Elem::F16, bytes)),
        other => Err(EarError::Admit(format!(
            "safetensors tensor `{name}` unsupported dtype {other:?}"
        ))),
    }
}

/// Native Metal LiveKit Turn Detector (`Qwen2ForCausalLM`).
pub struct LiveKitTurnDetector<B: Backend> {
    device: Arc<B>,
    pool: ScratchPool<B>,
    ops: Ops<B>,
    pipes: PipeCache<B>,
    config: LiveKitConfig,
    languages: HashMap<String, f32>,
    tokenizer: Option<Tokenizer>,
    embed: CpuEmbeddingTable,
    weights: LiveKitDeviceWeights<B>,
}

impl<B: Backend> LiveKitTurnDetector<B> {
    /// Loads the LiveKit Turn Detector (`v0.4.1-intl`) from a Hugging Face snapshot directory
    /// containing `config.json`, `languages.json`, `tokenizer.json`, and `onnx/model_q8.onnx`
    /// (or `model.safetensors`).
    pub fn load(dir: &Path, device: Arc<B>) -> Result<Self> {
        let cfg = read_livekit_config(dir)?;
        let languages = read_languages_map(dir)?;
        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            EarError::Tokenizer(format!("failed to load {}: {e}", tok_path.display()))
        })?;

        let dev = device.as_ref();
        let (embed, layers, final_norm_w, lm_head_w) = match resolve_livekit_weight_source(dir)? {
            LiveKitWeightSource::Onnx(onnx_path) => Self::load_onnx_weights(&onnx_path, &cfg, dev)?,
            LiveKitWeightSource::Safetensors(st_dir) => {
                Self::load_safetensors_weights(&st_dir, &cfg, dev)?
            }
        };

        let (cos_tab, sin_tab) = build_rope_tables(cfg.max_tokens, cfg.head_dim, cfg.rope_theta);
        let rope_cos = upload_f32(dev, &cos_tab)?;
        let rope_sin = upload_f32(dev, &sin_tab)?;
        let zero_dummy = upload_f32(dev, &[0.0_f32; 4])?;

        let pool = ScratchPool::fine();
        let ops = Ops::new(Arc::clone(&device), pool.clone())?;
        let pipes = PipeCache::new(Arc::clone(&device));

        Ok(LiveKitTurnDetector {
            device,
            pool,
            ops,
            pipes,
            config: cfg,
            languages,
            tokenizer: Some(tokenizer),
            embed,
            weights: LiveKitDeviceWeights {
                layers,
                final_norm_w,
                lm_head_w,
                rope_cos,
                rope_sin,
                zero_dummy,
            },
        })
    }

    /// Uploads explicit CPU weights onto `device` (for synthetic CPU-vs-Metal parity tests).
    pub fn from_weights(weights_cpu: &LiveKitWeightsCpu, device: Arc<B>) -> Result<Self> {
        let cfg = weights_cpu.config.clone();
        let dev = device.as_ref();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in &weights_cpu.layers {
            layers.push(Qwen2LayerDevice {
                input_norm_w: upload_f32(dev, &l.input_norm_w)?,
                q_w: upload_i8_sym_raw(
                    dev,
                    &l.q_w.pack_u32_bytes(),
                    l.q_w.scale,
                    l.q_w.out_features,
                    l.q_w.in_features,
                )?,
                q_b: upload_f32(dev, &l.q_b)?,
                k_w: upload_i8_sym_raw(
                    dev,
                    &l.k_w.pack_u32_bytes(),
                    l.k_w.scale,
                    l.k_w.out_features,
                    l.k_w.in_features,
                )?,
                k_b: upload_f32(dev, &l.k_b)?,
                v_w: upload_i8_sym_raw(
                    dev,
                    &l.v_w.pack_u32_bytes(),
                    l.v_w.scale,
                    l.v_w.out_features,
                    l.v_w.in_features,
                )?,
                v_b: upload_f32(dev, &l.v_b)?,
                o_w: upload_i8_sym_raw(
                    dev,
                    &l.o_w.pack_u32_bytes(),
                    l.o_w.scale,
                    l.o_w.out_features,
                    l.o_w.in_features,
                )?,
                post_norm_w: upload_f32(dev, &l.post_norm_w)?,
                gate_w: upload_i8_sym_raw(
                    dev,
                    &l.gate_w.pack_u32_bytes(),
                    l.gate_w.scale,
                    l.gate_w.out_features,
                    l.gate_w.in_features,
                )?,
                up_w: upload_i8_sym_raw(
                    dev,
                    &l.up_w.pack_u32_bytes(),
                    l.up_w.scale,
                    l.up_w.out_features,
                    l.up_w.in_features,
                )?,
                down_w: upload_i8_sym_raw(
                    dev,
                    &l.down_w.pack_u32_bytes(),
                    l.down_w.scale,
                    l.down_w.out_features,
                    l.down_w.in_features,
                )?,
            });
        }
        let final_norm_w = upload_f32(dev, &weights_cpu.final_norm_w)?;
        let lm_head_w = upload_i8_sym_raw(
            dev,
            &weights_cpu.lm_head_w.pack_u32_bytes(),
            weights_cpu.lm_head_w.scale,
            weights_cpu.lm_head_w.out_features,
            weights_cpu.lm_head_w.in_features,
        )?;
        let (cos_tab, sin_tab) = build_rope_tables(cfg.max_tokens, cfg.head_dim, cfg.rope_theta);
        let rope_cos = upload_f32(dev, &cos_tab)?;
        let rope_sin = upload_f32(dev, &sin_tab)?;
        let zero_dummy = upload_f32(dev, &[0.0_f32; 4])?;

        let mut languages = HashMap::new();
        languages.insert("en".into(), LIVEKIT_DEFAULT_EN_THRESHOLD);

        let pool = ScratchPool::fine();
        let ops = Ops::new(Arc::clone(&device), pool.clone())?;
        let pipes = PipeCache::new(Arc::clone(&device));

        Ok(LiveKitTurnDetector {
            device,
            pool,
            ops,
            pipes,
            config: cfg,
            languages,
            tokenizer: None,
            embed: weights_cpu.embed.clone(),
            weights: LiveKitDeviceWeights {
                layers,
                final_norm_w,
                lm_head_w,
                rope_cos,
                rope_sin,
                zero_dummy,
            },
        })
    }

    #[allow(clippy::type_complexity)]
    fn load_onnx_weights(
        onnx_path: &Path,
        cfg: &LiveKitConfig,
        dev: &B,
    ) -> Result<(
        CpuEmbeddingTable,
        Vec<Qwen2LayerDevice<B>>,
        View<B>,
        LinearWeightDevice<B>,
    )> {
        let bytes = std::fs::read(onnx_path).map_err(|e| EarError::io(onnx_path, e))?;
        let graph = OnnxGraph::parse(&bytes)?;

        let emb_t = graph.require_initializer("model.model.embed_tokens.weight_quantized")?;
        let emb_raw = emb_t.to_u8_vec()?;
        let emb_scale = graph
            .require_initializer("model.model.embed_tokens.weight_scale")?
            .scalar_f32()?;
        let emb_zp = graph
            .require_initializer("model.model.embed_tokens.weight_zero_point")?
            .scalar_i32()?;
        let emb_zp_u8 = u8::try_from(emb_zp).map_err(|_| {
            EarError::Admit(format!("embed_tokens zero_point {emb_zp} out of u8 range"))
        })?;
        let embed = CpuEmbeddingTable::Uint8 {
            data: emb_raw,
            scale: emb_scale,
            zero_point: emb_zp_u8,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
        };

        let load_mm = |node_name: &str,
                       in_d: usize,
                       out_d: usize|
         -> Result<LinearWeightDevice<B>> {
            let w_name = matmul_int_weight_name(&graph, node_name)?;
            let t = graph.require_initializer(w_name)?;
            if t.data_type != OnnxDataType::I8 || t.dims != [in_d as i64, out_d as i64] {
                return Err(EarError::Admit(format!(
                    "{node_name} weight `{w_name}` expected I8 [{in_d}, {out_d}], got {:?} {:?}",
                    t.data_type, t.dims
                )));
            }
            let scale = matmul_scale_and_check_zp(&graph, w_name)?;
            let raw = t.raw_bytes_exact()?;
            let tr = transpose_i8_blocked(raw, in_d, out_d)?;
            let packed: Vec<u8> = tr.into_iter().map(|v| v as u8).collect();
            upload_i8_sym_raw(dev, &packed, scale, out_d, in_d)
        };

        let load_f32 = |name: &str| -> Result<View<B>> {
            let v = graph.require_initializer(name)?.to_f32_vec()?;
            upload_f32(dev, &v)
        };

        let h = cfg.hidden_size;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);

        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen2LayerDevice {
                input_norm_w: load_f32(&format!("model.model.layers.{i}.input_layernorm.weight"))?,
                q_w: load_mm(
                    &format!("/model/model/layers.{i}/self_attn/q_proj/MatMul_quant"),
                    h,
                    h,
                )?,
                q_b: load_f32(&format!("model.model.layers.{i}.self_attn.q_proj.bias"))?,
                k_w: load_mm(
                    &format!("/model/model/layers.{i}/self_attn/k_proj/MatMul_quant"),
                    h,
                    kv_dim,
                )?,
                k_b: load_f32(&format!("model.model.layers.{i}.self_attn.k_proj.bias"))?,
                v_w: load_mm(
                    &format!("/model/model/layers.{i}/self_attn/v_proj/MatMul_quant"),
                    h,
                    kv_dim,
                )?,
                v_b: load_f32(&format!("model.model.layers.{i}.self_attn.v_proj.bias"))?,
                o_w: load_mm(
                    &format!("/model/model/layers.{i}/self_attn/o_proj/MatMul_quant"),
                    h,
                    h,
                )?,
                post_norm_w: load_f32(&format!(
                    "model.model.layers.{i}.post_attention_layernorm.weight"
                ))?,
                gate_w: load_mm(
                    &format!("/model/model/layers.{i}/mlp/gate_proj/MatMul_quant"),
                    h,
                    inter,
                )?,
                up_w: load_mm(
                    &format!("/model/model/layers.{i}/mlp/up_proj/MatMul_quant"),
                    h,
                    inter,
                )?,
                down_w: load_mm(
                    &format!("/model/model/layers.{i}/mlp/down_proj/MatMul_quant"),
                    inter,
                    h,
                )?,
            });
        }

        let final_norm_w = load_f32("model.model.norm.weight")?;
        let lm_head_w = load_mm("/model/lm_head/MatMul_quant", h, cfg.vocab_size)?;

        Ok((embed, layers, final_norm_w, lm_head_w))
    }

    #[allow(clippy::type_complexity)]
    fn load_safetensors_weights(
        dir: &Path,
        cfg: &LiveKitConfig,
        dev: &B,
    ) -> Result<(
        CpuEmbeddingTable,
        Vec<Qwen2LayerDevice<B>>,
        View<B>,
        LinearWeightDevice<B>,
    )> {
        let pack = Pack::open(dir)?;
        let emb_f32 = read_pack_f32(&pack, "model.embed_tokens.weight")?;
        let embed = CpuEmbeddingTable::F32 {
            data: emb_f32.clone(),
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
        };

        let h = cfg.hidden_size;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);

        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(Qwen2LayerDevice {
                input_norm_w: upload_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.input_layernorm.weight"))?,
                )?,
                q_w: upload_plain_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.self_attn.q_proj.weight"))?,
                    h,
                    h,
                )?,
                q_b: upload_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.self_attn.q_proj.bias"))?,
                )?,
                k_w: upload_plain_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.self_attn.k_proj.weight"))?,
                    kv_dim,
                    h,
                )?,
                k_b: upload_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.self_attn.k_proj.bias"))?,
                )?,
                v_w: upload_plain_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.self_attn.v_proj.weight"))?,
                    kv_dim,
                    h,
                )?,
                v_b: upload_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.self_attn.v_proj.bias"))?,
                )?,
                o_w: upload_plain_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.self_attn.o_proj.weight"))?,
                    h,
                    h,
                )?,
                post_norm_w: upload_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.post_attention_layernorm.weight"))?,
                )?,
                gate_w: upload_plain_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.mlp.gate_proj.weight"))?,
                    inter,
                    h,
                )?,
                up_w: upload_plain_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.mlp.up_proj.weight"))?,
                    inter,
                    h,
                )?,
                down_w: upload_plain_f32(
                    dev,
                    &read_pack_f32(&pack, &format!("{p}.mlp.down_proj.weight"))?,
                    h,
                    inter,
                )?,
            });
        }
        let final_norm_w = upload_f32(dev, &read_pack_f32(&pack, "model.norm.weight")?)?;
        let lm_head_f32 = match read_pack_f32(&pack, "lm_head.weight") {
            Ok(w) => w,
            Err(_) => emb_f32, // tie_word_embeddings = true fallback
        };
        let lm_head_w = upload_plain_f32(dev, &lm_head_f32, cfg.vocab_size, h)?;
        Ok((embed, layers, final_norm_w, lm_head_w))
    }

    /// Model configuration.
    pub fn config(&self) -> &LiveKitConfig {
        &self.config
    }

    /// Default English EOT threshold (`0.011` from `languages.json`).
    pub fn default_threshold(&self) -> f32 {
        self.threshold_for_lang("en")
    }

    /// Looks up the per-language completion threshold from `languages.json` (accepts ISO codes
    /// like `"en"`, `"zh"`, or BCP-47 tags like `"en-US"`), falling back to `"en"` (`0.011`).
    pub fn threshold_for_lang(&self, lang: &str) -> f32 {
        let lower = lang.to_ascii_lowercase();
        if let Some(&t) = self.languages.get(&lower) {
            return t;
        }
        if let Some(base) = lower.split(['-', '_']).next()
            && let Some(&t) = self.languages.get(base)
        {
            return t;
        }
        self.languages
            .get("en")
            .copied()
            .unwrap_or(LIVEKIT_DEFAULT_EN_THRESHOLD)
    }

    /// Formats `messages` with ChatML (stripping trailing `<|im_end|>`), tokenizes, and
    /// left-truncates to `max_length = 512` tokens.
    pub fn tokenize_messages(&self, messages: &[TurnMessage]) -> Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| EarError::Tokenizer("detector loaded without tokenizer".into()))?;
        let formatted = format_chatml_for_eot(messages);
        let encoding = tok
            .encode(formatted, false)
            .map_err(|e| EarError::Tokenizer(format!("tokenization failed: {e}")))?;
        let mut ids = encoding.get_ids().to_vec();
        if ids.len() > self.config.max_tokens {
            let drop_n = ids.len() - self.config.max_tokens;
            ids.drain(..drop_n);
        }
        Ok(ids)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear(
        &self,
        batch: &mut B::Batch,
        w: &LinearWeightDevice<B>,
        x: &View<B>,
        rows: u32,
        bias: Option<&View<B>>,
        res: Option<&View<B>>,
        out: &View<B>,
    ) -> Result<()> {
        match w {
            LinearWeightDevice::Int8Sym {
                packed,
                scale,
                out_features,
                in_features,
            } => {
                let (tr, to) = i8_tile(rows);
                let gx = out_features.div_ceil(to) * 32;
                let has_bias = bias.is_some();
                let has_res = res.is_some();
                let bias_v = bias.unwrap_or(&self.weights.zero_dummy);
                let res_v = res.unwrap_or(&self.weights.zero_dummy);
                let pipe = self.pipes.pipe(
                    QWEN2_I8_LINEAR_KERNEL.name,
                    None,
                    || QWEN2_I8_LINEAR_KERNEL.def(),
                    &[
                        ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                        ("HAS_RES", TemplateValue::Bool(has_res)),
                        ("TR", TemplateValue::Int(tr as i32)),
                        ("TO", TemplateValue::Int(to as i32)),
                    ],
                    &[
                        (Elem::U32, false),
                        (Elem::F32, false),
                        (Elem::F32, false),
                        (Elem::F32, false),
                        (Elem::F32, true),
                        (Elem::U32, true),
                        (Elem::U32, true),
                        (Elem::U32, true),
                    ],
                    &[Elem::F32],
                )?;
                self.pipes.launch(
                    batch,
                    QWEN2_I8_LINEAR_KERNEL.name,
                    &pipe,
                    &[
                        Arg::Buf(packed),
                        Arg::Buf(x),
                        Arg::Buf(bias_v),
                        Arg::Buf(res_v),
                        Arg::scalar_f32(*scale),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(*out_features),
                        Arg::scalar_u32(*in_features),
                    ],
                    &[out],
                    [gx, rows.div_ceil(tr), 1],
                    [256, 1, 1],
                )?;
                Ok(())
            }
            LinearWeightDevice::Plain(pw) => {
                if bias.is_none() && res.is_none() {
                    self.ops.matmul(batch, pw, x, rows, out)?;
                    return Ok(());
                }
                let dev = self.device.as_ref();
                let tmp = self.pool.view(
                    dev,
                    batch,
                    Elem::F32,
                    u64::from(rows) * u64::from(pw.out_features),
                )?;
                self.ops.matmul(batch, pw, x, rows, &tmp)?;
                if let Some(b) = bias {
                    let n = tmp.len as u32;
                    let has_res = res.is_some();
                    let res_v = res.unwrap_or(&tmp);
                    let pipe = self.pipes.pipe(
                        QWEN2_BIAS_RES_KERNEL.name,
                        None,
                        || QWEN2_BIAS_RES_KERNEL.def(),
                        &[
                            ("ACT", TemplateValue::Int(0)),
                            ("HAS_RES", TemplateValue::Bool(has_res)),
                        ],
                        &[
                            (Elem::F32, false),
                            (Elem::F32, false),
                            (Elem::F32, false),
                            (Elem::U32, true),
                            (Elem::U32, true),
                        ],
                        &[Elem::F32],
                    )?;
                    self.pipes.launch(
                        batch,
                        QWEN2_BIAS_RES_KERNEL.name,
                        &pipe,
                        &[
                            Arg::Buf(&tmp),
                            Arg::Buf(b),
                            Arg::Buf(res_v),
                            Arg::scalar_u32(pw.out_features),
                            Arg::scalar_u32(n),
                        ],
                        &[out],
                        [n, 1, 1],
                        [256, 1, 1],
                    )?;
                } else if let Some(r) = res {
                    self.ops.add(batch, &tmp, r, out)?;
                }
                Ok(())
            }
        }
    }

    fn launch_rope(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        out: &View<B>,
    ) -> Result<()> {
        let half_d = head_dim / 2;
        let pipe = self.pipes.pipe(
            QWEN2_ROPE_KERNEL.name,
            None,
            || QWEN2_ROPE_KERNEL.def(),
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            QWEN2_ROPE_KERNEL.name,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(&self.weights.rope_cos),
                Arg::Buf(&self.weights.rope_sin),
                Arg::scalar_u32(seq_len),
                Arg::scalar_u32(num_heads),
                Arg::scalar_u32(head_dim),
            ],
            &[out],
            [half_d, num_heads, seq_len],
            [half_d.min(32), 4, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_causal_attn(
        &self,
        batch: &mut B::Batch,
        q: &View<B>,
        k: &View<B>,
        v: &View<B>,
        seq_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        out: &View<B>,
    ) -> Result<()> {
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let pipe = self.pipes.pipe(
            QWEN2_CAUSAL_ATTN_KERNEL.name,
            None,
            || QWEN2_CAUSAL_ATTN_KERNEL.def(),
            &[("HD", TemplateValue::Int(head_dim as i32))],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            QWEN2_CAUSAL_ATTN_KERNEL.name,
            &pipe,
            &[
                Arg::Buf(q),
                Arg::Buf(k),
                Arg::Buf(v),
                Arg::scalar_u32(seq_len),
                Arg::scalar_u32(num_q_heads),
                Arg::scalar_u32(num_kv_heads),
                Arg::scalar_f32(scale),
            ],
            &[out],
            [seq_len * 32, num_q_heads, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    fn launch_swiglu(
        &self,
        batch: &mut B::Batch,
        gate: &View<B>,
        up: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        let n = gate.len as u32;
        let pipe = self.pipes.pipe(
            QWEN2_SWIGLU_KERNEL.name,
            None,
            || QWEN2_SWIGLU_KERNEL.def(),
            &[],
            &[(Elem::F32, false), (Elem::F32, false), (Elem::U32, true)],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            QWEN2_SWIGLU_KERNEL.name,
            &pipe,
            &[Arg::Buf(gate), Arg::Buf(up), Arg::scalar_u32(n)],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    fn launch_eos_prob(
        &self,
        batch: &mut B::Batch,
        logits: &View<B>,
        vocab_size: u32,
        eos_id: u32,
        out_prob: &View<B>,
    ) -> Result<()> {
        let dev = self.device.as_ref();
        let num_chunks = EOS_PROB_CHUNKS.min(vocab_size.div_ceil(256)).max(1);
        let p_max = self
            .pool
            .view(dev, batch, Elem::F32, u64::from(num_chunks))?;
        let p_sum = self
            .pool
            .view(dev, batch, Elem::F32, u64::from(num_chunks))?;

        let pipe1 = self.pipes.pipe(
            QWEN2_EOS_PROB_P1_KERNEL.name,
            None,
            || QWEN2_EOS_PROB_P1_KERNEL.def(),
            &[],
            &[(Elem::F32, false), (Elem::U32, true), (Elem::U32, true)],
            &[Elem::F32, Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            QWEN2_EOS_PROB_P1_KERNEL.name,
            &pipe1,
            &[
                Arg::Buf(logits),
                Arg::scalar_u32(vocab_size),
                Arg::scalar_u32(num_chunks),
            ],
            &[&p_max, &p_sum],
            [num_chunks * 256, 1, 1],
            [256, 1, 1],
        )?;

        let pipe2 = self.pipes.pipe(
            QWEN2_EOS_PROB_P2_KERNEL.name,
            None,
            || QWEN2_EOS_PROB_P2_KERNEL.def(),
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            QWEN2_EOS_PROB_P2_KERNEL.name,
            &pipe2,
            &[
                Arg::Buf(logits),
                Arg::Buf(&p_max),
                Arg::Buf(&p_sum),
                Arg::scalar_u32(eos_id),
                Arg::scalar_u32(num_chunks),
            ],
            &[out_prob],
            [256, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    /// Runs the full 24-layer Qwen2 forward pass + last-token `lm_head` + `P(<|im_end|>)` on
    /// `token_ids` in **one single Metal command buffer**.
    pub fn predict_token_ids(
        &self,
        token_ids: &[u32],
        threshold: f32,
    ) -> Result<LiveKitPrediction> {
        let t0 = Instant::now();
        if token_ids.is_empty() {
            return Err(EarError::Shape("token_ids must be non-empty".into()));
        }
        let cfg = &self.config;
        let ids = if token_ids.len() > cfg.max_tokens {
            &token_ids[token_ids.len() - cfg.max_tokens..]
        } else {
            token_ids
        };
        let seq_len = ids.len() as u32;
        let h = cfg.hidden_size as u32;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u32;
        let inter = cfg.intermediate_size as u32;
        let v = cfg.vocab_size as u32;

        // Dequantize ONLY the L active token rows on CPU (~50 KiB) and upload once.
        let emb_f32 = self.embed.embed_ids(ids)?;
        let mut emb_bytes = Vec::with_capacity(emb_f32.len() * 4);
        for &val in &emb_f32 {
            emb_bytes.extend_from_slice(&val.to_le_bytes());
        }

        let dev = self.device.as_ref();
        let x_in_buf = dev.alloc(emb_bytes.len() as u64, BufKind::Scratch)?;
        dev.write(&x_in_buf, 0, &emb_bytes)?;
        let prob_buf = dev.alloc(4, BufKind::Scratch)?;
        let prob_v = View::new(prob_buf.clone(), Elem::F32, 1);

        let lh = u64::from(seq_len) * u64::from(h);
        let lkv = u64::from(seq_len) * u64::from(kv_dim);
        let linter = u64::from(seq_len) * u64::from(inter);

        let mut batch = dev.begin();
        let mut x_a = View::new(x_in_buf, Elem::F32, lh);
        let x_b = self.pool.view(dev, &mut batch, Elem::F32, lh)?;
        let x_c = self.pool.view(dev, &mut batch, Elem::F32, lh)?;
        let norm_v = self.pool.view(dev, &mut batch, Elem::F32, lh)?;
        let q_raw = self.pool.view(dev, &mut batch, Elem::F32, lh)?;
        let q_rot = self.pool.view(dev, &mut batch, Elem::F32, lh)?;
        let k_raw = self.pool.view(dev, &mut batch, Elem::F32, lkv)?;
        let k_rot = self.pool.view(dev, &mut batch, Elem::F32, lkv)?;
        let v_buf = self.pool.view(dev, &mut batch, Elem::F32, lkv)?;
        let attn_v = self.pool.view(dev, &mut batch, Elem::F32, lh)?;
        let gate_v = self.pool.view(dev, &mut batch, Elem::F32, linter)?;
        let up_v = self.pool.view(dev, &mut batch, Elem::F32, linter)?;
        let swiglu_v = self.pool.view(dev, &mut batch, Elem::F32, linter)?;

        for layer in &self.weights.layers {
            self.ops.rms_norm(
                &mut batch,
                &x_a,
                seq_len,
                h,
                Some(&layer.input_norm_w),
                cfg.rms_norm_eps,
                &norm_v,
            )?;
            self.launch_linear(
                &mut batch,
                &layer.q_w,
                &norm_v,
                seq_len,
                Some(&layer.q_b),
                None,
                &q_raw,
            )?;
            self.launch_linear(
                &mut batch,
                &layer.k_w,
                &norm_v,
                seq_len,
                Some(&layer.k_b),
                None,
                &k_raw,
            )?;
            self.launch_linear(
                &mut batch,
                &layer.v_w,
                &norm_v,
                seq_len,
                Some(&layer.v_b),
                None,
                &v_buf,
            )?;
            self.launch_rope(
                &mut batch,
                &q_raw,
                seq_len,
                cfg.num_attention_heads as u32,
                cfg.head_dim as u32,
                &q_rot,
            )?;
            self.launch_rope(
                &mut batch,
                &k_raw,
                seq_len,
                cfg.num_key_value_heads as u32,
                cfg.head_dim as u32,
                &k_rot,
            )?;
            self.launch_causal_attn(
                &mut batch,
                &q_rot,
                &k_rot,
                &v_buf,
                seq_len,
                cfg.num_attention_heads as u32,
                cfg.num_key_value_heads as u32,
                cfg.head_dim as u32,
                &attn_v,
            )?;
            self.launch_linear(
                &mut batch,
                &layer.o_w,
                &attn_v,
                seq_len,
                None,
                Some(&x_a),
                &x_b,
            )?;

            self.ops.rms_norm(
                &mut batch,
                &x_b,
                seq_len,
                h,
                Some(&layer.post_norm_w),
                cfg.rms_norm_eps,
                &norm_v,
            )?;
            self.launch_linear(
                &mut batch,
                &layer.gate_w,
                &norm_v,
                seq_len,
                None,
                None,
                &gate_v,
            )?;
            self.launch_linear(&mut batch, &layer.up_w, &norm_v, seq_len, None, None, &up_v)?;
            self.launch_swiglu(&mut batch, &gate_v, &up_v, &swiglu_v)?;
            self.launch_linear(
                &mut batch,
                &layer.down_w,
                &swiglu_v,
                seq_len,
                None,
                Some(&x_b),
                &x_c,
            )?;
            x_a = x_c.clone();
        }

        // Last-token-only final RMSNorm -> lm_head -> 2-pass F32 softmax -> P(eos_token_id).
        let last_h = x_a.slice(u64::from(seq_len - 1) * u64::from(h), u64::from(h));
        let last_norm = self.pool.view(dev, &mut batch, Elem::F32, u64::from(h))?;
        let logits_v = self.pool.view(dev, &mut batch, Elem::F32, u64::from(v))?;

        self.ops.rms_norm(
            &mut batch,
            &last_h,
            1,
            h,
            Some(&self.weights.final_norm_w),
            cfg.rms_norm_eps,
            &last_norm,
        )?;
        self.launch_linear(
            &mut batch,
            &self.weights.lm_head_w,
            &last_norm,
            1,
            None,
            None,
            &logits_v,
        )?;
        self.launch_eos_prob(&mut batch, &logits_v, v, cfg.eos_token_id, &prob_v)?;

        let ticket = dev.commit(batch);
        dev.wait(ticket)?;

        let mut prob_bytes = [0u8; 4];
        dev.read(&prob_buf, 0, &mut prob_bytes)?;
        let probability = f32::from_le_bytes(prob_bytes);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(LiveKitPrediction {
            probability,
            threshold,
            is_complete: probability >= threshold,
            token_count: ids.len(),
            elapsed_ms,
        })
    }

    /// Predicts end-of-turn probability for `messages` using the default English threshold (`0.011`).
    pub fn predict_turn_probability(&self, messages: &[TurnMessage]) -> Result<LiveKitPrediction> {
        self.predict_turn_probability_for_lang(messages, "en")
    }

    /// Predicts end-of-turn probability for `messages` using the threshold for `lang` from
    /// `languages.json`.
    pub fn predict_turn_probability_for_lang(
        &self,
        messages: &[TurnMessage],
        lang: &str,
    ) -> Result<LiveKitPrediction> {
        let ids = self.tokenize_messages(messages)?;
        let threshold = self.threshold_for_lang(lang);
        self.predict_token_ids(&ids, threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_i8(len: usize, seed: usize) -> Vec<i8> {
        let mut x = seed as u64 ^ 0xD1B5_4A32_D192_ED03;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            out.push(((x >> 56) as i8).clamp(-100, 100));
        }
        out
    }

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        let mut x = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn synthetic_qwen2() -> LiveKitWeightsCpu {
        let cfg = LiveKitConfig {
            hidden_size: 64,
            intermediate_size: 96,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            vocab_size: 128,
            eos_token_id: 125,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            max_tokens: 64,
        };
        let h = cfg.hidden_size;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let v = cfg.vocab_size;

        let emb_u8: Vec<u8> = det_i8(v * h, 1)
            .into_iter()
            .map(|q| (q as i32 + 128) as u8)
            .collect();
        let embed = CpuEmbeddingTable::Uint8 {
            data: emb_u8,
            scale: 0.002,
            zero_point: 139,
            vocab_size: v,
            hidden_size: h,
        };

        let mut layers = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let s = 100 + i * 37;
            layers.push(Qwen2LayerWeightsCpu {
                input_norm_w: vec![1.0; h],
                q_w: Int8SymWeightCpu {
                    data_i8: det_i8(h * h, s + 1),
                    scale: 0.004,
                    out_features: h,
                    in_features: h,
                },
                q_b: det_f32(h, s + 2, 0.05),
                k_w: Int8SymWeightCpu {
                    data_i8: det_i8(kv * h, s + 3),
                    scale: 0.004,
                    out_features: kv,
                    in_features: h,
                },
                k_b: det_f32(kv, s + 4, 0.05),
                v_w: Int8SymWeightCpu {
                    data_i8: det_i8(kv * h, s + 5),
                    scale: 0.004,
                    out_features: kv,
                    in_features: h,
                },
                v_b: det_f32(kv, s + 6, 0.05),
                o_w: Int8SymWeightCpu {
                    data_i8: det_i8(h * h, s + 7),
                    scale: 0.003,
                    out_features: h,
                    in_features: h,
                },
                post_norm_w: vec![1.0; h],
                gate_w: Int8SymWeightCpu {
                    data_i8: det_i8(inter * h, s + 8),
                    scale: 0.003,
                    out_features: inter,
                    in_features: h,
                },
                up_w: Int8SymWeightCpu {
                    data_i8: det_i8(inter * h, s + 9),
                    scale: 0.003,
                    out_features: inter,
                    in_features: h,
                },
                down_w: Int8SymWeightCpu {
                    data_i8: det_i8(h * inter, s + 10),
                    scale: 0.003,
                    out_features: h,
                    in_features: inter,
                },
            });
        }

        LiveKitWeightsCpu {
            config: cfg,
            embed,
            layers,
            final_norm_w: vec![1.0; h],
            lm_head_w: Int8SymWeightCpu {
                data_i8: det_i8(v * h, 999),
                scale: 0.01,
                out_features: v,
                in_features: h,
            },
        }
    }

    #[test]
    fn chatml_formatting_and_left_truncation() {
        let msgs = vec![
            TurnMessage::new("assistant", "Should I send that email?"),
            TurnMessage::new("user", "Yes"),
        ];
        assert_eq!(
            format_chatml_for_eot(&msgs),
            "<|im_start|>assistant\nShould I send that email?<|im_end|>\n<|im_start|>user\nYes"
        );

        let single = vec![TurnMessage::new("user", "Can you ask Builder to")];
        assert_eq!(
            format_chatml_for_eot(&single),
            "<|im_start|>user\nCan you ask Builder to"
        );

        // Verify left-truncation keeps trailing max_tokens.
        let mut ids: Vec<u32> = (0..600).collect();
        if ids.len() > LIVEKIT_MAX_TOKENS {
            let drop_n = ids.len() - LIVEKIT_MAX_TOKENS;
            ids.drain(..drop_n);
        }
        assert_eq!(ids.len(), LIVEKIT_MAX_TOKENS);
        assert_eq!(ids[0], 88);
        assert_eq!(*ids.last().unwrap(), 599);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn synthetic_qwen2_metal_matches_cpu_under_1e3() {
        let weights = synthetic_qwen2();
        let cpu = LiveKitTurnDetectorCpu::from_weights(weights.clone());
        let dev = Arc::new(gpu_rt::metal().expect("Metal device"));
        let gpu = LiveKitTurnDetector::from_weights(&weights, dev).expect("from_weights");

        // Test across multiple sequence lengths hitting TR=1, TR=2, TR=4, TR=8 tiles.
        for ids in [
            vec![7u32],
            vec![3, 19],
            vec![1, 42, 7, 11],
            vec![5, 12, 99, 2, 18, 63, 77, 104, 15, 31, 88],
        ] {
            let p_cpu = cpu.forward_token_ids(&ids).unwrap();
            let pred_gpu = gpu.predict_token_ids(&ids, 0.011).unwrap();
            let diff = (p_cpu - pred_gpu.probability).abs();
            assert!(
                diff < 1e-3,
                "L={}: CPU prob {p_cpu:.7} vs Metal {:.7} diff={diff:e} >= 1e-3",
                ids.len(),
                pred_gpu.probability
            );
            assert_eq!(pred_gpu.token_count, ids.len());
        }
    }
}
