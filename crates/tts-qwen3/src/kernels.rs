//! Shared GPU context, Metal kernel launchers, weight upload/repack helpers, and CPU reference
//! twins for `tts-qwen3`.

use std::collections::BTreeMap;
use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{
    Arg, Backend, BufKind, Elem, KernelDef, Lang, PipeCache, ScratchPool, TemplateValue, View,
};
use half::bf16;
use ops::{Ops, Q8G64Weight};
use safetensors_mmap::{Dtype, Shard, TensorEntry};

use crate::error::{Qwen3TtsError, Result};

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

const K_QK_NORM_ROPE_KV: Kdef = Kdef {
    name: "qwen3_qk_norm_rope_kv",
    header: "",
    body: include_str!("../msl/qk_norm_rope_kv.metal"),
    inputs: &[
        "qkv",
        "q_norm_w",
        "k_norm_w",
        "pos_offset",
        "seq_len",
        "n_q_heads",
        "n_kv_heads",
        "eps",
        "rope_theta",
        "kv_max_seq",
    ],
    outputs: &["q_out", "k_cache", "v_cache"],
};

const K_CAUSAL_GQA_ATTN: Kdef = Kdef {
    name: "qwen3_causal_gqa_attn",
    header: "",
    body: include_str!("../msl/causal_gqa_attn.metal"),
    inputs: &[
        "q",
        "k_cache",
        "v_cache",
        "pos_offset",
        "seq_len",
        "n_q_heads",
        "n_kv_heads",
        "kv_max_seq",
        "scale",
        "sliding_window",
    ],
    outputs: &["out"],
};

const K_ADD_RMS_NORM: Kdef = Kdef {
    name: "qwen3_add_rms_norm",
    header: "",
    body: include_str!("../msl/add_rms_norm.metal"),
    inputs: &["x", "res", "w", "d", "eps"],
    outputs: &["sum_out", "norm_out"],
};

const K_SWIGLU: Kdef = Kdef {
    name: "qwen3_swiglu",
    header: "",
    body: include_str!("../msl/swiglu.metal"),
    inputs: &["gate_up", "rows", "inter"],
    outputs: &["out"],
};

const K_CP_INIT_STEP0: Kdef = Kdef {
    name: "qwen3_cp_init_step0",
    header: "#define K_CP_INIT_STEP0 1\n",
    body: include_str!("../msl/vocoder_misc.metal"),
    inputs: &[
        "talker_hidden",
        "tts_pad_embed",
        "talker_codec_emb",
        "code_0",
        "dim",
    ],
    outputs: &["cp_in0", "accum_embed", "codes_out"],
};

const K_CP_SAMPLE_AND_EMBED: Kdef = Kdef {
    name: "qwen3_cp_sample_and_embed",
    header: "",
    body: include_str!("../msl/cp_sample_and_embed.metal"),
    inputs: &[
        "logits",
        "emb_table",
        "vocab_size",
        "dim",
        "step_idx",
        "temperature",
        "top_k",
        "top_p",
        "rand_u",
    ],
    outputs: &["codes_out", "next_cp_in", "accum_embed"],
};

const K_SNAKE_BETA: Kdef = Kdef {
    name: "qwen3_snake_beta",
    header: "",
    body: include_str!("../msl/snake_beta.metal"),
    inputs: &["x", "alpha", "beta", "channels", "t_len"],
    outputs: &["out"],
};

const K_CONV1D_TILED: Kdef = Kdef {
    name: "qwen3_conv1d_tiled",
    header: "#include <metal_simdgroup_matrix>\n",
    body: include_str!("../msl/conv1d_tiled.metal"),
    inputs: &[
        "x", "w", "bias", "residual", "c_in", "c_out", "t_in", "t_out", "k_size", "stride",
        "dilation", "pad_left",
    ],
    outputs: &["out"],
};

const K_CONV1D_NAX: Kdef = Kdef {
    name: "qwen3_conv1d_nax",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n",
    body: include_str!("../msl/conv1d_nax.metal"),
    inputs: &[
        "x", "w", "bias", "residual", "c_in", "c_out", "t_in", "t_out", "k_size", "stride",
        "dilation", "pad_left",
    ],
    outputs: &["out"],
};

const K_CONV_TRANSPOSE1D_POLY: Kdef = Kdef {
    name: "qwen3_conv_transpose1d_poly",
    header: "#include <metal_simdgroup_matrix>\n",
    body: include_str!("../msl/conv_transpose1d_poly.metal"),
    inputs: &[
        "x", "w", "bias", "c_in", "c_out", "t_in", "t_out", "stride", "max_taps",
    ],
    outputs: &["out"],
};

const K_CONV1D_DW_TO_TC: Kdef = Kdef {
    name: "qwen3_conv1d_dw_to_tc",
    header: "",
    body: include_str!("../msl/conv1d_dw_causal_to_tc.metal"),
    inputs: &["x", "w", "bias", "channels", "t_len", "k_size"],
    outputs: &["out_tc"],
};

const K_BIAS_GELU: Kdef = Kdef {
    name: "qwen3_bias_gelu",
    header: "#define K_BIAS_GELU 1\n",
    body: include_str!("../msl/vocoder_misc.metal"),
    inputs: &["x", "bias", "rows", "cols"],
    outputs: &["out"],
};

const K_CONVNEXT_POST_CT: Kdef = Kdef {
    name: "qwen3_convnext_post_ct",
    header: "#define K_CONVNEXT_POST_CT 1\n",
    body: include_str!("../msl/vocoder_misc.metal"),
    inputs: &["res_ct", "pw2_tc", "bias", "gamma", "channels", "t_len"],
    outputs: &["out_ct"],
};

const K_LAYERSCALE_ADD: Kdef = Kdef {
    name: "qwen3_layerscale_add",
    header: "#define K_LAYERSCALE_ADD 1\n",
    body: include_str!("../msl/vocoder_misc.metal"),
    inputs: &["res", "x", "scale", "rows", "cols"],
    outputs: &["out"],
};

const K_ADD_BIAS: Kdef = Kdef {
    name: "qwen3_add_bias",
    header: "#define K_ADD_BIAS 1\n",
    body: include_str!("../msl/vocoder_misc.metal"),
    inputs: &["x", "bias", "rows", "cols"],
    outputs: &["out"],
};

const K_ADD_BIAS_SILU: Kdef = Kdef {
    name: "qwen3_add_bias_silu",
    header: "#define K_ADD_BIAS_SILU 1\n",
    body: include_str!("../msl/vocoder_misc.metal"),
    inputs: &["x", "bias", "rows", "cols"],
    outputs: &["out"],
};

const K_TRANSPOSE_2D: Kdef = Kdef {
    name: "qwen3_transpose_2d",
    header: "#define K_TRANSPOSE_2D 1\n",
    body: include_str!("../msl/vocoder_misc.metal"),
    inputs: &["x", "rows", "cols"],
    outputs: &["out"],
};

const K_RVQ_LOOKUP_SUM: Kdef = Kdef {
    name: "qwen3_rvq_lookup_sum",
    header: "#define K_RVQ_LOOKUP_SUM 1\n",
    body: include_str!("../msl/vocoder_misc.metal"),
    inputs: &["codes", "cb0", "cb_rest", "cb_size", "cb_dim", "t_len"],
    outputs: &["sem_out", "ac_out"],
};

const K_CONV1D_FINAL_CLIP: Kdef = Kdef {
    name: "qwen3_conv1d_final_clip",
    header: "#define K_CONV1D_FINAL_CLIP 1\n",
    body: include_str!("../msl/vocoder_misc.metal"),
    inputs: &["x", "w", "bias", "c_in", "t_len", "k_size"],
    outputs: &["out"],
};

/// Detects Apple M5+ Metal 4 NAX (`mpp::tensor_ops::matmul2d`) hardware from `Backend::caps()`.
/// Overrideable via `HIVE_QWEN3_TTS_NAX=0` for testing the `simdgroup_matrix` fallback path.
pub fn detect_nax(arch: &str, os: (u32, u32, u32)) -> bool {
    if let Ok(v) = std::env::var("HIVE_QWEN3_TTS_NAX")
        && (v == "0" || v.eq_ignore_ascii_case("false"))
    {
        return false;
    }
    let lower = arch.to_ascii_lowercase();
    let Some(tail) = lower
        .strip_prefix("applegpu_g")
        .or_else(|| lower.strip_prefix('g'))
    else {
        return false;
    };
    let digits = tail.chars().take_while(char::is_ascii_digit).count();
    if digits == 0 || tail.len() - digits > 1 {
        return false;
    }
    let Ok(generation) = tail[..digits].parse::<u32>() else {
        return false;
    };
    let letter = tail[digits..].chars().next();
    if letter.is_some_and(|c| !c.is_ascii_alphabetic()) {
        return false;
    }
    let first = if letter == Some('p') { 18 } else { 17 };
    generation >= first && (os.0, os.1) >= (26, 2)
}

/// Shared GPU runtime handle holding `Ops`, `ScratchPool`, and custom MSL pipelines for `tts-qwen3`.
pub struct Qwen3Gpu<B: Backend> {
    pub backend: Arc<B>,
    pub pool: ScratchPool<B>,
    pub ops: Ops<B>,
    pub has_nax: bool,
    pipes: PipeCache<B>,
    dummy_bf16: View<B>,
    dummy_f32: View<B>,
}

impl<B: Backend> Qwen3Gpu<B> {
    pub fn new(backend: Arc<B>) -> Result<Self> {
        let caps = backend.caps();
        let has_nax = detect_nax(&caps.arch_name, caps.os_version);
        let pool = ScratchPool::fine();
        let ops = Ops::new(Arc::clone(&backend), pool.clone())?;
        let pipes = PipeCache::new(Arc::clone(&backend));
        let dummy_bf16_buf = backend.alloc(2, BufKind::Weights)?;
        let dummy_f32_buf = backend.alloc(4, BufKind::Weights)?;
        Ok(Qwen3Gpu {
            backend,
            pool,
            ops,
            has_nax,
            pipes,
            dummy_bf16: View::new(dummy_bf16_buf, Elem::BF16, 1),
            dummy_f32: View::new(dummy_f32_buf, Elem::F32, 1),
        })
    }

    pub fn scratch(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        if len == 0 {
            return Err(Qwen3TtsError::Shape("zero-length scratch view".into()));
        }
        Ok(self.pool.view(&self.backend, batch, elem, len)?)
    }

    pub fn alloc_scratch(&self, elem: Elem, len: u64) -> Result<View<B>> {
        let bytes = len * elem.size() as u64;
        let buf = self.backend.alloc(bytes, BufKind::Scratch)?;
        Ok(View::new(buf, elem, len))
    }

    pub fn upload_raw_weights(&self, elem: Elem, len: u64, bytes: &[u8]) -> Result<View<B>> {
        let expected = len as usize * elem.size();
        if bytes.len() != expected {
            return Err(Qwen3TtsError::Shape(format!(
                "upload_raw_weights size mismatch: got {} bytes, expected {expected}",
                bytes.len()
            )));
        }
        let buf = self.backend.alloc(bytes.len() as u64, BufKind::Weights)?;
        self.backend.write(&buf, 0, bytes)?;
        Ok(View::new(buf, elem, len))
    }

    pub fn upload_f32_weights(&self, elem: Elem, vals: &[f32]) -> Result<View<B>> {
        let bytes = host::encode_f32(elem, vals);
        let buf = self.backend.alloc(bytes.len() as u64, BufKind::Weights)?;
        self.backend.write(&buf, 0, &bytes)?;
        Ok(View::new(buf, elem, vals.len() as u64))
    }

    pub fn upload_scratch_f32(&self, vals: &[f32]) -> Result<View<B>> {
        let bytes = host::encode_f32(Elem::F32, vals);
        let buf = self.backend.alloc(bytes.len() as u64, BufKind::Scratch)?;
        self.backend.write(&buf, 0, &bytes)?;
        Ok(View::new(buf, Elem::F32, vals.len() as u64))
    }

    pub fn upload_scratch_bf16_bytes(&self, bytes: &[u8]) -> Result<View<B>> {
        let buf = self.backend.alloc(bytes.len() as u64, BufKind::Scratch)?;
        self.backend.write(&buf, 0, bytes)?;
        Ok(View::new(buf, Elem::BF16, (bytes.len() / 2) as u64))
    }

    pub fn upload_scratch_u32(&self, vals: &[u32]) -> Result<View<B>> {
        let bytes = host::u32_bytes(vals);
        let buf = self.backend.alloc(bytes.len() as u64, BufKind::Scratch)?;
        self.backend.write(&buf, 0, &bytes)?;
        Ok(View::new(buf, Elem::U32, vals.len() as u64))
    }

    pub fn read_f32(&self, v: &View<B>) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; v.bytes() as usize];
        self.backend.read(&v.buf, v.offset, &mut raw)?;
        Ok(host::decode_f32(v.elem, &raw))
    }

    pub fn read_u32(&self, v: &View<B>) -> Result<Vec<u32>> {
        if v.elem != Elem::U32 {
            return Err(Qwen3TtsError::Shape(format!(
                "read_u32 on {:?} view",
                v.elem
            )));
        }
        let mut raw = vec![0u8; v.bytes() as usize];
        self.backend.read(&v.buf, v.offset, &mut raw)?;
        let out = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        Ok(out)
    }

    fn pipe(
        &self,
        k: &Kdef,
        templates: &[(&'static str, TemplateValue)],
        ins: &[(Elem, bool)],
        outs: &[Elem],
    ) -> Result<B::Pipeline> {
        Ok(self
            .pipes
            .pipe(k.name, None, || k.def(), templates, ins, outs)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        batch: &mut B::Batch,
        k: &Kdef,
        p: &B::Pipeline,
        inputs: &[Arg<'_, B>],
        outputs: &[&View<B>],
        grid: [u32; 3],
        group: [u32; 3],
    ) -> Result<()> {
        Ok(self
            .pipes
            .launch(batch, k.name, p, inputs, outputs, grid, group)?)
    }

    /// Fused per-head RMSNorm (optional), 1D split-half RoPE, and KV cache append.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_kv(
        &self,
        batch: &mut B::Batch,
        qkv: &View<B>,
        q_norm_w: Option<&View<B>>,
        k_norm_w: Option<&View<B>>,
        pos_offset: u32,
        seq_len: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        eps: f32,
        rope_theta: f32,
        kv_max_seq: u32,
        q_out: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
    ) -> Result<()> {
        let has_norm = q_norm_w.is_some() && k_norm_w.is_some();
        let qw = q_norm_w.unwrap_or(&self.dummy_f32);
        let kw = k_norm_w.unwrap_or(&self.dummy_f32);
        let p = self.pipe(
            &K_QK_NORM_ROPE_KV,
            &[
                ("HEAD_DIM", TemplateValue::Int(head_dim as i32)),
                ("HAS_QK_NORM", TemplateValue::Bool(has_norm)),
                ("OutT", TemplateValue::Type(q_out.elem)),
                ("KvT", TemplateValue::Type(k_cache.elem)),
            ],
            &[
                (qkv.elem, false),
                (qw.elem, false),
                (kw.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
                (Elem::U32, true),
            ],
            &[q_out.elem, k_cache.elem, v_cache.elem],
        )?;
        let total_heads = n_q_heads + 2 * n_kv_heads;
        self.launch(
            batch,
            &K_QK_NORM_ROPE_KV,
            &p,
            &[
                Arg::Buf(qkv),
                Arg::Buf(qw),
                Arg::Buf(kw),
                Arg::scalar_u32(pos_offset),
                Arg::scalar_u32(seq_len),
                Arg::scalar_u32(n_q_heads),
                Arg::scalar_u32(n_kv_heads),
                Arg::scalar_f32(eps),
                Arg::scalar_f32(rope_theta),
                Arg::scalar_u32(kv_max_seq),
            ],
            &[q_out, k_cache, v_cache],
            [total_heads * 32, seq_len, 1],
            [32, 1, 1],
        )
    }

    /// Causal GQA attention over KV cache (with optional sliding window).
    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_attn(
        &self,
        batch: &mut B::Batch,
        q: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        pos_offset: u32,
        seq_len: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        kv_max_seq: u32,
        sliding_window: u32,
        out: &View<B>,
    ) -> Result<()> {
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let p = self.pipe(
            &K_CAUSAL_GQA_ATTN,
            &[
                ("HEAD_DIM", TemplateValue::Int(head_dim as i32)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (q.elem, false),
                (k_cache.elem, false),
                (v_cache.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_CAUSAL_GQA_ATTN,
            &p,
            &[
                Arg::Buf(q),
                Arg::Buf(k_cache),
                Arg::Buf(v_cache),
                Arg::scalar_u32(pos_offset),
                Arg::scalar_u32(seq_len),
                Arg::scalar_u32(n_q_heads),
                Arg::scalar_u32(n_kv_heads),
                Arg::scalar_u32(kv_max_seq),
                Arg::scalar_f32(scale),
                Arg::scalar_u32(sliding_window),
            ],
            &[out],
            [n_q_heads * 32, seq_len, 1],
            [32, 1, 1],
        )
    }

    /// RMSNorm with optional fused residual add (`sum_out = x + res; norm_out = rms_norm(sum) * w`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_rms_norm(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        res: Option<&View<B>>,
        w: &View<B>,
        rows: u32,
        d: u32,
        eps: f32,
        sum_out: Option<&View<B>>,
        norm_out: &View<B>,
    ) -> Result<()> {
        let has_res = res.is_some();
        let res_v = res.unwrap_or(x);
        let dummy = if norm_out.elem == Elem::BF16 {
            &self.dummy_bf16
        } else {
            &self.dummy_f32
        };
        let sum_v = sum_out.unwrap_or(dummy);
        let p = self.pipe(
            &K_ADD_RMS_NORM,
            &[
                ("HAS_RESIDUAL", TemplateValue::Bool(has_res)),
                ("OutT", TemplateValue::Type(norm_out.elem)),
                ("SumT", TemplateValue::Type(sum_v.elem)),
            ],
            &[
                (x.elem, false),
                (res_v.elem, false),
                (w.elem, false),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[sum_v.elem, norm_out.elem],
        )?;
        self.launch(
            batch,
            &K_ADD_RMS_NORM,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(res_v),
                Arg::Buf(w),
                Arg::scalar_u32(d),
                Arg::scalar_f32(eps),
            ],
            &[sum_v, norm_out],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }

    /// Fused SwiGLU on concatenated `[rows, 2 * inter]`.
    pub fn swiglu(
        &self,
        batch: &mut B::Batch,
        gate_up: &View<B>,
        rows: u32,
        inter: u32,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_SWIGLU,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[(gate_up.elem, false), (Elem::U32, true), (Elem::U32, true)],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_SWIGLU,
            &p,
            &[
                Arg::Buf(gate_up),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(inter),
            ],
            &[out],
            [rows * inter, 1, 1],
            [256, 1, 1],
        )
    }

    /// Initializes CodePredictor step 0 input `[2, dim]`, `accum_embed [dim]`, and `codes_out[0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn cp_init_step0(
        &self,
        batch: &mut B::Batch,
        talker_hidden: &View<B>,
        tts_pad_embed: &View<B>,
        talker_codec_emb: &View<B>,
        code_0: u32,
        dim: u32,
        cp_in0: &View<B>,
        accum_embed: &View<B>,
        codes_out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_CP_INIT_STEP0,
            &[("OutT", TemplateValue::Type(cp_in0.elem))],
            &[
                (talker_hidden.elem, false),
                (tts_pad_embed.elem, false),
                (talker_codec_emb.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[cp_in0.elem, accum_embed.elem, Elem::U32],
        )?;
        self.launch(
            batch,
            &K_CP_INIT_STEP0,
            &p,
            &[
                Arg::Buf(talker_hidden),
                Arg::Buf(tts_pad_embed),
                Arg::Buf(talker_codec_emb),
                Arg::scalar_u32(code_0),
                Arg::scalar_u32(dim),
            ],
            &[cp_in0, accum_embed, codes_out],
            [dim, 1, 1],
            [256, 1, 1],
        )
    }

    /// Single-threadgroup CodePredictor token selector + embedding lookup + accumulator.
    #[allow(clippy::too_many_arguments)]
    pub fn cp_sample_and_embed(
        &self,
        batch: &mut B::Batch,
        logits: &View<B>,
        emb_table: &View<B>,
        vocab_size: u32,
        dim: u32,
        step_idx: u32,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        rand_u: f32,
        codes_out: &View<B>,
        next_cp_in: &View<B>,
        accum_embed: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_CP_SAMPLE_AND_EMBED,
            &[("EmbOutT", TemplateValue::Type(next_cp_in.elem))],
            &[
                (logits.elem, false),
                (emb_table.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[Elem::U32, next_cp_in.elem, accum_embed.elem],
        )?;
        self.launch(
            batch,
            &K_CP_SAMPLE_AND_EMBED,
            &p,
            &[
                Arg::Buf(logits),
                Arg::Buf(emb_table),
                Arg::scalar_u32(vocab_size),
                Arg::scalar_u32(dim),
                Arg::scalar_u32(step_idx),
                Arg::scalar_f32(temperature),
                Arg::scalar_u32(top_k),
                Arg::scalar_f32(top_p),
                Arg::scalar_f32(rand_u),
            ],
            &[codes_out, next_cp_in, accum_embed],
            [256, 1, 1],
            [256, 1, 1],
        )
    }

    /// Log-space `SnakeBeta(exp(alpha), exp(beta))` activation on `[channels, t_len]`.
    #[allow(clippy::too_many_arguments)]
    pub fn snake_beta(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        alpha: &View<B>,
        beta: &View<B>,
        channels: usize,
        t_len: usize,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_SNAKE_BETA,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (x.elem, false),
                (alpha.elem, false),
                (beta.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_SNAKE_BETA,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(alpha),
                Arg::Buf(beta),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(t_len as u32),
            ],
            &[out],
            [t_len as u32, channels as u32, 1],
            [256, 1, 1],
        )
    }

    /// Tiled/NAX CausalConv1d `[C_in, T_in] -> [C_out, T_out]` using pre-repacked `[K, C_out, C_in]` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_koc(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        w_koc: &View<B>,
        bias: Option<&View<B>>,
        residual: Option<&View<B>>,
        c_in: usize,
        c_out: usize,
        t_in: usize,
        t_out: usize,
        k_size: usize,
        stride: usize,
        dilation: usize,
        pad_left: usize,
        out: &View<B>,
    ) -> Result<()> {
        let has_bias = bias.is_some();
        let has_res = residual.is_some();
        let b_view = bias.unwrap_or(&self.dummy_f32);
        let r_view = residual.unwrap_or(x);

        // Use Metal 4 NAX when available and workload is large enough to benefit.
        if self.has_nax && c_in >= 64 && c_out >= 32 && t_out >= 64 {
            let (tm, tn, nsg): (i32, i32, i32) = if c_out >= 128 && t_out >= 1024 {
                (64, 64, 4)
            } else {
                (32, 64, 4)
            };
            let pipe = self.pipe(
                &K_CONV1D_NAX,
                &[
                    ("TM", TemplateValue::Int(tm)),
                    ("TN", TemplateValue::Int(tn)),
                    ("NSG", TemplateValue::Int(nsg)),
                    ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                    ("HAS_RESIDUAL", TemplateValue::Bool(has_res)),
                    ("XT", TemplateValue::Type(x.elem)),
                    ("WT", TemplateValue::Type(w_koc.elem)),
                    ("OutT", TemplateValue::Type(out.elem)),
                ],
                &[
                    (x.elem, false),
                    (w_koc.elem, false),
                    (b_view.elem, false),
                    (r_view.elem, false),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                &[out.elem],
            )?;
            let gx = (t_out as u32).div_ceil(tn as u32) * (nsg as u32 * 32);
            let gy = (c_out as u32).div_ceil(tm as u32);
            return self.launch(
                batch,
                &K_CONV1D_NAX,
                &pipe,
                &[
                    Arg::Buf(x),
                    Arg::Buf(w_koc),
                    Arg::Buf(b_view),
                    Arg::Buf(r_view),
                    Arg::scalar_u32(c_in as u32),
                    Arg::scalar_u32(c_out as u32),
                    Arg::scalar_u32(t_in as u32),
                    Arg::scalar_u32(t_out as u32),
                    Arg::scalar_u32(k_size as u32),
                    Arg::scalar_u32(stride as u32),
                    Arg::scalar_u32(dilation as u32),
                    Arg::scalar_u32(pad_left as u32),
                ],
                &[out],
                [gx, gy, 1],
                [nsg as u32 * 32, 1, 1],
            );
        }

        let pipe = self.pipe(
            &K_CONV1D_TILED,
            &[
                ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                ("HAS_RESIDUAL", TemplateValue::Bool(has_res)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (x.elem, false),
                (w_koc.elem, false),
                (b_view.elem, false),
                (r_view.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        let gx = (t_out as u32).div_ceil(64) * 128;
        let gy = (c_out as u32).div_ceil(32);
        self.launch(
            batch,
            &K_CONV1D_TILED,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(w_koc),
                Arg::Buf(b_view),
                Arg::Buf(r_view),
                Arg::scalar_u32(c_in as u32),
                Arg::scalar_u32(c_out as u32),
                Arg::scalar_u32(t_in as u32),
                Arg::scalar_u32(t_out as u32),
                Arg::scalar_u32(k_size as u32),
                Arg::scalar_u32(stride as u32),
                Arg::scalar_u32(dilation as u32),
                Arg::scalar_u32(pad_left as u32),
            ],
            &[out],
            [gx, gy, 1],
            [128, 1, 1],
        )
    }

    /// Polyphase tiled `CausalTransposeConv1d` (`pad=0, trim_right = K - stride, T_out = T_in * stride`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d_poly(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        w_poly: &View<B>,
        bias: Option<&View<B>>,
        c_in: usize,
        c_out: usize,
        t_in: usize,
        stride: usize,
        max_taps: usize,
        out: &View<B>,
    ) -> Result<()> {
        let t_out = t_in * stride;
        let has_bias = bias.is_some();
        let b_view = bias.unwrap_or(&self.dummy_f32);
        let pipe = self.pipe(
            &K_CONV_TRANSPOSE1D_POLY,
            &[
                ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (x.elem, false),
                (w_poly.elem, false),
                (b_view.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        let gx = (t_in as u32).div_ceil(64) * 128;
        let gy = (c_out as u32).div_ceil(32);
        self.launch(
            batch,
            &K_CONV_TRANSPOSE1D_POLY,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(w_poly),
                Arg::Buf(b_view),
                Arg::scalar_u32(c_in as u32),
                Arg::scalar_u32(c_out as u32),
                Arg::scalar_u32(t_in as u32),
                Arg::scalar_u32(t_out as u32),
                Arg::scalar_u32(stride as u32),
                Arg::scalar_u32(max_taps as u32),
            ],
            &[out],
            [gx, gy, stride as u32],
            [128, 1, 1],
        )
    }

    /// Depthwise causal Conv1d `[C, T] -> [T, C]` (for ConvNeXt blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_dw_to_tc(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        w: &View<B>,
        bias: &View<B>,
        channels: usize,
        t_len: usize,
        k_size: usize,
        out_tc: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_CONV1D_DW_TO_TC,
            &[],
            &[
                (x.elem, false),
                (w.elem, false),
                (bias.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out_tc.elem],
        )?;
        self.launch(
            batch,
            &K_CONV1D_DW_TO_TC,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(w),
                Arg::Buf(bias),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(t_len as u32),
                Arg::scalar_u32(k_size as u32),
            ],
            &[out_tc],
            [t_len as u32, channels as u32, 1],
            [64, 1, 1],
        )
    }

    /// Exact `GELU(x + bias)` on `[rows, cols]`.
    pub fn add_bias_gelu(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        bias: &View<B>,
        rows: usize,
        cols: usize,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_BIAS_GELU,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (x.elem, false),
                (bias.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_BIAS_GELU,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(bias),
                Arg::scalar_u32(rows as u32),
                Arg::scalar_u32(cols as u32),
            ],
            &[out],
            [(rows * cols) as u32, 1, 1],
            [256, 1, 1],
        )
    }

    /// ConvNeXt post-MLP residual add + transpose `[T, C] -> [C, T]`.
    #[allow(clippy::too_many_arguments)]
    pub fn convnext_post_ct(
        &self,
        batch: &mut B::Batch,
        res_ct: &View<B>,
        pw2_tc: &View<B>,
        bias: &View<B>,
        gamma: &View<B>,
        channels: usize,
        t_len: usize,
        out_ct: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_CONVNEXT_POST_CT,
            &[],
            &[
                (res_ct.elem, false),
                (pw2_tc.elem, false),
                (bias.elem, false),
                (gamma.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out_ct.elem],
        )?;
        self.launch(
            batch,
            &K_CONVNEXT_POST_CT,
            &p,
            &[
                Arg::Buf(res_ct),
                Arg::Buf(pw2_tc),
                Arg::Buf(bias),
                Arg::Buf(gamma),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(t_len as u32),
            ],
            &[out_ct],
            [t_len as u32, channels as u32, 1],
            [64, 1, 1],
        )
    }

    /// `out[r, c] = res[r, c] + scale[c] * x[r, c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn layerscale_add(
        &self,
        batch: &mut B::Batch,
        res: &View<B>,
        x: &View<B>,
        scale: &View<B>,
        rows: usize,
        cols: usize,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_LAYERSCALE_ADD,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (res.elem, false),
                (x.elem, false),
                (scale.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_LAYERSCALE_ADD,
            &p,
            &[
                Arg::Buf(res),
                Arg::Buf(x),
                Arg::Buf(scale),
                Arg::scalar_u32(rows as u32),
                Arg::scalar_u32(cols as u32),
            ],
            &[out],
            [(rows * cols) as u32, 1, 1],
            [256, 1, 1],
        )
    }

    /// `out[r, c] = OutT(x[r, c] + bias[c])`.
    pub fn add_bias(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        bias: &View<B>,
        rows: usize,
        cols: usize,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_ADD_BIAS,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (x.elem, false),
                (bias.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_ADD_BIAS,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(bias),
                Arg::scalar_u32(rows as u32),
                Arg::scalar_u32(cols as u32),
            ],
            &[out],
            [(rows * cols) as u32, 1, 1],
            [256, 1, 1],
        )
    }

    /// `out[r, c] = OutT(silu(x[r, c] + bias[c]))`.
    pub fn add_bias_silu(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        bias: &View<B>,
        rows: usize,
        cols: usize,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_ADD_BIAS_SILU,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (x.elem, false),
                (bias.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_ADD_BIAS_SILU,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(bias),
                Arg::scalar_u32(rows as u32),
                Arg::scalar_u32(cols as u32),
            ],
            &[out],
            [(rows * cols) as u32, 1, 1],
            [256, 1, 1],
        )
    }

    /// 2D transpose `[rows, cols] -> [cols, rows]`.
    pub fn transpose_2d(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: usize,
        cols: usize,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_TRANSPOSE_2D,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[(x.elem, false), (Elem::U32, true), (Elem::U32, true)],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_TRANSPOSE_2D,
            &p,
            &[
                Arg::Buf(x),
                Arg::scalar_u32(rows as u32),
                Arg::scalar_u32(cols as u32),
            ],
            &[out],
            [cols as u32, rows as u32, 1],
            [32, 8, 1],
        )
    }

    /// SplitRVQ codebook gather + acoustic sum across 15 acoustic codebooks.
    #[allow(clippy::too_many_arguments)]
    pub fn rvq_lookup_sum(
        &self,
        batch: &mut B::Batch,
        codes: &View<B>,
        cb0: &View<B>,
        cb_rest: &View<B>,
        cb_size: usize,
        cb_dim: usize,
        t_len: usize,
        sem_out: &View<B>,
        ac_out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_RVQ_LOOKUP_SUM,
            &[],
            &[
                (Elem::U32, false),
                (cb0.elem, false),
                (cb_rest.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[sem_out.elem, ac_out.elem],
        )?;
        self.launch(
            batch,
            &K_RVQ_LOOKUP_SUM,
            &p,
            &[
                Arg::Buf(codes),
                Arg::Buf(cb0),
                Arg::Buf(cb_rest),
                Arg::scalar_u32(cb_size as u32),
                Arg::scalar_u32(cb_dim as u32),
                Arg::scalar_u32(t_len as u32),
            ],
            &[sem_out, ac_out],
            [cb_dim as u32, t_len as u32, 1],
            [256, 1, 1],
        )
    }

    /// Final BigVGAN `CausalConv1d(c_in -> 1, k_size, left_pad = k_size - 1) + bias + clamp(-1, 1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_final_clip(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        w: &View<B>,
        bias: &View<B>,
        c_in: usize,
        t_len: usize,
        k_size: usize,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_CONV1D_FINAL_CLIP,
            &[],
            &[
                (x.elem, false),
                (w.elem, false),
                (bias.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_CONV1D_FINAL_CLIP,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(w),
                Arg::Buf(bias),
                Arg::scalar_u32(c_in as u32),
                Arg::scalar_u32(t_len as u32),
                Arg::scalar_u32(k_size as u32),
            ],
            &[out],
            [t_len as u32, 1, 1],
            [256, 1, 1],
        )
    }
}

// ---------------------------------------------------------------------------
// Safetensors loading & repacking helpers
// ---------------------------------------------------------------------------

pub fn build_shard_index(shard: &Shard) -> BTreeMap<&str, &TensorEntry> {
    shard
        .tensors()
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect()
}

pub fn load_bf16_view<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    shard: &Shard,
    index: &BTreeMap<&str, &TensorEntry>,
    name: &str,
) -> Result<View<B>> {
    let entry = index
        .get(name)
        .copied()
        .ok_or_else(|| Qwen3TtsError::Admission(format!("missing tensor `{name}`")))?;
    if entry.dtype != Some(Dtype::BF16) {
        return Err(Qwen3TtsError::Admission(format!(
            "expected BF16 for `{name}`, got {:?}",
            entry.dtype
        )));
    }
    let bytes = shard.bytes(entry);
    let len: u64 = entry.shape.iter().product();
    gpu.upload_raw_weights(Elem::BF16, len, bytes)
}

pub fn load_f32_vec(
    shard: &Shard,
    index: &BTreeMap<&str, &TensorEntry>,
    name: &str,
) -> Result<Vec<f32>> {
    let entry = index
        .get(name)
        .copied()
        .ok_or_else(|| Qwen3TtsError::Admission(format!("missing tensor `{name}`")))?;
    let bytes = shard.bytes(entry);
    match entry.dtype {
        Some(Dtype::F32) => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        Some(Dtype::BF16) => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_bits(u16::from_le_bytes(c)).to_f32())
            .collect()),
        other => Err(Qwen3TtsError::Admission(format!(
            "unsupported dtype {other:?} for `{name}`"
        ))),
    }
}

pub fn load_q8_g64<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    shard: &Shard,
    index: &BTreeMap<&str, &TensorEntry>,
    prefix: &str,
) -> Result<Q8G64Weight<B>> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.scales");
    let b_key = format!("{prefix}.biases");
    let w_entry = index
        .get(w_key.as_str())
        .copied()
        .ok_or_else(|| Qwen3TtsError::Admission(format!("missing `{w_key}`")))?;
    let s_entry = index
        .get(s_key.as_str())
        .copied()
        .ok_or_else(|| Qwen3TtsError::Admission(format!("missing `{s_key}`")))?;
    let b_entry = index
        .get(b_key.as_str())
        .copied()
        .ok_or_else(|| Qwen3TtsError::Admission(format!("missing `{b_key}`")))?;

    let out_features = w_entry.shape[0] as u32;
    let in_features = (w_entry.shape[1] as u32) * 4;
    let weight = gpu.upload_raw_weights(
        Elem::U32,
        w_entry.shape.iter().product(),
        shard.bytes(w_entry),
    )?;
    let scales = gpu.upload_raw_weights(
        Elem::BF16,
        s_entry.shape.iter().product(),
        shard.bytes(s_entry),
    )?;
    let biases = gpu.upload_raw_weights(
        Elem::BF16,
        b_entry.shape.iter().product(),
        shard.bytes(b_entry),
    )?;
    Ok(Q8G64Weight {
        weight,
        scales,
        biases,
        out_features,
        in_features,
    })
}

/// Concatenates multiple row-major Q8G64 weights with the same `in_features` along `out_features`
/// (used to fuse Q+K+V and Gate+Up projections).
pub fn load_fused_q8_g64<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    shard: &Shard,
    index: &BTreeMap<&str, &TensorEntry>,
    prefixes: &[String],
) -> Result<Q8G64Weight<B>> {
    let mut w_bytes = Vec::new();
    let mut s_bytes = Vec::new();
    let mut b_bytes = Vec::new();
    let mut total_out = 0u32;
    let mut common_in = None;

    for prefix in prefixes {
        let w_key = format!("{prefix}.weight");
        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        let w_entry = index
            .get(w_key.as_str())
            .copied()
            .ok_or_else(|| Qwen3TtsError::Admission(format!("missing `{w_key}`")))?;
        let s_entry = index
            .get(s_key.as_str())
            .copied()
            .ok_or_else(|| Qwen3TtsError::Admission(format!("missing `{s_key}`")))?;
        let b_entry = index
            .get(b_key.as_str())
            .copied()
            .ok_or_else(|| Qwen3TtsError::Admission(format!("missing `{b_key}`")))?;

        let out_f = w_entry.shape[0] as u32;
        let in_f = (w_entry.shape[1] as u32) * 4;
        if let Some(ci) = common_in
            && ci != in_f
        {
            return Err(Qwen3TtsError::Shape(format!(
                "fused q8_g64 in_features mismatch: {ci} vs {in_f} at `{prefix}`"
            )));
        }
        common_in = Some(in_f);
        total_out += out_f;
        w_bytes.extend_from_slice(shard.bytes(w_entry));
        s_bytes.extend_from_slice(shard.bytes(s_entry));
        b_bytes.extend_from_slice(shard.bytes(b_entry));
    }

    let in_features =
        common_in.ok_or_else(|| Qwen3TtsError::Shape("empty fused q8_g64 list".into()))?;
    let weight = gpu.upload_raw_weights(
        Elem::U32,
        u64::from(total_out) * u64::from(in_features / 4),
        &w_bytes,
    )?;
    let scales = gpu.upload_raw_weights(
        Elem::BF16,
        u64::from(total_out) * u64::from(in_features / 64),
        &s_bytes,
    )?;
    let biases = gpu.upload_raw_weights(
        Elem::BF16,
        u64::from(total_out) * u64::from(in_features / 64),
        &b_bytes,
    )?;
    Ok(Q8G64Weight {
        weight,
        scales,
        biases,
        out_features: total_out,
        in_features,
    })
}

/// Repacks a PyTorch `Conv1d` weight `[C_out, C_in, K]` into `[K, C_out, C_in]`.
pub fn repack_conv1d_koc(w_ock: &[f32], c_out: usize, c_in: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; k * c_out * c_in];
    for co in 0..c_out {
        for ci in 0..c_in {
            for kt in 0..k {
                out[(kt * c_out + co) * c_in + ci] = w_ock[(co * c_in + ci) * k + kt];
            }
        }
    }
    out
}

/// Repacks a PyTorch `ConvTranspose1d` weight `[C_in, C_out, K]` (where `K = stride * max_taps`)
/// into polyphase `[stride, max_taps, C_out, C_in]` where `W_poly[phase, j, co, ci] = W[ci, co, phase + j*stride]`.
pub fn repack_conv_transpose1d_poly(
    w_iok: &[f32],
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
) -> Vec<f32> {
    assert_eq!(k % stride, 0, "k={k} must be a multiple of stride={stride}");
    let max_taps = k / stride;
    let mut out = vec![0.0f32; stride * max_taps * c_out * c_in];
    for phase in 0..stride {
        for j in 0..max_taps {
            let kt = phase + j * stride;
            for co in 0..c_out {
                for ci in 0..c_in {
                    out[((phase * max_taps + j) * c_out + co) * c_in + ci] =
                        w_iok[(ci * c_out + co) * k + kt];
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// CPU reference twins for unconditional tests
// ---------------------------------------------------------------------------

/// CPU reference twin for log-space `SnakeBeta(exp(alpha), exp(beta))` on `[C, T]`.
pub fn snake_beta_cpu(
    x: &[f32],
    alpha: &[f32],
    beta: &[f32],
    channels: usize,
    t_len: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), channels * t_len);
    assert_eq!(alpha.len(), channels);
    assert_eq!(beta.len(), channels);
    let mut out = vec![0.0f32; channels * t_len];
    for c in 0..channels {
        let a = alpha[c].exp();
        let inv_b = 1.0f32 / (beta[c].exp() + 1e-9f32);
        for t in 0..t_len {
            let v = x[c * t_len + t];
            let s = (v * a).sin();
            out[c * t_len + t] = v + inv_b * s * s;
        }
    }
    out
}

/// CPU reference twin for `CausalTransposeConv1d` (`pad=0, k = stride * max_taps, trim_right = k - stride`).
#[allow(clippy::too_many_arguments)]
pub fn causal_transpose_conv1d_cpu(
    x: &[f32],
    w_iok: &[f32],
    bias: Option<&[f32]>,
    c_in: usize,
    c_out: usize,
    t_in: usize,
    k: usize,
    stride: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), c_in * t_in);
    assert_eq!(w_iok.len(), c_in * c_out * k);
    let full_t = (t_in - 1) * stride + k;
    let trim_right = k - stride;
    let t_out = full_t - trim_right;
    assert_eq!(t_out, t_in * stride);

    let mut full = vec![0.0f32; c_out * full_t];
    if let Some(b) = bias {
        for co in 0..c_out {
            for to in 0..full_t {
                full[co * full_t + to] = b[co];
            }
        }
    }
    for ci in 0..c_in {
        for ti in 0..t_in {
            let xv = x[ci * t_in + ti];
            for co in 0..c_out {
                for kt in 0..k {
                    let to = ti * stride + kt;
                    full[co * full_t + to] += xv * w_iok[(ci * c_out + co) * k + kt];
                }
            }
        }
    }

    let mut out = vec![0.0f32; c_out * t_out];
    for co in 0..c_out {
        out[co * t_out..(co + 1) * t_out].copy_from_slice(&full[co * full_t..co * full_t + t_out]);
    }
    out
}
