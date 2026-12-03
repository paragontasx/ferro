//! Shared GPU execution context, Metal kernel wrappers, weight containers, and CPU math twins
//! for `tts-kokoro`.

use std::sync::Arc;

use audio_dsp::AudioDsp;
use audio_dsp::conv1d::{
    Conv1dPadding, Conv1dParams, ConvTranspose1dParams, conv_transpose1d_cpu, conv1d_cpu,
    fold_weight_norm_conv1d_with_eps,
};
use audio_dsp::lstm::{LstmStateCpu, LstmWeights, LstmWeightsCpu, bilstm_forward_cpu};
use gpu_rt::elem::host;
use gpu_rt::{
    Arg, Backend, BufKind, Elem, KernelDef, Lang, PipeCache, ScratchPool, TemplateValue, View,
};
use ops::{Ops, PlainWeight};
use safetensors_mmap::{Dtype, Shard, TensorEntry};

use crate::bill::KokoroPrecision;
use crate::error::{KokoroError, Result};

/// Weight-normalization epsilon pinned by K0 capture (`SUMMARY.md`).
pub const WEIGHT_NORM_EPS: f32 = 1e-7;

/// InstanceNorm1d / AdaLayerNorm epsilon pinned by K0 capture (`SUMMARY.md`).
pub const NORM_EPS: f32 = 1e-5;

/// Negative slope used in `text_encoder` and `AdainResBlk1d`.
pub const LEAKY_SLOPE_RESBLK: f32 = 0.2;

/// Negative slope used before upsample blocks in ISTFTNet `Generator`.
pub const LEAKY_SLOPE_GEN_UP: f32 = 0.1;

/// Negative slope used before `conv_post` in ISTFTNet `Generator`.
pub const LEAKY_SLOPE_GEN_POST: f32 = 0.01;

// ---------------------------------------------------------------------------
// Kernel definitions
// ---------------------------------------------------------------------------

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

const K_CONV1D_NAX_PADDED: Kdef = Kdef {
    name: "kokoro_conv1d_nax_padded",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n",
    body: include_str!("../msl/conv1d_nax_padded.metal"),
    inputs: &[
        "x",
        "w",
        "bias",
        "residual",
        "c_in",
        "c_out",
        "x_stride",
        "x_pad_left",
        "t_out",
        "k_size",
        "dilation",
        "pad_left",
    ],
    outputs: &["out"],
};

const K_CONV1D_NAX: Kdef = Kdef {
    name: "kokoro_conv1d_nax",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n",
    body: include_str!("../msl/conv1d_nax.metal"),
    inputs: &[
        "x", "w", "bias", "residual", "c_in", "c_out", "t_in", "t_out", "k_size", "stride",
        "dilation", "pad_left",
    ],
    outputs: &["out"],
};

const K_CONV1D_TILED: Kdef = Kdef {
    name: "kokoro_conv1d_tiled",
    header: "#include <metal_simdgroup_matrix>\n",
    body: include_str!("../msl/conv1d_tiled.metal"),
    inputs: &[
        "x", "w", "bias", "residual", "c_in", "c_out", "t_in", "t_out", "k_size", "stride",
        "dilation", "pad_left",
    ],
    outputs: &["out"],
};

const K_CONV1D_TILED_SMALL_T: Kdef = Kdef {
    name: "kokoro_conv1d_tiled_small_t",
    header: "#include <metal_simdgroup_matrix>\n",
    body: include_str!("../msl/conv1d_tiled_small_t.metal"),
    inputs: &[
        "x", "w", "bias", "residual", "c_in", "c_out", "t_in", "t_out", "k_size", "stride",
        "dilation", "pad_left",
    ],
    outputs: &["out"],
};

const K_CONV_TRANSPOSE1D_POLY: Kdef = Kdef {
    name: "kokoro_conv_transpose1d_poly",
    header: "#include <metal_simdgroup_matrix>\n",
    body: include_str!("../msl/conv_transpose1d_poly.metal"),
    inputs: &[
        "x", "w", "bias", "c_in", "c_out", "t_in", "t_out", "stride", "padding", "max_taps",
    ],
    outputs: &["out"],
};

const K_ADAIN_ACT: Kdef = Kdef {
    name: "kokoro_adain_act",
    header: "",
    body: include_str!("../msl/adain_act.metal"),
    inputs: &[
        "x",
        "style_gb",
        "alpha",
        "channels",
        "t_len",
        "eps",
        "slope",
        "out_pad_left",
        "out_stride",
    ],
    outputs: &["out"],
};

const K_ADALAYERNORM: Kdef = Kdef {
    name: "kokoro_adalayernorm",
    header: "",
    body: include_str!("../msl/adalayernorm.metal"),
    inputs: &[
        "x",
        "style_gb",
        "style_vec",
        "seq_len",
        "channels",
        "style_dim",
        "eps",
    ],
    outputs: &["out"],
};

const K_LAYER_NORM_CT_LEAKY: Kdef = Kdef {
    name: "kokoro_layer_norm_ct_leaky",
    header: "",
    body: include_str!("../msl/layer_norm_ct_leaky.metal"),
    inputs: &["x", "gamma", "beta", "channels", "seq_len", "eps", "slope"],
    outputs: &["out"],
};

const K_ADD_BIAS: Kdef = Kdef {
    name: "kokoro_add_bias",
    header: "",
    body: include_str!("../msl/add_bias.metal"),
    inputs: &["x", "bias", "rows", "cols"],
    outputs: &["out"],
};

const K_LEAKY_RELU: Kdef = Kdef {
    name: "kokoro_leaky_relu",
    header: "",
    body: include_str!("../msl/leaky_relu.metal"),
    inputs: &["x", "slope", "n"],
    outputs: &["out"],
};

const K_TRANSPOSE_2D: Kdef = Kdef {
    name: "kokoro_transpose_2d",
    header: "",
    body: include_str!("../msl/transpose_2d.metal"),
    inputs: &["x", "rows", "cols"],
    outputs: &["out"],
};

const K_RES_COMBINE: Kdef = Kdef {
    name: "kokoro_res_combine",
    header: "",
    body: include_str!("../msl/res_combine.metal"),
    inputs: &["a", "b", "scale", "n"],
    outputs: &["out"],
};

const K_AVG3: Kdef = Kdef {
    name: "kokoro_avg3",
    header: "",
    body: include_str!("../msl/avg3.metal"),
    inputs: &["a", "b", "c", "inv_k", "n"],
    outputs: &["out"],
};

const K_UPSAMPLE_2X: Kdef = Kdef {
    name: "kokoro_upsample_2x",
    header: "",
    body: include_str!("../msl/upsample_nearest_2x.metal"),
    inputs: &["x", "channels", "t_in"],
    outputs: &["out"],
};

const K_SLICE_PAD_T: Kdef = Kdef {
    name: "kokoro_slice_pad_t",
    header: "",
    body: include_str!("../msl/slice_pad_t.metal"),
    inputs: &["x", "channels", "t_in", "t_out"],
    outputs: &["out"],
};

const K_CONCAT_STYLE_ROWS: Kdef = Kdef {
    name: "kokoro_concat_style_rows",
    header: "",
    body: include_str!("../msl/concat_style_rows.metal"),
    inputs: &["x", "style_vec", "seq_len", "channels", "style_dim"],
    outputs: &["out"],
};

const K_GATHER_ALIGN: Kdef = Kdef {
    name: "kokoro_gather_align",
    header: "",
    body: include_str!("../msl/gather_align.metal"),
    inputs: &["src", "indices", "channels", "l_in", "t_out"],
    outputs: &["out"],
};

// ---------------------------------------------------------------------------
// KokoroGpu context
// ---------------------------------------------------------------------------

/// Detects Apple M5+ Metal 4 NAX (`mpp::tensor_ops::matmul2d`) hardware from `Backend::caps()`.
/// Overrideable via `HIVE_KOKORO_NAX=0` for testing the `simdgroup_matrix` fallback path.
fn detect_nax(arch: &str, os: (u32, u32, u32)) -> bool {
    if let Ok(v) = std::env::var("HIVE_KOKORO_NAX")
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

/// Shared GPU runtime handle holding `Ops`, `AudioDsp`, `ScratchPool`, and Kokoro's custom MSL
/// pipeline cache.
pub struct KokoroGpu<B: Backend> {
    pub backend: Arc<B>,
    pub pool: ScratchPool<B>,
    pub ops: Ops<B>,
    pub dsp: AudioDsp<B>,
    pub has_nax: bool,
    pipes: PipeCache<B>,
}

impl<B: Backend> KokoroGpu<B> {
    pub fn new(backend: Arc<B>) -> Result<Self> {
        let caps = backend.caps();
        let has_nax = detect_nax(&caps.arch_name, caps.os_version);
        let pool = ScratchPool::fine();
        let ops = Ops::new(Arc::clone(&backend), pool.clone())?;
        let dsp = AudioDsp::new(Arc::clone(&backend), pool.clone());
        let pipes = PipeCache::new(Arc::clone(&backend));
        Ok(KokoroGpu {
            backend,
            pool,
            ops,
            dsp,
            has_nax,
            pipes,
        })
    }

    pub fn scratch(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        if len == 0 {
            return Err(KokoroError::Shape("zero-length scratch view".into()));
        }
        Ok(self.pool.view(&self.backend, batch, elem, len)?)
    }

    /// Uploads `vals` as a `BufKind::Weights` view of `elem`.
    pub fn upload_weights(&self, elem: Elem, vals: &[f32]) -> Result<View<B>> {
        let bytes = host::encode_f32(elem, vals);
        let buf = self.backend.alloc(bytes.len() as u64, BufKind::Weights)?;
        self.backend.write(&buf, 0, &bytes)?;
        Ok(View::new(buf, elem, vals.len() as u64))
    }

    /// Uploads `vals` as a `BufKind::Scratch` F32 view.
    pub fn upload_scratch_f32(&self, vals: &[f32]) -> Result<View<B>> {
        let bytes = host::encode_f32(Elem::F32, vals);
        let buf = self.backend.alloc(bytes.len() as u64, BufKind::Scratch)?;
        self.backend.write(&buf, 0, &bytes)?;
        Ok(View::new(buf, Elem::F32, vals.len() as u64))
    }

    /// Uploads `vals` as a `BufKind::Scratch` U32 view.
    pub fn upload_scratch_u32(&self, vals: &[u32]) -> Result<View<B>> {
        let bytes = host::u32_bytes(vals);
        let buf = self.backend.alloc(bytes.len() as u64, BufKind::Scratch)?;
        self.backend.write(&buf, 0, &bytes)?;
        Ok(View::new(buf, Elem::U32, vals.len() as u64))
    }

    /// Reads an F32/BF16/F16 GPU view back to host `Vec<f32>`.
    pub fn read_f32(&self, v: &View<B>) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; v.bytes() as usize];
        self.backend.read(&v.buf, v.offset, &mut raw)?;
        Ok(host::decode_f32(v.elem, &raw))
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

    // -- Primitive dispatches -----------------------------------------------

    /// `out = x @ W^T + bias` where `x: [rows, in_dim]`, `w: [out_dim, in_dim]`.
    pub fn linear(
        &self,
        batch: &mut B::Batch,
        lin: &LinearGpu<B>,
        x: &View<B>,
        rows: usize,
        out: &View<B>,
    ) -> Result<()> {
        let r = rows as u32;
        if let Some(bias) = &lin.bias {
            let tmp = self.scratch(batch, Elem::F32, (rows * lin.out_features) as u64)?;
            self.ops.matmul(batch, &lin.weight, x, r, &tmp)?;
            self.add_bias(batch, &tmp, bias, rows, lin.out_features, false, out)
        } else {
            self.ops.matmul(batch, &lin.weight, x, r, out)?;
            Ok(())
        }
    }

    /// `out = GELU_tanh(x @ W^T + bias)` for ALBERT FFN.
    pub fn linear_gelu(
        &self,
        batch: &mut B::Batch,
        lin: &LinearGpu<B>,
        x: &View<B>,
        rows: usize,
        out: &View<B>,
    ) -> Result<()> {
        let r = rows as u32;
        let tmp = self.scratch(batch, Elem::F32, (rows * lin.out_features) as u64)?;
        self.ops.matmul(batch, &lin.weight, x, r, &tmp)?;
        let bias = lin
            .bias
            .as_ref()
            .ok_or_else(|| KokoroError::Shape("linear_gelu requires bias".into()))?;
        self.add_bias(batch, &tmp, bias, rows, lin.out_features, true, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_bias(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        bias: &View<B>,
        rows: usize,
        cols: usize,
        apply_gelu: bool,
        out: &View<B>,
    ) -> Result<()> {
        let n = (rows * cols) as u32;
        let p = self.pipe(
            &K_ADD_BIAS,
            &[
                ("OutT", TemplateValue::Type(out.elem)),
                ("APPLY_GELU", TemplateValue::Bool(apply_gelu)),
            ],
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
            [n, 1, 1],
            [256, 1, 1],
        )
    }

    pub fn leaky_relu(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        slope: f32,
        out: &View<B>,
    ) -> Result<()> {
        let n = x.len as u32;
        let p = self.pipe(
            &K_LEAKY_RELU,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[(x.elem, false), (Elem::F32, true), (Elem::U32, true)],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_LEAKY_RELU,
            &p,
            &[Arg::Buf(x), Arg::scalar_f32(slope), Arg::scalar_u32(n)],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )
    }

    /// Transposes `x[rows, cols]` -> `out[cols, rows]`.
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
            [16, 16, 1],
        )
    }

    /// `out = (a + b) * scale`.
    pub fn res_combine(
        &self,
        batch: &mut B::Batch,
        a: &View<B>,
        b: &View<B>,
        scale: f32,
        out: &View<B>,
    ) -> Result<()> {
        let n = a.len as u32;
        let p = self.pipe(
            &K_RES_COMBINE,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (a.elem, false),
                (b.elem, false),
                (Elem::F32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_RES_COMBINE,
            &p,
            &[
                Arg::Buf(a),
                Arg::Buf(b),
                Arg::scalar_f32(scale),
                Arg::scalar_u32(n),
            ],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )
    }

    /// `out = (a + b + c) * inv_k`.
    #[allow(clippy::too_many_arguments)]
    pub fn avg3(
        &self,
        batch: &mut B::Batch,
        a: &View<B>,
        b: &View<B>,
        c: &View<B>,
        inv_k: f32,
        out: &View<B>,
    ) -> Result<()> {
        let n = a.len as u32;
        let p = self.pipe(
            &K_AVG3,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (a.elem, false),
                (b.elem, false),
                (c.elem, false),
                (Elem::F32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_AVG3,
            &p,
            &[
                Arg::Buf(a),
                Arg::Buf(b),
                Arg::Buf(c),
                Arg::scalar_f32(inv_k),
                Arg::scalar_u32(n),
            ],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )
    }

    /// Nearest-neighbor 2× upsample `[C, T] -> [C, 2*T]`.
    pub fn upsample_nearest_2x(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        channels: usize,
        t_in: usize,
        out: &View<B>,
    ) -> Result<()> {
        let t_out = (t_in * 2) as u32;
        let p = self.pipe(
            &K_UPSAMPLE_2X,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[(x.elem, false), (Elem::U32, true), (Elem::U32, true)],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_UPSAMPLE_2X,
            &p,
            &[
                Arg::Buf(x),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(t_in as u32),
            ],
            &[out],
            [t_out, channels as u32, 1],
            [64, 4, 1],
        )
    }

    /// Drops the first sample along time (`[1:]`) when `mode = 0`, or prepends one zero sample
    /// on the left when `mode = 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_pad_t(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        channels: usize,
        t_in: usize,
        t_out: usize,
        mode: i32,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_SLICE_PAD_T,
            &[
                ("OutT", TemplateValue::Type(out.elem)),
                ("MODE", TemplateValue::Int(mode)),
            ],
            &[
                (x.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_SLICE_PAD_T,
            &p,
            &[
                Arg::Buf(x),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(t_in as u32),
                Arg::scalar_u32(t_out as u32),
            ],
            &[out],
            [t_out as u32, channels as u32, 1],
            [64, 4, 1],
        )
    }

    /// Concatenates `style_vec[S]` to every row of `x[L, C]` -> `out[L, C + S]`.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_style_rows(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        style_vec: &View<B>,
        seq_len: usize,
        channels: usize,
        style_dim: usize,
        out: &View<B>,
    ) -> Result<()> {
        let stride = (channels + style_dim) as u32;
        let p = self.pipe(
            &K_CONCAT_STYLE_ROWS,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (x.elem, false),
                (style_vec.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_CONCAT_STYLE_ROWS,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(style_vec),
                Arg::scalar_u32(seq_len as u32),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(style_dim as u32),
            ],
            &[out],
            [stride, seq_len as u32, 1],
            [64, 4, 1],
        )
    }

    /// Monotonic alignment gather: `out[c, t] = src[c, indices[t]]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_align(
        &self,
        batch: &mut B::Batch,
        src: &View<B>,
        indices: &View<B>,
        channels: usize,
        l_in: usize,
        t_out: usize,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_GATHER_ALIGN,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (src.elem, false),
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_GATHER_ALIGN,
            &p,
            &[
                Arg::Buf(src),
                Arg::Buf(indices),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(l_in as u32),
                Arg::scalar_u32(t_out as u32),
            ],
            &[out],
            [t_out as u32, channels as u32, 1],
            [64, 4, 1],
        )
    }

    /// Concatenates channel-first tensors `[C_i, T]` along the channel axis into `[sum(C_i), T]`.
    pub fn concat_channels(
        &self,
        batch: &mut B::Batch,
        parts: &[&View<B>],
        out: &View<B>,
    ) -> Result<()> {
        let mut off = 0u64;
        for &part in parts {
            let dst = out.slice(off, part.len);
            self.ops.copy(batch, part, &dst)?;
            off += part.len;
        }
        Ok(())
    }

    /// Channel-wise LayerNorm + LeakyReLU(slope) on `x[C, L]` (used by `text_encoder`).
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_ct_leaky(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        gamma: &View<B>,
        beta: &View<B>,
        channels: usize,
        seq_len: usize,
        eps: f32,
        slope: f32,
        out: &View<B>,
    ) -> Result<()> {
        let p = self.pipe(
            &K_LAYER_NORM_CT_LEAKY,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (x.elem, false),
                (gamma.elem, false),
                (beta.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_LAYER_NORM_CT_LEAKY,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(gamma),
                Arg::Buf(beta),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(seq_len as u32),
                Arg::scalar_f32(eps),
                Arg::scalar_f32(slope),
            ],
            &[out],
            [(seq_len as u32) * 256, 1, 1],
            [256, 1, 1],
        )
    }

    /// Fused AdaLayerNorm on `x[L, C]` with `style_gb[2*C]`, optionally appending `style_vec[S]`
    /// to write `out[L, C + S]`.
    #[allow(clippy::too_many_arguments)]
    pub fn adalayernorm(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        style_gb: &View<B>,
        style_vec: Option<&View<B>>,
        seq_len: usize,
        channels: usize,
        style_dim: usize,
        eps: f32,
        out: &View<B>,
    ) -> Result<()> {
        let concat = style_vec.is_some();
        let sv = style_vec.unwrap_or(style_gb);
        let p = self.pipe(
            &K_ADALAYERNORM,
            &[
                ("OutT", TemplateValue::Type(out.elem)),
                ("CONCAT_STYLE", TemplateValue::Bool(concat)),
            ],
            &[
                (x.elem, false),
                (style_gb.elem, false),
                (sv.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_ADALAYERNORM,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(style_gb),
                Arg::Buf(sv),
                Arg::scalar_u32(seq_len as u32),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(style_dim as u32),
                Arg::scalar_f32(eps),
            ],
            &[out],
            [(seq_len as u32) * 256, 1, 1],
            [256, 1, 1],
        )
    }

    /// Fused AdaIN1d + activation on `x[C, T]`.
    /// `act_mode`: `0` = identity, `1` = LeakyReLU(`slope`), `2` = Snake(`alpha`).
    #[allow(clippy::too_many_arguments)]
    pub fn adain_act(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        style_gb: &View<B>,
        alpha: Option<&View<B>>,
        channels: usize,
        t_len: usize,
        eps: f32,
        slope: f32,
        act_mode: i32,
        out: &View<B>,
    ) -> Result<()> {
        self.adain_act_padded(
            batch, x, style_gb, alpha, channels, t_len, eps, slope, act_mode, 0, t_len, out,
        )
    }

    /// Fused AdaIN1d + activation writing into a zero-padded `[C, out_stride]` buffer with
    /// `out_pad_left` leading zeros and `out_stride - out_pad_left - t_len` trailing zeros.
    #[allow(clippy::too_many_arguments)]
    pub fn adain_act_padded(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        style_gb: &View<B>,
        alpha: Option<&View<B>>,
        channels: usize,
        t_len: usize,
        eps: f32,
        slope: f32,
        act_mode: i32,
        out_pad_left: usize,
        out_stride: usize,
        out: &View<B>,
    ) -> Result<()> {
        let a_view = alpha.unwrap_or(style_gb);
        let padded = out_pad_left > 0 || out_stride != t_len;
        let p = self.pipe(
            &K_ADAIN_ACT,
            &[
                ("OutT", TemplateValue::Type(out.elem)),
                ("ACT_MODE", TemplateValue::Int(act_mode)),
                ("PADDED_OUT", TemplateValue::Bool(padded)),
            ],
            &[
                (x.elem, false),
                (style_gb.elem, false),
                (a_view.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        self.launch(
            batch,
            &K_ADAIN_ACT,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(style_gb),
                Arg::Buf(a_view),
                Arg::scalar_u32(channels as u32),
                Arg::scalar_u32(t_len as u32),
                Arg::scalar_f32(eps),
                Arg::scalar_f32(slope),
                Arg::scalar_u32(out_pad_left as u32),
                Arg::scalar_u32(out_stride as u32),
            ],
            &[out],
            [(channels as u32) * 256, 1, 1],
            [256, 1, 1],
        )
    }

    /// Zero-threadgroup-memory Metal 4 NAX Conv1d on pre-padded stride-1 activations
    /// `x [C_in, x_stride]` (valid samples at `[x_pad_left .. x_pad_left + t_len)`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_nax_padded(
        &self,
        batch: &mut B::Batch,
        conv: &Conv1dGpu<B>,
        x_padded: &View<B>,
        x_stride: usize,
        x_pad_left: usize,
        t_out: usize,
        residual: Option<&View<B>>,
        out: &View<B>,
    ) -> Result<()> {
        let p = &conv.params;
        debug_assert!(self.has_nax && conv.koc_packed && p.stride == 1);
        let (has_bias, b_view) = match &conv.bias {
            Some(b) => (true, b),
            None => (false, x_padded),
        };
        let (has_res, res_view) = match residual {
            Some(r) => (true, r),
            None => (false, x_padded),
        };
        let (tm, tn, nsg): (i32, i32, i32) = if t_out <= 256 {
            (32, 32, 4)
        } else if p.c_out >= 128 && t_out >= 4096 {
            (64, 64, 4)
        } else if p.c_out >= 64 {
            (32, 64, 2)
        } else {
            (32, 64, 4)
        };
        let pipe = self.pipe(
            &K_CONV1D_NAX_PADDED,
            &[
                ("WT", TemplateValue::Type(conv.weight.elem)),
                ("XT", TemplateValue::Type(x_padded.elem)),
                ("TM", TemplateValue::Int(tm)),
                ("TN", TemplateValue::Int(tn)),
                ("NSG", TemplateValue::Int(nsg)),
                ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                ("HAS_RESIDUAL", TemplateValue::Bool(has_res)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (x_padded.elem, false),
                (conv.weight.elem, false),
                (b_view.elem, false),
                (res_view.elem, false),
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
        let t_tiles = (t_out as u32).div_ceil(tn as u32);
        let c_tiles = (p.c_out as u32).div_ceil(tm as u32);
        let tg = (nsg as u32) * 32;
        self.launch(
            batch,
            &K_CONV1D_NAX_PADDED,
            &pipe,
            &[
                Arg::Buf(x_padded),
                Arg::Buf(&conv.weight),
                Arg::Buf(b_view),
                Arg::Buf(res_view),
                Arg::scalar_u32(p.c_in as u32),
                Arg::scalar_u32(p.c_out as u32),
                Arg::scalar_u32(x_stride as u32),
                Arg::scalar_u32(x_pad_left as u32),
                Arg::scalar_u32(t_out as u32),
                Arg::scalar_u32(p.kernel_size as u32),
                Arg::scalar_u32(p.dilation as u32),
                Arg::scalar_u32(p.padding.pad_left() as u32),
            ],
            &[out],
            [t_tiles * tg, c_tiles, 1],
            [tg, 1, 1],
        )
    }

    /// Fast Conv1d dispatch: uses `simdgroup_matrix` tiled kernel for dense (`groups == 1`,
    /// zero-padded, `c_out >= 16`, `c_in >= 16`) layers with `[K, C_out, C_in]` packed weights,
    /// and falls back to `audio_dsp::conv1d` for tiny/grouped layers (like `F0_conv`, `N_conv`,
    /// `F0_proj`, `N_proj`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &self,
        batch: &mut B::Batch,
        conv: &Conv1dGpu<B>,
        x: &View<B>,
        t_in: usize,
        out: &View<B>,
    ) -> Result<()> {
        self.conv1d_with_residual(batch, conv, x, t_in, None, out)
    }

    /// Fast Conv1d dispatch with optional fused elementwise residual addition
    /// (`out = conv1d(x) + residual`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_with_residual(
        &self,
        batch: &mut B::Batch,
        conv: &Conv1dGpu<B>,
        x: &View<B>,
        t_in: usize,
        residual: Option<&View<B>>,
        out: &View<B>,
    ) -> Result<()> {
        let p = &conv.params;
        if conv.koc_packed {
            let t_out = p.output_len(t_in)?;
            let (has_bias, b_view) = match &conv.bias {
                Some(b) => (true, b),
                None => (false, x),
            };
            let (has_res, res_view) = match residual {
                Some(r) => (true, r),
                None => (false, x),
            };
            if self.has_nax && conv.weight.elem == Elem::BF16 {
                // On Apple M5+ NAX with BF16 weights, stream directly into mpp::tensor_ops::matmul2d.
                // Convert F32 activations to F16 once if not already F16.
                let x_owned;
                let x_in = if x.elem != Elem::F16 {
                    x_owned = self.scratch(batch, Elem::F16, x.len)?;
                    self.ops.cast(batch, x, &x_owned)?;
                    &x_owned
                } else {
                    x
                };
                let (tm, tn): (i32, i32) = if t_out <= 256 {
                    (32, 32)
                } else if p.c_out >= 64 {
                    (64, 64)
                } else {
                    (32, 64)
                };
                let nsg: i32 = 4;
                let pipe = self.pipe(
                    &K_CONV1D_NAX,
                    &[
                        ("WT", TemplateValue::Type(conv.weight.elem)),
                        ("XT", TemplateValue::Type(x_in.elem)),
                        ("TM", TemplateValue::Int(tm)),
                        ("TN", TemplateValue::Int(tn)),
                        ("NSG", TemplateValue::Int(nsg)),
                        ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                        ("HAS_RESIDUAL", TemplateValue::Bool(has_res)),
                        ("OutT", TemplateValue::Type(out.elem)),
                    ],
                    &[
                        (x_in.elem, false),
                        (conv.weight.elem, false),
                        (b_view.elem, false),
                        (res_view.elem, false),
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
                let t_tiles = (t_out as u32).div_ceil(tn as u32);
                let c_tiles = (p.c_out as u32).div_ceil(tm as u32);
                let tg = (nsg as u32) * 32;
                return self.launch(
                    batch,
                    &K_CONV1D_NAX,
                    &pipe,
                    &[
                        Arg::Buf(x_in),
                        Arg::Buf(&conv.weight),
                        Arg::Buf(b_view),
                        Arg::Buf(res_view),
                        Arg::scalar_u32(p.c_in as u32),
                        Arg::scalar_u32(p.c_out as u32),
                        Arg::scalar_u32(t_in as u32),
                        Arg::scalar_u32(t_out as u32),
                        Arg::scalar_u32(p.kernel_size as u32),
                        Arg::scalar_u32(p.stride as u32),
                        Arg::scalar_u32(p.dilation as u32),
                        Arg::scalar_u32(p.padding.pad_left() as u32),
                    ],
                    &[out],
                    [t_tiles * tg, c_tiles, 1],
                    [tg, 1, 1],
                );
            }
            let use_fp16_mma = conv.weight.elem == Elem::BF16;
            let ins = [
                (x.elem, false),
                (conv.weight.elem, false),
                (b_view.elem, false),
                (res_view.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ];
            let args = [
                Arg::Buf(x),
                Arg::Buf(&conv.weight),
                Arg::Buf(b_view),
                Arg::Buf(res_view),
                Arg::scalar_u32(p.c_in as u32),
                Arg::scalar_u32(p.c_out as u32),
                Arg::scalar_u32(t_in as u32),
                Arg::scalar_u32(t_out as u32),
                Arg::scalar_u32(p.kernel_size as u32),
                Arg::scalar_u32(p.stride as u32),
                Arg::scalar_u32(p.dilation as u32),
                Arg::scalar_u32(p.padding.pad_left() as u32),
            ];
            if t_out <= 256 {
                let pipe = self.pipe(
                    &K_CONV1D_TILED_SMALL_T,
                    &[
                        ("OutT", TemplateValue::Type(out.elem)),
                        ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                        ("HAS_RESIDUAL", TemplateValue::Bool(has_res)),
                        ("USE_FP16_MMA", TemplateValue::Bool(use_fp16_mma)),
                    ],
                    &ins,
                    &[out.elem],
                )?;
                let t_tiles = (t_out as u32).div_ceil(32);
                let c_tiles = (p.c_out as u32).div_ceil(32);
                self.launch(
                    batch,
                    &K_CONV1D_TILED_SMALL_T,
                    &pipe,
                    &args,
                    &[out],
                    [t_tiles * 128, c_tiles, 1],
                    [128, 1, 1],
                )
            } else {
                let pipe = self.pipe(
                    &K_CONV1D_TILED,
                    &[
                        ("OutT", TemplateValue::Type(out.elem)),
                        ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                        ("HAS_RESIDUAL", TemplateValue::Bool(has_res)),
                        ("USE_FP16_MMA", TemplateValue::Bool(use_fp16_mma)),
                    ],
                    &ins,
                    &[out.elem],
                )?;
                let t_tiles = (t_out as u32).div_ceil(64);
                let c_tiles = (p.c_out as u32).div_ceil(32);
                self.launch(
                    batch,
                    &K_CONV1D_TILED,
                    &pipe,
                    &args,
                    &[out],
                    [t_tiles * 128, c_tiles, 1],
                    [128, 1, 1],
                )
            }
        } else if let Some(res) = residual {
            let tmp = self.scratch(batch, out.elem, out.len)?;
            self.dsp
                .conv1d(batch, x, t_in, &conv.weight, conv.bias.as_ref(), p, &tmp)?;
            self.ops.add(batch, &tmp, res, out)?;
            Ok(())
        } else {
            self.dsp
                .conv1d(batch, x, t_in, &conv.weight, conv.bias.as_ref(), p, out)?;
            Ok(())
        }
    }

    /// Fast ConvTranspose1d dispatch: uses polyphase `simdgroup_matrix` tiled kernel for dense
    /// (`groups == 1`, `dilation == 1`, `c_out >= 16`, `c_in >= 16`) layers, falling back to
    /// `audio_dsp::conv_transpose1d` for depthwise/tiny layers.
    pub fn conv_transpose1d(
        &self,
        batch: &mut B::Batch,
        conv: &ConvTranspose1dGpu<B>,
        x: &View<B>,
        t_in: usize,
        out: &View<B>,
    ) -> Result<()> {
        let p = &conv.params;
        if conv.polyphase_taps > 0 {
            let t_out = p.output_len(t_in)?;
            let (has_bias, b_view) = match &conv.bias {
                Some(b) => (true, b),
                None => (false, x),
            };
            let pipe = self.pipe(
                &K_CONV_TRANSPOSE1D_POLY,
                &[
                    ("OutT", TemplateValue::Type(out.elem)),
                    ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                ],
                &[
                    (x.elem, false),
                    (conv.weight.elem, false),
                    (b_view.elem, false),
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
            let q_count = (t_out as u32).div_ceil(p.stride as u32);
            let q_tiles = q_count.div_ceil(64);
            let c_tiles = (p.c_out as u32).div_ceil(32);
            self.launch(
                batch,
                &K_CONV_TRANSPOSE1D_POLY,
                &pipe,
                &[
                    Arg::Buf(x),
                    Arg::Buf(&conv.weight),
                    Arg::Buf(b_view),
                    Arg::scalar_u32(p.c_in as u32),
                    Arg::scalar_u32(p.c_out as u32),
                    Arg::scalar_u32(t_in as u32),
                    Arg::scalar_u32(t_out as u32),
                    Arg::scalar_u32(p.stride as u32),
                    Arg::scalar_u32(p.padding as u32),
                    Arg::scalar_u32(conv.polyphase_taps as u32),
                ],
                &[out],
                [q_tiles * 128, c_tiles, p.stride as u32],
                [128, 1, 1],
            )
        } else {
            self.dsp
                .conv_transpose1d(batch, x, t_in, &conv.weight, conv.bias.as_ref(), p, out)?;
            Ok(())
        }
    }

    /// Runs a 1-layer BiLSTM `[seq_len, input_size] -> [seq_len, 2 * hidden_size]` from zero state.
    pub fn bilstm(
        &self,
        batch: &mut B::Batch,
        lstm: &BiLstmGpu<B>,
        x: &View<B>,
        seq_len: usize,
        out: &View<B>,
    ) -> Result<()> {
        let h = lstm.hidden_size as u64;
        let fh = self.scratch(batch, Elem::F32, h)?;
        let fc = self.scratch(batch, Elem::F32, h)?;
        let bh = self.scratch(batch, Elem::F32, h)?;
        let bc = self.scratch(batch, Elem::F32, h)?;
        let fwd = LstmWeights {
            input_size: lstm.input_size,
            hidden_size: lstm.hidden_size,
            w_ih: &lstm.w_ih_fwd,
            w_hh: &lstm.w_hh_fwd,
            b_ih: Some(&lstm.b_ih_fwd),
            b_hh: Some(&lstm.b_hh_fwd),
        };
        let bwd = LstmWeights {
            input_size: lstm.input_size,
            hidden_size: lstm.hidden_size,
            w_ih: &lstm.w_ih_bwd,
            w_hh: &lstm.w_hh_bwd,
            b_ih: Some(&lstm.b_ih_bwd),
            b_hh: Some(&lstm.b_hh_bwd),
        };
        self.dsp.bilstm_forward(
            batch, &fwd, &bwd, x, seq_len, None, None, None, None, out, &fh, &fc, &bh, &bc,
        )?;
        Ok(())
    }

    /// Runs an `AdainResBlk1d` block on GPU: `x [dim_in, T]`, `s [style_dim]` -> `[dim_out, T']`.
    pub fn adain_resblk1d(
        &self,
        batch: &mut B::Batch,
        blk: &AdainResBlk1dGpu<B>,
        x: &View<B>,
        t_in: usize,
        style: &View<B>,
    ) -> Result<(View<B>, usize)> {
        let t_out = if blk.pool.is_some() { t_in * 2 } else { t_in };

        // Residual path: norm1 + LeakyReLU(0.2)
        let gb1 = self.scratch(batch, Elem::F32, (2 * blk.dim_in) as u64)?;
        self.linear(batch, &blk.norm1_fc, style, 1, &gb1)?;
        let h1 = self.scratch(batch, Elem::F32, (blk.dim_in * t_in) as u64)?;
        self.adain_act(
            batch,
            x,
            &gb1,
            None,
            blk.dim_in,
            t_in,
            NORM_EPS,
            LEAKY_SLOPE_RESBLK,
            1,
            &h1,
        )?;

        // Optional depthwise ConvTranspose1d upsample + [1:] trim
        let h_up = if let Some(pool) = &blk.pool {
            let t_pool = pool.params.output_len(t_in)?;
            let raw = self.scratch(batch, Elem::F32, (blk.dim_in * t_pool) as u64)?;
            self.conv_transpose1d(batch, pool, &h1, t_in, &raw)?;
            let trimmed = self.scratch(batch, Elem::F32, (blk.dim_in * t_out) as u64)?;
            self.slice_pad_t(batch, &raw, blk.dim_in, t_pool, t_out, 0, &trimmed)?;
            trimmed
        } else {
            h1
        };

        // conv1 -> norm2 + LeakyReLU(0.2) -> conv2
        let c1 = self.scratch(batch, Elem::F32, (blk.dim_out * t_out) as u64)?;
        self.conv1d(batch, &blk.conv1, &h_up, t_out, &c1)?;

        let gb2 = self.scratch(batch, Elem::F32, (2 * blk.dim_out) as u64)?;
        self.linear(batch, &blk.norm2_fc, style, 1, &gb2)?;
        let h2 = self.scratch(batch, Elem::F32, (blk.dim_out * t_out) as u64)?;
        self.adain_act(
            batch,
            &c1,
            &gb2,
            None,
            blk.dim_out,
            t_out,
            NORM_EPS,
            LEAKY_SLOPE_RESBLK,
            1,
            &h2,
        )?;

        let res = self.scratch(batch, Elem::F32, (blk.dim_out * t_out) as u64)?;
        self.conv1d(batch, &blk.conv2, &h2, t_out, &res)?;

        // Shortcut path: optional 2x nearest upsample -> optional conv1x1
        let sc_up = if blk.pool.is_some() {
            let up = self.scratch(batch, Elem::F32, (blk.dim_in * t_out) as u64)?;
            self.upsample_nearest_2x(batch, x, blk.dim_in, t_in, &up)?;
            up
        } else {
            x.clone()
        };
        let sc = if let Some(conv1x1) = &blk.conv1x1 {
            let proj = self.scratch(batch, Elem::F32, (blk.dim_out * t_out) as u64)?;
            self.conv1d(batch, conv1x1, &sc_up, t_out, &proj)?;
            proj
        } else {
            sc_up
        };

        let out = self.scratch(batch, Elem::F32, (blk.dim_out * t_out) as u64)?;
        let inv_sqrt2 = 1.0_f32 / std::f32::consts::SQRT_2;
        self.res_combine(batch, &res, &sc, inv_sqrt2, &out)?;
        Ok((out, t_out))
    }
}

// ---------------------------------------------------------------------------
// Reusable GPU weight structs & Shard loader
// ---------------------------------------------------------------------------

pub struct LinearGpu<B: Backend> {
    pub in_features: usize,
    pub out_features: usize,
    pub weight: PlainWeight<B>,
    pub bias: Option<View<B>>,
}

pub struct Conv1dGpu<B: Backend> {
    pub params: Conv1dParams,
    /// When `koc_packed` is true, layout is `[K, C_out, C_in]`; otherwise `[C_out, C_in / groups, K]`.
    pub weight: View<B>,
    pub bias: Option<View<B>>,
    pub koc_packed: bool,
}

impl<B: Backend> Conv1dGpu<B> {
    /// Builds a `Conv1dGpu` from PyTorch `[C_out, C_in / groups, K]` weights, automatically
    /// repacking to `[K, C_out, C_in]` when eligible for the tiled `simdgroup_matrix` kernel.
    pub fn from_oik(
        gpu: &KokoroGpu<B>,
        params: Conv1dParams,
        w_oik: &[f32],
        bias: Option<View<B>>,
        elem: Elem,
    ) -> Result<Self> {
        let use_tiled = params.groups == 1
            && !params.padding.is_reflect()
            && params.c_out >= 16
            && params.c_in >= 16;
        let weight = if use_tiled {
            let packed = pack_conv1d_koc(w_oik, params.c_out, params.c_in, params.kernel_size);
            gpu.upload_weights(elem, &packed)?
        } else {
            gpu.upload_weights(elem, w_oik)?
        };
        Ok(Conv1dGpu {
            params,
            weight,
            bias,
            koc_packed: use_tiled,
        })
    }
}

pub struct ConvTranspose1dGpu<B: Backend> {
    pub params: ConvTranspose1dParams,
    /// When `polyphase_taps > 0`, layout is `[stride, polyphase_taps, C_out, C_in]`;
    /// otherwise PyTorch `[C_in, C_out / groups, K]`.
    pub weight: View<B>,
    pub bias: Option<View<B>>,
    pub polyphase_taps: usize,
}

impl<B: Backend> ConvTranspose1dGpu<B> {
    /// Builds a `ConvTranspose1dGpu` from PyTorch `[C_in, C_out / groups, K]` weights,
    /// automatically repacking to polyphase `[stride, max_taps, C_out, C_in]` when eligible
    /// for the polyphase `simdgroup_matrix` kernel.
    pub fn from_iok(
        gpu: &KokoroGpu<B>,
        params: ConvTranspose1dParams,
        w_iok: &[f32],
        bias: Option<View<B>>,
        elem: Elem,
    ) -> Result<Self> {
        let use_poly =
            params.groups == 1 && params.dilation == 1 && params.c_out >= 16 && params.c_in >= 16;
        let (weight, polyphase_taps) = if use_poly {
            let (packed, taps) = pack_conv_transpose1d_polyphase(
                w_iok,
                params.c_in,
                params.c_out,
                params.kernel_size,
                params.stride,
                params.padding,
            );
            (gpu.upload_weights(elem, &packed)?, taps)
        } else {
            (gpu.upload_weights(elem, w_iok)?, 0)
        };
        Ok(ConvTranspose1dGpu {
            params,
            weight,
            bias,
            polyphase_taps,
        })
    }
}

/// Repacks Conv1d weights from `[C_out, C_in, K]` to `[K, C_out, C_in]` for coalesced K-tiles.
fn pack_conv1d_koc(w_oik: &[f32], c_out: usize, c_in: usize, k_size: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; k_size * c_out * c_in];
    for co in 0..c_out {
        for ci in 0..c_in {
            let src_base = (co * c_in + ci) * k_size;
            for kt in 0..k_size {
                out[(kt * c_out + co) * c_in + ci] = w_oik[src_base + kt];
            }
        }
    }
    out
}

/// Repacks ConvTranspose1d weights from `[C_in, C_out, K]` to polyphase `[stride, max_taps, C_out, C_in]`.
fn pack_conv_transpose1d_polyphase(
    w_iok: &[f32],
    c_in: usize,
    c_out: usize,
    k_size: usize,
    stride: usize,
    padding: usize,
) -> (Vec<f32>, usize) {
    let max_taps = k_size.div_ceil(stride);
    let mut out = vec![0.0_f32; stride * max_taps * c_out * c_in];
    for r in 0..stride {
        let k0 = (r + padding) % stride;
        for j in 0..max_taps {
            let k = k0 + j * stride;
            if k >= k_size {
                continue;
            }
            let dst_tap = (r * max_taps + j) * c_out * c_in;
            for co in 0..c_out {
                let dst_row = dst_tap + co * c_in;
                for ci in 0..c_in {
                    out[dst_row + ci] = w_iok[(ci * c_out + co) * k_size + k];
                }
            }
        }
    }
    (out, max_taps)
}

pub struct BiLstmGpu<B: Backend> {
    pub input_size: usize,
    pub hidden_size: usize,
    pub w_ih_fwd: View<B>,
    pub w_hh_fwd: View<B>,
    pub b_ih_fwd: View<B>,
    pub b_hh_fwd: View<B>,
    pub w_ih_bwd: View<B>,
    pub w_hh_bwd: View<B>,
    pub b_ih_bwd: View<B>,
    pub b_hh_bwd: View<B>,
}

pub struct AdainResBlk1dGpu<B: Backend> {
    pub dim_in: usize,
    pub dim_out: usize,
    pub norm1_fc: LinearGpu<B>,
    pub norm2_fc: LinearGpu<B>,
    pub conv1: Conv1dGpu<B>,
    pub conv2: Conv1dGpu<B>,
    pub conv1x1: Option<Conv1dGpu<B>>,
    pub pool: Option<ConvTranspose1dGpu<B>>,
}

/// Helper for reading and weight-norm folding tensors from an opened `Shard`.
pub struct TensorLoader<'a> {
    shard: &'a Shard,
    precision: KokoroPrecision,
}

impl<'a> TensorLoader<'a> {
    pub fn new(shard: &'a Shard, precision: KokoroPrecision) -> Self {
        TensorLoader { shard, precision }
    }

    pub fn precision(&self) -> KokoroPrecision {
        self.precision
    }

    pub fn heavy_elem(&self) -> Elem {
        self.precision.weight_elem()
    }

    fn find(&self, name: &str) -> Result<&'a TensorEntry> {
        self.shard
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| KokoroError::Admit(format!("missing tensor `{name}`")))
    }

    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let entry = self.find(name)?;
        if entry.dtype != Some(Dtype::F32) {
            return Err(KokoroError::Admit(format!(
                "tensor `{name}` dtype `{}`, expected F32",
                entry.dtype_raw
            )));
        }
        let shape: Vec<usize> = entry.shape.iter().map(|&d| d as usize).collect();
        let bytes = self.shard.bytes(entry);
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok((shape, vals))
    }

    /// Reads and folds a weight-normed 3D tensor (`{prefix}.weight_g` + `{prefix}.weight_v`)
    /// using `audio_dsp::conv1d::fold_weight_norm_conv1d_with_eps(..., eps = 1e-7)`.
    pub fn read_folded_weight_norm(&self, prefix: &str) -> Result<([usize; 3], Vec<f32>)> {
        let (g_shape, g) = self.read_f32(&format!("{prefix}.weight_g"))?;
        let (v_shape, v) = self.read_f32(&format!("{prefix}.weight_v"))?;
        if v_shape.len() != 3 || g_shape.len() != 3 || g_shape[0] != v_shape[0] {
            return Err(KokoroError::Shape(format!(
                "weight_norm `{prefix}` bad shapes g={g_shape:?}, v={v_shape:?}"
            )));
        }
        let shape = [v_shape[0], v_shape[1], v_shape[2]];
        let folded = fold_weight_norm_conv1d_with_eps(&g, &v, shape, 0, WEIGHT_NORM_EPS)?;
        Ok((shape, folded))
    }

    pub fn upload_f32<B: Backend>(&self, gpu: &KokoroGpu<B>, name: &str) -> Result<View<B>> {
        let (_, vals) = self.read_f32(name)?;
        gpu.upload_weights(Elem::F32, &vals)
    }

    pub fn upload_heavy<B: Backend>(&self, gpu: &KokoroGpu<B>, name: &str) -> Result<View<B>> {
        let (_, vals) = self.read_f32(name)?;
        gpu.upload_weights(self.heavy_elem(), &vals)
    }

    pub fn load_linear<B: Backend>(
        &self,
        gpu: &KokoroGpu<B>,
        prefix: &str,
        keep_f32: bool,
    ) -> Result<LinearGpu<B>> {
        let (w_shape, w_vals) = self.read_f32(&format!("{prefix}.weight"))?;
        if w_shape.len() != 2 {
            return Err(KokoroError::Shape(format!(
                "linear `{prefix}.weight` shape {w_shape:?} is not 2D"
            )));
        }
        let elem = if keep_f32 {
            Elem::F32
        } else {
            self.heavy_elem()
        };
        let w_view = gpu.upload_weights(elem, &w_vals)?;
        let bias = if self
            .shard
            .tensors()
            .iter()
            .any(|t| t.name == format!("{prefix}.bias"))
        {
            Some(self.upload_f32(gpu, &format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(LinearGpu {
            out_features: w_shape[0],
            in_features: w_shape[1],
            weight: PlainWeight {
                w: w_view,
                groups: 1,
                out_features: w_shape[0] as u32,
                in_features: w_shape[1] as u32,
            },
            bias,
        })
    }

    /// Stacks multiple `LinearGpu` layers sharing the same `in_features` into a single fused
    /// `LinearGpu` (`[sum(out_features), in_features]`) to eliminate tiny per-layer matvec launches.
    pub fn load_stacked_linears<B: Backend>(
        &self,
        gpu: &KokoroGpu<B>,
        prefixes: &[String],
        keep_f32: bool,
    ) -> Result<LinearGpu<B>> {
        let mut all_w = Vec::new();
        let mut all_b = Vec::new();
        let mut in_features = 0usize;
        let mut total_out = 0usize;
        for prefix in prefixes {
            let (w_shape, w_vals) = self.read_f32(&format!("{prefix}.weight"))?;
            if w_shape.len() != 2 {
                return Err(KokoroError::Shape(format!(
                    "linear `{prefix}.weight` shape {w_shape:?} is not 2D"
                )));
            }
            if in_features == 0 {
                in_features = w_shape[1];
            } else if w_shape[1] != in_features {
                return Err(KokoroError::Shape(format!(
                    "stacked linear `{prefix}` in_features {} != {in_features}",
                    w_shape[1]
                )));
            }
            total_out += w_shape[0];
            all_w.extend_from_slice(&w_vals);
            let (_, b_vals) = self.read_f32(&format!("{prefix}.bias"))?;
            all_b.extend_from_slice(&b_vals);
        }
        let elem = if keep_f32 {
            Elem::F32
        } else {
            self.heavy_elem()
        };
        let w_view = gpu.upload_weights(elem, &all_w)?;
        let b_view = gpu.upload_weights(Elem::F32, &all_b)?;
        Ok(LinearGpu {
            in_features,
            out_features: total_out,
            weight: PlainWeight {
                w: w_view,
                groups: 1,
                out_features: total_out as u32,
                in_features: in_features as u32,
            },
            bias: Some(b_view),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_wn_conv1d<B: Backend>(
        &self,
        gpu: &KokoroGpu<B>,
        prefix: &str,
        stride: usize,
        dilation: usize,
        pad: usize,
        has_bias: bool,
        keep_f32: bool,
    ) -> Result<Conv1dGpu<B>> {
        let ([c_out, c_in, k], folded) = self.read_folded_weight_norm(prefix)?;
        let elem = if keep_f32 {
            Elem::F32
        } else {
            self.heavy_elem()
        };
        let bias = if has_bias {
            Some(self.upload_f32(gpu, &format!("{prefix}.bias"))?)
        } else {
            None
        };
        let params = Conv1dParams {
            c_in,
            c_out,
            kernel_size: k,
            stride,
            dilation,
            groups: 1,
            padding: Conv1dPadding::same_zero(pad),
        };
        Conv1dGpu::from_oik(gpu, params, &folded, bias, elem)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_plain_conv1d<B: Backend>(
        &self,
        gpu: &KokoroGpu<B>,
        prefix: &str,
        stride: usize,
        dilation: usize,
        pad: usize,
        keep_f32: bool,
    ) -> Result<Conv1dGpu<B>> {
        let (shape, w_vals) = self.read_f32(&format!("{prefix}.weight"))?;
        if shape.len() != 3 {
            return Err(KokoroError::Shape(format!(
                "conv1d `{prefix}.weight` shape {shape:?} is not 3D"
            )));
        }
        let elem = if keep_f32 {
            Elem::F32
        } else {
            self.heavy_elem()
        };
        let bias = Some(self.upload_f32(gpu, &format!("{prefix}.bias"))?);
        let params = Conv1dParams {
            c_in: shape[1],
            c_out: shape[0],
            kernel_size: shape[2],
            stride,
            dilation,
            groups: 1,
            padding: Conv1dPadding::same_zero(pad),
        };
        Conv1dGpu::from_oik(gpu, params, &w_vals, bias, elem)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_wn_conv_transpose1d<B: Backend>(
        &self,
        gpu: &KokoroGpu<B>,
        prefix: &str,
        stride: usize,
        padding: usize,
        groups: usize,
        keep_f32: bool,
    ) -> Result<ConvTranspose1dGpu<B>> {
        let ([c_in, c_out_g, k], folded) = self.read_folded_weight_norm(prefix)?;
        let elem = if keep_f32 {
            Elem::F32
        } else {
            self.heavy_elem()
        };
        let bias = Some(self.upload_f32(gpu, &format!("{prefix}.bias"))?);
        let params = ConvTranspose1dParams {
            c_in,
            c_out: c_out_g * groups,
            kernel_size: k,
            stride,
            padding,
            output_padding: 0,
            dilation: 1,
            groups,
        };
        ConvTranspose1dGpu::from_iok(gpu, params, &folded, bias, elem)
    }

    pub fn load_bilstm<B: Backend>(
        &self,
        gpu: &KokoroGpu<B>,
        prefix: &str,
    ) -> Result<BiLstmGpu<B>> {
        let (ih_shape, ih_fwd) = self.read_f32(&format!("{prefix}.weight_ih_l0"))?;
        let (hh_shape, hh_fwd) = self.read_f32(&format!("{prefix}.weight_hh_l0"))?;
        let (_, ih_bwd) = self.read_f32(&format!("{prefix}.weight_ih_l0_reverse"))?;
        let (_, hh_bwd) = self.read_f32(&format!("{prefix}.weight_hh_l0_reverse"))?;
        let elem = self.heavy_elem();
        Ok(BiLstmGpu {
            input_size: ih_shape[1],
            hidden_size: hh_shape[1],
            w_ih_fwd: gpu.upload_weights(elem, &ih_fwd)?,
            w_hh_fwd: gpu.upload_weights(elem, &hh_fwd)?,
            b_ih_fwd: self.upload_f32(gpu, &format!("{prefix}.bias_ih_l0"))?,
            b_hh_fwd: self.upload_f32(gpu, &format!("{prefix}.bias_hh_l0"))?,
            w_ih_bwd: gpu.upload_weights(elem, &ih_bwd)?,
            w_hh_bwd: gpu.upload_weights(elem, &hh_bwd)?,
            b_ih_bwd: self.upload_f32(gpu, &format!("{prefix}.bias_ih_l0_reverse"))?,
            b_hh_bwd: self.upload_f32(gpu, &format!("{prefix}.bias_hh_l0_reverse"))?,
        })
    }

    pub fn load_adain_resblk1d<B: Backend>(
        &self,
        gpu: &KokoroGpu<B>,
        prefix: &str,
        dim_in: usize,
        dim_out: usize,
        upsample: bool,
    ) -> Result<AdainResBlk1dGpu<B>> {
        let norm1_fc = self.load_linear(gpu, &format!("{prefix}.norm1.fc"), true)?;
        let norm2_fc = self.load_linear(gpu, &format!("{prefix}.norm2.fc"), true)?;
        let conv1 = self.load_wn_conv1d(gpu, &format!("{prefix}.conv1"), 1, 1, 1, true, false)?;
        let conv2 = self.load_wn_conv1d(gpu, &format!("{prefix}.conv2"), 1, 1, 1, true, false)?;
        let conv1x1 = if dim_in != dim_out {
            Some(self.load_wn_conv1d(gpu, &format!("{prefix}.conv1x1"), 1, 1, 0, false, false)?)
        } else {
            None
        };
        let pool = if upsample {
            Some(self.load_wn_conv_transpose1d(
                gpu,
                &format!("{prefix}.pool"),
                2,
                0,
                dim_in,
                false,
            )?)
        } else {
            None
        };
        Ok(AdainResBlk1dGpu {
            dim_in,
            dim_out,
            norm1_fc,
            norm2_fc,
            conv1,
            conv2,
            conv1x1,
            pool,
        })
    }
}

// ---------------------------------------------------------------------------
// CPU twins for unit tests and verification
// ---------------------------------------------------------------------------

/// `GELU(approx="tanh")`: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub fn gelu_tanh_scalar(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// `LeakyReLU(slope)`.
#[inline]
pub fn leaky_relu_scalar(x: f32, slope: f32) -> f32 {
    if x >= 0.0 { x } else { x * slope }
}

/// CPU `Linear(in_features -> out_features)`: `x [rows, in_dim]`, `w [out_dim, in_dim]`,
/// optional `bias [out_dim]` -> `out [rows, out_dim]`.
pub fn linear_cpu(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let x_row = &x[r * in_dim..(r + 1) * in_dim];
        let o_row = &mut out[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias.map_or(0.0_f32, |b| b[o]);
            for i in 0..in_dim {
                acc += x_row[i] * w_row[i];
            }
            o_row[o] = acc;
        }
    }
    out
}

/// CPU LayerNorm over last dim `d`: `x [rows, d]`, `w [d]`, `b [d]`.
pub fn layer_norm_cpu(
    x: &[f32],
    rows: usize,
    d: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mean = row.iter().copied().sum::<f32>() / (d as f32);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv_std = 1.0 / (var + eps).sqrt();
        let o = &mut out[r * d..(r + 1) * d];
        for c in 0..d {
            o[c] = (row[c] - mean) * inv_std * w[c] + b[c];
        }
    }
    out
}

/// CPU AdaLayerNorm over last dim `c` on `x [rows, c]` with `style_gb = [gamma(c), beta(c)]`:
/// `(1 + gamma) * x_norm + beta` (`eps = 1e-5`).
pub fn adalayernorm_cpu(x: &[f32], rows: usize, c: usize, style_gb: &[f32], eps: f32) -> Vec<f32> {
    let gamma = &style_gb[..c];
    let beta = &style_gb[c..2 * c];
    let mut out = vec![0.0_f32; rows * c];
    for r in 0..rows {
        let row = &x[r * c..(r + 1) * c];
        let mean = row.iter().copied().sum::<f32>() / (c as f32);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (c as f32);
        let inv_std = 1.0 / (var + eps).sqrt();
        let o = &mut out[r * c..(r + 1) * c];
        for j in 0..c {
            o[j] = (1.0 + gamma[j]) * ((row[j] - mean) * inv_std) + beta[j];
        }
    }
    out
}

/// CPU AdaIN1d over time `T` on `x [C, T]` with `style_gb = [gamma(C), beta(C)]`:
/// `InstanceNorm1d(eps=1e-5)` then `(1 + gamma) * x_norm + beta`.
pub fn adain1d_cpu(
    x: &[f32],
    channels: usize,
    t_len: usize,
    style_gb: &[f32],
    eps: f32,
) -> Vec<f32> {
    let gamma = &style_gb[..channels];
    let beta = &style_gb[channels..2 * channels];
    let mut out = vec![0.0_f32; channels * t_len];
    for c in 0..channels {
        let row = &x[c * t_len..(c + 1) * t_len];
        let mean = row.iter().copied().sum::<f32>() / (t_len as f32);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (t_len as f32);
        let inv_std = 1.0 / (var + eps).sqrt();
        let scale = (1.0 + gamma[c]) * inv_std;
        let b = beta[c];
        let o = &mut out[c * t_len..(c + 1) * t_len];
        for t in 0..t_len {
            o[t] = (row[t] - mean) * scale + b;
        }
    }
    out
}

/// CPU Snake activation on `x [C, T]` with `alpha [C]`: `y + (1 / alpha) * sin(alpha * y)^2`.
pub fn snake_cpu(x: &[f32], channels: usize, t_len: usize, alpha: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; channels * t_len];
    for c in 0..channels {
        let a = alpha[c];
        let inv_a = 1.0 / a;
        let row = &x[c * t_len..(c + 1) * t_len];
        let o = &mut out[c * t_len..(c + 1) * t_len];
        for t in 0..t_len {
            let y = row[t];
            let s = (a * y).sin();
            o[t] = y + s * s * inv_a;
        }
    }
    out
}

/// CPU transpose `[rows, cols] -> [cols, rows]`.
pub fn transpose_2d_cpu(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}

/// CPU BiLSTM helper wrapping `audio_dsp::lstm::bilstm_forward_cpu`.
#[allow(clippy::too_many_arguments)]
pub fn run_bilstm_cpu(
    x: &[f32],
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    w_ih_fwd: &[f32],
    w_hh_fwd: &[f32],
    b_ih_fwd: &[f32],
    b_hh_fwd: &[f32],
    w_ih_bwd: &[f32],
    w_hh_bwd: &[f32],
    b_ih_bwd: &[f32],
    b_hh_bwd: &[f32],
) -> Result<Vec<f32>> {
    let fwd = LstmWeightsCpu {
        input_size,
        hidden_size,
        w_ih: w_ih_fwd,
        w_hh: w_hh_fwd,
        b_ih: Some(b_ih_fwd),
        b_hh: Some(b_hh_fwd),
    };
    let bwd = LstmWeightsCpu {
        input_size,
        hidden_size,
        w_ih: w_ih_bwd,
        w_hh: w_hh_bwd,
        b_ih: Some(b_ih_bwd),
        b_hh: Some(b_hh_bwd),
    };
    let mut fs = LstmStateCpu::zeros(hidden_size);
    let mut bs = LstmStateCpu::zeros(hidden_size);
    Ok(bilstm_forward_cpu(
        &fwd, &bwd, x, seq_len, &mut fs, &mut bs,
    )?)
}

/// CPU `AdainResBlk1d` reference matching GPU `adain_resblk1d`.
#[allow(clippy::too_many_arguments)]
pub fn adain_resblk1d_cpu(
    x: &[f32],
    dim_in: usize,
    dim_out: usize,
    t_in: usize,
    style: &[f32],
    norm1_w: &[f32],
    norm1_b: &[f32],
    norm2_w: &[f32],
    norm2_b: &[f32],
    conv1_w: &[f32],
    conv1_b: &[f32],
    conv2_w: &[f32],
    conv2_b: &[f32],
    conv1x1_w: Option<&[f32]>,
    pool_w_b: Option<(&[f32], &[f32])>,
) -> Result<(Vec<f32>, usize)> {
    let s_dim = style.len();
    let gb1 = linear_cpu(style, 1, s_dim, norm1_w, Some(norm1_b), 2 * dim_in);
    let mut h = adain1d_cpu(x, dim_in, t_in, &gb1, NORM_EPS);
    for v in &mut h {
        *v = leaky_relu_scalar(*v, LEAKY_SLOPE_RESBLK);
    }

    let t_out = if let Some((pw, pb)) = pool_w_b {
        let pool_p = ConvTranspose1dParams {
            c_in: dim_in,
            c_out: dim_in,
            kernel_size: 3,
            stride: 2,
            padding: 0,
            output_padding: 0,
            dilation: 1,
            groups: dim_in,
        };
        let raw = conv_transpose1d_cpu(&h, t_in, pw, Some(pb), &pool_p)?;
        let t_pool = pool_p.output_len(t_in)?;
        let tout = t_in * 2;
        let mut trimmed = vec![0.0_f32; dim_in * tout];
        for c in 0..dim_in {
            trimmed[c * tout..(c + 1) * tout]
                .copy_from_slice(&raw[c * t_pool + 1..c * t_pool + 1 + tout]);
        }
        h = trimmed;
        tout
    } else {
        t_in
    };

    let c1_p = Conv1dParams {
        c_in: dim_in,
        c_out: dim_out,
        kernel_size: 3,
        stride: 1,
        dilation: 1,
        groups: 1,
        padding: Conv1dPadding::same_zero(1),
    };
    let h = conv1d_cpu(&h, t_out, conv1_w, Some(conv1_b), &c1_p)?;

    let gb2 = linear_cpu(style, 1, s_dim, norm2_w, Some(norm2_b), 2 * dim_out);
    let mut h = adain1d_cpu(&h, dim_out, t_out, &gb2, NORM_EPS);
    for v in &mut h {
        *v = leaky_relu_scalar(*v, LEAKY_SLOPE_RESBLK);
    }

    let c2_p = Conv1dParams {
        c_in: dim_out,
        c_out: dim_out,
        kernel_size: 3,
        stride: 1,
        dilation: 1,
        groups: 1,
        padding: Conv1dPadding::same_zero(1),
    };
    let res = conv1d_cpu(&h, t_out, conv2_w, Some(conv2_b), &c2_p)?;

    // Shortcut
    let sc_up = if pool_w_b.is_some() {
        let mut up = vec![0.0_f32; dim_in * t_out];
        for c in 0..dim_in {
            for t in 0..t_in {
                let v = x[c * t_in + t];
                up[c * t_out + 2 * t] = v;
                up[c * t_out + 2 * t + 1] = v;
            }
        }
        up
    } else {
        x.to_vec()
    };

    let sc = if let Some(w1x1) = conv1x1_w {
        let p1x1 = Conv1dParams {
            c_in: dim_in,
            c_out: dim_out,
            kernel_size: 1,
            stride: 1,
            dilation: 1,
            groups: 1,
            padding: Conv1dPadding::same_zero(0),
        };
        conv1d_cpu(&sc_up, t_out, w1x1, None, &p1x1)?
    } else {
        sc_up
    };

    let inv_sqrt2 = 1.0_f32 / std::f32::consts::SQRT_2;
    let out: Vec<f32> = res
        .iter()
        .zip(sc.iter())
        .map(|(&r, &s)| (r + s) * inv_sqrt2)
        .collect();
    Ok((out, t_out))
}
