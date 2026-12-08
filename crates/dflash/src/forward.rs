//! The drafter's block forward on the GPU (notes §4.1–4.5): block inputs from the target's embedding
//! (`[root, mask × (rows − 1)]`), the layers with their two-tap grouped convs, attention over ring ++ block, the MLP, the
//! final norm. Every step is the twin's (`twin::forward::block`) with the same rounding points; only `block_attend`'s
//! `exp` differs (within an ulp), so whole layers are compared at a tolerance and every other step in bytes.
//!
//! Rows the round cannot use are not computed: the last layer runs its queries, output projection, MLP and the final
//! norm for rows `0..out_rows` only (its keys and values still cover the whole block, which every row attends to).

use std::borrow::Cow;
use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, View};
use ops::PlainWeight;

use crate::config::DrafterConfig;
use crate::ctx::GpuRing;
use crate::kernels::{self, Heads, Kit, Result, RingKeys};
use crate::load::Loaded;
use crate::target::HotHead;

/// Device weight format for DFlash2 layer projections and `fc`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrafterWeightDtype {
    #[default]
    Bf16,
    Int8,
}

/// One DFlash2 projection matrix on the device (either BF16 or per-row symmetric INT8).
pub enum DrafterMat<B: Backend> {
    Bf16(PlainWeight<B>),
    Int8 {
        /// Signed `int8_t` bytes (`Elem::U8`), `[out_features, in_features]`.
        w: View<B>,
        /// Per-row F16 scale (`Elem::F16`), `[out_features]`.
        s: View<B>,
        out_features: u32,
        in_features: u32,
    },
}

impl<B: Backend> DrafterMat<B> {
    pub fn out_features(&self) -> u32 {
        match self {
            DrafterMat::Bf16(p) => p.out_features,
            DrafterMat::Int8 { out_features, .. } => *out_features,
        }
    }

    pub fn in_features(&self) -> u32 {
        match self {
            DrafterMat::Bf16(p) => p.in_features,
            DrafterMat::Int8 { in_features, .. } => *in_features,
        }
    }

    pub fn is_int8(&self) -> bool {
        matches!(self, DrafterMat::Int8 { .. })
    }
}

/// Returns `true` for the drafter projection matrices quantized to per-row INT8 (`fc.weight` and
/// each layer's 9 linear projections). Norms, conv base kernels, `hidden_projection`, and
/// codebooks remain BF16.
pub fn is_quantized_tensor(name: &str) -> bool {
    name == "fc.weight"
        || name.ends_with(".self_attn.q_proj.weight")
        || name.ends_with(".self_attn.k_proj.weight")
        || name.ends_with(".self_attn.v_proj.weight")
        || name.ends_with(".self_attn.o_proj.weight")
        || name.ends_with(".mlp.gate_proj.weight")
        || name.ends_with(".mlp.up_proj.weight")
        || name.ends_with(".mlp.down_proj.weight")
        || name.ends_with(".attention_conv.kernel_projection.weight")
        || name.ends_with(".mlp_conv.kernel_projection.weight")
}

/// Quantize little-endian BF16 `[out, inp]` weights to per-row symmetric INT8 (`scale = max_abs / 127.0`,
/// `q = round(w / scale).clamp(-127, 127)`), returning `(w_i8_bytes, s_f16_bytes)`.
pub fn quantize_row_i8(
    bf16_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(bf16_bytes.len(), out_features * in_features * 2);
    let mut w_bytes = Vec::with_capacity(out_features * in_features);
    let mut s_bytes = Vec::with_capacity(out_features * 2);
    let row_bytes = in_features * 2;
    for o in 0..out_features {
        let row = &bf16_bytes[o * row_bytes..(o + 1) * row_bytes];
        let mut max_abs = 0.0f32;
        for chunk in row.as_chunks::<2>().0 {
            let v = f32::from_bits(u32::from(u16::from_le_bytes(*chunk)) << 16);
            max_abs = max_abs.max(v.abs());
        }
        let scale_f32 = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        let mut s_le = host::encode_f32(Elem::F16, &[scale_f32]);
        let mut scale_q = host::decode_f32(Elem::F16, &s_le)[0];
        if max_abs > 0.0 && scale_q == 0.0 {
            // Sub-1e-7 row max: clamp scale to smallest positive F16 subnormal (2^-24).
            s_le = vec![0x01, 0x00];
            scale_q = host::decode_f32(Elem::F16, &s_le)[0];
        }
        s_bytes.extend_from_slice(&s_le);
        let inv_s = if scale_q == 0.0 { 0.0 } else { 1.0 / scale_q };
        for chunk in row.as_chunks::<2>().0 {
            let v = f32::from_bits(u32::from(u16::from_le_bytes(*chunk)) << 16);
            let q = (v * inv_s).round().clamp(-127.0, 127.0) as i8;
            w_bytes.push(q as u8);
        }
    }
    (w_bytes, s_bytes)
}

/// One layer's tensors on the device.
pub struct LayerW<B: Backend> {
    pub input_norm: View<B>,
    pub post_norm: View<B>,
    pub q: DrafterMat<B>,
    pub k: DrafterMat<B>,
    pub v: DrafterMat<B>,
    pub o: DrafterMat<B>,
    pub q_norm: View<B>,
    pub k_norm: View<B>,
    pub gate: DrafterMat<B>,
    pub up: DrafterMat<B>,
    pub down: DrafterMat<B>,
    /// `[2 sides][2 taps][hidden]`.
    pub attn_base: View<B>,
    pub attn_proj: DrafterMat<B>,
    pub mlp_base: View<B>,
    pub mlp_proj: DrafterMat<B>,
}

/// The drafter's tensors on the device.
pub struct DeviceWeights<B: Backend> {
    pub fc: DrafterMat<B>,
    pub hidden_norm: View<B>,
    pub norm: View<B>,
    pub layers: Vec<LayerW<B>>,
    pub hidden_projection: PlainWeight<B>,
    /// `[vocab][rank]` BF16.
    pub pred_cb: View<B>,
    pub succ_cb: View<B>,
    /// Bytes uploaded.
    pub bytes: u64,
}

impl<B: Backend> DeviceWeights<B> {
    /// Upload every tensor of `cfg` (as `BufKind::Weights`) in BF16 from a source of little-endian BF16 bytes by name.
    pub fn upload<'a>(
        b: &B,
        cfg: &DrafterConfig,
        get: impl FnMut(&str) -> Cow<'a, [u8]>,
    ) -> Result<Self> {
        Self::upload_with_dtype(b, cfg, DrafterWeightDtype::Bf16, get)
    }

    /// Upload every tensor of `cfg` (as `BufKind::Weights`), keeping norms/bases/`hidden_projection`/codebooks
    /// in BF16 and storing `fc` + the 9 projection matrices per layer in `dtype` (`Bf16` or per-row `Int8`).
    pub fn upload_with_dtype<'a>(
        b: &B,
        cfg: &DrafterConfig,
        dtype: DrafterWeightDtype,
        mut get: impl FnMut(&str) -> Cow<'a, [u8]>,
    ) -> Result<Self> {
        let mut bytes = 0u64;
        fn alloc_write<B: Backend>(
            b: &B,
            bytes: &mut u64,
            elem: Elem,
            len: usize,
            data: &[u8],
        ) -> Result<View<B>> {
            let alloc_len = (data.len() as u64).max(4);
            let buf = b.alloc(alloc_len, BufKind::Weights)?;
            b.write(&buf, 0, data)?;
            *bytes += alloc_len;
            Ok(View::new(buf, elem, len as u64))
        }
        fn load_vec<'a, B: Backend>(
            b: &B,
            bytes: &mut u64,
            get: &mut impl FnMut(&str) -> Cow<'a, [u8]>,
            name: &str,
            len: usize,
        ) -> Result<View<B>> {
            let data = get(name);
            if data.len() != len * 2 {
                return Err(ops::OpsError::ViewMismatch {
                    what: "drafter tensor",
                    detail: format!("{name}: {} bytes, want {}", data.len(), len * 2),
                });
            }
            alloc_write(b, bytes, Elem::BF16, len, &data)
        }
        fn load_plain<'a, B: Backend>(
            b: &B,
            bytes: &mut u64,
            get: &mut impl FnMut(&str) -> Cow<'a, [u8]>,
            name: &str,
            out: usize,
            inp: usize,
        ) -> Result<PlainWeight<B>> {
            Ok(PlainWeight {
                w: load_vec(b, bytes, get, name, out * inp)?,
                groups: 1,
                out_features: out as u32,
                in_features: inp as u32,
            })
        }
        fn load_dmat<'a, B: Backend>(
            b: &B,
            bytes: &mut u64,
            dtype: DrafterWeightDtype,
            get: &mut impl FnMut(&str) -> Cow<'a, [u8]>,
            name: &str,
            out: usize,
            inp: usize,
        ) -> Result<DrafterMat<B>> {
            match dtype {
                DrafterWeightDtype::Bf16 => {
                    Ok(DrafterMat::Bf16(load_plain(b, bytes, get, name, out, inp)?))
                }
                DrafterWeightDtype::Int8 => {
                    let data = get(name);
                    if data.len() != out * inp * 2 {
                        return Err(ops::OpsError::ViewMismatch {
                            what: "drafter tensor",
                            detail: format!("{name}: {} bytes, want {}", data.len(), out * inp * 2),
                        });
                    }
                    let (w_bytes, s_bytes) = quantize_row_i8(&data, out, inp);
                    let w = alloc_write(b, bytes, Elem::U8, out * inp, &w_bytes)?;
                    let s = alloc_write(b, bytes, Elem::F16, out, &s_bytes)?;
                    Ok(DrafterMat::Int8 {
                        w,
                        s,
                        out_features: out as u32,
                        in_features: inp as u32,
                    })
                }
            }
        }
        let h = cfg.hidden;
        let crows = cfg.conv_projection_rows();
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let n = |t: &str| format!("layers.{l}.{t}");
            layers.push(LayerW {
                input_norm: load_vec(b, &mut bytes, &mut get, &n("input_layernorm.weight"), h)?,
                post_norm: load_vec(
                    b,
                    &mut bytes,
                    &mut get,
                    &n("post_attention_layernorm.weight"),
                    h,
                )?,
                q: load_dmat(
                    b,
                    &mut bytes,
                    dtype,
                    &mut get,
                    &n("self_attn.q_proj.weight"),
                    cfg.q_width(),
                    h,
                )?,
                k: load_dmat(
                    b,
                    &mut bytes,
                    dtype,
                    &mut get,
                    &n("self_attn.k_proj.weight"),
                    cfg.kv_width(),
                    h,
                )?,
                v: load_dmat(
                    b,
                    &mut bytes,
                    dtype,
                    &mut get,
                    &n("self_attn.v_proj.weight"),
                    cfg.kv_width(),
                    h,
                )?,
                o: load_dmat(
                    b,
                    &mut bytes,
                    dtype,
                    &mut get,
                    &n("self_attn.o_proj.weight"),
                    h,
                    cfg.q_width(),
                )?,
                q_norm: load_vec(
                    b,
                    &mut bytes,
                    &mut get,
                    &n("self_attn.q_norm.weight"),
                    cfg.head_dim,
                )?,
                k_norm: load_vec(
                    b,
                    &mut bytes,
                    &mut get,
                    &n("self_attn.k_norm.weight"),
                    cfg.head_dim,
                )?,
                gate: load_dmat(
                    b,
                    &mut bytes,
                    dtype,
                    &mut get,
                    &n("mlp.gate_proj.weight"),
                    cfg.intermediate,
                    h,
                )?,
                up: load_dmat(
                    b,
                    &mut bytes,
                    dtype,
                    &mut get,
                    &n("mlp.up_proj.weight"),
                    cfg.intermediate,
                    h,
                )?,
                down: load_dmat(
                    b,
                    &mut bytes,
                    dtype,
                    &mut get,
                    &n("mlp.down_proj.weight"),
                    h,
                    cfg.intermediate,
                )?,
                attn_base: load_vec(
                    b,
                    &mut bytes,
                    &mut get,
                    &n("attention_conv.base_kernel"),
                    4 * h,
                )?,
                attn_proj: load_dmat(
                    b,
                    &mut bytes,
                    dtype,
                    &mut get,
                    &n("attention_conv.kernel_projection.weight"),
                    crows,
                    h,
                )?,
                mlp_base: load_vec(b, &mut bytes, &mut get, &n("mlp_conv.base_kernel"), 4 * h)?,
                mlp_proj: load_dmat(
                    b,
                    &mut bytes,
                    dtype,
                    &mut get,
                    &n("mlp_conv.kernel_projection.weight"),
                    crows,
                    h,
                )?,
            });
        }
        let fc = load_dmat(
            b,
            &mut bytes,
            dtype,
            &mut get,
            "fc.weight",
            h,
            cfg.tap_row(),
        )?;
        let hidden_norm = load_vec(b, &mut bytes, &mut get, "hidden_norm.weight", h)?;
        let norm = load_vec(b, &mut bytes, &mut get, "norm.weight", h)?;
        let hidden_projection = load_plain(
            b,
            &mut bytes,
            &mut get,
            "candidate_selector.hidden_projection.weight",
            cfg.selector_rank,
            h,
        )?;
        let pred_cb = load_vec(
            b,
            &mut bytes,
            &mut get,
            "candidate_selector.predecessor_codebook",
            cfg.vocab_size * cfg.selector_rank,
        )?;
        let succ_cb = load_vec(
            b,
            &mut bytes,
            &mut get,
            "candidate_selector.successor_codebook",
            cfg.vocab_size * cfg.selector_rank,
        )?;
        Ok(DeviceWeights {
            fc,
            hidden_norm,
            norm,
            layers,
            hidden_projection,
            pred_cb,
            succ_cb,
            bytes,
        })
    }

    /// From an admitted drafter on disk (its mapped bytes, uploaded as BF16).
    pub fn from_loaded(b: &B, l: &Loaded) -> Result<Self> {
        Self::upload(b, &l.config, |name| Cow::Borrowed(l.bf16(name)))
    }

    /// From an admitted drafter on disk, quantizing `fc` and the 9 layer projections per layer to
    /// per-row symmetric INT8 on load.
    pub fn from_loaded_i8(b: &B, l: &Loaded) -> Result<Self> {
        Self::from_loaded_with_dtype(b, l, DrafterWeightDtype::Int8)
    }

    /// From an admitted drafter on disk in the requested [`DrafterWeightDtype`].
    pub fn from_loaded_with_dtype(b: &B, l: &Loaded, dtype: DrafterWeightDtype) -> Result<Self> {
        Self::upload_with_dtype(b, &l.config, dtype, |name| Cow::Borrowed(l.bf16(name)))
    }

    /// From BF16 bits by name (the testkit's seeded tensors, BF16 on device).
    pub fn from_bits(
        b: &B,
        cfg: &DrafterConfig,
        mut get: impl FnMut(&str) -> Vec<u16>,
    ) -> Result<Self> {
        Self::upload(b, cfg, |name| Cow::Owned(host::u16_bytes(&get(name))))
    }

    /// From BF16 bits by name, quantized on load to per-row symmetric INT8.
    pub fn from_bits_i8(
        b: &B,
        cfg: &DrafterConfig,
        mut get: impl FnMut(&str) -> Vec<u16>,
    ) -> Result<Self> {
        Self::upload_with_dtype(b, cfg, DrafterWeightDtype::Int8, |name| {
            Cow::Owned(host::u16_bytes(&get(name)))
        })
    }
}

/// The GPU drafter: config, weights, kernels, and optional hot-vocab draft head. Rings are per request ([`GpuRing`]).
pub struct GpuDrafter<B: Backend> {
    pub cfg: DrafterConfig,
    pub w: DeviceWeights<B>,
    pub kit: Kit<B>,
    pub hot_head: Option<Arc<dyn HotHead<B>>>,
}

impl<B: Backend> GpuDrafter<B> {
    pub fn new(kit: Kit<B>, cfg: DrafterConfig, w: DeviceWeights<B>) -> Self {
        GpuDrafter {
            cfg,
            w,
            kit,
            hot_head: None,
        }
    }

    /// Attach a pre-built hot-vocab draft head used by [`Self::readout`] / [`Self::readout_batch`]
    /// when the target wrapper itself does not carry one.
    pub fn with_hot_head(mut self, hot_head: Arc<dyn HotHead<B>>) -> Self {
        self.hot_head = Some(hot_head);
        self
    }

    /// Pre-compiles every row-specialized matmul pipeline in the drafter (`ds_matmul_bf16` or
    /// `ds_matmul_i8_row`, plus `ops::matmul` for `hidden_projection`, and any attached hot head)
    /// on unrun batches so unseen accept counts never trigger mid-request Metal JIT stalls.
    pub fn warm_decode_pipelines(&self) -> Result<()> {
        use std::collections::HashSet;

        let b = self.kit.backend();
        let mut seen_bf16: HashSet<(Elem, u32, u32, u32)> = HashSet::new();
        let mut unique_bf16: Vec<&PlainWeight<B>> = Vec::new();
        let mut seen_i8: HashSet<(u32, u32)> = HashSet::new();
        let mut unique_i8: Vec<(&View<B>, &View<B>, u32, u32)> = Vec::new();
        let mut max_in = u64::from(self.w.hidden_projection.in_features);
        let mut max_out = u64::from(self.w.hidden_projection.out_features);

        let all_weights = std::iter::once(&self.w.fc).chain(self.w.layers.iter().flat_map(|l| {
            [
                &l.attn_proj,
                &l.k,
                &l.v,
                &l.q,
                &l.o,
                &l.mlp_proj,
                &l.gate,
                &l.up,
                &l.down,
            ]
        }));
        for m in all_weights {
            match m {
                DrafterMat::Bf16(w) => {
                    if seen_bf16.insert((w.w.elem, w.groups, w.in_features, w.out_features)) {
                        max_in = max_in.max(u64::from(w.groups) * u64::from(w.in_features));
                        max_out = max_out.max(u64::from(w.groups) * u64::from(w.out_features));
                        unique_bf16.push(w);
                    }
                }
                DrafterMat::Int8 {
                    w,
                    s,
                    out_features,
                    in_features,
                } => {
                    if seen_i8.insert((*in_features, *out_features)) {
                        max_in = max_in.max(u64::from(*in_features));
                        max_out = max_out.max(u64::from(*out_features));
                        unique_i8.push((w, s, *out_features, *in_features));
                    }
                }
            }
        }

        let x_len = 24 * max_in;
        let y_len = 24 * max_out;
        let x = View::new(
            b.alloc((x_len * 2).max(4), BufKind::Scratch)?,
            Elem::BF16,
            x_len,
        );
        let y = View::new(
            b.alloc((y_len * 2).max(4), BufKind::Scratch)?,
            Elem::BF16,
            y_len,
        );

        if !unique_bf16.is_empty() {
            for r in [1u32, 2, 3, 4, 5, 6, 7, 8, 16, 24] {
                let ru = u64::from(r);
                let mut batch = b.begin();
                for w in &unique_bf16 {
                    let xw = x.slice(0, ru * u64::from(w.groups) * u64::from(w.in_features));
                    let yw = y.slice(0, ru * u64::from(w.groups) * u64::from(w.out_features));
                    kernels::matmul_bf16(&self.kit, &mut batch, w, &xw, r, &yw)?;
                }
                drop(batch);
            }
        }

        if !unique_i8.is_empty() {
            let warm_rows: &[u32] = if self.kit.has_body_nax() {
                &[1, 9]
            } else {
                &[1, 2, 3, 4, 5, 6, 7, 8]
            };
            for &r in warm_rows {
                let ru = u64::from(r);
                let mut batch = b.begin();
                for &(w, s, out_f, in_f) in &unique_i8 {
                    let xw = x.slice(0, ru * u64::from(in_f));
                    let yw = y.slice(0, ru * u64::from(out_f));
                    kernels::matmul_i8_row(&self.kit, &mut batch, w, s, out_f, in_f, &xw, r, &yw)?;
                }
                drop(batch);
            }
            if self.kit.has_body_nax() {
                struct GateUpWarm<'a, B: Backend> {
                    wg: &'a View<B>,
                    sg: &'a View<B>,
                    wu: &'a View<B>,
                    su: &'a View<B>,
                    out_f: u32,
                    in_f: u32,
                }
                let mut seen_gu: HashSet<(u32, u32)> = HashSet::new();
                let mut unique_gu: Vec<GateUpWarm<'_, B>> = Vec::new();
                for l in &self.w.layers {
                    if let (
                        DrafterMat::Int8 {
                            w: wg,
                            s: sg,
                            out_features: og,
                            in_features: ig,
                        },
                        DrafterMat::Int8 {
                            w: wu,
                            s: su,
                            out_features: ou,
                            in_features: iu,
                        },
                    ) = (&l.gate, &l.up)
                        && og == ou
                        && ig == iu
                        && seen_gu.insert((*ig, *og))
                    {
                        unique_gu.push(GateUpWarm {
                            wg,
                            sg,
                            wu,
                            su,
                            out_f: *og,
                            in_f: *ig,
                        });
                    }
                }
                if !unique_gu.is_empty() {
                    for r in [1u32, 9u32] {
                        let ru = u64::from(r);
                        let mut batch = b.begin();
                        for g in &unique_gu {
                            let xw = x.slice(0, ru * u64::from(g.in_f));
                            let yw = y.slice(0, ru * u64::from(g.out_f));
                            kernels::gate_up_silu_i8_nax(
                                &self.kit, &mut batch, g.wg, g.sg, g.wu, g.su, g.out_f, g.in_f,
                                &xw, r, &yw,
                            )?;
                        }
                        drop(batch);
                    }
                }
            } else if let Some(l0) = self.w.layers.first() {
                if let (
                    DrafterMat::Int8 {
                        w: wg,
                        s: sg,
                        out_features: og,
                        in_features: ig,
                    },
                    DrafterMat::Int8 {
                        w: wu,
                        s: su,
                        out_features: ou,
                        in_features: iu,
                    },
                ) = (&l0.gate, &l0.up)
                    && og == ou
                    && ig == iu
                    && ig.is_multiple_of(4)
                {
                    for r in 1u32..=8 {
                        let ru = u64::from(r);
                        let mut batch = b.begin();
                        let xw = x.slice(0, ru * u64::from(*ig));
                        let yw = y.slice(0, ru * u64::from(*og));
                        kernels::gate_up_silu_i8_row_simd(
                            &self.kit, &mut batch, wg, sg, wu, su, *og, *ig, &xw, r, &yw,
                        )?;
                        drop(batch);
                    }
                }
                if let (
                    DrafterMat::Int8 {
                        w: wk,
                        s: sk,
                        out_features: kvw,
                        in_features: ik,
                    },
                    DrafterMat::Int8 {
                        w: wv,
                        s: sv,
                        out_features: vw,
                        in_features: iv,
                    },
                    DrafterMat::Int8 {
                        w: wq,
                        s: sq,
                        out_features: qw,
                        in_features: iq,
                    },
                ) = (&l0.k, &l0.v, &l0.q)
                    && kvw == vw
                    && ik == iv
                    && ik == iq
                    && ik.is_multiple_of(4)
                {
                    let yk_buf = View::new(
                        b.alloc((24 * u64::from(*kvw) * 2).max(4), BufKind::Scratch)?,
                        Elem::BF16,
                        24 * u64::from(*kvw),
                    );
                    let yv_buf = View::new(
                        b.alloc((24 * u64::from(*kvw) * 2).max(4), BufKind::Scratch)?,
                        Elem::BF16,
                        24 * u64::from(*kvw),
                    );
                    for r in 1u32..=8 {
                        let ru = u64::from(r);
                        let mut batch = b.begin();
                        let xw = x.slice(0, ru * u64::from(*ik));
                        let yk = yk_buf.slice(0, ru * u64::from(*kvw));
                        let yv = yv_buf.slice(0, ru * u64::from(*kvw));
                        let yq = y.slice(0, ru * u64::from(*qw));
                        kernels::kvq_i8_row_simd(
                            &self.kit, &mut batch, wk, sk, wv, sv, wq, sq, *kvw, *qw, *ik, &xw, r,
                            r, &yk, &yv, &yq,
                        )?;
                        drop(batch);
                    }
                }
                if let DrafterMat::Int8 {
                    w: wp,
                    s: sp,
                    out_features: crw,
                    in_features: ip,
                } = &l0.attn_proj
                    && ip.is_multiple_of(4)
                    && *ip as usize == self.cfg.hidden
                    && *crw as usize == self.cfg.conv_projection_rows()
                {
                    let d_buf = View::new(
                        b.alloc((24 * u64::from(*crw) * 2).max(4), BufKind::Scratch)?,
                        Elem::BF16,
                        24 * u64::from(*crw),
                    );
                    for r in 1u32..=8 {
                        let ru = u64::from(r);
                        let mut batch = b.begin();
                        let xw = x.slice(0, ru * u64::from(*ip));
                        let dw = d_buf.slice(0, ru * u64::from(*crw));
                        let ow = y.slice(0, ru * u64::from(*ip));
                        kernels::proj_conv_side0_i8_batched(
                            &self.kit,
                            &mut batch,
                            wp,
                            sp,
                            &xw,
                            &l0.attn_base,
                            r,
                            r,
                            *ip,
                            self.cfg.conv_group as u32,
                            &dw,
                            &ow,
                        )?;
                        drop(batch);
                    }
                }
            }
        }

        let hp = &self.w.hidden_projection;
        for r in [1u32, 2, 4, 8] {
            let ru = u64::from(r);
            let mut batch = b.begin();
            let xh = x.slice(0, ru * u64::from(hp.groups) * u64::from(hp.in_features));
            let yh = y.slice(0, ru * u64::from(hp.groups) * u64::from(hp.out_features));
            self.kit.ops.matmul(&mut batch, hp, &xh, r, &yh)?;
            drop(batch);
        }

        if let Some(hh) = &self.hot_head {
            hh.warm_pipelines(&self.kit)?;
        }
        self.warm_persistent_i8_pipeline()?;

        // Pre-compile both single-slot (BATCHED=false) and multi-slot (BATCHED=true) conv2tap
        // pipelines (with and without residual add) so C >= 2 drafts never JIT-stall.
        let h = self.cfg.hidden;
        let bs = self.cfg.block_size.max(1);
        let crows = self.cfg.conv_projection_rows();
        let l0 = &self.w.layers[0];
        let cx_len = (2 * bs * h) as u64;
        let cd_len = (2 * bs * crows) as u64;
        let cx = View::new(
            b.alloc((cx_len * 2).max(4), BufKind::Scratch)?,
            Elem::BF16,
            cx_len,
        );
        let cd = View::new(
            b.alloc((cd_len * 2).max(4), BufKind::Scratch)?,
            Elem::BF16,
            cd_len,
        );
        let cr = View::new(
            b.alloc((cx_len * 2).max(4), BufKind::Scratch)?,
            Elem::BF16,
            cx_len,
        );
        let co = View::new(
            b.alloc((cx_len * 2).max(4), BufKind::Scratch)?,
            Elem::BF16,
            cx_len,
        );
        for n_s in [1usize, 2usize] {
            let nr = (n_s * bs) as u32;
            let mut batch = b.begin();
            let xv = cx.slice(0, u64::from(nr) * h as u64);
            let dv = cd.slice(0, u64::from(nr) * crows as u64);
            let rv = cr.slice(0, u64::from(nr) * h as u64);
            let ov = co.slice(0, u64::from(nr) * h as u64);
            kernels::conv2tap_batched(
                &self.kit,
                &mut batch,
                &xv,
                nr,
                bs as u32,
                h as u32,
                self.cfg.conv_group as u32,
                &dv,
                &l0.attn_base,
                0,
                None,
                &ov,
            )?;
            kernels::conv2tap_batched(
                &self.kit,
                &mut batch,
                &xv,
                nr,
                bs as u32,
                h as u32,
                self.cfg.conv_group as u32,
                &dv,
                &l0.attn_base,
                1,
                Some(&rv),
                &ov,
            )?;
            if h <= 4096 {
                let nv = cx.slice(0, u64::from(nr) * h as u64);
                kernels::conv2tap_resid_rms_batched(
                    &self.kit,
                    &mut batch,
                    &xv,
                    nr,
                    bs as u32,
                    h as u32,
                    self.cfg.conv_group as u32,
                    &dv,
                    &l0.attn_base,
                    &rv,
                    &l0.post_norm,
                    self.cfg.rms_eps,
                    Some(&ov),
                    &nv,
                )?;
                if n_s == 1 {
                    kernels::conv2tap_resid_rms_batched(
                        &self.kit,
                        &mut batch,
                        &xv,
                        nr,
                        bs as u32,
                        h as u32,
                        self.cfg.conv_group as u32,
                        &dv,
                        &l0.mlp_base,
                        &rv,
                        &self.w.norm,
                        self.cfg.rms_eps,
                        None,
                        &nv,
                    )?;
                }
            }
            drop(batch);
        }
        if self.cfg.head_dim == 128 {
            let mut batch = b.begin();
            let kw = (bs * self.cfg.kv_width()) as u64;
            let qw = (bs * self.cfg.q_width()) as u64;
            let kb = View::new(b.alloc((kw * 2).max(4), BufKind::Scratch)?, Elem::BF16, kw);
            let qb = View::new(b.alloc((qw * 2).max(4), BufKind::Scratch)?, Elem::BF16, qw);
            let tb = kernels::rope_tables(&self.kit, &mut batch, self.cfg.rope_theta, 128, 0, bs)?;
            kernels::qknorm_rope_hd128_inplace(
                &self.kit,
                &mut batch,
                &kb,
                &qb,
                &l0.k_norm,
                &l0.q_norm,
                &tb.0,
                &tb.1,
                &tb.0,
                &tb.1,
                bs as u32,
                bs as u32,
                self.cfg.kv_heads as u32,
                self.cfg.heads as u32,
                self.cfg.rms_eps,
            )?;
            drop(batch);
        }

        Ok(())
    }

    /// An empty ring for one request.
    pub fn new_ring(&self) -> Result<GpuRing<B>> {
        GpuRing::new(self.kit.backend(), &self.cfg)
    }

    fn heads(&self) -> Heads {
        Heads {
            heads: self.cfg.heads as u32,
            kv_heads: self.cfg.kv_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            window: self.cfg.sliding_window as u32,
            is_causal: self.cfg.is_causal,
        }
    }

    /// RMS norm with weight over rows of `d`, into a new scratch view.
    fn rms(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: usize,
        d: usize,
        w: &View<B>,
    ) -> Result<View<B>> {
        let out = self.kit.scratch(batch, Elem::BF16, (rows * d) as u64)?;
        self.rms_into(batch, x, rows, d, w, &out)?;
        Ok(out)
    }

    fn rms_into(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: usize,
        d: usize,
        w: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        self.kit.ops.rms_norm(
            batch,
            x,
            rows as u32,
            d as u32,
            Some(w),
            self.cfg.rms_eps,
            out,
        )
    }

    /// `w · x` for `rows` rows, BF16 out, into `out`.
    pub(crate) fn linear_into(
        &self,
        batch: &mut B::Batch,
        w: &DrafterMat<B>,
        x: &View<B>,
        rows: usize,
        out: &View<B>,
    ) -> Result<()> {
        match w {
            DrafterMat::Bf16(pw) => kernels::matmul_bf16(&self.kit, batch, pw, x, rows as u32, out),
            DrafterMat::Int8 {
                w,
                s,
                out_features,
                in_features,
            } => kernels::matmul_i8_row(
                &self.kit,
                batch,
                w,
                s,
                *out_features,
                *in_features,
                x,
                rows as u32,
                out,
            ),
        }
    }

    /// `w · x` for `rows` rows, BF16 out, into a new scratch view.
    fn linear(
        &self,
        batch: &mut B::Batch,
        w: &DrafterMat<B>,
        x: &View<B>,
        rows: usize,
    ) -> Result<View<B>> {
        let out = self
            .kit
            .scratch(batch, Elem::BF16, rows as u64 * u64::from(w.out_features()))?;
        self.linear_into(batch, w, x, rows, &out)?;
        Ok(out)
    }

    /// `BF16(silu(gate(x)) * up(x))` for `rows` rows: fuses `gate + up + silu_mul` into one
    /// Metal 4 NAX dispatch when `kit.has_body_nax()` and both matrices are INT8.
    fn mlp_silu(
        &self,
        batch: &mut B::Batch,
        l: &LayerW<B>,
        x: &View<B>,
        rows: usize,
    ) -> Result<View<B>> {
        let mid = self
            .kit
            .scratch(batch, Elem::BF16, (rows * self.cfg.intermediate) as u64)?;
        if let (
            DrafterMat::Int8 {
                w: wg,
                s: sg,
                out_features: og,
                in_features: ig,
            },
            DrafterMat::Int8 {
                w: wu,
                s: su,
                out_features: ou,
                in_features: iu,
            },
        ) = (&l.gate, &l.up)
            && og == ou
            && ig == iu
        {
            if self.kit.has_body_nax() {
                kernels::gate_up_silu_i8_nax(
                    &self.kit,
                    batch,
                    wg,
                    sg,
                    wu,
                    su,
                    *og,
                    *ig,
                    x,
                    rows as u32,
                    &mid,
                )?;
                return Ok(mid);
            } else if ig.is_multiple_of(4) {
                kernels::gate_up_silu_i8_row_simd(
                    &self.kit,
                    batch,
                    wg,
                    sg,
                    wu,
                    su,
                    *og,
                    *ig,
                    x,
                    rows as u32,
                    &mid,
                )?;
                return Ok(mid);
            }
        }
        let g = self.linear(batch, &l.gate, x, rows)?;
        let u = self.linear(batch, &l.up, x, rows)?;
        kernels::silu_mul(&self.kit, batch, &g, &u, &mid)?;
        Ok(mid)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: usize,
        delta: &View<B>,
        base: &View<B>,
        side: u32,
        res: Option<&View<B>>,
        into: Option<&View<B>>,
    ) -> Result<View<B>> {
        let h = self.cfg.hidden;
        let out = match into {
            Some(v) => v.clone(),
            None => self.kit.scratch(batch, Elem::BF16, (rows * h) as u64)?,
        };
        kernels::conv2tap(
            &self.kit,
            batch,
            x,
            rows as u32,
            h as u32,
            self.cfg.conv_group as u32,
            delta,
            base,
            side,
            res,
            &out,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_batched(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: usize,
        slot_rows: usize,
        delta: &View<B>,
        base: &View<B>,
        side: u32,
        res: Option<&View<B>>,
        into: Option<&View<B>>,
    ) -> Result<View<B>> {
        let h = self.cfg.hidden;
        let out = match into {
            Some(v) => v.clone(),
            None => self.kit.scratch(batch, Elem::BF16, (rows * h) as u64)?,
        };
        kernels::conv2tap_batched(
            &self.kit,
            batch,
            x,
            rows as u32,
            slot_rows as u32,
            h as u32,
            self.cfg.conv_group as u32,
            delta,
            base,
            side,
            res,
            &out,
        )?;
        Ok(out)
    }

    /// The block forward in `batch`: `x0` BF16 `[rows][hidden]` (the target's embedding of
    /// `[root, mask × (rows − 1)]`), row `t` at position `anchor + t`. The ring is read only when it ends at `anchor`
    /// (else the round drafts blind, as the twin). Returns the final-normed hidden rows `0..out_rows`, BF16
    /// `[out_rows][hidden]`, into `out` (a buffer the caller owns: scratch views return to the pool once the batch has
    /// run, so a result read afterwards must not be one).
    #[allow(clippy::too_many_arguments)]
    pub fn block(
        &self,
        batch: &mut B::Batch,
        ring: &GpuRing<B>,
        x0: &View<B>,
        rows: usize,
        out_rows: usize,
        anchor: u64,
        out: &View<B>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        if rows == 0 || rows > cfg.block_size || out_rows == 0 || out_rows > rows {
            return Err(ops::OpsError::Shape(format!(
                "block of {rows} rows, {out_rows} out (block {})",
                cfg.block_size
            )));
        }
        if x0.elem != Elem::BF16 || x0.len != (rows * h) as u64 {
            return Err(ops::OpsError::ViewMismatch {
                what: "x0",
                detail: format!("{:?} × {}, want BF16 [{rows}][{h}]", x0.elem, x0.len),
            });
        }
        if out.elem != Elem::BF16 || out.len != (out_rows * h) as u64 {
            return Err(ops::OpsError::ViewMismatch {
                what: "out",
                detail: format!("{:?} × {}, want BF16 [{out_rows}][{h}]", out.elem, out.len),
            });
        }
        let tables =
            kernels::rope_tables(&self.kit, batch, cfg.rope_theta, cfg.head_dim, anchor, rows)?;
        if self.try_block_persistent_i8(batch, ring, x0, rows, out_rows, anchor, &tables, out)? {
            return Ok(());
        }
        let last = cfg.num_layers - 1;
        let fuse_conv_rms = h <= 4096;
        let mut x = x0.clone();
        let mut n_cur = if fuse_conv_rms {
            Some(self.rms(batch, &x, rows, h, &self.w.layers[0].input_norm)?)
        } else {
            None
        };
        for li in 0..cfg.num_layers {
            // Rows this layer must produce: all of them, except the last layer's `out_rows`.
            let r = if li == last { out_rows } else { rows };
            let next_norm = if fuse_conv_rms {
                if li < last {
                    Some((&self.w.layers[li + 1].input_norm, None))
                } else {
                    Some((&self.w.norm, Some(out)))
                }
            } else {
                None
            };
            let (x_next, n_next) = self.layer_with(
                batch,
                ring,
                li,
                &x,
                n_cur.as_ref(),
                rows,
                r,
                anchor,
                &tables,
                None,
                next_norm,
            )?;
            x = x_next;
            n_cur = n_next;
        }
        if fuse_conv_rms {
            Ok(())
        } else {
            self.rms_into(batch, &x, out_rows, h, &self.w.norm, out)
        }
    }

    /// Batched 2-slot block forward in `batch`: delegates to [`Self::block_batch`] (0-ULP bit-exact
    /// per slot, Tier 2).
    #[allow(clippy::too_many_arguments)]
    pub fn block_pair(
        &self,
        batch: &mut B::Batch,
        x0: &View<B>,
        rows: usize,
        ring_a: &GpuRing<B>,
        out_rows_a: usize,
        anchor_a: u64,
        out_a: &View<B>,
        ring_b: &GpuRing<B>,
        out_rows_b: usize,
        anchor_b: u64,
        out_b: &View<B>,
    ) -> Result<()> {
        self.block_batch(
            batch,
            x0,
            rows,
            &[
                (ring_a, out_rows_a, anchor_a, out_a),
                (ring_b, out_rows_b, anchor_b, out_b),
            ],
        )
    }

    /// Batched N-slot block forward in `batch`: `x0` is BF16 `[slots.len() * rows][hidden]`,
    /// sharing every linear projection, RMS norm, RoPE, SiLU multiply, and uniform-row grouped
    /// convs across all `N` slots in one pass while keeping tap-1 shifts and ring-backed
    /// `block_attend` strictly isolated per slot (0-ULP bit-exact per slot).
    #[allow(clippy::type_complexity)]
    pub fn block_batch(
        &self,
        batch: &mut B::Batch,
        x0: &View<B>,
        rows: usize,
        slots: &[(&GpuRing<B>, usize, u64, &View<B>)],
    ) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let n_slots = slots.len();
        if n_slots == 0 || rows == 0 || rows > cfg.block_size {
            return Err(ops::OpsError::Shape(format!(
                "block_batch of {n_slots} slots × {rows} rows (block {})",
                cfg.block_size
            )));
        }
        if n_slots == 1 {
            let (ring, out_r, anchor, out_v) = slots[0];
            return self.block(batch, ring, x0, rows, out_r, anchor, out_v);
        }
        for (i, &(_, out_r, _, _)) in slots.iter().enumerate() {
            if out_r == 0 || out_r > rows {
                return Err(ops::OpsError::Shape(format!(
                    "block_batch slot {i} out_rows {out_r} not in 1..={rows}"
                )));
            }
        }
        let tot = n_slots * rows;
        if x0.elem != Elem::BF16 || x0.len != (tot * h) as u64 {
            return Err(ops::OpsError::ViewMismatch {
                what: "x0",
                detail: format!("{:?} × {}, want BF16 [{tot}][{h}]", x0.elem, x0.len),
            });
        }
        let k_segs: Vec<(u64, usize)> = slots.iter().map(|&(_, _, a, _)| (a, rows)).collect();
        let tables_tot =
            kernels::rope_tables_batch(&self.kit, batch, cfg.rope_theta, cfg.head_dim, &k_segs)?;
        let all_full = slots.iter().all(|&(_, out_r, _, _)| out_r == rows);
        let tables_q_last = if all_full {
            None
        } else {
            let q_segs: Vec<(u64, usize)> =
                slots.iter().map(|&(_, out_r, a, _)| (a, out_r)).collect();
            Some(kernels::rope_tables_batch(
                &self.kit,
                batch,
                cfg.rope_theta,
                cfg.head_dim,
                &q_segs,
            )?)
        };
        let last = cfg.num_layers - 1;
        let mut x = x0.clone();
        let mut out_rs: Vec<usize> = vec![rows; n_slots];
        for li in 0..cfg.num_layers {
            let q_tables = if li == last {
                for (i, &(_, out_r, _, _)) in slots.iter().enumerate() {
                    out_rs[i] = out_r;
                }
                tables_q_last.as_ref().unwrap_or(&tables_tot)
            } else {
                &tables_tot
            };
            x = self.layer_batch(batch, li, &x, rows, slots, &out_rs, &tables_tot, q_tables)?;
        }
        let r_tot: usize = slots.iter().map(|s| s.1).sum();
        let y_norm = self.rms(batch, &x, r_tot, h, &self.w.norm)?;
        let mut off = 0usize;
        for &(_, out_r, _, out_v) in slots {
            self.kit.ops.copy(
                batch,
                &y_norm.slice((off * h) as u64, (out_r * h) as u64),
                out_v,
            )?;
            off += out_r;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn layer_batch(
        &self,
        batch: &mut B::Batch,
        li: usize,
        x: &View<B>,
        rows: usize,
        slots: &[(&GpuRing<B>, usize, u64, &View<B>)],
        out_rs: &[usize],
        k_tables: &(View<B>, View<B>),
        q_tables: &(View<B>, View<B>),
    ) -> Result<View<B>> {
        let cfg = &self.cfg;
        let kit = &self.kit;
        let h = cfg.hidden;
        let (qw, kvw, crows) = (cfg.q_width(), cfg.kv_width(), cfg.conv_projection_rows());
        let l = &self.w.layers[li];
        let n_slots = slots.len();
        let tot = n_slots * rows;
        let r_tot: usize = out_rs.iter().sum();

        let n = self.rms(batch, x, tot, h, &l.input_norm)?;
        let (delta, a) = if !kit.has_body_nax()
            && h.is_multiple_of(4)
            && let DrafterMat::Int8 {
                w: wp,
                s: sp,
                out_features: crw_f,
                in_features: ip,
            } = &l.attn_proj
            && *ip as usize == h
            && *crw_f as usize == crows
        {
            let delta = kit.scratch(batch, Elem::BF16, (tot * crows) as u64)?;
            let a = kit.scratch(batch, Elem::BF16, (tot * h) as u64)?;
            kernels::proj_conv_side0_i8_batched(
                kit,
                batch,
                wp,
                sp,
                &n,
                &l.attn_base,
                tot as u32,
                rows as u32,
                h as u32,
                cfg.conv_group as u32,
                &delta,
                &a,
            )?;
            (delta, a)
        } else {
            let delta = self.linear(batch, &l.attn_proj, &n, tot)?;
            let a = self.conv_batched(batch, &n, tot, rows, &delta, &l.attn_base, 0, None, None)?;
            (delta, a)
        };

        let all_full = out_rs.iter().all(|&r| r == rows);
        let (k, v, q) = if all_full
            && !kit.has_body_nax()
            && h.is_multiple_of(4)
            && let (
                DrafterMat::Int8 {
                    w: wk,
                    s: sk,
                    out_features: kvw_f,
                    in_features: ik,
                },
                DrafterMat::Int8 {
                    w: wv,
                    s: sv,
                    out_features: vw_f,
                    in_features: iv,
                },
                DrafterMat::Int8 {
                    w: wq,
                    s: sq,
                    out_features: qw_f,
                    in_features: iq,
                },
            ) = (&l.k, &l.v, &l.q)
            && kvw_f == vw_f
            && ik == iv
            && ik == iq
        {
            let k = kit.scratch(batch, Elem::BF16, (tot * kvw) as u64)?;
            let v = kit.scratch(batch, Elem::BF16, (tot * kvw) as u64)?;
            let q = kit.scratch(batch, Elem::BF16, (r_tot * qw) as u64)?;
            kernels::kvq_i8_row_simd(
                kit,
                batch,
                wk,
                sk,
                wv,
                sv,
                wq,
                sq,
                *kvw_f,
                *qw_f,
                *ik,
                &a,
                tot as u32,
                r_tot as u32,
                &k,
                &v,
                &q,
            )?;
            (k, v, q)
        } else {
            let k = self.linear(batch, &l.k, &a, tot)?;
            let v = self.linear(batch, &l.v, &a, tot)?;
            let a_q = if all_full {
                a.slice(0, (r_tot * h) as u64)
            } else {
                let aq = kit.scratch(batch, Elem::BF16, (r_tot * h) as u64)?;
                let mut r_off = 0usize;
                for (s, &rs) in out_rs.iter().enumerate() {
                    let row_off = s * rows;
                    kit.ops.copy(
                        batch,
                        &a.slice((row_off * h) as u64, (rs * h) as u64),
                        &aq.slice((r_off * h) as u64, (rs * h) as u64),
                    )?;
                    r_off += rs;
                }
                aq
            };
            let q = self.linear(batch, &l.q, &a_q, r_tot)?;
            (k, v, q)
        };

        let (k_rot, q_rot) = if cfg.head_dim == 128 {
            kernels::qknorm_rope_hd128_inplace(
                kit,
                batch,
                &k,
                &q,
                &l.k_norm,
                &l.q_norm,
                &k_tables.0,
                &k_tables.1,
                &q_tables.0,
                &q_tables.1,
                tot as u32,
                r_tot as u32,
                cfg.kv_heads as u32,
                cfg.heads as u32,
                cfg.rms_eps,
            )?;
            (k, q)
        } else {
            let kn = self.rms(batch, &k, tot * cfg.kv_heads, cfg.head_dim, &l.k_norm)?;
            let qn = self.rms(batch, &q, r_tot * cfg.heads, cfg.head_dim, &l.q_norm)?;

            let k_rot = kit.scratch(batch, Elem::BF16, (tot * kvw) as u64)?;
            let q_rot = kit.scratch(batch, Elem::BF16, (r_tot * qw) as u64)?;
            kernels::rope(
                kit,
                batch,
                &kn,
                tot as u32,
                cfg.kv_heads as u32,
                cfg.head_dim as u32,
                &k_tables.0,
                &k_tables.1,
                0,
                tot as u32,
                &k_rot,
            )?;
            kernels::rope(
                kit,
                batch,
                &qn,
                r_tot as u32,
                cfg.heads as u32,
                cfg.head_dim as u32,
                &q_tables.0,
                &q_tables.1,
                0,
                r_tot as u32,
                &q_rot,
            )?;
            (k_rot, q_rot)
        };

        let att = kit.scratch(batch, Elem::BF16, (r_tot * qw) as u64)?;
        let mut r_off = 0usize;
        for s in 0..n_slots {
            let rs = out_rs[s];
            let row_off = s * rows;
            let (ring, _, anchor, _) = slots[s];
            let ks = k_rot.slice((row_off * kvw) as u64, (rows * kvw) as u64);
            let qs = q_rot.slice((r_off * qw) as u64, (rs * qw) as u64);
            let use_ring = !ring.is_empty() && ring.end() == anchor;
            let (rk, rv) = (ring.k(li), ring.v(li));
            let keys = use_ring.then(|| RingKeys {
                k: &rk,
                v: &rv,
                cap: ring.cap() as u32,
                base: ring.base(),
                len: ring.len() as u32,
            });
            let att_s = att.slice((r_off * qw) as u64, (rs * qw) as u64);
            kernels::block_attend(
                kit,
                batch,
                &qs,
                rs as u32,
                &ks,
                &v.slice((row_off * kvw) as u64, (rows * kvw) as u64),
                rows as u32,
                keys,
                anchor,
                self.heads(),
                &att_s,
            )?;
            r_off += rs;
        }

        let o = self.linear(batch, &l.o, &att, r_tot)?;
        let (hres, n2) = if all_full && h <= 4096 {
            let hres = kit.scratch(batch, Elem::BF16, (tot * h) as u64)?;
            let n2 = kit.scratch(batch, Elem::BF16, (tot * h) as u64)?;
            kernels::conv2tap_resid_rms_batched(
                kit,
                batch,
                &o,
                tot as u32,
                rows as u32,
                h as u32,
                cfg.conv_group as u32,
                &delta,
                &l.attn_base,
                x,
                &l.post_norm,
                cfg.rms_eps,
                Some(&hres),
                &n2,
            )?;
            (hres, n2)
        } else {
            let hres = if all_full {
                self.conv_batched(batch, &o, tot, rows, &delta, &l.attn_base, 1, Some(x), None)?
            } else {
                let hr = kit.scratch(batch, Elem::BF16, (r_tot * h) as u64)?;
                let mut r_off = 0usize;
                for (s, &rs) in out_rs.iter().enumerate() {
                    let row_off = s * rows;
                    let _ = self.conv(
                        batch,
                        &o.slice((r_off * h) as u64, (rs * h) as u64),
                        rs,
                        &delta.slice((row_off * crows) as u64, (rs * crows) as u64),
                        &l.attn_base,
                        1,
                        Some(&x.slice((row_off * h) as u64, (rs * h) as u64)),
                        Some(&hr.slice((r_off * h) as u64, (rs * h) as u64)),
                    )?;
                    r_off += rs;
                }
                hr
            };
            let n2 = self.rms(batch, &hres, r_tot, h, &l.post_norm)?;
            (hres, n2)
        };

        let uniform_out_r = out_rs.windows(2).all(|w| w[0] == w[1]);
        let (delta2, f) = if uniform_out_r
            && !kit.has_body_nax()
            && h.is_multiple_of(4)
            && let DrafterMat::Int8 {
                w: wp,
                s: sp,
                out_features: crw_f,
                in_features: ip,
            } = &l.mlp_proj
            && *ip as usize == h
            && *crw_f as usize == crows
        {
            let delta2 = kit.scratch(batch, Elem::BF16, (r_tot * crows) as u64)?;
            let f = kit.scratch(batch, Elem::BF16, (r_tot * h) as u64)?;
            kernels::proj_conv_side0_i8_batched(
                kit,
                batch,
                wp,
                sp,
                &n2,
                &l.mlp_base,
                r_tot as u32,
                out_rs[0] as u32,
                h as u32,
                cfg.conv_group as u32,
                &delta2,
                &f,
            )?;
            (delta2, f)
        } else {
            let delta2 = self.linear(batch, &l.mlp_proj, &n2, r_tot)?;
            let f = if uniform_out_r {
                self.conv_batched(
                    batch,
                    &n2,
                    r_tot,
                    out_rs[0],
                    &delta2,
                    &l.mlp_base,
                    0,
                    None,
                    None,
                )?
            } else {
                let fb = kit.scratch(batch, Elem::BF16, (r_tot * h) as u64)?;
                let mut r_off = 0usize;
                for &rs in out_rs {
                    let _ = self.conv(
                        batch,
                        &n2.slice((r_off * h) as u64, (rs * h) as u64),
                        rs,
                        &delta2.slice((r_off * crows) as u64, (rs * crows) as u64),
                        &l.mlp_base,
                        0,
                        None,
                        Some(&fb.slice((r_off * h) as u64, (rs * h) as u64)),
                    )?;
                    r_off += rs;
                }
                fb
            };
            (delta2, f)
        };

        let mid = self.mlp_silu(batch, l, &f, r_tot)?;
        let d = self.linear(batch, &l.down, &mid, r_tot)?;
        let out = if uniform_out_r {
            self.conv_batched(
                batch,
                &d,
                r_tot,
                out_rs[0],
                &delta2,
                &l.mlp_base,
                1,
                Some(&hres),
                None,
            )?
        } else {
            let ob = kit.scratch(batch, Elem::BF16, (r_tot * h) as u64)?;
            let mut r_off = 0usize;
            for &rs in out_rs {
                let _ = self.conv(
                    batch,
                    &d.slice((r_off * h) as u64, (rs * h) as u64),
                    rs,
                    &delta2.slice((r_off * crows) as u64, (rs * crows) as u64),
                    &l.mlp_base,
                    1,
                    Some(&hres.slice((r_off * h) as u64, (rs * h) as u64)),
                    Some(&ob.slice((r_off * h) as u64, (rs * h) as u64)),
                )?;
                r_off += rs;
            }
            ob
        };
        Ok(out)
    }

    /// Layer `li` of the block forward in `batch`: `x` BF16 `[rows][hidden]` (row `t` at `anchor + t`); returns its
    /// output rows `0..out_rows` into `out` (BF16 `[out_rows][hidden]`; keys and values still cover all `rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn layer(
        &self,
        batch: &mut B::Batch,
        ring: &GpuRing<B>,
        li: usize,
        x: &View<B>,
        rows: usize,
        out_rows: usize,
        anchor: u64,
        out: &View<B>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        if li >= cfg.num_layers || rows == 0 || out_rows == 0 || out_rows > rows {
            return Err(ops::OpsError::Shape(format!(
                "layer {li} of {rows} rows, {out_rows} out"
            )));
        }
        let tables =
            kernels::rope_tables(&self.kit, batch, cfg.rope_theta, cfg.head_dim, anchor, rows)?;
        self.layer_with(
            batch,
            ring,
            li,
            x,
            None,
            rows,
            out_rows,
            anchor,
            &tables,
            Some(out),
            None,
        )
        .map(|_| ())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn layer_with(
        &self,
        batch: &mut B::Batch,
        ring: &GpuRing<B>,
        li: usize,
        x: &View<B>,
        n_in: Option<&View<B>>,
        rows: usize,
        r: usize,
        anchor: u64,
        tables: &(View<B>, View<B>),
        into: Option<&View<B>>,
        next_norm: Option<(&View<B>, Option<&View<B>>)>,
    ) -> Result<(View<B>, Option<View<B>>)> {
        let cfg = &self.cfg;
        let kit = &self.kit;
        let h = cfg.hidden;
        let (qw, kvw, crows) = (cfg.q_width(), cfg.kv_width(), cfg.conv_projection_rows());
        let l = &self.w.layers[li];
        let use_ring = !ring.is_empty() && ring.end() == anchor;
        // Attention sublayer (keys and values over every block row).
        let n = match n_in {
            Some(v) => v.clone(),
            None => self.rms(batch, x, rows, h, &l.input_norm)?,
        };
        let (delta, a) = if !kit.has_body_nax()
            && h.is_multiple_of(4)
            && let DrafterMat::Int8 {
                w: wp,
                s: sp,
                out_features: crw_f,
                in_features: ip,
            } = &l.attn_proj
            && *ip as usize == h
            && *crw_f as usize == crows
        {
            let delta = kit.scratch(batch, Elem::BF16, (rows * crows) as u64)?;
            let a = kit.scratch(batch, Elem::BF16, (rows * h) as u64)?;
            kernels::proj_conv_side0_i8_batched(
                kit,
                batch,
                wp,
                sp,
                &n,
                &l.attn_base,
                rows as u32,
                rows as u32,
                h as u32,
                cfg.conv_group as u32,
                &delta,
                &a,
            )?;
            (delta, a)
        } else {
            let delta = self.linear(batch, &l.attn_proj, &n, rows)?;
            let a = self.conv(batch, &n, rows, &delta, &l.attn_base, 0, None, None)?;
            (delta, a)
        };
        let (k, v, q) = if !kit.has_body_nax()
            && h.is_multiple_of(4)
            && let (
                DrafterMat::Int8 {
                    w: wk,
                    s: sk,
                    out_features: kvw_f,
                    in_features: ik,
                },
                DrafterMat::Int8 {
                    w: wv,
                    s: sv,
                    out_features: vw_f,
                    in_features: iv,
                },
                DrafterMat::Int8 {
                    w: wq,
                    s: sq,
                    out_features: qw_f,
                    in_features: iq,
                },
            ) = (&l.k, &l.v, &l.q)
            && kvw_f == vw_f
            && ik == iv
            && ik == iq
        {
            let k = kit.scratch(batch, Elem::BF16, (rows * kvw) as u64)?;
            let v = kit.scratch(batch, Elem::BF16, (rows * kvw) as u64)?;
            let q = kit.scratch(batch, Elem::BF16, (r * qw) as u64)?;
            kernels::kvq_i8_row_simd(
                kit,
                batch,
                wk,
                sk,
                wv,
                sv,
                wq,
                sq,
                *kvw_f,
                *qw_f,
                *ik,
                &a,
                rows as u32,
                r as u32,
                &k,
                &v,
                &q,
            )?;
            (k, v, q)
        } else {
            let k = self.linear(batch, &l.k, &a, rows)?;
            let v = self.linear(batch, &l.v, &a, rows)?;
            let q = self.linear(batch, &l.q, &a.slice(0, (r * h) as u64), r)?;
            (k, v, q)
        };
        let half_k = (rows * cfg.head_dim / 2) as u64;
        let half_q = (r * cfg.head_dim / 2) as u64;
        let (k, q) = if cfg.head_dim == 128 {
            kernels::qknorm_rope_hd128_inplace(
                kit,
                batch,
                &k,
                &q,
                &l.k_norm,
                &l.q_norm,
                &tables.0.slice(0, half_k),
                &tables.1.slice(0, half_k),
                &tables.0.slice(0, half_q),
                &tables.1.slice(0, half_q),
                rows as u32,
                r as u32,
                cfg.kv_heads as u32,
                cfg.heads as u32,
                cfg.rms_eps,
            )?;
            (k, q)
        } else {
            let kn = self.rms(batch, &k, rows * cfg.kv_heads, cfg.head_dim, &l.k_norm)?;
            let qn = self.rms(batch, &q, r * cfg.heads, cfg.head_dim, &l.q_norm)?;
            let k_rot = kit.scratch(batch, Elem::BF16, (rows * kvw) as u64)?;
            let q_rot = kit.scratch(batch, Elem::BF16, (r * qw) as u64)?;
            kernels::rope(
                kit,
                batch,
                &kn,
                rows as u32,
                cfg.kv_heads as u32,
                cfg.head_dim as u32,
                &tables.0.slice(0, half_k),
                &tables.1.slice(0, half_k),
                0,
                rows as u32,
                &k_rot,
            )?;
            kernels::rope(
                kit,
                batch,
                &qn,
                r as u32,
                cfg.heads as u32,
                cfg.head_dim as u32,
                &tables.0.slice(0, half_q),
                &tables.1.slice(0, half_q),
                0,
                r as u32,
                &q_rot,
            )?;
            (k_rot, q_rot)
        };
        let att = kit.scratch(batch, Elem::BF16, (r * qw) as u64)?;
        let (rk, rv) = (ring.k(li), ring.v(li));
        let keys = use_ring.then(|| RingKeys {
            k: &rk,
            v: &rv,
            cap: ring.cap() as u32,
            base: ring.base(),
            len: ring.len() as u32,
        });
        kernels::block_attend(
            kit,
            batch,
            &q,
            r as u32,
            &k,
            &v,
            rows as u32,
            keys,
            anchor,
            self.heads(),
            &att,
        )?;
        let o = self.linear(batch, &l.o, &att, r)?;
        let xr = x.slice(0, (r * h) as u64);
        let delta_r = delta.slice(0, (r * crows) as u64);
        let (hres, n2) = if h <= 4096 {
            let hres = kit.scratch(batch, Elem::BF16, (r * h) as u64)?;
            let n2 = kit.scratch(batch, Elem::BF16, (r * h) as u64)?;
            kernels::conv2tap_resid_rms_batched(
                kit,
                batch,
                &o,
                r as u32,
                r as u32,
                h as u32,
                cfg.conv_group as u32,
                &delta_r,
                &l.attn_base,
                &xr,
                &l.post_norm,
                cfg.rms_eps,
                Some(&hres),
                &n2,
            )?;
            (hres, n2)
        } else {
            let hres = self.conv(batch, &o, r, &delta_r, &l.attn_base, 1, Some(&xr), None)?;
            let n2 = self.rms(batch, &hres, r, h, &l.post_norm)?;
            (hres, n2)
        };
        // MLP sublayer.
        let (delta2, f) = if !kit.has_body_nax()
            && h.is_multiple_of(4)
            && let DrafterMat::Int8 {
                w: wp,
                s: sp,
                out_features: crw_f,
                in_features: ip,
            } = &l.mlp_proj
            && *ip as usize == h
            && *crw_f as usize == crows
        {
            let delta2 = kit.scratch(batch, Elem::BF16, (r * crows) as u64)?;
            let f = kit.scratch(batch, Elem::BF16, (r * h) as u64)?;
            kernels::proj_conv_side0_i8_batched(
                kit,
                batch,
                wp,
                sp,
                &n2,
                &l.mlp_base,
                r as u32,
                r as u32,
                h as u32,
                cfg.conv_group as u32,
                &delta2,
                &f,
            )?;
            (delta2, f)
        } else {
            let delta2 = self.linear(batch, &l.mlp_proj, &n2, r)?;
            let f = self.conv(batch, &n2, r, &delta2, &l.mlp_base, 0, None, None)?;
            (delta2, f)
        };
        let mid = self.mlp_silu(batch, l, &f, r)?;
        let d = self.linear(batch, &l.down, &mid, r)?;
        if let Some((norm_w, final_out)) = next_norm
            && h <= 4096
        {
            if let Some(fout) = final_out {
                // Final layer: skip writing un-normed `x_next` completely, emit final norm directly to `fout`.
                kernels::conv2tap_resid_rms_batched(
                    kit,
                    batch,
                    &d,
                    r as u32,
                    r as u32,
                    h as u32,
                    cfg.conv_group as u32,
                    &delta2,
                    &l.mlp_base,
                    &hres,
                    norm_w,
                    cfg.rms_eps,
                    None,
                    fout,
                )?;
                return Ok((fout.clone(), None));
            }
            let x_next = match into {
                Some(v) => v.clone(),
                None => kit.scratch(batch, Elem::BF16, (r * h) as u64)?,
            };
            let n_next = kit.scratch(batch, Elem::BF16, (r * h) as u64)?;
            kernels::conv2tap_resid_rms_batched(
                kit,
                batch,
                &d,
                r as u32,
                r as u32,
                h as u32,
                cfg.conv_group as u32,
                &delta2,
                &l.mlp_base,
                &hres,
                norm_w,
                cfg.rms_eps,
                Some(&x_next),
                &n_next,
            )?;
            return Ok((x_next, Some(n_next)));
        }
        let x_next = self.conv(batch, &d, r, &delta2, &l.mlp_base, 1, Some(&hres), into)?;
        Ok((x_next, None))
    }
}
