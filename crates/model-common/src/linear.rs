//! Linears and the compute context: a linear is an `hrnax-v1` quantized matrix (`HrnaxKernels`), an exact
//! BF16 matrix on the Gate N0 kernels (`hrnax-v3` `attn_tiers = bf16`, loaded with
//! [`Linear::load_bf16`]), or a plain matrix (`ops::matmul`).

use std::sync::{Arc, Mutex};

use gpu_rt::{Backend, Elem, PipeCache, View};
use hrnax_kernels::{
    Bf16DenseLinear, Bf16Proj, HfullGroup, HrnaxDenseLinear, HrnaxKernels, HrnaxZipfHead, HwClass,
    Phase, RotatedInput, Tier, WaveProj,
};
use ops::{Ops, PlainWeight};
use safetensors_mmap::Dtype;

use crate::error::{ModelError, Result};
use crate::source::{PLAIN, WeightSource};
use crate::upload::Uploader;

/// What the model computes with: optional `hrnax-v1` kernels, the generic operations,
/// and the model's own kernel families.
pub struct Cx<B: Backend> {
    /// Optional `hrnax-v1` kernel runner (attached when loading an `hrnax-v1` pack; `None` for plain-only).
    pub hrnax: Option<Arc<HrnaxKernels<B>>>,
    pub ops: Arc<Ops<B>>,
    /// The model's own kernels (here: the router; a family adds its own).
    pub mk: Arc<PipeCache<B>>,
    /// Test seam: when on, the forward copies every module boundary here.
    pub trace: Arc<Mutex<Option<Trace<B>>>>,
}

/// A forward's module boundaries: copies of the views (owned buffers, valid after the batch) and host values.
pub struct Trace<B: Backend> {
    pub views: Vec<(String, View<B>)>,
    pub values: Vec<(String, u64)>,
    /// Prepended to every name recorded (the layer sets `L{i}.`).
    pub prefix: String,
}

impl<B: Backend> Trace<B> {
    /// The recorded view `name` (the last one recorded under it).
    pub fn view(&self, name: &str) -> &View<B> {
        &self
            .views
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no trace entry `{name}`"))
            .1
    }

    pub fn value(&self, name: &str) -> u64 {
        self.values
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no trace value `{name}`"))
            .1
    }
}

impl<B: Backend> Clone for Cx<B> {
    fn clone(&self) -> Self {
        Cx {
            hrnax: self.hrnax.as_ref().map(Arc::clone),
            ops: Arc::clone(&self.ops),
            mk: Arc::clone(&self.mk),
            trace: Arc::clone(&self.trace),
        }
    }
}

impl<B: Backend> Cx<B> {
    pub fn new(ops: Arc<Ops<B>>) -> Self {
        let mk = Arc::new(PipeCache::new(Arc::clone(ops.backend())));
        Cx {
            hrnax: None,
            ops,
            mk,
            trace: Arc::new(Mutex::new(None)),
        }
    }

    /// Attach an [`HrnaxKernels`] runner to this compute context.
    pub fn with_hrnax(mut self, hrnax: Arc<HrnaxKernels<B>>) -> Self {
        self.hrnax = Some(hrnax);
        self
    }

    /// Borrow the attached [`HrnaxKernels`] runner, returning an explicit error when absent.
    pub fn hrnax(&self) -> Result<&Arc<HrnaxKernels<B>>> {
        self.hrnax.as_ref().ok_or_else(|| ModelError::Unsupported {
            name: "hrnax".into(),
            why: "HrnaxKernels not attached to compute context Cx".into(),
        })
    }

    /// Starts recording module boundaries (test seam).
    #[doc(hidden)]
    pub fn start_trace(&self) {
        *self.trace.lock().expect("trace lock") = Some(Trace {
            views: Vec::new(),
            values: Vec::new(),
            prefix: String::new(),
        });
    }

    /// Stops recording and returns what was recorded.
    #[doc(hidden)]
    pub fn take_trace(&self) -> Option<Trace<B>> {
        self.trace.lock().expect("trace lock").take()
    }

    pub fn tracing(&self) -> bool {
        self.trace.lock().expect("trace lock").is_some()
    }

    /// When tracing, copies `v` into a fresh buffer under `name`.
    pub fn record(
        &self,
        batch: &mut B::Batch,
        name: impl FnOnce() -> String,
        v: &View<B>,
    ) -> Result<()> {
        if !self.tracing() {
            return Ok(());
        }
        let buf = self
            .backend()
            .alloc(v.bytes().max(4), gpu_rt::BufKind::Scratch)?;
        let copy = View::new(buf, v.elem, v.len);
        self.ops.copy(batch, v, &copy)?;
        if let Some(t) = self.trace.lock().expect("trace lock").as_mut() {
            let n = format!("{}{}", t.prefix, name());
            t.views.push((n, copy));
        }
        Ok(())
    }

    /// When tracing, sets the prefix of later names.
    pub fn trace_prefix(&self, prefix: &str) {
        if let Some(t) = self.trace.lock().expect("trace lock").as_mut() {
            t.prefix = prefix.to_string();
        }
    }

    /// When tracing, records a host value.
    pub fn record_value(&self, name: impl FnOnce() -> String, v: u64) {
        if let Some(t) = self.trace.lock().expect("trace lock").as_mut() {
            let n = format!("{}{}", t.prefix, name());
            t.values.push((n, v));
        }
    }

    pub fn backend(&self) -> &Arc<B> {
        self.ops.backend()
    }

    /// A scratch view leased to `batch` (from the `Ops` pool).
    pub fn scratch(&self, batch: &mut B::Batch, elem: gpu_rt::Elem, len: u64) -> Result<View<B>> {
        Ok(self.ops.scratch(batch, elem, len)?)
    }

    /// True when the active backend supports Apple M5 NAX `matmul2d` matrix units (unless forced to `simd`).
    pub fn has_nax(&self) -> bool {
        if let Some(h) = &self.hrnax {
            return h.hw_class() == HwClass::Nax;
        }
        if std::env::var("HIVE_HRNAX_HW")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("simd"))
        {
            return false;
        }
        let caps = self.backend().caps();
        hrnax_kernels::class::nax_by_rule(&caps.arch_name, caps.os_version)
    }
}

/// Stable identity of a live device view `(base_addr, offset, elem, len)` on unified-memory backends,
/// used to group shared-`(x, su)` `hrnax-v1` projections inside [`Linear::apply_wave`].
fn view_key<B: Backend>(b: &B, v: &View<B>) -> Option<(usize, u64, Elem, u64)> {
    let ptr = b.host_ptr(&v.buf)?;
    Some((ptr.addr().get(), v.offset, v.elem, v.len))
}

/// One linear `in → out`.
pub enum Linear<B: Backend> {
    Hrnax(HrnaxDenseLinear<B>),
    /// `hrnax-v4` Zipf-split unembed head (`16,384 T8 / tail T4` + vocab permutation scatter).
    Zipf(HrnaxZipfHead<B>),
    /// Exact BF16 (`hrnax-v3` `attn_tiers = bf16`).
    Bf16(Bf16Linear<B>),
    Plain(PlainWeight<B>),
}

impl<B: Backend> Linear<B> {
    /// Output head loader: prefers an `hrnax-v4` Zipf-split head under `base` when present,
    /// falling back to [`Linear::load`] for `hrnax-v1`/`v3`/plain heads.
    pub fn load_head(
        src: &dyn WeightSource,
        up: &Uploader<B>,
        base: &str,
        in_f: u32,
        out_f: u32,
    ) -> Result<Self> {
        match up.zipf_head_streamed(src, base, in_f, out_f) {
            Ok(z) => return Ok(Linear::Zipf(z)),
            Err(ModelError::MissingWeight(_)) => {}
            Err(e) => return Err(e),
        }
        Self::load(src, up, base, in_f, out_f)
    }

    /// `hrnax(base)` if the source has one, else `plain(base + ".weight")` (`[out, in]`, F16, BF16 or F32),
    /// else `MissingWeight(base)`. The shape is checked in every branch, and quantized linears stream straight
    /// from storage.
    pub fn load(
        src: &dyn WeightSource,
        up: &Uploader<B>,
        base: &str,
        in_f: u32,
        out_f: u32,
    ) -> Result<Self> {
        match up.hrnax_dense_streamed(src, base, in_f, out_f) {
            Ok(h) => return Ok(Linear::Hrnax(h)),
            Err(ModelError::MissingWeight(_)) => {}
            Err(e) => return Err(e),
        }
        let name = format!("{base}.weight");
        if !src.with_plain(&name, &mut |_, _, _| {}) {
            return Err(ModelError::MissingWeight(base.to_string()));
        }
        let w = up.plain(src, &name, PLAIN, &[u64::from(out_f), u64::from(in_f)])?;
        Ok(Linear::Plain(PlainWeight {
            w,
            groups: 1,
            out_features: out_f,
            in_features: in_f,
        }))
    }

    /// The plain BF16 `{base}.weight` as an exact [`Linear::Bf16`] (see [`Bf16Linear::load`]).
    /// Refuses a source that holds an `hrnax-v1` linear under `base` (one form per linear).
    pub fn load_bf16(
        src: &dyn WeightSource,
        up: &Uploader<B>,
        base: &str,
        in_f: u32,
        out_f: u32,
    ) -> Result<Self> {
        if src.with_hrnax_linear(base, &mut |_| {}) {
            return Err(ModelError::Unsupported {
                name: base.to_string(),
                why: "declared BF16 but the source holds an hrnax quantized linear".into(),
            });
        }
        Ok(Linear::Bf16(Bf16Linear::load(src, up, base, in_f, out_f)?))
    }

    pub fn in_features(&self) -> u32 {
        match self {
            Linear::Hrnax(h) => h.in_features,
            Linear::Zipf(z) => z.in_features,
            Linear::Bf16(b) => b.in_features(),
            Linear::Plain(p) => p.in_features,
        }
    }

    pub fn out_features(&self) -> u32 {
        match self {
            Linear::Hrnax(h) => h.out_features,
            Linear::Zipf(z) => z.vocab_size,
            Linear::Bf16(b) => b.out_features(),
            Linear::Plain(p) => p.out_features,
        }
    }

    pub fn is_hrnax(&self) -> bool {
        matches!(self, Linear::Hrnax(_))
    }

    pub fn is_bf16(&self) -> bool {
        matches!(self, Linear::Bf16(_))
    }

    /// Runs multiple independent linears in one barrier wave:
    /// - HR-NAX linears group projections sharing the exact same `(x, su)` view in BOTH decode and
    ///   prefill, running `hfull_only` ONCE per unique `(x, su)` group and dispatching
    ///   `project_prerotated` for every linear in the group (strictly 0-ULP identical to calling
    ///   `apply` sequentially);
    /// - Plain linears run via `ops::matmul`.
    #[allow(clippy::type_complexity)]
    pub fn apply_wave(
        cx: &Cx<B>,
        batch: &mut B::Batch,
        calls: &[(&Linear<B>, &View<B>, &View<B>)],
        rows: u32,
        phase: Phase,
    ) -> Result<()> {
        let mut hrnaxes = Vec::new();
        let mut plains = Vec::new();
        let mut bf16s = Vec::new();
        for &(lin, x, out) in calls {
            match lin {
                Linear::Hrnax(h) => hrnaxes.push((h, x, out)),
                Linear::Zipf(z) => {
                    cx.hrnax()?.project_zipf_head(
                        batch,
                        z,
                        x,
                        rows,
                        phase,
                        z.vocab_size,
                        0.0,
                        out,
                    )?;
                }
                Linear::Bf16(b) => bf16s.push((b, x, out)),
                Linear::Plain(p) => plains.push((p, x, out)),
            }
        }
        Bf16Linear::apply_wave(cx, batch, &bf16s, rows, phase)?;
        if !hrnaxes.is_empty() {
            let hrnax = cx.hrnax()?;
            let hphase = phase;
            let b = cx.backend().as_ref();
            type ViewKey = (usize, u64, Elem, u64);
            struct RotGroup<'a, B: Backend> {
                key: Option<(ViewKey, ViewKey)>,
                x: &'a View<B>,
                su: &'a View<B>,
                k: u32,
                in_elem: Elem,
                x_rot: View<B>,
                c: View<B>,
            }
            let mut groups: Vec<RotGroup<'_, B>> = Vec::new();
            let mut assign: Vec<usize> = Vec::with_capacity(hrnaxes.len());
            for &(h, x, _) in &hrnaxes {
                h.check()?;
                let pair_key = view_key(b, x).zip(view_key(b, &h.su));
                if let Some(pk) = pair_key
                    && let Some(gi) = groups.iter().position(|g| g.key == Some(pk))
                {
                    assign.push(gi);
                } else {
                    let k = h.in_features;
                    let x_rot = hrnax.scratch(batch, Elem::F16, u64::from(rows) * u64::from(k))?;
                    let c = hrnax.scratch(batch, Elem::F32, u64::from(rows))?;
                    let gi = groups.len();
                    groups.push(RotGroup {
                        key: pair_key,
                        x,
                        su: &h.su,
                        k,
                        in_elem: x.elem,
                        x_rot,
                        c,
                    });
                    assign.push(gi);
                }
            }

            // Opt 3: batch all unique (x, su) rotations sharing (k, in_elem) into one launch
            // (`hfull_only_multi` for 2..=3 groups, `hfull_only` for 1 group).
            let mut rot_buckets: Vec<(u32, Elem, Vec<usize>)> = Vec::new();
            for (gi, g) in groups.iter().enumerate() {
                if let Some((_, _, idxs)) = rot_buckets
                    .iter_mut()
                    .find(|(k, elem, _)| *k == g.k && *elem == g.in_elem)
                {
                    idxs.push(gi);
                } else {
                    rot_buckets.push((g.k, g.in_elem, vec![gi]));
                }
            }
            for (k, _, idxs) in rot_buckets {
                let batch_groups: Vec<HfullGroup<'_, B>> = idxs
                    .iter()
                    .map(|&gi| {
                        let g = &groups[gi];
                        HfullGroup {
                            x: g.x,
                            su_inv: g.su,
                            x_rot_out: &g.x_rot,
                            c_out: &g.c,
                        }
                    })
                    .collect();
                hrnax.hfull_only_batch(batch, &batch_groups, rows, k)?;
            }

            // Opt 2: in Phase::Decode, fuse 2..=5 T8 projections sharing (in_features, out.elem)
            // into ONE `hrnax_t8_decode_multi` dispatch (supporting both shared and per-proj inputs).
            if phase == Phase::Decode {
                let mut t8_buckets: Vec<(u32, Elem, Vec<usize>)> = Vec::new();
                let mut others: Vec<usize> = Vec::new();
                for (i, &(h, _, out)) in hrnaxes.iter().enumerate() {
                    if h.tier == Tier::T8 {
                        if let Some((_, _, idxs)) = t8_buckets
                            .iter_mut()
                            .find(|(k, elem, _)| *k == h.in_features && *elem == out.elem)
                        {
                            idxs.push(i);
                        } else {
                            t8_buckets.push((h.in_features, out.elem, vec![i]));
                        }
                    } else {
                        others.push(i);
                    }
                }
                for (_, _, idxs) in t8_buckets {
                    for chunk in idxs.chunks(5) {
                        if chunk.len() >= 2 {
                            let projs: Vec<WaveProj<'_, B>> = chunk
                                .iter()
                                .map(|&i| {
                                    let (h, _, out) = hrnaxes[i];
                                    let g = &groups[assign[i]];
                                    WaveProj {
                                        lin: h,
                                        rot: RotatedInput {
                                            x_rot: &g.x_rot,
                                            c: &g.c,
                                        },
                                        out,
                                    }
                                })
                                .collect();
                            hrnax.project_wave_prerotated(batch, &projs, rows, hphase)?;
                        } else {
                            let i = chunk[0];
                            let (h, _, out) = hrnaxes[i];
                            let g = &groups[assign[i]];
                            hrnax.project_prerotated(
                                batch,
                                h,
                                RotatedInput {
                                    x_rot: &g.x_rot,
                                    c: &g.c,
                                },
                                rows,
                                hphase,
                                out,
                            )?;
                        }
                    }
                }
                for i in others {
                    let (h, _, out) = hrnaxes[i];
                    let g = &groups[assign[i]];
                    hrnax.project_prerotated(
                        batch,
                        h,
                        RotatedInput {
                            x_rot: &g.x_rot,
                            c: &g.c,
                        },
                        rows,
                        hphase,
                        out,
                    )?;
                }
            } else {
                for (&(h, _, out), gi) in hrnaxes.iter().zip(assign) {
                    let g = &groups[gi];
                    hrnax.project_prerotated(
                        batch,
                        h,
                        RotatedInput {
                            x_rot: &g.x_rot,
                            c: &g.c,
                        },
                        rows,
                        hphase,
                        out,
                    )?;
                }
            }
        }
        for (p, x, out) in plains {
            cx.ops.matmul(batch, p, x, rows, out)?;
        }
        Ok(())
    }

    /// `out [rows][out] = x [rows][in] · Wᵀ`: an HR-NAX linear by `HrnaxKernels::project`, or a plain matrix by
    /// `ops::matmul`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        phase: Phase,
        out: &View<B>,
    ) -> Result<()> {
        match self {
            Linear::Hrnax(h) => Ok(cx.hrnax()?.project(batch, h, x, rows, phase, out)?),
            Linear::Zipf(z) => Ok(cx.hrnax()?.project_zipf_head(
                batch,
                z,
                x,
                rows,
                phase,
                z.vocab_size,
                0.0,
                out,
            )?),
            Linear::Bf16(b) => b.apply(cx, batch, x, rows, phase, out),
            Linear::Plain(p) => Ok(cx.ops.matmul(batch, p, x, rows, out)?),
        }
    }
}

/// An exact BF16 linear (`hrnax-v3` `attn_tiers = bf16`): the release's BF16 `[out, in]` weight,
/// unrotated, no scales, on the Gate N0 kernels (Plan N, `hrnax-n-dense`).
pub struct Bf16Linear<B: Backend> {
    pub lin: Bf16DenseLinear<B>,
    /// Activation precision of this linear's input (an explicit choice; Phase A found activation
    /// rounding dominates the remaining KL): `F32` (input as computed), `F16` (default) or `BF16`.
    /// Decode/verify read the input in that type; prefill feeds `matmul2d(bfloat, bfloat)` 3 / 2 / 1
    /// exact bfloat planes of it, so prefill sees the same input values as decode.
    pub act: Elem,
}

impl<B: Backend> Bf16Linear<B> {
    /// The plain BF16 tensor `{base}.weight` (`[out, in]`, `in % 128 == 0`). Refuses any other dtype
    /// or shape; never falls back to a quantized or generic path.
    pub fn load(
        src: &dyn WeightSource,
        up: &Uploader<B>,
        base: &str,
        in_f: u32,
        out_f: u32,
    ) -> Result<Self> {
        let name = format!("{base}.weight");
        if !src.with_plain(&name, &mut |_, _, _| {}) {
            return Err(ModelError::MissingWeight(base.to_string()));
        }
        if in_f == 0 || !in_f.is_multiple_of(128) || out_f == 0 {
            return Err(ModelError::Unsupported {
                name,
                why: format!("BF16 linear {in_f}->{out_f}: in must be a positive multiple of 128"),
            });
        }
        let v = up.plain(
            src,
            &name,
            &[Dtype::BF16],
            &[u64::from(out_f), u64::from(in_f)],
        )?;
        let lin = Bf16DenseLinear {
            w: View {
                buf: v.buf.clone(),
                offset: v.offset,
                elem: Elem::U8,
                len: v.len * 2,
            },
            in_features: in_f,
            out_features: out_f,
        };
        lin.check()?;
        Ok(Bf16Linear {
            lin,
            act: Elem::F16,
        })
    }

    /// An admitted `hrnax-v3` BF16 attention linear (`attn_tiers[l] = bf16`) straight from the pack:
    /// [`hrnax_format::HrnaxPack::dense_bf16`] gives the validated `[out, in]` group; its bytes are
    /// uploaded as they are. `MissingWeight` when the pack has no such group.
    pub fn from_pack(up: &Uploader<B>, hp: &hrnax_format::HrnaxPack, base: &str) -> Result<Self> {
        let g = hp
            .dense_bf16(base)
            .ok_or_else(|| ModelError::MissingWeight(base.to_string()))?;
        let w = up.bytes(Elem::U8, hp.bytes(g.w))?;
        let lin = Bf16DenseLinear {
            w,
            in_features: g.in_features,
            out_features: g.out_features,
        };
        lin.check()?;
        Ok(Bf16Linear {
            lin,
            act: Elem::F16,
        })
    }

    pub fn in_features(&self) -> u32 {
        self.lin.in_features
    }

    pub fn out_features(&self) -> u32 {
        self.lin.out_features
    }

    /// `out [rows][out] = x [rows][in] · Wᵀ` (x any float type; FP32 sums).
    pub fn apply(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        phase: Phase,
        out: &View<B>,
    ) -> Result<()> {
        Self::apply_wave(cx, batch, &[(self, x, out)], rows, phase)
    }

    /// Several exact BF16 linears in one wave: each distinct input is rounded once to the linear's
    /// activation type, then
    /// - decode/verify: one fused dispatch per up to 5 linears sharing `(in_features, act, out type)`
    ///   (`bf16_project_multi`, 0-ULP identical to one `bf16_project` each, and across `rows`);
    /// - prefill on NAX: `matmul2d(bfloat, bfloat)` over 3 / 2 / 1 exact bfloat planes for
    ///   `F32` / `F16` / `BF16` (`bf16_prefill_planes`); without NAX the decode kernels.
    #[allow(clippy::type_complexity)]
    pub fn apply_wave(
        cx: &Cx<B>,
        batch: &mut B::Batch,
        calls: &[(&Bf16Linear<B>, &View<B>, &View<B>)],
        rows: u32,
        phase: Phase,
    ) -> Result<()> {
        if calls.is_empty() {
            return Ok(());
        }
        let hrnax = cx.hrnax()?;
        let nax = hrnax.hw_class() == HwClass::Nax;
        let prefill_nax = phase == Phase::Prefill && nax;
        let b = cx.backend().as_ref();
        type ViewKey = (usize, u64, Elem, u64);
        let mut rounded: Vec<(Option<ViewKey>, Elem, View<B>)> = Vec::new();
        let mut xs: Vec<usize> = Vec::with_capacity(calls.len());
        for &(l, x, _) in calls {
            let act = l.act;
            let key = view_key(b, x);
            if let Some(i) = rounded
                .iter()
                .position(|(k, a, _)| key.is_some() && *k == key && *a == act)
            {
                xs.push(i);
                continue;
            }
            let xr = if x.elem == act {
                x.clone()
            } else {
                let v = cx.scratch(batch, act, x.len)?;
                cx.ops.cast(batch, x, &v)?;
                v
            };
            rounded.push((key, act, xr));
            xs.push(rounded.len() - 1);
        }
        if prefill_nax {
            // Split each distinct input ONCE before launching the GEMMs so:
            // - F32 uses 2 vectorized half planes + mixed matmul2d(half, bfloat) (22-bit precision,
            //   33% fewer GEMMs than 3 bfloat planes, shared across q/r/gate/k/v);
            // - F16 uses 1 exact half plane directly (zero split);
            // - BF16 uses 1 exact bfloat plane directly (zero split).
            // Issuing all splits before any GEMM lets all splits run concurrently and then all
            // GEMMs run concurrently with at most one barrier between them.
            let mut half_planes: Vec<Option<(u32, View<B>)>> = vec![None; rounded.len()];
            for (xi, (_, act, xr)) in rounded.iter().enumerate() {
                match *act {
                    Elem::F32 => {
                        let p = hrnax.bf16_split_half_planes(batch, xr, xr.len, 2)?;
                        half_planes[xi] = Some((2, p));
                    }
                    Elem::F16 => {
                        let p = hrnax.bf16_split_half_planes(batch, xr, xr.len, 1)?;
                        half_planes[xi] = Some((1, p));
                    }
                    _ => {}
                }
            }
            for (&(l, _, out), &xi) in calls.iter().zip(&xs) {
                match &half_planes[xi] {
                    Some((passes, planes)) => {
                        hrnax.bf16_prefill_half_planes_presplit(
                            batch, &l.lin, planes, rows, *passes, out,
                        )?;
                    }
                    None => {
                        hrnax.bf16_prefill(batch, &l.lin, &rounded[xi].2, rows, out)?;
                    }
                }
            }
            return Ok(());
        }
        let mut buckets: Vec<((u32, Elem, Elem), Vec<usize>)> = Vec::new();
        for (i, &(l, _, out)) in calls.iter().enumerate() {
            let key = (l.lin.in_features, rounded[xs[i]].1, out.elem);
            match buckets.iter_mut().find(|(k, _)| *k == key) {
                Some((_, v)) => v.push(i),
                None => buckets.push((key, vec![i])),
            }
        }
        for (_, idxs) in buckets {
            for chunk in idxs.chunks(8) {
                let projs: Vec<Bf16Proj<'_, B>> = chunk
                    .iter()
                    .map(|&i| Bf16Proj {
                        lin: &calls[i].0.lin,
                        x: &rounded[xs[i]].2,
                        out: calls[i].2,
                    })
                    .collect();
                hrnax.bf16_project_multi(batch, &projs, rows)?;
            }
        }
        Ok(())
    }
}
