//! Shared GPU runtime helpers for `model-qwen4`: `Kit` (wrapping `Ops` and `PipeCache`),
//! kernel descriptor `K`, and zero-overhead buffer upload utilities.

use std::sync::{Arc, Mutex};

use exl3_kernels::Exl3Kernels;
use gpu_rt::elem::host;
use gpu_rt::{
    Arg, Backend, BufKind, Elem, KernelDef, Lang, PipeCache, PipelineHints, ScratchPool,
    TemplateValue, View,
};
use hrnax_kernels::{HrnaxKernels, KernelOpts};
use ops::Ops;

use crate::error::{Qwen4Error, Result};

/// Per-chunk reusable scratch slab bump-allocated within one layer and reset before the next
/// layer (`gpu-rt` tracks exact byte ranges inside one buffer and inserts automatic barriers).
struct ArenaSlab<B: Backend> {
    slab: View<B>,
    cursor: u64,
}

/// Shared GPU execution context for `model-qwen4`: generic [`Ops`], vectorized/NAX
/// [`HrnaxKernels`], clean-room EXL3/EXLR8 [`Exl3Kernels`], plus a dedicated [`PipeCache`] for `qwen4_*` custom Metal kernels.
pub struct Kit<B: Backend> {
    pub ops: Arc<Ops<B>>,
    pub hrnax: Arc<HrnaxKernels<B>>,
    pub exl3: Arc<Exl3Kernels<B>>,
    pub pipes: Arc<PipeCache<B>>,
    arena: Option<Arc<Mutex<ArenaSlab<B>>>>,
}

impl<B: Backend> Clone for Kit<B> {
    fn clone(&self) -> Self {
        Self {
            ops: Arc::clone(&self.ops),
            hrnax: Arc::clone(&self.hrnax),
            exl3: Arc::clone(&self.exl3),
            pipes: Arc::clone(&self.pipes),
            arena: self.arena.clone(),
        }
    }
}

impl<B: Backend> Kit<B> {
    /// Creates a new `Kit` backed by a shared fine-grained [`ScratchPool`].
    pub fn new(backend: Arc<B>) -> Result<Self> {
        let pool = ScratchPool::fine();
        let ops = Arc::new(Ops::new(Arc::clone(&backend), pool.clone())?);
        let hrnax = Arc::new(HrnaxKernels::new_with_pool(
            Arc::clone(&backend),
            KernelOpts::default(),
            pool.clone(),
        )?);
        let exl3 = Arc::new(Exl3Kernels::new_with_pool(Arc::clone(&backend), pool));
        let pipes = Arc::new(PipeCache::new(backend));
        Ok(Self {
            ops,
            hrnax,
            exl3,
            pipes,
            arena: None,
        })
    }

    /// Returns a scoped clone of this `Kit` whose [`Self::scratch`] bump-allocates GPU-only
    /// temporaries out of `slab` (`Elem::U8`, already retained by the active batch) and falls back
    /// to `ops.scratch` if a single layer exceeds `slab.bytes()`.
    pub(crate) fn with_layer_arena(&self, slab: View<B>) -> Self {
        Self {
            ops: Arc::clone(&self.ops),
            hrnax: Arc::clone(&self.hrnax),
            exl3: Arc::clone(&self.exl3),
            pipes: Arc::clone(&self.pipes),
            arena: Some(Arc::new(Mutex::new(ArenaSlab { slab, cursor: 0 }))),
        }
    }

    /// Resets the scoped layer scratch arena cursor to zero at the start of each transformer layer.
    pub(crate) fn reset_layer_arena(&self) {
        if let Some(ref arena) = self.arena {
            arena.lock().expect("layer arena lock").cursor = 0;
        }
    }

    pub fn backend(&self) -> &Arc<B> {
        self.ops.backend()
    }

    /// Leases a scratch buffer of `len` elements of `elem` tied to `batch`.
    ///
    /// When a scoped layer arena is active, GPU-only temporaries are bump-allocated at 256-byte
    /// alignment out of the reusable layer slab (cutting 40-layer prefill scratch by ~40×).
    /// Callers that immediately `backend().write(...)` from CPU into a scratch buffer inside the
    /// layer loop must lease directly from `kit.ops.scratch(...)` instead.
    pub fn scratch(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        if let Some(ref arena) = self.arena {
            let bytes = (len * elem.size() as u64).max(4);
            let mut st = arena.lock().expect("layer arena lock");
            let aligned = (st.cursor + 255) & !255;
            if aligned.saturating_add(bytes) <= st.slab.bytes() {
                st.cursor = aligned + bytes;
                return Ok(View {
                    buf: st.slab.buf.clone(),
                    offset: st.slab.offset + aligned,
                    elem,
                    len,
                });
            }
        }
        Ok(self.ops.scratch(batch, elem, len)?)
    }

    /// Allocates a persistent `BufKind::Weights` buffer and uploads `bytes`.
    pub fn upload_weights(&self, elem: Elem, len: u64, bytes: &[u8]) -> Result<View<B>> {
        let expected = len * elem.size() as u64;
        if bytes.len() as u64 != expected {
            return Err(Qwen4Error::Weight(format!(
                "upload_weights byte len {} != {len} * {} ({expected})",
                bytes.len(),
                elem.size()
            )));
        }
        let buf = if bytes.len() >= 4 {
            self.backend().alloc_uninit(expected, BufKind::Weights)?
        } else {
            self.backend().alloc(expected.max(4), BufKind::Weights)?
        };
        if !bytes.is_empty() {
            self.backend().write(&buf, 0, bytes)?;
        }
        Ok(View::new(buf, elem, len))
    }

    /// Allocates a persistent `BufKind::Weights` F32 buffer and uploads `vals`.
    pub fn upload_weights_f32(&self, vals: &[f32]) -> Result<View<B>> {
        let bytes = host::encode_f32(Elem::F32, vals);
        self.upload_weights(Elem::F32, vals.len() as u64, &bytes)
    }

    /// Allocates a persistent zeroed `BufKind::Scratch` buffer (for state/KV caches).
    pub fn alloc_state(&self, elem: Elem, len: u64) -> Result<View<B>> {
        let bytes = (len * elem.size() as u64).max(4);
        let buf = self.backend().alloc(bytes, BufKind::Scratch)?;
        Ok(View::new(buf, elem, len))
    }

    /// Zeros a buffer view on the GPU inside `batch`.
    pub fn zero_view(&self, batch: &mut B::Batch, view: &View<B>) -> Result<()> {
        if view.len == 0 {
            return Ok(());
        }
        let byte_len = view.bytes();
        // Zero 4 bytes per thread when 4-byte aligned, else 1 byte per thread.
        if view.offset.is_multiple_of(4) && byte_len.is_multiple_of(4) {
            let n_u32 = count("zero_u32", byte_len / 4)?;
            let u32_view = View {
                buf: view.buf.clone(),
                offset: view.offset,
                elem: Elem::U32,
                len: u64::from(n_u32),
            };
            ZERO_U32.run(
                self,
                batch,
                &[],
                &[Arg::scalar_u32(n_u32)],
                &[&u32_view],
                [n_u32, 1, 1],
                [256, 1, 1],
            )
        } else {
            let n_u8 = count("zero_u8", byte_len)?;
            let u8_view = View {
                buf: view.buf.clone(),
                offset: view.offset,
                elem: Elem::U8,
                len: u64::from(n_u8),
            };
            ZERO_U8.run(
                self,
                batch,
                &[],
                &[Arg::scalar_u32(n_u8)],
                &[&u8_view],
                [n_u8, 1, 1],
                [256, 1, 1],
            )
        }
    }
}

/// One clean-room Metal kernel descriptor.
pub(crate) struct K {
    pub name: &'static str,
    pub header: &'static str,
    pub body: &'static str,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
}

impl K {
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

    /// Compiles (cached in `kit.pipes`) and dispatches one kernel launch.
    #[allow(clippy::too_many_arguments)]
    pub fn run<B: Backend>(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        templates: &[(&'static str, TemplateValue)],
        inputs: &[Arg<'_, B>],
        outputs: &[&View<B>],
        grid: [u32; 3],
        group: [u32; 3],
    ) -> Result<()> {
        self.run_with_hints(
            kit,
            batch,
            templates,
            inputs,
            outputs,
            grid,
            group,
            PipelineHints::default(),
        )
    }

    /// Compiles (cached in `kit.pipes`) with explicit pipeline hints and dispatches one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_hints<B: Backend>(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        templates: &[(&'static str, TemplateValue)],
        inputs: &[Arg<'_, B>],
        outputs: &[&View<B>],
        grid: [u32; 3],
        group: [u32; 3],
        hints: PipelineHints,
    ) -> Result<()> {
        let arg_elem = |a: &Arg<'_, B>| match a {
            Arg::Buf(v) | Arg::Shaped(v, _) => (v.elem, false),
            Arg::Scalar(e, _) => (*e, true),
        };
        let ins: Vec<(Elem, bool)> = inputs.iter().map(arg_elem).collect();
        let outs: Vec<Elem> = outputs.iter().map(|v| v.elem).collect();
        let pipe = kit.pipes.pipe_with_hints(
            self.name,
            None,
            || self.def(),
            templates,
            &ins,
            &outs,
            hints,
        )?;
        kit.pipes
            .launch(batch, self.name, &pipe, inputs, outputs, grid, group)?;
        Ok(())
    }
}

pub(crate) fn ty(e: Elem) -> TemplateValue {
    TemplateValue::Type(e)
}

pub(crate) fn int(v: u32) -> TemplateValue {
    TemplateValue::Int(v as i32)
}

pub(crate) fn flag(v: bool) -> TemplateValue {
    TemplateValue::Bool(v)
}

/// Checks `n` is in `1..=u32::MAX`.
pub(crate) fn count(what: &str, n: u64) -> Result<u32> {
    if n == 0 || n > u64::from(u32::MAX) {
        return Err(Qwen4Error::InvalidInput(format!(
            "{what}: invalid element count {n}"
        )));
    }
    Ok(n as u32)
}

const ZERO_U32: K = K {
    name: "qwen4_zero_u32",
    header: "",
    body: "#pragma clang fp contract(off)\nconst uint i = thread_position_in_grid.x;\nif (i < uint(n)) { out[i] = 0u; }\n",
    inputs: &["n"],
    outputs: &["out"],
};

const ZERO_U8: K = K {
    name: "qwen4_zero_u8",
    header: "",
    body: "#pragma clang fp contract(off)\nconst uint i = thread_position_in_grid.x;\nif (i < uint(n)) { out[i] = 0u; }\n",
    inputs: &["n"],
    outputs: &["out"],
};
