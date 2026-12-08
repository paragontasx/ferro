//! What the Inkling 2 GPU code shares: the kit (generic ops plus this family's pipeline cache), the
//! kernel family type, and shape checks. Errors are `ops`' named refusals.

use std::sync::Arc;

use gpu_rt::{Arg, Backend, Elem, KernelDef, Lang, PipeCache, PipelineHints, TemplateValue, View};
use ops::{Ops, OpsError};

pub type Result<T> = std::result::Result<T, OpsError>;

/// The generic ops and this family's kernels on one backend. T7 builds it from its context
/// (`Kit { ops: cx.ops.clone(), mk: cx.mk.clone() }`); kernel names start with `ik_`, so a shared cache never mixes
/// them with another family's.
pub struct Kit<B: Backend> {
    pub ops: Arc<Ops<B>>,
    pub mk: Arc<PipeCache<B>>,
    has_nax: bool,
}

impl<B: Backend> Clone for Kit<B> {
    fn clone(&self) -> Self {
        Kit {
            ops: Arc::clone(&self.ops),
            mk: Arc::clone(&self.mk),
            has_nax: self.has_nax,
        }
    }
}

impl<B: Backend> Kit<B> {
    pub fn new(ops: Arc<Ops<B>>) -> Self {
        let mk = Arc::new(PipeCache::new(Arc::clone(ops.backend())));
        Self::with_mk(ops, mk)
    }

    pub fn with_mk(ops: Arc<Ops<B>>, mk: Arc<PipeCache<B>>) -> Self {
        let has_nax = if std::env::var("HIVE_HRNAX_HW")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("simd"))
        {
            false
        } else {
            let caps = ops.backend().caps();
            hrnax_kernels::class::nax_by_rule(&caps.arch_name, caps.os_version)
        };
        Kit { ops, mk, has_nax }
    }

    pub fn backend(&self) -> &Arc<B> {
        self.ops.backend()
    }

    /// A scratch view of `len` elements leased to `batch`.
    pub fn scratch(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        self.ops.scratch(batch, elem, len)
    }

    /// True when this Metal device supports Apple M5 NAX `matmul2d` matrix units (unless forced to `simd`).
    pub fn has_nax(&self) -> bool {
        self.has_nax
    }
}

/// One kernel family: name, header and body text, argument names.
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

    /// Compiles (once) and launches.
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

    /// Compiles (once) with explicit pipeline hints and launches.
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
        let p = if inputs.len() <= 32 && outputs.len() <= 16 {
            let mut ins_buf = [(Elem::F32, false); 32];
            for (dst, a) in ins_buf.iter_mut().zip(inputs.iter()) {
                *dst = arg_elem(a);
            }
            let mut outs_buf = [Elem::F32; 16];
            for (dst, v) in outs_buf.iter_mut().zip(outputs.iter()) {
                *dst = v.elem;
            }
            kit.mk.pipe_with_hints(
                self.name,
                None,
                || self.def(),
                templates,
                &ins_buf[..inputs.len()],
                &outs_buf[..outputs.len()],
                hints,
            )?
        } else {
            let ins: Vec<(Elem, bool)> = inputs.iter().map(arg_elem).collect();
            let outs: Vec<Elem> = outputs.iter().map(|v| v.elem).collect();
            kit.mk.pipe_with_hints(
                self.name,
                None,
                || self.def(),
                templates,
                &ins,
                &outs,
                hints,
            )?
        };
        kit.mk
            .launch(batch, self.name, &p, inputs, outputs, grid, group)?;
        Ok(())
    }
}

pub(crate) fn ty(e: Elem) -> TemplateValue {
    TemplateValue::Type(e)
}

pub(crate) fn int(v: u32) -> TemplateValue {
    TemplateValue::Int(v as i32)
}

pub(crate) fn shape(msg: String) -> OpsError {
    OpsError::Shape(msg)
}

/// `n` as a nonzero `u32` thread count.
pub(crate) fn count(what: &str, n: u64) -> Result<u32> {
    if n == 0 || n > u64::from(u32::MAX) {
        return Err(shape(format!("{what}: {n} elements")));
    }
    Ok(n as u32)
}

/// A view of exactly `len` elements of a float type; returns the type.
pub(crate) fn float(what: &'static str, v: &View<impl Backend>, len: u64) -> Result<Elem> {
    if !v.elem.is_float() {
        return Err(OpsError::BadType { what, elem: v.elem });
    }
    exact(what, v, v.elem, len)?;
    Ok(v.elem)
}

/// A view of exactly `len` elements of `elem`.
pub(crate) fn exact(
    what: &'static str,
    v: &View<impl Backend>,
    elem: Elem,
    len: u64,
) -> Result<()> {
    if v.elem != elem {
        return Err(OpsError::BadType { what, elem: v.elem });
    }
    if v.len != len {
        return Err(OpsError::ViewMismatch {
            what,
            detail: format!("{} elements, want {len}", v.len),
        });
    }
    Ok(())
}
