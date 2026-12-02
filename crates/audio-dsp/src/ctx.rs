//! `AudioDsp`: GPU runtime handle, scratch pool, pipeline cache, and launch helpers shared by
//! Metal audio primitives (`conv1d`, `conv_transpose1d`, `lstm`).

use std::collections::BTreeMap;
use std::sync::Arc;

use gpu_rt::{Arg, Backend, Elem, KernelDef, Lang, PipeCache, ScratchPool, TemplateValue, View};

use crate::error::{DspError, Result};

/// GPU execution context for `audio-dsp` kernels on one `Backend`.
pub struct AudioDsp<B: Backend> {
    pub(crate) b: Arc<B>,
    pub(crate) pool: ScratchPool<B>,
    pub(crate) pipes: PipeCache<B>,
}

impl<B: Backend> AudioDsp<B> {
    /// Creates an `AudioDsp` context sharing `backend` and `pool`.
    pub fn new(backend: Arc<B>, pool: ScratchPool<B>) -> Self {
        AudioDsp {
            pipes: PipeCache::new(Arc::clone(&backend)),
            b: backend,
            pool,
        }
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.b
    }

    pub fn pool(&self) -> &ScratchPool<B> {
        &self.pool
    }

    /// Leases a scratch view of `len` elements tied to `batch`.
    pub fn scratch(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        if len == 0 {
            return Err(DspError::Shape("a scratch view of zero elements".into()));
        }
        Ok(self.pool.view(&self.b, batch, elem, len)?)
    }

    /// Launches per kernel family since `new` or the last call.
    pub fn take_launches(&self) -> BTreeMap<&'static str, u64> {
        self.pipes.take_launches()
    }

    /// Total pipelines compiled and cached.
    pub fn pipelines(&self) -> u64 {
        self.pipes.compiled()
    }

    pub(crate) fn pipe(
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
    pub(crate) fn launch(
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
}

/// Static description of an MSL kernel family.
pub(crate) struct Kdef {
    pub name: &'static str,
    pub header: &'static str,
    pub body: &'static str,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
}

impl Kdef {
    pub fn def(&self) -> KernelDef {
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

pub(crate) fn check<B: Backend>(
    what: &'static str,
    v: &View<B>,
    elem: Elem,
    len: u64,
) -> Result<()> {
    if v.elem != elem {
        return Err(DspError::BadType { what, elem: v.elem });
    }
    if v.len != len {
        return Err(DspError::ViewMismatch {
            what,
            detail: format!("{} elements, want {len}", v.len),
        });
    }
    Ok(())
}

pub(crate) fn check_float<B: Backend>(what: &'static str, v: &View<B>, len: u64) -> Result<Elem> {
    if !v.elem.is_float() {
        return Err(DspError::BadType { what, elem: v.elem });
    }
    check(what, v, v.elem, len)?;
    Ok(v.elem)
}

pub(crate) fn count_u32(what: &str, n: u64) -> Result<u32> {
    if n == 0 || n > u64::from(u32::MAX) {
        return Err(DspError::Shape(format!("{what}: {n} elements")));
    }
    Ok(n as u32)
}

pub(crate) fn ty(e: Elem) -> TemplateValue {
    TemplateValue::Type(e)
}
