//! `Ops`: the backend, the scratch pool, the pipeline cache and the sigmoid table, plus the checks
//! and launch helpers every operation shares.

use std::collections::BTreeMap;
use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{
    Arg, Backend, BufKind, Elem, KernelDef, Lang, PipeCache, ScratchPool, TemplateValue, View,
};

use crate::cpu;
use crate::error::{OpsError, Result};

/// The generic operations on one backend.
pub struct Ops<B: Backend> {
    pub(crate) b: Arc<B>,
    pub(crate) pool: ScratchPool<B>,
    pub(crate) pipes: PipeCache<B>,
    /// BF16 `[65536]`: the sigmoid of every BF16 value, indexed by its bits (§4.3).
    pub(crate) sigmoid: View<B>,
}

/// A plain weight on the device, as stored: `[groups][out][in]`, F16, BF16 or F32.
pub struct PlainWeight<B: Backend> {
    pub w: View<B>,
    pub groups: u32,
    pub out_features: u32,
    pub in_features: u32,
}

impl<B: Backend> Clone for PlainWeight<B> {
    fn clone(&self) -> Self {
        PlainWeight {
            w: self.w.clone(),
            groups: self.groups,
            out_features: self.out_features,
            in_features: self.in_features,
        }
    }
}

impl<B: Backend> PlainWeight<B> {
    /// Checks the view against the declared shape.
    pub fn check(&self) -> Result<()> {
        if self.groups == 0 || self.out_features == 0 || self.in_features == 0 {
            return Err(OpsError::Shape(format!(
                "plain weight {}×{}×{}",
                self.groups, self.out_features, self.in_features
            )));
        }
        let len =
            u64::from(self.groups) * u64::from(self.out_features) * u64::from(self.in_features);
        check_float("w", &self.w, len).map(|_| ())
    }
}

impl<B: Backend> Ops<B> {
    /// Uploads the sigmoid table (`BufKind::Weights`, 131,072 bytes). `pool` may be shared with other users.
    pub fn new(backend: Arc<B>, pool: ScratchPool<B>) -> Result<Self> {
        let table = cpu::sigmoid_table();
        let buf = backend.alloc((table.len() * 2) as u64, BufKind::Weights)?;
        backend.write(&buf, 0, &host::u16_bytes(table))?;
        Ok(Ops {
            pipes: PipeCache::new(Arc::clone(&backend)),
            sigmoid: View::new(buf, Elem::BF16, table.len() as u64),
            b: backend,
            pool,
        })
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.b
    }

    /// A scratch view of `len` elements leased to `batch`.
    pub fn scratch(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        if len == 0 {
            return Err(OpsError::Shape("a scratch view of zero elements".into()));
        }
        Ok(self.pool.view(&self.b, batch, elem, len)?)
    }

    /// The pool `scratch` leases from (for its counters).
    pub fn pool(&self) -> &ScratchPool<B> {
        &self.pool
    }

    /// The device sigmoid table, BF16 `[65536]`.
    pub fn sigmoid_table(&self) -> &View<B> {
        &self.sigmoid
    }

    /// Launches per kernel family since `new` or the last call.
    pub fn take_launches(&self) -> BTreeMap<&'static str, u64> {
        self.pipes.take_launches()
    }

    /// Pipelines compiled and held.
    pub fn pipelines(&self) -> u64 {
        self.pipes.compiled()
    }

    /// Test seam: every later pipeline of `family` compiles `body` instead (the broken kernels of the mutant tests).
    #[doc(hidden)]
    pub fn set_body_override(&self, family: &'static str, body: Option<String>) {
        self.pipes.set_body_override(family, body);
    }

    /// The pipeline of a kernel family.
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

    /// One dispatch, counted under the family.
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

/// A kernel family: name, header and body text, argument names.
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

/// The unsigned type of the same width, for bit copies.
pub(crate) fn bits_elem(e: Elem) -> Elem {
    match e {
        Elem::U8 => Elem::U8,
        Elem::U16 | Elem::F16 | Elem::BF16 => Elem::U16,
        Elem::U32 | Elem::I32 | Elem::F32 => Elem::U32,
    }
}

/// The same bytes viewed as unsigned words of the same width.
pub(crate) fn as_bits<B: Backend>(v: &View<B>) -> View<B> {
    let mut w = v.clone();
    w.elem = bits_elem(v.elem);
    w
}

/// Checks a view holds exactly `len` elements of `elem`.
pub(crate) fn check<B: Backend>(
    what: &'static str,
    v: &View<B>,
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

/// Checks a view holds exactly `len` elements of a float type; returns the type.
pub(crate) fn check_float<B: Backend>(what: &'static str, v: &View<B>, len: u64) -> Result<Elem> {
    if !v.elem.is_float() {
        return Err(OpsError::BadType { what, elem: v.elem });
    }
    check(what, v, v.elem, len)?;
    Ok(v.elem)
}

/// Checks a view's length only; returns its type.
#[allow(dead_code)]
pub(crate) fn check_len<B: Backend>(what: &'static str, v: &View<B>, len: u64) -> Result<Elem> {
    check(what, v, v.elem, len)?;
    Ok(v.elem)
}

/// Refuses an element type outside `allowed`.
pub(crate) fn only(what: &'static str, e: Elem, allowed: &[Elem]) -> Result<()> {
    if allowed.contains(&e) {
        Ok(())
    } else {
        Err(OpsError::BadType { what, elem: e })
    }
}

/// `n` as a nonzero `u32` element count, or a named refusal.
pub(crate) fn count(what: &str, n: u64) -> Result<u32> {
    if n == 0 || n > u64::from(u32::MAX) {
        return Err(OpsError::Shape(format!("{what}: {n} elements")));
    }
    Ok(n as u32)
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
