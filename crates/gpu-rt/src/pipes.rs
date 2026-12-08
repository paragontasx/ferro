//! A pipeline cache for kernel families: one compiled pipeline per (family, tag, template values, input and
//! output types), a per-family body override for broken-kernel tests, and a per-family launch counter. `ops`,
//! `hrnax-kernels`, `dflash`, `model-common`, and `model-inkling2` build their kernels on it.

use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};

use crate::backend::{
    Arg, Backend, IndirectLaunch, Instance, KernelDef, Launch, PipelineHints, TemplateValue, View,
};
use crate::elem::Elem;
use crate::error::GpuError;

#[derive(Clone, Debug, PartialEq, Eq)]
struct PipeKey {
    family: &'static str,
    tag: Option<&'static str>,
    templates: Vec<(&'static str, TemplateValue)>,
    ins: Vec<(Elem, bool)>,
    outs: Vec<Elem>,
    hints: PipelineHints,
}

impl PipeKey {
    fn matches(
        &self,
        family: &'static str,
        tag: Option<&'static str>,
        templates: &[(&'static str, TemplateValue)],
        ins: &[(Elem, bool)],
        outs: &[Elem],
        hints: PipelineHints,
    ) -> bool {
        self.family == family
            && self.tag == tag
            && self.templates.as_slice() == templates
            && self.ins.as_slice() == ins
            && self.outs.as_slice() == outs
            && self.hints == hints
    }
}

fn pipe_hash(
    family: &'static str,
    tag: Option<&'static str>,
    templates: &[(&'static str, TemplateValue)],
    ins: &[(Elem, bool)],
    outs: &[Elem],
    hints: PipelineHints,
) -> u64 {
    let mut h = DefaultHasher::new();
    family.hash(&mut h);
    tag.hash(&mut h);
    templates.hash(&mut h);
    ins.hash(&mut h);
    outs.hash(&mut h);
    hints.hash(&mut h);
    h.finish()
}

type PipeMap<P> = Mutex<HashMap<u64, Vec<(PipeKey, P)>>>;

/// Compiled pipelines, body overrides and launch counts for one backend.
pub struct PipeCache<B: Backend> {
    b: Arc<B>,
    pipes: PipeMap<B::Pipeline>,
    overrides: Mutex<HashMap<&'static str, String>>,
    launches: Mutex<HashMap<&'static str, u64>>,
}

impl<B: Backend> PipeCache<B> {
    pub fn new(backend: Arc<B>) -> Self {
        PipeCache {
            b: backend,
            pipes: Mutex::new(HashMap::new()),
            overrides: Mutex::new(HashMap::new()),
            launches: Mutex::new(HashMap::new()),
        }
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.b
    }

    /// The pipeline of `def()` at this instance, compiled on first use. `def` is only called on a miss; its `name`
    /// must be `family`. `tag` separates variants of one family whose definitions differ in more than the instance
    /// (a different header, say).
    pub fn pipe(
        &self,
        family: &'static str,
        tag: Option<&'static str>,
        def: impl FnOnce() -> KernelDef,
        templates: &[(&'static str, TemplateValue)],
        ins: &[(Elem, bool)],
        outs: &[Elem],
    ) -> Result<B::Pipeline, GpuError> {
        self.pipe_with_hints(
            family,
            tag,
            def,
            templates,
            ins,
            outs,
            PipelineHints::default(),
        )
    }

    /// Like [`Self::pipe`], passing explicit [`PipelineHints`] to the backend compiler.
    #[allow(clippy::too_many_arguments)]
    pub fn pipe_with_hints(
        &self,
        family: &'static str,
        tag: Option<&'static str>,
        def: impl FnOnce() -> KernelDef,
        templates: &[(&'static str, TemplateValue)],
        ins: &[(Elem, bool)],
        outs: &[Elem],
        hints: PipelineHints,
    ) -> Result<B::Pipeline, GpuError> {
        let hash = pipe_hash(family, tag, templates, ins, outs, hints);
        if let Some(bucket) = self.pipes.lock().expect("pipe lock").get(&hash)
            && let Some((_, p)) = bucket
                .iter()
                .find(|(k, _)| k.matches(family, tag, templates, ins, outs, hints))
        {
            return Ok(p.clone());
        }
        let mut d = def();
        if d.name != family {
            return Err(GpuError::BadLaunch(format!(
                "kernel family `{family}` built a definition named `{}`",
                d.name
            )));
        }
        if let Some(body) = self.overrides.lock().expect("override lock").get(family) {
            d.body = body.clone();
        }
        let tv: Vec<(&str, TemplateValue)> = templates.iter().map(|(n, v)| (*n, *v)).collect();
        let inst = Instance {
            templates: &tv,
            inputs: ins,
            outputs: outs,
        };
        let p = if hints == PipelineHints::default() {
            self.b.pipeline(&d, &inst)?
        } else {
            self.b.pipeline_with_hints(&d, &inst, hints)?
        };
        let key = PipeKey {
            family,
            tag,
            templates: templates.to_vec(),
            ins: ins.to_vec(),
            outs: outs.to_vec(),
            hints,
        };
        self.pipes
            .lock()
            .expect("pipe lock")
            .entry(hash)
            .or_default()
            .push((key, p.clone()));
        Ok(p)
    }

    /// One GPU-driven indirect dispatch, counted under `family`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_indirect(
        &self,
        batch: &mut B::Batch,
        family: &'static str,
        p: &B::Pipeline,
        inputs: &[Arg<'_, B>],
        outputs: &[&View<B>],
        indirect: &View<B>,
        group: [u32; 3],
    ) -> Result<(), GpuError> {
        self.b.dispatch_indirect(
            batch,
            &IndirectLaunch {
                pipeline: p,
                inputs,
                outputs,
                indirect,
                group,
            },
        )?;
        *self
            .launches
            .lock()
            .expect("launch lock")
            .entry(family)
            .or_insert(0) += 1;
        Ok(())
    }

    /// One dispatch, counted under `family`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        batch: &mut B::Batch,
        family: &'static str,
        p: &B::Pipeline,
        inputs: &[Arg<'_, B>],
        outputs: &[&View<B>],
        grid: [u32; 3],
        group: [u32; 3],
    ) -> Result<(), GpuError> {
        self.b.dispatch(
            batch,
            &Launch {
                pipeline: p,
                inputs,
                outputs,
                grid,
                group,
            },
        )?;
        *self
            .launches
            .lock()
            .expect("launch lock")
            .entry(family)
            .or_insert(0) += 1;
        Ok(())
    }

    /// Test seam: every later pipeline of `family` compiles `body` instead (`None` restores the real body). Cached
    /// pipelines of the family are dropped.
    pub fn set_body_override(&self, family: &'static str, body: Option<String>) {
        {
            let mut o = self.overrides.lock().expect("override lock");
            match body {
                Some(b) => o.insert(family, b),
                None => o.remove(family),
            };
        }
        let mut pipes = self.pipes.lock().expect("pipe lock");
        pipes.retain(|_, bucket| {
            bucket.retain(|(k, _)| k.family != family);
            !bucket.is_empty()
        });
    }

    /// Launches per family since the cache was made or last asked.
    pub fn take_launches(&self) -> BTreeMap<&'static str, u64> {
        std::mem::take(&mut *self.launches.lock().expect("launch lock"))
            .into_iter()
            .collect()
    }

    /// Pipelines held now.
    pub fn compiled(&self) -> u64 {
        self.pipes
            .lock()
            .expect("pipe lock")
            .values()
            .map(|b| b.len() as u64)
            .sum()
    }
}
