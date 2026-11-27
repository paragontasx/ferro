//! A pipeline cache for kernel families: one compiled pipeline per (family, tag, template values, input and
//! output types), a per-family body override for broken-kernel tests, and a per-family launch counter. `ops`,
//! `hrnax-kernels`, `dflash`, `model-common`, and `model-inkling2` build their kernels on it.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use crate::backend::{Arg, Backend, Instance, KernelDef, Launch, TemplateValue, View};
use crate::elem::Elem;
use crate::error::GpuError;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PipeKey {
    family: &'static str,
    tag: Option<&'static str>,
    templates: Vec<(&'static str, TemplateValue)>,
    ins: Vec<(Elem, bool)>,
    outs: Vec<Elem>,
}

/// Compiled pipelines, body overrides and launch counts for one backend.
pub struct PipeCache<B: Backend> {
    b: Arc<B>,
    pipes: Mutex<HashMap<PipeKey, B::Pipeline>>,
    overrides: Mutex<HashMap<&'static str, String>>,
    launches: Mutex<BTreeMap<&'static str, u64>>,
}

impl<B: Backend> PipeCache<B> {
    pub fn new(backend: Arc<B>) -> Self {
        PipeCache {
            b: backend,
            pipes: Mutex::new(HashMap::new()),
            overrides: Mutex::new(HashMap::new()),
            launches: Mutex::new(BTreeMap::new()),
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
        let key = PipeKey {
            family,
            tag,
            templates: templates.to_vec(),
            ins: ins.to_vec(),
            outs: outs.to_vec(),
        };
        if let Some(p) = self.pipes.lock().expect("pipe lock").get(&key) {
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
        let p = self.b.pipeline(
            &d,
            &Instance {
                templates: &tv,
                inputs: ins,
                outputs: outs,
            },
        )?;
        self.pipes.lock().expect("pipe lock").insert(key, p.clone());
        Ok(p)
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
        self.pipes
            .lock()
            .expect("pipe lock")
            .retain(|k, _| k.family != family);
    }

    /// Launches per family since the cache was made or last asked.
    pub fn take_launches(&self) -> BTreeMap<&'static str, u64> {
        std::mem::take(&mut *self.launches.lock().expect("launch lock"))
    }

    /// Pipelines held now.
    pub fn compiled(&self) -> u64 {
        self.pipes.lock().expect("pipe lock").len() as u64
    }
}
