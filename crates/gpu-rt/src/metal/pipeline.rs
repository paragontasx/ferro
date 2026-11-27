//! Runtime compilation (R1) and the pipeline cache (R8): one compile per instantiation key for the life of the backend.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLLibrary};
use sha2::{Digest, Sha256};

use crate::backend::{Instance, KernelDef, RtStats, TemplateValue};
use crate::elem::Elem;
use crate::error::GpuError;

use super::device::{CompileOptions, Device};
use super::render::render;

pub(crate) struct PipelineInner {
    pub raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub max_threads: u32,
    pub function: String,
    pub inputs: Vec<(Elem, bool)>,
    pub shape_inputs: Vec<bool>,
    pub outputs: Vec<Elem>,
}

/// A compiled kernel instantiation. Callers keep it: a launch does no rendering and no hashing.
#[derive(Clone)]
pub struct MetalPipeline(pub(crate) Arc<PipelineInner>);

impl std::fmt::Debug for MetalPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MetalPipeline({})", self.0.function)
    }
}

impl MetalPipeline {
    /// The kernel function's name in the compiled library.
    pub fn function(&self) -> &str {
        &self.0.function
    }
}

pub(crate) struct Cache {
    map: Mutex<HashMap<[u8; 32], MetalPipeline>>,
    stats: Mutex<RtStats>,
}

impl Cache {
    pub fn new() -> Self {
        Cache {
            map: Mutex::new(HashMap::new()),
            stats: Mutex::new(RtStats::default()),
        }
    }

    pub fn stats(&self) -> RtStats {
        *self.stats.lock().expect("stats lock")
    }
}

/// SHA-256 over (name, header, body, compile options, templates in order, each input's type and passing, output
/// types), every field length-prefixed.
pub fn pipeline_key(def: &KernelDef, inst: &Instance<'_>, options: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    let mut field = |b: &[u8]| {
        h.update((b.len() as u64).to_le_bytes());
        h.update(b);
    };
    field(def.name.as_bytes());
    field(def.header.as_bytes());
    field(def.body.as_bytes());
    field(options.as_bytes());
    for name in &def.inputs {
        field(name.as_bytes());
    }
    field(b"|");
    for name in &def.outputs {
        field(name.as_bytes());
    }
    field(b"|");
    for (name, v) in inst.templates {
        field(name.as_bytes());
        match v {
            TemplateValue::Int(i) => field(&[&b"i"[..], &i.to_le_bytes()].concat()),
            TemplateValue::Bool(b) => field(&[b'b', u8::from(*b)]),
            TemplateValue::Type(e) => field(&[b't', e.code()]),
        }
    }
    field(b"|");
    for (e, scalar) in inst.inputs {
        field(&[e.code(), u8::from(*scalar)]);
    }
    field(b"|");
    for e in inst.outputs {
        field(&[e.code()]);
    }
    h.finalize().into()
}

pub(crate) fn get(
    cache: &Cache,
    device: &Device,
    options: &CompileOptions,
    def: &KernelDef,
    inst: &Instance<'_>,
) -> Result<MetalPipeline, GpuError> {
    let key = pipeline_key(def, inst, &options.key);
    let mut map = cache.map.lock().expect("pipeline cache lock");
    if let Some(p) = map.get(&key) {
        cache.stats.lock().expect("stats lock").cache_hits += 1;
        return Ok(p.clone());
    }
    let rendered = render(def, inst)?;
    let t0 = Instant::now();
    let raw = autoreleasepool(|_| compile(device, options, &rendered.source, &rendered.function))?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let max_threads = raw.maxTotalThreadsPerThreadgroup() as u32;
    let p = MetalPipeline(Arc::new(PipelineInner {
        raw,
        max_threads,
        function: rendered.function,
        inputs: inst.inputs.to_vec(),
        shape_inputs: rendered.shape_inputs,
        outputs: inst.outputs.to_vec(),
    }));
    map.insert(key, p.clone());
    let mut st = cache.stats.lock().expect("stats lock");
    st.pipelines_compiled += 1;
    st.compile_ms += ms;
    Ok(p)
}

fn compile(
    device: &Device,
    options: &CompileOptions,
    source: &str,
    function: &str,
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, GpuError> {
    let text = NSString::from_str(source);
    let library = device
        .newLibraryWithSource_options_error(&text, Some(&options.raw))
        .map_err(|e| GpuError::Compile {
            kernel: function.to_string(),
            log: e.localizedDescription().to_string(),
        })?;
    let entry = library
        .newFunctionWithName(&NSString::from_str(function))
        .ok_or_else(|| GpuError::Compile {
            kernel: function.to_string(),
            log: "the library has no such kernel function".into(),
        })?;
    device
        .newComputePipelineStateWithFunction_error(&entry)
        .map_err(|e| GpuError::Compile {
            kernel: function.to_string(),
            log: e.localizedDescription().to_string(),
        })
}
