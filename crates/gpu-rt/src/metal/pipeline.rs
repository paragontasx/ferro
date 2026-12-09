//! Runtime compilation (R1), pipeline descriptor hints (mutability, SIMD-multiple, required/max TG size,
//! macOS 27 persistent-kernel scheduling), optional `MTLBinaryArchive` disk cache, and the pipeline cache (R8).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use objc2::msg_send;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSProcessInfo, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLLibrary, MTLMutability, MTLPipelineOption, MTLSize,
};
use sha2::{Digest, Sha256};

use crate::backend::{Instance, KernelDef, PipelineHints, RtStats, TemplateValue};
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

/// Policy for the on-disk `MTLBinaryArchive` pipeline cache.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum PipelineCacheMode {
    /// Default: `~/Library/Caches/ferro/pso-<gpu>-<os_build>-<fingerprint>.bin`
    /// (overridden when `FERRO_PIPELINE_CACHE` is set).
    #[default]
    Auto,
    /// Disable disk `MTLBinaryArchive` caching.
    Off,
    /// Explicit archive file path.
    Path(PathBuf),
}

static PIPELINE_CACHE_MODE: Mutex<PipelineCacheMode> = Mutex::new(PipelineCacheMode::Auto);
static PIPELINE_FINGERPRINT: Mutex<Option<String>> = Mutex::new(None);
static EXE_FINGERPRINT: OnceLock<Option<String>> = OnceLock::new();

/// Overrides the default `MTLBinaryArchive` policy for subsequently opened [`super::MetalBackend`] instances.
pub fn set_pipeline_cache_mode(mode: PipelineCacheMode) {
    *PIPELINE_CACHE_MODE
        .lock()
        .expect("pipeline cache mode lock") = mode;
}

/// Sets the binary fingerprint (e.g. git short hash) used to key default `MTLBinaryArchive` paths.
pub fn set_pipeline_fingerprint(fingerprint: &str) {
    *PIPELINE_FINGERPRINT
        .lock()
        .expect("pipeline fingerprint lock") = Some(fingerprint.to_owned());
}

/// Sanitizes a path component for `pso-<gpu>-<os_build>-<fingerprint>.bin`:
/// keeps ASCII alphanumerics (lowercased), `.`, `_`, `-`, collapses other runs into `-`,
/// and trims leading/trailing `-`.
pub fn sanitize_cache_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-') {
            out.push((b as char).to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "unknown".to_owned()
    } else {
        out
    }
}

/// Derives `~/Library/Caches/ferro/pso-<sanitized_gpu>-<os_build>-<fingerprint>.bin`.
pub fn default_pipeline_archive_path(
    home: &Path,
    gpu_name: &str,
    os_build: &str,
    fingerprint: &str,
) -> PathBuf {
    let gpu = sanitize_cache_component(gpu_name);
    let os = sanitize_cache_component(os_build);
    let fp = sanitize_cache_component(fingerprint);
    home.join("Library")
        .join("Caches")
        .join("ferro")
        .join(format!("pso-{gpu}-{os}-{fp}.bin"))
}

/// Resolves the `MTLBinaryArchive` path from CLI mode, optional `FERRO_PIPELINE_CACHE` env var,
/// `HOME`, and device/OS/binary fingerprint components.
pub fn resolve_pipeline_archive_path(
    mode: &PipelineCacheMode,
    env_val: Option<&str>,
    home: Option<&Path>,
    gpu_name: &str,
    os_build: &str,
    fingerprint: &str,
) -> Option<PathBuf> {
    match mode {
        PipelineCacheMode::Off => None,
        PipelineCacheMode::Path(p) => {
            if p.as_os_str().is_empty() {
                None
            } else {
                Some(p.clone())
            }
        }
        PipelineCacheMode::Auto => {
            if let Some(raw) = env_val.map(str::trim).filter(|s| !s.is_empty()) {
                if raw.eq_ignore_ascii_case("off") || raw == "0" {
                    None
                } else {
                    Some(PathBuf::from(raw))
                }
            } else {
                home.map(|h| default_pipeline_archive_path(h, gpu_name, os_build, fingerprint))
            }
        }
    }
}

fn os_build_string(os_version: (u32, u32, u32)) -> String {
    let ver_str = NSProcessInfo::processInfo()
        .operatingSystemVersionString()
        .to_string();
    if let Some(idx) = ver_str.find("Build ") {
        let rest = &ver_str[idx + "Build ".len()..];
        let build = rest.split(')').next().unwrap_or("").trim();
        if !build.is_empty() {
            return format!(
                "{}.{}.{}_{}",
                os_version.0, os_version.1, os_version.2, build
            );
        }
    }
    format!("{}.{}.{}", os_version.0, os_version.1, os_version.2)
}

fn exe_short_hash() -> Option<&'static str> {
    EXE_FINGERPRINT
        .get_or_init(|| {
            let exe = std::env::current_exe().ok()?;
            let bytes = std::fs::read(exe).ok()?;
            let digest = Sha256::digest(&bytes);
            let mut hex = String::with_capacity(12);
            for b in &digest[..6] {
                use std::fmt::Write as _;
                let _ = write!(hex, "{b:02x}");
            }
            Some(hex)
        })
        .as_deref()
}

fn binary_fingerprint() -> String {
    let configured = PIPELINE_FINGERPRINT
        .lock()
        .expect("pipeline fingerprint lock")
        .clone();
    match configured {
        Some(fp) if !fp.is_empty() => {
            if (fp.ends_with("-dirty") || fp == "unknown")
                && let Some(exe_hash) = exe_short_hash()
            {
                format!("{fp}-{exe_hash}")
            } else {
                fp
            }
        }
        _ => exe_short_hash()
            .map(str::to_owned)
            .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_owned()),
    }
}

struct ArchiveState {
    raw: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
    path: PathBuf,
    dirty: bool,
}

// SAFETY: `ArchiveState` is only accessed while the pipeline cache's `Mutex` is held.
unsafe impl Send for ArchiveState {}

pub(crate) struct Cache {
    map: Mutex<HashMap<[u8; 32], MetalPipeline>>,
    stats: Mutex<RtStats>,
    archive: Mutex<Option<ArchiveState>>,
    archive_path: Option<PathBuf>,
    os_major: u32,
}

impl Cache {
    pub fn new(
        device: &Device,
        os_version: (u32, u32, u32),
        device_name: &str,
        mode_override: Option<PipelineCacheMode>,
    ) -> Self {
        let mode = mode_override.unwrap_or_else(|| {
            PIPELINE_CACHE_MODE
                .lock()
                .expect("pipeline cache mode lock")
                .clone()
        });
        let env_val = std::env::var("FERRO_PIPELINE_CACHE").ok();
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let os_build = os_build_string(os_version);
        let fp = binary_fingerprint();
        let archive_path = resolve_pipeline_archive_path(
            &mode,
            env_val.as_deref(),
            home.as_deref(),
            device_name,
            &os_build,
            &fp,
        );
        let archive = archive_path
            .clone()
            .and_then(|path| open_archive(device, path));
        Cache {
            map: Mutex::new(HashMap::new()),
            stats: Mutex::new(RtStats::default()),
            archive: Mutex::new(archive),
            archive_path,
            os_major: os_version.0,
        }
    }

    pub fn archive_path(&self) -> Option<&Path> {
        self.archive_path.as_deref()
    }

    pub fn stats(&self) -> RtStats {
        *self.stats.lock().expect("stats lock")
    }

    /// Flushes any newly compiled pipelines in the optional `MTLBinaryArchive` to disk.
    pub fn flush_archive(&self) {
        let mut guard = self.archive.lock().expect("archive lock");
        let Some(st) = guard.as_mut() else {
            return;
        };
        if !st.dirty {
            return;
        }
        if let Some(parent) = st.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let Some(path_str) = st.path.to_str() else {
            return;
        };
        autoreleasepool(|_| {
            let ns = NSString::from_str(path_str);
            let url = NSURL::fileURLWithPath(&ns);
            if st.raw.serializeToURL_error(&url).is_ok() {
                st.dirty = false;
            }
        });
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        self.flush_archive();
    }
}

fn open_archive(device: &Device, path: PathBuf) -> Option<ArchiveState> {
    autoreleasepool(|_| {
        let desc = MTLBinaryArchiveDescriptor::new();
        if path.exists()
            && let Some(path_str) = path.to_str()
        {
            let ns = NSString::from_str(path_str);
            let url = NSURL::fileURLWithPath(&ns);
            desc.setUrl(Some(&url));
        }
        let raw = device
            .newBinaryArchiveWithDescriptor_error(&desc)
            .or_else(|_| {
                let fresh = MTLBinaryArchiveDescriptor::new();
                device.newBinaryArchiveWithDescriptor_error(&fresh)
            })
            .ok()?;
        Some(ArchiveState {
            raw,
            path,
            dirty: false,
        })
    })
}

/// SHA-256 over (name, header, body, compile options, templates in order, each input's type and passing, output
/// types), every field length-prefixed.
pub fn pipeline_key(def: &KernelDef, inst: &Instance<'_>, options: &str) -> [u8; 32] {
    pipeline_key_with_hints(def, inst, options, PipelineHints::default())
}

pub(crate) fn pipeline_key_with_hints(
    def: &KernelDef,
    inst: &Instance<'_>,
    options: &str,
    hints: PipelineHints,
) -> [u8; 32] {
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
    if hints != PipelineHints::default() {
        field(b"|hints");
        field(&[
            u8::from(hints.threadgroup_multiple_of_simd),
            u8::from(hints.persistent),
        ]);
        if let Some(req) = hints.required_threads_per_threadgroup {
            field(
                &[
                    req[0].to_le_bytes(),
                    req[1].to_le_bytes(),
                    req[2].to_le_bytes(),
                ]
                .concat(),
            );
        } else {
            field(&[]);
        }
        if let Some(mx) = hints.max_threads_per_threadgroup {
            field(&mx.to_le_bytes());
        } else {
            field(&[]);
        }
    }
    h.finalize().into()
}

pub(crate) fn get(
    cache: &Cache,
    device: &Device,
    options: &CompileOptions,
    def: &KernelDef,
    inst: &Instance<'_>,
    hints: PipelineHints,
) -> Result<MetalPipeline, GpuError> {
    let key = pipeline_key_with_hints(def, inst, &options.key, hints);
    let mut map = cache.map.lock().expect("pipeline cache lock");
    if let Some(p) = map.get(&key) {
        cache.stats.lock().expect("stats lock").cache_hits += 1;
        return Ok(p.clone());
    }
    let rendered = render(def, inst)?;
    // Count how many leading `[[buffer(idx)]]` bindings are read-only inputs (inputs + their `_shape` constants).
    let imm_buf_count: usize = inst
        .inputs
        .iter()
        .enumerate()
        .map(|(i, &(_, scalar))| {
            if !scalar && rendered.shape_inputs[i] {
                2
            } else {
                1
            }
        })
        .sum();
    let t0 = Instant::now();
    let raw = autoreleasepool(|_| {
        let mut arch_guard = cache.archive.lock().expect("archive lock");
        compile(
            device,
            options,
            &rendered.source,
            &rendered.function,
            imm_buf_count,
            hints,
            cache.os_major,
            arch_guard.as_mut(),
        )
    })?;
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

#[allow(clippy::too_many_arguments)]
fn compile(
    device: &Device,
    options: &CompileOptions,
    source: &str,
    function: &str,
    imm_buf_count: usize,
    hints: PipelineHints,
    os_major: u32,
    archive: Option<&mut ArchiveState>,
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

    let desc = MTLComputePipelineDescriptor::new();
    desc.setComputeFunction(Some(&entry));

    // Mark every read-only input buffer index immutable (inputs are `const device T*` or `const constant T&` in render.rs).
    let bufs = desc.buffers();
    for idx in 0..imm_buf_count.min(31) {
        // SAFETY: `idx < 31` is within Metal's valid buffer binding index range `[0..31)`.
        let bdesc = unsafe { bufs.objectAtIndexedSubscript(idx) };
        bdesc.setMutability(MTLMutability::Immutable);
    }

    if hints.threadgroup_multiple_of_simd {
        // SAFETY: callers opting into `threadgroup_multiple_of_simd` guarantee every dispatch's threadgroup size is a
        // multiple of `threadExecutionWidth` (32 on Apple GPUs).
        unsafe {
            desc.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);
        }
    }
    if let Some(mx) = hints.max_threads_per_threadgroup {
        desc.setMaxTotalThreadsPerThreadgroup(mx as usize);
    }
    if let Some(req) = hints.required_threads_per_threadgroup
        && os_major >= 26
    {
        desc.setRequiredThreadsPerThreadgroup(MTLSize {
            width: req[0] as usize,
            height: req[1] as usize,
            depth: req[2] as usize,
        });
    }
    if hints.persistent && os_major >= 27 {
        // SAFETY: macOS 27.0+ (`os_major >= 27`) exposes `optimizeForPersistentKernel` (BOOL),
        // `forwardProgressUsage` (NSInteger: 2 = MTLForwardProgressUsageSIMDGroupParallel), and
        // `contentionRelief` (NSInteger: 1 = MTLContentionReliefNone) on `MTLComputePipelineDescriptor`.
        unsafe {
            let _: () = msg_send![&desc, setOptimizeForPersistentKernel: true];
            let _: () = msg_send![&desc, setForwardProgressUsage: 2isize];
            let _: () = msg_send![&desc, setContentionRelief: 1isize];
        }
    }

    if let Some(st) = archive {
        let arr = NSArray::from_slice(&[&*st.raw]);
        desc.setBinaryArchives(Some(&arr));
        let pso = device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|e| GpuError::Compile {
                kernel: function.to_string(),
                log: e.localizedDescription().to_string(),
            })?;
        // Record compiled binary into the archive for future startups (best-effort).
        if st
            .raw
            .addComputePipelineFunctionsWithDescriptor_error(&desc)
            .is_ok()
        {
            st.dirty = true;
        }
        return Ok(pso);
    }

    device
        .newComputePipelineStateWithDescriptor_options_reflection_error(
            &desc,
            MTLPipelineOption::None,
            None,
        )
        .map_err(|e| GpuError::Compile {
            kernel: function.to_string(),
            log: e.localizedDescription().to_string(),
        })
}
