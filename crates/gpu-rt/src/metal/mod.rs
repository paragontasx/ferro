//! The raw-Metal backend through `objc2-metal`: shaders compiled at runtime from source text. Every `unsafe` block of
//! the crate lives under this module, each with a SAFETY note.

mod batch;
mod buffer;
mod device;
mod pipeline;
pub mod render;
mod residency;

use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

use objc2::rc::Retained;
use objc2_metal::MTLComputePipelineState;

pub use batch::{LastBatchTiming, MetalBatch, MetalTicket};
pub use buffer::MetalBuffer;
pub use pipeline::{
    MetalPipeline, PipelineCacheMode, default_pipeline_archive_path, pipeline_key,
    resolve_pipeline_archive_path, sanitize_cache_component, set_pipeline_cache_mode,
    set_pipeline_fingerprint,
};

use crate::backend::{
    Backend, BatchStats, BufKind, Caps, IndirectLaunch, Instance, KernelDef, Lang, Launch,
    MemoryStats, PipelineHints, RtStats,
};
use crate::error::GpuError;

/// The system default GPU and one queue on it (Metal 4 on macOS 26+, Metal 3 fallback).
pub struct MetalBackend {
    pub(crate) shared: Arc<buffer::Shared>,
    pub(crate) order: Arc<batch::Order>,
    caps: Caps,
    options: device::CompileOptions,
    cache: pipeline::Cache,
    touch: OnceLock<MetalBuffer>,
    /// Serializes `set_residency_cap_for_test` against allocation.
    cap_lock: Mutex<()>,
    /// Timing and encoder counters of the most recently waited command buffer.
    last_timing: Mutex<LastBatchTiming>,
}

/// Opens the system default device with one queue.
pub fn metal() -> Result<MetalBackend, GpuError> {
    open(None, None)
}

/// Opens the system default device with an explicit [`PipelineCacheMode`] override (for tests and callers).
pub fn metal_with_pipeline_cache(mode: PipelineCacheMode) -> Result<MetalBackend, GpuError> {
    open(None, Some(mode))
}

/// `metal()` compiling at language version `major.minor` instead of the OS's default. For tests that ask which
/// version a kernel needs (V2); a backend always compiles with safe math.
#[doc(hidden)]
pub fn metal_with_language(major: u32, minor: u32) -> Result<MetalBackend, GpuError> {
    open(Some((major, minor)), None)
}

fn open(
    lang: Option<(u32, u32)>,
    cache_mode: Option<PipelineCacheMode>,
) -> Result<MetalBackend, GpuError> {
    let (dev, queue) = device::open()?;
    let caps = device::caps(&dev);
    let options = device::compile_options(caps.os_version, lang);
    let cache = pipeline::Cache::new(&dev, caps.os_version, &caps.device_name, cache_mode);
    let shared = Arc::new(buffer::Shared::new(dev, queue)?);
    let order = batch::Order::new(&shared)?;
    Ok(MetalBackend {
        shared,
        order,
        caps,
        options,
        cache,
        touch: OnceLock::new(),
        cap_lock: Mutex::new(()),
        last_timing: Mutex::new(LastBatchTiming::default()),
    })
}

impl MetalBackend {
    /// True when the active command queue is Metal 4 (`MTL4CommandQueue`).
    pub fn is_metal4(&self) -> bool {
        self.shared.queue.is_metal4()
    }

    /// The compile options as they enter the pipeline key (`math=safe lang=4.1`).
    pub fn compile_options(&self) -> &str {
        &self.options.key
    }

    /// Flushes any newly compiled pipelines in the optional `MTLBinaryArchive` (`FERRO_PIPELINE_CACHE`) to disk.
    pub fn flush_pipeline_archive(&self) {
        self.cache.flush_archive();
    }

    /// Resolved path of the on-disk `MTLBinaryArchive`, or `None` when disabled.
    pub fn pipeline_archive_path(&self) -> Option<&std::path::Path> {
        self.cache.archive_path()
    }

    /// The residency-set cap for buffers added from now on; returns the cap it replaces. For tests: the Studio's real
    /// cap is several GB, so a test of "a buffer over the cap gets a set of its own" lowers it first.
    pub fn set_residency_cap_for_test(&self, bytes: u64) -> u64 {
        let _g = self.cap_lock.lock().expect("cap lock");
        let mut r = self.shared.residency.lock().expect("residency lock");
        std::mem::replace(&mut r.cap, bytes)
    }

    /// Each residency set: its kind, bytes and buffer count.
    pub fn residency_sets(&self) -> Vec<(BufKind, u64, u64)> {
        let r = self.shared.residency.lock().expect("residency lock");
        r.sets
            .iter()
            .map(|s| (s.kind, s.bytes, s.buffers))
            .collect()
    }

    pub(crate) fn touch_scratch(&self) -> MetalBuffer {
        self.touch
            .get_or_init(|| {
                buffer::alloc(&self.shared, 4, BufKind::Scratch).expect("a 4-byte scratch buffer")
            })
            .clone()
    }

    /// The pipeline's `threadExecutionWidth` (32 on Apple GPUs).
    pub fn execution_width(&self, p: &MetalPipeline) -> u32 {
        p.0.raw.threadExecutionWidth() as u32
    }

    /// Detailed timing and encoder counters from the most recently waited command buffer.
    pub fn last_batch_timing(&self) -> LastBatchTiming {
        *self.last_timing.lock().expect("last_timing lock")
    }
}

impl Backend for MetalBackend {
    type Buffer = MetalBuffer;
    type Pipeline = MetalPipeline;
    type Batch = MetalBatch;
    type Ticket = MetalTicket;

    fn name(&self) -> &'static str {
        "metal"
    }

    fn lang(&self) -> Lang {
        Lang::Msl
    }

    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn alloc(&self, bytes: u64, kind: BufKind) -> Result<MetalBuffer, GpuError> {
        let _g = self.cap_lock.lock().expect("cap lock");
        buffer::alloc(&self.shared, bytes, kind)
    }

    fn alloc_uninit(&self, bytes: u64, kind: BufKind) -> Result<MetalBuffer, GpuError> {
        let _g = self.cap_lock.lock().expect("cap lock");
        buffer::alloc_uninit(&self.shared, bytes, kind)
    }

    fn write(&self, buf: &MetalBuffer, offset: u64, data: &[u8]) -> Result<(), GpuError> {
        buf.write(offset, data)
    }

    fn read(&self, buf: &MetalBuffer, offset: u64, out: &mut [u8]) -> Result<(), GpuError> {
        buf.read(offset, out)
    }

    fn read_f32(&self, buf: &MetalBuffer, offset: u64, out: &mut [f32]) -> Result<(), GpuError> {
        buf.read_f32(offset, out)
    }

    fn host_ptr(&self, buf: &MetalBuffer) -> Option<NonNull<u8>> {
        self.caps.unified_memory.then(|| buf.contents())
    }

    fn gpu_address(&self, buf: &MetalBuffer) -> Option<u64> {
        Some(buf.gpu_address())
    }

    fn pipeline(&self, def: &KernelDef, inst: &Instance<'_>) -> Result<MetalPipeline, GpuError> {
        self.pipeline_with_hints(def, inst, PipelineHints::default())
    }

    fn pipeline_with_hints(
        &self,
        def: &KernelDef,
        inst: &Instance<'_>,
        hints: PipelineHints,
    ) -> Result<MetalPipeline, GpuError> {
        if def.lang != Lang::Msl {
            return Err(GpuError::BadLaunch(format!(
                "kernel `{}` is not Metal source",
                def.name
            )));
        }
        let dev: &Retained<_> = &self.shared.device;
        pipeline::get(&self.cache, dev, &self.options, def, inst, hints)
    }

    fn max_group_threads(&self, p: &MetalPipeline) -> u32 {
        p.0.max_threads
    }

    fn begin(&self) -> MetalBatch {
        MetalBatch::begin(self)
    }

    fn dispatch(&self, batch: &mut MetalBatch, launch: &Launch<'_, Self>) -> Result<(), GpuError> {
        batch.dispatch(launch)
    }

    fn dispatch_indirect(
        &self,
        batch: &mut MetalBatch,
        launch: &IndirectLaunch<'_, Self>,
    ) -> Result<(), GpuError> {
        batch.dispatch_indirect(launch)
    }

    fn keep(&self, batch: &mut MetalBatch, lease: Box<dyn Any + Send>) {
        batch.keep(lease);
    }

    fn commit(&self, batch: MetalBatch) -> MetalTicket {
        batch.commit(self)
    }

    fn wait(&self, ticket: MetalTicket) -> Result<BatchStats, GpuError> {
        let (stats, timing) = ticket.wait()?;
        *self.last_timing.lock().expect("last_timing lock") = timing;
        Ok(stats)
    }

    fn memory(&self) -> MemoryStats {
        let (weights, scratch, buffers, limit) = {
            let a = self.shared.accounts.lock().expect("accounts lock");
            (a.weights, a.scratch, a.buffers, a.limit)
        };
        let sets = self
            .shared
            .residency
            .lock()
            .expect("residency lock")
            .sets_in_use();
        MemoryStats {
            weights_bytes: weights,
            scratch_bytes: scratch,
            buffers,
            sets,
            device_allocated: buffer::device_allocated(&self.shared),
            limit,
        }
    }

    fn set_limit(&self, bytes: Option<u64>) {
        self.shared.accounts.lock().expect("accounts lock").limit = bytes;
    }

    fn keep_alive(&self) {
        batch::touch(self);
    }

    fn flush_pipeline_archive(&self) {
        self.cache.flush_archive();
    }

    fn stats(&self) -> RtStats {
        self.cache.stats()
    }
}
