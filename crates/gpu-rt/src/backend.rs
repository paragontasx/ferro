//! The `Backend` trait and the types every backend shares.

use std::any::Any;
use std::ptr::NonNull;

use crate::elem::Elem;
use crate::error::GpuError;

/// Accounting class and residency-set class of a buffer (`Model` vs `Scratch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufKind {
    Weights,
    Scratch,
}

/// The kernel language a backend compiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lang {
    Msl,
}

/// A typed range of a buffer. `offset` in bytes, `len` in elements.
pub struct View<B: Backend> {
    pub buf: B::Buffer,
    pub offset: u64,
    pub elem: Elem,
    pub len: u64,
}

impl<B: Backend> Clone for View<B> {
    fn clone(&self) -> Self {
        View {
            buf: self.buf.clone(),
            offset: self.offset,
            elem: self.elem,
            len: self.len,
        }
    }
}

impl<B: Backend> View<B> {
    /// The whole buffer `buf` holds `len` elements of `elem` from byte 0.
    pub fn new(buf: B::Buffer, elem: Elem, len: u64) -> Self {
        View {
            buf,
            offset: 0,
            elem,
            len,
        }
    }

    pub fn bytes(&self) -> u64 {
        self.len * self.elem.size() as u64
    }

    /// Device virtual address of this view's first element (`buf_addr + offset`), when supported.
    pub fn gpu_address(&self, b: &B) -> Option<u64> {
        b.gpu_address(&self.buf).map(|base| base + self.offset)
    }

    /// Elements `start..start + len` of this view, as a view of the same buffer.
    pub fn slice(&self, start: u64, len: u64) -> Self {
        assert!(
            start + len <= self.len,
            "slice {start}+{len} of a {}-element view",
            self.len
        );
        View {
            buf: self.buf.clone(),
            offset: self.offset + start * self.elem.size() as u64,
            elem: self.elem,
            len,
        }
    }
}

/// A template parameter value: `int`, `bool` or a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TemplateValue {
    Int(i32),
    Bool(bool),
    Type(Elem),
}

/// A kernel as source text: the body is the function body; the signature is rendered from the inputs, outputs and the
/// attributes the body mentions (following MLX's `metal_kernel.cpp` convention).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelDef {
    pub name: &'static str,
    pub lang: Lang,
    pub header: String,
    pub body: String,
    pub inputs: Vec<&'static str>,
    pub outputs: Vec<&'static str>,
}

/// One launch argument for an input.
pub enum Arg<'a, B: Backend> {
    /// A device pointer.
    Buf(&'a View<B>),
    /// A `const constant T&` scalar: the element type and its bytes (little-endian, first `size()` bytes used).
    Scalar(Elem, [u8; 8]),
    /// A device pointer, plus its shape bound as `<name>_shape` when the body names it.
    Shaped(&'a View<B>, &'a [i32]),
}

impl<B: Backend> Arg<'_, B> {
    pub fn scalar_u32(v: u32) -> Self {
        let mut b = [0u8; 8];
        b[..4].copy_from_slice(&v.to_le_bytes());
        Arg::Scalar(Elem::U32, b)
    }
    pub fn scalar_i32(v: i32) -> Self {
        let mut b = [0u8; 8];
        b[..4].copy_from_slice(&v.to_le_bytes());
        Arg::Scalar(Elem::I32, b)
    }
    pub fn scalar_f32(v: f32) -> Self {
        let mut b = [0u8; 8];
        b[..4].copy_from_slice(&v.to_le_bytes());
        Arg::Scalar(Elem::F32, b)
    }
}

/// What makes one instantiation of a kernel: template values in order, each input's type and passing (`true` = passed
/// as a scalar), output types.
#[derive(Clone, Copy, Debug)]
pub struct Instance<'a> {
    pub templates: &'a [(&'a str, TemplateValue)],
    pub inputs: &'a [(Elem, bool)],
    pub outputs: &'a [Elem],
}

/// Optional compiler/scheduler hints for a compiled pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PipelineHints {
    /// Hint that every dispatch's threadgroup size will be a multiple of `threadExecutionWidth` (32 on Apple GPUs).
    pub threadgroup_multiple_of_simd: bool,
    /// Exact required threads per threadgroup (enables Metal 4 CooperativeTensor / AGX register optimizations).
    pub required_threads_per_threadgroup: Option<[u32; 3]>,
    /// Upper bound on threads per threadgroup (tightens AGX register allocation to prevent spills).
    pub max_threads_per_threadgroup: Option<u32>,
    /// Enable macOS 27+ persistent-kernel scheduling (`optimizeForPersistentKernel`,
    /// `MTLForwardProgressUsageSIMDGroupParallel`, `MTLContentionReliefNone`).
    pub persistent: bool,
}

/// One dispatch. `grid` counts threads; `group` is clamped to the grid per axis (R9).
pub struct Launch<'a, B: Backend> {
    pub pipeline: &'a B::Pipeline,
    pub inputs: &'a [Arg<'a, B>],
    pub outputs: &'a [&'a View<B>],
    pub grid: [u32; 3],
    pub group: [u32; 3],
}

/// One GPU-driven indirect dispatch: threadgroup counts `[tx, ty, tz]` are read from `indirect`
/// (`>= 12` bytes of 3 little-endian `u32`s, 4-byte aligned).
pub struct IndirectLaunch<'a, B: Backend> {
    pub pipeline: &'a B::Pipeline,
    pub inputs: &'a [Arg<'a, B>],
    pub outputs: &'a [&'a View<B>],
    pub indirect: &'a View<B>,
    pub group: [u32; 3],
}

/// What a backend says about its device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Caps {
    pub device_name: String,
    /// The GPU architecture name (`applegpu_g17s` and the like); empty if the device does not say.
    pub arch_name: String,
    /// The OS version, `(major, minor, patch)`.
    pub os_version: (u32, u32, u32),
    pub unified_memory: bool,
    pub recommended_working_set: u64,
    pub max_buffer_length: u64,
}

/// What one batch cost once it has run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatchStats {
    /// GPU end minus GPU start of the command buffer.
    pub gpu_seconds: f64,
    pub dispatches: u32,
    pub barriers: u32,
}

/// Live buffer totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub weights_bytes: u64,
    pub scratch_bytes: u64,
    pub buffers: u64,
    /// Residency sets in use.
    pub sets: u64,
    /// The device's own count of bytes it has allocated (all clients of this device object).
    pub device_allocated: u64,
    pub limit: Option<u64>,
}

/// Pipeline cache counters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RtStats {
    pub pipelines_compiled: u64,
    pub compile_ms: f64,
    pub cache_hits: u64,
}

/// A GPU runtime: buffers, a pipeline cache, ordered command batches and byte accounting.
pub trait Backend: Send + Sync + 'static {
    type Buffer: Clone + Send + Sync;
    type Pipeline: Clone + Send + Sync;
    type Batch;
    type Ticket;

    fn name(&self) -> &'static str;
    fn lang(&self) -> Lang;
    fn caps(&self) -> &Caps;

    /// A zeroed buffer of `bytes` bytes.
    fn alloc(&self, bytes: u64, kind: BufKind) -> Result<Self::Buffer, GpuError>;
    /// A buffer of `bytes` bytes whose initial contents need not be zeroed by the CPU (for buffers that will be
    /// overwritten immediately by `write` or GPU kernels). Defaults to [`Self::alloc`].
    fn alloc_uninit(&self, bytes: u64, kind: BufKind) -> Result<Self::Buffer, GpuError> {
        self.alloc(bytes, kind)
    }
    fn write(&self, buf: &Self::Buffer, offset: u64, data: &[u8]) -> Result<(), GpuError>;
    fn read(&self, buf: &Self::Buffer, offset: u64, out: &mut [u8]) -> Result<(), GpuError>;
    /// Read `out.len()` little-endian `f32` values starting at byte `offset` directly into `out`,
    /// avoiding an intermediate byte buffer on backends with host-visible memory.
    fn read_f32(&self, buf: &Self::Buffer, offset: u64, out: &mut [f32]) -> Result<(), GpuError> {
        let bytes = out
            .len()
            .checked_mul(4)
            .ok_or_else(|| GpuError::Buffer("read_f32 byte length overflows".into()))?;
        let mut raw = vec![0u8; bytes];
        self.read(buf, offset, &mut raw)?;
        for (dst, chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*chunk);
        }
        Ok(())
    }
    /// The buffer's bytes as host memory, on unified memory only.
    fn host_ptr(&self, buf: &Self::Buffer) -> Option<NonNull<u8>>;
    /// Device virtual address of byte 0 of `buf`, when the backend supports device-pointer tables
    /// (e.g. Metal buffers in a `MTLResidencySet`). Defaults to `None`.
    fn gpu_address(&self, _buf: &Self::Buffer) -> Option<u64> {
        None
    }

    fn pipeline(&self, def: &KernelDef, inst: &Instance<'_>) -> Result<Self::Pipeline, GpuError>;
    /// Compile a pipeline with optional compiler/scheduler hints. Defaults to [`Self::pipeline`].
    fn pipeline_with_hints(
        &self,
        def: &KernelDef,
        inst: &Instance<'_>,
        _hints: PipelineHints,
    ) -> Result<Self::Pipeline, GpuError> {
        self.pipeline(def, inst)
    }
    fn max_group_threads(&self, p: &Self::Pipeline) -> u32;

    fn begin(&self) -> Self::Batch;
    fn dispatch(&self, batch: &mut Self::Batch, launch: &Launch<'_, Self>) -> Result<(), GpuError>
    where
        Self: Sized;
    /// GPU-driven indirect threadgroup dispatch (`MTLDispatchThreadgroupsIndirectArguments`).
    fn dispatch_indirect(
        &self,
        _batch: &mut Self::Batch,
        _launch: &IndirectLaunch<'_, Self>,
    ) -> Result<(), GpuError>
    where
        Self: Sized,
    {
        Err(GpuError::Unavailable(
            "indirect compute dispatch is not supported on this backend".into(),
        ))
    }
    /// `lease` is dropped once the batch has run (or is dropped unrun).
    fn keep(&self, batch: &mut Self::Batch, lease: Box<dyn Any + Send>);
    fn commit(&self, batch: Self::Batch) -> Self::Ticket;
    fn wait(&self, ticket: Self::Ticket) -> Result<BatchStats, GpuError>;

    fn memory(&self) -> MemoryStats;
    /// An allocation that would pass `bytes` of live buffers is refused with `OverBudget`.
    fn set_limit(&self, bytes: Option<u64>);
    /// A tiny GPU pass so an idle queue keeps its residency.
    fn keep_alive(&self);
    /// Flushes any newly compiled pipelines in an optional disk archive (e.g. `MTLBinaryArchive`) to disk.
    fn flush_pipeline_archive(&self) {}
    fn stats(&self) -> RtStats;
}
