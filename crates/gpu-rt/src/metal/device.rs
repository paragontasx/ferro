//! The system GPU, its queue (Metal 4 on macOS 26+, Metal 3 fallback), its capabilities and the compile options (R1).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSProcessInfo;
use objc2_metal::{
    MTL4CommandQueue, MTLCommandQueue, MTLCompileOptions, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLanguageVersion, MTLMathMode, MTLResidencySet,
};

use crate::backend::Caps;
use crate::error::GpuError;

pub(crate) type Device = ProtocolObject<dyn MTLDevice>;

/// Command queue abstraction: Metal 4 explicit queue on macOS 26+ (unless `FERRO_MTL4=0`),
/// falling back transparently to legacy Metal 3 `MTLCommandQueue`.
#[derive(Clone)]
pub(crate) enum MetalQueue {
    Mtl3(Retained<ProtocolObject<dyn MTLCommandQueue>>),
    Mtl4(Retained<ProtocolObject<dyn MTL4CommandQueue>>),
}

// SAFETY: Both `MTLCommandQueue` and `MTL4CommandQueue` are thread-safe Sendable Metal protocols.
unsafe impl Send for MetalQueue {}
// SAFETY: as above.
unsafe impl Sync for MetalQueue {}

impl MetalQueue {
    pub(crate) fn is_metal4(&self) -> bool {
        matches!(self, MetalQueue::Mtl4(_))
    }

    pub(crate) fn add_residency_set(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        match self {
            MetalQueue::Mtl3(q) => q.addResidencySet(set),
            MetalQueue::Mtl4(q) => q.addResidencySet(set),
        }
    }
}

/// The compile options and a printable form of them for the pipeline key.
pub(crate) struct CompileOptions {
    pub raw: Retained<MTLCompileOptions>,
    pub key: String,
}

// SAFETY: the options object is configured once at open and only read afterwards (passed to
// `newLibraryWithSource:options:error:`); every use happens under the pipeline cache's mutex.
unsafe impl Send for CompileOptions {}
// SAFETY: as above, read-only after construction and used under a mutex.
unsafe impl Sync for CompileOptions {}

pub(crate) fn open() -> Result<(Retained<Device>, MetalQueue), GpuError> {
    let device = MTLCreateSystemDefaultDevice()
        .ok_or_else(|| GpuError::Unavailable("MTLCreateSystemDefaultDevice returned nil".into()))?;
    let os = os_version();
    let allow_mtl4 = os.0 >= 26 && std::env::var("FERRO_MTL4").as_deref() != Ok("0");
    if allow_mtl4 && let Some(q4) = device.newMTL4CommandQueue() {
        return Ok((device, MetalQueue::Mtl4(q4)));
    }
    // Size the Metal 3 queue above the default 64 command buffers so multi-thread test suites and
    // pipelined async commits have ample headroom alongside `Order`'s uncommitted-batch cap.
    let queue = device
        .newCommandQueueWithMaxCommandBufferCount(256)
        .or_else(|| device.newCommandQueue())
        .ok_or_else(|| GpuError::Unavailable("the device gave no command queue".into()))?;
    Ok((device, MetalQueue::Mtl3(queue)))
}

pub(crate) fn os_version() -> (u32, u32, u32) {
    let v = NSProcessInfo::processInfo().operatingSystemVersion();
    (
        v.majorVersion as u32,
        v.minorVersion as u32,
        v.patchVersion as u32,
    )
}

pub(crate) fn caps(device: &Device) -> Caps {
    let arch_name = device.architecture().name().to_string();
    Caps {
        device_name: device.name().to_string(),
        arch_name,
        os_version: os_version(),
        unified_memory: device.hasUnifiedMemory(),
        recommended_working_set: device.recommendedMaxWorkingSetSize(),
        max_buffer_length: device.maxBufferLength() as u64,
    }
}

/// Metal compile settings: safe math, and language 4.1 on macOS 27+, else 4.0.
/// Safe math is mandatory: bit-exactness depends on it.
pub(crate) fn compile_options(os: (u32, u32, u32), force: Option<(u32, u32)>) -> CompileOptions {
    let raw = MTLCompileOptions::new();
    raw.setMathMode(MTLMathMode::Safe);
    let lang = match force {
        Some((major, minor)) => MTLLanguageVersion(((major as usize) << 16) + minor as usize),
        None if os.0 >= 27 => MTLLanguageVersion((4 << 16) + 1),
        None => MTLLanguageVersion::Version4_0,
    };
    raw.setLanguageVersion(lang);
    let key = format!("math=safe lang={}.{}", lang.0 >> 16, lang.0 & 0xFFFF);
    CompileOptions { raw, key }
}
