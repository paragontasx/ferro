//! Minimal GPU runtime behind a `Backend` trait: buffers, pipeline cache, command batching, memory accounting.
//! First backend `metal` (raw Metal through `objc2-metal`, shaders compiled at runtime from source text). A `cuda`
//! additional backends plug in behind the same trait.
//!
//! `unsafe` lives only under `src/metal/`, each block with a SAFETY note.

#![deny(unsafe_code)]

pub mod backend;
pub mod elem;
pub mod error;
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub mod metal;
pub mod pipes;
pub mod scratch;

pub use backend::{
    Arg, Backend, BatchStats, BufKind, Caps, IndirectLaunch, Instance, KernelDef, Lang, Launch,
    MemoryStats, PipelineHints, RtStats, TemplateValue, View,
};
pub use elem::Elem;
pub use error::GpuError;
#[cfg(target_os = "macos")]
pub use metal::{
    LastBatchTiming, MetalBackend, MetalBatch, MetalBuffer, MetalPipeline, MetalTicket, metal,
};
pub use pipes::PipeCache;
pub use scratch::{ScratchPool, ScratchStats};
