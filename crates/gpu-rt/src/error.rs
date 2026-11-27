//! Runtime errors.

/// Every way the runtime refuses or fails, by name.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// No GPU, or the device would not give a queue or a residency set.
    #[error("no usable GPU: {0}")]
    Unavailable(String),
    /// The shader compiler refused a kernel; `log` is its text, verbatim.
    #[error("kernel `{kernel}` did not compile:\n{log}")]
    Compile { kernel: String, log: String },
    /// A buffer could not be made, or a read or write fell outside it.
    #[error("buffer: {0}")]
    Buffer(String),
    /// An allocation would pass the limit set with `set_limit`.
    #[error("allocation of {asked} bytes would pass the limit ({used} used of {limit})")]
    OverBudget { asked: u64, used: u64, limit: u64 },
    /// A launch asked for more threads per group than the pipeline grants.
    #[error("threadgroup of {asked} threads, the pipeline grants {limit}")]
    GroupTooLarge { asked: u32, limit: u32 },
    /// A command buffer failed on the GPU; `log` is Metal's text.
    #[error("command buffer failed: {log}")]
    Command { log: String },
    /// A launch or kernel definition the runtime refuses before touching the GPU.
    #[error("bad launch: {0}")]
    BadLaunch(String),
}
