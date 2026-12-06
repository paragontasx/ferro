//! Error types for `model-qwen4`.

use std::path::PathBuf;

use thiserror::Error;

/// Errors raised while parsing configs, admitting packs, computing memory bills,
/// loading weights, or running the Qwen4 CPU twin.
#[derive(Debug, Error)]
pub enum Qwen4Error {
    #[error("io error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid json in {path}: {message}")]
    Json { path: PathBuf, message: String },

    #[error("invalid Qwen4 config: {0}")]
    Config(String),

    #[error("safetensors pack error: {0}")]
    Pack(#[from] safetensors_mmap::FormatError),

    #[error("pack admission refused: {0}")]
    Admit(String),

    #[error(
        "lossy {bits}-bit PLE n-gram table refused ({detail}); attach a lossless Q8/BF16 PLE table with `--ple-path <dir|file>` or opt in explicitly with `--allow-lossy-ple`"
    )]
    LossyPleRefused { bits: u32, detail: String },

    #[error("weight error: {0}")]
    Weight(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("gpu runtime error: {0}")]
    Gpu(#[from] gpu_rt::GpuError),

    #[error("ops error: {0}")]
    Ops(#[from] ops::OpsError),

    #[error("hrnax kernel error: {0}")]
    Hrnax(#[from] hrnax_kernels::KernelError),

    #[error("exl3 kernel error: {0}")]
    Exl3(#[from] exl3_kernels::Exl3KernelError),
}

pub type Result<T> = std::result::Result<T, Qwen4Error>;

impl Qwen4Error {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Qwen4Error::Io {
            path: path.into(),
            source,
        }
    }
}
