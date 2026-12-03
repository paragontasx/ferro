//! Error types for `speech-conformer`.

use std::path::PathBuf;

use thiserror::Error;

/// Errors returned by Parakeet-TDT configuration, admission, loading, or inference.
#[derive(Debug, Error)]
pub enum ConformerError {
    #[error("i/o error at {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("json parse error in {}: {source}", path.display())]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("invalid Parakeet config: {0}")]
    InvalidConfig(String),

    #[error("pack format error: {0}")]
    Format(#[from] safetensors_mmap::FormatError),

    #[error("pack rejected by admission: {0}")]
    Rejected(String),

    #[error("audio DSP error: {0}")]
    Dsp(#[from] audio_dsp::DspError),

    #[error("GPU runtime error: {0}")]
    Gpu(#[from] gpu_rt::GpuError),

    #[error("GPU ops error: {0}")]
    Ops(#[from] ops::OpsError),

    #[error("shape or tensor mismatch: {0}")]
    Shape(String),
}

/// Convenience result alias for `speech-conformer`.
pub type Result<T> = std::result::Result<T, ConformerError>;
