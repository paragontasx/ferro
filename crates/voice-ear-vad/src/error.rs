//! Error types for `voice-ear-vad`.

use std::path::PathBuf;

/// Errors returned by Silero VAD and Smart-Turn v3 admission, loading, and inference.
#[derive(Debug, thiserror::Error)]
pub enum EarError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("safetensors pack error: {0}")]
    Format(#[from] safetensors_mmap::FormatError),
    #[error("invalid JSON in {path}: {message}")]
    ConfigJson { path: PathBuf, message: String },
    #[error("admission refused: {0}")]
    Admit(String),
    #[error("shape mismatch: {0}")]
    Shape(String),
    #[error("audio-dsp error: {0}")]
    Dsp(#[from] audio_dsp::DspError),
    #[error("ops error: {0}")]
    Ops(#[from] ops::OpsError),
    #[error("gpu-rt error: {0}")]
    Gpu(#[from] gpu_rt::GpuError),
    #[error("ONNX parse error: {0}")]
    Onnx(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
}

pub type Result<T> = std::result::Result<T, EarError>;

impl EarError {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        EarError::Io {
            path: path.into(),
            source,
        }
    }
}
