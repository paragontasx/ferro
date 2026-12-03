//! Error types for `tts-kokoro`.

use std::path::PathBuf;

use thiserror::Error;

/// Result type for `tts-kokoro`.
pub type Result<T> = std::result::Result<T, KokoroError>;

/// Errors returned during admission, voice loading, model loading, or synthesis.
#[derive(Debug, Error)]
pub enum KokoroError {
    #[error("I/O error at `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON parse error at `{path}`: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("safetensors error: {0}")]
    Format(#[from] safetensors_mmap::FormatError),

    #[error("GPU runtime error: {0}")]
    Gpu(#[from] gpu_rt::GpuError),

    #[error("ops error: {0}")]
    Ops(#[from] ops::OpsError),

    #[error("audio-dsp error: {0}")]
    Dsp(#[from] audio_dsp::DspError),

    #[error("invalid Kokoro config: {0}")]
    Config(String),

    #[error("admission failed: {0}")]
    Admit(String),

    #[error("invalid voice specification: {0}")]
    Voice(String),

    #[error("invalid synthesis input: {0}")]
    Input(String),

    #[error("shape mismatch: {0}")]
    Shape(String),
}

impl KokoroError {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        KokoroError::Io {
            path: path.into(),
            source,
        }
    }

    pub(crate) fn json(path: impl Into<PathBuf>, source: serde_json::Error) -> Self {
        KokoroError::Json {
            path: path.into(),
            source,
        }
    }
}
