//! Error types for `model-embeddinggemma2`.

use std::path::PathBuf;

use thiserror::Error;

/// Errors raised while parsing configs, admitting packs, computing memory bills, or running
/// EmbeddingGemma 2 inference.
#[derive(Debug, Error)]
pub enum Eg2Error {
    #[error("io error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid json in {path}: {message}")]
    Json { path: PathBuf, message: String },

    #[error("invalid EmbeddingGemma 2 config: {0}")]
    Config(String),

    #[error("safetensors pack error: {0}")]
    Pack(#[from] safetensors_mmap::FormatError),

    #[error("pack admission refused: {0}")]
    Admit(String),

    #[error("invalid prompt `{0}`")]
    UnknownPrompt(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("gpu error: {0}")]
    Gpu(#[from] gpu_rt::GpuError),

    #[error("ops error: {0}")]
    Ops(#[from] ops::OpsError),
}

pub type Result<T> = std::result::Result<T, Eg2Error>;

impl Eg2Error {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Eg2Error::Io {
            path: path.into(),
            source,
        }
    }
}
