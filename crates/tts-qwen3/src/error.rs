//! Error types for `tts-qwen3`.

use thiserror::Error;

pub type Result<T> = std::result::Result<T, Qwen3TtsError>;

#[derive(Debug, Error)]
pub enum Qwen3TtsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors_mmap::FormatError),

    #[error("GPU runtime error: {0}")]
    Gpu(#[from] gpu_rt::GpuError),

    #[error("ops error: {0}")]
    Ops(#[from] ops::OpsError),

    #[error("audio-dsp error: {0}")]
    Dsp(#[from] audio_dsp::DspError),

    #[error("invalid config: {0}")]
    Config(String),

    #[error("admission rejected: {0}")]
    Admission(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("shape mismatch: {0}")]
    Shape(String),
}
