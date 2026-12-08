//! Error types for `tts-drama3`.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Drama3Error {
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
    #[error("EXL3 kernel error: {0}")]
    Exl3Kernel(#[from] exl3_kernels::Exl3KernelError),
    #[error("audio DSP error: {0}")]
    Dsp(#[from] audio_dsp::DspError),
    #[error("config error: {0}")]
    Config(String),
    #[error("pack admission error: {0}")]
    Admit(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("codec error: {0}")]
    Codec(String),
}

pub type Result<T> = std::result::Result<T, Drama3Error>;
