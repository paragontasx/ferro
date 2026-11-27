//! Error types for `hrnax-kernels`.

use gpu_rt::{Elem, GpuError};

#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("{what} = {value} must be a positive multiple of 128")]
    NotMultipleOf128 { what: &'static str, value: u32 },
    #[error("{what} = {value} exceeds maximum supported rotation width {max}")]
    RotationWidthTooLarge {
        what: &'static str,
        value: u32,
        max: u32,
    },
    #[error("view `{what}`: {detail}")]
    ViewMismatch { what: &'static str, detail: String },
    #[error("input type {0:?}: expected F16, BF16, or F32")]
    BadInputType(Elem),
    #[error("output type {0:?}: expected F16, BF16, or F32")]
    BadOutputType(Elem),
    #[error("zero rows")]
    NoRows,
    #[error("top-k {0} must be in 1..=32")]
    BadTopk(u32),
    #[error("{0} experts exceeds the maximum supported bank size of 512")]
    TooManyExperts(u32),
    #[error("hardware class `{0}` is unavailable on this machine: {1}")]
    ClassUnavailable(&'static str, String),
    #[error("{0}")]
    Shape(String),
}

pub type Result<T> = std::result::Result<T, KernelError>;
