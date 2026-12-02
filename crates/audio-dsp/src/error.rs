//! Named errors for `audio-dsp`.

use gpu_rt::{Elem, GpuError};

#[derive(Debug, thiserror::Error)]
pub enum DspError {
    /// Invalid configuration or parameter value.
    #[error("invalid parameter: {0}")]
    InvalidParam(String),
    /// A shape mismatch or unsupported dimension.
    #[error("shape: {0}")]
    Shape(String),
    /// A GPU view whose length or type does not fit the expected shape.
    #[error("view `{what}`: {detail}")]
    ViewMismatch { what: &'static str, detail: String },
    /// An element type the operation does not accept at this argument.
    #[error("`{what}`: type {elem:?} is not accepted here")]
    BadType { what: &'static str, elem: Elem },
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

pub type Result<T, E = DspError> = std::result::Result<T, E>;
