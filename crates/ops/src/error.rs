//! Every refusal by name.

use gpu_rt::{Elem, GpuError};

#[derive(Debug, thiserror::Error)]
pub enum OpsError {
    /// A view whose length or type does not fit the shape it is used at.
    #[error("view `{what}`: {detail}")]
    ViewMismatch { what: &'static str, detail: String },
    /// An element type the operation does not take at this argument.
    #[error("`{what}`: type {elem:?} is not accepted here")]
    BadType { what: &'static str, elem: Elem },
    /// A shape the operation refuses (zero, too large, or inconsistent).
    #[error("shape: {0}")]
    Shape(String),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

pub type Result<T, E = OpsError> = std::result::Result<T, E>;
