//! Errors returned by `hrnax-format` config parsing and pack loading.

use std::path::{Path, PathBuf};

use safetensors_mmap::FormatError;

/// Error returned when opening or validating an `hrnax-v1` pack.
#[derive(Debug, thiserror::Error)]
pub enum HrnaxFormatError {
    #[error("read `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Format(#[from] FormatError),
    #[error("parse `{path}`: {message}")]
    ConfigJson { path: PathBuf, message: String },
    #[error("`{path}` has no `quantization_config` object")]
    MissingQuantizationConfig { path: PathBuf },
    #[error("unsupported hrnax quantization_config: {reason}")]
    UnsupportedConfig { reason: String },
    #[error("`int8_embed: true` is refused under hrnax-v1 policy (HR-O8 not yet admitted)")]
    UnsupportedInt8Embed,
    #[error("pack admission failed: {unknown} unknown, {refused} refused ({detail})")]
    AdmissionRefused {
        unknown: u64,
        refused: u64,
        detail: String,
    },
}

impl HrnaxFormatError {
    pub(crate) fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.as_ref().to_path_buf(),
            source,
        }
    }
}

pub type Result<T> = std::result::Result<T, HrnaxFormatError>;
