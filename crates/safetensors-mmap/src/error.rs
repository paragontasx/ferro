//! Hard errors: the pack cannot be read. Each names the file and, where one exists, the tensor.

use std::path::PathBuf;

/// A pack or shard that cannot be read at all.
#[derive(Debug, thiserror::Error)]
pub enum FormatError {
    #[error("{file}: {source}")]
    Io {
        file: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{file}: shard truncated: {len} bytes, shorter than the 8-byte header length")]
    ShardTruncated { file: PathBuf, len: u64 },
    #[error(
        "{file}: header length {header_len} is not plausible for a {file_len}-byte file (limit 100000000)"
    )]
    HeaderLength {
        file: PathBuf,
        header_len: u64,
        file_len: u64,
    },
    #[error("{file}: header JSON: {message}")]
    HeaderJson { file: PathBuf, message: String },
    #[error("{file}: duplicate tensor name `{tensor}`{}", other.as_ref().map(|o| format!(" (also in {})", o.display())).unwrap_or_default())]
    DuplicateTensorName {
        file: PathBuf,
        tensor: String,
        /// The other shard holding the same name, when the duplicate is across two shards.
        other: Option<PathBuf>,
    },
    #[error("{file}: tensor `{tensor}` data offsets [{begin}, {end}) are out of bounds")]
    TensorOutOfBounds {
        file: PathBuf,
        tensor: String,
        begin: u64,
        end: u64,
    },
    #[error("{file}: tensor `{tensor}` has {bytes} bytes, but its dtype and shape need {}", expected.map(|e| e.to_string()).unwrap_or_else(|| "more than u64::MAX".into()))]
    TensorByteLength {
        file: PathBuf,
        tensor: String,
        bytes: u64,
        /// `None` when dtype size × shape overflows.
        expected: Option<u64>,
    },
    #[error("{file}: data layout: {message} at tensor `{tensor}`")]
    DataLayout {
        file: PathBuf,
        tensor: String,
        message: String,
    },
    #[error(
        "{file}: file is {file_len} bytes, but 8 + header + data is {expected} (cut-short download?)"
    )]
    ShardSizeMismatch {
        file: PathBuf,
        file_len: u64,
        expected: u64,
    },
    #[error("{dir}: no *.safetensors files")]
    NoShards { dir: PathBuf },
    #[error("{file}: index JSON: {message}")]
    IndexJson { file: PathBuf, message: String },
    #[error("{file}: index mismatch: {message}{}", tensor.as_ref().map(|t| format!(" (tensor `{t}`)")).unwrap_or_default())]
    IndexMismatch {
        file: PathBuf,
        tensor: Option<String>,
        message: String,
    },
}

impl FormatError {
    pub(crate) fn io(file: impl Into<PathBuf>, source: std::io::Error) -> Self {
        FormatError::Io {
            file: file.into(),
            source,
        }
    }
}
