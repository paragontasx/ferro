//! Read safetensors headers by mmap with strict layout and index validation.
//!
//! **Pack rules.** Shards are every `*.safetensors` directly in the directory (files or links to files), sorted by
//! name. Index files are every `*.safetensors.index.json` directly in it. With at least one index file, every
//! indexed name must exist in the shard the index names, and every shard tensor must be named by exactly one index.
//! With none, the shards alone define the pack. A file of [`SKIPPED_FILES`] (`mtp.safetensors`) that no index maps
//! is not a shard: it is named as skipped and only its header is read. `config.json` is not read by this crate.

#[cfg(not(target_endian = "little"))]
compile_error!(
    "safetensors-mmap reads little-endian tensor bytes in place and supports little-endian hosts only"
);

pub mod dtype;
pub mod error;
pub mod pack;
pub mod shard;
#[cfg(feature = "testkit")]
pub mod testkit;

pub use dtype::Dtype;
pub use error::FormatError;
pub use pack::{IndexFile, Pack, SKIPPED_FILES, SkippedFile, TensorId};
pub use shard::{Shard, TensorEntry};
