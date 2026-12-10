//! Mmap safetensors pack reader, `config.json` `quantization_config` validator, and strict
//! admission policy for `hrnax-v1` and `hrnax-v3` packs (`docs/HRNAX-V3-format.md`).
//!
//! Reuses `safetensors-mmap` for safetensors mmap I/O (`#![forbid(unsafe_code)]`) and `hrnax-ref`
//! for the canonical `QuantizationConfig` schema. Supports both all-`T4` routed experts and
//! mixed `T4`/`T8` expert layers (e.g., `Q1 top_6` layers `[2, 8, 10, 11, 14, 17]`) seamlessly.

#![forbid(unsafe_code)]

#[cfg(not(target_endian = "little"))]
compile_error!(
    "hrnax-format reads little-endian tensor bytes in place and supports little-endian hosts only"
);

pub mod admit;
pub mod classify;
pub mod config;
pub mod error;
pub mod pack;
pub mod summary;
#[cfg(any(test, feature = "testkit"))]
pub mod testkit;

pub use admit::{ATTN_PROJS, Admission, AdmitPolicy, admit, admit_with_config};
pub use classify::{
    DenseBf16Group, DenseGroup, E8M0_MAX, E8M0_MIN, ExpertBankGroup, HRQ_LEAVES, Int8EmbedGroup,
    MXFP8_HALF_TILE_MAX_SPAN, NativeBankGroup, NativeFormat, NativeRole, RefusalCode, RowSet,
    SplitExpertBankGroup, SplitProjSlice, T6DenseGroup, TensorClass, TensorVerdict, Tier, Verdict,
    ZipfHeadGroup, split_name,
};
pub use config::{
    HrnaxConfig, SUPPORTED_FORMAT_VERSIONS, read_quantization_config, read_raw_quantization_config,
    validate_quantization_config,
};
pub use error::{HrnaxFormatError, Result};
pub use hrnax_ref::{
    AttnTier, BaseExpertCodec, ExpertTier, HeadTier, ModelFamily, PackSource, ProtocolProvenance,
    QuantizationConfig, Qwen4Arch, SplitTier, SplitTierCounts, V3Layout, V4Layout, V6Layout,
};
pub use pack::HrnaxPack;
pub use safetensors_mmap::{Dtype, FormatError, Pack, Shard, TensorEntry, TensorId};
pub use summary::{PlainStat, Summary};
