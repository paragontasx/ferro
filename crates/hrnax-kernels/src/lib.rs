//! Clean-room Metal 4 NAX and vectorized SIMD kernels for `hrnax-v1` (`DESIGN-hrnax.md`, `HR-D11`).
//!
//! Provides:
//! - Fused full-row orthogonal rotation (`rms_hfull`, `hfull_only`, `mid_softcap_hfull`)
//! - Dense `T8` (`int8_t`) and `T4` (`int4b_format`) decode (strict 0-ULP row invariance) and
//!   NAX `matmul2d` prefill (with automatic `HwClass::Simd` fallback)
//! - Routed MoE `T4` (Candidate A) and `T8` (Candidate B) bucketed decode (zero host sync,
//!   strict 0-ULP row invariance even with shared experts) and sorted prefill (`Nax` and `Simd`).

#![forbid(unsafe_code)]

pub mod api;
pub mod class;
pub mod defs;
pub mod dense;
pub mod error;
pub mod n0;
pub mod n0_dense;
pub mod native;
pub mod rotate;
pub mod routed;
pub mod split;

pub use api::{
    DecodeBuckets, HfullGroup, HrnaxDenseLinear, HrnaxExpertBank, HrnaxKernels, HrnaxRouted,
    HrnaxSplitExpertBank, HrnaxSplitProj, HrnaxT6DenseLinear, HrnaxZipfHead, HwClass, KernelOpts,
    MoeConvSlice, Phase, PrefillMoeI8Mode, RotatedInput, WaveProj,
};
pub use error::{KernelError, Result};
pub use hrnax_format::{BaseExpertCodec, Tier};
pub use n0::{N0Buckets, N0PrefillCfg, N0Tiles, NativeExpertMat, NativeFmt};
pub use n0_dense::{Bf16DenseLinear, Bf16Proj};
pub use native::{
    MXFP8_HALF_TILE_MAX_SPAN, Mxfp8Scan, NATIVE_PREFILL_64X64_CFG, NATIVE_PREFILL_CFG,
    NativeExpertBank, mxfp8_scan_scales, native_prefill_planes, nvfp4_check_scales,
    nvfp4_global_scales,
};
pub use routed::{DECODE_BUCKET_CAP, MAX_EXPERTS, MAX_TOPK, sort_slots};
