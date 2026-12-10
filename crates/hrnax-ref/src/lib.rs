//! Pure-Rust CPU `f64` reference oracle, sub-byte packers, and `hrnax-v1` format specification.
//!
//! Single source of truth shared between Metal kernel verification (`hrnax-kernels`)
//! and the Python offline PTQ quantizer (`tools/hrnax/`).
//! Zero GPU dependencies, no threads, no `unsafe`.

#![forbid(unsafe_code)]

pub mod dl1;
pub mod native;
pub mod quant;
pub mod rng;
pub mod rotate;
pub mod spec;
pub mod zipf;

pub use dl1::{
    DL1_V2_L12_K3_BYTES, DL1_V2_L12_K4_BYTES, DL1_V4_L11_K2_BYTES, dequant_dl1_rows_f64,
    dl1_lut_bytes, matmul_dl1_row_f64, unpack_dl1_row_i8,
};
pub use quant::{
    FP4_E2M1_LUT, SplitTier, SplitTierCounts, decode_f16_le, dequant_embed_int8_row,
    dequant_row_i4, dequant_row_i8, dequant_row_t6, encode_f16_le, f16_bits_to_f64, f16_round_f32,
    f16_round_f64, f16_to_bits, matmul_fp4_f64, matmul_hrnax_f64, matmul_row_f64,
    matmul_row_t6_f64, matmul_row_t6_packed_f64, matmul_split_expert_f64, matmul_u2_f64,
    pack_fp4_e2m1_le, pack_i4_le, pack_t6_le, pack_u2_le, quantize_embed_int8, quantize_mid_i4,
    quantize_mid_i8, quantize_row_i4, quantize_row_i4_clipped, quantize_row_i8,
    quantize_row_i8_clipped, quantize_row_t6, quantize_row_t6_clipped, unpack_i4_le, unpack_t6_le,
    unpack_u2_le,
};
pub use rng::{DEFAULT_SIGN_SEED, SplitMix64, fnv1a_64, tensor_signs_f64};
pub use rotate::{
    HAD_BLOCK, full_row_inv_rotate_f64, full_row_rotate_f64, fwht_f64, rms_h128_f64, rms_hfull_f16,
    rms_hfull_f64, rms_norm_f64, row_mid_riser_scalar_f64,
};
pub use spec::{
    AttnTier, BaseExpertCodec, Category, DType, ExpertTier, HeadTier, Inkling2Arch, ModelFamily,
    PackOptions, PackSource, ProtocolProvenance, QuantizationConfig, Qwen4Arch, ResidentBudget,
    TensorSpec, V3Layout, V4Layout, V6Layout, expected_manifest, expected_manifest_qwen4_v6,
    expected_manifest_v3, expected_manifest_v4, resident_budget, resident_budget_qwen4_v6,
    resident_budget_v3, resident_budget_v4, verify_manifest_names,
};
pub use zipf::{pack_t4_pair, unpack_t4_pair, validate_vocab_perm, zipf_head_forward_f64};
