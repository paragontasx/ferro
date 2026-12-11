//! Qwen4 (`Qwen4-35B-A3B`) configuration, multi-dialect pack admission, preflight memory bill,
//! PLE n-gram hashing, synthetic toy packs, and clean-room FP32 CPU reference twin.
//!
//! Covers all verified architectural blocks from `plans/PLAN-qwen4-35b-a3b.md`:
//! - 4-stream Hyper-Connections (`hc_norm`, low-rank mix, residual injection, final mixer)
//! - Gated DeltaNet linear attention (causal conv1d, FP32 L2 norm, delta-rule recurrence,
//!   gated RMSNorm without `+1.0`)
//! - Qwen Sparse Attention — QSA (chunked `(Q, gate)` projection, partial RoPE, dense causal GQA
//!   for `L <= budget`, compressed MQA indexer top-k groups + unfinished tail for `L > budget`)
//! - Lossless PLE hashed n-gram embeddings (SplitMix64 + prime table + EOS-aware shifting,
//!   signed-sqrt dot gate, dilated causal conv1d, lossy `< 8`-bit refusal + `--ple-path` override)
//! - Sparse MoE + sigmoid-gated shared expert

#![forbid(unsafe_code)]

pub mod admit;
#[doc(hidden)]
pub mod bench_synth;
pub mod bill;
pub mod config;
pub mod deltanet;
pub mod error;
pub mod gpu;
pub mod gpu_weights;
pub mod hc;
pub mod layer;
pub mod model;
pub mod moe;
pub mod ple;
pub mod ple_hash;
pub mod qsa;
pub mod qsa_indexer;
pub mod state;
pub mod taps;
pub mod tentative;
pub mod toypack;
pub mod twin;
pub mod vision;
pub mod weights;
pub mod weights_hrnax;

pub use admit::{
    AdmissionReport, AdmitOpts, Dialect, ExpertLayout, PleFormat, PleSource, PleTableLayout,
    WeightFormat, admit_dir, admit_pack,
};
pub use bill::{
    Exl3TrunkMode, GIB, KvDtype, MIB, PleMode, Qwen4Bill, Qwen4BillParams, Qwen4WeightBytes,
    bill_dir, bill_from_report, compute_bill, hrnax_v6_weight_bytes, kv_and_indexer_bytes_per_slot,
    qwen4_arch_from_config, recurrent_state_bytes_per_slot,
};
pub use config::{
    LayerType, OutputGateType, QuantizationConfig, QuantizationSpec, Qwen4Config, TextConfig,
    VisionConfig,
};
pub use error::{Qwen4Error, Result};
pub use gpu_weights::{GpuEmbed, GpuExpertProj, GpuExperts, GpuLinear};
pub use hrnax_ref::{AttnTier, BaseExpertCodec, HeadTier, ModelFamily, V6Layout};
pub use model::{EncodedImage, MediaPlacement, Qwen4LoadOpts, Qwen4Model};
pub use ple::PleTable as PleHostTable;
pub use ple_hash::{
    PleHashParams, PleHashState, SplitMix64, is_prime_u64, next_primes, shift_right_ignore_eos,
};
pub use state::{
    QWEN4_CKPT_SCHEMA, QWEN4_DECODE_TOPK, Qwen4ReadoutMode, Qwen4RecurrentSnapshot, Qwen4State,
    Qwen4VocabTailStats, host_recurrent_pos,
};
pub use taps::{
    QWEN4_35B_MASK_ID, QWEN4_35B_TAP_IDS, Qwen4DraftTarget, Qwen4HotDraftHead, Qwen4TapBufs,
    Qwen4TapMode,
};
pub use tentative::{
    MAX_VERIFY_CHAIN_ROWS, MAX_VERIFY_TREE_ROWS, Qwen4BatchCommitIn, Qwen4BatchDecodeIn,
    Qwen4BatchVerifyIn, Qwen4TreeSpec, Qwen4VerifyOut, Qwen4VerifyStep,
};
pub use toypack::{
    HrnaxToyPack, ToyPack, ToyPackKind, generate_exl3_toy_pack, generate_hrnax_v6_toy_pack,
    generate_toy_pack, write_exl3_toy_pack_into, write_external_ple_bf16, write_external_ple_q8,
    write_hrnax_v6_toy_pack_into, write_toy_pack_into,
};
pub use twin::{TwinModel, TwinState, argmax, max_abs_diff};
pub use vision::{
    ImagePreprocessConfig, PosEmbedInterp, Qwen4VisionTower, RgbImage, VisionPatches,
    VisionRopeCosSin, VisionTwin, axial_2d_rope_cos_sin, bilinear_pos_embed_interp,
    compute_3d_position_ids, decode_image_bytes, merged_image_tokens, mrope_axis_map,
    preprocess_rgb, preprocess_rgb_frames, smart_resize,
};
pub use weights::{NormWeightMode, detect_norm_weight_mode};
