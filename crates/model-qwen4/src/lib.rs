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
pub mod bill;
pub mod config;
pub mod error;
pub mod ple_hash;
pub mod toypack;
pub mod twin;
pub mod weights;

pub use admit::{
    AdmissionReport, AdmitOpts, Dialect, ExpertLayout, PleFormat, PleSource, PleTableLayout,
    WeightFormat, admit_dir, admit_pack,
};
pub use bill::{
    GIB, KvDtype, MIB, PleMode, Qwen4Bill, Qwen4BillParams, Qwen4WeightBytes, bill_dir,
    bill_from_report, compute_bill, kv_and_indexer_bytes_per_slot, recurrent_state_bytes_per_slot,
};
pub use config::{
    LayerType, OutputGateType, QuantizationConfig, QuantizationSpec, Qwen4Config, TextConfig,
    VisionConfig,
};
pub use error::{Qwen4Error, Result};
pub use ple_hash::{
    PleHashParams, PleHashState, SplitMix64, is_prime_u64, next_primes, shift_right_ignore_eos,
};
pub use toypack::{
    ToyPack, ToyPackKind, generate_toy_pack, write_external_ple_bf16, write_external_ple_q8,
    write_toy_pack_into,
};
pub use twin::{TwinModel, TwinState, argmax, max_abs_diff};
