//! Generic GPU operations the Inkling 2 forward and drafter need: plain-weight matmul, norms,
//! the BF16 sigmoid and SiLU, causal conv, depth attention, tanh softcap, L2 clip, gathers, means,
//! small top-k, vocab top-k, argmax, slot sort, cast, add, scale, and copy. Each has a CPU twin in
//! [`cpu`] with the same arithmetic.
//!
//! One kernel family per operation and one arithmetic at every row count: a value's bytes never
//! depend on how many rows share a launch.

#![forbid(unsafe_code)]

pub mod argmax;
pub mod bidir_attn;
pub mod conv;
pub mod cpu;
mod ctx;
pub mod depth;
pub mod elementwise;
pub mod error;
pub mod gather;
pub mod l2clip;
pub mod matmul;
pub mod norm;
pub mod q8_g64;
pub mod q_affine;
pub mod softcap;
pub mod sort;
pub mod topk;

pub use bidir_attn::{BIDIR_ATTN_MAX_HEAD_DIM, BidirAttnParams};
pub use cpu::{SIGMOID_CANDIDATE, SigmoidCandidate};
pub use ctx::{Ops, PlainWeight};
pub use depth::{DEPTH_MAX_BLOCKS, DEPTH_MAX_QUERIES};
pub use elementwise::elementwise_body_silu;
pub use error::{OpsError, Result};
pub use q_affine::{
    PackedQAffine, PackedQAffineMoe, QAffineBits, QAffineGroup, QAffineMoeInput, QAffineMoeWeight,
    QAffineWeight, pack_q_affine, pack_q_affine_moe,
};
pub use q8_g64::{PackedQ8G64, Q8_G64_GROUP_SIZE, Q8G64Weight};
