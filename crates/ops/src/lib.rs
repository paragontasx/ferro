//! Generic GPU operations the Inkling 2 forward and drafter need: plain-weight matmul, norms,
//! the BF16 sigmoid and SiLU, causal conv, depth attention, tanh softcap, L2 clip, gathers, means,
//! small top-k, vocab top-k, argmax, slot sort, cast, add, scale, and copy. Each has a CPU twin in
//! [`cpu`] with the same arithmetic.
//!
//! One kernel family per operation and one arithmetic at every row count: a value's bytes never
//! depend on how many rows share a launch.

#![forbid(unsafe_code)]

pub mod argmax;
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
pub mod softcap;
pub mod sort;
pub mod topk;

pub use cpu::{SIGMOID_CANDIDATE, SigmoidCandidate};
pub use ctx::{Ops, PlainWeight};
pub use depth::{DEPTH_MAX_BLOCKS, DEPTH_MAX_QUERIES};
pub use elementwise::elementwise_body_silu;
pub use error::{OpsError, Result};
