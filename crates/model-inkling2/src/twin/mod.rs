//! The CPU twin of the Inkling 2 text forward: plain FP64 Rust, no GPU.
//!
//! It is the oracle the GPU forward (T6, T7) is checked against, and it is itself checked against the mlx-lm
//! reference through the tiny random-weight fixture `fixtures/inkling2/` (made by hand with
//! `tools/inkling_fixture.py`). It computes in FP64 rather than through `ops::cpu`'s FP32 twins: over the tiny
//! model's 16 visits the reference's own FP32 rounding spreads chunk and token mode by 1.3e-5 relative RMS (and by
//! up to 2.4e-4 on other random draws), so an FP32 twin with another summation order would have little or no margin
//! under §11's 1e-4 bar.
//! `docs/inkling2-forward-notes.md` lists where the reference differs from plan §5.

pub mod config;
pub mod forward;
pub mod math;
pub mod trace;
pub mod weights;

pub use config::TextConfig;
pub use forward::{
    KeysIn, RowIn, State, Twin, Variant, attend_row, dynamic_conv, msg_gate, static_conv,
};
pub use trace::Trace;
pub use weights::Weights;

/// A config or weights problem.
#[derive(Debug, thiserror::Error)]
pub enum TwinError {
    #[error("twin config: {0}")]
    Config(String),
    #[error("twin weights: {0}")]
    Weights(String),
}
