//! Evaluation support for Inkling 2 Mini HR-NAX: the reference capture format (`hivengine-capture-v1`),
//! agreement metrics (top-1, KL divergence, top-5, relative RMS, BF16 step census), and verdict reports.

#![forbid(unsafe_code)]

/// Whole-model agreement verdict against configured bars.
pub mod agree;
/// Reading and writing a `hivengine-capture-v1` capture.
pub mod capture;
/// Top-1, KL divergence, top-5, relative RMS, and BF16-step metrics.
pub mod metrics;
