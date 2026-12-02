//! Mean pooling, Matryoshka truncation (`64..=768`), and FP32 L2 normalization.

use crate::error::{Eg2Error, Result};

/// Minimum Matryoshka output dimension for full EmbeddingGemma 2 (`64..=768`).
pub const MIN_MATRYOSHKA_DIM: usize = 64;

/// Default full output dimension for EmbeddingGemma 2.
pub const DEFAULT_EMBEDDING_DIM: usize = 768;

/// Validates requested Matryoshka output dimensions against the model's `embedding_dim`.
pub fn validate_matryoshka_dims(dims: usize, embedding_dim: usize) -> Result<()> {
    let min_dim = MIN_MATRYOSHKA_DIM.min(embedding_dim);
    if dims < min_dim || dims > embedding_dim {
        return Err(Eg2Error::InvalidInput(format!(
            "requested embedding dimensions {dims} outside valid range {min_dim}..={embedding_dim}"
        )));
    }
    Ok(())
}

/// FP32 mask-aware mean pooling over `[B, L, D] -> [B, D]`.
///
/// Sums valid tokens `0..seq_lens[b]` (inclusive of `<bos>`, prompt prefix, and `<eos>`) in FP32
/// and divides by `max(seq_lens[b] as f32, 1e-9)`.
pub fn mean_pool_cpu(
    hidden: &[f32],
    seq_lens: &[u32],
    batch: usize,
    seq_len: usize,
    dim: usize,
) -> Vec<f32> {
    assert_eq!(seq_lens.len(), batch);
    assert_eq!(hidden.len(), batch * seq_len * dim);
    let mut out = vec![0.0f32; batch * dim];
    for (b, &raw_len) in seq_lens.iter().enumerate() {
        let valid = (raw_len as usize).min(seq_len);
        let denom = (valid as f32).max(1e-9f32);
        let o_base = b * dim;
        for t in 0..valid {
            let x_base = (b * seq_len + t) * dim;
            for d in 0..dim {
                out[o_base + d] += hidden[x_base + d];
            }
        }
        for d in 0..dim {
            out[o_base + d] /= denom;
        }
    }
    out
}

/// Slices each pooled `[full_dim]` vector to `..target_dims` and L2-normalizes in FP32
/// (`v / max(||v||_2, 1e-12)`).
pub fn matryoshka_l2_normalize(
    pooled: &[f32],
    batch: usize,
    full_dim: usize,
    target_dims: usize,
) -> Result<Vec<Vec<f32>>> {
    if target_dims == 0 || target_dims > full_dim {
        return Err(Eg2Error::InvalidInput(format!(
            "target_dims {target_dims} out of range 1..={full_dim}"
        )));
    }
    if pooled.len() != batch * full_dim {
        return Err(Eg2Error::InvalidInput(format!(
            "pooled buffer length {} != batch ({batch}) * full_dim ({full_dim})",
            pooled.len()
        )));
    }
    let mut out = Vec::with_capacity(batch);
    for b in 0..batch {
        let src = &pooled[b * full_dim..b * full_dim + target_dims];
        let mut norm_sq = 0.0f32;
        for &v in src {
            norm_sq += v * v;
        }
        let inv = 1.0f32 / norm_sq.sqrt().max(1e-12f32);
        out.push(src.iter().map(|&v| v * inv).collect());
    }
    Ok(out)
}

/// Cosine similarity between two equal-length FP32 vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    (dot / denom) as f32
}

/// Maximum absolute elementwise difference between two equal-length FP32 slices.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}
