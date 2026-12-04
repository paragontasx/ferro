//! Positional geometry for Qwen4 multimodal inference:
//! - Bilinear `pos_embed` interpolation (`align_corners = true`) in spatial-merge `2×2` block order.
//! - Axial 2D vision RoPE (`inv_freq` over `head_dim / 2`, NeoX split-half).
//! - Interleaved 3D text mRoPE (`mrope_section = [11, 11, 10]` on `Qwen4-35B-A3B`) axis map and
//!   3D position-ID builder (`[3][T]`) across mixed text + image/video spans.

use crate::error::{Qwen4Error, Result};

/// Precomputed bilinear `pos_embed` corner indices `[N_patches, 4]` and weights `[N_patches, 4]`
/// for one image/video grid in spatial-merge block order.
#[derive(Clone, Debug, PartialEq)]
pub struct PosEmbedInterp {
    /// Four flat indices into `pos_embed [S*S, hidden]` per patch.
    pub indices: Vec<u32>,
    /// Four bilinear weights summing to `1.0` per patch.
    pub weights: Vec<f32>,
}

/// Precomputed FP32 axial 2D RoPE cosine/sine tables `[N_patches, head_dim / 2]` for ViT attention.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionRopeCosSin {
    pub half_dim: usize,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

/// Computes bilinear `pos_embed` interpolation indices and weights (`align_corners = true`)
/// for a grid `[grid_t, grid_h, grid_w]` in `(gt, bh, bw, sh, sw)` spatial-merge block order.
pub fn bilinear_pos_embed_interp(
    grid_thw: [u32; 3],
    num_grid_per_side: u32,
    spatial_merge_size: u32,
) -> Result<PosEmbedInterp> {
    let [gt, gh, gw] = grid_thw;
    let m = spatial_merge_size;
    if gt == 0 || gh == 0 || gw == 0 || m == 0 || !gh.is_multiple_of(m) || !gw.is_multiple_of(m) {
        return Err(Qwen4Error::InvalidInput(format!(
            "invalid grid_thw {grid_thw:?} for spatial_merge_size {m}"
        )));
    }
    if num_grid_per_side == 0 {
        return Err(Qwen4Error::InvalidInput(
            "num_grid_per_side must be > 0".into(),
        ));
    }

    let side = num_grid_per_side as usize;
    let max_idx = side - 1;

    let axis_interp = |len: u32| -> Vec<(usize, usize, f32)> {
        (0..len as usize)
            .map(|i| {
                let coord = if len <= 1 {
                    0.0
                } else {
                    (i as f64) * (max_idx as f64) / ((len - 1) as f64)
                };
                let lo = (coord.floor() as usize).min(max_idx);
                let hi = (lo + 1).min(max_idx);
                let frac = (coord - lo as f64) as f32;
                (lo, hi, frac)
            })
            .collect()
    };

    let h_interp = axis_interp(gh);
    let w_interp = axis_interp(gw);

    let mh = (gh / m) as usize;
    let mw = (gw / m) as usize;
    let m_us = m as usize;
    let n_patches = (gt * gh * gw) as usize;

    let mut indices = Vec::with_capacity(n_patches * 4);
    let mut weights = Vec::with_capacity(n_patches * 4);

    for _t in 0..gt as usize {
        for bh in 0..mh {
            for bw in 0..mw {
                for sh in 0..m_us {
                    for sw in 0..m_us {
                        let y = bh * m_us + sh;
                        let x = bw * m_us + sw;
                        let (hf, hc, dh) = h_interp[y];
                        let (wf, wc, dw) = w_interp[x];
                        let i00 = (hf * side + wf) as u32;
                        let i01 = (hf * side + wc) as u32;
                        let i10 = (hc * side + wf) as u32;
                        let i11 = (hc * side + wc) as u32;
                        let w00 = (1.0 - dh) * (1.0 - dw);
                        let w01 = (1.0 - dh) * dw;
                        let w10 = dh * (1.0 - dw);
                        let w11 = dh * dw;
                        indices.extend_from_slice(&[i00, i01, i10, i11]);
                        weights.extend_from_slice(&[w00, w01, w10, w11]);
                    }
                }
            }
        }
    }

    Ok(PosEmbedInterp { indices, weights })
}

/// Computes FP32 axial 2D vision RoPE `(cos, sin)` tables `[N_patches, head_dim / 2]` for
/// `grid_thw` in spatial-merge `(gt, bh, bw, sh, sw)` order (`theta = 10000.0`).
///
/// For each patch at `(y, x)`:
/// - `spatial_dim = head_dim / 2`, `quarter = head_dim / 4`
/// - `inv_freq[k] = 1 / 10000^(2k / spatial_dim)` for `k in 0..quarter`
/// - First `quarter` entries use `y * inv_freq[k]`, next `quarter` use `x * inv_freq[k]`.
/// - Applied with NeoX `rotate_half` over `head_dim`.
pub fn axial_2d_rope_cos_sin(
    grid_thw: [u32; 3],
    spatial_merge_size: u32,
    head_dim: u32,
) -> Result<VisionRopeCosSin> {
    let [gt, gh, gw] = grid_thw;
    let m = spatial_merge_size;
    if gt == 0 || gh == 0 || gw == 0 || m == 0 || !gh.is_multiple_of(m) || !gw.is_multiple_of(m) {
        return Err(Qwen4Error::InvalidInput(format!(
            "invalid grid_thw {grid_thw:?} for spatial_merge_size {m}"
        )));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(Qwen4Error::InvalidInput(format!(
            "axial 2D RoPE requires head_dim divisible by 4, got {head_dim}"
        )));
    }

    let spatial_dim = (head_dim / 2) as usize;
    let quarter = spatial_dim / 2;
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|k| 1.0 / 10_000.0f64.powf((2 * k) as f64 / spatial_dim as f64))
        .collect();

    let mh = (gh / m) as usize;
    let mw = (gw / m) as usize;
    let m_us = m as usize;
    let n_patches = (gt * gh * gw) as usize;

    let mut cos = Vec::with_capacity(n_patches * spatial_dim);
    let mut sin = Vec::with_capacity(n_patches * spatial_dim);

    for _t in 0..gt as usize {
        for bh in 0..mh {
            for bw in 0..mw {
                for sh in 0..m_us {
                    for sw in 0..m_us {
                        let y = (bh * m_us + sh) as f64;
                        let x = (bw * m_us + sw) as f64;
                        for &inv in &inv_freq {
                            let (s, c) = (y * inv).sin_cos();
                            cos.push(c as f32);
                            sin.push(s as f32);
                        }
                        for &inv in &inv_freq {
                            let (s, c) = (x * inv).sin_cos();
                            cos.push(c as f32);
                            sin.push(s as f32);
                        }
                    }
                }
            }
        }
    }

    Ok(VisionRopeCosSin {
        half_dim: spatial_dim,
        cos,
        sin,
    })
}

/// Builds the per-rotary-pair axis map (`0 = T, 1 = H, 2 = W`) of length `half_rotary` for
/// interleaved 3D mRoPE (`mrope_section = [st, sh, sw]`, e.g. `[11, 11, 10]` -> 32 pairs):
/// - Start with all pairs assigned to `T (0)`.
/// - Assign `H (1)` at `j = 1, 4, 7, ... < sh * 3`.
/// - Assign `W (2)` at `j = 2, 5, 8, ... < sw * 3`.
///
/// For pure-text tokens where `pos_t == pos_h == pos_w == p`, every pair evaluates `p * inv_freq[j]`,
/// collapsing identically to 1D RoPE.
pub fn mrope_axis_map(mrope_section: [u32; 3], half_rotary: usize) -> Vec<u32> {
    let mut axes = vec![0u32; half_rotary];
    let h_limit = (mrope_section[1] as usize * 3).min(half_rotary);
    let mut j = 1usize;
    while j < h_limit {
        axes[j] = 1;
        j += 3;
    }
    let w_limit = (mrope_section[2] as usize * 3).min(half_rotary);
    let mut j = 2usize;
    while j < w_limit {
        axes[j] = 2;
        j += 3;
    }
    axes
}

/// Computes Qwen4 3D mRoPE position IDs `[pos_t, pos_h, pos_w]` (each of length `token_ids.len()`)
/// plus the next text `rope_pos` after this prompt segment.
///
/// Matches Qwen4 / Qwen3.5 `get_rope_index`:
/// - Text tokens advance `current_pos` by `1` with `(p, p, p)`.
/// - Each contiguous span of `image_token_id` (or `video_token_id`) matching `grids[k]` with
///   `[gt, gh, gw]` occupies `gt * (gh / merge) * (gw / merge)` tokens with
///   `(current_pos + t, current_pos + r, current_pos + c)` in `(t, r, c)` row-major order,
///   then advances `current_pos` by `max(gt, gh / merge, gw / merge)`.
pub fn compute_3d_position_ids(
    token_ids: &[u32],
    image_token_id: Option<u32>,
    video_token_id: Option<u32>,
    image_grids: &[[u32; 3]],
    spatial_merge_size: u32,
    start_rope_pos: u32,
) -> Result<([Vec<u32>; 3], u32)> {
    let n = token_ids.len();
    let mut pos_t = Vec::with_capacity(n);
    let mut pos_h = Vec::with_capacity(n);
    let mut pos_w = Vec::with_capacity(n);

    let mut cur_pos = start_rope_pos;
    let mut grid_idx = 0usize;
    let mut i = 0usize;

    while i < n {
        let tok = token_ids[i];
        let is_vis = image_token_id == Some(tok) || video_token_id == Some(tok);
        if !is_vis {
            pos_t.push(cur_pos);
            pos_h.push(cur_pos);
            pos_w.push(cur_pos);
            cur_pos += 1;
            i += 1;
            continue;
        }

        let grid = *image_grids.get(grid_idx).ok_or_else(|| {
            Qwen4Error::InvalidInput(format!(
                "prompt contains more vision spans than provided image_grids ({})",
                image_grids.len()
            ))
        })?;
        grid_idx += 1;

        let [gt, gh, gw] = grid;
        if spatial_merge_size == 0
            || !gh.is_multiple_of(spatial_merge_size)
            || !gw.is_multiple_of(spatial_merge_size)
        {
            return Err(Qwen4Error::InvalidInput(format!(
                "invalid image grid {grid:?} for spatial_merge_size {spatial_merge_size}"
            )));
        }
        let mh = gh / spatial_merge_size;
        let mw = gw / spatial_merge_size;
        let span_len = (gt * mh * mw) as usize;

        if i + span_len > n {
            return Err(Qwen4Error::InvalidInput(format!(
                "vision span {grid_idx} expects {span_len} placeholder tokens at offset {i}, but only {} remain",
                n - i
            )));
        }
        for (off, &t_id) in token_ids[i..i + span_len].iter().enumerate() {
            if t_id != tok {
                return Err(Qwen4Error::InvalidInput(format!(
                    "vision span {grid_idx} expected {span_len} consecutive placeholder tokens, broke at offset {off}"
                )));
            }
        }

        for t in 0..gt {
            for r in 0..mh {
                for c in 0..mw {
                    pos_t.push(cur_pos + t);
                    pos_h.push(cur_pos + r);
                    pos_w.push(cur_pos + c);
                }
            }
        }
        cur_pos += gt.max(mh).max(mw);
        i += span_len;
    }

    if grid_idx != image_grids.len() {
        return Err(Qwen4Error::InvalidInput(format!(
            "consumed {grid_idx} vision spans but {} image_grids were provided",
            image_grids.len()
        )));
    }

    Ok(([pos_t, pos_h, pos_w], cur_pos))
}
