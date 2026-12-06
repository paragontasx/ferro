//! Full `f64` reference weight reconstruction and projection for EXL3 and EXLR8.

use half::f16;

use crate::codebook::Codebook;
use crate::hadamard::{hadamard128_blocks_f64, hadamard128_in_place_f64};
use crate::tile::decode_matrix_inner_f16;

/// Reconstructs the public weight matrix `W = diag(suh) * H128 * inner * H128 * diag(svh)` (`[in_f][out_f]`).
pub fn reconstruct_public_weight_f64(
    trellis: &[u16],
    in_f: usize,
    out_f: usize,
    n: usize,
    cb: Codebook,
    suh: &[f16],
    svh: &[f16],
) -> Vec<f64> {
    assert!(in_f.is_multiple_of(128) && out_f.is_multiple_of(128));
    assert_eq!(suh.len(), in_f);
    assert_eq!(svh.len(), out_f);

    let inner = decode_matrix_inner_f16(trellis, in_f, out_f, n, cb);
    let mut w: Vec<f64> = inner.into_iter().map(|v| f64::from(v.to_f32())).collect();

    // Left Hadamard over 128-row blocks for each column.
    let mut col_buf = [0.0f64; 128];
    for c in 0..out_f {
        for blk in 0..in_f / 128 {
            let base_r = blk * 128;
            for r in 0..128 {
                col_buf[r] = w[(base_r + r) * out_f + c];
            }
            hadamard128_in_place_f64(&mut col_buf);
            for r in 0..128 {
                w[(base_r + r) * out_f + c] = col_buf[r] * f64::from(suh[base_r + r].to_f32());
            }
        }
    }

    // Right Hadamard over 128-column blocks for each row, then svh.
    for r in 0..in_f {
        let row_slice = &mut w[r * out_f..(r + 1) * out_f];
        hadamard128_blocks_f64(row_slice);
        for (val, &s) in row_slice.iter_mut().zip(svh.iter()) {
            *val *= f64::from(s.to_f32());
        }
    }

    w
}

/// Reference projection `y = (H128(x * suh) @ inner)` followed by `H128(z) * svh`.
#[allow(clippy::too_many_arguments)]
pub fn project_f64(
    x: &[f64],
    m: usize,
    in_f: usize,
    out_f: usize,
    trellis: &[u16],
    n: usize,
    cb: Codebook,
    suh: &[f16],
    svh: &[f16],
) -> Vec<f64> {
    project_inner_f64(x, m, in_f, out_f, trellis, n, cb, suh, svh, false)
}

/// Reference projection matching hardware `F16` NAX inputs (`x_rot` rounded to `f16` before GEMM).
#[allow(clippy::too_many_arguments)]
pub fn project_f16_xrot_f64(
    x: &[f64],
    m: usize,
    in_f: usize,
    out_f: usize,
    trellis: &[u16],
    n: usize,
    cb: Codebook,
    suh: &[f16],
    svh: &[f16],
) -> Vec<f64> {
    project_inner_f64(x, m, in_f, out_f, trellis, n, cb, suh, svh, true)
}

#[allow(clippy::too_many_arguments)]
fn project_inner_f64(
    x: &[f64],
    m: usize,
    in_f: usize,
    out_f: usize,
    trellis: &[u16],
    n: usize,
    cb: Codebook,
    suh: &[f16],
    svh: &[f16],
    quantize_xrot_f16: bool,
) -> Vec<f64> {
    assert_eq!(x.len(), m * in_f);
    assert!(in_f.is_multiple_of(128) && out_f.is_multiple_of(128));
    assert_eq!(suh.len(), in_f);
    assert_eq!(svh.len(), out_f);

    let inner = decode_matrix_inner_f16(trellis, in_f, out_f, n, cb);
    let inner_f64: Vec<f64> = inner.into_iter().map(|v| f64::from(v.to_f32())).collect();

    let mut x_rot = vec![0.0f64; in_f];
    let mut z_buf = vec![0.0f64; out_f];
    let mut y = vec![0.0f64; m * out_f];

    for row in 0..m {
        let src = &x[row * in_f..(row + 1) * in_f];
        for (dst, (&xv, &sv)) in x_rot.iter_mut().zip(src.iter().zip(suh.iter())) {
            *dst = xv * f64::from(sv.to_f32());
        }
        hadamard128_blocks_f64(&mut x_rot);
        if quantize_xrot_f16 {
            for xr in &mut x_rot {
                *xr = f64::from(f16::from_f32(*xr as f32).to_f32());
            }
        }

        z_buf.fill(0.0);
        for (k, &xk) in x_rot.iter().enumerate() {
            let w_row = &inner_f64[k * out_f..(k + 1) * out_f];
            for (z, &w) in z_buf.iter_mut().zip(w_row.iter()) {
                *z += xk * w;
            }
        }

        hadamard128_blocks_f64(&mut z_buf);
        let dst = &mut y[row * out_f..(row + 1) * out_f];
        for (out_v, (&zv, &sv)) in dst.iter_mut().zip(z_buf.iter().zip(svh.iter())) {
            *out_v = zv * f64::from(sv.to_f32());
        }
    }

    y
}
