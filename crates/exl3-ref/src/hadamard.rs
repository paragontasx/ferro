//! Orthonormal 128-point Sylvester Hadamard transform.

/// `1 / sqrt(128)`.
pub const INV_SQRT_128: f64 = 0.088_388_347_648_318_45;

/// Applies the orthonormal 128-point Sylvester Hadamard transform in-place.
pub fn hadamard128_in_place_f64(v: &mut [f64; 128]) {
    let mut h = 1;
    while h < 128 {
        for i in (0..128).step_by(h * 2) {
            for j in i..i + h {
                let x = v[j];
                let y = v[j + h];
                v[j] = x + y;
                v[j + h] = x - y;
            }
        }
        h *= 2;
    }
    for x in v.iter_mut() {
        *x *= INV_SQRT_128;
    }
}

/// Applies 128-point Hadamard transforms blockwise across `xs` (`xs.len() % 128 == 0`).
pub fn hadamard128_blocks_f64(xs: &mut [f64]) {
    assert!(xs.len().is_multiple_of(128));
    let (blocks, _) = xs.as_chunks_mut::<128>();
    for block in blocks {
        hadamard128_in_place_f64(block);
    }
}
