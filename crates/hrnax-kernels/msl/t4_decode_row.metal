// From-scratch T4 per-row scaled vectorized SIMD decode/verify kernel (and HwClass::Simd prefill).
// Calls hrnax_t4_decode_tile -> 0-ULP byte-identical to hrnax_t4_decode_multi and across M.
//
// Templates: K_DIM (multiple of 128), ROWS (1/2/4/8/16), OutT (float/bfloat16_t/float16_t)
// Inputs: x (F16, [M, K]), c (F32, [M]), w (U8 packed int4b, [N, K/2]), s (F16, [N]),
//         m_dim (I32 scalar), n_dim (I32 scalar)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/16) * 128, ceil(M/ROWS), 1], group = [128, 1, 1]

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}

hrnax_t4_decode_tile<K_DIM, ROWS, OutT>(
    x,
    c,
    w,
    s,
    uint(m_dim),
    uint(n_dim),
    row_base,
    threadgroup_position_in_grid.x,
    simdgroup_index_in_threadgroup,
    thread_index_in_simdgroup,
    out);
