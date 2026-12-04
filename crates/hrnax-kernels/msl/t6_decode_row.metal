// Clean-room T6 per-row dense decode/verify kernel (`q6 = 4*q_hi(i4) + q_lo(u2)`).
// Strict 0-ULP row invariance across ROWS = 1 / 2 / 4 / 8 / 16.
//
// Templates: K_DIM (multiple of 128), ROWS (1/2/4/8/16), OutT (float/bfloat16_t/float16_t)
// Inputs: x (F16, [M, K]), c (F32, [M]), w_hi (U8 [N, K/2]), w_lo (U8 [N, K/4]),
//         s (F16, [N]), m_dim (I32), n_dim (I32)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/16) * 128, ceil(M/ROWS), 1], group = [128, 1, 1]

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}

hrnax_t6_decode_tile<K_DIM, ROWS, OutT>(
    x,
    c,
    w_hi,
    w_lo,
    s,
    uint(m_dim),
    uint(n_dim),
    row_base,
    threadgroup_position_in_grid.x,
    simdgroup_index_in_threadgroup,
    thread_index_in_simdgroup,
    out);
