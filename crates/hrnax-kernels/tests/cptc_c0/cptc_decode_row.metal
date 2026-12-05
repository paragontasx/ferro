// Clean-room CPTC-NAX decode kernel body.
// Templates: K_DIM, B_BITS (2/3/4), ROWS (1/2/4/8/16), LUT_MODE (0/1/2/3), OutT
// Inputs: x (F16 [M, K]), w (U8 [N, K*B/8]), s (F16 [N]), m_dim (I32), n_dim (I32)
// Output: out (OutT [M, N])
// Launch: grid = [ceil(N/16)*128, ceil(M/ROWS), 1], group = [128, 1, 1]

threadgroup int8_t tg_lut[64];

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}

cptc_decode_tile<K_DIM, B_BITS, ROWS, LUT_MODE, OutT>(
    x,
    w,
    s,
    uint(m_dim),
    uint(n_dim),
    row_base,
    threadgroup_position_in_grid.x,
    simdgroup_index_in_threadgroup,
    thread_index_in_simdgroup,
    thread_index_in_threadgroup,
    tg_lut,
    out);
