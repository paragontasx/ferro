// From-scratch dense BF16 decode/verify kernel (one projection), on n0d_tile.
// Templates: K_DIM (multiple of 128), ROWS (1, 2, 4, 8, 16), XT (bfloat or half), OutT
// Inputs: x (XT, [M, K]), w (U8 = BF16 bits, [N, K]), m_dim, n_dim (I32)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/16) * 128, ceil(M/ROWS), 1], group = [128, 1, 1]

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}
n0d_tile<K_DIM, ROWS, XT, OutT>(x, w, uint(m_dim), uint(n_dim), row_base,
                                threadgroup_position_in_grid.x, simdgroup_index_in_threadgroup,
                                thread_index_in_simdgroup, out);
