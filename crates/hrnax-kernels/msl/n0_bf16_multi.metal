// From-scratch fused multi-projection dense BF16 decode/verify kernel: N0D_COUNT (2..8)
// projections sharing (K_DIM, ROWS, XT), each with its own input x_i and output dtype OutT_i,
// in ONE dispatch. The owning projection is picked once per threadgroup from compile-time 16-row
// tile bounds; the work is n0d_tile, so outputs are 0-ULP identical to one n0_bf16_row launch
// per projection.
//
// Header macro: N0D_COUNT (2..8)
// Templates: K_DIM, ROWS, XT, N0..N{C-1}, OutT0..OutT{C-1}
// Inputs: x0, w0, ..., x{C-1}, w{C-1}, m_dim (I32)
// Outputs: out0 .. out{C-1}
// Launch: grid = [sum(ceil(Ni/16)) * 128, ceil(M/ROWS), 1], group = [128, 1, 1]

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}
const uint tg_x = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint m_u = uint(m_dim);

constexpr uint B0 = (uint(N0) + 15u) / 16u;
constexpr uint B1 = B0 + (uint(N1) + 15u) / 16u;
#if N0D_COUNT >= 3
constexpr uint B2 = B1 + (uint(N2) + 15u) / 16u;
#endif
#if N0D_COUNT >= 4
constexpr uint B3 = B2 + (uint(N3) + 15u) / 16u;
#endif
#if N0D_COUNT >= 5
constexpr uint B4 = B3 + (uint(N4) + 15u) / 16u;
#endif
#if N0D_COUNT >= 6
constexpr uint B5 = B4 + (uint(N5) + 15u) / 16u;
#endif
#if N0D_COUNT >= 7
constexpr uint B6 = B5 + (uint(N6) + 15u) / 16u;
#endif

if (tg_x < B0) {
  n0d_tile<K_DIM, ROWS, XT, OutT0>(x0, w0, m_u, uint(N0), row_base, tg_x, sg, lane, out0);
} else if (tg_x < B1) {
  n0d_tile<K_DIM, ROWS, XT, OutT1>(x1, w1, m_u, uint(N1), row_base, tg_x - B0, sg, lane, out1);
}
#if N0D_COUNT >= 3
else if (tg_x < B2) {
  n0d_tile<K_DIM, ROWS, XT, OutT2>(x2, w2, m_u, uint(N2), row_base, tg_x - B1, sg, lane, out2);
}
#endif
#if N0D_COUNT >= 4
else if (tg_x < B3) {
  n0d_tile<K_DIM, ROWS, XT, OutT3>(x3, w3, m_u, uint(N3), row_base, tg_x - B2, sg, lane, out3);
}
#endif
#if N0D_COUNT >= 5
else if (tg_x < B4) {
  n0d_tile<K_DIM, ROWS, XT, OutT4>(x4, w4, m_u, uint(N4), row_base, tg_x - B3, sg, lane, out4);
}
#endif
#if N0D_COUNT >= 6
else if (tg_x < B5) {
  n0d_tile<K_DIM, ROWS, XT, OutT5>(x5, w5, m_u, uint(N5), row_base, tg_x - B4, sg, lane, out5);
}
#endif
#if N0D_COUNT >= 7
else if (tg_x < B6) {
  n0d_tile<K_DIM, ROWS, XT, OutT6>(x6, w6, m_u, uint(N6), row_base, tg_x - B5, sg, lane, out6);
}
#endif
#if N0D_COUNT >= 8
else {
  n0d_tile<K_DIM, ROWS, XT, OutT7>(x7, w7, m_u, uint(N7), row_base, tg_x - B6, sg, lane, out7);
}
#endif
