// From-scratch fused multi-linear T8 decode/verify kernel.
// Fuses HRNAX_MULTI_COUNT (2..=5) T8 projections sharing (K_DIM, ROWS, OutT) into ONE Metal
// dispatch, supporting both shared (x_rot, c) and per-projection (x_rot_i, c_i) inputs.
// Selects the owning projection once per threadgroup via compile-time 16-row tile boundaries
// then calls hrnax_t8_decode_tile -> 0-ULP byte-identical to sequential t8_decode_row.
//
// Header macro: HRNAX_MULTI_COUNT (2, 3, 4, or 5)
// Templates: K_DIM, ROWS, OutT, N0, N1 [, N2 [, N3 [, N4]]]
// Inputs: x0, c0, w0, s0, ..., x{C-1}, c{C-1}, w{C-1}, s{C-1}, m_dim (I32 scalar)
// Outputs: out0, ..., out{C-1}
// Launch: grid = [sum(ceil(Ni/16)) * 128, ceil(M/ROWS), 1], group = [128, 1, 1]

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}

constexpr uint B0 = (uint(N0) + 15u) / 16u;
#if HRNAX_MULTI_COUNT >= 3
constexpr uint B1 = B0 + (uint(N1) + 15u) / 16u;
#endif
#if HRNAX_MULTI_COUNT >= 4
constexpr uint B2 = B1 + (uint(N2) + 15u) / 16u;
#endif
#if HRNAX_MULTI_COUNT >= 5
constexpr uint B3 = B2 + (uint(N3) + 15u) / 16u;
#endif

const uint tg_x = threadgroup_position_in_grid.x;
const device half* x_sel;
const device float* c_sel;
const device uint8_t* w_sel;
const device half* s_sel;
device OutT* out_sel;
uint n_u;
uint local_tg;

if (tg_x < B0) {
  x_sel = x0;
  c_sel = c0;
  w_sel = w0;
  s_sel = s0;
  out_sel = out0;
  n_u = uint(N0);
  local_tg = tg_x;
}
#if HRNAX_MULTI_COUNT == 2
else {
  x_sel = x1;
  c_sel = c1;
  w_sel = w1;
  s_sel = s1;
  out_sel = out1;
  n_u = uint(N1);
  local_tg = tg_x - B0;
}
#elif HRNAX_MULTI_COUNT == 3
else if (tg_x < B1) {
  x_sel = x1;
  c_sel = c1;
  w_sel = w1;
  s_sel = s1;
  out_sel = out1;
  n_u = uint(N1);
  local_tg = tg_x - B0;
} else {
  x_sel = x2;
  c_sel = c2;
  w_sel = w2;
  s_sel = s2;
  out_sel = out2;
  n_u = uint(N2);
  local_tg = tg_x - B1;
}
#elif HRNAX_MULTI_COUNT == 4
else if (tg_x < B1) {
  x_sel = x1;
  c_sel = c1;
  w_sel = w1;
  s_sel = s1;
  out_sel = out1;
  n_u = uint(N1);
  local_tg = tg_x - B0;
} else if (tg_x < B2) {
  x_sel = x2;
  c_sel = c2;
  w_sel = w2;
  s_sel = s2;
  out_sel = out2;
  n_u = uint(N2);
  local_tg = tg_x - B1;
} else {
  x_sel = x3;
  c_sel = c3;
  w_sel = w3;
  s_sel = s3;
  out_sel = out3;
  n_u = uint(N3);
  local_tg = tg_x - B2;
}
#elif HRNAX_MULTI_COUNT == 5
else if (tg_x < B1) {
  x_sel = x1;
  c_sel = c1;
  w_sel = w1;
  s_sel = s1;
  out_sel = out1;
  n_u = uint(N1);
  local_tg = tg_x - B0;
} else if (tg_x < B2) {
  x_sel = x2;
  c_sel = c2;
  w_sel = w2;
  s_sel = s2;
  out_sel = out2;
  n_u = uint(N2);
  local_tg = tg_x - B1;
} else if (tg_x < B3) {
  x_sel = x3;
  c_sel = c3;
  w_sel = w3;
  s_sel = s3;
  out_sel = out3;
  n_u = uint(N3);
  local_tg = tg_x - B2;
} else {
  x_sel = x4;
  c_sel = c4;
  w_sel = w4;
  s_sel = s4;
  out_sel = out4;
  n_u = uint(N4);
  local_tg = tg_x - B3;
}
#endif

hrnax_t8_decode_tile<K_DIM, ROWS, OutT>(
    x_sel,
    c_sel,
    w_sel,
    s_sel,
    uint(m_dim),
    n_u,
    row_base,
    local_tg,
    simdgroup_index_in_threadgroup,
    thread_index_in_simdgroup,
    out_sel);
