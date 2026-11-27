// From-scratch Gate N0 dense BF16 decode/verify row kernel.
// Templates: K_DIM (multiple of 128), ROWS (1, 2, 4, 8, 16), XT (half or bfloat), OutT
// Inputs: x (XT, [M, K]), w (U8 = BF16 bits, [N, K]), m_dim, n_dim (I32)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/16) * 128, ceil(M/ROWS), 1], group = [128, 1, 1]

constexpr uint STEPS = uint(K_DIM / 128);
const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}
const uint cnt = min(uint(ROWS), uint(m_dim) - row_base);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_lane = lane & 7u;
const uint n_u = uint(n_dim);
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + (lane >> 3);
const uint n_safe = min(n, n_u - 1u);

const device uint8_t* wp = w + ulong(n_safe) * ulong(K_DIM) * 2ul + sub_lane * 32u;
const device XT* x_lane = x + ulong(row_base) * ulong(K_DIM) + sub_lane * 16u;

float acc[ROWS];
uint x_off[ROWS];
#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  acc[r] = 0.0f;
  x_off[r] = (r < cnt) ? r * uint(K_DIM) : 0u;
}
for (uint st = 0u; st < STEPS; ++st) {
  const device uint4* wq = reinterpret_cast<const device uint4*>(wp + st * 256u);
  const uint4 w0 = wq[0];
  const uint4 w1 = wq[1];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    n0_bf16_row_step<XT>(w0, w1, x_lane + x_off[r] + st * 128u, acc[r]);
  }
}
#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  if (r < cnt) {
    float d = acc[r];
    d += simd_shuffle_xor(d, 1u);
    d += simd_shuffle_xor(d, 2u);
    d += simd_shuffle_xor(d, 4u);
    if (sub_lane == 0u && n < n_u) {
      out[ulong(row_base + r) * ulong(n_u) + ulong(n)] = OutT(d);
    }
  }
}
