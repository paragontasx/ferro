// Standalone output Hadamard + svh scaling: Y[m, n] = H128(Z[m, n]) * svh[n] -> OutT [M, N]
// Inputs: z (F32 [M, N]), svh (F16 [N]), m_dim (I32), n_dim (I32)
// Outputs: out (F16 or F32 [M, N])
// Launch: grid = [N / 4, M, 1] with group = [128, 1, 1] -> Wait: each thread handles 4 elements => 32 threads per H128 block.

const uint n_blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint row = thread_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;

if (row < uint(m_dim) && n_blk < uint(n_dim) / 128u) {
  const uint base = n_blk * 128u + lane * 4u;
  const uint row_off = row * uint(n_dim) + base;
  float4 v = *(const device float4*)(z + row_off);
  exl3_h128_sg(v, lane);
  const half4 sv = *(const device half4*)(svh + base);
  v *= float4(sv);
  if constexpr (metal::is_same_v<OutT, half>) {
    *(device half4*)(out + row_off) = half4(v);
  } else {
    *(device float4*)(out + row_off) = v;
  }
}
