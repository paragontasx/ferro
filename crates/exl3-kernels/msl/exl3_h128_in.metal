// Standalone 128-point Hadamard input/output helpers for Decode-Once Prefill.
// Kernel 1 (`exl3_h128_in`): X_rot[m, k] = H128(X[m, k] * suh[k]) -> half [M, K]
// Inputs: x (F16 or F32 [M, K]), suh (F16 [K]), m_dim (I32), k_dim (I32)
// Outputs: x_rot (F16 [M, K])
// Launch: grid = [(K/128) * 32, M, 1], group = [128, 1, 1] (or [32, 1, 1])

const uint k_blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint row = thread_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;

if (row < uint(m_dim) && k_blk < uint(k_dim) / 128u) {
  const uint base = k_blk * 128u + lane * 4u;
  const uint row_off = row * uint(k_dim) + base;
  const half4 sv = *(const device half4*)(suh + base);
  const half4 xv = *(const device half4*)(x + row_off);
  float4 v = float4(xv) * float4(sv);
  exl3_h128_sg(v, lane);
  *(device half4*)(x_rot + row_off) = half4(v);
}
