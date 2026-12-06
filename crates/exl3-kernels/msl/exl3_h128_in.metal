// Multi-dtype input H128 rotation (`X_rot = H128(X * suh)` -> half [M, K]).
// Template params: InT
// Launch grid = [((K/128)/4)*128, M, 1], group = [128, 1, 1]

const uint k_blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint row = thread_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;

if (row < uint(m_dim) && k_blk < uint(k_dim) / 128u) {
  const uint base = k_blk * 128u + lane * 4u;
  const ulong row_off = ulong(row) * ulong(k_dim) + ulong(base);
  const half4 sv = *(const device half4*)(suh + base);
  const device InT* xp = x + row_off;
  float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3])) * float4(sv);
  exl3_h128_sg(v, lane);
  *(device half4*)(x_rot + row_off) = half4(v);
}
