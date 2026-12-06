// Standalone output Hadamard + svh scaling: Y[m, n] = H128(Z[m, n]) * svh[n] -> OutT [M, N]

const uint n_blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint row = thread_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;

if (row < uint(m_dim) && n_blk < uint(n_dim) / 128u) {
  const uint base = n_blk * 128u + lane * 4u;
  const ulong row_off = ulong(row) * ulong(n_dim) + ulong(base);
  float4 v = *(const device float4*)(z + row_off);
  exl3_h128_sg(v, lane);
  const half4 sv = *(const device half4*)(svh + base);
  v *= float4(sv);
  if constexpr (metal::is_same_v<OutT, half>) {
    *(device half4*)(out + row_off) = half4(v);
  } else if constexpr (metal::is_same_v<OutT, float>) {
    *(device float4*)(out + row_off) = v;
  } else {
    device OutT* op = out + row_off;
    op[0] = OutT(v.x);
    op[1] = OutT(v.y);
    op[2] = OutT(v.z);
    op[3] = OutT(v.w);
  }
}
