// Reduce Split-K partials in fixed order + H128 + svh scaling (0-ULP row invariant!).
// Template params: K_SPLITS, IS_MOE (0=dense, 1=MoE), OutT
// Inputs: part (F32 [K_SPLITS, total_rows, out_dim]), svh (F16 [...]),
//         expert_meta (U32 [E*8]), active_experts (I32 [total_rows]), total_rows (I32), n_dim (I32)
// Outputs: out (OutT [total_rows, out_dim])
// Launch: grid = [((n_dim/128)/4) * 128, total_rows, 1], group = [128, 1, 1]

const uint n_blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint row = thread_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;

if (row < uint(total_rows) && n_blk < uint(n_dim) / 128u) {
  const uint base = n_blk * 128u + lane * 4u;
  const ulong split_stride = ulong(total_rows) * ulong(n_dim);
  const ulong row_base = ulong(row) * ulong(n_dim) + ulong(base);

  float4 v = float4(0.0f);
  #pragma unroll
  for (int s = 0; s < K_SPLITS; ++s) {
    v += *(const device float4*)(part + ulong(s) * split_stride + row_base);
  }
  exl3_h128_sg(v, lane);

  ulong svh_off = 0ul;
  if constexpr (IS_MOE == 1) {
    const uint eid = active_experts[row];
    const uint m_base = eid * 8u;
    svh_off = ulong(expert_meta[m_base + 4u]) | (ulong(expert_meta[m_base + 5u]) << 32);
  }
  const half4 sv = *(const device half4*)(svh + svh_off + base);
  v *= float4(sv);
  if constexpr (metal::is_same_v<OutT, half>) {
    *(device half4*)(out + row_base) = half4(v);
  } else if constexpr (metal::is_same_v<OutT, float>) {
    *(device float4*)(out + row_base) = v;
  } else {
    device OutT* op = out + row_base;
    op[0] = OutT(v.x);
    op[1] = OutT(v.y);
    op[2] = OutT(v.z);
    op[3] = OutT(v.w);
  }
}
