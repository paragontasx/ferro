// Dense & MoE input H128 rotation in F32 (`X_rot = H128(X * suh)` -> float).
// If `IS_MOE == 0`: x is F16 [M, K], suh is F16 [K], out is F32 [M, K]. Launch grid=[(K/128/4)*128, M, 1].
// If `IS_MOE == 1`: x is F16 [M, K], suh_bank is F16 [...], expert_meta is U32 [E*8],
//   active_experts is I32 [M, TOP_K], out is F32 [M * TOP_K, K].
//   Launch grid = [(K/128/4)*128, M * TOP_K, 1], group = [128, 1, 1].

const uint k_blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint row_slot = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;

if (k_blk < uint(k_dim) / 128u) {
  const uint base = k_blk * 128u + lane * 4u;
  uint row = row_slot;
  ulong suh_off = 0ul;
  if constexpr (IS_MOE == 1) {
    row = row_slot / uint(TOP_K);
    const uint slot = row_slot % uint(TOP_K);
    const int eid = active_experts[row * uint(TOP_K) + slot];
    const uint m_base = uint(eid) * 8u;
    suh_off = ulong(expert_meta[m_base + 2u]) | (ulong(expert_meta[m_base + 3u]) << 32);
  }
  const half4 sv = *(const device half4*)(suh + suh_off + base);
  const half4 xv = *(const device half4*)(x + ulong(row) * ulong(k_dim) + base);
  float4 v = float4(xv) * float4(sv);
  exl3_h128_sg(v, lane);
  *(device float4*)(x_rot + ulong(row_slot) * ulong(k_dim) + base) = v;
}
