// Multi-dtype Dense & MoE input H128 rotation in F32 (`X_rot = H128(X * suh)` -> float).
// Template params: IS_MOE (0|1), TOP_K, X_PER_SLOT (0: row = row_slot / TOP_K, 1: row = row_slot), InT
// Launch grid = [((K/128)/4)*128, total_rows, 1], group = [128, 1, 1].

const uint k_blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint row_slot = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;

if (k_blk < uint(k_dim) / 128u) {
  const uint base = k_blk * 128u + lane * 4u;
  uint row = row_slot;
  ulong suh_off = 0ul;
  if constexpr (IS_MOE == 1) {
    const uint act_row = row_slot / uint(TOP_K);
    const uint act_slot = row_slot % uint(TOP_K);
    if constexpr (X_PER_SLOT == 0) {
      row = act_row;
    } else {
      row = row_slot;
    }
    const uint eid = active_experts[act_row * uint(TOP_K) + act_slot];
    const uint m_base = eid * 8u;
    suh_off = ulong(expert_meta[m_base + 2u]) | (ulong(expert_meta[m_base + 3u]) << 32);
  }
  const half4 sv = *(const device half4*)(suh + suh_off + base);
  const device InT* xp = x + ulong(row) * ulong(k_dim) + ulong(base);
  float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3])) * float4(sv);
  exl3_h128_sg(v, lane);
  *(device float4*)(x_rot + ulong(row_slot) * ulong(k_dim) + ulong(base)) = v;
}
