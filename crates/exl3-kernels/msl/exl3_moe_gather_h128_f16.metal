// Bucketed sorted gather + H128(x * suh) -> F16 [total_slots, k_dim] for Metal 4 NAX MoE prefill.
// Template params: TOP_K, X_PER_SLOT (0|1), InT
// Inputs: x (InT), suh_bank (F16), expert_meta (U32 [E*8]), active_experts (U32 [total_slots]),
//         b_slots (U32 [total_slots]), k_dim (I32)
// Outputs: x_sorted_f16 (F16 [total_slots, k_dim])
// Launch: grid = [ceil((k_dim/128)/4) * 128, total_slots, 1], group = [128, 1, 1]

const uint k_blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint pos = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;

if (k_blk < uint(k_dim) / 128u) {
  const uint slot = b_slots[pos];
  const uint src_row = (X_PER_SLOT == 1) ? slot : (slot / uint(TOP_K));
  const uint eid = active_experts[slot];
  const uint m_base = eid * 8u;
  const ulong suh_off = ulong(expert_meta[m_base + 2u]) | (ulong(expert_meta[m_base + 3u]) << 32);

  const uint base = k_blk * 128u + lane * 4u;
  const half4 sv = *(const device half4*)(suh_bank + suh_off + base);
  const device InT* xp = x + ulong(src_row) * ulong(k_dim) + ulong(base);
  float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3])) * float4(sv);
  exl3_h128_sg(v, lane);
  *(device half4*)(x_sorted_f16 + ulong(pos) * ulong(k_dim) + ulong(base)) = half4(v);
}
