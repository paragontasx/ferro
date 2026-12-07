// High-occupancy Split-K unified multi-rate MoE GEMV/GEMM kernel body.
// Template params: K_SPLITS, K_MODE (0|2|3|4|5|6|7|8), CB_MODE (-1|0|1|2|3)
// Inputs: x_rot (F32 [total_slots, in_dim]), trellis_bank (U32), expert_meta (U32 [E*8]),
//         active_experts (I32 [total_slots]), in_dim (I32), out_dim (I32), total_slots (I32)
// Outputs: part (F32 [K_SPLITS, total_slots, out_dim])
// Launch: grid = [(out_dim/64) * 128, K_SPLITS, total_slots], group = [128, 1, 1]

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;
const uint to = threadgroup_position_in_grid.x * 4u + sg;
const uint k_split = threadgroup_position_in_grid.y;
const uint row_slot = threadgroup_position_in_grid.z;

const uint it = uint(in_dim) >> 4;
const uint ot = uint(out_dim) >> 4;
if (to >= ot) {
  return;
}

const uint eid = active_experts[row_slot];
const uint m_base = eid * 8u;
const ulong trellis_off = ulong(expert_meta[m_base + 0u]) | (ulong(expert_meta[m_base + 1u]) << 32);
const uint k_bpw = expert_meta[m_base + 6u];
const uint cb = expert_meta[m_base + 7u];

const device uint* trellis = trellis_bank + trellis_off;
const device float* x_row = x_rot + ulong(row_slot) * ulong(in_dim);

const uint tiles_per_split = (it + uint(K_SPLITS) - 1u) / uint(K_SPLITS);
const uint ti_start = k_split * tiles_per_split;
const uint ti_end = min(it, ti_start + tiles_per_split);

float acc0 = 0.0f;
float acc1 = 0.0f;

if constexpr (K_MODE > 0) {
  exl3_moe_split_k_inner<K_MODE, CB_MODE>(x_row, trellis, ti_start, ti_end, ot, to, q, cb, acc0, acc1);
} else {
  switch (k_bpw) {
    case 2u:
      exl3_moe_split_k_inner<2, CB_MODE>(x_row, trellis, ti_start, ti_end, ot, to, q, cb, acc0, acc1);
      break;
    case 3u:
      exl3_moe_split_k_inner<3, CB_MODE>(x_row, trellis, ti_start, ti_end, ot, to, q, cb, acc0, acc1);
      break;
    case 4u:
      exl3_moe_split_k_inner<4, CB_MODE>(x_row, trellis, ti_start, ti_end, ot, to, q, cb, acc0, acc1);
      break;
    case 5u:
      exl3_moe_split_k_inner<5, CB_MODE>(x_row, trellis, ti_start, ti_end, ot, to, q, cb, acc0, acc1);
      break;
    case 6u:
      exl3_moe_split_k_inner<6, CB_MODE>(x_row, trellis, ti_start, ti_end, ot, to, q, cb, acc0, acc1);
      break;
    case 7u:
      exl3_moe_split_k_inner<7, CB_MODE>(x_row, trellis, ti_start, ti_end, ot, to, q, cb, acc0, acc1);
      break;
    default:
      exl3_moe_split_k_inner<8, CB_MODE>(x_row, trellis, ti_start, ti_end, ot, to, q, cb, acc0, acc1);
      break;
  }
}

acc0 += simd_shuffle_xor(acc0, ushort(1));
acc0 += simd_shuffle_xor(acc0, ushort(2));
acc1 += simd_shuffle_xor(acc1, ushort(1));
acc1 += simd_shuffle_xor(acc1, ushort(2));

if ((q & 3u) == 0u) {
  const uint c0 = q >> 2;
  const ulong split_stride = ulong(total_slots) * ulong(out_dim);
  const ulong dst_base = ulong(k_split) * split_stride + ulong(row_slot) * ulong(out_dim) + ulong(to * 16u + c0);
  part[dst_base] = acc0;
  part[dst_base + 8ul] = acc1;
}
