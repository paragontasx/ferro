// Bucketed Split-K MoE prefill GEMM body.

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;
const uint to = threadgroup_position_in_grid.x * 4u + sg;
const uint k_split = threadgroup_position_in_grid.y;
const uint b = threadgroup_position_in_grid.z;

const uint it = uint(in_dim) >> 4;
const uint ot = uint(out_dim) >> 4;
if (to >= ot) {
  return;
}

const uint cnt = b_cnt[b];
if (cnt == 0u) {
  return;
}

const uint eid = b_exp[b];
const uint off0 = b_off[b];
const uint m_base = eid * 8u;
const ulong trellis_off = ulong(expert_meta[m_base + 0u]) | (ulong(expert_meta[m_base + 1u]) << 32);
const uint k_bpw = expert_meta[m_base + 6u];
const uint cb = expert_meta[m_base + 7u];
const device uint* trellis = trellis_bank + trellis_off;

const uint tiles_per_split = (it + uint(K_SPLITS) - 1u) / uint(K_SPLITS);
const uint ti_start = k_split * tiles_per_split;
const uint ti_end = min(it, ti_start + tiles_per_split);

if constexpr (K_MODE == 3) {
  exl3_moe_bucket_inner<3, CB_MODE>(
      x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
      uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
} else if constexpr (K_MODE == 4) {
  exl3_moe_bucket_inner<4, CB_MODE>(
      x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
      uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
} else if constexpr (K_MODE == 5) {
  exl3_moe_bucket_inner<5, CB_MODE>(
      x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
      uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
} else if constexpr (K_MODE == 6) {
  exl3_moe_bucket_inner<6, CB_MODE>(
      x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
      uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
} else if constexpr (K_MODE == 7) {
  exl3_moe_bucket_inner<7, CB_MODE>(
      x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
      uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
} else if constexpr (K_MODE == 8) {
  exl3_moe_bucket_inner<8, CB_MODE>(
      x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
      uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
} else {
  switch (k_bpw) {
    case 2u:
      exl3_moe_bucket_inner<2, CB_MODE>(
          x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
          uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
      break;
    case 3u:
      exl3_moe_bucket_inner<3, CB_MODE>(
          x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
          uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
      break;
    case 4u:
      exl3_moe_bucket_inner<4, CB_MODE>(
          x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
          uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
      break;
    case 5u:
      exl3_moe_bucket_inner<5, CB_MODE>(
          x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
          uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
      break;
    case 6u:
      exl3_moe_bucket_inner<6, CB_MODE>(
          x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
          uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
      break;
    case 7u:
      exl3_moe_bucket_inner<7, CB_MODE>(
          x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
          uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
      break;
    default:
      exl3_moe_bucket_inner<8, CB_MODE>(
          x_rot, trellis, b_slots, part, ti_start, ti_end, uint(in_dim), uint(out_dim),
          uint(total_slots), k_split, ot, to, q, cb, off0, cnt);
      break;
  }
}
