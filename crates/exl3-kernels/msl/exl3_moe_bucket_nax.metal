// Metal 4 NAX Bucketed MoE Prefill kernel body (`TN=128, TK=32, NSG=4`, adaptive `SUB_TM=16|32`).
// Template params: K_MODE (0|2|3|4|5|6|7|8), CB_MODE (-1|0|1|2|3), OutT
// Inputs: x_sorted_f16 (F16), trellis_bank (U32), svh_bank (F16), expert_meta (U32),
//         b_exp (U32), b_off (U32), b_cnt (U32), b_slots (U32), in_dim (I32), out_dim (I32)
// Outputs: out (OutT [total_slots, out_dim])
// Launch: grid = [(out_dim/128) * 128, num_buckets, 1], group = [128, 1, 1]

const uint b = threadgroup_position_in_grid.y;
const uint cnt = b_cnt[b];
if (cnt == 0u) {
  return;
}

const uint n_blk = threadgroup_position_in_grid.x;
const uint n0 = n_blk * 128u;
const uint to_base = n_blk * 8u;
const uint ot = uint(out_dim) >> 4;
const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;

const uint eid = b_exp[b];
const uint off0 = b_off[b];
const uint m_base = eid * 8u;
const ulong trellis_off = ulong(expert_meta[m_base + 0u]) | (ulong(expert_meta[m_base + 1u]) << 32);
const ulong svh_off = ulong(expert_meta[m_base + 4u]) | (ulong(expert_meta[m_base + 5u]) << 32);
const uint k_bpw = expert_meta[m_base + 6u];
const uint cb = expert_meta[m_base + 7u];

const device half* x_bucket = x_sorted_f16 + ulong(off0) * ulong(in_dim);
const device uint* trellis = trellis_bank + trellis_off;
const device half* svh = svh_bank + svh_off;
const device uint* b_slots_bucket = b_slots + off0;

threadgroup uint32_t tg_raw[4224];

if constexpr (K_MODE == 3) {
  exl3_bucket_nax_dispatch_tm<3, CB_MODE, OutT>(
      x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
      n0, to_base, ot, sg, q, cb, tg_raw);
} else if constexpr (K_MODE == 4) {
  exl3_bucket_nax_dispatch_tm<4, CB_MODE, OutT>(
      x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
      n0, to_base, ot, sg, q, cb, tg_raw);
} else if constexpr (K_MODE == 5) {
  exl3_bucket_nax_dispatch_tm<5, CB_MODE, OutT>(
      x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
      n0, to_base, ot, sg, q, cb, tg_raw);
} else if constexpr (K_MODE == 6) {
  exl3_bucket_nax_dispatch_tm<6, CB_MODE, OutT>(
      x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
      n0, to_base, ot, sg, q, cb, tg_raw);
} else if constexpr (K_MODE == 7) {
  exl3_bucket_nax_dispatch_tm<7, CB_MODE, OutT>(
      x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
      n0, to_base, ot, sg, q, cb, tg_raw);
} else if constexpr (K_MODE == 8) {
  exl3_bucket_nax_dispatch_tm<8, CB_MODE, OutT>(
      x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
      n0, to_base, ot, sg, q, cb, tg_raw);
} else {
  switch (k_bpw) {
    case 2u:
      exl3_bucket_nax_dispatch_tm<2, CB_MODE, OutT>(
          x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
          n0, to_base, ot, sg, q, cb, tg_raw);
      break;
    case 3u:
      exl3_bucket_nax_dispatch_tm<3, CB_MODE, OutT>(
          x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
          n0, to_base, ot, sg, q, cb, tg_raw);
      break;
    case 4u:
      exl3_bucket_nax_dispatch_tm<4, CB_MODE, OutT>(
          x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
          n0, to_base, ot, sg, q, cb, tg_raw);
      break;
    case 5u:
      exl3_bucket_nax_dispatch_tm<5, CB_MODE, OutT>(
          x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
          n0, to_base, ot, sg, q, cb, tg_raw);
      break;
    case 6u:
      exl3_bucket_nax_dispatch_tm<6, CB_MODE, OutT>(
          x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
          n0, to_base, ot, sg, q, cb, tg_raw);
      break;
    case 7u:
      exl3_bucket_nax_dispatch_tm<7, CB_MODE, OutT>(
          x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
          n0, to_base, ot, sg, q, cb, tg_raw);
      break;
    default:
      exl3_bucket_nax_dispatch_tm<8, CB_MODE, OutT>(
          x_bucket, trellis, svh, b_slots_bucket, out, cnt, uint(in_dim), uint(out_dim),
          n0, to_base, ot, sg, q, cb, tg_raw);
      break;
  }
}
