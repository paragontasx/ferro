// Clean-room T4 routed-expert bucketed SIMD decode kernel fused with softcap_swiglu * down_su -> mid_pre (F16).
// Pairs adjacent (2*j, 2*j+1) output rows in the same simdgroup via `simd_shuffle_xor(val, 8u)` with
// zero extra threadgroup memory, eliminating gu_slots (F32) traffic and down_su gather in rotation.
// Strict 0-ULP row invariance across M=1 (t4_moe_m1_gumid) and M=2..16 (t4_moe_bucket_gumid).
//
// Templates: K_DIM (multiple of 128), MAX_CNT (2..=64; matches planner CAP)
// Inputs: x (F16, [in_rows, K_DIM]), c (F32, [in_rows]),
//         w (U8 packed int4b, [E, n_dim, K_DIM/2]), s (F16, [E, n_dim]),
//         down_su (F16, [E, n_dim/2]),
//         b_exp (U32, [nslots]), b_cnt (U32, [nslots]),
//         b_in (U32, [nslots * MAX_CNT]), b_out (U32, [nslots * MAX_CNT]),
//         n_dim (I32 scalar = 2*inter), gate_cap (F32 scalar), up_cap (F32 scalar)
// Output: mid_out (F16, [nslots, n_dim/2])
// Launch: grid = [ceil(n_dim/16) * 128, nslots, 1], group = [128, 1, 1]

constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
const uint bi = threadgroup_position_in_grid.y;
const uint cnt = min(b_cnt[bi], uint(MAX_CNT));
if (cnt == 0u) {
  return;
}

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint n_u = uint(n_dim);
const uint inter = n_u >> 1;
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, n_u - 1u);

const uint expert = b_exp[bi];
const ulong w_exp_off = ulong(expert) * ulong(n_u) * ulong(W_ROW_BYTES);
const ulong s_exp_off = ulong(expert) * ulong(n_u);
const ulong su_exp_off = ulong(expert) * ulong(inter);
const device uint8_t* w_row = w + w_exp_off + ulong(n_safe) * ulong(W_ROW_BYTES);
const float s_val = (sub_lane == 0u) ? float(s[s_exp_off + ulong(n_safe)]) : 0.0f;
const float su_val = (sub_lane == 0u && (sub_id & 1u) == 0u && (n + 1u) < n_u)
    ? float(down_su[su_exp_off + ulong(n >> 1)])
    : 0.0f;

if (cnt == 1u) {
  const uint in0 = b_in[bi * uint(MAX_CNT)];
  const uint out0 = b_out[bi * uint(MAX_CNT)];
  hrnax_t4_moe_bucket_one_gumid<K_DIM>(
      x, c, w_row, s_val, su_val, in0, out0, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
  return;
}

threadgroup uint tg_in[MAX_CNT];
threadgroup uint tg_out[MAX_CNT];
if (tid < uint(MAX_CNT)) {
  const bool active = tid < cnt;
  tg_in[tid] = active ? b_in[bi * uint(MAX_CNT) + tid] : 0u;
  tg_out[tid] = active ? b_out[bi * uint(MAX_CNT) + tid] : 0u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (cnt == 2u) {
  hrnax_t4_moe_bucket_run_gumid<K_DIM, 2>(
      x, c, w_row, s_val, su_val, tg_in, tg_out, 2u, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
} else if constexpr (MAX_CNT >= 4) {
  if (cnt <= 4u) {
    hrnax_t4_moe_bucket_run_gumid<K_DIM, 4>(
        x, c, w_row, s_val, su_val, tg_in, tg_out, cnt, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
  } else if constexpr (MAX_CNT >= 8) {
    if (cnt <= 8u) {
      hrnax_t4_moe_bucket_run_gumid<K_DIM, 8>(
          x, c, w_row, s_val, su_val, tg_in, tg_out, cnt, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
    } else if constexpr (MAX_CNT >= 32) {
      uint off = 0u;
      while (off + 8u <= cnt) {
        hrnax_t4_moe_bucket_run_gumid<K_DIM, 8>(
            x, c, w_row, s_val, su_val, tg_in + off, tg_out + off, 8u, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
        off += 8u;
      }
      const uint rem = cnt - off;
      if (rem == 1u) {
        hrnax_t4_moe_bucket_one_gumid<K_DIM>(
            x, c, w_row, s_val, su_val, tg_in[off], tg_out[off], n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
      } else if (rem == 2u) {
        hrnax_t4_moe_bucket_run_gumid<K_DIM, 2>(
            x, c, w_row, s_val, su_val, tg_in + off, tg_out + off, 2u, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
      } else if (rem <= 4u && rem > 0u) {
        hrnax_t4_moe_bucket_run_gumid<K_DIM, 4>(
            x, c, w_row, s_val, su_val, tg_in + off, tg_out + off, rem, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
      } else if (rem > 0u) {
        hrnax_t4_moe_bucket_run_gumid<K_DIM, 8>(
            x, c, w_row, s_val, su_val, tg_in + off, tg_out + off, rem, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
      }
    } else if constexpr (MAX_CNT >= 16) {
      hrnax_t4_moe_bucket_run_gumid<K_DIM, 8>(
          x, c, w_row, s_val, su_val, tg_in, tg_out, 8u, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
      const uint cnt2 = cnt - 8u;
      if (cnt2 == 1u) {
        hrnax_t4_moe_bucket_one_gumid<K_DIM>(
            x, c, w_row, s_val, su_val, tg_in[8], tg_out[8], n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
      } else if (cnt2 == 2u) {
        hrnax_t4_moe_bucket_run_gumid<K_DIM, 2>(
            x, c, w_row, s_val, su_val, tg_in + 8u, tg_out + 8u, 2u, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
      } else if (cnt2 <= 4u) {
        hrnax_t4_moe_bucket_run_gumid<K_DIM, 4>(
            x, c, w_row, s_val, su_val, tg_in + 8u, tg_out + 8u, cnt2, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
      } else {
        hrnax_t4_moe_bucket_run_gumid<K_DIM, 8>(
            x, c, w_row, s_val, su_val, tg_in + 8u, tg_out + 8u, cnt2, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
      }
    }
  }
}
