// From-scratch T4 routed-expert bucketed SIMD decode/verify kernel (gate_up and down).
// Compile-time MAX_CNT specialization (2, 4, 8, 16) compiles out larger R_CAP register arrays
// via `if constexpr` so M<=8 verify never pays R_CAP=16 register spill/occupancy tax.
// Strict 0-ULP row invariance across M=1 (t4_moe_m1_row) and M=2..16 (MAX_CNT=2/4/8/16).
//
// Templates: K_DIM (multiple of 128), MAX_CNT (2..=64; matches planner CAP), NAX_MIN_CNT (0 = off, else skip cnt >= NAX_MIN_CNT)
// Inputs: x (F16, [in_rows, K_DIM]), c (F32, [in_rows]),
//         w (U8 packed int4b, [E, n_dim, K_DIM/2]), s (F16, [E, n_dim]),
//         b_exp (U32, [nslots]), b_cnt (U32, [nslots]),
//         b_in (U32, [nslots * MAX_CNT]), b_out (U32, [nslots * MAX_CNT]), n_dim (I32 scalar)
// Output: out (F32, [nslots, n_dim])
// Launch: grid = [ceil(n_dim/16) * 128, nslots, 1], group = [128, 1, 1]

constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
const uint bi = threadgroup_position_in_grid.y;
const uint cnt = min(b_cnt[bi], uint(MAX_CNT));
if (cnt == 0u || (NAX_MIN_CNT > 0 && cnt >= uint(NAX_MIN_CNT))) {
  return;
}

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint n_u = uint(n_dim);
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, n_u - 1u);

const uint expert = b_exp[bi];
const ulong w_exp_off = ulong(expert) * ulong(n_u) * ulong(W_ROW_BYTES);
const ulong s_exp_off = ulong(expert) * ulong(n_u);
const device uint8_t* w_row = w + w_exp_off + ulong(n_safe) * ulong(W_ROW_BYTES);
const float s_val = (sub_lane == 0u) ? float(s[s_exp_off + ulong(n_safe)]) : 0.0f;

if (cnt == 1u) {
  const uint in0 = b_in[bi * uint(MAX_CNT)];
  const uint out0 = b_out[bi * uint(MAX_CNT)];
  hrnax_t4_moe_bucket_one<K_DIM>(x, c, w_row, s_val, in0, out0, n, n_u, sub_lane, out);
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
  hrnax_t4_moe_bucket_run<K_DIM, 2>(x, c, w_row, s_val, tg_in, tg_out, 2u, n, n_u, sub_lane, out);
} else if constexpr (MAX_CNT >= 4) {
  if (cnt <= 4u) {
    hrnax_t4_moe_bucket_run<K_DIM, 4>(x, c, w_row, s_val, tg_in, tg_out, cnt, n, n_u, sub_lane, out);
  } else if constexpr (MAX_CNT >= 8) {
    if (cnt <= 8u) {
      hrnax_t4_moe_bucket_run<K_DIM, 8>(x, c, w_row, s_val, tg_in, tg_out, cnt, n, n_u, sub_lane, out);
    } else if constexpr (MAX_CNT >= 32) {
      // Loop cnt > 8 in R_CAP = 8 chunks up to MAX_CNT (32 or 64) so R_CAP >= 16 never instantiates.
      uint off = 0u;
      while (off + 8u <= cnt) {
        hrnax_t4_moe_bucket_run<K_DIM, 8>(
            x, c, w_row, s_val, tg_in + off, tg_out + off, 8u, n, n_u, sub_lane, out);
        off += 8u;
      }
      const uint rem = cnt - off;
      if (rem == 1u) {
        hrnax_t4_moe_bucket_one<K_DIM>(
            x, c, w_row, s_val, tg_in[off], tg_out[off], n, n_u, sub_lane, out);
      } else if (rem == 2u) {
        hrnax_t4_moe_bucket_run<K_DIM, 2>(
            x, c, w_row, s_val, tg_in + off, tg_out + off, 2u, n, n_u, sub_lane, out);
      } else if (rem <= 4u && rem > 0u) {
        hrnax_t4_moe_bucket_run<K_DIM, 4>(
            x, c, w_row, s_val, tg_in + off, tg_out + off, rem, n, n_u, sub_lane, out);
      } else if (rem > 0u) {
        hrnax_t4_moe_bucket_run<K_DIM, 8>(
            x, c, w_row, s_val, tg_in + off, tg_out + off, rem, n, n_u, sub_lane, out);
      }
    } else if constexpr (MAX_CNT >= 16) {
      // Split cnt > 8 across two sequential <= 8 passes so MAX_CNT=16 never instantiates
      // R_CAP=16 (eliminates live acc[16]/x4_off[16] register spills).
      hrnax_t4_moe_bucket_run<K_DIM, 8>(x, c, w_row, s_val, tg_in, tg_out, 8u, n, n_u, sub_lane, out);
      const uint cnt2 = cnt - 8u;
      if (cnt2 == 1u) {
        hrnax_t4_moe_bucket_one<K_DIM>(x, c, w_row, s_val, tg_in[8], tg_out[8], n, n_u, sub_lane, out);
      } else if (cnt2 == 2u) {
        hrnax_t4_moe_bucket_run<K_DIM, 2>(
            x, c, w_row, s_val, tg_in + 8u, tg_out + 8u, 2u, n, n_u, sub_lane, out);
      } else if (cnt2 <= 4u) {
        hrnax_t4_moe_bucket_run<K_DIM, 4>(
            x, c, w_row, s_val, tg_in + 8u, tg_out + 8u, cnt2, n, n_u, sub_lane, out);
      } else {
        hrnax_t4_moe_bucket_run<K_DIM, 8>(
            x, c, w_row, s_val, tg_in + 8u, tg_out + 8u, cnt2, n, n_u, sub_lane, out);
      }
    }
  }
}
