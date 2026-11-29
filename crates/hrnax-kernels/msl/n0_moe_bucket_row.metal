// From-scratch Gate N0 bucketed routed-expert decode/verify kernel for NVFP4 / MXFP8.
// Bucket tables come from moe_bucket_plan (CAP = MAX_CNT). cnt == 1 buckets run the exact
// n0_moe_m1_row arithmetic; larger buckets decode each weight step once for up to R_CAP rows.
//
// Templates: K_DIM, MAX_CNT (2..=64), HI (half inner sum variant), XT (half or float), NAX_MIN_CNT (0 = off)
// Inputs: x (XT, [in_rows, K_DIM]), w (U8), sc (U8), [NVFP4: g (F32, [E])],
//         b_exp, b_cnt (U32, [nslots]), b_in, b_out (U32, [nslots * MAX_CNT]), n_dim (I32)
// Output: out (F32, [nslots, n_dim])
// Launch: grid = [ceil(n_dim/16) * 128, nslots, 1], group = [128, 1, 1]

const uint bi = threadgroup_position_in_grid.y;
const uint cnt = min(b_cnt[bi], uint(MAX_CNT));
if (cnt == 0u || (NAX_MIN_CNT > 0 && cnt >= uint(NAX_MIN_CNT))) {
  return;
}
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_lane = lane & 7u;
const uint n_u = uint(n_dim);
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + (lane >> 3);
const uint n_safe = min(n, n_u - 1u);

const uint expert = b_exp[bi];
const device uint8_t* w_row =
    w + (ulong(expert) * ulong(n_u) + ulong(n_safe)) * ulong(n0_w_row_bytes<K_DIM>());
const device uint8_t* s_row =
    sc + (ulong(expert) * ulong(n_u) + ulong(n_safe)) * ulong(n0_s_row_bytes<K_DIM>());
#if N0_FMT == 1
const float factor = n0_out_factor<HI>(g[expert]);
#else
const float factor = n0_out_factor<HI>(1.0f);
#endif

if (cnt == 1u) {
  const uint in0 = b_in[bi * uint(MAX_CNT)];
  const uint out0 = b_out[bi * uint(MAX_CNT)];
  const float d = n0_dot_one<K_DIM, HI, XT>(x, w_row, s_row, in0, sub_lane);
  if (sub_lane == 0u && n < n_u) {
    out[ulong(out0) * ulong(n_u) + ulong(n)] = factor * d;
  }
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
  n0_bucket_run<K_DIM, 2, HI, XT>(x, w_row, s_row, tg_in, tg_out, 2u, n, n_u, sub_lane, factor, out);
} else if constexpr (MAX_CNT >= 4) {
  if (cnt <= 4u) {
    n0_bucket_run<K_DIM, 4, HI, XT>(x, w_row, s_row, tg_in, tg_out, cnt, n, n_u, sub_lane, factor, out);
  } else if constexpr (MAX_CNT >= 8) {
    if (cnt <= 8u) {
      n0_bucket_run<K_DIM, 8, HI, XT>(x, w_row, s_row, tg_in, tg_out, cnt, n, n_u, sub_lane, factor, out);
    } else if constexpr (MAX_CNT >= 32) {
      // Loop cnt > 8 in R_CAP = 8 chunks up to MAX_CNT (32 or 64) so R_CAP >= 16 never instantiates.
      uint off = 0u;
      while (off + 8u <= cnt) {
        n0_bucket_run<K_DIM, 8, HI, XT>(
            x, w_row, s_row, tg_in + off, tg_out + off, 8u, n, n_u, sub_lane, factor, out);
        off += 8u;
      }
      const uint rem = cnt - off;
      if (rem == 1u) {
        const float d = n0_dot_one<K_DIM, HI, XT>(x, w_row, s_row, tg_in[off], sub_lane);
        if (sub_lane == 0u && n < n_u) {
          out[ulong(tg_out[off]) * ulong(n_u) + ulong(n)] = factor * d;
        }
      } else if (rem == 2u) {
        n0_bucket_run<K_DIM, 2, HI, XT>(
            x, w_row, s_row, tg_in + off, tg_out + off, 2u, n, n_u, sub_lane, factor, out);
      } else if (rem <= 4u && rem > 0u) {
        n0_bucket_run<K_DIM, 4, HI, XT>(
            x, w_row, s_row, tg_in + off, tg_out + off, rem, n, n_u, sub_lane, factor, out);
      } else if (rem > 0u) {
        n0_bucket_run<K_DIM, 8, HI, XT>(
            x, w_row, s_row, tg_in + off, tg_out + off, rem, n, n_u, sub_lane, factor, out);
      }
    } else if constexpr (MAX_CNT >= 16) {
      // Split cnt > 8 across two sequential <= 8 passes so MAX_CNT=16 never instantiates
      // R_CAP=16 (avoids live acc[16]/x_off[16] register spills across the entire pipeline).
      n0_bucket_run<K_DIM, 8, HI, XT>(x, w_row, s_row, tg_in, tg_out, 8u, n, n_u, sub_lane, factor, out);
      const uint cnt2 = cnt - 8u;
      if (cnt2 == 1u) {
        const float d = n0_dot_one<K_DIM, HI, XT>(x, w_row, s_row, tg_in[8], sub_lane);
        if (sub_lane == 0u && n < n_u) {
          out[ulong(tg_out[8]) * ulong(n_u) + ulong(n)] = factor * d;
        }
      } else if (cnt2 == 2u) {
        n0_bucket_run<K_DIM, 2, HI, XT>(
            x, w_row, s_row, tg_in + 8u, tg_out + 8u, 2u, n, n_u, sub_lane, factor, out);
      } else if (cnt2 <= 4u) {
        n0_bucket_run<K_DIM, 4, HI, XT>(
            x, w_row, s_row, tg_in + 8u, tg_out + 8u, cnt2, n, n_u, sub_lane, factor, out);
      } else {
        n0_bucket_run<K_DIM, 8, HI, XT>(
            x, w_row, s_row, tg_in + 8u, tg_out + 8u, cnt2, n, n_u, sub_lane, factor, out);
      }
    }
  }
}
