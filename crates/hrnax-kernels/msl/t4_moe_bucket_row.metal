// From-scratch T4 routed-expert bucketed SIMD decode/verify kernel (gate_up and down).
// Compile-time MAX_CNT specialization (2, 4, 8, 16) compiles out larger R_CAP register arrays
// via `if constexpr` so M<=8 verify never pays R_CAP=16 register spill/occupancy tax.
// Strict 0-ULP row invariance across M=1 (t4_moe_m1_row) and M=2..16 (MAX_CNT=2/4/8/16).
//
// Templates: K_DIM (multiple of 128, or 256 for T4_CODEC > 0), MAX_CNT (2..=64; matches planner CAP),
//            NAX_MIN_CNT (0 = off, else skip cnt >= NAX_MIN_CNT), T4_CODEC (0 = T4, 1 = Dl1_4b)
// Inputs: x (F16, [in_rows, K_DIM]), c (F32, [in_rows]),
//         w (U8 packed int4b or dl1_4b, [E, n_dim, K_DIM/2]), s (F16, [E, n_dim]),
//         b_exp (U32, [nslots]), b_cnt (U32, [nslots]),
//         b_in (U32, [nslots * MAX_CNT]), b_out (U32, [nslots * MAX_CNT]),
//         dl1_lut (U8, [8192] or dummy), n_dim (I32 scalar)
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
  if constexpr (T4_CODEC > 0) {
    hrnax_dl1_moe_bucket_one<K_DIM, T4_CODEC>(
        x, w_row, dl1_lut, s_val, in0, out0, n, n_u, lane, sub_lane, out);
  } else {
    hrnax_t4_moe_bucket_one<K_DIM>(x, c, w_row, s_val, in0, out0, n, n_u, sub_lane, out);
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

#define HRNAX_BUCKET_ONE(IN0, OUT0) \
  do { \
    if constexpr (T4_CODEC > 0) { \
      hrnax_dl1_moe_bucket_one<K_DIM, T4_CODEC>( \
          x, w_row, dl1_lut, s_val, (IN0), (OUT0), n, n_u, lane, sub_lane, out); \
    } else { \
      hrnax_t4_moe_bucket_one<K_DIM>(x, c, w_row, s_val, (IN0), (OUT0), n, n_u, sub_lane, out); \
    } \
  } while (0)

#define HRNAX_BUCKET_RUN(CAP, TG_IN, TG_OUT, CNT) \
  do { \
    if constexpr (T4_CODEC > 0) { \
      hrnax_dl1_moe_bucket_run<K_DIM, T4_CODEC, CAP>( \
          x, w_row, dl1_lut, s_val, (TG_IN), (TG_OUT), (CNT), n, n_u, lane, sub_lane, out); \
    } else { \
      hrnax_t4_moe_bucket_run<K_DIM, CAP>( \
          x, c, w_row, s_val, (TG_IN), (TG_OUT), (CNT), n, n_u, sub_lane, out); \
    } \
  } while (0)

if (cnt == 2u) {
  HRNAX_BUCKET_RUN(2, tg_in, tg_out, 2u);
} else if constexpr (MAX_CNT >= 4) {
  if (cnt <= 4u) {
    HRNAX_BUCKET_RUN(4, tg_in, tg_out, cnt);
  } else if constexpr (MAX_CNT >= 8) {
    if (cnt <= 8u) {
      HRNAX_BUCKET_RUN(8, tg_in, tg_out, cnt);
    } else if constexpr (MAX_CNT >= 32) {
      uint off = 0u;
      while (off + 8u <= cnt) {
        HRNAX_BUCKET_RUN(8, tg_in + off, tg_out + off, 8u);
        off += 8u;
      }
      const uint rem = cnt - off;
      if (rem == 1u) {
        HRNAX_BUCKET_ONE(tg_in[off], tg_out[off]);
      } else if (rem == 2u) {
        HRNAX_BUCKET_RUN(2, tg_in + off, tg_out + off, 2u);
      } else if (rem <= 4u && rem > 0u) {
        HRNAX_BUCKET_RUN(4, tg_in + off, tg_out + off, rem);
      } else if (rem > 0u) {
        HRNAX_BUCKET_RUN(8, tg_in + off, tg_out + off, rem);
      }
    } else if constexpr (MAX_CNT >= 16) {
      HRNAX_BUCKET_RUN(8, tg_in, tg_out, 8u);
      const uint cnt2 = cnt - 8u;
      if (cnt2 == 1u) {
        HRNAX_BUCKET_ONE(tg_in[8], tg_out[8]);
      } else if (cnt2 == 2u) {
        HRNAX_BUCKET_RUN(2, tg_in + 8u, tg_out + 8u, 2u);
      } else if (cnt2 <= 4u) {
        HRNAX_BUCKET_RUN(4, tg_in + 8u, tg_out + 8u, cnt2);
      } else {
        HRNAX_BUCKET_RUN(8, tg_in + 8u, tg_out + 8u, cnt2);
      }
    }
  }
}

#undef HRNAX_BUCKET_ONE
#undef HRNAX_BUCKET_RUN
