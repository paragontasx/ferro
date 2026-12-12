// Clean-room zero-divergence contiguous SplitT8T6T4 bucketed SIMD decode/verify kernel.
// Every threadgroup handles one expert `b_exp[bi]` so the T8/T6/T4 branch is 100% uniform.
// Uses R_CAP = 2 for M <= 8 (where >99% of active experts have cnt <= 2 at E=256) to halve
// register pressure across T8/T6/T4 while preserving strict 0-ULP invariance with M=1.
//
// Templates: K_DIM (multiple of 128; 256 if T4_CODEC != 0 or T3_CODEC != 0), MAX_CNT (2..=64),
//            HAS_T8 (bool), HAS_T6 (bool), HAS_T4 (bool),
//            T4_CODEC (0=T4, 1=Dl1_4b, 2=Dl1_3b, 3=Dl1_2b),
//            T3_CODEC (0=none, 2=Dl1_3b, 3=Dl1_2b)
// Inputs: x (F16, [in_rows, K_DIM]), c (F32, [in_rows]),
//         w_t8 (U8 int8_t), w_t6_hi (U8 int4b), w_t6_lo (U8 uint2b), w_t4 (U8), w_t3 (U8),
//         dl1_lut (U8, 8 KiB synthetic codebook when T4_CODEC != 0),
//         dl1_lut_t3 (U8, 8 KiB synthetic codebook when T3_CODEC != 0),
//         s (F16, [E, n_dim]), b_exp (U32, [nslots]), b_cnt (U32, [nslots]),
//         b_in (U32, [nslots * MAX_CNT]), b_out (U32, [nslots * MAX_CNT]),
//         n_dim (I32), n8 (U32), n6 (U32), n4 (U32)
// Output: out (F32, [nslots, n_dim])
// Launch: grid = [ceil(n_dim/16) * 128, nslots, 1], group = [128, 1, 1]

constexpr uint W8_ROW_BYTES = uint(K_DIM);
constexpr uint W6_HI_ROW_BYTES = uint(K_DIM / 2);
constexpr uint W6_LO_ROW_BYTES = uint(K_DIM / 4);
constexpr uint W4_ROW_BYTES =
    (T4_CODEC == 0) ? uint(K_DIM / 2) : uint(hrnax_dl1_row_bytes(T4_CODEC, uint(K_DIM)));
constexpr uint W3_ROW_BYTES =
    (T3_CODEC == 0) ? 0u : uint(hrnax_dl1_row_bytes(T3_CODEC, uint(K_DIM)));
constexpr bool USE_R4 = (MAX_CNT > 16);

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
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, n_u - 1u);

const uint expert = b_exp[bi];
const ulong s_exp_off = ulong(expert) * ulong(n_u);
const float s_val = (sub_lane == 0u) ? float(s[s_exp_off + ulong(n_safe)]) : 0.0f;

threadgroup uint tg_in[MAX_CNT];
threadgroup uint tg_out[MAX_CNT];

if (expert < n8) {
  if constexpr (HAS_T8) {
    const ulong w_off = ulong(expert) * ulong(n_u) * ulong(W8_ROW_BYTES)
                        + ulong(n_safe) * ulong(W8_ROW_BYTES);
    const device uint8_t* w_row = w_t8 + w_off;
    if (cnt == 1u) {
      hrnax_t8_f32_moe_bucket_one<K_DIM>(
          x, c, w_row, s_val, b_in[bi * uint(MAX_CNT)], b_out[bi * uint(MAX_CNT)], n, n_u, sub_lane,
          out);
      return;
    }
    if (tid < uint(MAX_CNT)) {
      const bool active = tid < cnt;
      tg_in[tid] = active ? b_in[bi * uint(MAX_CNT) + tid] : 0u;
      tg_out[tid] = active ? b_out[bi * uint(MAX_CNT) + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0u;
    if constexpr (USE_R4) {
      while (off + 4u <= cnt) {
        hrnax_t8_f32_moe_bucket_run<K_DIM, 4>(
            x, c, w_row, s_val, tg_in + off, tg_out + off, 4u, n, n_u, sub_lane, out);
        off += 4u;
      }
      const uint rem = cnt - off;
      if (rem == 1u) {
        hrnax_t8_f32_moe_bucket_one<K_DIM>(
            x, c, w_row, s_val, tg_in[off], tg_out[off], n, n_u, sub_lane, out);
      } else if (rem == 2u) {
        hrnax_t8_f32_moe_bucket_run<K_DIM, 2>(
            x, c, w_row, s_val, tg_in + off, tg_out + off, 2u, n, n_u, sub_lane, out);
      } else if (rem == 3u) {
        hrnax_t8_f32_moe_bucket_run<K_DIM, 4>(
            x, c, w_row, s_val, tg_in + off, tg_out + off, 3u, n, n_u, sub_lane, out);
      }
    } else {
      while (off + 2u <= cnt) {
        hrnax_t8_f32_moe_bucket_run<K_DIM, 2>(
            x, c, w_row, s_val, tg_in + off, tg_out + off, 2u, n, n_u, sub_lane, out);
        off += 2u;
      }
      if (off < cnt) {
        hrnax_t8_f32_moe_bucket_one<K_DIM>(
            x, c, w_row, s_val, tg_in[off], tg_out[off], n, n_u, sub_lane, out);
      }
    }
  }
} else if (expert < n8 + n6) {
  if constexpr (HAS_T6) {
    const uint e6 = expert - n8;
    const device uint8_t* w_hi_row = w_t6_hi
                                     + ulong(e6) * ulong(n_u) * ulong(W6_HI_ROW_BYTES)
                                     + ulong(n_safe) * ulong(W6_HI_ROW_BYTES);
    const device uint8_t* w_lo_row = w_t6_lo
                                     + ulong(e6) * ulong(n_u) * ulong(W6_LO_ROW_BYTES)
                                     + ulong(n_safe) * ulong(W6_LO_ROW_BYTES);
    if (cnt == 1u) {
      hrnax_t6_moe_bucket_one<K_DIM>(
          x, c, w_hi_row, w_lo_row, s_val, b_in[bi * uint(MAX_CNT)], b_out[bi * uint(MAX_CNT)], n,
          n_u, sub_lane, out);
      return;
    }
    if (tid < uint(MAX_CNT)) {
      const bool active = tid < cnt;
      tg_in[tid] = active ? b_in[bi * uint(MAX_CNT) + tid] : 0u;
      tg_out[tid] = active ? b_out[bi * uint(MAX_CNT) + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0u;
    if constexpr (USE_R4) {
      while (off + 4u <= cnt) {
        hrnax_t6_moe_bucket_run<K_DIM, 4>(
            x, c, w_hi_row, w_lo_row, s_val, tg_in + off, tg_out + off, 4u, n, n_u, sub_lane, out);
        off += 4u;
      }
      const uint rem = cnt - off;
      if (rem == 1u) {
        hrnax_t6_moe_bucket_one<K_DIM>(
            x, c, w_hi_row, w_lo_row, s_val, tg_in[off], tg_out[off], n, n_u, sub_lane, out);
      } else if (rem == 2u) {
        hrnax_t6_moe_bucket_run<K_DIM, 2>(
            x, c, w_hi_row, w_lo_row, s_val, tg_in + off, tg_out + off, 2u, n, n_u, sub_lane, out);
      } else if (rem == 3u) {
        hrnax_t6_moe_bucket_run<K_DIM, 4>(
            x, c, w_hi_row, w_lo_row, s_val, tg_in + off, tg_out + off, 3u, n, n_u, sub_lane, out);
      }
    } else {
      while (off + 2u <= cnt) {
        hrnax_t6_moe_bucket_run<K_DIM, 2>(
            x, c, w_hi_row, w_lo_row, s_val, tg_in + off, tg_out + off, 2u, n, n_u, sub_lane, out);
        off += 2u;
      }
      if (off < cnt) {
        hrnax_t6_moe_bucket_one<K_DIM>(
            x, c, w_hi_row, w_lo_row, s_val, tg_in[off], tg_out[off], n, n_u, sub_lane, out);
      }
    }
  }
} else if (T3_CODEC == 0 || expert < n8 + n6 + n4) {
  if constexpr (HAS_T4) {
    const uint e4 = expert - n8 - n6;
    const ulong w_off = ulong(e4) * ulong(n_u) * ulong(W4_ROW_BYTES)
                        + ulong(n_safe) * ulong(W4_ROW_BYTES);
    const device uint8_t* w_row = w_t4 + w_off;
    if (cnt == 1u) {
      if constexpr (T4_CODEC == 0) {
        hrnax_t4_f32_moe_bucket_one<K_DIM>(
            x, c, w_row, s_val, b_in[bi * uint(MAX_CNT)], b_out[bi * uint(MAX_CNT)], n, n_u,
            sub_lane, out);
      } else {
        hrnax_dl1_moe_bucket_one<K_DIM, T4_CODEC>(
            x, w_row, dl1_lut, s_val, b_in[bi * uint(MAX_CNT)], b_out[bi * uint(MAX_CNT)], n, n_u,
            lane, sub_lane, out);
      }
      return;
    }
    if (tid < uint(MAX_CNT)) {
      const bool active = tid < cnt;
      tg_in[tid] = active ? b_in[bi * uint(MAX_CNT) + tid] : 0u;
      tg_out[tid] = active ? b_out[bi * uint(MAX_CNT) + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0u;
    if constexpr (T4_CODEC == 0) {
      if constexpr (USE_R4) {
        while (off + 4u <= cnt) {
          hrnax_t4_f32_moe_bucket_run<K_DIM, 4>(
              x, c, w_row, s_val, tg_in + off, tg_out + off, 4u, n, n_u, sub_lane, out);
          off += 4u;
        }
        const uint rem = cnt - off;
        if (rem == 1u) {
          hrnax_t4_f32_moe_bucket_one<K_DIM>(
              x, c, w_row, s_val, tg_in[off], tg_out[off], n, n_u, sub_lane, out);
        } else if (rem == 2u) {
          hrnax_t4_f32_moe_bucket_run<K_DIM, 2>(
              x, c, w_row, s_val, tg_in + off, tg_out + off, 2u, n, n_u, sub_lane, out);
        } else if (rem == 3u) {
          hrnax_t4_f32_moe_bucket_run<K_DIM, 4>(
              x, c, w_row, s_val, tg_in + off, tg_out + off, 3u, n, n_u, sub_lane, out);
        }
      } else {
        while (off + 2u <= cnt) {
          hrnax_t4_f32_moe_bucket_run<K_DIM, 2>(
              x, c, w_row, s_val, tg_in + off, tg_out + off, 2u, n, n_u, sub_lane, out);
          off += 2u;
        }
        if (off < cnt) {
          hrnax_t4_f32_moe_bucket_one<K_DIM>(
              x, c, w_row, s_val, tg_in[off], tg_out[off], n, n_u, sub_lane, out);
        }
      }
    } else {
      if constexpr (USE_R4) {
        while (off + 4u <= cnt) {
          hrnax_dl1_moe_bucket_run<K_DIM, T4_CODEC, 4>(
              x, w_row, dl1_lut, s_val, tg_in + off, tg_out + off, 4u, n, n_u, lane, sub_lane, out);
          off += 4u;
        }
        const uint rem = cnt - off;
        if (rem == 1u) {
          hrnax_dl1_moe_bucket_one<K_DIM, T4_CODEC>(
              x, w_row, dl1_lut, s_val, tg_in[off], tg_out[off], n, n_u, lane, sub_lane, out);
        } else if (rem == 2u) {
          hrnax_dl1_moe_bucket_run<K_DIM, T4_CODEC, 2>(
              x, w_row, dl1_lut, s_val, tg_in + off, tg_out + off, 2u, n, n_u, lane, sub_lane, out);
        } else if (rem == 3u) {
          hrnax_dl1_moe_bucket_run<K_DIM, T4_CODEC, 4>(
              x, w_row, dl1_lut, s_val, tg_in + off, tg_out + off, 3u, n, n_u, lane, sub_lane, out);
        }
      } else {
        while (off + 2u <= cnt) {
          hrnax_dl1_moe_bucket_run<K_DIM, T4_CODEC, 2>(
              x, w_row, dl1_lut, s_val, tg_in + off, tg_out + off, 2u, n, n_u, lane, sub_lane, out);
          off += 2u;
        }
        if (off < cnt) {
          hrnax_dl1_moe_bucket_one<K_DIM, T4_CODEC>(
              x, w_row, dl1_lut, s_val, tg_in[off], tg_out[off], n, n_u, lane, sub_lane, out);
        }
      }
    }
  }
} else {
  if constexpr (T3_CODEC != 0) {
    const uint e3 = expert - n8 - n6 - n4;
    const ulong w_off = ulong(e3) * ulong(n_u) * ulong(W3_ROW_BYTES)
                        + ulong(n_safe) * ulong(W3_ROW_BYTES);
    const device uint8_t* w_row = w_t3 + w_off;
    if (cnt == 1u) {
      hrnax_dl1_moe_bucket_one<K_DIM, T3_CODEC>(
          x, w_row, dl1_lut_t3, s_val, b_in[bi * uint(MAX_CNT)], b_out[bi * uint(MAX_CNT)], n, n_u,
          lane, sub_lane, out);
      return;
    }
    if (tid < uint(MAX_CNT)) {
      const bool active = tid < cnt;
      tg_in[tid] = active ? b_in[bi * uint(MAX_CNT) + tid] : 0u;
      tg_out[tid] = active ? b_out[bi * uint(MAX_CNT) + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0u;
    if constexpr (USE_R4) {
      while (off + 4u <= cnt) {
        hrnax_dl1_moe_bucket_run<K_DIM, T3_CODEC, 4>(
            x, w_row, dl1_lut_t3, s_val, tg_in + off, tg_out + off, 4u, n, n_u, lane, sub_lane,
            out);
        off += 4u;
      }
      const uint rem = cnt - off;
      if (rem == 1u) {
        hrnax_dl1_moe_bucket_one<K_DIM, T3_CODEC>(
            x, w_row, dl1_lut_t3, s_val, tg_in[off], tg_out[off], n, n_u, lane, sub_lane, out);
      } else if (rem == 2u) {
        hrnax_dl1_moe_bucket_run<K_DIM, T3_CODEC, 2>(
            x, w_row, dl1_lut_t3, s_val, tg_in + off, tg_out + off, 2u, n, n_u, lane, sub_lane,
            out);
      } else if (rem == 3u) {
        hrnax_dl1_moe_bucket_run<K_DIM, T3_CODEC, 4>(
            x, w_row, dl1_lut_t3, s_val, tg_in + off, tg_out + off, 3u, n, n_u, lane, sub_lane,
            out);
      }
    } else {
      while (off + 2u <= cnt) {
        hrnax_dl1_moe_bucket_run<K_DIM, T3_CODEC, 2>(
            x, w_row, dl1_lut_t3, s_val, tg_in + off, tg_out + off, 2u, n, n_u, lane, sub_lane,
            out);
        off += 2u;
      }
      if (off < cnt) {
        hrnax_dl1_moe_bucket_one<K_DIM, T3_CODEC>(
            x, w_row, dl1_lut_t3, s_val, tg_in[off], tg_out[off], n, n_u, lane, sub_lane, out);
      }
    }
  }
}
