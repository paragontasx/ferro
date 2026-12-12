// Clean-room zero-divergence contiguous SplitT8T6T4 M=1 routed-expert SIMD decode kernel.
// Experts [0..n8) -> T8, [n8..n8+n6) -> T6 (4*q_hi + q_lo), [n8+n6..E) -> T4.
// Places expert slot along grid.x (64 threads/TG = 8 rows/TG) so T8/T6/T4 threadgroups
// interleave evenly across all GPU cores with zero warp divergence and balanced waves.
// Strict 0-ULP byte-identity with split_t8_t6_t4_moe_bucket_row (M > 1).
//
// Templates: K_DIM (multiple of 128; 256 if T4_CODEC != 0 or T3_CODEC != 0),
//            IN_IS_SLOT (false for gate_up, true for down),
//            HAS_T8 (bool), HAS_T6 (bool), HAS_T4 (bool),
//            T4_CODEC (0=T4, 1=Dl1_4b, 2=Dl1_3b, 3=Dl1_2b),
//            T3_CODEC (0=none, 2=Dl1_3b, 3=Dl1_2b)
// Inputs: x (F16, [1 or topk, K_DIM]), c (F32, [1 or topk]),
//         w_t8 (U8 int8_t, [n8, n_dim, K_DIM]),
//         w_t6_hi (U8 int4b, [n6, n_dim, K_DIM/2]),
//         w_t6_lo (U8 uint2b, [n6, n_dim, K_DIM/4]),
//         w_t4 (U8, [n4, n_dim, W4_ROW_BYTES]),
//         w_t3 (U8, [n3, n_dim, W3_ROW_BYTES]),
//         dl1_lut (U8, 8 KiB synthetic codebook when T4_CODEC != 0),
//         dl1_lut_t3 (U8, 8 KiB synthetic codebook when T3_CODEC != 0),
//         s (F16, [E, n_dim]), ids (U32, [topk]), n_dim (I32), n8 (U32), n6 (U32), n4 (U32)
// Output: out (F32, [topk, n_dim])
// Launch: grid = [topk * 128, ceil(n_dim/16), 1], group = [128, 1, 1]

constexpr uint W8_ROW_BYTES = uint(K_DIM);
constexpr uint W6_HI_ROW_BYTES = uint(K_DIM / 2);
constexpr uint W6_LO_ROW_BYTES = uint(K_DIM / 4);
constexpr uint W4_ROW_BYTES =
    (T4_CODEC == 0) ? uint(K_DIM / 2) : uint(hrnax_dl1_row_bytes(T4_CODEC, uint(K_DIM)));
constexpr uint W3_ROW_BYTES =
    (T3_CODEC == 0) ? 0u : uint(hrnax_dl1_row_bytes(T3_CODEC, uint(K_DIM)));

const uint bi = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint n_u = uint(n_dim);
const uint n = threadgroup_position_in_grid.y * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, n_u - 1u);

const uint expert = ids[bi];
const ulong s_exp_off = ulong(expert) * ulong(n_u);
const float s_val = (sub_lane == 0u) ? float(s[s_exp_off + ulong(n_safe)]) : 0.0f;
const uint in0 = IN_IS_SLOT ? bi : 0u;

if (expert < n8) {
  if constexpr (HAS_T8) {
    const ulong w_off = ulong(expert) * ulong(n_u) * ulong(W8_ROW_BYTES)
                        + ulong(n_safe) * ulong(W8_ROW_BYTES);
    hrnax_t8_f32_moe_bucket_one<K_DIM>(x, c, w_t8 + w_off, s_val, in0, bi, n, n_u, sub_lane, out);
  }
} else if (expert < n8 + n6) {
  if constexpr (HAS_T6) {
    const uint e6 = expert - n8;
    const ulong hi_off = ulong(e6) * ulong(n_u) * ulong(W6_HI_ROW_BYTES)
                         + ulong(n_safe) * ulong(W6_HI_ROW_BYTES);
    const ulong lo_off = ulong(e6) * ulong(n_u) * ulong(W6_LO_ROW_BYTES)
                         + ulong(n_safe) * ulong(W6_LO_ROW_BYTES);
    hrnax_t6_moe_bucket_one<K_DIM>(
        x, c, w_t6_hi + hi_off, w_t6_lo + lo_off, s_val, in0, bi, n, n_u, sub_lane, out);
  }
} else if (T3_CODEC == 0 || expert < n8 + n6 + n4) {
  if constexpr (HAS_T4) {
    const uint e4 = expert - n8 - n6;
    const ulong w_off = ulong(e4) * ulong(n_u) * ulong(W4_ROW_BYTES)
                        + ulong(n_safe) * ulong(W4_ROW_BYTES);
    if constexpr (T4_CODEC == 0) {
      hrnax_t4_f32_moe_bucket_one<K_DIM>(x, c, w_t4 + w_off, s_val, in0, bi, n, n_u, sub_lane, out);
    } else {
      hrnax_dl1_moe_bucket_one<K_DIM, T4_CODEC>(
          x, w_t4 + w_off, dl1_lut, s_val, in0, bi, n, n_u, lane, sub_lane, out);
    }
  }
} else {
  if constexpr (T3_CODEC != 0) {
    const uint e3 = expert - n8 - n6 - n4;
    const ulong w_off = ulong(e3) * ulong(n_u) * ulong(W3_ROW_BYTES)
                        + ulong(n_safe) * ulong(W3_ROW_BYTES);
    hrnax_dl1_moe_bucket_one<K_DIM, T3_CODEC>(
        x, w_t3 + w_off, dl1_lut_t3, s_val, in0, bi, n, n_u, lane, sub_lane, out);
  }
}
