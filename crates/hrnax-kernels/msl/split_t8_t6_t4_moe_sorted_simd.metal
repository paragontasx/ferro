// Clean-room SIMD fallback for contiguous SplitT8T6T4 sorted MoE prefill (HwClass::Simd, M1-M4).
//
// Templates: K_DIM (multiple of 128; 256 if T4_CODEC != 0 or T3_CODEC != 0),
//            T4_CODEC (0=T4, 1=Dl1_4b, 2=Dl1_3b, 3=Dl1_2b),
//            T3_CODEC (0=none, 2=Dl1_3b, 3=Dl1_2b)
// Inputs: x_sorted (F16), c_sorted (F32),
//         w_t8 (U8 int8_t), w_t6_hi (U8 int4b), w_t6_lo (U8 uint2b), w_t4 (U8), w_t3 (U8),
//         dl1_lut (U8, 8 KiB synthetic codebook when T4_CODEC != 0),
//         dl1_lut_t3 (U8, 8 KiB synthetic codebook when T3_CODEC != 0),
//         s (F16, [E, n_dim]), tile_exp (U32), tile_off (U32), tile_len (U32),
//         n_dim (I32), n8 (U32), n6 (U32), n4 (U32)
// Output: out_sorted (F32, [nslots, n_dim])
// Launch: grid = [ceil(n_dim/16) * 128, max_tiles, 1], group = [128, 1, 1]

constexpr uint W8_ROW_BYTES = uint(K_DIM);
constexpr uint W6_HI_ROW_BYTES = uint(K_DIM / 2);
constexpr uint W6_LO_ROW_BYTES = uint(K_DIM / 4);
constexpr uint W4_ROW_BYTES =
    (T4_CODEC == 0) ? uint(K_DIM / 2) : uint(hrnax_dl1_row_bytes(T4_CODEC, uint(K_DIM)));
constexpr uint W3_ROW_BYTES =
    (T3_CODEC == 0) ? 0u : uint(hrnax_dl1_row_bytes(T3_CODEC, uint(K_DIM)));

const uint ti = threadgroup_position_in_grid.y;
const uint rows_e = tile_len[ti];
if (rows_e == 0u) {
  return;
}

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint n_u = uint(n_dim);
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, n_u - 1u);

const uint expert = tile_exp[ti];
const uint row0 = tile_off[ti];
const float s_val = (sub_lane == 0u) ? float(s[ulong(expert) * ulong(n_u) + ulong(n_safe)]) : 0.0f;

if (expert < n8) {
  const device uint8_t* w_row =
      w_t8 + ulong(expert) * ulong(n_u) * ulong(W8_ROW_BYTES) + ulong(n_safe) * ulong(W8_ROW_BYTES);
  for (uint r = 0u; r < rows_e; ++r) {
    const uint idx = row0 + r;
    hrnax_t8_f32_moe_bucket_one<K_DIM>(x_sorted, c_sorted, w_row, s_val, idx, idx, n, n_u, sub_lane, out_sorted);
  }
} else if (expert < n8 + n6) {
  const uint e6 = expert - n8;
  const device uint8_t* wh =
      w_t6_hi + ulong(e6) * ulong(n_u) * ulong(W6_HI_ROW_BYTES) + ulong(n_safe) * ulong(W6_HI_ROW_BYTES);
  const device uint8_t* wl =
      w_t6_lo + ulong(e6) * ulong(n_u) * ulong(W6_LO_ROW_BYTES) + ulong(n_safe) * ulong(W6_LO_ROW_BYTES);
  for (uint r = 0u; r < rows_e; ++r) {
    const uint idx = row0 + r;
    hrnax_t6_moe_bucket_one<K_DIM>(x_sorted, c_sorted, wh, wl, s_val, idx, idx, n, n_u, sub_lane, out_sorted);
  }
} else if (T3_CODEC == 0 || expert < n8 + n6 + n4) {
  const uint e4 = expert - n8 - n6;
  const device uint8_t* w_row =
      w_t4 + ulong(e4) * ulong(n_u) * ulong(W4_ROW_BYTES) + ulong(n_safe) * ulong(W4_ROW_BYTES);
  if constexpr (T4_CODEC == 0) {
    for (uint r = 0u; r < rows_e; ++r) {
      const uint idx = row0 + r;
      hrnax_t4_f32_moe_bucket_one<K_DIM>(x_sorted, c_sorted, w_row, s_val, idx, idx, n, n_u, sub_lane, out_sorted);
    }
  } else {
    for (uint r = 0u; r < rows_e; ++r) {
      const uint idx = row0 + r;
      hrnax_dl1_moe_bucket_one<K_DIM, T4_CODEC>(x_sorted, w_row, dl1_lut, s_val, idx, idx, n, n_u, lane, sub_lane, out_sorted);
    }
  }
} else {
  if constexpr (T3_CODEC != 0) {
    const uint e3 = expert - n8 - n6 - n4;
    const device uint8_t* w_row =
        w_t3 + ulong(e3) * ulong(n_u) * ulong(W3_ROW_BYTES) + ulong(n_safe) * ulong(W3_ROW_BYTES);
    for (uint r = 0u; r < rows_e; ++r) {
      const uint idx = row0 + r;
      hrnax_dl1_moe_bucket_one<K_DIM, T3_CODEC>(x_sorted, w_row, dl1_lut_t3, s_val, idx, idx, n, n_u, lane, sub_lane, out_sorted);
    }
  }
}
