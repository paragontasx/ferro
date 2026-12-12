// Clean-room zero-divergence contiguous SplitT8T6T4 register-fused gate_up + softcap_swiglu +
// clamp[-65504, 65504] * down_su -> MidT mid_out ([nslots, inter]) Metal 4 NAX prefill kernel.
// Supports ALL contiguous expert tiers in a single indirect dispatch:
//   - [0..n8)            -> T8 (device int8_t direct matmul2d, HAS_CM=true)
//   - [n8..n8+n6)        -> T6 (double-buffered TG int8_t unpack + matmul2d, HAS_CM=true)
//   - [n8+n6..n8+n6+n4)  -> T4 (T4_CODEC==0: device int4b_format, HAS_CM=true)
//                           OR Direct-L1 (T4_CODEC!=0: dl1_4b/dl1_3b/dl1_2b, HAS_CM=false)
//   - [n8+n6+n4..E)      -> Direct-L1 4th tier (T3_CODEC!=0: dl1_3b/dl1_2b, HAS_CM=false)
// Eliminates the full [nslots, 2 * inter] F32 gu_sorted DRAM write+read and down_su gather in
// the subsequent rotation pass (-3.84 GiB DRAM R+W across 40L at M=2048).
//
// Templates: TM (8/16/32/64), TN (64), NSG (1/2/4),
//            T4_CODEC (0=T4, 1=Dl1_4b, 2=Dl1_3b, 3=Dl1_2b),
//            T3_CODEC (0=none, 2=Dl1_3b, 3=Dl1_2b),
//            MidT (float or float16_t)
// Inputs: x_sorted (F16), c_sorted (F32),
//         w_t8 (U8), w_t6_hi (U8), w_t6_lo (U8), w_t4 (U8), w_t3 (U8),
//         dl1_lut (U8), dl1_lut_t3 (U8),
//         s (F16, [E, 2*inter]), down_su (F16, [E, inter]),
//         tile_exp (U32), tile_off (U32), tile_len (U32),
//         n_dim (I32 = 2*inter), k_dim (I32), n8 (U32), n6 (U32), n4 (U32),
//         gate_cap (F32), up_cap (F32)
// Output: mid_out (MidT, [nslots, inter])
// Launch: grid = [max_tiles * NSG * 32, ceil((2 * inter) / TN), 1], group = [NSG * 32, 1, 1]

constexpr int TK = 64;
threadgroup int8_t wt[2 * TN * TK];

const uint ti = threadgroup_position_in_grid.x;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
const int rows_e = int(tile_len[ti]);
if (rows_e <= 0 || n0 >= n_dim) {
  return;
}

const uint expert = tile_exp[ti];
const uint row0 = tile_off[ti];
const int inter = n_dim >> 1;

device half* x_raw = const_cast<device half*>(x_sorted + ulong(row0) * ulong(k_dim));
device MidT* mid_tile = mid_out + ulong(row0) * ulong(inter);
const device half* s_exp = s + ulong(expert) * ulong(n_dim);
const device half* down_su_exp = down_su + ulong(expert) * ulong(inter);
const device float* c_tile = c_sorted + ulong(row0);

if (expert < n8) {
  const ulong w_off = ulong(expert) * ulong(n_dim) * ulong(k_dim);
  device int8_t* w_raw = reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w_t8 + w_off));
  using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
  if constexpr (TM == 64) {
    if (rows_e <= 16) {
      hrnax_split_direct_gumid_tile<16, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
    } else if (rows_e <= 32) {
      hrnax_split_direct_gumid_tile<32, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
    } else {
      hrnax_split_direct_gumid_tile<64, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
    }
  } else if constexpr (TM == 32) {
    if (rows_e <= 16) {
      hrnax_split_direct_gumid_tile<16, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
    } else {
      hrnax_split_direct_gumid_tile<32, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
    }
  } else if constexpr (TM == 16) {
    if (rows_e <= 8) {
      hrnax_split_direct_gumid_tile<8, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
    } else {
      hrnax_split_direct_gumid_tile<16, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
    }
  } else {
    hrnax_split_direct_gumid_tile<TM, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
  }
} else if (expert < n8 + n6) {
  const uint e6 = expert - n8;
  const device uint8_t* wh = w_t6_hi + ulong(e6) * ulong(n_dim) * ulong(k_dim / 2);
  const device uint8_t* wl = w_t6_lo + ulong(e6) * ulong(n_dim) * ulong(k_dim / 4);
  const uint tid = thread_index_in_threadgroup;
  if constexpr (TM == 64) {
    if (rows_e <= 16) {
      hrnax_t6_gumid_tile<16, TN, TK, NSG>(x_raw, wh, wl, mid_tile, s_exp, down_su_exp, c_tile, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
    } else if (rows_e <= 32) {
      hrnax_t6_gumid_tile<32, TN, TK, NSG>(x_raw, wh, wl, mid_tile, s_exp, down_su_exp, c_tile, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
    } else {
      hrnax_t6_gumid_tile<64, TN, TK, NSG>(x_raw, wh, wl, mid_tile, s_exp, down_su_exp, c_tile, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
    }
  } else if constexpr (TM == 32) {
    if (rows_e <= 16) {
      hrnax_t6_gumid_tile<16, TN, TK, NSG>(x_raw, wh, wl, mid_tile, s_exp, down_su_exp, c_tile, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
    } else {
      hrnax_t6_gumid_tile<32, TN, TK, NSG>(x_raw, wh, wl, mid_tile, s_exp, down_su_exp, c_tile, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
    }
  } else if constexpr (TM == 16) {
    if (rows_e <= 8) {
      hrnax_t6_gumid_tile<8, TN, TK, NSG>(x_raw, wh, wl, mid_tile, s_exp, down_su_exp, c_tile, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
    } else {
      hrnax_t6_gumid_tile<16, TN, TK, NSG>(x_raw, wh, wl, mid_tile, s_exp, down_su_exp, c_tile, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
    }
  } else {
    hrnax_t6_gumid_tile<TM, TN, TK, NSG>(x_raw, wh, wl, mid_tile, s_exp, down_su_exp, c_tile, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
  }
} else if (T3_CODEC == 0 || expert < n8 + n6 + n4) {
  if constexpr (T4_CODEC == 0) {
    const uint e4 = expert - n8 - n6;
    const ulong w_off = ulong(e4) * ulong(n_dim) * ulong(k_dim / 2);
    device uint8_t* w_raw = const_cast<device uint8_t*>(w_t4 + w_off);
    using TB = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
    TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
    if constexpr (TM == 64) {
      if (rows_e <= 16) {
        hrnax_split_direct_gumid_tile<16, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      } else if (rows_e <= 32) {
        hrnax_split_direct_gumid_tile<32, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      } else {
        hrnax_split_direct_gumid_tile<64, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      }
    } else if constexpr (TM == 32) {
      if (rows_e <= 16) {
        hrnax_split_direct_gumid_tile<16, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      } else {
        hrnax_split_direct_gumid_tile<32, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      }
    } else if constexpr (TM == 16) {
      if (rows_e <= 8) {
        hrnax_split_direct_gumid_tile<8, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      } else {
        hrnax_split_direct_gumid_tile<16, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      }
    } else {
      hrnax_split_direct_gumid_tile<TM, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
    }
  } else {
    const uint e4 = expert - n8 - n6;
    const ulong row_bytes = hrnax_dl1_nax_row_bytes(T4_CODEC, uint(k_dim));
    const device uint8_t* w_exp = w_t4 + ulong(e4) * ulong(n_dim) * row_bytes;
    const uint tid = thread_index_in_threadgroup;
    if constexpr (TM == 64) {
      if (rows_e <= 16) {
        hrnax_dl1_gumid_tile<16, TN, TK, NSG, T4_CODEC>(x_raw, w_exp, dl1_lut, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      } else if (rows_e <= 32) {
        hrnax_dl1_gumid_tile<32, TN, TK, NSG, T4_CODEC>(x_raw, w_exp, dl1_lut, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_dl1_gumid_tile<64, TN, TK, NSG, T4_CODEC>(x_raw, w_exp, dl1_lut, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      }
    } else if constexpr (TM == 32) {
      if (rows_e <= 16) {
        hrnax_dl1_gumid_tile<16, TN, TK, NSG, T4_CODEC>(x_raw, w_exp, dl1_lut, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_dl1_gumid_tile<32, TN, TK, NSG, T4_CODEC>(x_raw, w_exp, dl1_lut, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      }
    } else if constexpr (TM == 16) {
      if (rows_e <= 8) {
        hrnax_dl1_gumid_tile<8, TN, TK, NSG, T4_CODEC>(x_raw, w_exp, dl1_lut, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_dl1_gumid_tile<16, TN, TK, NSG, T4_CODEC>(x_raw, w_exp, dl1_lut, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      }
    } else {
      hrnax_dl1_gumid_tile<TM, TN, TK, NSG, T4_CODEC>(x_raw, w_exp, dl1_lut, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
    }
  }
} else {
  if constexpr (T3_CODEC != 0) {
    const uint e3 = expert - n8 - n6 - n4;
    const ulong row_bytes = hrnax_dl1_nax_row_bytes(T3_CODEC, uint(k_dim));
    const device uint8_t* w_exp = w_t3 + ulong(e3) * ulong(n_dim) * row_bytes;
    const uint tid = thread_index_in_threadgroup;
    if constexpr (TM == 64) {
      if (rows_e <= 16) {
        hrnax_dl1_gumid_tile<16, TN, TK, NSG, T3_CODEC>(x_raw, w_exp, dl1_lut_t3, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      } else if (rows_e <= 32) {
        hrnax_dl1_gumid_tile<32, TN, TK, NSG, T3_CODEC>(x_raw, w_exp, dl1_lut_t3, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_dl1_gumid_tile<64, TN, TK, NSG, T3_CODEC>(x_raw, w_exp, dl1_lut_t3, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      }
    } else if constexpr (TM == 32) {
      if (rows_e <= 16) {
        hrnax_dl1_gumid_tile<16, TN, TK, NSG, T3_CODEC>(x_raw, w_exp, dl1_lut_t3, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_dl1_gumid_tile<32, TN, TK, NSG, T3_CODEC>(x_raw, w_exp, dl1_lut_t3, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      }
    } else if constexpr (TM == 16) {
      if (rows_e <= 8) {
        hrnax_dl1_gumid_tile<8, TN, TK, NSG, T3_CODEC>(x_raw, w_exp, dl1_lut_t3, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_dl1_gumid_tile<16, TN, TK, NSG, T3_CODEC>(x_raw, w_exp, dl1_lut_t3, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
      }
    } else {
      hrnax_dl1_gumid_tile<TM, TN, TK, NSG, T3_CODEC>(x_raw, w_exp, dl1_lut_t3, mid_tile, s_exp, down_su_exp, n0, rows_e, n_dim, k_dim, gate_cap, up_cap, wt, tid);
    }
  }
}
