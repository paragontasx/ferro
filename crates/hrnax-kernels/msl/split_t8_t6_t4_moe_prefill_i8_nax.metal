// Clean-room double-narrow INT8-activation contiguous SplitT8T6T4 routed-expert Metal 4 NAX prefill.
// Every tile `ti` owns one expert `tile_exp[ti]`:
//   - [0..n8)     -> direct int8_t x int8_t -> int32_t (~120 TOPS)
//   - [n8..n8+n6) -> algebraic 4*(int8_t x int4b) + (uint8_t x uint2b) - 128*u2_sum (L1 SWAR u2_sum)
//   - [n8+n6..n8+n6+n4) -> direct int8_t x int4b -> int32_t (~113 TOPS) or Direct-L1 TG-aliased int8_t
//   - [n8+n6+n4..E)     -> optional 4th tier Direct-L1 (T3_CODEC != 0) TG-aliased int8_t
// All tiers share ONE <=16 KiB TG tile (`tg[TG_WORDS]`), preserving 2 TGs/core occupancy on M5 Max!
//
// Templates: TM (8/16/32/64), TN (64), NSG (1/2/4), HAS_T8 (bool), HAS_T6 (bool), HAS_T4 (bool),
//            T4_CODEC (0=T4, 1=Dl1_4b, 2=Dl1_3b, 3=Dl1_2b),
//            T3_CODEC (0=none, 2=Dl1_3b, 3=Dl1_2b)
// Inputs: x_i8 (U8), x_u8 (U8), sx_sorted (F32), c_sorted (F32),
//         w_t8 (U8), w_t6_hi (U8), w_t6_lo (U8), w_t4 (U8), w_t3 (U8),
//         dl1_lut (U8), dl1_lut_t3 (U8),
//         s (F16, [E, n_dim]), tile_exp (U32), tile_off (U32), tile_len (U32),
//         n_dim (I32), k_dim (I32), n8 (U32), n6 (U32), n4 (U32)
// Output: out_sorted (F32, [nslots, n_dim])
// Launch: grid = [max_tiles * NSG * 32, ceil(n_dim/TN), 1] (or indirect [active_tiles, ceil(n_dim/TN), 1]),
//         group = [NSG * 32, 1, 1]

constexpr int TK = 64;
constexpr int TG_WORDS = (TM * TN >= 2048) ? (TM * TN) : 2048;
threadgroup int32_t tg[TG_WORDS];

const uint ti = threadgroup_position_in_grid.x;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
const int rows_e = int(tile_len[ti]);
if (rows_e <= 0 || n0 >= n_dim) {
  return;
}

const uint tid = thread_index_in_threadgroup;
const uint expert = tile_exp[ti];
const uint row0 = tile_off[ti];

device int8_t* xi_raw =
    reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(x_i8 + ulong(row0) * ulong(k_dim)));
device float* out_tile = out_sorted + ulong(row0) * ulong(n_dim);
const device half* s_exp = s + ulong(expert) * ulong(n_dim);
const device float* sx_tile = sx_sorted + ulong(row0);
const device float* c_tile = c_sorted + ulong(row0);

if (expert < n8) {
  if constexpr (HAS_T8) {
    const ulong w_off = ulong(expert) * ulong(n_dim) * ulong(k_dim);
    device int8_t* w_raw =
        reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w_t8 + w_off));
    using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
    if constexpr (TM == 64) {
      if (rows_e <= 16) {
        hrnax_moe_i8_direct_tile<16, TN, NSG>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      } else if (rows_e <= 32) {
        hrnax_moe_i8_direct_tile<32, TN, NSG>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      } else {
        hrnax_moe_i8_direct_tile<64, TN, NSG>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      }
    } else if constexpr (TM == 32) {
      if (rows_e <= 16) {
        hrnax_moe_i8_direct_tile<16, TN, NSG>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      } else {
        hrnax_moe_i8_direct_tile<32, TN, NSG>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      }
    } else if constexpr (TM == 16) {
      if (rows_e <= 8) {
        hrnax_moe_i8_direct_tile<8, TN, NSG>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      } else {
        hrnax_moe_i8_direct_tile<16, TN, NSG>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      }
    } else {
      hrnax_moe_i8_direct_tile<TM, TN, NSG>(
          xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
    }
  }
} else if (expert < n8 + n6) {
  if constexpr (HAS_T6) {
    const uint e6 = expert - n8;
    device uint8_t* xu_raw = const_cast<device uint8_t*>(x_u8 + ulong(row0) * ulong(k_dim));
    device uint8_t* wh =
        const_cast<device uint8_t*>(w_t6_hi + ulong(e6) * ulong(n_dim) * ulong(k_dim / 2));
    device uint8_t* wl =
        const_cast<device uint8_t*>(w_t6_lo + ulong(e6) * ulong(n_dim) * ulong(k_dim / 4));
    if constexpr (TM == 64) {
      if (rows_e <= 16) {
        hrnax_moe_i8_t6_tile<16, TN, NSG>(
            xi_raw, xu_raw, wh, wl, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e,
            tg, tid);
      } else if (rows_e <= 32) {
        hrnax_moe_i8_t6_tile<32, TN, NSG>(
            xi_raw, xu_raw, wh, wl, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e,
            tg, tid);
      } else {
        hrnax_moe_i8_t6_tile<64, TN, NSG>(
            xi_raw, xu_raw, wh, wl, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e,
            tg, tid);
      }
    } else if constexpr (TM == 32) {
      if (rows_e <= 16) {
        hrnax_moe_i8_t6_tile<16, TN, NSG>(
            xi_raw, xu_raw, wh, wl, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e,
            tg, tid);
      } else {
        hrnax_moe_i8_t6_tile<32, TN, NSG>(
            xi_raw, xu_raw, wh, wl, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e,
            tg, tid);
      }
    } else if constexpr (TM == 16) {
      if (rows_e <= 8) {
        hrnax_moe_i8_t6_tile<8, TN, NSG>(
            xi_raw, xu_raw, wh, wl, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e,
            tg, tid);
      } else {
        hrnax_moe_i8_t6_tile<16, TN, NSG>(
            xi_raw, xu_raw, wh, wl, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e,
            tg, tid);
      }
    } else {
      hrnax_moe_i8_t6_tile<TM, TN, NSG>(
          xi_raw, xu_raw, wh, wl, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg,
          tid);
    }
  }
} else if (T3_CODEC == 0 || expert < n8 + n6 + n4) {
  if constexpr (HAS_T4) {
    const uint e4 = expert - n8 - n6;
    if constexpr (T4_CODEC == 0) {
      const ulong w_off = ulong(e4) * ulong(n_dim) * ulong(k_dim / 2);
      device uint8_t* w_raw = const_cast<device uint8_t*>(w_t4 + w_off);
      using TB = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
      TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
      if constexpr (TM == 64) {
        if (rows_e <= 16) {
          hrnax_moe_i8_direct_tile<16, TN, NSG>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else if (rows_e <= 32) {
          hrnax_moe_i8_direct_tile<32, TN, NSG>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else {
          hrnax_moe_i8_direct_tile<64, TN, NSG>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        }
      } else if constexpr (TM == 32) {
        if (rows_e <= 16) {
          hrnax_moe_i8_direct_tile<16, TN, NSG>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else {
          hrnax_moe_i8_direct_tile<32, TN, NSG>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        }
      } else if constexpr (TM == 16) {
        if (rows_e <= 8) {
          hrnax_moe_i8_direct_tile<8, TN, NSG>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else {
          hrnax_moe_i8_direct_tile<16, TN, NSG>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        }
      } else {
        hrnax_moe_i8_direct_tile<TM, TN, NSG>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      }
    } else if constexpr (DL1_DECODE_ONCE) {
      const ulong w_off = ulong(e4) * ulong(n_dim) * ulong(k_dim);
      device int8_t* w_raw =
          reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w_t4 + w_off));
      using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
      TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
      if constexpr (TM == 64) {
        if (rows_e <= 16) {
          hrnax_moe_i8_direct_tile<16, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else if (rows_e <= 32) {
          hrnax_moe_i8_direct_tile<32, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else {
          hrnax_moe_i8_direct_tile<64, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        }
      } else if constexpr (TM == 32) {
        if (rows_e <= 16) {
          hrnax_moe_i8_direct_tile<16, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else {
          hrnax_moe_i8_direct_tile<32, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        }
      } else if constexpr (TM == 16) {
        if (rows_e <= 8) {
          hrnax_moe_i8_direct_tile<8, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else {
          hrnax_moe_i8_direct_tile<16, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        }
      } else {
        hrnax_moe_i8_direct_tile<TM, TN, NSG, TB, float, false>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      }
    } else {
      const ulong row_bytes = hrnax_dl1_nax_row_bytes(T4_CODEC, uint(k_dim));
      const device uint8_t* w_exp = w_t4 + ulong(e4) * ulong(n_dim) * row_bytes;
      if constexpr (TM == 64) {
        if (rows_e <= 16) {
          hrnax_dl1_run_i8_nax_tile<16, TN, TK, NSG, T4_CODEC>(
              xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
        } else if (rows_e <= 32) {
          hrnax_dl1_run_i8_nax_tile<32, TN, TK, NSG, T4_CODEC>(
              xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
        } else {
          hrnax_dl1_run_i8_nax_tile<64, TN, TK, NSG, T4_CODEC>(
              xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
        }
      } else if constexpr (TM == 32) {
        if (rows_e <= 16) {
          hrnax_dl1_run_i8_nax_tile<16, TN, TK, NSG, T4_CODEC>(
              xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
        } else {
          hrnax_dl1_run_i8_nax_tile<32, TN, TK, NSG, T4_CODEC>(
              xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
        }
      } else if constexpr (TM == 16) {
        if (rows_e <= 8) {
          hrnax_dl1_run_i8_nax_tile<8, TN, TK, NSG, T4_CODEC>(
              xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
        } else {
          hrnax_dl1_run_i8_nax_tile<16, TN, TK, NSG, T4_CODEC>(
              xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
        }
      } else {
        hrnax_dl1_run_i8_nax_tile<TM, TN, TK, NSG, T4_CODEC>(
            xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
      }
    }
  }
} else {
  if constexpr (T3_CODEC != 0) {
    const uint e3 = expert - n8 - n6 - n4;
    if constexpr (DL1_DECODE_ONCE) {
      const ulong w_off = ulong(e3) * ulong(n_dim) * ulong(k_dim);
      device int8_t* w_raw =
          reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w_t3 + w_off));
      using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
      TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
      if constexpr (TM == 64) {
        if (rows_e <= 16) {
          hrnax_moe_i8_direct_tile<16, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else if (rows_e <= 32) {
          hrnax_moe_i8_direct_tile<32, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else {
          hrnax_moe_i8_direct_tile<64, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        }
      } else if constexpr (TM == 32) {
        if (rows_e <= 16) {
          hrnax_moe_i8_direct_tile<16, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else {
          hrnax_moe_i8_direct_tile<32, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        }
      } else if constexpr (TM == 16) {
        if (rows_e <= 8) {
          hrnax_moe_i8_direct_tile<8, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        } else {
          hrnax_moe_i8_direct_tile<16, TN, NSG, TB, float, false>(
              xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
        }
      } else {
        hrnax_moe_i8_direct_tile<TM, TN, NSG, TB, float, false>(
            xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
      }
    } else {
    const ulong row_bytes = hrnax_dl1_nax_row_bytes(T3_CODEC, uint(k_dim));
    const device uint8_t* w_exp = w_t3 + ulong(e3) * ulong(n_dim) * row_bytes;
    if constexpr (TM == 64) {
      if (rows_e <= 16) {
        hrnax_dl1_run_i8_nax_tile<16, TN, TK, NSG, T3_CODEC>(
            xi_raw, w_exp, dl1_lut_t3, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
      } else if (rows_e <= 32) {
        hrnax_dl1_run_i8_nax_tile<32, TN, TK, NSG, T3_CODEC>(
            xi_raw, w_exp, dl1_lut_t3, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
      } else {
        hrnax_dl1_run_i8_nax_tile<64, TN, TK, NSG, T3_CODEC>(
            xi_raw, w_exp, dl1_lut_t3, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
      }
    } else if constexpr (TM == 32) {
      if (rows_e <= 16) {
        hrnax_dl1_run_i8_nax_tile<16, TN, TK, NSG, T3_CODEC>(
            xi_raw, w_exp, dl1_lut_t3, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
      } else {
        hrnax_dl1_run_i8_nax_tile<32, TN, TK, NSG, T3_CODEC>(
            xi_raw, w_exp, dl1_lut_t3, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
      }
    } else if constexpr (TM == 16) {
      if (rows_e <= 8) {
        hrnax_dl1_run_i8_nax_tile<8, TN, TK, NSG, T3_CODEC>(
            xi_raw, w_exp, dl1_lut_t3, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
      } else {
        hrnax_dl1_run_i8_nax_tile<16, TN, TK, NSG, T3_CODEC>(
            xi_raw, w_exp, dl1_lut_t3, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
      }
    } else {
        hrnax_dl1_run_i8_nax_tile<TM, TN, TK, NSG, T3_CODEC>(
            xi_raw, w_exp, dl1_lut_t3, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
      }
    }
  }
}
