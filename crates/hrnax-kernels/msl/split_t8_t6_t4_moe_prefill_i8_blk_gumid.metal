// Clean-room Tier-2 block-scaled (`BLK_K` = 256, 128, or 0/row) INT8-activation contiguous
// SplitT8T6T4 register-fused `gate_up + softcap_swiglu * down_su -> MidT mid_out` Metal 4.1 NAX
// prefill kernel. Supports ALL tiers (`T8`, `T6`, `T4`, and ALL 9 `Direct-L1` codecs including
// `dl1_4.5b`) in ONE indirect dispatch while keeping TG SRAM <= 16 KiB (2 TGs/core on M5 Max).
//
// Templates: TM (8/16/32/64), TN (64), NSG (1/2/4), BLK_K (0/128/256),
//            HAS_T8 (bool), HAS_T6 (bool), HAS_T4 (bool),
//            T4_CODEC (0=T4, 1..9=Direct-L1), T3_CODEC (0=none, 2..6=Direct-L1),
//            MidT (float or float16_t)
// Inputs: x_i8 (U8), sx_sorted (F32), c_sorted (F32),
//         w_t8 (U8), w_t6_hi (U8), w_t6_lo (U8), w_t4 (U8), w_t3 (U8),
//         dl1_lut (U8), dl1_lut_t3 (U8),
//         s (F16, [E, 2*inter]), down_su (F16, [E, inter]),
//         tile_exp (U32), tile_off (U32), tile_len (U32),
//         n_dim (I32 = 2*inter), k_dim (I32), n8 (U32), n6 (U32), n4 (U32),
//         gate_cap (F32), up_cap (F32), nslots (U32)
// Output: mid_out (MidT, [nslots, inter])
// Launch: indirect [active_tiles, ceil(n_dim/TN), 1], group = [NSG * 32, 1, 1]

constexpr int TK = (HAS_T4 && T4_CODEC == 0) ? 64 : 128;
constexpr bool NEEDS_WT = HAS_T6 || (HAS_T4 && T4_CODEC != 0) || (T3_CODEC != 0);
constexpr int WT_BYTES = NEEDS_WT ? (2 * TN * TK) : 16;
threadgroup int8_t wt[WT_BYTES];

const uint ti = threadgroup_position_in_grid.x;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
const int rows_e = int(tile_len[ti]);
if (rows_e <= 0 || n0 >= n_dim) {
  return;
}

const uint tid = thread_index_in_threadgroup;
const uint expert = tile_exp[ti];
const uint row0 = tile_off[ti];
const int inter = n_dim >> 1;

device int8_t* xi_raw =
    reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(x_i8 + ulong(row0) * ulong(k_dim)));
const device float* sx_tile = sx_sorted + ulong(row0);
const device float* c_tile = c_sorted + ulong(row0);
const device half* s_exp = s + ulong(expert) * ulong(n_dim);
const device half* down_su_exp = down_su + ulong(expert) * ulong(inter);
device MidT* mid_tile = mid_out + ulong(row0) * ulong(inter);

if (expert < n8) {
  if constexpr (HAS_T8) {
    const ulong w_off = ulong(expert) * ulong(n_dim) * ulong(k_dim);
    device int8_t* w_raw =
        reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w_t8 + w_off));
    using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
    if constexpr (TM == 64) {
      if (rows_e <= 16) {
        hrnax_i8_blk_direct_tile<16, TN, NSG, BLK_K, true>(
            xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      } else if (rows_e <= 32) {
        hrnax_i8_blk_direct_tile<32, TN, NSG, BLK_K, true>(
            xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      } else {
        hrnax_i8_blk_direct_tile<64, TN, NSG, BLK_K, true>(
            xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      }
    } else if constexpr (TM == 32) {
      if (rows_e <= 16) {
        hrnax_i8_blk_direct_tile<16, TN, NSG, BLK_K, true>(
            xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      } else {
        hrnax_i8_blk_direct_tile<32, TN, NSG, BLK_K, true>(
            xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      }
    } else if constexpr (TM == 16) {
      if (rows_e <= 8) {
        hrnax_i8_blk_direct_tile<8, TN, NSG, BLK_K, true>(
            xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      } else {
        hrnax_i8_blk_direct_tile<16, TN, NSG, BLK_K, true>(
            xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      }
    } else {
      hrnax_i8_blk_direct_tile<TM, TN, NSG, BLK_K, true>(
          xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
    }
  }
} else if (expert < n8 + n6) {
  if constexpr (HAS_T6) {
    const uint e6 = expert - n8;
    const device uint8_t* wh = w_t6_hi + ulong(e6) * ulong(n_dim) * ulong(k_dim / 2);
    const device uint8_t* wl = w_t6_lo + ulong(e6) * ulong(n_dim) * ulong(k_dim / 4);
    if constexpr (TM == 64) {
      if (rows_e <= 16) {
        hrnax_i8_blk_tg_tile<16, TN, TK, NSG, BLK_K, 0, true>(
            xi_raw, wh, wl, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      } else if (rows_e <= 32) {
        hrnax_i8_blk_tg_tile<32, TN, TK, NSG, BLK_K, 0, true>(
            xi_raw, wh, wl, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_i8_blk_tg_tile<64, TN, TK, NSG, BLK_K, 0, true>(
            xi_raw, wh, wl, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      }
    } else if constexpr (TM == 32) {
      if (rows_e <= 16) {
        hrnax_i8_blk_tg_tile<16, TN, TK, NSG, BLK_K, 0, true>(
            xi_raw, wh, wl, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_i8_blk_tg_tile<32, TN, TK, NSG, BLK_K, 0, true>(
            xi_raw, wh, wl, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      }
    } else if constexpr (TM == 16) {
      if (rows_e <= 8) {
        hrnax_i8_blk_tg_tile<8, TN, TK, NSG, BLK_K, 0, true>(
            xi_raw, wh, wl, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_i8_blk_tg_tile<16, TN, TK, NSG, BLK_K, 0, true>(
            xi_raw, wh, wl, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      }
    } else {
      hrnax_i8_blk_tg_tile<TM, TN, TK, NSG, BLK_K, 0, true>(
          xi_raw, wh, wl, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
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
          hrnax_i8_blk_direct_tile<16, TN, NSG, BLK_K, true>(
              xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
        } else if (rows_e <= 32) {
          hrnax_i8_blk_direct_tile<32, TN, NSG, BLK_K, true>(
              xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
        } else {
          hrnax_i8_blk_direct_tile<64, TN, NSG, BLK_K, true>(
              xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
        }
      } else if constexpr (TM == 32) {
        if (rows_e <= 16) {
          hrnax_i8_blk_direct_tile<16, TN, NSG, BLK_K, true>(
              xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
        } else {
          hrnax_i8_blk_direct_tile<32, TN, NSG, BLK_K, true>(
              xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
        }
      } else if constexpr (TM == 16) {
        if (rows_e <= 8) {
          hrnax_i8_blk_direct_tile<8, TN, NSG, BLK_K, true>(
              xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
        } else {
          hrnax_i8_blk_direct_tile<16, TN, NSG, BLK_K, true>(
              xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
        }
      } else {
        hrnax_i8_blk_direct_tile<TM, TN, NSG, BLK_K, true>(
            xi_raw, B, sx_tile, nslots, c_tile, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
      }
    } else {
      const ulong row_bytes = hrnax_dl1_nax_row_bytes(T4_CODEC, uint(k_dim));
      const device uint8_t* w_exp = w_t4 + ulong(e4) * ulong(n_dim) * row_bytes;
      if constexpr (TM == 64) {
        if (rows_e <= 16) {
          hrnax_i8_blk_tg_tile<16, TN, TK, NSG, BLK_K, T4_CODEC, true>(
              xi_raw, w_exp, dl1_lut, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
        } else if (rows_e <= 32) {
          hrnax_i8_blk_tg_tile<32, TN, TK, NSG, BLK_K, T4_CODEC, true>(
              xi_raw, w_exp, dl1_lut, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
        } else {
          hrnax_i8_blk_tg_tile<64, TN, TK, NSG, BLK_K, T4_CODEC, true>(
              xi_raw, w_exp, dl1_lut, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
        }
      } else if constexpr (TM == 32) {
        if (rows_e <= 16) {
          hrnax_i8_blk_tg_tile<16, TN, TK, NSG, BLK_K, T4_CODEC, true>(
              xi_raw, w_exp, dl1_lut, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
        } else {
          hrnax_i8_blk_tg_tile<32, TN, TK, NSG, BLK_K, T4_CODEC, true>(
              xi_raw, w_exp, dl1_lut, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
        }
      } else if constexpr (TM == 16) {
        if (rows_e <= 8) {
          hrnax_i8_blk_tg_tile<8, TN, TK, NSG, BLK_K, T4_CODEC, true>(
              xi_raw, w_exp, dl1_lut, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
        } else {
          hrnax_i8_blk_tg_tile<16, TN, TK, NSG, BLK_K, T4_CODEC, true>(
              xi_raw, w_exp, dl1_lut, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
        }
      } else {
        hrnax_i8_blk_tg_tile<TM, TN, TK, NSG, BLK_K, T4_CODEC, true>(
            xi_raw, w_exp, dl1_lut, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      }
    }
  }
} else {
  if constexpr (T3_CODEC != 0) {
    const uint e3 = expert - n8 - n6 - n4;
    const ulong row_bytes = hrnax_dl1_nax_row_bytes(T3_CODEC, uint(k_dim));
    const device uint8_t* w_exp = w_t3 + ulong(e3) * ulong(n_dim) * row_bytes;
    if constexpr (TM == 64) {
      if (rows_e <= 16) {
        hrnax_i8_blk_tg_tile<16, TN, TK, NSG, BLK_K, T3_CODEC, true>(
            xi_raw, w_exp, dl1_lut_t3, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      } else if (rows_e <= 32) {
        hrnax_i8_blk_tg_tile<32, TN, TK, NSG, BLK_K, T3_CODEC, true>(
            xi_raw, w_exp, dl1_lut_t3, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_i8_blk_tg_tile<64, TN, TK, NSG, BLK_K, T3_CODEC, true>(
            xi_raw, w_exp, dl1_lut_t3, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      }
    } else if constexpr (TM == 32) {
      if (rows_e <= 16) {
        hrnax_i8_blk_tg_tile<16, TN, TK, NSG, BLK_K, T3_CODEC, true>(
            xi_raw, w_exp, dl1_lut_t3, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_i8_blk_tg_tile<32, TN, TK, NSG, BLK_K, T3_CODEC, true>(
            xi_raw, w_exp, dl1_lut_t3, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      }
    } else if constexpr (TM == 16) {
      if (rows_e <= 8) {
        hrnax_i8_blk_tg_tile<8, TN, TK, NSG, BLK_K, T3_CODEC, true>(
            xi_raw, w_exp, dl1_lut_t3, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      } else {
        hrnax_i8_blk_tg_tile<16, TN, TK, NSG, BLK_K, T3_CODEC, true>(
            xi_raw, w_exp, dl1_lut_t3, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
      }
    } else {
      hrnax_i8_blk_tg_tile<TM, TN, TK, NSG, BLK_K, T3_CODEC, true>(
          xi_raw, w_exp, dl1_lut_t3, sx_tile, nslots, nullptr, s_exp, down_su_exp, mid_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap, wt, tid);
    }
  }
}
