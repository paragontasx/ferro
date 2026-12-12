// Clean-room double-narrow INT8-activation uniform T4 or T8 routed MoE Metal 4 NAX prefill.
// Macro: I8_TIER (4 or 8)
// Templates: TM (8/16/32/64), TN (64), NSG (1/2/4), T4_CODEC (0 = T4, 1 = Dl1_4b), OutT (float/float16_t/bfloat16_t)
// Inputs: x_i8 (U8), sx_sorted (F32), c_sorted (F32), w (U8), s (F16),
//         tile_exp (U32), tile_off (U32), tile_len (U32), dl1_lut (U8), n_dim (I32), k_dim (I32)
// Output: out_sorted (OutT, [nslots, n_dim])

threadgroup int32_t tg[(T4_CODEC > 0 && TM * TN < 2048) ? 2048 : (TM * TN)];

const uint ti = threadgroup_position_in_grid.x;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
const int rows_e = int(tile_len[ti]);
if (rows_e <= 0 || n0 >= n_dim) {
  return;
}

const uint tid = thread_index_in_threadgroup;
const uint expert = tile_exp[ti];
const uint row0 = tile_off[ti];

device int8_t* xi_raw = reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(x_i8 + ulong(row0) * ulong(k_dim)));
device OutT* out_tile = out_sorted + ulong(row0) * ulong(n_dim);
const device half* s_exp = s + ulong(expert) * ulong(n_dim);
const device float* sx_tile = sx_sorted + ulong(row0);
const device float* c_tile = c_sorted + ulong(row0);

#if I8_TIER == 4
const ulong w_row_bytes =
    (T4_CODEC > 0) ? hrnax_dl1_nax_row_bytes(T4_CODEC, uint(k_dim)) : ulong(k_dim / 2);
const ulong w_off = ulong(expert) * ulong(n_dim) * w_row_bytes;
if constexpr (T4_CODEC > 0) {
  const device uint8_t* w_exp = w + w_off;
  if constexpr (TM == 64) {
    if (rows_e <= 16) {
      hrnax_dl1_run_i8_nax_tile<16, TN, 64, NSG, T4_CODEC>(xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
    } else if (rows_e <= 32) {
      hrnax_dl1_run_i8_nax_tile<32, TN, 64, NSG, T4_CODEC>(xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
    } else {
      hrnax_dl1_run_i8_nax_tile<64, TN, 64, NSG, T4_CODEC>(xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
    }
  } else if constexpr (TM == 32) {
    if (rows_e <= 16) {
      hrnax_dl1_run_i8_nax_tile<16, TN, 64, NSG, T4_CODEC>(xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
    } else {
      hrnax_dl1_run_i8_nax_tile<32, TN, 64, NSG, T4_CODEC>(xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
    }
  } else if constexpr (TM == 16) {
    if (rows_e <= 8) {
      hrnax_dl1_run_i8_nax_tile<8, TN, 64, NSG, T4_CODEC>(xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
    } else {
      hrnax_dl1_run_i8_nax_tile<16, TN, 64, NSG, T4_CODEC>(xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
    }
  } else {
    hrnax_dl1_run_i8_nax_tile<TM, TN, 64, NSG, T4_CODEC>(xi_raw, w_exp, dl1_lut, out_tile, s_exp, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
  }
  return;
}
device uint8_t* w_raw = const_cast<device uint8_t*>(w + w_off);
using TB = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
#else
const ulong w_off = ulong(expert) * ulong(n_dim) * ulong(k_dim);
device int8_t* w_raw = reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w + w_off));
using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
#endif

if constexpr (TM == 64) {
  if (rows_e <= 16) {
    hrnax_moe_i8_direct_tile<16, TN, NSG>(xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
  } else if (rows_e <= 32) {
    hrnax_moe_i8_direct_tile<32, TN, NSG>(xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
  } else {
    hrnax_moe_i8_direct_tile<64, TN, NSG>(xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
  }
} else if constexpr (TM == 32) {
  if (rows_e <= 16) {
    hrnax_moe_i8_direct_tile<16, TN, NSG>(xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
  } else {
    hrnax_moe_i8_direct_tile<32, TN, NSG>(xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
  }
} else if constexpr (TM == 16) {
  if (rows_e <= 8) {
    hrnax_moe_i8_direct_tile<8, TN, NSG>(xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
  } else {
    hrnax_moe_i8_direct_tile<16, TN, NSG>(xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
  }
} else {
  hrnax_moe_i8_direct_tile<TM, TN, NSG>(xi_raw, B, out_tile, s_exp, sx_tile, c_tile, n0, n_dim, k_dim, rows_e, tg, tid);
}
