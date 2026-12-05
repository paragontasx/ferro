// Clean-room T4 routed-expert register-fused gate_up + softcap_swiglu * down_su -> mid_pre (MidT: F32 or F16).
// Eliminates the full [nslots, 2 * inter] F32 gu_sorted DRAM write+read and down_su gather in
// the subsequent rotation pass, halving intermediate MoE DRAM traffic.
//
// Templates: TM (8, 16, 32, or 64), TN (64), NSG (1, 2, or 4), MidT (float or float16_t)
// Inputs: x_sorted (F16, [nslots, k_dim]), c_sorted (F32, [nslots]),
//         w (U8 packed int4b, [E, 2*inter, k_dim/2]), s (F16, [E, 2*inter]),
//         down_su (F16, [E, inter]),
//         tile_exp (U32), tile_off (U32), tile_len (U32),
//         n_dim (I32 = 2 * inter), k_dim (I32), gate_cap (F32), up_cap (F32)
// Output: mid_out (MidT, [nslots, inter])
// Launch: grid = [max_tiles * NSG * 32, ceil((2 * inter) / TN), 1], group = [NSG * 32, 1, 1]

const uint ti = threadgroup_position_in_grid.x;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
const int rows_e = int(tile_len[ti]);
if (rows_e <= 0 || n0 >= n_dim) {
  return;
}

const uint expert = tile_exp[ti];
const uint row0 = tile_off[ti];
const int inter = n_dim >> 1;

const ulong w_exp_off = ulong(expert) * ulong(n_dim) * ulong(k_dim / 2);
const ulong s_exp_off = ulong(expert) * ulong(n_dim);
const ulong su_exp_off = ulong(expert) * ulong(inter);

device half* x_raw = const_cast<device half*>(x_sorted + ulong(row0) * ulong(k_dim));
device uint8_t* w_raw = const_cast<device uint8_t*>(w + w_exp_off);
using TB = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));

device MidT* mid_tile = mid_out + ulong(row0) * ulong(inter);
const device half* s_exp = s + s_exp_off;
const device half* down_su_exp = down_su + su_exp_off;
const device float* c_tile = c_sorted + ulong(row0);

if constexpr (TM == 64) {
  if (rows_e <= 16) {
    hrnax_t4_gumid_tile<16, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
  } else if (rows_e <= 32) {
    hrnax_t4_gumid_tile<32, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
  } else {
    hrnax_t4_gumid_tile<64, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
  }
} else if constexpr (TM == 32) {
  if (rows_e <= 16) {
    hrnax_t4_gumid_tile<16, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
  } else {
    hrnax_t4_gumid_tile<32, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
  }
} else if constexpr (TM == 16) {
  if (rows_e <= 8) {
    hrnax_t4_gumid_tile<8, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
  } else {
    hrnax_t4_gumid_tile<16, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
  }
} else {
  hrnax_t4_gumid_tile<TM, TN, NSG>(x_raw, B, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, k_dim, rows_e, gate_cap, up_cap);
}
