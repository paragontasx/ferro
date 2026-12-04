// From-scratch T4 routed-expert per-row scaled Metal 4 NAX prefill kernel (0 block breaks).
// Grid places tile index `ti` along X and `n0` along Y so consecutive tiles of the same expert
// reuse their 73 KB weight stripe in L2/SLC; active tiles run a threadgroup-uniform tail-sized
// `matmul2d` and store F32 outputs via hardware cooperative tensor `acc.store(mC)`.
//
// Templates: TM (8, 16, 32, or 64), TN (64 or 128), NSG (1, 2, or 4), OutT (float/bfloat16_t/float16_t)
// Inputs: x_sorted (F16, [nslots, k_dim]), c_sorted (F32, [nslots]),
//         w (U8 packed int4b, [E, n_dim, k_dim/2]), s (F16, [E, n_dim]),
//         tile_exp (U32, [max_tiles]), tile_off (U32, [max_tiles]), tile_len (U32, [max_tiles]),
//         n_dim (I32 scalar), k_dim (I32 scalar)
// Output: out_sorted (OutT, [nslots, n_dim])
// Launch: grid = [max_tiles * NSG * 32, ceil(n_dim/TN), 1], group = [NSG * 32, 1, 1]

const uint ti = threadgroup_position_in_grid.x;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
const int rows_e = int(tile_len[ti]);
if (rows_e <= 0 || n0 >= n_dim) {
  return;
}

const uint expert = tile_exp[ti];
const uint row0 = tile_off[ti];

const ulong w_exp_off = ulong(expert) * ulong(n_dim) * ulong(k_dim / 2);
const ulong s_exp_off = ulong(expert) * ulong(n_dim);

device half* x_raw = const_cast<device half*>(x_sorted + ulong(row0) * ulong(k_dim));
device uint8_t* w_raw = const_cast<device uint8_t*>(w + w_exp_off);
using TB = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));

device OutT* out_tile = out_sorted + ulong(row0) * ulong(n_dim);
const device half* s_exp = s + s_exp_off;
const device float* c_tile = c_sorted + ulong(row0);

if constexpr (TM == 64) {
  if (rows_e <= 16) {
    hrnax_moe_run_nax_tile<16, TN, NSG>(x_raw, B, out_tile, s_exp, c_tile, n0, n_dim, k_dim, rows_e);
  } else if (rows_e <= 32) {
    hrnax_moe_run_nax_tile<32, TN, NSG>(x_raw, B, out_tile, s_exp, c_tile, n0, n_dim, k_dim, rows_e);
  } else {
    hrnax_moe_run_nax_tile<64, TN, NSG>(x_raw, B, out_tile, s_exp, c_tile, n0, n_dim, k_dim, rows_e);
  }
} else if constexpr (TM == 32) {
  if (rows_e <= 16) {
    hrnax_moe_run_nax_tile<16, TN, NSG>(x_raw, B, out_tile, s_exp, c_tile, n0, n_dim, k_dim, rows_e);
  } else {
    hrnax_moe_run_nax_tile<32, TN, NSG>(x_raw, B, out_tile, s_exp, c_tile, n0, n_dim, k_dim, rows_e);
  }
} else if constexpr (TM == 16) {
  if (rows_e <= 8) {
    hrnax_moe_run_nax_tile<8, TN, NSG>(x_raw, B, out_tile, s_exp, c_tile, n0, n_dim, k_dim, rows_e);
  } else {
    hrnax_moe_run_nax_tile<16, TN, NSG>(x_raw, B, out_tile, s_exp, c_tile, n0, n_dim, k_dim, rows_e);
  }
} else {
  hrnax_moe_run_nax_tile<TM, TN, NSG>(x_raw, B, out_tile, s_exp, c_tile, n0, n_dim, k_dim, rows_e);
}
