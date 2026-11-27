// From-scratch Gate N0 register-fused routed-expert `gate_up` + soft-capped SwiGLU + multi-plane
// split into `mid_out` (`[MID_PASSES, nslots, inter]`, zero `gu` DRAM write, zero extra smem!).
//
// Templates: TW (half/bfloat), MidT (half/bfloat), TM (16/32/64/128), TN (multiple of 4),
//            TK (multiple of 32, divides K), NSG, DB, SEG (16/32), TINY,
//            PASSES (1..=3), MID_PASSES (1..=3)
// Inputs: x_sorted (TW, [PASSES, nslots, k_dim]), w (U8), sc (U8),
//         [NVFP4: g (F32, [E]) | MXFP8: rexp (U8, [E, n_dim])],
//         tile_exp, tile_off, tile_len (U32), n_dim, k_dim, nslots (I32),
//         gcap, ucap (F32)
// Output: mid_out (MidT, [MID_PASSES, nslots, n_dim / 2])
// Launch: grid = [max_tiles * NSG * 32, ceil(n_dim/TN), 1], group = [NSG * 32, 1, 1]

const uint ti = threadgroup_position_in_grid.x;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
const int rows_e = int(tile_len[ti]);
if (rows_e <= 0 || n0 >= n_dim) {
  return;
}
const uint expert = tile_exp[ti];
const uint row0 = tile_off[ti];
const uint tid = thread_index_in_threadgroup;

const ulong plane_stride = ulong(nslots) * ulong(k_dim);
const device TW* x_tile = x_sorted + ulong(row0) * ulong(k_dim);
const device uint8_t* w_exp = w + ulong(expert) * ulong(n_dim) * n0_w_row_bytes_dyn<TW>(k_dim);
#if N0_FMT == 1
const device uint8_t* s_exp = sc + ulong(expert) * ulong(n_dim) * n0_s_row_bytes_dyn(k_dim);
const device uint8_t* rexp_exp = sc;
const float g_e = TINY ? g[expert] * 16384.0f : g[expert];
#elif N0_FMT == 2
const device uint8_t* s_exp = sc + ulong(expert) * ulong(n_dim) * n0_s_row_bytes_dyn(k_dim);
const device uint8_t* rexp_exp = rexp + ulong(expert) * ulong(n_dim);
const float g_e = 1.0f;
#else
const device uint8_t* s_exp = w;
const device uint8_t* rexp_exp = w;
const float g_e = 1.0f;
#endif

threadgroup TW wt[(DB ? 2 : 1) * TN * TK];
if (rows_e <= 16 || TM == 16) {
  n0_prefill_gumid_tile<16, TN, TK, NSG, TW, MidT, DB, SEG, TINY, PASSES, MID_PASSES>(
      x_tile, plane_stride, w_exp, s_exp, rexp_exp, g_e, mid_out,
      n0, n_dim, k_dim, rows_e, row0, uint(nslots), gcap, ucap, wt, tid);
} else if (rows_e <= 32 || TM == 32) {
  n0_prefill_gumid_tile<(TM >= 32 ? 32 : 16), TN, TK, NSG, TW, MidT, DB, SEG, TINY, PASSES, MID_PASSES>(
      x_tile, plane_stride, w_exp, s_exp, rexp_exp, g_e, mid_out,
      n0, n_dim, k_dim, rows_e, row0, uint(nslots), gcap, ucap, wt, tid);
} else if (rows_e <= 64 || TM == 64) {
  n0_prefill_gumid_tile<(TM >= 64 ? 64 : 16), TN, TK, NSG, TW, MidT, DB, SEG, TINY, PASSES, MID_PASSES>(
      x_tile, plane_stride, w_exp, s_exp, rexp_exp, g_e, mid_out,
      n0, n_dim, k_dim, rows_e, row0, uint(nslots), gcap, ucap, wt, tid);
} else {
  n0_prefill_gumid_tile<TM, TN, TK, NSG, TW, MidT, DB, SEG, TINY, PASSES, MID_PASSES>(
      x_tile, plane_stride, w_exp, s_exp, rexp_exp, g_e, mid_out,
      n0, n_dim, k_dim, rows_e, row0, uint(nslots), gcap, ucap, wt, tid);
}
