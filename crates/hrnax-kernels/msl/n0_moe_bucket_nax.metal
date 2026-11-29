// From-scratch Gate N0 hot-bucket Metal 4 NAX decode kernel (NVFP4 / MXFP8, cnt >= MIN_CNT).
// Reads contiguous x_hot[PASSES, nslots, k_dim], runs tail-specialized threadgroup-decode matmul2d,
// and scatters directly to slot-ordered out[b_out[bi * CAP + mi], ni].
//
// Templates: CAP (32 or 64), TW (half/bfloat), TN, TK, NSG, DB, SEG, TINY, PASSES
// Inputs: x_hot (TW, [PASSES, nslots, k_dim]), w (U8), sc (U8),
//         [NVFP4: g (F32, [E]) | MXFP8: rexp (U8, [E, n_dim])],
//         b_exp (U32, [nslots]), b_out (U32, [nslots * CAP]),
//         hot_bi (U32, [max_hot]), hot_off (U32, [max_hot]), hot_cnt (U32, [max_hot]),
//         n_dim (I32), k_dim (I32), nslots (I32)
// Output: out (F32, [nslots, n_dim])
// Launch: grid = [max_hot * NSG * 32, ceil(n_dim / TN), 1], group = [NSG * 32, 1, 1]

const uint hi = threadgroup_position_in_grid.x;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
const int rows_e = int(hot_cnt[hi]);
if (rows_e <= 0 || n0 >= n_dim) {
  return;
}

const uint bi = hot_bi[hi];
const uint row0 = hot_off[hi];
const uint expert = b_exp[bi];
const uint tid = thread_index_in_threadgroup;

threadgroup uint tg_out[CAP];
if (tid < uint(rows_e)) {
  tg_out[tid] = b_out[bi * uint(CAP) + tid];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const ulong plane_stride = ulong(nslots) * ulong(k_dim);
const device TW* x_tile = x_hot + ulong(row0) * ulong(k_dim);
const device uint8_t* w_exp = w + ulong(expert) * ulong(n_dim) * n0_w_row_bytes_dyn<TW>(k_dim);
#if N0_FMT == 1
const device uint8_t* s_exp = sc + ulong(expert) * ulong(n_dim) * n0_s_row_bytes_dyn(k_dim);
const device uint8_t* rexp_exp = sc;
const float g_e = TINY ? g[expert] * 16384.0f : g[expert];
#elif N0_FMT == 2
const device uint8_t* s_exp = sc + ulong(expert) * ulong(n_dim) * n0_s_row_bytes_dyn(k_dim);
const device uint8_t* rexp_exp = rexp + ulong(expert) * ulong(n_dim);
const float g_e = 1.0f;
#endif

threadgroup TW wt[(DB ? 2 : 1) * TN * TK];
if (rows_e <= 16) {
  n0_bucket_nax_tile<16, TN, TK, NSG, TW, DB, SEG, TINY, PASSES>(
      x_tile, plane_stride, w_exp, s_exp, rexp_exp, g_e, out, tg_out,
      n0, n_dim, k_dim, rows_e, wt, tid);
} else if (rows_e <= 32) {
  n0_bucket_nax_tile<32, TN, TK, NSG, TW, DB, SEG, TINY, PASSES>(
      x_tile, plane_stride, w_exp, s_exp, rexp_exp, g_e, out, tg_out,
      n0, n_dim, k_dim, rows_e, wt, tid);
} else {
  n0_bucket_nax_tile<64, TN, TK, NSG, TW, DB, SEG, TINY, PASSES>(
      x_tile, plane_stride, w_exp, s_exp, rexp_exp, g_e, out, tg_out,
      n0, n_dim, k_dim, rows_e, wt, tid);
}
