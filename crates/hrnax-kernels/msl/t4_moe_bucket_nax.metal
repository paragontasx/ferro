// From-scratch T4 hot-bucket Metal 4 NAX decode kernel (cnt >= MIN_CNT).
// Reads contiguous x_hot[hot_off[hi]..], runs tail-specialized matmul2d(half, int4b_format),
// and scatters directly to slot-ordered out[b_out[bi * CAP + mi], ni] (zero extra scatter pass!).
//
// Templates: CAP (32 or 64), TN (64), NSG (2)
// Inputs: x_hot (F16, [nslots, k_dim]), c_hot (F32, [nslots]),
//         w (U8 packed int4b, [E, n_dim, k_dim / 2]), s (F16, [E, n_dim]),
//         b_exp (U32, [nslots]), b_out (U32, [nslots * CAP]),
//         hot_bi (U32, [max_hot]), hot_off (U32, [max_hot]), hot_cnt (U32, [max_hot]),
//         n_dim (I32), k_dim (I32)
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

const ulong w_exp_off = ulong(expert) * ulong(n_dim) * ulong(k_dim / 2);
const ulong s_exp_off = ulong(expert) * ulong(n_dim);
device half* x_raw = const_cast<device half*>(x_hot + ulong(row0) * ulong(k_dim));
device uint8_t* w_raw = const_cast<device uint8_t*>(w + w_exp_off);
using TB = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));

const device half* s_exp = s + s_exp_off;
const device float* c_tile = c_hot + ulong(row0);

if (rows_e <= 16) {
  hrnax_moe_run_bucket_nax_tile<16, TN, NSG>(
      x_raw, B, out, s_exp, c_tile, tg_out, n0, n_dim, k_dim, rows_e);
} else if (rows_e <= 32) {
  hrnax_moe_run_bucket_nax_tile<32, TN, NSG>(
      x_raw, B, out, s_exp, c_tile, tg_out, n0, n_dim, k_dim, rows_e);
} else {
  hrnax_moe_run_bucket_nax_tile<64, TN, NSG>(
      x_raw, B, out, s_exp, c_tile, tg_out, n0, n_dim, k_dim, rows_e);
}
