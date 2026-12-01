// From-scratch vectorized fixed-order (k = 0..topk) inverse-indexed weighted MoE reduction.
// Caches per-row `inv_ord` and `weights` in threadgroup memory, reads `dn_sorted` (`F32`/`BF16`/`F16`)
// in 4-element chunks promoted to `float4` for exact FP32 weighted sum, and writes `out[row, col..col+4]`
// via `hrnax_store_f4`.
//
// Templates: OutT (float/bfloat16_t/float16_t)
// Inputs: dn_sorted (float/bfloat16_t/float16_t, [rows * topk, hidden]), inv_ord (U32, [rows * topk]),
//         weights (F32, [rows * topk]), hidden (U32 scalar, multiple of 128), topk (U32 scalar <= 32)
// Output: out (OutT, [rows, hidden])
// Launch: grid = [hidden / 4, rows, 1], group = [min(256, hidden / 4), 1, 1]

const uint vcol = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint nt = threads_per_threadgroup.x;
const uint h4 = hidden / 4u;

threadgroup ulong tg_off[32];
threadgroup float tg_w[32];
const ulong base_slot = ulong(row) * ulong(topk);
for (uint k = tid; k < topk; k += nt) {
  const ulong orig_slot = base_slot + ulong(k);
  tg_off[k] = ulong(inv_ord[orig_slot]) * ulong(h4);
  tg_w[k] = weights[orig_slot];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (vcol >= h4) {
  return;
}

float4 acc = float4(0.0f);
for (uint k = 0u; k < topk; ++k) {
  acc = fma(float4(tg_w[k]), hrnax_load_f4(dn_sorted, tg_off[k] + ulong(vcol)), acc);
}
hrnax_store_f4(out + ulong(row) * ulong(hidden) + ulong(vcol * 4u), acc);
