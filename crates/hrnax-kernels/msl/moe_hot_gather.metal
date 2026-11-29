// From-scratch GPU gather of hot-bucket (cnt >= MIN_CNT) inputs into contiguous x_hot / c_hot,
// optionally splitting F32 into PASSES (1 or 2) F16 planes.
// Skips empty hot slots in 1 instruction (hot_cnt[hi] == 0).
//
// Templates: CAP (32 or 64), HAS_C (bool), PASSES (1 or 2), XT (half or float), OutT (half or bfloat)
// Inputs: x (XT, [in_rows, k_dim]), c (F32, [in_rows] or dummy), b_in (U32, [nslots * CAP]),
//         hot_bi (U32, [max_hot]), hot_off (U32, [max_hot]), hot_cnt (U32, [max_hot]),
//         k_dim (U32 scalar), nslots (U32 scalar)
// Outputs: x_hot (OutT, [PASSES, nslots, k_dim]), c_hot (F32, [nslots] or dummy)
// Launch: grid = [k_dim / 4, max_hot, 1], group = [min(k_dim / 4, 256), 1, 1]

const uint hi = threadgroup_position_in_grid.y;
const uint cnt = hot_cnt[hi];
if (cnt == 0u) {
  return;
}
const uint k4 = thread_position_in_grid.x;
const uint k4_dim = k_dim / 4u;
if (k4 >= k4_dim) {
  return;
}
const uint bi = hot_bi[hi];
const uint row0 = hot_off[hi];
const ulong b_base = ulong(bi) * ulong(CAP);
const ulong plane = ulong(nslots) * ulong(k_dim);

for (uint j = 0u; j < cnt; ++j) {
  const uint src_row = b_in[b_base + j];
  const uint dst_row = row0 + j;
  if (HAS_C && k4 == 0u) {
    c_hot[dst_row] = c[src_row];
  }
  const float4 v = float4(*reinterpret_cast<const device vec<XT, 4>*>(
      x + ulong(src_row) * ulong(k_dim) + ulong(k4 * 4u)));
  hrnax_store_planes_f4<PASSES>(
      x_hot + ulong(dst_row) * ulong(k_dim) + ulong(k4 * 4u), plane, v);
}
