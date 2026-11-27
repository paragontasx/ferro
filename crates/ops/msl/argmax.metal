// argmax: written for hivengine. One threadgroup per row: the largest FP32 value, the lowest index
// on ties (-0 equal to +0), NaN ignored (a row of only NaN gives index 0). The order is total, so the result does not
// depend on the group size.
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
threadgroup uint bk[1024];
threadgroup uint bi[1024];
const uint cnt = uint(n);
uint best_k = 0u, best_i = 0xFFFFFFFFu;
for (uint i = tid; i < cnt; i += nt) {
  const float v = x[size_t(row) * cnt + i];
  if (isnan(v)) continue;
  const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
  const uint key = ((b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u));
  if (best_i == 0xFFFFFFFFu || key > best_k) { best_k = key; best_i = i; }
}
bk[tid] = best_k;
bi[tid] = best_i;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
  uint k0 = 0u, i0 = 0xFFFFFFFFu;
  for (uint t = 0; t < nt; ++t) {
    const uint kt = bk[t], it = bi[t];
    if (it == 0xFFFFFFFFu) continue;
    if (i0 == 0xFFFFFFFFu || kt > k0 || (kt == k0 && it < i0)) { k0 = kt; i0 = it; }
  }
  out[row] = i0 == 0xFFFFFFFFu ? 0u : i0;
}
