// topk_small: written for hivengine. One threadgroup per row of n <= 4096 FP32
// values: each value's rank is the number of values before it in the order (value descending, index ascending), with NaN
// after every other value and -0 equal to +0; a value of rank < k writes its index at that rank.
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
threadgroup uint keys[4096];
const uint cnt = uint(n);
for (uint i = tid; i < cnt; i += nt) {
  const float v = x[size_t(row) * cnt + i];
  uint key = 0u;
  if (!isnan(v)) {
    const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
    key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
  }
  keys[i] = key;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint per = uint(SPLIT);
const uint sub = tid % per;
const uint slots = nt / per;
for (uint i = tid / per; i < cnt; i += slots) {
  const uint mine = keys[i];
  uint rank = 0u;
  for (uint j = sub; j < cnt; j += per) {
    const uint other = keys[j];
    rank += (other > mine || (other == mine && j < i)) ? 1u : 0u;
  }
  if (per > 1u) rank = simd_sum(rank);
  if (sub == 0u && rank < uint(k)) ids[size_t(row) * uint(k) + rank] = i;
}
