// From-scratch GPU hot-bucket planner for hybrid SIMD + NAX routed MoE decode (M = 17..=64).
// Scans b_cnt[0..nslots] and packs buckets with b_cnt[bi] >= MIN_CNT into compact hot tables
// (hot_bi, hot_off, hot_cnt) of length max_hot = nslots / MIN_CNT.
//
// Templates: MIN_CNT (e.g. 12 or 16)
// Inputs: b_cnt (U32, [nslots]), nslots (U32 scalar), max_hot (U32 scalar)
// Outputs: hot_bi (U32, [max_hot]), hot_off (U32, [max_hot]), hot_cnt (U32, [max_hot])
// Launch: grid = [256, 1, 1], group = [256, 1, 1]

const uint tid = thread_index_in_threadgroup;
const uint nt = threads_per_threadgroup.x;

for (uint h = tid; h < max_hot; h += nt) {
  hot_bi[h] = 0u;
  hot_off[h] = 0u;
  hot_cnt[h] = 0u;
}
threadgroup_barrier(mem_flags::mem_device);

if (tid == 0u) {
  uint h = 0u;
  uint off = 0u;
  for (uint bi = 0u; bi < nslots; ++bi) {
    const uint c = b_cnt[bi];
    if (c >= uint(MIN_CNT) && h < max_hot) {
      hot_bi[h] = bi;
      hot_off[h] = off;
      hot_cnt[h] = c;
      h += 1u;
      off += c;
    }
  }
}
