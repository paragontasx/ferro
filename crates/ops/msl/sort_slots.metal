// sort_slots: written for hivengine. A stable counting sort of n expert ids
// (experts <= 512) over blocks of BS slots, in three launches of this body (STEP): 0 counts each block's ids per expert
// into counts[block][e]; 1 (one threadgroup) turns the counts into each block's first position per expert; 2 places
// each slot at its block's position plus its rank among the equal ids before it in the block.
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint blk = threadgroup_position_in_grid.x;
const uint cnt = uint(n);
const uint ne = uint(experts);
const uint bins = ne + 1u;
const uint blocks = (cnt + uint(BS) - 1u) / uint(BS);
threadgroup atomic_uint hist[513];
threadgroup uint tot[513];
threadgroup uint chunk[BS];
if (STEP == 0) {
  for (uint e = tid; e < bins; e += nt) atomic_store_explicit(&hist[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint i = blk * uint(BS) + tid;
  if (i < cnt) atomic_fetch_add_explicit(&hist[min(ids[i], ne)], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < bins; e += nt) {
    counts[size_t(blk) * bins + e] = atomic_load_explicit(&hist[e], memory_order_relaxed);
  }
} else if (STEP == 1) {
  for (uint e = tid; e < bins; e += nt) {
    uint s = 0u;
    for (uint b = 0; b < blocks; ++b) s += counts[size_t(b) * bins + e];
    tot[e] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint run = 0u;
    for (uint e = 0; e < bins; ++e) {
      const uint t = tot[e];
      tot[e] = run;
      run += t;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < bins; e += nt) {
    uint run = tot[e];
    for (uint b = 0; b < blocks; ++b) {
      const uint c = counts[size_t(b) * bins + e];
      counts[size_t(b) * bins + e] = run;
      run += c;
    }
  }
} else {
  const uint i = blk * uint(BS) + tid;
  const bool live = i < cnt;
  const uint id = live ? ids[i] : 0u;
  const uint b = live ? min(id, ne) : 0xFFFFFFFFu;
  chunk[tid] = b;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (live) {
    uint r = 0u;
    for (uint j = 0; j < tid; ++j) r += chunk[j] == b ? 1u : 0u;
    const uint p = counts[size_t(blk) * bins + b] + r;
    sorted[p] = id;
    order[p] = int(i);
  }
}
