// From-scratch zero-sync GPU bucket planner for routed MoE decode (experts <= 512).
// Groups nslots routed (row, k) slots by expert id into buckets of capacity CAP (2..=64),
// writing b_exp[bi], b_cnt[bi] (0 for unused buckets), b_rows[bi*CAP + j], b_slots[bi*CAP + j].
//
// Templates: CAP (2, 4, 8, 16, 32, or 64)
// Inputs: ids (U32, [nslots]), nslots (U32 scalar), topk (U32 scalar), experts (U32 scalar)
// Outputs: b_exp (U32, [nslots]), b_cnt (U32, [nslots]),
//          b_rows (U32, [nslots * CAP]), b_slots (U32, [nslots * CAP])
// Launch: grid = [256, 1, 1], group = [256, 1, 1]

constexpr uint B_CAP = uint(CAP);
const uint tid = thread_index_in_threadgroup;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

threadgroup atomic_uint counts[512];
threadgroup uint base_bucket[512];
threadgroup atomic_uint seen[512];
threadgroup uint sg_tots[8];

for (uint e = tid; e < experts; e += nt) {
  atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  atomic_store_explicit(&seen[e], 0u, memory_order_relaxed);
}
for (uint b = tid; b < nslots; b += nt) {
  b_cnt[b] = 0u;
}
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

for (uint s = tid; s < nslots; s += nt) {
  atomic_fetch_add_explicit(&counts[ids[s]], 1u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (experts <= 256u) {
  const uint c = (tid < experts) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
  const uint nb = (c + B_CAP - 1u) / B_CAP;
  const uint sg_off = simd_prefix_exclusive_sum(nb);
  const uint sg_tot = simd_sum(nb);
  if (lane == 0u) {
    sg_tots[sg] = sg_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < experts) {
    uint base = sg_off;
    for (uint k = 0u; k < sg; ++k) {
      base += sg_tots[k];
    }
    base_bucket[tid] = base;
    for (uint k = 0u; k < nb; ++k) {
      b_exp[base + k] = tid;
      b_cnt[base + k] = min(c - k * B_CAP, B_CAP);
    }
  }
#ifdef EMIT_INDIRECT
  if (tid == 0u) {
    uint total = 0u;
    for (uint k = 0u; k < 8u; ++k) {
      total += sg_tots[k];
    }
    ind_args[0] = n_tiles_gu;
    ind_args[1] = total;
    ind_args[2] = 1u;
    ind_args[3] = n_tiles_dn;
    ind_args[4] = total;
    ind_args[5] = 1u;
  }
#endif
} else if (tid == 0u) {
  uint cur = 0u;
  for (uint e = 0u; e < experts; ++e) {
    uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
    base_bucket[e] = cur;
    while (c > 0u) {
      const uint take = min(c, B_CAP);
      b_exp[cur] = e;
      b_cnt[cur] = take;
      cur += 1u;
      c -= take;
    }
  }
#ifdef EMIT_INDIRECT
  ind_args[0] = n_tiles_gu;
  ind_args[1] = cur;
  ind_args[2] = 1u;
  ind_args[3] = n_tiles_dn;
  ind_args[4] = cur;
  ind_args[5] = 1u;
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint s = tid; s < nslots; s += nt) {
  const uint e = ids[s];
  const uint rank = atomic_fetch_add_explicit(&seen[e], 1u, memory_order_relaxed);
  const uint b = base_bucket[e] + (rank / B_CAP);
  const uint idx = rank % B_CAP;
  b_slots[b * B_CAP + idx] = s;
  b_rows[b * B_CAP + idx] = s / topk;
}
