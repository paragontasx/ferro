// ds_topk_merge: written for hivengine. One threadgroup of 256 (8
// simdgroups) per row: each thread keeps its local sorted top-K across its strided stage-1 entries, then the group
// extracts the global top-K in K parallel simd_max/simd_min passes. Bit-identical to the original rank kernel.
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint all = uint(nparts) * uint(K);

uint lk[K];
uint li[K];
float lv[K];
for (uint j = 0; j < uint(K); ++j) {
  lk[j] = 0u;
  li[j] = 0xFFFFFFFFu;
  lv[j] = NAN;
}
for (uint e = tid; e < all; e += nt) {
  const uint idx = pids[size_t(row) * all + e];
  if (idx == 0xFFFFFFFFu) continue;
  const float v = pvals[size_t(row) * all + e];
  uint key = 0u;
  if (!isnan(v)) {
    const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
    key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
  }
  if (li[K - 1] == 0xFFFFFFFFu || key > lk[K - 1] || (key == lk[K - 1] && idx < li[K - 1])) {
    int j = K - 1;
    while (j > 0 && (li[j - 1] == 0xFFFFFFFFu || key > lk[j - 1] || (key == lk[j - 1] && idx < li[j - 1]))) {
      lk[j] = lk[j - 1];
      li[j] = li[j - 1];
      lv[j] = lv[j - 1];
      --j;
    }
    lk[j] = key;
    li[j] = idx;
    lv[j] = v;
  }
}

threadgroup uint sg_k[8];
threadgroup uint sg_i[8];

uint cur = 0u;
for (uint rank = 0u; rank < uint(K); ++rank) {
  const bool valid = cur < uint(K) && li[cur] != 0xFFFFFFFFu;
  const uint ck = valid ? lk[cur] : 0u;
  const uint ci = valid ? li[cur] : 0xFFFFFFFFu;
  const uint sk = simd_max(ck);
  const uint si = simd_min(ck == sk ? ci : 0xFFFFFFFFu);
  if (lane == 0u) {
    sg_k[sg] = sk;
    sg_i[sg] = si;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint gk = sg_k[0];
  uint gi = sg_i[0];
  for (uint g = 1u; g < 8u; ++g) {
    if (sg_k[g] > gk || (sg_k[g] == gk && sg_i[g] < gi)) {
      gk = sg_k[g];
      gi = sg_i[g];
    }
  }
  if (gi == 0xFFFFFFFFu) {
    if (tid == 0u) {
      ids[size_t(row) * uint(K) + rank] = 0xFFFFFFFFu;
      vals[size_t(row) * uint(K) + rank] = NAN;
    }
  } else if (valid && ck == gk && ci == gi) {
    ids[size_t(row) * uint(K) + rank] = gi;
    vals[size_t(row) * uint(K) + rank] = lv[cur];
    cur += 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
