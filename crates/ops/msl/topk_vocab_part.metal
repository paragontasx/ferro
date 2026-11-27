// ops_topk_vocab_part: written for hivengine. One threadgroup of 128 (4 simdgroups) per
// (stretch of 4096 columns, row) of FP32 x [rows][stride]: scans columns 0..n, keeps sorted thread-local top-K by
// (value descending, index ascending, -0 == +0, NaN last), then reduces across the 4 simdgroups in K parallel passes.
#pragma clang fp contract(off)
const uint part = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint row_stride = uint(stride);
const uint cnt = uint(n);
const uint parts = uint(nparts);
const uint start = part * 4096u;
const uint stop = min(cnt, start + 4096u);

uint lk[K];
uint li[K];
for (uint j = 0; j < uint(K); ++j) {
  lk[j] = 0u;
  li[j] = 0xFFFFFFFFu;
}
for (uint i = start + tid; i < stop; i += 128u) {
  const float v = x[size_t(row) * size_t(row_stride) + i];
  uint key = 0u;
  if (!isnan(v)) {
    const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
    key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
  }
  if (key > lk[K - 1] || li[K - 1] == 0xFFFFFFFFu) {
    int j = K - 1;
    while (j > 0 && (key > lk[j - 1] || li[j - 1] == 0xFFFFFFFFu)) {
      lk[j] = lk[j - 1];
      li[j] = li[j - 1];
      --j;
    }
    lk[j] = key;
    li[j] = i;
  }
}

threadgroup uint sg_k[4];
threadgroup uint sg_i[4];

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
  for (uint g = 1u; g < 4u; ++g) {
    if (sg_k[g] > gk || (sg_k[g] == gk && sg_i[g] < gi)) {
      gk = sg_k[g];
      gi = sg_i[g];
    }
  }
  if (gi == 0xFFFFFFFFu) {
    if (tid == 0u) {
      const size_t at = (size_t(row) * parts + part) * uint(K) + rank;
      ids[at] = 0xFFFFFFFFu;
      vals[at] = NAN;
    }
  } else if (valid && ck == gk && ci == gi) {
    const size_t at = (size_t(row) * parts + part) * uint(K) + rank;
    ids[at] = gi;
    vals[at] = x[size_t(row) * size_t(row_stride) + gi];
    cur += 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
