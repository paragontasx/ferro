// iv_attn: written for hivengine. Bidirectional attention over all n rows
// of one image, no score matrix. One simdgroup (32 lanes) per (query row, head); 8 simdgroups (256 threads) per
// threadgroup share cooperatively staged K and V tiles (fixed SB = 16 keys at a time, independent of KT so
// tiles_change_no_byte is bit-exact). FlashAttention-2 block-16 online softmax: computes 16 scores via 32-lane
// simd_sum, rescales o ONCE per 16 keys, evaluates metal::exp in parallel across 16 lanes, and accumulates V.
#pragma clang fp contract(off)
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nsg = nt / 32u;
const uint row = threadgroup_position_in_grid.x * nsg + sg;
const uint hh = threadgroup_position_in_grid.y;
const uint H = uint(heads);
const uint N = uint(n);
const bool live = row < uint(rows);
constexpr uint ND = (uint(HD) + 31u) / 32u;
constexpr uint SB = 16u;

threadgroup float ks[SB * HD];
threadgroup float vs[SB * HD];
threadgroup float sc_buf[8u * SB];
threadgroup float* my_sc = sc_buf + sg * SB;

float q[ND];
float o[ND];
for (uint k = 0; k < ND; ++k) {
  const uint d = lane + 32u * k;
  q[k] = (live && d < uint(HD)) ? qv[(size_t(row) * H + hh) * uint(HD) + d] * scale : 0.0f;
  o[k] = 0.0f;
}
float m = -INFINITY;
float l = 0.0f;

for (uint base = 0; base < N; base += SB) {
  const uint cnt = min(SB, N - base);
  const uint total = cnt * uint(HD);
  for (uint e = tid; e < total; e += nt) {
    const uint j = e / uint(HD);
    const uint d = e % uint(HD);
    const size_t src = (size_t(base + j) * H + hh) * uint(HD) + d;
    ks[e] = kv[src];
    vs[e] = vv[src];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (live) {
    float tile_m = -INFINITY;
    for (uint j = 0; j < cnt; ++j) {
      const uint kb = j * uint(HD);
      float partial_dot = 0.0f;
      for (uint k = 0; k < ND; ++k) {
        const uint d = lane + 32u * k;
        if (d < uint(HD)) partial_dot = fma(q[k], ks[kb + d], partial_dot);
      }
      const float s = simd_sum(partial_dot);
      if (lane == 0u) my_sc[j] = s;
      tile_m = max(tile_m, s);
    }
    if (tile_m > m) {
      const float r = metal::exp(m - tile_m);
      l = l * r;
      for (uint k = 0; k < ND; ++k) o[k] = o[k] * r;
      m = tile_m;
    }
    const float pj_lane = (lane < cnt) ? metal::exp(my_sc[lane] - m) : 0.0f;
    if (lane < SB) my_sc[lane] = pj_lane;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    l = l + simd_sum(pj_lane);
    for (uint j = 0; j < cnt; ++j) {
      const float e = my_sc[j];
      const uint vb = j * uint(HD);
      for (uint k = 0; k < ND; ++k) {
        const uint d = lane + 32u * k;
        if (d < uint(HD)) o[k] = fma(e, vs[vb + d], o[k]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (live) {
  const float inv_l = 1.0f / l;
  for (uint k = 0; k < ND; ++k) {
    const uint d = lane + 32u * k;
    if (d < uint(HD)) out[(size_t(row) * H + hh) * uint(HD) + d] = o[k] * inv_l;
  }
}
