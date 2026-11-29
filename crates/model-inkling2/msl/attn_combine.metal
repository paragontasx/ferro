// attn_combine: written for hivengine. One TG per (row, query head): folds the row's chunk
// partials, then the sink, then out = o / l (times sigmoid(gate) when HAS_G).
// When HD == 128: contiguous float2 chunk reads (PB stride is 130 -> 8B aligned), and when
// NSG > 1 (deep context nch >= 64), NSG simdgroups fold interleaved chunks in parallel (`y += NSG`
// preserves strict 0-ULP row invariance across M=1..16) before SG 0 merges and writes.
#pragma clang fp contract(off)
const uint gi = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const size_t qr = size_t(gi);

if constexpr (HD == 128) {
  const uint d0 = lane * 4u;
  float M = -INFINITY;
  float L = 0.0f;
  float O[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint y = sg; y < uint(nch); y += uint(NSG)) {
    const size_t pb = (qr * uint(nch) + y) * 130u;
    const float2 p_ml = *(const device float2*)(part + pb);
    const float2 oc_lo = *(const device float2*)(part + pb + 2u + d0);
    const float2 oc_hi = *(const device float2*)(part + pb + 4u + d0);
    float oc[4] = {oc_lo.x, oc_lo.y, oc_hi.x, oc_hi.y};
    ik_attn_fold<4>(M, L, O, p_ml.x, p_ml.y, oc);
  }
  if constexpr (NSG > 1) {
    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float4 tg_o[NSG * 32u];
    if (lane == 0u) {
      tg_m[sg] = M;
      tg_l[sg] = L;
    }
    tg_o[sg * 32u + lane] = float4(O[0], O[1], O[2], O[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      return;
    }
    for (uint s = 1u; s < uint(NSG); ++s) {
      const float4 os = tg_o[s * 32u + lane];
      float oc[4] = {os.x, os.y, os.z, os.w};
      ik_attn_fold<4>(M, L, O, tg_m[s], tg_l[s], oc);
    }
  }
  ik_attn_sink(M, L, O, 4u, float(sink[qr]));
  float4 gv = float4(0.0f);
  if (HAS_G) {
    gv = float4(*(const device float4*)(gate + qr * 128u + d0));
  }
  float4 out4;
  out4.x = O[0] / L;
  out4.y = O[1] / L;
  out4.z = O[2] / L;
  out4.w = O[3] / L;
  if (HAS_G) {
    out4 = out4 * (1.0f / (1.0f + metal::exp(-gv)));
  }
  *(device vec<OutT, 4>*)(out + qr * 128u + d0) = vec<OutT, 4>(out4);
  return;
}

constexpr uint ND = (uint(HD) + 31u) / 32u;
float M = -INFINITY;
float L = 0.0f;
float O[ND];
for (uint i = 0; i < ND; ++i) O[i] = 0.0f;
for (uint y = 0; y < uint(nch); ++y) {
  const size_t pb = (qr * uint(nch) + y) * (uint(HD) + 2u);
  float oc[ND];
  for (uint i = 0; i < ND; ++i) {
    const uint d = lane + 32u * i;
    oc[i] = d < uint(HD) ? part[pb + 2 + d] : 0.0f;
  }
  ik_attn_fold<ND>(M, L, O, part[pb], part[pb + 1], oc);
}
ik_attn_sink(M, L, O, ND, float(sink[qr]));
for (uint i = 0; i < ND; ++i) {
  const uint d = lane + 32u * i;
  if (d < uint(HD)) {
    float v = O[i] / L;
    if (HAS_G) v = v * (1.0f / (1.0f + metal::exp(-float(gate[qr * uint(HD) + d]))));
    out[qr * uint(HD) + d] = static_cast<OutT>(v);
  }
}
