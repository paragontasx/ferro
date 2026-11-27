// attn_combine: written for hivengine. One simdgroup per (row, query head): folds
// the row's chunk partials in chunk order, then the sink, then out = o / l (times sigmoid(gate) when HAS_G).
const uint gi = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
constexpr uint ND = (uint(HD) + 31u) / 32u;
const size_t qr = size_t(gi);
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
