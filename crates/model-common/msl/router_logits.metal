// router_logits: written for hivengine. logit = sum_i f32(w[e][i]) *
// f32(x[r][i]) in FP32 in ops::matmul's lane order, then simd_sum; s = sig(logit); sel = s + bias[e]. One simdgroup
// keeps a tile of TR rows x TE experts side by side so weights are read once per TR rows. Byte-identical to E2.
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint e0 = (thread_position_in_grid.x / 32u) * uint(TE);
const uint r0 = thread_position_in_grid.y * uint(TR);
const uint nr = uint(rows);
if (e0 >= uint(E)) return;
size_t wb[TE];
for (uint t = 0; t < uint(TE); ++t) wb[t] = size_t(min(e0 + t, uint(E) - 1u)) * uint(IN);
size_t xb[TR];
for (uint r = 0; r < uint(TR); ++r) xb[r] = size_t(min(r0 + r, nr - 1u)) * uint(IN);
float acc[TR][TE];
for (uint r = 0; r < uint(TR); ++r) {
  for (uint t = 0; t < uint(TE); ++t) acc[r][t] = 0.0f;
}
for (uint i0 = lane; i0 < uint(IN); i0 += 32u * uint(UNROLL)) {
  float wv[UNROLL][TE];
  float xv[UNROLL][TR];
  for (uint u = 0; u < uint(UNROLL); ++u) {
    const uint i = min(i0 + 32u * u, uint(IN) - 1u);
    for (uint t = 0; t < uint(TE); ++t) wv[u][t] = float(w[wb[t] + i]);
    for (uint r = 0; r < uint(TR); ++r) xv[u][r] = float(x[xb[r] + i]);
  }
  for (uint u = 0; u < uint(UNROLL); ++u) {
    if (i0 + 32u * u < uint(IN)) {
      for (uint r = 0; r < uint(TR); ++r) {
        for (uint t = 0; t < uint(TE); ++t) acc[r][t] += wv[u][t] * xv[u][r];
      }
    }
  }
}
for (uint tr = 0; tr < uint(TR); ++tr) {
  for (uint t = 0; t < uint(TE); ++t) {
    const float acc_sum = simd_sum(acc[tr][t]);
    const uint r = r0 + tr;
    const uint e = e0 + t;
    if (lane == t && r < nr && e < uint(E)) {
      const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(acc_sum)));
      const float s = acc_sum < 0.0f ? y : 1.0f - y;
      scores[size_t(r) * uint(E) + e] = s;
      sel[size_t(r) * uint(E) + e] = s + bias[e];
    }
  }
}
