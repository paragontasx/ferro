// matmul: written for hivengine. y[r][g][o] = OutT(sum_i f32(w[g][o][i]) * f32(x[r][g][i])).
// Every output's sum is E2's (matmul_e2.metal): lane l of one simdgroup sums the columns i = l (mod 32) in ascending
// order, one product and one add at a time, then simd_sum. One simdgroup owns a tile of TR rows x TO outputs of one
// group and keeps TR*TO such sums side by side, so each weight load serves TR rows and each input load TO outputs.
// No row reads another row's data into its own sum, so a row's bytes do not depend on how many rows share the launch,
// nor on the tile.
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x / 32u) * uint(TO);
const uint g = thread_position_in_grid.y;
const uint r0 = thread_position_in_grid.z * uint(TR);
const uint nr = uint(rows);
if (o0 >= uint(OUT)) return;
size_t wb[TO];
for (uint t = 0; t < uint(TO); ++t) {
  wb[t] = (size_t(g) * uint(OUT) + min(o0 + t, uint(OUT) - 1u)) * uint(IN);
}
size_t xb[TR];
for (uint r = 0; r < uint(TR); ++r) {
  xb[r] = (size_t(min(r0 + r, nr - 1u)) * uint(GROUPS) + g) * uint(IN);
}
float acc[TR][TO];
for (uint r = 0; r < uint(TR); ++r) {
  for (uint t = 0; t < uint(TO); ++t) acc[r][t] = 0.0f;
}
// Loads run UNROLL columns ahead of the adds (a decode row is bound by load latency), and the adds stay in E2's order.
for (uint i0 = lane; i0 < uint(IN); i0 += 32u * uint(UNROLL)) {
  float wv[UNROLL][TO];
  float xv[UNROLL][TR];
  for (uint u = 0; u < uint(UNROLL); ++u) {
    const uint i = min(i0 + 32u * u, uint(IN) - 1u);
    for (uint t = 0; t < uint(TO); ++t) wv[u][t] = float(w[wb[t] + i]);
    for (uint r = 0; r < uint(TR); ++r) xv[u][r] = float(x[xb[r] + i]);
  }
  for (uint u = 0; u < uint(UNROLL); ++u) {
    if (i0 + 32u * u < uint(IN)) {
      for (uint r = 0; r < uint(TR); ++r) {
        for (uint t = 0; t < uint(TO); ++t) acc[r][t] += wv[u][t] * xv[u][r];
      }
    }
  }
}
for (uint r = 0; r < uint(TR); ++r) {
  for (uint t = 0; t < uint(TO); ++t) {
    const float s = simd_sum(acc[r][t]);
    if (lane == t && r0 + r < nr && o0 + t < uint(OUT)) {
      y[(size_t(r0 + r) * uint(GROUPS) + g) * uint(OUT) + o0 + t] = static_cast<OutT>(s);
    }
  }
}
