// ds_block_attend_combine: written for hivengine. Folds chunk partials from ds_block_attend
// [q_rows * heads][nch][HD + 2] (FP32) into out [q_rows * heads][HD] (BF16). One simdgroup per (row, query head).
#pragma clang fp contract(off)
const uint gi = thread_position_in_grid.x >> 5u;
const uint lane = thread_index_in_simdgroup;
if (gi >= uint(q_tot)) return;
constexpr uint ND = (uint(HD) + 31u) / 32u;
const size_t qr = size_t(gi);
float M = -INFINITY;
float L = 0.0f;
float O[ND];
for (uint i = 0; i < ND; ++i) O[i] = 0.0f;
for (uint y = 0u; y < uint(nch); ++y) {
  const size_t pb = (qr * uint(nch) + y) * (uint(HD) + 2u);
  const float lc = part[pb + 1u];
  if (lc == 0.0f) continue;
  const float mc = part[pb + 0u];
  if (mc > M) {
    const float al = metal::exp(M - mc);
    L = L * al;
    for (uint i = 0; i < ND; ++i) O[i] = O[i] * al;
    M = mc;
  }
  const float be = metal::exp(mc - M);
  L = fma(lc, be, L);
  for (uint i = 0; i < ND; ++i) {
    const uint d = lane + 32u * i;
    if (d < uint(HD)) O[i] = fma(part[pb + 2u + d], be, O[i]);
  }
}
const float inv_l = 1.0f / L;
for (uint i = 0; i < ND; ++i) {
  const uint d = lane + 32u * i;
  if (d < uint(HD)) out[qr * uint(HD) + d] = bfloat16_t(O[i] * inv_l);
}
