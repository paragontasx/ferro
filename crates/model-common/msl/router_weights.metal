// router_weights: written for hivengine. Denominator takes `eps` (Inkling 2: 1e-20).
// Per row: total = 0; for each rank r in order
// total = s[id_r] + total; w_r = (s[id_r] / (total + eps)) * factor when NORM, else s[id_r] * factor. The correction
// bias picks the experts and does not enter the weights. FP32 [rows][top].
#pragma clang fp contract(off)
const uint r = thread_position_in_grid.x;
if (r >= uint(rows)) return;
const size_t sb = size_t(r) * uint(E);
const size_t ib = size_t(r) * uint(TOP);
float total = 0.0f;
for (uint k = 0; k < uint(TOP); ++k) total = scores[sb + ids[ib + k]] + total;
const float denom = total + eps;
for (uint k = 0; k < uint(TOP); ++k) {
  const float s = scores[sb + ids[ib + k]];
  weights[ib + k] = NORM ? (s / denom) * factor : s * factor;
}
