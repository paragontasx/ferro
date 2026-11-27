// pmoe_down: written for hivengine. Plain experts' down and weighted sum, for fixtures and
// toy packs only: one thread per (row, o). out[r][o] = Σ_slot w[r][slot] · Σ_j wd[e][o][j] · mid[r][slot][j] (FP32,
// slots in top-k order, j ascending). wd [E][D][I], mid F32 [R][TOPK][I], weights F32 [R][TOPK].
#pragma clang fp contract(off)
const uint t = thread_position_in_grid.x;
const uint I = uint(inter);
const uint D = uint(d);
if (t >= uint(count)) return;
const uint o = t % D;
const uint r = t / D;
float acc = 0.0f;
for (uint s = 0; s < uint(topk); ++s) {
  const uint rs = r * uint(topk) + s;
  const uint e = uint(ids[rs]);
  const size_t wb = (size_t(e) * D + o) * I;
  const size_t mb = size_t(rs) * I;
  float y = 0.0f;
  for (uint j = 0; j < I; ++j) y += float(wd[wb + j]) * mid[mb + j];
  acc += weights[rs] * y;
}
out[t] = static_cast<OutT>(acc);
