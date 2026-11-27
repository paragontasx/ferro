// pmoe_mid: written for hivengine. Plain (unquantized) experts, for fixtures and toy packs
// only: one thread per (row, slot, j). g = Σ_c wg[e][j][c]·x[r][c], u likewise (FP32, c ascending); mid = softcap(g,
// GC) · sigmoid(g) · softcap(u, UC), the sigmoid on the uncapped gate. x [R][D], ids U32 [R][TOPK], wg/wu [E][I][D],
// mid F32 [R][TOPK][I].
#pragma clang fp contract(off)
const uint t = thread_position_in_grid.x;
const uint I = uint(inter);
const uint D = uint(d);
if (t >= uint(count)) return;
const uint j = t % I;
const uint rs = t / I;
const uint r = rs / uint(topk);
const uint e = uint(ids[rs]);
const size_t wb = (size_t(e) * I + j) * D;
const size_t xb = size_t(r) * D;
float g = 0.0f;
float u = 0.0f;
for (uint c = 0; c < D; ++c) {
  const float xv = float(x[xb + c]);
  g += float(wg[wb + c]) * xv;
  u += float(wu[wb + c]) * xv;
}
const float gc = metal::precise::tanh(g / gcap) * gcap;
const float sgm = 1.0f / (1.0f + metal::precise::exp(-g));
const float uc = metal::precise::tanh(u / ucap) * ucap;
mid[t] = gc * sgm * uc;
