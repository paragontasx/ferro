// l2_clip: written for hivengine. One simdgroup per (row, head) of `hd` values:
// u = x * s (HAS_S; else u = x), n = precise::sqrt(sum u^2) (lane-strided FP32, simd_sum), f = min(t / (n + 1e-6), 1),
// out = OutT(u * f), then times mult[row] when HAS_M (a second rounding in FP32 before the cast).
#pragma clang fp contract(off)
const uint g = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint H = uint(heads);
const uint D = uint(hd);
const uint row = g / H;
const uint h = g % H;
const size_t base = size_t(g) * D;
float acc = 0.0f;
for (uint i = lane; i < D; i += 32u) {
  float u = float(x[base + i]);
  if (HAS_S) u = u * float(s[size_t(h) * D + i]);
  acc += u * u;
}
acc = simd_sum(acc);
const float n = metal::precise::sqrt(acc);
const float f = min(t / (n + 1e-6f), 1.0f);
for (uint i = lane; i < D; i += 32u) {
  float u = float(x[base + i]);
  if (HAS_S) u = u * float(s[size_t(h) * D + i]);
  float v = u * f;
  if (HAS_M) v = v * float(mult[row]);
  out[base + i] = static_cast<OutT>(v);
}
