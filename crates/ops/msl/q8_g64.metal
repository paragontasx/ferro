// q8_g64: written for hivengine. MLX-compatible 8-bit group-64 affine dequantization:
// weight [N, K/4] packed u32 (4 unsigned bytes little-endian per u32), scales & biases [N, K/64]
// (BF16 or F32). Dequantized value: w[n, k] = float(q[n, k]) * float(scales[n, k/64]) + float(biases[n, k/64]).
#pragma clang fp contract(off)

#ifdef Q8_G64_EMBED
// Quantized embedding lookup: out[m, d] = OutT(w[ids[m], d]).
// One thread processes one packed u32 word (4 contiguous embedding dims).
// Out-of-range ids (id >= vocab) write zeros.
const uint w_idx = thread_position_in_grid.x;
const uint m = thread_position_in_grid.y;
const uint words = uint(dim) >> 2u;
if (w_idx >= words || m >= uint(rows)) return;
const uint id = ids[m];
const size_t ob = size_t(m) * size_t(dim) + size_t(w_idx) * 4u;
if (id >= uint(vocab)) {
  out[ob + 0u] = static_cast<OutT>(0.0f);
  out[ob + 1u] = static_cast<OutT>(0.0f);
  out[ob + 2u] = static_cast<OutT>(0.0f);
  out[ob + 3u] = static_cast<OutT>(0.0f);
  return;
}
const uint groups = uint(dim) >> 6u;
const uint g = w_idx >> 4u;
const uint32_t packed = weight[size_t(id) * size_t(words) + size_t(w_idx)];
const float sc = float(scales[size_t(id) * size_t(groups) + size_t(g)]);
const float bi = float(biases[size_t(id) * size_t(groups) + size_t(g)]);
out[ob + 0u] = static_cast<OutT>(float(packed & 0xFFu) * sc + bi);
out[ob + 1u] = static_cast<OutT>(float((packed >> 8u) & 0xFFu) * sc + bi);
out[ob + 2u] = static_cast<OutT>(float((packed >> 16u) & 0xFFu) * sc + bi);
out[ob + 3u] = static_cast<OutT>(float((packed >> 24u) & 0xFFu) * sc + bi);
#else
// Quantized linear: y[m, n] = OutT(sum_k x[m, k] * w[n, k]) in FP32.
// One simdgroup owns a TR x TO tile of outputs. Lane l processes packed u32 words
// w_idx = l, l + 32, ... in ascending order (each word stays within one group of 64),
// then reduces via simd_sum so each row's bytes are independent of M and tile shape.
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x / 32u) * uint(TO);
const uint r0 = thread_position_in_grid.y * uint(TR);
const uint nr = uint(rows);
const uint nf = uint(out_features);
const uint kf = uint(in_features);
if (o0 >= nf || r0 >= nr) return;
const uint words = kf >> 2u;
const uint groups = kf >> 6u;
size_t wb[TO];
size_t sb[TO];
for (uint t = 0u; t < uint(TO); ++t) {
  const size_t oi = size_t(min(o0 + t, nf - 1u));
  wb[t] = oi * size_t(words);
  sb[t] = oi * size_t(groups);
}
size_t xb[TR];
for (uint r = 0u; r < uint(TR); ++r) {
  xb[r] = size_t(min(r0 + r, nr - 1u)) * size_t(kf);
}
float acc[TR][TO];
for (uint r = 0u; r < uint(TR); ++r) {
  for (uint t = 0u; t < uint(TO); ++t) acc[r][t] = 0.0f;
}
for (uint w_idx = lane; w_idx < words; w_idx += 32u) {
  const uint g = w_idx >> 4u;
  float wv[TO][4];
  for (uint t = 0u; t < uint(TO); ++t) {
    const uint32_t packed = weight[wb[t] + size_t(w_idx)];
    const float sc = float(scales[sb[t] + size_t(g)]);
    const float bi = float(biases[sb[t] + size_t(g)]);
    wv[t][0] = float(packed & 0xFFu) * sc + bi;
    wv[t][1] = float((packed >> 8u) & 0xFFu) * sc + bi;
    wv[t][2] = float((packed >> 16u) & 0xFFu) * sc + bi;
    wv[t][3] = float((packed >> 24u) & 0xFFu) * sc + bi;
  }
  const size_t k0 = size_t(w_idx) * 4u;
  for (uint r = 0u; r < uint(TR); ++r) {
    const float x0 = float(x[xb[r] + k0 + 0u]);
    const float x1 = float(x[xb[r] + k0 + 1u]);
    const float x2 = float(x[xb[r] + k0 + 2u]);
    const float x3 = float(x[xb[r] + k0 + 3u]);
    for (uint t = 0u; t < uint(TO); ++t) {
      acc[r][t] += wv[t][0] * x0;
      acc[r][t] += wv[t][1] * x1;
      acc[r][t] += wv[t][2] * x2;
      acc[r][t] += wv[t][3] * x3;
    }
  }
}
for (uint r = 0u; r < uint(TR); ++r) {
  for (uint t = 0u; t < uint(TO); ++t) {
    const float s = simd_sum(acc[r][t]);
    if (lane == t && r0 + r < nr && o0 + t < nf) {
      y[size_t(r0 + r) * size_t(nf) + size_t(o0 + t)] = static_cast<OutT>(s);
    }
  }
}
#endif
