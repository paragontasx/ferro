// qwen2_i8_linear: symmetric per-tensor INT8 linear projection with optional bias & residual add.
// weight: U32 [out_features, in_features / 4] (4 signed int8_t weights little-endian per u32).
// y[r, o] = scale * sum_k (float(i8_w[o, k]) * float(x[r, k])) + bias[o] + res[r, o].
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x / 32u) * uint(TO);
const uint r0 = thread_position_in_grid.y * uint(TR);
const uint nr = uint(rows);
const uint nf = uint(out_features);
const uint kf = uint(in_features);
if (o0 >= nf || r0 >= nr) return;

const uint words = kf >> 2u;
size_t wb[TO];
for (uint t = 0u; t < uint(TO); ++t) {
  wb[t] = size_t(min(o0 + t, nf - 1u)) * size_t(words);
}
size_t xb[TR];
for (uint r = 0u; r < uint(TR); ++r) {
  xb[r] = size_t(min(r0 + r, nr - 1u)) * size_t(kf);
}

float acc[TR][TO];
for (uint r = 0u; r < uint(TR); ++r) {
  for (uint t = 0u; t < uint(TO); ++t) {
    acc[r][t] = 0.0f;
  }
}

for (uint w_idx = lane; w_idx < words; w_idx += 32u) {
  float wv[TO][4];
  for (uint t = 0u; t < uint(TO); ++t) {
    const uint32_t p = weight[wb[t] + size_t(w_idx)];
    wv[t][0] = float(int8_t(p & 0xFFu));
    wv[t][1] = float(int8_t((p >> 8u) & 0xFFu));
    wv[t][2] = float(int8_t((p >> 16u) & 0xFFu));
    wv[t][3] = float(int8_t((p >> 24u) & 0xFFu));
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

const float sc = float(scale);
for (uint r = 0u; r < uint(TR); ++r) {
  for (uint t = 0u; t < uint(TO); ++t) {
    const float s = simd_sum(acc[r][t]) * sc;
    if (lane == t && r0 + r < nr && o0 + t < nf) {
      const size_t idx = size_t(r0 + r) * size_t(nf) + size_t(o0 + t);
      float v = s;
      if (HAS_BIAS) {
        v += float(bias[o0 + t]);
      }
      if (HAS_RES) {
        v += float(res[idx]);
      }
      y[idx] = v;
    }
  }
}
