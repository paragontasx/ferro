// ds_head_q4_hot: clean-room per-row mid-riser Q4 hot-vocab draft head.
// Reads packed U8 weights [OUT, IN / 2] (low nibble = even col, high nibble = odd col;
// w_q = s * ((nibble - 8) + 0.5) = s * (float(nibble) - 7.5f)), F16 scales [OUT],
// and InT (float16_t pre-rotated or bfloat16_t plain) activations [rows, IN]; writes FP32 [rows, OUT].
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x / 32u) * 4u;
const uint r0 = thread_position_in_grid.y * uint(TR);
const uint nr = uint(rows);
if (o0 >= uint(OUT)) return;

const uint oi0 = min(o0 + 0u, uint(OUT) - 1u);
const uint oi1 = min(o0 + 1u, uint(OUT) - 1u);
const uint oi2 = min(o0 + 2u, uint(OUT) - 1u);
const uint oi3 = min(o0 + 3u, uint(OUT) - 1u);

float acc0[TR], acc1[TR], acc2[TR], acc3[TR];
#pragma unroll
for (uint r = 0; r < uint(TR); ++r) {
  acc0[r] = 0.0f;
  acc1[r] = 0.0f;
  acc2[r] = 0.0f;
  acc3[r] = 0.0f;
}

if constexpr ((uint(IN) % 8u) == 0u) {
  constexpr uint IN8 = uint(IN) / 8u;
  constexpr uint IN4 = uint(IN) / 4u;
  const device uchar4* w4 = (const device uchar4*)w;
  const device vec<InT, 4>* x4 = (const device vec<InT, 4>*)x;

  const size_t wb0 = size_t(oi0) * IN8;
  const size_t wb1 = size_t(oi1) * IN8;
  const size_t wb2 = size_t(oi2) * IN8;
  const size_t wb3 = size_t(oi3) * IN8;

  size_t xb[TR];
#pragma unroll
  for (uint r = 0; r < uint(TR); ++r) {
    xb[r] = size_t(min(r0 + r, nr - 1u)) * IN4;
  }

  for (uint k = lane; k < IN8; k += 32u) {
    const uchar4 b0 = w4[wb0 + k];
    const uchar4 b1 = w4[wb1 + k];
    const uchar4 b2 = w4[wb2 + k];
    const uchar4 b3 = w4[wb3 + k];

    const float4 wl0 = float4(float(b0.x & 0x0Fu) - 7.5f, float(b0.x >> 4u) - 7.5f, float(b0.y & 0x0Fu) - 7.5f, float(b0.y >> 4u) - 7.5f);
    const float4 wh0 = float4(float(b0.z & 0x0Fu) - 7.5f, float(b0.z >> 4u) - 7.5f, float(b0.w & 0x0Fu) - 7.5f, float(b0.w >> 4u) - 7.5f);
    const float4 wl1 = float4(float(b1.x & 0x0Fu) - 7.5f, float(b1.x >> 4u) - 7.5f, float(b1.y & 0x0Fu) - 7.5f, float(b1.y >> 4u) - 7.5f);
    const float4 wh1 = float4(float(b1.z & 0x0Fu) - 7.5f, float(b1.z >> 4u) - 7.5f, float(b1.w & 0x0Fu) - 7.5f, float(b1.w >> 4u) - 7.5f);
    const float4 wl2 = float4(float(b2.x & 0x0Fu) - 7.5f, float(b2.x >> 4u) - 7.5f, float(b2.y & 0x0Fu) - 7.5f, float(b2.y >> 4u) - 7.5f);
    const float4 wh2 = float4(float(b2.z & 0x0Fu) - 7.5f, float(b2.z >> 4u) - 7.5f, float(b2.w & 0x0Fu) - 7.5f, float(b2.w >> 4u) - 7.5f);
    const float4 wl3 = float4(float(b3.x & 0x0Fu) - 7.5f, float(b3.x >> 4u) - 7.5f, float(b3.y & 0x0Fu) - 7.5f, float(b3.y >> 4u) - 7.5f);
    const float4 wh3 = float4(float(b3.z & 0x0Fu) - 7.5f, float(b3.z >> 4u) - 7.5f, float(b3.w & 0x0Fu) - 7.5f, float(b3.w >> 4u) - 7.5f);

#pragma unroll
    for (uint r = 0; r < uint(TR); ++r) {
      const float4 xl = float4(x4[xb[r] + 2u * k]);
      const float4 xh = float4(x4[xb[r] + 2u * k + 1u]);
      acc0[r] = fma(xl.x, wl0.x, fma(xl.y, wl0.y, fma(xl.z, wl0.z, fma(xl.w, wl0.w, acc0[r]))));
      acc0[r] = fma(xh.x, wh0.x, fma(xh.y, wh0.y, fma(xh.z, wh0.z, fma(xh.w, wh0.w, acc0[r]))));
      acc1[r] = fma(xl.x, wl1.x, fma(xl.y, wl1.y, fma(xl.z, wl1.z, fma(xl.w, wl1.w, acc1[r]))));
      acc1[r] = fma(xh.x, wh1.x, fma(xh.y, wh1.y, fma(xh.z, wh1.z, fma(xh.w, wh1.w, acc1[r]))));
      acc2[r] = fma(xl.x, wl2.x, fma(xl.y, wl2.y, fma(xl.z, wl2.z, fma(xl.w, wl2.w, acc2[r]))));
      acc2[r] = fma(xh.x, wh2.x, fma(xh.y, wh2.y, fma(xh.z, wh2.z, fma(xh.w, wh2.w, acc2[r]))));
      acc3[r] = fma(xl.x, wl3.x, fma(xl.y, wl3.y, fma(xl.z, wl3.z, fma(xl.w, wl3.w, acc3[r]))));
      acc3[r] = fma(xh.x, wh3.x, fma(xh.y, wh3.y, fma(xh.z, wh3.z, fma(xh.w, wh3.w, acc3[r]))));
    }
  }
} else {
  constexpr uint IN2 = uint(IN) / 2u;
  const size_t wb0 = size_t(oi0) * IN2;
  const size_t wb1 = size_t(oi1) * IN2;
  const size_t wb2 = size_t(oi2) * IN2;
  const size_t wb3 = size_t(oi3) * IN2;

  size_t xb[TR];
#pragma unroll
  for (uint r = 0; r < uint(TR); ++r) {
    xb[r] = size_t(min(r0 + r, nr - 1u)) * uint(IN);
  }

  for (uint k = lane; k < IN2; k += 32u) {
    const uint8_t b0 = w[wb0 + k];
    const uint8_t b1 = w[wb1 + k];
    const uint8_t b2 = w[wb2 + k];
    const uint8_t b3 = w[wb3 + k];

    const float2 w0 = float2(float(b0 & 0x0Fu) - 7.5f, float(b0 >> 4u) - 7.5f);
    const float2 w1 = float2(float(b1 & 0x0Fu) - 7.5f, float(b1 >> 4u) - 7.5f);
    const float2 w2 = float2(float(b2 & 0x0Fu) - 7.5f, float(b2 >> 4u) - 7.5f);
    const float2 w3 = float2(float(b3 & 0x0Fu) - 7.5f, float(b3 >> 4u) - 7.5f);

#pragma unroll
    for (uint r = 0; r < uint(TR); ++r) {
      const float x0 = float(x[xb[r] + 2u * k]);
      const float x1 = float(x[xb[r] + 2u * k + 1u]);
      acc0[r] = fma(x0, w0.x, fma(x1, w0.y, acc0[r]));
      acc1[r] = fma(x0, w1.x, fma(x1, w1.y, acc1[r]));
      acc2[r] = fma(x0, w2.x, fma(x1, w2.y, acc2[r]));
      acc3[r] = fma(x0, w3.x, fma(x1, w3.y, acc3[r]));
    }
  }
}

const float sc0 = float(s[oi0]);
const float sc1 = float(s[oi1]);
const float sc2 = float(s[oi2]);
const float sc3 = float(s[oi3]);

#pragma unroll
for (uint r = 0; r < uint(TR); ++r) {
  const float s0 = simd_sum(acc0[r]);
  const float s1 = simd_sum(acc1[r]);
  const float s2 = simd_sum(acc2[r]);
  const float s3 = simd_sum(acc3[r]);
  if (r0 + r < nr) {
    const size_t yb = size_t(r0 + r) * uint(OUT) + o0;
    if (lane == 0u && o0 + 0u < uint(OUT)) y[yb + 0u] = s0 * sc0;
    if (lane == 1u && o0 + 1u < uint(OUT)) y[yb + 1u] = s1 * sc1;
    if (lane == 2u && o0 + 2u < uint(OUT)) y[yb + 2u] = s2 * sc2;
    if (lane == 3u && o0 + 3u < uint(OUT)) y[yb + 3u] = s3 * sc3;
  }
}
