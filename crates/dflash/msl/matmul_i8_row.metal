// ds_matmul_i8_row: clean-room per-row symmetric INT8 GEMM for DFlash2 decode and prefill append.
// Each simdgroup computes TO (2 or 4) output features across TR rows using coalesced char4/bfloat4
// loads with zero xb[TR] register overhead, applying per-row F16 scale s[o] after simd_sum.
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x >> 5u) * uint(TO);
const uint r0 = thread_position_in_grid.y * uint(TR);
const uint nr = uint(rows);
if (o0 >= uint(OUT)) return;

if constexpr (TO == 2 && (uint(IN) % 4u) == 0u) {
  constexpr uint IN4 = uint(IN) / 4u;
  const device char4* w4 = (const device char4*)w;
  const device bfloat4* x4 = (const device bfloat4*)x;

  const uint oi0 = o0;
  const uint oi1 = min(o0 + 1u, uint(OUT) - 1u);
  const size_t wb0 = size_t(oi0) * IN4;
  const size_t wb1 = size_t(oi1) * IN4;

  float acc0[TR], acc1[TR];
#pragma unroll
  for (uint r = 0u; r < uint(TR); ++r) {
    acc0[r] = 0.0f;
    acc1[r] = 0.0f;
  }

  if (r0 + uint(TR) <= nr) {
    const device bfloat4* xr0 = x4 + size_t(r0) * IN4;
    for (uint k = lane; k < IN4; k += 32u) {
      const float4 wv0 = float4(w4[wb0 + k]);
      const float4 wv1 = float4(w4[wb1 + k]);
#pragma unroll
      for (uint r = 0u; r < uint(TR); ++r) {
        const float4 xv = float4(xr0[r * IN4 + k]);
        acc0[r] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[r]))));
        acc1[r] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[r]))));
      }
    }
  } else {
    for (uint k = lane; k < IN4; k += 32u) {
      const float4 wv0 = float4(w4[wb0 + k]);
      const float4 wv1 = float4(w4[wb1 + k]);
#pragma unroll
      for (uint r = 0u; r < uint(TR); ++r) {
        const uint rr = min(r0 + r, nr - 1u);
        const float4 xv = float4(x4[size_t(rr) * IN4 + k]);
        acc0[r] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[r]))));
        acc1[r] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[r]))));
      }
    }
  }

  const float sc0 = float(s[oi0]);
  const float sc1 = float(s[oi1]);
#pragma unroll
  for (uint r = 0u; r < uint(TR); ++r) {
    const float s0 = simd_sum(acc0[r]);
    const float s1 = simd_sum(acc1[r]);
    if (r0 + r < nr) {
      const size_t yb = size_t(r0 + r) * uint(OUT) + o0;
      if (lane == 0u) y[yb + 0u] = bfloat16_t(s0 * sc0);
      if (lane == 1u && o0 + 1u < uint(OUT)) y[yb + 1u] = bfloat16_t(s1 * sc1);
    }
  }
  return;
}

const uint oi0 = min(o0 + 0u, uint(OUT) - 1u);
const uint oi1 = min(o0 + 1u, uint(OUT) - 1u);
const uint oi2 = min(o0 + 2u, uint(OUT) - 1u);
const uint oi3 = min(o0 + 3u, uint(OUT) - 1u);

float acc0[TR], acc1[TR], acc2[TR], acc3[TR];
#pragma unroll
for (uint r = 0u; r < uint(TR); ++r) {
  acc0[r] = 0.0f;
  acc1[r] = 0.0f;
  acc2[r] = 0.0f;
  acc3[r] = 0.0f;
}

if constexpr ((uint(IN) % 4u) == 0u) {
  constexpr uint IN4 = uint(IN) / 4u;
  const device char4* w4 = (const device char4*)w;
  const device bfloat4* x4 = (const device bfloat4*)x;

  const size_t wb0 = size_t(oi0) * IN4;
  const size_t wb1 = size_t(oi1) * IN4;
  const size_t wb2 = size_t(oi2) * IN4;
  const size_t wb3 = size_t(oi3) * IN4;

  if (r0 + uint(TR) <= nr) {
    const device bfloat4* xr0 = x4 + size_t(r0) * IN4;
    for (uint k = lane; k < IN4; k += 32u) {
      const float4 wv0 = float4(w4[wb0 + k]);
      const float4 wv1 = float4(w4[wb1 + k]);
      const float4 wv2 = float4(w4[wb2 + k]);
      const float4 wv3 = float4(w4[wb3 + k]);
#pragma unroll
      for (uint r = 0u; r < uint(TR); ++r) {
        const float4 xv = float4(xr0[r * IN4 + k]);
        acc0[r] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[r]))));
        acc1[r] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[r]))));
        acc2[r] = fma(xv.x, wv2.x, fma(xv.y, wv2.y, fma(xv.z, wv2.z, fma(xv.w, wv2.w, acc2[r]))));
        acc3[r] = fma(xv.x, wv3.x, fma(xv.y, wv3.y, fma(xv.z, wv3.z, fma(xv.w, wv3.w, acc3[r]))));
      }
    }
  } else {
    for (uint k = lane; k < IN4; k += 32u) {
      const float4 wv0 = float4(w4[wb0 + k]);
      const float4 wv1 = float4(w4[wb1 + k]);
      const float4 wv2 = float4(w4[wb2 + k]);
      const float4 wv3 = float4(w4[wb3 + k]);
#pragma unroll
      for (uint r = 0u; r < uint(TR); ++r) {
        const uint rr = min(r0 + r, nr - 1u);
        const float4 xv = float4(x4[size_t(rr) * IN4 + k]);
        acc0[r] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[r]))));
        acc1[r] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[r]))));
        acc2[r] = fma(xv.x, wv2.x, fma(xv.y, wv2.y, fma(xv.z, wv2.z, fma(xv.w, wv2.w, acc2[r]))));
        acc3[r] = fma(xv.x, wv3.x, fma(xv.y, wv3.y, fma(xv.z, wv3.z, fma(xv.w, wv3.w, acc3[r]))));
      }
    }
  }
} else {
  const device int8_t* ws = (const device int8_t*)w;
  const device bfloat16_t* xs = (const device bfloat16_t*)x;

  const size_t wb0 = size_t(oi0) * uint(IN);
  const size_t wb1 = size_t(oi1) * uint(IN);
  const size_t wb2 = size_t(oi2) * uint(IN);
  const size_t wb3 = size_t(oi3) * uint(IN);

  for (uint k = lane; k < uint(IN); k += 32u) {
    const float wv0 = float(ws[wb0 + k]);
    const float wv1 = float(ws[wb1 + k]);
    const float wv2 = float(ws[wb2 + k]);
    const float wv3 = float(ws[wb3 + k]);
#pragma unroll
    for (uint r = 0u; r < uint(TR); ++r) {
      const uint rr = min(r0 + r, nr - 1u);
      const float xv = float(xs[size_t(rr) * uint(IN) + k]);
      acc0[r] = fma(xv, wv0, acc0[r]);
      acc1[r] = fma(xv, wv1, acc1[r]);
      acc2[r] = fma(xv, wv2, acc2[r]);
      acc3[r] = fma(xv, wv3, acc3[r]);
    }
  }
}

const float sc0 = float(s[oi0]);
const float sc1 = float(s[oi1]);
const float sc2 = float(s[oi2]);
const float sc3 = float(s[oi3]);

#pragma unroll
for (uint r = 0u; r < uint(TR); ++r) {
  const float s0 = simd_sum(acc0[r]);
  const float s1 = simd_sum(acc1[r]);
  const float s2 = simd_sum(acc2[r]);
  const float s3 = simd_sum(acc3[r]);
  if (r0 + r < nr) {
    const size_t yb = size_t(r0 + r) * uint(OUT) + o0;
    if (lane == 0u && o0 + 0u < uint(OUT)) y[yb + 0u] = bfloat16_t(s0 * sc0);
    if (lane == 1u && o0 + 1u < uint(OUT)) y[yb + 1u] = bfloat16_t(s1 * sc1);
    if (lane == 2u && o0 + 2u < uint(OUT)) y[yb + 2u] = bfloat16_t(s2 * sc2);
    if (lane == 3u && o0 + 3u < uint(OUT)) y[yb + 3u] = bfloat16_t(s3 * sc3);
  }
}
