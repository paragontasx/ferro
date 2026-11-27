// ds_matmul_bf16: written for hivengine. High-bandwidth vectorized BF16 GEMM for DFlash2 small-row
// decode/append (rows <= 8, IN % 128 == 0): each simdgroup computes TO = 4 output features across TR = ROWS rows in one
// pass using 4-wide bfloat4 (8-byte) coalesced loads, keeping all accumulators in registers with zero spilling.
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x / 32u) * 4u;
const uint r0 = thread_position_in_grid.y * uint(TR);
const uint nr = uint(rows);
if (o0 >= uint(OUT)) return;

constexpr uint IN4 = uint(IN) / 4u;
const device bfloat4* w4 = (const device bfloat4*)w;
const device bfloat4* x4 = (const device bfloat4*)x;

const size_t wb0 = size_t(min(o0 + 0u, uint(OUT) - 1u)) * IN4;
const size_t wb1 = size_t(min(o0 + 1u, uint(OUT) - 1u)) * IN4;
const size_t wb2 = size_t(min(o0 + 2u, uint(OUT) - 1u)) * IN4;
const size_t wb3 = size_t(min(o0 + 3u, uint(OUT) - 1u)) * IN4;

size_t xb[TR];
#pragma unroll
for (uint r = 0; r < uint(TR); ++r) {
  xb[r] = size_t(min(r0 + r, nr - 1u)) * IN4;
}

float acc0[TR], acc1[TR], acc2[TR], acc3[TR];
#pragma unroll
for (uint r = 0; r < uint(TR); ++r) {
  acc0[r] = 0.0f;
  acc1[r] = 0.0f;
  acc2[r] = 0.0f;
  acc3[r] = 0.0f;
}

for (uint k = lane; k < IN4; k += 32u) {
  const float4 wv0 = float4(w4[wb0 + k]);
  const float4 wv1 = float4(w4[wb1 + k]);
  const float4 wv2 = float4(w4[wb2 + k]);
  const float4 wv3 = float4(w4[wb3 + k]);
#pragma unroll
  for (uint r = 0; r < uint(TR); ++r) {
    const float4 xv = float4(x4[xb[r] + k]);
    acc0[r] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[r]))));
    acc1[r] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[r]))));
    acc2[r] = fma(xv.x, wv2.x, fma(xv.y, wv2.y, fma(xv.z, wv2.z, fma(xv.w, wv2.w, acc2[r]))));
    acc3[r] = fma(xv.x, wv3.x, fma(xv.y, wv3.y, fma(xv.z, wv3.z, fma(xv.w, wv3.w, acc3[r]))));
  }
}

#pragma unroll
for (uint r = 0; r < uint(TR); ++r) {
  const float s0 = simd_sum(acc0[r]);
  const float s1 = simd_sum(acc1[r]);
  const float s2 = simd_sum(acc2[r]);
  const float s3 = simd_sum(acc3[r]);
  if (r0 + r < nr) {
    const size_t yb = size_t(r0 + r) * uint(OUT) + o0;
    if (lane == 0u && o0 + 0u < uint(OUT)) y[yb + 0u] = bfloat16_t(s0);
    if (lane == 1u && o0 + 1u < uint(OUT)) y[yb + 1u] = bfloat16_t(s1);
    if (lane == 2u && o0 + 2u < uint(OUT)) y[yb + 2u] = bfloat16_t(s2);
    if (lane == 3u && o0 + 3u < uint(OUT)) y[yb + 3u] = bfloat16_t(s3);
  }
}
