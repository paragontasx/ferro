// From-scratch vectorized split of activations into PASSES half planes for mixed half x bfloat
// dense BF16 prefill: x = p0 (+ p1) with p0 = half(x), p1 = half(x - float(p0)).
// PASSES = 1 holds F16 activations exactly; PASSES = 2 holds normal FP32 activations to 22-bit
// significand precision (rel <= 2.4e-7), saving 33% of prefill GEMM work vs 3 bfloat planes.
//
// Templates: PASSES (1 or 2), XT (float, half or bfloat)
// Inputs: x (XT, [len]), len (U32)
// Output: planes (F16, [PASSES, len])
// Launch: grid = [ceil(len / 4), 1, 1], group = [256, 1, 1]

const uint i4 = thread_position_in_grid.x;
const uint base = i4 * 4u;
if (base >= len) {
  return;
}
const ulong plane = ulong(len);
if (((len & 3u) == 0u) && (base + 4u <= len)) {
  const vec<XT, 4> xv = *(const device vec<XT, 4>*)(x + base);
  const float4 r = float4(float(xv.x), float(xv.y), float(xv.z), float(xv.w));
  const half4 p0 = half4(r);
  *(device half4*)(planes + base) = p0;
  if constexpr (PASSES >= 2) {
    const float4 p0f = float4(p0);
    const float4 rem = metal::select(r - p0f, float4(0.0f), !metal::isfinite(p0f));
    *(device half4*)(planes + plane + base) = half4(rem);
  }
} else {
  const uint end = metal::min(base + 4u, len);
  for (uint j = base; j < end; ++j) {
    const float r = float(x[j]);
    const half p0 = half(r);
    planes[j] = p0;
    if constexpr (PASSES >= 2) {
      const float p0f = float(p0);
      const float rem = metal::isfinite(p0f) ? (r - p0f) : 0.0f;
      planes[plane + j] = half(rem);
    }
  }
}
