// From-scratch Gate N0 dense BF16 row helpers (exact attention): BF16 weights [N, K] streamed by
// 8 lanes per output row; each lane takes 16 consecutive k (32 B) per 128-k step. BF16 -> FP32 is
// a 16-bit shift; activations XT (half or bfloat) widen to FP32; FP32 products and sums.
// Same per-row step for every ROWS -> 0-ULP M=1 == M=8.

#pragma clang fp contract(off)

template <typename XT>
inline float4 n0_x4(const device XT* p) {
  return float4(*reinterpret_cast<const device vec<XT, 4>*>(p));
}

inline float n0_bf16_dot8(uint4 w, float4 xa, float4 xb) {
  float a = xa.x * as_type<float>(w.x << 16);
  a = fma(xa.y, as_type<float>(w.x & 0xFFFF0000u), a);
  a = fma(xa.z, as_type<float>(w.y << 16), a);
  a = fma(xa.w, as_type<float>(w.y & 0xFFFF0000u), a);
  a = fma(xb.x, as_type<float>(w.z << 16), a);
  a = fma(xb.y, as_type<float>(w.z & 0xFFFF0000u), a);
  a = fma(xb.z, as_type<float>(w.w << 16), a);
  a = fma(xb.w, as_type<float>(w.w & 0xFFFF0000u), a);
  return a;
}

template <typename XT>
inline void n0_bf16_row_step(uint4 w0, uint4 w1, const device XT* x_lane, thread float& acc) {
  const float a = n0_bf16_dot8(w0, n0_x4<XT>(x_lane + 0), n0_x4<XT>(x_lane + 4));
  const float b = n0_bf16_dot8(w1, n0_x4<XT>(x_lane + 8), n0_x4<XT>(x_lane + 12));
  acc += a + b;
}
