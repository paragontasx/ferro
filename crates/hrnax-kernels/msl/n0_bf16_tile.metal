// From-scratch dense BF16 decode/verify tile for exact attention (Plan N, hrnax-n-dense).
// BF16 weights [N, K] streamed by 8 lanes per output row (16 rows per 128-thread group); each lane
// takes 16 consecutive k (32 B) per 128-k step. BF16 -> FP32 is a 16-bit shift; activations XT
// (bfloat or half) widen to FP32; FP32 products and sums, no scales, no rotation.
// One tile function serves the single and the fused multi-projection kernels, so both are 0-ULP
// identical, and every row runs the same step for any ROWS (M=1 == M=8 == M=16).

#pragma clang fp contract(off)

template <typename XT>
inline float4 n0d_x4(const device XT* p) {
  return float4(*reinterpret_cast<const device vec<XT, 4>*>(p));
}

inline float n0d_dot8(uint4 w, float4 xa, float4 xb) {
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
inline void n0d_step(uint4 w0, uint4 w1, const device XT* x_lane, thread float& acc) {
  const float a = n0d_dot8(w0, n0d_x4<XT>(x_lane + 0), n0d_x4<XT>(x_lane + 4));
  const float b = n0d_dot8(w1, n0d_x4<XT>(x_lane + 8), n0d_x4<XT>(x_lane + 12));
  acc += a + b;
}

// Rows [row_base, row_base + ROWS) x outputs [tile_x * 16, tile_x * 16 + 16) of one projection.
template <int K_DIM, int ROWS, typename XT, typename OutT>
inline void n0d_tile(const device XT* x, const device uint8_t* w, uint m_dim, uint n_u,
                     uint row_base, uint tile_x, uint sg, uint lane, device OutT* out) {
  constexpr uint STEPS = uint(K_DIM / 128);
  const uint cnt = min(uint(ROWS), m_dim - row_base);
  const uint sub_lane = lane & 7u;
  const uint n = tile_x * 16u + sg * 4u + (lane >> 3);
  const uint n_safe = min(n, n_u - 1u);
  const device uint8_t* wp = w + ulong(n_safe) * ulong(K_DIM) * 2ul + sub_lane * 32u;
  const device XT* x_lane = x + ulong(row_base) * ulong(K_DIM) + sub_lane * 16u;

  if constexpr (ROWS == 1) {
    float acc = 0.0f;
    for (uint st = 0u; st < STEPS; ++st) {
      const device uint4* wq = reinterpret_cast<const device uint4*>(wp + st * 256u);
      const uint4 w0 = wq[0];
      const uint4 w1 = wq[1];
      n0d_step<XT>(w0, w1, x_lane + st * 128u, acc);
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    if (sub_lane == 0u && n < n_u) {
      out[ulong(row_base) * ulong(n_u) + ulong(n)] = OutT(acc);
    }
    return;
  }

  float acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    acc[r] = 0.0f;
  }
  if (cnt == uint(ROWS)) {
    for (uint st = 0u; st < STEPS; ++st) {
      const device uint4* wq = reinterpret_cast<const device uint4*>(wp + st * 256u);
      const uint4 w0 = wq[0];
      const uint4 w1 = wq[1];
      const device XT* x_step = x_lane + st * 128u;
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        n0d_step<XT>(w0, w1, x_step + r * uint(K_DIM), acc[r]);
      }
    }
  } else {
    uint x_off[ROWS];
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      x_off[r] = (r < cnt) ? r * uint(K_DIM) : 0u;
    }
    for (uint st = 0u; st < STEPS; ++st) {
      const device uint4* wq = reinterpret_cast<const device uint4*>(wp + st * 256u);
      const uint4 w0 = wq[0];
      const uint4 w1 = wq[1];
      const device XT* x_step = x_lane + st * 128u;
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        n0d_step<XT>(w0, w1, x_step + x_off[r], acc[r]);
      }
    }
  }
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    if (r < cnt) {
      float d = acc[r];
      d += simd_shuffle_xor(d, 1u);
      d += simd_shuffle_xor(d, 2u);
      d += simd_shuffle_xor(d, 4u);
      if (sub_lane == 0u && n < n_u) {
        out[ulong(row_base + r) * ulong(n_u) + ulong(n)] = OutT(d);
      }
    }
  }
}
