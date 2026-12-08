// Clean-room FP32-accumulated multiply-free Direct-L1 Vector Trellis decode helpers
// for hrnax-v6 SplitT8T6T4 kernels (`dl1_4b`: V=2 L=12 4b, `dl1_3b`: V=2 L=12 3b, `dl1_2b`: V=4 L=11 2b).
//
// ZERO integer multiplies anywhere. Strict 0-ULP invariance between M=1 (`bucket_one`) and
// bucketed M>1 (`bucket_run` at R_CAP=2/4): every row accumulates words in identical float2/float4 order.
// Direct-L1 codes are zero-centered int8_t (NO +0.5 mid-riser offset, NO +c[m] term!).

inline float hrnax_dl1_dot_v2_4(
    const device half2* xp,
    float2 q0,
    float2 q1,
    float2 q2,
    float2 q3) {
  float2 f2 = float2(0.0f);
  f2 = fma(float2(xp[0]), q0, f2);
  f2 = fma(float2(xp[1]), q1, f2);
  f2 = fma(float2(xp[2]), q2, f2);
  f2 = fma(float2(xp[3]), q3, f2);
  return f2.x + f2.y;
}

inline float hrnax_dl1_dot_v4_4(
    const device half4* xp,
    float4 q0,
    float4 q1,
    float4 q2,
    float4 q3) {
  float4 f4 = float4(0.0f);
  f4 = fma(float4(xp[0]), q0, f4);
  f4 = fma(float4(xp[1]), q1, f4);
  f4 = fma(float4(xp[2]), q2, f4);
  f4 = fma(float4(xp[3]), q3, f4);
  return (f4.x + f4.y) + (f4.z + f4.w);
}

inline void hrnax_dl1_v2_k4_unpack4(
    uint cur,
    uint prev16,
    const device char2* lut2,
    thread float2& q0,
    thread float2& q1,
    thread float2& q2,
    thread float2& q3) {
  constexpr uint MASK = 4095u;
  const uint lo32 = (cur << 16) | prev16;
  q0 = float2(lut2[(lo32 >> 12) & MASK]);
  q1 = float2(lut2[(cur >> 4) & MASK]);
  q2 = float2(lut2[(cur >> 12) & MASK]);
  q3 = float2(lut2[(cur >> 20) & MASK]);
}

inline void hrnax_dl1_v4_k2_unpack4(
    uint cur,
    uint prev16,
    const device char4* lut4,
    thread float4& q0,
    thread float4& q1,
    thread float4& q2,
    thread float4& q3) {
  constexpr uint MASK = 2047u;
  const uint lo32 = (cur << 16) | prev16;
  q0 = float4(lut4[(lo32 >> 13) & MASK]);
  q1 = float4(lut4[(cur >> 5) & MASK]);
  q2 = float4(lut4[(cur >> 13) & MASK]);
  q3 = float4(lut4[(cur >> 21) & MASK]);
}

inline void hrnax_dl1_v2_k3_unpack_q0(
    uint w0,
    uint a32,
    const device char2* lut2,
    thread float2& q0,
    thread float2& q1,
    thread float2& q2,
    thread float2& q3) {
  constexpr uint MASK = 4095u;
  q0 = float2(lut2[(a32 >> 10) & MASK]);
  q1 = float2(lut2[w0 & MASK]);
  q2 = float2(lut2[(w0 >> 6) & MASK]);
  q3 = float2(lut2[(w0 >> 12) & MASK]);
}

inline void hrnax_dl1_v2_k3_unpack_q1(
    uint w0,
    uint w1,
    uint b32,
    const device char2* lut2,
    thread float2& q0,
    thread float2& q1,
    thread float2& q2,
    thread float2& q3) {
  constexpr uint MASK = 4095u;
  q0 = float2(lut2[(w0 >> 18) & MASK]);
  q1 = float2(lut2[(b32 >> 8) & MASK]);
  q2 = float2(lut2[(b32 >> 14) & MASK]);
  q3 = float2(lut2[(w1 >> 4) & MASK]);
}

inline void hrnax_dl1_v2_k3_unpack_q2(
    uint w1,
    uint c32,
    const device char2* lut2,
    thread float2& q0,
    thread float2& q1,
    thread float2& q2,
    thread float2& q3) {
  constexpr uint MASK = 4095u;
  q0 = float2(lut2[(w1 >> 10) & MASK]);
  q1 = float2(lut2[(w1 >> 16) & MASK]);
  q2 = float2(lut2[(c32 >> 6) & MASK]);
  q3 = float2(lut2[(c32 >> 12) & MASK]);
}

inline void hrnax_dl1_v2_k3_unpack_q3(
    uint w2,
    const device char2* lut2,
    thread float2& q0,
    thread float2& q1,
    thread float2& q2,
    thread float2& q3) {
  constexpr uint MASK = 4095u;
  q0 = float2(lut2[(w2 >> 2) & MASK]);
  q1 = float2(lut2[(w2 >> 8) & MASK]);
  q2 = float2(lut2[(w2 >> 14) & MASK]);
  q3 = float2(lut2[(w2 >> 20) & MASK]);
}

template <int K_DIM, int T4_CODEC>
inline void hrnax_dl1_moe_bucket_one(
    const device half* x,
    const device uint8_t* w_row,
    const device uint8_t* dl1_lut,
    float s_val,
    uint in0,
    uint out0,
    uint n,
    uint n_dim,
    uint lane,
    uint sub_lane,
    device float* out) {
  constexpr uint FULL_BLOCKS = uint(K_DIM / 256);
  constexpr uint BLK256_BYTES =
      (T4_CODEC == 1) ? 128u : ((T4_CODEC == 2) ? 96u : 64u);
  const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);
  const device half* x_row = x + ulong(in0) * ulong(K_DIM);
  float acc = 0.0f;

  for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
    const device uint* blk_u32 =
        reinterpret_cast<const device uint*>(w_row + ulong(blk) * ulong(BLK256_BYTES));
    const device half* x_blk = x_row + blk * 256u + sub_lane * 32u;

    if constexpr (T4_CODEC == 1) {
      // Dl1_4b: V=2 L=12 4.0 bpw
      const device char2* lut2 = reinterpret_cast<const device char2*>(dl1_lut);
      const device half2* x2 = reinterpret_cast<const device half2*>(x_blk);
      const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
      const uint prev = simd_shuffle(raw.w, prev_lane);
      float2 q0, q1, q2, q3;
      hrnax_dl1_v2_k4_unpack4(raw.x, prev >> 16, lut2, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v2_4(x2 + 0u, q0, q1, q2, q3);
      hrnax_dl1_v2_k4_unpack4(raw.y, raw.x >> 16, lut2, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v2_4(x2 + 4u, q0, q1, q2, q3);
      hrnax_dl1_v2_k4_unpack4(raw.z, raw.y >> 16, lut2, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v2_4(x2 + 8u, q0, q1, q2, q3);
      hrnax_dl1_v2_k4_unpack4(raw.w, raw.z >> 16, lut2, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v2_4(x2 + 12u, q0, q1, q2, q3);
    } else if constexpr (T4_CODEC == 2) {
      // Dl1_3b: V=2 L=12 3.0 bpw
      const device char2* lut2 = reinterpret_cast<const device char2*>(dl1_lut);
      const device half2* x2 = reinterpret_cast<const device half2*>(x_blk);
      const uint w0 = blk_u32[sub_lane * 3u + 0u];
      const uint w1 = blk_u32[sub_lane * 3u + 1u];
      const uint w2 = blk_u32[sub_lane * 3u + 2u];
      const uint prev = simd_shuffle(w2, prev_lane);
      const uint a32 = (w0 << 16) | (prev >> 16);
      const uint b32 = (w1 << 16) | (w0 >> 16);
      const uint c32 = (w2 << 16) | (w1 >> 16);
      float2 q0, q1, q2, q3;
      hrnax_dl1_v2_k3_unpack_q0(w0, a32, lut2, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v2_4(x2 + 0u, q0, q1, q2, q3);
      hrnax_dl1_v2_k3_unpack_q1(w0, w1, b32, lut2, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v2_4(x2 + 4u, q0, q1, q2, q3);
      hrnax_dl1_v2_k3_unpack_q2(w1, c32, lut2, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v2_4(x2 + 8u, q0, q1, q2, q3);
      hrnax_dl1_v2_k3_unpack_q3(w2, lut2, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v2_4(x2 + 12u, q0, q1, q2, q3);
    } else {
      // Dl1_2b: V=4 L=11 2.0 bpw
      const device char4* lut4 = reinterpret_cast<const device char4*>(dl1_lut);
      const device half4* x4 = reinterpret_cast<const device half4*>(x_blk);
      const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
      const uint prev = simd_shuffle(raw.y, prev_lane);
      float4 q0, q1, q2, q3;
      hrnax_dl1_v4_k2_unpack4(raw.x, prev >> 16, lut4, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v4_4(x4 + 0u, q0, q1, q2, q3);
      hrnax_dl1_v4_k2_unpack4(raw.y, raw.x >> 16, lut4, q0, q1, q2, q3);
      acc += hrnax_dl1_dot_v4_4(x4 + 4u, q0, q1, q2, q3);
    }
  }

  acc += simd_shuffle_xor(acc, 1u);
  acc += simd_shuffle_xor(acc, 2u);
  acc += simd_shuffle_xor(acc, 4u);
  if (sub_lane == 0u && n < n_dim) {
    out[ulong(out0) * ulong(n_dim) + ulong(n)] = fma(s_val, acc, 0.0f);
  }
}

template <int K_DIM, int T4_CODEC, int R_CAP>
inline void hrnax_dl1_moe_bucket_run(
    const device half* x,
    const device uint8_t* w_row,
    const device uint8_t* dl1_lut,
    float s_val,
    const threadgroup uint* tg_in,
    const threadgroup uint* tg_out,
    uint cnt,
    uint n,
    uint n_dim,
    uint lane,
    uint sub_lane,
    device float* out) {
  constexpr uint FULL_BLOCKS = uint(K_DIM / 256);
  constexpr uint BLK256_BYTES =
      (T4_CODEC == 1) ? 128u : ((T4_CODEC == 2) ? 96u : 64u);
  constexpr uint STEP_UNIT = (T4_CODEC == 3) ? uint(K_DIM / 4) : uint(K_DIM / 2);
  const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);

  uint x_vec_off[R_CAP];
  float acc[R_CAP];
  #pragma unroll
  for (uint t = 0u; t < uint(R_CAP); ++t) {
    x_vec_off[t] = (t < cnt) ? (tg_in[t] * STEP_UNIT) : 0u;
    acc[t] = 0.0f;
  }

  for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
    const device uint* blk_u32 =
        reinterpret_cast<const device uint*>(w_row + ulong(blk) * ulong(BLK256_BYTES));
    const device half* x_blk_base = x + blk * 256u + sub_lane * 32u;

    if constexpr (T4_CODEC == 1) {
      const device char2* lut2 = reinterpret_cast<const device char2*>(dl1_lut);
      const device half2* x2_base = reinterpret_cast<const device half2*>(x_blk_base);
      const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
      const uint prev = simd_shuffle(raw.w, prev_lane);
      float2 q0, q1, q2, q3;

      hrnax_dl1_v2_k4_unpack4(raw.x, prev >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v2_4(x2_base + x_vec_off[t] + 0u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v2_k4_unpack4(raw.y, raw.x >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v2_4(x2_base + x_vec_off[t] + 4u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v2_k4_unpack4(raw.z, raw.y >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v2_4(x2_base + x_vec_off[t] + 8u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v2_k4_unpack4(raw.w, raw.z >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v2_4(x2_base + x_vec_off[t] + 12u, q0, q1, q2, q3);
        }
      }
    } else if constexpr (T4_CODEC == 2) {
      const device char2* lut2 = reinterpret_cast<const device char2*>(dl1_lut);
      const device half2* x2_base = reinterpret_cast<const device half2*>(x_blk_base);
      const uint w0 = blk_u32[sub_lane * 3u + 0u];
      const uint w1 = blk_u32[sub_lane * 3u + 1u];
      const uint w2 = blk_u32[sub_lane * 3u + 2u];
      const uint prev = simd_shuffle(w2, prev_lane);
      const uint a32 = (w0 << 16) | (prev >> 16);
      const uint b32 = (w1 << 16) | (w0 >> 16);
      const uint c32 = (w2 << 16) | (w1 >> 16);
      float2 q0, q1, q2, q3;
      hrnax_dl1_v2_k3_unpack_q0(w0, a32, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v2_4(x2_base + x_vec_off[t] + 0u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v2_k3_unpack_q1(w0, w1, b32, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v2_4(x2_base + x_vec_off[t] + 4u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v2_k3_unpack_q2(w1, c32, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v2_4(x2_base + x_vec_off[t] + 8u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v2_k3_unpack_q3(w2, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v2_4(x2_base + x_vec_off[t] + 12u, q0, q1, q2, q3);
        }
      }
    } else {
      const device char4* lut4 = reinterpret_cast<const device char4*>(dl1_lut);
      const device half4* x4_base = reinterpret_cast<const device half4*>(x_blk_base);
      const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
      const uint prev = simd_shuffle(raw.y, prev_lane);
      float4 q0, q1, q2, q3;

      hrnax_dl1_v4_k2_unpack4(raw.x, prev >> 16, lut4, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v4_4(x4_base + x_vec_off[t] + 0u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v4_k2_unpack4(raw.y, raw.x >> 16, lut4, q0, q1, q2, q3);
      #pragma unroll
      for (uint t = 0u; t < uint(R_CAP); ++t) {
        if (R_CAP <= 8 || t < cnt) {
          acc[t] += hrnax_dl1_dot_v4_4(x4_base + x_vec_off[t] + 4u, q0, q1, q2, q3);
        }
      }
    }
  }

  #pragma unroll
  for (uint t = 0u; t < uint(R_CAP); ++t) {
    if (t < cnt) {
      float d = acc[t];
      d += simd_shuffle_xor(d, 1u);
      d += simd_shuffle_xor(d, 2u);
      d += simd_shuffle_xor(d, 4u);
      if (sub_lane == 0u && n < n_dim) {
        out[ulong(tg_out[t]) * ulong(n_dim) + ulong(n)] = fma(s_val, d, 0.0f);
      }
    }
  }
}
