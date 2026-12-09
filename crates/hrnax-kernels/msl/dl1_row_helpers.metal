// Clean-room FP32-accumulated multiply-free Direct-L1 Vector Trellis decode helpers
// for hrnax-v6 SplitT8T6T4 kernels:
//   1 = Dl1_4b (V=2 L=12 4.0 bpw), 2 = Dl1_3b (V=2 L=12 3.0 bpw), 3 = Dl1_2b (V=4 L=11 2.0 bpw),
//   4 = Dl1_2p5b (V=2 L=12 2.5 bpw), 5 = Dl1_3bFast (V=2 L=10 3.0 bpw, 4 KiB half2),
//   6 = Dl1_3p5b (V=2 L=12 3.5 bpw), 7 = Dl1_4bT12 (V=2 L=12 4.0 bpw),
//   8 = Dl1_4bL13 (V=2 L=13 4.0 bpw), 9 = Dl1_4p5b (V=2 L=12 4.5 bpw).
//
// ZERO integer multiplies anywhere. Strict 0-ULP invariance between M=1 (`bucket_one`) and
// bucketed M>1 (`bucket_run` at R_CAP=2/4): every row accumulates words in identical float2/float4/half2 order.
// Direct-L1 codes are zero-centered int8_t (NO +0.5 mid-riser offset, NO +c[m] term!).

inline constexpr uint hrnax_dl1_blk256_bytes(int codec) {
  return (codec == 1 || codec == 7 || codec == 8) ? 128u :
         ((codec == 2 || codec == 5) ? 96u :
         ((codec == 3) ? 64u :
         ((codec == 4) ? 80u :
         ((codec == 6) ? 112u : 144u))));
}

inline constexpr ulong hrnax_dl1_row_bytes(int codec, uint k_dim) {
  return (ulong(k_dim) >> 8) * ulong(hrnax_dl1_blk256_bytes(codec));
}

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

template <uint MASK, uint S0, uint S1, uint S2, uint S3>
inline void hrnax_dl1_v2_k4_unpack4_m(
    uint cur,
    uint prev16,
    const device char2* lut2,
    thread float2& q0,
    thread float2& q1,
    thread float2& q2,
    thread float2& q3) {
  const uint lo32 = (cur << 16) | prev16;
  q0 = float2(lut2[(lo32 >> S0) & MASK]);
  q1 = float2(lut2[(cur >> S1) & MASK]);
  q2 = float2(lut2[(cur >> S2) & MASK]);
  q3 = float2(lut2[(cur >> S3) & MASK]);
}

inline void hrnax_dl1_v2_k4_unpack4(
    uint cur,
    uint prev16,
    const device char2* lut2,
    thread float2& q0,
    thread float2& q1,
    thread float2& q2,
    thread float2& q3) {
  hrnax_dl1_v2_k4_unpack4_m<4095u, 12u, 4u, 12u, 20u>(cur, prev16, lut2, q0, q1, q2, q3);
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

template <int R_CAP>
inline void hrnax_dl1_accum_v2_q(
    const device half2* x2_base,
    const thread ulong* x_vec_off,
    uint cnt,
    uint q_off,
    float2 q0,
    float2 q1,
    float2 q2,
    float2 q3,
    thread float* acc) {
  #pragma unroll
  for (uint t = 0u; t < uint(R_CAP); ++t) {
    if (R_CAP <= 8 || t < cnt) {
      acc[t] += hrnax_dl1_dot_v2_4(x2_base + x_vec_off[t] + q_off, q0, q1, q2, q3);
    }
  }
}

template <int T4_CODEC, int R_CAP>
inline void hrnax_dl1_accum_block(
    const device uint* blk_u32,
    const device half* x_blk_base,
    const device uint8_t* dl1_lut,
    const thread ulong* x_vec_off,
    uint cnt,
    uint sub_lane,
    uint prev_lane,
    thread float* acc) {
  if constexpr (T4_CODEC == 1 || T4_CODEC == 7 || T4_CODEC == 8) {
    // Dl1_4b / Dl1_4bT12 (L=12, MASK=4095) & Dl1_4bL13 (L=13, MASK=8191)
    constexpr uint MASK = (T4_CODEC == 8) ? 8191u : 4095u;
    constexpr uint S0 = (T4_CODEC == 8) ? 11u : 12u;
    constexpr uint S1 = (T4_CODEC == 8) ? 3u : 4u;
    constexpr uint S2 = (T4_CODEC == 8) ? 11u : 12u;
    constexpr uint S3 = (T4_CODEC == 8) ? 19u : 20u;
    const device char2* lut2 = reinterpret_cast<const device char2*>(dl1_lut);
    const device half2* x2_base = reinterpret_cast<const device half2*>(x_blk_base);
    const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
    const uint prev = simd_shuffle(raw.w, prev_lane);
    float2 q0, q1, q2, q3;
    hrnax_dl1_v2_k4_unpack4_m<MASK, S0, S1, S2, S3>(raw.x, prev >> 16, lut2, q0, q1, q2, q3);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 0u, q0, q1, q2, q3, acc);
    hrnax_dl1_v2_k4_unpack4_m<MASK, S0, S1, S2, S3>(raw.y, raw.x >> 16, lut2, q0, q1, q2, q3);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 4u, q0, q1, q2, q3, acc);
    hrnax_dl1_v2_k4_unpack4_m<MASK, S0, S1, S2, S3>(raw.z, raw.y >> 16, lut2, q0, q1, q2, q3);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 8u, q0, q1, q2, q3, acc);
    hrnax_dl1_v2_k4_unpack4_m<MASK, S0, S1, S2, S3>(raw.w, raw.z >> 16, lut2, q0, q1, q2, q3);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 12u, q0, q1, q2, q3, acc);
  } else if constexpr (T4_CODEC == 2) {
    // Dl1_3b: V=2 L=12 3.0 bpw (8 KiB char2)
    constexpr uint MASK = 4095u;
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
    q0 = float2(lut2[(a32 >> 10) & MASK]);
    q1 = float2(lut2[w0 & MASK]);
    q2 = float2(lut2[(w0 >> 6) & MASK]);
    q3 = float2(lut2[(w0 >> 12) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 0u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(w0 >> 18) & MASK]);
    q1 = float2(lut2[(b32 >> 8) & MASK]);
    q2 = float2(lut2[(b32 >> 14) & MASK]);
    q3 = float2(lut2[(w1 >> 4) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 4u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(w1 >> 10) & MASK]);
    q1 = float2(lut2[(w1 >> 16) & MASK]);
    q2 = float2(lut2[(c32 >> 6) & MASK]);
    q3 = float2(lut2[(c32 >> 12) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 8u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(w2 >> 2) & MASK]);
    q1 = float2(lut2[(w2 >> 8) & MASK]);
    q2 = float2(lut2[(w2 >> 14) & MASK]);
    q3 = float2(lut2[(w2 >> 20) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 12u, q0, q1, q2, q3, acc);
  } else if constexpr (T4_CODEC == 5) {
    // Dl1_3bFast: V=2 L=10 3.0 bpw (4 KiB half2 LUT + inner-block half2 FMA)
    constexpr uint MASK = 1023u;
    const device half2* lut_h2 = reinterpret_cast<const device half2*>(dl1_lut);
    const device half2* x2_base = reinterpret_cast<const device half2*>(x_blk_base);
    const uint w0 = blk_u32[sub_lane * 3u + 0u];
    const uint w1 = blk_u32[sub_lane * 3u + 1u];
    const uint w2 = blk_u32[sub_lane * 3u + 2u];
    const uint prev = simd_shuffle(w2, prev_lane);
    const uint a32 = (w0 << 16) | (prev >> 16);
    const uint b32 = (w1 << 16) | (w0 >> 16);
    const uint c32 = (w2 << 16) | (w1 >> 16);
    const half2 h0  = lut_h2[(a32 >> 12) & MASK];
    const half2 h1  = lut_h2[(w0 >> 2) & MASK];
    const half2 h2  = lut_h2[(w0 >> 8) & MASK];
    const half2 h3  = lut_h2[(w0 >> 14) & MASK];
    const half2 h4  = lut_h2[(w0 >> 20) & MASK];
    const half2 h5  = lut_h2[(b32 >> 10) & MASK];
    const half2 h6  = lut_h2[w1 & MASK];
    const half2 h7  = lut_h2[(w1 >> 6) & MASK];
    const half2 h8  = lut_h2[(w1 >> 12) & MASK];
    const half2 h9  = lut_h2[(w1 >> 18) & MASK];
    const half2 h10 = lut_h2[(c32 >> 8) & MASK];
    const half2 h11 = lut_h2[(c32 >> 14) & MASK];
    const half2 h12 = lut_h2[(w2 >> 4) & MASK];
    const half2 h13 = lut_h2[(w2 >> 10) & MASK];
    const half2 h14 = lut_h2[(w2 >> 16) & MASK];
    const half2 h15 = lut_h2[(w2 >> 22) & MASK];
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 8 || t < cnt) {
        const device half2* x2 = x2_base + x_vec_off[t];
        half2 acc_h0 = half2(0.0h);
        acc_h0 = fma(x2[0], h0, acc_h0);
        acc_h0 = fma(x2[1], h1, acc_h0);
        acc_h0 = fma(x2[2], h2, acc_h0);
        acc_h0 = fma(x2[3], h3, acc_h0);
        acc_h0 = fma(x2[4], h4, acc_h0);
        acc_h0 = fma(x2[5], h5, acc_h0);
        acc_h0 = fma(x2[6], h6, acc_h0);
        acc_h0 = fma(x2[7], h7, acc_h0);
        half2 acc_h1 = half2(0.0h);
        acc_h1 = fma(x2[8], h8, acc_h1);
        acc_h1 = fma(x2[9], h9, acc_h1);
        acc_h1 = fma(x2[10], h10, acc_h1);
        acc_h1 = fma(x2[11], h11, acc_h1);
        acc_h1 = fma(x2[12], h12, acc_h1);
        acc_h1 = fma(x2[13], h13, acc_h1);
        acc_h1 = fma(x2[14], h14, acc_h1);
        acc_h1 = fma(x2[15], h15, acc_h1);
        acc[t] += (float(acc_h0.x) + float(acc_h0.y)) + (float(acc_h1.x) + float(acc_h1.y));
      }
    }
  } else if constexpr (T4_CODEC == 3) {
    // Dl1_2b: V=4 L=11 2.0 bpw (8 KiB char4)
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
  } else if constexpr (T4_CODEC == 4) {
    // Dl1_2p5b: V=2 L=12 fresh=5 2.5 bpw (8 KiB char2, 5 ushorts/sublane)
    constexpr uint MASK = 4095u;
    const device char2* lut2 = reinterpret_cast<const device char2*>(dl1_lut);
    const device half2* x2_base = reinterpret_cast<const device half2*>(x_blk_base);
    const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_u32) + sub_lane * 5u;
    const uint s0 = uint(blk_u16[0]);
    const uint s1 = uint(blk_u16[1]);
    const uint s2 = uint(blk_u16[2]);
    const uint s3 = uint(blk_u16[3]);
    const uint s4 = uint(blk_u16[4]);
    const uint prev16 = simd_shuffle(s4, prev_lane);
    const uint lo0 = (s0 << 16) | prev16;
    const uint lo1 = (s1 << 16) | s0;
    const uint lo2 = (s2 << 16) | s1;
    const uint lo3 = (s3 << 16) | s2;
    const uint lo4 = (s4 << 16) | s3;
    float2 q0, q1, q2, q3;
    q0 = float2(lut2[(lo0 >> 9) & MASK]);
    q1 = float2(lut2[(lo0 >> 14) & MASK]);
    q2 = float2(lut2[(s0 >> 3) & MASK]);
    q3 = float2(lut2[(lo1 >> 8) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 0u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(lo1 >> 13) & MASK]);
    q1 = float2(lut2[(s1 >> 2) & MASK]);
    q2 = float2(lut2[(lo2 >> 7) & MASK]);
    q3 = float2(lut2[(lo2 >> 12) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 4u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(s2 >> 1) & MASK]);
    q1 = float2(lut2[(lo3 >> 6) & MASK]);
    q2 = float2(lut2[(lo3 >> 11) & MASK]);
    q3 = float2(lut2[s3 & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 8u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(lo4 >> 5) & MASK]);
    q1 = float2(lut2[(lo4 >> 10) & MASK]);
    q2 = float2(lut2[(lo4 >> 15) & MASK]);
    q3 = float2(lut2[(s4 >> 4) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 12u, q0, q1, q2, q3, acc);
  } else if constexpr (T4_CODEC == 6) {
    // Dl1_3p5b: V=2 L=12 fresh=7 3.5 bpw (8 KiB char2, 7 ushorts/sublane)
    constexpr uint MASK = 4095u;
    const device char2* lut2 = reinterpret_cast<const device char2*>(dl1_lut);
    const device half2* x2_base = reinterpret_cast<const device half2*>(x_blk_base);
    const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_u32) + sub_lane * 7u;
    const uint s0 = uint(blk_u16[0]);
    const uint s1 = uint(blk_u16[1]);
    const uint s2 = uint(blk_u16[2]);
    const uint s3 = uint(blk_u16[3]);
    const uint s4 = uint(blk_u16[4]);
    const uint s5 = uint(blk_u16[5]);
    const uint s6 = uint(blk_u16[6]);
    const uint prev16 = simd_shuffle(s6, prev_lane);
    const uint lo0 = (s0 << 16) | prev16;
    const uint lo1 = (s1 << 16) | s0;
    const uint lo2 = (s2 << 16) | s1;
    const uint lo3 = (s3 << 16) | s2;
    const uint lo4 = (s4 << 16) | s3;
    const uint lo5 = (s5 << 16) | s4;
    const uint lo6 = (s6 << 16) | s5;
    float2 q0, q1, q2, q3;
    q0 = float2(lut2[(lo0 >> 11) & MASK]);
    q1 = float2(lut2[(s0 >> 2) & MASK]);
    q2 = float2(lut2[(lo1 >> 9) & MASK]);
    q3 = float2(lut2[s1 & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 0u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(lo2 >> 7) & MASK]);
    q1 = float2(lut2[(lo2 >> 14) & MASK]);
    q2 = float2(lut2[(lo3 >> 5) & MASK]);
    q3 = float2(lut2[(lo3 >> 12) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 4u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(s3 >> 3) & MASK]);
    q1 = float2(lut2[(lo4 >> 10) & MASK]);
    q2 = float2(lut2[(s4 >> 1) & MASK]);
    q3 = float2(lut2[(lo5 >> 8) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 8u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(lo5 >> 15) & MASK]);
    q1 = float2(lut2[(lo6 >> 6) & MASK]);
    q2 = float2(lut2[(lo6 >> 13) & MASK]);
    q3 = float2(lut2[(s6 >> 4) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 12u, q0, q1, q2, q3, acc);
  } else {
    // Dl1_4p5b (T4_CODEC == 9): V=2 L=12 fresh=9 4.5 bpw (8 KiB char2, 9 ushorts/sublane)
    constexpr uint MASK = 4095u;
    const device char2* lut2 = reinterpret_cast<const device char2*>(dl1_lut);
    const device half2* x2_base = reinterpret_cast<const device half2*>(x_blk_base);
    const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_u32) + sub_lane * 9u;
    const uint s0 = uint(blk_u16[0]);
    const uint s1 = uint(blk_u16[1]);
    const uint s2 = uint(blk_u16[2]);
    const uint s3 = uint(blk_u16[3]);
    const uint s4 = uint(blk_u16[4]);
    const uint s5 = uint(blk_u16[5]);
    const uint s6 = uint(blk_u16[6]);
    const uint s7 = uint(blk_u16[7]);
    const uint s8 = uint(blk_u16[8]);
    const uint prev16 = simd_shuffle(s8, prev_lane);
    const uint lo0 = (s0 << 16) | prev16;
    const uint lo1 = (s1 << 16) | s0;
    const uint lo2 = (s2 << 16) | s1;
    const uint lo3 = (s3 << 16) | s2;
    const uint lo4 = (s4 << 16) | s3;
    const uint lo5 = (s5 << 16) | s4;
    const uint lo6 = (s6 << 16) | s5;
    const uint lo7 = (s7 << 16) | s6;
    const uint lo8 = (s8 << 16) | s7;
    float2 q0, q1, q2, q3;
    q0 = float2(lut2[(lo0 >> 13) & MASK]);
    q1 = float2(lut2[(lo1 >> 6) & MASK]);
    q2 = float2(lut2[(lo1 >> 15) & MASK]);
    q3 = float2(lut2[(lo2 >> 8) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 0u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(s2 >> 1) & MASK]);
    q1 = float2(lut2[(lo3 >> 10) & MASK]);
    q2 = float2(lut2[(s3 >> 3) & MASK]);
    q3 = float2(lut2[(lo4 >> 12) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 4u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(lo5 >> 5) & MASK]);
    q1 = float2(lut2[(lo5 >> 14) & MASK]);
    q2 = float2(lut2[(lo6 >> 7) & MASK]);
    q3 = float2(lut2[s6 & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 8u, q0, q1, q2, q3, acc);
    q0 = float2(lut2[(lo7 >> 9) & MASK]);
    q1 = float2(lut2[(s7 >> 2) & MASK]);
    q2 = float2(lut2[(lo8 >> 11) & MASK]);
    q3 = float2(lut2[(s8 >> 4) & MASK]);
    hrnax_dl1_accum_v2_q<R_CAP>(x2_base, x_vec_off, cnt, 12u, q0, q1, q2, q3, acc);
  }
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
  constexpr uint BLK256_BYTES = hrnax_dl1_blk256_bytes(T4_CODEC);
  constexpr ulong STEP_UNIT = (T4_CODEC == 3) ? ulong(K_DIM / 4) : ulong(K_DIM / 2);
  const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);
  const ulong x_vec_off[1] = {ulong(in0) * STEP_UNIT};
  float acc[1] = {0.0f};

  for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
    const device uint* blk_u32 =
        reinterpret_cast<const device uint*>(w_row + ulong(blk) * ulong(BLK256_BYTES));
    const device half* x_blk_base = x + blk * 256u + sub_lane * 32u;
    hrnax_dl1_accum_block<T4_CODEC, 1>(
        blk_u32, x_blk_base, dl1_lut, x_vec_off, 1u, sub_lane, prev_lane, acc);
  }

  float d = acc[0];
  d += simd_shuffle_xor(d, 1u);
  d += simd_shuffle_xor(d, 2u);
  d += simd_shuffle_xor(d, 4u);
  if (sub_lane == 0u && n < n_dim) {
    out[ulong(out0) * ulong(n_dim) + ulong(n)] = fma(s_val, d, 0.0f);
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
  constexpr uint BLK256_BYTES = hrnax_dl1_blk256_bytes(T4_CODEC);
  constexpr ulong STEP_UNIT = (T4_CODEC == 3) ? ulong(K_DIM / 4) : ulong(K_DIM / 2);
  const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);

  ulong x_vec_off[R_CAP];
  float acc[R_CAP];
  #pragma unroll
  for (uint t = 0u; t < uint(R_CAP); ++t) {
    x_vec_off[t] = (t < cnt) ? (ulong(tg_in[t]) * STEP_UNIT) : 0ul;
    acc[t] = 0.0f;
  }

  for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
    const device uint* blk_u32 =
        reinterpret_cast<const device uint*>(w_row + ulong(blk) * ulong(BLK256_BYTES));
    const device half* x_blk_base = x + blk * 256u + sub_lane * 32u;
    hrnax_dl1_accum_block<T4_CODEC, R_CAP>(
        blk_u32, x_blk_base, dl1_lut, x_vec_off, cnt, sub_lane, prev_lane, acc);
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
