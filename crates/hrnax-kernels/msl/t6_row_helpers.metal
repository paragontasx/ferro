// Clean-room per-row T6 (q6 = 4*q_hi(i4) + q_lo(u2) in [-32, 31]) and FP32-accumulated
// T8/T4 unpack & dot helpers for hrnax-v6 dense and contiguous SplitT8T6T4 MoE kernels.
//
// T6 fast IEEE-754 binary16 bit-magic unpack (zero LUTs, zero integer-to-float casts):
//   w_hi: signed 4-bit q_hi in [-8..7] (pack_i4_le, 2 weights/byte); w = raw_hi ^ 0x88888888u -> u4 in [0..15]
//   w_lo: unsigned 2-bit q_lo in [0..3] (pack_u2_le, 4 weights/byte)
//   u6 = (u4 << 2) | q_lo = q6 + 32 in [0..63]
//   as_type<half2>(u6_pair | 0x64006400u) - half2(1056.0h) = exact q6 in [-32.0h, 31.0h]
//
// Strict 0-ULP row invariance across M=1 / R_CAP=2 / 4 / 8: every row accumulates raw words
// in identical float2 order and applies fma(s_val, acc + c[m], 0.0f) once at row finish.

inline void hrnax_unpack_t6_8(
    uint raw_hi,
    uint lo16,
    thread float2& q04,
    thread float2& q15,
    thread float2& q26,
    thread float2& q37) {
  const uint w = raw_hi ^ 0x88888888u;
  const uint lu = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8);
  q04 = float2(as_type<half2>(((w << 2) & 0x003C003Cu) | (lu & 0x00030003u) | 0x64006400u)
               - half2(1056.0h));
  q15 = float2(as_type<half2>(((w >> 2) & 0x003C003Cu) | ((lu >> 2) & 0x00030003u) | 0x64006400u)
               - half2(1056.0h));
  q26 = float2(as_type<half2>(((w >> 6) & 0x003C003Cu) | ((lu >> 4) & 0x00030003u) | 0x64006400u)
               - half2(1056.0h));
  q37 = float2(as_type<half2>(((w >> 10) & 0x003C003Cu) | ((lu >> 6) & 0x00030003u) | 0x64006400u)
               - half2(1056.0h));
}

inline void hrnax_unpack_i4_8_f32(
    uint raw,
    thread float2& q04,
    thread float2& q15,
    thread float2& q26,
    thread float2& q37) {
  const uint w = raw ^ 0x88888888u;
  const uint wh = w >> 8;
  q04 = float2(as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
  q15 = float2(as_type<half2>((w & 0x00F000F0u) | 0x54005400u) - half2(72.0h));
  q26 = float2(as_type<half2>((wh & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
  q37 = float2(as_type<half2>((wh & 0x00F000F0u) | 0x54005400u) - half2(72.0h));
}

inline float2 hrnax_dot8_f32(
    const device half4* xp,
    float2 q04,
    float2 q15,
    float2 q26,
    float2 q37,
    float2 facc) {
  const float4 xl = float4(xp[0]);
  const float4 xh = float4(xp[1]);
  facc = fma(float2(xl.x, xh.x), q04, facc);
  facc = fma(float2(xl.y, xh.y), q15, facc);
  facc = fma(float2(xl.z, xh.z), q26, facc);
  facc = fma(float2(xl.w, xh.w), q37, facc);
  return facc;
}

inline float hrnax_t6_step32_one(uint4 raw_hi, uint2 raw_lo, const device half* x_ptr) {
  const device half4* xp = reinterpret_cast<const device half4*>(x_ptr);
  float2 q0, q1, q2, q3;
  float2 f2 = float2(0.0f);
  hrnax_unpack_t6_8(raw_hi.x, raw_lo.x & 0xFFFFu, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 0, q0, q1, q2, q3, f2);
  hrnax_unpack_t6_8(raw_hi.y, raw_lo.x >> 16, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 2, q0, q1, q2, q3, f2);
  hrnax_unpack_t6_8(raw_hi.z, raw_lo.y & 0xFFFFu, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 4, q0, q1, q2, q3, f2);
  hrnax_unpack_t6_8(raw_hi.w, raw_lo.y >> 16, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 6, q0, q1, q2, q3, f2);
  return f2.x + f2.y;
}

inline float hrnax_t6_step16_one(uint2 raw_hi, uint raw_lo, const device half* x_ptr) {
  const device half4* xp = reinterpret_cast<const device half4*>(x_ptr);
  float2 q0, q1, q2, q3;
  float2 f2 = float2(0.0f);
  hrnax_unpack_t6_8(raw_hi.x, raw_lo & 0xFFFFu, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 0, q0, q1, q2, q3, f2);
  hrnax_unpack_t6_8(raw_hi.y, raw_lo >> 16, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 2, q0, q1, q2, q3, f2);
  return f2.x + f2.y;
}

template <int K_DIM>
inline float hrnax_t6_moe_dot_one(
    const device half* x,
    const device uint8_t* w_hi_row,
    const device uint8_t* w_lo_row,
    uint in0,
    uint sub_lane) {
  constexpr uint FULL_STEPS = uint(K_DIM / 256);
  constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);

  const device half* x_row = x + ulong(in0) * ulong(K_DIM);
  const device uint8_t* whp = w_hi_row + sub_lane * 16u;
  const device uint8_t* wlp = w_lo_row + sub_lane * 8u;
  const device half* xp = x_row + sub_lane * 32u;
  float acc = 0.0f;

  #pragma unroll
  for (uint st = 0u; st < FULL_STEPS; ++st) {
    const uint4 raw_hi = *reinterpret_cast<const device uint4*>(whp + st * 128u);
    const uint2 raw_lo = *reinterpret_cast<const device uint2*>(wlp + st * 64u);
    acc += hrnax_t6_step32_one(raw_hi, raw_lo, xp + st * 256u);
  }
  if constexpr (HAS_TAIL) {
    const uint2 raw_hi = *reinterpret_cast<const device uint2*>(
        w_hi_row + FULL_STEPS * 128u + sub_lane * 8u);
    const uint raw_lo = *reinterpret_cast<const device uint*>(
        w_lo_row + FULL_STEPS * 64u + sub_lane * 4u);
    acc += hrnax_t6_step16_one(raw_hi, raw_lo, x_row + FULL_STEPS * 256u + sub_lane * 16u);
  }

  acc += simd_shuffle_xor(acc, 1u);
  acc += simd_shuffle_xor(acc, 2u);
  acc += simd_shuffle_xor(acc, 4u);
  return acc;
}

template <int K_DIM>
inline void hrnax_t6_moe_bucket_one(
    const device half* x,
    const device float* c,
    const device uint8_t* w_hi_row,
    const device uint8_t* w_lo_row,
    float s_val,
    uint in0,
    uint out0,
    uint n,
    uint n_dim,
    uint sub_lane,
    device float* out) {
  const float acc = hrnax_t6_moe_dot_one<K_DIM>(x, w_hi_row, w_lo_row, in0, sub_lane);
  if (sub_lane == 0u && n < n_dim) {
    out[ulong(out0) * ulong(n_dim) + ulong(n)] = fma(s_val, acc + c[in0], 0.0f);
  }
}

template <int K_DIM, int R_CAP>
inline void hrnax_t6_moe_bucket_run(
    const device half* x,
    const device float* c,
    const device uint8_t* w_hi_row,
    const device uint8_t* w_lo_row,
    float s_val,
    const threadgroup uint* tg_in,
    const threadgroup uint* tg_out,
    uint cnt,
    uint n,
    uint n_dim,
    uint sub_lane,
    device float* out) {
  constexpr uint FULL_STEPS = uint(K_DIM / 256);
  constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);
  constexpr uint K4 = uint(K_DIM / 4);

  uint x4_off[R_CAP];
  float acc[R_CAP];
  #pragma unroll
  for (uint t = 0u; t < uint(R_CAP); ++t) {
    x4_off[t] = (t < cnt) ? (tg_in[t] * K4) : 0u;
    acc[t] = 0.0f;
  }

  const device uint8_t* whp = w_hi_row + sub_lane * 16u;
  const device uint8_t* wlp = w_lo_row + sub_lane * 8u;
  const device half4* x4_full = reinterpret_cast<const device half4*>(x + sub_lane * 32u);
  #pragma unroll 2
  for (uint st = 0u; st < FULL_STEPS; ++st) {
    const uint4 raw_hi = *reinterpret_cast<const device uint4*>(whp + st * 128u);
    const uint2 raw_lo = *reinterpret_cast<const device uint2*>(wlp + st * 64u);
    const device half4* x4_step = x4_full + st * 64u;
    float2 q0, q1, q2, q3;
    float2 f2[R_CAP];
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      f2[t] = float2(0.0f);
    }

    hrnax_unpack_t6_8(raw_hi.x, raw_lo.x & 0xFFFFu, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_step + x4_off[t] + 0u, q0, q1, q2, q3, f2[t]);
      }
    }
    hrnax_unpack_t6_8(raw_hi.y, raw_lo.x >> 16, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_step + x4_off[t] + 2u, q0, q1, q2, q3, f2[t]);
      }
    }
    hrnax_unpack_t6_8(raw_hi.z, raw_lo.y & 0xFFFFu, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_step + x4_off[t] + 4u, q0, q1, q2, q3, f2[t]);
      }
    }
    hrnax_unpack_t6_8(raw_hi.w, raw_lo.y >> 16, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_step + x4_off[t] + 6u, q0, q1, q2, q3, f2[t]);
        acc[t] += f2[t].x + f2[t].y;
      }
    }
  }

  if constexpr (HAS_TAIL) {
    const uint2 raw_hi = *reinterpret_cast<const device uint2*>(
        w_hi_row + FULL_STEPS * 128u + sub_lane * 8u);
    const uint raw_lo = *reinterpret_cast<const device uint*>(
        w_lo_row + FULL_STEPS * 64u + sub_lane * 4u);
    const device half4* x4_tail = reinterpret_cast<const device half4*>(
        x + FULL_STEPS * 256u + sub_lane * 16u);
    float2 q0, q1, q2, q3;
    float2 f2[R_CAP];
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      f2[t] = float2(0.0f);
    }
    hrnax_unpack_t6_8(raw_hi.x, raw_lo & 0xFFFFu, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_tail + x4_off[t] + 0u, q0, q1, q2, q3, f2[t]);
      }
    }
    hrnax_unpack_t6_8(raw_hi.y, raw_lo >> 16, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_tail + x4_off[t] + 2u, q0, q1, q2, q3, f2[t]);
        acc[t] += f2[t].x + f2[t].y;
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
        out[ulong(tg_out[t]) * ulong(n_dim) + ulong(n)] = fma(s_val, d + c[tg_in[t]], 0.0f);
      }
    }
  }
}

// --- FP32-accumulated T8 helpers for SplitT8T6T4 (0-ULP invariant M=1 == M>1, rel_rms <= 1e-6) ---

template <int K_DIM>
inline float hrnax_t8_f32_moe_dot_one(
    const device half* x,
    const device uint8_t* w_row,
    uint in0,
    uint sub_lane) {
  constexpr uint STEPS = uint(K_DIM / 128);
  const device uint8_t* wp = w_row + sub_lane * 16u;
  const device half4* x4 = reinterpret_cast<const device half4*>(
      x + ulong(in0) * ulong(K_DIM) + sub_lane * 16u);
  float acc = 0.0f;
  #pragma unroll 2
  for (uint st = 0u; st < STEPS; ++st) {
    const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
    const device half4* xp = x4 + st * 32u;
    float4 f4 = float4(0.0f);
    f4 = fma(float4(xp[0]), float4(as_type<char4>(raw.x)), f4);
    f4 = fma(float4(xp[1]), float4(as_type<char4>(raw.y)), f4);
    f4 = fma(float4(xp[2]), float4(as_type<char4>(raw.z)), f4);
    f4 = fma(float4(xp[3]), float4(as_type<char4>(raw.w)), f4);
    acc += (f4.x + f4.y) + (f4.z + f4.w);
  }
  acc += simd_shuffle_xor(acc, 1u);
  acc += simd_shuffle_xor(acc, 2u);
  acc += simd_shuffle_xor(acc, 4u);
  return acc;
}

template <int K_DIM>
inline void hrnax_t8_f32_moe_bucket_one(
    const device half* x,
    const device float* c,
    const device uint8_t* w_row,
    float s_val,
    uint in0,
    uint out0,
    uint n,
    uint n_dim,
    uint sub_lane,
    device float* out) {
  const float acc = hrnax_t8_f32_moe_dot_one<K_DIM>(x, w_row, in0, sub_lane);
  if (sub_lane == 0u && n < n_dim) {
    out[ulong(out0) * ulong(n_dim) + ulong(n)] = fma(s_val, acc + c[in0], 0.0f);
  }
}

template <int K_DIM, int R_CAP>
inline void hrnax_t8_f32_moe_bucket_run(
    const device half* x,
    const device float* c,
    const device uint8_t* w_row,
    float s_val,
    const threadgroup uint* tg_in,
    const threadgroup uint* tg_out,
    uint cnt,
    uint n,
    uint n_dim,
    uint sub_lane,
    device float* out) {
  constexpr uint STEPS = uint(K_DIM / 128);
  constexpr uint K4 = uint(K_DIM / 4);
  uint x4_off[R_CAP];
  float acc[R_CAP];
  #pragma unroll
  for (uint t = 0u; t < uint(R_CAP); ++t) {
    x4_off[t] = (t < cnt) ? (tg_in[t] * K4) : 0u;
    acc[t] = 0.0f;
  }
  const device uint8_t* wp = w_row + sub_lane * 16u;
  const device half4* x4_base = reinterpret_cast<const device half4*>(x + sub_lane * 16u);
  #pragma unroll 2
  for (uint st = 0u; st < STEPS; ++st) {
    const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
    const float4 w0 = float4(as_type<char4>(raw.x));
    const float4 w1 = float4(as_type<char4>(raw.y));
    const float4 w2 = float4(as_type<char4>(raw.z));
    const float4 w3 = float4(as_type<char4>(raw.w));
    const device half4* x4_step = x4_base + st * 32u;
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        const device half4* xp = x4_step + x4_off[t];
        float4 f4 = float4(0.0f);
        f4 = fma(float4(xp[0]), w0, f4);
        f4 = fma(float4(xp[1]), w1, f4);
        f4 = fma(float4(xp[2]), w2, f4);
        f4 = fma(float4(xp[3]), w3, f4);
        acc[t] += (f4.x + f4.y) + (f4.z + f4.w);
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
        out[ulong(tg_out[t]) * ulong(n_dim) + ulong(n)] = fma(s_val, d + c[tg_in[t]], 0.0f);
      }
    }
  }
}

// --- FP32-accumulated T4 helpers for SplitT8T6T4 (0-ULP invariant M=1 == M>1, rel_rms <= 1e-6) ---

inline float hrnax_t4_f32_step32_one(uint4 raw, const device half* x_ptr) {
  const device half4* xp = reinterpret_cast<const device half4*>(x_ptr);
  float2 q0, q1, q2, q3;
  float2 f2 = float2(0.0f);
  hrnax_unpack_i4_8_f32(raw.x, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 0, q0, q1, q2, q3, f2);
  hrnax_unpack_i4_8_f32(raw.y, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 2, q0, q1, q2, q3, f2);
  hrnax_unpack_i4_8_f32(raw.z, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 4, q0, q1, q2, q3, f2);
  hrnax_unpack_i4_8_f32(raw.w, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 6, q0, q1, q2, q3, f2);
  return f2.x + f2.y;
}

inline float hrnax_t4_f32_step16_one(uint2 raw, const device half* x_ptr) {
  const device half4* xp = reinterpret_cast<const device half4*>(x_ptr);
  float2 q0, q1, q2, q3;
  float2 f2 = float2(0.0f);
  hrnax_unpack_i4_8_f32(raw.x, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 0, q0, q1, q2, q3, f2);
  hrnax_unpack_i4_8_f32(raw.y, q0, q1, q2, q3);
  f2 = hrnax_dot8_f32(xp + 2, q0, q1, q2, q3, f2);
  return f2.x + f2.y;
}

template <int K_DIM>
inline float hrnax_t4_f32_moe_dot_one(
    const device half* x,
    const device uint8_t* w_row,
    uint in0,
    uint sub_lane) {
  constexpr uint FULL_STEPS = uint(K_DIM / 256);
  constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);
  const device half* x_row = x + ulong(in0) * ulong(K_DIM);
  const device uint8_t* wp = w_row + sub_lane * 16u;
  const device half* xp = x_row + sub_lane * 32u;
  float acc = 0.0f;
  #pragma unroll
  for (uint st = 0u; st < FULL_STEPS; ++st) {
    const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
    acc += hrnax_t4_f32_step32_one(raw, xp + st * 256u);
  }
  if constexpr (HAS_TAIL) {
    const uint2 raw = *reinterpret_cast<const device uint2*>(
        w_row + FULL_STEPS * 128u + sub_lane * 8u);
    acc += hrnax_t4_f32_step16_one(raw, x_row + FULL_STEPS * 256u + sub_lane * 16u);
  }
  acc += simd_shuffle_xor(acc, 1u);
  acc += simd_shuffle_xor(acc, 2u);
  acc += simd_shuffle_xor(acc, 4u);
  return acc;
}

template <int K_DIM>
inline void hrnax_t4_f32_moe_bucket_one(
    const device half* x,
    const device float* c,
    const device uint8_t* w_row,
    float s_val,
    uint in0,
    uint out0,
    uint n,
    uint n_dim,
    uint sub_lane,
    device float* out) {
  const float acc = hrnax_t4_f32_moe_dot_one<K_DIM>(x, w_row, in0, sub_lane);
  if (sub_lane == 0u && n < n_dim) {
    out[ulong(out0) * ulong(n_dim) + ulong(n)] = fma(s_val, acc + c[in0], 0.0f);
  }
}

template <int K_DIM, int R_CAP>
inline void hrnax_t4_f32_moe_bucket_run(
    const device half* x,
    const device float* c,
    const device uint8_t* w_row,
    float s_val,
    const threadgroup uint* tg_in,
    const threadgroup uint* tg_out,
    uint cnt,
    uint n,
    uint n_dim,
    uint sub_lane,
    device float* out) {
  constexpr uint FULL_STEPS = uint(K_DIM / 256);
  constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);
  constexpr uint K4 = uint(K_DIM / 4);
  uint x4_off[R_CAP];
  float acc[R_CAP];
  #pragma unroll
  for (uint t = 0u; t < uint(R_CAP); ++t) {
    x4_off[t] = (t < cnt) ? (tg_in[t] * K4) : 0u;
    acc[t] = 0.0f;
  }
  const device uint8_t* wp = w_row + sub_lane * 16u;
  const device half4* x4_full = reinterpret_cast<const device half4*>(x + sub_lane * 32u);
  #pragma unroll 2
  for (uint st = 0u; st < FULL_STEPS; ++st) {
    const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
    const device half4* x4_step = x4_full + st * 64u;
    float2 q0, q1, q2, q3;
    float2 f2[R_CAP];
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      f2[t] = float2(0.0f);
    }
    hrnax_unpack_i4_8_f32(raw.x, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_step + x4_off[t] + 0u, q0, q1, q2, q3, f2[t]);
      }
    }
    hrnax_unpack_i4_8_f32(raw.y, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_step + x4_off[t] + 2u, q0, q1, q2, q3, f2[t]);
      }
    }
    hrnax_unpack_i4_8_f32(raw.z, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_step + x4_off[t] + 4u, q0, q1, q2, q3, f2[t]);
      }
    }
    hrnax_unpack_i4_8_f32(raw.w, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_step + x4_off[t] + 6u, q0, q1, q2, q3, f2[t]);
        acc[t] += f2[t].x + f2[t].y;
      }
    }
  }
  if constexpr (HAS_TAIL) {
    const uint2 raw = *reinterpret_cast<const device uint2*>(
        w_row + FULL_STEPS * 128u + sub_lane * 8u);
    const device half4* x4_tail = reinterpret_cast<const device half4*>(
        x + FULL_STEPS * 256u + sub_lane * 16u);
    float2 q0, q1, q2, q3;
    float2 f2[R_CAP];
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      f2[t] = float2(0.0f);
    }
    hrnax_unpack_i4_8_f32(raw.x, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_tail + x4_off[t] + 0u, q0, q1, q2, q3, f2[t]);
      }
    }
    hrnax_unpack_i4_8_f32(raw.y, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        f2[t] = hrnax_dot8_f32(x4_tail + x4_off[t] + 2u, q0, q1, q2, q3, f2[t]);
        acc[t] += f2[t].x + f2[t].y;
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
        out[ulong(tg_out[t]) * ulong(n_dim) + ulong(n)] = fma(s_val, d + c[tg_in[t]], 0.0f);
      }
    }
  }
}

// --- Dense T6 decode/verify tile (ROWS = 1 / 2 / 4 / 8 / 16, strict 0-ULP row invariance) ---

template <int K_DIM, int ROWS, typename OutT>
inline void hrnax_t6_decode_tile(
    const device half* x,
    const device float* c,
    const device uint8_t* w_hi,
    const device uint8_t* w_lo,
    const device half* s,
    uint m_dim,
    uint n_u,
    uint row_base,
    uint tile_x,
    uint sg,
    uint lane,
    device OutT* out) {
  constexpr uint HI_ROW_BYTES = uint(K_DIM / 2);
  constexpr uint LO_ROW_BYTES = uint(K_DIM / 4);
  constexpr uint FULL_STEPS = uint(K_DIM / 256);
  constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);
  constexpr uint K4 = uint(K_DIM / 4);

  const uint cnt = min(uint(ROWS), m_dim - row_base);
  const uint sub_id = lane >> 3;
  const uint sub_lane = lane & 7u;

  const uint n = tile_x * 16u + sg * 4u + sub_id;
  const uint n_safe = min(n, n_u - 1u);
  const float s_val = (sub_lane == 0u) ? float(s[n_safe]) : 0.0f;

  const device uint8_t* w_hi_row = w_hi + ulong(n_safe) * ulong(HI_ROW_BYTES);
  const device uint8_t* w_lo_row = w_lo + ulong(n_safe) * ulong(LO_ROW_BYTES);
  const device half* x_base = x + ulong(row_base) * ulong(K_DIM);

  if constexpr (ROWS == 1) {
    const float acc = hrnax_t6_moe_dot_one<K_DIM>(x_base, w_hi_row, w_lo_row, 0u, sub_lane);
    if (sub_lane == 0u && n < n_u) {
      out[ulong(row_base) * ulong(n_u) + ulong(n)] =
          OutT(fma(s_val, acc + c[row_base], 0.0f));
    }
    return;
  }

  uint x4_off[ROWS];
  float acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    x4_off[r] = (r < cnt) ? (r * K4) : 0u;
    acc[r] = 0.0f;
  }

  const device uint8_t* whp = w_hi_row + sub_lane * 16u;
  const device uint8_t* wlp = w_lo_row + sub_lane * 8u;
  const device half4* x4_full = reinterpret_cast<const device half4*>(x_base + sub_lane * 32u);
  #pragma unroll 2
  for (uint st = 0u; st < FULL_STEPS; ++st) {
    const uint4 raw_hi = *reinterpret_cast<const device uint4*>(whp + st * 128u);
    const uint2 raw_lo = *reinterpret_cast<const device uint2*>(wlp + st * 64u);
    const device half4* x4_step = x4_full + st * 64u;
    float2 q0, q1, q2, q3;
    float2 f2[ROWS];
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      f2[r] = float2(0.0f);
    }
    hrnax_unpack_t6_8(raw_hi.x, raw_lo.x & 0xFFFFu, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      f2[r] = hrnax_dot8_f32(x4_step + x4_off[r] + 0u, q0, q1, q2, q3, f2[r]);
    }
    hrnax_unpack_t6_8(raw_hi.y, raw_lo.x >> 16, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      f2[r] = hrnax_dot8_f32(x4_step + x4_off[r] + 2u, q0, q1, q2, q3, f2[r]);
    }
    hrnax_unpack_t6_8(raw_hi.z, raw_lo.y & 0xFFFFu, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      f2[r] = hrnax_dot8_f32(x4_step + x4_off[r] + 4u, q0, q1, q2, q3, f2[r]);
    }
    hrnax_unpack_t6_8(raw_hi.w, raw_lo.y >> 16, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      f2[r] = hrnax_dot8_f32(x4_step + x4_off[r] + 6u, q0, q1, q2, q3, f2[r]);
      acc[r] += f2[r].x + f2[r].y;
    }
  }

  if constexpr (HAS_TAIL) {
    const uint2 raw_hi = *reinterpret_cast<const device uint2*>(
        w_hi_row + FULL_STEPS * 128u + sub_lane * 8u);
    const uint raw_lo = *reinterpret_cast<const device uint*>(
        w_lo_row + FULL_STEPS * 64u + sub_lane * 4u);
    const device half4* x4_tail = reinterpret_cast<const device half4*>(
        x_base + FULL_STEPS * 256u + sub_lane * 16u);
    float2 q0, q1, q2, q3;
    float2 f2[ROWS];
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      f2[r] = float2(0.0f);
    }
    hrnax_unpack_t6_8(raw_hi.x, raw_lo & 0xFFFFu, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      f2[r] = hrnax_dot8_f32(x4_tail + x4_off[r] + 0u, q0, q1, q2, q3, f2[r]);
    }
    hrnax_unpack_t6_8(raw_hi.y, raw_lo >> 16, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      f2[r] = hrnax_dot8_f32(x4_tail + x4_off[r] + 2u, q0, q1, q2, q3, f2[r]);
      acc[r] += f2[r].x + f2[r].y;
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
        const uint m = row_base + r;
        out[ulong(m) * ulong(n_u) + ulong(n)] = OutT(fma(s_val, d + c[m], 0.0f));
      }
    }
  }
}
