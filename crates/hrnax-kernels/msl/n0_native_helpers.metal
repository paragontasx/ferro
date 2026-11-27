// From-scratch Gate N0 helpers: NVFP4 (E2M1 codes, E4M3 scale per 16 k, FP32 g per matrix) and
// MXFP8 (E4M3 codes, E8M0 scale per 32 k) decode by bit placement, no tables.
//
// The header that includes this file defines N0_FMT: 1 = NVFP4, 2 = MXFP8.
//
// Bit placement (exact, IEEE half; half subnormals are kept by the GPU):
// - E2M1 nibble s.e1e0.m -> half bits s<<15 | e1e0m<<9  = code * 2^-14  ("tiny code")
// - E4M3 byte  s.eeee.mmm -> half bits s<<15 | eeeemmm<<7 = value * 2^-8 ("tiny scale")
// The dot path multiplies tiny values in FP32 (products exact) and folds 2^22 (NVFP4) into g,
// or 2^8 (MXFP8) into the E8M0 scale. The tile path (prefill) rebuilds exact half values.
//
// Lane layout for the row kernels (8 lanes per output row, as the T4/T8 row kernels):
// - NVFP4: one step = 256 k per row; lane holds 32 k = 16 code bytes (uint4) + 2 scale bytes.
//          A K % 256 == 128 tail gives each lane 16 k = 8 code bytes (uint2) + 1 scale byte.
// - MXFP8: one step = 128 k per row; lane holds 16 k = 16 code bytes (uint4) + 1 E8M0 byte.
// Word w of codes: nibble/byte j is weight k = j (low nibble = even k).

#pragma clang fp contract(off)

// Four half2 per 32-bit code word: d[j] = (k_j, k_{j+4}) for NVFP4, value = code * 2^-14.
inline void n0_e2m1_word(uint w, thread half2* d) {
  d[0] = as_type<half2>(((w << 9) & 0x0E000E00u) | ((w << 12) & 0x80008000u));
  d[1] = as_type<half2>(((w << 5) & 0x0E000E00u) | ((w << 8) & 0x80008000u));
  d[2] = as_type<half2>(((w << 1) & 0x0E000E00u) | ((w << 4) & 0x80008000u));
  d[3] = as_type<half2>(((w >> 3) & 0x0E000E00u) | (w & 0x80008000u));
}

// Two half2 per 32-bit code word: d[0] = (k0, k2), d[1] = (k1, k3) for MXFP8, value = code * 2^-8.
inline void n0_e4m3_word(uint w, thread half2* d) {
  d[0] = as_type<half2>(((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8));
  d[1] = as_type<half2>(((w >> 1) & 0x3F803F80u) | (w & 0x80008000u));
}

// One E4M3 byte -> half holding value * 2^-8 (exact).
inline half n0_e4m3_tiny_h(uint b) {
  return as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8)));
}

// One E8M0 byte -> float 2^(e - 119) = 2^(e - 127) * 2^8 (folds the tiny-code factor). e <= 246.
inline float n0_e8m0_fold(uint e) {
  return as_type<float>((e + 8u) << 23);
}

#if N0_FMT == 1
// ---------------------------------------------------------------- NVFP4 dot path
#define N0_STEP_K 256u
#define N0_LANE_K 32u
#define N0_HAS_TAIL(K) (((K) % 256) == 128)

struct N0Lane {
  half2 d[16];
  float s0;
  float s1;
};

template <int K_DIM>
inline void n0_load_step(const device uint8_t* w_row, const device uint8_t* s_row, uint st,
                         uint sub_lane, thread N0Lane& L) {
  const uint4 raw = *reinterpret_cast<const device uint4*>(w_row + st * 128u + sub_lane * 16u);
  const ushort sc = *reinterpret_cast<const device ushort*>(s_row + st * 16u + sub_lane * 2u);
  n0_e2m1_word(raw.x, L.d + 0);
  n0_e2m1_word(raw.y, L.d + 4);
  n0_e2m1_word(raw.z, L.d + 8);
  n0_e2m1_word(raw.w, L.d + 12);
  L.s0 = float(n0_e4m3_tiny_h(uint(sc) & 0xFFu));
  L.s1 = float(n0_e4m3_tiny_h(uint(sc) >> 8));
}

template <int K_DIM>
inline void n0_load_tail(const device uint8_t* w_row, const device uint8_t* s_row, uint sub_lane,
                         thread N0Lane& L) {
  constexpr uint FULL = uint(K_DIM / 256);
  const uint2 raw = *reinterpret_cast<const device uint2*>(w_row + FULL * 128u + sub_lane * 8u);
  n0_e2m1_word(raw.x, L.d + 0);
  n0_e2m1_word(raw.y, L.d + 4);
  L.s0 = float(n0_e4m3_tiny_h(uint(s_row[FULL * 16u + sub_lane])));
  L.s1 = 0.0f;
}

inline float4 n0_x4(const device half* p) {
  return float4(*reinterpret_cast<const device half4*>(p));
}
inline float4 n0_x4(const device float* p) {
  return *reinterpret_cast<const device float4*>(p);
}

// 16 weights (two code words, d[0..7]) against 16 activations (4 x 4 elements of XT).
template <bool HI, typename XT>
inline float n0_nv_blk16(const thread half2* d, const device XT* x_blk) {
  if constexpr (HI && metal::is_same_v<XT, half>) {
    // Variant: half inner sum over the block (exact codes in half; lossy products and sum).
    const device half4* xp = reinterpret_cast<const device half4*>(x_blk);
    const half4 x0 = xp[0];
    const half4 x1 = xp[1];
    const half4 x2 = xp[2];
    const half4 x3 = xp[3];
    const half2 k14 = half2(16384.0h);
    half2 h = half2(0.0h);
    h = fma(half2(x0.x, x1.x), d[0] * k14, h);
    h = fma(half2(x0.y, x1.y), d[1] * k14, h);
    h = fma(half2(x0.z, x1.z), d[2] * k14, h);
    h = fma(half2(x0.w, x1.w), d[3] * k14, h);
    h = fma(half2(x2.x, x3.x), d[4] * k14, h);
    h = fma(half2(x2.y, x3.y), d[5] * k14, h);
    h = fma(half2(x2.z, x3.z), d[6] * k14, h);
    h = fma(half2(x2.w, x3.w), d[7] * k14, h);
    return float(h.x) + float(h.y);
  } else {
    const float4 x0 = n0_x4(x_blk + 0u);
    const float4 x1 = n0_x4(x_blk + 4u);
    const float4 x2 = n0_x4(x_blk + 8u);
    const float4 x3 = n0_x4(x_blk + 12u);
    float a = x0.x * float(d[0].x);
    a = fma(x0.y, float(d[1].x), a);
    a = fma(x0.z, float(d[2].x), a);
    a = fma(x0.w, float(d[3].x), a);
    a = fma(x1.x, float(d[0].y), a);
    a = fma(x1.y, float(d[1].y), a);
    a = fma(x1.z, float(d[2].y), a);
    a = fma(x1.w, float(d[3].y), a);
    float b = x2.x * float(d[4].x);
    b = fma(x2.y, float(d[5].x), b);
    b = fma(x2.z, float(d[6].x), b);
    b = fma(x2.w, float(d[7].x), b);
    b = fma(x3.x, float(d[4].y), b);
    b = fma(x3.y, float(d[5].y), b);
    b = fma(x3.z, float(d[6].y), b);
    b = fma(x3.w, float(d[7].y), b);
    return a + b;
  }
}

// One full step of one row: x_lane points at this lane's first activation for the step.
template <bool HI, typename XT>
inline void n0_row_step(const thread N0Lane& L, const device XT* x_lane, thread float& acc) {
  const float b0 = n0_nv_blk16<HI, XT>(L.d + 0, x_lane + 0u);
  const float b1 = n0_nv_blk16<HI, XT>(L.d + 8, x_lane + 16u);
  acc = fma(b0, L.s0, acc);
  acc = fma(b1, L.s1, acc);
}

template <bool HI, typename XT>
inline void n0_row_tail(const thread N0Lane& L, const device XT* x_lane, thread float& acc) {
  const float b0 = n0_nv_blk16<HI, XT>(L.d + 0, x_lane + 0u);
  acc = fma(b0, L.s0, acc);
}

// Output factor: g * 2^22 (FP32 sums) or g * 2^8 (half inner sums, codes already exact).
template <bool HI>
inline float n0_out_factor(float g) {
  return HI ? g * 256.0f : g * 4194304.0f;
}

template <int K_DIM>
constexpr uint n0_w_row_bytes() { return uint(K_DIM / 2); }
template <int K_DIM>
constexpr uint n0_s_row_bytes() { return uint(K_DIM / 16); }

#elif N0_FMT == 2
// ---------------------------------------------------------------- MXFP8 dot path
#define N0_STEP_K 128u
#define N0_LANE_K 16u
#define N0_HAS_TAIL(K) false

struct N0Lane {
  half2 d[8];
  float s0;
};

template <int K_DIM>
inline void n0_load_step(const device uint8_t* w_row, const device uint8_t* s_row, uint st,
                         uint sub_lane, thread N0Lane& L) {
  const uint4 raw = *reinterpret_cast<const device uint4*>(w_row + st * 128u + sub_lane * 16u);
  n0_e4m3_word(raw.x, L.d + 0);
  n0_e4m3_word(raw.y, L.d + 2);
  n0_e4m3_word(raw.z, L.d + 4);
  n0_e4m3_word(raw.w, L.d + 6);
  L.s0 = n0_e8m0_fold(uint(s_row[st * 4u + (sub_lane >> 1)]));
}

template <int K_DIM>
inline void n0_load_tail(const device uint8_t*, const device uint8_t*, uint, thread N0Lane&) {}

inline float4 n0_x4(const device half* p) {
  return float4(*reinterpret_cast<const device half4*>(p));
}
inline float4 n0_x4(const device float* p) {
  return *reinterpret_cast<const device float4*>(p);
}

template <bool HI, typename XT>
inline void n0_row_step(const thread N0Lane& L, const device XT* x_lane, thread float& acc) {
  const float4 x0 = n0_x4(x_lane + 0u);
  const float4 x1 = n0_x4(x_lane + 4u);
  const float4 x2 = n0_x4(x_lane + 8u);
  const float4 x3 = n0_x4(x_lane + 12u);
  float a = x0.x * float(L.d[0].x);
  a = fma(x0.z, float(L.d[0].y), a);
  a = fma(x0.y, float(L.d[1].x), a);
  a = fma(x0.w, float(L.d[1].y), a);
  a = fma(x1.x, float(L.d[2].x), a);
  a = fma(x1.z, float(L.d[2].y), a);
  a = fma(x1.y, float(L.d[3].x), a);
  a = fma(x1.w, float(L.d[3].y), a);
  float b = x2.x * float(L.d[4].x);
  b = fma(x2.z, float(L.d[4].y), b);
  b = fma(x2.y, float(L.d[5].x), b);
  b = fma(x2.w, float(L.d[5].y), b);
  b = fma(x3.x, float(L.d[6].x), b);
  b = fma(x3.z, float(L.d[6].y), b);
  b = fma(x3.y, float(L.d[7].x), b);
  b = fma(x3.w, float(L.d[7].y), b);
  acc = fma(a + b, L.s0, acc);
}

template <bool HI, typename XT>
inline void n0_row_tail(const thread N0Lane&, const device XT*, thread float&) {}

template <bool HI>
inline float n0_out_factor(float) {
  return 1.0f;
}

template <int K_DIM>
constexpr uint n0_w_row_bytes() { return uint(K_DIM); }
template <int K_DIM>
constexpr uint n0_s_row_bytes() { return uint(K_DIM / 32); }
#endif

// ---------------------------------------------------------------- shared row drivers
#if N0_FMT != 0

// Full-row dot of one activation row (in0) against one weight row; reduced over the 8 lanes.
template <int K_DIM, bool HI, typename XT>
inline float n0_dot_one(const device XT* x, const device uint8_t* w_row,
                        const device uint8_t* s_row, uint in0, uint sub_lane) {
  constexpr uint STEPS = uint(K_DIM) / N0_STEP_K;
  const device XT* x_lane = x + ulong(in0) * ulong(K_DIM) + sub_lane * N0_LANE_K;
  float acc = 0.0f;
  N0Lane L;
  for (uint st = 0u; st < STEPS; ++st) {
    n0_load_step<K_DIM>(w_row, s_row, st, sub_lane, L);
    n0_row_step<HI, XT>(L, x_lane + st * N0_STEP_K, acc);
  }
  if constexpr (N0_HAS_TAIL(K_DIM)) {
    n0_load_tail<K_DIM>(w_row, s_row, sub_lane, L);
    n0_row_tail<HI, XT>(L, x + ulong(in0) * ulong(K_DIM) + STEPS * N0_STEP_K + sub_lane * 16u, acc);
  }
  acc += simd_shuffle_xor(acc, 1u);
  acc += simd_shuffle_xor(acc, 2u);
  acc += simd_shuffle_xor(acc, 4u);
  return acc;
}

// R_CAP rows sharing one weight row: decode once per step, then the same per-row step as n0_dot_one.
template <int K_DIM, int R_CAP, bool HI, typename XT>
inline void n0_bucket_run(const device XT* x, const device uint8_t* w_row,
                          const device uint8_t* s_row, const threadgroup uint* tg_in,
                          const threadgroup uint* tg_out, uint cnt, uint n, uint n_dim,
                          uint sub_lane, float factor, device float* out) {
  constexpr uint STEPS = uint(K_DIM) / N0_STEP_K;
  uint x_off[R_CAP];
  float acc[R_CAP];
  #pragma unroll
  for (uint t = 0u; t < uint(R_CAP); ++t) {
    x_off[t] = ((t < cnt) ? tg_in[t] * uint(K_DIM) : 0u) + sub_lane * N0_LANE_K;
    acc[t] = 0.0f;
  }
  N0Lane L;
  for (uint st = 0u; st < STEPS; ++st) {
    n0_load_step<K_DIM>(w_row, s_row, st, sub_lane, L);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 8 || t < cnt) {
        n0_row_step<HI, XT>(L, x + x_off[t] + st * N0_STEP_K, acc[t]);
      }
    }
  }
  if constexpr (N0_HAS_TAIL(K_DIM)) {
    n0_load_tail<K_DIM>(w_row, s_row, sub_lane, L);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 8 || t < cnt) {
        const uint tail_off = x_off[t] - sub_lane * N0_LANE_K + STEPS * N0_STEP_K + sub_lane * 16u;
        n0_row_tail<HI, XT>(L, x + tail_off, acc[t]);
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
        out[ulong(tg_out[t]) * ulong(n_dim) + ulong(n)] = factor * d;
      }
    }
  }
}

#endif  // N0_FMT != 0

// ---------------------------------------------------------------- tile decode (prefill, probe)
// Decode 32 consecutive weights (k0 a multiple of 32) of one row into exact TW values, returned
// as 4 x uint4 (8 TW values each, k order).
// NVFP4: code * scale (exact in half and in bfloat); g is applied in the epilogue.
// MXFP8: code * 2^(e - e_row) (exact in half when the row's block spread is <= 15, which the
//        packer checks; exact in bfloat); 2^(e_row - 127) is applied per output column.
inline uint4 n0_pack8(half4 lo, half4 hi, half) {
  return uint4(as_type<uint2>(lo), as_type<uint2>(hi));
}
inline uint4 n0_pack8(half4 lo, half4 hi, bfloat) {
  return uint4(as_type<uint2>(bfloat4(float4(lo))), as_type<uint2>(bfloat4(float4(hi))));
}

#if N0_FMT == 1
template <typename TW>
inline void n0_tile_seg32(const device uint8_t* w_row, const device uint8_t* s_row, uint e_row,
                          uint k0, thread uint4* o) {
  const uint4 raw = *reinterpret_cast<const device uint4*>(w_row + k0 / 2u);
  const ushort sc = *reinterpret_cast<const device ushort*>(s_row + k0 / 16u);
  const half2 k14 = half2(16384.0h);
  const half2 sa = half2(n0_e4m3_tiny_h(uint(sc) & 0xFFu) * 256.0h);
  const half2 sb = half2(n0_e4m3_tiny_h(uint(sc) >> 8) * 256.0h);
  const uint words[4] = {raw.x, raw.y, raw.z, raw.w};
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    half2 d[4];
    n0_e2m1_word(words[i], d);
    const half2 s = (i < 2u) ? sa : sb;
    const half2 v0 = (d[0] * k14) * s;
    const half2 v1 = (d[1] * k14) * s;
    const half2 v2 = (d[2] * k14) * s;
    const half2 v3 = (d[3] * k14) * s;
    o[i] = n0_pack8(half4(v0.x, v1.x, v2.x, v3.x), half4(v0.y, v1.y, v2.y, v3.y), TW());
  }
}

// 16 weights (one NVFP4 block) -> 2 x uint4. TINY keeps code * scale * 2^-14 (half subnormals for
// small values; exact: product lsb >= 2^-24) and the caller folds 2^14 into the epilogue; else exact
// code * scale.
template <typename TW, bool TINY>
inline void n0_tile_seg16(const device uint8_t* w_row, const device uint8_t* s_row, uint e_row,
                          uint k0, thread uint4* o) {
  const uint2 raw = *reinterpret_cast<const device uint2*>(w_row + k0 / 2u);
  const half s1 = n0_e4m3_tiny_h(uint(s_row[k0 / 16u])) * 256.0h;
  const half2 s = TINY ? half2(s1) : half2(s1 * 16384.0h);
  const uint words[2] = {raw.x, raw.y};
  #pragma unroll
  for (uint i = 0u; i < 2u; ++i) {
    half2 d[4];
    n0_e2m1_word(words[i], d);
    half2 v0, v1, v2, v3;
    if (TINY) {
      v0 = d[0] * s;
      v1 = d[1] * s;
      v2 = d[2] * s;
      v3 = d[3] * s;
    } else {
      const half2 k14 = half2(16384.0h);
      v0 = (d[0] * k14) * half2(s1);
      v1 = (d[1] * k14) * half2(s1);
      v2 = (d[2] * k14) * half2(s1);
      v3 = (d[3] * k14) * half2(s1);
    }
    o[i] = n0_pack8(half4(v0.x, v1.x, v2.x, v3.x), half4(v0.y, v1.y, v2.y, v3.y), TW());
  }
}
#elif N0_FMT == 2
inline uint4 n0_mx_pack8(uint wa, uint wb, half f, half) {
  half2 a[2];
  half2 b[2];
  n0_e4m3_word(wa, a);
  n0_e4m3_word(wb, b);
  const half2 f2 = half2(f);
  a[0] *= f2;
  a[1] *= f2;
  b[0] *= f2;
  b[1] *= f2;
  return n0_pack8(half4(a[0].x, a[1].x, a[0].y, a[1].y), half4(b[0].x, b[1].x, b[0].y, b[1].y), half());
}
inline uint4 n0_mx_pack8(uint wa, uint wb, float f, bfloat) {
  half2 a[2];
  half2 b[2];
  n0_e4m3_word(wa, a);
  n0_e4m3_word(wb, b);
  const float4 lo = float4(float(a[0].x), float(a[1].x), float(a[0].y), float(a[1].y)) * f;
  const float4 hi = float4(float(b[0].x), float(b[1].x), float(b[0].y), float(b[1].y)) * f;
  return uint4(as_type<uint2>(bfloat4(lo)), as_type<uint2>(bfloat4(hi)));
}

template <typename TW>
inline void n0_tile_seg32(const device uint8_t* w_row, const device uint8_t* s_row, uint e_row,
                          uint k0, thread uint4* o) {
  const uint4 r0 = *reinterpret_cast<const device uint4*>(w_row + k0);
  const uint4 r1 = *reinterpret_cast<const device uint4*>(w_row + k0 + 16u);
  // 2^(e - e_row + 8) undoes the tiny-code 2^-8 and the row base (e <= e_row by construction).
  const int sh = int(s_row[k0 / 32u]) - int(e_row) + 8;
  if constexpr (metal::is_same_v<TW, half>) {
    const half f = as_type<half>(ushort(uint(sh + 15) << 10));
    o[0] = n0_mx_pack8(r0.x, r0.y, f, half());
    o[1] = n0_mx_pack8(r0.z, r0.w, f, half());
    o[2] = n0_mx_pack8(r1.x, r1.y, f, half());
    o[3] = n0_mx_pack8(r1.z, r1.w, f, half());
  } else {
    const float f = as_type<float>(uint(sh + 127) << 23);
    o[0] = n0_mx_pack8(r0.x, r0.y, f, bfloat());
    o[1] = n0_mx_pack8(r0.z, r0.w, f, bfloat());
    o[2] = n0_mx_pack8(r1.x, r1.y, f, bfloat());
    o[3] = n0_mx_pack8(r1.z, r1.w, f, bfloat());
  }
}

template <typename TW, bool TINY>
inline void n0_tile_seg16(const device uint8_t* w_row, const device uint8_t* s_row, uint e_row,
                          uint k0, thread uint4* o) {
  const uint4 r0 = *reinterpret_cast<const device uint4*>(w_row + k0);
  const int sh = int(s_row[k0 / 32u]) - int(e_row) + 8;
  if constexpr (metal::is_same_v<TW, half>) {
    const half f = as_type<half>(ushort(uint(sh + 15) << 10));
    o[0] = n0_mx_pack8(r0.x, r0.y, f, half());
    o[1] = n0_mx_pack8(r0.z, r0.w, f, half());
  } else {
    const float f = as_type<float>(uint(sh + 127) << 23);
    o[0] = n0_mx_pack8(r0.x, r0.y, f, bfloat());
    o[1] = n0_mx_pack8(r0.z, r0.w, f, bfloat());
  }
}
#endif
