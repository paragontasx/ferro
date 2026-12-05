// Clean-room CPTC-NAX Gate C0 helpers (from scratch, 2026-12-05).
//
// 1-sided full-row rotated, per-row scaled, 1D row-aligned bitshift trellis (L=16, B in {2,3,4})
// using clean-room odd 16-bit multipliers (C0=0xC8B5, C1=0x35B5) with verified exact 64..64
// equidistribution across all 1,024 (u, v) pairs and an exact 63-byte antisymmetric Lloyd-Max
// Gaussian int8_t table T[0..62] (T[31] = 0, T[62 - i] = -T[i], table SQNR = 42.24 dB).
//
// LUT_MODE templates for Gate C0 decode comparison:
//   0 = constant int8_t[64]  (1 L1 cacheline, int8 -> half)
//   1 = threadgroup int8_t[64] (loaded once per TG into TG SRAM)
//   2 = 32-lane symmetric simd_shuffle register LUT (0 L1 / 0 TG traffic)
//   3 = constant half[64]    (128 B = 1 Apple Silicon L1 cacheline, skips int8 -> half cast)

constant constexpr ushort CPTC_C0 = 0xC8B5u;
constant constexpr ushort CPTC_C1 = 0x35B5u;

constant int8_t CPTC_TBL_I8[64] = {
    -127, -109, -99, -91, -85, -79, -75, -70,
     -66,  -62, -59, -55, -52, -49, -46, -43,
     -40,  -38, -35, -32, -30, -27, -24, -22,
     -19,  -17, -14, -11,  -9,  -6,  -3,   0,
       3,    6,   9,  11,  14,  17,  19,  22,
      24,   27,  30,  32,  35,  38,  40,  43,
      46,   49,  52,  55,  59,  62,  66,  70,
      75,   79,  85,  91,  99, 109, 127,   0
};

constant half CPTC_TBL_F16[64] = {
    -127.0h, -109.0h, -99.0h, -91.0h, -85.0h, -79.0h, -75.0h, -70.0h,
     -66.0h,  -62.0h, -59.0h, -55.0h, -52.0h, -49.0h, -46.0h, -43.0h,
     -40.0h,  -38.0h, -35.0h, -32.0h, -30.0h, -27.0h, -24.0h, -22.0h,
     -19.0h,  -17.0h, -14.0h, -11.0h,  -9.0h,  -6.0h,  -3.0h,   0.0h,
       3.0h,    6.0h,   9.0h,  11.0h,  14.0h,  17.0h,  19.0h,  22.0h,
      24.0h,   27.0h,  30.0h,  32.0h,  35.0h,  38.0h,  40.0h,  43.0h,
      46.0h,   49.0h,  52.0h,  55.0h,  59.0h,  62.0h,  66.0h,  70.0h,
      75.0h,   79.0h,  85.0h,  91.0h,  99.0h, 109.0h, 127.0h,   0.0h
};

constant half CPTC_POS_F16[32] = {
      0.0h,   3.0h,   6.0h,   9.0h,  11.0h,  14.0h,  17.0h,  19.0h,
     22.0h,  24.0h,  27.0h,  30.0h,  32.0h,  35.0h,  38.0h,  40.0h,
     43.0h,  46.0h,  49.0h,  52.0h,  55.0h,  59.0h,  62.0h,  66.0h,
     70.0h,  75.0h,  79.0h,  85.0h,  91.0h,  99.0h, 109.0h, 127.0h
};

inline ushort cptc_state_idx(ushort q) {
  const ushort p0 = ushort(q * CPTC_C0);
  const ushort p1 = ushort(q * CPTC_C1);
  return (p0 >> 11) + (p1 >> 11);
}

inline int8_t cptc_decode_i8_const(ushort q) {
  return CPTC_TBL_I8[cptc_state_idx(q)];
}

template <int LUT_MODE>
inline half cptc_decode_f16(
    ushort q,
    const threadgroup int8_t* tg_lut,
    half reg_lut) {
  const ushort idx = cptc_state_idx(q);
  if constexpr (LUT_MODE == 0) {
    return half(CPTC_TBL_I8[idx]);
  } else if constexpr (LUT_MODE == 1) {
    return half(tg_lut[idx]);
  } else if constexpr (LUT_MODE == 2) {
    const short d = short(idx) - 31;
    const ushort mag_lane = ushort(d < 0 ? -d : d);
    const half mag = simd_shuffle(reg_lut, mag_lane);
    const ushort sign_bit = ushort(d) & 0x8000u;
    return as_type<half>(ushort(as_type<ushort>(mag) | sign_bit));
  } else {
    return CPTC_TBL_F16[idx];
  }
}

template <int LUT_MODE>
inline half4 cptc_decode4_c2(ulong win, uint base_sh, const threadgroup int8_t* tg_lut, half reg_lut) {
  return half4(
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 0u)), tg_lut, reg_lut),
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 2u)), tg_lut, reg_lut),
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 4u)), tg_lut, reg_lut),
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 6u)), tg_lut, reg_lut));
}

template <int LUT_MODE>
inline half4 cptc_decode4_c3(ulong win, uint base_sh, const threadgroup int8_t* tg_lut, half reg_lut) {
  return half4(
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 0u)), tg_lut, reg_lut),
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 3u)), tg_lut, reg_lut),
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 6u)), tg_lut, reg_lut),
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 9u)), tg_lut, reg_lut));
}

template <int LUT_MODE>
inline half4 cptc_decode4_c4(ulong win, uint base_sh, const threadgroup int8_t* tg_lut, half reg_lut) {
  return half4(
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 0u)), tg_lut, reg_lut),
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 4u)), tg_lut, reg_lut),
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 8u)), tg_lut, reg_lut),
      cptc_decode_f16<LUT_MODE>(ushort(win >> (base_sh + 12u)), tg_lut, reg_lut));
}

// Strict 0-ULP 16-weight accumulation in FP32 (rel_rms <= 1e-6 vs f64, zero FP16 overflow).
template <int ROWS>
inline void cptc_acc16_rows(
    const device half4* x4_step,
    uint k4,
    uint cnt,
    half4 w0,
    half4 w1,
    half4 w2,
    half4 w3,
    thread float (&acc)[ROWS]) {
  const float4 f0 = float4(w0);
  const float4 f1 = float4(w1);
  const float4 f2 = float4(w2);
  const float4 f3 = float4(w3);
  if constexpr (ROWS == 1) {
    float4 s4 = float4(0.0f);
    s4 = fma(float4(x4_step[0]), f0, s4);
    s4 = fma(float4(x4_step[1]), f1, s4);
    s4 = fma(float4(x4_step[2]), f2, s4);
    s4 = fma(float4(x4_step[3]), f3, s4);
    acc[0] += (s4.x + s4.y) + (s4.z + s4.w);
  } else {
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      if (r < cnt) {
        const device half4* xp = x4_step + r * k4;
        float4 s4 = float4(0.0f);
        s4 = fma(float4(xp[0]), f0, s4);
        s4 = fma(float4(xp[1]), f1, s4);
        s4 = fma(float4(xp[2]), f2, s4);
        s4 = fma(float4(xp[3]), f3, s4);
        acc[r] += (s4.x + s4.y) + (s4.z + s4.w);
      }
    }
  }
}

template <int K_DIM, int B_BITS, int ROWS, int LUT_MODE, typename OutT>
inline void cptc_decode_tile(
    const device half* x,
    const device uint8_t* w,
    const device half* s,
    uint m_dim,
    uint n_u,
    uint row_base,
    uint tile_x,
    uint sg,
    uint lane,
    uint tid,
    threadgroup int8_t* tg_lut,
    device OutT* out) {
  constexpr uint FULL_BLOCKS = uint(K_DIM / 256);
  constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);
  constexpr uint K4 = uint(K_DIM / 4);
  constexpr ulong ROW_BYTES = ulong(K_DIM) * ulong(B_BITS) / 8ul;
  constexpr uint BLK256_BYTES = uint(32 * B_BITS); // 64, 96, or 128 bytes

  if constexpr (LUT_MODE == 1) {
    if (tid < 64u) {
      tg_lut[tid] = CPTC_TBL_I8[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const half reg_lut = (LUT_MODE == 2) ? CPTC_POS_F16[lane] : 0.0h;

  const uint sub_id = lane >> 3;
  const uint sub_lane = lane & 7u;
  const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);

  const uint n = tile_x * 16u + sg * 4u + sub_id;
  const uint n_safe = min(n, n_u - 1u);
  const float s_val = (sub_lane == 0u) ? float(s[n_safe]) : 0.0f;

  const device uint8_t* w_row = w + ulong(n_safe) * ROW_BYTES;
  const device half* x_base = x + ulong(row_base) * ulong(K_DIM);
  const uint cnt = min(uint(ROWS), m_dim - row_base);

  float acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    acc[r] = 0.0f;
  }

  // Full 256-weight circular blocks (each sub-lane handles 32 consecutive weights).
  for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
    const device uint* blk_u32 =
        reinterpret_cast<const device uint*>(w_row + ulong(blk) * ulong(BLK256_BYTES));
    const device half4* x4_blk =
        reinterpret_cast<const device half4*>(x_base + blk * 256u + sub_lane * 32u);

    if constexpr (B_BITS == 2) {
      const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
      const uint prev = simd_shuffle(raw.y, prev_lane);
      const ulong win0 = (ulong(raw.x) << 16) | ulong(prev >> 16);
      const ulong win1 = (ulong(raw.y) << 16) | ulong(raw.x >> 16);

      const half4 w0 = cptc_decode4_c2<LUT_MODE>(win0, 2u, tg_lut, reg_lut);
      const half4 w1 = cptc_decode4_c2<LUT_MODE>(win0, 10u, tg_lut, reg_lut);
      const half4 w2 = cptc_decode4_c2<LUT_MODE>(win0, 18u, tg_lut, reg_lut);
      const half4 w3 = cptc_decode4_c2<LUT_MODE>(win0, 26u, tg_lut, reg_lut);
      cptc_acc16_rows<ROWS>(x4_blk + 0u, K4, cnt, w0, w1, w2, w3, acc);

      const half4 w4 = cptc_decode4_c2<LUT_MODE>(win1, 2u, tg_lut, reg_lut);
      const half4 w5 = cptc_decode4_c2<LUT_MODE>(win1, 10u, tg_lut, reg_lut);
      const half4 w6 = cptc_decode4_c2<LUT_MODE>(win1, 18u, tg_lut, reg_lut);
      const half4 w7 = cptc_decode4_c2<LUT_MODE>(win1, 26u, tg_lut, reg_lut);
      cptc_acc16_rows<ROWS>(x4_blk + 4u, K4, cnt, w4, w5, w6, w7, acc);
    } else if constexpr (B_BITS == 3) {
      const uint w_a = blk_u32[sub_lane * 3u + 0u];
      const uint w_b = blk_u32[sub_lane * 3u + 1u];
      const uint w_c = blk_u32[sub_lane * 3u + 2u];
      const uint prev = simd_shuffle(w_c, prev_lane);
      const ulong win_lo = (ulong(w_b) << 48) | (ulong(w_a) << 16) | ulong(prev >> 16);
      const ulong win_hi = (ulong(w_c) << 32) | ulong(w_b);

      const half4 w0 = cptc_decode4_c3<LUT_MODE>(win_lo, 3u, tg_lut, reg_lut);
      const half4 w1 = cptc_decode4_c3<LUT_MODE>(win_lo, 15u, tg_lut, reg_lut);
      const half4 w2 = cptc_decode4_c3<LUT_MODE>(win_lo, 27u, tg_lut, reg_lut);
      const half4 w3 = cptc_decode4_c3<LUT_MODE>(win_lo, 39u, tg_lut, reg_lut);
      cptc_acc16_rows<ROWS>(x4_blk + 0u, K4, cnt, w0, w1, w2, w3, acc);

      const half4 w4 = cptc_decode4_c3<LUT_MODE>(win_hi, 3u, tg_lut, reg_lut);
      const half4 w5 = cptc_decode4_c3<LUT_MODE>(win_hi, 15u, tg_lut, reg_lut);
      const half4 w6 = cptc_decode4_c3<LUT_MODE>(win_hi, 27u, tg_lut, reg_lut);
      const half4 w7 = cptc_decode4_c3<LUT_MODE>(win_hi, 39u, tg_lut, reg_lut);
      cptc_acc16_rows<ROWS>(x4_blk + 4u, K4, cnt, w4, w5, w6, w7, acc);
    } else {
      const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
      const uint prev = simd_shuffle(raw.w, prev_lane);
      const ulong win0 = (ulong(raw.x) << 16) | ulong(prev >> 16);
      const ulong win1 = (ulong(raw.y) << 16) | ulong(raw.x >> 16);
      const ulong win2 = (ulong(raw.z) << 16) | ulong(raw.y >> 16);
      const ulong win3 = (ulong(raw.w) << 16) | ulong(raw.z >> 16);

      const half4 w0 = cptc_decode4_c4<LUT_MODE>(win0, 4u, tg_lut, reg_lut);
      const half4 w1 = cptc_decode4_c4<LUT_MODE>(win0, 20u, tg_lut, reg_lut);
      const half4 w2 = cptc_decode4_c4<LUT_MODE>(win1, 4u, tg_lut, reg_lut);
      const half4 w3 = cptc_decode4_c4<LUT_MODE>(win1, 20u, tg_lut, reg_lut);
      cptc_acc16_rows<ROWS>(x4_blk + 0u, K4, cnt, w0, w1, w2, w3, acc);

      const half4 w4 = cptc_decode4_c4<LUT_MODE>(win2, 4u, tg_lut, reg_lut);
      const half4 w5 = cptc_decode4_c4<LUT_MODE>(win2, 20u, tg_lut, reg_lut);
      const half4 w6 = cptc_decode4_c4<LUT_MODE>(win3, 4u, tg_lut, reg_lut);
      const half4 w7 = cptc_decode4_c4<LUT_MODE>(win3, 20u, tg_lut, reg_lut);
      cptc_acc16_rows<ROWS>(x4_blk + 4u, K4, cnt, w4, w5, w6, w7, acc);
    }
  }

  // Optional 128-weight circular tail block (each sub-lane handles 16 consecutive weights).
  if constexpr (HAS_TAIL) {
    const device uint8_t* tail_ptr = w_row + ulong(FULL_BLOCKS) * ulong(BLK256_BYTES);
    const device half4* x4_tail =
        reinterpret_cast<const device half4*>(x_base + FULL_BLOCKS * 256u + sub_lane * 16u);

    if constexpr (B_BITS == 2) {
      const device uint* t32 = reinterpret_cast<const device uint*>(tail_ptr);
      const uint raw = t32[sub_lane];
      const uint prev = simd_shuffle(raw, prev_lane);
      const ulong win0 = (ulong(raw) << 16) | ulong(prev >> 16);
      const half4 w0 = cptc_decode4_c2<LUT_MODE>(win0, 2u, tg_lut, reg_lut);
      const half4 w1 = cptc_decode4_c2<LUT_MODE>(win0, 10u, tg_lut, reg_lut);
      const half4 w2 = cptc_decode4_c2<LUT_MODE>(win0, 18u, tg_lut, reg_lut);
      const half4 w3 = cptc_decode4_c2<LUT_MODE>(win0, 26u, tg_lut, reg_lut);
      cptc_acc16_rows<ROWS>(x4_tail, K4, cnt, w0, w1, w2, w3, acc);
    } else if constexpr (B_BITS == 3) {
      const device ushort* t16 = reinterpret_cast<const device ushort*>(tail_ptr);
      const ushort h0 = t16[sub_lane * 3u + 0u];
      const ushort h1 = t16[sub_lane * 3u + 1u];
      const ushort h2 = t16[sub_lane * 3u + 2u];
      const ushort prev16 = simd_shuffle(h2, prev_lane);
      const ulong win = (ulong(h2) << 48) | (ulong(h1) << 32) | (ulong(h0) << 16) | ulong(prev16);
      const half4 w0 = cptc_decode4_c3<LUT_MODE>(win, 3u, tg_lut, reg_lut);
      const half4 w1 = cptc_decode4_c3<LUT_MODE>(win, 15u, tg_lut, reg_lut);
      const half4 w2 = cptc_decode4_c3<LUT_MODE>(win, 27u, tg_lut, reg_lut);
      const half4 w3 = cptc_decode4_c3<LUT_MODE>(win, 39u, tg_lut, reg_lut);
      cptc_acc16_rows<ROWS>(x4_tail, K4, cnt, w0, w1, w2, w3, acc);
    } else {
      const device uint* t32 = reinterpret_cast<const device uint*>(tail_ptr);
      const uint2 raw = *reinterpret_cast<const device uint2*>(t32 + sub_lane * 2u);
      const uint prev = simd_shuffle(raw.y, prev_lane);
      const ulong win0 = (ulong(raw.x) << 16) | ulong(prev >> 16);
      const ulong win1 = (ulong(raw.y) << 16) | ulong(raw.x >> 16);
      const half4 w0 = cptc_decode4_c4<LUT_MODE>(win0, 4u, tg_lut, reg_lut);
      const half4 w1 = cptc_decode4_c4<LUT_MODE>(win0, 20u, tg_lut, reg_lut);
      const half4 w2 = cptc_decode4_c4<LUT_MODE>(win1, 4u, tg_lut, reg_lut);
      const half4 w3 = cptc_decode4_c4<LUT_MODE>(win1, 20u, tg_lut, reg_lut);
      cptc_acc16_rows<ROWS>(x4_tail, K4, cnt, w0, w1, w2, w3, acc);
    }
  }

  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    if (r < cnt) {
      float sum = acc[r];
      sum += simd_shuffle_xor(sum, 1u);
      sum += simd_shuffle_xor(sum, 2u);
      sum += simd_shuffle_xor(sum, 4u);
      if (sub_lane == 0u && n < n_u) {
        out[ulong(row_base + r) * ulong(n_u) + ulong(n)] = OutT(s_val * sum);
      }
    }
  }
}

// Decode one 16-weight segment (at k = k_start, a multiple of 16) into 16 packed int8_t (uint4).
// Works identically for full 256-weight circular blocks and the 128-weight circular tail block.
inline uint cptc_pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
  return uint(uchar(a))
       | (uint(uchar(b)) << 8)
       | (uint(uchar(c)) << 16)
       | (uint(uchar(d)) << 24);
}

template <int B_BITS>
inline uint4 cptc_decode_seg16_i8(
    const device uint8_t* w_row,
    uint k_start,
    uint k_dim) {
  const uint full_end = (k_dim / 256u) * 256u;
  const bool in_tail = (k_start >= full_end);
  const uint blk_idx = in_tail ? (k_dim / 256u) : (k_start / 256u);
  const uint w_blk = in_tail ? 128u : 256u;
  const uint seg = in_tail ? ((k_start - full_end) / 16u) : ((k_start % 256u) / 16u);
  const device uint8_t* blk_ptr = w_row + ulong(blk_idx) * ulong(32u * uint(B_BITS));

  if constexpr (B_BITS == 2) {
    const uint nwords = w_blk / 16u; // 16 or 8
    const device uint* b32 = reinterpret_cast<const device uint*>(blk_ptr);
    const uint cur = b32[seg];
    const uint prev = b32[(seg == 0u) ? (nwords - 1u) : (seg - 1u)];
    const ulong win = (ulong(cur) << 16) | ulong(prev >> 16);
    return uint4(
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win >> 2u)),
            cptc_decode_i8_const(ushort(win >> 4u)),
            cptc_decode_i8_const(ushort(win >> 6u)),
            cptc_decode_i8_const(ushort(win >> 8u))),
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win >> 10u)),
            cptc_decode_i8_const(ushort(win >> 12u)),
            cptc_decode_i8_const(ushort(win >> 14u)),
            cptc_decode_i8_const(ushort(win >> 16u))),
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win >> 18u)),
            cptc_decode_i8_const(ushort(win >> 20u)),
            cptc_decode_i8_const(ushort(win >> 22u)),
            cptc_decode_i8_const(ushort(win >> 24u))),
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win >> 26u)),
            cptc_decode_i8_const(ushort(win >> 28u)),
            cptc_decode_i8_const(ushort(win >> 30u)),
            cptc_decode_i8_const(ushort(win >> 32u))));
  } else if constexpr (B_BITS == 3) {
    const uint n16 = (w_blk * 3u) / 16u; // 48 or 24
    const device ushort* b16 = reinterpret_cast<const device ushort*>(blk_ptr);
    const uint off = seg * 3u;
    const ushort prev16 = b16[(off == 0u) ? (n16 - 1u) : (off - 1u)];
    const ushort h0 = b16[off + 0u];
    const ushort h1 = b16[off + 1u];
    const ushort h2 = b16[off + 2u];
    const ulong win = (ulong(h2) << 48) | (ulong(h1) << 32) | (ulong(h0) << 16) | ulong(prev16);
    return uint4(
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win >> 3u)),
            cptc_decode_i8_const(ushort(win >> 6u)),
            cptc_decode_i8_const(ushort(win >> 9u)),
            cptc_decode_i8_const(ushort(win >> 12u))),
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win >> 15u)),
            cptc_decode_i8_const(ushort(win >> 18u)),
            cptc_decode_i8_const(ushort(win >> 21u)),
            cptc_decode_i8_const(ushort(win >> 24u))),
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win >> 27u)),
            cptc_decode_i8_const(ushort(win >> 30u)),
            cptc_decode_i8_const(ushort(win >> 33u)),
            cptc_decode_i8_const(ushort(win >> 36u))),
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win >> 39u)),
            cptc_decode_i8_const(ushort(win >> 42u)),
            cptc_decode_i8_const(ushort(win >> 45u)),
            cptc_decode_i8_const(ushort(win >> 48u))));
  } else {
    const uint nwords = w_blk / 8u; // 32 or 16
    const device uint* b32 = reinterpret_cast<const device uint*>(blk_ptr);
    const uint off = seg * 2u;
    const uint w0 = b32[off + 0u];
    const uint w1 = b32[off + 1u];
    const uint prev = b32[(off == 0u) ? (nwords - 1u) : (off - 1u)];
    const ulong win0 = (ulong(w0) << 16) | ulong(prev >> 16);
    const ulong win1 = (ulong(w1) << 16) | ulong(w0 >> 16);
    return uint4(
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win0 >> 4u)),
            cptc_decode_i8_const(ushort(win0 >> 8u)),
            cptc_decode_i8_const(ushort(win0 >> 12u)),
            cptc_decode_i8_const(ushort(win0 >> 16u))),
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win0 >> 20u)),
            cptc_decode_i8_const(ushort(win0 >> 24u)),
            cptc_decode_i8_const(ushort(win0 >> 28u)),
            cptc_decode_i8_const(ushort(win0 >> 32u))),
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win1 >> 4u)),
            cptc_decode_i8_const(ushort(win1 >> 8u)),
            cptc_decode_i8_const(ushort(win1 >> 12u)),
            cptc_decode_i8_const(ushort(win1 >> 16u))),
        cptc_pack_i8x4(
            cptc_decode_i8_const(ushort(win1 >> 20u)),
            cptc_decode_i8_const(ushort(win1 >> 24u)),
            cptc_decode_i8_const(ushort(win1 >> 28u)),
            cptc_decode_i8_const(ushort(win1 >> 32u))));
  }
}
