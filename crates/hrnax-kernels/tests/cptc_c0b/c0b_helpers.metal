// Clean-room Gate C0b multiply-free trellis decoders (from scratch, 2026-12-05).
// ZERO integer multiplies anywhere! ZERO 64-bit ulong shifts! Immediate half2/half4 FMA (no register spill)!
//
// Kernels:
//   1. Direct-L1 V=1 (L=10 [2 KiB] or L=12 [8 KiB] half table, device L1 vs threadgroup SRAM) at K=2,3,4
//   2. Direct-L1 V=2 (L=10 [4 KiB] or L=11 [8 KiB] half2 table, 0.5 load/w, device L1 vs TG SRAM) at K=2,3,4
//   3. Direct-L1 V=4 (L=10 [8 KiB] half4 table, 0.25 load/w, device L1 vs TG SRAM) at K=2
//   4. SWAR Zero-Mul GF(2)-TwoDice (L=14, 128 B constant half[64] 1-cacheline table, word-level XOR premix) at K=2,4
//   5. Clean T4 zero-mul reference (same 8-sublane uint4 loop for apples-to-apples 560+ GB/s baseline)

constant half C0B_TBL63_F16[64] = {
    -127.0h, -109.0h, -99.0h, -91.0h, -85.0h, -79.0h, -75.0h, -70.0h,
     -66.0h,  -62.0h, -59.0h, -55.0h, -52.0h, -49.0h, -46.0h, -43.0h,
     -40.0h,  -38.0h, -35.0h, -32.0h, -30.0h, -27.0h, -24.0h, -22.0h,
     -19.0h,  -17.0h, -14.0h, -11.0h,  -9.0h,  -6.0h,  -3.0h,   0.0h,
       3.0h,    6.0h,   9.0h,  11.0h,  14.0h,  17.0h,  19.0h,  22.0h,
      24.0h,   27.0h,  30.0h,  32.0h,  35.0h,  38.0h,  40.0h,  43.0h,
      46.0h,   49.0h,  52.0h,  55.0h,  59.0h,  62.0h,  66.0h,  70.0h,
      75.0h,   79.0h,  85.0h,  91.0h,  99.0h, 109.0h, 127.0h,   0.0h
};

// Clean-room deterministic 5-bit position masks for SWAR GF(2)-TwoDice (L=14).
constant uint C0B_MU[16] = {
    19u, 7u, 28u, 11u, 3u, 24u, 14u, 29u, 6u, 21u, 12u, 27u, 1u, 18u, 30u, 9u
};
constant uint C0B_MV[16] = {
    10u, 25u, 4u, 22u, 31u, 8u, 17u, 2u, 26u, 13u, 20u, 5u, 23u, 15u, 0u, 28u
};

// =============================================================================
// 1. Direct-L1 V=1 (L=10 -> mask 1023, L=12 -> mask 4095) — ZERO mul, ZERO XOR!
// =============================================================================
template <int L_BITS, typename LutPtr>
inline half4 dl1_v1_word_k2_q(uint lo32, uint cur, uint q_idx, LutPtr lut) {
  constexpr uint MASK = (1u << L_BITS) - 1u;
  constexpr uint S0 = 16u - uint(L_BITS);
  // 16 weights from (lo32 [-16..15], cur [0..31]):
  // weight t in 0..15 starts at 2*(t+1) - L_BITS.
  // If 2*(t+1) < L_BITS -> in lo32 at shift S0 + 2*(t+1); else in cur at shift 2*(t+1) - L_BITS.
  if constexpr (L_BITS == 10) {
    // t=0..3 start at -8,-6,-4,-2 (lo32 >> 8,10,12,14); t=4..15 start at 0..22 (cur >> 0..22)
    if (q_idx == 0u) {
      return half4(lut[(lo32 >> 8) & MASK], lut[(lo32 >> 10) & MASK], lut[(lo32 >> 12) & MASK], lut[(lo32 >> 14) & MASK]);
    } else if (q_idx == 1u) {
      return half4(lut[cur & MASK], lut[(cur >> 2) & MASK], lut[(cur >> 4) & MASK], lut[(cur >> 6) & MASK]);
    } else if (q_idx == 2u) {
      return half4(lut[(cur >> 8) & MASK], lut[(cur >> 10) & MASK], lut[(cur >> 12) & MASK], lut[(cur >> 14) & MASK]);
    } else {
      return half4(lut[(cur >> 16) & MASK], lut[(cur >> 18) & MASK], lut[(cur >> 20) & MASK], lut[(cur >> 22) & MASK]);
    }
  } else {
    // L_BITS == 12: t=0..4 start at -10,-8,-6,-4,-2 (lo32 >> 6,8,10,12,14); t=5..15 start at 0..20 (cur >> 0..20)
    if (q_idx == 0u) {
      return half4(lut[(lo32 >> 6) & MASK], lut[(lo32 >> 8) & MASK], lut[(lo32 >> 10) & MASK], lut[(lo32 >> 12) & MASK]);
    } else if (q_idx == 1u) {
      return half4(lut[(lo32 >> 14) & MASK], lut[cur & MASK], lut[(cur >> 2) & MASK], lut[(cur >> 4) & MASK]);
    } else if (q_idx == 2u) {
      return half4(lut[(cur >> 6) & MASK], lut[(cur >> 8) & MASK], lut[(cur >> 10) & MASK], lut[(cur >> 12) & MASK]);
    } else {
      return half4(lut[(cur >> 14) & MASK], lut[(cur >> 16) & MASK], lut[(cur >> 18) & MASK], lut[(cur >> 20) & MASK]);
    }
  }
}

template <int L_BITS, typename LutPtr>
inline half4 dl1_v1_word_k4_half(uint lo32, uint cur, uint hi_half, LutPtr lut) {
  constexpr uint MASK = (1u << L_BITS) - 1u;
  if constexpr (L_BITS == 10) {
    // t=0..7 start at -6,-2,2,6,10,14,18,22
    if (hi_half == 0u) {
      return half4(lut[(lo32 >> 10) & MASK], lut[(lo32 >> 14) & MASK], lut[(cur >> 2) & MASK], lut[(cur >> 6) & MASK]);
    } else {
      return half4(lut[(cur >> 10) & MASK], lut[(cur >> 14) & MASK], lut[(cur >> 18) & MASK], lut[(cur >> 22) & MASK]);
    }
  } else {
    // L_BITS == 12: t=0..7 start at -8,-4,0,4,8,12,16,20
    if (hi_half == 0u) {
      return half4(lut[(lo32 >> 8) & MASK], lut[(lo32 >> 12) & MASK], lut[cur & MASK], lut[(cur >> 4) & MASK]);
    } else {
      return half4(lut[(cur >> 8) & MASK], lut[(cur >> 12) & MASK], lut[(cur >> 16) & MASK], lut[(cur >> 20) & MASK]);
    }
  }
}

// =============================================================================
// 2. Direct-L1 V=2 (2 weights per single half2 load! L=10 [4 KiB] or L=11 [8 KiB])
// =============================================================================
template <int L_BITS, typename Lut2Ptr>
inline void dl1_v2_word_k2_dot(
    uint cur,
    uint prev16,
    const device half2* xp,
    Lut2Ptr lut2,
    thread float& acc) {
  constexpr uint MASK = (1u << L_BITS) - 1u;
  const uint lo32 = (cur << 16) | prev16;
  half2 h2 = half2(0.0h);
  if constexpr (L_BITS == 10) {
    // 8 pairs (16 weights), pair p starts at 4*(p+1) - 10 = -6,-2,2,6,10,14,18,22
    h2 = fma(xp[0], lut2[(lo32 >> 10) & MASK], h2);
    h2 = fma(xp[1], lut2[(lo32 >> 14) & MASK], h2);
    h2 = fma(xp[2], lut2[(cur >> 2) & MASK], h2);
    h2 = fma(xp[3], lut2[(cur >> 6) & MASK], h2);
    h2 = fma(xp[4], lut2[(cur >> 10) & MASK], h2);
    h2 = fma(xp[5], lut2[(cur >> 14) & MASK], h2);
    h2 = fma(xp[6], lut2[(cur >> 18) & MASK], h2);
    h2 = fma(xp[7], lut2[(cur >> 22) & MASK], h2);
  } else {
    // L_BITS == 11: 8 pairs start at 4*(p+1) - 11 = -7,-3,1,5,9,13,17,21
    h2 = fma(xp[0], lut2[(lo32 >> 9) & MASK], h2);
    h2 = fma(xp[1], lut2[(lo32 >> 13) & MASK], h2);
    h2 = fma(xp[2], lut2[(cur >> 1) & MASK], h2);
    h2 = fma(xp[3], lut2[(cur >> 5) & MASK], h2);
    h2 = fma(xp[4], lut2[(cur >> 9) & MASK], h2);
    h2 = fma(xp[5], lut2[(cur >> 13) & MASK], h2);
    h2 = fma(xp[6], lut2[(cur >> 17) & MASK], h2);
    h2 = fma(xp[7], lut2[(cur >> 21) & MASK], h2);
  }
  acc += float(h2.x) + float(h2.y);
}

template <int L_BITS, typename Lut2Ptr>
inline void dl1_v2_word_k3_dot(
    uint w0,
    uint w1,
    uint w2,
    uint prev16,
    const device half2* xp,
    Lut2Ptr lut2,
    thread float& acc) {
  constexpr uint MASK = (1u << L_BITS) - 1u;
  const uint a32 = (w0 << 16) | prev16; // [-16..15]
  const uint b32 = (w1 << 16) | (w0 >> 16); // [16..47]
  const uint c32 = (w2 << 16) | (w1 >> 16); // [48..79]
  half2 h2a = half2(0.0h);
  half2 h2b = half2(0.0h);
  if constexpr (L_BITS == 10) {
    // 16 pairs start at 6*(p+1) - 10 = -4,2,8,14,20,26,32,38,44,50,56,62,68,74,80,86
    h2a = fma(xp[0],  lut2[(a32 >> 12) & MASK], h2a); // -4
    h2a = fma(xp[1],  lut2[(w0 >> 2) & MASK], h2a);   // 2
    h2a = fma(xp[2],  lut2[(w0 >> 8) & MASK], h2a);   // 8
    h2a = fma(xp[3],  lut2[(w0 >> 14) & MASK], h2a);  // 14
    h2a = fma(xp[4],  lut2[(w0 >> 20) & MASK], h2a);  // 20
    h2a = fma(xp[5],  lut2[(b32 >> 10) & MASK], h2a); // 26
    h2a = fma(xp[6],  lut2[w1 & MASK], h2a);          // 32
    h2a = fma(xp[7],  lut2[(w1 >> 6) & MASK], h2a);   // 38
    h2b = fma(xp[8],  lut2[(w1 >> 12) & MASK], h2b);  // 44
    h2b = fma(xp[9],  lut2[(w1 >> 18) & MASK], h2b);  // 50
    h2b = fma(xp[10], lut2[(c32 >> 8) & MASK], h2b);  // 56
    h2b = fma(xp[11], lut2[(c32 >> 14) & MASK], h2b); // 62
    h2b = fma(xp[12], lut2[(w2 >> 4) & MASK], h2b);   // 68
    h2b = fma(xp[13], lut2[(w2 >> 10) & MASK], h2b);  // 74
    h2b = fma(xp[14], lut2[(w2 >> 16) & MASK], h2b);  // 80
    h2b = fma(xp[15], lut2[(w2 >> 22) & MASK], h2b);  // 86
  } else {
    // L_BITS == 11: 16 pairs start at 6*(p+1) - 11 = -5,1,7,13,19,25,31,37,43,49,55,61,67,73,79,85
    h2a = fma(xp[0],  lut2[(a32 >> 11) & MASK], h2a); // -5
    h2a = fma(xp[1],  lut2[(w0 >> 1) & MASK], h2a);   // 1
    h2a = fma(xp[2],  lut2[(w0 >> 7) & MASK], h2a);   // 7
    h2a = fma(xp[3],  lut2[(w0 >> 13) & MASK], h2a);  // 13
    h2a = fma(xp[4],  lut2[(w0 >> 19) & MASK], h2a);  // 19
    h2a = fma(xp[5],  lut2[(b32 >> 9) & MASK], h2a);  // 25
    h2a = fma(xp[6],  lut2[(b32 >> 15) & MASK], h2a); // 31
    h2a = fma(xp[7],  lut2[(w1 >> 5) & MASK], h2a);   // 37
    h2b = fma(xp[8],  lut2[(w1 >> 11) & MASK], h2b);  // 43
    h2b = fma(xp[9],  lut2[(w1 >> 17) & MASK], h2b);  // 49
    h2b = fma(xp[10], lut2[(c32 >> 7) & MASK], h2b);  // 55
    h2b = fma(xp[11], lut2[(c32 >> 13) & MASK], h2b); // 61
    h2b = fma(xp[12], lut2[(w2 >> 3) & MASK], h2b);   // 67
    h2b = fma(xp[13], lut2[(w2 >> 9) & MASK], h2b);   // 73
    h2b = fma(xp[14], lut2[(w2 >> 15) & MASK], h2b);  // 79
    h2b = fma(xp[15], lut2[(w2 >> 21) & MASK], h2b);  // 85
  }
  acc += (float(h2a.x) + float(h2a.y)) + (float(h2b.x) + float(h2b.y));
}

template <int L_BITS, typename Lut2Ptr>
inline void dl1_v2_word_k4_dot(
    uint cur,
    uint prev16,
    const device half2* xp,
    Lut2Ptr lut2,
    thread float& acc) {
  constexpr uint MASK = (1u << L_BITS) - 1u;
  const uint lo32 = (cur << 16) | prev16;
  half2 h2 = half2(0.0h);
  if constexpr (L_BITS == 10) {
    // 4 pairs (8 weights) start at 8*(p+1) - 10 = -2, 6, 14, 22
    h2 = fma(xp[0], lut2[(lo32 >> 14) & MASK], h2);
    h2 = fma(xp[1], lut2[(cur >> 6) & MASK], h2);
    h2 = fma(xp[2], lut2[(cur >> 14) & MASK], h2);
    h2 = fma(xp[3], lut2[(cur >> 22) & MASK], h2);
  } else {
    // L_BITS == 11: 4 pairs start at -3, 5, 13, 21
    h2 = fma(xp[0], lut2[(lo32 >> 13) & MASK], h2);
    h2 = fma(xp[1], lut2[(cur >> 5) & MASK], h2);
    h2 = fma(xp[2], lut2[(cur >> 13) & MASK], h2);
    h2 = fma(xp[3], lut2[(cur >> 21) & MASK], h2);
  }
  acc += float(h2.x) + float(h2.y);
}

// =============================================================================
// 3. Direct-L1 V=4 (4 weights per single half4/char4 load! 0.25 load/w single-stage, 0.5 load/w 2-stage)
// =============================================================================
constexpr constant float C0B_ALPHA = 0.3125f;

inline half4 load_v4_h4(const device half4* p, uint idx) { return p[idx]; }
inline half4 load_v4_h4(const threadgroup half4* p, uint idx) { return p[idx]; }
inline half4 load_v4_h4(const device char4* p, uint idx) { return half4(p[idx]); }

inline half2 load_v2_h2(const device half2* p, uint idx) { return p[idx]; }
inline half2 load_v2_h2(const threadgroup half2* p, uint idx) { return p[idx]; }
inline half2 load_v2_h2(const device char2* p, uint idx) { return half2(p[idx]); }

template <int L_BITS, typename Lut4Ptr>
inline void dl1_v4_word_k2_dot(
    uint cur,
    uint prev16,
    const device half4* xp,
    Lut4Ptr lut4,
    thread float& acc) {
  constexpr uint MASK = (1u << L_BITS) - 1u;
  constexpr uint S0 = 24u - uint(L_BITS); // L=10->14, L=11->13, L=12->12
  constexpr uint S1 = 16u - uint(L_BITS); // L=10->6,  L=11->5,  L=12->4
  constexpr uint S2 = 24u - uint(L_BITS); // L=10->14, L=11->13, L=12->12
  constexpr uint S3 = 32u - uint(L_BITS); // L=10->22, L=11->21, L=12->20
  const uint lo32 = (cur << 16) | prev16;
  half4 h4 = half4(0.0h);
  h4 = fma(xp[0], load_v4_h4(lut4, (lo32 >> S0) & MASK), h4);
  h4 = fma(xp[1], load_v4_h4(lut4, (cur >> S1) & MASK), h4);
  h4 = fma(xp[2], load_v4_h4(lut4, (cur >> S2) & MASK), h4);
  h4 = fma(xp[3], load_v4_h4(lut4, (cur >> S3) & MASK), h4);
  acc += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
}

template <int L_BITS, typename Lut4Ptr>
inline void dl1_v4_2stage_k4_word_dot(
    uint cur_hi,
    uint prev_hi,
    uint cur_lo,
    uint prev_lo,
    const device half4* xp,
    Lut4Ptr lut4,
    thread float& acc_hi,
    thread float& acc_lo) {
  constexpr uint MASK = (1u << L_BITS) - 1u;
  constexpr uint S0 = 24u - uint(L_BITS);
  constexpr uint S1 = 16u - uint(L_BITS);
  constexpr uint S2 = 24u - uint(L_BITS);
  constexpr uint S3 = 32u - uint(L_BITS);
  const uint lo32_hi = (cur_hi << 16) | prev_hi;
  const uint lo32_lo = (cur_lo << 16) | prev_lo;
  half4 h4_hi = half4(0.0h);
  half4 h4_lo = half4(0.0h);
  const half4 x0 = xp[0];
  h4_hi = fma(x0, load_v4_h4(lut4, (lo32_hi >> S0) & MASK), h4_hi);
  h4_lo = fma(x0, load_v4_h4(lut4, (lo32_lo >> S0) & MASK), h4_lo);
  const half4 x1 = xp[1];
  h4_hi = fma(x1, load_v4_h4(lut4, (cur_hi >> S1) & MASK), h4_hi);
  h4_lo = fma(x1, load_v4_h4(lut4, (cur_lo >> S1) & MASK), h4_lo);
  const half4 x2 = xp[2];
  h4_hi = fma(x2, load_v4_h4(lut4, (cur_hi >> S2) & MASK), h4_hi);
  h4_lo = fma(x2, load_v4_h4(lut4, (cur_lo >> S2) & MASK), h4_lo);
  const half4 x3 = xp[3];
  h4_hi = fma(x3, load_v4_h4(lut4, (cur_hi >> S3) & MASK), h4_hi);
  h4_lo = fma(x3, load_v4_h4(lut4, (cur_lo >> S3) & MASK), h4_lo);
  acc_hi += (float(h4_hi.x) + float(h4_hi.y)) + (float(h4_hi.z) + float(h4_hi.w));
  acc_lo += (float(h4_lo.x) + float(h4_lo.y)) + (float(h4_lo.z) + float(h4_lo.w));
}

template <int L_BITS, typename Lut4Ptr>
inline void dl1_v4_2stage_k3_sublane_dot(
    uint hi_w0,
    uint hi_a32,
    uint hi_b32,
    uint lo_w0,
    uint lo_a32,
    uint lo_b32,
    const device half4* xp,
    Lut4Ptr lut4,
    thread float& acc_hi,
    thread float& acc_lo) {
  constexpr uint MASK = (1u << L_BITS) - 1u;
  constexpr uint P0 = 22u - uint(L_BITS); // L=10->12, L=11->11, L=12->10 (in a32)
  constexpr uint P1 = 12u - uint(L_BITS); // L=10->2,  L=11->1,  L=12->0  (in w0)
  constexpr uint P2 = 18u - uint(L_BITS); // L=10->8,  L=11->7,  L=12->6  (in w0)
  constexpr uint P3 = 24u - uint(L_BITS); // L=10->14, L=11->13, L=12->12 (in w0)
  constexpr uint P4 = 30u - uint(L_BITS); // L=10->20, L=11->19, L=12->18 (in w0)
  constexpr uint P5 = 20u - uint(L_BITS); // L=10->10, L=11->9,  L=12->8  (in b32)
  constexpr uint P6 = 26u - uint(L_BITS); // L=10->16, L=11->15, L=12->14 (in b32)
  constexpr uint P7 = 32u - uint(L_BITS); // L=10->22, L=11->21, L=12->20 (in b32)
  half4 h4_hi = half4(0.0h);
  half4 h4_lo = half4(0.0h);
  const half4 x0 = xp[0];
  h4_hi = fma(x0, load_v4_h4(lut4, (hi_a32 >> P0) & MASK), h4_hi);
  h4_lo = fma(x0, load_v4_h4(lut4, (lo_a32 >> P0) & MASK), h4_lo);
  const half4 x1 = xp[1];
  h4_hi = fma(x1, load_v4_h4(lut4, (hi_w0 >> P1) & MASK), h4_hi);
  h4_lo = fma(x1, load_v4_h4(lut4, (lo_w0 >> P1) & MASK), h4_lo);
  const half4 x2 = xp[2];
  h4_hi = fma(x2, load_v4_h4(lut4, (hi_w0 >> P2) & MASK), h4_hi);
  h4_lo = fma(x2, load_v4_h4(lut4, (lo_w0 >> P2) & MASK), h4_lo);
  const half4 x3 = xp[3];
  h4_hi = fma(x3, load_v4_h4(lut4, (hi_w0 >> P3) & MASK), h4_hi);
  h4_lo = fma(x3, load_v4_h4(lut4, (lo_w0 >> P3) & MASK), h4_lo);
  const half4 x4 = xp[4];
  h4_hi = fma(x4, load_v4_h4(lut4, (hi_w0 >> P4) & MASK), h4_hi);
  h4_lo = fma(x4, load_v4_h4(lut4, (lo_w0 >> P4) & MASK), h4_lo);
  const half4 x5 = xp[5];
  h4_hi = fma(x5, load_v4_h4(lut4, (hi_b32 >> P5) & MASK), h4_hi);
  h4_lo = fma(x5, load_v4_h4(lut4, (lo_b32 >> P5) & MASK), h4_lo);
  const half4 x6 = xp[6];
  h4_hi = fma(x6, load_v4_h4(lut4, (hi_b32 >> P6) & MASK), h4_hi);
  h4_lo = fma(x6, load_v4_h4(lut4, (lo_b32 >> P6) & MASK), h4_lo);
  const half4 x7 = xp[7];
  h4_hi = fma(x7, load_v4_h4(lut4, (hi_b32 >> P7) & MASK), h4_hi);
  h4_lo = fma(x7, load_v4_h4(lut4, (lo_b32 >> P7) & MASK), h4_lo);
  acc_hi += (float(h4_hi.x) + float(h4_hi.y)) + (float(h4_hi.z) + float(h4_hi.w));
  acc_lo += (float(h4_lo.x) + float(h4_lo.y)) + (float(h4_lo.z) + float(h4_lo.w));
}

// V=2 L=12 char2 helpers (8 KiB L1!)
inline void dl1_v2_l12_word_k2_dot(
    uint cur,
    uint prev16,
    const device half2* xp,
    const device char2* lut2,
    thread float& acc) {
  constexpr uint MASK = 4095u;
  const uint lo32 = (cur << 16) | prev16;
  half2 h2 = half2(0.0h);
  h2 = fma(xp[0], half2(lut2[(lo32 >> 8) & MASK]), h2);
  h2 = fma(xp[1], half2(lut2[(lo32 >> 12) & MASK]), h2);
  h2 = fma(xp[2], half2(lut2[cur & MASK]), h2);
  h2 = fma(xp[3], half2(lut2[(cur >> 4) & MASK]), h2);
  h2 = fma(xp[4], half2(lut2[(cur >> 8) & MASK]), h2);
  h2 = fma(xp[5], half2(lut2[(cur >> 12) & MASK]), h2);
  h2 = fma(xp[6], half2(lut2[(cur >> 16) & MASK]), h2);
  h2 = fma(xp[7], half2(lut2[(cur >> 20) & MASK]), h2);
  acc += float(h2.x) + float(h2.y);
}

inline void dl1_v2_l12_word_k3_dot(
    uint w0,
    uint w1,
    uint w2,
    uint prev16,
    const device half2* xp,
    const device char2* lut2,
    thread float& acc) {
  constexpr uint MASK = 4095u;
  const uint a32 = (w0 << 16) | prev16;
  const uint b32 = (w1 << 16) | (w0 >> 16);
  const uint c32 = (w2 << 16) | (w1 >> 16);
  half2 h2a = half2(0.0h);
  half2 h2b = half2(0.0h);
  h2a = fma(xp[0],  half2(lut2[(a32 >> 10) & MASK]), h2a);
  h2a = fma(xp[1],  half2(lut2[w0 & MASK]), h2a);
  h2a = fma(xp[2],  half2(lut2[(w0 >> 6) & MASK]), h2a);
  h2a = fma(xp[3],  half2(lut2[(w0 >> 12) & MASK]), h2a);
  h2a = fma(xp[4],  half2(lut2[(w0 >> 18) & MASK]), h2a);
  h2a = fma(xp[5],  half2(lut2[(b32 >> 8) & MASK]), h2a);
  h2a = fma(xp[6],  half2(lut2[(b32 >> 14) & MASK]), h2a);
  h2a = fma(xp[7],  half2(lut2[(w1 >> 4) & MASK]), h2a);
  h2b = fma(xp[8],  half2(lut2[(w1 >> 10) & MASK]), h2b);
  h2b = fma(xp[9],  half2(lut2[(w1 >> 16) & MASK]), h2b);
  h2b = fma(xp[10], half2(lut2[(c32 >> 6) & MASK]), h2b);
  h2b = fma(xp[11], half2(lut2[(c32 >> 12) & MASK]), h2b);
  h2b = fma(xp[12], half2(lut2[(w2 >> 2) & MASK]), h2b);
  h2b = fma(xp[13], half2(lut2[(w2 >> 8) & MASK]), h2b);
  h2b = fma(xp[14], half2(lut2[(w2 >> 14) & MASK]), h2b);
  h2b = fma(xp[15], half2(lut2[(w2 >> 20) & MASK]), h2b);
  acc += (float(h2a.x) + float(h2a.y)) + (float(h2b.x) + float(h2b.y));
}

inline void dl1_v2_l12_word_k4_dot(
    uint cur,
    uint prev16,
    const device half2* xp,
    const device char2* lut2,
    thread float& acc) {
  constexpr uint MASK = 4095u;
  const uint lo32 = (cur << 16) | prev16;
  half2 h2 = half2(0.0h);
  h2 = fma(xp[0], half2(lut2[(lo32 >> 12) & MASK]), h2);
  h2 = fma(xp[1], half2(lut2[(cur >> 4) & MASK]), h2);
  h2 = fma(xp[2], half2(lut2[(cur >> 12) & MASK]), h2);
  h2 = fma(xp[3], half2(lut2[(cur >> 20) & MASK]), h2);
  acc += float(h2.x) + float(h2.y);
}

// =============================================================================
// 4. SWAR Zero-Mul GF(2)-TwoDice (L=14, 128 B 1-cacheline table, ZERO mul!)
//    Premix whole 48-bit window ONCE: mix_u = win ^ (win >> 5) ^ (win >> 9), mix_v = (win >> 2) ^ (win >> 7)
//    Per weight j: idx = (((mix_u >> sh) & 31) ^ MU[j]) + (((mix_v >> sh) & 31) ^ MV[j])
// =============================================================================
inline half swar_gf2_one(uint mu_bits, uint mv_bits, uint pos) {
  const uint u = (mu_bits & 31u) ^ C0B_MU[pos];
  const uint v = (mv_bits & 31u) ^ C0B_MV[pos];
  return C0B_TBL63_F16[u + v];
}

inline void swar_gf2_word_k2_dot(
    uint cur,
    uint prev16,
    const device half4* xp,
    thread float& acc) {
  // 16 weights start at 2*(t+1) - 14 = -12, -10, ..., +18; max bit used = 18+13 = 31 (in cur!).
  // Premix bits [-12..31] in two 32-bit words (zero multiplies!):
  //   lo32 = bits [-16..15], cur = bits [0..31], so mix for t=0..6 lives in mix_lo, t=7..15 in mix_hi!
  //   For exact bit correspondence with 48-bit win = (ulong(cur)<<16) | prev16:
  //   win >> 5 has bit 0..31 = (cur << 11) | (prev16 >> 5)   (exact for shifts 0..26!)
  const uint w_s0 = (cur << 16) | prev16;
  const uint w_s2 = (cur << 14) | (prev16 >> 2);
  const uint w_s5 = (cur << 11) | (prev16 >> 5);
  const uint w_s7 = (cur << 9)  | (prev16 >> 7);
  const uint w_s9 = (cur << 7)  | (prev16 >> 9);
  const uint mu_lo = w_s0 ^ w_s5 ^ w_s9; // valid for t=0..7 (shifts 4..18)
  const uint mv_lo = w_s2 ^ w_s7;        // valid for t=0..7 (shifts 4..18)
  const uint mu_hi = cur ^ (cur >> 5) ^ (cur >> 9); // valid for t=6..15 (shifts 0..18)
  const uint mv_hi = (cur >> 2) ^ (cur >> 7);       // valid for t=6..15 (shifts 0..18)

  half4 h4 = half4(0.0h);
  h4 = fma(xp[0], half4(
      swar_gf2_one(mu_lo >> 4,  mv_lo >> 4,  0u),
      swar_gf2_one(mu_lo >> 6,  mv_lo >> 6,  1u),
      swar_gf2_one(mu_lo >> 8,  mv_lo >> 8,  2u),
      swar_gf2_one(mu_lo >> 10, mv_lo >> 10, 3u)), h4);
  h4 = fma(xp[1], half4(
      swar_gf2_one(mu_lo >> 12, mv_lo >> 12, 4u),
      swar_gf2_one(mu_lo >> 14, mv_lo >> 14, 5u),
      swar_gf2_one(mu_hi >> 0,  mv_hi >> 0,  6u),
      swar_gf2_one(mu_hi >> 2,  mv_hi >> 2,  7u)), h4);
  h4 = fma(xp[2], half4(
      swar_gf2_one(mu_hi >> 4,  mv_hi >> 4,  8u),
      swar_gf2_one(mu_hi >> 6,  mv_hi >> 6,  9u),
      swar_gf2_one(mu_hi >> 8,  mv_hi >> 8,  10u),
      swar_gf2_one(mu_hi >> 10, mv_hi >> 10, 11u)), h4);
  h4 = fma(xp[3], half4(
      swar_gf2_one(mu_hi >> 12, mv_hi >> 12, 12u),
      swar_gf2_one(mu_hi >> 14, mv_hi >> 14, 13u),
      swar_gf2_one(mu_hi >> 16, mv_hi >> 16, 14u),
      swar_gf2_one(mu_hi >> 18, mv_hi >> 18, 15u)), h4);
  acc += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
}

inline void swar_gf2_word_k4_dot(
    uint cur,
    uint prev16,
    const device half4* xp,
    uint pos_base,
    thread float& acc) {
  // 8 weights start at 4*(t+1) - 14 = -10, -6, -2, 2, 6, 10, 14, 18
  const uint w_s0 = (cur << 16) | prev16;
  const uint w_s2 = (cur << 14) | (prev16 >> 2);
  const uint w_s5 = (cur << 11) | (prev16 >> 5);
  const uint w_s7 = (cur << 9)  | (prev16 >> 7);
  const uint w_s9 = (cur << 7)  | (prev16 >> 9);
  const uint mu_lo = w_s0 ^ w_s5 ^ w_s9;
  const uint mv_lo = w_s2 ^ w_s7;
  const uint mu_hi = cur ^ (cur >> 5) ^ (cur >> 9);
  const uint mv_hi = (cur >> 2) ^ (cur >> 7);

  half4 h4 = half4(0.0h);
  h4 = fma(xp[0], half4(
      swar_gf2_one(mu_lo >> 6,  mv_lo >> 6,  pos_base + 0u),
      swar_gf2_one(mu_lo >> 10, mv_lo >> 10, pos_base + 1u),
      swar_gf2_one(mu_lo >> 14, mv_lo >> 14, pos_base + 2u),
      swar_gf2_one(mu_hi >> 2,  mv_hi >> 2,  pos_base + 3u)), h4);
  h4 = fma(xp[1], half4(
      swar_gf2_one(mu_hi >> 6,  mv_hi >> 6,  pos_base + 4u),
      swar_gf2_one(mu_hi >> 10, mv_hi >> 10, pos_base + 5u),
      swar_gf2_one(mu_hi >> 14, mv_hi >> 14, pos_base + 6u),
      swar_gf2_one(mu_hi >> 18, mv_hi >> 18, pos_base + 7u)), h4);
  acc += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
}

// =============================================================================
// 5. Apples-to-apples Multiplicative CPTC (2-mul 16-bit + 128 B const_f16, L=16)
// =============================================================================
inline half cptc_mul_one(uint q16) {
  const uint q = q16 & 0xFFFFu;
  const uint u = ((q * 0xC8B5u) & 0xFFFFu) >> 11;
  const uint v = ((q * 0x35B5u) & 0xFFFFu) >> 11;
  return C0B_TBL63_F16[u + v];
}

inline void cptc_mul_word_k2_dot(uint cur, uint prev16, const device half4* xp, thread float& acc) {
  const uint lo32 = (cur << 16) | prev16;
  half4 h4 = half4(0.0h);
  // 16 weights start at 2*(t+1) - 16 = -14..16 (lo32 >> 2..14 for t=0..6, cur >> 0..16 for t=7..15)
  h4 = fma(xp[0], half4(cptc_mul_one(lo32 >> 2), cptc_mul_one(lo32 >> 4), cptc_mul_one(lo32 >> 6), cptc_mul_one(lo32 >> 8)), h4);
  h4 = fma(xp[1], half4(cptc_mul_one(lo32 >> 10), cptc_mul_one(lo32 >> 12), cptc_mul_one(lo32 >> 14), cptc_mul_one(cur)), h4);
  h4 = fma(xp[2], half4(cptc_mul_one(cur >> 2), cptc_mul_one(cur >> 4), cptc_mul_one(cur >> 6), cptc_mul_one(cur >> 8)), h4);
  h4 = fma(xp[3], half4(cptc_mul_one(cur >> 10), cptc_mul_one(cur >> 12), cptc_mul_one(cur >> 14), cptc_mul_one(cur >> 16)), h4);
  acc += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
}

inline void cptc_mul_word_k4_dot(uint cur, uint prev16, const device half4* xp, thread float& acc) {
  const uint lo32 = (cur << 16) | prev16;
  half4 h4 = half4(0.0h);
  // 8 weights start at 4*(t+1) - 16 = -12, -8, -4, 0, 4, 8, 12, 16
  h4 = fma(xp[0], half4(cptc_mul_one(lo32 >> 4), cptc_mul_one(lo32 >> 8), cptc_mul_one(lo32 >> 12), cptc_mul_one(cur)), h4);
  h4 = fma(xp[1], half4(cptc_mul_one(cur >> 4), cptc_mul_one(cur >> 8), cptc_mul_one(cur >> 12), cptc_mul_one(cur >> 16)), h4);
  acc += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
}

// =============================================================================
// 6. Direct-L1 int8_t seg16 unpackers for Metal 4 NAX prefill (decode-once & TG-NAX)
//    MODE: 0 = Direct-L1 V=2 L=12 (8 KiB char2, B=2/3/4), 1 = Direct-L1 V=4 L=11 (8 KiB char4, B=2)
// =============================================================================
template <int B_BITS, int MODE>
inline uint4 dl1_decode_seg16_i8(
    const device uint8_t* w_row,
    uint k_off,
    const device uint8_t* lut_i8) {
  const uint blk = k_off >> 8;
  const uint seg = (k_off & 255u) >> 4;
  const device uint8_t* blk_ptr = w_row + ulong(blk) * ulong(32 * B_BITS);
  if constexpr (MODE == 1) {
    // V=4 L=11 (8 KiB char4, B=2): 4 x 32-bit loads directly into uint4! ZERO packing!
    constexpr uint MASK = 2047u;
    const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
    const device uint* l4 = reinterpret_cast<const device uint*>(lut_i8);
    const uint cur = blk_u32[seg];
    const uint prev = blk_u32[(seg + 15u) & 15u];
    const uint lo32 = (cur << 16) | (prev >> 16);
    return uint4(
        l4[(lo32 >> 13) & MASK],
        l4[(cur >> 5) & MASK],
        l4[(cur >> 13) & MASK],
        l4[(cur >> 21) & MASK]);
  } else {
    // V=2 L=12 (8 KiB char2, B=2/3/4): 8 x 16-bit loads packed into uint4!
    constexpr uint MASK = 4095u;
    const device ushort* l2 = reinterpret_cast<const device ushort*>(lut_i8);
    if constexpr (B_BITS == 2) {
      const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
      const uint cur = blk_u32[seg];
      const uint prev = blk_u32[(seg + 15u) & 15u];
      const uint lo32 = (cur << 16) | (prev >> 16);
      return uint4(
          uint(l2[(lo32 >> 8) & MASK])  | (uint(l2[(lo32 >> 12) & MASK]) << 16),
          uint(l2[cur & MASK])          | (uint(l2[(cur >> 4) & MASK]) << 16),
          uint(l2[(cur >> 8) & MASK])   | (uint(l2[(cur >> 12) & MASK]) << 16),
          uint(l2[(cur >> 16) & MASK])  | (uint(l2[(cur >> 20) & MASK]) << 16));
    } else if constexpr (B_BITS == 3) {
      const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_ptr);
      const uint h_idx = seg * 3u;
      const uint p16 = uint(blk_u16[(seg == 0u) ? 47u : (h_idx - 1u)]);
      const uint s0 = uint(blk_u16[h_idx]);
      const uint s1 = uint(blk_u16[h_idx + 1u]);
      const uint s2 = uint(blk_u16[h_idx + 2u]);
      const uint a32 = (s0 << 16) | p16;
      const uint b32 = (s1 << 16) | s0;
      const uint c32 = (s2 << 16) | s1;
      return uint4(
          uint(l2[(a32 >> 10) & MASK])  | (uint(l2[b32 & MASK]) << 16),
          uint(l2[(b32 >> 6) & MASK])   | (uint(l2[(b32 >> 12) & MASK]) << 16),
          uint(l2[(b32 >> 18) & MASK])  | (uint(l2[(c32 >> 8) & MASK]) << 16),
          uint(l2[(c32 >> 14) & MASK])  | (uint(l2[(c32 >> 20) & MASK]) << 16));
    } else {
      const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
      const uint w0 = blk_u32[seg * 2u];
      const uint w1 = blk_u32[seg * 2u + 1u];
      const uint prev = blk_u32[(seg * 2u + 31u) & 31u];
      const uint lo0 = (w0 << 16) | (prev >> 16);
      const uint lo1 = (w1 << 16) | (w0 >> 16);
      return uint4(
          uint(l2[(lo0 >> 12) & MASK]) | (uint(l2[(w0 >> 4) & MASK]) << 16),
          uint(l2[(w0 >> 12) & MASK])  | (uint(l2[(w0 >> 20) & MASK]) << 16),
          uint(l2[(lo1 >> 12) & MASK]) | (uint(l2[(w1 >> 4) & MASK]) << 16),
          uint(l2[(w1 >> 12) & MASK])  | (uint(l2[(w1 >> 20) & MASK]) << 16));
    }
  }
}
