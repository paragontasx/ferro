// Gate C0 Run-2 ceiling diagnosis probe (from scratch, 2026-12-05).
// Isolates each decode ALU term on K=2048 -> N=8192 (M=1 and M=8) at C2/C3/C4:
//   OPT = 1: half4 FMA (drops float4 casts + 32-bit FMA), keeps exact C0/C1 + ulong shifts
//   OPT = 2: half4 FMA + 32-bit uint shift extraction (zero 64-bit ulong shifts!), exact C0/C1
//   OPT = 3: half4 FMA + 32-bit uint shifts + 1-mul K32 (single 32-bit multiply -> 63-entry half LUT)
//   OPT = 4: half4 FMA + 32-bit uint shifts + 1-mul K32, pure-ALU (no LUT load -> measures LUT cost!)

constant constexpr uint CPTC_K32 = 0x1064005Du;

template <int OPT>
inline half cptc_fast_one(ushort q) {
  if constexpr (OPT <= 2) {
    const ushort p0 = ushort(q * CPTC_C0);
    const ushort p1 = ushort(q * CPTC_C1);
    return CPTC_TBL_F16[(p0 >> 11) + (p1 >> 11)];
  } else if constexpr (OPT == 3) {
    const uint p = uint(q) * CPTC_K32;
    const uint idx = ((p >> 11) & 31u) + (p >> 27);
    return CPTC_TBL_F16[idx];
  } else {
    // Pure ALU floor (no constant LUT load): maps 6-bit index straight to half via bit-magic
    const uint p = uint(q) * CPTC_K32;
    const uint idx = ((p >> 11) & 31u) + (p >> 27);
    return as_type<half>(ushort(0x6400u | idx)) - 1055.0h;
  }
}

// 32-bit shift extraction of 4 weights from (prev_hi16, cur32) at B=4 (4 bpw, zero ulong!)
// cur32 holds fresh bits [0..31]; prev16 holds overlap bits [-16..-1] in bits [0..15].
// For weight 0..3: start bits are -12, -8, -4, 0 -> only weights 0..2 cross prev16/cur32!
// Even simpler: pack lo32 = (cur32 << 16) | prev16 (bits [-16..15]), mid32 = cur32 (bits [0..31])!
// Then:
//   t=0 (bits -12..3):   ushort(lo32 >> 4)
//   t=1 (bits  -8..7):   ushort(lo32 >> 8)
//   t=2 (bits  -4..11):  ushort(lo32 >> 12)
//   t=3 (bits   0..15):  ushort(cur32)       (0 shift!)
//   t=4 (bits   4..19):  ushort(cur32 >> 4)
//   t=5 (bits   8..23):  ushort(cur32 >> 8)
//   t=6 (bits  12..27):  ushort(cur32 >> 12)
//   t=7 (bits  16..31):  ushort(cur32 >> 16)
template <int OPT>
inline void cptc_fast_word_c4(
    uint cur32,
    uint prev16,
    thread half4& w_lo,
    thread half4& w_hi) {
  const uint lo32 = (cur32 << 16) | prev16;
  w_lo = half4(
      cptc_fast_one<OPT>(ushort(lo32 >> 4)),
      cptc_fast_one<OPT>(ushort(lo32 >> 8)),
      cptc_fast_one<OPT>(ushort(lo32 >> 12)),
      cptc_fast_one<OPT>(ushort(cur32)));
  w_hi = half4(
      cptc_fast_one<OPT>(ushort(cur32 >> 4)),
      cptc_fast_one<OPT>(ushort(cur32 >> 8)),
      cptc_fast_one<OPT>(ushort(cur32 >> 12)),
      cptc_fast_one<OPT>(ushort(cur32 >> 16)));
}

// 32-bit shift extraction of 16 weights from (prev16, cur32) at B=2 (2 bpw, zero ulong!)
// lo32 = (cur32 << 16) | prev16 (bits [-16..15]); cur32 (bits [0..31]):
//   t=0..6: lo32 >> (2, 4, 6, 8, 10, 12, 14)
//   t=7:    ushort(cur32)
//   t=8..15: cur32 >> (2, 4, 6, 8, 10, 12, 14, 16)
template <int OPT>
inline void cptc_fast_word_c2(
    uint cur32,
    uint prev16,
    thread half4& w0,
    thread half4& w1,
    thread half4& w2,
    thread half4& w3) {
  const uint lo32 = (cur32 << 16) | prev16;
  w0 = half4(
      cptc_fast_one<OPT>(ushort(lo32 >> 2)),
      cptc_fast_one<OPT>(ushort(lo32 >> 4)),
      cptc_fast_one<OPT>(ushort(lo32 >> 6)),
      cptc_fast_one<OPT>(ushort(lo32 >> 8)));
  w1 = half4(
      cptc_fast_one<OPT>(ushort(lo32 >> 10)),
      cptc_fast_one<OPT>(ushort(lo32 >> 12)),
      cptc_fast_one<OPT>(ushort(lo32 >> 14)),
      cptc_fast_one<OPT>(ushort(cur32)));
  w2 = half4(
      cptc_fast_one<OPT>(ushort(cur32 >> 2)),
      cptc_fast_one<OPT>(ushort(cur32 >> 4)),
      cptc_fast_one<OPT>(ushort(cur32 >> 6)),
      cptc_fast_one<OPT>(ushort(cur32 >> 8)));
  w3 = half4(
      cptc_fast_one<OPT>(ushort(cur32 >> 10)),
      cptc_fast_one<OPT>(ushort(cur32 >> 12)),
      cptc_fast_one<OPT>(ushort(cur32 >> 14)),
      cptc_fast_one<OPT>(ushort(cur32 >> 16)));
}

template <int ROWS>
inline void cptc_acc16_h4(
    const device half4* x4_step,
    uint k4,
    uint cnt,
    half4 w0,
    half4 w1,
    half4 w2,
    half4 w3,
    thread float (&acc)[ROWS]) {
  if constexpr (ROWS == 1) {
    half4 h4 = half4(0.0h);
    h4 = fma(x4_step[0], w0, h4);
    h4 = fma(x4_step[1], w1, h4);
    h4 = fma(x4_step[2], w2, h4);
    h4 = fma(x4_step[3], w3, h4);
    acc[0] += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
  } else {
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      if (r < cnt) {
        const device half4* xp = x4_step + r * k4;
        half4 h4 = half4(0.0h);
        h4 = fma(xp[0], w0, h4);
        h4 = fma(xp[1], w1, h4);
        h4 = fma(xp[2], w2, h4);
        h4 = fma(xp[3], w3, h4);
        acc[r] += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
      }
    }
  }
}
