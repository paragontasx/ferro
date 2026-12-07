// Clean-room shared MSL helpers for EXL3 (`mul1`, `mcg`) and EXLR8 (`mul1_e4m3`, `mcg_e4m3`).

#include <metal_stdlib>
using namespace metal;

constant float EXL3_INV_SQRT_128 = 0.08838834764831845f;

inline uint exl3_decode_mul1_swar_sum(uint cw) {
  const uint m = cw * 0x83DCD12Du;
  const uint even = m & 0x00FF00FFu;
  const uint odd = (m >> 8) & 0x00FF00FFu;
  const uint pair_sum = even + odd;
  return (pair_sum & 0xFFFFu) + (pair_sum >> 16);
}

inline half exl3_decode_mul1_f16(uint cw) {
  const uint sum = exl3_decode_mul1_swar_sum(cw);
  const half h = as_type<half>(ushort(0x6400u + sum));
  return fma(h, as_type<half>(ushort(0x1EEEu)), as_type<half>(ushort(0xC931u)));
}

// Native packed half2 FMA for two mul1 codewords at once.
inline half2 exl3_decode_mul1_f16x2(uint cw0, uint cw1) {
  const uint s0 = exl3_decode_mul1_swar_sum(cw0);
  const uint s1 = exl3_decode_mul1_swar_sum(cw1);
  const uint packed = (0x6400u + s0) | ((0x6400u + s1) << 16);
  const half2 h2 = as_type<half2>(packed);
  return fma(h2, half2(as_type<half>(ushort(0x1EEEu))), half2(as_type<half>(ushort(0xC931u))));
}

inline half exl3_decode_mcg_f16(uint cw) {
  const uint m = cw * 0xCBAC1FEDu;
  const uint p = 0x3B603B60u ^ (m & 0x8FFF8FFFu);
  const half2 hh = as_type<half2>(p);
  return half(float(hh.x) + float(hh.y));
}

// Fast IEEE FP8 E4M3FN round-to-nearest-even from half (normal fastpath, zero clz).
inline uint8_t exl3_f16_to_e4m3_u8(half v) {
  const ushort bits = as_type<ushort>(v);
  const uint sign = uint(bits >> 8) & 0x80u;
  const uint mag = uint(bits & 0x7FFFu);

  if (mag >= 0x2400u && mag < 0x5F80u) {
    const uint s = mag - 0x2000u;
    const uint r = s + 0x3Fu + ((s >> 7) & 1u);
    const uint q = r >> 7;
    return uint8_t(sign | min(q, 0x7Eu));
  }
  if (mag < 0x2400u) {
    const uint q = uint(rint(float(as_type<half>(ushort(mag))) * 512.0f));
    return uint8_t(sign | q);
  }
  return uint8_t(sign | (mag > 0x7C00u ? 0x7Fu : 0x7Eu));
}

// Fast E4M3FN rounding staying directly in half (zero pack/unpack in decode).
inline half exl3_round_f16_to_e4m3_f16(half v) {
  const ushort bits = as_type<ushort>(v);
  const uint sb = uint(bits & 0x8000u);
  const uint mag = uint(bits & 0x7FFFu);

  if (mag >= 0x2400u && mag < 0x5F80u) {
    const uint r = (mag + 0x3Fu + ((mag >> 7) & 1u)) & 0xFF80u;
    return as_type<half>(ushort(sb | min(r, 0x5F00u)));
  }
  if (mag < 0x2400u) {
    const half mag_h = as_type<half>(ushort(mag));
    const half qh = half(rint(float(mag_h) * 512.0f) * (1.0f / 512.0f));
    return as_type<half>(ushort(sb | as_type<ushort>(qh)));
  }
  return as_type<half>(ushort(sb | (mag > 0x7C00u ? 0x7E00u : 0x5F00u)));
}

template <int CB>
inline half exl3_decode_cw_f16(uint cw) {
  if constexpr (CB == 0) {
    return exl3_decode_mul1_f16(cw);
  } else if constexpr (CB == 1) {
    return exl3_decode_mcg_f16(cw);
  } else if constexpr (CB == 2) {
    return exl3_round_f16_to_e4m3_f16(exl3_decode_mul1_f16(cw));
  } else {
    return exl3_round_f16_to_e4m3_f16(exl3_decode_mcg_f16(cw));
  }
}

template <int CB>
inline half2 exl3_decode_cw_f16x2(uint cw0, uint cw1) {
  if constexpr (CB == 0) {
    return exl3_decode_mul1_f16x2(cw0, cw1);
  } else if constexpr (CB == 1) {
    return half2(exl3_decode_mcg_f16(cw0), exl3_decode_mcg_f16(cw1));
  } else if constexpr (CB == 2) {
    const half2 v = exl3_decode_mul1_f16x2(cw0, cw1);
    return half2(exl3_round_f16_to_e4m3_f16(v.x), exl3_round_f16_to_e4m3_f16(v.y));
  } else {
    return half2(
        exl3_round_f16_to_e4m3_f16(exl3_decode_mcg_f16(cw0)),
        exl3_round_f16_to_e4m3_f16(exl3_decode_mcg_f16(cw1)));
  }
}

template <int CB>
inline uint8_t exl3_decode_cw_e4m3(uint cw) {
  if constexpr (CB == 0 || CB == 2) {
    return exl3_f16_to_e4m3_u8(exl3_decode_mul1_f16(cw));
  } else {
    return exl3_f16_to_e4m3_u8(exl3_decode_mcg_f16(cw));
  }
}

template <int N_WORDS>
inline uint exl3_wrap_word(uint idx) {
  if constexpr ((N_WORDS & (N_WORDS - 1)) == 0) {
    return idx & uint(N_WORDS - 1);
  } else {
    return (idx >= uint(N_WORDS)) ? (idx - uint(N_WORDS)) : idx;
  }
}

// Extracts 8 contiguous 16-bit codewords for lane `q` (0..31), modulo-free and specialized for K=4,8.
template <int K_BPW>
inline void exl3_extract_lane8_cws(
    const device uint* tile_u32,
    uint q,
    thread ushort out_cw[8]) {
  if constexpr (K_BPW == 4) {
    // 1024-bit ring (32 uint32s); 2 L1-cached uint32 loads + pure 32-bit shifts (zero ulong, zero shuffle stall).
    const uint d0 = tile_u32[(q - 1u) & 31u];
    const uint d1 = tile_u32[q];
    const uint top32 = (d0 << 20) | (d1 >> 12);
    out_cw[0] = ushort(top32 >> 16);
    out_cw[1] = ushort(top32 >> 12);
    out_cw[2] = ushort(top32 >> 8);
    out_cw[3] = ushort(top32 >> 4);
    out_cw[4] = ushort(top32);
    out_cw[5] = ushort(d1 >> 8);
    out_cw[6] = ushort(d1 >> 4);
    out_cw[7] = ushort(d1);
  } else if constexpr (K_BPW == 8) {
    // 2048-bit ring (64 uint32s = 32 uint2s); 1 coalesced uint2 load + 1 simd_shuffle + pure 32-bit shifts.
    const uint2 d = ((const device uint2*)tile_u32)[q];
    const uint prev = simd_shuffle(d.y, ushort((q - 1u) & 31u));
    out_cw[0] = ushort((prev << 8) | (d.x >> 24));
    out_cw[1] = ushort(d.x >> 16);
    out_cw[2] = ushort(d.x >> 8);
    out_cw[3] = ushort(d.x);
    out_cw[4] = ushort((d.x << 8) | (d.y >> 24));
    out_cw[5] = ushort(d.y >> 16);
    out_cw[6] = ushort(d.y >> 8);
    out_cw[7] = ushort(d.y);
  } else if constexpr (K_BPW == 3 || K_BPW == 5 || K_BPW == 6 || K_BPW == 7) {
    constexpr uint N_WORDS = uint(8 * K_BPW);
    constexpr uint RING_BITS = 256u * uint(K_BPW);
    const uint raw_start = 8u * q * uint(K_BPW) + uint(K_BPW);
    const uint first_start = (raw_start >= 16u) ? (raw_start - 16u) : (raw_start + RING_BITS - 16u);
    const uint w0 = first_start >> 5;
    const uint bo = first_start & 31u;
    const uint d0 = tile_u32[w0];
    const uint d1 = tile_u32[exl3_wrap_word<int(N_WORDS)>(w0 + 1u)];
    const uint d2 = tile_u32[exl3_wrap_word<int(N_WORDS)>(w0 + 2u)];
    const uint rsh = 32u - bo;
    const uint p0 = (bo == 0u) ? d0 : ((d0 << bo) | (d1 >> rsh));
    const uint p1 = (bo == 0u) ? d1 : ((d1 << bo) | (d2 >> rsh));

    if constexpr (K_BPW == 3) {
      out_cw[0] = ushort(p0 >> 16);
      out_cw[1] = ushort(p0 >> 13);
      out_cw[2] = ushort(p0 >> 10);
      out_cw[3] = ushort(p0 >> 7);
      out_cw[4] = ushort(p0 >> 4);
      out_cw[5] = ushort(p0 >> 1);
      out_cw[6] = ushort((p0 << 2) | (p1 >> 30));
      out_cw[7] = ushort((p0 << 5) | (p1 >> 27));
    } else if constexpr (K_BPW == 5) {
      out_cw[0] = ushort(p0 >> 16);
      out_cw[1] = ushort(p0 >> 11);
      out_cw[2] = ushort(p0 >> 6);
      out_cw[3] = ushort(p0 >> 1);
      out_cw[4] = ushort((p0 << 4) | (p1 >> 28));
      out_cw[5] = ushort((p0 << 9) | (p1 >> 23));
      out_cw[6] = ushort((p0 << 14) | (p1 >> 18));
      out_cw[7] = ushort(p1 >> 13);
    } else if constexpr (K_BPW == 6) {
      out_cw[0] = ushort(p0 >> 16);
      out_cw[1] = ushort(p0 >> 10);
      out_cw[2] = ushort(p0 >> 4);
      out_cw[3] = ushort((p0 << 2) | (p1 >> 30));
      out_cw[4] = ushort((p0 << 8) | (p1 >> 24));
      out_cw[5] = ushort((p0 << 14) | (p1 >> 18));
      out_cw[6] = ushort(p1 >> 12);
      out_cw[7] = ushort(p1 >> 6);
    } else {
      // K_BPW == 7: 65 bits span p0 (0..31), p1 (32..63) and stream bit 64 = (d2 << bo) >> 31.
      out_cw[0] = ushort(p0 >> 16);
      out_cw[1] = ushort(p0 >> 9);
      out_cw[2] = ushort(p0 >> 2);
      out_cw[3] = ushort((p0 << 5) | (p1 >> 27));
      out_cw[4] = ushort((p0 << 12) | (p1 >> 20));
      out_cw[5] = ushort(p1 >> 13);
      out_cw[6] = ushort(p1 >> 6);
      out_cw[7] = ushort((p1 << 1) | ((d2 << bo) >> 31));
    }
  } else {
    constexpr uint N_WORDS = uint(8 * K_BPW);
    constexpr uint RING_BITS = 256u * uint(K_BPW);
    const uint raw_start = 8u * q * uint(K_BPW) + uint(K_BPW);
    const uint first_start = (raw_start >= 16u) ? (raw_start - 16u) : (raw_start + RING_BITS - 16u);
    const uint w0 = first_start >> 5;
    const uint bo = first_start & 31u;
    const uint d0 = tile_u32[w0];
    const uint d1 = tile_u32[exl3_wrap_word<int(N_WORDS)>(w0 + 1u)];
    const uint d2 = tile_u32[exl3_wrap_word<int(N_WORDS)>(w0 + 2u)];

    ulong hi = (ulong(d0) << 32) | ulong(d1);
    ulong mid = ulong(d2) << 32;
    if (bo != 0u) {
      hi = (hi << bo) | (mid >> (64u - bo));
      mid = mid << bo;
    }

    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      const uint off = j * uint(K_BPW);
      uint cw16;
      if (off + 16u <= 64u) {
        cw16 = uint(hi >> (48u - off)) & 0xFFFFu;
      } else if (off < 64u) {
        const uint hi_bits = 64u - off;
        const uint lo_bits = 16u - hi_bits;
        cw16 = (uint(hi & ((1ull << hi_bits) - 1ull)) << lo_bits) | uint(mid >> (64u - lo_bits));
      } else {
        cw16 = uint(mid >> (112u - off)) & 0xFFFFu;
      }
      out_cw[j] = ushort(cw16);
    }
  }
}

// Fast 1-simdgroup in-register 128-point Sylvester Hadamard transform (0 TG memory, 0 barriers).
inline void exl3_h128_sg(thread float4& v, uint lane) {
  const float a0 = v.x + v.y;
  const float a1 = v.x - v.y;
  const float a2 = v.z + v.w;
  const float a3 = v.z - v.w;
  v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);

  #pragma unroll
  for (uint d = 1u; d <= 16u; d <<= 1u) {
    const float4 peer = simd_shuffle_xor(v, ushort(d));
    const bool upper = (lane & d) != 0u;
    v = upper ? (peer - v) : (v + peer);
  }
  v *= EXL3_INV_SQRT_128;
}

template <int K_BPW, int NSG, int CB_MODE, typename InT>
inline void exl3_moe_run_k(
    const device InT* x,
    const device uint* trellis,
    const device half* suh,
    threadgroup float tg_x[NSG][128],
    uint sg,
    uint q,
    uint row,
    uint in_dim,
    uint ot,
    uint to_base,
    uint k_blocks,
    uint cb,
    thread float acc0[8],
    thread float acc1[8]) {
  const uint row_lo_0 = (q & 3u) * 2u;
  const uint row_lo_1 = row_lo_0 + 1u;
  const uint row_hi_0 = row_lo_0 + 8u;
  const uint row_hi_1 = row_lo_0 + 9u;
  constexpr uint N_WORDS = uint(8 * K_BPW);

  for (uint kb = sg; kb < k_blocks; kb += uint(NSG)) {
    const uint k_base = kb * 128u;
    const half4 sv_in = *(const device half4*)(suh + k_base + q * 4u);
    const ulong x_off = ulong(row) * ulong(in_dim) + ulong(k_base) + ulong(q * 4u);
    const device InT* xp = x + x_off;
    float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3])) * float4(sv_in);
    exl3_h128_sg(v, q);
    *(threadgroup float4*)(&tg_x[sg][q * 4u]) = v;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint ti_base = kb * 8u;
    #pragma unroll 1
    for (uint ti_rel = 0u; ti_rel < 8u; ++ti_rel) {
      const uint ti = ti_base + ti_rel;
      const uint x_off16 = ti_rel * 16u;
      const float x0 = tg_x[sg][x_off16 + row_lo_0];
      const float x1 = tg_x[sg][x_off16 + row_lo_1];
      const float x2 = tg_x[sg][x_off16 + row_hi_0];
      const float x3 = tg_x[sg][x_off16 + row_hi_1];

      #pragma unroll
      for (uint t = 0u; t < 8u; ++t) {
        const ulong tile_idx = ulong(ti) * ulong(ot) + ulong(to_base + t);
        const device uint* tile_u32 = trellis + tile_idx * ulong(N_WORDS);
        ushort cws[8];
        exl3_extract_lane8_cws<K_BPW>(tile_u32, q, cws);
        half2 w01, w23, w45, w67;
        if constexpr (CB_MODE >= 0) {
          w01 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[6]), uint(cws[7]));
        } else if (cb == 0u) {
          w01 = exl3_decode_cw_f16x2<0>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<0>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<0>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<0>(uint(cws[6]), uint(cws[7]));
        } else if (cb == 1u) {
          w01 = exl3_decode_cw_f16x2<1>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<1>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<1>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<1>(uint(cws[6]), uint(cws[7]));
        } else if (cb == 2u) {
          w01 = exl3_decode_cw_f16x2<2>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<2>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<2>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<2>(uint(cws[6]), uint(cws[7]));
        } else {
          w01 = exl3_decode_cw_f16x2<3>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<3>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<3>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<3>(uint(cws[6]), uint(cws[7]));
        }
        acc0[t] = fma(x0, float(w01.x), acc0[t]);
        acc0[t] = fma(x1, float(w01.y), acc0[t]);
        acc0[t] = fma(x2, float(w23.x), acc0[t]);
        acc0[t] = fma(x3, float(w23.y), acc0[t]);
        acc1[t] = fma(x0, float(w45.x), acc1[t]);
        acc1[t] = fma(x1, float(w45.y), acc1[t]);
        acc1[t] = fma(x2, float(w67.x), acc1[t]);
        acc1[t] = fma(x3, float(w67.y), acc1[t]);
      }
    }
  }
}

// High-occupancy 8-SIMDgroup fused decode kernel body (each SG owns 1 output tile `to_base + sg`
// with only 2 float accumulators per thread, sharing 4 KiB `tg_x[8][128]`).
template <int K_BPW, int CB_MODE, typename InT>
inline void exl3_run_8sg_tile(
    const device InT* x,
    const device uint* trellis,
    const device half* suh,
    threadgroup float tg_x[8][128],
    uint sg,
    uint q,
    uint row,
    uint in_dim,
    uint ot,
    uint to,
    uint k_blocks,
    uint cb,
    thread float& acc0,
    thread float& acc1) {
  const uint row_lo_0 = (q & 3u) * 2u;
  const uint row_lo_1 = row_lo_0 + 1u;
  const uint row_hi_0 = row_lo_0 + 8u;
  const uint row_hi_1 = row_lo_0 + 9u;
  constexpr uint N_WORDS = uint(8 * K_BPW);

  for (uint kb0 = 0u; kb0 < k_blocks; kb0 += 8u) {
    const uint kb_cnt = min(8u, k_blocks - kb0);
    if (sg < kb_cnt) {
      const uint k_base = (kb0 + sg) * 128u;
      const half4 sv_in = *(const device half4*)(suh + k_base + q * 4u);
      const ulong x_off = ulong(row) * ulong(in_dim) + ulong(k_base) + ulong(q * 4u);
      const device InT* xp = x + x_off;
      float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3])) * float4(sv_in);
      exl3_h128_sg(v, q);
      *(threadgroup float4*)(&tg_x[sg][q * 4u]) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb_rel = 0u; kb_rel < kb_cnt; ++kb_rel) {
      const uint ti_base = (kb0 + kb_rel) * 8u;
      #pragma unroll 1
      for (uint ti_rel = 0u; ti_rel < 8u; ++ti_rel) {
        const uint ti = ti_base + ti_rel;
        const ulong tile_idx = ulong(ti) * ulong(ot) + ulong(to);
        const device uint* tile_u32 = trellis + tile_idx * ulong(N_WORDS);
        ushort cws[8];
        exl3_extract_lane8_cws<K_BPW>(tile_u32, q, cws);
        half2 w01, w23, w45, w67;
        if constexpr (CB_MODE >= 0) {
          w01 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[6]), uint(cws[7]));
        } else if (cb == 0u) {
          w01 = exl3_decode_cw_f16x2<0>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<0>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<0>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<0>(uint(cws[6]), uint(cws[7]));
        } else if (cb == 1u) {
          w01 = exl3_decode_cw_f16x2<1>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<1>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<1>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<1>(uint(cws[6]), uint(cws[7]));
        } else if (cb == 2u) {
          w01 = exl3_decode_cw_f16x2<2>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<2>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<2>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<2>(uint(cws[6]), uint(cws[7]));
        } else {
          w01 = exl3_decode_cw_f16x2<3>(uint(cws[0]), uint(cws[1]));
          w23 = exl3_decode_cw_f16x2<3>(uint(cws[2]), uint(cws[3]));
          w45 = exl3_decode_cw_f16x2<3>(uint(cws[4]), uint(cws[5]));
          w67 = exl3_decode_cw_f16x2<3>(uint(cws[6]), uint(cws[7]));
        }
        const uint x_off16 = ti_rel * 16u;
        const float x0 = tg_x[kb_rel][x_off16 + row_lo_0];
        const float x1 = tg_x[kb_rel][x_off16 + row_lo_1];
        const float x2 = tg_x[kb_rel][x_off16 + row_hi_0];
        const float x3 = tg_x[kb_rel][x_off16 + row_hi_1];
        acc0 = fma(x0, float(w01.x), acc0);
        acc0 = fma(x1, float(w01.y), acc0);
        acc0 = fma(x2, float(w23.x), acc0);
        acc0 = fma(x3, float(w23.y), acc0);
        acc1 = fma(x0, float(w45.x), acc1);
        acc1 = fma(x1, float(w45.y), acc1);
        acc1 = fma(x2, float(w67.x), acc1);
        acc1 = fma(x3, float(w67.y), acc1);
      }
    }
    if (kb0 + 8u < k_blocks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
