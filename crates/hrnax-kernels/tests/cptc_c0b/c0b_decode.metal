// Gate C0b unified multiply-free M=1 decode benchmark body (zero spills, zero muls, zero ulong!).
// Templates:
//   K_DIM (multiple of 256), B_BITS (2/3/4),
//   KIND:
//     0 = Direct-L1 V=1 L=10 (2 KiB half, device L1)
//     1 = Direct-L1 V=1 L=10 (2 KiB half, TG SRAM)
//     2 = Direct-L1 V=1 L=12 (8 KiB half, device L1)
//     3 = Direct-L1 V=1 L=12 (8 KiB half, TG SRAM)
//     4 = Direct-L1 V=2 L=10 (4 KiB half2, device L1)
//     5 = Direct-L1 V=2 L=10 (4 KiB half2, TG SRAM)
//     6 = Direct-L1 V=2 L=11 (8 KiB half2, device L1)
//     7 = Direct-L1 V=2 L=11 (8 KiB half2, TG SRAM)
//     8 = Direct-L1 V=4 L=10 (8 KiB half4, device L1, B=2)
//     9 = Direct-L1 V=4 L=10 (8 KiB half4, TG SRAM, B=2)
//    10 = SWAR Zero-Mul GF(2)-TwoDice L=14 (128 B constant L1, B=2/4)
//    11 = Clean T4 reference (uint4 128 B coalesced zero-mul bit-magic, B=4)
//    12 = Direct-L1 V=4 L=11 (8 KiB char4, device L1, B=2)
//    13 = Direct-L1 V=4 L=12 (16 KiB char4, device L1, B=2)
//    14 = 2-Stage Residual V=4 L=10 (8 KiB half4, dev L1, B=3 [1.5+1.5] or B=4 [2+2])
//    15 = 2-Stage Residual V=4 L=11 (8 KiB char4, dev L1, B=3 [1.5+1.5] or B=4 [2+2])
//    16 = 2-Stage Residual V=4 L=12 (16 KiB char4, dev L1, B=3 [1.5+1.5] or B=4 [2+2])
//    17 = Direct-L1 V=2 L=12 (8 KiB char2, dev L1, B=2/3/4)
// Inputs: x (F16 [1, K]), w (U8 [N, K*B/8]), s (F16 [N]), lut (F16 table), lut_i8 (U8 signed int8 table), n_dim (I32)
// Output: out (F32 [1, N])
// Launch: grid = [ceil(N/16)*128, 1, 1], group = [128, 1, 1]

constexpr uint FULL_BLOCKS = uint(K_DIM / 256);
constexpr ulong ROW_BYTES = ulong(K_DIM) * ulong(B_BITS) / 8ul;
constexpr uint BLK256_BYTES = uint(32 * B_BITS);

// Only allocate TG table when KIND is an odd TG variant (1, 3, 5, 7, 9).
constexpr uint TG_ELEMS =
    (KIND == 1) ? 1024u :
    (KIND == 3) ? 4096u :
    (KIND == 5) ? 2048u :
    (KIND == 7 || KIND == 9) ? 4096u : 4u;
threadgroup half tg_tbl[TG_ELEMS];

const uint tid = thread_index_in_threadgroup;
if constexpr (KIND == 1 || KIND == 3 || KIND == 5 || KIND == 7 || KIND == 9) {
  const device uint2* src4 = reinterpret_cast<const device uint2*>(lut);
  threadgroup uint2* dst4 = reinterpret_cast<threadgroup uint2*>(tg_tbl);
  constexpr uint VEC4_CNT = TG_ELEMS / 4u;
  for (uint i = tid; i < VEC4_CNT; i += 128u) {
    dst4[i] = src4[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;
const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);

const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, uint(n_dim) - 1u);
const float s_val = (sub_lane == 0u) ? float(s[n_safe]) : 0.0f;

const device uint8_t* w_row = w + ulong(n_safe) * ROW_BYTES;
float acc = 0.0f;
float acc_lo = 0.0f;

if constexpr (KIND == 11) {
  // Clean T4 zero-mul IEEE-754 bit-magic reference (exact 128 B coalesced uint4 loads).
  const device uint8_t* wp = w_row + sub_lane * 16u;
  const device half* xp = x + sub_lane * 32u;
  for (uint st = 0u; st < FULL_BLOCKS; ++st) {
    const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
    const device half4* x4 = reinterpret_cast<const device half4*>(xp + st * 256u);
    half2 h2 = half2(0.0h);
    const uint ws[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint u = ws[i] ^ 0x88888888u;
      const uint uh = u >> 8;
      const half2 q04 = as_type<half2>((u  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
      const half2 q15 = as_type<half2>((u  & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
      const half2 q26 = as_type<half2>((uh & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
      const half2 q37 = as_type<half2>((uh & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
      const half4 xl = x4[2u * i];
      const half4 xh = x4[2u * i + 1u];
      h2 = fma(half2(xl.x, xh.x), q04, h2);
      h2 = fma(half2(xl.y, xh.y), q15, h2);
      h2 = fma(half2(xl.z, xh.z), q26, h2);
      h2 = fma(half2(xl.w, xh.w), q37, h2);
    }
    acc += float(h2.x) + float(h2.y);
  }
} else {
  for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
    const device uint* blk_u32 =
        reinterpret_cast<const device uint*>(w_row + ulong(blk) * ulong(BLK256_BYTES));
    const device half* x_blk = x + blk * 256u + sub_lane * 32u;

    if constexpr (KIND <= 3) {
      constexpr int LB = (KIND <= 1) ? 10 : 12;
      const device half4* x4 = reinterpret_cast<const device half4*>(x_blk);
      if constexpr (B_BITS == 2) {
        const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
        const uint prev = simd_shuffle(raw.y, prev_lane);
        const uint lo0 = (raw.x << 16) | (prev >> 16);
        const uint lo1 = (raw.y << 16) | (raw.x >> 16);
        half4 h4a = half4(0.0h);
        half4 h4b = half4(0.0h);
        if constexpr (KIND == 0 || KIND == 2) {
          h4a = fma(x4[0], dl1_v1_word_k2_q<LB>(lo0, raw.x, 0u, lut), h4a);
          h4a = fma(x4[1], dl1_v1_word_k2_q<LB>(lo0, raw.x, 1u, lut), h4a);
          h4a = fma(x4[2], dl1_v1_word_k2_q<LB>(lo0, raw.x, 2u, lut), h4a);
          h4a = fma(x4[3], dl1_v1_word_k2_q<LB>(lo0, raw.x, 3u, lut), h4a);
          h4b = fma(x4[4], dl1_v1_word_k2_q<LB>(lo1, raw.y, 0u, lut), h4b);
          h4b = fma(x4[5], dl1_v1_word_k2_q<LB>(lo1, raw.y, 1u, lut), h4b);
          h4b = fma(x4[6], dl1_v1_word_k2_q<LB>(lo1, raw.y, 2u, lut), h4b);
          h4b = fma(x4[7], dl1_v1_word_k2_q<LB>(lo1, raw.y, 3u, lut), h4b);
        } else {
          h4a = fma(x4[0], dl1_v1_word_k2_q<LB>(lo0, raw.x, 0u, tg_tbl), h4a);
          h4a = fma(x4[1], dl1_v1_word_k2_q<LB>(lo0, raw.x, 1u, tg_tbl), h4a);
          h4a = fma(x4[2], dl1_v1_word_k2_q<LB>(lo0, raw.x, 2u, tg_tbl), h4a);
          h4a = fma(x4[3], dl1_v1_word_k2_q<LB>(lo0, raw.x, 3u, tg_tbl), h4a);
          h4b = fma(x4[4], dl1_v1_word_k2_q<LB>(lo1, raw.y, 0u, tg_tbl), h4b);
          h4b = fma(x4[5], dl1_v1_word_k2_q<LB>(lo1, raw.y, 1u, tg_tbl), h4b);
          h4b = fma(x4[6], dl1_v1_word_k2_q<LB>(lo1, raw.y, 2u, tg_tbl), h4b);
          h4b = fma(x4[7], dl1_v1_word_k2_q<LB>(lo1, raw.y, 3u, tg_tbl), h4b);
        }
        acc += (float(h4a.x) + float(h4a.y)) + (float(h4a.z) + float(h4a.w));
        acc += (float(h4b.x) + float(h4b.y)) + (float(h4b.z) + float(h4b.w));
      } else {
        const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
        const uint prev = simd_shuffle(raw.w, prev_lane);
        const uint lo0 = (raw.x << 16) | (prev >> 16);
        const uint lo1 = (raw.y << 16) | (raw.x >> 16);
        const uint lo2 = (raw.z << 16) | (raw.y >> 16);
        const uint lo3 = (raw.w << 16) | (raw.z >> 16);
        half4 h4a = half4(0.0h);
        half4 h4b = half4(0.0h);
        if constexpr (KIND == 0 || KIND == 2) {
          h4a = fma(x4[0], dl1_v1_word_k4_half<LB>(lo0, raw.x, 0u, lut), h4a);
          h4a = fma(x4[1], dl1_v1_word_k4_half<LB>(lo0, raw.x, 1u, lut), h4a);
          h4a = fma(x4[2], dl1_v1_word_k4_half<LB>(lo1, raw.y, 0u, lut), h4a);
          h4a = fma(x4[3], dl1_v1_word_k4_half<LB>(lo1, raw.y, 1u, lut), h4a);
          h4b = fma(x4[4], dl1_v1_word_k4_half<LB>(lo2, raw.z, 0u, lut), h4b);
          h4b = fma(x4[5], dl1_v1_word_k4_half<LB>(lo2, raw.z, 1u, lut), h4b);
          h4b = fma(x4[6], dl1_v1_word_k4_half<LB>(lo3, raw.w, 0u, lut), h4b);
          h4b = fma(x4[7], dl1_v1_word_k4_half<LB>(lo3, raw.w, 1u, lut), h4b);
        } else {
          h4a = fma(x4[0], dl1_v1_word_k4_half<LB>(lo0, raw.x, 0u, tg_tbl), h4a);
          h4a = fma(x4[1], dl1_v1_word_k4_half<LB>(lo0, raw.x, 1u, tg_tbl), h4a);
          h4a = fma(x4[2], dl1_v1_word_k4_half<LB>(lo1, raw.y, 0u, tg_tbl), h4a);
          h4a = fma(x4[3], dl1_v1_word_k4_half<LB>(lo1, raw.y, 1u, tg_tbl), h4a);
          h4b = fma(x4[4], dl1_v1_word_k4_half<LB>(lo2, raw.z, 0u, tg_tbl), h4b);
          h4b = fma(x4[5], dl1_v1_word_k4_half<LB>(lo2, raw.z, 1u, tg_tbl), h4b);
          h4b = fma(x4[6], dl1_v1_word_k4_half<LB>(lo3, raw.w, 0u, tg_tbl), h4b);
          h4b = fma(x4[7], dl1_v1_word_k4_half<LB>(lo3, raw.w, 1u, tg_tbl), h4b);
        }
        acc += (float(h4a.x) + float(h4a.y)) + (float(h4a.z) + float(h4a.w));
        acc += (float(h4b.x) + float(h4b.y)) + (float(h4b.z) + float(h4b.w));
      }
    } else if constexpr (KIND >= 4 && KIND <= 7) {
      constexpr int LB = (KIND <= 5) ? 10 : 11;
      const device half2* x2 = reinterpret_cast<const device half2*>(x_blk);
      if constexpr (B_BITS == 2) {
        const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
        const uint prev = simd_shuffle(raw.y, prev_lane);
        if constexpr (KIND == 4 || KIND == 6) {
          const device half2* l2 = reinterpret_cast<const device half2*>(lut);
          dl1_v2_word_k2_dot<LB>(raw.x, prev >> 16, x2 + 0u, l2, acc);
          dl1_v2_word_k2_dot<LB>(raw.y, raw.x >> 16, x2 + 8u, l2, acc);
        } else {
          const threadgroup half2* l2 = reinterpret_cast<const threadgroup half2*>(tg_tbl);
          dl1_v2_word_k2_dot<LB>(raw.x, prev >> 16, x2 + 0u, l2, acc);
          dl1_v2_word_k2_dot<LB>(raw.y, raw.x >> 16, x2 + 8u, l2, acc);
        }
      } else if constexpr (B_BITS == 3) {
        const uint w0 = blk_u32[sub_lane * 3u + 0u];
        const uint w1 = blk_u32[sub_lane * 3u + 1u];
        const uint w2 = blk_u32[sub_lane * 3u + 2u];
        const uint prev = simd_shuffle(w2, prev_lane);
        if constexpr (KIND == 4 || KIND == 6) {
          const device half2* l2 = reinterpret_cast<const device half2*>(lut);
          dl1_v2_word_k3_dot<LB>(w0, w1, w2, prev >> 16, x2, l2, acc);
        } else {
          const threadgroup half2* l2 = reinterpret_cast<const threadgroup half2*>(tg_tbl);
          dl1_v2_word_k3_dot<LB>(w0, w1, w2, prev >> 16, x2, l2, acc);
        }
      } else {
        const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
        const uint prev = simd_shuffle(raw.w, prev_lane);
        if constexpr (KIND == 4 || KIND == 6) {
          const device half2* l2 = reinterpret_cast<const device half2*>(lut);
          dl1_v2_word_k4_dot<LB>(raw.x, prev >> 16, x2 + 0u, l2, acc);
          dl1_v2_word_k4_dot<LB>(raw.y, raw.x >> 16, x2 + 4u, l2, acc);
          dl1_v2_word_k4_dot<LB>(raw.z, raw.y >> 16, x2 + 8u, l2, acc);
          dl1_v2_word_k4_dot<LB>(raw.w, raw.z >> 16, x2 + 12u, l2, acc);
        } else {
          const threadgroup half2* l2 = reinterpret_cast<const threadgroup half2*>(tg_tbl);
          dl1_v2_word_k4_dot<LB>(raw.x, prev >> 16, x2 + 0u, l2, acc);
          dl1_v2_word_k4_dot<LB>(raw.y, raw.x >> 16, x2 + 4u, l2, acc);
          dl1_v2_word_k4_dot<LB>(raw.z, raw.y >> 16, x2 + 8u, l2, acc);
          dl1_v2_word_k4_dot<LB>(raw.w, raw.z >> 16, x2 + 12u, l2, acc);
        }
      }
    } else if constexpr (KIND == 8 || KIND == 9 || KIND == 12 || KIND == 13) {
      const device half4* x4 = reinterpret_cast<const device half4*>(x_blk);
      const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
      const uint prev = simd_shuffle(raw.y, prev_lane);
      if constexpr (KIND == 8) {
        const device half4* l4 = reinterpret_cast<const device half4*>(lut);
        dl1_v4_word_k2_dot<10>(raw.x, prev >> 16, x4 + 0u, l4, acc);
        dl1_v4_word_k2_dot<10>(raw.y, raw.x >> 16, x4 + 4u, l4, acc);
      } else if constexpr (KIND == 9) {
        const threadgroup half4* l4 = reinterpret_cast<const threadgroup half4*>(tg_tbl);
        dl1_v4_word_k2_dot<10>(raw.x, prev >> 16, x4 + 0u, l4, acc);
        dl1_v4_word_k2_dot<10>(raw.y, raw.x >> 16, x4 + 4u, l4, acc);
      } else if constexpr (KIND == 12) {
        const device char4* l4 = reinterpret_cast<const device char4*>(lut_i8);
        dl1_v4_word_k2_dot<11>(raw.x, prev >> 16, x4 + 0u, l4, acc);
        dl1_v4_word_k2_dot<11>(raw.y, raw.x >> 16, x4 + 4u, l4, acc);
      } else {
        const device char4* l4 = reinterpret_cast<const device char4*>(lut_i8);
        dl1_v4_word_k2_dot<12>(raw.x, prev >> 16, x4 + 0u, l4, acc);
        dl1_v4_word_k2_dot<12>(raw.y, raw.x >> 16, x4 + 4u, l4, acc);
      }
    } else if constexpr (KIND >= 14 && KIND <= 16) {
      const device half4* x4 = reinterpret_cast<const device half4*>(x_blk);
      constexpr int LB = (KIND == 14) ? 10 : ((KIND == 15) ? 11 : 12);
      if constexpr (B_BITS == 4) {
        // 2-Stage Residual V=4 (2.0 + 2.0 bpw): single uint4 load per sublane (raw.xy=hi, raw.zw=lo)!
        const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
        const uint prev_hi = simd_shuffle(raw.y, prev_lane) >> 16;
        const uint prev_lo = simd_shuffle(raw.w, prev_lane) >> 16;
        if constexpr (KIND == 14) {
          const device half4* l4 = reinterpret_cast<const device half4*>(lut);
          dl1_v4_2stage_k4_word_dot<LB>(raw.x, prev_hi, raw.z, prev_lo, x4 + 0u, l4, acc, acc_lo);
          dl1_v4_2stage_k4_word_dot<LB>(raw.y, raw.x >> 16, raw.w, raw.z >> 16, x4 + 4u, l4, acc, acc_lo);
        } else {
          const device char4* l4 = reinterpret_cast<const device char4*>(lut_i8);
          dl1_v4_2stage_k4_word_dot<LB>(raw.x, prev_hi, raw.z, prev_lo, x4 + 0u, l4, acc, acc_lo);
          dl1_v4_2stage_k4_word_dot<LB>(raw.y, raw.x >> 16, raw.w, raw.z >> 16, x4 + 4u, l4, acc, acc_lo);
        }
      } else {
        // 2-Stage Residual V=4 (1.5 + 1.5 = 3.0 bpw): 3 uint32 per sublane (48b hi + 48b lo)!
        const uint w0 = blk_u32[sub_lane * 3u + 0u];
        const uint w1 = blk_u32[sub_lane * 3u + 1u];
        const uint w2 = blk_u32[sub_lane * 3u + 2u];
        const uint hi_hi16 = w1 & 0xFFFFu;
        const uint lo_w0 = (w2 << 16) | (w1 >> 16);
        const uint lo_hi16 = w2 >> 16;
        const uint prev_hi = simd_shuffle(hi_hi16, prev_lane);
        const uint prev_lo = simd_shuffle(lo_hi16, prev_lane);
        const uint hi_a32 = (w0 << 16) | prev_hi;
        const uint hi_b32 = (hi_hi16 << 16) | (w0 >> 16);
        const uint lo_a32 = (lo_w0 << 16) | prev_lo;
        const uint lo_b32 = w2;
        if constexpr (KIND == 14) {
          const device half4* l4 = reinterpret_cast<const device half4*>(lut);
          dl1_v4_2stage_k3_sublane_dot<LB>(w0, hi_a32, hi_b32, lo_w0, lo_a32, lo_b32, x4, l4, acc, acc_lo);
        } else {
          const device char4* l4 = reinterpret_cast<const device char4*>(lut_i8);
          dl1_v4_2stage_k3_sublane_dot<LB>(w0, hi_a32, hi_b32, lo_w0, lo_a32, lo_b32, x4, l4, acc, acc_lo);
        }
      }
    } else if constexpr (KIND == 17) {
      const device half2* x2 = reinterpret_cast<const device half2*>(x_blk);
      const device char2* l2 = reinterpret_cast<const device char2*>(lut_i8);
      if constexpr (B_BITS == 2) {
        const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
        const uint prev = simd_shuffle(raw.y, prev_lane);
        dl1_v2_l12_word_k2_dot(raw.x, prev >> 16, x2 + 0u, l2, acc);
        dl1_v2_l12_word_k2_dot(raw.y, raw.x >> 16, x2 + 8u, l2, acc);
      } else if constexpr (B_BITS == 3) {
        const uint w0 = blk_u32[sub_lane * 3u + 0u];
        const uint w1 = blk_u32[sub_lane * 3u + 1u];
        const uint w2 = blk_u32[sub_lane * 3u + 2u];
        const uint prev = simd_shuffle(w2, prev_lane);
        dl1_v2_l12_word_k3_dot(w0, w1, w2, prev >> 16, x2, l2, acc);
      } else {
        const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
        const uint prev = simd_shuffle(raw.w, prev_lane);
        dl1_v2_l12_word_k4_dot(raw.x, prev >> 16, x2 + 0u, l2, acc);
        dl1_v2_l12_word_k4_dot(raw.y, raw.x >> 16, x2 + 4u, l2, acc);
        dl1_v2_l12_word_k4_dot(raw.z, raw.y >> 16, x2 + 8u, l2, acc);
        dl1_v2_l12_word_k4_dot(raw.w, raw.z >> 16, x2 + 12u, l2, acc);
      }
    } else if constexpr (KIND == 18) {
      // Multiplicative CPTC (2-mul 16-bit + 128 B const_f16) — exact same harness for apples-to-apples comparison!
      const device half4* x4 = reinterpret_cast<const device half4*>(x_blk);
      if constexpr (B_BITS == 2) {
        const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
        const uint prev = simd_shuffle(raw.y, prev_lane);
        cptc_mul_word_k2_dot(raw.x, prev >> 16, x4 + 0u, acc);
        cptc_mul_word_k2_dot(raw.y, raw.x >> 16, x4 + 4u, acc);
      } else {
        const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
        const uint prev = simd_shuffle(raw.w, prev_lane);
        cptc_mul_word_k4_dot(raw.x, prev >> 16, x4 + 0u, acc);
        cptc_mul_word_k4_dot(raw.y, raw.x >> 16, x4 + 2u, acc);
        cptc_mul_word_k4_dot(raw.z, raw.y >> 16, x4 + 4u, acc);
        cptc_mul_word_k4_dot(raw.w, raw.z >> 16, x4 + 6u, acc);
      }
    } else {
      // KIND == 10: SWAR Zero-Mul GF(2)-TwoDice (L=14, 128 B constant L1 table)
      const device half4* x4 = reinterpret_cast<const device half4*>(x_blk);
      if constexpr (B_BITS == 2) {
        const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
        const uint prev = simd_shuffle(raw.y, prev_lane);
        swar_gf2_word_k2_dot(raw.x, prev >> 16, x4 + 0u, acc);
        swar_gf2_word_k2_dot(raw.y, raw.x >> 16, x4 + 4u, acc);
      } else {
        const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
        const uint prev = simd_shuffle(raw.w, prev_lane);
        swar_gf2_word_k4_dot(raw.x, prev >> 16, x4 + 0u, 0u, acc);
        swar_gf2_word_k4_dot(raw.y, raw.x >> 16, x4 + 2u, 8u, acc);
        swar_gf2_word_k4_dot(raw.z, raw.y >> 16, x4 + 4u, 0u, acc);
        swar_gf2_word_k4_dot(raw.w, raw.z >> 16, x4 + 6u, 8u, acc);
      }
    }
  }
}

if constexpr (KIND >= 14 && KIND <= 16) {
  acc = fma(C0B_ALPHA, acc_lo, acc);
}
acc += simd_shuffle_xor(acc, 1u);
acc += simd_shuffle_xor(acc, 2u);
acc += simd_shuffle_xor(acc, 4u);
if (sub_lane == 0u && n < uint(n_dim)) {
  out[n] = s_val * acc;
}
