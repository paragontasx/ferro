// eg2_q8_linear: written for hivengine (EmbeddingGemma 2).
// High-throughput MLX-compatible 8-bit group-64 affine linear kernels using pre-XORed signed
// int8 weights (`q_s = q ^ 0x80 = q - 128`) and packed per-group `float2(sc * 128.0, bi + 128.0 * sc)`:
//   w[n, k] = (float(q_s[n, k]) * 2^-7) * sb.x + sb.y
//
// Modes (compile-time #ifdef):
// - EG2_Q8_SMALL: L1-shared-W SG-split-M kernel for small/medium M (1..=32) with K % (LPR * 16) == 0.
//     All NSG simdgroups in a threadgroup share the same `32 / LPR` output rows in L1 cache while
//     splitting M across simdgroups (ROWS_PER_SG rows/SG).
//     Each of LPR lanes (8 or 16) loads 1 uint4 (16 bytes = 16 weights) -> 128 or 256 weights/step.
//     Uses overflow-proof half4 FMA (`|w_s| <= 1.0`, exact power-of-2 shift `2^-7`) with FP32 acc.
//     Supports EPILOGUE == 0 (plain), 1 (fused gate+up GeGLU), 2 (fused ple_gate * ple_i GeGLU).
// - EG2_Q8_GEMM: Tiled simdgroup_float8x8 GEMM (BM=32, BN=32, SG_M=2, SG_N=2, BK=64) for M > 32.

#ifdef EG2_Q8_SMALL

// Inputs:
//   EPILOGUE == 0 or 1: weight (U32, pre-XORed 0x80), sb (F32, packed [N, K/64, 2]),
//                       x (F16), rows, out_features, in_features -> y
//   EPILOGUE == 2:      weight, sb, x, aux (F16), rows, out_features, in_features -> y
// Templates: OutT, LPR (8 or 16), ROWS_PER_SG (2 or 4), NSG (1, 2, 4, or 8), EPILOGUE (0, 1, or 2), TO (1 or 2).
constexpr uint OUTS_PER_SG = 32u / uint(LPR);
constexpr uint OUTS_PER_TG = OUTS_PER_SG * uint(TO);
constexpr uint STEP_ELEMS = uint(LPR) * 16u;       // 128 (LPR=8) or 256 (LPR=16)
constexpr uint STEP_WORDS = uint(LPR) * 4u;        // 32 or 64 u32 words
constexpr uint STEP_GROUPS = uint(LPR) / 4u;       // 2 or 4 groups of 64

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint sub_id = lane / uint(LPR);              // 0..OUTS_PER_SG-1
const uint sub_lane = lane & (uint(LPR) - 1u);     // 0..LPR-1

const uint n = threadgroup_position_in_grid.x * OUTS_PER_TG + sub_id;
const uint n2 = n + OUTS_PER_SG;
const uint r0 = threadgroup_position_in_grid.y * (uint(NSG) * uint(ROWS_PER_SG)) + sg * uint(ROWS_PER_SG);
const uint nr = uint(rows);
const uint nf = uint(out_features);
const uint kf = uint(in_features);
if (r0 >= nr || n >= nf) return;

const uint words = kf >> 2u;
const uint groups = kf >> 6u;
const uint steps = kf / STEP_ELEMS;
const uint cnt = min(uint(ROWS_PER_SG), nr - r0);
const uint g_lane = sub_lane >> 2u;
constexpr bool DUAL = (EPILOGUE == 1) || (TO == 2);
const bool has_n2 = (TO == 2) ? (n2 < nf) : true;

float acc0[ROWS_PER_SG];
float acc1[ROWS_PER_SG];
#pragma unroll
for (uint r = 0u; r < uint(ROWS_PER_SG); ++r) {
  acc0[r] = 0.0f;
  acc1[r] = 0.0f;
}

const device uint32_t* wp0 = weight + size_t(n) * size_t(words) + size_t(sub_lane << 2u);
const device half2* sbp0 = reinterpret_cast<const device half2*>(sb) + size_t(n) * size_t(groups);

const size_t row1 = (EPILOGUE == 1) ? size_t(n + nf) : ((TO == 2 && has_n2) ? size_t(n2) : size_t(n));
const device uint32_t* wp1 = weight + row1 * size_t(words) + size_t(sub_lane << 2u);
const device half2* sbp1 = reinterpret_cast<const device half2*>(sb) + row1 * size_t(groups);

constexpr half INV128 = half(0.0078125h); // exact 2^-7

if (cnt == uint(ROWS_PER_SG)) {
  const size_t x_base = size_t(r0) * size_t(kf) + size_t(sub_lane << 4u);
  for (uint st = 0u; st < steps; ++st) {
    const uint g = st * STEP_GROUPS + g_lane;
    const uint4 pk0 = *reinterpret_cast<const device uint4*>(wp0 + size_t(st * STEP_WORDS));
    const float2 p0 = float2(sbp0[g]);
    const half4 w00 = half4(as_type<char4>(pk0.x)) * INV128;
    const half4 w01 = half4(as_type<char4>(pk0.y)) * INV128;
    const half4 w02 = half4(as_type<char4>(pk0.z)) * INV128;
    const half4 w03 = half4(as_type<char4>(pk0.w)) * INV128;
    float2 p1 = float2(0.0f);
    half4 w10, w11, w12, w13;
    if constexpr (DUAL) {
      const uint4 pk1 = *reinterpret_cast<const device uint4*>(wp1 + size_t(st * STEP_WORDS));
      p1 = float2(sbp1[g]);
      w10 = half4(as_type<char4>(pk1.x)) * INV128;
      w11 = half4(as_type<char4>(pk1.y)) * INV128;
      w12 = half4(as_type<char4>(pk1.z)) * INV128;
      w13 = half4(as_type<char4>(pk1.w)) * INV128;
    }
    const size_t x_st = x_base + size_t(st * STEP_ELEMS);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS_PER_SG); ++r) {
      const device half4* xp = reinterpret_cast<const device half4*>(x + x_st + size_t(r) * size_t(kf));
      const half4 x0 = xp[0];
      const half4 x1 = xp[1];
      const half4 x2 = xp[2];
      const half4 x3 = xp[3];
      const half4 s4 = (x0 + x1) + (x2 + x3);
      const half2 s2 = s4.xy + s4.zw;
      const float sx = float(s2.x) + float(s2.y);
      const half4 q4 = fma(x3, w03, fma(x2, w02, fma(x1, w01, x0 * w00)));
      const half2 q2 = q4.xy + q4.zw;
      const float dq0 = float(q2.x) + float(q2.y);
      acc0[r] = fma(dq0, p0.x, fma(sx, p0.y, acc0[r]));
      if constexpr (DUAL) {
        const half4 q4b = fma(x3, w13, fma(x2, w12, fma(x1, w11, x0 * w10)));
        const half2 q2b = q4b.xy + q4b.zw;
        const float dq1 = float(q2b.x) + float(q2b.y);
        acc1[r] = fma(dq1, p1.x, fma(sx, p1.y, acc1[r]));
      }
    }
  }
} else {
  const size_t x_base = size_t(r0) * size_t(kf) + size_t(sub_lane << 4u);
  for (uint st = 0u; st < steps; ++st) {
    const uint g = st * STEP_GROUPS + g_lane;
    const uint4 pk0 = *reinterpret_cast<const device uint4*>(wp0 + size_t(st * STEP_WORDS));
    const float2 p0 = float2(sbp0[g]);
    const half4 w00 = half4(as_type<char4>(pk0.x)) * INV128;
    const half4 w01 = half4(as_type<char4>(pk0.y)) * INV128;
    const half4 w02 = half4(as_type<char4>(pk0.z)) * INV128;
    const half4 w03 = half4(as_type<char4>(pk0.w)) * INV128;
    float2 p1 = float2(0.0f);
    half4 w10, w11, w12, w13;
    if constexpr (DUAL) {
      const uint4 pk1 = *reinterpret_cast<const device uint4*>(wp1 + size_t(st * STEP_WORDS));
      p1 = float2(sbp1[g]);
      w10 = half4(as_type<char4>(pk1.x)) * INV128;
      w11 = half4(as_type<char4>(pk1.y)) * INV128;
      w12 = half4(as_type<char4>(pk1.z)) * INV128;
      w13 = half4(as_type<char4>(pk1.w)) * INV128;
    }
    const size_t x_st = x_base + size_t(st * STEP_ELEMS);
    for (uint r = 0u; r < cnt; ++r) {
      const device half4* xp = reinterpret_cast<const device half4*>(x + x_st + size_t(r) * size_t(kf));
      const half4 x0 = xp[0];
      const half4 x1 = xp[1];
      const half4 x2 = xp[2];
      const half4 x3 = xp[3];
      const half4 s4 = (x0 + x1) + (x2 + x3);
      const half2 s2 = s4.xy + s4.zw;
      const float sx = float(s2.x) + float(s2.y);
      const half4 q4 = fma(x3, w03, fma(x2, w02, fma(x1, w01, x0 * w00)));
      const half2 q2 = q4.xy + q4.zw;
      const float dq0 = float(q2.x) + float(q2.y);
      acc0[r] = fma(dq0, p0.x, fma(sx, p0.y, acc0[r]));
      if constexpr (DUAL) {
        const half4 q4b = fma(x3, w13, fma(x2, w12, fma(x1, w11, x0 * w10)));
        const half2 q2b = q4b.xy + q4b.zw;
        const float dq1 = float(q2b.x) + float(q2b.y);
        acc1[r] = fma(dq1, p1.x, fma(sx, p1.y, acc1[r]));
      }
    }
  }
}

#pragma unroll
for (uint r = 0u; r < uint(ROWS_PER_SG); ++r) {
  if (r < cnt) {
    float s0 = acc0[r];
    if constexpr (LPR == 32) {
      s0 = simd_sum(s0);
    } else {
      s0 += simd_shuffle_xor(s0, 1u);
      s0 += simd_shuffle_xor(s0, 2u);
      if constexpr (LPR >= 8) {
        s0 += simd_shuffle_xor(s0, 4u);
      }
      if constexpr (LPR >= 16) {
        s0 += simd_shuffle_xor(s0, 8u);
      }
    }
    float s1 = 0.0f;
    if constexpr (DUAL) {
      s1 = acc1[r];
      if constexpr (LPR == 32) {
        s1 = simd_sum(s1);
      } else {
        s1 += simd_shuffle_xor(s1, 1u);
        s1 += simd_shuffle_xor(s1, 2u);
        if constexpr (LPR >= 8) {
          s1 += simd_shuffle_xor(s1, 4u);
        }
        if constexpr (LPR >= 16) {
          s1 += simd_shuffle_xor(s1, 8u);
        }
      }
    }
    if (sub_lane == 0u) {
      const size_t oi = size_t(r0 + r) * size_t(nf) + size_t(n);
      float out_v;
      if constexpr (EPILOGUE == 0) {
        out_v = s0;
      } else if constexpr (EPILOGUE == 1) {
        const float inner = clamp(0.7978845608028654f * fma(0.044715f * s0 * s0, s0, s0), -15.0f, 15.0f);
        out_v = (0.5f * s0 * (1.0f + metal::precise::tanh(inner))) * s1;
      } else {
        #ifdef EG2_HAS_AUX
        const float inner = clamp(0.7978845608028654f * fma(0.044715f * s0 * s0, s0, s0), -15.0f, 15.0f);
        out_v = (0.5f * s0 * (1.0f + metal::precise::tanh(inner))) * float(aux[oi]);
        #else
        out_v = s0;
        #endif
      }
      if constexpr (metal::is_same_v<OutT, half>) {
        out_v = clamp(out_v, -65504.0f, 65504.0f);
      }
      y[oi] = static_cast<OutT>(out_v);
      if constexpr (TO == 2 && EPILOGUE == 0) {
        if (has_n2) {
          float out_v2 = s1;
          if constexpr (metal::is_same_v<OutT, half>) {
            out_v2 = clamp(out_v2, -65504.0f, 65504.0f);
          }
          y[size_t(r0 + r) * size_t(nf) + size_t(n2)] = static_cast<OutT>(out_v2);
        }
      }
    }
  }
}

#else
// EG2_Q8_GEMM: Tiled simdgroup_float8x8 Q8G64 GEMM for larger batches (M > 32).
// Uses pre-XORed signed int8 weights + packed float2(sc * 128.0, bi + 128.0 * sc).
// Templates: OutT, BM (32), BN (32), SG_M (2), SG_N (2).
constexpr uint NSG = uint(SG_M) * uint(SG_N);
constexpr uint TG_THREADS = NSG * 32u;
constexpr uint TM_BLOCKS = uint(BM) / (uint(SG_M) * 8u);
constexpr uint TN_BLOCKS = uint(BN) / (uint(SG_N) * 8u);
constexpr uint LD = 68u;

const uint n0 = threadgroup_position_in_grid.x * uint(BN);
const uint m0 = threadgroup_position_in_grid.y * uint(BM);
const uint nr = uint(rows);
const uint nf = uint(out_features);
const uint kf = uint(in_features);
if (n0 >= nf || m0 >= nr) return;

const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint sg_m = sg / uint(SG_N);
const uint sg_n = sg % uint(SG_N);

const uint words = kf >> 2u;
const uint groups = kf >> 6u;
const device half2* sbp = reinterpret_cast<const device half2*>(sb);

threadgroup float xs[BM * LD];
threadgroup float ws[BN * LD];
threadgroup float out_s[NSG * 64u];

simdgroup_float8x8 acc[TM_BLOCKS][TN_BLOCKS];
for (uint tm = 0u; tm < TM_BLOCKS; ++tm) {
  for (uint tn = 0u; tn < TN_BLOCKS; ++tn) {
    acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
}

constexpr uint W_CHUNKS = uint(BN) * 4u;
constexpr uint X_CHUNKS = uint(BM) * 4u;
constexpr float INV128_F = 0.0078125f;

for (uint g = 0u; g < groups; ++g) {
  const uint k_base = g << 6u;
  const uint w_base = g << 4u;

  for (uint c = tid; c < W_CHUNKS; c += TG_THREADS) {
    const uint rn = c >> 2u;
    const uint q = c & 3u;
    const uint ni = n0 + rn;
    threadgroup float* dst = ws + rn * LD + (q << 4u);
    if (ni < nf) {
      const float2 p = float2(sbp[size_t(ni) * size_t(groups) + size_t(g)]);
      const float sc = p.x * INV128_F;
      const float bi = p.y;
      const device uint32_t* wptr = weight + size_t(ni) * size_t(words) + size_t(w_base) + size_t(q << 2u);
      const uint4 pk = *reinterpret_cast<const device uint4*>(wptr);
      const char4 b0 = as_type<char4>(pk.x);
      const char4 b1 = as_type<char4>(pk.y);
      const char4 b2 = as_type<char4>(pk.z);
      const char4 b3 = as_type<char4>(pk.w);
      dst[0]  = fma(float(b0.x), sc, bi);
      dst[1]  = fma(float(b0.y), sc, bi);
      dst[2]  = fma(float(b0.z), sc, bi);
      dst[3]  = fma(float(b0.w), sc, bi);
      dst[4]  = fma(float(b1.x), sc, bi);
      dst[5]  = fma(float(b1.y), sc, bi);
      dst[6]  = fma(float(b1.z), sc, bi);
      dst[7]  = fma(float(b1.w), sc, bi);
      dst[8]  = fma(float(b2.x), sc, bi);
      dst[9]  = fma(float(b2.y), sc, bi);
      dst[10] = fma(float(b2.z), sc, bi);
      dst[11] = fma(float(b2.w), sc, bi);
      dst[12] = fma(float(b3.x), sc, bi);
      dst[13] = fma(float(b3.y), sc, bi);
      dst[14] = fma(float(b3.z), sc, bi);
      dst[15] = fma(float(b3.w), sc, bi);
    } else {
      for (uint j = 0u; j < 16u; ++j) dst[j] = 0.0f;
    }
  }

  for (uint c = tid; c < X_CHUNKS; c += TG_THREADS) {
    const uint rm = c >> 2u;
    const uint q = c & 3u;
    const uint mi = m0 + rm;
    threadgroup float* dst = xs + rm * LD + (q << 4u);
    if (mi < nr) {
      const size_t xb = size_t(mi) * size_t(kf) + size_t(k_base) + size_t(q << 4u);
      #pragma unroll
      for (uint j = 0u; j < 16u; ++j) {
        dst[j] = float(x[xb + j]);
      }
    } else {
      #pragma unroll
      for (uint j = 0u; j < 16u; ++j) {
        dst[j] = 0.0f;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint rm_base = sg_m * (TM_BLOCKS * 8u);
  const uint rn_base = sg_n * (TN_BLOCKS * 8u);
  #pragma unroll
  for (uint ks = 0u; ks < 64u; ks += 8u) {
    simdgroup_float8x8 a[TM_BLOCKS];
    simdgroup_float8x8 b[TN_BLOCKS];
    for (uint tm = 0u; tm < TM_BLOCKS; ++tm) {
      simdgroup_load(a[tm], xs + (rm_base + tm * 8u) * LD + ks, LD, ulong2(0u, 0u), false);
    }
    for (uint tn = 0u; tn < TN_BLOCKS; ++tn) {
      simdgroup_load(b[tn], ws + (rn_base + tn * 8u) * LD + ks, LD, ulong2(0u, 0u), true);
    }
    for (uint tm = 0u; tm < TM_BLOCKS; ++tm) {
      for (uint tn = 0u; tn < TN_BLOCKS; ++tn) {
        simdgroup_multiply_accumulate(acc[tm][tn], a[tm], b[tn], acc[tm][tn]);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup float* sg_out = out_s + sg * 64u;
const uint rm_base = sg_m * (TM_BLOCKS * 8u);
const uint rn_base = sg_n * (TN_BLOCKS * 8u);
for (uint tm = 0u; tm < TM_BLOCKS; ++tm) {
  for (uint tn = 0u; tn < TN_BLOCKS; ++tn) {
    simdgroup_store(acc[tm][tn], sg_out, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint m_tile = m0 + rm_base + tm * 8u;
    const uint n_tile = n0 + rn_base + tn * 8u;
    const uint r0 = lane >> 3u;
    const uint c0 = lane & 7u;
    const uint mi0 = m_tile + r0;
    const uint mi1 = m_tile + r0 + 4u;
    const uint ni = n_tile + c0;
    if (ni < nf) {
      if (mi0 < nr) {
        float v0 = sg_out[lane];
        if constexpr (metal::is_same_v<OutT, half>) v0 = clamp(v0, -65504.0f, 65504.0f);
        y[size_t(mi0) * size_t(nf) + size_t(ni)] = static_cast<OutT>(v0);
      }
      if (mi1 < nr) {
        float v1 = sg_out[lane + 32u];
        if constexpr (metal::is_same_v<OutT, half>) v1 = clamp(v1, -65504.0f, 65504.0f);
        y[size_t(mi1) * size_t(nf) + size_t(ni)] = static_cast<OutT>(v1);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif
