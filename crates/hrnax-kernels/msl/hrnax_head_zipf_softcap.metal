// Clean-room fused Zipf-split T8/T4 output unembed head decode/verify kernel with canonical
// vocab permutation scatter and optional FP32 tanh logit softcapping.
//
// Threadgroups 0 .. N8/16 - 1 run exact T8 row tiles (`w_t8`, `s_t8`).
// Threadgroups N8/16 .. N8/16 + ceil(N4/16) - 1 run exact T4 row tiles (`w_t4`, `s_t4`).
// Both store `out[m * keep_dim + perm[r]]` directly in one dispatch with strict 0-ULP row
// invariance across arbitrary M (`M=1 == M=8 == M=16`).
//
// Templates: K_DIM (multiple of 128, or 256 for TAIL_CODEC == 1), ROWS (1/2/4/8/16),
//            TAIL_CODEC (0 = T4, 1 = Dl1_4b), OutT (float/bfloat16_t/float16_t)
// Inputs: x (F16, [M, K]), c (F32, [M]),
//         w_t8 (U8 int8_t, [N8, K]), s_t8 (F16, [N8]),
//         w_t4 (U8 packed int4b or dl1_4b, [N4, K/2]), s_t4 (F16, [N4]),
//         perm (U32, [N8 + N4]), dl1_lut (U8, [8192] or dummy),
//         m_dim (I32), n8_dim (I32), n4_dim (I32), keep_dim (I32), cap (F32)
// Output: out (OutT, [M, keep_dim])
// Launch: grid = [(N8 / 16 + ceil(N4 / 16)) * 128, ceil(M / ROWS), 1], group = [128, 1, 1]

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}

const uint n8_u = uint(n8_dim);
const uint n4_u = uint(n4_dim);
const uint keep_u = uint(keep_dim);
const uint b_t8 = n8_u >> 4;
const uint tg_x = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const bool is_t8 = (tg_x < b_t8);
const uint local_tg = is_t8 ? tg_x : (tg_x - b_t8);
const uint blk_len = is_t8 ? n8_u : n4_u;
const uint n_local = local_tg * 16u + sg * 4u + sub_id;
const bool active_col = (sub_lane == 0u) && (n_local < blk_len);
const uint local_safe = min(n_local, blk_len - 1u);
const uint global_r = (is_t8 ? 0u : n8_u) + n_local;

const float s_val = (sub_lane == 0u) ? float((is_t8 ? s_t8 : s_t4)[local_safe]) : 0.0f;
const uint vocab_id = active_col ? perm[global_r] : keep_u;

if (is_t8) {
  constexpr uint STEPS = uint(K_DIM / 128);
  constexpr uint K4 = uint(K_DIM / 4);
  const device uint8_t* wp = w_t8 + ulong(local_safe) * ulong(K_DIM) + ulong(sub_lane * 16u);
  const device half* x_base = x + ulong(row_base) * ulong(K_DIM) + ulong(sub_lane * 16u);

  if constexpr (ROWS == 1) {
    float acc = 0.0f;
    #pragma unroll 2
    for (uint st = 0u; st < STEPS; ++st) {
      const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
      const half4 w0 = half4(as_type<char4>(raw.x));
      const half4 w1 = half4(as_type<char4>(raw.y));
      const half4 w2 = half4(as_type<char4>(raw.z));
      const half4 w3 = half4(as_type<char4>(raw.w));
      const device half4* xp = reinterpret_cast<const device half4*>(x_base + st * 128u);
      half4 h4 = half4(0.0h);
      h4 = fma(xp[0], w0, h4);
      h4 = fma(xp[1], w1, h4);
      h4 = fma(xp[2], w2, h4);
      h4 = fma(xp[3], w3, h4);
      acc += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    if (vocab_id < keep_u) {
      float v = fma(s_val, acc + c[row_base], 0.0f);
      if (cap > 0.0f) {
        v = metal::precise::tanh(v / cap) * cap;
      }
      out[ulong(row_base) * ulong(keep_u) + ulong(vocab_id)] = OutT(v);
    }
    return;
  }

  const uint cnt = min(uint(ROWS), uint(m_dim) - row_base);
  const device half4* x4_base = reinterpret_cast<const device half4*>(x_base);
  float acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    acc[r] = 0.0f;
  }

  if (cnt == uint(ROWS)) {
    #pragma unroll 2
    for (uint st = 0u; st < STEPS; ++st) {
      const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
      const half4 w0 = half4(as_type<char4>(raw.x));
      const half4 w1 = half4(as_type<char4>(raw.y));
      const half4 w2 = half4(as_type<char4>(raw.z));
      const half4 w3 = half4(as_type<char4>(raw.w));
      const device half4* x4_step = x4_base + st * 32u;

      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        const device half4* xp = x4_step + r * K4;
        half4 h4 = half4(0.0h);
        h4 = fma(xp[0], w0, h4);
        h4 = fma(xp[1], w1, h4);
        h4 = fma(xp[2], w2, h4);
        h4 = fma(xp[3], w3, h4);
        acc[r] += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
      }
    }
  } else {
    uint x4_off[ROWS];
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      x4_off[r] = (r < cnt) ? (r * K4) : 0u;
    }
    #pragma unroll 2
    for (uint st = 0u; st < STEPS; ++st) {
      const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
      const half4 w0 = half4(as_type<char4>(raw.x));
      const half4 w1 = half4(as_type<char4>(raw.y));
      const half4 w2 = half4(as_type<char4>(raw.z));
      const half4 w3 = half4(as_type<char4>(raw.w));
      const device half4* x4_step = x4_base + st * 32u;

      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        const device half4* xp = x4_step + x4_off[r];
        half4 h4 = half4(0.0h);
        h4 = fma(xp[0], w0, h4);
        h4 = fma(xp[1], w1, h4);
        h4 = fma(xp[2], w2, h4);
        h4 = fma(xp[3], w3, h4);
        acc[r] += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
      }
    }
  }

  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    if (r < cnt) {
      float d = acc[r];
      d += simd_shuffle_xor(d, 1u);
      d += simd_shuffle_xor(d, 2u);
      d += simd_shuffle_xor(d, 4u);
      if (vocab_id < keep_u) {
        const uint m = row_base + r;
        float v = fma(s_val, d + c[m], 0.0f);
        if (cap > 0.0f) {
          v = metal::precise::tanh(v / cap) * cap;
        }
        out[ulong(m) * ulong(keep_u) + ulong(vocab_id)] = OutT(v);
      }
    }
  }
} else {
  if constexpr (TAIL_CODEC == 1) {
  constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
  constexpr uint FULL_BLOCKS = uint(K_DIM / 256);
  constexpr uint K2 = uint(K_DIM / 2);
  const device uint8_t* w_row = w_t4 + ulong(local_safe) * ulong(W_ROW_BYTES);
  const device half* x_base = x + ulong(row_base) * ulong(K_DIM);
  const device char2* lut2 = reinterpret_cast<const device char2*>(dl1_lut);
  const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);

  if constexpr (ROWS == 1) {
    float acc = 0.0f;
    for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
      const device uint* blk_u32 =
          reinterpret_cast<const device uint*>(w_row + ulong(blk) * 128u);
      const device half2* x2 =
          reinterpret_cast<const device half2*>(x_base + blk * 256u + sub_lane * 32u);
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
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    if (vocab_id < keep_u) {
      float v = fma(s_val, acc, 0.0f);
      if (cap > 0.0f) {
        v = metal::precise::tanh(v / cap) * cap;
      }
      out[ulong(row_base) * ulong(keep_u) + ulong(vocab_id)] = OutT(v);
    }
    return;
  }

  const uint cnt = min(uint(ROWS), uint(m_dim) - row_base);
  uint x2_off[ROWS];
  float acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    x2_off[r] = (r < cnt) ? (r * K2) : 0u;
    acc[r] = 0.0f;
  }

  if (cnt == uint(ROWS)) {
    for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
      const device uint* blk_u32 =
          reinterpret_cast<const device uint*>(w_row + ulong(blk) * 128u);
      const device half2* x2_blk =
          reinterpret_cast<const device half2*>(x_base + blk * 256u + sub_lane * 32u);
      const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
      const uint prev = simd_shuffle(raw.w, prev_lane);
      float2 q0, q1, q2, q3;

      hrnax_dl1_v2_k4_unpack4(raw.x, prev >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        acc[r] += hrnax_dl1_dot_v2_4(x2_blk + r * K2 + 0u, q0, q1, q2, q3);
      }
      hrnax_dl1_v2_k4_unpack4(raw.y, raw.x >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        acc[r] += hrnax_dl1_dot_v2_4(x2_blk + r * K2 + 4u, q0, q1, q2, q3);
      }
      hrnax_dl1_v2_k4_unpack4(raw.z, raw.y >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        acc[r] += hrnax_dl1_dot_v2_4(x2_blk + r * K2 + 8u, q0, q1, q2, q3);
      }
      hrnax_dl1_v2_k4_unpack4(raw.w, raw.z >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        acc[r] += hrnax_dl1_dot_v2_4(x2_blk + r * K2 + 12u, q0, q1, q2, q3);
      }
    }
  } else {
    for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
      const device uint* blk_u32 =
          reinterpret_cast<const device uint*>(w_row + ulong(blk) * 128u);
      const device half2* x2_blk =
          reinterpret_cast<const device half2*>(x_base + blk * 256u + sub_lane * 32u);
      const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
      const uint prev = simd_shuffle(raw.w, prev_lane);
      float2 q0, q1, q2, q3;

      hrnax_dl1_v2_k4_unpack4(raw.x, prev >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        if (r < cnt) {
          acc[r] += hrnax_dl1_dot_v2_4(x2_blk + x2_off[r] + 0u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v2_k4_unpack4(raw.y, raw.x >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        if (r < cnt) {
          acc[r] += hrnax_dl1_dot_v2_4(x2_blk + x2_off[r] + 4u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v2_k4_unpack4(raw.z, raw.y >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        if (r < cnt) {
          acc[r] += hrnax_dl1_dot_v2_4(x2_blk + x2_off[r] + 8u, q0, q1, q2, q3);
        }
      }
      hrnax_dl1_v2_k4_unpack4(raw.w, raw.z >> 16, lut2, q0, q1, q2, q3);
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        if (r < cnt) {
          acc[r] += hrnax_dl1_dot_v2_4(x2_blk + x2_off[r] + 12u, q0, q1, q2, q3);
        }
      }
    }
  }

  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    if (r < cnt) {
      float d = acc[r];
      d += simd_shuffle_xor(d, 1u);
      d += simd_shuffle_xor(d, 2u);
      d += simd_shuffle_xor(d, 4u);
      if (vocab_id < keep_u) {
        const uint m = row_base + r;
        float v = fma(s_val, d, 0.0f);
        if (cap > 0.0f) {
          v = metal::precise::tanh(v / cap) * cap;
        }
        out[ulong(m) * ulong(keep_u) + ulong(vocab_id)] = OutT(v);
      }
    }
  }
} else {
  constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
  constexpr uint FULL_STEPS = uint(K_DIM / 256);
  constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);
  constexpr uint K4 = uint(K_DIM / 4);
  const device uint8_t* w_row = w_t4 + ulong(local_safe) * ulong(W_ROW_BYTES);
  const device half* x_base = x + ulong(row_base) * ulong(K_DIM);

  if constexpr (ROWS == 1) {
    const device uint8_t* wp = w_row + sub_lane * 16u;
    const device half* xp = x_base + sub_lane * 32u;
    float acc = 0.0f;
    #pragma unroll
    for (uint st = 0u; st < FULL_STEPS; ++st) {
      const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
      acc += hrnax_t4_step_uint4_one(raw, xp + st * 256u);
    }
    if constexpr (HAS_TAIL) {
      const uint2 raw = *reinterpret_cast<const device uint2*>(
          w_row + FULL_STEPS * 128u + sub_lane * 8u);
      acc += hrnax_t4_step_uint2_one(raw, x_base + FULL_STEPS * 256u + sub_lane * 16u);
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    if (vocab_id < keep_u) {
      float v = fma(s_val, acc + c[row_base], 0.0f);
      if (cap > 0.0f) {
        v = metal::precise::tanh(v / cap) * cap;
      }
      out[ulong(row_base) * ulong(keep_u) + ulong(vocab_id)] = OutT(v);
    }
    return;
  }

  const uint cnt = min(uint(ROWS), uint(m_dim) - row_base);
  uint x4_off[ROWS];
  float acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    x4_off[r] = (r < cnt) ? (r * K4) : 0u;
    acc[r] = 0.0f;
  }

  const device uint8_t* wp = w_row + sub_lane * 16u;
  const device half4* x4_full = reinterpret_cast<const device half4*>(x_base + sub_lane * 32u);
  #pragma unroll 2
  for (uint st = 0u; st < FULL_STEPS; ++st) {
    const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
    const device half4* x4_step = x4_full + st * 64u;
    half2 q0, q1, q2, q3;
    half2 h2[ROWS];
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      h2[r] = half2(0.0h);
    }
    hrnax_unpack_i4_word(raw.x, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      h2[r] = hrnax_dot_i4_f16(x4_step + x4_off[r] + 0u, q0, q1, q2, q3, h2[r]);
    }
    hrnax_unpack_i4_word(raw.y, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      h2[r] = hrnax_dot_i4_f16(x4_step + x4_off[r] + 2u, q0, q1, q2, q3, h2[r]);
    }
    hrnax_unpack_i4_word(raw.z, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      h2[r] = hrnax_dot_i4_f16(x4_step + x4_off[r] + 4u, q0, q1, q2, q3, h2[r]);
    }
    hrnax_unpack_i4_word(raw.w, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      h2[r] = hrnax_dot_i4_f16(x4_step + x4_off[r] + 6u, q0, q1, q2, q3, h2[r]);
      acc[r] += float(h2[r].x) + float(h2[r].y);
    }
  }
  if constexpr (HAS_TAIL) {
    const uint2 raw = *reinterpret_cast<const device uint2*>(
        w_row + FULL_STEPS * 128u + sub_lane * 8u);
    const device half4* x4_tail = reinterpret_cast<const device half4*>(
        x_base + FULL_STEPS * 256u + sub_lane * 16u);
    half2 q0, q1, q2, q3;
    half2 h2[ROWS];
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      h2[r] = half2(0.0h);
    }
    hrnax_unpack_i4_word(raw.x, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      h2[r] = hrnax_dot_i4_f16(x4_tail + x4_off[r] + 0u, q0, q1, q2, q3, h2[r]);
    }
    hrnax_unpack_i4_word(raw.y, q0, q1, q2, q3);
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      h2[r] = hrnax_dot_i4_f16(x4_tail + x4_off[r] + 2u, q0, q1, q2, q3, h2[r]);
      acc[r] += float(h2[r].x) + float(h2[r].y);
    }
  }

  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    if (r < cnt) {
      float d = acc[r];
      d += simd_shuffle_xor(d, 1u);
      d += simd_shuffle_xor(d, 2u);
      d += simd_shuffle_xor(d, 4u);
      if (vocab_id < keep_u) {
        const uint m = row_base + r;
        float v = fma(s_val, d + c[m], 0.0f);
        if (cap > 0.0f) {
          v = metal::precise::tanh(v / cap) * cap;
        }
        out[ulong(m) * ulong(keep_u) + ulong(vocab_id)] = OutT(v);
      }
    }
  }
}
}
