// From-scratch tuned per-row int4b unpack & dot helpers for hrnax-v1 (F16 rotated activations).
//
// Fast IEEE-754 binary16 unpack (1 shift per 8 weights):
//   w = raw ^ 0x88888888u maps signed [-8, +7] -> unsigned [0, 15].
//   - Even nibbles (bits 3:0, 19:16): 0x6400 (1024.0h, ULP=1.0) minus 1032.0h -> exact [-8, +7]
//   - Odd  nibbles (bits 7:4, 23:20): 0x5400 (  64.0h, bit 4=1.0) minus 72.0h -> exact [-8, +7]
//   - Upper byte nibbles (2,6 and 3,7): single shift `wh = w >> 8`, same two masks.
//
// Strict 0-ULP row invariance across R_CAP = 1 / 2 / 4 / 8 / 16: every row accumulates
// raw.x -> raw.y -> raw.z -> raw.w in identical half2 order, then promotes to float per step.

inline void hrnax_unpack_i4_word(
    uint raw,
    thread half2& q04,
    thread half2& q15,
    thread half2& q26,
    thread half2& q37) {
  const uint w = raw ^ 0x88888888u;
  const uint wh = w >> 8;
  q04 = as_type<half2>((w  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  q15 = as_type<half2>((w  & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
  q26 = as_type<half2>((wh & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  q37 = as_type<half2>((wh & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
}

inline half2 hrnax_dot_i4_f16(
    const device half4* xp,
    half2 q04,
    half2 q15,
    half2 q26,
    half2 q37,
    half2 hacc) {
  const half4 xl = xp[0];
  const half4 xh = xp[1];
  hacc = fma(half2(xl.x, xh.x), q04, hacc);
  hacc = fma(half2(xl.y, xh.y), q15, hacc);
  hacc = fma(half2(xl.z, xh.z), q26, hacc);
  hacc = fma(half2(xl.w, xh.w), q37, hacc);
  return hacc;
}

inline float hrnax_t4_step_uint4_one(uint4 raw, const device half* x_ptr) {
  const device half4* xp = reinterpret_cast<const device half4*>(x_ptr);
  half2 q0, q1, q2, q3;
  half2 h2 = half2(0.0h);
  hrnax_unpack_i4_word(raw.x, q0, q1, q2, q3);
  h2 = hrnax_dot_i4_f16(xp + 0, q0, q1, q2, q3, h2);
  hrnax_unpack_i4_word(raw.y, q0, q1, q2, q3);
  h2 = hrnax_dot_i4_f16(xp + 2, q0, q1, q2, q3, h2);
  hrnax_unpack_i4_word(raw.z, q0, q1, q2, q3);
  h2 = hrnax_dot_i4_f16(xp + 4, q0, q1, q2, q3, h2);
  hrnax_unpack_i4_word(raw.w, q0, q1, q2, q3);
  h2 = hrnax_dot_i4_f16(xp + 6, q0, q1, q2, q3, h2);
  return float(h2.x) + float(h2.y);
}

inline float hrnax_t4_step_uint2_one(uint2 raw, const device half* x_ptr) {
  const device half4* xp = reinterpret_cast<const device half4*>(x_ptr);
  half2 q0, q1, q2, q3;
  half2 h2 = half2(0.0h);
  hrnax_unpack_i4_word(raw.x, q0, q1, q2, q3);
  h2 = hrnax_dot_i4_f16(xp + 0, q0, q1, q2, q3, h2);
  hrnax_unpack_i4_word(raw.y, q0, q1, q2, q3);
  h2 = hrnax_dot_i4_f16(xp + 2, q0, q1, q2, q3, h2);
  return float(h2.x) + float(h2.y);
}

template <int K_DIM>
inline float hrnax_t4_moe_dot_one(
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
    acc += hrnax_t4_step_uint4_one(raw, xp + st * 256u);
  }
  if constexpr (HAS_TAIL) {
    const uint2 raw = *reinterpret_cast<const device uint2*>(
        w_row + FULL_STEPS * 128u + sub_lane * 8u);
    acc += hrnax_t4_step_uint2_one(raw, x_row + FULL_STEPS * 256u + sub_lane * 16u);
  }

  acc += simd_shuffle_xor(acc, 1u);
  acc += simd_shuffle_xor(acc, 2u);
  acc += simd_shuffle_xor(acc, 4u);
  return acc;
}

template <int K_DIM>
inline void hrnax_t4_moe_bucket_one(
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
  const float acc = hrnax_t4_moe_dot_one<K_DIM>(x, w_row, in0, sub_lane);
  if (sub_lane == 0u && n < n_dim) {
    out[ulong(out0) * ulong(n_dim) + ulong(n)] = fma(s_val, acc + c[in0], 0.0f);
  }
}

template <int K_DIM, int R_CAP>
inline void hrnax_t4_moe_bucket_dot(
    const device half* x,
    const device uint8_t* w_row,
    const threadgroup uint* tg_in,
    uint cnt,
    uint sub_lane,
    thread float (&acc)[R_CAP]) {
  constexpr uint FULL_STEPS = uint(K_DIM / 256);
  constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);
  constexpr uint K4 = uint(K_DIM / 4);

  // Hoist per-row half4 offsets ONCE before the K loop (no tg_in reload or ulong mul inside loop).
  uint x4_off[R_CAP];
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
    half2 q0, q1, q2, q3;
    half2 h2[R_CAP];
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      h2[t] = half2(0.0h);
    }

    hrnax_unpack_i4_word(raw.x, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 8 || t < cnt) {
        h2[t] = hrnax_dot_i4_f16(x4_step + x4_off[t] + 0u, q0, q1, q2, q3, h2[t]);
      }
    }
    hrnax_unpack_i4_word(raw.y, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 8 || t < cnt) {
        h2[t] = hrnax_dot_i4_f16(x4_step + x4_off[t] + 2u, q0, q1, q2, q3, h2[t]);
      }
    }
    hrnax_unpack_i4_word(raw.z, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 8 || t < cnt) {
        h2[t] = hrnax_dot_i4_f16(x4_step + x4_off[t] + 4u, q0, q1, q2, q3, h2[t]);
      }
    }
    hrnax_unpack_i4_word(raw.w, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 8 || t < cnt) {
        h2[t] = hrnax_dot_i4_f16(x4_step + x4_off[t] + 6u, q0, q1, q2, q3, h2[t]);
        acc[t] += float(h2[t].x) + float(h2[t].y);
      }
    }
  }

  if constexpr (HAS_TAIL) {
    const uint2 raw = *reinterpret_cast<const device uint2*>(
        w_row + FULL_STEPS * 128u + sub_lane * 8u);
    const device half4* x4_tail = reinterpret_cast<const device half4*>(
        x + FULL_STEPS * 256u + sub_lane * 16u);
    half2 q0, q1, q2, q3;
    half2 h2[R_CAP];
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      h2[t] = half2(0.0h);
    }

    hrnax_unpack_i4_word(raw.x, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 8 || t < cnt) {
        h2[t] = hrnax_dot_i4_f16(x4_tail + x4_off[t] + 0u, q0, q1, q2, q3, h2[t]);
      }
    }
    hrnax_unpack_i4_word(raw.y, q0, q1, q2, q3);
    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 8 || t < cnt) {
        h2[t] = hrnax_dot_i4_f16(x4_tail + x4_off[t] + 2u, q0, q1, q2, q3, h2[t]);
        acc[t] += float(h2[t].x) + float(h2[t].y);
      }
    }
  }
}

template <int K_DIM, int R_CAP>
inline void hrnax_t4_moe_bucket_run(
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
  float acc[R_CAP];
  hrnax_t4_moe_bucket_dot<K_DIM, R_CAP>(x, w_row, tg_in, cnt, sub_lane, acc);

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

#ifdef HRNAX_T4_GUMID
template <int K_DIM>
inline void hrnax_t4_moe_bucket_one_gumid(
    const device half* x,
    const device float* c,
    const device uint8_t* w_row,
    float s_val,
    float su_val,
    uint in0,
    uint out0,
    uint n,
    uint n_dim,
    uint sub_id,
    uint sub_lane,
    float gate_cap,
    float up_cap,
    device half* mid_out) {
  const float acc = hrnax_t4_moe_dot_one<K_DIM>(x, w_row, in0, sub_lane);
  const float val = fma(s_val, acc + c[in0], 0.0f);
  const float peer = simd_shuffle_xor(val, 8u);
  if (sub_lane == 0u && (sub_id & 1u) == 0u && (n + 1u) < n_dim) {
    const uint inter = n_dim >> 1;
    const float act = hrnax_softcap_swiglu(val, peer, gate_cap, up_cap) * su_val;
    mid_out[ulong(out0) * ulong(inter) + ulong(n >> 1)] = half(act);
  }
}

template <int K_DIM, int R_CAP>
inline void hrnax_t4_moe_bucket_run_gumid(
    const device half* x,
    const device float* c,
    const device uint8_t* w_row,
    float s_val,
    float su_val,
    const threadgroup uint* tg_in,
    const threadgroup uint* tg_out,
    uint cnt,
    uint n,
    uint n_dim,
    uint sub_id,
    uint sub_lane,
    float gate_cap,
    float up_cap,
    device half* mid_out) {
  float acc[R_CAP];
  hrnax_t4_moe_bucket_dot<K_DIM, R_CAP>(x, w_row, tg_in, cnt, sub_lane, acc);

  const uint inter = n_dim >> 1;
  #pragma unroll
  for (uint t = 0u; t < uint(R_CAP); ++t) {
    if (t < cnt) {
      float d = acc[t];
      d += simd_shuffle_xor(d, 1u);
      d += simd_shuffle_xor(d, 2u);
      d += simd_shuffle_xor(d, 4u);
      const float val = fma(s_val, d + c[tg_in[t]], 0.0f);
      const float peer = simd_shuffle_xor(val, 8u);
      if (sub_lane == 0u && (sub_id & 1u) == 0u && (n + 1u) < n_dim) {
        const float act = hrnax_softcap_swiglu(val, peer, gate_cap, up_cap) * su_val;
        mid_out[ulong(tg_out[t]) * ulong(inter) + ulong(n >> 1)] = half(act);
      }
    }
  }
}
#endif

template <int K_DIM, int ROWS, typename OutT>
inline void hrnax_t4_decode_tile(
    const device half* x,
    const device float* c,
    const device uint8_t* w,
    const device half* s,
    uint m_dim,
    uint n_u,
    uint row_base,
    uint tile_x,
    uint sg,
    uint lane,
    device OutT* out) {
  constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
  constexpr uint FULL_STEPS = uint(K_DIM / 256);
  constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);
  constexpr uint K4 = uint(K_DIM / 4);

  const uint cnt = min(uint(ROWS), m_dim - row_base);
  const uint sub_id = lane >> 3;
  const uint sub_lane = lane & 7u;

  const uint n = tile_x * 16u + sg * 4u + sub_id;
  const uint n_safe = min(n, n_u - 1u);
  const float s_val = (sub_lane == 0u) ? float(s[n_safe]) : 0.0f;

  const device uint8_t* w_row = w + ulong(n_safe) * ulong(W_ROW_BYTES);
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
      if (sub_lane == 0u && n < n_u) {
        const uint m = row_base + r;
        out[ulong(m) * ulong(n_u) + ulong(n)] = OutT(fma(s_val, d + c[m], 0.0f));
      }
    }
  }
}
