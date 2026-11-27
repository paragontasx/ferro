// From-scratch T8 per-row SIMD helpers for dense decode/verify (single & multi-linear)
// and routed MoE decode (Candidate B T8 expert layers).
// Strict 0-ULP row invariance across ROWS / R_CAP = 1 / 2 / 4 / 8 / 16.

template <int K_DIM, int ROWS, typename OutT>
inline void hrnax_t8_decode_tile(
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
  constexpr uint STEPS = uint(K_DIM / 128);
  constexpr uint K4 = uint(K_DIM / 4);
  const uint sub_id = lane >> 3;
  const uint sub_lane = lane & 7u;

  const uint n = tile_x * 16u + sg * 4u + sub_id;
  const uint n_safe = min(n, n_u - 1u);
  const float s_val = (sub_lane == 0u) ? float(s[n_safe]) : 0.0f;

  const device uint8_t* wp = w + ulong(n_safe) * ulong(K_DIM) + ulong(sub_lane * 16u);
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
    if (sub_lane == 0u && n < n_u) {
      out[ulong(row_base) * ulong(n_u) + ulong(n)] =
          OutT(fma(s_val, acc + c[row_base], 0.0f));
    }
    return;
  }

  const uint cnt = min(uint(ROWS), m_dim - row_base);
  const device half4* x4_base = reinterpret_cast<const device half4*>(x_base);
  float acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    acc[r] = 0.0f;
  }

  if (cnt == uint(ROWS)) {
    // Full-tile fast path (M = 2, 4, 8, 16): zero x4_off registers, compile-time r * K4 strides.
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
    // Partial-tile path (M = 3, 5, 6, 7, 9..15): clamped offsets keep K-loop branchless.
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
      if (sub_lane == 0u && n < n_u) {
        const uint m = row_base + r;
        out[ulong(m) * ulong(n_u) + ulong(n)] = OutT(fma(s_val, d + c[m], 0.0f));
      }
    }
  }
}

template <int K_DIM, int ROWS, typename OutT>
inline void hrnax_t8_decode_tile_softcap(
    const device half* x,
    const device float* c,
    const device uint8_t* w,
    const device half* s,
    uint m_dim,
    uint keep_u,
    float cap,
    uint row_base,
    uint tile_x,
    uint sg,
    uint lane,
    device OutT* out) {
  constexpr uint STEPS = uint(K_DIM / 128);
  constexpr uint K4 = uint(K_DIM / 4);
  const uint sub_id = lane >> 3;
  const uint sub_lane = lane & 7u;

  const uint n = tile_x * 16u + sg * 4u + sub_id;
  const uint n_safe = min(n, keep_u - 1u);
  const float s_val = (sub_lane == 0u) ? float(s[n_safe]) : 0.0f;

  const device uint8_t* wp = w + ulong(n_safe) * ulong(K_DIM) + ulong(sub_lane * 16u);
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
    if (sub_lane == 0u && n < keep_u) {
      const float v = fma(s_val, acc + c[row_base], 0.0f);
      out[ulong(row_base) * ulong(keep_u) + ulong(n)] = OutT(metal::precise::tanh(v / cap) * cap);
    }
    return;
  }

  const uint cnt = min(uint(ROWS), m_dim - row_base);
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
      if (sub_lane == 0u && n < keep_u) {
        const uint m = row_base + r;
        const float v = fma(s_val, d + c[m], 0.0f);
        out[ulong(m) * ulong(keep_u) + ulong(n)] = OutT(metal::precise::tanh(v / cap) * cap);
      }
    }
  }
}

template <int K_DIM>
inline float hrnax_t8_moe_dot_one(
    const device half* x,
    const device uint8_t* w_row,
    uint in0,
    uint sub_lane) {
  constexpr uint STEPS = uint(K_DIM / 128);
  const device uint8_t* wp = w_row + sub_lane * 16u;
  const device half* x_row = x + ulong(in0) * ulong(K_DIM) + ulong(sub_lane * 16u);
  float acc = 0.0f;

  #pragma unroll 2
  for (uint st = 0u; st < STEPS; ++st) {
    const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
    const half4 w0 = half4(as_type<char4>(raw.x));
    const half4 w1 = half4(as_type<char4>(raw.y));
    const half4 w2 = half4(as_type<char4>(raw.z));
    const half4 w3 = half4(as_type<char4>(raw.w));
    const device half4* xp = reinterpret_cast<const device half4*>(x_row + st * 128u);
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
  return acc;
}

template <int K_DIM>
inline void hrnax_t8_moe_bucket_one(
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
  const float acc = hrnax_t8_moe_dot_one<K_DIM>(x, w_row, in0, sub_lane);
  if (sub_lane == 0u && n < n_dim) {
    out[ulong(out0) * ulong(n_dim) + ulong(n)] = fma(s_val, acc + c[in0], 0.0f);
  }
}

template <int K_DIM, int R_CAP>
inline void hrnax_t8_moe_bucket_run(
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
    const half4 w0 = half4(as_type<char4>(raw.x));
    const half4 w1 = half4(as_type<char4>(raw.y));
    const half4 w2 = half4(as_type<char4>(raw.z));
    const half4 w3 = half4(as_type<char4>(raw.w));
    const device half4* x4_step = x4_base + st * 32u;

    #pragma unroll
    for (uint t = 0u; t < uint(R_CAP); ++t) {
      if (R_CAP <= 4 || t < cnt) {
        const device half4* xp = x4_step + x4_off[t];
        half4 h4 = half4(0.0h);
        h4 = fma(xp[0], w0, h4);
        h4 = fma(xp[1], w1, h4);
        h4 = fma(xp[2], w2, h4);
        h4 = fma(xp[3], w3, h4);
        acc[t] += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));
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
