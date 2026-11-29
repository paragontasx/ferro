// From-scratch Gate N0 routed-expert prefill core: each K chunk of TK is decoded (or copied) by the
// whole threadgroup into a double-buffered threadgroup tile of exact TW values, then one
// matmul2d(TW, TW) per chunk accumulates into the same FP32 cooperative tensor (mode
// multiply_accumulate): no rescale of the accumulator anywhere ("break-free"). The format scale
// that is not per-(n, k) (NVFP4 g per matrix, MXFP8 2^(e_row - 127) per row) is applied once
// in the epilogue. One threadgroup barrier per chunk.
//
// Requires N0_FMT (0 = copy TW weights, 1 = NVFP4, 2 = MXFP8) and the MPP header.

template <typename TW>
inline ulong n0_w_row_bytes_dyn(int k_dim) {
#if N0_FMT == 1
  return ulong(k_dim / 2);
#elif N0_FMT == 2
  return ulong(k_dim);
#else
  return ulong(k_dim) * sizeof(TW);
#endif
}

inline ulong n0_s_row_bytes_dyn(int k_dim) {
#if N0_FMT == 1
  return ulong(k_dim / 16);
#elif N0_FMT == 2
  return ulong(k_dim / 32);
#else
  return 0ul;
#endif
}

template <typename TW, int TN, int TK, int NT, int SEG, bool TINY>
inline void n0_stage_chunk(const device uint8_t* w_exp, const device uint8_t* s_exp,
                           const device uint8_t* rexp_exp, int n0, int n_dim, int k_dim, int kc,
                           threadgroup TW* dst, uint tid) {
  // SEG weights (16 or 32) per work item: 16 keeps every thread busy on narrow tiles.
  constexpr uint SEG_PER_ROW = uint(TK / SEG);
  constexpr uint SEGS = uint(TN) * SEG_PER_ROW;
  constexpr uint V4 = uint(SEG / 8);  // uint4 stores per item (8 TW values each)
  const ulong wrb = n0_w_row_bytes_dyn<TW>(k_dim);
  const ulong srb = n0_s_row_bytes_dyn(k_dim);
  for (uint s = tid; s < SEGS; s += uint(NT)) {
    const uint r = s / SEG_PER_ROW;
    const uint kseg = s - r * SEG_PER_ROW;
    const int n = n0 + int(r);
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst + r * uint(TK) + kseg * uint(SEG));
    if (n < n_dim) {
      const uint k = uint(kc) * uint(TK) + kseg * uint(SEG);
      const device uint8_t* w_row = w_exp + ulong(n) * wrb;
#if N0_FMT == 0
      if (TINY) {
        continue;  // copy format, no-load ceiling: the tile keeps its zeroed contents
      }
      const device uint4* src = reinterpret_cast<const device uint4*>(w_row + ulong(k) * sizeof(TW));
      #pragma unroll
      for (uint i = 0u; i < V4; ++i) {
        d4[i] = src[i];
      }
#else
      uint4 o[4];
#if N0_FMT == 2
      const uint e_row = uint(rexp_exp[n]);
#else
      const uint e_row = 0u;
#endif
      if constexpr (SEG == 32) {
        n0_tile_seg32<TW>(w_row, s_exp + ulong(n) * srb, e_row, k, o);
      } else {
        n0_tile_seg16<TW, TINY>(w_row, s_exp + ulong(n) * srb, e_row, k, o);
      }
      #pragma unroll
      for (uint i = 0u; i < V4; ++i) {
        d4[i] = o[i];
      }
#endif
    } else {
      #pragma unroll
      for (uint i = 0u; i < V4; ++i) {
        d4[i] = uint4(0u);
      }
    }
  }
}

template <int SUB_TM, int TN, int TK, int NSG, typename TW, bool DB, int SEG, bool TINY, int PASSES>
inline void n0_prefill_tile(const device TW* x_tile, ulong plane_stride, const device uint8_t* w_exp,
                            const device uint8_t* s_exp, const device uint8_t* rexp_exp, float g_e,
                            device float* out_tile, int n0, int n_dim, int k_dim, int rows_e,
                            threadgroup TW* wt, uint tid) {
  using TA = tensor<device TW, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup TW, dextents<int32_t, 2>, tensor_inline>;
  using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(SUB_TM, TN, TK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  const int chunks = k_dim / TK;
#if N0_FMT == 0
  if (TINY) {
    for (uint i = tid; i < uint((DB ? 2 : 1) * TN * TK); i += uint(NSG * 32)) {
      wt[i] = TW(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif
  if constexpr (DB) {
    // Double buffer: decode chunk c+1 once while matmul2d runs all PASSES activation planes on chunk c.
    n0_stage_chunk<TW, TN, TK, NSG * 32, SEG, TINY>(w_exp, s_exp, rexp_exp, n0, n_dim, k_dim, 0, wt, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < chunks; ++c) {
      if (c + 1 < chunks) {
        n0_stage_chunk<TW, TN, TK, NSG * 32, SEG, TINY>(w_exp, s_exp, rexp_exp, n0, n_dim, k_dim, c + 1,
                                              wt + ((c + 1) & 1) * TN * TK, tid);
      }
      TBt B(wt + (c & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
      #pragma unroll
      for (int p = 0; p < PASSES; ++p) {
        TA Ap(const_cast<device TW*>(x_tile) + ulong(p) * plane_stride, dextents<int32_t, 2>(k_dim, rows_e));
        auto mA = Ap.slice(c * TK, 0);
        op.run(mA, B, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    // Single buffer: half the threadgroup memory (more resident threadgroups), two barriers per chunk.
    for (int c = 0; c < chunks; ++c) {
      n0_stage_chunk<TW, TN, TK, NSG * 32, SEG, TINY>(w_exp, s_exp, rexp_exp, n0, n_dim, k_dim, c, wt, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      TBt B(wt, dextents<int32_t, 2>(TK, TN));
      #pragma unroll
      for (int p = 0; p < PASSES; ++p) {
        TA Ap(const_cast<device TW*>(x_tile) + ulong(p) * plane_stride, dextents<int32_t, 2>(k_dim, rows_e));
        auto mA = Ap.slice(c * TK, 0);
        op.run(mA, B, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  TC C(out_tile, dextents<int32_t, 2>(n_dim, rows_e));
  auto mC = C.slice(n0, 0);
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      if (ni < n_dim) {
#if N0_FMT == 1
        acc[i] = acc[i] * g_e;
#elif N0_FMT == 2
        acc[i] = acc[i] * as_type<float>(uint(rexp_exp[ni]) << 23);
#endif
      }
    }
  }
  acc.store(mC);
}

template <int SUB_TM, int TN, int TK, int NSG, typename TW, bool DB, int SEG, bool TINY, int PASSES>
inline void n0_bucket_nax_tile(const device TW* x_tile, ulong plane_stride, const device uint8_t* w_exp,
                               const device uint8_t* s_exp, const device uint8_t* rexp_exp, float g_e,
                               device float* out, const threadgroup uint* tg_out,
                               int n0, int n_dim, int k_dim, int rows_e,
                               threadgroup TW* wt, uint tid) {
  using TA = tensor<device TW, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup TW, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(SUB_TM, TN, TK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  const int chunks = k_dim / TK;
  if constexpr (DB) {
    n0_stage_chunk<TW, TN, TK, NSG * 32, SEG, TINY>(w_exp, s_exp, rexp_exp, n0, n_dim, k_dim, 0, wt, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < chunks; ++c) {
      if (c + 1 < chunks) {
        n0_stage_chunk<TW, TN, TK, NSG * 32, SEG, TINY>(w_exp, s_exp, rexp_exp, n0, n_dim, k_dim, c + 1,
                                              wt + ((c + 1) & 1) * TN * TK, tid);
      }
      TBt B(wt + (c & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
      #pragma unroll
      for (int p = 0; p < PASSES; ++p) {
        TA Ap(const_cast<device TW*>(x_tile) + ulong(p) * plane_stride, dextents<int32_t, 2>(k_dim, rows_e));
        auto mA = Ap.slice(c * TK, 0);
        op.run(mA, B, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    for (int c = 0; c < chunks; ++c) {
      n0_stage_chunk<TW, TN, TK, NSG * 32, SEG, TINY>(w_exp, s_exp, rexp_exp, n0, n_dim, k_dim, c, wt, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      TBt B(wt, dextents<int32_t, 2>(TK, TN));
      #pragma unroll
      for (int p = 0; p < PASSES; ++p) {
        TA Ap(const_cast<device TW*>(x_tile) + ulong(p) * plane_stride, dextents<int32_t, 2>(k_dim, rows_e));
        auto mA = Ap.slice(c * TK, 0);
        op.run(mA, B, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      const int mi = int(idx[1]);
      if (ni < n_dim && mi < rows_e) {
        float val = acc[i];
#if N0_FMT == 1
        val = val * g_e;
#elif N0_FMT == 2
        val = val * as_type<float>(uint(rexp_exp[ni]) << 23);
#endif
        const uint slot = tg_out[mi];
        out[ulong(slot) * ulong(n_dim) + ulong(ni)] = val;
      }
    }
  }
}

// Ceiling reference: B read straight from device memory (no threadgroup staging), dynamic K.
template <int SUB_TM, int TN, int NSG, typename TW, int PASSES>
inline void n0_prefill_direct(const device TW* x_tile, ulong plane_stride, const device uint8_t* w_exp,
                              device float* out_tile, int n0, int n_dim, int k_dim, int rows_e) {
  using TA = tensor<device TW, dextents<int32_t, 2>, tensor_inline>;
  using TB = tensor<device TW, dextents<int32_t, 2>, tensor_inline>;
  using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(SUB_TM, TN, static_cast<int>(dynamic_extent), false,
                                            true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  TB B(reinterpret_cast<device TW*>(const_cast<device uint8_t*>(w_exp)),
       dextents<int32_t, 2>(k_dim, n_dim));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  #pragma unroll
  for (int p = 0; p < PASSES; ++p) {
    TA Ap(const_cast<device TW*>(x_tile) + ulong(p) * plane_stride, dextents<int32_t, 2>(k_dim, rows_e));
    op.run(Ap, mB, acc);
  }
  TC C(out_tile, dextents<int32_t, 2>(n_dim, rows_e));
  auto mC = C.slice(n0, 0);
  acc.store(mC);
}

template <int PASSES>
inline void n0_store_planes_s1(device half* dst, ulong plane, float r) {
  const half p0 = half(r);
  *dst = p0;
  if constexpr (PASSES >= 2) {
    r = r - float(p0);
    const half p1 = half(r);
    *(dst + plane) = p1;
    if constexpr (PASSES >= 3) {
      r = r - float(p1);
      *(dst + 2ul * plane) = half(r);
    }
  }
}

template <int PASSES>
inline void n0_store_planes_s1(device bfloat* dst, ulong plane, float r) {
  const bfloat p0 = bfloat(r);
  *dst = p0;
  if constexpr (PASSES >= 2) {
    r = r - float(p0);
    const bfloat p1 = bfloat(r);
    *(dst + plane) = p1;
    if constexpr (PASSES >= 3) {
      r = r - float(p1);
      *(dst + 2ul * plane) = bfloat(r);
    }
  }
}

template <int PASSES>
inline void n0_store_planes_s2(device half* dst, ulong plane, float2 r) {
  const half2 p0 = half2(r);
  *reinterpret_cast<device half2*>(dst) = p0;
  if constexpr (PASSES >= 2) {
    r = r - float2(p0);
    const half2 p1 = half2(r);
    *reinterpret_cast<device half2*>(dst + plane) = p1;
    if constexpr (PASSES >= 3) {
      r = r - float2(p1);
      *reinterpret_cast<device half2*>(dst + 2ul * plane) = half2(r);
    }
  }
}

template <int PASSES>
inline void n0_store_planes_s2(device bfloat* dst, ulong plane, float2 r) {
  const bfloat2 p0 = bfloat2(r);
  *reinterpret_cast<device bfloat2*>(dst) = p0;
  if constexpr (PASSES >= 2) {
    r = r - float2(p0);
    const bfloat2 p1 = bfloat2(r);
    *reinterpret_cast<device bfloat2*>(dst + plane) = p1;
    if constexpr (PASSES >= 3) {
      r = r - float2(p1);
      *reinterpret_cast<device bfloat2*>(dst + 2ul * plane) = bfloat2(r);
    }
  }
}

// Register-fused gate_up + soft-capped SwiGLU + multi-plane split directly into `mid_out`.
// Requires even=gate, odd=up layout (`n_dim = 2 * inter`, `TN` even) and adjacent even/odd column
// pairs in `acc[i], acc[i + 1]` (zero extra threadgroup memory, zero `gu` DRAM write, 0-ULP
// identical to `n0_prefill_tile` + `n0_mid_softcap`).
template <int SUB_TM, int TN, int TK, int NSG, typename TW, typename MidT, bool DB, int SEG,
          bool TINY, int PASSES, int MID_PASSES>
inline void n0_prefill_gumid_tile(const device TW* x_tile, ulong plane_stride,
                                  const device uint8_t* w_exp, const device uint8_t* s_exp,
                                  const device uint8_t* rexp_exp, float g_e, device MidT* mid_out,
                                  int n0, int n_dim, int k_dim, int rows_e, uint row0, uint nslots,
                                  float gcap, float ucap, threadgroup TW* wt, uint tid) {
  using TA = tensor<device TW, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup TW, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(SUB_TM, TN, TK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  const int chunks = k_dim / TK;
  if constexpr (DB) {
    n0_stage_chunk<TW, TN, TK, NSG * 32, SEG, TINY>(w_exp, s_exp, rexp_exp, n0, n_dim, k_dim, 0, wt, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < chunks; ++c) {
      if (c + 1 < chunks) {
        n0_stage_chunk<TW, TN, TK, NSG * 32, SEG, TINY>(w_exp, s_exp, rexp_exp, n0, n_dim, k_dim, c + 1,
                                              wt + ((c + 1) & 1) * TN * TK, tid);
      }
      TBt B(wt + (c & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
      #pragma unroll
      for (int p = 0; p < PASSES; ++p) {
        TA Ap(const_cast<device TW*>(x_tile) + ulong(p) * plane_stride, dextents<int32_t, 2>(k_dim, rows_e));
        auto mA = Ap.slice(c * TK, 0);
        op.run(mA, B, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    for (int c = 0; c < chunks; ++c) {
      n0_stage_chunk<TW, TN, TK, NSG * 32, SEG, TINY>(w_exp, s_exp, rexp_exp, n0, n_dim, k_dim, c, wt, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      TBt B(wt, dextents<int32_t, 2>(TK, TN));
      #pragma unroll
      for (int p = 0; p < PASSES; ++p) {
        TA Ap(const_cast<device TW*>(x_tile) + ulong(p) * plane_stride, dextents<int32_t, 2>(k_dim, rows_e));
        auto mA = Ap.slice(c * TK, 0);
        op.run(mA, B, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint inter = uint(n_dim >> 1);
  const uint j0 = uint(n0 >> 1);
  const ulong mid_plane = ulong(nslots) * ulong(inter);
  const uint16_t CAP = acc.get_capacity();
  #pragma unroll
  for (uint16_t i = 0; i < CAP; i += 4) {
    if (i + 3 < CAP && acc.is_valid_element(i)) {
      const auto idx0 = acc.get_multidimensional_index(i);
      const auto idx2 = acc.get_multidimensional_index(i + 2);
      const int ni0 = int(idx0[0]);
      const int mi0 = int(idx0[1]);
      if (mi0 < rows_e && (n0 + ni0 + 3) < n_dim
          && int(idx2[1]) == mi0 && int(idx2[0]) == ni0 + 2 && (ni0 & 3) == 0) {
#if N0_FMT == 1
        const float g0 = acc[i] * g_e;
        const float u0 = acc[i + 1] * g_e;
        const float g1 = acc[i + 2] * g_e;
        const float u1 = acc[i + 3] * g_e;
#elif N0_FMT == 2
        const int na = n0 + ni0;
        const float g0 = acc[i] * as_type<float>(uint(rexp_exp[na]) << 23);
        const float u0 = acc[i + 1] * as_type<float>(uint(rexp_exp[na + 1]) << 23);
        const float g1 = acc[i + 2] * as_type<float>(uint(rexp_exp[na + 2]) << 23);
        const float u1 = acc[i + 3] * as_type<float>(uint(rexp_exp[na + 3]) << 23);
#else
        const float g0 = acc[i];
        const float u0 = acc[i + 1];
        const float g1 = acc[i + 2];
        const float u1 = acc[i + 3];
#endif
        const float2 v = float2(
            hrnax_softcap_swiglu(g0, u0, gcap, ucap),
            hrnax_softcap_swiglu(g1, u1, gcap, ucap));
        const ulong dst_off = ulong(row0 + uint(mi0)) * ulong(inter) + ulong(j0 + uint(ni0 >> 1));
        n0_store_planes_s2<MID_PASSES>(mid_out + dst_off, mid_plane, v);
        continue;
      }
    }
    #pragma unroll
    for (uint16_t k = 0; k < 4; k += 2) {
      const uint16_t ii = i + k;
      if (ii + 1 < CAP && acc.is_valid_element(ii)) {
        const auto idx = acc.get_multidimensional_index(ii);
        const int ni = int(idx[0]);
        const int mi = int(idx[1]);
        const int na = n0 + ni;
        if (mi < rows_e && na + 1 < n_dim) {
#if N0_FMT == 1
          const float gv = acc[ii] * g_e;
          const float uv = acc[ii + 1] * g_e;
#elif N0_FMT == 2
          const float gv = acc[ii] * as_type<float>(uint(rexp_exp[na]) << 23);
          const float uv = acc[ii + 1] * as_type<float>(uint(rexp_exp[na + 1]) << 23);
#else
          const float gv = acc[ii];
          const float uv = acc[ii + 1];
#endif
          const float v = hrnax_softcap_swiglu(gv, uv, gcap, ucap);
          const ulong dst_off = ulong(row0 + uint(mi)) * ulong(inter) + ulong(j0 + uint(ni >> 1));
          n0_store_planes_s1<MID_PASSES>(mid_out + dst_off, mid_plane, v);
        }
      }
    }
  }
}
