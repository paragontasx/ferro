// Clean-room Metal 4 NAX helpers for multiply-free Direct-L1 Vector Trellis prefill
// (`dl1_4b`, `dl1_3b`, `dl1_2b`, `dl1_2.5b`, `dl1_3b_fast`, `dl1_3.5b`, `dl1_4b_t12`, `dl1_4b_l13`, `dl1_4.5b`).
// Unpacks 16-weight segments directly to double-buffered threadgroup `int8_t wt[2 * TN * TK]`
// and runs `matmul2d(half | int8_t, threadgroup int8_t -> float | int32_t)`.
// Direct-L1 codes are zero-centered `int8_t` (NO `+ c_tile` mid-riser correction).

inline constexpr uint hrnax_dl1_nax_blk256_bytes(int codec) {
  return (codec == 1 || codec == 7 || codec == 8) ? 128u :
         ((codec == 2 || codec == 5) ? 96u :
         ((codec == 3) ? 64u :
         ((codec == 4) ? 80u :
         ((codec == 6) ? 112u : 144u))));
}

inline constexpr ulong hrnax_dl1_nax_row_bytes(int codec, uint k_dim) {
  return (ulong(k_dim) >> 8) * ulong(hrnax_dl1_nax_blk256_bytes(codec));
}

template <int T4_CODEC>
inline uint4 hrnax_dl1_decode_seg16_i8(
    const device uint8_t* w_row,
    uint k_off,
    const device uint8_t* dl1_lut) {
  const uint blk = k_off >> 8;
  const uint seg = (k_off & 255u) >> 4;
  constexpr uint BLK256_BYTES = hrnax_dl1_nax_blk256_bytes(T4_CODEC);
  const device uint8_t* blk_ptr = w_row + ulong(blk) * ulong(BLK256_BYTES);

  if constexpr (T4_CODEC == 3) {
    // Dl1_2b: V=4 L=11 2.0 bpw (8 KiB char4)
    constexpr uint MASK = 2047u;
    const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
    const device uint* l4 = reinterpret_cast<const device uint*>(dl1_lut);
    const uint cur = blk_u32[seg];
    const uint prev = blk_u32[(seg + 15u) & 15u];
    const uint lo32 = (cur << 16) | (prev >> 16);
    return uint4(
        l4[(lo32 >> 13) & MASK],
        l4[(cur >> 5) & MASK],
        l4[(cur >> 13) & MASK],
        l4[(cur >> 21) & MASK]);
  } else if constexpr (T4_CODEC == 2) {
    // Dl1_3b: V=2 L=12 3.0 bpw (8 KiB char2)
    constexpr uint MASK = 4095u;
    const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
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
        uint(l2[(a32 >> 10) & MASK]) | (uint(l2[b32 & MASK]) << 16),
        uint(l2[(b32 >> 6) & MASK]) | (uint(l2[(b32 >> 12) & MASK]) << 16),
        uint(l2[(b32 >> 18) & MASK]) | (uint(l2[(c32 >> 8) & MASK]) << 16),
        uint(l2[(c32 >> 14) & MASK]) | (uint(l2[(c32 >> 20) & MASK]) << 16));
  } else if constexpr (T4_CODEC == 5) {
    // Dl1_3bFast: V=2 L=10 3.0 bpw (2 KiB char2)
    constexpr uint MASK = 1023u;
    const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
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
        uint(l2[(a32 >> 12) & MASK]) | (uint(l2[(b32 >> 2) & MASK]) << 16),
        uint(l2[(b32 >> 8) & MASK]) | (uint(l2[(b32 >> 14) & MASK]) << 16),
        uint(l2[(b32 >> 20) & MASK]) | (uint(l2[(c32 >> 10) & MASK]) << 16),
        uint(l2[(c32 >> 16) & MASK]) | (uint(l2[(c32 >> 22) & MASK]) << 16));
  } else if constexpr (T4_CODEC == 1 || T4_CODEC == 7 || T4_CODEC == 8) {
    // Dl1_4b / Dl1_4bT12 (L=12, MASK=4095) & Dl1_4bL13 (L=13, MASK=8191)
    constexpr uint MASK = (T4_CODEC == 8) ? 8191u : 4095u;
    constexpr uint S0 = (T4_CODEC == 8) ? 11u : 12u;
    constexpr uint S1 = (T4_CODEC == 8) ? 3u : 4u;
    constexpr uint S2 = (T4_CODEC == 8) ? 11u : 12u;
    constexpr uint S3 = (T4_CODEC == 8) ? 19u : 20u;
    const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
    const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
    const uint w0 = blk_u32[seg * 2u];
    const uint w1 = blk_u32[seg * 2u + 1u];
    const uint prev = blk_u32[(seg * 2u + 31u) & 31u];
    const uint lo0 = (w0 << 16) | (prev >> 16);
    const uint lo1 = (w1 << 16) | (w0 >> 16);
    return uint4(
        uint(l2[(lo0 >> S0) & MASK]) | (uint(l2[(w0 >> S1) & MASK]) << 16),
        uint(l2[(w0 >> S2) & MASK]) | (uint(l2[(w0 >> S3) & MASK]) << 16),
        uint(l2[(lo1 >> S0) & MASK]) | (uint(l2[(w1 >> S1) & MASK]) << 16),
        uint(l2[(w1 >> S2) & MASK]) | (uint(l2[(w1 >> S3) & MASK]) << 16));
  } else if constexpr (T4_CODEC == 4) {
    // Dl1_2p5b: V=2 L=12 fresh=5 2.5 bpw (5 ushorts/sublane)
    constexpr uint MASK = 4095u;
    const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
    const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_ptr);
    const uint sl = seg >> 1;
    const uint hs = seg & 1u;
    const device ushort* sp = blk_u16 + sl * 5u;
    const uint s0 = uint(sp[0]);
    const uint s1 = uint(sp[1]);
    const uint s2 = uint(sp[2]);
    const uint s3 = uint(sp[3]);
    const uint s4 = uint(sp[4]);
    if (hs == 0u) {
      const uint prev16 = uint(blk_u16[(sl == 0u) ? 39u : (sl * 5u - 1u)]);
      const uint lo0 = (s0 << 16) | prev16;
      const uint lo1 = (s1 << 16) | s0;
      const uint lo2 = (s2 << 16) | s1;
      return uint4(
          uint(l2[(lo0 >> 9) & MASK]) | (uint(l2[(lo0 >> 14) & MASK]) << 16),
          uint(l2[(s0 >> 3) & MASK]) | (uint(l2[(lo1 >> 8) & MASK]) << 16),
          uint(l2[(lo1 >> 13) & MASK]) | (uint(l2[(s1 >> 2) & MASK]) << 16),
          uint(l2[(lo2 >> 7) & MASK]) | (uint(l2[(lo2 >> 12) & MASK]) << 16));
    } else {
      const uint lo3 = (s3 << 16) | s2;
      const uint lo4 = (s4 << 16) | s3;
      return uint4(
          uint(l2[(s2 >> 1) & MASK]) | (uint(l2[(lo3 >> 6) & MASK]) << 16),
          uint(l2[(lo3 >> 11) & MASK]) | (uint(l2[s3 & MASK]) << 16),
          uint(l2[(lo4 >> 5) & MASK]) | (uint(l2[(lo4 >> 10) & MASK]) << 16),
          uint(l2[(lo4 >> 15) & MASK]) | (uint(l2[(s4 >> 4) & MASK]) << 16));
    }
  } else if constexpr (T4_CODEC == 6) {
    // Dl1_3p5b: V=2 L=12 fresh=7 3.5 bpw (7 ushorts/sublane)
    constexpr uint MASK = 4095u;
    const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
    const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_ptr);
    const uint sl = seg >> 1;
    const uint hs = seg & 1u;
    const device ushort* sp = blk_u16 + sl * 7u;
    const uint s0 = uint(sp[0]);
    const uint s1 = uint(sp[1]);
    const uint s2 = uint(sp[2]);
    const uint s3 = uint(sp[3]);
    const uint s4 = uint(sp[4]);
    const uint s5 = uint(sp[5]);
    const uint s6 = uint(sp[6]);
    if (hs == 0u) {
      const uint prev16 = uint(blk_u16[(sl == 0u) ? 55u : (sl * 7u - 1u)]);
      const uint lo0 = (s0 << 16) | prev16;
      const uint lo1 = (s1 << 16) | s0;
      const uint lo2 = (s2 << 16) | s1;
      const uint lo3 = (s3 << 16) | s2;
      return uint4(
          uint(l2[(lo0 >> 11) & MASK]) | (uint(l2[(s0 >> 2) & MASK]) << 16),
          uint(l2[(lo1 >> 9) & MASK]) | (uint(l2[s1 & MASK]) << 16),
          uint(l2[(lo2 >> 7) & MASK]) | (uint(l2[(lo2 >> 14) & MASK]) << 16),
          uint(l2[(lo3 >> 5) & MASK]) | (uint(l2[(lo3 >> 12) & MASK]) << 16));
    } else {
      const uint lo4 = (s4 << 16) | s3;
      const uint lo5 = (s5 << 16) | s4;
      const uint lo6 = (s6 << 16) | s5;
      return uint4(
          uint(l2[(s3 >> 3) & MASK]) | (uint(l2[(lo4 >> 10) & MASK]) << 16),
          uint(l2[(s4 >> 1) & MASK]) | (uint(l2[(lo5 >> 8) & MASK]) << 16),
          uint(l2[(lo5 >> 15) & MASK]) | (uint(l2[(lo6 >> 6) & MASK]) << 16),
          uint(l2[(lo6 >> 13) & MASK]) | (uint(l2[(s6 >> 4) & MASK]) << 16));
    }
  } else {
    // Dl1_4p5b (T4_CODEC == 9): V=2 L=12 fresh=9 4.5 bpw (9 ushorts/sublane)
    constexpr uint MASK = 4095u;
    const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
    const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_ptr);
    const uint sl = seg >> 1;
    const uint hs = seg & 1u;
    const device ushort* sp = blk_u16 + sl * 9u;
    const uint s0 = uint(sp[0]);
    const uint s1 = uint(sp[1]);
    const uint s2 = uint(sp[2]);
    const uint s3 = uint(sp[3]);
    const uint s4 = uint(sp[4]);
    const uint s5 = uint(sp[5]);
    const uint s6 = uint(sp[6]);
    const uint s7 = uint(sp[7]);
    const uint s8 = uint(sp[8]);
    if (hs == 0u) {
      const uint prev16 = uint(blk_u16[(sl == 0u) ? 71u : (sl * 9u - 1u)]);
      const uint lo0 = (s0 << 16) | prev16;
      const uint lo1 = (s1 << 16) | s0;
      const uint lo2 = (s2 << 16) | s1;
      const uint lo3 = (s3 << 16) | s2;
      const uint lo4 = (s4 << 16) | s3;
      return uint4(
          uint(l2[(lo0 >> 13) & MASK]) | (uint(l2[(lo1 >> 6) & MASK]) << 16),
          uint(l2[(lo1 >> 15) & MASK]) | (uint(l2[(lo2 >> 8) & MASK]) << 16),
          uint(l2[(s2 >> 1) & MASK]) | (uint(l2[(lo3 >> 10) & MASK]) << 16),
          uint(l2[(s3 >> 3) & MASK]) | (uint(l2[(lo4 >> 12) & MASK]) << 16));
    } else {
      const uint lo5 = (s5 << 16) | s4;
      const uint lo6 = (s6 << 16) | s5;
      const uint lo7 = (s7 << 16) | s6;
      const uint lo8 = (s8 << 16) | s7;
      return uint4(
          uint(l2[(lo5 >> 5) & MASK]) | (uint(l2[(lo5 >> 14) & MASK]) << 16),
          uint(l2[(lo6 >> 7) & MASK]) | (uint(l2[s6 & MASK]) << 16),
          uint(l2[(lo7 >> 9) & MASK]) | (uint(l2[(s7 >> 2) & MASK]) << 16),
          uint(l2[(lo8 >> 11) & MASK]) | (uint(l2[(s8 >> 4) & MASK]) << 16));
    }
  }
}

template <int TN, int TK, int NT, int T4_CODEC>
inline void hrnax_dl1_stage_chunk(
    const device uint8_t* w_exp,
    const device uint8_t* dl1_lut,
    int n0,
    int n_dim,
    ulong row_bytes,
    int kc,
    threadgroup int8_t* dst,
    uint tid) {
  constexpr uint SEGS_PER_ROW = uint(TK / 16);
  constexpr uint TOTAL_SEGS = uint(TN) * SEGS_PER_ROW;
  const uint k_base = uint(kc * TK);
  for (uint s = tid; s < TOTAL_SEGS; s += uint(NT)) {
    const uint r = s / SEGS_PER_ROW;
    const uint kseg = s - r * SEGS_PER_ROW;
    const int n = n0 + int(r);
    threadgroup uint4* d4 =
        reinterpret_cast<threadgroup uint4*>(dst + r * uint(TK) + kseg * 16u);
    if (n < n_dim) {
      *d4 = hrnax_dl1_decode_seg16_i8<T4_CODEC>(
          w_exp + ulong(n) * row_bytes, k_base + kseg * 16u, dl1_lut);
    } else {
      *d4 = uint4(0u);
    }
  }
}

template <int SUB_TM, int TN, int TK, int NSG, int T4_CODEC, typename OutT>
inline void hrnax_dl1_run_nax_tile(
    device half* x_raw,
    const device uint8_t* w_exp,
    const device uint8_t* dl1_lut,
    device OutT* out_tile,
    const device half* s_exp,
    int n0,
    int rows_e,
    int n_dim,
    int k_dim,
    threadgroup int8_t* wt,
    uint tid) {
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  TA A(x_raw, dextents<int32_t, 2>(k_dim, rows_e));
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const ulong row_bytes = hrnax_dl1_nax_row_bytes(T4_CODEC, uint(k_dim));
  const int chunks = k_dim / TK;

  hrnax_dl1_stage_chunk<TN, TK, NSG * 32, T4_CODEC>(
      w_exp, dl1_lut, n0, n_dim, row_bytes, 0, wt, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int ch = 0; ch < chunks; ++ch) {
    if (ch + 1 < chunks) {
      hrnax_dl1_stage_chunk<TN, TK, NSG * 32, T4_CODEC>(
          w_exp, dl1_lut, n0, n_dim, row_bytes, ch + 1, wt + ((ch + 1) & 1) * TN * TK, tid);
    }
    TBt B(wt + (ch & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
    auto mA = A.slice(ch * TK, 0);
    op.run(mA, B, acc);
    if (ch + 1 < chunks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if constexpr (metal::is_same_v<OutT, float>) {
    using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    TC C(reinterpret_cast<device float*>(out_tile), dextents<int32_t, 2>(n_dim, rows_e));
    auto mC = C.slice(n0, 0);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const int ni = n0 + int(idx[0]);
        const int mi = int(idx[1]);
        if (ni < n_dim && mi < rows_e) {
          acc[i] = fma(float(s_exp[ni]), acc[i], 0.0f);
        }
      }
    }
    acc.store(mC);
  } else {
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const int ni = n0 + int(idx[0]);
        const int mi = int(idx[1]);
        if (ni < n_dim && mi < rows_e) {
          float val = fma(float(s_exp[ni]), acc[i], 0.0f);
          if constexpr (metal::is_same_v<OutT, half>) {
            val = clamp(val, -65504.0f, 65504.0f);
          }
          out_tile[ulong(mi) * ulong(n_dim) + ulong(ni)] = OutT(val);
        }
      }
    }
  }
}

// Double-narrow int8 x int8 -> int32 Direct-L1 NAX tile.
// Aliases `threadgroup int8_t wt[2 * TN * TK]` (8 KiB) OVER `tg` (up to 16 KiB) during the
// K-loop while `acc` lives in cooperative-tensor registers, keeping total TG SRAM <= 16 KiB
// (preserving 2 TGs/core occupancy on M5 Max). Direct-L1 codes are zero-centered (no + c_tile).
template <int SUB_TM, int TN, int TK, int NSG, int T4_CODEC, typename OutT>
inline void hrnax_dl1_run_i8_nax_tile(
    device int8_t* xi_raw,
    const device uint8_t* w_exp,
    const device uint8_t* dl1_lut,
    device OutT* out_tile,
    const device half* s_exp,
    const device float* sx_tile,
    int n0,
    int rows_e,
    int n_dim,
    int k_dim,
    threadgroup int32_t* tg,
    uint tid) {
  using TA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  TA A(xi_raw, dextents<int32_t, 2>(k_dim, rows_e));
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, int32_t>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0;
  }

  threadgroup int8_t* wt = reinterpret_cast<threadgroup int8_t*>(tg);
  const ulong row_bytes = hrnax_dl1_nax_row_bytes(T4_CODEC, uint(k_dim));
  const int chunks = k_dim / TK;

  hrnax_dl1_stage_chunk<TN, TK, NSG * 32, T4_CODEC>(
      w_exp, dl1_lut, n0, n_dim, row_bytes, 0, wt, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int ch = 0; ch < chunks; ++ch) {
    if (ch + 1 < chunks) {
      hrnax_dl1_stage_chunk<TN, TK, NSG * 32, T4_CODEC>(
          w_exp, dl1_lut, n0, n_dim, row_bytes, ch + 1, wt + ((ch + 1) & 1) * TN * TK, tid);
    }
    TBt B(wt + (ch & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
    auto mA = A.slice(ch * TK, 0);
    op.run(mA, B, acc);
    if (ch + 1 < chunks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Ensure all simdgroups finish reading aliased `wt` before storing `acc` into `tg`.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tensor<threadgroup int32_t, extents<int32_t, TN, SUB_TM>, tensor_inline> T(
      tg, extents<int32_t, TN, SUB_TM>());
  acc.store(T);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint NT = uint(NSG * 32);
  constexpr uint TN4 = uint(TN >> 2);
  constexpr uint TOTAL4 = uint(SUB_TM) * TN4;
  const bool aligned_n = ((n_dim & 3) == 0);
  for (uint idx4 = tid; idx4 < TOTAL4; idx4 += NT) {
    const int r = int(idx4 / TN4);
    const int c4 = int(idx4 - uint(r) * TN4) * 4;
    if (r < rows_e) {
      const int ni = n0 + c4;
      const float sxm = sx_tile[r];
      if (aligned_n && ni + 3 < n_dim) {
        const float4 sv = float4(*reinterpret_cast<const device half4*>(s_exp + ni));
        const float4 iv = float4(*reinterpret_cast<const threadgroup int4*>(tg + r * TN + c4));
        const float4 ov = sv * (iv * float4(sxm));
        *reinterpret_cast<device vec<OutT, 4>*>(out_tile + ulong(r) * ulong(n_dim) + ulong(ni)) =
            vec<OutT, 4>(ov);
      } else {
        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
          if (ni + dc < n_dim) {
            const float iv = float(tg[r * TN + c4 + dc]);
            out_tile[ulong(r) * ulong(n_dim) + ulong(ni + dc)] =
                OutT(float(s_exp[ni + dc]) * (iv * sxm));
          }
        }
      }
    }
  }
}
