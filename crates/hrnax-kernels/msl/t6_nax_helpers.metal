// Clean-room Metal 4 NAX helpers for T6 (4*q_hi(i4) + q_lo(u2)) and contiguous SplitT8T6T4 prefill.
//
// T6 NAX prefill cooperatively unpacks (w_hi, w_lo) -> exact signed int8_t q6 in [-32, 31] into a
// double-buffered threadgroup tile `wt[2][TN * TK]` (TN=64, TK=64 -> 8 KiB total TG SRAM) and runs
// a single native Metal 4 NAX `matmul2d(half, threadgroup int8_t -> float)` per K-chunk in
// multiply_accumulate mode (0 block breaks, single scale/mid-riser epilogue).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

inline uint hrnax_t6_pack_char4(uint hi16, uint lo8) {
  // Pure 32-bit SWAR unpack of 4 signed 4-bit q_hi + 4 unsigned 2-bit q_lo -> 4 signed int8_t.
  // Bit 5 of each packed 6-bit value is already the 2's-complement sign bit of q6 = 4*q_hi + q_lo.
  const uint h_even = ((hi16 & 0x000Fu) << 2) | ((hi16 & 0x0F00u) << 10);
  const uint h_odd = ((hi16 & 0x00F0u) << 6) | ((hi16 & 0xF000u) << 14);
  const uint l_all = (lo8 & 0x03u)
                     | ((lo8 & 0x0Cu) << 6)
                     | ((lo8 & 0x30u) << 12)
                     | ((lo8 & 0xC0u) << 18);
  const uint u = h_even | h_odd | l_all;
  const uint s5 = u & 0x20202020u;
  return u | (s5 << 1) | (s5 << 2);
}

template <int TN, int TK, int NT>
inline void hrnax_t6_stage_chunk(
    const device uint8_t* w_hi,
    const device uint8_t* w_lo,
    int n0,
    int n_dim,
    int k_dim,
    int kc,
    threadgroup int8_t* dst,
    uint tid) {
  // 16 weights per work item (8 B from w_hi as uint2, 4 B from w_lo as uint -> uint4 of 16 int8).
  constexpr uint SEGS_PER_ROW = uint(TK / 16);
  constexpr uint TOTAL_SEGS = uint(TN) * SEGS_PER_ROW;
  const ulong hi_rb = ulong(k_dim / 2);
  const ulong lo_rb = ulong(k_dim / 4);
  for (uint s = tid; s < TOTAL_SEGS; s += uint(NT)) {
    const uint r = s / SEGS_PER_ROW;
    const uint kseg = s - r * SEGS_PER_ROW;
    const int n = n0 + int(r);
    threadgroup uint4* d4 =
        reinterpret_cast<threadgroup uint4*>(dst + r * uint(TK) + kseg * 16u);
    if (n < n_dim) {
      const ulong k0 = ulong(kc) * ulong(TK) + ulong(kseg) * 16ul;
      const uint2 hi_w = *reinterpret_cast<const device uint2*>(
          w_hi + ulong(n) * hi_rb + (k0 >> 1));
      const uint lo_w = *reinterpret_cast<const device uint*>(
          w_lo + ulong(n) * lo_rb + (k0 >> 2));
      *d4 = uint4(
          hrnax_t6_pack_char4(hi_w.x & 0xFFFFu, lo_w & 0xFFu),
          hrnax_t6_pack_char4(hi_w.x >> 16, (lo_w >> 8) & 0xFFu),
          hrnax_t6_pack_char4(hi_w.y & 0xFFFFu, (lo_w >> 16) & 0xFFu),
          hrnax_t6_pack_char4(hi_w.y >> 16, (lo_w >> 24) & 0xFFu));
    } else {
      *d4 = uint4(0u);
    }
  }
}

template <int SUB_TM, int TN, int TK, int NSG, typename OutT>
inline void hrnax_t6_run_nax_tile(
    device half* x_raw,
    const device uint8_t* w_hi,
    const device uint8_t* w_lo,
    device OutT* out_tile,
    const device half* s_exp,
    const device float* c_tile,
    int m0,
    int n0,
    int m_dim,
    int n_dim,
    int k_dim,
    threadgroup int8_t* wt,
    uint tid) {
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  TA A(x_raw, dextents<int32_t, 2>(k_dim, m_dim));
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const int chunks = k_dim / TK;
  hrnax_t6_stage_chunk<TN, TK, NSG * 32>(w_hi, w_lo, n0, n_dim, k_dim, 0, wt, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int ch = 0; ch < chunks; ++ch) {
    if (ch + 1 < chunks) {
      hrnax_t6_stage_chunk<TN, TK, NSG * 32>(
          w_hi, w_lo, n0, n_dim, k_dim, ch + 1, wt + ((ch + 1) & 1) * TN * TK, tid);
    }
    TBt B(wt + (ch & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
    auto mA = A.slice(ch * TK, m0);
    op.run(mA, B, acc);
    if (ch + 1 < chunks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if constexpr (metal::is_same_v<OutT, float>) {
    using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    TC C(reinterpret_cast<device float*>(out_tile), dextents<int32_t, 2>(n_dim, m_dim));
    auto mC = C.slice(n0, m0);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const int ni = n0 + int(idx[0]);
        const int mi = m0 + int(idx[1]);
        if (ni < n_dim && mi < m_dim) {
          acc[i] = fma(float(s_exp[ni]), acc[i] + c_tile[mi], 0.0f);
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
        const int mi = m0 + int(idx[1]);
        if (ni < n_dim && mi < m_dim) {
          float val = fma(float(s_exp[ni]), acc[i] + c_tile[mi], 0.0f);
          if constexpr (metal::is_same_v<OutT, half>) {
            val = clamp(val, -65504.0f, 65504.0f);
          }
          out_tile[ulong(mi) * ulong(n_dim) + ulong(ni)] = OutT(val);
        }
      }
    }
  }
}

template <int SUB_TM, int TN, int NSG, typename TB, typename OutT>
inline void hrnax_split_run_direct_nax_tile(
    device half* x_raw,
    TB B,
    device OutT* out_tile,
    const device half* s_exp,
    const device float* c_tile,
    int n0,
    int n_dim,
    int k_dim,
    int rows_e) {
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, static_cast<int>(dynamic_extent), false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  TA A(x_raw, dextents<int32_t, 2>(k_dim, rows_e));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(A, mB, acc);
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
          acc[i] = fma(float(s_exp[ni]), acc[i] + c_tile[mi], 0.0f);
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
          float val = fma(float(s_exp[ni]), acc[i] + c_tile[mi], 0.0f);
          if constexpr (metal::is_same_v<OutT, half>) {
            val = clamp(val, -65504.0f, 65504.0f);
          }
          out_tile[ulong(mi) * ulong(n_dim) + ulong(ni)] = OutT(val);
        }
      }
    }
  }
}
