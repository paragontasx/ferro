// Clean-room helpers for double-narrow INT8-activation Metal 4 NAX prefill:
// - hrnax_t6_u2_row_sum / hrnax_t6_u2_sum4: inline L1-cached SWAR 2-bit row sums (0 DRAM, 0 TG)
// - hrnax_moe_i8_direct_tile: int8_t x (int8_t | int4b_format) -> int32_t -> <=16 KiB TG store
// - hrnax_moe_i8_t6_tile: algebraic 4*(int8_t x int4b) + (uint8_t x uint2b) - 128*u2_sum reusing
//   ONE <=16 KiB TG tile across both NAX passes (preserves 2 TGs/core occupancy on M5 Max!).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

inline int hrnax_t6_u2_row_sum(const device uint8_t* w_lo, int row, int n_dim, int k_dim) {
  if (row >= n_dim) {
    return 0;
  }
  // k_dim is always a multiple of 128 => k_dim/4 bytes is a multiple of 32 bytes (= 2 uint4s).
  const uint k_u4 = uint(k_dim) >> 6;
  const device uint4* p =
      reinterpret_cast<const device uint4*>(w_lo + ulong(row) * ulong(uint(k_dim) >> 2));
  int total = 0;
  uint i = 0u;
  while (i < k_u4) {
    uint4 acc_b = uint4(0u);
    // Up to 16 uint4s per chunk => max byte sum = 16 * 12 = 192 <= 255 (overflow-free).
    const uint end = min(i + 16u, k_u4);
    for (; i < end; ++i) {
      const uint4 w = p[i];
      const uint4 a = (w & 0x33333333u) + ((w >> 2) & 0x33333333u);
      acc_b += (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    }
    const uint4 sb = (acc_b & 0x00FF00FFu) + ((acc_b >> 8) & 0x00FF00FFu);
    const uint4 sc = (sb & 0xFFFFu) + (sb >> 16);
    total += int(sc.x + sc.y + sc.z + sc.w);
  }
  return total;
}

// Intra-simdgroup helper computing int4 u2_sum for columns [n0 + c4 .. n0 + c4 + 3],
// where c4 = (tid & 15) * 4 (constant for thread `tid` when TN == 64 and NT is a multiple of 16).
// Each thread sums only 2 L1-cached rows and exchanges the other 2 with lane ^ 16.
inline int4 hrnax_t6_u2_sum4(
    const device uint8_t* w_lo, int n0, int c4, int n_dim, int k_dim, uint tid) {
  const uint pair_half = (tid >> 4) & 1u;
  const int rbase = n0 + c4 + int(pair_half << 1);
  const int s0 = hrnax_t6_u2_row_sum(w_lo, rbase, n_dim, k_dim);
  const int s1 = hrnax_t6_u2_row_sum(w_lo, rbase + 1, n_dim, k_dim);
  const int p0 = simd_shuffle_xor(s0, 16);
  const int p1 = simd_shuffle_xor(s1, 16);
  return (pair_half == 0u) ? int4(s0, s1, p0, p1) : int4(p0, p1, s0, s1);
}

template <int SUB_TM, int TN, int NSG, typename TB, typename OutT, bool ADD_C = true>
inline void hrnax_moe_i8_direct_tile(
    device int8_t* xi_raw,
    TB B,
    device OutT* out_tile,
    const device half* s_exp,
    const device float* sx_tile,
    const device float* c_tile,
    int n0,
    int n_dim,
    int k_dim,
    int rows_e,
    threadgroup int32_t* tg,
    uint tid) {
  using TA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, static_cast<int>(dynamic_extent), false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  TA A(xi_raw, dextents<int32_t, 2>(k_dim, rows_e));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, int32_t>();
  op.run(A, mB, acc);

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
      const float cm = c_tile[r];
      if (aligned_n && ni + 3 < n_dim) {
        const float4 sv = float4(*reinterpret_cast<const device half4*>(s_exp + ni));
        const float4 iv = float4(*reinterpret_cast<const threadgroup int4*>(tg + r * TN + c4));
        const float4 ov = ADD_C ? (sv * fma(iv, float4(sxm), float4(cm))) : (sv * (iv * float4(sxm)));
        *reinterpret_cast<device vec<OutT, 4>*>(out_tile + ulong(r) * ulong(n_dim) + ulong(ni)) =
            vec<OutT, 4>(ov);
      } else {
        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
          if (ni + dc < n_dim) {
            const float iv = float(tg[r * TN + c4 + dc]);
            const float scaled = ADD_C ? fma(iv, sxm, cm) : (iv * sxm);
            out_tile[ulong(r) * ulong(n_dim) + ulong(ni + dc)] =
                OutT(float(s_exp[ni + dc]) * scaled);
          }
        }
      }
    }
  }
}

template <int SUB_TM, int TN, int NSG, typename OutT>
inline void hrnax_moe_i8_t6_tile(
    device int8_t* xi_raw,
    device uint8_t* xu_raw,
    device uint8_t* w_hi,
    device uint8_t* w_lo,
    device OutT* out_tile,
    const device half* s_exp,
    const device float* sx_tile,
    const device float* c_tile,
    int n0,
    int n_dim,
    int k_dim,
    int rows_e,
    threadgroup int32_t* tg,
    uint tid) {
  using TAi = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  using TAu = tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline>;
  using TB4 = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
  using TB2 = tensor<device metal::uint2b_format, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, static_cast<int>(dynamic_extent), false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  TAi Ai(xi_raw, dextents<int32_t, 2>(k_dim, rows_e));
  TB4 B4(w_hi, dextents<int32_t, 2>(k_dim, n_dim));
  auto mB4 = B4.slice(0, n0);
  auto acc4 = op.template get_destination_cooperative_tensor<TAi, TB4, int32_t>();
  op.run(Ai, mB4, acc4);

  tensor<threadgroup int32_t, extents<int32_t, TN, SUB_TM>, tensor_inline> T(
      tg, extents<int32_t, TN, SUB_TM>());
  acc4.store(T);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint NT = uint(NSG * 32);
  constexpr uint TN4 = uint(TN >> 2);
  constexpr uint TOTAL4 = uint(SUB_TM) * TN4;
  constexpr uint ITERS = (TOTAL4 + NT - 1u) / NT;

  int4 v4[ITERS];
  #pragma unroll
  for (uint k = 0u; k < ITERS; ++k) {
    const uint idx4 = tid + k * NT;
    if (idx4 < TOTAL4) {
      v4[k] = *reinterpret_cast<const threadgroup int4*>(tg + idx4 * 4u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  TAu Au(xu_raw, dextents<int32_t, 2>(k_dim, rows_e));
  TB2 B2(w_lo, dextents<int32_t, 2>(k_dim, n_dim));
  auto mB2 = B2.slice(0, n0);
  auto acc2 = op.template get_destination_cooperative_tensor<TAu, TB2, int32_t>();
  op.run(Au, mB2, acc2);
  acc2.store(T);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int c4 = int(tid & 15u) * 4;
  const int ni = n0 + c4;
  const int4 u2_shift = hrnax_t6_u2_sum4(w_lo, n0, c4, n_dim, k_dim, tid) << 7;
  const bool aligned_n = ((n_dim & 3) == 0) && (ni + 3 < n_dim);
  const float4 sv = aligned_n ? float4(*reinterpret_cast<const device half4*>(s_exp + ni)) : float4(0.0f);

  #pragma unroll
  for (uint k = 0u; k < ITERS; ++k) {
    const uint idx4 = tid + k * NT;
    if (idx4 < TOTAL4) {
      const int r = int(idx4 / TN4);
      if (r < rows_e) {
        const float sxm = sx_tile[r];
        const float cm = c_tile[r];
        const int4 v2 = *reinterpret_cast<const threadgroup int4*>(tg + idx4 * 4u);
        if (aligned_n) {
          const float4 iv = float4((v4[k] << 2) + v2 - u2_shift);
          const float4 ov = sv * fma(iv, float4(sxm), float4(cm));
          *reinterpret_cast<device vec<OutT, 4>*>(out_tile + ulong(r) * ulong(n_dim) + ulong(ni)) =
              vec<OutT, 4>(ov);
        } else {
          #pragma unroll
          for (int dc = 0; dc < 4; ++dc) {
            if (ni + dc < n_dim) {
              const int qdot = (v4[k][dc] << 2) + v2[dc] - u2_shift[dc];
              out_tile[ulong(r) * ulong(n_dim) + ulong(ni + dc)] =
                  OutT(float(s_exp[ni + dc]) * fma(float(qdot), sxm, cm));
            }
          }
        }
      }
    }
  }
}
