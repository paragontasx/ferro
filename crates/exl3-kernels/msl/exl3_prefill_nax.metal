// Decode-Once Stage B: Metal 4 NAX prefill matmul2d.
// Computes Z[M, N] = X_rot[M, K] @ W_T[N, K]^T (and optionally fuses Y = H128(Z) * svh[N]).
//
// Template params:
//   TM (64 or 32)
//   TN (64 or 128)
//   NSG (4)
//   IS_FP8 (0 = device half W_T, 1 = device metal_fp8_e4m3_format W_T)
//   FUSE_H128_OUT (0 = store Z directly, 1 = requires TN==128 and svh != null, stages H128(Z) * svh)

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;

TA A((device half*)x_rot, dextents<int32_t, 2>(k_dim, m_dim));
auto mA = A.slice(0, m0);

if constexpr (IS_FP8 == 1) {
  using TB = tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
  TB B(
      (device uint8_t*)w_t,
      dextents<int32_t, 2>(k_dim, n_dim));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(mA, mB, acc);

  if constexpr (FUSE_H128_OUT == 0) {
    if constexpr (metal::is_same_v<OutT, float>) {
      TC C((device float*)out, dextents<int32_t, 2>(n_dim, m_dim));
      auto mC = C.slice(n0, m0);
      acc.store(mC);
    } else {
      #pragma unroll
      for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = acc.get_multidimensional_index(i);
          const int ni = n0 + int(idx[0]);
          const int mi = m0 + int(idx[1]);
          if (ni < n_dim && mi < m_dim) {
            out[ulong(mi) * ulong(n_dim) + ulong(ni)] = OutT(acc[i]);
          }
        }
      }
    }
  } else {
    threadgroup float tg_z[32][132];
    const int valid_m = min(TM, m_dim - m0);
    for (int row_base = 0; row_base < valid_m; row_base += 32) {
      #pragma unroll
      for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = acc.get_multidimensional_index(i);
          const int mi = int(idx[1]);
          if (mi >= row_base && mi < row_base + 32) {
            tg_z[mi - row_base][int(idx[0])] = acc[i];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int valid_rows = min(32, valid_m - row_base);
      const half4 sv = *(const device half4*)(svh + uint(n0) + lane * 4u);
      for (int r = int(sg); r < valid_rows; r += NSG) {
        float4 v = *(const threadgroup float4*)(&tg_z[r][lane * 4u]);
        exl3_h128_sg(v, lane);
        v *= float4(sv);
        const ulong dst_off = ulong(m0 + row_base + r) * ulong(n_dim) + ulong(n0) + ulong(lane * 4u);
        if constexpr (metal::is_same_v<OutT, half>) {
          *(device half4*)(out + dst_off) = half4(v);
        } else if constexpr (metal::is_same_v<OutT, float>) {
          *(device float4*)(out + dst_off) = v;
        } else {
          device OutT* op = out + dst_off;
          op[0] = OutT(v.x);
          op[1] = OutT(v.y);
          op[2] = OutT(v.z);
          op[3] = OutT(v.w);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
} else {
  using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  TB B(
      (device half*)w_t,
      dextents<int32_t, 2>(k_dim, n_dim));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(mA, mB, acc);

  if constexpr (FUSE_H128_OUT == 0) {
    if constexpr (metal::is_same_v<OutT, float>) {
      TC C((device float*)out, dextents<int32_t, 2>(n_dim, m_dim));
      auto mC = C.slice(n0, m0);
      acc.store(mC);
    } else {
      #pragma unroll
      for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = acc.get_multidimensional_index(i);
          const int ni = n0 + int(idx[0]);
          const int mi = m0 + int(idx[1]);
          if (ni < n_dim && mi < m_dim) {
            out[ulong(mi) * ulong(n_dim) + ulong(ni)] = OutT(acc[i]);
          }
        }
      }
    }
  } else {
    threadgroup float tg_z[32][132];
    const int valid_m = min(TM, m_dim - m0);
    for (int row_base = 0; row_base < valid_m; row_base += 32) {
      #pragma unroll
      for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = acc.get_multidimensional_index(i);
          const int mi = int(idx[1]);
          if (mi >= row_base && mi < row_base + 32) {
            tg_z[mi - row_base][int(idx[0])] = acc[i];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int valid_rows = min(32, valid_m - row_base);
      const half4 sv = *(const device half4*)(svh + uint(n0) + lane * 4u);
      for (int r = int(sg); r < valid_rows; r += NSG) {
        float4 v = *(const threadgroup float4*)(&tg_z[r][lane * 4u]);
        exl3_h128_sg(v, lane);
        v *= float4(sv);
        const ulong dst_off = ulong(m0 + row_base + r) * ulong(n_dim) + ulong(n0) + ulong(lane * 4u);
        if constexpr (metal::is_same_v<OutT, half>) {
          *(device half4*)(out + dst_off) = half4(v);
        } else if constexpr (metal::is_same_v<OutT, float>) {
          *(device float4*)(out + dst_off) = v;
        } else {
          device OutT* op = out + dst_off;
          op[0] = OutT(v.x);
          op[1] = OutT(v.y);
          op[2] = OutT(v.z);
          op[3] = OutT(v.w);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
