// Direct Metal 4 NAX prefill probe for half x int8_t (zero mid-riser) and half x metal_fp8_e4m3_format.
// Templates: TM (64), TN (64), NSG (4), IS_FP8 (0 = int8_t, 1 = metal_fp8_e4m3_format)
// Inputs: x (F16 [M, K]), w (U8 [N, K]), s (F16 [N]), m_dim (I32), n_dim (I32), k_dim (I32)
// Output: out (F32 [M, N])
// Launch: grid = [ceil(N/TN) * NSG * 32, ceil(M/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}

using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;

TA A(const_cast<device half*>(x), dextents<int32_t, 2>(k_dim, m_dim));
TC C(out, dextents<int32_t, 2>(n_dim, m_dim));
auto mA = A.slice(0, m0);
auto mC = C.slice(n0, m0);

if constexpr (IS_FP8 == 1) {
  using TB = tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
  TB B(
      const_cast<device uint8_t*>(w),
      dextents<int32_t, 2>(k_dim, n_dim));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(mA, mB, acc);
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      const int mi = m0 + int(idx[1]);
      if (ni < n_dim && mi < m_dim) {
        acc[i] = float(s[ni]) * acc[i];
      }
    }
  }
  acc.store(mC);
} else {
  using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  TB B(
      reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w)),
      dextents<int32_t, 2>(k_dim, n_dim));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(mA, mB, acc);
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      const int mi = m0 + int(idx[1]);
      if (ni < n_dim && mi < m_dim) {
        acc[i] = float(s[ni]) * acc[i];
      }
    }
  }
  acc.store(mC);
}
