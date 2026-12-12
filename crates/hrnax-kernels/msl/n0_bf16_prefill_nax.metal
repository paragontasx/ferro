// From-scratch Gate N0 dense BF16 prefill: matmul2d(bfloat, bfloat) over full K
// (dynamic_extent), no scales. Templates: TM, TN, NSG, OutT.
// Uses direct op.run(mA, mB, mC) for OutT in {float, bfloat} (0 B TG SRAM, 0-ULP identical to
// FP32 acc + TG cast, lifting narrow-N & large-M occupancy across all tile shapes).
// Inputs: x (BF16, [M, K]), w (U8 = BF16 bits, [N, K]), m_dim, n_dim, k_dim (I32)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/TN) * NSG * 32, ceil(M/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}
using TA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
TA A(const_cast<device bfloat*>(x), dextents<int32_t, 2>(k_dim, m_dim));
TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w)), dextents<int32_t, 2>(k_dim, n_dim));
auto mA = A.slice(0, m0);
auto mB = B.slice(0, n0);
if constexpr (metal::is_same_v<OutT, float> || metal::is_same_v<OutT, bfloat>) {
  using TC = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>;
  TC C(reinterpret_cast<device OutT*>(out), dextents<int32_t, 2>(n_dim, m_dim));
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
} else {
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(mA, mB, acc);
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
