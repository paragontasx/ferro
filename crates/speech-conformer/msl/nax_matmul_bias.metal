// nax_matmul_bias: written for speech-conformer.
// Fused Metal 4 NAX BF16 GEMM + 1D bias + optional ReLU:
//   out[M, N] = OutT(relu?(float(bias[N]) + (x[M, K] @ w[N, K]^T))).
// Templates: TM, TN, NSG, RELU, AT, OutT.
// Inputs: x (AT, [M, K]), w (bfloat, [N, K]), bias (bfloat, [N]), m_dim, n_dim, k_dim (I32).
// Output: out (OutT, [M, N]).
const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}
using TA = tensor<device AT, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
TA A(const_cast<device AT*>(x), dextents<int32_t, 2>(k_dim, m_dim));
TB B(const_cast<device bfloat*>(w), dextents<int32_t, 2>(k_dim, n_dim));
auto mA = A.slice(0, m0);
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
      float v = acc[i] + float(bias[ni]);
      if constexpr (RELU) {
        v = v > 0.0f ? v : 0.0f;
      }
      out[ulong(mi) * ulong(n_dim) + ulong(ni)] = static_cast<OutT>(v);
    }
  }
}
