// nax_matmul: written for speech-conformer.
// Metal 4 NAX dense BF16 GEMM: out[M, N] = act(x[M, K] @ w[N, K]^T) with FP32 accumulation.
// Templates: TM, TN, NSG, SILU, AT, OutT.
// Inputs: x (AT, [M, K]), w (bfloat, [N, K]), m_dim, n_dim, k_dim (I32).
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
if constexpr (!SILU && metal::is_same_v<OutT, float>) {
  using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
  TC C(reinterpret_cast<device float*>(out), dextents<int32_t, 2>(n_dim, m_dim));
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
        float v = acc[i];
        if constexpr (SILU) {
          float sig;
          if (v >= 0.0f) {
            sig = 1.0f / (1.0f + exp(-v));
          } else {
            const float e = exp(v);
            sig = e / (1.0f + e);
          }
          v = v * sig;
        }
        out[ulong(mi) * ulong(n_dim) + ulong(ni)] = static_cast<OutT>(v);
      }
    }
  }
}
