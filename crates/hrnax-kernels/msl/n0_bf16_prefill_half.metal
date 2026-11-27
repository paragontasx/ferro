// From-scratch dense BF16 prefill over PASSES half activation planes (n0_half_split):
// out = sum_p matmul2d(plane_p [half], W [bfloat]) accumulated in one FP32 cooperative tensor,
// stored once. PASSES = 1 is exact for F16 activations (no split needed); PASSES = 2 gives
// 22-bit FP32 precision (rel_rms ~ 2e-7 vs FP64) with 33% fewer GEMMs than 3 bfloat planes.
//
// Templates: TM, TN, NSG, PASSES, OutT
// Inputs: planes (F16, [PASSES, M, K]), w (U8 = BF16 bits, [N, K]), m_dim, n_dim, k_dim (I32)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/TN) * NSG * 32, ceil(M/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}
using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    PASSES == 1 ? matmul2d_descriptor::mode::multiply
                : matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;
TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w)), dextents<int32_t, 2>(k_dim, n_dim));
auto mB = B.slice(0, n0);
const ulong plane = ulong(m_dim) * ulong(k_dim);
auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
if constexpr (PASSES == 1) {
  TA A0(const_cast<device half*>(planes), dextents<int32_t, 2>(k_dim, m_dim));
  auto mA = A0.slice(0, m0);
  op.run(mA, mB, acc);
} else {
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  #pragma unroll
  for (int p = 0; p < PASSES; ++p) {
    TA Ap(const_cast<device half*>(planes) + ulong(p) * plane, dextents<int32_t, 2>(k_dim, m_dim));
    auto mA = Ap.slice(0, m0);
    op.run(mA, mB, acc);
  }
}
if constexpr (metal::is_same_v<OutT, float>) {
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
        out[ulong(mi) * ulong(n_dim) + ulong(ni)] = OutT(acc[i]);
      }
    }
  }
}
