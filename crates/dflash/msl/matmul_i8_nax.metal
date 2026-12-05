// ds_matmul_i8_nax: clean-room Metal 4 NAX per-row symmetric INT8 GEMM for DFlash2.
// Executes bfloat x int8_t -> float via mpp::tensor_ops::matmul2d over full IN, then applies
// per-row F16 scale s[ni] and writes BF16 output.
// When FUSED_SILU is defined as 1, fuses gate + up + BF16 SiLU-multiply into one dispatch
// (0-ULP identical to two matmul_i8_nax launches followed by ds_silu_mul).
//
// Templates: OUT, IN, TM (8 or 16), TN (64), NSG (2)
// Launch: grid = [ceil(OUT/TN) * NSG * 32, ceil(rows/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
const int m_dim = int(rows);
const int n_dim = int(OUT);
const int k_dim = int(IN);
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}

device bfloat* x_raw = const_cast<device bfloat*>(x);
using TA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;

TA A(x_raw, dextents<int32_t, 2>(k_dim, m_dim));
auto mA = A.slice(0, m0);

#if defined(FUSED_SILU) && FUSED_SILU
device int8_t* wg_raw = reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(wg));
device int8_t* wu_raw = reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(wu));
TB Bg(wg_raw, dextents<int32_t, 2>(k_dim, n_dim));
TB Bu(wu_raw, dextents<int32_t, 2>(k_dim, n_dim));
auto mBg = Bg.slice(0, n0);
auto mBu = Bu.slice(0, n0);

auto acc_g = op.template get_destination_cooperative_tensor<TA, TB, float>();
auto acc_u = op.template get_destination_cooperative_tensor<TA, TB, float>();
op.run(mA, mBg, acc_g);
op.run(mA, mBu, acc_u);

#pragma unroll
for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
  if (acc_g.is_valid_element(i)) {
    const auto idx = acc_g.get_multidimensional_index(i);
    const int ni = n0 + int(idx[0]);
    const int mi = m0 + int(idx[1]);
    if (ni < n_dim && mi < m_dim) {
      const bfloat16_t gv = bfloat16_t(acc_g[i] * float(sg[ni]));
      const bfloat16_t uv = bfloat16_t(acc_u[i] * float(su[ni]));
      const float sv = float(bfloat16_t(float(gv) * float(table[as_type<ushort>(gv)])));
      out[ulong(mi) * ulong(n_dim) + ulong(ni)] = bfloat16_t(sv * float(uv));
    }
  }
}
#else
device int8_t* w_raw = reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w));
TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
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
      y[ulong(mi) * ulong(n_dim) + ulong(ni)] = bfloat16_t(acc[i] * float(s[ni]));
    }
  }
}
#endif
