// From-scratch T8 per-row scaled Metal 4 NAX prefill/batched-decode kernel with fused column cut
// (`0..keep_cols`, passed as `n_dim`) and optional FP32 tanh logit softcapping (`tanh(v / cap) * cap`).
//
// Templates: TM (8, 16, 32, or 64), TN (64), NSG (1, 2, or 4), OutT (float/bfloat16_t/float16_t)
// Inputs: x (F16, [M, K]), c (F32, [M]), w (U8 raw int8_t, [N, K]),
//         s (F16, [N]), m_dim (I32), n_dim (I32 = keep_cols), k_dim (I32), cap (F32)
// Output: out (OutT, [M, keep_cols])
// Launch: grid = [ceil(keep_cols/TN) * NSG * 32, ceil(M/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}

device half* x_raw = const_cast<device half*>(x);
device int8_t* w_raw = reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w));

using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;

TA A(x_raw, dextents<int32_t, 2>(k_dim, m_dim));
TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
auto mA = A.slice(0, m0);
auto mB = B.slice(0, n0);

auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
op.run(mA, mB, acc);

if constexpr (metal::is_same_v<OutT, float>) {
  using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
  TC C(reinterpret_cast<device float*>(out), dextents<int32_t, 2>(n_dim, m_dim));
  auto mC = C.slice(n0, m0);
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      const int mi = m0 + int(idx[1]);
      if (ni < n_dim && mi < m_dim) {
        const float v = fma(float(s[ni]), acc[i] + c[mi], 0.0f);
        acc[i] = (cap > 0.0f) ? (metal::precise::tanh(v / cap) * cap) : v;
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
        const float v = fma(float(s[ni]), acc[i] + c[mi], 0.0f);
        const float sv = (cap > 0.0f) ? (metal::precise::tanh(v / cap) * cap) : v;
        out[ulong(mi) * ulong(n_dim) + ulong(ni)] = OutT(sv);
      }
    }
  }
}
