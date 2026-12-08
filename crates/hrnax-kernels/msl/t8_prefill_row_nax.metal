// From-scratch T8 per-row scaled Metal 4 NAX prefill kernel (0 block breaks, dynamic_extent).
// Executes half x int8_t -> float via mpp::tensor_ops::matmul2d over full K, then applies
// per-row s[n] and per-token c[m] ONCE and stores OutT (hardware `acc.store(mC)` for float).
//
// Templates: TM (8, 16, 32, or 64), TN (64), NSG (1, 2, or 4), OutT (float/bfloat16_t/float16_t)
// Inputs: x (F16, [M, K]), c (F32, [M]), w (U8 raw int8_t, [N, K]),
//         s (F16, [N]), m_dim (I32), n_dim (I32), k_dim (I32)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/TN) * NSG * 32, ceil(M/TM), 1], group = [NSG * 32, 1, 1]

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
        acc[i] = fma(float(s[ni]), acc[i] + c[mi], 0.0f);
      }
    }
  }
  acc.store(mC);
} else if constexpr (TM == 64 && TN == 64 && NSG == 4) {
  threadgroup float tg[64 * 64];
  tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline> T(tg, extents<int32_t, 64, 64>());
  acc.store(T);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tid = thread_index_in_threadgroup;
  const int c4 = int(tid & 15u) * 4;
  const int r0 = int(tid >> 4u);
  const int ni = n0 + c4;
  if (((n_dim & 3) == 0) && (ni + 3 < n_dim)) {
    const float4 sv = float4(*reinterpret_cast<const device half4*>(s + ni));
    #pragma unroll
    for (int dr = 0; dr < 64; dr += 8) {
      const int mi = m0 + r0 + dr;
      if (mi < m_dim) {
        const float4 fv = *reinterpret_cast<const threadgroup float4*>(tg + (r0 + dr) * 64 + c4);
        const float4 ov = fma(sv, fv + float4(c[mi]), float4(0.0f));
        *reinterpret_cast<device vec<OutT, 4>*>(out + ulong(mi) * ulong(n_dim) + ulong(ni)) = vec<OutT, 4>(ov);
      }
    }
  } else {
    #pragma unroll
    for (int dr = 0; dr < 64; dr += 8) {
      const int mi = m0 + r0 + dr;
      if (mi < m_dim) {
        const float cm = c[mi];
        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
          if (ni + dc < n_dim) {
            out[ulong(mi) * ulong(n_dim) + ulong(ni + dc)] =
                OutT(fma(float(s[ni + dc]), tg[(r0 + dr) * 64 + c4 + dc] + cm, 0.0f));
          }
        }
      }
    }
  }
} else {
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      const int mi = m0 + int(idx[1]);
      if (ni < n_dim && mi < m_dim) {
        out[ulong(mi) * ulong(n_dim) + ulong(ni)] =
            OutT(fma(float(s[ni]), acc[i] + c[mi], 0.0f));
      }
    }
  }
}
