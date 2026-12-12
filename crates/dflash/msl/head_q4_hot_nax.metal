// ds_head_q4_hot_nax: clean-room Metal 4 NAX per-row mid-riser Q4 hot-vocab draft head.
// Reads packed U8 weights [OUT, IN / 2] (low nibble = even col, high nibble = odd col;
// w_q = s * (float(nibble) - 7.5f)), F16 scales [OUT], and InT (half or bfloat) activations
// [rows, IN]; writes FP32 [rows, OUT] via matmul2d(InT, uint4b_format) -> float, subtracting
// 7.5f * sum_k x[m, k] per row before scaling by s[ni].
//
// Templates: OUT, IN, TM (8 or 16), TN (64), NSG (2), HAS_BIAS (bool), InT (float16_t / bfloat16_t)
// Launch: grid = [ceil(OUT/TN) * NSG * 32, ceil(rows/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
const int m_dim = int(rows);
const int n_dim = int(OUT);
const int k_dim = int(IN);
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}

threadgroup float tg_bias[HAS_BIAS ? 1 : TM];
if constexpr (!HAS_BIAS) {
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const int rows_e = min(TM, m_dim - m0);
  for (int r = int(sg); r < rows_e; r += NSG) {
    float sum = 0.0f;
    if constexpr ((uint(IN) % 4u) == 0u) {
      constexpr uint IN4 = uint(IN) / 4u;
      const device vec<InT, 4>* xr =
          reinterpret_cast<const device vec<InT, 4>*>(x + size_t(m0 + r) * uint(IN));
      for (uint k = lane; k < IN4; k += 32u) {
        const float4 xv = float4(xr[k]);
        sum += xv.x + xv.y + xv.z + xv.w;
      }
    } else {
      const device InT* xr = x + size_t(m0 + r) * uint(IN);
      for (uint k = lane; k < uint(IN); k += 32u) {
        sum += float(xr[k]);
      }
    }
    const float rsum = simd_sum(sum);
    if (lane == 0u) {
      tg_bias[r] = 7.5f * rsum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

using TA = tensor<device InT, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>;
using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;

TA A(const_cast<device InT*>(x), dextents<int32_t, 2>(k_dim, m_dim));
TB B(const_cast<device uint8_t*>(w), dextents<int32_t, 2>(k_dim, n_dim));
TC C(y, dextents<int32_t, 2>(n_dim, m_dim));
auto mA = A.slice(0, m0);
auto mB = B.slice(0, n0);
auto mC = C.slice(n0, m0);

auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
op.run(mA, mB, acc);

#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  if (acc.is_valid_element(i)) {
    const auto idx = acc.get_multidimensional_index(i);
    const int ni = n0 + int(idx[0]);
    const int mi = m0 + int(idx[1]);
    if (ni < n_dim && mi < m_dim) {
      const float rb = HAS_BIAS ? bias[mi] : tg_bias[int(idx[1])];
      acc[i] = (acc[i] - rb) * float(s[ni]);
    }
  }
}
acc.store(mC);
