// Clean-room double-narrow INT8-activation Metal 4 NAX prefill for dense T4/T8:
// - I8_TIER == 4: matmul2d(int8_t, metal::int4b_format -> int32_t) [~113 TOPS on M5 Max]
// - I8_TIER == 8: matmul2d(int8_t, int8_t -> int32_t)              [~120 TOPS on M5 Max]
// Uses hardware acc.store(tg_i32) -> coalesced vec<OutT, 4> scaled epilogue:
//   out[m, n] = OutT(s[n] * fma(float(dot_i32), sx[m], c[m]))
//
// Templates: TM (8/16/32/64), TN (64), NSG (1/2/4), OutT (float/bfloat16_t/float16_t)
// Macro: I8_TIER (4 or 8)
// Inputs: x_i8 (U8, [M, K]), sx (F32, [M]), c (F32, [M]), w (U8), s (F16, [N]),
//         m_dim (I32), n_dim (I32), k_dim (I32)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/TN) * NSG * 32, ceil(M/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}

using TA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
#if I8_TIER == 4
using TB = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
TB B(const_cast<device uint8_t*>(w), dextents<int32_t, 2>(k_dim, n_dim));
#else
using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
TB B(reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w)), dextents<int32_t, 2>(k_dim, n_dim));
#endif

constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;

TA A(reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(x_i8)), dextents<int32_t, 2>(k_dim, m_dim));
auto mA = A.slice(0, m0);
auto mB = B.slice(0, n0);
auto acc = op.template get_destination_cooperative_tensor<TA, TB, int32_t>();
op.run(mA, mB, acc);

threadgroup int32_t tg[TM * TN];
tensor<threadgroup int32_t, extents<int32_t, TN, TM>, tensor_inline> T(tg, extents<int32_t, TN, TM>());
acc.store(T);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint tid = thread_index_in_threadgroup;
constexpr uint NT = uint(NSG * 32);
constexpr uint TN4 = uint(TN >> 2);
constexpr uint TOTAL4 = uint(TM) * TN4;
const bool aligned_n = ((n_dim & 3) == 0);

for (uint idx4 = tid; idx4 < TOTAL4; idx4 += NT) {
  const int r = int(idx4 / TN4);
  const int c4 = int(idx4 - uint(r) * TN4) * 4;
  const int mi = m0 + r;
  const int ni = n0 + c4;
  if (mi < m_dim) {
    const float sxm = sx[mi];
    const float cm = c[mi];
    if (aligned_n && ni + 3 < n_dim) {
      const float4 sv = float4(*reinterpret_cast<const device half4*>(s + ni));
      const float4 iv = float4(*reinterpret_cast<const threadgroup int4*>(tg + r * TN + c4));
      const float4 ov = sv * fma(iv, float4(sxm), float4(cm));
      *reinterpret_cast<device vec<OutT, 4>*>(out + ulong(mi) * ulong(n_dim) + ulong(ni)) = vec<OutT, 4>(ov);
    } else {
      #pragma unroll
      for (int dc = 0; dc < 4; ++dc) {
        if (ni + dc < n_dim) {
          const float iv = float(tg[r * TN + c4 + dc]);
          out[ulong(mi) * ulong(n_dim) + ulong(ni + dc)] =
              OutT(float(s[ni + dc]) * fma(iv, sxm, cm));
        }
      }
    }
  }
}
