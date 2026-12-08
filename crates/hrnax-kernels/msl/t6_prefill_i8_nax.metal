// Clean-room algebraic zero-TG-unpack INT8-activation Metal 4 NAX prefill for dense T6:
// q6 = 4 * q_hi(int4b) + q_lo(uint2b).
// Using x_u8 = x_i8 + 128:
//   dot(x_i8, q6) = 4 * dot(x_i8, q_hi) + dot(x_u8, q_lo) - 128 * u2_sum[n]
// Reuses ONE <=16 KiB TG tile across both NAX passes (2 TGs/core on M5 Max!) + inline L1 SWAR u2_sum.
//
// Templates: TM (8/16/32/64), TN (64), NSG (1/2/4), OutT (float/bfloat16_t/float16_t)
// Inputs: x_i8 (U8), x_u8 (U8), sx (F32), c (F32), w_hi (U8), w_lo (U8), s (F16),
//         m_dim (I32), n_dim (I32), k_dim (I32)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/TN) * NSG * 32, ceil(M/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}

using TAi = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
using TAu = tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline>;
using TB4 = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
using TB2 = tensor<device metal::uint2b_format, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;

TAi Ai(reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(x_i8)),
       dextents<int32_t, 2>(k_dim, m_dim));
TB4 B4(const_cast<device uint8_t*>(w_hi), dextents<int32_t, 2>(k_dim, n_dim));
auto mAi = Ai.slice(0, m0);
auto mB4 = B4.slice(0, n0);
auto acc4 = op.template get_destination_cooperative_tensor<TAi, TB4, int32_t>();
op.run(mAi, mB4, acc4);

threadgroup int32_t tg[TM * TN];
tensor<threadgroup int32_t, extents<int32_t, TN, TM>, tensor_inline> T(
    tg, extents<int32_t, TN, TM>());
acc4.store(T);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint tid = thread_index_in_threadgroup;
constexpr uint NT = uint(NSG * 32);
constexpr uint TN4 = uint(TN >> 2);
constexpr uint TOTAL4 = uint(TM) * TN4;
constexpr uint ITERS = (TOTAL4 + NT - 1u) / NT;

int4 v4[ITERS];
#pragma unroll
for (uint k = 0u; k < ITERS; ++k) {
  const uint idx4 = tid + k * NT;
  if (idx4 < TOTAL4) {
    v4[k] = *reinterpret_cast<const threadgroup int4*>(tg + idx4 * 4u);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

TAu Au(const_cast<device uint8_t*>(x_u8), dextents<int32_t, 2>(k_dim, m_dim));
TB2 B2(const_cast<device uint8_t*>(w_lo), dextents<int32_t, 2>(k_dim, n_dim));
auto mAu = Au.slice(0, m0);
auto mB2 = B2.slice(0, n0);
auto acc2 = op.template get_destination_cooperative_tensor<TAu, TB2, int32_t>();
op.run(mAu, mB2, acc2);
acc2.store(T);
threadgroup_barrier(mem_flags::mem_threadgroup);

const int c4 = int(tid & 15u) * 4;
const int ni = n0 + c4;
const int4 u2_shift = hrnax_t6_u2_sum4(w_lo, n0, c4, n_dim, k_dim, tid) << 7;
const bool aligned_n = ((n_dim & 3) == 0) && (ni + 3 < n_dim);
const float4 sv = aligned_n ? float4(*reinterpret_cast<const device half4*>(s + ni)) : float4(0.0f);

#pragma unroll
for (uint k = 0u; k < ITERS; ++k) {
  const uint idx4 = tid + k * NT;
  if (idx4 < TOTAL4) {
    const int r = int(idx4 / TN4);
    const int mi = m0 + r;
    if (mi < m_dim) {
      const float sxm = sx[mi];
      const float cm = c[mi];
      const int4 v2 = *reinterpret_cast<const threadgroup int4*>(tg + idx4 * 4u);
      if (aligned_n) {
        const float4 iv = float4((v4[k] << 2) + v2 - u2_shift);
        const float4 ov = sv * fma(iv, float4(sxm), float4(cm));
        *reinterpret_cast<device vec<OutT, 4>*>(out + ulong(mi) * ulong(n_dim) + ulong(ni)) =
            vec<OutT, 4>(ov);
      } else {
        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
          if (ni + dc < n_dim) {
            const int qdot = (v4[k][dc] << 2) + v2[dc] - u2_shift[dc];
            out[ulong(mi) * ulong(n_dim) + ulong(ni + dc)] =
                OutT(float(s[ni + dc]) * fma(float(qdot), sxm, cm));
          }
        }
      }
    }
  }
}
