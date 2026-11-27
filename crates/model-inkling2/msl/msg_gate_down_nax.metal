// msg_gate_down_nax: written for hivengine. Fuses unweighted RMS norm of h and m with the grouped
// down projection `dd[row][slot][r] = inv_h * dot(h, w_h[slot][r]) + inv_m * dot(m, w_m[slot][r])`
// using mixed matmul2d(half x2, bfloat) -> float over TK=128 tiles staged in 16 KiB smem.
// Zero intermediate concat buffer, single read of h and m, 22-bit FP32 precision, 0-ULP chunk invariant.
//
// Templates: TN (64 or 128)
// Inputs: h (F32), m (F32), w (BF16), rows, slots, d, rank (U32), eps (F32)
// Output: dd (F32)
// Launch: grid = [ceil(rows / 32) * 128, slots, 1], group = [128, 1, 1]

const uint r0 = threadgroup_position_in_grid.x * 32u;
const uint slot = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint R = uint(rows);
const uint S = uint(slots);
const uint D = uint(d);
const uint RK = uint(rank);
if (r0 >= R) {
  return;
}

// Exact 16 KiB union: a_hi/a_lo (16 KiB) during k0 loop, inv_h/inv_m (256 B) in epilogue -> 2x occupancy!
union DownSmem {
  struct {
    half hi[32u * 128u];
    half lo[32u * 128u];
  } a;
  struct {
    float inv_h[32u];
    float inv_m[32u];
  } inv;
};
threadgroup DownSmem sm;

using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    32, TN, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

TA A_hi(sm.a.hi, dextents<int32_t, 2>(128, 32));
TA A_lo(sm.a.lo, dextents<int32_t, 2>(128, 32));
TB W_slot(const_cast<device bfloat*>(w) + size_t(slot) * size_t(RK) * size_t(2u * D),
          dextents<int32_t, 2>(int(2u * D), int(RK)));

auto acc_h = op.template get_destination_cooperative_tensor<TA, TB, float>();
auto acc_m = op.template get_destination_cooperative_tensor<TA, TB, float>();
#pragma unroll
for (uint16_t i = 0; i < acc_h.get_capacity(); ++i) {
  acc_h[i] = 0.0f;
  acc_m[i] = 0.0f;
}

// 4 threads per row (128 / 32 = 4), each loads 8 float4s = 32 elements per TK=128 tile.
const uint rm = tid >> 2u;
const uint sub = tid & 3u;
const uint grow = r0 + rm;
const bool live = grow < R;
const size_t x_row = (size_t(live ? grow : (R - 1u)) * S + slot) * D;
float sum_h2 = 0.0f;
float sum_m2 = 0.0f;

for (uint k0 = 0u; k0 < D; k0 += 128u) {
  // Stage h tile [32, 128] -> 2 half planes while accumulating sum_h2
  const uint base_k = k0 + sub * 32u;
  #pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    const uint ko = sub * 32u + j * 4u;
    half4 p0 = half4(0.0h);
    half4 p1 = half4(0.0h);
    if (live) {
      const float4 v = *(const device float4*)(h + x_row + base_k + j * 4u);
      sum_h2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      p0 = half4(v);
      const float4 p0f = float4(p0);
      p1 = half4(metal::select(v - p0f, float4(0.0f), !metal::isfinite(p0f)));
    }
    *(threadgroup half4*)(sm.a.hi + rm * 128u + ko) = p0;
    *(threadgroup half4*)(sm.a.lo + rm * 128u + ko) = p1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    auto mBh = W_slot.slice(int(k0), 0);
    op.run(A_hi, mBh, acc_h);
    op.run(A_lo, mBh, acc_h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stage m tile [32, 128] -> 2 half planes while accumulating sum_m2
  #pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    const uint ko = sub * 32u + j * 4u;
    half4 p0 = half4(0.0h);
    half4 p1 = half4(0.0h);
    if (live) {
      const float4 v = *(const device float4*)(m + x_row + base_k + j * 4u);
      sum_m2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      p0 = half4(v);
      const float4 p0f = float4(p0);
      p1 = half4(metal::select(v - p0f, float4(0.0f), !metal::isfinite(p0f)));
    }
    *(threadgroup half4*)(sm.a.hi + rm * 128u + ko) = p0;
    *(threadgroup half4*)(sm.a.lo + rm * 128u + ko) = p1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    auto mBm = W_slot.slice(int(D + k0), 0);
    op.run(A_hi, mBm, acc_m);
    op.run(A_lo, mBm, acc_m);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

sum_h2 += simd_shuffle_xor(sum_h2, 1u);
sum_h2 += simd_shuffle_xor(sum_h2, 2u);
sum_m2 += simd_shuffle_xor(sum_m2, 1u);
sum_m2 += simd_shuffle_xor(sum_m2, 2u);
if (sub == 0u) {
  const float inv_d = 1.0f / float(D);
  sm.inv.inv_h[rm] = metal::precise::rsqrt(sum_h2 * inv_d + eps);
  sm.inv.inv_m[rm] = metal::precise::rsqrt(sum_m2 * inv_d + eps);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
for (uint16_t i = 0; i < acc_h.get_capacity(); ++i) {
  if (acc_h.is_valid_element(i)) {
    const auto idx = acc_h.get_multidimensional_index(i);
    const uint ni = uint(idx[0]);
    const uint r_i = uint(idx[1]);
    const uint mi = r0 + r_i;
    if (ni < RK && mi < R) {
      dd[(size_t(mi) * S + slot) * RK + ni] = acc_h[i] * sm.inv.inv_h[r_i] + acc_m[i] * sm.inv.inv_m[r_i];
    }
  }
}
