// router_logits_nax: written for hivengine. Prefill NAX router logits + sigmoid + bias using
// hardware dynamic_extent mixed matmul2d(half x2, bfloat) -> float (zero smem, zero barriers!).
//
// Templates: E, IN (multiple of 128)
// Inputs: w (BF16, [E][IN]), planes (F16, [2][rows][IN]), bias (F32, [E]), rows (U32)
// Outputs: scores (F32, [rows][E]), sel (F32, [rows][E])
// Launch: grid = [ceil(E / 64) * 128, ceil(rows / 32), 1], group = [128, 1, 1]

const uint e0 = threadgroup_position_in_grid.x * 64u;
const uint r0 = threadgroup_position_in_grid.y * 32u;
const uint nr = uint(rows);
if (e0 >= uint(E) || r0 >= nr) {
  return;
}

using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    32, 64, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

TB W_mat(const_cast<device bfloat*>(w), dextents<int32_t, 2>(int(IN), int(E)));
auto mB = W_mat.slice(0, int(e0));
const ulong plane = ulong(nr) * ulong(IN);

auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  acc[i] = 0.0f;
}
for (int p = 0; p < 2; ++p) {
  TA Ap(const_cast<device half*>(planes) + ulong(p) * plane, dextents<int32_t, 2>(int(IN), int(nr)));
  auto mA = Ap.slice(0, int(r0));
  op.run(mA, mB, acc);
}

#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  if (acc.is_valid_element(i)) {
    const auto idx = acc.get_multidimensional_index(i);
    const uint ei = e0 + uint(idx[0]);
    const uint mi = r0 + uint(idx[1]);
    if (ei < uint(E) && mi < nr) {
      const float val = acc[i];
      const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(val)));
      const float s = val < 0.0f ? y : 1.0f - y;
      scores[size_t(mi) * uint(E) + ei] = s;
      sel[size_t(mi) * uint(E) + ei] = s + bias[ei];
    }
  }
}
