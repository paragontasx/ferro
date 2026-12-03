// conv1d_nax_padded: zero-threadgroup-memory Metal 4 NAX (mpp::tensor_ops::matmul2d) Conv1d
// for pre-padded activations x [C_in, x_stride] where valid samples occupy
// [x_pad_left .. x_pad_left + t_in) and surrounding left/right margins are zero-filled so
// every tile (including boundaries) streams directly from device memory with zero staging
// and zero barriers.
// Weight w is pre-repacked into [K, C_out, C_in] layout.
// Templates: WT, XT, TM, TN, NSG, HAS_BIAS, HAS_RESIDUAL, OutT.
// Launch: grid = [ceil(t_out/TN) * NSG * 32, ceil(c_out/TM), 1], group = [NSG * 32, 1, 1].

const int to_base = int(threadgroup_position_in_grid.x) * TN;
const int co_base = int(threadgroup_position_in_grid.y) * TM;
const int i_cin = int(c_in);
const int i_cout = int(c_out);
const int i_xstride = int(x_stride);
const int i_tout = int(t_out);
if (to_base >= i_tout || co_base >= i_cout) {
  return;
}

const int i_k = int(k_size);
const int i_dil = int(dilation);
const int i_pad = int(pad_left);
const int i_xpad = int(x_pad_left);

using TA_dev = tensor<device WT, dextents<int32_t, 2>, tensor_inline>;
using TB_dev = tensor<device XT, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_first = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, false, false,
    matmul2d_descriptor::mode::multiply);
constexpr auto desc_acc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, false, false,
    matmul2d_descriptor::mode::multiply_accumulate);

matmul2d<desc_first, execution_simdgroups<NSG>> op_first;
matmul2d<desc_acc, execution_simdgroups<NSG>> op_acc;

auto acc = op_first.template get_destination_cooperative_tensor<TA_dev, TB_dev, float>();
TB_dev B_all(const_cast<device XT*>(x), dextents<int32_t, 2>(i_xstride, i_cin));

{
  TA_dev A0(const_cast<device WT*>(w), dextents<int32_t, 2>(i_cin, i_cout));
  auto mA = A0.slice(0, co_base);
  auto mB = B_all.slice(to_base + i_xpad - i_pad, 0);
  op_first.run(mA, mB, acc);
}

for (int kt = 1; kt < i_k; ++kt) {
  const device WT* w_kt = w + ulong(kt) * ulong(i_cout) * ulong(i_cin);
  TA_dev A_kt(const_cast<device WT*>(w_kt), dextents<int32_t, 2>(i_cin, i_cout));
  auto mA = A_kt.slice(0, co_base);
  auto mB = B_all.slice(to_base + i_xpad + kt * i_dil - i_pad, 0);
  op_acc.run(mA, mB, acc);
}

#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  if (acc.is_valid_element(i)) {
    const auto idx = acc.get_multidimensional_index(i);
    const int to_i = to_base + int(idx[0]);
    const int co_i = co_base + int(idx[1]);
    if (to_i < i_tout && co_i < i_cout) {
      const ulong out_idx = ulong(co_i) * ulong(i_tout) + ulong(to_i);
      float val = acc[i];
      if (HAS_BIAS) {
        val += float(bias[co_i]);
      }
      if (HAS_RESIDUAL) {
        val += float(residual[out_idx]);
      }
      out[out_idx] = static_cast<OutT>(val);
    }
  }
}
