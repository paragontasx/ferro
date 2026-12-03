// conv1d_nax: clean-room Metal 4 NAX (mpp::tensor_ops::matmul2d) Conv1d
// [C_in, T_in] -> [C_out, T_out] (groups == 1, zero padding, FP32 accumulation, optional bias
// and fused residual add).
// Weight w is pre-repacked into [K, C_out, C_in] layout.
// Interior stride-1 tiles stream directly from device tensors into matmul2d (zero staging);
// boundary or strided tiles stage 32-channel chunks into threadgroup memory with zero padding.
// Templates: TM (32 or 64), TN (32 or 64), NSG (4), HAS_BIAS, HAS_RESIDUAL, OutT.
// Launch: grid = [ceil(t_out/TN) * NSG * 32, ceil(c_out/TM), 1], group = [NSG * 32, 1, 1].

const int to_base = int(threadgroup_position_in_grid.x) * TN;
const int co_base = int(threadgroup_position_in_grid.y) * TM;
const int i_cin = int(c_in);
const int i_cout = int(c_out);
const int i_tin = int(t_in);
const int i_tout = int(t_out);
if (to_base >= i_tout || co_base >= i_cout) {
  return;
}

const uint tid = thread_index_in_threadgroup;
const uint nt = uint(NSG * 32);
const int i_k = int(k_size);
const int i_stride = int(stride);
const int i_dil = int(dilation);
const int i_pad = int(pad_left);

using TA_dev = tensor<device WT, dextents<int32_t, 2>, tensor_inline>;
using TB_dev = tensor<device XT, dextents<int32_t, 2>, tensor_inline>;
using TA_tg = tensor<threadgroup WT, dextents<int32_t, 2>, tensor_inline>;
using TB_tg = tensor<threadgroup XT, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_dev = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, false, false,
    matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto desc_tg = matmul2d_descriptor(
    TM, TN, 32, false, false, false,
    matmul2d_descriptor::mode::multiply_accumulate);

matmul2d<desc_dev, execution_simdgroups<NSG>> op_dev;
matmul2d<desc_tg, execution_simdgroups<NSG>> op_tg;

auto acc = op_dev.template get_destination_cooperative_tensor<TA_dev, TB_dev, float>();
#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  acc[i] = 0.0f;
}

threadgroup WT a_tg[TM * 32];
threadgroup XT b_tg[32 * TN];

TB_dev B_all(const_cast<device XT*>(x), dextents<int32_t, 2>(i_tin, i_cin));

for (int kt = 0; kt < i_k; ++kt) {
  const device WT* w_kt = w + ulong(kt) * ulong(i_cout) * ulong(i_cin);
  const int k_off = kt * i_dil - i_pad;
  const int src_base = to_base + k_off;
  const bool can_direct =
      (i_stride == 1) && (src_base >= 0) && (src_base + TN <= i_tin) && (to_base + TN <= i_tout);

  if (can_direct) {
    TA_dev A_kt(const_cast<device WT*>(w_kt), dextents<int32_t, 2>(i_cin, i_cout));
    auto mA = A_kt.slice(0, co_base);
    auto mB = B_all.slice(src_base, 0);
    op_dev.run(mA, mB, acc);
  } else {
    for (int ci0 = 0; ci0 < i_cin; ci0 += 32) {
      for (uint idx = tid; idx < uint(TM * 32); idx += nt) {
        const int m = int(idx >> 5u);
        const int kk = int(idx & 31u);
        const int co = co_base + m;
        const int ci = ci0 + kk;
        WT v = WT(0.0f);
        if (co < i_cout && ci < i_cin) {
          v = w_kt[ulong(co) * ulong(i_cin) + ulong(ci)];
        }
        a_tg[idx] = v;
      }
      for (uint idx = tid; idx < uint(32 * TN); idx += nt) {
        const int kk = int(idx / uint(TN));
        const int n = int(idx - uint(kk) * uint(TN));
        const int ci = ci0 + kk;
        const int to = to_base + n;
        XT v = XT(0.0f);
        if (ci < i_cin && to < i_tout) {
          const int src = to * i_stride + k_off;
          if (src >= 0 && src < i_tin) {
            v = x[ulong(ci) * ulong(i_tin) + ulong(src)];
          }
        }
        b_tg[idx] = v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      TA_tg A_chunk(a_tg, dextents<int32_t, 2>(32, TM));
      TB_tg B_chunk(b_tg, dextents<int32_t, 2>(TN, 32));
      op_tg.run(A_chunk, B_chunk, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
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
