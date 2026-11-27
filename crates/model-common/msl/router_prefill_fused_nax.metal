// router_prefill_fused_nax: written for hivengine. Fuses prefill NAX router logits
// (`matmul2d(32, 128, dynamic_extent)` over 2 half planes x BF16 weight), sigmoid + bias store,
// and exact SIMD top-k selection + normalised weights into ONE dispatch for `E <= 128, TOP <= 16`.
// Eliminates the separate `router_topk_weights` launch and DRAM round-trip on `scores`/`sel`,
// while still writing exact `scores` and `sel` for API/trace parity (0-ULP identical to
// `router_logits_nax` + `router_topk_weights`, and 0-ULP chunk-invariant across all row counts).
//
// Templates: E (<= 128), IN (multiple of 128), TOP (<= 16), NORM (bool)
// Inputs: w (BF16, [E][IN]), planes (F16, [2][rows][IN]), bias (F32, [E]),
//         rows (U32), factor (F32), eps (F32)
// Outputs: scores (F32, [rows][E]), sel (F32, [rows][E]),
//          ids (U32, [rows][TOP]), weights (F32, [rows][TOP])
// Launch: grid = [ceil(rows / 32) * 256, 1, 1], group = [256, 1, 1]

const uint r0 = threadgroup_position_in_grid.x * 32u;
const uint nr = uint(rows);
if (r0 >= nr) {
  return;
}

using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    32, 128, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<8>> op;

TB W_mat(const_cast<device bfloat*>(w), dextents<int32_t, 2>(int(IN), int(E)));
const ulong plane = ulong(nr) * ulong(IN);

auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  acc[i] = 0.0f;
}
#pragma unroll
for (int p = 0; p < 2; ++p) {
  TA Ap(const_cast<device half*>(planes) + ulong(p) * plane, dextents<int32_t, 2>(int(IN), int(nr)));
  auto mA = Ap.slice(0, int(r0));
  op.run(mA, W_mat, acc);
}

threadgroup float sm[32 * 128];
const int rows_e = min(32, int(nr - r0));
TS C_sm(sm, dextents<int32_t, 2>(128, rows_e));
acc.store(C_sm);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
constexpr uint CNT = uint(E);
constexpr uint PER = (CNT + 31u) / 32u;

for (uint lr = sg; lr < uint(rows_e); lr += 8u) {
  const uint row = r0 + lr;
  const size_t sb = size_t(row) * CNT;
  const size_t ib = size_t(row) * uint(TOP);

  uint kreg[PER];
  float sreg[PER];
  uint active = 0u;
  #pragma unroll
  for (uint j = 0u; j < PER; ++j) {
    const uint idx = lane + j * 32u;
    if (idx < CNT) {
      const float val = sm[lr * 128u + idx];
      const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(val)));
      const float s = val < 0.0f ? y : 1.0f - y;
      const float sv = s + bias[idx];
      sreg[j] = s;
      scores[sb + idx] = s;
      sel[sb + idx] = sv;
      uint key = 0u;
      if (!isnan(sv)) {
        const uint b = as_type<uint>(sv == 0.0f ? 0.0f : sv);
        key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
      }
      kreg[j] = key;
      active |= (1u << j);
    } else {
      kreg[j] = 0u;
      sreg[j] = 0.0f;
    }
  }

  uint my_id = 0u;
  float my_score = 0.0f;
  float total = 0.0f;
  #pragma unroll
  for (uint k = 0u; k < uint(TOP); ++k) {
    bool has_any = false;
    uint best_k = 0u;
    uint best_j = 0u;
    #pragma unroll
    for (uint j = 0u; j < PER; ++j) {
      if ((active & (1u << j)) != 0u) {
        const uint kv = kreg[j];
        if (!has_any || kv > best_k) {
          has_any = true;
          best_k = kv;
          best_j = j;
        }
      }
    }
    const uint my_idx = lane + best_j * 32u;
    const uint gk = simd_max(has_any ? best_k : 0u);
    const uint gi = simd_min((has_any && best_k == gk) ? my_idx : 0xFFFFFFFFu);
    const float my_s = (has_any && my_idx == gi) ? sreg[best_j] : 0.0f;
    const float gs = simd_shuffle(my_s, ushort(gi & 31u));
    if (has_any && my_idx == gi) {
      active &= ~(1u << best_j);
    }
    if (lane == k) {
      my_id = gi;
      my_score = gs;
    }
    total = gs + total;
  }

  if (lane < uint(TOP)) {
    ids[ib + lane] = my_id;
    const float denom = total + eps;
    weights[ib + lane] = NORM ? (my_score / denom) * factor : my_score * factor;
  }
}
