// qwen4_moe.metal: clean-room Metal kernels for Qwen4 Sparse MoE + sigmoid-gated Shared Expert:
// FP32 router softmax + deterministic top-k selection & renorm, BF16 routed expert gather-GEMV/GEMM,
// fused & split SwiGLU, and routed + shared expert combine.
#pragma clang fp contract(off)

#if defined(QWEN4_MOE_ROUTE_TOPK)
// FP32 softmax over num_experts -> deterministic top-k (tie-break smallest index) -> optional renorm.
// One 32-lane simdgroup owns one token t.
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
if (t >= uint(rows)) return;

const uint ne = uint(num_experts);
const uint tk = uint(top_k);
const size_t row_base = size_t(t) * size_t(ne);

float max_v = -INFINITY;
for (uint e = lane; e < ne; e += 32u) {
  max_v = max(max_v, float(logits[row_base + e]));
}
max_v = simd_max(max_v);

float sum_exp = 0.0f;
for (uint e = lane; e < ne; e += 32u) {
  sum_exp += exp(float(logits[row_base + e]) - max_v);
}
sum_exp = simd_sum(sum_exp);
const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

uint picked[32];
float picked_w[32];
float w_sum = 0.0f;

for (uint k = 0u; k < tk; ++k) {
  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint e = lane; e < ne; e += 32u) {
    bool skip = false;
    for (uint p = 0u; p < k; ++p) {
      if (picked[p] == e) {
        skip = true;
        break;
      }
    }
    if (!skip) {
      const float prob = exp(float(logits[row_base + e]) - max_v) * inv_sum;
      if (prob > best_v || (prob == best_v && e < best_i)) {
        best_v = prob;
        best_i = e;
      }
    }
  }
  const float g_max = simd_max(best_v);
  const uint cand_i = (best_v == g_max) ? best_i : 0xFFFFFFFFu;
  const uint win_i = simd_min(cand_i);
  picked[k] = win_i;
  picked_w[k] = g_max;
  w_sum += g_max;
}

const float renorm = (NORM_TOPK && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
const size_t out_base = size_t(t) * size_t(tk);
if (lane == 0u) {
  for (uint k = 0u; k < tk; ++k) {
    expert_ids[out_base + k] = picked[k];
    expert_weights[out_base + k] = picked_w[k] * renorm;
  }
}

#elif defined(QWEN4_MOE_BF16_LINEAR)
// Routed MoE unquantized float (BF16/F16/F32) gather-GEMV/GEMM.
// y[m, slot, n] = OutT(sum_k x_in * weight[expert_ids[m, slot], n, k]) in FP32.
// One 32-lane simdgroup owns TO outputs for one (m, slot).
const uint lane = thread_index_in_simdgroup;
const uint n0 = (thread_position_in_grid.x / 32u) * uint(TO);
const uint slot = thread_position_in_grid.y;
const uint m = thread_position_in_grid.z;
const uint out_dim = uint(out_f);
const uint in_dim = uint(in_f);
const uint tk = uint(top_k);
if (n0 >= out_dim || slot >= tk || m >= uint(rows)) return;

const size_t slot_idx = size_t(m) * size_t(tk) + size_t(slot);
const uint eid = expert_ids[slot_idx];
const size_t y_base = slot_idx * size_t(out_dim);

if (eid >= uint(num_experts)) {
  if (lane < uint(TO) && n0 + lane < out_dim) {
    y[y_base + n0 + lane] = static_cast<OutT>(0.0f);
  }
  return;
}

const size_t x_base = SLOTTED ? (slot_idx * size_t(in_dim)) : (size_t(m) * size_t(in_dim));
const size_t e_base = size_t(eid) * size_t(out_dim) * size_t(in_dim);

size_t wb[TO];
for (uint o = 0u; o < uint(TO); ++o) {
  const uint n = min(n0 + o, out_dim - 1u);
  wb[o] = e_base + size_t(n) * size_t(in_dim);
}

float acc[TO];
for (uint o = 0u; o < uint(TO); ++o) {
  acc[o] = 0.0f;
}

for (uint k = lane; k < in_dim; k += 32u) {
  const float xv = float(x[x_base + k]);
  for (uint o = 0u; o < uint(TO); ++o) {
    acc[o] += float(weight[wb[o] + k]) * xv;
  }
}

for (uint o = 0u; o < uint(TO); ++o) {
  const float s = simd_sum(acc[o]);
  if (lane == o && n0 + o < out_dim) {
    y[y_base + n0 + o] = static_cast<OutT>(s);
  }
}

#elif defined(QWEN4_MOE_SWIGLU_FUSED)
// Fused gate_up [slots, 2*inter] -> out[slots, inter] = silu(gate) * up.
const uint i = thread_position_in_grid.x;
const uint s = thread_position_in_grid.y;
const uint inter_sz = uint(inter);
if (i >= inter_sz || s >= uint(slots)) return;

const size_t gu_base = size_t(s) * size_t(2u * inter_sz);
const float g = float(gate_up[gu_base + i]);
const float u = float(gate_up[gu_base + inter_sz + i]);
const float silu_g = g / (1.0f + exp(-g));
out[size_t(s) * size_t(inter_sz) + i] = static_cast<OutT>(silu_g * u);

#elif defined(QWEN4_MOE_SWIGLU_SPLIT)
// Split gate[n], up[n] -> out[n] = silu(gate) * up.
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;

const float g = float(gate[i]);
const float u = float(up[i]);
const float silu_g = g / (1.0f + exp(-g));
out[i] = static_cast<OutT>(silu_g * u);

#elif defined(QWEN4_MOE_COMBINE)
// out[t, j] = sum_k(expert_weights[t, k] * expert_out[t, k, j]) + sigmoid(shared_gate_logit[t]) * shared_out[t, j]
const uint j = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint dim = uint(d);
const uint tk = uint(top_k);
if (j >= dim || t >= uint(rows)) return;

float acc = 0.0f;
const size_t w_base = size_t(t) * size_t(tk);
for (uint k = 0u; k < tk; ++k) {
  const float ew = float(expert_weights[w_base + k]);
  const float eo = float(expert_out[(w_base + size_t(k)) * size_t(dim) + size_t(j)]);
  acc += ew * eo;
}
const float s_logit = float(shared_gate_logit[t]);
const float s_scale = 1.0f / (1.0f + exp(-s_logit));
acc += s_scale * float(shared_out[size_t(t) * size_t(dim) + size_t(j)]);
out[size_t(t) * size_t(dim) + size_t(j)] = static_cast<OutT>(acc);

#else
#error "qwen4_moe.metal requires a QWEN4_MOE_* variant macro"
#endif
