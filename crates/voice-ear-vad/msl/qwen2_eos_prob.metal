// qwen2_eos_prob: 2-pass numerically stable FP32 Softmax(logits[0..V])[eos_id].
#pragma clang fp contract(off)

#ifdef EOS_PROB_PASS2
// Pass 2: 1 threadgroup of 256 threads combines 256 partial (max, sum) pairs and outputs P(eos_id).
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint nc = uint(num_chunks);

const float my_m = (tid < nc) ? float(partial_max[tid]) : -INFINITY;
const float my_s = (tid < nc) ? float(partial_sum[tid]) : 0.0f;

threadgroup float tg_max[8];
threadgroup float tg_sum[8];

const float sg_m = simd_max(my_m);
if (lane == 0u) tg_max[sg] = sg_m;
threadgroup_barrier(mem_flags::mem_threadgroup);

float g_max = -INFINITY;
if (sg == 0u) {
  const float v = (lane < 8u) ? tg_max[lane] : -INFINITY;
  const float m = simd_max(v);
  if (lane == 0u) tg_max[0] = m;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
g_max = tg_max[0];

const float scaled = (tid < nc && my_m > -INFINITY) ? (my_s * metal::exp(my_m - g_max)) : 0.0f;
const float sg_s = simd_sum(scaled);
if (lane == 0u) tg_sum[sg] = sg_s;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const float v = (lane < 8u) ? tg_sum[lane] : 0.0f;
  const float g_sum = simd_sum(v);
  if (lane == 0u) {
    const float eos_logit = float(logits[uint(eos_id)]);
    out[0] = (g_sum > 0.0f) ? (metal::exp(eos_logit - g_max) / g_sum) : 0.0f;
  }
}
#else
// Pass 1: num_chunks threadgroups of 256 threads each compute online (max, sum_exp) over strided slice.
const uint tid = thread_position_in_threadgroup.x;
const uint tg_id = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint V = uint(vocab_size);
const uint stride = uint(num_chunks) * 256u;

float local_m = -INFINITY;
float local_s = 0.0f;
for (uint idx = tg_id * 256u + tid; idx < V; idx += stride) {
  const float x = float(logits[idx]);
  if (x > local_m) {
    local_s = (local_m == -INFINITY) ? 1.0f : (local_s * metal::exp(local_m - x) + 1.0f);
    local_m = x;
  } else {
    local_s += metal::exp(x - local_m);
  }
}

threadgroup float tg_max[8];
threadgroup float tg_sum[8];

const float sg_m = simd_max(local_m);
if (lane == 0u) tg_max[sg] = sg_m;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const float v = (lane < 8u) ? tg_max[lane] : -INFINITY;
  const float m = simd_max(v);
  if (lane == 0u) tg_max[0] = m;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float block_m = tg_max[0];

const float scaled = (local_m > -INFINITY) ? (local_s * metal::exp(local_m - block_m)) : 0.0f;
const float sg_s = simd_sum(scaled);
if (lane == 0u) tg_sum[sg] = sg_s;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const float v = (lane < 8u) ? tg_sum[lane] : 0.0f;
  const float block_s = simd_sum(v);
  if (lane == 0u) {
    partial_max[tg_id] = block_m;
    partial_sum[tg_id] = block_s;
  }
}
#endif
