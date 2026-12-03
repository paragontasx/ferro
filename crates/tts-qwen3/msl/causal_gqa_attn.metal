// causal_gqa_attn: clean-room causal GQA attention (with optional sliding window) over KV cache.
// Inputs:
//   q:       [seq_len, n_q_heads, HEAD_DIM]
//   k_cache: [n_kv_heads, kv_max_seq, HEAD_DIM]
//   v_cache: [n_kv_heads, kv_max_seq, HEAD_DIM]
// Output:
//   out:     [seq_len, n_q_heads, HEAD_DIM] (OutT)
// Launch: grid = [32 * n_q_heads, seq_len, 1], group = [32, 1, 1].
// Templates: HEAD_DIM (64 or 128), OutT.

const uint lane = thread_index_in_simdgroup;
const uint qh = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;

const uint u_nq = uint(n_q_heads);
const uint u_nkv = uint(n_kv_heads);
const uint u_seq = uint(seq_len);
const uint u_pos_off = uint(pos_offset);
const uint u_kv_max = uint(kv_max_seq);
const uint u_win = uint(sliding_window);

if (t >= u_seq || qh >= u_nq) {
  return;
}

const uint group_size = u_nq / u_nkv;
const uint kvh = qh / group_size;

constexpr uint ELEMS = uint(HEAD_DIM) / 32u; // 2 for HEAD_DIM=64, 4 for HEAD_DIM=128

const size_t q_base = (size_t(t) * size_t(u_nq) + size_t(qh)) * size_t(HEAD_DIM);
float qv[ELEMS];
float acc[ELEMS];
#pragma unroll
for (uint e = 0u; e < ELEMS; ++e) {
  qv[e] = float(q[q_base + lane + e * 32u]);
  acc[e] = 0.0f;
}

const uint q_pos = u_pos_off + t;
const uint k_start = (u_win > 0u && q_pos + 1u > u_win) ? (q_pos + 1u - u_win) : 0u;
const uint k_end = q_pos + 1u;

const size_t kv_head_base = size_t(kvh) * size_t(u_kv_max) * size_t(HEAD_DIM);

float m = -INFINITY;
float l = 0.0f;

for (uint kp = k_start; kp < k_end; ++kp) {
  const size_t kb = kv_head_base + size_t(kp) * size_t(HEAD_DIM);
  float dot = 0.0f;
#pragma unroll
  for (uint e = 0u; e < ELEMS; ++e) {
    dot += qv[e] * float(k_cache[kb + lane + e * 32u]);
  }
  dot = simd_sum(dot) * scale;

  const float m_new = max(m, dot);
  const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
  const float p = exp(dot - m_new);
  l = l * alpha + p;
  m = m_new;

#pragma unroll
  for (uint e = 0u; e < ELEMS; ++e) {
    acc[e] = acc[e] * alpha + p * float(v_cache[kb + lane + e * 32u]);
  }
}

const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
for (uint e = 0u; e < ELEMS; ++e) {
  out[q_base + lane + e * 32u] = static_cast<OutT>(acc[e] * inv_l);
}
