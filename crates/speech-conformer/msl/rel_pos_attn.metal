// rel_pos_attn: written for speech-conformer.
// Fused bidirectional Relative-Position Multi-Head Attention with online softmax.
// One simdgroup (32 lanes) computes one (t, h) output row with exact rel_shift indexing:
//   pos_idx = (seq_len - 1) - t + ks  (corresponding to relative offset t - ks).
// Layouts:
//   q, k, v, out: [seq_len, n_heads, head_dim]
//   p:            [2 * seq_len - 1, n_heads, head_dim]
//   pos_bias_u/v: [n_heads, head_dim]
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint h = thread_position_in_grid.x / 32u;
const uint t = thread_position_in_grid.y;
if (h >= n_heads || t >= seq_len) return;

const uint d_model = n_heads * head_dim;
const size_t q_base = size_t(t) * size_t(d_model) + size_t(h) * size_t(head_dim);
const size_t b_base = size_t(h) * size_t(head_dim);

float qu[EPL];
float qv[EPL];
float acc[EPL];
for (uint r = 0u; r < uint(EPL); ++r) {
  const uint d = lane + r * 32u;
  if (d < head_dim) {
    const float q_val = float(q[q_base + d]);
    qu[r] = q_val + float(pos_bias_u[b_base + d]);
    qv[r] = q_val + float(pos_bias_v[b_base + d]);
  } else {
    qu[r] = 0.0f;
    qv[r] = 0.0f;
  }
  acc[r] = 0.0f;
}

float m = -INFINITY;
float l = 0.0f;

for (uint ks = 0u; ks < seq_len; ++ks) {
  const size_t kv_base = size_t(ks) * size_t(d_model) + size_t(h) * size_t(head_dim);
  const uint pos_idx = (seq_len - 1u) - t + ks;
  const size_t p_base = size_t(pos_idx) * size_t(d_model) + size_t(h) * size_t(head_dim);

  float dot = 0.0f;
  for (uint r = 0u; r < uint(EPL); ++r) {
    const uint d = lane + r * 32u;
    if (d < head_dim) {
      dot += qu[r] * float(k[kv_base + d]) + qv[r] * float(p[p_base + d]);
    }
  }
  const float score = simd_sum(dot) * scale;

  const float m_new = max(m, score);
  const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
  const float prob = exp(score - m_new);
  l = l * alpha + prob;
  m = m_new;

  for (uint r = 0u; r < uint(EPL); ++r) {
    const uint d = lane + r * 32u;
    if (d < head_dim) {
      acc[r] = acc[r] * alpha + prob * float(v[kv_base + d]);
    }
  }
}

const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
for (uint r = 0u; r < uint(EPL); ++r) {
  const uint d = lane + r * 32u;
  if (d < head_dim) {
    out[q_base + d] = static_cast<OutT>(acc[r] * inv_l);
  }
}
