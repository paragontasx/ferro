// qwen2_causal_attn: exact FP32 causal GQA scaled dot-product attention.
// q: [L, H_q, HD], k: [L, H_kv, HD], v: [L, H_kv, HD], out: [L, H_q, HD].
// One simdgroup (32 lanes) computes one (qi, qh) output vector with online softmax.
#pragma clang fp contract(off)
constexpr uint ELEMS = (uint(HD) + 31u) / 32u;

const uint lane = thread_index_in_simdgroup;
const uint qi = thread_position_in_grid.x / 32u;
const uint qh = thread_position_in_grid.y;
const uint L = uint(seq_len);
const uint H_q = uint(num_q_heads);
const uint H_kv = uint(num_kv_heads);
if (qi >= L || qh >= H_q) return;

const uint gqa = H_q / H_kv;
const uint kvh = qh / gqa;
const size_t q_base = (size_t(qi) * size_t(H_q) + size_t(qh)) * size_t(HD);

float q_reg[ELEMS];
float o_reg[ELEMS];
for (uint e = 0u; e < ELEMS; ++e) {
  const uint d = lane + e * 32u;
  q_reg[e] = (d < uint(HD)) ? float(q[q_base + size_t(d)]) : 0.0f;
  o_reg[e] = 0.0f;
}

float m_i = -INFINITY;
float l_i = 0.0f;
const float sc = float(scale);

for (uint j = 0u; j <= qi; ++j) {
  const size_t kv_base = (size_t(j) * size_t(H_kv) + size_t(kvh)) * size_t(HD);
  float dot = 0.0f;
  for (uint e = 0u; e < ELEMS; ++e) {
    const uint d = lane + e * 32u;
    if (d < uint(HD)) {
      dot += q_reg[e] * float(k[kv_base + size_t(d)]);
    }
  }
  const float score = simd_sum(dot) * sc;
  const float m_new = metal::max(m_i, score);
  const float alpha = (m_i == -INFINITY) ? 0.0f : metal::exp(m_i - m_new);
  const float beta = metal::exp(score - m_new);
  l_i = l_i * alpha + beta;
  for (uint e = 0u; e < ELEMS; ++e) {
    const uint d = lane + e * 32u;
    const float vv = (d < uint(HD)) ? float(v[kv_base + size_t(d)]) : 0.0f;
    o_reg[e] = o_reg[e] * alpha + beta * vv;
  }
  m_i = m_new;
}

const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
for (uint e = 0u; e < ELEMS; ++e) {
  const uint d = lane + e * 32u;
  if (d < uint(HD)) {
    out[q_base + size_t(d)] = o_reg[e] * inv_l;
  }
}
