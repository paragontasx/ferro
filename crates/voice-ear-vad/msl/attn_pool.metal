// attn_pool: softmax over time T of scalar attention logits, then weighted sum over hidden [T, D].
#pragma clang fp contract(off)
const uint d = thread_position_in_grid.x;
if (d >= uint(d_model)) return;
const uint T = uint(seq_len);
float max_l = float(logits[0]);
for (uint t = 1u; t < T; ++t) {
  max_l = metal::max(max_l, float(logits[t]));
}
float sum_exp = 0.0f;
float acc = 0.0f;
for (uint t = 0u; t < T; ++t) {
  float w = metal::exp(float(logits[t]) - max_l);
  sum_exp += w;
  acc += w * float(hidden[size_t(t) * size_t(d_model) + d]);
}
out[d] = sum_exp > 0.0f ? (acc / sum_exp) : 0.0f;
