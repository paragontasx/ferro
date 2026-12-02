// lstm_input_proj: computes x_proj[t, k] = dot(x[t, :], w_ih[k, :]) + b_ih[k] + b_hh[k]
// in FP32 for all timesteps t in 0..seq_len and gates k in 0..4*H. One simdgroup per (k, t).
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint k = thread_position_in_grid.x / 32u;
const uint t = thread_position_in_grid.y;
if (k >= uint(gates_dim) || t >= uint(seq_len)) return;

const size_t x_base = size_t(t) * size_t(input_size);
const size_t w_base = size_t(k) * size_t(input_size);
float acc = 0.0f;
for (uint i = lane; i < uint(input_size); i += 32u) {
  acc += float(x[x_base + i]) * float(w_ih[w_base + i]);
}
const float s = simd_sum(acc);
if (lane == 0u) {
  float v = s;
  if (HAS_BIH) v += float(b_ih[k]);
  if (HAS_BHH) v += float(b_hh[k]);
  x_proj[size_t(t) * size_t(gates_dim) + k] = v;
}
