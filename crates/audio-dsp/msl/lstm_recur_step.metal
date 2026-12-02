// lstm_recur_step: one recurrent step of PyTorch-layout LSTM (i, f, g, o).
// One simdgroup per hidden unit j in 0..H. Reads pre-projected x_proj[x_row, 0..4H],
// adds W_hh * h_in (or 0 when ZERO_STATE), computes gates and updates h_out, c_out, and y.
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint j = thread_position_in_grid.x / 32u;
const uint h_dim = uint(hidden_size);
if (j >= h_dim) return;

float gi = 0.0f;
float gf = 0.0f;
float gg = 0.0f;
float go = 0.0f;

if (!ZERO_STATE) {
  const size_t wi = size_t(j) * size_t(h_dim);
  const size_t wf = size_t(h_dim + j) * size_t(h_dim);
  const size_t wg = size_t(2u * h_dim + j) * size_t(h_dim);
  const size_t wo = size_t(3u * h_dim + j) * size_t(h_dim);
  for (uint k = lane; k < h_dim; k += 32u) {
    const float hv = float(h_in[k]);
    gi += float(w_hh[wi + k]) * hv;
    gf += float(w_hh[wf + k]) * hv;
    gg += float(w_hh[wg + k]) * hv;
    go += float(w_hh[wo + k]) * hv;
  }
  gi = simd_sum(gi);
  gf = simd_sum(gf);
  gg = simd_sum(gg);
  go = simd_sum(go);
}

if (lane == 0u) {
  const size_t xp = size_t(x_row) * size_t(4u * h_dim);
  gi += x_proj[xp + j];
  gf += x_proj[xp + h_dim + j];
  gg += x_proj[xp + 2u * h_dim + j];
  go += x_proj[xp + 3u * h_dim + j];

  const float i_gate = lstm_safe_sigmoid(gi);
  const float f_gate = lstm_safe_sigmoid(gf);
  const float g_gate = lstm_safe_tanh(gg);
  const float o_gate = lstm_safe_sigmoid(go);

  const float c_prev = ZERO_STATE ? 0.0f : float(c_in[j]);
  const float c_new = f_gate * c_prev + i_gate * g_gate;
  const float h_new = o_gate * lstm_safe_tanh(c_new);

  h_out[j] = static_cast<StateT>(h_new);
  c_out[j] = static_cast<StateT>(c_new);
  if (WRITE_Y) {
    y[size_t(y_offset) + j] = static_cast<OutT>(h_new);
  }
}
