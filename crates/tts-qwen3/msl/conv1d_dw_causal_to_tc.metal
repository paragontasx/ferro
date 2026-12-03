// conv1d_dw_causal_to_tc: clean-room depthwise causal Conv1d (groups == C, k_size, left_pad = k_size - 1)
// reading [C, T] and writing transposed [T, C] so ConvNeXt LayerNorm/Linear follow with zero transpose!
// Launch: grid = [t_len, channels, 1], group = [64, 1, 1].

const uint t = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
const uint u_t = uint(t_len);
const uint u_c = uint(channels);
const uint u_k = uint(k_size);
if (t >= u_t || c >= u_c) return;

const int pad = int(u_k) - 1;
const size_t w_base = size_t(c) * size_t(u_k);
const size_t x_base = size_t(c) * size_t(u_t);

float acc = float(bias[c]);
for (uint k = 0u; k < u_k; ++k) {
  const int src = int(t) + int(k) - pad;
  if (src >= 0 && src < int(u_t)) {
    acc += float(x[x_base + size_t(src)]) * float(w[w_base + k]);
  }
}
out_tc[size_t(t) * size_t(u_c) + size_t(c)] = acc;
