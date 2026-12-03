// dw_conv1d_silu: written for speech-conformer.
// Depthwise 1D convolution with folded BatchNorm (weight + bias) and fused SiLU activation.
// x: [seq_len, channels], w: [channels, kernel_size], bias: [channels], out: [seq_len, channels].
#pragma clang fp contract(off)
const uint c = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
if (c >= channels || t >= seq_len) return;

float acc = float(bias[c]);
const size_t w_base = size_t(c) * size_t(kernel_size);
for (uint k = 0u; k < kernel_size; ++k) {
  const int src = int(t) + int(k) - int(pad);
  if (src >= 0 && src < int(seq_len)) {
    acc += float(x[size_t(src) * size_t(channels) + size_t(c)]) * float(w[w_base + k]);
  }
}

float sig;
if (acc >= 0.0f) {
  sig = 1.0f / (1.0f + exp(-acc));
} else {
  const float e = exp(acc);
  sig = e / (1.0f + e);
}
out[size_t(t) * size_t(channels) + size_t(c)] = static_cast<OutT>(acc * sig);
