// glu_dw_conv1d_silu: written for speech-conformer.
// Fused GLU + depthwise 1D convolution (folded BatchNorm) + SiLU.
// x: [seq_len, 2 * channels], w: [channels, kernel_size], bias: [channels], out: [seq_len, channels].
#pragma clang fp contract(off)
const uint c = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
if (c >= channels || t >= seq_len) return;

float acc = float(bias[c]);
const size_t w_base = size_t(c) * size_t(kernel_size);
const size_t stride = size_t(channels) * 2u;
for (uint k = 0u; k < kernel_size; ++k) {
  const int src = int(t) + int(k) - int(pad);
  if (src >= 0 && src < int(seq_len)) {
    const size_t base = size_t(src) * stride;
    const float a = float(x[base + size_t(c)]);
    const float b = float(x[base + size_t(channels) + size_t(c)]);
    float gsig;
    if (b >= 0.0f) {
      gsig = 1.0f / (1.0f + exp(-b));
    } else {
      const float e = exp(b);
      gsig = e / (1.0f + e);
    }
    acc += (a * gsig) * float(w[w_base + k]);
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
