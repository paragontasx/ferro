// silu: written for speech-conformer.
// Elementwise SiLU (Swish): x * sigmoid(x) computed in FP32.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= n) return;
const float v = float(x[i]);
float sig;
if (v >= 0.0f) {
  sig = 1.0f / (1.0f + exp(-v));
} else {
  const float e = exp(v);
  sig = e / (1.0f + e);
}
out[i] = static_cast<OutT>(v * sig);
