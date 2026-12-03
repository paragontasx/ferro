// glu: written for speech-conformer.
// Gated Linear Unit along the last axis: x [rows, 2 * half_dim] -> out [rows, half_dim].
// out[r, c] = x[r, c] * sigmoid(x[r, c + half_dim]).
#pragma clang fp contract(off)
const uint idx = thread_position_in_grid.x;
const uint total = rows * half_dim;
if (idx >= total) return;
const uint r = idx / half_dim;
const uint c = idx - r * half_dim;
const size_t base = size_t(r) * size_t(half_dim) * 2u;
const float a = float(x[base + c]);
const float b = float(x[base + half_dim + c]);
float sig;
if (b >= 0.0f) {
  sig = 1.0f / (1.0f + exp(-b));
} else {
  const float e = exp(b);
  sig = e / (1.0f + e);
}
out[idx] = static_cast<OutT>(a * sig);
