// add_bias: out[r, c] = x[r, c] + bias[c] (optionally fused with GELU(tanh) when APPLY_GELU).
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
const uint total = uint(rows) * uint(cols);
if (i >= total) return;
const uint c = i % uint(cols);
float v = float(x[i]) + float(bias[c]);
if (APPLY_GELU) {
  const float k = 0.7978845608028654f; // sqrt(2 / pi)
  const float inner = k * (v + 0.044715f * v * v * v);
  const float t = (inner >= 20.0f) ? 1.0f : ((inner <= -20.0f) ? -1.0f : tanh(inner));
  v = 0.5f * v * (1.0f + t);
}
out[i] = static_cast<OutT>(v);
