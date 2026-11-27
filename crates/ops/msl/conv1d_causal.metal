// conv1d_causal: written for hivengine. Over win = [state (K-1 rows);
// x (T rows)]: out[t][c] = OutT(sum_{j<K} f32(win[t+j][c]) * f32(w[c][j])), j ascending, one rounding.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
const uint t = i / uint(C);
const uint c = i % uint(C);
const uint keep = uint(K) - 1u;
float acc = 0.0f;
for (uint j = 0; j < uint(K); ++j) {
  const uint s = t + j;
  const float v = s < keep ? float(state[size_t(s) * uint(C) + c]) : float(x[size_t(s - keep) * uint(C) + c]);
  acc += v * float(w[size_t(c) * uint(K) + j]);
}
out[i] = static_cast<OutT>(acc);
