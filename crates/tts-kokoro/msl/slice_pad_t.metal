// slice_pad_t: per-channel slice or left-zero-pad along time axis.
// MODE 0: out[c, t] = x[c, t + 1] for x[C, T_out + 1] -> out[C, T_out] (pool [1:] trim).
// MODE 1: out[c, 0] = 0, out[c, t] = x[c, t - 1] for x[C, T_out - 1] -> out[C, T_out] (left zero-pad 1).
const uint to = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
if (to >= uint(t_out) || c >= uint(channels)) return;
float v = 0.0f;
if (MODE == 0) {
  v = float(x[size_t(c) * size_t(t_in) + size_t(to + 1u)]);
} else {
  if (to > 0u) {
    v = float(x[size_t(c) * size_t(t_in) + size_t(to - 1u)]);
  }
}
out[size_t(c) * size_t(t_out) + size_t(to)] = static_cast<OutT>(v);
