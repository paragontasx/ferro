// conv1d: clean-room 1D convolution [C_in, T_in] -> [C_out, T_out] with stride, dilation, groups,
// optional bias, and zero or reflect padding. FP32 accumulation, single cast to OutT.
#pragma clang fp contract(off)
const uint to = thread_position_in_grid.x;
const uint co = thread_position_in_grid.y;
if (to >= uint(t_out) || co >= uint(c_out)) return;

const uint g = co / uint(c_out_per_group);
const uint ci_base = g * uint(c_in_per_group);
const size_t w_co_base = size_t(co) * size_t(c_in_per_group) * size_t(k_size);

float acc = HAS_BIAS ? float(bias[co]) : 0.0f;
const int t_in_i = int(t_in);
const int base_src = int(to * uint(stride)) - int(pad_left);
const int period = uint(t_in) > 1u ? int(2u * (uint(t_in) - 1u)) : 1;

for (uint ci = 0u; ci < uint(c_in_per_group); ++ci) {
  const size_t x_row = size_t(ci_base + ci) * size_t(t_in);
  const size_t w_row = w_co_base + size_t(ci) * size_t(k_size);
  for (uint k = 0u; k < uint(k_size); ++k) {
    const int src = base_src + int(k * uint(dilation));
    if (PAD_REFLECT) {
      int idx = 0;
      if (uint(t_in) > 1u) {
        int m = src % period;
        if (m < 0) m += period;
        idx = m < t_in_i ? m : (period - m);
      }
      acc += float(x[x_row + size_t(idx)]) * float(w[w_row + k]);
    } else {
      if (src >= 0 && src < t_in_i) {
        acc += float(x[x_row + size_t(src)]) * float(w[w_row + k]);
      }
    }
  }
}
out[size_t(co) * size_t(t_out) + to] = static_cast<OutT>(acc);
