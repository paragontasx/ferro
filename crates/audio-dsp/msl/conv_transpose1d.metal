// conv_transpose1d: clean-room 1D transposed convolution [C_in, T_in] -> [C_out, T_out]
// using gather indexing (no atomics), PyTorch weight layout [C_in, C_out/groups, K].
#pragma clang fp contract(off)
const uint to = thread_position_in_grid.x;
const uint co = thread_position_in_grid.y;
if (to >= uint(t_out) || co >= uint(c_out)) return;

const uint g = co / uint(c_out_per_group);
const uint co_local = co % uint(c_out_per_group);
const uint ci_base = g * uint(c_in_per_group);

float acc = HAS_BIAS ? float(bias[co]) : 0.0f;
const int numer_base = int(to) + int(padding);
const int stride_i = int(stride);
const int t_in_i = int(t_in);

for (uint ci = 0u; ci < uint(c_in_per_group); ++ci) {
  const uint ci_abs = ci_base + ci;
  const size_t x_row = size_t(ci_abs) * size_t(t_in);
  const size_t w_row =
      (size_t(ci_abs) * size_t(c_out_per_group) + co_local) * size_t(k_size);
  for (uint k = 0u; k < uint(k_size); ++k) {
    const int num = numer_base - int(k * uint(dilation));
    if (num >= 0 && (num % stride_i) == 0) {
      const int ti = num / stride_i;
      if (ti < t_in_i) {
        acc += float(x[x_row + size_t(ti)]) * float(w[w_row + k]);
      }
    }
  }
}
out[size_t(co) * size_t(t_out) + to] = static_cast<OutT>(acc);
