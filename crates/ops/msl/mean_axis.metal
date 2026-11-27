// mean_axis: written for hivengine. x [rows][m][d] -> [rows][d]: s = OutT(x0), s = OutT(s + x_j)
// for j = 1..m-1, out = OutT(s * inv) (MLX's BF16 mean: one rounding per add, then times BF16(1/m)).
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
const uint r = i / uint(d);
const uint c = i % uint(d);
OutT s = static_cast<OutT>(static_cast<float>(x[size_t(r) * uint(m) * uint(d) + c]));
for (uint j = 1; j < uint(m); ++j) {
  s = static_cast<OutT>(static_cast<float>(s) + static_cast<float>(x[(size_t(r) * uint(m) + j) * uint(d) + c]));
}
out[i] = static_cast<OutT>(static_cast<float>(s) * inv);
