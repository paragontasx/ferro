// leaky_relu: out[i] = x[i] >= 0 ? x[i] : x[i] * slope.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
const float v = float(x[i]);
out[i] = static_cast<OutT>(v >= 0.0f ? v : (v * slope));
