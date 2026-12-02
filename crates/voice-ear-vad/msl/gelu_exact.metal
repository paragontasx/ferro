// gelu_exact: clean-room exact GELU (0.5 * x * (1 + erf(x / sqrt(2)))) in FP32.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
out[i] = ear_gelu_exact(float(x[i]));
