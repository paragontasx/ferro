// scale: written for hivengine. OutT(f32(x) * s) with s an FP32 scalar, one rounding.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
out[i] = static_cast<OutT>(static_cast<float>(x[i]) * s);
