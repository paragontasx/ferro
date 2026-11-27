// add: written for hivengine. OutT(f32(a) + f32(b)), one rounding.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
out[i] = static_cast<OutT>(static_cast<float>(a[i]) + static_cast<float>(b[i]));
