// res_combine: out[i] = (a[i] + b[i]) * scale.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
out[i] = static_cast<OutT>((float(a[i]) + float(b[i])) * scale);
