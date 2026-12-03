// avg3: out[i] = (a[i] + b[i] + c[i]) * inv_k.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
out[i] = static_cast<OutT>((float(a[i]) + float(b[i]) + float(c[i])) * inv_k);
