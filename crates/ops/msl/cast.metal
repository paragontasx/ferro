// cast: written for hivengine. OutT(x): round to nearest even; widening is exact.
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
out[i] = static_cast<OutT>(static_cast<float>(x[i]));
