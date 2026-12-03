// residual_add: written for speech-conformer.
// out[i] = OutT(float(x[i]) + alpha * float(y[i])).
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= n) return;
out[i] = static_cast<OutT>(float(x[i]) + alpha * float(y[i]));
