// softcap: written for hivengine. out = OutT(precise::tanh(x / cap) * cap), FP32, one thread
// per element.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
out[i] = static_cast<OutT>(metal::precise::tanh(float(x[i]) / cap) * cap);
