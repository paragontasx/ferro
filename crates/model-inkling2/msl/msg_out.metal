// msg_out: written for hivengine. out = OutT((1 - tanh(f)) * h + tanh(g) * m), FP32, elementwise.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
const float a = (1.0f - metal::precise::tanh(float(f[i]))) * float(h[i]);
const float b = metal::precise::tanh(float(g[i])) * float(m[i]);
out[i] = static_cast<OutT>(a + b);
