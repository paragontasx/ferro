// geglu_tanh: written for hivengine. OutT(f32(OutT(gelu_pytorch_tanh(f32(gate)))) * f32(up)).
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
const float u = float(gate[i]);
const float inner = clamp(0.7978845608028654f * (u + 0.044715f * u * u * u), -15.0f, 15.0f);
const float g = 0.5f * u * (1.0f + metal::precise::tanh(inner));
const float g_q = float(static_cast<OutT>(g));
out[i] = static_cast<OutT>(g_q * float(up[i]));
