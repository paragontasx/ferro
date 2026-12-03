// qwen2_swiglu: fused SiLU(gate) * up in FP32.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
const float g = float(gate[i]);
const float silu = g / (1.0f + metal::exp(-g));
out[i] = silu * float(up[i]);
