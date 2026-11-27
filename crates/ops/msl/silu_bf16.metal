// silu_bf16: written for hivengine. BF16(x * sigmoid(x)) with the sigmoid already rounded to
// BF16 (the table); the product of two BF16 values is exact in FP32, so there is one rounding.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
const bfloat16_t v = x[i];
out[i] = bfloat16_t(float(v) * float(table[as_type<ushort>(v)]));
