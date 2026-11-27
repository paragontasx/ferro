// sigmoid_native: written for hivengine. MLX's sigmoid expression on bfloat, evaluated for every
// BF16 value: y = 1 / (1 + exp(|x|)) with abs and exp in FP32 rounded to BF16 and the rest native bfloat operators;
// x < 0 ? y : 1 - y. A diagnostic: the engine's table is built on the host.
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
const bfloat16_t x = as_type<bfloat16_t>(ushort(i));
const bfloat16_t ax = bfloat16_t(abs(float(x)));
const bfloat16_t e = bfloat16_t(precise::exp(float(ax)));
const bfloat16_t one = bfloat16_t(1.0f);
const bfloat16_t y = one / (one + e);
out[i] = x < bfloat16_t(0.0f) ? y : bfloat16_t(one - y);
