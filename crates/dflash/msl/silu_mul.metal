// ds_silu_mul: written for hivengine. BF16(silu(g) * u) with silu(g) = BF16(g * sigmoid(g))
// and the sigmoid from ops' BF16 table, exactly ops' silu_bf16 followed by one BF16 product.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
const bfloat16_t v = g[i];
const float s = float(bfloat16_t(float(v) * float(table[as_type<ushort>(v)])));
out[i] = bfloat16_t(s * float(u[i]));
