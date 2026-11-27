// sigmoid_bf16: written for hivengine. The BF16 sigmoid by table lookup.
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
out[i] = table[as_type<ushort>(x[i])];
