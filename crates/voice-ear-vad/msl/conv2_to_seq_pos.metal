// conv2_to_seq_pos: fused exact GELU + [C, T] -> [T, C] transpose + positional embedding add.
#pragma clang fp contract(off)
const uint t = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
if (t >= uint(t_len) || c >= uint(c_dim)) return;
float v = ear_gelu_exact(float(conv2[size_t(c) * size_t(t_len) + t]));
out[size_t(t) * size_t(c_dim) + c] = v + float(pos[size_t(t) * size_t(c_dim) + c]);
