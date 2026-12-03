// qwen2_rope: standard split-half RoPE on [seq_len, num_heads, head_dim] using precomputed
// cos_tab/sin_tab [max_seq, head_dim / 2].
#pragma clang fp contract(off)
const uint j = thread_position_in_grid.x;
const uint h = thread_position_in_grid.y;
const uint pos = thread_position_in_grid.z;
const uint half_d = uint(head_dim) >> 1u;
if (j >= half_d || h >= uint(num_heads) || pos >= uint(seq_len)) return;

const size_t base = (size_t(pos) * size_t(num_heads) + size_t(h)) * size_t(head_dim);
const float x1 = float(x[base + size_t(j)]);
const float x2 = float(x[base + size_t(j + half_d)]);
const float c = float(cos_tab[size_t(pos) * size_t(half_d) + size_t(j)]);
const float s = float(sin_tab[size_t(pos) * size_t(half_d) + size_t(j)]);
out[base + size_t(j)] = x1 * c - x2 * s;
out[base + size_t(j + half_d)] = x2 * c + x1 * s;
