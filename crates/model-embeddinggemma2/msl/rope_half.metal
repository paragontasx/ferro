// rope_half: written for hivengine. Half-split rotate_half RoPE on [B, L, H, D].
// inv_freq = 1 / (rope_theta ** (2k / D)) in FP32, angles = pos * inv_freq,
// cos/sin rounded to OutT, rotated = [-x[..., D/2:], x[..., :D/2]].
#pragma clang fp contract(off)
const uint k = thread_position_in_grid.x;
const uint h = thread_position_in_grid.y;
const uint row = thread_position_in_grid.z;
const uint half_d = uint(head_dim) >> 1u;
if (k >= half_d || h >= uint(num_heads) || row >= uint(total_rows)) return;
const uint pos = row % uint(seq_len);
const float exponent = float(2u * k) / float(uint(head_dim));
const float inv_freq = 1.0f / metal::precise::pow(rope_theta, exponent);
const float angle = float(pos) * inv_freq;
const float c = float(static_cast<OutT>(metal::precise::cos(angle)));
const float s = float(static_cast<OutT>(metal::precise::sin(angle)));
const size_t base = (size_t(row) * uint(num_heads) + h) * uint(head_dim);
const float x0 = float(x[base + k]);
const float x1 = float(x[base + half_d + k]);
out[base + k] = static_cast<OutT>(x0 * c - x1 * s);
out[base + half_d + k] = static_cast<OutT>(x1 * c + x0 * s);
