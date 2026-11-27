// ds_rope: written for hivengine. NeoX ("rotate half") RoPE of rows of `heads`
// heads × head_dim BF16 values at one position per row, from the host's f32 cos/sin table [rows][head_dim / 2]:
// x_i <- BF16(x_i*c - x_j*s), x_j <- BF16(x_j*c + x_i*s), j = i + head_dim/2. Row r is written to output row
// (dst_base + r) % dst_cap (the ring's slot when the output is a ring, else dst_base 0, dst_cap rows).
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
const uint hd = uint(head_dim);
const uint half_d = hd / 2u;
const uint per_row = uint(heads) * half_d;
if (i >= uint(rows) * per_row) return;
const uint r = i / per_row;
const uint h = (i % per_row) / half_d;
const uint k = i % half_d;
const size_t src = size_t(r) * uint(heads) * hd + h * hd + k;
const uint dr = (uint(dst_base) + r) % uint(dst_cap);
const size_t dst = size_t(dr) * uint(heads) * hd + h * hd + k;
const float a = float(x[src]);
const float b = float(x[src + half_d]);
const float c = cs[size_t(r) * half_d + k];
const float s = sn[size_t(r) * half_d + k];
const float ac = a * c;
const float bs = b * s;
const float bc = b * c;
const float a_s = a * s;
out[dst] = bfloat16_t(ac - bs);
out[dst + half_d] = bfloat16_t(bc + a_s);
