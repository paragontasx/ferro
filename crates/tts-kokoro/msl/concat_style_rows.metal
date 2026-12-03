// concat_style_rows: for x[L, C] and s[S], write out[L, C + S] with [x[l, :], s[:]].
const uint col = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint stride = uint(channels) + uint(style_dim);
if (col >= stride || row >= uint(seq_len)) return;
float v = (col < uint(channels))
    ? float(x[size_t(row) * size_t(channels) + size_t(col)])
    : float(style_vec[col - uint(channels)]);
out[size_t(row) * size_t(stride) + size_t(col)] = static_cast<OutT>(v);
