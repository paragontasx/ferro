// transpose_2d: out[c, r] = x[r, c] for x[rows, cols] -> out[cols, rows].
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
if (c >= uint(cols) || r >= uint(rows)) return;
out[size_t(c) * size_t(rows) + size_t(r)] = static_cast<OutT>(float(x[size_t(r) * size_t(cols) + size_t(c)]));
