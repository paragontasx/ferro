// upsample_nearest_2x: out[c, t] = x[c, t / 2] for x[C, T_in] -> out[C, 2 * T_in].
const uint to = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
const uint u_tout = uint(t_in) * 2u;
if (to >= u_tout || c >= uint(channels)) return;
out[size_t(c) * size_t(u_tout) + size_t(to)] = static_cast<OutT>(float(x[size_t(c) * size_t(t_in) + size_t(to >> 1u)]));
