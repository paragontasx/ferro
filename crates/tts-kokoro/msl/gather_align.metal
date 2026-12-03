// gather_align: out[c, t] = src[c, indices[t]] for src[C, L], indices[T] -> out[C, T].
const uint t = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
if (t >= uint(t_out) || c >= uint(channels)) return;
const uint src_idx = indices[t];
out[size_t(c) * size_t(t_out) + size_t(t)] =
    static_cast<OutT>(float(src[size_t(c) * size_t(l_in) + size_t(src_idx)]));
