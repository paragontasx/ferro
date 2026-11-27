// conv_state_next: written for hivengine. The last K-1 rows of [state (K-1 rows); x (T rows)],
// a bit copy on unsigned words.
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
const uint r = i / uint(C);
const uint c = i % uint(C);
const uint keep = uint(K) - 1u;
const uint s = uint(T) + r;
out[i] = s < keep ? state[size_t(s) * uint(C) + c] : x[size_t(s - keep) * uint(C) + c];
