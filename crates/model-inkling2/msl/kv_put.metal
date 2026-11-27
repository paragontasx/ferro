// kv_put: written for hivengine. Rows of K and V at positions pos0 .. pos0 + n go to
// store rows (pos - origin) % cap, converted once to the store's type; one thread per element.
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
const uint W = uint(w);
const uint r = i / W;
const uint c = i % W;
const size_t slot = size_t((uint(pos0) + r - uint(origin)) % uint(cap));
ks[slot * W + c] = static_cast<StT>(float(k[i]));
vs[slot * W + c] = static_cast<StT>(float(v[i]));
