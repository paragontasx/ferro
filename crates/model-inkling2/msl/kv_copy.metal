// kv_copy: written for hivengine. A bit copy of the K and V rows of positions p0 .. p0 + n
// from one store layout (rows (pos - so) % sc) to another ((pos - do_) % dc); one thread per element.
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
const uint W = uint(w);
const uint p = uint(p0) + i / W;
const uint c = i % W;
const size_t s = size_t((p - uint(so)) % uint(sc)) * W + c;
const size_t d = size_t((p - uint(do_)) % uint(dc)) * W + c;
dk[d] = sk[s];
dv[d] = sv[s];
