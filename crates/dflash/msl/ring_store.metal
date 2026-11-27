// ds_ring_store: written for hivengine. A bit copy of rows of `width` 16-bit words into ring rows
// (dst_base + r) % dst_cap.
const uint i = thread_position_in_grid.x;
const uint w = uint(width);
if (i >= uint(rows) * w) return;
const uint r = i / w;
const uint dr = (uint(dst_base) + r) % uint(dst_cap);
out[size_t(dr) * w + (i % w)] = x[i];
