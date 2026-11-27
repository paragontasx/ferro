// tau: written for hivengine. out[r] = 1 + alpha * log(max((pos + 1) / n_floor, 1)), FP32
// (precise::log), one thread per row. When TREE is true, pos = pos0 + depths[r]; otherwise pos0 + r.
#pragma clang fp contract(off)
const uint r = thread_position_in_grid.x;
if (r >= uint(rows)) return;
const uint d = TREE ? uint(depths[r]) : r;
const float p = float(uint(pos0) + d + 1u);
out[r] = 1.0f + alpha * metal::precise::log(max(p / n_floor, 1.0f));
