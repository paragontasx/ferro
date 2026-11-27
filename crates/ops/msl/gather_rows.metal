// gather_rows: written for hivengine. out[i][r][:] = table[ids[i]][:] for r < repeat, a bit copy
// on unsigned words; an id at or past the table's rows writes zeros.
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
const uint d = i % uint(width);
const uint slot = (i / uint(width)) / uint(repeat);
const uint id = ids[slot];
out[i] = id < uint(rows) ? table[size_t(id) * size_t(width) + d] : 0;
