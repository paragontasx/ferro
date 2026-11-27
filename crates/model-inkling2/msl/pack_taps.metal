// pack_taps: written for hivengine.
// Repacks captured taps from tap-major FP32 [num_taps][total_rows][hidden] into row-major BF16
// [keep_rows][num_taps * hidden] for rows [row_start .. row_start + keep_rows) (or `path[0..keep_rows]` when PATH).
// Read-only on src; round-to-nearest-even BF16 conversion.
#pragma clang fp contract(off)
const uint col = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint tap_row = uint(num_taps) * uint(hidden);
if (col >= tap_row || r >= uint(keep_rows)) return;
const uint t = col / uint(hidden);
const uint h = col - t * uint(hidden);
const uint src_r = PATH ? uint(path[r]) : (uint(row_start) + r);
const size_t src_idx = (size_t(t) * uint(total_rows) + src_r) * uint(hidden) + h;
const size_t dst_idx = size_t(r) * tap_row + col;
out[dst_idx] = bfloat(src[src_idx]);
