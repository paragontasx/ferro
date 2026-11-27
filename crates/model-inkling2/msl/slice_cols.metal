// slice_cols: written for hivengine.
// Copies the first `keep` FP32 columns of each row from x[rows][V] to out[rows][keep] (no soft cap),
// used by InklingDraftTarget::head_gpu when the head is padded beyond `unpadded_vocab`.
#pragma clang fp contract(off)
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
if (c >= uint(keep) || r >= uint(rows)) return;
out[size_t(r) * uint(keep) + c] = x[size_t(r) * uint(V) + c];
