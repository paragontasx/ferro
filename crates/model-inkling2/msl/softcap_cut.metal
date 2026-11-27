// softcap_cut: written for hivengine. The logits: out[r][c] = tanh(x[r][c] / cap) · cap for
// the first KEEP columns of each row of V (the unpadded vocabulary); FP32, precise::tanh, one thread per output.
#pragma clang fp contract(off)
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
if (c >= uint(keep)) return;
const float v = float(x[size_t(r) * uint(V) + c]);
out[size_t(r) * uint(keep) + c] = metal::precise::tanh(v / cap) * cap;
