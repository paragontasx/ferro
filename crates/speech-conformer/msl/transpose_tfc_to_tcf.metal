// transpose_tfc_to_tcf: written for speech-conformer.
// Transposes [T, F, C] (NHWC) -> [T, C, F] (C outer, F inner) for pre_encode.out linear projection.
const uint idx = thread_position_in_grid.x;
const uint total = t_dim * c_dim * f_dim;
if (idx >= total) return;
const uint cf = c_dim * f_dim;
const uint t = idx / cf;
const uint rem = idx - t * cf;
const uint c = rem / f_dim;
const uint f = rem - c * f_dim;
out[idx] = static_cast<OutT>(x[(size_t(t) * size_t(f_dim) + size_t(f)) * size_t(c_dim) + size_t(c)]);
