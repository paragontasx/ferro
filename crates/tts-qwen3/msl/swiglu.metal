// swiglu: clean-room fused SwiGLU on concatenated [rows, 2 * inter] (gate in [0..inter], up in [inter..2*inter]).
// out[r, i] = OutT(silu(gate[r, i]) * up[r, i]), where silu(v) = v / (1 + exp(-v)).
// Launch: grid = [rows * inter, 1, 1], group = [256, 1, 1].
// Templates: OutT.

const uint idx = thread_position_in_grid.x;
const uint u_inter = uint(inter);
const uint total = uint(rows) * u_inter;
if (idx >= total) return;

const uint r = idx / u_inter;
const uint i = idx - r * u_inter;
const size_t row_base = size_t(r) * size_t(u_inter) * 2u;

const float g = float(gate_up[row_base + i]);
const float u = float(gate_up[row_base + u_inter + i]);
const float silu_g = float(static_cast<OutT>(g / (1.0f + exp(-g))));
out[idx] = static_cast<OutT>(silu_g * u);
