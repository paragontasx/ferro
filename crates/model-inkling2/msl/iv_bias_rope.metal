// iv_bias_rope: written for hivengine, from mlx-lm `VisionRotaryEmbedding` and
// `_apply_rotary_pos_emb_vision` (read, not copied). One thread per (row, head, pair) of y [rows][H * HD] F32:
// x = y + bias (when HAS_B), then, when ROPE, the pair (x[2p], x[2p + 1]) of tower row t = row0 + row turns by
// angle = position * inv_freq (F32): pairs p < HD/4 by the column, the rest by the row; the class row t = 0 sits at
// (0, 0), patch row t at (grid row + 1, grid col + 1). out = (x0 c - x1 s, x1 c + x0 s), precise sin and cos.
#pragma clang fp contract(off)
const uint t = thread_position_in_grid.x;
const uint P = uint(HD) / 2u;
const uint W = uint(heads) * uint(HD);
const uint row = t / (W / 2u);
if (row >= uint(rows)) return;
const uint rem = t % (W / 2u);
const uint p = rem % P;
const size_t at = size_t(row) * W + size_t(rem / P) * uint(HD) + 2u * p;
float x0 = y[at];
float x1 = y[at + 1];
if (HAS_B) {
  x0 = x0 + float(bias[at % W]);
  x1 = x1 + float(bias[at % W + 1]);
}
if (ROPE) {
  const uint tr = uint(row0) + row;
  uint gr = 0u;
  uint gc = 0u;
  if (tr > 0u) {
    const uint i = tr - 1u;
    const uint m = uint(merge);
    const uint bw = uint(gw) / m;
    gr = i / (m * m * bw) * m + i / m % m + 1u;
    gc = i / (m * m) % bw * m + i % m + 1u;
  }
  const uint Q = uint(HD) / 4u;
  const float a = p < Q ? float(gc) * inv_freq[p] : float(gr) * inv_freq[p - Q];
  const float c = metal::precise::cos(a);
  const float s = metal::precise::sin(a);
  const float o0 = x0 * c - x1 * s;
  const float o1 = x1 * c + x0 * s;
  x0 = o0;
  x1 = o1;
}
out[at] = static_cast<OutT>(x0);
out[at + 1] = static_cast<OutT>(x1);
