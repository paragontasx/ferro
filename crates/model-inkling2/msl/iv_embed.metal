// iv_embed: written for hivengine, from mlx-lm `VisionEmbeddings` (read, not copied).
// One thread per (row, channel) of a tile of h F32 [D]-wide rows: with `with_cls` row 0 is class + class position and
// the next n rows are patches i0.., else the n rows are patches i0... Patch i (pe row i - i0) sits at grid (row, col) (merge blocks in raster order, then the merge x merge patches of a block): its patch embedding
// pe[i] plus the bilinear position term from the side x side table, taps and weights in F32 as the reference takes
// them (src = (index + 0.5) * side / size - 0.5; weight = max(1 - |src - tap|, 0); taps clipped after), the four
// products summed in tap order.
#pragma clang fp contract(off)
const uint t = thread_position_in_grid.x;
const uint D = uint(d);
const uint r = t / D;
const uint c = t % D;
const uint wc = uint(with_cls);
if (r >= uint(n) + wc) return;
if (wc == 1u && r == 0u) {
  h[c] = float(cls[c]) + float(cls_pos[c]);
  return;
}
const uint li = r - wc;
const uint i = uint(i0) + li;
const uint m = uint(merge);
const uint bw = uint(gw) / m;
const uint row = i / (m * m * bw) * m + i / m % m;
const uint col = i / (m * m) % bw * m + i % m;
const uint S = uint(side);
const float sr = (float(row) + 0.5f) * float(S) / float(uint(gh)) - 0.5f;
const float sc = (float(col) + 0.5f) * float(S) / float(uint(gw)) - 0.5f;
const float fr = floor(sr);
const float fc = floor(sc);
float acc = 0.0f;
bool first = true;
for (uint a = 0; a < 2u; ++a) {
  const float tr = fr + float(a);
  const float wr = max(1.0f - fabs(sr - tr), 0.0f);
  const uint ir = uint(clamp(tr, 0.0f, float(S - 1u)));
  for (uint b = 0; b < 2u; ++b) {
    const float tc = fc + float(b);
    const float wc = max(1.0f - fabs(sc - tc), 0.0f);
    const uint ic = uint(clamp(tc, 0.0f, float(S - 1u)));
    const float v = float(pos[size_t(ir * S + ic) * D + c]) * (wr * wc);
    acc = first ? v : acc + v;
    first = false;
  }
}
h[size_t(r) * D + c] = float(pe[size_t(li) * D + c]) + acc;
