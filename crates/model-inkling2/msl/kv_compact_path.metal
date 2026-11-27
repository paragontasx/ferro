// kv_compact_path: written for hivengine. Compacts the accepted path's K/V
// rows from tentative slots `(pos0 + path[d]) % cap` into contiguous committed slots `(pos0 + d) % cap` in strict
// ascending depth order `d = 0..keep`. Because the tree is topological (`path[d] >= d`), each thread looping over
// `d` sequentially for its own channel `c` never overwrites an unread source slot.
const uint c = thread_position_in_grid.x;
const uint W = uint(w);
if (c >= W) return;
const uint P0 = uint(pos0);
const uint CAP = uint(cap);
const uint K = uint(keep);
for (uint d = 0u; d < K; ++d) {
  const uint src_r = path[d];
  if (src_r != d) {
    const size_t src_idx = size_t((P0 + src_r) % CAP) * W + c;
    const size_t dst_idx = size_t((P0 + d) % CAP) * W + c;
    ks[dst_idx] = ks[src_idx];
    vs[dst_idx] = vs[src_idx];
  }
}
