// tail_advance_batch: written for hivengine. Advances all V visits of one tail kind in a single
// launch: tails [V][K-1][C] F32, pending [V][spare][C] F32. When PATH is true, reads accepted rows from `path[0..n]`
// instead of contiguous `0..n` (F4 tree commit). Identical per-visit arithmetic to tail_advance.metal.
const uint c = thread_position_in_grid.x;
const uint v = thread_position_in_grid.y;
const uint CC = uint(C);
if (c >= CC || v >= uint(V)) return;
const uint keep = uint(K) - 1u;
const uint N = uint(n);
const size_t tb = size_t(v) * keep * CC;
const size_t pb = size_t(v) * uint(spare) * CC;
float vals[7];
for (uint r = 0u; r < keep; ++r) {
  const uint s = N + r;
  if (s < keep) {
    vals[r] = tails[tb + size_t(s) * CC + c];
  } else {
    const uint src_r = PATH ? uint(path[s - keep]) : (s - keep);
    vals[r] = pending[pb + size_t(src_r) * CC + c];
  }
}
for (uint r = 0u; r < keep; ++r) {
  tails[tb + size_t(r) * CC + c] = vals[r];
}
