// tail_advance: written for hivengine. In place, one thread per channel: the tail (K-1 rows,
// FP32) becomes the last K-1 rows of [tail; src[0..n]]. Each thread reads every value it needs before it writes.
const uint c = thread_position_in_grid.x;
if (c >= uint(C)) return;
const uint CC = uint(C);
const uint keep = uint(K) - 1u;
const uint N = uint(n);
float v[7];
for (uint r = 0; r < keep; ++r) {
  const uint s = N + r;
  v[r] = s < keep ? tail[size_t(s) * CC + c] : float(src[size_t(s - keep) * CC + c]);
}
for (uint r = 0; r < keep; ++r) tail[size_t(r) * CC + c] = v[r];
