// tail_advance_all4: written for hivengine (hrnax-fuse). Fuses all 4 conv tail slabs
// (KIn, VIn, AttnOut, MlpOut) across all V visits into ONE dispatch at commit / commit_path.
// Exact same per-channel arithmetic as tail_advance_batch.metal.
//
// Templates: PATH (bool)
// Inputs: p0, p1, p2, p3 (pending slabs), path (U32 or dummy), c_kv, c_h, K, n, spare, V
// Outputs: t0, t1, t2, t3 (tail slabs)
// Launch: grid = [max(c_kv, c_h), V, 4], group = [256, 1, 1]
const uint c = thread_position_in_grid.x;
const uint v = thread_position_in_grid.y;
const uint kind = thread_position_in_grid.z;
const uint CC = (kind < 2u) ? uint(c_kv) : uint(c_h);
if (c >= CC || v >= uint(V)) return;

const device float* pend = (kind == 0u) ? p0 : ((kind == 1u) ? p1 : ((kind == 2u) ? p2 : p3));
device float* tail = (kind == 0u) ? t0 : ((kind == 1u) ? t1 : ((kind == 2u) ? t2 : t3));

const uint keep = uint(K) - 1u;
const uint N = uint(n);
const size_t tb = size_t(v) * keep * CC;
const size_t pb = size_t(v) * uint(spare) * CC;
float vals[7];
for (uint r = 0u; r < keep; ++r) {
  const uint s = N + r;
  if (s < keep) {
    vals[r] = tail[tb + size_t(s) * CC + c];
  } else {
    const uint src_r = PATH ? uint(path[s - keep]) : (s - keep);
    vals[r] = pend[pb + size_t(src_r) * CC + c];
  }
}
for (uint r = 0u; r < keep; ++r) {
  tail[tb + size_t(r) * CC + c] = vals[r];
}
