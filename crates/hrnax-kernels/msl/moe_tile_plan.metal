// From-scratch GPU tile table and inverse permutation builder for routed MoE prefill (experts <= 512).
// Partitions sorted expert slots `sids[0..nslots]` into contiguous M-tiles of height <= TM,
// and computes `inv_ord[uint(ord[i])] = i` for fixed-order weighted scatter reduction.
//
// Templates: TM (8, 16, 32, or 64)
// Inputs: sids (U32, [nslots]), ord (I32, [nslots]),
//         nslots (U32 scalar), experts (U32 scalar), max_tiles (U32 scalar)
// Outputs: tile_exp (U32, [max_tiles]), tile_off (U32, [max_tiles]),
//          tile_len (U32, [max_tiles]), inv_ord (U32, [nslots])
// Launch: grid = [256, 1, 1], group = [256, 1, 1]

const uint tid = thread_index_in_threadgroup;
const uint nt = threads_per_threadgroup.x;

threadgroup uint tg_first[512];
threadgroup uint tg_len[512];
threadgroup uint tg_tiles[512];
threadgroup uint tg_base[512];

for (uint t = tid; t < max_tiles; t += nt) {
  tile_len[t] = 0u;
  tile_exp[t] = 0u;
  tile_off[t] = 0u;
}
for (uint i = tid; i < nslots; i += nt) {
  inv_ord[uint(ord[i])] = i;
}
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

for (uint e = tid; e < experts; e += nt) {
  uint lo = 0u;
  uint hi = nslots;
  while (lo < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (sids[mid] < e) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  const uint first = lo;
  hi = nslots;
  while (lo < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (sids[mid] <= e) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  const uint len = lo - first;
  tg_first[e] = first;
  tg_len[e] = len;
  tg_tiles[e] = (len + uint(TM) - 1u) / uint(TM);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
  uint acc = 0u;
  for (uint e = 0u; e < experts; ++e) {
    tg_base[e] = acc;
    acc += tg_tiles[e];
  }
#ifdef EMIT_INDIRECT
  ind_args[0] = acc;
  ind_args[1] = n_tiles_gu;
  ind_args[2] = 1u;
  ind_args[3] = acc;
  ind_args[4] = n_tiles_dn;
  ind_args[5] = 1u;
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint e = tid; e < experts; e += nt) {
  const uint base = tg_base[e];
  const uint nt_e = tg_tiles[e];
  const uint first = tg_first[e];
  const uint len = tg_len[e];
  for (uint j = 0u; j < nt_e; ++j) {
    tile_exp[base + j] = e;
    tile_off[base + j] = first + j * uint(TM);
    tile_len[base + j] = min(uint(TM), len - j * uint(TM));
  }
}
