// attn_prefill: written for hivengine. One threadgroup per (tile of rt
// rows, key head); one simdgroup per (row of the tile, query head of the group). All simdgroups in the threadgroup
// cooperatively stage K and V tiles into threadgroup memory (24x reuse across 8 rows x 3 query heads, 100% coalesced
// loads, zero bank conflicts) while each live row folds only its own visible keys [a, b] in ascending chunk and
// position order — bit-equal to attn_part + attn_combine.
const uint tile = threadgroup_position_in_grid.x;
const uint kvh = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
constexpr uint ND = (uint(HD) + 31u) / 32u;
const uint HKV = uint(hkv);
const uint G = uint(hq) / HKV;
const uint r0 = tile * uint(rt);
const uint r1 = min(r0 + uint(rt), uint(rows)) - 1u;
const uint row = r0 + sg / G;
const bool live = row < uint(rows);
const uint h = kvh * G + sg % G;
const uint p = uint(pos0) + (live ? row : r0);
const uint lo = ik_attn_lo(p, uint(window));
const uint p_min = uint(pos0) + r0;
const uint p_max = uint(pos0) + r1;
const uint lo_min = ik_attn_lo(p_min, uint(window));
const size_t qr = size_t(live ? row : r0) * uint(hq) + h;

float M = -INFINITY;
float L = 0.0f;
float O[ND];
for (uint i = 0; i < ND; ++i) O[i] = 0.0f;

#ifdef IK_Q8
constexpr uint SB = 8u;
threadgroup float k_tile[SB * HD];
threadgroup float v_tile[SB * HD];
threadgroup float rel_tile[16u * 25u];
#else
constexpr uint SB = (sizeof(StoreT) <= 2u) ? 16u : 8u;
threadgroup StoreT k_tile[SB * HD];
threadgroup StoreT v_tile[SB * HD];
threadgroup float rel_tile[16u * 25u];
#endif

const uint c_first = lo_min / uint(CHUNK);
const uint c_last = p_max / uint(CHUNK);
for (uint c = c_first; c <= c_last; ++c) {
  const uint ca = c * uint(CHUNK);
  const uint cb = ca + uint(CHUNK) - 1u;
  const uint ta = max(lo_min, ca);
  const uint tb = min(p_max, cb);
  const uint a = max(lo, ca);
  const uint b = min(p, cb);
  const bool row_in_chunk = live && (a <= b);
  float m = -INFINITY;
  float l = 0.0f;
  float o[ND];
  for (uint i = 0; i < ND; ++i) o[i] = 0.0f;
  if (ta <= tb) {
#ifdef IK_Q8
    ik_attn_keys_q8_tiled<HD, DR, SB, QG>(ta, tb, p_min, p_max, row_in_chunk, a, b, p, lane, tid, nt, q + qr * uint(HD),
                                          r + qr * uint(DR), relp, uint(rel_len), ks, vs, ksc, vsc, kvh, HKV,
                                          uint(cap), uint(origin), scale, k_tile, v_tile, rel_tile, m, l, o);
#else
    ik_attn_keys_tiled<HD, DR, SB>(ta, tb, p_min, p_max, row_in_chunk, a, b, p, lane, tid, nt, q + qr * uint(HD),
                                   r + qr * uint(DR), relp, uint(rel_len), ks, vs, kvh, HKV, uint(cap), uint(origin),
                                   scale, k_tile, v_tile, rel_tile, m, l, o);
#endif
  }
  if (row_in_chunk) {
    ik_attn_fold<ND>(M, L, O, m, l, o);
  }
}
if (live) {
  ik_attn_sink(M, L, O, ND, float(sink[qr]));
  if (HD == 128) {
    const uint d0 = lane * 4u;
    for (uint i = 0; i < 4u; ++i) {
      float v = O[i] / L;
      if (HAS_G) v = v * (1.0f / (1.0f + metal::exp(-float(gate[qr * 128u + d0 + i]))));
      out[qr * 128u + d0 + i] = static_cast<OutT>(v);
    }
  } else {
    for (uint i = 0; i < ND; ++i) {
      const uint d = lane + 32u * i;
      if (d < uint(HD)) {
        float v = O[i] / L;
        if (HAS_G) v = v * (1.0f / (1.0f + metal::exp(-float(gate[qr * uint(HD) + d]))));
        out[qr * uint(HD) + d] = static_cast<OutT>(v);
      }
    }
  }
}
