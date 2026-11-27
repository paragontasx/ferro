// attn_part: written for hivengine. One threadgroup per (row tile of rt
// rows, key head, chunk c0 + y); one simdgroup per (row of the tile, query head of the group). Cooperatively stages K
// and V tiles once for all rows and query heads sharing kvh (3x reuse at 1 row, 12x reuse at 4-row tile). When SINGLE
// is true (nch == 1), applies sink + optional gate and writes out directly, eliminating attn_combine.
const uint g = threadgroup_position_in_grid.x;
const uint y = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
constexpr uint ND = (uint(HD) + 31u) / 32u;
const uint HKV = uint(hkv);
const uint G = uint(hq) / HKV;
const uint tile = g / HKV;
const uint kvh = g % HKV;
const uint r0 = tile * uint(rt);
const uint r1 = min(r0 + uint(rt), uint(rows)) - 1u;
const uint row = r0 + sg / G;
const bool live = row < uint(rows);
const uint h = kvh * G + sg % G;
#ifdef IK_TREE
const uint p = uint(pos0) + (live ? uint(depths[row]) : 0u);
const uint lo = ik_attn_lo(p, uint(window));
const uint p_min = uint(pos0);
const uint p_max = uint(pos0) + uint(max_depth);
#else
const uint p = uint(pos0) + (live ? row : r0);
const uint lo = ik_attn_lo(p, uint(window));
const uint p_min = uint(pos0) + r0;
const uint p_max = uint(pos0) + r1;
#endif
const uint lo_min = ik_attn_lo(p_min, uint(window));
const uint c = uint(c0) + y;
const uint ca = c * uint(CHUNK);
const uint cb = ca + uint(CHUNK) - 1u;
const uint ta = max(lo_min, ca);
const uint tb = min(p_max, cb);
const uint a = max(lo, ca);
const uint b = min(p, cb);
const bool row_in_chunk = live && (a <= b);
const size_t qr = size_t(live ? row : r0) * uint(hq) + h;

float m = -INFINITY;
float l = 0.0f;
float o[ND];
for (uint i = 0; i < ND; ++i) o[i] = 0.0f;

#ifdef IK_TREE
#ifdef IK_Q8
constexpr uint SB = 8u;
threadgroup float k_tile[SB * HD];
threadgroup float v_tile[SB * HD];
if (ta <= tb) {
  ik_attn_keys_q8_tree<HD, DR, SB, QG>(ta, tb, uint(pos0), cb, row_in_chunk, row, a, b, p, lane, tid, nt,
                                       q + qr * uint(HD), r + qr * uint(DR), relp, uint(rel_len), ks, vs, ksc, vsc,
                                       leaf_masks, path_nodes, path_max_depth, uint(n_paths), kvh, HKV, uint(cap),
                                       uint(origin), scale, k_tile, v_tile, m, l, o);
}
#else
constexpr uint SB = (sizeof(StoreT) <= 2u) ? 16u : 8u;
threadgroup StoreT k_tile[SB * HD];
threadgroup StoreT v_tile[SB * HD];
if (ta <= tb) {
  ik_attn_keys_tree<HD, DR, SB>(ta, tb, uint(pos0), cb, row_in_chunk, row, a, b, p, lane, tid, nt, q + qr * uint(HD),
                                r + qr * uint(DR), relp, uint(rel_len), ks, vs, leaf_masks, path_nodes, path_max_depth,
                                uint(n_paths), kvh, HKV, uint(cap), uint(origin), scale, k_tile, v_tile, m, l, o);
}
#endif
#else
#ifdef IK_Q8
constexpr uint SB = 8u;
threadgroup float k_tile[SB * HD];
threadgroup float v_tile[SB * HD];
threadgroup float rel_tile[16u * 25u];
if (ta <= tb) {
  ik_attn_keys_q8_tiled<HD, DR, SB, QG>(ta, tb, p_min, p_max, row_in_chunk, a, b, p, lane, tid, nt, q + qr * uint(HD),
                                        r + qr * uint(DR), relp, uint(rel_len), ks, vs, ksc, vsc, kvh, HKV, uint(cap),
                                        uint(origin), scale, k_tile, v_tile, rel_tile, m, l, o);
}
#else
constexpr uint SB = (sizeof(StoreT) <= 2u) ? 16u : 8u;
threadgroup StoreT k_tile[SB * HD];
threadgroup StoreT v_tile[SB * HD];
threadgroup float rel_tile[16u * 25u];
if (ta <= tb) {
  ik_attn_keys_tiled<HD, DR, SB>(ta, tb, p_min, p_max, row_in_chunk, a, b, p, lane, tid, nt, q + qr * uint(HD),
                                 r + qr * uint(DR), relp, uint(rel_len), ks, vs, kvh, HKV, uint(cap), uint(origin),
                                 scale, k_tile, v_tile, rel_tile, m, l, o);
}
#endif
#endif

if (live) {
  if (SINGLE) {
    ik_attn_sink(m, l, o, ND, float(sink[qr]));
    if (HD == 128) {
      const uint d0 = lane * 4u;
      for (uint i = 0; i < 4u; ++i) {
        float v = o[i] / l;
        if (HAS_G) v = v * (1.0f / (1.0f + metal::exp(-float(gate[qr * 128u + d0 + i]))));
        part[qr * 128u + d0 + i] = static_cast<OutT>(v);
      }
    } else {
      for (uint i = 0; i < ND; ++i) {
        const uint d = lane + 32u * i;
        if (d < uint(HD)) {
          float v = o[i] / l;
          if (HAS_G) v = v * (1.0f / (1.0f + metal::exp(-float(gate[qr * uint(HD) + d]))));
          part[qr * uint(HD) + d] = static_cast<OutT>(v);
        }
      }
    }
  } else {
    const size_t pb = (qr * uint(nch) + y) * (uint(HD) + 2u);
    if (lane == 0u) {
      part[pb] = static_cast<OutT>(m);
      part[pb + 1] = static_cast<OutT>(l);
    }
    if (HD == 128) {
      const uint d0 = lane * 4u;
      for (uint i = 0; i < 4u; ++i) part[pb + 2 + d0 + i] = static_cast<OutT>(o[i]);
    } else {
      for (uint i = 0; i < ND; ++i) {
        const uint d = lane + 32u * i;
        if (d < uint(HD)) part[pb + 2 + d] = static_cast<OutT>(o[i]);
      }
    }
  }
}
