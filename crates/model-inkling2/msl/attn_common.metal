// attn_common: written for hivengine. Shared arithmetic for decode and prefill
// relative attention:
// - keys are taken in ascending position, in chunks of CHUNK aligned to absolute positions;
// - cooperative threadgroup staging loads K, V (4-wide vectorized at HD=128) and relp tiles once for all query heads
// and tile rows sharing kvh (<= 9.6 KiB TG memory, 2 barriers per tile, 0 bank conflicts on rel_tile[16*25]);
// - FlashAttention-2 block-SB online softmax: computes all SB scores in a tile via combined Q·K + R·relp single
// simd_sum, keeps scores in registers (zero sc_buf, zero simdgroup_barrier), evaluates exp() in parallel across SB
// lanes, broadcasts pj via simd_broadcast, and accumulates V with pure FMA vector ops. Fixed SB per StoreT guarantees
// bit-equality across row counts (1..8), tile sizes (rt, kt), and decode vs prefill.
#pragma clang fp contract(off)

// Cooperative tiled key loop for BF16/F32 store.
template <int HD, int DR, int SB, typename QT, typename RT, typename PT, typename KVT>
inline void ik_attn_keys_tiled(uint ta, uint tb, uint p_min, uint p_max, bool live, uint a, uint b, uint p, uint lane,
                               uint tid, uint nt, const device QT* qh, const device RT* rh, const device PT* relp,
                               uint rel_len, const device KVT* ks, const device KVT* vs, uint kvh, uint hkv, uint cap,
                               uint origin, float scale, threadgroup KVT* k_tile, threadgroup KVT* v_tile,
                               threadgroup float* rel_tile, thread float& m, thread float& l, thread float* o) {
  constexpr uint ND = (uint(HD) + 31u) / 32u;
  constexpr uint NDR = (uint(DR) + 31u) / 32u;
  const bool use_rel_tile = (DR <= 16) && ((p_max - p_min) < 8u);

  float r_reg[NDR];
  for (uint i = 0; i < NDR; ++i) {
    const uint ri = lane + 32u * i;
    r_reg[i] = (live && ri < uint(DR)) ? float(rh[ri]) : 0.0f;
  }

  if (HD == 128) {
    // Fast vectorized path for Inkling 2 Mini (HD = 128 = 32 lanes x 4 contiguous elements).
    const uint d0 = lane * 4u;
    float4 q4 = float4(0.0f);
    if (live) {
      const vec<QT, 4> qv = *(const device vec<QT, 4>*)(qh + d0);
      q4 = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;
    }
    float4 o4 = float4(o[0], o[1], o[2], o[3]);

    const uint base0 = (ta / uint(SB)) * uint(SB);
    for (uint base = base0; base <= tb; base += uint(SB)) {
      const uint load0 = ta > base ? (ta - base) : 0u;
      const uint n = min(uint(SB), tb - base + 1u);
      const uint total4 = (n - load0) * 32u;
      for (uint e = tid; e < total4; e += nt) {
        const uint t = load0 + (e >> 5u);
        const uint d4 = (e & 31u) * 4u;
        const size_t row_off = (size_t((base + t - origin) % cap) * hkv + kvh) * 128u + d4;
        *(threadgroup vec<KVT, 4>*)(k_tile + t * 128u + d4) = *(const device vec<KVT, 4>*)(ks + row_off);
        *(threadgroup vec<KVT, 4>*)(v_tile + t * 128u + d4) = *(const device vec<KVT, 4>*)(vs + row_off);
      }
      const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
      if (use_rel_tile && d_min < rel_len) {
        const uint d_cnt = min(p_max - base, rel_len - 1u) - d_min + 1u;
        for (uint e = tid; e < uint(DR) * 32u; e += nt) {
          const uint ri = e >> 5u;
          const uint c = e & 31u;
          if (c < d_cnt) {
            rel_tile[ri * 25u + c] = float(relp[size_t(ri) * rel_len + d_min + c]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (live && a <= base + n - 1u && b >= base) {
        const uint t0 = a > base ? (a - base) : 0u;
        const uint t1 = min(n, b - base + 1u);
        float tile_m = -INFINITY;
        float my_s = -INFINITY;
        for (uint t = t0; t < t1; ++t) {
          const uint kb = t * 128u + d0;
          const vec<KVT, 4> kv = *(const threadgroup vec<KVT, 4>*)(k_tile + kb);
          const float4 k4 = float4(float(kv.x), float(kv.y), float(kv.z), float(kv.w));
          float part = fma(q4.x, k4.x, fma(q4.y, k4.y, fma(q4.z, k4.z, q4.w * k4.w)));
          const uint dist = p - (base + t);
          if (dist < rel_len) {
            if (use_rel_tile) {
              if (lane < uint(DR)) part = fma(r_reg[0], rel_tile[lane * 25u + (dist - d_min)], part);
            } else {
              for (uint i = 0; i < NDR; ++i) {
                const uint ri = lane + 32u * i;
                if (ri < uint(DR)) part = fma(r_reg[i], float(relp[size_t(ri) * rel_len + dist]), part);
              }
            }
          }
          const float sj = simd_sum(part);
          if (lane == t) my_s = sj;
          tile_m = max(tile_m, sj);
        }
        if (tile_m > m) {
          const float al = metal::exp(m - tile_m);
          l = l * al;
          o4 = o4 * al;
          m = tile_m;
        }
        // Parallel exp across SB lanes (single exp latency for the entire tile, zero TG traffic).
        const bool in_blk = (lane >= t0 && lane < t1);
        const float pj_lane = in_blk ? metal::exp(my_s - m) : 0.0f;
        l = l + simd_sum(pj_lane);
        for (uint t = t0; t < t1; ++t) {
          const float pj = simd_broadcast(pj_lane, t);
          const uint vb = t * 128u + d0;
          const vec<KVT, 4> vv = *(const threadgroup vec<KVT, 4>*)(v_tile + vb);
          const float4 v4 = float4(float(vv.x), float(vv.y), float(vv.z), float(vv.w));
          o4 = fma(pj, v4, o4);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    o[0] = o4.x;
    o[1] = o4.y;
    o[2] = o4.z;
    o[3] = o4.w;
    return;
  }

  float q_reg[ND];
  for (uint i = 0; i < ND; ++i) {
    const uint d = lane + 32u * i;
    q_reg[i] = (live && d < uint(HD)) ? float(qh[d]) * scale : 0.0f;
  }
  const uint base0 = (ta / uint(SB)) * uint(SB);
  for (uint base = base0; base <= tb; base += uint(SB)) {
    const uint load0 = ta > base ? (ta - base) : 0u;
    const uint n = min(uint(SB), tb - base + 1u);
    const uint total = (n - load0) * uint(HD);
    for (uint e = tid; e < total; e += nt) {
      const uint t = load0 + e / uint(HD);
      const uint d = e % uint(HD);
      const size_t row_off = (size_t((base + t - origin) % cap) * hkv + kvh) * uint(HD) + d;
      k_tile[t * uint(HD) + d] = ks[row_off];
      v_tile[t * uint(HD) + d] = vs[row_off];
    }
    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    if (use_rel_tile && d_min < rel_len) {
      const uint d_cnt = min(p_max - base, rel_len - 1u) - d_min + 1u;
      for (uint e = tid; e < uint(DR) * 32u; e += nt) {
        const uint ri = e >> 5u;
        const uint c = e & 31u;
        if (c < d_cnt) {
          rel_tile[ri * 25u + c] = float(relp[size_t(ri) * rel_len + d_min + c]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (live && a <= base + n - 1u && b >= base) {
      const uint t0 = a > base ? (a - base) : 0u;
      const uint t1 = min(n, b - base + 1u);
      float tile_m = -INFINITY;
      float my_s = -INFINITY;
      for (uint t = t0; t < t1; ++t) {
        const uint kb = t * uint(HD);
        float part = 0.0f;
        for (uint i = 0; i < ND; ++i) {
          const uint d = lane + 32u * i;
          if (d < uint(HD)) part = fma(q_reg[i], float(k_tile[kb + d]), part);
        }
        const uint dist = p - (base + t);
        if (dist < rel_len) {
          if (use_rel_tile) {
            if (lane < uint(DR)) part = fma(r_reg[0], rel_tile[lane * 25u + (dist - d_min)], part);
          } else {
            for (uint i = 0; i < NDR; ++i) {
              const uint ri = lane + 32u * i;
              if (ri < uint(DR)) part = fma(r_reg[i], float(relp[size_t(ri) * rel_len + dist]), part);
            }
          }
        }
        const float sj = simd_sum(part);
        if (lane == t) my_s = sj;
        tile_m = max(tile_m, sj);
      }
      if (tile_m > m) {
        const float al = metal::exp(m - tile_m);
        l = l * al;
        for (uint i = 0; i < ND; ++i) o[i] = o[i] * al;
        m = tile_m;
      }
      const bool in_blk = (lane >= t0 && lane < t1);
      const float pj_lane = in_blk ? metal::exp(my_s - m) : 0.0f;
      l = l + simd_sum(pj_lane);
      for (uint t = t0; t < t1; ++t) {
        const float pj = simd_broadcast(pj_lane, t);
        const uint vb = t * uint(HD);
        for (uint i = 0; i < ND; ++i) {
          const uint d = lane + 32u * i;
          if (d < uint(HD)) o[i] = fma(pj, float(v_tile[vb + d]), o[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#ifdef IK_Q8
// Cooperative tiled key loop for the 8-bit store.
template <int HD, int DR, int SB, int QG, typename QT, typename RT, typename PT>
inline void ik_attn_keys_q8_tiled(uint ta, uint tb, uint p_min, uint p_max, bool live, uint a, uint b, uint p,
                                  uint lane, uint tid, uint nt, const device QT* qh, const device RT* rh,
                                  const device PT* relp, uint rel_len, const device uint8_t* ks,
                                  const device uint8_t* vs, const device float* ksc, const device float* vsc, uint kvh,
                                  uint hkv, uint cap, uint origin, float scale, threadgroup float* k_tile,
                                  threadgroup float* v_tile, threadgroup float* rel_tile, thread float& m,
                                  thread float& l, thread float* o) {
  constexpr uint ND = (uint(HD) + 31u) / 32u;
  constexpr uint NDR = (uint(DR) + 31u) / 32u;
  const bool use_rel_tile = (DR <= 16) && ((p_max - p_min) < 8u);

  float r_reg[NDR];
  for (uint i = 0; i < NDR; ++i) {
    const uint ri = lane + 32u * i;
    r_reg[i] = (live && ri < uint(DR)) ? float(rh[ri]) : 0.0f;
  }

  if (HD == 128) {
    const uint d0 = lane * 4u;
    float4 q4 = float4(0.0f);
    if (live) {
      const vec<QT, 4> qv = *(const device vec<QT, 4>*)(qh + d0);
      q4 = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;
    }
    float4 o4 = float4(o[0], o[1], o[2], o[3]);

    const uint base0 = (ta / uint(SB)) * uint(SB);
    for (uint base = base0; base <= tb; base += uint(SB)) {
      const uint load0 = ta > base ? (ta - base) : 0u;
      const uint n = min(uint(SB), tb - base + 1u);
      const uint total = (n - load0) * 128u;
      for (uint e = tid; e < total; e += nt) {
        const uint t = load0 + (e >> 7u);
        const uint d = e & 127u;
        const size_t idx = (size_t((base + t - origin) % cap) * hkv + kvh) * 128u + d;
        const size_t sidx = idx / size_t(QG);
        k_tile[t * 128u + d] = float(as_type<char>(ks[idx])) * ksc[sidx];
        v_tile[t * 128u + d] = float(as_type<char>(vs[idx])) * vsc[sidx];
      }
      const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
      if (use_rel_tile && d_min < rel_len) {
        const uint d_cnt = min(p_max - base, rel_len - 1u) - d_min + 1u;
        for (uint e = tid; e < uint(DR) * 32u; e += nt) {
          const uint ri = e >> 5u;
          const uint c = e & 31u;
          if (c < d_cnt) {
            rel_tile[ri * 25u + c] = float(relp[size_t(ri) * rel_len + d_min + c]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (live && a <= base + n - 1u && b >= base) {
        const uint t0 = a > base ? (a - base) : 0u;
        const uint t1 = min(n, b - base + 1u);
        float tile_m = -INFINITY;
        float my_s = -INFINITY;
        for (uint t = t0; t < t1; ++t) {
          const uint kb = t * 128u + d0;
          const float4 k4 = *(const threadgroup float4*)(k_tile + kb);
          float part = fma(q4.x, k4.x, fma(q4.y, k4.y, fma(q4.z, k4.z, q4.w * k4.w)));
          const uint dist = p - (base + t);
          if (dist < rel_len) {
            if (use_rel_tile) {
              if (lane < uint(DR)) part = fma(r_reg[0], rel_tile[lane * 25u + (dist - d_min)], part);
            } else {
              for (uint i = 0; i < NDR; ++i) {
                const uint ri = lane + 32u * i;
                if (ri < uint(DR)) part = fma(r_reg[i], float(relp[size_t(ri) * rel_len + dist]), part);
              }
            }
          }
          const float sj = simd_sum(part);
          if (lane == t) my_s = sj;
          tile_m = max(tile_m, sj);
        }
        if (tile_m > m) {
          const float al = metal::exp(m - tile_m);
          l = l * al;
          o4 = o4 * al;
          m = tile_m;
        }
        const bool in_blk = (lane >= t0 && lane < t1);
        const float pj_lane = in_blk ? metal::exp(my_s - m) : 0.0f;
        l = l + simd_sum(pj_lane);
        for (uint t = t0; t < t1; ++t) {
          const float pj = simd_broadcast(pj_lane, t);
          const uint vb = t * 128u + d0;
          const float4 v4 = *(const threadgroup float4*)(v_tile + vb);
          o4 = fma(pj, v4, o4);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    o[0] = o4.x;
    o[1] = o4.y;
    o[2] = o4.z;
    o[3] = o4.w;
    return;
  }

  float q_reg[ND];
  for (uint i = 0; i < ND; ++i) {
    const uint d = lane + 32u * i;
    q_reg[i] = (live && d < uint(HD)) ? float(qh[d]) * scale : 0.0f;
  }
  const uint base0 = (ta / uint(SB)) * uint(SB);
  for (uint base = base0; base <= tb; base += uint(SB)) {
    const uint load0 = ta > base ? (ta - base) : 0u;
    const uint n = min(uint(SB), tb - base + 1u);
    const uint total = (n - load0) * uint(HD);
    for (uint e = tid; e < total; e += nt) {
      const uint t = load0 + e / uint(HD);
      const uint d = e % uint(HD);
      const size_t idx = (size_t((base + t - origin) % cap) * hkv + kvh) * uint(HD) + d;
      const size_t sidx = idx / size_t(QG);
      k_tile[t * uint(HD) + d] = float(as_type<char>(ks[idx])) * ksc[sidx];
      v_tile[t * uint(HD) + d] = float(as_type<char>(vs[idx])) * vsc[sidx];
    }
    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    if (use_rel_tile && d_min < rel_len) {
      const uint d_cnt = min(p_max - base, rel_len - 1u) - d_min + 1u;
      for (uint e = tid; e < uint(DR) * 32u; e += nt) {
        const uint ri = e >> 5u;
        const uint c = e & 31u;
        if (c < d_cnt) {
          rel_tile[ri * 25u + c] = float(relp[size_t(ri) * rel_len + d_min + c]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (live && a <= base + n - 1u && b >= base) {
      const uint t0 = a > base ? (a - base) : 0u;
      const uint t1 = min(n, b - base + 1u);
      float tile_m = -INFINITY;
      float my_s = -INFINITY;
      for (uint t = t0; t < t1; ++t) {
        const uint kb = t * uint(HD);
        float part = 0.0f;
        for (uint i = 0; i < ND; ++i) {
          const uint d = lane + 32u * i;
          if (d < uint(HD)) part = fma(q_reg[i], k_tile[kb + d], part);
        }
        const uint dist = p - (base + t);
        if (dist < rel_len) {
          if (use_rel_tile) {
            if (lane < uint(DR)) part = fma(r_reg[0], rel_tile[lane * 25u + (dist - d_min)], part);
          } else {
            for (uint i = 0; i < NDR; ++i) {
              const uint ri = lane + 32u * i;
              if (ri < uint(DR)) part = fma(r_reg[i], float(relp[size_t(ri) * rel_len + dist]), part);
            }
          }
        }
        const float sj = simd_sum(part);
        if (lane == t) my_s = sj;
        tile_m = max(tile_m, sj);
      }
      if (tile_m > m) {
        const float al = metal::exp(m - tile_m);
        l = l * al;
        for (uint i = 0; i < ND; ++i) o[i] = o[i] * al;
        m = tile_m;
      }
      const bool in_blk = (lane >= t0 && lane < t1);
      const float pj_lane = in_blk ? metal::exp(my_s - m) : 0.0f;
      l = l + simd_sum(pj_lane);
      for (uint t = t0; t < t1; ++t) {
        const float pj = simd_broadcast(pj_lane, t);
        const uint vb = t * uint(HD);
        for (uint i = 0; i < ND; ++i) {
          const uint d = lane + 32u * i;
          if (d < uint(HD)) o[i] = fma(pj, v_tile[vb + d], o[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif

template <int ND>
inline void ik_attn_fold(thread float& M, thread float& L, thread float* O, float mc, float lc, thread const float* oc) {
  if (lc == 0.0f) return;
  if (mc > M) {
    const float al = metal::exp(M - mc);
    L = L * al;
    for (uint i = 0; i < uint(ND); ++i) O[i] = O[i] * al;
    M = mc;
  }
  const float be = metal::exp(mc - M);
  L = fma(lc, be, L);
  for (uint i = 0; i < uint(ND); ++i) O[i] = fma(oc[i], be, O[i]);
}

inline void ik_attn_sink(thread float& M, thread float& L, thread float* O, uint nd, float s) {
  if (s > M) {
    const float al = metal::exp(M - s);
    L = L * al;
    for (uint i = 0; i < nd; ++i) O[i] = O[i] * al;
    M = s;
  }
  L = L + metal::exp(s - M);
}

// The visible keys of the row at position p: [lo, p]; window 0 = every earlier key.
inline uint ik_attn_lo(uint p, uint window) {
  return (window > 0u && p + 1u > window) ? p + 1u - window : 0u;
}

#ifdef IK_TREE
// Cooperative tiled key loop for branching verify trees (SIMT fallback for non-NAX / tiny fixtures, T21 F4).
// Committed tiles (base + n - 1 < pos0) run once across all rows; boundary tiles iterate disjoint leaf paths.
template <int HD, int DR, int SB, typename QT, typename RT, typename PT, typename KVT>
inline void ik_attn_keys_tree(uint ta, uint tb, uint pos0, uint cb, bool live, uint row, uint a, uint b, uint p,
                              uint lane, uint tid, uint nt, const device QT* qh, const device RT* rh,
                              const device PT* relp, uint rel_len, const device KVT* ks, const device KVT* vs,
                              const device uint* leaf_masks, const device uint* path_nodes,
                              const device uint* path_max_depth, uint n_paths, uint kvh, uint hkv, uint cap,
                              uint origin, float scale, threadgroup KVT* k_tile, threadgroup KVT* v_tile,
                              thread float& m, thread float& l, thread float* o) {
  constexpr uint ND = (uint(HD) + 31u) / 32u;
  constexpr uint NDR = (uint(DR) + 31u) / 32u;

  float r_reg[NDR];
  for (uint i = 0; i < NDR; ++i) {
    const uint ri = lane + 32u * i;
    r_reg[i] = (live && ri < uint(DR)) ? float(rh[ri]) : 0.0f;
  }
  float q_reg[ND];
  for (uint i = 0; i < ND; ++i) {
    const uint d = lane + 32u * i;
    q_reg[i] = (live && d < uint(HD)) ? float(qh[d]) * scale : 0.0f;
  }

  const uint base0 = (ta / uint(SB)) * uint(SB);
  for (uint base = base0; base <= tb; base += uint(SB)) {
    const uint load0 = ta > base ? (ta - base) : 0u;
    const uint n = min(uint(SB), tb - base + 1u);
    const bool committed_only = (base + n - 1u) < pos0;
    const uint lf_cnt = committed_only ? 1u : n_paths;

    for (uint lf = 0u; lf < lf_cnt; ++lf) {
      uint n_lf = n;
      if (!committed_only) {
        const uint lf_end = min(pos0 + path_max_depth[lf], cb);
        if (lf_end < base) continue;
        n_lf = min(uint(SB), lf_end - base + 1u);
      }
      if (load0 < n_lf) {
        const uint total = (n_lf - load0) * uint(HD);
        for (uint e = tid; e < total; e += nt) {
          const uint t = load0 + e / uint(HD);
          const uint d = e % uint(HD);
          const uint j = base + t;
          const uint phys_j = (committed_only || j < pos0) ? j : (pos0 + path_nodes[lf * 16u + (j - pos0)]);
          const size_t row_off = (size_t((phys_j - origin) % cap) * hkv + kvh) * uint(HD) + d;
          k_tile[t * uint(HD) + d] = ks[row_off];
          v_tile[t * uint(HD) + d] = vs[row_off];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const bool row_active =
          live && (committed_only || ((leaf_masks[lf] & (1u << row)) != 0u)) && (a <= base + n_lf - 1u) && (b >= base);
      if (row_active) {
        const uint t0 = a > base ? (a - base) : 0u;
        const uint t1 = min(n_lf, b - base + 1u);
        float tile_m = -INFINITY;
        float my_s = -INFINITY;
        for (uint t = t0; t < t1; ++t) {
          const uint kb = t * uint(HD);
          float part = 0.0f;
          for (uint i = 0; i < ND; ++i) {
            const uint d = lane + 32u * i;
            if (d < uint(HD)) part = fma(q_reg[i], float(k_tile[kb + d]), part);
          }
          const uint dist = p - (base + t);
          if (dist < rel_len) {
            for (uint i = 0; i < NDR; ++i) {
              const uint ri = lane + 32u * i;
              if (ri < uint(DR)) part = fma(r_reg[i], float(relp[size_t(ri) * rel_len + dist]), part);
            }
          }
          const float sj = simd_sum(part);
          if (lane == t) my_s = sj;
          tile_m = max(tile_m, sj);
        }
        if (tile_m > m) {
          const float al = metal::exp(m - tile_m);
          l = l * al;
          for (uint i = 0; i < ND; ++i) o[i] = o[i] * al;
          m = tile_m;
        }
        const bool in_blk = (lane >= t0 && lane < t1);
        const float pj_lane = in_blk ? metal::exp(my_s - m) : 0.0f;
        l = l + simd_sum(pj_lane);
        for (uint t = t0; t < t1; ++t) {
          const float pj = simd_broadcast(pj_lane, t);
          const uint vb = t * uint(HD);
          for (uint i = 0; i < ND; ++i) {
            const uint d = lane + 32u * i;
            if (d < uint(HD)) o[i] = fma(pj, float(v_tile[vb + d]), o[i]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

#ifdef IK_Q8
template <int HD, int DR, int SB, int QG, typename QT, typename RT, typename PT>
inline void ik_attn_keys_q8_tree(uint ta, uint tb, uint pos0, uint cb, bool live, uint row, uint a, uint b, uint p,
                                 uint lane, uint tid, uint nt, const device QT* qh, const device RT* rh,
                                 const device PT* relp, uint rel_len, const device uint8_t* ks,
                                 const device uint8_t* vs, const device float* ksc, const device float* vsc,
                                 const device uint* leaf_masks, const device uint* path_nodes,
                                 const device uint* path_max_depth, uint n_paths, uint kvh, uint hkv, uint cap,
                                 uint origin, float scale, threadgroup float* k_tile, threadgroup float* v_tile,
                                 thread float& m, thread float& l, thread float* o) {
  constexpr uint ND = (uint(HD) + 31u) / 32u;
  constexpr uint NDR = (uint(DR) + 31u) / 32u;

  float r_reg[NDR];
  for (uint i = 0; i < NDR; ++i) {
    const uint ri = lane + 32u * i;
    r_reg[i] = (live && ri < uint(DR)) ? float(rh[ri]) : 0.0f;
  }
  float q_reg[ND];
  for (uint i = 0; i < ND; ++i) {
    const uint d = lane + 32u * i;
    q_reg[i] = (live && d < uint(HD)) ? float(qh[d]) * scale : 0.0f;
  }

  const uint base0 = (ta / uint(SB)) * uint(SB);
  for (uint base = base0; base <= tb; base += uint(SB)) {
    const uint load0 = ta > base ? (ta - base) : 0u;
    const uint n = min(uint(SB), tb - base + 1u);
    const bool committed_only = (base + n - 1u) < pos0;
    const uint lf_cnt = committed_only ? 1u : n_paths;

    for (uint lf = 0u; lf < lf_cnt; ++lf) {
      uint n_lf = n;
      if (!committed_only) {
        const uint lf_end = min(pos0 + path_max_depth[lf], cb);
        if (lf_end < base) continue;
        n_lf = min(uint(SB), lf_end - base + 1u);
      }
      if (load0 < n_lf) {
        const uint total = (n_lf - load0) * uint(HD);
        for (uint e = tid; e < total; e += nt) {
          const uint t = load0 + e / uint(HD);
          const uint d = e % uint(HD);
          const uint j = base + t;
          const uint phys_j = (committed_only || j < pos0) ? j : (pos0 + path_nodes[lf * 16u + (j - pos0)]);
          const size_t idx = (size_t((phys_j - origin) % cap) * hkv + kvh) * uint(HD) + d;
          const size_t sidx = idx / size_t(QG);
          k_tile[t * uint(HD) + d] = float(as_type<char>(ks[idx])) * ksc[sidx];
          v_tile[t * uint(HD) + d] = float(as_type<char>(vs[idx])) * vsc[sidx];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const bool row_active =
          live && (committed_only || ((leaf_masks[lf] & (1u << row)) != 0u)) && (a <= base + n_lf - 1u) && (b >= base);
      if (row_active) {
        const uint t0 = a > base ? (a - base) : 0u;
        const uint t1 = min(n_lf, b - base + 1u);
        float tile_m = -INFINITY;
        float my_s = -INFINITY;
        for (uint t = t0; t < t1; ++t) {
          const uint kb = t * uint(HD);
          float part = 0.0f;
          for (uint i = 0; i < ND; ++i) {
            const uint d = lane + 32u * i;
            if (d < uint(HD)) part = fma(q_reg[i], k_tile[kb + d], part);
          }
          const uint dist = p - (base + t);
          if (dist < rel_len) {
            for (uint i = 0; i < NDR; ++i) {
              const uint ri = lane + 32u * i;
              if (ri < uint(DR)) part = fma(r_reg[i], float(relp[size_t(ri) * rel_len + dist]), part);
            }
          }
          const float sj = simd_sum(part);
          if (lane == t) my_s = sj;
          tile_m = max(tile_m, sj);
        }
        if (tile_m > m) {
          const float al = metal::exp(m - tile_m);
          l = l * al;
          for (uint i = 0; i < ND; ++i) o[i] = o[i] * al;
          m = tile_m;
        }
        const bool in_blk = (lane >= t0 && lane < t1);
        const float pj_lane = in_blk ? metal::exp(my_s - m) : 0.0f;
        l = l + simd_sum(pj_lane);
        for (uint t = t0; t < t1; ++t) {
          const float pj = simd_broadcast(pj_lane, t);
          const uint vb = t * uint(HD);
          for (uint i = 0; i < ND; ++i) {
            const uint d = lane + 32u * i;
            if (d < uint(HD)) o[i] = fma(pj, v_tile[vb + d], o[i]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
#endif
#endif
