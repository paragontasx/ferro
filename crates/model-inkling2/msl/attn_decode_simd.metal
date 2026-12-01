// attn_decode_simd body: register-lean packed-butterfly FP32 SIMD decode / tree-verify attention.
// See `attn_decode_simd_hdr.metal` for geometry and 0-ULP invariants.
//
// Register discipline: only `q4[RT_SG]`, `o4[RT_SG]`, `m_r[RT_SG]`, `l_r[RT_SG]` plus 3 scalars
// (`live_mask`, `lo_max_sg`, `p_min_sg`) stay live across the key loop (~40 regs/thread for
// RT_SG=4 -> high occupancy on M5 Max). Handles both `!tile_has_rel` (full deep context) AND
// `tile_has_rel` (sliding window & recent 1024 keys) inside the packed-butterfly fast path.
constexpr uint SB = 8u;
const uint kvh = threadgroup_position_in_grid.x;
const uint y = threadgroup_position_in_grid.y;
#ifdef IK_SHARED_PREFIX
const uint tile = threadgroup_position_in_grid.z;
const uint tile_r0 = tile * uint(ROWS_T);
const uint tile_r1 = min(tile_r0 + uint(ROWS_T), uint(rows)) - 1u;
#endif
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;

const uint HKV = uint(hkv);
const uint G = uint(hq) / HKV;
const uint rg = sg / G;
#ifdef IK_SHARED_PREFIX
const uint r_base = tile_r0 + rg * uint(RT_SG);
#else
const uint r_base = rg * uint(RT_SG);
#endif
const uint h = kvh * G + (sg % G);
const uint d0 = lane * 4u;

const uint c = uint(c0) + y;
const uint ca = c * uint(CHUNK);
const uint cb = ca + uint(CHUNK) - 1u;

#ifdef IK_SHARED_PREFIX
uint p_min_v = 0xffffffffu;
uint p_max_v = 0u;
for (uint rr_tg = tile_r0; rr_tg <= tile_r1; ++rr_tg) {
  const uint pr_tg = uint(row_pos[rr_tg]);
  p_min_v = min(p_min_v, pr_tg);
  p_max_v = max(p_max_v, pr_tg);
}
const uint p_min = p_min_v;
const uint p_max = p_max_v;
const uint lo_min = max(ik_dsimd_lo(p_min, uint(window)), uint(key_start));
const uint ta = max(lo_min, ca);
const uint tb = min(uint(key_end) - 1u, cb);
#else
#ifdef IK_TREE
const uint p_min = uint(pos0);
const uint p_max = uint(pos0) + uint(max_depth);
#else
const uint p_min = uint(pos0);
const uint p_max = uint(pos0) + uint(rows) - 1u;
#endif
const uint lo_min = max(ik_dsimd_lo(p_min, uint(window)), uint(key_start));
const uint ta = max(lo_min, ca);
const uint tb = min(p_max, cb);
#endif

uint live_mask = 0u;
uint lo_max_sg = ca;
uint p_min_sg = cb;
float4 q4[RT_SG];
float4 o4[RT_SG];
float m_r[RT_SG];
float l_r[RT_SG];

#pragma unroll
for (uint rr = 0u; rr < uint(RT_SG); ++rr) {
  const uint r_i = r_base + rr;
  m_r[rr] = -INFINITY;
  l_r[rr] = 0.0f;
  o4[rr] = float4(0.0f);
  if (r_i < uint(rows)) {
    live_mask |= (1u << rr);
#ifdef IK_SHARED_PREFIX
    const uint pr = uint(row_pos[r_i]);
    const uint ar = max(max(ik_dsimd_lo(pr, uint(window)), uint(key_start)), ca);
    const uint br = min(uint(key_end) - 1u, cb);
#else
#ifdef IK_TREE
    const uint pr = uint(pos0) + uint(depths[r_i]);
#else
    const uint pr = uint(pos0) + r_i;
#endif
    const uint ar = max(max(ik_dsimd_lo(pr, uint(window)), uint(key_start)), ca);
    const uint br = min(pr, cb);
#endif
    lo_max_sg = max(lo_max_sg, ar);
    p_min_sg = min(p_min_sg, br);
    const size_t qr = size_t(r_i) * uint(hq) + h;
    const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qr * 128u + d0);
    q4[rr] = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;
  } else {
    q4[rr] = float4(0.0f);
  }
}

#ifdef IK_Q8
constexpr uint SC_PER_HEAD = 128u / uint(QG);
const uint sc_lane = d0 / uint(QG);
alignas(16) threadgroup char k_tile[2][SB * 128u];
alignas(16) threadgroup char v_tile[2][SB * 128u];
alignas(16) threadgroup float ks_tile[2][SB * SC_PER_HEAD];
alignas(16) threadgroup float vs_tile[2][SB * SC_PER_HEAD];
#else
alignas(16) threadgroup StoreT k_tile[2][SB * 128u];
alignas(16) threadgroup StoreT v_tile[2][SB * 128u];
#endif
threadgroup float rel_tile[16u * 25u];

if (ta <= tb) {
  const uint base0 = (ta / SB) * SB;
  uint buf = 0u;
  for (uint base = base0; base <= tb; base += SB) {
    const uint load0 = (ta > base) ? (ta - base) : 0u;
    const uint n = min(SB, tb - base + 1u);
    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    const bool tile_has_rel = (d_min < uint(rel_len));

#ifdef IK_TREE
    const bool committed_only = (base + n - 1u) < uint(pos0);
    const uint lf_cnt = committed_only ? 1u : uint(n_paths);
    bool rel_loaded = false;
    for (uint lf = 0u; lf < lf_cnt; ++lf) {
      uint n_lf = n;
      if (!committed_only) {
        const uint lf_end = min(uint(pos0) + path_max_depth[lf], cb);
        if (lf_end < base) {
          continue;
        }
        n_lf = min(SB, lf_end - base + 1u);
      }
      if (load0 < n_lf) {
#ifdef IK_Q8
        const uint total16 = (n_lf - load0) * 8u;
        const uint total_sc = (n_lf - load0) * SC_PER_HEAD;
        const uint total_work = total16 + total_sc;
        for (uint e = tid; e < total_work; e += nt) {
          if (e < total16) {
            const uint t = load0 + (e >> 3u);
            const uint d16 = (e & 7u) * 16u;
            const uint j = base + t;
            const uint phys_j =
                (committed_only || j < uint(pos0)) ? j : (uint(pos0) + path_nodes[lf * 16u + (j - uint(pos0))]);
            const uint rel_j = phys_j - uint(origin);
            const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
            const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d16;
            const uint4 kq = *(const device uint4*)(ks + ro);
            const uint4 vq = *(const device uint4*)(vs + ro);
            *(threadgroup uint4*)(k_tile[buf] + t * 128u + d16) = kq;
            *(threadgroup uint4*)(v_tile[buf] + t * 128u + d16) = vq;
          } else {
            const uint se = e - total16;
            const uint t = load0 + (se / SC_PER_HEAD);
            const uint sc_g = se % SC_PER_HEAD;
            const uint j = base + t;
            const uint phys_j =
                (committed_only || j < uint(pos0)) ? j : (uint(pos0) + path_nodes[lf * 16u + (j - uint(pos0))]);
            const uint rel_j = phys_j - uint(origin);
            const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
            const size_t sidx = (size_t(slot) * HKV + kvh) * size_t(SC_PER_HEAD) + sc_g;
            const float ks_v = ksc[sidx];
            const float vs_v = vsc[sidx];
            ks_tile[buf][t * SC_PER_HEAD + sc_g] = ks_v;
            vs_tile[buf][t * SC_PER_HEAD + sc_g] = vs_v;
          }
        }
#else
        if constexpr (sizeof(StoreT) == 2u) {
          const uint total8 = (n_lf - load0) * 16u;
          for (uint e = tid; e < total8; e += nt) {
            const uint t = load0 + (e >> 4u);
            const uint d8 = (e & 15u) * 8u;
            const uint j = base + t;
            const uint phys_j =
                (committed_only || j < uint(pos0)) ? j : (uint(pos0) + path_nodes[lf * 16u + (j - uint(pos0))]);
            const size_t ro = (size_t((phys_j - uint(origin)) % uint(cap)) * HKV + kvh) * 128u + d8;
            *(threadgroup uint4*)(k_tile[buf] + t * 128u + d8) = *(const device uint4*)(ks + ro);
            *(threadgroup uint4*)(v_tile[buf] + t * 128u + d8) = *(const device uint4*)(vs + ro);
          }
        } else {
          const uint total4 = (n_lf - load0) * 32u;
          for (uint e = tid; e < total4; e += nt) {
            const uint t = load0 + (e >> 5u);
            const uint d4 = (e & 31u) * 4u;
            const uint j = base + t;
            const uint phys_j =
                (committed_only || j < uint(pos0)) ? j : (uint(pos0) + path_nodes[lf * 16u + (j - uint(pos0))]);
            const size_t ro = (size_t((phys_j - uint(origin)) % uint(cap)) * HKV + kvh) * 128u + d4;
            *(threadgroup vec<StoreT, 4>*)(k_tile[buf] + t * 128u + d4) = *(const device vec<StoreT, 4>*)(ks + ro);
            *(threadgroup vec<StoreT, 4>*)(v_tile[buf] + t * 128u + d4) = *(const device vec<StoreT, 4>*)(vs + ro);
          }
        }
#endif
      }
      const bool use_rel_tile = tile_has_rel;
      if (use_rel_tile && !rel_loaded) {
        rel_loaded = true;
        const uint d_cnt = min(p_max - base, uint(rel_len) - 1u) - d_min + 1u;
        for (uint e = tid; e < uint(DR) * 32u; e += nt) {
          const uint ri = e >> 5u;
          const uint dc = e & 31u;
          if (dc < d_cnt) {
            rel_tile[ri * 25u + dc] = float(relp[size_t(ri) * uint(rel_len) + d_min + dc]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint lmask = committed_only ? 0xffffffffu : leaf_masks[lf];
      const bool all_full = committed_only && (load0 == 0u) && (n_lf == SB)
                            && (base >= lo_max_sg) && (base + 7u <= p_min_sg) && (live_mask != 0u);
#else
    const uint n_lf = n;
    {
#ifdef IK_Q8
      const uint total16 = (n - load0) * 8u;
      const uint total_sc = (n - load0) * SC_PER_HEAD;
      const uint total_work = total16 + total_sc;
      for (uint e = tid; e < total_work; e += nt) {
        if (e < total16) {
          const uint t = load0 + (e >> 3u);
          const uint d16 = (e & 7u) * 16u;
          const uint rel_j = (base + t) - uint(origin);
          const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
          const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d16;
          const uint4 kq = *(const device uint4*)(ks + ro);
          const uint4 vq = *(const device uint4*)(vs + ro);
          *(threadgroup uint4*)(k_tile[buf] + t * 128u + d16) = kq;
          *(threadgroup uint4*)(v_tile[buf] + t * 128u + d16) = vq;
        } else {
          const uint se = e - total16;
          const uint t = load0 + (se / SC_PER_HEAD);
          const uint sc_g = se % SC_PER_HEAD;
          const uint rel_j = (base + t) - uint(origin);
          const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
          const size_t sidx = (size_t(slot) * HKV + kvh) * size_t(SC_PER_HEAD) + sc_g;
          const float ks_v = ksc[sidx];
          const float vs_v = vsc[sidx];
          ks_tile[buf][t * SC_PER_HEAD + sc_g] = ks_v;
          vs_tile[buf][t * SC_PER_HEAD + sc_g] = vs_v;
        }
      }
#else
      if constexpr (sizeof(StoreT) == 2u) {
        const uint total8 = (n - load0) * 16u;
        for (uint e = tid; e < total8; e += nt) {
          const uint t = load0 + (e >> 4u);
          const uint d8 = (e & 15u) * 8u;
          const size_t ro = (size_t((base + t - uint(origin)) % uint(cap)) * HKV + kvh) * 128u + d8;
          *(threadgroup uint4*)(k_tile[buf] + t * 128u + d8) = *(const device uint4*)(ks + ro);
          *(threadgroup uint4*)(v_tile[buf] + t * 128u + d8) = *(const device uint4*)(vs + ro);
        }
      } else {
        const uint total4 = (n - load0) * 32u;
        for (uint e = tid; e < total4; e += nt) {
          const uint t = load0 + (e >> 5u);
          const uint d4 = (e & 31u) * 4u;
          const size_t ro = (size_t((base + t - uint(origin)) % uint(cap)) * HKV + kvh) * 128u + d4;
          *(threadgroup vec<StoreT, 4>*)(k_tile[buf] + t * 128u + d4) = *(const device vec<StoreT, 4>*)(ks + ro);
          *(threadgroup vec<StoreT, 4>*)(v_tile[buf] + t * 128u + d4) = *(const device vec<StoreT, 4>*)(vs + ro);
        }
      }
#endif
#ifdef IK_SHARED_PREFIX
      const uint d_cnt = (p_max >= base) ? (min(p_max - base, uint(rel_len) - 1u) - d_min + 1u) : 0u;
      const bool use_rel_tile = tile_has_rel && (d_cnt > 0u) && (d_cnt <= 25u);
      if (use_rel_tile) {
        for (uint e = tid; e < uint(DR) * 32u; e += nt) {
          const uint ri = e >> 5u;
          const uint dc = e & 31u;
          if (dc < d_cnt) {
            rel_tile[ri * 25u + dc] = float(relp[size_t(ri) * uint(rel_len) + d_min + dc]);
          }
        }
      }
#else
      const bool use_rel_tile = tile_has_rel;
      if (use_rel_tile) {
        const uint d_cnt = min(p_max - base, uint(rel_len) - 1u) - d_min + 1u;
        for (uint e = tid; e < uint(DR) * 32u; e += nt) {
          const uint ri = e >> 5u;
          const uint dc = e & 31u;
          if (dc < d_cnt) {
            rel_tile[ri * 25u + dc] = float(relp[size_t(ri) * uint(rel_len) + d_min + dc]);
          }
        }
      }
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint lmask = 0xffffffffu;
      const bool all_full = (load0 == 0u) && (n == SB)
                            && (base >= lo_max_sg) && (base + 7u <= p_min_sg) && (live_mask != 0u);
#endif

      if (all_full) {
        if constexpr (RT_SG == 4) {
          const bool odd = (lane & 1u) != 0u;
          const bool bit1 = (lane & 2u) != 0u;
          const bool bit2 = (lane & 4u) != 0u;
          const uint tp_lane = lane >> 3u;
          float my_s = -INFINITY;

          #pragma unroll
          for (uint tp = 0u; tp < 4u; ++tp) {
            const uint kb_a = (tp * 2u) * 128u + d0;
            const uint kb_b = (tp * 2u + 1u) * 128u + d0;
#ifdef IK_Q8
            const char4 kqa = *(const threadgroup char4*)(k_tile[buf] + kb_a);
            const char4 kqb = *(const threadgroup char4*)(k_tile[buf] + kb_b);
            const float ksa = ks_tile[buf][(tp * 2u) * SC_PER_HEAD + sc_lane];
            const float ksb = ks_tile[buf][(tp * 2u + 1u) * SC_PER_HEAD + sc_lane];
            const float4 ka = float4(float(kqa.x), float(kqa.y), float(kqa.z), float(kqa.w)) * ksa;
            const float4 kb = float4(float(kqb.x), float(kqb.y), float(kqb.z), float(kqb.w)) * ksb;
#else
            const vec<StoreT, 4> kva = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_a);
            const vec<StoreT, 4> kvb = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_b);
            const float4 ka = float4(float(kva.x), float(kva.y), float(kva.z), float(kva.w));
            const float4 kb = float4(float(kvb.x), float(kvb.y), float(kvb.z), float(kvb.w));
#endif
            const float p0a = fma(q4[0].x, ka.x, fma(q4[0].y, ka.y, fma(q4[0].z, ka.z, q4[0].w * ka.w)));
            const float p1a = fma(q4[1].x, ka.x, fma(q4[1].y, ka.y, fma(q4[1].z, ka.z, q4[1].w * ka.w)));
            const float p2a = fma(q4[2].x, ka.x, fma(q4[2].y, ka.y, fma(q4[2].z, ka.z, q4[2].w * ka.w)));
            const float p3a = fma(q4[3].x, ka.x, fma(q4[3].y, ka.y, fma(q4[3].z, ka.z, q4[3].w * ka.w)));
            const float p0b = fma(q4[0].x, kb.x, fma(q4[0].y, kb.y, fma(q4[0].z, kb.z, q4[0].w * kb.w)));
            const float p1b = fma(q4[1].x, kb.x, fma(q4[1].y, kb.y, fma(q4[1].z, kb.z, q4[1].w * kb.w)));
            const float p2b = fma(q4[2].x, kb.x, fma(q4[2].y, kb.y, fma(q4[2].z, kb.z, q4[2].w * kb.w)));
            const float p3b = fma(q4[3].x, kb.x, fma(q4[3].y, kb.y, fma(q4[3].z, kb.z, q4[3].w * kb.w)));

            const float a0 = (odd ? p1a : p0a) + simd_shuffle_xor(odd ? p0a : p1a, 1u);
            const float a1 = (odd ? p3a : p2a) + simd_shuffle_xor(odd ? p2a : p3a, 1u);
            const float a2 = (odd ? p1b : p0b) + simd_shuffle_xor(odd ? p0b : p1b, 1u);
            const float a3 = (odd ? p3b : p2b) + simd_shuffle_xor(odd ? p2b : p3b, 1u);

            const float b0 = (bit1 ? a1 : a0) + simd_shuffle_xor(bit1 ? a0 : a1, 2u);
            const float b1 = (bit1 ? a3 : a2) + simd_shuffle_xor(bit1 ? a2 : a3, 2u);

            float c = (bit2 ? b1 : b0) + simd_shuffle_xor(bit2 ? b0 : b1, 4u);
            c = c + simd_shuffle_xor(c, 8u);
            c = c + simd_shuffle_xor(c, 16u);

            if (tp_lane == tp) {
              my_s = c;
            }
          }

          const uint rr_me = lane & 3u;
          const bool lv_me = ((live_mask >> rr_me) & 1u) != 0u;
          if (tile_has_rel && lv_me) {
            const uint r_i = r_base + rr_me;
#ifdef IK_SHARED_PREFIX
            const uint pr_me = uint(row_pos[r_i]);
#elif defined(IK_TREE)
            const uint pr_me = uint(pos0) + uint(depths[r_i]);
#else
            const uint pr_me = uint(pos0) + r_i;
#endif
            const uint dist = pr_me - (base + (lane >> 2u));
            if (dist < uint(rel_len)) {
              const size_t qr = size_t(r_i) * uint(hq) + h;
              if (use_rel_tile) {
                my_s = my_s + ik_dsimd_rel_bias<DR>(r + qr * uint(DR), rel_tile, dist - d_min);
              } else {
                float a_rel[16];
                #pragma unroll
                for (uint i_rel = 0u; i_rel < 16u; ++i_rel) {
                  a_rel[i_rel] = (i_rel < uint(DR)) ? (float(r[qr * uint(DR) + i_rel]) * float(relp[size_t(i_rel) * uint(rel_len) + dist])) : 0.0f;
                }
                const float s01 = a_rel[0] + a_rel[1];
                const float s23 = a_rel[2] + a_rel[3];
                const float s45 = a_rel[4] + a_rel[5];
                const float s67 = a_rel[6] + a_rel[7];
                const float s89 = a_rel[8] + a_rel[9];
                const float sab = a_rel[10] + a_rel[11];
                const float scd = a_rel[12] + a_rel[13];
                const float sef = a_rel[14] + a_rel[15];
                my_s = my_s + (((s01 + s23) + (s45 + s67)) + ((s89 + sab) + (scd + sef)));
              }
            }
          }

          const float m_old = (rr_me == 0u) ? m_r[0] : (rr_me == 1u) ? m_r[1] : (rr_me == 2u) ? m_r[2] : m_r[3];
          float tm = my_s;
          tm = max(tm, simd_shuffle_xor(tm, 4u));
          tm = max(tm, simd_shuffle_xor(tm, 8u));
          tm = max(tm, simd_shuffle_xor(tm, 16u));

          float al_me = 1.0f;
          float m_new = m_old;
          if (lv_me && tm > m_old) {
            al_me = (m_old == -INFINITY) ? 0.0f : metal::exp(m_old - tm);
            m_new = tm;
          }
          const float pj_me = lv_me ? metal::exp(my_s - m_new) : 0.0f;
          float ps = pj_me;
          ps = ps + simd_shuffle_xor(ps, 4u);
          ps = ps + simd_shuffle_xor(ps, 8u);
          ps = ps + simd_shuffle_xor(ps, 16u);

          if (simd_any(al_me != 1.0f)) {
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
              const float al = simd_broadcast(al_me, rr);
              if (al != 1.0f) {
                l_r[rr] = l_r[rr] * al;
                o4[rr] = o4[rr] * al;
                m_r[rr] = simd_broadcast(m_new, rr);
              }
            }
          }
          #pragma unroll
          for (uint rr = 0u; rr < 4u; ++rr) {
            if ((live_mask & (1u << rr)) != 0u) {
              l_r[rr] = l_r[rr] + simd_broadcast(ps, rr);
            }
          }

          #pragma unroll
          for (uint tp = 0u; tp < 4u; ++tp) {
            const uint t0 = tp * 2u;
            const uint vb_a = t0 * 128u + d0;
            const uint vb_b = (t0 + 1u) * 128u + d0;
#ifdef IK_Q8
            const char4 vqa = *(const threadgroup char4*)(v_tile[buf] + vb_a);
            const char4 vqb = *(const threadgroup char4*)(v_tile[buf] + vb_b);
            const float vsa = vs_tile[buf][t0 * SC_PER_HEAD + sc_lane];
            const float vsb = vs_tile[buf][(t0 + 1u) * SC_PER_HEAD + sc_lane];
            const float4 va = float4(float(vqa.x), float(vqa.y), float(vqa.z), float(vqa.w)) * vsa;
            const float4 vb = float4(float(vqb.x), float(vqb.y), float(vqb.z), float(vqb.w)) * vsb;
#else
            const vec<StoreT, 4> vva = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_a);
            const vec<StoreT, 4> vvb = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_b);
            const float4 va = float4(float(vva.x), float(vva.y), float(vva.z), float(vva.w));
            const float4 vb = float4(float(vvb.x), float(vvb.y), float(vvb.z), float(vvb.w));
#endif
            const float p0a = simd_broadcast(pj_me, t0 * 4u + 0u);
            const float p1a = simd_broadcast(pj_me, t0 * 4u + 1u);
            const float p2a = simd_broadcast(pj_me, t0 * 4u + 2u);
            const float p3a = simd_broadcast(pj_me, t0 * 4u + 3u);
            const float p0b = simd_broadcast(pj_me, t0 * 4u + 4u);
            const float p1b = simd_broadcast(pj_me, t0 * 4u + 5u);
            const float p2b = simd_broadcast(pj_me, t0 * 4u + 6u);
            const float p3b = simd_broadcast(pj_me, t0 * 4u + 7u);
            o4[0] = fma(p0b, vb, fma(p0a, va, o4[0]));
            o4[1] = fma(p1b, vb, fma(p1a, va, o4[1]));
            o4[2] = fma(p2b, vb, fma(p2a, va, o4[2]));
            o4[3] = fma(p3b, vb, fma(p3a, va, o4[3]));
          }
        } else if constexpr (RT_SG == 2) {
          const bool odd = (lane & 1u) != 0u;
          const bool bit1 = (lane & 2u) != 0u;
          const uint tp_lane = (lane >> 2u) & 3u;
          float my_s = -INFINITY;

          #pragma unroll
          for (uint tp = 0u; tp < 4u; ++tp) {
            const uint kb_a = (tp * 2u) * 128u + d0;
            const uint kb_b = (tp * 2u + 1u) * 128u + d0;
#ifdef IK_Q8
            const char4 kqa = *(const threadgroup char4*)(k_tile[buf] + kb_a);
            const char4 kqb = *(const threadgroup char4*)(k_tile[buf] + kb_b);
            const float ksa = ks_tile[buf][(tp * 2u) * SC_PER_HEAD + sc_lane];
            const float ksb = ks_tile[buf][(tp * 2u + 1u) * SC_PER_HEAD + sc_lane];
            const float4 ka = float4(float(kqa.x), float(kqa.y), float(kqa.z), float(kqa.w)) * ksa;
            const float4 kb = float4(float(kqb.x), float(kqb.y), float(kqb.z), float(kqb.w)) * ksb;
#else
            const vec<StoreT, 4> kva = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_a);
            const vec<StoreT, 4> kvb = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_b);
            const float4 ka = float4(float(kva.x), float(kva.y), float(kva.z), float(kva.w));
            const float4 kb = float4(float(kvb.x), float(kvb.y), float(kvb.z), float(kvb.w));
#endif
            const float p0a = fma(q4[0].x, ka.x, fma(q4[0].y, ka.y, fma(q4[0].z, ka.z, q4[0].w * ka.w)));
            const float p1a = fma(q4[1].x, ka.x, fma(q4[1].y, ka.y, fma(q4[1].z, ka.z, q4[1].w * ka.w)));
            const float p0b = fma(q4[0].x, kb.x, fma(q4[0].y, kb.y, fma(q4[0].z, kb.z, q4[0].w * kb.w)));
            const float p1b = fma(q4[1].x, kb.x, fma(q4[1].y, kb.y, fma(q4[1].z, kb.z, q4[1].w * kb.w)));

            const float a0 = (odd ? p1a : p0a) + simd_shuffle_xor(odd ? p0a : p1a, 1u);
            const float a1 = (odd ? p1b : p0b) + simd_shuffle_xor(odd ? p0b : p1b, 1u);
            float b = (bit1 ? a1 : a0) + simd_shuffle_xor(bit1 ? a0 : a1, 2u);
            b = b + simd_shuffle_xor(b, 4u);
            b = b + simd_shuffle_xor(b, 8u);
            b = b + simd_shuffle_xor(b, 16u);

            if (lane < 16u && tp_lane == tp) {
              my_s = b;
            }
          }

          const uint rr_me = lane & 1u;
          const bool lv_me = (lane < 16u) && (((live_mask >> rr_me) & 1u) != 0u);
          if (tile_has_rel && lv_me) {
            const uint r_i = r_base + rr_me;
#ifdef IK_SHARED_PREFIX
            const uint pr_me = uint(row_pos[r_i]);
#elif defined(IK_TREE)
            const uint pr_me = uint(pos0) + uint(depths[r_i]);
#else
            const uint pr_me = uint(pos0) + r_i;
#endif
            const uint dist = pr_me - (base + (lane >> 1u));
            if (dist < uint(rel_len)) {
              const size_t qr = size_t(r_i) * uint(hq) + h;
              if (use_rel_tile) {
                my_s = my_s + ik_dsimd_rel_bias<DR>(r + qr * uint(DR), rel_tile, dist - d_min);
              } else {
                float a_rel[16];
                #pragma unroll
                for (uint i_rel = 0u; i_rel < 16u; ++i_rel) {
                  a_rel[i_rel] = (i_rel < uint(DR)) ? (float(r[qr * uint(DR) + i_rel]) * float(relp[size_t(i_rel) * uint(rel_len) + dist])) : 0.0f;
                }
                const float s01 = a_rel[0] + a_rel[1];
                const float s23 = a_rel[2] + a_rel[3];
                const float s45 = a_rel[4] + a_rel[5];
                const float s67 = a_rel[6] + a_rel[7];
                const float s89 = a_rel[8] + a_rel[9];
                const float sab = a_rel[10] + a_rel[11];
                const float scd = a_rel[12] + a_rel[13];
                const float sef = a_rel[14] + a_rel[15];
                my_s = my_s + (((s01 + s23) + (s45 + s67)) + ((s89 + sab) + (scd + sef)));
              }
            }
          }

          const float m_old = (rr_me == 0u) ? m_r[0] : m_r[1];
          float tm = my_s;
          tm = max(tm, simd_shuffle_xor(tm, 2u));
          tm = max(tm, simd_shuffle_xor(tm, 4u));
          tm = max(tm, simd_shuffle_xor(tm, 8u));

          float al_me = 1.0f;
          float m_new = m_old;
          if (lv_me && tm > m_old) {
            al_me = (m_old == -INFINITY) ? 0.0f : metal::exp(m_old - tm);
            m_new = tm;
          }
          const float pj_me = lv_me ? metal::exp(my_s - m_new) : 0.0f;
          float ps = pj_me;
          ps = ps + simd_shuffle_xor(ps, 2u);
          ps = ps + simd_shuffle_xor(ps, 4u);
          ps = ps + simd_shuffle_xor(ps, 8u);

          if (simd_any(al_me != 1.0f)) {
            #pragma unroll
            for (uint rr = 0u; rr < 2u; ++rr) {
              const float al = simd_broadcast(al_me, rr);
              if (al != 1.0f) {
                l_r[rr] = l_r[rr] * al;
                o4[rr] = o4[rr] * al;
                m_r[rr] = simd_broadcast(m_new, rr);
              }
            }
          }
          #pragma unroll
          for (uint rr = 0u; rr < 2u; ++rr) {
            if ((live_mask & (1u << rr)) != 0u) {
              l_r[rr] = l_r[rr] + simd_broadcast(ps, rr);
            }
          }

          #pragma unroll
          for (uint tp = 0u; tp < 4u; ++tp) {
            const uint t0 = tp * 2u;
            const uint vb_a = t0 * 128u + d0;
            const uint vb_b = (t0 + 1u) * 128u + d0;
#ifdef IK_Q8
            const char4 vqa = *(const threadgroup char4*)(v_tile[buf] + vb_a);
            const char4 vqb = *(const threadgroup char4*)(v_tile[buf] + vb_b);
            const float vsa = vs_tile[buf][t0 * SC_PER_HEAD + sc_lane];
            const float vsb = vs_tile[buf][(t0 + 1u) * SC_PER_HEAD + sc_lane];
            const float4 va = float4(float(vqa.x), float(vqa.y), float(vqa.z), float(vqa.w)) * vsa;
            const float4 vb = float4(float(vqb.x), float(vqb.y), float(vqb.z), float(vqb.w)) * vsb;
#else
            const vec<StoreT, 4> vva = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_a);
            const vec<StoreT, 4> vvb = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_b);
            const float4 va = float4(float(vva.x), float(vva.y), float(vva.z), float(vva.w));
            const float4 vb = float4(float(vvb.x), float(vvb.y), float(vvb.z), float(vvb.w));
#endif
            o4[0] = fma(simd_broadcast(pj_me, t0 * 2u + 2u), vb, fma(simd_broadcast(pj_me, t0 * 2u + 0u), va, o4[0]));
            o4[1] = fma(simd_broadcast(pj_me, t0 * 2u + 3u), vb, fma(simd_broadcast(pj_me, t0 * 2u + 1u), va, o4[1]));
          }
        } else {
          // RT_SG == 1: 1-row x 2-key packed butterfly
          const bool odd = (lane & 1u) != 0u;
          const uint tp_lane = lane >> 1u;
          float my_s = -INFINITY;

          #pragma unroll
          for (uint tp = 0u; tp < 4u; ++tp) {
            const uint kb_a = (tp * 2u) * 128u + d0;
            const uint kb_b = (tp * 2u + 1u) * 128u + d0;
#ifdef IK_Q8
            const char4 kqa = *(const threadgroup char4*)(k_tile[buf] + kb_a);
            const char4 kqb = *(const threadgroup char4*)(k_tile[buf] + kb_b);
            const float ksa = ks_tile[buf][(tp * 2u) * SC_PER_HEAD + sc_lane];
            const float ksb = ks_tile[buf][(tp * 2u + 1u) * SC_PER_HEAD + sc_lane];
            const float4 ka = float4(float(kqa.x), float(kqa.y), float(kqa.z), float(kqa.w)) * ksa;
            const float4 kb = float4(float(kqb.x), float(kqb.y), float(kqb.z), float(kqb.w)) * ksb;
#else
            const vec<StoreT, 4> kva = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_a);
            const vec<StoreT, 4> kvb = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_b);
            const float4 ka = float4(float(kva.x), float(kva.y), float(kva.z), float(kva.w));
            const float4 kb = float4(float(kvb.x), float(kvb.y), float(kvb.z), float(kvb.w));
#endif
            const float pa = fma(q4[0].x, ka.x, fma(q4[0].y, ka.y, fma(q4[0].z, ka.z, q4[0].w * ka.w)));
            const float pb = fma(q4[0].x, kb.x, fma(q4[0].y, kb.y, fma(q4[0].z, kb.z, q4[0].w * kb.w)));

            float a = (odd ? pb : pa) + simd_shuffle_xor(odd ? pa : pb, 1u);
            a = a + simd_shuffle_xor(a, 2u);
            a = a + simd_shuffle_xor(a, 4u);
            a = a + simd_shuffle_xor(a, 8u);
            a = a + simd_shuffle_xor(a, 16u);
            if (tp_lane == tp) {
              my_s = a;
            }
          }

          if (tile_has_rel && lane < 8u) {
#ifdef IK_SHARED_PREFIX
            const uint pr_me = uint(row_pos[r_base]);
#elif defined(IK_TREE)
            const uint pr_me = uint(pos0) + uint(depths[r_base]);
#else
            const uint pr_me = uint(pos0) + r_base;
#endif
            const uint dist = pr_me - (base + lane);
            if (dist < uint(rel_len)) {
              const size_t qr = size_t(r_base) * uint(hq) + h;
              if (use_rel_tile) {
                my_s = my_s + ik_dsimd_rel_bias<DR>(r + qr * uint(DR), rel_tile, dist - d_min);
              } else {
                float a_rel[16];
                #pragma unroll
                for (uint i_rel = 0u; i_rel < 16u; ++i_rel) {
                  a_rel[i_rel] = (i_rel < uint(DR)) ? (float(r[qr * uint(DR) + i_rel]) * float(relp[size_t(i_rel) * uint(rel_len) + dist])) : 0.0f;
                }
                const float s01 = a_rel[0] + a_rel[1];
                const float s23 = a_rel[2] + a_rel[3];
                const float s45 = a_rel[4] + a_rel[5];
                const float s67 = a_rel[6] + a_rel[7];
                const float s89 = a_rel[8] + a_rel[9];
                const float sab = a_rel[10] + a_rel[11];
                const float scd = a_rel[12] + a_rel[13];
                const float sef = a_rel[14] + a_rel[15];
                my_s = my_s + (((s01 + s23) + (s45 + s67)) + ((s89 + sab) + (scd + sef)));
              }
            }
          }

          float tm = my_s;
          tm = max(tm, simd_shuffle_xor(tm, 1u));
          tm = max(tm, simd_shuffle_xor(tm, 2u));
          tm = max(tm, simd_shuffle_xor(tm, 4u));
          tm = simd_broadcast(tm, 0u);
          if (tm > m_r[0]) {
            const float al = (m_r[0] == -INFINITY) ? 0.0f : metal::exp(m_r[0] - tm);
            l_r[0] = l_r[0] * al;
            o4[0] = o4[0] * al;
            m_r[0] = tm;
          }
          const float pj_l = (lane < 8u) ? metal::exp(my_s - m_r[0]) : 0.0f;
          const float ps = simd_broadcast(ik_dsimd_sum8(pj_l), 0u);
          l_r[0] = l_r[0] + ps;

          #pragma unroll
          for (uint tp = 0u; tp < 4u; ++tp) {
            const uint t0 = tp * 2u;
            const uint vb_a = t0 * 128u + d0;
            const uint vb_b = (t0 + 1u) * 128u + d0;
#ifdef IK_Q8
            const char4 vqa = *(const threadgroup char4*)(v_tile[buf] + vb_a);
            const char4 vqb = *(const threadgroup char4*)(v_tile[buf] + vb_b);
            const float vsa = vs_tile[buf][t0 * SC_PER_HEAD + sc_lane];
            const float vsb = vs_tile[buf][(t0 + 1u) * SC_PER_HEAD + sc_lane];
            const float4 va = float4(float(vqa.x), float(vqa.y), float(vqa.z), float(vqa.w)) * vsa;
            const float4 vb = float4(float(vqb.x), float(vqb.y), float(vqb.z), float(vqb.w)) * vsb;
#else
            const vec<StoreT, 4> vva = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_a);
            const vec<StoreT, 4> vvb = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_b);
            const float4 va = float4(float(vva.x), float(vva.y), float(vva.z), float(vva.w));
            const float4 vb = float4(float(vvb.x), float(vvb.y), float(vvb.z), float(vvb.w));
#endif
            o4[0] = fma(simd_broadcast(pj_l, t0 + 1u), vb, fma(simd_broadcast(pj_l, t0), va, o4[0]));
          }
        }
      } else {
        // Boundary / tree-leaf path: exact 0-ULP binary trees matching hot path!
        bool act[RT_SG];
        uint t0_r[RT_SG];
        uint t1_r[RT_SG];
        uint pr_r[RT_SG];
        uint t0_min = SB;
        uint t1_max = 0u;
        #pragma unroll
        for (uint rr = 0u; rr < uint(RT_SG); ++rr) {
          const uint r_i = r_base + rr;
          if ((live_mask & (1u << rr)) != 0u && (((lmask >> r_i) & 1u) != 0u)) {
#ifdef IK_SHARED_PREFIX
            const uint pr = uint(row_pos[r_i]);
            const uint ar = max(max(ik_dsimd_lo(pr, uint(window)), uint(key_start)), ca);
            const uint br = min(uint(key_end) - 1u, cb);
#else
#ifdef IK_TREE
            const uint pr = uint(pos0) + uint(depths[r_i]);
#else
            const uint pr = uint(pos0) + r_i;
#endif
            const uint ar = max(max(ik_dsimd_lo(pr, uint(window)), uint(key_start)), ca);
            const uint br = min(pr, cb);
#endif
            pr_r[rr] = pr;
            const bool a_ok = (ar <= br) && (ar <= base + n_lf - 1u) && (br >= base);
            act[rr] = a_ok;
            if (a_ok) {
              const uint t0 = (ar > base) ? (ar - base) : 0u;
              const uint t1 = min(n_lf, br - base + 1u);
              t0_r[rr] = t0;
              t1_r[rr] = t1;
              t0_min = min(t0_min, t0);
              t1_max = max(t1_max, t1);
            } else {
              t0_r[rr] = SB;
              t1_r[rr] = 0u;
            }
          } else {
            pr_r[rr] = 0u;
            act[rr] = false;
            t0_r[rr] = SB;
            t1_r[rr] = 0u;
          }
        }
        if (t0_min < t1_max) {
          float tile_m[RT_SG];
          float my_s[RT_SG];
          #pragma unroll
          for (uint rr = 0u; rr < uint(RT_SG); ++rr) {
            tile_m[rr] = -INFINITY;
            my_s[rr] = -INFINITY;
          }
          for (uint t = t0_min; t < t1_max; ++t) {
            const uint kb = t * 128u + d0;
#ifdef IK_Q8
            const char4 kq = *(const threadgroup char4*)(k_tile[buf] + kb);
            const float ksv = ks_tile[buf][t * SC_PER_HEAD + sc_lane];
            const float4 k4 = float4(float(kq.x), float(kq.y), float(kq.z), float(kq.w)) * ksv;
#else
            const vec<StoreT, 4> kv = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb);
            const float4 k4 = float4(float(kv.x), float(kv.y), float(kv.z), float(kv.w));
#endif
            #pragma unroll
            for (uint rr = 0u; rr < uint(RT_SG); ++rr) {
              if (act[rr] && t >= t0_r[rr] && t < t1_r[rr]) {
                const float part = fma(q4[rr].x, k4.x, fma(q4[rr].y, k4.y, fma(q4[rr].z, k4.z, q4[rr].w * k4.w)));
                float sj = ik_dsimd_sum32(part);
                if (tile_has_rel) {
                  const uint dist = pr_r[rr] - (base + t);
                  if (dist < uint(rel_len)) {
                    const size_t qr = size_t(r_base + rr) * uint(hq) + h;
                    if (use_rel_tile) {
                      sj = sj + ik_dsimd_rel_bias<DR>(r + qr * uint(DR), rel_tile, dist - d_min);
                    } else {
                      float a_rel[16];
                      #pragma unroll
                      for (uint i_rel = 0u; i_rel < 16u; ++i_rel) {
                        a_rel[i_rel] = (i_rel < uint(DR)) ? (float(r[qr * uint(DR) + i_rel]) * float(relp[size_t(i_rel) * uint(rel_len) + dist])) : 0.0f;
                      }
                      const float s01 = a_rel[0] + a_rel[1];
                      const float s23 = a_rel[2] + a_rel[3];
                      const float s45 = a_rel[4] + a_rel[5];
                      const float s67 = a_rel[6] + a_rel[7];
                      const float s89 = a_rel[8] + a_rel[9];
                      const float sab = a_rel[10] + a_rel[11];
                      const float scd = a_rel[12] + a_rel[13];
                      const float sef = a_rel[14] + a_rel[15];
                      sj = sj + (((s01 + s23) + (s45 + s67)) + ((s89 + sab) + (scd + sef)));
                    }
                  }
                }
                if (lane == t) my_s[rr] = sj;
                tile_m[rr] = max(tile_m[rr], sj);
              }
            }
          }
          float pj_lane[RT_SG];
          #pragma unroll
          for (uint rr = 0u; rr < uint(RT_SG); ++rr) {
            if (act[rr]) {
              if (tile_m[rr] > m_r[rr]) {
                const float al = (m_r[rr] == -INFINITY) ? 0.0f : metal::exp(m_r[rr] - tile_m[rr]);
                l_r[rr] = l_r[rr] * al;
                o4[rr] = o4[rr] * al;
                m_r[rr] = tile_m[rr];
              }
              const bool in_blk = (lane >= t0_r[rr] && lane < t1_r[rr]);
              const float pj_l = in_blk ? metal::exp(my_s[rr] - m_r[rr]) : 0.0f;
              pj_lane[rr] = pj_l;
              l_r[rr] = l_r[rr] + simd_broadcast(ik_dsimd_sum8(pj_l), 0u);
            } else {
              pj_lane[rr] = 0.0f;
            }
          }
          for (uint t = t0_min; t < t1_max; ++t) {
            const uint vb = t * 128u + d0;
#ifdef IK_Q8
            const char4 vq = *(const threadgroup char4*)(v_tile[buf] + vb);
            const float vsv = vs_tile[buf][t * SC_PER_HEAD + sc_lane];
            const float4 v4 = float4(float(vq.x), float(vq.y), float(vq.z), float(vq.w)) * vsv;
#else
            const vec<StoreT, 4> vv = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb);
            const float4 v4 = float4(float(vv.x), float(vv.y), float(vv.z), float(vv.w));
#endif
            #pragma unroll
            for (uint rr = 0u; rr < uint(RT_SG); ++rr) {
              if (act[rr] && t >= t0_r[rr] && t < t1_r[rr]) {
                const float pj = simd_broadcast(pj_lane[rr], t);
                o4[rr] = fma(pj, v4, o4[rr]);
              }
            }
          }
        }
      }
      if (use_rel_tile) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      buf ^= 1u;
    }
  }
}

#pragma unroll
for (uint rr = 0u; rr < uint(RT_SG); ++rr) {
  if ((live_mask & (1u << rr)) != 0u) {
    const size_t qr = size_t(r_base + rr) * uint(hq) + h;
    if constexpr (SINGLE) {
      ik_dsimd_sink(m_r[rr], l_r[rr], o4[rr], float(sink[qr]));
      float4 ov = o4[rr] / l_r[rr];
      if constexpr (HAS_G) {
        const size_t go = qr * 128u + d0;
        const float4 gv = float4(float(gate[go + 0u]), float(gate[go + 1u]),
                                 float(gate[go + 2u]), float(gate[go + 3u]));
        ov = ov * (1.0f / (1.0f + metal::exp(-gv)));
      }
      const size_t oo = qr * 128u + d0;
      part[oo + 0u] = static_cast<OutT>(ov.x);
      part[oo + 1u] = static_cast<OutT>(ov.y);
      part[oo + 2u] = static_cast<OutT>(ov.z);
      part[oo + 3u] = static_cast<OutT>(ov.w);
    } else {
      const size_t pb = (qr * uint(nch) + y) * 130u;
      if (lane == 0u) {
        part[pb] = static_cast<OutT>(m_r[rr]);
        part[pb + 1u] = static_cast<OutT>(l_r[rr]);
      }
      part[pb + 2u + d0 + 0u] = static_cast<OutT>(o4[rr].x);
      part[pb + 2u + d0 + 1u] = static_cast<OutT>(o4[rr].y);
      part[pb + 2u + d0 + 2u] = static_cast<OutT>(o4[rr].z);
      part[pb + 2u + d0 + 3u] = static_cast<OutT>(o4[rr].w);
    }
  }
}
