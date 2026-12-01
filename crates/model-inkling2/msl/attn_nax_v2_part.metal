#ifdef IK_Q8_COOP
// Cooperative native-int8 NAX v2 Q8 decode/tree/shared-prefix chunk partial kernel (QG == 128).
// Packs all G query heads x rows sharing `kvh` into M = G * rows (exact TM in {8, 16, 24, 48, 64}),
// reads pre-packed Q directly from L2/L1 device memory (1 plane for F16 Q with scale folded into
// FP32 ksc_tile -> 0-bit Q rounding & 2x faster QK; 2 planes Q_hi+Q_lo for F32 Q -> ~2e-7 rel_rms),
// stages raw int8_t K/V via coalesced uint4 copies into an 8 KiB (64x128) threadgroup buffer
// (zero unpack ALU!), and runs hardware half x int8_t -> float matmul2d with factored FP32 K-scales
// and per-row exact power-of-2 V-scales.
//
// Templates: TM (8, 16, 24, 48, 64), NSG (2, 4, 8), Q_SPLIT (bool), CHUNK, DR, RT, SINGLE, HAS_G, OutT
constexpr uint TN = 64u;
constexpr uint KPT = 16u;                // TN / 4 lanes per row
constexpr uint NT = uint(NSG) * 32u;
constexpr uint K_ITERS = 512u / NT;      // 512 * 16B = 8 KiB (64 x 128 int8_t)
constexpr float LOG2E = 1.4426950408889634f;

const uint g_idx = threadgroup_position_in_grid.x;
const uint y = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;

const uint HKV = uint(hkv);
const uint G = uint(hq) / HKV;
const uint tile = g_idx / HKV;
const uint kvh = g_idx - tile * HKV;
const uint m_base = tile * uint(TM);
const uint r_first = m_base / G;
const uint r_last = min((m_base + uint(TM) - 1u) / G, uint(rows) - 1u);

#ifdef IK_SHARED_PREFIX
uint p_min_v = 0xffffffffu;
uint p_max_v = 0u;
for (uint rr = r_first; rr <= r_last; ++rr) {
  const uint pr = uint(row_pos[rr]);
  p_min_v = min(p_min_v, pr);
  p_max_v = max(p_max_v, pr);
}
const uint p_min = p_min_v;
const uint p_max = p_max_v;
#elif defined(IK_TREE)
const uint p_min = uint(pos0);
const uint p_max = uint(pos0) + uint(max_depth);
#else
const uint p_min = uint(pos0) + r_first;
const uint p_max = uint(pos0) + r_last;
#endif
const uint lo_min = max(ik_nax2_lo(p_min, uint(window)), uint(key_start));
const uint c = uint(c0) + y;
const uint ca = c * uint(CHUNK);
const uint cb = ca + uint(CHUNK) - 1u;
const uint ta = max(lo_min, ca);
#ifdef IK_SHARED_PREFIX
const uint tb = min(uint(key_end) - 1u, cb);
#else
const uint tb = min(p_max, cb);
#endif

// 8 KiB union: raw int8_t K/V (64x128) or relp (128x16 float)
union KvRelC {
  int8_t kv[TN * 128u];      // 64 x 128 int8_t = 8 KiB
  float rel[128u * 16u];     // transposed relp[d_off][16] = 8 KiB
};
alignas(16) threadgroup KvRelC kv_rel;

union SpBufC {
  float s[uint(TM) * TN];
  struct {
    half hi[uint(TM) * TN];
    half lo[uint(TM) * TN];
  } p;
};
alignas(16) threadgroup SpBufC sp;
threadgroup float ksc_tile[TN];
threadgroup float vsc_tile[TN];
threadgroup float m_ch[uint(TM)];
threadgroup float l_ch[uint(TM)];
threadgroup float al_row[uint(TM)];
threadgroup float o_sc_row[uint(TM)];
threadgroup float inv_sc_row[uint(TM)];
threadgroup uint any_rescale;

using TQA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TKB = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
using TPA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TSA = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_qk = matmul2d_descriptor(
    TM, TN, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
constexpr auto desc_pv = matmul2d_descriptor(
    TM, 128, TN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

const size_t q_plane = size_t(HKV) * size_t(m_pad) * 128u;
const size_t q_head_off = size_t(kvh) * size_t(m_pad) * 128u;
TQA Qh_full(const_cast<device half*>(q_pack) + q_head_off, dextents<int32_t, 2>(128, int(m_pad)));
auto mQh = Qh_full.slice(0, int(m_base));

TKB K_tg(kv_rel.kv, dextents<int32_t, 2>(128, TN));
TKB V_tg(kv_rel.kv, dextents<int32_t, 2>(128, TN));
TPA P_hi(sp.p.hi, dextents<int32_t, 2>(TN, TM));
TPA P_lo(sp.p.lo, dextents<int32_t, 2>(TN, TM));
TSA S_tg(sp.s, dextents<int32_t, 2>(TN, TM));

auto o_ch = op_pv.template get_destination_cooperative_tensor<TPA, TKB, float>();

if (tid < uint(TM)) {
  m_ch[tid] = -INFINITY;
  l_ch[tid] = 0.0f;
  o_sc_row[tid] = 0.0f;
  inv_sc_row[tid] = 0.0f;
}
#pragma unroll
for (uint16_t i = 0; i < o_ch.get_capacity(); ++i) {
  o_ch[i] = 0.0f;
}

// Uniform 4-lanes/row (16 keys/lane) softmax mapping across ALL TM in {8, 16, 24, 48, 64} -> 0-ULP!
const bool sm_active = (tid < uint(TM) * 4u);
const uint rm = sm_active ? (tid >> 2u) : 0u;
const uint sub = tid & 3u;
const uint m_idx = m_base + rm;
const uint row = m_idx / G;
const uint h_in_g = m_idx - row * G;
const bool live = sm_active && (row < uint(rows));
const uint h = kvh * G + (live ? h_in_g : 0u);
#ifdef IK_SHARED_PREFIX
const uint p_pos = uint(row_pos[live ? row : r_first]);
#elif defined(IK_TREE)
const uint p_pos = uint(pos0) + (live ? depths[row] : 0u);
#else
const uint p_pos = uint(pos0) + (live ? row : r_first);
#endif
const uint lo_pos = max(ik_nax2_lo(p_pos, uint(window)), uint(key_start));
const uint a_row = max(lo_pos, ca);
#ifdef IK_SHARED_PREFIX
const uint b_row = min(uint(key_end) - 1u, cb);
#else
const uint b_row = min(p_pos, cb);
#endif
const float k_scale_mul = Q_SPLIT ? 1.0f : scale;

threadgroup_barrier(mem_flags::mem_threadgroup);

if (ta <= tb) {
  const uint base0 = (ta / TN) * TN;
  for (uint base = base0; base <= tb; base += TN) {
    const uint load0 = ta > base ? (ta - base) : 0u;
    const uint n = min(TN, tb - base + 1u);

#ifdef IK_TREE
    const bool is_boundary = (base + n - 1u) >= uint(pos0);
    const uint np = is_boundary ? uint(n_paths) : 1u;
    for (uint pi = 0u; pi < np; ++pi) {
      const uint pmask = is_boundary ? leaf_masks[pi] : 0xffffffffu;
      const bool cur_live = live && (((pmask >> row) & 1u) != 0u);
      const uint pmd = is_boundary ? path_max_depth[pi] : 0u;
#else
      const bool cur_live = live;
#endif

    // 1. Load 64 K/V FP32 head scales + raw int8_t K (512 uint4 copies = 8 KiB, ZERO unpack!)
    if (tid < TN) {
      bool vk = (tid >= load0 && tid < n);
      uint kp_s = base + tid;
#ifdef IK_TREE
      if (vk && is_boundary && kp_s >= uint(pos0)) {
        const uint dd = kp_s - uint(pos0);
        if (dd <= pmd) {
          kp_s = uint(pos0) + path_nodes[pi * 16u + dd];
        } else {
          vk = false;
        }
      }
#endif
      if (vk) {
        const uint rel_j = kp_s - uint(origin);
        const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
        const size_t sidx = size_t(slot) * HKV + kvh;
        ksc_tile[tid] = ksc[sidx] * k_scale_mul;
        vsc_tile[tid] = vsc[sidx];
      } else {
        ksc_tile[tid] = 0.0f;
        vsc_tile[tid] = 0.0f;
      }
    }

    #pragma unroll
    for (uint vi = 0u; vi < K_ITERS; ++vi) {
      const uint e = vi * NT + tid;
      const uint j = e >> 3u;
      const uint d16 = (e & 7u) * 16u;
      bool valid_key = (j >= load0 && j < n);
      uint key_pos = base + j;
#ifdef IK_TREE
      if (valid_key && is_boundary && key_pos >= uint(pos0)) {
        const uint dd = key_pos - uint(pos0);
        if (dd <= pmd) {
          key_pos = uint(pos0) + path_nodes[pi * 16u + dd];
        } else {
          valid_key = false;
        }
      }
#endif
      uint4 kq = uint4(0u);
      if (valid_key) {
        const uint rel_j = key_pos - uint(origin);
        const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
        const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d16;
        kq = *(const device uint4*)(ks + ro);
      }
      *(threadgroup uint4*)(kv_rel.kv + j * 128u + d16) = kq;
    }
    if (tid == 0u) {
      any_rescale = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Cooperative QK: 1 MMA for F16 Q (exact!), 2 back-to-back MMAs for F32 Q
    {
      auto s_cc = op_qk.template get_destination_cooperative_tensor<TQA, TKB, float>();
      #pragma unroll
      for (uint16_t i = 0; i < s_cc.get_capacity(); ++i) {
        s_cc[i] = 0.0f;
      }
      op_qk.run(mQh, K_tg, s_cc);
      if constexpr (Q_SPLIT) {
        TQA Ql_full(const_cast<device half*>(q_pack) + q_plane + q_head_off, dextents<int32_t, 2>(128, int(m_pad)));
        auto mQl = Ql_full.slice(0, int(m_base));
        op_qk.run(mQl, K_tg, s_cc);
      }
      s_cc.store(S_tg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Relative bias staging (0.2% of tiles) OR direct V staging into 8 KiB kv_rel.kv
    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    const bool tile_has_rel = (d_min < uint(rel_len));
    const uint d_max = (tile_has_rel && p_max >= base) ? min(p_max - base, uint(rel_len) - 1u) : 0u;
    const uint d_cnt = (tile_has_rel && p_max >= base && d_max >= d_min) ? (d_max - d_min + 1u) : 0u;
    const bool use_rel_sm = (d_cnt > 0u) && (d_cnt <= 128u);

    if (use_rel_sm) {
      for (uint e = tid; e < uint(DR) * d_cnt; e += NT) {
        const uint ri = e / d_cnt;
        const uint dc = e - ri * d_cnt;
        kv_rel.rel[dc * 16u + ri] = float(relp[size_t(ri) * uint(rel_len) + d_min + dc]);
      }
      if constexpr (DR < 16) {
        for (uint e = tid; e < (16u - uint(DR)) * d_cnt; e += NT) {
          const uint ri = uint(DR) + e / d_cnt;
          const uint dc = e - (ri - uint(DR)) * d_cnt;
          kv_rel.rel[dc * 16u + ri] = 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      // 99.8% of tiles: kv_rel is ALREADY free after QK barrier -> stage V NOW to overlap with softmax!
      #pragma unroll
      for (uint vi = 0u; vi < K_ITERS; ++vi) {
        const uint e = vi * NT + tid;
        const uint j = e >> 3u;
        const uint d16 = (e & 7u) * 16u;
        bool valid_key = (j >= load0 && j < n);
        uint key_pos = base + j;
#ifdef IK_TREE
        if (valid_key && is_boundary && key_pos >= uint(pos0)) {
          const uint dd = key_pos - uint(pos0);
          if (dd <= pmd) {
            key_pos = uint(pos0) + path_nodes[pi * 16u + dd];
          } else {
            valid_key = false;
          }
        }
#endif
        uint4 vq = uint4(0u);
        if (valid_key) {
          const uint rel_j = key_pos - uint(origin);
          const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
          const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d16;
          vq = *(const device uint4*)(vs + ro);
        }
        *(threadgroup uint4*)(kv_rel.kv + j * 128u + d16) = vq;
      }
    }

    // 4. Softmax pass 1: scale scores by FP32 ksc_tile[kj], add optional rel bias, find row max
    const uint k_start = sub * KPT;
    const uint s_base = rm * TN + k_start;
    float loc[KPT];
    float mx = -INFINITY;
    if (sm_active) {
      const bool row_full_no_rel = cur_live && !tile_has_rel && (base >= a_row) && (base + TN - 1u <= b_row);
      if (row_full_no_rel) {
        #pragma unroll
        for (uint ki = 0u; ki < KPT; ++ki) {
          const float sv = sp.s[s_base + ki] * ksc_tile[k_start + ki];
          loc[ki] = sv;
          mx = max(mx, sv);
        }
      } else {
        float4 rv0 = float4(0.0f), rv1 = float4(0.0f), rv2 = float4(0.0f), rv3 = float4(0.0f);
        if (tile_has_rel && cur_live) {
          const size_t roff = (size_t(row) * uint(hq) + h) * uint(DR);
          if constexpr (DR == 16) {
            const vec<RT, 4> a0 = *(const device vec<RT, 4>*)(r + roff + 0u);
            const vec<RT, 4> a1 = *(const device vec<RT, 4>*)(r + roff + 4u);
            const vec<RT, 4> a2 = *(const device vec<RT, 4>*)(r + roff + 8u);
            const vec<RT, 4> a3 = *(const device vec<RT, 4>*)(r + roff + 12u);
            rv0 = float4(float(a0.x), float(a0.y), float(a0.z), float(a0.w));
            rv1 = float4(float(a1.x), float(a1.y), float(a1.z), float(a1.w));
            rv2 = float4(float(a2.x), float(a2.y), float(a2.z), float(a2.w));
            rv3 = float4(float(a3.x), float(a3.y), float(a3.z), float(a3.w));
          } else {
            float ra[16];
            for (uint i = 0u; i < 16u; ++i) ra[i] = (i < uint(DR)) ? float(r[roff + i]) : 0.0f;
            rv0 = float4(ra[0], ra[1], ra[2], ra[3]);
            rv1 = float4(ra[4], ra[5], ra[6], ra[7]);
            rv2 = float4(ra[8], ra[9], ra[10], ra[11]);
            rv3 = float4(ra[12], ra[13], ra[14], ra[15]);
          }
        }
        #pragma unroll
        for (uint ki = 0u; ki < KPT; ++ki) {
          const uint kj = k_start + ki;
          const uint kp = base + kj;
          float sv = -INFINITY;
          if (cur_live && kp >= a_row && kp <= b_row) {
            sv = sp.s[s_base + ki] * ksc_tile[kj];
            if (tile_has_rel && p_pos >= kp) {
              const uint dist = p_pos - kp;
              if (dist < uint(rel_len)) {
                float4 p0v, p1v, p2v, p3v;
                if (use_rel_sm) {
                  const uint ro = (dist - d_min) * 16u;
                  p0v = *(const threadgroup float4*)(kv_rel.rel + ro + 0u);
                  p1v = *(const threadgroup float4*)(kv_rel.rel + ro + 4u);
                  p2v = *(const threadgroup float4*)(kv_rel.rel + ro + 8u);
                  p3v = *(const threadgroup float4*)(kv_rel.rel + ro + 12u);
                } else {
                  float pa[16];
                  for (uint i = 0u; i < 16u; ++i) {
                    pa[i] = (i < uint(DR)) ? float(relp[size_t(i) * uint(rel_len) + dist]) : 0.0f;
                  }
                  p0v = float4(pa[0], pa[1], pa[2], pa[3]);
                  p1v = float4(pa[4], pa[5], pa[6], pa[7]);
                  p2v = float4(pa[8], pa[9], pa[10], pa[11]);
                  p3v = float4(pa[12], pa[13], pa[14], pa[15]);
                }
                float4 acc = fma(rv0, p0v, fma(rv1, p1v, fma(rv2, p2v, rv3 * p3v)));
                sv += (acc.x + acc.y) + (acc.z + acc.w);
              }
            }
          }
          loc[ki] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1u));
      mx = max(mx, simd_shuffle_xor(mx, 2u));
    }
    // Wait until all threads finished reading sp.s & kv_rel.rel before writing sp.p & kv_rel.kv!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Load V (only when use_rel_sm delayed it) + Softmax pass 2 (write sp.p.hi / sp.p.lo)
    if (use_rel_sm) {
      #pragma unroll
      for (uint vi = 0u; vi < K_ITERS; ++vi) {
        const uint e = vi * NT + tid;
        const uint j = e >> 3u;
        const uint d16 = (e & 7u) * 16u;
        bool valid_key = (j >= load0 && j < n);
        uint key_pos = base + j;
#ifdef IK_TREE
        if (valid_key && is_boundary && key_pos >= uint(pos0)) {
          const uint dd = key_pos - uint(pos0);
          if (dd <= pmd) {
            key_pos = uint(pos0) + path_nodes[pi * 16u + dd];
          } else {
            valid_key = false;
          }
        }
#endif
        uint4 vq = uint4(0u);
        if (valid_key) {
          const uint rel_j = key_pos - uint(origin);
          const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
          const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d16;
          vq = *(const device uint4*)(vs + ro);
        }
        *(threadgroup uint4*)(kv_rel.kv + j * 128u + d16) = vq;
      }
    }

    if (sm_active) {
      const float old_m = m_ch[rm];
      const float new_m = max(old_m, mx);
      const float al = (mx > old_m) ? ((old_m == -INFINITY) ? 0.0f : metal::exp2((old_m - mx) * LOG2E)) : 1.0f;
      float q_sum = 0.0f;
      float v_eff = 0.0f;
      #pragma unroll
      for (uint ki = 0u; ki < KPT; ++ki) {
        const uint kj = k_start + ki;
        const float sv = loc[ki];
        const float pv = (sv != -INFINITY) ? metal::exp2((sv - new_m) * LOG2E) : 0.0f;
        q_sum += pv;
        const float w = pv * vsc_tile[kj];
        loc[ki] = w;
        v_eff = max(v_eff, metal::abs(w));
      }
      q_sum = q_sum + simd_shuffle_xor(q_sum, 1u);
      q_sum = q_sum + simd_shuffle_xor(q_sum, 2u);
      v_eff = max(v_eff, simd_shuffle_xor(v_eff, 1u));
      v_eff = max(v_eff, simd_shuffle_xor(v_eff, 2u));

      const float old_sc = o_sc_row[rm];
      float new_sc = old_sc;
      float inv_sc = inv_sc_row[rm];
      const float dom_sc = max(al * old_sc, v_eff);
      float al_eff = al;
      // Keep dom_sc / o_sc in [0.25, 4.0] so ws = pv * vsc / o_sc always sits in half's sweet spot
      // and al_eff = (al * old_sc) / new_sc <= 2.0f across arbitrary mixed scale magnitudes (1e-35..1e+35).
      if (dom_sc == 0.0f) {
        new_sc = 0.0f;
        inv_sc = 0.0f;
        al_eff = 0.0f;
      } else if (old_sc == 0.0f || dom_sc * inv_sc > 4.0f || dom_sc * inv_sc < 0.25f) {
        ik_nax2_pow2_scale(dom_sc, new_sc, inv_sc);
        al_eff = (al * old_sc) * inv_sc;
      }

      #pragma unroll
      for (uint ki = 0u; ki < KPT; ++ki) {
        const uint kj = k_start + ki;
        const float ws = loc[ki] * inv_sc;
        const half ph = half(ws);
        sp.p.hi[rm * TN + kj] = ph;
        if constexpr (Q_SPLIT) {
          const float phf = float(ph);
          const half pl = half(metal::select(ws - phf, 0.0f, !metal::isfinite(phf)));
          sp.p.lo[rm * TN + kj] = pl;
        }
      }
      if (sub == 0u) {
        m_ch[rm] = new_m;
        l_ch[rm] = l_ch[rm] * al + q_sum;
        al_row[rm] = al_eff;
        o_sc_row[rm] = new_sc;
        inv_sc_row[rm] = inv_sc;
        if (al_eff != 1.0f && old_sc != 0.0f) {
          any_rescale = 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Rescale o_ch ONLY when any row updated max/scale (~15% of tiles!), then SINGLE 128-dim PV!
    if (any_rescale != 0u) {
      #pragma unroll
      for (uint16_t i = 0; i < o_ch.get_capacity(); ++i) {
        if (o_ch.is_valid_element(i)) {
          const auto idx = o_ch.get_multidimensional_index(i);
          const float al_r = al_row[uint(idx[1])];
          if (al_r != 1.0f) {
            o_ch[i] = o_ch[i] * al_r;
          }
        }
      }
    }
    op_pv.run(P_hi, V_tg, o_ch);
    if constexpr (Q_SPLIT) {
      op_pv.run(P_lo, V_tg, o_ch);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef IK_TREE
    }
#endif
  }
}

#define IK_NAX2_COOP_STORE(OCC)                                                                           \
  do {                                                                                                    \
    if constexpr (SINGLE) {                                                                               \
      _Pragma("unroll")                                                                                   \
      for (uint16_t i = 0; i < (OCC).get_capacity(); ++i) {                                               \
        if ((OCC).is_valid_element(i)) {                                                                  \
          const auto idx = (OCC).get_multidimensional_index(i);                                           \
          const uint col = uint(idx[0]);                                                                  \
          const uint rm_o = uint(idx[1]);                                                                 \
          const uint gm = m_base + rm_o;                                                                  \
          const uint grow = gm / G;                                                                       \
          if (grow < uint(rows)) {                                                                        \
            const uint gh = kvh * G + (gm - grow * G);                                                    \
            const size_t qr = size_t(grow) * uint(hq) + gh;                                               \
            float val = (OCC)[i] * o_sc_row[rm_o];                                                        \
            const float al = al_row[rm_o];                                                                \
            if (al != 1.0f) {                                                                             \
              val = val * al;                                                                             \
            }                                                                                             \
            val = val / l_ch[rm_o];                                                                       \
            if constexpr (HAS_G) {                                                                        \
              val = val * (1.0f / (1.0f + metal::exp(-float(gate[qr * 128u + col]))));                    \
            }                                                                                             \
            part[qr * 128u + col] = static_cast<OutT>(val);                                               \
          }                                                                                               \
        }                                                                                                 \
      }                                                                                                   \
    } else {                                                                                              \
      _Pragma("unroll")                                                                                   \
      for (uint16_t i = 0; i < (OCC).get_capacity(); ++i) {                                               \
        if ((OCC).is_valid_element(i)) {                                                                  \
          const auto idx = (OCC).get_multidimensional_index(i);                                           \
          const uint col = uint(idx[0]);                                                                  \
          const uint rm_o = uint(idx[1]);                                                                 \
          const uint gm = m_base + rm_o;                                                                  \
          const uint grow = gm / G;                                                                       \
          if (grow < uint(rows)) {                                                                        \
            const uint gh = kvh * G + (gm - grow * G);                                                    \
            const size_t qr = size_t(grow) * uint(hq) + gh;                                               \
            const size_t pb = (qr * uint(nch) + y) * 130u;                                                \
            part[pb + 2u + col] = static_cast<OutT>((OCC)[i] * o_sc_row[rm_o]);                           \
          }                                                                                               \
        }                                                                                                 \
      }                                                                                                   \
    }                                                                                                     \
  } while (0)

if constexpr (SINGLE) {
  if (tid < uint(TM)) {
    const uint gm = m_base + tid;
    const uint grow = gm / G;
    if (grow < uint(rows)) {
      const uint gh = kvh * G + (gm - grow * G);
      const size_t qr = size_t(grow) * uint(hq) + gh;
      float mg = m_ch[tid];
      float lg = l_ch[tid];
      const float s = float(sink[qr]);
      float al = 1.0f;
      if (s > mg) {
        al = (mg == -INFINITY) ? 0.0f : metal::exp2((mg - s) * LOG2E);
        lg = lg * al;
        mg = s;
      }
      lg = lg + metal::exp2((s - mg) * LOG2E);
      al_row[tid] = al;
      l_ch[tid] = lg;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  IK_NAX2_COOP_STORE(o_ch);
} else {
  if (tid < uint(TM)) {
    const uint gm = m_base + tid;
    const uint grow = gm / G;
    if (grow < uint(rows)) {
      const uint gh = kvh * G + (gm - grow * G);
      const size_t qr = size_t(grow) * uint(hq) + gh;
      const size_t pb = (qr * uint(nch) + y) * 130u;
      part[pb] = static_cast<OutT>(m_ch[tid]);
      part[pb + 1u] = static_cast<OutT>(l_ch[tid]);
    }
  }
  IK_NAX2_COOP_STORE(o_ch);
}
#undef IK_NAX2_COOP_STORE
#else
// attn_nax_v2_part: written for hivengine. Decode / tree-verify / shared-prefix NAX v2 chunk
// partial kernel (1..=16 rows for plain/tree, 1..=64 tiled rows for IK_SHARED_PREFIX, 1 chunk per
// tg.y, up to 3 query heads per TG sharing 8 KiB kv_rel union).
// - Uses ROWS_T = 8 for rows <= 8 (plain decode + 8-node DFlash2 verify -> ~14.9 KiB smem = 2 TGs/core!)
//   and ROWS_T = 16 for rows >= 9 (batched pair / 16-node tree verify / shared-prefix Phase A).
// - For IK_Q8 && !SPLIT_KV (QG == 128, Inkling 2 Mini's native Q8 KV format):
//   - Single coalesced 16-byte (uint4) DRAM read per K/V tile; exact int8 -> half unpack (0-bit error!),
//     ZERO kv_lo_reg, HALF the MMAs!
//   - Factored FP32 K-scale (`s * ksc_tile[j]`) before relative bias & softmax.
//   - Per-row exact power-of-2 V-scale factorization (`vs_row` from max_j |p_j * vsc_j|) before splitting
//     into 22-bit `P_hi + P_lo` -> immune to extreme scale magnitudes (1e-38..1e+38) AND strictly
//     0-ULP row-invariant across rows = 1..=16, tree verify, and shared-prefix!
// - For SPLIT_KV (F32 or IK_Q8 with QG < 128): single DRAM read splitting into hi (8 KiB smem) + lo
//   (thread registers) for ~2e-7 accuracy.
//
// Templates: SPLIT_KV (bool), KVT_P (half or bfloat), StoreT (or QG), QT, RT, CHUNK, DR,
//            G_TG (1..=3), ROWS_T (8 or 16), SINGLE_ROW (bool), SINGLE (bool), HAS_G (bool), OutT

const uint g_idx = threadgroup_position_in_grid.x;
const uint y = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = uint(G_TG) * 32u;

const uint HKV = uint(hkv);
const uint G = uint(hq) / HKV;
const uint g_tiles = (G + uint(G_TG) - 1u) / uint(G_TG);
const uint kv_g_total = HKV * g_tiles;
const uint tile = g_idx / kv_g_total;
const uint rem = g_idx - tile * kv_g_total;
const uint kvh = rem / g_tiles;
const uint g_tile = rem - kvh * g_tiles;
const uint h_in_g = g_tile * uint(G_TG) + sg;
const bool sg_live = (h_in_g < G);
const uint h = kvh * G + (sg_live ? h_in_g : 0u);
const uint r_base = tile * uint(ROWS_T);
const uint r_end = min(r_base + uint(ROWS_T), uint(rows)) - 1u;

#ifdef IK_SHARED_PREFIX
uint p_min_v = 0xffffffffu;
uint p_max_v = 0u;
for (uint rr = r_base; rr <= r_end; ++rr) {
  const uint pr = uint(row_pos[rr]);
  p_min_v = min(p_min_v, pr);
  p_max_v = max(p_max_v, pr);
}
const uint p_min = p_min_v;
const uint p_max = p_max_v;
#elif defined(IK_TREE)
const uint p_min = uint(pos0);
const uint p_max = uint(pos0) + uint(max_depth);
#else
const uint p_min = uint(pos0) + r_base;
const uint p_max = uint(pos0) + r_end;
#endif
const uint lo_min = max(ik_nax2_lo(p_min, uint(window)), uint(key_start));
const uint c = uint(c0) + y;
const uint ca = c * uint(CHUNK);
const uint cb = ca + uint(CHUNK) - 1u;
const uint ta = max(lo_min, ca);
#ifdef IK_SHARED_PREFIX
const uint tb = min(uint(key_end) - 1u, cb);
#else
const uint tb = min(p_max, cb);
#endif

// Shared 8 KiB KV / rel_tile union + per-SG union (2 KiB for ROWS_T=8, 4 KiB for ROWS_T=16)
union KvRel {
  KVT_P kv[4096u];       // 32x128 (QK half) or 64x64 (PV half) = 8 KiB
  float rel[128u * 16u]; // transposed relp[d_off][16] = 8 KiB
};
alignas(16) threadgroup KvRel kv_rel;

union SgBuf {
  half q[uint(ROWS_T) * 128u];
  float s[uint(ROWS_T) * 64u];
  struct {
    half hi[uint(ROWS_T) * 64u];
    half lo[uint(ROWS_T) * 64u];
  } p;
};
alignas(16) threadgroup SgBuf sg_buf[G_TG];
threadgroup float m_ch[uint(G_TG) * uint(ROWS_T)];
threadgroup float l_ch[uint(G_TG) * uint(ROWS_T)];
threadgroup float al_row[uint(G_TG) * uint(ROWS_T)];
#ifdef IK_Q8
threadgroup float ksc_tile[SPLIT_KV ? 1u : 64u];
threadgroup float vsc_tile[SPLIT_KV ? 1u : 64u];
threadgroup float vs_row[SPLIT_KV ? 1u : (uint(G_TG) * uint(ROWS_T))];
#endif

using TQA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TKB = tensor<threadgroup KVT_P, dextents<int32_t, 2>, tensor_inline>;
using TPA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TSA = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_qk = matmul2d_descriptor(
    ROWS_T, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_qk, execution_simdgroup> op_qk;
constexpr auto desc_pv = matmul2d_descriptor(
    ROWS_T, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_pv, execution_simdgroup> op_pv;

TQA Q_tg(sg_buf[sg].q, dextents<int32_t, 2>(128, ROWS_T));
TKB K_tg(kv_rel.kv, dextents<int32_t, 2>(128, 32));
TKB V_tg(kv_rel.kv, dextents<int32_t, 2>(64, 64));
TPA P_hi(sg_buf[sg].p.hi, dextents<int32_t, 2>(64, ROWS_T));
TPA P_lo(sg_buf[sg].p.lo, dextents<int32_t, 2>(64, ROWS_T));
TSA S_tg0(sg_buf[sg].s, dextents<int32_t, 2>(32, ROWS_T));
TSA S_tg1(sg_buf[sg].s + uint(ROWS_T) * 32u, dextents<int32_t, 2>(32, ROWS_T));

auto s_cc0 = op_qk.template get_destination_cooperative_tensor<TQA, TKB, float>();
auto s_cc1 = op_qk.template get_destination_cooperative_tensor<TQA, TKB, float>();
auto o_lo = op_pv.template get_destination_cooperative_tensor<TPA, TKB, float>();
auto o_hi = op_pv.template get_destination_cooperative_tensor<TPA, TKB, float>();

if (lane < uint(ROWS_T)) {
  m_ch[sg * uint(ROWS_T) + lane] = -INFINITY;
  l_ch[sg * uint(ROWS_T) + lane] = 0.0f;
}
#pragma unroll
for (uint16_t i = 0; i < o_lo.get_capacity(); ++i) {
  o_lo[i] = 0.0f;
}
#pragma unroll
for (uint16_t i = 0; i < o_hi.get_capacity(); ++i) {
  o_hi[i] = 0.0f;
}

// Preload Q_hi & Q_lo into registers once before the key loop for ROWS_T == 8 (zero Q DRAM reads in loop!)
constexpr uint Q_REG_ROWS = SINGLE_ROW ? 1u : (ROWS_T == 8 ? 8u : 1u);
half4 qh_reg[Q_REG_ROWS];
half4 ql_reg[Q_REG_ROWS];
if constexpr (ROWS_T == 8) {
  const uint d4 = lane * 4u;
  #pragma unroll
  for (uint rq = 0u; rq < Q_REG_ROWS; ++rq) {
    const uint grow = r_base + rq;
    half4 qh = half4(0.0h);
    half4 ql = half4(0.0h);
    if (sg_live && grow < uint(rows)) {
      const size_t qo = (size_t(grow) * uint(hq) + h) * 128u + d4;
      const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qo);
      const float4 qf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;
      qh = half4(qf);
      const float4 qhf = float4(qh);
      ql = half4(metal::select(qf - qhf, float4(0.0f), !metal::isfinite(qhf)));
    }
    qh_reg[rq] = qh;
    ql_reg[rq] = ql;
  }
}

// Thread-to-row softmax mapping: 4 lanes/row (16 keys/lane) for ROWS_T=8, 2 lanes/row (32 keys/lane) for ROWS_T=16
const uint rm = (ROWS_T == 8) ? (lane >> 2u) : (lane >> 1u);
const uint sub = (ROWS_T == 8) ? (lane & 3u) : (lane & 1u);
const uint row = r_base + rm;
const bool live = sg_live && (row < uint(rows));
#ifdef IK_SHARED_PREFIX
const uint p_pos = uint(row_pos[live ? row : r_base]);
#elif defined(IK_TREE)
const uint p_pos = uint(pos0) + (live ? depths[row] : 0u);
#else
const uint p_pos = uint(pos0) + (live ? row : r_base);
#endif
const uint lo_pos = max(ik_nax2_lo(p_pos, uint(window)), uint(key_start));
const uint a_row = max(lo_pos, ca);
#ifdef IK_SHARED_PREFIX
const uint b_row = min(uint(key_end) - 1u, cb);
#else
const uint b_row = min(p_pos, cb);
#endif

float4 rv0 = float4(0.0f), rv1 = float4(0.0f), rv2 = float4(0.0f), rv3 = float4(0.0f);
if (live) {
  const size_t roff = (size_t(row) * uint(hq) + h) * uint(DR);
  if constexpr (DR == 16) {
    const vec<RT, 4> a0 = *(const device vec<RT, 4>*)(r + roff + 0u);
    const vec<RT, 4> a1 = *(const device vec<RT, 4>*)(r + roff + 4u);
    const vec<RT, 4> a2 = *(const device vec<RT, 4>*)(r + roff + 8u);
    const vec<RT, 4> a3 = *(const device vec<RT, 4>*)(r + roff + 12u);
    rv0 = float4(float(a0.x), float(a0.y), float(a0.z), float(a0.w));
    rv1 = float4(float(a1.x), float(a1.y), float(a1.z), float(a1.w));
    rv2 = float4(float(a2.x), float(a2.y), float(a2.z), float(a2.w));
    rv3 = float4(float(a3.x), float(a3.y), float(a3.z), float(a3.w));
  } else {
    float ra[16];
    for (uint i = 0u; i < 16u; ++i) ra[i] = (i < uint(DR)) ? float(r[roff + i]) : 0.0f;
    rv0 = float4(ra[0], ra[1], ra[2], ra[3]);
    rv1 = float4(ra[4], ra[5], ra[6], ra[7]);
    rv2 = float4(ra[8], ra[9], ra[10], ra[11]);
    rv3 = float4(ra[12], ra[13], ra[14], ra[15]);
  }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr uint MAX_KV_ITERS = SPLIT_KV ? ((1024u + uint(G_TG) * 32u - 1u) / (uint(G_TG) * 32u)) : 1u;
half4 kv_lo_reg[MAX_KV_ITERS];

if (ta <= tb) {
  const uint base0 = (ta / 64u) * 64u;
  for (uint base = base0; base <= tb; base += 64u) {
    const uint load0 = ta > base ? (ta - base) : 0u;
    const uint n = min(64u, tb - base + 1u);

#ifdef IK_TREE
    const bool is_boundary = (base + n - 1u) >= uint(pos0);
    const uint np = is_boundary ? uint(n_paths) : 1u;
    for (uint pi = 0u; pi < np; ++pi) {
      const uint pmask = is_boundary ? leaf_masks[pi] : 0xffffffffu;
      const bool cur_live = live && (((pmask >> row) & 1u) != 0u);
      const uint pmd = is_boundary ? path_max_depth[pi] : 0u;
#else
      const bool cur_live = live;
#endif

    // Stage Q_hi (full ROWS_T rows, clearing any P_hi/P_lo leftovers) into sg_buf[sg].q
    if constexpr (ROWS_T == 8) {
      const uint d4 = lane * 4u;
      if constexpr (SINGLE_ROW) {
        *(threadgroup half4*)(sg_buf[sg].q + d4) = qh_reg[0];
        #pragma unroll
        for (uint rq = 1u; rq < 8u; ++rq) {
          *(threadgroup half4*)(sg_buf[sg].q + rq * 128u + d4) = half4(0.0h);
        }
      } else {
        #pragma unroll
        for (uint rq = 0u; rq < 8u; ++rq) {
          *(threadgroup half4*)(sg_buf[sg].q + rq * 128u + d4) = qh_reg[rq];
        }
      }
    } else {
      for (uint e = lane; e < 16u * 32u; e += 32u) {
        const uint rq = e >> 5u;
        const uint d4 = (e & 31u) * 4u;
        const uint grow = r_base + rq;
        half4 qh = half4(0.0h);
        if (sg_live && grow < uint(rows)) {
          const size_t qo = (size_t(grow) * uint(hq) + h) * 128u + d4;
          const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qo);
          const float4 qf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;
          qh = half4(qf);
        }
        *(threadgroup half4*)(sg_buf[sg].q + rq * 128u + d4) = qh;
      }
    }

    // 1. QK in two 32-key halves (K=128 exact), single DRAM read of ks per half!
    const bool has_h1 = (n > 32u);
    for (uint kh = 0u; kh < 2u; ++kh) {
      if (kh == 1u && !has_h1) break;
      const uint j_off = kh * 32u;
#ifdef IK_Q8
      if constexpr (!SPLIT_KV) {
        // Load all 64 K/V FP32 head scales once at kh == 0 (hidden behind uint4 K loads).
        if (kh == 0u) {
          for (uint js = tid; js < 64u; js += nt) {
            bool vk = (js >= load0 && js < n);
            uint kp_s = base + js;
#ifdef IK_TREE
            if (vk && is_boundary && kp_s >= uint(pos0)) {
              const uint dd = kp_s - uint(pos0);
              if (dd <= pmd) {
                kp_s = uint(pos0) + path_nodes[pi * 16u + dd];
              } else {
                vk = false;
              }
            }
#endif
            if (vk) {
              const uint rel_j = kp_s - uint(origin);
              const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
              const size_t sidx = size_t(slot) * HKV + kvh;
              ksc_tile[js] = ksc[sidx];
              vsc_tile[js] = vsc[sidx];
            } else {
              ksc_tile[js] = 0.0f;
              vsc_tile[js] = 0.0f;
            }
          }
        }
        // Coalesced 16-byte (uint4) int8 K loads -> exact half integers (0-bit rounding error).
        for (uint e = tid; e < 256u; e += nt) {
          const uint j_loc = e >> 3u;
          const uint j = j_off + j_loc;
          const uint d16 = (e & 7u) * 16u;
          bool valid_key = (j >= load0 && j < n);
          uint key_pos = base + j;
#ifdef IK_TREE
          if (valid_key && is_boundary && key_pos >= uint(pos0)) {
            const uint dd = key_pos - uint(pos0);
            if (dd <= pmd) {
              key_pos = uint(pos0) + path_nodes[pi * 16u + dd];
            } else {
              valid_key = false;
            }
          }
#endif
          threadgroup half* dst = kv_rel.kv + j_loc * 128u + d16;
          if (valid_key) {
            const uint rel_j = key_pos - uint(origin);
            const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
            const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d16;
            const uint4 kq = *(const device uint4*)(ks + ro);
            *(threadgroup half4*)(dst + 0u) = ik_nax2_unpack_i8x4(kq.x);
            *(threadgroup half4*)(dst + 4u) = ik_nax2_unpack_i8x4(kq.y);
            *(threadgroup half4*)(dst + 8u) = ik_nax2_unpack_i8x4(kq.z);
            *(threadgroup half4*)(dst + 12u) = ik_nax2_unpack_i8x4(kq.w);
          } else {
            *(threadgroup half4*)(dst + 0u) = half4(0.0h);
            *(threadgroup half4*)(dst + 4u) = half4(0.0h);
            *(threadgroup half4*)(dst + 8u) = half4(0.0h);
            *(threadgroup half4*)(dst + 12u) = half4(0.0h);
          }
        }
      } else
#endif
      {
        uint iter = 0u;
        for (uint e = tid; e < 1024u; e += nt, ++iter) {
          const uint j_loc = e >> 5u;
          const uint j = j_off + j_loc;
          const uint d4 = (e & 31u) * 4u;
          bool valid_key = (j >= load0 && j < n);
          uint key_pos = base + j;
#ifdef IK_TREE
          if (valid_key && is_boundary && key_pos >= uint(pos0)) {
            const uint dd = key_pos - uint(pos0);
            if (dd <= pmd) {
              key_pos = uint(pos0) + path_nodes[pi * 16u + dd];
            } else {
              valid_key = false;
            }
          }
#endif
          if constexpr (SPLIT_KV) {
            half4 khi = half4(0.0h);
            half4 klo = half4(0.0h);
            if (valid_key) {
              const uint rel_j = key_pos - uint(origin);
              const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
              const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d4;
#ifdef IK_Q8
              float4 kf;
              if constexpr (uint(QG) >= 4u && (128u % uint(QG)) == 0u) {
                const vec<uint8_t, 4> kq = *(const device vec<uint8_t, 4>*)(ks + ro);
                const float ksv = ksc[ro / size_t(QG)];
                kf = float4(
                    float(as_type<char>(kq.x)),
                    float(as_type<char>(kq.y)),
                    float(as_type<char>(kq.z)),
                    float(as_type<char>(kq.w))) * ksv;
              } else {
                kf = float4(
                    float(as_type<char>(ks[ro + 0u])) * ksc[(ro + 0u) / size_t(QG)],
                    float(as_type<char>(ks[ro + 1u])) * ksc[(ro + 1u) / size_t(QG)],
                    float(as_type<char>(ks[ro + 2u])) * ksc[(ro + 2u) / size_t(QG)],
                    float(as_type<char>(ks[ro + 3u])) * ksc[(ro + 3u) / size_t(QG)]);
              }
#else
              const vec<StoreT, 4> kv = *(const device vec<StoreT, 4>*)(ks + ro);
              const float4 kf = float4(float(kv.x), float(kv.y), float(kv.z), float(kv.w));
#endif
              khi = half4(kf);
              const float4 khf = float4(khi);
              klo = half4(metal::select(kf - khf, float4(0.0f), !metal::isfinite(khf)));
            }
            *(threadgroup half4*)(kv_rel.kv + j_loc * 128u + d4) = khi;
            kv_lo_reg[iter] = klo;
          } else {
            vec<KVT_P, 4> kb = vec<KVT_P, 4>(KVT_P(0.0f));
            if (valid_key) {
              const uint rel_j = key_pos - uint(origin);
              const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
              const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d4;
#ifndef IK_Q8
              const vec<StoreT, 4> kv = *(const device vec<StoreT, 4>*)(ks + ro);
              kb = vec<KVT_P, 4>(KVT_P(kv.x), KVT_P(kv.y), KVT_P(kv.z), KVT_P(kv.w));
#endif
            }
            *(threadgroup vec<KVT_P, 4>*)(kv_rel.kv + j_loc * 128u + d4) = kb;
          }
        }
      }
      // On kh == 1 when !SPLIT_KV, sg_buf[sg].q still holds Q_lo -> restore Q_hi before K_hi!
      if (!SPLIT_KV && kh == 1u) {
        if constexpr (ROWS_T == 8) {
          const uint d4 = lane * 4u;
          #pragma unroll
          for (uint rq = 0u; rq < Q_REG_ROWS; ++rq) {
            *(threadgroup half4*)(sg_buf[sg].q + rq * 128u + d4) = qh_reg[rq];
          }
        } else {
          for (uint e = lane; e < 16u * 32u; e += 32u) {
            const uint rq = e >> 5u;
            const uint d4 = (e & 31u) * 4u;
            const uint grow = r_base + rq;
            half4 qh = half4(0.0h);
            if (sg_live && grow < uint(rows)) {
              const size_t qo = (size_t(grow) * uint(hq) + h) * 128u + d4;
              const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qo);
              qh = half4(float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale);
            }
            *(threadgroup half4*)(sg_buf[sg].q + rq * 128u + d4) = qh;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (kh == 0u) {
        #pragma unroll
        for (uint16_t i = 0; i < s_cc0.get_capacity(); ++i) s_cc0[i] = 0.0f;
        op_qk.run(Q_tg, K_tg, s_cc0);
      } else {
        #pragma unroll
        for (uint16_t i = 0; i < s_cc1.get_capacity(); ++i) s_cc1[i] = 0.0f;
        op_qk.run(Q_tg, K_tg, s_cc1);
      }

      // Stage Q_lo into sg_buf[sg].q (SG-private -> only simdgroup_barrier!)
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if constexpr (ROWS_T == 8) {
        const uint d4 = lane * 4u;
        #pragma unroll
        for (uint rq = 0u; rq < Q_REG_ROWS; ++rq) {
          *(threadgroup half4*)(sg_buf[sg].q + rq * 128u + d4) = ql_reg[rq];
        }
      } else {
        for (uint e = lane; e < 16u * 32u; e += 32u) {
          const uint rq = e >> 5u;
          const uint d4 = (e & 31u) * 4u;
          const uint grow = r_base + rq;
          half4 ql = half4(0.0h);
          if (sg_live && grow < uint(rows)) {
            const size_t qo = (size_t(grow) * uint(hq) + h) * 128u + d4;
            const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qo);
            const float4 qf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;
            const half4 qh = half4(qf);
            const float4 qhf = float4(qh);
            ql = half4(metal::select(qf - qhf, float4(0.0f), !metal::isfinite(qhf)));
          }
          *(threadgroup half4*)(sg_buf[sg].q + rq * 128u + d4) = ql;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (kh == 0u) {
        op_qk.run(Q_tg, K_tg, s_cc0);
      } else {
        op_qk.run(Q_tg, K_tg, s_cc1);
      }

      if constexpr (SPLIT_KV) {
        // Restore Q_hi (SG-private) and spill kv_lo_reg -> kv_rel.kv (ZERO DRAM read!)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint iter2 = 0u;
        for (uint e = tid; e < 1024u; e += nt, ++iter2) {
          const uint j_loc = e >> 5u;
          const uint d4 = (e & 31u) * 4u;
          *(threadgroup half4*)(kv_rel.kv + j_loc * 128u + d4) = kv_lo_reg[iter2];
        }
        if constexpr (ROWS_T == 8) {
          const uint d4 = lane * 4u;
          #pragma unroll
          for (uint rq = 0u; rq < Q_REG_ROWS; ++rq) {
            *(threadgroup half4*)(sg_buf[sg].q + rq * 128u + d4) = qh_reg[rq];
          }
        } else {
          for (uint e = lane; e < 16u * 32u; e += 32u) {
            const uint rq = e >> 5u;
            const uint d4 = (e & 31u) * 4u;
            const uint grow = r_base + rq;
            half4 qh = half4(0.0h);
            if (sg_live && grow < uint(rows)) {
              const size_t qo = (size_t(grow) * uint(hq) + h) * 128u + d4;
              const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qo);
              qh = half4(float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale);
            }
            *(threadgroup half4*)(sg_buf[sg].q + rq * 128u + d4) = qh;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kh == 0u) {
          op_qk.run(Q_tg, K_tg, s_cc0);
        } else {
          op_qk.run(Q_tg, K_tg, s_cc1);
        }
      }
      if (kh == 0u && has_h1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // 2. Store scores to sg_buf[sg].s + cooperatively stage transposed relp into idle kv_rel.rel
    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    const bool tile_has_rel = (d_min < uint(rel_len));
    const uint d_max = (tile_has_rel && p_max >= base) ? min(p_max - base, uint(rel_len) - 1u) : 0u;
    const uint d_cnt = (tile_has_rel && p_max >= base && d_max >= d_min) ? (d_max - d_min + 1u) : 0u;
    const bool use_rel_sm = (d_cnt > 0u) && (d_cnt <= 128u);
    if (use_rel_sm) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint e = tid; e < uint(DR) * d_cnt; e += nt) {
        const uint ri = e / d_cnt;
        const uint dc = e - ri * d_cnt;
        kv_rel.rel[dc * 16u + ri] = float(relp[size_t(ri) * uint(rel_len) + d_min + dc]);
      }
      if constexpr (DR < 16) {
        for (uint e = tid; e < (16u - uint(DR)) * d_cnt; e += nt) {
          const uint ri = uint(DR) + e / d_cnt;
          const uint dc = e - (ri - uint(DR)) * d_cnt;
          kv_rel.rel[dc * 16u + ri] = 0.0f;
        }
      }
    } else {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    s_cc0.store(S_tg0);
    if (has_h1) {
      s_cc1.store(S_tg1);
    }
    if (use_rel_sm) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Softmax with exact 4-quarter sum matching across ROWS_T=8 and ROWS_T=16
    if constexpr (ROWS_T == 8) {
      float loc[16];
      const uint k_start = sub * 16u;
      const uint s_base = (sub < 2u) ? (rm * 32u + k_start) : (uint(ROWS_T) * 32u + rm * 32u + (k_start - 32u));
      float mx = -INFINITY;
      const bool row_full_no_rel = cur_live && !tile_has_rel && (base >= a_row) && (base + 63u <= b_row);
      if (row_full_no_rel) {
        #pragma unroll
        for (uint ki = 0u; ki < 16u; ++ki) {
          float sv = sg_buf[sg].s[s_base + ki];
#ifdef IK_Q8
          if constexpr (!SPLIT_KV) {
            sv = sv * ksc_tile[k_start + ki];
          }
#endif
          loc[ki] = sv;
          mx = max(mx, sv);
        }
      } else {
        #pragma unroll
        for (uint ki = 0u; ki < 16u; ++ki) {
          const uint kj = k_start + ki;
          const uint kp = base + kj;
          float sv = -INFINITY;
          if (cur_live && kp >= a_row && kp <= b_row) {
            sv = sg_buf[sg].s[s_base + ki];
#ifdef IK_Q8
            if constexpr (!SPLIT_KV) {
              sv = sv * ksc_tile[kj];
            }
#endif
            if (tile_has_rel && p_pos >= kp) {
              const uint dist = p_pos - kp;
              if (dist < uint(rel_len)) {
                float4 p0v, p1v, p2v, p3v;
                if (use_rel_sm) {
                  const uint ro = (dist - d_min) * 16u;
                  p0v = *(const threadgroup float4*)(kv_rel.rel + ro + 0u);
                  p1v = *(const threadgroup float4*)(kv_rel.rel + ro + 4u);
                  p2v = *(const threadgroup float4*)(kv_rel.rel + ro + 8u);
                  p3v = *(const threadgroup float4*)(kv_rel.rel + ro + 12u);
                } else {
                  float pa[16];
                  for (uint i = 0u; i < 16u; ++i) {
                    pa[i] = (i < uint(DR)) ? float(relp[size_t(i) * uint(rel_len) + dist]) : 0.0f;
                  }
                  p0v = float4(pa[0], pa[1], pa[2], pa[3]);
                  p1v = float4(pa[4], pa[5], pa[6], pa[7]);
                  p2v = float4(pa[8], pa[9], pa[10], pa[11]);
                  p3v = float4(pa[12], pa[13], pa[14], pa[15]);
                }
                float4 acc = fma(rv0, p0v, fma(rv1, p1v, fma(rv2, p2v, rv3 * p3v)));
                sv += (acc.x + acc.y) + (acc.z + acc.w);
              }
            }
          }
          loc[ki] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1u));
      mx = max(mx, simd_shuffle_xor(mx, 2u));
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const float old_m = m_ch[sg * uint(ROWS_T) + rm];
      const float new_m = max(old_m, mx);
      const float al = (mx > old_m) ? metal::exp(old_m - mx) : 1.0f;
      float q_sum = 0.0f;
#ifdef IK_Q8
      if constexpr (!SPLIT_KV) {
        float w_max = 0.0f;
        #pragma unroll
        for (uint ki = 0u; ki < 16u; ++ki) {
          const uint kj = k_start + ki;
          const float sv = loc[ki];
          const float pv = (sv != -INFINITY) ? metal::exp(sv - new_m) : 0.0f;
          q_sum += pv;
          const float wv = pv * vsc_tile[kj];
          loc[ki] = wv;
          w_max = max(w_max, metal::abs(wv));
        }
        w_max = max(w_max, simd_shuffle_xor(w_max, 1u));
        w_max = max(w_max, simd_shuffle_xor(w_max, 2u));
        float vs_r, inv_vs;
        ik_nax2_pow2_scale(w_max, vs_r, inv_vs);
        #pragma unroll
        for (uint ki = 0u; ki < 16u; ++ki) {
          const uint kj = k_start + ki;
          const float ws = loc[ki] * inv_vs;
          const half ph = half(ws);
          const float phf = float(ph);
          const half pl = half(metal::select(ws - phf, 0.0f, !metal::isfinite(phf)));
          sg_buf[sg].p.hi[rm * 64u + kj] = ph;
          sg_buf[sg].p.lo[rm * 64u + kj] = pl;
        }
        if (sub == 0u) {
          vs_row[sg * uint(ROWS_T) + rm] = vs_r;
        }
      } else
#endif
      {
        #pragma unroll
        for (uint ki = 0u; ki < 16u; ++ki) {
          const uint kj = k_start + ki;
          const float sv = loc[ki];
          const float pv = (sv != -INFINITY) ? metal::exp(sv - new_m) : 0.0f;
          q_sum += pv;
          const half ph = half(pv);
          const half pl = half(pv - float(ph));
          sg_buf[sg].p.hi[rm * 64u + kj] = ph;
          sg_buf[sg].p.lo[rm * 64u + kj] = pl;
        }
      }
      // Exact (q0 + q1) + (q2 + q3) binary tree matching ROWS_T=16!
      q_sum = q_sum + simd_shuffle_xor(q_sum, 1u);
      q_sum = q_sum + simd_shuffle_xor(q_sum, 2u);
      if (sub == 0u) {
        m_ch[sg * uint(ROWS_T) + rm] = new_m;
        l_ch[sg * uint(ROWS_T) + rm] = l_ch[sg * uint(ROWS_T) + rm] * al + q_sum;
        al_row[sg * uint(ROWS_T) + rm] = al;
      }
    } else {
      float loc[32];
      const uint k_start = sub * 32u;
      const uint s_base = (sub == 0u) ? (rm * 32u) : (uint(ROWS_T) * 32u + rm * 32u);
      float mx = -INFINITY;
      const bool row_full_no_rel = cur_live && !tile_has_rel && (base >= a_row) && (base + 63u <= b_row);
      if (row_full_no_rel) {
        #pragma unroll
        for (uint ki = 0u; ki < 32u; ++ki) {
          float sv = sg_buf[sg].s[s_base + ki];
#ifdef IK_Q8
          if constexpr (!SPLIT_KV) {
            sv = sv * ksc_tile[k_start + ki];
          }
#endif
          loc[ki] = sv;
          mx = max(mx, sv);
        }
      } else {
        #pragma unroll
        for (uint ki = 0u; ki < 32u; ++ki) {
          const uint kj = k_start + ki;
          const uint kp = base + kj;
          float sv = -INFINITY;
          if (cur_live && kp >= a_row && kp <= b_row) {
            sv = sg_buf[sg].s[s_base + ki];
#ifdef IK_Q8
            if constexpr (!SPLIT_KV) {
              sv = sv * ksc_tile[kj];
            }
#endif
            if (tile_has_rel && p_pos >= kp) {
              const uint dist = p_pos - kp;
              if (dist < uint(rel_len)) {
                float4 p0v, p1v, p2v, p3v;
                if (use_rel_sm) {
                  const uint ro = (dist - d_min) * 16u;
                  p0v = *(const threadgroup float4*)(kv_rel.rel + ro + 0u);
                  p1v = *(const threadgroup float4*)(kv_rel.rel + ro + 4u);
                  p2v = *(const threadgroup float4*)(kv_rel.rel + ro + 8u);
                  p3v = *(const threadgroup float4*)(kv_rel.rel + ro + 12u);
                } else {
                  float pa[16];
                  for (uint i = 0u; i < 16u; ++i) {
                    pa[i] = (i < uint(DR)) ? float(relp[size_t(i) * uint(rel_len) + dist]) : 0.0f;
                  }
                  p0v = float4(pa[0], pa[1], pa[2], pa[3]);
                  p1v = float4(pa[4], pa[5], pa[6], pa[7]);
                  p2v = float4(pa[8], pa[9], pa[10], pa[11]);
                  p3v = float4(pa[12], pa[13], pa[14], pa[15]);
                }
                float4 acc = fma(rv0, p0v, fma(rv1, p1v, fma(rv2, p2v, rv3 * p3v)));
                sv += (acc.x + acc.y) + (acc.z + acc.w);
              }
            }
          }
          loc[ki] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1u));
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const float old_m = m_ch[sg * uint(ROWS_T) + rm];
      const float new_m = max(old_m, mx);
      const float al = (mx > old_m) ? metal::exp(old_m - mx) : 1.0f;
      float q_a = 0.0f;
      float q_b = 0.0f;
#ifdef IK_Q8
      if constexpr (!SPLIT_KV) {
        float w_max_a = 0.0f;
        #pragma unroll
        for (uint ki = 0u; ki < 16u; ++ki) {
          const uint kj = k_start + ki;
          const float sv = loc[ki];
          const float pv = (sv != -INFINITY) ? metal::exp(sv - new_m) : 0.0f;
          q_a += pv;
          const float wv = pv * vsc_tile[kj];
          loc[ki] = wv;
          w_max_a = max(w_max_a, metal::abs(wv));
        }
        float w_max_b = 0.0f;
        #pragma unroll
        for (uint ki = 16u; ki < 32u; ++ki) {
          const uint kj = k_start + ki;
          const float sv = loc[ki];
          const float pv = (sv != -INFINITY) ? metal::exp(sv - new_m) : 0.0f;
          q_b += pv;
          const float wv = pv * vsc_tile[kj];
          loc[ki] = wv;
          w_max_b = max(w_max_b, metal::abs(wv));
        }
        float w_max = max(w_max_a, w_max_b);
        w_max = max(w_max, simd_shuffle_xor(w_max, 1u));
        float vs_r, inv_vs;
        ik_nax2_pow2_scale(w_max, vs_r, inv_vs);
        #pragma unroll
        for (uint ki = 0u; ki < 32u; ++ki) {
          const uint kj = k_start + ki;
          const float ws = loc[ki] * inv_vs;
          const half ph = half(ws);
          const float phf = float(ph);
          const half pl = half(metal::select(ws - phf, 0.0f, !metal::isfinite(phf)));
          sg_buf[sg].p.hi[rm * 64u + kj] = ph;
          sg_buf[sg].p.lo[rm * 64u + kj] = pl;
        }
        if (sub == 0u) {
          vs_row[sg * uint(ROWS_T) + rm] = vs_r;
        }
      } else
#endif
      {
        #pragma unroll
        for (uint ki = 0u; ki < 16u; ++ki) {
          const uint kj = k_start + ki;
          const float sv = loc[ki];
          const float pv = (sv != -INFINITY) ? metal::exp(sv - new_m) : 0.0f;
          q_a += pv;
          const half ph = half(pv);
          const half pl = half(pv - float(ph));
          sg_buf[sg].p.hi[rm * 64u + kj] = ph;
          sg_buf[sg].p.lo[rm * 64u + kj] = pl;
        }
        #pragma unroll
        for (uint ki = 16u; ki < 32u; ++ki) {
          const uint kj = k_start + ki;
          const float sv = loc[ki];
          const float pv = (sv != -INFINITY) ? metal::exp(sv - new_m) : 0.0f;
          q_b += pv;
          const half ph = half(pv);
          const half pl = half(pv - float(ph));
          sg_buf[sg].p.hi[rm * 64u + kj] = ph;
          sg_buf[sg].p.lo[rm * 64u + kj] = pl;
        }
      }
      float sum = (q_a + q_b);
      sum = sum + simd_shuffle_xor(sum, 1u);
      if (sub == 0u) {
        m_ch[sg * uint(ROWS_T) + rm] = new_m;
        l_ch[sg * uint(ROWS_T) + rm] = l_ch[sg * uint(ROWS_T) + rm] * al + sum;
        al_row[sg * uint(ROWS_T) + rm] = al;
      }
    }
    // Wait until every SG finishes reading kv_rel and writing al_row/vs_row/P_hi/P_lo
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Rescale o_lo / o_hi and run PV in two 64-dim halves (K=64 exact), single DRAM read of vs!
#ifdef IK_Q8
    if constexpr (!SPLIT_KV) {
      for (uint vh = 0u; vh < 2u; ++vh) {
        const uint d_base = vh * 64u;
        // Coalesced 16-byte (uint4) int8 V loads: 64 keys x 4 uint4/key = 256 loads!
        for (uint e = tid; e < 256u; e += nt) {
          const uint j = e >> 2u;
          const uint d16 = (e & 3u) * 16u;
          bool valid_key = (j >= load0 && j < n);
          uint key_pos = base + j;
#ifdef IK_TREE
          if (valid_key && is_boundary && key_pos >= uint(pos0)) {
            const uint dd = key_pos - uint(pos0);
            if (dd <= pmd) {
              key_pos = uint(pos0) + path_nodes[pi * 16u + dd];
            } else {
              valid_key = false;
            }
          }
#endif
          threadgroup half* dst = kv_rel.kv + j * 64u + d16;
          if (valid_key) {
            const uint rel_j = key_pos - uint(origin);
            const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
            const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d_base + d16;
            const uint4 vq = *(const device uint4*)(vs + ro);
            *(threadgroup half4*)(dst + 0u) = ik_nax2_unpack_i8x4(vq.x);
            *(threadgroup half4*)(dst + 4u) = ik_nax2_unpack_i8x4(vq.y);
            *(threadgroup half4*)(dst + 8u) = ik_nax2_unpack_i8x4(vq.z);
            *(threadgroup half4*)(dst + 12u) = ik_nax2_unpack_i8x4(vq.w);
          } else {
            *(threadgroup half4*)(dst + 0u) = half4(0.0h);
            *(threadgroup half4*)(dst + 4u) = half4(0.0h);
            *(threadgroup half4*)(dst + 8u) = half4(0.0h);
            *(threadgroup half4*)(dst + 12u) = half4(0.0h);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto o_tmp = op_pv.template get_destination_cooperative_tensor<TPA, TKB, float>();
        #pragma unroll
        for (uint16_t i = 0; i < o_tmp.get_capacity(); ++i) {
          o_tmp[i] = 0.0f;
        }
        op_pv.run(P_hi, V_tg, o_tmp);
        op_pv.run(P_lo, V_tg, o_tmp);

        if (vh == 0u) {
          #pragma unroll
          for (uint16_t i = 0; i < o_lo.get_capacity(); ++i) {
            if (o_lo.is_valid_element(i)) {
              const auto idx = o_lo.get_multidimensional_index(i);
              const uint r_i = uint(idx[1]);
              if constexpr (SINGLE_ROW) {
                if (r_i != 0u) continue;
              }
              const float al_r = al_row[sg * uint(ROWS_T) + r_i];
              const float vs_r = vs_row[sg * uint(ROWS_T) + r_i];
              float acc = o_lo[i];
              if (al_r != 1.0f) {
                acc = acc * al_r;
              }
              if (vs_r != 0.0f) {
                acc = fma(o_tmp[i], vs_r, acc);
              }
              o_lo[i] = acc;
            }
          }
        } else {
          #pragma unroll
          for (uint16_t i = 0; i < o_hi.get_capacity(); ++i) {
            if (o_hi.is_valid_element(i)) {
              const auto idx = o_hi.get_multidimensional_index(i);
              const uint r_i = uint(idx[1]);
              if constexpr (SINGLE_ROW) {
                if (r_i != 0u) continue;
              }
              const float al_r = al_row[sg * uint(ROWS_T) + r_i];
              const float vs_r = vs_row[sg * uint(ROWS_T) + r_i];
              float acc = o_hi[i];
              if (al_r != 1.0f) {
                acc = acc * al_r;
              }
              if (vs_r != 0.0f) {
                acc = fma(o_tmp[i], vs_r, acc);
              }
              o_hi[i] = acc;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else
#endif
    {
      #pragma unroll
      for (uint16_t i = 0; i < o_lo.get_capacity(); ++i) {
        if (o_lo.is_valid_element(i)) {
          const auto idx = o_lo.get_multidimensional_index(i);
          const float al_r = al_row[sg * uint(ROWS_T) + uint(idx[1])];
          if (al_r != 1.0f) {
            o_lo[i] = o_lo[i] * al_r;
          }
        }
      }
      #pragma unroll
      for (uint16_t i = 0; i < o_hi.get_capacity(); ++i) {
        if (o_hi.is_valid_element(i)) {
          const auto idx = o_hi.get_multidimensional_index(i);
          const float al_r = al_row[sg * uint(ROWS_T) + uint(idx[1])];
          if (al_r != 1.0f) {
            o_hi[i] = o_hi[i] * al_r;
          }
        }
      }

      for (uint vh = 0u; vh < 2u; ++vh) {
        const uint d_base = vh * 64u;
        uint iter = 0u;
        for (uint e = tid; e < 1024u; e += nt, ++iter) {
          const uint j = e >> 4u;
          const uint d4 = (e & 15u) * 4u;
          bool valid_key = (j >= load0 && j < n);
          uint key_pos = base + j;
#ifdef IK_TREE
          if (valid_key && is_boundary && key_pos >= uint(pos0)) {
            const uint dd = key_pos - uint(pos0);
            if (dd <= pmd) {
              key_pos = uint(pos0) + path_nodes[pi * 16u + dd];
            } else {
              valid_key = false;
            }
          }
#endif
          if constexpr (SPLIT_KV) {
            half4 vhi = half4(0.0h);
            half4 vlo = half4(0.0h);
            if (valid_key) {
              const uint rel_j = key_pos - uint(origin);
              const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
              const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d_base + d4;
#ifdef IK_Q8
              float4 vf;
              if constexpr (uint(QG) >= 4u && (128u % uint(QG)) == 0u) {
                const vec<uint8_t, 4> vq = *(const device vec<uint8_t, 4>*)(vs + ro);
                const float vsv = vsc[ro / size_t(QG)];
                vf = float4(
                    float(as_type<char>(vq.x)),
                    float(as_type<char>(vq.y)),
                    float(as_type<char>(vq.z)),
                    float(as_type<char>(vq.w))) * vsv;
              } else {
                vf = float4(
                    float(as_type<char>(vs[ro + 0u])) * vsc[(ro + 0u) / size_t(QG)],
                    float(as_type<char>(vs[ro + 1u])) * vsc[(ro + 1u) / size_t(QG)],
                    float(as_type<char>(vs[ro + 2u])) * vsc[(ro + 2u) / size_t(QG)],
                    float(as_type<char>(vs[ro + 3u])) * vsc[(ro + 3u) / size_t(QG)]);
              }
#else
              const vec<StoreT, 4> vv = *(const device vec<StoreT, 4>*)(vs + ro);
              const float4 vf = float4(float(vv.x), float(vv.y), float(vv.z), float(vv.w));
#endif
              vhi = half4(vf);
              const float4 vhf = float4(vhi);
              vlo = half4(metal::select(vf - vhf, float4(0.0f), !metal::isfinite(vhf)));
            }
            *(threadgroup half4*)(kv_rel.kv + j * 64u + d4) = vhi;
            kv_lo_reg[iter] = vlo;
          } else {
            vec<KVT_P, 4> vb = vec<KVT_P, 4>(KVT_P(0.0f));
            if (valid_key) {
              const uint rel_j = key_pos - uint(origin);
              const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
              const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d_base + d4;
#ifndef IK_Q8
              const vec<StoreT, 4> vv = *(const device vec<StoreT, 4>*)(vs + ro);
              vb = vec<KVT_P, 4>(KVT_P(vv.x), KVT_P(vv.y), KVT_P(vv.z), KVT_P(vv.w));
#endif
            }
            *(threadgroup vec<KVT_P, 4>*)(kv_rel.kv + j * 64u + d4) = vb;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (vh == 0u) {
          op_pv.run(P_hi, V_tg, o_lo);
          op_pv.run(P_lo, V_tg, o_lo);
        } else {
          op_pv.run(P_hi, V_tg, o_hi);
          op_pv.run(P_lo, V_tg, o_hi);
        }

        if constexpr (SPLIT_KV) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          uint iter2 = 0u;
          for (uint e = tid; e < 1024u; e += nt, ++iter2) {
            const uint j = e >> 4u;
            const uint d4 = (e & 15u) * 4u;
            *(threadgroup half4*)(kv_rel.kv + j * 64u + d4) = kv_lo_reg[iter2];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (vh == 0u) {
            op_pv.run(P_hi, V_tg, o_lo);
          } else {
            op_pv.run(P_hi, V_tg, o_hi);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#ifdef IK_TREE
    }
#endif
  }
}

#define IK_NAX2_STORE_HALF(OCC, COL_OFF)                                                                  \
  do {                                                                                                    \
    if constexpr (SINGLE) {                                                                               \
      _Pragma("unroll")                                                                                   \
      for (uint16_t i = 0; i < (OCC).get_capacity(); ++i) {                                               \
        if ((OCC).is_valid_element(i)) {                                                                  \
          const auto idx = (OCC).get_multidimensional_index(i);                                           \
          const uint col = uint(COL_OFF) + uint(idx[0]);                                                  \
          const uint rm_o = uint(idx[1]);                                                                 \
          const uint grow = r_base + rm_o;                                                                \
          if (grow < uint(rows)) {                                                                        \
            const size_t qr = size_t(grow) * uint(hq) + h;                                                \
            float val = (OCC)[i];                                                                         \
            const float al = al_row[sg * uint(ROWS_T) + rm_o];                                            \
            if (al != 1.0f) {                                                                             \
              val = val * al;                                                                             \
            }                                                                                             \
            val = val / l_ch[sg * uint(ROWS_T) + rm_o];                                                   \
            if constexpr (HAS_G) {                                                                        \
              val = val * (1.0f / (1.0f + metal::exp(-float(gate[qr * 128u + col]))));                    \
            }                                                                                             \
            part[qr * 128u + col] = static_cast<OutT>(val);                                               \
          }                                                                                               \
        }                                                                                                 \
      }                                                                                                   \
    } else {                                                                                              \
      _Pragma("unroll")                                                                                   \
      for (uint16_t i = 0; i < (OCC).get_capacity(); ++i) {                                               \
        if ((OCC).is_valid_element(i)) {                                                                  \
          const auto idx = (OCC).get_multidimensional_index(i);                                           \
          const uint col = uint(COL_OFF) + uint(idx[0]);                                                  \
          const uint rm_o = uint(idx[1]);                                                                 \
          const uint grow = r_base + rm_o;                                                                \
          if (grow < uint(rows)) {                                                                        \
            const size_t qr = size_t(grow) * uint(hq) + h;                                                \
            const size_t pb = (qr * uint(nch) + y) * 130u;                                                \
            part[pb + 2u + col] = static_cast<OutT>((OCC)[i]);                                            \
          }                                                                                               \
        }                                                                                                 \
      }                                                                                                   \
    }                                                                                                     \
  } while (0)

if constexpr (SINGLE) {
  if (sg_live && lane < uint(ROWS_T)) {
    const uint grow = r_base + lane;
    if (grow < uint(rows)) {
      const size_t qr = size_t(grow) * uint(hq) + h;
      float mg = m_ch[sg * uint(ROWS_T) + lane];
      float lg = l_ch[sg * uint(ROWS_T) + lane];
      const float s = float(sink[qr]);
      float al = 1.0f;
      if (s > mg) {
        al = metal::exp(mg - s);
        lg = lg * al;
        mg = s;
      }
      lg = lg + metal::exp(s - mg);
      al_row[sg * uint(ROWS_T) + lane] = al;
      l_ch[sg * uint(ROWS_T) + lane] = lg;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_live) {
    IK_NAX2_STORE_HALF(o_lo, 0u);
    IK_NAX2_STORE_HALF(o_hi, 64u);
  }
} else {
  if (sg_live && lane < uint(ROWS_T)) {
    const uint grow = r_base + lane;
    if (grow < uint(rows)) {
      const size_t qr = size_t(grow) * uint(hq) + h;
      const size_t pb = (qr * uint(nch) + y) * 130u;
      part[pb] = static_cast<OutT>(m_ch[sg * uint(ROWS_T) + lane]);
      part[pb + 1u] = static_cast<OutT>(l_ch[sg * uint(ROWS_T) + lane]);
    }
  }
  if (sg_live) {
    IK_NAX2_STORE_HALF(o_lo, 0u);
    IK_NAX2_STORE_HALF(o_hi, 64u);
  }
}
#undef IK_NAX2_STORE_HALF
#endif
