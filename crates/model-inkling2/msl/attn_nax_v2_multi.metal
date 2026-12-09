// Clean-room multi-slot decode & tree-verify chunk partial attention for Inkling 2 on Apple M5 NAX.
// Strictly 0-ULP bit-identical to looping Ferro's single-slot `ik_attn_nax2_part_q8_coop*` (for Q8
// full visits, QG=128) and `ik_attn_dsimd_part*` (for BF16/F16 sliding & full visits).
//
// All launch and per-lane scalar metadata is packed into ONE `meta` U32 buffer (1 Metal buffer
// slot out of 31):
//   Header `meta[0..8]`:
//     [0] hq, [1] hkv, [2] window, [3] rel_len, [4] scale_bits (f32), [5] n_lanes,
//     [6] max_nch, [7] reserved
//   Per-lane descriptor at `8 + lane_idx * 16`:
//     [0]  pos0
//     [1]  rows (1..=16)
//     [2]  row_off (row index in stacked q, r, sink, gate, and direct out when SINGLE)
//     [3]  q_pack_off_128 (Q8 coop only: lane start in q_pack in units of 128 halves)
//     [4]  m_pad (Q8 coop only: padded M = ceil(rows * G / TM) * TM)
//     [5]  cap
//     [6]  origin
//     [7]  c0
//     [8]  nch
//     [9]  key_start
//     [10] part_entry_off (lane start in part in units of 130 floats)
//     [11] chunk (per-lane adaptive chunk size: 128 or 512/1024/2048/4096)
//     [12] max_depth (IK_TREE only)
//     [13] n_paths (IK_TREE only: 0 = plain chain lane, >= 1 = branching VerifyTree lane)
//     [14] lane_tiles (Q8 coop only: m_pad / TM)
//     [15] reserved
//
// When `IK_TREE` is defined, `tree_meta` holds per-lane packed tree tables at stride 304 u32:
//   +0..16:    depths[16]
//   +16..32:   leaf_masks[16]
//   +32..288:  path_nodes[16 * 16]
//   +288..304: path_max_depth[16]
//
// Metal buffer budget (max 31):
//   - Q8 coop (`IK_Q8_COOP`, 5 lanes x 4 bufs): 6 (or 7 w/ tree) + 20 + 1 out = 27 (28) <= 31.
//   - BF16/F16 (`!IK_Q8_COOP`, 8 lanes x 2 bufs): 6 (or 7 w/ tree) + 16 + 1 out = 23 (24) <= 31.

#ifdef IK_Q8_COOP
// ================================================================================================
// Branch 1: Multi-slot cooperative native-int8 NAX v2 Q8 (QG == 128, up to 5 lanes/launch).
// Templates: TM (8, 16, 24, 48, 64), NSG (4, 8), Q_SPLIT (bool), DR, RT, SINGLE, HAS_G, OutT
// Grid: [max_tiles * hkv * tg, SINGLE ? 1 : max_nch, n_lanes], Group: [tg, 1, 1]
// ================================================================================================
constexpr uint TN = 64u;
constexpr uint KPT = 16u;
constexpr uint NT = uint(NSG) * 32u;
constexpr uint K_ITERS = 512u / NT;
constexpr float LOG2E = 1.4426950408889634f;

const uint g_idx = threadgroup_position_in_grid.x;
const uint y = threadgroup_position_in_grid.y;
const uint lane_idx = threadgroup_position_in_grid.z;
const uint tid = thread_position_in_threadgroup.x;

const uint n_lanes = meta[5];
if (lane_idx >= n_lanes) {
  return;
}

const uint hq_u = meta[0];
const uint HKV = meta[1];
const uint window_u = meta[2];
const uint rel_len_u = meta[3];
const float scale_f = as_type<float>(meta[4]);

const uint mbase = 8u + (lane_idx << 4u);
const uint pos0_u = meta[mbase + 0u];
const uint rows_u = meta[mbase + 1u];
const uint row_off_u = meta[mbase + 2u];
const uint q_pack_off_128 = meta[mbase + 3u];
const uint m_pad_u = meta[mbase + 4u];
const uint cap_u = meta[mbase + 5u];
const uint origin_u = meta[mbase + 6u];
const uint c0_u = meta[mbase + 7u];
const uint nch_u = meta[mbase + 8u];
const uint key_start_u = meta[mbase + 9u];
const uint part_entry_off = meta[mbase + 10u];
const uint chunk_u = meta[mbase + 11u];
#ifdef IK_TREE
const uint max_depth_u = meta[mbase + 12u];
const uint n_paths_u = meta[mbase + 13u];
const bool lane_is_tree = (n_paths_u != 0u);
#endif
const uint lane_tiles = meta[mbase + 14u];

const uint G = hq_u / HKV;
const uint tile = g_idx / HKV;
const uint kvh = g_idx - tile * HKV;
if (y >= nch_u || tile >= lane_tiles) {
  return;
}

const device uint8_t* ks = ks0;
const device uint8_t* vs = vs0;
const device float* ksc = ksc0;
const device float* vsc = vsc0;
switch (lane_idx) {
  case 1u: ks = ks1; vs = vs1; ksc = ksc1; vsc = vsc1; break;
  case 2u: ks = ks2; vs = vs2; ksc = ksc2; vsc = vsc2; break;
  case 3u: ks = ks3; vs = vs3; ksc = ksc3; vsc = vsc3; break;
  case 4u: ks = ks4; vs = vs4; ksc = ksc4; vsc = vsc4; break;
  default: break;
}

#ifdef IK_TREE
const device uint* tbase = tree_meta + size_t(lane_idx) * 304u;
const device uint* depths = tbase + 0u;
const device uint* leaf_masks = tbase + 16u;
const device uint* path_nodes = tbase + 32u;
const device uint* path_max_depth = tbase + 288u;
#endif

const uint m_base = tile * uint(TM);
const uint r_first = m_base / G;
const uint r_last = min((m_base + uint(TM) - 1u) / G, rows_u - 1u);

#ifdef IK_TREE
const uint p_min = lane_is_tree ? pos0_u : (pos0_u + r_first);
const uint p_max = lane_is_tree ? (pos0_u + max_depth_u) : (pos0_u + r_last);
#else
const uint p_min = pos0_u + r_first;
const uint p_max = pos0_u + r_last;
#endif
const uint lo_min = max(ik_nax2_lo(p_min, window_u), key_start_u);
const uint c = c0_u + y;
const uint ca = c * chunk_u;
const uint cb = ca + chunk_u - 1u;
const uint ta = max(lo_min, ca);
const uint tb = min(p_max, cb);

union KvRelC {
  int8_t kv[TN * 128u];
  float rel[128u * 16u];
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

const device half* q_pack_lane = q_pack + size_t(q_pack_off_128) * 128u;
const size_t q_plane = size_t(HKV) * size_t(m_pad_u) * 128u;
const size_t q_head_off = size_t(kvh) * size_t(m_pad_u) * 128u;
TQA Qh_full(const_cast<device half*>(q_pack_lane) + q_head_off, dextents<int32_t, 2>(128, int(m_pad_u)));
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

const bool sm_active = (tid < uint(TM) * 4u);
const uint rm = sm_active ? (tid >> 2u) : 0u;
const uint sub = tid & 3u;
const uint m_idx = m_base + rm;
const uint row = m_idx / G;
const uint h_in_g = m_idx - row * G;
const bool live = sm_active && (row < rows_u);
const uint h = kvh * G + (live ? h_in_g : 0u);
#ifdef IK_TREE
const uint p_pos = pos0_u + (live ? (lane_is_tree ? depths[row] : row) : (lane_is_tree ? 0u : r_first));
#else
const uint p_pos = pos0_u + (live ? row : r_first);
#endif
const uint lo_pos = max(ik_nax2_lo(p_pos, window_u), key_start_u);
const uint a_row = max(lo_pos, ca);
const uint b_row = min(p_pos, cb);
const float k_scale_mul = Q_SPLIT ? 1.0f : scale_f;

threadgroup_barrier(mem_flags::mem_threadgroup);

if (ta <= tb) {
  const uint base0 = (ta / TN) * TN;
  for (uint base = base0; base <= tb; base += TN) {
    const uint load0 = ta > base ? (ta - base) : 0u;
    const uint n = min(TN, tb - base + 1u);

#ifdef IK_TREE
    const bool is_boundary = lane_is_tree && ((base + n - 1u) >= pos0_u);
    const uint np = is_boundary ? n_paths_u : 1u;
    for (uint pi = 0u; pi < np; ++pi) {
      const uint pmask = is_boundary ? leaf_masks[pi] : 0xffffffffu;
      const bool cur_live = live && (((pmask >> row) & 1u) != 0u);
      const uint pmd = is_boundary ? path_max_depth[pi] : 0u;
#else
      const bool cur_live = live;
#endif

    if (tid < TN) {
      bool vk = (tid >= load0 && tid < n);
      uint kp_s = base + tid;
#ifdef IK_TREE
      if (vk && is_boundary && kp_s >= pos0_u) {
        const uint dd = kp_s - pos0_u;
        if (dd <= pmd) {
          kp_s = pos0_u + path_nodes[pi * 16u + dd];
        } else {
          vk = false;
        }
      }
#endif
      if (vk) {
        const uint rel_j = kp_s - origin_u;
        const uint slot = (rel_j < cap_u) ? rel_j : (rel_j % cap_u);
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
      if (valid_key && is_boundary && key_pos >= pos0_u) {
        const uint dd = key_pos - pos0_u;
        if (dd <= pmd) {
          key_pos = pos0_u + path_nodes[pi * 16u + dd];
        } else {
          valid_key = false;
        }
      }
#endif
      uint4 kq = uint4(0u);
      if (valid_key) {
        const uint rel_j = key_pos - origin_u;
        const uint slot = (rel_j < cap_u) ? rel_j : (rel_j % cap_u);
        const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d16;
        kq = *(const device uint4*)(ks + ro);
      }
      *(threadgroup uint4*)(kv_rel.kv + j * 128u + d16) = kq;
    }
    if (tid == 0u) {
      any_rescale = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      auto s_cc = op_qk.template get_destination_cooperative_tensor<TQA, TKB, float>();
      #pragma unroll
      for (uint16_t i = 0; i < s_cc.get_capacity(); ++i) {
        s_cc[i] = 0.0f;
      }
      op_qk.run(mQh, K_tg, s_cc);
      if constexpr (Q_SPLIT) {
        TQA Ql_full(const_cast<device half*>(q_pack_lane) + q_plane + q_head_off, dextents<int32_t, 2>(128, int(m_pad_u)));
        auto mQl = Ql_full.slice(0, int(m_base));
        op_qk.run(mQl, K_tg, s_cc);
      }
      s_cc.store(S_tg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    const bool tile_has_rel = (d_min < rel_len_u);
    const uint d_max = (tile_has_rel && p_max >= base) ? min(p_max - base, rel_len_u - 1u) : 0u;
    const uint d_cnt = (tile_has_rel && p_max >= base && d_max >= d_min) ? (d_max - d_min + 1u) : 0u;
    const bool use_rel_sm = (d_cnt > 0u) && (d_cnt <= 128u);

    if (use_rel_sm) {
      for (uint e = tid; e < uint(DR) * d_cnt; e += NT) {
        const uint ri = e / d_cnt;
        const uint dc = e - ri * d_cnt;
        kv_rel.rel[dc * 16u + ri] = float(relp[size_t(ri) * rel_len_u + d_min + dc]);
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
      #pragma unroll
      for (uint vi = 0u; vi < K_ITERS; ++vi) {
        const uint e = vi * NT + tid;
        const uint j = e >> 3u;
        const uint d16 = (e & 7u) * 16u;
        bool valid_key = (j >= load0 && j < n);
        uint key_pos = base + j;
#ifdef IK_TREE
        if (valid_key && is_boundary && key_pos >= pos0_u) {
          const uint dd = key_pos - pos0_u;
          if (dd <= pmd) {
            key_pos = pos0_u + path_nodes[pi * 16u + dd];
          } else {
            valid_key = false;
          }
        }
#endif
        uint4 vq = uint4(0u);
        if (valid_key) {
          const uint rel_j = key_pos - origin_u;
          const uint slot = (rel_j < cap_u) ? rel_j : (rel_j % cap_u);
          const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d16;
          vq = *(const device uint4*)(vs + ro);
        }
        *(threadgroup uint4*)(kv_rel.kv + j * 128u + d16) = vq;
      }
    }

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
          const size_t roff = (size_t(row_off_u + row) * hq_u + h) * uint(DR);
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
              if (dist < rel_len_u) {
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
                    pa[i] = (i < uint(DR)) ? float(relp[size_t(i) * rel_len_u + dist]) : 0.0f;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (use_rel_sm) {
      #pragma unroll
      for (uint vi = 0u; vi < K_ITERS; ++vi) {
        const uint e = vi * NT + tid;
        const uint j = e >> 3u;
        const uint d16 = (e & 7u) * 16u;
        bool valid_key = (j >= load0 && j < n);
        uint key_pos = base + j;
#ifdef IK_TREE
        if (valid_key && is_boundary && key_pos >= pos0_u) {
          const uint dd = key_pos - pos0_u;
          if (dd <= pmd) {
            key_pos = pos0_u + path_nodes[pi * 16u + dd];
          } else {
            valid_key = false;
          }
        }
#endif
        uint4 vq = uint4(0u);
        if (valid_key) {
          const uint rel_j = key_pos - origin_u;
          const uint slot = (rel_j < cap_u) ? rel_j : (rel_j % cap_u);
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

#define IK_NAX2_COOP_MULTI_STORE(OCC)                                                                     \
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
          if (grow < rows_u) {                                                                            \
            const uint gh = kvh * G + (gm - grow * G);                                                    \
            const size_t qr_g = size_t(row_off_u + grow) * hq_u + gh;                                     \
            float val = (OCC)[i] * o_sc_row[rm_o];                                                        \
            const float al = al_row[rm_o];                                                                \
            if (al != 1.0f) {                                                                             \
              val = val * al;                                                                             \
            }                                                                                             \
            val = val / l_ch[rm_o];                                                                       \
            if constexpr (HAS_G) {                                                                        \
              val = val * (1.0f / (1.0f + metal::exp(-float(gate[qr_g * 128u + col]))));                  \
            }                                                                                             \
            part[qr_g * 128u + col] = static_cast<OutT>(val);                                             \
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
          if (grow < rows_u) {                                                                            \
            const uint gh = kvh * G + (gm - grow * G);                                                    \
            const size_t qr_l = size_t(grow) * hq_u + gh;                                                 \
            const size_t pb = (size_t(part_entry_off) + qr_l * size_t(nch_u) + size_t(y)) * 130u;         \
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
    if (grow < rows_u) {
      const uint gh = kvh * G + (gm - grow * G);
      const size_t qr_g = size_t(row_off_u + grow) * hq_u + gh;
      float mg = m_ch[tid];
      float lg = l_ch[tid];
      const float s = float(sink[qr_g]);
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
  IK_NAX2_COOP_MULTI_STORE(o_ch);
} else {
  if (tid < uint(TM)) {
    const uint gm = m_base + tid;
    const uint grow = gm / G;
    if (grow < rows_u) {
      const uint gh = kvh * G + (gm - grow * G);
      const size_t qr_l = size_t(grow) * hq_u + gh;
      const size_t pb = (size_t(part_entry_off) + qr_l * size_t(nch_u) + size_t(y)) * 130u;
      part[pb] = static_cast<OutT>(m_ch[tid]);
      part[pb + 1u] = static_cast<OutT>(l_ch[tid]);
    }
  }
  IK_NAX2_COOP_MULTI_STORE(o_ch);
}
#undef IK_NAX2_COOP_MULTI_STORE

#else
// ================================================================================================
// Branch 2: Multi-slot packed-butterfly FP32 SIMD decode/tree attention for BF16/F16 KV stores
// (up to 8 lanes/launch, exact 0-ULP parity with single-slot `ik_attn_dsimd_part*`).
// Templates: QT, DR, RT_SG (1, 2, 4), SINGLE (bool), HAS_G (bool), OutT, StoreT (bfloat or half)
// Grid: [hkv * tg, SINGLE ? 1 : max_nch, n_lanes], Group: [tg, 1, 1]
// ================================================================================================
constexpr uint SB = 8u;
const uint kvh = threadgroup_position_in_grid.x;
const uint y = threadgroup_position_in_grid.y;
const uint lane_idx = threadgroup_position_in_grid.z;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;

const uint n_lanes = meta[5];
if (lane_idx >= n_lanes) {
  return;
}

const uint hq_u = meta[0];
const uint HKV = meta[1];
const uint window_u = meta[2];
const uint rel_len_u = meta[3];
const float scale_f = as_type<float>(meta[4]);

const uint mbase = 8u + (lane_idx << 4u);
const uint pos0_u = meta[mbase + 0u];
const uint rows_u = meta[mbase + 1u];
const uint row_off_u = meta[mbase + 2u];
const uint cap_u = meta[mbase + 5u];
const uint origin_u = meta[mbase + 6u];
const uint c0_u = meta[mbase + 7u];
const uint nch_u = meta[mbase + 8u];
const uint key_start_u = meta[mbase + 9u];
const uint part_entry_off = meta[mbase + 10u];
const uint chunk_u = meta[mbase + 11u];
#ifdef IK_TREE
const uint max_depth_u = meta[mbase + 12u];
const uint n_paths_u = meta[mbase + 13u];
const bool lane_is_tree = (n_paths_u != 0u);
#endif

if (y >= nch_u) {
  return;
}

const device StoreT* ks = ks0;
const device StoreT* vs = vs0;
switch (lane_idx) {
  case 1u: ks = ks1; vs = vs1; break;
  case 2u: ks = ks2; vs = vs2; break;
  case 3u: ks = ks3; vs = vs3; break;
  case 4u: ks = ks4; vs = vs4; break;
  case 5u: ks = ks5; vs = vs5; break;
  case 6u: ks = ks6; vs = vs6; break;
  case 7u: ks = ks7; vs = vs7; break;
  default: break;
}

#ifdef IK_TREE
const device uint* tbase = tree_meta + size_t(lane_idx) * 304u;
const device uint* depths = tbase + 0u;
const device uint* leaf_masks = tbase + 16u;
const device uint* path_nodes = tbase + 32u;
const device uint* path_max_depth = tbase + 288u;
#endif

const uint G = hq_u / HKV;
const uint rg = sg / G;
const uint r_base = rg * uint(RT_SG);
const uint h = kvh * G + (sg % G);
const uint d0 = lane * 4u;

const uint c = c0_u + y;
const uint ca = c * chunk_u;
const uint cb = ca + chunk_u - 1u;

const uint p_min = pos0_u;
#ifdef IK_TREE
const uint p_max = lane_is_tree ? (pos0_u + max_depth_u) : (pos0_u + rows_u - 1u);
#else
const uint p_max = pos0_u + rows_u - 1u;
#endif
const uint lo_min = max(ik_dsimd_lo(p_min, window_u), key_start_u);
const uint ta = max(lo_min, ca);
const uint tb = min(p_max, cb);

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
  if (r_i < rows_u) {
    live_mask |= (1u << rr);
#ifdef IK_TREE
    const uint pr = pos0_u + (lane_is_tree ? depths[r_i] : r_i);
#else
    const uint pr = pos0_u + r_i;
#endif
    const uint ar = max(max(ik_dsimd_lo(pr, window_u), key_start_u), ca);
    const uint br = min(pr, cb);
    lo_max_sg = max(lo_max_sg, ar);
    p_min_sg = min(p_min_sg, br);
    const size_t qr_g = size_t(row_off_u + r_i) * hq_u + h;
    const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qr_g * 128u + d0);
    q4[rr] = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale_f;
  } else {
    q4[rr] = float4(0.0f);
  }
}

alignas(16) threadgroup StoreT k_tile[2][SB * 128u];
alignas(16) threadgroup StoreT v_tile[2][SB * 128u];
threadgroup float rel_tile[16u * 25u];

if (ta <= tb) {
  const uint base0 = (ta / SB) * SB;
  uint buf = 0u;
  for (uint base = base0; base <= tb; base += SB) {
    const uint load0 = (ta > base) ? (ta - base) : 0u;
    const uint n = min(SB, tb - base + 1u);
    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    const bool tile_has_rel = (d_min < rel_len_u);

#ifdef IK_TREE
    const bool committed_only = !lane_is_tree || ((base + n - 1u) < pos0_u);
    const uint lf_cnt = committed_only ? 1u : n_paths_u;
    bool rel_loaded = false;
    for (uint lf = 0u; lf < lf_cnt; ++lf) {
      uint n_lf = n;
      if (!committed_only) {
        const uint lf_end = min(pos0_u + path_max_depth[lf], cb);
        if (lf_end < base) {
          continue;
        }
        n_lf = min(SB, lf_end - base + 1u);
      }
      if (load0 < n_lf) {
        const uint total8 = (n_lf - load0) * 16u;
        for (uint e = tid; e < total8; e += nt) {
          const uint t = load0 + (e >> 4u);
          const uint d8 = (e & 15u) * 8u;
          const uint j = base + t;
          const uint phys_j =
              (committed_only || j < pos0_u) ? j : (pos0_u + path_nodes[lf * 16u + (j - pos0_u)]);
          const uint rel_j = phys_j - origin_u;
          const uint slot = (rel_j < cap_u) ? rel_j : (rel_j % cap_u);
          const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d8;
          *(threadgroup uint4*)(k_tile[buf] + t * 128u + d8) = *(const device uint4*)(ks + ro);
          *(threadgroup uint4*)(v_tile[buf] + t * 128u + d8) = *(const device uint4*)(vs + ro);
        }
      }
      const bool use_rel_tile = tile_has_rel;
      if (use_rel_tile && !rel_loaded) {
        rel_loaded = true;
        const uint d_cnt = min(p_max - base, rel_len_u - 1u) - d_min + 1u;
        for (uint e = tid; e < uint(DR) * 32u; e += nt) {
          const uint ri = e >> 5u;
          const uint dc = e & 31u;
          if (dc < d_cnt) {
            rel_tile[ri * 25u + dc] = float(relp[size_t(ri) * rel_len_u + d_min + dc]);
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
      const uint total8 = (n - load0) * 16u;
      for (uint e = tid; e < total8; e += nt) {
        const uint t = load0 + (e >> 4u);
        const uint d8 = (e & 15u) * 8u;
        const uint rel_j = (base + t) - origin_u;
        const uint slot = (rel_j < cap_u) ? rel_j : (rel_j % cap_u);
        const size_t ro = (size_t(slot) * HKV + kvh) * 128u + d8;
        *(threadgroup uint4*)(k_tile[buf] + t * 128u + d8) = *(const device uint4*)(ks + ro);
        *(threadgroup uint4*)(v_tile[buf] + t * 128u + d8) = *(const device uint4*)(vs + ro);
      }
      const bool use_rel_tile = tile_has_rel;
      if (use_rel_tile) {
        const uint d_cnt = min(p_max - base, rel_len_u - 1u) - d_min + 1u;
        for (uint e = tid; e < uint(DR) * 32u; e += nt) {
          const uint ri = e >> 5u;
          const uint dc = e & 31u;
          if (dc < d_cnt) {
            rel_tile[ri * 25u + dc] = float(relp[size_t(ri) * rel_len_u + d_min + dc]);
          }
        }
      }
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
            const vec<StoreT, 4> kva = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_a);
            const vec<StoreT, 4> kvb = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_b);
            const float4 ka = float4(float(kva.x), float(kva.y), float(kva.z), float(kva.w));
            const float4 kb = float4(float(kvb.x), float(kvb.y), float(kvb.z), float(kvb.w));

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

            float c_acc = (bit2 ? b1 : b0) + simd_shuffle_xor(bit2 ? b0 : b1, 4u);
            c_acc = c_acc + simd_shuffle_xor(c_acc, 8u);
            c_acc = c_acc + simd_shuffle_xor(c_acc, 16u);

            if (tp_lane == tp) {
              my_s = c_acc;
            }
          }

          const uint rr_me = lane & 3u;
          const bool lv_me = ((live_mask >> rr_me) & 1u) != 0u;
          if (tile_has_rel && lv_me) {
            const uint r_i = r_base + rr_me;
#ifdef IK_TREE
            const uint pr_me = pos0_u + (lane_is_tree ? depths[r_i] : r_i);
#else
            const uint pr_me = pos0_u + r_i;
#endif
            const uint dist = pr_me - (base + (lane >> 2u));
            if (dist < rel_len_u) {
              const size_t qr_g = size_t(row_off_u + r_i) * hq_u + h;
              my_s = my_s + ik_dsimd_rel_bias<DR>(r + qr_g * uint(DR), rel_tile, dist - d_min);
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
            const vec<StoreT, 4> vva = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_a);
            const vec<StoreT, 4> vvb = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_b);
            const float4 va = float4(float(vva.x), float(vva.y), float(vva.z), float(vva.w));
            const float4 vb = float4(float(vvb.x), float(vvb.y), float(vvb.z), float(vvb.w));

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
            const vec<StoreT, 4> kva = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_a);
            const vec<StoreT, 4> kvb = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_b);
            const float4 ka = float4(float(kva.x), float(kva.y), float(kva.z), float(kva.w));
            const float4 kb = float4(float(kvb.x), float(kvb.y), float(kvb.z), float(kvb.w));

            const float p0a = fma(q4[0].x, ka.x, fma(q4[0].y, ka.y, fma(q4[0].z, ka.z, q4[0].w * ka.w)));
            const float p1a = fma(q4[1].x, ka.x, fma(q4[1].y, ka.y, fma(q4[1].z, ka.z, q4[1].w * ka.w)));
            const float p0b = fma(q4[0].x, kb.x, fma(q4[0].y, kb.y, fma(q4[0].z, kb.z, q4[0].w * kb.w)));
            const float p1b = fma(q4[1].x, kb.x, fma(q4[1].y, kb.y, fma(q4[1].z, kb.z, q4[1].w * kb.w)));

            const float a0 = (odd ? p1a : p0a) + simd_shuffle_xor(odd ? p0a : p1a, 1u);
            const float a1 = (odd ? p1b : p0b) + simd_shuffle_xor(odd ? p0b : p1b, 1u);
            float b_acc = (bit1 ? a1 : a0) + simd_shuffle_xor(bit1 ? a0 : a1, 2u);
            b_acc = b_acc + simd_shuffle_xor(b_acc, 4u);
            b_acc = b_acc + simd_shuffle_xor(b_acc, 8u);
            b_acc = b_acc + simd_shuffle_xor(b_acc, 16u);

            if (lane < 16u && tp_lane == tp) {
              my_s = b_acc;
            }
          }

          const uint rr_me = lane & 1u;
          const bool lv_me = (lane < 16u) && (((live_mask >> rr_me) & 1u) != 0u);
          if (tile_has_rel && lv_me) {
            const uint r_i = r_base + rr_me;
#ifdef IK_TREE
            const uint pr_me = pos0_u + (lane_is_tree ? depths[r_i] : r_i);
#else
            const uint pr_me = pos0_u + r_i;
#endif
            const uint dist = pr_me - (base + (lane >> 1u));
            if (dist < rel_len_u) {
              const size_t qr_g = size_t(row_off_u + r_i) * hq_u + h;
              my_s = my_s + ik_dsimd_rel_bias<DR>(r + qr_g * uint(DR), rel_tile, dist - d_min);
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
            const vec<StoreT, 4> vva = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_a);
            const vec<StoreT, 4> vvb = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_b);
            const float4 va = float4(float(vva.x), float(vva.y), float(vva.z), float(vva.w));
            const float4 vb = float4(float(vvb.x), float(vvb.y), float(vvb.z), float(vvb.w));

            o4[0] = fma(simd_broadcast(pj_me, t0 * 2u + 2u), vb, fma(simd_broadcast(pj_me, t0 * 2u + 0u), va, o4[0]));
            o4[1] = fma(simd_broadcast(pj_me, t0 * 2u + 3u), vb, fma(simd_broadcast(pj_me, t0 * 2u + 1u), va, o4[1]));
          }
        } else {
          const bool odd = (lane & 1u) != 0u;
          const uint tp_lane = lane >> 1u;
          float my_s = -INFINITY;

          #pragma unroll
          for (uint tp = 0u; tp < 4u; ++tp) {
            const uint kb_a = (tp * 2u) * 128u + d0;
            const uint kb_b = (tp * 2u + 1u) * 128u + d0;
            const vec<StoreT, 4> kva = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_a);
            const vec<StoreT, 4> kvb = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb_b);
            const float4 ka = float4(float(kva.x), float(kva.y), float(kva.z), float(kva.w));
            const float4 kb = float4(float(kvb.x), float(kvb.y), float(kvb.z), float(kvb.w));

            const float pa = fma(q4[0].x, ka.x, fma(q4[0].y, ka.y, fma(q4[0].z, ka.z, q4[0].w * ka.w)));
            const float pb = fma(q4[0].x, kb.x, fma(q4[0].y, kb.y, fma(q4[0].z, kb.z, q4[0].w * kb.w)));

            float a_acc = (odd ? pb : pa) + simd_shuffle_xor(odd ? pa : pb, 1u);
            a_acc = a_acc + simd_shuffle_xor(a_acc, 2u);
            a_acc = a_acc + simd_shuffle_xor(a_acc, 4u);
            a_acc = a_acc + simd_shuffle_xor(a_acc, 8u);
            a_acc = a_acc + simd_shuffle_xor(a_acc, 16u);
            if (tp_lane == tp) {
              my_s = a_acc;
            }
          }

          if (tile_has_rel && lane < 8u) {
#ifdef IK_TREE
            const uint pr_me = pos0_u + (lane_is_tree ? depths[r_base] : r_base);
#else
            const uint pr_me = pos0_u + r_base;
#endif
            const uint dist = pr_me - (base + lane);
            if (dist < rel_len_u) {
              const size_t qr_g = size_t(row_off_u + r_base) * hq_u + h;
              my_s = my_s + ik_dsimd_rel_bias<DR>(r + qr_g * uint(DR), rel_tile, dist - d_min);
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
            const vec<StoreT, 4> vva = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_a);
            const vec<StoreT, 4> vvb = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb_b);
            const float4 va = float4(float(vva.x), float(vva.y), float(vva.z), float(vva.w));
            const float4 vb = float4(float(vvb.x), float(vvb.y), float(vvb.z), float(vvb.w));

            o4[0] = fma(simd_broadcast(pj_l, t0 + 1u), vb, fma(simd_broadcast(pj_l, t0), va, o4[0]));
          }
        }
      } else {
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
#ifdef IK_TREE
            const uint pr = pos0_u + (lane_is_tree ? depths[r_i] : r_i);
#else
            const uint pr = pos0_u + r_i;
#endif
            const uint ar = max(max(ik_dsimd_lo(pr, window_u), key_start_u), ca);
            const uint br = min(pr, cb);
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
            const vec<StoreT, 4> kv = *(const threadgroup vec<StoreT, 4>*)(k_tile[buf] + kb);
            const float4 k4 = float4(float(kv.x), float(kv.y), float(kv.z), float(kv.w));
            #pragma unroll
            for (uint rr = 0u; rr < uint(RT_SG); ++rr) {
              if (act[rr] && t >= t0_r[rr] && t < t1_r[rr]) {
                const float p_dot = fma(q4[rr].x, k4.x, fma(q4[rr].y, k4.y, fma(q4[rr].z, k4.z, q4[rr].w * k4.w)));
                float sj = ik_dsimd_sum32(p_dot);
                if (tile_has_rel) {
                  const uint dist = pr_r[rr] - (base + t);
                  if (dist < rel_len_u) {
                    const size_t qr_g = size_t(row_off_u + r_base + rr) * hq_u + h;
                    sj = sj + ik_dsimd_rel_bias<DR>(r + qr_g * uint(DR), rel_tile, dist - d_min);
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
            const vec<StoreT, 4> vv = *(const threadgroup vec<StoreT, 4>*)(v_tile[buf] + vb);
            const float4 v4 = float4(float(vv.x), float(vv.y), float(vv.z), float(vv.w));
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
    if constexpr (SINGLE) {
      const size_t qr_g = size_t(row_off_u + r_base + rr) * hq_u + h;
      ik_dsimd_sink(m_r[rr], l_r[rr], o4[rr], float(sink[qr_g]));
      float4 ov = o4[rr] / l_r[rr];
      if constexpr (HAS_G) {
        const size_t go = qr_g * 128u + d0;
        const float4 gv = float4(float(gate[go + 0u]), float(gate[go + 1u]),
                                 float(gate[go + 2u]), float(gate[go + 3u]));
        ov = ov * (1.0f / (1.0f + metal::exp(-gv)));
      }
      const size_t oo = qr_g * 128u + d0;
      part[oo + 0u] = static_cast<OutT>(ov.x);
      part[oo + 1u] = static_cast<OutT>(ov.y);
      part[oo + 2u] = static_cast<OutT>(ov.z);
      part[oo + 3u] = static_cast<OutT>(ov.w);
    } else {
      const size_t qr_l = size_t(r_base + rr) * hq_u + h;
      const size_t pb = (size_t(part_entry_off) + qr_l * size_t(nch_u) + size_t(y)) * 130u;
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
#endif
