// attn_nax_v2_part: written for hivengine. Decode / tree-verify NAX v2 chunk partial kernel
// (1..=16 rows, 1 chunk per tg.y, up to 3 query heads per TG sharing 8 KiB kv_rel union).
// - Uses ROWS_T = 8 for rows <= 8 (plain decode + 8-node DFlash2 verify -> 14.3 KiB smem = 2 TGs/core!)
//   and ROWS_T = 16 for rows = 9..=16 (batched pair / 16-node tree verify).
// - Single DRAM read per K/V tile: splits F32/Q8 into hi (in 8 KiB smem) + lo (in thread registers)
//   using 2x32-key QK (K=128) and 2x64-dim PV (K=64) matmul2d halves.
// - Preloads Q into registers for ROWS_T == 8 (0 DRAM reads of Q in key loop) and stages coalesced
//   relp[d_cnt][16] inside the idle 8 KiB kv_rel union during softmax.
// - Exact 0-ULP bit-identical to attn_nax_v2_prefill across 1..=16 decode rows, trees, and prefill!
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

#ifdef IK_TREE
const uint p_min = uint(pos0);
const uint p_max = uint(pos0) + uint(max_depth);
#else
const uint p_min = uint(pos0) + r_base;
const uint p_max = uint(pos0) + r_end;
#endif
const uint lo_min = ik_nax2_lo(p_min, uint(window));
const uint c = uint(c0) + y;
const uint ca = c * uint(CHUNK);
const uint cb = ca + uint(CHUNK) - 1u;
const uint ta = max(lo_min, ca);
const uint tb = min(p_max, cb);

// Shared 8 KiB KV / rel_tile union + per-SG union (2 KiB for ROWS_T=8, 4 KiB for ROWS_T=16)
union KvRel {
  KVT_P kv[4096u];       // 32x128 (QK half) or 64x64 (PV half) = 8 KiB
  float rel[128u * 16u]; // transposed relp[d_off][16] = 8 KiB
};
threadgroup KvRel kv_rel;

union SgBuf {
  half q[uint(ROWS_T) * 128u];
  float s[uint(ROWS_T) * 64u];
  struct {
    half hi[uint(ROWS_T) * 64u];
    half lo[uint(ROWS_T) * 64u];
  } p;
};
threadgroup SgBuf sg_buf[G_TG];
threadgroup float m_ch[uint(G_TG) * uint(ROWS_T)];
threadgroup float l_ch[uint(G_TG) * uint(ROWS_T)];
threadgroup float al_row[uint(G_TG) * uint(ROWS_T)];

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
#ifdef IK_TREE
const uint p_pos = uint(pos0) + (live ? depths[row] : 0u);
#else
const uint p_pos = uint(pos0) + (live ? row : r_base);
#endif
const uint lo_pos = ik_nax2_lo(p_pos, uint(window));
const uint a_row = max(lo_pos, ca);
const uint b_row = min(p_pos, cb);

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

    // Helper: write Q_hi (full ROWS_T rows, clearing any P_hi/P_lo leftovers) into sg_buf[sg].q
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
            const size_t ro = (size_t((key_pos - uint(origin)) % uint(cap)) * HKV + kvh) * 128u + d4;
#ifdef IK_Q8
            const float4 kf = float4(
                float(as_type<char>(ks[ro + 0u])) * ksc[(ro + 0u) / size_t(QG)],
                float(as_type<char>(ks[ro + 1u])) * ksc[(ro + 1u) / size_t(QG)],
                float(as_type<char>(ks[ro + 2u])) * ksc[(ro + 2u) / size_t(QG)],
                float(as_type<char>(ks[ro + 3u])) * ksc[(ro + 3u) / size_t(QG)]);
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
          vec<bfloat, 4> kb = vec<bfloat, 4>(bfloat(0.0f));
          if (valid_key) {
            const size_t ro = (size_t((key_pos - uint(origin)) % uint(cap)) * HKV + kvh) * 128u + d4;
#ifndef IK_Q8
            const vec<StoreT, 4> kv = *(const device vec<StoreT, 4>*)(ks + ro);
            kb = vec<bfloat, 4>(bfloat(kv.x), bfloat(kv.y), bfloat(kv.z), bfloat(kv.w));
#endif
          }
          *(threadgroup vec<bfloat, 4>*)(kv_rel.kv + j_loc * 128u + d4) = kb;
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
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Store scores to sg_buf[sg].s + cooperatively stage transposed relp into idle kv_rel.rel
    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    const bool tile_has_rel = (d_min < uint(rel_len));
    const uint d_max = tile_has_rel ? min(p_max - base, uint(rel_len) - 1u) : 0u;
    const uint d_cnt = (tile_has_rel && d_max >= d_min) ? (d_max - d_min + 1u) : 0u;
    const bool use_rel_sm = (d_cnt > 0u) && (d_cnt <= 128u);
    if (use_rel_sm) {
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
    }
    s_cc0.store(S_tg0);
    if (has_h1) {
      s_cc1.store(S_tg1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax with exact 4-quarter sum matching attn_nax_v2_prefill
    if constexpr (ROWS_T == 8) {
      float loc[16];
      const uint k_start = sub * 16u;
      const uint s_base = (sub < 2u) ? (rm * 32u + k_start) : (uint(ROWS_T) * 32u + rm * 32u + (k_start - 32u));
      float mx = -INFINITY;
      #pragma unroll
      for (uint ki = 0u; ki < 16u; ++ki) {
        const uint kj = k_start + ki;
        const uint kp = base + kj;
        float sv = -INFINITY;
        if (cur_live && kp >= a_row && kp <= b_row) {
          sv = sg_buf[sg].s[s_base + ki];
          if (tile_has_rel) {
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
      mx = max(mx, simd_shuffle_xor(mx, 1u));
      mx = max(mx, simd_shuffle_xor(mx, 2u));
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const float old_m = m_ch[sg * uint(ROWS_T) + rm];
      const float new_m = max(old_m, mx);
      const float al = (mx > old_m) ? metal::exp(old_m - mx) : 1.0f;
      float q_sum = 0.0f;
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
      // Exact (q0 + q1) + (q2 + q3) binary tree matching prefill!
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
      #pragma unroll
      for (uint ki = 0u; ki < 32u; ++ki) {
        const uint kj = k_start + ki;
        const uint kp = base + kj;
        float sv = -INFINITY;
        if (cur_live && kp >= a_row && kp <= b_row) {
          sv = sg_buf[sg].s[s_base + ki];
          if (tile_has_rel) {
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
      mx = max(mx, simd_shuffle_xor(mx, 1u));
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const float old_m = m_ch[sg * uint(ROWS_T) + rm];
      const float new_m = max(old_m, mx);
      const float al = (mx > old_m) ? metal::exp(old_m - mx) : 1.0f;
      float q_a = 0.0f;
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
      float q_b = 0.0f;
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
      float sum = (q_a + q_b);
      sum = sum + simd_shuffle_xor(sum, 1u);
      if (sub == 0u) {
        m_ch[sg * uint(ROWS_T) + rm] = new_m;
        l_ch[sg * uint(ROWS_T) + rm] = l_ch[sg * uint(ROWS_T) + rm] * al + sum;
        al_row[sg * uint(ROWS_T) + rm] = al;
      }
    }
    // Wait until every SG finishes reading kv_rel.rel and writing al_row/P_hi/P_lo
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Rescale o_lo / o_hi and run PV in two 64-dim halves (K=64 exact), single DRAM read of vs!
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
            const size_t ro = (size_t((key_pos - uint(origin)) % uint(cap)) * HKV + kvh) * 128u + d_base + d4;
#ifdef IK_Q8
            const float4 vf = float4(
                float(as_type<char>(vs[ro + 0u])) * vsc[(ro + 0u) / size_t(QG)],
                float(as_type<char>(vs[ro + 1u])) * vsc[(ro + 1u) / size_t(QG)],
                float(as_type<char>(vs[ro + 2u])) * vsc[(ro + 2u) / size_t(QG)],
                float(as_type<char>(vs[ro + 3u])) * vsc[(ro + 3u) / size_t(QG)]);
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
          vec<bfloat, 4> vb = vec<bfloat, 4>(bfloat(0.0f));
          if (valid_key) {
            const size_t ro = (size_t((key_pos - uint(origin)) % uint(cap)) * HKV + kvh) * 128u + d_base + d4;
#ifndef IK_Q8
            const vec<StoreT, 4> vv = *(const device vec<StoreT, 4>*)(vs + ro);
            vb = vec<bfloat, 4>(bfloat(vv.x), bfloat(vv.y), bfloat(vv.z), bfloat(vv.w));
#endif
          }
          *(threadgroup vec<bfloat, 4>*)(kv_rel.kv + j * 64u + d4) = vb;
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
