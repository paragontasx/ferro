// attn_nax_v2_prefill: written for hivengine. Cooperative Apple M5 NAX FlashAttention prefill
// over pre-packed Q [1 or 2][hq][rows_pad][128] (half) and slab-packed K/V:
// - IK_PREFILL_Q8_INT8 (Q8 QG=128): raw int8_t K/V + FP32 ksc_pack/vsc_pack (2 MMAs when !Q_SPLIT,
//   4 MMAs when Q_SPLIT, per-row exact power-of-2 V-scale factorization via ik_nax2_pow2_scale)
// - SPLIT_KV = true  (F32 / Q8 QG!=128): K/V are 2 half planes (3-4 MMAs per tile)
// - SPLIT_KV = false (BF16 / F16 store): K/V are 1 native plane (2 MMAs when !Q_SPLIT)
//
// Slab-fused online softmax: accumulates `(m_slab, l_slab, o_slab)` in registers across the entire
// absolute-aligned slab (zero per-256-key DRAM `out` R+W folds), skips `o_ch` rescaling when no row
// updated its max (`any_rescale == 0`), uses native `metal::exp2`, and fuses the final slab fold +
// sink + normalization + sigmoid(gate) into a single write pass. Preserves strict 0-ULP chunk-split
// invariance across arbitrary prefill chunk sizes.
//
// Templates: TM (32 or 64), TN (64 or 128), NSG (4 or 8), Q_SPLIT (bool),
//            [SPLIT_KV (bool), KVT_P (half or bfloat) when !IK_PREFILL_Q8_INT8],
//            DR (1..=16), RT (r elem), PT (relp elem), GT (gate elem), HAS_G (bool),
//            SLAB_FIRST (bool), SLAB_LAST (bool)

constexpr uint NT = uint(NSG) * 32u;
constexpr uint TPR = NT / uint(TM);        // threads per query row (2, 4, or 8)
constexpr uint KPT = uint(TN) / TPR;       // keys per thread in TN-key tile (16 or 32)
constexpr float LOG2E = 1.4426950408889634f;

const uint tile = threadgroup_position_in_grid.x;
const uint h = threadgroup_position_in_grid.y;
const uint kvh = h / (uint(hq) / uint(hkv));
const uint tid = thread_position_in_threadgroup.x;
const uint r0 = tile * uint(TM);
if (r0 >= uint(rows)) {
  return;
}
const uint r1 = min(r0 + uint(TM), uint(rows)) - 1u;
const uint p_min = uint(pos0) + r0;
const uint p_max = uint(pos0) + r1;
const uint lo_min = ik_nax2_lo(p_min, uint(window));
const uint lo_max = ik_nax2_lo(p_max, uint(window));

union ScoreProb {
  float s[uint(TM) * uint(TN)];
  struct {
    half hi[uint(TM) * uint(TN)];
    half lo[uint(TM) * uint(TN)];
  } p;
};
threadgroup ScoreProb sp;
threadgroup float m_ch[uint(TM)];
threadgroup float l_ch[uint(TM)];
threadgroup float al_row[uint(TM)];
threadgroup float be_row[uint(TM)];
#ifdef IK_PREFILL_Q8_INT8
threadgroup float o_sc_row[uint(TM)];
threadgroup float inv_sc_row[uint(TM)];
threadgroup float ksc_tile[uint(TN)];
threadgroup float vsc_tile[uint(TN)];
#endif
threadgroup uint any_rescale;

#ifdef IK_PREFILL_Q8_INT8
using TQA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TKB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
#else
// Static extents<128, dynamic_extent> + static slice<128, TM/TN> gives +21% on half KV on M5 Max;
// NEVER apply static extents to int8_t KV (4.5x Metal 4.1 compiler cliff).
constexpr bool IK_STATIC_F16_KV = metal::is_same_v<KVT_P, half>;
using TQA = typename metal::conditional<
    IK_STATIC_F16_KV,
    tensor<device half, extents<int32_t, 128, dynamic_extent>, tensor_inline>,
    tensor<device half, dextents<int32_t, 2>, tensor_inline>>::type;
using TKB = typename metal::conditional<
    IK_STATIC_F16_KV,
    tensor<device KVT_P, extents<int32_t, 128, dynamic_extent>, tensor_inline>,
    tensor<device KVT_P, dextents<int32_t, 2>, tensor_inline>>::type;
#endif
using TPA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TSA = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_qk = matmul2d_descriptor(
    TM, TN, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
constexpr auto desc_pv = matmul2d_descriptor(
    TM, 128, TN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

const size_t q_plane = size_t(hq) * size_t(rows_pad) * 128u;
const size_t q_head_off = size_t(h) * size_t(rows_pad) * 128u;

TPA P_hi(sp.p.hi, dextents<int32_t, 2>(TN, TM));
TPA P_lo(sp.p.lo, dextents<int32_t, 2>(TN, TM));
TSA S_tg(sp.s, dextents<int32_t, 2>(TN, TM));

auto s_cc = op_qk.template get_destination_cooperative_tensor<TQA, TKB, float>();
auto o_ch = op_pv.template get_destination_cooperative_tensor<TPA, TKB, float>();

if (tid < uint(TM)) {
  m_ch[tid] = -INFINITY;
  l_ch[tid] = 0.0f;
#ifdef IK_PREFILL_Q8_INT8
  o_sc_row[tid] = 0.0f;
  inv_sc_row[tid] = 0.0f;
#endif
}
#pragma unroll
for (uint16_t i = 0; i < o_ch.get_capacity(); ++i) {
  o_ch[i] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint rm = tid / TPR;
const uint sub = tid % TPR;
const uint row = r0 + rm;
const bool live = row < uint(rows);
const uint p_pos = uint(pos0) + (live ? row : r0);
const uint lo_pos = ik_nax2_lo(p_pos, uint(window));
const uint k_start = sub * KPT;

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

#ifndef IK_PREFILL_Q8_INT8
const size_t kv_plane = size_t(hkv) * size_t(n_pad) * 128u;
#endif
const size_t kv_head_off = size_t(kvh) * size_t(n_pad) * 128u;

const uint ta = max(lo_min, uint(slab_ta));
const uint tb = min(p_max, uint(slab_tb));
const bool tile_full_rows = (r0 + uint(TM) <= uint(rows));

if (ta <= tb) {
  const uint base0 = (ta / uint(TN)) * uint(TN);
  const uint a_row = max(lo_pos, uint(slab_ta));
  const uint b_row = min(p_pos, uint(slab_tb));

  for (uint base = base0; base <= tb; base += uint(TN)) {
    const uint n = min(uint(TN), tb - base + 1u);
    const int k_off = int(base - uint(k0));
#ifdef IK_PREFILL_Q8_INT8
    if (tid < uint(TN)) {
      const size_t sc_off = size_t(kvh) * size_t(n_pad) + size_t(k_off) + tid;
      ksc_tile[tid] = ksc_pack[sc_off];
      vsc_tile[tid] = vsc_pack[sc_off];
    }
#endif

    // 1. QK = Q * K^T (TM x TN x 128)
    #pragma unroll
    for (uint16_t i = 0; i < s_cc.get_capacity(); ++i) {
      s_cc[i] = 0.0f;
    }
    {
#ifdef IK_PREFILL_Q8_INT8
      TQA Qh(const_cast<device half*>(q_pack) + q_head_off, dextents<int32_t, 2>(128, int(rows_pad)));
      TKB Kh(reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(k_pack)) + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
      auto mQh = Qh.slice(0, int(r0));
      auto mKh = Kh.slice(0, k_off);
      op_qk.run(mQh, mKh, s_cc);
      if constexpr (Q_SPLIT) {
        TQA Ql(const_cast<device half*>(q_pack) + q_plane + q_head_off, dextents<int32_t, 2>(128, int(rows_pad)));
        auto mQl = Ql.slice(0, int(r0));
        op_qk.run(mQl, mKh, s_cc);
      }
#else
      if constexpr (IK_STATIC_F16_KV) {
        TQA Qh(const_cast<device half*>(q_pack) + q_head_off, extents<int32_t, 128, dynamic_extent>(int(rows_pad)));
        TKB Kh(const_cast<device KVT_P*>(k_pack) + kv_head_off, extents<int32_t, 128, dynamic_extent>(int(n_pad)));
        auto mQh = Qh.template slice<128, TM>(0, int(r0));
        auto mKh = Kh.template slice<128, TN>(0, k_off);
        op_qk.run(mQh, mKh, s_cc);
        if constexpr (Q_SPLIT) {
          TQA Ql(const_cast<device half*>(q_pack) + q_plane + q_head_off, extents<int32_t, 128, dynamic_extent>(int(rows_pad)));
          auto mQl = Ql.template slice<128, TM>(0, int(r0));
          op_qk.run(mQl, mKh, s_cc);
        }
        if constexpr (SPLIT_KV) {
          TKB Kl(const_cast<device KVT_P*>(k_pack) + kv_plane + kv_head_off, extents<int32_t, 128, dynamic_extent>(int(n_pad)));
          auto mKl = Kl.template slice<128, TN>(0, k_off);
          op_qk.run(mQh, mKl, s_cc);
        }
      } else {
        TQA Qh(const_cast<device half*>(q_pack) + q_head_off, dextents<int32_t, 2>(128, int(rows_pad)));
        TKB Kh(const_cast<device KVT_P*>(k_pack) + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
        auto mQh = Qh.slice(0, int(r0));
        auto mKh = Kh.slice(0, k_off);
        op_qk.run(mQh, mKh, s_cc);
        if constexpr (Q_SPLIT) {
          TQA Ql(const_cast<device half*>(q_pack) + q_plane + q_head_off, dextents<int32_t, 2>(128, int(rows_pad)));
          auto mQl = Ql.slice(0, int(r0));
          op_qk.run(mQl, mKh, s_cc);
        }
        if constexpr (SPLIT_KV) {
          TKB Kl(const_cast<device KVT_P*>(k_pack) + kv_plane + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
          auto mKl = Kl.slice(0, k_off);
          op_qk.run(mQh, mKl, s_cc);
        }
      }
#endif
    }
    if (tid == 0u) {
      any_rescale = 0u;
    }
    s_cc.store(S_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Relative bias + online softmax over TN keys
    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    const bool tile_has_rel = (d_min < uint(rel_len));
    const bool fast_interior =
        tile_full_rows && !tile_has_rel && (base >= lo_max) && (base >= uint(slab_ta))
        && (base + uint(TN) - 1u <= p_min) && (base + uint(TN) - 1u <= uint(slab_tb));

    float loc[KPT];
    float mx = -INFINITY;
    const uint s_base = rm * uint(TN) + k_start;
    if (fast_interior) {
      #pragma unroll
      for (uint ki = 0u; ki < KPT; ++ki) {
#ifdef IK_PREFILL_Q8_INT8
        const float sv = sp.s[s_base + ki] * ksc_tile[k_start + ki];
#else
        const float sv = sp.s[s_base + ki];
#endif
        loc[ki] = sv;
        mx = max(mx, sv);
      }
    } else {
      #pragma unroll
      for (uint ki = 0u; ki < KPT; ++ki) {
        const uint kj = k_start + ki;
        const uint kp = base + kj;
        float sv = -INFINITY;
        if (live && kp >= a_row && kp <= b_row) {
#ifdef IK_PREFILL_Q8_INT8
          sv = sp.s[s_base + ki] * ksc_tile[kj];
#else
          sv = sp.s[s_base + ki];
#endif
          if (tile_has_rel) {
            const uint dist = p_pos - kp;
            if (dist < uint(rel_len)) {
              const device PT* rp = relp_t + size_t(dist) * 16u;
              const vec<PT, 4> a0 = *(const device vec<PT, 4>*)(rp + 0u);
              const vec<PT, 4> a1 = *(const device vec<PT, 4>*)(rp + 4u);
              const vec<PT, 4> a2 = *(const device vec<PT, 4>*)(rp + 8u);
              const vec<PT, 4> a3 = *(const device vec<PT, 4>*)(rp + 12u);
              const float4 p0v = float4(float(a0.x), float(a0.y), float(a0.z), float(a0.w));
              const float4 p1v = float4(float(a1.x), float(a1.y), float(a1.z), float(a1.w));
              const float4 p2v = float4(float(a2.x), float(a2.y), float(a2.z), float(a2.w));
              const float4 p3v = float4(float(a3.x), float(a3.y), float(a3.z), float(a3.w));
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
    if constexpr (TPR >= 4) {
      mx = max(mx, simd_shuffle_xor(mx, 2u));
    }
    if constexpr (TPR >= 8) {
      mx = max(mx, simd_shuffle_xor(mx, 4u));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float old_m = m_ch[rm];
    const float new_m = max(old_m, mx);
    const float al = (mx > old_m) ? ((old_m == -INFINITY) ? 0.0f : metal::exp2((old_m - mx) * LOG2E)) : 1.0f;
#ifdef IK_PREFILL_Q8_INT8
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
    if constexpr (TPR >= 4) {
      q_sum = q_sum + simd_shuffle_xor(q_sum, 2u);
    }
    if constexpr (TPR >= 8) {
      q_sum = q_sum + simd_shuffle_xor(q_sum, 4u);
    }
    v_eff = max(v_eff, simd_shuffle_xor(v_eff, 1u));
    if constexpr (TPR >= 4) {
      v_eff = max(v_eff, simd_shuffle_xor(v_eff, 2u));
    }
    if constexpr (TPR >= 8) {
      v_eff = max(v_eff, simd_shuffle_xor(v_eff, 4u));
    }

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
      const float ws = loc[ki] * inv_sc;
      const half ph = half(ws);
      sp.p.hi[s_base + ki] = ph;
      if constexpr (Q_SPLIT) {
        const float phf = float(ph);
        const half pl = half(metal::select(ws - phf, 0.0f, !metal::isfinite(phf)));
        sp.p.lo[s_base + ki] = pl;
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
#else
    float sum = 0.0f;
    if (fast_interior) {
      #pragma unroll
      for (uint ki = 0u; ki < KPT; ++ki) {
        const float pv = metal::exp2((loc[ki] - new_m) * LOG2E);
        sum += pv;
        const half ph = half(pv);
        sp.p.hi[s_base + ki] = ph;
        if constexpr (Q_SPLIT) {
          const half pl = half(pv - float(ph));
          sp.p.lo[s_base + ki] = pl;
        }
      }
    } else {
      #pragma unroll
      for (uint ki = 0u; ki < KPT; ++ki) {
        const float sv = loc[ki];
        const float pv = (sv != -INFINITY) ? metal::exp2((sv - new_m) * LOG2E) : 0.0f;
        sum += pv;
        const half ph = half(pv);
        sp.p.hi[s_base + ki] = ph;
        if constexpr (Q_SPLIT) {
          const half pl = half(pv - float(ph));
          sp.p.lo[s_base + ki] = pl;
        }
      }
    }
    sum = sum + simd_shuffle_xor(sum, 1u);
    if constexpr (TPR >= 4) {
      sum = sum + simd_shuffle_xor(sum, 2u);
    }
    if constexpr (TPR >= 8) {
      sum = sum + simd_shuffle_xor(sum, 4u);
    }
    if (sub == 0u) {
      m_ch[rm] = new_m;
      l_ch[rm] = l_ch[rm] * al + sum;
      al_row[rm] = al;
      if (al != 1.0f && old_m != -INFINITY) {
        any_rescale = 1u;
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Rescale o_ch ONLY when at least one row updated its max (skips ~95% of tiles at depth!)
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
    {
#ifdef IK_PREFILL_Q8_INT8
      TKB Vh(reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(v_pack)) + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
      auto mVh = Vh.slice(0, k_off);
      op_pv.run(P_hi, mVh, o_ch);
      if constexpr (Q_SPLIT) {
        op_pv.run(P_lo, mVh, o_ch);
      }
#else
      if constexpr (IK_STATIC_F16_KV) {
        TKB Vh(const_cast<device KVT_P*>(v_pack) + kv_head_off, extents<int32_t, 128, dynamic_extent>(int(n_pad)));
        auto mVh = Vh.template slice<128, TN>(0, k_off);
        op_pv.run(P_hi, mVh, o_ch);
        if constexpr (Q_SPLIT) {
          op_pv.run(P_lo, mVh, o_ch);
        }
        if constexpr (SPLIT_KV) {
          TKB Vl(const_cast<device KVT_P*>(v_pack) + kv_plane + kv_head_off, extents<int32_t, 128, dynamic_extent>(int(n_pad)));
          auto mVl = Vl.template slice<128, TN>(0, k_off);
          op_pv.run(P_hi, mVl, o_ch);
        }
      } else {
        TKB Vh(const_cast<device KVT_P*>(v_pack) + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
        auto mVh = Vh.slice(0, k_off);
        op_pv.run(P_hi, mVh, o_ch);
        if constexpr (Q_SPLIT) {
          op_pv.run(P_lo, mVh, o_ch);
        }
        if constexpr (SPLIT_KV) {
          TKB Vl(const_cast<device KVT_P*>(v_pack) + kv_plane + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
          auto mVl = Vl.slice(0, k_off);
          op_pv.run(P_hi, mVl, o_ch);
        }
      }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 4. Final slab fold / output epilogue (executed ONCE per slab!).
if constexpr (SLAB_FIRST && SLAB_LAST) {
  if (tid < uint(TM)) {
    const uint row_i = r0 + tid;
    if (row_i < uint(rows)) {
      const size_t qr = size_t(row_i) * uint(hq) + h;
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
      const float inv_l = 1.0f / lg;
      be_row[tid] = al * inv_l;
    } else {
      be_row[tid] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint16_t i = 0; i < o_ch.get_capacity(); ++i) {
    if (o_ch.is_valid_element(i)) {
      const auto idx = o_ch.get_multidimensional_index(i);
      const uint col = uint(idx[0]);
      const uint r_i = uint(idx[1]);
      const uint row_o = r0 + r_i;
      if (row_o < uint(rows)) {
        const size_t off = (size_t(row_o) * uint(hq) + h) * 128u + col;
        const float be = be_row[r_i];
#ifdef IK_PREFILL_Q8_INT8
        const float o_val = o_ch[i] * o_sc_row[r_i];
#else
        const float o_val = o_ch[i];
#endif
        float val = 0.0f;
        if (be != 0.0f) {
          val = fma(o_val, be, val);
        }
        if constexpr (HAS_G) {
          val = val * (1.0f / (1.0f + metal::exp(-float(gate[off]))));
        }
        out[off] = val;
      }
    }
  }
} else if constexpr (SLAB_FIRST) {
  if (tid < uint(TM)) {
    const uint row_i = r0 + tid;
    if (row_i < uint(rows)) {
      const size_t qr = size_t(row_i) * uint(hq) + h;
      m_buf[qr] = m_ch[tid];
      l_buf[qr] = l_ch[tid];
    }
  }
  #pragma unroll
  for (uint16_t i = 0; i < o_ch.get_capacity(); ++i) {
    if (o_ch.is_valid_element(i)) {
      const auto idx = o_ch.get_multidimensional_index(i);
      const uint col = uint(idx[0]);
      const uint r_i = uint(idx[1]);
      const uint row_o = r0 + r_i;
      if (row_o < uint(rows)) {
        const size_t off = (size_t(row_o) * uint(hq) + h) * 128u + col;
#ifdef IK_PREFILL_Q8_INT8
        out[off] = o_ch[i] * o_sc_row[r_i];
#else
        out[off] = o_ch[i];
#endif
      }
    }
  }
} else {
  if (tid < uint(TM)) {
    const uint row_i = r0 + tid;
    if (row_i < uint(rows)) {
      const size_t qr = size_t(row_i) * uint(hq) + h;
      float mg = m_buf[qr];
      float lg = l_buf[qr];
      const float mc = m_ch[tid];
      const float lc = l_ch[tid];
      float al = 1.0f;
      float be = 0.0f;
      if (lc != 0.0f) {
        if (mc > mg) {
          al = (mg == -INFINITY) ? 0.0f : metal::exp2((mg - mc) * LOG2E);
          lg = lg * al;
          mg = mc;
        }
        be = metal::exp2((mc - mg) * LOG2E);
        lg = fma(lc, be, lg);
      }
      if constexpr (SLAB_LAST) {
        const float s = float(sink[qr]);
        if (s > mg) {
          const float sal = (mg == -INFINITY) ? 0.0f : metal::exp2((mg - s) * LOG2E);
          al = al * sal;
          be = be * sal;
          lg = lg * sal;
          mg = s;
        }
        lg = lg + metal::exp2((s - mg) * LOG2E);
        const float inv_l = 1.0f / lg;
        al_row[tid] = al * inv_l;
        be_row[tid] = be * inv_l;
      } else {
        m_buf[qr] = mg;
        l_buf[qr] = lg;
        al_row[tid] = al;
        be_row[tid] = be;
      }
    } else {
      al_row[tid] = 0.0f;
      be_row[tid] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint16_t i = 0; i < o_ch.get_capacity(); ++i) {
    if (o_ch.is_valid_element(i)) {
      const auto idx = o_ch.get_multidimensional_index(i);
      const uint col = uint(idx[0]);
      const uint r_i = uint(idx[1]);
      const uint row_o = r0 + r_i;
      if (row_o < uint(rows)) {
        const size_t off = (size_t(row_o) * uint(hq) + h) * 128u + col;
        const float al = al_row[r_i];
        const float be = be_row[r_i];
#ifdef IK_PREFILL_Q8_INT8
        const float o_val = o_ch[i] * o_sc_row[r_i];
#else
        const float o_val = o_ch[i];
#endif
        float val = (al == 0.0f) ? 0.0f : ((al != 1.0f) ? fma(out[off], al, 0.0f) : out[off]);
        if (be != 0.0f) {
          val = fma(o_val, be, val);
        }
        if constexpr (SLAB_LAST && HAS_G) {
          val = val * (1.0f / (1.0f + metal::exp(-float(gate[off]))));
        }
        out[off] = val;
      }
    }
  }
}
