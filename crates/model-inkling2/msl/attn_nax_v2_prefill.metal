// attn_nax_v2_prefill: written for hivengine. Cooperative 4-simdgroup (TM=32, TN=64) Apple M5 NAX
// FlashAttention over pre-packed Q [2][hq][rows_pad][128] (half) and slab-packed K/V:
// - SPLIT_KV = true  (F32 store): K/V are 2 half planes (3 MMAs per 32x64x128 / 32x128x64 tile, ~2e-7 rel_rms)
// - SPLIT_KV = false (BF16 store): K/V are 1 bfloat plane (2 mixed half x bfloat MMAs per tile)
// Uses 8 KiB union smem (ScoreProb), exact CHUNK folding (128 sliding / 256 full), 4-quarter binary tree
// softmax sum, and transposed F32 relp_t [rel_len][16] -> 0-ULP bit-identical to attn_nax_v2_part (decode).
//
// Templates: SPLIT_KV (bool), KVT_P (half or bfloat), CHUNK (128 or 256), DR (1..=16),
//            RT (r elem), OutT (output elem), HAS_G (bool), SLAB_FIRST (bool), SLAB_LAST (bool)

const uint tile = threadgroup_position_in_grid.x;
const uint h = threadgroup_position_in_grid.y;
const uint kvh = h / (uint(hq) / uint(hkv));
const uint tid = thread_position_in_threadgroup.x;
const uint r0 = tile * 32u;
if (r0 >= uint(rows)) {
  return;
}
const uint r1 = min(r0 + 32u, uint(rows)) - 1u;
const uint p_min = uint(pos0) + r0;
const uint p_max = uint(pos0) + r1;
const uint lo_min = ik_nax2_lo(p_min, uint(window));

union ScoreProb {
  float s[32u * 64u];
  struct {
    half hi[32u * 64u];
    half lo[32u * 64u];
  } p;
};
threadgroup ScoreProb sp;
threadgroup float m_glob[32u];
threadgroup float l_glob[32u];
threadgroup float m_ch[32u];
threadgroup float l_ch[32u];
threadgroup float al_row[32u];

using TQA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TKB = tensor<device KVT_P, dextents<int32_t, 2>, tensor_inline>;
using TPA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TSA = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_qk = matmul2d_descriptor(
    32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
constexpr auto desc_pv = matmul2d_descriptor(
    32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

const size_t q_plane = size_t(hq) * size_t(rows_pad) * 128u;
const size_t q_head_off = size_t(h) * size_t(rows_pad) * 128u;

TPA P_hi(sp.p.hi, dextents<int32_t, 2>(64, 32));
TPA P_lo(sp.p.lo, dextents<int32_t, 2>(64, 32));
TSA S_tg(sp.s, dextents<int32_t, 2>(64, 32));

auto s_cc = op_qk.template get_destination_cooperative_tensor<TQA, TKB, float>();
auto o_ch = op_pv.template get_destination_cooperative_tensor<TPA, TKB, float>();

if constexpr (SLAB_FIRST) {
  if (tid < 32u) {
    m_glob[tid] = -INFINITY;
    l_glob[tid] = 0.0f;
  }
} else {
  if (tid < 32u) {
    const uint row_i = r0 + tid;
    if (row_i < uint(rows)) {
      const size_t qr = size_t(row_i) * uint(hq) + h;
      m_glob[tid] = m_buf[qr];
      l_glob[tid] = l_buf[qr];
    } else {
      m_glob[tid] = -INFINITY;
      l_glob[tid] = 0.0f;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 4 threads per row (128 / 32 = 4), 16 keys per thread (64 / 4 = 16).
const uint rm = tid >> 2u;
const uint sub = tid & 3u;
const uint row = r0 + rm;
const bool live = row < uint(rows);
const uint p_pos = uint(pos0) + (live ? row : r0);
const uint lo_pos = ik_nax2_lo(p_pos, uint(window));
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

const size_t kv_plane = size_t(hkv) * size_t(n_pad) * 128u;
const size_t kv_head_off = size_t(kvh) * size_t(n_pad) * 128u;

const uint c_first = max(lo_min / uint(CHUNK), uint(c_slab_first));
const uint c_last = min(p_max / uint(CHUNK), uint(c_slab_last));
bool has_out = !SLAB_FIRST;

if (c_first <= c_last) {
  for (uint c = c_first; c <= c_last; ++c) {
    const uint ca = c * uint(CHUNK);
    const uint cb = ca + uint(CHUNK) - 1u;
    const uint ta = max(lo_min, ca);
    const uint tb = min(p_max, cb);
    if (ta > tb) {
      continue;
    }

    if (tid < 32u) {
      m_ch[tid] = -INFINITY;
      l_ch[tid] = 0.0f;
    }
    #pragma unroll
    for (uint16_t i = 0; i < o_ch.get_capacity(); ++i) {
      o_ch[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base0 = (ta / 64u) * 64u;
    const uint a_row = max(lo_pos, ca);
    const uint b_row = min(p_pos, cb);
    const uint k_start = sub * 16u;

    for (uint base = base0; base <= tb; base += 64u) {
      const uint n = min(64u, tb - base + 1u);
      const int k_off = int(base - uint(k0));

      // 1. QK = Q * K^T (32 x 64 x 128) — construct tensor descriptors locally to minimize live regs
      #pragma unroll
      for (uint16_t i = 0; i < s_cc.get_capacity(); ++i) {
        s_cc[i] = 0.0f;
      }
      {
        TQA Qh(const_cast<device half*>(q_pack) + q_head_off, dextents<int32_t, 2>(128, int(rows_pad)));
        TQA Ql(const_cast<device half*>(q_pack) + q_plane + q_head_off, dextents<int32_t, 2>(128, int(rows_pad)));
        TKB Kh(const_cast<device KVT_P*>(k_pack) + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
        auto mQh = Qh.slice(0, int(r0));
        auto mQl = Ql.slice(0, int(r0));
        auto mKh = Kh.slice(0, k_off);
        op_qk.run(mQh, mKh, s_cc);
        op_qk.run(mQl, mKh, s_cc);
        if constexpr (SPLIT_KV) {
          TKB Kl(const_cast<device KVT_P*>(k_pack) + kv_plane + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
          auto mKl = Kl.slice(0, k_off);
          op_qk.run(mQh, mKl, s_cc);
        }
      }
      s_cc.store(S_tg);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 2. Relative bias + softmax over 64 keys (exact 4-quarter binary tree sum)
      const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
      const bool tile_has_rel = (d_min < uint(rel_len));
      float loc[16];
      float mx = -INFINITY;
      #pragma unroll
      for (uint ki = 0u; ki < 16u; ++ki) {
        const uint kj = k_start + ki;
        const uint kp = base + kj;
        float sv = -INFINITY;
        if (live && kp >= a_row && kp <= b_row) {
          sv = sp.s[rm * 64u + kj];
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
      mx = max(mx, simd_shuffle_xor(mx, 1u));
      mx = max(mx, simd_shuffle_xor(mx, 2u));

      // Wait for all threads to finish reading sp.s before writing sp.p
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const float old_m = m_ch[rm];
      const float new_m = max(old_m, mx);
      const float al = (mx > old_m) ? metal::exp(old_m - mx) : 1.0f;
      float sum = 0.0f;
      #pragma unroll
      for (uint ki = 0u; ki < 16u; ++ki) {
        const uint kj = k_start + ki;
        const float sv = loc[ki];
        const float pv = (sv != -INFINITY) ? metal::exp(sv - new_m) : 0.0f;
        sum += pv;
        const half ph = half(pv);
        const half pl = half(pv - float(ph));
        sp.p.hi[rm * 64u + kj] = ph;
        sp.p.lo[rm * 64u + kj] = pl;
      }
      sum = sum + simd_shuffle_xor(sum, 1u);
      sum = sum + simd_shuffle_xor(sum, 2u);
      if (sub == 0u) {
        m_ch[rm] = new_m;
        l_ch[rm] = l_ch[rm] * al + sum;
        al_row[rm] = al;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 3. Rescale o_ch and accumulate O += P * V (32 x 128 x 64)
      #pragma unroll
      for (uint16_t i = 0; i < o_ch.get_capacity(); ++i) {
        if (o_ch.is_valid_element(i)) {
          const auto idx = o_ch.get_multidimensional_index(i);
          o_ch[i] = o_ch[i] * al_row[uint(idx[1])];
        }
      }
      {
        TKB Vh(const_cast<device KVT_P*>(v_pack) + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
        auto mVh = Vh.slice(0, k_off);
        op_pv.run(P_hi, mVh, o_ch);
        op_pv.run(P_lo, mVh, o_ch);
        if constexpr (SPLIT_KV) {
          TKB Vl(const_cast<device KVT_P*>(v_pack) + kv_plane + kv_head_off, dextents<int32_t, 2>(128, int(n_pad)));
          auto mVl = Vl.slice(0, k_off);
          op_pv.run(P_hi, mVl, o_ch);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Fold chunk (m_ch, l_ch, o_ch) directly into device `out` (frees 32 regs/thread!)
    // Reuse sp.s[0..63] for (al_row, be_row) so zero extra smem is needed.
    if (tid < 32u) {
      const float mc = m_ch[tid];
      const float lc = l_ch[tid];
      if (lc == 0.0f) {
        al_row[tid] = 1.0f;
        sp.s[tid] = 0.0f;
      } else {
        float mg = m_glob[tid];
        float lg = l_glob[tid];
        float al = 1.0f;
        if (mc > mg) {
          al = metal::exp(mg - mc);
          lg = lg * al;
          mg = mc;
        }
        const float be = metal::exp(mc - mg);
        lg = fma(lc, be, lg);
        m_glob[tid] = mg;
        l_glob[tid] = lg;
        al_row[tid] = al;
        sp.s[tid] = be;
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
          const float be = sp.s[r_i];
          float prev = has_out ? out[off] : 0.0f;
          if (al != 1.0f) {
            prev = prev * al;
          }
          if (be != 0.0f) {
            prev = fma(o_ch[i], be, prev);
          }
          out[off] = prev;
        }
      }
    }
    has_out = true;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if constexpr (SLAB_LAST) {
  if (tid < 32u) {
    const uint row_i = r0 + tid;
    if (row_i < uint(rows)) {
      const size_t qr = size_t(row_i) * uint(hq) + h;
      float mg = m_glob[tid];
      float lg = l_glob[tid];
      const float s = float(sink[qr]);
      float al = 1.0f;
      if (s > mg) {
        al = metal::exp(mg - s);
        lg = lg * al;
        mg = s;
      }
      lg = lg + metal::exp(s - mg);
      al_row[tid] = al;
      l_glob[tid] = lg;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Vectorized float4 final sink + normalize + optional sigmoid(gate) pass over 32 x 128 floats!
  for (uint e = tid; e < 32u * 32u; e += 128u) {
    const uint rm_o = e >> 5u;
    const uint d4 = (e & 31u) * 4u;
    const uint row_o = r0 + rm_o;
    if (row_o < uint(rows)) {
      const size_t qr = size_t(row_o) * uint(hq) + h;
      const size_t off = qr * 128u + d4;
      float4 val = has_out ? *(const device float4*)(out + off) : float4(0.0f);
      const float al = al_row[rm_o];
      if (al != 1.0f) {
        val = val * al;
      }
      val = val / l_glob[rm_o];
      if constexpr (HAS_G) {
        const vec<GT, 4> gv = *(const device vec<GT, 4>*)(gate + off);
        const float4 gf = float4(float(gv.x), float(gv.y), float(gv.z), float(gv.w));
        val = val * (1.0f / (1.0f + metal::exp(-gf)));
      }
      *(device float4*)(out + off) = val;
    }
  }
} else {
  if (tid < 32u) {
    const uint row_i = r0 + tid;
    if (row_i < uint(rows)) {
      const size_t qr = size_t(row_i) * uint(hq) + h;
      m_buf[qr] = m_glob[tid];
      l_buf[qr] = l_glob[tid];
    }
  }
  if (!has_out) {
    for (uint e = tid; e < 32u * 32u; e += 128u) {
      const uint rm_o = e >> 5u;
      const uint d4 = (e & 31u) * 4u;
      const uint row_o = r0 + rm_o;
      if (row_o < uint(rows)) {
        const size_t off = (size_t(row_o) * uint(hq) + h) * 128u + d4;
        *(device float4*)(out + off) = float4(0.0f);
      }
    }
  }
}
