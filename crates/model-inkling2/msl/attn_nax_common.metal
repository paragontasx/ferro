// attn_nax_common: written for hivengine. Shared Apple M5 NAX
// matmul2d(16, 32, 16) relative attention arithmetic for both decode (attn_part_nax, 1..=8 rows padded into M=16)
// and prefill (attn_prefill_nax, 32 rows/TG = 2x16 rows x G heads).
// - Keys walk in ascending position, aligned to CHUNK and 32-key tiles (base0 = (ta / 32) * 32).
// - BF16 store (StoreT = bfloat16_t): K/V are exact bfloat (8.25 KiB smem), 2 MMAs per 16x32x16 block (hi+lo Q, hi+lo P).
// - F32 store (StoreT = float): K/V split into hi+lo bfloat (16.5 KiB smem), 3 MMAs per block (<1e-5 rel_rms vs FP64).
// - Relative bias R*relp (DR <= 16) stages rel_tile[16][65] cooperatively ONLY when d_min < rel_len (skipped on 87-99.6%
// of full-attention keys at 8K-262K ctx). Register-only online softmax via simd_shuffle_xor(1, 8).
// - Every row's arithmetic is independent of other rows, row count, and tiling -> 100% bit-exact EI-D10.
#pragma clang fp contract(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

inline uint ik_nax_attn_lo(uint p, uint window) {
  return (window > 0u && p + 1u > window) ? p + 1u - window : 0u;
}

#ifdef IK_Q8
template <int HD, int DR, int QG, typename QT, typename RT, typename PT, typename KVT>
#else
template <int HD, int DR, typename QT, typename RT, typename PT, typename KVT>
#endif
inline void ik_nax_attn_chunk(uint ta, uint tb, uint p_min, uint p_max, bool r0_ok, bool r1_ok, uint a0, uint b0,
                              uint p0, uint a1, uint b1, uint p1, uint lane, uint tid, uint nt, const device QT* q0_ptr,
                              const device QT* q1_ptr, const device RT* r0_ptr, const device RT* r1_ptr,
                              const device PT* relp, uint rel_len, const device KVT* ks, const device KVT* vs,
#ifdef IK_Q8
                              const device float* ksc, const device float* vsc,
#endif
#ifdef IK_TREE
                              uint pos0_tree, uint row0_idx, uint row1_idx, uint n_paths,
                              const device uint* leaf_masks, const device uint* path_nodes,
                              const device uint* path_max_depth,
#endif
                              uint kvh, uint hkv, uint cap, uint origin, float scale, threadgroup bfloat* smem_hi,
                              threadgroup bfloat* smem_lo, threadgroup float* rel_tile, thread float& m0,
                              thread float& l0, thread float& m1, thread float& l1, thread float* o_out0,
                              thread float* o_out1) {
  constexpr uint TT = 32u;
  constexpr uint STRIDE = uint(HD) + 4u;  // 132 bfloat -> 8-byte aligned, bank-conflict free
  constexpr uint HD4 = uint(HD) / 4u;     // 32
  constexpr uint TOTAL4 = TT * HD4;       // 1024
  constexpr uint KBLOCKS = uint(HD) / 16u;
#ifdef IK_Q8
  constexpr bool SPLIT_KV = true;
#else
  constexpr bool SPLIT_KV = (sizeof(KVT) > 2u);
#endif
  const bool use_rel_tile = (DR <= 16) && ((p_max - p_min) < 32u);

  const short qid = short(lane >> 2u);
  const uint fn = uint(((qid & 2) | short(lane & 1u)) * 4);
  const uint fm = uint((qid & 4) | short((lane >> 1u) & 3u));

  constexpr auto desc_qk =
      matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroup> op_qk;
  constexpr auto desc_pv =
      matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  auto pva_hi = op_pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto pva_lo = op_pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto pvb_hi = op_pv.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto pvb_lo = op_pv.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = op_pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pva_hi)>,
                                                     metal::remove_addrspace_t<decltype(pvb_hi)>, float>();
  auto o1 = op_pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pva_hi)>,
                                                     metal::remove_addrspace_t<decltype(pvb_hi)>, float>();
  auto o2 = op_pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pva_hi)>,
                                                     metal::remove_addrspace_t<decltype(pvb_hi)>, float>();
  auto o3 = op_pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pva_hi)>,
                                                     metal::remove_addrspace_t<decltype(pvb_hi)>, float>();
  for (short i = 0; i < 16; ++i) {
    o0[i] = 0.0f;
    o1[i] = 0.0f;
    o2[i] = 0.0f;
    o3[i] = 0.0f;
  }

  const uint base0 = (ta / TT) * TT;
  for (uint base = base0; base <= tb; base += TT) {
    const uint load0 = ta > base ? (ta - base) : 0u;
    const uint n = min(TT, tb - base + 1u);

#ifdef IK_TREE
    const bool is_boundary = (base + n - 1u) >= pos0_tree;
    const uint np = is_boundary ? n_paths : 1u;
    for (uint pi = 0u; pi < np; ++pi) {
      const uint pmask = is_boundary ? leaf_masks[pi] : 0xffffffffu;
      const bool cur_r0_ok = r0_ok && (((pmask >> row0_idx) & 1u) != 0u);
      const bool cur_r1_ok = r1_ok && (((pmask >> row1_idx) & 1u) != 0u);
      const uint pmd = is_boundary ? path_max_depth[pi] : 0u;
#else
      const bool cur_r0_ok = r0_ok;
      const bool cur_r1_ok = r1_ok;
#endif

    // 1. Cooperatively stage 32 keys of K into smem (zero-padding out-of-range keys).
    for (uint e = tid; e < TOTAL4; e += nt) {
      const uint j = e >> 5u;
      const uint d4 = (e & 31u) * 4u;
      bool valid_key = (j >= load0 && j < n);
      uint key_pos = base + j;
#ifdef IK_TREE
      if (valid_key && is_boundary && key_pos >= pos0_tree) {
        const uint dd = key_pos - pos0_tree;
        if (dd <= pmd) {
          key_pos = pos0_tree + path_nodes[pi * 16u + dd];
        } else {
          valid_key = false;
        }
      }
#endif
      if (valid_key) {
        const size_t row_off = (size_t((key_pos - origin) % cap) * hkv + kvh) * uint(HD) + d4;
#ifdef IK_Q8
        const float4 kf = float4(
            float(as_type<char>(ks[row_off + 0u])) * ksc[(row_off + 0u) / size_t(QG)],
            float(as_type<char>(ks[row_off + 1u])) * ksc[(row_off + 1u) / size_t(QG)],
            float(as_type<char>(ks[row_off + 2u])) * ksc[(row_off + 2u) / size_t(QG)],
            float(as_type<char>(ks[row_off + 3u])) * ksc[(row_off + 3u) / size_t(QG)]);
        const vec<bfloat, 4> khi = vec<bfloat, 4>(kf);
        const vec<bfloat, 4> klo = vec<bfloat, 4>(kf - float4(khi));
        *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) = khi;
        *(threadgroup vec<bfloat, 4>*)(smem_lo + j * STRIDE + d4) = klo;
#else
        if constexpr (SPLIT_KV) {
          const vec<KVT, 4> kv = *(const device vec<KVT, 4>*)(ks + row_off);
          const float4 kf = float4(float(kv.x), float(kv.y), float(kv.z), float(kv.w));
          const vec<bfloat, 4> khi = vec<bfloat, 4>(kf);
          const vec<bfloat, 4> klo = vec<bfloat, 4>(kf - float4(khi));
          *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) = khi;
          *(threadgroup vec<bfloat, 4>*)(smem_lo + j * STRIDE + d4) = klo;
        } else {
          const vec<KVT, 4> kv = *(const device vec<KVT, 4>*)(ks + row_off);
          *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) =
              vec<bfloat, 4>(bfloat(kv.x), bfloat(kv.y), bfloat(kv.z), bfloat(kv.w));
        }
#endif
      } else {
        *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) = vec<bfloat, 4>(bfloat(0.0f));
        if constexpr (SPLIT_KV) {
          *(threadgroup vec<bfloat, 4>*)(smem_lo + j * STRIDE + d4) = vec<bfloat, 4>(bfloat(0.0f));
        }
      }
    }

    // Cooperatively stage rel_tile ONLY when some key in this 32-key tile is within rel_len.
    const uint d_min = (p_min > base + n - 1u) ? (p_min - (base + n - 1u)) : 0u;
    const bool tile_has_rel = (d_min < rel_len);
    if (use_rel_tile && tile_has_rel) {
      const uint d_cnt = min(p_max - base, rel_len - 1u) - d_min + 1u;
      for (uint e = tid; e < uint(DR) * 64u; e += nt) {
        const uint ri = e >> 6u;
        const uint c = e & 63u;
        if (c < d_cnt) {
          rel_tile[ri * 65u + c] = float(relp[size_t(ri) * rel_len + d_min + c]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. S = Q * K^T (16 x 32) on NAX matrix units.
    auto qka_hi = op_qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qka_lo = op_qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qkb_hi = op_qk.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qkb_lo = op_qk.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto s_cc = op_qk.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qka_hi)>,
                                                         metal::remove_addrspace_t<decltype(qkb_hi)>, float>();
    for (short i = 0; i < 16; ++i) s_cc[i] = 0.0f;

    const bool any_row_in_tile =
        (cur_r0_ok && a0 <= base + n - 1u && b0 >= base) || (cur_r1_ok && a1 <= base + n - 1u && b1 >= base);
    const bool sg_active = simd_any(any_row_in_tile);
    if (sg_active) {
      #pragma unroll
      for (uint kb = 0u; kb < KBLOCKS; ++kb) {
        const uint ks_off = kb * 16u;
        float4 q0f = float4(0.0f);
        float4 q1f = float4(0.0f);
        if (cur_r0_ok) {
          const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q0_ptr + ks_off + fn);
          q0f = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;
        }
        if (cur_r1_ok) {
          const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q1_ptr + ks_off + fn);
          q1f = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;
        }
        const vec<bfloat, 4> q0h = vec<bfloat, 4>(q0f);
        const vec<bfloat, 4> q0l = vec<bfloat, 4>(q0f - float4(q0h));
        const vec<bfloat, 4> q1h = vec<bfloat, 4>(q1f);
        const vec<bfloat, 4> q1l = vec<bfloat, 4>(q1f - float4(q1h));

        const vec<bfloat, 4> kha = *(const threadgroup vec<bfloat, 4>*)(smem_hi + fm * STRIDE + ks_off + fn);
        const vec<bfloat, 4> khb = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (fm + 8u) * STRIDE + ks_off + fn);
        const vec<bfloat, 4> khc = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (16u + fm) * STRIDE + ks_off + fn);
        const vec<bfloat, 4> khd = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (24u + fm) * STRIDE + ks_off + fn);
        for (short j = 0; j < 4; ++j) {
          qka_hi[j] = q0h[j];
          qka_hi[4 + j] = q1h[j];
          qka_lo[j] = q0l[j];
          qka_lo[4 + j] = q1l[j];
          qkb_hi[j] = kha[j];
          qkb_hi[4 + j] = khb[j];
          qkb_hi[8 + j] = khc[j];
          qkb_hi[12 + j] = khd[j];
        }
        op_qk.run(qka_hi, qkb_hi, s_cc);
        op_qk.run(qka_lo, qkb_hi, s_cc);
        if constexpr (SPLIT_KV) {
          const vec<bfloat, 4> kla = *(const threadgroup vec<bfloat, 4>*)(smem_lo + fm * STRIDE + ks_off + fn);
          const vec<bfloat, 4> klb = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (fm + 8u) * STRIDE + ks_off + fn);
          const vec<bfloat, 4> klc = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (16u + fm) * STRIDE + ks_off + fn);
          const vec<bfloat, 4> kld = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (24u + fm) * STRIDE + ks_off + fn);
          for (short j = 0; j < 4; ++j) {
            qkb_lo[j] = kla[j];
            qkb_lo[4 + j] = klb[j];
            qkb_lo[8 + j] = klc[j];
            qkb_lo[12 + j] = kld[j];
          }
          op_qk.run(qka_hi, qkb_lo, s_cc);
        }
      }

      // 2b. Add relative positional bias R * relp ONLY when tile overlaps rel_len.
      if (tile_has_rel) {
        const bool r0_in = cur_r0_ok && (a0 <= base + n - 1u) && (b0 >= base) && (p0 < base + n - 1u + rel_len);
        const bool r1_in = cur_r1_ok && (a1 <= base + n - 1u) && (b1 >= base) && (p1 < base + n - 1u + rel_len);
        if (r0_in) {
          for (uint j = 0u; j < 4u; ++j) {
            const uint k_lo = base + fn + j;
            if (k_lo >= a0 && k_lo <= b0) {
              const uint dist = p0 - k_lo;
              if (dist < rel_len) {
                float bias = 0.0f;
                if (use_rel_tile) {
                  const uint col = dist - d_min;
                  for (uint ri = 0u; ri < uint(DR); ++ri) {
                    bias = fma(float(r0_ptr[ri]), rel_tile[ri * 65u + col], bias);
                  }
                } else {
                  for (uint ri = 0u; ri < uint(DR); ++ri) {
                    bias = fma(float(r0_ptr[ri]), float(relp[size_t(ri) * rel_len + dist]), bias);
                  }
                }
                s_cc[j] = float(s_cc[j]) + bias;
              }
            }
            const uint k_hi = base + 16u + fn + j;
            if (k_hi >= a0 && k_hi <= b0) {
              const uint dist = p0 - k_hi;
              if (dist < rel_len) {
                float bias = 0.0f;
                if (use_rel_tile) {
                  const uint col = dist - d_min;
                  for (uint ri = 0u; ri < uint(DR); ++ri) {
                    bias = fma(float(r0_ptr[ri]), rel_tile[ri * 65u + col], bias);
                  }
                } else {
                  for (uint ri = 0u; ri < uint(DR); ++ri) {
                    bias = fma(float(r0_ptr[ri]), float(relp[size_t(ri) * rel_len + dist]), bias);
                  }
                }
                s_cc[8u + j] = float(s_cc[8u + j]) + bias;
              }
            }
          }
        }
        if (r1_in) {
          for (uint j = 0u; j < 4u; ++j) {
            const uint k_lo = base + fn + j;
            if (k_lo >= a1 && k_lo <= b1) {
              const uint dist = p1 - k_lo;
              if (dist < rel_len) {
                float bias = 0.0f;
                if (use_rel_tile) {
                  const uint col = dist - d_min;
                  for (uint ri = 0u; ri < uint(DR); ++ri) {
                    bias = fma(float(r1_ptr[ri]), rel_tile[ri * 65u + col], bias);
                  }
                } else {
                  for (uint ri = 0u; ri < uint(DR); ++ri) {
                    bias = fma(float(r1_ptr[ri]), float(relp[size_t(ri) * rel_len + dist]), bias);
                  }
                }
                s_cc[4u + j] = float(s_cc[4u + j]) + bias;
              }
            }
            const uint k_hi = base + 16u + fn + j;
            if (k_hi >= a1 && k_hi <= b1) {
              const uint dist = p1 - k_hi;
              if (dist < rel_len) {
                float bias = 0.0f;
                if (use_rel_tile) {
                  const uint col = dist - d_min;
                  for (uint ri = 0u; ri < uint(DR); ++ri) {
                    bias = fma(float(r1_ptr[ri]), rel_tile[ri * 65u + col], bias);
                  }
                } else {
                  for (uint ri = 0u; ri < uint(DR); ++ri) {
                    bias = fma(float(r1_ptr[ri]), float(relp[size_t(ri) * rel_len + dist]), bias);
                  }
                }
                s_cc[12u + j] = float(s_cc[12u + j]) + bias;
              }
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Cooperatively stage 32 values of V into smem.
    for (uint e = tid; e < TOTAL4; e += nt) {
      const uint j = e >> 5u;
      const uint d4 = (e & 31u) * 4u;
      bool valid_key = (j >= load0 && j < n);
      uint key_pos = base + j;
#ifdef IK_TREE
      if (valid_key && is_boundary && key_pos >= pos0_tree) {
        const uint dd = key_pos - pos0_tree;
        if (dd <= pmd) {
          key_pos = pos0_tree + path_nodes[pi * 16u + dd];
        } else {
          valid_key = false;
        }
      }
#endif
      if (valid_key) {
        const size_t row_off = (size_t((key_pos - origin) % cap) * hkv + kvh) * uint(HD) + d4;
#ifdef IK_Q8
        const float4 vf = float4(
            float(as_type<char>(vs[row_off + 0u])) * vsc[(row_off + 0u) / size_t(QG)],
            float(as_type<char>(vs[row_off + 1u])) * vsc[(row_off + 1u) / size_t(QG)],
            float(as_type<char>(vs[row_off + 2u])) * vsc[(row_off + 2u) / size_t(QG)],
            float(as_type<char>(vs[row_off + 3u])) * vsc[(row_off + 3u) / size_t(QG)]);
        const vec<bfloat, 4> vhi = vec<bfloat, 4>(vf);
        const vec<bfloat, 4> vlo = vec<bfloat, 4>(vf - float4(vhi));
        *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) = vhi;
        *(threadgroup vec<bfloat, 4>*)(smem_lo + j * STRIDE + d4) = vlo;
#else
        if constexpr (SPLIT_KV) {
          const vec<KVT, 4> vv = *(const device vec<KVT, 4>*)(vs + row_off);
          const float4 vf = float4(float(vv.x), float(vv.y), float(vv.z), float(vv.w));
          const vec<bfloat, 4> vhi = vec<bfloat, 4>(vf);
          const vec<bfloat, 4> vlo = vec<bfloat, 4>(vf - float4(vhi));
          *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) = vhi;
          *(threadgroup vec<bfloat, 4>*)(smem_lo + j * STRIDE + d4) = vlo;
        } else {
          const vec<KVT, 4> vv = *(const device vec<KVT, 4>*)(vs + row_off);
          *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) =
              vec<bfloat, 4>(bfloat(vv.x), bfloat(vv.y), bfloat(vv.z), bfloat(vv.w));
        }
#endif
      } else {
        *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) = vec<bfloat, 4>(bfloat(0.0f));
        if constexpr (SPLIT_KV) {
          *(threadgroup vec<bfloat, 4>*)(smem_lo + j * STRIDE + d4) = vec<bfloat, 4>(bfloat(0.0f));
        }
      }
    }

    // 4. Register-only online softmax for rows r0 and r1 (overlaps with V load before barrier).
    if (sg_active) {
      float mx0 = -INFINITY, mx1 = -INFINITY;
      for (uint j = 0u; j < 4u; ++j) {
        const uint k_lo = base + fn + j;
        const uint k_hi = base + 16u + fn + j;
        const bool ok0_lo = cur_r0_ok && k_lo >= a0 && k_lo <= b0;
        const bool ok0_hi = cur_r0_ok && k_hi >= a0 && k_hi <= b0;
        const bool ok1_lo = cur_r1_ok && k_lo >= a1 && k_lo <= b1;
        const bool ok1_hi = cur_r1_ok && k_hi >= a1 && k_hi <= b1;
        const float s0_lo = ok0_lo ? float(s_cc[j]) : -INFINITY;
        const float s0_hi = ok0_hi ? float(s_cc[8u + j]) : -INFINITY;
        const float s1_lo = ok1_lo ? float(s_cc[4u + j]) : -INFINITY;
        const float s1_hi = ok1_hi ? float(s_cc[12u + j]) : -INFINITY;
        s_cc[j] = s0_lo;
        s_cc[8u + j] = s0_hi;
        s_cc[4u + j] = s1_lo;
        s_cc[12u + j] = s1_hi;
        mx0 = max(mx0, max(s0_lo, s0_hi));
        mx1 = max(mx1, max(s1_lo, s1_hi));
      }
      mx0 = max(mx0, simd_shuffle_xor(mx0, 1u));
      mx0 = max(mx0, simd_shuffle_xor(mx0, 8u));
      mx1 = max(mx1, simd_shuffle_xor(mx1, 1u));
      mx1 = max(mx1, simd_shuffle_xor(mx1, 8u));

      if (mx0 > m0) {
        const float al = metal::exp(m0 - mx0);
        l0 *= al;
        for (short j = 0; j < 4; ++j) {
          o0[j] *= al;
          o0[8 + j] *= al;
          o1[j] *= al;
          o1[8 + j] *= al;
          o2[j] *= al;
          o2[8 + j] *= al;
          o3[j] *= al;
          o3[8 + j] *= al;
        }
        m0 = mx0;
      }
      if (mx1 > m1) {
        const float al = metal::exp(m1 - mx1);
        l1 *= al;
        for (short j = 0; j < 4; ++j) {
          o0[4 + j] *= al;
          o0[12 + j] *= al;
          o1[4 + j] *= al;
          o1[12 + j] *= al;
          o2[4 + j] *= al;
          o2[12 + j] *= al;
          o3[4 + j] *= al;
          o3[12 + j] *= al;
        }
        m1 = mx1;
      }

      float sum0 = 0.0f, sum1 = 0.0f;
      for (uint j = 0u; j < 4u; ++j) {
        const float s0_lo = float(s_cc[j]);
        const float s0_hi = float(s_cc[8u + j]);
        const float s1_lo = float(s_cc[4u + j]);
        const float s1_hi = float(s_cc[12u + j]);
        const float p0_lo = (s0_lo != -INFINITY) ? metal::exp(s0_lo - m0) : 0.0f;
        const float p0_hi = (s0_hi != -INFINITY) ? metal::exp(s0_hi - m0) : 0.0f;
        const float p1_lo = (s1_lo != -INFINITY) ? metal::exp(s1_lo - m1) : 0.0f;
        const float p1_hi = (s1_hi != -INFINITY) ? metal::exp(s1_hi - m1) : 0.0f;
        s_cc[j] = p0_lo;
        s_cc[8u + j] = p0_hi;
        s_cc[4u + j] = p1_lo;
        s_cc[12u + j] = p1_hi;
        sum0 += p0_lo + p0_hi;
        sum1 += p1_lo + p1_hi;
      }
      sum0 += simd_shuffle_xor(sum0, 1u);
      sum0 += simd_shuffle_xor(sum0, 8u);
      sum1 += simd_shuffle_xor(sum1, 1u);
      sum1 += simd_shuffle_xor(sum1, 8u);
      l0 += sum0;
      l1 += sum1;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. O += P * V (16 x 128 = four 16 x 32 tiles) via hi+lo BF16 NAX matmul2d.
    if (sg_active) {
      #pragma unroll
      for (uint kh = 0u; kh < 2u; ++kh) {
        const uint k0 = kh * 16u;
        const uint poff = kh * 8u;
        for (short j = 0; j < 4; ++j) {
          const float a0v = float(s_cc[poff + j]);
          const float a1v = float(s_cc[poff + 4 + j]);
          const bfloat h0 = bfloat(a0v);
          const bfloat h1 = bfloat(a1v);
          pva_hi[j] = h0;
          pva_hi[4 + j] = h1;
          pva_lo[j] = bfloat(a0v - float(h0));
          pva_lo[4 + j] = bfloat(a1v - float(h1));
        }

        #define IK_NAX_PV_BLK(COL_OFF, O_CC)                                                                         \
          do {                                                                                                       \
            const vec<bfloat, 4> vha =                                                                               \
                *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm) * STRIDE + (COL_OFF) + fn);                 \
            const vec<bfloat, 4> vhb =                                                                               \
                *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm + 8u) * STRIDE + (COL_OFF) + fn);            \
            const vec<bfloat, 4> vhc =                                                                               \
                *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm) * STRIDE + (COL_OFF) + 16u + fn);           \
            const vec<bfloat, 4> vhd =                                                                               \
                *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm + 8u) * STRIDE + (COL_OFF) + 16u + fn);      \
            for (short j = 0; j < 4; ++j) {                                                                          \
              pvb_hi[j] = vha[j];                                                                                    \
              pvb_hi[4 + j] = vhb[j];                                                                                \
              pvb_hi[8 + j] = vhc[j];                                                                                \
              pvb_hi[12 + j] = vhd[j];                                                                               \
            }                                                                                                        \
            op_pv.run(pva_hi, pvb_hi, O_CC);                                                                         \
            op_pv.run(pva_lo, pvb_hi, O_CC);                                                                         \
            if constexpr (SPLIT_KV) {                                                                                \
              const vec<bfloat, 4> vla =                                                                             \
                  *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm) * STRIDE + (COL_OFF) + fn);               \
              const vec<bfloat, 4> vlb =                                                                             \
                  *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm + 8u) * STRIDE + (COL_OFF) + fn);          \
              const vec<bfloat, 4> vlc =                                                                             \
                  *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm) * STRIDE + (COL_OFF) + 16u + fn);         \
              const vec<bfloat, 4> vld =                                                                             \
                  *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm + 8u) * STRIDE + (COL_OFF) + 16u + fn);    \
              for (short j = 0; j < 4; ++j) {                                                                        \
                pvb_lo[j] = vla[j];                                                                                  \
                pvb_lo[4 + j] = vlb[j];                                                                              \
                pvb_lo[8 + j] = vlc[j];                                                                              \
                pvb_lo[12 + j] = vld[j];                                                                             \
              }                                                                                                      \
              op_pv.run(pva_hi, pvb_lo, O_CC);                                                                       \
            }                                                                                                        \
          } while (0)

        IK_NAX_PV_BLK(0u, o0);
        IK_NAX_PV_BLK(32u, o1);
        IK_NAX_PV_BLK(64u, o2);
        IK_NAX_PV_BLK(96u, o3);
        #undef IK_NAX_PV_BLK
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef IK_TREE
    }
#endif
  }

  // Export lane's 32 columns for r0 (o_out0[0..31]) and r1 (o_out1[0..31]).
  // Layout: block b (0..3), half h (0..1 -> +0, +16), j (0..3 -> fn + j).
  for (short j = 0; j < 4; ++j) {
    o_out0[0 + j] = float(o0[j]);
    o_out0[4 + j] = float(o0[8 + j]);
    o_out0[8 + j] = float(o1[j]);
    o_out0[12 + j] = float(o1[8 + j]);
    o_out0[16 + j] = float(o2[j]);
    o_out0[20 + j] = float(o2[8 + j]);
    o_out0[24 + j] = float(o3[j]);
    o_out0[28 + j] = float(o3[8 + j]);

    o_out1[0 + j] = float(o0[4 + j]);
    o_out1[4 + j] = float(o0[12 + j]);
    o_out1[8 + j] = float(o1[4 + j]);
    o_out1[12 + j] = float(o1[12 + j]);
    o_out1[16 + j] = float(o2[4 + j]);
    o_out1[20 + j] = float(o2[12 + j]);
    o_out1[24 + j] = float(o3[4 + j]);
    o_out1[28 + j] = float(o3[12 + j]);
  }
}

inline void ik_nax_attn_fold32(thread float& M, thread float& L, thread float* O, float mc, float lc,
                               thread const float* oc) {
  if (lc == 0.0f) return;
  if (mc > M) {
    const float al = metal::exp(M - mc);
    L = L * al;
    for (uint i = 0u; i < 32u; ++i) O[i] = O[i] * al;
    M = mc;
  }
  const float be = metal::exp(mc - M);
  L = fma(lc, be, L);
  for (uint i = 0u; i < 32u; ++i) O[i] = fma(oc[i], be, O[i]);
}

inline void ik_nax_attn_sink32(thread float& M, thread float& L, thread float* O, float s) {
  if (s > M) {
    const float al = metal::exp(M - s);
    L = L * al;
    for (uint i = 0u; i < 32u; ++i) O[i] = O[i] * al;
    M = s;
  }
  L = L + metal::exp(s - M);
}
