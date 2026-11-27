// attn_part_nax: written for hivengine. One threadgroup per
// (row block of 16 rows, key head, chunk c0 + y); G simdgroups per threadgroup (one per query head of the KV group).
// All 1..=8 decode rows fit in one M=16 NAX matmul2d tile, sharing one cooperatively staged 32-key K/V tile across all
// rows and query heads. Bit-identical to attn_prefill_nax across 1..=8 rows (EI-D10).
const uint g = threadgroup_position_in_grid.x;
const uint y = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint HKV = uint(hkv);
const uint G = uint(hq) / HKV;
const uint tile = g / HKV;
const uint kvh = g % HKV;
const uint r_base = tile * 16u;
const uint r_end = min(r_base + 16u, uint(rows)) - 1u;
const uint h = kvh * G + sg;

const short qid = short(lane >> 2u);
const uint fn = uint(((qid & 2) | short(lane & 1u)) * 4);
const uint fm = uint((qid & 4) | short((lane >> 1u) & 3u));

const uint row0 = r_base + fm;
const uint row1 = r_base + fm + 8u;
const bool live0 = row0 < uint(rows);
const bool live1 = row1 < uint(rows);
#ifdef IK_TREE
const uint p0 = uint(pos0) + (live0 ? depths[row0] : 0u);
const uint p1 = uint(pos0) + (live1 ? depths[row1] : 0u);
const uint p_min = uint(pos0);
const uint p_max = uint(pos0) + uint(max_depth);
#else
const uint p0 = uint(pos0) + (live0 ? row0 : r_base);
const uint p1 = uint(pos0) + (live1 ? row1 : r_base);
const uint p_min = uint(pos0) + r_base;
const uint p_max = uint(pos0) + r_end;
#endif
const uint lo0 = ik_nax_attn_lo(p0, uint(window));
const uint lo1 = ik_nax_attn_lo(p1, uint(window));
const uint lo_min = ik_nax_attn_lo(p_min, uint(window));
const uint c = uint(c0) + y;
const uint ca = c * uint(CHUNK);
const uint cb = ca + uint(CHUNK) - 1u;
const uint ta = max(lo_min, ca);
const uint tb = min(p_max, cb);
const uint a0 = max(lo0, ca);
const uint b0 = min(p0, cb);
const uint a1 = max(lo1, ca);
const uint b1 = min(p1, cb);
const bool in0 = live0 && (a0 <= b0);
const bool in1 = live1 && (a1 <= b1);

const size_t qr0 = size_t(live0 ? row0 : r_base) * uint(hq) + h;
const size_t qr1 = size_t(live1 ? row1 : r_base) * uint(hq) + h;

constexpr uint STRIDE = uint(HD) + 4u;
#ifdef IK_Q8
constexpr uint SM_LO_SZ = 32u * STRIDE;
#else
constexpr uint SM_LO_SZ = (sizeof(StoreT) > 2u) ? (32u * STRIDE) : 1u;
#endif
threadgroup bfloat smem_hi[32u * STRIDE];
threadgroup bfloat smem_lo[SM_LO_SZ];
threadgroup float rel_tile[16u * 65u];

float m0 = -INFINITY, l0 = 0.0f;
float m1 = -INFINITY, l1 = 0.0f;
float o_out0[32];
float o_out1[32];
for (uint i = 0u; i < 32u; ++i) {
  o_out0[i] = 0.0f;
  o_out1[i] = 0.0f;
}

if (ta <= tb) {
#if defined(IK_Q8) && defined(IK_TREE)
  ik_nax_attn_chunk<HD, DR, QG>(ta, tb, p_min, p_max, in0, in1, a0, b0, p0, a1, b1, p1, lane, tid, nt,
                                q + qr0 * uint(HD), q + qr1 * uint(HD), r + qr0 * uint(DR), r + qr1 * uint(DR), relp,
                                uint(rel_len), ks, vs, ksc, vsc, uint(pos0), row0, row1, uint(n_paths), leaf_masks,
                                path_nodes, path_max_depth, kvh, HKV, uint(cap), uint(origin), scale, smem_hi, smem_lo,
                                rel_tile, m0, l0, m1, l1, o_out0, o_out1);
#elif defined(IK_Q8)
  ik_nax_attn_chunk<HD, DR, QG>(ta, tb, p_min, p_max, in0, in1, a0, b0, p0, a1, b1, p1, lane, tid, nt,
                                q + qr0 * uint(HD), q + qr1 * uint(HD), r + qr0 * uint(DR), r + qr1 * uint(DR), relp,
                                uint(rel_len), ks, vs, ksc, vsc, kvh, HKV, uint(cap), uint(origin), scale, smem_hi,
                                smem_lo, rel_tile, m0, l0, m1, l1, o_out0, o_out1);
#elif defined(IK_TREE)
  ik_nax_attn_chunk<HD, DR>(ta, tb, p_min, p_max, in0, in1, a0, b0, p0, a1, b1, p1, lane, tid, nt, q + qr0 * uint(HD),
                            q + qr1 * uint(HD), r + qr0 * uint(DR), r + qr1 * uint(DR), relp, uint(rel_len), ks, vs,
                            uint(pos0), row0, row1, uint(n_paths), leaf_masks, path_nodes, path_max_depth, kvh, HKV,
                            uint(cap), uint(origin), scale, smem_hi, smem_lo, rel_tile, m0, l0, m1, l1, o_out0, o_out1);
#else
  ik_nax_attn_chunk<HD, DR>(ta, tb, p_min, p_max, in0, in1, a0, b0, p0, a1, b1, p1, lane, tid, nt, q + qr0 * uint(HD),
                            q + qr1 * uint(HD), r + qr0 * uint(DR), r + qr1 * uint(DR), relp, uint(rel_len), ks, vs,
                            kvh, HKV, uint(cap), uint(origin), scale, smem_hi, smem_lo, rel_tile, m0, l0, m1, l1,
                            o_out0, o_out1);
#endif
}

#define IK_NAX_PART_STORE(LIVE, QR, M_V, L_V, O_ARR)                                                       \
  if (LIVE) {                                                                                              \
    if (SINGLE) {                                                                                          \
      ik_nax_attn_sink32(M_V, L_V, O_ARR, float(sink[QR]));                                                \
      for (uint b = 0u; b < 4u; ++b) {                                                                     \
        const uint c_lo = b * 32u + fn;                                                                    \
        const uint c_hi = c_lo + 16u;                                                                      \
        for (uint j = 0u; j < 4u; ++j) {                                                                   \
          float v0 = O_ARR[b * 8u + j] / L_V;                                                              \
          float v1 = O_ARR[b * 8u + 4u + j] / L_V;                                                         \
          if (HAS_G) {                                                                                     \
            v0 *= 1.0f / (1.0f + metal::exp(-float(gate[QR * uint(HD) + c_lo + j])));                      \
            v1 *= 1.0f / (1.0f + metal::exp(-float(gate[QR * uint(HD) + c_hi + j])));                      \
          }                                                                                                \
          part[QR * uint(HD) + c_lo + j] = static_cast<OutT>(v0);                                          \
          part[QR * uint(HD) + c_hi + j] = static_cast<OutT>(v1);                                          \
        }                                                                                                  \
      }                                                                                                    \
    } else {                                                                                               \
      const size_t pb = (QR * uint(nch) + y) * (uint(HD) + 2u);                                            \
      if ((lane & 9u) == 0u) {                                                                             \
        part[pb] = static_cast<OutT>(M_V);                                                                 \
        part[pb + 1u] = static_cast<OutT>(L_V);                                                            \
      }                                                                                                    \
      for (uint b = 0u; b < 4u; ++b) {                                                                     \
        const uint c_lo = b * 32u + fn;                                                                    \
        const uint c_hi = c_lo + 16u;                                                                      \
        for (uint j = 0u; j < 4u; ++j) {                                                                   \
          part[pb + 2u + c_lo + j] = static_cast<OutT>(O_ARR[b * 8u + j]);                                 \
          part[pb + 2u + c_hi + j] = static_cast<OutT>(O_ARR[b * 8u + 4u + j]);                            \
        }                                                                                                  \
      }                                                                                                    \
    }                                                                                                      \
  }

IK_NAX_PART_STORE(live0, qr0, m0, l0, o_out0)
IK_NAX_PART_STORE(live1, qr1, m1, l1, o_out1)
#undef IK_NAX_PART_STORE
