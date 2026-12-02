// bidir_attn: written for hivengine. Tiled bidirectional scaled dot-product attention
// softmax((Q K^T) * scale) V with no causal mask, GQA, optional symmetric sliding window
// |i - j| <= window, and per-batch valid sequence length mask seq_lens[b].
//
// Tensor layout: [B, T, H, D] contiguous.
//   q:   [B, T, H_q,  HD]
//   k:   [B, T, H_kv, HD]
//   v:   [B, T, H_kv, HD]
//   out: [B, T, H_q,  HD]
//
// One threadgroup of NSG simdgroups (NSG * 32 threads) computes NSG adjacent query rows
// for one (batch, q_head). K and V tiles of size KT are staged sequentially into a single
// threadgroup float buffer smem[KT * HD] (<= 16 KiB) with FP32 online softmax.
#pragma clang fp contract(off)

constexpr uint ELEMS = (uint(HD) + 31u) / 32u;

const uint q0 = threadgroup_position_in_grid.x * uint(NSG);
const uint qh = threadgroup_position_in_grid.y;
const uint b = threadgroup_position_in_grid.z;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const uint T = uint(seq_len);
const uint H_q = uint(num_q_heads);
const uint H_kv = uint(num_kv_heads);
const uint gqa = H_q / H_kv;
const uint kvh = qh / gqa;
const uint qi = q0 + sg;
const uint valid_len = min(seq_lens[b], T);

// Uniform early exit when the entire query tile is in the padding region.
if (q0 >= valid_len) {
  if (qi < T) {
    const size_t o_base = ((size_t(b) * size_t(T) + size_t(qi)) * size_t(H_q) + size_t(qh)) * size_t(HD);
    for (uint e = 0u; e < ELEMS; ++e) {
      const uint d = lane + e * 32u;
      if (d < uint(HD)) {
        out[o_base + size_t(d)] = static_cast<OutT>(0.0f);
      }
    }
  }
  return;
}

const bool q_valid = (qi < valid_len);
float q_reg[ELEMS];
float o_reg[ELEMS];
if (q_valid) {
  const size_t q_base = ((size_t(b) * size_t(T) + size_t(qi)) * size_t(H_q) + size_t(qh)) * size_t(HD);
  for (uint e = 0u; e < ELEMS; ++e) {
    const uint d = lane + e * 32u;
    q_reg[e] = (d < uint(HD)) ? float(q[q_base + size_t(d)]) : 0.0f;
    o_reg[e] = 0.0f;
  }
} else {
  for (uint e = 0u; e < ELEMS; ++e) {
    q_reg[e] = 0.0f;
    o_reg[e] = 0.0f;
  }
}

const uint win_r = min(uint(window), T);
const uint q_last = min(q0 + uint(NSG) - 1u, valid_len - 1u);
const uint tg_j_start = HAS_WINDOW ? ((q0 > win_r) ? (q0 - win_r) : 0u) : 0u;
const uint tg_j_end = HAS_WINDOW ? min(q_last + win_r + 1u, valid_len) : valid_len;

threadgroup float smem[KT * HD];
float m_i = -INFINITY;
float l_i = 0.0f;

for (uint j0 = tg_j_start; j0 < tg_j_end; j0 += uint(KT)) {
  const uint tile_len = min(uint(KT), tg_j_end - j0);
  const uint total_elems = tile_len * uint(HD);

  // Stage K tile [j0 .. j0 + tile_len) into threadgroup memory.
  for (uint idx = tid; idx < total_elems; idx += uint(NSG) * 32u) {
    const uint k_off = idx / uint(HD);
    const uint d = idx - k_off * uint(HD);
    const size_t k_addr =
        ((size_t(b) * size_t(T) + size_t(j0 + k_off)) * size_t(H_kv) + size_t(kvh)) * size_t(HD) +
        size_t(d);
    smem[idx] = float(k[k_addr]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Compute scaled dot-product scores for this simdgroup's query row.
  float sc[KT];
  float tile_max = -INFINITY;
  if (q_valid) {
    for (uint k_off = 0u; k_off < tile_len; ++k_off) {
      const uint j = j0 + k_off;
      bool visible = true;
      if (HAS_WINDOW) {
        const uint dist = (qi >= j) ? (qi - j) : (j - qi);
        visible = (dist <= win_r);
      }
      if (visible) {
        float dot = 0.0f;
        for (uint e = 0u; e < ELEMS; ++e) {
          const uint d = lane + e * 32u;
          if (d < uint(HD)) {
            dot += q_reg[e] * smem[k_off * uint(HD) + d];
          }
        }
        const float s = simd_sum(dot) * scale;
        sc[k_off] = s;
        tile_max = max(tile_max, s);
      } else {
        sc[k_off] = -INFINITY;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stage V tile [j0 .. j0 + tile_len) into the same threadgroup buffer.
  for (uint idx = tid; idx < total_elems; idx += uint(NSG) * 32u) {
    const uint k_off = idx / uint(HD);
    const uint d = idx - k_off * uint(HD);
    const size_t v_addr =
        ((size_t(b) * size_t(T) + size_t(j0 + k_off)) * size_t(H_kv) + size_t(kvh)) * size_t(HD) +
        size_t(d);
    smem[idx] = float(v[v_addr]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Online FP32 softmax update and weighted V accumulation.
  if (q_valid && tile_max > -INFINITY) {
    const float m_new = max(m_i, tile_max);
    const float alpha = (m_i == -INFINITY) ? 0.0f : metal::precise::exp(m_i - m_new);
    l_i *= alpha;
    for (uint e = 0u; e < ELEMS; ++e) {
      o_reg[e] *= alpha;
    }
    for (uint k_off = 0u; k_off < tile_len; ++k_off) {
      if (sc[k_off] > -INFINITY) {
        const float p = metal::precise::exp(sc[k_off] - m_new);
        l_i += p;
        for (uint e = 0u; e < ELEMS; ++e) {
          const uint d = lane + e * 32u;
          if (d < uint(HD)) {
            o_reg[e] += p * smem[k_off * uint(HD) + d];
          }
        }
      }
    }
    m_i = m_new;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (qi < T) {
  const float inv_l = (q_valid && l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  const size_t o_base = ((size_t(b) * size_t(T) + size_t(qi)) * size_t(H_q) + size_t(qh)) * size_t(HD);
  for (uint e = 0u; e < ELEMS; ++e) {
    const uint d = lane + e * 32u;
    if (d < uint(HD)) {
      out[o_base + size_t(d)] = static_cast<OutT>(q_valid ? (o_reg[e] * inv_l) : 0.0f);
    }
  }
}
