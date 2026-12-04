// ds_block_attend: written for hivengine. FlashAttention-2 KV-head-grouped
// block attention with chunk splitting along keys (CHUNK = 256). One threadgroup per (row_tile, kv_head, key_chunk);
// one simdgroup per (row in tile, query head in KV group). For Inkling DFlash2 (G = 2, block_rows = 8), one TG holds
// all 16 queries sharing a KV head (16x K/V reuse!) and fans out across nch key chunks to saturate all GPU cores.
#pragma clang fp contract(off)
const uint g = threadgroup_position_in_grid.x;
const uint y = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint KVH = uint(kv_heads);
const uint G = uint(heads) / KVH;
const uint tile = g / KVH;
const uint kvh = g % KVH;
const uint r0 = tile * uint(rt);
const uint t = r0 + sg / G;
const bool live = t < uint(q_rows);
const uint h = kvh * G + sg % G;
const uint kvw = KVH * uint(HD);
constexpr uint ND = (uint(HD) + 31u) / 32u;
constexpr uint SB = 16u;
constexpr uint CHUNK = 256u;

// Total key universe for this call: ring keys [0 .. ring_len) followed by block keys [ring_len .. ring_len + block_rows).
// For query row t, visible ring keys start at `first_t` (so ring key j < first_t is masked out for row t).
uint first_t = 0u;
if (live && uint(ring_len) > 0u) {
  const uint qpos = uint(anchor) + t;
  const uint oldest = (qpos + 1u > uint(window)) ? (qpos + 1u - uint(window)) : 0u;
  first_t = oldest > uint(ring_pos) ? min(oldest - uint(ring_pos), uint(ring_len)) : 0u;
}
const uint total_keys = uint(ring_len) + uint(block_rows);
const uint last_t = CAUSAL ? min(uint(ring_len) + t + 1u, total_keys) : total_keys;
const uint ca = y * CHUNK;
const uint cb = min(ca + CHUNK, total_keys);

threadgroup bfloat16_t k_tile[SB * HD];
threadgroup bfloat16_t v_tile[SB * HD];
threadgroup float sc_buf[16u * SB];
threadgroup float* my_sc = sc_buf + sg * SB;

const size_t qb = (size_t(live ? t : 0u) * uint(heads) + h) * uint(HD);

float m = -INFINITY;
float l = 0.0f;
float o[ND];
for (uint i = 0; i < ND; ++i) o[i] = 0.0f;

if (HD == 128) {
  const uint d0 = lane * 4u;
  float4 q4 = live ? float4(float(q[qb + d0]), float(q[qb + d0 + 1u]), float(q[qb + d0 + 2u]), float(q[qb + d0 + 3u])) *
                         scale
                   : float4(0.0f);
  float4 o4 = float4(0.0f);

  for (uint base = ca; base < cb; base += SB) {
    const uint n = min(SB, cb - base);
    const uint total = n * 128u;
    for (uint e = tid; e < total; e += nt) {
      const uint ki = e >> 7u;
      const uint d = e & 127u;
      const uint j = base + ki;
      if (j < uint(ring_len)) {
        const uint phys = (uint(ring_phys) + j) % uint(ring_cap);
        const size_t off = (size_t(phys) * KVH + kvh) * 128u + d;
        k_tile[e] = ring_k[off];
        v_tile[e] = ring_v[off];
      } else {
        const size_t off = (size_t(j - uint(ring_len)) * KVH + kvh) * 128u + d;
        k_tile[e] = bk[off];
        v_tile[e] = bv[off];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (live && base + n > first_t && base < last_t) {
      const uint k0 = first_t > base ? (first_t - base) : 0u;
      const uint k1 = last_t < base + n ? (last_t - base) : n;
      float tile_m = -INFINITY;
      for (uint ki = k0; ki < k1; ++ki) {
        const uint kb = ki * 128u + d0;
        const float4 k4 =
            float4(float(k_tile[kb]), float(k_tile[kb + 1u]), float(k_tile[kb + 2u]), float(k_tile[kb + 3u]));
        const float sj = simd_sum(fma(q4.x, k4.x, fma(q4.y, k4.y, fma(q4.z, k4.z, q4.w * k4.w))));
        if (lane == 0u) my_sc[ki] = sj;
        tile_m = max(tile_m, sj);
      }
      if (tile_m > m) {
        const float al = metal::exp(m - tile_m);
        l = l * al;
        o4 = o4 * al;
        m = tile_m;
      }
      const bool in_blk = (lane >= k0 && lane < k1);
      const float pj_lane = in_blk ? metal::exp(my_sc[lane] - m) : 0.0f;
      if (lane < SB) my_sc[lane] = pj_lane;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      l = l + simd_sum(pj_lane);
      for (uint ki = k0; ki < k1; ++ki) {
        const float pj = my_sc[ki];
        const uint vb = ki * 128u + d0;
        const float4 v4 =
            float4(float(v_tile[vb]), float(v_tile[vb + 1u]), float(v_tile[vb + 2u]), float(v_tile[vb + 3u]));
        o4 = fma(pj, v4, o4);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (live) {
    if (SINGLE) {
      const float inv_l = 1.0f / l;
      out[qb + d0 + 0u] = bfloat16_t(o4.x * inv_l);
      out[qb + d0 + 1u] = bfloat16_t(o4.y * inv_l);
      out[qb + d0 + 2u] = bfloat16_t(o4.z * inv_l);
      out[qb + d0 + 3u] = bfloat16_t(o4.w * inv_l);
    } else {
      const size_t qr = size_t(t) * uint(heads) + h;
      const size_t pb = (qr * uint(nch) + y) * (128u + 2u);
      if (lane == 0u) {
        out[pb + 0u] = static_cast<OutT>(m);
        out[pb + 1u] = static_cast<OutT>(l);
      }
      out[pb + 2u + d0 + 0u] = static_cast<OutT>(o4.x);
      out[pb + 2u + d0 + 1u] = static_cast<OutT>(o4.y);
      out[pb + 2u + d0 + 2u] = static_cast<OutT>(o4.z);
      out[pb + 2u + d0 + 3u] = static_cast<OutT>(o4.w);
    }
  }
  return;
}

float q_reg[ND];
for (uint i = 0; i < ND; ++i) {
  const uint d = lane + 32u * i;
  q_reg[i] = (live && d < uint(HD)) ? float(q[qb + d]) * scale : 0.0f;
}
for (uint base = ca; base < cb; base += SB) {
  const uint n = min(SB, cb - base);
  const uint total = n * uint(HD);
  for (uint e = tid; e < total; e += nt) {
    const uint ki = e / uint(HD);
    const uint d = e % uint(HD);
    const uint j = base + ki;
    if (j < uint(ring_len)) {
      const uint phys = (uint(ring_phys) + j) % uint(ring_cap);
      const size_t off = (size_t(phys) * KVH + kvh) * uint(HD) + d;
      k_tile[e] = ring_k[off];
      v_tile[e] = ring_v[off];
    } else {
      const size_t off = (size_t(j - uint(ring_len)) * KVH + kvh) * uint(HD) + d;
      k_tile[e] = bk[off];
      v_tile[e] = bv[off];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (live && base + n > first_t && base < last_t) {
    const uint k0 = first_t > base ? (first_t - base) : 0u;
    const uint k1 = last_t < base + n ? (last_t - base) : n;
    float tile_m = -INFINITY;
    for (uint ki = k0; ki < k1; ++ki) {
      const uint kb = ki * uint(HD);
      float dot = 0.0f;
      for (uint i = 0; i < ND; ++i) {
        const uint d = lane + 32u * i;
        if (d < uint(HD)) dot = fma(q_reg[i], float(k_tile[kb + d]), dot);
      }
      const float sj = simd_sum(dot);
      if (lane == 0u) my_sc[ki] = sj;
      tile_m = max(tile_m, sj);
    }
    if (tile_m > m) {
      const float al = metal::exp(m - tile_m);
      l = l * al;
      for (uint i = 0; i < ND; ++i) o[i] = o[i] * al;
      m = tile_m;
    }
    const bool in_blk = (lane >= k0 && lane < k1);
    const float pj_lane = in_blk ? metal::exp(my_sc[lane] - m) : 0.0f;
    if (lane < SB) my_sc[lane] = pj_lane;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    l = l + simd_sum(pj_lane);
    for (uint ki = k0; ki < k1; ++ki) {
      const float pj = my_sc[ki];
      const uint vb = ki * uint(HD);
      for (uint i = 0; i < ND; ++i) {
        const uint d = lane + 32u * i;
        if (d < uint(HD)) o[i] = fma(pj, float(v_tile[vb + d]), o[i]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (live) {
  if (SINGLE) {
    const float inv_l = 1.0f / l;
    for (uint i = 0; i < ND; ++i) {
      const uint d = lane + 32u * i;
      if (d < uint(HD)) out[qb + d] = bfloat16_t(o[i] * inv_l);
    }
  } else {
    const size_t qr = size_t(t) * uint(heads) + h;
    const size_t pb = (qr * uint(nch) + y) * (uint(HD) + 2u);
    if (lane == 0u) {
      out[pb + 0u] = static_cast<OutT>(m);
      out[pb + 1u] = static_cast<OutT>(l);
    }
    for (uint i = 0; i < ND; ++i) {
      const uint d = lane + 32u * i;
      if (d < uint(HD)) out[pb + 2u + d] = static_cast<OutT>(o[i]);
    }
  }
}
