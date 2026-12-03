// eg2_fused_ops: written for hivengine (EmbeddingGemma 2).
// Register-resident fused normalization, residual, precomputed-inv_freq RoPE, short-seq
// zero-barrier bidirectional attention, and embedding kernels.

#ifdef EG2_EMBED_SCALED_LN0
// Fused Q8G64 embedding lookup + embed_scale + layer-0 input_layernorm.
// Grid: [rows * 128, 1, 1], Group: [128, 1, 1] (4 simdgroups per token row; 4 elems/thread for H=512).
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
if (row >= uint(rows)) return;

const uint d_u = uint(dim);
const uint id = ids[row];
const uint words = d_u >> 2u;
const uint groups = d_u >> 6u;
const size_t ob = size_t(row) * size_t(d_u);

threadgroup float partial[4];
float ss = 0.0f;
if (d_u == 512u) {
  const uint w_idx = tid; // 0..127 -> 4 contiguous elements per thread!
  float4 v = float4(0.0f);
  if (id < uint(vocab)) {
    const uint g = w_idx >> 4u;
    const uint32_t pk = weight[size_t(id) * size_t(words) + size_t(w_idx)];
    const float sc = float(scales[size_t(id) * size_t(groups) + size_t(g)]);
    const float bi = float(biases[size_t(id) * size_t(groups) + size_t(g)]);
    v = (float4(as_type<uchar4>(pk)) * sc + bi) * embed_scale;
  }
  const size_t base4 = ob + size_t(w_idx << 2u);
  *reinterpret_cast<device float4*>(x_curr_f32 + base4) = v;
  *reinterpret_cast<device half4*>(inputs_embeds_f16 + base4) = half4(clamp(v, -65504.0f, 65504.0f));
  ss = dot(v, v);
  ss = simd_sum(ss);
  if (lane == 0u) partial[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const float inv = metal::precise::rsqrt(total * (1.0f / 512.0f) + eps);
  const uint k0 = w_idx << 2u;
  const float4 lw = float4(float(ln_w[k0]), float(ln_w[k0 + 1u]), float(ln_w[k0 + 2u]), float(ln_w[k0 + 3u]));
  *reinterpret_cast<device half4*>(h_ln0_f16 + base4) = half4(clamp(v * inv * lw, -65504.0f, 65504.0f));
} else {
  for (uint i = tid; i < d_u; i += 128u) {
    float v = 0.0f;
    if (id < uint(vocab)) {
      const uint w_idx = i >> 2u;
      const uint sh = (i & 3u) << 3u;
      const uint g = i >> 6u;
      const uint32_t pk = weight[size_t(id) * size_t(words) + size_t(w_idx)];
      const float sc = float(scales[size_t(id) * size_t(groups) + size_t(g)]);
      const float bi = float(biases[size_t(id) * size_t(groups) + size_t(g)]);
      v = (float((pk >> sh) & 0xFFu) * sc + bi) * embed_scale;
    }
    x_curr_f32[ob + i] = v;
    inputs_embeds_f16[ob + i] = half(clamp(v, -65504.0f, 65504.0f));
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) partial[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const float inv = metal::precise::rsqrt(total / float(d_u) + eps);
  for (uint i = tid; i < d_u; i += 128u) {
    const float n = x_curr_f32[ob + i] * inv * float(ln_w[i]);
    h_ln0_f16[ob + i] = half(clamp(n, -65504.0f, 65504.0f));
  }
}

#elif defined(EG2_PLE_SCALE_NORM_TRANSPOSE)
// Fused PLE scale + per_layer_projection_norm + transpose [rows, L, ple_d] -> [L, rows, ple_d].
// Grid: [rows * 128, num_layers, 1], Group: [128, 1, 1].
const uint row = threadgroup_position_in_grid.x;
const uint layer = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
if (row >= uint(rows) || layer >= uint(num_layers)) return;

const uint d_u = uint(ple_d);
const size_t src = (size_t(row) * size_t(num_layers) + size_t(layer)) * size_t(d_u);
const size_t dst = (size_t(layer) * size_t(rows) + size_t(row)) * size_t(d_u);
threadgroup float partial[4];

if (d_u == 512u) {
  const uint k0 = tid << 2u;
  const float4 v = (*reinterpret_cast<const device float4*>(ple_raw + src + k0)) * ple_scale;
  float ss = simd_sum(dot(v, v));
  if (lane == 0u) partial[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const float inv = metal::precise::rsqrt(total * (1.0f / 512.0f) + eps);
  const float4 nw = float4(float(norm_w[k0]), float(norm_w[k0 + 1u]), float(norm_w[k0 + 2u]), float(norm_w[k0 + 3u]));
  *reinterpret_cast<device half4*>(ple_out + dst + k0) = half4(clamp(v * inv * nw, -65504.0f, 65504.0f));
} else {
  float ss = 0.0f;
  for (uint i = tid; i < d_u; i += 128u) {
    const float v = ple_raw[src + i] * ple_scale;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) partial[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const float inv = metal::precise::rsqrt(total / float(d_u) + eps);
  for (uint i = tid; i < d_u; i += 128u) {
    const float n = (ple_raw[src + i] * ple_scale) * inv * float(norm_w[i]);
    ple_out[dst + i] = half(clamp(n, -65504.0f, 65504.0f));
  }
}

#elif defined(EG2_QKV_NORM_ROPE)
// Fused Q/K/V split + RMSNorm + precomputed-inv_freq half-split RoPE (register-resident!).
// Grid: [(nq + 2*nkv) * 128, rows, 1], Group: [128, 1, 1] (4 simdgroups per (head_slot, row)).
const uint hslot = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint total_h = uint(nq) + 2u * uint(nkv);
if (hslot >= total_h || row >= uint(rows)) return;

const uint d_u = uint(hd);
const uint half_d = d_u >> 1u;
const uint q_dim = uint(nq) * d_u;
const uint kv_dim = uint(nkv) * d_u;
const uint qkv_stride = q_dim + 2u * kv_dim;
const size_t src = size_t(row) * size_t(qkv_stride) + size_t(hslot) * size_t(d_u);
threadgroup float partial[4];

if (half_d == 128u) {
  const float x0 = qkv[src + tid];
  const float x1 = qkv[src + 128u + tid];
  float ss = simd_sum(fma(x0, x0, x1 * x1));
  if (lane == 0u) partial[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const float inv = metal::precise::rsqrt(total * (1.0f / 256.0f) + eps);
  if (hslot < uint(nq)) {
    const float pos = float(row % uint(seq_len));
    const float n0 = x0 * inv * float(q_norm_w[tid]);
    const float n1 = x1 * inv * float(q_norm_w[128u + tid]);
    float c;
    const float s = metal::precise::sincos(pos * inv_freq[tid], c);
    const size_t dst = (size_t(row) * size_t(nq) + size_t(hslot)) * 256u;
    q_out[dst + tid] = half(clamp(n0 * c - n1 * s, -65504.0f, 65504.0f));
    q_out[dst + 128u + tid] = half(clamp(n1 * c + n0 * s, -65504.0f, 65504.0f));
  } else if (hslot < uint(nq) + uint(nkv)) {
    const uint kh = hslot - uint(nq);
    const float pos = float(row % uint(seq_len));
    const float n0 = x0 * inv * float(k_norm_w[tid]);
    const float n1 = x1 * inv * float(k_norm_w[128u + tid]);
    float c;
    const float s = metal::precise::sincos(pos * inv_freq[tid], c);
    const size_t dst = (size_t(row) * size_t(nkv) + size_t(kh)) * 256u;
    k_out[dst + tid] = half(clamp(n0 * c - n1 * s, -65504.0f, 65504.0f));
    k_out[dst + 128u + tid] = half(clamp(n1 * c + n0 * s, -65504.0f, 65504.0f));
  } else {
    const uint vh = hslot - uint(nq) - uint(nkv);
    const size_t dst = (size_t(row) * size_t(nkv) + size_t(vh)) * 256u;
    v_out[dst + tid] = half(clamp(x0 * inv, -65504.0f, 65504.0f));
    v_out[dst + 128u + tid] = half(clamp(x1 * inv, -65504.0f, 65504.0f));
  }
} else if (half_d == 256u) {
  const float a0 = qkv[src + tid];
  const float a1 = qkv[src + 256u + tid];
  const float b0 = qkv[src + 128u + tid];
  const float b1 = qkv[src + 384u + tid];
  float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
  if (lane == 0u) partial[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const float inv = metal::precise::rsqrt(total * (1.0f / 512.0f) + eps);
  if (hslot < uint(nq)) {
    const float pos = float(row % uint(seq_len));
    const size_t dst = (size_t(row) * size_t(nq) + size_t(hslot)) * 512u;
    const float na0 = a0 * inv * float(q_norm_w[tid]);
    const float na1 = a1 * inv * float(q_norm_w[256u + tid]);
    float ca;
    const float sa = metal::precise::sincos(pos * inv_freq[tid], ca);
    q_out[dst + tid] = half(clamp(na0 * ca - na1 * sa, -65504.0f, 65504.0f));
    q_out[dst + 256u + tid] = half(clamp(na1 * ca + na0 * sa, -65504.0f, 65504.0f));
    const float nb0 = b0 * inv * float(q_norm_w[128u + tid]);
    const float nb1 = b1 * inv * float(q_norm_w[384u + tid]);
    float cb;
    const float sb = metal::precise::sincos(pos * inv_freq[128u + tid], cb);
    q_out[dst + 128u + tid] = half(clamp(nb0 * cb - nb1 * sb, -65504.0f, 65504.0f));
    q_out[dst + 384u + tid] = half(clamp(nb1 * cb + nb0 * sb, -65504.0f, 65504.0f));
  } else if (hslot < uint(nq) + uint(nkv)) {
    const uint kh = hslot - uint(nq);
    const float pos = float(row % uint(seq_len));
    const size_t dst = (size_t(row) * size_t(nkv) + size_t(kh)) * 512u;
    const float na0 = a0 * inv * float(k_norm_w[tid]);
    const float na1 = a1 * inv * float(k_norm_w[256u + tid]);
    float ca;
    const float sa = metal::precise::sincos(pos * inv_freq[tid], ca);
    k_out[dst + tid] = half(clamp(na0 * ca - na1 * sa, -65504.0f, 65504.0f));
    k_out[dst + 256u + tid] = half(clamp(na1 * ca + na0 * sa, -65504.0f, 65504.0f));
    const float nb0 = b0 * inv * float(k_norm_w[128u + tid]);
    const float nb1 = b1 * inv * float(k_norm_w[384u + tid]);
    float cb;
    const float sb = metal::precise::sincos(pos * inv_freq[128u + tid], cb);
    k_out[dst + 128u + tid] = half(clamp(nb0 * cb - nb1 * sb, -65504.0f, 65504.0f));
    k_out[dst + 384u + tid] = half(clamp(nb1 * cb + nb0 * sb, -65504.0f, 65504.0f));
  } else {
    const uint vh = hslot - uint(nq) - uint(nkv);
    const size_t dst = (size_t(row) * size_t(nkv) + size_t(vh)) * 512u;
    v_out[dst + tid] = half(clamp(a0 * inv, -65504.0f, 65504.0f));
    v_out[dst + 256u + tid] = half(clamp(a1 * inv, -65504.0f, 65504.0f));
    v_out[dst + 128u + tid] = half(clamp(b0 * inv, -65504.0f, 65504.0f));
    v_out[dst + 384u + tid] = half(clamp(b1 * inv, -65504.0f, 65504.0f));
  }
} else {
  float ss = 0.0f;
  for (uint k = tid; k < half_d; k += 128u) {
    const float x0 = qkv[src + k];
    const float x1 = qkv[src + half_d + k];
    ss += x0 * x0 + x1 * x1;
  }
  ss = simd_sum(ss);
  if (lane == 0u) partial[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const float inv = metal::precise::rsqrt(total / float(d_u) + eps);
  if (hslot < uint(nq)) {
    const float pos = float(row % uint(seq_len));
    const size_t dst = (size_t(row) * size_t(nq) + size_t(hslot)) * size_t(d_u);
    for (uint k = tid; k < half_d; k += 128u) {
      const float n0 = qkv[src + k] * inv * float(q_norm_w[k]);
      const float n1 = qkv[src + half_d + k] * inv * float(q_norm_w[half_d + k]);
      float c;
      const float s = metal::precise::sincos(pos * inv_freq[k], c);
      q_out[dst + k] = half(clamp(n0 * c - n1 * s, -65504.0f, 65504.0f));
      q_out[dst + half_d + k] = half(clamp(n1 * c + n0 * s, -65504.0f, 65504.0f));
    }
  } else if (hslot < uint(nq) + uint(nkv)) {
    const uint kh = hslot - uint(nq);
    const float pos = float(row % uint(seq_len));
    const size_t dst = (size_t(row) * size_t(nkv) + size_t(kh)) * size_t(d_u);
    for (uint k = tid; k < half_d; k += 128u) {
      const float n0 = qkv[src + k] * inv * float(k_norm_w[k]);
      const float n1 = qkv[src + half_d + k] * inv * float(k_norm_w[half_d + k]);
      float c;
      const float s = metal::precise::sincos(pos * inv_freq[k], c);
      k_out[dst + k] = half(clamp(n0 * c - n1 * s, -65504.0f, 65504.0f));
      k_out[dst + half_d + k] = half(clamp(n1 * c + n0 * s, -65504.0f, 65504.0f));
    }
  } else {
    const uint vh = hslot - uint(nq) - uint(nkv);
    const size_t dst = (size_t(row) * size_t(nkv) + size_t(vh)) * size_t(d_u);
    for (uint k = tid; k < half_d; k += 128u) {
      v_out[dst + k] = half(clamp(qkv[src + k] * inv, -65504.0f, 65504.0f));
      v_out[dst + half_d + k] = half(clamp(qkv[src + half_d + k] * inv, -65504.0f, 65504.0f));
    }
  }
}

#elif defined(EG2_BIDIR_ATTN_SHORT)
// Zero-barrier short-sequence bidirectional GQA attention (`seq_len <= 64`, window >= seq_len or full).
// One simdgroup (32 lanes) owns one (query_pos, q_head, batch) -> 52 TGs across 40 cores at L=13!
// Reads K and V directly from L1 cache with FP32 online softmax (0 threadgroup memory, 0 barriers).
// Templates: HD (256 or 512).
// Grid: [seq_len * 32, num_q_heads, batch], Group: [32, 1, 1].
// Inputs: q (F16), k (F16), v (F16), seq_lens (U32), seq_len (U32), num_q_heads (U32), num_kv_heads (U32).
// Output: out (F16).
constexpr uint ELEMS = uint(HD) / 32u;
const uint qi = threadgroup_position_in_grid.x;
const uint qh = threadgroup_position_in_grid.y;
const uint b = threadgroup_position_in_grid.z;
const uint lane = thread_index_in_simdgroup;
const uint T = uint(seq_len);
const uint H_q = uint(num_q_heads);
const uint H_kv = uint(num_kv_heads);
const uint valid_len = min(seq_lens[b], T);
const size_t o_base = ((size_t(b) * size_t(T) + size_t(qi)) * size_t(H_q) + size_t(qh)) * size_t(HD);

if (qi >= valid_len) {
  #pragma unroll
  for (uint e = 0u; e < ELEMS; ++e) {
    out[o_base + size_t(lane + e * 32u)] = half(0.0h);
  }
  return;
}

const uint kvh = qh / (H_q / H_kv);
float q_reg[ELEMS];
float o_reg[ELEMS];
#pragma unroll
for (uint e = 0u; e < ELEMS; ++e) {
  q_reg[e] = float(q[o_base + size_t(lane + e * 32u)]);
  o_reg[e] = 0.0f;
}

float m_i = -INFINITY;
float l_i = 0.0f;
const size_t kv_stride = size_t(H_kv) * size_t(HD);
const size_t kv_b0 = (size_t(b) * size_t(T) * size_t(H_kv) + size_t(kvh)) * size_t(HD) + size_t(lane);

for (uint j = 0u; j < valid_len; ++j) {
  const size_t kv_off = kv_b0 + size_t(j) * kv_stride;
  float dot_v = 0.0f;
  #pragma unroll
  for (uint e = 0u; e < ELEMS; ++e) {
    dot_v = fma(q_reg[e], float(k[kv_off + size_t(e * 32u)]), dot_v);
  }
  const float s = simd_sum(dot_v); // scale = 1.0 on EmbeddingGemma 2
  const float m_new = max(m_i, s);
  const float alpha = (m_i == -INFINITY) ? 0.0f : metal::precise::exp(m_i - m_new);
  const float p = metal::precise::exp(s - m_new);
  l_i = fma(l_i, alpha, p);
  #pragma unroll
  for (uint e = 0u; e < ELEMS; ++e) {
    o_reg[e] = fma(p, float(v[kv_off + size_t(e * 32u)]), o_reg[e] * alpha);
  }
  m_i = m_new;
}

const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
#pragma unroll
for (uint e = 0u; e < ELEMS; ++e) {
  out[o_base + size_t(lane + e * 32u)] = half(clamp(o_reg[e] * inv_l, -65504.0f, 65504.0f));
}

#elif defined(EG2_NORM_RESID_SCALE_NORM)
// Register-resident fused post-RMSNorm + residual add + scale_val + next RMSNorm.
// Grid: [rows * 128, 1, 1], Group: [128, 1, 1] (4 elems/thread = 1 float4 for H=512!).
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
if (row >= uint(rows)) return;

const uint d_u = uint(dim);
const size_t base = size_t(row) * size_t(d_u);
threadgroup float partial1[4];
threadgroup float partial2[4];

if (d_u == 512u) {
  const uint k0 = tid << 2u;
  const float4 yv = *reinterpret_cast<const device float4*>(y + base + k0);
  const float4 xv = *reinterpret_cast<const device float4*>(x_in + base + k0);
  float ss1 = simd_sum(dot(yv, yv));
  if (lane == 0u) partial1[sg] = ss1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total1 = (partial1[0] + partial1[1]) + (partial1[2] + partial1[3]);
  const float inv1 = metal::precise::rsqrt(total1 * (1.0f / 512.0f) + eps);
  const float4 pw = float4(float(post_w[k0]), float(post_w[k0 + 1u]), float(post_w[k0 + 2u]), float(post_w[k0 + 3u]));
  const float4 xn = (xv + yv * inv1 * pw) * scale_val;
  *reinterpret_cast<device float4*>(x_out + base + k0) = xn;
  float ss2 = simd_sum(dot(xn, xn));
  if (lane == 0u) partial2[sg] = ss2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total2 = (partial2[0] + partial2[1]) + (partial2[2] + partial2[3]);
  const float inv2 = metal::precise::rsqrt(total2 * (1.0f / 512.0f) + eps);
  const float4 nw = float4(float(next_w[k0]), float(next_w[k0 + 1u]), float(next_w[k0 + 2u]), float(next_w[k0 + 3u]));
  *reinterpret_cast<device half4*>(norm_out + base + k0) = half4(clamp(xn * inv2 * nw, -65504.0f, 65504.0f));
} else {
  float ss1 = 0.0f;
  for (uint i = tid; i < d_u; i += 128u) {
    const float v = y[base + i];
    ss1 += v * v;
  }
  ss1 = simd_sum(ss1);
  if (lane == 0u) partial1[sg] = ss1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total1 = (partial1[0] + partial1[1]) + (partial1[2] + partial1[3]);
  const float inv1 = metal::precise::rsqrt(total1 / float(d_u) + eps);
  float ss2 = 0.0f;
  for (uint i = tid; i < d_u; i += 128u) {
    const float xn = (x_in[base + i] + y[base + i] * inv1 * float(post_w[i])) * scale_val;
    x_out[base + i] = xn;
    ss2 += xn * xn;
  }
  ss2 = simd_sum(ss2);
  if (lane == 0u) partial2[sg] = ss2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total2 = (partial2[0] + partial2[1]) + (partial2[2] + partial2[3]);
  const float inv2 = metal::precise::rsqrt(total2 / float(d_u) + eps);
  for (uint i = tid; i < d_u; i += 128u) {
    norm_out[base + i] = half(clamp(x_out[base + i] * inv2 * float(next_w[i]), -65504.0f, 65504.0f));
  }
}

#elif defined(EG2_NORM_RESID_F16)
// Register-resident fused post-RMSNorm + residual add -> writes x_out (F32) and x_f16 (F16).
// Grid: [rows * 128, 1, 1], Group: [128, 1, 1].
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
if (row >= uint(rows)) return;

const uint d_u = uint(dim);
const size_t base = size_t(row) * size_t(d_u);
threadgroup float partial[4];

if (d_u == 512u) {
  const uint k0 = tid << 2u;
  const float4 yv = *reinterpret_cast<const device float4*>(y + base + k0);
  const float4 xv = *reinterpret_cast<const device float4*>(x_in + base + k0);
  float ss = simd_sum(dot(yv, yv));
  if (lane == 0u) partial[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const float inv = metal::precise::rsqrt(total * (1.0f / 512.0f) + eps);
  const float4 pw = float4(float(post_w[k0]), float(post_w[k0 + 1u]), float(post_w[k0 + 2u]), float(post_w[k0 + 3u]));
  const float4 xn = xv + yv * inv * pw;
  *reinterpret_cast<device float4*>(x_out + base + k0) = xn;
  *reinterpret_cast<device half4*>(x_f16 + base + k0) = half4(clamp(xn, -65504.0f, 65504.0f));
} else {
  float ss = 0.0f;
  for (uint i = tid; i < d_u; i += 128u) {
    const float v = y[base + i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) partial[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const float inv = metal::precise::rsqrt(total / float(d_u) + eps);
  for (uint i = tid; i < d_u; i += 128u) {
    const float xn = x_in[base + i] + y[base + i] * inv * float(post_w[i]);
    x_out[base + i] = xn;
    x_f16[base + i] = half(clamp(xn, -65504.0f, 65504.0f));
  }
}

#elif defined(EG2_GEGLU_SPLIT)
// Fused GeGLU on stacked [rows, 2 * inter] F32 output -> [rows, inter] F16 output (used for M > 32).
const uint col = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (col >= uint(inter) || row >= uint(rows)) return;
const size_t base = size_t(row) * size_t(inter) * 2u;
const float u = gate_up[base + col];
const float v = gate_up[base + size_t(inter) + col];
const float inner = clamp(0.7978845608028654f * fma(0.044715f * u * u, u, u), -15.0f, 15.0f);
const float g = 0.5f * u * (1.0f + metal::precise::tanh(inner));
out[size_t(row) * size_t(inter) + col] = half(clamp(g * v, -65504.0f, 65504.0f));
#endif
