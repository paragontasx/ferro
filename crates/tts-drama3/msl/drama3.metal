// Clean-room Metal shaders for Fish Audio Drama 3 (Qwen3.5-MoE backbone, 13-block Audio MTP
// Tower, and causal 44.1 kHz Fish S1 DAC codec). Written from scratch for Ferro (hivengine).
#pragma clang fp contract(off)

// 1. RMSNorm with F32 weight: out[r, c] = OutT(x[r, c] * rsqrt(mean(x^2) + eps) * w[c]).
#if defined(DRAMA3_RMS_NORM)
const uint r = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint n_threads = threads_per_threadgroup.x;
const uint d = uint(dim);
if (r >= uint(rows)) return;

const size_t base = size_t(r) * size_t(d);
float sum_sq = 0.0f;
for (uint c = tid; c < d; c += n_threads) {
  const float v = float(x[base + c]);
  sum_sq += v * v;
}
threadgroup float shared_sum[256];
shared_sum[tid] = sum_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = n_threads >> 1u; s > 0u; s >>= 1u) {
  if (tid < s) shared_sum[tid] += shared_sum[tid + s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float inv_rms = rsqrt(shared_sum[0] / float(d) + eps);
for (uint c = tid; c < d; c += n_threads) {
  const float v = float(x[base + c]) * inv_rms * w[c];
  out[base + c] = static_cast<OutT>(v);
}

// 2. Causal depthwise Conv1d (kernel=4) + SiLU for Gated DeltaNet with 3-slot rolling state.
//    qkv_raw: [rows, conv_dim], conv_w: [conv_dim, 4] F32, conv_state: [3, conv_dim] F32 (in-place).
#elif defined(DRAMA3_DN_CONV_SILU)
const uint c = thread_position_in_grid.x;
const uint cd = uint(conv_dim);
const uint nr = uint(rows);
if (c >= cd) return;

float h0 = conv_state[size_t(0u) * size_t(cd) + size_t(c)];
float h1 = conv_state[size_t(1u) * size_t(cd) + size_t(c)];
float h2 = conv_state[size_t(2u) * size_t(cd) + size_t(c)];
const float w0 = conv_w[size_t(c) * 4u + 0u];
const float w1 = conv_w[size_t(c) * 4u + 1u];
const float w2 = conv_w[size_t(c) * 4u + 2u];
const float w3 = conv_w[size_t(c) * 4u + 3u];

for (uint t = 0u; t < nr; ++t) {
  const float x_t = float(qkv_raw[size_t(t) * size_t(cd) + size_t(c)]);
  const float y = h0 * w0 + h1 * w1 + h2 * w2 + x_t * w3;
  qkv_act[size_t(t) * size_t(cd) + size_t(c)] = y / (1.0f + exp(-y));
  h0 = h1;
  h1 = h2;
  h2 = x_t;
}
conv_state[size_t(0u) * size_t(cd) + size_t(c)] = h0;
conv_state[size_t(1u) * size_t(cd) + size_t(c)] = h1;
conv_state[size_t(2u) * size_t(cd) + size_t(c)] = h2;

// 3. Gated DeltaNet recurrence (Dk=128, Dv=128, Hk=16, Hv=32).
//    256 threads (8 simdgroups) per threadgroup; each simdgroup owns 4 consecutive `dv` rows,
//    so 1 TG owns 32 `dv` rows (4 TGs per `hv`), sharing normalized Q/K/decay/beta in TG memory
//    and reading/writing S[hv, dv, dk] in coalesced 128-bit `float4` (512-byte/simdgroup) bursts.
//    Launch: grid = [4 * 256, v_heads, 1], group = [256, 1, 1].
#elif defined(DRAMA3_DN_RECURRENCE)
const uint tg_x = threadgroup_position_in_grid.x;
const uint hv = threadgroup_position_in_grid.y;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;  // 0..31, owns 4 dims along Dk=128
const uint n_hk = uint(k_heads);
const uint n_hv = uint(v_heads);
const uint nr = uint(rows);
const uint cd = uint(conv_dim);
const uint dv0 = tg_x * 32u + sg * 4u;
if (dv0 >= 128u || hv >= n_hv) return;

const uint hk = hv / (n_hv / n_hk);
const uint q_off4 = (hk * 128u) >> 2u;
const uint k_off4 = (n_hk * 128u + hk * 128u) >> 2u;
const uint v_off4 = (n_hk * 256u + hv * 128u + dv0) >> 2u;
const uint cd4 = cd >> 2u;

device float4* state_s4 = reinterpret_cast<device float4*>(state_s);
const device float4* qkv4 = reinterpret_cast<const device float4*>(qkv_act);

const size_t s_head4 = size_t(hv) * 128u * 32u;
float4 s0 = state_s4[s_head4 + size_t(dv0 + 0u) * 32u + size_t(lane)];
float4 s1 = state_s4[s_head4 + size_t(dv0 + 1u) * 32u + size_t(lane)];
float4 s2 = state_s4[s_head4 + size_t(dv0 + 2u) * 32u + size_t(lane)];
float4 s3 = state_s4[s_head4 + size_t(dv0 + 3u) * 32u + size_t(lane)];

const float neg_exp_a = -exp(a_log[hv]);
const float dt_b = dt_bias[hv];
const float q_scale = rsqrt(128.0f);

threadgroup float4 tg_q[32];
threadgroup float4 tg_k[32];
threadgroup float tg_dec_bt[2];

for (uint t = 0u; t < nr; ++t) {
  const size_t row4 = size_t(t) * size_t(cd4);
  if (sg == 0u) {
    const float4 qr = qkv4[row4 + size_t(q_off4) + size_t(lane)];
    const float q_ss = simd_sum(qr.x * qr.x + qr.y * qr.y + qr.z * qr.z + qr.w * qr.w);
    const float q_inv = rsqrt(q_ss + 1e-6f) * q_scale;
    tg_q[lane] = qr * q_inv;
  } else if (sg == 1u) {
    const float4 kr = qkv4[row4 + size_t(k_off4) + size_t(lane)];
    const float k_ss = simd_sum(kr.x * kr.x + kr.y * kr.y + kr.z * kr.z + kr.w * kr.w);
    const float k_inv = rsqrt(k_ss + 1e-6f);
    tg_k[lane] = kr * k_inv;
  } else if (sg == 2u && lane == 0u) {
    const size_t ab_idx = size_t(t) * size_t(n_hv) + size_t(hv);
    const float ax = float(a_in[ab_idx]) + dt_b;
    const float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
    tg_dec_bt[0] = exp(neg_exp_a * sp);
    tg_dec_bt[1] = 1.0f / (1.0f + exp(-float(b_in[ab_idx])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float4 qv = tg_q[lane];
  const float4 kv = tg_k[lane];
  const float decay = tg_dec_bt[0];
  const float bt = tg_dec_bt[1];
  const float4 vv = qkv4[row4 + size_t(v_off4)];

  s0 *= decay;
  s1 *= decay;
  s2 *= decay;
  s3 *= decay;

  const float d0 = (vv.x - simd_sum(s0.x * kv.x + s0.y * kv.y + s0.z * kv.z + s0.w * kv.w)) * bt;
  const float d1 = (vv.y - simd_sum(s1.x * kv.x + s1.y * kv.y + s1.z * kv.z + s1.w * kv.w)) * bt;
  const float d2 = (vv.z - simd_sum(s2.x * kv.x + s2.y * kv.y + s2.z * kv.z + s2.w * kv.w)) * bt;
  const float d3 = (vv.w - simd_sum(s3.x * kv.x + s3.y * kv.y + s3.z * kv.z + s3.w * kv.w)) * bt;

  s0 += kv * d0;
  s1 += kv * d1;
  s2 += kv * d2;
  s3 += kv * d3;

  const float y0 = simd_sum(s0.x * qv.x + s0.y * qv.y + s0.z * qv.z + s0.w * qv.w);
  const float y1 = simd_sum(s1.x * qv.x + s1.y * qv.y + s1.z * qv.z + s1.w * qv.w);
  const float y2 = simd_sum(s2.x * qv.x + s2.y * qv.y + s2.z * qv.z + s2.w * qv.w);
  const float y3 = simd_sum(s3.x * qv.x + s3.y * qv.y + s3.z * qv.z + s3.w * qv.w);

  const size_t y_base = (size_t(t) * size_t(n_hv) + size_t(hv)) * 128u + size_t(dv0);
  if (lane == 0u) y_out[y_base + 0u] = y0;
  else if (lane == 1u) y_out[y_base + 1u] = y1;
  else if (lane == 2u) y_out[y_base + 2u] = y2;
  else if (lane == 3u) y_out[y_base + 3u] = y3;

  if (nr > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

state_s4[s_head4 + size_t(dv0 + 0u) * 32u + size_t(lane)] = s0;
state_s4[s_head4 + size_t(dv0 + 1u) * 32u + size_t(lane)] = s1;
state_s4[s_head4 + size_t(dv0 + 2u) * 32u + size_t(lane)] = s2;
state_s4[s_head4 + size_t(dv0 + 3u) * 32u + size_t(lane)] = s3;

// 4. Gated RMSNorm for DeltaNet output: out[t, hv, d] = OutT(RMSNorm(y[t, hv, :], w) * silu(z[t, hv, d])).
#elif defined(DRAMA3_DN_NORM_GATE)
const uint hv = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint n_hv = uint(v_heads);
const uint d = uint(v_dim);
if (hv >= n_hv || t >= uint(rows)) return;

const size_t base = (size_t(t) * size_t(n_hv) + size_t(hv)) * size_t(d);
float ss = 0.0f;
for (uint i = tid; i < d; i += threads_per_threadgroup.x) {
  const float v = y_in[base + i];
  ss += v * v;
}
threadgroup float sh[128];
sh[tid] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = threads_per_threadgroup.x >> 1u; s > 0u; s >>= 1u) {
  if (tid < s) sh[tid] += sh[tid + s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float inv = rsqrt(sh[0] / float(d) + eps);
for (uint i = tid; i < d; i += threads_per_threadgroup.x) {
  const float yn = y_in[base + i] * inv * norm_w[i];
  const float zv = float(z_in[base + i]);
  const float zg = zv / (1.0f + exp(-zv));
  out[base + i] = static_cast<OutT>(yn * zg);
}

// 5. Backbone Full GQA Q/K RMSNorm + NeoX Partial RoPE + KV cache write.
//    q_gate: [T, n_q, 2*hd] (per-head interleaved [Q, gate]), k_in/v_in: [T, n_kv, hd].
#elif defined(DRAMA3_BB_QK_ROPE_KV)
const uint h = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint nq = uint(n_q_heads);
const uint nkv = uint(n_kv_heads);
const uint hd = uint(head_dim);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
if (t >= uint(rows) || h >= nq + nkv) return;

const uint pos = uint(pos_offset) + t;
threadgroup float buf[256];
threadgroup float sh[256];

if (h < nq) {
  const size_t src = (size_t(t) * size_t(nq) + size_t(h)) * size_t(2u * hd);
  const size_t dst = (size_t(t) * size_t(nq) + size_t(h)) * size_t(hd);
  float ss = 0.0f;
  if (tid < hd) {
    const float qv = float(q_gate[src + tid]);
    buf[tid] = qv;
    ss = qv * qv;
    gate_out[dst + tid] = q_gate[src + hd + tid];
  }
  sh[tid] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv = rsqrt(sh[0] / float(hd) + eps);
  if (tid < hd) buf[tid] = buf[tid] * inv * q_norm_w[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < hd) {
    float val = buf[tid];
    if (tid < rdim) {
      const uint pair = (tid < half_r) ? tid : (tid - half_r);
      const float freq = float(pos) / pow(rope_theta, float(2u * pair) / float(rdim));
      const float c = cos(freq);
      const float sn = sin(freq);
      const float x1 = buf[pair];
      const float x2 = buf[pair + half_r];
      val = (tid < half_r) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
    }
    q_out[dst + tid] = val;
  }
} else {
  const uint kh = h - nq;
  const size_t src = (size_t(t) * size_t(nkv) + size_t(kh)) * size_t(hd);
  const size_t dst = (size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd);
  float ss = 0.0f;
  if (tid < hd) {
    const float kv = float(k_in[src + tid]);
    buf[tid] = kv;
    ss = kv * kv;
    v_cache[dst + tid] = static_cast<KvT>(float(v_in[src + tid]));
  }
  sh[tid] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv = rsqrt(sh[0] / float(hd) + eps);
  if (tid < hd) buf[tid] = buf[tid] * inv * k_norm_w[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < hd) {
    float val = buf[tid];
    if (tid < rdim) {
      const uint pair = (tid < half_r) ? tid : (tid - half_r);
      const float freq = float(pos) / pow(rope_theta, float(2u * pair) / float(rdim));
      const float c = cos(freq);
      const float sn = sin(freq);
      const float x1 = buf[pair];
      const float x2 = buf[pair + half_r];
      val = (tid < half_r) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
    }
    k_cache[dst + tid] = static_cast<KvT>(val);
  }
}

// 6. Audio Tower Q/K RMSNorm + INTERLEAVED Partial RoPE + KV cache write.
//    wqkv: [T, 2*q_dim + 2*kv_dim] packed as [Q (q_dim) | gate (q_dim) | K (kv_dim) | V (kv_dim)].
#elif defined(DRAMA3_TW_QK_ROPE_KV)
const uint h = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint nq = uint(n_q_heads);
const uint nkv = uint(n_kv_heads);
const uint hd = uint(head_dim);
const uint rdim = uint(rotary_dim);
if (t >= uint(rows) || h >= nq + nkv) return;

const uint q_total = nq * hd;
const uint kv_total = nkv * hd;
const uint row_stride = 2u * q_total + 2u * kv_total;
const uint pos = uint(pos_offset) + t;
threadgroup float buf[256];
threadgroup float sh[256];

if (h < nq) {
  const size_t row_base = size_t(t) * size_t(row_stride);
  const size_t dst = (size_t(t) * size_t(nq) + size_t(h)) * size_t(hd);
  float ss = 0.0f;
  if (tid < hd) {
    const float qv = float(wqkv[row_base + size_t(h) * size_t(hd) + tid]);
    buf[tid] = qv;
    ss = qv * qv;
    gate_out[dst + tid] = wqkv[row_base + size_t(q_total) + size_t(h) * size_t(hd) + tid];
  }
  sh[tid] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv = rsqrt(sh[0] / float(hd) + eps);
  if (tid < hd) buf[tid] = buf[tid] * inv * q_norm_w[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < hd) {
    float val = buf[tid];
    if (tid < rdim) {
      const uint pair = tid >> 1u;
      const float freq = float(pos) / pow(rope_theta, float(2u * pair) / float(rdim));
      const float c = cos(freq);
      const float sn = sin(freq);
      const float x0 = buf[2u * pair];
      const float x1 = buf[2u * pair + 1u];
      val = ((tid & 1u) == 0u) ? (x0 * c - x1 * sn) : (x1 * c + x0 * sn);
    }
    q_out[dst + tid] = val;
  }
} else {
  const uint kh = h - nq;
  const size_t row_base = size_t(t) * size_t(row_stride);
  const size_t dst = (size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd);
  float ss = 0.0f;
  if (tid < hd) {
    const float kv = float(wqkv[row_base + size_t(2u * q_total) + size_t(kh) * size_t(hd) + tid]);
    buf[tid] = kv;
    ss = kv * kv;
    v_cache[dst + tid] = static_cast<KvT>(float(wqkv[row_base + size_t(2u * q_total + kv_total) + size_t(kh) * size_t(hd) + tid]));
  }
  sh[tid] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv = rsqrt(sh[0] / float(hd) + eps);
  if (tid < hd) buf[tid] = buf[tid] * inv * k_norm_w[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < hd) {
    float val = buf[tid];
    if (tid < rdim) {
      const uint pair = tid >> 1u;
      const float freq = float(pos) / pow(rope_theta, float(2u * pair) / float(rdim));
      const float c = cos(freq);
      const float sn = sin(freq);
      const float x0 = buf[2u * pair];
      const float x1 = buf[2u * pair + 1u];
      val = ((tid & 1u) == 0u) ? (x0 * c - x1 * sn) : (x1 * c + x0 * sn);
    }
    k_cache[dst + tid] = static_cast<KvT>(val);
  }
}

// 7. Causal FlashDecoding GQA Attention + Sigmoid Output Gate (Backbone Full-Attn & 13 Tower layers).
//    256 threads (8 simdgroups) per (q_head, query_row): each simdgroup splits KV positions
//    strided by 8 with vectorized `vec<KvT, 4>` loads, then all 256 threads merge in parallel.
//    Launch: grid = [n_q_heads * 256, rows, 1], group = [256, 1, 1].
#elif defined(DRAMA3_GQA_ATTN_GATE)
const uint qh = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nq = uint(n_q_heads);
const uint nkv = uint(n_kv_heads);
const uint hd = uint(head_dim);
if (qh >= nq || t >= uint(rows)) return;

const uint kh = qh / (nq / nkv);
const uint q_pos = uint(pos_offset) + t;
const uint k_end = q_pos + 1u;
const size_t q_base = (size_t(t) * size_t(nq) + size_t(qh)) * size_t(hd);

threadgroup float tg_m[8];
threadgroup float tg_l[8];
threadgroup float tg_acc[2048];  // 8 simdgroups * 256 dims

float m_loc = -1e30f;
float l_loc = 0.0f;

if (hd == 256u) {
  const device float4* q4 = reinterpret_cast<const device float4*>(q_in + q_base);
  const float4 qv0 = q4[lane * 2u + 0u] * scale;
  const float4 qv1 = q4[lane * 2u + 1u] * scale;
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);

  const device vec<KvT, 4>* kc4 = reinterpret_cast<const device vec<KvT, 4>*>(k_cache);
  const device vec<KvT, 4>* vc4 = reinterpret_cast<const device vec<KvT, 4>*>(v_cache);

  for (uint kp = sg; kp < k_end; kp += 8u) {
    const size_t kv_base4 = (size_t(kp) * size_t(nkv) + size_t(kh)) * 64u;
    const float4 kv0 = float4(kc4[kv_base4 + size_t(lane) * 2u + 0u]);
    const float4 kv1 = float4(kc4[kv_base4 + size_t(lane) * 2u + 1u]);
    const float dot_v = (qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w)
                      + (qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w);
    const float score = simd_sum(dot_v);
    const float m_new = max(m_loc, score);
    const float alpha = exp(m_loc - m_new);
    const float p = exp(score - m_new);
    l_loc = l_loc * alpha + p;
    const float4 vv0 = float4(vc4[kv_base4 + size_t(lane) * 2u + 0u]);
    const float4 vv1 = float4(vc4[kv_base4 + size_t(lane) * 2u + 1u]);
    acc0 = acc0 * alpha + vv0 * p;
    acc1 = acc1 * alpha + vv1 * p;
    m_loc = m_new;
  }

  const uint dst_off = sg * 256u + lane * 8u;
  tg_acc[dst_off + 0u] = acc0.x;
  tg_acc[dst_off + 1u] = acc0.y;
  tg_acc[dst_off + 2u] = acc0.z;
  tg_acc[dst_off + 3u] = acc0.w;
  tg_acc[dst_off + 4u] = acc1.x;
  tg_acc[dst_off + 5u] = acc1.y;
  tg_acc[dst_off + 6u] = acc1.z;
  tg_acc[dst_off + 7u] = acc1.w;
} else {
  const uint d_per = hd / 32u;
  float qv[8];
  float acc[8];
  for (uint i = 0u; i < d_per; ++i) {
    qv[i] = q_in[q_base + size_t(lane) * d_per + i] * scale;
    acc[i] = 0.0f;
  }
  for (uint kp = sg; kp < k_end; kp += 8u) {
    const size_t kv_base = (size_t(kp) * size_t(nkv) + size_t(kh)) * size_t(hd);
    float dot_v = 0.0f;
    for (uint i = 0u; i < d_per; ++i) {
      dot_v += qv[i] * float(k_cache[kv_base + size_t(lane) * d_per + i]);
    }
    const float score = simd_sum(dot_v);
    const float m_new = max(m_loc, score);
    const float alpha = exp(m_loc - m_new);
    const float p = exp(score - m_new);
    l_loc = l_loc * alpha + p;
    for (uint i = 0u; i < d_per; ++i) {
      acc[i] = acc[i] * alpha + p * float(v_cache[kv_base + size_t(lane) * d_per + i]);
    }
    m_loc = m_new;
  }
  const uint dst_off = sg * 256u + lane * d_per;
  for (uint i = 0u; i < d_per; ++i) {
    tg_acc[dst_off + i] = acc[i];
  }
}

if (lane == 0u) {
  tg_m[sg] = m_loc;
  tg_l[sg] = l_loc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < hd) {
  float m_glob = -1e30f;
  for (uint s = 0u; s < 8u; ++s) {
    if (tg_l[s] > 0.0f) m_glob = max(m_glob, tg_m[s]);
  }
  float l_glob = 0.0f;
  float num = 0.0f;
  for (uint s = 0u; s < 8u; ++s) {
    if (tg_l[s] > 0.0f) {
      const float w = exp(tg_m[s] - m_glob);
      l_glob += tg_l[s] * w;
      num += tg_acc[s * 256u + tid] * w;
    }
  }
  const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
  const float g = float(gate_in[q_base + tid]);
  const float sig = 1.0f / (1.0f + exp(-g));
  out[q_base + tid] = static_cast<OutT>(num * inv_l * sig);
}

// 8. Parallel Softmax + Top-K renormalized MoE Router (`top_k <= 16`, `num_experts <= 512`).
//    All 256 threads keep experts in registers and extract top-K via parallel simd_shuffle_down
//    argmax (zero serial thread-0 scan over `num_experts`).
#elif defined(DRAMA3_MOE_TOPK)
const uint r = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint ne = uint(num_experts);
const uint tk = uint(top_k);
if (r >= uint(rows)) return;

const size_t base = size_t(r) * size_t(ne);
const uint e0 = tid;
const uint e1 = tid + 256u;
float v0 = (e0 < ne) ? float(logits[base + size_t(e0)]) : -INFINITY;
float v1 = (e1 < ne) ? float(logits[base + size_t(e1)]) : -INFINITY;

threadgroup float tg_f[8];
threadgroup uint tg_i[8];

float lmax = simd_max(max(v0, v1));
if (lane == 0u) tg_f[sg] = lmax;
threadgroup_barrier(mem_flags::mem_threadgroup);
float mx = tg_f[0];
for (uint s = 1u; s < 8u; ++s) mx = max(mx, tg_f[s]);

const float ex0 = (e0 < ne) ? exp(v0 - mx) : 0.0f;
const float ex1 = (e1 < ne) ? exp(v1 - mx) : 0.0f;
const float lsum = simd_sum(ex0 + ex1);
if (lane == 0u) tg_f[sg] = lsum;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot_s = 0.0f;
for (uint s = 0u; s < 8u; ++s) tot_s += tg_f[s];
const float inv_s = 1.0f / max(tot_s, 1e-12f);

float p0 = (e0 < ne) ? (ex0 * inv_s) : -1.0f;
float p1 = (e1 < ne) ? (ex1 * inv_s) : -1.0f;

uint sel_ids[16];
float sel_ws[16];
float wsum = 0.0f;

for (uint k = 0u; k < tk; ++k) {
  float bv = p0;
  uint bi = e0;
  if (p1 > bv) {
    bv = p1;
    bi = e1;
  }
#pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0u) {
    tg_f[sg] = bv;
    tg_i[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float gv = tg_f[0];
  uint gi = tg_i[0];
#pragma unroll
  for (uint s = 1u; s < 8u; ++s) {
    if (tg_f[s] > gv || (tg_f[s] == gv && tg_i[s] < gi)) {
      gv = tg_f[s];
      gi = tg_i[s];
    }
  }
  if (gi == e0) p0 = -1.0f;
  if (gi == e1) p1 = -1.0f;
  if (tid == 0u) {
    sel_ids[k] = gi;
    sel_ws[k] = gv;
    wsum += gv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid == 0u) {
  const float inv_w = (norm_topk != 0u && wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
  const size_t ob = size_t(r) * size_t(tk);
  for (uint k = 0u; k < tk; ++k) {
    out_ids[ob + k] = sel_ids[k];
    out_weights[ob + k] = sel_ws[k] * inv_w;
  }
}

// 9. SwiGLU for two separate buffers: out[i] = OutT(silu(gate[i]) * up[i]).
#elif defined(DRAMA3_SWIGLU_2IN)
const uint idx = thread_position_in_grid.x;
if (idx >= uint(n_elems)) return;
const float g = float(gate_in[idx]);
const float u = float(up_in[idx]);
out[idx] = static_cast<OutT>((g / (1.0f + exp(-g))) * u);

// 10. Combine top-K routed expert outputs + sigmoid-gated shared expert + residual.
#elif defined(DRAMA3_MOE_COMBINE)
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint d = uint(dim);
const uint tk = uint(top_k);
if (c >= d || r >= uint(rows)) return;

const size_t row_off = size_t(r) * size_t(d) + size_t(c);
float acc = float(residual[row_off]);
const float sh_g = 1.0f / (1.0f + exp(-float(shared_gate[r])));
acc += sh_g * float(shared_out[row_off]);
for (uint k = 0u; k < tk; ++k) {
  const float w = expert_weights[size_t(r) * size_t(tk) + size_t(k)];
  const float v = float(routed_out[(size_t(r) * size_t(tk) + size_t(k)) * size_t(d) + size_t(c)]);
  acc += w * v;
}
out[row_off] = static_cast<OutT>(acc);

// 11. Tower dual-RMSNorm + concat: out[r, 0..d] = RMSNorm(e, enorm), out[r, d..2d] = RMSNorm(h, hnorm).
#elif defined(DRAMA3_TOWER_EH_CAT)
const uint r = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint n_threads = threads_per_threadgroup.x;
const uint d = uint(dim);
if (r >= uint(rows)) return;

const size_t base = size_t(r) * size_t(d);
const size_t obase = size_t(r) * size_t(2u * d);
float ss_e = 0.0f;
float ss_h = 0.0f;
for (uint c = tid; c < d; c += n_threads) {
  const float ev = float(e_in[base + c]);
  const float hv = float(h_in[base + c]);
  ss_e += ev * ev;
  ss_h += hv * hv;
}
threadgroup float sh_e[256];
threadgroup float sh_h[256];
sh_e[tid] = ss_e;
sh_h[tid] = ss_h;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = n_threads >> 1u; s > 0u; s >>= 1u) {
  if (tid < s) {
    sh_e[tid] += sh_e[tid + s];
    sh_h[tid] += sh_h[tid + s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float inv_e = rsqrt(sh_e[0] / float(d) + eps);
const float inv_h = rsqrt(sh_h[0] / float(d) + eps);
for (uint c = tid; c < d; c += n_threads) {
  out[obase + c] = static_cast<OutT>(float(e_in[base + c]) * inv_e * enorm_w[c]);
  out[obase + d + c] = static_cast<OutT>(float(h_in[base + c]) * inv_h * hnorm_w[c]);
}

// 12. Residual add: out[i] = OutT(a[i] + b[i]).
#elif defined(DRAMA3_ADD_RES)
const uint i = thread_position_in_grid.x;
if (i >= uint(n_elems)) return;
out[i] = static_cast<OutT>(float(a[i]) + float(b[i]));

// 13. Fish DAC Snake1d: out[c, t] = x[c, t] + sin^2(alpha[c] * x[c, t]) / (alpha[c] + 1e-9).
#elif defined(DRAMA3_DAC_SNAKE1D)
const uint t = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
const uint tl = uint(t_len);
if (t >= tl || c >= uint(channels)) return;
const size_t idx = size_t(c) * size_t(tl) + size_t(t);
const float xv = x[idx];
const float a = alpha[c];
const float s = sin(a * xv);
out[idx] = xv + (s * s) / (a + 1e-9f);

// 14. Fish DAC Causal Conv1d (NCL layout `[C, T]`, F32, supports stride, dilation, groups, and left history).
//     Weight layout: PyTorch `[C_out, C_in / groups, K]`.
#elif defined(DRAMA3_DAC_CONV1D)
const uint t_out = thread_position_in_grid.x;
const uint co = thread_position_in_grid.y;
const uint tout = uint(out_len);
const uint cout = uint(c_out);
if (t_out >= tout || co >= cout) return;

const uint cin = uint(c_in);
const uint grp = uint(groups);
const uint cin_g = cin / grp;
const uint cout_g = cout / grp;
const uint g = co / cout_g;
const uint ci_start = g * cin_g;
const uint ks = uint(k_size);
const uint st = uint(stride);
const uint dil = uint(dilation);
const uint pl = uint(pad_left);
const uint tin = uint(in_len);
const uint hlen = uint(hist_len);

float acc = bias[co];
const size_t w_base = size_t(co) * size_t(cin_g) * size_t(ks);
for (uint ci_l = 0u; ci_l < cin_g; ++ci_l) {
  const uint ci = ci_start + ci_l;
  const size_t x_row = size_t(ci) * size_t(tin);
  const size_t h_row = size_t(ci) * size_t(hlen);
  const size_t w_row = w_base + size_t(ci_l) * size_t(ks);
  for (uint ki = 0u; ki < ks; ++ki) {
    const int pos = int(t_out * st + ki * dil) - int(pl);
    float xv = 0.0f;
    if (pos >= 0) {
      if (uint(pos) < tin) xv = x[x_row + size_t(pos)];
    } else if (hlen > 0u) {
      const int hi = int(hlen) + pos;
      if (hi >= 0 && uint(hi) < hlen) xv = hist[h_row + size_t(hi)];
    }
    acc += xv * weight[w_row + size_t(ki)];
  }
}
out[size_t(co) * size_t(tout) + size_t(t_out)] = acc;

// 15. Fish DAC ConvTranspose1d (NCL layout `[C, T]`, F32, causal streaming with overlap-add).
//     Weight layout: PyTorch `[C_in, C_out, K]`. Computes full length `T_full = (T_in - 1)*stride + K`.
#elif defined(DRAMA3_DAC_CONV_TRANSPOSE1D)
const uint t_out = thread_position_in_grid.x;
const uint co = thread_position_in_grid.y;
const uint tout = uint(out_len);
const uint cout = uint(c_out);
if (t_out >= tout || co >= cout) return;

const uint cin = uint(c_in);
const uint ks = uint(k_size);
const uint st = uint(stride);
const uint tin = uint(in_len);

float acc = bias[co];
for (uint ki = 0u; ki < ks; ++ki) {
  if (t_out < ki) continue;
  const uint rem = t_out - ki;
  if ((rem % st) != 0u) continue;
  const uint ti = rem / st;
  if (ti >= tin) continue;
  for (uint ci = 0u; ci < cin; ++ci) {
    const float xv = x[size_t(ci) * size_t(tin) + size_t(ti)];
    const float wv = weight[(size_t(ci) * size_t(cout) + size_t(co)) * size_t(ks) + size_t(ki)];
    acc += xv * wv;
  }
}
out[size_t(co) * size_t(tout) + size_t(t_out)] = acc;

// 16. Fish DAC Windowed Causal Attention (head_dim=64, n_head=16, F32, precomputed freqs_cis).
//     qkv: [T_new, 3 * dim] (NLC), k_cache/v_cache: [T_total, dim] (NLC, pre-RoPE K!).
//     freqs_cis: [T_total, 32, 2] covering positions [0..T_total) of the cache+chunk window.
#elif defined(DRAMA3_DAC_WIN_ATTN)
const uint h = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;  // 0..31 -> pair (2*lane, 2*lane+1) of head_dim=64
const uint nh = uint(n_heads);
const uint tn = uint(t_new);
const uint cached = uint(t_cached);
const uint total = cached + tn;
const uint win = uint(window_size);
if (h >= nh || t >= tn) return;

const uint dim = nh * 64u;
const uint q_pos = cached + t;
const uint k_start = (win > 0u && q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;

// Read Q[t, h, 2*lane..2*lane+1] and apply freqs_cis[q_pos, lane].
const size_t q_base = size_t(t) * size_t(3u * dim) + size_t(h) * 64u + size_t(lane) * 2u;
const float q0_r = qkv[q_base];
const float q1_r = qkv[q_base + 1u];
const float qc = freqs_cis[(size_t(q_pos) * 32u + size_t(lane)) * 2u];
const float qs = freqs_cis[(size_t(q_pos) * 32u + size_t(lane)) * 2u + 1u];
const float q0 = (q0_r * qc - q1_r * qs) * 0.125f;  // 1 / sqrt(64) = 0.125
const float q1 = (q1_r * qc + q0_r * qs) * 0.125f;

float acc0 = 0.0f;
float acc1 = 0.0f;
float m_max = -1e30f;
float l_sum = 0.0f;

for (uint kp = k_start; kp <= q_pos; ++kp) {
  const size_t kv_base = size_t(kp) * size_t(dim) + size_t(h) * 64u + size_t(lane) * 2u;
  const float k0_r = k_cache[kv_base];
  const float k1_r = k_cache[kv_base + 1u];
  const float kc = freqs_cis[(size_t(kp) * 32u + size_t(lane)) * 2u];
  const float ks = freqs_cis[(size_t(kp) * 32u + size_t(lane)) * 2u + 1u];
  const float k0 = k0_r * kc - k1_r * ks;
  const float k1 = k1_r * kc + k0_r * ks;

  const float score = simd_sum(q0 * k0 + q1 * k1);
  const float m_new = max(m_max, score);
  const float alpha = exp(m_max - m_new);
  const float p = exp(score - m_new);
  l_sum = l_sum * alpha + p;
  acc0 = acc0 * alpha + p * v_cache[kv_base];
  acc1 = acc1 * alpha + p * v_cache[kv_base + 1u];
  m_max = m_new;
}
const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
const size_t ob = size_t(t) * size_t(dim) + size_t(h) * 64u + size_t(lane) * 2u;
out[ob] = acc0 * inv_l;
out[ob + 1u] = acc1 * inv_l;

// 17. Fish DAC LayerScale residual add: out[r, c] = x[r, c] + y[r, c] * gamma[c].
#elif defined(DRAMA3_LAYER_SCALE_ADD)
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint d = uint(dim);
if (c >= d || r >= uint(rows)) return;
const size_t idx = size_t(r) * size_t(d) + size_t(c);
out[idx] = x[idx] + y[idx] * gamma[c];

// 18. Fish DAC LayerNorm (NLC [T, C], eps=1e-6).
#elif defined(DRAMA3_LAYERNORM)
const uint r = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint n_threads = threads_per_threadgroup.x;
const uint d = uint(dim);
if (r >= uint(rows)) return;
const size_t base = size_t(r) * size_t(d);
float sum = 0.0f;
for (uint c = tid; c < d; c += n_threads) sum += x[base + c];
threadgroup float sh[256];
sh[tid] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = n_threads >> 1u; s > 0u; s >>= 1u) {
  if (tid < s) sh[tid] += sh[tid + s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float mean = sh[0] / float(d);
float var = 0.0f;
for (uint c = tid; c < d; c += n_threads) {
  const float diff = x[base + c] - mean;
  var += diff * diff;
}
sh[tid] = var;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = n_threads >> 1u; s > 0u; s >>= 1u) {
  if (tid < s) sh[tid] += sh[tid + s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float inv = rsqrt(sh[0] / float(d) + eps);
for (uint c = tid; c < d; c += n_threads) {
  out[base + c] = (x[base + c] - mean) * inv * w[c] + b[c];
}

// 19. Exact GELU (erf): 0.5 * x * (1 + erf(x / sqrt(2))) with bias add.
#elif defined(DRAMA3_BIAS_GELU)
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint d = uint(dim);
if (c >= d || r >= uint(rows)) return;
const size_t idx = size_t(r) * size_t(d) + size_t(c);
const float v = x[idx] + bias[c];
// Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 1.5e-7).
const float ax = abs(v) * 0.7071067811865475f;
const float t = 1.0f / (1.0f + 0.3275911f * ax);
const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
const float erf_ax = 1.0f - poly * exp(-ax * ax);
const float erf_v = (v >= 0.0f) ? erf_ax : -erf_ax;
out[idx] = 0.5f * v * (1.0f + erf_v);

// 20. Transpose 2D `[R, C]` -> `[C, R]` F32 (NCL <-> NLC for Fish DAC).
#elif defined(DRAMA3_TRANSPOSE_2D)
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
if (c >= uint(cols) || r >= uint(rows)) return;
out[size_t(c) * size_t(rows) + size_t(r)] = x[size_t(r) * size_t(cols) + size_t(c)];

// 21. In-place tanh on F32 array.
#elif defined(DRAMA3_TANH)
const uint i = thread_position_in_grid.x;
if (i >= uint(n_elems)) return;
out[i] = tanh(x[i]);

// 22. Fish DAC bias + LayerScale residual add: out[r, c] = x[r, c] + (y[r, c] + bias[c]) * gamma[c].
#elif defined(DRAMA3_BIAS_LAYER_SCALE_ADD)
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint d = uint(dim);
if (c >= d || r >= uint(rows)) return;
const size_t idx = size_t(r) * size_t(d) + size_t(c);
out[idx] = x[idx] + (y[idx] + bias[c]) * gamma[c];

// 23. Fish DAC causal conv1d rolling history update (NCL): hist_next[c, 0..H) = last H samples of concat(hist[c], x[c]).
#elif defined(DRAMA3_DAC_UPDATE_HIST)
const uint j = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
const uint h = uint(hist_len);
const uint t = uint(in_len);
if (j >= h || c >= uint(channels)) return;
if (t >= h) {
  hist_next[size_t(c) * size_t(h) + size_t(j)] = x[size_t(c) * size_t(t) + size_t(t - h + j)];
} else {
  const uint keep_old = h - t;
  if (j < keep_old) {
    hist_next[size_t(c) * size_t(h) + size_t(j)] = hist[size_t(c) * size_t(h) + size_t(j + t)];
  } else {
    hist_next[size_t(c) * size_t(h) + size_t(j)] = x[size_t(c) * size_t(t) + size_t(j - keep_old)];
  }
}

// 24. Fish DAC streaming CausalConvTranspose1d overlap-add step (handles arbitrary out_len vs ov_len).
//     full: [C, out_len + ov_len], prev_ov: [C, max(ov_len, 1)], bias: [C]
//     y_out: [C, out_len], next_ov: [C, max(ov_len, 1)].
#elif defined(DRAMA3_DAC_OVERLAP_STEP)
const uint t = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
const uint tout = uint(out_len);
const uint ov = uint(ov_len);
const uint tfull = tout + ov;
if (t >= tfull || c >= uint(channels)) return;
const float fv = full[size_t(c) * size_t(tfull) + size_t(t)];
const float prev = (ov > 0u && t < ov) ? prev_ov[size_t(c) * size_t(ov) + size_t(t)] : 0.0f;
if (t < tout) {
  y_out[size_t(c) * size_t(tout) + size_t(t)] = fv + prev;
} else {
  next_ov[size_t(c) * size_t(ov) + size_t(t - tout)] = fv - bias[c] + prev;
}

// 25. Fish DAC append K and V from packed qkv [t_new, 3*dim] into k_cache/v_cache at [t_cached..t_cached+t_new).
#elif defined(DRAMA3_DAC_APPEND_KV)
const uint d = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint dm = uint(dim);
if (d >= dm || t >= uint(t_new)) return;
const size_t src = size_t(t) * size_t(3u * dm);
const size_t dst = size_t(uint(t_cached) + t) * size_t(dm) + size_t(d);
k_cache[dst] = qkv[src + size_t(dm) + size_t(d)];
v_cache[dst] = qkv[src + size_t(2u * dm) + size_t(d)];

// 26. Zero an F32 GPU buffer (for fast state resets without host upload).
#elif defined(DRAMA3_ZERO_F32)
const uint i = thread_position_in_grid.x;
if (i >= uint(n_elems)) return;
out[i] = 0.0f;

// 27. Fish DAC tiled simdgroup_matrix 8x8 Causal Conv1d (`groups == 1`, NCL `[C, T]`, F32) with left `hist`.
//     Weight `w` is pre-repacked into `[K, C_out, C_in]`.
//     Threadgroup: 128 threads (4 simdgroups 2x2) covering a 32x64 (C_out x T_out) tile.
//     Launch: grid = [ceil(out_len / 64) * 128, ceil(c_out / 32), 1], group = [128, 1, 1].
#elif defined(DRAMA3_DAC_CONV1D_TILED)
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;

const uint to_base = threadgroup_position_in_grid.x * 64u;
const uint co_base = threadgroup_position_in_grid.y * 32u;

const uint u_cin = uint(c_in);
const uint u_cout = uint(c_out);
const uint u_tin = uint(in_len);
const uint u_hlen = uint(hist_len);
const uint u_tout = uint(out_len);
const uint u_k = uint(k_size);
const uint u_stride = uint(stride);
const uint u_dil = uint(dilation);
const int i_pad = int(pad_left);
const int i_tin = int(in_len);
const int i_hlen = int(hist_len);

threadgroup float smem[3328];
threadgroup float* As = smem;
threadgroup float* Bs = smem + 1152u;

simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

const bool full_co = (co_base + 32u) <= u_cout;
const bool full_to = (to_base + 64u) <= u_tout;

for (uint kt = 0u; kt < u_k; ++kt) {
  const size_t w_kt_base = size_t(kt) * size_t(u_cout) * size_t(u_cin);
  const int k_off = int(kt * u_dil) - i_pad;
  const int src_base = int(to_base) + k_off;
  const bool fast_x =
      (u_stride == 1u) && full_to && (src_base >= 0) && (src_base + 64 <= i_tin);

  for (uint ci0 = 0u; ci0 < u_cin; ci0 += 32u) {
    const bool full_ci = (ci0 + 32u) <= u_cin;

    if (full_co && full_ci) {
      for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint m = idx >> 5u;
        const uint kk = idx & 31u;
        As[m * 36u + kk] =
            weight[w_kt_base + size_t(co_base + m) * size_t(u_cin) + size_t(ci0 + kk)];
      }
    } else {
      for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint m = idx >> 5u;
        const uint kk = idx & 31u;
        const uint co = co_base + m;
        const uint ci = ci0 + kk;
        float v = 0.0f;
        if (co < u_cout && ci < u_cin) {
          v = weight[w_kt_base + size_t(co) * size_t(u_cin) + size_t(ci)];
        }
        As[m * 36u + kk] = v;
      }
    }

    if (fast_x && full_ci) {
      for (uint idx = tid; idx < 2048u; idx += 128u) {
        const uint kk = idx >> 6u;
        const uint n = idx & 63u;
        Bs[kk * 68u + n] =
            x[size_t(ci0 + kk) * size_t(u_tin) + size_t(src_base + int(n))];
      }
    } else {
      for (uint idx = tid; idx < 2048u; idx += 128u) {
        const uint kk = idx >> 6u;
        const uint n = idx & 63u;
        const uint ci = ci0 + kk;
        const uint to = to_base + n;
        float v = 0.0f;
        if (ci < u_cin && to < u_tout) {
          const int src = int(to * u_stride) + k_off;
          if (src >= 0) {
            if (src < i_tin) {
              v = x[size_t(ci) * size_t(u_tin) + size_t(src)];
            }
          } else if (u_hlen > 0u) {
            const int hi = i_hlen + src;
            if (hi >= 0 && hi < i_hlen) {
              v = hist[size_t(ci) * size_t(u_hlen) + size_t(hi)];
            }
          }
        }
        Bs[kk * 68u + n] = v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint a_row0 = sg_m * 16u;
    const uint b_col0 = sg_n * 32u;
#pragma unroll
    for (uint ks = 0u; ks < 32u; ks += 8u) {
      simdgroup_matrix<float, 8, 8> ma0, ma1;
      simdgroup_matrix<float, 8, 8> mb0, mb1, mb2, mb3;
      simdgroup_load(ma0, As + a_row0 * 36u + ks, 36u);
      simdgroup_load(ma1, As + (a_row0 + 8u) * 36u + ks, 36u);
      simdgroup_load(mb0, Bs + ks * 68u + b_col0, 68u);
      simdgroup_load(mb1, Bs + ks * 68u + b_col0 + 8u, 68u);
      simdgroup_load(mb2, Bs + ks * 68u + b_col0 + 16u, 68u);
      simdgroup_load(mb3, Bs + ks * 68u + b_col0 + 24u, 68u);
      simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
      simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
      simdgroup_multiply_accumulate(acc02, ma0, mb2, acc02);
      simdgroup_multiply_accumulate(acc03, ma0, mb3, acc03);
      simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
      simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
      simdgroup_multiply_accumulate(acc12, ma1, mb2, acc12);
      simdgroup_multiply_accumulate(acc13, ma1, mb3, acc13);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

const uint c_row0 = sg_m * 16u;
const uint c_col0 = sg_n * 32u;
simdgroup_store(acc00, smem + c_row0 * 64u + c_col0, 64u);
simdgroup_store(acc01, smem + c_row0 * 64u + c_col0 + 8u, 64u);
simdgroup_store(acc02, smem + c_row0 * 64u + c_col0 + 16u, 64u);
simdgroup_store(acc03, smem + c_row0 * 64u + c_col0 + 24u, 64u);
simdgroup_store(acc10, smem + (c_row0 + 8u) * 64u + c_col0, 64u);
simdgroup_store(acc11, smem + (c_row0 + 8u) * 64u + c_col0 + 8u, 64u);
simdgroup_store(acc12, smem + (c_row0 + 8u) * 64u + c_col0 + 16u, 64u);
simdgroup_store(acc13, smem + (c_row0 + 8u) * 64u + c_col0 + 24u, 64u);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint idx = tid; idx < 2048u; idx += 128u) {
  const uint m = idx >> 6u;
  const uint n = idx & 63u;
  const uint co = co_base + m;
  const uint to = to_base + n;
  if (co < u_cout && to < u_tout) {
    out[size_t(co) * size_t(u_tout) + size_t(to)] = smem[m * 64u + n] + bias[co];
  }
}

// 28. Fish DAC polyphase simdgroup_matrix 8x8 tiled ConvTranspose1d (`[C_in, T_in] -> [C_out, T_full]`).
//     Weight `weight` is pre-repacked into `[stride, max_taps, C_out, C_in]`.
//     Launch: grid = [ceil(q_len / 64) * 128, ceil(c_out / 32), stride], group = [128, 1, 1].
#elif defined(DRAMA3_DAC_CONV_TRANSPOSE1D_POLY)
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;

const uint q_base = threadgroup_position_in_grid.x * 64u;
const uint co_base = threadgroup_position_in_grid.y * 32u;
const uint phase = threadgroup_position_in_grid.z;

const uint u_cin = uint(c_in);
const uint u_cout = uint(c_out);
const uint u_tin = uint(in_len);
const uint u_tout = uint(out_len);
const uint u_stride = uint(stride);
const uint u_taps = uint(max_taps);
const int i_tin = int(in_len);

threadgroup float smem[3328];
threadgroup float* As = smem;
threadgroup float* Bs = smem + 1152u;

simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

const bool full_co = (co_base + 32u) <= u_cout;
const size_t r_w_base = size_t(phase) * size_t(u_taps) * size_t(u_cout) * size_t(u_cin);

for (uint j = 0u; j < u_taps; ++j) {
  const size_t w_tap_base = r_w_base + size_t(j) * size_t(u_cout) * size_t(u_cin);
  const int ti_base = int(q_base) - int(j);
  const bool full_ti = (ti_base >= 0) && (ti_base + 64 <= i_tin);

  for (uint ci0 = 0u; ci0 < u_cin; ci0 += 32u) {
    const bool full_ci = (ci0 + 32u) <= u_cin;

    if (full_co && full_ci) {
      for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint m = idx >> 5u;
        const uint kk = idx & 31u;
        As[m * 36u + kk] =
            weight[w_tap_base + size_t(co_base + m) * size_t(u_cin) + size_t(ci0 + kk)];
      }
    } else {
      for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint m = idx >> 5u;
        const uint kk = idx & 31u;
        const uint co = co_base + m;
        const uint ci = ci0 + kk;
        float v = 0.0f;
        if (co < u_cout && ci < u_cin) {
          v = weight[w_tap_base + size_t(co) * size_t(u_cin) + size_t(ci)];
        }
        As[m * 36u + kk] = v;
      }
    }

    if (full_ci && full_ti) {
      for (uint idx = tid; idx < 2048u; idx += 128u) {
        const uint kk = idx >> 6u;
        const uint n = idx & 63u;
        Bs[kk * 68u + n] =
            x[size_t(ci0 + kk) * size_t(u_tin) + size_t(ti_base + int(n))];
      }
    } else {
      for (uint idx = tid; idx < 2048u; idx += 128u) {
        const uint kk = idx >> 6u;
        const uint n = idx & 63u;
        const uint ci = ci0 + kk;
        const int ti = ti_base + int(n);
        float v = 0.0f;
        if (ci < u_cin && ti >= 0 && ti < i_tin) {
          v = x[size_t(ci) * size_t(u_tin) + size_t(ti)];
        }
        Bs[kk * 68u + n] = v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint a_row0 = sg_m * 16u;
    const uint b_col0 = sg_n * 32u;
#pragma unroll
    for (uint ks = 0u; ks < 32u; ks += 8u) {
      simdgroup_matrix<float, 8, 8> ma0, ma1;
      simdgroup_matrix<float, 8, 8> mb0, mb1, mb2, mb3;
      simdgroup_load(ma0, As + a_row0 * 36u + ks, 36u);
      simdgroup_load(ma1, As + (a_row0 + 8u) * 36u + ks, 36u);
      simdgroup_load(mb0, Bs + ks * 68u + b_col0, 68u);
      simdgroup_load(mb1, Bs + ks * 68u + b_col0 + 8u, 68u);
      simdgroup_load(mb2, Bs + ks * 68u + b_col0 + 16u, 68u);
      simdgroup_load(mb3, Bs + ks * 68u + b_col0 + 24u, 68u);
      simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
      simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
      simdgroup_multiply_accumulate(acc02, ma0, mb2, acc02);
      simdgroup_multiply_accumulate(acc03, ma0, mb3, acc03);
      simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
      simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
      simdgroup_multiply_accumulate(acc12, ma1, mb2, acc12);
      simdgroup_multiply_accumulate(acc13, ma1, mb3, acc13);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

const uint c_row0 = sg_m * 16u;
const uint c_col0 = sg_n * 32u;
simdgroup_store(acc00, smem + c_row0 * 64u + c_col0, 64u);
simdgroup_store(acc01, smem + c_row0 * 64u + c_col0 + 8u, 64u);
simdgroup_store(acc02, smem + c_row0 * 64u + c_col0 + 16u, 64u);
simdgroup_store(acc03, smem + c_row0 * 64u + c_col0 + 24u, 64u);
simdgroup_store(acc10, smem + (c_row0 + 8u) * 64u + c_col0, 64u);
simdgroup_store(acc11, smem + (c_row0 + 8u) * 64u + c_col0 + 8u, 64u);
simdgroup_store(acc12, smem + (c_row0 + 8u) * 64u + c_col0 + 16u, 64u);
simdgroup_store(acc13, smem + (c_row0 + 8u) * 64u + c_col0 + 24u, 64u);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint idx = tid; idx < 2048u; idx += 128u) {
  const uint m = idx >> 6u;
  const uint n = idx & 63u;
  const uint co = co_base + m;
  const uint to = (q_base + n) * u_stride + phase;
  if (co < u_cout && to < u_tout) {
    out[size_t(co) * size_t(u_tout) + size_t(to)] = smem[m * 64u + n] + bias[co];
  }
}

// 29. High-bandwidth `uint2` + `uchar4` 8-bit group-64 affine MATVEC (`rows == 1`).
//     Each simdgroup owns `TO` consecutive output rows (`TO = 4` for `nf >= 128`, else `1`),
//     reusing `x0, x1, sx` across all `TO` rows (4x less `x` traffic, 8 KB/simdgroup DRAM bursts,
//     and minimal registers via scalar stride offsets instead of `wb[TO]`/`sb[TO]` arrays).
//     Templates: InT, OutT, TO (1 or 4).
#elif defined(DRAMA3_Q8_G64_MATVEC)
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x / 32u) * uint(TO);
const uint nf = uint(out_features);
const uint kf = uint(in_features);
if (o0 >= nf) return;

const uint words2 = kf >> 3u;   // uint2 words per row (8 weights each)
const uint groups = kf >> 6u;

const device uint2* w2 = reinterpret_cast<const device uint2*>(weight);
const device vec<InT, 4>* x4 = reinterpret_cast<const device vec<InT, 4>*>(x);

float acc[TO];
#pragma unroll
for (uint t = 0u; t < uint(TO); ++t) {
  acc[t] = 0.0f;
}

const size_t wb0 = size_t(o0) * size_t(words2);
const size_t sb0 = size_t(o0) * size_t(groups);
const bool full_to = (o0 + uint(TO)) <= nf;

for (uint ci = lane; ci < words2; ci += 32u) {
  const uint g = ci >> 3u;
  const float4 x0 = float4(x4[size_t(ci) * 2u + 0u]);
  const float4 x1 = float4(x4[size_t(ci) * 2u + 1u]);
  const float sx = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
#pragma unroll
  for (uint t = 0u; t < uint(TO); ++t) {
    const size_t r_off = full_to ? size_t(t) : size_t(min(o0 + t, nf - 1u) - o0);
    const uint2 wq = w2[wb0 + r_off * size_t(words2) + size_t(ci)];
    const float sc = float(scales[sb0 + r_off * size_t(groups) + size_t(g)]);
    const float bi = float(biases[sb0 + r_off * size_t(groups) + size_t(g)]);
    const float dq = dot(float4(as_type<uchar4>(wq.x)), x0)
                   + dot(float4(as_type<uchar4>(wq.y)), x1);
    acc[t] = fma(dq, sc, fma(sx, bi, acc[t]));
  }
}

#pragma unroll
for (uint t = 0u; t < uint(TO); ++t) {
  const float s = simd_sum(acc[t]);
  if (lane == t && o0 + t < nf) {
    y[size_t(o0 + t)] = static_cast<OutT>(s);
  }
}

// 30. Tiled simdgroup_matrix 8x8 8-bit group-64 affine MATMUL (`rows >= 2`, prefill).
//     Templates: InT, OutT, M_TILE (32 with 128 threads, or 64 with 256 threads).
//     Uses vectorized `vec<InT, 4>` X loads and single-pass `uint2` + `uchar4` weight dequant.
//     Launch: grid = [ceil(out_features / 32) * (M_TILE * 4), ceil(rows / M_TILE), 1],
//             group = [M_TILE * 4, 1, 1].
#elif defined(DRAMA3_Q8_G64_MATMUL)
const uint tid = thread_index_in_threadgroup;
const uint n_th = threads_per_threadgroup.x;  // 128 (M_TILE=32) or 256 (M_TILE=64)
const uint sg = simdgroup_index_in_threadgroup;
const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;

const uint n0 = threadgroup_position_in_grid.x * 32u;
const uint m0 = threadgroup_position_in_grid.y * uint(M_TILE);

const uint nr = uint(rows);
const uint nf = uint(out_features);
const uint kf = uint(in_features);
const uint words2 = kf >> 3u;
const uint kf4 = kf >> 2u;
const uint groups = kf >> 6u;

const device uint2* w2 = reinterpret_cast<const device uint2*>(weight);
const device vec<InT, 4>* x4 = reinterpret_cast<const device vec<InT, 4>*>(x);

threadgroup float smem[M_TILE * 36 + 1152];
threadgroup float* Xs = smem;                         // [M_TILE, 36] (m * 36 + k)
threadgroup float* Ws = smem + uint(M_TILE) * 36u;    // [32, 36] (k * 36 + n)

simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

const bool full_m = (m0 + uint(M_TILE)) <= nr;
const bool full_n = (n0 + 32u) <= nf;
const uint x_loads = uint(M_TILE) * 8u;  // M_TILE * (32 / 4) float4 loads

for (uint k0 = 0u; k0 < kf; k0 += 32u) {
  const uint g = k0 >> 6u;
  const uint k0_4 = k0 >> 2u;
  const uint w_k0_2 = k0 >> 3u;

  for (uint idx = tid; idx < x_loads; idx += n_th) {
    const uint m = idx >> 3u;
    const uint kl4 = idx & 7u;
    const uint mr = m0 + m;
    float4 xv = float4(0.0f);
    if (full_m || mr < nr) {
      xv = float4(x4[size_t(mr) * size_t(kf4) + size_t(k0_4 + kl4)]);
    }
    const uint base = m * 36u + kl4 * 4u;
    Xs[base + 0u] = xv.x;
    Xs[base + 1u] = xv.y;
    Xs[base + 2u] = xv.z;
    Xs[base + 3u] = xv.w;
  }

  // Load 32x32 weights into Ws: 128 threads load uint2 (8w each) for M_TILE=32,
  // or all 256 threads load u32 (4w each) in parallel for M_TILE=64 (zero idle threads!).
  if (M_TILE == 64) {
    const uint n = tid >> 3u;      // 0..31
    const uint wl = tid & 7u;      // 0..7 (4 weights each = 32 weights)
    const uint k_loc = wl * 4u;
    const uint ni = n0 + n;
    if (full_n || ni < nf) {
      const uint32_t packed = weight[size_t(ni) * size_t(kf4) + size_t(k0_4 + wl)];
      const float sc = float(scales[size_t(ni) * size_t(groups) + size_t(g)]);
      const float bi = float(biases[size_t(ni) * size_t(groups) + size_t(g)]);
      const float4 wf = fma(float4(as_type<uchar4>(packed)), sc, bi);
      Ws[(k_loc + 0u) * 36u + n] = wf.x;
      Ws[(k_loc + 1u) * 36u + n] = wf.y;
      Ws[(k_loc + 2u) * 36u + n] = wf.z;
      Ws[(k_loc + 3u) * 36u + n] = wf.w;
    } else {
      Ws[(k_loc + 0u) * 36u + n] = 0.0f;
      Ws[(k_loc + 1u) * 36u + n] = 0.0f;
      Ws[(k_loc + 2u) * 36u + n] = 0.0f;
      Ws[(k_loc + 3u) * 36u + n] = 0.0f;
    }
  } else {
    const uint n = tid >> 2u;      // 0..31
    const uint wl2 = tid & 3u;     // 0..3 (8 weights each = 32 weights)
    const uint k_loc = wl2 * 8u;
    const uint ni = n0 + n;
    if (full_n || ni < nf) {
      const uint2 wq = w2[size_t(ni) * size_t(words2) + size_t(w_k0_2 + wl2)];
      const float sc = float(scales[size_t(ni) * size_t(groups) + size_t(g)]);
      const float bi = float(biases[size_t(ni) * size_t(groups) + size_t(g)]);
      const float4 wf0 = fma(float4(as_type<uchar4>(wq.x)), sc, bi);
      const float4 wf1 = fma(float4(as_type<uchar4>(wq.y)), sc, bi);
      Ws[(k_loc + 0u) * 36u + n] = wf0.x;
      Ws[(k_loc + 1u) * 36u + n] = wf0.y;
      Ws[(k_loc + 2u) * 36u + n] = wf0.z;
      Ws[(k_loc + 3u) * 36u + n] = wf0.w;
      Ws[(k_loc + 4u) * 36u + n] = wf1.x;
      Ws[(k_loc + 5u) * 36u + n] = wf1.y;
      Ws[(k_loc + 6u) * 36u + n] = wf1.z;
      Ws[(k_loc + 7u) * 36u + n] = wf1.w;
    } else {
      for (uint j = 0u; j < 8u; ++j) {
        Ws[(k_loc + j) * 36u + n] = 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint a_row0 = sg_m * 16u;
  const uint b_col0 = sg_n * 16u;
  if (m0 + a_row0 < nr) {
#pragma unroll
    for (uint ks = 0u; ks < 32u; ks += 8u) {
      simdgroup_matrix<float, 8, 8> ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, Xs + a_row0 * 36u + ks, 36u);
      simdgroup_load(ma1, Xs + (a_row0 + 8u) * 36u + ks, 36u);
      simdgroup_load(mb0, Ws + ks * 36u + b_col0, 36u);
      simdgroup_load(mb1, Ws + ks * 36u + b_col0 + 8u, 36u);
      simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
      simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
      simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
      simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

const uint c_row0 = sg_m * 16u;
const uint c_col0 = sg_n * 16u;
simdgroup_store(acc00, smem + c_row0 * 32u + c_col0, 32u);
simdgroup_store(acc01, smem + c_row0 * 32u + c_col0 + 8u, 32u);
simdgroup_store(acc10, smem + (c_row0 + 8u) * 32u + c_col0, 32u);
simdgroup_store(acc11, smem + (c_row0 + 8u) * 32u + c_col0 + 8u, 32u);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint out_elems = uint(M_TILE) * 32u;
for (uint idx = tid; idx < out_elems; idx += n_th) {
  const uint m = idx >> 5u;
  const uint n = idx & 31u;
  const uint mr = m0 + m;
  const uint ni = n0 + n;
  if (mr < nr && ni < nf) {
    y[size_t(mr) * size_t(nf) + size_t(ni)] = static_cast<OutT>(smem[m * 32u + n]);
  }
}

// 31. Parallel register-resident Drama 3 Tower residual codebook sampler + next-layer embed lookup.
//     Supports vocab_size <= 4096 (Drama 3 = 4096): each of 256 threads keeps its 16 logits in
//     registers (zero 16 KB TG array!), extracts exact sorted top-K (K <= 64) via parallel
//     `simd_shuffle_down` argmax (zero serial 4096-element thread-0 scan!), applies exact nucleus
//     top-p on the K candidates, writes `codes_out[step_idx]` + `e_next[0..dim)`.
//     Launch: grid = [256, 1, 1], group = [256, 1, 1].
#elif defined(DRAMA3_TOWER_SAMPLE_AND_EMBED)
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint V = uint(vocab_size);
const uint D = uint(dim);

threadgroup float tg_val[8];
threadgroup uint tg_idx[8];
threadgroup uint chosen_tok;

float rv[16];
float loc_v = -INFINITY;
uint loc_j = 0u;
#pragma unroll
for (uint j = 0u; j < 16u; ++j) {
  const uint idx = tid + j * 256u;
  const float v = (idx < V) ? float(logits[idx]) : -INFINITY;
  rv[j] = v;
  if (v > loc_v) {
    loc_v = v;
    loc_j = j;
  }
}

const uint k_req = uint(top_k);
const bool do_stoch = (uint(greedy) == 0u && temperature > 0.0f && V <= 4096u);

if (!do_stoch) {
  float bv = loc_v;
  uint bi = tid + loc_j * 256u;
#pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0u) {
    tg_val[sg] = bv;
    tg_idx[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float gv = tg_val[0];
    uint gi = tg_idx[0];
    for (uint s = 1u; s < 8u; ++s) {
      if (tg_val[s] > gv || (tg_val[s] == gv && tg_idx[s] < gi)) {
        gv = tg_val[s];
        gi = tg_idx[s];
      }
    }
    chosen_tok = gi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
} else if (k_req > 0u && k_req <= 64u) {
  // Fast exact sorted top-K (K <= 64, Drama 3 default = 30) in registers!
  const uint k_eff = min(k_req, V);
  float cand_v[64];
  uint cand_i[64];
  for (uint k = 0u; k < k_eff; ++k) {
    float bv = loc_v;
    uint bi = tid + loc_j * 256u;
#pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oi = simd_shuffle_down(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) {
      tg_val[sg] = bv;
      tg_idx[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gv = tg_val[0];
    uint gi = tg_idx[0];
#pragma unroll
    for (uint s = 1u; s < 8u; ++s) {
      if (tg_val[s] > gv || (tg_val[s] == gv && tg_idx[s] < gi)) {
        gv = tg_val[s];
        gi = tg_idx[s];
      }
    }
    if (tid == 0u) {
      cand_v[k] = gv;
      cand_i[k] = gi;
    }
    // Only the single winning thread refreshes its register max!
    if ((gi & 255u) == tid) {
      rv[gi >> 8u] = -INFINITY;
      float nv = -INFINITY;
      uint nj = 0u;
#pragma unroll
      for (uint j = 0u; j < 16u; ++j) {
        if (rv[j] > nv) {
          nv = rv[j];
          nj = j;
        }
      }
      loc_v = nv;
      loc_j = nj;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    const float inv_t = 1.0f / temperature;
    const float max_l = cand_v[0];
    float total_p = 0.0f;
    for (uint j = 0u; j < k_eff; ++j) {
      const float p = exp((cand_v[j] - max_l) * inv_t);
      cand_v[j] = p;
      total_p += p;
    }
    uint keep = k_eff;
    float cut_sum = total_p;
    if (top_p > 0.0f && top_p < 1.0f && total_p > 0.0f) {
      const float thresh = top_p * total_p;
      cut_sum = 0.0f;
      keep = 0u;
      for (uint j = 0u; j < k_eff; ++j) {
        cut_sum += cand_v[j];
        keep = j + 1u;
        if (cut_sum >= thresh) break;
      }
    }
    const float target = rand_u * cut_sum;
    float cdf = 0.0f;
    uint pick = cand_i[0];
    for (uint j = 0u; j < keep; ++j) {
      cdf += cand_v[j];
      if (cdf >= target) {
        pick = cand_i[j];
        break;
      }
    }
    chosen_tok = pick;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
} else {
  // Full-vocab / large top_k parallel softmax CDF fallback.
  float bv = loc_v;
  uint bi = tid + loc_j * 256u;
#pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0u) {
    tg_val[sg] = bv;
    tg_idx[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float max_l = tg_val[0];
  uint argmax_i = tg_idx[0];
  for (uint s = 1u; s < 8u; ++s) {
    if (tg_val[s] > max_l || (tg_val[s] == max_l && tg_idx[s] < argmax_i)) {
      max_l = tg_val[s];
      argmax_i = tg_idx[s];
    }
  }
  const float inv_t = 1.0f / temperature;
  float th_sum = 0.0f;
#pragma unroll
  for (uint j = 0u; j < 16u; ++j) {
    const uint idx = tid + j * 256u;
    const float p = (idx < V) ? exp((rv[j] - max_l) * inv_t) : 0.0f;
    rv[j] = p;
    th_sum += p;
  }
  const float sg_prefix = simd_prefix_exclusive_sum(th_sum);
  const float sg_tot = simd_sum(th_sum);
  if (lane == 0u) tg_val[sg] = sg_tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float prior_sgs = 0.0f;
  float tot_p = 0.0f;
  for (uint s = 0u; s < 8u; ++s) {
    if (s < sg) prior_sgs += tg_val[s];
    tot_p += tg_val[s];
  }
  if (tid == 0u) chosen_tok = argmax_i;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float target = rand_u * tot_p;
  const float base_cdf = prior_sgs + sg_prefix;
  if (target >= base_cdf && target < base_cdf + th_sum) {
    float c = base_cdf;
    for (uint j = 0u; j < 16u; ++j) {
      c += rv[j];
      if (c >= target) {
        chosen_tok = tid + j * 256u;
        break;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

const uint tok = chosen_tok;
if (tid == 0u) {
  codes_out[uint(step_idx)] = tok;
}

if (uint(write_embed) != 0u) {
  if (uint(is_sem) != 0u) {
    const size_t emb_base = size_t(tok) * size_t(D);
    for (uint d = tid; d < D; d += 256u) {
      e_next[d] = emb_table[emb_base + d];
    }
  } else {
    for (uint d = tid; d < D; d += 256u) {
      e_next[d] = static_cast<EmbOutT>(0.0f);
    }
  }
}

// 32. Fused residual add + RMSNorm:
//     res_out[r, c] = OutT(float(x[r, c]) + float(y[r, c]))
//     norm_out[r, c] = OutT(float(res_out[r, c]) * rsqrt(mean(res_out^2) + eps) * w[c])
//     Uses simd_sum + 8-slot TG reduction (1 barrier instead of 8).
#elif defined(DRAMA3_ADD_RMS_NORM)
const uint r = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint d = uint(dim);
if (r >= uint(rows)) return;

const size_t base = size_t(r) * size_t(d);
float sum_sq = 0.0f;
for (uint c = tid; c < d; c += 256u) {
  const OutT rv = static_cast<OutT>(float(x[base + c]) + float(y[base + c]));
  res_out[base + c] = rv;
  const float fv = float(rv);
  sum_sq += fv * fv;
}
sum_sq = simd_sum(sum_sq);
threadgroup float tg_sq[8];
if (lane == 0u) tg_sq[sg] = sum_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot_sq = 0.0f;
for (uint s = 0u; s < 8u; ++s) tot_sq += tg_sq[s];
const float inv_rms = rsqrt(tot_sq / float(d) + eps);
for (uint c = tid; c < d; c += 256u) {
  const float fv = float(res_out[base + c]);
  norm_out[base + c] = static_cast<OutT>(fv * inv_rms * w[c]);
}

// 33. Fused residual add + RMSNorm (norm output only; skips writing intermediate residual).
#elif defined(DRAMA3_ADD_RMS_NORM_ONLY)
const uint r = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint d = uint(dim);
if (r >= uint(rows)) return;

const size_t base = size_t(r) * size_t(d);
float sum_sq = 0.0f;
for (uint c = tid; c < d; c += 256u) {
  const float fv = float(static_cast<OutT>(float(x[base + c]) + float(y[base + c])));
  sum_sq += fv * fv;
}
sum_sq = simd_sum(sum_sq);
threadgroup float tg_sq[8];
if (lane == 0u) tg_sq[sg] = sum_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot_sq = 0.0f;
for (uint s = 0u; s < 8u; ++s) tot_sq += tg_sq[s];
const float inv_rms = rsqrt(tot_sq / float(d) + eps);
for (uint c = tid; c < d; c += 256u) {
  const float fv = float(static_cast<OutT>(float(x[base + c]) + float(y[base + c])));
  norm_out[base + c] = static_cast<OutT>(fv * inv_rms * w[c]);
}

// 34. Fused Q8 G64 gate + up MATVEC + SwiGLU (`rows == 1`):
//     y[o] = OutT(silu(dot(w_gate[o], x)) * dot(w_up[o], x)).
//     Reads x ONCE per output pair and eliminates the intermediate gate/up writes and swiglu dispatch!
//     Templates: InT, OutT, TO (1 or 2).
#elif defined(DRAMA3_Q8_G64_MATVEC_SWIGLU)
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x / 32u) * uint(TO);
const uint nf = uint(out_features);
const uint kf = uint(in_features);
if (o0 >= nf) return;

const uint words2 = kf >> 3u;
const uint groups = kf >> 6u;

const device uint2* wg2 = reinterpret_cast<const device uint2*>(w_gate);
const device uint2* wu2 = reinterpret_cast<const device uint2*>(w_up);
const device vec<InT, 4>* x4 = reinterpret_cast<const device vec<InT, 4>*>(x);

size_t wb[TO];
size_t sb[TO];
float acc_g[TO];
float acc_u[TO];
for (uint t = 0u; t < uint(TO); ++t) {
  const size_t oi = size_t(min(o0 + t, nf - 1u));
  wb[t] = oi * size_t(words2);
  sb[t] = oi * size_t(groups);
  acc_g[t] = 0.0f;
  acc_u[t] = 0.0f;
}

for (uint ci = lane; ci < words2; ci += 32u) {
  const uint g = ci >> 3u;
  const float4 x0 = float4(x4[size_t(ci) * 2u + 0u]);
  const float4 x1 = float4(x4[size_t(ci) * 2u + 1u]);
  const float sx = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
#pragma unroll
  for (uint t = 0u; t < uint(TO); ++t) {
    const uint2 qg = wg2[wb[t] + size_t(ci)];
    const float scg = float(s_gate[sb[t] + size_t(g)]);
    const float big = float(b_gate[sb[t] + size_t(g)]);
    const float dqg = dot(float4(as_type<uchar4>(qg.x)), x0) + dot(float4(as_type<uchar4>(qg.y)), x1);
    acc_g[t] = fma(dqg, scg, fma(sx, big, acc_g[t]));

    const uint2 qu = wu2[wb[t] + size_t(ci)];
    const float scu = float(s_up[sb[t] + size_t(g)]);
    const float biu = float(b_up[sb[t] + size_t(g)]);
    const float dqu = dot(float4(as_type<uchar4>(qu.x)), x0) + dot(float4(as_type<uchar4>(qu.y)), x1);
    acc_u[t] = fma(dqu, scu, fma(sx, biu, acc_u[t]));
  }
}

for (uint t = 0u; t < uint(TO); ++t) {
  const float gv = simd_sum(acc_g[t]);
  const float uv = simd_sum(acc_u[t]);
  if (lane == t && o0 + t < nf) {
    const float sg = gv / (1.0f + exp(-gv));
    y[size_t(o0 + t)] = static_cast<OutT>(sg * uv);
  }
}

// 35. Fused single-step Gated DeltaNet (`rows == 1`):
//     Conv1d(k=4)+SiLU (double-buffered conv_in -> conv_out, 100% race-free) +
//     L2-norm Q/K + decay/beta + float4 state update + Gated RMSNorm -> y_gated.
//     Launch: grid = [v_heads * 256, 1, 1], group = [256, 1, 1] (1 TG per v_head).
#elif defined(DRAMA3_DN_FUSED_STEP)
const uint hv = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint n_hk = uint(k_heads);
const uint n_hv = uint(v_heads);
const uint cd = uint(conv_dim);
if (hv >= n_hv) return;

const uint repeat = n_hv / n_hk;
const uint hk = hv / repeat;
const bool write_qk_conv = (hv == hk * repeat);

threadgroup float4 tg_q[32];
threadgroup float4 tg_k[32];
threadgroup float tg_v[128];
threadgroup float tg_dec_bt[2];
threadgroup float tg_y[128];
threadgroup float tg_ss[4];

if (sg == 0u) {
  // Q[hk]: 128 channels = 4 per lane.
  const uint c0 = hk * 128u + lane * 4u;
  float qa[4];
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const size_t c = size_t(c0 + j);
    const float h0 = conv_in[c];
    const float h1 = conv_in[size_t(cd) + c];
    const float h2 = conv_in[size_t(2u * cd) + c];
    const float x0 = float(qkv_raw[c]);
    const size_t wb = c * 4u;
    const float yv = h0 * conv_w[wb + 0u] + h1 * conv_w[wb + 1u] + h2 * conv_w[wb + 2u] + x0 * conv_w[wb + 3u];
    qa[j] = yv / (1.0f + exp(-yv));
    if (write_qk_conv) {
      conv_out[c] = h1;
      conv_out[size_t(cd) + c] = h2;
      conv_out[size_t(2u * cd) + c] = x0;
    }
  }
  const float4 qr = float4(qa[0], qa[1], qa[2], qa[3]);
  const float q_ss = simd_sum(qr.x * qr.x + qr.y * qr.y + qr.z * qr.z + qr.w * qr.w);
  tg_q[lane] = qr * (rsqrt(q_ss + 1e-6f) * rsqrt(128.0f));
} else if (sg == 1u) {
  // K[hk]: 128 channels = 4 per lane.
  const uint c0 = n_hk * 128u + hk * 128u + lane * 4u;
  float ka[4];
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const size_t c = size_t(c0 + j);
    const float h0 = conv_in[c];
    const float h1 = conv_in[size_t(cd) + c];
    const float h2 = conv_in[size_t(2u * cd) + c];
    const float x0 = float(qkv_raw[c]);
    const size_t wb = c * 4u;
    const float yv = h0 * conv_w[wb + 0u] + h1 * conv_w[wb + 1u] + h2 * conv_w[wb + 2u] + x0 * conv_w[wb + 3u];
    ka[j] = yv / (1.0f + exp(-yv));
    if (write_qk_conv) {
      conv_out[c] = h1;
      conv_out[size_t(cd) + c] = h2;
      conv_out[size_t(2u * cd) + c] = x0;
    }
  }
  const float4 kr = float4(ka[0], ka[1], ka[2], ka[3]);
  const float k_ss = simd_sum(kr.x * kr.x + kr.y * kr.y + kr.z * kr.z + kr.w * kr.w);
  tg_k[lane] = kr * rsqrt(k_ss + 1e-6f);
} else if (sg == 2u) {
  // V[hv]: 128 channels = 4 per lane.
  const uint c0 = n_hk * 256u + hv * 128u + lane * 4u;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const size_t c = size_t(c0 + j);
    const float h0 = conv_in[c];
    const float h1 = conv_in[size_t(cd) + c];
    const float h2 = conv_in[size_t(2u * cd) + c];
    const float x0 = float(qkv_raw[c]);
    const size_t wb = c * 4u;
    const float yv = h0 * conv_w[wb + 0u] + h1 * conv_w[wb + 1u] + h2 * conv_w[wb + 2u] + x0 * conv_w[wb + 3u];
    tg_v[lane * 4u + j] = yv / (1.0f + exp(-yv));
    conv_out[c] = h1;
    conv_out[size_t(cd) + c] = h2;
    conv_out[size_t(2u * cd) + c] = x0;
  }
} else if (sg == 3u && lane == 0u) {
  const float ax = float(a_in[hv]) + dt_bias[hv];
  const float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
  tg_dec_bt[0] = exp(-exp(a_log[hv]) * sp);
  tg_dec_bt[1] = 1.0f / (1.0f + exp(-float(b_in[hv])));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float4 qv = tg_q[lane];
const float4 kv = tg_k[lane];
const float decay = tg_dec_bt[0];
const float bt = tg_dec_bt[1];

device float4* state_s4 = reinterpret_cast<device float4*>(state_s);
const size_t s_head4 = size_t(hv) * 128u * 32u;

// Each of the 8 simdgroups owns 16 consecutive `dv` rows (4 iterations x 4 rows).
for (uint blk = 0u; blk < 4u; ++blk) {
  const uint dv0 = sg * 16u + blk * 4u;
  float4 s0 = state_s4[s_head4 + size_t(dv0 + 0u) * 32u + size_t(lane)] * decay;
  float4 s1 = state_s4[s_head4 + size_t(dv0 + 1u) * 32u + size_t(lane)] * decay;
  float4 s2 = state_s4[s_head4 + size_t(dv0 + 2u) * 32u + size_t(lane)] * decay;
  float4 s3 = state_s4[s_head4 + size_t(dv0 + 3u) * 32u + size_t(lane)] * decay;

  const float d0 = (tg_v[dv0 + 0u] - simd_sum(s0.x * kv.x + s0.y * kv.y + s0.z * kv.z + s0.w * kv.w)) * bt;
  const float d1 = (tg_v[dv0 + 1u] - simd_sum(s1.x * kv.x + s1.y * kv.y + s1.z * kv.z + s1.w * kv.w)) * bt;
  const float d2 = (tg_v[dv0 + 2u] - simd_sum(s2.x * kv.x + s2.y * kv.y + s2.z * kv.z + s2.w * kv.w)) * bt;
  const float d3 = (tg_v[dv0 + 3u] - simd_sum(s3.x * kv.x + s3.y * kv.y + s3.z * kv.z + s3.w * kv.w)) * bt;

  s0 += kv * d0;
  s1 += kv * d1;
  s2 += kv * d2;
  s3 += kv * d3;

  state_s4[s_head4 + size_t(dv0 + 0u) * 32u + size_t(lane)] = s0;
  state_s4[s_head4 + size_t(dv0 + 1u) * 32u + size_t(lane)] = s1;
  state_s4[s_head4 + size_t(dv0 + 2u) * 32u + size_t(lane)] = s2;
  state_s4[s_head4 + size_t(dv0 + 3u) * 32u + size_t(lane)] = s3;

  const float y0 = simd_sum(s0.x * qv.x + s0.y * qv.y + s0.z * qv.z + s0.w * qv.w);
  const float y1 = simd_sum(s1.x * qv.x + s1.y * qv.y + s1.z * qv.z + s1.w * qv.w);
  const float y2 = simd_sum(s2.x * qv.x + s2.y * qv.y + s2.z * qv.z + s2.w * qv.w);
  const float y3 = simd_sum(s3.x * qv.x + s3.y * qv.y + s3.z * qv.z + s3.w * qv.w);

  if (lane == 0u) tg_y[dv0 + 0u] = y0;
  else if (lane == 1u) tg_y[dv0 + 1u] = y1;
  else if (lane == 2u) tg_y[dv0 + 2u] = y2;
  else if (lane == 3u) tg_y[dv0 + 3u] = y3;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < 128u) {
  const float yv = tg_y[tid];
  const float ss = simd_sum(yv * yv);
  if (lane == 0u) tg_ss[sg] = ss;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < 128u) {
  const float inv = rsqrt((tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) / 128.0f + eps);
  const float yn = tg_y[tid] * inv * norm_w[tid];
  const size_t idx = size_t(hv) * 128u + size_t(tid);
  const float zv = float(z_in[idx]);
  const float zg = zv / (1.0f + exp(-zv));
  y_gated[idx] = static_cast<OutT>(yn * zg);
}

// 36. Fused single-step Tower QK-Norm + Interleaved Partial RoPE + KV write + FlashDecoding GQA + Sigmoid Gate.
//     `rows == 1`, `head_dim == 256`, 1 TG (256 threads / 8 simdgroups) per query head.
//     100% race-free: attends `kp < pos` from cache and `kp == pos` from threadgroup memory!
#elif defined(DRAMA3_TW_ROPE_GQA_DECODE)
const uint qh = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nq = uint(n_q_heads);
const uint nkv = uint(n_kv_heads);
const uint rdim = uint(rotary_dim);
const uint pos = uint(pos_offset);
if (qh >= nq) return;

const uint repeat = nq / nkv;
const uint kh = qh / repeat;
const bool write_kv = (qh == kh * repeat);
const uint q_total = nq * 256u;
const uint kv_total = nkv * 256u;

threadgroup float tg_buf[256];
threadgroup float tg_q[256];
threadgroup float tg_k_pos[256];
threadgroup float tg_v_pos[256];
threadgroup float tg_sq[8];
threadgroup float tg_m[8];
threadgroup float tg_l[8];
threadgroup float tg_acc[2048];

// 1. Q RMSNorm + Interleaved RoPE -> tg_q (pre-scaled by 1/sqrt(256)).
{
  const float qv = float(wqkv[size_t(qh) * 256u + size_t(tid)]);
  tg_buf[tid] = qv;
  const float s = simd_sum(qv * qv);
  if (lane == 0u) tg_sq[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0u; i < 8u; ++i) tot += tg_sq[i];
  tg_buf[tid] = qv * rsqrt(tot / 256.0f + eps) * q_norm_w[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float val = tg_buf[tid];
  if (tid < rdim) {
    const uint pair = tid >> 1u;
    const float freq = float(pos) / pow(rope_theta, float(2u * pair) / float(rdim));
    const float c = cos(freq);
    const float sn = sin(freq);
    const float x0 = tg_buf[2u * pair];
    const float x1 = tg_buf[2u * pair + 1u];
    val = ((tid & 1u) == 0u) ? (x0 * c - x1 * sn) : (x1 * c + x0 * sn);
  }
  tg_q[tid] = val * scale;
}

// 2. K RMSNorm + Interleaved RoPE + V load -> tg_k_pos, tg_v_pos (and KV cache write once per kh).
{
  const float kv = float(wqkv[size_t(2u * q_total) + size_t(kh) * 256u + size_t(tid)]);
  const KvT vv_q = static_cast<KvT>(float(wqkv[size_t(2u * q_total + kv_total) + size_t(kh) * 256u + size_t(tid)]));
  tg_buf[tid] = kv;
  const float s = simd_sum(kv * kv);
  if (lane == 0u) tg_sq[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0u; i < 8u; ++i) tot += tg_sq[i];
  tg_buf[tid] = kv * rsqrt(tot / 256.0f + eps) * k_norm_w[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float val = tg_buf[tid];
  if (tid < rdim) {
    const uint pair = tid >> 1u;
    const float freq = float(pos) / pow(rope_theta, float(2u * pair) / float(rdim));
    const float c = cos(freq);
    const float sn = sin(freq);
    const float x0 = tg_buf[2u * pair];
    const float x1 = tg_buf[2u * pair + 1u];
    val = ((tid & 1u) == 0u) ? (x0 * c - x1 * sn) : (x1 * c + x0 * sn);
  }
  const KvT kv_q = static_cast<KvT>(val);
  tg_k_pos[tid] = float(kv_q);
  tg_v_pos[tid] = float(vv_q);
  if (write_kv) {
    const size_t dst = (size_t(pos) * size_t(nkv) + size_t(kh)) * 256u + size_t(tid);
    k_cache[dst] = kv_q;
    v_cache[dst] = vv_q;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 3. FlashDecoding GQA over kp in 0..pos (cache) + kp == pos (tg_k_pos/tg_v_pos on sg == 0).
const float4 qv0 = *reinterpret_cast<const threadgroup float4*>(tg_q + lane * 8u);
const float4 qv1 = *reinterpret_cast<const threadgroup float4*>(tg_q + lane * 8u + 4u);
float4 acc0 = float4(0.0f);
float4 acc1 = float4(0.0f);
float m_loc = -1e30f;
float l_loc = 0.0f;

const device vec<KvT, 4>* kc4 = reinterpret_cast<const device vec<KvT, 4>*>(k_cache);
const device vec<KvT, 4>* vc4 = reinterpret_cast<const device vec<KvT, 4>*>(v_cache);

for (uint kp = sg; kp < pos; kp += 8u) {
  const size_t kv_base4 = (size_t(kp) * size_t(nkv) + size_t(kh)) * 64u;
  const float4 kv0 = float4(kc4[kv_base4 + size_t(lane) * 2u + 0u]);
  const float4 kv1 = float4(kc4[kv_base4 + size_t(lane) * 2u + 1u]);
  const float dot_v = (qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w)
                    + (qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w);
  const float score = simd_sum(dot_v);
  const float m_new = max(m_loc, score);
  const float alpha = exp(m_loc - m_new);
  const float p = exp(score - m_new);
  l_loc = l_loc * alpha + p;
  const float4 vv0 = float4(vc4[kv_base4 + size_t(lane) * 2u + 0u]);
  const float4 vv1 = float4(vc4[kv_base4 + size_t(lane) * 2u + 1u]);
  acc0 = acc0 * alpha + vv0 * p;
  acc1 = acc1 * alpha + vv1 * p;
  m_loc = m_new;
}
if (sg == 0u) {
  const float4 kv0 = *reinterpret_cast<const threadgroup float4*>(tg_k_pos + lane * 8u);
  const float4 kv1 = *reinterpret_cast<const threadgroup float4*>(tg_k_pos + lane * 8u + 4u);
  const float dot_v = (qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w)
                    + (qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w);
  const float score = simd_sum(dot_v);
  const float m_new = max(m_loc, score);
  const float alpha = exp(m_loc - m_new);
  const float p = exp(score - m_new);
  l_loc = l_loc * alpha + p;
  const float4 vv0 = *reinterpret_cast<const threadgroup float4*>(tg_v_pos + lane * 8u);
  const float4 vv1 = *reinterpret_cast<const threadgroup float4*>(tg_v_pos + lane * 8u + 4u);
  acc0 = acc0 * alpha + vv0 * p;
  acc1 = acc1 * alpha + vv1 * p;
  m_loc = m_new;
}

const uint dst_off = sg * 256u + lane * 8u;
tg_acc[dst_off + 0u] = acc0.x;
tg_acc[dst_off + 1u] = acc0.y;
tg_acc[dst_off + 2u] = acc0.z;
tg_acc[dst_off + 3u] = acc0.w;
tg_acc[dst_off + 4u] = acc1.x;
tg_acc[dst_off + 5u] = acc1.y;
tg_acc[dst_off + 6u] = acc1.z;
tg_acc[dst_off + 7u] = acc1.w;
if (lane == 0u) {
  tg_m[sg] = m_loc;
  tg_l[sg] = l_loc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float m_glob = -1e30f;
for (uint s = 0u; s < 8u; ++s) {
  if (tg_l[s] > 0.0f) m_glob = max(m_glob, tg_m[s]);
}
float l_glob = 0.0f;
float num = 0.0f;
for (uint s = 0u; s < 8u; ++s) {
  if (tg_l[s] > 0.0f) {
    const float w = exp(tg_m[s] - m_glob);
    l_glob += tg_l[s] * w;
    num += tg_acc[s * 256u + tid] * w;
  }
}
const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
const float g = float(wqkv[size_t(q_total) + size_t(qh) * 256u + size_t(tid)]);
const float sig = 1.0f / (1.0f + exp(-g));
out[size_t(qh) * 256u + size_t(tid)] = static_cast<OutT>(num * inv_l * sig);

// 37. Fused single-step Backbone QK-Norm + NeoX Partial RoPE + KV write + FlashDecoding GQA + Sigmoid Gate.
#elif defined(DRAMA3_BB_ROPE_GQA_DECODE)
const uint qh = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nq = uint(n_q_heads);
const uint nkv = uint(n_kv_heads);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
const uint pos = uint(pos_offset);
if (qh >= nq) return;

const uint repeat = nq / nkv;
const uint kh = qh / repeat;
const bool write_kv = (qh == kh * repeat);

threadgroup float tg_buf[256];
threadgroup float tg_q[256];
threadgroup float tg_k_pos[256];
threadgroup float tg_v_pos[256];
threadgroup float tg_sq[8];
threadgroup float tg_m[8];
threadgroup float tg_l[8];
threadgroup float tg_acc[2048];

// 1. Q RMSNorm + NeoX Partial RoPE -> tg_q.
{
  const float qv = float(q_gate[size_t(qh) * 512u + size_t(tid)]);
  tg_buf[tid] = qv;
  const float s = simd_sum(qv * qv);
  if (lane == 0u) tg_sq[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0u; i < 8u; ++i) tot += tg_sq[i];
  tg_buf[tid] = qv * rsqrt(tot / 256.0f + eps) * q_norm_w[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float val = tg_buf[tid];
  if (tid < rdim) {
    const uint pair = (tid < half_r) ? tid : (tid - half_r);
    const float freq = float(pos) / pow(rope_theta, float(2u * pair) / float(rdim));
    const float c = cos(freq);
    const float sn = sin(freq);
    const float x1 = tg_buf[pair];
    const float x2 = tg_buf[pair + half_r];
    val = (tid < half_r) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
  }
  tg_q[tid] = val * scale;
}

// 2. K RMSNorm + NeoX Partial RoPE + V load -> tg_k_pos, tg_v_pos (and KV cache write once per kh).
{
  const float kv = float(k_in[size_t(kh) * 256u + size_t(tid)]);
  const KvT vv_q = static_cast<KvT>(float(v_in[size_t(kh) * 256u + size_t(tid)]));
  tg_buf[tid] = kv;
  const float s = simd_sum(kv * kv);
  if (lane == 0u) tg_sq[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0u; i < 8u; ++i) tot += tg_sq[i];
  tg_buf[tid] = kv * rsqrt(tot / 256.0f + eps) * k_norm_w[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float val = tg_buf[tid];
  if (tid < rdim) {
    const uint pair = (tid < half_r) ? tid : (tid - half_r);
    const float freq = float(pos) / pow(rope_theta, float(2u * pair) / float(rdim));
    const float c = cos(freq);
    const float sn = sin(freq);
    const float x1 = tg_buf[pair];
    const float x2 = tg_buf[pair + half_r];
    val = (tid < half_r) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
  }
  const KvT kv_q = static_cast<KvT>(val);
  tg_k_pos[tid] = float(kv_q);
  tg_v_pos[tid] = float(vv_q);
  if (write_kv) {
    const size_t dst = (size_t(pos) * size_t(nkv) + size_t(kh)) * 256u + size_t(tid);
    k_cache[dst] = kv_q;
    v_cache[dst] = vv_q;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 3. FlashDecoding GQA over kp in 0..pos (cache) + kp == pos (tg_k_pos/tg_v_pos on sg == 0).
const float4 qv0 = *reinterpret_cast<const threadgroup float4*>(tg_q + lane * 8u);
const float4 qv1 = *reinterpret_cast<const threadgroup float4*>(tg_q + lane * 8u + 4u);
float4 acc0 = float4(0.0f);
float4 acc1 = float4(0.0f);
float m_loc = -1e30f;
float l_loc = 0.0f;

const device vec<KvT, 4>* kc4 = reinterpret_cast<const device vec<KvT, 4>*>(k_cache);
const device vec<KvT, 4>* vc4 = reinterpret_cast<const device vec<KvT, 4>*>(v_cache);

for (uint kp = sg; kp < pos; kp += 8u) {
  const size_t kv_base4 = (size_t(kp) * size_t(nkv) + size_t(kh)) * 64u;
  const float4 kv0 = float4(kc4[kv_base4 + size_t(lane) * 2u + 0u]);
  const float4 kv1 = float4(kc4[kv_base4 + size_t(lane) * 2u + 1u]);
  const float dot_v = (qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w)
                    + (qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w);
  const float score = simd_sum(dot_v);
  const float m_new = max(m_loc, score);
  const float alpha = exp(m_loc - m_new);
  const float p = exp(score - m_new);
  l_loc = l_loc * alpha + p;
  const float4 vv0 = float4(vc4[kv_base4 + size_t(lane) * 2u + 0u]);
  const float4 vv1 = float4(vc4[kv_base4 + size_t(lane) * 2u + 1u]);
  acc0 = acc0 * alpha + vv0 * p;
  acc1 = acc1 * alpha + vv1 * p;
  m_loc = m_new;
}
if (sg == 0u) {
  const float4 kv0 = *reinterpret_cast<const threadgroup float4*>(tg_k_pos + lane * 8u);
  const float4 kv1 = *reinterpret_cast<const threadgroup float4*>(tg_k_pos + lane * 8u + 4u);
  const float dot_v = (qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w)
                    + (qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w);
  const float score = simd_sum(dot_v);
  const float m_new = max(m_loc, score);
  const float alpha = exp(m_loc - m_new);
  const float p = exp(score - m_new);
  l_loc = l_loc * alpha + p;
  const float4 vv0 = *reinterpret_cast<const threadgroup float4*>(tg_v_pos + lane * 8u);
  const float4 vv1 = *reinterpret_cast<const threadgroup float4*>(tg_v_pos + lane * 8u + 4u);
  acc0 = acc0 * alpha + vv0 * p;
  acc1 = acc1 * alpha + vv1 * p;
  m_loc = m_new;
}

const uint dst_off = sg * 256u + lane * 8u;
tg_acc[dst_off + 0u] = acc0.x;
tg_acc[dst_off + 1u] = acc0.y;
tg_acc[dst_off + 2u] = acc0.z;
tg_acc[dst_off + 3u] = acc0.w;
tg_acc[dst_off + 4u] = acc1.x;
tg_acc[dst_off + 5u] = acc1.y;
tg_acc[dst_off + 6u] = acc1.z;
tg_acc[dst_off + 7u] = acc1.w;
if (lane == 0u) {
  tg_m[sg] = m_loc;
  tg_l[sg] = l_loc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float m_glob = -1e30f;
for (uint s = 0u; s < 8u; ++s) {
  if (tg_l[s] > 0.0f) m_glob = max(m_glob, tg_m[s]);
}
float l_glob = 0.0f;
float num = 0.0f;
for (uint s = 0u; s < 8u; ++s) {
  if (tg_l[s] > 0.0f) {
    const float w = exp(tg_m[s] - m_glob);
    l_glob += tg_l[s] * w;
    num += tg_acc[s * 256u + tid] * w;
  }
}
const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
const float g = float(q_gate[size_t(qh) * 512u + 256u + size_t(tid)]);
const float sig = 1.0f / (1.0f + exp(-g));
out[size_t(qh) * 256u + size_t(tid)] = static_cast<OutT>(num * inv_l * sig);

// 38. Fused MoE combine + next-layer RMSNorm:
//     res_out[r, d] = OutT(x_mid + sh_out * sig(sh_gate) + sum_k(routed[r, k, d] * ws[r, k]))
//     norm_out[r, d] = OutT(float(res_out[r, d]) * rsqrt(mean(res_out^2) + eps) * norm_w[d])
//     Launch: grid = [rows * 256, 1, 1], group = [256, 1, 1].
#elif defined(DRAMA3_MOE_COMBINE_RMS_NORM)
const uint r = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint d = uint(dim);
const uint tk = uint(top_k);
if (r >= uint(rows)) return;

const size_t base = size_t(r) * size_t(d);
const float sh_g = 1.0f / (1.0f + exp(-float(sh_gate[r])));
float sum_sq = 0.0f;
for (uint c = tid; c < d; c += 256u) {
  float acc = float(x_mid[base + c]) + float(sh_out[base + c]) * sh_g;
  for (uint k = 0u; k < tk; ++k) {
    const size_t sl = size_t(r) * size_t(tk) + size_t(k);
    acc += float(routed_out[sl * size_t(d) + c]) * exp_ws[sl];
  }
  const OutT rv = static_cast<OutT>(acc);
  res_out[base + c] = rv;
  const float fv = float(rv);
  sum_sq += fv * fv;
}
sum_sq = simd_sum(sum_sq);
threadgroup float tg_sq[8];
if (lane == 0u) tg_sq[sg] = sum_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot_sq = 0.0f;
for (uint s = 0u; s < 8u; ++s) tot_sq += tg_sq[s];
const float inv_rms = rsqrt(tot_sq / float(d) + eps);
for (uint c = tid; c < d; c += 256u) {
  const float fv = float(res_out[base + c]);
  norm_out[base + c] = static_cast<OutT>(fv * inv_rms * norm_w[c]);
}
#endif
