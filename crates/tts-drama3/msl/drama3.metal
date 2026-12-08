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

// 3. Gated DeltaNet recurrence (Dk=128, Dv=128, Hk=16, Hv=32, 1 simdgroup per (hv, dv)).
//    Fuses L2-norm of Q/K, decay g, sigmoid beta, in-place recurrent state update, and output!
#elif defined(DRAMA3_DN_RECURRENCE)
const uint dv = threadgroup_position_in_grid.x;
const uint hv = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;  // 0..31, owns 4 dims along Dk=128
const uint n_hk = uint(k_heads);
const uint n_hv = uint(v_heads);
const uint nr = uint(rows);
const uint cd = uint(conv_dim);
if (dv >= 128u || hv >= n_hv) return;

const uint hk = hv / (n_hv / n_hk);
const uint q_off = hk * 128u;
const uint k_off = n_hk * 128u + hk * 128u;
const uint v_off = n_hk * 256u + hv * 128u + dv;

const size_t st_base = (size_t(hv) * 128u + size_t(dv)) * 128u + size_t(lane) * 4u;
float s0 = state_s[st_base + 0u];
float s1 = state_s[st_base + 1u];
float s2 = state_s[st_base + 2u];
float s3 = state_s[st_base + 3u];

const float neg_exp_a = -exp(a_log[hv]);
const float dt_b = dt_bias[hv];
const float q_scale = rsqrt(128.0f);

for (uint t = 0u; t < nr; ++t) {
  const size_t row_qkv = size_t(t) * size_t(cd);
  const float q0 = qkv_act[row_qkv + q_off + lane * 4u + 0u];
  const float q1 = qkv_act[row_qkv + q_off + lane * 4u + 1u];
  const float q2 = qkv_act[row_qkv + q_off + lane * 4u + 2u];
  const float q3 = qkv_act[row_qkv + q_off + lane * 4u + 3u];
  const float q_ss = simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
  const float q_inv = rsqrt(q_ss + 1e-6f) * q_scale;

  const float k0_r = qkv_act[row_qkv + k_off + lane * 4u + 0u];
  const float k1_r = qkv_act[row_qkv + k_off + lane * 4u + 1u];
  const float k2_r = qkv_act[row_qkv + k_off + lane * 4u + 2u];
  const float k3_r = qkv_act[row_qkv + k_off + lane * 4u + 3u];
  const float k_ss = simd_sum(k0_r * k0_r + k1_r * k1_r + k2_r * k2_r + k3_r * k3_r);
  const float k_inv = rsqrt(k_ss + 1e-6f);
  const float k0 = k0_r * k_inv;
  const float k1 = k1_r * k_inv;
  const float k2 = k2_r * k_inv;
  const float k3 = k3_r * k_inv;

  const size_t ab_idx = size_t(t) * size_t(n_hv) + size_t(hv);
  const float ax = float(a_in[ab_idx]) + dt_b;
  const float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
  const float decay = exp(neg_exp_a * sp);
  const float bt = 1.0f / (1.0f + exp(-float(b_in[ab_idx])));

  s0 *= decay;
  s1 *= decay;
  s2 *= decay;
  s3 *= decay;

  const float kv = simd_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
  const float vt = qkv_act[row_qkv + v_off];
  const float delta = (vt - kv) * bt;

  s0 += k0 * delta;
  s1 += k1 * delta;
  s2 += k2 * delta;
  s3 += k3 * delta;

  const float out_v = simd_sum(s0 * (q0 * q_inv) + s1 * (q1 * q_inv) + s2 * (q2 * q_inv) + s3 * (q3 * q_inv));
  if (lane == 0u) {
    y_out[(size_t(t) * size_t(n_hv) + size_t(hv)) * 128u + size_t(dv)] = out_v;
  }
}

state_s[st_base + 0u] = s0;
state_s[st_base + 1u] = s1;
state_s[st_base + 2u] = s2;
state_s[st_base + 3u] = s3;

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
    v_cache[dst + tid] = float(v_in[src + tid]);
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
    k_cache[dst + tid] = val;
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
    v_cache[dst + tid] = float(wqkv[row_base + size_t(2u * q_total + kv_total) + size_t(kh) * size_t(hd) + tid]);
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
    k_cache[dst + tid] = val;
  }
}

// 7. Causal GQA Attention + Sigmoid Output Gate (shared by Backbone Full-Attn & 13 Tower layers).
//    One simdgroup (32 lanes) per (q_head, query_row), each lane owns hd/32 = 8 dims.
#elif defined(DRAMA3_GQA_ATTN_GATE)
const uint qh = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint nq = uint(n_q_heads);
const uint nkv = uint(n_kv_heads);
const uint hd = uint(head_dim);
if (qh >= nq || t >= uint(rows)) return;

const uint kh = qh / (nq / nkv);
const uint q_pos = uint(pos_offset) + t;
const uint k_end = q_pos + 1u;
const uint d_per = hd / 32u;  // 8 for hd=256

const size_t q_base = (size_t(t) * size_t(nq) + size_t(qh)) * size_t(hd);
float qv[8];
float acc[8];
for (uint i = 0u; i < d_per; ++i) {
  qv[i] = q_in[q_base + size_t(lane) * d_per + i] * scale;
  acc[i] = 0.0f;
}

float m_max = -1e30f;
float l_sum = 0.0f;
for (uint kp = 0u; kp < k_end; ++kp) {
  const size_t kv_base = (size_t(kp) * size_t(nkv) + size_t(kh)) * size_t(hd);
  float dot = 0.0f;
  for (uint i = 0u; i < d_per; ++i) {
    dot += qv[i] * k_cache[kv_base + size_t(lane) * d_per + i];
  }
  const float score = simd_sum(dot);
  const float m_new = max(m_max, score);
  const float alpha = exp(m_max - m_new);
  const float p = exp(score - m_new);
  l_sum = l_sum * alpha + p;
  for (uint i = 0u; i < d_per; ++i) {
    acc[i] = acc[i] * alpha + p * v_cache[kv_base + size_t(lane) * d_per + i];
  }
  m_max = m_new;
}
const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
for (uint i = 0u; i < d_per; ++i) {
  const size_t idx = q_base + size_t(lane) * d_per + i;
  const float g = float(gate_in[idx]);
  const float sig = 1.0f / (1.0f + exp(-g));
  out[idx] = static_cast<OutT>(acc[i] * inv_l * sig);
}

// 8. Softmax + Top-K renormalized MoE Router (`top_k <= 16`, `num_experts <= 512`).
#elif defined(DRAMA3_MOE_TOPK)
const uint r = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint ne = uint(num_experts);
const uint tk = uint(top_k);
if (r >= uint(rows)) return;

threadgroup float vals[512];
const size_t base = size_t(r) * size_t(ne);
float local_max = -1e30f;
for (uint e = tid; e < ne; e += threads_per_threadgroup.x) {
  const float v = float(logits[base + e]);
  vals[e] = v;
  local_max = max(local_max, v);
}
threadgroup float sh[256];
sh[tid] = local_max;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = threads_per_threadgroup.x >> 1u; s > 0u; s >>= 1u) {
  if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float mx = sh[0];

float local_sum = 0.0f;
for (uint e = tid; e < ne; e += threads_per_threadgroup.x) {
  const float p = exp(vals[e] - mx);
  vals[e] = p;
  local_sum += p;
}
sh[tid] = local_sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = threads_per_threadgroup.x >> 1u; s > 0u; s >>= 1u) {
  if (tid < s) sh[tid] += sh[tid + s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float inv_s = 1.0f / max(sh[0], 1e-12f);
for (uint e = tid; e < ne; e += threads_per_threadgroup.x) {
  vals[e] *= inv_s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
  float wsum = 0.0f;
  uint ids[16];
  float ws[16];
  for (uint k = 0u; k < tk; ++k) {
    float best_v = -1.0f;
    uint best_e = 0u;
    for (uint e = 0u; e < ne; ++e) {
      if (vals[e] > best_v) {
        best_v = vals[e];
        best_e = e;
      }
    }
    ids[k] = best_e;
    ws[k] = best_v;
    vals[best_e] = -2.0f;
    wsum += best_v;
  }
  const float inv_w = (norm_topk != 0u && wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
  const size_t ob = size_t(r) * size_t(tk);
  for (uint k = 0u; k < tk; ++k) {
    out_ids[ob + k] = ids[k];
    out_weights[ob + k] = ws[k] * inv_w;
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
#endif
