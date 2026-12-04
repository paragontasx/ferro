// qwen4_qsa.metal: clean-room Metal kernels for Qwen Sparse Attention (QSA) dense path:
// split (Q, gate) + q_norm (1+w) + partial NeoX RoPE, k_norm + partial RoPE + FP16/Q8 KV put,
// and causal GQA online-softmax attention with fused sigmoid output gating.
#pragma clang fp contract(off)

#if defined(QWEN4_QSA_Q_SPLIT_NORM_ROPE)
// Splits qg[t, h, 2*D] into Q (q_norm + partial RoPE) and gate.
// One 32-lane simdgroup owns one (t, h).
const uint h = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nh = uint(num_q_heads);
if (h >= nh || t >= uint(rows)) return;

const uint d = uint(head_dim);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
const size_t src_q = (size_t(t) * size_t(nh) + size_t(h)) * size_t(2u * d);
const size_t src_g = src_q + size_t(d);
const size_t dst = (size_t(t) * size_t(nh) + size_t(h)) * size_t(d);

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float v = float(qg[src_q + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);
const float pos = float(uint(pos0) + t);

for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(qg[src_q + j]) * inv) * (1.0f + float(q_norm[j]));
  const float x1 = (float(qg[src_q + j + half_r]) * inv) * (1.0f + float(q_norm[j + half_r]));
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  q_out[dst + j] = static_cast<OutT>(x0 * c - x1 * s);
  q_out[dst + j + half_r] = static_cast<OutT>(x1 * c + x0 * s);
}
for (uint j = rdim + lane; j < d; j += 32u) {
  const float v = (float(qg[src_q + j]) * inv) * (1.0f + float(q_norm[j]));
  q_out[dst + j] = static_cast<OutT>(v);
}
for (uint j = lane; j < d; j += 32u) {
  gate_out[dst + j] = static_cast<OutT>(float(qg[src_g + j]));
}

#elif defined(QWEN4_QSA_Q_SPLIT_NORM_MROPE)
// Splits qg[t, h, 2*D] into Q (q_norm + interleaved 3D partial NeoX mRoPE) and gate.
// pos3d layout: [3, rows] (T row, H row, W row). mrope_axis[j] in {0, 1, 2}.
// One 32-lane simdgroup owns one (t, h).
const uint h = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nh = uint(num_q_heads);
if (h >= nh || t >= uint(rows)) return;

const uint d = uint(head_dim);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
const uint r = uint(rows);
const size_t src_q = (size_t(t) * size_t(nh) + size_t(h)) * size_t(2u * d);
const size_t src_g = src_q + size_t(d);
const size_t dst = (size_t(t) * size_t(nh) + size_t(h)) * size_t(d);

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float v = float(qg[src_q + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);

for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(qg[src_q + j]) * inv) * (1.0f + float(q_norm[j]));
  const float x1 = (float(qg[src_q + j + half_r]) * inv) * (1.0f + float(q_norm[j + half_r]));
  const uint axis = mrope_axis[j];
  const float pos = float(pos3d[size_t(axis) * size_t(r) + size_t(t)]);
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  q_out[dst + j] = static_cast<OutT>(x0 * c - x1 * s);
  q_out[dst + j + half_r] = static_cast<OutT>(x1 * c + x0 * s);
}
for (uint j = rdim + lane; j < d; j += 32u) {
  const float v = (float(qg[src_q + j]) * inv) * (1.0f + float(q_norm[j]));
  q_out[dst + j] = static_cast<OutT>(v);
}
for (uint j = lane; j < d; j += 32u) {
  gate_out[dst + j] = static_cast<OutT>(float(qg[src_g + j]));
}

#elif defined(QWEN4_QSA_KV_PUT_F16)
// Applies k_norm (1+w) + partial NeoX RoPE (at rope_pos0 + t) and writes K and V into FP16 KV cache at pos0 + t.
// One 32-lane simdgroup owns one (t, kh).
const uint kh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nkh = uint(num_kv_heads);
if (kh >= nkh || t >= uint(rows)) return;

const uint d = uint(head_dim);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
const size_t src = (size_t(t) * size_t(nkh) + size_t(kh)) * size_t(d);
const size_t dst = (size_t(uint(pos0) + t) * size_t(nkh) + size_t(kh)) * size_t(d);

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float v = float(k_raw[src + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);
const float pos = float(uint(rope_pos0) + t);

for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  const float x1 = (float(k_raw[src + j + half_r]) * inv) * (1.0f + float(k_norm[j + half_r]));
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  k_cache[dst + j] = float16_t(x0 * c - x1 * s);
  k_cache[dst + j + half_r] = float16_t(x1 * c + x0 * s);
}
for (uint j = rdim + lane; j < d; j += 32u) {
  const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  k_cache[dst + j] = float16_t(v);
}
for (uint j = lane; j < d; j += 32u) {
  v_cache[dst + j] = float16_t(float(v_raw[src + j]));
}

#elif defined(QWEN4_QSA_KV_PUT_F16_MROPE)
// Applies k_norm (1+w) + interleaved 3D partial NeoX mRoPE and writes K and V into FP16 KV cache at pos0 + t.
const uint kh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nkh = uint(num_kv_heads);
if (kh >= nkh || t >= uint(rows)) return;

const uint d = uint(head_dim);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
const uint r = uint(rows);
const size_t src = (size_t(t) * size_t(nkh) + size_t(kh)) * size_t(d);
const size_t dst = (size_t(uint(pos0) + t) * size_t(nkh) + size_t(kh)) * size_t(d);

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float v = float(k_raw[src + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);

for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  const float x1 = (float(k_raw[src + j + half_r]) * inv) * (1.0f + float(k_norm[j + half_r]));
  const uint axis = mrope_axis[j];
  const float pos = float(pos3d[size_t(axis) * size_t(r) + size_t(t)]);
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  k_cache[dst + j] = float16_t(x0 * c - x1 * s);
  k_cache[dst + j + half_r] = float16_t(x1 * c + x0 * s);
}
for (uint j = rdim + lane; j < d; j += 32u) {
  const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  k_cache[dst + j] = float16_t(v);
}
for (uint j = lane; j < d; j += 32u) {
  v_cache[dst + j] = float16_t(float(v_raw[src + j]));
}

#elif defined(QWEN4_QSA_KV_PUT_Q8)
// Applies k_norm (1+w) + partial NeoX RoPE (at rope_pos0 + t), quantizes K and V to symmetric per-head INT8 + F32 scale,
// and writes into Q8 KV cache at pos0 + t.
// One 32-lane simdgroup owns one (t, kh).
const uint kh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nkh = uint(num_kv_heads);
if (kh >= nkh || t >= uint(rows)) return;

const uint d = uint(head_dim);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
const size_t src = (size_t(t) * size_t(nkh) + size_t(kh)) * size_t(d);
const size_t pos_head = size_t(uint(pos0) + t) * size_t(nkh) + size_t(kh);
const size_t dst = pos_head * size_t(d);

float ss = 0.0f;
float v_max = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float kv = float(k_raw[src + i]);
  ss += kv * kv;
  v_max = max(v_max, fabs(float(v_raw[src + i])));
}
ss = simd_sum(ss);
v_max = simd_max(v_max);

const float inv = rsqrt(ss / float(d) + eps);
const float pos = float(uint(rope_pos0) + t);

// Pass 1: find max_abs of post-RoPE K across this head.
float k_max = 0.0f;
for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  const float x1 = (float(k_raw[src + j + half_r]) * inv) * (1.0f + float(k_norm[j + half_r]));
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  k_max = max(k_max, fabs(x0 * c - x1 * s));
  k_max = max(k_max, fabs(x1 * c + x0 * s));
}
for (uint j = rdim + lane; j < d; j += 32u) {
  const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  k_max = max(k_max, fabs(v));
}
k_max = simd_max(k_max);

const float k_sc = (k_max > 0.0f) ? (k_max / 127.0f) : 1.0f;
const float k_inv_sc = (k_max > 0.0f) ? (127.0f / k_max) : 0.0f;
const float v_sc = (v_max > 0.0f) ? (v_max / 127.0f) : 1.0f;
const float v_inv_sc = (v_max > 0.0f) ? (127.0f / v_max) : 0.0f;

if (lane == 0u) {
  k_scales[pos_head] = k_sc;
  v_scales[pos_head] = v_sc;
}

// Pass 2: quantize and store K and V codes.
for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  const float x1 = (float(k_raw[src + j + half_r]) * inv) * (1.0f + float(k_norm[j + half_r]));
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  const int8_t q0 = int8_t(clamp(rint((x0 * c - x1 * s) * k_inv_sc), -127.0f, 127.0f));
  const int8_t q1 = int8_t(clamp(rint((x1 * c + x0 * s) * k_inv_sc), -127.0f, 127.0f));
  k_codes[dst + j] = uint8_t(q0);
  k_codes[dst + j + half_r] = uint8_t(q1);
}
for (uint j = rdim + lane; j < d; j += 32u) {
  const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  const int8_t qv = int8_t(clamp(rint(v * k_inv_sc), -127.0f, 127.0f));
  k_codes[dst + j] = uint8_t(qv);
}
for (uint j = lane; j < d; j += 32u) {
  const int8_t qv = int8_t(clamp(rint(float(v_raw[src + j]) * v_inv_sc), -127.0f, 127.0f));
  v_codes[dst + j] = uint8_t(qv);
}

#elif defined(QWEN4_QSA_KV_PUT_Q8_MROPE)
// Applies k_norm (1+w) + interleaved 3D partial NeoX mRoPE, quantizes K/V to Q8, writes at pos0 + t.
const uint kh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nkh = uint(num_kv_heads);
if (kh >= nkh || t >= uint(rows)) return;

const uint d = uint(head_dim);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
const uint r = uint(rows);
const size_t src = (size_t(t) * size_t(nkh) + size_t(kh)) * size_t(d);
const size_t pos_head = size_t(uint(pos0) + t) * size_t(nkh) + size_t(kh);
const size_t dst = pos_head * size_t(d);

float ss = 0.0f;
float v_max = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float kv = float(k_raw[src + i]);
  ss += kv * kv;
  v_max = max(v_max, fabs(float(v_raw[src + i])));
}
ss = simd_sum(ss);
v_max = simd_max(v_max);

const float inv = rsqrt(ss / float(d) + eps);

float k_max = 0.0f;
for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  const float x1 = (float(k_raw[src + j + half_r]) * inv) * (1.0f + float(k_norm[j + half_r]));
  const uint axis = mrope_axis[j];
  const float pos = float(pos3d[size_t(axis) * size_t(r) + size_t(t)]);
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  k_max = max(k_max, fabs(x0 * c - x1 * s));
  k_max = max(k_max, fabs(x1 * c + x0 * s));
}
for (uint j = rdim + lane; j < d; j += 32u) {
  const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  k_max = max(k_max, fabs(v));
}
k_max = simd_max(k_max);

const float k_sc = (k_max > 0.0f) ? (k_max / 127.0f) : 1.0f;
const float k_inv_sc = (k_max > 0.0f) ? (127.0f / k_max) : 0.0f;
const float v_sc = (v_max > 0.0f) ? (v_max / 127.0f) : 1.0f;
const float v_inv_sc = (v_max > 0.0f) ? (127.0f / v_max) : 0.0f;

if (lane == 0u) {
  k_scales[pos_head] = k_sc;
  v_scales[pos_head] = v_sc;
}

for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  const float x1 = (float(k_raw[src + j + half_r]) * inv) * (1.0f + float(k_norm[j + half_r]));
  const uint axis = mrope_axis[j];
  const float pos = float(pos3d[size_t(axis) * size_t(r) + size_t(t)]);
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  const int8_t q0 = int8_t(clamp(rint((x0 * c - x1 * s) * k_inv_sc), -127.0f, 127.0f));
  const int8_t q1 = int8_t(clamp(rint((x1 * c + x0 * s) * k_inv_sc), -127.0f, 127.0f));
  k_codes[dst + j] = uint8_t(q0);
  k_codes[dst + j + half_r] = uint8_t(q1);
}
for (uint j = rdim + lane; j < d; j += 32u) {
  const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
  const int8_t qv = int8_t(clamp(rint(v * k_inv_sc), -127.0f, 127.0f));
  k_codes[dst + j] = uint8_t(qv);
}
for (uint j = lane; j < d; j += 32u) {
  const int8_t qv = int8_t(clamp(rint(float(v_raw[src + j]) * v_inv_sc), -127.0f, 127.0f));
  v_codes[dst + j] = uint8_t(qv);
}

#elif defined(QWEN4_QSA_ATTEND_F16)
// Causal dense GQA online-softmax attention over FP16 KV cache + fused sigmoid(gate) multiply.
// One 32-lane simdgroup owns one (t, qh).
const uint qh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(num_q_heads);
if (qh >= nqh || t >= uint(rows)) return;

const uint nkh = uint(num_kv_heads);
const uint gqa = nqh / nkh;
const uint kh = qh / gqa;
const uint d = uint(head_dim);
const uint kv_len = uint(pos0) + t + 1u;
const size_t q_base = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(d);

float q_reg[D_SLOTS];
float acc[D_SLOTS];
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  q_reg[di] = (j < d) ? float(q[q_base + j]) : 0.0f;
  acc[di] = 0.0f;
}

float m = -INFINITY;
float l = 0.0f;
const size_t kv_stride = size_t(nkh) * size_t(d);
const size_t kh_off = size_t(kh) * size_t(d);

for (uint p = 0u; p < kv_len; ++p) {
  const size_t kv_base = size_t(p) * kv_stride + kh_off;
  float dot = 0.0f;
  for (uint di = 0u; di < uint(D_SLOTS); ++di) {
    const uint j = lane + di * 32u;
    if (j < d) {
      dot += q_reg[di] * float(k_cache[kv_base + j]);
    }
  }
  const float score = simd_sum(dot) * scale;
  const float m_new = max(m, score);
  const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
  const float w = exp(score - m_new);
  l = l * alpha + w;
  m = m_new;

  for (uint di = 0u; di < uint(D_SLOTS); ++di) {
    const uint j = lane + di * 32u;
    if (j < d) {
      acc[di] = acc[di] * alpha + w * float(v_cache[kv_base + j]);
    }
  }
}

const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  if (j < d) {
    const float gv = float(gate[q_base + j]);
    const float eg = exp(-fabs(gv));
    const float sig = (gv < 0.0f ? eg : 1.0f) / (1.0f + eg);
    out[q_base + j] = static_cast<OutT>((acc[di] * inv_l) * sig);
  }
}

#elif defined(QWEN4_QSA_ATTEND_Q8)
// Causal dense GQA online-softmax attention over Q8 KV cache + fused sigmoid(gate) multiply.
// One 32-lane simdgroup owns one (t, qh).
const uint qh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(num_q_heads);
if (qh >= nqh || t >= uint(rows)) return;

const uint nkh = uint(num_kv_heads);
const uint gqa = nqh / nkh;
const uint kh = qh / gqa;
const uint d = uint(head_dim);
const uint kv_len = uint(pos0) + t + 1u;
const size_t q_base = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(d);

float q_reg[D_SLOTS];
float acc[D_SLOTS];
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  q_reg[di] = (j < d) ? float(q[q_base + j]) : 0.0f;
  acc[di] = 0.0f;
}

float m = -INFINITY;
float l = 0.0f;
const size_t kv_stride = size_t(nkh) * size_t(d);
const size_t kh_off = size_t(kh) * size_t(d);

for (uint p = 0u; p < kv_len; ++p) {
  const size_t pos_head = size_t(p) * size_t(nkh) + size_t(kh);
  const size_t kv_base = size_t(p) * kv_stride + kh_off;
  const float k_sc = float(k_scales[pos_head]);
  const float v_sc = float(v_scales[pos_head]);

  float dot = 0.0f;
  for (uint di = 0u; di < uint(D_SLOTS); ++di) {
    const uint j = lane + di * 32u;
    if (j < d) {
      const float kv = float(int8_t(k_codes[kv_base + j]));
      dot += q_reg[di] * kv;
    }
  }
  const float score = (simd_sum(dot) * k_sc) * scale;
  const float m_new = max(m, score);
  const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
  const float w = exp(score - m_new);
  l = l * alpha + w;
  m = m_new;

  const float wv = w * v_sc;
  for (uint di = 0u; di < uint(D_SLOTS); ++di) {
    const uint j = lane + di * 32u;
    if (j < d) {
      const float vv = float(int8_t(v_codes[kv_base + j]));
      acc[di] = acc[di] * alpha + wv * vv;
    }
  }
}

const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  if (j < d) {
    const float gv = float(gate[q_base + j]);
    const float eg = exp(-fabs(gv));
    const float sig = (gv < 0.0f ? eg : 1.0f) / (1.0f + eg);
    out[q_base + j] = static_cast<OutT>((acc[di] * inv_l) * sig);
  }
}

#elif defined(QWEN4_QSA_SPARSE_ATTEND_F16)
// Sparse GQA gather-attention over selected KV token positions in FP16 KV cache
// + fused sigmoid(gate) multiply. One 32-lane simdgroup owns one (t, qh).
const uint qh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(num_q_heads);
if (qh >= nqh || t >= uint(rows)) return;

const uint nkh = uint(num_kv_heads);
const uint gqa = nqh / nkh;
const uint kh = qh / gqa;
const uint d = uint(head_dim);
const uint n_sel = selected_counts[t];
const size_t sel_base = size_t(t) * size_t(uint(max_sel));
const size_t q_base = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(d);

float q_reg[D_SLOTS];
float acc[D_SLOTS];
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  q_reg[di] = (j < d) ? float(q[q_base + j]) : 0.0f;
  acc[di] = 0.0f;
}

float m = -INFINITY;
float l = 0.0f;
const size_t kv_stride = size_t(nkh) * size_t(d);
const size_t kh_off = size_t(kh) * size_t(d);

for (uint si = 0u; si < n_sel; ++si) {
  const uint p = selected_pos[sel_base + size_t(si)];
  const size_t kv_base = size_t(p) * kv_stride + kh_off;
  float dot = 0.0f;
  for (uint di = 0u; di < uint(D_SLOTS); ++di) {
    const uint j = lane + di * 32u;
    if (j < d) {
      dot += q_reg[di] * float(k_cache[kv_base + j]);
    }
  }
  const float score = simd_sum(dot) * scale;
  const float m_new = max(m, score);
  const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
  const float w = exp(score - m_new);
  l = l * alpha + w;
  m = m_new;

  for (uint di = 0u; di < uint(D_SLOTS); ++di) {
    const uint j = lane + di * 32u;
    if (j < d) {
      acc[di] = acc[di] * alpha + w * float(v_cache[kv_base + j]);
    }
  }
}

const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  if (j < d) {
    const float gv = float(gate[q_base + j]);
    const float eg = exp(-fabs(gv));
    const float sig = (gv < 0.0f ? eg : 1.0f) / (1.0f + eg);
    out[q_base + j] = static_cast<OutT>((acc[di] * inv_l) * sig);
  }
}

#elif defined(QWEN4_QSA_SPARSE_ATTEND_Q8)
// Sparse GQA gather-attention over selected KV token positions in Q8 KV cache
// + fused sigmoid(gate) multiply. One 32-lane simdgroup owns one (t, qh).
const uint qh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(num_q_heads);
if (qh >= nqh || t >= uint(rows)) return;

const uint nkh = uint(num_kv_heads);
const uint gqa = nqh / nkh;
const uint kh = qh / gqa;
const uint d = uint(head_dim);
const uint n_sel = selected_counts[t];
const size_t sel_base = size_t(t) * size_t(uint(max_sel));
const size_t q_base = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(d);

float q_reg[D_SLOTS];
float acc[D_SLOTS];
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  q_reg[di] = (j < d) ? float(q[q_base + j]) : 0.0f;
  acc[di] = 0.0f;
}

float m = -INFINITY;
float l = 0.0f;
const size_t kv_stride = size_t(nkh) * size_t(d);
const size_t kh_off = size_t(kh) * size_t(d);

for (uint si = 0u; si < n_sel; ++si) {
  const uint p = selected_pos[sel_base + size_t(si)];
  const size_t pos_head = size_t(p) * size_t(nkh) + size_t(kh);
  const size_t kv_base = size_t(p) * kv_stride + kh_off;
  const float k_sc = float(k_scales[pos_head]);
  const float v_sc = float(v_scales[pos_head]);

  float dot = 0.0f;
  for (uint di = 0u; di < uint(D_SLOTS); ++di) {
    const uint j = lane + di * 32u;
    if (j < d) {
      const float kv = float(int8_t(k_codes[kv_base + j]));
      dot += q_reg[di] * kv;
    }
  }
  const float score = (simd_sum(dot) * k_sc) * scale;
  const float m_new = max(m, score);
  const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
  const float w = exp(score - m_new);
  l = l * alpha + w;
  m = m_new;

  const float wv = w * v_sc;
  for (uint di = 0u; di < uint(D_SLOTS); ++di) {
    const uint j = lane + di * 32u;
    if (j < d) {
      const float vv = float(int8_t(v_codes[kv_base + j]));
      acc[di] = acc[di] * alpha + wv * vv;
    }
  }
}

const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  if (j < d) {
    const float gv = float(gate[q_base + j]);
    const float eg = exp(-fabs(gv));
    const float sig = (gv < 0.0f ? eg : 1.0f) / (1.0f + eg);
    out[q_base + j] = static_cast<OutT>((acc[di] * inv_l) * sig);
  }
}

#else
#error "qwen4_qsa.metal requires a QWEN4_QSA_* variant macro"
#endif
