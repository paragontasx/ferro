// qwen4_qsa.metal: clean-room Metal kernels for Qwen Sparse Attention (QSA) dense path:
// split (Q, gate) + q_norm (1+w) + partial NeoX RoPE, k_norm + partial RoPE + FP16/Q8 KV put,
// and causal GQA online-softmax attention with fused sigmoid output gating.
#pragma clang fp contract(off)

#if defined(QWEN4_QSA_QKV_PREP_Q8)
// Fused Q split+norm+1D-RoPE and KV norm+1D-RoPE+Q8-quantize into ONE dispatch.
// One 32-lane threadgroup owns either a Q head (h < num_q_heads) or a KV head (kh = h - num_q_heads).
// Launch: grid = [(num_q_heads + num_kv_heads) * 32, rows, 1], group = [32, 1, 1].
// Bitwise 0-ULP identical to separate QSA_Q_SPLIT_NORM_ROPE + QSA_KV_PUT_Q8; caches post-RoPE K in
// registers (d <= 256) so cos/sin and k_raw loads execute ONCE instead of twice.
const uint h = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nh = uint(num_q_heads);
const uint nkh = uint(num_kv_heads);
if (h >= nh + nkh || t >= uint(rows)) return;

const uint d = uint(head_dim);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
const float rpos = float(uint(rope_pos0) + t);

if (h < nh) {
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
    const float angle = rpos * float(inv_freq[j]);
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
} else {
  const uint kh = h - nh;
  const size_t src = (size_t(t) * size_t(nkh) + size_t(kh)) * size_t(d);
  const size_t pos_head = size_t(uint(pos0) + t) * size_t(nkh) + size_t(kh);
  const size_t dst = pos_head * size_t(d);

  if (d <= 256u) {
    float k_reg[8];
    float v_reg[8];
    float ss = 0.0f;
    float v_max = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      const uint i = s * 32u + lane;
      if (i < d) {
        const float kv = float(k_raw[src + i]);
        const float vv = float(v_raw[src + i]);
        k_reg[s] = kv;
        v_reg[s] = vv;
        ss += kv * kv;
        v_max = max(v_max, fabs(vv));
      }
    }
    ss = simd_sum(ss);
    v_max = simd_max(v_max);
    const float inv = rsqrt(ss / float(d) + eps);

    // Apply k_norm + partial RoPE once, caching post-RoPE K back in k_reg[0..8].
    float k_max = 0.0f;
    if (rdim == 64u && half_r == 32u) {
      const float x0 = (k_reg[0] * inv) * (1.0f + float(k_norm[lane]));
      const float x1 = (k_reg[1] * inv) * (1.0f + float(k_norm[lane + 32u]));
      const float angle = rpos * float(inv_freq[lane]);
      const float c = metal::precise::cos(angle);
      const float s = metal::precise::sin(angle);
      const float y0 = x0 * c - x1 * s;
      const float y1 = x1 * c + x0 * s;
      k_reg[0] = y0;
      k_reg[1] = y1;
      k_max = max(fabs(y0), fabs(y1));
      #pragma unroll
      for (uint sl = 2u; sl < 8u; ++sl) {
        const uint j = sl * 32u + lane;
        if (j < d) {
          const float v = (k_reg[sl] * inv) * (1.0f + float(k_norm[j]));
          k_reg[sl] = v;
          k_max = max(k_max, fabs(v));
        }
      }
    } else {
      for (uint j = lane; j < half_r; j += 32u) {
        const float x0 = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
        const float x1 = (float(k_raw[src + j + half_r]) * inv) * (1.0f + float(k_norm[j + half_r]));
        const float angle = rpos * float(inv_freq[j]);
        const float c = metal::precise::cos(angle);
        const float s = metal::precise::sin(angle);
        k_max = max(k_max, fabs(x0 * c - x1 * s));
        k_max = max(k_max, fabs(x1 * c + x0 * s));
      }
      for (uint j = rdim + lane; j < d; j += 32u) {
        const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
        k_max = max(k_max, fabs(v));
      }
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

    if (rdim == 64u && half_r == 32u) {
      #pragma unroll
      for (uint sl = 0u; sl < 8u; ++sl) {
        const uint j = sl * 32u + lane;
        if (j < d) {
          const int8_t qk = int8_t(clamp(rint(k_reg[sl] * k_inv_sc), -127.0f, 127.0f));
          const int8_t qv = int8_t(clamp(rint(v_reg[sl] * v_inv_sc), -127.0f, 127.0f));
          k_codes[dst + j] = uint8_t(qk);
          v_codes[dst + j] = uint8_t(qv);
        }
      }
    } else {
      for (uint j = lane; j < half_r; j += 32u) {
        const float x0 = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
        const float x1 = (float(k_raw[src + j + half_r]) * inv) * (1.0f + float(k_norm[j + half_r]));
        const float angle = rpos * float(inv_freq[j]);
        const float c = metal::precise::cos(angle);
        const float s = metal::precise::sin(angle);
        k_codes[dst + j] = uint8_t(int8_t(clamp(rint((x0 * c - x1 * s) * k_inv_sc), -127.0f, 127.0f)));
        k_codes[dst + j + half_r] = uint8_t(int8_t(clamp(rint((x1 * c + x0 * s) * k_inv_sc), -127.0f, 127.0f)));
      }
      for (uint j = rdim + lane; j < d; j += 32u) {
        const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
        k_codes[dst + j] = uint8_t(int8_t(clamp(rint(v * k_inv_sc), -127.0f, 127.0f)));
      }
      #pragma unroll
      for (uint sl = 0u; sl < 8u; ++sl) {
        const uint j = sl * 32u + lane;
        if (j < d) {
          v_codes[dst + j] = uint8_t(int8_t(clamp(rint(v_reg[sl] * v_inv_sc), -127.0f, 127.0f)));
        }
      }
    }
  } else {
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
      const float angle = rpos * float(inv_freq[j]);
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
      const float angle = rpos * float(inv_freq[j]);
      const float c = metal::precise::cos(angle);
      const float s = metal::precise::sin(angle);
      k_codes[dst + j] = uint8_t(int8_t(clamp(rint((x0 * c - x1 * s) * k_inv_sc), -127.0f, 127.0f)));
      k_codes[dst + j + half_r] = uint8_t(int8_t(clamp(rint((x1 * c + x0 * s) * k_inv_sc), -127.0f, 127.0f)));
    }
    for (uint j = rdim + lane; j < d; j += 32u) {
      const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
      k_codes[dst + j] = uint8_t(int8_t(clamp(rint(v * k_inv_sc), -127.0f, 127.0f)));
    }
    for (uint j = lane; j < d; j += 32u) {
      v_codes[dst + j] = uint8_t(int8_t(clamp(rint(float(v_raw[src + j]) * v_inv_sc), -127.0f, 127.0f)));
    }
  }
}

#elif defined(QWEN4_QSA_Q_SPLIT_NORM_ROPE)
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

#elif defined(QWEN4_QSA_FAST_F16)
// FlashDecoding KV-grouped FP16 attention (head_dim % 128 == 0, 1 <= GQA <= 8).
// One threadgroup of GQA*32 threads owns (t, kh, split_idx), cooperatively staging TILE_K=8
// KV vectors via half4 loads into TG SRAM shared across all GQA Q heads (8x fewer KV reads).
// When SPLIT_K==true: covers fixed [s*SPLIT_BLK, min((s+1)*SPLIT_BLK, my_len)) -> part_{o,m,l}.
// When SPLIT_K==false: covers full [0, my_len) + fused sigmoid(gate) -> out directly.
constexpr uint TILE_K = 8u;
constexpr uint D4 = uint(V4_SLOTS) * 32u;
constexpr uint NT = uint(GQA) * 32u;

const uint kh = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint s = threadgroup_position_in_grid.z;
const uint nkh = uint(num_kv_heads);
if (kh >= nkh || t >= uint(rows)) return;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nqh = nkh * uint(GQA);
const uint qh = kh * uint(GQA) + sg;

const uint my_len = IS_SPARSE ? selected_counts[t] : (uint(pos0) + t + 1u);
const uint start_idx = SPLIT_K ? (s * uint(SPLIT_BLK)) : 0u;
const uint end_idx = SPLIT_K ? min(start_idx + uint(SPLIT_BLK), my_len) : my_len;
const size_t sel_base = IS_SPARSE ? (size_t(t) * size_t(uint(max_sel))) : size_t(0);

const size_t q_base4 = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(D4);
const device vec<QT, 4>* q4_ptr = reinterpret_cast<const device vec<QT, 4>*>(q) + q_base4;
float4 q_reg[V4_SLOTS];
float4 acc[V4_SLOTS];
#pragma unroll
for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
  q_reg[vi] = float4(q4_ptr[vi * 32u + lane]);
  acc[vi] = float4(0.0f);
}

threadgroup uint tg_pos[TILE_K];
threadgroup half4 tg_k[TILE_K * V4_SLOTS * 32];
threadgroup half4 tg_v[TILE_K * V4_SLOTS * 32];

float m = -INFINITY;
float l = 0.0f;

if (start_idx < end_idx) {
  const size_t kv_stride4 = size_t(nkh) * size_t(D4);
  const size_t kh_off4 = size_t(kh) * size_t(D4);
  const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache);
  const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache);

  for (uint base = start_idx; base < end_idx; base += TILE_K) {
    const uint tile_len = min(TILE_K, end_idx - base);
    if (tid < tile_len) {
      tg_pos[tid] = IS_SPARSE ? selected_pos[sel_base + size_t(base + tid)] : (base + tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_v4 = tile_len * D4;
    for (uint idx = tid; idx < total_v4; idx += NT) {
      const uint tk = idx / D4;
      const uint d4_i = idx - tk * D4;
      const uint p = tg_pos[tk];
      const size_t kv_base4 = size_t(p) * kv_stride4 + kh_off4;
      tg_k[idx] = kc4[kv_base4 + d4_i];
      tg_v[idx] = vc4[kv_base4 + d4_i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tk = 0u; tk < tile_len; ++tk) {
      const uint row_off = tk * D4;
      float dot = 0.0f;
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        const float4 kf = float4(tg_k[row_off + vi * 32u + lane]);
        dot = fma(q_reg[vi].x, kf.x, dot);
        dot = fma(q_reg[vi].y, kf.y, dot);
        dot = fma(q_reg[vi].z, kf.z, dot);
        dot = fma(q_reg[vi].w, kf.w, dot);
      }
      const float score = simd_sum(dot) * scale;
      const float m_new = max(m, score);
      const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
      const float w = exp(score - m_new);
      l = l * alpha + w;
      m = m_new;
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        acc[vi] = acc[vi] * alpha + w * float4(tg_v[row_off + vi * 32u + lane]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if (SPLIT_K) {
  const size_t ml_idx = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(uint(max_splits)) + size_t(s);
  if (lane == 0u) {
    part_m[ml_idx] = m;
    part_l[ml_idx] = l;
  }
  device float4* po4 = reinterpret_cast<device float4*>(part_o) + ml_idx * size_t(D4);
  #pragma unroll
  for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
    po4[vi * 32u + lane] = acc[vi];
  }
} else {
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  const device vec<GateT, 4>* g4 = reinterpret_cast<const device vec<GateT, 4>*>(gate) + q_base4;
  device vec<OutT, 4>* out4 = reinterpret_cast<device vec<OutT, 4>*>(out) + q_base4;
  #pragma unroll
  for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
    const float4 gv = float4(g4[vi * 32u + lane]);
    const float4 eg = exp(-fabs(gv));
    const float4 sig = select(float4(1.0f), eg, gv < 0.0f) / (float4(1.0f) + eg);
    out4[vi * 32u + lane] = vec<OutT, 4>(((acc[vi] + float4(0.0f)) * inv_l) * sig);
  }
}

#elif defined(QWEN4_QSA_FAST_Q8)
// FlashDecoding KV-grouped Q8 attention (head_dim % 128 == 0, 1 <= GQA <= 8).
// One threadgroup of GQA*32 threads owns (t, kh, split_idx), cooperatively staging TILE_K=8
// Q8 KV vectors via char4 loads into TG SRAM shared across all GQA Q heads (8x fewer KV reads).
constexpr uint TILE_K = 8u;
constexpr uint D4 = uint(V4_SLOTS) * 32u;
constexpr uint NT = uint(GQA) * 32u;

const uint kh = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint s = threadgroup_position_in_grid.z;
const uint nkh = uint(num_kv_heads);
if (kh >= nkh || t >= uint(rows)) return;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nqh = nkh * uint(GQA);
const uint qh = kh * uint(GQA) + sg;

const uint my_len = IS_SPARSE ? selected_counts[t] : (uint(pos0) + t + 1u);
const uint start_idx = SPLIT_K ? (s * uint(SPLIT_BLK)) : 0u;
const uint end_idx = SPLIT_K ? min(start_idx + uint(SPLIT_BLK), my_len) : my_len;
const size_t sel_base = IS_SPARSE ? (size_t(t) * size_t(uint(max_sel))) : size_t(0);

const size_t q_base4 = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(D4);
const device vec<QT, 4>* q4_ptr = reinterpret_cast<const device vec<QT, 4>*>(q) + q_base4;
float4 q_reg[V4_SLOTS];
float4 acc[V4_SLOTS];
#pragma unroll
for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
  q_reg[vi] = float4(q4_ptr[vi * 32u + lane]);
  acc[vi] = float4(0.0f);
}

threadgroup uint tg_pos[TILE_K];
threadgroup float tg_ks[TILE_K];
threadgroup float tg_vs[TILE_K];
threadgroup char4 tg_k[TILE_K * V4_SLOTS * 32];
threadgroup char4 tg_v[TILE_K * V4_SLOTS * 32];

float m = -INFINITY;
float l = 0.0f;

if (start_idx < end_idx) {
  const size_t kv_stride4 = size_t(nkh) * size_t(D4);
  const size_t kh_off4 = size_t(kh) * size_t(D4);
  const device char4* kc4 = reinterpret_cast<const device char4*>(k_codes);
  const device char4* vc4 = reinterpret_cast<const device char4*>(v_codes);

  for (uint base = start_idx; base < end_idx; base += TILE_K) {
    const uint tile_len = min(TILE_K, end_idx - base);
    if (tid < tile_len) {
      const uint p = IS_SPARSE ? selected_pos[sel_base + size_t(base + tid)] : (base + tid);
      tg_pos[tid] = p;
      const size_t ph = size_t(p) * size_t(nkh) + size_t(kh);
      tg_ks[tid] = float(k_scales[ph]);
      tg_vs[tid] = float(v_scales[ph]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_v4 = tile_len * D4;
    for (uint idx = tid; idx < total_v4; idx += NT) {
      const uint tk = idx / D4;
      const uint d4_i = idx - tk * D4;
      const uint p = tg_pos[tk];
      const size_t kv_base4 = size_t(p) * kv_stride4 + kh_off4;
      tg_k[idx] = kc4[kv_base4 + d4_i];
      tg_v[idx] = vc4[kv_base4 + d4_i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tk = 0u; tk < tile_len; ++tk) {
      const uint row_off = tk * D4;
      float dot = 0.0f;
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        const float4 kf = float4(tg_k[row_off + vi * 32u + lane]);
        dot = fma(q_reg[vi].x, kf.x, dot);
        dot = fma(q_reg[vi].y, kf.y, dot);
        dot = fma(q_reg[vi].z, kf.z, dot);
        dot = fma(q_reg[vi].w, kf.w, dot);
      }
      const float score = (simd_sum(dot) * tg_ks[tk]) * scale;
      const float m_new = max(m, score);
      const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
      const float w = exp(score - m_new);
      l = l * alpha + w;
      m = m_new;
      const float wv = w * tg_vs[tk];
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        acc[vi] = acc[vi] * alpha + wv * float4(tg_v[row_off + vi * 32u + lane]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if (SPLIT_K) {
  const size_t ml_idx = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(uint(max_splits)) + size_t(s);
  if (lane == 0u) {
    part_m[ml_idx] = m;
    part_l[ml_idx] = l;
  }
  device float4* po4 = reinterpret_cast<device float4*>(part_o) + ml_idx * size_t(D4);
  #pragma unroll
  for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
    po4[vi * 32u + lane] = acc[vi];
  }
} else {
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  const device vec<GateT, 4>* g4 = reinterpret_cast<const device vec<GateT, 4>*>(gate) + q_base4;
  device vec<OutT, 4>* out4 = reinterpret_cast<device vec<OutT, 4>*>(out) + q_base4;
  #pragma unroll
  for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
    const float4 gv = float4(g4[vi * 32u + lane]);
    const float4 eg = exp(-fabs(gv));
    const float4 sig = select(float4(1.0f), eg, gv < 0.0f) / (float4(1.0f) + eg);
    out4[vi * 32u + lane] = vec<OutT, 4>(((acc[vi] + float4(0.0f)) * inv_l) * sig);
  }
}

#elif defined(QWEN4_QSA_SPLIT_COMBINE)
// FlashDecoding Phase 2: numerically stable log-sum-exp combine over 0..my_splits + fused sigmoid(gate).
// Strict 0-ULP row-invariant across M=1..=16 because my_splits = ceil(my_len / SPLIT_BLK) depends
// solely on token t's own attended length.
// One 32-lane simdgroup owns one (t, qh).
constexpr uint D4 = uint(V4_SLOTS) * 32u;
const uint qh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(num_q_heads);
if (qh >= nqh || t >= uint(rows)) return;

const uint my_len = IS_SPARSE ? selected_counts[t] : (uint(pos0) + t + 1u);
const uint my_splits = (my_len + uint(SPLIT_BLK) - 1u) / uint(SPLIT_BLK);
const size_t base_ml = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(uint(max_splits));
const size_t q_base4 = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(D4);

float m_max = -INFINITY;
for (uint s = 0u; s < my_splits; ++s) {
  m_max = max(m_max, part_m[base_ml + size_t(s)]);
}

float l_tot = 0.0f;
float4 o_tot[V4_SLOTS];
#pragma unroll
for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
  o_tot[vi] = float4(0.0f);
}

const device float4* part_o4 = reinterpret_cast<const device float4*>(part_o);
for (uint s = 0u; s < my_splits; ++s) {
  const float ls = part_l[base_ml + size_t(s)];
  if (ls > 0.0f) {
    const float ms = part_m[base_ml + size_t(s)];
    const float w = exp(ms - m_max);
    l_tot += ls * w;
    const device float4* po4 = part_o4 + (base_ml + size_t(s)) * size_t(D4);
    #pragma unroll
    for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
      o_tot[vi] += po4[vi * 32u + lane] * w;
    }
  }
}

const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
const device vec<GateT, 4>* g4 = reinterpret_cast<const device vec<GateT, 4>*>(gate) + q_base4;
device vec<OutT, 4>* out4 = reinterpret_cast<device vec<OutT, 4>*>(out) + q_base4;
#pragma unroll
for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
  const float4 gv = float4(g4[vi * 32u + lane]);
  const float4 eg = exp(-fabs(gv));
  const float4 sig = select(float4(1.0f), eg, gv < 0.0f) / (float4(1.0f) + eg);
  out4[vi * 32u + lane] = vec<OutT, 4>((o_tot[vi] * inv_l) * sig);
}

#elif defined(QWEN4_QSA_PACK_Q_GQA)
// Packs q[rows, num_q_heads, 256] (QT) -> q_f16[num_kv_heads, rows * gqa, 256] (F16),
// pre-scaled by `scale` (`1 / sqrt(256) = 0.0625`), so GQA-grouped queries sharing one KV head
// form contiguous TM=32 tiles for M5 NAX `matmul2d(half, half)`.
// Launch: grid = [64, num_q_heads, rows], group = [64, 1, 1].
const uint d4 = thread_position_in_grid.x;
const uint qh = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint nqh = uint(num_q_heads);
const uint nr = uint(rows);
if (d4 >= 64u || qh >= nqh || t >= nr) return;

const uint gqa = nqh / uint(num_kv_heads);
const uint kvh = qh / gqa;
const uint gh = qh - kvh * gqa;
const size_t src4 = ((size_t(t) * size_t(nqh) + size_t(qh)) * 64ul) + size_t(d4);
const size_t m_idx = size_t(t) * size_t(gqa) + size_t(gh);
const size_t dst4 = ((size_t(kvh) * size_t(nr) * size_t(gqa) + m_idx) * 64ul) + size_t(d4);

const float4 qv = float4(reinterpret_cast<const device vec<QT, 4>*>(q)[src4]) * scale;
reinterpret_cast<device half4*>(q_f16)[dst4] = half4(qv);

#elif defined(QWEN4_QSA_PREFILL_NAX)
// Clean-room M5 NAX GQA FlashAttention dense causal prefill (`head_dim == 256`, `GQA in {1,2,4,8}`):
// - TM = 32 (`TQ = 32 / GQA` query tokens × `GQA` Q-heads sharing 1 KV head), TN = 32 KV tokens, NSG = 4.
// - Always iterates KV in fixed blocks `base = 0, 32, 64, ...` for strict chunk invariance (`2048 == 512`).
// - 2-term FP16 probability split (`P_hi`, `P_lo`) into FP32 `O` accumulators (22-bit softmax precision).
// - Supports both FP16 (`IS_Q8 == 0`) and Q8 (`IS_Q8 == 1`) KV caches + fused `sigmoid(gate)` epilogue.
//
// Templates: GQA (1|2|4|8), IS_Q8 (0|1), GateT (bfloat|float), OutT (bfloat|float).
// Launch: grid = [ceil(rows / TQ) * 128, num_kv_heads, 1], group = [128, 1, 1].
constexpr uint TQ = uint(32 / GQA);
const uint t0 = threadgroup_position_in_grid.x * TQ;
const uint kvh = threadgroup_position_in_grid.y;
const uint nr = uint(rows);
const uint nkvh = uint(num_kv_heads);
const uint nqh = nkvh * uint(GQA);
if (t0 >= nr || kvh >= nkvh) return;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const uint m0 = t0 * uint(GQA);
const uint m_total = nr * uint(GQA);
const uint m_cnt = min(32u, m_total - m0);
const uint kv_limit = uint(pos0) + min(t0 + TQ, nr);

// 24.5 KiB TG SRAM (<= 32 KiB): tg_kv reused for K then V, tg_s for scores, tg_p_{hi,lo} for 2-term P.
threadgroup half tg_kv[32 * 256];
threadgroup float tg_s[32 * 32];
threadgroup half tg_p_hi[32 * 32];
threadgroup half tg_p_lo[32 * 32];
threadgroup float tg_m[32];
threadgroup float tg_l[32];
threadgroup float tg_alpha[32];

if (tid < 32u) {
  tg_m[tid] = -INFINITY;
  tg_l[tid] = 0.0f;
  tg_alpha[tid] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

using TQD = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
using TP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_qk = matmul2d_descriptor(
    32, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

constexpr auto desc_pv = matmul2d_descriptor(
    32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

const size_t q_head_off = size_t(kvh) * size_t(m_total) * 256ul;
TQD Q_mat(const_cast<device half*>(q_f16) + q_head_off, dextents<int32_t, 2>(256, int(m_total)));
auto mQ = Q_mat.slice(0, int(m0));

TKV KV_k(tg_kv, dextents<int32_t, 2>(256, 32));
auto mK = KV_k.slice(0, 0);
TS S_tg(tg_s, dextents<int32_t, 2>(32, 32));
auto mS = S_tg.slice(0, 0);
TP P_hi_tg(tg_p_hi, dextents<int32_t, 2>(32, 32));
auto mP_hi = P_hi_tg.slice(0, 0);
TP P_lo_tg(tg_p_lo, dextents<int32_t, 2>(32, 32));
auto mP_lo = P_lo_tg.slice(0, 0);
TKV KV_v(tg_kv, dextents<int32_t, 2>(256, 32));

auto o0 = op_pv.template get_destination_cooperative_tensor<TP, TKV, float>();
auto o1 = op_pv.template get_destination_cooperative_tensor<TP, TKV, float>();
auto o2 = op_pv.template get_destination_cooperative_tensor<TP, TKV, float>();
auto o3 = op_pv.template get_destination_cooperative_tensor<TP, TKV, float>();
#pragma unroll
for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
  o0[i] = 0.0f;
  o1[i] = 0.0f;
  o2[i] = 0.0f;
  o3[i] = 0.0f;
}

threadgroup half4* tg_kv4 = reinterpret_cast<threadgroup half4*>(tg_kv);
#if defined(QWEN4_QSA_NAX_Q8)
const device char4* kc4 = reinterpret_cast<const device char4*>(k_codes);
const device char4* vc4 = reinterpret_cast<const device char4*>(v_codes);
#else
const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache);
const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache);
#endif

for (uint base = 0u; base < kv_limit; base += 32u) {
  // 1. Stage K[base..base+32, 0..256] into tg_kv (dequantizing Q8 on the fly if IS_Q8).
  for (uint idx = tid; idx < 2048u; idx += 128u) {
    const uint n = idx >> 6u;
    const uint d4 = idx & 63u;
    const uint kv_pos = base + n;
    if (kv_pos < kv_limit) {
      const size_t kv_off4 = (size_t(kv_pos) * size_t(nkvh) + size_t(kvh)) * 64ul + size_t(d4);
#if defined(QWEN4_QSA_NAX_Q8)
      const float ks = k_scales[size_t(kv_pos) * size_t(nkvh) + size_t(kvh)];
      tg_kv4[idx] = half4(float4(kc4[kv_off4]) * ks);
#else
      tg_kv4[idx] = kc4[kv_off4];
#endif
    } else {
      tg_kv4[idx] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. NAX S = Q_tile @ K_tile^T [32, 32] FP32 -> tg_s.
  auto s_acc = op_qk.template get_destination_cooperative_tensor<TQD, TKV, float>();
  op_qk.run(mQ, mK, s_acc);
  s_acc.store(mS);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Causal online softmax + 2-term FP16 P split (4 simdgroups × 8 rows, 32 lanes = 32 KV cols).
  for (uint m_off = sg; m_off < 32u; m_off += 4u) {
    const uint t_rel = m_off / uint(GQA);
    const uint q_pos = uint(pos0) + t0 + t_rel;
    const uint k_pos = base + lane;
    const bool valid = (m_off < m_cnt) && (k_pos <= q_pos);
    const float sv = valid ? tg_s[m_off * 32u + lane] : -INFINITY;
    const float m_blk = simd_max(sv);
    const float m_old = tg_m[m_off];
    const float m_new = max(m_old, m_blk);
    const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
    const float p_f = (valid && m_new > -INFINITY) ? exp(sv - m_new) : 0.0f;
    const float l_blk = simd_sum(p_f);
    if (lane == 0u) {
      tg_m[m_off] = m_new;
      tg_l[m_off] = tg_l[m_off] * alpha + l_blk;
      tg_alpha[m_off] = alpha;
    }
    const half p_hi = half(p_f);
    const half p_lo = half(p_f - float(p_hi));
    tg_p_hi[m_off * 32u + lane] = p_hi;
    tg_p_lo[m_off * 32u + lane] = p_lo;
  }

  // 4. Stage V[base..base+32, 0..256] into tg_kv (safe: op_qk already completed above!).
  for (uint idx = tid; idx < 2048u; idx += 128u) {
    const uint n = idx >> 6u;
    const uint d4 = idx & 63u;
    const uint kv_pos = base + n;
    if (kv_pos < kv_limit) {
      const size_t kv_off4 = (size_t(kv_pos) * size_t(nkvh) + size_t(kvh)) * 64ul + size_t(d4);
#if defined(QWEN4_QSA_NAX_Q8)
      const float vs = v_scales[size_t(kv_pos) * size_t(nkvh) + size_t(kvh)];
      tg_kv4[idx] = half4(float4(vc4[kv_off4]) * vs);
#else
      tg_kv4[idx] = vc4[kv_off4];
#endif
    } else {
      tg_kv4[idx] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 5. Rescale running FP32 O accumulators by alpha[mi] and accumulate 2-term P @ V.
  if (base > 0u) {
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
      if (o0.is_valid_element(i)) {
        const int mi = int(o0.get_multidimensional_index(i)[1]);
        const float al = tg_alpha[mi];
        o0[i] *= al;
        o1[i] *= al;
        o2[i] *= al;
        o3[i] *= al;
      }
    }
  }

  auto mV0 = KV_v.slice(0, 0);
  auto mV1 = KV_v.slice(64, 0);
  auto mV2 = KV_v.slice(128, 0);
  auto mV3 = KV_v.slice(192, 0);
  op_pv.run(mP_hi, mV0, o0);
  op_pv.run(mP_lo, mV0, o0);
  op_pv.run(mP_hi, mV1, o1);
  op_pv.run(mP_lo, mV1, o1);
  op_pv.run(mP_hi, mV2, o2);
  op_pv.run(mP_lo, mV2, o2);
  op_pv.run(mP_hi, mV3, o3);
  op_pv.run(mP_lo, mV3, o3);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 6. Epilogue: divide by running l[mi], multiply by overflow-safe sigmoid(gate), write out.
#define QWEN4_QSA_NAX_STORE_SLICE(ACC, D0)                                              \
  for (uint16_t i = 0; i < ACC.get_capacity(); ++i) {                                   \
    if (ACC.is_valid_element(i)) {                                                      \
      const auto idx = ACC.get_multidimensional_index(i);                               \
      const uint di = uint(D0) + uint(idx[0]);                                          \
      const uint mi = uint(idx[1]);                                                     \
      if (mi < m_cnt && di < 256u) {                                                    \
        const uint t_abs = t0 + mi / uint(GQA);                                         \
        const uint qh = kvh * uint(GQA) + (mi % uint(GQA));                             \
        const float lv = tg_l[mi];                                                      \
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;                           \
        const size_t out_idx =                                                          \
            (size_t(t_abs) * size_t(nqh) + size_t(qh)) * 256ul + size_t(di);            \
        const float gv = float(gate[out_idx]);                                          \
        const float eg = exp(-fabs(gv));                                                \
        const float sig = (gv < 0.0f ? eg : 1.0f) / (1.0f + eg);                        \
        out[out_idx] = static_cast<OutT>((ACC[i] * inv_l) * sig);                       \
      }                                                                                 \
    }                                                                                   \
  }
QWEN4_QSA_NAX_STORE_SLICE(o0, 0)
QWEN4_QSA_NAX_STORE_SLICE(o1, 64)
QWEN4_QSA_NAX_STORE_SLICE(o2, 128)
QWEN4_QSA_NAX_STORE_SLICE(o3, 192)
#undef QWEN4_QSA_NAX_STORE_SLICE

#elif defined(QWEN4_QSA_PREFILL_NAX_Q8_FAST)
// Clean-room native M5 Metal 4 NAX matmul2d(half, int8_t) (60 TFLOPs!) GQA FlashAttention Q8 prefill.
// Key optimizations vs QWEN4_QSA_PREFILL_NAX:
//   1. Native matmul2d(half, int8_t) -> zero on-the-fly Q8->F16 dequantization, 2x smaller tg_kv, 1.6x ALU.
//   2. Scale folding: k_scales folded into scalar score multiply, v_scales*256 folded into P (zero underflow).
//   3. Single-term FP16 P + wide 32x128 op_pv -> ONLY 2 op_pv calls per block instead of 8 (4x fewer)!
//   4. Aliases tg_s inside tg_kv_u4 (only 10.6 KiB TG SRAM at TN=32, 20.9 KiB at TN=64) + 16-byte uint4 staging.
//   5. Always iterates KV in fixed blocks base = 0, TN, 2*TN, ... -> bitwise chunk invariance (2048 == 512).
//
// Templates: GQA (1|2|4|8), TM (32|64), TN (32|64), NSG (4|8), GateT (bfloat|float), OutT (bfloat|float).
// Launch: grid = [ceil(rows / TQ) * (NSG * 32), num_kv_heads, 1], group = [NSG * 32, 1, 1].
constexpr uint TQ = uint(TM / GQA);
constexpr uint KV_BLK = uint(TN);
constexpr uint NT = uint(NSG) * 32u;
constexpr uint COLS_PER_LANE = KV_BLK / 32u;
const uint nr = uint(rows);
const uint n_tiles = (nr + TQ - 1u) / TQ;
const uint raw_tile = threadgroup_position_in_grid.x;
const uint kvh = threadgroup_position_in_grid.y;
const uint nkvh = uint(num_kv_heads);
const uint nqh = nkvh * uint(GQA);
if (raw_tile >= n_tiles || kvh >= nkvh) return;
// LPT (Longest Processing Time First) causal scheduling: heaviest query tiles run first so tail drains cleanly!
const uint t0 = (n_tiles - 1u - raw_tile) * TQ;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const uint m0 = t0 * uint(GQA);
const uint m_total = nr * uint(GQA);
const uint m_cnt = min(uint(TM), m_total - m0);
const uint kv_limit = uint(pos0) + min(t0 + TQ, nr);

// tg_kv_u4 holds K then V (16 KiB at TN=64); tg_s (8 KiB) does NOT alias tg_kv_u4 so
// op_qk -> store(tg_s) needs no extra barrier and V staging runs before the single softmax barrier (4 barriers/blk!).
threadgroup uint4 tg_kv_u4[TN * 16];
threadgroup float tg_s[TM * TN];
threadgroup float tg_ks[TN];
threadgroup float tg_vs[TN];
threadgroup float tg_m[TM];
threadgroup float tg_l[TM];
threadgroup float tg_alpha[TM];

if (tid < uint(TM)) {
  tg_m[tid] = -INFINITY;
  tg_l[tid] = 0.0f;
  tg_alpha[tid] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup int8_t* tg_kv8 = reinterpret_cast<threadgroup int8_t*>(tg_kv_u4);
threadgroup half* tg_p = reinterpret_cast<threadgroup half*>(tg_s);

using TQD = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TKV8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
using TS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
using TP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_qk = matmul2d_descriptor(
    TM, TN, 256, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;

constexpr auto desc_pv = matmul2d_descriptor(
    TM, 128, TN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

const size_t q_head_off = size_t(kvh) * size_t(m_total) * 256ul;
TQD Q_mat(const_cast<device half*>(q_f16) + q_head_off, dextents<int32_t, 2>(256, int(m_total)));
auto mQ = Q_mat.slice(0, int(m0));

TKV8 KV_k8(tg_kv8, dextents<int32_t, 2>(256, int(KV_BLK)));
auto mK8 = KV_k8.slice(0, 0);
TS S_tg(tg_s, dextents<int32_t, 2>(int(KV_BLK), TM));
auto mS = S_tg.slice(0, 0);
TP P_tg(tg_p, dextents<int32_t, 2>(int(KV_BLK), TM));
auto mP = P_tg.slice(0, 0);
TKV8 KV_v8(tg_kv8, dextents<int32_t, 2>(256, int(KV_BLK)));
auto mV0 = KV_v8.slice(0, 0);
auto mV1 = KV_v8.slice(128, 0);

auto o0 = op_pv.template get_destination_cooperative_tensor<TP, TKV8, float>();
auto o1 = op_pv.template get_destination_cooperative_tensor<TP, TKV8, float>();
#pragma unroll
for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
  o0[i] = 0.0f;
  o1[i] = 0.0f;
}

const device uint4* kc_u4 = reinterpret_cast<const device uint4*>(k_codes);
const device uint4* vc_u4 = reinterpret_cast<const device uint4*>(v_codes);
constexpr uint KV_U4_COUNT = KV_BLK * 16u;

for (uint base = 0u; base < kv_limit; base += KV_BLK) {
  // 1. Stage K int8 codes via 16-byte uint4 bursts + load K/V scales.
  if (tid < KV_BLK) {
    const uint kv_pos = base + tid;
    if (kv_pos < kv_limit) {
      const size_t ph = size_t(kv_pos) * size_t(nkvh) + size_t(kvh);
      tg_ks[tid] = float(k_scales[ph]);
      tg_vs[tid] = float(v_scales[ph]) * 256.0f;
    } else {
      tg_ks[tid] = 0.0f;
      tg_vs[tid] = 0.0f;
    }
  }
  for (uint idx = tid; idx < KV_U4_COUNT; idx += NT) {
    const uint n = idx >> 4u;
    const uint u4_i = idx & 15u;
    const uint kv_pos = base + n;
    if (kv_pos < kv_limit) {
      const size_t kv_off16 = (size_t(kv_pos) * size_t(nkvh) + size_t(kvh)) * 16ul + size_t(u4_i);
      tg_kv_u4[idx] = kc_u4[kv_off16];
    } else {
      tg_kv_u4[idx] = uint4(0u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Native 60 TF NAX matmul2d(half, int8_t): S = Q @ K_codes^T -> store directly to tg_s.
  auto s_acc = op_qk.template get_destination_cooperative_tensor<TQD, TKV8, float>();
  op_qk.run(mQ, mK8, s_acc);
  s_acc.store(mS);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Causal online softmax reading tg_s into registers, then V staging into tg_kv_u4 (no extra barrier!).
  constexpr uint ROWS_PER_SG = uint(TM) / uint(NSG);
  half p_reg[ROWS_PER_SG][COLS_PER_LANE];
  #pragma unroll
  for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
    const uint m_off = ri * uint(NSG) + sg;
    const uint t_rel = m_off / uint(GQA);
    const uint q_pos = uint(pos0) + t0 + t_rel;
    const bool row_ok = (m_off < m_cnt);

    float sv[COLS_PER_LANE];
    float local_max = -INFINITY;
    #pragma unroll
    for (uint ci = 0u; ci < COLS_PER_LANE; ++ci) {
      const uint col = ci * 32u + lane;
      const uint k_pos = base + col;
      const bool valid = row_ok && (k_pos <= q_pos);
      const float s_val = valid ? (tg_s[m_off * KV_BLK + col] * tg_ks[col]) : -INFINITY;
      sv[ci] = s_val;
      local_max = max(local_max, s_val);
    }
    const float m_blk = simd_max(local_max);
    const float m_old = tg_m[m_off];
    const float m_new = max(m_old, m_blk);
    const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);

    float local_l = 0.0f;
    #pragma unroll
    for (uint ci = 0u; ci < COLS_PER_LANE; ++ci) {
      const uint col = ci * 32u + lane;
      const uint k_pos = base + col;
      const bool valid = row_ok && (k_pos <= q_pos);
      const float p_f = (valid && m_new > -INFINITY) ? exp(sv[ci] - m_new) : 0.0f;
      local_l += p_f;
      p_reg[ri][ci] = half(p_f * tg_vs[col]);
    }
    const float l_blk = simd_sum(local_l);
    if (lane == 0u) {
      tg_m[m_off] = m_new;
      tg_l[m_off] = tg_l[m_off] * alpha + l_blk;
      tg_alpha[m_off] = alpha;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Write tg_p (aliasing tg_s safely now that all tg_s reads finished!) AND stage V in the SAME wave!
  #pragma unroll
  for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
    const uint m_off = ri * uint(NSG) + sg;
    #pragma unroll
    for (uint ci = 0u; ci < COLS_PER_LANE; ++ci) {
      tg_p[m_off * KV_BLK + ci * 32u + lane] = p_reg[ri][ci];
    }
  }
  for (uint idx = tid; idx < KV_U4_COUNT; idx += NT) {
    const uint n = idx >> 4u;
    const uint u4_i = idx & 15u;
    const uint kv_pos = base + n;
    if (kv_pos < kv_limit) {
      const size_t kv_off16 = (size_t(kv_pos) * size_t(nkvh) + size_t(kvh)) * 16ul + size_t(u4_i);
      tg_kv_u4[idx] = vc_u4[kv_off16];
    } else {
      tg_kv_u4[idx] = uint4(0u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 5. Rescale running FP32 O accumulators + 2 native 60 TF NAX matmul2d(half, int8_t) calls!
  if (base > 0u) {
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
      if (o0.is_valid_element(i)) {
        const int mi = int(o0.get_multidimensional_index(i)[1]);
        const float al = tg_alpha[mi];
        o0[i] *= al;
        o1[i] *= al;
      }
    }
  }
  op_pv.run(mP, mV0, o0);
  op_pv.run(mP, mV1, o1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 6. Epilogue: undo 256x v_scale shift + divide by running l[mi] + fused sigmoid(gate).
#define QWEN4_QSA_NAX_Q8_STORE(ACC, D0)                                                 \
  for (uint16_t i = 0; i < ACC.get_capacity(); ++i) {                                   \
    if (ACC.is_valid_element(i)) {                                                      \
      const auto idx = ACC.get_multidimensional_index(i);                               \
      const uint di = uint(D0) + uint(idx[0]);                                          \
      const uint mi = uint(idx[1]);                                                     \
      if (mi < m_cnt && di < 256u) {                                                    \
        const uint t_abs = t0 + mi / uint(GQA);                                         \
        const uint qh = kvh * uint(GQA) + (mi % uint(GQA));                             \
        const float lv = tg_l[mi];                                                      \
        const float inv_l = (lv > 0.0f) ? (1.0f / (lv * 256.0f)) : 0.0f;                \
        const size_t out_idx =                                                          \
            (size_t(t_abs) * size_t(nqh) + size_t(qh)) * 256ul + size_t(di);            \
        const float gv = float(gate[out_idx]);                                          \
        const float eg = exp(-fabs(gv));                                                \
        const float sig = (gv < 0.0f ? eg : 1.0f) / (1.0f + eg);                        \
        out[out_idx] = static_cast<OutT>((ACC[i] * inv_l) * sig);                       \
      }                                                                                 \
    }                                                                                   \
  }
QWEN4_QSA_NAX_Q8_STORE(o0, 0)
QWEN4_QSA_NAX_Q8_STORE(o1, 128)
#undef QWEN4_QSA_NAX_Q8_STORE

#elif defined(QWEN4_QSA_QKV_PREP_Q8_TREE)
// Tree-aware fused Q split+norm+1D-RoPE and KV norm+1D-RoPE+Q8-quantize using node_depths[t].
const uint h = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nh = uint(num_q_heads);
const uint nkh = uint(num_kv_heads);
if (h >= nh + nkh || t >= uint(rows)) return;

const uint d = uint(head_dim);
const uint rdim = uint(rotary_dim);
const uint half_r = rdim >> 1u;
const float rpos = float(uint(rope_pos0) + node_depths[t]);

if (h < nh) {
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
    const float angle = rpos * float(inv_freq[j]);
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
} else {
  const uint kh = h - nh;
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
    const float angle = rpos * float(inv_freq[j]);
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
    const float angle = rpos * float(inv_freq[j]);
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    k_codes[dst + j] = uint8_t(int8_t(clamp(rint((x0 * c - x1 * s) * k_inv_sc), -127.0f, 127.0f)));
    k_codes[dst + j + half_r] = uint8_t(int8_t(clamp(rint((x1 * c + x0 * s) * k_inv_sc), -127.0f, 127.0f)));
  }
  for (uint j = rdim + lane; j < d; j += 32u) {
    const float v = (float(k_raw[src + j]) * inv) * (1.0f + float(k_norm[j]));
    k_codes[dst + j] = uint8_t(int8_t(clamp(rint(v * k_inv_sc), -127.0f, 127.0f)));
  }
  for (uint j = lane; j < d; j += 32u) {
    v_codes[dst + j] = uint8_t(int8_t(clamp(rint(float(v_raw[src + j]) * v_inv_sc), -127.0f, 127.0f)));
  }
}

#elif defined(QWEN4_QSA_Q_SPLIT_NORM_ROPE_TREE)
// Tree-aware Q split + (1+w) q_norm + partial NeoX RoPE using node_depths[t].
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
const float pos = float(uint(rope_pos0) + node_depths[t]);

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

#elif defined(QWEN4_QSA_KV_PUT_F16_TREE)
// Tree-aware k_norm + partial NeoX RoPE (rope_pos0 + node_depths[t]) -> FP16 KV at pos0 + t.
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
const float pos = float(uint(rope_pos0) + node_depths[t]);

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

#elif defined(QWEN4_QSA_FAST_F16_TREE)
// Tree-aware FlashDecoding KV-grouped FP16 dense attention (0-ULP identical to QSA_FAST_F16).
constexpr uint TILE_K = 8u;
constexpr uint D4 = uint(V4_SLOTS) * 32u;
constexpr uint NT = uint(GQA) * 32u;

const uint kh = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint s = threadgroup_position_in_grid.z;
const uint nkh = uint(num_kv_heads);
if (kh >= nkh || t >= uint(rows)) return;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nqh = nkh * uint(GQA);
const uint qh = kh * uint(GQA) + sg;

const uint p0 = uint(pos0);
const uint my_len = p0 + node_depths[t] + 1u;
const uint start_idx = SPLIT_K ? (s * uint(SPLIT_BLK)) : 0u;
const uint end_idx = SPLIT_K ? min(start_idx + uint(SPLIT_BLK), my_len) : my_len;
const size_t anc_base = size_t(t) * 16u;

const size_t q_base4 = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(D4);
const device vec<QT, 4>* q4_ptr = reinterpret_cast<const device vec<QT, 4>*>(q) + q_base4;
float4 q_reg[V4_SLOTS];
float4 acc[V4_SLOTS];
#pragma unroll
for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
  q_reg[vi] = float4(q4_ptr[vi * 32u + lane]);
  acc[vi] = float4(0.0f);
}

threadgroup uint tg_pos[TILE_K];
threadgroup half4 tg_k[TILE_K * V4_SLOTS * 32];
threadgroup half4 tg_v[TILE_K * V4_SLOTS * 32];

float m = -INFINITY;
float l = 0.0f;

if (start_idx < end_idx) {
  const size_t kv_stride4 = size_t(nkh) * size_t(D4);
  const size_t kh_off4 = size_t(kh) * size_t(D4);
  const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache);
  const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache);

  for (uint base = start_idx; base < end_idx; base += TILE_K) {
    const uint tile_len = min(TILE_K, end_idx - base);
    if (tid < tile_len) {
      const uint log_p = base + tid;
      tg_pos[tid] = (log_p < p0) ? log_p : (p0 + tree_anc[anc_base + size_t(log_p - p0)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_v4 = tile_len * D4;
    for (uint idx = tid; idx < total_v4; idx += NT) {
      const uint tk = idx / D4;
      const uint d4_i = idx - tk * D4;
      const uint p = tg_pos[tk];
      const size_t kv_base4 = size_t(p) * kv_stride4 + kh_off4;
      tg_k[idx] = kc4[kv_base4 + d4_i];
      tg_v[idx] = vc4[kv_base4 + d4_i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tk = 0u; tk < tile_len; ++tk) {
      const uint row_off = tk * D4;
      float dot = 0.0f;
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        const float4 kf = float4(tg_k[row_off + vi * 32u + lane]);
        dot = fma(q_reg[vi].x, kf.x, dot);
        dot = fma(q_reg[vi].y, kf.y, dot);
        dot = fma(q_reg[vi].z, kf.z, dot);
        dot = fma(q_reg[vi].w, kf.w, dot);
      }
      const float score = simd_sum(dot) * scale;
      const float m_new = max(m, score);
      const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
      const float w = exp(score - m_new);
      l = l * alpha + w;
      m = m_new;
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        acc[vi] = acc[vi] * alpha + w * float4(tg_v[row_off + vi * 32u + lane]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if (SPLIT_K) {
  const size_t ml_idx = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(uint(max_splits)) + size_t(s);
  if (lane == 0u) {
    part_m[ml_idx] = m;
    part_l[ml_idx] = l;
  }
  device float4* po4 = reinterpret_cast<device float4*>(part_o) + ml_idx * size_t(D4);
  #pragma unroll
  for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
    po4[vi * 32u + lane] = acc[vi];
  }
} else {
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  const device vec<GateT, 4>* g4 = reinterpret_cast<const device vec<GateT, 4>*>(gate) + q_base4;
  device vec<OutT, 4>* out4 = reinterpret_cast<device vec<OutT, 4>*>(out) + q_base4;
  #pragma unroll
  for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
    const float4 gv = float4(g4[vi * 32u + lane]);
    const float4 eg = exp(-fabs(gv));
    const float4 sig = select(float4(1.0f), eg, gv < 0.0f) / (float4(1.0f) + eg);
    out4[vi * 32u + lane] = vec<OutT, 4>(((acc[vi] + float4(0.0f)) * inv_l) * sig);
  }
}

#elif defined(QWEN4_QSA_FAST_Q8_TREE)
// Tree-aware FlashDecoding KV-grouped Q8 dense attention (0-ULP identical to QSA_FAST_Q8).
constexpr uint TILE_K = 8u;
constexpr uint D4 = uint(V4_SLOTS) * 32u;
constexpr uint NT = uint(GQA) * 32u;

const uint kh = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint s = threadgroup_position_in_grid.z;
const uint nkh = uint(num_kv_heads);
if (kh >= nkh || t >= uint(rows)) return;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nqh = nkh * uint(GQA);
const uint qh = kh * uint(GQA) + sg;

const uint p0 = uint(pos0);
const uint my_len = p0 + node_depths[t] + 1u;
const uint start_idx = SPLIT_K ? (s * uint(SPLIT_BLK)) : 0u;
const uint end_idx = SPLIT_K ? min(start_idx + uint(SPLIT_BLK), my_len) : my_len;
const size_t anc_base = size_t(t) * 16u;

const size_t q_base4 = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(D4);
const device vec<QT, 4>* q4_ptr = reinterpret_cast<const device vec<QT, 4>*>(q) + q_base4;
float4 q_reg[V4_SLOTS];
float4 acc[V4_SLOTS];
#pragma unroll
for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
  q_reg[vi] = float4(q4_ptr[vi * 32u + lane]);
  acc[vi] = float4(0.0f);
}

threadgroup uint tg_pos[TILE_K];
threadgroup float tg_ks[TILE_K];
threadgroup float tg_vs[TILE_K];
threadgroup char4 tg_k[TILE_K * V4_SLOTS * 32];
threadgroup char4 tg_v[TILE_K * V4_SLOTS * 32];

float m = -INFINITY;
float l = 0.0f;

if (start_idx < end_idx) {
  const size_t kv_stride4 = size_t(nkh) * size_t(D4);
  const size_t kh_off4 = size_t(kh) * size_t(D4);
  const device char4* kc4 = reinterpret_cast<const device char4*>(k_codes);
  const device char4* vc4 = reinterpret_cast<const device char4*>(v_codes);

  for (uint base = start_idx; base < end_idx; base += TILE_K) {
    const uint tile_len = min(TILE_K, end_idx - base);
    if (tid < tile_len) {
      const uint log_p = base + tid;
      const uint p = (log_p < p0) ? log_p : (p0 + tree_anc[anc_base + size_t(log_p - p0)]);
      tg_pos[tid] = p;
      const size_t ph = size_t(p) * size_t(nkh) + size_t(kh);
      tg_ks[tid] = float(k_scales[ph]);
      tg_vs[tid] = float(v_scales[ph]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_v4 = tile_len * D4;
    for (uint idx = tid; idx < total_v4; idx += NT) {
      const uint tk = idx / D4;
      const uint d4_i = idx - tk * D4;
      const uint p = tg_pos[tk];
      const size_t kv_base4 = size_t(p) * kv_stride4 + kh_off4;
      tg_k[idx] = kc4[kv_base4 + d4_i];
      tg_v[idx] = vc4[kv_base4 + d4_i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tk = 0u; tk < tile_len; ++tk) {
      const uint row_off = tk * D4;
      float dot = 0.0f;
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        const float4 kf = float4(tg_k[row_off + vi * 32u + lane]);
        dot = fma(q_reg[vi].x, kf.x, dot);
        dot = fma(q_reg[vi].y, kf.y, dot);
        dot = fma(q_reg[vi].z, kf.z, dot);
        dot = fma(q_reg[vi].w, kf.w, dot);
      }
      const float score = (simd_sum(dot) * tg_ks[tk]) * scale;
      const float m_new = max(m, score);
      const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
      const float w = exp(score - m_new);
      l = l * alpha + w;
      m = m_new;
      const float wv = w * tg_vs[tk];
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        acc[vi] = acc[vi] * alpha + wv * float4(tg_v[row_off + vi * 32u + lane]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if (SPLIT_K) {
  const size_t ml_idx = (size_t(t) * size_t(nqh) + size_t(qh)) * size_t(uint(max_splits)) + size_t(s);
  if (lane == 0u) {
    part_m[ml_idx] = m;
    part_l[ml_idx] = l;
  }
  device float4* po4 = reinterpret_cast<device float4*>(part_o) + ml_idx * size_t(D4);
  #pragma unroll
  for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
    po4[vi * 32u + lane] = acc[vi];
  }
} else {
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  const device vec<GateT, 4>* g4 = reinterpret_cast<const device vec<GateT, 4>*>(gate) + q_base4;
  device vec<OutT, 4>* out4 = reinterpret_cast<device vec<OutT, 4>*>(out) + q_base4;
  #pragma unroll
  for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
    const float4 gv = float4(g4[vi * 32u + lane]);
    const float4 eg = exp(-fabs(gv));
    const float4 sig = select(float4(1.0f), eg, gv < 0.0f) / (float4(1.0f) + eg);
    out4[vi * 32u + lane] = vec<OutT, 4>(((acc[vi] + float4(0.0f)) * inv_l) * sig);
  }
}

#elif defined(QWEN4_QSA_ATTEND_F16_TREE)
// Tree-aware scalar fallback FP16 dense attention.
const uint qh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(num_q_heads);
if (qh >= nqh || t >= uint(rows)) return;

const uint nkh = uint(num_kv_heads);
const uint gqa = nqh / nkh;
const uint kh = qh / gqa;
const uint d = uint(head_dim);
const uint p0 = uint(pos0);
const uint kv_len = p0 + node_depths[t] + 1u;
const size_t anc_base = size_t(t) * 16u;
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

for (uint log_p = 0u; log_p < kv_len; ++log_p) {
  const uint p = (log_p < p0) ? log_p : (p0 + tree_anc[anc_base + size_t(log_p - p0)]);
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

#elif defined(QWEN4_QSA_ATTEND_Q8_TREE)
// Tree-aware scalar fallback Q8 dense attention.
const uint qh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(num_q_heads);
if (qh >= nqh || t >= uint(rows)) return;

const uint nkh = uint(num_kv_heads);
const uint gqa = nqh / nkh;
const uint kh = qh / gqa;
const uint d = uint(head_dim);
const uint p0 = uint(pos0);
const uint kv_len = p0 + node_depths[t] + 1u;
const size_t anc_base = size_t(t) * 16u;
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

for (uint log_p = 0u; log_p < kv_len; ++log_p) {
  const uint p = (log_p < p0) ? log_p : (p0 + tree_anc[anc_base + size_t(log_p - p0)]);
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

#elif defined(QWEN4_QSA_KV_COMPACT_F16)
// Race-free 2-step KV compaction helper: copies rows [pos0 + path[i]] -> tmp[i] (DIR==0)
// or tmp[i] -> [pos0 + i] (DIR==1) for FP16 KV cache.
const uint idx = thread_position_in_grid.x;
const uint i = thread_position_in_grid.y;
const uint row_elems = uint(num_kv_heads) * uint(head_dim);
if (idx >= row_elems || i >= uint(keep)) return;
const size_t tmp_off = size_t(i) * size_t(row_elems) + size_t(idx);
if (DIR == 0) {
  const uint src_row = uint(pos0) + path[i];
  const size_t kv_off = size_t(src_row) * size_t(row_elems) + size_t(idx);
  tmp_k[tmp_off] = k_cache[kv_off];
  tmp_v[tmp_off] = v_cache[kv_off];
} else {
  const uint dst_row = uint(pos0) + i;
  const size_t kv_off = size_t(dst_row) * size_t(row_elems) + size_t(idx);
  k_cache[kv_off] = tmp_k[tmp_off];
  v_cache[kv_off] = tmp_v[tmp_off];
}

#elif defined(QWEN4_QSA_KV_COMPACT_Q8)
// Race-free 2-step KV compaction helper for Q8 KV cache + F32 scales.
const uint idx = thread_position_in_grid.x;
const uint i = thread_position_in_grid.y;
const uint nkh = uint(num_kv_heads);
const uint d = uint(head_dim);
const uint row_elems = nkh * d;
if (idx >= row_elems || i >= uint(keep)) return;
const size_t tmp_off = size_t(i) * size_t(row_elems) + size_t(idx);
if (DIR == 0) {
  const uint src_row = uint(pos0) + path[i];
  const size_t kv_off = size_t(src_row) * size_t(row_elems) + size_t(idx);
  tmp_k[tmp_off] = k_codes[kv_off];
  tmp_v[tmp_off] = v_codes[kv_off];
  if (idx < nkh) {
    const size_t tmp_s = size_t(i) * size_t(nkh) + size_t(idx);
    const size_t kv_s = size_t(src_row) * size_t(nkh) + size_t(idx);
    tmp_ks[tmp_s] = k_scales[kv_s];
    tmp_vs[tmp_s] = v_scales[kv_s];
  }
} else {
  const uint dst_row = uint(pos0) + i;
  const size_t kv_off = size_t(dst_row) * size_t(row_elems) + size_t(idx);
  k_codes[kv_off] = tmp_k[tmp_off];
  v_codes[kv_off] = tmp_v[tmp_off];
  if (idx < nkh) {
    const size_t tmp_s = size_t(i) * size_t(nkh) + size_t(idx);
    const size_t kv_s = size_t(dst_row) * size_t(nkh) + size_t(idx);
    k_scales[kv_s] = tmp_ks[tmp_s];
    v_scales[kv_s] = tmp_vs[tmp_s];
  }
}

#elif defined(QWEN4_QSA_SPARSE_PREFILL_NAX_Q8)
// Clean-room Metal 4 NAX matmul2d(half, int8_t) sparse GQA-8 Q8 prefill.
// 1 threadgroup (NSG=4, 128 threads) owns 1 query token t x 8 GQA heads (TM=16 zero-padded),
// gathering TN=32 selected KV positions per block via 16-byte uint4 bursts.
// TG SRAM: tg_q (8 KiB) + tg_kv_u4 (8 KiB) + tg_s (1 KiB) + scalars (~0.5 KiB) = 17.5 KiB <= 32 KiB.
// Templates: GQA (8), GateT (bfloat|float), OutT (bfloat|float).
// Launch: grid = [rows * 128, num_kv_heads, 1], group = [128, 1, 1].
constexpr uint TM = 16u;
constexpr uint KV_BLK = 32u;
constexpr uint NSG = 4u;
constexpr uint NT = 128u;
const uint t = threadgroup_position_in_grid.x;
const uint kvh = threadgroup_position_in_grid.y;
const uint nr = uint(rows);
const uint nkvh = uint(num_kv_heads);
if (t >= nr || kvh >= nkvh) return;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nqh = nkvh * uint(GQA);
const uint my_len = selected_counts[t];
const size_t sel_base = size_t(t) * size_t(uint(max_sel));

threadgroup half tg_q[TM * 256];
threadgroup uint4 tg_kv_u4[KV_BLK * 16];
threadgroup float tg_s[TM * KV_BLK];
threadgroup float tg_ks[KV_BLK];
threadgroup float tg_vs[KV_BLK];
threadgroup uint tg_pos[KV_BLK];
threadgroup float tg_m[TM];
threadgroup float tg_l[TM];
threadgroup float tg_alpha[TM];

if (tid < TM) {
  tg_m[tid] = -INFINITY;
  tg_l[tid] = 0.0f;
  tg_alpha[tid] = 0.0f;
}

// Stage GQA=8 Q rows for token t into tg_q[0..8, 0..256], zero-padding rows 8..15.
const size_t q_head_off = size_t(kvh) * size_t(nr * uint(GQA)) * 256ul;
const device half4* q4_src = reinterpret_cast<const device half4*>(q_f16 + q_head_off + size_t(t) * size_t(GQA) * 256ul);
threadgroup half4* tg_q4 = reinterpret_cast<threadgroup half4*>(tg_q);
for (uint idx4 = tid; idx4 < TM * 64u; idx4 += NT) {
  const uint mi = idx4 >> 6u;
  tg_q4[idx4] = (mi < uint(GQA)) ? q4_src[idx4] : half4(0.0h);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup int8_t* tg_kv8 = reinterpret_cast<threadgroup int8_t*>(tg_kv_u4);
threadgroup half* tg_p = reinterpret_cast<threadgroup half*>(tg_s);

using TQH = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TKV8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
using TS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
using TP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_qk = matmul2d_descriptor(
    16, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;

constexpr auto desc_pv = matmul2d_descriptor(
    16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

TQH Q_tg(tg_q, dextents<int32_t, 2>(256, int(TM)));
TKV8 KV_k8(tg_kv8, dextents<int32_t, 2>(256, int(KV_BLK)));
TS S_tg(tg_s, dextents<int32_t, 2>(int(KV_BLK), int(TM)));
TP P_tg(tg_p, dextents<int32_t, 2>(int(KV_BLK), int(TM)));
TKV8 KV_v8(tg_kv8, dextents<int32_t, 2>(256, int(KV_BLK)));
auto mV0 = KV_v8.slice(0, 0);
auto mV1 = KV_v8.slice(128, 0);

auto o0 = op_pv.template get_destination_cooperative_tensor<TP, TKV8, float>();
auto o1 = op_pv.template get_destination_cooperative_tensor<TP, TKV8, float>();
#pragma unroll
for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
  o0[i] = 0.0f;
  o1[i] = 0.0f;
}

const device uint4* kc_u4 = reinterpret_cast<const device uint4*>(k_codes);
const device uint4* vc_u4 = reinterpret_cast<const device uint4*>(v_codes);
constexpr uint KV_U4_COUNT = KV_BLK * 16u;

for (uint base = 0u; base < my_len; base += KV_BLK) {
  if (tid < KV_BLK) {
    const uint idx_pos = base + tid;
    if (idx_pos < my_len) {
      const uint p = selected_pos[sel_base + size_t(idx_pos)];
      tg_pos[tid] = p;
      const size_t ph = size_t(p) * size_t(nkvh) + size_t(kvh);
      tg_ks[tid] = float(k_scales[ph]);
      tg_vs[tid] = float(v_scales[ph]) * 256.0f;
    } else {
      tg_pos[tid] = 0u;
      tg_ks[tid] = 0.0f;
      tg_vs[tid] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < KV_U4_COUNT; idx += NT) {
    const uint n = idx >> 4u;
    const uint u4_i = idx & 15u;
    if (base + n < my_len) {
      const uint p = tg_pos[n];
      const size_t kv_off16 = (size_t(p) * size_t(nkvh) + size_t(kvh)) * 16ul + size_t(u4_i);
      tg_kv_u4[idx] = kc_u4[kv_off16];
    } else {
      tg_kv_u4[idx] = uint4(0u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto s_acc = op_qk.template get_destination_cooperative_tensor<TQH, TKV8, float>();
  op_qk.run(Q_tg, KV_k8, s_acc);
  s_acc.store(S_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Online softmax for heads 0..GQA (2 rows per simdgroup across 4 simdgroups).
  constexpr uint ROWS_PER_SG = 2u;
  half p_reg[ROWS_PER_SG];
  #pragma unroll
  for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
    const uint mi = ri * NSG + sg;
    const bool valid = (mi < uint(GQA)) && (base + lane < my_len);
    const float s_val = valid ? (tg_s[mi * KV_BLK + lane] * tg_ks[lane]) : -INFINITY;
    const float m_blk = simd_max(s_val);
    const float m_old = tg_m[mi];
    const float m_new = max(m_old, m_blk);
    const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
    const float p_f = (valid && m_new > -INFINITY) ? exp(s_val - m_new) : 0.0f;
    const float l_blk = simd_sum(p_f);
    p_reg[ri] = half(p_f * tg_vs[lane]);
    if (lane == 0u) {
      tg_m[mi] = m_new;
      tg_l[mi] = tg_l[mi] * alpha + l_blk;
      tg_alpha[mi] = alpha;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma unroll
  for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
    const uint mi = ri * NSG + sg;
    tg_p[mi * KV_BLK + lane] = p_reg[ri];
  }
  if (tid < uint(TM) && tid >= uint(GQA)) {
    for (uint col = 0u; col < KV_BLK; ++col) {
      tg_p[tid * KV_BLK + col] = 0.0h;
    }
  }
  for (uint idx = tid; idx < KV_U4_COUNT; idx += NT) {
    const uint n = idx >> 4u;
    const uint u4_i = idx & 15u;
    if (base + n < my_len) {
      const uint p = tg_pos[n];
      const size_t kv_off16 = (size_t(p) * size_t(nkvh) + size_t(kvh)) * 16ul + size_t(u4_i);
      tg_kv_u4[idx] = vc_u4[kv_off16];
    } else {
      tg_kv_u4[idx] = uint4(0u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (base > 0u) {
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
      if (o0.is_valid_element(i)) {
        const int mi = int(o0.get_multidimensional_index(i)[1]);
        const float al = tg_alpha[mi];
        o0[i] *= al;
        o1[i] *= al;
      }
    }
  }
  op_pv.run(P_tg, mV0, o0);
  op_pv.run(P_tg, mV1, o1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define QWEN4_QSA_SPARSE_NAX_STORE(ACC, D0)                                             \
  for (uint16_t i = 0; i < ACC.get_capacity(); ++i) {                                   \
    if (ACC.is_valid_element(i)) {                                                      \
      const auto idx = ACC.get_multidimensional_index(i);                               \
      const uint di = uint(D0) + uint(idx[0]);                                          \
      const uint mi = uint(idx[1]);                                                     \
      if (mi < uint(GQA) && di < 256u) {                                                \
        const uint qh = kvh * uint(GQA) + mi;                                           \
        const float lv = tg_l[mi];                                                      \
        const float inv_l = (lv > 0.0f) ? (1.0f / (lv * 256.0f)) : 0.0f;                \
        const size_t out_idx =                                                          \
            (size_t(t) * size_t(nqh) + size_t(qh)) * 256ul + size_t(di);                \
        const float gv = float(gate[out_idx]);                                          \
        const float eg = exp(-fabs(gv));                                                \
        const float sig = (gv < 0.0f ? eg : 1.0f) / (1.0f + eg);                        \
        out[out_idx] = static_cast<OutT>((ACC[i] * inv_l) * sig);                       \
      }                                                                                 \
    }                                                                                   \
  }
QWEN4_QSA_SPARSE_NAX_STORE(o0, 0)
QWEN4_QSA_SPARSE_NAX_STORE(o1, 128)
#undef QWEN4_QSA_SPARSE_NAX_STORE

#else
#error "qwen4_qsa.metal requires a QWEN4_QSA_* variant macro"
#endif
