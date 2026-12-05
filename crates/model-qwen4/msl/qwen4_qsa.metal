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

#else
#error "qwen4_qsa.metal requires a QWEN4_QSA_* variant macro"
#endif
