// qwen4_deltanet.metal: clean-room Metal kernels for Qwen4 Gated DeltaNet linear attention:
// causal depthwise conv1d + SiLU, FP32 L2-norm + q scaling, decay/beta prep,
// register-resident FP32 delta-rule recurrence, and gated RMSNorm (no +1.0 on weight).
#pragma clang fp contract(off)

#if defined(QWEN4_DN_CONV_SILU)
// Causal depthwise conv1d (dilation=1) + SiLU. Reads conv_state read-only.
const uint c = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint ch = uint(conv_dim);
if (c >= ch || t >= uint(rows)) return;

const uint k_sz = uint(conv_k);
const uint hist_len = k_sz - 1u;
const size_t w_base = size_t(c) * size_t(k_sz);

float acc = 0.0f;
for (uint tap = 0u; tap < k_sz; ++tap) {
  const uint v_idx = t + tap;
  float x_val;
  if (v_idx < hist_len) {
    x_val = float(conv_state[size_t(v_idx) * size_t(ch) + size_t(c)]);
  } else {
    x_val = float(qkv_raw[size_t(v_idx - hist_len) * size_t(ch) + size_t(c)]);
  }
  acc += float(conv_w[w_base + tap]) * x_val;
}
const float s = 1.0f / (1.0f + exp(-acc));
qkv_act[size_t(t) * size_t(ch) + size_t(c)] = static_cast<OutT>(acc * s);

#elif defined(QWEN4_DN_PREP_QK)
// FP32 L2-norm (eps=1e-6) on q and k, and scale q by 1/sqrt(k_dim).
// One 32-lane simdgroup owns one (t, kh).
const uint kh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nkh = uint(k_heads);
if (kh >= nkh || t >= uint(rows)) return;

const uint kd = uint(k_dim);
const uint q_len = nkh * kd;
const size_t row_base = size_t(t) * size_t(conv_dim);
const size_t q_src = row_base + size_t(kh) * size_t(kd);
const size_t k_src = row_base + size_t(q_len) + size_t(kh) * size_t(kd);
const size_t dst_base = (size_t(t) * size_t(nkh) + size_t(kh)) * size_t(kd);

float ss_q = 0.0f;
float ss_k = 0.0f;
for (uint i = lane; i < kd; i += 32u) {
  const float qv = float(qkv_act[q_src + i]);
  const float kv = float(qkv_act[k_src + i]);
  ss_q += qv * qv;
  ss_k += kv * kv;
}
ss_q = simd_sum(ss_q);
ss_k = simd_sum(ss_k);

const float inv_q = rsqrt(ss_q + 1e-6f) * q_scale;
const float inv_k = rsqrt(ss_k + 1e-6f);

for (uint i = lane; i < kd; i += 32u) {
  q_norm[dst_base + i] = float(qkv_act[q_src + i]) * inv_q;
  k_norm[dst_base + i] = float(qkv_act[k_src + i]) * inv_k;
}

#elif defined(QWEN4_DN_PREP_DECAY)
// decay = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b) in FP32.
const uint vh = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint nvh = uint(v_heads);
if (vh >= nvh || t >= uint(rows)) return;

const size_t idx = size_t(t) * size_t(nvh) + size_t(vh);
const float x_sp = float(a[idx]) + float(dt_bias[vh]);
float sp;
if (x_sp > 20.0f) {
  sp = x_sp;
} else if (x_sp < -20.0f) {
  sp = exp(x_sp);
} else {
  sp = log(1.0f + exp(x_sp));
}
const float g = -exp(float(a_log[vh])) * sp;
decay[idx] = exp(g);
beta[idx] = 1.0f / (1.0f + exp(-float(b[idx])));

#elif defined(QWEN4_DN_RECURRENCE)
// Register-resident FP32 delta-rule recurrence over `rows` tokens.
// One 32-lane simdgroup owns (vh, v_tile = dv0..dv0+V_TILE), splitting k_dim across the 32 lanes.
// State S[vh, dk, dv] is loaded once before the token loop and stored once after.
const uint v_tile_idx = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint vh = thread_position_in_grid.y;
const uint nvh = uint(v_heads);
const uint vd = uint(v_dim);
const uint dv0 = v_tile_idx * uint(V_TILE);
if (vh >= nvh || dv0 >= vd) return;

const uint nkh = uint(k_heads);
const uint kd = uint(k_dim);
const uint repeat = nvh / nkh;
const uint kh = vh / repeat;
const uint v_offset_in_qkv = 2u * nkh * kd + vh * vd;
const size_t s_head_base = size_t(vh) * size_t(kd) * size_t(vd);

float s_reg[K_SLOTS][V_TILE];
for (uint ki = 0u; ki < uint(K_SLOTS); ++ki) {
  const uint dk = lane + ki * 32u;
  if (dk < kd) {
    const size_t row_off = s_head_base + size_t(dk) * size_t(vd);
    for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
      const uint dv = dv0 + vi;
      s_reg[ki][vi] = (dv < vd) ? state_s[row_off + dv] : 0.0f;
    }
  } else {
    for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
      s_reg[ki][vi] = 0.0f;
    }
  }
}

const uint nr = uint(rows);
for (uint t = 0u; t < nr; ++t) {
  const size_t qk_base = (size_t(t) * size_t(nkh) + size_t(kh)) * size_t(kd);
  const size_t ab_idx = size_t(t) * size_t(nvh) + size_t(vh);
  const float dec = decay[ab_idx];
  const float bet = beta[ab_idx];

  float q_reg[K_SLOTS];
  float k_reg[K_SLOTS];
  for (uint ki = 0u; ki < uint(K_SLOTS); ++ki) {
    const uint dk = lane + ki * 32u;
    if (dk < kd) {
      q_reg[ki] = q_norm[qk_base + dk];
      k_reg[ki] = k_norm[qk_base + dk];
    } else {
      q_reg[ki] = 0.0f;
      k_reg[ki] = 0.0f;
    }
  }

  const size_t v_base = size_t(t) * size_t(conv_dim) + size_t(v_offset_in_qkv);
  float v_reg[V_TILE];
  for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
    const uint dv = dv0 + vi;
    v_reg[vi] = (dv < vd) ? float(qkv_act[v_base + dv]) : 0.0f;
  }

  // 1. S <- decay * S, and 2. kv_mem = sum_k(S * k)
  float kv_part[V_TILE];
  for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
    kv_part[vi] = 0.0f;
  }
  for (uint ki = 0u; ki < uint(K_SLOTS); ++ki) {
    const float kk = k_reg[ki];
    for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
      const float sv = s_reg[ki][vi] * dec;
      s_reg[ki][vi] = sv;
      kv_part[vi] += sv * kk;
    }
  }

  // 3. delta = (v - kv_mem) * beta
  float delta[V_TILE];
  for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
    const float kv_mem = simd_sum(kv_part[vi]);
    delta[vi] = (v_reg[vi] - kv_mem) * bet;
  }

  // 4. S <- S + outer(k, delta), and 5. y = sum_k(S * q)
  float y_part[V_TILE];
  for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
    y_part[vi] = 0.0f;
  }
  for (uint ki = 0u; ki < uint(K_SLOTS); ++ki) {
    const float kk = k_reg[ki];
    const float qq = q_reg[ki];
    for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
      const float sv = s_reg[ki][vi] + kk * delta[vi];
      s_reg[ki][vi] = sv;
      y_part[vi] += sv * qq;
    }
  }

  const size_t y_base = (size_t(t) * size_t(nvh) + size_t(vh)) * size_t(vd);
  for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
    const float y_val = simd_sum(y_part[vi]);
    const uint dv = dv0 + vi;
    if (lane == vi && dv < vd) {
      y_out[y_base + dv] = y_val;
    }
  }
}

// Write updated state S back to device memory once.
for (uint ki = 0u; ki < uint(K_SLOTS); ++ki) {
  const uint dk = lane + ki * 32u;
  if (dk < kd) {
    const size_t row_off = s_head_base + size_t(dk) * size_t(vd);
    for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
      const uint dv = dv0 + vi;
      if (dv < vd) {
        state_s[row_off + dv] = s_reg[ki][vi];
      }
    }
  }
}

#elif defined(QWEN4_DN_RMSNORM_GATED)
// Qwen4MoeTextRMSNormGated (NO +1.0 on weight):
// out[i] = (y[i] * rsqrt(mean(y^2) + eps)) * weight[i] * gate_act(z[i]).
// One 32-lane simdgroup owns one (t, vh).
const uint vh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nvh = uint(v_heads);
if (vh >= nvh || t >= uint(rows)) return;

const uint vd = uint(v_dim);
const size_t base = (size_t(t) * size_t(nvh) + size_t(vh)) * size_t(vd);

float ss = 0.0f;
for (uint i = lane; i < vd; i += 32u) {
  const float v = float(y[base + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(vd) + eps);

for (uint i = lane; i < vd; i += 32u) {
  const float y_norm = (float(y[base + i]) * inv) * float(weight[i]);
  const float zv = float(z[base + i]);
  const float sig = 1.0f / (1.0f + exp(-zv));
  const float g = USE_SILU ? (zv * sig) : sig;
  out[base + i] = static_cast<OutT>(y_norm * g);
}

#else
#error "qwen4_deltanet.metal requires a QWEN4_DN_* variant macro"
#endif
