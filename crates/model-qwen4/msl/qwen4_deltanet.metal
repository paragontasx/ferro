// qwen4_deltanet.metal: clean-room Metal kernels for Qwen4 Gated DeltaNet linear attention:
// - causal depthwise conv1d + overflow-safe SiLU
// - FP32 L2-norm + q scaling, decay/beta prep
// - coalesced S[v_heads, v_dim, k_dim] register-resident FP32 delta-rule recurrence:
//   * QWEN4_DN_RECURRENCE_VEC4: float4 512-byte coalesced state bursts + TB=16 TG-staged prefill
//     with strict 0-ULP row invariance across rows = 1, 8, 512
//   * QWEN4_DN_RECURRENCE: scalar coalesced fallback for small synthetic test dims (< 128)
// - gated RMSNorm (no +1.0 on weight, overflow-safe SiLU/sigmoid).
#pragma clang fp contract(off)

#if defined(QWEN4_DN_CONV_SILU)
// Causal depthwise conv1d (dilation=1) + overflow-safe SiLU. Reads conv_state read-only.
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
const float e = exp(-fabs(acc));
const float silu_v = (acc < 0.0f ? acc * e : acc) / (1.0f + e);
qkv_act[size_t(t) * size_t(ch) + size_t(c)] = static_cast<OutT>(silu_v);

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
const float bv = float(b[idx]);
const float eb = exp(-fabs(bv));
beta[idx] = (bv < 0.0f ? eb : 1.0f) / (1.0f + eb);

#elif defined(QWEN4_DN_RECURRENCE_VEC4)
// Coalesced S[vh, dv, dk] vectorized float4 delta-rule recurrence (k_dim % 128 == 0, v_dim % 4 == 0).
// One 32-lane simdgroup owns (vh, dv0..dv0+3); each lane owns K4_SLOTS contiguous float4 chunks
// along dk -> 100% coalesced 512-byte bursts for S load/store.
// When STAGE_TG==true (rows > 1), all simdgroups in the threadgroup cooperatively stage TB=16
// tokens of q_norm, k_norm, decay, beta into 16 KiB TG SRAM (8x fewer global reads) while
// running the EXACT same FP32 inner arithmetic -> strict 0-ULP invariance with rows==1!
constexpr uint TB = 16u;
constexpr uint K4 = uint(K4_SLOTS) * 32u;

const uint vh = threadgroup_position_in_grid.y;
const uint nvh = uint(v_heads);
if (vh >= nvh) return;

const uint tid = thread_index_in_threadgroup;
const uint nt = threads_per_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint v_tile_idx = thread_position_in_grid.x / 32u;
const uint vd = uint(v_dim);
const uint dv0 = v_tile_idx * 4u;
const bool active = (dv0 < vd);

const uint nkh = uint(k_heads);
const uint kd = K4 * 4u;
const uint repeat = nvh / nkh;
const uint kh = vh / repeat;
const uint v_offset_in_qkv = 2u * nkh * kd + vh * vd;
const size_t s_head_base4 = size_t(vh) * size_t(vd) * size_t(K4);

device float4* state_s4 = reinterpret_cast<device float4*>(state_s);
float4 s_reg[K4_SLOTS][4];
if (active) {
  #pragma unroll
  for (uint vi = 0u; vi < 4u; ++vi) {
    const size_t row4 = s_head_base4 + size_t(dv0 + vi) * size_t(K4);
    #pragma unroll
    for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
      s_reg[ki][vi] = state_s4[row4 + ki * 32u + lane];
    }
  }
}

const device float4* qn4 = reinterpret_cast<const device float4*>(q_norm);
const device float4* kn4 = reinterpret_cast<const device float4*>(k_norm);
const uint nr = uint(rows);

if (STAGE_TG) {
  threadgroup float4 tg_q[TB * K4_SLOTS * 32];
  threadgroup float4 tg_k[TB * K4_SLOTS * 32];
  threadgroup float tg_dec[TB];
  threadgroup float tg_bet[TB];

  for (uint t0 = 0u; t0 < nr; t0 += TB) {
    const uint blk = min(TB, nr - t0);
    if (tid < blk) {
      const size_t ab_idx = size_t(t0 + tid) * size_t(nvh) + size_t(vh);
      tg_dec[tid] = decay[ab_idx];
      tg_bet[tid] = beta[ab_idx];
    }
    const uint total_k4 = blk * K4;
    for (uint idx = tid; idx < total_k4; idx += nt) {
      const uint dt = idx / K4;
      const uint k4_i = idx - dt * K4;
      const size_t qk_base4 = (size_t(t0 + dt) * size_t(nkh) + size_t(kh)) * size_t(K4);
      tg_q[idx] = qn4[qk_base4 + k4_i];
      tg_k[idx] = kn4[qk_base4 + k4_i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      for (uint dt = 0u; dt < blk; ++dt) {
        const uint t = t0 + dt;
        const float dec = tg_dec[dt];
        const float bet = tg_bet[dt];
        const uint tg_off = dt * K4;

        float4 q_reg[K4_SLOTS];
        float4 k_reg[K4_SLOTS];
        #pragma unroll
        for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
          q_reg[ki] = tg_q[tg_off + ki * 32u + lane];
          k_reg[ki] = tg_k[tg_off + ki * 32u + lane];
        }

        const size_t v_base = size_t(t) * size_t(conv_dim) + size_t(v_offset_in_qkv) + size_t(dv0);
        const float4 v4 = float4(*reinterpret_cast<const device vec<QkvT, 4>*>(qkv_act + v_base));
        const float v_reg[4] = {v4.x, v4.y, v4.z, v4.w};

        float delta[4];
        #pragma unroll
        for (uint vi = 0u; vi < 4u; ++vi) {
          float kp = 0.0f;
          #pragma unroll
          for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
            const float4 sv = s_reg[ki][vi] * dec;
            s_reg[ki][vi] = sv;
            const float4 kk = k_reg[ki];
            kp += sv.x * kk.x;
            kp += sv.y * kk.y;
            kp += sv.z * kk.z;
            kp += sv.w * kk.w;
          }
          const float kv_mem = simd_sum(kp);
          delta[vi] = (v_reg[vi] - kv_mem) * bet;
        }

        const size_t y_base = (size_t(t) * size_t(nvh) + size_t(vh)) * size_t(vd);
        #pragma unroll
        for (uint vi = 0u; vi < 4u; ++vi) {
          float yp = 0.0f;
          const float d_vi = delta[vi];
          #pragma unroll
          for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
            const float4 sv = s_reg[ki][vi] + k_reg[ki] * d_vi;
            s_reg[ki][vi] = sv;
            if (WRITE_Y) {
              const float4 qq = q_reg[ki];
              yp += sv.x * qq.x;
              yp += sv.y * qq.y;
              yp += sv.z * qq.z;
              yp += sv.w * qq.w;
            }
          }
          if (WRITE_Y) {
            const float y_val = simd_sum(yp);
            if (lane == vi) {
              y_out[y_base + dv0 + vi] = y_val;
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
} else if (active) {
  for (uint t = 0u; t < nr; ++t) {
    const size_t ab_idx = size_t(t) * size_t(nvh) + size_t(vh);
    const float dec = decay[ab_idx];
    const float bet = beta[ab_idx];
    const size_t qk_base4 = (size_t(t) * size_t(nkh) + size_t(kh)) * size_t(K4);

    float4 q_reg[K4_SLOTS];
    float4 k_reg[K4_SLOTS];
    #pragma unroll
    for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
      q_reg[ki] = qn4[qk_base4 + ki * 32u + lane];
      k_reg[ki] = kn4[qk_base4 + ki * 32u + lane];
    }

    const size_t v_base = size_t(t) * size_t(conv_dim) + size_t(v_offset_in_qkv) + size_t(dv0);
    const float4 v4 = float4(*reinterpret_cast<const device vec<QkvT, 4>*>(qkv_act + v_base));
    const float v_reg[4] = {v4.x, v4.y, v4.z, v4.w};

    float delta[4];
    #pragma unroll
    for (uint vi = 0u; vi < 4u; ++vi) {
      float kp = 0.0f;
      #pragma unroll
      for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
        const float4 sv = s_reg[ki][vi] * dec;
        s_reg[ki][vi] = sv;
        const float4 kk = k_reg[ki];
        kp += sv.x * kk.x;
        kp += sv.y * kk.y;
        kp += sv.z * kk.z;
        kp += sv.w * kk.w;
      }
      const float kv_mem = simd_sum(kp);
      delta[vi] = (v_reg[vi] - kv_mem) * bet;
    }

    const size_t y_base = (size_t(t) * size_t(nvh) + size_t(vh)) * size_t(vd);
    #pragma unroll
    for (uint vi = 0u; vi < 4u; ++vi) {
      float yp = 0.0f;
      const float d_vi = delta[vi];
      #pragma unroll
      for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
        const float4 sv = s_reg[ki][vi] + k_reg[ki] * d_vi;
        s_reg[ki][vi] = sv;
        if (WRITE_Y) {
          const float4 qq = q_reg[ki];
          yp += sv.x * qq.x;
          yp += sv.y * qq.y;
          yp += sv.z * qq.z;
          yp += sv.w * qq.w;
        }
      }
      if (WRITE_Y) {
        const float y_val = simd_sum(yp);
        if (lane == vi) {
          y_out[y_base + dv0 + vi] = y_val;
        }
      }
    }
  }
}

if (active) {
  #pragma unroll
  for (uint vi = 0u; vi < 4u; ++vi) {
    const size_t row4 = s_head_base4 + size_t(dv0 + vi) * size_t(K4);
    #pragma unroll
    for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
      state_s4[row4 + ki * 32u + lane] = s_reg[ki][vi];
    }
  }
}

#elif defined(QWEN4_DN_RECURRENCE)
// Register-resident FP32 delta-rule recurrence fallback (small synthetic dims).
// Uses the same coalesced S[vh, dv, dk] layout so state_s is uniform across all variants.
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
const size_t s_head_base = size_t(vh) * size_t(vd) * size_t(kd);

float s_reg[K_SLOTS][V_TILE];
for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
  const uint dv = dv0 + vi;
  const size_t row_off = s_head_base + size_t(dv) * size_t(kd);
  for (uint ki = 0u; ki < uint(K_SLOTS); ++ki) {
    const uint dk = lane + ki * 32u;
    s_reg[ki][vi] = (dv < vd && dk < kd) ? state_s[row_off + dk] : 0.0f;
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
      if (WRITE_Y) {
        y_part[vi] += sv * qq;
      }
    }
  }

  if (WRITE_Y) {
    const size_t y_base = (size_t(t) * size_t(nvh) + size_t(vh)) * size_t(vd);
    for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
      const float y_val = simd_sum(y_part[vi]);
      const uint dv = dv0 + vi;
      if (lane == vi && dv < vd) {
        y_out[y_base + dv] = y_val;
      }
    }
  }
}

// Write updated coalesced state S[vh, dv, dk] back to device memory once.
for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
  const uint dv = dv0 + vi;
  if (dv < vd) {
    const size_t row_off = s_head_base + size_t(dv) * size_t(kd);
    for (uint ki = 0u; ki < uint(K_SLOTS); ++ki) {
      const uint dk = lane + ki * 32u;
      if (dk < kd) {
        state_s[row_off + dk] = s_reg[ki][vi];
      }
    }
  }
}

#elif defined(QWEN4_DN_RMSNORM_GATED)
// Qwen4MoeTextRMSNormGated (NO +1.0 on weight, overflow-safe SiLU/sigmoid):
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
  const float ez = exp(-fabs(zv));
  const float sig = (zv < 0.0f ? ez : 1.0f) / (1.0f + ez);
  const float g = USE_SILU ? (zv * sig) : sig;
  out[base + i] = static_cast<OutT>(y_norm * g);
}

#elif defined(QWEN4_DN_DECODE_PREP)
// High-occupancy 48-TG fused DeltaNet prep for rows <= 16 (k_dim == 128, v_dim == 128):
// - TG 0..k_heads-1 (16 TGs): q[kh] & k[kh] conv1d+SiLU -> L2-norm -> q_norm/k_norm + conv_state update
// - TG k_heads..k_heads+v_heads-1 (32 TGs): v[vh] conv1d+SiLU -> qkv_act + decay/beta + conv_state update
// Zero race on conv_state, only 1 KiB TG SRAM (max occupancy), 0-ULP identical to DN_DECODE_FUSED!
// Launch: grid = [(k_heads + v_heads) * 256, 1, 1], group = [256, 1, 1].
const uint tg_id = threadgroup_position_in_grid.x;
const uint nkh = uint(k_heads);
const uint nvh = uint(v_heads);
if (tg_id >= nkh + nvh) return;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nr = uint(rows);
const uint ch = uint(conv_dim);
const uint k_sz = uint(conv_k);
const uint hist_len = k_sz - 1u;
const uint qk_len = nkh * 128u;

if (tg_id < nkh) {
  const uint kh = tg_id;
  const bool is_q = (tid < 128u);
  const uint d_i = is_q ? tid : (tid - 128u);
  const uint c = is_q ? (kh * 128u + d_i) : (qk_len + kh * 128u + d_i);
  const size_t w_base = size_t(c) * size_t(k_sz);

  threadgroup float tg_q[128];
  threadgroup float tg_k[128];

  for (uint t = 0u; t < nr; ++t) {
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
    const float e = exp(-fabs(acc));
    const float silu_v = (acc < 0.0f ? acc * e : acc) / (1.0f + e);
    const QkvT act_q = static_cast<QkvT>(silu_v);
    if (WRITE_REPLAY) {
      const size_t rc_idx = size_t(t) * size_t(ch) + size_t(c);
      rep_qkv_raw[rc_idx] = qkv_raw[rc_idx];
      rep_qkv_act[rc_idx] = act_q;
    }
    if (is_q) {
      tg_q[d_i] = float(act_q);
    } else {
      tg_k[d_i] = float(act_q);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      float ss_q = 0.0f;
      for (uint i = lane; i < 128u; i += 32u) {
        const float qv = tg_q[i];
        ss_q += qv * qv;
      }
      ss_q = simd_sum(ss_q);
      const float inv_q = rsqrt(ss_q + 1e-6f) * q_scale;
      const size_t dst_base = (size_t(t) * size_t(nkh) + size_t(kh)) * 128ul;
      for (uint i = lane; i < 128u; i += 32u) {
        const float qn = tg_q[i] * inv_q;
        q_norm[dst_base + i] = qn;
        if (WRITE_REPLAY) {
          rep_q_norm[dst_base + i] = qn;
        }
      }
    } else if (sg == 1u) {
      float ss_k = 0.0f;
      for (uint i = lane; i < 128u; i += 32u) {
        const float kv = tg_k[i];
        ss_k += kv * kv;
      }
      ss_k = simd_sum(ss_k);
      const float inv_k = rsqrt(ss_k + 1e-6f);
      const size_t dst_base = (size_t(t) * size_t(nkh) + size_t(kh)) * 128ul;
      for (uint i = lane; i < 128u; i += 32u) {
        const float kn = tg_k[i] * inv_k;
        k_norm[dst_base + i] = kn;
        if (WRITE_REPLAY) {
          rep_k_norm[dst_base + i] = kn;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (hist_len > 0u) {
    if (nr >= hist_len) {
      const uint src_off = nr - hist_len;
      for (uint f = 0u; f < hist_len; ++f) {
        conv_state[size_t(f) * size_t(ch) + size_t(c)] =
            float(qkv_raw[size_t(src_off + f) * size_t(ch) + size_t(c)]);
      }
    } else {
      const uint keep = hist_len - nr;
      for (uint f = 0u; f < keep; ++f) {
        conv_state[size_t(f) * size_t(ch) + size_t(c)] =
            conv_state[size_t(f + nr) * size_t(ch) + size_t(c)];
      }
      for (uint f = 0u; f < nr; ++f) {
        conv_state[size_t(keep + f) * size_t(ch) + size_t(c)] =
            float(qkv_raw[size_t(f) * size_t(ch) + size_t(c)]);
      }
    }
  }
} else {
  const uint vh = tg_id - nkh;
  const uint v_ch_base = 2u * qk_len + vh * 128u;
  if (tid < 128u) {
    const uint c = v_ch_base + tid;
    const size_t w_base = size_t(c) * size_t(k_sz);
    for (uint t = 0u; t < nr; ++t) {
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
      const float e = exp(-fabs(acc));
      const float silu_v = (acc < 0.0f ? acc * e : acc) / (1.0f + e);
      const QkvT act_v = static_cast<QkvT>(silu_v);
      const size_t rc_idx = size_t(t) * size_t(ch) + size_t(c);
      qkv_act[rc_idx] = act_v;
      if (WRITE_REPLAY) {
        rep_qkv_raw[rc_idx] = qkv_raw[rc_idx];
        rep_qkv_act[rc_idx] = act_v;
      }
    }
    if (hist_len > 0u) {
      if (nr >= hist_len) {
        const uint src_off = nr - hist_len;
        for (uint f = 0u; f < hist_len; ++f) {
          conv_state[size_t(f) * size_t(ch) + size_t(c)] =
              float(qkv_raw[size_t(src_off + f) * size_t(ch) + size_t(c)]);
        }
      } else {
        const uint keep = hist_len - nr;
        for (uint f = 0u; f < keep; ++f) {
          conv_state[size_t(f) * size_t(ch) + size_t(c)] =
              conv_state[size_t(f + nr) * size_t(ch) + size_t(c)];
        }
        for (uint f = 0u; f < nr; ++f) {
          conv_state[size_t(keep + f) * size_t(ch) + size_t(c)] =
              float(qkv_raw[size_t(f) * size_t(ch) + size_t(c)]);
        }
      }
    }
  } else if (tid == 128u) {
    for (uint t = 0u; t < nr; ++t) {
      const size_t ab_idx = size_t(t) * size_t(nvh) + size_t(vh);
      const float x_sp = float(a[ab_idx]) + float(dt_bias[vh]);
      float sp;
      if (x_sp > 20.0f) {
        sp = x_sp;
      } else if (x_sp < -20.0f) {
        sp = exp(x_sp);
      } else {
        sp = log(1.0f + exp(x_sp));
      }
      const float dec = exp(-exp(float(a_log[vh])) * sp);
      const float bv = float(b[ab_idx]);
      const float eb = exp(-fabs(bv));
      const float bet = (bv < 0.0f ? eb : 1.0f) / (1.0f + eb);
      decay[ab_idx] = dec;
      beta[ab_idx] = bet;
      if (WRITE_REPLAY) {
        rep_decay[ab_idx] = dec;
        rep_beta[ab_idx] = bet;
      }
    }
  }
}

#elif defined(QWEN4_DN_DECODE_FUSED)
// Single-dispatch fused Gated DeltaNet decode/verify (`rows <= 16, k_dim == 128, v_dim == 128`):
// Fuses all 6 non-matmul ops (conv1d+SiLU + L2-norm(q,k) + decay/beta + coalesced float4 S[vh,dv,dk]
// recurrence + gated RMSNorm + race-free rolling conv_state update + optional replay capture) into
// ONE launch per DeltaNet layer (1 TG of 256 threads per k_head -> exclusive ownership of q/k/v
// conv_state channels, strict 0-ULP invariance across rows = 1..=16 and commit_accepted replay!).
//
// Templates: MAX_ROWS (1 | 16), USE_SILU (0 | 1), WRITE_REPLAY (0 | 1),
//            QkvT (bfloat | float), ZT (bfloat | float), OutT (bfloat | float).
// Launch: grid = [k_heads * 256, 1, 1], group = [256, 1, 1].
const uint kh = threadgroup_position_in_grid.x;
const uint nkh = uint(k_heads);
if (kh >= nkh) return;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nr = uint(rows);
const uint nvh = uint(v_heads);
const uint repeat = nvh / nkh;
const uint ch = uint(conv_dim);
const uint k_sz = uint(conv_k);
const uint hist_len = k_sz - 1u;
const uint qk_len = nkh * 128u;
const uint q_ch_base = kh * 128u;
const uint k_ch_base = qk_len + kh * 128u;
const uint v_ch_base0 = 2u * qk_len;

threadgroup float tg_q[MAX_ROWS][128];
threadgroup float tg_k[MAX_ROWS][128];
threadgroup float tg_v[128];
threadgroup float tg_y[128];
threadgroup float tg_dec;
threadgroup float tg_bet;

// Phase A: Causal conv1d + SiLU + FP32 L2-norm on q[kh] and k[kh] across all `nr` tokens.
for (uint t = 0u; t < nr; ++t) {
  const bool is_q = (tid < 128u);
  const uint d_i = is_q ? tid : (tid - 128u);
  const uint c = is_q ? (q_ch_base + d_i) : (k_ch_base + d_i);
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
  const float e = exp(-fabs(acc));
  const float silu_v = (acc < 0.0f ? acc * e : acc) / (1.0f + e);
  const QkvT act_q = static_cast<QkvT>(silu_v);
  if (WRITE_REPLAY) {
    const size_t rc_idx = size_t(t) * size_t(ch) + size_t(c);
    rep_qkv_raw[rc_idx] = qkv_raw[rc_idx];
    rep_qkv_act[rc_idx] = act_q;
  }
  if (is_q) {
    tg_q[t][d_i] = float(act_q);
  } else {
    tg_k[t][d_i] = float(act_q);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Exact DN_PREP_QK reduction order: 32 lanes striding by 32 over 128 dims.
  if (sg == 0u) {
    float ss_q = 0.0f;
    for (uint i = lane; i < 128u; i += 32u) {
      const float qv = tg_q[t][i];
      ss_q += qv * qv;
    }
    ss_q = simd_sum(ss_q);
    const float inv_q = rsqrt(ss_q + 1e-6f) * q_scale;
    const size_t dst_base = (size_t(t) * size_t(nkh) + size_t(kh)) * 128ul;
    for (uint i = lane; i < 128u; i += 32u) {
      const float qn = tg_q[t][i] * inv_q;
      tg_q[t][i] = qn;
      if (WRITE_REPLAY) {
        rep_q_norm[dst_base + i] = qn;
      }
    }
  } else if (sg == 1u) {
    float ss_k = 0.0f;
    for (uint i = lane; i < 128u; i += 32u) {
      const float kv = tg_k[t][i];
      ss_k += kv * kv;
    }
    ss_k = simd_sum(ss_k);
    const float inv_k = rsqrt(ss_k + 1e-6f);
    const size_t dst_base = (size_t(t) * size_t(nkh) + size_t(kh)) * 128ul;
    for (uint i = lane; i < 128u; i += 32u) {
      const float kn = tg_k[t][i] * inv_k;
      tg_k[t][i] = kn;
      if (WRITE_REPLAY) {
        rep_k_norm[dst_base + i] = kn;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Race-free rolling conv_state update for q[kh] and k[kh] (owned exclusively by this TG).
if (hist_len > 0u) {
  const bool is_q = (tid < 128u);
  const uint d_i = is_q ? tid : (tid - 128u);
  const uint c = is_q ? (q_ch_base + d_i) : (k_ch_base + d_i);
  if (nr >= hist_len) {
    const uint src_off = nr - hist_len;
    for (uint f = 0u; f < hist_len; ++f) {
      conv_state[size_t(f) * size_t(ch) + size_t(c)] =
          float(qkv_raw[size_t(src_off + f) * size_t(ch) + size_t(c)]);
    }
  } else {
    const uint keep = hist_len - nr;
    for (uint f = 0u; f < keep; ++f) {
      conv_state[size_t(f) * size_t(ch) + size_t(c)] =
          conv_state[size_t(f + nr) * size_t(ch) + size_t(c)];
    }
    for (uint f = 0u; f < nr; ++f) {
      conv_state[size_t(keep + f) * size_t(ch) + size_t(c)] =
          float(qkv_raw[size_t(f) * size_t(ch) + size_t(c)]);
    }
  }
}

// Phase B: For each v_head sharing `kh`, hold S[vh, 128, 128] in registers (16 float4/thread),
// run v-conv + decay/beta + coalesced float4 recurrence + gated RMSNorm, then write S & v-conv_state.
device float4* state_s4 = reinterpret_cast<device float4*>(state_s);
const uint dv0 = sg * 16u;

for (uint rv = 0u; rv < repeat; ++rv) {
  const uint vh = kh * repeat + rv;
  const uint v_ch_base = v_ch_base0 + vh * 128u;
  const size_t s_head_base4 = size_t(vh) * 128ul * 32ul;

  float4 s_reg[16];
  #pragma unroll
  for (uint vi = 0u; vi < 16u; ++vi) {
    s_reg[vi] = state_s4[s_head_base4 + size_t(dv0 + vi) * 32ul + size_t(lane)];
  }

  for (uint t = 0u; t < nr; ++t) {
    if (tid < 128u) {
      const uint c = v_ch_base + tid;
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
      const float e = exp(-fabs(acc));
      const float silu_v = (acc < 0.0f ? acc * e : acc) / (1.0f + e);
      const QkvT act_v = static_cast<QkvT>(silu_v);
      if (WRITE_REPLAY) {
        const size_t rc_idx = size_t(t) * size_t(ch) + size_t(c);
        rep_qkv_raw[rc_idx] = qkv_raw[rc_idx];
        rep_qkv_act[rc_idx] = act_v;
      }
      tg_v[tid] = float(act_v);
    } else if (tid == 128u) {
      const size_t ab_idx = size_t(t) * size_t(nvh) + size_t(vh);
      const float x_sp = float(a[ab_idx]) + float(dt_bias[vh]);
      float sp;
      if (x_sp > 20.0f) {
        sp = x_sp;
      } else if (x_sp < -20.0f) {
        sp = exp(x_sp);
      } else {
        sp = log(1.0f + exp(x_sp));
      }
      const float dec = exp(-exp(float(a_log[vh])) * sp);
      const float bv = float(b[ab_idx]);
      const float eb = exp(-fabs(bv));
      const float bet = (bv < 0.0f ? eb : 1.0f) / (1.0f + eb);
      tg_dec = dec;
      tg_bet = bet;
      if (WRITE_REPLAY) {
        rep_decay[ab_idx] = dec;
        rep_beta[ab_idx] = bet;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float dec = tg_dec;
    const float bet = tg_bet;
    const float4 q_v = reinterpret_cast<threadgroup float4*>(tg_q[t])[lane];
    const float4 k_v = reinterpret_cast<threadgroup float4*>(tg_k[t])[lane];

    #pragma unroll
    for (uint vi = 0u; vi < 16u; ++vi) {
      const uint dv = dv0 + vi;
      float4 sv = s_reg[vi] * dec;
      float kp = sv.x * k_v.x;
      kp += sv.y * k_v.y;
      kp += sv.z * k_v.z;
      kp += sv.w * k_v.w;
      const float delta = (tg_v[dv] - simd_sum(kp)) * bet;
      sv = sv + k_v * delta;
      s_reg[vi] = sv;
      float yp = sv.x * q_v.x;
      yp += sv.y * q_v.y;
      yp += sv.z * q_v.z;
      yp += sv.w * q_v.w;
      const float y_val = simd_sum(yp);
      if (lane == 0u) {
        tg_y[dv] = y_val;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact DN_RMSNORM_GATED reduction order (NO +1.0 on weight!).
    if (sg == 0u) {
      float ss = 0.0f;
      for (uint i = lane; i < 128u; i += 32u) {
        const float yv = tg_y[i];
        ss += yv * yv;
      }
      ss = simd_sum(ss);
      const float inv = rsqrt(ss / 128.0f + eps);
      const size_t base = (size_t(t) * size_t(nvh) + size_t(vh)) * 128ul;
      for (uint i = lane; i < 128u; i += 32u) {
        const float y_norm = (tg_y[i] * inv) * float(norm_weight[i]);
        const float zv = float(z[base + i]);
        const float ez = exp(-fabs(zv));
        const float sig = (zv < 0.0f ? ez : 1.0f) / (1.0f + ez);
        const float g = USE_SILU ? (zv * sig) : sig;
        y_gated[base + i] = static_cast<OutT>(y_norm * g);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write updated S[vh] back once.
  #pragma unroll
  for (uint vi = 0u; vi < 16u; ++vi) {
    state_s4[s_head_base4 + size_t(dv0 + vi) * 32ul + size_t(lane)] = s_reg[vi];
  }

  // Race-free rolling conv_state update for v[vh] (owned exclusively by this TG).
  if (hist_len > 0u && tid < 128u) {
    const uint c = v_ch_base + tid;
    if (nr >= hist_len) {
      const uint src_off = nr - hist_len;
      for (uint f = 0u; f < hist_len; ++f) {
        conv_state[size_t(f) * size_t(ch) + size_t(c)] =
            float(qkv_raw[size_t(src_off + f) * size_t(ch) + size_t(c)]);
      }
    } else {
      const uint keep = hist_len - nr;
      for (uint f = 0u; f < keep; ++f) {
        conv_state[size_t(f) * size_t(ch) + size_t(c)] =
            conv_state[size_t(f + nr) * size_t(ch) + size_t(c)];
      }
      for (uint f = 0u; f < nr; ++f) {
        conv_state[size_t(keep + f) * size_t(ch) + size_t(c)] =
            float(qkv_raw[size_t(f) * size_t(ch) + size_t(c)]);
      }
    }
  }
}

#else
#error "qwen4_deltanet.metal requires a QWEN4_DN_* variant macro"
#endif
