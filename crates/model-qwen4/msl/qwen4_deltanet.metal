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

#elif defined(QWEN4_DN_CONV_SILU_TREE)
// Tree-aware causal depthwise conv1d (dilation=1) + overflow-safe SiLU.
// Reads conv_state read-only and follows each node's ancestor path in `tree_anc[t, d]`.
const uint c = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint ch = uint(conv_dim);
if (c >= ch || t >= uint(rows)) return;

const uint k_sz = uint(conv_k);
const uint hist_len = k_sz - 1u;
const uint d_t = node_depths[t];
const size_t w_base = size_t(c) * size_t(k_sz);
const size_t anc_base = size_t(t) * 16u;

float acc = 0.0f;
for (uint tap = 0u; tap < k_sz; ++tap) {
  const uint v_idx = d_t + tap;
  float x_val;
  if (v_idx < hist_len) {
    x_val = float(conv_state[size_t(v_idx) * size_t(ch) + size_t(c)]);
  } else {
    const uint anc_node = tree_anc[anc_base + size_t(v_idx - hist_len)];
    x_val = float(qkv_raw[size_t(anc_node) * size_t(ch) + size_t(c)]);
  }
  acc += float(conv_w[w_base + tap]) * x_val;
}
const float e = exp(-fabs(acc));
const float silu_v = (acc < 0.0f ? acc * e : acc) / (1.0f + e);
qkv_act[size_t(t) * size_t(ch) + size_t(c)] = static_cast<OutT>(silu_v);

#elif defined(QWEN4_DN_CONV_SILU_V4)
// Vectorized vec<OutT,4> + 8-row sliding-register causal depthwise conv1d (conv_k == 4) + SiLU.
// Cuts qkv_raw reads 4x, conv_w reads 8x, and enforces coalesced 8/16-byte bursts.
// Bitwise 0-ULP identical to QWEN4_DN_CONV_SILU.
// Launch: grid = [conv_dim / 4, ceil(rows / 8), 1], group = [64, 4, 1].
constexpr uint TR = 8u;
const uint c4 = thread_position_in_grid.x;
const uint tb = thread_position_in_grid.y;
const uint ch4 = uint(conv_dim) >> 2u;
const uint nr = uint(rows);
const uint t0 = tb * TR;
if (c4 >= ch4 || t0 >= nr) return;

const uint c0 = c4 * 4u;
const float4 w0 = float4(conv_w[(c0 + 0u) * 4u + 0u], conv_w[(c0 + 1u) * 4u + 0u],
                         conv_w[(c0 + 2u) * 4u + 0u], conv_w[(c0 + 3u) * 4u + 0u]);
const float4 w1 = float4(conv_w[(c0 + 0u) * 4u + 1u], conv_w[(c0 + 1u) * 4u + 1u],
                         conv_w[(c0 + 2u) * 4u + 1u], conv_w[(c0 + 3u) * 4u + 1u]);
const float4 w2 = float4(conv_w[(c0 + 0u) * 4u + 2u], conv_w[(c0 + 1u) * 4u + 2u],
                         conv_w[(c0 + 2u) * 4u + 2u], conv_w[(c0 + 3u) * 4u + 2u]);
const float4 w3 = float4(conv_w[(c0 + 0u) * 4u + 3u], conv_w[(c0 + 1u) * 4u + 3u],
                         conv_w[(c0 + 2u) * 4u + 3u], conv_w[(c0 + 3u) * 4u + 3u]);

const device vec<OutT, 4>* raw4 = reinterpret_cast<const device vec<OutT, 4>*>(qkv_raw);
const device float4* st4 = reinterpret_cast<const device float4*>(conv_state);
device vec<OutT, 4>* act4 = reinterpret_cast<device vec<OutT, 4>*>(qkv_act);

// Load initial 3-tap history into registers once for this 8-row tile.
float4 h0 = (t0 < 3u) ? st4[size_t(t0) * size_t(ch4) + size_t(c4)]
                      : float4(raw4[size_t(t0 - 3u) * size_t(ch4) + size_t(c4)]);
float4 h1 = (t0 + 1u < 3u) ? st4[size_t(t0 + 1u) * size_t(ch4) + size_t(c4)]
                           : float4(raw4[size_t(t0 - 2u) * size_t(ch4) + size_t(c4)]);
float4 h2 = (t0 + 2u < 3u) ? st4[size_t(t0 + 2u) * size_t(ch4) + size_t(c4)]
                           : float4(raw4[size_t(t0 - 1u) * size_t(ch4) + size_t(c4)]);

const uint t_end = min(nr, t0 + TR);
for (uint t = t0; t < t_end; ++t) {
  const float4 h3 = float4(raw4[size_t(t) * size_t(ch4) + size_t(c4)]);
  float4 acc = w0 * h0;
  acc += w1 * h1;
  acc += w2 * h2;
  acc += w3 * h3;
  const float4 e = exp(-fabs(acc));
  const float4 silu_v = select(acc, acc * e, acc < 0.0f) / (float4(1.0f) + e);
  act4[size_t(t) * size_t(ch4) + size_t(c4)] = vec<OutT, 4>(silu_v);
  h0 = h1;
  h1 = h2;
  h2 = h3;
}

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
// When STAGE_TG==true (rows > 1), all simdgroups in the threadgroup cooperatively stage TB=8
// tokens of q_norm, k_norm, decay, beta into 8.06 KiB TG SRAM (stays well under 16 KiB so 3
// TGs/core fit in M5 Max's 32 KiB TG SRAM instead of 1 TG/core at 16,512 B) while running the
// EXACT same FP32 inner arithmetic -> strict 0-ULP invariance with rows==1!
constexpr uint TB = (K4_SLOTS <= 1) ? 8u : 4u;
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

if constexpr (STAGE_TG) {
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

#elif defined(QWEN4_DN_RECURRENCE_TREE_VEC4)
// Tree-aware coalesced S[vh, dv, dk] vectorized float4 delta-rule recurrence.
// Reads state_s read-only (never mutates state_s) and checkpoints fork nodes into fork_buf.
// Exact 0-ULP FP32 arithmetic identical to QWEN4_DN_RECURRENCE_VEC4 along every root->node path.
constexpr uint K4 = uint(K4_SLOTS) * 32u;

const uint vh = threadgroup_position_in_grid.y;
const uint nvh = uint(v_heads);
if (vh >= nvh) return;

const uint lane = thread_index_in_simdgroup;
const uint v_tile_idx = thread_position_in_grid.x / 32u;
const uint vd = uint(v_dim);
const uint dv0 = v_tile_idx * 4u;
if (dv0 >= vd) return;

const uint nkh = uint(k_heads);
const uint kd = K4 * 4u;
const uint repeat = nvh / nkh;
const uint kh = vh / repeat;
const uint v_offset_in_qkv = 2u * nkh * kd + vh * vd;
const size_t s_total4 = size_t(nvh) * size_t(vd) * size_t(K4);
const size_t s_head_base4 = size_t(vh) * size_t(vd) * size_t(K4);

const device float4* state_s4 = reinterpret_cast<const device float4*>(state_s);
device float4* fork_buf4 = reinterpret_cast<device float4*>(fork_buf);
float4 s_reg[K4_SLOTS][4];
#pragma unroll
for (uint vi = 0u; vi < 4u; ++vi) {
  const size_t row4 = s_head_base4 + size_t(dv0 + vi) * size_t(K4);
  #pragma unroll
  for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
    s_reg[ki][vi] = state_s4[row4 + ki * 32u + lane];
  }
}

const device float4* qn4 = reinterpret_cast<const device float4*>(q_norm);
const device float4* kn4 = reinterpret_cast<const device float4*>(k_norm);
const uint nr = uint(rows);

for (uint t = 0u; t < nr; ++t) {
  if (t > 0u) {
    const uint p = parents[t];
    if (p != t - 1u) {
      const uint fslot = fork_slot[p];
      const size_t fbase4 = size_t(fslot) * s_total4 + s_head_base4;
      #pragma unroll
      for (uint vi = 0u; vi < 4u; ++vi) {
        const size_t row4 = fbase4 + size_t(dv0 + vi) * size_t(K4);
        #pragma unroll
        for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
          s_reg[ki][vi] = fork_buf4[row4 + ki * 32u + lane];
        }
      }
    }
  }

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
      const float4 qq = q_reg[ki];
      yp += sv.x * qq.x;
      yp += sv.y * qq.y;
      yp += sv.z * qq.z;
      yp += sv.w * qq.w;
    }
    const float y_val = simd_sum(yp);
    if (lane == vi) {
      y_out[y_base + dv0 + vi] = y_val;
    }
  }

  const uint my_fslot = fork_slot[t];
  if (my_fslot != 0xFFFFFFFFu) {
    const size_t fbase4 = size_t(my_fslot) * s_total4 + s_head_base4;
    #pragma unroll
    for (uint vi = 0u; vi < 4u; ++vi) {
      const size_t row4 = fbase4 + size_t(dv0 + vi) * size_t(K4);
      #pragma unroll
      for (uint ki = 0u; ki < uint(K4_SLOTS); ++ki) {
        fork_buf4[row4 + ki * 32u + lane] = s_reg[ki][vi];
      }
    }
  }
}

#elif defined(QWEN4_DN_RECURRENCE_TREE)
// Tree-aware scalar fallback delta-rule recurrence (small synthetic dims).
// Reads state_s read-only and checkpoints fork nodes into fork_buf.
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
const size_t s_total = size_t(nvh) * size_t(vd) * size_t(kd);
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
  if (t > 0u) {
    const uint p = parents[t];
    if (p != t - 1u) {
      const uint fslot = fork_slot[p];
      const size_t fbase = size_t(fslot) * s_total + s_head_base;
      for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
        const uint dv = dv0 + vi;
        const size_t row_off = fbase + size_t(dv) * size_t(kd);
        for (uint ki = 0u; ki < uint(K_SLOTS); ++ki) {
          const uint dk = lane + ki * 32u;
          s_reg[ki][vi] = (dv < vd && dk < kd) ? fork_buf[row_off + dk] : 0.0f;
        }
      }
    }
  }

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

  float delta[V_TILE];
  for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
    const float kv_mem = simd_sum(kv_part[vi]);
    delta[vi] = (v_reg[vi] - kv_mem) * bet;
  }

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

  const uint my_fslot = fork_slot[t];
  if (my_fslot != 0xFFFFFFFFu) {
    const size_t fbase = size_t(my_fslot) * s_total + s_head_base;
    for (uint vi = 0u; vi < uint(V_TILE); ++vi) {
      const uint dv = dv0 + vi;
      if (dv < vd) {
        const size_t row_off = fbase + size_t(dv) * size_t(kd);
        for (uint ki = 0u; ki < uint(K_SLOTS); ++ki) {
          const uint dk = lane + ki * 32u;
          if (dk < kd) {
            fork_buf[row_off + dk] = s_reg[ki][vi];
          }
        }
      }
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

#elif defined(QWEN4_DN_WY_PREP)
// Clean-room Chunked WY Metal 4 NAX DeltaNet Stage 1 (C = 64, k_dim = v_dim = 128).
// Precomputes exp(g_cum) & exp(g_last - g_cum) ONCE per row (eliminating redundant exp calls),
// uses float4/half4 coalesced bursts, zero register spill (25 KiB TG SRAM = tg_f32 + tg_t_half),
// and coalesced half4 stores via tg_f32 for U and W.
// Launch: grid = [n_chunks * 128, v_heads, 1], group = [128, 1, 1].
const uint c = threadgroup_position_in_grid.x;
const uint vh = threadgroup_position_in_grid.y;
const uint nr = uint(rows);
const uint nkh = uint(k_heads);
const uint nvh = uint(v_heads);
const uint t0 = c * 64u;
if (t0 >= nr || vh >= nvh) return;

const uint tid = thread_index_in_threadgroup;
const uint L = min(64u, nr - t0);
const uint kh = vh / (nvh / nkh);
const uint v_offset4 = (2u * nkh * 128u + vh * 128u) >> 2u;
const uint conv_dim4 = uint(conv_dim) >> 2u;
const size_t ch_idx = size_t(c) * size_t(nvh) + size_t(vh);
const size_t mat_off4 = ch_idx * (64ul * 32ul);

// 25 KiB TG SRAM (<= 32 KiB, ZERO float[32] register spill!).
threadgroup float tg_f32[64 * 64];
threadgroup half tg_t_half[64 * 64];
threadgroup float tg_g[64];
threadgroup float tg_beta[64];
threadgroup float tg_exp_g[64];
threadgroup float tg_exp_gl[64];
threadgroup float tg_beta_eg[64];

// 1. Load decay & beta, compute exact FP32 cumulative log-decay g_cum[0..64] and row exponentials ONCE.
if (tid < 64u) {
  if (tid < L) {
    const size_t ab_idx = size_t(t0 + tid) * size_t(nvh) + size_t(vh);
    const float dec = decay[ab_idx];
    const float g_step = (dec > 1e-13f) ? min(log(dec), 0.0f) : -30.0f;
    tg_g[tid] = g_step;
    tg_beta[tid] = beta[ab_idx];
  } else {
    tg_g[tid] = 0.0f;
    tg_beta[tid] = 0.0f;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
  float s = 0.0f;
  for (uint i = 0u; i < 64u; ++i) {
    s += tg_g[i];
    tg_g[i] = s;
  }
  g_end_out[ch_idx] = exp(tg_g[L - 1u]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float g_last = tg_g[L - 1u];
if (tid < 64u) {
  const float gi = tg_g[tid];
  const float eg = (tid < L) ? exp(gi) : 0.0f;
  g_cum_out[ch_idx * 64ul + size_t(tid)] = gi;
  tg_exp_g[tid] = eg;
  tg_exp_gl[tid] = (tid < L) ? exp(g_last - gi) : 0.0f;
  tg_beta_eg[tid] = tg_beta[tid] * eg;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 2. Stage K (float4 -> half4) in two 64-col halves for KK = K @ K^T while writing coalesced Q_g & K_end.
using TTG_H = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TTG_F = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_kk = matmul2d_descriptor(
    64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
auto kk_acc = op_kk.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
#pragma unroll
for (uint16_t i = 0; i < kk_acc.get_capacity(); ++i) {
  kk_acc[i] = 0.0f;
}

const device float4* kn4 = reinterpret_cast<const device float4*>(k_norm);
const device float4* qn4 = reinterpret_cast<const device float4*>(q_norm);
device half4* kend4 = reinterpret_cast<device half4*>(kend_out);
device half4* qg4 = reinterpret_cast<device half4*>(qg_out);
threadgroup half4* tg_k4 = reinterpret_cast<threadgroup half4*>(tg_t_half);
TTG_H K_tg(tg_t_half, dextents<int32_t, 2>(64, 64));

for (uint ks4 = 0u; ks4 < 32u; ks4 += 16u) {
  for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
    const uint r = idx4 >> 4u;
    const uint j4 = idx4 & 15u;
    const size_t dst4 = mat_off4 + size_t(r) * 32ul + size_t(ks4 + j4);
    if (r < L) {
      const size_t qk_idx4 = (size_t(t0 + r) * size_t(nkh) + size_t(kh)) * 32ul + size_t(ks4 + j4);
      const float4 kv = kn4[qk_idx4];
      const float4 qv = qn4[qk_idx4];
      tg_k4[idx4] = half4(kv);
      kend4[dst4] = half4(kv * tg_exp_gl[r]);
      qg4[dst4] = half4(qv * tg_exp_g[r]);
    } else {
      tg_k4[idx4] = half4(0.0h);
      kend4[dst4] = half4(0.0h);
      qg4[dst4] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  op_kk.run(K_tg, K_tg, kk_acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 3. Store strictly lower A = beta[i] * exp(G[i] - G[j]) * KK[i, j] into tg_f32 (unit diagonal).
TTG_F A_tg(tg_f32, dextents<int32_t, 2>(64, 64));
kk_acc.store(A_tg);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint idx = tid; idx < 4096u; idx += 128u) {
  const uint r = idx >> 6u;
  const uint j = idx & 63u;
  if (r < L && j < r) {
    tg_f32[idx] = tg_beta[r] * exp(tg_g[r] - tg_g[j]) * tg_f32[idx];
  } else if (r == j) {
    tg_f32[idx] = 1.0f;
  } else {
    tg_f32[idx] = 0.0f;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 4. Exact in-place FP32 unit lower-triangular inversion T = (I + A)^{-1} via 6-stage block doubling.
//    Uses upper-triangle block (r0 + i, r0 + b + j) (non-transposed!) for zero TG bank conflicts.
for (uint b = 1u; b <= 32u; b <<= 1u) {
  const uint n_elems = 32u * b;
  const uint bb = b * b;
  for (uint e = tid; e < n_elems; e += 128u) {
    const uint blk = e / bb;
    const uint rem = e - blk * bb;
    const uint i = rem / b;
    const uint j = rem - i * b;
    const uint r0 = blk * (2u * b);
    const uint row2 = r0 + b + i;
    const uint col1 = r0 + j;
    float acc = tg_f32[row2 * 64u + col1];
    for (uint k = 0u; k < i; ++k) {
      acc += tg_f32[row2 * 64u + (r0 + b + k)] * tg_f32[(r0 + b + k) * 64u + col1];
    }
    tg_f32[(r0 + i) * 64u + (r0 + b + j)] = -acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < n_elems; e += 128u) {
    const uint blk = e / bb;
    const uint rem = e - blk * bb;
    const uint i = rem / b;
    const uint j = rem - i * b;
    const uint r0 = blk * (2u * b);
    const uint row1 = r0 + i;
    const uint row2 = r0 + b + i;
    const uint col1 = r0 + j;
    float acc = tg_f32[row1 * 64u + (r0 + b + j)];
    for (uint k = j + 1u; k < b; ++k) {
      acc += tg_f32[row1 * 64u + (r0 + b + k)] * tg_f32[(r0 + k) * 64u + col1];
    }
    tg_f32[row2 * 64u + col1] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 5. Copy lower-triangular T (FP32 -> half) directly into tg_t_half (8 KiB, zero register spill!).
for (uint idx = tid; idx < 4096u; idx += 128u) {
  const uint r = idx >> 6u;
  const uint j = idx & 63u;
  tg_t_half[idx] = (r >= j) ? half(tg_f32[idx]) : half(0.0h);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Reuse tg_f32 (16 KiB) as: tg_rhs (first 8 KiB = 64x64 half) -> op_tr -> store to tg_f32 -> coalesced half4 write!
threadgroup half* tg_rhs = reinterpret_cast<threadgroup half*>(tg_f32);
threadgroup half4* tg_rhs4 = reinterpret_cast<threadgroup half4*>(tg_rhs);
threadgroup float4* tg_f4 = reinterpret_cast<threadgroup float4*>(tg_f32);
TTG_H T_tg(tg_t_half, dextents<int32_t, 2>(64, 64));
TTG_H RHS_tg(tg_rhs, dextents<int32_t, 2>(64, 64));

constexpr auto desc_tr = matmul2d_descriptor(
    64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_tr, execution_simdgroups<4>> op_tr;

const device vec<QkvT, 4>* qkv4 = reinterpret_cast<const device vec<QkvT, 4>*>(qkv_act);
device half4* u4 = reinterpret_cast<device half4*>(u_out);
device half4* w4 = reinterpret_cast<device half4*>(w_out);

// 6a. U = T @ (beta * V) -> coalesced half4 burst write.
for (uint ks4 = 0u; ks4 < 32u; ks4 += 16u) {
  for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
    const uint r = idx4 >> 4u;
    const uint j4 = idx4 & 15u;
    if (r < L) {
      const size_t v_idx4 = size_t(t0 + r) * size_t(conv_dim4) + size_t(v_offset4 + ks4 + j4);
      tg_rhs4[idx4] = half4(float4(qkv4[v_idx4]) * tg_beta[r]);
    } else {
      tg_rhs4[idx4] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto u_acc = op_tr.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
  op_tr.run(T_tg, RHS_tg, u_acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  u_acc.store(A_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
    const uint r = idx4 >> 4u;
    const uint j4 = idx4 & 15u;
    u4[mat_off4 + size_t(r) * 32ul + size_t(ks4 + j4)] = (r < L) ? half4(tg_f4[idx4]) : half4(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 6b. W = T @ (beta * exp(G) * K) -> coalesced half4 burst write.
for (uint ks4 = 0u; ks4 < 32u; ks4 += 16u) {
  for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
    const uint r = idx4 >> 4u;
    const uint j4 = idx4 & 15u;
    if (r < L) {
      const size_t k_idx4 = (size_t(t0 + r) * size_t(nkh) + size_t(kh)) * 32ul + size_t(ks4 + j4);
      tg_rhs4[idx4] = half4(kn4[k_idx4] * tg_beta_eg[r]);
    } else {
      tg_rhs4[idx4] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto w_acc = op_tr.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
  op_tr.run(T_tg, RHS_tg, w_acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  w_acc.store(A_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
    const uint r = idx4 >> 4u;
    const uint j4 = idx4 & 15u;
    w4[mat_off4 + size_t(r) * 32ul + size_t(ks4 + j4)] = (r < L) ? half4(tg_f4[idx4]) : half4(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

#elif defined(QWEN4_DN_WY_SCAN)
// Clean-room Chunked WY Metal 4 NAX DeltaNet Stage 2 (Inter-chunk FP32 state scan).
// Uses tg_tmp (8 KiB, total 20 KiB TG SRAM) for 100% coalesced half4/float4 device bursts!
// Launch: grid = [4 * 128, v_heads, 1], group = [128, 1, 1].
const uint v_tile = threadgroup_position_in_grid.x;
const uint vh = threadgroup_position_in_grid.y;
const uint nvh = uint(v_heads);
if (v_tile >= 4u || vh >= nvh) return;

const uint tid = thread_index_in_threadgroup;
const uint dv0 = v_tile * 32u;
const uint dv04 = dv0 >> 2u;
const uint nr = uint(rows);
const uint nc = uint(n_chunks);
const size_t s_base = (size_t(vh) * 128ul + size_t(dv0)) * 128ul;

// 20 KiB TG SRAM (8 KiB tg_s + 4 KiB tg_vnew + 8 KiB tg_tmp).
threadgroup half tg_s[32 * 128];
threadgroup half tg_vnew[64 * 32];
threadgroup float tg_tmp[64 * 32];

using TTG_H = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TTG_F = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
using TDEV_H = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TDEV_F = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_ws = matmul2d_descriptor(
    64, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_ws, execution_simdgroups<4>> op_ws;

constexpr auto desc_ds = matmul2d_descriptor(
    32, 128, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_ds, execution_simdgroups<4>> op_ds;

TTG_H S_tg(tg_s, dextents<int32_t, 2>(128, 32));
TTG_H VN_tg(tg_vnew, dextents<int32_t, 2>(32, 64));
TTG_F TMP_tg(tg_tmp, dextents<int32_t, 2>(32, 64));

const device half4* u4 = reinterpret_cast<const device half4*>(u_in);
device half4* vnew4 = reinterpret_cast<device half4*>(vnew_out);
device float4* y4 = reinterpret_cast<device float4*>(y_out);
threadgroup half4* tg_vnew4 = reinterpret_cast<threadgroup half4*>(tg_vnew);
threadgroup float4* tg_tmp4 = reinterpret_cast<threadgroup float4*>(tg_tmp);

// Load incoming FP32 S[vh, dv0..dv0+32, 0..128] into persistent cooperative tensor registers.
auto s_acc = op_ds.template get_destination_cooperative_tensor<TTG_H, TDEV_H, float>();
#pragma unroll
for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
  if (s_acc.is_valid_element(i)) {
    const auto idx = s_acc.get_multidimensional_index(i);
    s_acc[i] = state_s[s_base + size_t(idx[1]) * 128ul + size_t(idx[0])];
  }
}

for (uint c = 0u; c < nc; ++c) {
  const uint t0 = c * 64u;
  const uint L = min(64u, nr - t0);
  const size_t ch_idx = size_t(c) * size_t(nvh) + size_t(vh);
  const size_t mat_off = ch_idx * (64ul * 128ul);
  const size_t mat_off4 = ch_idx * (64ul * 32ul);

  // 1. Cast FP32 S_tile -> tg_s (half, 8 KiB).
  #pragma unroll
  for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
    if (s_acc.is_valid_element(i)) {
      const auto idx = s_acc.get_multidimensional_index(i);
      tg_s[uint(idx[1]) * 128u + uint(idx[0])] = half(s_acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. V_new_tile = U_c - W_c @ S_tile^T via coalesced half4 bursts.
  TDEV_H W_mat(const_cast<device half*>(w_in) + mat_off, dextents<int32_t, 2>(128, 64));
  auto ws_acc = op_ws.template get_destination_cooperative_tensor<TDEV_H, TTG_H, float>();
  op_ws.run(W_mat, S_tg, ws_acc);
  ws_acc.store(TMP_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx4 = tid; idx4 < 512u; idx4 += 128u) {
    const uint mi = idx4 >> 3u;
    const uint ni4 = idx4 & 7u;
    const size_t u_idx4 = mat_off4 + size_t(mi) * 32ul + size_t(dv04 + ni4);
    const half4 vn = (mi < L) ? half4(float4(u4[u_idx4]) - tg_tmp4[idx4]) : half4(0.0h);
    tg_vnew4[idx4] = vn;
    vnew4[u_idx4] = vn;
  }

  // 3. O_inter_tile = Q_g_c @ S_tile^T -> coalesced float4 write to y_out.
  if (WRITE_Y) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TDEV_H Q_mat(const_cast<device half*>(qg_in) + mat_off, dextents<int32_t, 2>(128, 64));
    auto oi_acc = op_ws.template get_destination_cooperative_tensor<TDEV_H, TTG_H, float>();
    op_ws.run(Q_mat, S_tg, oi_acc);
    oi_acc.store(TMP_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx4 = tid; idx4 < 512u; idx4 += 128u) {
      const uint mi = idx4 >> 3u;
      const uint ni4 = idx4 & 7u;
      if (mi < L) {
        const size_t y_idx4 =
            (size_t(t0 + mi) * size_t(nvh) + size_t(vh)) * 32ul + size_t(dv04 + ni4);
        y4[y_idx4] = tg_tmp4[idx4];
      }
    }
  } else {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4. S_tile <- g_end * S_tile + V_new_tile^T @ K_end_c (FP32 multiply_accumulate).
  const float g_end = g_end_in[ch_idx];
  #pragma unroll
  for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
    if (s_acc.is_valid_element(i)) {
      s_acc[i] *= g_end;
    }
  }
  TDEV_H KE_mat(const_cast<device half*>(kend_in) + mat_off, dextents<int32_t, 2>(128, 64));
  op_ds.run(VN_tg, KE_mat, s_acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Write updated FP32 state_s back once.
TDEV_F S_dev(state_s + s_base, dextents<int32_t, 2>(128, 32));
s_acc.store(S_dev);

#elif defined(QWEN4_DN_WY_OUT)
// Clean-room Chunked WY Metal 4 NAX DeltaNet Stage 3 (Parallel intra-chunk output + optional fused gated RMSNorm).
// Vectorized float4/half4 loads, coalesced float4/OutT4 output bursts!
// When FUSE_RMSNORM == true: directly writes gated RMSNormed OutT -> eliminates 30 dispatches + 1.92 GB DRAM!
// Launch: grid = [n_chunks * 128, v_heads, 1], group = [128, 1, 1] (16.25 KiB TG SRAM).
const uint c = threadgroup_position_in_grid.x;
const uint vh = threadgroup_position_in_grid.y;
const uint nr = uint(rows);
const uint nkh = uint(k_heads);
const uint nvh = uint(v_heads);
const uint t0 = c * 64u;
if (t0 >= nr || vh >= nvh) return;

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint L = min(64u, nr - t0);
const uint kh = vh / (nvh / nkh);
const size_t ch_idx = size_t(c) * size_t(nvh) + size_t(vh);
const size_t mat_off = ch_idx * (64ul * 128ul);

// 16.25 KiB TG SRAM total (2+ TGs/core): tg_buf holds tg_q(8K)+tg_k(8K) -> tg_p(8K) -> tg_y(16K = 32x128 float).
threadgroup float tg_buf[4096];
threadgroup float tg_g[64];

if (tid < 64u) {
  tg_g[tid] = g_cum_in[ch_idx * 64ul + size_t(tid)];
}

using TTG_H = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TDEV_H = tensor<device half, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_qk = matmul2d_descriptor(
    64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
auto qk_acc = op_qk.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
#pragma unroll
for (uint16_t i = 0; i < qk_acc.get_capacity(); ++i) {
  qk_acc[i] = 0.0f;
}

threadgroup half* tg_q = reinterpret_cast<threadgroup half*>(tg_buf);
threadgroup half* tg_k = tg_q + 4096u;
threadgroup half4* tg_q4 = reinterpret_cast<threadgroup half4*>(tg_q);
threadgroup half4* tg_k4 = reinterpret_cast<threadgroup half4*>(tg_k);
const device float4* qn4 = reinterpret_cast<const device float4*>(q_norm);
const device float4* kn4 = reinterpret_cast<const device float4*>(k_norm);

TTG_H Q_tg(tg_q, dextents<int32_t, 2>(64, 64));
TTG_H K_tg(tg_k, dextents<int32_t, 2>(64, 64));

for (uint ks4 = 0u; ks4 < 32u; ks4 += 16u) {
  for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
    const uint r = idx4 >> 4u;
    const uint j4 = idx4 & 15u;
    if (r < L) {
      const size_t qk_idx4 = (size_t(t0 + r) * size_t(nkh) + size_t(kh)) * 32ul + size_t(ks4 + j4);
      tg_q4[idx4] = half4(qn4[qk_idx4]);
      tg_k4[idx4] = half4(kn4[qk_idx4]);
    } else {
      tg_q4[idx4] = half4(0.0h);
      tg_k4[idx4] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  op_qk.run(Q_tg, K_tg, qk_acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Causal decay mask -> tg_q (reused as tg_p[64, 64]).
#pragma unroll
for (uint16_t i = 0; i < qk_acc.get_capacity(); ++i) {
  if (qk_acc.is_valid_element(i)) {
    const auto idx2 = qk_acc.get_multidimensional_index(i);
    const uint j = uint(idx2[0]);
    const uint r = uint(idx2[1]);
    const half pv = (r < L && j <= r) ? half(qk_acc[i] * exp(tg_g[r] - tg_g[j])) : half(0.0h);
    tg_q[r * 64u + j] = pv;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto desc_pv = matmul2d_descriptor(
    64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

TDEV_H VN_mat(const_cast<device half*>(vnew_in) + mat_off, dextents<int32_t, 2>(128, 64));
auto o0 = op_pv.template get_destination_cooperative_tensor<TTG_H, TDEV_H, float>();
auto o1 = op_pv.template get_destination_cooperative_tensor<TTG_H, TDEV_H, float>();
auto mVN0 = VN_mat.slice(0, 0);
auto mVN1 = VN_mat.slice(64, 0);
op_pv.run(Q_tg, mVN0, o0);
op_pv.run(Q_tg, mVN1, o1);
threadgroup_barrier(mem_flags::mem_threadgroup);

// Now tg_q is dead! Reuse entire 16 KiB tg_buf as tg_y[32, 128] float in 2 passes of 32 rows.
threadgroup float4* tg_y4 = reinterpret_cast<threadgroup float4*>(tg_buf);
device float4* y_inter4 = reinterpret_cast<device float4*>(y_out);

const float4 nw4 = FUSE_RMSNORM
    ? reinterpret_cast<const device float4*>(norm_weight)[lane]
    : float4(0.0f);
const device vec<ZT, 4>* z4 = reinterpret_cast<const device vec<ZT, 4>*>(z_in);
device vec<OutT, 4>* yg4 = reinterpret_cast<device vec<OutT, 4>*>(y_gated_out);

for (uint r_blk = 0u; r_blk < L; r_blk += 32u) {
  const uint blk_len = min(32u, L - r_blk);
  #pragma unroll
  for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
    if (o0.is_valid_element(i)) {
      const auto idx2 = o0.get_multidimensional_index(i);
      const uint r = uint(idx2[1]);
      if (r >= r_blk && r < r_blk + 32u) {
        tg_buf[(r - r_blk) * 128u + uint(idx2[0])] = o0[i];
      }
    }
  }
  #pragma unroll
  for (uint16_t i = 0; i < o1.get_capacity(); ++i) {
    if (o1.is_valid_element(i)) {
      const auto idx2 = o1.get_multidimensional_index(i);
      const uint r = uint(idx2[1]);
      if (r >= r_blk && r < r_blk + 32u) {
        tg_buf[(r - r_blk) * 128u + 64u + uint(idx2[0])] = o1[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (FUSE_RMSNORM) {
    for (uint dr = sg; dr < blk_len; dr += 4u) {
      const uint r = r_blk + dr;
      const size_t row4 = (size_t(t0 + r) * size_t(nvh) + size_t(vh)) * 32ul;
      const float4 yv = y_inter4[row4 + size_t(lane)] + tg_y4[dr * 32u + lane];
      const float ss = simd_sum(yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w);
      const float inv = rsqrt(ss / 128.0f + eps);
      const float4 yn = (yv * inv) * nw4;
      const float4 zv = float4(z4[row4 + size_t(lane)]);
      const float4 ez = exp(-fabs(zv));
      const float4 sig = select(float4(1.0f), ez, zv < 0.0f) / (float4(1.0f) + ez);
      const float4 g = USE_SILU ? (zv * sig) : sig;
      yg4[row4 + size_t(lane)] = vec<OutT, 4>(yn * g);
    }
  } else {
    for (uint dr = sg; dr < blk_len; dr += 4u) {
      const uint r = r_blk + dr;
      const size_t row4 = (size_t(t0 + r) * size_t(nvh) + size_t(vh)) * 32ul;
      y_inter4[row4 + size_t(lane)] += tg_y4[dr * 32u + lane];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

#elif defined(QWEN4_DN_WY_SINGLE)
// Clean-room Single-Kernel Chunked WY Metal 4 NAX DeltaNet Prefill (C = 32, k_dim = v_dim = 128).
// Keeps persistent FP32 S[32, 128] in cooperative-tensor registers across all chunks, eliminating
// all intermediate DRAM buffers (U, W, Q_g, K_end, V_new, g_cum, g_end) and 60 barriers/step.
// Launch: grid = [4 * 128, v_heads, 1], group = [128, 1, 1].
// TG SRAM: 26.625 KiB (<= 32 KiB, zero register spill).
const uint v_tile = threadgroup_position_in_grid.x;
const uint vh = threadgroup_position_in_grid.y;
const uint nvh = uint(v_heads);
if (v_tile >= 4u || vh >= nvh) return;

const uint tid = thread_index_in_threadgroup;
const uint nr = uint(rows);
const uint nkh = uint(k_heads);
const uint kh = vh / (nvh / nkh);
const uint dv0 = v_tile * 32u;
const uint dv04 = dv0 >> 2u;
const uint v_offset4 = (2u * nkh * 128u + (vh * 128u + dv0)) >> 2u;
const uint conv_dim4 = uint(conv_dim) >> 2u;
const size_t s_base = (size_t(vh) * 128ul + size_t(dv0)) * 128ul;
const uint nc = (nr + 31u) >> 5u;

threadgroup half tg_a[32 * 128];
threadgroup half tg_b[32 * 128];
threadgroup float tg_tmp[32 * 32];
threadgroup half tg_u[32 * 32];
threadgroup half tg_vnew[32 * 32];
threadgroup half tg_t_half[32 * 32];
threadgroup float tg_g[32];
threadgroup float tg_beta[32];
threadgroup float tg_eg[32];
threadgroup float tg_egl[32];
threadgroup float tg_beg[32];

using TTG_H = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TTG_F = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
using TDEV_F = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc_kk = matmul2d_descriptor(
    32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_kk, execution_simdgroups<4>> op_kk;

constexpr auto desc_tr = matmul2d_descriptor(
    32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_tr, execution_simdgroups<4>> op_tr;

constexpr auto desc_ds = matmul2d_descriptor(
    32, 128, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_ds, execution_simdgroups<4>> op_ds;

TTG_H A_tg(tg_a, dextents<int32_t, 2>(128, 32));
TTG_H B_tg(tg_b, dextents<int32_t, 2>(128, 32));
TTG_F TMP_tg(tg_tmp, dextents<int32_t, 2>(32, 32));
TTG_H T_tg(tg_t_half, dextents<int32_t, 2>(32, 32));
TTG_H B32_tg(tg_b, dextents<int32_t, 2>(32, 32));
TTG_H VN_tg(tg_vnew, dextents<int32_t, 2>(32, 32));
TTG_H P_tg(tg_u, dextents<int32_t, 2>(32, 32));

threadgroup half4* tg_a4 = reinterpret_cast<threadgroup half4*>(tg_a);
threadgroup half4* tg_b4 = reinterpret_cast<threadgroup half4*>(tg_b);
threadgroup half4* tg_u4 = reinterpret_cast<threadgroup half4*>(tg_u);
threadgroup half4* tg_vn4 = reinterpret_cast<threadgroup half4*>(tg_vnew);
threadgroup float4* tg_tmp4 = reinterpret_cast<threadgroup float4*>(tg_tmp);

const device float4* qn4 = reinterpret_cast<const device float4*>(q_norm);
const device float4* kn4 = reinterpret_cast<const device float4*>(k_norm);
const device vec<QkvT, 4>* qkv4 = reinterpret_cast<const device vec<QkvT, 4>*>(qkv_act);
device float4* y4 = reinterpret_cast<device float4*>(y_out);

auto s_acc = op_ds.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
#pragma unroll
for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
  if (s_acc.is_valid_element(i)) {
    const auto idx = s_acc.get_multidimensional_index(i);
    s_acc[i] = state_s[s_base + size_t(idx[1]) * 128ul + size_t(idx[0])];
  }
}

for (uint c = 0u; c < nc; ++c) {
  const uint t0 = c * 32u;
  const uint L = min(32u, nr - t0);

  // 1. Load decay & beta, compute cumulative log-decay g_cum[0..32].
  if (tid < 32u) {
    if (tid < L) {
      const size_t ab_idx = size_t(t0 + tid) * size_t(nvh) + size_t(vh);
      const float dec = decay[ab_idx];
      tg_g[tid] = (dec > 1e-13f) ? min(log(dec), 0.0f) : -30.0f;
      tg_beta[tid] = beta[ab_idx];
    } else {
      tg_g[tid] = 0.0f;
      tg_beta[tid] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float s = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
      s += tg_g[i];
      tg_g[i] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float g_last = tg_g[L - 1u];
  const float g_end = exp(g_last);
  if (tid < 32u) {
    const float gi = tg_g[tid];
    const float eg = (tid < L) ? exp(gi) : 0.0f;
    tg_eg[tid] = eg;
    tg_egl[tid] = (tid < L) ? exp(g_last - gi) : 0.0f;
    tg_beg[tid] = tg_beta[tid] * eg;
  }

  // 2. Stage K_c -> tg_a, compute KK = K_c @ K_c^T -> tg_tmp, build strictly lower A.
  for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
    const uint r = idx4 >> 5u;
    const uint j4 = idx4 & 31u;
    if (r < L) {
      const size_t k_idx4 = (size_t(t0 + r) * size_t(nkh) + size_t(kh)) * 32ul + size_t(j4);
      tg_a4[idx4] = half4(kn4[k_idx4]);
    } else {
      tg_a4[idx4] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto kk_acc = op_kk.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
  op_kk.run(A_tg, A_tg, kk_acc);
  kk_acc.store(TMP_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < 1024u; idx += 128u) {
    const uint r = idx >> 5u;
    const uint j = idx & 31u;
    if (r < L && j < r) {
      tg_tmp[idx] = tg_beta[r] * exp(tg_g[r] - tg_g[j]) * tg_tmp[idx];
    } else if (r == j) {
      tg_tmp[idx] = 1.0f;
    } else {
      tg_tmp[idx] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Exact FP32 32x32 lower-triangular inverse T = (I + A)^{-1} (2x 16x16 blocks + merge).
  for (uint b = 1u; b <= 16u; b <<= 1u) {
    const uint n_elems = 16u * b;
    const uint bb = b * b;
    for (uint e = tid; e < n_elems; e += 128u) {
      const uint blk = e / bb;
      const uint rem = e - blk * bb;
      const uint i = rem / b;
      const uint j = rem - i * b;
      const uint r0 = blk * (2u * b);
      const uint row2 = r0 + b + i;
      const uint col1 = r0 + j;
      float acc = tg_tmp[row2 * 32u + col1];
      for (uint k = 0u; k < i; ++k) {
        acc += tg_tmp[row2 * 32u + (r0 + b + k)] * tg_tmp[(r0 + b + k) * 32u + col1];
      }
      tg_tmp[(r0 + i) * 32u + (r0 + b + j)] = -acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < n_elems; e += 128u) {
      const uint blk = e / bb;
      const uint rem = e - blk * bb;
      const uint i = rem / b;
      const uint j = rem - i * b;
      const uint r0 = blk * (2u * b);
      const uint row1 = r0 + i;
      const uint row2 = r0 + b + i;
      const uint col1 = r0 + j;
      float acc = tg_tmp[row1 * 32u + (r0 + b + j)];
      for (uint k = j + 1u; k < b; ++k) {
        acc += tg_tmp[row1 * 32u + (r0 + b + k)] * tg_tmp[(r0 + k) * 32u + col1];
      }
      tg_tmp[row2 * 32u + col1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint idx = tid; idx < 1024u; idx += 128u) {
    const uint r = idx >> 5u;
    const uint j = idx & 31u;
    tg_t_half[idx] = (r >= j) ? half(tg_tmp[idx]) : half(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. U_c = T @ (beta * V_c[:, dv0..dv0+32]) -> tg_u (2 KiB).
  for (uint idx4 = tid; idx4 < 256u; idx4 += 128u) {
    const uint r = idx4 >> 3u;
    const uint j4 = idx4 & 7u;
    if (r < L) {
      const size_t v_idx4 = size_t(t0 + r) * size_t(conv_dim4) + size_t(v_offset4 + j4);
      tg_b4[idx4] = half4(float4(qkv4[v_idx4]) * tg_beta[r]);
    } else {
      tg_b4[idx4] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto u_acc = op_tr.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
  op_tr.run(T_tg, B32_tg, u_acc);
  u_acc.store(TMP_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx4 = tid; idx4 < 256u; idx4 += 128u) {
    const uint r = idx4 >> 3u;
    tg_u4[idx4] = (r < L) ? half4(tg_tmp4[idx4]) : half4(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 5. W_c = T @ (beta * exp(G) * K_c) -> tg_a (four 32x32 tiles).
  for (uint ks = 0u; ks < 128u; ks += 32u) {
    const uint ks4 = ks >> 2u;
    for (uint idx4 = tid; idx4 < 256u; idx4 += 128u) {
      const uint r = idx4 >> 3u;
      const uint j4 = idx4 & 7u;
      tg_b4[idx4] = (r < L) ? half4(float4(tg_a4[r * 32u + ks4 + j4]) * tg_beg[r]) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto w_acc = op_tr.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
    op_tr.run(T_tg, B32_tg, w_acc);
    w_acc.store(TMP_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx4 = tid; idx4 < 256u; idx4 += 128u) {
      const uint r = idx4 >> 3u;
      const uint j4 = idx4 & 7u;
      tg_a4[r * 32u + ks4 + j4] = (r < L) ? half4(tg_tmp4[idx4]) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 6. Cast persistent FP32 s_acc -> tg_b (tg_s[32, 128] half), compute WS = W_c @ S^T -> V_new.
  #pragma unroll
  for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
    if (s_acc.is_valid_element(i)) {
      const auto idx = s_acc.get_multidimensional_index(i);
      tg_b[uint(idx[1]) * 128u + uint(idx[0])] = half(s_acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto ws_acc = op_kk.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
  op_kk.run(A_tg, B_tg, ws_acc);
  ws_acc.store(TMP_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx4 = tid; idx4 < 256u; idx4 += 128u) {
    const uint r = idx4 >> 3u;
    tg_vn4[idx4] = (r < L) ? half4(float4(tg_u4[idx4]) - tg_tmp4[idx4]) : half4(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 7. If WRITE_Y: O_inter = (exp(G) * Q_c) @ S^T (kept in oi_acc registers).
  auto oi_acc = op_kk.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
  if (WRITE_Y) {
    for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
      const uint r = idx4 >> 5u;
      const uint j4 = idx4 & 31u;
      if (r < L) {
        const size_t q_idx4 = (size_t(t0 + r) * size_t(nkh) + size_t(kh)) * 32ul + size_t(j4);
        tg_a4[idx4] = half4(qn4[q_idx4] * tg_eg[r]);
      } else {
        tg_a4[idx4] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_kk.run(A_tg, B_tg, oi_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 8. State update: S <- g_end * S + V_new^T @ K_end.
  for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
    const uint r = idx4 >> 5u;
    const uint j4 = idx4 & 31u;
    if (r < L) {
      const size_t k_idx4 = (size_t(t0 + r) * size_t(nkh) + size_t(kh)) * 32ul + size_t(j4);
      tg_a4[idx4] = half4(kn4[k_idx4] * tg_egl[r]);
    } else {
      tg_a4[idx4] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma unroll
  for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
    if (s_acc.is_valid_element(i)) {
      s_acc[i] *= g_end;
    }
  }
  op_ds.run(VN_tg, A_tg, s_acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 9. If WRITE_Y: intra-chunk P = causal(Q_c @ K_c^T * exp(g[r] - g[j])), O = O_inter + P @ V_new.
  if (WRITE_Y) {
    for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
      const uint r = idx4 >> 5u;
      const uint j4 = idx4 & 31u;
      if (r < L) {
        const size_t qk_idx4 = (size_t(t0 + r) * size_t(nkh) + size_t(kh)) * 32ul + size_t(j4);
        tg_a4[idx4] = half4(qn4[qk_idx4]);
        tg_b4[idx4] = half4(kn4[qk_idx4]);
      } else {
        tg_a4[idx4] = half4(0.0h);
        tg_b4[idx4] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto qk_acc = op_kk.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
    op_kk.run(A_tg, B_tg, qk_acc);
    #pragma unroll
    for (uint16_t i = 0; i < qk_acc.get_capacity(); ++i) {
      if (qk_acc.is_valid_element(i)) {
        const auto idx2 = qk_acc.get_multidimensional_index(i);
        const uint j = uint(idx2[0]);
        const uint r = uint(idx2[1]);
        tg_u[r * 32u + j] = (r < L && j <= r) ? half(qk_acc[i] * exp(tg_g[r] - tg_g[j])) : half(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto o_intra = op_tr.template get_destination_cooperative_tensor<TTG_H, TTG_H, float>();
    op_tr.run(P_tg, VN_tg, o_intra);
    #pragma unroll
    for (uint16_t i = 0; i < o_intra.get_capacity(); ++i) {
      o_intra[i] += oi_acc[i];
    }
    o_intra.store(TMP_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx4 = tid; idx4 < 256u; idx4 += 128u) {
      const uint r = idx4 >> 3u;
      const uint j4 = idx4 & 7u;
      if (r < L) {
        const size_t y_idx4 =
            (size_t(t0 + r) * size_t(nvh) + size_t(vh)) * 32ul + size_t(dv04 + j4);
        y4[y_idx4] = tg_tmp4[idx4];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

TDEV_F S_dev(state_s + s_base, dextents<int32_t, 2>(128, 32));
s_acc.store(S_dev);

#else
#error "qwen4_deltanet.metal requires a QWEN4_DN_* variant macro"
#endif
