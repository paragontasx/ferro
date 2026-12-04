// qwen4_vision.metal: clean-room Metal kernels for Qwen4MoeVisionModel (27L ViT):
// 1. Patch bias + bilinear-interpolated pos_embed addition
// 2. Standard affine LayerNorm (weight * (x - mean) * rsqrt(var + eps) + bias)
// 3. QKV bias add + split [N, 3, H, D] + axial 2D NeoX RoPE on Q and K
// 4. Bidirectional non-causal multi-head online-softmax attention
// 5. Fused bias + residual writeback
// 6. Bias + gelu_pytorch_tanh (ViT MLP)
// 7. Bias + exact GELU (PatchMerger fc1, A&S 7.1.26 erf < 1.5e-7 error)
// 8. Bias addition (PatchMerger fc2)
#pragma clang fp contract(off)

#if defined(QWEN4_VIS_ADD_BIAS_POS)
// out[p, d] = x[p, d] + bias[d] + sum_{k=0..4} interp_w[p, k] * pos_embed[interp_idx[p, k], d]
const uint d = thread_position_in_grid.x;
const uint p = thread_position_in_grid.y;
const uint h = uint(hidden);
if (d >= h || p >= uint(rows)) return;

const size_t idx_base = size_t(p) * 4u;
const uint i0 = interp_idx[idx_base + 0u];
const uint i1 = interp_idx[idx_base + 1u];
const uint i2 = interp_idx[idx_base + 2u];
const uint i3 = interp_idx[idx_base + 3u];
const float w0 = float(interp_w[idx_base + 0u]);
const float w1 = float(interp_w[idx_base + 1u]);
const float w2 = float(interp_w[idx_base + 2u]);
const float w3 = float(interp_w[idx_base + 3u]);

const float pos_val =
    w0 * float(pos_embed[size_t(i0) * size_t(h) + size_t(d)]) +
    w1 * float(pos_embed[size_t(i1) * size_t(h) + size_t(d)]) +
    w2 * float(pos_embed[size_t(i2) * size_t(h) + size_t(d)]) +
    w3 * float(pos_embed[size_t(i3) * size_t(h) + size_t(d)]);

const size_t off = size_t(p) * size_t(h) + size_t(d);
out[off] = float(x[off]) + float(bias[d]) + pos_val;

#elif defined(QWEN4_VIS_LAYERNORM)
// Standard affine LayerNorm per row: one 32-lane simdgroup owns one row r.
const uint lane = thread_index_in_simdgroup;
const uint r = thread_position_in_grid.y;
if (r >= uint(rows)) return;

const uint d = uint(dim);
const size_t base = size_t(r) * size_t(d);

float sum = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  sum += float(x[base + size_t(i)]);
}
const float mean = simd_sum(sum) / float(d);

float var_sum = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float diff = float(x[base + size_t(i)]) - mean;
  var_sum += diff * diff;
}
const float inv = rsqrt(simd_sum(var_sum) / float(d) + eps);

for (uint i = lane; i < d; i += 32u) {
  const float normed = (float(x[base + size_t(i)]) - mean) * inv;
  out[base + size_t(i)] = normed * float(weight[i]) + float(bias[i]);
}

#elif defined(QWEN4_VIS_QKV_BIAS_ROPE)
// Splits qkv[t, 3 * H] + qkv_bias[3 * H] into Q, K, V [t, num_heads, head_dim]
// and applies axial 2D NeoX rotate_half RoPE to Q and K in FP32.
// Grid: [num_heads * half_d, rows, 1].
const uint gid = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint nh = uint(num_heads);
const uint hd = uint(head_dim);
const uint half_d = hd >> 1u;
const uint total_pairs = nh * half_d;
if (gid >= total_pairs || t >= uint(rows)) return;

const uint h = gid / half_d;
const uint j = gid - h * half_d;
const uint hidden = nh * hd;

const size_t row_qkv = size_t(t) * size_t(3u * hidden);
const size_t h_off = size_t(h) * size_t(hd);
const size_t out_base = size_t(t) * size_t(hidden) + h_off;

const float c = float(rope_cos[size_t(t) * size_t(half_d) + size_t(j)]);
const float s = float(rope_sin[size_t(t) * size_t(half_d) + size_t(j)]);

// Q (segment 0)
const size_t q_b0 = h_off + size_t(j);
const size_t q_b1 = h_off + size_t(j + half_d);
const float q0 = float(qkv[row_qkv + q_b0]) + float(qkv_bias[q_b0]);
const float q1 = float(qkv[row_qkv + q_b1]) + float(qkv_bias[q_b1]);
q_out[out_base + size_t(j)] = q0 * c - q1 * s;
q_out[out_base + size_t(j + half_d)] = q1 * c + q0 * s;

// K (segment 1)
const size_t k_b0 = size_t(hidden) + q_b0;
const size_t k_b1 = size_t(hidden) + q_b1;
const float k0 = float(qkv[row_qkv + k_b0]) + float(qkv_bias[k_b0]);
const float k1 = float(qkv[row_qkv + k_b1]) + float(qkv_bias[k_b1]);
k_out[out_base + size_t(j)] = k0 * c - k1 * s;
k_out[out_base + size_t(j + half_d)] = k1 * c + k0 * s;

// V (segment 2, no RoPE)
const size_t v_b0 = size_t(2u * hidden) + q_b0;
const size_t v_b1 = size_t(2u * hidden) + q_b1;
v_out[out_base + size_t(j)] = float(qkv[row_qkv + v_b0]) + float(qkv_bias[v_b0]);
v_out[out_base + size_t(j + half_d)] = float(qkv[row_qkv + v_b1]) + float(qkv_bias[v_b1]);

#elif defined(QWEN4_VIS_ATTEND)
// Full bidirectional non-causal online-softmax attention over [seg_start, seg_end).
// One 32-lane simdgroup owns one (t, h).
const uint h = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nh = uint(num_heads);
if (h >= nh || t >= uint(rows)) return;

const uint d = uint(head_dim);
const uint hidden = nh * d;
const size_t q_base = (size_t(t) * size_t(nh) + size_t(h)) * size_t(d);
const size_t h_off = size_t(h) * size_t(d);

float q_reg[D_SLOTS];
float acc[D_SLOTS];
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  q_reg[di] = (j < d) ? float(q[q_base + size_t(j)]) : 0.0f;
  acc[di] = 0.0f;
}

float m = -INFINITY;
float l = 0.0f;
const uint s_begin = uint(seg_start);
const uint s_end = uint(seg_end);

for (uint p = s_begin; p < s_end; ++p) {
  const size_t kv_base = size_t(p) * size_t(hidden) + h_off;
  float dot = 0.0f;
  for (uint di = 0u; di < uint(D_SLOTS); ++di) {
    const uint j = lane + di * 32u;
    if (j < d) {
      dot += q_reg[di] * float(k[kv_base + size_t(j)]);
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
      acc[di] = acc[di] * alpha + w * float(v[kv_base + size_t(j)]);
    }
  }
}

const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
for (uint di = 0u; di < uint(D_SLOTS); ++di) {
  const uint j = lane + di * 32u;
  if (j < d) {
    out[q_base + size_t(j)] = acc[di] * inv_l;
  }
}

#elif defined(QWEN4_VIS_ADD_BIAS_RESIDUAL)
// out[r, d] = residual[r, d] + delta[r, d] + bias[d]
const uint d = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint w = uint(dim);
if (d >= w || r >= uint(rows)) return;
const size_t off = size_t(r) * size_t(w) + size_t(d);
out[off] = float(residual[off]) + float(delta[off]) + float(bias[d]);

#elif defined(QWEN4_VIS_BIAS_GELU_TANH)
// out[r, d] = gelu_pytorch_tanh(x[r, d] + bias[d])
const uint d = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint w = uint(dim);
if (d >= w || r >= uint(rows)) return;
const size_t off = size_t(r) * size_t(w) + size_t(d);
const float v = float(x[off]) + float(bias[d]);
const float inner = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -20.0f, 20.0f);
out[off] = 0.5f * v * (1.0f + tanh(inner));

#elif defined(QWEN4_VIS_BIAS_GELU_EXACT)
// out[r, d] = 0.5 * v * (1 + erf(v / sqrt(2))), using A&S 7.1.26 (max error < 1.5e-7).
const uint d = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint w = uint(dim);
if (d >= w || r >= uint(rows)) return;
const size_t off = size_t(r) * size_t(w) + size_t(d);
const float v = float(x[off]) + float(bias[d]);
const float z = fabs(v * 0.7071067811865475f);
const float t = 1.0f / (1.0f + 0.3275911f * z);
const float poly =
    t * (0.254829592f +
         t * (-0.284496736f +
              t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
const float erf_abs = 1.0f - poly * exp(-z * z);
const float erf_val = (v >= 0.0f) ? erf_abs : -erf_abs;
out[off] = 0.5f * v * (1.0f + erf_val);

#elif defined(QWEN4_VIS_ADD_BIAS)
// out[r, d] = x[r, d] + bias[d]
const uint d = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint w = uint(dim);
if (d >= w || r >= uint(rows)) return;
const size_t off = size_t(r) * size_t(w) + size_t(d);
out[off] = float(x[off]) + float(bias[d]);

#else
#error "qwen4_vision.metal requires a QWEN4_VIS_* variant macro"
#endif
