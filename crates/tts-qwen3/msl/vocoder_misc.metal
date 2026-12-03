// vocoder_misc: small clean-room elementwise / layout / RVQ / ConvNeXt / final-conv kernels.
// Selected via #ifdef guards in kernel header.

#ifdef K_BIAS_GELU
// Exact GELU(x + bias) over [rows, cols]: 0.5 * v * (1 + erf(v * FRAC_1_SQRT_2)).
// Uses Abramowitz & Stegun 7.1.26 rational erf approximation (max error < 1.5e-7 in FP32).
const uint idx = thread_position_in_grid.x;
const uint u_cols = uint(cols);
const uint total = uint(rows) * u_cols;
if (idx >= total) return;
const uint c = idx % u_cols;
const float v = float(x[idx]) + float(bias[c]);
const float z = v * 0.7071067811865475244f;
const float az = fabs(z);
const float t = 1.0f / (1.0f + 0.3275911f * az);
const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
const float erf_z = copysign(1.0f - poly * exp(-az * az), z);
out[idx] = static_cast<OutT>(0.5f * v * (1.0f + erf_z));
#endif

#ifdef K_CONVNEXT_POST_CT
// ConvNeXt residual combine + transpose [T, C] -> [C, T]:
// out_ct[c, t] = res_ct[c, t] + gamma[c] * (pw2_tc[t, c] + bias[c]).
const uint t = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
const uint u_t = uint(t_len);
const uint u_c = uint(channels);
if (t >= u_t || c >= u_c) return;
const size_t ct_idx = size_t(c) * size_t(u_t) + size_t(t);
const size_t tc_idx = size_t(t) * size_t(u_c) + size_t(c);
const float v = float(pw2_tc[tc_idx]) + float(bias[c]);
out_ct[ct_idx] = float(res_ct[ct_idx]) + float(gamma[c]) * v;
#endif

#ifdef K_LAYERSCALE_ADD
// out[r, c] = res[r, c] + scale[c] * x[r, c]
const uint idx = thread_position_in_grid.x;
const uint u_cols = uint(cols);
const uint total = uint(rows) * u_cols;
if (idx >= total) return;
const uint c = idx % u_cols;
out[idx] = static_cast<OutT>(float(res[idx]) + float(scale[c]) * float(x[idx]));
#endif

#ifdef K_ADD_BIAS
// out[r, c] = OutT(x[r, c] + bias[c])
const uint idx = thread_position_in_grid.x;
const uint u_cols = uint(cols);
const uint total = uint(rows) * u_cols;
if (idx >= total) return;
const uint c = idx % u_cols;
out[idx] = static_cast<OutT>(float(x[idx]) + float(bias[c]));
#endif

#ifdef K_ADD_BIAS_SILU
// out[r, c] = OutT(silu(x[r, c] + bias[c]))
const uint idx = thread_position_in_grid.x;
const uint u_cols = uint(cols);
const uint total = uint(rows) * u_cols;
if (idx >= total) return;
const uint c = idx % u_cols;
const float v = float(x[idx]) + float(bias[c]);
out[idx] = static_cast<OutT>(v / (1.0f + exp(-v)));
#endif

#ifdef K_TRANSPOSE_2D
// out[c, r] = x[r, c] for x [rows, cols] -> out [cols, rows]
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint u_rows = uint(rows);
const uint u_cols = uint(cols);
if (r >= u_rows || c >= u_cols) return;
out[size_t(c) * size_t(u_rows) + size_t(r)] = static_cast<OutT>(float(x[size_t(r) * size_t(u_cols) + size_t(c)]));
#endif

#ifdef K_RVQ_LOOKUP_SUM
// SplitRVQ codebook lookup for codes [t_len, 16]:
//   sem_out[t, d] = cb0[codes[t, 0], d]
//   ac_out[t, d]  = sum_{q=1..15} cb_rest[(q-1)*cb_size + codes[t, q], d]
// Launch: grid = [cb_dim, t_len, 1], group = [256, 1, 1].
const uint d = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint u_dim = uint(cb_dim);
const uint u_t = uint(t_len);
const uint u_cbsz = uint(cb_size);
if (d >= u_dim || t >= u_t) return;
const size_t c_base = size_t(t) * 16u;
const uint c0 = codes[c_base];
const size_t out_idx = size_t(t) * size_t(u_dim) + size_t(d);
sem_out[out_idx] = (c0 < u_cbsz) ? float(cb0[size_t(c0) * size_t(u_dim) + size_t(d)]) : 0.0f;
float sum_ac = 0.0f;
for (uint q = 0u; q < 15u; ++q) {
  const uint cq = codes[c_base + 1u + q];
  if (cq < u_cbsz) {
    sum_ac += float(cb_rest[(size_t(q) * size_t(u_cbsz) + size_t(cq)) * size_t(u_dim) + size_t(d)]);
  }
}
ac_out[out_idx] = sum_ac;
#endif

#ifdef K_CONV1D_FINAL_CLIP
// Final BigVGAN CausalConv1d(c_in -> 1, k_size, left_pad = k_size - 1) + bias + clamp(-1, 1).
// x: [c_in, t_len], w: [c_in, k_size], bias: [1], out: [t_len].
// Launch: grid = [t_len, 1, 1], group = [256, 1, 1].
const uint t = thread_position_in_grid.x;
const uint u_t = uint(t_len);
const uint u_cin = uint(c_in);
const uint u_k = uint(k_size);
if (t >= u_t) return;
const int pad = int(u_k) - 1;
float acc = float(bias[0]);
for (uint ci = 0u; ci < u_cin; ++ci) {
  const size_t xb = size_t(ci) * size_t(u_t);
  const size_t wb = size_t(ci) * size_t(u_k);
  for (uint k = 0u; k < u_k; ++k) {
    const int src = int(t) + int(k) - pad;
    if (src >= 0 && src < int(u_t)) {
      acc += float(x[xb + size_t(src)]) * float(w[wb + k]);
    }
  }
}
out[t] = clamp(acc, -1.0f, 1.0f);
#endif

#ifdef K_CP_INIT_STEP0
// Prepares CodePredictor step 0 input [2, dim] = [talker_hidden, talker_codec_emb[code_0]],
// initializes accum_embed [dim] = tts_pad_embed + talker_codec_emb[code_0],
// and writes codes_out[0] = code_0.
// Launch: grid = [dim, 1, 1], group = [256, 1, 1].
const uint d = thread_position_in_grid.x;
const uint u_d = uint(dim);
if (d >= u_d) return;
const uint c0 = uint(code_0);
if (d == 0u) {
  codes_out[0] = c0;
}
const float h = float(talker_hidden[d]);
const float pad = float(tts_pad_embed[d]);
const float e0 = float(talker_codec_emb[size_t(c0) * size_t(u_d) + size_t(d)]);
cp_in0[d] = static_cast<OutT>(h);
cp_in0[u_d + d] = static_cast<OutT>(e0);
accum_embed[d] = static_cast<OutT>(pad + e0);
#endif
