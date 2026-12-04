// qwen4_hc.metal: clean-room Metal kernels for Qwen4 4-stream Hyper-Connections and
// grouped (1.0 + weight) RMSNorm.
#pragma clang fp contract(off)

#if defined(QWEN4_HC_RMSNORM)
// Grouped RMSNorm with (1.0 + weight) convention.
// One 32-lane simdgroup owns one (token, group) vector of length group_size.
const uint g = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
if (g >= uint(num_groups) || t >= uint(rows)) return;

const uint d = uint(group_size);
const size_t base = (size_t(t) * size_t(num_groups) + size_t(g)) * size_t(d);
const size_t w_base = WEIGHT_SHARED ? size_t(0) : (size_t(g) * size_t(d));

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float v = float(x[base + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);

for (uint i = lane; i < d; i += 32u) {
  const float v = (float(x[base + i]) * inv) * (1.0f + float(weight[w_base + i]));
  out[base + i] = static_cast<OutT>(v);
}

#elif defined(QWEN4_HC_SILU_DIV)
// out[i] = silu(x[i] * inv_hc) (overflow-safe for extreme negative v <= -89)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
const float v = float(x[i]) * inv_hc;
const float e = exp(-fabs(v));
out[i] = static_cast<OutT>((v < 0.0f ? v * e : v) / (1.0f + e));

#elif defined(QWEN4_HC_MIX_MEAN)
// x_in[t, j] = mean_s(sigmoid(up_out[t, s, j]) * h_n[t, s, j])
const uint j = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint dim = uint(d);
const uint hc = uint(hc_count);
if (j >= dim || t >= uint(rows)) return;

float acc = 0.0f;
const size_t row_base = size_t(t) * size_t(hc) * size_t(dim);
for (uint s = 0u; s < hc; ++s) {
  const size_t idx = row_base + size_t(s) * size_t(dim) + size_t(j);
  const float u = float(up_out[idx]);
  const float eu = exp(-fabs(u));
  const float w_mix = (u < 0.0f ? eu : 1.0f) / (1.0f + eu);
  acc += w_mix * float(h_n[idx]);
}
x_in[size_t(t) * size_t(dim) + size_t(j)] = static_cast<OutT>(acc * inv_hc);

#elif defined(QWEN4_HC_INJECT_ADD)
// h[t, s, j] += block_out[t, j] * (2.0 * sigmoid(inj_raw[t, s] * inv_hc))
const uint j = thread_position_in_grid.x;
const uint s = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint dim = uint(d);
const uint hc = uint(hc_count);
if (j >= dim || s >= hc || t >= uint(rows)) return;

const float raw = float(inj_raw[size_t(t) * size_t(hc) + size_t(s)]) * inv_hc;
const float er = exp(-fabs(raw));
const float scale = (raw < 0.0f ? 2.0f * er : 2.0f) / (1.0f + er);
const size_t h_idx = (size_t(t) * size_t(hc) + size_t(s)) * size_t(dim) + size_t(j);
const float b_val = float(block_out[size_t(t) * size_t(dim) + size_t(j)]);
h[h_idx] = static_cast<OutT>(float(h[h_idx]) + b_val * scale);

#elif defined(QWEN4_EMBED_REPEAT_HC)
// Replicate emb[t, j] into h[t, s, j] for s in 0..hc_count.
const uint j = thread_position_in_grid.x;
const uint s = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint dim = uint(d);
const uint hc = uint(hc_count);
if (j >= dim || s >= hc || t >= uint(rows)) return;

const float v = float(emb[size_t(t) * size_t(dim) + size_t(j)]);
h[(size_t(t) * size_t(hc) + size_t(s)) * size_t(dim) + size_t(j)] = static_cast<OutT>(v);

#else
#error "qwen4_hc.metal requires a QWEN4_HC_* variant macro"
#endif
