// qwen4_ple.metal: clean-room Metal kernels for Qwen4 PLE signed-sqrt dot gate,
// dilated causal depthwise conv1d + SiLU + residual add, and rolling conv-state update.
#pragma clang fp contract(off)

#if defined(QWEN4_PLE_GATE_GV)
// Signed-sqrt scaled dot gate per HC stream -> gv[t, s, j] = sigmoid(signed_sqrt(dot(K, Q)/sqrt(d))) * V[t, j].
// One 32-lane simdgroup owns one (t, s).
const uint s = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint hc = uint(hc_count);
if (s >= hc || t >= uint(rows)) return;

const uint dim = uint(d);
const size_t kq_base = (size_t(t) * size_t(hc) + size_t(s)) * size_t(dim);
const size_t v_base = size_t(t) * size_t(dim);

float dot = 0.0f;
for (uint j = lane; j < dim; j += 32u) {
  dot += float(k[kq_base + j]) * float(q[kq_base + j]);
}
dot = simd_sum(dot);

const float raw_g = dot * inv_sqrt_d;
const float signed_sqrt =
    (raw_g == 0.0f) ? 0.0f : copysign(sqrt(max(fabs(raw_g), 1e-6f)), raw_g);
const float es = exp(-fabs(signed_sqrt));
const float sg = (signed_sqrt < 0.0f ? es : 1.0f) / (1.0f + es);

for (uint j = lane; j < dim; j += 32u) {
  gv[kq_base + j] = static_cast<OutT>(sg * float(v[v_base + j]));
}

#elif defined(QWEN4_PLE_CONV_ADD)
// Dilated causal depthwise conv1d (k=4, dilation=3) + SiLU + residual add into H.
// Reads conv_state read-only; caller invokes QWEN4_CONV_STATE_UPDATE afterwards.
const uint c = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint ch = uint(channels);
if (c >= ch || t >= uint(rows)) return;

const uint k_sz = uint(conv_k);
const uint dil = uint(dilation);
const uint hist_len = (k_sz - 1u) * dil;
const size_t w_base = size_t(c) * size_t(k_sz);

float acc = 0.0f;
for (uint tap = 0u; tap < k_sz; ++tap) {
  const uint v_idx = t + tap * dil;
  float x_val;
  if (v_idx < hist_len) {
    x_val = float(conv_state[size_t(v_idx) * size_t(ch) + size_t(c)]);
  } else {
    x_val = float(normed[size_t(v_idx - hist_len) * size_t(ch) + size_t(c)]);
  }
  acc += float(conv_w[w_base + tap]) * x_val;
}
const float ea = exp(-fabs(acc));
const float silu_acc = (acc < 0.0f ? acc * ea : acc) / (1.0f + ea);
const size_t idx = size_t(t) * size_t(ch) + size_t(c);
h[idx] = static_cast<OutT>(float(h[idx]) + float(gv[idx]) + silu_acc);

#elif defined(QWEN4_PLE_CONV_ADD_TREE)
// Tree-aware dilated causal depthwise conv1d (k=4, dilation=3) + SiLU + residual add into H.
// Reads conv_state read-only and follows each node's ancestor path in `tree_anc[t, d]`.
const uint c = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint ch = uint(channels);
if (c >= ch || t >= uint(rows)) return;

const uint k_sz = uint(conv_k);
const uint dil = uint(dilation);
const uint hist_len = (k_sz - 1u) * dil;
const uint d_t = node_depths[t];
const size_t w_base = size_t(c) * size_t(k_sz);
const size_t anc_base = size_t(t) * 16u;

float acc = 0.0f;
for (uint tap = 0u; tap < k_sz; ++tap) {
  const uint v_idx = d_t + tap * dil;
  float x_val;
  if (v_idx < hist_len) {
    x_val = float(conv_state[size_t(v_idx) * size_t(ch) + size_t(c)]);
  } else {
    const uint anc_node = tree_anc[anc_base + size_t(v_idx - hist_len)];
    x_val = float(normed[size_t(anc_node) * size_t(ch) + size_t(c)]);
  }
  acc += float(conv_w[w_base + tap]) * x_val;
}
const float ea = exp(-fabs(acc));
const float silu_acc = (acc < 0.0f ? acc * ea : acc) / (1.0f + ea);
const size_t idx = size_t(t) * size_t(ch) + size_t(c);
h[idx] = static_cast<OutT>(float(h[idx]) + float(gv[idx]) + silu_acc);

#elif defined(QWEN4_CONV_STATE_UPDATE)
// Shifts rolling conv_state[hist_len, channels] left by `rows` and appends the trailing frames of `frames`.
// One thread owns one channel c; ascending shift order is race-free for any hist_len.
const uint c = thread_position_in_grid.x;
const uint ch = uint(channels);
if (c >= ch) return;

const uint hl = uint(hist_len);
const uint nr = uint(rows);
if (hl == 0u || nr == 0u) return;

if (nr >= hl) {
  const uint src_off = nr - hl;
  for (uint f = 0u; f < hl; ++f) {
    const float v = float(frames[size_t(src_off + f) * size_t(ch) + size_t(c)]);
    conv_state[size_t(f) * size_t(ch) + size_t(c)] = static_cast<StateT>(v);
  }
} else {
  const uint keep = hl - nr;
  for (uint f = 0u; f < keep; ++f) {
    conv_state[size_t(f) * size_t(ch) + size_t(c)] =
        conv_state[size_t(f + nr) * size_t(ch) + size_t(c)];
  }
  for (uint f = 0u; f < nr; ++f) {
    const float v = float(frames[size_t(f) * size_t(ch) + size_t(c)]);
    conv_state[size_t(keep + f) * size_t(ch) + size_t(c)] = static_cast<StateT>(v);
  }
}

#else
#error "qwen4_ple.metal requires a QWEN4_PLE_* or QWEN4_CONV_STATE_UPDATE macro"
#endif
