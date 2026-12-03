// adain_act: fused InstanceNorm1d(eps) + AdaIN((1 + gamma) * x_norm + beta) + optional activation
// over [C, T] channel-first activations. One threadgroup (256 threads) per channel c in 0..C.
// ACT_MODE: 0 = identity, 1 = LeakyReLU(slope), 2 = Snake(y + sin(a*y)^2 / a).
// When PADDED_OUT is true, writes into [C, out_stride] with zero-filled [0..out_pad_left) and
// [out_pad_left + t_len .. out_stride) margins for zero-boundary direct NAX Conv1d.
#pragma clang fp contract(off)
const uint c = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint u_c = uint(channels);
const uint u_t = uint(t_len);
if (c >= u_c) return;

threadgroup float shared_sum[8];
const size_t row = size_t(c) * size_t(u_t);

// Pass 1: mean over time
float sum = 0.0f;
for (uint t = tid; t < u_t; t += 256u) {
  sum += float(x[row + t]);
}
sum = simd_sum(sum);
if (lane == 0u) shared_sum[sg] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
if (sg == 0u) {
  total = (lane < 8u) ? shared_sum[lane] : 0.0f;
  total = simd_sum(total);
  if (lane == 0u) shared_sum[0] = total / float(u_t);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float mean = shared_sum[0];
threadgroup_barrier(mem_flags::mem_threadgroup);

// Pass 2: population variance over time
float var_sum = 0.0f;
for (uint t = tid; t < u_t; t += 256u) {
  const float d = float(x[row + t]) - mean;
  var_sum += d * d;
}
var_sum = simd_sum(var_sum);
if (lane == 0u) shared_sum[sg] = var_sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  float vt = (lane < 8u) ? shared_sum[lane] : 0.0f;
  vt = simd_sum(vt);
  if (lane == 0u) shared_sum[0] = rsqrt(vt / float(u_t) + eps);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv_std = shared_sum[0];

const float gamma = float(style_gb[c]);
const float beta = float(style_gb[u_c + c]);
const float scale = (1.0f + gamma) * inv_std;
const float a = (ACT_MODE == 2) ? float(alpha[c]) : 1.0f;
const float inv_a = (ACT_MODE == 2) ? (1.0f / a) : 1.0f;

// Pass 3: affine transform + activation (with optional zero-padded output stride)
if (PADDED_OUT) {
  const uint u_pad = uint(out_pad_left);
  const uint u_stride = uint(out_stride);
  const size_t out_row = size_t(c) * size_t(u_stride);
  if (tid < u_pad) {
    out[out_row + tid] = static_cast<OutT>(0.0f);
  }
  for (uint t = tid; t < u_t; t += 256u) {
    float y = (float(x[row + t]) - mean) * scale + beta;
    if (ACT_MODE == 1) {
      y = y >= 0.0f ? y : (y * slope);
    } else if (ACT_MODE == 2) {
      const float s = sin(a * y);
      y = y + (s * s) * inv_a;
    }
    out[out_row + u_pad + t] = static_cast<OutT>(y);
  }
  const uint right_start = u_pad + u_t;
  for (uint t = right_start + tid; t < u_stride; t += 256u) {
    out[out_row + t] = static_cast<OutT>(0.0f);
  }
} else {
  for (uint t = tid; t < u_t; t += 256u) {
    float y = (float(x[row + t]) - mean) * scale + beta;
    if (ACT_MODE == 1) {
      y = y >= 0.0f ? y : (y * slope);
    } else if (ACT_MODE == 2) {
      const float s = sin(a * y);
      y = y + (s * s) * inv_a;
    }
    out[row + t] = static_cast<OutT>(y);
  }
}
