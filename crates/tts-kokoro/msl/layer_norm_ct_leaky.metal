// layer_norm_ct_leaky: LayerNorm over channel dim C at each position t of x[C, L]
// with weights gamma[C], beta[C], eps=1e-5, followed by LeakyReLU(slope).
// One threadgroup (256 threads) per timestep t in 0..L.
#pragma clang fp contract(off)
const uint t = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint u_c = uint(channels);
const uint u_l = uint(seq_len);
if (t >= u_l) return;

threadgroup float shared_sum[8];

float sum = 0.0f;
for (uint c = tid; c < u_c; c += 256u) {
  sum += float(x[size_t(c) * size_t(u_l) + t]);
}
sum = simd_sum(sum);
if (lane == 0u) shared_sum[sg] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  float tot = (lane < 8u) ? shared_sum[lane] : 0.0f;
  tot = simd_sum(tot);
  if (lane == 0u) shared_sum[0] = tot / float(u_c);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float mean = shared_sum[0];
threadgroup_barrier(mem_flags::mem_threadgroup);

float var_sum = 0.0f;
for (uint c = tid; c < u_c; c += 256u) {
  const float d = float(x[size_t(c) * size_t(u_l) + t]) - mean;
  var_sum += d * d;
}
var_sum = simd_sum(var_sum);
if (lane == 0u) shared_sum[sg] = var_sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  float tot = (lane < 8u) ? shared_sum[lane] : 0.0f;
  tot = simd_sum(tot);
  if (lane == 0u) shared_sum[0] = rsqrt(tot / float(u_c) + eps);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv_std = shared_sum[0];

for (uint c = tid; c < u_c; c += 256u) {
  const size_t idx = size_t(c) * size_t(u_l) + t;
  float y = (float(x[idx]) - mean) * inv_std * float(gamma[c]) + float(beta[c]);
  y = y >= 0.0f ? y : (y * slope);
  out[idx] = static_cast<OutT>(y);
}
