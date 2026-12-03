// adalayernorm_concat: AdaLayerNorm over last dim C on x[L, C] with eps=1e-5,
// (1 + gamma) * x_norm + beta, writing into out[L, out_stride] and optionally appending s_dur[S].
// One threadgroup (256 threads) per sequence position l in 0..L.
#pragma clang fp contract(off)
const uint row_idx = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint u_l = uint(seq_len);
const uint u_c = uint(channels);
const uint u_s = uint(style_dim);
if (row_idx >= u_l) return;

threadgroup float shared_sum[8];
const size_t x_row = size_t(row_idx) * size_t(u_c);

float sum = 0.0f;
for (uint c = tid; c < u_c; c += 256u) {
  sum += float(x[x_row + c]);
}
sum = simd_sum(sum);
if (lane == 0u) shared_sum[sg] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  float t = (lane < 8u) ? shared_sum[lane] : 0.0f;
  t = simd_sum(t);
  if (lane == 0u) shared_sum[0] = t / float(u_c);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float mean = shared_sum[0];
threadgroup_barrier(mem_flags::mem_threadgroup);

float var_sum = 0.0f;
for (uint c = tid; c < u_c; c += 256u) {
  const float d = float(x[x_row + c]) - mean;
  var_sum += d * d;
}
var_sum = simd_sum(var_sum);
if (lane == 0u) shared_sum[sg] = var_sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  float t = (lane < 8u) ? shared_sum[lane] : 0.0f;
  t = simd_sum(t);
  if (lane == 0u) shared_sum[0] = rsqrt(t / float(u_c) + eps);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv_std = shared_sum[0];

const uint out_stride = CONCAT_STYLE ? (u_c + u_s) : u_c;
const size_t o_row = size_t(row_idx) * size_t(out_stride);
for (uint c = tid; c < u_c; c += 256u) {
  const float gamma = float(style_gb[c]);
  const float beta = float(style_gb[u_c + c]);
  const float y = (1.0f + gamma) * ((float(x[x_row + c]) - mean) * inv_std) + beta;
  out[o_row + c] = static_cast<OutT>(y);
}
if (CONCAT_STYLE) {
  for (uint j = tid; j < u_s; j += 256u) {
    out[o_row + u_c + j] = static_cast<OutT>(float(style_vec[j]));
  }
}
