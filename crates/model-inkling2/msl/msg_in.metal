// msg_in: written for hivengine, rms(m))`). One threadgroup of 256 per
// (row, half): half 0 normalises h[row], half 1 m[row], into out[row][half * D ..]; the arithmetic of ops' rms_norm
// without a weight (FP32 sum of squares thread-strided, simd_sum, the 8 partials in order, precise::rsqrt).
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint half_i = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint D = uint(d);
threadgroup float partial[8];
const size_t base = size_t(row) * D;
float acc = 0.0f;
for (uint i = tid; i < D; i += 256u) {
  const float v = half_i == 0u ? float(h[base + i]) : float(m[base + i]);
  acc += v * v;
}
acc = simd_sum(acc);
if (lane == 0u) partial[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
for (uint s = 0; s < 8u; ++s) total += partial[s];
const float inv = metal::precise::rsqrt(total / float(D) + eps);
const size_t ob = size_t(row) * 2u * D + size_t(half_i) * D;
for (uint i = tid; i < D; i += 256u) {
  const float v = half_i == 0u ? float(h[base + i]) : float(m[base + i]);
  out[ob + i] = static_cast<OutT>(v * inv);
}
