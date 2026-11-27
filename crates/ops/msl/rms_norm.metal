// rms_norm: written for hivengine. One threadgroup of 256 per row:
// FP32 sum of squares (thread-strided, simd_sum, then the 8 simdgroup partials in order);
// inv = precise::rsqrt(sum / d + eps); with a weight out = OutT(f32(w) * f32(OutT(x * inv))) (two roundings), without
// out = OutT(x * inv).
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
threadgroup float partial[8];
const size_t base = size_t(row) * uint(d);
float acc = 0.0f;
for (uint i = tid; i < uint(d); i += 256u) {
  const float v = float(x[base + i]);
  acc += v * v;
}
acc = simd_sum(acc);
if (lane == 0u) partial[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
for (uint s = 0; s < 8u; ++s) total += partial[s];
const float inv = metal::precise::rsqrt(total / float(uint(d)) + eps);
for (uint i = tid; i < uint(d); i += 256u) {
  const float n = float(x[base + i]) * inv;
  if (HAS_W) {
    out[base + i] = static_cast<OutT>(float(w[i]) * float(static_cast<OutT>(n)));
  } else {
    out[base + i] = static_cast<OutT>(n);
  }
}
