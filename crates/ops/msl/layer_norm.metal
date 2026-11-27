// layer_norm: written for hivengine. One threadgroup of 256 per
// row: FP32 mean, then the biased variance of (x - mean); n = precise::rsqrt(var + eps);
// out = OutT(f32(OutT(f32(w) * f32(OutT((x - mean) * n)))) + f32(b)): three roundings.
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
threadgroup float partial[8];
const size_t base = size_t(row) * uint(d);
float acc = 0.0f;
for (uint i = tid; i < uint(d); i += 256u) acc += float(x[base + i]);
acc = simd_sum(acc);
if (lane == 0u) partial[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
for (uint s = 0; s < 8u; ++s) total += partial[s];
const float mean = total / float(uint(d));
threadgroup_barrier(mem_flags::mem_threadgroup);
float sq = 0.0f;
for (uint i = tid; i < uint(d); i += 256u) {
  const float c = float(x[base + i]) - mean;
  sq += c * c;
}
sq = simd_sum(sq);
if (lane == 0u) partial[sg] = sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
float var = 0.0f;
for (uint s = 0; s < 8u; ++s) var += partial[s];
const float n = metal::precise::rsqrt(var / float(uint(d)) + eps);
for (uint i = tid; i < uint(d); i += 256u) {
  const OutT c = static_cast<OutT>((float(x[base + i]) - mean) * n);
  const OutT p = static_cast<OutT>(float(w[i]) * float(c));
  out[base + i] = static_cast<OutT>(float(p) + float(b[i]));
}
