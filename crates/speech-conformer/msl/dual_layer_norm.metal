// dual_layer_norm: written for speech-conformer.
// Fused consecutive LayerNorms:
//   out1 = LayerNorm(x, w1, b1, eps)   (F32 residual stream for next layer)
//   out2 = LayerNorm(out1, w2, b2, eps) (Out2T input for next layer's FFN1)
// One threadgroup of 256 per row. Caches up to 4 elements/thread (d <= 1024) in registers.
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
threadgroup float partial[8];
const size_t base = size_t(row) * uint(d);

// Cache first 4 strided elements (covers d <= 1024 with zero extra global loads).
float reg[4];
float acc = 0.0f;
uint idx_r = 0u;
for (uint i = tid; i < uint(d); i += 256u) {
  const float v = float(x[base + i]);
  if (idx_r < 4u) reg[idx_r] = v;
  idx_r++;
  acc += v;
}
acc = simd_sum(acc);
if (lane == 0u) partial[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
for (uint s = 0u; s < 8u; ++s) total += partial[s];
const float mean1 = total / float(uint(d));
threadgroup_barrier(mem_flags::mem_threadgroup);

float sq1 = 0.0f;
idx_r = 0u;
for (uint i = tid; i < uint(d); i += 256u) {
  const float v = (idx_r < 4u) ? reg[idx_r] : float(x[base + i]);
  idx_r++;
  const float c = v - mean1;
  sq1 += c * c;
}
sq1 = simd_sum(sq1);
if (lane == 0u) partial[sg] = sq1;
threadgroup_barrier(mem_flags::mem_threadgroup);
float var1 = 0.0f;
for (uint s = 0u; s < 8u; ++s) var1 += partial[s];
const float inv1 = metal::precise::rsqrt(var1 / float(uint(d)) + eps);
threadgroup_barrier(mem_flags::mem_threadgroup);

// Apply norm1 -> store out1, cache y in reg[0..4], and accumulate sum for norm2.
float sum2 = 0.0f;
idx_r = 0u;
for (uint i = tid; i < uint(d); i += 256u) {
  const float v = (idx_r < 4u) ? reg[idx_r] : float(x[base + i]);
  const float y = (v - mean1) * inv1 * float(w1[i]) + float(b1[i]);
  out1[base + i] = y;
  if (idx_r < 4u) reg[idx_r] = y;
  idx_r++;
  sum2 += y;
}
sum2 = simd_sum(sum2);
if (lane == 0u) partial[sg] = sum2;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total2 = 0.0f;
for (uint s = 0u; s < 8u; ++s) total2 += partial[s];
const float mean2 = total2 / float(uint(d));
threadgroup_barrier(mem_flags::mem_threadgroup);

float sq2 = 0.0f;
idx_r = 0u;
for (uint i = tid; i < uint(d); i += 256u) {
  const float y = (idx_r < 4u) ? reg[idx_r] : out1[base + i];
  idx_r++;
  const float c = y - mean2;
  sq2 += c * c;
}
sq2 = simd_sum(sq2);
if (lane == 0u) partial[sg] = sq2;
threadgroup_barrier(mem_flags::mem_threadgroup);
float var2 = 0.0f;
for (uint s = 0u; s < 8u; ++s) var2 += partial[s];
const float inv2 = metal::precise::rsqrt(var2 / float(uint(d)) + eps);

idx_r = 0u;
for (uint i = tid; i < uint(d); i += 256u) {
  const float y = (idx_r < 4u) ? reg[idx_r] : out1[base + i];
  idx_r++;
  const Out2T c = static_cast<Out2T>((y - mean2) * inv2);
  const Out2T p = static_cast<Out2T>(float(w2[i]) * float(c));
  out2[base + i] = static_cast<Out2T>(float(p) + float(b2[i]));
}
