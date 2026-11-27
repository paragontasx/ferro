// norm_split: written for hivengine. The attention-input norms of one visit in one launch:
// out[s][row] = x[row][s'] · inv_rms(x[row][s']) · w[s''] with s' = 0 when the source has one slot (it is broadcast)
// and s'' = 0 when there is one weight. x is [rows][SS][D] (SS = 1 or S), w [NW][D], out [S][rows][D]. One threadgroup
// of 256 per (row, slot); the sum of squares as in msg_in (FP32, thread-strided, simd_sum, 8 partials in order).
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint s = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint D = uint(d);
const uint src = uint(SS) == 1u ? 0u : s;
const uint ws = uint(NW) == 1u ? 0u : s;
threadgroup float partial[8];
const size_t base = (size_t(row) * uint(SS) + src) * D;
float acc = 0.0f;
for (uint i = tid; i < D; i += 256u) {
  const float v = float(x[base + i]);
  acc += v * v;
}
acc = simd_sum(acc);
if (lane == 0u) partial[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
for (uint k = 0; k < 8u; ++k) total += partial[k];
const float inv = metal::precise::rsqrt(total / float(D) + eps);
const size_t ob = (size_t(s) * uint(N) + row) * D;
for (uint i = tid; i < D; i += 256u) {
  out[ob + i] = static_cast<OutT>((float(x[base + i]) * inv) * float(w[size_t(ws) * D + i]));
}
