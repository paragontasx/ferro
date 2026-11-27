// depth_attn: written for hivengine. One threadgroup of 256 per (row, query): over the
// stacked rows `stack[0..nb][row] ++ [partial[row]]` (nb <= 4), score_i = sum_d(row_i[d] * q[d]) * scale in FP32
// (thread-strided, simd_sum, then the 8 simdgroup partials in order), softmax over the nb + 1 scores (max subtracted,
// precise::exp, sum in row order), out[d] = sum_i w_i * row_i[d] in row order, one rounding to OutT.
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint qi = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint D = uint(d);
const uint NB = uint(nb);
const uint R = uint(rows);
threadgroup float partial_s[5][8];
float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
const size_t qbase = size_t(qi) * D;
for (uint i = tid; i < D; i += 256u) {
  const float qv = float(q[qbase + i]);
  for (uint b = 0; b < NB; ++b) {
    acc[b] += float(stack[(size_t(b) * R + row) * D + i]) * qv;
  }
  acc[NB] += float(part[size_t(row) * D + i]) * qv;
}
for (uint b = 0; b <= NB; ++b) {
  const float s = simd_sum(acc[b]);
  if (lane == 0u) partial_s[b][sg] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float sc[5];
float m = -INFINITY;
for (uint b = 0; b <= NB; ++b) {
  float t = 0.0f;
  for (uint s = 0; s < 8u; ++s) t += partial_s[b][s];
  sc[b] = t * scale;
  m = max(m, sc[b]);
}
float sum = 0.0f;
for (uint b = 0; b <= NB; ++b) {
  sc[b] = metal::precise::exp(sc[b] - m);
  sum += sc[b];
}
for (uint b = 0; b <= NB; ++b) sc[b] = sc[b] / sum;
const size_t obase = (size_t(row) * uint(nq) + qi) * D;
for (uint i = tid; i < D; i += 256u) {
  float o = 0.0f;
  for (uint b = 0; b < NB; ++b) o += sc[b] * float(stack[(size_t(b) * R + row) * D + i]);
  o += sc[NB] * float(part[size_t(row) * D + i]);
  out[obase + i] = static_cast<OutT>(o);
}
