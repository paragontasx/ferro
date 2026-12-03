// add_rms_norm: clean-room RMSNorm with optional fused residual add (direct multiply w).
// When HAS_RESIDUAL is true:  sum_out[r, i] = SumT(x[r, i] + res[r, i]); norm_out = OutT(rms(sum) * w).
// When HAS_RESIDUAL is false: norm_out = OutT(rms(x) * w) (sum_out is unused).
// Launch: grid = [rows * 256, 1, 1], group = [256, 1, 1].
// Templates: HAS_RESIDUAL (bool), OutT, SumT.

const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const uint u_d = uint(d);
const size_t base = size_t(row) * size_t(u_d);

threadgroup float partial[8];

float ss = 0.0f;
for (uint i = tid; i < u_d; i += 256u) {
  float v = float(x[base + i]);
  if (HAS_RESIDUAL) {
    const SumT s = static_cast<SumT>(v + float(res[base + i]));
    sum_out[base + i] = s;
    v = float(s);
  }
  ss += v * v;
}
ss = simd_sum(ss);
if (lane == 0u) partial[sg] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);

float total = 0.0f;
for (uint s = 0u; s < 8u; ++s) total += partial[s];
const float inv = metal::precise::rsqrt(total / float(u_d) + eps);

for (uint i = tid; i < u_d; i += 256u) {
  float v = float(x[base + i]);
  if (HAS_RESIDUAL) {
    v = float(static_cast<SumT>(v + float(res[base + i])));
  }
  norm_out[base + i] = static_cast<OutT>(v * inv * float(w[i]));
}
