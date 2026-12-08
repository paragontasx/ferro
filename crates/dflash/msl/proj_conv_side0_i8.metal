// ds_proj_conv_side0_i8: clean-room fused 0-ULP INT8 kernel_projection (`attn_proj` / `mlp_proj`)
// + `conv2tap(side=0)` in ONE dispatch!
// One 128-thread TG (4 simdgroups) per conv group `g`: the 4 simdgroups compute the 4 tap projections
// `delta[r, sg * GROUPS + g]` across TR rows in parallel (2x higher SG parallelism than TO=2, only TR acc regs!),
// write `delta` (needed for side=1 later), stash taps 0 & 1 in 32 bytes of TG memory, and all 128 threads
// immediately compute and write `out[r, g*CONV_GROUP + c] = conv2tap(side=0)` without a barrier or DRAM round-trip.
// Exact 0-ULP match to `ds_matmul_i8_row` followed by `ds_conv2tap(side=0)`.
#pragma clang fp contract(off)
const uint g = threadgroup_position_in_grid.x;
const uint r0 = threadgroup_position_in_grid.y * uint(TR);
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint nr = uint(rows);
if (g >= uint(GROUPS) || r0 >= nr) return;

constexpr uint IN4 = uint(IN) / 4u;
const uint o = sg * uint(GROUPS) + g;
const device char4* w4 = (const device char4*)w;
const device bfloat4* x4 = (const device bfloat4*)x;
const size_t wb = size_t(o) * IN4;

float acc[TR];
#pragma unroll
for (uint r = 0u; r < uint(TR); ++r) {
  acc[r] = 0.0f;
}

if (r0 + uint(TR) <= nr) {
  const device bfloat4* xr0 = x4 + size_t(r0) * IN4;
  for (uint k = lane; k < IN4; k += 32u) {
    const float4 wv = float4(w4[wb + k]);
#pragma unroll
    for (uint r = 0u; r < uint(TR); ++r) {
      const float4 xv = float4(xr0[r * IN4 + k]);
      acc[r] = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc[r]))));
    }
  }
} else {
  for (uint k = lane; k < IN4; k += 32u) {
    const float4 wv = float4(w4[wb + k]);
#pragma unroll
    for (uint r = 0u; r < uint(TR); ++r) {
      const uint rr = min(r0 + r, nr - 1u);
      const float4 xv = float4(x4[size_t(rr) * IN4 + k]);
      acc[r] = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc[r]))));
    }
  }
}

threadgroup bfloat16_t tg_d[2][TR];
const float sc = float(s[o]);
#pragma unroll
for (uint r = 0u; r < uint(TR); ++r) {
  const float sum = simd_sum(acc[r]);
  if (r0 + r < nr && lane == 0u) {
    const bfloat16_t dv = bfloat16_t(sum * sc);
    delta[size_t(r0 + r) * (4u * uint(GROUPS)) + o] = dv;
    if (sg < 2u) {
      tg_d[sg][r] = dv;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint r_cnt = min(uint(TR), nr - r0);
const uint total_e = r_cnt * uint(CONV_GROUP);
for (uint e = tid; e < total_e; e += 128u) {
  const uint rr = e / uint(CONV_GROUP);
  const uint c = e - rr * uint(CONV_GROUP);
  const uint t = r0 + rr;
  const uint ch = g * uint(CONV_GROUP) + c;
  const float c0 = float(bfloat16_t(float(base[ch]) + float(tg_d[0][rr])));
  float o_val = float(bfloat16_t(c0 * float(x[size_t(t) * uint(IN) + ch])));
  const uint t_slot = BATCHED ? (t % uint(slot_rows)) : t;
  if (t_slot >= 1u) {
    const float c1 = float(bfloat16_t(float(base[uint(IN) + ch]) + float(tg_d[1][rr])));
    const float p = float(bfloat16_t(c1 * float(x[size_t(t - 1u) * uint(IN) + ch])));
    o_val = float(bfloat16_t(o_val + p));
  }
  out[size_t(t) * uint(IN) + ch] = bfloat16_t(o_val);
}
