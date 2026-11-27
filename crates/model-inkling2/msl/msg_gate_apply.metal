// msg_gate_apply: written for hivengine. Fuses forget matmul, gain matmul, and
// `out = (1 - tanh(f)) * h + tanh(g) * m` into one dispatch (zero intermediate forget/gain buffers). Compile-time `TR`
// (1 or 4) unrolls all accumulators strictly into registers (zero stack spills) while reading forget/gain weights once
// across up to 4 rows with 100% bit-exact row invariance.
#pragma clang fp contract(off)
const uint c = threadgroup_position_in_grid.x * 64u + thread_position_in_threadgroup.x;
const uint r0 = threadgroup_position_in_grid.y * uint(TR);
const uint slot = threadgroup_position_in_grid.z;
const uint tid = thread_position_in_threadgroup.x;

const uint R = uint(rows);
const uint S = uint(slots);
const uint D = uint(d);
const uint RK = uint(rank);
if (r0 >= R) return;
const uint r_cnt = min(uint(TR), R - r0);

threadgroup float s_dd[4u * 128u];
for (uint idx = tid; idx < r_cnt * RK; idx += 64u) {
  const uint ri = idx / RK;
  const uint k = idx - ri * RK;
  s_dd[ri * 128u + k] = dd[(size_t(r0 + ri) * S + slot) * RK + k];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (c >= D) return;
const size_t w_base = (size_t(slot) * D + c) * RK;
float fo[TR];
float gn[TR];
#pragma unroll
for (uint ri = 0u; ri < uint(TR); ++ri) {
  fo[ri] = 0.0f;
  gn[ri] = 0.0f;
}

if ((RK & 3u) == 0u) {
  for (uint k = 0u; k < RK; k += 4u) {
    const vec<WT, 4> wf_raw = *(const device vec<WT, 4>*)(wf + w_base + k);
    const vec<WT, 4> wg_raw = *(const device vec<WT, 4>*)(wg + w_base + k);
    const float4 wfv = float4(float(wf_raw.x), float(wf_raw.y), float(wf_raw.z), float(wf_raw.w));
    const float4 wgv = float4(float(wg_raw.x), float(wg_raw.y), float(wg_raw.z), float(wg_raw.w));
    #pragma unroll
    for (uint ri = 0u; ri < uint(TR); ++ri) {
      const float4 dv = *(const threadgroup float4*)(s_dd + ri * 128u + k);
      fo[ri] += wfv.x * dv.x + wfv.y * dv.y + wfv.z * dv.z + wfv.w * dv.w;
      gn[ri] += wgv.x * dv.x + wgv.y * dv.y + wgv.z * dv.z + wgv.w * dv.w;
    }
  }
} else {
  for (uint k = 0u; k < RK; ++k) {
    const float wfv = float(wf[w_base + k]);
    const float wgv = float(wg[w_base + k]);
    #pragma unroll
    for (uint ri = 0u; ri < uint(TR); ++ri) {
      const float dv = s_dd[ri * 128u + k];
      fo[ri] += wfv * dv;
      gn[ri] += wgv * dv;
    }
  }
}

#pragma unroll
for (uint ri = 0u; ri < uint(TR); ++ri) {
  if (r0 + ri < R) {
    const size_t x_idx = (size_t(r0 + ri) * S + slot) * D + c;
    const float tf = metal::precise::tanh(fo[ri]);
    const float tg = metal::precise::tanh(gn[ri]);
    out[x_idx] = (1.0f - tf) * float(h[x_idx]) + tg * float(m[x_idx]);
  }
}
