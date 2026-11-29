// Coalesced RK=64 message-gate apply: 8 lanes per output channel (`128 B` contiguous WF/WG bursts),
// 4 channels per simdgroup, 4 simdgroups (16 channels) per 128-thread TG. Zero barriers when TR==1;
// strict 0-ULP row invariance across TR=1 and TR=4 (identical sub_lane 8-way reduction order).
#pragma clang fp contract(off)
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_index_in_threadgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint c = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint r0 = threadgroup_position_in_grid.y * uint(TR);
const uint slot = threadgroup_position_in_grid.z;

const uint R = uint(rows);
const uint S = uint(slots);
const uint D = uint(d);
if (r0 >= R) return;
const uint r_cnt = min(uint(TR), R - r0);

float4 d0[TR];
float4 d1[TR];
if constexpr (TR == 1) {
  const device float* dd_p = dd + (size_t(r0) * S + slot) * 64u + sub_lane * 8u;
  d0[0] = *(const device float4*)(dd_p);
  d1[0] = *(const device float4*)(dd_p + 4u);
} else {
  threadgroup float4 s_dd[4u * 16u];
  for (uint idx = tid; idx < r_cnt * 16u; idx += 128u) {
    const uint ri = idx >> 4;
    const uint k4 = idx & 15u;
    s_dd[idx] = *(const device float4*)(dd + (size_t(r0 + ri) * S + slot) * 64u + k4 * 4u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint b0 = sub_lane * 2u;
  #pragma unroll
  for (uint ri = 0u; ri < uint(TR); ++ri) {
    d0[ri] = (ri < r_cnt) ? s_dd[ri * 16u + b0] : float4(0.0f);
    d1[ri] = (ri < r_cnt) ? s_dd[ri * 16u + b0 + 1u] : float4(0.0f);
  }
}

if (c >= D) return;
const size_t w_base = (size_t(slot) * D + c) * 64u + sub_lane * 8u;
const float4 wf0 = float4(*(const device vec<WT, 4>*)(wf + w_base));
const float4 wf1 = float4(*(const device vec<WT, 4>*)(wf + w_base + 4u));
const float4 wg0 = float4(*(const device vec<WT, 4>*)(wg + w_base));
const float4 wg1 = float4(*(const device vec<WT, 4>*)(wg + w_base + 4u));

#pragma unroll
for (uint ri = 0u; ri < uint(TR); ++ri) {
  float fo = wf0.x * d0[ri].x + wf0.y * d0[ri].y + wf0.z * d0[ri].z + wf0.w * d0[ri].w +
             wf1.x * d1[ri].x + wf1.y * d1[ri].y + wf1.z * d1[ri].z + wf1.w * d1[ri].w;
  float gn = wg0.x * d0[ri].x + wg0.y * d0[ri].y + wg0.z * d0[ri].z + wg0.w * d0[ri].w +
             wg1.x * d1[ri].x + wg1.y * d1[ri].y + wg1.z * d1[ri].z + wg1.w * d1[ri].w;
  fo += simd_shuffle_xor(fo, 1u);
  gn += simd_shuffle_xor(gn, 1u);
  fo += simd_shuffle_xor(fo, 2u);
  gn += simd_shuffle_xor(gn, 2u);
  fo += simd_shuffle_xor(fo, 4u);
  gn += simd_shuffle_xor(gn, 4u);
  if (sub_lane == 0u && (r0 + ri) < R) {
    const size_t x_idx = (size_t(r0 + ri) * S + slot) * D + c;
    const float tf = metal::precise::tanh(fo);
    const float tg = metal::precise::tanh(gn);
    out[x_idx] = (1.0f - tf) * float(h[x_idx]) + tg * float(m[x_idx]);
  }
}
