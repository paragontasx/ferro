// msg_gate_down: written for hivengine. Fuses unweighted RMS norm of h and m with the grouped
// down projection `dd[row][slot][r] = dot(rms(h), w_h[slot][r]) + dot(rms(m), w_m[slot][r])` in one single pass over
// h, m, and w (zero intermediate concat buffer, zero threadgroup barriers). Compile-time `TR` (1 or 4) unrolls all
// accumulators strictly into registers (zero stack spills) while reusing weights across up to 4 rows with 100% bit-exact
// row invariance.
#pragma clang fp contract(off)
const uint rk0 = threadgroup_position_in_grid.x * uint(SGS);
const uint r0 = threadgroup_position_in_grid.y * uint(TR);
const uint slot = threadgroup_position_in_grid.z;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const uint rk = rk0 + sg;
const uint R = uint(rows);
const uint S = uint(slots);
const uint D = uint(d);
const uint RK = uint(rank);
if (rk >= RK || r0 >= R) return;

const size_t w_base = (size_t(slot) * RK + rk) * (2u * D);
float sum_h2[TR];
float sum_m2[TR];
float acc_h[TR];
float acc_m[TR];
size_t x_off[TR];
#pragma unroll
for (uint ri = 0u; ri < uint(TR); ++ri) {
  sum_h2[ri] = 0.0f;
  sum_m2[ri] = 0.0f;
  acc_h[ri] = 0.0f;
  acc_m[ri] = 0.0f;
  const uint rr = min(r0 + ri, R - 1u);
  x_off[ri] = (size_t(rr) * S + slot) * D;
}

if ((D & 3u) == 0u) {
  for (uint i = lane * 4u; i < D; i += 128u) {
    const vec<WT, 4> wh_raw = *(const device vec<WT, 4>*)(w + w_base + i);
    const vec<WT, 4> wm_raw = *(const device vec<WT, 4>*)(w + w_base + D + i);
    const float4 wh = float4(float(wh_raw.x), float(wh_raw.y), float(wh_raw.z), float(wh_raw.w));
    const float4 wm = float4(float(wm_raw.x), float(wm_raw.y), float(wm_raw.z), float(wm_raw.w));
    #pragma unroll
    for (uint ri = 0u; ri < uint(TR); ++ri) {
      const float4 hv = *(const device float4*)(h + x_off[ri] + i);
      const float4 mv = *(const device float4*)(m + x_off[ri] + i);
      sum_h2[ri] += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
      sum_m2[ri] += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
      acc_h[ri] += hv.x * wh.x + hv.y * wh.y + hv.z * wh.z + hv.w * wh.w;
      acc_m[ri] += mv.x * wm.x + mv.y * wm.y + mv.z * wm.z + mv.w * wm.w;
    }
  }
} else {
  for (uint i = lane; i < D; i += 32u) {
    const float wh = float(w[w_base + i]);
    const float wm = float(w[w_base + D + i]);
    #pragma unroll
    for (uint ri = 0u; ri < uint(TR); ++ri) {
      const float hv = float(h[x_off[ri] + i]);
      const float mv = float(m[x_off[ri] + i]);
      sum_h2[ri] += hv * hv;
      sum_m2[ri] += mv * mv;
      acc_h[ri] += hv * wh;
      acc_m[ri] += mv * wm;
    }
  }
}

const float inv_d = 1.0f / float(D);
#pragma unroll
for (uint ri = 0u; ri < uint(TR); ++ri) {
  const float sh = simd_sum(sum_h2[ri]);
  const float sm = simd_sum(sum_m2[ri]);
  const float ah = simd_sum(acc_h[ri]);
  const float am = simd_sum(acc_m[ri]);
  if (lane == 0u && (r0 + ri) < R) {
    const float inv_h = metal::precise::rsqrt(sh * inv_d + eps);
    const float inv_m = metal::precise::rsqrt(sm * inv_d + eps);
    dd[(size_t(r0 + ri) * S + slot) * RK + rk] = ah * inv_h + am * inv_m;
  }
}
