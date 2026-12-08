// ds_gate_up_silu_i8_row: clean-room fused full-occupancy SIMD gate + up + exact ds_silu_mul
// for per-row symmetric INT8 DFlash2 MLP.
// Each simdgroup computes TO output channels (TO = 1 or 2) across TR rows in ONE pass over `x`,
// eliminating intermediate `g`/`u` DRAM traffic and the separate `ds_silu_mul` dispatch/barrier.
// Exact 0-ULP bit-for-bit match to 2x ds_matmul_i8_row + ds_silu_mul.
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x >> 5u) * uint(TO);
const uint r0 = thread_position_in_grid.y * uint(TR);
const uint nr = uint(rows);
if (o0 >= uint(OUT)) return;

constexpr uint IN4 = uint(IN) / 4u;
const device char4* wg4 = (const device char4*)wg;
const device char4* wu4 = (const device char4*)wu;
const device bfloat4* x4 = (const device bfloat4*)x;

if constexpr (TO == 1) {
  const size_t wb = size_t(o0) * IN4;
  float g0[TR], u0[TR];
#pragma unroll
  for (uint r = 0u; r < uint(TR); ++r) {
    g0[r] = 0.0f;
    u0[r] = 0.0f;
  }

  if (r0 + uint(TR) <= nr) {
    const device bfloat4* xr0 = x4 + size_t(r0) * IN4;
    for (uint k = lane; k < IN4; k += 32u) {
      const float4 wvg = float4(wg4[wb + k]);
      const float4 wvu = float4(wu4[wb + k]);
#pragma unroll
      for (uint r = 0u; r < uint(TR); ++r) {
        const float4 xv = float4(xr0[r * IN4 + k]);
        g0[r] = fma(xv.x, wvg.x, fma(xv.y, wvg.y, fma(xv.z, wvg.z, fma(xv.w, wvg.w, g0[r]))));
        u0[r] = fma(xv.x, wvu.x, fma(xv.y, wvu.y, fma(xv.z, wvu.z, fma(xv.w, wvu.w, u0[r]))));
      }
    }
  } else {
    for (uint k = lane; k < IN4; k += 32u) {
      const float4 wvg = float4(wg4[wb + k]);
      const float4 wvu = float4(wu4[wb + k]);
#pragma unroll
      for (uint r = 0u; r < uint(TR); ++r) {
        const uint rr = min(r0 + r, nr - 1u);
        const float4 xv = float4(x4[size_t(rr) * IN4 + k]);
        g0[r] = fma(xv.x, wvg.x, fma(xv.y, wvg.y, fma(xv.z, wvg.z, fma(xv.w, wvg.w, g0[r]))));
        u0[r] = fma(xv.x, wvu.x, fma(xv.y, wvu.y, fma(xv.z, wvu.z, fma(xv.w, wvu.w, u0[r]))));
      }
    }
  }

  const float sc_g = float(sg[o0]);
  const float sc_u = float(su[o0]);
#pragma unroll
  for (uint r = 0u; r < uint(TR); ++r) {
    const float sg0 = simd_sum(g0[r]);
    const float su0 = simd_sum(u0[r]);
    if (r0 + r < nr && lane == 0u) {
      const bfloat16_t g_bf = bfloat16_t(sg0 * sc_g);
      const bfloat16_t u_bf = bfloat16_t(su0 * sc_u);
      const float silu_g = float(bfloat16_t(float(g_bf) * float(table[as_type<ushort>(g_bf)])));
      out[size_t(r0 + r) * uint(OUT) + o0] = bfloat16_t(silu_g * float(u_bf));
    }
  }
} else {
  const uint oi0 = o0;
  const uint oi1 = min(o0 + 1u, uint(OUT) - 1u);
  const size_t wb0 = size_t(oi0) * IN4;
  const size_t wb1 = size_t(oi1) * IN4;

  float g0[TR], g1[TR], u0[TR], u1[TR];
#pragma unroll
  for (uint r = 0u; r < uint(TR); ++r) {
    g0[r] = 0.0f;
    g1[r] = 0.0f;
    u0[r] = 0.0f;
    u1[r] = 0.0f;
  }

  if (r0 + uint(TR) <= nr) {
    const device bfloat4* xr0 = x4 + size_t(r0) * IN4;
    for (uint k = lane; k < IN4; k += 32u) {
      const float4 wvg0 = float4(wg4[wb0 + k]);
      const float4 wvg1 = float4(wg4[wb1 + k]);
      const float4 wvu0 = float4(wu4[wb0 + k]);
      const float4 wvu1 = float4(wu4[wb1 + k]);
#pragma unroll
      for (uint r = 0u; r < uint(TR); ++r) {
        const float4 xv = float4(xr0[r * IN4 + k]);
        g0[r] = fma(xv.x, wvg0.x, fma(xv.y, wvg0.y, fma(xv.z, wvg0.z, fma(xv.w, wvg0.w, g0[r]))));
        g1[r] = fma(xv.x, wvg1.x, fma(xv.y, wvg1.y, fma(xv.z, wvg1.z, fma(xv.w, wvg1.w, g1[r]))));
        u0[r] = fma(xv.x, wvu0.x, fma(xv.y, wvu0.y, fma(xv.z, wvu0.z, fma(xv.w, wvu0.w, u0[r]))));
        u1[r] = fma(xv.x, wvu1.x, fma(xv.y, wvu1.y, fma(xv.z, wvu1.z, fma(xv.w, wvu1.w, u1[r]))));
      }
    }
  } else {
    for (uint k = lane; k < IN4; k += 32u) {
      const float4 wvg0 = float4(wg4[wb0 + k]);
      const float4 wvg1 = float4(wg4[wb1 + k]);
      const float4 wvu0 = float4(wu4[wb0 + k]);
      const float4 wvu1 = float4(wu4[wb1 + k]);
#pragma unroll
      for (uint r = 0u; r < uint(TR); ++r) {
        const uint rr = min(r0 + r, nr - 1u);
        const float4 xv = float4(x4[size_t(rr) * IN4 + k]);
        g0[r] = fma(xv.x, wvg0.x, fma(xv.y, wvg0.y, fma(xv.z, wvg0.z, fma(xv.w, wvg0.w, g0[r]))));
        g1[r] = fma(xv.x, wvg1.x, fma(xv.y, wvg1.y, fma(xv.z, wvg1.z, fma(xv.w, wvg1.w, g1[r]))));
        u0[r] = fma(xv.x, wvu0.x, fma(xv.y, wvu0.y, fma(xv.z, wvu0.z, fma(xv.w, wvu0.w, u0[r]))));
        u1[r] = fma(xv.x, wvu1.x, fma(xv.y, wvu1.y, fma(xv.z, wvu1.z, fma(xv.w, wvu1.w, u1[r]))));
      }
    }
  }

  const float sc_g0 = float(sg[oi0]);
  const float sc_g1 = float(sg[oi1]);
  const float sc_u0 = float(su[oi0]);
  const float sc_u1 = float(su[oi1]);
#pragma unroll
  for (uint r = 0u; r < uint(TR); ++r) {
    const float sg0 = simd_sum(g0[r]);
    const float sg1 = simd_sum(g1[r]);
    const float su0 = simd_sum(u0[r]);
    const float su1 = simd_sum(u1[r]);
    if (r0 + r < nr && lane < 2u && o0 + lane < uint(OUT)) {
      const bfloat16_t g_bf = bfloat16_t((lane == 0u) ? (sg0 * sc_g0) : (sg1 * sc_g1));
      const bfloat16_t u_bf = bfloat16_t((lane == 0u) ? (su0 * sc_u0) : (su1 * sc_u1));
      const float silu_g = float(bfloat16_t(float(g_bf) * float(table[as_type<ushort>(g_bf)])));
      out[size_t(r0 + r) * uint(OUT) + o0 + lane] = bfloat16_t(silu_g * float(u_bf));
    }
  }
}
