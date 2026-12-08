// ds_kvq_i8_row: clean-room fused full-occupancy K + V + Q INT8 GEMM in ONE dispatch.
// Saturates all GPU cores (e.g., 1280 SGs = 32 SGs/core on M5 Max for Qwen4 DFlash2) on L1-hot `x`,
// supporting `q_rows <= rows` on the final layer. Exact 0-ULP match to 3x ds_matmul_i8_row.
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint sg_id = thread_position_in_grid.x >> 5u;
const uint r0 = thread_position_in_grid.y * uint(TR);

constexpr uint IN4 = uint(IN) / 4u;
constexpr uint K_TILES = (uint(KVW) + uint(TO) - 1u) / uint(TO);
constexpr uint Q_TILES = (uint(QW) + uint(TO) - 1u) / uint(TO);
if (sg_id >= 2u * K_TILES + Q_TILES) return;

const device char4* w4;
const device half* s;
device bfloat16_t* y;
uint out_dim;
uint o0;
uint nr;
if (sg_id < K_TILES) {
  w4 = (const device char4*)wk;
  s = sk;
  y = yk;
  out_dim = uint(KVW);
  o0 = sg_id * uint(TO);
  nr = uint(rows);
} else if (sg_id < 2u * K_TILES) {
  w4 = (const device char4*)wv;
  s = sv;
  y = yv;
  out_dim = uint(KVW);
  o0 = (sg_id - K_TILES) * uint(TO);
  nr = uint(rows);
} else {
  w4 = (const device char4*)wq;
  s = sq;
  y = yq;
  out_dim = uint(QW);
  o0 = (sg_id - 2u * K_TILES) * uint(TO);
  nr = uint(q_rows);
}
if (r0 >= nr) return;

const device bfloat4* x4 = (const device bfloat4*)x;
const uint oi0 = o0;
const uint oi1 = min(o0 + 1u, out_dim - 1u);
const size_t wb0 = size_t(oi0) * IN4;
const size_t wb1 = size_t(oi1) * IN4;

float acc0[TR], acc1[TR];
#pragma unroll
for (uint r = 0u; r < uint(TR); ++r) {
  acc0[r] = 0.0f;
  acc1[r] = 0.0f;
}

if (r0 + uint(TR) <= nr) {
  const device bfloat4* xr0 = x4 + size_t(r0) * IN4;
  for (uint k = lane; k < IN4; k += 32u) {
    const float4 wv0 = float4(w4[wb0 + k]);
    const float4 wv1 = float4(w4[wb1 + k]);
#pragma unroll
    for (uint r = 0u; r < uint(TR); ++r) {
      const float4 xv = float4(xr0[r * IN4 + k]);
      acc0[r] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[r]))));
      acc1[r] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[r]))));
    }
  }
} else {
  for (uint k = lane; k < IN4; k += 32u) {
    const float4 wv0 = float4(w4[wb0 + k]);
    const float4 wv1 = float4(w4[wb1 + k]);
#pragma unroll
    for (uint r = 0u; r < uint(TR); ++r) {
      const uint rr = min(r0 + r, nr - 1u);
      const float4 xv = float4(x4[size_t(rr) * IN4 + k]);
      acc0[r] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[r]))));
      acc1[r] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[r]))));
    }
  }
}

const float sc0 = float(s[oi0]);
const float sc1 = float(s[oi1]);
#pragma unroll
for (uint r = 0u; r < uint(TR); ++r) {
  const float s0 = simd_sum(acc0[r]);
  const float s1 = simd_sum(acc1[r]);
  if (r0 + r < nr) {
    const size_t yb = size_t(r0 + r) * out_dim + o0;
    if (lane == 0u) y[yb + 0u] = bfloat16_t(s0 * sc0);
    if (lane == 1u && o0 + 1u < out_dim) y[yb + 1u] = bfloat16_t(s1 * sc1);
  }
}
