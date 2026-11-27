// depth_rms_msg4: written for hivengine. Single-pass 4-query depth attention with inline unweighted
// RMS of `part` and 3+1 message split (`out [rows][3][D]`, `out2 [rows][D]`). Reads `stack[0..nb]`
// and `part` ONCE into registers across all 4 queries instead of 8x across 4 threadgroups!
// Every row is independent -> 100% 0-ULP chunk/row invariance.
//
// Templates: K_DIM (multiple of 128, <= 4096), NUM_SGS (= K_DIM / 128)
// Inputs: stack, part, q, nb, rows, scale, rms_eps
// Outputs: out ([rows][3][K_DIM]), out2 ([rows][K_DIM])
// Launch: grid = [rows * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1]
#pragma clang fp contract(off)
constexpr uint D = uint(K_DIM);
constexpr uint NB_SG = uint(NUM_SGS);
const uint row = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint col = sg * 128u + lane * 4u;

const uint NB = uint(nb);
const uint R = uint(rows);
const size_t pbase = size_t(row) * D;
const size_t stride = size_t(R) * D;

const float4 pv = *(const device float4*)(part + pbase + col);
float4 sv0 = float4(0.0f), sv1 = float4(0.0f), sv2 = float4(0.0f), sv3 = float4(0.0f);
if (NB > 0u) sv0 = *(const device float4*)(stack + 0u * stride + pbase + col);
if (NB > 1u) sv1 = *(const device float4*)(stack + 1u * stride + pbase + col);
if (NB > 2u) sv2 = *(const device float4*)(stack + 2u * stride + pbase + col);
if (NB > 3u) sv3 = *(const device float4*)(stack + 3u * stride + pbase + col);

threadgroup float partial_x[32];
threadgroup float partial_s[4][5][32];

const float sx = simd_sum(pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w);
if (lane == 0u) partial_x[sg] = sx;

#pragma unroll
for (uint qi = 0u; qi < 4u; ++qi) {
  const float4 qv = *(const device float4*)(q + size_t(qi) * D + col);
  if (NB > 0u) {
    const float s = simd_sum(sv0.x * qv.x + sv0.y * qv.y + sv0.z * qv.z + sv0.w * qv.w);
    if (lane == 0u) partial_s[qi][0][sg] = s;
  }
  if (NB > 1u) {
    const float s = simd_sum(sv1.x * qv.x + sv1.y * qv.y + sv1.z * qv.z + sv1.w * qv.w);
    if (lane == 0u) partial_s[qi][1][sg] = s;
  }
  if (NB > 2u) {
    const float s = simd_sum(sv2.x * qv.x + sv2.y * qv.y + sv2.z * qv.z + sv2.w * qv.w);
    if (lane == 0u) partial_s[qi][2][sg] = s;
  }
  if (NB > 3u) {
    const float s = simd_sum(sv3.x * qv.x + sv3.y * qv.y + sv3.z * qv.z + sv3.w * qv.w);
    if (lane == 0u) partial_s[qi][3][sg] = s;
  }
  {
    const float s = simd_sum(pv.x * qv.x + pv.y * qv.y + pv.z * qv.z + pv.w * qv.w);
    if (lane == 0u) partial_s[qi][4][sg] = s;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float tx = 0.0f;
for (uint s = 0u; s < NB_SG; ++s) tx += partial_x[s];
const float inv_x = metal::precise::rsqrt(tx / float(D) + rms_eps);

#pragma unroll
for (uint qi = 0u; qi < 4u; ++qi) {
  float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
  float m = -INFINITY;
  if (NB > 0u) {
    float t = 0.0f;
    for (uint s = 0u; s < NB_SG; ++s) t += partial_s[qi][0][s];
    sc0 = t * scale;
    m = max(m, sc0);
  }
  if (NB > 1u) {
    float t = 0.0f;
    for (uint s = 0u; s < NB_SG; ++s) t += partial_s[qi][1][s];
    sc1 = t * scale;
    m = max(m, sc1);
  }
  if (NB > 2u) {
    float t = 0.0f;
    for (uint s = 0u; s < NB_SG; ++s) t += partial_s[qi][2][s];
    sc2 = t * scale;
    m = max(m, sc2);
  }
  if (NB > 3u) {
    float t = 0.0f;
    for (uint s = 0u; s < NB_SG; ++s) t += partial_s[qi][3][s];
    sc3 = t * scale;
    m = max(m, sc3);
  }
  float scp;
  {
    float t = 0.0f;
    for (uint s = 0u; s < NB_SG; ++s) t += partial_s[qi][4][s];
    scp = (t * inv_x) * scale;
    m = max(m, scp);
  }
  float sum = 0.0f;
  if (NB > 0u) { sc0 = metal::precise::exp(sc0 - m); sum += sc0; }
  if (NB > 1u) { sc1 = metal::precise::exp(sc1 - m); sum += sc1; }
  if (NB > 2u) { sc2 = metal::precise::exp(sc2 - m); sum += sc2; }
  if (NB > 3u) { sc3 = metal::precise::exp(sc3 - m); sum += sc3; }
  scp = metal::precise::exp(scp - m);
  sum += scp;

  float4 o = float4(0.0f);
  if (NB > 0u) o += (sc0 / sum) * sv0;
  if (NB > 1u) o += (sc1 / sum) * sv1;
  if (NB > 2u) o += (sc2 / sum) * sv2;
  if (NB > 3u) o += (sc3 / sum) * sv3;
  o += ((scp / sum) * inv_x) * pv;
  if (qi < 3u) {
    *(device float4*)(out + (size_t(row) * 3u + qi) * D + col) = o;
  } else {
    *(device float4*)(out2 + pbase + col) = o;
  }
}
