// depth_rms_hfull: written for hivengine (hrnax-fuse). Fuses unweighted RMS of `part`,
// optional boundary `stack_dst` write, depth attention (`NQ = 1` or `3`), weighted output
// RMSNorm (`out [NQ][rows][K_DIM]`), AND HR-NAX full-row rotation (`x_rot [NQ][rows][K_DIM]`,
// `c_out [NQ][rows]`) into ONE single dispatch using `NUM_SGS = K_DIM / 128` simdgroups
// (1 float4 per thread, zero local-array spills, single-read `stack` in registers, 0-ULP row invariance).
//
// Templates: K_DIM (multiple of 128, <= 4096), NUM_SGS (= K_DIM / 128), NQ (1 or 3),
// WRITE_STACK (bool), NWT (float/bfloat16_t/float16_t)
// Inputs: stack, part, q, norm_w, su0, su1, su2, nb, rows, nw, scale, rms_eps, norm_eps
// Outputs: out (F32, [NQ][rows][K_DIM]), x_rot (F16, [NQ][rows][K_DIM]),
// c_out (F32, [NQ][rows]), stack_dst (F32, [rows][K_DIM] or dummy)
// Launch: grid = [rows * NUM_SGS * 32, NQ, 1], group = [NUM_SGS * 32, 1, 1]
#pragma clang fp contract(off)
constexpr uint D = uint(K_DIM);
constexpr uint NB_SG = uint(NUM_SGS);
const uint row = threadgroup_position_in_grid.x;
const uint qi = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint col = sg * 128u + lane * 4u;

const uint NB = uint(nb);
const uint R = uint(rows);
const uint NW_U = uint(nw);

threadgroup float tg[K_DIM];
threadgroup float partial_s[6][32];
threadgroup float partial_o[32];

const size_t qbase = size_t(qi) * D;
const size_t pbase = size_t(row) * D;
const size_t stride_elems = size_t(R) * D;
const device float* st_row = stack + pbase + col;
const float4 qv = *(const device float4*)(q + qbase + col);
const float4 pv = *(const device float4*)(part + pbase + col);

float4 sv0 = float4(0.0f), sv1 = float4(0.0f), sv2 = float4(0.0f), sv3 = float4(0.0f);
float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
if (NB > 0u) {
  sv0 = *(const device float4*)(st_row + 0u * stride_elems);
  a0 = sv0.x * qv.x + sv0.y * qv.y + sv0.z * qv.z + sv0.w * qv.w;
}
if (NB > 1u) {
  sv1 = *(const device float4*)(st_row + 1u * stride_elems);
  a1 = sv1.x * qv.x + sv1.y * qv.y + sv1.z * qv.z + sv1.w * qv.w;
}
if (NB > 2u) {
  sv2 = *(const device float4*)(st_row + 2u * stride_elems);
  a2 = sv2.x * qv.x + sv2.y * qv.y + sv2.z * qv.z + sv2.w * qv.w;
}
if (NB > 3u) {
  sv3 = *(const device float4*)(st_row + 3u * stride_elems);
  a3 = sv3.x * qv.x + sv3.y * qv.y + sv3.z * qv.z + sv3.w * qv.w;
}
const float ap = pv.x * qv.x + pv.y * qv.y + pv.z * qv.z + pv.w * qv.w;
const float sum_x2 = pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;

if (NB > 0u) { const float s = simd_sum(a0); if (lane == 0u) partial_s[0][sg] = s; }
if (NB > 1u) { const float s = simd_sum(a1); if (lane == 0u) partial_s[1][sg] = s; }
if (NB > 2u) { const float s = simd_sum(a2); if (lane == 0u) partial_s[2][sg] = s; }
if (NB > 3u) { const float s = simd_sum(a3); if (lane == 0u) partial_s[3][sg] = s; }
{ const float s = simd_sum(ap); if (lane == 0u) partial_s[4][sg] = s; }
{ const float s = simd_sum(sum_x2); if (lane == 0u) partial_s[5][sg] = s; }
threadgroup_barrier(mem_flags::mem_threadgroup);

float tx = 0.0f;
for (uint s = 0u; s < NB_SG; ++s) tx += partial_s[5][s];
const float inv_x = metal::precise::rsqrt(tx / float(D) + rms_eps);

float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
float m = -INFINITY;
if (NB > 0u) { float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[0][s]; sc0 = t * scale; m = max(m, sc0); }
if (NB > 1u) { float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[1][s]; sc1 = t * scale; m = max(m, sc1); }
if (NB > 2u) { float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[2][s]; sc2 = t * scale; m = max(m, sc2); }
if (NB > 3u) { float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[3][s]; sc3 = t * scale; m = max(m, sc3); }
float scp;
{ float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[4][s]; scp = (t * inv_x) * scale; m = max(m, scp); }

float sum = 0.0f;
if (NB > 0u) { sc0 = metal::precise::exp(sc0 - m); sum += sc0; }
if (NB > 1u) { sc1 = metal::precise::exp(sc1 - m); sum += sc1; }
if (NB > 2u) { sc2 = metal::precise::exp(sc2 - m); sum += sc2; }
if (NB > 3u) { sc3 = metal::precise::exp(sc3 - m); sum += sc3; }
scp = metal::precise::exp(scp - m); sum += scp;

if (NB > 0u) sc0 = sc0 / sum;
if (NB > 1u) sc1 = sc1 / sum;
if (NB > 2u) sc2 = sc2 / sum;
if (NB > 3u) sc3 = sc3 / sum;
const float w_part = (scp / sum) * inv_x;

if (WRITE_STACK && qi == 0u) {
  *(device float4*)(stack_dst + pbase + col) = pv * inv_x;
}

float4 o = float4(0.0f);
if (NB > 0u) o += sc0 * sv0;
if (NB > 1u) o += sc1 * sv1;
if (NB > 2u) o += sc2 * sv2;
if (NB > 3u) o += sc3 * sv3;
o += w_part * pv;

const float sum_o2 = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
const float so = simd_sum(sum_o2);
if (lane == 0u) partial_o[sg] = so;
threadgroup_barrier(mem_flags::mem_threadgroup);

float to = 0.0f;
for (uint s = 0u; s < NB_SG; ++s) to += partial_o[s];
const float inv_o = metal::precise::rsqrt(to / float(D) + norm_eps);

const uint ws = (NW_U == 1u) ? 0u : qi;
const vec<NWT, 4> wraw = *(const device vec<NWT, 4>*)(norm_w + size_t(ws) * D + col);
const float4 wv = float4(float(wraw.x), float(wraw.y), float(wraw.z), float(wraw.w));
const float4 normed = (o * inv_o) * wv;

const size_t obase = (size_t(qi) * R + row) * D;
*(device float4*)(out + obase + col) = normed;

const device half* su_sel = (qi == 0u) ? su0 : ((qi == 1u) ? su1 : su2);
ik_hfull_epilogue<K_DIM, NUM_SGS>(normed, su_sel, x_rot + obase, c_out + (size_t(qi) * R + row), sg, lane, tg);
