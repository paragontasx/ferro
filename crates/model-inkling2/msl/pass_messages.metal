// pass_messages: written for hivengine (hrnax-fuse). Computes all IK_PASS_NL (1..=12) looped
// core layers' cross-pass messages (m3 [NL][rows][3][D], mm [NL][rows][D]) in ONE single
// dispatch at the start of passes 2 and 3, reading the previous pass's core stack blocks and
// computing rms(prev_x) inline (IN_RMS=true). Eliminates 2x rms_norm(bank.part), 2x copy(stack),
// and 24 per-visit depth_rms_norm dispatches! Zero dynamically-indexed local arrays; exact
// 512-thread / 16-SG float4 math bit-identical to `ik_depth_rms_norm(IN_RMS=true)`.
//
// Header macro: IK_PASS_NL (1..=12)
// Inputs: stack, part, q0..q{NL-1}, nb, rows, d, scale, rms_eps
// Outputs: m3_all (F32, [NL][rows][3][d]), mm_all (F32, [NL][rows][d])
// Launch: grid = [rows * 512, 4, NL], group = [512, 1, 1]
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint qi = threadgroup_position_in_grid.y;
const uint li = threadgroup_position_in_grid.z;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const uint D = uint(d);
const uint D4 = D >> 2u;
const uint NB = uint(nb);
const uint R = uint(rows);

const device float* q_sel = q0;
#if IK_PASS_NL >= 2
if (li == 1u) q_sel = q1;
#endif
#if IK_PASS_NL >= 3
if (li == 2u) q_sel = q2;
#endif
#if IK_PASS_NL >= 4
if (li == 3u) q_sel = q3;
#endif
#if IK_PASS_NL >= 5
if (li == 4u) q_sel = q4;
#endif
#if IK_PASS_NL >= 6
if (li == 5u) q_sel = q5;
#endif
#if IK_PASS_NL >= 7
if (li == 6u) q_sel = q6;
#endif
#if IK_PASS_NL >= 8
if (li == 7u) q_sel = q7;
#endif
#if IK_PASS_NL >= 9
if (li == 8u) q_sel = q8;
#endif
#if IK_PASS_NL >= 10
if (li == 9u) q_sel = q9;
#endif
#if IK_PASS_NL >= 11
if (li == 10u) q_sel = q10;
#endif
#if IK_PASS_NL >= 12
if (li == 11u) q_sel = q11;
#endif

threadgroup float partial_s[6][16];
float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, ap = 0.0f;
float sum_x2 = 0.0f;

const size_t qbase = size_t(qi) * D;
const size_t pbase = size_t(row) * D;
const size_t stride_elems = size_t(R) * D;
const device float* st_row = stack + pbase;

for (uint i4 = tid; i4 < D4; i4 += 512u) {
  const uint off = i4 * 4u;
  const float4 qv = *(const device float4*)(q_sel + qbase + off);
  if (NB > 0u) { const float4 sv = *(const device float4*)(st_row + 0u * stride_elems + off); a0 += sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w; }
  if (NB > 1u) { const float4 sv = *(const device float4*)(st_row + 1u * stride_elems + off); a1 += sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w; }
  if (NB > 2u) { const float4 sv = *(const device float4*)(st_row + 2u * stride_elems + off); a2 += sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w; }
  if (NB > 3u) { const float4 sv = *(const device float4*)(st_row + 3u * stride_elems + off); a3 += sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w; }
  const float4 pv = *(const device float4*)(part + pbase + off);
  ap += pv.x * qv.x + pv.y * qv.y + pv.z * qv.z + pv.w * qv.w;
  sum_x2 += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
}

if (NB > 0u) { const float s = simd_sum(a0); if (lane == 0u) partial_s[0][sg] = s; }
if (NB > 1u) { const float s = simd_sum(a1); if (lane == 0u) partial_s[1][sg] = s; }
if (NB > 2u) { const float s = simd_sum(a2); if (lane == 0u) partial_s[2][sg] = s; }
if (NB > 3u) { const float s = simd_sum(a3); if (lane == 0u) partial_s[3][sg] = s; }
{ const float s = simd_sum(ap); if (lane == 0u) partial_s[4][sg] = s; }
{ const float s = simd_sum(sum_x2); if (lane == 0u) partial_s[5][sg] = s; }
threadgroup_barrier(mem_flags::mem_threadgroup);

float tx = 0.0f;
for (uint s = 0u; s < 16u; ++s) tx += partial_s[5][s];
const float inv_x = metal::precise::rsqrt(tx / float(D) + rms_eps);

float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
float m = -INFINITY;
if (NB > 0u) { float t = 0.0f; for (uint s = 0u; s < 16u; ++s) t += partial_s[0][s]; sc0 = t * scale; m = max(m, sc0); }
if (NB > 1u) { float t = 0.0f; for (uint s = 0u; s < 16u; ++s) t += partial_s[1][s]; sc1 = t * scale; m = max(m, sc1); }
if (NB > 2u) { float t = 0.0f; for (uint s = 0u; s < 16u; ++s) t += partial_s[2][s]; sc2 = t * scale; m = max(m, sc2); }
if (NB > 3u) { float t = 0.0f; for (uint s = 0u; s < 16u; ++s) t += partial_s[3][s]; sc3 = t * scale; m = max(m, sc3); }
float scp;
{ float t = 0.0f; for (uint s = 0u; s < 16u; ++s) t += partial_s[4][s]; scp = (t * inv_x) * scale; m = max(m, scp); }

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

const size_t m3_layer_base = size_t(li) * (size_t(R) * 3u * D);
const size_t mm_layer_base = size_t(li) * (size_t(R) * D);

for (uint i4 = tid; i4 < D4; i4 += 512u) {
  const uint off = i4 * 4u;
  float4 o = float4(0.0f);
  if (NB > 0u) o += sc0 * (*(const device float4*)(st_row + 0u * stride_elems + off));
  if (NB > 1u) o += sc1 * (*(const device float4*)(st_row + 1u * stride_elems + off));
  if (NB > 2u) o += sc2 * (*(const device float4*)(st_row + 2u * stride_elems + off));
  if (NB > 3u) o += sc3 * (*(const device float4*)(st_row + 3u * stride_elems + off));
  const float4 pv = *(const device float4*)(part + pbase + off);
  o += w_part * pv;
  if (qi == 3u) {
    *(device float4*)(mm_all + mm_layer_base + pbase + off) = o;
  } else {
    *(device float4*)(m3_all + m3_layer_base + (size_t(row) * 3u + qi) * D + off) = o;
  }
}
