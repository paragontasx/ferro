// msg_gate_apply_norm: written for hivengine (hrnax-speed, N1-C).
// Decode-only fused `msg_gate_apply` + RMSNorm + optional F16 copy or HR-NAX full-row rotation
// Q(H_128 -> P -> H_128) for Stage 1 (SLOTS=3) and Stage 4 (SLOTS=1).
// Eliminates 48 dispatches and 48 buffer barriers per decode step on both N1 and SpeedV1/Q1.
// Strictly 0-ULP row-invariant across M=1..=16 (1 TG of NUM_SGS * 32 threads per (row, slot)).
//
// Templates:
//   K_DIM (multiple of 128, <= 4096), NUM_SGS (= K_DIM / 128), SLOTS (1 or 3),
//   OUT_MODE (0 = F32 out only, 1 = F32 + F16 half_out, 2 = F32 + hfull (x_rot, c_out)),
//   WT (float/bfloat16_t/float16_t for gate weights),
//   NWT (float/bfloat16_t/float16_t for norm weights)
// Inputs:
//   dd (F32, [rows, SLOTS, rank]), wf (WT, [SLOTS, K_DIM, rank]), wg (WT, [SLOTS, K_DIM, rank]),
//   h (F32, [rows, SLOTS, K_DIM]), m (F32, [rows, SLOTS, K_DIM]),
//   norm_w (NWT, [nw, K_DIM]), su0, su1, su2 (F16, [K_DIM]),
//   rows (U32), rank (U32), nw (U32), norm_eps (F32)
// Outputs:
//   out (F32, [SLOTS, rows, K_DIM]),
//   x_rot (F16, [SLOTS, rows, K_DIM] or dummy), c_out (F32, [SLOTS, rows] or dummy)
// Launch: grid = [rows * NUM_SGS * 32, SLOTS, 1], group = [NUM_SGS * 32, 1, 1]
#pragma clang fp contract(off)
constexpr uint D = uint(K_DIM);
constexpr uint NB_SG = uint(NUM_SGS);
constexpr uint TG_THREADS = NB_SG * 32u;
const uint row = threadgroup_position_in_grid.x;
const uint s = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_position_in_threadgroup.x;
const uint col = sg * 128u + lane * 4u;
const uint R = uint(rows);
const uint RK = uint(rank);
const uint NW_U = uint(nw);

threadgroup float s_dd[128];
const size_t dd_base = (size_t(row) * uint(SLOTS) + s) * RK;
for (uint k = tid; k < RK; k += TG_THREADS) {
  s_dd[k] = dd[dd_base + k];
}
threadgroup float partial[32];
threadgroup float tg[(OUT_MODE == 2) ? K_DIM : 1];
threadgroup_barrier(mem_flags::mem_threadgroup);

float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
float gn0 = 0.0f, gn1 = 0.0f, gn2 = 0.0f, gn3 = 0.0f;
const size_t w_base0 = (size_t(s) * D + col) * RK;

if ((RK & 3u) == 0u) {
  for (uint k = 0u; k < RK; k += 4u) {
    const float4 dv = *(const threadgroup float4*)(s_dd + k);
    #define ACC_COL(idx, fo_acc, gn_acc) \
      { \
        const vec<WT, 4> wf_r = *(const device vec<WT, 4>*)(wf + w_base0 + size_t(idx) * RK + k); \
        const vec<WT, 4> wg_r = *(const device vec<WT, 4>*)(wg + w_base0 + size_t(idx) * RK + k); \
        const float4 wfv = float4(float(wf_r.x), float(wf_r.y), float(wf_r.z), float(wf_r.w)); \
        const float4 wgv = float4(float(wg_r.x), float(wg_r.y), float(wg_r.z), float(wg_r.w)); \
        fo_acc += wfv.x * dv.x + wfv.y * dv.y + wfv.z * dv.z + wfv.w * dv.w; \
        gn_acc += wgv.x * dv.x + wgv.y * dv.y + wgv.z * dv.z + wgv.w * dv.w; \
      }
    ACC_COL(0u, fo0, gn0)
    ACC_COL(1u, fo1, gn1)
    ACC_COL(2u, fo2, gn2)
    ACC_COL(3u, fo3, gn3)
    #undef ACC_COL
  }
} else {
  for (uint k = 0u; k < RK; ++k) {
    const float dv = s_dd[k];
    #define ACC_SCALAR(idx, fo_acc, gn_acc) \
      { \
        const size_t off = w_base0 + size_t(idx) * RK + k; \
        fo_acc += float(wf[off]) * dv; \
        gn_acc += float(wg[off]) * dv; \
      }
    ACC_SCALAR(0u, fo0, gn0)
    ACC_SCALAR(1u, fo1, gn1)
    ACC_SCALAR(2u, fo2, gn2)
    ACC_SCALAR(3u, fo3, gn3)
    #undef ACC_SCALAR
  }
}

const size_t x_idx = (size_t(row) * uint(SLOTS) + s) * D + col;
const float4 hv = *(const device float4*)(h + x_idx);
const float4 mv = *(const device float4*)(m + x_idx);
const float4 xv = float4(
    (1.0f - metal::precise::tanh(fo0)) * hv.x + metal::precise::tanh(gn0) * mv.x,
    (1.0f - metal::precise::tanh(fo1)) * hv.y + metal::precise::tanh(gn1) * mv.y,
    (1.0f - metal::precise::tanh(fo2)) * hv.z + metal::precise::tanh(gn2) * mv.z,
    (1.0f - metal::precise::tanh(fo3)) * hv.w + metal::precise::tanh(gn3) * mv.w);

const float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
const float sg_sq = simd_sum(sq);
if (lane == 0u) partial[sg] = sg_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);

float total = 0.0f;
for (uint k = 0u; k < NB_SG; ++k) total += partial[k];

const float inv_w = metal::precise::rsqrt(total / float(D) + norm_eps);
const uint ws = (NW_U == 1u) ? 0u : s;
const vec<NWT, 4> wraw = *(const device vec<NWT, 4>*)(norm_w + size_t(ws) * D + col);
const float4 wv = float4(float(wraw.x), float(wraw.y), float(wraw.z), float(wraw.w));
const float4 normed = (xv * inv_w) * wv;

const size_t obase = (size_t(s) * R + row) * D;
*(device float4*)(out + obase + col) = normed;

if constexpr (OUT_MODE == 1) {
  *(device half4*)(((device half*)x_rot) + obase + col) = half4(normed);
} else if constexpr (OUT_MODE == 2) {
  const device half* su_sel = (const device half*)((s == 0u) ? su0 : ((s == 1u) ? su1 : su2));
  ik_hfull_epilogue<K_DIM, NUM_SGS>(
      normed, su_sel, ((device half*)x_rot) + obase, c_out + (size_t(s) * R + row), sg, lane, tg);
}
