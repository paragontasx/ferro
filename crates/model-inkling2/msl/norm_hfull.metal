// norm_hfull: written for hivengine (hrnax-fuse). Unified fused RMSNorm + HR-NAX full-row
// rotation Q(H_128 -> P -> H_128) for:
// - Layer 0 (v0): SLOTS=1, WRITE_STACK=true -> writes unweighted rms(x) to stack_dst,
// weighted norm to out, and rotated (x_rot, c_out) in ONE dispatch;
// - Message-gated attention input (24 visits): SLOTS=3, WRITE_STACK=false -> replaces
// norm_split + hfull_only_multi (reads x [rows][3][D], writes out/x_rot [3][rows][D]);
// - Message-gated MLP input (24 visits): SLOTS=1, WRITE_STACK=false -> replaces
// ops::rms_norm + hfull_only (reads x [rows][D], writes out/x_rot [rows][D]).
// Strict 0-ULP row invariance (1 TG of NUM_SGS * 32 threads per (row, slot)).
//
// - Native-expert MLP input (Plan N): HALF_OUT=true -> x_rot holds the normed row as F16 (no rotation,
// c_out untouched).
// Templates: K_DIM, NUM_SGS, SLOTS (1 or 3), WRITE_STACK (bool), HALF_OUT (bool),
// NWT (float/bfloat16_t/float16_t)
// Inputs: x, norm_w, su0, su1, su2, rows (U32), nw (U32), rms_eps (F32), norm_eps (F32)
// Outputs: out (F32, [SLOTS][rows][K_DIM]), x_rot (F16, [SLOTS][rows][K_DIM]),
// c_out (F32, [SLOTS][rows]), stack_dst (F32, [rows][K_DIM] or dummy)
// Launch: grid = [rows * NUM_SGS * 32, SLOTS, 1], group = [NUM_SGS * 32, 1, 1]
#pragma clang fp contract(off)
constexpr uint D = uint(K_DIM);
constexpr uint NB_SG = uint(NUM_SGS);
const uint row = threadgroup_position_in_grid.x;
const uint s = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint col = sg * 128u + lane * 4u;
const uint R = uint(rows);
const uint NW_U = uint(nw);

threadgroup float partial[32];
threadgroup float tg[K_DIM];

const size_t xbase = (size_t(row) * uint(SLOTS) + s) * D;
const float4 xv = *(const device float4*)(x + xbase + col);
const float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
const float sg_sq = simd_sum(sq);
if (lane == 0u) partial[sg] = sg_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);

float total = 0.0f;
for (uint k = 0u; k < NB_SG; ++k) total += partial[k];

if (WRITE_STACK && s == 0u) {
  const float inv_u = metal::precise::rsqrt(total / float(D) + rms_eps);
  *(device float4*)(stack_dst + size_t(row) * D + col) = xv * inv_u;
}

const float inv_w = metal::precise::rsqrt(total / float(D) + norm_eps);
const uint ws = (NW_U == 1u) ? 0u : s;
const vec<NWT, 4> wraw = *(const device vec<NWT, 4>*)(norm_w + size_t(ws) * D + col);
const float4 wv = float4(float(wraw.x), float(wraw.y), float(wraw.z), float(wraw.w));
const float4 normed = (xv * inv_w) * wv;

const size_t obase = (size_t(s) * R + row) * D;
*(device float4*)(out + obase + col) = normed;

if constexpr (HALF_OUT) {
  *(device half4*)(x_rot + obase + col) = half4(normed);
} else {
  const device half* su_sel = (s == 0u) ? su0 : ((s == 1u) ? su1 : su2);
  ik_hfull_epilogue<K_DIM, NUM_SGS>(normed, su_sel, x_rot + obase, c_out + (size_t(s) * R + row), sg, lane, tg);
}
