// From-scratch fused RMSNorm + su_inv + 2-stage full-row rotation Q(H_128 -> P -> H_128).
// Computes F16 rotated activations y[row, k] and exact F32 mid-riser row scalar
//   c_out[row] = 0.5 * sum_k y_f32[row, k] = 0.5 * sqrt(128) * sum_{sg=0}^{NB-1} tg[sg]
// with strict 0-ULP row invariance (1 threadgroup per row, zero cross-row state).
//
// Templates: K_DIM (multiple of 128, 128..=4096), NUM_SGS (= K_DIM / 128)
// Inputs: x (BF16/F16/F32, [M, K]), w (BF16/F16/F32, [K]), su_inv (F16, [K]), eps (F32 scalar)
// Outputs: y (F16, [M, K]), c_out (F32, [M])
// Launch: grid = [M * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1]

constexpr uint NB = uint(NUM_SGS);
const uint row = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint col = sg * 128u + lane * 4u;

const ulong row_off = ulong(row) * ulong(K_DIM);
const float4 xv = hrnax_load_f4(x + row_off + col);

const float sg_sum = simd_sum(dot(xv, xv));
// Alias RMS partials onto tg[0..NB) so K_DIM == 4096 stays strictly <= 16,384 B (2 TGs/core on M5 Max).
threadgroup float tg[K_DIM];
if (lane == 0u) {
  tg[sg] = sg_sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float my_part = (lane < NB) ? tg[lane] : 0.0f;
const float inv_rms = rsqrt(simd_sum(my_part) / float(K_DIM) + eps);

const float4 wv = hrnax_load_f4(w + col);
const float4 suv = hrnax_load_f4(su_inv + col);
float4 v = (xv * inv_rms) * (wv * suv);

// Stage 1: H_128 per block in registers.
v = hrnax_fwht128(v, lane);
// WAR barrier before reusing tg[0..NB) for Stage 1 storage (overlaps with w/su_inv loads & H_128).
threadgroup_barrier(mem_flags::mem_threadgroup);

// Bank-conflict-free swizzled Stage 1 store into threadgroup memory (<= 16 KiB for K <= 4096).
tg[hrnax_tg_swiz(col + 0u)] = v.x;
tg[hrnax_tg_swiz(col + 1u)] = v.y;
tg[hrnax_tg_swiz(col + 2u)] = v.z;
tg[hrnax_tg_swiz(col + 3u)] = v.w;
threadgroup_barrier(mem_flags::mem_threadgroup);

// Free exact mid-riser scalar c_out[row] = 0.5 * sqrt(128) * sum_{sg=0}^{NB-1} tg[sg].
if (sg == 0u) {
  const float head_val = (lane < NB) ? tg[hrnax_tg_swiz(lane)] : 0.0f;
  const float row_sum = simd_sum(head_val);
  if (lane == 0u) {
    c_out[row] = 5.656854249492381f * row_sum;
  }
}

// Cross-block stride permutation P: output (sg, q) <- tg[q * NB + sg].
const uint q0 = lane * 4u;
v = float4(
    tg[hrnax_tg_swiz((q0 + 0u) * NB + sg)],
    tg[hrnax_tg_swiz((q0 + 1u) * NB + sg)],
    tg[hrnax_tg_swiz((q0 + 2u) * NB + sg)],
    tg[hrnax_tg_swiz((q0 + 3u) * NB + sg)]);

// Stage 2: H_128 per block in registers.
v = hrnax_fwht128(v, lane);
v = clamp(v, float4(-65504.0f), float4(65504.0f));

*reinterpret_cast<device half4*>(y + row_off + col) = half4(v);
