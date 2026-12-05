// Clean-room 2-stage full-row rotation Q(H_128 -> P -> H_128) on already-scaled InT (F32/F16) input.
// Pairs with `t4_moe_prefill_gumid` so no extra `down_su` lookup or multiply is needed.
//
// Templates: K_DIM (multiple of 128, 128..=4096), NUM_SGS (= K_DIM / 128), InT (float or float16_t)
// Inputs: x (InT, [M, K])
// Outputs: y (F16, [M, K]), c_out (F32, [M])
// Launch: grid = [M * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1]

constexpr uint NB = uint(NUM_SGS);
const uint row = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint col = sg * 128u + lane * 4u;
const ulong row_off = ulong(row) * ulong(K_DIM);

float4 v;
if constexpr (metal::is_same_v<InT, half>) {
  v = float4(*reinterpret_cast<const device half4*>(x + row_off + col));
} else {
  v = *reinterpret_cast<const device float4*>(x + row_off + col);
}
threadgroup float tg[K_DIM];

v = hrnax_fwht128(v, lane);
tg[col + 0u] = v.x;
tg[col + 1u] = v.y;
tg[col + 2u] = v.z;
tg[col + 3u] = v.w;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const float head_val = (lane < NB) ? tg[lane] : 0.0f;
  const float row_sum = simd_sum(head_val);
  if (lane == 0u) {
    c_out[row] = 5.656854249492381f * row_sum;
  }
}

const uint q0 = lane * 4u;
v = float4(
    tg[(q0 + 0u) * NB + sg],
    tg[(q0 + 1u) * NB + sg],
    tg[(q0 + 2u) * NB + sg],
    tg[(q0 + 3u) * NB + sg]);

v = hrnax_fwht128(v, lane);

*reinterpret_cast<device half4*>(y + row_off + col) = half4(v);
