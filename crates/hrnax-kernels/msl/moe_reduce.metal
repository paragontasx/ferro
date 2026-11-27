// From-scratch float4-vectorized fixed-order (k = 0..topk) weighted MoE reduction for decode.
// hidden is always a multiple of 128 (so hidden % 4 == 0).
// Guarantees 0-ULP identity with scalar fma and strict row invariance across batch sizes.
//
// Templates: OutT (float/bfloat16_t/float16_t)
// Inputs: dn (F32, [rows * topk, hidden]), weights (F32, [rows * topk]),
//         hidden (U32 scalar), topk (U32 scalar)
// Output: out (OutT, [rows, hidden])
// Launch: grid = [hidden / 4, rows, 1], group = [min(256, hidden / 4), 1, 1]

const uint col4 = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint hidden4 = hidden >> 2;
if (col4 >= hidden4) {
  return;
}

float4 acc = float4(0.0f);
const ulong base_slot = ulong(row) * ulong(topk);
const device float4* dn4 = reinterpret_cast<const device float4*>(dn);
const ulong h4 = ulong(hidden4);
for (uint k = 0u; k < topk; ++k) {
  const ulong slot = base_slot + ulong(k);
  acc = fma(float4(weights[slot]), dn4[slot * h4 + ulong(col4)], acc);
}
hrnax_store_f4(out + ulong(row) * ulong(hidden) + ulong(col4) * 4ul, acc);
