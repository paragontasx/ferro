// From-scratch gather of the unrotated expert input (F16 or F32) into sorted slot order for
// native-expert prefill (Plan N), optionally splitting into PASSES planes (2 half planes = 22-bit
// precision; 3 bfloat planes = exact 24-bit FP32) in one fused memory pass.
//
// Templates: XT (half / float), OutT (half / bfloat), PASSES (1, 2 or 3)
// Inputs: x (XT, [rows, k_dim]), ord (I32, [nslots]: sorted slot -> original slot),
//         k_dim (U32, multiple of 4), topk (U32), nslots (U32)
// Output: x_sorted (OutT, [PASSES, nslots, k_dim])
// Launch: grid = [k_dim / 4, nslots, 1], group = [min(256, k_dim / 4), 1, 1]

const uint c4 = thread_position_in_grid.x;
const uint si = thread_position_in_grid.y;
if (c4 >= k_dim / 4u) {
  return;
}
const uint row = uint(ord[si]) / topk;
const float4 v = hrnax_load_f4(x + ulong(row) * ulong(k_dim) + ulong(4u * c4));
const ulong plane = ulong(nslots) * ulong(k_dim);
hrnax_store_planes_f4<PASSES>(x_sorted + ulong(si) * ulong(k_dim) + ulong(4u * c4), plane, v);
