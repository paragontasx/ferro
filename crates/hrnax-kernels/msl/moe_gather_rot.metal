// From-scratch 16B-vectorized gather of pre-rotated (x_rot, c) into sorted expert slot order.
//
// Inputs: x_rot (F16, [rows, k_dim]), c (F32, [rows]), ord (I32, [nslots]),
//         k_dim (U32 scalar, multiple of 128), topk (U32 scalar)
// Outputs: x_sorted (F16, [nslots, k_dim]), c_sorted (F32, [nslots])
// Launch: grid = [k_dim / 8, nslots, 1], group = [min(256, k_dim / 8), 1, 1]

const uint vcol = thread_position_in_grid.x;
const uint si = thread_position_in_grid.y;
const uint k8 = k_dim / 8u;
if (vcol >= k8) {
  return;
}

const uint orig_slot = uint(ord[si]);
const uint row = orig_slot / topk;

const device uint4* src = reinterpret_cast<const device uint4*>(x_rot + ulong(row) * ulong(k_dim));
device uint4* dst = reinterpret_cast<device uint4*>(x_sorted + ulong(si) * ulong(k_dim));
dst[vcol] = src[vcol];

if (vcol == 0u) {
  c_sorted[si] = c[row];
}
