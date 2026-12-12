// Clean-room 16B-vectorized gather of pre-quantized (x_i8_tok, sx_tok, c) into sorted expert slot
// order. Cuts sorted activation DRAM traffic by 2x vs F16 `moe_gather_rot` and avoids redundant
// `top_k`-fold quantization across slots.
//
// Inputs: x_i8_tok (U8, [rows, k_dim]), sx_tok (F32, [rows, n_blocks]), c (F32, [rows]),
//         ord (I32, [nslots]), k_dim (U32, multiple of 128), topk (U32), n_blocks (U32),
//         nslots (U32)
// Outputs: x_i8_sorted (U8, [nslots, k_dim]), sx_sorted (F32, [n_blocks, nslots] block-major),
//          c_sorted (F32, [nslots])
// Launch: grid = [k_dim / 16, nslots, 1], group = [min(256, k_dim / 16), 1, 1]

const uint vcol = thread_position_in_grid.x;
const uint si = thread_position_in_grid.y;
const uint k16 = k_dim >> 4u;
if (vcol >= k16) {
  return;
}

const uint orig_slot = uint(ord[si]);
const uint row = orig_slot / topk;

const device uint4* src =
    reinterpret_cast<const device uint4*>(x_i8_tok + ulong(row) * ulong(k_dim));
device uint4* dst =
    reinterpret_cast<device uint4*>(x_i8_sorted + ulong(si) * ulong(k_dim));
dst[vcol] = src[vcol];

if (vcol < n_blocks) {
  sx_sorted[ulong(vcol) * ulong(nslots) + ulong(si)] =
      sx_tok[ulong(row) * ulong(n_blocks) + ulong(vcol)];
}
if (vcol == 0u) {
  c_sorted[si] = c[row];
}
