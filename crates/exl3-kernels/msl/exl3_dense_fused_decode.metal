// Single-dispatch 8-SG low-register Dense EXL3/EXLR8 decode/verify kernel.
// Template params: K_BPW, CB, InT, OutT
// Inputs: x (InT [rows, in_dim]), trellis (U32), suh (F16 [in_dim]), svh (F16 [out_dim]),
//         in_dim (I32), out_dim (I32)
// Outputs: out (OutT [rows, out_dim])
// Launch: grid = [(out_dim/128) * 256, rows, 1], group = [256, 1, 1]

const uint n_blk = threadgroup_position_in_grid.x;
const uint n0 = n_blk * 128u;
const uint ot = uint(out_dim) >> 4;
const uint k_blocks = uint(in_dim) >> 7;
const uint row = threadgroup_position_in_grid.y;

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;
const uint to = n_blk * 8u + sg;
const uint col_local = q >> 2;

threadgroup float tg_buf[8][128];

float acc0 = 0.0f;
float acc1 = 0.0f;
exl3_run_8sg_tile<K_BPW, CB, InT>(
    x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, uint(CB), acc0, acc1);

acc0 += simd_shuffle_xor(acc0, ushort(1));
acc0 += simd_shuffle_xor(acc0, ushort(2));
acc1 += simd_shuffle_xor(acc1, ushort(1));
acc1 += simd_shuffle_xor(acc1, ushort(2));

threadgroup_barrier(mem_flags::mem_threadgroup);
if ((q & 3u) == 0u) {
  tg_buf[0][sg * 16u + col_local] = acc0;
  tg_buf[0][sg * 16u + 8u + col_local] = acc1;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const half4 sv_out = *(const device half4*)(svh + n0 + q * 4u);
  float4 v = *(const threadgroup float4*)(&tg_buf[0][q * 4u]);
  exl3_h128_sg(v, q);
  v *= float4(sv_out);
  const ulong dst_off = ulong(row) * ulong(out_dim) + ulong(n0) + ulong(q * 4u);
  if constexpr (metal::is_same_v<OutT, half>) {
    *(device half4*)(out + dst_off) = half4(v);
  } else if constexpr (metal::is_same_v<OutT, float>) {
    *(device float4*)(out + dst_off) = v;
  } else {
    device OutT* op = out + dst_off;
    op[0] = OutT(v.x);
    op[1] = OutT(v.y);
    op[2] = OutT(v.z);
    op[3] = OutT(v.w);
  }
}
