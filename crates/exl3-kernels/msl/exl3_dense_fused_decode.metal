// Single-dispatch multi-dtype Dense EXL3/EXLR8 decode/verify kernel.
// Template params: K_BPW, CB, NSG (4|8), InT, OutT
// Inputs: x (InT [rows, in_dim]), trellis (U32), suh (F16 [in_dim]), svh (F16 [out_dim]),
//         in_dim (I32), out_dim (I32)
// Outputs: out (OutT [rows, out_dim])
// Launch: grid = [(out_dim/128) * NSG * 32, rows, 1], group = [NSG * 32, 1, 1]

const uint n_blk = threadgroup_position_in_grid.x;
const uint n0 = n_blk * 128u;
const uint to_base = n_blk * 8u;
const uint ot = uint(out_dim) >> 4;
const uint k_blocks = uint(in_dim) >> 7;
const uint row = threadgroup_position_in_grid.y;

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;
const uint col_local = q >> 2;

threadgroup float tg_buf[NSG][128];

float acc0[8];
float acc1[8];
#pragma unroll
for (uint t = 0u; t < 8u; ++t) {
  acc0[t] = 0.0f;
  acc1[t] = 0.0f;
}

exl3_moe_run_k<K_BPW, NSG, CB, InT>(
    x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to_base, k_blocks, uint(CB), acc0, acc1);

#pragma unroll
for (uint t = 0u; t < 8u; ++t) {
  float v0 = acc0[t];
  float v1 = acc1[t];
  v0 += simd_shuffle_xor(v0, ushort(1));
  v0 += simd_shuffle_xor(v0, ushort(2));
  v1 += simd_shuffle_xor(v1, ushort(1));
  v1 += simd_shuffle_xor(v1, ushort(2));
  if ((q & 3u) == 0u) {
    tg_buf[sg][t * 16u + col_local] = v0;
    tg_buf[sg][t * 16u + 8u + col_local] = v1;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const half4 sv_out = *(const device half4*)(svh + n0 + q * 4u);
  float4 v = float4(0.0f);
  #pragma unroll
  for (uint s = 0u; s < uint(NSG); ++s) {
    v += *(const threadgroup float4*)(&tg_buf[s][q * 4u]);
  }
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
