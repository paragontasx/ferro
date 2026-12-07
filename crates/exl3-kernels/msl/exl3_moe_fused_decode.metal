// Single-dispatch 8-SG low-register Coalesced MoE EXL3/EXLR8 decode/verify kernel.
// Template params: K_MODE (0|2|3|4|5|6|7|8), CB_MODE (-1|0|1|2|3), TOP_K, X_PER_SLOT (0|1), InT, OutT
// Inputs: x (InT), trellis_bank (U32), suh_bank (F16), svh_bank (F16), expert_meta (U32 [E*8]),
//         active_experts (I32 [total_slots]), in_dim (I32), out_dim (I32)
// Outputs: out (OutT [total_slots, out_dim])
// Launch: grid = [(out_dim/128) * 256, total_slots, 1], group = [256, 1, 1]

const uint n_blk = threadgroup_position_in_grid.x;
const uint n0 = n_blk * 128u;
const uint ot = uint(out_dim) >> 4;
const uint k_blocks = uint(in_dim) >> 7;

const uint row_slot = threadgroup_position_in_grid.y;
const uint row = (X_PER_SLOT == 1) ? row_slot : (row_slot / uint(TOP_K));

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;
const uint to = n_blk * 8u + sg;
const uint col_local = q >> 2;

const uint eid = active_experts[row_slot];
const uint m_base = eid * 8u;
const ulong trellis_off = ulong(expert_meta[m_base + 0u]) | (ulong(expert_meta[m_base + 1u]) << 32);
const ulong suh_off = ulong(expert_meta[m_base + 2u]) | (ulong(expert_meta[m_base + 3u]) << 32);
const ulong svh_off = ulong(expert_meta[m_base + 4u]) | (ulong(expert_meta[m_base + 5u]) << 32);
const uint k_bpw = expert_meta[m_base + 6u];
const uint cb = expert_meta[m_base + 7u];

const device uint* trellis = trellis_bank + trellis_off;
const device half* suh = suh_bank + suh_off;
const device half* svh = svh_bank + svh_off;

threadgroup float tg_buf[8][128];

float acc0 = 0.0f;
float acc1 = 0.0f;
if constexpr (K_MODE > 0) {
  exl3_run_8sg_tile<K_MODE, CB_MODE, InT>(
      x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
} else {
  switch (k_bpw) {
    case 2u:
      exl3_run_8sg_tile<2, CB_MODE, InT>(
          x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
      break;
    case 3u:
      exl3_run_8sg_tile<3, CB_MODE, InT>(
          x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
      break;
    case 4u:
      exl3_run_8sg_tile<4, CB_MODE, InT>(
          x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
      break;
    case 5u:
      exl3_run_8sg_tile<5, CB_MODE, InT>(
          x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
      break;
    case 6u:
      exl3_run_8sg_tile<6, CB_MODE, InT>(
          x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
      break;
    case 7u:
      exl3_run_8sg_tile<7, CB_MODE, InT>(
          x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
      break;
    default:
      exl3_run_8sg_tile<8, CB_MODE, InT>(
          x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
      break;
  }
}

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
  const ulong dst_off = ulong(row_slot) * ulong(out_dim) + ulong(n0) + ulong(q * 4u);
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
