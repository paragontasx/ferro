// Unified Multi-Rate Coalesced MoE Decode Kernel (1-launch fused H128_in + trellis GEMV + H128_out*svh).
// Supports mixed rates K_BPW in {3, 4, 5, 6, 8} and codebooks across active experts in one dispatch.
// Strict 0-ULP row invariance between M_ROWS=1 and M_ROWS=8 by processing each `(row, slot)` with the
// exact same deterministic K-block partition and reduction tree.

const uint n_blk = threadgroup_position_in_grid.x;
const uint n0 = n_blk * 128u;
const uint to_base = n_blk * 8u;
const uint ot = uint(out_dim) >> 4;
const uint k_blocks = uint(in_dim) >> 7;

const uint row_slot = threadgroup_position_in_grid.y;
const uint row = row_slot / uint(TOP_K);
const uint slot = row_slot % uint(TOP_K);

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;

const uint col_local = q >> 2;

const int eid = active_experts[row * uint(TOP_K) + slot];
const uint m_base = uint(eid) * 8u;
const ulong trellis_off = ulong(expert_meta[m_base + 0u]) | (ulong(expert_meta[m_base + 1u]) << 32);
const ulong suh_off = ulong(expert_meta[m_base + 2u]) | (ulong(expert_meta[m_base + 3u]) << 32);
const ulong svh_off = ulong(expert_meta[m_base + 4u]) | (ulong(expert_meta[m_base + 5u]) << 32);
const uint k_bpw = expert_meta[m_base + 6u];
const uint cb = expert_meta[m_base + 7u];

const device uint* trellis = trellis_bank + trellis_off;
const device half* suh = suh_bank + suh_off;
const device half* svh = svh_bank + svh_off;

threadgroup float tg_x[NSG][128];
threadgroup float tg_part[NSG][128];

float acc0[8];
float acc1[8];
#pragma unroll
for (uint t = 0u; t < 8u; ++t) {
  acc0[t] = 0.0f;
  acc1[t] = 0.0f;
}

switch (k_bpw) {
  case 2u:
    exl3_moe_run_k<2, NSG, -1, half>(
        x, trellis, suh, tg_x, sg, q, row, uint(in_dim), ot, to_base, k_blocks, cb, acc0, acc1);
    break;
  case 3u:
    exl3_moe_run_k<3, NSG, -1, half>(
        x, trellis, suh, tg_x, sg, q, row, uint(in_dim), ot, to_base, k_blocks, cb, acc0, acc1);
    break;
  case 4u:
    exl3_moe_run_k<4, NSG, -1, half>(
        x, trellis, suh, tg_x, sg, q, row, uint(in_dim), ot, to_base, k_blocks, cb, acc0, acc1);
    break;
  case 5u:
    exl3_moe_run_k<5, NSG, -1, half>(
        x, trellis, suh, tg_x, sg, q, row, uint(in_dim), ot, to_base, k_blocks, cb, acc0, acc1);
    break;
  case 6u:
    exl3_moe_run_k<6, NSG, -1, half>(
        x, trellis, suh, tg_x, sg, q, row, uint(in_dim), ot, to_base, k_blocks, cb, acc0, acc1);
    break;
  case 7u:
    exl3_moe_run_k<7, NSG, -1, half>(
        x, trellis, suh, tg_x, sg, q, row, uint(in_dim), ot, to_base, k_blocks, cb, acc0, acc1);
    break;
  default:
    exl3_moe_run_k<8, NSG, -1, half>(
        x, trellis, suh, tg_x, sg, q, row, uint(in_dim), ot, to_base, k_blocks, cb, acc0, acc1);
    break;
}

#pragma unroll
for (uint t = 0u; t < 8u; ++t) {
  float v0 = acc0[t];
  float v1 = acc1[t];
  v0 += simd_shuffle_xor(v0, ushort(1));
  v0 += simd_shuffle_xor(v0, ushort(2));
  v1 += simd_shuffle_xor(v1, ushort(1));
  v1 += simd_shuffle_xor(v1, ushort(2));
  if ((q & 3u) == 0u) {
    tg_part[sg][t * 16u + col_local] = v0;
    tg_part[sg][t * 16u + 8u + col_local] = v1;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const half4 sv_out = *(const device half4*)(svh + n0 + q * 4u);
  float4 v = float4(0.0f);
  #pragma unroll
  for (uint s = 0u; s < uint(NSG); ++s) {
    v += *(const threadgroup float4*)(&tg_part[s][q * 4u]);
  }
  exl3_h128_sg(v, q);
  v *= float4(sv_out);
  const ulong dst_off = ulong(row_slot) * ulong(out_dim) + ulong(n0) + ulong(q * 4u);
  *(device float4*)(out + dst_off) = v;
}
