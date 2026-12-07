// Fused single-dispatch gate+up Coalesced MoE EXL3/EXLR8 decode/verify kernel (`grid.z = 0:gate, 1:up`).
// Doubles GPU core occupancy across gate + up simultaneously while preserving 0-ULP `M=1 == M=8`.
// Template params: G_K_MODE, G_CB_MODE, U_K_MODE, U_CB_MODE, TOP_K, InT, OutT
// Launch: grid = [(out_dim/128) * 256, total_slots, 2], group = [256, 1, 1]

const bool is_up = (threadgroup_position_in_grid.z != 0u);
const uint n_blk = threadgroup_position_in_grid.x;
const uint n0 = n_blk * 128u;
const uint ot = uint(out_dim) >> 4;
const uint k_blocks = uint(in_dim) >> 7;

const uint row_slot = threadgroup_position_in_grid.y;
const uint row = row_slot / uint(TOP_K);

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;
const uint to = n_blk * 8u + sg;
const uint col_local = q >> 2;

const uint eid = active_experts[row_slot];
const uint m_base = eid * 8u;

const device uint* trellis_bank = is_up ? up_trellis : gate_trellis;
const device half* suh_bank = is_up ? up_suh : gate_suh;
const device half* svh_bank = is_up ? up_svh : gate_svh;
const device uint* meta_bank = is_up ? up_meta : gate_meta;
device OutT* out = is_up ? u_out : g_out;

const ulong trellis_off = ulong(meta_bank[m_base + 0u]) | (ulong(meta_bank[m_base + 1u]) << 32);
const ulong suh_off = ulong(meta_bank[m_base + 2u]) | (ulong(meta_bank[m_base + 3u]) << 32);
const ulong svh_off = ulong(meta_bank[m_base + 4u]) | (ulong(meta_bank[m_base + 5u]) << 32);
const uint k_bpw = meta_bank[m_base + 6u];
const uint cb = meta_bank[m_base + 7u];

const device uint* trellis = trellis_bank + trellis_off;
const device half* suh = suh_bank + suh_off;
const device half* svh = svh_bank + svh_off;

threadgroup float tg_buf[8][128];

float acc0 = 0.0f;
float acc1 = 0.0f;
if (!is_up) {
  if constexpr (G_K_MODE > 0) {
    exl3_run_8sg_tile<G_K_MODE, G_CB_MODE, InT>(
        x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
  } else {
    switch (k_bpw) {
      case 2u:
        exl3_run_8sg_tile<2, G_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 3u:
        exl3_run_8sg_tile<3, G_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 4u:
        exl3_run_8sg_tile<4, G_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 5u:
        exl3_run_8sg_tile<5, G_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 6u:
        exl3_run_8sg_tile<6, G_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 7u:
        exl3_run_8sg_tile<7, G_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      default:
        exl3_run_8sg_tile<8, G_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
    }
  }
} else {
  if constexpr (U_K_MODE > 0) {
    exl3_run_8sg_tile<U_K_MODE, U_CB_MODE, InT>(
        x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
  } else {
    switch (k_bpw) {
      case 2u:
        exl3_run_8sg_tile<2, U_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 3u:
        exl3_run_8sg_tile<3, U_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 4u:
        exl3_run_8sg_tile<4, U_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 5u:
        exl3_run_8sg_tile<5, U_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 6u:
        exl3_run_8sg_tile<6, U_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      case 7u:
        exl3_run_8sg_tile<7, U_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
      default:
        exl3_run_8sg_tile<8, U_CB_MODE, InT>(
            x, trellis, suh, tg_buf, sg, q, row, uint(in_dim), ot, to, k_blocks, cb, acc0, acc1);
        break;
    }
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
