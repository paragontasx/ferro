// High-occupancy Split-K unified multi-rate MoE GEMV/GEMM (0 B TG mem, 0 barriers, 0-ULP M=1==M=8).
// Template params: K_SPLITS, K_MODE (0|2|3|4|5|6|7|8), CB_MODE (-1|0|1|2|3)
// Inputs: x_rot (F32 [M_ROWS * TOP_K, in_dim]), trellis_bank (U32), expert_meta (U32 [E * 8]),
//         active_experts (I32 [M_ROWS * TOP_K]), in_dim (I32), out_dim (I32), total_slots (I32)
// Outputs: part (F32 [K_SPLITS, total_slots, out_dim])
// Launch: grid = [(out_dim/64) * 128, K_SPLITS, M_ROWS * TOP_K], group = [128, 1, 1]

template <int K_BPW, int CB_MODE>
inline void exl3_moe_split_k_inner(
    const device float* x_row,
    const device uint* trellis,
    uint ti_start,
    uint ti_end,
    uint ot,
    uint to,
    uint q,
    uint cb,
    thread float& acc0,
    thread float& acc1) {
  const uint r0 = (q & 3u) * 2u;
  constexpr uint N_WORDS = uint(8 * K_BPW);
  for (uint ti = ti_start; ti < ti_end; ++ti) {
    const ulong tile_idx = ulong(ti) * ulong(ot) + ulong(to);
    const device uint* tile_u32 = trellis + tile_idx * ulong(N_WORDS);
    ushort cws[8];
    exl3_extract_lane8_cws<K_BPW>(tile_u32, q, cws);
    half2 w01, w23, w45, w67;
    if constexpr (CB_MODE >= 0) {
      w01 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[0]), uint(cws[1]));
      w23 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[2]), uint(cws[3]));
      w45 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[4]), uint(cws[5]));
      w67 = exl3_decode_cw_f16x2<CB_MODE>(uint(cws[6]), uint(cws[7]));
    } else if (cb == 0u) {
      w01 = exl3_decode_cw_f16x2<0>(uint(cws[0]), uint(cws[1]));
      w23 = exl3_decode_cw_f16x2<0>(uint(cws[2]), uint(cws[3]));
      w45 = exl3_decode_cw_f16x2<0>(uint(cws[4]), uint(cws[5]));
      w67 = exl3_decode_cw_f16x2<0>(uint(cws[6]), uint(cws[7]));
    } else if (cb == 1u) {
      w01 = exl3_decode_cw_f16x2<1>(uint(cws[0]), uint(cws[1]));
      w23 = exl3_decode_cw_f16x2<1>(uint(cws[2]), uint(cws[3]));
      w45 = exl3_decode_cw_f16x2<1>(uint(cws[4]), uint(cws[5]));
      w67 = exl3_decode_cw_f16x2<1>(uint(cws[6]), uint(cws[7]));
    } else if (cb == 2u) {
      w01 = exl3_decode_cw_f16x2<2>(uint(cws[0]), uint(cws[1]));
      w23 = exl3_decode_cw_f16x2<2>(uint(cws[2]), uint(cws[3]));
      w45 = exl3_decode_cw_f16x2<2>(uint(cws[4]), uint(cws[5]));
      w67 = exl3_decode_cw_f16x2<2>(uint(cws[6]), uint(cws[7]));
    } else {
      w01 = exl3_decode_cw_f16x2<3>(uint(cws[0]), uint(cws[1]));
      w23 = exl3_decode_cw_f16x2<3>(uint(cws[2]), uint(cws[3]));
      w45 = exl3_decode_cw_f16x2<3>(uint(cws[4]), uint(cws[5]));
      w67 = exl3_decode_cw_f16x2<3>(uint(cws[6]), uint(cws[7]));
    }
    const uint xb = ti * 16u + r0;
    const float2 x_lo = *(const device float2*)(x_row + xb);
    const float2 x_hi = *(const device float2*)(x_row + xb + 8u);
    acc0 = fma(x_lo.x, float(w01.x), acc0);
    acc0 = fma(x_lo.y, float(w01.y), acc0);
    acc0 = fma(x_hi.x, float(w23.x), acc0);
    acc0 = fma(x_hi.y, float(w23.y), acc0);
    acc1 = fma(x_lo.x, float(w45.x), acc1);
    acc1 = fma(x_lo.y, float(w45.y), acc1);
    acc1 = fma(x_hi.x, float(w67.x), acc1);
    acc1 = fma(x_hi.y, float(w67.y), acc1);
  }
}
