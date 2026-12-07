// Bucketed Split-K MoE prefill GEMM: loads each trellis tile ONCE per up-to-8 token chunk.
// Preserves exact 0-ULP accumulation order per slot matching `exl3_moe_gemv_split`.
// Template params: K_SPLITS, K_MODE (0|2|3|4|5|6|7|8), CB_MODE (-1|0|1|2|3)
// Inputs: x_rot (F32 [total_slots, in_dim]), trellis_bank (U32), expert_meta (U32 [E*8]),
//         b_exp (U32 [B]), b_off (U32 [B]), b_cnt (U32 [B]), b_slots (I32 [total_slots]),
//         in_dim (I32), out_dim (I32), total_slots (I32)
// Outputs: part (F32 [K_SPLITS, total_slots, out_dim])
// Launch: grid = [(out_dim/64) * 128, K_SPLITS, num_buckets], group = [128, 1, 1]

template <int K_BPW, int CB_MODE>
inline void exl3_moe_bucket_inner(
    const device float* x_rot,
    const device uint* trellis,
    const device uint* b_slots,
    device float* part,
    uint ti_start,
    uint ti_end,
    uint in_dim,
    uint out_dim,
    uint total_slots,
    uint k_split,
    uint ot,
    uint to,
    uint q,
    uint cb,
    uint off0,
    uint cnt) {
  const uint r0 = (q & 3u) * 2u;
  const uint c0 = q >> 2;
  constexpr uint N_WORDS = uint(8 * K_BPW);
  const ulong split_stride = ulong(total_slots) * ulong(out_dim);
  const ulong part_split_base = ulong(k_split) * split_stride;

  for (uint pos = 0u; pos < cnt; pos += 8u) {
    const uint chunk = min(8u, cnt - pos);
    uint slots[8];
    float acc0[8];
    float acc1[8];
    for (uint r = 0u; r < chunk; ++r) {
      slots[r] = b_slots[off0 + pos + r];
      acc0[r] = 0.0f;
      acc1[r] = 0.0f;
    }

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
      for (uint r = 0u; r < chunk; ++r) {
        const ulong rx = ulong(slots[r]) * ulong(in_dim) + ulong(xb);
        const float2 x_lo = *(const device float2*)(x_rot + rx);
        const float2 x_hi = *(const device float2*)(x_rot + rx + 8ul);
        acc0[r] = fma(x_lo.x, float(w01.x), acc0[r]);
        acc0[r] = fma(x_lo.y, float(w01.y), acc0[r]);
        acc0[r] = fma(x_hi.x, float(w23.x), acc0[r]);
        acc0[r] = fma(x_hi.y, float(w23.y), acc0[r]);
        acc1[r] = fma(x_lo.x, float(w45.x), acc1[r]);
        acc1[r] = fma(x_lo.y, float(w45.y), acc1[r]);
        acc1[r] = fma(x_hi.x, float(w67.x), acc1[r]);
        acc1[r] = fma(x_hi.y, float(w67.y), acc1[r]);
      }
    }

    for (uint r = 0u; r < chunk; ++r) {
      float v0 = acc0[r];
      float v1 = acc1[r];
      v0 += simd_shuffle_xor(v0, ushort(1));
      v0 += simd_shuffle_xor(v0, ushort(2));
      v1 += simd_shuffle_xor(v1, ushort(1));
      v1 += simd_shuffle_xor(v1, ushort(2));
      if ((q & 3u) == 0u) {
        const ulong dst = part_split_base + ulong(slots[r]) * ulong(out_dim) + ulong(to * 16u + c0);
        part[dst] = v0;
        part[dst + 8ul] = v1;
      }
    }
  }
}
