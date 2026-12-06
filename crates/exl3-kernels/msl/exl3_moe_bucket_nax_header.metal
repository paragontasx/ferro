// Double-buffered Threadgroup Metal 4 NAX Bucketed MoE Prefill header (TN=128, TK=32, NSG=4).
// Stages K=32 x N=128 decoded F16 tiles into TG SRAM [128, 32] per K chunk, executes hardware
// matmul2d(SUB_TM, 128, 32), then runs H128_out * svh and scatters to out[b_slots[off0 + r]].

template <int K_BPW, int CB_MODE>
inline void exl3_stage_nax_chunk(
    const device uint* trellis,
    uint ti_base,
    uint ot,
    uint to_base,
    uint sg,
    uint q,
    uint cb,
    threadgroup half* wt_buf) {
  constexpr uint N_WORDS = uint(8 * K_BPW);
  const uint r0 = (q & 3u) * 2u;
  const uint c0 = q >> 2;
  #pragma unroll
  for (uint ti_sub = 0u; ti_sub < 2u; ++ti_sub) {
    const uint ti = ti_base + ti_sub;
    #pragma unroll
    for (uint t_pair = 0u; t_pair < 2u; ++t_pair) {
      const uint t_n = sg * 2u + t_pair;
      const ulong tile_idx = ulong(ti) * ulong(ot) + ulong(to_base + t_n);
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
      const uint row_a = (t_n * 16u + c0) * 32u + ti_sub * 16u + r0;
      const uint row_b = (t_n * 16u + c0 + 8u) * 32u + ti_sub * 16u + r0;
      *(threadgroup half2*)(wt_buf + row_a) = w01;
      *(threadgroup half2*)(wt_buf + row_a + 8u) = w23;
      *(threadgroup half2*)(wt_buf + row_b) = w45;
      *(threadgroup half2*)(wt_buf + row_b + 8u) = w67;
    }
  }
}

template <int K_BPW, int CB_MODE, int SUB_TM, typename OutT>
inline void exl3_bucket_nax_run(
    const device half* x_bucket,
    const device uint* trellis,
    const device half* svh,
    const device uint* b_slots_bucket,
    device OutT* out,
    uint cnt,
    uint in_dim,
    uint out_dim,
    uint n0,
    uint to_base,
    uint ot,
    uint sg,
    uint q,
    uint cb,
    threadgroup uint32_t* tg_raw) {
  constexpr int TN = 128;
  constexpr int TK = 32;
  constexpr int NSG = 4;
  constexpr int WT_HALF_STRIDE = TN * TK; // 4096 halfs = 8 KiB per stage buffer

  threadgroup half* wt = reinterpret_cast<threadgroup half*>(tg_raw);
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  TA A(const_cast<device half*>(x_bucket), dextents<int32_t, 2>(int(in_dim), int(cnt)));
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint chunks = in_dim >> 5; // in_dim / 32
  exl3_stage_nax_chunk<K_BPW, CB_MODE>(trellis, 0u, ot, to_base, sg, q, cb, wt);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint ch = 0u; ch < chunks; ++ch) {
    if (ch + 1u < chunks) {
      exl3_stage_nax_chunk<K_BPW, CB_MODE>(
          trellis, (ch + 1u) * 2u, ot, to_base, sg, q, cb,
          wt + ((ch + 1u) & 1u) * WT_HALF_STRIDE);
    }
    TBt B(wt + (ch & 1u) * WT_HALF_STRIDE, dextents<int32_t, 2>(TK, TN));
    auto mA = A.slice(int(ch) * TK, 0);
    op.run(mA, B, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* tg_z = reinterpret_cast<threadgroup float*>(tg_raw);
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint mi = uint(idx[1]);
      if (mi < cnt) {
        tg_z[mi * 132u + uint(idx[0])] = acc[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const half4 sv = *(const device half4*)(svh + n0 + q * 4u);
  for (uint r = sg; r < cnt; r += 4u) {
    float4 v = *(const threadgroup float4*)(&tg_z[r * 132u + q * 4u]);
    exl3_h128_sg(v, q);
    v *= float4(sv);
    const uint slot = b_slots_bucket[r];
    const ulong dst_off = ulong(slot) * ulong(out_dim) + ulong(n0) + ulong(q * 4u);
    if constexpr (metal::is_same_v<OutT, half>) {
      *(device half4*)(out + dst_off) = half4(v);
    } else if constexpr (metal::is_same_v<OutT, float>) {
      *(device float4*)(out + dst_off) = v;
    } else {
      device OutT* op_out = out + dst_off;
      op_out[0] = OutT(v.x);
      op_out[1] = OutT(v.y);
      op_out[2] = OutT(v.z);
      op_out[3] = OutT(v.w);
    }
  }
}

template <int K_BPW, int CB_MODE, typename OutT>
inline void exl3_bucket_nax_dispatch_tm(
    const device half* x_bucket,
    const device uint* trellis,
    const device half* svh,
    const device uint* b_slots_bucket,
    device OutT* out,
    uint cnt,
    uint in_dim,
    uint out_dim,
    uint n0,
    uint to_base,
    uint ot,
    uint sg,
    uint q,
    uint cb,
    threadgroup uint32_t* tg_raw) {
  if (cnt <= 16u) {
    exl3_bucket_nax_run<K_BPW, CB_MODE, 16, OutT>(
        x_bucket, trellis, svh, b_slots_bucket, out, cnt, in_dim, out_dim, n0, to_base, ot, sg, q, cb, tg_raw);
  } else {
    exl3_bucket_nax_run<K_BPW, CB_MODE, 32, OutT>(
        x_bucket, trellis, svh, b_slots_bucket, out, cnt, in_dim, out_dim, n0, to_base, ot, sg, q, cb, tg_raw);
  }
}
