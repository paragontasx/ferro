// Clean-room Tier-2 block-scaled (`BLK_K` = 256, 128, or 0/row) INT8-activation Metal 4.1 NAX
// helpers for contiguous `SplitT8T6T4` routed MoE prefill:
//   - Direct `T8` (`device int8_t`) & `T4` (`device metal::int4b_format`): 0 barriers, 0 TG SRAM,
//     `K_STEP = 128` inner NAX cadence, register-folded `float acc_f[]`.
//   - TG-staged `T6` (unpacked exact `q6 in [-32, 31]` -> `threadgroup int8_t`, 0 `x_u8`, 0 `u2_sum`)
//     and ALL 9 `Direct-L1` codecs (`1..9`, with vectorized 32w sublane unpack for `dl1_4.5b`):
//     double-buffered `TK = 128` (`wt[2 * 64 * 128] = 16 KiB` exact TG SRAM -> 2 TGs/core!),
//     single-pass `int8_t x threadgroup int8_t -> int32_t`, register-folded `float acc_f[]`.
//   - Supports BOTH register-fused `gumid` (`gate_up + softcap_swiglu * down_su -> MidT`) AND
//     general projection (`OutT` = `half` or `float`, preserving `F32` when caller requests F32).
//
// Because each `B`-block computes an exact `int32_t` dot product and folds into `acc_f` in fixed
// block order `b = 0 .. n_blocks - 1`, outputs are 0-ULP invariant across `SUB_TM` and chunk size!

// Vectorized 32-weight (1 sublane) unpacker for `dl1_4.5b` (`CODEC == 9`, 144 B / 256 weights).
// Uses 4-byte-aligned `uint` loads + uniform `simd_shuffle` for odd-sublane `prev16`.
template <int TN, int TK, int NT>
inline void hrnax_dl1_4p5b_stage_chunk_fast(
    const device uint8_t* w_exp,
    const device uint8_t* dl1_lut,
    int n0,
    int n_dim,
    ulong row_bytes,
    int kc,
    threadgroup int8_t* dst,
    uint tid) {
  constexpr uint SUBS_PER_ROW = uint(TK / 32);
  constexpr uint TOTAL_SUBS = uint(TN) * SUBS_PER_ROW;
  constexpr uint MASK = 4095u;
  const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
  const uint k_base = uint(kc * TK);
  const uint blk = k_base >> 8;
  const uint sl_base = (k_base & 255u) >> 5;
  const uint lane = tid & 31u;

  for (uint s = tid; s < TOTAL_SUBS; s += uint(NT)) {
    const uint r = s / SUBS_PER_ROW;
    const uint sl_local = s - r * SUBS_PER_ROW;
    const uint sl = sl_base + sl_local;
    const int n = n0 + int(r);
    threadgroup uint4* d4 =
        reinterpret_cast<threadgroup uint4*>(dst + r * uint(TK) + sl_local * 32u);

    uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, s4 = 0u, s5 = 0u, s6 = 0u, s7 = 0u, s8 = 0u;
    uint prev_even = 0u;
    const bool valid = (n < n_dim);
    if (valid) {
      const device uint8_t* blk_ptr = w_exp + ulong(n) * row_bytes + ulong(blk) * 144ul;
      const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_ptr);
      if ((sl & 1u) == 0u) {
        const device uint* p = reinterpret_cast<const device uint*>(blk_ptr + sl * 18u);
        const uint w0 = p[0];
        const uint w1 = p[1];
        const uint w2 = p[2];
        const uint w3 = p[3];
        s0 = w0 & 0xFFFFu; s1 = w0 >> 16;
        s2 = w1 & 0xFFFFu; s3 = w1 >> 16;
        s4 = w2 & 0xFFFFu; s5 = w2 >> 16;
        s6 = w3 & 0xFFFFu; s7 = w3 >> 16;
        s8 = uint(blk_u16[sl * 9u + 8u]);
        prev_even = uint(blk_u16[(sl == 0u) ? 71u : (sl * 9u - 1u)]);
      } else {
        s0 = uint(blk_u16[sl * 9u]);
        const device uint* p = reinterpret_cast<const device uint*>(blk_ptr + sl * 18u + 2u);
        const uint w0 = p[0];
        const uint w1 = p[1];
        const uint w2 = p[2];
        const uint w3 = p[3];
        s1 = w0 & 0xFFFFu; s2 = w0 >> 16;
        s3 = w1 & 0xFFFFu; s4 = w1 >> 16;
        s5 = w2 & 0xFFFFu; s6 = w2 >> 16;
        s7 = w3 & 0xFFFFu; s8 = w3 >> 16;
      }
    }
    // Execute simd_shuffle uniformly across all 32 lanes before branching on `valid`.
    const uint prev_from_even = simd_shuffle(s8, (lane - 1u) & 31u);
    if (valid) {
      const uint prev16 = ((sl & 1u) != 0u) ? prev_from_even : prev_even;
      const uint lo0 = (s0 << 16) | prev16;
      const uint lo1 = (s1 << 16) | s0;
      const uint lo2 = (s2 << 16) | s1;
      const uint lo3 = (s3 << 16) | s2;
      const uint lo4 = (s4 << 16) | s3;
      const uint lo5 = (s5 << 16) | s4;
      const uint lo6 = (s6 << 16) | s5;
      const uint lo7 = (s7 << 16) | s6;
      const uint lo8 = (s8 << 16) | s7;
      d4[0] = uint4(
          uint(l2[(lo0 >> 13) & MASK]) | (uint(l2[(lo1 >> 6) & MASK]) << 16),
          uint(l2[(lo1 >> 15) & MASK]) | (uint(l2[(lo2 >> 8) & MASK]) << 16),
          uint(l2[(s2 >> 1) & MASK]) | (uint(l2[(lo3 >> 10) & MASK]) << 16),
          uint(l2[(s3 >> 3) & MASK]) | (uint(l2[(lo4 >> 12) & MASK]) << 16));
      d4[1] = uint4(
          uint(l2[(lo5 >> 5) & MASK]) | (uint(l2[(lo5 >> 14) & MASK]) << 16),
          uint(l2[(lo6 >> 7) & MASK]) | (uint(l2[s6 & MASK]) << 16),
          uint(l2[(lo7 >> 9) & MASK]) | (uint(l2[(s7 >> 2) & MASK]) << 16),
          uint(l2[(lo8 >> 11) & MASK]) | (uint(l2[(s8 >> 4) & MASK]) << 16));
    } else {
      d4[0] = uint4(0u);
      d4[1] = uint4(0u);
    }
  }
}

template <bool HAS_CM, int MAX_CAP, typename AccI, typename OutT>
inline void hrnax_i8_blk_proj_epilogue(
    thread const AccI& acc_i,
    thread const float (&acc_f)[MAX_CAP],
    device OutT* out_tile,
    const device half* s_exp,
    const device float* c_tile,
    int n0,
    int n_dim,
    int rows_e) {
  const uint16_t CAP = acc_i.get_capacity();
  #pragma unroll
  for (uint16_t i = 0; i < MAX_CAP; ++i) {
    if (i < CAP && acc_i.is_valid_element(i)) {
      const auto idx = acc_i.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      const int mi = int(idx[1]);
      if (ni < n_dim && mi < rows_e) {
        const float base = HAS_CM ? (acc_f[i] + c_tile[mi]) : acc_f[i];
        float val = fma(float(s_exp[ni]), base, 0.0f);
        if constexpr (metal::is_same_v<OutT, half>) {
          val = clamp(val, -65504.0f, 65504.0f);
        }
        out_tile[ulong(mi) * ulong(n_dim) + ulong(ni)] = OutT(val);
      }
    }
  }
}

template <bool HAS_CM, int MAX_CAP, typename AccI, typename MidT>
inline void hrnax_i8_blk_gumid_epilogue(
    thread const AccI& acc_i,
    thread const float (&acc_f)[MAX_CAP],
    device MidT* mid_tile,
    const device half* s_exp,
    const device half* down_su_exp,
    const device float* c_tile,
    int n0,
    int n_dim,
    int rows_e,
    float gcap,
    float ucap) {
  const uint inter = uint(n_dim >> 1);
  const uint j0 = uint(n0 >> 1);
  const uint16_t CAP = acc_i.get_capacity();
  #pragma unroll
  for (uint16_t i = 0; i < MAX_CAP; i += 2) {
    if (i + 1 < CAP && acc_i.is_valid_element(i) && acc_i.is_valid_element(i + 1)) {
      const auto idx0 = acc_i.get_multidimensional_index(i);
      const auto idx1 = acc_i.get_multidimensional_index(i + 1);
      const int ni0 = int(idx0[0]);
      const int mi0 = int(idx0[1]);
      if (mi0 < rows_e && (n0 + ni0 + 1) < n_dim
          && int(idx1[1]) == mi0 && int(idx1[0]) == ni0 + 1 && ((n0 + ni0) & 1) == 0) {
        const float cm = HAS_CM ? c_tile[mi0] : 0.0f;
        const float gv = fma(float(s_exp[n0 + ni0]), acc_f[i] + cm, 0.0f);
        const float uv = fma(float(s_exp[n0 + ni0 + 1]), acc_f[i + 1] + cm, 0.0f);
        const uint j = j0 + uint(ni0 >> 1);
        float sw = hrnax_softcap_swiglu(gv, uv, gcap, ucap);
        if constexpr (metal::is_same_v<MidT, half>) {
          sw = clamp(sw, -65504.0f, 65504.0f);
        }
        float act = sw * float(down_su_exp[j]);
        if constexpr (metal::is_same_v<MidT, half>) {
          act = clamp(act, -65504.0f, 65504.0f);
        }
        mid_tile[ulong(mi0) * ulong(inter) + ulong(j)] = MidT(act);
      }
    }
  }
}

// Direct `T8` / `T4` block-scaled INT8-act NAX accumulator (0 barriers, 0 TG SRAM).
// Calls either `proj_epilogue` (`GUMID == false`) or `gumid_epilogue` (`GUMID == true`).
template <int SUB_TM, int TN, int NSG, int BLK_K, bool GUMID, typename TB, typename OutT>
inline void hrnax_i8_blk_direct_tile(
    device int8_t* xi_raw,
    TB B,
    const device float* sx_tile,
    uint sx_stride,
    const device float* c_tile,
    const device half* s_exp,
    const device half* down_su_exp,
    device OutT* out_tile,
    int n0,
    int n_dim,
    int k_dim,
    int rows_e,
    float gcap,
    float ucap) {
  using TA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  TA A(xi_raw, dextents<int32_t, 2>(k_dim, rows_e));
  // Must remain a compile-time constant >= acc_i.get_capacity() (32 covers all SUB_TM<=64 tiles
  // including SUB_TM=8/NSG=1 where MPP pads capacity to 32) so `#pragma unroll` keeps `acc_f`
  // 100% in registers with zero stack spills.
  constexpr int MAX_CAP = 32;
  float acc_f[MAX_CAP];

  if constexpr (BLK_K == 0) {
    constexpr auto desc = matmul2d_descriptor(
        SUB_TM, TN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mB = B.slice(0, n0);
    auto acc_i = op.template get_destination_cooperative_tensor<TA, TB, int32_t>();
    op.run(A, mB, acc_i);
    const uint16_t CAP = acc_i.get_capacity();
    int last_mi = -1;
    float sx_cur = 0.0f;
    #pragma unroll
    for (uint16_t i = 0; i < MAX_CAP; ++i) {
      if (i < CAP && acc_i.is_valid_element(i)) {
        const int mi = int(acc_i.get_multidimensional_index(i)[1]);
        if (mi != last_mi) {
          last_mi = mi;
          sx_cur = (mi < rows_e) ? sx_tile[mi] : 0.0f;
        }
        acc_f[i] = float(acc_i[i]) * sx_cur;
      } else {
        acc_f[i] = 0.0f;
      }
    }
    if constexpr (GUMID) {
      hrnax_i8_blk_gumid_epilogue<true, MAX_CAP>(
          acc_i, acc_f, out_tile, s_exp, down_su_exp, c_tile, n0, n_dim, rows_e, gcap, ucap);
    } else {
      hrnax_i8_blk_proj_epilogue<true, MAX_CAP>(
          acc_i, acc_f, out_tile, s_exp, c_tile, n0, n_dim, rows_e);
    }
  } else {
    constexpr auto desc_mul = matmul2d_descriptor(
        SUB_TM, TN, BLK_K, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mul, execution_simdgroups<NSG>> op_mul;
    auto acc_i = op_mul.template get_destination_cooperative_tensor<TA, TB, int32_t>();
    const uint16_t CAP = acc_i.get_capacity();
    const int n_blocks = k_dim / BLK_K;
    for (int b = 0; b < n_blocks; ++b) {
      const int kb = b * BLK_K;
      auto mA0 = A.slice(kb, 0);
      auto mB0 = B.slice(kb, n0);
      op_mul.run(mA0, mB0, acc_i);
      const device float* sx_b = sx_tile + ulong(b) * ulong(sx_stride);
      int last_mi = -1;
      float sx_cur = 0.0f;
      if (b == 0) {
        #pragma unroll
        for (uint16_t i = 0; i < MAX_CAP; ++i) {
          if (i < CAP && acc_i.is_valid_element(i)) {
            const int mi = int(acc_i.get_multidimensional_index(i)[1]);
            if (mi != last_mi) {
              last_mi = mi;
              sx_cur = (mi < rows_e) ? sx_b[mi] : 0.0f;
            }
            acc_f[i] = float(acc_i[i]) * sx_cur;
          } else {
            acc_f[i] = 0.0f;
          }
        }
      } else {
        #pragma unroll
        for (uint16_t i = 0; i < MAX_CAP; ++i) {
          if (i < CAP && acc_i.is_valid_element(i)) {
            const int mi = int(acc_i.get_multidimensional_index(i)[1]);
            if (mi != last_mi) {
              last_mi = mi;
              sx_cur = (mi < rows_e) ? sx_b[mi] : 0.0f;
            }
            acc_f[i] = fma(float(acc_i[i]), sx_cur, acc_f[i]);
          }
        }
      }
    }
    if constexpr (GUMID) {
      hrnax_i8_blk_gumid_epilogue<true, MAX_CAP>(
          acc_i, acc_f, out_tile, s_exp, down_su_exp, c_tile, n0, n_dim, rows_e, gcap, ucap);
    } else {
      hrnax_i8_blk_proj_epilogue<true, MAX_CAP>(
          acc_i, acc_f, out_tile, s_exp, c_tile, n0, n_dim, rows_e);
    }
  }
}

// Double-buffered TG-staged (`TK = 64` or `128`, `<= 16 KiB` TG SRAM) block-scaled INT8-act NAX
// tile for:
//   - `CODEC == 0`: `T6` (`w_a = w_t6_hi`, `w_b = w_t6_lo`, `HAS_CM = true`)
//   - `CODEC == 1..9`: `Direct-L1` (`w_a = w_exp`, `w_b = dl1_lut`, `HAS_CM = false`,
//                      fast 32w sublane unpack for `CODEC == 9` `dl1_4.5b`).
// Software-pipelined: launches NAX on `wt[ch & 1]` FIRST, stages `wt[(ch + 1) & 1]` while NAX
// runs, and folds `acc_i -> acc_f` AFTER staging so NAX latency is hidden behind weight unpack.
template <int SUB_TM, int TN, int TK, int NSG, int BLK_K, int CODEC, bool GUMID, typename OutT>
inline void hrnax_i8_blk_tg_tile(
    device int8_t* xi_raw,
    const device uint8_t* w_a,
    const device uint8_t* w_b,
    const device float* sx_tile,
    uint sx_stride,
    const device float* c_tile,
    const device half* s_exp,
    const device half* down_su_exp,
    device OutT* out_tile,
    int n0,
    int n_dim,
    int k_dim,
    int rows_e,
    float gcap,
    float ucap,
    threadgroup int8_t* wt,
    uint tid) {
  constexpr int NT = NSG * 32;
  constexpr bool IS_T6 = (CODEC == 0);
  constexpr int CHUNKS_PER_BLK = (BLK_K > 0) ? (BLK_K / TK) : 0;
  constexpr int BLK_MASK = (CHUNKS_PER_BLK > 0) ? (CHUNKS_PER_BLK - 1) : 0;
  using TA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc_mul = matmul2d_descriptor(
      SUB_TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_mac = matmul2d_descriptor(
      SUB_TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<NSG>> op_mul;
  matmul2d<desc_mac, execution_simdgroups<NSG>> op_mac;

  TA A(xi_raw, dextents<int32_t, 2>(k_dim, rows_e));
  auto acc_i = op_mul.template get_destination_cooperative_tensor<TA, TBt, int32_t>();
  const uint16_t CAP = acc_i.get_capacity();
  constexpr int MAX_CAP = 32;
  float acc_f[MAX_CAP];

  const ulong dl1_rb = IS_T6 ? 0ul : hrnax_dl1_nax_row_bytes(CODEC, uint(k_dim));
  const int chunks = k_dim / TK;

  if constexpr (IS_T6) {
    hrnax_t6_stage_chunk<TN, TK, NT>(w_a, w_b, n0, n_dim, k_dim, 0, wt, tid);
  } else if constexpr (CODEC == 9) {
    hrnax_dl1_4p5b_stage_chunk_fast<TN, TK, NT>(w_a, w_b, n0, n_dim, dl1_rb, 0, wt, tid);
  } else {
    hrnax_dl1_stage_chunk<TN, TK, NT, CODEC>(w_a, w_b, n0, n_dim, dl1_rb, 0, wt, tid);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int ch = 0; ch < chunks; ++ch) {
    // 1. Issue NAX on already-staged `wt[ch & 1]` FIRST.
    TBt B(wt + (ch & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
    auto mA = A.slice(ch * TK, 0);
    if constexpr (BLK_K == 0) {
      if (ch == 0) {
        op_mul.run(mA, B, acc_i);
      } else {
        op_mac.run(mA, B, acc_i);
      }
    } else if constexpr (CHUNKS_PER_BLK == 1) {
      op_mul.run(mA, B, acc_i);
    } else {
      if ((ch & BLK_MASK) == 0) {
        op_mul.run(mA, B, acc_i);
      } else {
        op_mac.run(mA, B, acc_i);
      }
    }

    // 2. Stage next chunk into the other TG buffer while NAX executes.
    if (ch + 1 < chunks) {
      threadgroup int8_t* wt_next = wt + ((ch + 1) & 1) * TN * TK;
      if constexpr (IS_T6) {
        hrnax_t6_stage_chunk<TN, TK, NT>(w_a, w_b, n0, n_dim, k_dim, ch + 1, wt_next, tid);
      } else if constexpr (CODEC == 9) {
        hrnax_dl1_4p5b_stage_chunk_fast<TN, TK, NT>(w_a, w_b, n0, n_dim, dl1_rb, ch + 1, wt_next, tid);
      } else {
        hrnax_dl1_stage_chunk<TN, TK, NT, CODEC>(w_a, w_b, n0, n_dim, dl1_rb, ch + 1, wt_next, tid);
      }
    }

    // 3. Fold completed block `acc_i -> acc_f` AFTER staging (NAX latency hidden!).
    if constexpr (BLK_K > 0) {
      const bool fold_now = (CHUNKS_PER_BLK == 1) || ((ch & BLK_MASK) == BLK_MASK);
      if (fold_now) {
        const int b = ch / CHUNKS_PER_BLK;
        const device float* sx_b = sx_tile + ulong(b) * ulong(sx_stride);
        int last_mi = -1;
        float sx_cur = 0.0f;
        if (b == 0) {
          #pragma unroll
          for (uint16_t i = 0; i < MAX_CAP; ++i) {
            if (i < CAP && acc_i.is_valid_element(i)) {
              const int mi = int(acc_i.get_multidimensional_index(i)[1]);
              if (mi != last_mi) {
                last_mi = mi;
                sx_cur = (mi < rows_e) ? sx_b[mi] : 0.0f;
              }
              acc_f[i] = float(acc_i[i]) * sx_cur;
            } else {
              acc_f[i] = 0.0f;
            }
          }
        } else {
          #pragma unroll
          for (uint16_t i = 0; i < MAX_CAP; ++i) {
            if (i < CAP && acc_i.is_valid_element(i)) {
              const int mi = int(acc_i.get_multidimensional_index(i)[1]);
              if (mi != last_mi) {
                last_mi = mi;
                sx_cur = (mi < rows_e) ? sx_b[mi] : 0.0f;
              }
              acc_f[i] = fma(float(acc_i[i]), sx_cur, acc_f[i]);
            }
          }
        }
      }
    }

    // 4. Sync `wt_next` before next iteration consumes it.
    if (ch + 1 < chunks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if constexpr (BLK_K == 0) {
    int last_mi = -1;
    float sx_cur = 0.0f;
    #pragma unroll
    for (uint16_t i = 0; i < MAX_CAP; ++i) {
      if (i < CAP && acc_i.is_valid_element(i)) {
        const int mi = int(acc_i.get_multidimensional_index(i)[1]);
        if (mi != last_mi) {
          last_mi = mi;
          sx_cur = (mi < rows_e) ? sx_tile[mi] : 0.0f;
        }
        acc_f[i] = float(acc_i[i]) * sx_cur;
      } else {
        acc_f[i] = 0.0f;
      }
    }
  }

  if constexpr (GUMID) {
    hrnax_i8_blk_gumid_epilogue<IS_T6, MAX_CAP>(
        acc_i, acc_f, out_tile, s_exp, down_su_exp, c_tile, n0, n_dim, rows_e, gcap, ucap);
  } else {
    hrnax_i8_blk_proj_epilogue<IS_T6, MAX_CAP>(
        acc_i, acc_f, out_tile, s_exp, c_tile, n0, n_dim, rows_e);
  }
}
