// conv1d_tiled: clean-room simdgroup_matrix 8x8 tiled Conv1d [C_in, T_in] -> [C_out, T_out]
// (groups == 1, zero padding, FP32 accumulation, optional bias and fused residual add).
// Weight w is pre-repacked into [K, C_out, C_in] layout for coalesced unit-stride reads.
// Threadgroup: 128 threads (4 simdgroups arranged 2x2) covering a 32x64 (C_out x T_out) tile,
// with 8 accumulators per simdgroup (zero register spill).
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;

const uint to_base = threadgroup_position_in_grid.x * 64u;
const uint co_base = threadgroup_position_in_grid.y * 32u;

const uint u_cin = uint(c_in);
const uint u_cout = uint(c_out);
const uint u_tin = uint(t_in);
const uint u_tout = uint(t_out);
const uint u_k = uint(k_size);
const uint u_stride = uint(stride);
const uint u_dil = uint(dilation);
const int i_pad = int(pad_left);
const int i_tin = int(t_in);

// Shared memory (13 KiB): As[32][36] + Bs[32][68] (or half that in FP16), reused as Cs[32][64].
threadgroup float smem[3328];

simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

const bool full_co = (co_base + 32u) <= u_cout;
const bool full_to = (to_base + 64u) <= u_tout;

if (USE_FP16_MMA) {
  threadgroup half* As = reinterpret_cast<threadgroup half*>(smem);
  threadgroup half* Bs = As + 1152u;  // 32 * 36

  for (uint kt = 0u; kt < u_k; ++kt) {
    const size_t w_kt_base = size_t(kt) * size_t(u_cout) * size_t(u_cin);
    const int k_off = int(kt * u_dil) - i_pad;
    const int src_base = int(to_base) + k_off;
    const bool fast_x =
        (u_stride == 1u) && full_to && (src_base >= 0) && (src_base + 64 <= i_tin);

    for (uint ci0 = 0u; ci0 < u_cin; ci0 += 32u) {
      const bool full_ci = (ci0 + 32u) <= u_cin;

      if (full_co && full_ci) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
          const uint m = idx >> 5u;
          const uint kk = idx & 31u;
          As[m * 36u + kk] =
              half(float(w[w_kt_base + size_t(co_base + m) * size_t(u_cin) + size_t(ci0 + kk)]));
        }
      } else {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
          const uint m = idx >> 5u;
          const uint kk = idx & 31u;
          const uint co = co_base + m;
          const uint ci = ci0 + kk;
          half v = half(0.0f);
          if (co < u_cout && ci < u_cin) {
            v = half(float(w[w_kt_base + size_t(co) * size_t(u_cin) + size_t(ci)]));
          }
          As[m * 36u + kk] = v;
        }
      }

      if (fast_x && full_ci) {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
          const uint kk = idx >> 6u;
          const uint n = idx & 63u;
          Bs[kk * 68u + n] =
              half(float(x[size_t(ci0 + kk) * size_t(u_tin) + size_t(src_base + int(n))]));
        }
      } else {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
          const uint kk = idx >> 6u;
          const uint n = idx & 63u;
          const uint ci = ci0 + kk;
          const uint to = to_base + n;
          half v = half(0.0f);
          if (ci < u_cin && to < u_tout) {
            const int src = int(to * u_stride) + k_off;
            if (src >= 0 && src < i_tin) {
              v = half(float(x[size_t(ci) * size_t(u_tin) + size_t(src)]));
            }
          }
          Bs[kk * 68u + n] = v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint a_row0 = sg_m * 16u;
      const uint b_col0 = sg_n * 32u;
#pragma unroll
      for (uint ks = 0u; ks < 32u; ks += 8u) {
        simdgroup_matrix<half, 8, 8> ma0, ma1;
        simdgroup_matrix<half, 8, 8> mb0, mb1, mb2, mb3;
        simdgroup_load(ma0, As + a_row0 * 36u + ks, 36u);
        simdgroup_load(ma1, As + (a_row0 + 8u) * 36u + ks, 36u);
        simdgroup_load(mb0, Bs + ks * 68u + b_col0, 68u);
        simdgroup_load(mb1, Bs + ks * 68u + b_col0 + 8u, 68u);
        simdgroup_load(mb2, Bs + ks * 68u + b_col0 + 16u, 68u);
        simdgroup_load(mb3, Bs + ks * 68u + b_col0 + 24u, 68u);
        simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
        simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
        simdgroup_multiply_accumulate(acc02, ma0, mb2, acc02);
        simdgroup_multiply_accumulate(acc03, ma0, mb3, acc03);
        simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
        simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        simdgroup_multiply_accumulate(acc12, ma1, mb2, acc12);
        simdgroup_multiply_accumulate(acc13, ma1, mb3, acc13);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
} else {
  threadgroup float* As = smem;
  threadgroup float* Bs = smem + 1152u;

  for (uint kt = 0u; kt < u_k; ++kt) {
    const size_t w_kt_base = size_t(kt) * size_t(u_cout) * size_t(u_cin);
    const int k_off = int(kt * u_dil) - i_pad;
    const int src_base = int(to_base) + k_off;
    const bool fast_x =
        (u_stride == 1u) && full_to && (src_base >= 0) && (src_base + 64 <= i_tin);

    for (uint ci0 = 0u; ci0 < u_cin; ci0 += 32u) {
      const bool full_ci = (ci0 + 32u) <= u_cin;

      if (full_co && full_ci) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
          const uint m = idx >> 5u;
          const uint kk = idx & 31u;
          As[m * 36u + kk] =
              float(w[w_kt_base + size_t(co_base + m) * size_t(u_cin) + size_t(ci0 + kk)]);
        }
      } else {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
          const uint m = idx >> 5u;
          const uint kk = idx & 31u;
          const uint co = co_base + m;
          const uint ci = ci0 + kk;
          float v = 0.0f;
          if (co < u_cout && ci < u_cin) {
            v = float(w[w_kt_base + size_t(co) * size_t(u_cin) + size_t(ci)]);
          }
          As[m * 36u + kk] = v;
        }
      }

      if (fast_x && full_ci) {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
          const uint kk = idx >> 6u;
          const uint n = idx & 63u;
          Bs[kk * 68u + n] =
              float(x[size_t(ci0 + kk) * size_t(u_tin) + size_t(src_base + int(n))]);
        }
      } else {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
          const uint kk = idx >> 6u;
          const uint n = idx & 63u;
          const uint ci = ci0 + kk;
          const uint to = to_base + n;
          float v = 0.0f;
          if (ci < u_cin && to < u_tout) {
            const int src = int(to * u_stride) + k_off;
            if (src >= 0 && src < i_tin) {
              v = float(x[size_t(ci) * size_t(u_tin) + size_t(src)]);
            }
          }
          Bs[kk * 68u + n] = v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint a_row0 = sg_m * 16u;
      const uint b_col0 = sg_n * 32u;
#pragma unroll
      for (uint ks = 0u; ks < 32u; ks += 8u) {
        simdgroup_matrix<float, 8, 8> ma0, ma1;
        simdgroup_matrix<float, 8, 8> mb0, mb1, mb2, mb3;
        simdgroup_load(ma0, As + a_row0 * 36u + ks, 36u);
        simdgroup_load(ma1, As + (a_row0 + 8u) * 36u + ks, 36u);
        simdgroup_load(mb0, Bs + ks * 68u + b_col0, 68u);
        simdgroup_load(mb1, Bs + ks * 68u + b_col0 + 8u, 68u);
        simdgroup_load(mb2, Bs + ks * 68u + b_col0 + 16u, 68u);
        simdgroup_load(mb3, Bs + ks * 68u + b_col0 + 24u, 68u);
        simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
        simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
        simdgroup_multiply_accumulate(acc02, ma0, mb2, acc02);
        simdgroup_multiply_accumulate(acc03, ma0, mb3, acc03);
        simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
        simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        simdgroup_multiply_accumulate(acc12, ma1, mb2, acc12);
        simdgroup_multiply_accumulate(acc13, ma1, mb3, acc13);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

const uint c_row0 = sg_m * 16u;
const uint c_col0 = sg_n * 32u;
simdgroup_store(acc00, smem + c_row0 * 64u + c_col0, 64u);
simdgroup_store(acc01, smem + c_row0 * 64u + c_col0 + 8u, 64u);
simdgroup_store(acc02, smem + c_row0 * 64u + c_col0 + 16u, 64u);
simdgroup_store(acc03, smem + c_row0 * 64u + c_col0 + 24u, 64u);
simdgroup_store(acc10, smem + (c_row0 + 8u) * 64u + c_col0, 64u);
simdgroup_store(acc11, smem + (c_row0 + 8u) * 64u + c_col0 + 8u, 64u);
simdgroup_store(acc12, smem + (c_row0 + 8u) * 64u + c_col0 + 16u, 64u);
simdgroup_store(acc13, smem + (c_row0 + 8u) * 64u + c_col0 + 24u, 64u);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint idx = tid; idx < 2048u; idx += 128u) {
  const uint m = idx >> 6u;
  const uint n = idx & 63u;
  const uint co = co_base + m;
  const uint to = to_base + n;
  if (co < u_cout && to < u_tout) {
    const size_t out_idx = size_t(co) * size_t(u_tout) + size_t(to);
    float val = smem[m * 64u + n];
    if (HAS_BIAS) {
      val += float(bias[co]);
    }
    if (HAS_RESIDUAL) {
      val += float(residual[out_idx]);
    }
    out[out_idx] = static_cast<OutT>(val);
  }
}
