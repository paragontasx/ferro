// conv_transpose1d_poly: clean-room polyphase simdgroup_matrix 8x8 tiled ConvTranspose1d
// [C_in, T_in] -> [C_out, T_out] (groups == 1, dilation == 1, FP32 accumulation).
// Weight w is pre-repacked into polyphase layout [stride, max_taps, C_out, C_in] where
// for phase r in 0..stride and tap j in 0..max_taps, k = ((r + padding) % stride) + j * stride.
// Threadgroup: 128 threads (4 simdgroups arranged 2x2) covering a 32x64 (C_out x Q_out) tile
// for one phase r = threadgroup_position_in_grid.z, writing to = (q_base + n) * stride + r.
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;

const uint q_base = threadgroup_position_in_grid.x * 64u;
const uint co_base = threadgroup_position_in_grid.y * 32u;
const uint r = threadgroup_position_in_grid.z;

const uint u_cin = uint(c_in);
const uint u_cout = uint(c_out);
const uint u_tin = uint(t_in);
const uint u_tout = uint(t_out);
const uint u_stride = uint(stride);
const uint u_taps = uint(max_taps);
const int i_tin = int(t_in);
const int q_shift = int(r + uint(padding)) / int(u_stride);

// Shared memory (13 KiB): As[32][36] + Bs[32][68], reused as Cs[32][64] in epilogue.
threadgroup float smem[3328];
threadgroup float* As = smem;
threadgroup float* Bs = smem + 1152u;

simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

const bool full_co = (co_base + 32u) <= u_cout;
const size_t r_w_base = size_t(r) * size_t(u_taps) * size_t(u_cout) * size_t(u_cin);

for (uint j = 0u; j < u_taps; ++j) {
  const size_t w_tap_base = r_w_base + size_t(j) * size_t(u_cout) * size_t(u_cin);
  const int ti_base = int(q_base) + q_shift - int(j);
  const bool full_ti = (ti_base >= 0) && (ti_base + 64 <= i_tin);

  for (uint ci0 = 0u; ci0 < u_cin; ci0 += 32u) {
    const bool full_ci = (ci0 + 32u) <= u_cin;

    if (full_co && full_ci) {
      for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint m = idx >> 5u;
        const uint kk = idx & 31u;
        As[m * 36u + kk] =
            float(w[w_tap_base + size_t(co_base + m) * size_t(u_cin) + size_t(ci0 + kk)]);
      }
    } else {
      for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint m = idx >> 5u;
        const uint kk = idx & 31u;
        const uint co = co_base + m;
        const uint ci = ci0 + kk;
        float v = 0.0f;
        if (co < u_cout && ci < u_cin) {
          v = float(w[w_tap_base + size_t(co) * size_t(u_cin) + size_t(ci)]);
        }
        As[m * 36u + kk] = v;
      }
    }

    if (full_ci && full_ti) {
      for (uint idx = tid; idx < 2048u; idx += 128u) {
        const uint kk = idx >> 6u;
        const uint n = idx & 63u;
        Bs[kk * 68u + n] =
            float(x[size_t(ci0 + kk) * size_t(u_tin) + size_t(ti_base + int(n))]);
      }
    } else {
      for (uint idx = tid; idx < 2048u; idx += 128u) {
        const uint kk = idx >> 6u;
        const uint n = idx & 63u;
        const uint ci = ci0 + kk;
        const int ti = ti_base + int(n);
        float v = 0.0f;
        if (ci < u_cin && ti >= 0 && ti < i_tin) {
          v = float(x[size_t(ci) * size_t(u_tin) + size_t(ti)]);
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
  const uint to = (q_base + n) * u_stride + r;
  if (co < u_cout && to < u_tout) {
    float val = smem[m * 64u + n];
    if (HAS_BIAS) {
      val += float(bias[co]);
    }
    out[size_t(co) * size_t(u_tout) + size_t(to)] = static_cast<OutT>(val);
  }
}
