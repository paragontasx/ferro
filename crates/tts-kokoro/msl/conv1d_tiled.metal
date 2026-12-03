// conv1d_tiled: clean-room simdgroup_matrix 8x8 tiled Conv1d [C_in, T_in] -> [C_out, T_out]
// (groups == 1, zero padding, FP32 accumulation, optional bias).
// Threadgroup: 128 threads (4 simdgroups arranged 2x2) covering a 32x32 (C_out x T_out) tile.
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;

const uint to_base = threadgroup_position_in_grid.x * 32u;
const uint co_base = threadgroup_position_in_grid.y * 32u;

threadgroup float As[32][16];
threadgroup float Bs[16][32];
threadgroup float Cs[32][32];

simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

const uint u_cin = uint(c_in);
const uint u_cout = uint(c_out);
const uint u_tin = uint(t_in);
const uint u_tout = uint(t_out);
const uint u_k = uint(k_size);
const uint u_stride = uint(stride);
const uint u_dil = uint(dilation);
const int i_pad = int(pad_left);
const int i_tin = int(t_in);

for (uint kt = 0u; kt < u_k; ++kt) {
  const int k_off = int(kt * u_dil) - i_pad;
  for (uint ci0 = 0u; ci0 < u_cin; ci0 += 16u) {
    for (uint idx = tid; idx < 512u; idx += 128u) {
      const uint m = idx >> 4u;
      const uint kk = idx & 15u;
      const uint co = co_base + m;
      const uint ci = ci0 + kk;
      float v = 0.0f;
      if (co < u_cout && ci < u_cin) {
        v = float(w[(size_t(co) * size_t(u_cin) + size_t(ci)) * size_t(u_k) + size_t(kt)]);
      }
      As[m][kk] = v;
    }
    for (uint idx = tid; idx < 512u; idx += 128u) {
      const uint kk = idx >> 5u;
      const uint n = idx & 31u;
      const uint ci = ci0 + kk;
      const uint to = to_base + n;
      float v = 0.0f;
      if (ci < u_cin && to < u_tout) {
        const int src = int(to * u_stride) + k_off;
        if (src >= 0 && src < i_tin) {
          v = float(x[size_t(ci) * size_t(u_tin) + size_t(src)]);
        }
      }
      Bs[kk][n] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0u; ks < 16u; ks += 8u) {
      simdgroup_matrix<float, 8, 8> ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, &As[sg_m * 16u][ks], 16u);
      simdgroup_load(ma1, &As[sg_m * 16u + 8u][ks], 16u);
      simdgroup_load(mb0, &Bs[ks][sg_n * 16u], 32u);
      simdgroup_load(mb1, &Bs[ks][sg_n * 16u + 8u], 32u);
      simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
      simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
      simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
      simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

simdgroup_store(acc00, &Cs[sg_m * 16u][sg_n * 16u], 32u);
simdgroup_store(acc01, &Cs[sg_m * 16u][sg_n * 16u + 8u], 32u);
simdgroup_store(acc10, &Cs[sg_m * 16u + 8u][sg_n * 16u], 32u);
simdgroup_store(acc11, &Cs[sg_m * 16u + 8u][sg_n * 16u + 8u], 32u);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint idx = tid; idx < 1024u; idx += 128u) {
  const uint m = idx >> 5u;
  const uint n = idx & 31u;
  const uint co = co_base + m;
  const uint to = to_base + n;
  if (co < u_cout && to < u_tout) {
    float val = Cs[m][n];
    if (HAS_BIAS) {
      val += float(bias[co]);
    }
    out[size_t(co) * size_t(u_tout) + size_t(to)] = static_cast<OutT>(val);
  }
}
