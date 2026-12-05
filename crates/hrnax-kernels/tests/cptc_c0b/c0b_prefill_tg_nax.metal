// Clean-room Direct-L1 Vector Trellis double-buffered TG int8_t Metal 4 NAX prefill kernel.
// Templates: TM (64), TN (32 or 64), TK (64), NSG (4), B_BITS (2/3/4), MODE (0=V2_L12, 1=V4_L11)
// Inputs: x (F16 [M, K]), w (U8 [N, K*B/8]), s (F16 [N]), lut_i8 (U8 8 KiB), m_dim (I32), n_dim (I32), k_dim (I32)
// Output: out (F32 [M, N])
// Launch: grid = [ceil(N/TN) * NSG * 32, ceil(M/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}

threadgroup int8_t wt[2 * TN * TK];

using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TBt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;

TA A(const_cast<device half*>(x), dextents<int32_t, 2>(k_dim, m_dim));
auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  acc[i] = 0.0f;
}

constexpr uint SEGS_PER_ROW = uint(TK / 16);
constexpr uint TOTAL_SEGS = uint(TN) * SEGS_PER_ROW;
constexpr uint NT = uint(NSG * 32);
const ulong row_bytes = ulong(k_dim) * ulong(B_BITS) / 8ul;
const uint tid = thread_index_in_threadgroup;
const int chunks = k_dim / TK;

for (uint seg_id = tid; seg_id < TOTAL_SEGS; seg_id += NT) {
  const uint r = seg_id / SEGS_PER_ROW;
  const uint kseg = seg_id - r * SEGS_PER_ROW;
  const int n = n0 + int(r);
  threadgroup uint4* d4 =
      reinterpret_cast<threadgroup uint4*>(wt + r * uint(TK) + kseg * 16u);
  if (n < n_dim) {
    *d4 = dl1_decode_seg16_i8<B_BITS, MODE>(w + ulong(n) * row_bytes, kseg * 16u, lut_i8);
  } else {
    *d4 = uint4(0u);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int ch = 0; ch < chunks; ++ch) {
  if (ch + 1 < chunks) {
    threadgroup int8_t* dst = wt + ((ch + 1) & 1) * TN * TK;
    const uint k_base = uint((ch + 1) * TK);
    for (uint seg_id = tid; seg_id < TOTAL_SEGS; seg_id += NT) {
      const uint r = seg_id / SEGS_PER_ROW;
      const uint kseg = seg_id - r * SEGS_PER_ROW;
      const int n = n0 + int(r);
      threadgroup uint4* d4 =
          reinterpret_cast<threadgroup uint4*>(dst + r * uint(TK) + kseg * 16u);
      if (n < n_dim) {
        *d4 = dl1_decode_seg16_i8<B_BITS, MODE>(w + ulong(n) * row_bytes, k_base + kseg * 16u, lut_i8);
      } else {
        *d4 = uint4(0u);
      }
    }
  }
  TBt B(wt + (ch & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
  auto mA = A.slice(ch * TK, m0);
  op.run(mA, B, acc);
  if (ch + 1 < chunks) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

TC C(out, dextents<int32_t, 2>(n_dim, m_dim));
auto mC = C.slice(n0, m0);
#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  if (acc.is_valid_element(i)) {
    const auto idx = acc.get_multidimensional_index(i);
    const int ni = n0 + int(idx[0]);
    const int mi = m0 + int(idx[1]);
    if (ni < n_dim && mi < m_dim) {
      acc[i] = float(s[ni]) * acc[i];
    }
  }
}
acc.store(mC);
