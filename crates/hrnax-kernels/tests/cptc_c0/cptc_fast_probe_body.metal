// Gate C0 Run-2 ceiling probe body.
// Templates: K_DIM (multiple of 256), B_BITS (2 or 4), ROWS (1 or 8), OPT (1/2/3/4)
// Inputs: x (F16 [M, K]), w (U8 [N, K*B/8]), s (F16 [N]), m_dim (I32), n_dim (I32)
// Output: out (F32 [M, N])
// Launch: grid = [ceil(N/16)*128, ceil(M/ROWS), 1], group = [128, 1, 1]

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}

constexpr uint FULL_BLOCKS = uint(K_DIM / 256);
constexpr uint K4 = uint(K_DIM / 4);
constexpr ulong ROW_BYTES = ulong(K_DIM) * ulong(B_BITS) / 8ul;
constexpr uint BLK256_BYTES = uint(32 * B_BITS);

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;
const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);

const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, uint(n_dim) - 1u);
const float s_val = (sub_lane == 0u) ? float(s[n_safe]) : 0.0f;

const device uint8_t* w_row = w + ulong(n_safe) * ROW_BYTES;
const device half* x_base = x + ulong(row_base) * ulong(K_DIM);
const uint cnt = min(uint(ROWS), uint(m_dim) - row_base);

float acc[ROWS];
#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  acc[r] = 0.0f;
}

for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
  const device uint* blk_u32 =
      reinterpret_cast<const device uint*>(w_row + ulong(blk) * ulong(BLK256_BYTES));
  const device half4* x4_blk =
      reinterpret_cast<const device half4*>(x_base + blk * 256u + sub_lane * 32u);

  if constexpr (B_BITS == 2) {
    const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
    const uint prev = simd_shuffle(raw.y, prev_lane);
    if constexpr (OPT == 1) {
      const ulong win0 = (ulong(raw.x) << 16) | ulong(prev >> 16);
      const ulong win1 = (ulong(raw.y) << 16) | ulong(raw.x >> 16);
      const half4 w0 = half4(cptc_fast_one<1>(ushort(win0 >> 2)), cptc_fast_one<1>(ushort(win0 >> 4)), cptc_fast_one<1>(ushort(win0 >> 6)), cptc_fast_one<1>(ushort(win0 >> 8)));
      const half4 w1 = half4(cptc_fast_one<1>(ushort(win0 >> 10)), cptc_fast_one<1>(ushort(win0 >> 12)), cptc_fast_one<1>(ushort(win0 >> 14)), cptc_fast_one<1>(ushort(win0 >> 16)));
      const half4 w2 = half4(cptc_fast_one<1>(ushort(win0 >> 18)), cptc_fast_one<1>(ushort(win0 >> 20)), cptc_fast_one<1>(ushort(win0 >> 22)), cptc_fast_one<1>(ushort(win0 >> 24)));
      const half4 w3 = half4(cptc_fast_one<1>(ushort(win0 >> 26)), cptc_fast_one<1>(ushort(win0 >> 28)), cptc_fast_one<1>(ushort(win0 >> 30)), cptc_fast_one<1>(ushort(win0 >> 32)));
      cptc_acc16_h4<ROWS>(x4_blk + 0u, K4, cnt, w0, w1, w2, w3, acc);
      const half4 w4 = half4(cptc_fast_one<1>(ushort(win1 >> 2)), cptc_fast_one<1>(ushort(win1 >> 4)), cptc_fast_one<1>(ushort(win1 >> 6)), cptc_fast_one<1>(ushort(win1 >> 8)));
      const half4 w5 = half4(cptc_fast_one<1>(ushort(win1 >> 10)), cptc_fast_one<1>(ushort(win1 >> 12)), cptc_fast_one<1>(ushort(win1 >> 14)), cptc_fast_one<1>(ushort(win1 >> 16)));
      const half4 w6 = half4(cptc_fast_one<1>(ushort(win1 >> 18)), cptc_fast_one<1>(ushort(win1 >> 20)), cptc_fast_one<1>(ushort(win1 >> 22)), cptc_fast_one<1>(ushort(win1 >> 24)));
      const half4 w7 = half4(cptc_fast_one<1>(ushort(win1 >> 26)), cptc_fast_one<1>(ushort(win1 >> 28)), cptc_fast_one<1>(ushort(win1 >> 30)), cptc_fast_one<1>(ushort(win1 >> 32)));
      cptc_acc16_h4<ROWS>(x4_blk + 4u, K4, cnt, w4, w5, w6, w7, acc);
    } else {
      half4 w0, w1, w2, w3;
      cptc_fast_word_c2<OPT>(raw.x, prev >> 16, w0, w1, w2, w3);
      cptc_acc16_h4<ROWS>(x4_blk + 0u, K4, cnt, w0, w1, w2, w3, acc);
      cptc_fast_word_c2<OPT>(raw.y, raw.x >> 16, w0, w1, w2, w3);
      cptc_acc16_h4<ROWS>(x4_blk + 4u, K4, cnt, w0, w1, w2, w3, acc);
    }
  } else {
    const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
    const uint prev = simd_shuffle(raw.w, prev_lane);
    if constexpr (OPT == 1) {
      const ulong win0 = (ulong(raw.x) << 16) | ulong(prev >> 16);
      const ulong win1 = (ulong(raw.y) << 16) | ulong(raw.x >> 16);
      const ulong win2 = (ulong(raw.z) << 16) | ulong(raw.y >> 16);
      const ulong win3 = (ulong(raw.w) << 16) | ulong(raw.z >> 16);
      const half4 w0 = half4(cptc_fast_one<1>(ushort(win0 >> 4)), cptc_fast_one<1>(ushort(win0 >> 8)), cptc_fast_one<1>(ushort(win0 >> 12)), cptc_fast_one<1>(ushort(win0 >> 16)));
      const half4 w1 = half4(cptc_fast_one<1>(ushort(win0 >> 20)), cptc_fast_one<1>(ushort(win0 >> 24)), cptc_fast_one<1>(ushort(win0 >> 28)), cptc_fast_one<1>(ushort(win0 >> 32)));
      const half4 w2 = half4(cptc_fast_one<1>(ushort(win1 >> 4)), cptc_fast_one<1>(ushort(win1 >> 8)), cptc_fast_one<1>(ushort(win1 >> 12)), cptc_fast_one<1>(ushort(win1 >> 16)));
      const half4 w3 = half4(cptc_fast_one<1>(ushort(win1 >> 20)), cptc_fast_one<1>(ushort(win1 >> 24)), cptc_fast_one<1>(ushort(win1 >> 28)), cptc_fast_one<1>(ushort(win1 >> 32)));
      cptc_acc16_h4<ROWS>(x4_blk + 0u, K4, cnt, w0, w1, w2, w3, acc);
      const half4 w4 = half4(cptc_fast_one<1>(ushort(win2 >> 4)), cptc_fast_one<1>(ushort(win2 >> 8)), cptc_fast_one<1>(ushort(win2 >> 12)), cptc_fast_one<1>(ushort(win2 >> 16)));
      const half4 w5 = half4(cptc_fast_one<1>(ushort(win2 >> 20)), cptc_fast_one<1>(ushort(win2 >> 24)), cptc_fast_one<1>(ushort(win2 >> 28)), cptc_fast_one<1>(ushort(win2 >> 32)));
      const half4 w6 = half4(cptc_fast_one<1>(ushort(win3 >> 4)), cptc_fast_one<1>(ushort(win3 >> 8)), cptc_fast_one<1>(ushort(win3 >> 12)), cptc_fast_one<1>(ushort(win3 >> 16)));
      const half4 w7 = half4(cptc_fast_one<1>(ushort(win3 >> 20)), cptc_fast_one<1>(ushort(win3 >> 24)), cptc_fast_one<1>(ushort(win3 >> 28)), cptc_fast_one<1>(ushort(win3 >> 32)));
      cptc_acc16_h4<ROWS>(x4_blk + 4u, K4, cnt, w4, w5, w6, w7, acc);
    } else {
      half4 w0, w1, w2, w3;
      cptc_fast_word_c4<OPT>(raw.x, prev >> 16, w0, w1);
      cptc_fast_word_c4<OPT>(raw.y, raw.x >> 16, w2, w3);
      cptc_acc16_h4<ROWS>(x4_blk + 0u, K4, cnt, w0, w1, w2, w3, acc);
      cptc_fast_word_c4<OPT>(raw.z, raw.y >> 16, w0, w1);
      cptc_fast_word_c4<OPT>(raw.w, raw.z >> 16, w2, w3);
      cptc_acc16_h4<ROWS>(x4_blk + 4u, K4, cnt, w0, w1, w2, w3, acc);
    }
  }
}

#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  if (r < cnt) {
    float sum = acc[r];
    sum += simd_shuffle_xor(sum, 1u);
    sum += simd_shuffle_xor(sum, 2u);
    sum += simd_shuffle_xor(sum, 4u);
    if (sub_lane == 0u && n < uint(n_dim)) {
      out[ulong(row_base + r) * ulong(n_dim) + ulong(n)] = s_val * sum;
    }
  }
}
