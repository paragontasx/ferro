// High-occupancy Split-K dense trellis GEMV/GEMM (0 B TG memory, 0 barriers, 0-ULP M=1==M=8).
// Each SIMDgroup owns ONE 16-column output tile (`to`), 4 SGs per TG = 64 columns per TG.
// Template params: K_BPW, CB, M_ROWS (1..=8), K_SPLITS
// Inputs: x_rot (F32 [M_ROWS, in_dim]), trellis (U32 [...]), in_dim (I32), out_dim (I32)
// Outputs: part (F32 [K_SPLITS, M_ROWS, out_dim])
// Launch: grid = [(out_dim/64) * 128, K_SPLITS, 1], group = [128, 1, 1]

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;
const uint to = threadgroup_position_in_grid.x * 4u + sg;
const uint k_split = threadgroup_position_in_grid.y;

const uint it = uint(in_dim) >> 4;
const uint ot = uint(out_dim) >> 4;
if (to >= ot) {
  return;
}

const uint tiles_per_split = (it + uint(K_SPLITS) - 1u) / uint(K_SPLITS);
const uint ti_start = k_split * tiles_per_split;
const uint ti_end = min(it, ti_start + tiles_per_split);

const uint r0 = (q & 3u) * 2u;
const uint c0 = q >> 2;
constexpr uint N_WORDS = uint(8 * K_BPW);

float acc0[M_ROWS];
float acc1[M_ROWS];
#pragma unroll
for (int r = 0; r < M_ROWS; ++r) {
  acc0[r] = 0.0f;
  acc1[r] = 0.0f;
}

for (uint ti = ti_start; ti < ti_end; ++ti) {
  const ulong tile_idx = ulong(ti) * ulong(ot) + ulong(to);
  const device uint* tile_u32 = trellis + tile_idx * ulong(N_WORDS);

  ushort cws[8];
  exl3_extract_lane8_cws<K_BPW>(tile_u32, q, cws);

  const half2 w01 = exl3_decode_cw_f16x2<CB>(uint(cws[0]), uint(cws[1]));
  const half2 w23 = exl3_decode_cw_f16x2<CB>(uint(cws[2]), uint(cws[3]));
  const half2 w45 = exl3_decode_cw_f16x2<CB>(uint(cws[4]), uint(cws[5]));
  const half2 w67 = exl3_decode_cw_f16x2<CB>(uint(cws[6]), uint(cws[7]));

  const uint x_base = ti * 16u + r0;
  #pragma unroll
  for (int r = 0; r < M_ROWS; ++r) {
    const ulong rx = ulong(r) * ulong(in_dim) + ulong(x_base);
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

const ulong split_stride = ulong(M_ROWS) * ulong(out_dim);
#pragma unroll
for (int r = 0; r < M_ROWS; ++r) {
  float v0 = acc0[r];
  float v1 = acc1[r];
  v0 += simd_shuffle_xor(v0, ushort(1));
  v0 += simd_shuffle_xor(v0, ushort(2));
  v1 += simd_shuffle_xor(v1, ushort(1));
  v1 += simd_shuffle_xor(v1, ushort(2));
  if ((q & 3u) == 0u) {
    const ulong dst_base = ulong(k_split) * split_stride + ulong(r) * ulong(out_dim) + ulong(to * 16u + c0);
    part[dst_base] = v0;
    part[dst_base + 8ul] = v1;
  }
}
