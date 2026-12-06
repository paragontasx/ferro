// Decode-Once Stage A: unpack 16x16 EXL3/EXLR8 trellis tiles into transposed W_T[N, K] (half or uint8_t E4M3).
// Template params: K_BPW, CB (0=mul1, 1=mcg, 2=mul1_e4m3, 3=mcg_e4m3), OUT_FP8 (0=half, 1=uint8_t)

const uint tg_x = threadgroup_position_in_grid.x;
const uint ti = threadgroup_position_in_grid.y;
const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;

const uint ot = uint(out_dim) >> 4;
const uint to = tg_x * 4u + sg;
const uint it = uint(in_dim) >> 4;

if (ti < it && to < ot) {
  constexpr uint N_WORDS = uint(8 * K_BPW);
  const ulong tile_idx = ulong(ti) * ulong(ot) + ulong(to);
  const device uint* tile_u32 = trellis + tile_idx * ulong(N_WORDS);

  ushort cws[8];
  exl3_extract_lane8_cws<K_BPW>(tile_u32, q, cws);

  const uint r0 = (q & 3u) * 2u;
  const uint c0 = q >> 2;

  const half2 w01 = exl3_decode_cw_f16x2<CB & 1>(uint(cws[0]), uint(cws[1]));
  const half2 w23 = exl3_decode_cw_f16x2<CB & 1>(uint(cws[2]), uint(cws[3]));
  const half2 w45 = exl3_decode_cw_f16x2<CB & 1>(uint(cws[4]), uint(cws[5]));
  const half2 w67 = exl3_decode_cw_f16x2<CB & 1>(uint(cws[6]), uint(cws[7]));

  if constexpr (OUT_FP8 == 1) {
    threadgroup uint8_t tg_u8[4][16][20];
    tg_u8[sg][c0][r0] = exl3_f16_to_e4m3_u8(w01.x);
    tg_u8[sg][c0][r0 + 1u] = exl3_f16_to_e4m3_u8(w01.y);
    tg_u8[sg][c0][r0 + 8u] = exl3_f16_to_e4m3_u8(w23.x);
    tg_u8[sg][c0][r0 + 9u] = exl3_f16_to_e4m3_u8(w23.y);
    tg_u8[sg][c0 + 8u][r0] = exl3_f16_to_e4m3_u8(w45.x);
    tg_u8[sg][c0 + 8u][r0 + 1u] = exl3_f16_to_e4m3_u8(w45.y);
    tg_u8[sg][c0 + 8u][r0 + 8u] = exl3_f16_to_e4m3_u8(w67.x);
    tg_u8[sg][c0 + 8u][r0 + 9u] = exl3_f16_to_e4m3_u8(w67.y);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint col_idx = q >> 1;
    const uint half_row = q & 1u;
    const uint out_row = to * 16u + col_idx;
    const uint in_col = ti * 16u + half_row * 8u;
    const ulong dst_off = ulong(out_row) * ulong(in_dim) + ulong(in_col);
    const threadgroup uint* src_u32 = (const threadgroup uint*)(&tg_u8[sg][col_idx][half_row * 8u]);
    device uint* dst_u32 = (device uint*)(w_t + dst_off);
    dst_u32[0] = src_u32[0];
    dst_u32[1] = src_u32[1];
  } else {
    threadgroup half tg_f16[4][16][18];
    tg_f16[sg][c0][r0] = w01.x;
    tg_f16[sg][c0][r0 + 1u] = w01.y;
    tg_f16[sg][c0][r0 + 8u] = w23.x;
    tg_f16[sg][c0][r0 + 9u] = w23.y;
    tg_f16[sg][c0 + 8u][r0] = w45.x;
    tg_f16[sg][c0 + 8u][r0 + 1u] = w45.y;
    tg_f16[sg][c0 + 8u][r0 + 8u] = w67.x;
    tg_f16[sg][c0 + 8u][r0 + 9u] = w67.y;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint col_idx = q >> 1;
    const uint half_row = q & 1u;
    const uint out_row = to * 16u + col_idx;
    const uint in_col = ti * 16u + half_row * 8u;
    const ulong dst_off = ulong(out_row) * ulong(in_dim) + ulong(in_col);
    const threadgroup half4* src_h4 = (const threadgroup half4*)(&tg_f16[sg][col_idx][half_row * 8u]);
    device half4* dst_h4 = (device half4*)(w_t + dst_off);
    dst_h4[0] = src_h4[0];
    dst_h4[1] = src_h4[1];
  }
}
