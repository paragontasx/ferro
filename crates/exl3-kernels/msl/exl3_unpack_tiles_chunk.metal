// Chunked unpack of 16x16 EXL3/EXLR8 trellis tiles into `half [chunk_out, in_dim]`.
// Template params: K_BPW, CB
// Inputs: trellis (U32), in_dim (I32), total_ot (I32), to_start (I32), chunk_ot (I32)
// Outputs: inner_t (F16 [chunk_ot * 16, in_dim])
// Launch: grid = [ceil(chunk_ot/4) * 128, in_dim / 16, 1], group = [128, 1, 1]

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;
const uint to_rel = threadgroup_position_in_grid.x * 4u + sg;
const uint ti = threadgroup_position_in_grid.y;
const uint it = uint(in_dim) >> 4;

if (ti < it && to_rel < uint(chunk_ot)) {
  constexpr uint N_WORDS = uint(8 * K_BPW);
  const uint to = uint(to_start) + to_rel;
  const ulong tile_idx = ulong(ti) * ulong(total_ot) + ulong(to);
  const device uint* tile_u32 = trellis + tile_idx * ulong(N_WORDS);

  ushort cws[8];
  exl3_extract_lane8_cws<K_BPW>(tile_u32, q, cws);

  const half2 w01 = exl3_decode_cw_f16x2<CB>(uint(cws[0]), uint(cws[1]));
  const half2 w23 = exl3_decode_cw_f16x2<CB>(uint(cws[2]), uint(cws[3]));
  const half2 w45 = exl3_decode_cw_f16x2<CB>(uint(cws[4]), uint(cws[5]));
  const half2 w67 = exl3_decode_cw_f16x2<CB>(uint(cws[6]), uint(cws[7]));

  const uint r0 = (q & 3u) * 2u;
  const uint c0 = q >> 2;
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
  const uint out_row = to_rel * 16u + col_idx;
  const uint in_col = ti * 16u + half_row * 8u;
  const ulong dst_off = ulong(out_row) * ulong(in_dim) + ulong(in_col);
  const threadgroup half4* src_h4 = (const threadgroup half4*)(&tg_f16[sg][col_idx][half_row * 8u]);
  device half4* dst_h4 = (device half4*)(inner_t + dst_off);
  dst_h4[0] = src_h4[0];
  dst_h4[1] = src_h4[1];
}
