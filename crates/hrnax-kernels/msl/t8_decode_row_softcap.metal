// From-scratch T8 per-row scaled vectorized SIMD decode/verify kernel with fused column cut
// and FP32 tanh logit softcapping (`tanh(v / cap) * cap` for columns `0..keep_dim`).
// Strictly 0-ULP byte-identical to `hrnax_t8_decode_row` followed by `ik_softcap_cut`,
// eliminating the full-vocab intermediate buffer and 1.6 MB/row DRAM round-trip.
//
// Templates: K_DIM (multiple of 128), ROWS (1/2/4/8/16), OutT (float/bfloat16_t/float16_t)
// Inputs: x (F16, [M, K]), c (F32, [M]), w (U8 raw int8_t, [N, K]), s (F16, [N]),
//         m_dim (I32 scalar), keep_dim (I32 scalar), cap (F32 scalar)
// Output: out (OutT, [M, keep_dim])
// Launch: grid = [ceil(keep_dim/16) * 128, ceil(M/ROWS), 1], group = [128, 1, 1]

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}

hrnax_t8_decode_tile_softcap<K_DIM, ROWS, OutT>(
    x,
    c,
    w,
    s,
    uint(m_dim),
    uint(keep_dim),
    cap,
    row_base,
    threadgroup_position_in_grid.x,
    simdgroup_index_in_threadgroup,
    thread_index_in_simdgroup,
    out);
