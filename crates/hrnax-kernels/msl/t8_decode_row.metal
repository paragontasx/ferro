// From-scratch T8 per-row scaled vectorized SIMD decode/verify kernel (and HwClass::Simd prefill).
//
// 8 lanes/output (16 outputs/TG), coalesced 128 B (uint4) int8_t weight loads across K.
// Calls shared hrnax_t8_decode_tile helper -> 0-ULP byte-identical to hrnax_t8_decode_multi
// and across arbitrary M (M=1 == M=2 == M=4 == M=7 == M=8 == M=16 == M=65).
//
// Templates: K_DIM (multiple of 128), ROWS (1/2/4/8/16), OutT (float/bfloat16_t/float16_t)
// Inputs: x (F16, [M, K]), c (F32, [M]), w (U8 raw int8_t, [N, K]), s (F16, [N]),
//         m_dim (I32 scalar), n_dim (I32 scalar)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/16) * 128, ceil(M/ROWS), 1], group = [128, 1, 1]

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}

hrnax_t8_decode_tile<K_DIM, ROWS, OutT>(
    x,
    c,
    w,
    s,
    uint(m_dim),
    uint(n_dim),
    row_base,
    threadgroup_position_in_grid.x,
    simdgroup_index_in_threadgroup,
    thread_index_in_simdgroup,
    out);
