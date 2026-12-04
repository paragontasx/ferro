// Clean-room T6 per-row scaled Metal 4 NAX prefill kernel (double-buffered TG int8_t staging).
//
// Templates: TM (8/16/32/64), TN (64), NSG (1/2/4), OutT (float/bfloat16_t/float16_t)
// Inputs: x (F16, [M, K]), c (F32, [M]), w_hi (U8 [N, K/2]), w_lo (U8 [N, K/4]),
//         s (F16, [N]), m_dim (I32), n_dim (I32), k_dim (I32)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/TN) * NSG * 32, ceil(M/TM), 1], group = [NSG * 32, 1, 1]

const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}

constexpr int TK = 64;
threadgroup int8_t wt[2 * TN * TK];

hrnax_t6_run_nax_tile<TM, TN, TK, NSG, OutT>(
    const_cast<device half*>(x),
    w_hi,
    w_lo,
    out,
    s,
    c,
    m0,
    n0,
    m_dim,
    n_dim,
    k_dim,
    wt,
    thread_index_in_threadgroup);
