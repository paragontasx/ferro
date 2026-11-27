// From-scratch fused su_inv + 2-stage full-row rotation Q(H_128 -> P -> H_128) without RMSNorm.
// Used for wo_ud, standalone project(), and routed() on already-normed activations.
// Strict 0-ULP row invariance (1 threadgroup per row, zero cross-row state).
//
// Templates: K_DIM (multiple of 128, 128..=4096), NUM_SGS (= K_DIM / 128)
// Inputs: x (BF16/F16/F32, [M, K]), su_inv (F16, [K])
// Outputs: y (F16, [M, K]), c_out (F32, [M])
// Launch: grid = [M * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1]

threadgroup float tg[K_DIM];
hrnax_hfull_only_row<K_DIM, NUM_SGS>(
    x,
    su_inv,
    y,
    c_out,
    threadgroup_position_in_grid.x,
    simdgroup_index_in_threadgroup,
    thread_index_in_simdgroup,
    tg);
