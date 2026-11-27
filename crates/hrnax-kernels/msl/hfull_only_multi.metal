// From-scratch batched multi-group full-row rotation Q(H_128 -> P -> H_128) without RMSNorm.
// Fuses HRNAX_HFULL_GROUPS (2 or 3) independent (x_i, su_i) -> (y_i, c_i) groups sharing
// (rows, K_DIM, InT) into one Metal dispatch via threadgroup_position_in_grid.y.
// Calls the exact same hrnax_hfull_only_row helper as hfull_only -> 0-ULP byte-identical.
//
// Header macro: HRNAX_HFULL_GROUPS (2 or 3)
// Templates: K_DIM (multiple of 128, 128..=4096), NUM_SGS (= K_DIM / 128), InT (float/bfloat16_t/float16_t)
// Inputs: x0, su0, x1, su1 [, x2, su2]
// Outputs: y0, c0, y1, c1 [, y2, c2]
// Launch: grid = [M * NUM_SGS * 32, HRNAX_HFULL_GROUPS, 1], group = [NUM_SGS * 32, 1, 1]

const uint g = threadgroup_position_in_grid.y;
const device InT* x_sel;
const device half* su_sel;
device half* y_sel;
device float* c_sel;

if (g == 0u) {
  x_sel = x0;
  su_sel = su0;
  y_sel = y0;
  c_sel = c0;
}
#if HRNAX_HFULL_GROUPS == 2
else {
  x_sel = x1;
  su_sel = su1;
  y_sel = y1;
  c_sel = c1;
}
#elif HRNAX_HFULL_GROUPS == 3
else if (g == 1u) {
  x_sel = x1;
  su_sel = su1;
  y_sel = y1;
  c_sel = c1;
} else {
  x_sel = x2;
  su_sel = su2;
  y_sel = y2;
  c_sel = c2;
}
#endif

threadgroup float tg[K_DIM];
hrnax_hfull_only_row<K_DIM, NUM_SGS>(
    x_sel,
    su_sel,
    y_sel,
    c_sel,
    threadgroup_position_in_grid.x,
    simdgroup_index_in_threadgroup,
    thread_index_in_simdgroup,
    tg);
