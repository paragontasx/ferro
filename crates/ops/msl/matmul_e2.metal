// matmul_e2: written for hivengine. Reference one-simdgroup-per-output kernel.
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint o = thread_position_in_grid.x / 32u;
const uint g = thread_position_in_grid.y;
const uint r = thread_position_in_grid.z;
if (o >= uint(OUT)) return;
const size_t wb = (size_t(g) * uint(OUT) + o) * uint(IN);
const size_t xb = (size_t(r) * uint(GROUPS) + g) * uint(IN);
float acc = 0.0f;
for (uint i = lane; i < uint(IN); i += 32u) {
  acc += float(w[wb + i]) * float(x[xb + i]);
}
acc = simd_sum(acc);
if (lane == 0u) {
  y[(size_t(r) * uint(GROUPS) + g) * uint(OUT) + o] = static_cast<OutT>(acc);
}
