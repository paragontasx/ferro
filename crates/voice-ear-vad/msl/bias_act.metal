// bias_act: row-wise bias add + optional activation (0=none, 1=gelu_exact, 2=tanh)
// + optional residual add. FP32 accumulation.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
const uint c = i % uint(d);
float v = float(x[i]) + float(bias[c]);
if (ACT == 1) {
  v = ear_gelu_exact(v);
} else if (ACT == 2) {
  v = metal::tanh(v);
}
if (HAS_RES) {
  v += float(res[i]);
}
out[i] = v;
