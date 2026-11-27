// From-scratch exact split of activations into PASSES bfloat planes for the BF16 attention prefill:
// x = p0 + p1 (+ p2) with p0 = bfloat(x), p1 = bfloat(x - p0), p2 = bfloat(x - p0 - p1). Each
// residual is exact in FP32, so 2 planes hold every F16 value exactly (16 >= 11 significant bits)
// and 3 planes every FP32 value (24 bits) barring BF16 underflow of the last plane.
//
// Templates: PASSES (1, 2 or 3), XT (float, half or bfloat)
// Inputs: x (XT, [len]), len (U32)
// Output: planes (BF16, [PASSES, len])
// Launch: grid = [len, 1, 1]

const uint i = thread_position_in_grid.x;
if (i >= len) {
  return;
}
float r = float(x[i]);
const bfloat p0 = bfloat(r);
planes[i] = p0;
if (PASSES >= 2) {
  r = r - float(p0);
  const bfloat p1 = bfloat(r);
  planes[ulong(len) + i] = p1;
  if (PASSES >= 3) {
    r = r - float(p1);
    planes[2ul * ulong(len) + i] = bfloat(r);
  }
}
