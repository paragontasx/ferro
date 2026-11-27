// router_split_half: written for hivengine. Vectorized split of router input x [rows, IN]
// into 2 half planes [2, rows, IN] for dynamic_extent NAX router_logits_nax.
// Templates: XT (float, half or bfloat)
// Inputs: x (XT, [len]), len (U32, multiple of 4)
// Output: planes (F16, [2, len])
// Launch: grid = [len / 4, 1, 1], group = [256, 1, 1]

const uint i4 = thread_position_in_grid.x;
const uint base = i4 * 4u;
if (base >= len) {
  return;
}
const ulong plane = ulong(len);
const vec<XT, 4> xv = *(const device vec<XT, 4>*)(x + base);
const float4 r = float4(float(xv.x), float(xv.y), float(xv.z), float(xv.w));
const half4 p0 = half4(r);
*(device half4*)(planes + base) = p0;
const float4 p0f = float4(p0);
const float4 rem = metal::select(r - p0f, float4(0.0f), !metal::isfinite(p0f));
*(device half4*)(planes + plane + base) = half4(rem);
