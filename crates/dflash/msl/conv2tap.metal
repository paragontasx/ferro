// ds_conv2tap: written for hivengine. One side of the
// drafter's two-tap grouped conv over a block's rows: coef = BF16(base + delta); out = BF16(coef0 * x_t); for t >= 1
// out = BF16(out + BF16(coef1 * x_{t-1})). Tap 1 reads zero at row 0 (the shift stays inside the block). With RESID
// the residual add follows: out = BF16(res + out) (the same rounding as ops' add).
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
const uint hid = uint(hidden);
if (i >= uint(rows) * hid) return;
const uint t = i / hid;
const uint ch = i % hid;
const uint groups = hid / uint(group);
const uint g = ch / uint(group);
const uint per_row = 4u * groups;
const uint sd = uint(side);
const float c0 = float(bfloat16_t(float(base[(sd * 2u) * hid + ch]) + float(delta[t * per_row + (sd * 2u) * groups + g])));
float o = float(bfloat16_t(c0 * float(x[size_t(t) * hid + ch])));
const uint t_slot = BATCHED ? (t % uint(slot_rows)) : t;
if (t_slot >= 1u) {
  const float c1 = float(bfloat16_t(float(base[(sd * 2u + 1u) * hid + ch]) + float(delta[t * per_row + (sd * 2u + 1u) * groups + g])));
  const float p = float(bfloat16_t(c1 * float(x[size_t(t - 1u) * hid + ch])));
  o = float(bfloat16_t(o + p));
}
if (RESID) {
  out[i] = bfloat16_t(float(res[i]) + o);
} else {
  out[i] = bfloat16_t(o);
}
