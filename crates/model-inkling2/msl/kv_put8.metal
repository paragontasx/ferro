// kv_put8: written for hivengine. The 8-bit store's write: rows of K and V at positions
// pos0 .. pos0 + n go to store rows (pos - origin) % cap as int8 codes (uint8_t bit patterns) with one FP32 scale per
// group of qg consecutive values: scale = max |x| / 127, code = clamp(rint(x / scale), -127, 127) (0 when the group
// is all zero). One thread per (row, group): a code depends only on its own group's values.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
const uint QG = uint(qg);
const uint W = uint(w);
const uint gpr = W / QG;
const uint r = i / gpr;
const uint gi = i % gpr;
const size_t src0 = size_t(r) * W + size_t(gi) * QG;
const size_t slot = size_t((uint(pos0) + r - uint(origin)) % uint(cap));
const size_t dst0 = slot * W + size_t(gi) * QG;
const size_t si = slot * gpr + gi;
float ak = 0.0f;
float av = 0.0f;
for (uint d = 0; d < QG; ++d) {
  ak = max(ak, fabs(float(k[src0 + d])));
  av = max(av, fabs(float(v[src0 + d])));
}
const float sk = ak / 127.0f;
const float sv = av / 127.0f;
ksc[si] = sk;
vsc[si] = sv;
for (uint d = 0; d < QG; ++d) {
  const float ck = sk > 0.0f ? clamp(rint(float(k[src0 + d]) / sk), -127.0f, 127.0f) : 0.0f;
  const float cv = sv > 0.0f ? clamp(rint(float(v[src0 + d]) / sv), -127.0f, 127.0f) : 0.0f;
  ks[dst0 + d] = as_type<uint8_t>(char(int(ck)));
  vs[dst0 + d] = as_type<uint8_t>(char(int(cv)));
}
