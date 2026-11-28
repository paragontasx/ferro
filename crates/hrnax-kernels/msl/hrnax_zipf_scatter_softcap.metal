// Clean-room Zipf head prefill epilogue: gathers (t8_raw, t4_raw) from sorted T8/T4 outputs,
// applies optional FP32 tanh softcap, and scatters to out[m * keep_dim + perm[r]].
//
// Templates: OutT (float / bfloat16_t / float16_t)
// Inputs: t8_raw (F32, [M, N8]), t4_raw (F32, [M, N4]), perm (U32, [N8 + N4]),
//         n8_dim (I32), n4_dim (I32), keep_dim (I32), cap (F32), m_dim (I32)
// Output: out (OutT, [M, keep_dim])
// Launch: grid = [ceil((N8 + N4) / 256) * 256, M, 1], group = [256, 1, 1]

const uint r = threadgroup_position_in_grid.x * 256u + thread_index_in_threadgroup;
const uint m = threadgroup_position_in_grid.y;
const uint n8_u = uint(n8_dim);
const uint n4_u = uint(n4_dim);
const uint total = n8_u + n4_u;
if (m >= uint(m_dim) || r >= total) {
  return;
}
const uint vid = perm[r];
const uint keep_u = uint(keep_dim);
if (vid >= keep_u) {
  return;
}
float v = (r < n8_u)
    ? t8_raw[ulong(m) * ulong(n8_u) + ulong(r)]
    : t4_raw[ulong(m) * ulong(n4_u) + ulong(r - n8_u)];
if (cap > 0.0f) {
  v = metal::precise::tanh(v / cap) * cap;
}
out[ulong(m) * ulong(keep_u) + ulong(vid)] = OutT(v);
