// Gate N0 weight probe: decodes one NVFP4 / MXFP8 matrix [n_dim, k_dim] through the exact helper
// functions the kernels use and writes every weight three ways, for bit-exact checks:
//   dot (F32): the FP32 value the decode/verify dot path multiplies (code x scale; NVFP4 without g),
//   th (F16) / tb (BF16): the threadgroup tile values of the prefill path (NVFP4: code x scale;
//   MXFP8: code x 2^(e - e_row)).
// Inputs: w (U8), sc (U8), rexp (U8, [n_dim]; MXFP8 only, ignored for NVFP4), n_dim, k_dim (I32)
// Outputs: dot (F32, [n, k]), th (F16, [n, k]), tb (BF16, [n, k])
// Launch: grid = [k_dim / 32, n_dim, 1], group = [min(k_dim/32, 64), 1, 1]; one thread per 32 weights.

const uint seg = thread_position_in_grid.x;
const uint n = thread_position_in_grid.y;
if (n >= uint(n_dim) || seg * 32u >= uint(k_dim)) {
  return;
}
const uint k0 = seg * 32u;
const ulong K = ulong(k_dim);
#if N0_FMT == 1
const device uint8_t* w_row = w + ulong(n) * (K / 2ul);
const device uint8_t* s_row = sc + ulong(n) * (K / 16ul);
const uint e_row = 0u;
// Dot path: decode as the row kernels do (tiny code x tiny scale x 2^22).
{
  const uint4 raw = *reinterpret_cast<const device uint4*>(w_row + k0 / 2u);
  const ushort scv = *reinterpret_cast<const device ushort*>(s_row + k0 / 16u);
  const float s0 = float(n0_e4m3_tiny_h(uint(scv) & 0xFFu));
  const float s1 = float(n0_e4m3_tiny_h(uint(scv) >> 8));
  const uint words[4] = {raw.x, raw.y, raw.z, raw.w};
  for (uint i = 0u; i < 4u; ++i) {
    half2 d[4];
    n0_e2m1_word(words[i], d);
    const float s = (i < 2u) ? s0 : s1;
    for (uint j = 0u; j < 4u; ++j) {
      dot[ulong(n) * K + k0 + 8u * i + j] = (float(d[j].x) * s) * 4194304.0f;
      dot[ulong(n) * K + k0 + 8u * i + j + 4u] = (float(d[j].y) * s) * 4194304.0f;
    }
  }
}
#else
const device uint8_t* w_row = w + ulong(n) * K;
const device uint8_t* s_row = sc + ulong(n) * (K / 32ul);
const uint e_row = uint(rexp[n]);
{
  const float s = n0_e8m0_fold(uint(s_row[k0 / 32u]));
  for (uint i = 0u; i < 8u; ++i) {
    const uint word = *reinterpret_cast<const device uint*>(w_row + k0 + 4u * i);
    half2 d[2];
    n0_e4m3_word(word, d);
    dot[ulong(n) * K + k0 + 4u * i + 0u] = float(d[0].x) * s;
    dot[ulong(n) * K + k0 + 4u * i + 2u] = float(d[0].y) * s;
    dot[ulong(n) * K + k0 + 4u * i + 1u] = float(d[1].x) * s;
    dot[ulong(n) * K + k0 + 4u * i + 3u] = float(d[1].y) * s;
  }
}
#endif
{
  uint4 o[4];
  n0_tile_seg32<half>(w_row, s_row, e_row, k0, o);
  device uint4* dst = reinterpret_cast<device uint4*>(th + ulong(n) * K + k0);
  for (uint i = 0u; i < 4u; ++i) {
    dst[i] = o[i];
  }
}
{
  uint4 o[4];
  n0_tile_seg32<bfloat>(w_row, s_row, e_row, k0, o);
  device uint4* dst = reinterpret_cast<device uint4*>(tb + ulong(n) * K + k0);
  for (uint i = 0u; i < 4u; ++i) {
    dst[i] = o[i];
  }
}
