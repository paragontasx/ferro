// attn_decode_simd: written for hivengine. Single-pass register-tiled FP32 SIMD decode /
// tree-verify attention kernel for HD = 128 (`rows = 1..=16`, `F32` / `BF16` / `Q8` KV) using
// packed multi-row, 2-key butterfly reductions (`1.125` shuffles/dot vs `5.0` for `simd_sum`)
// and 4-row parallel softmax (`1` exp/lane).
//
// Strict 0-ULP bit-equality across `rows = 1..=16`, `RT_SG` (`1`, `2`, `4`), and `IK_TREE`:
// every dot product uses the exact same 5-stage `xor 1,2,4,8,16` binary reduction tree, every
// relative-position bias uses the exact same 16-term binary reduction tree, and every 8-key
// softmax sum uses the exact same `((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))` tree.
//
// Templates: QT, DR (1..=16), CHUNK (128 or 256), RT_SG (1, 2, or 4), SINGLE (bool),
//            HAS_G (bool), OutT, plus `StoreT` (float/bfloat) or `IK_Q8` + `QG`.

#pragma clang fp contract(off)

inline uint ik_dsimd_lo(uint p, uint window) {
  return (window > 0u && p + 1u > window) ? p + 1u - window : 0u;
}

inline float ik_dsimd_sum32(float x) {
  x = x + simd_shuffle_xor(x, 1u);
  x = x + simd_shuffle_xor(x, 2u);
  x = x + simd_shuffle_xor(x, 4u);
  x = x + simd_shuffle_xor(x, 8u);
  x = x + simd_shuffle_xor(x, 16u);
  return x;
}

inline float ik_dsimd_sum8(float x) {
  x = x + simd_shuffle_xor(x, 1u);
  x = x + simd_shuffle_xor(x, 2u);
  x = x + simd_shuffle_xor(x, 4u);
  return x;
}

template <int DR, typename RT>
inline float ik_dsimd_rel_bias(
    const device RT* r_row,
    const threadgroup float* rel_tile,
    uint dc) {
  float a[16];
  #pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    a[i] = (i < uint(DR)) ? (float(r_row[i]) * rel_tile[i * 25u + dc]) : 0.0f;
  }
  const float s01 = a[0] + a[1];
  const float s23 = a[2] + a[3];
  const float s45 = a[4] + a[5];
  const float s67 = a[6] + a[7];
  const float s89 = a[8] + a[9];
  const float sab = a[10] + a[11];
  const float scd = a[12] + a[13];
  const float sef = a[14] + a[15];
  return ((s01 + s23) + (s45 + s67)) + ((s89 + sab) + (scd + sef));
}

inline void ik_dsimd_sink(thread float& M, thread float& L, thread float4& o4, float s) {
  if (s > M) {
    const float al = (M == -INFINITY) ? 0.0f : metal::exp(M - s);
    L = L * al;
    o4 = o4 * al;
    M = s;
  }
  L = L + metal::exp(s - M);
}
