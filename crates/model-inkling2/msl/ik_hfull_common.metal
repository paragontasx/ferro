// Clean-room shared helper for Inkling 2 fused full-row orthogonal rotation
// Q = (I_{NB} x H_128) * P * (I_{NB} x H_128), bit-identical to hrnax-kernels/msl/hfull_helpers.metal.

inline float4 ik_fwht128(float4 v, uint lane) {
  const float a0 = v.x + v.y;
  const float a1 = v.x - v.y;
  const float a2 = v.z + v.w;
  const float a3 = v.z - v.w;
  v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
  #pragma unroll
  for (ushort bit = 1u; bit < 32u; bit <<= 1u) {
    const float4 peer = simd_shuffle_xor(v, bit);
    v = ((lane & bit) == 0u) ? (v + peer) : (peer - v);
  }
  return v * 0.08838834764831845f; // 1 / sqrt(128)
}

template <int K_DIM, int NUM_SGS>
inline void ik_hfull_epilogue(
    float4 xv,
    const device half* su_inv,
    device half* y_row,
    device float* c_ptr,
    uint sg,
    uint lane,
    threadgroup float* tg) {
  constexpr uint NB = uint(NUM_SGS);
  const uint col = sg * 128u + lane * 4u;
  const float4 suv = float4(*reinterpret_cast<const device half4*>(su_inv + col));
  float4 v = xv * suv;

  v = ik_fwht128(v, lane);
  tg[col + 0u] = v.x;
  tg[col + 1u] = v.y;
  tg[col + 2u] = v.z;
  tg[col + 3u] = v.w;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float head_val = (lane < NB) ? tg[lane] : 0.0f;
    const float row_sum = simd_sum(head_val);
    if (lane == 0u) {
      *c_ptr = 5.656854249492381f * row_sum;
    }
  }

  const uint q0 = lane * 4u;
  v = float4(
      tg[(q0 + 0u) * NB + sg],
      tg[(q0 + 1u) * NB + sg],
      tg[(q0 + 2u) * NB + sg],
      tg[(q0 + 3u) * NB + sg]);

  v = ik_fwht128(v, lane);
  *reinterpret_cast<device half4*>(y_row + col) = half4(v);
}
