// Clean-room shared helpers for hrnax-v1 2-stage full-row orthogonal rotation
// Q = (I_{NB} x H_128) * P * (I_{NB} x H_128) and soft-capped SwiGLU activation.

inline float4 hrnax_load_f4(const device bfloat16_t* p) {
  return float4(*reinterpret_cast<const device bfloat4*>(p));
}

inline float4 hrnax_load_f4(const device float16_t* p) {
  return float4(*reinterpret_cast<const device half4*>(p));
}

inline float4 hrnax_load_f4(const device float* p) {
  return *reinterpret_cast<const device float4*>(p);
}

// In-register normalized Sylvester Walsh-Hadamard transform H_128 across one 32-lane simdgroup
// (4 contiguous elements per lane). Row 0 is [1, ..., 1] / sqrt(128).
inline float4 hrnax_fwht128(float4 v, uint lane) {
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

// Self-inverse 0-extra-SRAM bijection on every 32-element block of tg[K_DIM] (K_DIM % 128 == 0).
// Eliminates 4-way write conflicts and 16/32-way permutation-P read bank conflicts for all
// power-of-2 K_DIM in {128, 256, 512, 1024, 2048, 4096} with strict 0-ULP bit-identity.
inline uint hrnax_tg_swiz(uint idx) {
  return idx ^ ((idx >> 5u) & 31u) ^ ((idx >> 10u) & 31u);
}

// Single-row (* su_inv) -> Q(H_128 -> P -> H_128) helper shared by hfull_only and hfull_only_multi.
// Guarantees 0-ULP byte-identity between single-group and batched multi-group launches.
template <int K_DIM, int NUM_SGS, typename InT>
inline void hrnax_hfull_only_row(
    const device InT* x,
    const device half* su_inv,
    device half* y,
    device float* c_out,
    uint row,
    uint sg,
    uint lane,
    threadgroup float* tg) {
  constexpr uint NB = uint(NUM_SGS);
  const uint col = sg * 128u + lane * 4u;
  const ulong row_off = ulong(row) * ulong(K_DIM);

  const float4 xv = hrnax_load_f4(x + row_off + col);
  const float4 suv = hrnax_load_f4(su_inv + col);
  float4 v = xv * suv;

  v = hrnax_fwht128(v, lane);
  tg[hrnax_tg_swiz(col + 0u)] = v.x;
  tg[hrnax_tg_swiz(col + 1u)] = v.y;
  tg[hrnax_tg_swiz(col + 2u)] = v.z;
  tg[hrnax_tg_swiz(col + 3u)] = v.w;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float head_val = (lane < NB) ? tg[hrnax_tg_swiz(lane)] : 0.0f;
    const float row_sum = simd_sum(head_val);
    if (lane == 0u) {
      c_out[row] = 5.656854249492381f * row_sum;
    }
  }

  const uint q0 = lane * 4u;
  v = float4(
      tg[hrnax_tg_swiz((q0 + 0u) * NB + sg)],
      tg[hrnax_tg_swiz((q0 + 1u) * NB + sg)],
      tg[hrnax_tg_swiz((q0 + 2u) * NB + sg)],
      tg[hrnax_tg_swiz((q0 + 3u) * NB + sg)]);

  v = hrnax_fwht128(v, lane);
  v = clamp(v, float4(-65504.0f), float4(65504.0f));

  *reinterpret_cast<device half4*>(y + row_off + col) = half4(v);
}

// Numerically stable sigmoid matching f64 reference without exp overflow for negative inputs.
inline float hrnax_sigmoid(float g) {
  const float y = 1.0f / (1.0f + exp(abs(g)));
  return (g < 0.0f) ? y : (1.0f - y);
}

// Soft-capped SwiGLU: tanh(g / gcap) * gcap * sigmoid(g) * tanh(u / ucap) * ucap.
// Passing gcap <= 0 or ucap <= 0 disables the respective cap (plain SwiGLU when both <= 0).
inline float hrnax_softcap_swiglu(float g, float u, float gcap, float ucap) {
  const float sig = hrnax_sigmoid(g);
  const float gc = (gcap > 0.0f) ? (precise::tanh(g / gcap) * gcap) : g;
  const float uc = (ucap > 0.0f) ? (precise::tanh(u / ucap) * ucap) : u;
  return gc * sig * uc;
}
