// Clean-room per-token symmetric INT8 activation quantizer over Hadamard-rotated x_rot (F16).
// After H_full rotation, activations are near-Gaussian with low crest factor (~3.5-4.0), so
// symmetric per-row INT8 quantization (scale = max_abs / 127.0) preserves high SQNR while unlocking
// 113-120 TOPS double-narrow M5 NAX matmul2d(int8_t, int4b/int8_t -> int32_t).
// When EMIT_U8 == true, also writes x_u8 = uint8_t(q_i8) ^ 0x80 (= q_i8 + 128) for exact
// algebraic T6 (uint8_t x uint2b_format -> int32_t).
//
// Templates: EMIT_U8 (bool)
// Inputs: x (F16, [M, K]), m_dim (I32), k_dim (I32)
// Outputs: x_i8 (U8, [M, K]), x_u8 (U8, [M, K] or dummy when !EMIT_U8), sx (F32, [M])
// Launch: grid = [256, M, 1], group = [256, 1, 1]

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y;
if (row >= uint(m_dim)) {
  return;
}

const uint k4 = uint(k_dim) >> 2u;
const ulong base4 = ulong(row) * ulong(k4);
const device half4* x4 = reinterpret_cast<const device half4*>(x) + base4;
device char4* dst_i8 = reinterpret_cast<device char4*>(x_i8) + base4;

float mx = 0.0f;
for (uint i = tid; i < k4; i += 256u) {
  const float4 v = fabs(float4(x4[i]));
  mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
}
mx = simd_max(mx);

threadgroup float sg_mx[8];
if (lane == 0u) {
  sg_mx[sg] = mx;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
  float m_all = sg_mx[0];
  #pragma unroll
  for (uint s = 1u; s < 8u; ++s) {
    m_all = max(m_all, sg_mx[s]);
  }
  const float sc = (m_all > 0.0f) ? (m_all / 127.0f) : 0.0f;
  sg_mx[0] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  sx[row] = sc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float inv_s = sg_mx[0];
if constexpr (EMIT_U8) {
  device uchar4* dst_u8 = reinterpret_cast<device uchar4*>(x_u8) + base4;
  for (uint i = tid; i < k4; i += 256u) {
    const float4 vf = clamp(rint(float4(x4[i]) * inv_s), float4(-127.0f), float4(127.0f));
    const char4 q = char4(int4(vf));
    dst_i8[i] = q;
    dst_u8[i] = as_type<uchar4>(q) ^ uchar4(0x80u);
  }
} else {
  for (uint i = tid; i < k4; i += 256u) {
    const float4 vf = clamp(rint(float4(x4[i]) * inv_s), float4(-127.0f), float4(127.0f));
    dst_i8[i] = char4(int4(vf));
  }
}
