// Clean-room block-scaled symmetric INT8 activation quantizer over Hadamard-rotated x_rot (F16).
// Slices each row [M, K] into contiguous blocks of `BLK_K` elements (`128` or `256`), or the full
// row (`BLK_K == 0`), writing signed `int8_t` codes `x_i8 [M, K]` and per-block `float` scales
// `sx [M, n_blocks]` where `scale = max_abs / 127.0`.
//
// For `BLK_K == 128` and `BLK_K == 256`, each simdgroup processes whole blocks in registers in a
// single pass over `x` using `simd_max` (0 threadgroup memory, 0 barriers).
//
// Templates: BLK_K (0 = full row, 128, or 256)
// Inputs: x (F16, [M, K]), m_dim (I32), k_dim (I32)
// Outputs: x_i8 (U8, [M, K]), sx (F32, [M, n_blocks])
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

if constexpr (BLK_K == 128) {
  const uint n_blocks = uint(k_dim) >> 7u;
  device float* sx_row = sx + ulong(row) * ulong(n_blocks);
  for (uint b = sg; b < n_blocks; b += 8u) {
    const uint off4 = (b << 5u) + lane;
    const float4 v = float4(x4[off4]);
    const float4 av = fabs(v);
    const float mx = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    const float sc = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) {
      sx_row[b] = sc;
    }
    dst_i8[off4] = char4(int4(clamp(rint(v * inv), float4(-127.0f), float4(127.0f))));
  }
} else if constexpr (BLK_K == 256) {
  const uint n_blocks = uint(k_dim) >> 8u;
  device float* sx_row = sx + ulong(row) * ulong(n_blocks);
  for (uint b = sg; b < n_blocks; b += 8u) {
    const uint off0 = (b << 6u) + lane;
    const uint off1 = off0 + 32u;
    const float4 v0 = float4(x4[off0]);
    const float4 v1 = float4(x4[off1]);
    const float4 av = max(fabs(v0), fabs(v1));
    const float mx = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    const float sc = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) {
      sx_row[b] = sc;
    }
    dst_i8[off0] = char4(int4(clamp(rint(v0 * inv), float4(-127.0f), float4(127.0f))));
    dst_i8[off1] = char4(int4(clamp(rint(v1 * inv), float4(-127.0f), float4(127.0f))));
  }
} else {
  // Full-row single-scale mode (BLK_K == 0).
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

  const float inv = sg_mx[0];
  for (uint i = tid; i < k4; i += 256u) {
    const float4 vf = clamp(rint(float4(x4[i]) * inv), float4(-127.0f), float4(127.0f));
    dst_i8[i] = char4(int4(vf));
  }
}
