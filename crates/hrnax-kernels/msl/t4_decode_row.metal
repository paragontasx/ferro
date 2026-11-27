// From-scratch T4 per-row scaled vectorized SIMD decode/verify kernel (and HwClass::Simd prefill).
//
// 8 lanes/output (16 outputs/TG), coalesced 128 B (uint4) int4b weight loads + optional 64 B tail.
// Strict 0-ULP row invariance across arbitrary M (M=1 == M=8 == M=16 == M=65).
//
// Templates: K_DIM (multiple of 128), ROWS (1/2/4/8/16), OutT (float/bfloat16_t/float16_t)
// Inputs: x (F16, [M, K]), c (F32, [M]), w (U8 packed int4b, [N, K/2]), s (F16, [N]),
//         m_dim (I32 scalar), n_dim (I32 scalar)
// Output: out (OutT, [M, N])
// Launch: grid = [ceil(N/16) * 128, ceil(M/ROWS), 1], group = [128, 1, 1]

constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
constexpr uint FULL_STEPS = uint(K_DIM / 256);
constexpr bool HAS_TAIL = ((K_DIM % 256) == 128);
constexpr uint K4 = uint(K_DIM / 4);

const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
if (row_base >= uint(m_dim)) {
  return;
}
const uint cnt = min(uint(ROWS), uint(m_dim) - row_base);

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_u = uint(n_dim);
const uint n_safe = min(n, n_u - 1u);
const float s_val = (sub_lane == 0u) ? float(s[n_safe]) : 0.0f;

const device uint8_t* w_row = w + ulong(n_safe) * ulong(W_ROW_BYTES);
const device half* x_base = x + ulong(row_base) * ulong(K_DIM);

if constexpr (ROWS == 1) {
  const device uint8_t* wp = w_row + sub_lane * 16u;
  const device half* xp = x_base + sub_lane * 32u;
  float acc = 0.0f;
  #pragma unroll
  for (uint st = 0u; st < FULL_STEPS; ++st) {
    const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
    acc += hrnax_t4_step_uint4_one(raw, xp + st * 256u);
  }
  if constexpr (HAS_TAIL) {
    const uint2 raw = *reinterpret_cast<const device uint2*>(
        w_row + FULL_STEPS * 128u + sub_lane * 8u);
    acc += hrnax_t4_step_uint2_one(raw, x_base + FULL_STEPS * 256u + sub_lane * 16u);
  }
  acc += simd_shuffle_xor(acc, 1u);
  acc += simd_shuffle_xor(acc, 2u);
  acc += simd_shuffle_xor(acc, 4u);
  if (sub_lane == 0u && n < n_u) {
    out[ulong(row_base) * ulong(n_u) + ulong(n)] =
        OutT(fma(s_val, acc + c[row_base], 0.0f));
  }
  return;
}

uint x4_off[ROWS];
float acc[ROWS];
#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  x4_off[r] = (r < cnt) ? (r * K4) : 0u;
  acc[r] = 0.0f;
}

const device uint8_t* wp = w_row + sub_lane * 16u;
const device half4* x4_full = reinterpret_cast<const device half4*>(x_base + sub_lane * 32u);
#pragma unroll 2
for (uint st = 0u; st < FULL_STEPS; ++st) {
  const uint4 raw = *reinterpret_cast<const device uint4*>(wp + st * 128u);
  const device half4* x4_step = x4_full + st * 64u;
  half2 q0, q1, q2, q3;
  half2 h2[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    h2[r] = half2(0.0h);
  }

  hrnax_unpack_i4_word(raw.x, q0, q1, q2, q3);
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    h2[r] = hrnax_dot_i4_f16(x4_step + x4_off[r] + 0u, q0, q1, q2, q3, h2[r]);
  }
  hrnax_unpack_i4_word(raw.y, q0, q1, q2, q3);
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    h2[r] = hrnax_dot_i4_f16(x4_step + x4_off[r] + 2u, q0, q1, q2, q3, h2[r]);
  }
  hrnax_unpack_i4_word(raw.z, q0, q1, q2, q3);
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    h2[r] = hrnax_dot_i4_f16(x4_step + x4_off[r] + 4u, q0, q1, q2, q3, h2[r]);
  }
  hrnax_unpack_i4_word(raw.w, q0, q1, q2, q3);
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    h2[r] = hrnax_dot_i4_f16(x4_step + x4_off[r] + 6u, q0, q1, q2, q3, h2[r]);
    acc[r] += float(h2[r].x) + float(h2[r].y);
  }
}

if constexpr (HAS_TAIL) {
  const uint2 raw = *reinterpret_cast<const device uint2*>(
      w_row + FULL_STEPS * 128u + sub_lane * 8u);
  const device half4* x4_tail = reinterpret_cast<const device half4*>(
      x_base + FULL_STEPS * 256u + sub_lane * 16u);
  half2 q0, q1, q2, q3;
  half2 h2[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    h2[r] = half2(0.0h);
  }

  hrnax_unpack_i4_word(raw.x, q0, q1, q2, q3);
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    h2[r] = hrnax_dot_i4_f16(x4_tail + x4_off[r] + 0u, q0, q1, q2, q3, h2[r]);
  }
  hrnax_unpack_i4_word(raw.y, q0, q1, q2, q3);
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    h2[r] = hrnax_dot_i4_f16(x4_tail + x4_off[r] + 2u, q0, q1, q2, q3, h2[r]);
    acc[r] += float(h2[r].x) + float(h2[r].y);
  }
}

#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  if (r < cnt) {
    float d = acc[r];
    d += simd_shuffle_xor(d, 1u);
    d += simd_shuffle_xor(d, 2u);
    d += simd_shuffle_xor(d, 4u);
    if (sub_lane == 0u && n < n_u) {
      const uint m = row_base + r;
      out[ulong(m) * ulong(n_u) + ulong(n)] = OutT(fma(s_val, d + c[m], 0.0f));
    }
  }
}
