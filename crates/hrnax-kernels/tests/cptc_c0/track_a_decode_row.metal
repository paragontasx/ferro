// Clean-room Track-A M=1 K4 cold-DRAM decode probe body.
// Templates: K_DIM (multiple of 256), HASH_MODE (0/1/2)
// Inputs: x (F16 [1, K]), w (U8 [N, K/2]), s (F16 [N]), n_dim (I32)
// Output: out (F32 [1, N])
// Launch: grid = [ceil(N/16)*128, 1, 1], group = [128, 1, 1]

constexpr uint FULL_BLOCKS = uint(K_DIM / 256);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;
const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);

const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, uint(n_dim) - 1u);
const float s_val = (sub_lane == 0u) ? float(s[n_safe]) : 0.0f;

const device uint8_t* w_row = w + ulong(n_safe) * ulong(K_DIM / 2);
float acc = 0.0f;

for (uint blk = 0u; blk < FULL_BLOCKS; ++blk) {
  const device uint* blk_u32 = reinterpret_cast<const device uint*>(w_row + ulong(blk) * 128ul);
  const device half4* x4_blk = reinterpret_cast<const device half4*>(x + blk * 256u + sub_lane * 32u);
  const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
  const uint prev = simd_shuffle(raw.w, prev_lane);
  const ulong win0 = (ulong(raw.x) << 16) | ulong(prev >> 16);
  const ulong win1 = (ulong(raw.y) << 16) | ulong(raw.x >> 16);
  const ulong win2 = (ulong(raw.z) << 16) | ulong(raw.y >> 16);
  const ulong win3 = (ulong(raw.w) << 16) | ulong(raw.z >> 16);

  half4 h4 = half4(0.0h);
  h4 = fma(x4_blk[0], probe_decode4<HASH_MODE>(win0, 4u), h4);
  h4 = fma(x4_blk[1], probe_decode4<HASH_MODE>(win0, 20u), h4);
  h4 = fma(x4_blk[2], probe_decode4<HASH_MODE>(win1, 4u), h4);
  h4 = fma(x4_blk[3], probe_decode4<HASH_MODE>(win1, 20u), h4);
  acc += (float(h4.x) + float(h4.y)) + (float(h4.z) + float(h4.w));

  half4 h4b = half4(0.0h);
  h4b = fma(x4_blk[4], probe_decode4<HASH_MODE>(win2, 4u), h4b);
  h4b = fma(x4_blk[5], probe_decode4<HASH_MODE>(win2, 20u), h4b);
  h4b = fma(x4_blk[6], probe_decode4<HASH_MODE>(win3, 4u), h4b);
  h4b = fma(x4_blk[7], probe_decode4<HASH_MODE>(win3, 20u), h4b);
  acc += (float(h4b.x) + float(h4b.y)) + (float(h4b.z) + float(h4b.w));
}

acc += simd_shuffle_xor(acc, 1u);
acc += simd_shuffle_xor(acc, 2u);
acc += simd_shuffle_xor(acc, 4u);
if (sub_lane == 0u && n < uint(n_dim)) {
  out[n] = s_val * acc;
}
