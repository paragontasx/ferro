// Clean-room coalesced 8-sublane simd_shuffle Direct-L1 Vector Trellis decode-once kernel.
// Unpacks [n_rows, row_bytes] -> device int8_t [n_rows, k_dim] for all Direct-L1 codecs:
//   1 = Dl1_4b (V=2 L=12 4.0 bpw), 2 = Dl1_3b (V=2 L=12 3.0 bpw), 3 = Dl1_2b (V=4 L=11 2.0 bpw),
//   4 = Dl1_2p5b (V=2 L=12 2.5 bpw), 5 = Dl1_3bFast (V=2 L=10 3.0 bpw),
//   6 = Dl1_3p5b (V=2 L=12 3.5 bpw), 7 = Dl1_4bT12 (V=2 L=12 4.0 bpw),
//   8 = Dl1_4bL13 (V=2 L=13 4.0 bpw), 9 = Dl1_4p5b (V=2 L=12 4.5 bpw).
//
// Templates: T4_CODEC (1..9)
// Inputs: w (U8 [n_rows, row_bytes]), dl1_lut (U8), n_rows (I32), k_dim (I32)
// Output: out_i8 (U8 raw int8_t [n_rows, k_dim])
// Launch: grid = [(k_dim / 256) * 8, n_rows, 1], group = [min((k_dim / 256) * 8, 128), 1, 1]

const uint gx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint n_sublanes_k = (uint(k_dim) >> 8) * 8u;
if (gx >= n_sublanes_k || int(row) >= n_rows) {
  return;
}

const uint blk = gx >> 3;
const uint sub_lane = gx & 7u;
const uint lane = thread_index_in_threadgroup & 31u;
const uint prev_lane = (lane & ~7u) | ((sub_lane + 7u) & 7u);

constexpr ulong BLK256_BYTES =
    (T4_CODEC == 1 || T4_CODEC == 7 || T4_CODEC == 8) ? 128ul :
    ((T4_CODEC == 2 || T4_CODEC == 5) ? 96ul :
    ((T4_CODEC == 3) ? 64ul :
    ((T4_CODEC == 4) ? 80ul :
    ((T4_CODEC == 6) ? 112ul : 144ul))));

const ulong row_bytes = (ulong(k_dim) >> 8) * BLK256_BYTES;
const device uint8_t* blk_ptr = w + ulong(row) * row_bytes + ulong(blk) * BLK256_BYTES;
device uint4* dst = reinterpret_cast<device uint4*>(
    out_i8 + ulong(row) * ulong(k_dim) + ulong(blk) * 256ul + ulong(sub_lane) * 32ul);

if constexpr (T4_CODEC == 3) {
  // Dl1_2b: V=4 L=11 2.0 bpw (8 KiB char4)
  constexpr uint MASK = 2047u;
  const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
  const device uint* l4 = reinterpret_cast<const device uint*>(dl1_lut);
  const uint2 raw = *reinterpret_cast<const device uint2*>(blk_u32 + sub_lane * 2u);
  const uint prev = simd_shuffle(raw.y, prev_lane);
  const uint lo0 = (raw.x << 16) | (prev >> 16);
  const uint lo1 = (raw.y << 16) | (raw.x >> 16);
  dst[0] = uint4(
      l4[(lo0 >> 13) & MASK],
      l4[(raw.x >> 5) & MASK],
      l4[(raw.x >> 13) & MASK],
      l4[(raw.x >> 21) & MASK]);
  dst[1] = uint4(
      l4[(lo1 >> 13) & MASK],
      l4[(raw.y >> 5) & MASK],
      l4[(raw.y >> 13) & MASK],
      l4[(raw.y >> 21) & MASK]);
} else if constexpr (T4_CODEC == 1 || T4_CODEC == 7) {
  // Dl1_4b / Dl1_4bT12: V=2 L=12 4.0 bpw (8 KiB char2)
  constexpr uint MASK = 4095u;
  const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
  const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
  const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
  const uint prev = simd_shuffle(raw.w, prev_lane);
  const uint lo0 = (raw.x << 16) | (prev >> 16);
  const uint lo1 = (raw.y << 16) | (raw.x >> 16);
  const uint lo2 = (raw.z << 16) | (raw.y >> 16);
  const uint lo3 = (raw.w << 16) | (raw.z >> 16);
  dst[0] = uint4(
      uint(l2[(lo0 >> 12) & MASK]) | (uint(l2[(raw.x >> 4) & MASK]) << 16),
      uint(l2[(raw.x >> 12) & MASK]) | (uint(l2[(raw.x >> 20) & MASK]) << 16),
      uint(l2[(lo1 >> 12) & MASK]) | (uint(l2[(raw.y >> 4) & MASK]) << 16),
      uint(l2[(raw.y >> 12) & MASK]) | (uint(l2[(raw.y >> 20) & MASK]) << 16));
  dst[1] = uint4(
      uint(l2[(lo2 >> 12) & MASK]) | (uint(l2[(raw.z >> 4) & MASK]) << 16),
      uint(l2[(raw.z >> 12) & MASK]) | (uint(l2[(raw.z >> 20) & MASK]) << 16),
      uint(l2[(lo3 >> 12) & MASK]) | (uint(l2[(raw.w >> 4) & MASK]) << 16),
      uint(l2[(raw.w >> 12) & MASK]) | (uint(l2[(raw.w >> 20) & MASK]) << 16));
} else if constexpr (T4_CODEC == 8) {
  // Dl1_4bL13: V=2 L=13 4.0 bpw (16 KiB char2)
  constexpr uint MASK = 8191u;
  const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
  const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
  const uint4 raw = *reinterpret_cast<const device uint4*>(blk_u32 + sub_lane * 4u);
  const uint prev = simd_shuffle(raw.w, prev_lane);
  const uint lo0 = (raw.x << 16) | (prev >> 16);
  const uint lo1 = (raw.y << 16) | (raw.x >> 16);
  const uint lo2 = (raw.z << 16) | (raw.y >> 16);
  const uint lo3 = (raw.w << 16) | (raw.z >> 16);
  dst[0] = uint4(
      uint(l2[(lo0 >> 11) & MASK]) | (uint(l2[(raw.x >> 3) & MASK]) << 16),
      uint(l2[(raw.x >> 11) & MASK]) | (uint(l2[(raw.x >> 19) & MASK]) << 16),
      uint(l2[(lo1 >> 11) & MASK]) | (uint(l2[(raw.y >> 3) & MASK]) << 16),
      uint(l2[(raw.y >> 11) & MASK]) | (uint(l2[(raw.y >> 19) & MASK]) << 16));
  dst[1] = uint4(
      uint(l2[(lo2 >> 11) & MASK]) | (uint(l2[(raw.z >> 3) & MASK]) << 16),
      uint(l2[(raw.z >> 11) & MASK]) | (uint(l2[(raw.z >> 19) & MASK]) << 16),
      uint(l2[(lo3 >> 11) & MASK]) | (uint(l2[(raw.w >> 3) & MASK]) << 16),
      uint(l2[(raw.w >> 11) & MASK]) | (uint(l2[(raw.w >> 19) & MASK]) << 16));
} else if constexpr (T4_CODEC == 2) {
  // Dl1_3b: V=2 L=12 3.0 bpw (8 KiB char2)
  constexpr uint MASK = 4095u;
  const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
  const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
  const uint w0 = blk_u32[sub_lane * 3u + 0u];
  const uint w1 = blk_u32[sub_lane * 3u + 1u];
  const uint w2 = blk_u32[sub_lane * 3u + 2u];
  const uint prev = simd_shuffle(w2, prev_lane);
  const uint a32 = (w0 << 16) | (prev >> 16);
  const uint b32 = (w1 << 16) | (w0 >> 16);
  const uint c32 = (w2 << 16) | (w1 >> 16);
  dst[0] = uint4(
      uint(l2[(a32 >> 10) & MASK]) | (uint(l2[w0 & MASK]) << 16),
      uint(l2[(w0 >> 6) & MASK]) | (uint(l2[(w0 >> 12) & MASK]) << 16),
      uint(l2[(w0 >> 18) & MASK]) | (uint(l2[(b32 >> 8) & MASK]) << 16),
      uint(l2[(b32 >> 14) & MASK]) | (uint(l2[(w1 >> 4) & MASK]) << 16));
  dst[1] = uint4(
      uint(l2[(w1 >> 10) & MASK]) | (uint(l2[(w1 >> 16) & MASK]) << 16),
      uint(l2[(c32 >> 6) & MASK]) | (uint(l2[(c32 >> 12) & MASK]) << 16),
      uint(l2[(w2 >> 2) & MASK]) | (uint(l2[(w2 >> 8) & MASK]) << 16),
      uint(l2[(w2 >> 14) & MASK]) | (uint(l2[(w2 >> 20) & MASK]) << 16));
} else if constexpr (T4_CODEC == 5) {
  // Dl1_3bFast: V=2 L=10 3.0 bpw (2 KiB char2)
  constexpr uint MASK = 1023u;
  const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
  const device uint* blk_u32 = reinterpret_cast<const device uint*>(blk_ptr);
  const uint w0 = blk_u32[sub_lane * 3u + 0u];
  const uint w1 = blk_u32[sub_lane * 3u + 1u];
  const uint w2 = blk_u32[sub_lane * 3u + 2u];
  const uint prev = simd_shuffle(w2, prev_lane);
  const uint a32 = (w0 << 16) | (prev >> 16);
  const uint b32 = (w1 << 16) | (w0 >> 16);
  const uint c32 = (w2 << 16) | (w1 >> 16);
  dst[0] = uint4(
      uint(l2[(a32 >> 12) & MASK]) | (uint(l2[(w0 >> 2) & MASK]) << 16),
      uint(l2[(w0 >> 8) & MASK]) | (uint(l2[(w0 >> 14) & MASK]) << 16),
      uint(l2[(w0 >> 20) & MASK]) | (uint(l2[(b32 >> 10) & MASK]) << 16),
      uint(l2[w1 & MASK]) | (uint(l2[(w1 >> 6) & MASK]) << 16));
  dst[1] = uint4(
      uint(l2[(w1 >> 12) & MASK]) | (uint(l2[(w1 >> 18) & MASK]) << 16),
      uint(l2[(c32 >> 8) & MASK]) | (uint(l2[(c32 >> 14) & MASK]) << 16),
      uint(l2[(w2 >> 4) & MASK]) | (uint(l2[(w2 >> 10) & MASK]) << 16),
      uint(l2[(w2 >> 16) & MASK]) | (uint(l2[(w2 >> 22) & MASK]) << 16));
} else if constexpr (T4_CODEC == 4) {
  // Dl1_2p5b: V=2 L=12 2.5 bpw (8 KiB char2, 5 ushorts/sublane)
  constexpr uint MASK = 4095u;
  const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
  const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_ptr) + sub_lane * 5u;
  const uint s0 = uint(blk_u16[0]);
  const uint s1 = uint(blk_u16[1]);
  const uint s2 = uint(blk_u16[2]);
  const uint s3 = uint(blk_u16[3]);
  const uint s4 = uint(blk_u16[4]);
  const uint prev16 = simd_shuffle(s4, prev_lane);
  const uint lo0 = (s0 << 16) | prev16;
  const uint lo1 = (s1 << 16) | s0;
  const uint lo2 = (s2 << 16) | s1;
  const uint lo3 = (s3 << 16) | s2;
  const uint lo4 = (s4 << 16) | s3;
  dst[0] = uint4(
      uint(l2[(lo0 >> 9) & MASK]) | (uint(l2[(lo0 >> 14) & MASK]) << 16),
      uint(l2[(s0 >> 3) & MASK]) | (uint(l2[(lo1 >> 8) & MASK]) << 16),
      uint(l2[(lo1 >> 13) & MASK]) | (uint(l2[(s1 >> 2) & MASK]) << 16),
      uint(l2[(lo2 >> 7) & MASK]) | (uint(l2[(lo2 >> 12) & MASK]) << 16));
  dst[1] = uint4(
      uint(l2[(s2 >> 1) & MASK]) | (uint(l2[(lo3 >> 6) & MASK]) << 16),
      uint(l2[(lo3 >> 11) & MASK]) | (uint(l2[s3 & MASK]) << 16),
      uint(l2[(lo4 >> 5) & MASK]) | (uint(l2[(lo4 >> 10) & MASK]) << 16),
      uint(l2[(lo4 >> 15) & MASK]) | (uint(l2[(s4 >> 4) & MASK]) << 16));
} else if constexpr (T4_CODEC == 6) {
  // Dl1_3p5b: V=2 L=12 3.5 bpw (8 KiB char2, 7 ushorts/sublane)
  constexpr uint MASK = 4095u;
  const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
  const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_ptr) + sub_lane * 7u;
  const uint s0 = uint(blk_u16[0]);
  const uint s1 = uint(blk_u16[1]);
  const uint s2 = uint(blk_u16[2]);
  const uint s3 = uint(blk_u16[3]);
  const uint s4 = uint(blk_u16[4]);
  const uint s5 = uint(blk_u16[5]);
  const uint s6 = uint(blk_u16[6]);
  const uint prev16 = simd_shuffle(s6, prev_lane);
  const uint lo0 = (s0 << 16) | prev16;
  const uint lo1 = (s1 << 16) | s0;
  const uint lo2 = (s2 << 16) | s1;
  const uint lo3 = (s3 << 16) | s2;
  const uint lo4 = (s4 << 16) | s3;
  const uint lo5 = (s5 << 16) | s4;
  const uint lo6 = (s6 << 16) | s5;
  dst[0] = uint4(
      uint(l2[(lo0 >> 11) & MASK]) | (uint(l2[(s0 >> 2) & MASK]) << 16),
      uint(l2[(lo1 >> 9) & MASK]) | (uint(l2[s1 & MASK]) << 16),
      uint(l2[(lo2 >> 7) & MASK]) | (uint(l2[(lo2 >> 14) & MASK]) << 16),
      uint(l2[(lo3 >> 5) & MASK]) | (uint(l2[(lo3 >> 12) & MASK]) << 16));
  dst[1] = uint4(
      uint(l2[(s3 >> 3) & MASK]) | (uint(l2[(lo4 >> 10) & MASK]) << 16),
      uint(l2[(s4 >> 1) & MASK]) | (uint(l2[(lo5 >> 8) & MASK]) << 16),
      uint(l2[(lo5 >> 15) & MASK]) | (uint(l2[(lo6 >> 6) & MASK]) << 16),
      uint(l2[(lo6 >> 13) & MASK]) | (uint(l2[(s6 >> 4) & MASK]) << 16));
} else {
  // Dl1_4p5b (T4_CODEC == 9): V=2 L=12 4.5 bpw (8 KiB char2, 9 ushorts/sublane)
  constexpr uint MASK = 4095u;
  const device ushort* l2 = reinterpret_cast<const device ushort*>(dl1_lut);
  const device ushort* blk_u16 = reinterpret_cast<const device ushort*>(blk_ptr) + sub_lane * 9u;
  const uint s0 = uint(blk_u16[0]);
  const uint s1 = uint(blk_u16[1]);
  const uint s2 = uint(blk_u16[2]);
  const uint s3 = uint(blk_u16[3]);
  const uint s4 = uint(blk_u16[4]);
  const uint s5 = uint(blk_u16[5]);
  const uint s6 = uint(blk_u16[6]);
  const uint s7 = uint(blk_u16[7]);
  const uint s8 = uint(blk_u16[8]);
  const uint prev16 = simd_shuffle(s8, prev_lane);
  const uint lo0 = (s0 << 16) | prev16;
  const uint lo1 = (s1 << 16) | s0;
  const uint lo2 = (s2 << 16) | s1;
  const uint lo3 = (s3 << 16) | s2;
  const uint lo4 = (s4 << 16) | s3;
  const uint lo5 = (s5 << 16) | s4;
  const uint lo6 = (s6 << 16) | s5;
  const uint lo7 = (s7 << 16) | s6;
  const uint lo8 = (s8 << 16) | s7;
  dst[0] = uint4(
      uint(l2[(lo0 >> 13) & MASK]) | (uint(l2[(lo1 >> 6) & MASK]) << 16),
      uint(l2[(lo1 >> 15) & MASK]) | (uint(l2[(lo2 >> 8) & MASK]) << 16),
      uint(l2[(s2 >> 1) & MASK]) | (uint(l2[(lo3 >> 10) & MASK]) << 16),
      uint(l2[(s3 >> 3) & MASK]) | (uint(l2[(lo4 >> 12) & MASK]) << 16));
  dst[1] = uint4(
      uint(l2[(lo5 >> 5) & MASK]) | (uint(l2[(lo5 >> 14) & MASK]) << 16),
      uint(l2[(lo6 >> 7) & MASK]) | (uint(l2[s6 & MASK]) << 16),
      uint(l2[(lo7 >> 9) & MASK]) | (uint(l2[(s7 >> 2) & MASK]) << 16),
      uint(l2[(lo8 >> 11) & MASK]) | (uint(l2[(s8 >> 4) & MASK]) << 16));
}
