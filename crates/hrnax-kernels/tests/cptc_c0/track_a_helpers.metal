// Clean-room Track-A ALU decode probe helpers (from scratch, 2026-12-05).
// Compares 3 pure-ALU 16-bit-state decoders on the same 256-weight circular K4 layout:
//   HASH_MODE = 0: 32-bit SWAR byte-sum + per-weight affine FMA
//   HASH_MODE = 1: 16-bit AGX uchar4/ushort byte-sum + deferred affine (no per-weight FMA)
//   HASH_MODE = 2: 32-bit mul + mask/xor + half2 add (MCG-style)

constant constexpr uint PROBE_MUL = 0x9E3779B1u;

template <int MODE>
inline half probe_decode_one(ushort q) {
  const uint mixed = uint(q) * PROBE_MUL;
  if constexpr (MODE == 0) {
    const uint ps = (mixed & 0x00FF00FFu) + ((mixed >> 8u) & 0x00FF00FFu);
    const uint bs = 0x6400u + (ps & 0xFFFFu) + (ps >> 16u);
    return fma(as_type<half>(ushort(bs)), 0.006744h, -10.359375h);
  } else if constexpr (MODE == 1) {
    const uchar4 b = as_type<uchar4>(mixed);
    const ushort t = (ushort(b.x) + ushort(b.y)) + (ushort(b.z) + ushort(b.w));
    return as_type<half>(ushort(0x6400u + t));
  } else {
    const uint r = (mixed & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 h = as_type<half2>(r);
    return h.x + h.y;
  }
}

template <int MODE>
inline half4 probe_decode4(ulong win, uint sh) {
  return half4(
      probe_decode_one<MODE>(ushort(win >> (sh + 0u))),
      probe_decode_one<MODE>(ushort(win >> (sh + 4u))),
      probe_decode_one<MODE>(ushort(win >> (sh + 8u))),
      probe_decode_one<MODE>(ushort(win >> (sh + 12u))));
}
