// Clean-room CPTC-NAX decode-once kernel: unpacks [N, K*B/8] -> device int8_t [N, K].
// Templates: B_BITS (2/3/4)
// Inputs: w (U8 [N, K*B/8]), n_dim (I32), k_dim (I32)
// Output: out_i8 (U8 raw int8_t [N, K])
// Launch: grid = [(K/16), N, 1], group = [min(K/16, 128), 1, 1]

const uint seg = thread_position_in_grid.x;
const uint n = thread_position_in_grid.y;
const uint n_segs = uint(k_dim) / 16u;
if (seg >= n_segs || n >= uint(n_dim)) {
  return;
}

const ulong row_bytes = ulong(k_dim) * ulong(B_BITS) / 8ul;
const uint4 v = cptc_decode_seg16_i8<B_BITS>(w + ulong(n) * row_bytes, seg * 16u, uint(k_dim));
device uint4* dst = reinterpret_cast<device uint4*>(out_i8 + ulong(n) * ulong(k_dim) + ulong(seg) * 16ul);
*dst = v;
