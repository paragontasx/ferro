// From-scratch Gate N0 M=1 gathered routed-expert decode kernel for NVFP4 / MXFP8 (gate_up, down).
// Same per-row arithmetic as n0_moe_bucket_row -> 0-ULP identical to the bucketed verify path.
//
// Templates: K_DIM (multiple of 128; NVFP4 also allows K % 256 == 128), IN_IS_SLOT, HI (half inner sum), XT (half or float)
// Inputs: x (XT, [1 or topk, K_DIM]), w (U8 codes, [E, n_dim, row bytes]), sc (U8 scales,
//         [E, n_dim, K/16 or K/32]), [NVFP4: g (F32, [E])], ids (U32, [topk]), n_dim (I32)
// Output: out (F32, [topk, n_dim])
// Launch: grid = [ceil(n_dim/16) * 128, topk, 1], group = [128, 1, 1]

const uint bi = threadgroup_position_in_grid.y;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_lane = lane & 7u;
const uint n_u = uint(n_dim);
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + (lane >> 3);
const uint n_safe = min(n, n_u - 1u);

const uint expert = ids[bi];
const device uint8_t* w_row =
    w + (ulong(expert) * ulong(n_u) + ulong(n_safe)) * ulong(n0_w_row_bytes<K_DIM>());
const device uint8_t* s_row =
    sc + (ulong(expert) * ulong(n_u) + ulong(n_safe)) * ulong(n0_s_row_bytes<K_DIM>());
#if N0_FMT == 1
const float factor = n0_out_factor<HI>(g[expert]);
#else
const float factor = n0_out_factor<HI>(1.0f);
#endif

const uint in0 = IN_IS_SLOT ? bi : 0u;
const float d = n0_dot_one<K_DIM, HI, XT>(x, w_row, s_row, in0, sub_lane);
if (sub_lane == 0u && n < n_u) {
  out[ulong(bi) * ulong(n_u) + ulong(n)] = factor * d;
}
