// From-scratch zero-planner M=1 T4 routed-expert SIMD decode kernel (gate_up and down).
// Skips moe_bucket_plan completely and compiles ONLY cnt==1 math -> minimal register footprint,
// maximum M5 occupancy, and 0-ULP byte-identity with t4_moe_bucket_row (M > 1).
//
// Templates: K_DIM (multiple of 128, or 256 for T4_CODEC > 0),
//            IN_IS_SLOT (false for gate_up, true for down), T4_CODEC (0 = T4, 1 = Dl1_4b)
// Inputs: x (F16, [1 or topk, K_DIM]), c (F32, [1 or topk]),
//         w (U8 packed int4b or dl1_4b, [E, n_dim, K_DIM/2]), s (F16, [E, n_dim]),
//         ids (U32, [topk]), dl1_lut (U8, [8192] or dummy), n_dim (I32 scalar)
// Output: out (F32, [topk, n_dim])
// Launch: grid = [ceil(n_dim/16) * 128, topk, 1], group = [128, 1, 1]

constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
const uint bi = threadgroup_position_in_grid.y;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint n_u = uint(n_dim);
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, n_u - 1u);

const uint expert = ids[bi];
const ulong w_exp_off = ulong(expert) * ulong(n_u) * ulong(W_ROW_BYTES);
const ulong s_exp_off = ulong(expert) * ulong(n_u);
const device uint8_t* w_row = w + w_exp_off + ulong(n_safe) * ulong(W_ROW_BYTES);
const float s_val = (sub_lane == 0u) ? float(s[s_exp_off + ulong(n_safe)]) : 0.0f;

const uint in0 = IN_IS_SLOT ? bi : 0u;
if constexpr (T4_CODEC > 0) {
  hrnax_dl1_moe_bucket_one<K_DIM, T4_CODEC>(
      x, w_row, dl1_lut, s_val, in0, bi, n, n_u, lane, sub_lane, out);
} else {
  hrnax_t4_moe_bucket_one<K_DIM>(x, c, w_row, s_val, in0, bi, n, n_u, sub_lane, out);
}
