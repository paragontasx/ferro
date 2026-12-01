// Clean-room zero-planner M=1 T4 routed-expert fused gate_up + softcap_swiglu * down_su -> mid_pre (F16).
// Pairs adjacent (2*j, 2*j+1) output rows in the same simdgroup via `simd_shuffle_xor(val, 8u)` with
// zero threadgroup memory, eliminating the full [topk, 2*inter] F32 gu_slots write+read and down_su gather.
// Strict 0-ULP byte-identity with t4_moe_bucket_gumid (M >= 2).
//
// Templates: K_DIM (multiple of 128)
// Inputs: x (F16, [1, K_DIM]), c (F32, [1]),
//         w (U8 packed int4b, [E, n_dim, K_DIM/2]), s (F16, [E, n_dim]),
//         down_su (F16, [E, n_dim/2]), ids (U32, [topk]),
//         n_dim (I32 scalar = 2*inter), gate_cap (F32 scalar), up_cap (F32 scalar)
// Output: mid_out (F16, [topk, n_dim/2])
// Launch: grid = [ceil(n_dim/16) * 128, topk, 1], group = [128, 1, 1]

constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
const uint bi = threadgroup_position_in_grid.y;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint n_u = uint(n_dim);
const uint inter = n_u >> 1;
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, n_u - 1u);

const uint expert = ids[bi];
const ulong w_exp_off = ulong(expert) * ulong(n_u) * ulong(W_ROW_BYTES);
const ulong s_exp_off = ulong(expert) * ulong(n_u);
const ulong su_exp_off = ulong(expert) * ulong(inter);
const device uint8_t* w_row = w + w_exp_off + ulong(n_safe) * ulong(W_ROW_BYTES);
const float s_val = (sub_lane == 0u) ? float(s[s_exp_off + ulong(n_safe)]) : 0.0f;
const float su_val = (sub_lane == 0u && (sub_id & 1u) == 0u && (n + 1u) < n_u)
    ? float(down_su[su_exp_off + ulong(n >> 1)])
    : 0.0f;

hrnax_t4_moe_bucket_one_gumid<K_DIM>(
    x, c, w_row, s_val, su_val, 0u, bi, n, n_u, sub_id, sub_lane, gate_cap, up_cap, mid_out);
