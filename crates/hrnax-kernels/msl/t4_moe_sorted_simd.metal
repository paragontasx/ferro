// From-scratch T4 routed-expert sorted SIMD prefill fallback (HwClass::Simd).
//
// Templates: K_DIM (multiple of 128)
// Inputs: x_sorted (F16, [nslots, K_DIM]), c_sorted (F32, [nslots]),
//         w (U8 packed int4b, [E, n_dim, K_DIM/2]), s (F16, [E, n_dim]),
//         sids (U32, [nslots]), n_dim (I32 scalar)
// Output: out_sorted (F32, [nslots, n_dim])
// Launch: grid = [ceil(n_dim/16) * 128, nslots, 1], group = [128, 1, 1]

constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint n_u = uint(n_dim);
const uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + sub_id;
const uint n_safe = min(n, n_u - 1u);
const uint si = threadgroup_position_in_grid.y;

const uint expert = sids[si];
const ulong w_exp_off = ulong(expert) * ulong(n_u) * ulong(W_ROW_BYTES);
const ulong s_exp_off = ulong(expert) * ulong(n_u);
const device uint8_t* w_row = w + w_exp_off + ulong(n_safe) * ulong(W_ROW_BYTES);
const float s_val = (sub_lane == 0u) ? float(s[s_exp_off + ulong(n_safe)]) : 0.0f;

hrnax_t4_moe_bucket_one<K_DIM>(x_sorted, c_sorted, w_row, s_val, si, si, n, n_u, sub_lane, out_sorted);
