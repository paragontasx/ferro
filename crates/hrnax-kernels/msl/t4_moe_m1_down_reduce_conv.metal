// From-scratch fused M=1 T4 routed-expert down projection + fixed-order weighted reduction
// + static post-MLP short_conv + residual add (+ optional Mode::Step pending staging).
// Eliminates `dn_slots`, `m`, `hrnax_moe_reduce`, `ik_short_conv`, and 2 GPU barriers per visit.
// Strictly 0-ULP byte-identical to `t4_moe_m1_row(down)` + `moe_reduce` + `short_conv(resid)`
// and to `M > 1` bucketed down + `moe_reduce_conv_resid`.
//
// Templates: K_DIM (= inter, multiple of 128), SGS (simdgroups/TG: 1, 2, or 4), STAGE (bool)
// Inputs: x (F16, [topk, K_DIM]), c (F32, [topk]),
//         w (U8 packed int4b, [E, hidden, K_DIM/2]), s (F16, [E, hidden]),
//         ids (U32, [topk]), weights (F32, [topk]),
//         tail (F32, [conv_k-1, hidden]), conv_w (F32/BF16/F16, [hidden, conv_k]),
//         resid (F32, [hidden]),
//         n_dim (I32 scalar), topk (U32 scalar), conv_k (U32 scalar), conv_div (F32 scalar)
// Outputs: out (F32, [hidden]), pending (F32, [hidden])
// Launch: grid = [ceil(hidden / (SGS * 4)) * (SGS * 32), 1, 1], group = [SGS * 32, 1, 1]

constexpr uint W_ROW_BYTES = uint(K_DIM / 2);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_id = lane >> 3;
const uint sub_lane = lane & 7u;

const uint n_u = uint(n_dim);
const uint n = threadgroup_position_in_grid.x * (uint(SGS) * 4u) + sg * 4u + sub_id;
const uint n_safe = min(n, n_u - 1u);

float m_acc = 0.0f;
for (uint k = 0u; k < topk; ++k) {
  const uint expert = ids[k];
  const ulong w_exp_off = ulong(expert) * ulong(n_u) * ulong(W_ROW_BYTES);
  const ulong s_exp_off = ulong(expert) * ulong(n_u);
  const device uint8_t* w_row = w + w_exp_off + ulong(n_safe) * ulong(W_ROW_BYTES);
  const float s_val = (sub_lane == 0u) ? float(s[s_exp_off + ulong(n_safe)]) : 0.0f;
  const float d = hrnax_t4_moe_dot_one<K_DIM>(x, w_row, k, sub_lane);
  if (sub_lane == 0u && n < n_u) {
    const float dn_val = fma(s_val, d + c[k], 0.0f);
    m_acc = fma(weights[k], dn_val, m_acc);
  }
}

if (sub_lane == 0u && n < n_u) {
  if (STAGE) {
    pending[n] = m_acc;
  }
  out[n] = hrnax_static_conv_resid_m1(m_acc, tail, conv_w, resid, n, n_u, conv_k, conv_div);
}
