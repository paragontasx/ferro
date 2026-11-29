// From-scratch 2D-parallel fused MoE weighted reduction + static short_conv + residual add
// (+ optional Mode::Step pending staging + optional VerifyTree parent conv_src) for 1..=64 rows.
// Runs all `rows` (or 32 for 33..=64) simdgroups for 32 contiguous hidden columns inside one threadgroup
// (`[32, min(rows, 32), 1]`), sharing `tg_m[MAX_R][32]` (<= 8 KiB, 0 bank conflicts, 0 stack spills).
// Strictly 0-ULP byte-identical to `hrnax_moe_reduce` + `ik_short_conv(RESID=true)`
// and to M=1 `t4/t8_moe_m1_down_reduce_conv` across all row counts and VerifyTree branches.
//
// Templates: MAX_R (4, 8, 16, 32, or 64), STAGE (bool), TREE (bool)
// Inputs: dn (F32, [rows * topk, hidden]), weights (F32, [rows * topk]),
//         tail (F32, [conv_k - 1, hidden]), conv_w (F32/BF16/F16, [hidden, conv_k]),
//         resid (F32, [rows, hidden]), conv_src (I32, [16 * 3] or dummy),
//         rows (U32), hidden (U32), topk (U32), conv_k (U32), conv_div (F32)
// Outputs: out (F32, [rows, hidden]), pending (F32, [rows, hidden] or dummy)
// Launch: grid = [hidden, min(rows, 32), 1], group = [32, min(rows, 32), 1]

#pragma clang fp contract(off)
const uint c = thread_position_in_grid.x;
const uint lane = thread_position_in_threadgroup.x;
const uint H = hidden;
const uint R = rows;

threadgroup float tg_m[MAX_R][32];

if constexpr (MAX_R <= 32) {
  const uint t = thread_position_in_threadgroup.y;
  float acc = 0.0f;
  if (c < H && t < R) {
    const ulong base_slot = ulong(t) * ulong(topk);
    for (uint k = 0u; k < topk; ++k) {
      const ulong slot = base_slot + ulong(k);
      acc = fma(weights[slot], dn[slot * ulong(H) + ulong(c)], acc);
    }
    tg_m[t][lane] = acc;
    if (STAGE) {
      pending[size_t(t) * H + c] = acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (c >= H || t >= R) {
    return;
  }

  const uint KK = conv_k;
  const uint keep = KK - 1u;
  float conv_acc = 0.0f;
  for (uint j = 0u; j < KK; ++j) {
    float v;
    if (TREE) {
      if (j == keep) {
        v = acc;
      } else {
        const uint lag = keep - j;
        const int sr = int(conv_src[t * 3u + (lag - 1u)]);
        v = sr < 0 ? tail[size_t(int(keep) + sr) * H + c] : tg_m[uint(sr)][lane];
      }
    } else {
      const uint s = t + j;
      v = s < keep ? tail[size_t(s) * H + c] : tg_m[s - keep][lane];
    }
    conv_acc += float(conv_w[size_t(c) * KK + j]) * v;
  }
  const float val = (conv_acc + acc) / conv_div;
  out[size_t(t) * H + c] = float(resid[size_t(t) * H + c]) + val;
} else {
  const uint ty = thread_position_in_threadgroup.y;
  const uint nty = threads_per_threadgroup.y;
  for (uint t = ty; t < R; t += nty) {
    if (c < H) {
      const ulong base_slot = ulong(t) * ulong(topk);
      float acc = 0.0f;
      for (uint k = 0u; k < topk; ++k) {
        const ulong slot = base_slot + ulong(k);
        acc = fma(weights[slot], dn[slot * ulong(H) + ulong(c)], acc);
      }
      tg_m[t][lane] = acc;
      if (STAGE) {
        pending[size_t(t) * H + c] = acc;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (c >= H) {
    return;
  }
  const uint KK = conv_k;
  const uint keep = KK - 1u;
  for (uint t = ty; t < R; t += nty) {
    const float acc = tg_m[t][lane];
    float conv_acc = 0.0f;
    for (uint j = 0u; j < KK; ++j) {
      float v;
      if (TREE) {
        if (j == keep) {
          v = acc;
        } else {
          const uint lag = keep - j;
          const int sr = int(conv_src[t * 3u + (lag - 1u)]);
          v = sr < 0 ? tail[size_t(int(keep) + sr) * H + c] : tg_m[uint(sr)][lane];
        }
      } else {
        const uint s = t + j;
        v = s < keep ? tail[size_t(s) * H + c] : tg_m[s - keep][lane];
      }
      conv_acc += float(conv_w[size_t(c) * KK + j]) * v;
    }
    const float val = (conv_acc + acc) / conv_div;
    out[size_t(t) * H + c] = float(resid[size_t(t) * H + c]) + val;
  }
}
