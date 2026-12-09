// Clean-room multi-slot 2D-parallel fused MoE weighted reduction + static short_conv + residual add
// (+ optional per-lane Mode::Step pending staging + optional per-lane VerifyTree parent conv_src)
// for up to 8 concurrent slot slices per launch (`1 <= rows_s <= 16` per slice).
//
// Strictly 0-ULP bit-identical to looping `hrnax_moe_reduce_conv_resid` per slice.
//
// Templates: MAX_R (4, 8, or 16), ANY_STAGE (bool), ANY_TREE (bool)
// Preprocessor: MOE_MULTI_ANY_STAGE (0/1), MOE_MULTI_ANY_TREE (0/1)
// Inputs:
//   dn (F32, [span_rows * topk, hidden]), weights (F32, [span_rows * topk]),
//   conv_w (F32/BF16/F16, [hidden, conv_k]), resid (F32, [span_rows, hidden]),
//   meta (U32, [5 + 8 * 4]):
//     [0] hidden, [1] topk, [2] conv_k, [3] conv_div_bits (f32 bits), [4] n_lanes (<= 8)
//     lane l in 0..8 at 5 + l * 4: [rel_row_off, rows, stage_flag, tree_flag]
//   tail0..tail7 (F32, [conv_k - 1, hidden])
//   csrc0..csrc7 (I32, [rows_s * 3]) -- bound only when MOE_MULTI_ANY_TREE == 1
// Outputs:
//   out (F32, [span_rows, hidden])
//   pend0..pend7 (F32, [rows_s, hidden]) -- bound only when MOE_MULTI_ANY_STAGE == 1
// Launch: grid = [hidden, max_slot_rows, n_lanes], group = [min(hidden, 32), max_slot_rows, 1]

#pragma clang fp contract(off)
const uint c = thread_position_in_grid.x;
const uint lane = thread_position_in_threadgroup.x;
const uint t = thread_position_in_threadgroup.y;
const uint slot_idx = threadgroup_position_in_grid.z;

const uint n_lanes = meta[4];
if (slot_idx >= n_lanes) {
  return;
}

const uint H = meta[0];
const uint topk = meta[1];
const uint KK = meta[2];
const float conv_div = as_type<float>(meta[3]);

const uint mbase = 5u + slot_idx * 4u;
const uint row_off = meta[mbase + 0u];
const uint R = meta[mbase + 1u];

const device float* tail = tail0;
switch (slot_idx) {
  case 1u: tail = tail1; break;
  case 2u: tail = tail2; break;
  case 3u: tail = tail3; break;
  case 4u: tail = tail4; break;
  case 5u: tail = tail5; break;
  case 6u: tail = tail6; break;
  case 7u: tail = tail7; break;
  default: break;
}

#if MOE_MULTI_ANY_STAGE
const uint stage_flag = meta[mbase + 2u];
device float* pending = pend0;
switch (slot_idx) {
  case 1u: pending = pend1; break;
  case 2u: pending = pend2; break;
  case 3u: pending = pend3; break;
  case 4u: pending = pend4; break;
  case 5u: pending = pend5; break;
  case 6u: pending = pend6; break;
  case 7u: pending = pend7; break;
  default: break;
}
#endif

#if MOE_MULTI_ANY_TREE
const uint tree_flag = meta[mbase + 3u];
const device int* conv_src = csrc0;
switch (slot_idx) {
  case 1u: conv_src = csrc1; break;
  case 2u: conv_src = csrc2; break;
  case 3u: conv_src = csrc3; break;
  case 4u: conv_src = csrc4; break;
  case 5u: conv_src = csrc5; break;
  case 6u: conv_src = csrc6; break;
  case 7u: conv_src = csrc7; break;
  default: break;
}
#endif

threadgroup float tg_m[MAX_R][32];

float acc = 0.0f;
if (c < H && t < R) {
  const ulong base_slot = ulong(row_off + t) * ulong(topk);
  for (uint k = 0u; k < topk; ++k) {
    const ulong slot = base_slot + ulong(k);
    acc = fma(weights[slot], dn[slot * ulong(H) + ulong(c)], acc);
  }
  tg_m[t][lane] = acc;
#if MOE_MULTI_ANY_STAGE
  if constexpr (ANY_STAGE) {
    if (stage_flag != 0u) {
      pending[size_t(t) * H + c] = acc;
    }
  }
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (c >= H || t >= R) {
  return;
}

const uint keep = KK - 1u;
float conv_acc = 0.0f;
for (uint j = 0u; j < KK; ++j) {
  float v;
#if MOE_MULTI_ANY_TREE
  if constexpr (ANY_TREE) {
    if (tree_flag != 0u) {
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
  } else {
    const uint s = t + j;
    v = s < keep ? tail[size_t(s) * H + c] : tg_m[s - keep][lane];
  }
#else
  const uint s = t + j;
  v = s < keep ? tail[size_t(s) * H + c] : tg_m[s - keep][lane];
#endif
  conv_acc += float(conv_w[size_t(c) * KK + j]) * v;
}
const float val = (conv_acc + acc) / conv_div;
const size_t out_idx = size_t(row_off + t) * H + c;
out[out_idx] = float(resid[out_idx]) + val;
