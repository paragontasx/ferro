// kv_conv_put: written for hivengine. Fuses K & V short_conv (static or dynamic, with
// optional Mode::Step pending staging and optional TREE parent conv) + K L2-clip + V unit RMS per head + BF16/F32
// store write into ONE dispatch (eliminates 2 dispatches, 1 barrier, and both intermediate kc/vc buffers per visit).
// Grid: [hkv, rows, 2], TG: [128, 1, 1] (hd <= 128). z == 0: K, z == 1: V.
#pragma clang fp contract(off)
const uint h = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const bool is_v = threadgroup_position_in_grid.z != 0u;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const uint H = uint(hkv);
const uint D = uint(hd);
const uint W = H * D;
const uint KK = uint(K);
const uint keep = KK - 1u;

const device float* tail = is_v ? v_tail : k_tail;
const device float* x = is_v ? vp : kp;
const device WT* w = is_v ? vw : kw;
const device float* proj = is_v ? v_proj : k_proj;
device PendT* pend = is_v ? v_pend : k_pend;

threadgroup float partial[4];
float val = 0.0f;
if (tid < D) {
  const uint c = h * D + tid;
  const float xcur = x[size_t(row) * W + c];
  if (STAGE) {
    pend[size_t(row) * W + c] = static_cast<PendT>(xcur);
  }
  float acc = 0.0f;
  if (DYN) {
    const size_t pb = size_t(row) * H * KK + size_t(h) * KK;
    for (uint lag = 0u; lag < KK; ++lag) {
      float v;
      if (TREE) {
        if (lag == 0u) {
          v = xcur;
        } else {
          const int sr = int(conv_src[row * 3u + (lag - 1u)]);
          v = sr < 0 ? tail[size_t(int(keep) + sr) * W + c] : x[size_t(sr) * W + c];
        }
      } else {
        const uint s = row + keep - lag;
        v = s < keep ? tail[size_t(s) * W + c] : x[size_t(s - keep) * W + c];
      }
      const float tap = float(w[size_t(lag) * W + c]) + proj[pb + lag];
      acc += tap * v;
    }
  } else {
    for (uint j = 0u; j < KK; ++j) {
      float v;
      if (TREE) {
        if (j == keep) {
          v = xcur;
        } else {
          const uint lag = keep - j;
          const int sr = int(conv_src[row * 3u + (lag - 1u)]);
          v = sr < 0 ? tail[size_t(int(keep) + sr) * W + c] : x[size_t(sr) * W + c];
        }
      } else {
        const uint s = row + j;
        v = s < keep ? tail[size_t(s) * W + c] : x[size_t(s - keep) * W + c];
      }
      acc += float(w[size_t(c) * KK + j]) * v;
    }
  }
  val = (acc + xcur) / div;
}

const float sq = (tid < D) ? (val * val) : 0.0f;
const float sg_sq = simd_sum(sq);
if (lane == 0u) partial[sg] = sg_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float total = ((partial[0] + partial[1]) + partial[2]) + partial[3];

if (tid < D) {
  const size_t dst_slot = size_t((uint(pos0) + row - uint(origin)) % uint(cap));
  const size_t dst_base = dst_slot * W + size_t(h) * D;
  if (!is_v) {
    const float n = metal::precise::sqrt(total);
    const float f = min(qk_clip / (n + 1e-6f), 1.0f);
    ks[dst_base + tid] = static_cast<StT>(val * f);
  } else {
    const float inv = metal::precise::rsqrt(total / float(D) + eps);
    vs[dst_base + tid] = static_cast<StT>(val * inv);
  }
}
