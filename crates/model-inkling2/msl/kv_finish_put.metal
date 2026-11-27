// kv_finish_put: written for hivengine. Fuses K L2-clip, V unit RMS per head, and store
// write (BF16/F32) into one single launch (1 barrier + 2 launches saved per visit, zero intermediate V-norm buffer).
// Exact same lane-strided simd_sum order as ops::l2_clip (z==0) and 4-SG partial order as ops::rms_norm for D<=128
// (z==1) -> 100% bit-identical to l2_clip + rms_per_head + kv_put.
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
const size_t src_base = (size_t(row) * H + h) * D;
const size_t dst_slot = size_t((uint(pos0) + row - uint(origin)) % uint(cap));
const size_t dst_base = dst_slot * W + size_t(h) * D;

if (!is_v) {
  if (sg != 0u) return;
  float acc = 0.0f;
  for (uint i = lane; i < D; i += 32u) {
    const float u = float(kc[src_base + i]);
    acc += u * u;
  }
  acc = simd_sum(acc);
  const float n = metal::precise::sqrt(acc);
  const float f = min(qk_clip / (n + 1e-6f), 1.0f);
  for (uint i = lane; i < D; i += 32u) {
    const float u = float(kc[src_base + i]);
    ks[dst_base + i] = static_cast<StT>(u * f);
  }
} else {
  threadgroup float partial[4];
  float acc = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    const float v = float(vc[src_base + i]);
    acc += v * v;
  }
  acc = simd_sum(acc);
  if (lane == 0u) partial[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((partial[0] + partial[1]) + partial[2]) + partial[3];
  const float inv = metal::precise::rsqrt(total / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    vs[dst_base + i] = static_cast<StT>(float(vc[src_base + i]) * inv);
  }
}
