// qk_norm_rope_kv: clean-room per-head RMSNorm (optional), 1D split-half RoPE, and KV cache append.
// Input qkv: [seq_len, q_dim + 2 * kv_dim] where q_dim = n_q_heads * HEAD_DIM, kv_dim = n_kv_heads * HEAD_DIM.
// Outputs:
//   q_out:   [seq_len, n_q_heads, HEAD_DIM] (OutT)
//   k_cache: [n_kv_heads, kv_max_seq, HEAD_DIM] (KvT) written at pos_offset + t
//   v_cache: [n_kv_heads, kv_max_seq, HEAD_DIM] (KvT) written at pos_offset + t
// Launch: grid = [32 * (n_q_heads + 2 * n_kv_heads), seq_len, 1], group = [32, 1, 1].
// Templates: HEAD_DIM (64 or 128), HAS_QK_NORM (bool), OutT, KvT.

const uint lane = thread_index_in_simdgroup;
const uint h_global = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;

const uint u_nq = uint(n_q_heads);
const uint u_nkv = uint(n_kv_heads);
const uint u_seq = uint(seq_len);
const uint u_pos_off = uint(pos_offset);
const uint u_kv_max = uint(kv_max_seq);

if (t >= u_seq || h_global >= (u_nq + 2u * u_nkv)) {
  return;
}

const uint q_dim = u_nq * uint(HEAD_DIM);
const uint kv_dim = u_nkv * uint(HEAD_DIM);
const uint total_dim = q_dim + 2u * kv_dim;
const size_t row_base = size_t(t) * size_t(total_dim);
const float pos_f = float(u_pos_off + t);

if (h_global >= u_nq + u_nkv) {
  // V slice: copy directly to v_cache[vh, pos_offset + t, :]
  const uint vh = h_global - u_nq - u_nkv;
  const size_t src_base = row_base + size_t(q_dim + kv_dim + vh * uint(HEAD_DIM));
  const size_t dst_base = (size_t(vh) * size_t(u_kv_max) + size_t(u_pos_off + t)) * size_t(HEAD_DIM);
  for (uint d = lane; d < uint(HEAD_DIM); d += 32u) {
    v_cache[dst_base + d] = static_cast<KvT>(float(qkv[src_base + d]));
  }
  return;
}

const bool is_q = (h_global < u_nq);
const uint h = is_q ? h_global : (h_global - u_nq);
const size_t src_base = is_q
    ? (row_base + size_t(h * uint(HEAD_DIM)))
    : (row_base + size_t(q_dim + h * uint(HEAD_DIM)));

constexpr uint HALF_D = uint(HEAD_DIM) / 2u;
constexpr uint PAIRS_PER_LANE = HALF_D / 32u; // 1 for HEAD_DIM=64, 2 for HEAD_DIM=128

float x_lo[PAIRS_PER_LANE];
float x_hi[PAIRS_PER_LANE];
float ss = 0.0f;

#pragma unroll
for (uint p = 0u; p < PAIRS_PER_LANE; ++p) {
  const uint idx0 = lane + p * 32u;
  const uint idx1 = idx0 + HALF_D;
  const float a = float(qkv[src_base + idx0]);
  const float b = float(qkv[src_base + idx1]);
  x_lo[p] = a;
  x_hi[p] = b;
  ss += a * a + b * b;
}

if (HAS_QK_NORM) {
  ss = simd_sum(ss);
  const float inv = metal::precise::rsqrt(ss / float(HEAD_DIM) + eps);
#pragma unroll
  for (uint p = 0u; p < PAIRS_PER_LANE; ++p) {
    const uint idx0 = lane + p * 32u;
    const uint idx1 = idx0 + HALF_D;
    const float w0 = is_q ? float(q_norm_w[idx0]) : float(k_norm_w[idx0]);
    const float w1 = is_q ? float(q_norm_w[idx1]) : float(k_norm_w[idx1]);
    x_lo[p] = float(static_cast<OutT>(x_lo[p] * inv * w0));
    x_hi[p] = float(static_cast<OutT>(x_hi[p] * inv * w1));
  }
}

const float log_theta = log(rope_theta);
const float inv_d = -2.0f / float(HEAD_DIM);

#pragma unroll
for (uint p = 0u; p < PAIRS_PER_LANE; ++p) {
  const uint idx0 = lane + p * 32u;
  const uint idx1 = idx0 + HALF_D;
  const float freq = exp(log_theta * float(idx0) * inv_d);
  const float angle = pos_f * freq;
  const float c = cos(angle);
  const float s = sin(angle);
  const float a = x_lo[p];
  const float b = x_hi[p];
  const float r0 = a * c - b * s;
  const float r1 = b * c + a * s;
  if (is_q) {
    const size_t dst = (size_t(t) * size_t(u_nq) + size_t(h)) * size_t(HEAD_DIM);
    q_out[dst + idx0] = static_cast<OutT>(r0);
    q_out[dst + idx1] = static_cast<OutT>(r1);
  } else {
    const size_t dst = (size_t(h) * size_t(u_kv_max) + size_t(u_pos_off + t)) * size_t(HEAD_DIM);
    k_cache[dst + idx0] = static_cast<KvT>(r0);
    k_cache[dst + idx1] = static_cast<KvT>(r1);
  }
}
