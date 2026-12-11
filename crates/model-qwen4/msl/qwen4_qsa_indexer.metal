// qwen4_qsa_indexer.metal: clean-room Metal kernels for Qwen4 Sparse Attention (QSA)
// compressed MQA indexer (2K..1M context):
// 1. Q_idx split + (1 + q_layernorm) + partial NeoX RoPE
// 2. K_idx group mean-pool (FP32) + (1 + k_layernorm) + group-start partial RoPE -> F16 cache
// 3. Rolling unfinished K_idx tail buffer update (FP32)
// 4. Parallel MQA group scoring: sum_h(relu(Q_idx[h] . K_group)) / sqrt(idx_dim)
// 5. Exact deterministic Radix-Select top-K groups (lower group index wins ties),
//    ascending group emission, expansion to KV token positions, and unfinished tail append.
#pragma clang fp contract(off)

#if defined(QWEN4_QSA_IDX_Q_NORM_ROPE)
// Splits Q_idx from iqk[t, 0..idx_n_heads*idx_head_dim], applies (1 + q_layernorm) RMSNorm
// and partial NeoX RoPE at position (pos0 + t).
// One 32-lane simdgroup owns one (t, h).
const uint h = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(idx_n_heads);
if (h >= nqh || t >= uint(rows)) return;

const uint nkh = uint(idx_kv_heads);
const uint d = uint(idx_head_dim);
const uint rdim = uint(idx_rotary_dim);
const uint half_r = rdim >> 1u;
const size_t iqk_stride = size_t(nqh + nkh) * size_t(d);
const size_t src = size_t(t) * iqk_stride + size_t(h) * size_t(d);
const size_t dst = (size_t(t) * size_t(nqh) + size_t(h)) * size_t(d);

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float v = float(iqk[src + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);
const float pos = float(uint(pos0) + t);

for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(iqk[src + j]) * inv) * (1.0f + float(q_layernorm[j]));
  const float x1 = (float(iqk[src + j + half_r]) * inv) * (1.0f + float(q_layernorm[j + half_r]));
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  q_idx[dst + j] = x0 * c - x1 * s;
  q_idx[dst + j + half_r] = x1 * c + x0 * s;
}
for (uint j = rdim + lane; j < d; j += 32u) {
  q_idx[dst + j] = (float(iqk[src + j]) * inv) * (1.0f + float(q_layernorm[j]));
}

#elif defined(QWEN4_QSA_IDX_Q_NORM_MROPE)
// Splits Q_idx from iqk, applies (1 + q_layernorm) RMSNorm + interleaved 3D partial NeoX mRoPE.
const uint h = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(idx_n_heads);
if (h >= nqh || t >= uint(rows)) return;

const uint nkh = uint(idx_kv_heads);
const uint d = uint(idx_head_dim);
const uint rdim = uint(idx_rotary_dim);
const uint half_r = rdim >> 1u;
const uint r = uint(rows);
const size_t iqk_stride = size_t(nqh + nkh) * size_t(d);
const size_t src = size_t(t) * iqk_stride + size_t(h) * size_t(d);
const size_t dst = (size_t(t) * size_t(nqh) + size_t(h)) * size_t(d);

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float v = float(iqk[src + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);

for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(iqk[src + j]) * inv) * (1.0f + float(q_layernorm[j]));
  const float x1 = (float(iqk[src + j + half_r]) * inv) * (1.0f + float(q_layernorm[j + half_r]));
  const uint axis = mrope_axis[j];
  const float pos = float(pos3d[size_t(axis) * size_t(r) + size_t(t)]);
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  q_idx[dst + j] = x0 * c - x1 * s;
  q_idx[dst + j + half_r] = x1 * c + x0 * s;
}
for (uint j = rdim + lane; j < d; j += 32u) {
  q_idx[dst + j] = (float(iqk[src + j]) * inv) * (1.0f + float(q_layernorm[j]));
}

#elif defined(QWEN4_QSA_IDX_COMPRESS_GROUPS)
// Mean-pools each newly completed group g in [start_group, start_group + num_new_groups)
// in FP32 from (k_raw_tail for abs_pos < pos0, iqk for abs_pos >= pos0), applies
// (1 + k_layernorm) RMSNorm and partial NeoX RoPE at group-start position (g * compress_ratio),
// and stores into F16 k_groups[g, kh, :].
// One 32-lane simdgroup owns one (gi, kh).
const uint kh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint gi = thread_position_in_grid.y;
const uint nkh = uint(idx_kv_heads);
if (kh >= nkh || gi >= uint(num_new_groups)) return;

const uint g = uint(start_group) + gi;
const uint comp = uint(compress_ratio);
const uint p0 = uint(pos0);
const uint nqh = uint(idx_n_heads);
const uint d = uint(idx_head_dim);
const uint rdim = uint(idx_rotary_dim);
const uint half_r = rdim >> 1u;
const float inv_c = 1.0f / float(comp);

const size_t iqk_stride = size_t(nqh + nkh) * size_t(d);
const size_t k_off_in_iqk = size_t(nqh) * size_t(d) + size_t(kh) * size_t(d);
const size_t tail_stride = size_t(nkh) * size_t(d);
const size_t kh_off = size_t(kh) * size_t(d);
const uint g_start = g * comp;

// Pass 1: mean-pool across compress_ratio tokens and accumulate sum-of-squares for RMSNorm.
float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  float sum = 0.0f;
  for (uint s = 0u; s < comp; ++s) {
    const uint abs_pos = g_start + s;
    if (abs_pos < p0) {
      sum += float(k_raw_tail[size_t(s) * tail_stride + kh_off + size_t(i)]);
    } else {
      const uint t = abs_pos - p0;
      sum += float(iqk[size_t(t) * iqk_stride + k_off_in_iqk + size_t(i)]);
    }
  }
  const float mean_v = sum * inv_c;
  ss += mean_v * mean_v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);
const float pos = float(int(g_start) - int(rope_delta));
const size_t dst = (size_t(g) * size_t(nkh) + size_t(kh)) * size_t(d);

// Pass 2: normalize rotary pairs + apply group-start partial NeoX RoPE -> F16.
for (uint j = lane; j < half_r; j += 32u) {
  float s0 = 0.0f;
  float s1 = 0.0f;
  for (uint s = 0u; s < comp; ++s) {
    const uint abs_pos = g_start + s;
    if (abs_pos < p0) {
      const size_t tb = size_t(s) * tail_stride + kh_off;
      s0 += float(k_raw_tail[tb + size_t(j)]);
      s1 += float(k_raw_tail[tb + size_t(j + half_r)]);
    } else {
      const uint t = abs_pos - p0;
      const size_t ib = size_t(t) * iqk_stride + k_off_in_iqk;
      s0 += float(iqk[ib + size_t(j)]);
      s1 += float(iqk[ib + size_t(j + half_r)]);
    }
  }
  const float x0 = ((s0 * inv_c) * inv) * (1.0f + float(k_layernorm[j]));
  const float x1 = ((s1 * inv_c) * inv) * (1.0f + float(k_layernorm[j + half_r]));
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float sn = metal::precise::sin(angle);
  k_groups[dst + j] = float16_t(x0 * c - x1 * sn);
  k_groups[dst + j + half_r] = float16_t(x1 * c + x0 * sn);
}

// Pass 3: normalize non-rotary dimensions -> F16.
for (uint j = rdim + lane; j < d; j += 32u) {
  float sum = 0.0f;
  for (uint s = 0u; s < comp; ++s) {
    const uint abs_pos = g_start + s;
    if (abs_pos < p0) {
      sum += float(k_raw_tail[size_t(s) * tail_stride + kh_off + size_t(j)]);
    } else {
      const uint t = abs_pos - p0;
      sum += float(iqk[size_t(t) * iqk_stride + k_off_in_iqk + size_t(j)]);
    }
  }
  const float v = ((sum * inv_c) * inv) * (1.0f + float(k_layernorm[j]));
  k_groups[dst + j] = float16_t(v);
}

#elif defined(QWEN4_QSA_IDX_COMPRESS_GROUPS_MROPE)
// Same as QWEN4_QSA_IDX_COMPRESS_GROUPS, using explicit 3D group-start positions
// `group_pos3d [num_new_groups, 3]` (T, H, W) + `mrope_axis`.
const uint kh = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint gi = thread_position_in_grid.y;
const uint nkh = uint(idx_kv_heads);
if (kh >= nkh || gi >= uint(num_new_groups)) return;

const uint g = uint(start_group) + gi;
const uint comp = uint(compress_ratio);
const uint p0 = uint(pos0);
const uint nqh = uint(idx_n_heads);
const uint d = uint(idx_head_dim);
const uint rdim = uint(idx_rotary_dim);
const uint half_r = rdim >> 1u;
const float inv_c = 1.0f / float(comp);

const size_t iqk_stride = size_t(nqh + nkh) * size_t(d);
const size_t k_off_in_iqk = size_t(nqh) * size_t(d) + size_t(kh) * size_t(d);
const size_t tail_stride = size_t(nkh) * size_t(d);
const size_t kh_off = size_t(kh) * size_t(d);
const uint g_start = g * comp;

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  float sum = 0.0f;
  for (uint s = 0u; s < comp; ++s) {
    const uint abs_pos = g_start + s;
    if (abs_pos < p0) {
      sum += float(k_raw_tail[size_t(s) * tail_stride + kh_off + size_t(i)]);
    } else {
      const uint t = abs_pos - p0;
      sum += float(iqk[size_t(t) * iqk_stride + k_off_in_iqk + size_t(i)]);
    }
  }
  const float mean_v = sum * inv_c;
  ss += mean_v * mean_v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);
const size_t dst = (size_t(g) * size_t(nkh) + size_t(kh)) * size_t(d);
const size_t gp_base = size_t(gi) * 3u;

for (uint j = lane; j < half_r; j += 32u) {
  float s0 = 0.0f;
  float s1 = 0.0f;
  for (uint s = 0u; s < comp; ++s) {
    const uint abs_pos = g_start + s;
    if (abs_pos < p0) {
      const size_t tb = size_t(s) * tail_stride + kh_off;
      s0 += float(k_raw_tail[tb + size_t(j)]);
      s1 += float(k_raw_tail[tb + size_t(j + half_r)]);
    } else {
      const uint t = abs_pos - p0;
      const size_t ib = size_t(t) * iqk_stride + k_off_in_iqk;
      s0 += float(iqk[ib + size_t(j)]);
      s1 += float(iqk[ib + size_t(j + half_r)]);
    }
  }
  const float x0 = ((s0 * inv_c) * inv) * (1.0f + float(k_layernorm[j]));
  const float x1 = ((s1 * inv_c) * inv) * (1.0f + float(k_layernorm[j + half_r]));
  const uint axis = mrope_axis[j];
  const float pos = float(group_pos3d[gp_base + size_t(axis)]);
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float sn = metal::precise::sin(angle);
  k_groups[dst + j] = float16_t(x0 * c - x1 * sn);
  k_groups[dst + j + half_r] = float16_t(x1 * c + x0 * sn);
}

for (uint j = rdim + lane; j < d; j += 32u) {
  float sum = 0.0f;
  for (uint s = 0u; s < comp; ++s) {
    const uint abs_pos = g_start + s;
    if (abs_pos < p0) {
      sum += float(k_raw_tail[size_t(s) * tail_stride + kh_off + size_t(j)]);
    } else {
      const uint t = abs_pos - p0;
      sum += float(iqk[size_t(t) * iqk_stride + k_off_in_iqk + size_t(j)]);
    }
  }
  const float v = ((sum * inv_c) * inv) * (1.0f + float(k_layernorm[j]));
  k_groups[dst + j] = float16_t(v);
}

#elif defined(QWEN4_QSA_IDX_UPDATE_TAIL)
// Copies incoming raw K_idx tokens belonging to the post-chunk unfinished tail into k_raw_tail (F32).
const uint idx = thread_position_in_grid.x;
const uint c_idx = thread_position_in_grid.y;
const uint idx_k_len = uint(idx_kv_heads) * uint(idx_head_dim);
if (idx >= idx_k_len || c_idx >= uint(copy_count)) return;

const uint abs_pos = uint(copy_start_pos) + c_idx;
const uint slot = abs_pos - uint(tail_start_pos);
const uint t = abs_pos - uint(pos0);
const uint d = uint(idx_head_dim);
const size_t iqk_stride = size_t(uint(idx_n_heads) + uint(idx_kv_heads)) * size_t(d);
const size_t k_off_in_iqk = size_t(uint(idx_n_heads)) * size_t(d);

k_raw_tail[size_t(slot) * size_t(idx_k_len) + size_t(idx)] =
    float(iqk[size_t(t) * iqk_stride + k_off_in_iqk + size_t(idx)]);

#elif defined(QWEN4_QSA_IDX_SCORE_GROUPS)
// Scores every complete group g < (pos0 + t + 1) / compress_ratio for query token t:
//   scores[t, g] = sum_{h=0..idx_n_heads}(relu(dot(Q_idx[t, h], K_group[g, kh]))) * inv_sqrt_idx
// One 32-lane simdgroup owns one (g, t), loading K_group once into registers across all Q heads.
const uint g = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint stride = uint(score_stride);
if (g >= stride || t >= uint(rows)) return;

const uint total_len = uint(pos0) + t + 1u;
const uint num_complete = total_len / uint(compress_ratio);
if (total_len <= uint(budget) || g >= num_complete) return;

const uint nqh = uint(idx_n_heads);
const uint nkh = uint(idx_kv_heads);
const uint gqa = nqh / nkh;
const uint d = uint(idx_head_dim);

float total = 0.0f;
if (VEC4) {
  constexpr uint D4 = uint(V4_SLOTS) * 32u;
  const device half4* kg4 = reinterpret_cast<const device half4*>(k_groups);
  const device float4* qi4 = reinterpret_cast<const device float4*>(q_idx);
  for (uint kh = 0u; kh < nkh; ++kh) {
    const size_t k_base4 = (size_t(g) * size_t(nkh) + size_t(kh)) * size_t(D4);
    float4 k_reg[V4_SLOTS];
    #pragma unroll
    for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
      k_reg[vi] = float4(kg4[k_base4 + vi * 32u + lane]);
    }
    const uint h_start = kh * gqa;
    const uint h_end = h_start + gqa;
    for (uint h = h_start; h < h_end; ++h) {
      const size_t q_base4 = (size_t(t) * size_t(nqh) + size_t(h)) * size_t(D4);
      float dot = 0.0f;
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        const float4 qv = qi4[q_base4 + vi * 32u + lane];
        dot = fma(qv.x, k_reg[vi].x, dot);
        dot = fma(qv.y, k_reg[vi].y, dot);
        dot = fma(qv.z, k_reg[vi].z, dot);
        dot = fma(qv.w, k_reg[vi].w, dot);
      }
      dot = simd_sum(dot);
      if (dot > 0.0f) {
        total += dot;
      }
    }
  }
} else {
  for (uint kh = 0u; kh < nkh; ++kh) {
    const size_t k_base = (size_t(g) * size_t(nkh) + size_t(kh)) * size_t(d);
    float k_reg[D_SLOTS];
    for (uint di = 0u; di < uint(D_SLOTS); ++di) {
      const uint j = lane + di * 32u;
      k_reg[di] = (j < d) ? float(k_groups[k_base + j]) : 0.0f;
    }
    const uint h_start = kh * gqa;
    const uint h_end = h_start + gqa;
    for (uint h = h_start; h < h_end; ++h) {
      const size_t q_base = (size_t(t) * size_t(nqh) + size_t(h)) * size_t(d);
      float dot = 0.0f;
      for (uint di = 0u; di < uint(D_SLOTS); ++di) {
        const uint j = lane + di * 32u;
        if (j < d) {
          dot += float(q_idx[q_base + j]) * k_reg[di];
        }
      }
      dot = simd_sum(dot);
      if (dot > 0.0f) {
        total += dot;
      }
    }
  }
}

if (lane == 0u) {
  scores[size_t(t) * size_t(stride) + size_t(g)] = total * inv_sqrt_idx;
}

#elif defined(QWEN4_QSA_IDX_SELECT_TOPK)
// Exact deterministic Radix-Select top-K over complete groups [0, num_complete) for query row t.
// Tie-breaking: higher score wins; on exact tie, lower group index wins.
// Emits selected groups in strictly ascending group index order, expands each group to
// `compress_ratio` KV token positions, and appends the unfinished tail [tail_start, total_len).
// Launch: grid = [256, rows, 1], group = [256, 1, 1] (one 256-thread threadgroup per query row t).
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint t = threadgroup_position_in_grid.y;
if (t >= uint(rows)) return;

const uint total_len = uint(pos0) + t + 1u;
const uint comp = uint(compress_ratio);
const uint num_complete = total_len / comp;
const uint k_groups_budget = uint(group_budget);
const uint m_sel = uint(max_sel);
const size_t pos_row = size_t(t) * size_t(m_sel);

// Uniform fast-paths: dense when total_len <= budget or all complete groups fit within budget.
if (total_len <= uint(budget) || num_complete <= k_groups_budget) {
  for (uint p = tid; p < total_len; p += 256u) {
    selected_pos[pos_row + size_t(p)] = p;
  }
  if (tid == 0u) {
    selected_counts[t] = total_len;
  }
  return;
}

const uint tail_start = num_complete * comp;
const uint tail_len = total_len - tail_start;

if (k_groups_budget == 0u) {
  if (tid < tail_len) {
    selected_pos[pos_row + size_t(tid)] = tail_start + tid;
  }
  if (tid == 0u) {
    selected_counts[t] = tail_len;
  }
  return;
}

const size_t score_row = size_t(t) * size_t(uint(score_stride));

threadgroup atomic_uint hist[256];
threadgroup uint tg_prefix;
threadgroup uint tg_rem;
threadgroup uint sg_eq_totals[8];
threadgroup uint sg_sel_totals[8];

uint prefix = 0u;
uint rem = k_groups_budget;

// 4 passes of 8-bit MSB-first Radix Select to find the exact 32-bit order-preserving pivot key.
for (uint pass = 0u; pass < 4u; ++pass) {
  const uint shift = (3u - pass) * 8u;
  const uint prefix_mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));

  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint g = tid; g < num_complete; g += 256u) {
    const uint rb0 = as_type<uint>(scores[score_row + size_t(g)]);
    const uint raw_bits = (rb0 == 0x80000000u) ? 0u : rb0;
    const bool is_nan = (raw_bits & 0x7FFFFFFFu) > 0x7F800000u;
    const uint key = is_nan
        ? 0u
        : (raw_bits ^ ((raw_bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u));
    if ((key & prefix_mask) == prefix) {
      const uint bucket = (key >> shift) & 0xFFu;
      atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint acc = 0u;
    uint chosen = 0u;
    uint prev_acc = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
      if (acc + c >= rem) {
        chosen = uint(b);
        prev_acc = acc;
        break;
      }
      acc += c;
    }
    tg_prefix = prefix | (chosen << shift);
    tg_rem = rem - prev_acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prefix = tg_prefix;
  rem = tg_rem;
}

const uint pivot = prefix;
const uint eq_budget = rem;

// Parallel ascending-order collection: keep all (key > pivot) plus the first `eq_budget`
// lowest group indices with (key == pivot), expanding directly into KV token positions.
uint eq_taken = 0u;
uint out_cursor = 0u;

for (uint base = 0u; base < num_complete; base += 256u) {
  const uint g = base + tid;
  const bool in_range = (g < num_complete);
  uint key = 0u;
  if (in_range) {
    const uint rb0 = as_type<uint>(scores[score_row + size_t(g)]);
    const uint raw_bits = (rb0 == 0x80000000u) ? 0u : rb0;
    const bool is_nan = (raw_bits & 0x7FFFFFFFu) > 0x7F800000u;
    key = is_nan
        ? 0u
        : (raw_bits ^ ((raw_bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u));
  }
  const bool is_gt = in_range && (key > pivot);
  const bool is_eq = in_range && (key == pivot);

  const uint eq_v = is_eq ? 1u : 0u;
  const uint eq_ex = simd_prefix_exclusive_sum(eq_v);
  const uint eq_sg = simd_sum(eq_v);
  if (lane == 0u) {
    sg_eq_totals[sg] = eq_sg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint eq_off = 0u;
  uint eq_chunk = 0u;
  for (uint s = 0u; s < 8u; ++s) {
    if (s < sg) eq_off += sg_eq_totals[s];
    eq_chunk += sg_eq_totals[s];
  }
  const uint eq_rank = eq_taken + eq_off + eq_ex;
  const bool take = is_gt || (is_eq && (eq_rank < eq_budget));

  const uint take_v = take ? 1u : 0u;
  const uint sel_ex = simd_prefix_exclusive_sum(take_v);
  const uint sel_sg = simd_sum(take_v);
  if (lane == 0u) {
    sg_sel_totals[sg] = sel_sg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sel_off = 0u;
  uint sel_chunk = 0u;
  for (uint s = 0u; s < 8u; ++s) {
    if (s < sg) sel_off += sg_sel_totals[s];
    sel_chunk += sg_sel_totals[s];
  }

  if (take) {
    const uint slot = out_cursor + sel_off + sel_ex;
    const size_t dst_base = pos_row + size_t(slot) * size_t(comp);
    const uint g_start = g * comp;
    for (uint s = 0u; s < comp; ++s) {
      selected_pos[dst_base + size_t(s)] = g_start + s;
    }
  }

  eq_taken += eq_chunk;
  out_cursor += sel_chunk;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Append unfinished tail [tail_start, total_len) outside budget.
const uint expanded_len = out_cursor * comp;
for (uint i = tid; i < tail_len; i += 256u) {
  selected_pos[pos_row + size_t(expanded_len + i)] = tail_start + i;
}
if (tid == 0u) {
  selected_counts[t] = expanded_len + tail_len;
}

#elif defined(QWEN4_QSA_IDX_Q_NORM_ROPE_TREE)
// Tree-aware Q_idx split + (1 + q_layernorm) RMSNorm + partial NeoX RoPE using node_depths[t].
const uint h = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint nqh = uint(idx_n_heads);
if (h >= nqh || t >= uint(rows)) return;

const uint nkh = uint(idx_kv_heads);
const uint d = uint(idx_head_dim);
const uint rdim = uint(idx_rotary_dim);
const uint half_r = rdim >> 1u;
const size_t iqk_stride = size_t(nqh + nkh) * size_t(d);
const size_t src = size_t(t) * iqk_stride + size_t(h) * size_t(d);
const size_t dst = (size_t(t) * size_t(nqh) + size_t(h)) * size_t(d);

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float v = float(iqk[src + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);
const float pos = float(uint(pos0) + node_depths[t]);

for (uint j = lane; j < half_r; j += 32u) {
  const float x0 = (float(iqk[src + j]) * inv) * (1.0f + float(q_layernorm[j]));
  const float x1 = (float(iqk[src + j + half_r]) * inv) * (1.0f + float(q_layernorm[j + half_r]));
  const float angle = pos * float(inv_freq[j]);
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  q_idx[dst + j] = x0 * c - x1 * s;
  q_idx[dst + j + half_r] = x1 * c + x0 * s;
}
for (uint j = rdim + lane; j < d; j += 32u) {
  q_idx[dst + j] = (float(iqk[src + j]) * inv) * (1.0f + float(q_layernorm[j]));
}

#elif defined(QWEN4_QSA_IDX_SCORE_GROUPS_TREE)
// Tree-aware MQA group scoring: pre-existing groups read k_groups[g]; path-local groups
// g >= pos0 / compress_ratio are pooled on-the-fly from k_raw_tail + iqk[tree_anc] -> F16 -> dot.
const uint g = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
const uint stride = uint(score_stride);
if (g >= stride || t >= uint(rows)) return;

const uint p0 = uint(pos0);
const uint comp = uint(compress_ratio);
const uint total_len = p0 + node_depths[t] + 1u;
const uint num_complete = total_len / comp;
if (total_len <= uint(budget) || g >= num_complete) return;

const uint nqh = uint(idx_n_heads);
const uint nkh = uint(idx_kv_heads);
const uint gqa = nqh / nkh;
const uint d = uint(idx_head_dim);
const uint pre_groups = p0 / comp;

float total = 0.0f;
if (g < pre_groups) {
  if (VEC4) {
    constexpr uint D4 = uint(V4_SLOTS) * 32u;
    const device half4* kg4 = reinterpret_cast<const device half4*>(k_groups);
    const device float4* qi4 = reinterpret_cast<const device float4*>(q_idx);
    for (uint kh = 0u; kh < nkh; ++kh) {
      const size_t k_base4 = (size_t(g) * size_t(nkh) + size_t(kh)) * size_t(D4);
      float4 k_reg[V4_SLOTS];
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        k_reg[vi] = float4(kg4[k_base4 + vi * 32u + lane]);
      }
      const uint h_start = kh * gqa;
      const uint h_end = h_start + gqa;
      for (uint h = h_start; h < h_end; ++h) {
        const size_t q_base4 = (size_t(t) * size_t(nqh) + size_t(h)) * size_t(D4);
        float dot = 0.0f;
        #pragma unroll
        for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
          const float4 qv = qi4[q_base4 + vi * 32u + lane];
          dot = fma(qv.x, k_reg[vi].x, dot);
          dot = fma(qv.y, k_reg[vi].y, dot);
          dot = fma(qv.z, k_reg[vi].z, dot);
          dot = fma(qv.w, k_reg[vi].w, dot);
        }
        dot = simd_sum(dot);
        if (dot > 0.0f) {
          total += dot;
        }
      }
    }
  } else {
    for (uint kh = 0u; kh < nkh; ++kh) {
      const size_t k_base = (size_t(g) * size_t(nkh) + size_t(kh)) * size_t(d);
      float k_reg[D_SLOTS];
      for (uint di = 0u; di < uint(D_SLOTS); ++di) {
        const uint j = lane + di * 32u;
        k_reg[di] = (j < d) ? float(k_groups[k_base + j]) : 0.0f;
      }
      const uint h_start = kh * gqa;
      const uint h_end = h_start + gqa;
      for (uint h = h_start; h < h_end; ++h) {
        const size_t q_base = (size_t(t) * size_t(nqh) + size_t(h)) * size_t(d);
        float dot = 0.0f;
        for (uint di = 0u; di < uint(D_SLOTS); ++di) {
          const uint j = lane + di * 32u;
          if (j < d) {
            dot += float(q_idx[q_base + j]) * k_reg[di];
          }
        }
        dot = simd_sum(dot);
        if (dot > 0.0f) {
          total += dot;
        }
      }
    }
  }
} else {
  const uint rdim = uint(idx_rotary_dim);
  const uint half_r = rdim >> 1u;
  const float inv_c = 1.0f / float(comp);
  const size_t iqk_stride = size_t(nqh + nkh) * size_t(d);
  const size_t k_off_in_iqk = size_t(nqh) * size_t(d);
  const size_t tail_stride = size_t(nkh) * size_t(d);
  const size_t anc_base = size_t(t) * 16u;
  const uint g_start = g * comp;
  const float pos = float(int(g_start) - int(rope_delta));

  for (uint kh = 0u; kh < nkh; ++kh) {
    const size_t kh_off = size_t(kh) * size_t(d);
    float ss = 0.0f;
    for (uint di = 0u; di < uint(D_SLOTS); ++di) {
      const uint i = lane + di * 32u;
      if (i < d) {
        float sum = 0.0f;
        for (uint s = 0u; s < comp; ++s) {
          const uint abs_pos = g_start + s;
          if (abs_pos < p0) {
            sum += float(k_raw_tail[size_t(s) * tail_stride + kh_off + size_t(i)]);
          } else {
            const uint anc_node = tree_anc[anc_base + size_t(abs_pos - p0)];
            sum += float(iqk[size_t(anc_node) * iqk_stride + k_off_in_iqk + kh_off + size_t(i)]);
          }
        }
        const float mean_v = sum * inv_c;
        ss += mean_v * mean_v;
      }
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(d) + eps);

    float k_reg[D_SLOTS];
    #define CALC_K_ELEM_TREE(J_EXPR, OUT_VAR)                                                      \
      do {                                                                                         \
        const uint j__ = (J_EXPR);                                                                 \
        if (j__ < half_r) {                                                                        \
          float s0 = 0.0f;                                                                         \
          float s1 = 0.0f;                                                                         \
          for (uint s = 0u; s < comp; ++s) {                                                       \
            const uint abs_pos = g_start + s;                                                      \
            if (abs_pos < p0) {                                                                    \
              const size_t tb = size_t(s) * tail_stride + kh_off;                                  \
              s0 += float(k_raw_tail[tb + size_t(j__)]);                                           \
              s1 += float(k_raw_tail[tb + size_t(j__ + half_r)]);                                  \
            } else {                                                                               \
              const uint anc_node = tree_anc[anc_base + size_t(abs_pos - p0)];                     \
              const size_t ib = size_t(anc_node) * iqk_stride + k_off_in_iqk + kh_off;             \
              s0 += float(iqk[ib + size_t(j__)]);                                                  \
              s1 += float(iqk[ib + size_t(j__ + half_r)]);                                         \
            }                                                                                      \
          }                                                                                        \
          const float x0 = ((s0 * inv_c) * inv) * (1.0f + float(k_layernorm[j__]));                \
          const float x1 = ((s1 * inv_c) * inv) * (1.0f + float(k_layernorm[j__ + half_r]));       \
          const float angle = pos * float(inv_freq[j__]);                                          \
          const float c = metal::precise::cos(angle);                                              \
          const float sn = metal::precise::sin(angle);                                             \
          OUT_VAR = float(float16_t(x0 * c - x1 * sn));                                            \
        } else if (j__ < rdim) {                                                                   \
          const uint jp__ = j__ - half_r;                                                          \
          float s0 = 0.0f;                                                                         \
          float s1 = 0.0f;                                                                         \
          for (uint s = 0u; s < comp; ++s) {                                                       \
            const uint abs_pos = g_start + s;                                                      \
            if (abs_pos < p0) {                                                                    \
              const size_t tb = size_t(s) * tail_stride + kh_off;                                  \
              s0 += float(k_raw_tail[tb + size_t(jp__)]);                                          \
              s1 += float(k_raw_tail[tb + size_t(j__)]);                                           \
            } else {                                                                               \
              const uint anc_node = tree_anc[anc_base + size_t(abs_pos - p0)];                     \
              const size_t ib = size_t(anc_node) * iqk_stride + k_off_in_iqk + kh_off;             \
              s0 += float(iqk[ib + size_t(jp__)]);                                                 \
              s1 += float(iqk[ib + size_t(j__)]);                                                  \
            }                                                                                      \
          }                                                                                        \
          const float x0 = ((s0 * inv_c) * inv) * (1.0f + float(k_layernorm[jp__]));               \
          const float x1 = ((s1 * inv_c) * inv) * (1.0f + float(k_layernorm[j__]));                \
          const float angle = pos * float(inv_freq[jp__]);                                         \
          const float c = metal::precise::cos(angle);                                              \
          const float sn = metal::precise::sin(angle);                                             \
          OUT_VAR = float(float16_t(x1 * c + x0 * sn));                                            \
        } else {                                                                                   \
          float sum = 0.0f;                                                                        \
          for (uint s = 0u; s < comp; ++s) {                                                       \
            const uint abs_pos = g_start + s;                                                      \
            if (abs_pos < p0) {                                                                    \
              sum += float(k_raw_tail[size_t(s) * tail_stride + kh_off + size_t(j__)]);            \
            } else {                                                                               \
              const uint anc_node = tree_anc[anc_base + size_t(abs_pos - p0)];                     \
              sum += float(iqk[size_t(anc_node) * iqk_stride + k_off_in_iqk + kh_off + size_t(j__)]); \
            }                                                                                      \
          }                                                                                        \
          const float v = ((sum * inv_c) * inv) * (1.0f + float(k_layernorm[j__]));                \
          OUT_VAR = float(float16_t(v));                                                           \
        }                                                                                          \
      } while (0)

    if (VEC4) {
      constexpr uint D4 = uint(V4_SLOTS) * 32u;
      const device float4* qi4 = reinterpret_cast<const device float4*>(q_idx);
      float4 k4_reg[V4_SLOTS];
      #pragma unroll
      for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
        const uint j0 = (vi * 32u + lane) * 4u;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        CALC_K_ELEM_TREE(j0 + 0u, k0);
        CALC_K_ELEM_TREE(j0 + 1u, k1);
        CALC_K_ELEM_TREE(j0 + 2u, k2);
        CALC_K_ELEM_TREE(j0 + 3u, k3);
        k4_reg[vi] = float4(k0, k1, k2, k3);
      }
      const uint h_start = kh * gqa;
      const uint h_end = h_start + gqa;
      for (uint h = h_start; h < h_end; ++h) {
        const size_t q_base4 = (size_t(t) * size_t(nqh) + size_t(h)) * size_t(D4);
        float dot = 0.0f;
        #pragma unroll
        for (uint vi = 0u; vi < uint(V4_SLOTS); ++vi) {
          const float4 qv = qi4[q_base4 + vi * 32u + lane];
          dot = fma(qv.x, k4_reg[vi].x, dot);
          dot = fma(qv.y, k4_reg[vi].y, dot);
          dot = fma(qv.z, k4_reg[vi].z, dot);
          dot = fma(qv.w, k4_reg[vi].w, dot);
        }
        dot = simd_sum(dot);
        if (dot > 0.0f) {
          total += dot;
        }
      }
    } else {
      for (uint di = 0u; di < uint(D_SLOTS); ++di) {
        const uint j = lane + di * 32u;
        if (j < d) {
          float kv = 0.0f;
          CALC_K_ELEM_TREE(j, kv);
          k_reg[di] = kv;
        } else {
          k_reg[di] = 0.0f;
        }
      }

      const uint h_start = kh * gqa;
      const uint h_end = h_start + gqa;
      for (uint h = h_start; h < h_end; ++h) {
        const size_t q_base = (size_t(t) * size_t(nqh) + size_t(h)) * size_t(d);
        float dot = 0.0f;
        for (uint di = 0u; di < uint(D_SLOTS); ++di) {
          const uint j = lane + di * 32u;
          if (j < d) {
            dot += float(q_idx[q_base + j]) * k_reg[di];
          }
        }
        dot = simd_sum(dot);
        if (dot > 0.0f) {
          total += dot;
        }
      }
    }
    #undef CALC_K_ELEM_TREE
  }
}

if (lane == 0u) {
  scores[size_t(t) * size_t(stride) + size_t(g)] = total * inv_sqrt_idx;
}

#elif defined(QWEN4_QSA_IDX_SELECT_TOPK_TREE)
// Tree-aware deterministic Radix-Select top-K over complete groups [0, num_complete(t)),
// mapping every emitted logical position >= pos0 to physical KV slot pos0 + tree_anc[t, log - pos0].
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint t = threadgroup_position_in_grid.y;
if (t >= uint(rows)) return;

const uint p0 = uint(pos0);
const uint total_len = p0 + node_depths[t] + 1u;
const uint comp = uint(compress_ratio);
const uint num_complete = total_len / comp;
const uint k_groups_budget = uint(group_budget);
const uint m_sel = uint(max_sel);
const size_t pos_row = size_t(t) * size_t(m_sel);
const size_t anc_base = size_t(t) * 16u;

if (total_len <= uint(budget) || num_complete <= k_groups_budget) {
  for (uint p = tid; p < total_len; p += 256u) {
    selected_pos[pos_row + size_t(p)] = (p < p0) ? p : (p0 + tree_anc[anc_base + size_t(p - p0)]);
  }
  if (tid == 0u) {
    selected_counts[t] = total_len;
  }
  return;
}

const uint tail_start = num_complete * comp;
const uint tail_len = total_len - tail_start;

if (k_groups_budget == 0u) {
  if (tid < tail_len) {
    const uint p = tail_start + tid;
    selected_pos[pos_row + size_t(tid)] = (p < p0) ? p : (p0 + tree_anc[anc_base + size_t(p - p0)]);
  }
  if (tid == 0u) {
    selected_counts[t] = tail_len;
  }
  return;
}

const size_t score_row = size_t(t) * size_t(uint(score_stride));

threadgroup atomic_uint hist[256];
threadgroup uint tg_prefix;
threadgroup uint tg_rem;
threadgroup uint sg_eq_totals[8];
threadgroup uint sg_sel_totals[8];

uint prefix = 0u;
uint rem = k_groups_budget;

for (uint pass = 0u; pass < 4u; ++pass) {
  const uint shift = (3u - pass) * 8u;
  const uint prefix_mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));

  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint g = tid; g < num_complete; g += 256u) {
    const uint rb0 = as_type<uint>(scores[score_row + size_t(g)]);
    const uint raw_bits = (rb0 == 0x80000000u) ? 0u : rb0;
    const bool is_nan = (raw_bits & 0x7FFFFFFFu) > 0x7F800000u;
    const uint key = is_nan
        ? 0u
        : (raw_bits ^ ((raw_bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u));
    if ((key & prefix_mask) == prefix) {
      const uint bucket = (key >> shift) & 0xFFu;
      atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint acc = 0u;
    uint chosen = 0u;
    uint prev_acc = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
      if (acc + c >= rem) {
        chosen = uint(b);
        prev_acc = acc;
        break;
      }
      acc += c;
    }
    tg_prefix = prefix | (chosen << shift);
    tg_rem = rem - prev_acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prefix = tg_prefix;
  rem = tg_rem;
}

const uint pivot = prefix;
const uint eq_budget = rem;

uint eq_taken = 0u;
uint out_cursor = 0u;

for (uint base = 0u; base < num_complete; base += 256u) {
  const uint g = base + tid;
  const bool in_range = (g < num_complete);
  uint key = 0u;
  if (in_range) {
    const uint rb0 = as_type<uint>(scores[score_row + size_t(g)]);
    const uint raw_bits = (rb0 == 0x80000000u) ? 0u : rb0;
    const bool is_nan = (raw_bits & 0x7FFFFFFFu) > 0x7F800000u;
    key = is_nan
        ? 0u
        : (raw_bits ^ ((raw_bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u));
  }
  const bool is_gt = in_range && (key > pivot);
  const bool is_eq = in_range && (key == pivot);

  const uint eq_v = is_eq ? 1u : 0u;
  const uint eq_ex = simd_prefix_exclusive_sum(eq_v);
  const uint eq_sg = simd_sum(eq_v);
  if (lane == 0u) {
    sg_eq_totals[sg] = eq_sg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint eq_off = 0u;
  uint eq_chunk = 0u;
  for (uint s = 0u; s < 8u; ++s) {
    if (s < sg) eq_off += sg_eq_totals[s];
    eq_chunk += sg_eq_totals[s];
  }
  const uint eq_rank = eq_taken + eq_off + eq_ex;
  const bool take = is_gt || (is_eq && (eq_rank < eq_budget));

  const uint take_v = take ? 1u : 0u;
  const uint sel_ex = simd_prefix_exclusive_sum(take_v);
  const uint sel_sg = simd_sum(take_v);
  if (lane == 0u) {
    sg_sel_totals[sg] = sel_sg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sel_off = 0u;
  uint sel_chunk = 0u;
  for (uint s = 0u; s < 8u; ++s) {
    if (s < sg) sel_off += sg_sel_totals[s];
    sel_chunk += sg_sel_totals[s];
  }

  if (take) {
    const uint slot = out_cursor + sel_off + sel_ex;
    const size_t dst_base = pos_row + size_t(slot) * size_t(comp);
    const uint g_start = g * comp;
    for (uint s = 0u; s < comp; ++s) {
      const uint p = g_start + s;
      selected_pos[dst_base + size_t(s)] = (p < p0) ? p : (p0 + tree_anc[anc_base + size_t(p - p0)]);
    }
  }

  eq_taken += eq_chunk;
  out_cursor += sel_chunk;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

const uint expanded_len = out_cursor * comp;
for (uint i = tid; i < tail_len; i += 256u) {
  const uint p = tail_start + i;
  selected_pos[pos_row + size_t(expanded_len + i)] =
      (p < p0) ? p : (p0 + tree_anc[anc_base + size_t(p - p0)]);
}
if (tid == 0u) {
  selected_counts[t] = expanded_len + tail_len;
}

#else
#error "qwen4_qsa_indexer.metal requires a QWEN4_QSA_IDX_* variant macro"
#endif
