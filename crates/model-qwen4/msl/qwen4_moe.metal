// qwen4_moe.metal: clean-room Metal kernels for Qwen4 Sparse MoE + sigmoid-gated Shared Expert:
// - FP32 router softmax + deterministic top-k selection & renorm
// - Zero-sync GPU expert bucketing planner (experts <= 512, CAP = 8 or 32)
// - Vectorized uint4 8-lane sub-warp BF16 routed expert decode (M=1) and bucketed verify/SIMD
//   (strict 0-ULP row invariance across M=1..=16 via identical FP32 dot128 schedule)
// - Metal 4 NAX matmul2d(half, bfloat) bucketed BF16 routed prefill (2-plane FP32 precision)
// - Scalar fallback BF16/F16/F32 routed gather-GEMV for small synthetic test dims (< 128)
// - Overflow-safe fused & split SwiGLU, and routed + shared expert combine.
#pragma clang fp contract(off)

#if defined(QWEN4_MOE_ROUTE_TOPK)
// FP32 softmax over num_experts -> deterministic top-k (tie-break smallest index) -> optional renorm.
// Fast register-resident path for num_experts <= 256 (computes exp() ONCE instead of top_k+1 times).
// One 32-lane simdgroup owns one token t.
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
if (t >= uint(rows)) return;

const uint ne = uint(num_experts);
const uint tk = uint(top_k);
const size_t row_base = size_t(t) * size_t(ne);

float max_v = -INFINITY;
for (uint e = lane; e < ne; e += 32u) {
  max_v = max(max_v, float(logits[row_base + e]));
}
max_v = simd_max(max_v);

if (ne <= 256u) {
  float exps[8];
  float sum_exp = 0.0f;
  #pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    const uint e = lane + j * 32u;
    const float ev = (e < ne) ? exp(float(logits[row_base + e]) - max_v) : 0.0f;
    exps[j] = (e < ne) ? ev : -INFINITY;
    sum_exp += ev;
  }
  sum_exp = simd_sum(sum_exp);
  const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
  #pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    if (lane + j * 32u < ne) {
      exps[j] *= inv_sum;
    }
  }

  uint picked[16];
  float picked_w[16];
  float w_sum = 0.0f;
  for (uint k = 0u; k < tk; ++k) {
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      const uint e = lane + j * 32u;
      const float prob = exps[j];
      if (prob > best_v || (prob == best_v && e < best_i)) {
        best_v = prob;
        best_i = e;
      }
    }
    const float g_max = simd_max(best_v);
    const uint cand_i = (best_v == g_max) ? best_i : 0xFFFFFFFFu;
    const uint win_i = simd_min(cand_i);
    if ((win_i & 31u) == lane) {
      const uint slot_j = win_i >> 5u;
      #pragma unroll
      for (uint j = 0u; j < 8u; ++j) {
        if (j == slot_j) exps[j] = -INFINITY;
      }
    }
    if (lane == 0u) {
      picked[k] = win_i;
      picked_w[k] = g_max;
      w_sum += g_max;
    }
  }
  if (lane == 0u) {
    const float renorm = (NORM_TOPK && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    const size_t out_base = size_t(t) * size_t(tk);
    for (uint k = 0u; k < tk; ++k) {
      expert_ids[out_base + k] = picked[k];
      expert_weights[out_base + k] = picked_w[k] * renorm;
    }
  }
  return;
}

float sum_exp = 0.0f;
for (uint e = lane; e < ne; e += 32u) {
  sum_exp += exp(float(logits[row_base + e]) - max_v);
}
sum_exp = simd_sum(sum_exp);
const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

uint picked[32];
float picked_w[32];
float w_sum = 0.0f;

for (uint k = 0u; k < tk; ++k) {
  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint e = lane; e < ne; e += 32u) {
    bool skip = false;
    for (uint p = 0u; p < k; ++p) {
      if (picked[p] == e) {
        skip = true;
        break;
      }
    }
    if (!skip) {
      const float prob = exp(float(logits[row_base + e]) - max_v) * inv_sum;
      if (prob > best_v || (prob == best_v && e < best_i)) {
        best_v = prob;
        best_i = e;
      }
    }
  }
  const float g_max = simd_max(best_v);
  const uint cand_i = (best_v == g_max) ? best_i : 0xFFFFFFFFu;
  const uint win_i = simd_min(cand_i);
  picked[k] = win_i;
  picked_w[k] = g_max;
  w_sum += g_max;
}

const float renorm = (NORM_TOPK && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
const size_t out_base = size_t(t) * size_t(tk);
if (lane == 0u) {
  for (uint k = 0u; k < tk; ++k) {
    expert_ids[out_base + k] = picked[k];
    expert_weights[out_base + k] = picked_w[k] * renorm;
  }
}

#elif defined(QWEN4_MOE_BUCKET_PLAN)
// Zero-sync GPU bucket planner (experts <= 512): partitions `nslots` routed slots by expert id
// into contiguous slices of capacity CAP inside `b_rows[nslots]` / `b_slots[nslots]`, writing
// `b_exp[bi]`, `b_off[bi]`, `b_cnt[bi]` (0 for unused buckets in 0..max_buckets).
// Launch: grid = [256, 1, 1], group = [256, 1, 1].
constexpr uint B_CAP = uint(CAP);
const uint tid = thread_index_in_threadgroup;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint ne = uint(num_experts);
const uint ns = uint(nslots);
const uint mb = uint(max_buckets);
const uint tk = uint(top_k);

threadgroup atomic_uint counts[512];
threadgroup uint slot_base[512];
threadgroup uint bucket_base[512];
threadgroup atomic_uint seen[512];
threadgroup uint sg_slot_tots[8];
threadgroup uint sg_bkt_tots[8];

for (uint e = tid; e < ne; e += nt) {
  atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  atomic_store_explicit(&seen[e], 0u, memory_order_relaxed);
}
for (uint b = tid; b < mb; b += nt) {
  b_cnt[b] = 0u;
  b_exp[b] = 0u;
  b_off[b] = 0u;
}
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

for (uint s = tid; s < ns; s += nt) {
  const uint e = expert_ids[s];
  if (e < ne) {
    atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (ne <= 256u) {
  const uint c = (tid < ne) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
  const uint nb = (c + B_CAP - 1u) / B_CAP;
  const uint s_off = simd_prefix_exclusive_sum(c);
  const uint s_tot = simd_sum(c);
  const uint b_off_sg = simd_prefix_exclusive_sum(nb);
  const uint b_tot = simd_sum(nb);
  if (lane == 0u) {
    sg_slot_tots[sg] = s_tot;
    sg_bkt_tots[sg] = b_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < ne) {
    uint sb = s_off;
    uint bb = b_off_sg;
    for (uint k = 0u; k < sg; ++k) {
      sb += sg_slot_tots[k];
      bb += sg_bkt_tots[k];
    }
    slot_base[tid] = sb;
    bucket_base[tid] = bb;
    for (uint k = 0u; k < nb; ++k) {
      const uint bi = bb + k;
      if (bi < mb) {
        b_exp[bi] = tid;
        b_off[bi] = sb + k * B_CAP;
        b_cnt[bi] = min(c - k * B_CAP, B_CAP);
      }
    }
  }
} else if (tid == 0u) {
  uint cur_s = 0u;
  uint cur_b = 0u;
  for (uint e = 0u; e < ne; ++e) {
    uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
    slot_base[e] = cur_s;
    bucket_base[e] = cur_b;
    uint rem = c;
    uint off = cur_s;
    while (rem > 0u) {
      const uint take = min(rem, B_CAP);
      if (cur_b < mb) {
        b_exp[cur_b] = e;
        b_off[cur_b] = off;
        b_cnt[cur_b] = take;
      }
      cur_b += 1u;
      off += take;
      rem -= take;
    }
    cur_s += c;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint s = tid; s < ns; s += nt) {
  const uint e = expert_ids[s];
  if (e < ne) {
    const uint rank = atomic_fetch_add_explicit(&seen[e], 1u, memory_order_relaxed);
    const uint dst = slot_base[e] + rank;
    b_slots[dst] = s;
    b_rows[dst] = s / tk;
  }
}

#elif defined(QWEN4_MOE_BF16_VEC_M1)
// Vectorized uint4 8-lane sub-warp BF16 routed expert decode for rows == 1 (in_f % 128 == 0).
// 16 output rows per 128-thread TG (4 simdgroups * 4 rows/sg); 8 lanes/row, 16 BF16/lane/step.
// Launch: grid = [ceil(out_f / 16) * 128, top_k, 1], group = [128, 1, 1].
const uint tile_x = threadgroup_position_in_grid.x;
const uint slot = threadgroup_position_in_grid.y;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_lane = lane & 7u;
const uint out_dim = uint(out_f);
const uint n = tile_x * 16u + sg * 4u + (lane >> 3);
const uint n_safe = min(n, out_dim - 1u);
const uint eid = expert_ids[slot];
const ulong y_base = ulong(slot) * ulong(out_dim);

if (eid >= uint(num_experts)) {
  if (sub_lane == 0u && n < out_dim) {
    y[y_base + ulong(n)] = static_cast<OutT>(0.0f);
  }
  return;
}

constexpr uint STEPS = uint(K_DIM / 128);
const ulong e_byte_base = ulong(eid) * ulong(out_dim) * ulong(K_DIM) * 2ul;
const device uint8_t* wp = weight + e_byte_base + ulong(n_safe) * ulong(K_DIM) * 2ul + sub_lane * 32u;
const ulong x_row = SLOTTED ? ulong(slot) : 0ul;
const device XT* x_lane = x + x_row * ulong(K_DIM) + sub_lane * 16u;

float acc = 0.0f;
for (uint st = 0u; st < STEPS; ++st) {
  const device uint4* wq = reinterpret_cast<const device uint4*>(wp + st * 256u);
  qwen4_bf16_step16<XT>(wq[0], wq[1], x_lane + st * 128u, acc);
}
acc += simd_shuffle_xor(acc, 1u);
acc += simd_shuffle_xor(acc, 2u);
acc += simd_shuffle_xor(acc, 4u);
if (sub_lane == 0u && n < out_dim) {
  y[y_base + ulong(n)] = static_cast<OutT>(acc);
}

#elif defined(QWEN4_MOE_BF16_BUCKET_VEC)
// Vectorized uint4 bucketed BF16 routed expert GEMV/GEMM (in_f % 128 == 0).
// Reads each expert's BF16 weights ONCE across all `cnt` (1..=CAP) slots in bucket `bi`,
// using the EXACT same FP32 qwen4_bf16_step16 + simd_shuffle_xor order as M=1 -> strict 0-ULP
// row invariance between single-token decode and speculative multi-token verification!
// Launch: grid = [ceil(out_f / 16) * 128, max_buckets, 1], group = [128, 1, 1].
const uint tile_x = threadgroup_position_in_grid.x;
const uint bi = threadgroup_position_in_grid.y;
const uint cnt = b_cnt[bi];
if (cnt == 0u) return;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_lane = lane & 7u;
const uint out_dim = uint(out_f);
const uint n = tile_x * 16u + sg * 4u + (lane >> 3);
const uint n_safe = min(n, out_dim - 1u);
const uint eid = b_exp[bi];
const uint off = b_off[bi];

constexpr uint STEPS = uint(K_DIM / 128);
const ulong e_byte_base = ulong(eid) * ulong(out_dim) * ulong(K_DIM) * 2ul;
const device uint8_t* wp = weight + e_byte_base + ulong(n_safe) * ulong(K_DIM) * 2ul + sub_lane * 32u;

uint in_rows[CAP];
float acc[CAP];
#pragma unroll
for (uint j = 0u; j < uint(CAP); ++j) {
  in_rows[j] = (j < cnt) ? (SLOTTED ? b_slots[off + j] : b_rows[off + j]) : 0u;
  acc[j] = 0.0f;
}

if (cnt == 1u) {
  const device XT* x0 = x + ulong(in_rows[0]) * ulong(K_DIM) + sub_lane * 16u;
  for (uint st = 0u; st < STEPS; ++st) {
    const device uint4* wq = reinterpret_cast<const device uint4*>(wp + st * 256u);
    qwen4_bf16_step16<XT>(wq[0], wq[1], x0 + st * 128u, acc[0]);
  }
} else {
  for (uint st = 0u; st < STEPS; ++st) {
    const device uint4* wq = reinterpret_cast<const device uint4*>(wp + st * 256u);
    const uint4 w0 = wq[0];
    const uint4 w1 = wq[1];
    const uint k_off = st * 128u + sub_lane * 16u;
    for (uint j = 0u; j < cnt; ++j) {
      qwen4_bf16_step16<XT>(w0, w1, x + ulong(in_rows[j]) * ulong(K_DIM) + k_off, acc[j]);
    }
  }
}

for (uint j = 0u; j < cnt; ++j) {
  float d = acc[j];
  d += simd_shuffle_xor(d, 1u);
  d += simd_shuffle_xor(d, 2u);
  d += simd_shuffle_xor(d, 4u);
  if (sub_lane == 0u && n < out_dim) {
    const uint slot = b_slots[off + j];
    y[ulong(slot) * ulong(out_dim) + ulong(n)] = static_cast<OutT>(d);
  }
}

#elif defined(QWEN4_MOE_GATHER_HALF_PLANES)
// Gathers `x` in sorted bucket order into 2 exact F16 activation planes (`planes[2, nslots, k_dim]`)
// for Metal 4 NAX `matmul2d(half, bfloat)` bucketed MoE prefill (22-bit FP32 precision).
// Launch: grid = [k_dim / 4, nslots, 1], group = [min(k_dim / 4, 256), 1, 1].
const uint k4 = thread_position_in_grid.x;
const uint s_sorted = thread_position_in_grid.y;
const uint kd4 = uint(k_dim) >> 2u;
if (k4 >= kd4 || s_sorted >= uint(nslots)) return;

const uint src_row = SLOTTED ? b_slots[s_sorted] : b_rows[s_sorted];
const ulong src_off = ulong(src_row) * ulong(kd4) + ulong(k4);
const float4 v = float4(*reinterpret_cast<const device vec<XT, 4>*>(x + src_off * 4ul));
const half4 hi = half4(v);
const half4 lo = half4(v - float4(hi));
const ulong plane_stride = ulong(uint(nslots)) * ulong(kd4);
const ulong dst_off = ulong(s_sorted) * ulong(kd4) + ulong(k4);
*reinterpret_cast<device half4*>(planes + dst_off * 4ul) = hi;
*reinterpret_cast<device half4*>(planes + (plane_stride + dst_off) * 4ul) = lo;

#elif defined(QWEN4_MOE_BF16_BUCKET_NAX)
// Metal 4 NAX `matmul2d(half, bfloat)` bucketed BF16 routed expert prefill (2 F16 planes -> FP32).
// One TG of NSG*32 threads owns one `(bucket bi, output tile n0..n0+TN)`, reading each active
// expert weight matrix ONCE across up to `TM` (32) sorted tokens in the bucket.
// Launch: grid = [ceil(out_f / TN) * NSG * 32, max_buckets, 1], group = [NSG * 32, 1, 1].
const int n0 = int(threadgroup_position_in_grid.x) * TN;
const uint bi = threadgroup_position_in_grid.y;
const uint cnt = b_cnt[bi];
if (cnt == 0u || n0 >= out_f) return;

const uint eid = b_exp[bi];
const uint off = b_off[bi];

using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;

const ulong e_off = ulong(eid) * ulong(out_f) * ulong(k_dim);
TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(weight)) + e_off,
     dextents<int32_t, 2>(k_dim, out_f));
auto mB = B.slice(0, n0);

const ulong plane_stride = ulong(nslots) * ulong(k_dim);
const ulong a_off = ulong(off) * ulong(k_dim);
auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  acc[i] = 0.0f;
}
#pragma unroll
for (int p = 0; p < 2; ++p) {
  TA Ap(const_cast<device half*>(planes) + ulong(p) * plane_stride + a_off,
        dextents<int32_t, 2>(k_dim, int(cnt)));
  auto mA = Ap.slice(0, 0);
  op.run(mA, mB, acc);
}
#pragma unroll
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  if (acc.is_valid_element(i)) {
    const auto idx = acc.get_multidimensional_index(i);
    const int ni = n0 + int(idx[0]);
    const int mi = int(idx[1]);
    if (ni < out_f && mi < int(cnt)) {
      const uint slot = b_slots[off + uint(mi)];
      y[ulong(slot) * ulong(out_f) + ulong(ni)] = static_cast<OutT>(acc[i]);
    }
  }
}

#elif defined(QWEN4_MOE_BF16_LINEAR)
// Routed MoE unquantized float (BF16/F16/F32) scalar gather-GEMV fallback (for small in_f < 128 or non-BF16).
// y[m, slot, n] = OutT(sum_k x_in * weight[expert_ids[m, slot], n, k]) in FP32.
// One 32-lane simdgroup owns TO outputs for one (m, slot).
const uint lane = thread_index_in_simdgroup;
const uint n0 = (thread_position_in_grid.x / 32u) * uint(TO);
const uint slot = thread_position_in_grid.y;
const uint m = thread_position_in_grid.z;
const uint out_dim = uint(out_f);
const uint in_dim = uint(in_f);
const uint tk = uint(top_k);
if (n0 >= out_dim || slot >= tk || m >= uint(rows)) return;

const size_t slot_idx = size_t(m) * size_t(tk) + size_t(slot);
const uint eid = expert_ids[slot_idx];
const size_t y_base = slot_idx * size_t(out_dim);

if (eid >= uint(num_experts)) {
  if (lane < uint(TO) && n0 + lane < out_dim) {
    y[y_base + n0 + lane] = static_cast<OutT>(0.0f);
  }
  return;
}

const size_t x_base = SLOTTED ? (slot_idx * size_t(in_dim)) : (size_t(m) * size_t(in_dim));
const size_t e_base = size_t(eid) * size_t(out_dim) * size_t(in_dim);

size_t wb[TO];
for (uint o = 0u; o < uint(TO); ++o) {
  const uint n = min(n0 + o, out_dim - 1u);
  wb[o] = e_base + size_t(n) * size_t(in_dim);
}

float acc[TO];
for (uint o = 0u; o < uint(TO); ++o) {
  acc[o] = 0.0f;
}

for (uint k = lane; k < in_dim; k += 32u) {
  const float xv = float(x[x_base + k]);
  for (uint o = 0u; o < uint(TO); ++o) {
    acc[o] += float(weight[wb[o] + k]) * xv;
  }
}

for (uint o = 0u; o < uint(TO); ++o) {
  const float s = simd_sum(acc[o]);
  if (lane == o && n0 + o < out_dim) {
    y[y_base + n0 + o] = static_cast<OutT>(s);
  }
}

#elif defined(QWEN4_MOE_SWIGLU_FUSED)
// Fused gate_up [slots, 2*inter] -> out[slots, inter] = silu(gate) * up (overflow-safe).
const uint i = thread_position_in_grid.x;
const uint s = thread_position_in_grid.y;
const uint inter_sz = uint(inter);
if (i >= inter_sz || s >= uint(slots)) return;

const size_t gu_base = size_t(s) * size_t(2u * inter_sz);
const float g = float(gate_up[gu_base + i]);
const float u = float(gate_up[gu_base + inter_sz + i]);
const float eg = exp(-fabs(g));
const float silu_g = (g < 0.0f ? g * eg : g) / (1.0f + eg);
out[size_t(s) * size_t(inter_sz) + i] = static_cast<OutT>(silu_g * u);

#elif defined(QWEN4_MOE_SWIGLU_HFULL)
// Fused split SwiGLU + ActT round + su_inv + 2-stage full-row rotation Q(H_128 -> P -> H_128).
// Eliminates standalone hfull_only for shared_expert.down_proj (-40 dispatches/tok across M=1,8,2048).
// Templates: K_DIM (multiple of 128), NUM_SGS (= K_DIM / 128), ActT (bfloat | float).
// Launch: grid = [rows * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1].
constexpr uint NB = uint(NUM_SGS);
const uint row = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint col = sg * 128u + lane * 4u;
const ulong row_off = ulong(row) * ulong(K_DIM);

const float4 g4 = float4(*reinterpret_cast<const device vec<ActT, 4>*>(gate + row_off + col));
const float4 u4 = float4(*reinterpret_cast<const device vec<ActT, 4>*>(up + row_off + col));
const float4 eg = exp(-fabs(g4));
const float4 silu_g = select(g4, g4 * eg, g4 < 0.0f) / (float4(1.0f) + eg);
const float4 prod = clamp(silu_g * u4, float4(-65504.0f), float4(65504.0f));
const float4 xv = float4(vec<ActT, 4>(prod));
const float4 suv = float4(*reinterpret_cast<const device half4*>(su_inv + col));
float4 v = xv * suv;

// Normalized H_128 butterfly
{
  const float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
  v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
  #pragma unroll
  for (ushort bit = 1u; bit < 32u; bit <<= 1u) {
    const float4 peer = simd_shuffle_xor(v, bit);
    v = ((lane & bit) == 0u) ? (v + peer) : (peer - v);
  }
  v *= 0.08838834764831845f;
}

threadgroup float tg[K_DIM];
// 0-extra-SRAM bijection eliminating 4-way write & 16/32-way permutation-P read bank conflicts.
const uint s0 = (col + 0u) ^ (((col + 0u) >> 5u) & 31u) ^ (((col + 0u) >> 10u) & 31u);
const uint s1 = (col + 1u) ^ (((col + 1u) >> 5u) & 31u) ^ (((col + 1u) >> 10u) & 31u);
const uint s2 = (col + 2u) ^ (((col + 2u) >> 5u) & 31u) ^ (((col + 2u) >> 10u) & 31u);
const uint s3 = (col + 3u) ^ (((col + 3u) >> 5u) & 31u) ^ (((col + 3u) >> 10u) & 31u);
tg[s0] = v.x;
tg[s1] = v.y;
tg[s2] = v.z;
tg[s3] = v.w;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const float head_val = (lane < NB) ? tg[lane] : 0.0f;
  const float row_sum = simd_sum(head_val);
  if (lane == 0u) {
    c_out[row] = 5.656854249492381f * row_sum;
  }
}

const uint q0 = lane * 4u;
const uint p0 = (q0 + 0u) * NB + sg;
const uint p1 = (q0 + 1u) * NB + sg;
const uint p2 = (q0 + 2u) * NB + sg;
const uint p3 = (q0 + 3u) * NB + sg;
v = float4(
    tg[p0 ^ ((p0 >> 5u) & 31u) ^ ((p0 >> 10u) & 31u)],
    tg[p1 ^ ((p1 >> 5u) & 31u) ^ ((p1 >> 10u) & 31u)],
    tg[p2 ^ ((p2 >> 5u) & 31u) ^ ((p2 >> 10u) & 31u)],
    tg[p3 ^ ((p3 >> 5u) & 31u) ^ ((p3 >> 10u) & 31u)]);

{
  const float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
  v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
  #pragma unroll
  for (ushort bit = 1u; bit < 32u; bit <<= 1u) {
    const float4 peer = simd_shuffle_xor(v, bit);
    v = ((lane & bit) == 0u) ? (v + peer) : (peer - v);
  }
  v *= 0.08838834764831845f;
}

v = clamp(v, float4(-65504.0f), float4(65504.0f));
*reinterpret_cast<device half4*>(y + row_off + col) = half4(v);

#elif defined(QWEN4_MOE_SWIGLU_SPLIT)
// Split gate[n], up[n] -> out[n] = silu(gate) * up (overflow-safe; optional FP16 clamp for HR-NAX).
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;

const float g = float(gate[i]);
const float u = float(up[i]);
const float eg = exp(-fabs(g));
const float silu_g = (g < 0.0f ? g * eg : g) / (1.0f + eg);
float prod = silu_g * u;
if (CLAMP_F16) {
  prod = clamp(prod, -65504.0f, 65504.0f);
}
out[i] = static_cast<OutT>(prod);

#elif defined(QWEN4_MOE_ADD_SHARED)
// out[t, j] = routed_out[t, j] + sigmoid(shared_gate_logit[t]) * shared_out[t, j]
// Used with hrnax-v6 SplitT8T6T4 routed MoE whose kernel already reduces top-k experts per row.
const uint j = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint dim = uint(d);
if (j >= dim || t >= uint(rows)) return;

const float s_logit = float(shared_gate_logit[t]);
const float es = exp(-fabs(s_logit));
const float s_scale = (s_logit < 0.0f ? es : 1.0f) / (1.0f + es);
const size_t idx = size_t(t) * size_t(dim) + size_t(j);
const float acc = float(routed_out[idx]) + s_scale * float(shared_out[idx]);
out[idx] = static_cast<OutT>(acc);

#elif defined(QWEN4_MOE_COMBINE_F4)
// Vectorized float4 fused weighted top-k reduction + sigmoid-gated shared expert add.
// Launch: grid = [d / 4, rows, 1], group = [min(256, d / 4), 1, 1].
const uint col4 = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint dim4 = uint(d) >> 2u;
const uint tk = uint(top_k);
if (col4 >= dim4 || t >= uint(rows)) return;

float4 acc = float4(0.0f);
const ulong w_base = ulong(t) * ulong(tk);
const device float4* eo4 = reinterpret_cast<const device float4*>(expert_out);
for (uint k = 0u; k < tk; ++k) {
  const ulong slot = w_base + ulong(k);
  acc = fma(float4(expert_weights[slot]), eo4[slot * ulong(dim4) + ulong(col4)], acc);
}
// Match prefill `moe_scatter_reduce -> OutT -> MOE_ADD_SHARED` rounding so decode & prefill agree.
acc = float4(vec<OutT, 4>(acc));
const float s_logit = float(shared_gate_logit[t]);
const float es = exp(-fabs(s_logit));
const float s_scale = (s_logit < 0.0f ? es : 1.0f) / (1.0f + es);
const ulong row_off = ulong(t) * ulong(d) + ulong(col4) * 4ul;
const float4 sh4 = float4(*reinterpret_cast<const device vec<OutT, 4>*>(shared_out + row_off));
acc = acc + float4(s_scale) * sh4;
*reinterpret_cast<device vec<OutT, 4>*>(out + row_off) = vec<OutT, 4>(acc);

#elif defined(QWEN4_MOE_COMBINE)
// out[t, j] = sum_k(expert_weights[t, k] * expert_out[t, k, j]) + sigmoid(shared_gate_logit[t]) * shared_out[t, j]
const uint j = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint dim = uint(d);
const uint tk = uint(top_k);
if (j >= dim || t >= uint(rows)) return;

float acc = 0.0f;
const size_t w_base = size_t(t) * size_t(tk);
for (uint k = 0u; k < tk; ++k) {
  const float ew = float(expert_weights[w_base + k]);
  const float eo = float(expert_out[(w_base + size_t(k)) * size_t(dim) + size_t(j)]);
  acc += ew * eo;
}
const float s_logit = float(shared_gate_logit[t]);
const float es = exp(-fabs(s_logit));
const float s_scale = (s_logit < 0.0f ? es : 1.0f) / (1.0f + es);
acc += s_scale * float(shared_out[size_t(t) * size_t(dim) + size_t(j)]);
out[size_t(t) * size_t(dim) + size_t(j)] = static_cast<OutT>(acc);

#else
#error "qwen4_moe.metal requires a QWEN4_MOE_* variant macro"
#endif
