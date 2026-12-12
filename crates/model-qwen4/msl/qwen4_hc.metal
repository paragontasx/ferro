// qwen4_hc.metal: clean-room Metal kernels for Qwen4 4-stream Hyper-Connections and
// grouped (1.0 + weight) RMSNorm.
#pragma clang fp contract(off)

#if defined(QWEN4_HC_RMSNORM)
// Grouped RMSNorm with (1.0 + weight) convention.
// One 32-lane simdgroup owns one (token, group) vector of length group_size.
const uint g = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint t = thread_position_in_grid.y;
if (g >= uint(num_groups) || t >= uint(rows)) return;

const uint d = uint(group_size);
const size_t base = (size_t(t) * size_t(num_groups) + size_t(g)) * size_t(d);
const size_t w_base = WEIGHT_SHARED ? size_t(0) : (size_t(g) * size_t(d));

float ss = 0.0f;
for (uint i = lane; i < d; i += 32u) {
  const float v = float(x[base + i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(d) + eps);

for (uint i = lane; i < d; i += 32u) {
  const float v = (float(x[base + i]) * inv) * (1.0f + float(weight[w_base + i]));
  out[base + i] = static_cast<OutT>(v);
}

#elif defined(QWEN4_HC_SILU_DIV)
// out[i] = silu(x[i] * inv_hc) (overflow-safe for extreme negative v <= -89)
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
const float v = float(x[i]) * inv_hc;
const float e = exp(-fabs(v));
out[i] = static_cast<OutT>((v < 0.0f ? v * e : v) / (1.0f + e));

#elif defined(QWEN4_HC_MIX_MEAN)
// x_in[t, j] = mean_s(sigmoid(up_out[t, s, j]) * h_n[t, s, j])
const uint j = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint dim = uint(d);
const uint hc = uint(hc_count);
if (j >= dim || t >= uint(rows)) return;

float acc = 0.0f;
const size_t row_base = size_t(t) * size_t(hc) * size_t(dim);
for (uint s = 0u; s < hc; ++s) {
  const size_t idx = row_base + size_t(s) * size_t(dim) + size_t(j);
  const float u = float(up_out[idx]);
  const float eu = exp(-fabs(u));
  const float w_mix = (u < 0.0f ? eu : 1.0f) / (1.0f + eu);
  acc += w_mix * float(h_n[idx]);
}
x_in[size_t(t) * size_t(dim) + size_t(j)] = static_cast<OutT>(acc * inv_hc);

#elif defined(QWEN4_HC_INJECT_ADD)
// h[t, s, j] += block_out[t, j] * (2.0 * sigmoid(inj_raw[t, s] * inv_hc))
const uint j = thread_position_in_grid.x;
const uint s = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint dim = uint(d);
const uint hc = uint(hc_count);
if (j >= dim || s >= hc || t >= uint(rows)) return;

const float raw = float(inj_raw[size_t(t) * size_t(hc) + size_t(s)]) * inv_hc;
const float er = exp(-fabs(raw));
const float scale = (raw < 0.0f ? 2.0f * er : 2.0f) / (1.0f + er);
const size_t h_idx = (size_t(t) * size_t(hc) + size_t(s)) * size_t(dim) + size_t(j);
const float b_val = float(block_out[size_t(t) * size_t(dim) + size_t(j)]);
h[h_idx] = static_cast<OutT>(float(h[h_idx]) + b_val * scale);

#elif defined(QWEN4_HC_INJECT_ADD_V4)
// Vectorized vec<OutT,4> residual writeback (d % 4 == 0, 0-ULP identical to QWEN4_HC_INJECT_ADD).
const uint j4 = thread_position_in_grid.x;
const uint s = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint dim4 = uint(d) >> 2u;
const uint hc = uint(hc_count);
if (j4 >= dim4 || s >= hc || t >= uint(rows)) return;

const float raw = float(inj_raw[size_t(t) * size_t(hc) + size_t(s)]) * inv_hc;
const float er = exp(-fabs(raw));
const float scale = (raw < 0.0f ? 2.0f * er : 2.0f) / (1.0f + er);
const size_t h_idx4 = (size_t(t) * size_t(hc) + size_t(s)) * size_t(dim4) + size_t(j4);
const size_t b_idx4 = size_t(t) * size_t(dim4) + size_t(j4);
device vec<OutT, 4>* h4 = reinterpret_cast<device vec<OutT, 4>*>(h);
const device vec<OutT, 4>* b4 = reinterpret_cast<const device vec<OutT, 4>*>(block_out);
h4[h_idx4] = vec<OutT, 4>(float4(h4[h_idx4]) + float4(b4[b_idx4]) * scale);

#elif defined(QWEN4_EMBED_REPEAT_HC)
// Replicate emb[t, j] into h[t, s, j] for s in 0..hc_count.
const uint j = thread_position_in_grid.x;
const uint s = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint dim = uint(d);
const uint hc = uint(hc_count);
if (j >= dim || s >= hc || t >= uint(rows)) return;

const float v = float(emb[size_t(t) * size_t(dim) + size_t(j)]);
h[(size_t(t) * size_t(hc) + size_t(s)) * size_t(dim) + size_t(j)] = static_cast<OutT>(v);

#elif defined(QWEN4_EMBED_INT8_B128)
// Non-rotated block-128 symmetric mid-riser INT8 embedding gather + optional HC stream replication:
// out[t, s, j] = scales_f16[ids[t], j >> 7] * (float(int8_t(weight_i8[ids[t], j])) + 0.5f).
const uint j = thread_position_in_grid.x;
const uint s = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint h = uint(hidden);
const uint rep = uint(repeat);
if (j >= h || s >= rep || t >= uint(rows)) return;

const uint vid = ids[t];
const uint nb = h >> 7u;
const float sc = float(scales_f16[size_t(vid) * size_t(nb) + size_t(j >> 7u)]);
const int8_t q = as_type<int8_t>(weight_i8[size_t(vid) * size_t(h) + size_t(j)]);
const float val = sc * (float(q) + 0.5f);
out[(size_t(t) * size_t(rep) + size_t(s)) * size_t(h) + size_t(j)] = static_cast<OutT>(val);

#elif defined(QWEN4_HC_DECODE2_ND)
// M=1 Fused 2-Kernel Hyper-Connection Pass 1 (vectorized vec<HT,4> RMSNorm + 32-lane/row down+inj).
// Uses the EXACT same vec<HT,4> RMSNorm reduction order as QWEN4_HC_RESID_NORM -> 0-ULP M=1 == M=8!
constexpr uint N_TILES_DOWN = uint((LOWRANK + 3) / 4);
constexpr bool WIDE_STEP = ((D_DIM % 512) == 0);
const uint tile_x = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_index_in_threadgroup;

threadgroup float tg_inv[HC_CNT];
threadgroup float tg_pscale[HC_CNT];

if (HAS_PREV) {
  if (tid < uint(HC_CNT)) {
    const float raw = prev_inj[tid] * inv_hc;
    const float er = exp(-fabs(raw));
    tg_pscale[tid] = (raw < 0.0f ? 2.0f * er : 2.0f) / (1.0f + er);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint s = sg; s < uint(HC_CNT); s += 4u) {
  const ulong h_base = ulong(s) * ulong(D_DIM);
  const float psc = HAS_PREV ? tg_pscale[s] : 0.0f;
  float ss = 0.0f;
  for (uint j = lane * 4u; j < uint(D_DIM); j += 128u) {
    float4 v = float4(*reinterpret_cast<const device vec<HT, 4>*>(h_in + h_base + ulong(j)));
    if (HAS_PREV) {
      const float4 pv = float4(*reinterpret_cast<const device vec<HT, 4>*>(prev_out + ulong(j)));
      const vec<HT, 4> hv = vec<HT, 4>(v + pv * psc);
      if (tile_x == 0u) {
        *reinterpret_cast<device vec<HT, 4>*>(h_out + h_base + ulong(j)) = hv;
      }
      v = float4(hv);
    }
    ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
  }
  ss = simd_sum(ss);
  if (lane == 0u) {
    const float inv = rsqrt(ss / float(D_DIM) + eps);
    tg_inv[s] = inv;
    if (tile_x == 0u) {
      inv_rms_out[s] = inv;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const bool is_down = (tile_x < N_TILES_DOWN);
const uint n = is_down ? (tile_x * 4u + sg) : ((tile_x - N_TILES_DOWN) * 4u + sg);
const uint out_dim = is_down ? uint(LOWRANK) : uint(HC_CNT);
const uint n_safe = min(n, out_dim - 1u);
const device uint8_t* w_base = is_down ? w_down : w_inj;

float acc = 0.0f;
if (WIDE_STEP) {
  constexpr uint STEPS = uint(K_DIM / 512);
  const device uint8_t* wp = w_base + ulong(n_safe) * ulong(K_DIM) * 2ul + ulong(lane) * 32ul;
  for (uint st = 0u; st < STEPS; ++st) {
    const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 1024ul);
    const uint4 w0 = wq[0];
    const uint4 w1 = wq[1];
    const uint st_k = st * 512u;
    const uint s = st_k / uint(D_DIM);
    const uint k_off = st_k + lane * 16u;
    const uint j0 = (st_k - s * uint(D_DIM)) + lane * 16u;

    const device float4* nw4 = reinterpret_cast<const device float4*>(hc_norm + k_off);
    const float4 n0 = float4(1.0f) + nw4[0];
    const float4 n1 = float4(1.0f) + nw4[1];
    const float4 n2 = float4(1.0f) + nw4[2];
    const float4 n3 = float4(1.0f) + nw4[3];

    const device vec<HT, 4>* h4 = reinterpret_cast<const device vec<HT, 4>*>(h_in + ulong(k_off));
    float4 x0 = float4(h4[0]);
    float4 x1 = float4(h4[1]);
    float4 x2 = float4(h4[2]);
    float4 x3 = float4(h4[3]);
    if (HAS_PREV) {
      const float psc = tg_pscale[s];
      const device vec<HT, 4>* p4 = reinterpret_cast<const device vec<HT, 4>*>(prev_out + ulong(j0));
      x0 = float4(vec<HT, 4>(x0 + float4(p4[0]) * psc));
      x1 = float4(vec<HT, 4>(x1 + float4(p4[1]) * psc));
      x2 = float4(vec<HT, 4>(x2 + float4(p4[2]) * psc));
      x3 = float4(vec<HT, 4>(x3 + float4(p4[3]) * psc));
    }
    const float inv = tg_inv[s];
    x0 = float4(vec<HT, 4>((x0 * inv) * n0));
    x1 = float4(vec<HT, 4>((x1 * inv) * n1));
    x2 = float4(vec<HT, 4>((x2 * inv) * n2));
    x3 = float4(vec<HT, 4>((x3 * inv) * n3));
    acc += qwen4_hc_dot8(w0, x0, x1) + qwen4_hc_dot8(w1, x2, x3);
  }
} else {
  constexpr uint STEPS = uint(K_DIM / 128);
  const device uint8_t* wp = w_base + ulong(n_safe) * ulong(K_DIM) * 2ul + ulong(lane) * 8ul;
  for (uint st = 0u; st < STEPS; ++st) {
    const uint2 w0 = *reinterpret_cast<const device uint2*>(wp + ulong(st) * 256ul);
    const uint st_k = st * 128u;
    const uint s = st_k / uint(D_DIM);
    const uint k_off = st_k + lane * 4u;
    const uint j0 = (st_k - s * uint(D_DIM)) + lane * 4u;

    const float4 n0 = float4(1.0f) + *reinterpret_cast<const device float4*>(hc_norm + k_off);
    float4 x0 = float4(*reinterpret_cast<const device vec<HT, 4>*>(h_in + ulong(k_off)));
    if (HAS_PREV) {
      const float psc = tg_pscale[s];
      const float4 p0 = float4(*reinterpret_cast<const device vec<HT, 4>*>(prev_out + ulong(j0)));
      x0 = float4(vec<HT, 4>(x0 + p0 * psc));
    }
    const float inv = tg_inv[s];
    x0 = float4(vec<HT, 4>((x0 * inv) * n0));
    acc += qwen4_hc_dot4(w0, x0);
  }
}

const float d_val = simd_sum(acc);
if (lane == 0u && n < out_dim) {
  if (is_down) {
    const float v = float(static_cast<OutT>(d_val)) * inv_hc;
    const float e = exp(-fabs(v));
    down_act[n] = static_cast<OutT>((v < 0.0f ? v * e : v) / (1.0f + e));
  } else if (HAS_INJ) {
    inj_raw[n] = d_val;
  }
}

#elif defined(QWEN4_HC_DECODE2_U2)
// M=1 Fused 2-Kernel Hyper-Connection Pass 2 (scalar register path, 0-ULP identical to HC_U2_HN).
constexpr uint STEPS = uint(LOWRANK / 128);
const uint tile_x = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_lane = lane & 7u;
const uint j = tile_x * 16u + sg * 4u + (lane >> 3);
const uint j_safe = min(j, uint(D_DIM) - 1u);

float mix_acc = 0.0f;
const device OutT* x_base = down_act + ulong(sub_lane) * 16ul;
for (uint s = 0u; s < uint(HC_CNT); ++s) {
  const uint up_row = s * uint(D_DIM) + j_safe;
  const device uint8_t* wp =
      w_up + ulong(up_row) * ulong(LOWRANK) * 2ul + ulong(sub_lane) * 32ul;
  float u_acc = 0.0f;
  for (uint st = 0u; st < STEPS; ++st) {
    const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 256ul);
    const device vec<OutT, 4>* x4 = reinterpret_cast<const device vec<OutT, 4>*>(x_base + ulong(st) * 128ul);
    u_acc += qwen4_hc_dot8(wq[0], float4(x4[0]), float4(x4[1]))
           + qwen4_hc_dot8(wq[1], float4(x4[2]), float4(x4[3]));
  }
  u_acc += simd_shuffle_xor(u_acc, 1u);
  u_acc += simd_shuffle_xor(u_acc, 2u);
  u_acc += simd_shuffle_xor(u_acc, 4u);
  if (sub_lane == 0u && j < uint(D_DIM)) {
    const float u = float(static_cast<OutT>(u_acc));
    const float eu = exp(-fabs(u));
    const float w_mix = (u < 0.0f ? eu : 1.0f) / (1.0f + eu);
    const float h_val = float(h_cur[up_row]);
    const float inv = inv_rms[s];
    const float hn_w = 1.0f + hc_norm[up_row];
    const float h_n_val = float(static_cast<HT>((h_val * inv) * hn_w));
    mix_acc += w_mix * h_n_val;
  }
}
if (sub_lane == 0u && j < uint(D_DIM)) {
  x_in[j] = static_cast<OutT>(mix_acc * inv_hc);
}

#elif defined(QWEN4_HC_RESID_NORM)
// Vectorized vec<HT,4> deferred residual writeback + grouped RMSNorm(1+w) -> h_n [rows, HC_CNT * D_DIM].
// Matches QWEN4_HC_DECODE2_ND's exact vec<HT,4> reduction order -> 0-ULP M=1 == M=2..=16!
const uint s = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
if (s >= uint(HC_CNT) || t >= uint(rows)) return;

const ulong h_base = (ulong(t) * ulong(HC_CNT) + ulong(s)) * ulong(D_DIM);
const ulong p_base = ulong(t) * ulong(D_DIM);
const ulong w_base = ulong(s) * ulong(D_DIM);

float psc = 0.0f;
if (HAS_PREV) {
  const float raw = prev_inj[ulong(t) * ulong(HC_CNT) + ulong(s)] * inv_hc;
  const float er = exp(-fabs(raw));
  psc = (raw < 0.0f ? 2.0f * er : 2.0f) / (1.0f + er);
}

float ss = 0.0f;
if constexpr (D_DIM <= 2048) {
  constexpr uint N_ITERS = (uint(D_DIM) + 127u) / 128u;
  float4 h_reg[N_ITERS];
  #pragma unroll
  for (uint it = 0u; it < N_ITERS; ++it) {
    const uint j = it * 128u + lane * 4u;
    if (j < uint(D_DIM)) {
      float4 v = float4(*reinterpret_cast<const device vec<HT, 4>*>(h_in + h_base + ulong(j)));
      if (HAS_PREV) {
        const float4 pv = float4(*reinterpret_cast<const device vec<HT, 4>*>(prev_out + p_base + ulong(j)));
        const vec<HT, 4> hv = vec<HT, 4>(v + pv * psc);
        *reinterpret_cast<device vec<HT, 4>*>(h_out + h_base + ulong(j)) = hv;
        v = float4(hv);
      }
      h_reg[it] = v;
      ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
  }
  ss = simd_sum(ss);
  const float inv = rsqrt(ss / float(D_DIM) + eps);
  #pragma unroll
  for (uint it = 0u; it < N_ITERS; ++it) {
    const uint j = it * 128u + lane * 4u;
    if (j < uint(D_DIM)) {
      const float4 nw = float4(1.0f) + *reinterpret_cast<const device float4*>(hc_norm + w_base + ulong(j));
      *reinterpret_cast<device vec<HT, 4>*>(h_n + h_base + ulong(j)) = vec<HT, 4>((h_reg[it] * inv) * nw);
    }
  }
} else {
  for (uint j = lane * 4u; j < uint(D_DIM); j += 128u) {
    float4 v = float4(*reinterpret_cast<const device vec<HT, 4>*>(h_in + h_base + ulong(j)));
    if (HAS_PREV) {
      const float4 pv = float4(*reinterpret_cast<const device vec<HT, 4>*>(prev_out + p_base + ulong(j)));
      const vec<HT, 4> hv = vec<HT, 4>(v + pv * psc);
      *reinterpret_cast<device vec<HT, 4>*>(h_out + h_base + ulong(j)) = hv;
      v = float4(hv);
    }
    ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
  }
  ss = simd_sum(ss);
  const float inv = rsqrt(ss / float(D_DIM) + eps);

  const device HT* h_src = HAS_PREV ? h_out : h_in;
  for (uint j = lane * 4u; j < uint(D_DIM); j += 128u) {
    const float4 v = float4(*reinterpret_cast<const device vec<HT, 4>*>(h_src + h_base + ulong(j)));
    const float4 nw = float4(1.0f) + *reinterpret_cast<const device float4*>(hc_norm + w_base + ulong(j));
    *reinterpret_cast<device vec<HT, 4>*>(h_n + h_base + ulong(j)) = vec<HT, 4>((v * inv) * nw);
  }
}

#elif defined(QWEN4_HC_DOWN_SILU)
// Pure-BW 32-lane/row down + silu + inject projection directly over L2/SLC-hot `h_n`.
// Launch: group = [128, 1, 1] (4 simdgroups, 1 full 32-lane SG per output row),
//         grid  = [(ceil(LOWRANK/4) + HAS_INJ*ceil(HC_CNT/4)) * 128, ceil(m_dim / ROWS), 1].
constexpr uint N_TILES_DOWN = uint((LOWRANK + 3) / 4);
constexpr bool WIDE_STEP = (((K_DIM / HC_CNT) % 512) == 0);
const uint tile_x = threadgroup_position_in_grid.x;
const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
const uint m_u = uint(m_dim);
if (row_base >= m_u) return;
const uint cnt = min(uint(ROWS), m_u - row_base);

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const bool is_down = (tile_x < N_TILES_DOWN);
const uint n = is_down ? (tile_x * 4u + sg) : ((tile_x - N_TILES_DOWN) * 4u + sg);
const uint out_dim = is_down ? uint(LOWRANK) : uint(HC_CNT);
const uint n_safe = min(n, out_dim - 1u);
const device uint8_t* w_base = is_down ? w_down : w_inj;

if constexpr (ROWS == 1) {
  float acc = 0.0f;
  const device HT* x_row = h_n + ulong(row_base) * ulong(K_DIM);
  if (WIDE_STEP) {
    constexpr uint STEPS = uint(K_DIM / 512);
    const device uint8_t* wp = w_base + ulong(n_safe) * ulong(K_DIM) * 2ul + ulong(lane) * 32ul;
    const device HT* x_lane = x_row + ulong(lane) * 16ul;
    for (uint st = 0u; st < STEPS; ++st) {
      const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 1024ul);
      const uint4 w0 = wq[0];
      const uint4 w1 = wq[1];
      const device vec<HT, 4>* h4 = reinterpret_cast<const device vec<HT, 4>*>(x_lane + ulong(st) * 512ul);
      acc += qwen4_hc_dot8(w0, float4(h4[0]), float4(h4[1]))
           + qwen4_hc_dot8(w1, float4(h4[2]), float4(h4[3]));
    }
  } else {
    constexpr uint STEPS = uint(K_DIM / 128);
    const device uint8_t* wp = w_base + ulong(n_safe) * ulong(K_DIM) * 2ul + ulong(lane) * 8ul;
    const device HT* x_lane = x_row + ulong(lane) * 4ul;
    for (uint st = 0u; st < STEPS; ++st) {
      const uint2 w0 = *reinterpret_cast<const device uint2*>(wp + ulong(st) * 256ul);
      const float4 x0 = float4(*reinterpret_cast<const device vec<HT, 4>*>(x_lane + ulong(st) * 128ul));
      acc += qwen4_hc_dot4(w0, x0);
    }
  }
  const float d_val = simd_sum(acc);
  if (lane == 0u && n < out_dim) {
    if (is_down) {
      const float v = float(static_cast<OutT>(d_val)) * inv_hc;
      const float e = exp(-fabs(v));
      down_act[ulong(row_base) * ulong(LOWRANK) + ulong(n)] =
          static_cast<OutT>((v < 0.0f ? v * e : v) / (1.0f + e));
    } else if (HAS_INJ) {
      inj_raw[ulong(row_base) * ulong(HC_CNT) + ulong(n)] = d_val;
    }
  }
  return;
}

float acc[ROWS];
#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  acc[r] = 0.0f;
}

if (WIDE_STEP) {
  constexpr uint STEPS = uint(K_DIM / 512);
  const device uint8_t* wp = w_base + ulong(n_safe) * ulong(K_DIM) * 2ul + ulong(lane) * 32ul;
  const device HT* x_base = h_n + ulong(row_base) * ulong(K_DIM) + ulong(lane) * 16ul;
  if (cnt == uint(ROWS)) {
    for (uint st = 0u; st < STEPS; ++st) {
      const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 1024ul);
      const uint4 w0 = wq[0];
      const uint4 w1 = wq[1];
      const device HT* x_step = x_base + ulong(st) * 512ul;
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        const device vec<HT, 4>* h4 = reinterpret_cast<const device vec<HT, 4>*>(x_step + ulong(r) * ulong(K_DIM));
        acc[r] += qwen4_hc_dot8(w0, float4(h4[0]), float4(h4[1]))
                + qwen4_hc_dot8(w1, float4(h4[2]), float4(h4[3]));
      }
    }
  } else {
    for (uint st = 0u; st < STEPS; ++st) {
      const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 1024ul);
      const uint4 w0 = wq[0];
      const uint4 w1 = wq[1];
      const device HT* x_step = x_base + ulong(st) * 512ul;
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        const device vec<HT, 4>* h4 = reinterpret_cast<const device vec<HT, 4>*>(x_step + ulong(min(r, cnt - 1u)) * ulong(K_DIM));
        acc[r] += qwen4_hc_dot8(w0, float4(h4[0]), float4(h4[1]))
                + qwen4_hc_dot8(w1, float4(h4[2]), float4(h4[3]));
      }
    }
  }
} else {
  constexpr uint STEPS = uint(K_DIM / 128);
  const device uint8_t* wp = w_base + ulong(n_safe) * ulong(K_DIM) * 2ul + ulong(lane) * 8ul;
  const device HT* x_base = h_n + ulong(row_base) * ulong(K_DIM) + ulong(lane) * 4ul;
  for (uint st = 0u; st < STEPS; ++st) {
    const uint2 w0 = *reinterpret_cast<const device uint2*>(wp + ulong(st) * 256ul);
    const device HT* x_step = x_base + ulong(st) * 128ul;
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      const float4 x0 = float4(*reinterpret_cast<const device vec<HT, 4>*>(x_step + ulong(min(r, cnt - 1u)) * ulong(K_DIM)));
      acc[r] += qwen4_hc_dot4(w0, x0);
    }
  }
}

#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  if (r < cnt) {
    const float d_val = simd_sum(acc[r]);
    if (lane == 0u && n < out_dim) {
      const ulong row_i = ulong(row_base + r);
      if (is_down) {
        const float v = float(static_cast<OutT>(d_val)) * inv_hc;
        const float e = exp(-fabs(v));
        down_act[row_i * ulong(LOWRANK) + ulong(n)] =
            static_cast<OutT>((v < 0.0f ? v * e : v) / (1.0f + e));
      } else if (HAS_INJ) {
        inj_raw[row_i * ulong(HC_CNT) + ulong(n)] = d_val;
      }
    }
  }
}

#elif defined(QWEN4_HC_U2_HN)
// Pure-BW up(down_act) -> sigmoid(up_out) * h_n -> mean_s -> x_in[rows, D_DIM].
// Zero-spill `ROWS == 1` scalar path + `cnt == ROWS` fast path over L2/SLC-hot `h_n` & `down_act`.
constexpr uint STEPS = uint(LOWRANK / 128);
const uint tile_x = threadgroup_position_in_grid.x;
const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
const uint m_u = uint(m_dim);
if (row_base >= m_u) return;
const uint cnt = min(uint(ROWS), m_u - row_base);

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sub_lane = lane & 7u;
const uint j = tile_x * 16u + sg * 4u + (lane >> 3);
const uint j_safe = min(j, uint(D_DIM) - 1u);

if constexpr (ROWS == 1) {
  float mix_acc = 0.0f;
  const device OutT* x_base = down_act + ulong(row_base) * ulong(LOWRANK) + ulong(sub_lane) * 16ul;
  for (uint s = 0u; s < uint(HC_CNT); ++s) {
    const uint up_row = s * uint(D_DIM) + j_safe;
    const device uint8_t* wp =
        w_up + ulong(up_row) * ulong(LOWRANK) * 2ul + ulong(sub_lane) * 32ul;
    float u_acc = 0.0f;
    for (uint st = 0u; st < STEPS; ++st) {
      const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 256ul);
      const device vec<OutT, 4>* x4 = reinterpret_cast<const device vec<OutT, 4>*>(x_base + ulong(st) * 128ul);
      u_acc += qwen4_hc_dot8(wq[0], float4(x4[0]), float4(x4[1]))
             + qwen4_hc_dot8(wq[1], float4(x4[2]), float4(x4[3]));
    }
    u_acc += simd_shuffle_xor(u_acc, 1u);
    u_acc += simd_shuffle_xor(u_acc, 2u);
    u_acc += simd_shuffle_xor(u_acc, 4u);
    if (sub_lane == 0u && j < uint(D_DIM)) {
      const float u = float(static_cast<OutT>(u_acc));
      const float eu = exp(-fabs(u));
      const float w_mix = (u < 0.0f ? eu : 1.0f) / (1.0f + eu);
      mix_acc += w_mix * float(h_n[ulong(row_base) * ulong(HC_CNT * D_DIM) + ulong(up_row)]);
    }
  }
  if (sub_lane == 0u && j < uint(D_DIM)) {
    x_in[ulong(row_base) * ulong(D_DIM) + ulong(j)] = static_cast<OutT>(mix_acc * inv_hc);
  }
  return;
}

float mix_acc[ROWS];
#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  mix_acc[r] = 0.0f;
}

const device OutT* x_base = down_act + ulong(row_base) * ulong(LOWRANK) + ulong(sub_lane) * 16ul;

for (uint s = 0u; s < uint(HC_CNT); ++s) {
  const uint up_row = s * uint(D_DIM) + j_safe;
  const device uint8_t* wp =
      w_up + ulong(up_row) * ulong(LOWRANK) * 2ul + ulong(sub_lane) * 32ul;

  float u_acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    u_acc[r] = 0.0f;
  }

  if (cnt == uint(ROWS)) {
    for (uint st = 0u; st < STEPS; ++st) {
      const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 256ul);
      const uint4 w0 = wq[0];
      const uint4 w1 = wq[1];
      const device OutT* x_step = x_base + ulong(st) * 128ul;
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        const device vec<OutT, 4>* x4 = reinterpret_cast<const device vec<OutT, 4>*>(x_step + ulong(r) * ulong(LOWRANK));
        u_acc[r] += qwen4_hc_dot8(w0, float4(x4[0]), float4(x4[1]))
                  + qwen4_hc_dot8(w1, float4(x4[2]), float4(x4[3]));
      }
    }
  } else {
    for (uint st = 0u; st < STEPS; ++st) {
      const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 256ul);
      const uint4 w0 = wq[0];
      const uint4 w1 = wq[1];
      const device OutT* x_step = x_base + ulong(st) * 128ul;
      #pragma unroll
      for (uint r = 0u; r < uint(ROWS); ++r) {
        const device vec<OutT, 4>* x4 = reinterpret_cast<const device vec<OutT, 4>*>(x_step + ulong(min(r, cnt - 1u)) * ulong(LOWRANK));
        u_acc[r] += qwen4_hc_dot8(w0, float4(x4[0]), float4(x4[1]))
                  + qwen4_hc_dot8(w1, float4(x4[2]), float4(x4[3]));
      }
    }
  }

  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    if (r < cnt) {
      float u_val = u_acc[r];
      u_val += simd_shuffle_xor(u_val, 1u);
      u_val += simd_shuffle_xor(u_val, 2u);
      u_val += simd_shuffle_xor(u_val, 4u);
      if (sub_lane == 0u && j < uint(D_DIM)) {
        const float u = float(static_cast<OutT>(u_val));
        const float eu = exp(-fabs(u));
        const float w_mix = (u < 0.0f ? eu : 1.0f) / (1.0f + eu);
        mix_acc[r] += w_mix * float(h_n[ulong(row_base + r) * ulong(HC_CNT * D_DIM) + ulong(up_row)]);
      }
    }
  }
}

if (sub_lane == 0u && j < uint(D_DIM)) {
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    if (r < cnt) {
      x_in[ulong(row_base + r) * ulong(D_DIM) + ulong(j)] = static_cast<OutT>(mix_acc[r] * inv_hc);
    }
  }
}

#elif defined(QWEN4_HC_PREFILL_RESID_NORM)
// Single-pass register-cached in-place deferred residual writeback + grouped RMSNorm(1+w) for prefill!
// All HC_CNT streams of token t run in ONE threadgroup ([HC_CNT * 32, 1, 1]) so prev_out[t] hits L1 cache 4x,
// and h_reg avoids re-reading H a second time (-64 MB/block = -5.1 GB DRAM across 80 blocks!).
// Templates: D_DIM (multiple of 128, <= 4096), HC_CNT, HAS_PREV (bool), HT (bfloat|float).
// Launch: grid = [HC_CNT * 32, rows, 1], group = [HC_CNT * 32, 1, 1].
constexpr uint N_STEPS = uint(D_DIM / 128);
const uint s = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint t = threadgroup_position_in_grid.y;
if (s >= uint(HC_CNT) || t >= uint(rows)) return;

float psc = 0.0f;
if (HAS_PREV) {
  const float raw = prev_inj[ulong(t) * ulong(HC_CNT) + ulong(s)] * inv_hc;
  const float er = exp(-fabs(raw));
  psc = (raw < 0.0f ? 2.0f * er : 2.0f) / (1.0f + er);
}

const ulong h_base4 = ((ulong(t) * ulong(HC_CNT) + ulong(s)) * ulong(D_DIM)) >> 2u;
const ulong p_base4 = (ulong(t) * ulong(D_DIM)) >> 2u;
const ulong w_base4 = (ulong(s) * ulong(D_DIM)) >> 2u;
device vec<HT, 4>* h4 = reinterpret_cast<device vec<HT, 4>*>(h);
device vec<HT, 4>* hn4 = reinterpret_cast<device vec<HT, 4>*>(h_n);
const device vec<HT, 4>* p4 = reinterpret_cast<const device vec<HT, 4>*>(prev_out);
const device float4* nw4 = reinterpret_cast<const device float4*>(hc_norm);

vec<HT, 4> h_reg[N_STEPS];
float ss = 0.0f;
#pragma unroll
for (uint st = 0u; st < N_STEPS; ++st) {
  const ulong off4 = ulong(st * 32u + lane);
  vec<HT, 4> hv = h4[h_base4 + off4];
  float4 v = float4(hv);
  if (HAS_PREV) {
    const float4 pv = float4(p4[p_base4 + off4]);
    hv = vec<HT, 4>(v + pv * psc);
    h4[h_base4 + off4] = hv;
    v = float4(hv);
  }
  h_reg[st] = hv;
  ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
}
ss = simd_sum(ss);
const float inv = rsqrt(ss / float(D_DIM) + eps);

#pragma unroll
for (uint st = 0u; st < N_STEPS; ++st) {
  const ulong off4 = ulong(st * 32u + lane);
  const float4 v = float4(h_reg[st]);
  const float4 nw = float4(1.0f) + nw4[w_base4 + off4];
  hn4[h_base4 + off4] = vec<HT, 4>((v * inv) * nw);
}

#elif defined(QWEN4_HC_DOWN_SILU_NAX)
// Clean-room fused Metal 4 NAX BF16 HC down_proj + block_inject_proj + SiLU(x * inv_hc) for prefill!
// Eliminates separate 4-col inject GEMM (saving 2.56 GB of duplicate h_n reads!) + down_raw + HC_SILU_DIV.
// Parameterized (TM, TN, NSG): (64,64,4) for M<=2048, (128,64,4) for M>2048 (-12.5 ms / 81 blocks at M=4096!).
// Templates: TM, TN, NSG, K_DIM, LOWRANK (mult of TN), HC_CNT, HAS_INJ (bool).
// Launch: grid = [(LOWRANK / TN + (HAS_INJ ? 1 : 0)) * NSG * 32, ceil(rows / TM), 1], group = [NSG * 32, 1, 1].
constexpr uint N_TILES_DOWN = uint(LOWRANK / TN);
const uint tile_x = threadgroup_position_in_grid.x;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
const int m_i = int(rows);
if (m0 >= m_i) return;

const bool is_down = (tile_x < N_TILES_DOWN);
if (!is_down && !HAS_INJ) return;

using TA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;

TA A(const_cast<device bfloat*>(h_n), dextents<int32_t, 2>(K_DIM, m_i));
auto mA = A.slice(0, m0);

if (is_down) {
  const int n0 = int(tile_x) * TN;
  TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w_down)),
       dextents<int32_t, 2>(K_DIM, LOWRANK));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(mA, mB, acc);
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      const int mi = m0 + int(idx[1]);
      if (ni < LOWRANK && mi < m_i) {
        const float v = float(bfloat(acc[i])) * inv_hc;
        const float e = exp(-fabs(v));
        down_act[ulong(mi) * ulong(LOWRANK) + ulong(ni)] =
            bfloat((v < 0.0f ? v * e : v) / (1.0f + e));
      }
    }
  }
} else {
  TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w_inj)),
       dextents<int32_t, 2>(K_DIM, HC_CNT));
  auto mB = B.slice(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(mA, mB, acc);
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const int ni = int(idx[0]);
      const int mi = m0 + int(idx[1]);
      if (ni < HC_CNT && mi < m_i) {
        inj_raw[ulong(mi) * ulong(HC_CNT) + ulong(ni)] = acc[i];
      }
    }
  }
}

#elif defined(QWEN4_HC_UP_MIX_MEAN_NAX)
// Clean-room fused Metal 4 NAX BF16 HC up_proj + sigmoid mix + stream mean for prefill!
// Completely eliminates materializing up_out [rows, HC_CNT * D_DIM] (-5.18 GB DRAM across 81 blocks!).
// Templates: D_DIM (mult of 64), HC_CNT, LOWRANK.
// Launch: grid = [(D_DIM / 64) * 128, ceil(rows / 64), 1], group = [128, 1, 1] (16 KiB TG SRAM).
const int j0 = int(threadgroup_position_in_grid.x) * 64;
const int m0 = int(threadgroup_position_in_grid.y) * 64;
const int m_i = int(rows);
if (m0 >= m_i || j0 >= D_DIM) return;

const uint tid = thread_index_in_threadgroup;
threadgroup float tg_u[64 * 64];
threadgroup float4* tg_u4 = reinterpret_cast<threadgroup float4*>(tg_u);

using TA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TU = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    64, 64, LOWRANK, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<4>> op;

TA A(const_cast<device bfloat*>(down_act), dextents<int32_t, 2>(LOWRANK, m_i));
auto mA = A.slice(0, m0);
TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w_up)),
     dextents<int32_t, 2>(LOWRANK, HC_CNT * D_DIM));
TU U_tg(tg_u, dextents<int32_t, 2>(64, 64));

const device bfloat4* hn4 = reinterpret_cast<const device bfloat4*>(h_n);
device bfloat4* xin4 = reinterpret_cast<device bfloat4*>(x_in);
constexpr uint D4 = uint(D_DIM / 4);
const uint j04 = uint(j0 / 4);

float4 mix_acc[8];
#pragma unroll
for (uint k = 0u; k < 8u; ++k) {
  mix_acc[k] = float4(0.0f);
}

for (uint s = 0u; s < uint(HC_CNT); ++s) {
  auto mB = B.slice(0, int(s) * D_DIM + j0);
  auto u_acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(mA, mB, u_acc);
  u_acc.store(U_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) {
    const uint idx4 = k * 128u + tid;
    const uint r = idx4 >> 4u;
    const uint c4 = idx4 & 15u;
    const int t = m0 + int(r);
    if (t < m_i) {
      const float4 u = float4(bfloat4(tg_u4[idx4]));
      const float4 eu = exp(-fabs(u));
      const float4 wm = select(float4(1.0f), eu, u < 0.0f) / (float4(1.0f) + eu);
      const size_t hn_off4 = (size_t(t) * size_t(HC_CNT) + size_t(s)) * size_t(D4) + size_t(j04 + c4);
      mix_acc[k] += wm * float4(hn4[hn_off4]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

#pragma unroll
for (uint k = 0u; k < 8u; ++k) {
  const uint idx4 = k * 128u + tid;
  const uint r = idx4 >> 4u;
  const uint c4 = idx4 & 15u;
  const int t = m0 + int(r);
  if (t < m_i) {
    xin4[size_t(t) * size_t(D4) + size_t(j04 + c4)] = bfloat4(mix_acc[k] * inv_hc);
  }
}

#else
#error "qwen4_hc.metal requires a QWEN4_HC_* variant macro"
#endif
