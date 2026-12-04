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
// Fused Hyper-Connection Decode Kernel 1:
// [Optional deferred residual writeback H_out = HT(H_in + prev_out * 2*sigmoid(prev_inj/hc))]
// + grouped RMSNorm(1+w) -> inv_rms_out
// + down(H_n) -> silu(down / hc) -> down_act
// + [optional] inject(H_n) -> inj_raw (F32).
//
// Templates: K_DIM (hc_w, %128==0), D_DIM (hidden, %128==0), HC_CNT (<=8), LOWRANK (%8==0),
//            ROWS (1|2|4|8), HAS_PREV (0|1), HAS_INJ (0|1), HT (bfloat|float), OutT (bfloat|float).
// Launch: group = [64, 1, 1] (2 simdgroups, 8 output rows/TG, 8 lanes/row),
//         grid  = [(LOWRANK/8 + HAS_INJ) * 64, ceil(m_dim / ROWS), 1].
constexpr uint N_TILES_DOWN = uint(LOWRANK / 8);
constexpr uint STEPS = uint(K_DIM / 128);
const uint tile_x = threadgroup_position_in_grid.x;
const uint row_base = threadgroup_position_in_grid.y * uint(ROWS);
const uint m_u = uint(m_dim);
if (row_base >= m_u) return;
const uint cnt = min(uint(ROWS), m_u - row_base);

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_index_in_threadgroup;
const uint sub_lane = lane & 7u;

threadgroup float tg_inv[ROWS][HC_CNT];
threadgroup float tg_pscale[ROWS][HC_CNT];

for (uint r = 0u; r < cnt; ++r) {
  const ulong row_i = ulong(row_base + r);
  if (HAS_PREV) {
    if (tid < uint(HC_CNT)) {
      const float raw = prev_inj[row_i * ulong(HC_CNT) + ulong(tid)] * inv_hc;
      const float er = exp(-fabs(raw));
      tg_pscale[r][tid] = (raw < 0.0f ? 2.0f * er : 2.0f) / (1.0f + er);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint s = sg; s < uint(HC_CNT); s += 2u) {
    const ulong h_base = (row_i * ulong(HC_CNT) + ulong(s)) * ulong(D_DIM);
    const ulong p_base = row_i * ulong(D_DIM);
    const float psc = HAS_PREV ? tg_pscale[r][s] : 0.0f;
    float ss = 0.0f;
    for (uint j = lane; j < uint(D_DIM); j += 32u) {
      float v = float(h_in[h_base + ulong(j)]);
      if (HAS_PREV) {
        v = float(static_cast<HT>(v + float(prev_out[p_base + ulong(j)]) * psc));
        if (tile_x == 0u) {
          h_out[h_base + ulong(j)] = static_cast<HT>(v);
        }
      }
      ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) {
      const float inv = rsqrt(ss / float(D_DIM) + eps);
      tg_inv[r][s] = inv;
      if (tile_x == 0u) {
        inv_rms_out[row_i * ulong(HC_CNT) + ulong(s)] = inv;
      }
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const bool is_down = (tile_x < N_TILES_DOWN);
const uint n = is_down ? (tile_x * 8u + sg * 4u + (lane >> 3)) : (sg * 4u + (lane >> 3));
const uint out_dim = is_down ? uint(LOWRANK) : uint(HC_CNT);
const uint n_safe = min(n, out_dim - 1u);
const device uint8_t* w_base = is_down ? w_down : w_inj;
const device uint8_t* wp = w_base + ulong(n_safe) * ulong(K_DIM) * 2ul + ulong(sub_lane) * 32ul;

float acc[ROWS];
#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  acc[r] = 0.0f;
}

for (uint st = 0u; st < STEPS; ++st) {
  const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 256ul);
  const uint4 w0 = wq[0];
  const uint4 w1 = wq[1];
  const uint k_off = st * 128u + sub_lane * 16u;
  const uint s = k_off / uint(D_DIM);
  const uint j0 = k_off - s * uint(D_DIM);

  const device float4* nw4 = reinterpret_cast<const device float4*>(hc_norm + k_off);
  const float4 n0 = float4(1.0f) + nw4[0];
  const float4 n1 = float4(1.0f) + nw4[1];
  const float4 n2 = float4(1.0f) + nw4[2];
  const float4 n3 = float4(1.0f) + nw4[3];

  for (uint r = 0u; r < cnt; ++r) {
    const ulong row_i = ulong(row_base + r);
    const device vec<HT, 4>* h4 =
        reinterpret_cast<const device vec<HT, 4>*>(h_in + row_i * ulong(K_DIM) + ulong(k_off));
    float4 x0 = float4(h4[0]);
    float4 x1 = float4(h4[1]);
    float4 x2 = float4(h4[2]);
    float4 x3 = float4(h4[3]);
    if (HAS_PREV) {
      const float psc = tg_pscale[r][s];
      const device vec<HT, 4>* p4 =
          reinterpret_cast<const device vec<HT, 4>*>(prev_out + row_i * ulong(D_DIM) + ulong(j0));
      x0 = float4(vec<HT, 4>(x0 + float4(p4[0]) * psc));
      x1 = float4(vec<HT, 4>(x1 + float4(p4[1]) * psc));
      x2 = float4(vec<HT, 4>(x2 + float4(p4[2]) * psc));
      x3 = float4(vec<HT, 4>(x3 + float4(p4[3]) * psc));
    }
    const float inv = tg_inv[r][s];
    x0 = float4(vec<HT, 4>((x0 * inv) * n0));
    x1 = float4(vec<HT, 4>((x1 * inv) * n1));
    x2 = float4(vec<HT, 4>((x2 * inv) * n2));
    x3 = float4(vec<HT, 4>((x3 * inv) * n3));

    const float a = qwen4_hc_dot8(w0, x0, x1);
    const float b = qwen4_hc_dot8(w1, x2, x3);
    acc[r] += a + b;
  }
}

for (uint r = 0u; r < cnt; ++r) {
  float d_val = acc[r];
  d_val += simd_shuffle_xor(d_val, 1u);
  d_val += simd_shuffle_xor(d_val, 2u);
  d_val += simd_shuffle_xor(d_val, 4u);
  if (sub_lane == 0u && n < out_dim) {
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

#elif defined(QWEN4_HC_DECODE2_U2)
// Fused Hyper-Connection Decode Kernel 2:
// up(down_act) -> sigmoid(up_out) * H_n -> mean_s -> x_in[rows, D_DIM].
// Zero [hc_w] DRAM intermediates (`h_n`, `up_out` never materialize!).
//
// Templates: D_DIM (hidden, %16==0), HC_CNT (<=8), LOWRANK (%128==0),
//            ROWS (1|2|4|8), HT (bfloat|float), OutT (bfloat|float).
// Launch: group = [128, 1, 1] (4 simdgroups, 16 hidden dims/TG, 8 lanes/dim),
//         grid  = [ceil(D_DIM / 16) * 128, ceil(m_dim / ROWS), 1].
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

float mix_acc[ROWS];
#pragma unroll
for (uint r = 0u; r < uint(ROWS); ++r) {
  mix_acc[r] = 0.0f;
}

for (uint s = 0u; s < uint(HC_CNT); ++s) {
  const uint up_row = s * uint(D_DIM) + j_safe;
  const device uint8_t* wp =
      w_up + ulong(up_row) * ulong(LOWRANK) * 2ul + ulong(sub_lane) * 32ul;

  float u_acc[ROWS];
  #pragma unroll
  for (uint r = 0u; r < uint(ROWS); ++r) {
    u_acc[r] = 0.0f;
  }

  for (uint st = 0u; st < STEPS; ++st) {
    const device uint4* wq = reinterpret_cast<const device uint4*>(wp + ulong(st) * 256ul);
    const uint4 w0 = wq[0];
    const uint4 w1 = wq[1];
    const uint k_off = st * 128u + sub_lane * 16u;
    for (uint r = 0u; r < cnt; ++r) {
      const device OutT* x_ptr = down_act + ulong(row_base + r) * ulong(LOWRANK) + ulong(k_off);
      const float4 x0 = float4(*reinterpret_cast<const device vec<OutT, 4>*>(x_ptr + 0u));
      const float4 x1 = float4(*reinterpret_cast<const device vec<OutT, 4>*>(x_ptr + 4u));
      const float4 x2 = float4(*reinterpret_cast<const device vec<OutT, 4>*>(x_ptr + 8u));
      const float4 x3 = float4(*reinterpret_cast<const device vec<OutT, 4>*>(x_ptr + 12u));
      u_acc[r] += qwen4_hc_dot8(w0, x0, x1) + qwen4_hc_dot8(w1, x2, x3);
    }
  }

  for (uint r = 0u; r < cnt; ++r) {
    float u_val = u_acc[r];
    u_val += simd_shuffle_xor(u_val, 1u);
    u_val += simd_shuffle_xor(u_val, 2u);
    u_val += simd_shuffle_xor(u_val, 4u);
    if (sub_lane == 0u && j < uint(D_DIM)) {
      const float u = float(static_cast<OutT>(u_val));
      const float eu = exp(-fabs(u));
      const float w_mix = (u < 0.0f ? eu : 1.0f) / (1.0f + eu);
      const ulong row_i = ulong(row_base + r);
      const float h_val = float(h_cur[row_i * ulong(HC_CNT * D_DIM) + ulong(up_row)]);
      const float inv = inv_rms[row_i * ulong(HC_CNT) + ulong(s)];
      const float hn_w = 1.0f + hc_norm[up_row];
      const float h_n_val = float(static_cast<HT>((h_val * inv) * hn_w));
      mix_acc[r] += w_mix * h_n_val;
    }
  }
}

if (sub_lane == 0u && j < uint(D_DIM)) {
  for (uint r = 0u; r < cnt; ++r) {
    x_in[ulong(row_base + r) * ulong(D_DIM) + ulong(j)] = static_cast<OutT>(mix_acc[r] * inv_hc);
  }
}

#else
#error "qwen4_hc.metal requires a QWEN4_HC_* variant macro"
#endif
