// Clean-room multi-slot attention combine and fused combine+hfull kernels for Inkling 2.
// Strictly 0-ULP bit-identical to looping `ik_attn_combine` / `ik_attn_combine_hfull` per slot
// (including mixed nch == 1, nch < 64, and nch >= 64 lanes in a single launch!).
//
// `cmeta` U32 layout:
//   Header `cmeta[0..4]`:
//     [0] hq, [1] total_rows, [2] reserved, [3] reserved
//   Per-row descriptor at `4 + r_idx * 4` (for `r_idx` in `0..total_rows`):
//     [0] global_row (row index in stacked sink, gate, and output out / x_rot / c_out)
//     [1] local_row | (use_exp2_sink_when_nch1 << 16)
//     [2] nch
//     [3] part_entry_off (lane start in `part` in units of (HD + 2) floats)

#ifdef IK_COMBINE_HFULL_MULTI
// Multi-slot fused chunk fold + sink + optional gate + HR-NAX full-row orthogonal rotation.
// Templates: HD (128), HQ, K_DIM (= HQ * HD, multiple of 128, <= 4096), NUM_SGS (= K_DIM / 128), HAS_G
// Inputs: part (F32), sink, gate, su_inv (F16), cmeta (U32)
// Outputs: x_rot (F16), c_out (F32)
// Launch: grid = [total_rows * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1]
const uint r_idx = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const uint total_rows = cmeta[1];
if (r_idx >= total_rows) {
  return;
}

const uint rbase = 4u + (r_idx << 2u);
const uint global_row = cmeta[rbase + 0u];
const uint local_row = cmeta[rbase + 1u] & 0xffffu;
const uint nch = cmeta[rbase + 2u];
const uint part_entry_off = cmeta[rbase + 3u];

const uint col = sg * 128u + lane * 4u;
const uint h = col / uint(HD);
const uint d0 = col % uint(HD);
const size_t qr_g = size_t(global_row) * uint(HQ) + h;
const size_t qr_l = size_t(local_row) * uint(HQ) + h;

float M = -INFINITY;
float L = 0.0f;
float O[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (uint y = 0u; y < nch; ++y) {
  const size_t pb = (size_t(part_entry_off) + qr_l * size_t(nch) + size_t(y)) * (uint(HD) + 2u);
  const float2 p_ml = *(const device float2*)(part + pb);
  const float2 oc_lo = *(const device float2*)(part + pb + 2u + d0);
  const float2 oc_hi = *(const device float2*)(part + pb + 4u + d0);
  float oc[4] = {oc_lo.x, oc_lo.y, oc_hi.x, oc_hi.y};
  ik_attn_fold<4>(M, L, O, p_ml.x, p_ml.y, oc);
}
ik_attn_sink(M, L, O, 4u, float(sink[qr_g]));

float v_arr[4];
#pragma unroll
for (uint i = 0u; i < 4u; ++i) {
  float v = O[i] / L;
  if (HAS_G) {
    v = v * (1.0f / (1.0f + metal::exp(-float(gate[qr_g * uint(HD) + d0 + i]))));
  }
  v_arr[i] = v;
}
const float4 xv = float4(v_arr[0], v_arr[1], v_arr[2], v_arr[3]);

threadgroup float tg[K_DIM];
ik_hfull_epilogue<K_DIM, NUM_SGS>(
    xv,
    su_inv,
    x_rot + size_t(global_row) * uint(K_DIM),
    c_out + global_row,
    sg,
    lane,
    tg);

#else
// Multi-slot chunk fold + sink + optional sigmoid(gate) for HD == 128.
// Templates: HD (128), NSG (1 or 8), OutT (float or bfloat), HAS_G (bool)
// Inputs: part (F32), sink, gate, cmeta (U32)
// Outputs: out (OutT)
// Launch: grid = [total_rows * hq * NSG * 32, 1, 1], group = [NSG * 32, 1, 1]
#pragma clang fp contract(off)
const uint gi = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const uint hq = cmeta[0];
const uint total_rows = cmeta[1];
const uint r_idx = gi / hq;
const uint h = gi - r_idx * hq;
if (r_idx >= total_rows) {
  return;
}

const uint rbase = 4u + (r_idx << 2u);
const uint global_row = cmeta[rbase + 0u];
const uint word1 = cmeta[rbase + 1u];
const uint local_row = word1 & 0xffffu;
const bool use_exp2_sink = (word1 >> 16u) != 0u;
const uint nch = cmeta[rbase + 2u];
const uint part_entry_off = cmeta[rbase + 3u];

const size_t qr_g = size_t(global_row) * size_t(hq) + size_t(h);
const size_t qr_l = size_t(local_row) * size_t(hq) + size_t(h);
const uint d0 = lane * 4u;

// Exact 0-ULP match to single-slot Q8 coop SINGLE=true (which uses exp2((...) * LOG2E) for sink)
// when an nch == 1 Q8 lane is combined alongside multi-chunk lanes in one batch.
if (nch == 1u && use_exp2_sink) {
  if (sg > 0u) {
    return;
  }
  constexpr float LOG2E = 1.4426950408889634f;
  const size_t pb = (size_t(part_entry_off) + qr_l) * 130u;
  const float2 p_ml = *(const device float2*)(part + pb);
  const float2 oc_lo = *(const device float2*)(part + pb + 2u + d0);
  const float2 oc_hi = *(const device float2*)(part + pb + 4u + d0);
  float mg = p_ml.x;
  float lg = p_ml.y;
  const float s = float(sink[qr_g]);
  float al = 1.0f;
  if (s > mg) {
    al = (mg == -INFINITY) ? 0.0f : metal::exp2((mg - s) * LOG2E);
    lg = lg * al;
    mg = s;
  }
  lg = lg + metal::exp2((s - mg) * LOG2E);
  float4 out4 = float4(oc_lo.x, oc_lo.y, oc_hi.x, oc_hi.y);
  if (al != 1.0f) {
    out4 = out4 * al;
  }
  out4.x = out4.x / lg;
  out4.y = out4.y / lg;
  out4.z = out4.z / lg;
  out4.w = out4.w / lg;
  if constexpr (HAS_G) {
    const size_t go = qr_g * 128u + d0;
    const float4 gv = float4(float(gate[go + 0u]), float(gate[go + 1u]),
                             float(gate[go + 2u]), float(gate[go + 3u]));
    out4 = out4 * (1.0f / (1.0f + metal::exp(-gv)));
  }
  *(device vec<OutT, 4>*)(out + qr_g * 128u + d0) = vec<OutT, 4>(out4);
  return;
}

// Exact 0-ULP fold order parity when mixing nch < 64 (NSG=1 order) and nch >= 64 (NSG=8 order).
if constexpr (NSG > 1) {
  if (nch < 64u) {
    if (sg > 0u) {
      return;
    }
    float M = -INFINITY;
    float L = 0.0f;
    float O[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint y = 0u; y < nch; ++y) {
      const size_t pb = (size_t(part_entry_off) + qr_l * size_t(nch) + size_t(y)) * 130u;
      const float2 p_ml = *(const device float2*)(part + pb);
      const float2 oc_lo = *(const device float2*)(part + pb + 2u + d0);
      const float2 oc_hi = *(const device float2*)(part + pb + 4u + d0);
      float oc[4] = {oc_lo.x, oc_lo.y, oc_hi.x, oc_hi.y};
      ik_attn_fold<4>(M, L, O, p_ml.x, p_ml.y, oc);
    }
    ik_attn_sink(M, L, O, 4u, float(sink[qr_g]));
    float4 out4;
    out4.x = O[0] / L;
    out4.y = O[1] / L;
    out4.z = O[2] / L;
    out4.w = O[3] / L;
    if constexpr (HAS_G) {
      const size_t go = qr_g * 128u + d0;
      const float4 gv = float4(float(gate[go + 0u]), float(gate[go + 1u]),
                               float(gate[go + 2u]), float(gate[go + 3u]));
      out4 = out4 * (1.0f / (1.0f + metal::exp(-gv)));
    }
    *(device vec<OutT, 4>*)(out + qr_g * 128u + d0) = vec<OutT, 4>(out4);
    return;
  }
}

float M = -INFINITY;
float L = 0.0f;
float O[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (uint y = sg; y < nch; y += uint(NSG)) {
  const size_t pb = (size_t(part_entry_off) + qr_l * size_t(nch) + size_t(y)) * 130u;
  const float2 p_ml = *(const device float2*)(part + pb);
  const float2 oc_lo = *(const device float2*)(part + pb + 2u + d0);
  const float2 oc_hi = *(const device float2*)(part + pb + 4u + d0);
  float oc[4] = {oc_lo.x, oc_lo.y, oc_hi.x, oc_hi.y};
  ik_attn_fold<4>(M, L, O, p_ml.x, p_ml.y, oc);
}
if constexpr (NSG > 1) {
  threadgroup float tg_m[NSG];
  threadgroup float tg_l[NSG];
  threadgroup float4 tg_o[NSG * 32u];
  if (lane == 0u) {
    tg_m[sg] = M;
    tg_l[sg] = L;
  }
  tg_o[sg * 32u + lane] = float4(O[0], O[1], O[2], O[3]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0u) {
    return;
  }
  for (uint s = 1u; s < uint(NSG); ++s) {
    const float4 os = tg_o[s * 32u + lane];
    float oc[4] = {os.x, os.y, os.z, os.w};
    ik_attn_fold<4>(M, L, O, tg_m[s], tg_l[s], oc);
  }
}
ik_attn_sink(M, L, O, 4u, float(sink[qr_g]));
float4 out4;
out4.x = O[0] / L;
out4.y = O[1] / L;
out4.z = O[2] / L;
out4.w = O[3] / L;
if constexpr (HAS_G) {
  const size_t go = qr_g * 128u + d0;
  const float4 gv = float4(float(gate[go + 0u]), float(gate[go + 1u]),
                           float(gate[go + 2u]), float(gate[go + 3u]));
  out4 = out4 * (1.0f / (1.0f + metal::exp(-gv)));
}
*(device vec<OutT, 4>*)(out + qr_g * 128u + d0) = vec<OutT, 4>(out4);
#endif
