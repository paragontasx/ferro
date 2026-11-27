// attn_sconv_depth_rms: written for hivengine (hrnax-fuse). Fuses post-attention static short_conv
// (+ optional Mode::Step pending staging + optional non-boundary residual add + optional VerifyTree
// parent conv_src) + unweighted RMS of `r` + depth attention over `(stack[0..nb], rms(r))` with `mlp_q`
// + optional weighted `mlp_norm` (OUT_NORM) + optional HR-NAX full-row rotation (OUT_HFULL) or the
// normed row as F16 for native experts (OUT_HALF, Plan N) into ONE dispatch across ALL 48 visits!
// Zero dynamically-indexed local arrays (scalar registers for NB<=4 + vectorized float4/vec4 conv loads
// + reused TG scratch) -> zero register spills, maximum M5 Max occupancy, strict 0-ULP row invariance.
//
// Templates: K_DIM, NUM_SGS, STAGE, RESID, TREE, OUT_NORM, OUT_HFULL, OUT_HALF, ConvWT, NWT
// Inputs: tail, a, conv_w, resid, conv_src, stack, q, norm_w, su_inv,
// nb, rows, stack_stride_rows, row_off, conv_k, conv_div, scale, rms_eps, norm_eps
// Outputs: r_out (F32, [rows][K_DIM]), pending (F32, [rows][K_DIM] or dummy),
// out (F32, [rows][K_DIM]), x_rot (F16, [rows][K_DIM] or dummy: rotated row, or the normed row
// under OUT_HALF), c_out (F32, [rows] or dummy)
// Launch: grid = [rows * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1]
#pragma clang fp contract(off)
constexpr uint D = uint(K_DIM);
constexpr uint NB_SG = uint(NUM_SGS);
const uint row = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint col = sg * 128u + lane * 4u;

const uint NB = uint(nb);
const uint SR = uint(stack_stride_rows);
const uint ROFF = uint(row_off);
const uint KK = uint(conv_k);
const uint keep = KK - 1u;

threadgroup float tg[OUT_HFULL ? K_DIM : 1];
threadgroup float partial_s[6][32];
threadgroup float partial_o[32];

// Stage 1: Vectorized static post-attention short_conv (+ optional pending staging + residual add).
const size_t rbase = size_t(row) * D;
const float4 av = *(const device float4*)(a + rbase + col);
if (STAGE) {
  *(device float4*)(pending + rbase + col) = av;
}

float4 rv;
if (KK == 4u) {
  float4 v0, v1, v2;
  if (TREE) {
    const int s0 = int(conv_src[row * 3u + 2u]);
    const int s1 = int(conv_src[row * 3u + 1u]);
    const int s2 = int(conv_src[row * 3u + 0u]);
    v0 = s0 < 0 ? *(const device float4*)(tail + size_t(3 + s0) * D + col)
                : *(const device float4*)(a + size_t(s0) * D + col);
    v1 = s1 < 0 ? *(const device float4*)(tail + size_t(3 + s1) * D + col)
                : *(const device float4*)(a + size_t(s1) * D + col);
    v2 = s2 < 0 ? *(const device float4*)(tail + size_t(3 + s2) * D + col)
                : *(const device float4*)(a + size_t(s2) * D + col);
  } else {
    v0 = (row < 3u) ? *(const device float4*)(tail + size_t(row) * D + col)
                    : *(const device float4*)(a + size_t(row - 3u) * D + col);
    v1 = (row + 1u < 3u) ? *(const device float4*)(tail + size_t(row + 1u) * D + col)
                         : *(const device float4*)(a + size_t(row - 2u) * D + col);
    v2 = (row + 2u < 3u) ? *(const device float4*)(tail + size_t(row + 2u) * D + col)
                         : *(const device float4*)(a + size_t(row - 1u) * D + col);
  }
  const vec<ConvWT, 4> w0r = *(const device vec<ConvWT, 4>*)(conv_w + size_t(col + 0u) * 4u);
  const vec<ConvWT, 4> w1r = *(const device vec<ConvWT, 4>*)(conv_w + size_t(col + 1u) * 4u);
  const vec<ConvWT, 4> w2r = *(const device vec<ConvWT, 4>*)(conv_w + size_t(col + 2u) * 4u);
  const vec<ConvWT, 4> w3r = *(const device vec<ConvWT, 4>*)(conv_w + size_t(col + 3u) * 4u);
  const float4 w0 = float4(float(w0r.x), float(w0r.y), float(w0r.z), float(w0r.w));
  const float4 w1 = float4(float(w1r.x), float(w1r.y), float(w1r.z), float(w1r.w));
  const float4 w2 = float4(float(w2r.x), float(w2r.y), float(w2r.z), float(w2r.w));
  const float4 w3 = float4(float(w3r.x), float(w3r.y), float(w3r.z), float(w3r.w));

  // Exact j=0,1,2,3 left-to-right accumulation order matching short_conv.metal (contract off).
  float c0 = (((0.0f + w0.x * v0.x) + w0.y * v1.x) + w0.z * v2.x) + w0.w * av.x;
  float c1 = (((0.0f + w1.x * v0.y) + w1.y * v1.y) + w1.z * v2.y) + w1.w * av.y;
  float c2 = (((0.0f + w2.x * v0.z) + w2.y * v1.z) + w2.z * v2.z) + w2.w * av.z;
  float c3 = (((0.0f + w3.x * v0.w) + w3.y * v1.w) + w3.z * v2.w) + w3.w * av.w;
  rv = float4((c0 + av.x) / conv_div, (c1 + av.y) / conv_div, (c2 + av.z) / conv_div, (c3 + av.w) / conv_div);
  if (RESID) {
    rv = *(const device float4*)(resid + rbase + col) + rv;
  }
} else {
  float4 acc = float4(0.0f);
  for (uint j = 0u; j < KK; ++j) {
    float4 vv;
    if (TREE) {
      if (j == keep) {
        vv = av;
      } else {
        const uint lag = keep - j;
        const int sr = int(conv_src[row * 3u + (lag - 1u)]);
        vv = sr < 0 ? *(const device float4*)(tail + size_t(int(keep) + sr) * D + col)
                    : *(const device float4*)(a + size_t(sr) * D + col);
      }
    } else {
      const uint s = row + j;
      vv = s < keep ? *(const device float4*)(tail + size_t(s) * D + col)
                    : *(const device float4*)(a + size_t(s - keep) * D + col);
    }
    acc.x += float(conv_w[size_t(col + 0u) * KK + j]) * vv.x;
    acc.y += float(conv_w[size_t(col + 1u) * KK + j]) * vv.y;
    acc.z += float(conv_w[size_t(col + 2u) * KK + j]) * vv.z;
    acc.w += float(conv_w[size_t(col + 3u) * KK + j]) * vv.w;
  }
  rv = (acc + av) / conv_div;
  if (RESID) {
    rv = *(const device float4*)(resid + rbase + col) + rv;
  }
}
*(device float4*)(r_out + rbase + col) = rv;

// Stage 2: Register-only depth attention over (stack[0..NB], rms(rv)) with mlp_q (NB <= 4).
const float4 qv = *(const device float4*)(q + col);
const size_t grow = size_t(ROFF + row);
const size_t stride_elems = size_t(SR) * D;
const device float* st_row = stack + grow * D + col;

float4 sv0 = float4(0.0f), sv1 = float4(0.0f), sv2 = float4(0.0f), sv3 = float4(0.0f);
float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
if (NB > 0u) {
  sv0 = *(const device float4*)(st_row + 0u * stride_elems);
  a0 = sv0.x * qv.x + sv0.y * qv.y + sv0.z * qv.z + sv0.w * qv.w;
}
if (NB > 1u) {
  sv1 = *(const device float4*)(st_row + 1u * stride_elems);
  a1 = sv1.x * qv.x + sv1.y * qv.y + sv1.z * qv.z + sv1.w * qv.w;
}
if (NB > 2u) {
  sv2 = *(const device float4*)(st_row + 2u * stride_elems);
  a2 = sv2.x * qv.x + sv2.y * qv.y + sv2.z * qv.z + sv2.w * qv.w;
}
if (NB > 3u) {
  sv3 = *(const device float4*)(st_row + 3u * stride_elems);
  a3 = sv3.x * qv.x + sv3.y * qv.y + sv3.z * qv.z + sv3.w * qv.w;
}
const float ap = rv.x * qv.x + rv.y * qv.y + rv.z * qv.z + rv.w * qv.w;
const float sum_x2 = rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;

if (NB > 0u) { const float s = simd_sum(a0); if (lane == 0u) partial_s[0][sg] = s; }
if (NB > 1u) { const float s = simd_sum(a1); if (lane == 0u) partial_s[1][sg] = s; }
if (NB > 2u) { const float s = simd_sum(a2); if (lane == 0u) partial_s[2][sg] = s; }
if (NB > 3u) { const float s = simd_sum(a3); if (lane == 0u) partial_s[3][sg] = s; }
{ const float s = simd_sum(ap); if (lane == 0u) partial_s[4][sg] = s; }
{ const float s = simd_sum(sum_x2); if (lane == 0u) partial_s[5][sg] = s; }
threadgroup_barrier(mem_flags::mem_threadgroup);

float tx = 0.0f;
for (uint s = 0u; s < NB_SG; ++s) tx += partial_s[5][s];
const float inv_x = metal::precise::rsqrt(tx / float(D) + rms_eps);

float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
float m = -INFINITY;
if (NB > 0u) { float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[0][s]; sc0 = t * scale; m = max(m, sc0); }
if (NB > 1u) { float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[1][s]; sc1 = t * scale; m = max(m, sc1); }
if (NB > 2u) { float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[2][s]; sc2 = t * scale; m = max(m, sc2); }
if (NB > 3u) { float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[3][s]; sc3 = t * scale; m = max(m, sc3); }
float scp;
{ float t = 0.0f; for (uint s = 0u; s < NB_SG; ++s) t += partial_s[4][s]; scp = (t * inv_x) * scale; m = max(m, scp); }

float sum = 0.0f;
if (NB > 0u) { sc0 = metal::precise::exp(sc0 - m); sum += sc0; }
if (NB > 1u) { sc1 = metal::precise::exp(sc1 - m); sum += sc1; }
if (NB > 2u) { sc2 = metal::precise::exp(sc2 - m); sum += sc2; }
if (NB > 3u) { sc3 = metal::precise::exp(sc3 - m); sum += sc3; }
scp = metal::precise::exp(scp - m); sum += scp;

if (NB > 0u) sc0 = sc0 / sum;
if (NB > 1u) sc1 = sc1 / sum;
if (NB > 2u) sc2 = sc2 / sum;
if (NB > 3u) sc3 = sc3 / sum;
const float w_part = (scp / sum) * inv_x;

float4 o = float4(0.0f);
if (NB > 0u) o += sc0 * sv0;
if (NB > 1u) o += sc1 * sv1;
if (NB > 2u) o += sc2 * sv2;
if (NB > 3u) o += sc3 * sv3;
o += w_part * rv;

if constexpr (OUT_NORM) {
  const float sum_o2 = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
  const float so = simd_sum(sum_o2);
  if (lane == 0u) partial_o[sg] = so;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float to = 0.0f;
  for (uint s = 0u; s < NB_SG; ++s) to += partial_o[s];
  const float inv_o = metal::precise::rsqrt(to / float(D) + norm_eps);

  const vec<NWT, 4> wraw = *(const device vec<NWT, 4>*)(norm_w + col);
  const float4 wv = float4(float(wraw.x), float(wraw.y), float(wraw.z), float(wraw.w));
  const float4 normed = (o * inv_o) * wv;
  *(device float4*)(out + rbase + col) = normed;

  if constexpr (OUT_HFULL) {
    ik_hfull_epilogue<K_DIM, NUM_SGS>(
        normed,
        reinterpret_cast<const device half*>(su_inv),
        reinterpret_cast<device half*>(x_rot) + rbase,
        c_out + row,
        sg,
        lane,
        tg);
  } else if constexpr (OUT_HALF) {
    *(device half4*)(reinterpret_cast<device half*>(x_rot) + rbase + col) = half4(normed);
  }
} else {
  *(device float4*)(out + rbase + col) = o;
}
