// depth_rms_norm: written for hivengine. Fused high-occupancy (512 threads/TG, float4)
// depth attention with optional inline unweighted RMS of `part` (`IN_RMS`), optional boundary stack write
// (`WRITE_STACK`), optional fused weighted RMS output norm (`OUT_NORM`, writing `[nq][rows][D]` matching `norm_split`),
// and optional 3+1 message split (`SPLIT_MSG`, writing `qi < 3` to `out` `[rows][3][D]` and `qi == 3` to `out2`
// `[rows][D]` for ALL row counts >= 1). Every (row, qi) is independent -> 100% bit-exact row invariance.
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint qi = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const uint D = uint(d);
const uint D4 = D >> 2u;
const uint NB = uint(nb);
const uint R = uint(rows);
const uint NQ = uint(nq);
const uint NW_U = uint(nw);

threadgroup float partial_s[6][16];
threadgroup float partial_o[16];
float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
float sum_x2 = 0.0f;

const size_t qbase = size_t(qi) * D;
const size_t pbase = size_t(row) * D;

// Pass 1: dot stack[0..NB] and part with q[qi]; when IN_RMS, also accumulate part^2 in the same pass.
for (uint i4 = tid; i4 < D4; i4 += 512u) {
  const uint off = i4 * 4u;
  const float4 qv = *(const device float4*)(q + qbase + off);
  for (uint b = 0u; b < NB; ++b) {
    const float4 sv = *(const device float4*)(stack + (size_t(b) * R + row) * D + off);
    acc[b] += sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w;
  }
  const float4 pv = *(const device float4*)(part + pbase + off);
  acc[NB] += pv.x * qv.x + pv.y * qv.y + pv.z * qv.z + pv.w * qv.w;
  if (IN_RMS) {
    sum_x2 += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
  }
}

for (uint b = 0u; b <= NB; ++b) {
  const float s = simd_sum(acc[b]);
  if (lane == 0u) partial_s[b][sg] = s;
}
if (IN_RMS) {
  const float s = simd_sum(sum_x2);
  if (lane == 0u) partial_s[5][sg] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float inv_x = 1.0f;
if (IN_RMS) {
  float tx = 0.0f;
  for (uint s = 0u; s < 16u; ++s) tx += partial_s[5][s];
  inv_x = metal::precise::rsqrt(tx / float(D) + rms_eps);
}

float sc[5];
float m = -INFINITY;
for (uint b = 0u; b <= NB; ++b) {
  float t = 0.0f;
  for (uint s = 0u; s < 16u; ++s) t += partial_s[b][s];
  if (IN_RMS && b == NB) t *= inv_x;
  sc[b] = t * scale;
  m = max(m, sc[b]);
}
float sum = 0.0f;
for (uint b = 0u; b <= NB; ++b) {
  sc[b] = metal::precise::exp(sc[b] - m);
  sum += sc[b];
}
for (uint b = 0u; b <= NB; ++b) sc[b] = sc[b] / sum;
const float w_part = IN_RMS ? (sc[NB] * inv_x) : sc[NB];

// Pass 2: combine in row order, optionally write boundary stack[nb], and optionally apply weighted output RMS norm.
if (OUT_NORM) {
  float4 o_reg[4];
  float sum_o2 = 0.0f;
  uint slot_i = 0u;
  for (uint i4 = tid; i4 < D4; i4 += 512u) {
    const uint off = i4 * 4u;
    float4 o = float4(0.0f);
    for (uint b = 0u; b < NB; ++b) {
      o += sc[b] * (*(const device float4*)(stack + (size_t(b) * R + row) * D + off));
    }
    const float4 pv = *(const device float4*)(part + pbase + off);
    if (WRITE_STACK && qi == 0u) {
      *(device float4*)(stack_dst + pbase + off) = pv * inv_x;
    }
    o += w_part * pv;
    o_reg[slot_i++] = o;
    sum_o2 += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
  }
  const float so = simd_sum(sum_o2);
  if (lane == 0u) partial_o[sg] = so;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float to = 0.0f;
  for (uint s = 0u; s < 16u; ++s) to += partial_o[s];
  const float inv_o = metal::precise::rsqrt(to / float(D) + norm_eps);
  const uint ws = NW_U == 1u ? 0u : qi;
  const size_t wbase = size_t(ws) * D;
  const size_t obase = (size_t(qi) * R + row) * D;
  slot_i = 0u;
  for (uint i4 = tid; i4 < D4; i4 += 512u) {
    const uint off = i4 * 4u;
    const vec<NWT, 4> wraw = *(const device vec<NWT, 4>*)(norm_w + wbase + off);
    const float4 wv = float4(float(wraw.x), float(wraw.y), float(wraw.z), float(wraw.w));
    const float4 o = (o_reg[slot_i++] * inv_o) * wv;
    *(device float4*)(out + obase + off) = o;
  }
} else {
  for (uint i4 = tid; i4 < D4; i4 += 512u) {
    const uint off = i4 * 4u;
    float4 o = float4(0.0f);
    for (uint b = 0u; b < NB; ++b) {
      o += sc[b] * (*(const device float4*)(stack + (size_t(b) * R + row) * D + off));
    }
    const float4 pv = *(const device float4*)(part + pbase + off);
    if (WRITE_STACK && qi == 0u) {
      *(device float4*)(stack_dst + pbase + off) = pv * inv_x;
    }
    o += w_part * pv;
    if (SPLIT_MSG && qi == 3u) {
      *(device float4*)(out2 + pbase + off) = o;
    } else if (SPLIT_MSG) {
      *(device float4*)(out + (size_t(row) * 3u + qi) * D + off) = o;
    } else {
      *(device float4*)(out + (size_t(row) * NQ + qi) * D + off) = o;
    }
  }
}
