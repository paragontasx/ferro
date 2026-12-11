// ops_topk_vocab_part: written for hivengine. One threadgroup of 256 (8 simdgroups) per
// (stretch of 4096 columns, row) of FP32 or FP16 x [rows][stride]: scans columns 0..n, keeps sorted thread-local top-L
// (L = min(K, 16) since each thread reads at most 4096 / 256 = 16 columns) by (value descending, index ascending,
// -0 == +0, NaN last), reduces across the 8 simdgroups in K double-buffered passes, and computes exact chunk
// partition stats (max_logit, sum_exp_t1, sum_exp_t2) over all finite logits in 0..n.
#pragma clang fp contract(off)
const uint part = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint row_stride = uint(stride);
const uint cnt = uint(n);
const uint parts = uint(nparts);
const uint start = part * 4096u;
const uint stop = min(cnt, start + 4096u);

constexpr uint L = (uint(K) < 16u) ? uint(K) : 16u;
uint lk[L];
uint li[L];
for (uint j = 0u; j < L; ++j) {
  lk[j] = 0u;
  li[j] = 0xFFFFFFFFu;
}

float tv[16];
uint tv_n = 0u;
float tm = -INFINITY;
bool has_pos_inf = false;

for (uint i = start + tid; i < stop; i += 256u) {
  const float v = float(x[size_t(row) * size_t(row_stride) + i]);
  uint key = 0u;
  if (!isnan(v)) {
    const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
    key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
    if (isfinite(v)) {
      tv[tv_n++] = v;
      tm = max(tm, v);
    } else if (v > 0.0f) {
      has_pos_inf = true;
    }
  }
  if (key > lk[L - 1u] || li[L - 1u] == 0xFFFFFFFFu) {
    int j = int(L) - 1;
    while (j > 0 && (key > lk[j - 1] || li[j - 1] == 0xFFFFFFFFu)) {
      lk[j] = lk[j - 1];
      li[j] = li[j - 1];
      --j;
    }
    lk[j] = key;
    li[j] = i;
  }
}

if (has_pos_inf) {
  tm = INFINITY;
}
const float sm = simd_max(tm);
float tl1 = 0.0f;
float tl2 = 0.0f;
if (isinf(sm) && sm > 0.0f) {
  tl1 = (lane == 0u) ? INFINITY : 0.0f;
  tl2 = (lane == 0u) ? INFINITY : 0.0f;
} else if (isfinite(sm)) {
  for (uint t = 0u; t < tv_n; ++t) {
    const float e2 = metal::precise::exp((tv[t] - sm) * 0.5f);
    tl1 += e2 * e2;
    tl2 += e2;
  }
}
const float sl1 = simd_sum(tl1);
const float sl2 = simd_sum(tl2);

threadgroup float sg_m[8];
threadgroup float sg_l1[8];
threadgroup float sg_l2[8];
if (lane == 0u) {
  sg_m[sg] = sm;
  sg_l1[sg] = (isinf(sm) && sm > 0.0f) ? INFINITY : sl1;
  sg_l2[sg] = (isinf(sm) && sm > 0.0f) ? INFINITY : sl2;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
  float pm = -INFINITY;
  bool pos_inf = false;
  for (uint g = 0u; g < 8u; ++g) {
    if (sg_l1[g] > 0.0f) {
      if (isinf(sg_m[g]) && sg_m[g] > 0.0f) {
        pos_inf = true;
      } else if (sg_m[g] > pm) {
        pm = sg_m[g];
      }
    }
  }
  float pl1 = 0.0f;
  float pl2 = 0.0f;
  if (pos_inf) {
    pm = INFINITY;
    pl1 = INFINITY;
    pl2 = INFINITY;
  } else if (isfinite(pm)) {
    for (uint g = 0u; g < 8u; ++g) {
      if (sg_l1[g] > 0.0f) {
        const float e2 = metal::precise::exp((sg_m[g] - pm) * 0.5f);
        pl1 += sg_l1[g] * (e2 * e2);
        pl2 += sg_l2[g] * e2;
      }
    }
  }
  const size_t sat = (size_t(row) * parts + part) * 3u;
  pstats[sat + 0u] = pm;
  pstats[sat + 1u] = pl1;
  pstats[sat + 2u] = pl2;
}

threadgroup uint sg_k[2][8];
threadgroup uint sg_i[2][8];

uint cur = 0u;
for (uint rank = 0u; rank < uint(K); ++rank) {
  const uint buf = rank & 1u;
  const bool valid = cur < L && li[cur] != 0xFFFFFFFFu;
  const uint ck = valid ? lk[cur] : 0u;
  const uint ci = valid ? li[cur] : 0xFFFFFFFFu;
  const uint sk = simd_max(ck);
  const uint si = simd_min(ck == sk ? ci : 0xFFFFFFFFu);
  if (lane == 0u) {
    sg_k[buf][sg] = sk;
    sg_i[buf][sg] = si;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint gk = sg_k[buf][0];
  uint gi = sg_i[buf][0];
  for (uint g = 1u; g < 8u; ++g) {
    if (sg_k[buf][g] > gk || (sg_k[buf][g] == gk && sg_i[buf][g] < gi)) {
      gk = sg_k[buf][g];
      gi = sg_i[buf][g];
    }
  }
  if (gi == 0xFFFFFFFFu) {
    if (tid == 0u) {
      const size_t at = (size_t(row) * parts + part) * uint(K) + rank;
      ids[at] = 0xFFFFFFFFu;
      vals[at] = NAN;
    }
  } else if (valid && ck == gk && ci == gi) {
    const size_t at = (size_t(row) * parts + part) * uint(K) + rank;
    ids[at] = gi;
    vals[at] = float(x[size_t(row) * size_t(row_stride) + gi]);
    cur += 1u;
  }
}
