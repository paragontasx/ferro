// ops_topk_vocab_merge: written for hivengine. One threadgroup of 256 (8 simdgroups) per row:
// merges stage-1 (pids, pvals, pstats) into the global top-K (ids, vals) and full-vocab online
// partition stats (max_logit, sum_exp_t1, sum_exp_t2) per row.
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint parts = uint(nparts);
const uint all = parts * uint(K);

// With nparts <= 64 and K <= 64, all <= 4096 and nt = 256, so each thread reads at most 16 entries.
constexpr uint L = (uint(K) < 16u) ? uint(K) : 16u;
uint lk[L];
uint li[L];
float lv[L];
for (uint j = 0u; j < L; ++j) {
  lk[j] = 0u;
  li[j] = 0xFFFFFFFFu;
  lv[j] = NAN;
}

for (uint e = tid; e < all; e += nt) {
  const uint idx = pids[size_t(row) * all + e];
  if (idx == 0xFFFFFFFFu) continue;
  const float v = pvals[size_t(row) * all + e];
  uint key = 0u;
  if (!isnan(v)) {
    const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
    key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
  }
  if (li[L - 1u] == 0xFFFFFFFFu || key > lk[L - 1u] || (key == lk[L - 1u] && idx < li[L - 1u])) {
    int j = int(L) - 1;
    while (j > 0 && (li[j - 1] == 0xFFFFFFFFu || key > lk[j - 1] || (key == lk[j - 1] && idx < li[j - 1]))) {
      lk[j] = lk[j - 1];
      li[j] = li[j - 1];
      lv[j] = lv[j - 1];
      --j;
    }
    lk[j] = key;
    li[j] = idx;
    lv[j] = v;
  }
}

// Merge per-part (pm, pl1, pl2) into global row (max_logit, sum_exp_t1, sum_exp_t2).
float tm = -INFINITY;
float tl1 = 0.0f;
float tl2 = 0.0f;
bool has_pos_inf = false;
for (uint p = tid; p < parts; p += nt) {
  const size_t sat = (size_t(row) * parts + p) * 3u;
  const float pm = pstats[sat + 0u];
  const float pl1 = pstats[sat + 1u];
  const float pl2 = pstats[sat + 2u];
  if (pl1 > 0.0f) {
    if (isinf(pm) && pm > 0.0f) {
      has_pos_inf = true;
    } else if (tl1 == 0.0f) {
      tm = pm;
      tl1 = pl1;
      tl2 = pl2;
    } else if (pm > tm) {
      const float e2 = metal::precise::exp((tm - pm) * 0.5f);
      tl1 = tl1 * (e2 * e2) + pl1;
      tl2 = tl2 * e2 + pl2;
      tm = pm;
    } else {
      const float e2 = metal::precise::exp((pm - tm) * 0.5f);
      tl1 += pl1 * (e2 * e2);
      tl2 += pl2 * e2;
    }
  }
}
if (has_pos_inf) {
  tm = INFINITY;
  tl1 = INFINITY;
  tl2 = INFINITY;
}

const float sm = simd_max(tm);
float l1_s = 0.0f;
float l2_s = 0.0f;
if (isinf(sm) && sm > 0.0f) {
  l1_s = (lane == 0u) ? INFINITY : 0.0f;
  l2_s = (lane == 0u) ? INFINITY : 0.0f;
} else if (tl1 > 0.0f) {
  const float e2 = metal::precise::exp((tm - sm) * 0.5f);
  l1_s = tl1 * (e2 * e2);
  l2_s = tl2 * e2;
}
const float sl1 = simd_sum(l1_s);
const float sl2 = simd_sum(l2_s);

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
  float gm = -INFINITY;
  bool pos_inf = false;
  for (uint g = 0u; g < 8u; ++g) {
    if (sg_l1[g] > 0.0f) {
      if (isinf(sg_m[g]) && sg_m[g] > 0.0f) {
        pos_inf = true;
      } else if (sg_m[g] > gm) {
        gm = sg_m[g];
      }
    }
  }
  float gl1 = 0.0f;
  float gl2 = 0.0f;
  if (pos_inf) {
    gm = INFINITY;
    gl1 = INFINITY;
    gl2 = INFINITY;
  } else if (isfinite(gm)) {
    for (uint g = 0u; g < 8u; ++g) {
      if (sg_l1[g] > 0.0f) {
        const float e2 = metal::precise::exp((sg_m[g] - gm) * 0.5f);
        gl1 += sg_l1[g] * (e2 * e2);
        gl2 += sg_l2[g] * e2;
      }
    }
  }
  const size_t sat = size_t(row) * 3u;
  stats[sat + 0u] = gm;
  stats[sat + 1u] = gl1;
  stats[sat + 2u] = gl2;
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
      ids[size_t(row) * uint(K) + rank] = 0xFFFFFFFFu;
      vals[size_t(row) * uint(K) + rank] = NAN;
    }
  } else if (valid && ck == gk && ci == gi) {
    ids[size_t(row) * uint(K) + rank] = gi;
    vals[size_t(row) * uint(K) + rank] = lv[cur];
    cur += 1u;
  }
}
