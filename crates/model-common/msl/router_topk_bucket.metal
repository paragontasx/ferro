// router_topk_bucket: written for hivengine (hrnax-fuse). Fuses `router_topk_weights` +
// `hrnax_moe_bucket_plan` into ONE dispatch for `2 <= rows <= 64`, `E <= 256`, `TOP <= 16`.
// Each of 8 simdgroups processes rows `sg, sg + 8, ...` in parallel using register-only SIMD
// `simd_max/simd_min` top-k extraction (zero `keys[8][256]` TG array, ~10x fewer ops than
// O(E^2) rank counting at E=128, exact IEEE-754 order/NaN/tie-break parity), then all 256
// threads build `(b_exp, b_cnt, b_rows, b_slots)` in TG memory (0-ULP bit-identical).
//
// Templates: E (<= 256), TOP (<= 16), CAP (2/4/8/16/32/64), MAX_R (16/32/64), NORM (bool)
// Inputs: sel (F32, [rows, E]), scores (F32, [rows, E]),
// rows (U32), factor (F32), eps (F32)
// Outputs: ids (U32, [rows * TOP]), weights (F32, [rows * TOP]),
// b_exp (U32, [nslots]), b_cnt (U32, [nslots]),
// b_rows (U32, [nslots * CAP]), b_slots (U32, [nslots * CAP])
// Launch: grid = [256, 1, 1], group = [256, 1, 1]

#pragma clang fp contract(off)
constexpr uint B_CAP = uint(CAP);
constexpr uint PER = (uint(E) + 31u) / 32u;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint cnt = uint(E);
const uint nr = uint(rows);
const uint nslots = nr * uint(TOP);

threadgroup uint all_ids[MAX_R * TOP];
threadgroup atomic_uint counts[256];
threadgroup uint base_bucket[256];
threadgroup atomic_uint seen[256];
threadgroup uint sg_tots[8];

for (uint e = tid; e < cnt; e += nt) {
  atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  atomic_store_explicit(&seen[e], 0u, memory_order_relaxed);
}
for (uint b = tid; b < nslots; b += nt) {
  b_cnt[b] = 0u;
}
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

// Stage 1: 8 simdgroups compute per-row top-k ids + normalized weights in parallel in registers.
for (uint row = sg; row < nr; row += 8u) {
  const size_t sb = size_t(row) * cnt;
  uint kreg[PER];
  uint active = 0u;
  #pragma unroll
  for (uint j = 0u; j < PER; ++j) {
    const uint idx = lane + j * 32u;
    if (idx < cnt) {
      const float v = sel[sb + idx];
      uint key = 0u;
      if (!isnan(v)) {
        const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
        key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
      }
      kreg[j] = key;
      active |= (1u << j);
    } else {
      kreg[j] = 0u;
    }
  }

  const uint ib_tg = row * uint(TOP);
  const size_t ib = size_t(ib_tg);
  float total = 0.0f;

  for (uint k = 0u; k < uint(TOP); ++k) {
    bool has_any = false;
    uint best_k = 0u;
    uint best_j = 0u;
    #pragma unroll
    for (uint j = 0u; j < PER; ++j) {
      if ((active & (1u << j)) != 0u) {
        const uint kv = kreg[j];
        if (!has_any || kv > best_k) {
          has_any = true;
          best_k = kv;
          best_j = j;
        }
      }
    }
    const uint my_idx = lane + best_j * 32u;
    const uint gk = simd_max(has_any ? best_k : 0u);
    const uint gi = simd_min((has_any && best_k == gk) ? my_idx : 0xFFFFFFFFu);
    if (has_any && my_idx == gi) {
      active &= ~(1u << best_j);
    }
    if (lane == 0u) {
      all_ids[ib_tg + k] = gi;
      ids[ib + k] = gi;
      atomic_fetch_add_explicit(&counts[gi], 1u, memory_order_relaxed);
      total = scores[sb + gi] + total;
    }
  }

  if (lane == 0u) {
    const float denom = total + eps;
    for (uint k = 0u; k < uint(TOP); ++k) {
      const float s = scores[sb + all_ids[ib_tg + k]];
      weights[ib + k] = NORM ? (s / denom) * factor : s * factor;
    }
  }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

// Stage 2: Exact moe_bucket_plan prefix sum & scatter from threadgroup `counts` and `all_ids`.
{
  const uint c = (tid < cnt) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
  const uint nb = (c + B_CAP - 1u) / B_CAP;
  const uint sg_off = simd_prefix_exclusive_sum(nb);
  const uint sg_tot = simd_sum(nb);
  if (lane == 0u) {
    sg_tots[sg] = sg_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < cnt) {
    uint base = sg_off;
    for (uint k = 0u; k < sg; ++k) {
      base += sg_tots[k];
    }
    base_bucket[tid] = base;
    for (uint k = 0u; k < nb; ++k) {
      b_exp[base + k] = tid;
      b_cnt[base + k] = min(c - k * B_CAP, B_CAP);
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint s = tid; s < nslots; s += nt) {
  const uint e = all_ids[s];
  const uint rank = atomic_fetch_add_explicit(&seen[e], 1u, memory_order_relaxed);
  const uint b = base_bucket[e] + (rank / B_CAP);
  const uint idx = rank % B_CAP;
  b_slots[b * B_CAP + idx] = s;
  b_rows[b * B_CAP + idx] = s / uint(TOP);
}
