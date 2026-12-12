// argmax: written for hivengine. SIMD-tree total-order argmax: largest FP32 value, lowest index
// on ties (-0 equal to +0), NaN ignored (all-NaN gives index 0).
// Supports 3 modes via preprocessor guard:
//   default             : 1 TG per row, SIMD + SG tree reduction (256 B TG SRAM, zero serial loops)
//   OPS_ARGMAX_PART     : Stage 1 parallel partition argmax over [rows, n] -> part_k/part_i [rows, nparts]
//   OPS_ARGMAX_MERGE    : Stage 2 merge over [rows, nparts] -> out [rows]

#if defined(OPS_ARGMAX_PART)
const uint part = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint num_sgs = (nt + 31u) / 32u;

const uint cnt = uint(n);
const uint np = uint(nparts);
const uint chunk = (cnt + np - 1u) / np;
const uint start = part * chunk;
const uint end = min(start + chunk, cnt);

uint best_k = 0u, best_i = 0xFFFFFFFFu;
const size_t row_off = size_t(row) * size_t(cnt);
for (uint i = start + tid; i < end; i += nt) {
  const float v = x[row_off + i];
  if (isnan(v)) continue;
  const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
  const uint key = ((b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u));
  if (best_i == 0xFFFFFFFFu || key > best_k) { best_k = key; best_i = i; }
}

#pragma unroll
for (ushort d = 16u; d > 0u; d >>= 1u) {
  const uint ok = simd_shuffle_xor(best_k, d);
  const uint oi = simd_shuffle_xor(best_i, d);
  if (oi != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || ok > best_k || (ok == best_k && oi < best_i))) {
    best_k = ok;
    best_i = oi;
  }
}

threadgroup uint sk[32];
threadgroup uint si[32];
if (lane == 0u) {
  sk[sg] = best_k;
  si[sg] = best_i;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  best_k = (lane < num_sgs) ? sk[lane] : 0u;
  best_i = (lane < num_sgs) ? si[lane] : 0xFFFFFFFFu;
  #pragma unroll
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const uint ok = simd_shuffle_xor(best_k, d);
    const uint oi = simd_shuffle_xor(best_i, d);
    if (oi != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || ok > best_k || (ok == best_k && oi < best_i))) {
      best_k = ok;
      best_i = oi;
    }
  }
  if (lane == 0u) {
    const size_t p_off = size_t(row) * size_t(np) + size_t(part);
    part_k[p_off] = best_k;
    part_i[p_off] = best_i;
  }
}

#elif defined(OPS_ARGMAX_MERGE)
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint num_sgs = (nt + 31u) / 32u;

const uint np = uint(nparts);
const size_t base = size_t(row) * size_t(np);
uint best_k = 0u, best_i = 0xFFFFFFFFu;
for (uint p = tid; p < np; p += nt) {
  const uint pk = part_k[base + p];
  const uint pi = part_i[base + p];
  if (pi != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || pk > best_k || (pk == best_k && pi < best_i))) {
    best_k = pk;
    best_i = pi;
  }
}

#pragma unroll
for (ushort d = 16u; d > 0u; d >>= 1u) {
  const uint ok = simd_shuffle_xor(best_k, d);
  const uint oi = simd_shuffle_xor(best_i, d);
  if (oi != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || ok > best_k || (ok == best_k && oi < best_i))) {
    best_k = ok;
    best_i = oi;
  }
}

threadgroup uint sk[32];
threadgroup uint si[32];
if (lane == 0u) {
  sk[sg] = best_k;
  si[sg] = best_i;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  best_k = (lane < num_sgs) ? sk[lane] : 0u;
  best_i = (lane < num_sgs) ? si[lane] : 0xFFFFFFFFu;
  #pragma unroll
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const uint ok = simd_shuffle_xor(best_k, d);
    const uint oi = simd_shuffle_xor(best_i, d);
    if (oi != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || ok > best_k || (ok == best_k && oi < best_i))) {
      best_k = ok;
      best_i = oi;
    }
  }
  if (lane == 0u) {
    out[row] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;
  }
}

#else
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint nt = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint num_sgs = (nt + 31u) / 32u;

const uint cnt = uint(n);
uint best_k = 0u, best_i = 0xFFFFFFFFu;
const size_t row_off = size_t(row) * size_t(cnt);
for (uint i = tid; i < cnt; i += nt) {
  const float v = x[row_off + i];
  if (isnan(v)) continue;
  const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
  const uint key = ((b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u));
  if (best_i == 0xFFFFFFFFu || key > best_k) { best_k = key; best_i = i; }
}

#pragma unroll
for (ushort d = 16u; d > 0u; d >>= 1u) {
  const uint ok = simd_shuffle_xor(best_k, d);
  const uint oi = simd_shuffle_xor(best_i, d);
  if (oi != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || ok > best_k || (ok == best_k && oi < best_i))) {
    best_k = ok;
    best_i = oi;
  }
}

threadgroup uint sk[32];
threadgroup uint si[32];
if (lane == 0u) {
  sk[sg] = best_k;
  si[sg] = best_i;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  best_k = (lane < num_sgs) ? sk[lane] : 0u;
  best_i = (lane < num_sgs) ? si[lane] : 0xFFFFFFFFu;
  #pragma unroll
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const uint ok = simd_shuffle_xor(best_k, d);
    const uint oi = simd_shuffle_xor(best_i, d);
    if (oi != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || ok > best_k || (ok == best_k && oi < best_i))) {
      best_k = ok;
      best_i = oi;
    }
  }
  if (lane == 0u) {
    out[row] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;
  }
}
#endif
