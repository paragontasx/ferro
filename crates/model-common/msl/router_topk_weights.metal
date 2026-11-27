// router_topk_weights: written for hivengine.
// Fuses topk_small + router_weights into a single 1-simdgroup-per-row launch for E <= 256, TOP <= 16
// using register-only `simd_max/simd_min` top-k extraction (zero TG memory, zero TG barriers,
// exact IEEE-754 order/NaN/-0/tie-break parity and exact weight accumulation order: 0-ULP identical).
#pragma clang fp contract(off)
constexpr uint CNT = uint(E);
constexpr uint PER = (CNT + 31u) / 32u;
const uint row = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const size_t sb = size_t(row) * CNT;
const size_t ib = size_t(row) * uint(TOP);

uint kreg[PER];
uint active = 0u;
#pragma unroll
for (uint j = 0u; j < PER; ++j) {
  const uint idx = lane + j * 32u;
  if (idx < CNT) {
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
    ids[ib + k] = gi;
    total = scores[sb + gi] + total;
  }
}

if (lane == 0u) {
  const float denom = total + eps;
  for (uint k = 0u; k < uint(TOP); ++k) {
    const float s = scores[sb + ids[ib + k]];
    weights[ib + k] = NORM ? (s / denom) * factor : s * factor;
  }
}
