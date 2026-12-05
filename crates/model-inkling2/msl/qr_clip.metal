// qr_clip: written for hivengine. Fuses Q and R scaled L2-clip (with optional full-layer
// tau multiply) into one dispatch: z == 0 clips Q [rows][hq][hd] -> q_out (QOutT: float or half);
// z == 1 clips R [rows][hq][dr] in place.
// Exact same lane-strided simd_sum order as ops::l2_clip -> 100% bit-identical.
#pragma clang fp contract(off)
const uint h = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const bool is_r = threadgroup_position_in_grid.z != 0u;
const uint lane = thread_index_in_simdgroup;

const uint HQ = uint(hq);
const float tv = HAS_TAU ? float(tau[row]) : 1.0f;

if (!is_r) {
  const uint D = uint(hd);
  const size_t base = (size_t(row) * HQ + h) * D;
  const size_t sbase = size_t(h) * D;
  float acc = 0.0f;
  for (uint i = lane; i < D; i += 32u) {
    const float u = float(q[base + i]) * float(q_scale[sbase + i]);
    acc += u * u;
  }
  acc = simd_sum(acc);
  const float n = metal::precise::sqrt(acc);
  const float f = min(qk_clip / (n + 1e-6f), 1.0f);
  for (uint i = lane; i < D; i += 32u) {
    const float u = float(q[base + i]) * float(q_scale[sbase + i]);
    q_out[base + i] = static_cast<QOutT>(HAS_TAU ? (u * f) * tv : (u * f));
  }
} else {
  const uint D = uint(dr);
  const size_t base = (size_t(row) * HQ + h) * D;
  const size_t sbase = size_t(h) * D;
  float acc = 0.0f;
  for (uint i = lane; i < D; i += 32u) {
    const float u = float(r[base + i]) * float(r_scale[sbase + i]);
    acc += u * u;
  }
  acc = simd_sum(acc);
  const float n = metal::precise::sqrt(acc);
  const float f = min(rel_clip / (n + 1e-6f), 1.0f);
  for (uint i = lane; i < D; i += 32u) {
    const float u = float(r[base + i]) * float(r_scale[sbase + i]);
    r[base + i] = HAS_TAU ? (u * f) * tv : (u * f);
  }
}
