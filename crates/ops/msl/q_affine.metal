// q_affine: written from scratch for hivengine (Ferro).
// MLX-compatible unsigned affine quantized ops supporting bits in {3, 4, 6, 8} and
// group_size in {32, 64, 128} (GROUP_SHIFT in {5, 6, 7}).
//
// Format:
// - weight: packed little-endian u32 words
//   * BITS == 3: 32 values per 3 u32 words (96-bit little-endian stream; 8 values per 24 bits),
//                packed_k = (K / 32) * 3
//   * BITS == 4: 8 values per u32, packed_k = K / 8
//   * BITS == 6: 32 values per 6 u32 words (192-bit little-endian stream; 4 values per 24 bits),
//                packed_k = (K / 32) * 6
//   * BITS == 8: 4 values per u32, packed_k = K / 4
// - scales & biases: [..., N, K / G] of BF16 or F32 (same dtype for both)
// - Dequantized value: w = float(q) * float(scale) + float(bias) in FP32.
#pragma clang fp contract(off)

#if defined(Q_AFFINE_EMBED)
// Quantized embedding lookup: out[m, d] = OutT(w[ids[m], d]).
// - BITS == 3: one thread processes one 24-bit chunk (8 contiguous dims).
// - BITS == 4: one thread processes one packed u32 word (8 contiguous dims).
// - BITS == 6: one thread processes one 24-bit chunk (4 contiguous dims).
// - BITS == 8: one thread processes one packed u32 word (4 contiguous dims).
// Out-of-range ids (id >= vocab) write zeros.
const uint c = thread_position_in_grid.x;
const uint m = thread_position_in_grid.y;
const uint d = uint(dim);
const uint chunks = (BITS == 3 || BITS == 4) ? (d >> 3u) : (d >> 2u);
if (c >= chunks || m >= uint(rows)) return;

const uint id = ids[m];
const uint groups = d >> uint(GROUP_SHIFT);

if (BITS == 3) {
  const size_t ob = size_t(m) * size_t(d) + size_t(c) * 8u;
  if (id >= uint(vocab)) {
    for (uint i = 0u; i < 8u; ++i) {
      out[ob + i] = static_cast<OutT>(0.0f);
    }
    return;
  }
  const uint words = (d >> 5u) * 3u;
  const uint g = c >> (uint(GROUP_SHIFT) - 3u);
  const size_t base = size_t(id) * size_t(words) + size_t(c >> 2u) * 3u;
  const uint rem = c & 3u;
  uint32_t bits24;
  if (rem == 0u) {
    bits24 = weight[base];
  } else if (rem == 1u) {
    bits24 = (weight[base] >> 24u) | (weight[base + 1u] << 8u);
  } else if (rem == 2u) {
    bits24 = (weight[base + 1u] >> 16u) | (weight[base + 2u] << 16u);
  } else {
    bits24 = weight[base + 2u] >> 8u;
  }
  const float sc = float(scales[size_t(id) * size_t(groups) + size_t(g)]);
  const float bi = float(biases[size_t(id) * size_t(groups) + size_t(g)]);
  out[ob + 0u] = static_cast<OutT>(float(bits24 & 0x7u) * sc + bi);
  out[ob + 1u] = static_cast<OutT>(float((bits24 >> 3u) & 0x7u) * sc + bi);
  out[ob + 2u] = static_cast<OutT>(float((bits24 >> 6u) & 0x7u) * sc + bi);
  out[ob + 3u] = static_cast<OutT>(float((bits24 >> 9u) & 0x7u) * sc + bi);
  out[ob + 4u] = static_cast<OutT>(float((bits24 >> 12u) & 0x7u) * sc + bi);
  out[ob + 5u] = static_cast<OutT>(float((bits24 >> 15u) & 0x7u) * sc + bi);
  out[ob + 6u] = static_cast<OutT>(float((bits24 >> 18u) & 0x7u) * sc + bi);
  out[ob + 7u] = static_cast<OutT>(float((bits24 >> 21u) & 0x7u) * sc + bi);
} else if (BITS == 4) {
  const size_t ob = size_t(m) * size_t(d) + size_t(c) * 8u;
  if (id >= uint(vocab)) {
    for (uint i = 0u; i < 8u; ++i) {
      out[ob + i] = static_cast<OutT>(0.0f);
    }
    return;
  }
  const uint words = d >> 3u;
  const uint g = c >> (uint(GROUP_SHIFT) - 3u);
  const uint32_t packed = weight[size_t(id) * size_t(words) + size_t(c)];
  const float sc = float(scales[size_t(id) * size_t(groups) + size_t(g)]);
  const float bi = float(biases[size_t(id) * size_t(groups) + size_t(g)]);
  out[ob + 0u] = static_cast<OutT>(float(packed & 0xFu) * sc + bi);
  out[ob + 1u] = static_cast<OutT>(float((packed >> 4u) & 0xFu) * sc + bi);
  out[ob + 2u] = static_cast<OutT>(float((packed >> 8u) & 0xFu) * sc + bi);
  out[ob + 3u] = static_cast<OutT>(float((packed >> 12u) & 0xFu) * sc + bi);
  out[ob + 4u] = static_cast<OutT>(float((packed >> 16u) & 0xFu) * sc + bi);
  out[ob + 5u] = static_cast<OutT>(float((packed >> 20u) & 0xFu) * sc + bi);
  out[ob + 6u] = static_cast<OutT>(float((packed >> 24u) & 0xFu) * sc + bi);
  out[ob + 7u] = static_cast<OutT>(float((packed >> 28u) & 0xFu) * sc + bi);
} else if (BITS == 6) {
  const size_t ob = size_t(m) * size_t(d) + size_t(c) * 4u;
  if (id >= uint(vocab)) {
    out[ob + 0u] = static_cast<OutT>(0.0f);
    out[ob + 1u] = static_cast<OutT>(0.0f);
    out[ob + 2u] = static_cast<OutT>(0.0f);
    out[ob + 3u] = static_cast<OutT>(0.0f);
    return;
  }
  const uint words = (d >> 5u) * 6u;
  const uint g = c >> (uint(GROUP_SHIFT) - 2u);
  const size_t base = size_t(id) * size_t(words) + size_t(c >> 2u) * 3u;
  const uint rem = c & 3u;
  uint32_t bits24;
  if (rem == 0u) {
    bits24 = weight[base];
  } else if (rem == 1u) {
    bits24 = (weight[base] >> 24u) | (weight[base + 1u] << 8u);
  } else if (rem == 2u) {
    bits24 = (weight[base + 1u] >> 16u) | (weight[base + 2u] << 16u);
  } else {
    bits24 = weight[base + 2u] >> 8u;
  }
  const float sc = float(scales[size_t(id) * size_t(groups) + size_t(g)]);
  const float bi = float(biases[size_t(id) * size_t(groups) + size_t(g)]);
  out[ob + 0u] = static_cast<OutT>(float(bits24 & 0x3Fu) * sc + bi);
  out[ob + 1u] = static_cast<OutT>(float((bits24 >> 6u) & 0x3Fu) * sc + bi);
  out[ob + 2u] = static_cast<OutT>(float((bits24 >> 12u) & 0x3Fu) * sc + bi);
  out[ob + 3u] = static_cast<OutT>(float((bits24 >> 18u) & 0x3Fu) * sc + bi);
} else {
  const size_t ob = size_t(m) * size_t(d) + size_t(c) * 4u;
  if (id >= uint(vocab)) {
    out[ob + 0u] = static_cast<OutT>(0.0f);
    out[ob + 1u] = static_cast<OutT>(0.0f);
    out[ob + 2u] = static_cast<OutT>(0.0f);
    out[ob + 3u] = static_cast<OutT>(0.0f);
    return;
  }
  const uint words = d >> 2u;
  const uint g = c >> (uint(GROUP_SHIFT) - 2u);
  const uint32_t packed = weight[size_t(id) * size_t(words) + size_t(c)];
  const float sc = float(scales[size_t(id) * size_t(groups) + size_t(g)]);
  const float bi = float(biases[size_t(id) * size_t(groups) + size_t(g)]);
  out[ob + 0u] = static_cast<OutT>(float(packed & 0xFFu) * sc + bi);
  out[ob + 1u] = static_cast<OutT>(float((packed >> 8u) & 0xFFu) * sc + bi);
  out[ob + 2u] = static_cast<OutT>(float((packed >> 16u) & 0xFFu) * sc + bi);
  out[ob + 3u] = static_cast<OutT>(float((packed >> 24u) & 0xFFu) * sc + bi);
}

#elif defined(Q_AFFINE_MOE)
// Batched routed MoE quantized linear (switch_mlp gather-GEMV/GEMM):
// y[m, slot, n] = OutT(sum_k x_in * w[expert_ids[m, slot], n, k]) in FP32.
// - SLOTTED == false: x is [rows, in_features] (shared per token across top_k slots).
// - SLOTTED == true:  x is [rows, top_k, in_features] (per (token, slot)).
// - Out-of-range expert_id (>= num_experts) writes zeros.
// One simdgroup owns one (m, slot) pair and TO output features, guaranteeing exact 0-ULP
// row invariance across M and identical arithmetic to dense linear_q_affine.
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x / 32u) * uint(TO);
const uint slot = thread_position_in_grid.y;
const uint m = thread_position_in_grid.z;
const uint ne = uint(num_experts);
const uint nr = uint(rows);
const uint tk = uint(top_k);
const uint nf = uint(out_features);
const uint kf = uint(in_features);
if (o0 >= nf || slot >= tk || m >= nr) return;

const size_t slot_idx = size_t(m) * size_t(tk) + size_t(slot);
const uint eid = expert_ids[slot_idx];
const size_t yb = slot_idx * size_t(nf);
if (eid >= ne) {
  if (lane < uint(TO) && o0 + lane < nf) {
    y[yb + size_t(o0 + lane)] = static_cast<OutT>(0.0f);
  }
  return;
}

const uint words = (BITS == 3) ? ((kf >> 5u) * 3u) : ((BITS == 4) ? (kf >> 3u) : ((BITS == 6) ? ((kf >> 5u) * 6u) : (kf >> 2u)));
const uint groups = kf >> uint(GROUP_SHIFT);
const size_t e_w = size_t(eid) * size_t(nf) * size_t(words);
const size_t e_s = size_t(eid) * size_t(nf) * size_t(groups);
size_t wb[TO];
size_t sb[TO];
for (uint t = 0u; t < uint(TO); ++t) {
  const size_t oi = size_t(min(o0 + t, nf - 1u));
  wb[t] = e_w + oi * size_t(words);
  sb[t] = e_s + oi * size_t(groups);
}
const size_t xb = SLOTTED ? (slot_idx * size_t(kf)) : (size_t(m) * size_t(kf));

float acc[TO];
for (uint t = 0u; t < uint(TO); ++t) acc[t] = 0.0f;

if (BITS == 3) {
  const uint chunks = kf >> 3u;
  const uint rem = lane & 3u;
  for (uint c = lane; c < chunks; c += 32u) {
    const uint g = c >> (uint(GROUP_SHIFT) - 3u);
    const size_t w_off = size_t(c >> 2u) * 3u;
    const size_t k0 = size_t(c) * 8u;
    const float x0 = float(x[xb + k0 + 0u]);
    const float x1 = float(x[xb + k0 + 1u]);
    const float x2 = float(x[xb + k0 + 2u]);
    const float x3 = float(x[xb + k0 + 3u]);
    const float x4 = float(x[xb + k0 + 4u]);
    const float x5 = float(x[xb + k0 + 5u]);
    const float x6 = float(x[xb + k0 + 6u]);
    const float x7 = float(x[xb + k0 + 7u]);
    for (uint t = 0u; t < uint(TO); ++t) {
      const size_t base = wb[t] + w_off;
      uint32_t bits24;
      if (rem == 0u) {
        bits24 = weight[base];
      } else if (rem == 1u) {
        bits24 = (weight[base] >> 24u) | (weight[base + 1u] << 8u);
      } else if (rem == 2u) {
        bits24 = (weight[base + 1u] >> 16u) | (weight[base + 2u] << 16u);
      } else {
        bits24 = weight[base + 2u] >> 8u;
      }
      const float sc = float(scales[sb[t] + size_t(g)]);
      const float bi = float(biases[sb[t] + size_t(g)]);
      acc[t] += (float(bits24 & 0x7u) * sc + bi) * x0;
      acc[t] += (float((bits24 >> 3u) & 0x7u) * sc + bi) * x1;
      acc[t] += (float((bits24 >> 6u) & 0x7u) * sc + bi) * x2;
      acc[t] += (float((bits24 >> 9u) & 0x7u) * sc + bi) * x3;
      acc[t] += (float((bits24 >> 12u) & 0x7u) * sc + bi) * x4;
      acc[t] += (float((bits24 >> 15u) & 0x7u) * sc + bi) * x5;
      acc[t] += (float((bits24 >> 18u) & 0x7u) * sc + bi) * x6;
      acc[t] += (float((bits24 >> 21u) & 0x7u) * sc + bi) * x7;
    }
  }
} else if (BITS == 4) {
  for (uint w_idx = lane; w_idx < words; w_idx += 32u) {
    const uint g = w_idx >> (uint(GROUP_SHIFT) - 3u);
    const size_t k0 = size_t(w_idx) * 8u;
    const float x0 = float(x[xb + k0 + 0u]);
    const float x1 = float(x[xb + k0 + 1u]);
    const float x2 = float(x[xb + k0 + 2u]);
    const float x3 = float(x[xb + k0 + 3u]);
    const float x4 = float(x[xb + k0 + 4u]);
    const float x5 = float(x[xb + k0 + 5u]);
    const float x6 = float(x[xb + k0 + 6u]);
    const float x7 = float(x[xb + k0 + 7u]);
    for (uint t = 0u; t < uint(TO); ++t) {
      const uint32_t packed = weight[wb[t] + size_t(w_idx)];
      const float sc = float(scales[sb[t] + size_t(g)]);
      const float bi = float(biases[sb[t] + size_t(g)]);
      acc[t] += (float(packed & 0xFu) * sc + bi) * x0;
      acc[t] += (float((packed >> 4u) & 0xFu) * sc + bi) * x1;
      acc[t] += (float((packed >> 8u) & 0xFu) * sc + bi) * x2;
      acc[t] += (float((packed >> 12u) & 0xFu) * sc + bi) * x3;
      acc[t] += (float((packed >> 16u) & 0xFu) * sc + bi) * x4;
      acc[t] += (float((packed >> 20u) & 0xFu) * sc + bi) * x5;
      acc[t] += (float((packed >> 24u) & 0xFu) * sc + bi) * x6;
      acc[t] += (float((packed >> 28u) & 0xFu) * sc + bi) * x7;
    }
  }
} else if (BITS == 6) {
  const uint chunks = kf >> 2u;
  const uint rem = lane & 3u;
  for (uint c = lane; c < chunks; c += 32u) {
    const uint g = c >> (uint(GROUP_SHIFT) - 2u);
    const size_t w_off = size_t(c >> 2u) * 3u;
    const size_t k0 = size_t(c) * 4u;
    const float x0 = float(x[xb + k0 + 0u]);
    const float x1 = float(x[xb + k0 + 1u]);
    const float x2 = float(x[xb + k0 + 2u]);
    const float x3 = float(x[xb + k0 + 3u]);
    for (uint t = 0u; t < uint(TO); ++t) {
      const size_t base = wb[t] + w_off;
      uint32_t bits24;
      if (rem == 0u) {
        bits24 = weight[base];
      } else if (rem == 1u) {
        bits24 = (weight[base] >> 24u) | (weight[base + 1u] << 8u);
      } else if (rem == 2u) {
        bits24 = (weight[base + 1u] >> 16u) | (weight[base + 2u] << 16u);
      } else {
        bits24 = weight[base + 2u] >> 8u;
      }
      const float sc = float(scales[sb[t] + size_t(g)]);
      const float bi = float(biases[sb[t] + size_t(g)]);
      acc[t] += (float(bits24 & 0x3Fu) * sc + bi) * x0;
      acc[t] += (float((bits24 >> 6u) & 0x3Fu) * sc + bi) * x1;
      acc[t] += (float((bits24 >> 12u) & 0x3Fu) * sc + bi) * x2;
      acc[t] += (float((bits24 >> 18u) & 0x3Fu) * sc + bi) * x3;
    }
  }
} else {
  for (uint w_idx = lane; w_idx < words; w_idx += 32u) {
    const uint g = w_idx >> (uint(GROUP_SHIFT) - 2u);
    const size_t k0 = size_t(w_idx) * 4u;
    const float x0 = float(x[xb + k0 + 0u]);
    const float x1 = float(x[xb + k0 + 1u]);
    const float x2 = float(x[xb + k0 + 2u]);
    const float x3 = float(x[xb + k0 + 3u]);
    for (uint t = 0u; t < uint(TO); ++t) {
      const uint32_t packed = weight[wb[t] + size_t(w_idx)];
      const float sc = float(scales[sb[t] + size_t(g)]);
      const float bi = float(biases[sb[t] + size_t(g)]);
      acc[t] += (float(packed & 0xFFu) * sc + bi) * x0;
      acc[t] += (float((packed >> 8u) & 0xFFu) * sc + bi) * x1;
      acc[t] += (float((packed >> 16u) & 0xFFu) * sc + bi) * x2;
      acc[t] += (float((packed >> 24u) & 0xFFu) * sc + bi) * x3;
    }
  }
}

for (uint t = 0u; t < uint(TO); ++t) {
  const float s = simd_sum(acc[t]);
  if (lane == t && o0 + t < nf) {
    y[yb + size_t(o0 + t)] = static_cast<OutT>(s);
  }
}

#else
// Quantized affine linear: y[m, n] = OutT(sum_k x[m, k] * w[n, k]) in FP32.
// One simdgroup owns a TR x TO tile of outputs. Each lane accumulates its strided chunks
// in ascending order, then reduces via simd_sum so each row's bytes are bitwise-identical
// regardless of M and tile shape (0-ULP row invariance).
const uint lane = thread_index_in_simdgroup;
const uint o0 = (thread_position_in_grid.x / 32u) * uint(TO);
const uint r0 = thread_position_in_grid.y * uint(TR);
const uint nr = uint(rows);
const uint nf = uint(out_features);
const uint kf = uint(in_features);
if (o0 >= nf || r0 >= nr) return;

const uint words = (BITS == 3) ? ((kf >> 5u) * 3u) : ((BITS == 4) ? (kf >> 3u) : ((BITS == 6) ? ((kf >> 5u) * 6u) : (kf >> 2u)));
const uint groups = kf >> uint(GROUP_SHIFT);
size_t wb[TO];
size_t sb[TO];
for (uint t = 0u; t < uint(TO); ++t) {
  const size_t oi = size_t(min(o0 + t, nf - 1u));
  wb[t] = oi * size_t(words);
  sb[t] = oi * size_t(groups);
}
size_t xb[TR];
for (uint r = 0u; r < uint(TR); ++r) {
  xb[r] = size_t(min(r0 + r, nr - 1u)) * size_t(kf);
}
float acc[TR][TO];
for (uint r = 0u; r < uint(TR); ++r) {
  for (uint t = 0u; t < uint(TO); ++t) acc[r][t] = 0.0f;
}

if (BITS == 3) {
  const uint chunks = kf >> 3u;
  const uint rem = lane & 3u;
  for (uint c = lane; c < chunks; c += 32u) {
    const uint g = c >> (uint(GROUP_SHIFT) - 3u);
    const size_t w_off = size_t(c >> 2u) * 3u;
    uint32_t b24[TO];
    float sc[TO];
    float bi[TO];
    for (uint t = 0u; t < uint(TO); ++t) {
      const size_t base = wb[t] + w_off;
      if (rem == 0u) {
        b24[t] = weight[base];
      } else if (rem == 1u) {
        b24[t] = (weight[base] >> 24u) | (weight[base + 1u] << 8u);
      } else if (rem == 2u) {
        b24[t] = (weight[base + 1u] >> 16u) | (weight[base + 2u] << 16u);
      } else {
        b24[t] = weight[base + 2u] >> 8u;
      }
      sc[t] = float(scales[sb[t] + size_t(g)]);
      bi[t] = float(biases[sb[t] + size_t(g)]);
    }
    const size_t k0 = size_t(c) * 8u;
    float wv[TO][4];
    for (uint t = 0u; t < uint(TO); ++t) {
      const uint32_t bits24 = b24[t];
      wv[t][0] = float(bits24 & 0x7u) * sc[t] + bi[t];
      wv[t][1] = float((bits24 >> 3u) & 0x7u) * sc[t] + bi[t];
      wv[t][2] = float((bits24 >> 6u) & 0x7u) * sc[t] + bi[t];
      wv[t][3] = float((bits24 >> 9u) & 0x7u) * sc[t] + bi[t];
    }
    for (uint r = 0u; r < uint(TR); ++r) {
      const float x0 = float(x[xb[r] + k0 + 0u]);
      const float x1 = float(x[xb[r] + k0 + 1u]);
      const float x2 = float(x[xb[r] + k0 + 2u]);
      const float x3 = float(x[xb[r] + k0 + 3u]);
      for (uint t = 0u; t < uint(TO); ++t) {
        acc[r][t] += wv[t][0] * x0;
        acc[r][t] += wv[t][1] * x1;
        acc[r][t] += wv[t][2] * x2;
        acc[r][t] += wv[t][3] * x3;
      }
    }
    for (uint t = 0u; t < uint(TO); ++t) {
      const uint32_t bits24 = b24[t];
      wv[t][0] = float((bits24 >> 12u) & 0x7u) * sc[t] + bi[t];
      wv[t][1] = float((bits24 >> 15u) & 0x7u) * sc[t] + bi[t];
      wv[t][2] = float((bits24 >> 18u) & 0x7u) * sc[t] + bi[t];
      wv[t][3] = float((bits24 >> 21u) & 0x7u) * sc[t] + bi[t];
    }
    for (uint r = 0u; r < uint(TR); ++r) {
      const float x4 = float(x[xb[r] + k0 + 4u]);
      const float x5 = float(x[xb[r] + k0 + 5u]);
      const float x6 = float(x[xb[r] + k0 + 6u]);
      const float x7 = float(x[xb[r] + k0 + 7u]);
      for (uint t = 0u; t < uint(TO); ++t) {
        acc[r][t] += wv[t][0] * x4;
        acc[r][t] += wv[t][1] * x5;
        acc[r][t] += wv[t][2] * x6;
        acc[r][t] += wv[t][3] * x7;
      }
    }
  }
} else if (BITS == 4) {
  for (uint w_idx = lane; w_idx < words; w_idx += 32u) {
    const uint g = w_idx >> (uint(GROUP_SHIFT) - 3u);
    uint32_t pw[TO];
    float sc[TO];
    float bi[TO];
    for (uint t = 0u; t < uint(TO); ++t) {
      pw[t] = weight[wb[t] + size_t(w_idx)];
      sc[t] = float(scales[sb[t] + size_t(g)]);
      bi[t] = float(biases[sb[t] + size_t(g)]);
    }
    const size_t k0 = size_t(w_idx) * 8u;
    float wv[TO][4];
    for (uint t = 0u; t < uint(TO); ++t) {
      const uint32_t packed = pw[t];
      wv[t][0] = float(packed & 0xFu) * sc[t] + bi[t];
      wv[t][1] = float((packed >> 4u) & 0xFu) * sc[t] + bi[t];
      wv[t][2] = float((packed >> 8u) & 0xFu) * sc[t] + bi[t];
      wv[t][3] = float((packed >> 12u) & 0xFu) * sc[t] + bi[t];
    }
    for (uint r = 0u; r < uint(TR); ++r) {
      const float x0 = float(x[xb[r] + k0 + 0u]);
      const float x1 = float(x[xb[r] + k0 + 1u]);
      const float x2 = float(x[xb[r] + k0 + 2u]);
      const float x3 = float(x[xb[r] + k0 + 3u]);
      for (uint t = 0u; t < uint(TO); ++t) {
        acc[r][t] += wv[t][0] * x0;
        acc[r][t] += wv[t][1] * x1;
        acc[r][t] += wv[t][2] * x2;
        acc[r][t] += wv[t][3] * x3;
      }
    }
    for (uint t = 0u; t < uint(TO); ++t) {
      const uint32_t packed = pw[t];
      wv[t][0] = float((packed >> 16u) & 0xFu) * sc[t] + bi[t];
      wv[t][1] = float((packed >> 20u) & 0xFu) * sc[t] + bi[t];
      wv[t][2] = float((packed >> 24u) & 0xFu) * sc[t] + bi[t];
      wv[t][3] = float((packed >> 28u) & 0xFu) * sc[t] + bi[t];
    }
    for (uint r = 0u; r < uint(TR); ++r) {
      const float x4 = float(x[xb[r] + k0 + 4u]);
      const float x5 = float(x[xb[r] + k0 + 5u]);
      const float x6 = float(x[xb[r] + k0 + 6u]);
      const float x7 = float(x[xb[r] + k0 + 7u]);
      for (uint t = 0u; t < uint(TO); ++t) {
        acc[r][t] += wv[t][0] * x4;
        acc[r][t] += wv[t][1] * x5;
        acc[r][t] += wv[t][2] * x6;
        acc[r][t] += wv[t][3] * x7;
      }
    }
  }
} else if (BITS == 6) {
  const uint chunks = kf >> 2u;
  const uint rem = lane & 3u;
  for (uint c = lane; c < chunks; c += 32u) {
    const uint g = c >> (uint(GROUP_SHIFT) - 2u);
    const size_t w_off = size_t(c >> 2u) * 3u;
    float wv[TO][4];
    for (uint t = 0u; t < uint(TO); ++t) {
      const size_t base = wb[t] + w_off;
      uint32_t bits24;
      if (rem == 0u) {
        bits24 = weight[base];
      } else if (rem == 1u) {
        bits24 = (weight[base] >> 24u) | (weight[base + 1u] << 8u);
      } else if (rem == 2u) {
        bits24 = (weight[base + 1u] >> 16u) | (weight[base + 2u] << 16u);
      } else {
        bits24 = weight[base + 2u] >> 8u;
      }
      const float sc = float(scales[sb[t] + size_t(g)]);
      const float bi = float(biases[sb[t] + size_t(g)]);
      wv[t][0] = float(bits24 & 0x3Fu) * sc + bi;
      wv[t][1] = float((bits24 >> 6u) & 0x3Fu) * sc + bi;
      wv[t][2] = float((bits24 >> 12u) & 0x3Fu) * sc + bi;
      wv[t][3] = float((bits24 >> 18u) & 0x3Fu) * sc + bi;
    }
    const size_t k0 = size_t(c) * 4u;
    for (uint r = 0u; r < uint(TR); ++r) {
      const float x0 = float(x[xb[r] + k0 + 0u]);
      const float x1 = float(x[xb[r] + k0 + 1u]);
      const float x2 = float(x[xb[r] + k0 + 2u]);
      const float x3 = float(x[xb[r] + k0 + 3u]);
      for (uint t = 0u; t < uint(TO); ++t) {
        acc[r][t] += wv[t][0] * x0;
        acc[r][t] += wv[t][1] * x1;
        acc[r][t] += wv[t][2] * x2;
        acc[r][t] += wv[t][3] * x3;
      }
    }
  }
} else {
  for (uint w_idx = lane; w_idx < words; w_idx += 32u) {
    const uint g = w_idx >> (uint(GROUP_SHIFT) - 2u);
    float wv[TO][4];
    for (uint t = 0u; t < uint(TO); ++t) {
      const uint32_t packed = weight[wb[t] + size_t(w_idx)];
      const float sc = float(scales[sb[t] + size_t(g)]);
      const float bi = float(biases[sb[t] + size_t(g)]);
      wv[t][0] = float(packed & 0xFFu) * sc + bi;
      wv[t][1] = float((packed >> 8u) & 0xFFu) * sc + bi;
      wv[t][2] = float((packed >> 16u) & 0xFFu) * sc + bi;
      wv[t][3] = float((packed >> 24u) & 0xFFu) * sc + bi;
    }
    const size_t k0 = size_t(w_idx) * 4u;
    for (uint r = 0u; r < uint(TR); ++r) {
      const float x0 = float(x[xb[r] + k0 + 0u]);
      const float x1 = float(x[xb[r] + k0 + 1u]);
      const float x2 = float(x[xb[r] + k0 + 2u]);
      const float x3 = float(x[xb[r] + k0 + 3u]);
      for (uint t = 0u; t < uint(TO); ++t) {
        acc[r][t] += wv[t][0] * x0;
        acc[r][t] += wv[t][1] * x1;
        acc[r][t] += wv[t][2] * x2;
        acc[r][t] += wv[t][3] * x3;
      }
    }
  }
}

for (uint r = 0u; r < uint(TR); ++r) {
  for (uint t = 0u; t < uint(TO); ++t) {
    const float s = simd_sum(acc[r][t]);
    if (lane == t && r0 + r < nr && o0 + t < nf) {
      y[size_t(r0 + r) * size_t(nf) + size_t(o0 + t)] = static_cast<OutT>(s);
    }
  }
}
#endif
