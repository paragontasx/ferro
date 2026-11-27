// attn_nax_v2_qpack: written for hivengine. Packs Q [rows][hq][128] * scale into 2 half planes
// [2][hq][rows_pad][128] (rows_pad = ceil(rows / 32) * 32, zero-padded) and simultaneously
// transposes relp [dr][rel_len] into relp_t [rel_len][16] F32 (zero-padded to 16) in one launch.
// Inputs: q (QT), relp (PT), rows, rows_pad, hq, dr, rel_len (U32), scale (F32)
// Outputs: q_pack (F16), relp_t (F32)

const uint idx4 = thread_position_in_grid.x;
const uint total_q4 = uint(rows_pad) * uint(hq) * 32u;
if (idx4 < total_q4) {
  const uint d4 = (idx4 & 31u) * 4u;
  const uint rh = idx4 >> 5u;
  const uint h = rh / uint(rows_pad);
  const uint row = rh - h * uint(rows_pad);
  half4 qh = half4(0.0h);
  half4 ql = half4(0.0h);
  if (row < uint(rows)) {
    const size_t src_off = (size_t(row) * uint(hq) + h) * 128u + d4;
    const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + src_off);
    const float4 qf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;
    qh = half4(qf);
    const float4 qhf = float4(qh);
    const float4 rem = metal::select(qf - qhf, float4(0.0f), !metal::isfinite(qhf));
    ql = half4(rem);
  }
  const size_t plane = size_t(hq) * size_t(rows_pad) * 128u;
  const size_t dst = (size_t(h) * size_t(rows_pad) + size_t(row)) * 128u + d4;
  *(device half4*)(q_pack + dst) = qh;
  *(device half4*)(q_pack + plane + dst) = ql;
}

const uint total_r4 = uint(rel_len) * 4u;
if (idx4 < total_r4) {
  const uint dist = idx4 >> 2u;
  const uint g4 = (idx4 & 3u) * 4u;
  vec<PT, 4> rv = vec<PT, 4>(PT(0.0f));
  if (g4 + 0u < uint(dr)) rv.x = relp[size_t(g4 + 0u) * uint(rel_len) + dist];
  if (g4 + 1u < uint(dr)) rv.y = relp[size_t(g4 + 1u) * uint(rel_len) + dist];
  if (g4 + 2u < uint(dr)) rv.z = relp[size_t(g4 + 2u) * uint(rel_len) + dist];
  if (g4 + 3u < uint(dr)) rv.w = relp[size_t(g4 + 3u) * uint(rel_len) + dist];
  *(device vec<PT, 4>*)(relp_t + size_t(dist) * 16u + g4) = rv;
}
