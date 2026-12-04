// attn_nax_v2_kvpack: written for hivengine. Unwraps a slab of ring/full KV store rows
// [k0 .. k0 + n_pad) into contiguous head-major packed buffers for cooperative NAX prefill:
// - SPLIT_KV = true  (F32 store): 2 half planes [2][hkv][n_pad][128]
// - SPLIT_KV = false (Q8 / F16 / BF16 store): 1 native plane [1][hkv][n_pad][128]
// Out-of-range keys (< ta or > tb) are zero-padded so matmul2d(32, 64, 128) never reads OOB.
// Templates: SPLIT_KV (bool), StoreT (float, half, or bfloat)
// Inputs: ks (StoreT), vs (StoreT), k0, ta, tb, n_pad, hkv, cap, origin (U32)
// Outputs: k_pack (half or bfloat), v_pack (half or bfloat)

const uint idx4 = thread_position_in_grid.x;
const uint total4 = uint(n_pad) * uint(hkv) * 32u;
if (idx4 >= total4) {
  return;
}
const uint d4 = (idx4 & 31u) * 4u;
const uint rh = idx4 >> 5u;
const uint kvh = rh % uint(hkv);
const uint k_idx = rh / uint(hkv);
const uint key_pos = uint(k0) + k_idx;
const bool valid = (key_pos >= uint(ta)) && (key_pos <= uint(tb));
const size_t dst = (size_t(kvh) * size_t(n_pad) + size_t(k_idx)) * 128u + d4;

#ifdef IK_KVPACK_Q8_RAW
vec<uint8_t, 4> kb = vec<uint8_t, 4>(0u);
vec<uint8_t, 4> vb = vec<uint8_t, 4>(0u);
if (valid) {
  const uint rel_j = key_pos - uint(origin);
  const uint slot = (rel_j < uint(cap)) ? rel_j : (rel_j % uint(cap));
  const size_t src_off = (size_t(slot) * uint(hkv) + kvh) * 128u + d4;
  kb = *(const device vec<uint8_t, 4>*)(ks + src_off);
  vb = *(const device vec<uint8_t, 4>*)(vs + src_off);
  if (d4 == 0u) {
    const size_t sc_src = size_t(slot) * uint(hkv) + kvh;
    const size_t sc_dst = size_t(kvh) * size_t(n_pad) + size_t(k_idx);
    const float ks_v = ksc[sc_src];
    ksc_pack[sc_dst] = FOLD_SCALE ? ks_v : (ks_v * scale);
    vsc_pack[sc_dst] = vsc[sc_src];
  }
} else if (d4 == 0u) {
  const size_t sc_dst = size_t(kvh) * size_t(n_pad) + size_t(k_idx);
  ksc_pack[sc_dst] = 0.0f;
  vsc_pack[sc_dst] = 0.0f;
}
*(device vec<uint8_t, 4>*)(k_pack + dst) = kb;
*(device vec<uint8_t, 4>*)(v_pack + dst) = vb;
#else
const size_t plane = size_t(hkv) * size_t(n_pad) * 128u;
if constexpr (SPLIT_KV) {
  half4 khi = half4(0.0h), klo = half4(0.0h);
  half4 vhi = half4(0.0h), vlo = half4(0.0h);
  if (valid) {
    const uint slot = (key_pos - uint(origin)) % uint(cap);
    const size_t src_off = (size_t(slot) * uint(hkv) + kvh) * 128u + d4;
#ifdef IK_Q8
    const float4 kf = float4(
        float(as_type<char>(ks[src_off + 0u])) * ksc[(src_off + 0u) / size_t(QG)],
        float(as_type<char>(ks[src_off + 1u])) * ksc[(src_off + 1u) / size_t(QG)],
        float(as_type<char>(ks[src_off + 2u])) * ksc[(src_off + 2u) / size_t(QG)],
        float(as_type<char>(ks[src_off + 3u])) * ksc[(src_off + 3u) / size_t(QG)]);
    const float4 vf = float4(
        float(as_type<char>(vs[src_off + 0u])) * vsc[(src_off + 0u) / size_t(QG)],
        float(as_type<char>(vs[src_off + 1u])) * vsc[(src_off + 1u) / size_t(QG)],
        float(as_type<char>(vs[src_off + 2u])) * vsc[(src_off + 2u) / size_t(QG)],
        float(as_type<char>(vs[src_off + 3u])) * vsc[(src_off + 3u) / size_t(QG)]);
#else
    const vec<StoreT, 4> kv = *(const device vec<StoreT, 4>*)(ks + src_off);
    const vec<StoreT, 4> vv = *(const device vec<StoreT, 4>*)(vs + src_off);
    const float4 kf = float4(float(kv.x), float(kv.y), float(kv.z), float(kv.w));
    const float4 vf = float4(float(vv.x), float(vv.y), float(vv.z), float(vv.w));
#endif
    khi = half4(kf);
    const float4 khf = float4(khi);
    klo = half4(metal::select(kf - khf, float4(0.0f), !metal::isfinite(khf)));
    vhi = half4(vf);
    const float4 vhf = float4(vhi);
    vlo = half4(metal::select(vf - vhf, float4(0.0f), !metal::isfinite(vhf)));
  }
  *(device half4*)(k_pack + dst) = khi;
  *(device half4*)(k_pack + plane + dst) = klo;
  *(device half4*)(v_pack + dst) = vhi;
  *(device half4*)(v_pack + plane + dst) = vlo;
} else {
#ifdef IK_Q8
  half4 kb = half4(0.0h);
  half4 vb = half4(0.0h);
  if (valid) {
    const uint slot = (key_pos - uint(origin)) % uint(cap);
    const size_t src_off = (size_t(slot) * uint(hkv) + kvh) * 128u + d4;
    const vec<uint8_t, 4> kq = *(const device vec<uint8_t, 4>*)(ks + src_off);
    const vec<uint8_t, 4> vq = *(const device vec<uint8_t, 4>*)(vs + src_off);
    const float4 kf = float4(
        float(as_type<char>(kq.x)) * ksc[(src_off + 0u) / size_t(QG)],
        float(as_type<char>(kq.y)) * ksc[(src_off + 1u) / size_t(QG)],
        float(as_type<char>(kq.z)) * ksc[(src_off + 2u) / size_t(QG)],
        float(as_type<char>(kq.w)) * ksc[(src_off + 3u) / size_t(QG)]);
    const float4 vf = float4(
        float(as_type<char>(vq.x)) * vsc[(src_off + 0u) / size_t(QG)],
        float(as_type<char>(vq.y)) * vsc[(src_off + 1u) / size_t(QG)],
        float(as_type<char>(vq.z)) * vsc[(src_off + 2u) / size_t(QG)],
        float(as_type<char>(vq.w)) * vsc[(src_off + 3u) / size_t(QG)]);
    const float4 kf_c = metal::select(
        metal::clamp(kf, float4(-65504.0f), float4(65504.0f)), kf, metal::isnan(kf));
    const float4 vf_c = metal::select(
        metal::clamp(vf, float4(-65504.0f), float4(65504.0f)), vf, metal::isnan(vf));
    kb = half4(kf_c);
    vb = half4(vf_c);
  }
  *(device half4*)(k_pack + dst) = kb;
  *(device half4*)(v_pack + dst) = vb;
#else
  vec<StoreT, 4> kb = vec<StoreT, 4>(StoreT(0.0f));
  vec<StoreT, 4> vb = vec<StoreT, 4>(StoreT(0.0f));
  if (valid) {
    const uint slot = (key_pos - uint(origin)) % uint(cap);
    const size_t src_off = (size_t(slot) * uint(hkv) + kvh) * 128u + d4;
    kb = *(const device vec<StoreT, 4>*)(ks + src_off);
    vb = *(const device vec<StoreT, 4>*)(vs + src_off);
  }
  *(device vec<StoreT, 4>*)(k_pack + dst) = kb;
  *(device vec<StoreT, 4>*)(v_pack + dst) = vb;
#endif
}
#endif
