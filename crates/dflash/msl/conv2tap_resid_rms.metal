// ds_conv2tap_resid_rms: clean-room fused 0-ULP conv2tap(side=1, +res -> hres) + rms_norm(hres, norm_w -> norm_out).
// One 256-thread TG per row; caches hres in on-chip threadgroup memory (8 KiB for hidden <= 4096 ->
// ZERO thread-private stack spill and ZERO DRAM re-read of hres, and ZERO write of hres when WRITE_HRES=false).
// Exact bit-for-bit match to ds_conv2tap(side=1, RESID=true) followed by ops::rms_norm.
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint hid = uint(hidden);
const uint groups = hid / uint(group);
const uint per_row = 4u * groups;
const uint t_slot = BATCHED ? (row % uint(slot_rows)) : row;
const size_t rbase = size_t(row) * hid;

threadgroup float partial[8];
threadgroup bfloat16_t tg_hr[4096];

float acc = 0.0f;
for (uint ch = tid; ch < hid; ch += 256u) {
  const uint g = ch / uint(group);
  const float c0 = float(bfloat16_t(
      float(base[2u * hid + ch]) + float(delta[row * per_row + 2u * groups + g])));
  float o = float(bfloat16_t(c0 * float(x[rbase + ch])));
  if (t_slot >= 1u) {
    const float c1 = float(bfloat16_t(
        float(base[3u * hid + ch]) + float(delta[row * per_row + 3u * groups + g])));
    const float p = float(bfloat16_t(c1 * float(x[size_t(row - 1u) * hid + ch])));
    o = float(bfloat16_t(o + p));
  }
  const bfloat16_t hr = bfloat16_t(float(res[rbase + ch]) + o);
  if (WRITE_HRES) {
    hres_out[rbase + ch] = hr;
  }
  tg_hr[ch] = hr;
  const float v = float(hr);
  acc += v * v;
}

acc = simd_sum(acc);
if (lane == 0u) partial[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
for (uint s = 0u; s < 8u; ++s) total += partial[s];
const float inv = metal::precise::rsqrt(total / float(hid) + eps);

for (uint ch = tid; ch < hid; ch += 256u) {
  const float n = float(tg_hr[ch]) * inv;
  norm_out[rbase + ch] = bfloat16_t(float(norm_w[ch]) * float(bfloat16_t(n)));
}
