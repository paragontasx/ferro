// msg_gate_apply_nax: written for hivengine. Fuses forget + gain projections and
// `out = (1 - tanh(f)) * h + tanh(g) * m` on Apple M5 NAX using mixed matmul2d(half x2, bfloat) -> float
// with 16 KiB union smem and 100% coalesced float4 DRAM loads/stores in the epilogue!
//
// Templates: TM (32), TN (64), MAX_K (64 or 128)
// Inputs: dd (F32), wf (BF16), wg (BF16), h (F32), m (F32), rows, slots, d, rank (U32)
// Output: out (F32)
// Launch: grid = [ceil(d / 64) * 128, ceil(rows / 32), slots], group = [128, 1, 1]

const uint c0 = threadgroup_position_in_grid.x * uint(TN);
const uint r0 = threadgroup_position_in_grid.y * uint(TM);
const uint slot = threadgroup_position_in_grid.z;
const uint tid = thread_position_in_threadgroup.x;
const uint R = uint(rows);
const uint S = uint(slots);
const uint D = uint(d);
const uint RK = uint(rank);
if (r0 >= R || c0 >= D) {
  return;
}

// Exact 16 KiB union: dd_hi/lo (<= 16 KiB) during matmul, fg.f/g (16 KiB) for coalesced float4 epilogue.
union GateSmem {
  struct {
    half hi[uint(TM) * uint(MAX_K)];
    half lo[uint(TM) * uint(MAX_K)];
  } dd;
  struct {
    float f[uint(TM) * uint(TN)];
    float g[uint(TM) * uint(TN)];
  } fg;
};
threadgroup GateSmem sm;

const uint total_k = uint(TM) * RK;
for (uint idx = tid; idx < total_k; idx += 128u) {
  const uint ri = idx / RK;
  const uint k = idx - ri * RK;
  const uint mi = r0 + ri;
  half p0 = half(0.0h);
  half p1 = half(0.0h);
  if (mi < R) {
    const float v = dd[(size_t(mi) * S + slot) * RK + k];
    p0 = half(v);
    const float p0f = float(p0);
    p1 = half(metal::isfinite(p0f) ? (v - p0f) : 0.0f);
  }
  sm.dd.hi[idx] = p0;
  sm.dd.lo[idx] = p1;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TCt = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

TA D_hi(sm.dd.hi, dextents<int32_t, 2>(int(RK), TM));
TA D_lo(sm.dd.lo, dextents<int32_t, 2>(int(RK), TM));
const size_t w_slot_off = size_t(slot) * size_t(D) * size_t(RK);
TB Wf(const_cast<device bfloat*>(wf) + w_slot_off, dextents<int32_t, 2>(int(RK), int(D)));
TB Wg(const_cast<device bfloat*>(wg) + w_slot_off, dextents<int32_t, 2>(int(RK), int(D)));
auto mWf = Wf.slice(0, int(c0));
auto mWg = Wg.slice(0, int(c0));

auto acc_f = op.template get_destination_cooperative_tensor<TA, TB, float>();
auto acc_g = op.template get_destination_cooperative_tensor<TA, TB, float>();
#pragma unroll
for (uint16_t i = 0; i < acc_f.get_capacity(); ++i) {
  acc_f[i] = 0.0f;
  acc_g[i] = 0.0f;
}
op.run(D_hi, mWf, acc_f);
op.run(D_lo, mWf, acc_f);
op.run(D_hi, mWg, acc_g);
op.run(D_lo, mWg, acc_g);

threadgroup_barrier(mem_flags::mem_threadgroup);
TCt F_tg(sm.fg.f, dextents<int32_t, 2>(TN, TM));
TCt G_tg(sm.fg.g, dextents<int32_t, 2>(TN, TM));
acc_f.store(F_tg);
acc_g.store(G_tg);
threadgroup_barrier(mem_flags::mem_threadgroup);

// 100% coalesced float4 epilogue: 16 consecutive threads read 64 contiguous floats (256 B burst).
constexpr uint TN4 = uint(TN) / 4u;
const uint total4 = uint(TM) * TN4;
for (uint e = tid; e < total4; e += 128u) {
  const uint ri = e / TN4;
  const uint c4 = (e - ri * TN4) * 4u;
  const uint mi = r0 + ri;
  const uint ci = c0 + c4;
  if (mi >= R || ci >= D) {
    continue;
  }
  const size_t x_idx = (size_t(mi) * S + slot) * D + ci;
  if (ci + 4u <= D && ((D & 3u) == 0u)) {
    const float4 fv = *(const threadgroup float4*)(sm.fg.f + ri * uint(TN) + c4);
    const float4 gv = *(const threadgroup float4*)(sm.fg.g + ri * uint(TN) + c4);
    const float4 hv = *(const device float4*)(h + x_idx);
    const float4 mv = *(const device float4*)(m + x_idx);
    const float4 tf = metal::precise::tanh(fv);
    const float4 tg = metal::precise::tanh(gv);
    *(device float4*)(out + x_idx) = (1.0f - tf) * hv + tg * mv;
  } else {
    const uint end = min(4u, D - ci);
    for (uint j = 0u; j < end; ++j) {
      const float tf = metal::precise::tanh(sm.fg.f[ri * uint(TN) + c4 + j]);
      const float tg = metal::precise::tanh(sm.fg.g[ri * uint(TN) + c4 + j]);
      out[x_idx + j] = (1.0f - tf) * h[x_idx + j] + tg * m[x_idx + j];
    }
  }
}
