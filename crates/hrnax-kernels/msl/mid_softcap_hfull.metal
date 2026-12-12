// From-scratch fused MoE mid activation + per-expert down_su + 2-stage full-row rotation Q.
// Reads interleaved gate_up output gu[slot, 2*k] = gate, gu[slot, 2*k + 1] = up (F32),
// applies soft-capped SwiGLU (or uncapped SwiGLU when gate_cap <= 0 / up_cap <= 0),
// multiplies by per-expert down_su[expert, k], rotates by Q(H_128 -> P -> H_128), and
// writes mid_rot[slot, k] (F16) + c_mid[slot] (F32) in ONE launch.
// Strict 0-ULP slot invariance (1 threadgroup per slot, zero cross-slot state).
//
// Templates: K_DIM (= inter, multiple of 128, 128..=4096), NUM_SGS (= K_DIM / 128)
// Inputs: gu (F32, [slots, 2 * K_DIM]), slot_experts (U32, [slots]),
//         down_su (F16, [E, K_DIM]), gate_cap (F32 scalar), up_cap (F32 scalar)
// Outputs: y (F16, [slots, K_DIM]), c_out (F32, [slots])
// Launch: grid = [slots * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1]

constexpr uint NB = uint(NUM_SGS);
const uint slot = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint col = sg * 128u + lane * 4u;

const uint expert = slot_experts[slot];
const ulong gu_off = ulong(slot) * ulong(2 * K_DIM) + ulong(2u * col);
const float4 gu0 = *reinterpret_cast<const device float4*>(gu + gu_off);
const float4 gu1 = *reinterpret_cast<const device float4*>(gu + gu_off + 4u);

const float4 suv = hrnax_load_f4(down_su + ulong(expert) * ulong(K_DIM) + ulong(col));
float4 v = float4(
    hrnax_softcap_swiglu(gu0.x, gu0.y, gate_cap, up_cap),
    hrnax_softcap_swiglu(gu0.z, gu0.w, gate_cap, up_cap),
    hrnax_softcap_swiglu(gu1.x, gu1.y, gate_cap, up_cap),
    hrnax_softcap_swiglu(gu1.z, gu1.w, gate_cap, up_cap)) * suv;

threadgroup float tg[K_DIM];

v = hrnax_fwht128(v, lane);
tg[hrnax_tg_swiz(col + 0u)] = v.x;
tg[hrnax_tg_swiz(col + 1u)] = v.y;
tg[hrnax_tg_swiz(col + 2u)] = v.z;
tg[hrnax_tg_swiz(col + 3u)] = v.w;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const float head_val = (lane < NB) ? tg[hrnax_tg_swiz(lane)] : 0.0f;
  const float row_sum = simd_sum(head_val);
  if (lane == 0u) {
    c_out[slot] = 5.656854249492381f * row_sum;
  }
}

const uint q0 = lane * 4u;
v = float4(
    tg[hrnax_tg_swiz((q0 + 0u) * NB + sg)],
    tg[hrnax_tg_swiz((q0 + 1u) * NB + sg)],
    tg[hrnax_tg_swiz((q0 + 2u) * NB + sg)],
    tg[hrnax_tg_swiz((q0 + 3u) * NB + sg)]);

v = hrnax_fwht128(v, lane);
v = clamp(v, float4(-65504.0f), float4(65504.0f));

*reinterpret_cast<device half4*>(y + ulong(slot) * ulong(K_DIM) + ulong(col)) = half4(v);
