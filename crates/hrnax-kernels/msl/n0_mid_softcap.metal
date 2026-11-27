// From-scratch native-expert MoE mid activation (Plan N, hrnax-n-experts): soft-capped SwiGLU on the
// interleaved gate_up output, no rotation, no per-expert scale. The native expert kernels read the
// unrotated activation directly, so this replaces mid_softcap_hfull on the NVFP4 / MXFP8 path.
// gu[slot, 2*j] = gate, gu[slot, 2*j + 1] = up (release w13 rows: even = gate, odd = up).
// mid[slot, j] = OutT(softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap)), one element per
// thread group of 4, no cross-slot state (0-ULP slot invariance by construction).
//
// Templates: OutT (float / half / bfloat: the next projection's input type), PASSES (1, 2 or 3)
// Inputs: gu (F32, [slots, 2 * inter]), inter (U32, multiple of 4), slots (U32),
//         gate_cap (F32), up_cap (F32)
// Output: mid (OutT, [PASSES, slots, inter])
// Launch: grid = [inter / 4, slots, 1], group = [min(256, inter / 4), 1, 1]

const uint c4 = thread_position_in_grid.x;
const uint slot = thread_position_in_grid.y;
const uint i4 = inter / 4u;
if (c4 >= i4 || slot >= slots) {
  return;
}
const ulong gu_off = ulong(slot) * ulong(2u * inter) + ulong(8u * c4);
const float4 gu0 = *reinterpret_cast<const device float4*>(gu + gu_off);
const float4 gu1 = *reinterpret_cast<const device float4*>(gu + gu_off + 4u);
const float4 v = float4(
    hrnax_softcap_swiglu(gu0.x, gu0.y, gate_cap, up_cap),
    hrnax_softcap_swiglu(gu0.z, gu0.w, gate_cap, up_cap),
    hrnax_softcap_swiglu(gu1.x, gu1.y, gate_cap, up_cap),
    hrnax_softcap_swiglu(gu1.z, gu1.w, gate_cap, up_cap));
const ulong plane = ulong(slots) * ulong(inter);
hrnax_store_planes_f4<PASSES>(mid + ulong(slot) * ulong(inter) + ulong(4u * c4), plane, v);
