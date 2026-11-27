// attn_combine_hfull: written for hivengine (hrnax-fuse). Fuses `ik_attn_combine` (chunk fold
// + sink + sigmoid(gate)) with HR-NAX `o_proj` full-row rotation Q(H_128 -> P -> H_128) into
// ONE dispatch when `2 <= nch <= 16` (100% of sliding visits at ctx > 128 and all full visits
// up to ctx 4096). Eliminates `o` scratch buffer, 48 `hrnax_hfull_only` launches, and 48 barriers.
// Strictly 0-ULP bit-identical to `ik_attn_combine` followed by `hrnax_hfull_only`.
//
// Templates: HD (power of 2 >= 4), HQ, K_DIM (= HQ * HD, multiple of 128, <= 4096),
// NUM_SGS (= K_DIM / 128), HAS_G (bool)
// Inputs: part (F32, [rows, HQ, nch, HD + 2]), sink (F32, [rows, HQ]),
// gate (F32, [rows, K_DIM]), su_inv (F16, [K_DIM]), nch (U32)
// Outputs: x_rot (F16, [rows, K_DIM]), c_out (F32, [rows])
// Launch: grid = [rows * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1]
const uint row = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint col = sg * 128u + lane * 4u;
const uint h = col / uint(HD);
const uint d0 = col % uint(HD);
const size_t qr = size_t(row) * uint(HQ) + h;

float M = -INFINITY;
float L = 0.0f;
float O[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (uint y = 0u; y < uint(nch); ++y) {
  const size_t pb = (qr * uint(nch) + y) * (uint(HD) + 2u);
  // (HD + 2) is always even, so pb + 2 + d0 is 8-byte aligned (safe for float2, NOT 16-byte float4).
  const float2 p_ml = *(const device float2*)(part + pb);
  const float2 oc_lo = *(const device float2*)(part + pb + 2u + d0);
  const float2 oc_hi = *(const device float2*)(part + pb + 4u + d0);
  float oc[4] = {oc_lo.x, oc_lo.y, oc_hi.x, oc_hi.y};
  ik_attn_fold<4>(M, L, O, p_ml.x, p_ml.y, oc);
}
ik_attn_sink(M, L, O, 4u, float(sink[qr]));

float v_arr[4];
#pragma unroll
for (uint i = 0u; i < 4u; ++i) {
  float v = O[i] / L;
  if (HAS_G) {
    v = v * (1.0f / (1.0f + metal::exp(-float(gate[qr * uint(HD) + d0 + i]))));
  }
  v_arr[i] = v;
}
const float4 xv = float4(v_arr[0], v_arr[1], v_arr[2], v_arr[3]);

threadgroup float tg[K_DIM];
ik_hfull_epilogue<K_DIM, NUM_SGS>(xv, su_inv, x_rot + size_t(row) * uint(K_DIM), c_out + row, sg, lane, tg);
