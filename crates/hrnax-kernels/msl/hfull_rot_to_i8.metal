// Clean-room fused 2-stage full-row Hadamard rotation Q(H_128 -> P -> H_128) + block-scaled
// symmetric INT8 quantization on pre-scaled `InT` (F16 or F32) intermediate activations.
// Pairs with register-fused `gumid` so `down_proj` receives `(mid_i8, sx_mid, c_mid)` in ONE pass
// with 0 extra launches and 2x smaller DRAM traffic than F16 `hfull_rot_f32`.
//
// Templates: K_DIM (multiple of 128, 128..=4096), NUM_SGS (= K_DIM / 128),
//            BLK_K (0 = full row, 128, or 256), InT (float or float16_t)
// Inputs: x (InT, [M, K_DIM])
// Outputs: y_i8 (U8, [M, K_DIM]), sx_out (F32, [n_blocks, M] block-major), c_out (F32, [M])
// Launch: grid = [M * NUM_SGS * 32, 1, 1], group = [NUM_SGS * 32, 1, 1]

constexpr uint NB = uint(NUM_SGS);
const uint row = threadgroup_position_in_grid.x;
const uint num_rows = threadgroups_per_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint col = sg * 128u + lane * 4u;
const ulong row_off = ulong(row) * ulong(K_DIM);

float4 v;
if constexpr (metal::is_same_v<InT, half>) {
  v = float4(*reinterpret_cast<const device half4*>(x + row_off + col));
} else {
  v = *reinterpret_cast<const device float4*>(x + row_off + col);
}
threadgroup float tg[K_DIM];

v = hrnax_fwht128(v, lane);
tg[col + 0u] = v.x;
tg[col + 1u] = v.y;
tg[col + 2u] = v.z;
tg[col + 3u] = v.w;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const float head_val = (lane < NB) ? tg[lane] : 0.0f;
  const float row_sum = simd_sum(head_val);
  if (lane == 0u) {
    c_out[row] = 5.656854249492381f * row_sum;
  }
}

const uint q0 = lane * 4u;
v = float4(
    tg[(q0 + 0u) * NB + sg],
    tg[(q0 + 1u) * NB + sg],
    tg[(q0 + 2u) * NB + sg],
    tg[(q0 + 3u) * NB + sg]);

v = hrnax_fwht128(v, lane);

const float4 av = fabs(v);
const float sg_mx = simd_max(max(max(av.x, av.y), max(av.z, av.w)));

float mx;
if constexpr (BLK_K == 128) {
  mx = sg_mx;
  if (lane == 0u) {
    sx_out[ulong(sg) * ulong(num_rows) + ulong(row)] = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
  }
} else if constexpr (BLK_K == 256) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) {
    tg[sg] = sg_mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint pair = sg & ~1u;
  mx = (pair + 1u < NB) ? max(tg[pair], tg[pair + 1u]) : tg[pair];
  if ((sg & 1u) == 0u && lane == 0u) {
    sx_out[ulong(sg >> 1u) * ulong(num_rows) + ulong(row)] = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
  }
} else {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) {
    tg[sg] = sg_mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = tg[0];
  #pragma unroll
  for (uint s = 1u; s < NB; ++s) {
    mx = max(mx, tg[s]);
  }
  if (sg == 0u && lane == 0u) {
    sx_out[row] = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
  }
}

const float sc = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
*reinterpret_cast<device char4*>(y_i8 + row_off + col) =
    char4(int4(clamp(rint(v * inv), float4(-127.0f), float4(127.0f))));
