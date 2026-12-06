// Public BF16 unpack Pass 2: H128 along 128-row output blocks + multiply by svh[N] -> BF16 [out_total, K].
// Each TG owns 128 output rows (`o_blk`) x 32 input columns (`c_blk * 32`).
// Inputs: tmp (F32 [chunk_out, K]), svh (F16 [out_total]), o_start (I32), k_dim (I32), chunk_out (I32)
// Outputs: w_bf16 (BF16 [out_total, K])
// Launch: grid = [(chunk_out / 128) * 128, k_dim / 32, 1], group = [128, 1, 1]

const uint o_blk = threadgroup_position_in_grid.x * 128u;
const uint c0 = threadgroup_position_in_grid.y * 32u;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

if (o_blk >= uint(chunk_out) || c0 >= uint(k_dim)) {
  return;
}

threadgroup float tg[128][33];

// Coalesced load of 128 rows x 32 cols into TG SRAM.
for (uint r = sg; r < 128u; r += 4u) {
  tg[r][lane] = tmp[ulong(o_blk + r) * ulong(k_dim) + ulong(c0 + lane)];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 4 SGs process 32 columns, running 128-point Hadamard down column `c` + svh scale.
const half4 sv = *(const device half4*)(svh + ulong(o_start) + ulong(o_blk) + ulong(lane * 4u));
for (uint c = sg; c < 32u; c += 4u) {
  const uint r_base = lane * 4u;
  float4 v = float4(tg[r_base][c], tg[r_base + 1u][c], tg[r_base + 2u][c], tg[r_base + 3u][c]);
  exl3_h128_sg(v, lane);
  v *= float4(sv);
  tg[r_base][c] = v.x;
  tg[r_base + 1u][c] = v.y;
  tg[r_base + 2u][c] = v.z;
  tg[r_base + 3u][c] = v.w;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Coalesced write of 128 rows x 32 cols to destination BF16 matrix.
for (uint r = sg; r < 128u; r += 4u) {
  const ulong dst = (ulong(o_start) + ulong(o_blk + r)) * ulong(k_dim) + ulong(c0 + lane);
  w_bf16[dst] = bfloat16_t(tg[r][lane]);
}
