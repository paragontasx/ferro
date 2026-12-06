// Public BF16 unpack Pass 1: H128 along K + multiply by suh[K] -> F32 [chunk_out, K].
// Inputs: inner_t (F16 [chunk_out, K]), suh (F16 [K]), chunk_out (I32), k_dim (I32)
// Outputs: tmp (F32 [chunk_out, K])
// Launch: grid = [((k_dim/128)/4) * 128, chunk_out, 1], group = [128, 1, 1]

const uint k_blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint row = thread_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;

if (row < uint(chunk_out) && k_blk < uint(k_dim) / 128u) {
  const uint base = k_blk * 128u + lane * 4u;
  const ulong off = ulong(row) * ulong(k_dim) + ulong(base);
  const half4 sv = *(const device half4*)(suh + base);
  const half4 xv = *(const device half4*)(inner_t + off);
  float4 v = float4(xv);
  exl3_h128_sg(v, lane);
  v *= float4(sv);
  *(device float4*)(tmp + off) = v;
}
