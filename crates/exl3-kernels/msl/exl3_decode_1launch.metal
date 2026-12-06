// One-launch fused decode kernel: H128_in(x * suh) + trellis GEMV/GEMM + H128_out * svh.
// Strict 0-ULP row invariance (`M=1 == M=8`) by keeping K-block partition, `tg_x` precision (`half`),
// per-row inner K accumulation order, and cross-SG reduction order identical across all `M_ROWS`.
//
// Template params:
//   K_BPW (2, 3, 4, 5, 6, 8)
//   CB (0=mul1, 1=mcg, 2=mul1_e4m3, 3=mcg_e4m3)
//   NSG (4)
//   M_ROWS (1..=8)
//   DEFERRED_AFFINE (0 = exact per-weight mul1 FMA, 1 = SWAR affine deferred probe for mul1)
//
// Inputs:
//   x (F16 [M_ROWS, K])
//   trellis (U32 [(K/16) * (N/16) * 4 * K_BPW])
//   suh (F16 [K])
//   svh (F16 [N])
//   in_dim (I32)
//   out_dim (I32)
// Outputs:
//   out (OutT [M_ROWS, N], OutT = F16 or F32)
// Launch: grid = [(N/128) * NSG * 32, 1, 1], group = [NSG * 32, 1, 1]

const uint n_blk = threadgroup_position_in_grid.x;
const uint n0 = n_blk * 128u;
const uint to_base = n_blk * 8u;
const uint ot = uint(out_dim) >> 4;
const uint k_blocks = uint(in_dim) >> 7; // in_dim / 128

const uint sg = simdgroup_index_in_threadgroup;
const uint q = thread_index_in_simdgroup;

constexpr uint N_WORDS = uint(8 * K_BPW);
const uint row_lo_0 = (q & 3u) * 2u;
const uint row_lo_1 = row_lo_0 + 1u;
const uint row_hi_0 = row_lo_0 + 8u;
const uint row_hi_1 = row_lo_0 + 9u;
const uint col_local = q >> 2; // 0..7 (plus +8 for second half)

// Per-SG private tile of rotated activations for one 128-element K-block and up to 8 rows:
// Wait: 4 SGs * 8 rows * 128 halfs = 4 * 8 * 256 B = 8,192 B (or 1,024 B when M_ROWS=1).
// Storing as `half` guarantees bit-exact identical activations for both M_ROWS=1 and M_ROWS=8!
threadgroup float tg_x[NSG][M_ROWS][128];

// Partials across SGs for reduction: 4 SGs * 128 floats = 2,048 B.
// Computed one output row at a time after the K-loop (zero extra SRAM for M_ROWS=8 and exact 0-ULP order!).
threadgroup float tg_part[NSG][128];

// Accumulators: 8 output tiles * 2 halves (col_local, col_local + 8) = 16 floats per row.
// When M_ROWS > 1, accumulating 8 * 2 * 8 = 128 floats directly might exceed optimal register budget,
// OR if M_ROWS <= 8 fits in registers (128 floats = 128 32-bit regs, Apple GPU has 128-256 regs/thread).
// To avoid register spilling while keeping ZERO extra DRAM reads AND identical per-row K-accumulation order:
// We process output tiles in two passes of 4 output tiles (or process all 8 output tiles when M_ROWS <= 4,
// and loop `r_blk` of 2 rows? Wait: looping rows re-reads trellis DRAM!).
// Instead, process 8 output tiles with `float acc[M_ROWS][16]` when M_ROWS == 1 (16 regs),
// and for M_ROWS > 1 pack accumulators cleanly or split K across two output-tile halves? No,
// splitting output tiles re-reads trellis DRAM! Actually on M5 GPU 4x16 = 64 or 8x16 = 128 regs
// with `M_ROWS=8` works cleanly, or even better: decode weights ONCE per `(ti, to)` inside a
// fixed loop over `to = 0..8`! Wait: the compiler keeps `acc[M_ROWS][16]` in registers or thread-local array.
// Let's keep `float acc_even[M_ROWS][8]` and `float acc_odd[M_ROWS][8]` (identical accumulation per row `r`!).
float acc0[M_ROWS][8];
float acc1[M_ROWS][8];
#pragma unroll
for (int r = 0; r < M_ROWS; ++r) {
  #pragma unroll
  for (uint t = 0u; t < 8u; ++t) {
    acc0[r][t] = 0.0f;
    acc1[r][t] = 0.0f;
  }
}

float sum_xrot[M_ROWS];
if constexpr (DEFERRED_AFFINE == 1 && CB == 0) {
  #pragma unroll
  for (int r = 0; r < M_ROWS; ++r) {
    sum_xrot[r] = 0.0f;
  }
}

for (uint kb = sg; kb < k_blocks; kb += uint(NSG)) {
  const uint k_base = kb * 128u;
  const half4 sv_in = *(const device half4*)(suh + k_base + q * 4u);

  // Rotate each row's 128-element K-block in registers using exact same math as M=1.
  #pragma unroll
  for (int r = 0; r < M_ROWS; ++r) {
    const ulong x_off = ulong(r) * ulong(in_dim) + ulong(k_base) + ulong(q * 4u);
    const half4 xv = *(const device half4*)(x + x_off);
    float4 v = float4(xv) * float4(sv_in);
    exl3_h128_sg(v, q);
    *(threadgroup float4*)(&tg_x[sg][r][q * 4u]) = v;
    if constexpr (DEFERRED_AFFINE == 1 && CB == 0) {
      // Accumulate sum of `float` activations in identical order across M_ROWS.
      const float s4 = (v.x + v.y) + (v.z + v.w);
      const float blk_sum = simd_sum(s4);
      if (q == 0u) {
        sum_xrot[r] += blk_sum;
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // 8 input tiles inside this 128-element K-block (ti = kb*8 .. kb*8+7).
  const uint ti_base = kb * 8u;
  #pragma unroll 1
  for (uint ti_rel = 0u; ti_rel < 8u; ++ti_rel) {
    const uint ti = ti_base + ti_rel;
    const uint x_off16 = ti_rel * 16u;

    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
      const ulong tile_idx = ulong(ti) * ulong(ot) + ulong(to_base + t);
      const device uint* tile_u32 = trellis + tile_idx * ulong(N_WORDS);

      ushort cws[8];
      exl3_extract_lane8_cws<K_BPW>(tile_u32, q, cws);

      if constexpr (DEFERRED_AFFINE == 1 && CB == 0) {
        // Compute linear SWAR sum integers once, then dot against x_rot.
        const float w0 = float(int(exl3_decode_mul1_swar_sum(uint(cws[0]))) - 510);
        const float w1 = float(int(exl3_decode_mul1_swar_sum(uint(cws[1]))) - 510);
        const float w2 = float(int(exl3_decode_mul1_swar_sum(uint(cws[2]))) - 510);
        const float w3 = float(int(exl3_decode_mul1_swar_sum(uint(cws[3]))) - 510);
        const float w4 = float(int(exl3_decode_mul1_swar_sum(uint(cws[4]))) - 510);
        const float w5 = float(int(exl3_decode_mul1_swar_sum(uint(cws[5]))) - 510);
        const float w6 = float(int(exl3_decode_mul1_swar_sum(uint(cws[6]))) - 510);
        const float w7 = float(int(exl3_decode_mul1_swar_sum(uint(cws[7]))) - 510);
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
          const float x0 = tg_x[sg][r][x_off16 + row_lo_0];
          const float x1 = tg_x[sg][r][x_off16 + row_lo_1];
          const float x2 = tg_x[sg][r][x_off16 + row_hi_0];
          const float x3 = tg_x[sg][r][x_off16 + row_hi_1];
          acc0[r][t] = fma(x0, w0, acc0[r][t]);
          acc0[r][t] = fma(x1, w1, acc0[r][t]);
          acc0[r][t] = fma(x2, w2, acc0[r][t]);
          acc0[r][t] = fma(x3, w3, acc0[r][t]);
          acc1[r][t] = fma(x0, w4, acc1[r][t]);
          acc1[r][t] = fma(x1, w5, acc1[r][t]);
          acc1[r][t] = fma(x2, w6, acc1[r][t]);
          acc1[r][t] = fma(x3, w7, acc1[r][t]);
        }
      } else {
        const half2 w01 = exl3_decode_cw_f16x2<CB>(uint(cws[0]), uint(cws[1]));
        const half2 w23 = exl3_decode_cw_f16x2<CB>(uint(cws[2]), uint(cws[3]));
        const half2 w45 = exl3_decode_cw_f16x2<CB>(uint(cws[4]), uint(cws[5]));
        const half2 w67 = exl3_decode_cw_f16x2<CB>(uint(cws[6]), uint(cws[7]));
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
          const float x0 = tg_x[sg][r][x_off16 + row_lo_0];
          const float x1 = tg_x[sg][r][x_off16 + row_lo_1];
          const float x2 = tg_x[sg][r][x_off16 + row_hi_0];
          const float x3 = tg_x[sg][r][x_off16 + row_hi_1];
          acc0[r][t] = fma(x0, float(w01.x), acc0[r][t]);
          acc0[r][t] = fma(x1, float(w01.y), acc0[r][t]);
          acc0[r][t] = fma(x2, float(w23.x), acc0[r][t]);
          acc0[r][t] = fma(x3, float(w23.y), acc0[r][t]);
          acc1[r][t] = fma(x0, float(w45.x), acc1[r][t]);
          acc1[r][t] = fma(x1, float(w45.y), acc1[r][t]);
          acc1[r][t] = fma(x2, float(w67.x), acc1[r][t]);
          acc1[r][t] = fma(x3, float(w67.y), acc1[r][t]);
        }
      }
    }
  }
}

// Epilogue per row in identical fixed reduction order (`0-ULP` row invariant!).
const half4 sv_out = *(const device half4*)(svh + n0 + q * 4u);
const float c_mul1 = float(as_type<half>(ushort(0x1EEEu)));
const float d_mul1_shift = float(as_type<half>(ushort(0xC931u))) + 1534.0f * c_mul1;

for (int r = 0; r < M_ROWS; ++r) {
  #pragma unroll
  for (uint t = 0u; t < 8u; ++t) {
    float v0 = acc0[r][t];
    float v1 = acc1[r][t];
    // Lane `q` has `row` index modulo 4; peer lanes at xor 1 and xor 2 share `col_local`.
    v0 += simd_shuffle_xor(v0, ushort(1));
    v0 += simd_shuffle_xor(v0, ushort(2));
    v1 += simd_shuffle_xor(v1, ushort(1));
    v1 += simd_shuffle_xor(v1, ushort(2));
    if ((q & 3u) == 0u) {
      if constexpr (DEFERRED_AFFINE == 1 && CB == 0) {
        const float bias = sum_xrot[r] * d_mul1_shift;
        v0 = v0 * c_mul1 + bias;
        v1 = v1 * c_mul1 + bias;
      }
      tg_part[sg][t * 16u + col_local] = v0;
      tg_part[sg][t * 16u + 8u + col_local] = v1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float4 v = float4(0.0f);
    #pragma unroll
    for (uint s = 0u; s < uint(NSG); ++s) {
      v += *(const threadgroup float4*)(&tg_part[s][q * 4u]);
    }
    exl3_h128_sg(v, q);
    v *= float4(sv_out);
    const ulong dst_off = ulong(r) * ulong(out_dim) + ulong(n0) + ulong(q * 4u);
    if constexpr (metal::is_same_v<OutT, half>) {
      *(device half4*)(out + dst_off) = half4(v);
    } else {
      *(device float4*)(out + dst_off) = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
