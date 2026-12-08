// ds_qknorm_rope_hd128: clean-room fused 0-ULP in-place QK RMSNorm (head_dim = 128) + NeoX RoPE
// for both K (rows_k * kv_heads) and Q (rows_q * heads) in ONE dispatch.
// Exact bit-for-bit match to ops::rms_norm + ds_rope.
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint global_sg = thread_position_in_grid.x >> 5u;
const uint k_tot = uint(rows_k) * uint(kv_heads);
const uint all_tot = k_tot + uint(rows_q) * uint(heads);
if (global_sg >= all_tot) return;

const bool is_k = global_sg < k_tot;
const uint idx = is_k ? global_sg : (global_sg - k_tot);
const uint row = idx / (is_k ? uint(kv_heads) : uint(heads));
device bfloat16_t* ptr = (is_k ? k : q) + size_t(idx) * 128u;
const device bfloat16_t* w = is_k ? kn_w : qn_w;
const device float* cs_row = (is_k ? cs_k : cs_q) + size_t(row) * 64u;
const device float* sn_row = (is_k ? sn_k : sn_q) + size_t(row) * 64u;

const float v0 = float(ptr[lane + 0u]);
const float v1 = float(ptr[lane + 32u]);
const float v2 = float(ptr[lane + 64u]);
const float v3 = float(ptr[lane + 96u]);

const float s0 = simd_sum(v0 * v0);
const float s1 = simd_sum(v1 * v1);
const float s2 = simd_sum(v2 * v2);
const float s3 = simd_sum(v3 * v3);
const float total = ((s0 + s1) + s2) + s3;
const float inv = metal::precise::rsqrt(total / 128.0f + eps);

const float a0 = float(bfloat16_t(float(w[lane + 0u]) * float(bfloat16_t(v0 * inv))));
const float a1 = float(bfloat16_t(float(w[lane + 32u]) * float(bfloat16_t(v1 * inv))));
const float b0 = float(bfloat16_t(float(w[lane + 64u]) * float(bfloat16_t(v2 * inv))));
const float b1 = float(bfloat16_t(float(w[lane + 96u]) * float(bfloat16_t(v3 * inv))));

const float c0 = cs_row[lane + 0u];
const float sn0 = sn_row[lane + 0u];
const float c1 = cs_row[lane + 32u];
const float sn1 = sn_row[lane + 32u];

ptr[lane + 0u]  = bfloat16_t((a0 * c0) - (b0 * sn0));
ptr[lane + 64u] = bfloat16_t((b0 * c0) + (a0 * sn0));
ptr[lane + 32u] = bfloat16_t((a1 * c1) - (b1 * sn1));
ptr[lane + 96u] = bfloat16_t((b1 * c1) + (a1 * sn1));
