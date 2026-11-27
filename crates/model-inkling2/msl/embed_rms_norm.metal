// embed_rms_norm: written for hivengine (hrnax-fuse). Fuses ops::gather_rows(embed, ids) +
// ops::rms_norm(..., embed_norm, eps -> out F32) into one dispatch, eliminating the `emb`
// scratch buffer and 1 GPU barrier in the decode/prefill preamble. Exact same 256-thread /
// 8-simdgroup reduction as ops::rms_norm -> 100% 0-ULP bit-identical.
#pragma clang fp contract(off)
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint D = uint(d);
const uint id = ids[row];
const bool valid = id < uint(vocab);

threadgroup float partial[8];
const size_t tbase = size_t(id) * D;
float acc = 0.0f;
for (uint i = tid; i < D; i += 256u) {
  const float v = valid ? float(table[tbase + i]) : 0.0f;
  acc += v * v;
}
acc = simd_sum(acc);
if (lane == 0u) partial[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);

float total = 0.0f;
for (uint s = 0u; s < 8u; ++s) total += partial[s];
const float inv = metal::precise::rsqrt(total / float(D) + eps);
const size_t obase = size_t(row) * D;
for (uint i = tid; i < D; i += 256u) {
  const float v = valid ? float(table[tbase + i]) : 0.0f;
  out[obase + i] = float(w[i]) * (v * inv);
}
