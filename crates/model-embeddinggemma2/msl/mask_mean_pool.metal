// mask_mean_pool: written for hivengine. FP32 mask-aware mean pooling over [B, L, D] -> [B, D].
#pragma clang fp contract(off)
const uint d = thread_position_in_grid.x;
const uint b = thread_position_in_grid.y;
if (d >= uint(dim) || b >= uint(batch)) return;
const uint valid = min(seq_lens[b], uint(seq_len));
float acc = 0.0f;
const size_t base = size_t(b) * uint(seq_len) * uint(dim) + d;
for (uint t = 0u; t < valid; ++t) {
  acc += float(x[base + size_t(t) * uint(dim)]);
}
const float denom = max(float(valid), 1e-9f);
out[size_t(b) * uint(dim) + d] = acc / denom;
