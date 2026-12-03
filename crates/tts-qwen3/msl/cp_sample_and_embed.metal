// cp_sample_and_embed: clean-room single-threadgroup CodePredictor token selector + embedding lookup + accumulator.
// Runs in 1 threadgroup of 256 threads so all 15 CodePredictor steps execute in a single Metal command buffer.
// Supports both deterministic greedy (temperature <= 0.0) and fast parallel top-k/top-p sampling (temperature > 0.0).
// Launch: grid = [256, 1, 1], group = [256, 1, 1].
// Templates: EmbOutT.

const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint V = uint(vocab_size);
const uint D = uint(dim);

threadgroup float tg_max_val[8];
threadgroup float tg_min_val[8];
threadgroup uint tg_max_idx[8];
threadgroup uint tg_cnt[8];
threadgroup float tg_sum[8];
threadgroup uint chosen_tok;

// Step 1: Load logits into threadgroup memory (for V <= 2048) and find max/min/argmax in parallel.
threadgroup float s_logits[2048];

float best_v = -INFINITY;
float low_v = INFINITY;
uint best_i = 0u;
for (uint i = tid; i < V; i += 256u) {
  const float v = float(logits[i]);
  if (i < 2048u) {
    s_logits[i] = v;
  }
  if (v > best_v || (v == best_v && i < best_i)) {
    best_v = v;
    best_i = i;
  }
  if (v < low_v) {
    low_v = v;
  }
}

for (uint off = 16u; off > 0u; off >>= 1u) {
  const float ov = simd_shuffle_down(best_v, off);
  const uint oi = simd_shuffle_down(best_i, off);
  if (ov > best_v || (ov == best_v && oi < best_i)) {
    best_v = ov;
    best_i = oi;
  }
  const float ol = simd_shuffle_down(low_v, off);
  if (ol < low_v) {
    low_v = ol;
  }
}
if (lane == 0u) {
  tg_max_val[sg] = best_v;
  tg_min_val[sg] = low_v;
  tg_max_idx[sg] = best_i;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
  float gv = tg_max_val[0];
  float gl = tg_min_val[0];
  uint gi = tg_max_idx[0];
  for (uint s = 1u; s < 8u; ++s) {
    if (tg_max_val[s] > gv || (tg_max_val[s] == gv && tg_max_idx[s] < gi)) {
      gv = tg_max_val[s];
      gi = tg_max_idx[s];
    }
    if (tg_min_val[s] < gl) {
      gl = tg_min_val[s];
    }
  }
  tg_max_val[0] = gv;
  tg_min_val[0] = gl;
  tg_max_idx[0] = gi;
  chosen_tok = gi;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Step 2: Fast parallel temperature + top-k + top-p sampling when temperature > 0.
if (temperature > 0.0f && V <= 2048u) {
  const float inv_t = 1.0f / temperature;
  const float max_l = tg_max_val[0];
  const float min_l = tg_min_val[0];
  const uint k_eff = (uint(top_k) > 0u && uint(top_k) < V) ? uint(top_k) : V;

  // Parallel binary search for the k_eff-th largest threshold in [min_l, max_l] (20 iterations).
  float lo = min_l;
  float hi = max_l;
  if (k_eff < V && max_l > min_l) {
    for (uint iter = 0u; iter < 20u; ++iter) {
      const float mid = 0.5f * (lo + hi);
      uint c = 0u;
      for (uint i = tid; i < V; i += 256u) {
        if (s_logits[i] >= mid) {
          c += 1u;
        }
      }
      c = simd_sum(c);
      if (lane == 0u) tg_cnt[sg] = c;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint total_c = 0u;
      for (uint s = 0u; s < 8u; ++s) total_c += tg_cnt[s];
      if (total_c >= k_eff) {
        lo = mid;
      } else {
        hi = mid;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  const float tau = (k_eff < V) ? lo : -INFINITY;

  // Compute masked unnormalized probabilities in parallel and store back into s_logits.
  float local_sum = 0.0f;
  for (uint i = tid; i < V; i += 256u) {
    const float v = s_logits[i];
    const float p = (v >= tau) ? exp((v - max_l) * inv_t) : 0.0f;
    s_logits[i] = p;
    local_sum += p;
  }
  local_sum = simd_sum(local_sum);
  if (lane == 0u) tg_sum[sg] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float total_p = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total_p += tg_sum[s];

    if (top_p > 0.0f && top_p < 1.0f && k_eff <= 64u && total_p > 0.0f) {
      // Collect active top-k entries (at most ~64) and apply exact nucleus cutoff.
      float cand_p[64];
      uint cand_i[64];
      uint n_cand = 0u;
      for (uint i = 0u; i < V && n_cand < 64u; ++i) {
        const float p = s_logits[i];
        if (p > 0.0f) {
          uint pos = n_cand;
          while (pos > 0u && p > cand_p[pos - 1u]) {
            cand_p[pos] = cand_p[pos - 1u];
            cand_i[pos] = cand_i[pos - 1u];
            --pos;
          }
          cand_p[pos] = p;
          cand_i[pos] = i;
          n_cand += 1u;
        }
      }
      const float thresh = top_p * total_p;
      float cut_sum = 0.0f;
      uint keep = 0u;
      for (uint j = 0u; j < n_cand; ++j) {
        cut_sum += cand_p[j];
        keep = j + 1u;
        if (cut_sum >= thresh) break;
      }
      const float target = rand_u * cut_sum;
      float cdf = 0.0f;
      uint pick = cand_i[0];
      for (uint j = 0u; j < keep; ++j) {
        cdf += cand_p[j];
        if (cdf >= target) {
          pick = cand_i[j];
          break;
        }
      }
      chosen_tok = pick;
    } else if (total_p > 0.0f) {
      const float target = rand_u * total_p;
      float cdf = 0.0f;
      uint pick = tg_max_idx[0];
      for (uint i = 0u; i < V; ++i) {
        const float p = s_logits[i];
        if (p > 0.0f) {
          cdf += p;
          if (cdf >= target) {
            pick = i;
            break;
          }
        }
      }
      chosen_tok = pick;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

const uint tok = chosen_tok;
if (tid == 0u) {
  codes_out[uint(step_idx) + 1u] = tok;
}

// Step 3: Lookup emb_table[tok, :] -> write next_cp_in and accumulate into accum_embed.
const size_t emb_base = size_t(tok) * size_t(D);
for (uint d = tid; d < D; d += 256u) {
  const float e = float(emb_table[emb_base + d]);
  next_cp_in[d] = static_cast<EmbOutT>(e);
  accum_embed[d] = static_cast<EmbOutT>(float(accum_embed[d]) + e);
}
