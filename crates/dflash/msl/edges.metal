// ds_edges: written for hivengine. The selector's lattice edges:
// for slot s, predecessor row p and candidate c, pred = (s == 0 ? anchor : cand[s-1][p]);
// edge = sum_r BF16(A[pred][r] * hp[s][r]) * B[cand[s][c]][r], an FP32 sum with r ascending. One thread per (s, p, c);
// out FP32 [m][K][K].
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
const uint kk = uint(k);
if (i >= uint(m) * kk * kk) return;
const uint s = i / (kk * kk);
const uint p = (i / kk) % kk;
const uint c = i % kk;
const uint rk = uint(rank);
const uint pred = s == 0u ? uint(anchor) : cand[(s - 1u) * kk + p];
const uint succ = cand[s * kk + c];
device const bfloat16_t* a = pred_cb + size_t(pred) * rk;
device const bfloat16_t* b = succ_cb + size_t(succ) * rk;
device const bfloat16_t* h = hp + size_t(s) * rk;
float acc = 0.0f;
for (uint r = 0; r < rk; ++r) {
  const float w = float(bfloat16_t(float(a[r]) * float(h[r])));
  const float t = w * float(b[r]);
  acc = acc + t;
}
out[i] = acc;
