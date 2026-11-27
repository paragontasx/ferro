// short_conv: written for hivengine. Over
// win = [tail (K-1 rows, FP32); x (T rows)], one thread per output element, FP32, one rounding to OutT:
// static  (DYN false): acc = sum_{j<K} w[c][j] * win[t + j][c]                     (oldest first; w [C][K])
// dynamic (DYN true):  acc = sum_{lag<K} (w[lag][c] + proj[t][h*K + lag]) * win[t + K-1-lag][c]
// (newest first; w [K][C]; h = c / (C / H); the tap sum rounds once in FP32)
// out[t][c] = OutT((acc + x[t][c]) / div)
// When STAGE is true (Mode::Step), also writes float(x[i]) into pending[i], eliminating a separate ops.cast launch.
// When RESID is true, fuses `out[i] = OutT(float(resid[i]) + (acc + xcur) / div)` (eliminating a separate ops.add).
// When TREE is true, reads lag 1..keep parent indices from `conv_src[t * 3 + (lag - 1)]` (< 0 indexes tail).
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(count)) return;
const uint CC = uint(C);
const uint KK = uint(K);
const uint t = i / CC;
const uint c = i % CC;
const uint keep = KK - 1u;
const float xcur = float(x[size_t(t) * CC + c]);
if (STAGE) {
  pending[i] = static_cast<PendT>(xcur);
}
float acc = 0.0f;
if (DYN) {
  const uint h = c / (CC / uint(H));
  const size_t pb = size_t(t) * uint(H) * KK + size_t(h) * KK;
  for (uint lag = 0u; lag < KK; ++lag) {
    float v;
    if (TREE) {
      if (lag == 0u) {
        v = xcur;
      } else {
        const int sr = int(conv_src[t * 3u + (lag - 1u)]);
        v = sr < 0 ? float(tail[size_t(int(keep) + sr) * CC + c]) : float(x[size_t(sr) * CC + c]);
      }
    } else {
      const uint s = t + keep - lag;
      v = s < keep ? float(tail[size_t(s) * CC + c]) : float(x[size_t(s - keep) * CC + c]);
    }
    const float tap = float(w[size_t(lag) * CC + c]) + float(proj[pb + lag]);
    acc += tap * v;
  }
} else {
  for (uint j = 0u; j < KK; ++j) {
    float v;
    if (TREE) {
      if (j == keep) {
        v = xcur;
      } else {
        const uint lag = keep - j;
        const int sr = int(conv_src[t * 3u + (lag - 1u)]);
        v = sr < 0 ? float(tail[size_t(int(keep) + sr) * CC + c]) : float(x[size_t(sr) * CC + c]);
      }
    } else {
      const uint s = t + j;
      v = s < keep ? float(tail[size_t(s) * CC + c]) : float(x[size_t(s - keep) * CC + c]);
    }
    acc += float(w[size_t(c) * KK + j]) * v;
  }
}
float val = (acc + xcur) / div;
if (RESID) {
  val = float(resid[i]) + val;
}
out[i] = static_cast<OutT>(val);
