// iv_bias_act: written for hivengine. One thread per element of y [count] F32 (width N):
// x = y + bias[i % N] (when HAS_B), then the exact GELU when GELU: x * erfc(-x / sqrt(2)) / 2, with erfc by the
// Chebyshev fit of Press et al. (fractional error below 1.2e-7 everywhere; measured on the GELU: 1.05e-7 in f64), so
// there is no cancellation near 0. Metal has no erf.
#pragma clang fp contract(off)
const uint t = thread_position_in_grid.x;
if (t >= uint(count)) return;
float x = y[t];
if (HAS_B) x = x + float(bias[t % uint(N)]);
if (GELU) {
  const float zz = -x * 0.70710678118654752f;
  const float z = fabs(zz);
  const float u = 1.0f / (1.0f + 0.5f * z);
  float poly = 0.17087277f;
  poly = -0.82215223f + u * poly;
  poly = 1.48851587f + u * poly;
  poly = -1.13520398f + u * poly;
  poly = 0.27886807f + u * poly;
  poly = -0.18628806f + u * poly;
  poly = 0.09678418f + u * poly;
  poly = 0.37409196f + u * poly;
  poly = 1.00002368f + u * poly;
  poly = -1.26551223f + u * poly;
  const float e = u * metal::precise::exp(-z * z + poly);
  const float erfc = zz >= 0.0f ? e : 2.0f - e;
  x = 0.5f * x * erfc;
}
out[t] = static_cast<OutT>(x);
