// iv_residual: written for hivengine. One thread per element of h [rows][D] F32, in place:
// h += ls[c] * (y + bias[c]), the layer scale of mlx-lm `VisionEncoderLayer` (`lambda_1`, `lambda_2`) after the
// projection's bias.
#pragma clang fp contract(off)
const uint t = thread_position_in_grid.x;
if (t >= uint(count)) return;
const uint c = t % uint(d);
const float a = y[t] + float(bias[c]);
h[t] = h[t] + float(ls[c]) * a;
