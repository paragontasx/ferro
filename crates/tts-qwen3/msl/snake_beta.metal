// snake_beta: clean-room BigVGAN log-space SnakeBeta activation on [C, T] layout.
// y[c, t] = x[c, t] + (1.0 / (exp(beta[c]) + 1e-9)) * sin(x[c, t] * exp(alpha[c]))^2.
// Launch: grid = [t_len, channels, 1], group = [256, 1, 1].
// Templates: OutT.

const uint t = thread_position_in_grid.x;
const uint c = thread_position_in_grid.y;
const uint u_t = uint(t_len);
const uint u_c = uint(channels);
if (t >= u_t || c >= u_c) return;

const float a = exp(float(alpha[c]));
const float inv_b = 1.0f / (exp(float(beta[c])) + 1e-9f);
const size_t idx = size_t(c) * size_t(u_t) + size_t(t);
const float xv = float(x[idx]);
const float s = sin(xv * a);
out[idx] = static_cast<OutT>(xv + inv_b * s * s);
