// conv2d_sub: written for speech-conformer.
// 3x3 stride-2 pad-1 2D convolution in NHWC layout with MLX [C_out, 3, 3, 1] weights.
// Handles both conv.0 (DEPTHWISE=false, C_in=1, RELU=true) and conv.2/5 (DEPTHWISE=true, C_in=C_out, RELU=false).
#pragma clang fp contract(off)
const uint co = thread_position_in_grid.x;
const uint ow = thread_position_in_grid.y;
const uint oh = thread_position_in_grid.z;
if (co >= c_out || ow >= w_out || oh >= h_out) return;

const uint c_in = DEPTHWISE ? c_out : 1u;
const uint ic = DEPTHWISE ? co : 0u;
const size_t w_base = size_t(co) * 9u;
float acc = float(bias[co]);

for (uint kh = 0u; kh < 3u; ++kh) {
  const int ih = int(oh) * 2 + int(kh) - 1;
  if (ih < 0 || ih >= int(h_in)) continue;
  for (uint kw = 0u; kw < 3u; ++kw) {
    const int iw = int(ow) * 2 + int(kw) - 1;
    if (iw < 0 || iw >= int(w_in)) continue;
    const size_t x_idx = (size_t(ih) * size_t(w_in) + size_t(iw)) * size_t(c_in) + size_t(ic);
    acc += float(x[x_idx]) * float(w[w_base + kh * 3u + kw]);
  }
}

if (RELU) {
  acc = acc > 0.0f ? acc : 0.0f;
}
out[(size_t(oh) * size_t(w_out) + size_t(ow)) * size_t(c_out) + size_t(co)] = static_cast<OutT>(acc);
