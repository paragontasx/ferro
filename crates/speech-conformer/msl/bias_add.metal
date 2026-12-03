// bias_add: written for speech-conformer.
// Adds 1D bias [cols] to 2D tensor [rows, cols] with optional ReLU.
#pragma clang fp contract(off)
const uint idx = thread_position_in_grid.x;
const uint total = rows * cols;
if (idx >= total) return;
const uint c = idx % cols;
float v = float(x[idx]) + float(bias[c]);
if (RELU) {
  v = v > 0.0f ? v : 0.0f;
}
out[idx] = static_cast<OutT>(v);
