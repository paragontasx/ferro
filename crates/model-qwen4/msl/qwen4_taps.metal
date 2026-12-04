// qwen4_taps.metal: clean-room Metal kernels for DFlash2 tap extraction from Qwen4's
// 4-stream Hyper-Connections state `H [rows, hc_count, hidden]` or collapsed hidden `x [rows, hidden]`
// directly into row-major BF16 `[total_rows, num_taps, hidden]` for `dflash::GpuDrafter::append`.
#pragma clang fp contract(off)

#if defined(QWEN4_TAP_HC_EXTRACT)
const uint j = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint dim = uint(hidden);
if (j >= dim || r >= uint(num_rows)) return;

const uint src_row = uint(chunk_row_start) + r;
const uint hc = uint(hc_count);
const size_t row_base = size_t(src_row) * size_t(hc) * size_t(dim);

float val;
if (STREAM0_ONLY) {
  val = float(h[row_base + size_t(j)]);
} else {
  float acc = 0.0f;
  for (uint s = 0u; s < hc; ++s) {
    acc += float(h[row_base + size_t(s) * size_t(dim) + size_t(j)]);
  }
  val = acc * inv_hc;
}

const size_t dst_row = size_t(uint(dst_row_offset) + r);
const size_t dst_idx = (dst_row * size_t(uint(num_taps)) + size_t(uint(tap_slot))) * size_t(dim) + size_t(j);
out[dst_idx] = bfloat16_t(val);

#elif defined(QWEN4_TAP_COPY_HIDDEN)
const uint j = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint dim = uint(hidden);
if (j >= dim || r >= uint(num_rows)) return;

const uint src_row = uint(chunk_row_start) + r;
const float val = float(x[size_t(src_row) * size_t(dim) + size_t(j)]);
const size_t dst_row = size_t(uint(dst_row_offset) + r);
const size_t dst_idx = (dst_row * size_t(uint(num_taps)) + size_t(uint(tap_slot))) * size_t(dim) + size_t(j);
out[dst_idx] = bfloat16_t(val);

#else
#error "qwen4_taps.metal requires a QWEN4_TAP_* variant macro"
#endif
