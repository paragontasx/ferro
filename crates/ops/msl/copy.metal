// copy: written for hivengine. A bit copy on unsigned words of the element's width,
// or 128-bit uint4 bursts when vec4 != 0 (16-byte aligned offsets and byte length; uniform).
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
if (vec4 != 0u) {
  reinterpret_cast<device uint4*>(out)[i] = reinterpret_cast<const device uint4*>(x)[i];
} else {
  out[i] = x[i];
}
