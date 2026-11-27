// copy: written for hivengine. A bit copy on unsigned words of the element's width.
const uint i = thread_position_in_grid.x;
if (i >= uint(n)) return;
out[i] = x[i];
