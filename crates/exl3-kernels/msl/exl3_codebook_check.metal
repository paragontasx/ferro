// Codebook exhaustive 65,536-entry check kernel.
// Template params: CB (0=mul1, 1=mcg, 2=mul1_e4m3, 3=mcg_e4m3)
// Inputs: none
// Outputs: out_f16 (U16 [65536]), out_e4m3 (U8 [65536])
// Launch: grid = [65536, 1, 1], group = [256, 1, 1]

const uint cw = thread_position_in_grid.x;
if (cw < 65536u) {
  const half v = exl3_decode_cw_f16<CB>(cw);
  out_f16[cw] = as_type<ushort>(v);
  out_e4m3[cw] = exl3_decode_cw_e4m3<CB>(cw);
}
