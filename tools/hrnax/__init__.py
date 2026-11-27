"""HR-NAX (`hrnax-v1`) offline PTQ quantizer, calibration, pack writer, and KL evaluator.

Built from scratch for `hivengine` (Inkling 2 Mini HR-NAX).
Core math and packing run in pure Python stdlib (matching `crates/hrnax-ref` byte-for-byte),
with vectorized NumPy and PyTorch (CPU/CUDA) backends for full-model PTQ and evaluation.
"""

from __future__ import annotations

from .rotation import (
    DEFAULT_SIGN_SEED,
    HAD_BLOCK,
    SplitMix64,
    fnv1a_64,
    full_row_inv_rotate_py,
    full_row_rotate_py,
    fwht_py,
    rms_hfull_f16_py,
    rms_hfull_py,
    rms_norm_py,
    row_mid_riser_scalar_py,
    tensor_signs_py,
)
from .quant import (
    decode_f16_le_py,
    dequant_row_i4_py,
    dequant_row_i8_py,
    encode_f16_le_py,
    f16_round_py,
    matmul_row_f64_py,
    pack_i4_le_py,
    pack_u2_le_py,
    quantize_row_i4_clipped_py,
    quantize_row_i4_py,
    quantize_row_i8_py,
    unpack_i4_le_py,
    unpack_u2_le_py,
)

__all__ = [
    "DEFAULT_SIGN_SEED",
    "HAD_BLOCK",
    "SplitMix64",
    "decode_f16_le_py",
    "dequant_row_i4_py",
    "dequant_row_i8_py",
    "encode_f16_le_py",
    "f16_round_py",
    "fnv1a_64",
    "full_row_inv_rotate_py",
    "full_row_rotate_py",
    "fwht_py",
    "matmul_row_f64_py",
    "pack_i4_le_py",
    "pack_u2_le_py",
    "quantize_row_i4_clipped_py",
    "quantize_row_i4_py",
    "quantize_row_i8_py",
    "rms_hfull_f16_py",
    "rms_hfull_py",
    "rms_norm_py",
    "row_mid_riser_scalar_py",
    "tensor_signs_py",
    "unpack_i4_le_py",
    "unpack_u2_le_py",
]
