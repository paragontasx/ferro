"""Inkling 2 Mini clean-room HR-NAX v3 PTQ (`Speed v1.5`, drop-in `hrnax-v4`, `13.79 GiB`).

Ports all four zero-runtime-cost v3 PTQ upgrades to Inkling 2 Mini's 3-stage sequential +
`loop_refit` topology (`L0..5 -> L6..17 -> loop_refit -> L18..23 + Zipf 16,384 T8 / 184,640 T4`
head, `BF16` embed default or optional `--int8-embed` for Track B `B0-i8`):
  1. Cauchy-Schwarz equilibration `heq` (`alpha=0.25`, plus `--eq-mode auto|heq|smoothquant`
     with automatic 4-layer A/B on `L0,L6,L12,L23` `alpha=0.25` vs `0.50`).
  2. Route-weight-squared (`g^2`) per-expert Hessians `H_e = sum_t g_{t,e}^2 x_t x_t^T`
     with Kish `n_eff = (sum g^2)^2 / sum g^4` adapted Cholesky damping.
  3. Stage-2 post-quantization `H_down` propagation inside every MoE layer AND inside
     `loop_refit`: quantize `gate_up` on `g^2 H_gu`, push calibration tokens through the
     already-quantized `gate_up` + Inkling `softcap_swiglu(gate_cap=4.0, up_cap=25.0)`
     to collect real shifted `g^2 H_down` + Kish `n_eff`, then quantize `down`.
  4. Offline closed-form FP64 Cholesky `hrq_su` polish per shared-`su` group (`gate_up`,
     `down`, attention input groups, Zipf head) with backtracking `{1.0, 0.5, 0.25}`,
     strict F16 monotonicity guard, and final `hrq_s` refit.
  5. Blackwell branchless zero-sync FP32 batched GPTQ/CD/refit with O(1) normalized
     `H`/`H_inv` while keeping Cholesky inverse and quadratic `su` solve in exact FP64.
  6. Atomic per-layer checkpointing (`layer_{l:02d}.pt`) to Drive for 6h-cap resumability,
     exact verified `hrnax-v4` sharded pack export (`SHA256SUMS.txt`, zero `._*`), and
     pure-Python / NumPy / PyTorch reference pack/unpack helpers for `T6`, `T5`, `T3`, `T2`.

Standalone CLI: `python3 -m tools.hrnax.inkling2_v3_ptq --help`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .inkling2_source import (
    SafetensorsStore,
    dequantize_native_expert_chunk_torch,
    is_full_layer,
    is_looped_layer,
    load_config,
    visit_schedule,
)
from .pack_writer import (
    AUX_FILES_TO_COPY,
    GIB,
    ShardedSafetensorsWriter,
    _write_sha256sums,
    build_quantization_config,
    compute_resident_budget,
    inkling2_zipf_pinned_ids,
    verify_hrnax_pack,
)
from .quant import (
    MIN_SCALE_F16,
    _sanitize_scale_f16_py,
    build_zipf_vocab_perm,
    f16_round_py,
    mid_riser_quant_scalar_py,
    optimize_gha_signs_batch_torch,
    pack_i4_le_np,
    pack_i4_le_py,
    pack_i4_le_torch,
    pack_u2_le_py,
    quantize_embed_int8_torch,
    sanitize_scales_f16_np,
    sanitize_scales_f16_torch,
    unpack_i4_le_np,
    unpack_i4_le_py,
    unpack_i4_le_torch,
    unpack_u2_le_py,
    validate_vocab_perm_py,
)
from .rotation import (
    DEFAULT_SIGN_SEED,
    full_row_inv_rotate_np,
    full_row_inv_rotate_py,
    full_row_inv_rotate_torch,
    full_row_rotate_np,
    full_row_rotate_py,
    full_row_rotate_torch,
    tensor_signs_np,
    tensor_signs_py,
    tensor_signs_torch,
)

DEFAULT_GATE_CAP = 4.0
DEFAULT_UP_CAP = 25.0
DEFAULT_EQ_AB_LAYERS: Tuple[int, ...] = (0, 6, 12, 23)
DEFAULT_ZIPF_HEAD_T8_ROWS = 16_384

# Mid-riser signed integer tier bounds: (q_min, q_max, max_level)
TIER_Q_BOUNDS: Dict[str, Tuple[int, int, float]] = {
    "t8": (-128, 127, 127.5),
    "t6": (-32, 31, 31.5),
    "t5": (-16, 15, 15.5),
    "t4": (-8, 7, 7.5),
    "t3": (-4, 3, 3.5),
    "t2": (-2, 1, 1.5),
}


# ---------------------------------------------------------------------------
# Atomic File I/O Helpers (Drive-Safe Resumability, Zero `._*` Sidecars)
# ---------------------------------------------------------------------------


def atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    """Atomically write JSON via same-directory temp file + `os.fsync` + `os.replace`."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, abs_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def save_layer_checkpoint_atomic(path: str, payload: Dict[str, Any]) -> None:
    """Atomically save a per-layer PTQ checkpoint (`layer_{l:02d}.pt`) to Drive."""
    import torch

    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp-", suffix=".pt", dir=parent or ".")
    os.close(fd)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, abs_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def strip_appledouble_files(root_dir: str) -> int:
    """Remove any macOS `._*` AppleDouble sidecar files before pack verification/checksums."""
    removed = 0
    for cur, _, files in os.walk(root_dir):
        for fn in files:
            if fn.startswith("._"):
                os.unlink(os.path.join(cur, fn))
                removed += 1
    return removed


# ---------------------------------------------------------------------------
# Pure-Python Reference Pack/Unpack & Quantization for T6, T5, T3, T2 (Zero Deps)
# ---------------------------------------------------------------------------


def _div_rem_euclid_4(q6: int) -> Tuple[int, int]:
    """Split `q6 in [-32, 31]` into `(q_hi in [-8, 7], q_lo in [0, 3])` with `q6 == 4*q_hi + q_lo`."""
    lo = q6 & 3
    hi = (q6 - lo) >> 2
    return hi, lo


def _div_rem_euclid_2(q: int) -> Tuple[int, int]:
    """Split signed int `q` into `(q_hi, q_lo in {0, 1})` with `q == 2*q_hi + q_lo`."""
    lo = q & 1
    hi = (q - lo) >> 1
    return hi, lo


def pack_u1_le_py(qs: Sequence[int]) -> bytes:
    """Pack 1-bit unsigned ints (`{0, 1}`), 8 per byte LSB-first."""
    if len(qs) % 8 != 0:
        raise ValueError("pack_u1_le_py requires length divisible by 8")
    out = bytearray(len(qs) // 8)
    for i in range(0, len(qs), 8):
        b = 0
        for bit in range(8):
            v = int(qs[i + bit])
            if v not in (0, 1):
                raise ValueError(f"out of uint1 range: {v}")
            b |= v << bit
        out[i >> 3] = b
    return bytes(out)


def unpack_u1_le_py(raw: bytes) -> List[int]:
    """Unpack 1-bit unsigned ints (`{0, 1}`), 8 per byte LSB-first."""
    out: List[int] = []
    for b in raw:
        for bit in range(8):
            out.append((b >> bit) & 1)
    return out


def pack_i2_le_py(qs: Sequence[int]) -> bytes:
    """Pack signed 2-bit two's-complement ints (`[-2, 1]`), 4 per byte LSB-first."""
    if len(qs) % 4 != 0:
        raise ValueError("pack_i2_le_py requires length divisible by 4")
    out = bytearray(len(qs) // 4)
    for i in range(0, len(qs), 4):
        b = 0
        for lane in range(4):
            v = int(qs[i + lane])
            if not (-2 <= v <= 1):
                raise ValueError(f"out of int2 range [-2, 1]: {v}")
            b |= (v & 3) << (2 * lane)
        out[i >> 2] = b
    return bytes(out)


def unpack_i2_le_py(raw: bytes) -> List[int]:
    """Unpack signed 2-bit two's-complement ints (`[-2, 1]`), 4 per byte LSB-first."""
    out: List[int] = []
    for b in raw:
        for lane in range(4):
            u = (b >> (2 * lane)) & 3
            out.append(u - 4 if u >= 2 else u)
    return out


def pack_t6_le_py(q6: Sequence[int]) -> Tuple[bytes, bytes]:
    """Pack signed `T6` `q6 in [-32, 31]` as `(w_hi i4, w_lo u2)` where `q6 = 4*q_hi + q_lo`."""
    if len(q6) % 4 != 0:
        raise ValueError("pack_t6_le_py requires length divisible by 4")
    q_hi: List[int] = []
    q_lo: List[int] = []
    for v in q6:
        iv = int(v)
        if not (-32 <= iv <= 31):
            raise ValueError(f"out of T6 range [-32, 31]: {iv}")
        hi, lo = _div_rem_euclid_4(iv)
        q_hi.append(hi)
        q_lo.append(lo)
    return pack_i4_le_py(q_hi), pack_u2_le_py(q_lo)


def unpack_t6_le_py(w_hi: bytes, w_lo: bytes) -> List[int]:
    """Unpack `T6` `(w_hi i4, w_lo u2)` into signed ints `q6 = 4*q_hi + q_lo in [-32, 31]`."""
    if len(w_hi) != 2 * len(w_lo):
        raise ValueError("unpack_t6_le_py requires len(w_hi) == 2 * len(w_lo)")
    hi = unpack_i4_le_py(w_hi)
    lo = unpack_u2_le_py(w_lo)
    return [(h << 2) | l for h, l in zip(hi, lo)]


def quantize_row_t6_py(w: Sequence[float], n: int, k: int) -> Tuple[List[int], List[float]]:
    """Pure-Python per-row mid-riser `T6` (`q6 in [-32, 31]`, `w_hat = s * (q6 + 0.5)`)."""
    if len(w) != n * k:
        raise ValueError("shape mismatch in quantize_row_t6_py")
    qs: List[int] = []
    scales: List[float] = []
    for r in range(n):
        row = w[r * k : (r + 1) * k]
        max_abs = max((abs(v) for v in row), default=0.0)
        s = _sanitize_scale_f16_py(1.0 if max_abs == 0.0 else max_abs / 31.5)
        scales.append(s)
        for v in row:
            qs.append(mid_riser_quant_scalar_py(v, s, -32, 31))
    return qs, scales


def pack_t5_le_py(q5: Sequence[int]) -> Tuple[bytes, bytes]:
    """Pack signed `T5` `q5 in [-16, 15]` (`4b+1b` zero LUT) as `(w_hi i4, w_lo u1)` (`2*q_hi + q_lo`)."""
    if len(q5) % 8 != 0:
        raise ValueError("pack_t5_le_py requires length divisible by 8")
    q_hi: List[int] = []
    q_lo: List[int] = []
    for v in q5:
        iv = int(v)
        if not (-16 <= iv <= 15):
            raise ValueError(f"out of T5 range [-16, 15]: {iv}")
        hi, lo = _div_rem_euclid_2(iv)
        q_hi.append(hi)
        q_lo.append(lo)
    return pack_i4_le_py(q_hi), pack_u1_le_py(q_lo)


def unpack_t5_le_py(w_hi: bytes, w_lo: bytes) -> List[int]:
    """Unpack `T5` `(w_hi i4, w_lo u1)` into signed ints `q5 = 2*q_hi + q_lo in [-16, 15]`."""
    if len(w_hi) != 4 * len(w_lo):
        raise ValueError("unpack_t5_le_py requires len(w_hi) == 4 * len(w_lo)")
    hi = unpack_i4_le_py(w_hi)
    lo = unpack_u1_le_py(w_lo)
    return [(h << 1) | l for h, l in zip(hi, lo)]


def quantize_row_t5_py(w: Sequence[float], n: int, k: int) -> Tuple[List[int], List[float]]:
    """Pure-Python per-row mid-riser `T5` (`q5 in [-16, 15]`, `w_hat = s * (q5 + 0.5)`)."""
    if len(w) != n * k:
        raise ValueError("shape mismatch in quantize_row_t5_py")
    qs: List[int] = []
    scales: List[float] = []
    for r in range(n):
        row = w[r * k : (r + 1) * k]
        max_abs = max((abs(v) for v in row), default=0.0)
        s = _sanitize_scale_f16_py(1.0 if max_abs == 0.0 else max_abs / 15.5)
        scales.append(s)
        for v in row:
            qs.append(mid_riser_quant_scalar_py(v, s, -16, 15))
    return qs, scales


def pack_t3_le_py(q3: Sequence[int]) -> Tuple[bytes, bytes]:
    """Pack signed `T3` `q3 in [-4, 3]` (`2b+1b` zero LUT) as `(w_hi i2, w_lo u1)` (`2*q_hi + q_lo`)."""
    if len(q3) % 8 != 0:
        raise ValueError("pack_t3_le_py requires length divisible by 8")
    q_hi: List[int] = []
    q_lo: List[int] = []
    for v in q3:
        iv = int(v)
        if not (-4 <= iv <= 3):
            raise ValueError(f"out of T3 range [-4, 3]: {iv}")
        hi, lo = _div_rem_euclid_2(iv)
        q_hi.append(hi)
        q_lo.append(lo)
    return pack_i2_le_py(q_hi), pack_u1_le_py(q_lo)


def unpack_t3_le_py(w_hi: bytes, w_lo: bytes) -> List[int]:
    """Unpack `T3` `(w_hi i2, w_lo u1)` into signed ints `q3 = 2*q_hi + q_lo in [-4, 3]`."""
    if len(w_hi) != 2 * len(w_lo):
        raise ValueError("unpack_t3_le_py requires len(w_hi) == 2 * len(w_lo)")
    hi = unpack_i2_le_py(w_hi)
    lo = unpack_u1_le_py(w_lo)
    return [(h << 1) | l for h, l in zip(hi, lo)]


def quantize_row_t3_py(w: Sequence[float], n: int, k: int) -> Tuple[List[int], List[float]]:
    """Pure-Python per-row mid-riser `T3` (8 levels `[-4..3]`, `w_hat = s * (q3 + 0.5)`)."""
    if len(w) != n * k:
        raise ValueError("shape mismatch in quantize_row_t3_py")
    qs: List[int] = []
    scales: List[float] = []
    for r in range(n):
        row = w[r * k : (r + 1) * k]
        max_abs = max((abs(v) for v in row), default=0.0)
        s = _sanitize_scale_f16_py(1.0 if max_abs == 0.0 else max_abs / 3.5)
        scales.append(s)
        for v in row:
            qs.append(mid_riser_quant_scalar_py(v, s, -4, 3))
    return qs, scales


def pack_t2_le_py(q_u2: Sequence[int]) -> bytes:
    """Pack unsigned `T2` codes `q_u2 in [0, 3]` (levels `(q_u2 - 1.5) * s`), 4 per byte."""
    return pack_u2_le_py(q_u2)


def unpack_t2_le_py(raw: bytes) -> List[int]:
    """Unpack unsigned `T2` codes `q_u2 in [0, 3]` (levels `(q_u2 - 1.5) * s`)."""
    return unpack_u2_le_py(raw)


def quantize_row_t2_py(w: Sequence[float], n: int, k: int) -> Tuple[List[int], List[float]]:
    """Pure-Python per-row mid-riser `T2`: returns `(q_u2 in [0..3], scales)` with `w_hat = s * (q_u2 - 1.5)`."""
    if len(w) != n * k:
        raise ValueError("shape mismatch in quantize_row_t2_py")
    qs: List[int] = []
    scales: List[float] = []
    for r in range(n):
        row = w[r * k : (r + 1) * k]
        max_abs = max((abs(v) for v in row), default=0.0)
        s = _sanitize_scale_f16_py(1.0 if max_abs == 0.0 else max_abs / 1.5)
        scales.append(s)
        for v in row:
            q_signed = mid_riser_quant_scalar_py(v, s, -2, 1)
            qs.append(q_signed + 2)
    return qs, scales


def dequant_row_t2_py(q_u2: Sequence[int], scales: Sequence[float], n: int, k: int) -> List[float]:
    """Pure-Python `T2` dequantizer: `w_hat[r, c] = scales[r] * (q_u2[r, c] - 1.5)`."""
    if len(q_u2) != n * k or len(scales) != n:
        raise ValueError("shape mismatch in dequant_row_t2_py")
    out: List[float] = []
    for r in range(n):
        s = float(scales[r])
        base = r * k
        for c in range(k):
            out.append(s * (float(q_u2[base + c]) - 1.5))
    return out


# ---------------------------------------------------------------------------
# NumPy & PyTorch Pack/Unpack Helpers for T6, T5, T3, T2
# ---------------------------------------------------------------------------


def pack_u2_le_np(q_u2: Any) -> Any:
    import numpy as np

    arr = np.asarray(q_u2, dtype=np.uint8)
    if arr.shape[-1] % 4 != 0:
        raise ValueError(f"pack_u2_le_np requires last dim % 4 == 0, got {arr.shape}")
    if arr.size > 0 and int(arr.max()) > 3:
        raise ValueError("pack_u2_le_np values must be in [0, 3]")
    return (
        arr[..., 0::4]
        | (arr[..., 1::4] << np.uint8(2))
        | (arr[..., 2::4] << np.uint8(4))
        | (arr[..., 3::4] << np.uint8(6))
    ).astype(np.uint8)


def unpack_u2_le_np(packed: Any) -> Any:
    import numpy as np

    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty((*p.shape[:-1], p.shape[-1] * 4), dtype=np.uint8)
    out[..., 0::4] = p & np.uint8(3)
    out[..., 1::4] = (p >> np.uint8(2)) & np.uint8(3)
    out[..., 2::4] = (p >> np.uint8(4)) & np.uint8(3)
    out[..., 3::4] = (p >> np.uint8(6)) & np.uint8(3)
    return out


def pack_u1_le_np(q_u1: Any) -> Any:
    import numpy as np

    arr = np.asarray(q_u1, dtype=np.uint8)
    if arr.shape[-1] % 8 != 0:
        raise ValueError(f"pack_u1_le_np requires last dim % 8 == 0, got {arr.shape}")
    if arr.size > 0 and int(arr.max()) > 1:
        raise ValueError("pack_u1_le_np values must be in {0, 1}")
    out = np.zeros((*arr.shape[:-1], arr.shape[-1] // 8), dtype=np.uint8)
    for bit in range(8):
        out |= arr[..., bit::8] << np.uint8(bit)
    return out


def unpack_u1_le_np(packed: Any) -> Any:
    import numpy as np

    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty((*p.shape[:-1], p.shape[-1] * 8), dtype=np.uint8)
    for bit in range(8):
        out[..., bit::8] = (p >> np.uint8(bit)) & np.uint8(1)
    return out


def pack_i2_le_np(q_i2: Any) -> Any:
    import numpy as np

    arr = np.asarray(q_i2, dtype=np.int8)
    if arr.shape[-1] % 4 != 0:
        raise ValueError(f"pack_i2_le_np requires last dim % 4 == 0, got {arr.shape}")
    if arr.size > 0 and (int(arr.min()) < -2 or int(arr.max()) > 1):
        raise ValueError("pack_i2_le_np values must be in [-2, 1]")
    u = arr.view(np.uint8) & np.uint8(3)
    return pack_u2_le_np(u)


def unpack_i2_le_np(packed: Any) -> Any:
    import numpy as np

    u = unpack_u2_le_np(packed).astype(np.int8)
    return ((u << np.int8(6)) >> np.int8(6)).astype(np.int8)


def pack_t6_le_np(q6: Any) -> Tuple[Any, Any]:
    import numpy as np

    q = np.asarray(q6, dtype=np.int16)
    if q.size > 0 and (int(q.min()) < -32 or int(q.max()) > 31):
        raise ValueError("pack_t6_le_np requires q6 in [-32, 31]")
    q_lo = (q & 3).astype(np.uint8)
    q_hi = ((q - q_lo.astype(np.int16)) >> 2).astype(np.int8)
    return pack_i4_le_np(q_hi), pack_u2_le_np(q_lo)


def unpack_t6_le_np(w_hi: Any, w_lo: Any) -> Any:
    import numpy as np

    hi = unpack_i4_le_np(w_hi).astype(np.int8)
    lo = unpack_u2_le_np(w_lo).astype(np.int8)
    return ((hi << np.int8(2)) | lo).astype(np.int8)


def pack_t5_le_np(q5: Any) -> Tuple[Any, Any]:
    import numpy as np

    q = np.asarray(q5, dtype=np.int16)
    if q.size > 0 and (int(q.min()) < -16 or int(q.max()) > 15):
        raise ValueError("pack_t5_le_np requires q5 in [-16, 15]")
    q_lo = (q & 1).astype(np.uint8)
    q_hi = ((q - q_lo.astype(np.int16)) >> 1).astype(np.int8)
    return pack_i4_le_np(q_hi), pack_u1_le_np(q_lo)


def unpack_t5_le_np(w_hi: Any, w_lo: Any) -> Any:
    import numpy as np

    hi = unpack_i4_le_np(w_hi).astype(np.int8)
    lo = unpack_u1_le_np(w_lo).astype(np.int8)
    return ((hi << np.int8(1)) | lo).astype(np.int8)


def pack_t3_le_np(q3: Any) -> Tuple[Any, Any]:
    import numpy as np

    q = np.asarray(q3, dtype=np.int16)
    if q.size > 0 and (int(q.min()) < -4 or int(q.max()) > 3):
        raise ValueError("pack_t3_le_np requires q3 in [-4, 3]")
    q_lo = (q & 1).astype(np.uint8)
    q_hi = ((q - q_lo.astype(np.int16)) >> 1).astype(np.int8)
    return pack_i2_le_np(q_hi), pack_u1_le_np(q_lo)


def unpack_t3_le_np(w_hi: Any, w_lo: Any) -> Any:
    import numpy as np

    hi = unpack_i2_le_np(w_hi).astype(np.int8)
    lo = unpack_u1_le_np(w_lo).astype(np.int8)
    return ((hi << np.int8(1)) | lo).astype(np.int8)


def pack_t2_le_np(q_u2: Any) -> Any:
    return pack_u2_le_np(q_u2)


def unpack_t2_le_np(packed: Any) -> Any:
    return unpack_u2_le_np(packed)


def pack_u2_le_torch(q_u2: Any) -> Any:
    import torch

    a = q_u2.to(torch.uint8)
    return (
        a[..., 0::4] | (a[..., 1::4] << 2) | (a[..., 2::4] << 4) | (a[..., 3::4] << 6)
    ).contiguous()


def unpack_u2_le_torch(packed: Any) -> Any:
    import torch

    p = packed.to(torch.uint8)
    out = torch.empty((*p.shape[:-1], p.shape[-1] * 4), dtype=torch.uint8, device=p.device)
    out[..., 0::4] = p & 3
    out[..., 1::4] = (p >> 2) & 3
    out[..., 2::4] = (p >> 4) & 3
    out[..., 3::4] = (p >> 6) & 3
    return out


def pack_t6_le_torch(q6: Any) -> Tuple[Any, Any]:
    import torch

    q = q6.to(torch.int16)
    q_lo = (q & 3).to(torch.uint8)
    q_hi = ((q - q_lo.to(torch.int16)) >> 2).to(torch.int8)
    return pack_i4_le_torch(q_hi), pack_u2_le_torch(q_lo)


def unpack_t6_le_torch(w_hi: Any, w_lo: Any) -> Any:
    import torch

    hi = unpack_i4_le_torch(w_hi).to(torch.int16)
    lo = unpack_u2_le_torch(w_lo).to(torch.int16)
    return (hi * 4 + lo).to(torch.int8)


def pack_t5_le_torch(q5: Any) -> Tuple[Any, Any]:
    import torch

    q = q5.to(torch.int16)
    q_lo = (q & 1).to(torch.uint8)
    q_hi = ((q - q_lo.to(torch.int16)) >> 1).to(torch.int8)
    w_hi = pack_i4_le_torch(q_hi)
    w_lo = torch.zeros((*q_lo.shape[:-1], q_lo.shape[-1] // 8), dtype=torch.uint8, device=q5.device)
    for bit in range(8):
        w_lo |= q_lo[..., bit::8] << bit
    return w_hi, w_lo.contiguous()


def unpack_t5_le_torch(w_hi: Any, w_lo: Any) -> Any:
    import torch

    hi = unpack_i4_le_torch(w_hi).to(torch.int16)
    p = w_lo.to(torch.uint8)
    lo = torch.empty((*p.shape[:-1], p.shape[-1] * 8), dtype=torch.int16, device=p.device)
    for bit in range(8):
        lo[..., bit::8] = ((p >> bit) & 1).to(torch.int16)
    return (hi * 2 + lo).to(torch.int8)


def pack_t3_le_torch(q3: Any) -> Tuple[Any, Any]:
    import torch

    q = q3.to(torch.int16)
    q_lo = (q & 1).to(torch.uint8)
    q_hi = ((q - q_lo.to(torch.int16)) >> 1).to(torch.int8)
    w_hi = pack_u2_le_torch(q_hi.view(torch.uint8) & 3)
    w_lo = torch.zeros((*q_lo.shape[:-1], q_lo.shape[-1] // 8), dtype=torch.uint8, device=q3.device)
    for bit in range(8):
        w_lo |= q_lo[..., bit::8] << bit
    return w_hi, w_lo.contiguous()


def unpack_t3_le_torch(w_hi: Any, w_lo: Any) -> Any:
    import torch

    hi_u = unpack_u2_le_torch(w_hi).to(torch.int8)
    hi = ((hi_u << 6) >> 6).to(torch.int16)
    p = w_lo.to(torch.uint8)
    lo = torch.empty((*p.shape[:-1], p.shape[-1] * 8), dtype=torch.int16, device=p.device)
    for bit in range(8):
        lo[..., bit::8] = ((p >> bit) & 1).to(torch.int16)
    return (hi * 2 + lo).to(torch.int8)


def pack_t2_le_torch(q_signed_or_u2: Any, signed_input: bool = False) -> Any:
    """Pack `T2` codes into `uint8 [..., K/4]`. When `signed_input=True`, converts `[-2..1]` -> `[0..3]`."""
    import torch

    u = (q_signed_or_u2.to(torch.int16) + 2).to(torch.uint8) if signed_input else q_signed_or_u2.to(torch.uint8)
    return pack_u2_le_torch(u)


def unpack_t2_le_torch(packed: Any, as_signed: bool = False) -> Any:
    """Unpack `T2` codes -> `uint8 [0..3]` (default) or `int8 [-2..1]` (where `q + 0.5 == u - 1.5`)."""
    import torch

    u = unpack_u2_le_torch(packed)
    return (u.to(torch.int8) - 2) if as_signed else u


# ---------------------------------------------------------------------------
# Pure-Python v3 PTQ Math Oracles (Zero Third-Party Dependencies)
# ---------------------------------------------------------------------------


def softcap_swiglu_scalar_py(g: float, u: float, gate_cap: float = DEFAULT_GATE_CAP, up_cap: float = DEFAULT_UP_CAP) -> float:
    """Exact Inkling 2 Mini MoE activation: `tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25`."""
    gc = max(-60.0, min(60.0, float(g)))
    sig = (1.0 / (1.0 + math.exp(-gc))) if gc >= 0.0 else (math.exp(gc) / (1.0 + math.exp(gc)))
    return (
        math.tanh(float(g) / float(gate_cap))
        * float(gate_cap)
        * sig
        * math.tanh(float(u) / float(up_cap))
        * float(up_cap)
    )


def kish_adapted_damp(
    base_damp: float = 0.01,
    kish_neff: Optional[float] = None,
    ref_neff: float = 256.0,
    max_mult: float = 10.0,
) -> float:
    """Adapt GPTQ Cholesky Tikhonov damping inversely with `sqrt(Kish n_eff)` for cold experts."""
    if kish_neff is None or not math.isfinite(float(kish_neff)):
        return float(base_damp)
    ratio = math.sqrt(max(1.0, float(ref_neff)) / max(float(kish_neff), 1.0))
    mult = min(max(1.0, ratio), float(max_mult))
    return float(base_damp) * mult


def accumulate_g2_hessian_py(
    x_rows: Sequence[Sequence[float]],
    router_weights: Sequence[float],
) -> Tuple[List[List[float]], float, float, float]:
    """Pure-Python exact `H_e = sum_t g_{t,e}^2 x_t x_t^T` and Kish `n_eff = (sum g^2)^2 / sum g^4`."""
    if len(x_rows) != len(router_weights):
        raise ValueError("x_rows length must match router_weights length")
    if not x_rows:
        return [], 0.0, 0.0, 0.0
    k = len(x_rows[0])
    h = [[0.0] * k for _ in range(k)]
    sum_g2 = 0.0
    sum_g4 = 0.0
    for row, g_raw in zip(x_rows, router_weights):
        if len(row) != k:
            raise ValueError("inconsistent row width in accumulate_g2_hessian_py")
        g = float(g_raw)
        g2 = g * g
        sum_g2 += g2
        sum_g4 += g2 * g2
        for i in range(k):
            xi = float(row[i]) * g2
            hi = h[i]
            for j in range(k):
                hi[j] += xi * float(row[j])
    kish_neff = (sum_g2 * sum_g2) / max(sum_g4, 1e-30) if sum_g4 > 0.0 else 0.0
    return h, sum_g2, sum_g4, kish_neff


def stage2_propagate_h_down_py(
    x_rows: Sequence[Sequence[float]],
    router_weights: Sequence[float],
    gu_w_hat_interleaved: Sequence[Sequence[float]],
    gate_cap: float = DEFAULT_GATE_CAP,
    up_cap: float = DEFAULT_UP_CAP,
) -> Tuple[List[List[float]], float, float, float]:
    """Pure-Python Stage-2 post-quantization `H_down` propagation through quantized `gate_up` + `softcap_swiglu`."""
    if not x_rows:
        return [], 0.0, 0.0, 0.0
    n_gu = len(gu_w_hat_interleaved)
    if n_gu % 2 != 0:
        raise ValueError("gu_w_hat_interleaved must have even number of rows (2 * inter)")
    inter = n_gu // 2
    mid_rows: List[List[float]] = []
    for x in x_rows:
        mid_t: List[float] = []
        for idx in range(inter):
            w_g = gu_w_hat_interleaved[2 * idx]
            w_u = gu_w_hat_interleaved[2 * idx + 1]
            g_val = sum(float(xv) * float(wv) for xv, wv in zip(x, w_g))
            u_val = sum(float(xv) * float(wv) for xv, wv in zip(x, w_u))
            mid_t.append(softcap_swiglu_scalar_py(g_val, u_val, gate_cap=gate_cap, up_cap=up_cap))
        mid_rows.append(mid_t)
    return accumulate_g2_hessian_py(mid_rows, router_weights)


def compute_equilibration_su_py(
    weights_list: Sequence[Sequence[Sequence[float]]],
    h_diag: Sequence[float],
    mode: str = "heq",
    alpha: Optional[float] = None,
    seed: int = DEFAULT_SIGN_SEED,
    tensor_name: str = "group",
) -> Tuple[List[float], List[float]]:
    """Pure-Python pre-rotation equilibration (`heq` Cauchy-Schwarz `alpha=0.25` vs `smoothquant` `alpha=0.50`).

    Returns `(su_inv_f16, su_exact)` where `x_rot = Q(x * su_inv_f16)` and `W_rot = Q(W * su_exact)`.
    """
    k = len(h_diag)
    if k == 0:
        raise ValueError("h_diag must be non-empty")
    hd = [max(float(v), 1e-12) for v in h_diag]
    w_sq = [0.0] * k
    w_max = [0.0] * k
    n_tot = 0
    for mat in weights_list:
        for row in mat:
            if len(row) != k:
                raise ValueError(f"weight row width {len(row)} != {k}")
            for c, val in enumerate(row):
                fv = float(val)
                w_sq[c] += fv * fv
                av = abs(fv)
                if av > w_max[c]:
                    w_max[c] = av
            n_tot += 1
    denom_n = float(max(1, n_tot))
    w_mean_sq = [max(s / denom_n, 1e-12) for s in w_sq]
    w_max = [max(m, 1e-12) for m in w_max]

    mode_l = str(mode).lower()
    if mode_l == "heq":
        a = 0.25 if alpha is None else float(alpha)
        raw_mag = [(w_mean_sq[c] / hd[c]) ** a for c in range(k)]
    elif mode_l == "smoothquant":
        a = 0.50 if alpha is None else float(alpha)
        raw_mag = [(w_max[c] / math.sqrt(hd[c])) ** a for c in range(k)]
    else:
        raise ValueError(f"unknown equilibration mode {mode!r}")

    log_mean = sum(math.log(max(m, 1e-12)) for m in raw_mag) / float(k)
    gmean = math.exp(log_mean)
    mag = [min(10.0, max(0.1, m / gmean)) for m in raw_mag]
    signs = tensor_signs_py(tensor_name, k, seed=seed)

    su_inv_f16: List[float] = []
    su_exact: List[float] = []
    for sgn, m in zip(signs, mag):
        val_f16 = f16_round_py(sgn * m)
        if (not math.isfinite(val_f16)) or abs(val_f16) < MIN_SCALE_F16:
            val_f16 = f16_round_py(sgn * 1.0)
        su_inv_f16.append(val_f16)
        su_exact.append(1.0 / val_f16)
    return su_inv_f16, su_exact


def _cholesky_solve_py(a_mat: Sequence[Sequence[float]], rhs: Sequence[float]) -> Optional[List[float]]:
    """Pure-Python FP64 Cholesky solve `A x = rhs` for symmetric positive-definite `A`."""
    k = len(rhs)
    chol = [[0.0] * k for _ in range(k)]
    for i in range(k):
        row_i = chol[i]
        for j in range(i + 1):
            s = float(a_mat[i][j])
            row_j = chol[j]
            for p in range(j):
                s -= row_i[p] * row_j[p]
            if i == j:
                if not math.isfinite(s) or s <= 0.0:
                    return None
                row_i[j] = math.sqrt(s)
            else:
                row_i[j] = s / row_j[j]
    y = [0.0] * k
    for i in range(k):
        s = float(rhs[i])
        row_i = chol[i]
        for p in range(i):
            s -= row_i[p] * y[p]
        y[i] = s / row_i[i]
    x = [0.0] * k
    for i in range(k - 1, -1, -1):
        s = y[i]
        for p in range(i + 1, k):
            s -= chol[p][i] * x[p]
        x[i] = s / chol[i][i]
    return x


def _group_hessian_loss_py(
    w_list: Sequence[Sequence[Sequence[float]]],
    m_list: Sequence[Sequence[Sequence[float]]],
    u_vec: Sequence[float],
    h_mat: Sequence[Sequence[float]],
) -> float:
    """Exact FP64 Hessian loss `sum_r tr((M_r diag(u) - W_r) H (M_r diag(u) - W_r)^T)`."""
    k = len(u_vec)
    loss = 0.0
    for w_r, m_r in zip(w_list, m_list):
        for w_row, m_row in zip(w_r, m_r):
            diff = [m_row[c] * u_vec[c] - w_row[c] for c in range(k)]
            for i in range(k):
                di = diff[i]
                if di == 0.0:
                    continue
                hi = h_mat[i]
                dot_hi = 0.0
                for j in range(k):
                    dot_hi += hi[j] * diff[j]
                loss += di * dot_hi
    return loss


def polish_hrq_su_cholesky_py(
    w_orig_list: Sequence[Sequence[Sequence[float]]],
    q_int_list: Sequence[Sequence[Sequence[int]]],
    s_f16_list: Sequence[Sequence[float]],
    su_inv_f16: Sequence[float],
    hessian: Sequence[Sequence[float]],
    damp_rel: float = 1e-3,
    backtrack_steps: Sequence[float] = (1.0, 0.5, 0.25),
    refit_s: bool = True,
    use_rotation: bool = True,
) -> Tuple[List[float], List[List[float]], float, float, float]:
    """Pure-Python closed-form FP64 Cholesky `hrq_su` polish with strict F16 monotonicity guard + `hrq_s` refit."""
    k = len(hessian)
    h = [[0.5 * (float(hessian[i][j]) + float(hessian[j][i])) for j in range(k)] for i in range(k)]
    u_cur = [f16_round_py(float(v)) for v in su_inv_f16]

    w_list = [[[float(v) for v in row] for row in mat] for mat in w_orig_list]
    s_list = [[f16_round_py(float(v)) for v in s] for s in s_f16_list]

    m0_list: List[List[List[float]]] = []
    for q_mat in q_int_list:
        m0_rows: List[List[float]] = []
        for q_row in q_mat:
            mid = [float(qv) + 0.5 for qv in q_row]
            if use_rotation and k % 128 == 0:
                m0_rows.append(full_row_inv_rotate_py(mid, k))
            else:
                m0_rows.append(mid)
        m0_list.append(m0_rows)

    m_list = [
        [[val * s_row for val in m0_row] for m0_row, s_row in zip(m0_mat, s_vec)]
        for m0_mat, s_vec in zip(m0_list, s_list)
    ]

    loss_before = _group_hessian_loss_py(w_list, m_list, u_cur, h)
    best_loss = loss_before
    best_u = list(u_cur)
    accepted_eta = 0.0

    mtm = [[0.0] * k for _ in range(k)]
    mtw = [[0.0] * k for _ in range(k)]
    for w_r, m_r in zip(w_list, m_list):
        for w_row, m_row in zip(w_r, m_r):
            for i in range(k):
                mi = m_row[i]
                mtm_i = mtm[i]
                mtw_i = mtw[i]
                for j in range(k):
                    mtm_i[j] += mi * m_row[j]
                    mtw_i[j] += mi * w_row[j]

    a_mat = [[0.5 * (mtm[i][j] * h[i][j] + mtm[j][i] * h[j][i]) for j in range(k)] for i in range(k)]
    b_vec = [sum(mtw[i][j] * h[i][j] for j in range(k)) for i in range(k)]
    diag_a = [max(a_mat[i][i], 1e-12) for i in range(k)]
    rhs = [b_vec[i] - sum(a_mat[i][j] * u_cur[j] for j in range(k)) for i in range(k)]

    delta_u: Optional[List[float]] = None
    for d_mult in (1.0, 10.0, 100.0):
        a_reg = [list(row) for row in a_mat]
        for i in range(k):
            a_reg[i][i] += (float(damp_rel) * d_mult) * diag_a[i]
        sol = _cholesky_solve_py(a_reg, rhs)
        if sol is not None and all(math.isfinite(v) for v in sol):
            delta_u = sol
            break

    if delta_u is not None:
        for eta in backtrack_steps:
            cand64 = [u_cur[i] + float(eta) * delta_u[i] for i in range(k)]
            if not all(math.isfinite(v) for v in cand64):
                continue
            cand_f16 = [f16_round_py(max(-65504.0, min(65504.0, v))) for v in cand64]
            if any((not math.isfinite(v)) or abs(v) < MIN_SCALE_F16 for v in cand_f16):
                continue
            cand_loss = _group_hessian_loss_py(w_list, m_list, cand_f16, h)
            if cand_loss < best_loss:
                best_loss = cand_loss
                best_u = cand_f16
                accepted_eta = float(eta)
                break

    best_scales = [list(s) for s in s_list]
    if refit_s:
        for r_idx, (w_r, m0_r, s_cur_vec) in enumerate(zip(w_list, m0_list, s_list)):
            new_s: List[float] = []
            for w_row, m0_row, s_cur in zip(w_r, m0_r, s_cur_vec):
                z_row = [m0_row[c] * best_u[c] for c in range(k)]
                zh = [sum(z_row[j] * h[j][c] for j in range(k)) for c in range(k)]
                num = sum(w_row[c] * zh[c] for c in range(k))
                den = max(sum(z_row[c] * zh[c] for c in range(k)), 1e-18)
                s_cand = _sanitize_scale_f16_py(num / den) if num > 0.0 else s_cur
                d_cur = [z_row[c] * s_cur - w_row[c] for c in range(k)]
                d_new = [z_row[c] * s_cand - w_row[c] for c in range(k)]
                l_cur = sum(d_cur[i] * sum(h[i][j] * d_cur[j] for j in range(k)) for i in range(k))
                l_new = sum(d_new[i] * sum(h[i][j] * d_new[j] for j in range(k)) for i in range(k))
                new_s.append(s_cand if l_new < l_cur else s_cur)
            best_scales[r_idx] = new_s

    m_fin = [
        [[val * s_row for val in m0_row] for m0_row, s_row in zip(m0_mat, s_vec)]
        for m0_mat, s_vec in zip(m0_list, best_scales)
    ]
    loss_after = _group_hessian_loss_py(w_list, m_fin, best_u, h)
    if loss_after > loss_before:
        return u_cur, s_list, loss_before, loss_before, 0.0
    return best_u, best_scales, loss_before, loss_after, accepted_eta


def choose_equilibration_winner(ab_candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Select the winning `(eq_mode, eq_alpha)` from a 4-layer A/B table (lowest score wins)."""
    if not ab_candidates:
        return {"eq_mode": "heq", "eq_alpha": 0.25, "score": 0.0, "reason": "default_heq_025"}
    valid = [c for c in ab_candidates if math.isfinite(float(c.get("score", math.inf)))]
    if not valid:
        return {"eq_mode": "heq", "eq_alpha": 0.25, "score": 0.0, "reason": "fallback_heq_025"}
    winner = min(valid, key=lambda c: (float(c["score"]), abs(float(c.get("eq_alpha", 0.25)) - 0.25)))
    return {
        "eq_mode": str(winner["eq_mode"]),
        "eq_alpha": float(winner["eq_alpha"]),
        "score": float(winner["score"]),
        "label": str(winner.get("label", f"{winner['eq_mode']}_a{winner['eq_alpha']:.2f}")),
    }


# ---------------------------------------------------------------------------
# NumPy & PyTorch v3 PTQ Core Primitives (Blackwell Zero-Sync Batched FP32)
# ---------------------------------------------------------------------------


def softcap_swiglu_torch(gu_out: Any, gate_cap: float = DEFAULT_GATE_CAP, up_cap: float = DEFAULT_UP_CAP) -> Any:
    """Exact Inkling 2 Mini MoE activation on GPU/CPU: `tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25`."""
    import torch

    g = gu_out[..., 0::2]
    u = gu_out[..., 1::2]
    return (
        torch.tanh(g / float(gate_cap))
        * float(gate_cap)
        * torch.sigmoid(g)
        * torch.tanh(u / float(up_cap))
        * float(up_cap)
    )


def accumulate_g2_hessian_np(x: Any, router_weights: Any) -> Tuple[Any, float, float, float]:
    """NumPy `H_e = sum_t g_{t,e}^2 x_t x_t^T` + Kish `n_eff = (sum g^2)^2 / sum g^4`."""
    import numpy as np

    x64 = np.asarray(x, dtype=np.float64)
    g = np.asarray(router_weights, dtype=np.float64).reshape(-1)
    if x64.ndim != 2 or x64.shape[0] != g.shape[0]:
        raise ValueError(f"x shape {x64.shape} mismatches router_weights shape {g.shape}")
    if x64.shape[0] == 0:
        return np.zeros((x64.shape[1], x64.shape[1]), dtype=np.float64), 0.0, 0.0, 0.0
    g2 = g * g
    sum_g2 = float(np.sum(g2))
    sum_g4 = float(np.sum(g2 * g2))
    kish_neff = (sum_g2 * sum_g2) / max(sum_g4, 1e-30) if sum_g4 > 0.0 else 0.0
    xg = x64 * g[:, None]
    return xg.T @ xg, sum_g2, sum_g4, float(kish_neff)


def stage2_propagate_h_down_np(
    x_e: Any,
    router_weights_e: Any,
    gu_w_hat_interleaved: Any,
    gate_cap: float = DEFAULT_GATE_CAP,
    up_cap: float = DEFAULT_UP_CAP,
) -> Tuple[Any, float, float, float]:
    """NumPy Stage-2 post-quantization `H_down` propagation using exact Inkling `softcap_swiglu`."""
    import numpy as np

    x64 = np.asarray(x_e, dtype=np.float64)
    w_gu = np.asarray(gu_w_hat_interleaved, dtype=np.float64)
    gu_out = x64 @ w_gu.T
    g = gu_out[:, 0::2]
    u = gu_out[:, 1::2]
    gc = np.clip(g, -60.0, 60.0)
    sig = np.where(gc >= 0.0, 1.0 / (1.0 + np.exp(-gc)), np.exp(gc) / (1.0 + np.exp(gc)))
    mid = (
        np.tanh(g / float(gate_cap))
        * float(gate_cap)
        * sig
        * np.tanh(u / float(up_cap))
        * float(up_cap)
    )
    return accumulate_g2_hessian_np(mid, router_weights_e)


def stage2_propagate_h_down_torch(
    x_e: Any,
    router_weights_e: Any,
    gu_w_rot_hat: Any,
    gu_su_f16: Any,
    gate_cap: float = DEFAULT_GATE_CAP,
    up_cap: float = DEFAULT_UP_CAP,
    act_f16: bool = True,
) -> Tuple[Any, float, float, float]:
    """GPU Stage-2 post-quantization `H_down` propagation through quantized `gate_up` + `softcap_swiglu`."""
    import torch

    dev = x_e.device
    su = gu_su_f16.to(device=dev, dtype=torch.float16).float()
    x_rot = full_row_rotate_torch(x_e.float() * su.unsqueeze(0))
    if act_f16:
        x_rot = x_rot.to(torch.float16).float()
    gu_out = x_rot @ gu_w_rot_hat.to(device=dev, dtype=torch.float32).T
    mid = softcap_swiglu_torch(gu_out, gate_cap=gate_cap, up_cap=up_cap)
    g = router_weights_e.to(device=dev, dtype=torch.float64).reshape(-1)
    g2 = g * g
    sum_g2 = float(g2.sum().item())
    sum_g4 = float((g2 * g2).sum().item())
    kish_neff = (sum_g2 * sum_g2) / max(sum_g4, 1e-30) if sum_g4 > 0.0 else 0.0
    mg = mid.float() * g.to(torch.float32).unsqueeze(1)
    h_dn = (mg.T @ mg).to(torch.float64)
    return h_dn, sum_g2, sum_g4, float(kish_neff)


def compute_equilibration_su_torch(
    w: Any,
    h_diag: Any,
    mode: str = "heq",
    alpha: Optional[float] = None,
    seed: int = DEFAULT_SIGN_SEED,
    tensor_name: str = "group",
) -> Any:
    """GPU pre-rotation equilibration returning `su_inv_f16` (`[K]` for 2D `w` or `[E, K]` for 3D `w`)."""
    import torch

    wf = w.float()
    k = int(wf.shape[-1])
    hd = torch.clamp(h_diag.to(device=w.device, dtype=torch.float32), min=1e-12)
    signs = tensor_signs_torch(tensor_name, k, seed=seed, device=w.device, dtype=torch.float32)

    mode_l = str(mode).lower()
    if mode_l == "heq":
        a = 0.25 if alpha is None else float(alpha)
        w_msq = torch.clamp(wf.pow(2).mean(dim=-2), min=1e-12)
        raw_mag = torch.pow(w_msq / hd, a)
    elif mode_l == "smoothquant":
        a = 0.50 if alpha is None else float(alpha)
        w_max = torch.clamp(wf.abs().amax(dim=-2), min=1e-12)
        raw_mag = torch.pow(w_max / torch.sqrt(hd), a)
    else:
        raise ValueError(f"unknown equilibration mode {mode!r}")

    log_mean = torch.log(torch.clamp(raw_mag, min=1e-12)).mean(dim=-1, keepdim=True)
    mag = torch.clamp(raw_mag / torch.exp(log_mean), min=0.1, max=10.0)
    su_f16 = (mag * signs).to(torch.float16)
    bad = (~torch.isfinite(su_f16)) | (su_f16.abs().float() < MIN_SCALE_F16)
    if bool(torch.any(bad).item()):
        fallback = signs.expand_as(mag).to(torch.float16)
        su_f16 = torch.where(bad, fallback, su_f16)
    return su_f16


def _single_cholesky_inv_upper_torch(h_mat: Any, base_lam: float) -> Any:
    import torch

    k = int(h_mat.shape[0])
    for scale_d in (2.0, 5.0, 10.0, 50.0, 200.0):
        try:
            h_try = h_mat.clone()
            h_try.diagonal().add_((scale_d - 1.0) * max(base_lam, 1e-12))
            chol = torch.linalg.cholesky(h_try)
            hi = torch.cholesky_inverse(chol)
            hi = 0.5 * (hi + hi.T)
            return torch.linalg.cholesky(hi, upper=True)
        except RuntimeError:
            continue
    return torch.eye(k, device=h_mat.device, dtype=torch.float64)


def _search_clipped_scales_batch_f32_torch(
    w_rot32: Any,
    h_diag32: Optional[Any],
    q_min: int,
    q_max: int,
    max_level: float,
    clip_steps: int = 24,
    clip_min: float = 0.72,
) -> Any:
    """Fast zero-sync batched Gaussian clipped F16 scale search on `[B, N, K]` in FP32."""
    import torch

    row_max = w_rot32.abs().amax(dim=-1)  # [B, N]
    zero_mask = row_max == 0.0
    safe_max = torch.where(zero_mask, torch.full_like(row_max, max_level), row_max)
    best_s = torch.clamp((safe_max / max_level), min=MIN_SCALE_F16).to(torch.float16)

    if clip_steps <= 1:
        return torch.where(zero_mask, torch.ones_like(best_s), best_s)

    h_w = h_diag32.unsqueeze(1) if h_diag32 is not None else None
    best_err = torch.full(row_max.shape, float("inf"), device=w_rot32.device, dtype=torch.float32)
    denom = float(clip_steps - 1)
    for step in range(clip_steps):
        ratio = clip_min + (1.0 - clip_min) * (float(step) / denom)
        cand_f16 = torch.clamp((safe_max * ratio) / max_level, min=MIN_SCALE_F16).to(torch.float16)
        cand32 = cand_f16.to(torch.float32)
        q = torch.clamp(torch.floor(w_rot32 / cand32.unsqueeze(-1)), float(q_min), float(q_max))
        diff = w_rot32 - cand32.unsqueeze(-1) * (q + 0.5)
        err = ((diff * diff) * h_w).sum(dim=-1) if h_w is not None else (diff * diff).sum(dim=-1)
        better = (~zero_mask) & (err < best_err)
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, cand_f16, best_s)
    return torch.where(zero_mask, torch.ones_like(best_s), best_s)


def gptq_quantize_batch_torch(
    w_b: Any,
    h_b: Any,
    tier: str,
    damp: float = 0.01,
    kish_neffs: Optional[Sequence[Optional[float]]] = None,
    block_size: int = 128,
    cd_iters: Optional[int] = None,
    clip_steps: Optional[int] = None,
) -> Tuple[Any, Any]:
    """Blackwell branchless zero-sync FP32 batched GPTQ/CD/refit with exact FP64 Cholesky inverse.

    Supports all mid-riser tiers: `t8`, `t6`, `t5`, `t4`, `t3`, `t2`.
    Returns `(q_signed_int8 [B, N, K], scales_f16 [B, N])` where `w_hat = scales * (q + 0.5)`.
    (For `t2`, `q_signed in [-2..1]` maps to `q_u2 = q_signed + 2 in [0..3]` with `q + 0.5 == q_u2 - 1.5`.)
    """
    import torch

    tier_l = str(tier).lower()
    if tier_l not in TIER_Q_BOUNDS:
        raise ValueError(f"unsupported tier {tier!r}")
    q_min, q_max, max_level = TIER_Q_BOUNDS[tier_l]
    eff_cd = (2 if tier_l in ("t4", "t3", "t2") else 1) if cd_iters is None else int(cd_iters)
    eff_clip = (24 if tier_l in ("t4", "t3", "t2") else 16) if clip_steps is None else int(clip_steps)
    clip_min_val = 0.65 if tier_l in ("t4", "t3", "t2") else 0.80

    dev = w_b.device
    b_sz, n, k = int(w_b.shape[0]), int(w_b.shape[1]), int(w_b.shape[2])
    h = h_b.to(device=dev, dtype=torch.float64).clone()
    if h.ndim == 2:
        h = h.unsqueeze(0).expand(b_sz, k, k).clone()
    h = 0.5 * (h + h.transpose(-2, -1))

    diag = torch.diagonal(h, dim1=-2, dim2=-1)  # [B, K]
    base_lam = [0.0] * b_sz
    mean_d_list = [1.0] * b_sz
    for i in range(b_sz):
        di = diag[i]
        pos = di[di > 0.0]
        mean_d = float(pos.mean().item()) if pos.numel() > 0 else 1.0
        mean_d = max(mean_d, 1e-12)
        mean_d_list[i] = mean_d
        dead = di <= 0.0
        if bool(torch.any(dead).item()):
            # Never zero out Hadamard-rotated columns; regularize dead diagonals to clean RTN fallback.
            h[i, dead, dead] = mean_d
        neff_i = None if kish_neffs is None else kish_neffs[i]
        lam_i = kish_adapted_damp(damp, kish_neff=neff_i) * mean_d
        base_lam[i] = lam_i
        h[i].diagonal().add_(lam_i)

    # Exact FP64 Cholesky inverse L^{-T} with escalating damping guard.
    h_inv = torch.empty((b_sz, k, k), device=dev, dtype=torch.float64)
    chol, info = torch.linalg.cholesky_ex(h)
    ok_mask = info == 0
    if bool(torch.all(ok_mask).item()):
        hi_all = torch.cholesky_inverse(chol)
        hi_all = 0.5 * (hi_all + hi_all.transpose(-2, -1))
        u_all, info2 = torch.linalg.cholesky_ex(hi_all, upper=True)
        ok2 = info2 == 0
        if bool(torch.all(ok2).item()):
            h_inv.copy_(u_all)
        else:
            for i in range(b_sz):
                h_inv[i] = u_all[i] if bool(ok2[i].item()) else _single_cholesky_inv_upper_torch(h[i], base_lam[i])
    else:
        for i in range(b_sz):
            if bool(ok_mask[i].item()):
                try:
                    hi_i = torch.cholesky_inverse(chol[i])
                    hi_i = 0.5 * (hi_i + hi_i.T)
                    h_inv[i] = torch.linalg.cholesky(hi_i, upper=True)
                    continue
                except RuntimeError:
                    pass
            h_inv[i] = _single_cholesky_inv_upper_torch(h[i], base_lam[i])

    # Normalize H & H_inv to O(1) before zero-sync FP32 GPTQ/CD/refit (scale-invariant!).
    mean_d_t = torch.tensor(mean_d_list, device=dev, dtype=torch.float64)
    h_inv_scale = torch.clamp(torch.diagonal(h_inv, dim1=-2, dim2=-1).mean(dim=-1), min=1e-12)
    h_inv32 = (h_inv / h_inv_scale[:, None, None]).to(torch.float32)
    h32 = (h / mean_d_t[:, None, None]).to(torch.float32)
    h_d32 = torch.clamp(torch.diagonal(h32, dim1=-2, dim2=-1), min=1e-12)
    wf32 = w_b.to(device=dev, dtype=torch.float32).clone()

    # Clipped Gaussian F16 initial scale.
    s_f16 = _search_clipped_scales_batch_f32_torch(
        wf32, h_d32, q_min=q_min, q_max=q_max, max_level=max_level, clip_steps=eff_clip, clip_min=clip_min_val
    )
    row_max = wf32.abs().amax(dim=-1)
    s32 = s_f16.to(torch.float32)

    q_out = torch.empty((b_sz, n, k), device=dev, dtype=torch.int8)
    for b0 in range(0, k, block_size):
        b1 = min(b0 + block_size, k)
        cnt = b1 - b0
        w_blk = wf32[:, :, b0:b1].clone()
        err_blk = torch.zeros_like(w_blk)
        hi_blk = h_inv32[:, b0:b1, b0:b1]
        for j in range(cnt):
            col = w_blk[:, :, j]
            d_jj = torch.clamp(hi_blk[:, j, j], min=1e-12).unsqueeze(1)
            qj = torch.clamp(torch.floor(col / s32), float(q_min), float(q_max))
            q_out[:, :, b0 + j] = qj.to(torch.int8)
            w_hat = s32 * (qj + 0.5)
            err = (col - w_hat) / d_jj
            err_blk[:, :, j] = err
            if j + 1 < cnt:
                w_blk[:, :, j + 1 :] -= err.unsqueeze(-1) * hi_blk[:, j, j + 1 :].unsqueeze(1)
        if b1 < k:
            wf32[:, :, b1:] -= torch.bmm(err_blk, h_inv32[:, b0:b1, b1:])

    # Strictly monotonic per-row F16 scale refit + branchless zero-sync FP32 Hessian CD.
    w_orig32 = w_b.to(device=dev, dtype=torch.float32)
    for _ in range(max(0, eff_cd)):
        qf = q_out.to(torch.float32) + 0.5
        qh = torch.bmm(qf, h32)
        num64 = (w_orig32 * qh).sum(dim=-1).to(torch.float64)
        den64 = torch.clamp((qf * qh).sum(dim=-1).to(torch.float64), min=1e-18)
        s_cur64 = s_f16.to(torch.float64)
        s_cand64 = torch.where(
            (row_max == 0.0) | (num64 <= 0.0), s_cur64, torch.clamp(num64 / den64, min=MIN_SCALE_F16)
        )
        s_cand_f16 = s_cand64.to(torch.float32).to(torch.float16)
        sc64 = s_cand_f16.to(torch.float64)
        l_cur = s_cur64 * (s_cur64 * den64 - 2.0 * num64)
        l_new = sc64 * (sc64 * den64 - 2.0 * num64)
        s_f16 = torch.where(l_new < l_cur, s_cand_f16, s_f16)
        s32 = s_f16.to(torch.float32)

        residual = w_orig32 - s32.unsqueeze(-1) * qf
        grad = torch.bmm(residual, h32)
        for j in range(k):
            q_cur = q_out[:, :, j].to(torch.float32)
            delta_w = grad[:, :, j] / h_d32[:, j].unsqueeze(1)
            w_target = s32 * (q_cur + 0.5) + delta_w
            q_new = torch.clamp(torch.floor(w_target / s32), float(q_min), float(q_max))
            dw = s32 * (q_new - q_cur)
            q_out[:, :, j] = q_new.to(torch.int8)
            grad.sub_(dw.unsqueeze(-1) * h32[:, j, :].unsqueeze(1))

    # Final strictly monotonic scale refit after last CD sweep.
    if eff_cd > 0:
        qf = q_out.to(torch.float32) + 0.5
        qh = torch.bmm(qf, h32)
        num64 = (w_orig32 * qh).sum(dim=-1).to(torch.float64)
        den64 = torch.clamp((qf * qh).sum(dim=-1).to(torch.float64), min=1e-18)
        s_cur64 = s_f16.to(torch.float64)
        s_cand64 = torch.where(
            (row_max == 0.0) | (num64 <= 0.0), s_cur64, torch.clamp(num64 / den64, min=MIN_SCALE_F16)
        )
        s_cand_f16 = s_cand64.to(torch.float32).to(torch.float16)
        sc64 = s_cand_f16.to(torch.float64)
        l_cur = s_cur64 * (s_cur64 * den64 - 2.0 * num64)
        l_new = sc64 * (sc64 * den64 - 2.0 * num64)
        s_f16 = torch.where(l_new < l_cur, s_cand_f16, s_f16)

    return q_out, s_f16


def gptq_quantize_matrix_torch(
    w: Any,
    hessian: Any,
    tier: str,
    damp: float = 0.01,
    kish_neff: Optional[float] = None,
    block_size: int = 128,
    cd_iters: Optional[int] = None,
    clip_steps: Optional[int] = None,
) -> Tuple[Any, Any]:
    """Single-matrix `[N, K]` wrapper around `gptq_quantize_batch_torch`."""
    q_b, s_b = gptq_quantize_batch_torch(
        w.unsqueeze(0),
        hessian.unsqueeze(0),
        tier=tier,
        damp=damp,
        kish_neffs=[kish_neff],
        block_size=block_size,
        cd_iters=cd_iters,
        clip_steps=clip_steps,
    )
    return q_b[0], s_b[0]


def _solve_quadratic_su_polish_torch(
    a_mat: Any,
    b_vec: Any,
    u_cur_f16: Any,
    damp_rel: float = 1e-3,
    backtrack_steps: Sequence[float] = (1.0, 0.5, 0.25),
) -> Tuple[Any, float, float]:
    """Solve exact FP64 damped quadratic `du^T A du - 2 rhs^T du` with strict F16 monotonicity guard."""
    import torch

    u_cur = u_cur_f16.to(torch.float64).reshape(-1)
    a_sym = 0.5 * (a_mat + a_mat.T)
    diag_a = torch.clamp(torch.diagonal(a_sym), min=1e-12)
    rhs = b_vec - a_sym @ u_cur

    delta_u = None
    for d_mult in (1.0, 10.0, 100.0):
        try:
            a_reg = a_sym.clone()
            a_reg.diagonal().add_((float(damp_rel) * d_mult) * diag_a)
            chol = torch.linalg.cholesky(a_reg)
            delta_u = torch.cholesky_solve(rhs.unsqueeze(1), chol).squeeze(1)
            break
        except RuntimeError:
            continue

    if delta_u is not None and bool(torch.all(torch.isfinite(delta_u)).item()):
        for eta in backtrack_steps:
            cand64 = u_cur + float(eta) * delta_u
            if not bool(torch.all(torch.isfinite(cand64)).item()):
                continue
            cand_f16 = torch.clamp(cand64, -65504.0, 65504.0).to(torch.float32).to(torch.float16)
            cand_eff = cand_f16.to(torch.float64)
            if bool(torch.any((~torch.isfinite(cand_eff)) | (cand_eff.abs() < MIN_SCALE_F16)).item()):
                continue
            du = cand_eff - u_cur
            delta_loss = float((du @ (a_sym @ du) - 2.0 * (rhs @ du)).item())
            if delta_loss < 0.0:
                return cand_f16, float(eta), delta_loss
    return u_cur_f16.clone(), 0.0, 0.0


def polish_hrq_su_cholesky_group_torch(
    w_orig_list: Sequence[Any],
    q_int_list: Sequence[Any],
    s_f16_list: Sequence[Any],
    su_inv_f16: Any,
    hessian: Any,
    damp_rel: float = 1e-3,
    backtrack_steps: Sequence[float] = (1.0, 0.5, 0.25),
    refit_s: bool = True,
) -> Tuple[Any, List[Any], float, float, float]:
    """GPU multi-matrix FP64 Cholesky `hrq_su` polish with strict F16 monotonicity guard + `hrq_s` refit."""
    import torch

    dev = w_orig_list[0].device
    h = hessian.to(device=dev, dtype=torch.float64)
    h = 0.5 * (h + h.T)
    k = int(h.shape[0])
    u_cur_f16 = su_inv_f16.to(device=dev, dtype=torch.float16).reshape(k).clone()
    u_cur = u_cur_f16.to(torch.float64)

    w_list = [w.to(device=dev, dtype=torch.float64) for w in w_orig_list]
    s_list = [s.to(device=dev, dtype=torch.float16).reshape(-1).clone() for s in s_f16_list]
    m0_list = [full_row_inv_rotate_torch(q.to(device=dev, dtype=torch.float64) + 0.5) for q in q_int_list]
    m_list = [m0 * s.to(torch.float64).unsqueeze(1) for m0, s in zip(m0_list, s_list)]

    def _group_loss(mats: Sequence[Any], u_vec: Any) -> float:
        tot = 0.0
        u_row = u_vec.unsqueeze(0)
        for w_r, m_r in zip(w_list, mats):
            diff = m_r * u_row - w_r
            tot += float(((diff @ h) * diff).sum().item())
        return tot

    loss_before = _group_loss(m_list, u_cur)
    mtm = torch.zeros((k, k), device=dev, dtype=torch.float64)
    mtw = torch.zeros((k, k), device=dev, dtype=torch.float64)
    for w_r, m_r in zip(w_list, m_list):
        mtm.add_(m_r.T @ m_r)
        mtw.add_(m_r.T @ w_r)

    a_mat = mtm * h
    b_vec = (mtw * h).sum(dim=1)
    best_u_f16, accepted_eta, _ = _solve_quadratic_su_polish_torch(
        a_mat, b_vec, u_cur_f16, damp_rel=damp_rel, backtrack_steps=backtrack_steps
    )

    best_scales = [s.clone() for s in s_list]
    if refit_s:
        u_fin = best_u_f16.to(torch.float64).unsqueeze(0)
        for r_idx, (w_r, m0_r, s_cur_f16) in enumerate(zip(w_list, m0_list, s_list)):
            z_r = m0_r * u_fin
            zh = z_r @ h
            num = (w_r * zh).sum(dim=1)
            den = torch.clamp((z_r * zh).sum(dim=1), min=1e-18)
            s_cand_f16 = torch.where(
                num > 0.0,
                torch.clamp((num / den).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16),
                s_cur_f16,
            )
            d_cur = z_r * s_cur_f16.to(torch.float64).unsqueeze(1) - w_r
            d_new = z_r * s_cand_f16.to(torch.float64).unsqueeze(1) - w_r
            l_cur = ((d_cur @ h) * d_cur).sum(dim=1)
            l_new = ((d_new @ h) * d_new).sum(dim=1)
            best_scales[r_idx] = torch.where(l_new < l_cur, s_cand_f16, s_cur_f16)

    m_fin = [m0 * s.to(torch.float64).unsqueeze(1) for m0, s in zip(m0_list, best_scales)]
    loss_after = _group_loss(m_fin, best_u_f16.to(torch.float64))
    if loss_after > loss_before:
        return u_cur_f16, s_list, loss_before, loss_before, 0.0
    return best_u_f16, best_scales, loss_before, loss_after, accepted_eta


def _refit_scales_input_space_torch(w_orig64: Any, m0_64: Any, u_f16: Any, h64: Any, s_cur_f16: Any) -> Any:
    """Strictly monotonic per-row F16 `hrq_s` refit in input space after `hrq_su` polish."""
    import torch

    u_row = u_f16.to(torch.float64).unsqueeze(0)
    z = m0_64 * u_row
    zh = z @ h64
    num = (w_orig64 * zh).sum(dim=1)
    den = torch.clamp((z * zh).sum(dim=1), min=1e-18)
    s_cand_f16 = torch.where(
        num > 0.0,
        torch.clamp((num / den).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16),
        s_cur_f16,
    )
    d_cur = z * s_cur_f16.to(torch.float64).unsqueeze(1) - w_orig64
    d_new = z * s_cand_f16.to(torch.float64).unsqueeze(1) - w_orig64
    l_cur = ((d_cur @ h64) * d_cur).sum(dim=1)
    l_new = ((d_new @ h64) * d_new).sum(dim=1)
    return torch.where(l_new < l_cur, s_cand_f16, s_cur_f16)


# ---------------------------------------------------------------------------
# Inkling 2 Mini g^2 + Kish Hessian Collector (Zero Edits to calibrate.py!)
# ---------------------------------------------------------------------------


@dataclass
class V3LayerHessians:
    """Per-layer `g^2`-weighted expert Hessians + Kish `n_eff` for Inkling 2 Mini."""

    layer: int
    gu_h: Any  # [E, H, H] float32 (GPU or CPU)
    gu_sum_g2: Any  # [E] float64
    gu_sum_g4: Any  # [E] float64
    gu_hits: Any  # [E] int64
    dn_h: Optional[Any] = None  # [E, I, I] float32 (collected in Stage-2 post-quant gu pass!)
    dn_sum_g2: Optional[Any] = None  # [E] float64
    dn_sum_g4: Optional[Any] = None  # [E] float64
    dn_hits: Optional[Any] = None  # [E] int64

    def kish_neff_gu(self, e: int) -> float:
        s2 = float(self.gu_sum_g2[e])
        s4 = float(self.gu_sum_g4[e])
        return (s2 * s2) / max(s4, 1e-30) if s4 > 0.0 else 0.0

    def kish_neff_dn(self, e: int) -> float:
        if self.dn_sum_g2 is None or self.dn_sum_g4 is None:
            return self.kish_neff_gu(e)
        s2 = float(self.dn_sum_g2[e])
        s4 = float(self.dn_sum_g4[e])
        return (s2 * s2) / max(s4, 1e-30) if s4 > 0.0 else 0.0


def _alloc_attn_only_calib_stats(
    tc: Dict[str, Any],
    layer_ids: Sequence[int],
    shared_dn_scratch: Any,
    shared_gu_sq_scratch: Any,
    shared_dn_sq_scratch: Any,
) -> Dict[int, Any]:
    """Allocate `LayerCalibStats` sharing a single tiny GPU scratch for discarded unweighted `down_expert_h`."""
    import numpy as np
    from .calibrate import LayerCalibStats

    h = int(tc["hidden_size"])
    qw = int(tc["num_attention_heads"]) * int(tc["head_dim"])
    ne = int(tc["n_routed_experts"])
    out: Dict[int, Any] = {}
    for l in layer_ids:
        full = is_full_layer(tc, l)
        grps = ("q_in", "k_in", "v_in") if full else ("in",)
        out[l] = LayerCalibStats(
            layer=l,
            is_full=full,
            attn_h={g: np.zeros((h, h), dtype=np.float64) for g in grps},
            attn_sq={g: np.zeros(h, dtype=np.float64) for g in grps},
            attn_tokens={g: 0 for g in grps},
            wo_h=np.zeros((qw, qw), dtype=np.float64),
            wo_sq=np.zeros(qw, dtype=np.float64),
            wo_tokens=0,
            gu_layer_h=np.zeros((h, h), dtype=np.float64),
            gu_layer_sq=np.zeros(h, dtype=np.float64),
            gu_layer_tokens=0,
            gu_expert_h=None,
            gu_expert_sq=shared_gu_sq_scratch,
            down_expert_h=shared_dn_scratch,
            down_expert_sq=shared_dn_sq_scratch,
            expert_hits=np.zeros(ne, dtype=np.int64),
        )
    return out


# ---------------------------------------------------------------------------
# Fast 4-Layer Equilibration A/B (L0, L6, L12, L23: heq 0.25 vs 0.50 vs SQ)
# ---------------------------------------------------------------------------


def run_equilibration_ab_torch(
    src_dir: str,
    sequences: Sequence[Sequence[int]],
    ab_layers: Sequence[int] = DEFAULT_EQ_AB_LAYERS,
    candidates: Sequence[Tuple[str, float]] = (("heq", 0.25), ("heq", 0.50), ("smoothquant", 0.50)),
    batch_seqs: int = 16,
    chunk_experts: int = 32,
    damp_ratio: float = 0.01,
    cd_iters: int = 1,
    sign_seed: int = DEFAULT_SIGN_SEED,
    device: str = "cuda",
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Run 5-min 4-layer equilibration A/B (`L0,L6,L12,L23`: `heq 0.25` vs `0.50` vs `smoothquant 0.50`).

    Scores each candidate on exact `g^2`-weighted post-rotation T4 GPTQ Hessian reconstruction MSE
    on `gate_up` across `ab_layers` using native activations, and picks the winner automatically.
    """
    import numpy as np
    import torch
    from .calibrate import FastInkling2GPU, _group_routed_tokens_torch

    t0 = time.monotonic()
    dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    dev = torch.device(dev_str)
    cfg = load_config(src_dir)
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    h = int(tc["hidden_size"])
    ne = int(tc["n_routed_experts"])
    inter = int(tc["intermediate_size"])
    use_layers = sorted({int(l) for l in ab_layers if 0 <= int(l) < n_layers})
    if not use_layers:
        use_layers = [0]

    # Collect per-layer g^2 H_gu + Kish n_eff for the probe layers in one lightweight pass.
    layer_h: Dict[int, Any] = {l: torch.zeros((ne, h, h), dtype=torch.float32, device=dev) for l in use_layers}
    layer_g2: Dict[int, Any] = {l: np.zeros(ne, dtype=np.float64) for l in use_layers}
    layer_g4: Dict[int, Any] = {l: np.zeros(ne, dtype=np.float64) for l in use_layers}
    layer_all_h: Dict[int, Any] = {l: torch.zeros((h, h), dtype=torch.float64, device=dev) for l in use_layers}
    layer_all_toks: Dict[int, int] = {l: 0 for l in use_layers}

    use_set = set(use_layers)
    sched = visit_schedule(tc)
    stop_v = max(v for v, lyr, _ in sched if lyr in use_set)

    def _ab_hook(layer_idx: int, hn_np: Any, top_ids_np: Any, top_wts_np: Any) -> None:
        if layer_idx not in use_set:
            return
        hn_t = torch.from_numpy(hn_np).to(dev, dtype=torch.float32)
        ids_t = torch.from_numpy(top_ids_np).to(dev, dtype=torch.long)
        wts_t = torch.from_numpy(top_wts_np).to(dev, dtype=torch.float32)
        layer_all_h[layer_idx].add_((hn_t.T @ hn_t).to(torch.float64))
        layer_all_toks[layer_idx] += int(hn_t.shape[0])
        per_exp = _group_routed_tokens_torch(ids_t, wts_t)
        for e, (idx_t, w_e) in per_exp.items():
            xe = hn_t[idx_t] * w_e.unsqueeze(1)
            layer_h[layer_idx][e].add_(xe.T @ xe)
            w64 = w_e.to(torch.float64)
            g2 = w64 * w64
            layer_g2[layer_idx][e] += float(g2.sum().item())
            layer_g4[layer_idx][e] += float((g2 * g2).sum().item())

    ab_seqs = sequences[: min(len(sequences), 128)]
    with FastInkling2GPU(src_dir, act_f16=False, torch_device=dev_str, load_unembed=False) as runner:
        for b0 in range(0, len(ab_seqs), max(1, int(batch_seqs))):
            runner.forward_logits_batch(
                ab_seqs[b0 : b0 + batch_seqs],
                expert_hook=_ab_hook,
                chunk_experts=chunk_experts,
                compute_logits=False,
                stop_after_visit=stop_v,
            )

    cand_rows: List[Dict[str, Any]] = []
    with SafetensorsStore(src_dir) as store:
        for eq_mode, eq_alpha in candidates:
            rel_errs: List[float] = []
            per_layer_err: Dict[str, float] = {}
            for l in use_layers:
                h_layer = layer_all_h[l] / float(max(layer_all_toks[l], 1))
                h_diag = torch.clamp(torch.diagonal(h_layer), min=1e-12)
                # Sample up to 32 experts (4 chunks -> 1 chunk of 32) for rapid unbiased A/B.
                e_lim = min(ne, max(chunk_experts, 16))
                w13_c = dequantize_native_expert_chunk_torch(store, l, "w13", 0, e_lim, h, inter, device=dev_str)
                su_f16 = compute_equilibration_su_torch(
                    w13_c.reshape(-1, h),
                    h_diag,
                    mode=eq_mode,
                    alpha=eq_alpha,
                    seed=sign_seed,
                    tensor_name=f"model.llm.layers.{l}.mlp.experts.gate_up",
                )
                su_d = su_f16.to(torch.float64)
                su_inv = 1.0 / su_d
                h_batch = torch.empty((e_lim, h, h), dtype=torch.float64, device=dev)
                neffs: List[Optional[float]] = []
                for e in range(e_lim):
                    s2 = layer_g2[l][e]
                    s4 = layer_g4[l][e]
                    if s2 > 0.0:
                        he = layer_h[l][e].to(torch.float64) / s2
                        neff = (s2 * s2) / max(s4, 1e-30)
                    else:
                        he = h_layer
                        neff = None
                    h_batch[e] = he
                    neffs.append(neff)

                h_sc = h_batch * (su_d[None, :, None] * su_d[None, None, :])
                h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).transpose(-2, -1))
                w_rot = full_row_rotate_torch(w13_c.to(torch.float64) * su_inv[None, None, :])
                q_b, s_b = gptq_quantize_batch_torch(
                    w_rot, h_rot, tier="t4", damp=damp_ratio, kish_neffs=neffs, cd_iters=cd_iters, clip_steps=16
                )
                w_hat_rot = s_b.to(torch.float64).unsqueeze(-1) * (q_b.to(torch.float64) + 0.5)
                diff = w_rot - w_hat_rot
                err_num = float((torch.bmm(diff, h_rot) * diff).sum().item())
                ref_den = max(float((torch.bmm(w_rot, h_rot) * w_rot).sum().item()), 1e-18)
                rel = err_num / ref_den
                per_layer_err[str(l)] = rel
                rel_errs.append(rel)
                del w13_c, h_batch, h_sc, h_rot, w_rot, q_b, s_b, w_hat_rot, diff

            mean_score = sum(rel_errs) / float(max(len(rel_errs), 1))
            cand_rows.append(
                {
                    "label": f"{eq_mode}_a{eq_alpha:.2f}",
                    "eq_mode": eq_mode,
                    "eq_alpha": float(eq_alpha),
                    "score": mean_score,
                    "per_layer_rel_hmse": per_layer_err,
                }
            )

    winner = choose_equilibration_winner(cand_rows)
    report = {
        "ab_layers": use_layers,
        "num_sequences": len(ab_seqs),
        "candidates": cand_rows,
        "winner": winner,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    if out_json:
        atomic_write_json(out_json, report)
    del layer_h, layer_all_h
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return report


# ---------------------------------------------------------------------------
# Full 3-Stage Sequential + Loop-Refit Inkling 2 Mini v3 PTQ Pipeline
# ---------------------------------------------------------------------------


def _quantize_dense_group_v3_torch(
    w_dict: Dict[str, Any],
    hessian: Any,
    n_tok: int,
    tier: str,
    eq_mode: str,
    eq_alpha: float,
    group_name: str,
    damp_ratio: float = 0.01,
    cd_iters: int = 1,
    gha_iters: int = 0,
    sign_seed: int = DEFAULT_SIGN_SEED,
    device: Any = None,
) -> Tuple[Dict[str, Dict[str, Any]], Any, Dict[str, float]]:
    """Quantize a shared-`su` attention group (`T8` or `T4`) with `heq` + GPTQ/CD + FP64 Cholesky `su` polish."""
    import torch

    names = list(w_dict.keys())
    dev = device if device is not None else w_dict[names[0]].device
    h = torch.as_tensor(hessian, device=dev, dtype=torch.float64)
    h = 0.5 * (h + h.T)
    if n_tok > 0:
        h = h / float(n_tok)
    h_diag = torch.clamp(torch.diagonal(h).float(), min=1e-12)

    w_tensors = {nm: torch.as_tensor(w_dict[nm], device=dev, dtype=torch.float32) for nm in names}
    w_cat = torch.cat([w_tensors[nm] for nm in names], dim=0)
    su_f16 = compute_equilibration_su_torch(
        w_cat, h_diag, mode=eq_mode, alpha=eq_alpha, seed=sign_seed, tensor_name=group_name
    )
    if gha_iters > 0 and tier == "t4":
        su_f16 = optimize_gha_signs_batch_torch(
            w_cat, su_f16, bits=4, gha_iters=gha_iters, shared=True, seed=sign_seed
        ).reshape(-1)
    del w_cat

    su_d = su_f16.to(torch.float64)
    su_inv = 1.0 / su_d
    h_sc = h * (su_d[:, None] * su_d[None, :])
    h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).T)
    h_rot = 0.5 * (h_rot + h_rot.T)

    w_orig_list = [w_tensors[nm].to(torch.float64) for nm in names]
    q_list: List[Any] = []
    s_list: List[Any] = []
    for w_orig in w_orig_list:
        w_rot = full_row_rotate_torch(w_orig * su_inv.unsqueeze(0))
        q_i, s_i = gptq_quantize_matrix_torch(w_rot, h_rot, tier=tier, damp=damp_ratio, cd_iters=cd_iters)
        q_list.append(q_i)
        s_list.append(s_i)

    best_su_f16, best_s_list, lb, la, eta = polish_hrq_su_cholesky_group_torch(
        w_orig_list, q_list, s_list, su_f16, h
    )

    out_projs: Dict[str, Dict[str, Any]] = {}
    for nm, q_i, s_i in zip(names, q_list, best_s_list):
        w_store = pack_i4_le_torch(q_i) if tier == "t4" else q_i.to(torch.int8)
        out_projs[nm] = {
            "hrq_w": w_store.cpu().numpy(),
            "hrq_s": s_i.to(torch.float16).cpu().numpy(),
        }
    stats = {"loss_before": lb, "loss_after": la, "accepted_eta": eta}
    return out_projs, best_su_f16.cpu().numpy(), stats


def _quantize_zipf_head_v3_torch(
    w_un_np: Any,
    h_un_np: Any,
    perm: Sequence[int],
    t8_rows: int,
    eq_mode: str = "heq",
    eq_alpha: float = 0.25,
    damp_ratio: float = 0.01,
    cd_iters: int = 1,
    row_chunk: int = 32_768,
    sign_seed: int = DEFAULT_SIGN_SEED,
    device: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Quantize Zipf-split `16,384 T8 / 184,640 T4` unembed head with `heq`, GPTQ/CD, and FP64 Cholesky `su` polish."""
    import numpy as np
    import torch

    dev = device if device is not None else torch.device("cpu")
    vocab_size, k = int(w_un_np.shape[0]), int(w_un_np.shape[1])
    validate_vocab_perm_py(perm, vocab_size)

    h = torch.from_numpy(np.asarray(h_un_np, dtype=np.float64)).to(dev)
    h = 0.5 * (h + h.T)
    h_diag = torch.clamp(torch.diagonal(h).float(), min=1e-12)

    # Stream column mean-sq / max across vocab rows on CPU to compute equilibration without full GPU copy.
    perm_arr = np.asarray(perm, dtype=np.int64)
    w_perm = np.ascontiguousarray(w_un_np[perm_arr], dtype=np.float32)

    w_col_sq = np.zeros(k, dtype=np.float64)
    w_col_max = np.zeros(k, dtype=np.float64)
    rc = max(128, int(row_chunk))
    for c0 in range(0, vocab_size, rc):
        blk = w_perm[c0 : min(c0 + rc, vocab_size)].astype(np.float64)
        w_col_sq += np.sum(blk * blk, axis=0)
        w_col_max = np.maximum(w_col_max, np.max(np.abs(blk), axis=0))
    w_rms_row = np.sqrt(np.maximum(w_col_sq / float(max(1, vocab_size)), 1e-12)).astype(np.float32)
    synth_w = torch.from_numpy((w_col_max if eq_mode == "smoothquant" else w_rms_row)[None, :]).to(dev)
    su_f16 = compute_equilibration_su_torch(
        synth_w, h_diag, mode=eq_mode, alpha=eq_alpha, seed=sign_seed, tensor_name="model.llm.unembed"
    )
    del synth_w

    su_d = su_f16.to(torch.float64)
    su_inv = 1.0 / su_d
    h_sc = h * (su_d[:, None] * su_d[None, :])
    h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).T)
    h_rot = 0.5 * (h_rot + h_rot.T)

    q8_all = np.empty((t8_rows, k), dtype=np.int8)
    s8_all = np.empty((t8_rows,), dtype=np.float16)
    q4_all = np.empty((vocab_size - t8_rows, k), dtype=np.int8)
    s4_all = np.empty((vocab_size - t8_rows,), dtype=np.float16)

    mtm = torch.zeros((k, k), device=dev, dtype=torch.float64)
    mtw = torch.zeros((k, k), device=dev, dtype=torch.float64)

    def _pass_slice(r0: int, r1: int, tier: str, q_dst: Any, s_dst: Any) -> None:
        for c0 in range(r0, r1, rc):
            c1 = min(c0 + rc, r1)
            w_blk = torch.from_numpy(w_perm[c0:c1]).to(device=dev, dtype=torch.float64)
            w_rot = full_row_rotate_torch(w_blk * su_inv.unsqueeze(0))
            q_c, s_c = gptq_quantize_matrix_torch(w_rot, h_rot, tier=tier, damp=damp_ratio, cd_iters=cd_iters)
            q_dst[c0 - r0 : c1 - r0] = q_c.cpu().numpy()
            s_dst[c0 - r0 : c1 - r0] = s_c.cpu().numpy()
            m_c = full_row_inv_rotate_torch(q_c.to(torch.float64) + 0.5) * s_c.to(torch.float64).unsqueeze(1)
            mtm.add_(m_c.T @ m_c)
            mtw.add_(m_c.T @ w_blk)
            del w_blk, w_rot, q_c, s_c, m_c

    _pass_slice(0, t8_rows, "t8", q8_all, s8_all)
    _pass_slice(t8_rows, vocab_size, "t4", q4_all, s4_all)

    a_mat = mtm * h
    b_vec = (mtw * h).sum(dim=1)
    best_su_f16, accepted_eta, delta_loss = _solve_quadratic_su_polish_torch(a_mat, b_vec, su_f16)

    # Final strictly monotonic per-row F16 scale refit if `hrq_su` updated.
    if accepted_eta > 0.0:
        for r0, r1, q_src, s_dst in ((0, t8_rows, q8_all, s8_all), (t8_rows, vocab_size, q4_all, s4_all)):
            for c0 in range(r0, r1, rc):
                c1 = min(c0 + rc, r1)
                w_blk = torch.from_numpy(w_perm[c0:c1]).to(device=dev, dtype=torch.float64)
                q_c = torch.from_numpy(q_src[c0 - r0 : c1 - r0]).to(device=dev, dtype=torch.float64)
                s_cur = torch.from_numpy(s_dst[c0 - r0 : c1 - r0]).to(device=dev, dtype=torch.float16)
                m0_c = full_row_inv_rotate_torch(q_c + 0.5)
                s_ref = _refit_scales_input_space_torch(w_blk, m0_c, best_su_f16, h, s_cur)
                s_dst[c0 - r0 : c1 - r0] = s_ref.cpu().numpy()
                del w_blk, q_c, s_cur, m0_c, s_ref

    w4_packed = pack_i4_le_np(q4_all)
    out = {
        "hrq_w_t8": q8_all,
        "hrq_s_t8": s8_all,
        "hrq_w_t4": w4_packed,
        "hrq_s_t4": s4_all,
        "hrq_su": best_su_f16.cpu().numpy(),
        "hrq_vocab_perm": np.asarray(perm, dtype=np.uint32),
    }
    return out, {"accepted_eta": accepted_eta, "delta_loss": delta_loss}


def quantize_inkling2_v3_ptq(
    src_dir: str,
    dst_dir: str,
    sequences: Sequence[Sequence[int]],
    *,
    ckpt_dir: Optional[str] = None,
    resume: bool = True,
    eq_mode: str = "heq",
    eq_alpha: Optional[float] = None,
    run_eq_ab: bool = False,
    ab_layers: Sequence[int] = DEFAULT_EQ_AB_LAYERS,
    int8_embed: bool = False,
    head_t8_rows: Optional[int] = None,
    vocab_perm: Optional[Sequence[int]] = None,
    loop_refit: bool = True,
    damp_ratio: float = 0.01,
    cd_iters_t4: int = 2,
    cd_iters_t8: int = 1,
    gha_iters: int = 12,
    min_expert_hits: int = 64,
    batch_seqs: int = 16,
    chunk_experts: int = 32,
    max_shard_bytes: int = 5 * GIB,
    sign_seed: int = DEFAULT_SIGN_SEED,
    t4_codec: str = "t4",
    device: str = "cuda",
    json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full 3-stage sequential + `loop_refit` Inkling 2 Mini v3 PTQ -> verified `hrnax-v4` pack."""
    import numpy as np
    import torch
    from .calibrate import FastInkling2GPU, _group_routed_tokens_torch, collect_token_counts
    if t4_codec not in ("t4", "dl1_4b"):
        raise ValueError(f"unsupported t4_codec `{t4_codec}` (expected t4 or dl1_4b)")
    is_dl1_t4 = t4_codec == "dl1_4b"
    if is_dl1_t4:
        from .direct_l1_trellis import quantize_dl1_stream_ldlq_batch_torch

    t_start = time.monotonic()
    dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    dev = torch.device(dev_str)
    cfg = load_config(src_dir)
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    vocab_size = int(tc["vocab_size"])
    h = int(tc["hidden_size"])
    ne = int(tc["n_routed_experts"])
    inter = int(tc["intermediate_size"])
    gate_cap = float(tc.get("mlp_gate_softcap", DEFAULT_GATE_CAP))
    up_cap = float(tc.get("mlp_up_softcap", DEFAULT_UP_CAP))
    lc = tc["loop_config"]
    core_start, core_end = int(lc["core_start"]), int(lc["core_end"])

    # 0. Optional automatic 4-layer equilibration A/B (`L0,L6,L12,L23` `alpha=0.25` vs `0.50`).
    ab_report: Optional[Dict[str, Any]] = None
    eff_eq_mode = str(eq_mode).lower()
    if eff_eq_mode == "auto" or run_eq_ab:
        ab_json = os.path.join(ckpt_dir, "eq_ab_report.json") if ckpt_dir else None
        if ab_json and resume and os.path.isfile(ab_json):
            with open(ab_json, "r", encoding="utf-8") as fh:
                ab_report = json.load(fh)
        else:
            ab_report = run_equilibration_ab_torch(
                src_dir=src_dir,
                sequences=sequences,
                ab_layers=ab_layers,
                batch_seqs=batch_seqs,
                chunk_experts=chunk_experts,
                damp_ratio=damp_ratio,
                sign_seed=sign_seed,
                device=dev_str,
                out_json=ab_json,
            )
        eff_eq_mode = str(ab_report["winner"]["eq_mode"])
        eff_eq_alpha = float(ab_report["winner"]["eq_alpha"])
    else:
        eff_eq_alpha = (
            (0.25 if eff_eq_mode == "heq" else 0.50) if eq_alpha is None else float(eq_alpha)
        )

    eff_t8_rows = int(
        DEFAULT_ZIPF_HEAD_T8_ROWS
        if (head_t8_rows is None and vocab_size > DEFAULT_ZIPF_HEAD_T8_ROWS)
        else (head_t8_rows if head_t8_rows is not None else max(128, ((vocab_size // 2) // 128) * 128))
    )
    if eff_t8_rows >= vocab_size:
        eff_t8_rows = 128
    if vocab_perm is None:
        counts = collect_token_counts(sequences, vocab_size)
        eff_vocab_perm = build_zipf_vocab_perm(counts, vocab_size, special_ids=inkling2_zipf_pinned_ids(vocab_size))
    else:
        eff_vocab_perm = [int(v) for v in vocab_perm]
        validate_vocab_perm_py(eff_vocab_perm, vocab_size)

    sched = visit_schedule(tc)
    last_visit_for_layer: Dict[int, int] = {}
    for v_idx, layer, _ in sched:
        last_visit_for_layer[layer] = v_idx

    prelude_ids = list(range(0, core_start))
    core_ids = list(range(core_start, core_end))
    tail_ids = list(range(core_end, n_layers))

    def _ckpt_path(layer_idx: int, is_refit: bool = False) -> Optional[str]:
        if not ckpt_dir:
            return None
        suf = "_refit" if is_refit else ""
        return os.path.join(os.path.abspath(ckpt_dir), f"layer_{layer_idx:02d}{suf}.pt")

    def _load_ckpt(layer_idx: int, is_refit: bool = False) -> Optional[Dict[str, Any]]:
        cp = _ckpt_path(layer_idx, is_refit=is_refit)
        if resume and cp is not None and os.path.isfile(cp):
            return torch.load(cp, map_location="cpu", weights_only=False)
        return None

    # Shared compact scratch tensors so FastInkling2GPU calib_layers never allocates 12x redundant H_down!
    shared_dn_scratch = torch.zeros((ne, inter, inter), dtype=torch.float32, device=dev)
    shared_gu_sq_scratch = torch.zeros((ne, h), dtype=torch.float64, device=dev)
    shared_dn_sq_scratch = torch.zeros((ne, inter), dtype=torch.float64, device=dev)

    quant_layers: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    su_polish_stats: Dict[str, Any] = {}
    kish_summary: Dict[str, Dict[str, float]] = {}

    def _collect_stage_phase1(
        runner: FastInkling2GPU,
        target_layers: Sequence[int],
        stage_label: str,
    ) -> Tuple[Dict[int, Any], Dict[int, V3LayerHessians]]:
        """Phase 1: collect attn Hessians + exact `g^2`-weighted per-expert `H_gu` & Kish `n_eff`."""
        t0 = time.monotonic()
        attn_stats = _alloc_attn_only_calib_stats(
            tc, target_layers, shared_dn_scratch, shared_gu_sq_scratch, shared_dn_sq_scratch
        )
        v3_stats: Dict[int, V3LayerHessians] = {
            l: V3LayerHessians(
                layer=l,
                gu_h=torch.zeros((ne, h, h), dtype=torch.float32, device=dev),
                gu_sum_g2=np.zeros(ne, dtype=np.float64),
                gu_sum_g4=np.zeros(ne, dtype=np.float64),
                gu_hits=np.zeros(ne, dtype=np.int64),
            )
            for l in target_layers
        }
        tgt_set = set(target_layers)

        def _gu_hook(l_idx: int, hn_np: Any, top_ids_np: Any, top_wts_np: Any) -> None:
            if l_idx not in tgt_set:
                return
            st_v3 = v3_stats[l_idx]
            hn_t = torch.from_numpy(hn_np).to(dev, dtype=torch.float32)
            ids_t = torch.from_numpy(top_ids_np).to(dev, dtype=torch.long)
            wts_t = torch.from_numpy(top_wts_np).to(dev, dtype=torch.float32)
            per_exp = _group_routed_tokens_torch(ids_t, wts_t)
            for e, (idx_t, w_e) in per_exp.items():
                xe = hn_t[idx_t] * w_e.unsqueeze(1)
                st_v3.gu_h[e].add_(xe.T @ xe)
                w64 = w_e.to(torch.float64)
                g2 = w64 * w64
                st_v3.gu_sum_g2[e] += float(g2.sum().item())
                st_v3.gu_sum_g4[e] += float((g2 * g2).sum().item())
                st_v3.gu_hits[e] += int(idx_t.numel())

        stop_v = max(last_visit_for_layer[l] for l in target_layers)
        n_batches = (len(sequences) + batch_seqs - 1) // max(1, batch_seqs)
        for b_idx, b0 in enumerate(range(0, len(sequences), max(1, batch_seqs)), start=1):
            runner.forward_logits_batch(
                sequences[b0 : b0 + batch_seqs],
                calib_layers=attn_stats,
                expert_hook=_gu_hook,
                chunk_experts=chunk_experts,
                compute_logits=False,
                stop_after_visit=stop_v,
            )
            if b_idx == n_batches or b_idx % max(1, n_batches // 2) == 0:
                print(
                    f"[v3-ptq:{stage_label}:phase1-gu] batch {b_idx}/{n_batches} in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
        return attn_stats, v3_stats

    def _quantize_attn_and_gu_for_layer(
        store: SafetensorsStore,
        l: int,
        st_attn: Any,
        st_v3: V3LayerHessians,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """Quantize attention (`T8`) + `gate_up` (`T4`) with `heq`, `g^2`+Kish GPTQ/CD, and FP64 Cholesky `su` polish."""
        p = f"model.llm.layers.{l}"
        a = f"{p}.attn"
        full = is_full_layer(tc, l)
        layer_pol: Dict[str, Any] = {}

        w_q = store.load_f32_np(f"{a}.wq_du.weight")
        w_k = store.load_f32_np(f"{a}.wk_dv.weight")
        w_v = store.load_f32_np(f"{a}.wv_dv.weight")
        w_r = store.load_f32_np(f"{a}.wr_du.weight")
        w_g = store.load_f32_np(f"{a}.gate_attn.weight")
        w_o = store.load_f32_np(f"{a}.wo_ud.weight")

        attn_out: Dict[str, Any] = {"attn_bits": 8}
        if full:
            q_grp, su_q, st_q = _quantize_dense_group_v3_torch(
                {"wq_du": w_q, "wr_du": w_r, "gate_attn": w_g},
                st_attn.attn_h["q_in"],
                st_attn.attn_tokens["q_in"],
                tier="t8",
                eq_mode=eff_eq_mode,
                eq_alpha=eff_eq_alpha,
                group_name=f"{a}.q_in",
                damp_ratio=damp_ratio,
                cd_iters=cd_iters_t8,
                sign_seed=sign_seed,
                device=dev,
            )
            k_grp, su_k, st_k = _quantize_dense_group_v3_torch(
                {"wk_dv": w_k},
                st_attn.attn_h["k_in"],
                st_attn.attn_tokens["k_in"],
                tier="t8",
                eq_mode=eff_eq_mode,
                eq_alpha=eff_eq_alpha,
                group_name=f"{a}.k_in",
                damp_ratio=damp_ratio,
                cd_iters=cd_iters_t8,
                sign_seed=sign_seed,
                device=dev,
            )
            v_grp, su_v, st_v = _quantize_dense_group_v3_torch(
                {"wv_dv": w_v},
                st_attn.attn_h["v_in"],
                st_attn.attn_tokens["v_in"],
                tier="t8",
                eq_mode=eff_eq_mode,
                eq_alpha=eff_eq_alpha,
                group_name=f"{a}.v_in",
                damp_ratio=damp_ratio,
                cd_iters=cd_iters_t8,
                sign_seed=sign_seed,
                device=dev,
            )
            attn_out["su_q"], attn_out["su_k"], attn_out["su_v"] = su_q, su_k, su_v
            for grp in (q_grp, k_grp, v_grp):
                for nm, val in grp.items():
                    attn_out[f"{nm}_w"] = val["hrq_w"]
                    attn_out[f"{nm}_s"] = val["hrq_s"]
            layer_pol["attn_qkv"] = {"q": st_q["accepted_eta"], "k": st_k["accepted_eta"], "v": st_v["accepted_eta"]}
        else:
            in_grp, su_in, st_in = _quantize_dense_group_v3_torch(
                {"wq_du": w_q, "wk_dv": w_k, "wv_dv": w_v, "wr_du": w_r, "gate_attn": w_g},
                st_attn.attn_h["in"],
                st_attn.attn_tokens["in"],
                tier="t8",
                eq_mode=eff_eq_mode,
                eq_alpha=eff_eq_alpha,
                group_name=f"{a}.in",
                damp_ratio=damp_ratio,
                cd_iters=cd_iters_t8,
                sign_seed=sign_seed,
                device=dev,
            )
            attn_out["su_in"] = attn_out["su_q"] = attn_out["su_k"] = attn_out["su_v"] = su_in
            for nm, val in in_grp.items():
                attn_out[f"{nm}_w"] = val["hrq_w"]
                attn_out[f"{nm}_s"] = val["hrq_s"]
            layer_pol["attn_in"] = st_in["accepted_eta"]

        o_grp, su_o, st_o = _quantize_dense_group_v3_torch(
            {"wo_ud": w_o},
            st_attn.wo_h,
            st_attn.wo_tokens,
            tier="t8",
            eq_mode=eff_eq_mode,
            eq_alpha=eff_eq_alpha,
            group_name=f"{a}.wo_ud",
            damp_ratio=damp_ratio,
            cd_iters=cd_iters_t8,
            sign_seed=sign_seed,
            device=dev,
        )
        attn_out["su_o"] = su_o
        attn_out["wo_ud_w"] = o_grp["wo_ud"]["hrq_w"]
        attn_out["wo_ud_s"] = o_grp["wo_ud"]["hrq_s"]
        layer_pol["wo_ud"] = st_o["accepted_eta"]

        # Gate-Up shared equilibration (`heq` default `alpha=0.25`) + optional GHA sign alignment.
        h_layer_gu = torch.from_numpy(
            st_attn.gu_layer_h / float(max(st_attn.gu_layer_tokens, 1))
        ).to(dev, dtype=torch.float64)
        h_layer_gu = 0.5 * (h_layer_gu + h_layer_gu.T)
        gu_h_diag = torch.clamp(torch.diagonal(h_layer_gu).float(), min=1e-12)

        gu_col_sq = torch.zeros(h, device=dev, dtype=torch.float64)
        gu_col_max = torch.zeros(h, device=dev, dtype=torch.float64)
        w13_gha_sample = None
        for e0 in range(0, ne, chunk_experts):
            e1 = min(e0 + chunk_experts, ne)
            w13_c = dequantize_native_expert_chunk_torch(store, l, "w13", e0, e1, h, inter, device=dev_str)
            if gha_iters > 0 and w13_gha_sample is None:
                w13_gha_sample = w13_c[: min(16, int(w13_c.shape[0]))].clone()
            flat = w13_c.to(torch.float64).reshape(-1, h)
            gu_col_sq.add_((flat * flat).sum(dim=0))
            gu_col_max = torch.maximum(gu_col_max, flat.abs().amax(dim=0))
            del w13_c
        gu_rms = torch.sqrt(torch.clamp(gu_col_sq / float(max(1, ne * 2 * inter)), min=1e-12)).float()
        synth_gu = (gu_col_max.float() if eff_eq_mode == "smoothquant" else gu_rms).unsqueeze(0)
        gu_su_f16 = compute_equilibration_su_torch(
            synth_gu,
            gu_h_diag,
            mode=eff_eq_mode,
            alpha=eff_eq_alpha,
            seed=sign_seed,
            tensor_name=f"{p}.mlp.experts.gate_up",
        )
        if gha_iters > 0 and not is_dl1_t4 and w13_gha_sample is not None:
            gu_su_f16 = optimize_gha_signs_batch_torch(
                w13_gha_sample,
                gu_su_f16,
                bits=4,
                gha_iters=gha_iters,
                shared=True,
                seed=sign_seed + l * 1009,
            ).reshape(-1)
            del w13_gha_sample

        su_d = gu_su_f16.to(torch.float64)
        su_inv = 1.0 / su_d

        def _eff_gu_h_and_neff(e_idx: int) -> Tuple[Any, Optional[float]]:
            hits_e = int(st_v3.gu_hits[e_idx])
            s2 = float(st_v3.gu_sum_g2[e_idx])
            neff = st_v3.kish_neff_gu(e_idx)
            if hits_e <= 0 or s2 <= 0.0:
                return h_layer_gu, None
            h_exp = st_v3.gu_h[e_idx].to(torch.float64) / s2
            if hits_e < min_expert_hits:
                w_e = float(hits_e) / float(min_expert_hits)
                h_exp = w_e * h_exp + (1.0 - w_e) * h_layer_gu
            return h_exp, neff

        gu_q_all = np.empty((ne, 2 * inter, h), dtype=np.int8)
        gu_w_all = np.empty((ne, 2 * inter, h // 2), dtype=np.uint8)
        gu_s_all = np.empty((ne, 2 * inter), dtype=np.float16)
        a_gu = torch.zeros((h, h), device=dev, dtype=torch.float64)
        b_gu = torch.zeros((h,), device=dev, dtype=torch.float64)

        for e0 in range(0, ne, chunk_experts):
            e1 = min(e0 + chunk_experts, ne)
            b_cnt = e1 - e0
            w13_c = dequantize_native_expert_chunk_torch(store, l, "w13", e0, e1, h, inter, device=dev_str)
            h_batch = torch.empty((b_cnt, h, h), dtype=torch.float64, device=dev)
            neffs: List[Optional[float]] = []
            for pos, e_idx in enumerate(range(e0, e1)):
                he, nf = _eff_gu_h_and_neff(e_idx)
                h_batch[pos] = he
                neffs.append(nf)
            h_sc = h_batch * (su_d[None, :, None] * su_d[None, None, :])
            h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).transpose(-2, -1))
            w_rot = full_row_rotate_torch(w13_c.to(torch.float64) * su_inv[None, None, :])
            if is_dl1_t4:
                q_b, s_b, pk_b = quantize_dl1_stream_ldlq_batch_torch(
                    w_rot, h_rot, "dl1_4b", damp=damp_ratio, cd_iters=cd_iters_t4
                )
                gu_w_all[e0:e1] = pk_b.cpu().numpy()
                del pk_b
            else:
                q_b, s_b = gptq_quantize_batch_torch(
                    w_rot, h_rot, tier="t4", damp=damp_ratio, kish_neffs=neffs, cd_iters=cd_iters_t4
                )
            gu_q_all[e0:e1] = q_b.cpu().numpy()
            gu_s_all[e0:e1] = s_b.cpu().numpy()

            # Accumulate exact shared-`su` quadratic A = sum_e (M_e^T M_e) * H_e, b = sum_e diag((M_e^T W_e) @ H_e).
            q_off = 0.0 if is_dl1_t4 else 0.5
            for pos, e_idx in enumerate(range(e0, e1)):
                weight_e = max(float(st_v3.gu_sum_g2[e_idx]), 1e-6)
                m_e = full_row_inv_rotate_torch(q_b[pos].to(torch.float64) + q_off) * s_b[pos].to(torch.float64).unsqueeze(1)
                w_e64 = w13_c[pos].to(torch.float64)
                he = h_batch[pos]
                a_gu.add_(((m_e.T @ m_e) * he) * weight_e)
                b_gu.add_(((m_e.T @ w_e64) * he).sum(dim=1) * weight_e)
            del w13_c, h_batch, h_sc, h_rot, w_rot, q_b, s_b

        best_gu_su_f16, eta_gu, _ = _solve_quadratic_su_polish_torch(a_gu, b_gu, gu_su_f16)
        layer_pol["gate_up"] = eta_gu
        if eta_gu > 0.0:
            q_off = 0.0 if is_dl1_t4 else 0.5
            # Final strictly monotonic per-row F16 scale refit under polished `best_gu_su_f16`.
            for e0 in range(0, ne, chunk_experts):
                e1 = min(e0 + chunk_experts, ne)
                w13_c = dequantize_native_expert_chunk_torch(store, l, "w13", e0, e1, h, inter, device=dev_str)
                for pos, e_idx in enumerate(range(e0, e1)):
                    he, _ = _eff_gu_h_and_neff(e_idx)
                    m0_e = full_row_inv_rotate_torch(
                        torch.from_numpy(gu_q_all[e_idx]).to(dev, dtype=torch.float64) + q_off
                    )
                    s_cur = torch.from_numpy(gu_s_all[e_idx]).to(dev, dtype=torch.float16)
                    s_ref = _refit_scales_input_space_torch(w13_c[pos].to(torch.float64), m0_e, best_gu_su_f16, he, s_cur)
                    gu_s_all[e_idx] = s_ref.cpu().numpy()
                del w13_c

        gu_pack = {
            "gu_su": best_gu_su_f16.cpu().numpy(),
            "gu_w": gu_w_all if is_dl1_t4 else pack_i4_le_np(gu_q_all),
            "gu_s": gu_s_all,
            "gu_q_i8": gu_q_all,
        }
        return attn_out, gu_pack, layer_pol

    def _collect_stage_phase2_h_down(
        runner: FastInkling2GPU,
        target_layers: Sequence[int],
        gu_packs: Dict[int, Dict[str, Any]],
        v3_stats: Dict[int, V3LayerHessians],
        stage_label: str,
    ) -> None:
        """Stage-2 post-quantization `H_down` propagation through quantized `gate_up` + `softcap_swiglu(4.0, 25.0)`."""
        t0 = time.monotonic()
        tgt_set = set(target_layers)
        # Stage quantized gate_up weights as compact int8 + f16 scales on GPU for fast Stage-2 propagation.
        gpu_gu: Dict[int, Tuple[Any, Any, Any]] = {}
        for l in target_layers:
            v3_stats[l].dn_h = torch.zeros((ne, inter, inter), dtype=torch.float32, device=dev)
            v3_stats[l].dn_sum_g2 = np.zeros(ne, dtype=np.float64)
            v3_stats[l].dn_sum_g4 = np.zeros(ne, dtype=np.float64)
            v3_stats[l].dn_hits = np.zeros(ne, dtype=np.int64)
            gp = gu_packs[l]
            gpu_gu[l] = (
                torch.from_numpy(gp["gu_q_i8"]).to(dev),
                torch.from_numpy(gp["gu_s"]).to(dev, dtype=torch.float16).float(),
                torch.from_numpy(gp["gu_su"]).to(dev, dtype=torch.float16).float(),
            )

        def _dn_hook(l_idx: int, hn_np: Any, top_ids_np: Any, top_wts_np: Any) -> None:
            if l_idx not in tgt_set:
                return
            st_v3 = v3_stats[l_idx]
            q_gu_l, s_gu_l, su_gu_l = gpu_gu[l_idx]
            hn_t = torch.from_numpy(hn_np).to(dev, dtype=torch.float32)
            ids_t = torch.from_numpy(top_ids_np).to(dev, dtype=torch.long)
            wts_t = torch.from_numpy(top_wts_np).to(dev, dtype=torch.float32)
            hn_rot = full_row_rotate_torch(hn_t * su_gu_l.unsqueeze(0)).to(torch.float16).float()
            per_exp = _group_routed_tokens_torch(ids_t, wts_t)
            q_off_f = 0.0 if is_dl1_t4 else 0.5
            for e, (idx_t, w_e) in per_exp.items():
                w_hat_e = (q_gu_l[e].float() + q_off_f) * s_gu_l[e].unsqueeze(1)
                gu_out = hn_rot[idx_t] @ w_hat_e.T
                mid_e = softcap_swiglu_torch(gu_out, gate_cap=gate_cap, up_cap=up_cap)
                me_g = mid_e * w_e.unsqueeze(1)
                st_v3.dn_h[e].add_(me_g.T @ me_g)
                w64 = w_e.to(torch.float64)
                g2 = w64 * w64
                st_v3.dn_sum_g2[e] += float(g2.sum().item())
                st_v3.dn_sum_g4[e] += float((g2 * g2).sum().item())
                st_v3.dn_hits[e] += int(idx_t.numel())

        stop_v = max(last_visit_for_layer[l] for l in target_layers)
        n_batches = (len(sequences) + batch_seqs - 1) // max(1, batch_seqs)
        for b_idx, b0 in enumerate(range(0, len(sequences), max(1, batch_seqs)), start=1):
            runner.forward_logits_batch(
                sequences[b0 : b0 + batch_seqs],
                calib_layers=None,
                expert_hook=_dn_hook,
                chunk_experts=chunk_experts,
                compute_logits=False,
                stop_after_visit=stop_v,
            )
            if b_idx == n_batches or b_idx % max(1, n_batches // 2) == 0:
                print(
                    f"[v3-ptq:{stage_label}:phase2-hdown] batch {b_idx}/{n_batches} in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
        gpu_gu.clear()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    def _quantize_down_for_layer(
        store: SafetensorsStore,
        l: int,
        gu_pack: Dict[str, Any],
        st_v3: V3LayerHessians,
        layer_pol: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Quantize `down` (`T4`) on real shifted Stage-2 `g^2 H_down` + Kish `n_eff` + per-expert Cholesky `su` polish."""
        p = f"model.llm.layers.{l}"
        assert st_v3.dn_h is not None and st_v3.dn_sum_g2 is not None and st_v3.dn_hits is not None

        # Compute layer-mean H_down fallback for any dead/ultra-cold expert.
        tot_dn_g2 = float(np.sum(st_v3.dn_sum_g2))
        if tot_dn_g2 > 0.0:
            h_layer_dn = st_v3.dn_h.sum(dim=0, dtype=torch.float64) / tot_dn_g2
            h_layer_dn = 0.5 * (h_layer_dn + h_layer_dn.T)
        else:
            h_layer_dn = torch.eye(inter, device=dev, dtype=torch.float64)

        def _eff_dn_h_and_neff(e_idx: int) -> Tuple[Any, Optional[float]]:
            hits_e = int(st_v3.dn_hits[e_idx])
            s2 = float(st_v3.dn_sum_g2[e_idx])
            neff = st_v3.kish_neff_dn(e_idx)
            if hits_e <= 0 or s2 <= 0.0:
                return h_layer_dn, None
            h_exp = st_v3.dn_h[e_idx].to(torch.float64) / s2
            if hits_e < min_expert_hits:
                w_e = float(hits_e) / float(min_expert_hits)
                h_exp = w_e * h_exp + (1.0 - w_e) * h_layer_dn
            return h_exp, neff

        dn_w_all = np.empty((ne, h, inter // 2), dtype=np.uint8)
        dn_s_all = np.empty((ne, h), dtype=np.float16)
        dn_su_all = np.empty((ne, inter), dtype=np.float16)
        dn_su_accepted = 0

        for e0 in range(0, ne, chunk_experts):
            e1 = min(e0 + chunk_experts, ne)
            b_cnt = e1 - e0
            w2_c = dequantize_native_expert_chunk_torch(store, l, "w2", e0, e1, h, inter, device=dev_str)
            h_batch = torch.empty((b_cnt, inter, inter), dtype=torch.float64, device=dev)
            neffs: List[Optional[float]] = []
            dn_su_list: List[Any] = []
            for pos, e_idx in enumerate(range(e0, e1)):
                he, nf = _eff_dn_h_and_neff(e_idx)
                h_batch[pos] = he
                neffs.append(nf)
                h_diag_e = torch.clamp(torch.diagonal(he).float(), min=1e-12)
                dn_su_list.append(
                    compute_equilibration_su_torch(
                        w2_c[pos],
                        h_diag_e,
                        mode=eff_eq_mode,
                        alpha=eff_eq_alpha,
                        seed=sign_seed,
                        tensor_name=f"{p}.mlp.experts.down.{e_idx}",
                    )
                )
            t_dn_su = torch.stack(dn_su_list, dim=0)  # [B, I] f16
            if gha_iters > 0 and not is_dl1_t4:
                t_dn_su = optimize_gha_signs_batch_torch(
                    w2_c,
                    t_dn_su,
                    bits=4,
                    gha_iters=gha_iters,
                    shared=False,
                    seed=sign_seed + l * 1009 + 500 + e0,
                )

            su_d = t_dn_su.to(torch.float64)
            su_inv = 1.0 / su_d
            h_sc = h_batch * (su_d.unsqueeze(2) * su_d.unsqueeze(1))
            h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).transpose(-2, -1))
            w_rot = full_row_rotate_torch(w2_c.to(torch.float64) * su_inv.unsqueeze(1))
            if is_dl1_t4:
                q_b, s_b, pk_b = quantize_dl1_stream_ldlq_batch_torch(
                    w_rot, h_rot, "dl1_4b", damp=damp_ratio, cd_iters=cd_iters_t4
                )
                for pos, e_idx in enumerate(range(e0, e1)):
                    dn_su_all[e_idx] = t_dn_su[pos].cpu().numpy()
                    dn_s_all[e_idx] = s_b[pos].cpu().numpy()
                    dn_w_all[e_idx] = pk_b[pos].cpu().numpy()
                del pk_b
            else:
                q_b, s_b = gptq_quantize_batch_torch(
                    w_rot, h_rot, tier="t4", damp=damp_ratio, kish_neffs=neffs, cd_iters=cd_iters_t4
                )

                # Per-expert FP64 Cholesky `hrq_su` polish + strict F16 monotonicity guard + `hrq_s` refit!
                for pos, e_idx in enumerate(range(e0, e1)):
                    best_su_e, best_s_e_list, _, _, eta_e = polish_hrq_su_cholesky_group_torch(
                        [w2_c[pos]], [q_b[pos]], [s_b[pos]], t_dn_su[pos], h_batch[pos]
                    )
                    if eta_e > 0.0:
                        dn_su_accepted += 1
                    dn_su_all[e_idx] = best_su_e.cpu().numpy()
                    dn_s_all[e_idx] = best_s_e_list[0].cpu().numpy()
                    dn_w_all[e_idx] = pack_i4_le_torch(q_b[pos]).cpu().numpy()
            del w2_c, h_batch, h_sc, h_rot, w_rot, q_b, s_b

        layer_pol["down_accepted_experts"] = dn_su_accepted
        neff_vals = [st_v3.kish_neff_dn(e) for e in range(ne) if st_v3.dn_hits[e] > 0]
        kish_summary[str(l)] = {
            "min_neff": float(min(neff_vals)) if neff_vals else 0.0,
            "median_neff": float(np.median(neff_vals)) if neff_vals else 0.0,
            "min_hits": int(np.min(st_v3.dn_hits)),
        }

        return {
            "gu_su": gu_pack["gu_su"],
            "gu_w": gu_pack["gu_w"],
            "gu_s": gu_pack["gu_s"],
            "dn_w": dn_w_all,
            "dn_s": dn_s_all,
            "dn_su": dn_su_all,
            "exp_bits": 4,
            "gu_bits": 4,
            "dn_bits": 4,
        }

    def _run_stage(
        runner: FastInkling2GPU,
        store: SafetensorsStore,
        stage_layers: Sequence[int],
        stage_label: str,
        is_refit: bool = False,
    ) -> None:
        if not stage_layers:
            return
        pending: List[int] = []
        for l in stage_layers:
            ck = _load_ckpt(l, is_refit=is_refit)
            if ck is not None:
                a_out, e_out = ck["attn_out"], ck["exp_out"]
                quant_layers[l] = (a_out, e_out)
                runner.install_quantized_layer(l, a_out, e_out, 4, act_f16=True, dn_bits=4, attn_bits=8)
                su_polish_stats[f"{stage_label}_L{l:02d}"] = ck.get("su_polish", {"resumed": True})
                print(f"[v3-ptq:{stage_label}] resumed layer {l:02d} from checkpoint", flush=True)
            else:
                pending.append(l)
        if not pending:
            return

        attn_stats, v3_stats = _collect_stage_phase1(runner, pending, stage_label)
        attn_pending: Dict[int, Dict[str, Any]] = {}
        gu_pending: Dict[int, Dict[str, Any]] = {}
        pol_pending: Dict[int, Dict[str, Any]] = {}
        for l in pending:
            a_out, gu_pk, pol = _quantize_attn_and_gu_for_layer(store, l, attn_stats[l], v3_stats[l])
            attn_pending[l] = a_out
            gu_pending[l] = gu_pk
            pol_pending[l] = pol
            # Free gu_h for layer l immediately after gate_up quantization!
            v3_stats[l].gu_h = None

        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Stage-2 post-quantization H_down propagation on the quantized gate_up projections.
        _collect_stage_phase2_h_down(runner, pending, gu_pending, v3_stats, stage_label)

        for l in pending:
            t_l0 = time.monotonic()
            e_out = _quantize_down_for_layer(store, l, gu_pending[l], v3_stats[l], pol_pending[l])
            a_out = attn_pending[l]
            quant_layers[l] = (a_out, e_out)
            su_polish_stats[f"{stage_label}_L{l:02d}"] = pol_pending[l]
            cp = _ckpt_path(l, is_refit=is_refit)
            if cp is not None:
                save_layer_checkpoint_atomic(
                    cp,
                    {
                        "layer": l,
                        "stage": stage_label,
                        "eq_mode": eff_eq_mode,
                        "eq_alpha": eff_eq_alpha,
                        "attn_out": a_out,
                        "exp_out": e_out,
                        "su_polish": pol_pending[l],
                    },
                )
            runner.install_quantized_layer(l, a_out, e_out, 4, act_f16=True, dn_bits=4, attn_bits=8)
            v3_stats[l].dn_h = None
            gu_pending[l].pop("gu_q_i8", None)
            print(
                f"[v3-ptq:{stage_label}] layer {l:02d} done in {time.monotonic() - t_l0:.1f}s "
                f"(su_dn_acc={pol_pending[l].get('down_accepted_experts', 0)}/{ne})",
                flush=True,
            )

        del attn_stats, v3_stats, attn_pending, gu_pending
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    with FastInkling2GPU(src_dir, act_f16=False, torch_device=dev_str, load_unembed=False) as runner, SafetensorsStore(
        src_dir
    ) as store:
        # Stage 1: Prelude (L0..core_start-1)
        _run_stage(runner, store, prelude_ids, "prelude", is_refit=False)
        # Stage 2a: Looped Core (core_start..core_end-1) on quantized prelude
        _run_stage(runner, store, core_ids, "core_init", is_refit=False)
        # Stage 2b: Loop-Refit on real quantized 3-pass loop residual stream (incl. Stage-2 H_down!)
        if loop_refit and core_ids:
            _run_stage(runner, store, core_ids, "core_loop_refit", is_refit=True)
        # Stage 3: Tail (core_end..n_layers-1)
        _run_stage(runner, store, tail_ids, "tail", is_refit=False)

        # Collect exact quantized-trunk unembed Hessian.
        un_acc = {"h": np.zeros((h, h), dtype=np.float64), "sq": np.zeros(h, dtype=np.float64), "tokens": 0}
        for b0 in range(0, len(sequences), max(1, batch_seqs)):
            runner.forward_logits_batch(
                sequences[b0 : b0 + batch_seqs],
                unembed_acc=un_acc,
                chunk_experts=chunk_experts,
                compute_logits=False,
            )
        unembed_h = un_acc["h"] / float(max(un_acc["tokens"], 1))

        # Release runner VRAM before Zipf head quantization & export.
        runner.layers_w.clear()
        runner.close()
        del shared_dn_scratch, shared_gu_sq_scratch, shared_dn_sq_scratch
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Export exact verified `hrnax-v4` sharded pack (`13.79 GiB` BF16 embed or `13.36 GiB` INT8 embed).
        writer = ShardedSafetensorsWriter(dst_dir, max_shard_bytes=max_shard_bytes)

        def copy_plain(name: str) -> None:
            m = store.meta(name)
            writer.add_raw(name, m.dtype, m.shape, store.raw_bytes(name))

        if int8_embed:
            w_emb = store.load_f32_np("model.llm.embed.weight")
            q_e, s_e = quantize_embed_int8_torch(torch.from_numpy(w_emb).to(dev), block_size=128)
            writer.add_numpy("model.llm.embed.hrq_w", q_e.cpu().numpy(), "I8")
            writer.add_numpy("model.llm.embed.hrq_s", s_e.cpu().numpy(), "F16")
            del w_emb, q_e, s_e
        else:
            copy_plain("model.llm.embed.weight")

        copy_plain("model.llm.embed_norm.weight")
        copy_plain("model.llm.norm.weight")

        # Zipf 16,384 T8 / 184,640 T4 unembed head with v3 heq + GPTQ/CD + Cholesky `hrq_su` polish.
        w_un = store.load_f32_np("model.llm.unembed.weight")
        z_res, head_pol = _quantize_zipf_head_v3_torch(
            w_un,
            unembed_h,
            eff_vocab_perm,
            eff_t8_rows,
            eq_mode=eff_eq_mode,
            eq_alpha=eff_eq_alpha,
            damp_ratio=damp_ratio,
            cd_iters=cd_iters_t8,
            sign_seed=sign_seed,
            device=dev,
        )
        su_polish_stats["unembed_zipf"] = head_pol
        writer.add_numpy("model.llm.unembed.hrq_w_t8", z_res["hrq_w_t8"], "I8")
        writer.add_numpy("model.llm.unembed.hrq_s_t8", z_res["hrq_s_t8"], "F16")
        writer.add_numpy("model.llm.unembed.hrq_w_t4", z_res["hrq_w_t4"], "U8")
        writer.add_numpy("model.llm.unembed.hrq_s_t4", z_res["hrq_s_t4"], "F16")
        writer.add_numpy("model.llm.unembed.hrq_su", z_res["hrq_su"], "F16")
        writer.add_numpy("model.llm.unembed.hrq_vocab_perm", z_res["hrq_vocab_perm"], "U32")
        del w_un, z_res

        for n in range(max(n_layers - 1, 0)):
            copy_plain(f"model.llm.attn_res.attn_queries.{n}")
        for n in range(n_layers):
            copy_plain(f"model.llm.attn_res.mlp_queries.{n}")
        copy_plain("model.llm.attn_res.output_query")
        copy_plain("model.llm.middle_cycle_cross_pass_queries")
        copy_plain("model.llm.middle_cycle_cross_pass_kv_queries")

        for l in range(n_layers):
            p = f"model.llm.layers.{l}"
            a = f"{p}.attn"
            full = is_full_layer(tc, l)
            a_out, e_out = quant_layers[l]
            if full:
                writer.add_numpy(f"{a}.q_in.hrq_su", a_out["su_q"], "F16")
                writer.add_numpy(f"{a}.k_in.hrq_su", a_out["su_k"], "F16")
                writer.add_numpy(f"{a}.v_in.hrq_su", a_out["su_v"], "F16")
            else:
                writer.add_numpy(f"{a}.in.hrq_su", a_out["su_in"], "F16")
            for pname in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
                writer.add_numpy(f"{a}.{pname}.hrq_w", a_out[f"{pname}_w"], "I8")
                writer.add_numpy(f"{a}.{pname}.hrq_s", a_out[f"{pname}_s"], "F16")
            writer.add_numpy(f"{a}.wo_ud.hrq_su", a_out["su_o"], "F16")

            copy_plain(f"{a}.attn_sink_proj.weight")
            copy_plain(f"{a}.q_l2_clip.scale")
            copy_plain(f"{a}.rel_l2_clip.scale")
            copy_plain(f"{a}.rel_logits_proj.proj")
            if full:
                for kv in ("k", "v"):
                    copy_plain(f"{a}.{kv}_sconv.static_w")
                    copy_plain(f"{a}.{kv}_sconv.weight_proj")
                for nm in ("q", "k", "v"):
                    copy_plain(f"{p}.{nm}_input_norm.weight")
            else:
                for kv in ("k", "v"):
                    copy_plain(f"{a}.{kv}_sconv.weight")
                copy_plain(f"{p}.attn_norm.weight")
            copy_plain(f"{p}.attn_sconv.weight")
            copy_plain(f"{p}.mlp_sconv.weight")
            copy_plain(f"{p}.mlp_norm.weight")
            copy_plain(f"{p}.mlp.gate.weight")
            copy_plain(f"{p}.mlp.gate.bias")
            if is_looped_layer(tc, l):
                for g in ("attn", "k", "v", "mlp"):
                    cp = f"{p}.controllers.{g}"
                    copy_plain(f"{cp}.down_weight")
                    copy_plain(f"{cp}.forget_weight")
                    copy_plain(f"{cp}.gain_weight")

            ep = f"{p}.mlp.experts"
            writer.add_numpy(f"{ep}.gate_up.hrq_w", e_out["gu_w"], "U8")
            writer.add_numpy(f"{ep}.gate_up.hrq_s", e_out["gu_s"], "F16")
            writer.add_numpy(f"{ep}.gate_up.hrq_su", e_out["gu_su"], "F16")
            writer.add_numpy(f"{ep}.down.hrq_w", e_out["dn_w"], "U8")
            writer.add_numpy(f"{ep}.down.hrq_s", e_out["dn_s"], "F16")
            writer.add_numpy(f"{ep}.down.hrq_su", e_out["dn_su"], "F16")

        for vname in sorted(k for k in store.tensors if k.startswith("model.visual.")):
            copy_plain(vname)

    shard_summary = writer.finalize()
    out_cfg = json.loads(json.dumps(cfg))
    expert_tiers = ["t4"] * n_layers
    attn_tiers = ["t8"] * n_layers
    out_cfg["quantization_config"] = build_quantization_config(
        block_size=None,
        int8_embed=int8_embed,
        format_version=4,
        expert_tiers=expert_tiers,
        attn_tiers=attn_tiers,
        head_tier="zipf_t8_t4",
        head_t8_rows=eff_t8_rows,
    )
    if t4_codec != "t4":
        out_cfg["quantization_config"]["t4_codec"] = t4_codec
    with open(os.path.join(dst_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(out_cfg, fh, indent=2)

    copied_aux: List[str] = []
    for fn in AUX_FILES_TO_COPY:
        sp = os.path.join(src_dir, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(dst_dir, fn))
            copied_aux.append(fn)

    strip_appledouble_files(dst_dir)
    verify = verify_hrnax_pack(dst_dir)
    if not verify["ok"]:
        raise RuntimeError(f"v3 PTQ hrnax-v4 pack failed verify_hrnax_pack: {verify}")
    _write_sha256sums(dst_dir)

    budget = compute_resident_budget(
        out_cfg,
        format_version=4,
        int8_embed=int8_embed,
        expert_tiers=expert_tiers,
        attn_tiers=attn_tiers,
        head_tier="zipf_t8_t4",
        head_t8_rows=eff_t8_rows,
    )
    report: Dict[str, Any] = {
        "pipeline": "inkling2_v3_ptq",
        "dst_dir": os.path.abspath(dst_dir),
        "format_version": 4,
        "int8_embed": bool(int8_embed),
        "eq_mode": eff_eq_mode,
        "eq_alpha": eff_eq_alpha,
        "eq_ab_report": ab_report,
        "loop_refit": bool(loop_refit),
        "head_t8_rows": eff_t8_rows,
        "quantization_config": out_cfg["quantization_config"],
        "shards": shard_summary,
        "copied_aux": copied_aux,
        "budget": budget,
        "total_gib": round(float(budget["total_bytes"]) / float(GIB), 4),
        "verify": verify,
        "su_polish": su_polish_stats,
        "kish_summary": kish_summary,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
    }
    if json_out:
        atomic_write_json(json_out, report)
    return report


# ---------------------------------------------------------------------------
# Standalone CLI (`python3 -m tools.hrnax.inkling2_v3_ptq`)
# ---------------------------------------------------------------------------


def _load_jsonl_sequences(path: str, max_seqs: Optional[int] = None, seq_len: Optional[int] = None) -> List[List[int]]:
    seqs: List[List[int]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids = obj["input_ids"] if isinstance(obj, dict) else obj
            if seq_len is not None:
                ids = ids[: int(seq_len)]
            if ids:
                seqs.append([int(x) for x in ids])
            if max_seqs is not None and len(seqs) >= int(max_seqs):
                break
    return seqs


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Inkling 2 Mini v3 PTQ (`Speed v1.5`, drop-in `hrnax-v4`)")
    ap.add_argument("--src", required=True, help="Native Inkling 2 Mini checkpoint directory")
    ap.add_argument("--dst", required=True, help="Output `hrnax-v4` pack directory")
    ap.add_argument("--calib-tokens", required=True, help="Calibration token sequences JSONL (`calib_512.jsonl`)")
    ap.add_argument("--calib-seqs", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--ckpt-dir", default=None, help="Atomic per-layer checkpoint directory (e.g. Google Drive)")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing layer checkpoints")
    ap.add_argument("--eq-mode", choices=("auto", "heq", "smoothquant"), default="heq")
    ap.add_argument("--eq-alpha", type=float, default=None)
    ap.add_argument("--run-eq-ab", action="store_true", help="Run 4-layer A/B on L0,L6,L12,L23 before PTQ")
    ap.add_argument("--ab-layers", default="0,6,12,23")
    ap.add_argument("--int8-embed", action="store_true", help="Use INT8 block_128 embed (Track B B0-i8)")
    ap.add_argument("--head-t8-rows", type=int, default=None)
    ap.add_argument("--no-loop-refit", action="store_true")
    ap.add_argument("--damp-ratio", type=float, default=0.01)
    ap.add_argument("--cd-iters-t4", type=int, default=2)
    ap.add_argument("--cd-iters-t8", type=int, default=1)
    ap.add_argument("--gha-iters", type=int, default=12)
    ap.add_argument("--min-expert-hits", type=int, default=64)
    ap.add_argument("--batch-seqs", type=int, default=16)
    ap.add_argument("--chunk-experts", type=int, default=32)
    ap.add_argument("--t4-codec", choices=("t4", "dl1_4b"), default="t4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json-out", default=None)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    seqs = _load_jsonl_sequences(args.calib_tokens, max_seqs=args.calib_seqs, seq_len=args.seq_len)
    if not seqs:
        raise SystemExit(f"no calibration sequences loaded from {args.calib_tokens}")
    ab_lyrs = [int(x) for x in args.ab_layers.split(",") if x.strip()]
    res = quantize_inkling2_v3_ptq(
        src_dir=args.src,
        dst_dir=args.dst,
        sequences=seqs,
        ckpt_dir=args.ckpt_dir,
        resume=not args.no_resume,
        eq_mode=args.eq_mode,
        eq_alpha=args.eq_alpha,
        run_eq_ab=args.run_eq_ab,
        ab_layers=ab_lyrs,
        int8_embed=args.int8_embed,
        head_t8_rows=args.head_t8_rows,
        loop_refit=not args.no_loop_refit,
        damp_ratio=args.damp_ratio,
        cd_iters_t4=args.cd_iters_t4,
        cd_iters_t8=args.cd_iters_t8,
        gha_iters=args.gha_iters,
        min_expert_hits=args.min_expert_hits,
        batch_seqs=args.batch_seqs,
        chunk_experts=args.chunk_experts,
        t4_codec=args.t4_codec,
        device=args.device,
        json_out=args.json_out,
    )
    print(json.dumps({"ok": True, "dst_dir": res["dst_dir"], "total_gib": res["total_gib"], "eq_mode": res["eq_mode"], "eq_alpha": res["eq_alpha"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
