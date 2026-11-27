"""Orthogonal 2-stage full-row Hadamard rotation (`Q = (I_NB x H_128) * P * (I_NB x H_128)`),
deterministic `SplitMix64` per-tensor signs, and fused `rms_hfull` oracle.

Matches `crates/hrnax-ref/src/{rng,rotate}.rs` and `rms_hfull.metal` bit-for-bit.
Provides:
  - Pure-Python stdlib `f64` oracle (`*_py`) with zero third-party dependencies.
  - Vectorized NumPy `float64`/`float32` implementations (`*_np`).
  - Vectorized PyTorch `float64`/`float32` GPU/CPU implementations (`*_torch`).
"""

from __future__ import annotations

import math
import struct
from typing import List, Sequence, Tuple

HAD_BLOCK = 128
DEFAULT_SIGN_SEED = 0x4852_4E41_5856_3031
_MASK64 = (1 << 64) - 1


def fnv1a_64(name: str, salt: int = DEFAULT_SIGN_SEED) -> int:
    """64-bit FNV-1a hash of little-endian `salt` bytes followed by UTF-8 `name` bytes."""
    h = 0xCBF2_9CE4_8422_2325
    prime = 0x0100_0000_01B3
    for b in (salt & _MASK64).to_bytes(8, "little"):
        h ^= b
        h = (h * prime) & _MASK64
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * prime) & _MASK64
    return h


class SplitMix64:
    """Deterministic SplitMix64 matching `hrnax_ref::rng::SplitMix64` identically."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & _MASK64

    @classmethod
    def from_name(cls, name: str, salt: int = DEFAULT_SIGN_SEED) -> "SplitMix64":
        return cls(fnv1a_64(name, salt))

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E37_79B9_7F4A_7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def uniform_f64(self) -> float:
        return (self.next_u64() >> 11) / float(1 << 53)


def tensor_signs_py(name: str, length: int, seed: int = DEFAULT_SIGN_SEED) -> List[float]:
    """Deterministic +1.0 / -1.0 signs matching `hrnax_ref::rng::tensor_signs_f64`."""
    rng = SplitMix64.from_name(name, seed)
    return [-1.0 if (rng.next_u64() >> 63) == 1 else 1.0 for _ in range(length)]


def _f64_to_f16_bytes(v: float) -> bytes:
    """Round f64 -> f32 -> IEEE-754 binary16 little-endian bytes (matches Rust `half::f16::from_f32(v as f32)`)."""
    v32 = struct.unpack("<f", struct.pack("<f", v))[0]
    try:
        return struct.pack("<e", v32)
    except OverflowError:
        # Match IEEE-754 f32->f16 overflow to +/-inf.
        bits = 0xFC00 if math.copysign(1.0, v32) < 0.0 else 0x7C00
        return struct.pack("<H", bits)


def fwht_py(buf: Sequence[float], b: int = HAD_BLOCK) -> List[float]:
    """Normalized Sylvester Walsh-Hadamard transform along contiguous blocks of length `b`."""
    if b <= 0 or (b & (b - 1)) != 0:
        raise ValueError(f"block size {b} must be a positive power of two")
    n = len(buf)
    if n % b != 0:
        raise ValueError(f"length {n} must be divisible by {b}")
    out = [float(v) for v in buf]
    inv_sqrt = 1.0 / math.sqrt(float(b))
    for off in range(0, n, b):
        length = 1
        while length < b:
            step = length * 2
            for base in range(off, off + b, step):
                for j in range(length):
                    u = out[base + j]
                    v = out[base + j + length]
                    out[base + j] = u + v
                    out[base + j + length] = u - v
            length = step
        for i in range(off, off + b):
            out[i] *= inv_sqrt
    return out


def full_row_rotate_py(buf: Sequence[float], k: int) -> List[float]:
    """Forward 2-stage orthogonal rotation `Q = (I_NB x H_128) * P * (I_NB x H_128)`."""
    if k <= 0 or k % HAD_BLOCK != 0:
        raise ValueError(f"k={k} must be a positive multiple of {HAD_BLOCK}")
    if len(buf) % k != 0:
        raise ValueError(f"length {len(buf)} must be a multiple of k={k}")
    nb = k // HAD_BLOCK
    out: List[float] = []
    for off in range(0, len(buf), k):
        s1 = fwht_py(buf[off : off + k], HAD_BLOCK)
        perm = [0.0] * k
        for sg in range(nb):
            dst = sg * HAD_BLOCK
            for q in range(HAD_BLOCK):
                perm[dst + q] = s1[q * nb + sg]
        out.extend(fwht_py(perm, HAD_BLOCK))
    return out


def full_row_inv_rotate_py(buf: Sequence[float], k: int) -> List[float]:
    """Exact transpose/inverse `Q^T = (I_NB x H_128) * P^{-1} * (I_NB x H_128)`."""
    if k <= 0 or k % HAD_BLOCK != 0:
        raise ValueError(f"k={k} must be a positive multiple of {HAD_BLOCK}")
    if len(buf) % k != 0:
        raise ValueError(f"length {len(buf)} must be a multiple of k={k}")
    nb = k // HAD_BLOCK
    out: List[float] = []
    for off in range(0, len(buf), k):
        s1 = fwht_py(buf[off : off + k], HAD_BLOCK)
        perm = [0.0] * k
        for sg in range(nb):
            src = sg * HAD_BLOCK
            for q in range(HAD_BLOCK):
                perm[q * nb + sg] = s1[src + q]
        out.extend(fwht_py(perm, HAD_BLOCK))
    return out


def row_mid_riser_scalar_py(x_rot: Sequence[float], m: int, k: int) -> List[float]:
    """Exact mid-riser row scalar `c[m] = 0.5 * sum_k x_rot[m, k]`."""
    if len(x_rot) != m * k:
        raise ValueError(f"expected {m * k} elements, got {len(x_rot)}")
    return [0.5 * sum(x_rot[r * k : (r + 1) * k]) for r in range(m)]


def rms_norm_py(
    x: Sequence[float], w: Sequence[float], m: int, k: int, eps: float = 1e-6
) -> List[float]:
    """Plain `RMSNorm(x, w, eps)` in f64."""
    if len(x) != m * k or len(w) != k:
        raise ValueError("shape mismatch in rms_norm_py")
    out = [0.0] * (m * k)
    for r in range(m):
        base = r * k
        sq = sum(x[base + c] * x[base + c] for c in range(k))
        inv_rms = 1.0 / math.sqrt(sq / float(k) + eps)
        for c in range(k):
            out[base + c] = x[base + c] * inv_rms * w[c]
    return out


def rms_hfull_py(
    x: Sequence[float],
    w: Sequence[float],
    su_inv: Sequence[float],
    m: int,
    k: int,
    eps: float = 1e-6,
) -> Tuple[List[float], List[float]]:
    """Fused `RMSNorm * su_inv -> Q` returning `(x_rot_f64, c_row_f64)`."""
    y = rms_norm_py(x, w, m, k, eps)
    for r in range(m):
        base = r * k
        for c in range(k):
            y[base + c] *= su_inv[c]
    y_rot = full_row_rotate_py(y, k)
    c_row = row_mid_riser_scalar_py(y_rot, m, k)
    return y_rot, c_row


def rms_hfull_f16_py(
    x: Sequence[float],
    w: Sequence[float],
    su_inv: Sequence[float],
    m: int,
    k: int,
    eps: float = 1e-6,
) -> Tuple[bytes, List[float], List[float]]:
    """Fused `rms_hfull` returning `(y_f16_le_bytes, y_f16_as_f64, c_row_f64)`."""
    y_rot, c_row = rms_hfull_py(x, w, su_inv, m, k, eps)
    raw = b"".join(_f64_to_f16_bytes(v) for v in y_rot)
    y_rounded = [struct.unpack("<e", raw[i : i + 2])[0] for i in range(0, len(raw), 2)]
    return raw, y_rounded, c_row


# ---------------------------------------------------------------------------
# Vectorized NumPy backend
# ---------------------------------------------------------------------------

_H128_NP_CACHE = {}


def _get_h128_np(dtype):
    import numpy as np

    key = np.dtype(dtype)
    mat = _H128_NP_CACHE.get(key)
    if mat is None:
        h = np.array([[1.0]], dtype=np.float64)
        for _ in range(7):
            h = np.block([[h, h], [h, -h]])
        h = (h / math.sqrt(float(HAD_BLOCK))).astype(key)
        _H128_NP_CACHE[key] = h
        mat = h
    return mat


def tensor_signs_np(name: str, length: int, seed: int = DEFAULT_SIGN_SEED, dtype=None):
    import numpy as np

    dt = np.float64 if dtype is None else dtype
    return np.asarray(tensor_signs_py(name, length, seed), dtype=dt)


def fwht_128_np(x):
    """Normalized Sylvester WHT H_128 along the last axis (multiple of 128)."""
    import numpy as np

    arr = np.asarray(x)
    k = arr.shape[-1]
    if k <= 0 or k % HAD_BLOCK != 0:
        raise ValueError(f"last dim {k} must be a positive multiple of {HAD_BLOCK}")
    h128 = _get_h128_np(arr.dtype)
    reshaped = arr.reshape(*arr.shape[:-1], k // HAD_BLOCK, HAD_BLOCK)
    # H_128 is symmetric, so x @ H_128 applies H_128 to each 128-element block.
    return (reshaped @ h128).reshape(arr.shape)


def full_row_rotate_np(x):
    """Vectorized NumPy `Q = (I_NB x H_128) * P * (I_NB x H_128)` along the last axis."""
    import numpy as np

    arr = np.asarray(x)
    k = arr.shape[-1]
    if k <= 0 or k % HAD_BLOCK != 0:
        raise ValueError(f"last dim {k} must be a positive multiple of {HAD_BLOCK}")
    nb = k // HAD_BLOCK
    lead = arr.shape[:-1]
    s1 = fwht_128_np(arr)
    # P: output (sg, q) <- input (q * NB + sg) == reshape(..., 128, NB).swapaxes(-2, -1)
    perm = s1.reshape(*lead, HAD_BLOCK, nb).swapaxes(-2, -1).reshape(*lead, k)
    return fwht_128_np(perm)


def full_row_inv_rotate_np(x):
    """Vectorized NumPy `Q^T = (I_NB x H_128) * P^{-1} * (I_NB x H_128)` along the last axis."""
    import numpy as np

    arr = np.asarray(x)
    k = arr.shape[-1]
    if k <= 0 or k % HAD_BLOCK != 0:
        raise ValueError(f"last dim {k} must be a positive multiple of {HAD_BLOCK}")
    nb = k // HAD_BLOCK
    lead = arr.shape[:-1]
    s1 = fwht_128_np(arr)
    perm = s1.reshape(*lead, nb, HAD_BLOCK).swapaxes(-2, -1).reshape(*lead, k)
    return fwht_128_np(perm)


def row_mid_riser_scalar_np(x_rot):
    """Exact mid-riser row scalar `c = 0.5 * sum_k x_rot[..., k]`."""
    import numpy as np

    return 0.5 * np.sum(np.asarray(x_rot, dtype=np.float64), axis=-1)


def rms_hfull_np(x, w, su_inv, eps: float = 1e-6, out_f16: bool = True):
    """Vectorized NumPy `rms_hfull` returning `(y_rot, c_row)`.

    When `out_f16=True`, `y_rot` is cast to `np.float16` after computing `c_row` in `float64`,
    matching `rms_hfull.metal` and `hrnax_ref::rotate::rms_hfull_f16`.
    """
    import numpy as np

    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(w, dtype=np.float64)
    suf = np.asarray(su_inv, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv_rms * (wf * suf)
    y_rot = full_row_rotate_np(y)
    c_row = 0.5 * np.sum(y_rot, axis=-1)
    if out_f16:
        y_out = y_rot.astype(np.float32).astype(np.float16)
    else:
        y_out = y_rot
    return y_out, c_row


# ---------------------------------------------------------------------------
# Vectorized PyTorch backend (CPU & CUDA for Colab / RTX 3090)
# ---------------------------------------------------------------------------

_H128_TORCH_CACHE = {}


def _get_h128_torch(device, dtype):
    import torch

    key = (str(device), dtype)
    mat = _H128_TORCH_CACHE.get(key)
    if mat is None:
        h = torch.tensor([[1.0]], dtype=torch.float64)
        for _ in range(7):
            top = torch.cat([h, h], dim=1)
            bot = torch.cat([h, -h], dim=1)
            h = torch.cat([top, bot], dim=0)
        h = (h / math.sqrt(float(HAD_BLOCK))).to(device=device, dtype=dtype).contiguous()
        _H128_TORCH_CACHE[key] = h
        mat = h
    return mat


def tensor_signs_torch(
    name: str, length: int, seed: int = DEFAULT_SIGN_SEED, device=None, dtype=None
):
    import torch

    dt = torch.float32 if dtype is None else dtype
    return torch.tensor(tensor_signs_py(name, length, seed), device=device, dtype=dt)


def fwht_128_torch(x):
    """Vectorized PyTorch normalized Sylvester WHT `H_128` along the last axis."""
    k = x.shape[-1]
    if k <= 0 or k % HAD_BLOCK != 0:
        raise ValueError(f"last dim {k} must be a positive multiple of {HAD_BLOCK}")
    h128 = _get_h128_torch(x.device, x.dtype)
    lead = x.shape[:-1]
    return (x.reshape(*lead, k // HAD_BLOCK, HAD_BLOCK) @ h128).reshape(x.shape)


def full_row_rotate_torch(x):
    """Vectorized PyTorch `Q = (I_NB x H_128) * P * (I_NB x H_128)` along the last axis."""
    k = x.shape[-1]
    if k <= 0 or k % HAD_BLOCK != 0:
        raise ValueError(f"last dim {k} must be a positive multiple of {HAD_BLOCK}")
    nb = k // HAD_BLOCK
    lead = x.shape[:-1]
    s1 = fwht_128_torch(x)
    perm = s1.reshape(*lead, HAD_BLOCK, nb).transpose(-2, -1).contiguous().reshape(*lead, k)
    return fwht_128_torch(perm)


def full_row_inv_rotate_torch(x):
    """Vectorized PyTorch `Q^T = (I_NB x H_128) * P^{-1} * (I_NB x H_128)` along the last axis."""
    k = x.shape[-1]
    if k <= 0 or k % HAD_BLOCK != 0:
        raise ValueError(f"last dim {k} must be a positive multiple of {HAD_BLOCK}")
    nb = k // HAD_BLOCK
    lead = x.shape[:-1]
    s1 = fwht_128_torch(x)
    perm = s1.reshape(*lead, nb, HAD_BLOCK).transpose(-2, -1).contiguous().reshape(*lead, k)
    return fwht_128_torch(perm)


def row_mid_riser_scalar_torch(x_rot):
    """Exact mid-riser row scalar `c = 0.5 * sum_k x_rot[..., k]`."""
    import torch

    return 0.5 * x_rot.to(torch.float64).sum(dim=-1)


def rms_hfull_torch(x, w, su_inv, eps: float = 1e-6, out_f16: bool = True, compute_dtype=None):
    """Vectorized PyTorch `rms_hfull` returning `(y_rot, c_row)`."""
    import torch

    dt = torch.float32 if compute_dtype is None else compute_dtype
    xf = x.to(dt)
    wf = w.to(dt)
    suf = su_inv.to(dt)
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv_rms * (wf * suf)
    y_rot = full_row_rotate_torch(y)
    c_row = 0.5 * y_rot.sum(dim=-1)
    if out_f16:
        y_out = y_rot.to(torch.float32).to(torch.float16)
    else:
        y_out = y_rot
    return y_out, c_row
