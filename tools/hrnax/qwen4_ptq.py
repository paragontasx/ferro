"""Qwen4-35B-A3B `hrnax-v6` PTQ primitives: bit-exact `T6` (`4*q_hi + q_lo`), global Zipf Lagrange
rate-distortion expert tier allocator with tail-layer floor (`L38-39 >= T6`), Zipf `248K` head
permutation builder, and GPU-batched `L0 -> L39` sequential PTQ (`GHA + FP64 Cholesky GPTQ + CD`).

Matches `crates/hrnax-ref/src/quant.rs` bit-for-bit on `T6`, `T4`, `T8`, and `INT8 block_128` embed.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .quant import (
    MIN_SCALE_F16,
    _sanitize_scale_f16_py,
    mid_riser_quant_scalar_py,
    pack_i4_le_np,
    pack_i4_le_py,
    pack_u2_le_py,
    quantize_embed_int8_np,
    sanitize_scales_f16_np,
    unpack_i4_le_np,
    unpack_i4_le_py,
    unpack_u2_le_py,
)
from .qwen4_source import QWEN4_SPECIAL_TOKEN_START, QWEN4_VOCAB_SIZE, Qwen4TextConfig
from .rotation import (
    DEFAULT_SIGN_SEED,
    full_row_inv_rotate_np,
    full_row_rotate_np,
    tensor_signs_np,
)

# ---------------------------------------------------------------------------
# Bit-exact T6 (`q6 = 4 * q_hi(i4) + q_lo(u2) in [-32, 31]`) pure-Python + NumPy
# ---------------------------------------------------------------------------


def _div_rem_euclid_4(q6: int) -> Tuple[int, int]:
    """Exact Rust `i32::div_euclid(4)` & `rem_euclid(4)` -> `(hi in [-8..7], lo in [0..3])`."""
    lo = q6 & 3
    hi = (q6 - lo) >> 2
    return hi, lo


def quantize_row_t6_py(w: Sequence[float], n: int, k: int) -> Tuple[List[int], List[int], List[float]]:
    """Pure-Python per-row mid-riser `T6` matching `crates/hrnax-ref/src/quant.rs::quantize_row_t6`."""
    if len(w) != n * k:
        raise ValueError("shape mismatch in quantize_row_t6_py")
    q_hi: List[int] = []
    q_lo: List[int] = []
    scales: List[float] = []
    for r in range(n):
        row = w[r * k : (r + 1) * k]
        max_abs = max((abs(v) for v in row), default=0.0)
        s = _sanitize_scale_f16_py(1.0 if max_abs == 0.0 else max_abs / 31.5)
        scales.append(s)
        for v in row:
            q6 = mid_riser_quant_scalar_py(v, s, -32, 31)
            hi, lo = _div_rem_euclid_4(q6)
            q_hi.append(hi)
            q_lo.append(lo)
    return q_hi, q_lo, scales


def quantize_row_t6_clipped_py(
    w: Sequence[float],
    h_diag: Optional[Sequence[float]],
    n: int,
    k: int,
    clip_steps: int = 24,
    clip_min: float = 0.80,
) -> Tuple[List[int], List[int], List[float]]:
    """Pure-Python clipped `T6` matching `crates/hrnax-ref/src/quant.rs::quantize_row_t6_clipped`."""
    if len(w) != n * k:
        raise ValueError("shape mismatch in quantize_row_t6_clipped_py")
    if h_diag is not None and len(h_diag) != k:
        raise ValueError("h_diag length mismatch")
    q_hi: List[int] = []
    q_lo: List[int] = []
    scales: List[float] = []
    denom = float(clip_steps - 1) if clip_steps > 1 else 1.0
    for r in range(n):
        row = w[r * k : (r + 1) * k]
        max_abs = max((abs(v) for v in row), default=0.0)
        if max_abs == 0.0:
            scales.append(_sanitize_scale_f16_py(1.0))
            q_hi.extend([0] * k)
            q_lo.extend([0] * k)
            continue
        best_s = _sanitize_scale_f16_py(max_abs / 31.5)
        best_err = math.inf
        for step in range(clip_steps):
            ratio = 1.0 if clip_steps == 1 else clip_min + (1.0 - clip_min) * (step / denom)
            cand = _sanitize_scale_f16_py((max_abs * ratio) / 31.5)
            err = 0.0
            if h_diag is not None:
                for v, hk in zip(row, h_diag):
                    q = mid_riser_quant_scalar_py(v, cand, -32, 31)
                    d = v - cand * (q + 0.5)
                    err += hk * d * d
            else:
                for v in row:
                    q = mid_riser_quant_scalar_py(v, cand, -32, 31)
                    d = v - cand * (q + 0.5)
                    err += d * d
            if err < best_err:
                best_err = err
                best_s = cand
        scales.append(best_s)
        for v in row:
            q6 = mid_riser_quant_scalar_py(v, best_s, -32, 31)
            hi, lo = _div_rem_euclid_4(q6)
            q_hi.append(hi)
            q_lo.append(lo)
    return q_hi, q_lo, scales


def pack_t6_le_py(q_hi: Sequence[int], q_lo: Sequence[int]) -> Tuple[bytes, bytes]:
    if len(q_hi) != len(q_lo):
        raise ValueError("pack_t6_le requires equal lengths")
    return pack_i4_le_py(q_hi), pack_u2_le_py(q_lo)


def unpack_t6_le_py(w_hi: bytes, w_lo: bytes) -> List[int]:
    if len(w_hi) != len(w_lo) * 2:
        raise ValueError("unpack_t6_le requires len(w_hi) == 2 * len(w_lo)")
    hi = unpack_i4_le_py(w_hi)
    lo = unpack_u2_le_py(w_lo)
    return [(h << 2) | l for h, l in zip(hi, lo)]


def pack_u2_le_np(q_lo: Any) -> Any:
    import numpy as np

    arr = np.asarray(q_lo, dtype=np.uint8)
    if arr.shape[-1] % 4 != 0:
        raise ValueError(f"pack_u2_le_np requires last dim % 4 == 0, got {arr.shape}")
    if np.any(arr > 3):
        raise ValueError("pack_u2_le_np values must be in [0, 3]")
    a = arr[..., 0::4]
    b = arr[..., 1::4]
    c = arr[..., 2::4]
    d = arr[..., 3::4]
    return (a | (b << 2) | (c << 4) | (d << 6)).astype(np.uint8)


def unpack_u2_le_np(packed: Any) -> Any:
    import numpy as np

    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty((*p.shape[:-1], p.shape[-1] * 4), dtype=np.uint8)
    out[..., 0::4] = p & 3
    out[..., 1::4] = (p >> 2) & 3
    out[..., 2::4] = (p >> 4) & 3
    out[..., 3::4] = (p >> 6) & 3
    return out


def pack_t6_le_np(q6: Any) -> Tuple[Any, Any]:
    """Pack signed `q6 in [-32, 31]` (`int8` array) into `(w_hi U8 [..., K/2], w_lo U8 [..., K/4])`."""
    import numpy as np

    q = np.asarray(q6, dtype=np.int16)
    if np.any((q < -32) | (q > 31)):
        raise ValueError("pack_t6_le_np requires q6 in [-32, 31]")
    q_lo = (q & 3).astype(np.uint8)
    q_hi = ((q - q_lo.astype(np.int16)) >> 2).astype(np.int8)
    return pack_i4_le_np(q_hi), pack_u2_le_np(q_lo)


def unpack_t6_le_np(w_hi: Any, w_lo: Any) -> Any:
    """Unpack `(w_hi, w_lo)` into signed `int8` `q6 in [-32, 31]`."""
    import numpy as np

    hi = unpack_i4_le_np(w_hi).astype(np.int8)
    lo = unpack_u2_le_np(w_lo).astype(np.int8)
    return ((hi << 2) | lo).astype(np.int8)


def quantize_row_t6_np(w: Any, h_diag: Optional[Any] = None, clip_steps: int = 24, clip_min: float = 0.80) -> Tuple[Any, Any]:
    """Vectorized NumPy per-row (optionally clipped) mid-riser `T6`: returns `(q6 int8 [N, K], scales f16 [N])`."""
    import numpy as np

    w64 = np.asarray(w, dtype=np.float64)
    if w64.ndim != 2:
        raise ValueError(f"expected 2D [N, K], got {w64.shape}")
    n, k = w64.shape
    max_abs = np.max(np.abs(w64), axis=1)
    zero_mask = max_abs == 0.0
    raw_s = np.where(zero_mask, 1.0, max_abs / 31.5)
    best_s = sanitize_scales_f16_np(raw_s).astype(np.float64)

    if clip_steps > 1:
        hw = None if h_diag is None else np.asarray(h_diag, dtype=np.float64).reshape(1, k)
        best_err = np.full(n, np.inf, dtype=np.float64)
        denom = float(clip_steps - 1)
        for step in range(clip_steps):
            ratio = clip_min + (1.0 - clip_min) * (step / denom)
            cand = sanitize_scales_f16_np(np.where(zero_mask, 1.0, (max_abs * ratio) / 31.5)).astype(
                np.float64
            )
            q = np.clip(np.floor(w64 / cand[:, None]), -32.0, 31.0)
            diff = w64 - cand[:, None] * (q + 0.5)
            err = np.sum((diff * diff) * hw, axis=1) if hw is not None else np.sum(diff * diff, axis=1)
            better = (~zero_mask) & (err < best_err)
            best_err = np.where(better, err, best_err)
            best_s = np.where(better, cand, best_s)

    scales_f16 = sanitize_scales_f16_np(best_s)
    s64 = scales_f16.astype(np.float64)
    q6 = np.clip(np.floor(w64 / s64[:, None]), -32.0, 31.0).astype(np.int8)
    if np.any(zero_mask):
        q6[zero_mask] = 0
    return q6, scales_f16


def pack_t6_le_torch(q6: Any) -> Tuple[Any, Any]:
    """GPU-native PyTorch `T6` packer matching `pack_t6_le_np` byte-for-byte."""
    import torch

    q = q6.to(torch.int16)
    q_lo = (q & 3).to(torch.uint8)
    q_hi = ((q - q_lo.to(torch.int16)) >> 2).to(torch.int8)
    # pack_i4_le: lo nibble = even, hi nibble = odd
    hi_u = q_hi.to(torch.uint8) & 0x0F
    w_hi = (hi_u[..., 0::2] | (hi_u[..., 1::2] << 4)).contiguous()
    # pack_u2_le: 4 weights/byte
    w_lo = (
        q_lo[..., 0::4]
        | (q_lo[..., 1::4] << 2)
        | (q_lo[..., 2::4] << 4)
        | (q_lo[..., 3::4] << 6)
    ).contiguous()
    return w_hi, w_lo


# ---------------------------------------------------------------------------
# Optional T5 (`4b + 1b`, `q5 = 2*q_hi(i4) + q_lo(u1) in [-16, 15]`, zero LUT)
# Used in Gate G1 ablation; adopted in hrnax-v6 ONLY if sealed_128 KL improves >= 0.0020.
# ---------------------------------------------------------------------------


def pack_u1_le_np(q_lo: Any) -> Any:
    import numpy as np

    arr = np.asarray(q_lo, dtype=np.uint8)
    if arr.shape[-1] % 8 != 0:
        raise ValueError(f"pack_u1_le_np requires last dim % 8 == 0, got {arr.shape}")
    if np.any(arr > 1):
        raise ValueError("pack_u1_le_np values must be in {0, 1}")
    out = np.zeros((*arr.shape[:-1], arr.shape[-1] // 8), dtype=np.uint8)
    for bit in range(8):
        out |= arr[..., bit::8] << bit
    return out


def unpack_u1_le_np(packed: Any) -> Any:
    import numpy as np

    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty((*p.shape[:-1], p.shape[-1] * 8), dtype=np.uint8)
    for bit in range(8):
        out[..., bit::8] = (p >> bit) & 1
    return out


def pack_t5_le_np(q5: Any) -> Tuple[Any, Any]:
    """Pack signed `q5 in [-16, 15]` into `(w_hi U8 [..., K/2] i4, w_lo U8 [..., K/8] u1)`."""
    import numpy as np

    q = np.asarray(q5, dtype=np.int16)
    if np.any((q < -16) | (q > 15)):
        raise ValueError("pack_t5_le_np requires q5 in [-16, 15]")
    q_lo = (q & 1).astype(np.uint8)
    q_hi = ((q - q_lo.astype(np.int16)) >> 1).astype(np.int8)
    return pack_i4_le_np(q_hi), pack_u1_le_np(q_lo)


def unpack_t5_le_np(w_hi: Any, w_lo: Any) -> Any:
    """Unpack `(w_hi i4, w_lo u1)` into signed `int8` `q5 = (q_hi << 1) | q_lo in [-16, 15]`."""
    import numpy as np

    hi = unpack_i4_le_np(w_hi).astype(np.int8)
    lo = unpack_u1_le_np(w_lo).astype(np.int8)
    return ((hi << 1) | lo).astype(np.int8)


def quantize_row_t5_np(
    w: Any,
    h_diag: Optional[Any] = None,
    clip_steps: int = 24,
    clip_min: float = 0.72,
) -> Tuple[Any, Any]:
    """Vectorized NumPy per-row clipped mid-riser `T5` (`q5 in [-16, 15]`, `0.625 B/w`)."""
    import numpy as np

    w64 = np.asarray(w, dtype=np.float64)
    if w64.ndim != 2:
        raise ValueError(f"expected 2D [N, K], got {w64.shape}")
    n, k = w64.shape
    max_abs = np.max(np.abs(w64), axis=1)
    zero_mask = max_abs == 0.0
    raw_s = np.where(zero_mask, 1.0, max_abs / 15.5)
    best_s = sanitize_scales_f16_np(raw_s).astype(np.float64)

    if clip_steps > 1:
        hw = None if h_diag is None else np.asarray(h_diag, dtype=np.float64).reshape(1, k)
        best_err = np.full(n, np.inf, dtype=np.float64)
        denom = float(clip_steps - 1)
        for step in range(clip_steps):
            ratio = clip_min + (1.0 - clip_min) * (step / denom)
            cand = sanitize_scales_f16_np(np.where(zero_mask, 1.0, (max_abs * ratio) / 15.5)).astype(
                np.float64
            )
            q = np.clip(np.floor(w64 / cand[:, None]), -16.0, 15.0)
            diff = w64 - cand[:, None] * (q + 0.5)
            err = np.sum((diff * diff) * hw, axis=1) if hw is not None else np.sum(diff * diff, axis=1)
            better = (~zero_mask) & (err < best_err)
            best_err = np.where(better, err, best_err)
            best_s = np.where(better, cand, best_s)

    scales_f16 = sanitize_scales_f16_np(best_s)
    s64 = scales_f16.astype(np.float64)
    q5 = np.clip(np.floor(w64 / s64[:, None]), -16.0, 15.0).astype(np.int8)
    if np.any(zero_mask):
        q5[zero_mask] = 0
    return q5, scales_f16


# ---------------------------------------------------------------------------
# v3 Clean-Room Zero-Runtime-Cost PTQ Upgrades:
#   1. Route-weight-squared (g^2) per-expert Hessians + Kish n_eff damping
#   2. Stage-2 post-quantization H_down propagation inside each MoE layer
#   3. Cauchy-Schwarz equilibration (alpha=0.25) vs SmoothQuant (alpha=0.50)
#   4. Offline closed-form FP64 Cholesky hrq_su polish (strict F16 monotonicity guard)
#   5. Tempered SwiGLU-Jacobian sensitivity scan + exact MCKP lower-convex-hull allocator
# ---------------------------------------------------------------------------


def accumulate_g2_hessian_np(x: Any, router_weights: Any) -> Tuple[Any, float, float, float]:
    """Exact MoE output-MSE Hessian `H_e = sum_t g_{t,e}^2 x_t x_t^T` + Kish effective sample size.

    Returns `(H_e [K, K] float64, sum_g2, sum_g4, kish_neff)` where
    `kish_neff = (sum_t g_t^2)^2 / sum_t g_t^4`.
    """
    import numpy as np

    x64 = np.asarray(x, dtype=np.float64)
    g = np.asarray(router_weights, dtype=np.float64).reshape(-1)
    if x64.ndim != 2 or x64.shape[0] != g.shape[0]:
        raise ValueError(f"x shape {x64.shape} mismatches router_weights shape {g.shape}")
    if x64.shape[0] == 0:
        k = x64.shape[1]
        return np.zeros((k, k), dtype=np.float64), 0.0, 0.0, 0.0
    g2 = g * g
    g4 = g2 * g2
    sum_g2 = float(np.sum(g2))
    sum_g4 = float(np.sum(g4))
    kish_neff = (sum_g2 * sum_g2) / max(sum_g4, 1e-30) if sum_g4 > 0.0 else 0.0
    xg = x64 * g[:, None]
    h_e = xg.T @ xg
    return h_e, sum_g2, sum_g4, float(kish_neff)


def kish_adapted_damp(
    base_damp: float = 0.01,
    kish_neff: Optional[float] = None,
    ref_neff: float = 256.0,
    max_mult: float = 10.0,
) -> float:
    """Adapt GPTQ Cholesky Tikhonov damping inversely with sqrt(Kish n_eff) for cold experts."""
    if kish_neff is None or not math.isfinite(kish_neff):
        return float(base_damp)
    ratio = math.sqrt(max(1.0, float(ref_neff)) / max(float(kish_neff), 1.0))
    mult = min(max(1.0, ratio), float(max_mult))
    return float(base_damp) * mult


def stage2_propagate_h_down_np(
    x_e: Any,
    router_weights_e: Any,
    gu_w_hat_interleaved: Any,
    clamp_max: float = 65504.0,
) -> Tuple[Any, float, float, float]:
    """Stage-2 post-quantization `H_down` propagation inside one MoE expert.

    Pushes routed tokens `x_e [T_e, H]` through the ALREADY-QUANTIZED `gate_up_proj`
    (`gu_w_hat_interleaved [2*I, H]`, even=gate, odd=up) + FP16-clamped SwiGLU (`[-65504, 65504]`)
    to collect the exact shifted `g^2`-weighted `H_down [I, I]` and Kish `n_eff`.
    """
    import numpy as np

    x64 = np.asarray(x_e, dtype=np.float64)
    w_gu = np.asarray(gu_w_hat_interleaved, dtype=np.float64)
    gu_out = x64 @ w_gu.T  # [T_e, 2*I]
    gate = gu_out[:, 0::2]
    up = gu_out[:, 1::2]
    # Numerically stable sigmoid(gate) * gate * up clamped to finite F16 range.
    sig = np.where(gate >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(gate, -60.0, 60.0))), np.exp(np.clip(gate, -60.0, 60.0)) / (1.0 + np.exp(np.clip(gate, -60.0, 60.0))))
    mid = np.clip((gate * sig) * up, -clamp_max, clamp_max)
    return accumulate_g2_hessian_np(mid, router_weights_e)


def compute_equilibration_su_np(
    weights_list: Sequence[Any],
    h_diag: Any,
    mode: str = "heq",
    alpha: Optional[float] = None,
    seed: int = DEFAULT_SIGN_SEED,
    tensor_name: str = "group",
) -> Tuple[Any, Any]:
    """Compute pre-rotation equilibration `su_inv_f16` (stored as `hrq_su`) and exact FP64 inverse `su_exact`.

    - `mode="heq"` (Cauchy-Schwarz default `alpha=0.25`): `su_mag_c = (||W_{:,c}||_2^2 / H_{cc})^0.25`
      (exact `(w_col_sq / h_diag)^alpha`), balancing weight column L2 energy against input Hessian diag.
    - `mode="smoothquant"` (default `alpha=0.50`): `su_mag_c = (max_n |W_{n,c}| / sqrt(H_{cc}))^alpha`.

    Returns `(su_inv_f16 [K] float16, su_exact [K] float64)` where `x_rot = H_full(x * su_inv_f16)`
    and `W_rot = H_full(W * su_exact)` preserves `W_rot @ x_rot == W @ x` exactly.
    """
    import numpy as np

    hd = np.maximum(np.asarray(h_diag, dtype=np.float64).reshape(-1), 1e-12)
    k = hd.shape[0]
    w_sq = np.zeros(k, dtype=np.float64)
    w_max = np.zeros(k, dtype=np.float64)
    n_tot = 0
    for w in weights_list:
        w64 = np.asarray(w, dtype=np.float64)
        if w64.ndim != 2 or w64.shape[1] != k:
            raise ValueError(f"weight shape {w64.shape} mismatches k={k}")
        w_sq += np.sum(w64 * w64, axis=0)
        w_max = np.maximum(w_max, np.max(np.abs(w64), axis=0))
        n_tot += w64.shape[0]
    w_mean_sq = np.maximum(w_sq / max(1, n_tot), 1e-12)
    w_max = np.maximum(w_max, 1e-12)

    if mode == "heq":
        a = 0.25 if alpha is None else float(alpha)
        # Note: su_inv multiplies x; scaling x UP by (w/h)^a shrinks W by (h/w)^a.
        raw_mag = np.power(w_mean_sq / hd, a)
    elif mode == "smoothquant":
        a = 0.50 if alpha is None else float(alpha)
        raw_mag = np.power(w_max / np.sqrt(hd), a)
    else:
        raise ValueError(f"unknown equilibration mode {mode!r}")

    # Normalize geometric mean to 1.0 and clamp to safe F16 dynamic range.
    log_mean = float(np.mean(np.log(np.maximum(raw_mag, 1e-12))))
    mag = np.clip(raw_mag / math.exp(log_mean), 0.1, 10.0)
    signs = tensor_signs_np(tensor_name, k, seed=seed).astype(np.float64)
    su_inv_f16 = (signs * mag).astype(np.float32).astype(np.float16)
    # Guard against any zero F16 entry.
    su_f64 = su_inv_f16.astype(np.float64)
    bad = (~np.isfinite(su_f64)) | (np.abs(su_f64) < MIN_SCALE_F16)
    if np.any(bad):
        su_inv_f16 = np.where(bad, (signs * 1.0).astype(np.float16), su_inv_f16)
        su_f64 = su_inv_f16.astype(np.float64)
    su_exact = 1.0 / su_f64
    return su_inv_f16, su_exact


def _group_hessian_loss_np(
    w_list: Sequence[Any],
    m_list: Sequence[Any],
    u_vec: Any,
    h_mat: Any,
) -> float:
    """Exact FP64 Hessian loss `sum_r tr((M_r diag(u) - W_r) H (M_r diag(u) - W_r)^T)`."""
    import numpy as np

    u = np.asarray(u_vec, dtype=np.float64).reshape(1, -1)
    h = np.asarray(h_mat, dtype=np.float64)
    loss = 0.0
    for w_r, m_r in zip(w_list, m_list):
        diff = m_r * u - w_r
        loss += float(np.sum((diff @ h) * diff))
    return loss


def polish_hrq_su_cholesky_np(
    w_orig_list: Sequence[Any],
    q_int_list: Sequence[Any],
    s_f16_list: Sequence[Any],
    su_inv_f16: Any,
    hessian: Any,
    damp_rel: float = 1e-3,
    backtrack_steps: Sequence[float] = (1.0, 0.5, 0.25),
    refit_s: bool = True,
) -> Tuple[Any, List[Any], float, float, float]:
    """Offline closed-form FP64 Cholesky `hrq_su` polish with strict F16 monotonicity guard.

    With discrete integer codes `q` frozen after GPTQ+CD, minimizes the exact quadratic:
      `min_u  u^T ((sum_r M_r^T M_r) (*) H) u - 2 b^T u`
    where `M_r = full_row_inv_rotate(s_r * (q_r + 0.5))` maps rotated codes back to input space.
    Backtracks across `eta in (1.0, 0.5, 0.25)`, accepting F16 `hrq_su` ONLY if exact FP64 Hessian
    loss strictly decreases, then optionally runs one strictly monotonic closed-form F16 `hrq_s` refit.

    Returns `(best_su_f16, best_scales_f16_list, loss_before, loss_after, accepted_eta)`.
    """
    import numpy as np

    h = np.asarray(hessian, dtype=np.float64)
    h = 0.5 * (h + h.T)
    k = h.shape[0]
    u_cur_f16 = np.asarray(su_inv_f16, dtype=np.float16).reshape(k).copy()
    u_cur = u_cur_f16.astype(np.float64)

    w_list = [np.asarray(w, dtype=np.float64) for w in w_orig_list]
    q_list = [np.asarray(q, dtype=np.float64) for q in q_int_list]
    s_list = [np.asarray(s, dtype=np.float16).reshape(-1).copy() for s in s_f16_list]

    # Build M_r = full_row_inv_rotate(s_r * (q_r + 0.5)) and M0_r = full_row_inv_rotate(q_r + 0.5).
    m0_list = [full_row_inv_rotate_np(q + 0.5) for q in q_list]
    m_list = [m0 * s.astype(np.float64)[:, None] for m0, s in zip(m0_list, s_list)]

    loss_before = _group_hessian_loss_np(w_list, m_list, u_cur, h)
    best_loss = loss_before
    best_u_f16 = u_cur_f16.copy()
    accepted_eta = 0.0

    # Assemble A = (sum_r M_r^T M_r) * H and b = diag((sum_r M_r^T W_r) @ H).
    mtm = np.zeros((k, k), dtype=np.float64)
    mtw = np.zeros((k, k), dtype=np.float64)
    for w_r, m_r in zip(w_list, m_list):
        mtm += m_r.T @ m_r
        mtw += m_r.T @ w_r

    a_mat = mtm * h
    a_mat = 0.5 * (a_mat + a_mat.T)
    b_vec = np.sum(mtw * h, axis=1)  # diag(mtw @ h) since h is symmetric!
    diag_a = np.maximum(np.diag(a_mat), 1e-12)
    rhs = b_vec - a_mat @ u_cur

    delta_u = None
    for d_mult in (1.0, 10.0, 100.0):
        try:
            a_reg = a_mat.copy()
            a_reg[np.arange(k), np.arange(k)] += (damp_rel * d_mult) * diag_a
            chol = np.linalg.cholesky(a_reg)
            y = np.linalg.solve(chol, rhs)
            delta_u = np.linalg.solve(chol.T, y)
            break
        except np.linalg.LinAlgError:
            continue

    if delta_u is not None and np.all(np.isfinite(delta_u)):
        for eta in backtrack_steps:
            cand64 = u_cur + float(eta) * delta_u
            # Preserve non-zero finite F16 range.
            if not np.all(np.isfinite(cand64)):
                continue
            cand_f16 = np.clip(cand64, -65504.0, 65504.0).astype(np.float32).astype(np.float16)
            cand_eff = cand_f16.astype(np.float64)
            if np.any((~np.isfinite(cand_eff)) | (np.abs(cand_eff) < MIN_SCALE_F16)):
                continue
            cand_loss = _group_hessian_loss_np(w_list, m_list, cand_eff, h)
            if cand_loss < best_loss:
                best_loss = cand_loss
                best_u_f16 = cand_f16
                accepted_eta = float(eta)
                break

    # Final strictly monotonic closed-form F16 hrq_s refit per matrix.
    u_final = best_u_f16.astype(np.float64).reshape(1, k)
    best_scales: List[Any] = [s.copy() for s in s_list]
    if refit_s:
        for r_idx, (w_r, m0_r, s_cur_f16) in enumerate(zip(w_list, m0_list, s_list)):
            z_r = m0_r * u_final  # [N, K], effective unscaled row in input space
            zh = z_r @ h  # [N, K]
            num = np.sum(w_r * zh, axis=1)
            den = np.maximum(np.sum(z_r * zh, axis=1), 1e-18)
            s_cand_f16 = sanitize_scales_f16_np(num / den)
            s_cur64 = s_cur_f16.astype(np.float64)
            s_cand64 = s_cand_f16.astype(np.float64)
            # Per-row strict monotonicity check on exact FP64 Hessian loss!
            d_cur = z_r * s_cur64[:, None] - w_r
            d_new = z_r * s_cand64[:, None] - w_r
            row_loss_cur = np.sum((d_cur @ h) * d_cur, axis=1)
            row_loss_new = np.sum((d_new @ h) * d_new, axis=1)
            accept_row = row_loss_new < row_loss_cur
            best_scales[r_idx] = np.where(accept_row, s_cand_f16, s_cur_f16)

    m_final = [m0 * s.astype(np.float64)[:, None] for m0, s in zip(m0_list, best_scales)]
    loss_after = _group_hessian_loss_np(w_list, m_final, best_u_f16.astype(np.float64), h)
    # Absolute safety guard: never return worse loss than baseline!
    if loss_after > loss_before:
        return u_cur_f16, s_list, loss_before, loss_before, 0.0
    return best_u_f16, best_scales, loss_before, loss_after, accepted_eta


def swiglu_jacobian_sensitivity_np(
    gate: Any,
    up: Any,
    router_weights: Any,
    clamp_max: float = 65504.0,
) -> Tuple[float, float]:
    """Exact SwiGLU-Jacobian `g^2`-weighted output sensitivity scalars `(sens_gate_up, sens_down)`.

    For `f(g, u) = clamp(silu(g) * u, -clamp_max, clamp_max)`:
      - `df/dg = u * sigmoid(g) * (1 + g * (1 - sigmoid(g)))` (0 outside clamp)
      - `df/du = silu(g)` (0 outside clamp)
    Returns `(sum_t g_t^2 * (||df/dg||_2^2 + ||df/du||_2^2), sum_t g_t^2 * ||f(g, u)||_2^2)`.
    """
    import numpy as np

    g_in = np.asarray(gate, dtype=np.float64)
    u_in = np.asarray(up, dtype=np.float64)
    rw = np.asarray(router_weights, dtype=np.float64).reshape(-1)
    if g_in.shape != u_in.shape or g_in.shape[0] != rw.shape[0]:
        raise ValueError("shape mismatch in swiglu_jacobian_sensitivity_np")
    if g_in.shape[0] == 0:
        return 0.0, 0.0
    gc = np.clip(g_in, -60.0, 60.0)
    sig = np.where(gc >= 0.0, 1.0 / (1.0 + np.exp(-gc)), np.exp(gc) / (1.0 + np.exp(gc)))
    silu = g_in * sig
    raw_act = silu * u_in
    in_bounds = np.abs(raw_act) <= clamp_max
    act = np.clip(raw_act, -clamp_max, clamp_max)
    df_dg = np.where(in_bounds, u_in * sig * (1.0 + g_in * (1.0 - sig)), 0.0)
    df_du = np.where(in_bounds, silu, 0.0)
    g2 = rw * rw
    sens_gu = float(np.sum(g2 * np.sum(df_dg * df_dg + df_du * df_du, axis=1)))
    sens_dn = float(np.sum(g2 * np.sum(act * act, axis=1)))
    return sens_gu, sens_dn


def temper_sensitivities(
    raw_sensitivities: Sequence[float],
    power: float = 0.75,
    median_floor_frac: float = 0.10,
) -> List[float]:
    """Temper per-matrix sensitivities: `max(s, median_floor_frac * median)^power` (prevents cold-expert starvation)."""
    vals = [max(0.0, float(x)) for x in raw_sensitivities]
    if not vals:
        return []
    pos = sorted(v for v in vals if v > 0.0)
    med = pos[len(pos) // 2] if pos else 1.0
    floor = float(median_floor_frac) * med
    return [max(v, floor) ** float(power) for v in vals]


# Default relative MSE proxies per tier (from mid-riser Gaussian SQNR: T4 13.5%, T5 7.3%, T6 3.85%, T8 0.95%)
_G1_FLOOR_REF = 0.09879198094704769
DL1_KL_RATIO_VS_T4: Dict[str, float] = {
    "t4": 1.0,
    "dl1_4b": (0.188007 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
    "dl1_4b_t12": (0.188007 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
    "dl1_4b_l13": (0.185000 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
    "dl1_4.5b": (0.172000 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
    "dl1_4.5b_l13": (0.169000 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
    "dl1_3.5b": (0.220000 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
    "dl1_3b": (0.293310 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
    "dl1_3b_fast": (0.310000 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
    "dl1_2.5b": (0.410000 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
    "dl1_2b": (0.540575 - _G1_FLOOR_REF) / (0.223790 - _G1_FLOOR_REF),
}
DEFAULT_TIER_MSE_PROXIES: Dict[str, float] = {
    "t3": (0.135**2) * DL1_KL_RATIO_VS_T4["dl1_3b"],
    "t4": 0.135**2,
    "t5": 0.073**2,
    "t6": 0.0385**2,
    "t8": 0.0095**2,
}
TIER_BITS: Dict[str, int] = {"t3": 3, "t4": 4, "t5": 5, "t6": 6, "t8": 8}


def allocate_mckp_split_tiers(
    sensitivities_gu: Sequence[Sequence[float]],
    sensitivities_dn: Sequence[Sequence[float]],
    hidden: int,
    inter: int,
    max_moe_weight_bytes: int,
    allowed_tiers: Sequence[str] = ("t4", "t6", "t8"),
    tier_mse_proxies: Optional[Dict[str, float]] = None,
    temper_power: float = 0.75,
    median_floor_frac: float = 0.10,
    tail_floor_layers: int = 2,
    early_floor_layers: Sequence[int] = (),
    asymmetric: bool = False,
    tier_bits: Optional[Dict[str, float]] = None,
    normalize_layers: bool = False,
    layer_weights: Optional[Sequence[float]] = None,
    dn_gu_kl_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Exact lower-convex-hull MCKP rate-distortion allocator with SwiGLU-Jacobian tempering.

    Supports both 3-tier `("t4", "t6", "t8")` and 4-tier (`("t3", "t4", "t6", "t8")` or Gate G1 `t5`),
    as well as symmetric (`gu == dn`) or independent (`asymmetric=True`) `gate_up` vs `down` tiers,
    while strictly enforcing `>= T6` on the last `tail_floor_layers` (`L38, L39`) and `early_floor_layers`.
    """
    import heapq

    bits_map = dict(TIER_BITS if tier_bits is None else tier_bits)
    tiers_sorted = sorted(allowed_tiers, key=lambda t: bits_map[t])
    mse_map = dict(DEFAULT_TIER_MSE_PROXIES if tier_mse_proxies is None else tier_mse_proxies)
    n_layers = len(sensitivities_gu)
    if n_layers == 0 or len(sensitivities_dn) != n_layers:
        raise ValueError("invalid sensitivity dimensions")
    if layer_weights is not None and len(layer_weights) != n_layers:
        raise ValueError(f"layer_weights length {len(layer_weights)} != n_layers={n_layers}")
    n_experts = len(sensitivities_gu[0])

    if normalize_layers:
        t_gu: List[float] = []
        t_dn: List[float] = []
        target_dn_ratio = (
            float(dn_gu_kl_ratio)
            if (asymmetric and dn_gu_kl_ratio is not None and float(dn_gu_kl_ratio) > 0.0)
            else 1.0
        )
        for l in range(n_layers):
            row_gu = [max(0.0, float(x)) for x in sensitivities_gu[l]]
            pos_gu = [x for x in row_gu if x > 0.0]
            mean_gu = (sum(pos_gu) / len(pos_gu)) if pos_gu else 1.0
            norm_gu = [x / max(mean_gu, 1e-30) for x in row_gu]
            t_gu_l = temper_sensitivities(norm_gu, power=temper_power, median_floor_frac=median_floor_frac)
            m_tgu = sum(t_gu_l) / max(1, len(t_gu_l))
            t_gu_l = [v / max(m_tgu, 1e-30) for v in t_gu_l]

            row_dn = [max(0.0, float(x)) for x in sensitivities_dn[l]]
            pos_dn = [x for x in row_dn if x > 0.0]
            mean_dn = (sum(pos_dn) / len(pos_dn)) if pos_dn else 1.0
            norm_dn = [x / max(mean_dn, 1e-30) for x in row_dn]
            t_dn_l = temper_sensitivities(norm_dn, power=temper_power, median_floor_frac=median_floor_frac)
            m_tdn = sum(t_dn_l) / max(1, len(t_dn_l))
            scale_dn_l = target_dn_ratio / max(m_tdn, 1e-30)
            t_dn_l = [v * scale_dn_l for v in t_dn_l]

            vl = 1.0 if layer_weights is None else float(layer_weights[l])
            t_gu.extend(v * vl for v in t_gu_l)
            t_dn.extend(v * vl for v in t_dn_l)
    else:
        # Temper all sensitivities globally so cold experts never starve into KL tails.
        flat_gu = [float(sensitivities_gu[l][e]) for l in range(n_layers) for e in range(n_experts)]
        flat_dn = [float(sensitivities_dn[l][e]) for l in range(n_layers) for e in range(n_experts)]
        t_gu = temper_sensitivities(flat_gu, power=temper_power, median_floor_frac=median_floor_frac)
        t_dn = temper_sensitivities(flat_dn, power=temper_power, median_floor_frac=median_floor_frac)
        if asymmetric and dn_gu_kl_ratio is not None and float(dn_gu_kl_ratio) > 0.0:
            scale_dn = (float(dn_gu_kl_ratio) * sum(t_gu)) / max(sum(t_dn), 1e-30)
            t_dn = [v * scale_dn for v in t_dn]
        if layer_weights is not None:
            for l in range(n_layers):
                vl = float(layer_weights[l])
                base = l * n_experts
                for e in range(n_experts):
                    t_gu[base + e] *= vl
                    t_dn[base + e] *= vl

    floor_set = set(int(l) for l in early_floor_layers if 0 <= int(l) < n_layers)
    for l in range(max(0, n_layers - int(tail_floor_layers)), n_layers):
        floor_set.add(l)

    def _lower_convex_hull(choices: List[Tuple[int, float, str]]) -> List[Tuple[int, float, str]]:
        # choices sorted by bytes ascending: [(bytes, dist, tier), ...]
        hull: List[Tuple[int, float, str]] = []
        for b, d, t in choices:
            while len(hull) >= 2:
                b0, d0, _ = hull[-2]
                b1, d1, _ = hull[-1]
                # Remove middle point if slope (d1-d0)/(b1-b0) >= (d-d1)/(b-b1) (non-convex).
                if (d1 - d0) * (b - b1) >= (d - d1) * (b1 - b0):
                    hull.pop()
                else:
                    break
            hull.append((b, d, t))
        return hull

    # Build MCKP items: either (l, e, "both") or independent (l, e, "gu") + (l, e, "dn").
    items: List[Tuple[int, int, str, List[Tuple[int, float, str]]]] = []
    for l in range(n_layers):
        min_bits = 6 if l in floor_set else bits_map[tiers_sorted[0]]
        elig = [t for t in tiers_sorted if bits_map[t] >= min_bits]
        if not elig:
            elig = [tiers_sorted[-1]]
        for e in range(n_experts):
            idx = l * n_experts + e
            if asymmetric:
                gu_w = 2 * hidden * inter
                dn_w = hidden * inter
                ch_gu = [(int(round(gu_w * float(bits_map[t]) / 8.0)), t_gu[idx] * mse_map[t], t) for t in elig]
                ch_dn = [(int(round(dn_w * float(bits_map[t]) / 8.0)), t_dn[idx] * mse_map[t], t) for t in elig]
                items.append((l, e, "gu", _lower_convex_hull(ch_gu)))
                items.append((l, e, "dn", _lower_convex_hull(ch_dn)))
            else:
                tot_w = 3 * hidden * inter
                s_comb = t_gu[idx] + t_dn[idx]
                ch = [(int(round(tot_w * float(bits_map[t]) / 8.0)), s_comb * mse_map[t], t) for t in elig]
                items.append((l, e, "both", _lower_convex_hull(ch)))

    cur_pos = [0] * len(items)
    used_bytes = sum(it[3][0][0] for it in items)
    if used_bytes > max_moe_weight_bytes:
        raise ValueError(f"MCKP floor bytes {used_bytes} > budget {max_moe_weight_bytes}")

    # Steepest marginal distortion-drop per byte heap: (-delta_D / delta_B, item_idx, next_pos)
    heap: List[Tuple[float, int, int]] = []
    for i, (_, _, _, hull) in enumerate(items):
        if len(hull) > 1:
            b0, d0, _ = hull[0]
            b1, d1, _ = hull[1]
            slope = (d0 - d1) / max(1, b1 - b0)
            heapq.heappush(heap, (-slope, i, 1))

    while heap:
        neg_slope, i, nxt = heapq.heappop(heap)
        hull = items[i][3]
        if nxt != cur_pos[i] + 1:
            continue
        delta_b = hull[nxt][0] - hull[cur_pos[i]][0]
        if used_bytes + delta_b <= max_moe_weight_bytes:
            used_bytes += delta_b
            cur_pos[i] = nxt
            if nxt + 1 < len(hull):
                b0, d0, _ = hull[nxt]
                b1, d1, _ = hull[nxt + 1]
                slope = (d0 - d1) / max(1, b1 - b0)
                heapq.heappush(heap, (-slope, i, nxt + 1))

    gu_tiers = [["" for _ in range(n_experts)] for _ in range(n_layers)]
    dn_tiers = [["" for _ in range(n_experts)] for _ in range(n_layers)]
    for i, (l, e, kind, hull) in enumerate(items):
        tier = hull[cur_pos[i]][2]
        if kind == "both":
            gu_tiers[l][e] = tier
            dn_tiers[l][e] = tier
        elif kind == "gu":
            gu_tiers[l][e] = tier
        else:
            dn_tiers[l][e] = tier

    def _counts_for(grid: List[List[str]]) -> List[Dict[str, int]]:
        return [
            {t: sum(1 for x in row if x == t) for t in ("t8", "t6", "t5", "t4", "t3")}
            for row in grid
        ]

    total_w = n_layers * n_experts * 3 * hidden * inter
    return {
        "asymmetric": asymmetric,
        "allowed_tiers": list(tiers_sorted),
        "gu_tiers": gu_tiers,
        "dn_tiers": dn_tiers,
        "gu_counts_by_tier": _counts_for(gu_tiers),
        "dn_counts_by_tier": _counts_for(dn_tiers),
        "total_moe_bytes": used_bytes,
        "budget_bytes": max_moe_weight_bytes,
        "avg_bpw": (used_bytes * 8.0) / max(1, total_w),
    }


# ---------------------------------------------------------------------------
# Global Zipf Lagrange Rate-Distortion Allocator (`SplitT8T6T4` + tail floor)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitAllocationPlan:
    tier_counts: List[List[int]]  # [L][3] = [n8, n6, n4]
    expert_perms: List[List[int]]  # [L][E]: new_idx -> old_expert_id
    expert_tiers: List[List[str]]  # [L][E] in original expert order ("t8" | "t6" | "t4")
    total_moe_bytes: int
    budget_bytes: int
    avg_bpw: float
    token_share_t8: float
    token_share_t6: float
    token_share_t4: float


def _expert_weight_bytes(tier: str, hidden: int, inter: int) -> int:
    # 3 * H * I weights per expert (gate, up, down)
    w_count = 3 * hidden * inter
    if tier == "t8":
        return w_count
    if tier == "t6":
        return (w_count * 3) // 4
    if tier == "t4":
        return w_count // 2
    raise ValueError(f"unknown tier {tier!r}")


def allocate_split_expert_tiers(
    hit_shares: Sequence[Sequence[float]],
    dmse_4_to_6: Sequence[Sequence[float]],
    dmse_6_to_8: Sequence[Sequence[float]],
    hidden: int,
    inter: int,
    max_moe_weight_bytes: int,
    layer_weights: Optional[Sequence[float]] = None,
    min_tier: str = "t4",
    tail_floor_layers: int = 2,
    early_floor_layers: Sequence[int] = (),
) -> SplitAllocationPlan:
    """Global greedy Lagrange rate-distortion allocator across all `L x E` experts.

    Maximizes `sum_{l,e} v_l * p_{l,e} * dMSE(l, e) / dBytes` subject to:
    - Total MoE weight bytes `<= max_moe_weight_bytes` (note: scales + `su` are tier-invariant).
    - Every expert has tier `>= min_tier` (`"t6"` for `Q1-128G` zero-4-bit; `"t4"` for `S1-32G`).
    - Hard floor `>= T6` on the last `tail_floor_layers` layers (`L38, L39`) and any
      `early_floor_layers` flagged by Gate G1.
    - Busy-expert weighting multiplies directly by `p_{l,e}` (never divides out `p_{l,e}`!).
    - Produces exact per-layer `[n8, n6, n4]` counts and canonical descending permutations
      `[0..n8) = T8, [n8..n8+n6) = T6, [n8+n6..E) = T4`.
    """
    n_layers = len(hit_shares)
    if n_layers == 0:
        raise ValueError("empty hit_shares")
    n_experts = len(hit_shares[0])
    if min_tier not in ("t4", "t6", "t8"):
        raise ValueError(f"bad min_tier {min_tier!r}")
    v_layer = [1.0] * n_layers if layer_weights is None else [float(v) for v in layer_weights]
    if len(v_layer) != n_layers:
        raise ValueError("layer_weights length mismatch")

    b_t4 = _expert_weight_bytes("t4", hidden, inter)
    b_t6 = _expert_weight_bytes("t6", hidden, inter)
    b_t8 = _expert_weight_bytes("t8", hidden, inter)
    step_bytes = b_t6 - b_t4  # == b_t8 - b_t6 == 0.25 * 3 * H * I

    floor_set = set(int(l) for l in early_floor_layers if 0 <= int(l) < n_layers)
    for l in range(max(0, n_layers - int(tail_floor_layers)), n_layers):
        floor_set.add(l)

    tiers: List[List[str]] = []
    used_bytes = 0
    for l in range(n_layers):
        base = "t6" if (min_tier == "t4" and l in floor_set) else min_tier
        tiers.append([base] * n_experts)
        used_bytes += n_experts * _expert_weight_bytes(base, hidden, inter)

    if used_bytes > max_moe_weight_bytes:
        raise ValueError(
            f"floor tiers require {used_bytes} bytes > budget {max_moe_weight_bytes} bytes"
        )

    # Greedy exact Lagrange marginal utility (every upgrade step costs identical `step_bytes`).
    # Stage upgrades via a priority list of (gain, l, e, target_tier) respecting monotonicity T4->T6->T8.
    import heapq

    heap: List[Tuple[float, int, int, str]] = []
    for l in range(n_layers):
        vl = v_layer[l]
        for e in range(n_experts):
            p = max(0.0, float(hit_shares[l][e]))
            cur = tiers[l][e]
            if cur == "t4":
                gain = vl * p * max(0.0, float(dmse_4_to_6[l][e]))
                heapq.heappush(heap, (-gain, l, e, "t6"))
            elif cur == "t6":
                gain = vl * p * max(0.0, float(dmse_6_to_8[l][e]))
                heapq.heappush(heap, (-gain, l, e, "t8"))

    while heap and (used_bytes + step_bytes) <= max_moe_weight_bytes:
        neg_gain, l, e, target = heapq.heappop(heap)
        if target == "t6" and tiers[l][e] != "t4":
            continue
        if target == "t8" and tiers[l][e] != "t6":
            continue
        tiers[l][e] = target
        used_bytes += step_bytes
        if target == "t6":
            gain_next = v_layer[l] * max(0.0, float(hit_shares[l][e])) * max(0.0, float(dmse_6_to_8[l][e]))
            heapq.heappush(heap, (-gain_next, l, e, "t8"))

    # Build contiguous permutations [T8, T6, T4] preserving relative original ID order within each tier.
    tier_counts: List[List[int]] = []
    expert_perms: List[List[int]] = []
    share_sum = {"t8": 0.0, "t6": 0.0, "t4": 0.0}
    total_share = 0.0
    for l in range(n_layers):
        t8_ids = [e for e in range(n_experts) if tiers[l][e] == "t8"]
        t6_ids = [e for e in range(n_experts) if tiers[l][e] == "t6"]
        t4_ids = [e for e in range(n_experts) if tiers[l][e] == "t4"]
        tier_counts.append([len(t8_ids), len(t6_ids), len(t4_ids)])
        expert_perms.append(t8_ids + t6_ids + t4_ids)
        for e in range(n_experts):
            p = max(0.0, float(hit_shares[l][e]))
            share_sum[tiers[l][e]] += p
            total_share += p

    denom = max(total_share, 1e-30)
    total_weights = n_layers * n_experts * 3 * hidden * inter
    return SplitAllocationPlan(
        tier_counts=tier_counts,
        expert_perms=expert_perms,
        expert_tiers=tiers,
        total_moe_bytes=used_bytes,
        budget_bytes=max_moe_weight_bytes,
        avg_bpw=(used_bytes * 8.0) / max(1, total_weights),
        token_share_t8=share_sum["t8"] / denom,
        token_share_t6=share_sum["t6"] / denom,
        token_share_t4=share_sum["t4"] / denom,
    )


def apply_expert_permutation_np(
    router_w: Any,
    gate_up_w: Any,
    down_w: Any,
    perm: Sequence[int],
    down_su: Optional[Any] = None,
) -> Tuple[Any, Any, Any, Optional[Any]]:
    """Permute router rows (`[E, H]`), `gate_up` (`[E, ...]`), `down` (`[E, ...]`), and `down_su` (`[E, I]`) identically."""
    import numpy as np

    idx = np.asarray(perm, dtype=np.int64)
    e = idx.shape[0]
    if sorted(idx.tolist()) != list(range(e)):
        raise ValueError("expert permutation must be a valid bijection 0..E-1")
    r_p = np.asarray(router_w)[idx]
    gu_p = np.asarray(gate_up_w)[idx]
    dn_p = np.asarray(down_w)[idx]
    su_p = None if down_su is None else np.asarray(down_su)[idx]
    return r_p, gu_p, dn_p, su_p


def build_qwen4_zipf_head_perm(
    token_counts: Dict[int, int],
    vocab_size: int = QWEN4_VOCAB_SIZE,
    t8_rows: int = 16_384,
    pinned_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    """Build canonical `hrq_vocab_perm` (`U32 [V]`) pinning Qwen4 special/tool/<think>/vision tokens in `T8`.

    Returns `perm` where `perm[0..t8_rows)` are the vocabulary IDs placed in the `T8` split and
    `perm[t8_rows..V)` are placed in the `T4` split.
    """
    if t8_rows <= 0 or t8_rows >= vocab_size or (t8_rows % 128) != 0:
        raise ValueError(f"t8_rows={t8_rows} must be a positive multiple of 128 < vocab_size={vocab_size}")
    if pinned_ids is None:
        # Pin all Qwen4 special/tool/<think>/vision IDs [248044..vocab_size) when vocab_size >= 248320,
        # or the top 16 IDs for tiny test vocabs.
        if vocab_size > QWEN4_SPECIAL_TOKEN_START:
            pinned = list(range(QWEN4_SPECIAL_TOKEN_START, vocab_size))
        else:
            pinned = list(range(max(0, vocab_size - min(16, t8_rows)), vocab_size))
    else:
        pinned = sorted({int(t) for t in pinned_ids if 0 <= int(t) < vocab_size})

    if len(pinned) > t8_rows:
        raise ValueError(f"pinned count {len(pinned)} exceeds t8_rows {t8_rows}")

    pinned_set = set(pinned)
    rest = [tid for tid in range(vocab_size) if tid not in pinned_set]
    rest.sort(key=lambda tid: (-int(token_counts.get(tid, 0)), tid))
    perm = pinned + rest
    assert len(perm) == vocab_size
    return perm


# ---------------------------------------------------------------------------
# GPU-Batched FP64 Cholesky GPTQ + Scale Refit + Coordinate Descent (Colab G4)
# ---------------------------------------------------------------------------


def _prepare_gptq_matrix_hessian_torch(
    hessian: Any,
    *,
    device: Any,
    damp: float = 0.01,
    kish_neff: Optional[float] = None,
) -> Tuple[Any, Any, Any]:
    """Compute `(h_inv32, h32, h_d32)` via single flipped FP64 Cholesky + triangular solve (`2x` less LAPACK)."""
    import torch

    eff_damp = kish_adapted_damp(damp, kish_neff=kish_neff)
    k = int(hessian.shape[0])
    h = hessian.to(device=device, dtype=torch.float64).clone()
    h = 0.5 * (h + h.T)
    diag = torch.diagonal(h)
    pos_diag = diag[diag > 0.0]
    mean_diag = torch.clamp(
        pos_diag.mean() if pos_diag.numel() > 0 else torch.tensor(1.0, device=device, dtype=torch.float64),
        min=1e-12,
    )
    dead = diag <= 0.0
    if bool(torch.any(dead).item()):
        # Never zero out weights in Hadamard-rotated space; regularize dead Hessian diagonals -> clean RTN fallback.
        h[dead, dead] = mean_diag
    h.diagonal().add_(eff_damp * mean_diag)

    # Single flipped Cholesky: R R^T = P H P => U_rev = P R P (upper-tri, U_rev U_rev^T = H)
    # => W = U_rev^{-1} (upper-tri, diag > 0, W^T W = H^{-1}) == cholesky(H^{-1}, upper=True).
    eye_k = torch.eye(k, device=device, dtype=torch.float64)
    h_inv = None
    for scale_d in (1.0, 2.0, 5.0, 10.0, 50.0):
        try:
            h_try = h.clone()
            if scale_d > 1.0:
                h_try.diagonal().add_((scale_d - 1.0) * eff_damp * mean_diag)
            r_chol = torch.linalg.cholesky(h_try.flip(0, 1))
            u_rev = r_chol.flip(0, 1).contiguous()
            h_inv = torch.linalg.solve_triangular(u_rev, eye_k, upper=True)
            break
        except RuntimeError:
            continue
    if h_inv is None:
        h_inv = eye_k

    h_inv_scale = torch.clamp(torch.diagonal(h_inv).mean(), min=1e-12)
    h_inv32 = (h_inv / h_inv_scale).to(torch.float32)
    h32 = (h / mean_diag).to(torch.float32)
    h_d32 = torch.clamp(torch.diagonal(h32), min=1e-12)
    return h_inv32, h32, h_d32


def gptq_quantize_matrix_torch(
    w: Any,
    hessian: Any,
    tier: str,
    damp: float = 0.01,
    kish_neff: Optional[float] = None,
    block_size: int = 128,
    cd_iters: int = 1,
    precomputed_h: Optional[Tuple[Any, Any, Any]] = None,
) -> Tuple[Any, Any]:
    """FP64 Cholesky-damped GPTQ/LDLQ (with Kish `n_eff` damping) + closed-form F16 scale refit
    + lazy-blocked Hessian CD for `T8`/`T6`/`T5`/`T4`.

    Args:
        w: Rotated weight matrix `[N, K]` (float32/float64 on GPU or CPU).
        hessian: Input `g^2`-weighted Gram matrix `sum_t g_t^2 x_t x_t^T` (`[K, K]`).
        tier: `"t8"`, `"t6"`, `"t5"`, or `"t4"`.
        precomputed_h: Optional `(h_inv32, h32, h_d32)` to avoid repeating FP64 Cholesky across row chunks.
    Returns:
        `(q_int8 [N, K], scales_f16 [N])` where `q_int8` holds exact signed integers (`[-128..127]`,
        `[-32..31]`, `[-16..15]`, or `[-8..7]`).
    """
    import torch

    q_bounds = {
        "t8": (-128, 127, 127.5),
        "t6": (-32, 31, 31.5),
        "t5": (-16, 15, 15.5),
        "t4": (-8, 7, 7.5),
    }
    if tier not in q_bounds:
        raise ValueError(f"unsupported tier {tier!r}")
    q_min, q_max, max_level = q_bounds[tier]

    dev = w.device
    n, k = int(w.shape[0]), int(w.shape[1])
    if precomputed_h is not None:
        h_inv32, h32, h_d32 = precomputed_h
    else:
        h_inv32, h32, h_d32 = _prepare_gptq_matrix_hessian_torch(
            hessian, device=dev, damp=damp, kish_neff=kish_neff
        )

    wf32 = w.to(device=dev, dtype=torch.float32).clone()

    # Initial per-row F16 scale.
    row_max = wf32.abs().amax(dim=1)
    s_raw = torch.where(row_max == 0.0, torch.ones_like(row_max), row_max / max_level)
    s_f16 = torch.clamp(s_raw, min=MIN_SCALE_F16).to(torch.float16)
    s32 = s_f16.to(torch.float32)

    q_out = torch.empty((n, k), device=dev, dtype=torch.int8)
    for b0 in range(0, k, block_size):
        b1 = min(b0 + block_size, k)
        w_blk = wf32[:, b0:b1].clone()
        err_blk = torch.zeros_like(w_blk)
        hi_blk = h_inv32[b0:b1, b0:b1]
        for j in range(b1 - b0):
            col = w_blk[:, j]
            d_jj = torch.clamp(hi_blk[j, j], min=1e-12)
            qj = torch.clamp(torch.floor(col / s32), q_min, q_max)
            q_out[:, b0 + j] = qj.to(torch.int8)
            w_hat = s32 * (qj + 0.5)
            err = (col - w_hat) / d_jj
            err_blk[:, j] = err
            if j + 1 < (b1 - b0):
                w_blk[:, j + 1 :] -= err.unsqueeze(1) * hi_blk[j, j + 1 :].unsqueeze(0)
        if b1 < k:
            wf32[:, b1:] -= err_blk @ h_inv32[b0:b1, b1:]

    # Strictly monotonic closed-form F16 scale refit + lazy-blocked zero-sync Hessian CD in FP32.
    w_orig32 = w.to(device=dev, dtype=torch.float32)
    for _ in range(max(0, int(cd_iters))):
        qf = q_out.to(torch.float32) + 0.5
        qh = qf @ h32
        num64 = (w_orig32 * qh).sum(dim=1).to(torch.float64)
        den64 = torch.clamp((qf * qh).sum(dim=1).to(torch.float64), min=1e-18)
        s_cur64 = s_f16.to(torch.float64)
        s_cand64 = torch.where(row_max == 0.0, s_cur64, torch.clamp(num64 / den64, min=MIN_SCALE_F16))
        s_cand_f16 = s_cand64.to(torch.float32).to(torch.float16)
        sc64 = s_cand_f16.to(torch.float64)
        # Exact quadratic delta: (s z - w) H (s z - w)^T - w H w^T = s^2 * den - 2 * s * num
        l_cur = s_cur64 * (s_cur64 * den64 - 2.0 * num64)
        l_new = sc64 * (sc64 * den64 - 2.0 * num64)
        s_f16 = torch.where(l_new < l_cur, s_cand_f16, s_f16)
        s32 = s_f16.to(torch.float32)

        residual = w_orig32 - s32.unsqueeze(1) * qf
        grad = residual @ h32  # [N, K]
        for b0 in range(0, k, block_size):
            b1 = min(b0 + block_size, k)
            cnt = b1 - b0
            grad_blk = grad[:, b0:b1].clone()
            dw_blk = torch.empty((n, cnt), device=dev, dtype=torch.float32)
            h_blk = h32[b0:b1, b0:b1]
            for j in range(cnt):
                q_cur = q_out[:, b0 + j].to(torch.float32)
                delta_w = grad_blk[:, j] / h_d32[b0 + j]
                w_target = s32 * (q_cur + 0.5) + delta_w
                q_new = torch.clamp(torch.floor(w_target / s32), q_min, q_max)
                dw = s32 * (q_new - q_cur)
                q_out[:, b0 + j] = q_new.to(torch.int8)
                dw_blk[:, j] = dw
                if j + 1 < cnt:
                    grad_blk[:, j + 1 :].sub_(dw.unsqueeze(1) * h_blk[j : j + 1, j + 1 :])
            if b1 < k:
                grad[:, b1:].sub_(dw_blk @ h32[b0:b1, b1:])

    return q_out, s_f16


def save_layer_checkpoint_atomic(path: Path | str, payload: Dict[str, Any]) -> None:
    """Atomically save a per-layer PTQ checkpoint to Drive (temp file + `os.replace`)."""
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=".tmp-", suffix=".pt", dir=str(p.parent))
    os.close(fd)
    tmp = Path(tmp_str)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, p)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


# ---------------------------------------------------------------------------
# SKU Policy, Contiguous Permutation Builder, & MCKP Allocation Plan (pure Python)
# ---------------------------------------------------------------------------

Q1_MOE_CAP_BYTES = int(23.10 * (1024**3))
S1_MOE_CAP_BYTES = int(16.70 * (1024**3))
Q1_DL1_MOE_CAP_BYTES = int(18.60 * (1024**3))
Q1_DL1_DN_GU_KL_RATIO = 0.697
FULL_35B_MOE_WEIGHTS = 40 * 256 * 3 * 2048 * 512

_TIER_ORDER_3: Tuple[str, ...] = ("t8", "t6", "t4")
_TIER_ORDER_4: Tuple[str, ...] = ("t8", "t6", "t5", "t4")
_TIER_ORDER_4_DL1: Tuple[str, ...] = ("t8", "t6", "t4", "t3")
_TIER_RANK: Dict[str, int] = {"t8": 0, "t6": 1, "t5": 2, "t4": 3, "t3": 4}


def normalize_qwen4_sku(sku: str) -> str:
    s = str(sku).strip().lower()
    if s in ("q1", "q1-128g", "q1_128g"):
        return "q1-128g"
    if s in ("s1", "s1-32g", "s1_32g"):
        return "s1-32g"
    if s in ("q1-dl1", "q1_dl1"):
        return "q1-dl1"
    raise ValueError(f"unsupported Qwen4 SKU {sku!r} (expected 'q1-128g', 's1-32g' or 'q1-dl1')")


def resolve_qwen4_sku_policy(
    sku: str,
    cfg: Qwen4TextConfig,
    gate_g1_locks: Optional[Dict[str, Any]] = None,
    *,
    moe_cap_gib: Optional[float] = None,
    deltanet_tier_override: Optional[str] = None,
    shared_expert_tier_override: Optional[str] = None,
    allow_t5_override: Optional[bool] = None,
    t4_codec: str = "t4",
    t3_codec: Optional[str] = None,
    asymmetric_gu_dn_override: Optional[bool] = None,
    normalize_layers: bool = False,
    dn_gu_kl_ratio_override: Optional[float] = None,
    early_floor_layers_override: Optional[Sequence[int]] = None,
    tier_mse_proxies_override: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Resolve locked Qwen4 `Q1-128G` / `S1-32G` tier policy from Gate G1 locks and model geometry."""
    canon_sku = normalize_qwen4_sku(sku)
    t4_codec = str(t4_codec or "t4")
    if t4_codec not in DL1_KL_RATIO_VS_T4:
        raise ValueError(f"unsupported t4_codec {t4_codec!r}")
    if t3_codec is not None:
        t3_codec = str(t3_codec)
        if t3_codec not in ("dl1_3b", "dl1_3b_fast", "dl1_2b", "dl1_2.5b", "dl1_3.5b"):
            raise ValueError(f"unsupported t3_codec {t3_codec!r} (expected sub-4-bit Direct-L1)")

    dec = (gate_g1_locks.get("decision", gate_g1_locks) if isinstance(gate_g1_locks, dict) else {}) or {}

    eq_win = str(dec.get("equilibration_winner", "heq_alpha025")).lower()
    if "smoothquant" in eq_win:
        eq_mode, eq_alpha = "smoothquant", 0.50
    else:
        eq_mode, eq_alpha = "heq", 0.25

    summary_kl = dec.get("summary_kl") or {}
    tier_mse_proxies = dict(DEFAULT_TIER_MSE_PROXIES)
    if (
        isinstance(summary_kl, dict)
        and all(summary_kl.get(k) is not None and float(summary_kl[k]) > 0.0 for k in ("moe_all_t8", "moe_all_t6", "moe_all_t4"))
    ):
        ple_floor_raw = float(dec.get("ple_q8_kl", 0.0) or 0.0)
        raw_t8 = float(summary_kl["moe_all_t8"])
        floor_sub = ple_floor_raw if (0.0 < ple_floor_raw < raw_t8) else 0.0
        p8 = max(raw_t8 - floor_sub, 1e-7)
        p6 = max(float(summary_kl["moe_all_t6"]) - floor_sub, p8 * 1.1)
        p4 = max(float(summary_kl["moe_all_t4"]) - floor_sub, p6 * 1.1)
        p5_raw = summary_kl.get("moe_all_t5")
        if p5_raw is not None:
            p5_adj = float(p5_raw) - floor_sub
            p5 = p5_adj if (p6 < p5_adj < p4) else math.sqrt(p6 * p4)
        else:
            p5 = math.sqrt(p6 * p4)
        tier_mse_proxies = {"t8": p8, "t6": p6, "t5": p5, "t4": p4}

    tier_bits = dict(TIER_BITS)
    if tier_mse_proxies_override is not None:
        if "t8" not in tier_mse_proxies_override or "t6" not in tier_mse_proxies_override:
            raise ValueError("tier_mse_proxies_override must include at least 't8' and 't6'")
        for k_m, v_m in tier_mse_proxies_override.items():
            vf = float(v_m)
            if not math.isfinite(vf) or vf <= 0.0:
                raise ValueError(f"tier_mse_proxies_override[{k_m!r}]={v_m} must be positive finite")
            tier_mse_proxies[str(k_m)] = vf
        if not (tier_mse_proxies["t8"] < tier_mse_proxies["t6"]):
            raise ValueError(
                f"non-monotonic tier_mse_proxies_override: t8={tier_mse_proxies['t8']} >= t6={tier_mse_proxies['t6']}"
            )
    p4_base = tier_mse_proxies["t4"]
    p6_cur = tier_mse_proxies["t6"]
    if tier_mse_proxies_override is not None and t4_codec in tier_mse_proxies_override:
        tier_mse_proxies["t4"] = max(float(tier_mse_proxies_override[t4_codec]), p6_cur * 1.15)
    elif tier_mse_proxies_override is None or "t4" not in tier_mse_proxies_override:
        tier_mse_proxies["t4"] = max(p4_base * DL1_KL_RATIO_VS_T4[t4_codec], p6_cur * 1.15)
    _codec_bits = {
        "t4": 4.0,
        "dl1_4b": 4.0,
        "dl1_4b_t12": 4.0,
        "dl1_4b_l13": 4.0,
        "dl1_4.5b": 4.5,
        "dl1_4.5b_l13": 4.5,
        "dl1_3.5b": 3.5,
        "dl1_3b": 3.0,
        "dl1_3b_fast": 3.0,
        "dl1_2.5b": 2.5,
        "dl1_2b": 2.0,
    }
    tier_bits["t4"] = _codec_bits[t4_codec]
    if t3_codec is not None:
        tier_bits["t3"] = _codec_bits[t3_codec]
        slope_46 = (tier_mse_proxies["t4"] - p6_cur) / max(1.0, 6.0 - tier_bits["t4"])
        db34 = max(0.5, tier_bits["t4"] - tier_bits["t3"])
        tier_mse_proxies["t3"] = max(
            p4_base * DL1_KL_RATIO_VS_T4[t3_codec],
            tier_mse_proxies["t4"] + slope_46 * db34 * 1.05,
        )
    else:
        tier_mse_proxies.setdefault("t3", p4_base * DL1_KL_RATIO_VS_T4["dl1_3b"])

    n_layers = cfg.num_hidden_layers
    n_experts = cfg.num_experts
    cur_moe_w = n_layers * n_experts * 3 * cfg.hidden_size * cfg.moe_intermediate_size
    scale_ratio = float(cur_moe_w) / float(FULL_35B_MOE_WEIGHTS)
    is_tiny = cur_moe_w < FULL_35B_MOE_WEIGHTS

    if canon_sku == "q1-128g":
        q1_dec = dec.get("q1_128g") or {}
        deltanet_tier = str(deltanet_tier_override or q1_dec.get("deltanet_tier", "t8")).lower()
        if deltanet_tier not in ("bf16", "t8"):
            raise ValueError(f"Q1-128G deltanet_tier must be 'bf16' or 't8', got {deltanet_tier!r}")
        qsa_tier = "bf16"
        shared_expert_tier = str(shared_expert_tier_override or q1_dec.get("shared_expert_tier", "t8")).lower()
        if shared_expert_tier not in ("bf16", "t8"):
            raise ValueError(f"Q1-128G shared_expert_tier must be 'bf16' or 't8', got {shared_expert_tier!r}")
        head_tier = "t8"
        head_t8_rows: Optional[int] = None
        int8_embed = False
        allowed_expert_tiers: Tuple[str, ...] = ("t6", "t8")
        use_t5 = False
        tail_floor_layers = min(2, n_layers)
        if early_floor_layers_override is not None:
            early_floor_layers = tuple(
                sorted({int(l) for l in early_floor_layers_override if 0 <= int(l) < n_layers})
            )
        else:
            early_floor_layers = ()
        asymmetric_gu_dn = False if asymmetric_gu_dn_override is None else bool(asymmetric_gu_dn_override)
        dn_gu_kl_ratio: Optional[float] = None if dn_gu_kl_ratio_override is None else float(dn_gu_kl_ratio_override)
        all_t6_bytes = (cur_moe_w * 6) // 8
        all_t8_bytes = cur_moe_w
        if moe_cap_gib is not None:
            moe_budget_bytes = int(moe_cap_gib * (1024**3))
        elif is_tiny:
            step_one = (3 * cfg.hidden_size * cfg.moe_intermediate_size * 2) // 8
            moe_budget_bytes = min(all_t8_bytes, max(int(round(Q1_MOE_CAP_BYTES * scale_ratio)), all_t6_bytes + step_one))
        else:
            moe_budget_bytes = Q1_MOE_CAP_BYTES
    elif canon_sku == "q1-dl1":
        if t3_codec is not None:
            raise ValueError("q1-dl1 is pure 3-tier [T8, T6, dl1_4b] and forbids t3_codec")
        if allow_t5_override:
            raise ValueError("q1-dl1 forbids T5; it is pure 3-tier [T8, T6, dl1_4b]")
        deltanet_tier = str(deltanet_tier_override or "bf16").lower()
        if deltanet_tier not in ("bf16", "t8"):
            raise ValueError(f"Q1-DL1 deltanet_tier must be 'bf16' or 't8', got {deltanet_tier!r}")
        qsa_tier = "bf16"
        shared_expert_tier = "bf16"
        head_tier = "t8"
        head_t8_rows = None
        int8_embed = False
        allowed_expert_tiers = ("t4", "t6", "t8")
        use_t5 = False
        tail_floor_layers = min(2, n_layers)
        if early_floor_layers_override is not None:
            early_floor_layers = tuple(
                sorted({int(l) for l in early_floor_layers_override if 0 <= int(l) < n_layers})
            )
        else:
            early_floor_layers = tuple(l for l in ((0,) if is_tiny else (0, 1)) if l < n_layers)
        asymmetric_gu_dn = True if asymmetric_gu_dn_override is None else bool(asymmetric_gu_dn_override)
        dn_gu_kl_ratio = (
            Q1_DL1_DN_GU_KL_RATIO if dn_gu_kl_ratio_override is None else float(dn_gu_kl_ratio_override)
        )
        floor_set = set(early_floor_layers)
        for l_idx in range(max(0, n_layers - tail_floor_layers), n_layers):
            floor_set.add(l_idx)
        one_layer_w = n_experts * 3 * cfg.hidden_size * cfg.moe_intermediate_size
        base_bits = tier_bits["t4"]
        floor_bytes = len(floor_set) * ((one_layer_w * 6) // 8) + (n_layers - len(floor_set)) * int(
            round(one_layer_w * float(base_bits) / 8.0)
        )
        all_t8_bytes = cur_moe_w
        if moe_cap_gib is not None:
            moe_budget_bytes = int(moe_cap_gib * (1024**3))
        elif is_tiny:
            raw_scaled = int(round(Q1_DL1_MOE_CAP_BYTES * scale_ratio))
            moe_budget_bytes = min(all_t8_bytes, max(raw_scaled, int(round(floor_bytes * 1.12))))
        else:
            moe_budget_bytes = Q1_DL1_MOE_CAP_BYTES
    else:
        s1_dec = dec.get("s1_32g") or {}
        t5_dec = dec.get("t5_gate") or {}
        adopt_t5 = bool(t5_dec.get("adopt_t5", False)) if allow_t5_override is None else bool(allow_t5_override)
        if t3_codec is not None and adopt_t5:
            raise ValueError("4-tier t3_codec cannot be combined with T5; pass --no-t5")
        use_t5 = adopt_t5
        if t3_codec is not None:
            allowed_expert_tiers = ("t3", "t4", "t6", "t8")
        elif adopt_t5:
            allowed_expert_tiers = ("t4", "t5", "t6", "t8")
        else:
            allowed_expert_tiers = ("t4", "t6", "t8")
        deltanet_tier = str(deltanet_tier_override or s1_dec.get("deltanet_tier", "t8")).lower()
        qsa_tier = str(s1_dec.get("qsa_tier", "t8")).lower()
        shared_expert_tier = str(s1_dec.get("shared_expert_tier", "t8")).lower()
        head_tier = "zipf_t8_t4"
        raw_t8_rows = int(s1_dec.get("head_t8_rows", 16_384))
        if cfg.vocab_size <= raw_t8_rows:
            head_t8_rows = max(128, ((cfg.vocab_size // 2) // 128) * 128)
            if head_t8_rows >= cfg.vocab_size:
                head_t8_rows = 128
        else:
            head_t8_rows = raw_t8_rows
        int8_embed = True
        tail_floor_layers = min(n_layers, max(2, int(s1_dec.get("tail_floor_layers", 2))))
        if early_floor_layers_override is not None:
            early_floor_layers = tuple(
                sorted({int(l) for l in early_floor_layers_override if 0 <= int(l) < n_layers})
            )
        else:
            early_floor_layers = tuple(
                sorted({int(l) for l in (s1_dec.get("early_floor_layers") or []) if 0 <= int(l) < n_layers})
            )
        asymmetric_gu_dn = (
            bool(s1_dec.get("asymmetric_gu_dn", False))
            if asymmetric_gu_dn_override is None
            else bool(asymmetric_gu_dn_override)
        )
        raw_dn_ratio = s1_dec.get("dn_to_gu_kl_ratio")
        if dn_gu_kl_ratio_override is not None:
            dn_gu_kl_ratio = float(dn_gu_kl_ratio_override)
        elif raw_dn_ratio is not None:
            dn_gu_kl_ratio = float(raw_dn_ratio)
        else:
            dn_gu_kl_ratio = None

        # Exact floor bytes (tail + early layers at >= T6, remaining layers at T4).
        floor_set = set(early_floor_layers)
        for l_idx in range(max(0, n_layers - tail_floor_layers), n_layers):
            floor_set.add(l_idx)
        one_layer_w = n_experts * 3 * cfg.hidden_size * cfg.moe_intermediate_size
        base_bits = tier_bits["t3"] if t3_codec is not None else tier_bits["t4"]
        floor_bytes = len(floor_set) * ((one_layer_w * 6) // 8) + (n_layers - len(floor_set)) * int(
            round(one_layer_w * float(base_bits) / 8.0)
        )
        all_t8_bytes = cur_moe_w
        if moe_cap_gib is not None:
            moe_budget_bytes = int(moe_cap_gib * (1024**3))
        elif is_tiny:
            raw_scaled = int(round(S1_MOE_CAP_BYTES * scale_ratio))
            # On tiny 4L models, tail floor (2/4=50% layers) raises floor bpw to 5.0; ensure headroom for upgrades.
            moe_budget_bytes = min(all_t8_bytes, max(raw_scaled, int(round(floor_bytes * 1.12))))
        else:
            moe_budget_bytes = S1_MOE_CAP_BYTES

    attn_tiers = [qsa_tier if cfg.is_qsa(l_idx) else deltanet_tier for l_idx in range(n_layers)]
    return {
        "sku": canon_sku,
        "eq_mode": eq_mode,
        "eq_alpha": eq_alpha,
        "equilibration_winner": eq_win,
        "deltanet_tier": deltanet_tier,
        "qsa_tier": qsa_tier,
        "attn_tiers": attn_tiers,
        "shared_expert_tier": shared_expert_tier,
        "head_tier": head_tier,
        "head_t8_rows": head_t8_rows,
        "int8_embed": int8_embed,
        "allowed_expert_tiers": list(allowed_expert_tiers),
        "use_t5": use_t5,
        "tail_floor_layers": tail_floor_layers,
        "early_floor_layers": list(early_floor_layers),
        "asymmetric_gu_dn": asymmetric_gu_dn,
        "normalize_layers": bool(normalize_layers),
        "dn_gu_kl_ratio": dn_gu_kl_ratio,
        "moe_budget_bytes": int(moe_budget_bytes),
        "tier_mse_proxies": tier_mse_proxies,
        "tier_bits": tier_bits,
        "t4_codec": t4_codec,
        "t3_codec": t3_codec if canon_sku == "s1-32g" else None,
    }


def build_contiguous_expert_perm(
    gu_tiers_l: Sequence[str],
    dn_tiers_l: Sequence[str],
    use_t5: bool = False,
    use_t3: bool = False,
) -> Tuple[List[int], List[int], List[int], List[str], List[str]]:
    """Build canonical descending `[T8, T6, (T5), T4, (T3)]` expert permutation guaranteeing BOTH `gate_up`
    and `down` are contiguous under the single shared router permutation `perm`.

    Returns `(perm, gu_counts, dn_counts, gu_tiers_aligned, dn_tiers_aligned)` where `perm[new] = old`
    and `gu_tiers_aligned` / `dn_tiers_aligned` are indexed by original expert ID `old`.
    """
    n_exp = len(gu_tiers_l)
    if len(dn_tiers_l) != n_exp:
        raise ValueError("gu_tiers_l and dn_tiers_l must have identical lengths")
    if use_t5 and use_t3:
        raise ValueError("use_t5 and use_t3 are mutually exclusive")
    order = _TIER_ORDER_4_DL1 if use_t3 else (_TIER_ORDER_4 if use_t5 else _TIER_ORDER_3)

    gu_list = [str(t).lower() for t in gu_tiers_l]
    dn_list = [str(t).lower() for t in dn_tiers_l]

    if gu_list == dn_list:
        perm: List[int] = []
        counts: List[int] = []
        for t in order:
            ids = [e for e in range(n_exp) if gu_list[e] == t]
            counts.append(len(ids))
            perm.extend(ids)
        if len(perm) != n_exp:
            raise ValueError(f"unexpected tier in {set(gu_list)} not in {order}")
        return perm, counts, list(counts), gu_list, dn_list

    # Asymmetric: sort experts descending by (down_tier, gate_up_tier, orig_id) so `down` is exact
    # contiguous `[T8, T6, (T5), T4]`, and project `gate_up` tier counts monotonically onto `perm`
    # so `gate_up` is ALSO exact contiguous `[T8, T6, (T5), T4]` at identical byte cost!
    perm = sorted(range(n_exp), key=lambda e: (_TIER_RANK[dn_list[e]], _TIER_RANK[gu_list[e]], e))
    dn_counts = [sum(1 for e in perm if dn_list[e] == t) for t in order]
    gu_counts = [sum(1 for e in perm if gu_list[e] == t) for t in order]

    # Check if gu along perm is already non-decreasing in rank; if not, preserve exact gu_counts along perm.
    gu_ranks_perm = [_TIER_RANK[gu_list[e]] for e in perm]
    if any(gu_ranks_perm[i] > gu_ranks_perm[i + 1] for i in range(n_exp - 1)):
        gu_aligned = [""] * n_exp
        cursor = 0
        for t, cnt in zip(order, gu_counts):
            for pos in range(cursor, cursor + cnt):
                gu_aligned[perm[pos]] = t
            cursor += cnt
    else:
        gu_aligned = gu_list

    return perm, gu_counts, dn_counts, gu_aligned, dn_list


def plan_qwen4_ptq_allocation(
    cfg: Qwen4TextConfig,
    policy: Dict[str, Any],
    sens_gu: Optional[Sequence[Sequence[float]]] = None,
    sens_dn: Optional[Sequence[Sequence[float]]] = None,
    hit_counts: Optional[Sequence[Sequence[int]]] = None,
    t4_codec: str = "t4",
    t3_codec: Optional[str] = None,
    protocol_provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build complete MCKP allocation + canonical contiguous `[T8, T6, (T5), T4, (T3)]` permutations + `v6` config."""
    from .qwen4_pack import build_qwen4_v6_quantization_config

    n_layers = cfg.num_hidden_layers
    n_experts = cfg.num_experts
    s_gu = [[1.0] * n_experts for _ in range(n_layers)] if sens_gu is None else [list(row) for row in sens_gu]
    s_dn = [[1.0] * n_experts for _ in range(n_layers)] if sens_dn is None else [list(row) for row in sens_dn]

    eff_t3_opt = policy.get("t3_codec") if t3_codec is None else t3_codec
    mckp = allocate_mckp_split_tiers(
        sensitivities_gu=s_gu,
        sensitivities_dn=s_dn,
        hidden=cfg.hidden_size,
        inter=cfg.moe_intermediate_size,
        max_moe_weight_bytes=int(policy["moe_budget_bytes"]),
        allowed_tiers=policy["allowed_expert_tiers"],
        tier_mse_proxies=policy["tier_mse_proxies"],
        temper_power=0.75,
        median_floor_frac=0.10,
        tail_floor_layers=int(policy["tail_floor_layers"]),
        early_floor_layers=policy["early_floor_layers"],
        asymmetric=bool(policy["asymmetric_gu_dn"]),
        tier_bits=policy.get("tier_bits"),
        normalize_layers=bool(policy.get("normalize_layers", False)),
        layer_weights=policy.get("layer_weights"),
        dn_gu_kl_ratio=policy.get("dn_gu_kl_ratio"),
    )

    use_t5 = bool(policy["use_t5"]) and any(
        row.get("t5", 0) > 0 for row in (mckp["gu_counts_by_tier"] + mckp["dn_counts_by_tier"])
    )
    use_t3 = (eff_t3_opt is not None) and any(
        row.get("t3", 0) > 0 for row in (mckp["gu_counts_by_tier"] + mckp["dn_counts_by_tier"])
    )

    expert_perms: List[List[int]] = []
    gu_counts_all: List[List[int]] = []
    dn_counts_all: List[List[int]] = []
    gu_tiers_aligned: List[List[str]] = []
    dn_tiers_aligned: List[List[str]] = []

    for l_idx in range(n_layers):
        perm, g_c, d_c, g_al, d_al = build_contiguous_expert_perm(
            mckp["gu_tiers"][l_idx], mckp["dn_tiers"][l_idx], use_t5=use_t5, use_t3=use_t3
        )
        expert_perms.append(perm)
        gu_counts_all.append(g_c)
        dn_counts_all.append(d_c)
        gu_tiers_aligned.append(g_al)
        dn_tiers_aligned.append(d_al)

    is_symmetric = gu_counts_all == dn_counts_all
    qcfg = build_qwen4_v6_quantization_config(
        expert_tier_counts=gu_counts_all if is_symmetric else [],
        expert_gu_tier_counts=None if is_symmetric else gu_counts_all,
        expert_dn_tier_counts=None if is_symmetric else dn_counts_all,
        attn_tiers=policy["attn_tiers"],
        head_tier=policy["head_tier"],
        head_t8_rows=policy["head_t8_rows"],
        int8_embed=bool(policy["int8_embed"]),
        shared_expert_tier=policy["shared_expert_tier"],
        act_dtype="bfloat16",
        kv_dtype="q8",
        ple_format="external_q8_mmap",
        t4_codec=t4_codec,
        t3_codec=(str(eff_t3_opt) if use_t3 else None),
        protocol=protocol_provenance,
    )

    # Compute token share served at >= T6 if hit_counts provided.
    tok_hi = 0
    tok_tot = 0
    if hit_counts is not None:
        for l_idx in range(n_layers):
            for e_idx in range(n_experts):
                c = int(hit_counts[l_idx][e_idx])
                tok_tot += c
                if gu_tiers_aligned[l_idx][e_idx] in ("t8", "t6") and dn_tiers_aligned[l_idx][e_idx] in ("t8", "t6"):
                    tok_hi += c

    return {
        "sku": policy["sku"],
        "policy": policy,
        "use_t5": use_t5,
        "symmetric": is_symmetric,
        "expert_perms": expert_perms,
        "gu_tier_counts": gu_counts_all,
        "dn_tier_counts": dn_counts_all,
        "gu_tiers": gu_tiers_aligned,
        "dn_tiers": dn_tiers_aligned,
        "quantization_config": qcfg,
        "total_moe_bytes": int(mckp["total_moe_bytes"]),
        "budget_bytes": int(mckp["budget_bytes"]),
        "total_moe_gib": float(mckp["total_moe_bytes"]) / (1024**3),
        "avg_bpw": float(mckp["avg_bpw"]),
        "token_share_ge_t6": float(tok_hi) / max(1, tok_tot) if hit_counts is not None else None,
    }


# ---------------------------------------------------------------------------
# GPU Pack/Unpack, Batched FP64 Cholesky GPTQ + CD, & Shared-Group su Polish
# ---------------------------------------------------------------------------


def unpack_t6_le_torch(w_hi: Any, w_lo: Any) -> Any:
    """GPU-native PyTorch `T6` unpacker: `(w_hi i4, w_lo u2)` -> signed `int8` `q6 in [-32, 31]`."""
    import torch
    from .quant import unpack_i4_le_torch

    hi = unpack_i4_le_torch(w_hi).to(torch.int16)
    p = w_lo.to(torch.uint8)
    lo = torch.empty((*p.shape[:-1], p.shape[-1] * 4), dtype=torch.int16, device=p.device)
    lo[..., 0::4] = (p & 3).to(torch.int16)
    lo[..., 1::4] = ((p >> 2) & 3).to(torch.int16)
    lo[..., 2::4] = ((p >> 4) & 3).to(torch.int16)
    lo[..., 3::4] = ((p >> 6) & 3).to(torch.int16)
    return (hi * 4 + lo).to(torch.int8)


def pack_t5_le_torch(q5: Any) -> Tuple[Any, Any]:
    """GPU-native PyTorch `T5` packer matching `pack_t5_le_np` byte-for-byte."""
    import torch
    from .quant import pack_i4_le_torch

    q = q5.to(torch.int16)
    q_lo = (q & 1).to(torch.uint8)
    q_hi = ((q - q_lo.to(torch.int16)) >> 1).to(torch.int8)
    w_hi = pack_i4_le_torch(q_hi)
    w_lo = torch.zeros((*q_lo.shape[:-1], q_lo.shape[-1] // 8), dtype=torch.uint8, device=q5.device)
    for bit in range(8):
        w_lo |= q_lo[..., bit::8] << bit
    return w_hi, w_lo.contiguous()


def unpack_t5_le_torch(w_hi: Any, w_lo: Any) -> Any:
    """GPU-native PyTorch `T5` unpacker: `(w_hi i4, w_lo u1)` -> signed `int8` `q5 in [-16, 15]`."""
    import torch
    from .quant import unpack_i4_le_torch

    hi = unpack_i4_le_torch(w_hi).to(torch.int16)
    p = w_lo.to(torch.uint8)
    lo = torch.empty((*p.shape[:-1], p.shape[-1] * 8), dtype=torch.int16, device=p.device)
    for bit in range(8):
        lo[..., bit::8] = ((p >> bit) & 1).to(torch.int16)
    return (hi * 2 + lo).to(torch.int8)


def pack_split_codes_torch(
    q_perm: Any,
    counts: Sequence[int],
    packed_t4_perm: Optional[Any] = None,
    packed_t3_perm: Optional[Any] = None,
    t3_codec: Optional[str] = None,
) -> Dict[str, Any]:
    """Pack contiguous permuted `q_perm int8 [E, N, K]` into split `hrq_w_t*` tensors on CPU."""
    from .quant import pack_i4_le_torch
    from .qwen4_pack import unpack_tier_counts_5

    n8, n6, n5, n4, n3 = unpack_tier_counts_5(counts, t3_codec=t3_codec)

    out: Dict[str, Any] = {}
    cur = 0
    if n8 > 0:
        out["hrq_w_t8"] = q_perm[cur : cur + n8].to(device="cpu", dtype=q_perm.dtype).contiguous()
        cur += n8
    if n6 > 0:
        wh, wl = pack_t6_le_torch(q_perm[cur : cur + n6])
        out["hrq_w_t6_hi"] = wh.to("cpu").contiguous()
        out["hrq_w_t6_lo"] = wl.to("cpu").contiguous()
        cur += n6
    if n5 > 0:
        wh, wl = pack_t5_le_torch(q_perm[cur : cur + n5])
        out["hrq_w_t5_hi"] = wh.to("cpu").contiguous()
        out["hrq_w_t5_lo"] = wl.to("cpu").contiguous()
        cur += n5
    if n4 > 0:
        if packed_t4_perm is not None:
            out["hrq_w_t4"] = packed_t4_perm.to(device="cpu").contiguous()
        else:
            out["hrq_w_t4"] = pack_i4_le_torch(q_perm[cur : cur + n4]).to("cpu").contiguous()
        cur += n4
    if n3 > 0:
        if packed_t3_perm is None:
            raise ValueError("n3 > 0 requires pre-packed Direct-L1 hrq_w_t3 bytes")
        out["hrq_w_t3"] = packed_t3_perm.to(device="cpu").contiguous()
        cur += n3
    return out


def unpack_split_codes_torch(
    proj_dict: Dict[str, Any],
    counts: Sequence[int],
    device: Any,
    t4_codec: str = "t4",
    t3_codec: Optional[str] = None,
) -> Any:
    """Unpack split `hrq_w_t*` bank into contiguous `int8 [E, N, K]` on `device`."""
    import torch
    from .quant import unpack_i4_le_torch
    from .qwen4_pack import unpack_tier_counts_5

    n8, n6, n5, n4, n3 = unpack_tier_counts_5(counts, t3_codec=t3_codec)

    parts: List[Any] = []
    if n8 > 0:
        parts.append(proj_dict["hrq_w_t8"].to(device=device, dtype=torch.int8))
    if n6 > 0:
        parts.append(
            unpack_t6_le_torch(
                proj_dict["hrq_w_t6_hi"].to(device=device),
                proj_dict["hrq_w_t6_lo"].to(device=device),
            )
        )
    if n5 > 0:
        parts.append(
            unpack_t5_le_torch(
                proj_dict["hrq_w_t5_hi"].to(device=device),
                proj_dict["hrq_w_t5_lo"].to(device=device),
            )
        )
    if n4 > 0:
        if t4_codec == "t4":
            parts.append(unpack_i4_le_torch(proj_dict["hrq_w_t4"].to(device=device)))
        else:
            from .direct_l1_trellis import unpack_dl1_stream_torch

            parts.append(unpack_dl1_stream_torch(proj_dict["hrq_w_t4"], t4_codec, device=device))
    if n3 > 0:
        if t3_codec is None:
            raise ValueError("n3 > 0 requires t3_codec")
        from .direct_l1_trellis import unpack_dl1_stream_torch

        parts.append(unpack_dl1_stream_torch(proj_dict["hrq_w_t3"], str(t3_codec), device=device))
    return torch.cat(parts, dim=0)


def gptq_quantize_batch_torch(
    w_b: Any,
    h_b: Any,
    tier: str,
    damp: float = 0.01,
    kish_neffs: Optional[Sequence[Optional[float]]] = None,
    block_size: int = 128,
    cd_iters: int = 1,
) -> Tuple[Any, Any]:
    """Batched FP64 Cholesky GPTQ (Kish-adapted damping) + strictly monotonic F16 scale refit + Hessian CD.

    Processes `B` same-tier expert matrices `[B, N, K]` simultaneously with `B` per-expert Hessians
    `[B, K, K]`, cutting Python/CUDA launch overhead by `16x-32x` vs single-matrix calls while
    preserving exact FP64 math and safe dead-diagonal regularization (never zeroing rotated columns!).
    """
    import torch

    q_bounds = {
        "t8": (-128, 127, 127.5),
        "t6": (-32, 31, 31.5),
        "t5": (-16, 15, 15.5),
        "t4": (-8, 7, 7.5),
    }
    if tier not in q_bounds:
        raise ValueError(f"unsupported tier {tier!r}")
    q_min, q_max, max_level = q_bounds[tier]

    dev = w_b.device
    b_sz, n, k = int(w_b.shape[0]), int(w_b.shape[1]), int(w_b.shape[2])
    h = h_b.to(device=dev, dtype=torch.float64).clone()
    h = 0.5 * (h + h.transpose(-2, -1))

    diag = torch.diagonal(h, dim1=-2, dim2=-1)  # [B, K]
    pos_mask = diag > 0.0
    pos_cnt = pos_mask.sum(dim=-1)
    mean_d_raw = torch.where(
        pos_cnt > 0,
        (diag * pos_mask).sum(dim=-1) / pos_cnt.clamp_min(1),
        torch.ones_like(pos_cnt, dtype=torch.float64),
    )
    mean_d_t = torch.clamp(mean_d_raw, min=1e-12)
    dead_mask = ~pos_mask
    if bool(dead_mask.any().item()):
        # Never zero out rotated columns; regularize dead diagonals to clean RTN fallback.
        diag.copy_(torch.where(dead_mask, mean_d_t.unsqueeze(-1).expand_as(diag), diag))
    eff_damps = [
        kish_adapted_damp(damp, kish_neff=(None if kish_neffs is None else kish_neffs[i]))
        for i in range(b_sz)
    ]
    eff_d_t = torch.tensor(eff_damps, device=dev, dtype=torch.float64)
    lam_t = eff_d_t * mean_d_t
    diag.add_(lam_t.unsqueeze(-1))

    # Batched upper-triangular Cholesky inverse factor via single flipped FP64 Cholesky + triangular solve
    # (`2/3 K^3` vs `4/3 K^3` — 2x less FP64 LAPACK on Blackwell 1:64 FP64!).
    h_inv = torch.empty((b_sz, k, k), device=dev, dtype=torch.float64)
    eye_b = torch.eye(k, device=dev, dtype=torch.float64).unsqueeze(0).expand(b_sz, k, k)
    r_all, info = torch.linalg.cholesky_ex(h.flip(-2, -1))
    ok_mask = info == 0
    if bool(torch.all(ok_mask).item()):
        u_rev = r_all.flip(-2, -1).contiguous()
        h_inv.copy_(torch.linalg.solve_triangular(u_rev, eye_b, upper=True))
    else:
        ok_list = ok_mask.tolist()
        lam_list = lam_t.tolist()
        eye_1 = torch.eye(k, device=dev, dtype=torch.float64)
        for i in range(b_sz):
            if ok_list[i]:
                try:
                    u_rev_i = r_all[i].flip(0, 1).contiguous()
                    h_inv[i] = torch.linalg.solve_triangular(u_rev_i, eye_1, upper=True)
                    continue
                except RuntimeError:
                    pass
            h_inv[i] = _single_cholesky_inv_upper_torch(h[i], lam_list[i])

    # Normalize H & H_inv to O(1) per batch item before FP32 GPTQ/CD (scale-invariant, 15x-30x faster on Blackwell!).
    h_inv_scale = torch.clamp(torch.diagonal(h_inv, dim1=-2, dim2=-1).mean(dim=-1), min=1e-12)
    h_inv32 = (h_inv / h_inv_scale[:, None, None]).to(torch.float32)
    h32 = (h / mean_d_t[:, None, None]).to(torch.float32)
    wf32 = w_b.to(device=dev, dtype=torch.float32).clone()

    # Initial per-row F16 scale.
    row_max = wf32.abs().amax(dim=-1)  # [B, N]
    s_raw = torch.where(row_max == 0.0, torch.ones_like(row_max), row_max / max_level)
    s_f16 = torch.clamp(s_raw, min=MIN_SCALE_F16).to(torch.float16)
    s32 = s_f16.to(torch.float32)

    q_out = torch.empty((b_sz, n, k), device=dev, dtype=torch.int8)
    for b0 in range(0, k, block_size):
        b1 = min(b0 + block_size, k)
        cnt = b1 - b0
        w_blk = wf32[:, :, b0:b1].clone()
        err_blk = torch.zeros_like(w_blk)
        hi_blk = h_inv32[:, b0:b1, b0:b1]
        for j in range(cnt):
            col = w_blk[:, :, j]  # [B, N]
            d_jj = torch.clamp(hi_blk[:, j, j], min=1e-12).unsqueeze(1)  # [B, 1]
            qj = torch.clamp(torch.floor(col / s32), q_min, q_max)
            q_out[:, :, b0 + j] = qj.to(torch.int8)
            w_hat = s32 * (qj + 0.5)
            err = (col - w_hat) / d_jj
            err_blk[:, :, j] = err
            if j + 1 < cnt:
                w_blk[:, :, j + 1 :] -= err.unsqueeze(-1) * hi_blk[:, j, j + 1 :].unsqueeze(1)
        if b1 < k:
            wf32[:, :, b1:] -= torch.bmm(err_blk, h_inv32[:, b0:b1, b1:])

    # Strictly monotonic per-row F16 scale refit (exact 1-BMM quadratic check) + lazy-blocked zero-sync FP32 Hessian CD.
    w_orig32 = w_b.to(device=dev, dtype=torch.float32)
    h_d32 = torch.clamp(torch.diagonal(h32, dim1=-2, dim2=-1), min=1e-12)  # [B, K]
    for _ in range(max(0, int(cd_iters))):
        qf = q_out.to(torch.float32) + 0.5
        qh = torch.bmm(qf, h32)
        num64 = (w_orig32 * qh).sum(dim=-1).to(torch.float64)
        den64 = torch.clamp((qf * qh).sum(dim=-1).to(torch.float64), min=1e-18)
        s_cur64 = s_f16.to(torch.float64)
        s_cand64 = torch.where(row_max == 0.0, s_cur64, torch.clamp(num64 / den64, min=MIN_SCALE_F16))
        s_cand_f16 = s_cand64.to(torch.float32).to(torch.float16)
        sc64 = s_cand_f16.to(torch.float64)
        l_cur = s_cur64 * (s_cur64 * den64 - 2.0 * num64)
        l_new = sc64 * (sc64 * den64 - 2.0 * num64)
        s_f16 = torch.where(l_new < l_cur, s_cand_f16, s_f16)
        s32 = s_f16.to(torch.float32)

        residual = w_orig32 - s32.unsqueeze(-1) * qf
        grad = torch.bmm(residual, h32)  # [B, N, K]
        for b0 in range(0, k, block_size):
            b1 = min(b0 + block_size, k)
            cnt = b1 - b0
            grad_blk = grad[:, :, b0:b1].clone()
            dw_blk = torch.empty((b_sz, n, cnt), device=dev, dtype=torch.float32)
            h_blk = h32[:, b0:b1, b0:b1]
            for j in range(cnt):
                q_cur = q_out[:, :, b0 + j].to(torch.float32)
                delta_w = grad_blk[:, :, j] / h_d32[:, b0 + j].unsqueeze(1)
                w_target = s32 * (q_cur + 0.5) + delta_w
                q_new = torch.clamp(torch.floor(w_target / s32), q_min, q_max)
                dw = s32 * (q_new - q_cur)
                q_out[:, :, b0 + j] = q_new.to(torch.int8)
                dw_blk[:, :, j] = dw
                if j + 1 < cnt:
                    grad_blk[:, :, j + 1 :].sub_(dw.unsqueeze(-1) * h_blk[:, j, j + 1 :].unsqueeze(1))
            if b1 < k:
                grad[:, :, b1:].sub_(torch.bmm(dw_blk, h32[:, b0:b1, b1:]))

    return q_out, s_f16


def _single_cholesky_inv_upper_torch(h_mat: Any, base_lam: float) -> Any:
    import torch

    k = int(h_mat.shape[0])
    eye_k = torch.eye(k, device=h_mat.device, dtype=torch.float64)
    for scale_d in (2.0, 5.0, 10.0, 50.0, 200.0):
        try:
            h_try = h_mat.clone()
            h_try.diagonal().add_((scale_d - 1.0) * max(base_lam, 1e-12))
            r_chol = torch.linalg.cholesky(h_try.flip(0, 1))
            u_rev = r_chol.flip(0, 1).contiguous()
            return torch.linalg.solve_triangular(u_rev, eye_k, upper=True)
        except RuntimeError:
            continue
    return eye_k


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
    from .rotation import full_row_inv_rotate_torch

    dev = w_orig_list[0].device
    h = hessian.to(device=dev, dtype=torch.float64)
    h = 0.5 * (h + h.T)
    k = h.shape[0]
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
    best_loss = loss_before
    best_u_f16 = u_cur_f16.clone()
    accepted_eta = 0.0

    mtm = torch.zeros((k, k), device=dev, dtype=torch.float64)
    mtw = torch.zeros((k, k), device=dev, dtype=torch.float64)
    for w_r, m_r in zip(w_list, m_list):
        mtm.add_(m_r.T @ m_r)
        mtw.add_(m_r.T @ w_r)

    a_mat = 0.5 * (mtm * h + (mtm * h).T)
    b_vec = (mtw * h).sum(dim=1)
    diag_a = torch.clamp(torch.diagonal(a_mat), min=1e-12)
    rhs = b_vec - a_mat @ u_cur

    delta_u = None
    for d_mult in (1.0, 10.0, 100.0):
        try:
            a_reg = a_mat.clone()
            a_reg.diagonal().add_((damp_rel * d_mult) * diag_a)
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
            cand_loss = _group_loss(m_list, cand_eff)
            if cand_loss < best_loss:
                best_loss = cand_loss
                best_u_f16 = cand_f16
                accepted_eta = float(eta)
                break

    best_scales = [s.clone() for s in s_list]
    if refit_s:
        u_fin = best_u_f16.to(torch.float64).unsqueeze(0)
        for r_idx, (w_r, m0_r, s_cur_f16) in enumerate(zip(w_list, m0_list, s_list)):
            z_r = m0_r * u_fin
            zh = z_r @ h
            num = (w_r * zh).sum(dim=1)
            den = torch.clamp((z_r * zh).sum(dim=1), min=1e-18)
            s_cand_f16 = torch.clamp((num / den).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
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


def _solve_quadratic_su_polish_torch(
    a_mat: Any,
    b_vec: Any,
    u_cur_f16: Any,
    damp_rel: float = 1e-3,
    backtrack_steps: Sequence[float] = (1.0, 0.5, 0.25),
) -> Tuple[Any, float, float]:
    """Solve exact damped quadratic `du^T A du - 2 rhs^T du` with strict F16 monotonicity guard.

    Returns `(best_u_f16, accepted_eta, delta_loss <= 0.0)`.
    """
    import torch

    u_cur = u_cur_f16.to(torch.float64).reshape(-1)
    a_sym = 0.5 * (a_mat + a_mat.T)
    diag_a = torch.clamp(torch.diagonal(a_sym), min=1e-12)
    rhs = b_vec - a_sym @ u_cur

    delta_u = None
    for d_mult in (1.0, 10.0, 100.0):
        try:
            a_reg = a_sym.clone()
            a_reg.diagonal().add_((damp_rel * d_mult) * diag_a)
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


def _solve_quadratic_su_polish_batch_torch(
    a_b: Any,
    b_b: Any,
    u_cur_b_f16: Any,
    damp_rel: float = 1e-3,
    backtrack_steps: Sequence[float] = (1.0, 0.5, 0.25),
) -> Tuple[Any, int]:
    """Batched exact damped quadratic `du^T A du - 2 rhs^T du` with strict F16 monotonicity guard.

    Returns `(best_u_b_f16 [B, K], accepted_count)`.
    """
    import torch

    bs = int(a_b.shape[0])
    u_cur = u_cur_b_f16.to(torch.float64)  # [B, K]
    a_sym = 0.5 * (a_b + a_b.transpose(-2, -1))
    diag_a = torch.clamp(torch.diagonal(a_sym, dim1=-2, dim2=-1), min=1e-12)  # [B, K]
    rhs = b_b - torch.bmm(a_sym, u_cur.unsqueeze(-1)).squeeze(-1)  # [B, K]

    a_reg = a_sym.clone()
    torch.diagonal(a_reg, dim1=-2, dim2=-1).add_(damp_rel * diag_a)
    chol, info = torch.linalg.cholesky_ex(a_reg)
    ok_mask = info == 0
    if bool(torch.all(ok_mask).item()):
        delta_u = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
        fin_ok = torch.all(torch.isfinite(delta_u), dim=-1)  # [B]
        best_u = u_cur_b_f16.clone()
        accepted = torch.zeros((bs,), device=a_b.device, dtype=torch.bool)
        for eta in backtrack_steps:
            cand64 = u_cur + float(eta) * delta_u
            cand_f16 = torch.clamp(cand64, -65504.0, 65504.0).to(torch.float32).to(torch.float16)
            cand_eff = cand_f16.to(torch.float64)
            valid = (
                fin_ok
                & (~accepted)
                & torch.all(torch.isfinite(cand64), dim=-1)
                & torch.all(torch.isfinite(cand_eff) & (cand_eff.abs() >= MIN_SCALE_F16), dim=-1)
            )
            du = cand_eff - u_cur
            adu = torch.bmm(a_sym, du.unsqueeze(-1)).squeeze(-1)
            dloss = (du * adu - 2.0 * (rhs * du)).sum(dim=-1)
            take = valid & (dloss < 0.0)
            best_u = torch.where(take.unsqueeze(-1), cand_f16, best_u)
            accepted = accepted | take
        return best_u, int(accepted.sum().item())

    best_u = torch.empty_like(u_cur_b_f16)
    acc_cnt = 0
    for bi in range(bs):
        u_p, eta_e, _ = _solve_quadratic_su_polish_torch(
            a_sym[bi], b_b[bi], u_cur_b_f16[bi], damp_rel=damp_rel, backtrack_steps=backtrack_steps
        )
        if eta_e > 0.0:
            acc_cnt += 1
        best_u[bi] = u_p
    return best_u, acc_cnt


def _quantize_dense_group_torch(
    w_dict: Dict[str, Any],
    hessian: Any,
    n_tok: int,
    tier: str,
    eq_mode: str,
    eq_alpha: float,
    group_name: str,
    cd_iters: int = 1,
    gha_iters: int = 0,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[Any], Dict[str, float]]:
    """Quantize a shared-`su` group of dense projections (`BF16`, `T8`, or `T4`) with GPTQ+CD+Cholesky `su`."""
    import torch
    from .quant import optimize_gha_signs_batch_torch, pack_i4_le_torch
    from .qwen4_decomp import compute_equilibration_su_torch
    from .rotation import full_row_rotate_torch

    names = list(w_dict.keys())
    if tier == "bf16":
        return {nm: {"weight": w_dict[nm].to(torch.bfloat16)} for nm in names}, None, {"accepted_eta": 0.0}

    dev = w_dict[names[0]].device
    h = hessian.to(device=dev, dtype=torch.float64)
    h = 0.5 * (h + h.T)
    h_diag = torch.clamp(torch.diagonal(h).float() / float(max(1, n_tok)), min=1e-12)

    w_cat = torch.cat([w_dict[nm].float() for nm in names], dim=0)
    su_f16 = compute_equilibration_su_torch(
        w_cat, h_diag, mode=eq_mode, alpha=eq_alpha, tensor_name=group_name
    )
    if gha_iters > 0 and tier == "t4":
        su_f16 = optimize_gha_signs_batch_torch(
            w_cat, su_f16, bits=4, gha_iters=gha_iters, shared=True
        ).reshape(-1)
    del w_cat

    su_d = su_f16.to(torch.float64)
    su_inv = 1.0 / su_d
    h_sc = h * (su_d[:, None] * su_d[None, :])
    h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).T).T

    w_orig_list = [w_dict[nm].to(torch.float64) for nm in names]
    q_list: List[Any] = []
    s_list: List[Any] = []
    for w_orig in w_orig_list:
        w_rot = full_row_rotate_torch(w_orig * su_inv.unsqueeze(0))
        q_i, s_i = gptq_quantize_matrix_torch(w_rot, h_rot, tier, cd_iters=cd_iters)
        q_list.append(q_i)
        s_list.append(s_i)

    best_su_f16, best_s_list, lb, la, eta = polish_hrq_su_cholesky_group_torch(
        w_orig_list, q_list, s_list, su_f16, h
    )

    out_projs: Dict[str, Dict[str, Any]] = {}
    for nm, q_i, s_i in zip(names, q_list, best_s_list):
        w_store = pack_i4_le_torch(q_i) if tier == "t4" else q_i.to(torch.int8)
        entry: Dict[str, Any] = {"hrq_w": w_store, "hrq_s": s_i.to(torch.float16), "tier": tier}
        if len(names) == 1:
            entry["hrq_su"] = best_su_f16
        out_projs[nm] = entry
    stats = {"loss_before": lb, "loss_after": la, "accepted_eta": eta}
    return out_projs, best_su_f16, stats


# ---------------------------------------------------------------------------
# Runtime-Exact Quantized Layer Forward & Streaming Pack Evaluation
# ---------------------------------------------------------------------------


def hrnax_linear_forward_torch(
    x: Any,
    proj: Dict[str, Any],
    su_f16: Optional[Any] = None,
) -> Any:
    """Exact runtime HR-NAX linear (`BF16`, `T8`, or `T4`) using F16 post-rotation activations."""
    import torch
    import torch.nn.functional as F
    from .quant import unpack_i4_le_torch
    from .rotation import full_row_rotate_torch

    if "weight" in proj:
        w = proj["weight"].to(device=x.device)
        return F.linear(x.to(w.dtype), w).to(x.dtype)

    su = proj["hrq_su"] if su_f16 is None else su_f16
    su_d = su.to(device=x.device, dtype=torch.float32)
    x_rot = full_row_rotate_torch(x.float() * su_d).to(torch.float16).float()
    tier = proj.get("tier", "t8")
    w_raw = proj["hrq_w"].to(device=x.device)
    q_i8 = unpack_i4_le_torch(w_raw) if (tier == "t4" or w_raw.dtype == torch.uint8) else w_raw.to(torch.int8)
    s_f32 = proj["hrq_s"].to(device=x.device, dtype=torch.float16).float()
    y = F.linear(x_rot, q_i8.float() + 0.5) * s_f32
    return y.to(x.dtype)


def _deltanet_quant_forward_torch(
    x: Any,
    attn: Dict[str, Any],
    cfg: Qwen4TextConfig,
    *,
    return_y_gated: bool = False,
    use_chunked: bool = True,
) -> Any:
    import torch
    import torch.nn.functional as F
    from .qwen4_source import deltanet_chunked_torch, deltanet_recurrent_torch

    bsz, seq_len, _ = x.shape
    in_su = attn.get("in_su")
    qkv_raw = hrnax_linear_forward_torch(x, attn["in_proj_qkv"], su_f16=in_su).float()
    z = hrnax_linear_forward_torch(x, attn["in_proj_z"], su_f16=in_su).float()
    w_a = attn["in_proj_a"].to(device=x.device)
    w_b = attn["in_proj_b"].to(device=x.device)
    a = F.linear(x.to(w_a.dtype), w_a).float()
    b = F.linear(x.to(w_b.dtype), w_b).float()

    conv_dim = cfg.linear_conv_dim
    conv_k = cfg.linear_conv_kernel_dim
    cw = attn["conv1d"].to(device=x.device, dtype=torch.float32).reshape(conv_dim, 1, conv_k)
    qkv_pad = F.pad(qkv_raw.transpose(1, 2), (conv_k - 1, 0))
    qkv_act = F.silu(F.conv1d(qkv_pad, cw, groups=conv_dim)).transpose(1, 2)

    nkh, nvh = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    kd, vd = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    q_len = nkh * kd
    q_raw = qkv_act[..., :q_len].reshape(bsz, seq_len, nkh, kd)
    k_raw = qkv_act[..., q_len : 2 * q_len].reshape(bsz, seq_len, nkh, kd)
    v_raw = qkv_act[..., 2 * q_len :].reshape(bsz, seq_len, nvh, vd)

    q_norm = q_raw * (torch.rsqrt(q_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(float(kd)))
    k_norm = k_raw * torch.rsqrt(k_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    repeat = nvh // nkh
    if repeat > 1:
        q_norm = q_norm.repeat_interleave(repeat, dim=2)
        k_norm = k_norm.repeat_interleave(repeat, dim=2)

    a_log = attn["A_log"].to(device=x.device, dtype=torch.float32)[None, None, :]
    dt_bias = attn["dt_bias"].to(device=x.device, dtype=torch.float32)[None, None, :]
    log_decay = -torch.exp(a_log) * F.softplus(a + dt_bias)
    beta = torch.sigmoid(b)

    if use_chunked and seq_len >= 16:
        y = deltanet_chunked_torch(q_norm, k_norm, v_raw, log_decay, beta)
    else:
        y = deltanet_recurrent_torch(q_norm, k_norm, v_raw, log_decay, beta)

    inv = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
    y_norm = (y * inv) * attn["norm"].to(device=x.device, dtype=torch.float32)[None, None, None, :]
    z_h = z.reshape(bsz, seq_len, nvh, vd)
    gate = F.silu(z_h) if cfg.output_gate_type == "silu" else torch.sigmoid(z_h)
    y_gated = (y_norm * gate).reshape(bsz, seq_len, nvh * vd).to(x.dtype)
    if return_y_gated:
        return y_gated
    return hrnax_linear_forward_torch(y_gated, attn["out_proj"]).to(x.dtype)


def _qsa_quant_forward_torch(
    x: Any,
    attn: Dict[str, Any],
    cfg: Qwen4TextConfig,
    rope_cache: Dict[int, Tuple[Any, Any]],
    *,
    return_attn_pre_o: bool = False,
) -> Any:
    import torch
    import torch.nn.functional as F
    from .qwen4_source import (
        _apply_partial_neox_rope_torch,
        _make_rope_cos_sin_torch,
        _rmsnorm_plus1_1d_torch,
    )

    bsz, seq_len, _ = x.shape
    nqh, nkh, d, rdim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rotary_dim
    in_su = attn.get("in_su")
    qg = hrnax_linear_forward_torch(x, attn["q_proj"], su_f16=in_su).reshape(bsz, seq_len, nqh, 2 * d)
    q_raw = qg[..., :d]
    gate = qg[..., d:].float()
    k_raw = hrnax_linear_forward_torch(x, attn["k_proj"], su_f16=in_su).reshape(bsz, seq_len, nkh, d)
    v_raw = hrnax_linear_forward_torch(x, attn["v_proj"], su_f16=in_su).reshape(bsz, seq_len, nkh, d)

    q_normed = _rmsnorm_plus1_1d_torch(q_raw, attn["q_norm"].to(device=x.device), eps=cfg.rms_norm_eps)
    k_normed = _rmsnorm_plus1_1d_torch(k_raw, attn["k_norm"].to(device=x.device), eps=cfg.rms_norm_eps)
    if seq_len not in rope_cache:
        rope_cache[seq_len] = _make_rope_cos_sin_torch(seq_len, rdim, cfg.rope_theta, x.device)
    cos, sin = rope_cache[seq_len]
    q_rot = _apply_partial_neox_rope_torch(q_normed, cos, sin, rdim)
    k_rot = _apply_partial_neox_rope_torch(k_normed, cos, sin, rdim)

    qt, kt, vt = q_rot.transpose(1, 2), k_rot.transpose(1, 2), v_raw.transpose(1, 2)
    gqa = nqh // nkh
    if gqa > 1:
        kt = kt.repeat_interleave(gqa, dim=1)
        vt = vt.repeat_interleave(gqa, dim=1)

    attn_out = F.scaled_dot_product_attention(
        qt.to(torch.bfloat16),
        kt.to(torch.bfloat16),
        vt.to(torch.bfloat16),
        is_causal=True,
        scale=1.0 / math.sqrt(float(d)),
    )
    pre_o = (attn_out.transpose(1, 2).float() * torch.sigmoid(gate)).reshape(bsz, seq_len, nqh * d).to(x.dtype)
    if return_attn_pre_o:
        return pre_o
    return hrnax_linear_forward_torch(pre_o, attn["o_proj"]).to(x.dtype)


def _moe_quant_forward_torch(
    x: Any,
    moe: Dict[str, Any],
    q_gu: Any,
    q_dn: Any,
    cfg: Qwen4TextConfig,
    *,
    gu_n_mid_riser: Optional[int] = None,
    dn_n_mid_riser: Optional[int] = None,
) -> Any:
    """Exact runtime quantized MoE forward (`q_gu` interleaved `[gate_0, up_0, ...]`, FP16-clamped SwiGLU)."""
    import torch
    import torch.nn.functional as F
    from .qwen4_source import swiglu_clamped_f16_torch
    from .rotation import full_row_rotate_torch

    bsz, seq_len, hidden = x.shape
    n_tok = bsz * seq_len
    x_flat = x.reshape(n_tok, hidden)

    w_router = moe["router"].to(device=x.device, dtype=torch.float32)
    router_logits = F.linear(x_flat.float(), w_router)
    probs = F.softmax(router_logits, dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=cfg.num_experts_per_tok, dim=-1, largest=True, sorted=True)
    if cfg.norm_topk_prob:
        topk_w = topk_w / torch.clamp(topk_w.sum(dim=-1, keepdim=True), min=1e-12)

    flat_eids = topk_ids.reshape(-1)
    flat_w = topk_w.reshape(-1)
    tok_idx = torch.arange(n_tok, device=x.device).repeat_interleave(cfg.num_experts_per_tok)
    order = torch.argsort(flat_eids, stable=True)
    sorted_eids = flat_eids[order]
    sorted_tok = tok_idx[order]
    sorted_w = flat_w[order]
    counts_list = torch.bincount(sorted_eids, minlength=cfg.num_experts).tolist()

    gu_su = moe["gate_up"]["hrq_su"].to(device=x.device, dtype=torch.float16).float()
    gu_s = moe["gate_up"]["hrq_s"].to(device=x.device, dtype=torch.float16).float()
    dn_su = moe["down"]["hrq_su"].to(device=x.device, dtype=torch.float16).float()
    dn_s = moe["down"]["hrq_s"].to(device=x.device, dtype=torch.float16).float()

    x_rot_all = full_row_rotate_torch(x_flat.float() * gu_su.unsqueeze(0)).to(torch.float16).float()
    x_rot_sorted = x_rot_all[sorted_tok]
    out_flat = torch.zeros((n_tok, hidden), device=x.device, dtype=torch.float32)

    cursor = 0
    for e in range(cfg.num_experts):
        cnt = counts_list[e]
        if cnt == 0:
            continue
        end = cursor + cnt
        w_gu_e = (q_gu[e].float() + 0.5) if (gu_n_mid_riser is None or e < gu_n_mid_riser) else q_gu[e].float()
        w_dn_e = (q_dn[e].float() + 0.5) if (dn_n_mid_riser is None or e < dn_n_mid_riser) else q_dn[e].float()
        gu_out = F.linear(x_rot_sorted[cursor:end], w_gu_e) * gu_s[e]
        # Canonical interleaved layout: even rows = gate, odd rows = up.
        mid = swiglu_clamped_f16_torch(gu_out[:, 0::2], gu_out[:, 1::2])
        mid_rot = full_row_rotate_torch(mid * dn_su[e].unsqueeze(0)).to(torch.float16).float()
        dn_out = F.linear(mid_rot, w_dn_e) * dn_s[e]
        dn_out.mul_(sorted_w[cursor:end].unsqueeze(-1))
        out_flat.index_add_(0, sorted_tok[cursor:end], dn_out)
        cursor = end

    # Shared expert
    sh = moe["shared_expert"]
    sh_in_su = sh.get("in_su")
    s_gate = hrnax_linear_forward_torch(x_flat, sh["gate_proj"], su_f16=sh_in_su)
    s_up = hrnax_linear_forward_torch(x_flat, sh["up_proj"], su_f16=sh_in_su)
    s_mid = swiglu_clamped_f16_torch(s_gate, s_up).to(x.dtype)
    s_out = hrnax_linear_forward_torch(s_mid, sh["down_proj"]).float()
    w_seg = moe["shared_expert_gate"].to(device=x.device, dtype=torch.float32)
    s_scale = torch.sigmoid(F.linear(x_flat.float(), w_seg))
    out_flat.add_(s_out * s_scale)
    return out_flat.reshape(bsz, seq_len, hidden).to(x.dtype)


def _forward_quantized_layer_chunks_inplace(
    h_chunks: List[Any],
    layer_payload: Dict[str, Any],
    l_idx: int,
    gu_counts: Sequence[int],
    dn_counts: Sequence[int],
    cfg: Qwen4TextConfig,
    device: Any,
    ple_chunks: Optional[List[Any]] = None,
    batch_size: int = 8,
    t4_codec: str = "t4",
    t3_codec: Optional[str] = None,
) -> None:
    """Propagate CPU BF16 `h_chunks` in-place through one quantized `hrnax-v6` layer on `device`."""
    import torch
    from .qwen4_pack import split_n_mid_riser
    from .qwen4_source import hc_pre_block_torch, hc_writeback_torch, ple_forward_torch

    is_qsa = cfg.is_qsa(l_idx)
    rope_cache: Dict[int, Tuple[Any, Any]] = {}

    # Stage layer weights onto GPU once for the full chunk sweep.
    ahc = {k: v.to(device=device) for k, v in layer_payload["attn_hc"].items()}
    mhc = {k: v.to(device=device) for k, v in layer_payload["mlp_hc"].items()}
    ple_w = {k: v.to(device=device) for k, v in layer_payload["ple"].items()} if "ple" in layer_payload else None

    attn_gpu: Dict[str, Any] = {}
    for k, v in layer_payload["attn"].items():
        if isinstance(v, dict):
            attn_gpu[k] = {sk: (sv.to(device=device) if hasattr(sv, "to") else sv) for sk, sv in v.items()}
        elif hasattr(v, "to"):
            attn_gpu[k] = v.to(device=device)
        else:
            attn_gpu[k] = v

    moe_raw = layer_payload["moe"]
    moe_gpu: Dict[str, Any] = {
        "router": moe_raw["router"].to(device=device),
        "shared_expert_gate": moe_raw["shared_expert_gate"].to(device=device),
        "shared_expert": {
            k: (
                {sk: (sv.to(device=device) if hasattr(sv, "to") else sv) for sk, sv in v.items()}
                if isinstance(v, dict)
                else (v.to(device=device) if hasattr(v, "to") else v)
            )
            for k, v in moe_raw["shared_expert"].items()
        },
        "gate_up": {
            "hrq_s": moe_raw["gate_up"]["hrq_s"].to(device=device),
            "hrq_su": moe_raw["gate_up"]["hrq_su"].to(device=device),
        },
        "down": {
            "hrq_s": moe_raw["down"]["hrq_s"].to(device=device),
            "hrq_su": moe_raw["down"]["hrq_su"].to(device=device),
        },
    }
    q_gu = unpack_split_codes_torch(moe_raw["gate_up"], gu_counts, device=device, t4_codec=t4_codec, t3_codec=t3_codec)
    q_dn = unpack_split_codes_torch(moe_raw["down"], dn_counts, device=device, t4_codec=t4_codec, t3_codec=t3_codec)
    gu_n_mr = split_n_mid_riser(gu_counts, t4_codec=t4_codec, t3_codec=t3_codec)
    dn_n_mr = split_n_mid_riser(dn_counts, t4_codec=t4_codec, t3_codec=t3_codec)

    with torch.no_grad():
        for c_idx, h_chunk in enumerate(h_chunks):
            n_seq = int(h_chunk.shape[0])
            ple_c = None if ple_chunks is None else ple_chunks[c_idx]
            for i0 in range(0, n_seq, batch_size):
                i1 = min(i0 + batch_size, n_seq)
                hb = h_chunk[i0:i1].to(device=device)
                if ple_w is not None and ple_c is not None:
                    hb = ple_forward_torch(
                        hb,
                        ple_c[i0:i1].to(device=device),
                        ple_w["key_proj"],
                        ple_w["value_proj"],
                        ple_w["norm_key"],
                        ple_w["norm_query"],
                        ple_w["norm_conv"],
                        ple_w["conv1d"],
                        hc_count=cfg.hc_count,
                        conv_k=cfg.ple_conv_kernel_size,
                        conv_dilation=cfg.ple_conv_dilation,
                        eps=cfg.rms_norm_eps,
                    )
                x_attn, inj_attn = hc_pre_block_torch(
                    hb, ahc["hc_norm"], ahc["mix_down"], ahc["mix_up"], ahc["inject"], cfg.hc_count, cfg.rms_norm_eps
                )
                if is_qsa:
                    a_out = _qsa_quant_forward_torch(x_attn, attn_gpu, cfg, rope_cache)
                else:
                    a_out = _deltanet_quant_forward_torch(x_attn, attn_gpu, cfg)
                hb = hc_writeback_torch(hb, a_out, inj_attn, cfg.hc_count)

                x_mlp, inj_mlp = hc_pre_block_torch(
                    hb, mhc["hc_norm"], mhc["mix_down"], mhc["mix_up"], mhc["inject"], cfg.hc_count, cfg.rms_norm_eps
                )
                m_out = _moe_quant_forward_torch(
                    x_mlp,
                    moe_gpu,
                    q_gu,
                    q_dn,
                    cfg,
                    gu_n_mid_riser=gu_n_mr,
                    dn_n_mid_riser=dn_n_mr,
                )
                hb = hc_writeback_torch(hb, m_out, inj_mlp, cfg.hc_count)
                h_chunk[i0:i1].copy_(hb.to(h_chunk.device))

    del q_gu, q_dn, moe_gpu, attn_gpu, ahc, mhc, ple_w


def _load_pack_layer_for_eval(reader: Any, l_idx: int) -> Tuple[Dict[str, Any], Sequence[int], Sequence[int]]:
    """Read one quantized layer from `HrnaxV6PackReader` into the checkpoint payload schema."""
    import torch

    cfg = reader.config
    qcfg = reader.quantization_config
    lm = "model.language_model"
    p = f"{lm}.layers.{l_idx}"

    def _r(name: str, dt: Optional[Any] = None) -> Any:
        return reader.read_torch(name, device="cpu", dtype=dt)

    def _load_lin(base: str, tier: str, own_su: bool) -> Dict[str, Any]:
        if tier == "bf16":
            return {"weight": _r(f"{base}.weight", torch.bfloat16)}
        d: Dict[str, Any] = {
            "hrq_w": _r(f"{base}.hrq_w"),
            "hrq_s": _r(f"{base}.hrq_s", torch.float16),
            "tier": tier,
        }
        if own_su:
            d["hrq_su"] = _r(f"{base}.hrq_su", torch.float16)
        return d

    def _load_split(base: str, counts: Sequence[int]) -> Dict[str, Any]:
        from .qwen4_pack import unpack_tier_counts_5

        t3_codec = qcfg.get("t3_codec")
        n8, n6, n5, n4, n3 = unpack_tier_counts_5(counts, t3_codec=t3_codec)
        d: Dict[str, Any] = {
            "hrq_s": _r(f"{base}.hrq_s", torch.float16),
            "hrq_su": _r(f"{base}.hrq_su", torch.float16),
        }
        if n8 > 0:
            d["hrq_w_t8"] = _r(f"{base}.hrq_w_t8")
        if n6 > 0:
            d["hrq_w_t6_hi"] = _r(f"{base}.hrq_w_t6_hi")
            d["hrq_w_t6_lo"] = _r(f"{base}.hrq_w_t6_lo")
        if n5 > 0:
            d["hrq_w_t5_hi"] = _r(f"{base}.hrq_w_t5_hi")
            d["hrq_w_t5_lo"] = _r(f"{base}.hrq_w_t5_lo")
        if n4 > 0:
            d["hrq_w_t4"] = _r(f"{base}.hrq_w_t4")
        if n3 > 0:
            d["hrq_w_t3"] = _r(f"{base}.hrq_w_t3")
        return d

    ld: Dict[str, Any] = {}
    for key_hc, hc_name in (("attn_hc", "attn_hyper_connection"), ("mlp_hc", "mlp_hyper_connection")):
        hp = f"{p}.{hc_name}"
        ld[key_hc] = {
            "hc_norm": _r(f"{hp}.hc_norm.weight", torch.bfloat16),
            "mix_down": _r(f"{hp}.input_mix_weight_down.weight", torch.bfloat16),
            "mix_up": _r(f"{hp}.input_mix_weight_up.weight", torch.bfloat16),
            "inject": _r(f"{hp}.block_inject_weight.weight", torch.bfloat16),
        }

    if cfg.ple_layer_idx == l_idx:
        pp = f"{p}.ple"
        ld["ple"] = {
            "key_proj": _r(f"{pp}.key_proj.weight", torch.bfloat16),
            "value_proj": _r(f"{pp}.value_proj.weight", torch.bfloat16),
            "conv1d": _r(f"{pp}.conv1d.weight", torch.bfloat16),
            "norm_query": _r(f"{pp}.norm_query.weight", torch.bfloat16),
            "norm_key": _r(f"{pp}.norm_key.weight", torch.bfloat16),
            "norm_conv": _r(f"{pp}.norm_conv.weight", torch.bfloat16),
        }

    at = str(qcfg["attn_tiers"][l_idx])
    if cfg.is_qsa(l_idx):
        sa = f"{p}.self_attn"
        attn: Dict[str, Any] = {
            "q_proj": _load_lin(f"{sa}.q_proj", at, own_su=False),
            "k_proj": _load_lin(f"{sa}.k_proj", at, own_su=False),
            "v_proj": _load_lin(f"{sa}.v_proj", at, own_su=False),
            "o_proj": _load_lin(f"{sa}.o_proj", at, own_su=True),
            "q_norm": _r(f"{sa}.q_norm.weight", torch.bfloat16),
            "k_norm": _r(f"{sa}.k_norm.weight", torch.bfloat16),
            "indexer_qk_proj": _r(f"{sa}.indexer.index_qk_proj.weight", torch.bfloat16),
            "indexer_q_norm": _r(f"{sa}.indexer.q_layernorm.weight", torch.bfloat16),
            "indexer_k_norm": _r(f"{sa}.indexer.k_layernorm.weight", torch.bfloat16),
        }
        if at != "bf16":
            attn["in_su"] = _r(f"{sa}.in.hrq_su", torch.float16)
    else:
        la = f"{p}.linear_attn"
        attn = {
            "in_proj_qkv": _load_lin(f"{la}.in_proj_qkv", at, own_su=False),
            "in_proj_z": _load_lin(f"{la}.in_proj_z", at, own_su=False),
            "out_proj": _load_lin(f"{la}.out_proj", at, own_su=True),
            "in_proj_a": _r(f"{la}.in_proj_a.weight", torch.bfloat16),
            "in_proj_b": _r(f"{la}.in_proj_b.weight", torch.bfloat16),
            "conv1d": _r(f"{la}.conv1d.weight", torch.bfloat16),
            "A_log": _r(f"{la}.A_log", torch.float32),
            "dt_bias": _r(f"{la}.dt_bias", torch.bfloat16),
            "norm": _r(f"{la}.norm.weight", torch.bfloat16),
        }
        if at != "bf16":
            attn["in_su"] = _r(f"{la}.in.hrq_su", torch.float16)
    ld["attn"] = attn

    mlp = f"{p}.mlp"
    sh_tier = str(qcfg.get("shared_expert_tier", "t8"))
    se = f"{mlp}.shared_expert"
    sh_d: Dict[str, Any] = {
        "gate_proj": _load_lin(f"{se}.gate_proj", sh_tier, own_su=False),
        "up_proj": _load_lin(f"{se}.up_proj", sh_tier, own_su=False),
        "down_proj": _load_lin(f"{se}.down_proj", sh_tier, own_su=True),
    }
    if sh_tier != "bf16":
        sh_d["in_su"] = _r(f"{se}.in.hrq_su", torch.float16)

    sym_c = qcfg.get("expert_tier_counts")
    gu_c = (qcfg.get("expert_gu_tier_counts") or sym_c)[l_idx]
    dn_c = (qcfg.get("expert_dn_tier_counts") or sym_c)[l_idx]
    exp = f"{mlp}.experts"
    ld["moe"] = {
        "router": _r(f"{mlp}.gate.weight", torch.bfloat16),
        "shared_expert_gate": _r(f"{mlp}.shared_expert_gate.weight", torch.bfloat16),
        "shared_expert": sh_d,
        "gate_up": _load_split(f"{exp}.gate_up", gu_c),
        "down": _load_split(f"{exp}.down", dn_c),
    }
    return ld, gu_c, dn_c


def eval_hrnax_v6_pack_streaming_torch(
    pack_dir: Path | str,
    token_ids: Any,
    ple_embed: Optional[Any],
    teacher_cache: Dict[str, Any],
    *,
    device: str = "cuda",
    batch_size: int = 8,
    logit_batch_size: int = 4,
    return_check_logits_seqs: int = 0,
    return_per_token: bool = False,
    score_mask: Optional[Any] = None,
    return_causal_per_seq: bool = False,
) -> Dict[str, Any]:
    """Stream an exported `hrnax-v6` pack 1 layer at a time (`< 4 GiB` VRAM) to evaluate blind KL & Top-1."""
    import torch
    import torch.nn.functional as F
    from .quant import dequant_hrnax_torch, unpack_i4_le_torch
    from .qwen4_pack import HrnaxV6PackReader
    from .qwen4_source import hc_pre_block_torch
    from .rotation import full_row_rotate_torch

    reader = HrnaxV6PackReader(pack_dir)
    cfg = reader.config
    qcfg = reader.quantization_config
    dev = torch.device(device)
    lm = "model.language_model"

    n_seq, seq_len = int(token_ids.shape[0]), int(token_ids.shape[1])
    # 1. Embed into CPU BF16 H [N_seq, T, hc_width].
    if bool(qcfg.get("int8_embed", False)):
        w_i8 = reader.read_torch(f"{lm}.embed_tokens.weight_i8", device="cpu")
        s_f16 = reader.read_torch(f"{lm}.embed_tokens.scales_f16", device="cpu", dtype=torch.float16)
        ids_cpu = token_ids.to(device="cpu", dtype=torch.long)
        emb = dequant_hrnax_torch(w_i8[ids_cpu], s_f16[ids_cpu], bits=8, block_size=128, dtype=torch.float32).to(
            torch.bfloat16
        )
        del w_i8, s_f16
    else:
        w_emb = reader.read_torch(f"{lm}.embed_tokens.weight", device="cpu", dtype=torch.bfloat16)
        emb = F.embedding(token_ids.to(device="cpu", dtype=torch.long), w_emb)
        del w_emb
    h_chunks = [emb.repeat(1, 1, cfg.hc_count).contiguous()]
    del emb
    ple_chunks = None if ple_embed is None else [ple_embed]

    # 2. Stream layers 0..L-1 one at a time.
    t4_codec = str(qcfg.get("t4_codec", "t4"))
    t3_codec = qcfg.get("t3_codec")
    for l_idx in range(cfg.num_hidden_layers):
        ld, gu_c, dn_c = _load_pack_layer_for_eval(reader, l_idx)
        _forward_quantized_layer_chunks_inplace(
            h_chunks,
            ld,
            l_idx,
            gu_c,
            dn_c,
            cfg,
            device=dev,
            ple_chunks=ple_chunks if cfg.ple_layer_idx == l_idx else None,
            batch_size=batch_size,
            t4_codec=t4_codec,
            t3_codec=t3_codec,
        )
        del ld
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Final mixer -> x_final [N_seq, T, H].
    fhc_p = f"{lm}.hyper_connection_mixer"
    fhc_norm = reader.read_torch(f"{fhc_p}.hc_norm.weight", device=device, dtype=torch.bfloat16)
    fhc_dn = reader.read_torch(f"{fhc_p}.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16)
    fhc_up = reader.read_torch(f"{fhc_p}.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16)
    h_all = h_chunks[0]
    x_final = torch.empty((n_seq, seq_len, cfg.hidden_size), device="cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        for i0 in range(0, n_seq, batch_size):
            i1 = min(i0 + batch_size, n_seq)
            xf, _ = hc_pre_block_torch(
                h_all[i0:i1].to(dev), fhc_norm, fhc_dn, fhc_up, None, cfg.hc_count, cfg.rms_norm_eps
            )
            x_final[i0:i1].copy_(xf.to("cpu"))
    del h_all, h_chunks, fhc_norm, fhc_dn, fhc_up

    # 4. Unembed head + exact FP64 top-64 KL & full-vocab Top-1.
    head_tier = str(qcfg.get("head_tier", "t8"))
    head_su = reader.read_torch("lm_head.hrq_su", device=device, dtype=torch.float16).float()
    if head_tier == "zipf_t8_t4":
        w8 = reader.read_torch("lm_head.hrq_w_t8", device=device, dtype=torch.int8)
        s8 = reader.read_torch("lm_head.hrq_s_t8", device=device, dtype=torch.float16).float()
        w4 = reader.read_torch("lm_head.hrq_w_t4", device=device)
        s4 = reader.read_torch("lm_head.hrq_s_t4", device=device, dtype=torch.float16).float()
        perm = reader.read_torch("lm_head.hrq_vocab_perm", device=device).to(torch.long)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.shape[0], device=dev, dtype=torch.long)
        q4_unpacked = unpack_i4_le_torch(w4)
        del w4
    else:
        w_head = reader.read_torch("lm_head.hrq_w", device=device, dtype=torch.int8)
        s_head = reader.read_torch("lm_head.hrq_s", device=device, dtype=torch.float16).float()

    t_idx_all = teacher_cache["top64_idx"]
    t_lp_all = teacher_cache["top64_logp"]
    t_arg_all = teacher_cache["argmax"]

    use_causal_masked = (score_mask is not None) or bool(return_causal_per_seq)
    if score_mask is not None and (int(score_mask.shape[0]) != n_seq or int(score_mask.shape[1]) != seq_len):
        raise ValueError(f"score_mask shape {tuple(score_mask.shape)} != {(n_seq, seq_len)}")

    kl_sum = 0.0
    kl_chunks: List[Any] = []
    hit_chunks: List[Any] = []
    per_seq_kl: List[float] = []
    per_seq_top1: List[float] = []
    seq_kls_causal: List[List[float]] = []
    seq_top1_causal: List[List[bool]] = []
    seq_snll_causal: List[List[float]] = []
    top1_hits = 0
    total_toks = 0
    ce_sum = 0.0
    ce_toks = 0
    cursor = 0
    check_logits_parts: List[Any] = []

    if use_causal_masked and seq_len > 1:
        t_idx_3d = t_idx_all.view(n_seq, seq_len, -1)
        t_lp_3d = t_lp_all.view(n_seq, seq_len, -1)
        t_arg_2d = t_arg_all.view(n_seq, seq_len)

    with torch.no_grad():
        for i0 in range(0, n_seq, logit_batch_size):
            i1 = min(i0 + logit_batch_size, n_seq)
            bi = i1 - i0
            xb = x_final[i0:i1].to(dev).float()
            x_rot = full_row_rotate_torch(xb * head_su).to(torch.float16).float()
            if head_tier == "zipf_t8_t4":
                l8 = F.linear(x_rot, w8.float() + 0.5) * s8
                l4 = F.linear(x_rot, q4_unpacked.float() + 0.5) * s4
                logits_3d = torch.cat([l8, l4], dim=-1).index_select(-1, inv_perm)
            else:
                logits_3d = F.linear(x_rot, w_head.float() + 0.5) * s_head

            if return_check_logits_seqs > 0 and i0 < return_check_logits_seqs:
                take = min(i1, return_check_logits_seqs) - i0
                check_logits_parts.append(logits_3d[:take].to("cpu").clone())

            if use_causal_masked and seq_len > 1:
                logits_c = logits_3d[:, :-1, :]
                tgt_c = token_ids[i0:i1, 1:].to(device=dev, dtype=torch.long)
                lse_c = torch.logsumexp(logits_c.to(torch.float64), dim=-1, keepdim=True)
                snll_c = lse_c.squeeze(-1) - logits_c.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1).to(torch.float64)

                ti_c = t_idx_3d[i0:i1, :-1, :].to(device=dev, dtype=torch.long)
                tlp_c = t_lp_3d[i0:i1, :-1, :].to(device=dev, dtype=torch.float64)
                ta_c = t_arg_2d[i0:i1, :-1].to(device=dev, dtype=torch.long)

                hits_c = logits_c.argmax(dim=-1) == ta_c
                s_lp_c = logits_c.gather(-1, ti_c).to(torch.float64) - lse_c
                pt_c = torch.exp(tlp_c)
                kl_c = torch.clamp((pt_c * (tlp_c - s_lp_c)).sum(dim=-1), min=0.0)

                if return_causal_per_seq:
                    seq_kls_causal.extend(kl_c.to(device="cpu", dtype=torch.float32).tolist())
                    seq_top1_causal.extend(hits_c.to(device="cpu").tolist())
                    seq_snll_causal.extend(snll_c.to(device="cpu", dtype=torch.float32).tolist())

                if score_mask is not None:
                    cmask = score_mask[i0:i1, 1:].to(device=dev, dtype=torch.bool)
                    active_kl = kl_c[cmask]
                    active_hits = hits_c[cmask]
                    active_snll = snll_c[cmask]
                    n_act = int(cmask.sum().item())
                    kl_sum += float(active_kl.sum().item())
                    top1_hits += int(active_hits.sum().item())
                    ce_sum += float(active_snll.sum().item())
                    ce_toks += n_act
                    total_toks += n_act
                    if n_act > 0:
                        kl_chunks.append(active_kl.to(device="cpu", dtype=torch.float32))
                        if return_per_token:
                            hit_chunks.append(active_hits.to(device="cpu"))
                    for r_i in range(bi):
                        rm = cmask[r_i]
                        if bool(rm.any().item()):
                            per_seq_kl.append(float(kl_c[r_i][rm].mean().item()))
                            per_seq_top1.append(float(hits_c[r_i][rm].float().mean().item()))
                        else:
                            per_seq_kl.append(0.0)
                            per_seq_top1.append(0.0)
                else:
                    n_act = int(kl_c.numel())
                    kl_sum += float(kl_c.sum().item())
                    top1_hits += int(hits_c.sum().item())
                    ce_sum += float(snll_c.sum().item())
                    ce_toks += n_act
                    total_toks += n_act
                    kl_chunks.append(kl_c.reshape(-1).to(device="cpu", dtype=torch.float32))
                    if return_per_token:
                        hit_chunks.append(hits_c.reshape(-1).to(device="cpu"))
                    per_seq_kl.extend(kl_c.mean(dim=-1).tolist())
                    per_seq_top1.extend(hits_c.float().mean(dim=-1).tolist())
                del logits_3d, logits_c
                continue

            if seq_len > 1:
                tgt = token_ids[i0:i1, 1:].to(device=dev, dtype=torch.long).reshape(-1)
                ce_sum += float(
                    F.cross_entropy(logits_3d[:, :-1, :].reshape(-1, cfg.vocab_size), tgt, reduction="sum").item()
                )
                ce_toks += int(tgt.numel())

            logits = logits_3d.reshape(-1, cfg.vocab_size)
            cnt = int(logits.shape[0])
            t_idx = t_idx_all[cursor : cursor + cnt].to(device=dev, dtype=torch.long)
            t_lp = t_lp_all[cursor : cursor + cnt].to(device=dev, dtype=torch.float64)
            t_arg = t_arg_all[cursor : cursor + cnt].to(device=dev, dtype=torch.long)

            hits_vec = logits.argmax(dim=-1) == t_arg
            top1_hits += int(hits_vec.sum().item())
            s_lse = torch.logsumexp(logits.to(torch.float64), dim=-1, keepdim=True)
            s_lp = logits.gather(-1, t_idx).to(torch.float64) - s_lse
            pt = torch.exp(t_lp)
            kl_row = torch.clamp((pt * (t_lp - s_lp)).sum(dim=-1), min=0.0)
            kl_sum += float(kl_row.sum().item())
            kl_chunks.append(kl_row.to(device="cpu", dtype=torch.float32))
            if return_per_token:
                hit_chunks.append(hits_vec.to(device="cpu"))
            per_seq_kl.extend(kl_row.view(bi, seq_len).mean(dim=-1).tolist())
            per_seq_top1.extend(hits_vec.view(bi, seq_len).float().mean(dim=-1).tolist())
            total_toks += cnt
            cursor += cnt
            del logits, logits_3d

    if score_mask is not None and total_toks == 0:
        raise ValueError("Zero scored tokens under score_mask in eval_hrnax_v6_pack_streaming_torch")

    all_kl = torch.cat(kl_chunks, dim=0) if kl_chunks else torch.zeros(1)
    out: Dict[str, Any] = {
        "kl": kl_sum / max(1, total_toks),
        "med_kl": float(all_kl.median().item()),
        "p95_kl": float(all_kl.quantile(0.95).item()),
        "top1": float(top1_hits) / max(1, total_toks),
        "tokens": total_toks,
        "per_seq_kl": per_seq_kl,
        "per_seq_top1": per_seq_top1,
    }
    if ce_toks > 0:
        ce_val = ce_sum / ce_toks
        out["ce"] = ce_val
        out["ppl"] = math.exp(min(ce_val, 20.0))
    if return_check_logits_seqs > 0 and check_logits_parts:
        out["check_logits"] = torch.cat(check_logits_parts, dim=0)
    if return_per_token:
        out["per_tok_kl"] = all_kl
        out["per_tok_hit"] = torch.cat(hit_chunks, dim=0) if hit_chunks else torch.zeros(0, dtype=torch.bool)
    if return_causal_per_seq:
        out["seq_kls"] = seq_kls_causal
        out["seq_top1_matches"] = seq_top1_causal
        out["seq_student_nlls"] = seq_snll_causal
    return out


# ---------------------------------------------------------------------------
# Complete GPU Sequential L0 -> L39 2-Stage PTQ Cook Runner (`run_qwen4_ptq_gpu`)
# ---------------------------------------------------------------------------


def _load_ple_splits_for_corpora(
    ple_cache_dir: Path | str,
    expected_splits: Dict[str, int],
    seq_len: int,
    *,
    prefer_bf16: bool = True,
) -> Dict[str, Any]:
    """Load split-indexed PLE tensors using `ple_splits.json` when present (validating exact offsets & counts)."""
    from .qwen4_decomp import _load_ple_gathered_torch

    p = Path(ple_cache_dir)
    if p.is_file():
        ple_path = p
        splits_path = p.parent / "ple_splits.json"
    else:
        if prefer_bf16 and (p / "ple_bf16.safetensors").is_file():
            ple_path = p / "ple_bf16.safetensors"
        else:
            ple_path = p / "ple_q8.safetensors"
        splits_path = p / "ple_splits.json"
    if not ple_path.is_file():
        raise FileNotFoundError(f"missing PLE cache: {ple_path}")
    print(f"[ple_cache] loading {ple_path.name} from {ple_path}", flush=True)
    ple_flat, ple_lens = _load_ple_gathered_torch(ple_path)
    ple_dim = int(ple_flat.shape[-1])

    out: Dict[str, Any] = {}
    if splits_path.is_file():
        meta = json.loads(splits_path.read_text(encoding="utf-8"))
        if int(meta.get("seq_len", seq_len)) != int(seq_len):
            raise ValueError(f"{splits_path} seq_len={meta.get('seq_len')} != expected {seq_len}")
        by_name = {str(sp["name"]): sp for sp in (meta.get("splits") or [])}
        for name, exp_cnt in expected_splits.items():
            if exp_cnt <= 0:
                continue
            if name not in by_name:
                raise ValueError(f"{splits_path} missing required split {name!r}")
            sp = by_name[name]
            off = int(sp["offset"])
            cnt = int(sp["count"])
            if cnt != int(exp_cnt):
                raise ValueError(f"{splits_path} split {name!r} count={cnt} != expected {exp_cnt}")
            if off < 0 or off + cnt > len(ple_lens):
                raise ValueError(f"{splits_path} split {name!r} [{off}:{off + cnt}] exceeds ple_lens={len(ple_lens)}")
            out[name] = ple_flat[off * seq_len : (off + cnt) * seq_len].reshape(cnt, seq_len, ple_dim).contiguous()
        return out

    # Legacy fallback when ple_splits.json is absent: [calib, (val?,) sealed].
    cursor = 0
    for name, exp_cnt in expected_splits.items():
        if exp_cnt <= 0:
            continue
        if cursor + exp_cnt > len(ple_lens):
            raise ValueError(f"{ple_path.name} has {len(ple_lens)} seqs < needed {cursor + exp_cnt} for {name!r}")
        out[name] = ple_flat[cursor * seq_len : (cursor + exp_cnt) * seq_len].reshape(exp_cnt, seq_len, ple_dim).contiguous()
        cursor += exp_cnt
    return out


def _load_ple_q8_for_corpora(
    ple_cache_dir: Path | str,
    n_calib: int,
    n_sealed: int,
    seq_len: int,
    *,
    prefer_bf16: bool = True,
) -> Tuple[Any, Optional[Any]]:
    """Load pre-gathered Layer-1 PLE outputs (`ple_bf16.safetensors` preferred, else `ple_q8.safetensors`)."""
    expected: Dict[str, int] = {"calib": n_calib}
    if n_sealed > 0:
        expected["sealed"] = n_sealed
    splits = _load_ple_splits_for_corpora(ple_cache_dir, expected, seq_len, prefer_bf16=prefer_bf16)
    return splits["calib"], splits.get("sealed")


def _load_jsonl_ids_and_mask(path: Path | str) -> Tuple[List[List[int]], Optional[List[List[bool]]], List[Dict[str, Any]]]:
    """Load JSONL records, preserving optional `score_mask` when present on all rows."""
    records: List[Dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    ids = [[int(t) for t in r["input_ids"]] for r in records]
    has_masks = bool(records) and all("score_mask" in r for r in records)
    masks = [[bool(b) for b in r["score_mask"]] for r in records] if has_masks else None
    return ids, masks, records


def run_qwen4_ptq_gpu(
    model_dir: Path | str,
    calib_jsonl: Path | str,
    ple_cache_dir: Path | str,
    ckpt_dir: Path | str,
    out_pack_dir: Path | str,
    *,
    sku: str = "q1-128g",
    gate_g1_locks_json: Optional[Path | str] = None,
    calib_scan_json: Optional[Path | str] = None,
    calib_hdiag_pt: Optional[Path | str] = None,
    sealed_jsonl: Optional[Path | str] = None,
    sealed_teacher_pt: Optional[Path | str] = None,
    report_out: Optional[Path | str] = None,
    moe_cap_gib: Optional[float] = None,
    deltanet_tier_override: Optional[str] = None,
    shared_expert_tier_override: Optional[str] = None,
    allow_t5_override: Optional[bool] = None,
    gha_iters_t4: int = 12,
    cd_iters_t4: int = 2,
    cd_iters_hi: int = 1,
    macro_seqs: int = 128,
    batch_size: int = 8,
    logit_batch_size: int = 4,
    expert_batch_gu: int = 16,
    expert_batch_dn: int = 32,
    head_chunk_rows: int = 16_384,
    resume: bool = True,
    device: str = "cuda",
    t4_codec: str = "t4",
    t3_codec: Optional[str] = None,
    dl1_lookahead: int = 6,
    dl1_passes: int = 2,
    dl1_cd_iters: int = 2,
    asymmetric_gu_dn_override: Optional[bool] = None,
    normalize_layers: bool = False,
    early_floor_layers_override: Optional[Sequence[int]] = None,
    dn_gu_kl_ratio_override: Optional[float] = None,
    tier_mse_proxies_override: Optional[Dict[str, float]] = None,
    protocol_provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Stream-cook a complete Qwen4-35B-A3B `hrnax-v6` pack (`L0 -> L39`, 1 BF16 layer on GPU at a time).

    Peak VRAM stays `~15-25 GiB` (safe on both 80 GB A100/H100 and 96 GB G4), saving atomic per-layer
    checkpoints `layer_{l:02d}.pt` so cooks are 100% crash-resumable.
    """
    import torch
    import torch.nn.functional as F
    from .quant import dequant_hrnax_torch, optimize_gha_signs_batch_torch, pack_i4_le_torch
    from .qwen4_decomp import atomic_write_json, compute_equilibration_su_torch
    from .qwen4_pack import export_qwen4_hrnax_v6_pack, split_n_mid_riser, unpack_tier_counts_5, verify_qwen4_v6_pack_integrity
    from .qwen4_ple_gather import load_token_sequences_jsonl
    from .qwen4_source import (
        StreamingQwen4Source,
        hc_pre_block_torch,
        hc_writeback_torch,
        ple_forward_torch,
        swiglu_clamped_f16_torch,
    )
    from .rotation import full_row_inv_rotate_torch, full_row_rotate_torch

    t_start = time.monotonic()
    dev = torch.device(device)
    t4_codec = str(t4_codec)
    t3_codec = None if t3_codec is None else str(t3_codec)
    is_dl1_t4 = t4_codec != "t4"
    if is_dl1_t4 or t3_codec is not None:
        from .direct_l1_trellis import DL1_BLOCK_WEIGHTS, get_dl1_spec, quantize_dl1_stream_ldlq_batch_torch

        if is_dl1_t4:
            get_dl1_spec(t4_codec)
        if t3_codec is not None:
            get_dl1_spec(t3_codec)
    ckpt_root = Path(ckpt_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_root = Path(out_pack_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        dt = time.monotonic() - t_start
        vram = torch.cuda.memory_allocated() / (1024**3) if (dev.type == "cuda" and torch.cuda.is_available()) else 0.0
        print(f"[qwen4_ptq {sku} {dt:6.1f}s | vram={vram:5.2f}GiB] {msg}", flush=True)

    # 1. Load source metadata, corpora, PLE Q8 cache, Gate G1 locks, and calib scan.
    src = StreamingQwen4Source(model_dir)
    cfg = src.config
    n_layers = cfg.num_hidden_layers
    n_experts = cfg.num_experts
    hidden = cfg.hidden_size
    inter = cfg.moe_intermediate_size

    calib_seqs = load_token_sequences_jsonl(calib_jsonl)
    n_calib = len(calib_seqs)
    seq_len = len(calib_seqs[0])
    if any(len(s) != seq_len for s in calib_seqs):
        raise ValueError("PTQ runner requires fixed-length sequences")
    calib_ids = torch.tensor(calib_seqs, dtype=torch.long)
    total_calib_toks = n_calib * seq_len

    if sealed_jsonl and Path(sealed_jsonl).is_file():
        sealed_seqs, sealed_masks, _ = _load_jsonl_ids_and_mask(sealed_jsonl)
    else:
        sealed_seqs, sealed_masks = [], None
    n_sealed = len(sealed_seqs)
    sealed_ids = torch.tensor(sealed_seqs, dtype=torch.long) if n_sealed > 0 else None
    sealed_score_mask = torch.tensor(sealed_masks, dtype=torch.bool) if (n_sealed > 0 and sealed_masks is not None) else None

    ple_calib_q8, ple_sealed_q8 = _load_ple_q8_for_corpora(ple_cache_dir, n_calib, n_sealed, seq_len)

    g1_locks = None
    if gate_g1_locks_json is not None and Path(gate_g1_locks_json).is_file():
        g1_locks = json.loads(Path(gate_g1_locks_json).read_text(encoding="utf-8"))

    scan_obj = None
    if calib_scan_json is not None and Path(calib_scan_json).is_file():
        scan_obj = json.loads(Path(calib_scan_json).read_text(encoding="utf-8"))

    hdiag_cache = None
    if calib_hdiag_pt is not None and Path(calib_hdiag_pt).is_file():
        hdiag_cache = torch.load(calib_hdiag_pt, map_location="cpu", weights_only=True)

    # Token counts for Zipf head (always from disjoint calib_512).
    tok_counter: Counter[int] = Counter()
    for s in calib_seqs:
        tok_counter.update(s)
    if scan_obj and isinstance(scan_obj.get("token_counts_top32k"), dict):
        for k_s, v_c in scan_obj["token_counts_top32k"].items():
            tok_counter[int(k_s)] = max(tok_counter[int(k_s)], int(v_c))
    token_counts = dict(tok_counter)

    # 2. Resolve SKU policy & exact MCKP allocation plan (resumable via ckpt_dir/ptq_plan.json).
    plan_path = ckpt_root / "ptq_plan.json"
    if resume and plan_path.is_file():
        ptq_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        policy = ptq_plan["policy"]
        _log(f"RESUMED ptq_plan from {plan_path} ({ptq_plan['avg_bpw']:.3f} bpw, {ptq_plan['total_moe_gib']:.3f} GiB MoE)")
    else:
        policy = resolve_qwen4_sku_policy(
            sku,
            cfg,
            gate_g1_locks=g1_locks,
            moe_cap_gib=moe_cap_gib,
            deltanet_tier_override=deltanet_tier_override,
            shared_expert_tier_override=shared_expert_tier_override,
            allow_t5_override=allow_t5_override,
            t4_codec=t4_codec,
            t3_codec=t3_codec,
            asymmetric_gu_dn_override=asymmetric_gu_dn_override,
            normalize_layers=normalize_layers,
            dn_gu_kl_ratio_override=dn_gu_kl_ratio_override,
            early_floor_layers_override=early_floor_layers_override,
            tier_mse_proxies_override=tier_mse_proxies_override,
        )
        ptq_plan = plan_qwen4_ptq_allocation(
            cfg,
            policy,
            sens_gu=None if scan_obj is None else scan_obj.get("sens_gu"),
            sens_dn=None if scan_obj is None else scan_obj.get("sens_dn"),
            hit_counts=None if scan_obj is None else scan_obj.get("hit_counts"),
            t4_codec=t4_codec,
            t3_codec=t3_codec,
            protocol_provenance=protocol_provenance,
        )
        atomic_write_json(plan_path, ptq_plan)
        _log(
            f"LOCKED plan sku={policy['sku']} eq={policy['eq_mode']}({policy['eq_alpha']}) "
            f"deltanet={policy['deltanet_tier']} qsa={policy['qsa_tier']} head={policy['head_tier']} "
            f"int8_embed={policy['int8_embed']} moe={ptq_plan['total_moe_gib']:.3f}GiB ({ptq_plan['avg_bpw']:.3f}bpw)"
        )

    eq_mode = str(policy["eq_mode"])
    eq_alpha = float(policy["eq_alpha"])
    qcfg = ptq_plan["quantization_config"]
    eff_t3_codec = qcfg.get("t3_codec")
    is_dl1_t3 = eff_t3_codec is not None
    cd_map = {"t3": int(dl1_cd_iters), "t4": int(cd_iters_t4), "t5": int(cd_iters_hi), "t6": int(cd_iters_hi), "t8": int(cd_iters_hi)}

    # 3. Quantize/load input embeddings -> initialize quantized CPU macro-chunk residual stream `H_calib`!
    embed_ckpt_path = ckpt_root / "embed_ckpt.pt"
    if resume and embed_ckpt_path.is_file():
        embed_entry = torch.load(embed_ckpt_path, map_location="cpu", weights_only=True)
        _log(f"RESUMED embed checkpoint from {embed_ckpt_path}")
    else:
        w_emb_bf16 = src.read_tensor_torch("embed_tokens.weight", device="cpu", dtype=torch.bfloat16)
        if bool(policy["int8_embed"]):
            w_emb_np = w_emb_bf16.float().numpy()
            q_i8, sc_f16 = quantize_embed_int8_np(w_emb_np, block_size=128)
            embed_entry = {
                "int8": True,
                "weight_i8": torch.from_numpy(q_i8.copy()),
                "scales_f16": torch.from_numpy(sc_f16.copy()),
            }
            del w_emb_np
        else:
            embed_entry = {"int8": False, "weight": w_emb_bf16}
        del w_emb_bf16
        save_layer_checkpoint_atomic(embed_ckpt_path, embed_entry)
        _log(f"SAVED embed checkpoint (int8_embed={policy['int8_embed']})")

    # Build CPU BF16 macro-chunks of H_calib [<=128, seq_len, hc_width] (<= 1.0 GiB each).
    macro = max(1, min(int(macro_seqs), n_calib))
    h_chunks: List[Any] = []
    ple_calib_chunks: List[Any] = []
    for c0 in range(0, n_calib, macro):
        c1 = min(c0 + macro, n_calib)
        ids_c = calib_ids[c0:c1]
        if bool(policy["int8_embed"]):
            emb_c = dequant_hrnax_torch(
                embed_entry["weight_i8"][ids_c],
                embed_entry["scales_f16"][ids_c],
                bits=8,
                block_size=128,
                dtype=torch.float32,
            ).to(torch.bfloat16)
        else:
            emb_c = F.embedding(ids_c, embed_entry["weight"])
        h_chunks.append(emb_c.repeat(1, 1, cfg.hc_count).contiguous())
        ple_calib_chunks.append(ple_calib_q8[c0:c1])
    del embed_entry
    gc.collect()

    # 4. Sequential L0 -> L_{L-1} streaming PTQ loop (1 BF16 layer on GPU at a time!).
    layer_reports: List[Dict[str, Any]] = []
    for l_idx in range(n_layers):
        t_l = time.monotonic()
        ckpt_path = ckpt_root / f"layer_{l_idx:02d}.pt"
        gu_counts = ptq_plan["gu_tier_counts"][l_idx]
        dn_counts = ptq_plan["dn_tier_counts"][l_idx]
        perm_l = ptq_plan["expert_perms"][l_idx]
        gu_tiers_l = ptq_plan["gu_tiers"][l_idx]
        dn_tiers_l = ptq_plan["dn_tiers"][l_idx]

        if resume and ckpt_path.is_file():
            ld_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            _forward_quantized_layer_chunks_inplace(
                h_chunks,
                ld_ckpt,
                l_idx,
                gu_counts,
                dn_counts,
                cfg,
                device=dev,
                ple_chunks=ple_calib_chunks if cfg.ple_layer_idx == l_idx else None,
                batch_size=batch_size,
                t4_codec=t4_codec,
                t3_codec=eff_t3_codec,
            )
            layer_reports.append(ld_ckpt.get("telemetry", {"layer": l_idx, "resumed": True}))
            del ld_ckpt
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            _log(f"RESUMED L{l_idx:02d}/{n_layers - 1} in {time.monotonic() - t_l:.1f}s")
            continue

        # Stream ONLY BF16 layer l_idx (~1.63 GiB) from StreamingQwen4Source to GPU!
        p = f"layers.{l_idx}"
        is_qsa = cfg.is_qsa(l_idx)
        at = str(policy["attn_tiers"][l_idx])
        sh_tier = str(policy["shared_expert_tier"])

        def _rd(canon: str, dt: Any = torch.bfloat16) -> Any:
            return src.read_tensor_torch(canon, device=device, dtype=dt)

        ahc = {
            "hc_norm": _rd(f"{p}.attn_hyper_connection.hc_norm.weight"),
            "mix_down": _rd(f"{p}.attn_hyper_connection.input_mix_weight_down.weight"),
            "mix_up": _rd(f"{p}.attn_hyper_connection.input_mix_weight_up.weight"),
            "inject": _rd(f"{p}.attn_hyper_connection.block_inject_weight.weight"),
        }
        mhc = {
            "hc_norm": _rd(f"{p}.mlp_hyper_connection.hc_norm.weight"),
            "mix_down": _rd(f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"),
            "mix_up": _rd(f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"),
            "inject": _rd(f"{p}.mlp_hyper_connection.block_inject_weight.weight"),
        }
        ple_w = None
        if cfg.ple_layer_idx == l_idx:
            ple_w = {
                "key_proj": _rd(f"{p}.ple.key_proj.weight"),
                "value_proj": _rd(f"{p}.ple.value_proj.weight"),
                "conv1d": _rd(f"{p}.ple.conv1d.weight"),
                "norm_query": _rd(f"{p}.ple.norm_query.weight"),
                "norm_key": _rd(f"{p}.ple.norm_key.weight"),
                "norm_conv": _rd(f"{p}.ple.norm_conv.weight"),
            }
            # Apply BF16 PLE block in-place on H_calib using lossless Q8 PLE outputs!
            with torch.no_grad():
                for c_idx, h_chunk in enumerate(h_chunks):
                    ple_c = ple_calib_chunks[c_idx]
                    n_s = int(h_chunk.shape[0])
                    for i0 in range(0, n_s, batch_size):
                        i1 = min(i0 + batch_size, n_s)
                        hb = h_chunk[i0:i1].to(dev)
                        hb = ple_forward_torch(
                            hb,
                            ple_c[i0:i1].to(dev),
                            ple_w["key_proj"],
                            ple_w["value_proj"],
                            ple_w["norm_key"],
                            ple_w["norm_query"],
                            ple_w["norm_conv"],
                            ple_w["conv1d"],
                            hc_count=cfg.hc_count,
                            conv_k=cfg.ple_conv_kernel_size,
                            conv_dilation=cfg.ple_conv_dilation,
                            eps=cfg.rms_norm_eps,
                        )
                        h_chunk[i0:i1].copy_(hb.to(h_chunk.device))

        # --- Step A: Attention input Hessian -> quantize input projs -> output Hessian -> quantize out proj ---
        rope_cache: Dict[int, Tuple[Any, Any]] = {}
        attn_q: Dict[str, Any] = {}
        if at == "bf16":
            # Skip dead FP64 Hessians and extra 1024-seq attention forward when attention stays BF16!
            if is_qsa:
                sa = f"{p}.self_attn"
                attn_q["q_proj"] = {"weight": _rd(f"{sa}.q_proj.weight").to(torch.bfloat16)}
                attn_q["k_proj"] = {"weight": _rd(f"{sa}.k_proj.weight").to(torch.bfloat16)}
                attn_q["v_proj"] = {"weight": _rd(f"{sa}.v_proj.weight").to(torch.bfloat16)}
                attn_q["o_proj"] = {"weight": _rd(f"{sa}.o_proj.weight").to(torch.bfloat16)}
                attn_q["q_norm"] = _rd(f"{sa}.q_norm.weight")
                attn_q["k_norm"] = _rd(f"{sa}.k_norm.weight")
                attn_q["indexer_qk_proj"] = _rd(f"{sa}.indexer.index_qk_proj.weight")
                attn_q["indexer_q_norm"] = _rd(f"{sa}.indexer.q_layernorm.weight")
                attn_q["indexer_k_norm"] = _rd(f"{sa}.indexer.k_layernorm.weight")
            else:
                la = f"{p}.linear_attn"
                attn_q["in_proj_qkv"] = {"weight": _rd(f"{la}.in_proj_qkv.weight").to(torch.bfloat16)}
                attn_q["in_proj_z"] = {"weight": _rd(f"{la}.in_proj_z.weight").to(torch.bfloat16)}
                attn_q["out_proj"] = {"weight": _rd(f"{la}.out_proj.weight").to(torch.bfloat16)}
                attn_q["in_proj_a"] = _rd(f"{la}.in_proj_a.weight")
                attn_q["in_proj_b"] = _rd(f"{la}.in_proj_b.weight")
                attn_q["conv1d"] = _rd(f"{la}.conv1d.weight")
                attn_q["A_log"] = _rd(f"{la}.A_log", dt=torch.float32)
                attn_q["dt_bias"] = _rd(f"{la}.dt_bias")
                attn_q["norm"] = _rd(f"{la}.norm.weight")
        else:
            h_attn_in = torch.zeros((hidden, hidden), device=dev, dtype=torch.float64)
            with torch.no_grad():
                for h_chunk in h_chunks:
                    n_s = int(h_chunk.shape[0])
                    for i0 in range(0, n_s, batch_size):
                        i1 = min(i0 + batch_size, n_s)
                        hb = h_chunk[i0:i1].to(dev)
                        x_a, _ = hc_pre_block_torch(
                            hb, ahc["hc_norm"], ahc["mix_down"], ahc["mix_up"], None, cfg.hc_count, cfg.rms_norm_eps
                        )
                        xf64 = x_a.reshape(-1, hidden).to(torch.float64)
                        h_attn_in.add_(xf64.T @ xf64)

            if is_qsa:
                sa = f"{p}.self_attn"
                qkv_raw = {
                    "q_proj": _rd(f"{sa}.q_proj.weight"),
                    "k_proj": _rd(f"{sa}.k_proj.weight"),
                    "v_proj": _rd(f"{sa}.v_proj.weight"),
                }
                qkv_q, in_su, _ = _quantize_dense_group_torch(
                    qkv_raw,
                    h_attn_in,
                    total_calib_toks,
                    at,
                    eq_mode,
                    eq_alpha,
                    f"l{l_idx}.self_attn.in",
                    cd_iters=cd_map.get(at, 1),
                )
                del qkv_raw, h_attn_in
                attn_q.update(qkv_q)
                if in_su is not None:
                    attn_q["in_su"] = in_su
                attn_q["q_norm"] = _rd(f"{sa}.q_norm.weight")
                attn_q["k_norm"] = _rd(f"{sa}.k_norm.weight")
                attn_q["indexer_qk_proj"] = _rd(f"{sa}.indexer.index_qk_proj.weight")
                attn_q["indexer_q_norm"] = _rd(f"{sa}.indexer.q_layernorm.weight")
                attn_q["indexer_k_norm"] = _rd(f"{sa}.indexer.k_layernorm.weight")

                o_in = cfg.num_attention_heads * cfg.head_dim
                h_attn_out = torch.zeros((o_in, o_in), device=dev, dtype=torch.float64)
                with torch.no_grad():
                    for h_chunk in h_chunks:
                        n_s = int(h_chunk.shape[0])
                        for i0 in range(0, n_s, batch_size):
                            i1 = min(i0 + batch_size, n_s)
                            hb = h_chunk[i0:i1].to(dev)
                            x_a, _ = hc_pre_block_torch(
                                hb, ahc["hc_norm"], ahc["mix_down"], ahc["mix_up"], None, cfg.hc_count, cfg.rms_norm_eps
                            )
                            pre_o = _qsa_quant_forward_torch(x_a, attn_q, cfg, rope_cache, return_attn_pre_o=True)
                            pf64 = pre_o.reshape(-1, o_in).to(torch.float64)
                            h_attn_out.add_(pf64.T @ pf64)

                o_raw = {"o_proj": _rd(f"{sa}.o_proj.weight")}
                o_q, _, _ = _quantize_dense_group_torch(
                    o_raw,
                    h_attn_out,
                    total_calib_toks,
                    at,
                    eq_mode,
                    eq_alpha,
                    f"l{l_idx}.self_attn.o_proj",
                    cd_iters=cd_map.get(at, 1),
                )
                del o_raw, h_attn_out
                attn_q["o_proj"] = o_q["o_proj"]
            else:
                la = f"{p}.linear_attn"
                in_raw = {
                    "in_proj_qkv": _rd(f"{la}.in_proj_qkv.weight"),
                    "in_proj_z": _rd(f"{la}.in_proj_z.weight"),
                }
                in_q, in_su, _ = _quantize_dense_group_torch(
                    in_raw,
                    h_attn_in,
                    total_calib_toks,
                    at,
                    eq_mode,
                    eq_alpha,
                    f"l{l_idx}.linear_attn.in",
                    cd_iters=cd_map.get(at, 1),
                )
                del in_raw, h_attn_in
                attn_q.update(in_q)
                if in_su is not None:
                    attn_q["in_su"] = in_su
                attn_q["in_proj_a"] = _rd(f"{la}.in_proj_a.weight")
                attn_q["in_proj_b"] = _rd(f"{la}.in_proj_b.weight")
                attn_q["conv1d"] = _rd(f"{la}.conv1d.weight")
                attn_q["A_log"] = _rd(f"{la}.A_log", dt=torch.float32)
                attn_q["dt_bias"] = _rd(f"{la}.dt_bias")
                attn_q["norm"] = _rd(f"{la}.norm.weight")

                v_tot = cfg.linear_v_total
                h_attn_out = torch.zeros((v_tot, v_tot), device=dev, dtype=torch.float64)
                with torch.no_grad():
                    for h_chunk in h_chunks:
                        n_s = int(h_chunk.shape[0])
                        for i0 in range(0, n_s, batch_size):
                            i1 = min(i0 + batch_size, n_s)
                            hb = h_chunk[i0:i1].to(dev)
                            x_a, _ = hc_pre_block_torch(
                                hb, ahc["hc_norm"], ahc["mix_down"], ahc["mix_up"], None, cfg.hc_count, cfg.rms_norm_eps
                            )
                            y_g = _deltanet_quant_forward_torch(x_a, attn_q, cfg, return_y_gated=True)
                            yf64 = y_g.reshape(-1, v_tot).to(torch.float64)
                            h_attn_out.add_(yf64.T @ yf64)

                out_raw = {"out_proj": _rd(f"{la}.out_proj.weight")}
                out_q, _, _ = _quantize_dense_group_torch(
                    out_raw,
                    h_attn_out,
                    total_calib_toks,
                    at,
                    eq_mode,
                    eq_alpha,
                    f"l{l_idx}.linear_attn.out_proj",
                    cd_iters=cd_map.get(at, 1),
                )
                del out_raw, h_attn_out
                attn_q["out_proj"] = out_q["out_proj"]

        # Propagate H_calib in-place through QUANTIZED attention block + attn_hc writeback!
        with torch.no_grad():
            for h_chunk in h_chunks:
                n_s = int(h_chunk.shape[0])
                for i0 in range(0, n_s, batch_size):
                    i1 = min(i0 + batch_size, n_s)
                    hb = h_chunk[i0:i1].to(dev)
                    x_a, inj_a = hc_pre_block_torch(
                        hb, ahc["hc_norm"], ahc["mix_down"], ahc["mix_up"], ahc["inject"], cfg.hc_count, cfg.rms_norm_eps
                    )
                    if is_qsa:
                        a_out = _qsa_quant_forward_torch(x_a, attn_q, cfg, rope_cache)
                    else:
                        a_out = _deltanet_quant_forward_torch(x_a, attn_q, cfg)
                    hb = hc_writeback_torch(hb, a_out, inj_a, cfg.hc_count)
                    h_chunk[i0:i1].copy_(hb.to(h_chunk.device))

        # --- Step B: Collect exact quantized-stream H_shared_in (if quant) + g^2-weighted H_gu + live Kish n_eff ---
        mlp = f"{p}.mlp"
        w_router_orig = _rd(f"{mlp}.gate.weight")
        w_seg = _rd(f"{mlp}.shared_expert_gate.weight")

        h_shared_in = None if sh_tier == "bf16" else torch.zeros((hidden, hidden), device=dev, dtype=torch.float64)
        h_diag_gu_sum = torch.zeros((hidden,), device=dev, dtype=torch.float64) if sh_tier == "bf16" else None
        # 256 x 2048 x 2048 x 4 B = 4.00 GiB FP32 (fits cleanly on 80 GB & 96 GB GPUs; on CPU if device==cpu).
        h_gu_all = torch.zeros((n_experts, hidden, hidden), device=dev, dtype=torch.float32)
        sum_g2_gu_t = torch.zeros((n_experts,), device=dev, dtype=torch.float64)
        sum_g4_gu_t = torch.zeros((n_experts,), device=dev, dtype=torch.float64)
        acc_bs = max(int(batch_size), 32) if dev.type == "cuda" else int(batch_size)

        with torch.no_grad():
            for h_chunk in h_chunks:
                n_s = int(h_chunk.shape[0])
                for i0 in range(0, n_s, acc_bs):
                    i1 = min(i0 + acc_bs, n_s)
                    hb = h_chunk[i0:i1].to(dev)
                    x_m, _ = hc_pre_block_torch(
                        hb, mhc["hc_norm"], mhc["mix_down"], mhc["mix_up"], None, cfg.hc_count, cfg.rms_norm_eps
                    )
                    xf = x_m.reshape(-1, hidden)
                    if h_shared_in is not None:
                        xf64 = xf.to(torch.float64)
                        h_shared_in.add_(xf64.T @ xf64)
                    else:
                        assert h_diag_gu_sum is not None
                        h_diag_gu_sum.add_(xf.float().pow(2).sum(dim=0).to(torch.float64))

                    r_logits = F.linear(xf.float(), w_router_orig.float())
                    probs = F.softmax(r_logits, dim=-1)
                    tw, tids = torch.topk(probs, k=cfg.num_experts_per_tok, dim=-1, largest=True, sorted=True)
                    if cfg.norm_topk_prob:
                        tw = tw / torch.clamp(tw.sum(dim=-1, keepdim=True), min=1e-12)

                    fe = tids.reshape(-1)
                    fw = tw.reshape(-1)
                    g2_all = fw.to(torch.float64).pow(2)
                    sum_g2_gu_t.index_add_(0, fe, g2_all)
                    sum_g4_gu_t.index_add_(0, fe, g2_all * g2_all)

                    tidx = torch.arange(xf.shape[0], device=dev).repeat_interleave(cfg.num_experts_per_tok)
                    ord_e = torch.argsort(fe, stable=True)
                    se, st, sw = fe[ord_e], tidx[ord_e], fw[ord_e]
                    cnts = torch.bincount(se, minlength=n_experts).tolist()
                    cur = 0
                    for e in range(n_experts):
                        c = cnts[e]
                        if c == 0:
                            continue
                        we = sw[cur : cur + c]
                        xg = xf[st[cur : cur + c]].float() * we.unsqueeze(-1)
                        h_gu_all[e].add_(xg.T @ xg)
                        cur += c

        sum_g2_gu = sum_g2_gu_t.cpu().tolist()
        sum_g4_gu = sum_g4_gu_t.cpu().tolist()
        neff_gu = [
            (sum_g2_gu[e] * sum_g2_gu[e]) / max(sum_g4_gu[e], 1e-30) if sum_g4_gu[e] > 0.0 else 0.0
            for e in range(n_experts)
        ]

        # Quantize shared expert (skip dead Hessians & forward pass when sh_tier == "bf16"!).
        if sh_tier == "bf16":
            shared_q: Dict[str, Any] = {
                "gate_proj": {"weight": _rd(f"{mlp}.shared_expert.gate_proj.weight").to(torch.bfloat16)},
                "up_proj": {"weight": _rd(f"{mlp}.shared_expert.up_proj.weight").to(torch.bfloat16)},
                "down_proj": {"weight": _rd(f"{mlp}.shared_expert.down_proj.weight").to(torch.bfloat16)},
            }
        else:
            assert h_shared_in is not None
            se_in_raw = {
                "gate_proj": _rd(f"{mlp}.shared_expert.gate_proj.weight"),
                "up_proj": _rd(f"{mlp}.shared_expert.up_proj.weight"),
            }
            se_in_q, se_in_su, _ = _quantize_dense_group_torch(
                se_in_raw,
                h_shared_in,
                total_calib_toks,
                sh_tier,
                eq_mode,
                eq_alpha,
                f"l{l_idx}.shared_expert.in",
                cd_iters=cd_map.get(sh_tier, 1),
            )
            del se_in_raw
            shared_q = dict(se_in_q)
            if se_in_su is not None:
                shared_q["in_su"] = se_in_su

            si = cfg.shared_expert_intermediate_size
            h_sh_dn = torch.zeros((si, si), device=dev, dtype=torch.float64)
            with torch.no_grad():
                for h_chunk in h_chunks:
                    n_s = int(h_chunk.shape[0])
                    for i0 in range(0, n_s, batch_size):
                        i1 = min(i0 + batch_size, n_s)
                        hb = h_chunk[i0:i1].to(dev)
                        x_m, _ = hc_pre_block_torch(
                            hb, mhc["hc_norm"], mhc["mix_down"], mhc["mix_up"], None, cfg.hc_count, cfg.rms_norm_eps
                        )
                        xf = x_m.reshape(-1, hidden)
                        sg = hrnax_linear_forward_torch(xf, shared_q["gate_proj"], su_f16=se_in_su)
                        su_a = hrnax_linear_forward_torch(xf, shared_q["up_proj"], su_f16=se_in_su)
                        sm = swiglu_clamped_f16_torch(sg, su_a).to(torch.float64)
                        h_sh_dn.add_(sm.T @ sm)

            se_dn_raw = {"down_proj": _rd(f"{mlp}.shared_expert.down_proj.weight")}
            se_dn_q, _, _ = _quantize_dense_group_torch(
                se_dn_raw,
                h_sh_dn,
                total_calib_toks,
                sh_tier,
                eq_mode,
                eq_alpha,
                f"l{l_idx}.shared_expert.down_proj",
                cd_iters=cd_map.get(sh_tier, 1),
            )
            del se_dn_raw, h_sh_dn
            shared_q["down_proj"] = se_dn_q["down_proj"]

        # --- Stage-1 Routed gate_up_proj: interleave [gate_0, up_0, ...], equil + GHA + batched GPTQ+CD + shared 2048x2048 Cholesky su polish ---
        w_gu_raw_chunked = _rd(f"{mlp}.experts.gate_up_proj")  # [E, 2*I, H] chunked [gate, up]
        w_gu_inter = torch.empty_like(w_gu_raw_chunked)
        w_gu_inter[:, 0::2, :] = w_gu_raw_chunked[:, :inter, :]
        w_gu_inter[:, 1::2, :] = w_gu_raw_chunked[:, inter:, :]
        del w_gu_raw_chunked

        if h_shared_in is not None:
            h_diag_gu_l = torch.clamp(torch.diagonal(h_shared_in).float() / float(max(1, total_calib_toks)), min=1e-12)
            del h_shared_in
        else:
            assert h_diag_gu_sum is not None
            h_diag_gu_l = torch.clamp(h_diag_gu_sum.float() / float(max(1, total_calib_toks)), min=1e-12)
            del h_diag_gu_sum
        h_gu_fallback = torch.diag(h_diag_gu_l.to(torch.float64))

        su_gu_base = compute_equilibration_su_torch(
            w_gu_inter.reshape(-1, hidden), h_diag_gu_l, mode=eq_mode, alpha=eq_alpha, tensor_name=f"l{l_idx}.moe.gu"
        )
        has_t4_gu = any(t == "t4" for t in gu_tiers_l)
        if has_t4_gu and gha_iters_t4 > 0 and not is_dl1_t4:
            t4_ids = [e for e, t in enumerate(gu_tiers_l) if t == "t4"]
            t4_sub = w_gu_inter[torch.tensor(t4_ids[: min(32, len(t4_ids))], device=dev, dtype=torch.long)]
            su_gu_base = optimize_gha_signs_batch_torch(
                t4_sub, su_gu_base, bits=4, gha_iters=int(gha_iters_t4), shared=True
            ).reshape(-1)
            del t4_sub

        su_gu_d = su_gu_base.to(torch.float64)
        su_gu_inv = 1.0 / su_gu_d

        q_gu_all = torch.empty((n_experts, 2 * inter, hidden), device="cpu", dtype=torch.int8)
        s_gu_all = torch.empty((n_experts, 2 * inter), device="cpu", dtype=torch.float16)
        pk_gu_t4: Dict[int, Any] = {}
        pk_gu_t3: Dict[int, Any] = {}
        a_layer = torch.zeros((hidden, hidden), device=dev, dtype=torch.float64)
        b_layer = torch.zeros((hidden,), device=dev, dtype=torch.float64)

        # Process experts grouped by tier in batches of `expert_batch_gu` (e.g. 16)!
        for t_name in ("t8", "t6", "t5", "t4", "t3"):
            eids = [e for e, tr in enumerate(gu_tiers_l) if tr == t_name]
            if not eids:
                continue
            cd_t = cd_map.get(t_name, 1)
            dl1_c = t4_codec if (t_name == "t4" and is_dl1_t4) else (str(eff_t3_codec) if (t_name == "t3" and is_dl1_t3) else None)
            for b0 in range(0, len(eids), max(1, int(expert_batch_gu))):
                batch_e = eids[b0 : b0 + max(1, int(expert_batch_gu))]
                bs = len(batch_e)
                w_orig_b32 = torch.stack([w_gu_inter[e].to(torch.float32) for e in batch_e], dim=0)  # [B, 2*I, H]
                h_orig_b = torch.empty((bs, hidden, hidden), device=dev, dtype=torch.float64)
                neffs_b: List[Optional[float]] = []
                for bi, e in enumerate(batch_e):
                    if sum_g2_gu[e] > 0.0:
                        he = h_gu_all[e].to(torch.float64)
                        h_orig_b[bi] = 0.5 * (he + he.T)
                        neffs_b.append(neff_gu[e])
                    else:
                        h_orig_b[bi] = h_gu_fallback
                        neffs_b.append(1.0)
                h_sc_b = h_orig_b * (su_gu_d[None, :, None] * su_gu_d[None, None, :])
                h_rot_b = full_row_rotate_torch(full_row_rotate_torch(h_sc_b).transpose(-2, -1)).transpose(-2, -1)
                w_rot_b = full_row_rotate_torch(w_orig_b32 * su_gu_inv.to(torch.float32)[None, None, :])

                if dl1_c is not None:
                    q_b, s_b, pk_b = quantize_dl1_stream_ldlq_batch_torch(
                        w_rot_b,
                        h_rot_b,
                        dl1_c,
                        kish_neffs=neffs_b,
                        lookahead_steps=dl1_lookahead,
                        passes=dl1_passes,
                        cd_iters=dl1_cd_iters,
                    )
                    dst_pk = pk_gu_t3 if t_name == "t3" else pk_gu_t4
                    for bi, e in enumerate(batch_e):
                        dst_pk[e] = pk_b[bi].to("cpu")
                    m0_b32 = full_row_inv_rotate_torch(q_b.to(torch.float32))
                    del pk_b
                else:
                    q_b, s_b = gptq_quantize_batch_torch(
                        w_rot_b, h_rot_b, t_name, kish_neffs=neffs_b, cd_iters=cd_t
                    )
                    m0_b32 = full_row_inv_rotate_torch(q_b.to(torch.float32) + 0.5)
                # Accumulate exact additive 2048x2048 FP64 normal equations for shared gate_up_su using batched FP32 BMM!
                m_b32 = m0_b32 * s_b.to(torch.float32).unsqueeze(-1)
                mtm_b64 = torch.bmm(m_b32.transpose(-2, -1), m_b32).to(torch.float64)
                mtw_b64 = torch.bmm(m_b32.transpose(-2, -1), w_orig_b32).to(torch.float64)
                a_layer.add_((mtm_b64 * h_orig_b).sum(dim=0))
                b_layer.add_((mtw_b64 * h_orig_b).sum(dim=(0, 2)))
                for bi, e in enumerate(batch_e):
                    q_gu_all[e].copy_(q_b[bi].to("cpu"))
                    s_gu_all[e].copy_(s_b[bi].to("cpu"))
                del w_orig_b32, h_orig_b, h_sc_b, h_rot_b, w_rot_b, q_b, s_b, m0_b32, m_b32, mtm_b64, mtw_b64

        best_su_gu_f16, eta_gu, delta_loss_gu = _solve_quadratic_su_polish_torch(a_layer, b_layer, su_gu_base)
        del a_layer, b_layer

        # Batched strictly monotonic per-row F16 hrq_s refit across all experts under best_su_gu_f16!
        u_gu_fin32 = best_su_gu_f16.to(torch.float32)[None, None, :]
        h_fb32 = h_gu_fallback.to(torch.float32)
        gu_refit_bs = max(1, int(expert_batch_gu))
        for b0 in range(0, n_experts, gu_refit_bs):
            b1 = min(b0 + gu_refit_bs, n_experts)
            bs = b1 - b0
            we_b = w_gu_inter[b0:b1].to(device=dev, dtype=torch.float32)
            qe_b = q_gu_all[b0:b1].to(device=dev, dtype=torch.float32)
            s_cur_b = s_gu_all[b0:b1].to(device=dev, dtype=torch.float16)
            h_b32 = torch.empty((bs, hidden, hidden), device=dev, dtype=torch.float32)
            for bi, e in enumerate(range(b0, b1)):
                if sum_g2_gu[e] > 0.0:
                    he = 0.5 * (h_gu_all[e] + h_gu_all[e].T)
                else:
                    he = h_fb32
                h_sc = torch.clamp(torch.diagonal(he).mean(), min=1e-12)
                h_b32[bi] = he / h_sc
            off_b = torch.tensor(
                [
                    0.0
                    if ((is_dl1_t4 and gu_tiers_l[e] == "t4") or (is_dl1_t3 and gu_tiers_l[e] == "t3"))
                    else 0.5
                    for e in range(b0, b1)
                ],
                device=dev,
                dtype=torch.float32,
            ).view(bs, 1, 1)
            z_b = full_row_inv_rotate_torch(qe_b + off_b) * u_gu_fin32
            zh_b = torch.bmm(z_b, h_b32)
            num64 = (we_b * zh_b).sum(dim=-1).to(torch.float64)
            den64 = torch.clamp((z_b * zh_b).sum(dim=-1).to(torch.float64), min=1e-18)
            s_cur64 = s_cur_b.to(torch.float64)
            s_cand_b = torch.clamp((num64 / den64).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
            sc64 = s_cand_b.to(torch.float64)
            l_cur = s_cur64 * (s_cur64 * den64 - 2.0 * num64)
            l_new = sc64 * (sc64 * den64 - 2.0 * num64)
            s_fin_b = torch.where(l_new < l_cur, s_cand_b, s_cur_b)
            s_gu_all[b0:b1].copy_(s_fin_b.to("cpu"))
            del we_b, qe_b, s_cur_b, h_b32, z_b, zh_b
        del w_gu_inter, h_gu_all, h_gu_fallback, h_fb32
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # --- Stage-2 Post-Quantization H_down Propagation through ALREADY-QUANTIZED gate_up_proj ---
        q_gu_dev = q_gu_all.to(dev)
        s_gu_dev = s_gu_all.to(dev).float()
        su_gu_dev = best_su_gu_f16.to(dev).float()

        h_dn_all = torch.zeros((n_experts, inter, inter), device=dev, dtype=torch.float32)  # 256 MiB!
        sum_g2_dn_t = torch.zeros((n_experts,), device=dev, dtype=torch.float64)
        sum_g4_dn_t = torch.zeros((n_experts,), device=dev, dtype=torch.float64)

        with torch.no_grad():
            for h_chunk in h_chunks:
                n_s = int(h_chunk.shape[0])
                for i0 in range(0, n_s, acc_bs):
                    i1 = min(i0 + acc_bs, n_s)
                    hb = h_chunk[i0:i1].to(dev)
                    x_m, _ = hc_pre_block_torch(
                        hb, mhc["hc_norm"], mhc["mix_down"], mhc["mix_up"], None, cfg.hc_count, cfg.rms_norm_eps
                    )
                    xf = x_m.reshape(-1, hidden)
                    r_logits = F.linear(xf.float(), w_router_orig.float())
                    probs = F.softmax(r_logits, dim=-1)
                    tw, tids = torch.topk(probs, k=cfg.num_experts_per_tok, dim=-1, largest=True, sorted=True)
                    if cfg.norm_topk_prob:
                        tw = tw / torch.clamp(tw.sum(dim=-1, keepdim=True), min=1e-12)

                    fe = tids.reshape(-1)
                    fw = tw.reshape(-1)
                    g2_all = fw.to(torch.float64).pow(2)
                    sum_g2_dn_t.index_add_(0, fe, g2_all)
                    sum_g4_dn_t.index_add_(0, fe, g2_all * g2_all)

                    tidx = torch.arange(xf.shape[0], device=dev).repeat_interleave(cfg.num_experts_per_tok)
                    ord_e = torch.argsort(fe, stable=True)
                    se, st, sw = fe[ord_e], tidx[ord_e], fw[ord_e]
                    cnts = torch.bincount(se, minlength=n_experts).tolist()

                    x_rot_all = full_row_rotate_torch(xf.float() * su_gu_dev.unsqueeze(0)).to(torch.float16).float()
                    x_rot_sorted = x_rot_all[st]
                    cur = 0
                    for e in range(n_experts):
                        c = cnts[e]
                        if c == 0:
                            continue
                        we = sw[cur : cur + c]
                        w_gu_e = (
                            q_gu_dev[e].float()
                            if ((is_dl1_t4 and gu_tiers_l[e] == "t4") or (is_dl1_t3 and gu_tiers_l[e] == "t3"))
                            else (q_gu_dev[e].float() + 0.5)
                        )
                        gu_y = F.linear(x_rot_sorted[cur : cur + c], w_gu_e) * s_gu_dev[e]
                        mid_q = swiglu_clamped_f16_torch(gu_y[:, 0::2], gu_y[:, 1::2])
                        mg = mid_q * we.unsqueeze(-1)
                        h_dn_all[e].add_(mg.T @ mg)
                        cur += c
        del q_gu_dev, s_gu_dev

        sum_g2_dn = sum_g2_dn_t.cpu().tolist()
        sum_g4_dn = sum_g4_dn_t.cpu().tolist()
        neff_dn = [
            (sum_g2_dn[e] * sum_g2_dn[e]) / max(sum_g4_dn[e], 1e-30) if sum_g4_dn[e] > 0.0 else 0.0
            for e in range(n_experts)
        ]

        # Build safe diagonal fallback for any dead experts in Stage-2 down_proj.
        live_dn = [e for e in range(n_experts) if sum_g2_dn[e] > 0.0]
        if live_dn:
            med_dn_diag = torch.stack(
                [torch.clamp(torch.diagonal(h_dn_all[e]) / sum_g2_dn[e], min=1e-12) for e in live_dn], dim=0
            ).mean(dim=0)
        elif hdiag_cache is not None and "h_diag_dn" in hdiag_cache:
            med_dn_diag = torch.clamp(hdiag_cache["h_diag_dn"][l_idx].mean(dim=0).to(dev), min=1e-12)
        else:
            med_dn_diag = torch.ones((inter,), device=dev, dtype=torch.float32)

        w_dn_orig_all = _rd(f"{mlp}.experts.down_proj")  # [E, H, I]
        su_dn_all = torch.empty((n_experts, inter), device=dev, dtype=torch.float16)
        for e in range(n_experts):
            if sum_g2_dn[e] > 0.0:
                hd_e = torch.clamp(torch.diagonal(h_dn_all[e]) / sum_g2_dn[e], min=1e-12)
            elif hdiag_cache is not None and "h_diag_dn" in hdiag_cache:
                hd_e = torch.clamp(hdiag_cache["h_diag_dn"][l_idx, e].to(dev), min=1e-12)
            else:
                hd_e = med_dn_diag
            su_dn_all[e] = compute_equilibration_su_torch(
                w_dn_orig_all[e], hd_e, mode=eq_mode, alpha=eq_alpha, tensor_name=f"l{l_idx}.moe.dn.{e}"
            )

        if gha_iters_t4 > 0 and not is_dl1_t4:
            t4_dn_ids = [e for e, tr in enumerate(dn_tiers_l) if tr == "t4"]
            for b0 in range(0, len(t4_dn_ids), max(1, int(expert_batch_dn))):
                be = t4_dn_ids[b0 : b0 + max(1, int(expert_batch_dn))]
                idx_t = torch.tensor(be, device=dev, dtype=torch.long)
                su_dn_all[idx_t] = optimize_gha_signs_batch_torch(
                    w_dn_orig_all[idx_t], su_dn_all[idx_t], bits=4, gha_iters=int(gha_iters_t4), shared=False
                )

        q_dn_all = torch.empty((n_experts, hidden, inter), device="cpu", dtype=torch.int8)
        s_dn_all = torch.empty((n_experts, hidden), device="cpu", dtype=torch.float16)
        su_dn_pol_all = torch.empty((n_experts, inter), device="cpu", dtype=torch.float16)
        pk_dn_t4: Dict[int, Any] = {}
        pk_dn_t3: Dict[int, Any] = {}
        dn_su_accepted = 0

        for t_name in ("t8", "t6", "t5", "t4", "t3"):
            eids = [e for e, tr in enumerate(dn_tiers_l) if tr == t_name]
            if not eids:
                continue
            cd_t = cd_map.get(t_name, 1)
            dl1_c = t4_codec if (t_name == "t4" and is_dl1_t4) else (str(eff_t3_codec) if (t_name == "t3" and is_dl1_t3) else None)
            for b0 in range(0, len(eids), max(1, int(expert_batch_dn))):
                batch_e = eids[b0 : b0 + max(1, int(expert_batch_dn))]
                bs = len(batch_e)
                w_orig_b32 = torch.stack([w_dn_orig_all[e].to(torch.float32) for e in batch_e], dim=0)
                su_b = torch.stack([su_dn_all[e] for e in batch_e], dim=0)
                su_b64 = su_b.to(torch.float64)
                su_inv_b32 = (1.0 / su_b64).to(torch.float32)
                h_orig_b = torch.empty((bs, inter, inter), device=dev, dtype=torch.float64)
                neffs_b = []
                for bi, e in enumerate(batch_e):
                    if sum_g2_dn[e] > 0.0:
                        he = h_dn_all[e].to(torch.float64)
                        h_orig_b[bi] = 0.5 * (he + he.T)
                        neffs_b.append(neff_dn[e])
                    else:
                        h_orig_b[bi] = torch.diag(med_dn_diag.to(torch.float64))
                        neffs_b.append(1.0)
                h_sc_b = h_orig_b * (su_b64[:, :, None] * su_b64[:, None, :])
                h_rot_b = full_row_rotate_torch(full_row_rotate_torch(h_sc_b).transpose(-2, -1)).transpose(-2, -1)
                w_rot_b = full_row_rotate_torch(w_orig_b32 * su_inv_b32.unsqueeze(1))

                if dl1_c is not None:
                    q_b, s_b, pk_b = quantize_dl1_stream_ldlq_batch_torch(
                        w_rot_b,
                        h_rot_b,
                        dl1_c,
                        kish_neffs=neffs_b,
                        lookahead_steps=dl1_lookahead,
                        passes=dl1_passes,
                        cd_iters=dl1_cd_iters,
                    )
                    dst_pk = pk_dn_t3 if t_name == "t3" else pk_dn_t4
                    for bi, e in enumerate(batch_e):
                        dst_pk[e] = pk_b[bi].to("cpu")
                    m0_b32 = full_row_inv_rotate_torch(q_b.to(torch.float32))
                    del pk_b
                else:
                    q_b, s_b = gptq_quantize_batch_torch(
                        w_rot_b, h_rot_b, t_name, kish_neffs=neffs_b, cd_iters=cd_t
                    )
                    m0_b32 = full_row_inv_rotate_torch(q_b.to(torch.float32) + 0.5)
                m_b32 = m0_b32 * s_b.to(torch.float32).unsqueeze(-1)
                mtm_b64 = torch.bmm(m_b32.transpose(-2, -1), m_b32).to(torch.float64)
                mtw_b64 = torch.bmm(m_b32.transpose(-2, -1), w_orig_b32).to(torch.float64)
                a_dn_b = mtm_b64 * h_orig_b
                b_dn_b = (mtw_b64 * h_orig_b).sum(dim=2)
                u_pol_b, acc_dn_b = _solve_quadratic_su_polish_batch_torch(a_dn_b, b_dn_b, su_b)
                dn_su_accepted += acc_dn_b
                h_dn_scale = torch.clamp(torch.diagonal(h_orig_b, dim1=-2, dim2=-1).mean(dim=-1), min=1e-12)
                h_dn_norm32 = (h_orig_b / h_dn_scale[:, None, None]).to(torch.float32)
                z_b = m0_b32 * u_pol_b.to(torch.float32).unsqueeze(1)
                zh_b = torch.bmm(z_b, h_dn_norm32)
                num64 = (w_orig_b32 * zh_b).sum(dim=-1).to(torch.float64)
                den64 = torch.clamp((z_b * zh_b).sum(dim=-1).to(torch.float64), min=1e-18)
                s_cur64 = s_b.to(torch.float64)
                s_cand_b = torch.clamp((num64 / den64).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
                sc64 = s_cand_b.to(torch.float64)
                l_cur = s_cur64 * (s_cur64 * den64 - 2.0 * num64)
                l_new = sc64 * (sc64 * den64 - 2.0 * num64)
                s_fin_b = torch.where(l_new < l_cur, s_cand_b, s_b)
                for bi, e in enumerate(batch_e):
                    q_dn_all[e].copy_(q_b[bi].to("cpu"))
                    s_dn_all[e].copy_(s_fin_b[bi].to("cpu"))
                    su_dn_pol_all[e].copy_(u_pol_b[bi].to("cpu"))
                del w_orig_b32, h_orig_b, h_sc_b, h_rot_b, w_rot_b, q_b, s_b, m0_b32, m_b32, mtm_b64, mtw_b64, u_pol_b, z_b, zh_b

        del w_dn_orig_all, h_dn_all, su_dn_all

        # --- Canonical Contiguous [T8, T6, (T5), T4] Expert Permutation applied identically ---
        perm_t = torch.tensor(perm_l, dtype=torch.long)
        router_perm = w_router_orig.to("cpu")[perm_t].contiguous()
        q_gu_perm = q_gu_all[perm_t].contiguous()
        s_gu_perm = s_gu_all[perm_t].contiguous()
        q_dn_perm = q_dn_all[perm_t].contiguous()
        s_dn_perm = s_dn_all[perm_t].contiguous()
        su_dn_perm = su_dn_pol_all[perm_t].contiguous()
        del q_gu_all, s_gu_all, q_dn_all, s_dn_all, su_dn_pol_all, w_router_orig

        gn8, gn6, gn5, gn4, gn3 = unpack_tier_counts_5(gu_counts, t3_codec=eff_t3_codec)
        dn8, dn6, dn5, dn4, dn3 = unpack_tier_counts_5(dn_counts, t3_codec=eff_t3_codec)
        gu_t4_s, gu_t4_e = gn8 + gn6 + gn5, gn8 + gn6 + gn5 + gn4
        dn_t4_s, dn_t4_e = dn8 + dn6 + dn5, dn8 + dn6 + dn5 + dn4
        pk_gu_perm = (
            torch.stack([pk_gu_t4[e] for e in perm_l[gu_t4_s:gu_t4_e]], dim=0)
            if (is_dl1_t4 and gn4 > 0)
            else None
        )
        pk_dn_perm = (
            torch.stack([pk_dn_t4[e] for e in perm_l[dn_t4_s:dn_t4_e]], dim=0)
            if (is_dl1_t4 and dn4 > 0)
            else None
        )
        pk_gu_t3_perm = (
            torch.stack([pk_gu_t3[e] for e in perm_l[gu_t4_e : gu_t4_e + gn3]], dim=0)
            if (is_dl1_t3 and gn3 > 0)
            else None
        )
        pk_dn_t3_perm = (
            torch.stack([pk_dn_t3[e] for e in perm_l[dn_t4_e : dn_t4_e + dn3]], dim=0)
            if (is_dl1_t3 and dn3 > 0)
            else None
        )
        gu_packed = pack_split_codes_torch(
            q_gu_perm,
            gu_counts,
            packed_t4_perm=pk_gu_perm,
            packed_t3_perm=pk_gu_t3_perm,
            t3_codec=eff_t3_codec,
        )
        gu_packed["hrq_s"] = s_gu_perm
        gu_packed["hrq_su"] = best_su_gu_f16.to("cpu").contiguous()

        dn_packed = pack_split_codes_torch(
            q_dn_perm,
            dn_counts,
            packed_t4_perm=pk_dn_perm,
            packed_t3_perm=pk_dn_t3_perm,
            t3_codec=eff_t3_codec,
        )
        dn_packed["hrq_s"] = s_dn_perm
        dn_packed["hrq_su"] = su_dn_perm
        del pk_gu_t4, pk_dn_t4, pk_gu_t3, pk_dn_t3, pk_gu_perm, pk_dn_perm, pk_gu_t3_perm, pk_dn_t3_perm

        # Build checkpoint payload (all tensors on CPU).
        def _to_cpu_tree(obj: Any) -> Any:
            if isinstance(obj, dict):
                return {k: _to_cpu_tree(v) for k, v in obj.items()}
            if hasattr(obj, "to"):
                return obj.detach().to("cpu").contiguous()
            return obj

        layer_telemetry = {
            "layer": l_idx,
            "attn_tier": at,
            "gu_counts": list(gu_counts),
            "dn_counts": list(dn_counts),
            "gu_su_eta": eta_gu,
            "gu_su_delta_loss": delta_loss_gu,
            "dn_su_accept_rate": round(dn_su_accepted / max(1, n_experts), 4),
            "sec": round(time.monotonic() - t_l, 2),
        }
        layer_ckpt: Dict[str, Any] = {
            "attn_hc": _to_cpu_tree(ahc),
            "mlp_hc": _to_cpu_tree(mhc),
            "attn": _to_cpu_tree(attn_q),
            "moe": {
                "router": router_perm,
                "shared_expert_gate": w_seg.to("cpu").contiguous(),
                "shared_expert": _to_cpu_tree(shared_q),
                "gate_up": gu_packed,
                "down": dn_packed,
            },
            "telemetry": layer_telemetry,
        }
        if ple_w is not None:
            layer_ckpt["ple"] = _to_cpu_tree(ple_w)

        # Propagate H_calib chunks in-place through QUANTIZED MLP + mlp_hc writeback!
        moe_gpu_prop = {
            "router": router_perm.to(dev),
            "shared_expert_gate": w_seg.to(dev),
            "shared_expert": shared_q,
            "gate_up": {"hrq_s": s_gu_perm.to(dev), "hrq_su": best_su_gu_f16.to(dev)},
            "down": {"hrq_s": s_dn_perm.to(dev), "hrq_su": su_dn_perm.to(dev)},
        }
        q_gu_prop = q_gu_perm.to(dev)
        q_dn_prop = q_dn_perm.to(dev)
        with torch.no_grad():
            for h_chunk in h_chunks:
                n_s = int(h_chunk.shape[0])
                for i0 in range(0, n_s, batch_size):
                    i1 = min(i0 + batch_size, n_s)
                    hb = h_chunk[i0:i1].to(dev)
                    x_m, inj_m = hc_pre_block_torch(
                        hb, mhc["hc_norm"], mhc["mix_down"], mhc["mix_up"], mhc["inject"], cfg.hc_count, cfg.rms_norm_eps
                    )
                    m_out = _moe_quant_forward_torch(
                        x_m,
                        moe_gpu_prop,
                        q_gu_prop,
                        q_dn_prop,
                        cfg,
                        gu_n_mid_riser=split_n_mid_riser(gu_counts, t4_codec=t4_codec, t3_codec=eff_t3_codec),
                        dn_n_mid_riser=split_n_mid_riser(dn_counts, t4_codec=t4_codec, t3_codec=eff_t3_codec),
                    )
                    hb = hc_writeback_torch(hb, m_out, inj_m, cfg.hc_count)
                    h_chunk[i0:i1].copy_(hb.to(h_chunk.device))

        save_layer_checkpoint_atomic(ckpt_path, layer_ckpt)
        layer_reports.append(layer_telemetry)
        del layer_ckpt, moe_gpu_prop, q_gu_prop, q_dn_prop, q_gu_perm, q_dn_perm, attn_q, shared_q, ahc, mhc, ple_w
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        _log(
            f"COOKED L{l_idx:02d}/{n_layers - 1} in {layer_telemetry['sec']:.1f}s "
            f"(gu_su_eta={eta_gu}, dn_su_acc={layer_telemetry['dn_su_accept_rate']:.2f})"
        )

    # 5. Final mixer + Unembed Head (`lm_head`: `T8` on Q1, `Zipf 16K T8 / 232K T4` on S1).
    head_ckpt_path = ckpt_root / "head_ckpt.pt"
    if resume and head_ckpt_path.is_file():
        head_bundle = torch.load(head_ckpt_path, map_location="cpu", weights_only=True)
        _log(f"RESUMED head checkpoint from {head_ckpt_path}")
    else:
        fhc = {
            "hc_norm": src.read_tensor_torch("hyper_connection_mixer.hc_norm.weight", device=device, dtype=torch.bfloat16),
            "mix_down": src.read_tensor_torch(
                "hyper_connection_mixer.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16
            ),
            "mix_up": src.read_tensor_torch(
                "hyper_connection_mixer.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16
            ),
        }
        h_head = torch.zeros((hidden, hidden), device=dev, dtype=torch.float64)
        with torch.no_grad():
            for h_chunk in h_chunks:
                n_s = int(h_chunk.shape[0])
                for i0 in range(0, n_s, batch_size):
                    i1 = min(i0 + batch_size, n_s)
                    xf, _ = hc_pre_block_torch(
                        h_chunk[i0:i1].to(dev),
                        fhc["hc_norm"],
                        fhc["mix_down"],
                        fhc["mix_up"],
                        None,
                        cfg.hc_count,
                        cfg.rms_norm_eps,
                    )
                    xf64 = xf.reshape(-1, hidden).to(torch.float64)
                    h_head.add_(xf64.T @ xf64)
        h_head = 0.5 * (h_head + h_head.T)
        h_diag_head = torch.clamp(torch.diagonal(h_head).float() / float(max(1, total_calib_toks)), min=1e-12)

        w_head_name = "lm_head.weight" if src.has_tensor("lm_head.weight") else "embed_tokens.weight"
        w_head_cpu = src.read_tensor_torch(w_head_name, device="cpu", dtype=torch.bfloat16)
        vocab_size = int(w_head_cpu.shape[0])

        head_tier = str(policy["head_tier"])
        if head_tier == "zipf_t8_t4":
            t8_rows = int(policy["head_t8_rows"])
            vocab_perm = build_qwen4_zipf_head_perm(token_counts, vocab_size=vocab_size, t8_rows=t8_rows)
            perm_t = torch.tensor(vocab_perm, dtype=torch.long)
            w_head_ordered = w_head_cpu[perm_t].contiguous()
            del w_head_cpu
        else:
            t8_rows = vocab_size
            vocab_perm = None
            w_head_ordered = w_head_cpu

        # Compute shared lm_head equilibration su_head [H] across sample/all rows without VRAM spike.
        w_sq_acc = torch.zeros((hidden,), device=dev, dtype=torch.float64)
        w_max_acc = torch.zeros((hidden,), device=dev, dtype=torch.float64)
        for r0 in range(0, vocab_size, head_chunk_rows):
            r1 = min(r0 + head_chunk_rows, vocab_size)
            wb = w_head_ordered[r0:r1].to(device=dev, dtype=torch.float64)
            w_sq_acc.add_((wb * wb).sum(dim=0))
            w_max_acc = torch.maximum(w_max_acc, wb.abs().amax(dim=0))
        hd64 = h_diag_head.to(torch.float64)
        if eq_mode == "heq":
            raw_mag = torch.pow(torch.clamp(w_sq_acc / float(max(1, vocab_size)), min=1e-12) / hd64, eq_alpha)
        else:
            raw_mag = torch.pow(torch.clamp(w_max_acc, min=1e-12) / torch.sqrt(hd64), eq_alpha)
        from .rotation import tensor_signs_torch

        log_m = torch.log(torch.clamp(raw_mag, min=1e-12)).mean()
        mag = torch.clamp(raw_mag / torch.exp(log_m), min=0.1, max=10.0)
        signs_h = tensor_signs_torch("lm_head", hidden, device=dev, dtype=torch.float64)
        su_head_base = (mag * signs_h).to(torch.float32).to(torch.float16)
        bad_su = (~torch.isfinite(su_head_base)) | (su_head_base.abs().float() < MIN_SCALE_F16)
        if bool(torch.any(bad_su).item()):
            su_head_base = torch.where(bad_su, signs_h.to(torch.float16), su_head_base)

        su_h64 = su_head_base.to(torch.float64)
        su_h_inv = 1.0 / su_h64
        h_head_sc = h_head * (su_h64[:, None] * su_h64[None, :])
        h_head_rot = full_row_rotate_torch(full_row_rotate_torch(h_head_sc).T).T

        q_head_all = torch.empty((vocab_size, hidden), device="cpu", dtype=torch.int8)
        s_head_all = torch.empty((vocab_size,), device="cpu", dtype=torch.float16)
        a_head = torch.zeros((hidden, hidden), device=dev, dtype=torch.float64)
        b_head = torch.zeros((hidden,), device=dev, dtype=torch.float64)

        # Quantize T8 split [0..t8_rows) and (for Zipf) T4 split [t8_rows..vocab_size) in chunks.
        splits = [(0, t8_rows, "t8")]
        if t8_rows < vocab_size:
            splits.append((t8_rows, vocab_size, "t4"))

        head_precomp_h = _prepare_gptq_matrix_hessian_torch(h_head_rot, device=dev)
        for sp_start, sp_end, sp_tier in splits:
            cd_sp = cd_map.get(sp_tier, 1)
            for r0 in range(sp_start, sp_end, head_chunk_rows):
                r1 = min(r0 + head_chunk_rows, sp_end)
                wb32 = w_head_ordered[r0:r1].to(device=dev, dtype=torch.float32)
                w_rot = full_row_rotate_torch(wb32 * su_h_inv.to(torch.float32).unsqueeze(0))
                qb, sb = gptq_quantize_matrix_torch(
                    w_rot, h_head_rot, sp_tier, cd_iters=cd_sp, precomputed_h=head_precomp_h
                )
                mb32 = full_row_inv_rotate_torch(qb.to(torch.float32) + 0.5) * sb.to(torch.float32).unsqueeze(1)
                a_head.add_((mb32.T @ mb32).to(torch.float64) * h_head)
                b_head.add_(((mb32.T @ wb32).to(torch.float64) * h_head).sum(dim=1))
                q_head_all[r0:r1].copy_(qb.to("cpu"))
                s_head_all[r0:r1].copy_(sb.to("cpu"))
                del wb32, w_rot, qb, sb, mb32

        best_su_head, eta_head, _ = _solve_quadratic_su_polish_torch(a_head, b_head, su_head_base)
        del a_head, b_head

        # Strictly monotonic per-row F16 hrq_s refit for lm_head under best_su_head (1-GEMM FP32 + FP64 check)!
        u_h_fin32 = best_su_head.to(torch.float32).unsqueeze(0)
        h_head_scale = torch.clamp(torch.diagonal(h_head).mean(), min=1e-12)
        h_head_norm32 = (h_head / h_head_scale).to(torch.float32)
        for r0 in range(0, vocab_size, head_chunk_rows):
            r1 = min(r0 + head_chunk_rows, vocab_size)
            wb32 = w_head_ordered[r0:r1].to(device=dev, dtype=torch.float32)
            qb32 = q_head_all[r0:r1].to(device=dev, dtype=torch.float32)
            s_cur = s_head_all[r0:r1].to(device=dev, dtype=torch.float16)
            zb = full_row_inv_rotate_torch(qb32 + 0.5) * u_h_fin32
            zh = zb @ h_head_norm32
            num64 = (wb32 * zh).sum(dim=1).to(torch.float64)
            den64 = torch.clamp((zb * zh).sum(dim=1).to(torch.float64), min=1e-18)
            s_cur64 = s_cur.to(torch.float64)
            s_cand = torch.clamp((num64 / den64).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
            sc64 = s_cand.to(torch.float64)
            l_cur = s_cur64 * (s_cur64 * den64 - 2.0 * num64)
            l_new = sc64 * (sc64 * den64 - 2.0 * num64)
            s_fin = torch.where(l_new < l_cur, s_cand, s_cur)
            s_head_all[r0:r1].copy_(s_fin.to("cpu"))
            del wb32, qb32, zb, zh

        if head_tier == "zipf_t8_t4":
            assert vocab_perm is not None
            head_entry: Dict[str, Any] = {
                "hrq_w_t8": q_head_all[:t8_rows].contiguous(),
                "hrq_s_t8": s_head_all[:t8_rows].contiguous(),
                "hrq_w_t4": pack_i4_le_torch(q_head_all[t8_rows:]).to("cpu").contiguous(),
                "hrq_s_t4": s_head_all[t8_rows:].contiguous(),
                "hrq_su": best_su_head.to("cpu").contiguous(),
                "hrq_vocab_perm": torch.tensor(vocab_perm, dtype=torch.int64),
            }
        else:
            head_entry = {
                "hrq_w": q_head_all.contiguous(),
                "hrq_s": s_head_all.contiguous(),
                "hrq_su": best_su_head.to("cpu").contiguous(),
            }
        head_bundle = {
            "final_hc": {k: v.to("cpu").contiguous() for k, v in fhc.items()},
            "head": head_entry,
            "head_su_eta": eta_head,
        }
        save_layer_checkpoint_atomic(head_ckpt_path, head_bundle)
        del w_head_ordered, q_head_all, s_head_all, h_head, fhc
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        _log(f"SAVED head checkpoint (tier={head_tier}, su_eta={eta_head})")

    del h_chunks, ple_calib_chunks
    gc.collect()

    # 6. Export sharded hrnax-v6 pack via qwen4_pack.py & verify SHA256SUMS.txt + headers!
    _log(f"exporting sharded hrnax-v6 pack -> {out_root}")
    embed_loaded = torch.load(embed_ckpt_path, map_location="cpu", weights_only=True)

    def _stream_layers() -> Any:
        for l_idx in range(n_layers):
            ld = torch.load(ckpt_root / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)
            yield l_idx, ld
            del ld

    export_rep = export_qwen4_hrnax_v6_pack(
        out_root,
        config=cfg,
        quantization_config=qcfg,
        embed_entry=embed_loaded,
        final_hc=head_bundle["final_hc"],
        head_entry=head_bundle["head"],
        layer_iter=_stream_layers(),
        base_config=src.raw_config,
        aux_source_dir=model_dir,
    )
    del embed_loaded, head_bundle
    integrity = verify_qwen4_v6_pack_integrity(out_root)
    _log(
        f"EXPORTED pack: {export_rep['shards']} shards, {export_rep['tensors']} tensors, "
        f"{export_rep['total_gib']:.3f} GiB (SHA256 verified={integrity['verified_files']} files)"
    )

    # 7. Blind sealed_256 evaluation against sealed_256_teacher.pt (if provided).
    sealed_eval: Optional[Dict[str, Any]] = None
    if sealed_ids is not None and sealed_teacher_pt is not None and Path(sealed_teacher_pt).is_file():
        _log(f"evaluating exported pack on blind sealed_{n_sealed} against {sealed_teacher_pt}")
        sealed_teacher = torch.load(sealed_teacher_pt, map_location="cpu", weights_only=True)
        sealed_eval = eval_hrnax_v6_pack_streaming_torch(
            out_root,
            sealed_ids,
            ple_sealed_q8,
            sealed_teacher,
            device=device,
            batch_size=batch_size,
            logit_batch_size=logit_batch_size,
            score_mask=sealed_score_mask,
        )
        _log(
            f"SEALED_{n_sealed} PTQ RESULT: kl={sealed_eval['kl']:.6f} "
            f"(med={sealed_eval.get('med_kl', 0.0):.6f}), top1={sealed_eval['top1']:.4f}, "
            f"ce={sealed_eval.get('ce', 0.0):.4f} (ppl={sealed_eval.get('ppl', 0.0):.3f})"
        )

    report = {
        "sku": policy["sku"],
        "out_pack_dir": str(out_root),
        "ckpt_dir": str(ckpt_root),
        "policy": policy,
        "avg_bpw": ptq_plan["avg_bpw"],
        "total_moe_gib": ptq_plan["total_moe_gib"],
        "token_share_ge_t6": ptq_plan["token_share_ge_t6"],
        "export": export_rep,
        "integrity": integrity,
        "sealed_eval": sealed_eval,
        "layers": layer_reports,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
    }
    atomic_write_json(ckpt_root / "ptq_report.json", report)
    if report_out is not None:
        atomic_write_json(report_out, report)
    _log(f"PTQ COMPLETE in {report['elapsed_sec']:.1f}s")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B hrnax-v6 GPU Sequential 2-Stage PTQ Cook Runner.")
    ap.add_argument("--run-gpu", action="store_true", help="Execute sequential L0->L39 2-stage GPU PTQ cook")
    ap.add_argument("--sku", default="q1-128g", choices=("q1-128g", "s1-32g", "q1-dl1", "q1", "s1"))
    ap.add_argument("--model-dir", help="BF16 text-core safetensors directory")
    ap.add_argument("--calib-jsonl", help="Disjoint calib_512.jsonl token corpus")
    ap.add_argument("--sealed-jsonl", help="Optional blind sealed_256.jsonl for final PTQ eval")
    ap.add_argument("--ple-cache-dir", help="Directory containing ple_q8.safetensors (or direct path)")
    ap.add_argument("--gate-g1-locks", help="Path to Gate G1 gate_g1_locks.json")
    ap.add_argument("--calib-scan-json", help="Path to Gate G1 calib_512_scan.json")
    ap.add_argument("--calib-hdiag-pt", help="Optional path to calib_512_hdiag.pt")
    ap.add_argument("--sealed-teacher-pt", help="Optional path to sealed_256_teacher.pt")
    ap.add_argument("--ckpt-dir", help="Crash-resumable per-layer checkpoint directory")
    ap.add_argument("--out-pack-dir", help="Output sharded hrnax-v6 pack directory")
    ap.add_argument("--report-out", help="Optional atomic JSON report output path")
    ap.add_argument("--moe-cap-gib", type=float, default=None, help="Override MoE weight budget in GiB")
    ap.add_argument("--deltanet-tier", choices=("bf16", "t8"), default=None)
    ap.add_argument("--allow-t5", action="store_true", default=None)
    ap.add_argument("--no-t5", dest="allow_t5", action="store_false")
    ap.add_argument("--gha-iters-t4", type=int, default=12)
    ap.add_argument("--cd-iters-t4", type=int, default=2)
    ap.add_argument("--cd-iters-hi", type=int, default=1)
    ap.add_argument("--macro-seqs", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--logit-batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--t4-codec",
        choices=(
            "t4",
            "dl1_4b",
            "dl1_3b",
            "dl1_2b",
            "dl1_2.5b",
            "dl1_3b_fast",
            "dl1_3.5b",
            "dl1_4b_t12",
            "dl1_4b_l13",
            "dl1_4.5b",
        ),
        default="t4",
    )
    ap.add_argument(
        "--t3-codec",
        choices=("dl1_3b", "dl1_3b_fast", "dl1_2b", "dl1_2.5b", "dl1_3.5b"),
        default=None,
    )
    ap.add_argument("--dl1-lookahead", type=int, default=6)
    ap.add_argument("--dl1-passes", type=int, default=2)
    ap.add_argument("--dl1-cd-iters", type=int, default=2)
    ap.add_argument("--asymmetric-gu-dn", dest="asymmetric_gu_dn", action="store_true", default=None)
    ap.add_argument("--symmetric-gu-dn", dest="asymmetric_gu_dn", action="store_false")
    ap.add_argument("--normalize-layers", action="store_true", default=False)
    ap.add_argument("--early-floor-layers", type=str, default=None, help="Comma-separated early layers to keep >= T6")
    ap.add_argument("--dn-gu-kl-ratio", type=float, default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    if args.run_gpu:
        for req in ("model_dir", "calib_jsonl", "ple_cache_dir", "ckpt_dir", "out_pack_dir"):
            if not getattr(args, req):
                ap.error(f"--run-gpu requires --{req.replace('_', '-')}")
        early_layers = (
            tuple(int(x.strip()) for x in args.early_floor_layers.split(",") if x.strip())
            if args.early_floor_layers
            else None
        )
        rep = run_qwen4_ptq_gpu(
            model_dir=args.model_dir,
            calib_jsonl=args.calib_jsonl,
            ple_cache_dir=args.ple_cache_dir,
            ckpt_dir=args.ckpt_dir,
            out_pack_dir=args.out_pack_dir,
            sku=args.sku,
            gate_g1_locks_json=args.gate_g1_locks,
            calib_scan_json=args.calib_scan_json,
            calib_hdiag_pt=args.calib_hdiag_pt,
            sealed_jsonl=args.sealed_jsonl,
            sealed_teacher_pt=args.sealed_teacher_pt,
            report_out=args.report_out,
            moe_cap_gib=args.moe_cap_gib,
            deltanet_tier_override=args.deltanet_tier,
            allow_t5_override=args.allow_t5,
            gha_iters_t4=args.gha_iters_t4,
            cd_iters_t4=args.cd_iters_t4,
            cd_iters_hi=args.cd_iters_hi,
            macro_seqs=args.macro_seqs,
            batch_size=args.batch_size,
            logit_batch_size=args.logit_batch_size,
            resume=not args.no_resume,
            device=args.device,
            t4_codec=args.t4_codec,
            t3_codec=args.t3_codec,
            dl1_lookahead=args.dl1_lookahead,
            dl1_passes=args.dl1_passes,
            dl1_cd_iters=args.dl1_cd_iters,
            asymmetric_gu_dn_override=args.asymmetric_gu_dn,
            normalize_layers=args.normalize_layers,
            early_floor_layers_override=early_layers,
            dn_gu_kl_ratio_override=args.dn_gu_kl_ratio,
        )
        print(
            json.dumps(
                {
                    "sku": rep["sku"],
                    "avg_bpw": rep["avg_bpw"],
                    "total_moe_gib": rep["total_moe_gib"],
                    "sealed_eval": rep["sealed_eval"],
                    "out_pack_dir": rep["out_pack_dir"],
                },
                indent=2,
            )
        )
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
