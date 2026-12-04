"""Qwen4-35B-A3B `hrnax-v6` PTQ primitives: bit-exact `T6` (`4*q_hi + q_lo`), global Zipf Lagrange
rate-distortion expert tier allocator with tail-layer floor (`L38-39 >= T6`), Zipf `248K` head
permutation builder, and GPU-batched `L0 -> L39` sequential PTQ (`GHA + FP64 Cholesky GPTQ + CD`).

Matches `crates/hrnax-ref/src/quant.rs` bit-for-bit on `T6`, `T4`, `T8`, and `INT8 block_128` embed.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from .qwen4_source import QWEN4_SPECIAL_TOKEN_START, QWEN4_VOCAB_SIZE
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
DEFAULT_TIER_MSE_PROXIES: Dict[str, float] = {
    "t4": 0.135**2,
    "t5": 0.073**2,
    "t6": 0.0385**2,
    "t8": 0.0095**2,
}
TIER_BITS: Dict[str, int] = {"t4": 4, "t5": 5, "t6": 6, "t8": 8}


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
) -> Dict[str, Any]:
    """Exact lower-convex-hull MCKP rate-distortion allocator with SwiGLU-Jacobian tempering.

    Supports both 3-tier `("t4", "t6", "t8")` and optional Gate G1 4-tier `("t4", "t5", "t6", "t8")`,
    as well as symmetric (`gu == dn`) or independent (`asymmetric=True`) `gate_up` vs `down` tiers,
    while strictly enforcing `>= T6` on the last `tail_floor_layers` (`L38, L39`) and `early_floor_layers`.
    """
    import heapq

    tiers_sorted = sorted(allowed_tiers, key=lambda t: TIER_BITS[t])
    mse_map = dict(DEFAULT_TIER_MSE_PROXIES if tier_mse_proxies is None else tier_mse_proxies)
    n_layers = len(sensitivities_gu)
    if n_layers == 0 or len(sensitivities_dn) != n_layers:
        raise ValueError("invalid sensitivity dimensions")
    n_experts = len(sensitivities_gu[0])

    # Temper all sensitivities globally so cold experts never starve into KL tails.
    flat_gu = [float(sensitivities_gu[l][e]) for l in range(n_layers) for e in range(n_experts)]
    flat_dn = [float(sensitivities_dn[l][e]) for l in range(n_layers) for e in range(n_experts)]
    t_gu = temper_sensitivities(flat_gu, power=temper_power, median_floor_frac=median_floor_frac)
    t_dn = temper_sensitivities(flat_dn, power=temper_power, median_floor_frac=median_floor_frac)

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
        min_bits = 6 if l in floor_set else TIER_BITS[tiers_sorted[0]]
        elig = [t for t in tiers_sorted if TIER_BITS[t] >= min_bits]
        if not elig:
            elig = [tiers_sorted[-1]]
        for e in range(n_experts):
            idx = l * n_experts + e
            if asymmetric:
                gu_w = 2 * hidden * inter
                dn_w = hidden * inter
                ch_gu = [((gu_w * TIER_BITS[t]) // 8, t_gu[idx] * mse_map[t], t) for t in elig]
                ch_dn = [((dn_w * TIER_BITS[t]) // 8, t_dn[idx] * mse_map[t], t) for t in elig]
                items.append((l, e, "gu", _lower_convex_hull(ch_gu)))
                items.append((l, e, "dn", _lower_convex_hull(ch_dn)))
            else:
                tot_w = 3 * hidden * inter
                s_comb = t_gu[idx] + t_dn[idx]
                ch = [((tot_w * TIER_BITS[t]) // 8, s_comb * mse_map[t], t) for t in elig]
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
            {t: sum(1 for x in row if x == t) for t in ("t8", "t6", "t5", "t4")}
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


def gptq_quantize_matrix_torch(
    w: Any,
    hessian: Any,
    tier: str,
    damp: float = 0.01,
    kish_neff: Optional[float] = None,
    block_size: int = 128,
    cd_iters: int = 1,
) -> Tuple[Any, Any]:
    """FP64 Cholesky-damped GPTQ/LDLQ (with Kish `n_eff` damping) + closed-form F16 scale refit
    + Hessian CD for `T8`/`T6`/`T5`/`T4`.

    Args:
        w: Rotated weight matrix `[N, K]` (float32/float64 on GPU or CPU).
        hessian: Input `g^2`-weighted Gram matrix `sum_t g_t^2 x_t x_t^T` (`[K, K]`).
        tier: `"t8"`, `"t6"`, `"t5"`, or `"t4"`.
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
    eff_damp = kish_adapted_damp(damp, kish_neff=kish_neff)

    dev = w.device
    wf = w.to(dtype=torch.float64).clone()
    n, k = wf.shape
    h = hessian.to(device=dev, dtype=torch.float64).clone()
    diag = torch.diagonal(h)
    pos_diag = diag[diag > 0.0]
    mean_diag = torch.clamp(pos_diag.mean() if pos_diag.numel() > 0 else torch.tensor(1.0, device=dev, dtype=torch.float64), min=1e-12)
    dead = diag <= 0.0
    if torch.any(dead):
        # Never zero out weights in Hadamard-rotated space (zeroing one rotated coordinate corrupts all
        # input channels); instead regularize dead Hessian diagonals to `mean_diag` -> clean RTN fallback.
        h[dead, dead] = mean_diag
    h.diagonal().add_(eff_damp * mean_diag)

    # Compute upper-triangular Cholesky inverse L^{-T} with escalating damping guard.
    h_inv = None
    for scale_d in (1.0, 2.0, 5.0, 10.0, 50.0):
        try:
            h_try = h.clone()
            if scale_d > 1.0:
                h_try.diagonal().add_((scale_d - 1.0) * eff_damp * mean_diag)
            chol = torch.linalg.cholesky(h_try)
            h_inv = torch.cholesky_inverse(chol)
            h_inv = torch.linalg.cholesky(h_inv, upper=True)
            break
        except RuntimeError:
            continue
    if h_inv is None:
        h_inv = torch.eye(k, device=dev, dtype=torch.float64)

    # Initial per-row F16 scale.
    row_max = wf.abs().amax(dim=1)
    s_raw = torch.where(row_max == 0.0, torch.ones_like(row_max), row_max / max_level)
    s_f16 = torch.clamp(s_raw.to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
    s64 = s_f16.to(torch.float64)

    q_out = torch.empty((n, k), device=dev, dtype=torch.int8)
    for b0 in range(0, k, block_size):
        b1 = min(b0 + block_size, k)
        w_blk = wf[:, b0:b1].clone()
        err_blk = torch.zeros_like(w_blk)
        hi_blk = h_inv[b0:b1, b0:b1]
        for j in range(b1 - b0):
            col = w_blk[:, j]
            d_jj = torch.clamp(hi_blk[j, j], min=1e-12)
            qj = torch.clamp(torch.floor(col / s64), q_min, q_max)
            q_out[:, b0 + j] = qj.to(torch.int8)
            w_hat = s64 * (qj + 0.5)
            err = (col - w_hat) / d_jj
            err_blk[:, j] = err
            if j + 1 < (b1 - b0):
                w_blk[:, j + 1 :] -= err.unsqueeze(1) * hi_blk[j, j + 1 :].unsqueeze(0)
        if b1 < k:
            wf[:, b1:] -= err_blk @ h_inv[b0:b1, b1:]

    # Closed-form F16 scale refit minimizing Hessian-weighted residual + optional Hessian CD passes.
    w_orig = w.to(dtype=torch.float64)
    for _ in range(max(0, int(cd_iters))):
        qf = q_out.to(torch.float64) + 0.5
        qh = qf @ h
        num = (w_orig * qh).sum(dim=1)
        den = torch.clamp((qf * qh).sum(dim=1), min=1e-18)
        s_new = torch.where(row_max == 0.0, s64, torch.clamp(num / den, min=MIN_SCALE_F16))
        s_f16 = s_new.to(torch.float32).to(torch.float16)
        s64 = s_f16.to(torch.float64)
        # Single-pass exact coordinate descent over columns.
        residual = w_orig - s64.unsqueeze(1) * (q_out.to(torch.float64) + 0.5)
        grad = residual @ h  # [N, K]
        h_d = torch.clamp(torch.diagonal(h), min=1e-12)
        for j in range(k):
            q_cur = q_out[:, j].to(torch.float64)
            delta_w = grad[:, j] / h_d[j]
            w_target = s64 * (q_cur + 0.5) + delta_w
            q_new = torch.clamp(torch.floor(w_target / s64), q_min, q_max)
            changed = q_new != q_cur
            if torch.any(changed):
                dw = s64 * (q_new - q_cur)
                q_out[:, j] = q_new.to(torch.int8)
                grad -= dw.unsqueeze(1) * h[j : j + 1, :]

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
