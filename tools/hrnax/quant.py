"""Mid-riser symmetric quantization (`T8`, `T4`), SmoothQuant input-group balancing,
optimal per-row Gaussian clip-ratio search, Cholesky-damped GPTQ/LDLQ error diffusion,
and exact sub-byte packing matching `crates/hrnax-ref/src/quant.rs` byte-for-byte.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .rotation import (
    DEFAULT_SIGN_SEED,
    full_row_inv_rotate_torch,
    full_row_rotate_np,
    full_row_rotate_py,
    full_row_rotate_torch,
    tensor_signs_np,
    tensor_signs_torch,
)

MIN_SCALE_F16_BITS = 0x068E
MIN_SCALE_F16 = struct.unpack("<e", struct.pack("<H", MIN_SCALE_F16_BITS))[0]


# ---------------------------------------------------------------------------
# Pure-Python stdlib oracle (zero deps; bit-identical to `crates/hrnax-ref`)
# ---------------------------------------------------------------------------


def f16_round_py(v: float) -> float:
    """Round f64 -> f32 -> IEEE-754 binary16 and decode back to float."""
    v32 = struct.unpack("<f", struct.pack("<f", float(v)))[0]
    try:
        raw = struct.pack("<e", v32)
    except OverflowError:
        return math.copysign(math.inf, v32)
    return struct.unpack("<e", raw)[0]


def encode_f16_le_py(vals: Sequence[float]) -> bytes:
    """Encode sequence of floats as little-endian IEEE-754 F16 bytes."""
    parts = []
    for v in vals:
        v32 = struct.unpack("<f", struct.pack("<f", float(v)))[0]
        try:
            parts.append(struct.pack("<e", v32))
        except OverflowError:
            bits = 0xFC00 if math.copysign(1.0, v32) < 0.0 else 0x7C00
            parts.append(struct.pack("<H", bits))
    return b"".join(parts)


def decode_f16_le_py(raw: bytes) -> List[float]:
    if len(raw) % 2 != 0:
        raise ValueError("F16 byte length must be even")
    return [struct.unpack("<e", raw[i : i + 2])[0] for i in range(0, len(raw), 2)]


def _sanitize_scale_f16_py(raw: float) -> float:
    if not math.isfinite(raw) or raw <= 0.0:
        return MIN_SCALE_F16
    s = f16_round_py(raw)
    if not math.isfinite(s) or s <= 0.0:
        return MIN_SCALE_F16
    return s


def mid_riser_quant_scalar_py(v: float, scale: float, q_min: int, q_max: int) -> int:
    q = math.floor(v / scale)
    if q < q_min:
        return q_min
    if q > q_max:
        return q_max
    return int(q)


def quantize_row_i8_py(w: Sequence[float], n: int, k: int) -> Tuple[List[int], List[float]]:
    if len(w) != n * k:
        raise ValueError("shape mismatch in quantize_row_i8_py")
    qs: List[int] = []
    scales: List[float] = []
    for r in range(n):
        row = w[r * k : (r + 1) * k]
        max_abs = max((abs(v) for v in row), default=0.0)
        s = _sanitize_scale_f16_py(1.0 if max_abs == 0.0 else max_abs / 127.5)
        scales.append(s)
        for v in row:
            qs.append(mid_riser_quant_scalar_py(v, s, -128, 127))
    return qs, scales


def quantize_row_i4_py(w: Sequence[float], n: int, k: int) -> Tuple[List[int], List[float]]:
    if len(w) != n * k:
        raise ValueError("shape mismatch in quantize_row_i4_py")
    qs: List[int] = []
    scales: List[float] = []
    for r in range(n):
        row = w[r * k : (r + 1) * k]
        max_abs = max((abs(v) for v in row), default=0.0)
        s = _sanitize_scale_f16_py(1.0 if max_abs == 0.0 else max_abs / 7.5)
        scales.append(s)
        for v in row:
            qs.append(mid_riser_quant_scalar_py(v, s, -8, 7))
    return qs, scales


def quantize_row_i4_clipped_py(
    w: Sequence[float],
    h_diag: Optional[Sequence[float]],
    n: int,
    k: int,
    clip_steps: int = 36,
    clip_min: float = 0.65,
) -> Tuple[List[int], List[float]]:
    if len(w) != n * k:
        raise ValueError("shape mismatch in quantize_row_i4_clipped_py")
    if h_diag is not None and len(h_diag) != k:
        raise ValueError("h_diag length mismatch")
    qs: List[int] = []
    scales: List[float] = []
    denom = float(clip_steps - 1) if clip_steps > 1 else 1.0
    for r in range(n):
        row = w[r * k : (r + 1) * k]
        max_abs = max((abs(v) for v in row), default=0.0)
        if max_abs == 0.0:
            scales.append(_sanitize_scale_f16_py(1.0))
            qs.extend([0] * k)
            continue
        best_s = _sanitize_scale_f16_py(max_abs / 7.5)
        best_err = math.inf
        for step in range(clip_steps):
            ratio = 1.0 if clip_steps == 1 else clip_min + (1.0 - clip_min) * (step / denom)
            cand = _sanitize_scale_f16_py((max_abs * ratio) / 7.5)
            err = 0.0
            if h_diag is not None:
                for v, hk in zip(row, h_diag):
                    q = mid_riser_quant_scalar_py(v, cand, -8, 7)
                    d = v - cand * (q + 0.5)
                    err += hk * d * d
            else:
                for v in row:
                    q = mid_riser_quant_scalar_py(v, cand, -8, 7)
                    d = v - cand * (q + 0.5)
                    err += d * d
            if err < best_err:
                best_err = err
                best_s = cand
        scales.append(best_s)
        for v in row:
            qs.append(mid_riser_quant_scalar_py(v, best_s, -8, 7))
    return qs, scales


def pack_i4_le_py(qs: Sequence[int]) -> bytes:
    """Pack signed 4-bit two's-complement ints (-8..7), 2 per byte (lo=even, hi=odd)."""
    if len(qs) % 2 != 0:
        raise ValueError("pack_i4_le requires even length")
    out = bytearray(len(qs) // 2)
    for i in range(0, len(qs), 2):
        q0, q1 = int(qs[i]), int(qs[i + 1])
        if not (-8 <= q0 <= 7 and -8 <= q1 <= 7):
            raise ValueError(f"out of int4 range: ({q0}, {q1})")
        out[i >> 1] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
    return bytes(out)


def unpack_i4_le_py(raw: bytes) -> List[int]:
    out: List[int] = []
    for b in raw:
        lo = b & 0x0F
        hi = (b >> 4) & 0x0F
        out.append(lo - 16 if lo >= 8 else lo)
        out.append(hi - 16 if hi >= 8 else hi)
    return out


def pack_u2_le_py(qs: Sequence[int]) -> bytes:
    if len(qs) % 4 != 0:
        raise ValueError("pack_u2_le requires length divisible by 4")
    out = bytearray(len(qs) // 4)
    for i in range(0, len(qs), 4):
        a, b, c, d = int(qs[i]), int(qs[i + 1]), int(qs[i + 2]), int(qs[i + 3])
        if not (0 <= a <= 3 and 0 <= b <= 3 and 0 <= c <= 3 and 0 <= d <= 3):
            raise ValueError(f"out of uint2 range: {(a, b, c, d)}")
        out[i >> 2] = a | (b << 2) | (c << 4) | (d << 6)
    return bytes(out)


def unpack_u2_le_py(raw: bytes) -> List[int]:
    out: List[int] = []
    for b in raw:
        out.append(b & 3)
        out.append((b >> 2) & 3)
        out.append((b >> 4) & 3)
        out.append((b >> 6) & 3)
    return out


def dequant_row_i8_py(q: Sequence[int], scales: Sequence[float], n: int, k: int) -> List[float]:
    out: List[float] = []
    for r in range(n):
        s = float(scales[r])
        base = r * k
        for c in range(k):
            out.append(s * (float(q[base + c]) + 0.5))
    return out


def dequant_row_i4_py(packed: bytes, scales: Sequence[float], n: int, k: int) -> List[float]:
    return dequant_row_i8_py(unpack_i4_le_py(packed), scales, n, k)


def matmul_row_f64_py(
    x_rot: Sequence[float],
    q: Sequence[int],
    scales: Sequence[float],
    m: int,
    n: int,
    k: int,
) -> List[float]:
    out = [0.0] * (m * n)
    for r in range(m):
        xr = x_rot[r * k : (r + 1) * k]
        for col in range(n):
            qr = q[col * k : (col + 1) * k]
            dot = sum(xr[i] * (float(qr[i]) + 0.5) for i in range(k))
            out[r * n + col] = float(scales[col]) * dot
    return out


# ---------------------------------------------------------------------------
# Vectorized NumPy backend (fast CPU PTQ, verified locally without PyTorch)
# ---------------------------------------------------------------------------


def sanitize_scales_f16_np(raw):
    import numpy as np

    arr = np.asarray(raw, dtype=np.float64)
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, MIN_SCALE_F16)
    f16 = arr.astype(np.float32).astype(np.float16)
    f64 = f16.astype(np.float64)
    bad = (~np.isfinite(f64)) | (f64 <= 0.0)
    if np.any(bad):
        f16 = np.where(bad, np.float16(MIN_SCALE_F16), f16)
    return f16


def pack_i4_le_np(q):
    """Pack int8 array `[..., K]` with values in `[-8, 7]` into uint8 `[..., K // 2]`."""
    import numpy as np

    arr = np.asarray(q, dtype=np.int8)
    if arr.shape[-1] % 2 != 0:
        raise ValueError(f"pack_i4_le_np requires even last dim, got {arr.shape}")
    if arr.size > 0 and (int(arr.min()) < -8 or int(arr.max()) > 7):
        raise ValueError("int4 values out of range [-8, 7]")
    u = arr.view(np.uint8) & np.uint8(0x0F)
    lo = u[..., 0::2]
    hi = u[..., 1::2]
    return (lo | (hi << np.uint8(4))).astype(np.uint8, copy=False)


def unpack_i4_le_np(packed):
    """Unpack uint8 array `[..., K // 2]` into signed int8 `[..., K]` in `[-8, 7]`."""
    import numpy as np

    u = np.asarray(packed, dtype=np.uint8)
    lo = ((u & np.uint8(0x0F)).astype(np.int8) << np.int8(4)) >> np.int8(4)
    hi = ((u >> np.uint8(4)).astype(np.int8) << np.int8(4)) >> np.int8(4)
    out = np.empty((*u.shape[:-1], u.shape[-1] * 2), dtype=np.int8)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def dequant_hrnax_np(w_packed, scales_f16, bits: int, block_size: Optional[int] = None):
    """Dequantize packed HR-NAX weights (`bits in {4, 8}`, per-row or block-scaled) to float64."""
    import numpy as np

    q = unpack_i4_le_np(w_packed) if bits == 4 else np.asarray(w_packed, dtype=np.int8)
    s = np.asarray(scales_f16, dtype=np.float64)
    qf = q.astype(np.float64) + 0.5
    if block_size is None:
        return qf * s[..., None]
    k = q.shape[-1]
    nb = k // block_size
    return (qf.reshape(*q.shape[:-1], nb, block_size) * s[..., None]).reshape(q.shape)


def compute_smoothquant_su_inv_np(
    w_list: Sequence[Any],
    a_rms: Optional[Any],
    group_name: str,
    alpha: float = 0.5,
    seed: int = DEFAULT_SIGN_SEED,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
    eps: float = 1e-5,
):
    """Compute F16 `hrq_su` (= `su_inv = s_u^{-1}`, applied directly to activations in `rms_hfull`).

    Per `DESIGN-hrnax.md` §3.1 & §3.3:
      - `su[k] = clamp((w_rms[k] / max(a_rms[k], eps))^alpha, clamp_min, clamp_max) * sign[k]`
      - Stored `.hrq_su` is `su_inv_f16 = F16(1.0 / su)`.
      - Weights are multiplied by `su_exact = 1.0 / float64(su_inv_f16)` so `x_rot @ W_rot.T == x @ W.T`
        with zero F16 rounding mismatch between `su` and `su_inv`.
    """
    import numpy as np

    k = int(np.asarray(w_list[0]).shape[-1])
    signs = tensor_signs_np(group_name, k, seed=seed, dtype=np.float64)
    if alpha <= 0.0 or a_rms is None:
        su_inv_f16 = signs.astype(np.float16)
        su_exact = 1.0 / su_inv_f16.astype(np.float64)
        return su_inv_f16, su_exact

    w_rms = np.zeros(k, dtype=np.float64)
    for w in w_list:
        arr = np.asarray(w, dtype=np.float64).reshape(-1, k)
        cur = np.sqrt(np.mean(arr * arr, axis=0))
        w_rms = np.maximum(w_rms, cur)
    ar = np.maximum(np.asarray(a_rms, dtype=np.float64).reshape(k), eps)
    # Balance: when activation channel k is large (ar >> w_rms), shrink x by multiplying x by
    # su_inv = (w_rms / ar)^alpha < 1 and amplify W by su = (ar / w_rms)^alpha > 1.
    su_mag = np.clip(np.power(ar / np.maximum(w_rms, eps), alpha), clamp_min, clamp_max)
    su_inv_raw = signs / su_mag
    su_inv_f16 = su_inv_raw.astype(np.float32).astype(np.float16)
    # Guard against accidental underflow to 0.
    su_inv_f16 = np.where(su_inv_f16 == 0, (signs * 0.25).astype(np.float16), su_inv_f16)
    su_exact = 1.0 / su_inv_f16.astype(np.float64)
    return su_inv_f16, su_exact


def search_clipped_scales_np(
    w_rot,
    bits: int,
    h_diag=None,
    block_size: Optional[int] = None,
    clip_min: Optional[float] = None,
    clip_steps: Optional[int] = None,
):
    """Vectorized optimal Gaussian clip-ratio search returning F16 scales.

    Minimizes Hessian-diagonal weighted squared error `sum_k h_k * (w_k - s * (q_k + 0.5))^2`.
    """
    import numpy as np

    w = np.asarray(w_rot, dtype=np.float64)
    n, k = w.shape
    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1
    max_level = float(q_max) + 0.5
    if clip_min is None:
        clip_min = 0.65 if bits == 4 else 0.80
    if clip_steps is None:
        clip_steps = 36 if bits == 4 else 17

    if block_size is None:
        w_grp = w[:, None, :]  # [N, 1, K]
        nb = 1
        bs = k
    else:
        if k % block_size != 0:
            raise ValueError(f"k={k} not divisible by block_size={block_size}")
        nb = k // block_size
        bs = block_size
        w_grp = w.reshape(n, nb, bs)

    if h_diag is not None:
        h = np.asarray(h_diag, dtype=np.float64).reshape(1, nb, bs)
    else:
        h = None

    max_abs = np.max(np.abs(w_grp), axis=-1)  # [N, nb]
    zero_mask = max_abs == 0.0
    safe_max = np.where(zero_mask, max_level, max_abs)

    best_s = sanitize_scales_f16_np(safe_max / max_level).astype(np.float64)
    best_err = np.full((n, nb), np.inf, dtype=np.float64)

    ratios = (
        [1.0]
        if clip_steps <= 1
        else [clip_min + (1.0 - clip_min) * (i / float(clip_steps - 1)) for i in range(clip_steps)]
    )
    for ratio in ratios:
        cand_f16 = sanitize_scales_f16_np((safe_max * ratio) / max_level)
        cand = cand_f16.astype(np.float64)
        q = np.clip(np.floor(w_grp / cand[..., None]), q_min, q_max)
        diff = w_grp - cand[..., None] * (q + 0.5)
        if h is not None:
            err = np.sum(h * diff * diff, axis=-1)
        else:
            err = np.sum(diff * diff, axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, cand, best_s)

    best_s = np.where(zero_mask, 1.0, best_s)
    out = sanitize_scales_f16_np(best_s)
    return out[:, 0] if block_size is None else out


def _cholesky_h_inv_upper_np(h_rot, damp_ratio: float = 0.01):
    """Compute upper-triangular Cholesky factor `U` of `(H_rot + lambda*I)^{-1}` (`U.T @ U = H_d^{-1}`)."""
    import numpy as np

    h = np.asarray(h_rot, dtype=np.float64)
    h = 0.5 * (h + h.T)
    k = h.shape[0]
    diag = np.diag(h)
    mean_diag = float(np.mean(np.maximum(diag, 0.0)))
    if not math.isfinite(mean_diag) or mean_diag <= 1e-12:
        return np.eye(k, dtype=np.float64)

    eye = np.eye(k, dtype=np.float64)
    for mult in (1.0, 5.0, 25.0, 100.0, 1000.0):
        lam = max(damp_ratio * mult * mean_diag, 1e-6)
        h_d = h + lam * eye
        try:
            l_mat = np.linalg.cholesky(h_d)
            l_inv = np.linalg.solve(l_mat, eye)
            h_inv = l_inv.T @ l_inv
            h_inv = 0.5 * (h_inv + h_inv.T)
            u_upper = np.linalg.cholesky(h_inv).T
            return u_upper
        except np.linalg.LinAlgError:
            continue
    # Fallback to diagonal inverse if matrix is severely ill-conditioned.
    d_safe = np.maximum(diag, mean_diag * 0.1 + 1e-6)
    return np.diag(1.0 / np.sqrt(d_safe))


def _gptq_pass_np(w_rot, scales_f16, u_upper, bits: int, block_size: Optional[int], gptq_block: int = 128):
    import numpy as np

    w = np.array(w_rot, dtype=np.float64, copy=True)
    n, k = w.shape
    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1
    s_f64 = np.asarray(scales_f16, dtype=np.float64)
    q_out = np.empty((n, k), dtype=np.int8)

    for i1 in range(0, k, gptq_block):
        i2 = min(i1 + gptq_block, k)
        cnt = i2 - i1
        w_blk = w[:, i1:i2].copy()
        err_blk = np.zeros((n, cnt), dtype=np.float64)
        u_blk = u_upper[i1:i2, i1:i2]
        for j in range(cnt):
            col = i1 + j
            s_col = s_f64 if block_size is None else s_f64[:, col // block_size]
            w_col = w_blk[:, j]
            q_col = np.clip(np.floor(w_col / s_col), q_min, q_max)
            q_out[:, col] = q_col.astype(np.int8)
            w_hat = s_col * (q_col + 0.5)
            d = float(u_blk[j, j])
            err = (w_col - w_hat) / d
            err_blk[:, j] = err
            if j + 1 < cnt:
                w_blk[:, j + 1 :] -= err[:, None] * u_blk[j, j + 1 :][None, :]
        if i2 < k:
            w[:, i2:] -= err_blk @ u_upper[i1:i2, i2:]

    return q_out


def quantize_linear_hrnax_np(
    w_raw,
    su_inv_f16,
    h_raw=None,
    bits: int = 4,
    block_size: Optional[int] = None,
    damp_ratio: float = 0.01,
    use_gptq: bool = True,
    refit_scale: bool = True,
    clip_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Full HR-NAX quantization of one linear weight matrix `W [N, K]` in NumPy.

    Steps:
      1. Scale `W_s = W * (1 / float64(su_inv_f16))` and rotate `W_rot = full_row_rotate(W_s)`.
      2. If `h_raw [K, K]` is provided, transform `H_rot = Q diag(su_inv) H diag(su_inv) Q^T`.
      3. Optimal Gaussian clip-ratio search per row (or per block-128) rounded to `F16`.
      4. Cholesky-damped GPTQ / LDLQ error diffusion onto mid-riser `int8` or `int4`.
      5. Optional outer scale-refit pass (kept per row only where Hessian-weighted error strictly drops).
    """
    import numpy as np

    w = np.asarray(w_raw, dtype=np.float64)
    n, k = w.shape
    su_inv = np.asarray(su_inv_f16, dtype=np.float16)
    su_inv_f64 = su_inv.astype(np.float64)
    su_exact = 1.0 / su_inv_f64

    w_rot = full_row_rotate_np(w * su_exact[None, :])

    if h_raw is not None:
        h_mat = np.asarray(h_raw, dtype=np.float64)
        h_s = h_mat * (su_inv_f64[:, None] * su_inv_f64[None, :])
        # Q H_s Q^T: rotate rows -> H_s Q^T, transpose -> Q H_s, rotate rows -> Q H_s Q^T.
        h_rot = full_row_rotate_np(full_row_rotate_np(h_s).T)
        h_rot = 0.5 * (h_rot + h_rot.T)
        h_diag = np.maximum(np.diag(h_rot), 1e-12)
    else:
        h_rot = None
        h_diag = None

    scales_f16 = search_clipped_scales_np(
        w_rot, bits=bits, h_diag=h_diag, block_size=block_size, clip_steps=clip_steps
    )

    if use_gptq and h_rot is not None:
        u_upper = _cholesky_h_inv_upper_np(h_rot, damp_ratio=damp_ratio)
        q = _gptq_pass_np(w_rot, scales_f16, u_upper, bits=bits, block_size=block_size)

        if refit_scale and block_size is None:
            # Closed-form Hessian-weighted optimal scale for current q: s* = (u^T H w) / (u^T H u).
            u_mid = q.astype(np.float64) + 0.5
            uh = u_mid @ h_rot  # [N, K]
            num = np.sum(uh * w_rot, axis=1)
            den = np.sum(uh * u_mid, axis=1)
            valid = (den > 1e-18) & (num > 0.0)
            s_cand = np.where(valid, num / np.maximum(den, 1e-18), scales_f16.astype(np.float64))
            scales2_f16 = sanitize_scales_f16_np(s_cand)
            if not np.array_equal(scales2_f16, scales_f16):
                q2 = _gptq_pass_np(w_rot, scales2_f16, u_upper, bits=bits, block_size=None)
                d1 = w_rot - scales_f16.astype(np.float64)[:, None] * (q.astype(np.float64) + 0.5)
                d2 = w_rot - scales2_f16.astype(np.float64)[:, None] * (q2.astype(np.float64) + 0.5)
                e1 = np.sum((d1 @ h_rot) * d1, axis=1)
                e2 = np.sum((d2 @ h_rot) * d2, axis=1)
                keep2 = e2 < e1
                if np.any(keep2):
                    scales_f16 = np.where(keep2, scales2_f16, scales_f16)
                    q = np.where(keep2[:, None], q2, q)
    else:
        q_min = -(1 << (bits - 1))
        q_max = (1 << (bits - 1)) - 1
        s_f64 = scales_f16.astype(np.float64)
        if block_size is None:
            q = np.clip(np.floor(w_rot / s_f64[:, None]), q_min, q_max).astype(np.int8)
        else:
            nb = k // block_size
            w_grp = w_rot.reshape(n, nb, block_size)
            q = np.clip(np.floor(w_grp / s_f64[:, :, None]), q_min, q_max).reshape(n, k).astype(np.int8)

    w_stored = pack_i4_le_np(q) if bits == 4 else q
    return {
        "hrq_w": w_stored,
        "hrq_s": scales_f16,
        "q_i8": q,
        "w_rot": w_rot,
    }


def quantize_embed_int8_np(w_embed, block_size: int = 128) -> Tuple[Any, Any]:
    """Non-rotated block-128 symmetric mid-riser INT8 embedding ablation (`HR-O8`)."""
    import numpy as np

    w = np.asarray(w_embed, dtype=np.float64)
    vocab, hidden = w.shape
    if hidden % block_size != 0:
        raise ValueError(f"hidden={hidden} not divisible by block_size={block_size}")
    nb = hidden // block_size
    wg = w.reshape(vocab, nb, block_size)
    max_abs = np.max(np.abs(wg), axis=-1)
    s_raw = np.where(max_abs == 0.0, 1.0, max_abs / 127.5)
    s_f16 = sanitize_scales_f16_np(s_raw)
    s_f64 = s_f16.astype(np.float64)
    q = np.clip(np.floor(wg / s_f64[:, :, None]), -128, 127).reshape(vocab, hidden).astype(np.int8)
    return q, s_f16


# ---------------------------------------------------------------------------
# Vectorized PyTorch backend (GPU-accelerated for Colab / RTX 3090)
# ---------------------------------------------------------------------------


def sanitize_scales_f16_torch(raw):
    import torch

    t = raw.to(torch.float64)
    t = torch.where(torch.isfinite(t) & (t > 0.0), t, torch.full_like(t, MIN_SCALE_F16))
    f16 = t.to(torch.float32).to(torch.float16)
    f64 = f16.to(torch.float64)
    bad = (~torch.isfinite(f64)) | (f64 <= 0.0)
    if bad.any():
        f16 = torch.where(bad, torch.full_like(f16, MIN_SCALE_F16), f16)
    return f16


def pack_i4_le_torch(q):
    """Pack int8 tensor `[..., K]` (`[-8, 7]`) into uint8 `[..., K // 2]`."""
    import torch

    qi = q.to(torch.int8)
    u = qi.view(torch.uint8) & 0x0F
    return (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()


def unpack_i4_le_torch(packed):
    """Unpack uint8 tensor `[..., K // 2]` into signed int8 `[..., K]` (`[-8, 7]`)."""
    import torch

    u = packed.to(torch.uint8)
    lo = ((u & 0x0F).to(torch.int8) << 4) >> 4
    hi = ((u >> 4).to(torch.int8) << 4) >> 4
    out = torch.empty((*u.shape[:-1], u.shape[-1] * 2), dtype=torch.int8, device=u.device)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def dequant_hrnax_torch(w_packed, scales_f16, bits: int, block_size: Optional[int] = None, dtype=None):
    import torch

    dt = torch.float32 if dtype is None else dtype
    q = unpack_i4_le_torch(w_packed) if bits == 4 else w_packed.to(torch.int8)
    s = scales_f16.to(dt)
    qf = q.to(dt) + 0.5
    if block_size is None:
        return qf * s.unsqueeze(-1)
    k = q.shape[-1]
    nb = k // block_size
    return (qf.reshape(*q.shape[:-1], nb, block_size) * s.unsqueeze(-1)).reshape(q.shape)


def compute_smoothquant_su_inv_torch(
    w_list: Sequence[Any],
    a_rms: Optional[Any],
    group_name: str,
    alpha: float = 0.5,
    seed: int = DEFAULT_SIGN_SEED,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
    eps: float = 1e-5,
):
    import torch

    dev = w_list[0].device
    k = int(w_list[0].shape[-1])
    signs = tensor_signs_torch(group_name, k, seed=seed, device=dev, dtype=torch.float64)
    if alpha <= 0.0 or a_rms is None:
        su_inv_f16 = signs.to(torch.float16)
        return su_inv_f16, 1.0 / su_inv_f16.to(torch.float64)

    w_rms = torch.zeros(k, device=dev, dtype=torch.float64)
    for w in w_list:
        arr = w.to(torch.float64).reshape(-1, k)
        w_rms = torch.maximum(w_rms, torch.sqrt((arr * arr).mean(dim=0)))
    ar = torch.clamp(a_rms.to(device=dev, dtype=torch.float64).reshape(k), min=eps)
    su_mag = torch.clamp((ar / torch.clamp(w_rms, min=eps)).pow(alpha), clamp_min, clamp_max)
    su_inv_f16 = (signs / su_mag).to(torch.float32).to(torch.float16)
    su_inv_f16 = torch.where(su_inv_f16 == 0, (signs * 0.25).to(torch.float16), su_inv_f16)
    return su_inv_f16, 1.0 / su_inv_f16.to(torch.float64)


def optimize_gha_signs_batch_torch(
    w_raw_b,
    su_inv_f16_b,
    bits: int = 4,
    gha_iters: int = 16,
    num_random: int = 8,
    shared: bool = False,
    seed: int = DEFAULT_SIGN_SEED,
):
    """Greedy Hadamard Alignment (GHA) sign search for `hrq_su` before GPTQ (`H128 -> P -> H128`).

    Preserves SmoothQuant magnitudes `|hrq_su|` bit-for-bit in F16 (0 extra bytes, 0 runtime cost,
    0 engine changes) and optimizes only the `±1` signs of `hrq_su` to minimize exact clipped-scale
    mid-riser quantization MSE after `full_row_rotate_torch`.

    Candidate 0 is always the input `su_inv_f16_b`; every accepted update strictly lowers exact MSE,
    so the result is guaranteed `<=` baseline random signs on every expert / matrix.
    """
    import torch

    if gha_iters <= 0 and num_random <= 0:
        return su_inv_f16_b

    w = w_raw_b.to(torch.float32)
    if w.ndim == 2:
        w = w.unsqueeze(0)
        squeeze_out = True
    else:
        squeeze_out = False
    b_cnt, _n, k = w.shape
    dev = w.device

    su_in = su_inv_f16_b.to(device=dev, dtype=torch.float16)
    if su_in.ndim == 1:
        su_mag = su_in.abs().unsqueeze(0)
        d_init = torch.where(su_in < 0, -1.0, 1.0).to(device=dev, dtype=torch.float32).unsqueeze(0)
        if not shared:
            su_mag = su_mag.expand(b_cnt, k).contiguous()
            d_init = d_init.expand(b_cnt, k).contiguous()
    else:
        su_mag = su_in.abs()
        d_init = torch.where(su_in < 0, -1.0, 1.0).to(device=dev, dtype=torch.float32)
        if shared:
            su_mag = su_mag[:1]
            d_init = d_init[:1]

    inv_mag = 1.0 / torch.clamp(su_mag.to(torch.float32), min=1e-6)
    w_s = w * inv_mag.unsqueeze(1)  # [B, N, K]

    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1
    max_level = float(q_max) + 0.5
    ratios = (0.74, 0.80, 0.86, 0.91, 0.96, 1.00) if bits == 4 else (0.88, 0.94, 1.00)

    def _eval_mse(d_cur, need_hat: bool = False):
        w_rot = full_row_rotate_torch(w_s * d_cur.unsqueeze(1))
        max_abs = w_rot.abs().amax(dim=-1, keepdim=True)
        safe_max = torch.where(max_abs == 0.0, torch.full_like(max_abs, max_level), max_abs)
        best_row_err = torch.full(w_rot.shape[:2], float("inf"), device=dev, dtype=torch.float32)
        best_s = safe_max / max_level
        for r in ratios:
            s = torch.clamp((safe_max * r) / max_level, min=MIN_SCALE_F16)
            q = torch.clamp(torch.floor(w_rot / s), q_min, q_max)
            diff = w_rot - s * (q + 0.5)
            err = (diff * diff).sum(dim=-1)
            better = err < best_row_err
            best_row_err = torch.where(better, err, best_row_err)
            if need_hat:
                best_s = torch.where(better.unsqueeze(-1), s, best_s)
        total = best_row_err.sum(dim=1)  # [B]
        if shared:
            total = total.sum().unsqueeze(0)  # [1]
        if not need_hat:
            return total, w_rot, None
        q_best = torch.clamp(torch.floor(w_rot / best_s), q_min, q_max)
        w_hat = best_s * (q_best + 0.5)
        return total, w_rot, w_hat

    d_best = d_init.clone()
    e_best, _, _ = _eval_mse(d_best, need_hat=False)

    # Stage A: Deterministic multi-start random sign draws (keep strictly better).
    if num_random > 0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)
        d_rows = 1 if shared else b_cnt
        for _ in range(int(num_random)):
            bits_r = torch.randint(0, 2, (d_rows, k), generator=gen, dtype=torch.int8)
            d_cand = (bits_r.to(device=dev, dtype=torch.float32) * 2.0) - 1.0
            e_cand, _, _ = _eval_mse(d_cand, need_hat=False)
            keep = e_cand < e_best
            if keep.any():
                d_best = torch.where(keep.unsqueeze(1), d_cand, d_best)
                e_best = torch.where(keep, e_cand, e_best)

    # Stage B: Gradient-guided greedy sign alignment via exact orthogonal R^T(G).
    flip_ladder = [m for m in (64, 32, 16, 8, 4, 2, 1) if m <= max(1, k // 4)]
    if 1 not in flip_ladder:
        flip_ladder.append(1)

    for it in range(int(gha_iters)):
        use_peak = it < (int(gha_iters) // 2)
        _, w_rot, w_hat = _eval_mse(d_best, need_hat=not use_peak)
        if use_peak:
            # L6 peak-crushing gradient normalized per row (crushes max-abs outliers inflating scale).
            row_rms = torch.sqrt((w_rot * w_rot).mean(dim=-1, keepdim=True) + 1e-12)
            z = w_rot / row_rms
            g_rot = (z.abs().pow(5) * torch.sign(z)) * row_rms
        else:
            # Direct mid-riser quantization residual gradient (pulls rotated coords into T4 bins).
            g_rot = w_rot - w_hat

        g_in = full_row_inv_rotate_torch(g_rot)
        grad_d = (w_s * g_in).sum(dim=1)  # [B, K]
        if shared:
            grad_d = grad_d.sum(dim=0, keepdim=True)  # [1, K]

        # Flipping d_j -> -d_j lowers objective by ~2 * d_j * grad_d_j when gain > 0.
        gain = d_best * grad_d
        order = torch.argsort(-gain, dim=-1)

        improved_any = False
        best_iter_d = d_best
        best_iter_e = e_best
        for m in flip_ladder:
            top_idx = order[:, :m]
            top_gain = torch.gather(gain, 1, top_idx)
            flip_mask = torch.zeros_like(d_best, dtype=torch.bool)
            flip_mask.scatter_(1, top_idx, top_gain > 0.0)
            if not flip_mask.any():
                continue
            d_cand = torch.where(flip_mask, -d_best, d_best)
            e_cand, _, _ = _eval_mse(d_cand, need_hat=False)
            keep = e_cand < best_iter_e
            if keep.any():
                best_iter_d = torch.where(keep.unsqueeze(1), d_cand, best_iter_d)
                best_iter_e = torch.where(keep, e_cand, best_iter_e)
                improved_any = True

        if improved_any:
            d_best = best_iter_d
            e_best = best_iter_e
        elif not use_peak:
            break

    su_out = (su_mag * d_best.to(torch.float16)).to(torch.float16)
    if shared or squeeze_out:
        return su_out[0]
    return su_out


def search_clipped_scales_torch(
    w_rot,
    bits: int,
    h_diag=None,
    block_size: Optional[int] = None,
    clip_min: Optional[float] = None,
    clip_steps: Optional[int] = None,
):
    import torch

    w = w_rot.to(torch.float64)
    n, k = w.shape
    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1
    max_level = float(q_max) + 0.5
    if clip_min is None:
        clip_min = 0.65 if bits == 4 else 0.80
    if clip_steps is None:
        clip_steps = 36 if bits == 4 else 17

    if block_size is None:
        w_grp = w.unsqueeze(1)
        nb, bs = 1, k
    else:
        nb, bs = k // block_size, block_size
        w_grp = w.reshape(n, nb, bs)

    h = h_diag.to(device=w.device, dtype=torch.float64).reshape(1, nb, bs) if h_diag is not None else None
    max_abs = w_grp.abs().amax(dim=-1)
    zero_mask = max_abs == 0.0
    safe_max = torch.where(zero_mask, torch.full_like(max_abs, max_level), max_abs)

    best_s = sanitize_scales_f16_torch(safe_max / max_level).to(torch.float64)
    best_err = torch.full((n, nb), float("inf"), device=w.device, dtype=torch.float64)

    ratios = (
        [1.0]
        if clip_steps <= 1
        else [clip_min + (1.0 - clip_min) * (i / float(clip_steps - 1)) for i in range(clip_steps)]
    )
    for ratio in ratios:
        cand = sanitize_scales_f16_torch((safe_max * ratio) / max_level).to(torch.float64)
        q = torch.clamp(torch.floor(w_grp / cand.unsqueeze(-1)), q_min, q_max)
        diff = w_grp - cand.unsqueeze(-1) * (q + 0.5)
        err = ((h * diff * diff) if h is not None else (diff * diff)).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, cand, best_s)

    best_s = torch.where(zero_mask, torch.ones_like(best_s), best_s)
    out = sanitize_scales_f16_torch(best_s)
    return out[:, 0] if block_size is None else out


def _cholesky_h_inv_upper_torch(h_rot, damp_ratio: float = 0.01):
    import torch

    h = 0.5 * (h_rot.to(torch.float64) + h_rot.to(torch.float64).T)
    k = h.shape[0]
    diag = torch.diagonal(h)
    mean_diag = float(torch.clamp(diag, min=0.0).mean().item())
    eye = torch.eye(k, device=h.device, dtype=torch.float64)
    if not math.isfinite(mean_diag) or mean_diag <= 1e-12:
        return eye

    for mult in (1.0, 5.0, 25.0, 100.0, 1000.0):
        lam = max(damp_ratio * mult * mean_diag, 1e-6)
        h_d = h + lam * eye
        try:
            l_mat = torch.linalg.cholesky(h_d)
            h_inv = torch.cholesky_inverse(l_mat)
            h_inv = 0.5 * (h_inv + h_inv.T)
            return torch.linalg.cholesky(h_inv).T
        except RuntimeError:
            continue
    d_safe = torch.clamp(diag, min=mean_diag * 0.1 + 1e-6)
    return torch.diag(torch.rsqrt(d_safe))


def _gptq_pass_torch(w_rot, scales_f16, u_upper, bits: int, block_size: Optional[int], gptq_block: int = 128):
    import torch

    w = w_rot.to(torch.float64).clone()
    n, k = w.shape
    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1
    s_f64 = scales_f16.to(torch.float64)
    q_out = torch.empty((n, k), dtype=torch.int8, device=w.device)

    for i1 in range(0, k, gptq_block):
        i2 = min(i1 + gptq_block, k)
        cnt = i2 - i1
        w_blk = w[:, i1:i2].clone()
        err_blk = torch.zeros((n, cnt), dtype=torch.float64, device=w.device)
        u_blk = u_upper[i1:i2, i1:i2]
        for j in range(cnt):
            col = i1 + j
            s_col = s_f64 if block_size is None else s_f64[:, col // block_size]
            w_col = w_blk[:, j]
            q_col = torch.clamp(torch.floor(w_col / s_col), q_min, q_max)
            q_out[:, col] = q_col.to(torch.int8)
            w_hat = s_col * (q_col + 0.5)
            d = u_blk[j, j]
            err = (w_col - w_hat) / d
            err_blk[:, j] = err
            if j + 1 < cnt:
                w_blk[:, j + 1 :] -= err.unsqueeze(1) * u_blk[j, j + 1 :].unsqueeze(0)
        if i2 < k:
            w[:, i2:] -= err_blk @ u_upper[i1:i2, i2:]

    return q_out


def _coord_descent_refine_batch_torch(
    w_rot,
    q_in,
    scales_f16,
    h_rot,
    bits: int,
    damp_ratio: float = 0.01,
    cd_iters: int = 2,
    refit_scale: bool = True,
    cd_block: int = 128,
):
    """Blocked Gauss-Seidel Hessian-aware coordinate-descent rounding + F16 scale refit on `[B, N, K]`.

    Executes exact blocked Gauss-Seidel sweeps (`cd_block` columns at a time) in FP32 for high GPU
    throughput, and validates every sweep + closed-form scale update in FP64 damped Hessian MSE so
    every output row is strictly non-increasing in quadratic error.
    """
    import torch

    if cd_iters <= 0:
        return q_in, scales_f16

    w_f64 = w_rot.to(torch.float64)
    b_cnt, n, k = w_f64.shape
    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1

    h_sym = 0.5 * (h_rot.to(torch.float64) + h_rot.to(torch.float64).transpose(-2, -1))
    diag_raw = torch.diagonal(h_sym, dim1=-2, dim2=-1)
    mean_diag = torch.clamp(diag_raw, min=0.0).mean(dim=-1)
    lam = torch.clamp(damp_ratio * mean_diag, min=1e-6).reshape(b_cnt, 1, 1)
    eye = torch.eye(k, device=w_f64.device, dtype=torch.float64).unsqueeze(0)
    h_d = h_sym + lam * eye

    def _row_err_f64(q_cur, s_cur_f16):
        d = w_f64 - s_cur_f16.to(torch.float64).unsqueeze(2) * (q_cur.to(torch.float64) + 0.5)
        return (torch.bmm(d, h_d) * d).sum(dim=2)

    q_best = q_in.to(torch.int8).clone()
    s_best = scales_f16.clone()
    e_best = _row_err_f64(q_best, s_best)

    w_f32 = w_f64.to(torch.float32)
    h_f32 = h_d.to(torch.float32)
    inv_diag_f32 = 1.0 / torch.clamp(torch.diagonal(h_f32, dim1=-2, dim2=-1), min=1e-12)

    for _ in range(int(cd_iters)):
        q_cand = q_best.clone()
        s_f32 = s_best.to(torch.float32)
        inv_s_f32 = 1.0 / torch.clamp(s_f32, min=1e-12)
        w_hat = s_f32.unsqueeze(2) * (q_cand.to(torch.float32) + 0.5)

        for i1 in range(0, k, cd_block):
            i2 = min(i1 + cd_block, k)
            cnt = i2 - i1
            g_blk = torch.bmm(w_f32 - w_hat, h_f32[:, :, i1:i2])  # [B, N, cnt]
            h_blk = h_f32[:, i1:i2, i1:i2]  # [B, cnt, cnt]
            for j in range(cnt):
                col = i1 + j
                w_old = w_hat[:, :, col]
                w_opt = w_old + g_blk[:, :, j] * inv_diag_f32[:, col].unsqueeze(1)
                q_new = torch.clamp(torch.floor(w_opt * inv_s_f32), q_min, q_max)
                w_new = s_f32 * (q_new + 0.5)
                dw = w_new - w_old
                q_cand[:, :, col] = q_new.to(torch.int8)
                w_hat[:, :, col] = w_new
                if j + 1 < cnt:
                    g_blk[:, :, j + 1 :] -= dw.unsqueeze(2) * h_blk[:, j, j + 1 :].unsqueeze(1)

        # Evaluate candidate with current scale and (optionally) closed-form optimal F16 scale.
        e_same = _row_err_f64(q_cand, s_best)
        keep_same = e_same < e_best
        if keep_same.any():
            q_best = torch.where(keep_same.unsqueeze(2), q_cand, q_best)
            e_best = torch.where(keep_same, e_same, e_best)

        if refit_scale:
            u_mid = q_cand.to(torch.float64) + 0.5
            uh = torch.bmm(u_mid, h_d)
            num = (uh * w_f64).sum(dim=2)
            den = (uh * u_mid).sum(dim=2)
            valid = (den > 1e-18) & (num > 0.0)
            s_opt = sanitize_scales_f16_torch(
                torch.where(valid, num / torch.clamp(den, min=1e-18), s_best.to(torch.float64))
            )
            e_opt = _row_err_f64(q_cand, s_opt)
            keep_opt = e_opt < e_best
            if keep_opt.any():
                q_best = torch.where(keep_opt.unsqueeze(2), q_cand, q_best)
                s_best = torch.where(keep_opt, s_opt, s_best)
                e_best = torch.where(keep_opt, e_opt, e_best)

    return q_best, s_best


def quantize_linear_hrnax_torch(
    w_raw,
    su_inv_f16,
    h_raw=None,
    bits: int = 4,
    block_size: Optional[int] = None,
    damp_ratio: float = 0.01,
    use_gptq: bool = True,
    refit_scale: bool = True,
    clip_steps: Optional[int] = None,
    cd_iters: int = 0,
) -> Dict[str, Any]:
    """GPU/CPU PyTorch HR-NAX quantizer for one linear weight matrix `W [N, K]`."""
    import torch

    w = w_raw.to(torch.float64)
    n, k = w.shape
    su_inv = su_inv_f16.to(device=w.device, dtype=torch.float16)
    su_inv_f64 = su_inv.to(torch.float64)
    su_exact = 1.0 / su_inv_f64

    w_rot = full_row_rotate_torch(w * su_exact.unsqueeze(0))

    if h_raw is not None:
        h_mat = h_raw.to(device=w.device, dtype=torch.float64)
        h_s = h_mat * (su_inv_f64.unsqueeze(1) * su_inv_f64.unsqueeze(0))
        h_rot = full_row_rotate_torch(full_row_rotate_torch(h_s).T)
        h_rot = 0.5 * (h_rot + h_rot.T)
        h_diag = torch.clamp(torch.diagonal(h_rot), min=1e-12)
    else:
        h_rot = None
        h_diag = None

    scales_f16 = search_clipped_scales_torch(
        w_rot, bits=bits, h_diag=h_diag, block_size=block_size, clip_steps=clip_steps
    )

    if use_gptq and h_rot is not None:
        u_upper = _cholesky_h_inv_upper_torch(h_rot, damp_ratio=damp_ratio)
        q = _gptq_pass_torch(w_rot, scales_f16, u_upper, bits=bits, block_size=block_size)

        if refit_scale and block_size is None:
            u_mid = q.to(torch.float64) + 0.5
            uh = u_mid @ h_rot
            num = (uh * w_rot).sum(dim=1)
            den = (uh * u_mid).sum(dim=1)
            valid = (den > 1e-18) & (num > 0.0)
            s_cand = torch.where(valid, num / torch.clamp(den, min=1e-18), scales_f16.to(torch.float64))
            scales2_f16 = sanitize_scales_f16_torch(s_cand)
            if not torch.equal(scales2_f16, scales_f16):
                q2 = _gptq_pass_torch(w_rot, scales2_f16, u_upper, bits=bits, block_size=None)
                d1 = w_rot - scales_f16.to(torch.float64).unsqueeze(1) * (q.to(torch.float64) + 0.5)
                d2 = w_rot - scales2_f16.to(torch.float64).unsqueeze(1) * (q2.to(torch.float64) + 0.5)
                e1 = ((d1 @ h_rot) * d1).sum(dim=1)
                e2 = ((d2 @ h_rot) * d2).sum(dim=1)
                keep2 = e2 < e1
                if keep2.any():
                    scales_f16 = torch.where(keep2, scales2_f16, scales_f16)
                    q = torch.where(keep2.unsqueeze(1), q2, q)

        if cd_iters > 0 and block_size is None:
            q_b, s_b = _coord_descent_refine_batch_torch(
                w_rot.unsqueeze(0),
                q.unsqueeze(0),
                scales_f16.unsqueeze(0),
                h_rot.unsqueeze(0),
                bits=bits,
                damp_ratio=damp_ratio,
                cd_iters=cd_iters,
                refit_scale=refit_scale,
            )
            q = q_b[0]
            scales_f16 = s_b[0]
    else:
        q_min = -(1 << (bits - 1))
        q_max = (1 << (bits - 1)) - 1
        s_f64 = scales_f16.to(torch.float64)
        if block_size is None:
            q = torch.clamp(torch.floor(w_rot / s_f64.unsqueeze(1)), q_min, q_max).to(torch.int8)
        else:
            nb = k // block_size
            wg = w_rot.reshape(n, nb, block_size)
            q = torch.clamp(torch.floor(wg / s_f64.unsqueeze(-1)), q_min, q_max).reshape(n, k).to(torch.int8)

    w_stored = pack_i4_le_torch(q) if bits == 4 else q
    return {
        "hrq_w": w_stored,
        "hrq_s": scales_f16,
        "q_i8": q,
        "w_rot": w_rot,
    }


def search_clipped_scales_batch_torch(
    w_rot,
    bits: int,
    h_diag=None,
    block_size: Optional[int] = None,
    clip_min: Optional[float] = None,
    clip_steps: Optional[int] = None,
):
    """Batched optimal Gaussian clip-ratio search across `[B, N, K]` returning F16 scales."""
    import torch

    w = w_rot.to(torch.float64)
    b_cnt, n, k = w.shape
    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1
    max_level = float(q_max) + 0.5
    if clip_min is None:
        clip_min = 0.65 if bits == 4 else 0.80
    if clip_steps is None:
        clip_steps = 36 if bits == 4 else 17

    if block_size is None:
        w_grp = w.unsqueeze(2)  # [B, N, 1, K]
        nb, bs = 1, k
    else:
        if k % block_size != 0:
            raise ValueError(f"k={k} not divisible by block_size={block_size}")
        nb, bs = k // block_size, block_size
        w_grp = w.reshape(b_cnt, n, nb, bs)

    if h_diag is not None:
        h = h_diag.to(device=w.device, dtype=torch.float64)
        if h.ndim == 1:
            h = h.reshape(1, 1, nb, bs)
        else:
            h = h.reshape(b_cnt, 1, nb, bs)
    else:
        h = None

    max_abs = w_grp.abs().amax(dim=-1)  # [B, N, nb]
    zero_mask = max_abs == 0.0
    safe_max = torch.where(zero_mask, torch.full_like(max_abs, max_level), max_abs)

    best_s = sanitize_scales_f16_torch(safe_max / max_level).to(torch.float64)
    best_err = torch.full((b_cnt, n, nb), float("inf"), device=w.device, dtype=torch.float64)

    ratios = (
        [1.0]
        if clip_steps <= 1
        else [clip_min + (1.0 - clip_min) * (i / float(clip_steps - 1)) for i in range(clip_steps)]
    )
    for ratio in ratios:
        cand = sanitize_scales_f16_torch((safe_max * ratio) / max_level).to(torch.float64)
        q = torch.clamp(torch.floor(w_grp / cand.unsqueeze(-1)), q_min, q_max)
        diff = w_grp - cand.unsqueeze(-1) * (q + 0.5)
        err = ((h * diff * diff) if h is not None else (diff * diff)).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, cand, best_s)

    best_s = torch.where(zero_mask, torch.ones_like(best_s), best_s)
    out = sanitize_scales_f16_torch(best_s)
    return out[:, :, 0] if block_size is None else out


def _cholesky_h_inv_upper_batch_torch(h_rot, damp_ratio: float = 0.01):
    """Batched FP64 upper-triangular Cholesky factor `U [B, K, K]` of `(H_rot + lambda*I)^{-1}`."""
    import torch

    h = 0.5 * (h_rot.to(torch.float64) + h_rot.to(torch.float64).transpose(-2, -1))
    b_cnt, k, _ = h.shape
    diag = torch.diagonal(h, dim1=-2, dim2=-1)
    mean_diag = torch.clamp(diag, min=0.0).mean(dim=-1)
    eye = torch.eye(k, device=h.device, dtype=torch.float64).unsqueeze(0)

    valid_md = torch.isfinite(mean_diag) & (mean_diag > 1e-12)
    if bool(valid_md.all().item()):
        lam = torch.clamp(damp_ratio * mean_diag, min=1e-6).reshape(b_cnt, 1, 1)
        h_d = h + lam * eye
        l_mat, info1 = torch.linalg.cholesky_ex(h_d)
        if bool((info1 == 0).all().item()):
            h_inv = torch.cholesky_inverse(l_mat)
            h_inv = 0.5 * (h_inv + h_inv.transpose(-2, -1))
            u_low, info2 = torch.linalg.cholesky_ex(h_inv)
            if bool((info2 == 0).all().item()):
                return u_low.transpose(-2, -1).contiguous()

    # Exact per-item fallback for any degenerate/ill-conditioned member in the batch.
    return torch.stack(
        [_cholesky_h_inv_upper_torch(h[b], damp_ratio=damp_ratio) for b in range(b_cnt)],
        dim=0,
    )


def _gptq_pass_batch_torch(
    w_rot, scales_f16, u_upper, bits: int, block_size: Optional[int], gptq_block: int = 128
):
    """Batched FP64 GPTQ error diffusion across `[B, N, K]` matching `_gptq_pass_torch` bit-for-bit."""
    import torch

    w = w_rot.to(torch.float64).clone()
    b_cnt, n, k = w.shape
    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1
    s_f64 = scales_f16.to(torch.float64)
    q_out = torch.empty((b_cnt, n, k), dtype=torch.int8, device=w.device)

    for i1 in range(0, k, gptq_block):
        i2 = min(i1 + gptq_block, k)
        cnt = i2 - i1
        w_blk = w[:, :, i1:i2].clone()
        err_blk = torch.zeros((b_cnt, n, cnt), dtype=torch.float64, device=w.device)
        u_blk = u_upper[:, i1:i2, i1:i2]
        for j in range(cnt):
            col = i1 + j
            s_col = s_f64 if block_size is None else s_f64[:, :, col // block_size]
            w_col = w_blk[:, :, j]
            q_col = torch.clamp(torch.floor(w_col / s_col), q_min, q_max)
            q_out[:, :, col] = q_col.to(torch.int8)
            w_hat = s_col * (q_col + 0.5)
            d = u_blk[:, j, j].unsqueeze(1)
            err = (w_col - w_hat) / d
            err_blk[:, :, j] = err
            if j + 1 < cnt:
                w_blk[:, :, j + 1 :] -= err.unsqueeze(2) * u_blk[:, j, j + 1 :].unsqueeze(1)
        if i2 < k:
            w[:, :, i2:] -= torch.bmm(err_blk, u_upper[:, i1:i2, i2:])

    return q_out


def quantize_experts_batch_torch(
    w_raw_b,
    su_inv_f16_b,
    h_raw_b=None,
    bits: int = 4,
    block_size: Optional[int] = None,
    damp_ratio: float = 0.01,
    use_gptq: bool = True,
    refit_scale: bool = True,
    clip_steps: Optional[int] = None,
    cd_iters: int = 0,
) -> Dict[str, Any]:
    """Bit-exact batched GPU/CPU FP64 HR-NAX GPTQ quantizer for `[B, N, K]` experts (e.g. B=32).

    Slashes CUDA kernel launches by `B`x vs serial `quantize_linear_hrnax_torch` while preserving
    exact FP64 arithmetic (`H1.4` speedup: ~49 min -> ~8 min on A100-80GB).
    """
    import torch

    w = w_raw_b.to(torch.float64)
    if w.ndim != 3:
        raise ValueError(f"expected 3D tensor [B, N, K], got shape {tuple(w.shape)}")
    b_cnt, n, k = w.shape
    su_inv = su_inv_f16_b.to(device=w.device, dtype=torch.float16)
    if su_inv.ndim == 1:
        su_inv = su_inv.unsqueeze(0).expand(b_cnt, k)
    su_inv_f64 = su_inv.to(torch.float64)
    su_exact = 1.0 / su_inv_f64

    w_rot = full_row_rotate_torch(w * su_exact.unsqueeze(1))

    if h_raw_b is not None:
        h_mat = h_raw_b.to(device=w.device, dtype=torch.float64)
        if h_mat.ndim == 2:
            h_mat = h_mat.unsqueeze(0).expand(b_cnt, k, k)
        h_s = h_mat * (su_inv_f64.unsqueeze(2) * su_inv_f64.unsqueeze(1))
        h_rot = full_row_rotate_torch(full_row_rotate_torch(h_s).transpose(-2, -1))
        h_rot = 0.5 * (h_rot + h_rot.transpose(-2, -1))
        h_diag = torch.clamp(torch.diagonal(h_rot, dim1=-2, dim2=-1), min=1e-12)
    else:
        h_rot = None
        h_diag = None

    scales_f16 = search_clipped_scales_batch_torch(
        w_rot, bits=bits, h_diag=h_diag, block_size=block_size, clip_steps=clip_steps
    )

    if use_gptq and h_rot is not None:
        u_upper = _cholesky_h_inv_upper_batch_torch(h_rot, damp_ratio=damp_ratio)
        q = _gptq_pass_batch_torch(w_rot, scales_f16, u_upper, bits=bits, block_size=block_size)

        if refit_scale and block_size is None:
            u_mid = q.to(torch.float64) + 0.5
            uh = torch.bmm(u_mid, h_rot)
            num = (uh * w_rot).sum(dim=2)
            den = (uh * u_mid).sum(dim=2)
            valid = (den > 1e-18) & (num > 0.0)
            s_cand = torch.where(
                valid, num / torch.clamp(den, min=1e-18), scales_f16.to(torch.float64)
            )
            scales2_f16 = sanitize_scales_f16_torch(s_cand)
            if not torch.equal(scales2_f16, scales_f16):
                q2 = _gptq_pass_batch_torch(w_rot, scales2_f16, u_upper, bits=bits, block_size=None)
                d1 = w_rot - scales_f16.to(torch.float64).unsqueeze(2) * (q.to(torch.float64) + 0.5)
                d2 = w_rot - scales2_f16.to(torch.float64).unsqueeze(2) * (q2.to(torch.float64) + 0.5)
                e1 = (torch.bmm(d1, h_rot) * d1).sum(dim=2)
                e2 = (torch.bmm(d2, h_rot) * d2).sum(dim=2)
                keep2 = e2 < e1
                if keep2.any():
                    scales_f16 = torch.where(keep2, scales2_f16, scales_f16)
                    q = torch.where(keep2.unsqueeze(2), q2, q)

        if cd_iters > 0 and block_size is None:
            q, scales_f16 = _coord_descent_refine_batch_torch(
                w_rot,
                q,
                scales_f16,
                h_rot,
                bits=bits,
                damp_ratio=damp_ratio,
                cd_iters=cd_iters,
                refit_scale=refit_scale,
            )
    else:
        q_min = -(1 << (bits - 1))
        q_max = (1 << (bits - 1)) - 1
        s_f64 = scales_f16.to(torch.float64)
        if block_size is None:
            q = torch.clamp(torch.floor(w_rot / s_f64.unsqueeze(2)), q_min, q_max).to(torch.int8)
        else:
            nb = k // block_size
            wg = w_rot.reshape(b_cnt, n, nb, block_size)
            q = torch.clamp(torch.floor(wg / s_f64.unsqueeze(-1)), q_min, q_max).reshape(
                b_cnt, n, k
            ).to(torch.int8)

    w_stored = pack_i4_le_torch(q) if bits == 4 else q
    return {
        "hrq_w": w_stored,
        "hrq_s": scales_f16,
        "q_i8": q,
        "w_rot": w_rot,
    }


def quantize_embed_int8_torch(w_embed, block_size: int = 128):
    import torch

    w = w_embed.to(torch.float64)
    vocab, hidden = w.shape
    nb = hidden // block_size
    wg = w.reshape(vocab, nb, block_size)
    max_abs = wg.abs().amax(dim=-1)
    s_raw = torch.where(max_abs == 0.0, torch.ones_like(max_abs), max_abs / 127.5)
    s_f16 = sanitize_scales_f16_torch(s_raw)
    q = torch.clamp(torch.floor(wg / s_f16.to(torch.float64).unsqueeze(-1)), -128, 127)
    return q.reshape(vocab, hidden).to(torch.int8), s_f16


# ---------------------------------------------------------------------------
# Zipf-split T8/T4 unembed head (`hrnax-v4`, Speed v1)
# ---------------------------------------------------------------------------


def validate_vocab_perm_py(perm: Sequence[int], vocab_size: int) -> None:
    """Verify `perm` is a strict bijection over `0..vocab_size-1`."""
    if len(perm) != vocab_size:
        raise ValueError(f"vocab_perm length {len(perm)} != vocab_size {vocab_size}")
    seen = bytearray(vocab_size)
    for idx, v in enumerate(perm):
        iv = int(v)
        if iv < 0 or iv >= vocab_size:
            raise ValueError(f"vocab_perm[{idx}]={iv} out of 0..{vocab_size - 1}")
        if seen[iv]:
            raise ValueError(f"duplicate token id {iv} in vocab_perm")
        seen[iv] = 1


def build_zipf_vocab_perm(
    token_counts: Dict[int, int],
    vocab_size: int,
    special_ids: Sequence[int] = (),
) -> List[int]:
    """Build deterministic frequency-ranked Zipf permutation `perm[r] = orig_vocab_id`.

    Special tokens (if within `0..vocab_size-1`) are prioritized first, then descending frequency
    `(-count, token_id)`. Guaranteed to be an exact bijection over `0..vocab_size-1`.
    """
    special_set = {int(t) for t in special_ids if 0 <= int(t) < vocab_size}
    ranked = sorted(
        range(vocab_size),
        key=lambda vid: (0 if vid in special_set else 1, -int(token_counts.get(vid, 0)), vid),
    )
    validate_vocab_perm_py(ranked, vocab_size)
    return ranked


def quantize_zipf_head_py(
    w_rows: Sequence[Sequence[float]],
    vocab_size: int,
    k: int,
    t8_rows: int,
    perm: Sequence[int],
    su_inv_f16: Sequence[float],
) -> Dict[str, bytes]:
    """Pure-Python stdlib Zipf-split head quantizer (`hrnax-v4`, bit-exact oracle matching Rust)."""
    validate_vocab_perm_py(perm, vocab_size)
    if t8_rows <= 0 or t8_rows % 128 != 0 or t8_rows >= vocab_size:
        raise ValueError(f"t8_rows={t8_rows} must be > 0, multiple of 128, and < {vocab_size}")
    if k <= 0 or k % 128 != 0:
        raise ValueError(f"in_features={k} must be a positive multiple of 128")
    if len(w_rows) != vocab_size or len(su_inv_f16) != k:
        raise ValueError("shape mismatch in quantize_zipf_head_py")

    su_inv = [f16_round_py(float(x)) for x in su_inv_f16]
    su_exact = [1.0 / s if s != 0.0 else 0.0 for s in su_inv]

    rot_flat: List[float] = []
    for r in range(vocab_size):
        row = w_rows[int(perm[r])]
        if len(row) != k:
            raise ValueError(f"row width {len(row)} != {k}")
        scaled = [float(row[c]) * su_exact[c] for c in range(k)]
        rot_flat.extend(full_row_rotate_py(scaled, k))

    n4 = vocab_size - t8_rows
    q8, s8 = quantize_row_i8_py(rot_flat[: t8_rows * k], t8_rows, k)
    q4, s4 = quantize_row_i4_py(rot_flat[t8_rows * k :], n4, k)
    w_t8_bytes = struct.pack(f"<{len(q8)}b", *q8)
    w_t4_bytes = pack_i4_le_py(q4)
    perm_bytes = struct.pack(f"<{vocab_size}I", *(int(v) for v in perm))
    return {
        "w_t8_bytes": w_t8_bytes,
        "s_t8_bytes": encode_f16_le_py(s8),
        "w_t4_bytes": w_t4_bytes,
        "s_t4_bytes": encode_f16_le_py(s4),
        "su_bytes": encode_f16_le_py(su_inv),
        "vocab_perm_bytes": perm_bytes,
    }


def quantize_zipf_head_torch(
    w_raw,
    su_inv_f16,
    perm: Sequence[int],
    t8_rows: int,
    h_raw=None,
    damp_ratio: float = 0.01,
    use_gptq: bool = True,
    refit_scale: bool = True,
    clip_steps: Optional[int] = None,
    cd_iters: int = 0,
    row_chunk: int = 32768,
) -> Dict[str, Any]:
    """GPU/CPU PyTorch Zipf-split T8/T4 unembed quantizer (`hrnax-v4`), row-chunked to cap VRAM."""
    import numpy as np
    import torch

    vocab_size = int(w_raw.shape[0])
    validate_vocab_perm_py(perm, vocab_size)
    if t8_rows <= 0 or t8_rows % 128 != 0 or t8_rows >= vocab_size:
        raise ValueError(f"t8_rows={t8_rows} must be > 0, multiple of 128, and < {vocab_size}")

    target_dev = su_inv_f16.device if isinstance(su_inv_f16, torch.Tensor) else torch.device("cpu")
    su_t = su_inv_f16.to(device=target_dev, dtype=torch.float16) if isinstance(su_inv_f16, torch.Tensor) else torch.from_numpy(np.asarray(su_inv_f16, dtype=np.float16)).to(target_dev)
    h_t = h_raw.to(device=target_dev, dtype=torch.float64) if (h_raw is not None and isinstance(h_raw, torch.Tensor)) else (torch.from_numpy(np.asarray(h_raw, dtype=np.float64)).to(target_dev) if h_raw is not None else None)

    perm_arr = np.asarray(perm, dtype=np.int64)
    if isinstance(w_raw, torch.Tensor):
        w_cpu = w_raw.detach().cpu() if w_raw.device != target_dev else w_raw
        perm_t = torch.from_numpy(perm_arr).to(device=w_cpu.device, dtype=torch.long)
        w_perm_all = w_cpu.index_select(0, perm_t)
    else:
        w_np = np.asarray(w_raw, dtype=np.float32)
        w_perm_all = torch.from_numpy(np.ascontiguousarray(w_np[perm_arr]))

    def _quant_slice(r0: int, r1: int, bits: int) -> Tuple[Any, Any]:
        w_parts = []
        s_parts = []
        rc = max(128, int(row_chunk))
        for c0 in range(r0, r1, rc):
            c1 = min(c0 + rc, r1)
            w_blk = w_perm_all[c0:c1].to(device=target_dev, dtype=torch.float64)
            res = quantize_linear_hrnax_torch(
                w_blk,
                su_t,
                h_raw=h_t,
                bits=bits,
                block_size=None,
                damp_ratio=damp_ratio,
                use_gptq=use_gptq,
                refit_scale=refit_scale,
                clip_steps=clip_steps,
                cd_iters=cd_iters,
            )
            w_parts.append(res["hrq_w"].cpu().numpy())
            s_parts.append(res["hrq_s"].cpu().numpy())
            del w_blk, res
            if target_dev.type == "cuda":
                torch.cuda.empty_cache()
        w_out = w_parts[0] if len(w_parts) == 1 else np.concatenate(w_parts, axis=0)
        s_out = s_parts[0] if len(s_parts) == 1 else np.concatenate(s_parts, axis=0)
        return w_out, s_out

    w8_np, s8_np = _quant_slice(0, t8_rows, bits=8)
    w4_np, s4_np = _quant_slice(t8_rows, vocab_size, bits=4)
    return {
        "hrq_w_t8": w8_np,
        "hrq_s_t8": s8_np,
        "hrq_w_t4": w4_np,
        "hrq_s_t4": s4_np,
        "hrq_su": su_t.cpu().numpy(),
        "hrq_vocab_perm": np.asarray(perm, dtype=np.uint32),
    }
