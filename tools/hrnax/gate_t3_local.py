"""Track 3 Stage T3-0 Local Gate: Fractional Direct-L1 (`2.5 / 3.5 / 4.5 bpw`), Block-256 FP8 Scales, and Direct-L1 GHA.

Usage:
  # Synthetic-only gate (safe, zero real weights):
  PYTHONPATH=. uv run --with numpy --with torch python tools/hrnax/gate_t3_local.py --synthetic-only

  # Owner-approved real-model slice gate (L00 / L15 / L39, < 1 GiB RAM):
  PYTHONPATH=. uv run --with numpy --with torch --with safetensors python tools/hrnax/gate_t3_local.py --real-slice --model-dir /Volumes/bulk/models/Qwen4/Qwen4-35B-A3B
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tools.hrnax.direct_l1_trellis import (
    DL1_BLOCK_WEIGHTS,
    get_dl1_spec,
    load_dl1_table_np,
    quantize_dl1_rtn_np,
    quantize_dl1_stream_ldlq_batch_torch,
    quantize_dl1_stream_ldlq_np,
    unpack_dl1_stream_np,
)
from tools.hrnax.quant import (
    DEFAULT_SIGN_SEED,
    MIN_SCALE_F16,
    full_row_inv_rotate_torch,
    full_row_rotate_torch,
)

# T3-0 Kill-Switch Bars (from PLAN-dl1-v2-roadmap.md)
BAR_DL1_3P5B_REAL_MEAN_DB = 19.38
BAR_DL1_4P5B_REAL_MEAN_DB = 24.50
BAR_BLK256_MEAN_GAIN_DB = 0.20
BAR_BLK256_P01_GAIN_DB = 0.40
BAR_GHA_MEAN_GAIN_DB = 0.15
BAR_GHA_P01_GAIN_DB = 0.30
BAR_GHA_MAX_OVERHEAD_FRAC = 0.05


def sqnr_stats_db(w: np.ndarray, w_hat: np.ndarray) -> Dict[str, float]:
    """Compute overall SQNR, mean per-row SQNR, and p01 tail per-row SQNR in dB."""
    w64 = np.asarray(w, dtype=np.float64)
    wh64 = np.asarray(w_hat, dtype=np.float64)
    diff = w64 - wh64
    sig_row = np.maximum(np.sum(w64 * w64, axis=-1), 1e-18)
    err_row = np.maximum(np.sum(diff * diff, axis=-1), 1e-18)
    row_db = 10.0 * np.log10(sig_row / err_row)
    overall_db = 10.0 * math.log10(max(float(np.sum(sig_row)), 1e-18) / max(float(np.sum(err_row)), 1e-18))
    return {
        "overall_db": float(overall_db),
        "mean_db": float(np.mean(row_db)),
        "p01_db": float(np.percentile(row_db, 1.0)),
    }


def hessian_sqnr_db(w: np.ndarray, w_hat: np.ndarray, h: np.ndarray) -> float:
    """Compute Hessian-weighted SQNR `10 * log10(tr(W H W^T) / tr((W - W_hat) H (W - W_hat)^T))`."""
    w64 = np.asarray(w, dtype=np.float64)
    d64 = w64 - np.asarray(w_hat, dtype=np.float64)
    h64 = np.asarray(h, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sig = float(np.sum((w64 @ h64) * w64))
        err = float(np.sum((d64 @ h64) * d64))
    return 10.0 * math.log10(max(sig, 1e-18) / max(err, 1e-18))


def quantize_fp8_e4m3_np(x: np.ndarray) -> np.ndarray:
    """Round-trip float array through IEEE-style FP8 E4M3 (`torch.float8_e4m3fn`, max=448)."""
    x_clamped = np.clip(np.asarray(x, dtype=np.float32), -448.0, 448.0)
    t = torch.from_numpy(x_clamped.copy()).to(torch.float8_e4m3fn).to(torch.float32)
    return t.numpy()


def quantize_scalar_tier_np(
    w_rot: np.ndarray,
    bits: int,
    h_rot: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Clean scalar mid-riser `T2/T3/T4/T5` baseline (`q in [-2^(b-1), 2^(b-1)-1]`, `w_hat = s*(q+0.5)`)."""
    w = np.asarray(w_rot, dtype=np.float64)
    n, k = w.shape
    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1
    max_level = float(q_max) + 0.5
    max_abs = np.maximum(np.max(np.abs(w), axis=1, keepdims=True), 1e-12)
    ratios = (0.74, 0.80, 0.86, 0.91, 0.96, 1.00) if bits >= 4 else (0.82, 0.88, 0.94, 1.00)

    best_err = np.full((n,), np.inf, dtype=np.float64)
    best_s = max_abs[:, 0] / max_level
    for r in ratios:
        s = np.maximum((max_abs[:, 0] * r / max_level).astype(np.float16), np.float16(MIN_SCALE_F16)).astype(np.float64)
        q = np.clip(np.floor(w / s[:, None]), q_min, q_max)
        w_hat = s[:, None] * (q + 0.5)
        err = np.sum((w - w_hat) ** 2, axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, s, best_s)

    if h_rot is None:
        q = np.clip(np.floor(w / best_s[:, None]), q_min, q_max)
        w_hat = best_s[:, None] * (q + 0.5)
        return w_hat, float("nan")

    # Simple LDLQ/GPTQ Cholesky error feedback for scalar baseline
    h = np.asarray(h_rot, dtype=np.float64).copy()
    h = 0.5 * (h + h.T)
    mean_d = max(float(np.mean(np.maximum(np.diag(h), 0.0))), 1e-12)
    h[np.arange(k), np.arange(k)] += 0.01 * mean_d
    r_chol = np.linalg.cholesky(h[::-1, ::-1])
    u_rev = r_chol[::-1, ::-1].copy()
    m_mat = u_rev / np.diag(u_rev)[None, :]

    w_work = w.copy()
    w_hat = np.empty_like(w)
    for j in range(k):
        qj = np.clip(np.floor(w_work[:, j] / best_s), q_min, q_max)
        wh_j = best_s * (qj + 0.5)
        w_hat[:, j] = wh_j
        if j + 1 < k:
            err_j = w[:, j] - wh_j
            w_work[:, j + 1 :] += err_j[:, None] * m_mat[j : j + 1, j + 1 :]
    return w_hat, hessian_sqnr_db(w, w_hat, h)


def quantize_dl1_blk256_fp8_np(
    w_rot: np.ndarray,
    tier: str,
    h_rot: Optional[np.ndarray] = None,
    passes: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prototype per-block-256 FP8 E4M3 scale (`s_row[N] * s_blk[N, K/256]`) for Direct-L1 (`+0.03125 bpw`).

    Returns `(w_hat [N, K], s_row_f16 [N], s_blk_fp8 [N, K/256])`.
    """
    w = np.asarray(w_rot, dtype=np.float64)
    n, k = w.shape
    if k % DL1_BLOCK_WEIGHTS != 0:
        raise ValueError(f"K={k} must be a multiple of {DL1_BLOCK_WEIGHTS}")
    n_blks = k // DL1_BLOCK_WEIGHTS

    w_blks = w.reshape(n, n_blks, DL1_BLOCK_WEIGHTS)
    row_rms = np.maximum(np.sqrt(np.mean(w * w, axis=1)), 1e-12)
    blk_rms = np.maximum(np.sqrt(np.mean(w_blks * w_blks, axis=2)), 1e-12)
    s_blk = np.maximum(quantize_fp8_e4m3_np((blk_rms / row_rms[:, None]).astype(np.float32)), 1.0 / 448.0).astype(np.float64)
    s_blk_exp = np.repeat(s_blk, DL1_BLOCK_WEIGHTS, axis=1)
    w_norm = w / s_blk_exp

    if h_rot is None:
        q_i8, s_row, packed = quantize_dl1_rtn_np(w_norm, tier, passes=passes)
        assert np.array_equal(unpack_dl1_stream_np(packed, tier), q_i8)
        w_hat = (s_row.astype(np.float64)[:, None] * s_blk_exp) * q_i8.astype(np.float64)
        return w_hat, s_row, s_blk

    # Scale Hessian columns by s_blk_exp: ||W - S_row * S_blk * Q||_H^2 == ||W_norm - S_row * Q||_{H_scaled}^2
    h64 = np.asarray(h_rot, dtype=np.float64)
    # Note: s_blk varies per row, so we use per-row block scaling in torch or approximate H_mean
    # For exact per-row H scaling, run Streaming-LDLQ per row or group; for gate, loop rows cleanly if small
    q_all = np.empty((n, k), dtype=np.int8)
    s_all = np.empty((n,), dtype=np.float16)
    for r in range(n):
        sb = s_blk_exp[r]
        h_r = h64 * (sb[:, None] * sb[None, :])
        q_r, s_r, _ = quantize_dl1_stream_ldlq_np(w_norm[r : r + 1], h_r, tier, passes=passes)
        q_all[r] = q_r[0]
        s_all[r] = s_r[0]
    w_hat = (s_all.astype(np.float64)[:, None] * s_blk_exp) * q_all.astype(np.float64)
    return w_hat, s_all, s_blk


def optimize_dl1_gha_crest_torch(
    w_raw: torch.Tensor,
    su_inv_f16: torch.Tensor,
    gha_iters: int = 16,
    num_random: int = 8,
    seed: int = DEFAULT_SIGN_SEED,
) -> torch.Tensor:
    """Direct-L1 GHA sign search minimizing mean row crest factor `max(|w_rot|) / rms(w_rot)`.

    Preserves SmoothQuant magnitudes `|su_inv_f16|` bit-for-bit in F16 and optimizes only `±1` signs.
    """
    if gha_iters <= 0 and num_random <= 0:
        return su_inv_f16

    w = w_raw.to(torch.float32)
    squeeze_out = w.ndim == 2
    if squeeze_out:
        w = w.unsqueeze(0)
    b_cnt, _n, k = w.shape
    dev = w.device

    su_in = su_inv_f16.to(device=dev, dtype=torch.float16)
    if su_in.ndim == 1:
        su_mag = su_in.abs().unsqueeze(0).expand(b_cnt, k).contiguous()
        d_init = torch.where(su_in < 0, -1.0, 1.0).to(device=dev, dtype=torch.float32).unsqueeze(0).expand(b_cnt, k).contiguous()
    else:
        su_mag = su_in.abs()
        d_init = torch.where(su_in < 0, -1.0, 1.0).to(device=dev, dtype=torch.float32)

    inv_mag = 1.0 / torch.clamp(su_mag.to(torch.float32), min=1e-6)
    w_s = w * inv_mag.unsqueeze(1)  # [B, N, K]

    def _eval_crest(d_cur: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_rot = full_row_rotate_torch(w_s * d_cur.unsqueeze(1))
        row_rms = torch.sqrt(torch.mean(w_rot * w_rot, dim=-1) + 1e-12)
        max_abs = w_rot.abs().amax(dim=-1)
        crest = (max_abs / row_rms).mean(dim=1)  # [B]
        return crest, w_rot

    d_best = d_init.clone()
    c_best, _ = _eval_crest(d_best)

    if num_random > 0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)
        for _ in range(int(num_random)):
            bits_r = torch.randint(0, 2, (b_cnt, k), generator=gen, dtype=torch.int8)
            d_cand = (bits_r.to(device=dev, dtype=torch.float32) * 2.0) - 1.0
            c_cand, _ = _eval_crest(d_cand)
            keep = c_cand < c_best
            if keep.any():
                d_best = torch.where(keep.unsqueeze(1), d_cand, d_best)
                c_best = torch.where(keep, c_cand, c_best)

    flip_ladder = [m for m in (64, 32, 16, 8, 4, 2, 1) if m <= max(1, k // 4)]
    if 1 not in flip_ladder:
        flip_ladder.append(1)

    for _it in range(int(gha_iters)):
        _, w_rot = _eval_crest(d_best)
        row_rms = torch.sqrt(torch.mean(w_rot * w_rot, dim=-1, keepdim=True) + 1e-12)
        z = w_rot / row_rms
        # L6 peak-crushing gradient to reduce crest factor max(|w_rot|)/rms(w_rot)
        g_rot = (z.abs().pow(5) * torch.sign(z)) * row_rms
        g_in = full_row_inv_rotate_torch(g_rot)
        grad_d = (w_s * g_in).sum(dim=1)  # [B, K]
        gain = d_best * grad_d
        order = torch.argsort(-gain, dim=-1)

        improved_any = False
        best_iter_d = d_best
        best_iter_c = c_best
        for m in flip_ladder:
            top_idx = order[:, :m]
            top_gain = torch.gather(gain, 1, top_idx)
            flip_mask = torch.zeros_like(d_best, dtype=torch.bool)
            flip_mask.scatter_(1, top_idx, top_gain > 0.0)
            if not flip_mask.any():
                continue
            d_cand = torch.where(flip_mask, -d_best, d_best)
            c_cand, _ = _eval_crest(d_cand)
            keep = c_cand < best_iter_c
            if keep.any():
                best_iter_d = torch.where(keep.unsqueeze(1), d_cand, best_iter_d)
                best_iter_c = torch.where(keep, c_cand, best_iter_c)
                improved_any = True

        if improved_any:
            d_best = best_iter_d
            c_best = best_iter_c
        else:
            break

    su_out = (su_mag * d_best.to(torch.float16)).to(torch.float16)
    return su_out[0] if squeeze_out else su_out


def run_synthetic_gate(seed: int = 42) -> Dict[str, Any]:
    """Run synthetic N(0,1) + correlated-Hessian + blk-256 + GHA gate (zero real weights)."""
    rng = np.random.default_rng(seed)
    n_rows, k_dim = 32, 512
    w_n01 = rng.standard_normal((n_rows, k_dim)).astype(np.float64)

    # Synthetic correlated Hessian
    q_orth, _ = np.linalg.qr(rng.standard_normal((k_dim, k_dim)))
    eigs = (1.0 + np.arange(k_dim, dtype=np.float64) / 8.0) ** (-1.3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        h_corr = (q_orth * eigs[None, :]) @ q_orth.T
    h_corr = 0.5 * (h_corr + h_corr.T)
    h_corr[np.arange(k_dim), np.arange(k_dim)] += 0.01 * np.mean(np.diag(h_corr))

    results: Dict[str, Any] = {"tiers": {}, "scalar": {}, "blk256_skewed": {}, "gha_crest": {}}

    # 1. Scalar T2/T3/T4/T5 baselines
    for bits in (2, 3, 4, 5):
        wh_rtn, _ = quantize_scalar_tier_np(w_n01, bits=bits)
        wh_ldlq, h_db = quantize_scalar_tier_np(w_n01, bits=bits, h_rot=h_corr)
        results["scalar"][f"T{bits}"] = {
            "bpw": float(bits),
            "rtn_n01": sqnr_stats_db(w_n01, wh_rtn),
            "ldlq_h_db": h_db,
        }

    # 2. Direct-L1 tiers (fractional + integer reference)
    tiers = ("dl1_2.5b", "dl1_3b", "dl1_3.5b", "dl1_4b", "dl1_4.5b", "dl1_4.5b_l13")
    w_t = torch.from_numpy(w_n01.astype(np.float32)).unsqueeze(0)
    h_t = torch.from_numpy(h_corr).unsqueeze(0)
    for tier in tiers:
        spec = get_dl1_spec(tier)
        q_rtn, s_rtn, pk_rtn = quantize_dl1_rtn_np(w_n01, tier, passes=2)
        assert np.array_equal(unpack_dl1_stream_np(pk_rtn, tier), q_rtn)
        wh_rtn = s_rtn.astype(np.float64)[:, None] * q_rtn.astype(np.float64)

        q_ldlq, s_ldlq, pk_ldlq = quantize_dl1_stream_ldlq_batch_torch(
            w_t, h_t, tier, lookahead_steps=6, passes=2, cd_iters=2
        )
        q_l_np = q_ldlq[0].numpy()
        assert np.array_equal(unpack_dl1_stream_np(pk_ldlq[0].numpy(), tier), q_l_np)
        wh_ldlq = s_ldlq[0].numpy().astype(np.float64)[:, None] * q_l_np.astype(np.float64)

        results["tiers"][tier] = {
            "bpw": spec.bpw,
            "l_bits": spec.l_bits,
            "fresh_bits": spec.fresh_bits,
            "n_states": spec.n_states,
            "bytes_per_blk": spec.bytes_per_blk,
            "rtn_n01": sqnr_stats_db(w_n01, wh_rtn),
            "ldlq_h_db": hessian_sqnr_db(w_n01, wh_ldlq, h_corr),
        }

    # 3. Block-256 FP8 E4M3 scale test on both N(0,1) and block-variance-skewed synthetic weights
    blk_scales = np.tile(np.array([[0.45, 1.85]], dtype=np.float64), (n_rows, 1))
    w_skew = w_n01 * np.repeat(blk_scales, DL1_BLOCK_WEIGHTS, axis=1)
    for label, w_cur in (("n01", w_n01), ("block_skewed", w_skew)):
        entry = {}
        for tier in ("dl1_3.5b", "dl1_4.5b"):
            q_row, s_row, _ = quantize_dl1_rtn_np(w_cur, tier, passes=2)
            wh_row = s_row.astype(np.float64)[:, None] * q_row.astype(np.float64)
            wh_blk, _, _ = quantize_dl1_blk256_fp8_np(w_cur, tier, passes=2)
            st_row = sqnr_stats_db(w_cur, wh_row)
            st_blk = sqnr_stats_db(w_cur, wh_blk)
            entry[tier] = {
                "row_only": st_row,
                "blk256_fp8": st_blk,
                "delta_mean_db": st_blk["mean_db"] - st_row["mean_db"],
                "delta_p01_db": st_blk["p01_db"] - st_row["p01_db"],
            }
        results["blk256_skewed"][label] = entry

    # 4. Direct-L1 GHA crest-factor sign search on synthetic heavy-tailed pre-rotation matrix
    # Construct synthetic matrix with localized channel spikes so rotation signs affect crest factor
    w_spike = rng.standard_normal((n_rows, k_dim)).astype(np.float32)
    w_spike[:, ::16] *= 6.0
    w_spike_t = torch.from_numpy(w_spike)
    su_init = torch.ones((k_dim,), dtype=torch.float16)
    t0 = time.perf_counter()
    su_gha = optimize_dl1_gha_crest_torch(w_spike_t, su_init, gha_iters=16, num_random=8, seed=seed)
    gha_s = time.perf_counter() - t0

    w_rot_base = full_row_rotate_torch(w_spike_t / su_init.float().unsqueeze(0)).numpy().astype(np.float64)
    w_rot_gha = full_row_rotate_torch(w_spike_t / su_gha.float().unsqueeze(0)).numpy().astype(np.float64)
    crest_base = float(np.mean(np.max(np.abs(w_rot_base), axis=1) / np.sqrt(np.mean(w_rot_base ** 2, axis=1))))
    crest_gha = float(np.mean(np.max(np.abs(w_rot_gha), axis=1) / np.sqrt(np.mean(w_rot_gha ** 2, axis=1))))

    gha_tiers = {}
    for tier in ("dl1_3.5b", "dl1_4.5b"):
        qb, sb, _ = quantize_dl1_rtn_np(w_rot_base, tier, passes=2)
        qg, sg, _ = quantize_dl1_rtn_np(w_rot_gha, tier, passes=2)
        st_b = sqnr_stats_db(w_rot_base, sb.astype(np.float64)[:, None] * qb.astype(np.float64))
        st_g = sqnr_stats_db(w_rot_gha, sg.astype(np.float64)[:, None] * qg.astype(np.float64))
        gha_tiers[tier] = {
            "base_mean_db": st_b["mean_db"],
            "gha_mean_db": st_g["mean_db"],
            "delta_mean_db": st_g["mean_db"] - st_b["mean_db"],
            "delta_p01_db": st_g["p01_db"] - st_b["p01_db"],
        }
    results["gha_crest"] = {
        "crest_base": crest_base,
        "crest_gha": crest_gha,
        "gha_time_s": gha_s,
        "tiers": gha_tiers,
    }
    return results


def run_real_slice_gate(model_dir: str, layers: Sequence[int] = (0, 15, 39)) -> Dict[str, Any]:
    """Owner-approved real-model slice gate on `L00/L15/L39` (< 1 GiB RAM).

    Evaluates `dl1_2.5b / 3.5b / 4.5b / 4.5b_l13` + `blk-256 FP8` + `Direct-L1 GHA` against T3-0 kill-switch bars.
    """
    from safetensors import safe_open
    import json as _json

    mdir = Path(model_dir)
    idx_path = mdir / "model.safetensors.index.json"
    if not idx_path.exists():
        raise FileNotFoundError(f"missing {idx_path}")
    weight_map = _json.loads(idx_path.read_text())["weight_map"]

    def _load_tensor(name: str) -> torch.Tensor:
        fname = weight_map[name]
        with safe_open(str(mdir / fname), framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    def _resolve_key(l_idx: int, proj: str) -> str:
        cand1 = f"model.language_model.layers.{l_idx}.mlp.experts.{proj}"
        if cand1 in weight_map:
            return cand1
        cand2 = f"model.layers.{l_idx}.mlp.experts.{proj}"
        if cand2 in weight_map:
            return cand2
        raise KeyError(f"missing {cand1} or {cand2} in {idx_path}")

    dl1_tiers = ("dl1_2.5b", "dl1_3b", "dl1_3.5b", "dl1_4b", "dl1_4.5b", "dl1_4.5b_l13")
    slice_stats: Dict[str, List[Dict[str, float]]] = {t: [] for t in ("T4", "T5") + dl1_tiers}
    blk_gains: Dict[str, List[Dict[str, float]]] = {"dl1_3.5b": [], "dl1_4.5b": []}
    gha_gains: Dict[str, List[Dict[str, float]]] = {"dl1_3.5b": [], "dl1_4.5b": []}

    for l_idx in layers:
        for proj in ("down_proj", "gate_up_proj"):
            # Load first 4 experts -> [4, 256, K] (< 150 MiB total across all 3 layers)
            w_t = _load_tensor(_resolve_key(l_idx, proj))[:4, :256, :].to(torch.float32)
            w_flat = w_t.reshape(-1, w_t.shape[-1])
            w_rot = full_row_rotate_torch(w_flat).numpy().astype(np.float64)

            for scalar_name, bits in (("T4", 4), ("T5", 5)):
                wh_s, _ = quantize_scalar_tier_np(w_rot, bits=bits, h_rot=None)
                slice_stats[scalar_name].append(sqnr_stats_db(w_rot, wh_s))

            t_base = 0.0
            for tier in dl1_tiers:
                t0 = time.perf_counter()
                q_i8, s_f16, _ = quantize_dl1_rtn_np(w_rot, tier, passes=2)
                dt = time.perf_counter() - t0
                if tier in ("dl1_3.5b", "dl1_4.5b"):
                    t_base += dt
                slice_stats[tier].append(sqnr_stats_db(w_rot, s_f16.astype(np.float64)[:, None] * q_i8.astype(np.float64)))

            su_init = torch.ones((w_flat.shape[-1],), dtype=torch.float16)
            tg0 = time.perf_counter()
            su_gha = optimize_dl1_gha_crest_torch(w_flat, su_init, gha_iters=16, num_random=8)
            gha_dt = time.perf_counter() - tg0
            w_rot_g = full_row_rotate_torch(w_flat / su_gha.float().unsqueeze(0)).numpy().astype(np.float64)

            for tier in ("dl1_3.5b", "dl1_4.5b"):
                base_st = slice_stats[tier][-1]
                wh_blk, _, _ = quantize_dl1_blk256_fp8_np(w_rot, tier, passes=2)
                st_blk = sqnr_stats_db(w_rot, wh_blk)
                blk_gains[tier].append({
                    "mean_db": st_blk["mean_db"] - base_st["mean_db"],
                    "p01_db": st_blk["p01_db"] - base_st["p01_db"],
                })

                qg, sg, _ = quantize_dl1_rtn_np(w_rot_g, tier, passes=2)
                st_g = sqnr_stats_db(w_rot_g, sg.astype(np.float64)[:, None] * qg.astype(np.float64))
                gha_gains[tier].append({
                    "mean_db": st_g["mean_db"] - base_st["mean_db"],
                    "p01_db": st_g["p01_db"] - base_st["p01_db"],
                    "overhead_frac": gha_dt / max(t_base * 0.5, 1e-6),
                })

    mean_by_tier = {t: float(np.mean([x["mean_db"] for x in vals])) for t, vals in slice_stats.items()}
    p01_by_tier = {t: float(np.mean([x["p01_db"] for x in vals])) for t, vals in slice_stats.items()}
    blk_mean = {t: float(np.mean([x["mean_db"] for x in v])) for t, v in blk_gains.items()}
    blk_p01 = {t: float(np.mean([x["p01_db"] for x in v])) for t, v in blk_gains.items()}
    gha_mean = {t: float(np.mean([x["mean_db"] for x in v])) for t, v in gha_gains.items()}
    gha_p01 = {t: float(np.mean([x["p01_db"] for x in v])) for t, v in gha_gains.items()}
    gha_oh = {t: float(np.mean([x["overhead_frac"] for x in v])) for t, v in gha_gains.items()}

    return {
        "layers": list(layers),
        "tensors_per_layer": ["down_proj", "gate_up_proj"],
        "mean_db": mean_by_tier,
        "p01_db": p01_by_tier,
        "blk256_gain": {"mean_db": blk_mean, "p01_db": blk_p01},
        "gha_gain": {"mean_db": gha_mean, "p01_db": gha_p01, "overhead_frac": gha_oh},
        "verdict": {
            "dl1_3.5b_pass": mean_by_tier["dl1_3.5b"] >= BAR_DL1_3P5B_REAL_MEAN_DB,
            "dl1_4.5b_pass": mean_by_tier["dl1_4.5b"] >= BAR_DL1_4P5B_REAL_MEAN_DB,
            "blk256_pass": any(
                blk_mean[t] >= BAR_BLK256_MEAN_GAIN_DB or blk_p01[t] >= BAR_BLK256_P01_GAIN_DB
                for t in ("dl1_3.5b", "dl1_4.5b")
            ),
            "gha_pass": any(
                gha_mean[t] >= BAR_GHA_MEAN_GAIN_DB or gha_p01[t] >= BAR_GHA_P01_GAIN_DB
                for t in ("dl1_3.5b", "dl1_4.5b")
            ),
        },
    }


def _print_synthetic_report(res: Dict[str, Any]) -> None:
    print("=== T3-0 Synthetic Gate (N(0,1) + Correlated-Hessian Stream-LDLQ) ===")
    print(f"{'Format':14s} | {'bpw':>6s} | {'N(0,1) Mean':>11s} | {'N(0,1) p01':>10s} | {'LDLQ-H dB':>9s}")
    print("-" * 62)
    for name, d in res["scalar"].items():
        print(f"{name:14s} | {d['bpw']:6.3f} | {d['rtn_n01']['mean_db']:9.2f} dB | {d['rtn_n01']['p01_db']:8.2f} dB | {d['ldlq_h_db']:7.2f} dB")
    for name, d in res["tiers"].items():
        print(f"{name:14s} | {d['bpw']:6.3f} | {d['rtn_n01']['mean_db']:9.2f} dB | {d['rtn_n01']['p01_db']:8.2f} dB | {d['ldlq_h_db']:7.2f} dB")

    print("\n=== Block-256 FP8 E4M3 Scale (+0.03125 bpw) ===")
    for dist_name, tiers in res["blk256_skewed"].items():
        for tier, d in tiers.items():
            print(
                f"  [{dist_name:12s}] {tier:10s}: row={d['row_only']['mean_db']:.2f} dB, "
                f"blk256={d['blk256_fp8']['mean_db']:.2f} dB (delta mean={d['delta_mean_db']:+.2f} dB, p01={d['delta_p01_db']:+.2f} dB)"
            )

    print("\n=== Direct-L1 GHA Crest-Factor Sign Search ===")
    g = res["gha_crest"]
    print(f"  Crest factor: {g['crest_base']:.3f} -> {g['crest_gha']:.3f} ({g['gha_time_s']:.2f}s)")
    for tier, d in g["tiers"].items():
        print(f"  {tier:10s}: base={d['base_mean_db']:.2f} dB -> gha={d['gha_mean_db']:.2f} dB (delta mean={d['delta_mean_db']:+.2f} dB, p01={d['delta_p01_db']:+.2f} dB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 3 Stage T3-0 Local Gate")
    ap.add_argument("--synthetic-only", action="store_true", help="Run purely synthetic N(0,1) + Hessian + blk-256 + GHA gate")
    ap.add_argument("--real-slice", action="store_true", help="Run owner-approved L00/L15/L39 real-model slice gate")
    ap.add_argument("--model-dir", default="/Volumes/bulk/models/Qwen4/Qwen4-35B-A3B", help="Model directory for --real-slice")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    if not args.synthetic_only and not args.real_slice:
        ap.error("specify --synthetic-only or --real-slice")

    if args.synthetic_only:
        res = run_synthetic_gate(seed=args.seed)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            _print_synthetic_report(res)
    if args.real_slice:
        res_r = run_real_slice_gate(args.model_dir)
        print(json.dumps(res_r, indent=2))


if __name__ == "__main__":
    main()
