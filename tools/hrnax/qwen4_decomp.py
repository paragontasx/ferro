#!/usr/bin/env python3
"""Gate G1 Cloud Error Decomposition & Architecture Lock for Qwen4-35B-A3B (`hrnax-v6`).

Runs on Colab Pro G4 (96 GB Blackwell) over blind `sealed_128` (`65,536` tokens) with the BF16
text core resident once (`~65.26 GiB` VRAM) and pre-gathered Layer-1 PLE outputs (`ple_bf16` &
`ple_q8`, `0 GiB` PLE table VRAM):
  0. Single-pass BF16 teacher baseline + `calib_512` (`262,144` tokens) routing/Zipf/`g^2`/Kish
     `n_eff`/SwiGLU-Jacobian scan + offline teacher top-64 logit cache & exact `NextAttnHcMixed`
     DFlash2 taps (`layers[20, 24, 28, 32, 36]`) flushed atomically to Drive.
  1. PLE `Q8` vs `BF16` exact FP64 KL & Top-1 agreement (confirms `<= 0.001` KL).
  2. All-experts-native floors: `T8` DeltaNet (`+0.94 GiB` BF16 upgrade trigger if `> 0.0008` KL),
     `T8` QSA, `T8` shared expert, `Zipf 16K/232K` head, `INT8 block_128` embed (HC & indexer BF16).
  3. MoE sensitivity matrix: uniform `T8`, `T6`, `T5`, `T4`, asymmetric `gu=T4/dn=T6` vs
     `gu=T6/dn=T4`, and single-layer `T4` sensitivity on `L0, L1, L2, L19, L20, L38, L39`.
  4. Clean-room v3 PTQ ablations:
       - Equilibration A/B: Cauchy-Schwarz `heq (alpha=0.25)` vs `SmoothQuant (alpha=0.50)`.
       - Representative 5-layer (`L0, L1, L20, L38, L39`) step-by-step ablation:
         RTN -> Equil -> `g^2`+Kish GPTQ+Stage-2 `H_down`+CD -> `+` FP64 Cholesky `hrq_su` polish.
       - Optional `T5` gate: exact MCKP 3-tier `T4/T6/T8` vs 4-tier `T4/T5/T6/T8` at equal
         `16.70 GiB` MoE cap (`adopt_t5` iff gain `>= 0.0020` KL).
       - `Q1-128G` zero-4-bit `T8/T6` MCKP baseline check at `23.70 GiB` MoE cap.

Every measurement is atomically checkpointed to Drive immediately upon completion so runs are
100% crash-resumable. Pure-Python decision rules (`decide_gate_g1_locks`) remain zero-dependency
for offline unit testing in `./check.sh`.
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

PLE_Q8_MAX_KL_BAR = 0.0010
DELTANET_BF16_PROMOTE_KL_THRESHOLD = 0.0008
ASYMMETRIC_GU_DN_RATIO_THRESHOLD = 1.35
EARLY_LAYER_OUTLIER_RATIO = 1.50
T5_ADOPT_MIN_KL_GAIN = 0.0020

G1_PROBE_LAYERS: Tuple[int, ...] = (0, 1, 2, 19, 20, 38, 39)
G1_PTQ_ABLATION_LAYERS: Tuple[int, ...] = (0, 1, 20, 38, 39)
S1_MOE_CAP_BYTES = int(16.70 * (1024**3))
Q1_MOE_CAP_BYTES = int(23.70 * (1024**3))


@dataclass(frozen=True)
class GateG1Measurements:
    ple_q8_kl: float
    ple_q8_top1: float
    deltanet_t8_kl: float
    qsa_t8_kl: float
    shared_expert_t8_kl: float
    zipf_head_kl: float
    int8_embed_kl: float
    moe_all_t8_kl: float
    moe_all_t6_kl: float
    moe_all_t4_kl: float
    moe_gu_t4_dn_t6_kl: float
    moe_gu_t6_dn_t4_kl: float
    per_layer_t4_kl: Dict[int, float]
    # v3 Gate G1 PTQ & T5 ablations (PLAN-qwen4-hrnax-ultimate.md v3 §0 item 8):
    moe_all_t5_kl: Optional[float] = None
    s1_t4_t6_t8_kl: Optional[float] = None
    s1_t4_t5_t6_t8_kl: Optional[float] = None
    heq_alpha025_kl: Optional[float] = None
    smoothquant_alpha050_kl: Optional[float] = None


def compute_top64_kl_and_top1_np(teacher_logits: Any, student_logits: Any, top_k: int = 64) -> Tuple[float, float]:
    """Exact FP64-accumulated KL(P_teacher || P_student) over top-k teacher logits + Top-1 agreement."""
    import numpy as np

    t = np.asarray(teacher_logits, dtype=np.float64)
    s = np.asarray(student_logits, dtype=np.float64)
    if t.shape != s.shape or t.ndim < 2:
        raise ValueError(f"logit shape mismatch: {t.shape} vs {s.shape}")
    t2 = t.reshape(-1, t.shape[-1])
    s2 = s.reshape(-1, s.shape[-1])
    k = min(top_k, t2.shape[1])

    top1 = float(np.mean(np.argmax(t2, axis=1) == np.argmax(s2, axis=1)))

    t_lse = np.log(np.sum(np.exp(t2 - np.max(t2, axis=1, keepdims=True)), axis=1, keepdims=True)) + np.max(
        t2, axis=1, keepdims=True
    )
    s_lse = np.log(np.sum(np.exp(s2 - np.max(s2, axis=1, keepdims=True)), axis=1, keepdims=True)) + np.max(
        s2, axis=1, keepdims=True
    )
    log_pt = t2 - t_lse
    log_ps = s2 - s_lse

    idx = np.argpartition(t2, -k, axis=1)[:, -k:]
    rows = np.arange(t2.shape[0])[:, None]
    lpt = log_pt[rows, idx]
    lps = log_ps[rows, idx]
    pt = np.exp(lpt)
    kl = np.sum(pt * (lpt - lps), axis=1)
    return float(np.mean(np.maximum(kl, 0.0))), top1


def decide_gate_g1_locks(m: GateG1Measurements) -> Dict[str, Any]:
    """Deterministic Gate G1 decision rule locking Q1-128G and S1-32G non-expert & layer-floor configs."""
    ple_ok = m.ple_q8_kl <= PLE_Q8_MAX_KL_BAR
    promote_deltanet_bf16 = m.deltanet_t8_kl > DELTANET_BF16_PROMOTE_KL_THRESHOLD

    dn_err = max(m.moe_gu_t6_dn_t4_kl - m.moe_all_t6_kl, 1e-9)
    gu_err = max(m.moe_gu_t4_dn_t6_kl - m.moe_all_t6_kl, 1e-9)
    dn_to_gu_ratio = dn_err / gu_err
    asymmetric_gu_dn = (dn_to_gu_ratio >= ASYMMETRIC_GU_DN_RATIO_THRESHOLD) or (
        (1.0 / dn_to_gu_ratio) >= ASYMMETRIC_GU_DN_RATIO_THRESHOLD
    )

    early_floor_layers: List[int] = []
    if m.per_layer_t4_kl:
        max_lyr = max(m.per_layer_t4_kl.keys())
        non_tail_vals = sorted(
            v for k, v in m.per_layer_t4_kl.items() if k < max_lyr - 1 or k in (0, 1, 2)
        )
        med = non_tail_vals[len(non_tail_vals) // 2]
        for lyr in (0, 1, 2):
            if lyr in m.per_layer_t4_kl and m.per_layer_t4_kl[lyr] >= EARLY_LAYER_OUTLIER_RATIO * max(med, 1e-9):
                early_floor_layers.append(lyr)

    tail_floor_layers = 2
    q1_deltanet_tier = "bf16" if promote_deltanet_bf16 else "t8"
    q1_extra_gib = 0.94 if promote_deltanet_bf16 else 0.0

    t5_kl_gain: Optional[float] = None
    adopt_t5 = False
    if m.s1_t4_t6_t8_kl is not None and m.s1_t4_t5_t6_t8_kl is not None:
        t5_kl_gain = float(m.s1_t4_t6_t8_kl) - float(m.s1_t4_t5_t6_t8_kl)
        adopt_t5 = t5_kl_gain >= T5_ADOPT_MIN_KL_GAIN

    if m.heq_alpha025_kl is not None and m.smoothquant_alpha050_kl is not None:
        equilibration_winner = (
            "heq_alpha025"
            if float(m.heq_alpha025_kl) <= float(m.smoothquant_alpha050_kl)
            else "smoothquant_alpha050"
        )
    else:
        equilibration_winner = "heq_alpha025"

    return {
        "gate_g1_ple_q8_pass": ple_ok,
        "ple_q8_kl": m.ple_q8_kl,
        "ple_q8_top1": m.ple_q8_top1,
        "equilibration_winner": equilibration_winner,
        "t5_gate": {
            "adopt_t5": adopt_t5,
            "kl_gain": None if t5_kl_gain is None else round(t5_kl_gain, 6),
            "threshold": T5_ADOPT_MIN_KL_GAIN,
            "requires_gate_g0_silicon": adopt_t5,
        },
        "q1_128g": {
            "deltanet_tier": q1_deltanet_tier,
            "qsa_tier": "bf16",
            "shared_expert_tier": "t8",
            "head_tier": "t8",
            "int8_embed": False,
            "promote_deltanet_bf16": promote_deltanet_bf16,
            "deltanet_extra_gib": q1_extra_gib,
        },
        "s1_32g": {
            "deltanet_tier": "t8",
            "qsa_tier": "t8",
            "shared_expert_tier": "t8",
            "head_tier": "zipf_t8_t4",
            "head_t8_rows": 16_384,
            "int8_embed": True,
            "allowed_expert_tiers": ["t4", "t5", "t6", "t8"] if adopt_t5 else ["t4", "t6", "t8"],
            "asymmetric_gu_dn": asymmetric_gu_dn,
            "dn_to_gu_kl_ratio": round(dn_to_gu_ratio, 3),
            "tail_floor_layers": tail_floor_layers,
            "early_floor_layers": early_floor_layers,
        },
        "summary_kl": {
            "deltanet_t8": m.deltanet_t8_kl,
            "qsa_t8": m.qsa_t8_kl,
            "shared_expert_t8": m.shared_expert_t8_kl,
            "zipf_head": m.zipf_head_kl,
            "int8_embed": m.int8_embed_kl,
            "moe_all_t8": m.moe_all_t8_kl,
            "moe_all_t6": m.moe_all_t6_kl,
            "moe_all_t5": m.moe_all_t5_kl,
            "moe_all_t4": m.moe_all_t4_kl,
            "moe_gu_t4_dn_t6": m.moe_gu_t4_dn_t6_kl,
            "moe_gu_t6_dn_t4": m.moe_gu_t6_dn_t4_kl,
            "heq_alpha025": m.heq_alpha025_kl,
            "smoothquant_alpha050": m.smoothquant_alpha050_kl,
            "s1_t4_t6_t8": m.s1_t4_t6_t8_kl,
            "s1_t4_t5_t6_t8": m.s1_t4_t5_t6_t8_kl,
        },
    }


def summarize_zipf_curve(hit_counts: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """Summarize routing concentration across all `L x E` experts on `calib_512`."""
    n_layers = len(hit_counts)
    if n_layers == 0:
        raise ValueError("empty hit_counts")
    n_experts = len(hit_counts[0])
    top8_shares: List[float] = []
    top20_shares: List[float] = []
    top36_shares: List[float] = []
    dead_experts = 0
    for row in hit_counts:
        tot = sum(int(x) for x in row)
        dead_experts += sum(1 for x in row if int(x) == 0)
        s = sorted((int(x) for x in row), reverse=True)
        denom = max(1, tot)
        top8_shares.append(sum(s[:8]) / denom)
        top20_shares.append(sum(s[:20]) / denom)
        top36_shares.append(sum(s[:36]) / denom)
    return {
        "num_layers": n_layers,
        "num_experts": n_experts,
        "dead_experts": dead_experts,
        "mean_top8_share": sum(top8_shares) / n_layers,
        "mean_top20_share": sum(top20_shares) / n_layers,
        "mean_top36_share": sum(top36_shares) / n_layers,
    }


def atomic_write_json(path: Path | str, obj: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(obj, fp, indent=2)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_str, p)
    except BaseException:
        if os.path.exists(tmp_str):
            os.unlink(tmp_str)
        raise


def _atomic_torch_save(path: Path | str, payload: Any) -> None:
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=".tmp-", suffix=p.suffix or ".pt", dir=str(p.parent))
    os.close(fd)
    try:
        torch.save(payload, tmp_str)
        os.replace(tmp_str, p)
    except BaseException:
        if os.path.exists(tmp_str):
            os.unlink(tmp_str)
        raise


# ---------------------------------------------------------------------------
# GPU-accelerated HR-NAX v6 Gate G1 simulators & Cholesky hrq_su polish
# ---------------------------------------------------------------------------

_TIER_CLIP_CFG: Dict[str, Tuple[int, int, float, float, int]] = {
    # tier: (q_min, q_max, max_level, clip_min, default_clip_steps)
    "t8": (-128, 127, 127.5, 0.92, 6),
    "t6": (-32, 31, 31.5, 0.80, 16),
    "t5": (-16, 15, 15.5, 0.72, 16),
    "t4": (-8, 7, 7.5, 0.65, 16),
}


def quantize_dequant_hrnax_torch(
    w: Any,
    tier: str,
    su_inv_f16: Optional[Any] = None,
    tensor_name: str = "w",
    clip_steps: Optional[int] = None,
    chunk_experts: int = 32,
) -> Any:
    """Exact HR-NAX v6 Hadamard-rotated per-row clipped mid-riser quantize+dequant on GPU.

    Supports both 2D `[N, K]` and 3D `[E, N, K]` (expert-batched) tensors cleanly within `< 300 MiB`
    scratch. `tier="bf16"` returns `w` unchanged.
    """
    import torch
    from .quant import MIN_SCALE_F16
    from .rotation import full_row_inv_rotate_torch, full_row_rotate_torch, tensor_signs_torch

    if tier == "bf16":
        return w
    if tier not in _TIER_CLIP_CFG:
        raise ValueError(f"unsupported tier {tier!r}")
    q_min, q_max, max_level, clip_min, def_steps = _TIER_CLIP_CFG[tier]
    steps = def_steps if clip_steps is None else int(clip_steps)

    k = w.shape[-1]
    if k % 128 != 0:
        raise ValueError(f"HR-NAX requires K % 128 == 0, got shape {tuple(w.shape)}")

    if w.ndim == 3 and w.shape[0] > chunk_experts:
        e_tot = w.shape[0]
        out = torch.empty_like(w)
        for e0 in range(0, e_tot, chunk_experts):
            e1 = min(e0 + chunk_experts, e_tot)
            su_sub = None
            if su_inv_f16 is not None:
                su_sub = su_inv_f16[e0:e1] if su_inv_f16.ndim == 2 else su_inv_f16
            out[e0:e1] = quantize_dequant_hrnax_torch(
                w[e0:e1],
                tier=tier,
                su_inv_f16=su_sub,
                tensor_name=tensor_name,
                clip_steps=steps,
                chunk_experts=chunk_experts,
            )
        return out

    # Now w is [N, K] or [B, N, K] where B <= chunk_experts.
    if su_inv_f16 is None:
        su_f16 = tensor_signs_torch(tensor_name, k, device=w.device, dtype=torch.float16)
    else:
        su_f16 = su_inv_f16.to(device=w.device, dtype=torch.float16)

    su_f32 = su_f16.float()
    if su_f32.ndim == 1:
        su_mul = su_f32.reshape(*([1] * (w.ndim - 1)), k)
    else:
        su_mul = su_f32.unsqueeze(-2)  # [B, 1, K]
    su_exact = 1.0 / su_mul

    w_rot = full_row_rotate_torch(w.float() * su_exact)  # [..., N, K] FP32
    row_max = w_rot.abs().amax(dim=-1)  # [..., N]
    zero_mask = row_max == 0.0
    raw_s = torch.where(zero_mask, torch.ones_like(row_max), row_max / max_level)
    best_s = torch.clamp(raw_s, min=MIN_SCALE_F16).to(torch.float16).float()

    if steps > 1:
        best_err = torch.full_like(row_max, float("inf"))
        denom = float(steps - 1)
        for st in range(steps):
            ratio = clip_min + (1.0 - clip_min) * (st / denom)
            cand = torch.clamp(
                torch.where(zero_mask, torch.ones_like(row_max), (row_max * ratio) / max_level),
                min=MIN_SCALE_F16,
            ).to(torch.float16).float()
            q = torch.clamp(torch.floor(w_rot / cand.unsqueeze(-1)), q_min, q_max)
            diff = w_rot - cand.unsqueeze(-1) * (q + 0.5)
            err = (diff * diff).sum(dim=-1)
            better = (~zero_mask) & (err < best_err)
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, cand, best_s)

    s_f16 = torch.clamp(best_s, min=MIN_SCALE_F16).to(torch.float16).float()
    q_final = torch.clamp(torch.floor(w_rot / s_f16.unsqueeze(-1)), q_min, q_max)
    q_final = torch.where(zero_mask.unsqueeze(-1), torch.zeros_like(q_final), q_final)
    w_hat_rot = s_f16.unsqueeze(-1) * (q_final + 0.5)
    w_hat = full_row_inv_rotate_torch(w_hat_rot) * su_mul
    return w_hat.to(w.dtype)


def compute_equilibration_su_torch(
    w: Any,
    h_diag: Any,
    mode: str = "heq",
    alpha: Optional[float] = None,
    tensor_name: str = "group",
) -> Any:
    """GPU equilibration returning `su_inv_f16` (`[K]` for 2D `w` or `[E, K]` for 3D `w`)."""
    import torch
    from .quant import MIN_SCALE_F16
    from .rotation import tensor_signs_torch

    wf = w.float()
    k = wf.shape[-1]
    hd = torch.clamp(h_diag.to(device=w.device, dtype=torch.float32), min=1e-12)
    signs = tensor_signs_torch(tensor_name, k, device=w.device, dtype=torch.float32)

    if mode == "heq":
        a = 0.25 if alpha is None else float(alpha)
        w_msq = torch.clamp(wf.pow(2).mean(dim=-2), min=1e-12)  # [K] or [E, K]
        raw_mag = torch.pow(w_msq / hd, a)
    elif mode == "smoothquant":
        a = 0.50 if alpha is None else float(alpha)
        w_max = torch.clamp(wf.abs().amax(dim=-2), min=1e-12)
        raw_mag = torch.pow(w_max / torch.sqrt(hd), a)
    else:
        raise ValueError(f"unknown equilibration mode {mode!r}")

    log_mean = torch.log(torch.clamp(raw_mag, min=1e-12)).mean(dim=-1, keepdim=True)
    mag = torch.clamp(raw_mag / torch.exp(log_mean), min=0.1, max=10.0)
    su_f16 = (mag * signs).to(torch.float16)
    bad = (~torch.isfinite(su_f16)) | (su_f16.abs().float() < MIN_SCALE_F16)
    if torch.any(bad):
        fallback = signs.expand_as(mag).to(torch.float16)
        su_f16 = torch.where(bad, fallback, su_f16)
    return su_f16


def quantize_dequant_zipf_head_torch(
    lm_head: Any,
    vocab_perm: Sequence[int],
    t8_rows: int = 16_384,
    chunk_rows: int = 16_384,
) -> Any:
    """Simulate exact `hrnax-v6` Zipf head (`t8_rows` in `T8`, rest in `T4`) with `< 256 MiB` scratch."""
    import torch

    dev = lm_head.device
    perm = torch.tensor(vocab_perm, device=dev, dtype=torch.long)
    out = torch.empty_like(lm_head)
    v = lm_head.shape[0]
    for r0 in range(0, v, chunk_rows):
        r1 = min(r0 + chunk_rows, v)
        idx = perm[r0:r1]
        sub = lm_head[idx]
        if r1 <= t8_rows:
            q_sub = quantize_dequant_hrnax_torch(sub, "t8", tensor_name="lm_head")
        elif r0 >= t8_rows:
            q_sub = quantize_dequant_hrnax_torch(sub, "t4", tensor_name="lm_head")
        else:
            cut = t8_rows - r0
            q_hi = quantize_dequant_hrnax_torch(sub[:cut], "t8", tensor_name="lm_head")
            q_lo = quantize_dequant_hrnax_torch(sub[cut:], "t4", tensor_name="lm_head")
            q_sub = torch.cat([q_hi, q_lo], dim=0)
        out[idx] = q_sub
    return out


def quantize_dequant_embed_int8_torch(embed_tokens: Any, block_size: int = 128) -> Any:
    """Exact symmetric per-block INT8 (`block_size=128`, F16 scales) embed quantize+dequant."""
    import torch
    from .quant import MIN_SCALE_F16

    v, h = embed_tokens.shape
    nb = h // block_size
    out = torch.empty_like(embed_tokens)
    for r0 in range(0, v, 32_768):
        r1 = min(r0 + 32_768, v)
        blk = embed_tokens[r0:r1].float().reshape(-1, nb, block_size)
        max_abs = blk.abs().amax(dim=-1, keepdim=True)
        zero = max_abs == 0.0
        s = torch.clamp(torch.where(zero, torch.ones_like(max_abs), max_abs / 127.0), min=MIN_SCALE_F16).to(
            torch.float16
        ).float()
        q = torch.clamp(torch.round(blk / s), -127.0, 127.0)
        q = torch.where(zero, torch.zeros_like(q), q)
        out[r0:r1] = (q * s).reshape(-1, h).to(embed_tokens.dtype)
    return out


def polish_hrq_su_cholesky_torch(
    w_orig: Any,
    q_int: Any,
    s_f16: Any,
    su_inv_f16: Any,
    hessian: Any,
    damp_rel: float = 1e-3,
    backtrack_steps: Sequence[float] = (1.0, 0.5, 0.25),
    refit_s: bool = True,
) -> Tuple[Any, Any, float, float, float]:
    """GPU FP64 Cholesky `hrq_su` polish + strictly monotonic F16 `hrq_s` refit (~2 ms/expert on G4)."""
    import torch
    from .quant import MIN_SCALE_F16
    from .rotation import full_row_inv_rotate_torch

    dev = w_orig.device
    h = hessian.to(device=dev, dtype=torch.float64)
    h = 0.5 * (h + h.T)
    k = h.shape[0]
    w64 = w_orig.to(device=dev, dtype=torch.float64)
    q64 = q_int.to(device=dev, dtype=torch.float64)
    s_cur_f16 = s_f16.to(device=dev, dtype=torch.float16).reshape(-1).clone()
    u_cur_f16 = su_inv_f16.to(device=dev, dtype=torch.float16).reshape(k).clone()
    u_cur = u_cur_f16.to(torch.float64)

    m0 = full_row_inv_rotate_torch(q64 + 0.5)
    m = m0 * s_cur_f16.to(torch.float64).unsqueeze(1)

    def _loss(m_mat: Any, u_vec: Any) -> float:
        diff = m_mat * u_vec.unsqueeze(0) - w64
        return float(((diff @ h) * diff).sum().item())

    loss_before = _loss(m, u_cur)
    best_loss = loss_before
    best_u_f16 = u_cur_f16.clone()
    accepted_eta = 0.0

    mtm = m.T @ m
    mtw = m.T @ w64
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
            cand_loss = _loss(m, cand_eff)
            if cand_loss < best_loss:
                best_loss = cand_loss
                best_u_f16 = cand_f16
                accepted_eta = float(eta)
                break

    best_s_f16 = s_cur_f16.clone()
    if refit_s:
        u_fin = best_u_f16.to(torch.float64).unsqueeze(0)
        z = m0 * u_fin
        zh = z @ h
        num = (w64 * zh).sum(dim=1)
        den = torch.clamp((z * zh).sum(dim=1), min=1e-18)
        s_cand_f16 = torch.clamp((num / den).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
        d_cur = z * s_cur_f16.to(torch.float64).unsqueeze(1) - w64
        d_new = z * s_cand_f16.to(torch.float64).unsqueeze(1) - w64
        l_cur = ((d_cur @ h) * d_cur).sum(dim=1)
        l_new = ((d_new @ h) * d_new).sum(dim=1)
        best_s_f16 = torch.where(l_new < l_cur, s_cand_f16, s_cur_f16)

    m_fin = m0 * best_s_f16.to(torch.float64).unsqueeze(1)
    loss_after = _loss(m_fin, best_u_f16.to(torch.float64))
    if loss_after > loss_before:
        return u_cur_f16, s_cur_f16, loss_before, loss_before, 0.0
    return best_u_f16, best_s_f16, loss_before, loss_after, accepted_eta


def _load_ple_gathered_torch(path: Path) -> Tuple[Any, List[int]]:
    """Read `ple_bf16.safetensors` or `ple_q8.safetensors` into CPU BF16 tensor `[N_seq, T, D]`."""
    import struct
    import torch
    from .qwen4_pack_ple import read_safetensors_header

    hdr = read_safetensors_header(path)
    e_emb = hdr.tensors["ple_embed"]
    e_lens = hdr.tensors["seq_lens"]
    with path.open("rb") as fp:
        fp.seek(hdr.data_start + e_emb.begin)
        raw_emb = fp.read(e_emb.nbytes)
        fp.seek(hdr.data_start + e_lens.begin)
        raw_lens = fp.read(e_lens.nbytes)
    lens = list(struct.unpack(f"<{e_lens.numel}I", raw_lens))
    emb = torch.frombuffer(bytearray(raw_emb), dtype=torch.bfloat16).reshape(e_emb.shape).clone()
    return emb, lens


def _compute_teacher_top64_from_x_final(
    model: Any,
    x_final: Any,
    top_k: int = 64,
    batch_size: int = 4,
    input_ids: Optional[Any] = None,
) -> Dict[str, Any]:
    """Stream `x_final [N_seq, T, H]` through `lm_head` -> `{top64_idx, top64_logp, argmax[, teacher_nll]}` on CPU."""
    import torch
    import torch.nn.functional as F

    n_seq, seq_len, _ = x_final.shape
    n_tok = n_seq * seq_len
    k = min(top_k, model.config.vocab_size)
    top_idx = torch.empty((n_tok, k), dtype=torch.int32)
    top_logp = torch.empty((n_tok, k), dtype=torch.float32)
    argmax_all = torch.empty((n_tok,), dtype=torch.int32)
    teacher_nll = torch.empty((n_seq, max(0, seq_len - 1)), dtype=torch.float32) if input_ids is not None else None

    cursor = 0
    with torch.no_grad():
        for i0 in range(0, n_seq, batch_size):
            i1 = min(i0 + batch_size, n_seq)
            bi = i1 - i0
            xb = x_final[i0:i1].to(device=model.device, dtype=model.lm_head.dtype)
            logits_3d = F.linear(xb, model.lm_head).float()
            logits = logits_3d.reshape(-1, model.config.vocab_size)
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            vals, idxs = torch.topk(logits, k=k, dim=-1, largest=True, sorted=True)
            cnt = logits.shape[0]
            top_idx[cursor : cursor + cnt].copy_(idxs.to(device="cpu", dtype=torch.int32))
            top_logp[cursor : cursor + cnt].copy_((vals - lse).to(device="cpu", dtype=torch.float32))
            argmax_all[cursor : cursor + cnt].copy_(idxs[:, 0].to(device="cpu", dtype=torch.int32))
            if teacher_nll is not None and seq_len > 1:
                lse_3d = lse.view(bi, seq_len, 1)
                tgt = input_ids[i0:i1, 1:].to(device=model.device, dtype=torch.long).unsqueeze(-1)
                nll_b = lse_3d[:, :-1, 0] - logits_3d[:, :-1, :].gather(-1, tgt).squeeze(-1)
                teacher_nll[i0:i1].copy_(nll_b.to(device="cpu", dtype=torch.float32))
            cursor += cnt
            del logits, logits_3d
    out: Dict[str, Any] = {"top64_idx": top_idx, "top64_logp": top_logp, "argmax": argmax_all}
    if teacher_nll is not None:
        out["teacher_nll"] = teacher_nll
    return out


def _eval_kl_top1_detailed_against_teacher_cache(
    model: Any,
    x_final: Any,
    teacher_cache: Dict[str, Any],
    input_ids: Optional[Any] = None,
    head_override: Optional[Any] = None,
    batch_size: int = 4,
) -> Dict[str, float]:
    """Exact FP64-accumulated top-64 mean/median KL, full-vocab Top-1, and optional next-token CE."""
    import torch
    import torch.nn.functional as F

    n_seq, seq_len, _ = x_final.shape
    w_head = model.lm_head if head_override is None else head_override
    t_idx_all = teacher_cache["top64_idx"]
    t_lp_all = teacher_cache["top64_logp"]
    t_arg_all = teacher_cache["argmax"]

    kl_chunks: List[Any] = []
    kl_sum = 0.0
    top1_hits = 0
    total_toks = 0
    ce_sum = 0.0
    ce_toks = 0
    cursor = 0
    with torch.no_grad():
        for i0 in range(0, n_seq, batch_size):
            i1 = min(i0 + batch_size, n_seq)
            xb = x_final[i0:i1].to(device=model.device, dtype=w_head.dtype)
            logits_3d = F.linear(xb, w_head).float()
            if input_ids is not None and seq_len > 1:
                tgt = input_ids[i0:i1, 1:].to(device=model.device, dtype=torch.long).reshape(-1)
                ce_sum += float(
                    F.cross_entropy(
                        logits_3d[:, :-1, :].reshape(-1, model.config.vocab_size),
                        tgt,
                        reduction="sum",
                    ).item()
                )
                ce_toks += int(tgt.numel())
            logits = logits_3d.reshape(-1, model.config.vocab_size)
            cnt = logits.shape[0]
            t_idx = t_idx_all[cursor : cursor + cnt].to(device=model.device, dtype=torch.long)
            t_lp = t_lp_all[cursor : cursor + cnt].to(device=model.device, dtype=torch.float64)
            t_arg = t_arg_all[cursor : cursor + cnt].to(device=model.device, dtype=torch.long)

            s_arg = logits.argmax(dim=-1)
            top1_hits += int((s_arg == t_arg).sum().item())

            s_lse = torch.logsumexp(logits.to(torch.float64), dim=-1, keepdim=True)
            s_top = logits.gather(-1, t_idx).to(torch.float64)
            s_lp = s_top - s_lse
            pt = torch.exp(t_lp)
            kl_row = torch.clamp((pt * (t_lp - s_lp)).sum(dim=-1), min=0.0)
            kl_sum += float(kl_row.sum().item())
            kl_chunks.append(kl_row.to(device="cpu", dtype=torch.float32))
            total_toks += cnt
            cursor += cnt
            del logits, logits_3d
    all_kl = torch.cat(kl_chunks, dim=0) if kl_chunks else torch.zeros(1)
    med_kl = float(all_kl.median().item())
    p95_kl = float(all_kl.quantile(0.95).item())
    res: Dict[str, float] = {
        "kl": kl_sum / max(1, total_toks),
        "med_kl": med_kl,
        "p95_kl": p95_kl,
        "top1": float(top1_hits) / max(1, total_toks),
    }
    if ce_toks > 0:
        ce = ce_sum / ce_toks
        res["ce"] = ce
        res["ppl"] = math.exp(min(ce, 20.0))
    return res


def _eval_kl_top1_against_teacher_cache(
    model: Any,
    x_final: Any,
    teacher_cache: Dict[str, Any],
    head_override: Optional[Any] = None,
    batch_size: int = 4,
) -> Tuple[float, float]:
    """Exact FP64-accumulated top-64 KL + full-vocab Top-1 agreement from `x_final` (`< 2.1 GiB` peak)."""
    d = _eval_kl_top1_detailed_against_teacher_cache(
        model, x_final, teacher_cache, head_override=head_override, batch_size=batch_size
    )
    return d["kl"], d["top1"]


def run_gate_g1_gpu(
    model_dir: Path | str,
    calib_jsonl: Path | str,
    sealed_jsonl: Path | str,
    ple_cache_dir: Path | str,
    out_dir: Path | str,
    sealed_g1_seqs: int = 128,
    batch_size: int = 8,
    logit_batch_size: int = 4,
    save_calib_taps: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Execute complete Colab Pro G4 Gate G1 decomposition + teacher cache + `calib_512` scan."""
    import torch
    from .qwen4_ple_gather import load_token_sequences_jsonl
    from .qwen4_ptq import (
        DEFAULT_TIER_MSE_PROXIES,
        allocate_mckp_split_tiers,
        build_qwen4_zipf_head_perm,
        gptq_quantize_matrix_torch,
    )
    from .qwen4_source import NEXT_ATTN_HC_MIXED_LAYERS, Qwen4TextModel, StreamingQwen4Source
    from .rotation import full_row_inv_rotate_torch, full_row_rotate_torch

    t_start = time.monotonic()
    out_root = Path(out_dir)
    reports_dir = out_root / "reports"
    teacher_dir = out_root / "teacher_cache"
    reports_dir.mkdir(parents=True, exist_ok=True)
    teacher_dir.mkdir(parents=True, exist_ok=True)
    prog_path = reports_dir / "gate_g1_progress.json"

    progress: Dict[str, Any] = {}
    if prog_path.is_file():
        progress = json.loads(prog_path.read_text(encoding="utf-8"))

    def _log(msg: str) -> None:
        dt = time.monotonic() - t_start
        vram = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        print(f"[gate_g1 {dt:6.1f}s | vram={vram:5.2f}GiB] {msg}", flush=True)

    def _save_prog() -> None:
        atomic_write_json(prog_path, progress)

    # 1. Load corpora and pre-gathered Layer-1 PLE outputs (`ple_bf16` + `ple_q8`).
    calib_seqs = load_token_sequences_jsonl(calib_jsonl)
    sealed_seqs = load_token_sequences_jsonl(sealed_jsonl)
    n_calib = len(calib_seqs)
    n_sealed = len(sealed_seqs)
    n_g1 = min(int(sealed_g1_seqs), n_sealed)
    seq_len = len(calib_seqs[0])
    if any(len(s) != seq_len for s in calib_seqs) or any(len(s) != seq_len for s in sealed_seqs):
        raise ValueError("Gate G1 GPU runner expects fixed-length sequences (use qwen4_prep_corpus.py)")

    ple_root = Path(ple_cache_dir)
    ple_bf16_flat, ple_lens = _load_ple_gathered_torch(ple_root / "ple_bf16.safetensors")
    ple_q8_flat, _ = _load_ple_gathered_torch(ple_root / "ple_q8.safetensors")
    if len(ple_lens) != n_calib + n_sealed:
        raise ValueError(
            f"PLE cache has {len(ple_lens)} seqs, expected calib ({n_calib}) + sealed ({n_sealed}) = {n_calib + n_sealed}"
        )

    ple_dim = ple_bf16_flat.shape[-1]
    ple_calib_bf16 = ple_bf16_flat[: n_calib * seq_len].reshape(n_calib, seq_len, ple_dim)
    ple_sealed_bf16 = ple_bf16_flat[n_calib * seq_len :].reshape(n_sealed, seq_len, ple_dim)
    ple_sealed_q8 = ple_q8_flat[n_calib * seq_len :].reshape(n_sealed, seq_len, ple_dim)
    ple_g1_bf16 = ple_sealed_bf16[:n_g1]
    ple_g1_q8 = ple_sealed_q8[:n_g1]

    calib_ids = torch.tensor(calib_seqs, dtype=torch.long)
    sealed_ids = torch.tensor(sealed_seqs, dtype=torch.long)
    g1_ids = sealed_ids[:n_g1]

    # Token frequencies on disjoint calib_512 for Zipf 16K/232K head.
    tok_counter: Counter[int] = Counter()
    for seq in calib_seqs:
        tok_counter.update(seq)
    token_counts = dict(tok_counter)

    _log(f"loading BF16 text core from {model_dir} (calib={n_calib}x{seq_len}, sealed={n_sealed}x{seq_len}, g1={n_g1}x{seq_len})")
    src = StreamingQwen4Source(model_dir)
    model = Qwen4TextModel.from_source(src, device=device, dtype=torch.bfloat16, progress_fn=_log)
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_experts = cfg.num_experts
    _log(f"BF16 text core resident ({n_layers}L, {n_experts}E, PLE@L{cfg.ple_layer_idx})")

    # 2. Teacher baseline on sealed_256 (extracting sealed_128 teacher cache) + cache checkpointed H for probe layers!
    sealed_teacher_path = teacher_dir / f"sealed_{n_sealed}_teacher.pt"
    probe_h_cache: Dict[int, Any] = {}  # layer_idx -> CPU BF16 H_in for sealed_128 (only 1.0 GiB/entry!)
    probe_set = set(l for l in G1_PROBE_LAYERS if 0 <= l < n_layers)

    _log(f"running BF16 teacher on sealed_{n_sealed} (caching H_in for probe layers {sorted(probe_set)})")
    h_sealed = model.embed_to_h(sealed_ids).to("cpu")  # 2.0 GiB CPU for 256x512
    for l_idx in range(n_layers):
        if l_idx in probe_set:
            probe_h_cache[l_idx] = h_sealed[:n_g1].clone()
        pb = ple_sealed_bf16 if (cfg.ple_layer_idx == l_idx) else None
        model.forward_layer_all(l_idx, h_sealed, ple_all=pb, batch_size=batch_size)
    x_sealed_final = model.final_x_all(h_sealed, batch_size=batch_size)
    sealed_teacher = _compute_teacher_top64_from_x_final(model, x_sealed_final, batch_size=logit_batch_size)
    _atomic_torch_save(sealed_teacher_path, sealed_teacher)
    g1_toks = n_g1 * seq_len
    g1_teacher = {
        "top64_idx": sealed_teacher["top64_idx"][:g1_toks],
        "top64_logp": sealed_teacher["top64_logp"][:g1_toks],
        "argmax": sealed_teacher["argmax"][:g1_toks],
    }
    g1_x_final_teacher = x_sealed_final[:n_g1].clone()
    teacher_g1_stats = _eval_kl_top1_detailed_against_teacher_cache(
        model, g1_x_final_teacher, g1_teacher, input_ids=g1_ids, batch_size=logit_batch_size
    )
    teacher_g1_ce = float(teacher_g1_stats.get("ce", 0.0))
    progress["teacher_baseline"] = teacher_g1_stats
    _save_prog()
    del h_sealed, x_sealed_final
    gc.collect()
    torch.cuda.empty_cache()
    _log(
        f"saved sealed_{n_sealed} teacher cache -> {sealed_teacher_path} "
        f"(g1 teacher CE={teacher_g1_ce:.4f}, PPL={teacher_g1_stats.get('ppl', 0.0):.3f})"
    )

    # 3. Single-pass BF16 calib_512 scan:
    #    - 40x256 hit_counts, sum_g2, sum_g4, Kish n_eff, SwiGLU-Jacobian sens_gu/sens_dn
    #    - per-layer h_diag_gu [2048] & per-expert h_diag_dn [E, 512]
    #    - teacher top-64 logits + NextAttnHcMixed taps [20, 24, 28, 32, 36]
    #    - full g^2 Hessians H_gu [E, 2048, 2048] on the 5 representative PTQ ablation layers!
    calib_scan_path = reports_dir / "calib_512_scan.json"
    calib_hdiag_path = teacher_dir / "calib_512_hdiag.pt"
    calib_teacher_path = teacher_dir / f"calib_{n_calib}_teacher.pt"
    calib_taps_path = teacher_dir / f"calib_{n_calib}_next_attn_hc_taps.pt"

    ablation_layers = tuple(l for l in G1_PTQ_ABLATION_LAYERS if 0 <= l < n_layers)
    ablation_set = set(ablation_layers)
    # Keep H_in for calib_128 (first 128 seqs = 65,536 tok, 1.0 GiB/layer) at ablation layers for exact Stage-2 H_down!
    ablation_calib_x_mlp: Dict[int, Any] = {}
    ablation_h_gu: Dict[int, Any] = {}  # layer -> CPU FP32 [E, H, H] (only 5 layers x 4 GiB = 20 GiB / 176 GiB RAM!)

    hit_counts = [[0] * n_experts for _ in range(n_layers)]
    sum_g2 = [[0.0] * n_experts for _ in range(n_layers)]
    sum_g4 = [[0.0] * n_experts for _ in range(n_layers)]
    sens_gu = [[0.0] * n_experts for _ in range(n_layers)]
    sens_dn = [[0.0] * n_experts for _ in range(n_layers)]
    h_diag_gu_sum = torch.zeros((n_layers, cfg.hidden_size), dtype=torch.float64)
    h_diag_gu_cnt = [0] * n_layers
    h_diag_dn_sum = torch.zeros((n_layers, n_experts, cfg.moe_intermediate_size), dtype=torch.float64)
    h_diag_dn_cnt = torch.zeros((n_layers, n_experts), dtype=torch.float64)

    tap_layer_set = set(l for l in NEXT_ATTN_HC_MIXED_LAYERS if 0 <= l < n_layers)
    captured_taps: Dict[int, List[Any]] = {l: [] for l in sorted(tap_layer_set)}
    calib_teacher_parts: List[Dict[str, Any]] = []

    # Process calib_512 in 128-seq macro-chunks (1.0 GiB each in RAM) so peak host RAM stays tiny!
    macro = min(128, n_calib)
    for l_idx in ablation_layers:
        ablation_h_gu[l_idx] = torch.zeros((n_experts, cfg.hidden_size, cfg.hidden_size), dtype=torch.float32)

    _log(f"scanning calib_{n_calib} in {math.ceil(n_calib / macro)} macro-chunks (10,240 experts + taps + teacher)")
    for c0 in range(0, n_calib, macro):
        c1 = min(c0 + macro, n_calib)
        h_chunk = model.embed_to_h(calib_ids[c0:c1]).to("cpu")
        ple_chunk = ple_calib_bf16[c0:c1]

        for l_idx in range(n_layers):
            want_abl = l_idx in ablation_set
            x_mlp_chunks: List[Any] = []

            def _make_hook(li: int, record_hess: bool) -> Callable[[Dict[str, Any]], None]:
                def _hook(ev: Dict[str, Any]) -> None:
                    kind = ev["event"]
                    if kind == "moe_pre":
                        xf = ev["x_flat"].float()
                        h_diag_gu_sum[li] += xf.pow(2).sum(dim=0).to(device="cpu", dtype=torch.float64)
                        h_diag_gu_cnt[li] += int(xf.shape[0])
                        if record_hess and c0 == 0:
                            x_mlp_chunks.append(xf.to(device="cpu", dtype=torch.bfloat16))
                    elif kind == "expert":
                        e = int(ev["expert_id"])
                        xe = ev["x_e"].float()
                        g = ev["gate"].float()
                        u = ev["up"].float()
                        mid = ev["mid"].float()
                        rw = ev["weights"].float()
                        g2 = rw * rw
                        g4 = g2 * g2
                        hit_counts[li][e] += int(rw.shape[0])
                        sum_g2[li][e] += float(g2.sum().item())
                        sum_g4[li][e] += float(g4.sum().item())

                        # Exact SwiGLU-Jacobian sensitivity on GPU (zero CPU round-trip of tensors!).
                        sig = torch.sigmoid(g)
                        silu = g * sig
                        in_b = (silu * u).abs() <= 65504.0
                        df_dg = torch.where(in_b, u * sig * (1.0 + g * (1.0 - sig)), torch.zeros_like(g))
                        df_du = torch.where(in_b, silu, torch.zeros_like(g))
                        s_gu_val = float((g2 * (df_dg.pow(2) + df_du.pow(2)).sum(dim=-1)).sum().item())
                        s_dn_val = float((g2 * mid.pow(2).sum(dim=-1)).sum().item())
                        sens_gu[li][e] += s_gu_val
                        sens_dn[li][e] += s_dn_val

                        h_diag_dn_sum[li, e] += (mid.pow(2) * g2.unsqueeze(-1)).sum(dim=0).to(
                            device="cpu", dtype=torch.float64
                        )
                        h_diag_dn_cnt[li, e] += float(g2.sum().item())

                        if record_hess:
                            xg = xe * rw.unsqueeze(-1)
                            ablation_h_gu[li][e] += (xg.T @ xg).to(device="cpu", dtype=torch.float32)

                return _hook

            pb = ple_chunk if (cfg.ple_layer_idx == l_idx) else None
            _, taps_chunk = model.forward_layer_all(
                l_idx,
                h_chunk,
                ple_all=pb,
                batch_size=batch_size,
                stats_hook=_make_hook(l_idx, want_abl),
                capture_x_attn=(save_calib_taps and l_idx in tap_layer_set),
            )
            if want_abl and c0 == 0 and x_mlp_chunks:
                ablation_calib_x_mlp[l_idx] = torch.cat(x_mlp_chunks, dim=0)
            if taps_chunk is not None:
                captured_taps[l_idx].append(taps_chunk)

        xf_chunk = model.final_x_all(h_chunk, batch_size=batch_size)
        calib_teacher_parts.append(_compute_teacher_top64_from_x_final(model, xf_chunk, batch_size=logit_batch_size))
        del h_chunk, xf_chunk
        gc.collect()
        _log(f"calib scan chunk {c0}..{c1}/{n_calib} done")

    # Save calib teacher cache, taps, h_diag, and full 10,240-expert scan atomically to Drive.
    calib_teacher = {
        "top64_idx": torch.cat([p["top64_idx"] for p in calib_teacher_parts], dim=0),
        "top64_logp": torch.cat([p["top64_logp"] for p in calib_teacher_parts], dim=0),
        "argmax": torch.cat([p["argmax"] for p in calib_teacher_parts], dim=0),
    }
    _atomic_torch_save(calib_teacher_path, calib_teacher)
    del calib_teacher, calib_teacher_parts

    if save_calib_taps and captured_taps:
        taps_payload = {
            f"layer_{l}": torch.cat(chunks, dim=0)
            for l, chunks in captured_taps.items()
            if chunks
        }
        _atomic_torch_save(calib_taps_path, taps_payload)
        del taps_payload
    captured_taps.clear()

    h_diag_gu = torch.stack(
        [h_diag_gu_sum[l] / max(1, h_diag_gu_cnt[l]) for l in range(n_layers)], dim=0
    ).to(torch.float32)  # [L, H]
    h_diag_dn = (h_diag_dn_sum / torch.clamp(h_diag_dn_cnt.unsqueeze(-1), min=1e-12)).to(torch.float32)  # [L, E, I]
    # Guard dead experts with layer median diagonal.
    for l_idx in range(n_layers):
        live = h_diag_dn_cnt[l_idx] > 0
        med_d = h_diag_dn[l_idx, live].mean(dim=0) if bool(torch.any(live).item()) else torch.ones(cfg.moe_intermediate_size)
        for e in range(n_experts):
            if h_diag_dn_cnt[l_idx, e] <= 0:
                h_diag_dn[l_idx, e] = med_d
    _atomic_torch_save(calib_hdiag_path, {"h_diag_gu": h_diag_gu, "h_diag_dn": h_diag_dn})

    kish_neff = [
        [
            (sum_g2[l][e] * sum_g2[l][e]) / max(sum_g4[l][e], 1e-30) if sum_g4[l][e] > 0.0 else 0.0
            for e in range(n_experts)
        ]
        for l in range(n_layers)
    ]
    zipf_summary = summarize_zipf_curve(hit_counts)
    calib_scan_obj = {
        "n_calib_seqs": n_calib,
        "seq_len": seq_len,
        "total_tokens": n_calib * seq_len,
        "zipf_summary": zipf_summary,
        "hit_counts": hit_counts,
        "sum_g2": sum_g2,
        "sum_g4": sum_g4,
        "kish_neff": kish_neff,
        "sens_gu": sens_gu,
        "sens_dn": sens_dn,
        "token_counts_top32k": dict(tok_counter.most_common(32_768)),
    }
    atomic_write_json(calib_scan_path, calib_scan_obj)
    _log(f"calib scan saved: zipf top8={zipf_summary['mean_top8_share']:.3f}, top20={zipf_summary['mean_top20_share']:.3f}, top36={zipf_summary['mean_top36_share']:.3f}, dead={zipf_summary['dead_experts']}")

    # Helper to run a full or partial-layer sweep on sealed_128 and return (kl, top1).
    def _eval_g1_sweep(
        name: str,
        layer_ov_fn: Optional[Callable[[int], Optional[Dict[str, Any]]]] = None,
        start_layer: int = 0,
        ple_override: Optional[Any] = None,
        embed_override: Optional[Any] = None,
        head_override: Optional[Any] = None,
    ) -> Tuple[float, float]:
        if name in progress and isinstance(progress[name], dict) and "kl" in progress[name]:
            res = progress[name]
            _log(f"RESUME {name}: kl={res['kl']:.6f}, top1={res['top1']:.4f}")
            return float(res["kl"]), float(res["top1"])
        t0 = time.monotonic()
        if start_layer > 0 and start_layer in probe_h_cache:
            h = probe_h_cache[start_layer].clone()
        else:
            start_layer = 0
            h = model.embed_to_h(g1_ids, embed_override=embed_override).to("cpu")

        ple_use = ple_g1_bf16 if ple_override is None else ple_override
        for l_idx in range(start_layer, n_layers):
            ov = layer_ov_fn(l_idx) if layer_ov_fn is not None else None
            pb = ple_use if (cfg.ple_layer_idx == l_idx) else None
            model.forward_layer_all(l_idx, h, ple_all=pb, batch_size=batch_size, layer_override=ov)
            if ov is not None:
                del ov
        xf = model.final_x_all(h, batch_size=batch_size)
        del h
        det = _eval_kl_top1_detailed_against_teacher_cache(
            model, xf, g1_teacher, input_ids=g1_ids, head_override=head_override, batch_size=logit_batch_size
        )
        kl, top1 = det["kl"], det["top1"]
        del xf
        torch.cuda.empty_cache()
        dt = round(time.monotonic() - t0, 2)
        entry = {**det, "sec": dt}
        if "ce" in det and teacher_g1_ce > 0.0:
            entry["delta_ce"] = det["ce"] - teacher_g1_ce
        progress[name] = entry
        _save_prog()
        ce_msg = f", ce={det['ce']:.4f} (dCE={det['ce'] - teacher_g1_ce:+.4f})" if "ce" in det else ""
        _log(f"DONE {name}: kl={kl:.6f} (med={det['med_kl']:.6f}), top1={top1:.4f}{ce_msg} ({dt:.1f}s)")
        return kl, top1

    # -----------------------------------------------------------------------
    # Suite 1: PLE Q8 vs BF16
    # -----------------------------------------------------------------------
    ple_start = cfg.ple_layer_idx if (cfg.ple_layer_idx is not None and cfg.ple_layer_idx in probe_h_cache) else 0
    ple_q8_kl, ple_q8_top1 = _eval_g1_sweep("ple_q8", start_layer=ple_start, ple_override=ple_g1_q8)

    # -----------------------------------------------------------------------
    # Suite 2: All-Experts-Native Non-Expert Floors
    # -----------------------------------------------------------------------
    def _ov_deltanet_t8(li: int) -> Optional[Dict[str, Any]]:
        if model.layers[li]["attn_type"] != "deltanet":
            return None
        w = model.layers[li]["attn"]
        return {
            "attn": {
                "in_proj_qkv": quantize_dequant_hrnax_torch(w["in_proj_qkv"], "t8", tensor_name=f"l{li}.dn.qkv"),
                "in_proj_z": quantize_dequant_hrnax_torch(w["in_proj_z"], "t8", tensor_name=f"l{li}.dn.z"),
                "out_proj": quantize_dequant_hrnax_torch(w["out_proj"], "t8", tensor_name=f"l{li}.dn.out"),
            }
        }

    deltanet_t8_kl, _ = _eval_g1_sweep("deltanet_t8", layer_ov_fn=_ov_deltanet_t8)

    def _ov_qsa_t8(li: int) -> Optional[Dict[str, Any]]:
        if model.layers[li]["attn_type"] != "qsa":
            return None
        w = model.layers[li]["attn"]
        return {
            "attn": {
                "q_proj": quantize_dequant_hrnax_torch(w["q_proj"], "t8", tensor_name=f"l{li}.qsa.q"),
                "k_proj": quantize_dequant_hrnax_torch(w["k_proj"], "t8", tensor_name=f"l{li}.qsa.k"),
                "v_proj": quantize_dequant_hrnax_torch(w["v_proj"], "t8", tensor_name=f"l{li}.qsa.v"),
                "o_proj": quantize_dequant_hrnax_torch(w["o_proj"], "t8", tensor_name=f"l{li}.qsa.o"),
            }
        }

    qsa_t8_kl, _ = _eval_g1_sweep("qsa_t8", layer_ov_fn=_ov_qsa_t8)

    def _ov_shared_t8(li: int) -> Optional[Dict[str, Any]]:
        w = model.layers[li]["moe"]
        return {
            "moe": {
                "shared_gate": quantize_dequant_hrnax_torch(w["shared_gate"], "t8", tensor_name=f"l{li}.sh.g"),
                "shared_up": quantize_dequant_hrnax_torch(w["shared_up"], "t8", tensor_name=f"l{li}.sh.u"),
                "shared_down": quantize_dequant_hrnax_torch(w["shared_down"], "t8", tensor_name=f"l{li}.sh.d"),
            }
        }

    shared_t8_kl, _ = _eval_g1_sweep("shared_expert_t8", layer_ov_fn=_ov_shared_t8)

    # Zipf 16K/232K head (evaluate directly on cached g1_x_final_teacher -> 2 seconds!).
    if "zipf_head" in progress and "kl" in progress["zipf_head"]:
        zipf_head_kl = float(progress["zipf_head"]["kl"])
        _log(f"RESUME zipf_head: kl={zipf_head_kl:.6f}")
    else:
        t0 = time.monotonic()
        t8_rows = min(16_384, max(128, (cfg.vocab_size // 2) & ~127)) if cfg.vocab_size <= 16_384 else 16_384
        vocab_perm = build_qwen4_zipf_head_perm(token_counts, vocab_size=cfg.vocab_size, t8_rows=t8_rows)
        head_q = quantize_dequant_zipf_head_torch(model.lm_head, vocab_perm, t8_rows=t8_rows)
        det_zh = _eval_kl_top1_detailed_against_teacher_cache(
            model, g1_x_final_teacher, g1_teacher, input_ids=g1_ids, head_override=head_q, batch_size=logit_batch_size
        )
        zipf_head_kl, zipf_head_top1 = det_zh["kl"], det_zh["top1"]
        del head_q
        torch.cuda.empty_cache()
        progress["zipf_head"] = {
            **det_zh,
            "delta_ce": det_zh.get("ce", teacher_g1_ce) - teacher_g1_ce,
            "sec": round(time.monotonic() - t0, 2),
        }
        _save_prog()
        _log(f"DONE zipf_head: kl={zipf_head_kl:.6f} (med={det_zh['med_kl']:.6f}), top1={zipf_head_top1:.4f}, dCE={det_zh.get('ce', teacher_g1_ce) - teacher_g1_ce:+.4f}")

    # Full T8 head check for Q1-128G (takes 2 seconds!).
    if "head_t8" not in progress:
        t0 = time.monotonic()
        head_t8 = quantize_dequant_hrnax_torch(model.lm_head, "t8", tensor_name="lm_head")
        det_ht8 = _eval_kl_top1_detailed_against_teacher_cache(
            model, g1_x_final_teacher, g1_teacher, input_ids=g1_ids, head_override=head_t8, batch_size=logit_batch_size
        )
        ht8_kl, ht8_top1 = det_ht8["kl"], det_ht8["top1"]
        del head_t8
        torch.cuda.empty_cache()
        progress["head_t8"] = {
            **det_ht8,
            "delta_ce": det_ht8.get("ce", teacher_g1_ce) - teacher_g1_ce,
            "sec": round(time.monotonic() - t0, 2),
        }
        _save_prog()
        _log(f"DONE head_t8: kl={ht8_kl:.6f} (med={det_ht8['med_kl']:.6f}), top1={ht8_top1:.4f}, dCE={det_ht8.get('ce', teacher_g1_ce) - teacher_g1_ce:+.4f}")

    # INT8 block_128 embed.
    embed_q = quantize_dequant_embed_int8_torch(model.embed_tokens, block_size=128)
    int8_embed_kl, _ = _eval_g1_sweep("int8_embed", embed_override=embed_q)
    del embed_q
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Suite 3: MoE Uniform Tiers, gu vs dn Asymmetry, & Per-Layer T4 Sensitivity
    # -----------------------------------------------------------------------
    def _make_moe_ov(gu_tier: str, dn_tier: str, eq_mode: Optional[str] = None) -> Callable[[int], Dict[str, Any]]:
        def _ov(li: int) -> Dict[str, Any]:
            w = model.layers[li]["moe"]
            su_gu = None
            su_dn = None
            if eq_mode is not None:
                # Shared layer-level x_mlp equilibration for gate_up, per-expert mid equilibration for down.
                su_gu = compute_equilibration_su_torch(
                    w["gate_up"].reshape(-1, cfg.hidden_size),
                    h_diag_gu[li],
                    mode=eq_mode,
                    tensor_name=f"l{li}.moe.gu",
                )
                su_dn = compute_equilibration_su_torch(
                    w["down"],
                    h_diag_dn[li],
                    mode=eq_mode,
                    tensor_name=f"l{li}.moe.dn",
                )
            return {
                "moe": {
                    "gate_up": quantize_dequant_hrnax_torch(w["gate_up"], gu_tier, su_inv_f16=su_gu, tensor_name=f"l{li}.moe.gu"),
                    "down": quantize_dequant_hrnax_torch(w["down"], dn_tier, su_inv_f16=su_dn, tensor_name=f"l{li}.moe.dn"),
                }
            }

        return _ov

    moe_all_t8_kl, _ = _eval_g1_sweep("moe_all_t8", layer_ov_fn=_make_moe_ov("t8", "t8"))
    moe_all_t6_kl, _ = _eval_g1_sweep("moe_all_t6", layer_ov_fn=_make_moe_ov("t6", "t6"))
    moe_all_t5_kl, _ = _eval_g1_sweep("moe_all_t5", layer_ov_fn=_make_moe_ov("t5", "t5"))
    moe_all_t4_kl, _ = _eval_g1_sweep("moe_all_t4", layer_ov_fn=_make_moe_ov("t4", "t4"))
    moe_gu_t4_dn_t6_kl, _ = _eval_g1_sweep("moe_gu_t4_dn_t6", layer_ov_fn=_make_moe_ov("t4", "t6"))
    moe_gu_t6_dn_t4_kl, _ = _eval_g1_sweep("moe_gu_t6_dn_t4", layer_ov_fn=_make_moe_ov("t6", "t4"))

    per_layer_t4_kl: Dict[int, float] = {}
    for l_probe in sorted(probe_set):
        kl_l, _ = _eval_g1_sweep(
            f"layer_{l_probe}_t4",
            start_layer=l_probe,
            layer_ov_fn=lambda li, target=l_probe: _make_moe_ov("t4", "t4")(li) if li == target else None,
        )
        per_layer_t4_kl[l_probe] = kl_l

    # -----------------------------------------------------------------------
    # Suite 4A: Equilibration A/B (`heq alpha=0.25` vs `SmoothQuant alpha=0.50`) on 40L T4
    # -----------------------------------------------------------------------
    heq_kl, _ = _eval_g1_sweep("moe_all_t4_heq_alpha025", layer_ov_fn=_make_moe_ov("t4", "t4", eq_mode="heq"))
    sq_kl, _ = _eval_g1_sweep("moe_all_t4_smoothquant_alpha050", layer_ov_fn=_make_moe_ov("t4", "t4", eq_mode="smoothquant"))
    eq_winner = "heq" if heq_kl <= sq_kl else "smoothquant"
    _log(f"Equilibration A/B winner: {eq_winner} (heq={heq_kl:.6f} vs smoothquant={sq_kl:.6f})")

    # -----------------------------------------------------------------------
    # Suite 4B: Optional T5 Gate (`T4/T6/T8` vs `T4/T5/T6/T8` at EQUAL 16.70 GiB MoE cap!)
    # -----------------------------------------------------------------------
    # Use empirically calibrated tier MSE ratios from our own measured moe_all_t4/t5/t6/t8 KL!
    tier_proxies = {
        "t4": max(moe_all_t4_kl, 1e-6),
        "t5": max(moe_all_t5_kl, 1e-6),
        "t6": max(moe_all_t6_kl, 1e-6),
        "t8": max(moe_all_t8_kl, 1e-7),
    }
    # Scale budget proportionally if running on a tiny synthetic test model.
    full_35b_moe_w = 40 * 256 * 3 * 2048 * 512
    cur_moe_w = n_layers * n_experts * 3 * cfg.hidden_size * cfg.moe_intermediate_size
    scale_ratio = float(cur_moe_w) / float(full_35b_moe_w)
    s1_cap = int(round(S1_MOE_CAP_BYTES * scale_ratio)) if cur_moe_w < full_35b_moe_w else S1_MOE_CAP_BYTES
    q1_cap = int(round(Q1_MOE_CAP_BYTES * scale_ratio)) if cur_moe_w < full_35b_moe_w else Q1_MOE_CAP_BYTES

    # Determine preliminary early floor layers from per_layer_t4_kl.
    prelim_early: List[int] = []
    if per_layer_t4_kl:
        max_l = max(per_layer_t4_kl.keys())
        nt_vals = sorted(v for k, v in per_layer_t4_kl.items() if k < max_l - 1 or k in (0, 1, 2))
        med = nt_vals[len(nt_vals) // 2]
        prelim_early = [l for l in (0, 1, 2) if l in per_layer_t4_kl and per_layer_t4_kl[l] >= EARLY_LAYER_OUTLIER_RATIO * max(med, 1e-9)]

    def _eval_mckp_plan(plan_name: str, allowed: Sequence[str], cap_bytes: int) -> Tuple[float, Dict[str, Any]]:
        plan = allocate_mckp_split_tiers(
            sensitivities_gu=sens_gu,
            sensitivities_dn=sens_dn,
            hidden=cfg.hidden_size,
            inter=cfg.moe_intermediate_size,
            max_moe_weight_bytes=cap_bytes,
            allowed_tiers=allowed,
            tier_mse_proxies=tier_proxies,
            temper_power=0.75,
            median_floor_frac=0.10,
            tail_floor_layers=min(2, n_layers),
            early_floor_layers=prelim_early,
            asymmetric=False,
        )

        def _ov_plan(li: int) -> Dict[str, Any]:
            w = model.layers[li]["moe"]
            tiers_l = plan["gu_tiers"][li]
            su_gu = compute_equilibration_su_torch(
                w["gate_up"].reshape(-1, cfg.hidden_size),
                h_diag_gu[li],
                mode=eq_winner,
                tensor_name=f"l{li}.moe.gu",
            )
            su_dn = compute_equilibration_su_torch(
                w["down"],
                h_diag_dn[li],
                mode=eq_winner,
                tensor_name=f"l{li}.moe.dn",
            )
            gu_out = torch.empty_like(w["gate_up"])
            dn_out = torch.empty_like(w["down"])
            for t_name in ("t8", "t6", "t5", "t4"):
                eids = [e for e, tr in enumerate(tiers_l) if tr == t_name]
                if not eids:
                    continue
                idx = torch.tensor(eids, device=w["gate_up"].device, dtype=torch.long)
                gu_out[idx] = quantize_dequant_hrnax_torch(
                    w["gate_up"][idx], t_name, su_inv_f16=su_gu, tensor_name=f"l{li}.moe.gu"
                )
                dn_out[idx] = quantize_dequant_hrnax_torch(
                    w["down"][idx], t_name, su_inv_f16=su_dn[idx], tensor_name=f"l{li}.moe.dn"
                )
            return {"moe": {"gate_up": gu_out, "down": dn_out}}

        kl_p, _ = _eval_g1_sweep(plan_name, layer_ov_fn=_ov_plan)
        return kl_p, plan

    s1_3tier_kl, s1_3tier_plan = _eval_mckp_plan("s1_mckp_t4_t6_t8", ("t4", "t6", "t8"), s1_cap)
    s1_4tier_kl, s1_4tier_plan = _eval_mckp_plan("s1_mckp_t4_t5_t6_t8", ("t4", "t5", "t6", "t8"), s1_cap)
    q1_zero4_kl, q1_zero4_plan = _eval_mckp_plan("q1_mckp_t6_t8_rtn", ("t6", "t8"), q1_cap)

    # -----------------------------------------------------------------------
    # Suite 4C: Representative 5-Layer v3 PTQ Upgrade Ablation (`L0, L1, L20, L38, L39` @ T4)
    #   Compares: (1) RTN -> (2) + Equil -> (3) + g^2+Kish GPTQ+Stage-2 H_down+CD -> (4) + Cholesky hrq_su
    # -----------------------------------------------------------------------
    if "ptq_5layer_ablation" not in progress:
        _log(f"running 5-layer v3 PTQ upgrade ablation on layers {list(ablation_layers)} @ T4")
        # 1. 5-layer RTN baseline
        rtn5_kl, _ = _eval_g1_sweep(
            "ptq5_rtn_t4",
            layer_ov_fn=lambda li: _make_moe_ov("t4", "t4", eq_mode=None)(li) if li in ablation_set else None,
        )
        # 2. 5-layer + winning equilibration
        eq5_kl, _ = _eval_g1_sweep(
            "ptq5_equil_t4",
            layer_ov_fn=lambda li: _make_moe_ov("t4", "t4", eq_mode=eq_winner)(li) if li in ablation_set else None,
        )

        # 3 & 4. Build GPTQ (g^2 + Kish + Stage-2 H_down + CD) and + Cholesky hrq_su overrides for those 5 layers.
        # Matches hrnax-v6 zero-runtime-cost layout: ONE shared layer-level `gate_up_su [H]` across all 256 experts
        # (solved via exact additive 2048x2048 FP64 Cholesky!), and per-expert `down_su [E, I]`!
        gptq_ovs: Dict[int, Dict[str, Any]] = {}
        polish_ovs: Dict[int, Dict[str, Any]] = {}
        su_accepted_gu_layers = 0
        su_accepted_dn = 0
        su_total_dn = len(ablation_layers) * n_experts

        for li in ablation_layers:
            t_l = time.monotonic()
            w = model.layers[li]["moe"]
            dev = w["gate_up"].device
            su_gu_base = compute_equilibration_su_torch(
                w["gate_up"].reshape(-1, cfg.hidden_size), h_diag_gu[li], mode=eq_winner, tensor_name=f"l{li}.moe.gu"
            )
            su_gu_d = su_gu_base.to(torch.float64)
            su_gu_inv_f64 = 1.0 / su_gu_d

            gu_gptq = torch.empty_like(w["gate_up"])
            dn_gptq = torch.empty_like(w["down"])
            gu_pol = torch.empty_like(w["gate_up"])
            dn_pol = torch.empty_like(w["down"])

            # Pass 1: GPTQ gate_up for all 256 experts + accumulate exact additive layer-level A_mat, b_vec for shared gate_up_su!
            q_gu_cpu: List[Any] = []
            s_gu_cpu: List[Any] = []
            k_h = cfg.hidden_size
            a_layer = torch.zeros((k_h, k_h), device=dev, dtype=torch.float64)
            b_layer = torch.zeros((k_h,), device=dev, dtype=torch.float64)
            loss_gu_before = 0.0
            h_gu_fallback = torch.diag(torch.clamp(h_diag_gu[li].to(device=dev, dtype=torch.float64), min=1e-12))

            for e in range(n_experts):
                neff_e = kish_neff[li][e] if kish_neff[li][e] > 0.0 else 1.0
                if sum_g2[li][e] > 0.0:
                    h_gu_e = ablation_h_gu[li][e].to(device=dev, dtype=torch.float64)
                    h_gu_e = 0.5 * (h_gu_e + h_gu_e.T)
                else:
                    h_gu_e = h_gu_fallback
                h_sc = h_gu_e * (su_gu_d[:, None] * su_gu_d[None, :])
                h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).T).T

                w_gu_orig = w["gate_up"][e].to(torch.float64)
                w_gu_rot = full_row_rotate_torch(w_gu_orig * su_gu_inv_f64.unsqueeze(0))
                q_gu, s_gu = gptq_quantize_matrix_torch(w_gu_rot, h_rot, "t4", kish_neff=neff_e, cd_iters=1)
                m0_e = full_row_inv_rotate_torch(q_gu.to(torch.float64) + 0.5)
                m_e = m0_e * s_gu.to(torch.float64).unsqueeze(1)
                gu_gptq[e] = (m_e * su_gu_d.unsqueeze(0)).to(w["gate_up"].dtype)

                diff_e = m_e * su_gu_d.unsqueeze(0) - w_gu_orig
                loss_gu_before += float(((diff_e @ h_gu_e) * diff_e).sum().item())
                a_layer.add_((m_e.T @ m_e) * h_gu_e)
                b_layer.add_(((m_e.T @ w_gu_orig) * h_gu_e).sum(dim=1))
                q_gu_cpu.append(q_gu.to("cpu"))
                s_gu_cpu.append(s_gu.to("cpu"))

            # Solve ONE exact 2048x2048 FP64 Cholesky for shared layer gate_up_su + backtracking!
            from .quant import MIN_SCALE_F16

            a_layer = 0.5 * (a_layer + a_layer.T)
            diag_al = torch.clamp(torch.diagonal(a_layer), min=1e-12)
            rhs_al = b_layer - a_layer @ su_gu_d
            delta_u = None
            for d_mult in (1.0, 10.0, 100.0):
                try:
                    a_reg = a_layer.clone()
                    a_reg.diagonal().add_((1e-3 * d_mult) * diag_al)
                    chol = torch.linalg.cholesky(a_reg)
                    delta_u = torch.cholesky_solve(rhs_al.unsqueeze(1), chol).squeeze(1)
                    break
                except RuntimeError:
                    continue

            best_su_gu_f16 = su_gu_base.clone()
            best_gu_loss = loss_gu_before
            if delta_u is not None and bool(torch.all(torch.isfinite(delta_u)).item()):
                # Note: quadratic loss L(u) - L(u0) = (u - u0)^T A (u - u0) - 2 rhs^T (u - u0) is EXACT!
                for eta in (1.0, 0.5, 0.25):
                    cand64 = su_gu_d + float(eta) * delta_u
                    if not bool(torch.all(torch.isfinite(cand64)).item()):
                        continue
                    cand_f16 = torch.clamp(cand64, -65504.0, 65504.0).to(torch.float32).to(torch.float16)
                    cand_eff = cand_f16.to(torch.float64)
                    if bool(torch.any((~torch.isfinite(cand_eff)) | (cand_eff.abs() < MIN_SCALE_F16)).item()):
                        continue
                    du = cand_eff - su_gu_d
                    delta_loss = float((du @ (a_layer @ du) - 2.0 * (rhs_al @ du)).item())
                    if delta_loss < 0.0:
                        best_su_gu_f16 = cand_f16
                        best_gu_loss = loss_gu_before + delta_loss
                        su_accepted_gu_layers += 1
                        break

            # Strictly monotonic per-row F16 hrq_s refit for each expert under best_su_gu_f16:
            u_gu_fin = best_su_gu_f16.to(torch.float64)
            for e in range(n_experts):
                h_gu_e = (
                    0.5 * (ablation_h_gu[li][e].to(device=dev, dtype=torch.float64) + ablation_h_gu[li][e].to(device=dev, dtype=torch.float64).T)
                    if sum_g2[li][e] > 0.0
                    else h_gu_fallback
                )
                w_gu_orig = w["gate_up"][e].to(torch.float64)
                q_e = q_gu_cpu[e].to(device=dev, dtype=torch.float64)
                s_cur_f16 = s_gu_cpu[e].to(device=dev, dtype=torch.float16)
                m0_e = full_row_inv_rotate_torch(q_e + 0.5)
                z_e = m0_e * u_gu_fin.unsqueeze(0)
                zh_e = z_e @ h_gu_e
                num = (w_gu_orig * zh_e).sum(dim=1)
                den = torch.clamp((z_e * zh_e).sum(dim=1), min=1e-18)
                s_cand_f16 = torch.clamp((num / den).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
                d_cur = z_e * s_cur_f16.to(torch.float64).unsqueeze(1) - w_gu_orig
                d_new = z_e * s_cand_f16.to(torch.float64).unsqueeze(1) - w_gu_orig
                s_fin_f16 = torch.where(
                    ((d_new @ h_gu_e) * d_new).sum(dim=1) < ((d_cur @ h_gu_e) * d_cur).sum(dim=1),
                    s_cand_f16,
                    s_cur_f16,
                )
                gu_pol[e] = (z_e * s_fin_f16.to(torch.float64).unsqueeze(1)).to(w["gate_up"].dtype)
            del q_gu_cpu, s_gu_cpu, a_layer, b_layer

            # Pass 2: Stage-2 post-quant H_down propagation + GPTQ + per-expert Cholesky down_su polish!
            x_c = ablation_calib_x_mlp.get(li)
            sorted_x_by_e: Optional[List[Optional[Tuple[Any, Any]]]] = None
            if x_c is not None:
                xc_dev = x_c.to(device=dev)
                r_logits = torch.nn.functional.linear(xc_dev.float(), w["router"].float())
                r_probs = torch.softmax(r_logits, dim=-1)
                rw_top, rid_top = torch.topk(r_probs, k=cfg.num_experts_per_tok, dim=-1)
                if cfg.norm_topk_prob:
                    rw_top = rw_top / torch.clamp(rw_top.sum(dim=-1, keepdim=True), min=1e-12)
                flat_e = rid_top.reshape(-1)
                flat_w = rw_top.reshape(-1)
                t_idx = torch.arange(xc_dev.shape[0], device=dev).repeat_interleave(cfg.num_experts_per_tok)
                ord_e = torch.argsort(flat_e, stable=True)
                s_e = flat_e[ord_e]
                s_t = t_idx[ord_e]
                s_w = flat_w[ord_e]
                cnts = torch.bincount(s_e, minlength=n_experts).tolist()
                sorted_x_by_e = []
                cur = 0
                for e in range(n_experts):
                    c = cnts[e]
                    if c == 0:
                        sorted_x_by_e.append(None)
                    else:
                        sorted_x_by_e.append((xc_dev[s_t[cur : cur + c]], s_w[cur : cur + c]))
                        cur += c
                del xc_dev, r_logits, r_probs

            inter = cfg.moe_intermediate_size
            for e in range(n_experts):
                neff_e = kish_neff[li][e] if kish_neff[li][e] > 0.0 else 1.0
                if sorted_x_by_e is not None and sorted_x_by_e[e] is not None:
                    xe_b, we_b = sorted_x_by_e[e]  # type: ignore[misc]
                    gu_y = torch.nn.functional.linear(xe_b.to(gu_gptq.dtype), gu_gptq[e]).float()
                    mid_q = torch.clamp(torch.nn.functional.silu(gu_y[:, :inter]) * gu_y[:, inter:], -65504.0, 65504.0)
                    mg = mid_q.to(torch.float64) * we_b.to(torch.float64).unsqueeze(1)
                    h_dn_e = mg.T @ mg
                    hd_dn_e = torch.clamp(torch.diagonal(h_dn_e).float() / max(float((we_b * we_b).sum().item()), 1e-12), min=1e-12)
                else:
                    hd_dn_e = h_diag_dn[li, e].to(device=dev)
                    h_dn_e = torch.diag(hd_dn_e.to(torch.float64))

                su_dn_base = compute_equilibration_su_torch(
                    w["down"][e], hd_dn_e, mode=eq_winner, tensor_name=f"l{li}.moe.dn.{e}"
                )
                su_dn_d = su_dn_base.to(torch.float64)
                su_dn_inv = 1.0 / su_dn_d
                h_dn_sc = h_dn_e * (su_dn_d[:, None] * su_dn_d[None, :])
                h_dn_rot = full_row_rotate_torch(full_row_rotate_torch(h_dn_sc).T).T

                w_dn_orig = w["down"][e].float()
                w_dn_rot = full_row_rotate_torch(w_dn_orig.to(torch.float64) * su_dn_inv.unsqueeze(0))
                q_dn, s_dn = gptq_quantize_matrix_torch(w_dn_rot, h_dn_rot, "t4", kish_neff=neff_e, cd_iters=1)
                w_hat_dn = full_row_inv_rotate_torch(s_dn.to(torch.float64).unsqueeze(1) * (q_dn.to(torch.float64) + 0.5)) * su_dn_d.unsqueeze(0)
                dn_gptq[e] = w_hat_dn.to(w["down"].dtype)

                u_dn_p, s_dn_p, _, _, eta_dn = polish_hrq_su_cholesky_torch(
                    w_dn_orig, q_dn, s_dn, su_dn_base, h_dn_e
                )
                if eta_dn > 0.0:
                    su_accepted_dn += 1
                w_pol_dn = full_row_inv_rotate_torch(s_dn_p.to(torch.float64).unsqueeze(1) * (q_dn.to(torch.float64) + 0.5)) * u_dn_p.to(torch.float64).unsqueeze(0)
                dn_pol[e] = w_pol_dn.to(w["down"].dtype)

            # Store quantized overrides on CPU (1.5 GiB/layer) and free Hessians immediately.
            gptq_ovs[li] = {"moe": {"gate_up": gu_gptq.to("cpu"), "down": dn_gptq.to("cpu")}}
            polish_ovs[li] = {"moe": {"gate_up": gu_pol.to("cpu"), "down": dn_pol.to("cpu")}}
            del gu_gptq, dn_gptq, gu_pol, dn_pol, sorted_x_by_e
            ablation_h_gu.pop(li, None)
            torch.cuda.empty_cache()
            _log(f"5-layer PTQ ablation cooked L{li} in {time.monotonic() - t_l:.1f}s (gu_loss {loss_gu_before:.2f}->{best_gu_loss:.2f})")

        def _stage_cpu_ov(ov_map: Dict[int, Dict[str, Any]]) -> Callable[[int], Optional[Dict[str, Any]]]:
            def _fn(li: int) -> Optional[Dict[str, Any]]:
                if li not in ov_map:
                    return None
                m = ov_map[li]["moe"]
                return {"moe": {"gate_up": m["gate_up"].to(model.device), "down": m["down"].to(model.device)}}

            return _fn

        gptq5_kl, _ = _eval_g1_sweep("ptq5_gptq_g2_kish_stage2_t4", layer_ov_fn=_stage_cpu_ov(gptq_ovs))
        pol5_kl, _ = _eval_g1_sweep("ptq5_plus_cholesky_su_t4", layer_ov_fn=_stage_cpu_ov(polish_ovs))
        del gptq_ovs, polish_ovs
        gc.collect()
        torch.cuda.empty_cache()

        progress["ptq_5layer_ablation"] = {
            "layers": list(ablation_layers),
            "equilibration": eq_winner,
            "rtn_t4_kl": rtn5_kl,
            "equil_t4_kl": eq5_kl,
            "gptq_g2_kish_stage2_t4_kl": gptq5_kl,
            "plus_cholesky_su_t4_kl": pol5_kl,
            "su_polish_accept_layers_gu": f"{su_accepted_gu_layers}/{len(ablation_layers)}",
            "su_polish_accept_rate_dn": round(su_accepted_dn / max(1, su_total_dn), 4),
        }
        _save_prog()
        _log(
            f"5L PTQ ablation: RTN={rtn5_kl:.6f} -> Equil={eq5_kl:.6f} -> "
            f"GPTQ(g2+Kish+S2)={gptq5_kl:.6f} -> +Cholesky_su={pol5_kl:.6f}"
        )

    # -----------------------------------------------------------------------
    # Final Gate G1 Decision Locks + Full Report
    # -----------------------------------------------------------------------
    meas = GateG1Measurements(
        ple_q8_kl=ple_q8_kl,
        ple_q8_top1=ple_q8_top1,
        deltanet_t8_kl=deltanet_t8_kl,
        qsa_t8_kl=qsa_t8_kl,
        shared_expert_t8_kl=shared_t8_kl,
        zipf_head_kl=zipf_head_kl,
        int8_embed_kl=int8_embed_kl,
        moe_all_t8_kl=moe_all_t8_kl,
        moe_all_t6_kl=moe_all_t6_kl,
        moe_all_t5_kl=moe_all_t5_kl,
        moe_all_t4_kl=moe_all_t4_kl,
        moe_gu_t4_dn_t6_kl=moe_gu_t4_dn_t6_kl,
        moe_gu_t6_dn_t4_kl=moe_gu_t6_dn_t4_kl,
        per_layer_t4_kl=per_layer_t4_kl,
        s1_t4_t6_t8_kl=s1_3tier_kl,
        s1_t4_t5_t6_t8_kl=s1_4tier_kl,
        heq_alpha025_kl=heq_kl,
        smoothquant_alpha050_kl=sq_kl,
    )
    decision = decide_gate_g1_locks(meas)
    full_report = {
        "decision": decision,
        "per_layer_t4_kl": {str(k): v for k, v in sorted(per_layer_t4_kl.items())},
        "q1_mckp_t6_t8_rtn_kl": q1_zero4_kl,
        "head_t8": progress.get("head_t8"),
        "ptq_5layer_ablation": progress.get("ptq_5layer_ablation"),
        "zipf_summary": zipf_summary,
        "s1_3tier_plan_summary": {
            "avg_bpw": round(s1_3tier_plan["avg_bpw"], 4),
            "total_moe_gib": round(s1_3tier_plan["total_moe_bytes"] / (1024**3), 3),
            "counts_by_tier": s1_3tier_plan["gu_counts_by_tier"],
        },
        "s1_4tier_plan_summary": {
            "avg_bpw": round(s1_4tier_plan["avg_bpw"], 4),
            "total_moe_gib": round(s1_4tier_plan["total_moe_bytes"] / (1024**3), 3),
            "counts_by_tier": s1_4tier_plan["gu_counts_by_tier"],
        },
        "q1_plan_summary": {
            "avg_bpw": round(q1_zero4_plan["avg_bpw"], 4),
            "total_moe_gib": round(q1_zero4_plan["total_moe_bytes"] / (1024**3), 3),
            "counts_by_tier": q1_zero4_plan["gu_counts_by_tier"],
        },
        "progress": progress,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
    }
    locks_path = reports_dir / "gate_g1_locks.json"
    atomic_write_json(locks_path, full_report)
    _log(f"Gate G1 COMPLETE in {full_report['elapsed_sec']:.1f}s -> {locks_path}")
    return full_report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Gate G1 cloud error decomposition & GPU runner.")
    ap.add_argument("--measurements-json", help="Evaluate decision rules from a saved measurements JSON")
    ap.add_argument("--json-out", help="Write atomic JSON decision report")
    # GPU Gate G1 runner arguments:
    ap.add_argument("--run-gpu", action="store_true", help="Run full Colab Pro G4 Gate G1 decomposition")
    ap.add_argument("--model-dir", help="Text-core BF16 safetensors directory")
    ap.add_argument("--calib-jsonl", help="Disjoint calib_512.jsonl token corpus")
    ap.add_argument("--sealed-jsonl", help="Disjoint sealed_256.jsonl token corpus")
    ap.add_argument("--ple-cache-dir", help="Directory with ple_bf16.safetensors and ple_q8.safetensors")
    ap.add_argument("--out-dir", help="Persistent output root (e.g. Google Drive cook folder)")
    ap.add_argument("--sealed-g1-seqs", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--logit-batch-size", type=int, default=4)
    ap.add_argument("--no-calib-taps", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    if args.run_gpu:
        for req in ("model_dir", "calib_jsonl", "sealed_jsonl", "ple_cache_dir", "out_dir"):
            if not getattr(args, req):
                ap.error(f"--run-gpu requires --{req.replace('_', '-')}")
        report = run_gate_g1_gpu(
            model_dir=args.model_dir,
            calib_jsonl=args.calib_jsonl,
            sealed_jsonl=args.sealed_jsonl,
            ple_cache_dir=args.ple_cache_dir,
            out_dir=args.out_dir,
            sealed_g1_seqs=args.sealed_g1_seqs,
            batch_size=args.batch_size,
            logit_batch_size=args.logit_batch_size,
            save_calib_taps=not args.no_calib_taps,
            device=args.device,
        )
        if args.json_out:
            atomic_write_json(args.json_out, report)
        print(json.dumps(report["decision"], indent=2))
        return 0

    if args.measurements_json:
        raw = json.loads(Path(args.measurements_json).read_text(encoding="utf-8"))
        m = GateG1Measurements(
            ple_q8_kl=float(raw["ple_q8_kl"]),
            ple_q8_top1=float(raw["ple_q8_top1"]),
            deltanet_t8_kl=float(raw["deltanet_t8_kl"]),
            qsa_t8_kl=float(raw["qsa_t8_kl"]),
            shared_expert_t8_kl=float(raw["shared_expert_t8_kl"]),
            zipf_head_kl=float(raw["zipf_head_kl"]),
            int8_embed_kl=float(raw["int8_embed_kl"]),
            moe_all_t8_kl=float(raw["moe_all_t8_kl"]),
            moe_all_t6_kl=float(raw["moe_all_t6_kl"]),
            moe_all_t4_kl=float(raw["moe_all_t4_kl"]),
            moe_gu_t4_dn_t6_kl=float(raw["moe_gu_t4_dn_t6_kl"]),
            moe_gu_t6_dn_t4_kl=float(raw["moe_gu_t6_dn_t4_kl"]),
            per_layer_t4_kl={int(k): float(v) for k, v in raw.get("per_layer_t4_kl", {}).items()},
            moe_all_t5_kl=None if raw.get("moe_all_t5_kl") is None else float(raw["moe_all_t5_kl"]),
            s1_t4_t6_t8_kl=None if raw.get("s1_t4_t6_t8_kl") is None else float(raw["s1_t4_t6_t8_kl"]),
            s1_t4_t5_t6_t8_kl=None if raw.get("s1_t4_t5_t6_t8_kl") is None else float(raw["s1_t4_t5_t6_t8_kl"]),
            heq_alpha025_kl=None if raw.get("heq_alpha025_kl") is None else float(raw["heq_alpha025_kl"]),
            smoothquant_alpha050_kl=(
                None if raw.get("smoothquant_alpha050_kl") is None else float(raw["smoothquant_alpha050_kl"])
            ),
        )
        decision = decide_gate_g1_locks(m)
        if args.json_out:
            atomic_write_json(args.json_out, decision)
        print(json.dumps(decision, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
