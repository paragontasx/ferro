"""Qwen4-35B-A3B offline teacher caching (`NextAttnHcMixed` DFlash2 taps), Masked-Sparse QAD,
Step 3A continuous-only polish (`0` bit-flips, `O(T*N)` scale grad), and Gate G2 `0.000000`
bake-in verification.

Key Qwen4 invariants enforced here:
- Exact DFlash2 tap capture: `NextAttnHcMixed = layers[l].attn_hyper_connection.x_in` for
  `l in (20, 24, 28, 32, 36)` (tap IDs `(19, 23, 27, 31, 35)`), verified identical to Ferro
  `crates/model-qwen4/src/layer.rs:108-126`.
- Frozen parameters during QAD: routers (`mlp.gate`), rotation vectors (`hrq_su`), QSA indexer,
  Layer-1 PLE, and (during sparse QAD) HC mixers.
- Masked expert updates (`tau >= 32` routed tokens per optimizer step) prevent cold-expert drift.
- Step 3A continuous-only polish makes ZERO integer bit-flips (`Q1-128G` & `S1-32G` final polish),
  updating only `hrq_s` (`lr=2e-5`) + trunk norms/HC (`lr=3e-6`) with `L2` anchor `1e-3`.
- Gate G2 requires exact `0.000000` KL delta between in-memory quantized student and exported
  `hrnax-v6` pack on blind `sealed_256`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .qwen4_source import (
    DEFAULT_QWEN4_DFLASH2_TAP_IDS,
    NEXT_ATTN_HC_MIXED_LAYERS,
    next_attn_hc_mixed_layers,
)

# Locked hyperparameters from PLAN-qwen4-hrnax-ultimate.md v3 §4 (Stage 3–4)
Q1_TARGET_SEALED_KL = 0.010
Q1_TARGET_TOP1 = 0.980
S1_TARGET_SEALED_KL = 0.025
S1_TARGET_TOP1 = 0.955
GATE_G2_MAX_BAKE_IN_DELTA = 1e-6


@dataclass(frozen=True)
class Qwen4QadConfig:
    mode: str = "step3a"  # "masked_sparse" (S1) | "step3a" (Q1 & S1 final polish)
    dflash_tap_ids: Tuple[int, ...] = DEFAULT_QWEN4_DFLASH2_TAP_IDS
    dflash_tap_weight: float = 0.5
    boundary_kl_weight: float = 3.0
    min_expert_tokens: int = 32
    lr_scale: float = 2e-5
    lr_norm_hc: float = 3e-6
    lr_lora: float = 1e-4
    l2_anchor: float = 1e-3
    micro_batch_seqs: int = 2
    grad_accum_seqs: int = 32
    grad_checkpoint: bool = True
    freeze_routers: bool = True
    freeze_su: bool = True
    freeze_indexer: bool = True
    freeze_ple: bool = True

    @property
    def next_attn_hc_layers(self) -> Tuple[int, ...]:
        return next_attn_hc_mixed_layers(self.dflash_tap_ids)


def is_parameter_frozen(param_name: str, cfg: Qwen4QadConfig) -> bool:
    """Enforce frozen Qwen4 subsystems during Masked-Sparse QAD and Step 3A continuous polish."""
    if cfg.freeze_routers and (".mlp.gate." in param_name or param_name.endswith(".mlp.gate.weight")):
        return True
    if cfg.freeze_su and param_name.endswith(".hrq_su"):
        return True
    if cfg.freeze_indexer and ".indexer." in param_name:
        return True
    if cfg.freeze_ple and ".ple." in param_name:
        return True
    if cfg.mode == "step3a":
        # Step 3A continuous-only polish: train ONLY hrq_s scales and trunk norms / HC weights (0 bit-flips!).
        if param_name.endswith(".hrq_s") or param_name.endswith(".hrq_s_t8") or param_name.endswith(".hrq_s_t4"):
            return False
        if "hyper_connection" in param_name or "norm" in param_name:
            return False
        return True
    if cfg.mode == "masked_sparse":
        if "hyper_connection" in param_name:
            return True
        return False
    raise ValueError(f"unknown QAD mode {cfg.mode!r}")


def masked_expert_update_mask(token_counts: Sequence[int], min_tokens: int = 32) -> List[bool]:
    """Return boolean mask `count >= min_tokens` gating AdamW updates per routed expert."""
    return [int(c) >= int(min_tokens) for c in token_counts]


def verify_bake_in_zero_delta(
    in_memory_kl: float,
    exported_pack_kl: float,
    in_memory_top1: float,
    exported_pack_top1: float,
    sku: str,
) -> Dict[str, Any]:
    """Gate G2 verification: exact `0.000000` bake-in delta + SKU quality target bar."""
    kl_delta = abs(float(exported_pack_kl) - float(in_memory_kl))
    top1_delta = abs(float(exported_pack_top1) - float(in_memory_top1))
    bake_in_ok = math.isfinite(kl_delta) and kl_delta <= GATE_G2_MAX_BAKE_IN_DELTA

    sku_l = sku.lower()
    if sku_l in ("q1", "q1-128g"):
        kl_bar, top1_bar = Q1_TARGET_SEALED_KL, Q1_TARGET_TOP1
    elif sku_l in ("s1", "s1-32g"):
        kl_bar, top1_bar = S1_TARGET_SEALED_KL, S1_TARGET_TOP1
    else:
        raise ValueError(f"unknown sku {sku!r}")

    quality_ok = (exported_pack_kl <= kl_bar) and (exported_pack_top1 >= top1_bar)
    return {
        "sku": sku,
        "in_memory_kl": float(in_memory_kl),
        "exported_pack_kl": float(exported_pack_kl),
        "bake_in_kl_delta": kl_delta,
        "bake_in_top1_delta": top1_delta,
        "bake_in_pass": bake_in_ok,
        "quality_kl_bar": kl_bar,
        "quality_top1_bar": top1_bar,
        "quality_pass": quality_ok,
        "gate_g2_pass": bake_in_ok and quality_ok,
    }


def step3a_scale_grad_torch(
    d_y: Any,
    x_rot: Any,
    q_int8: Any,
    c_row: Any,
    s_cur: Any,
    s_init: Any,
    l2_anchor: float = 1e-3,
) -> Tuple[Any, Any]:
    """Memory-efficient `O(T * N)` exact gradient w.r.t. per-row `hrq_s` (`0` integer bit-flips).

    Since `y[t, n] = s[n] * (dot(x_rot[t], q[n]) + c[t])`, we have:
      `dL/ds[n] = sum_t d_y[t, n] * (dot(x_rot[t], q[n]) + c[t]) + 2 * l2_anchor * (s[n] - s_init[n])`
    Computing `u = x_rot @ q.T + c[:, None]` avoids storing `[T, N, K]` intermediates!
    """
    import torch

    u = torch.matmul(x_rot.float(), q_int8.float().t()) + c_row.float().unsqueeze(1)
    grad_s = (d_y.float() * u).sum(dim=0) + 2.0 * float(l2_anchor) * (s_cur.float() - s_init.float())
    return grad_s, u


def qwen4_qad_loss_torch(
    student_logits: Any,
    teacher_top64_ids: Any,
    teacher_top64_logits: Any,
    student_taps: Dict[int, Any],
    teacher_taps: Dict[int, Any],
    boundary_mask: Optional[Any] = None,
    cfg: Optional[Qwen4QadConfig] = None,
) -> Tuple[Any, Dict[str, float]]:
    """Combined Masked-Sparse QAD / Step 3A loss: top-64 KL + 3x boundary KL + 0.5x NextAttnHcMixed MSE."""
    import torch
    import torch.nn.functional as F

    c = cfg or Qwen4QadConfig()
    log_ps_full = F.log_softmax(student_logits.float(), dim=-1)
    log_ps = torch.gather(log_ps_full, dim=-1, index=teacher_top64_ids.long())
    log_pt = F.log_softmax(teacher_top64_logits.float(), dim=-1)
    pt = torch.exp(log_pt)
    kl_tok = torch.sum(pt * (log_pt - log_ps), dim=-1).clamp_min(0.0)

    if boundary_mask is not None:
        w_tok = torch.where(boundary_mask.bool(), c.boundary_kl_weight, 1.0)
        kl_loss = (kl_tok * w_tok).sum() / w_tok.sum().clamp_min(1.0)
    else:
        kl_loss = kl_tok.mean()

    tap_mse = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    expected_layers = c.next_attn_hc_layers
    matched_taps = 0
    for lyr in expected_layers:
        if lyr in student_taps and lyr in teacher_taps:
            st = student_taps[lyr].float()
            tt = teacher_taps[lyr].float()
            tap_mse = tap_mse + F.mse_loss(st, tt)
            matched_taps += 1
    if matched_taps > 0:
        tap_mse = tap_mse / float(matched_taps)

    total = kl_loss + float(c.dflash_tap_weight) * tap_mse
    metrics = {
        "total_loss": float(total.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "tap_mse": float(tap_mse.detach().item()),
        "matched_taps": float(matched_taps),
    }
    return total, metrics
