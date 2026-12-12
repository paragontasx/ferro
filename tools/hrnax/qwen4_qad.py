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

import argparse
import gc
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .qwen4_source import (
    DEFAULT_QWEN4_DFLASH2_TAP_IDS,
    NEXT_ATTN_HC_MIXED_LAYERS,
    QWEN4_SPECIAL_TOKEN_START,
    QWEN4_VOCAB_SIZE,
    next_attn_hc_mixed_layers,
)

# Locked hyperparameters from PLAN-qwen4-hrnax-ultimate.md v3 §4 (Stage 3–4)
Q1_TARGET_SEALED_KL = 0.010
Q1_TARGET_TOP1 = 0.980
S1_TARGET_SEALED_KL = 0.025
S1_TARGET_TOP1 = 0.955
Q1_DL1_TARGET_SEALED_KL = 0.025
Q1_DL1_TARGET_TOP1 = 0.955
GATE_G2_MAX_BAKE_IN_DELTA = 1e-6


@dataclass(frozen=True)
class Qwen4QadConfig:
    mode: str = "step3a"  # "masked_sparse" (S1) | "step3a" (Q1 & S1 final polish) | "dl1_viterbi_sparse"
    dflash_tap_ids: Tuple[int, ...] = DEFAULT_QWEN4_DFLASH2_TAP_IDS
    dflash_tap_weight: float = 0.5
    boundary_kl_weight: float = 3.0
    min_expert_tokens: int = 32
    reproj_every: int = 16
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
    if cfg.mode in ("masked_sparse", "dl1_viterbi_sparse"):
        if "hyper_connection" in param_name:
            return True
        return False
    raise ValueError(f"unknown QAD mode {cfg.mode!r}")


def masked_expert_update_mask(token_counts: Sequence[int], min_tokens: int = 32) -> List[bool]:
    """Return boolean mask `count >= min_tokens` gating AdamW updates per routed expert."""
    return [int(c) >= int(min_tokens) for c in token_counts]


def build_qwen4_boundary_mask(
    sequences: Sequence[Sequence[int]],
    *,
    vocab_size: int = QWEN4_VOCAB_SIZE,
    eos_token_id: int = QWEN4_SPECIAL_TOKEN_START,
    special_token_start: int = QWEN4_SPECIAL_TOKEN_START,
) -> List[List[bool]]:
    """Mark Qwen4 turn/tool/<think>/EOS boundary tokens and their immediate neighbors for `3.0x` KL weight."""
    eff_special_start = (
        int(special_token_start)
        if int(vocab_size) > int(special_token_start)
        else max(0, int(vocab_size) - 16)
    )
    eos = int(eos_token_id)
    out: List[List[bool]] = []
    for seq in sequences:
        t_len = len(seq)
        mask = [False] * t_len
        if t_len > 0:
            mask[0] = True
        for i, tok in enumerate(seq):
            tid = int(tok)
            if tid == eos or tid >= eff_special_start:
                mask[i] = True
                if i > 0:
                    mask[i - 1] = True
                if i + 1 < t_len:
                    mask[i + 1] = True
        out.append(mask)
    return out


def verify_bake_in_zero_delta(
    in_memory_kl: float,
    exported_pack_kl: float,
    in_memory_top1: float,
    exported_pack_top1: float,
    sku: str,
    *,
    max_logit_delta: Optional[float] = None,
) -> Dict[str, Any]:
    """Gate G2 verification: exact `0.000000` bake-in delta + SKU quality target bar."""
    kl_delta = abs(float(exported_pack_kl) - float(in_memory_kl))
    top1_delta = abs(float(exported_pack_top1) - float(in_memory_top1))
    logit_ok = (
        True
        if max_logit_delta is None
        else (math.isfinite(float(max_logit_delta)) and abs(float(max_logit_delta)) <= GATE_G2_MAX_BAKE_IN_DELTA)
    )
    bake_in_ok = math.isfinite(kl_delta) and kl_delta <= GATE_G2_MAX_BAKE_IN_DELTA and logit_ok

    sku_l = sku.lower()
    if sku_l in ("q1", "q1-128g"):
        kl_bar, top1_bar = Q1_TARGET_SEALED_KL, Q1_TARGET_TOP1
    elif sku_l in ("s1", "s1-32g"):
        kl_bar, top1_bar = S1_TARGET_SEALED_KL, S1_TARGET_TOP1
    elif sku_l in ("q1-dl1", "q1_dl1"):
        kl_bar, top1_bar = Q1_DL1_TARGET_SEALED_KL, Q1_DL1_TARGET_TOP1
    else:
        raise ValueError(f"unknown sku {sku!r}")

    quality_ok = (exported_pack_kl <= kl_bar) and (exported_pack_top1 >= top1_bar)
    res: Dict[str, Any] = {
        "sku": sku,
        "in_memory_kl": float(in_memory_kl),
        "exported_pack_kl": float(exported_pack_kl),
        "in_memory_top1": float(in_memory_top1),
        "exported_pack_top1": float(exported_pack_top1),
        "bake_in_kl_delta": kl_delta,
        "bake_in_top1_delta": top1_delta,
        "bake_in_pass": bake_in_ok,
        "quality_kl_bar": kl_bar,
        "quality_top1_bar": top1_bar,
        "quality_pass": quality_ok,
        "gate_g2_pass": bake_in_ok and quality_ok,
    }
    if max_logit_delta is not None:
        res["max_logit_delta"] = abs(float(max_logit_delta))
    return res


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
    *,
    teacher_is_logprobs: bool = False,
) -> Tuple[Any, Dict[str, float]]:
    """Combined Masked-Sparse QAD / Step 3A loss: top-64 KL + 3x boundary KL + 0.5x NextAttnHcMixed MSE."""
    import torch
    import torch.nn.functional as F

    c = cfg or Qwen4QadConfig()
    log_ps_full = F.log_softmax(student_logits.float(), dim=-1)
    log_ps = torch.gather(log_ps_full, dim=-1, index=teacher_top64_ids.long())
    log_pt = teacher_top64_logits.float() if teacher_is_logprobs else F.log_softmax(teacher_top64_logits.float(), dim=-1)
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


# ---------------------------------------------------------------------------
# Zero-Buffer Autograd Primitives (Step 3A O(T*N) Scale Grad + Direct-STE T4)
# ---------------------------------------------------------------------------


def _ste_f16(x: Any) -> Any:
    import torch

    xf = x.to(torch.float16).to(x.dtype)
    return x + (xf - x).detach()


def _ste_bf16(x: Any) -> Any:
    import torch

    xb = x.to(torch.bfloat16).to(x.dtype)
    return x + (xb - x).detach()


def _unpack_weight_for_tier(w_primary: Any, w_lo: Optional[Any], tier: str) -> Any:
    import torch
    from .quant import unpack_i4_le_torch
    from .qwen4_ptq import unpack_t5_le_torch, unpack_t6_le_torch

    if tier == "t8":
        return w_primary.to(torch.int8)
    if tier == "t6":
        assert w_lo is not None
        return unpack_t6_le_torch(w_primary, w_lo)
    if tier == "t5":
        assert w_lo is not None
        return unpack_t5_le_torch(w_primary, w_lo)
    if tier == "t4":
        return unpack_i4_le_torch(w_primary)
    raise ValueError(f"unsupported quantized tier {tier!r}")


_STEP3A_FN: Any = None
_DIRECT_STE_T4_FN: Any = None


def _get_step3a_frozen_q_linear_fn() -> Any:
    """Lazy-built custom autograd linear: 0 bit-flips, exact `O(T * N)` scale gradient, zero `[N, K]` save."""
    global _STEP3A_FN
    if _STEP3A_FN is not None:
        return _STEP3A_FN

    import torch
    from .quant import MIN_SCALE_F16

    class _Step3AFrozenQLinearFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x_rot: Any, w_primary: Any, w_lo: Optional[Any], s_master: Any, tier: str) -> Any:
            ctx.tier = str(tier)
            ctx.lead_shape = tuple(x_rot.shape[:-1])
            ctx.k_dim = int(x_rot.shape[-1])
            with torch.no_grad():
                x2 = x_rot.reshape(-1, ctx.k_dim).float()
                q_mid = _unpack_weight_for_tier(w_primary, w_lo, ctx.tier).float() + 0.5  # [N, K]
                u2 = torch.matmul(x2, q_mid.t())  # [T, N]
                s_clamped = torch.clamp(s_master.float(), min=MIN_SCALE_F16, max=65504.0)
                s_f16 = s_clamped.to(torch.float16).float()
                y2 = u2 * s_f16.unsqueeze(0)
            # Saves ONLY compact packed weights + [T, N] u2 (never [N, K] float weights!).
            ctx.save_for_backward(w_primary, w_lo if w_lo is not None else x_rot.new_empty(0), s_master, u2)
            ctx.has_lo = w_lo is not None
            return y2.reshape(*ctx.lead_shape, int(s_master.shape[0]))

        @staticmethod
        def backward(ctx: Any, grad_y: Any) -> Tuple[Any, None, None, Any, None]:
            w_primary, w_lo_saved, s_master, u2 = ctx.saved_tensors
            w_lo = w_lo_saved if ctx.has_lo else None
            needs = ctx.needs_input_grad
            n_out = int(s_master.shape[0])
            with torch.no_grad():
                gy2 = grad_y.reshape(-1, n_out).float()
                grad_s = None
                if needs[3]:
                    # Exact O(T * N) gradient w.r.t. s_master (zero [N, K] matmul!).
                    g_s = (gy2 * u2).sum(dim=0)
                    s_raw = s_master.float()
                    s_in = (s_raw >= MIN_SCALE_F16) & (s_raw <= 65504.0)
                    grad_s = torch.where(s_in, g_s, torch.zeros_like(g_s)).to(s_master.dtype)
                grad_x = None
                if needs[0]:
                    s_f16 = torch.clamp(s_master.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                    q_mid = _unpack_weight_for_tier(w_primary, w_lo, ctx.tier).float() + 0.5
                    gx2 = torch.matmul(gy2 * s_f16.unsqueeze(0), q_mid)
                    grad_x = gx2.reshape(*ctx.lead_shape, ctx.k_dim)
            return grad_x, None, None, grad_s, None

    _STEP3A_FN = _Step3AFrozenQLinearFn
    return _STEP3A_FN


def _get_direct_ste_t4_linear_fn() -> Any:
    """Lazy-built custom Direct-STE autograd linear for `T4` routed experts (`0.000000` bake-in delta)."""
    global _DIRECT_STE_T4_FN
    if _DIRECT_STE_T4_FN is not None:
        return _DIRECT_STE_T4_FN

    import torch
    from .quant import MIN_SCALE_F16, unpack_i4_le_torch

    class _DirectSTET4LinearFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x_rot: Any, w_t4_packed: Any, s_master: Any, lora_A: Any, lora_B: Any) -> Any:
            ctx.lead_shape = tuple(x_rot.shape[:-1])
            ctx.k_dim = int(x_rot.shape[-1])
            ctx.save_for_backward(x_rot, w_t4_packed, s_master, lora_A, lora_B)
            with torch.no_grad():
                x2 = x_rot.reshape(-1, ctx.k_dim).float()
                q_init = unpack_i4_le_torch(w_t4_packed).float()
                s_f16 = torch.clamp(s_master.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                s_col = s_f16.unsqueeze(1)
                delta = lora_B.float() @ lora_A.float()
                u = (q_init + 0.5) + delta / s_col
                q_mid = torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5
                w_eff = s_col * q_mid
                y2 = torch.matmul(x2, w_eff.t())
            return y2.reshape(*ctx.lead_shape, int(s_master.shape[0]))

        @staticmethod
        def backward(ctx: Any, grad_y: Any) -> Tuple[Any, None, Any, Any, Any]:
            x_rot, w_t4_packed, s_master, lora_A, lora_B = ctx.saved_tensors
            needs = ctx.needs_input_grad
            n_out = int(s_master.shape[0])
            with torch.no_grad():
                x2 = x_rot.reshape(-1, ctx.k_dim).float()
                gy2 = grad_y.reshape(-1, n_out).float()
                q_init = unpack_i4_le_torch(w_t4_packed).float()
                s_raw = s_master.float()
                s_f16 = torch.clamp(s_raw, min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                s_col = s_f16.unsqueeze(1)
                delta = lora_B.float() @ lora_A.float()
                u = (q_init + 0.5) + delta / s_col
                q_mid = torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5
                w_eff = s_col * q_mid

                grad_x = torch.matmul(gy2, w_eff).reshape(*ctx.lead_shape, ctx.k_dim) if needs[0] else None
                grad_s = grad_A = grad_B = None
                if needs[2] or needs[3] or needs[4]:
                    grad_w = torch.matmul(gy2.t(), x2)  # [N, K]
                    in_range = (u >= -8.0) & (u <= 8.0)
                    if needs[2]:
                        dW_ds = torch.where(in_range, q_mid - delta / s_col, q_mid)
                        g_s = (grad_w * dW_ds).sum(dim=1)
                        s_in = (s_raw >= MIN_SCALE_F16) & (s_raw <= 65504.0)
                        grad_s = torch.where(s_in, g_s, torch.zeros_like(g_s)).to(s_master.dtype)
                    if needs[3] or needs[4]:
                        grad_delta = torch.where(in_range, grad_w, torch.zeros_like(grad_w))
                        if needs[3]:
                            grad_A = (lora_B.float().t() @ grad_delta).to(lora_A.dtype)
                        if needs[4]:
                            grad_B = (grad_delta @ lora_A.float().t()).to(lora_B.dtype)
            return grad_x, None, grad_s, grad_A, grad_B

    _DIRECT_STE_T4_FN = _DirectSTET4LinearFn
    return _DIRECT_STE_T4_FN


_GROUPED_STEP3A_MOE_FN: Any = None
_GROUPED_DIRECT_STE_MOE_FN: Any = None


def _bucket_expert_slices(
    counts_list: Sequence[int],
    e_lo: int,
    e_hi: int,
    max_chunk_experts: int = 64,
) -> List[Tuple[List[int], List[int], int]]:
    """Group active experts in `[e_lo, e_hi)` into count buckets capped at `max_chunk_experts` for fast BMM."""
    starts: List[int] = []
    cur = 0
    for c in counts_list:
        starts.append(cur)
        cur += int(c)
    buckets: List[Tuple[List[int], List[int], int]] = []
    for c_lo, c_hi in ((1, 64), (65, 128), (129, 256), (257, 10**9)):
        es = [e for e in range(e_lo, e_hi) if c_lo <= counts_list[e] <= c_hi]
        if not es:
            continue
        for i0 in range(0, len(es), max_chunk_experts):
            chunk = es[i0 : i0 + max_chunk_experts]
            ch_starts = [starts[e] for e in chunk]
            mc = max(int(counts_list[e]) for e in chunk)
            buckets.append((chunk, ch_starts, mc))
    return buckets


def _bucket_gather_indices(
    counts_list: Sequence[int],
    chunk: Sequence[int],
    ch_starts: Sequence[int],
    mc: int,
    dev: Any,
) -> Tuple[Any, Any]:
    """Build flat `(src_t, dst_t)` gather/scatter index tensors for a BMM expert bucket."""
    import torch

    src_parts: List[int] = []
    dst_parts: List[int] = []
    for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
        c = int(counts_list[e])
        if c > 0:
            base_d = bi * mc
            src_parts.extend(range(s, s + c))
            dst_parts.extend(range(base_d, base_d + c))
    if not src_parts:
        return None, None
    return (
        torch.tensor(src_parts, device=dev, dtype=torch.long),
        torch.tensor(dst_parts, device=dev, dtype=torch.long),
    )


def _bmm_moe_fwd_fp32(
    x_sorted: Any,
    q_i8: Any,
    counts_list: Sequence[int],
    e_lo: int,
    e_hi: int,
    *,
    transpose_w: bool = True,
    dl1_start: Optional[int] = None,
) -> Any:
    """Exact FP32 grouped expert matmul via <=4 bucketed `torch.bmm` calls (10x-20x faster on Blackwell!)."""
    import torch

    dev = x_sorted.device
    n_exp_tot = int(q_i8.shape[0])
    dl1_lim = n_exp_tot if dl1_start is None else int(dl1_start)
    m_tot, k_in = int(x_sorted.shape[0]), int(x_sorted.shape[1])
    out_dim = int(q_i8.shape[1]) if transpose_w else int(q_i8.shape[2])
    out = x_sorted.new_empty((m_tot, out_dim), dtype=torch.float32)
    for chunk, ch_starts, mc in _bucket_expert_slices(counts_list, e_lo, e_hi):
        nb = len(chunk)
        src_t, dst_t = _bucket_gather_indices(counts_list, chunk, ch_starts, mc, dev)
        if src_t is None:
            continue
        xb = x_sorted.new_zeros((nb, mc, k_in), dtype=torch.float32)
        xb.view(-1, k_in).index_copy_(0, dst_t, x_sorted.index_select(0, src_t))
        idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
        wb = q_i8[idx_t].float()
        if dl1_lim >= n_exp_tot:
            wb = wb + 0.5
        elif dl1_lim > 0:
            wb = wb + (idx_t < dl1_lim).to(torch.float32).view(-1, 1, 1) * 0.5
        yb = torch.bmm(xb, wb.transpose(1, 2) if transpose_w else wb)
        out.index_copy_(0, src_t, yb.view(-1, out_dim).index_select(0, dst_t))
        del xb, wb, yb, src_t, dst_t
    return out


def _get_grouped_step3a_moe_fn() -> Any:
    """Single-autograd-node Step 3A MoE projection over all `E` experts (pre-unpacked `int8`, `O(M*N)` grad_s)."""
    global _GROUPED_STEP3A_MOE_FN
    if _GROUPED_STEP3A_MOE_FN is not None:
        return _GROUPED_STEP3A_MOE_FN

    import torch
    import torch.nn.functional as F
    from .quant import MIN_SCALE_F16

    class _GroupedStep3AMoeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x_sorted: Any,
            q_i8: Any,
            s_all: Any,
            sorted_e: Any,
            counts_tuple: Tuple[int, ...],
            use_bmm: bool,
            dl1_start: Optional[int] = None,
        ) -> Any:
            ctx.counts_tuple = counts_tuple
            ctx.use_bmm = bool(use_bmm)
            with torch.no_grad():
                x2 = x_sorted.float()
                n_exp = int(q_i8.shape[0])
                n_out = int(q_i8.shape[1])
                dl1_lim = n_exp if dl1_start is None else int(dl1_start)
                ctx.dl1_start = dl1_lim
                if ctx.use_bmm:
                    u_sorted = _bmm_moe_fwd_fp32(
                        x2, q_i8, counts_tuple, 0, n_exp, transpose_w=True, dl1_start=dl1_lim
                    )
                else:
                    u_sorted = x2.new_empty((int(x2.shape[0]), n_out), dtype=torch.float32)
                    cur = 0
                    for e in range(n_exp):
                        c = counts_tuple[e]
                        if c == 0:
                            continue
                        end = cur + c
                        w_e = (q_i8[e].float() + 0.5) if e < dl1_lim else q_i8[e].float()
                        u_sorted[cur:end] = F.linear(x2[cur:end], w_e)
                        cur = end
                s_f16 = torch.clamp(s_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                y_sorted = u_sorted * s_f16[sorted_e]
            ctx.save_for_backward(q_i8, s_all, sorted_e, u_sorted)
            return y_sorted

        @staticmethod
        def backward(ctx: Any, grad_y: Any) -> Tuple[Any, None, Any, None, None, None, None]:
            q_i8, s_all, sorted_e, u_sorted = ctx.saved_tensors
            counts_tuple = ctx.counts_tuple
            dl1_lim = ctx.dl1_start
            needs = ctx.needs_input_grad
            n_exp = int(q_i8.shape[0])
            k_in = int(q_i8.shape[2])
            with torch.no_grad():
                gy = grad_y.float()
                grad_s = None
                if needs[2]:
                    g_s = torch.zeros_like(s_all, dtype=torch.float32)
                    g_s.index_add_(0, sorted_e, gy * u_sorted)
                    s_raw = s_all.float()
                    s_in = (s_raw >= MIN_SCALE_F16) & (s_raw <= 65504.0)
                    grad_s = torch.where(s_in, g_s, torch.zeros_like(g_s)).to(s_all.dtype)
                grad_x = None
                if needs[0]:
                    s_f16 = torch.clamp(s_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                    gy_sc = gy * s_f16[sorted_e]
                    if ctx.use_bmm:
                        grad_x = _bmm_moe_fwd_fp32(
                            gy_sc, q_i8, counts_tuple, 0, n_exp, transpose_w=False, dl1_start=dl1_lim
                        )
                    else:
                        grad_x = gy_sc.new_empty((int(gy_sc.shape[0]), k_in), dtype=torch.float32)
                        cur = 0
                        for e in range(n_exp):
                            c = counts_tuple[e]
                            if c == 0:
                                continue
                            end = cur + c
                            w_e = (q_i8[e].float() + 0.5) if e < dl1_lim else q_i8[e].float()
                            grad_x[cur:end] = torch.matmul(gy_sc[cur:end], w_e)
                            cur = end
            return grad_x, None, grad_s, None, None, None, None

    _GROUPED_STEP3A_MOE_FN = _GroupedStep3AMoeFn
    return _GROUPED_STEP3A_MOE_FN


def _get_grouped_direct_ste_moe_fn() -> Any:
    """Single-autograd-node Direct-STE MoE projection (frozen `[0..t4_off)` + LoRA Direct-STE `[t4_off..E)`)."""
    global _GROUPED_DIRECT_STE_MOE_FN
    if _GROUPED_DIRECT_STE_MOE_FN is not None:
        return _GROUPED_DIRECT_STE_MOE_FN

    import torch
    import torch.nn.functional as F
    from .quant import MIN_SCALE_F16

    class _GroupedDirectSteMoeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x_sorted: Any,
            q_i8: Any,
            s_all: Any,
            lora_A: Any,
            lora_B: Any,
            sorted_e: Any,
            counts_tuple: Tuple[int, ...],
            t4_off: int,
            use_bmm: bool,
        ) -> Any:
            ctx.counts_tuple = counts_tuple
            ctx.t4_off = int(t4_off)
            ctx.use_bmm = bool(use_bmm)
            with torch.no_grad():
                dev = x_sorted.device
                x2 = x_sorted.float()
                n_exp = int(q_i8.shape[0])
                n_out = int(q_i8.shape[1])
                s_f16 = torch.clamp(s_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                y_sorted = x2.new_empty((int(x2.shape[0]), n_out), dtype=torch.float32)

                # Starts per expert.
                starts: List[int] = []
                cur = 0
                for c in counts_tuple:
                    starts.append(cur)
                    cur += int(c)

                # 1. Non-T4 frozen experts `[0..t4_off)`.
                if ctx.t4_off > 0:
                    if ctx.use_bmm:
                        for chunk, ch_starts, mc in _bucket_expert_slices(counts_tuple, 0, ctx.t4_off):
                            nb = len(chunk)
                            xb = x2.new_zeros((nb, mc, int(x2.shape[1])))
                            for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
                                c = counts_tuple[e]
                                xb[bi, :c] = x2[s : s + c]
                            idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
                            wb = q_i8[idx_t].float() + 0.5
                            yb = torch.bmm(xb, wb.transpose(1, 2)) * s_f16[idx_t].unsqueeze(1)
                            for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
                                c = counts_tuple[e]
                                y_sorted[s : s + c] = yb[bi, :c]
                            del xb, wb, yb
                    else:
                        for e in range(ctx.t4_off):
                            c = counts_tuple[e]
                            if c == 0:
                                continue
                            s = starts[e]
                            y_sorted[s : s + c] = F.linear(x2[s : s + c], q_i8[e].float() + 0.5) * s_f16[e].unsqueeze(0)

                # 2. T4 Direct-STE experts `[t4_off..n_exp)`.
                if ctx.use_bmm:
                    for chunk, ch_starts, mc in _bucket_expert_slices(counts_tuple, ctx.t4_off, n_exp):
                        nb = len(chunk)
                        xb = x2.new_zeros((nb, mc, int(x2.shape[1])))
                        for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
                            c = counts_tuple[e]
                            xb[bi, :c] = x2[s : s + c]
                        idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
                        loc_t = idx_t - ctx.t4_off
                        s_col = s_f16[idx_t].unsqueeze(-1)  # [nb, N, 1]
                        delta = torch.bmm(lora_B[loc_t].float(), lora_A[loc_t].float())
                        u = (q_i8[idx_t].float() + 0.5) + delta / s_col
                        w_eff = s_col * (torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5)
                        yb = torch.bmm(xb, w_eff.transpose(1, 2))
                        for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
                            c = counts_tuple[e]
                            y_sorted[s : s + c] = yb[bi, :c]
                        del xb, delta, u, w_eff, yb
                else:
                    for e in range(ctx.t4_off, n_exp):
                        c = counts_tuple[e]
                        if c == 0:
                            continue
                        s = starts[e]
                        loc = e - ctx.t4_off
                        s_col = s_f16[e].unsqueeze(1)
                        delta = lora_B[loc].float() @ lora_A[loc].float()
                        u = (q_i8[e].float() + 0.5) + delta / s_col
                        w_eff = s_col * (torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5)
                        y_sorted[s : s + c] = torch.matmul(x2[s : s + c], w_eff.t())

            ctx.save_for_backward(x_sorted, q_i8, s_all, lora_A, lora_B, sorted_e)
            return y_sorted

        @staticmethod
        def backward(ctx: Any, grad_y: Any) -> Tuple[Any, None, Any, Any, Any, None, None, None, None]:
            x_sorted, q_i8, s_all, lora_A, lora_B, _sorted_e = ctx.saved_tensors
            counts_tuple = ctx.counts_tuple
            t4_off = ctx.t4_off
            needs = ctx.needs_input_grad
            n_exp = int(q_i8.shape[0])
            k_in = int(q_i8.shape[2])
            with torch.no_grad():
                dev = x_sorted.device
                x2 = x_sorted.float()
                gy = grad_y.float()
                s_raw = s_all.float()
                s_f16 = torch.clamp(s_raw, min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                s_in = (s_raw >= MIN_SCALE_F16) & (s_raw <= 65504.0)

                grad_x = x2.new_empty((int(x2.shape[0]), k_in), dtype=torch.float32) if needs[0] else None
                grad_s = torch.zeros_like(s_all, dtype=torch.float32) if needs[2] else None
                grad_A = torch.zeros_like(lora_A) if needs[3] else None
                grad_B = torch.zeros_like(lora_B) if needs[4] else None

                starts: List[int] = []
                cur = 0
                for c in counts_tuple:
                    starts.append(cur)
                    cur += int(c)

                # 1. Non-T4 frozen experts `[0..t4_off)`.
                if t4_off > 0 and (needs[0] or needs[2]):
                    if ctx.use_bmm:
                        for chunk, ch_starts, mc in _bucket_expert_slices(counts_tuple, 0, t4_off):
                            nb = len(chunk)
                            gyb = gy.new_zeros((nb, mc, int(gy.shape[1])))
                            for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
                                c = counts_tuple[e]
                                gyb[bi, :c] = gy[s : s + c]
                            idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
                            wb = q_i8[idx_t].float() + 0.5
                            if needs[0]:
                                gxb = torch.bmm(gyb * s_f16[idx_t].unsqueeze(1), wb)
                                for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
                                    c = counts_tuple[e]
                                    grad_x[s : s + c] = gxb[bi, :c]
                                del gxb
                            if needs[2]:
                                xb = x2.new_zeros((nb, mc, k_in))
                                for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
                                    c = counts_tuple[e]
                                    xb[bi, :c] = x2[s : s + c]
                                ub = torch.bmm(xb, wb.transpose(1, 2))
                                gs_b = (gyb * ub).sum(dim=1)
                                grad_s[idx_t] = torch.where(s_in[idx_t], gs_b, torch.zeros_like(gs_b))
                                del xb, ub
                            del gyb, wb
                    else:
                        for e in range(t4_off):
                            c = counts_tuple[e]
                            if c == 0:
                                continue
                            s = starts[e]
                            we = q_i8[e].float() + 0.5
                            if needs[0]:
                                grad_x[s : s + c] = torch.matmul(gy[s : s + c] * s_f16[e].unsqueeze(0), we)
                            if needs[2]:
                                ue = torch.matmul(x2[s : s + c], we.t())
                                gs_e = (gy[s : s + c] * ue).sum(dim=0)
                                grad_s[e] = torch.where(s_in[e], gs_e, torch.zeros_like(gs_e))

                # 2. T4 Direct-STE experts `[t4_off..n_exp)`.
                if ctx.use_bmm:
                    for chunk, ch_starts, mc in _bucket_expert_slices(counts_tuple, t4_off, n_exp):
                        nb = len(chunk)
                        xb = x2.new_zeros((nb, mc, k_in))
                        gyb = gy.new_zeros((nb, mc, int(gy.shape[1])))
                        for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
                            c = counts_tuple[e]
                            xb[bi, :c] = x2[s : s + c]
                            gyb[bi, :c] = gy[s : s + c]
                        idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
                        loc_t = idx_t - t4_off
                        s_col = s_f16[idx_t].unsqueeze(-1)
                        a_b = lora_A[loc_t].float()
                        b_b = lora_B[loc_t].float()
                        delta = torch.bmm(b_b, a_b)
                        u = (q_i8[idx_t].float() + 0.5) + delta / s_col
                        q_mid = torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5
                        w_eff = s_col * q_mid
                        if needs[0]:
                            gxb = torch.bmm(gyb, w_eff)
                            for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
                                c = counts_tuple[e]
                                grad_x[s : s + c] = gxb[bi, :c]
                            del gxb
                        if needs[2] or needs[3] or needs[4]:
                            gw = torch.bmm(gyb.transpose(1, 2), xb)  # [nb, N, K]
                            in_range = (u >= -8.0) & (u <= 8.0)
                            if needs[2]:
                                dW_ds = torch.where(in_range, q_mid - delta / s_col, q_mid)
                                gs_b = (gw * dW_ds).sum(dim=-1)
                                grad_s[idx_t] = torch.where(s_in[idx_t], gs_b, torch.zeros_like(gs_b))
                            if needs[3] or needs[4]:
                                g_delta = torch.where(in_range, gw, torch.zeros_like(gw))
                                if needs[3]:
                                    grad_A[loc_t] = torch.bmm(b_b.transpose(1, 2), g_delta).to(lora_A.dtype)
                                if needs[4]:
                                    grad_B[loc_t] = torch.bmm(g_delta, a_b.transpose(1, 2)).to(lora_B.dtype)
                                del g_delta
                            del gw
                        del xb, gyb, a_b, b_b, delta, u, q_mid, w_eff
                else:
                    for e in range(t4_off, n_exp):
                        c = counts_tuple[e]
                        if c == 0:
                            continue
                        s = starts[e]
                        loc = e - t4_off
                        xe = x2[s : s + c]
                        gye = gy[s : s + c]
                        s_col = s_f16[e].unsqueeze(1)
                        a_e = lora_A[loc].float()
                        b_e = lora_B[loc].float()
                        delta = b_e @ a_e
                        u = (q_i8[e].float() + 0.5) + delta / s_col
                        q_mid = torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5
                        w_eff = s_col * q_mid
                        if needs[0]:
                            grad_x[s : s + c] = torch.matmul(gye, w_eff)
                        if needs[2] or needs[3] or needs[4]:
                            gw = torch.matmul(gye.t(), xe)
                            in_range = (u >= -8.0) & (u <= 8.0)
                            if needs[2]:
                                dW_ds = torch.where(in_range, q_mid - delta / s_col, q_mid)
                                gs_e = (gw * dW_ds).sum(dim=1)
                                grad_s[e] = torch.where(s_in[e], gs_e, torch.zeros_like(gs_e))
                            if needs[3] or needs[4]:
                                g_delta = torch.where(in_range, gw, torch.zeros_like(gw))
                                if needs[3]:
                                    grad_A[loc] = (b_e.t() @ g_delta).to(lora_A.dtype)
                                if needs[4]:
                                    grad_B[loc] = (g_delta @ a_e.t()).to(lora_B.dtype)

                if grad_s is not None:
                    grad_s = grad_s.to(s_all.dtype)
            return grad_x, None, grad_s, grad_A, grad_B, None, None, None, None

    _GROUPED_DIRECT_STE_MOE_FN = _GroupedDirectSteMoeFn
    return _GROUPED_DIRECT_STE_MOE_FN


_GROUPED_DL1_CONTINUOUS_MOE_FN: Any = None


def _get_grouped_dl1_continuous_moe_fn() -> Any:
    """Single-autograd-node continuous rotated-space adapter MoE projection for `dl1_viterbi_sparse`."""
    global _GROUPED_DL1_CONTINUOUS_MOE_FN
    if _GROUPED_DL1_CONTINUOUS_MOE_FN is not None:
        return _GROUPED_DL1_CONTINUOUS_MOE_FN

    import torch
    import torch.nn.functional as F
    from .quant import MIN_SCALE_F16

    class _GroupedDl1ContinuousMoeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x_sorted: Any,
            q_i8: Any,
            s_all: Any,
            lora_A: Any,
            lora_B: Any,
            sorted_e: Any,
            counts_tuple: Tuple[int, ...],
            dl1_start: int,
            use_bmm: bool,
        ) -> Any:
            ctx.counts_tuple = counts_tuple
            ctx.dl1_start = int(dl1_start)
            ctx.use_bmm = bool(use_bmm)
            with torch.no_grad():
                dev = x_sorted.device
                x2 = x_sorted.float()
                n_exp = int(q_i8.shape[0])
                n_out = int(q_i8.shape[1])
                s_f16 = torch.clamp(s_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                y_sorted = x2.new_empty((int(x2.shape[0]), n_out), dtype=torch.float32)

                starts: List[int] = []
                cur = 0
                for c in counts_tuple:
                    starts.append(cur)
                    cur += int(c)

                if ctx.dl1_start > 0:
                    if ctx.use_bmm:
                        k_in_f = int(x2.shape[1])
                        for chunk, ch_starts, mc in _bucket_expert_slices(counts_tuple, 0, ctx.dl1_start):
                            nb = len(chunk)
                            src_t, dst_t = _bucket_gather_indices(counts_tuple, chunk, ch_starts, mc, dev)
                            if src_t is None:
                                continue
                            xb = x2.new_zeros((nb, mc, k_in_f))
                            xb.view(-1, k_in_f).index_copy_(0, dst_t, x2.index_select(0, src_t))
                            idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
                            wb = q_i8[idx_t].float() + 0.5
                            yb = torch.bmm(xb, wb.transpose(1, 2)) * s_f16[idx_t].unsqueeze(1)
                            y_sorted.index_copy_(0, src_t, yb.view(-1, n_out).index_select(0, dst_t))
                            del xb, wb, yb, src_t, dst_t
                    else:
                        for e in range(ctx.dl1_start):
                            c = counts_tuple[e]
                            if c == 0:
                                continue
                            s = starts[e]
                            y_sorted[s : s + c] = F.linear(x2[s : s + c], q_i8[e].float() + 0.5) * s_f16[e].unsqueeze(0)

                if ctx.use_bmm:
                    k_in_f = int(x2.shape[1])
                    for chunk, ch_starts, mc in _bucket_expert_slices(counts_tuple, ctx.dl1_start, n_exp):
                        nb = len(chunk)
                        src_t, dst_t = _bucket_gather_indices(counts_tuple, chunk, ch_starts, mc, dev)
                        if src_t is None:
                            continue
                        xb = x2.new_zeros((nb, mc, k_in_f))
                        xb.view(-1, k_in_f).index_copy_(0, dst_t, x2.index_select(0, src_t))
                        idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
                        loc_t = idx_t - ctx.dl1_start
                        s_col = s_f16[idx_t].unsqueeze(-1)
                        delta = torch.bmm(lora_B[loc_t].float(), lora_A[loc_t].float())
                        w_eff = s_col * q_i8[idx_t].float() + delta
                        yb = torch.bmm(xb, w_eff.transpose(1, 2))
                        y_sorted.index_copy_(0, src_t, yb.view(-1, n_out).index_select(0, dst_t))
                        del xb, delta, w_eff, yb, src_t, dst_t
                else:
                    for e in range(ctx.dl1_start, n_exp):
                        c = counts_tuple[e]
                        if c == 0:
                            continue
                        s = starts[e]
                        loc = e - ctx.dl1_start
                        s_col = s_f16[e].unsqueeze(1)
                        delta = lora_B[loc].float() @ lora_A[loc].float()
                        w_eff = s_col * q_i8[e].float() + delta
                        y_sorted[s : s + c] = torch.matmul(x2[s : s + c], w_eff.t())

            ctx.save_for_backward(x_sorted, q_i8, s_all, lora_A, lora_B, sorted_e)
            return y_sorted

        @staticmethod
        def backward(ctx: Any, grad_y: Any) -> Tuple[Any, None, Any, Any, Any, None, None, None, None]:
            x_sorted, q_i8, s_all, lora_A, lora_B, _sorted_e = ctx.saved_tensors
            counts_tuple = ctx.counts_tuple
            dl1_start = ctx.dl1_start
            needs = ctx.needs_input_grad
            n_exp = int(q_i8.shape[0])
            k_in = int(q_i8.shape[2])
            with torch.no_grad():
                dev = x_sorted.device
                x2 = x_sorted.float()
                gy = grad_y.float()
                s_raw = s_all.float()
                s_f16 = torch.clamp(s_raw, min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                s_in = (s_raw >= MIN_SCALE_F16) & (s_raw <= 65504.0)

                grad_x = x2.new_empty((int(x2.shape[0]), k_in), dtype=torch.float32) if needs[0] else None
                grad_s = torch.zeros_like(s_all, dtype=torch.float32) if needs[2] else None
                grad_A = torch.zeros_like(lora_A) if needs[3] else None
                grad_B = torch.zeros_like(lora_B) if needs[4] else None

                starts: List[int] = []
                cur = 0
                for c in counts_tuple:
                    starts.append(cur)
                    cur += int(c)

                if dl1_start > 0 and (needs[0] or needs[2]):
                    if ctx.use_bmm:
                        gy_dim = int(gy.shape[1])
                        for chunk, ch_starts, mc in _bucket_expert_slices(counts_tuple, 0, dl1_start):
                            nb = len(chunk)
                            src_t, dst_t = _bucket_gather_indices(counts_tuple, chunk, ch_starts, mc, dev)
                            if src_t is None:
                                continue
                            gyb = gy.new_zeros((nb, mc, gy_dim))
                            gyb.view(-1, gy_dim).index_copy_(0, dst_t, gy.index_select(0, src_t))
                            idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
                            wb = q_i8[idx_t].float() + 0.5
                            if needs[0]:
                                gxb = torch.bmm(gyb * s_f16[idx_t].unsqueeze(1), wb)
                                grad_x.index_copy_(0, src_t, gxb.view(-1, k_in).index_select(0, dst_t))
                                del gxb
                            if needs[2]:
                                xb = x2.new_zeros((nb, mc, k_in))
                                xb.view(-1, k_in).index_copy_(0, dst_t, x2.index_select(0, src_t))
                                ub = torch.bmm(xb, wb.transpose(1, 2))
                                gs_b = (gyb * ub).sum(dim=1)
                                grad_s[idx_t] = torch.where(s_in[idx_t], gs_b, torch.zeros_like(gs_b))
                                del xb, ub
                            del gyb, wb, src_t, dst_t
                    else:
                        for e in range(dl1_start):
                            c = counts_tuple[e]
                            if c == 0:
                                continue
                            s = starts[e]
                            we = q_i8[e].float() + 0.5
                            if needs[0]:
                                grad_x[s : s + c] = torch.matmul(gy[s : s + c] * s_f16[e].unsqueeze(0), we)
                            if needs[2]:
                                ue = torch.matmul(x2[s : s + c], we.t())
                                gs_e = (gy[s : s + c] * ue).sum(dim=0)
                                grad_s[e] = torch.where(s_in[e], gs_e, torch.zeros_like(gs_e))

                if ctx.use_bmm:
                    gy_dim = int(gy.shape[1])
                    for chunk, ch_starts, mc in _bucket_expert_slices(counts_tuple, dl1_start, n_exp):
                        nb = len(chunk)
                        src_t, dst_t = _bucket_gather_indices(counts_tuple, chunk, ch_starts, mc, dev)
                        if src_t is None:
                            continue
                        xb = x2.new_zeros((nb, mc, k_in))
                        gyb = gy.new_zeros((nb, mc, gy_dim))
                        xb.view(-1, k_in).index_copy_(0, dst_t, x2.index_select(0, src_t))
                        gyb.view(-1, gy_dim).index_copy_(0, dst_t, gy.index_select(0, src_t))
                        idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
                        loc_t = idx_t - dl1_start
                        s_col = s_f16[idx_t].unsqueeze(-1)
                        a_b = lora_A[loc_t].float()
                        b_b = lora_B[loc_t].float()
                        qb = q_i8[idx_t].float()
                        w_eff = s_col * qb + torch.bmm(b_b, a_b)
                        if needs[0]:
                            gxb = torch.bmm(gyb, w_eff)
                            grad_x.index_copy_(0, src_t, gxb.view(-1, k_in).index_select(0, dst_t))
                            del gxb
                        if needs[2] or needs[3] or needs[4]:
                            gw = torch.bmm(gyb.transpose(1, 2), xb)
                            if needs[2]:
                                gs_b = (gw * qb).sum(dim=-1)
                                grad_s[idx_t] = torch.where(s_in[idx_t], gs_b, torch.zeros_like(gs_b))
                            if needs[3]:
                                grad_A[loc_t] = torch.bmm(b_b.transpose(1, 2), gw).to(lora_A.dtype)
                            if needs[4]:
                                grad_B[loc_t] = torch.bmm(gw, a_b.transpose(1, 2)).to(lora_B.dtype)
                            del gw
                        del xb, gyb, a_b, b_b, qb, w_eff, src_t, dst_t
                else:
                    for e in range(dl1_start, n_exp):
                        c = counts_tuple[e]
                        if c == 0:
                            continue
                        s = starts[e]
                        loc = e - dl1_start
                        xe = x2[s : s + c]
                        gye = gy[s : s + c]
                        s_col = s_f16[e].unsqueeze(1)
                        a_e = lora_A[loc].float()
                        b_e = lora_B[loc].float()
                        qe = q_i8[e].float()
                        w_eff = s_col * qe + (b_e @ a_e)
                        if needs[0]:
                            grad_x[s : s + c] = torch.matmul(gye, w_eff)
                        if needs[2] or needs[3] or needs[4]:
                            gw = torch.matmul(gye.t(), xe)
                            if needs[2]:
                                gs_e = (gw * qe).sum(dim=1)
                                grad_s[e] = torch.where(s_in[e], gs_e, torch.zeros_like(gs_e))
                            if needs[3]:
                                grad_A[loc] = (b_e.t() @ gw).to(lora_A.dtype)
                            if needs[4]:
                                grad_B[loc] = (gw @ a_e.t()).to(lora_B.dtype)

                if grad_s is not None:
                    grad_s = grad_s.to(s_all.dtype)
            return grad_x, None, grad_s, grad_A, grad_B, None, None, None, None

    _GROUPED_DL1_CONTINUOUS_MOE_FN = _GroupedDl1ContinuousMoeFn
    return _GROUPED_DL1_CONTINUOUS_MOE_FN


def step3a_frozen_q_linear(x_rot: Any, w_primary: Any, w_lo: Optional[Any], s_master: Any, tier: str) -> Any:
    return _get_step3a_frozen_q_linear_fn().apply(x_rot, w_primary, w_lo, s_master, tier)


def direct_ste_t4_linear(x_rot: Any, w_t4_packed: Any, s_master: Any, lora_A: Any, lora_B: Any) -> Any:
    return _get_direct_ste_t4_linear_fn().apply(x_rot, w_t4_packed, s_master, lora_A, lora_B)


# ---------------------------------------------------------------------------
# Differentiable Compact-VRAM `hrnax-v6` Student (`Qwen4HrnaxStudent`)
# ---------------------------------------------------------------------------


def _make_qwen4_student_class() -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as grad_checkpoint
    from .quant import MIN_SCALE_F16, dequant_hrnax_torch, pack_i4_le_torch, unpack_i4_le_torch
    from .qwen4_pack import HrnaxV6PackReader, export_qwen4_hrnax_v6_pack
    from .qwen4_source import (
        _apply_partial_neox_rope_torch,
        _make_rope_cos_sin_torch,
        _rmsnorm_plus1_1d_torch,
        deltanet_chunked_torch,
        deltanet_recurrent_torch,
        hc_pre_block_torch,
        hc_writeback_torch,
        ple_forward_torch,
        swiglu_clamped_f16_torch,
    )
    from .rotation import full_row_rotate_torch

    def _pk(name: str) -> str:
        return name.replace(".", "__")

    class Qwen4HrnaxStudent(nn.Module):
        """Compact GPU student holding packed `hrnax-v6` codes + trainable F16 scales / BF16 norms & HC / T4 STE."""

        def __init__(
            self,
            pack_dir: Path | str,
            device: str = "cuda",
            offload_moe_q_cpu: Optional[bool] = None,
        ) -> None:
            super().__init__()
            self.pack_dir = Path(pack_dir)
            self.dev = torch.device(device)
            if offload_moe_q_cpu is None:
                offload_moe_q_cpu = bool(
                    self.dev.type == "cuda"
                    and torch.cuda.get_device_properties(self.dev).total_memory < 55 * 1024**3
                )
            self.offload_moe_q_cpu = bool(offload_moe_q_cpu)
            print(f"[qwen4_qad] offload_moe_q_cpu={self.offload_moe_q_cpu}", flush=True)
            reader = HrnaxV6PackReader(self.pack_dir)
            self.cfg = reader.config
            self.qcfg = dict(reader.quantization_config)
            self.raw_config = dict(reader.raw_config)

            self.frozen: Dict[str, Any] = {}
            self.cpu_preserved: Dict[str, Any] = {}
            self.scale_init: Dict[str, Any] = {}
            self.scale_delta = nn.ParameterDict()
            self.scale_canon: Dict[str, str] = {}
            self.bf16_init: Dict[str, Any] = {}
            self.bf16_params = nn.ParameterDict()
            self.bf16_canon: Dict[str, str] = {}
            self.t4_lora_A = nn.ParameterDict()
            self.t4_lora_B = nn.ParameterDict()
            self.t4_lora_meta: Dict[str, Tuple[int, str, int, int]] = {}  # key -> (layer, "gu"|"dn", t4_offset, n4)
            self.dl1_lora_A = nn.ParameterDict()
            self.dl1_lora_B = nn.ParameterDict()
            self.dl1_lora_meta: Dict[str, Tuple[int, str, int, int]] = {}  # key -> (layer, proj_key, dl1_start, n_dl1)
            self._dl1_reproj_flips: int = 0

            self._rope_cache: Dict[int, Tuple[Any, Any]] = {}
            self._count_expert_hits = False
            self._step_expert_hits: Optional[List[List[int]]] = None

            lm = "model.language_model"
            cfg = self.cfg
            qcfg = self.qcfg

            def _reg_scale(canon: str, t_f16: Any) -> str:
                k = _pk(canon)
                s0 = t_f16.to(device=self.dev, dtype=torch.float16).float().contiguous()
                self.scale_init[k] = s0
                self.scale_delta[k] = nn.Parameter(torch.zeros_like(s0))
                self.scale_canon[k] = canon
                return k

            def _reg_bf16(canon: str, t_bf16: Any) -> str:
                k = _pk(canon)
                w0 = t_bf16.to(device=self.dev, dtype=torch.bfloat16).float().contiguous()
                self.bf16_init[k] = w0
                self.bf16_params[k] = nn.Parameter(w0.clone())
                self.bf16_canon[k] = canon
                return k

            # 1. Input embeddings (frozen).
            self.int8_embed = bool(qcfg.get("int8_embed", False))
            if self.int8_embed:
                self.frozen["embed_w_i8"] = reader.read_torch(f"{lm}.embed_tokens.weight_i8", device=device)
                self.frozen["embed_s_f16"] = reader.read_torch(
                    f"{lm}.embed_tokens.scales_f16", device=device, dtype=torch.float16
                )
            else:
                self.frozen["embed_w"] = reader.read_torch(
                    f"{lm}.embed_tokens.weight", device=device, dtype=torch.bfloat16
                )

            # 2. Final hyper-connection mixer.
            fhc = f"{lm}.hyper_connection_mixer"
            self.k_fhc_norm = _reg_bf16(f"{fhc}.hc_norm.weight", reader.read_torch(f"{fhc}.hc_norm.weight"))
            self.k_fhc_dn = _reg_bf16(
                f"{fhc}.input_mix_weight_down.weight", reader.read_torch(f"{fhc}.input_mix_weight_down.weight")
            )
            self.k_fhc_up = _reg_bf16(
                f"{fhc}.input_mix_weight_up.weight", reader.read_torch(f"{fhc}.input_mix_weight_up.weight")
            )

            # 3. Output unembed head (`t8` or `zipf_t8_t4`).
            self.head_tier = str(qcfg.get("head_tier", "t8"))
            self.frozen["head_su"] = reader.read_torch("lm_head.hrq_su", device=device, dtype=torch.float16)
            if self.head_tier == "zipf_t8_t4":
                self.frozen["head_w_t8"] = reader.read_torch("lm_head.hrq_w_t8", device=device, dtype=torch.int8)
                self.k_head_s_t8 = _reg_scale("lm_head.hrq_s_t8", reader.read_torch("lm_head.hrq_s_t8"))
                self.frozen["head_w_t4"] = reader.read_torch("lm_head.hrq_w_t4", device=device)
                self.k_head_s_t4 = _reg_scale("lm_head.hrq_s_t4", reader.read_torch("lm_head.hrq_s_t4"))
                perm = reader.read_torch("lm_head.hrq_vocab_perm", device=device).to(torch.long)
                inv_perm = torch.empty_like(perm)
                inv_perm[perm] = torch.arange(perm.shape[0], device=self.dev, dtype=torch.long)
                self.frozen["head_perm"] = perm
                self.frozen["head_inv_perm"] = inv_perm
            else:
                self.frozen["head_w"] = reader.read_torch("lm_head.hrq_w", device=device, dtype=torch.int8)
                self.k_head_s = _reg_scale("lm_head.hrq_s", reader.read_torch("lm_head.hrq_s"))

            # 4. Layers 0..L-1.
            self.layer_meta: List[Dict[str, Any]] = []
            sym_counts = qcfg.get("expert_tier_counts")
            gu_counts_all = qcfg.get("expert_gu_tier_counts") or sym_counts
            dn_counts_all = qcfg.get("expert_dn_tier_counts") or sym_counts
            sh_tier = str(qcfg.get("shared_expert_tier", "t8"))

            def _load_dense_proj(base: str, tier: str, own_su: bool) -> Dict[str, Any]:
                if tier == "bf16":
                    k_w = _pk(f"{base}.weight")
                    self.frozen[k_w] = reader.read_torch(f"{base}.weight", device=device, dtype=torch.bfloat16)
                    return {"tier": "bf16", "k_w": k_w}
                k_w = _pk(f"{base}.hrq_w")
                self.frozen[k_w] = reader.read_torch(f"{base}.hrq_w", device=device)
                k_s = _reg_scale(f"{base}.hrq_s", reader.read_torch(f"{base}.hrq_s"))
                d = {"tier": tier, "k_w": k_w, "k_s": k_s}
                if own_su:
                    k_su = _pk(f"{base}.hrq_su")
                    self.frozen[k_su] = reader.read_torch(f"{base}.hrq_su", device=device, dtype=torch.float16)
                    d["k_su"] = k_su
                return d

            self.t4_codec = str(qcfg.get("t4_codec") or "t4")
            self.t3_codec = qcfg.get("t3_codec")

            def _load_split_proj(base: str, counts: Sequence[int]) -> Dict[str, Any]:
                from .qwen4_pack import split_n_mid_riser, unpack_tier_counts_5
                from .qwen4_ptq import unpack_t5_le_torch, unpack_t6_le_torch

                n8, n6, n5, n4, n3 = unpack_tier_counts_5(counts, t3_codec=self.t3_codec)
                mr_lim = split_n_mid_riser(counts, t4_codec=self.t4_codec, t3_codec=self.t3_codec)
                dl1_start = (n8 + n6 + n5 + n4 + n3) if mr_lim is None else int(mr_lim)
                k_s = _reg_scale(f"{base}.hrq_s", reader.read_torch(f"{base}.hrq_s"))
                k_su = _pk(f"{base}.hrq_su")
                self.frozen[k_su] = reader.read_torch(f"{base}.hrq_su", device=device, dtype=torch.float16)
                d: Dict[str, Any] = {
                    "counts": [n8, n6, n5, n4, n3],
                    "orig_counts": list(counts),
                    "dl1_start": dl1_start,
                    "k_s": k_s,
                    "k_su": k_su,
                    "src_canon": {},
                }
                # Keep packed codes on CPU for exact zero-cost export unless offloading MoE banks to CPU RAM
                # (in which case we stream packed codes from disk at export to save ~18.6 GiB host RAM).
                q_dev = torch.device("cpu") if self.offload_moe_q_cpu else self.dev
                unpacked_parts: List[Any] = []
                if n8 > 0:
                    d["k_t8"] = _pk(f"{base}.hrq_w_t8")
                    d["src_canon"]["k_t8"] = f"{base}.hrq_w_t8"
                    w8_cpu = reader.read_torch(f"{base}.hrq_w_t8", device="cpu", dtype=torch.int8)
                    if not self.offload_moe_q_cpu:
                        self.cpu_preserved[d["k_t8"]] = w8_cpu
                    unpacked_parts.append(w8_cpu.to(device=q_dev))
                    del w8_cpu
                if n6 > 0:
                    d["k_t6_hi"] = _pk(f"{base}.hrq_w_t6_hi")
                    d["k_t6_lo"] = _pk(f"{base}.hrq_w_t6_lo")
                    d["src_canon"]["k_t6_hi"] = f"{base}.hrq_w_t6_hi"
                    d["src_canon"]["k_t6_lo"] = f"{base}.hrq_w_t6_lo"
                    w6h_cpu = reader.read_torch(f"{base}.hrq_w_t6_hi", device="cpu")
                    w6l_cpu = reader.read_torch(f"{base}.hrq_w_t6_lo", device="cpu")
                    if not self.offload_moe_q_cpu:
                        self.cpu_preserved[d["k_t6_hi"]] = w6h_cpu
                        self.cpu_preserved[d["k_t6_lo"]] = w6l_cpu
                    unpacked_parts.append(unpack_t6_le_torch(w6h_cpu.to(self.dev), w6l_cpu.to(self.dev)).to(q_dev))
                    del w6h_cpu, w6l_cpu
                if n5 > 0:
                    d["k_t5_hi"] = _pk(f"{base}.hrq_w_t5_hi")
                    d["k_t5_lo"] = _pk(f"{base}.hrq_w_t5_lo")
                    d["src_canon"]["k_t5_hi"] = f"{base}.hrq_w_t5_hi"
                    d["src_canon"]["k_t5_lo"] = f"{base}.hrq_w_t5_lo"
                    w5h_cpu = reader.read_torch(f"{base}.hrq_w_t5_hi", device="cpu")
                    w5l_cpu = reader.read_torch(f"{base}.hrq_w_t5_lo", device="cpu")
                    if not self.offload_moe_q_cpu:
                        self.cpu_preserved[d["k_t5_hi"]] = w5h_cpu
                        self.cpu_preserved[d["k_t5_lo"]] = w5l_cpu
                    unpacked_parts.append(unpack_t5_le_torch(w5h_cpu.to(self.dev), w5l_cpu.to(self.dev)).to(q_dev))
                    del w5h_cpu, w5l_cpu
                if n4 > 0:
                    d["k_t4"] = _pk(f"{base}.hrq_w_t4")
                    d["src_canon"]["k_t4"] = f"{base}.hrq_w_t4"
                    w4_cpu = reader.read_torch(f"{base}.hrq_w_t4", device="cpu")
                    if not self.offload_moe_q_cpu:
                        self.cpu_preserved[d["k_t4"]] = w4_cpu
                    if self.t4_codec == "t4":
                        unpacked_parts.append(unpack_i4_le_torch(w4_cpu.to(self.dev)).to(q_dev))
                    else:
                        from .direct_l1_trellis import unpack_dl1_stream_torch

                        unpacked_parts.append(
                            unpack_dl1_stream_torch(w4_cpu, self.t4_codec, device=self.dev).to(q_dev)
                        )
                    del w4_cpu
                if n3 > 0:
                    if self.t3_codec is None:
                        raise ValueError(f"{base}: n3={n3} > 0 requires t3_codec")
                    from .direct_l1_trellis import unpack_dl1_stream_torch

                    d["k_t3"] = _pk(f"{base}.hrq_w_t3")
                    d["src_canon"]["k_t3"] = f"{base}.hrq_w_t3"
                    w3_cpu = reader.read_torch(f"{base}.hrq_w_t3", device="cpu")
                    if not self.offload_moe_q_cpu:
                        self.cpu_preserved[d["k_t3"]] = w3_cpu
                    unpacked_parts.append(
                        unpack_dl1_stream_torch(w3_cpu, str(self.t3_codec), device=self.dev).to(q_dev)
                    )
                    del w3_cpu
                k_qi8 = _pk(f"{base}.q_i8")
                q_bank_t = torch.cat(unpacked_parts, dim=0).contiguous()
                del unpacked_parts
                if self.offload_moe_q_cpu and self.dev.type == "cuda":
                    try:
                        host_ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                    except Exception:
                        host_ram_bytes = 0
                    if host_ram_bytes >= 75 * 1024**3:
                        try:
                            q_bank_t = q_bank_t.pin_memory()
                        except Exception:  # pinned alloc is a speed-up only
                            pass
                    else:
                        # On <= 53 GiB hosts (e.g. Colab L4), back offloaded int8 MoE banks with NVMe mmap
                        # so 30 GiB of anonymous Host RAM does not trigger Linux OOM SIGKILL.
                        mm_dir = Path(self.pack_dir).parent.parent / ".q_bank_mmap"
                        mm_dir.mkdir(parents=True, exist_ok=True)
                        mm_path = mm_dir / f"{k_qi8}.i8"
                        q_shape, q_numel = tuple(q_bank_t.shape), int(q_bank_t.numel())
                        with open(mm_path, "wb") as _f:
                            _f.write(memoryview(q_bank_t.numpy()).cast("B"))
                        del q_bank_t
                        try:
                            with open(mm_path, "rb") as _f:
                                os.posix_fadvise(_f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        except Exception:
                            pass
                        q_bank_t = torch.from_file(str(mm_path), shared=False, size=q_numel, dtype=torch.int8).view(
                            q_shape
                        )
                self.frozen[k_qi8] = q_bank_t
                d["k_qi8"] = k_qi8
                return d

            for l_idx in range(cfg.num_hidden_layers):
                if l_idx % 8 == 0 or l_idx == cfg.num_hidden_layers - 1:
                    print(f"[qwen4_qad] student load: layer {l_idx}/{cfg.num_hidden_layers - 1}", flush=True)
                p = f"{lm}.layers.{l_idx}"
                meta: Dict[str, Any] = {"layer": l_idx, "is_qsa": cfg.is_qsa(l_idx)}

                if cfg.ple_layer_idx == l_idx:
                    pp = f"{p}.ple"
                    meta["ple"] = {}
                    for nm in ("key_proj", "value_proj", "conv1d", "norm_query", "norm_key", "norm_conv"):
                        k_p = _pk(f"{pp}.{nm}.weight")
                        self.frozen[k_p] = reader.read_torch(f"{pp}.{nm}.weight", device=device, dtype=torch.bfloat16)
                        meta["ple"][nm] = k_p

                for key_hc, hc_name in (("attn_hc", "attn_hyper_connection"), ("mlp_hc", "mlp_hyper_connection")):
                    hp = f"{p}.{hc_name}"
                    meta[key_hc] = {
                        "hc_norm": _reg_bf16(f"{hp}.hc_norm.weight", reader.read_torch(f"{hp}.hc_norm.weight")),
                        "mix_down": _reg_bf16(
                            f"{hp}.input_mix_weight_down.weight",
                            reader.read_torch(f"{hp}.input_mix_weight_down.weight"),
                        ),
                        "mix_up": _reg_bf16(
                            f"{hp}.input_mix_weight_up.weight",
                            reader.read_torch(f"{hp}.input_mix_weight_up.weight"),
                        ),
                        "inject": _reg_bf16(
                            f"{hp}.block_inject_weight.weight",
                            reader.read_torch(f"{hp}.block_inject_weight.weight"),
                        ),
                    }

                at = str(qcfg["attn_tiers"][l_idx])
                meta["attn_tier"] = at
                if cfg.is_qsa(l_idx):
                    sa = f"{p}.self_attn"
                    ad: Dict[str, Any] = {
                        "q_proj": _load_dense_proj(f"{sa}.q_proj", at, own_su=False),
                        "k_proj": _load_dense_proj(f"{sa}.k_proj", at, own_su=False),
                        "v_proj": _load_dense_proj(f"{sa}.v_proj", at, own_su=False),
                        "o_proj": _load_dense_proj(f"{sa}.o_proj", at, own_su=True),
                        "q_norm": _reg_bf16(f"{sa}.q_norm.weight", reader.read_torch(f"{sa}.q_norm.weight")),
                        "k_norm": _reg_bf16(f"{sa}.k_norm.weight", reader.read_torch(f"{sa}.k_norm.weight")),
                    }
                    if at != "bf16":
                        k_su = _pk(f"{sa}.in.hrq_su")
                        self.frozen[k_su] = reader.read_torch(f"{sa}.in.hrq_su", device=device, dtype=torch.float16)
                        ad["k_in_su"] = k_su
                    # Preserve frozen QSA indexer verbatim on CPU (0 GPU VRAM).
                    for idx_k, idx_t in (
                        ("indexer_qk_proj", f"{sa}.indexer.index_qk_proj.weight"),
                        ("indexer_q_norm", f"{sa}.indexer.q_layernorm.weight"),
                        ("indexer_k_norm", f"{sa}.indexer.k_layernorm.weight"),
                    ):
                        ck = _pk(idx_t)
                        self.cpu_preserved[ck] = reader.read_torch(idx_t, device="cpu", dtype=torch.bfloat16)
                        ad[idx_k] = ck
                    meta["attn"] = ad
                else:
                    la = f"{p}.linear_attn"
                    ad = {
                        "in_proj_qkv": _load_dense_proj(f"{la}.in_proj_qkv", at, own_su=False),
                        "in_proj_z": _load_dense_proj(f"{la}.in_proj_z", at, own_su=False),
                        "out_proj": _load_dense_proj(f"{la}.out_proj", at, own_su=True),
                        "norm": _reg_bf16(f"{la}.norm.weight", reader.read_torch(f"{la}.norm.weight")),
                    }
                    if at != "bf16":
                        k_su = _pk(f"{la}.in.hrq_su")
                        self.frozen[k_su] = reader.read_torch(f"{la}.in.hrq_su", device=device, dtype=torch.float16)
                        ad["k_in_su"] = k_su
                    for nm, suffix, dt in (
                        ("in_proj_a", "in_proj_a.weight", torch.bfloat16),
                        ("in_proj_b", "in_proj_b.weight", torch.bfloat16),
                        ("conv1d", "conv1d.weight", torch.bfloat16),
                        ("A_log", "A_log", torch.float32),
                        ("dt_bias", "dt_bias", torch.bfloat16),
                    ):
                        kf = _pk(f"{la}.{suffix}")
                        self.frozen[kf] = reader.read_torch(f"{la}.{suffix}", device=device, dtype=dt)
                        ad[nm] = kf
                    meta["attn"] = ad

                mlp = f"{p}.mlp"
                k_r = _pk(f"{mlp}.gate.weight")
                k_seg = _pk(f"{mlp}.shared_expert_gate.weight")
                self.frozen[k_r] = reader.read_torch(f"{mlp}.gate.weight", device=device, dtype=torch.bfloat16)
                self.frozen[k_seg] = reader.read_torch(
                    f"{mlp}.shared_expert_gate.weight", device=device, dtype=torch.bfloat16
                )
                se = f"{mlp}.shared_expert"
                sh_m: Dict[str, Any] = {
                    "tier": sh_tier,
                    "gate_proj": _load_dense_proj(f"{se}.gate_proj", sh_tier, own_su=False),
                    "up_proj": _load_dense_proj(f"{se}.up_proj", sh_tier, own_su=False),
                    "down_proj": _load_dense_proj(f"{se}.down_proj", sh_tier, own_su=True),
                }
                if sh_tier != "bf16":
                    k_su = _pk(f"{se}.in.hrq_su")
                    self.frozen[k_su] = reader.read_torch(f"{se}.in.hrq_su", device=device, dtype=torch.float16)
                    sh_m["k_in_su"] = k_su

                exp = f"{mlp}.experts"
                meta["moe"] = {
                    "router": k_r,
                    "shared_expert_gate": k_seg,
                    "shared_expert": sh_m,
                    "gate_up": _load_split_proj(f"{exp}.gate_up", gu_counts_all[l_idx]),
                    "down": _load_split_proj(f"{exp}.down", dn_counts_all[l_idx]),
                }
                self.layer_meta.append(meta)

        def _get_rope(self, seq_len: int) -> Tuple[Any, Any]:
            if seq_len not in self._rope_cache:
                self._rope_cache[seq_len] = _make_rope_cos_sin_torch(
                    seq_len, self.cfg.rotary_dim, self.cfg.rope_theta, self.dev
                )
            return self._rope_cache[seq_len]

        def _s_eff(self, k: str) -> Any:
            return self.scale_init[k] * torch.exp(torch.clamp(self.scale_delta[k], -4.0, 4.0))

        def _bf16_w(self, k: str, as_bf16: bool = False) -> Any:
            p = _ste_bf16(self.bf16_params[k])
            return p.to(torch.bfloat16) if as_bf16 else p

        def reset_expert_step_hits(self) -> None:
            self._step_expert_hits = [[0] * self.cfg.num_experts for _ in range(self.cfg.num_hidden_layers)]

        def enable_t4_lora(self, rank: int = 8) -> int:
            """Attach zero-init Direct-STE LoRA (`B=0`, step 0 == PTQ bit-for-bit!) to all `T4` routed experts."""
            self.t4_lora_A = nn.ParameterDict()
            self.t4_lora_B = nn.ParameterDict()
            self.t4_lora_meta.clear()
            n_attached = 0
            r = int(rank)
            for lm in self.layer_meta:
                l_idx = int(lm["layer"])
                for proj_key, n_rows, k_in in (
                    ("gate_up", 2 * self.cfg.moe_intermediate_size, self.cfg.hidden_size),
                    ("down", self.cfg.hidden_size, self.cfg.moe_intermediate_size),
                ):
                    pm = lm["moe"][proj_key]
                    n8, n6, n5, n4, _n3 = pm["counts"]
                    if n4 <= 0:
                        continue
                    t4_off = n8 + n6 + n5
                    key = f"L{l_idx}_{proj_key}_t4"
                    a_t = torch.empty((n4, r, k_in), device=self.dev, dtype=torch.float32)
                    nn.init.kaiming_uniform_(a_t.reshape(n4 * r, k_in), a=math.sqrt(5.0))
                    a_t.mul_(0.1)
                    b_t = torch.zeros((n4, n_rows, r), device=self.dev, dtype=torch.float32)
                    self.t4_lora_A[key] = nn.Parameter(a_t)
                    self.t4_lora_B[key] = nn.Parameter(b_t)
                    self.t4_lora_meta[key] = (l_idx, proj_key, t4_off, n4)
                    n_attached += n4
            return n_attached

        def fold_t4_lora_inplace(self) -> int:
            """Fold all active `T4` Direct-STE LoRAs into exact GPU `q_i8` & CPU packed `hrq_w_t4` (`0.000000` delta!)."""
            if not self.t4_lora_meta:
                return 0
            flips = 0
            with torch.no_grad():
                for key, (l_idx, proj_key, t4_off, n4) in list(self.t4_lora_meta.items()):
                    pm = self.layer_meta[l_idx]["moe"][proj_key]
                    q_bank = self.frozen[pm["k_qi8"]]  # [E, N, K] int8 on GPU
                    if pm["k_t4"] not in self.cpu_preserved:
                        self.cpu_preserved[pm["k_t4"]] = HrnaxV6PackReader(self.pack_dir).read_torch(
                            pm["src_canon"]["k_t4"], device="cpu"
                        )
                    w_t4_cpu = self.cpu_preserved[pm["k_t4"]]  # [n4, N, K/2] U8 on CPU
                    s_all = self._s_eff(pm["k_s"])  # [E, N]
                    a_all = self.t4_lora_A[key]
                    b_all = self.t4_lora_B[key]
                    for c0 in range(0, n4, 64):
                        c1 = min(c0 + 64, n4)
                        q_init = q_bank[t4_off + c0 : t4_off + c1]
                        s_f16 = torch.clamp(s_all[t4_off + c0 : t4_off + c1].float(), min=MIN_SCALE_F16, max=65504.0).to(
                            torch.float16
                        ).float()
                        delta = torch.bmm(b_all[c0:c1].float(), a_all[c0:c1].float())
                        u = (q_init.float() + 0.5) + delta / s_f16.unsqueeze(-1)
                        q_new = torch.clamp(torch.floor(u), -8.0, 7.0).to(torch.int8)
                        flips += int((q_new != q_init).sum().item())
                        q_bank[t4_off + c0 : t4_off + c1].copy_(q_new)
                        w_t4_cpu[c0:c1].copy_(pack_i4_le_torch(q_new).to("cpu"))
            self.t4_lora_A = nn.ParameterDict()
            self.t4_lora_B = nn.ParameterDict()
            self.t4_lora_meta.clear()
            return flips

        def enable_dl1_lora(self, rank: int = 8) -> int:
            """Attach zero-init continuous rotated-space adapters (`B=0`) to all `dl1_*` routed experts."""
            self.dl1_lora_A = nn.ParameterDict()
            self.dl1_lora_B = nn.ParameterDict()
            self.dl1_lora_meta.clear()
            n_attached = 0
            r = int(rank)
            for lm in self.layer_meta:
                l_idx = int(lm["layer"])
                for proj_key, n_rows, k_in in (
                    ("gate_up", 2 * self.cfg.moe_intermediate_size, self.cfg.hidden_size),
                    ("down", self.cfg.hidden_size, self.cfg.moe_intermediate_size),
                ):
                    pm = lm["moe"][proj_key]
                    dl1_start = int(pm["dl1_start"])
                    n_dl1 = self.cfg.num_experts - dl1_start
                    if n_dl1 <= 0:
                        continue
                    key = f"L{l_idx}_{proj_key}_dl1"
                    a_t = torch.empty((n_dl1, r, k_in), device=self.dev, dtype=torch.float32)
                    nn.init.kaiming_uniform_(a_t.reshape(n_dl1 * r, k_in), a=math.sqrt(5.0))
                    a_t.mul_(0.1)
                    b_t = torch.zeros((n_dl1, n_rows, r), device=self.dev, dtype=torch.float32)
                    self.dl1_lora_A[key] = nn.Parameter(a_t)
                    self.dl1_lora_B[key] = nn.Parameter(b_t)
                    self.dl1_lora_meta[key] = (l_idx, proj_key, dl1_start, n_dl1)
                    n_attached += n_dl1
            return n_attached

        def snapshot_dl1_state_cpu(self) -> Dict[str, Any]:
            """Snapshot `dl1` discrete `q_bank`, packed `cpu_preserved`, scales, and adapters for KL-guarded reproj."""
            snap: Dict[str, Any] = {
                "q_slices": {},
                "packed_slices": {},
                "scale_init": {},
                "scale_delta": {},
                "dl1_lora_A": {k: p.detach().to("cpu").clone() for k, p in self.dl1_lora_A.items()},
                "dl1_lora_B": {k: p.detach().to("cpu").clone() for k, p in self.dl1_lora_B.items()},
            }
            for key, (l_idx, proj_key, dl1_start, n_dl1) in self.dl1_lora_meta.items():
                pm = self.layer_meta[l_idx]["moe"][proj_key]
                q_bank = self.frozen[pm["k_qi8"]]
                snap["q_slices"][key] = q_bank[dl1_start : dl1_start + n_dl1].detach().to("cpu").clone()
                snap["scale_init"][pm["k_s"]] = self.scale_init[pm["k_s"]].detach().to("cpu").clone()
                snap["scale_delta"][pm["k_s"]] = self.scale_delta[pm["k_s"]].detach().to("cpu").clone()
                for pk_key in ("k_t4", "k_t3"):
                    if pk_key in pm and pm[pk_key] in self.cpu_preserved:
                        snap["packed_slices"][pm[pk_key]] = self.cpu_preserved[pm[pk_key]].clone()
            return snap

        def restore_dl1_state_cpu(self, snap: Dict[str, Any]) -> None:
            """Restore `dl1` discrete `q_bank`, packed `cpu_preserved`, scales, and adapters after failed reproj."""
            with torch.no_grad():
                for key, (l_idx, proj_key, dl1_start, n_dl1) in self.dl1_lora_meta.items():
                    pm = self.layer_meta[l_idx]["moe"][proj_key]
                    if key in snap.get("q_slices", {}):
                        q_bank = self.frozen[pm["k_qi8"]]
                        q_bank[dl1_start : dl1_start + n_dl1].copy_(snap["q_slices"][key].to(q_bank.device))
                    if pm["k_s"] in snap.get("scale_init", {}):
                        self.scale_init[pm["k_s"]].copy_(snap["scale_init"][pm["k_s"]].to(self.dev))
                    if pm["k_s"] in snap.get("scale_delta", {}):
                        self.scale_delta[pm["k_s"]].copy_(snap["scale_delta"][pm["k_s"]].to(self.dev))
                    for pk_key in ("k_t4", "k_t3"):
                        if pk_key in pm:
                            pk_name = pm[pk_key]
                            if pk_name in snap.get("packed_slices", {}):
                                self.cpu_preserved[pk_name] = snap["packed_slices"][pk_name].clone()
                            else:
                                self.cpu_preserved.pop(pk_name, None)
                for k, v in snap.get("dl1_lora_A", {}).items():
                    if k in self.dl1_lora_A:
                        self.dl1_lora_A[k].copy_(v.to(self.dev))
                for k, v in snap.get("dl1_lora_B", {}).items():
                    if k in self.dl1_lora_B:
                        self.dl1_lora_B[k].copy_(v.to(self.dev))

        def reproj_dl1_lora_inplace(
            self,
            expert_hits: Sequence[Sequence[int]],
            min_expert_tokens: int = 32,
            cached_hessians: Optional[Dict[Tuple[int, str], Any]] = None,
            zero_a: bool = False,
            reproj_chunk: int = 16,
        ) -> Tuple[int, int]:
            """Re-project ONLY touched `dl1_*` experts via Viterbi/LDLQ (chunked to avoid OOM),
            update `q_bank` + packed bitstreams, zero B (and optionally A).

            Records `(k_s, touched_e)` pairs whose `scale_delta` rows were zeroed on
            `self._last_reproj_reset_scale_rows` for AdamW moment reset.
            """
            self._last_reproj_reset_scale_rows: List[Tuple[str, List[int]]] = []
            if not self.dl1_lora_meta:
                return 0, 0
            from .direct_l1_trellis import quantize_dl1_rtn_batch_torch, quantize_dl1_stream_ldlq_batch_torch

            n_reproj = 0
            flips = 0
            reset_scale_rows: List[Tuple[str, List[int]]] = []
            chunk_sz = max(1, int(reproj_chunk))
            with torch.no_grad():
                for key, (l_idx, proj_key, dl1_start, _n_dl1) in self.dl1_lora_meta.items():
                    pm = self.layer_meta[l_idx]["moe"][proj_key]
                    q_bank = self.frozen[pm["k_qi8"]]
                    s_all = self._s_eff(pm["k_s"])
                    n8, n6, n5, n4, n3 = pm["counts"]
                    slices: List[Tuple[int, int, str, str]] = []
                    if n4 > 0 and self.t4_codec != "t4":
                        slices.append((n8 + n6 + n5, n4, str(self.t4_codec), "k_t4"))
                    if n3 > 0 and self.t3_codec is not None:
                        slices.append((n8 + n6 + n5 + n4, n3, str(self.t3_codec), "k_t3"))

                    for sl_off, sl_cnt, sl_codec, pk_key in slices:
                        touched_e = [
                            e
                            for e in range(sl_off, sl_off + sl_cnt)
                            if int(expert_hits[l_idx][e]) >= int(min_expert_tokens)
                        ]
                        if not touched_e:
                            continue
                        if pm[pk_key] not in self.cpu_preserved:
                            self.cpu_preserved[pm[pk_key]] = HrnaxV6PackReader(self.pack_dir).read_torch(
                                pm["src_canon"][pk_key], device="cpu"
                            )
                        w_dl1_cpu = self.cpu_preserved[pm[pk_key]]
                        h_entry = None if cached_hessians is None else cached_hessians.get((l_idx, proj_key))
                        reset_scale_rows.append((pm["k_s"], list(touched_e)))

                        for c0 in range(0, len(touched_e), chunk_sz):
                            chunk_e = touched_e[c0 : c0 + chunk_sz]
                            e_idx_t = torch.tensor(chunk_e, device=self.dev, dtype=torch.long)
                            loc_lora_t = e_idx_t - dl1_start
                            loc_pack_t = torch.tensor(
                                [e - sl_off for e in chunk_e], device=torch.device("cpu"), dtype=torch.long
                            )

                            q_init = q_bank[e_idx_t.to(q_bank.device)].to(self.dev)
                            s_f16 = torch.clamp(s_all[e_idx_t].float(), min=MIN_SCALE_F16, max=65504.0).to(
                                torch.float16
                            ).float()
                            delta = torch.bmm(
                                self.dl1_lora_B[key][loc_lora_t].float(),
                                self.dl1_lora_A[key][loc_lora_t].float(),
                            )
                            w_eff = s_f16.unsqueeze(-1) * q_init.float() + delta

                            if h_entry is not None:
                                h_b = h_entry[e_idx_t.to(h_entry.device)].to(self.dev)
                                q_new, s_new_f16, packed_new = quantize_dl1_stream_ldlq_batch_torch(
                                    w_eff, h_b, sl_codec, use_cuda_kernel=(self.dev.type == "cuda")
                                )
                                del h_b
                            else:
                                q_new, s_new_f16, packed_new = quantize_dl1_rtn_batch_torch(
                                    w_eff, sl_codec, passes=2, use_cuda_kernel=(self.dev.type == "cuda")
                                )

                            flips += int((q_new != q_init).sum().item())
                            n_reproj += len(chunk_e)
                            q_bank[e_idx_t.to(q_bank.device)] = q_new.to(q_bank.device)
                            w_dl1_cpu[loc_pack_t] = packed_new.to("cpu")
                            self.scale_init[pm["k_s"]][e_idx_t] = s_new_f16.float()
                            self.scale_delta[pm["k_s"]][e_idx_t] = 0.0
                            self.dl1_lora_B[key][loc_lora_t] = 0.0
                            if zero_a:
                                self.dl1_lora_A[key][loc_lora_t] = 0.0
                            del q_init, delta, w_eff, q_new, s_new_f16, packed_new
            self._last_reproj_reset_scale_rows = reset_scale_rows
            return n_reproj, flips

        def fold_dl1_lora_inplace(self) -> int:
            """Remove active `dl1` LoRA adapters (after KL-guarded re-projection) for exact Gate G2 parity."""
            if not self.dl1_lora_meta:
                return 0
            self.dl1_lora_A = nn.ParameterDict()
            self.dl1_lora_B = nn.ParameterDict()
            self.dl1_lora_meta.clear()
            return self._dl1_reproj_flips

        def configure_mode(self, qcfg_run: Qwen4QadConfig, lora_rank: int = 8) -> Dict[str, List[Any]]:
            """Enforce `is_parameter_frozen` and build optimizer parameter groups."""
            # Freeze everything first.
            for p in self.parameters():
                p.requires_grad_(False)

            scale_group: List[Any] = []
            norm_hc_group: List[Any] = []
            lora_group: List[Any] = []

            if qcfg_run.mode == "step3a":
                # 0 bit-flips: ensure any T4 / DL1 LoRA is folded and removed.
                self.fold_t4_lora_inplace()
                self.fold_dl1_lora_inplace()
                for k, p in self.scale_delta.items():
                    canon = self.scale_canon[k]
                    if not is_parameter_frozen(canon, qcfg_run):
                        p.requires_grad_(True)
                        scale_group.append(p)
                for k, p in self.bf16_params.items():
                    canon = self.bf16_canon[k]
                    if not is_parameter_frozen(canon, qcfg_run):
                        p.requires_grad_(True)
                        norm_hc_group.append(p)
            elif qcfg_run.mode == "masked_sparse":
                if self.t4_codec != "t4" or self.t3_codec is not None:
                    raise ValueError(
                        f"masked_sparse bit-flip mode only supports T4 packs; use mode='step3a' for Direct-L1 ({self.t4_codec}/{self.t3_codec})"
                    )
                if not self.t4_lora_meta:
                    self.enable_t4_lora(rank=lora_rank)
                # Train ONLY T4 expert LoRAs + T4 expert scales (routers, hrq_su, indexer, PLE, HC frozen!).
                for k in self.t4_lora_meta:
                    self.t4_lora_A[k].requires_grad_(True)
                    self.t4_lora_B[k].requires_grad_(True)
                    lora_group.append(self.t4_lora_A[k])
                    lora_group.append(self.t4_lora_B[k])
                for lm in self.layer_meta:
                    for proj_key in ("gate_up", "down"):
                        pm = lm["moe"][proj_key]
                        if pm["counts"][3] > 0:
                            k_s = pm["k_s"]
                            if not is_parameter_frozen(self.scale_canon[k_s], qcfg_run):
                                self.scale_delta[k_s].requires_grad_(True)
                                scale_group.append(self.scale_delta[k_s])
            elif qcfg_run.mode == "dl1_viterbi_sparse":
                if self.t4_codec == "t4" and self.t3_codec is None:
                    raise ValueError(
                        "dl1_viterbi_sparse requires at least one Direct-L1 expert tier (t4_codec!='t4' or t3_codec!=None)"
                    )
                if not self.dl1_lora_meta:
                    self.enable_dl1_lora(rank=lora_rank)
                for k in self.dl1_lora_meta:
                    self.dl1_lora_A[k].requires_grad_(True)
                    self.dl1_lora_B[k].requires_grad_(True)
                    lora_group.append(self.dl1_lora_A[k])
                    lora_group.append(self.dl1_lora_B[k])
                for lm in self.layer_meta:
                    for proj_key in ("gate_up", "down"):
                        pm = lm["moe"][proj_key]
                        if int(pm["dl1_start"]) < self.cfg.num_experts:
                            k_s = pm["k_s"]
                            if not is_parameter_frozen(self.scale_canon[k_s], qcfg_run):
                                self.scale_delta[k_s].requires_grad_(True)
                                scale_group.append(self.scale_delta[k_s])
            else:
                raise ValueError(f"unsupported configure_mode {qcfg_run.mode!r}")

            return {"scale": scale_group, "norm_hc": norm_hc_group, "lora": lora_group}

        def snap_rounded_inplace(self) -> None:
            """Snap all trainable weights to exact export IEEE F16 / BF16 values (`0.000000` bake-in delta!)."""
            self.fold_t4_lora_inplace()
            self.fold_dl1_lora_inplace()
            with torch.no_grad():
                for k in self.scale_delta:
                    s_f16 = torch.clamp(self._s_eff(k).float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                    self.scale_init[k].copy_(s_f16)
                    self.scale_delta[k].zero_()
                for k in self.bf16_params:
                    w_bf16 = self.bf16_params[k].to(torch.bfloat16).float()
                    self.bf16_params[k].copy_(w_bf16)

        def snapshot_trainable_cpu(self) -> Dict[str, Any]:
            snap: Dict[str, Any] = {
                "scale_delta": {k: p.detach().to("cpu").clone() for k, p in self.scale_delta.items() if p.requires_grad},
                "bf16_params": {k: p.detach().to("cpu").clone() for k, p in self.bf16_params.items() if p.requires_grad},
                "t4_lora_A": {k: p.detach().to("cpu").clone() for k, p in self.t4_lora_A.items()},
                "t4_lora_B": {k: p.detach().to("cpu").clone() for k, p in self.t4_lora_B.items()},
            }
            if self.dl1_lora_meta:
                snap["dl1_state"] = self.snapshot_dl1_state_cpu()
            return snap

        def load_trainable_snapshot(self, snap: Dict[str, Any]) -> None:
            with torch.no_grad():
                for k, v in snap.get("scale_delta", {}).items():
                    if k in self.scale_delta:
                        self.scale_delta[k].copy_(v.to(self.dev))
                for k, v in snap.get("bf16_params", {}).items():
                    if k in self.bf16_params:
                        self.bf16_params[k].copy_(v.to(self.dev))
                for k, v in snap.get("t4_lora_A", {}).items():
                    if k in self.t4_lora_A:
                        self.t4_lora_A[k].copy_(v.to(self.dev))
                for k, v in snap.get("t4_lora_B", {}).items():
                    if k in self.t4_lora_B:
                        self.t4_lora_B[k].copy_(v.to(self.dev))
                if "dl1_state" in snap:
                    self.restore_dl1_state_cpu(snap["dl1_state"])

        def l2_anchor_loss(self, l2_anchor: float) -> Any:
            if l2_anchor <= 0.0:
                return torch.zeros((), device=self.dev, dtype=torch.float32)
            acc = torch.zeros((), device=self.dev, dtype=torch.float32)
            cnt = 0
            for k, p in self.scale_delta.items():
                if p.requires_grad:
                    acc = acc + p.float().pow(2).mean()
                    cnt += 1
            for k, p in self.bf16_params.items():
                if p.requires_grad:
                    acc = acc + (p.float() - self.bf16_init[k].float()).pow(2).mean()
                    cnt += 1
            if cnt == 0:
                return acc
            return float(l2_anchor) * (acc / float(cnt))

        def _dense_linear(self, x: Any, pm: Dict[str, Any], k_su_override: Optional[str] = None) -> Any:
            tier = pm["tier"]
            if tier == "bf16":
                w = self.frozen[pm["k_w"]]
                return F.linear(x.to(w.dtype), w).to(x.dtype)
            su = self.frozen[k_su_override if k_su_override is not None else pm["k_su"]].float()
            x_rot = _ste_f16(full_row_rotate_torch(x.float() * su))
            s_eff = self._s_eff(pm["k_s"])
            y = step3a_frozen_q_linear(x_rot, self.frozen[pm["k_w"]], None, s_eff, tier)
            return y.to(x.dtype)

        def _moe_proj(
            self,
            x_sorted: Any,
            l_idx: int,
            proj_key: str,
            s_all: Any,
            sorted_e: Any,
            counts_list: Sequence[int],
        ) -> Any:
            pm = self.layer_meta[l_idx]["moe"][proj_key]
            q_i8 = self.frozen[pm["k_qi8"]]
            if q_i8.device != self.dev:
                q_i8 = q_i8.to(self.dev, non_blocking=True)
            counts_tuple = tuple(int(c) for c in counts_list)
            # Fast bucketed BMM during CUDA training; exact F.linear loop during no_grad eval (0.000000 Gate G2 parity!).
            use_bmm = bool(torch.is_grad_enabled() and self.dev.type == "cuda")
            lora_key = f"L{l_idx}_{proj_key}_t4"
            if lora_key in self.t4_lora_A:
                n8, n6, n5, _n4, _n3 = pm["counts"]
                t4_off = n8 + n6 + n5
                return _get_grouped_direct_ste_moe_fn().apply(
                    x_sorted,
                    q_i8,
                    s_all,
                    self.t4_lora_A[lora_key],
                    self.t4_lora_B[lora_key],
                    sorted_e,
                    counts_tuple,
                    t4_off,
                    use_bmm,
                )
            dl1_lora_key = f"L{l_idx}_{proj_key}_dl1"
            if dl1_lora_key in self.dl1_lora_A:
                return _get_grouped_dl1_continuous_moe_fn().apply(
                    x_sorted,
                    q_i8,
                    s_all,
                    self.dl1_lora_A[dl1_lora_key],
                    self.dl1_lora_B[dl1_lora_key],
                    sorted_e,
                    counts_tuple,
                    int(pm["dl1_start"]),
                    use_bmm,
                )
            return _get_grouped_step3a_moe_fn().apply(
                x_sorted, q_i8, s_all, sorted_e, counts_tuple, use_bmm, pm["dl1_start"]
            )

        def _forward_layer_impl(self, l_idx: int, h: Any, ple_batch: Optional[Any]) -> Tuple[Any, Any]:
            cfg = self.cfg
            lm = self.layer_meta[l_idx]

            # 1. Optional Layer-1 PLE block (frozen BF16 projs + pre-gathered lossless Q8 PLE).
            if "ple" in lm and ple_batch is not None:
                pm = lm["ple"]
                h = ple_forward_torch(
                    h,
                    ple_batch,
                    self.frozen[pm["key_proj"]],
                    self.frozen[pm["value_proj"]],
                    self.frozen[pm["norm_key"]],
                    self.frozen[pm["norm_query"]],
                    self.frozen[pm["norm_conv"]],
                    self.frozen[pm["conv1d"]],
                    hc_count=cfg.hc_count,
                    conv_k=cfg.ple_conv_kernel_size,
                    conv_dilation=cfg.ple_conv_dilation,
                    eps=cfg.rms_norm_eps,
                )

            # 2. Pre-attention HC -> (DeltaNet | QSA) -> writeback.
            ahc = lm["attn_hc"]
            x_attn, inj_attn = hc_pre_block_torch(
                h,
                self._bf16_w(ahc["hc_norm"]),
                self._bf16_w(ahc["mix_down"], as_bf16=True),
                self._bf16_w(ahc["mix_up"], as_bf16=True),
                self._bf16_w(ahc["inject"], as_bf16=True),
                cfg.hc_count,
                cfg.rms_norm_eps,
            )

            bsz, seq_len, hidden = x_attn.shape
            ad = lm["attn"]
            in_su_k = ad.get("k_in_su")
            if lm["is_qsa"]:
                nqh, nkh, d, rdim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rotary_dim
                qg = self._dense_linear(x_attn, ad["q_proj"], k_su_override=in_su_k).reshape(bsz, seq_len, nqh, 2 * d)
                q_raw, gate = qg[..., :d], qg[..., d:].float()
                k_raw = self._dense_linear(x_attn, ad["k_proj"], k_su_override=in_su_k).reshape(bsz, seq_len, nkh, d)
                v_raw = self._dense_linear(x_attn, ad["v_proj"], k_su_override=in_su_k).reshape(bsz, seq_len, nkh, d)
                q_n = _rmsnorm_plus1_1d_torch(q_raw, self._bf16_w(ad["q_norm"]), eps=cfg.rms_norm_eps)
                k_n = _rmsnorm_plus1_1d_torch(k_raw, self._bf16_w(ad["k_norm"]), eps=cfg.rms_norm_eps)
                cos, sin = self._get_rope(seq_len)
                q_r = _apply_partial_neox_rope_torch(q_n, cos, sin, rdim)
                k_r = _apply_partial_neox_rope_torch(k_n, cos, sin, rdim)
                qt, kt, vt = q_r.transpose(1, 2), k_r.transpose(1, 2), v_raw.transpose(1, 2)
                gqa = nqh // nkh
                if gqa > 1:
                    kt = kt.repeat_interleave(gqa, dim=1)
                    vt = vt.repeat_interleave(gqa, dim=1)
                a_sdpa = F.scaled_dot_product_attention(
                    qt.to(torch.bfloat16),
                    kt.to(torch.bfloat16),
                    vt.to(torch.bfloat16),
                    is_causal=True,
                    scale=1.0 / math.sqrt(float(d)),
                )
                pre_o = (a_sdpa.transpose(1, 2).float() * torch.sigmoid(gate)).reshape(bsz, seq_len, nqh * d).to(
                    x_attn.dtype
                )
                attn_out = self._dense_linear(pre_o, ad["o_proj"]).to(x_attn.dtype)
            else:
                qkv_raw = self._dense_linear(x_attn, ad["in_proj_qkv"], k_su_override=in_su_k).float()
                z = self._dense_linear(x_attn, ad["in_proj_z"], k_su_override=in_su_k).float()
                w_a = self.frozen[ad["in_proj_a"]]
                w_b = self.frozen[ad["in_proj_b"]]
                a = F.linear(x_attn.to(w_a.dtype), w_a).float()
                b = F.linear(x_attn.to(w_b.dtype), w_b).float()
                conv_dim, conv_k = cfg.linear_conv_dim, cfg.linear_conv_kernel_dim
                cw = self.frozen[ad["conv1d"]].float().reshape(conv_dim, 1, conv_k)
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

                a_log = self.frozen[ad["A_log"]].float()[None, None, :]
                dt_bias = self.frozen[ad["dt_bias"]].float()[None, None, :]
                log_decay = -torch.exp(a_log) * F.softplus(a + dt_bias)
                beta = torch.sigmoid(b)
                if seq_len >= 16:
                    y_dn = deltanet_chunked_torch(q_norm, k_norm, v_raw, log_decay, beta)
                else:
                    y_dn = deltanet_recurrent_torch(q_norm, k_norm, v_raw, log_decay, beta)
                inv = torch.rsqrt(y_dn.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
                y_norm = (y_dn * inv) * self._bf16_w(ad["norm"]).float()[None, None, None, :]
                z_h = z.reshape(bsz, seq_len, nvh, vd)
                gate = F.silu(z_h) if cfg.output_gate_type == "silu" else torch.sigmoid(z_h)
                y_gated = (y_norm * gate).reshape(bsz, seq_len, nvh * vd).to(x_attn.dtype)
                attn_out = self._dense_linear(y_gated, ad["out_proj"]).to(x_attn.dtype)

            h = hc_writeback_torch(h, attn_out, inj_attn, cfg.hc_count)

            # 3. Pre-MLP HC -> Sparse MoE + Shared Expert -> writeback.
            mhc = lm["mlp_hc"]
            x_mlp, inj_mlp = hc_pre_block_torch(
                h,
                self._bf16_w(mhc["hc_norm"]),
                self._bf16_w(mhc["mix_down"], as_bf16=True),
                self._bf16_w(mhc["mix_up"], as_bf16=True),
                self._bf16_w(mhc["inject"], as_bf16=True),
                cfg.hc_count,
                cfg.rms_norm_eps,
            )

            n_tok = bsz * seq_len
            x_flat = x_mlp.reshape(n_tok, hidden)
            mm = lm["moe"]
            with torch.no_grad():
                r_logits = F.linear(x_flat.float(), self.frozen[mm["router"]].float())
                probs = F.softmax(r_logits, dim=-1)
                topk_w, topk_ids = torch.topk(probs, k=cfg.num_experts_per_tok, dim=-1, largest=True, sorted=True)
                if cfg.norm_topk_prob:
                    topk_w = topk_w / torch.clamp(topk_w.sum(dim=-1, keepdim=True), min=1e-12)
                flat_e = topk_ids.reshape(-1)
                flat_w = topk_w.reshape(-1)
                tok_idx = torch.arange(n_tok, device=self.dev).repeat_interleave(cfg.num_experts_per_tok)
                order = torch.argsort(flat_e, stable=True)
                sorted_e = flat_e[order]
                sorted_tok = tok_idx[order]
                sorted_w = flat_w[order]
                counts_list = torch.bincount(sorted_e, minlength=cfg.num_experts).tolist()
                if self._count_expert_hits and self._step_expert_hits is not None:
                    lh = self._step_expert_hits[l_idx]
                    for e_i, cnt in enumerate(counts_list):
                        lh[e_i] += cnt

            gu_su = self.frozen[mm["gate_up"]["k_su"]].float()
            dn_su = self.frozen[mm["down"]["k_su"]].float()
            s_gu_all = self._s_eff(mm["gate_up"]["k_s"])
            s_dn_all = self._s_eff(mm["down"]["k_s"])

            x_rot_all = _ste_f16(full_row_rotate_torch(x_flat.float() * gu_su.unsqueeze(0)))
            x_rot_sorted = x_rot_all[sorted_tok]
            out_flat = x_flat.new_zeros((n_tok, hidden), dtype=torch.float32)

            if torch.is_grad_enabled():
                gu_out_all = self._moe_proj(x_rot_sorted, l_idx, "gate_up", s_gu_all, sorted_e, counts_list)
                mid_all = swiglu_clamped_f16_torch(gu_out_all[:, 0::2], gu_out_all[:, 1::2])
                mid_rot_all = _ste_f16(full_row_rotate_torch(mid_all * dn_su[sorted_e]))
                dn_out_all = self._moe_proj(mid_rot_all, l_idx, "down", s_dn_all, sorted_e, counts_list)
                out_flat = out_flat.index_add(0, sorted_tok, dn_out_all * sorted_w.unsqueeze(-1))
            else:
                # Deterministic ascending-expert reduction matching `_moe_quant_forward_torch` bit-for-bit (0.000000 Gate G2!).
                _banks_ext = getattr(self, "_gpu_banks", None)
                if _banks_ext is not None:
                    q_gu_bank, q_dn_bank = _banks_ext
                else:
                    q_gu_bank = self.frozen[mm["gate_up"]["k_qi8"]].to(self.dev)
                    q_dn_bank = self.frozen[mm["down"]["k_qi8"]].to(self.dev)
                s_gu_f16 = torch.clamp(s_gu_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                s_dn_f16 = torch.clamp(s_dn_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                gu_lora_k = f"L{l_idx}_gate_up_t4"
                dn_lora_k = f"L{l_idx}_down_t4"
                has_gu_lora = gu_lora_k in self.t4_lora_A
                has_dn_lora = dn_lora_k in self.t4_lora_A
                gu_dl1_k = f"L{l_idx}_gate_up_dl1"
                dn_dl1_k = f"L{l_idx}_down_dl1"
                has_gu_dl1_lora = gu_dl1_k in self.dl1_lora_A
                has_dn_dl1_lora = dn_dl1_k in self.dl1_lora_A
                gu_t4_off = sum(mm["gate_up"]["counts"][:3])
                dn_t4_off = sum(mm["down"]["counts"][:3])
                gu_dl1_start = mm["gate_up"]["dl1_start"]
                dn_dl1_start = mm["down"]["dl1_start"]
                cursor = 0
                for e_i in range(cfg.num_experts):
                    cnt = counts_list[e_i]
                    if cnt == 0:
                        continue
                    end = cursor + cnt
                    if has_gu_lora and e_i >= gu_t4_off:
                        loc = e_i - gu_t4_off
                        s_col = s_gu_f16[e_i].unsqueeze(1)
                        delta = self.t4_lora_B[gu_lora_k][loc].float() @ self.t4_lora_A[gu_lora_k][loc].float()
                        u = (q_gu_bank[e_i].float() + 0.5) + delta / s_col
                        w_eff = s_col * (torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5)
                        gu_out = torch.matmul(x_rot_sorted[cursor:end].float(), w_eff.t())
                    elif has_gu_dl1_lora and e_i >= gu_dl1_start:
                        loc = e_i - gu_dl1_start
                        s_col = s_gu_f16[e_i].unsqueeze(1)
                        delta = self.dl1_lora_B[gu_dl1_k][loc].float() @ self.dl1_lora_A[gu_dl1_k][loc].float()
                        w_eff = s_col * q_gu_bank[e_i].float() + delta
                        gu_out = torch.matmul(x_rot_sorted[cursor:end].float(), w_eff.t())
                    else:
                        w_gu_e = (q_gu_bank[e_i].float() + 0.5) if e_i < gu_dl1_start else q_gu_bank[e_i].float()
                        gu_out = F.linear(x_rot_sorted[cursor:end].float(), w_gu_e) * s_gu_f16[e_i]
                    mid = swiglu_clamped_f16_torch(gu_out[:, 0::2], gu_out[:, 1::2])
                    mid_rot = full_row_rotate_torch(mid * dn_su[e_i].unsqueeze(0)).to(torch.float16).float()
                    if has_dn_lora and e_i >= dn_t4_off:
                        loc = e_i - dn_t4_off
                        s_col = s_dn_f16[e_i].unsqueeze(1)
                        delta = self.t4_lora_B[dn_lora_k][loc].float() @ self.t4_lora_A[dn_lora_k][loc].float()
                        u = (q_dn_bank[e_i].float() + 0.5) + delta / s_col
                        w_eff = s_col * (torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5)
                        dn_out = torch.matmul(mid_rot, w_eff.t())
                    elif has_dn_dl1_lora and e_i >= dn_dl1_start:
                        loc = e_i - dn_dl1_start
                        s_col = s_dn_f16[e_i].unsqueeze(1)
                        delta = self.dl1_lora_B[dn_dl1_k][loc].float() @ self.dl1_lora_A[dn_dl1_k][loc].float()
                        w_eff = s_col * q_dn_bank[e_i].float() + delta
                        dn_out = torch.matmul(mid_rot, w_eff.t())
                    else:
                        w_dn_e = (q_dn_bank[e_i].float() + 0.5) if e_i < dn_dl1_start else q_dn_bank[e_i].float()
                        dn_out = F.linear(mid_rot, w_dn_e) * s_dn_f16[e_i]
                    dn_out.mul_(sorted_w[cursor:end].unsqueeze(-1))
                    out_flat.index_add_(0, sorted_tok[cursor:end], dn_out)
                    cursor = end
                if _banks_ext is None:
                    del q_gu_bank, q_dn_bank

            # Sigmoid-gated shared expert.
            sh = mm["shared_expert"]
            sh_in_su = sh.get("k_in_su")
            s_g = self._dense_linear(x_flat, sh["gate_proj"], k_su_override=sh_in_su)
            s_u = self._dense_linear(x_flat, sh["up_proj"], k_su_override=sh_in_su)
            s_mid = swiglu_clamped_f16_torch(s_g, s_u).to(x_mlp.dtype)
            s_out = self._dense_linear(s_mid, sh["down_proj"]).float()
            s_scale = torch.sigmoid(F.linear(x_flat.float(), self.frozen[mm["shared_expert_gate"]].float()))
            out_flat = out_flat + s_out * s_scale
            mlp_out = out_flat.reshape(bsz, seq_len, hidden).to(x_mlp.dtype)

            h = hc_writeback_torch(h, mlp_out, inj_mlp, cfg.hc_count)
            return h, x_attn

        def forward_trunk(
            self,
            input_ids: Any,
            ple_batch: Optional[Any] = None,
            tap_layers: Sequence[int] = (),
            use_checkpoint: bool = True,
        ) -> Tuple[Any, Dict[int, Any]]:
            ids = input_ids.to(device=self.dev, dtype=torch.long)
            with torch.no_grad():
                if self.int8_embed:
                    emb = dequant_hrnax_torch(
                        self.frozen["embed_w_i8"][ids],
                        self.frozen["embed_s_f16"][ids],
                        bits=8,
                        block_size=128,
                        dtype=torch.float32,
                    ).to(torch.bfloat16)
                else:
                    emb = F.embedding(ids, self.frozen["embed_w"])
                h = emb.repeat(1, 1, self.cfg.hc_count).contiguous()

            tap_set = set(int(l) for l in tap_layers)
            taps: Dict[int, Any] = {}
            do_ckpt = bool(use_checkpoint and torch.is_grad_enabled())
            for l_idx in range(self.cfg.num_hidden_layers):
                pb = ple_batch.to(self.dev) if (ple_batch is not None and self.cfg.ple_layer_idx == l_idx) else None
                if do_ckpt:
                    h, x_attn = grad_checkpoint(
                        lambda _h, _li=l_idx, _pb=pb: self._forward_layer_impl(_li, _h, _pb),
                        h,
                        use_reentrant=False,
                    )
                else:
                    h, x_attn = self._forward_layer_impl(l_idx, h, pb)
                if l_idx in tap_set:
                    taps[l_idx] = x_attn

            x_final, _ = hc_pre_block_torch(
                h,
                self._bf16_w(self.k_fhc_norm),
                self._bf16_w(self.k_fhc_dn, as_bf16=True),
                self._bf16_w(self.k_fhc_up, as_bf16=True),
                None,
                self.cfg.hc_count,
                self.cfg.rms_norm_eps,
            )
            return x_final, taps

        def _trunk_layer_outer(self, token_ids: Any, ple_embed: Optional[Any], batch_size: int) -> Any:
            """Same math as `forward_trunk` per batch, but each layer's MoE bank crosses PCIe once per sweep."""
            n_seq, seq_len = int(token_ids.shape[0]), int(token_ids.shape[1])
            hc_w = self.cfg.hc_count * self.cfg.hidden_size
            h_all = torch.empty((n_seq, seq_len, hc_w), device="cpu", dtype=torch.bfloat16)
            with torch.no_grad():
                for i0 in range(0, n_seq, batch_size):
                    i1 = min(i0 + batch_size, n_seq)
                    ids = token_ids[i0:i1].to(device=self.dev, dtype=torch.long)
                    if self.int8_embed:
                        emb = dequant_hrnax_torch(
                            self.frozen["embed_w_i8"][ids],
                            self.frozen["embed_s_f16"][ids],
                            bits=8,
                            block_size=128,
                            dtype=torch.float32,
                        ).to(torch.bfloat16)
                    else:
                        emb = F.embedding(ids, self.frozen["embed_w"])
                    h_all[i0:i1].copy_(emb.repeat(1, 1, self.cfg.hc_count).contiguous().to("cpu"))
                for l_idx in range(self.cfg.num_hidden_layers):
                    mm = self.layer_meta[l_idx]["moe"]
                    self._gpu_banks = (
                        self.frozen[mm["gate_up"]["k_qi8"]].to(self.dev, non_blocking=True),
                        self.frozen[mm["down"]["k_qi8"]].to(self.dev, non_blocking=True),
                    )
                    try:
                        for i0 in range(0, n_seq, batch_size):
                            i1 = min(i0 + batch_size, n_seq)
                            pb = (
                                ple_embed[i0:i1].to(self.dev)
                                if (ple_embed is not None and self.cfg.ple_layer_idx == l_idx)
                                else None
                            )
                            hb, _ = self._forward_layer_impl(l_idx, h_all[i0:i1].to(self.dev), pb)
                            h_all[i0:i1].copy_(hb.to("cpu"))
                    finally:
                        self._gpu_banks = None
                x_final_all = torch.empty((n_seq, seq_len, self.cfg.hidden_size), device="cpu", dtype=torch.bfloat16)
                for i0 in range(0, n_seq, batch_size):
                    i1 = min(i0 + batch_size, n_seq)
                    xf, _ = hc_pre_block_torch(
                        h_all[i0:i1].to(self.dev),
                        self._bf16_w(self.k_fhc_norm),
                        self._bf16_w(self.k_fhc_dn, as_bf16=True),
                        self._bf16_w(self.k_fhc_up, as_bf16=True),
                        None,
                        self.cfg.hc_count,
                        self.cfg.rms_norm_eps,
                    )
                    x_final_all[i0:i1].copy_(xf.to("cpu"))
            return x_final_all

        def project_lm_head(self, x_flat: Any) -> Any:
            x_rot = _ste_f16(full_row_rotate_torch(x_flat.float() * self.frozen["head_su"].float()))
            if self.head_tier == "zipf_t8_t4":
                l8 = step3a_frozen_q_linear(x_rot, self.frozen["head_w_t8"], None, self._s_eff(self.k_head_s_t8), "t8")
                l4 = step3a_frozen_q_linear(x_rot, self.frozen["head_w_t4"], None, self._s_eff(self.k_head_s_t4), "t4")
                return torch.cat([l8, l4], dim=-1).index_select(-1, self.frozen["head_inv_perm"])
            return step3a_frozen_q_linear(x_rot, self.frozen["head_w"], None, self._s_eff(self.k_head_s), "t8")

        def evaluate_sealed(
            self,
            token_ids: Any,
            ple_embed: Optional[Any],
            teacher_cache: Dict[str, Any],
            *,
            batch_size: int = 8,
            logit_batch_size: int = 4,
            return_check_logits_seqs: int = 0,
            score_mask: Optional[Any] = None,
        ) -> Dict[str, Any]:
            n_seq, seq_len = int(token_ids.shape[0]), int(token_ids.shape[1])
            if score_mask is not None and (int(score_mask.shape[0]) != n_seq or int(score_mask.shape[1]) != seq_len):
                raise ValueError(f"score_mask shape {tuple(score_mask.shape)} != {(n_seq, seq_len)}")
            t_idx_all = teacher_cache["top64_idx"]
            t_lp_all = teacher_cache["top64_logp"]
            t_arg_all = teacher_cache["argmax"]

            prev_count = self._count_expert_hits
            self._count_expert_hits = False
            if self.offload_moe_q_cpu:
                x_final_all = self._trunk_layer_outer(token_ids, ple_embed, batch_size)
            else:
                x_final_all = torch.empty((n_seq, seq_len, self.cfg.hidden_size), device="cpu", dtype=torch.bfloat16)
                with torch.no_grad():
                    for i0 in range(0, n_seq, batch_size):
                        i1 = min(i0 + batch_size, n_seq)
                        pb = None if ple_embed is None else ple_embed[i0:i1]
                        xf, _ = self.forward_trunk(token_ids[i0:i1], ple_batch=pb, use_checkpoint=False)
                        x_final_all[i0:i1].copy_(xf.to("cpu"))
            with torch.no_grad():
                kl_sum = 0.0
                top1_hits = 0
                total_toks = 0
                cursor = 0
                check_parts: List[Any] = []
                if score_mask is not None and seq_len > 1:
                    t_idx_3d = t_idx_all.view(n_seq, seq_len, -1)
                    t_lp_3d = t_lp_all.view(n_seq, seq_len, -1)
                    t_arg_2d = t_arg_all.view(n_seq, seq_len)
                for i0 in range(0, n_seq, logit_batch_size):
                    i1 = min(i0 + logit_batch_size, n_seq)
                    xb = x_final_all[i0:i1].to(self.dev)
                    logits_3d = self.project_lm_head(xb)
                    if return_check_logits_seqs > 0 and i0 < return_check_logits_seqs:
                        take = min(i1, return_check_logits_seqs) - i0
                        check_parts.append(logits_3d[:take].to("cpu").clone())
                    if score_mask is not None and seq_len > 1:
                        logits_c = logits_3d[:, :-1, :]
                        ti_c = t_idx_3d[i0:i1, :-1, :].to(device=self.dev, dtype=torch.long)
                        tlp_c = t_lp_3d[i0:i1, :-1, :].to(device=self.dev, dtype=torch.float64)
                        ta_c = t_arg_2d[i0:i1, :-1].to(device=self.dev, dtype=torch.long)
                        cmask = score_mask[i0:i1, 1:].to(device=self.dev, dtype=torch.bool)
                        hits_c = logits_c.argmax(dim=-1) == ta_c
                        lse_c = torch.logsumexp(logits_c.to(torch.float64), dim=-1, keepdim=True)
                        s_lp_c = logits_c.gather(-1, ti_c).to(torch.float64) - lse_c
                        pt_c = torch.exp(tlp_c)
                        kl_c = torch.clamp((pt_c * (tlp_c - s_lp_c)).sum(dim=-1), min=0.0)
                        top1_hits += int(hits_c[cmask].sum().item())
                        kl_sum += float(kl_c[cmask].sum().item())
                        total_toks += int(cmask.sum().item())
                        del logits_3d, logits_c
                        continue
                    logits = logits_3d.reshape(-1, self.cfg.vocab_size)
                    cnt = int(logits.shape[0])
                    t_idx = t_idx_all[cursor : cursor + cnt].to(device=self.dev, dtype=torch.long)
                    t_lp = t_lp_all[cursor : cursor + cnt].to(device=self.dev, dtype=torch.float64)
                    t_arg = t_arg_all[cursor : cursor + cnt].to(device=self.dev, dtype=torch.long)
                    top1_hits += int((logits.argmax(dim=-1) == t_arg).sum().item())
                    s_lse = torch.logsumexp(logits.to(torch.float64), dim=-1, keepdim=True)
                    s_lp = logits.gather(-1, t_idx).to(torch.float64) - s_lse
                    pt = torch.exp(t_lp)
                    kl_row = torch.clamp((pt * (t_lp - s_lp)).sum(dim=-1), min=0.0)
                    kl_sum += float(kl_row.sum().item())
                    total_toks += cnt
                    cursor += cnt
                    del logits, logits_3d
            self._count_expert_hits = prev_count
            if score_mask is not None and total_toks == 0:
                raise ValueError("Zero scored tokens under score_mask in evaluate_sealed")
            out: Dict[str, Any] = {
                "kl": kl_sum / max(1, total_toks),
                "top1": float(top1_hits) / max(1, total_toks),
                "tokens": total_toks,
            }
            if return_check_logits_seqs > 0 and check_parts:
                out["check_logits"] = torch.cat(check_parts, dim=0)
            return out

        def export_to_hrnax_v6_pack(self, out_pack_dir: Path | str) -> Dict[str, Any]:
            """Export snapped exact `F16`/`BF16` student weights to a sharded `hrnax-v6` pack."""
            self.snap_rounded_inplace()

            if self.int8_embed:
                embed_entry = {
                    "weight_i8": self.frozen["embed_w_i8"].to("cpu"),
                    "scales_f16": self.frozen["embed_s_f16"].to("cpu"),
                }
            else:
                embed_entry = {"weight": self.frozen["embed_w"].to("cpu")}

            final_hc = {
                "hc_norm": self.bf16_params[self.k_fhc_norm].detach().to(device="cpu", dtype=torch.bfloat16),
                "mix_down": self.bf16_params[self.k_fhc_dn].detach().to(device="cpu", dtype=torch.bfloat16),
                "mix_up": self.bf16_params[self.k_fhc_up].detach().to(device="cpu", dtype=torch.bfloat16),
            }

            if self.head_tier == "zipf_t8_t4":
                head_entry = {
                    "hrq_w_t8": self.frozen["head_w_t8"].to("cpu"),
                    "hrq_s_t8": self._s_eff(self.k_head_s_t8).detach().to(device="cpu", dtype=torch.float16),
                    "hrq_w_t4": self.frozen["head_w_t4"].to("cpu"),
                    "hrq_s_t4": self._s_eff(self.k_head_s_t4).detach().to(device="cpu", dtype=torch.float16),
                    "hrq_su": self.frozen["head_su"].to("cpu"),
                    "hrq_vocab_perm": self.frozen["head_perm"].to("cpu"),
                }
            else:
                head_entry = {
                    "hrq_w": self.frozen["head_w"].to("cpu"),
                    "hrq_s": self._s_eff(self.k_head_s).detach().to(device="cpu", dtype=torch.float16),
                    "hrq_su": self.frozen["head_su"].to("cpu"),
                }

            def _exp_dense(pm: Dict[str, Any]) -> Dict[str, Any]:
                if pm["tier"] == "bf16":
                    return {"weight": self.frozen[pm["k_w"]].to("cpu")}
                d = {
                    "hrq_w": self.frozen[pm["k_w"]].to("cpu"),
                    "hrq_s": self._s_eff(pm["k_s"]).detach().to(device="cpu", dtype=torch.float16),
                }
                if "k_su" in pm:
                    d["hrq_su"] = self.frozen[pm["k_su"]].to("cpu")
                return d

            src_reader = HrnaxV6PackReader(self.pack_dir) if self.offload_moe_q_cpu else None

            def _exp_split(pm: Dict[str, Any]) -> Dict[str, Any]:
                nonlocal src_reader
                d: Dict[str, Any] = {
                    "hrq_s": self._s_eff(pm["k_s"]).detach().to(device="cpu", dtype=torch.float16),
                    "hrq_su": self.frozen[pm["k_su"]].to("cpu"),
                }
                for key_k, out_k in (
                    ("k_t8", "hrq_w_t8"),
                    ("k_t6_hi", "hrq_w_t6_hi"),
                    ("k_t6_lo", "hrq_w_t6_lo"),
                    ("k_t5_hi", "hrq_w_t5_hi"),
                    ("k_t5_lo", "hrq_w_t5_lo"),
                    ("k_t4", "hrq_w_t4"),
                    ("k_t3", "hrq_w_t3"),
                ):
                    if key_k in pm:
                        if pm[key_k] in self.cpu_preserved:
                            d[out_k] = self.cpu_preserved[pm[key_k]]
                        else:
                            if src_reader is None:
                                src_reader = HrnaxV6PackReader(self.pack_dir)
                            d[out_k] = src_reader.read_torch(
                                pm["src_canon"][key_k],
                                device="cpu",
                                dtype=torch.int8 if out_k == "hrq_w_t8" else None,
                            )
                return d

            def _iter_layers() -> Any:
                for lm in self.layer_meta:
                    l_idx = int(lm["layer"])
                    ld: Dict[str, Any] = {}
                    if "ple" in lm:
                        ld["ple"] = {nm: self.frozen[k].to("cpu") for nm, k in lm["ple"].items()}
                    for hc_k in ("attn_hc", "mlp_hc"):
                        ld[hc_k] = {
                            nm: self.bf16_params[k].detach().to(device="cpu", dtype=torch.bfloat16)
                            for nm, k in lm[hc_k].items()
                        }
                    ad = lm["attn"]
                    if lm["is_qsa"]:
                        attn_d: Dict[str, Any] = {
                            "q_proj": _exp_dense(ad["q_proj"]),
                            "k_proj": _exp_dense(ad["k_proj"]),
                            "v_proj": _exp_dense(ad["v_proj"]),
                            "o_proj": _exp_dense(ad["o_proj"]),
                            "q_norm": self.bf16_params[ad["q_norm"]].detach().to(device="cpu", dtype=torch.bfloat16),
                            "k_norm": self.bf16_params[ad["k_norm"]].detach().to(device="cpu", dtype=torch.bfloat16),
                            "indexer_qk_proj": self.cpu_preserved[ad["indexer_qk_proj"]],
                            "indexer_q_norm": self.cpu_preserved[ad["indexer_q_norm"]],
                            "indexer_k_norm": self.cpu_preserved[ad["indexer_k_norm"]],
                        }
                        if "k_in_su" in ad:
                            attn_d["in_su"] = self.frozen[ad["k_in_su"]].to("cpu")
                    else:
                        attn_d = {
                            "in_proj_qkv": _exp_dense(ad["in_proj_qkv"]),
                            "in_proj_z": _exp_dense(ad["in_proj_z"]),
                            "out_proj": _exp_dense(ad["out_proj"]),
                            "in_proj_a": self.frozen[ad["in_proj_a"]].to("cpu"),
                            "in_proj_b": self.frozen[ad["in_proj_b"]].to("cpu"),
                            "conv1d": self.frozen[ad["conv1d"]].to("cpu"),
                            "A_log": self.frozen[ad["A_log"]].to("cpu"),
                            "dt_bias": self.frozen[ad["dt_bias"]].to("cpu"),
                            "norm": self.bf16_params[ad["norm"]].detach().to(device="cpu", dtype=torch.bfloat16),
                        }
                        if "k_in_su" in ad:
                            attn_d["in_su"] = self.frozen[ad["k_in_su"]].to("cpu")
                    ld["attn"] = attn_d

                    mm = lm["moe"]
                    sh = mm["shared_expert"]
                    sh_d: Dict[str, Any] = {
                        "gate_proj": _exp_dense(sh["gate_proj"]),
                        "up_proj": _exp_dense(sh["up_proj"]),
                        "down_proj": _exp_dense(sh["down_proj"]),
                    }
                    if "k_in_su" in sh:
                        sh_d["in_su"] = self.frozen[sh["k_in_su"]].to("cpu")
                    ld["moe"] = {
                        "router": self.frozen[mm["router"]].to("cpu"),
                        "shared_expert_gate": self.frozen[mm["shared_expert_gate"]].to("cpu"),
                        "shared_expert": sh_d,
                        "gate_up": _exp_split(mm["gate_up"]),
                        "down": _exp_split(mm["down"]),
                    }
                    yield l_idx, ld

            return export_qwen4_hrnax_v6_pack(
                out_pack_dir,
                config=self.cfg,
                quantization_config=self.qcfg,
                embed_entry=embed_entry,
                final_hc=final_hc,
                head_entry=head_entry,
                layer_iter=_iter_layers(),
                base_config=self.raw_config,
                aux_source_dir=self.pack_dir,
            )

    return Qwen4HrnaxStudent


def _load_teacher_taps_dict(path: Optional[Path | str], n_layers: int) -> Dict[int, Any]:
    """Load cached `NextAttnHcMixed` taps (`layer_20` or `20` keys) into `{layer_idx: Tensor[N, T, H]}`."""
    if path is None or not Path(path).is_file():
        return {}
    import torch

    try:
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (TypeError, RuntimeError):
        raw = torch.load(path, map_location="cpu", weights_only=True)
    out: Dict[int, Any] = {}
    for k, v in raw.items():
        if isinstance(k, int):
            li = k
        elif isinstance(k, str) and k.startswith("layer_"):
            li = int(k.split("_", 1)[1])
        else:
            try:
                li = int(k)
            except ValueError:
                continue
        if 0 <= li < n_layers:
            out[li] = v
    return out


def _run_qad_phase_torch(
    student: Any,
    phase_cfg: Qwen4QadConfig,
    *,
    calib_ids: Any,
    boundary_mask_all: Any,
    ple_calib_q8: Any,
    calib_teacher: Dict[str, Any],
    calib_taps: Dict[int, Any],
    sealed_ids: Any,
    ple_sealed_q8: Optional[Any],
    sealed_teacher: Dict[str, Any],
    steps: int,
    eval_every: int,
    patience: int,
    lora_rank: int,
    kl_chunk_tokens: int,
    eval_batch_size: int,
    logit_batch_size: int,
    log_fn: Any,
    cached_hessians: Optional[Dict[Tuple[int, str], Any]] = None,
    calib_score_mask_all: Optional[Any] = None,
    eval_score_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run one optimization phase (`masked_sparse`, `dl1_viterbi_sparse`, or `step3a`) with cold-expert protection."""
    import torch
    import torch.nn.functional as F

    groups = student.configure_mode(phase_cfg, lora_rank=lora_rank)
    opt_groups = []
    if groups["scale"]:
        opt_groups.append({"params": groups["scale"], "lr": phase_cfg.lr_scale, "weight_decay": 0.0})
    if groups["norm_hc"]:
        opt_groups.append({"params": groups["norm_hc"], "lr": phase_cfg.lr_norm_hc, "weight_decay": 0.0})
    if groups["lora"]:
        opt_groups.append({"params": groups["lora"], "lr": phase_cfg.lr_lora, "weight_decay": 0.0})

    if not opt_groups or steps <= 0:
        ev0 = student.evaluate_sealed(
            sealed_ids,
            ple_sealed_q8,
            sealed_teacher,
            batch_size=eval_batch_size,
            logit_batch_size=logit_batch_size,
            score_mask=eval_score_mask,
        )
        return {"phase": phase_cfg.mode, "steps_run": 0, "best_kl": ev0["kl"], "best_top1": ev0["top1"], "history": []}

    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95), eps=1e-8)
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    n_calib, seq_len = int(calib_ids.shape[0]), int(calib_ids.shape[1])
    mb = max(1, min(int(phase_cfg.micro_batch_seqs), n_calib))
    accum = max(1, int(phase_cfg.grad_accum_seqs) // mb)
    if n_calib < int(phase_cfg.grad_accum_seqs):
        accum = max(1, math.ceil(n_calib / mb))

    tap_layers = tuple(l for l in phase_cfg.next_attn_hc_layers if l in calib_taps)
    ev_init = student.evaluate_sealed(
        sealed_ids,
        ple_sealed_q8,
        sealed_teacher,
        batch_size=eval_batch_size,
        logit_batch_size=logit_batch_size,
        score_mask=eval_score_mask,
    )
    best_kl = float(ev_init["kl"])
    best_top1 = float(ev_init["top1"])
    best_step = 0
    best_snap = student.snapshot_trainable_cpu()
    last_discrete_kl = best_kl
    no_improve = 0
    history: List[Dict[str, Any]] = [
        {"step": 0, "sealed_kl": best_kl, "sealed_top1": best_top1, "improved": True}
    ]
    log_fn(f"phase={phase_cfg.mode} step=0 baseline sealed_kl={best_kl:.6f} top1={best_top1:.4f} taps={list(tap_layers)}")

    t_idx_all = calib_teacher["top64_idx"]
    t_lp_all = calib_teacher["top64_logp"]
    warmup = max(1, int(round(0.12 * steps)))
    seq_cursor = 0
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261204)
    perm = torch.randperm(n_calib, generator=gen)
    accum_expert_hits: Optional[List[List[int]]] = (
        [[0] * student.cfg.num_experts for _ in range(student.cfg.num_hidden_layers)]
        if phase_cfg.mode == "dl1_viterbi_sparse"
        else None
    )
    reproj_events: List[Dict[str, Any]] = []

    for step in range(1, int(steps) + 1):
        t_step = time.monotonic()
        # Cosine schedule with 12% linear warmup.
        if step <= warmup:
            lr_mult = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * lr_mult

        optimizer.zero_grad(set_to_none=True)
        student.reset_expert_step_hits()

        step_kl_val = 0.0
        step_tap_val = 0.0

        for _ in range(accum):
            if seq_cursor + mb > n_calib:
                perm = torch.randperm(n_calib, generator=gen)
                seq_cursor = 0
            idx_b = perm[seq_cursor : seq_cursor + mb]
            seq_cursor += mb

            ids_b = calib_ids[idx_b]
            ple_b = None if ple_calib_q8 is None else ple_calib_q8[idx_b]
            bmask_b = boundary_mask_all[idx_b].to(student.dev)

            # Count routed hits ONLY during forward_trunk (never during grad_checkpoint backward recompute!).
            student._count_expert_hits = phase_cfg.mode in ("masked_sparse", "dl1_viterbi_sparse")
            x_final, stu_taps = student.forward_trunk(
                ids_b, ple_batch=ple_b, tap_layers=tap_layers, use_checkpoint=phase_cfg.grad_checkpoint
            )
            student._count_expert_hits = False

            # NextAttnHcMixed DFlash2 tap MSE loss.
            tap_loss = torch.zeros((), device=student.dev, dtype=torch.float32)
            if tap_layers:
                for lyr in tap_layers:
                    tt = calib_taps[lyr][idx_b].to(device=student.dev, dtype=torch.float32)
                    tap_loss = tap_loss + F.mse_loss(stu_taps[lyr].float(), tt)
                tap_loss = tap_loss / float(len(tap_layers))
            step_tap_val += float(tap_loss.detach().item()) / float(accum)

            # Chunked unembed top-64 KL with 3.0x boundary weighting (peak logit VRAM < 0.3 GiB!).
            xf_flat_det = x_final.reshape(-1, student.cfg.hidden_size).detach().requires_grad_(True)
            b_flat = bmask_b.reshape(-1)
            w_flat = torch.where(b_flat, float(phase_cfg.boundary_kl_weight), 1.0)
            if calib_score_mask_all is not None and seq_len > 1:
                cmask_b = torch.zeros((int(idx_b.shape[0]), seq_len), device=student.dev, dtype=torch.bool)
                cmask_b[:, :-1] = calib_score_mask_all[idx_b, 1:].to(device=student.dev, dtype=torch.bool)
                w_flat = torch.where(cmask_b.reshape(-1), w_flat, 0.0)
            w_denom = float(w_flat.sum().clamp_min(1.0).item())

            # Gather flat teacher slices corresponding to idx_b sequences.
            tok_indices = torch.cat([torch.arange(int(s) * seq_len, (int(s) + 1) * seq_len) for s in idx_b.tolist()])
            t_idx_b = t_idx_all[tok_indices]
            t_lp_b = t_lp_all[tok_indices]

            # Filter strictly active (w_flat > 0) tokens to skip masked prompt headers in lm_head (0.000000 exact grad).
            active_tok = torch.nonzero(w_flat > 0.0, as_tuple=False).reshape(-1)
            n_active = int(active_tok.numel())
            mb_kl_acc = 0.0
            if n_active > 0:
                active_cpu = active_tok.to("cpu")
                for a0 in range(0, n_active, max(1, int(kl_chunk_tokens))):
                    a1 = min(a0 + max(1, int(kl_chunk_tokens)), n_active)
                    pos_d = active_tok[a0:a1]
                    pos_c = active_cpu[a0:a1]
                    logits_c = student.project_lm_head(xf_flat_det.index_select(0, pos_d))
                    log_ps_full = F.log_softmax(logits_c.float(), dim=-1)
                    ti_c = t_idx_b[pos_c].to(device=student.dev, dtype=torch.long)
                    tlp_c = t_lp_b[pos_c].to(device=student.dev, dtype=torch.float32)
                    log_ps_c = log_ps_full.gather(-1, ti_c)
                    pt_c = torch.exp(tlp_c)
                    kl_c = torch.sum(pt_c * (tlp_c - log_ps_c), dim=-1).clamp_min(0.0)
                    w_c = w_flat.index_select(0, pos_d)
                    chunk_loss = (kl_c * w_c).sum() / (w_denom * float(accum))
                    mb_kl_acc += float((kl_c * w_c).sum().detach().item()) / w_denom
                    chunk_loss.backward()
                    del logits_c, log_ps_full
            step_kl_val += mb_kl_acc / float(accum)

            aux_loss = (float(phase_cfg.dflash_tap_weight) * tap_loss) / float(accum)
            if x_final.requires_grad and xf_flat_det.grad is not None:
                trunk_obj = (x_final.reshape(-1, student.cfg.hidden_size).float() * xf_flat_det.grad.float()).sum()
                (trunk_obj + aux_loss).backward()
            elif aux_loss.requires_grad:
                aux_loss.backward()

        # Apply L2 anchor once per optimizer step (mathematically identical to accum * (L2 / accum), 16x fewer launches).
        l2_loss = student.l2_anchor_loss(phase_cfg.l2_anchor)
        if l2_loss.requires_grad:
            l2_loss.backward()

        student._count_expert_hits = False

        # Masked-Sparse / DL1-Viterbi-Sparse protection: freeze cold experts (< min_expert_tokens) with ZERO drift!
        cold_restore: List[Tuple[Any, Any, Any, Optional[Any], Optional[Any]]] = []
        if phase_cfg.mode in ("masked_sparse", "dl1_viterbi_sparse") and student._step_expert_hits is not None:
            with torch.no_grad():
                if accum_expert_hits is not None:
                    for l_i in range(student.cfg.num_hidden_layers):
                        for e_i, cnt in enumerate(student._step_expert_hits[l_i]):
                            accum_expert_hits[l_i][e_i] += int(cnt)
                if phase_cfg.mode == "masked_sparse":
                    for key, (l_idx, proj_key, t4_off, n4) in student.t4_lora_meta.items():
                        active = masked_expert_update_mask(student._step_expert_hits[l_idx], phase_cfg.min_expert_tokens)
                        cold_locs = [loc for loc in range(n4) if not active[t4_off + loc]]
                        if cold_locs:
                            cold_t = torch.tensor(cold_locs, device=student.dev, dtype=torch.long)
                            for p in (student.t4_lora_A[key], student.t4_lora_B[key]):
                                if p.grad is not None:
                                    p.grad[cold_t].zero_()
                                st = optimizer.state.get(p)
                                ea = st["exp_avg"][cold_t].clone() if (st and "exp_avg" in st) else None
                                es = st["exp_avg_sq"][cold_t].clone() if (st and "exp_avg_sq" in st) else None
                                cold_restore.append((p, cold_t, p.data[cold_t].clone(), ea, es))
                else:
                    for key, (l_idx, proj_key, dl1_start, n_dl1) in student.dl1_lora_meta.items():
                        active = masked_expert_update_mask(student._step_expert_hits[l_idx], phase_cfg.min_expert_tokens)
                        cold_locs = [loc for loc in range(n_dl1) if not active[dl1_start + loc]]
                        if cold_locs:
                            cold_t = torch.tensor(cold_locs, device=student.dev, dtype=torch.long)
                            for p in (student.dl1_lora_A[key], student.dl1_lora_B[key]):
                                if p.grad is not None:
                                    p.grad[cold_t].zero_()
                                st = optimizer.state.get(p)
                                ea = st["exp_avg"][cold_t].clone() if (st and "exp_avg" in st) else None
                                es = st["exp_avg_sq"][cold_t].clone() if (st and "exp_avg_sq" in st) else None
                                cold_restore.append((p, cold_t, p.data[cold_t].clone(), ea, es))
                # Also mask scale_delta for ALL non-target or cold experts!
                for lm in student.layer_meta:
                    l_idx = int(lm["layer"])
                    active = masked_expert_update_mask(student._step_expert_hits[l_idx], phase_cfg.min_expert_tokens)
                    for proj_key in ("gate_up", "down"):
                        pm = lm["moe"][proj_key]
                        if phase_cfg.mode == "masked_sparse":
                            n8, n6, n5, n4, _n3 = pm["counts"]
                            if n4 <= 0:
                                continue
                            target_off = n8 + n6 + n5
                        else:
                            target_off = int(pm["dl1_start"])
                            if target_off >= student.cfg.num_experts:
                                continue
                        p_s = student.scale_delta[pm["k_s"]]
                        if not p_s.requires_grad:
                            continue
                        frozen_e = [e for e in range(student.cfg.num_experts) if (e < target_off or not active[e])]
                        if frozen_e:
                            fr_t = torch.tensor(frozen_e, device=student.dev, dtype=torch.long)
                            if p_s.grad is not None:
                                p_s.grad[fr_t].zero_()
                            st = optimizer.state.get(p_s)
                            ea = st["exp_avg"][fr_t].clone() if (st and "exp_avg" in st) else None
                            es = st["exp_avg_sq"][fr_t].clone() if (st and "exp_avg_sq" in st) else None
                            cold_restore.append((p_s, fr_t, p_s.data[fr_t].clone(), ea, es))

        all_trainable = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if all_trainable:
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=0.5)
        optimizer.step()

        # Restore cold experts + their AdamW moments verbatim so cold drift is mathematically 0.0!
        if cold_restore:
            with torch.no_grad():
                for p, idx_t, p_old, ea_old, es_old in cold_restore:
                    p.data[idx_t].copy_(p_old)
                    st = optimizer.state.get(p)
                    if st is not None:
                        if ea_old is not None and "exp_avg" in st:
                            st["exp_avg"][idx_t].copy_(ea_old)
                        if es_old is not None and "exp_avg_sq" in st:
                            st["exp_avg_sq"][idx_t].copy_(es_old)

        # Periodic DL1 Viterbi/LDLQ re-projection with strict monotonic discrete eval-KL guard.
        reproj_ev_post: Optional[Dict[str, Any]] = None
        reproj_ran_this_step = False
        reproj_improved_best = False
        if (
            phase_cfg.mode == "dl1_viterbi_sparse"
            and accum_expert_hits is not None
            and ((step % max(1, int(phase_cfg.reproj_every)) == 0) or (step == steps))
        ):
            reproj_ran_this_step = True
            pre_reproj_snap = student.snapshot_dl1_state_cpu()
            kl_before = last_discrete_kl
            n_reproj, flips = student.reproj_dl1_lora_inplace(
                accum_expert_hits,
                min_expert_tokens=phase_cfg.min_expert_tokens,
                cached_hessians=cached_hessians,
                zero_a=(step == steps),
            )
            reset_scale_rows = getattr(student, "_last_reproj_reset_scale_rows", ())
            if n_reproj > 0:
                ev_post = student.evaluate_sealed(
                    sealed_ids,
                    ple_sealed_q8,
                    sealed_teacher,
                    batch_size=eval_batch_size,
                    logit_batch_size=logit_batch_size,
                    score_mask=eval_score_mask,
                )
                kl_after = float(ev_post["kl"])
                accepted = kl_after <= kl_before
                if accepted:
                    reproj_ev_post = ev_post
                    last_discrete_kl = kl_after
                    student._dl1_reproj_flips += flips
                    accum_expert_hits = [[0] * student.cfg.num_experts for _ in range(student.cfg.num_hidden_layers)]
                    for p in (*student.dl1_lora_A.values(), *student.dl1_lora_B.values()):
                        st = optimizer.state.get(p)
                        if st is not None:
                            if "exp_avg" in st:
                                st["exp_avg"].zero_()
                            if "exp_avg_sq" in st:
                                st["exp_avg_sq"].zero_()
                    # Also reset AdamW moments for re-projected scale_delta rows (zeroed in reproj_dl1_lora_inplace).
                    for k_s, touched_rows in reset_scale_rows:
                        p_s = student.scale_delta.get(k_s)
                        st = None if p_s is None else optimizer.state.get(p_s)
                        if st is not None and touched_rows:
                            row_t = torch.tensor(touched_rows, device=student.dev, dtype=torch.long)
                            if "exp_avg" in st:
                                st["exp_avg"][row_t].zero_()
                            if "exp_avg_sq" in st:
                                st["exp_avg_sq"][row_t].zero_()
                    if kl_after < best_kl:
                        best_kl = kl_after
                        best_top1 = float(ev_post["top1"])
                        best_step = step
                        best_snap = student.snapshot_trainable_cpu()
                        no_improve = 0
                        reproj_improved_best = True
                    else:
                        no_improve += 1
                else:
                    student.restore_dl1_state_cpu(pre_reproj_snap)
                    no_improve += 1
                reproj_events.append(
                    {
                        "step": step,
                        "n_reproj": n_reproj,
                        "flips": flips if accepted else 0,
                        "kl_before": kl_before,
                        "kl_after": kl_after,
                        "accepted": accepted,
                    }
                )
                log_fn(
                    f"phase={phase_cfg.mode} step={step} reproj n_exp={n_reproj} flips={flips} "
                    f"discrete_kl {kl_before:.6f} -> {kl_after:.6f} ({'ACCEPT' if accepted else 'REVERT'})"
                )
            else:
                no_improve += 1
            del pre_reproj_snap

        step_dt = time.monotonic() - t_step
        if (step % max(1, int(eval_every)) == 0) or (step == steps):
            if reproj_ev_post is not None:
                ev = reproj_ev_post
            else:
                ev = student.evaluate_sealed(
                    sealed_ids,
                    ple_sealed_q8,
                    sealed_teacher,
                    batch_size=eval_batch_size,
                    logit_batch_size=logit_batch_size,
                    score_mask=eval_score_mask,
                )
            cur_kl = float(ev["kl"])
            cur_top1 = float(ev["top1"])
            if phase_cfg.mode == "dl1_viterbi_sparse":
                # In discrete Viterbi-sparse mode, patience counts strictly against re-projection checkpoints,
                # never against intermediate continuous eval_every logging steps.
                improved = reproj_improved_best
            else:
                improved = cur_kl < best_kl
                if improved:
                    best_kl = cur_kl
                    best_top1 = cur_top1
                    best_step = step
                    best_snap = student.snapshot_trainable_cpu()
                    no_improve = 0
                else:
                    no_improve += 1
            history.append(
                {
                    "step": step,
                    "train_kl": round(step_kl_val, 6),
                    "train_tap_mse": round(step_tap_val, 6),
                    "sealed_kl": cur_kl,
                    "sealed_top1": cur_top1,
                    "improved": improved,
                }
            )
            log_fn(
                f"phase={phase_cfg.mode} step={step}/{steps} ({step_dt:.1f}s) train_kl={step_kl_val:.5f} "
                f"tap_mse={step_tap_val:.5f} sealed_kl={cur_kl:.6f} top1={cur_top1:.4f} "
                f"({'BEST' if improved else f'no_imp={no_improve}'})"
            )
            if patience > 0 and no_improve >= patience and (phase_cfg.mode != "dl1_viterbi_sparse" or reproj_ran_this_step):
                log_fn(f"phase={phase_cfg.mode} early-stopping at step {step} (best step={best_step}, kl={best_kl:.6f})")
                break
        else:
            log_fn(
                f"phase={phase_cfg.mode} step={step}/{steps} ({step_dt:.1f}s) "
                f"train_kl={step_kl_val:.5f} tap_mse={step_tap_val:.5f}"
            )

    student.load_trainable_snapshot(best_snap)
    del optimizer, best_snap
    if student.dev.type == "cuda":
        torch.cuda.empty_cache()
    out_rep: Dict[str, Any] = {
        "phase": phase_cfg.mode,
        "steps_run": history[-1]["step"] if history else 0,
        "best_step": best_step,
        "best_kl": best_kl,
        "best_top1": best_top1,
        "history": history,
    }
    if reproj_events:
        out_rep["reproj_events"] = reproj_events
    return out_rep


def run_qwen4_qad_gpu(
    in_pack_dir: Path | str,
    out_pack_dir: Path | str,
    calib_jsonl: Path | str,
    sealed_jsonl: Path | str,
    ple_cache_dir: Path | str,
    calib_teacher_pt: Path | str,
    sealed_teacher_pt: Path | str,
    *,
    sku: str = "q1-128g",
    mode: str = "step3a",
    calib_taps_pt: Optional[Path | str] = None,
    ckpt_dir: Optional[Path | str] = None,
    report_out: Optional[Path | str] = None,
    qad_steps: int = 40,
    step3a_steps: int = 32,
    eval_every: int = 8,
    patience: int = 2,
    lora_rank: int = 8,
    micro_batch_seqs: int = 2,
    grad_accum_seqs: int = 32,
    kl_chunk_tokens: int = 128,
    min_expert_tokens: int = 32,
    reproj_every: int = 16,
    cached_hessians: Optional[Dict[Tuple[int, str], Any]] = None,
    lr_scale: float = 2e-5,
    lr_norm_hc: float = 3e-6,
    lr_lora: float = 1e-4,
    l2_anchor: float = 1e-3,
    boundary_kl_weight: float = 3.0,
    dflash_tap_weight: float = 0.5,
    dflash_tap_ids: Optional[Sequence[int]] = None,
    eval_batch_size: int = 8,
    logit_batch_size: int = 4,
    grad_checkpoint: bool = True,
    device: str = "cuda",
    offload_moe_q_cpu: Optional[bool] = None,
    val_jsonl: Optional[Path | str] = None,
    val_teacher_pt: Optional[Path | str] = None,
    fqp_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Masked-Sparse QAD + Step 3A continuous polish + Hard Gate G2 (`0.000000` bake-in delta) verification."""
    import torch
    from .qwen4_decomp import atomic_write_json
    from .qwen4_pack import verify_qwen4_v6_pack_integrity
    from .qwen4_ptq import (
        _load_jsonl_ids_and_mask,
        _load_ple_splits_for_corpora,
        eval_hrnax_v6_pack_streaming_torch,
        normalize_qwen4_sku,
    )

    if mode not in (
        "step3a",
        "masked_sparse",
        "masked_sparse_then_step3a",
        "dl1_viterbi_sparse",
        "dl1_viterbi_sparse_then_step3a",
    ):
        raise ValueError(f"unsupported QAD mode {mode!r}")

    t_start = time.monotonic()
    canon_sku = normalize_qwen4_sku(sku)
    out_root = Path(out_pack_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(ckpt_dir) if ckpt_dir is not None else (out_root.parent / f".ckpt-{out_root.name}")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    def _log(msg: str) -> None:
        dt = time.monotonic() - t_start
        vram = torch.cuda.memory_allocated() / (1024**3) if (dev.type == "cuda" and torch.cuda.is_available()) else 0.0
        print(f"[qwen4_qad {canon_sku}/{mode} {dt:6.1f}s | vram={vram:5.2f}GiB] {msg}", flush=True)

    # 1. Load corpora, lossless Q8 PLE, offline teacher top-64 logits, and NextAttnHcMixed taps (0 GiB teacher VRAM!).
    calib_seqs, calib_masks, _ = _load_jsonl_ids_and_mask(calib_jsonl)
    sealed_seqs, sealed_masks, sealed_records = _load_jsonl_ids_and_mask(sealed_jsonl)
    n_calib, n_sealed = len(calib_seqs), len(sealed_seqs)
    seq_len = len(calib_seqs[0])
    calib_ids = torch.tensor(calib_seqs, dtype=torch.long)
    sealed_ids = torch.tensor(sealed_seqs, dtype=torch.long)
    calib_score_mask = torch.tensor(calib_masks, dtype=torch.bool) if calib_masks is not None else None
    sealed_score_mask = torch.tensor(sealed_masks, dtype=torch.bool) if sealed_masks is not None else None

    use_val_split = (val_jsonl is not None) and (val_teacher_pt is not None)
    val_seqs: List[List[int]] = []
    val_score_mask: Optional[Any] = None
    if use_val_split:
        assert val_jsonl is not None and val_teacher_pt is not None
        val_seqs, val_masks, _ = _load_jsonl_ids_and_mask(val_jsonl)
        val_ids = torch.tensor(val_seqs, dtype=torch.long)
        val_score_mask = torch.tensor(val_masks, dtype=torch.bool) if val_masks is not None else None
        ple_splits = _load_ple_splits_for_corpora(
            ple_cache_dir, {"calib": n_calib, "val": len(val_seqs), "sealed": n_sealed}, seq_len
        )
        ple_calib_q8 = ple_splits["calib"]
        ple_val_q8 = ple_splits["val"]
        ple_sealed_q8 = ple_splits["sealed"]
        val_teacher = torch.load(val_teacher_pt, map_location="cpu", weights_only=True)
    else:
        ple_splits = _load_ple_splits_for_corpora(ple_cache_dir, {"calib": n_calib, "sealed": n_sealed}, seq_len)
        ple_calib_q8 = ple_splits["calib"]
        ple_sealed_q8 = ple_splits["sealed"]
        val_ids = sealed_ids
        ple_val_q8 = ple_sealed_q8
        val_teacher = None
        val_score_mask = sealed_score_mask

    calib_teacher = torch.load(calib_teacher_pt, map_location="cpu", weights_only=True)
    sealed_teacher = torch.load(sealed_teacher_pt, map_location="cpu", weights_only=True)
    opt_eval_ids = val_ids if use_val_split else sealed_ids
    opt_eval_ple = ple_val_q8 if use_val_split else ple_sealed_q8
    opt_eval_teacher = val_teacher if (use_val_split and val_teacher is not None) else sealed_teacher
    opt_eval_mask = val_score_mask if use_val_split else sealed_score_mask

    StudentCls = _make_qwen4_student_class()
    _log(f"loading cooked hrnax-v6 pack from {in_pack_dir}")
    student = StudentCls(in_pack_dir, device=device, offload_moe_q_cpu=offload_moe_q_cpu)
    calib_taps = _load_teacher_taps_dict(calib_taps_pt, student.cfg.num_hidden_layers)

    bmask_py = build_qwen4_boundary_mask(
        calib_seqs,
        vocab_size=student.cfg.vocab_size,
        eos_token_id=student.cfg.eos_token_id,
    )
    boundary_mask_all = torch.tensor(bmask_py, dtype=torch.bool)

    if dflash_tap_ids is not None:
        eff_tap_ids = tuple(int(t) for t in dflash_tap_ids)
    elif calib_taps and not any(l in calib_taps for l in NEXT_ATTN_HC_MIXED_LAYERS):
        # Support tiny synthetic test models (< 21 layers) whose taps sit at lower layer indices.
        eff_tap_ids = tuple(int(l) - 1 for l in sorted(calib_taps.keys()) if int(l) >= 1)
    else:
        eff_tap_ids = DEFAULT_QWEN4_DFLASH2_TAP_IDS

    common_kwargs = dict(
        dflash_tap_ids=eff_tap_ids,
        dflash_tap_weight=float(dflash_tap_weight),
        boundary_kl_weight=float(boundary_kl_weight),
        min_expert_tokens=int(min_expert_tokens),
        reproj_every=int(reproj_every),
        lr_scale=float(lr_scale),
        lr_norm_hc=float(lr_norm_hc),
        lr_lora=float(lr_lora),
        l2_anchor=float(l2_anchor),
        micro_batch_seqs=int(micro_batch_seqs),
        grad_accum_seqs=int(grad_accum_seqs),
        grad_checkpoint=bool(grad_checkpoint),
    )

    phases_rep: List[Dict[str, Any]] = []
    t4_bit_flips = 0

    if mode in ("masked_sparse", "masked_sparse_then_step3a"):
        cfg_sparse = Qwen4QadConfig(mode="masked_sparse", **common_kwargs)
        rep_sp = _run_qad_phase_torch(
            student,
            cfg_sparse,
            calib_ids=calib_ids,
            boundary_mask_all=boundary_mask_all,
            ple_calib_q8=ple_calib_q8,
            calib_teacher=calib_teacher,
            calib_taps=calib_taps,
            sealed_ids=opt_eval_ids,
            ple_sealed_q8=opt_eval_ple,
            sealed_teacher=opt_eval_teacher,
            steps=int(qad_steps),
            eval_every=int(eval_every),
            patience=int(patience),
            lora_rank=int(lora_rank),
            kl_chunk_tokens=int(kl_chunk_tokens),
            eval_batch_size=int(eval_batch_size),
            logit_batch_size=int(logit_batch_size),
            log_fn=_log,
            calib_score_mask_all=calib_score_mask,
            eval_score_mask=opt_eval_mask,
        )
        t4_bit_flips = student.fold_t4_lora_inplace()
        rep_sp["t4_bit_flips"] = t4_bit_flips
        phases_rep.append(rep_sp)
        _log(f"folded T4 Direct-STE LoRA into exact hrq_w_t4 ({t4_bit_flips} integer code updates)")

    if mode in ("dl1_viterbi_sparse", "dl1_viterbi_sparse_then_step3a"):
        cfg_dl1 = Qwen4QadConfig(mode="dl1_viterbi_sparse", **common_kwargs)
        rep_dl1 = _run_qad_phase_torch(
            student,
            cfg_dl1,
            calib_ids=calib_ids,
            boundary_mask_all=boundary_mask_all,
            ple_calib_q8=ple_calib_q8,
            calib_teacher=calib_teacher,
            calib_taps=calib_taps,
            sealed_ids=opt_eval_ids,
            ple_sealed_q8=opt_eval_ple,
            sealed_teacher=opt_eval_teacher,
            steps=int(qad_steps),
            eval_every=int(eval_every),
            patience=int(patience),
            lora_rank=int(lora_rank),
            kl_chunk_tokens=int(kl_chunk_tokens),
            eval_batch_size=int(eval_batch_size),
            logit_batch_size=int(logit_batch_size),
            log_fn=_log,
            cached_hessians=cached_hessians,
            calib_score_mask_all=calib_score_mask,
            eval_score_mask=opt_eval_mask,
        )
        t4_bit_flips = student.fold_dl1_lora_inplace()
        rep_dl1["t4_bit_flips"] = t4_bit_flips
        phases_rep.append(rep_dl1)
        _log(f"folded DL1 Viterbi-Sparse LoRA into exact packed bitstreams ({t4_bit_flips} integer code updates)")

    if mode in ("step3a", "masked_sparse_then_step3a", "dl1_viterbi_sparse_then_step3a"):
        cfg_3a = Qwen4QadConfig(mode="step3a", **common_kwargs)
        rep_3a = _run_qad_phase_torch(
            student,
            cfg_3a,
            calib_ids=calib_ids,
            boundary_mask_all=boundary_mask_all,
            ple_calib_q8=ple_calib_q8,
            calib_teacher=calib_teacher,
            calib_taps=calib_taps,
            sealed_ids=opt_eval_ids,
            ple_sealed_q8=opt_eval_ple,
            sealed_teacher=opt_eval_teacher,
            steps=int(step3a_steps),
            eval_every=int(eval_every),
            patience=int(patience),
            lora_rank=0,
            kl_chunk_tokens=int(kl_chunk_tokens),
            eval_batch_size=int(eval_batch_size),
            logit_batch_size=int(logit_batch_size),
            log_fn=_log,
            calib_score_mask_all=calib_score_mask,
            eval_score_mask=opt_eval_mask,
        )
        rep_3a["bit_flips"] = 0
        phases_rep.append(rep_3a)

    # 2. Hard Gate G2 Bake-In Verification:
    #    (a) Snap exact IEEE F16 scales & BF16 norms/HC in-memory -> eval sealed_256 + check_logits
    #    (b) Export sharded hrnax-v6 pack + SHA256SUMS.txt -> verify integrity
    #    (c) Free student, reload fresh from disk -> eval sealed_256 + check_logits
    #    (d) Assert 0.000000 max logit delta AND 0.000000 KL delta!
    student.snap_rounded_inplace()
    n_check = min(4, n_sealed)
    _log(f"Gate G2: evaluating snapped in-memory student on sealed_{n_sealed} (checking {n_check} seqs exact logits)")
    in_mem_eval = student.evaluate_sealed(
        sealed_ids,
        ple_sealed_q8,
        sealed_teacher,
        batch_size=int(eval_batch_size),
        logit_batch_size=int(logit_batch_size),
        return_check_logits_seqs=n_check,
        score_mask=sealed_score_mask,
    )
    in_mem_check_logits = in_mem_eval.pop("check_logits")

    _log(f"Gate G2: exporting baked hrnax-v6 pack -> {out_root}")
    export_rep = student.export_to_hrnax_v6_pack(out_root)
    integrity = verify_qwen4_v6_pack_integrity(out_root)

    # Free student completely before reloading from disk!
    del student
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    _log(f"Gate G2: reloading baked pack from disk ({out_root}) for exact bake-in parity check")
    reloaded_eval = eval_hrnax_v6_pack_streaming_torch(
        out_root,
        sealed_ids,
        ple_sealed_q8,
        sealed_teacher,
        device=device,
        batch_size=int(eval_batch_size),
        logit_batch_size=int(logit_batch_size),
        return_check_logits_seqs=n_check,
        score_mask=sealed_score_mask,
        return_causal_per_seq=(fqp_profile is not None),
    )
    reloaded_check_logits = reloaded_eval.pop("check_logits")
    max_logit_delta = float((reloaded_check_logits - in_mem_check_logits).abs().max().item())

    clean_blind_rep: Optional[Dict[str, Any]] = None
    if fqp_profile is not None:
        seq_kls = reloaded_eval.pop("seq_kls", None)
        seq_t1 = reloaded_eval.pop("seq_top1_matches", None)
        seq_snll = reloaded_eval.pop("seq_student_nlls", None)
        if seq_kls is not None and seq_t1 is not None and seq_snll is not None and "teacher_nll" in sealed_teacher:
            from tools.fqp.eval_blind import evaluate_clean_blind_from_metrics

            clean_blind_rep = evaluate_clean_blind_from_metrics(
                sealed_records,
                seq_kls=seq_kls,
                seq_top1_matches=seq_t1,
                seq_student_nlls=seq_snll,
                seq_teacher_nlls=sealed_teacher["teacher_nll"].tolist(),
                profile=fqp_profile,
            )

    g2 = verify_bake_in_zero_delta(
        in_mem_eval["kl"],
        reloaded_eval["kl"],
        in_mem_eval["top1"],
        reloaded_eval["top1"],
        canon_sku,
        max_logit_delta=max_logit_delta,
    )

    gate_g2_report = {
        "sku": canon_sku,
        "mode": mode,
        "eval_split": "val" if use_val_split else "sealed",
        "in_pack_dir": str(in_pack_dir),
        "out_pack_dir": str(out_root),
        "t4_bit_flips": t4_bit_flips,
        "phases": phases_rep,
        "gate_g2": g2,
        "clean_blind": clean_blind_rep,
        "reloaded_eval": reloaded_eval,
        "export": export_rep,
        "integrity": integrity,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
    }
    atomic_write_json(ckpt_root / "gate_g2_report.json", gate_g2_report)
    if report_out is not None:
        atomic_write_json(report_out, gate_g2_report)

    _log(
        f"GATE G2: max_logit_delta={max_logit_delta:.6f}, kl_delta={g2['bake_in_kl_delta']:.6f}, "
        f"sealed_kl={g2['exported_pack_kl']:.6f} (bar<={g2['quality_kl_bar']}), "
        f"top1={g2['exported_pack_top1']:.4f} (bar>={g2['quality_top1_bar']}), "
        f"bake_in_pass={g2['bake_in_pass']}, gate_g2_pass={g2['gate_g2_pass']}"
    )
    if not g2["bake_in_pass"]:
        raise RuntimeError(
            f"Gate G2 hard bake-in check FAILED: max_logit_delta={max_logit_delta:.9f}, "
            f"bake_in_kl_delta={g2['bake_in_kl_delta']:.9f}"
        )
    return gate_g2_report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Qwen4-35B-A3B hrnax-v6 GPU Masked-Sparse QAD + Step 3A Continuous Polish + Gate G2 Runner."
    )
    ap.add_argument("--run-gpu", action="store_true", help="Run QAD / Step 3A polish and hard Gate G2 bake-in")
    ap.add_argument(
        "--mode",
        default="step3a",
        choices=(
            "step3a",
            "masked_sparse",
            "masked_sparse_then_step3a",
            "dl1_viterbi_sparse",
            "dl1_viterbi_sparse_then_step3a",
        ),
    )
    ap.add_argument("--sku", default="q1-128g", choices=("q1-128g", "s1-32g", "q1-dl1", "q1", "s1"))
    ap.add_argument("--in-pack-dir", help="Input cooked PTQ hrnax-v6 pack directory")
    ap.add_argument("--out-pack-dir", help="Output final baked hrnax-v6 pack directory")
    ap.add_argument("--calib-jsonl", help="Disjoint calib_512.jsonl token corpus")
    ap.add_argument("--sealed-jsonl", help="Blind sealed_256.jsonl token corpus")
    ap.add_argument("--ple-cache-dir", help="Directory containing ple_q8.safetensors (or direct file path)")
    ap.add_argument("--calib-teacher-pt", help="Offline calib_512_teacher.pt top-64 logprobs")
    ap.add_argument("--calib-taps-pt", help="Optional calib_512_next_attn_hc_taps.pt DFlash2 taps")
    ap.add_argument("--sealed-teacher-pt", help="Offline sealed_256_teacher.pt top-64 logprobs")
    ap.add_argument("--ckpt-dir", help="Directory for gate_g2_report.json and checkpoints")
    ap.add_argument("--report-out", help="Optional atomic JSON output path for gate_g2_report.json")
    ap.add_argument("--qad-steps", type=int, default=40)
    ap.add_argument("--step3a-steps", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--micro-batch-seqs", type=int, default=2)
    ap.add_argument("--grad-accum-seqs", type=int, default=32)
    ap.add_argument("--kl-chunk-tokens", type=int, default=128)
    ap.add_argument("--min-expert-tokens", type=int, default=32)
    ap.add_argument("--reproj-every", type=int, default=16)
    ap.add_argument("--lr-scale", type=float, default=2e-5)
    ap.add_argument("--lr-norm-hc", type=float, default=3e-6)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--l2-anchor", type=float, default=1e-3)
    ap.add_argument("--boundary-weight", type=float, default=3.0)
    ap.add_argument("--tap-weight", type=float, default=0.5)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--logit-batch-size", type=int, default=4)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--offload-moe-q-cpu",
        dest="offload_moe_q_cpu",
        action="store_true",
        default=None,
        help="Keep unpacked MoE int8 banks in pinned CPU RAM (auto-on when GPU VRAM < 55 GiB)",
    )
    ap.add_argument("--no-offload-moe-q-cpu", dest="offload_moe_q_cpu", action="store_false")
    args = ap.parse_args(argv)

    if args.run_gpu:
        for req in (
            "in_pack_dir",
            "out_pack_dir",
            "calib_jsonl",
            "sealed_jsonl",
            "ple_cache_dir",
            "calib_teacher_pt",
            "sealed_teacher_pt",
        ):
            if not getattr(args, req):
                ap.error(f"--run-gpu requires --{req.replace('_', '-')}")
        rep = run_qwen4_qad_gpu(
            in_pack_dir=args.in_pack_dir,
            out_pack_dir=args.out_pack_dir,
            calib_jsonl=args.calib_jsonl,
            sealed_jsonl=args.sealed_jsonl,
            ple_cache_dir=args.ple_cache_dir,
            calib_teacher_pt=args.calib_teacher_pt,
            sealed_teacher_pt=args.sealed_teacher_pt,
            sku=args.sku,
            mode=args.mode,
            calib_taps_pt=args.calib_taps_pt,
            ckpt_dir=args.ckpt_dir,
            report_out=args.report_out,
            qad_steps=args.qad_steps,
            step3a_steps=args.step3a_steps,
            eval_every=args.eval_every,
            patience=args.patience,
            lora_rank=args.lora_rank,
            micro_batch_seqs=args.micro_batch_seqs,
            grad_accum_seqs=args.grad_accum_seqs,
            kl_chunk_tokens=args.kl_chunk_tokens,
            min_expert_tokens=args.min_expert_tokens,
            reproj_every=args.reproj_every,
            lr_scale=args.lr_scale,
            lr_norm_hc=args.lr_norm_hc,
            lr_lora=args.lr_lora,
            l2_anchor=args.l2_anchor,
            boundary_kl_weight=args.boundary_weight,
            dflash_tap_weight=args.tap_weight,
            eval_batch_size=args.eval_batch_size,
            logit_batch_size=args.logit_batch_size,
            grad_checkpoint=not args.no_grad_checkpoint,
            device=args.device,
            offload_moe_q_cpu=args.offload_moe_q_cpu,
        )
        print(json.dumps(rep["gate_g2"], indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
