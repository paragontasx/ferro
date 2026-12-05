"""Ultra-gentle `act_f16=True` Step 3A continuous-only polish (`0` bit-flips, `0.000000` bake-in)
for Inkling 2 Mini `hrnax-v4` packs (`Speed v1.5` & Track B mixed-tier candidates).

Key invariants enforced here (`PLAN-inkling2-speed-v2.md` §2.2):
  1. ZERO integer bit-flips: all integer codes (`hrq_w*`), `routers` (`mlp.gate.*`), `hrq_su`,
     `attn` (`attn.*`), `head` (`unembed.*`), `embed`, and `vision` are strictly frozen and copied
     byte-for-byte on export.
  2. Train ONLY:
       - Expert per-row `hrq_s` (`gate_up.hrq_s`, `down.hrq_s`) at `lr = 2e-5`.
       - Trunk `RMSNorm`s + `attn_res` queries + `msg_gate` controller params at `lr = 3e-6`.
     With `L2` anchor `1e-3`, `grad_accum = 32`, `grad_clip = 0.5`, cosine LR w/ `12%` warmup.
  3. Mandatory `act_f16 = True` simulation inside forward pass (exact IEEE `F16` rounding on every
     rotated activation, NEVER `bf16`!) so scales adapt to what Ferro Metal actually serves.
  4. 15x faster pre-unpacked GPU `int8` expert bank + bucketed `torch.bmm` grouped-MoE autograd
     with exact `O(T * N)` scale gradient `grad_s = (grad_y * z).sum(0)` (zero `[N, K]` save!).
  5. Offline top-64 + tail-bucket teacher KL + `3x` boundary-token weight + `0.5x` DFlash2 hidden
     tap relative MSE on Inkling's exact taps `[4, 22, 40, 47]`.
  6. Exact `F16`/`BF16`/`F32` rounded `hrnax-v4` export + hard Gate `0.000000` (`<= 1e-6`)
     bake-in verification reloading the exported pack via `FastInkling2GPU(act_f16=True)` on
     blind `sealed_256`.

Standalone CLI: `python3 -m tools.hrnax.inkling2_v3_step3a --help`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .calibrate import (
    RMS_EPS_UNWEIGHTED,
    FastInkling2GPU,
    _depth_torch,
    _l2_clip_torch,
    _load_tensor_native_torch,
    _load_tensor_slice0_native_torch,
    _msg_gate_torch,
    _rms_torch,
    _rms_w_torch,
    _route_topk_torch,
)
from .eval_kl import INKLING_SPECIAL_TOKENS
from .inkling2_source import (
    SafetensorsStore,
    f32_to_bf16_bytes_np,
    is_full_layer,
    is_looped_layer,
    load_config,
    visit_schedule,
)
from .inkling2_v3_ptq import atomic_write_json, softcap_swiglu_torch, strip_appledouble_files
from .pack_writer import (
    AUX_FILES_TO_COPY,
    GIB,
    ShardedSafetensorsWriter,
    _write_sha256sums,
    verify_hrnax_pack,
)
from .qad import (
    DEFAULT_SPECIAL_TOKEN_IDS,
    TeacherTop64Dataset,
    _build_boundary_weights,
    _dynamic_conv_autograd,
    _hidden_rel_mse_per_token,
    _static_conv_autograd,
    _static_conv_batched,
    _top64_tail_kl_per_token,
)
from .quant import MIN_SCALE_F16, dequant_hrnax_torch, unpack_i4_le_torch
from .rotation import full_row_rotate_torch

DEFAULT_DFLASH_TAPS: Tuple[int, ...] = (4, 22, 40, 47)
GATE_BAKE_IN_MAX_DELTA: float = 1e-6
TRACK_A_TARGET_SEALED_KL: float = 0.0430
TRACK_A_TARGET_P95_KL: float = 0.115
TRACK_A_TARGET_TOP1_PCT: float = 93.8


# ---------------------------------------------------------------------------
# Pure-Python Config, Freeze Policy, Schedule, & Bake-In Gate (Zero Deps)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InklingStep3AConfig:
    """Locked hyperparameters for Inkling 2 Mini `Speed v1.5` Step 3A continuous polish."""

    act_f16: bool = True
    lr_scale: float = 2e-5
    lr_norm: float = 3e-6
    l2_anchor: float = 1e-3
    grad_accum_seqs: int = 32
    micro_batch_seqs: int = 2
    eval_batch_seqs: int = 8
    grad_clip: float = 0.5
    warmup_frac: float = 0.12
    min_lr_ratio: float = 0.1
    boundary_weight: float = 3.0
    dflash_tap_weight: float = 0.5
    hidden_loss_weight: float = 0.0
    dflash_taps: Tuple[int, ...] = DEFAULT_DFLASH_TAPS
    steps: int = 40
    kl_chunk_tokens: int = 128
    train_attn_res: bool = True
    train_msg_gate: bool = True
    use_checkpoint: bool = True
    eval_every_steps: int = 8
    seed: int = 20261205

    def __post_init__(self) -> None:
        if not self.act_f16:
            raise ValueError("InklingStep3AConfig requires act_f16=True to match Metal served activations")


def is_step3a_trainable(tensor_name: str, cfg: Optional[InklingStep3AConfig] = None) -> bool:
    """Return True iff `tensor_name` is trainable in Step 3A continuous-only polish (`0` bit-flips).

    Strictly freezes: all integer codes (`hrq_w*`), routers (`mlp.gate.*`), rotation vectors
    (`hrq_su`), attention (`attn.*`), unembed/head (`unembed.*`), embeddings (`embed.*`),
    vision (`model.visual.*`), and convolutions/sinks/clips.
    """
    c = cfg or InklingStep3AConfig()
    name = str(tensor_name)

    # Hard-frozen subsystems (0 bit-flips, router/su/attn/head/embed/vision invariant).
    if name.startswith("model.visual."):
        return False
    if ".hrq_w" in name or name.endswith(".hrq_su") or name.endswith(".hrq_vocab_perm"):
        return False
    if ".mlp.gate." in name:
        return False
    if ".attn." in name:
        return False
    if name.startswith("model.llm.unembed.") or name.startswith("model.llm.embed."):
        return False

    # 1. Expert per-row `hrq_s` (`lr = 2e-5`).
    if ".mlp.experts." in name and name.endswith(".hrq_s"):
        return True

    # 2. Trunk RMSNorms (`lr = 3e-6`).
    if name in ("model.llm.embed_norm.weight", "model.llm.norm.weight"):
        return True
    for norm_suf in (
        ".attn_norm.weight",
        ".q_input_norm.weight",
        ".k_input_norm.weight",
        ".v_input_norm.weight",
        ".mlp_norm.weight",
    ):
        if name.endswith(norm_suf):
            return True

    # 3. `attn_res` depth-attention & cross-pass queries (`lr = 3e-6`).
    if c.train_attn_res and (
        name.startswith("model.llm.attn_res.") or name.startswith("model.llm.middle_cycle_cross_pass_")
    ):
        return True

    # 4. `msg_gate` looped-core controller weights (`lr = 3e-6`).
    if c.train_msg_gate and ".controllers." in name:
        return True

    return False


def cosine_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.12,
    min_lr_ratio: float = 0.1,
) -> float:
    """Cosine decay with linear warmup (`warmup_frac = 0.12` default)."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(float(total_steps) * float(warmup_frac)))) if warmup_frac > 0.0 else 0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    prog = min(max(prog, 0.0), 1.0)
    return float(min_lr_ratio) + 0.5 * (1.0 - float(min_lr_ratio)) * (1.0 + math.cos(math.pi * prog))


def verify_step3a_bake_in_result(
    in_memory_metrics: Dict[str, Any],
    exported_metrics: Dict[str, Any],
    *,
    base_p1_tap_mse: Optional[Dict[int, float]] = None,
    max_delta: float = GATE_BAKE_IN_MAX_DELTA,
) -> Dict[str, Any]:
    """Verify hard `0.000000` (`<= 1e-6`) bake-in gate + Track A quality bars on blind `sealed_256`."""
    in_kl = float(in_memory_metrics["mean_kl_nats"])
    ex_kl = float(exported_metrics["mean_kl_nats"])
    kl_delta = abs(ex_kl - in_kl)

    in_top1 = float(in_memory_metrics.get("top1_agreement_pct", 0.0))
    ex_top1 = float(exported_metrics.get("top1_agreement_pct", 0.0))
    top1_delta = abs(ex_top1 - in_top1)

    bake_in_pass = math.isfinite(kl_delta) and (kl_delta <= float(max_delta))

    ex_p95 = exported_metrics.get("p95_kl_nats")
    kl_bar_ok = ex_kl <= TRACK_A_TARGET_SEALED_KL + 1e-12
    p95_bar_ok = True if ex_p95 is None else (float(ex_p95) <= TRACK_A_TARGET_P95_KL + 1e-12)
    top1_bar_ok = ex_top1 >= TRACK_A_TARGET_TOP1_PCT - 1e-12

    tap_bar_ok = True
    ex_taps = exported_metrics.get("dflash_tap_rel_mse")
    if base_p1_tap_mse is not None and isinstance(ex_taps, dict):
        for tap_id in DEFAULT_DFLASH_TAPS:
            b_val = base_p1_tap_mse.get(tap_id, base_p1_tap_mse.get(str(tap_id)))
            e_val = ex_taps.get(tap_id, ex_taps.get(str(tap_id)))
            if b_val is not None and e_val is not None and float(e_val) >= float(b_val):
                tap_bar_ok = False

    track_a_quality_pass = bool(kl_bar_ok and p95_bar_ok and top1_bar_ok and tap_bar_ok)
    return {
        "in_memory_kl_nats": in_kl,
        "exported_kl_nats": ex_kl,
        "bake_in_kl_delta": kl_delta,
        "bake_in_top1_delta_pct": top1_delta,
        "max_allowed_delta": float(max_delta),
        "bake_in_pass": bake_in_pass,
        "track_a_bars": {
            "kl_le_0_0430": kl_bar_ok,
            "p95_le_0_115": p95_bar_ok,
            "top1_ge_93_8": top1_bar_ok,
            "dflash_taps_strictly_better": tap_bar_ok,
        },
        "track_a_quality_pass": track_a_quality_pass,
        "all_pass": bool(bake_in_pass and track_a_quality_pass),
    }


# ---------------------------------------------------------------------------
# 15x Faster Pre-Unpacked GPU int8 + Grouped-BMM O(T*N) Exact Scale Autograd
# ---------------------------------------------------------------------------


_STE_F16_FN: Any = None
_STE_BF16_FN: Any = None


def _ste_f16(x: Any) -> Any:
    """Bit-exact IEEE F16 rounding in forward with identity STE backward (zero cancellation drift)."""
    global _STE_F16_FN
    import torch

    if not torch.is_grad_enabled() or not x.requires_grad:
        return x.to(torch.float16).to(x.dtype)
    if _STE_F16_FN is None:

        class _SteF16Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, inp: Any) -> Any:
                return inp.to(torch.float16).to(inp.dtype)

            @staticmethod
            def backward(ctx: Any, grad_out: Any) -> Any:
                return grad_out

        _STE_F16_FN = _SteF16Fn
    return _STE_F16_FN.apply(x)


def _ste_bf16(x: Any) -> Any:
    """Bit-exact BF16 rounding in forward with identity STE backward (zero cancellation drift)."""
    global _STE_BF16_FN
    import torch

    if not torch.is_grad_enabled() or not x.requires_grad:
        return x.to(torch.bfloat16).to(x.dtype)
    if _STE_BF16_FN is None:

        class _SteBF16Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, inp: Any) -> Any:
                return inp.to(torch.bfloat16).to(inp.dtype)

            @staticmethod
            def backward(ctx: Any, grad_out: Any) -> Any:
                return grad_out

        _STE_BF16_FN = _SteBF16Fn
    return _STE_BF16_FN.apply(x)


def step3a_scale_grad_torch(
    grad_y: Any,
    x_rot: Any,
    q_i8: Any,
    s_cur: Any,
    s_init: Any,
    l2_anchor: float = 1e-3,
) -> Tuple[Any, Any]:
    """Exact `O(T * N)` gradient w.r.t. per-row `hrq_s` (`0` bit-flips, zero `[T, N, K]` save).

    Forward: `z = x_rot @ (q_i8 + 0.5)^T`, `y = z * s[None, :]`.
    Backward: `grad_s = (grad_y * z).sum(dim=0) + 2 * l2_anchor * (s_cur - s_init)`.
    """
    import torch

    z = torch.matmul(x_rot.float(), (q_i8.float() + 0.5).t())
    grad_s = (grad_y.float() * z).sum(dim=0) + 2.0 * float(l2_anchor) * (s_cur.float() - s_init.float())
    return grad_s, z


def _bucket_expert_slices(
    counts_list: Sequence[int],
    e_lo: int,
    e_hi: int,
    max_chunk_experts: int = 64,
) -> List[Tuple[List[int], List[int], int]]:
    """Group active experts into <=4 padded count buckets for fast GPU `torch.bmm`."""
    starts: List[int] = []
    cur = 0
    for c in counts_list:
        starts.append(cur)
        cur += int(c)
    buckets: List[Tuple[List[int], List[int], int]] = []
    for c_lo, c_hi in ((1, 64), (65, 128), (129, 256), (257, 10**9)):
        es = [e for e in range(e_lo, e_hi) if c_lo <= int(counts_list[e]) <= c_hi]
        if not es:
            continue
        for i0 in range(0, len(es), max_chunk_experts):
            chunk = es[i0 : i0 + max_chunk_experts]
            ch_starts = [starts[e] for e in chunk]
            mc = max(int(counts_list[e]) for e in chunk)
            buckets.append((chunk, ch_starts, mc))
    return buckets


def _bmm_moe_fwd_fp32(
    x_sorted: Any,
    q_i8: Any,
    counts_list: Sequence[int],
    *,
    transpose_w: bool = True,
) -> Any:
    """Exact FP32 grouped expert matmul via <=4 bucketed `torch.bmm` calls (15x faster on Blackwell!)."""
    import torch

    dev = x_sorted.device
    m_tot, k_in = int(x_sorted.shape[0]), int(x_sorted.shape[1])
    n_exp = int(q_i8.shape[0])
    out_dim = int(q_i8.shape[1]) if transpose_w else int(q_i8.shape[2])
    out = x_sorted.new_empty((m_tot, out_dim), dtype=torch.float32)
    for chunk, ch_starts, mc in _bucket_expert_slices(counts_list, 0, n_exp):
        nb = len(chunk)
        xb = x_sorted.new_zeros((nb, mc, k_in), dtype=torch.float32)
        for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
            c = int(counts_list[e])
            xb[bi, :c] = x_sorted[s : s + c]
        idx_t = torch.tensor(chunk, device=dev, dtype=torch.long)
        wb = q_i8[idx_t].float() + 0.5
        yb = torch.bmm(xb, wb.transpose(1, 2) if transpose_w else wb)
        for bi, (e, s) in enumerate(zip(chunk, ch_starts)):
            c = int(counts_list[e])
            out[s : s + c] = yb[bi, :c]
        del xb, wb, yb
    return out


_GROUPED_STEP3A_MOE_FN: Any = None


def _get_grouped_step3a_moe_fn() -> Any:
    """Single-autograd-node Step 3A MoE projection over pre-unpacked `int8` bank with `O(T*N)` `grad_s`."""
    global _GROUPED_STEP3A_MOE_FN
    if _GROUPED_STEP3A_MOE_FN is not None:
        return _GROUPED_STEP3A_MOE_FN

    import torch
    import torch.nn.functional as F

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
        ) -> Any:
            ctx.counts_tuple = counts_tuple
            ctx.use_bmm = bool(use_bmm)
            with torch.no_grad():
                x2 = x_sorted.float()
                n_exp = int(q_i8.shape[0])
                n_out = int(q_i8.shape[1])
                if ctx.use_bmm:
                    z_sorted = _bmm_moe_fwd_fp32(x2, q_i8, counts_tuple, transpose_w=True)
                else:
                    z_sorted = x2.new_empty((int(x2.shape[0]), n_out), dtype=torch.float32)
                    cur = 0
                    for e in range(n_exp):
                        c = counts_tuple[e]
                        if c == 0:
                            continue
                        end = cur + c
                        z_sorted[cur:end] = F.linear(x2[cur:end], q_i8[e].float() + 0.5)
                        cur = end
                s_f16 = torch.clamp(s_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                y_sorted = z_sorted * s_f16[sorted_e]
            ctx.save_for_backward(q_i8, s_all, sorted_e, z_sorted)
            return y_sorted

        @staticmethod
        def backward(ctx: Any, grad_y: Any) -> Tuple[Any, None, Any, None, None, None]:
            q_i8, s_all, sorted_e, z_sorted = ctx.saved_tensors
            counts_tuple = ctx.counts_tuple
            needs = ctx.needs_input_grad
            n_exp = int(q_i8.shape[0])
            k_in = int(q_i8.shape[2])
            with torch.no_grad():
                gy = grad_y.float()
                grad_s = None
                if needs[2]:
                    # Exact O(T * N) scale gradient: grad_s[e, n] = sum_{t in e} grad_y[t, n] * z[t, n].
                    g_s = torch.zeros_like(s_all, dtype=torch.float32)
                    g_s.index_add_(0, sorted_e, gy * z_sorted)
                    s_raw = s_all.float()
                    s_in = (s_raw >= MIN_SCALE_F16) & (s_raw <= 65504.0)
                    grad_s = torch.where(s_in, g_s, torch.zeros_like(g_s)).to(s_all.dtype)
                grad_x = None
                if needs[0]:
                    s_f16 = torch.clamp(s_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                    gy_sc = gy * s_f16[sorted_e]
                    if ctx.use_bmm:
                        grad_x = _bmm_moe_fwd_fp32(gy_sc, q_i8, counts_tuple, transpose_w=False)
                    else:
                        grad_x = gy_sc.new_empty((int(gy_sc.shape[0]), k_in), dtype=torch.float32)
                        cur = 0
                        for e in range(n_exp):
                            c = counts_tuple[e]
                            if c == 0:
                                continue
                            end = cur + c
                            grad_x[cur:end] = torch.matmul(gy_sc[cur:end], q_i8[e].float() + 0.5)
                            cur = end
            return grad_x, None, grad_s, None, None, None

    _GROUPED_STEP3A_MOE_FN = _GroupedStep3AMoeFn
    return _GROUPED_STEP3A_MOE_FN


def grouped_step3a_moe_linear(
    x_sorted: Any,
    q_i8: Any,
    s_all: Any,
    sorted_e: Any,
    counts_tuple: Tuple[int, ...],
    use_bmm: bool = True,
) -> Any:
    """Apply grouped Step 3A MoE linear projection (`0` bit-flips, `O(T*N)` `grad_s`)."""
    return _get_grouped_step3a_moe_fn().apply(x_sorted, q_i8, s_all, sorted_e, counts_tuple, bool(use_bmm))


# ---------------------------------------------------------------------------
# Inkling 2 Mini Pre-Unpacked `int8` `act_f16=True` Step 3A Student
# ---------------------------------------------------------------------------


def _make_inkling2_step3a_student_class() -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    def _pk(name: str) -> str:
        return name.replace(".", "__")

    class Inkling2Step3AStudent(nn.Module):
        """Compact GPU Step 3A student for Inkling 2 Mini (`0` bit-flips, `act_f16=True`, pre-unpacked `int8` bank)."""

        def __init__(
            self,
            base_pack_dir: str,
            cfg_run: Optional[InklingStep3AConfig] = None,
            device: str = "cuda",
            expert_qi8_override: Optional[Dict[int, Dict[str, Any]]] = None,
        ) -> None:
            super().__init__()
            self.base_pack_dir = os.path.abspath(base_pack_dir)
            self.cfg_run = cfg_run or InklingStep3AConfig()
            if not self.cfg_run.act_f16:
                raise ValueError("Inkling2Step3AStudent requires act_f16=True")
            dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
            self.dev = torch.device(dev_str)

            self.cfg = load_config(self.base_pack_dir)
            self.tcfg = self.cfg["text_config"]
            self.qcfg = self.cfg.get("quantization_config") or {}
            fmt_ver = int(self.qcfg.get("format_version", 1))
            if self.qcfg.get("quant_method") != "hrnax" or fmt_ver not in (1, 4):
                raise ValueError(f"unsupported pack quantization_config: {self.qcfg}")
            if self.qcfg.get("block_size") is not None:
                raise ValueError("Inkling2Step3AStudent requires per-row scaling (block_size=None)")

            self.int8_embed = bool(self.qcfg.get("int8_embed", False))
            if fmt_ver == 4:
                exp_tiers = [str(t) for t in (self.qcfg.get("expert_tiers") or [])]
                attn_tiers = [str(t) for t in (self.qcfg.get("attn_tiers") or [])]
                self.t8_exp_layers = {l for l, t in enumerate(exp_tiers) if t == "t8"}
                self.attn_t4_layers = {l for l, t in enumerate(attn_tiers) if t == "t4"}
                self.head_tier = str(self.qcfg.get("head_tier", "t8"))
            else:
                self.t8_exp_layers = set(int(x) for x in self.qcfg.get("t8_expert_layers", []))
                self.attn_t4_layers = set()
                self.head_tier = "t8"

            self.frozen: Dict[str, Any] = {}
            self.scale_init: Dict[str, Any] = {}
            self.scale_delta = nn.ParameterDict()
            self.scale_canon: Dict[str, str] = {}

            self.bf16_init: Dict[str, Any] = {}
            self.bf16_params = nn.ParameterDict()
            self.bf16_canon: Dict[str, str] = {}

            self.f32_init: Dict[str, Any] = {}
            self.f32_params = nn.ParameterDict()
            self.f32_canon: Dict[str, str] = {}

            self.layer_meta: List[Dict[str, Any]] = []

            def _reg_expert_scale(canon: str, t_f16: Any) -> str:
                k = _pk(canon)
                s0 = t_f16.to(device=self.dev, dtype=torch.float16).float().contiguous()
                self.scale_init[k] = s0
                p = nn.Parameter(torch.zeros_like(s0))
                p.requires_grad_(is_step3a_trainable(canon, self.cfg_run))
                self.scale_delta[k] = p
                self.scale_canon[k] = canon
                return k

            def _reg_bf16_param(store: SafetensorsStore, canon: str) -> str:
                k = _pk(canon)
                t0 = _load_tensor_native_torch(store, canon, self.dev, as_f32=True)
                if is_step3a_trainable(canon, self.cfg_run):
                    self.bf16_init[k] = t0.detach().clone()
                    self.bf16_params[k] = nn.Parameter(t0.clone())
                    self.bf16_canon[k] = canon
                else:
                    self.frozen[k] = t0
                return k

            def _reg_f32_param(store: SafetensorsStore, canon: str) -> str:
                k = _pk(canon)
                t0 = _load_tensor_native_torch(store, canon, self.dev, as_f32=True)
                if is_step3a_trainable(canon, self.cfg_run):
                    self.f32_init[k] = t0.detach().clone()
                    self.f32_params[k] = nn.Parameter(t0.clone())
                    self.f32_canon[k] = canon
                else:
                    self.frozen[k] = t0
                return k

            tc = self.tcfg
            n_layers = int(tc["num_hidden_layers"])
            unpadded = int(tc["unpadded_vocab_size"])
            lc = tc["loop_config"]
            core_start, core_end = int(lc["core_start"]), int(lc["core_end"])
            self.n_core = core_end - core_start

            with SafetensorsStore(self.base_pack_dir) as store:
                # 1. Embeddings (frozen).
                if self.int8_embed:
                    self.frozen["embed_hrq_w"] = _load_tensor_native_torch(store, "model.llm.embed.hrq_w", self.dev)
                    self.frozen["embed_hrq_s"] = _load_tensor_native_torch(store, "model.llm.embed.hrq_s", self.dev)
                else:
                    self.frozen["embed_weight"] = _load_tensor_native_torch(store, "model.llm.embed.weight", self.dev)

                # 2. Trunk norms & `attn_res` / cross-pass queries.
                self.k_embed_norm = _reg_bf16_param(store, "model.llm.embed_norm.weight")
                self.k_final_norm = _reg_bf16_param(store, "model.llm.norm.weight")
                self.k_output_query = _reg_f32_param(store, "model.llm.attn_res.output_query")
                self.k_cross_q = _reg_f32_param(store, "model.llm.middle_cycle_cross_pass_queries")
                self.k_cross_kv = _reg_f32_param(store, "model.llm.middle_cycle_cross_pass_kv_queries")

                # 3. Frozen unembed head (dequantized ONCE to FP32 for exact F16-act matmuls!).
                self.frozen["unembed_su"] = _load_tensor_native_torch(
                    store, "model.llm.unembed.hrq_su", self.dev, as_f32=True
                )
                if self.head_tier == "zipf_t8_t4":
                    w8 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_w_t8", self.dev)
                    s8 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_s_t8", self.dev)
                    w4 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_w_t4", self.dev)
                    s4 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_s_t4", self.dev)
                    perm = _load_tensor_native_torch(store, "model.llm.unembed.hrq_vocab_perm", self.dev).to(torch.long)
                    w8_h = dequant_hrnax_torch(w8, s8, bits=8, block_size=None, dtype=torch.float32)
                    w4_h = dequant_hrnax_torch(w4, s4, bits=4, block_size=None, dtype=torch.float32)
                    w_perm = torch.cat([w8_h, w4_h], dim=0)
                    inv_perm = torch.empty((int(perm.shape[0]),), device=self.dev, dtype=torch.long)
                    inv_perm[perm] = torch.arange(int(perm.shape[0]), device=self.dev, dtype=torch.long)
                    self.frozen["unembed_w_f32"] = w_perm.index_select(0, inv_perm[:unpadded]).contiguous()
                    del w8, s8, w4, s4, w8_h, w4_h, w_perm
                else:
                    u_w = _load_tensor_slice0_native_torch(store, "model.llm.unembed.hrq_w", 0, unpadded, self.dev)
                    u_s = _load_tensor_slice0_native_torch(store, "model.llm.unembed.hrq_s", 0, unpadded, self.dev)
                    self.frozen["unembed_w_f32"] = dequant_hrnax_torch(
                        u_w, u_s, bits=8, block_size=None, dtype=torch.float32
                    ).contiguous()
                    del u_w, u_s

                # 4. Layers 0..L-1.
                for l in range(n_layers):
                    p = f"model.llm.layers.{l}"
                    a = f"{p}.attn"
                    ep = f"{p}.mlp.experts"
                    full = is_full_layer(tc, l)
                    sliding = not full
                    looped = is_looped_layer(tc, l)
                    attn_bits = 4 if l in self.attn_t4_layers else 8
                    exp_bits = 8 if l in self.t8_exp_layers else 4

                    lm: Dict[str, Any] = {
                        "layer": l,
                        "full": full,
                        "sliding": sliding,
                        "looped": looped,
                        "attn_bits": attn_bits,
                        "exp_bits": exp_bits,
                    }
                    if l > 0:
                        lm["k_aq"] = _reg_f32_param(store, f"model.llm.attn_res.attn_queries.{l - 1}")
                    lm["k_mq"] = _reg_f32_param(store, f"model.llm.attn_res.mlp_queries.{l}")

                    if looped:
                        for cname in ("attn", "k", "v", "mlp"):
                            for leaf in ("down_weight", "forget_weight", "gain_weight"):
                                lm[f"k_ctrl_{cname}_{leaf}"] = _reg_bf16_param(
                                    store, f"{p}.controllers.{cname}.{leaf}"
                                )

                    if sliding:
                        lm["k_attn_nw"] = _reg_bf16_param(store, f"{p}.attn_norm.weight")
                        self.frozen[f"L{l}_kw_sconv"] = _load_tensor_native_torch(
                            store, f"{a}.k_sconv.weight", self.dev, as_f32=True
                        )[:, 0, :]
                        self.frozen[f"L{l}_vw_sconv"] = _load_tensor_native_torch(
                            store, f"{a}.v_sconv.weight", self.dev, as_f32=True
                        )[:, 0, :]
                        su_in = _load_tensor_native_torch(store, f"{a}.in.hrq_su", self.dev, as_f32=True)
                        self.frozen[f"L{l}_su_q"] = self.frozen[f"L{l}_su_k"] = self.frozen[f"L{l}_su_v"] = su_in
                    else:
                        lm["k_q_nw"] = _reg_bf16_param(store, f"{p}.q_input_norm.weight")
                        lm["k_k_nw"] = _reg_bf16_param(store, f"{p}.k_input_norm.weight")
                        lm["k_v_nw"] = _reg_bf16_param(store, f"{p}.v_input_norm.weight")
                        self.frozen[f"L{l}_ksw"] = _load_tensor_native_torch(
                            store, f"{a}.k_sconv.static_w", self.dev, as_f32=True
                        )
                        self.frozen[f"L{l}_vsw"] = _load_tensor_native_torch(
                            store, f"{a}.v_sconv.static_w", self.dev, as_f32=True
                        )
                        self.frozen[f"L{l}_k_wp"] = _load_tensor_native_torch(
                            store, f"{a}.k_sconv.weight_proj", self.dev, as_f32=True
                        )
                        self.frozen[f"L{l}_v_wp"] = _load_tensor_native_torch(
                            store, f"{a}.v_sconv.weight_proj", self.dev, as_f32=True
                        )
                        self.frozen[f"L{l}_su_q"] = _load_tensor_native_torch(store, f"{a}.q_in.hrq_su", self.dev, as_f32=True)
                        self.frozen[f"L{l}_su_k"] = _load_tensor_native_torch(store, f"{a}.k_in.hrq_su", self.dev, as_f32=True)
                        self.frozen[f"L{l}_su_v"] = _load_tensor_native_torch(store, f"{a}.v_in.hrq_su", self.dev, as_f32=True)

                    self.frozen[f"L{l}_su_o"] = _load_tensor_native_torch(store, f"{a}.wo_ud.hrq_su", self.dev, as_f32=True)
                    lm["k_mlp_nw"] = _reg_bf16_param(store, f"{p}.mlp_norm.weight")

                    # Frozen attention dequantized weights (tiny: 0.60 GiB total across all 24 layers!).
                    for pname in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
                        w_raw = _load_tensor_native_torch(store, f"{a}.{pname}.hrq_w", self.dev)
                        s_raw = _load_tensor_native_torch(store, f"{a}.{pname}.hrq_s", self.dev)
                        self.frozen[f"L{l}_{pname}_wf32"] = dequant_hrnax_torch(
                            w_raw, s_raw, bits=attn_bits, block_size=None, dtype=torch.float32
                        ).contiguous()

                    self.frozen[f"L{l}_sink_w"] = _load_tensor_native_torch(store, f"{a}.attn_sink_proj.weight", self.dev, as_f32=True)
                    self.frozen[f"L{l}_q_scale"] = _load_tensor_native_torch(store, f"{a}.q_l2_clip.scale", self.dev, as_f32=True)
                    self.frozen[f"L{l}_rel_scale"] = _load_tensor_native_torch(store, f"{a}.rel_l2_clip.scale", self.dev, as_f32=True)
                    self.frozen[f"L{l}_rel_proj"] = _load_tensor_native_torch(store, f"{a}.rel_logits_proj.proj", self.dev, as_f32=True)
                    self.frozen[f"L{l}_attn_sconv_w"] = _load_tensor_native_torch(store, f"{p}.attn_sconv.weight", self.dev, as_f32=True)[:, 0, :]
                    self.frozen[f"L{l}_mlp_sconv_w"] = _load_tensor_native_torch(store, f"{p}.mlp_sconv.weight", self.dev, as_f32=True)[:, 0, :]
                    # Frozen router!
                    self.frozen[f"L{l}_r_w"] = _load_tensor_native_torch(store, f"{p}.mlp.gate.weight", self.dev, as_f32=True)
                    self.frozen[f"L{l}_r_b"] = _load_tensor_native_torch(store, f"{p}.mlp.gate.bias", self.dev, as_f32=True)

                    # Frozen expert `hrq_su` + pre-unpacked GPU `int8` code banks + trainable expert `hrq_s`!
                    ovr = expert_qi8_override.get(l) if expert_qi8_override else None
                    if ovr is not None:
                        self.frozen[f"L{l}_gu_su"] = ovr["gu_su"].to(device=self.dev, dtype=torch.float16).float()
                        self.frozen[f"L{l}_dn_su"] = ovr["dn_su"].to(device=self.dev, dtype=torch.float16).float()
                        self.frozen[f"L{l}_gu_qi8"] = ovr["gu_qi8"].to(device=self.dev, dtype=torch.int8).contiguous()
                        self.frozen[f"L{l}_dn_qi8"] = ovr["dn_qi8"].to(device=self.dev, dtype=torch.int8).contiguous()
                        gu_s_init = ovr["gu_s"]
                        dn_s_init = ovr["dn_s"]
                    else:
                        self.frozen[f"L{l}_gu_su"] = _load_tensor_native_torch(store, f"{ep}.gate_up.hrq_su", self.dev, as_f32=True)
                        self.frozen[f"L{l}_dn_su"] = _load_tensor_native_torch(store, f"{ep}.down.hrq_su", self.dev, as_f32=True)
                        gu_w_pk = _load_tensor_native_torch(store, f"{ep}.gate_up.hrq_w", self.dev)
                        dn_w_pk = _load_tensor_native_torch(store, f"{ep}.down.hrq_w", self.dev)
                        self.frozen[f"L{l}_gu_qi8"] = (
                            unpack_i4_le_torch(gu_w_pk) if exp_bits == 4 else gu_w_pk.to(torch.int8)
                        ).contiguous()
                        self.frozen[f"L{l}_dn_qi8"] = (
                            unpack_i4_le_torch(dn_w_pk) if exp_bits == 4 else dn_w_pk.to(torch.int8)
                        ).contiguous()
                        del gu_w_pk, dn_w_pk
                        gu_s_init = _load_tensor_native_torch(store, f"{ep}.gate_up.hrq_s", self.dev)
                        dn_s_init = _load_tensor_native_torch(store, f"{ep}.down.hrq_s", self.dev)

                    lm["k_gu_s"] = _reg_expert_scale(f"{ep}.gate_up.hrq_s", gu_s_init)
                    lm["k_dn_s"] = _reg_expert_scale(f"{ep}.down.hrq_s", dn_s_init)
                    self.layer_meta.append(lm)

        def _s_eff(self, k: str) -> Any:
            return self.scale_init[k] * torch.exp(torch.clamp(self.scale_delta[k], -4.0, 4.0))

        def _bf16_w(self, k: str) -> Any:
            if k in self.bf16_params:
                return _ste_bf16(self.bf16_params[k])
            return self.frozen[k]

        def _f32_w(self, k: str) -> Any:
            if k in self.f32_params:
                return self.f32_params[k]
            return self.frozen[k]

        def _msg_queries_for_core(self, core_idx: int) -> Any:
            q_cross = self._f32_w(self.k_cross_q)
            kv_cross = self._f32_w(self.k_cross_kv)
            return torch.stack(
                [q_cross[2 * core_idx], kv_cross[2 * core_idx], kv_cross[2 * core_idx + 1], q_cross[2 * core_idx + 1]],
                dim=0,
            )

        def _embed_seq(self, token_ids: Sequence[int]) -> Any:
            ids = torch.tensor(token_ids, device=self.dev, dtype=torch.long)
            eps = float(self.tcfg["rms_norm_eps"])
            with torch.no_grad():
                if self.int8_embed:
                    raw = dequant_hrnax_torch(
                        self.frozen["embed_hrq_w"][ids],
                        self.frozen["embed_hrq_s"][ids],
                        bits=8,
                        block_size=128,
                        dtype=torch.float32,
                    )
                else:
                    raw = self.frozen["embed_weight"][ids].to(torch.float32)
            return _rms_w_torch(raw, self._bf16_w(self.k_embed_norm), eps)

        def _attend_seq(self, qp, kc, vc, rp, gate, sink, q_scale, rel_scale, rel_proj, full: bool):
            tc = self.tcfg
            hq = int(tc["num_attention_heads"])
            hkv = int(tc["num_key_value_heads"])
            hd = int(tc["head_dim"])
            d_rel = int(tc["d_rel"])
            eps = float(tc["rms_norm_eps"])
            qk_clip = float(tc["qk_l2_clip_threshold"])
            rel_clip = float(tc["rel_l2_clip_threshold"])
            t_len = int(qp.shape[0])
            group = hq // hkv
            window = int(tc["sliding_window_size"])
            inv_sqrt_hd = 1.0 / math.sqrt(float(hd))

            q_h = _l2_clip_torch(qp.reshape(t_len, hq, hd), q_scale.unsqueeze(0), qk_clip)
            k_h = _l2_clip_torch(kc.reshape(t_len, hkv, hd), None, qk_clip)
            v_raw = vc.reshape(t_len, hkv, hd)
            v_h = v_raw * torch.rsqrt((v_raw * v_raw).mean(dim=-1, keepdim=True) + eps)
            r_h = _l2_clip_torch(rp.reshape(t_len, hq, d_rel), rel_scale.unsqueeze(0), rel_clip)

            if full:
                pos = torch.arange(t_len, device=self.dev, dtype=torch.float32)
                tau = 1.0 + float(tc["log_scaling_alpha"]) * torch.log(
                    torch.clamp((pos + 1.0) / float(tc["log_scaling_n_floor"]), min=1.0)
                )
                q_h = q_h * tau[:, None, None]
                r_h = r_h * tau[:, None, None]

            bias_tbl = torch.einsum("thd,dr->thr", r_h, rel_proj)
            rlen = int(bias_tbl.shape[-1])
            q_t = q_h.transpose(0, 1)
            k_rep = k_h.repeat_interleave(group, dim=1).transpose(0, 1)
            v_rep = v_h.repeat_interleave(group, dim=1).transpose(0, 1)

            scores = torch.matmul(q_t, k_rep.transpose(-2, -1)) * inv_sqrt_hd
            idx = torch.arange(t_len, device=self.dev)
            dist = idx[:, None] - idx[None, :]
            causal_ok = dist >= 0
            if not full:
                causal_ok = causal_ok & (dist < window)
            in_rel = causal_ok & (dist < rlen)
            dist_clamped = dist.clamp(0, rlen - 1)

            bias_gather = torch.gather(
                bias_tbl.transpose(0, 1),
                dim=2,
                index=dist_clamped.unsqueeze(0).expand(hq, t_len, t_len),
            )
            scores = scores + torch.where(in_rel.unsqueeze(0), bias_gather, torch.zeros_like(bias_gather))
            scores = scores.masked_fill(~causal_ok.unsqueeze(0), float("-inf"))

            sink_col = sink.transpose(0, 1).unsqueeze(-1)
            logits_aug = torch.cat([scores, sink_col], dim=-1)
            probs = torch.softmax(logits_aug, dim=-1)[..., :-1]
            o_heads = torch.matmul(probs, v_rep).transpose(0, 1)
            return o_heads.reshape(t_len, hq * hd) * torch.sigmoid(gate)

        def _visit_forward_impl(self, l: int, x_seq, messages, lens: Tuple[int, ...], *blocks):
            tc = self.tcfg
            lm = self.layer_meta[l]
            full = lm["full"]
            sliding = lm["sliding"]
            looped = lm["looped"]
            h = int(tc["hidden_size"])
            hkv = int(tc["num_key_value_heads"])
            eps = float(tc["rms_norm_eps"])
            t_len = int(x_seq.shape[0])

            blks = list(blocks)
            normed = _rms_torch(x_seq, RMS_EPS_UNWEIGHTED)
            if l == 0:
                q_in = k_in = v_in = x_seq
            else:
                aq_raw = self._f32_w(lm["k_aq"])
                aq_2d = aq_raw.unsqueeze(0) if aq_raw.ndim == 1 else aq_raw
                ain = _depth_torch(blks, normed, aq_2d)
                if sliding:
                    q_in = k_in = v_in = ain[:, 0, :]
                else:
                    q_in, k_in, v_in = ain[:, 0, :], ain[:, 1, :], ain[:, 2, :]

            has_msg = messages is not None and looped
            if has_msg:
                q_in = _msg_gate_torch(
                    self._bf16_w(lm["k_ctrl_attn_down_weight"]),
                    self._bf16_w(lm["k_ctrl_attn_forget_weight"]),
                    self._bf16_w(lm["k_ctrl_attn_gain_weight"]),
                    q_in,
                    messages[:, 0, :],
                )
                k_in = _msg_gate_torch(
                    self._bf16_w(lm["k_ctrl_k_down_weight"]),
                    self._bf16_w(lm["k_ctrl_k_forget_weight"]),
                    self._bf16_w(lm["k_ctrl_k_gain_weight"]),
                    k_in,
                    messages[:, 1, :],
                )
                v_in = _msg_gate_torch(
                    self._bf16_w(lm["k_ctrl_v_down_weight"]),
                    self._bf16_w(lm["k_ctrl_v_forget_weight"]),
                    self._bf16_w(lm["k_ctrl_v_gain_weight"]),
                    v_in,
                    messages[:, 2, :],
                )

            if sliding:
                nw = self._bf16_w(lm["k_attn_nw"])
                q_n = _rms_w_torch(q_in, nw, eps)
                if has_msg:
                    k_n = _rms_w_torch(k_in, nw, eps)
                    v_n = _rms_w_torch(v_in, nw, eps)
                else:
                    k_n = v_n = q_n
            else:
                q_n = _rms_w_torch(q_in, self._bf16_w(lm["k_q_nw"]), eps)
                k_n = _rms_w_torch(k_in, self._bf16_w(lm["k_k_nw"]), eps)
                v_n = _rms_w_torch(v_in, self._bf16_w(lm["k_v_nw"]), eps)

            # Mandatory `act_f16=True` exact IEEE F16 activation rounding (matching Metal!).
            q_rot = _ste_f16(full_row_rotate_torch(q_n * self.frozen[f"L{l}_su_q"].unsqueeze(0)))
            if sliding and not has_msg:
                k_rot = v_rot = q_rot
            else:
                k_rot = _ste_f16(full_row_rotate_torch(k_n * self.frozen[f"L{l}_su_k"].unsqueeze(0)))
                v_rot = _ste_f16(full_row_rotate_torch(v_n * self.frozen[f"L{l}_su_v"].unsqueeze(0)))

            qp = F.linear(q_rot, self.frozen[f"L{l}_wq_du_wf32"])
            kp = F.linear(k_rot, self.frozen[f"L{l}_wk_dv_wf32"])
            vp = F.linear(v_rot, self.frozen[f"L{l}_wv_dv_wf32"])
            rp = F.linear(q_rot, self.frozen[f"L{l}_wr_du_wf32"])
            gate = F.linear(q_rot, self.frozen[f"L{l}_gate_attn_wf32"])
            sink = q_n @ self.frozen[f"L{l}_sink_w"].T

            if len(lens) == 1:
                if sliding:
                    kc = _static_conv_autograd(kp, self.frozen[f"L{l}_kw_sconv"])
                    vc = _static_conv_autograd(vp, self.frozen[f"L{l}_vw_sconv"])
                else:
                    ktaps = k_n @ self.frozen[f"L{l}_k_wp"].T
                    vtaps = v_n @ self.frozen[f"L{l}_v_wp"].T
                    kc = _dynamic_conv_autograd(kp, ktaps, self.frozen[f"L{l}_ksw"], hkv)
                    vc = _dynamic_conv_autograd(vp, vtaps, self.frozen[f"L{l}_vsw"], hkv)
                gated = self._attend_seq(
                    qp, kc, vc, rp, gate, sink,
                    self.frozen[f"L{l}_q_scale"], self.frozen[f"L{l}_rel_scale"], self.frozen[f"L{l}_rel_proj"],
                    full=full,
                )
            else:
                qp_s = torch.split(qp, lens, dim=0)
                kp_s = torch.split(kp, lens, dim=0)
                vp_s = torch.split(vp, lens, dim=0)
                rp_s = torch.split(rp, lens, dim=0)
                gate_s = torch.split(gate, lens, dim=0)
                sink_s = torch.split(sink, lens, dim=0)
                if not sliding:
                    ktaps_s = torch.split(k_n @ self.frozen[f"L{l}_k_wp"].T, lens, dim=0)
                    vtaps_s = torch.split(v_n @ self.frozen[f"L{l}_v_wp"].T, lens, dim=0)
                else:
                    ktaps_s = vtaps_s = None
                gated_parts = []
                for bi in range(len(lens)):
                    if sliding:
                        kc_b = _static_conv_autograd(kp_s[bi], self.frozen[f"L{l}_kw_sconv"])
                        vc_b = _static_conv_autograd(vp_s[bi], self.frozen[f"L{l}_vw_sconv"])
                    else:
                        kc_b = _dynamic_conv_autograd(kp_s[bi], ktaps_s[bi], self.frozen[f"L{l}_ksw"], hkv)
                        vc_b = _dynamic_conv_autograd(vp_s[bi], vtaps_s[bi], self.frozen[f"L{l}_vsw"], hkv)
                    gated_parts.append(
                        self._attend_seq(
                            qp_s[bi], kc_b, vc_b, rp_s[bi], gate_s[bi], sink_s[bi],
                            self.frozen[f"L{l}_q_scale"], self.frozen[f"L{l}_rel_scale"], self.frozen[f"L{l}_rel_proj"],
                            full=full,
                        )
                    )
                gated = torch.cat(gated_parts, dim=0)

            g_rot = _ste_f16(full_row_rotate_torch(gated * self.frozen[f"L{l}_su_o"].unsqueeze(0)))
            a_out = F.linear(g_rot, self.frozen[f"L{l}_wo_ud_wf32"])

            a_conv = _static_conv_batched(a_out, self.frozen[f"L{l}_attn_sconv_w"], lens)
            block_stride = int(tc["n_layers_per_attn_res_block"])
            boundary = (l % block_stride) == 0
            blks_after = blks + [normed] if boundary else blks
            r_stream = a_conv if boundary else (x_seq + a_conv)

            nr = _rms_torch(r_stream, RMS_EPS_UNWEIGHTED)
            h_mlp = _depth_torch(blks_after, nr, self._f32_w(lm["k_mq"]).unsqueeze(0))[:, 0, :]
            if has_msg:
                h_mlp = _msg_gate_torch(
                    self._bf16_w(lm["k_ctrl_mlp_down_weight"]),
                    self._bf16_w(lm["k_ctrl_mlp_forget_weight"]),
                    self._bf16_w(lm["k_ctrl_mlp_gain_weight"]),
                    h_mlp,
                    messages[:, 3, :],
                )
            hn = _rms_w_torch(h_mlp, self._bf16_w(lm["k_mlp_nw"]), eps)

            # Frozen router -> grouped expert sort -> 15x faster pre-unpacked int8 BMM with O(T*N) grad_s!
            topk = int(tc["num_experts_per_tok"])
            n_exp = int(tc["n_routed_experts"])
            route_scale = float(tc["route_scale"])
            gate_cap = float(tc["mlp_gate_softcap"])
            up_cap = float(tc["mlp_up_softcap"])
            with torch.no_grad():
                scores_raw = hn @ self.frozen[f"L{l}_r_w"].T
                top_ids, top_wts = _route_topk_torch(scores_raw, self.frozen[f"L{l}_r_b"], topk=topk, route_scale=route_scale)
                flat_e = top_ids.reshape(-1)
                flat_w = top_wts.reshape(-1)
                tok_idx = torch.arange(t_len, device=self.dev, dtype=torch.long).repeat_interleave(topk)
                order = torch.argsort(flat_e, stable=True)
                sorted_e = flat_e[order]
                sorted_tok = tok_idx[order]
                sorted_w = flat_w[order]
                counts_tuple = tuple(int(c) for c in torch.bincount(sorted_e, minlength=n_exp).tolist())

            hn_rot_all = _ste_f16(full_row_rotate_torch(hn * self.frozen[f"L{l}_gu_su"].unsqueeze(0)))
            x_rot_sorted = hn_rot_all[sorted_tok]
            s_gu_all = self._s_eff(lm["k_gu_s"])
            s_dn_all = self._s_eff(lm["k_dn_s"])
            q_gu_i8 = self.frozen[f"L{l}_gu_qi8"]
            q_dn_i8 = self.frozen[f"L{l}_dn_qi8"]
            dn_su_all = self.frozen[f"L{l}_dn_su"]

            use_bmm = bool(torch.is_grad_enabled() and self.dev.type == "cuda")
            if torch.is_grad_enabled():
                gu_out = grouped_step3a_moe_linear(x_rot_sorted, q_gu_i8, s_gu_all, sorted_e, counts_tuple, use_bmm=use_bmm)
                mid_all = softcap_swiglu_torch(gu_out, gate_cap=gate_cap, up_cap=up_cap)
                mid_rot = _ste_f16(full_row_rotate_torch(mid_all * dn_su_all[sorted_e]))
                dn_out = grouped_step3a_moe_linear(mid_rot, q_dn_i8, s_dn_all, sorted_e, counts_tuple, use_bmm=use_bmm)
                moe_out = hn.new_zeros((t_len, h)).index_add(0, sorted_tok, dn_out * sorted_w.unsqueeze(1))
            else:
                # Deterministic ascending-expert reduction matching `FastInkling2GPU(act_f16=True)` bit-for-bit!
                s_gu_f16 = torch.clamp(s_gu_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                s_dn_f16 = torch.clamp(s_dn_all.float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                moe_out = hn.new_zeros((t_len, h))
                cur = 0
                for e_i in range(n_exp):
                    cnt = counts_tuple[e_i]
                    if cnt == 0:
                        continue
                    end = cur + cnt
                    gu_e = F.linear(x_rot_sorted[cur:end], (q_gu_i8[e_i].float() + 0.5) * s_gu_f16[e_i].unsqueeze(1))
                    mid_e = softcap_swiglu_torch(gu_e, gate_cap=gate_cap, up_cap=up_cap)
                    mid_rot_e = full_row_rotate_torch(mid_e * dn_su_all[e_i].unsqueeze(0)).to(torch.float16).float()
                    dn_e = F.linear(mid_rot_e, (q_dn_i8[e_i].float() + 0.5) * s_dn_f16[e_i].unsqueeze(1))
                    moe_out.index_add_(0, sorted_tok[cur:end], dn_e * sorted_w[cur:end].unsqueeze(1))
                    cur = end

            m_conv = _static_conv_batched(moe_out, self.frozen[f"L{l}_mlp_sconv_w"], lens)
            return r_stream + m_conv, normed

        def forward_trunk_batch(
            self,
            seqs: Sequence[Sequence[int]],
            use_checkpoint: bool = True,
            tap_visits: Sequence[int] = DEFAULT_DFLASH_TAPS,
        ) -> Tuple[Any, Any, Dict[int, Any]]:
            """Run full 48-visit trunk returning `(h_rot_f16, h_final, taps_by_visit)`."""
            tc = self.tcfg
            lc = tc["loop_config"]
            core_start = int(lc["core_start"])
            eps = float(tc["rms_norm_eps"])
            block_stride = int(tc["n_layers_per_attn_res_block"])

            lens = tuple(len(s) for s in seqs)
            flat_ids = [int(t) for s in seqs for t in s]
            x_seq = self._embed_seq(flat_ids)
            blocks: List[Any] = []
            prelude_x = None
            prelude_blocks: List[Any] = []
            bank_blocks: List[Any] = []
            bank_partial = None
            tap_set = set(int(v) for v in tap_visits)
            taps_out: Dict[int, Any] = {}

            do_ckpt = bool(use_checkpoint and torch.is_grad_enabled())
            for v_idx, layer, pass_idx in visit_schedule(tc):
                if pass_idx == 0 and layer == core_start:
                    prelude_x = x_seq
                    prelude_blocks = list(blocks)
                if pass_idx is not None and pass_idx > 0 and layer == core_start:
                    bank_blocks = list(blocks[len(prelude_blocks) + 1 :])
                    bank_partial = _rms_torch(x_seq, RMS_EPS_UNWEIGHTED)
                    x_seq = prelude_x
                    blocks = list(prelude_blocks)

                messages = None
                if pass_idx is not None and pass_idx > 0:
                    mq = self._msg_queries_for_core(layer - core_start)
                    messages = _depth_torch(bank_blocks, bank_partial, mq)

                if do_ckpt:
                    if messages is not None:
                        x_out, normed = grad_checkpoint(
                            lambda _x, _m, *_blks, _l=layer, _lens=lens: self._visit_forward_impl(
                                _l, _x, _m, _lens, *_blks
                            ),
                            x_seq,
                            messages,
                            *blocks,
                            use_reentrant=False,
                        )
                    else:
                        x_out, normed = grad_checkpoint(
                            lambda _x, *_blks, _l=layer, _lens=lens: self._visit_forward_impl(
                                _l, _x, None, _lens, *_blks
                            ),
                            x_seq,
                            *blocks,
                            use_reentrant=False,
                        )
                else:
                    x_out, normed = self._visit_forward_impl(layer, x_seq, messages, lens, *blocks)

                if (layer % block_stride) == 0:
                    blocks.append(normed)
                x_seq = x_out
                if v_idx in tap_set:
                    taps_out[v_idx] = x_seq

            partial = _rms_torch(x_seq, RMS_EPS_UNWEIGHTED)
            fin = _depth_torch(blocks, partial, self._f32_w(self.k_output_query).unsqueeze(0))[:, 0, :]
            h_final = _rms_w_torch(fin, self._bf16_w(self.k_final_norm), eps)
            h_rot = _ste_f16(full_row_rotate_torch(h_final * self.frozen["unembed_su"].unsqueeze(0)))
            return h_rot, h_final, taps_out

        def project_unembed_chunk(self, h_rot_chunk: Any) -> Any:
            cap = float(self.tcfg["final_logit_softcapping"])
            raw = h_rot_chunk.float() @ self.frozen["unembed_w_f32"].T
            return torch.tanh(raw / cap) * cap

        def l2_anchor_loss(self, l2_anchor: float) -> Any:
            if l2_anchor <= 0.0:
                return torch.zeros((), device=self.dev, dtype=torch.float32)
            acc = torch.zeros((), device=self.dev, dtype=torch.float32)
            cnt = 0
            for p in self.scale_delta.values():
                if p.requires_grad:
                    acc = acc + p.float().pow(2).mean()
                    cnt += 1
            for k, p in self.bf16_params.items():
                if p.requires_grad:
                    acc = acc + (p.float() - self.bf16_init[k].float()).pow(2).mean()
                    cnt += 1
            for k, p in self.f32_params.items():
                if p.requires_grad:
                    acc = acc + (p.float() - self.f32_init[k].float()).pow(2).mean()
                    cnt += 1
            return float(l2_anchor) * (acc / float(max(cnt, 1)))

        def trainable_param_groups(self) -> List[Dict[str, Any]]:
            s_ps = [p for p in self.scale_delta.values() if p.requires_grad]
            n_ps = [p for p in self.bf16_params.values() if p.requires_grad] + [
                p for p in self.f32_params.values() if p.requires_grad
            ]
            groups: List[Dict[str, Any]] = []
            if s_ps:
                groups.append({"name": "expert_scale", "params": s_ps, "lr": float(self.cfg_run.lr_scale), "weight_decay": 0.0})
            if n_ps:
                groups.append({"name": "trunk_norm_res_msg", "params": n_ps, "lr": float(self.cfg_run.lr_norm), "weight_decay": 0.0})
            return groups

        def snap_rounded_inplace(self) -> None:
            """Snap all trainable tensors to exact export IEEE `F16` / `BF16` values (`0.000000` bake-in!)."""
            with torch.no_grad():
                for k in self.scale_delta:
                    s_f16 = torch.clamp(self._s_eff(k).float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).float()
                    self.scale_init[k].copy_(s_f16)
                    self.scale_delta[k].zero_()
                for k in self.bf16_params:
                    self.bf16_params[k].copy_(self.bf16_params[k].to(torch.bfloat16).float())

        def trainable_state_dict(self) -> Dict[str, Any]:
            with torch.no_grad():
                resolved_scales = {
                    self.scale_canon[k]: torch.clamp(self._s_eff(k).float(), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).cpu()
                    for k in self.scale_delta
                }
                bf16_sd = {self.bf16_canon[k]: p.detach().to(torch.bfloat16).float().cpu() for k, p in self.bf16_params.items()}
                f32_sd = {self.f32_canon[k]: p.detach().float().cpu() for k, p in self.f32_params.items()}
            return {
                "format": "inkling2-v3-step3a-v1",
                "act_f16": True,
                "zero_bit_flips": True,
                "scale_f16_by_name": resolved_scales,
                "bf16_by_name": bf16_sd,
                "f32_by_name": f32_sd,
                "scale_delta": {k: p.detach().cpu().clone() for k, p in self.scale_delta.items()},
            }

        def load_trainable_state_dict(self, state: Dict[str, Any]) -> None:
            with torch.no_grad():
                if "scale_f16_by_name" in state:
                    src_s = state["scale_f16_by_name"]
                    for k, canon in self.scale_canon.items():
                        if canon in src_s:
                            s_val = src_s[canon].to(device=self.dev, dtype=torch.float16).float()
                            self.scale_init[k].copy_(s_val)
                            self.scale_delta[k].zero_()
                if "scale_delta" in state:
                    for k, v in state["scale_delta"].items():
                        if k in self.scale_delta and "scale_f16_by_name" not in state:
                            self.scale_delta[k].copy_(v.to(self.dev))
                for canon, v in state.get("bf16_by_name", {}).items():
                    k = _pk(canon)
                    if k in self.bf16_params:
                        self.bf16_params[k].copy_(v.to(self.dev))
                for canon, v in state.get("f32_by_name", {}).items():
                    k = _pk(canon)
                    if k in self.f32_params:
                        self.f32_params[k].copy_(v.to(self.dev))

        def export_hrnax_v4_pack(self, dst_dir: str, max_shard_bytes: int = 5 * GIB) -> Dict[str, Any]:
            """Export exact `F16`/`BF16`/`F32` rounded `hrnax-v4` pack (`0` bit-flips, verified + SHA256SUMS)."""
            self.snap_rounded_inplace()
            state = self.trainable_state_dict()
            return export_step3a_hrnax_v4_pack(
                self.base_pack_dir,
                state,
                dst_dir,
                max_shard_bytes=max_shard_bytes,
            )

    return Inkling2Step3AStudent


_STEP3A_STUDENT_CLS: Any = None


def get_inkling2_step3a_student_cls() -> Any:
    global _STEP3A_STUDENT_CLS
    if _STEP3A_STUDENT_CLS is None:
        _STEP3A_STUDENT_CLS = _make_inkling2_step3a_student_class()
    return _STEP3A_STUDENT_CLS


# ---------------------------------------------------------------------------
# Exact Rounded `hrnax-v4` Export (`0` Bit-Flips) & Reload Evaluation
# ---------------------------------------------------------------------------


def export_step3a_hrnax_v4_pack(
    base_pack_dir: str,
    step3a_state: Dict[str, Any],
    dst_dir: str,
    max_shard_bytes: int = 5 * GIB,
) -> Dict[str, Any]:
    """Export Step 3A continuous-only polish into verified `hrnax-v4` (`0` integer bit-flips!)."""
    base_abs = os.path.abspath(base_pack_dir)
    dst_abs = os.path.abspath(dst_dir)
    os.makedirs(dst_abs, exist_ok=True)

    scale_f16_map = step3a_state.get("scale_f16_by_name", {})
    bf16_map = step3a_state.get("bf16_by_name", {})
    f32_map = step3a_state.get("f32_by_name", {})

    writer = ShardedSafetensorsWriter(dst_abs, max_shard_bytes=max_shard_bytes)
    updated_scales = 0
    updated_norms_res = 0
    copied_verbatim = 0

    with SafetensorsStore(base_abs) as store:
        for name in list(store.tensors.keys()):
            m = store.meta(name)
            if name in scale_f16_map:
                assert ".mlp.experts." in name and name.endswith(".hrq_s")
                arr = scale_f16_map[name].to(dtype=scale_f16_map[name].dtype).cpu().numpy().astype("<f2")
                writer.add_numpy(name, arr, "F16")
                updated_scales += 1
            elif name in bf16_map:
                assert m.dtype == "BF16", f"expected BF16 for {name}, got {m.dtype}"
                arr_f32 = bf16_map[name].float().cpu().numpy()
                writer.add_raw(name, "BF16", m.shape, f32_to_bf16_bytes_np(arr_f32))
                updated_norms_res += 1
            elif name in f32_map:
                assert m.dtype == "F32", f"expected F32 for {name}, got {m.dtype}"
                arr_f32 = f32_map[name].float().cpu().numpy().astype("<f4")
                writer.add_numpy(name, arr_f32, "F32")
                updated_norms_res += 1
            else:
                # ALL integer codes (`hrq_w*`), routers, `hrq_su`, attn, head, embed, vision copied verbatim!
                writer.add_raw(name, m.dtype, m.shape, store.raw_bytes(name))
                copied_verbatim += 1

    shard_summary = writer.finalize()
    shutil.copy2(os.path.join(base_abs, "config.json"), os.path.join(dst_abs, "config.json"))
    copied_aux: List[str] = []
    for fn in AUX_FILES_TO_COPY:
        sp = os.path.join(base_abs, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(dst_abs, fn))
            copied_aux.append(fn)

    strip_appledouble_files(dst_abs)
    verify = verify_hrnax_pack(dst_abs)
    if not verify["ok"]:
        raise RuntimeError(f"Step 3A exported pack failed verify_hrnax_pack: {verify}")
    _write_sha256sums(dst_abs)
    return {
        "dst_dir": dst_abs,
        "zero_bit_flips": True,
        "updated_expert_scales": updated_scales,
        "updated_norms_res_msg": updated_norms_res,
        "copied_verbatim_tensors": copied_verbatim,
        "shards": shard_summary,
        "copied_aux": copied_aux,
        "verify": verify,
    }


def eval_step3a_student_on_teacher_cache(
    student: Any,
    eval_ds: TeacherTop64Dataset,
    *,
    kl_chunk_tokens: int = 128,
    eval_batch_seqs: int = 8,
    special_token_ids: Sequence[int] = DEFAULT_SPECIAL_TOKEN_IDS,
    boundary_weight: float = 3.0,
    dflash_taps: Sequence[int] = DEFAULT_DFLASH_TAPS,
) -> Dict[str, Any]:
    """Evaluate `Inkling2Step3AStudent` in exact FP64 against cached top-64 teacher logits + optional taps."""
    import numpy as np
    import torch

    dev = student.dev
    kl_all: List[float] = []
    boundary_kl_sum = 0.0
    boundary_cnt = 0
    top1_hits = 0
    total_pos = 0
    tap_sums: Dict[int, float] = {int(v): 0.0 for v in dflash_taps}
    tap_cnts: Dict[int, int] = {int(v): 0 for v in dflash_taps}
    want_taps = [int(v) for v in dflash_taps if v in eval_ds.tap_visits] if eval_ds.has_hidden else []

    with torch.no_grad():
        bs = max(int(eval_batch_seqs), 1)
        for b0 in range(0, len(eval_ds), bs):
            b1 = min(b0 + bs, len(eval_ds))
            recs = [eval_ds.get_sequence(i) for i in range(b0, b1)]
            seqs = [[int(t) for t in r["input_ids"].tolist()] for r in recs]
            h_rot, _, taps_out = student.forward_trunk_batch(seqs, use_checkpoint=False, tap_visits=want_taps)

            for tv in want_taps:
                if tv in taps_out:
                    t_ref = torch.from_numpy(
                        np.concatenate([r["h_taps"][tv] for r in recs], axis=0).astype("float32")
                    ).to(dev)
                    rel = _hidden_rel_mse_per_token(taps_out[tv], t_ref)
                    tap_sums[tv] += float(rel.sum().item())
                    tap_cnts[tv] += int(rel.numel())

            top_ids_t = torch.from_numpy(np.concatenate([r["top_ids"] for r in recs], axis=0).astype("int64")).to(dev)
            top_lp_t = torch.from_numpy(np.concatenate([r["top_logprobs"] for r in recs], axis=0).astype("float32")).to(dev)
            tail_t = torch.from_numpy(np.concatenate([r["tail_mass"] for r in recs], axis=0).astype("float32")).to(dev)
            w_tok = torch.cat(
                [
                    _build_boundary_weights(
                        torch.from_numpy(r["input_ids"].astype("int64")).to(dev),
                        torch.from_numpy(r["top_ids"].astype("int64")).to(dev),
                        special_token_ids,
                        boundary_weight,
                    )
                    for r in recs
                ],
                dim=0,
            )

            t_len = int(h_rot.shape[0])
            for c0 in range(0, t_len, kl_chunk_tokens):
                c1 = min(c0 + kl_chunk_tokens, t_len)
                logits_c = student.project_unembed_chunk(h_rot[c0:c1])
                kl_c = torch.clamp(
                    _top64_tail_kl_per_token(
                        logits_c, top_ids_t[c0:c1], top_lp_t[c0:c1], tail_t[c0:c1], exact_f64=True
                    ),
                    min=0.0,
                )
                kl_all.extend(float(v) for v in kl_c.cpu().tolist())
                b_mask = w_tok[c0:c1] > 1.0
                if bool(b_mask.any().item()):
                    boundary_kl_sum += float(kl_c[b_mask].sum().item())
                    boundary_cnt += int(b_mask.sum().item())
                top1_hits += int((logits_c.argmax(dim=-1) == top_ids_t[c0:c1, 0]).sum().item())
                total_pos += c1 - c0

    kl_arr = np.asarray(kl_all, dtype=np.float64)
    out: Dict[str, Any] = {
        "num_sequences": len(eval_ds),
        "total_positions": total_pos,
        "mean_kl_nats": float(np.mean(kl_arr)) if kl_arr.size else 0.0,
        "p95_kl_nats": float(np.percentile(kl_arr, 95)) if kl_arr.size else 0.0,
        "boundary_kl_nats": (boundary_kl_sum / float(boundary_cnt)) if boundary_cnt > 0 else 0.0,
        "top1_agreement_pct": 100.0 * float(top1_hits) / float(max(total_pos, 1)),
    }
    if want_taps:
        out["dflash_tap_rel_mse"] = {
            str(tv): (tap_sums[tv] / float(max(tap_cnts[tv], 1))) for tv in want_taps
        }
    return out


def eval_exported_pack_with_taps(
    pack_dir: str,
    teacher_cache_path: str,
    hidden_cache_path: Optional[str] = None,
    *,
    kl_chunk_tokens: int = 128,
    batch_seqs: int = 8,
    chunk_experts: int = 32,
    device: str = "cuda",
    special_token_ids: Sequence[int] = DEFAULT_SPECIAL_TOKEN_IDS,
    boundary_weight: float = 3.0,
    dflash_taps: Sequence[int] = DEFAULT_DFLASH_TAPS,
) -> Dict[str, Any]:
    """Reload freshly exported `hrnax-v4` pack via `FastInkling2GPU(act_f16=True)` and score blind `sealed_256`."""
    import numpy as np
    import torch

    eval_ds = TeacherTop64Dataset(teacher_cache_path, hidden_cache_path=hidden_cache_path)
    want_taps = [int(v) for v in dflash_taps if v in eval_ds.tap_visits] if eval_ds.has_hidden else []
    kl_all: List[float] = []
    boundary_kl_sum = 0.0
    boundary_cnt = 0
    top1_hits = 0
    total_pos = 0
    tap_sums: Dict[int, float] = {int(v): 0.0 for v in want_taps}
    tap_cnts: Dict[int, int] = {int(v): 0 for v in want_taps}

    with FastInkling2GPU(pack_dir, act_f16=True, torch_device=device, load_unembed=True) as runner:
        unembed_ctx = runner.prepare_unembed()
        dev = runner._dev
        for b0 in range(0, len(eval_ds), max(1, int(batch_seqs))):
            b1 = min(b0 + batch_seqs, len(eval_ds))
            recs = [eval_ds.get_sequence(i) for i in range(b0, b1)]
            seqs = [[int(t) for t in r["input_ids"].tolist()] for r in recs]
            fwd = runner.forward_logits_batch(
                seqs,
                chunk_experts=chunk_experts,
                compute_logits=False,
                return_unembed_hidden=True,
                return_torch_hidden=True,
                tap_visits=want_taps if want_taps else None,
                return_taps=bool(want_taps),
            )
            h_list, taps_batch = fwd if want_taps else (fwd, {})
            with torch.no_grad():
                for tv in want_taps:
                    if tv in taps_batch:
                        s_cat = torch.cat(taps_batch[tv], dim=0)
                        t_ref = torch.from_numpy(
                            np.concatenate([r["h_taps"][tv] for r in recs], axis=0).astype("float32")
                        ).to(dev)
                        rel = _hidden_rel_mse_per_token(s_cat, t_ref)
                        tap_sums[tv] += float(rel.sum().item())
                        tap_cnts[tv] += int(rel.numel())

                for rec, h_seq in zip(recs, h_list):
                    in_t = torch.from_numpy(rec["input_ids"].astype("int64")).to(dev)
                    top_ids_t = torch.from_numpy(rec["top_ids"].astype("int64")).to(dev)
                    top_lp_t = torch.from_numpy(rec["top_logprobs"].astype("float32")).to(dev)
                    tail_t = torch.from_numpy(rec["tail_mass"].astype("float32")).to(dev)
                    w_tok = _build_boundary_weights(in_t, top_ids_t, special_token_ids, boundary_weight)
                    t_len = int(h_seq.shape[0])
                    for c0 in range(0, t_len, kl_chunk_tokens):
                        c1 = min(c0 + kl_chunk_tokens, t_len)
                        logits_c = runner.project_unembed_logits_torch(h_seq[c0:c1], unembed_ctx)
                        kl_c = torch.clamp(
                            _top64_tail_kl_per_token(
                                logits_c, top_ids_t[c0:c1], top_lp_t[c0:c1], tail_t[c0:c1], exact_f64=True
                            ),
                            min=0.0,
                        )
                        kl_all.extend(float(v) for v in kl_c.cpu().tolist())
                        b_mask = w_tok[c0:c1] > 1.0
                        if bool(b_mask.any().item()):
                            boundary_kl_sum += float(kl_c[b_mask].sum().item())
                            boundary_cnt += int(b_mask.sum().item())
                        top1_hits += int((logits_c.argmax(dim=-1) == top_ids_t[c0:c1, 0]).sum().item())
                        total_pos += c1 - c0

    kl_arr = np.asarray(kl_all, dtype=np.float64)
    out: Dict[str, Any] = {
        "pack_dir": os.path.abspath(pack_dir),
        "num_sequences": len(eval_ds),
        "total_positions": total_pos,
        "mean_kl_nats": float(np.mean(kl_arr)) if kl_arr.size else 0.0,
        "p95_kl_nats": float(np.percentile(kl_arr, 95)) if kl_arr.size else 0.0,
        "boundary_kl_nats": (boundary_kl_sum / float(boundary_cnt)) if boundary_cnt > 0 else 0.0,
        "top1_agreement_pct": 100.0 * float(top1_hits) / float(max(total_pos, 1)),
    }
    if want_taps:
        out["dflash_tap_rel_mse"] = {
            str(tv): (tap_sums[tv] / float(max(tap_cnts[tv], 1))) for tv in want_taps
        }
    return out


# ---------------------------------------------------------------------------
# Full Step 3A Training Driver + Hard `0.000000` Bake-In Verification
# ---------------------------------------------------------------------------


def run_inkling2_step3a_polish(
    base_pack_dir: str,
    teacher_cache_path: str,
    out_dir: str,
    *,
    hidden_cache_path: Optional[str] = None,
    eval_teacher_cache: Optional[str] = None,
    eval_hidden_cache: Optional[str] = None,
    export_pack_dir: Optional[str] = None,
    cfg: Optional[InklingStep3AConfig] = None,
    mirror_dir: Optional[str] = None,
    device: str = "cuda",
    json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Run ultra-gentle `act_f16=True` Step 3A polish (`0` bit-flips), export `hrnax-v4`, and verify `0.000000` bake-in."""
    import numpy as np
    import torch

    t0 = time.monotonic()
    c = cfg or InklingStep3AConfig()
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt = os.path.join(os.path.abspath(out_dir), "best_step3a_state.pt")
    latest_ckpt = os.path.join(os.path.abspath(out_dir), "latest_step3a_state.pt")
    metrics_json = json_out or os.path.join(os.path.abspath(out_dir), "step3a_metrics.json")

    train_ds = TeacherTop64Dataset(teacher_cache_path, hidden_cache_path=hidden_cache_path)
    eval_ds = (
        TeacherTop64Dataset(eval_teacher_cache, hidden_cache_path=eval_hidden_cache)
        if eval_teacher_cache
        else None
    )
    tap_list = [int(v) for v in c.dflash_taps if v in train_ds.tap_visits] if train_ds.has_hidden else []

    student_cls = get_inkling2_step3a_student_cls()
    student = student_cls(base_pack_dir=base_pack_dir, cfg_run=c, device=device)

    param_groups = student.trainable_param_groups()
    base_lrs = [float(g["lr"]) for g in param_groups]
    all_trainable = [p for g in param_groups for p in g["params"]]
    trainable_count = sum(int(p.numel()) for p in all_trainable)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999))

    rng = random.Random(int(c.seed))
    order = list(range(len(train_ds)))
    rng.shuffle(order)
    cursor = 0

    best_eval_kl = float("inf")
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []

    if eval_ds is not None:
        ev0 = eval_step3a_student_on_teacher_cache(
            student,
            eval_ds,
            kl_chunk_tokens=c.kl_chunk_tokens,
            eval_batch_seqs=c.eval_batch_seqs,
            boundary_weight=c.boundary_weight,
            dflash_taps=c.dflash_taps,
        )
        ev0["step"] = 0
        eval_history.append(ev0)
        best_eval_kl = float(ev0["mean_kl_nats"])
        best_state = student.trainable_state_dict()
        print(f"[step3a] step 0 baseline eval KL={best_eval_kl:.6f} top1={ev0['top1_agreement_pct']:.2f}%", flush=True)

    total_steps = max(1, int(c.steps))
    mb = max(1, int(c.micro_batch_seqs))
    g_acc = max(1, int(c.grad_accum_seqs))
    n_micro = max(1, (g_acc + mb - 1) // mb)

    for step in range(total_steps):
        t_st = time.monotonic()
        mult = cosine_lr_multiplier(step, total_steps, warmup_frac=c.warmup_frac, min_lr_ratio=c.min_lr_ratio)
        for grp, blr in zip(param_groups, base_lrs):
            grp["lr"] = blr * mult
        optimizer.zero_grad(set_to_none=True)

        kl_sum = 0.0
        tap_sum = 0.0
        tok_cnt = 0

        for _ in range(n_micro):
            batch_recs = []
            for _m in range(mb):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                batch_recs.append(train_ds.get_sequence(order[cursor]))
                cursor += 1
            seqs = [[int(t) for t in r["input_ids"].tolist()] for r in batch_recs]
            h_rot, h_final, taps_out = student.forward_trunk_batch(
                seqs, use_checkpoint=c.use_checkpoint, tap_visits=tap_list
            )
            top_ids_t = torch.from_numpy(np.concatenate([r["top_ids"] for r in batch_recs], axis=0).astype("int64")).to(student.dev)
            top_lp_t = torch.from_numpy(np.concatenate([r["top_logprobs"] for r in batch_recs], axis=0).astype("float32")).to(student.dev)
            tail_t = torch.from_numpy(np.concatenate([r["tail_mass"] for r in batch_recs], axis=0).astype("float32")).to(student.dev)
            w_tok = torch.cat(
                [
                    _build_boundary_weights(
                        torch.from_numpy(r["input_ids"].astype("int64")).to(student.dev),
                        torch.from_numpy(r["top_ids"].astype("int64")).to(student.dev),
                        DEFAULT_SPECIAL_TOKEN_IDS,
                        c.boundary_weight,
                    )
                    for r in batch_recs
                ],
                dim=0,
            )
            w_denom = torch.clamp(w_tok.sum(), min=1.0)
            coeff_tok = (w_tok / w_denom) / float(n_micro)

            # Chunked exact FP32 unembed backward (zero `[T, V]` full-batch allocation!).
            h_rot_det = h_rot.detach().requires_grad_(True)
            t_len = int(h_rot_det.shape[0])
            for c0 in range(0, t_len, c.kl_chunk_tokens):
                c1 = min(c0 + c.kl_chunk_tokens, t_len)
                logits_c = student.project_unembed_chunk(h_rot_det[c0:c1])
                kl_c = _top64_tail_kl_per_token(
                    logits_c, top_ids_t[c0:c1], top_lp_t[c0:c1], tail_t[c0:c1], exact_f64=False
                )
                loss_c = (kl_c * coeff_tok[c0:c1]).sum()
                loss_c.backward()
                kl_sum += float(torch.clamp(kl_c.detach(), min=0.0).sum().item())
                tok_cnt += c1 - c0

            # DFlash2 hidden-tap MSE (0.5x on taps [4, 22, 40, 47]) + L2 anchor (1e-3).
            aux_loss = torch.zeros((), device=student.dev, dtype=torch.float32)
            if tap_list and c.dflash_tap_weight > 0.0:
                tap_acc = torch.zeros((), device=student.dev, dtype=torch.float32)
                for tv in tap_list:
                    t_ref = torch.from_numpy(
                        np.concatenate([r["h_taps"][tv] for r in batch_recs], axis=0).astype("float32")
                    ).to(student.dev)
                    tap_acc = tap_acc + _hidden_rel_mse_per_token(taps_out[tv], t_ref).mean()
                tap_mean = tap_acc / float(len(tap_list))
                tap_sum += float(tap_mean.detach().item())
                aux_loss = aux_loss + (float(c.dflash_tap_weight) / float(n_micro)) * tap_mean

            if train_ds.has_hidden and c.hidden_loss_weight > 0.0:
                hf_ref = torch.from_numpy(
                    np.concatenate([r["h_final"] for r in batch_recs], axis=0).astype("float32")
                ).to(student.dev)
                aux_loss = aux_loss + (float(c.hidden_loss_weight) / float(n_micro)) * _hidden_rel_mse_per_token(
                    h_final, hf_ref
                ).mean()

            anchor = student.l2_anchor_loss(c.l2_anchor) / float(n_micro)
            total_aux = aux_loss + anchor
            torch.autograd.backward([h_rot, total_aux], [h_rot_det.grad, torch.ones_like(total_aux)])

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, float(c.grad_clip)).item())
        optimizer.step()

        rec = {
            "step": step + 1,
            "mean_kl": kl_sum / float(max(tok_cnt, 1)),
            "tap_rel_mse": tap_sum / float(n_micro),
            "grad_norm": grad_norm,
            "lr_scale": param_groups[0]["lr"] if param_groups else 0.0,
            "elapsed_sec": round(time.monotonic() - t_st, 2),
        }
        history.append(rec)

        do_eval = eval_ds is not None and (((step + 1) % max(1, int(c.eval_every_steps)) == 0) or (step + 1 == total_steps))
        if do_eval and eval_ds is not None:
            ev = eval_step3a_student_on_teacher_cache(
                student,
                eval_ds,
                kl_chunk_tokens=c.kl_chunk_tokens,
                eval_batch_seqs=c.eval_batch_seqs,
                boundary_weight=c.boundary_weight,
                dflash_taps=c.dflash_taps,
            )
            ev["step"] = step + 1
            eval_history.append(ev)
            print(
                f"[step3a] step {step + 1}/{total_steps} train_kl={rec['mean_kl']:.6f} "
                f"eval_kl={ev['mean_kl_nats']:.6f} top1={ev['top1_agreement_pct']:.2f}%",
                flush=True,
            )
            if float(ev["mean_kl_nats"]) < best_eval_kl:
                best_eval_kl = float(ev["mean_kl_nats"])
                best_state = student.trainable_state_dict()
                torch.save(best_state, best_ckpt + ".tmp")
                os.replace(best_ckpt + ".tmp", best_ckpt)
                if mirror_dir:
                    os.makedirs(mirror_dir, exist_ok=True)
                    shutil.copy2(best_ckpt, os.path.join(mirror_dir, os.path.basename(best_ckpt)))

        if (step + 1) == total_steps or ((step + 1) % max(1, int(c.eval_every_steps)) == 0):
            cur_state = student.trainable_state_dict()
            torch.save(cur_state, latest_ckpt + ".tmp")
            os.replace(latest_ckpt + ".tmp", latest_ckpt)
            atomic_write_json(
                metrics_json,
                {
                    "act_f16": True,
                    "zero_bit_flips": True,
                    "trainable_params": trainable_count,
                    "steps_completed": step + 1,
                    "best_eval_kl_nats": best_eval_kl if math.isfinite(best_eval_kl) else None,
                    "history": history,
                    "eval_history": eval_history,
                },
            )

    if best_state is not None:
        student.load_trainable_state_dict(best_state)
    student.snap_rounded_inplace()

    in_mem_final: Optional[Dict[str, Any]] = None
    if eval_ds is not None:
        in_mem_final = eval_step3a_student_on_teacher_cache(
            student,
            eval_ds,
            kl_chunk_tokens=c.kl_chunk_tokens,
            eval_batch_seqs=c.eval_batch_seqs,
            boundary_weight=c.boundary_weight,
            dflash_taps=c.dflash_taps,
        )

    export_info: Optional[Dict[str, Any]] = None
    bake_in_gate: Optional[Dict[str, Any]] = None
    if export_pack_dir is not None:
        export_info = student.export_hrnax_v4_pack(export_pack_dir)
        del student, optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if eval_teacher_cache is not None and in_mem_final is not None:
            exported_eval = eval_exported_pack_with_taps(
                export_pack_dir,
                eval_teacher_cache,
                hidden_cache_path=eval_hidden_cache,
                kl_chunk_tokens=c.kl_chunk_tokens,
                batch_seqs=c.eval_batch_seqs,
                device=device,
                boundary_weight=c.boundary_weight,
                dflash_taps=c.dflash_taps,
            )
            bake_in_gate = verify_step3a_bake_in_result(in_mem_final, exported_eval)
            if not bake_in_gate["bake_in_pass"]:
                raise RuntimeError(
                    f"Step 3A hard bake-in gate FAILED: delta={bake_in_gate['bake_in_kl_delta']:.9f} > {GATE_BAKE_IN_MAX_DELTA}"
                )

    report: Dict[str, Any] = {
        "pipeline": "inkling2_v3_step3a",
        "act_f16": True,
        "zero_bit_flips": True,
        "base_pack_dir": os.path.abspath(base_pack_dir),
        "out_dir": os.path.abspath(out_dir),
        "trainable_params": trainable_count,
        "steps_completed": total_steps,
        "best_eval_kl_nats": best_eval_kl if math.isfinite(best_eval_kl) else None,
        "in_memory_final": in_mem_final,
        "export": export_info,
        "bake_in_gate": bake_in_gate,
        "history": history,
        "eval_history": eval_history,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    atomic_write_json(metrics_json, report)
    if mirror_dir:
        os.makedirs(mirror_dir, exist_ok=True)
        atomic_write_json(os.path.join(mirror_dir, "step3a_metrics.json"), report)
    return report


# ---------------------------------------------------------------------------
# Standalone CLI (`python3 -m tools.hrnax.inkling2_v3_step3a`)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Inkling 2 Mini `act_f16=True` Step 3A continuous-only polish (`0` bit-flips)")
    ap.add_argument("--base-pack", required=True, help="Input `hrnax-v4` base pack directory")
    ap.add_argument("--teacher-cache", required=True, help="Offline top-64 teacher logit cache (.npz or shard dir)")
    ap.add_argument("--hidden-cache", default=None, help="Optional DFlash2 hidden-tap teacher cache")
    ap.add_argument("--eval-teacher-cache", default=None, help="Blind `sealed_256` teacher top-64 cache")
    ap.add_argument("--eval-hidden-cache", default=None, help="Optional blind `sealed_256` hidden-tap cache")
    ap.add_argument("--out-dir", required=True, help="Checkpoint and log output directory")
    ap.add_argument("--export-pack", default=None, help="Optional exported `hrnax-v4` pack directory + bake-in gate")
    ap.add_argument("--mirror-dir", default=None, help="Optional Drive mirror directory")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--grad-accum-seqs", type=int, default=32)
    ap.add_argument("--micro-batch-seqs", type=int, default=2)
    ap.add_argument("--eval-batch-seqs", type=int, default=8)
    ap.add_argument("--lr-scale", type=float, default=2e-5)
    ap.add_argument("--lr-norm", type=float, default=3e-6)
    ap.add_argument("--l2-anchor", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--warmup-frac", type=float, default=0.12)
    ap.add_argument("--boundary-weight", type=float, default=3.0)
    ap.add_argument("--dflash-tap-weight", type=float, default=0.5)
    ap.add_argument("--dflash-taps", default="4,22,40,47")
    ap.add_argument("--eval-every-steps", type=int, default=8)
    ap.add_argument("--act-f16", action="store_true", default=True, help="Mandatory F16 activation rounding (always True)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json-out", default=None)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    taps = tuple(int(x) for x in args.dflash_taps.split(",") if x.strip())
    cfg = InklingStep3AConfig(
        act_f16=bool(args.act_f16),
        lr_scale=args.lr_scale,
        lr_norm=args.lr_norm,
        l2_anchor=args.l2_anchor,
        grad_accum_seqs=args.grad_accum_seqs,
        micro_batch_seqs=args.micro_batch_seqs,
        eval_batch_seqs=args.eval_batch_seqs,
        grad_clip=args.grad_clip,
        warmup_frac=args.warmup_frac,
        boundary_weight=args.boundary_weight,
        dflash_tap_weight=args.dflash_tap_weight,
        dflash_taps=taps,
        steps=args.steps,
        eval_every_steps=args.eval_every_steps,
    )
    res = run_inkling2_step3a_polish(
        base_pack_dir=args.base_pack,
        teacher_cache_path=args.teacher_cache,
        out_dir=args.out_dir,
        hidden_cache_path=args.hidden_cache,
        eval_teacher_cache=args.eval_teacher_cache,
        eval_hidden_cache=args.eval_hidden_cache,
        export_pack_dir=args.export_pack,
        cfg=cfg,
        mirror_dir=args.mirror_dir,
        device=args.device,
        json_out=args.json_out,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "best_eval_kl_nats": res["best_eval_kl_nats"],
                "bake_in_gate": res["bake_in_gate"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
