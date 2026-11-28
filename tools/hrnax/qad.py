"""Direct-STE Scale + LoRA Quantization-Aware Distillation (QAD) for `hrnax-v1` (Milestone H2).

Implements the three-stage zero-bake-in-loss QAD pipeline (`plans/PLAN-hrnax-H2.md`):
  - **Stage 1 (`cache_teacher_top64`):** Streams native `thinkingmachines/Inkling-2-Mini` via
    `FastInkling2GPU` with chunked GPU unembed (`kl_chunk_tokens=256`), writing resumable
    sharded `.npz` top-64 teacher logit caches (`top_ids int32`, `top_logprobs fp16`,
    `tail_mass fp16`, `input_ids int32`, `seq_lens int32`).
  - **Stage 2 (`train_direct_ste_qad`):** Keeps frozen `hrnax-v1` base codes on GPU (`~14.3 GB`),
    evaluates exact integer mid-riser weights inside the forward pass via custom zero-buffer
    `_DirectSTELinearFn` + visit-level gradient checkpointing + chunked-token unembed KL
    (`kl_chunk_tokens=128`, peak VRAM `<= 40 GB` on A100-SXM4-80GB). Trains per-row `hrq_s`,
    `T8` LoRA (`r=16`), `T4` expert LoRA (`r=8`, zero-init `B=0` so step 0 == PTQ bit-for-bit),
    and gently regularized plain norms (`embed_norm`, `attn_norm`, `q/k/v_input_norm`, `mlp_norm`,
    `norm`; optional `--train-router` / `--train-su` default OFF to keep `dflash2/` taps aligned).
  - **Stage 3 (`export_qad_hrnax_pack`):** Evaluates the identical Direct-STE quantizer into a
    standard `hrnax-v1` safetensors pack (`13.984 GiB` exact, zero runtime LoRA overhead,
    `0.000000` bake-in loss), preserves `embed`, untouched plain trunk, and native `BF16` vision
    tower byte-for-byte, runs `verify_hrnax_pack` (`assert ok`), and reports exact `f64` sealed KL.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import random
import shutil
import time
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
    _group_routed_tokens_torch,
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
from .pack_writer import (
    AUX_FILES_TO_COPY,
    GIB,
    ShardedSafetensorsWriter,
    _write_sha256sums,
    verify_hrnax_pack,
)
from .quant import (
    MIN_SCALE_F16,
    dequant_hrnax_torch,
    pack_i4_le_torch,
    unpack_i4_le_torch,
)
from .rotation import full_row_rotate_torch

DEFAULT_SPECIAL_TOKEN_IDS: Tuple[int, ...] = tuple(sorted(INKLING_SPECIAL_TOKENS.values()))


# ---------------------------------------------------------------------------
# Pure functional causal convs (100% out-of-place for autograd + checkpoint)
# ---------------------------------------------------------------------------


def _static_conv_autograd(x, w_ck):
    import torch

    t_len, c_dim = x.shape
    k = int(w_ck.shape[1])
    padded = torch.cat([x.new_zeros((k - 1, c_dim)), x], dim=0)
    acc = x.new_zeros((t_len, c_dim))
    for j in range(k):
        acc = acc + padded[j : j + t_len] * w_ck[:, j].unsqueeze(0)
    return (acc + x) / math.sqrt(float(k + 1))


def _static_conv_batched(x, w_ck, lens: Tuple[int, ...]):
    import torch

    if len(lens) == 1:
        return _static_conv_autograd(x, w_ck)
    return torch.cat([_static_conv_autograd(c, w_ck) for c in torch.split(x, lens, dim=0)], dim=0)


def _dynamic_conv_autograd(x, taps, sw_kc, heads: int):
    import torch

    t_len, c_dim = x.shape
    k = int(sw_kc.shape[0])
    per = c_dim // heads
    padded = torch.cat([x.new_zeros((k - 1, c_dim)), x], dim=0)
    tp = taps.reshape(t_len, heads, k)
    acc = x.new_zeros((t_len, c_dim))
    for lag in range(k):
        dyn = tp[:, :, lag].repeat_interleave(per, dim=1)
        acc = acc + (sw_kc[lag].unsqueeze(0) + dyn) * padded[k - 1 - lag : k - 1 - lag + t_len]
    return (acc + x) / math.sqrt(float(2 * k + 1))


# ---------------------------------------------------------------------------
# Exact Direct-STE primitives (zero [N, K] activation save; 0.0 bake-in loss)
# ---------------------------------------------------------------------------


def _ste_f16(x):
    """Round to IEEE F16 in forward pass with identity STE gradient."""
    import torch

    x_f16 = x.to(torch.float16).to(x.dtype)
    return x + (x_f16 - x).detach()


def _ste_bf16(x):
    """Round to BF16 in forward pass with identity STE gradient (exact match to exported BF16)."""
    import torch

    x_bf16 = x.to(torch.bfloat16).to(x.dtype)
    return x + (x_bf16 - x).detach()


def _ste_su_f16(su_master):
    """Sign-preserving F16 STE for optional trainable `hrq_su`."""
    import torch

    sign = torch.where(su_master < 0, -torch.ones_like(su_master), torch.ones_like(su_master))
    mag = torch.clamp(su_master.abs(), min=0.125, max=8.0)
    clamped = sign * mag
    f16 = clamped.to(torch.float16).to(su_master.dtype)
    return clamped + (f16 - clamped).detach()


def _compute_direct_ste_parts(
    q_init_packed,
    s_master,
    lora_A,
    lora_B,
    bits: int,
    block_size: Optional[int],
):
    """Exact shared Direct-STE quantizer used identically by training forward, backward, and export.

    Formula:
      s_f16 = F16(clamp(s_master, MIN_SCALE_F16, 65504.0))
      u     = (q_init + 0.5) + (lora_B @ lora_A) / s_f16
      q_int = clamp(floor(u), q_min, q_max)
      W_eff = s_f16 * (q_int + 0.5)

    Step 0 (`lora_B == 0`, `s_master == s_init`):
      u = q_init + 0.5 -> floor(u) = q_init (0.5 margin from every boundary -> bit-identical to PTQ!).
    Export (Stage 3):
      q_final = q_int, s_final = s_f16 -> W_export == W_eff bit-for-bit (0.000000 bake-in loss!).
    """
    import torch

    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1

    q_i8 = unpack_i4_le_torch(q_init_packed) if bits == 4 else q_init_packed.to(torch.int8)
    q_init_f32 = q_i8.to(torch.float32)
    n, k = int(q_init_f32.shape[0]), int(q_init_f32.shape[1])

    s_clamped = torch.clamp(s_master.to(torch.float32), min=MIN_SCALE_F16, max=65504.0)
    s_f16_t = s_clamped.to(torch.float16)
    s_f32 = s_f16_t.to(torch.float32)

    if block_size is None:
        s_bcast = s_f32.unsqueeze(1)  # [N, 1]
    else:
        nb = k // block_size
        s_bcast = s_f32.unsqueeze(-1).expand(n, nb, block_size).reshape(n, k)

    if lora_A is not None and lora_B is not None:
        delta = lora_B.to(torch.float32) @ lora_A.to(torch.float32)
        u = (q_init_f32 + 0.5) + delta / s_bcast
    else:
        delta = None
        u = q_init_f32 + 0.5

    q_int = torch.clamp(torch.floor(u), float(q_min), float(q_max))
    q_mid = q_int + 0.5
    w_eff = s_bcast * q_mid
    return q_int, q_mid, u, delta, s_f16_t, s_bcast, w_eff, q_min, q_max


def _direct_ste_linear_autograd_ref(
    x_rot,
    q_init_packed,
    s_master,
    lora_A,
    lora_B,
    bits: int,
    block_size: Optional[int] = None,
):
    """Pure PyTorch autograd reference for `_DirectSTELinearFn` (used for unit-test grad parity)."""
    import torch

    q_min = -(1 << (bits - 1))
    q_max = (1 << (bits - 1)) - 1
    q_i8 = unpack_i4_le_torch(q_init_packed) if bits == 4 else q_init_packed.to(torch.int8)
    q_init_f32 = q_i8.to(torch.float32)
    n, k = int(q_init_f32.shape[0]), int(q_init_f32.shape[1])

    s_clamped = torch.clamp(s_master, min=MIN_SCALE_F16, max=65504.0)
    s_f16 = s_clamped.to(torch.float16).to(torch.float32)
    s_ste = s_clamped + (s_f16 - s_clamped).detach()

    if block_size is None:
        s_bcast = s_ste.unsqueeze(1)
    else:
        nb = k // block_size
        s_bcast = s_ste.unsqueeze(-1).expand(n, nb, block_size).reshape(n, k)

    if lora_A is not None and lora_B is not None:
        delta = lora_B @ lora_A
        u = (q_init_f32 + 0.5) + delta / s_bcast
    else:
        u = q_init_f32 + 0.5

    q_int = torch.clamp(torch.floor(u), float(q_min), float(q_max))
    q_mid = q_int + 0.5
    u_clamped = torch.clamp(u, float(q_min), float(q_max) + 1.0)
    q_mid_ste = u_clamped + (q_mid - u_clamped).detach()
    w_eff = s_bcast * q_mid_ste
    return x_rot @ w_eff.T


_COMPILED_STE_KERNELS: Optional[Dict[str, Any]] = None


def _get_compiled_ste_kernels() -> Dict[str, Any]:
    global _COMPILED_STE_KERNELS
    if _COMPILED_STE_KERNELS is not None:
        return _COMPILED_STE_KERNELS
    import torch

    try:
        import torch._dynamo as _dyn

        _dyn.config.cache_size_limit = max(int(getattr(_dyn.config, "cache_size_limit", 8)), 64)
    except Exception:
        pass

    def _ste_w_t4_impl(q_pk, s, a_t, b_t):
        lo = (q_pk & 0x0F).to(torch.int8)
        lo = torch.where(lo >= 8, lo - 16, lo)
        hi = ((q_pk >> 4) & 0x0F).to(torch.int8)
        hi = torch.where(hi >= 8, hi - 16, hi)
        q_f = torch.stack((lo, hi), dim=-1).reshape(q_pk.shape[0], q_pk.shape[1] * 2).to(torch.float32)
        s_f32 = torch.clamp(s.to(torch.float32), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).to(torch.float32).unsqueeze(1)
        delta = b_t.to(torch.float32) @ a_t.to(torch.float32)
        u = (q_f + 0.5) + delta / s_f32
        q_mid = torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5
        return (s_f32 * q_mid).to(torch.bfloat16)

    def _ste_bwd_t4_impl(q_pk, s, a_t, b_t, grad_w_bf16):
        lo = (q_pk & 0x0F).to(torch.int8)
        lo = torch.where(lo >= 8, lo - 16, lo)
        hi = ((q_pk >> 4) & 0x0F).to(torch.int8)
        hi = torch.where(hi >= 8, hi - 16, hi)
        q_f = torch.stack((lo, hi), dim=-1).reshape(q_pk.shape[0], q_pk.shape[1] * 2).to(torch.float32)
        s_f32_raw = s.to(torch.float32)
        s_f32 = torch.clamp(s_f32_raw, min=MIN_SCALE_F16, max=65504.0).to(torch.float16).to(torch.float32).unsqueeze(1)
        delta = b_t.to(torch.float32) @ a_t.to(torch.float32)
        u = (q_f + 0.5) + delta / s_f32
        q_mid = torch.clamp(torch.floor(u), -8.0, 7.0) + 0.5
        w_bf16 = (s_f32 * q_mid).to(torch.bfloat16)
        in_range = (u >= -8.0) & (u <= 8.0)
        dW_ds = torch.where(in_range, q_mid - delta / s_f32, q_mid)
        gw_f32 = grad_w_bf16.to(torch.float32)
        g_s = (gw_f32 * dW_ds).sum(dim=1)
        s_in = (s_f32_raw >= MIN_SCALE_F16) & (s_f32_raw <= 65504.0)
        grad_s = torch.where(s_in, g_s, torch.zeros_like(g_s))
        grad_delta = torch.where(in_range, gw_f32, torch.zeros_like(gw_f32)).to(torch.bfloat16)
        return w_bf16, grad_s, grad_delta

    def _ste_w_t8_impl(q_i8, s, a_t, b_t):
        q_f = q_i8.to(torch.float32)
        s_f32 = torch.clamp(s.to(torch.float32), min=MIN_SCALE_F16, max=65504.0).to(torch.float16).to(torch.float32).unsqueeze(1)
        delta = b_t.to(torch.float32) @ a_t.to(torch.float32)
        u = (q_f + 0.5) + delta / s_f32
        q_mid = torch.clamp(torch.floor(u), -128.0, 127.0) + 0.5
        return (s_f32 * q_mid).to(torch.bfloat16)

    def _ste_bwd_t8_impl(q_i8, s, a_t, b_t, grad_w_bf16):
        q_f = q_i8.to(torch.float32)
        s_f32_raw = s.to(torch.float32)
        s_f32 = torch.clamp(s_f32_raw, min=MIN_SCALE_F16, max=65504.0).to(torch.float16).to(torch.float32).unsqueeze(1)
        delta = b_t.to(torch.float32) @ a_t.to(torch.float32)
        u = (q_f + 0.5) + delta / s_f32
        q_mid = torch.clamp(torch.floor(u), -128.0, 127.0) + 0.5
        w_bf16 = (s_f32 * q_mid).to(torch.bfloat16)
        in_range = (u >= -128.0) & (u <= 128.0)
        dW_ds = torch.where(in_range, q_mid - delta / s_f32, q_mid)
        gw_f32 = grad_w_bf16.to(torch.float32)
        g_s = (gw_f32 * dW_ds).sum(dim=1)
        s_in = (s_f32_raw >= MIN_SCALE_F16) & (s_f32_raw <= 65504.0)
        grad_s = torch.where(s_in, g_s, torch.zeros_like(g_s))
        grad_delta = torch.where(in_range, gw_f32, torch.zeros_like(gw_f32)).to(torch.bfloat16)
        return w_bf16, grad_s, grad_delta

    _COMPILED_STE_KERNELS = {
        "w_t4": torch.compile(_ste_w_t4_impl),
        "bwd_t4": torch.compile(_ste_bwd_t4_impl),
        "w_t8": torch.compile(_ste_w_t8_impl),
        "bwd_t8": torch.compile(_ste_bwd_t8_impl),
    }
    return _COMPILED_STE_KERNELS


def _make_direct_ste_linear_fn():
    import torch

    class _DirectSTELinearFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x_rot,
            q_init_packed,
            s_master,
            lora_A,
            lora_B,
            bits: int,
            block_size: Optional[int],
            fast_bf16: bool,
        ):
            ctx.bits = int(bits)
            ctx.block_size = block_size
            ctx.fast_bf16 = bool(
                fast_bf16 and x_rot.is_cuda and block_size is None and lora_A is not None and lora_B is not None
            )
            ctx.save_for_backward(x_rot, q_init_packed, s_master, lora_A, lora_B)
            with torch.no_grad():
                if ctx.fast_bf16:
                    ks = _get_compiled_ste_kernels()
                    w_bf16 = (
                        ks["w_t4"](q_init_packed, s_master, lora_A, lora_B)
                        if bits == 4
                        else ks["w_t8"](q_init_packed, s_master, lora_A, lora_B)
                    )
                    return (x_rot.to(torch.bfloat16) @ w_bf16.T).to(torch.float32)
                _, _, _, _, _, _, w_eff, _, _ = _compute_direct_ste_parts(
                    q_init_packed, s_master, lora_A, lora_B, bits=bits, block_size=block_size
                )
                return x_rot @ w_eff.T

        @staticmethod
        def backward(ctx, grad_y):
            x_rot, q_init_packed, s_master, lora_A, lora_B = ctx.saved_tensors
            bits = ctx.bits
            block_size = ctx.block_size
            needs = ctx.needs_input_grad

            with torch.no_grad():
                if ctx.fast_bf16:
                    ks = _get_compiled_ste_kernels()
                    gy_bf16 = grad_y.to(torch.bfloat16)
                    if needs[2] or needs[3] or needs[4]:
                        gw_bf16 = gy_bf16.T @ x_rot.to(torch.bfloat16)
                        w_bf16, grad_s_raw, grad_delta_bf16 = (
                            ks["bwd_t4"](q_init_packed, s_master, lora_A, lora_B, gw_bf16)
                            if bits == 4
                            else ks["bwd_t8"](q_init_packed, s_master, lora_A, lora_B, gw_bf16)
                        )
                        grad_x = (gy_bf16 @ w_bf16).to(torch.float32) if needs[0] else None
                        grad_s = grad_s_raw if needs[2] else None
                        grad_A = (lora_B.to(torch.bfloat16).T @ grad_delta_bf16).to(torch.float32) if needs[3] else None
                        grad_B = (grad_delta_bf16 @ lora_A.to(torch.bfloat16).T).to(torch.float32) if needs[4] else None
                    else:
                        w_bf16 = (
                            ks["w_t4"](q_init_packed, s_master, lora_A, lora_B)
                            if bits == 4
                            else ks["w_t8"](q_init_packed, s_master, lora_A, lora_B)
                        )
                        grad_x = (gy_bf16 @ w_bf16).to(torch.float32) if needs[0] else None
                        grad_s = grad_A = grad_B = None
                    return grad_x, None, grad_s, grad_A, grad_B, None, None, None

                _, q_mid, u, delta, _, s_bcast, w_eff, q_min, q_max = _compute_direct_ste_parts(
                    q_init_packed, s_master, lora_A, lora_B, bits=bits, block_size=block_size
                )
                grad_x = (grad_y @ w_eff) if needs[0] else None

                grad_s = None
                grad_A = None
                grad_B = None
                if needs[2] or needs[3] or needs[4]:
                    grad_w = grad_y.T @ x_rot  # [N, K]
                    in_range = (u >= float(q_min)) & (u <= float(q_max) + 1.0)
                    if needs[2]:
                        dW_ds = (
                            q_mid
                            if delta is None
                            else torch.where(in_range, q_mid - delta / s_bcast, q_mid)
                        )
                        g_s_elem = grad_w * dW_ds
                        if block_size is None:
                            g_s = g_s_elem.sum(dim=1)
                        else:
                            n, k = int(grad_w.shape[0]), int(grad_w.shape[1])
                            g_s = g_s_elem.reshape(n, k // block_size, block_size).sum(dim=2)
                        s_in_range = (s_master >= MIN_SCALE_F16) & (s_master <= 65504.0)
                        grad_s = torch.where(s_in_range, g_s, torch.zeros_like(g_s))

                    if lora_A is not None and lora_B is not None and (needs[3] or needs[4]):
                        grad_delta = torch.where(in_range, grad_w, torch.zeros_like(grad_w))
                        if needs[3]:
                            grad_A = lora_B.T @ grad_delta
                        if needs[4]:
                            grad_B = grad_delta @ lora_A.T

            return grad_x, None, grad_s, grad_A, grad_B, None, None, None

    return _DirectSTELinearFn


_DIRECT_STE_FN = None


def direct_ste_linear(
    x_rot,
    q_init_packed,
    s_master,
    lora_A,
    lora_B,
    bits: int,
    block_size: Optional[int] = None,
    fast_bf16: bool = False,
):
    """Apply zero-buffer Direct-STE quantized linear `x_rot @ W_eff.T`."""
    global _DIRECT_STE_FN
    if _DIRECT_STE_FN is None:
        _DIRECT_STE_FN = _make_direct_ste_linear_fn()
    return _DIRECT_STE_FN.apply(x_rot, q_init_packed, s_master, lora_A, lora_B, bits, block_size, bool(fast_bf16))


# ---------------------------------------------------------------------------
# Stage 1: Resumable Offline Top-64 Teacher Logit Cache (`FastInkling2GPU`)
# ---------------------------------------------------------------------------


def _load_jsonl_sequences(jsonl_path: str, max_seqs: Optional[int] = None) -> List[List[int]]:
    seqs: List[List[int]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids = obj["input_ids"] if isinstance(obj, dict) else obj
            ids = [int(t) for t in ids]
            if ids:
                seqs.append(ids)
            if max_seqs is not None and len(seqs) >= max_seqs:
                break
    if not seqs:
        raise ValueError(f"no sequences loaded from {jsonl_path}")
    return seqs


def _seq_batch_fingerprint(seqs: Sequence[Sequence[int]]) -> str:
    h = hashlib.sha256()
    for s in seqs:
        h.update((",".join(str(int(t)) for t in s) + "\n").encode("ascii"))
    return h.hexdigest()


def cache_teacher_top64(
    src_dir: str,
    tokens_jsonl: str,
    out_path: str,
    top_k: int = 64,
    batch_seqs: int = 32,
    shard_seqs: int = 128,
    kl_chunk_tokens: int = 256,
    chunk_experts: int = 32,
    max_seqs: Optional[int] = None,
    device: str = "cuda",
    resident_experts: Any = "auto",
) -> Dict[str, Any]:
    """Stage 1: Cache top-64 teacher log-probs + tail mass from native Inkling 2 via `FastInkling2GPU`.

    - If `out_path` ends with `.npz`, writes a single `.npz` file (matching `sealed_256_teacher_top64.npz`).
    - Otherwise treats `out_path` as a resumable shard directory (`shard_00000.npz`, ..., `manifest.json`),
      skipping already-verified shards on resume.
    """
    import numpy as np
    import torch

    seqs = _load_jsonl_sequences(tokens_jsonl, max_seqs=max_seqs)
    single_file = out_path.endswith(".npz")
    if single_file:
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        shard_ranges = [(0, len(seqs), os.path.abspath(out_path))]
    else:
        os.makedirs(out_path, exist_ok=True)
        shard_ranges = []
        for s_idx, i0 in enumerate(range(0, len(seqs), shard_seqs)):
            i1 = min(i0 + shard_seqs, len(seqs))
            shard_ranges.append((i0, i1, os.path.join(os.path.abspath(out_path), f"shard_{s_idx:05d}.npz")))

    # Check which shards already exist and match sequence fingerprints (resume support!).
    pending: List[Tuple[int, int, str, str]] = []
    skipped_shards = 0
    for i0, i1, spath in shard_ranges:
        fp = _seq_batch_fingerprint(seqs[i0:i1])
        if os.path.isfile(spath):
            try:
                with np.load(spath) as z:
                    exp_lens = np.asarray([len(s) for s in seqs[i0:i1]], dtype=np.int32)
                    exp_in = np.asarray([t for s in seqs[i0:i1] for t in s], dtype=np.int32)
                    if (
                        "top_ids" in z
                        and "top_logprobs" in z
                        and "tail_mass" in z
                        and np.array_equal(z["seq_lens"], exp_lens)
                        and np.array_equal(z["input_ids"], exp_in)
                        and int(z["top_ids"].shape[0]) == int(exp_in.shape[0])
                    ):
                        skipped_shards += 1
                        continue
            except Exception:
                pass
        pending.append((i0, i1, spath, fp))

    t0 = time.monotonic()
    computed_shards = 0
    if pending:
        with FastInkling2GPU(
            src_dir,
            act_f16=False,
            torch_device=device,
            resident_experts=resident_experts,
            load_unembed=True,
        ) as runner:
            unembed_ctx = runner.prepare_unembed()
            unpadded_vocab = int(runner.tcfg["unpadded_vocab_size"])
            k_eff = min(int(top_k), unpadded_vocab)

            for shard_num, (i0, i1, spath, _fp) in enumerate(pending, start=1):
                t_s0 = time.monotonic()
                shard_sub = seqs[i0:i1]
                ids_chunks: List[Any] = []
                lp_chunks: List[Any] = []
                tail_chunks: List[Any] = []
                in_chunks: List[Any] = []
                lens_list: List[int] = []

                for b0 in range(0, len(shard_sub), batch_seqs):
                    batch = shard_sub[b0 : b0 + batch_seqs]
                    h_list = runner.forward_logits_batch(
                        batch,
                        chunk_experts=chunk_experts,
                        compute_logits=False,
                        return_unembed_hidden=True,
                        return_torch_hidden=True,
                    )
                    with torch.no_grad():
                        for seq_ids, h_seq in zip(batch, h_list):
                            t_len = int(h_seq.shape[0])
                            for c0 in range(0, t_len, kl_chunk_tokens):
                                c1 = min(c0 + kl_chunk_tokens, t_len)
                                logits_c = runner.project_unembed_logits_torch(h_seq[c0:c1], unembed_ctx)
                                log_p = torch.log_softmax(logits_c.to(torch.float64), dim=-1)
                                top_lp_t, top_idx_t = torch.topk(
                                    log_p, k=k_eff, dim=-1, largest=True, sorted=True
                                )
                                tail_t = torch.clamp(1.0 - torch.exp(top_lp_t).sum(dim=-1), min=0.0, max=1.0)
                                top_lp_safe = torch.clamp(top_lp_t, min=-65000.0, max=0.0)
                                ids_chunks.append(top_idx_t.cpu().numpy().astype(np.int32))
                                lp_chunks.append(top_lp_safe.cpu().numpy().astype(np.float16))
                                tail_chunks.append(tail_t.cpu().numpy().astype(np.float16))
                            in_chunks.append(np.asarray(seq_ids, dtype=np.int32))
                            lens_list.append(len(seq_ids))

                tmp_path = spath + ".tmp"
                with open(tmp_path, "wb") as fh:
                    np.savez(
                        fh,
                        top_ids=np.concatenate(ids_chunks, axis=0),
                        top_logprobs=np.concatenate(lp_chunks, axis=0),
                        tail_mass=np.concatenate(tail_chunks, axis=0),
                        input_ids=np.concatenate(in_chunks, axis=0),
                        seq_lens=np.asarray(lens_list, dtype=np.int32),
                    )
                os.replace(tmp_path, spath)
                computed_shards += 1
                print(
                    f"[cache-teacher] shard {shard_num}/{len(pending)} "
                    f"(seqs {i0}..{i1}, {sum(lens_list):,} toks) -> {os.path.basename(spath)} "
                    f"in {time.monotonic() - t_s0:.1f}s",
                    flush=True,
                )

    total_bytes = sum(os.path.getsize(sp) for _, _, sp in shard_ranges)
    total_tokens = sum(len(s) for s in seqs)
    summary = {
        "out_path": os.path.abspath(out_path),
        "single_file": single_file,
        "num_sequences": len(seqs),
        "total_tokens": total_tokens,
        "top_k": int(top_k),
        "shards": [os.path.basename(sp) for _, _, sp in shard_ranges],
        "computed_shards": computed_shards,
        "resumed_skipped_shards": skipped_shards,
        "total_bytes": total_bytes,
        "elapsed_sec": time.monotonic() - t0,
    }
    if not single_file:
        man_path = os.path.join(os.path.abspath(out_path), "manifest.json")
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


def cache_teacher_hidden_taps(
    src_dir: str,
    tokens_jsonl: str,
    out_path: str,
    tap_visits: Sequence[int] = (17, 41),
    batch_seqs: int = 32,
    shard_seqs: int = 128,
    chunk_experts: int = 32,
    max_seqs: Optional[int] = None,
    device: str = "cuda",
    resident_experts: Any = "auto",
) -> Dict[str, Any]:
    """Cache FP16 teacher hidden-state targets (`h_final` + selected visit taps) without unembed."""
    import numpy as np
    import torch

    seqs = _load_jsonl_sequences(tokens_jsonl, max_seqs=max_seqs)
    taps_sorted = tuple(sorted(set(int(v) for v in tap_visits)))
    single_file = out_path.endswith(".npz")
    if single_file:
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        shard_ranges = [(0, len(seqs), os.path.abspath(out_path))]
    else:
        os.makedirs(out_path, exist_ok=True)
        shard_ranges = []
        for s_idx, i0 in enumerate(range(0, len(seqs), shard_seqs)):
            i1 = min(i0 + shard_seqs, len(seqs))
            shard_ranges.append((i0, i1, os.path.join(os.path.abspath(out_path), f"shard_{s_idx:05d}.npz")))

    pending: List[Tuple[int, int, str]] = []
    skipped_shards = 0
    for i0, i1, spath in shard_ranges:
        if os.path.isfile(spath):
            try:
                with np.load(spath) as z:
                    exp_lens = np.asarray([len(s) for s in seqs[i0:i1]], dtype=np.int32)
                    exp_in = np.asarray([t for s in seqs[i0:i1] for t in s], dtype=np.int32)
                    exp_taps = np.asarray(list(taps_sorted), dtype=np.int32)
                    if (
                        "h_final" in z
                        and "tap_visits" in z
                        and np.array_equal(z["tap_visits"], exp_taps)
                        and np.array_equal(z["seq_lens"], exp_lens)
                        and np.array_equal(z["input_ids"], exp_in)
                        and all(f"h_v{v}" in z for v in taps_sorted)
                    ):
                        skipped_shards += 1
                        continue
            except Exception:
                pass
        pending.append((i0, i1, spath))

    t0 = time.monotonic()
    computed_shards = 0
    if pending:
        with FastInkling2GPU(
            src_dir,
            act_f16=False,
            torch_device=device,
            resident_experts=resident_experts,
            load_unembed=False,
        ) as runner:
            for shard_num, (i0, i1, spath) in enumerate(pending, start=1):
                t_s0 = time.monotonic()
                shard_sub = seqs[i0:i1]
                hfin_chunks: List[Any] = []
                tap_chunks: Dict[int, List[Any]] = {v: [] for v in taps_sorted}
                in_chunks: List[Any] = []
                lens_list: List[int] = []

                for b0 in range(0, len(shard_sub), batch_seqs):
                    batch = shard_sub[b0 : b0 + batch_seqs]
                    h_list, taps_batch = runner.forward_logits_batch(
                        batch,
                        chunk_experts=chunk_experts,
                        compute_logits=False,
                        return_unembed_hidden=True,
                        return_torch_hidden=True,
                        tap_visits=taps_sorted,
                        return_taps=True,
                    )
                    with torch.no_grad():
                        for bi, (seq_ids, h_seq) in enumerate(zip(batch, h_list)):
                            hfin_chunks.append(h_seq.to(torch.float16).cpu().numpy())
                            for v in taps_sorted:
                                tap_chunks[v].append(taps_batch[v][bi].to(torch.float16).cpu().numpy())
                            in_chunks.append(np.asarray(seq_ids, dtype=np.int32))
                            lens_list.append(len(seq_ids))

                arrays: Dict[str, Any] = {
                    "h_final": np.concatenate(hfin_chunks, axis=0),
                    "tap_visits": np.asarray(list(taps_sorted), dtype=np.int32),
                    "input_ids": np.concatenate(in_chunks, axis=0),
                    "seq_lens": np.asarray(lens_list, dtype=np.int32),
                }
                for v in taps_sorted:
                    arrays[f"h_v{v}"] = np.concatenate(tap_chunks[v], axis=0)

                tmp_path = spath + ".tmp"
                with open(tmp_path, "wb") as fh:
                    np.savez(fh, **arrays)
                os.replace(tmp_path, spath)
                computed_shards += 1
                print(
                    f"[cache-hidden] shard {shard_num}/{len(pending)} "
                    f"(seqs {i0}..{i1}, {sum(lens_list):,} toks, taps={list(taps_sorted)}) -> "
                    f"{os.path.basename(spath)} in {time.monotonic() - t_s0:.1f}s",
                    flush=True,
                )

    total_bytes = sum(os.path.getsize(sp) for _, _, sp in shard_ranges)
    total_tokens = sum(len(s) for s in seqs)
    summary = {
        "out_path": os.path.abspath(out_path),
        "single_file": single_file,
        "num_sequences": len(seqs),
        "total_tokens": total_tokens,
        "tap_visits": list(taps_sorted),
        "shards": [os.path.basename(sp) for _, _, sp in shard_ranges],
        "computed_shards": computed_shards,
        "resumed_skipped_shards": skipped_shards,
        "total_bytes": total_bytes,
        "elapsed_sec": time.monotonic() - t0,
    }
    if not single_file:
        man_path = os.path.join(os.path.abspath(out_path), "manifest.json")
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# Teacher Top-64 (+ Optional Hidden-State) Cache Reader
# ---------------------------------------------------------------------------


class TeacherTop64Dataset:
    """Streams sequences + teacher top-64 targets (and optional hidden taps) from `.npz` or shard dir."""

    def __init__(self, cache_path: str, hidden_cache_path: Optional[str] = None) -> None:
        import numpy as np

        abs_p = os.path.abspath(cache_path)
        if os.path.isfile(abs_p):
            self.shard_paths = [abs_p]
        elif os.path.isdir(abs_p):
            self.shard_paths = sorted(glob.glob(os.path.join(abs_p, "shard_*.npz")))
            if not self.shard_paths:
                raise FileNotFoundError(f"no shard_*.npz files found in {abs_p}")
        else:
            raise FileNotFoundError(f"teacher cache not found: {abs_p}")

        self.hidden_shard_paths: Optional[List[str]] = None
        self.tap_visits: Tuple[int, ...] = ()
        if hidden_cache_path is not None:
            abs_h = os.path.abspath(hidden_cache_path)
            if os.path.isfile(abs_h):
                self.hidden_shard_paths = [abs_h]
            elif os.path.isdir(abs_h):
                self.hidden_shard_paths = sorted(glob.glob(os.path.join(abs_h, "shard_*.npz")))
                if not self.hidden_shard_paths:
                    raise FileNotFoundError(f"no hidden shard_*.npz files found in {abs_h}")
            else:
                raise FileNotFoundError(f"hidden cache not found: {abs_h}")
            if len(self.hidden_shard_paths) != len(self.shard_paths):
                raise ValueError(
                    f"hidden shard count {len(self.hidden_shard_paths)} != logit shard count {len(self.shard_paths)}"
                )
            with np.load(self.hidden_shard_paths[0]) as hz0:
                self.tap_visits = tuple(int(v) for v in hz0["tap_visits"].tolist())

        self.has_hidden: bool = self.hidden_shard_paths is not None
        self.index: List[Tuple[int, int, int, int]] = []  # (shard_idx, seq_in_shard, pos0, pos1)
        self.total_tokens = 0
        for s_idx, sp in enumerate(self.shard_paths):
            with np.load(sp) as z:
                lens = z["seq_lens"].tolist()
            if self.hidden_shard_paths is not None:
                with np.load(self.hidden_shard_paths[s_idx]) as hz:
                    h_lens = hz["seq_lens"].tolist()
                if h_lens != lens:
                    raise ValueError(f"hidden cache seq_lens mismatch on shard {s_idx}")
            pos = 0
            for local_i, ln in enumerate(lens):
                ln_i = int(ln)
                self.index.append((s_idx, local_i, pos, pos + ln_i))
                pos += ln_i
                self.total_tokens += ln_i
        self._shard_cache: Dict[int, Dict[str, Any]] = {}
        self._max_cached_shards = 32

    def __len__(self) -> int:
        return len(self.index)

    def _load_shard(self, shard_idx: int) -> Dict[str, Any]:
        import numpy as np

        cached = self._shard_cache.get(shard_idx)
        if cached is not None:
            return cached
        if len(self._shard_cache) >= self._max_cached_shards:
            self._shard_cache.pop(next(iter(self._shard_cache)))
        with np.load(self.shard_paths[shard_idx]) as z:
            arrs: Dict[str, Any] = {
                "top_ids": z["top_ids"].copy(),
                "top_logprobs": z["top_logprobs"].copy(),
                "tail_mass": z["tail_mass"].copy(),
                "input_ids": z["input_ids"].copy(),
            }
        if self.hidden_shard_paths is not None:
            with np.load(self.hidden_shard_paths[shard_idx]) as hz:
                arrs["h_final"] = hz["h_final"].copy()
                for v in self.tap_visits:
                    arrs[f"h_v{v}"] = hz[f"h_v{v}"].copy()
        self._shard_cache[shard_idx] = arrs
        return arrs

    def get_sequence(self, idx: int) -> Dict[str, Any]:
        s_idx, _local_i, p0, p1 = self.index[idx]
        arrs = self._load_shard(s_idx)
        rec: Dict[str, Any] = {
            "input_ids": arrs["input_ids"][p0:p1],
            "top_ids": arrs["top_ids"][p0:p1],
            "top_logprobs": arrs["top_logprobs"][p0:p1],
            "tail_mass": arrs["tail_mass"][p0:p1],
        }
        if self.has_hidden:
            rec["h_final"] = arrs["h_final"][p0:p1]
            rec["h_taps"] = {v: arrs[f"h_v{v}"][p0:p1] for v in self.tap_visits}
        return rec


# ---------------------------------------------------------------------------
# Stage 2: Direct-STE Scale + LoRA QAD Model (`DirectSTEInkling2`)
# ---------------------------------------------------------------------------


def _make_direct_ste_model_class():
    import torch
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    class DirectSTEInkling2(nn.Module):
        """Trainable Direct-STE `hrnax-v1` Inkling 2 model with zero bake-in loss.

        Frozen base `hrnax-v1` codes (`I8` / packed `U8`) stay compact on GPU (`~14.3 GB` on 26.4B Mini).
        Trainable FP32 master parameters:
          - All per-row `hrq_s` scales (STE -> F16, clamped `>= MIN_SCALE_F16`)
          - LoRA adapters `r = lora_rank_t8` (`16`) on `T8` attention & `unembed` (`B = 0` init)
          - LoRA adapters `r = lora_rank_t4` (`8`) on all routed experts (`B = 0` init)
          - Plain trunk norms (`embed_norm`, `norm`, `attn_norm`, `q/k/v_input_norm`, `mlp_norm`, STE -> BF16)
          - Optional `--train-su` and `--train-router` (both default OFF to keep `dflash2/` taps rock-solid)
        """

        def __init__(
            self,
            base_pack_dir: str,
            device: str = "cuda",
            lora_rank_t8: int = 16,
            lora_rank_t4: int = 8,
            train_norms: bool = True,
            train_su: bool = False,
            train_router: bool = False,
            freeze_attn: bool = False,
            freeze_unembed: bool = False,
            freeze_norms: bool = False,
            seed: int = 20261126,
        ) -> None:
            super().__init__()
            self.base_pack_dir = os.path.abspath(base_pack_dir)
            dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
            self.device_str = dev_str
            self.dev = torch.device(dev_str)
            self.cfg = load_config(self.base_pack_dir)
            self.tcfg = self.cfg["text_config"]
            self.qcfg = self.cfg.get("quantization_config") or {}
            fmt_ver = int(self.qcfg.get("format_version", 0))
            if self.qcfg.get("quant_method") != "hrnax" or fmt_ver not in (1, 4):
                raise ValueError(f"expected hrnax-v1 or hrnax-v4 base pack, got {self.qcfg}")
            self.format_version = fmt_ver
            self.block_size: Optional[int] = self.qcfg.get("block_size")
            if fmt_ver == 4:
                expert_tiers = self.qcfg.get("expert_tiers") or []
                attn_tiers = self.qcfg.get("attn_tiers") or []
                self.t8_layers = {l for l, tier in enumerate(expert_tiers) if str(tier) == "t8"}
                self.attn_t4_layers = {l for l, tier in enumerate(attn_tiers) if str(tier) == "t4"}
                if any(str(tier) == "bf16" for tier in attn_tiers):
                    raise ValueError("DirectSTEInkling2 does not support BF16 attention layers")
                self.head_tier = str(self.qcfg.get("head_tier", "t8"))
                self.head_t8_rows: Optional[int] = self.qcfg.get("head_t8_rows")
            else:
                self.t8_layers = set(int(x) for x in self.qcfg.get("t8_expert_layers", []))
                self.attn_t4_layers = set()
                self.head_tier = "t8"
                self.head_t8_rows = None
            self.int8_embed = bool(self.qcfg.get("int8_embed", False))
            self.lora_rank_t8 = int(lora_rank_t8)
            self.lora_rank_t4 = int(lora_rank_t4)
            self.train_norms = bool(train_norms)
            self.train_su = bool(train_su)
            self.train_router = bool(train_router)
            self.freeze_attn = bool(freeze_attn)
            self.freeze_unembed = bool(freeze_unembed)
            self.freeze_norms = bool(freeze_norms)
            self.fast_bf16: bool = False
            self.lora_tier: Dict[str, str] = {}
            self._count_expert_hits: bool = False
            self._step_expert_hits: Optional[List[List[int]]] = None

            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))

            self.scale_params = nn.ParameterDict()  # log-scale delta (`s = s_init * exp(delta)`)
            self.scale_init: Dict[str, torch.Tensor] = {}
            self.lora_params = nn.ParameterDict()
            self.norm_params = nn.ParameterDict()
            self.norm_init_anchors: Dict[str, torch.Tensor] = {}
            self.su_params = nn.ParameterDict()
            self.su_init_anchors: Dict[str, torch.Tensor] = {}
            self.router_params = nn.ParameterDict()
            self.router_init_anchors: Dict[str, torch.Tensor] = {}

            # Frozen tensors kept in plain Python dicts (on `self.dev`, zero state_dict clutter!).
            self.frozen: Dict[str, torch.Tensor] = {}
            self.layer_meta: List[Dict[str, Any]] = []

            def _pk(name: str) -> str:
                return name.replace(".", "__")

            def _reg_scale(key: str, s_init_t: torch.Tensor) -> None:
                # Parameterize multiplicative log-scale delta `s = s_init * exp(clamp(delta, -4, 4))`
                # so `lr_scale` is 100% scale-invariant across T8 (~5e-4) and T4 (~1e-2) scales!
                self.scale_init[key] = s_init_t.to(device=self.dev, dtype=torch.float32).detach()
                self.scale_params[key] = nn.Parameter(
                    torch.zeros_like(self.scale_init[key], dtype=torch.float32, device=self.dev)
                )

            def _init_lora_2d(key_prefix: str, n_out: int, k_in: int, rank: int) -> None:
                if rank <= 0:
                    return
                a = torch.randn((rank, k_in), generator=gen, dtype=torch.float32) / math.sqrt(float(k_in))
                b = torch.zeros((n_out, rank), dtype=torch.float32)
                self.lora_params[f"{key_prefix}__A"] = nn.Parameter(a.to(self.dev))
                self.lora_params[f"{key_prefix}__B"] = nn.Parameter(b.to(self.dev))

            def _init_lora_3d(key_prefix: str, n_exp: int, n_out: int, k_in: int, rank: int) -> None:
                if rank <= 0:
                    return
                a = torch.randn((n_exp, rank, k_in), generator=gen, dtype=torch.float32) / math.sqrt(float(k_in))
                b = torch.zeros((n_exp, n_out, rank), dtype=torch.float32)
                self.lora_params[f"{key_prefix}__A"] = nn.Parameter(a.to(self.dev))
                self.lora_params[f"{key_prefix}__B"] = nn.Parameter(b.to(self.dev))

            def _reg_norm(store: SafetensorsStore, tname: str) -> str:
                key = _pk(tname)
                t = _load_tensor_native_torch(store, tname, self.dev, as_f32=True)
                if self.train_norms:
                    self.norm_params[key] = nn.Parameter(t.clone())
                    self.norm_init_anchors[key] = t.detach().clone()
                else:
                    self.frozen[key] = t
                return key

            def _reg_su(store: SafetensorsStore, tname: str) -> str:
                key = _pk(tname)
                t = _load_tensor_native_torch(store, tname, self.dev, as_f32=True)
                if self.train_su:
                    self.su_params[key] = nn.Parameter(t.clone())
                    self.su_init_anchors[key] = t.detach().clone()
                else:
                    self.frozen[key] = t
                return key

            tc = self.tcfg
            n_layers = int(tc["num_hidden_layers"])
            h = int(tc["hidden_size"])
            n_exp = int(tc["n_routed_experts"])
            inter = int(tc["intermediate_size"])
            unpadded = int(tc["unpadded_vocab_size"])
            lc = tc["loop_config"]
            core_start, core_end = int(lc["core_start"]), int(lc["core_end"])
            n_core = core_end - core_start

            with SafetensorsStore(self.base_pack_dir) as store:
                # 1. Input embed (frozen) & norms.
                if self.int8_embed:
                    self.frozen["embed_hrq_w"] = _load_tensor_native_torch(store, "model.llm.embed.hrq_w", self.dev)
                    self.frozen["embed_hrq_s"] = _load_tensor_native_torch(store, "model.llm.embed.hrq_s", self.dev)
                else:
                    self.frozen["embed_weight"] = _load_tensor_native_torch(store, "model.llm.embed.weight", self.dev)

                self._k_embed_norm = _reg_norm(store, "model.llm.embed_norm.weight")
                self._k_final_norm = _reg_norm(store, "model.llm.norm.weight")
                self.frozen["output_query"] = _load_tensor_native_torch(
                    store, "model.llm.attn_res.output_query", self.dev, as_f32=True
                ).unsqueeze(0)

                q_cross = _load_tensor_native_torch(
                    store, "model.llm.middle_cycle_cross_pass_queries", self.dev, as_f32=True
                )
                kv_cross = _load_tensor_native_torch(
                    store, "model.llm.middle_cycle_cross_pass_kv_queries", self.dev, as_f32=True
                )
                self.msg_queries = [
                    torch.stack(
                        [q_cross[2 * i], kv_cross[2 * i], kv_cross[2 * i + 1], q_cross[2 * i + 1]], dim=0
                    )
                    for i in range(n_core)
                ]

                # 2. Output head `unembed` (`T8` or `ZipfT8T4`).
                if self.head_tier == "zipf_t8_t4":
                    u8_key = _pk("model.llm.unembed.t8")
                    u4_key = _pk("model.llm.unembed.t4")
                    w8_t = _load_tensor_native_torch(store, "model.llm.unembed.hrq_w_t8", self.dev)
                    s8_t = _load_tensor_native_torch(store, "model.llm.unembed.hrq_s_t8", self.dev, as_f32=True)
                    w4_t = _load_tensor_native_torch(store, "model.llm.unembed.hrq_w_t4", self.dev)
                    s4_t = _load_tensor_native_torch(store, "model.llm.unembed.hrq_s_t4", self.dev, as_f32=True)
                    perm_t = _load_tensor_native_torch(store, "model.llm.unembed.hrq_vocab_perm", self.dev).to(torch.long)
                    self.frozen[f"{u8_key}__w"] = w8_t
                    _reg_scale(f"{u8_key}__s", s8_t)
                    _init_lora_2d(u8_key, int(w8_t.shape[0]), h, self.lora_rank_t8)
                    self.lora_tier[f"{u8_key}__A"] = self.lora_tier[f"{u8_key}__B"] = "t8"

                    self.frozen[f"{u4_key}__w"] = w4_t
                    _reg_scale(f"{u4_key}__s", s4_t)
                    _init_lora_2d(u4_key, int(w4_t.shape[0]), h, self.lora_rank_t4)
                    self.lora_tier[f"{u4_key}__A"] = self.lora_tier[f"{u4_key}__B"] = "t4"

                    vocab_total = int(perm_t.shape[0])
                    inv_perm = torch.empty((vocab_total,), device=self.dev, dtype=torch.long)
                    inv_perm[perm_t] = torch.arange(vocab_total, device=self.dev, dtype=torch.long)
                    self.frozen["unembed_perm"] = perm_t
                    self.frozen["unembed_inv_perm_unpadded"] = inv_perm[:unpadded]
                    self._k_unembed_su = _reg_su(store, "model.llm.unembed.hrq_su")
                    self._k_unembed = u8_key
                    self._k_unembed_t8 = u8_key
                    self._k_unembed_t4 = u4_key
                else:
                    u_key = _pk("model.llm.unembed")
                    self.frozen[f"{u_key}__w"] = _load_tensor_slice0_native_torch(
                        store, "model.llm.unembed.hrq_w", 0, unpadded, self.dev
                    )
                    u_s_init = _load_tensor_slice0_native_torch(
                        store, "model.llm.unembed.hrq_s", 0, unpadded, self.dev
                    ).to(torch.float32)
                    _reg_scale(f"{u_key}__s", u_s_init)
                    _init_lora_2d(u_key, unpadded, h, self.lora_rank_t8)
                    self.lora_tier[f"{u_key}__A"] = self.lora_tier[f"{u_key}__B"] = "t8"
                    self._k_unembed_su = _reg_su(store, "model.llm.unembed.hrq_su")
                    self._k_unembed = u_key
                    self._k_unembed_t8 = u_key
                    self._k_unembed_t4 = u_key

                # 3. Layers 0..L-1.
                for l in range(n_layers):
                    p = f"model.llm.layers.{l}"
                    a = f"{p}.attn"
                    ep = f"{p}.mlp.experts"
                    full = is_full_layer(tc, l)
                    sliding = not full
                    looped = is_looped_layer(tc, l)
                    lm: Dict[str, Any] = {
                        "layer": l,
                        "full": full,
                        "sliding": sliding,
                        "looped": looped,
                        "exp_bits": 8 if l in self.t8_layers else 4,
                        "attn_bits": 4 if l in self.attn_t4_layers else 8,
                    }

                    if l > 0:
                        aq = _load_tensor_native_torch(
                            store, f"model.llm.attn_res.attn_queries.{l - 1}", self.dev, as_f32=True
                        )
                        self.frozen[f"L{l}_aq"] = aq.unsqueeze(0) if aq.ndim == 1 else aq
                    self.frozen[f"L{l}_mq"] = _load_tensor_native_torch(
                        store, f"model.llm.attn_res.mlp_queries.{l}", self.dev, as_f32=True
                    ).unsqueeze(0)

                    if looped:
                        for cname in ("attn", "k", "v", "mlp"):
                            for leaf in ("down_weight", "forget_weight", "gain_weight"):
                                self.frozen[f"L{l}_ctrl_{cname}_{leaf}"] = _load_tensor_native_torch(
                                    store, f"{p}.controllers.{cname}.{leaf}", self.dev, as_f32=True
                                )

                    if sliding:
                        lm["k_attn_nw"] = _reg_norm(store, f"{p}.attn_norm.weight")
                        self.frozen[f"L{l}_kw_sconv"] = _load_tensor_native_torch(
                            store, f"{a}.k_sconv.weight", self.dev, as_f32=True
                        )[:, 0, :]
                        self.frozen[f"L{l}_vw_sconv"] = _load_tensor_native_torch(
                            store, f"{a}.v_sconv.weight", self.dev, as_f32=True
                        )[:, 0, :]
                        k_su = _reg_su(store, f"{a}.in.hrq_su")
                        lm["k_su_q"] = lm["k_su_k"] = lm["k_su_v"] = k_su
                    else:
                        lm["k_q_nw"] = _reg_norm(store, f"{p}.q_input_norm.weight")
                        lm["k_k_nw"] = _reg_norm(store, f"{p}.k_input_norm.weight")
                        lm["k_v_nw"] = _reg_norm(store, f"{p}.v_input_norm.weight")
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
                        lm["k_su_q"] = _reg_su(store, f"{a}.q_in.hrq_su")
                        lm["k_su_k"] = _reg_su(store, f"{a}.k_in.hrq_su")
                        lm["k_su_v"] = _reg_su(store, f"{a}.v_in.hrq_su")

                    lm["k_su_o"] = _reg_su(store, f"{a}.wo_ud.hrq_su")
                    lm["k_mlp_nw"] = _reg_norm(store, f"{p}.mlp_norm.weight")

                    self.frozen[f"L{l}_sink_w"] = _load_tensor_native_torch(
                        store, f"{a}.attn_sink_proj.weight", self.dev, as_f32=True
                    )
                    self.frozen[f"L{l}_q_scale"] = _load_tensor_native_torch(
                        store, f"{a}.q_l2_clip.scale", self.dev, as_f32=True
                    )
                    self.frozen[f"L{l}_rel_scale"] = _load_tensor_native_torch(
                        store, f"{a}.rel_l2_clip.scale", self.dev, as_f32=True
                    )
                    self.frozen[f"L{l}_rel_proj"] = _load_tensor_native_torch(
                        store, f"{a}.rel_logits_proj.proj", self.dev, as_f32=True
                    )
                    self.frozen[f"L{l}_attn_sconv_w"] = _load_tensor_native_torch(
                        store, f"{p}.attn_sconv.weight", self.dev, as_f32=True
                    )[:, 0, :]
                    self.frozen[f"L{l}_mlp_sconv_w"] = _load_tensor_native_torch(
                        store, f"{p}.mlp_sconv.weight", self.dev, as_f32=True
                    )[:, 0, :]

                    rw_t = _load_tensor_native_torch(store, f"{p}.mlp.gate.weight", self.dev, as_f32=True)
                    rw_key = _pk(f"{p}.mlp.gate.weight")
                    lm["k_r_w"] = rw_key
                    if self.train_router:
                        self.router_params[rw_key] = nn.Parameter(rw_t.clone())
                        self.router_init_anchors[rw_key] = rw_t.detach().clone()
                    else:
                        self.frozen[rw_key] = rw_t
                    self.frozen[f"L{l}_r_b"] = _load_tensor_native_torch(
                        store, f"{p}.mlp.gate.bias", self.dev, as_f32=True
                    )

                    # Attention quantized projections (`T8` or `T4`) + LoRA.
                    attn_bits = lm["attn_bits"]
                    attn_rank = self.lora_rank_t8 if attn_bits == 8 else self.lora_rank_t4
                    attn_tier_str = "t8" if attn_bits == 8 else "t4"
                    for pname in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
                        pk = _pk(f"{a}.{pname}")
                        w_t = _load_tensor_native_torch(store, f"{a}.{pname}.hrq_w", self.dev)
                        s_t = _load_tensor_native_torch(store, f"{a}.{pname}.hrq_s", self.dev, as_f32=True)
                        self.frozen[f"{pk}__w"] = w_t
                        _reg_scale(f"{pk}__s", s_t)
                        k_in_dim = int(w_t.shape[1]) * (2 if attn_bits == 4 else 1)
                        _init_lora_2d(pk, int(w_t.shape[0]), k_in_dim, attn_rank)
                        self.lora_tier[f"{pk}__A"] = self.lora_tier[f"{pk}__B"] = attn_tier_str
                        lm[f"k_{pname}"] = pk

                    # Routed experts `gate_up` & `down` (T4 or T8) + stacked LoRA.
                    exp_bits = lm["exp_bits"]
                    exp_rank = self.lora_rank_t8 if exp_bits == 8 else self.lora_rank_t4
                    exp_tier_str = "t8" if exp_bits == 8 else "t4"
                    lm["k_gu_su"] = _reg_su(store, f"{ep}.gate_up.hrq_su")
                    lm["k_dn_su"] = _reg_su(store, f"{ep}.down.hrq_su")

                    pk_gu = _pk(f"{ep}.gate_up")
                    self.frozen[f"{pk_gu}__w"] = _load_tensor_native_torch(
                        store, f"{ep}.gate_up.hrq_w", self.dev
                    )
                    _reg_scale(
                        f"{pk_gu}__s",
                        _load_tensor_native_torch(store, f"{ep}.gate_up.hrq_s", self.dev, as_f32=True),
                    )
                    _init_lora_3d(pk_gu, n_exp, 2 * inter, h, exp_rank)
                    self.lora_tier[f"{pk_gu}__A"] = self.lora_tier[f"{pk_gu}__B"] = exp_tier_str
                    lm["k_gu"] = pk_gu

                    pk_dn = _pk(f"{ep}.down")
                    self.frozen[f"{pk_dn}__w"] = _load_tensor_native_torch(
                        store, f"{ep}.down.hrq_w", self.dev
                    )
                    _reg_scale(
                        f"{pk_dn}__s",
                        _load_tensor_native_torch(store, f"{ep}.down.hrq_s", self.dev, as_f32=True),
                    )
                    _init_lora_3d(pk_dn, n_exp, h, inter, exp_rank)
                    self.lora_tier[f"{pk_dn}__A"] = self.lora_tier[f"{pk_dn}__B"] = exp_tier_str
                    lm["k_dn"] = pk_dn

                    self.layer_meta.append(lm)

            # Apply selective freezing (keeps ParameterDict keys intact for init_from/export-qad!).
            if self.freeze_attn:
                for pdict in (self.scale_params, self.lora_params):
                    for k, p in pdict.items():
                        if "__attn__" in k:
                            p.requires_grad_(False)
            if self.freeze_unembed:
                for pdict in (self.scale_params, self.lora_params):
                    for k, p in pdict.items():
                        if "__unembed__" in k:
                            p.requires_grad_(False)
            if self.freeze_norms:
                for p in self.norm_params.values():
                    p.requires_grad_(False)

        def reset_unembed_to_base(self) -> None:
            """Reset unembed scales & LoRA B back to exact base PTQ (step 0)."""
            keys = (
                (self._k_unembed_t8, self._k_unembed_t4)
                if self.head_tier == "zipf_t8_t4"
                else (self._k_unembed,)
            )
            with torch.no_grad():
                for u_key in keys:
                    if f"{u_key}__s" in self.scale_params:
                        self.scale_params[f"{u_key}__s"].zero_()
                    if f"{u_key}__B" in self.lora_params:
                        self.lora_params[f"{u_key}__B"].zero_()

        def reset_expert_step_hits(self) -> None:
            """Reset per-layer routed-expert token counters for Masked-Sparse AdamW."""
            n_exp = int(self.tcfg["n_routed_experts"])
            n_layers = len(self.layer_meta)
            self._step_expert_hits = [[0] * n_exp for _ in range(n_layers)]

        def _get_norm(self, key: str):
            if self.train_norms:
                return _ste_bf16(self.norm_params[key])
            return self.frozen[key]

        def _get_su(self, key: str):
            if self.train_su:
                return _ste_su_f16(self.su_params[key])
            return self.frozen[key]

        def _get_router_w(self, key: str):
            if self.train_router:
                return _ste_bf16(self.router_params[key])
            return self.frozen[key]

        def _resolved_scale(self, skey: str, expert_idx: Optional[int] = None):
            if expert_idx is None:
                return self.scale_init[skey] * torch.exp(torch.clamp(self.scale_params[skey], -4.0, 4.0))
            return self.scale_init[skey][expert_idx] * torch.exp(
                torch.clamp(self.scale_params[skey][expert_idx], -4.0, 4.0)
            )

        def _apply_2d_ste(self, x_rot, pk: str, bits: int = 8):
            w_p = self.frozen[f"{pk}__w"]
            s_p = self._resolved_scale(f"{pk}__s")
            a_p = self.lora_params[f"{pk}__A"] if f"{pk}__A" in self.lora_params else None
            b_p = self.lora_params[f"{pk}__B"] if f"{pk}__B" in self.lora_params else None
            return direct_ste_linear(
                x_rot, w_p, s_p, a_p, b_p, bits=bits, block_size=self.block_size, fast_bf16=self.fast_bf16
            )

        def _apply_expert_ste(self, x_rot, pk: str, expert_idx: int, bits: int, s_override=None):
            w_p = self.frozen[f"{pk}__w"][expert_idx]
            s_p = self._resolved_scale(f"{pk}__s", expert_idx=expert_idx) if s_override is None else s_override
            a_p = self.lora_params[f"{pk}__A"][expert_idx] if f"{pk}__A" in self.lora_params else None
            b_p = self.lora_params[f"{pk}__B"][expert_idx] if f"{pk}__B" in self.lora_params else None
            return direct_ste_linear(
                x_rot, w_p, s_p, a_p, b_p, bits=bits, block_size=self.block_size, fast_bf16=self.fast_bf16
            )

        def _embed_seq(self, token_ids: Sequence[int]):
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
            return _rms_w_torch(raw, self._get_norm(self._k_embed_norm), eps)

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
            """Single- or multi-sequence layer visit forward (pure functional; safe under `grad_checkpoint`)."""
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
                ain = _depth_torch(blks, normed, self.frozen[f"L{l}_aq"])
                if sliding:
                    q_in = k_in = v_in = ain[:, 0, :]
                else:
                    q_in, k_in, v_in = ain[:, 0, :], ain[:, 1, :], ain[:, 2, :]

            has_msg = messages is not None and looped
            if has_msg:
                q_in = _msg_gate_torch(
                    self.frozen[f"L{l}_ctrl_attn_down_weight"],
                    self.frozen[f"L{l}_ctrl_attn_forget_weight"],
                    self.frozen[f"L{l}_ctrl_attn_gain_weight"],
                    q_in,
                    messages[:, 0, :],
                )
                k_in = _msg_gate_torch(
                    self.frozen[f"L{l}_ctrl_k_down_weight"],
                    self.frozen[f"L{l}_ctrl_k_forget_weight"],
                    self.frozen[f"L{l}_ctrl_k_gain_weight"],
                    k_in,
                    messages[:, 1, :],
                )
                v_in = _msg_gate_torch(
                    self.frozen[f"L{l}_ctrl_v_down_weight"],
                    self.frozen[f"L{l}_ctrl_v_forget_weight"],
                    self.frozen[f"L{l}_ctrl_v_gain_weight"],
                    v_in,
                    messages[:, 2, :],
                )

            if sliding:
                nw = self._get_norm(lm["k_attn_nw"])
                q_n = _rms_w_torch(q_in, nw, eps)
                if has_msg:
                    k_n = _rms_w_torch(k_in, nw, eps)
                    v_n = _rms_w_torch(v_in, nw, eps)
                else:
                    k_n = v_n = q_n
            else:
                q_n = _rms_w_torch(q_in, self._get_norm(lm["k_q_nw"]), eps)
                k_n = _rms_w_torch(k_in, self._get_norm(lm["k_k_nw"]), eps)
                v_n = _rms_w_torch(v_in, self._get_norm(lm["k_v_nw"]), eps)

            q_rot = _ste_f16(full_row_rotate_torch(q_n * self._get_su(lm["k_su_q"]).unsqueeze(0)))
            if sliding and not has_msg:
                k_rot = v_rot = q_rot
            else:
                k_rot = _ste_f16(full_row_rotate_torch(k_n * self._get_su(lm["k_su_k"]).unsqueeze(0)))
                v_rot = _ste_f16(full_row_rotate_torch(v_n * self._get_su(lm["k_su_v"]).unsqueeze(0)))

            attn_bits = lm["attn_bits"]
            qp = self._apply_2d_ste(q_rot, lm["k_wq_du"], bits=attn_bits)
            kp = self._apply_2d_ste(k_rot, lm["k_wk_dv"], bits=attn_bits)
            vp = self._apply_2d_ste(v_rot, lm["k_wv_dv"], bits=attn_bits)
            rp = self._apply_2d_ste(q_rot, lm["k_wr_du"], bits=attn_bits)
            gate = self._apply_2d_ste(q_rot, lm["k_gate_attn"], bits=attn_bits)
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
                    qp,
                    kc,
                    vc,
                    rp,
                    gate,
                    sink,
                    self.frozen[f"L{l}_q_scale"],
                    self.frozen[f"L{l}_rel_scale"],
                    self.frozen[f"L{l}_rel_proj"],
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
                q_scale = self.frozen[f"L{l}_q_scale"]
                rel_scale = self.frozen[f"L{l}_rel_scale"]
                rel_proj = self.frozen[f"L{l}_rel_proj"]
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
                            qp_s[bi],
                            kc_b,
                            vc_b,
                            rp_s[bi],
                            gate_s[bi],
                            sink_s[bi],
                            q_scale,
                            rel_scale,
                            rel_proj,
                            full=full,
                        )
                    )
                gated = torch.cat(gated_parts, dim=0)

            g_rot = _ste_f16(full_row_rotate_torch(gated * self._get_su(lm["k_su_o"]).unsqueeze(0)))
            a_out = self._apply_2d_ste(g_rot, lm["k_wo_ud"], bits=attn_bits)

            a_conv = _static_conv_batched(a_out, self.frozen[f"L{l}_attn_sconv_w"], lens)
            block_stride = int(tc["n_layers_per_attn_res_block"])
            boundary = (l % block_stride) == 0
            blks_after = blks + [normed] if boundary else blks
            r_stream = a_conv if boundary else (x_seq + a_conv)

            nr = _rms_torch(r_stream, RMS_EPS_UNWEIGHTED)
            h_mlp = _depth_torch(blks_after, nr, self.frozen[f"L{l}_mq"])[:, 0, :]
            if has_msg:
                h_mlp = _msg_gate_torch(
                    self.frozen[f"L{l}_ctrl_mlp_down_weight"],
                    self.frozen[f"L{l}_ctrl_mlp_forget_weight"],
                    self.frozen[f"L{l}_ctrl_mlp_gain_weight"],
                    h_mlp,
                    messages[:, 3, :],
                )
            hn = _rms_w_torch(h_mlp, self._get_norm(lm["k_mlp_nw"]), eps)

            # Router: only compute active routed experts!
            topk = int(tc["num_experts_per_tok"])
            route_scale = float(tc["route_scale"])
            gate_cap = float(tc["mlp_gate_softcap"])
            up_cap = float(tc["mlp_up_softcap"])
            r_w = self._get_router_w(lm["k_r_w"])
            r_b = self.frozen[f"L{l}_r_b"]

            if self.train_router:
                scores_raw = hn @ r_w.T
                with torch.no_grad():
                    top_ids, _ = _route_topk_torch(scores_raw, r_b, topk=topk, route_scale=route_scale)
                sig_f32 = torch.sigmoid(scores_raw)
                sel_sig = torch.gather(sig_f32, 1, top_ids)
                top_wts = (sel_sig / (sel_sig.sum(dim=1, keepdim=True) + 1e-20)) * route_scale
            else:
                with torch.no_grad():
                    scores_raw = hn @ r_w.T
                    top_ids, top_wts = _route_topk_torch(scores_raw, r_b, topk=topk, route_scale=route_scale)

            per_exp = _group_routed_tokens_torch(top_ids, top_wts)
            if self._count_expert_hits and self._step_expert_hits is not None:
                layer_hits = self._step_expert_hits[l]
                for e, (idx_t, _) in per_exp.items():
                    layer_hits[e] += int(idx_t.numel())
            bits = lm["exp_bits"]
            hn_rot = _ste_f16(full_row_rotate_torch(hn * self._get_su(lm["k_gu_su"]).unsqueeze(0)))
            dn_su_all = self._get_su(lm["k_dn_su"])

            moe_out = hn.new_zeros((t_len, h))
            if per_exp and self.fast_bf16:
                active_items = list(per_exp.items())
                # Hoist scale exp(clamp(delta)) ONCE per visit instead of 256 separate Python calls!
                s_gu_all = self._resolved_scale(f"{lm['k_gu']}__s")
                s_dn_all = self._resolved_scale(f"{lm['k_dn']}__s")
                gu_list = []
                mid_sizes = []
                exp_ids_list = []
                for e, (idx_t, _wts_t) in active_items:
                    x_e_rot = hn_rot[idx_t]
                    gu_out = self._apply_expert_ste(x_e_rot, lm["k_gu"], e, bits=bits, s_override=s_gu_all[e])
                    gu_list.append(gu_out)
                    sz = int(gu_out.shape[0])
                    mid_sizes.append(sz)
                    exp_ids_list.append(torch.full((sz,), e, device=hn.device, dtype=torch.long))
                # Single batched GeGLU softcap + su scaling + full-row rotation across ALL active expert tokens!
                gu_all = torch.cat(gu_list, dim=0)
                g_all = gu_all[:, 0::2]
                u_all = gu_all[:, 1::2]
                mid_all = (
                    torch.tanh(g_all / gate_cap)
                    * gate_cap
                    * torch.sigmoid(g_all)
                    * torch.tanh(u_all / up_cap)
                    * up_cap
                )
                exp_row_ids = torch.cat(exp_ids_list, dim=0)
                mid_rot_all = _ste_f16(full_row_rotate_torch(mid_all * dn_su_all[exp_row_ids]))
                mid_rot_splits = torch.split(mid_rot_all, mid_sizes, dim=0)
                for (e, (idx_t, wts_t)), mid_rot in zip(active_items, mid_rot_splits):
                    dn_t = self._apply_expert_ste(mid_rot, lm["k_dn"], e, bits=bits, s_override=s_dn_all[e])
                    moe_out = moe_out.index_add(0, idx_t, dn_t * wts_t.unsqueeze(1))
            else:
                for e, (idx_t, wts_t) in per_exp.items():
                    x_e_rot = hn_rot[idx_t]
                    gu_out = self._apply_expert_ste(x_e_rot, lm["k_gu"], e, bits=bits)
                    g_e = gu_out[:, 0::2]
                    u_e = gu_out[:, 1::2]
                    mid_e = (
                        torch.tanh(g_e / gate_cap)
                        * gate_cap
                        * torch.sigmoid(g_e)
                        * torch.tanh(u_e / up_cap)
                        * up_cap
                    )
                    mid_rot = _ste_f16(full_row_rotate_torch(mid_e * dn_su_all[e].unsqueeze(0)))
                    dn_t = self._apply_expert_ste(mid_rot, lm["k_dn"], e, bits=bits)
                    moe_out = moe_out.index_add(0, idx_t, dn_t * wts_t.unsqueeze(1))

            m_conv = _static_conv_batched(moe_out, self.frozen[f"L{l}_mlp_sconv_w"], lens)
            x_out = r_stream + m_conv
            return x_out, normed

        def forward_unembed_rot_batch(
            self,
            seqs: Sequence[Sequence[int]],
            use_checkpoint: bool = True,
            tap_visits: Optional[Sequence[int]] = None,
            return_hidden: bool = False,
        ):
            """Run full 48-visit looped trunk across a packed microbatch -> `[sum(T), H]` (or with taps)."""
            tc = self.tcfg
            lc = tc["loop_config"]
            core_start = int(lc["core_start"])
            eps = float(tc["rms_norm_eps"])
            block_stride = int(tc["n_layers_per_attn_res_block"])

            lens = tuple(len(s) for s in seqs)
            flat_ids = [int(t) for s in seqs for t in s]
            x_seq = self._embed_seq(flat_ids)
            blocks: List[torch.Tensor] = []
            prelude_x = None
            prelude_blocks: List[torch.Tensor] = []
            bank_blocks: List[torch.Tensor] = []
            bank_partial = None
            tap_set = set(int(v) for v in tap_visits) if tap_visits else set()
            taps_out: Dict[int, torch.Tensor] = {}

            do_ckpt = bool(use_checkpoint and torch.is_grad_enabled())
            for _v_idx, layer, pass_idx in visit_schedule(tc):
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
                    mq = self.msg_queries[layer - core_start]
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
                if tap_set and _v_idx in tap_set:
                    taps_out[_v_idx] = x_seq

            partial = _rms_torch(x_seq, RMS_EPS_UNWEIGHTED)
            fin = _depth_torch(blocks, partial, self.frozen["output_query"])[:, 0, :]
            h_final = _rms_w_torch(fin, self._get_norm(self._k_final_norm), eps)
            h_rot = _ste_f16(full_row_rotate_torch(h_final * self._get_su(self._k_unembed_su).unsqueeze(0)))
            if return_hidden:
                return h_rot, h_final, taps_out
            return h_rot

        def forward_unembed_rot(self, token_ids: Sequence[int], use_checkpoint: bool = True):
            """Run full 48-visit looped trunk (checkpointed per visit) -> rotated final hidden `[T, H]`."""
            return self.forward_unembed_rot_batch([token_ids], use_checkpoint=use_checkpoint)

        def project_unembed_chunk(self, h_rot_chunk):
            cap = float(self.tcfg["final_logit_softcapping"])
            if self.head_tier == "zipf_t8_t4":
                r8 = self._apply_2d_ste(h_rot_chunk, self._k_unembed_t8, bits=8)
                r4 = self._apply_2d_ste(h_rot_chunk, self._k_unembed_t4, bits=4)
                raw = torch.cat([r8, r4], dim=-1).index_select(1, self.frozen["unembed_inv_perm_unpadded"])
            else:
                raw = self._apply_2d_ste(h_rot_chunk, self._k_unembed, bits=8)
            return torch.tanh(raw / cap) * cap

        def unembed_chunked_kl_backward_fast(
            self,
            h_rot_det,
            top_ids_t,
            top_lp_t,
            tail_t,
            w_tok,
            coeff_tok,
            kl_chunk_tokens: int,
            tv_weight: float = 0.0,
        ) -> Tuple[float, float, float, int, int]:
            """Dequantize `unembed` ONCE per microbatch instead of per-chunk (`7-14x` faster on A100!)."""
            cap = float(self.tcfg["final_logit_softcapping"])
            if self.head_tier == "zipf_t8_t4":
                k8, k4 = self._k_unembed_t8, self._k_unembed_t4
                u8_w, u4_w = self.frozen[f"{k8}__w"], self.frozen[f"{k4}__w"]
                s8_log, s4_log = self.scale_params[f"{k8}__s"], self.scale_params[f"{k4}__s"]
                u8_s, u4_s = self._resolved_scale(f"{k8}__s"), self._resolved_scale(f"{k4}__s")
                u8_a, u8_b = self.lora_params.get(f"{k8}__A"), self.lora_params.get(f"{k8}__B")
                u4_a, u4_b = self.lora_params.get(f"{k4}__A"), self.lora_params.get(f"{k4}__B")
                unembed_trainable = bool(
                    s8_log.requires_grad
                    or s4_log.requires_grad
                    or (u8_a is not None and u8_a.requires_grad)
                    or (u8_b is not None and u8_b.requires_grad)
                    or (u4_a is not None and u4_a.requires_grad)
                    or (u4_b is not None and u4_b.requires_grad)
                )
                use_fast = bool(
                    self.fast_bf16
                    and h_rot_det.is_cuda
                    and self.block_size is None
                    and (
                        (not unembed_trainable)
                        or (u8_a is not None and u8_b is not None and u4_a is not None and u4_b is not None)
                    )
                )
            else:
                pk = self._k_unembed
                u_w = self.frozen[f"{pk}__w"]
                s_log_p = self.scale_params[f"{pk}__s"]
                u_s = self._resolved_scale(f"{pk}__s")
                u_A = self.lora_params.get(f"{pk}__A")
                u_B = self.lora_params.get(f"{pk}__B")
                unembed_trainable = bool(
                    s_log_p.requires_grad
                    or (u_A is not None and u_A.requires_grad)
                    or (u_B is not None and u_B.requires_grad)
                )
                use_fast = bool(
                    self.fast_bf16
                    and h_rot_det.is_cuda
                    and self.block_size is None
                    and ((not unembed_trainable) or (u_A is not None and u_B is not None))
                )
            if not use_fast:
                # Fallback to exact per-chunk autograd path.
                raw_sum = wkl_sum = w_sum = 0.0
                top1 = pos = 0
                t_len = int(h_rot_det.shape[0])
                for c0 in range(0, t_len, kl_chunk_tokens):
                    c1 = min(c0 + kl_chunk_tokens, t_len)
                    logits_c = self.project_unembed_chunk(h_rot_det[c0:c1])
                    if tv_weight > 0.0:
                        kl_c, tv_c = _top64_tail_kl_and_tv_per_token(
                            logits_c, top_ids_t[c0:c1], top_lp_t[c0:c1], tail_t[c0:c1], exact_f64=False
                        )
                        obj_c = kl_c + float(tv_weight) * tv_c
                    else:
                        kl_c = _top64_tail_kl_per_token(
                            logits_c, top_ids_t[c0:c1], top_lp_t[c0:c1], tail_t[c0:c1], exact_f64=False
                        )
                        obj_c = kl_c
                    w_c = w_tok[c0:c1]
                    loss_c = (obj_c * coeff_tok[c0:c1]).sum()
                    loss_c.backward()
                    with torch.no_grad():
                        kl_cl = torch.clamp(kl_c.detach(), min=0.0)
                        raw_sum += float(kl_cl.sum().item())
                        wkl_sum += float((kl_cl * w_c).sum().item())
                        w_sum += float(w_c.sum().item())
                        top1 += int((logits_c.detach().argmax(dim=-1) == top_ids_t[c0:c1, 0]).sum().item())
                        pos += c1 - c0
                return raw_sum, wkl_sum, w_sum, top1, pos

            ks = _get_compiled_ste_kernels()
            with torch.no_grad():
                if self.head_tier == "zipf_t8_t4":
                    if u8_a is not None and u8_b is not None:
                        w8_bf16 = ks["w_t8"](u8_w, u8_s, u8_a, u8_b)
                    else:
                        _, _, _, _, _, _, w8_f32, _, _ = _compute_direct_ste_parts(u8_w, u8_s, None, None, 8, None)
                        w8_bf16 = w8_f32.to(torch.bfloat16)
                    if u4_a is not None and u4_b is not None:
                        w4_bf16 = ks["w_t4"](u4_w, u4_s, u4_a, u4_b)
                    else:
                        _, _, _, _, _, _, w4_f32, _, _ = _compute_direct_ste_parts(u4_w, u4_s, None, None, 4, None)
                        w4_bf16 = w4_f32.to(torch.bfloat16)
                    w_perm_bf16 = torch.cat([w8_bf16, w4_bf16], dim=0)
                    inv_perm = self.frozen["unembed_inv_perm_unpadded"]
                    w_bf16 = w_perm_bf16.index_select(0, inv_perm)
                else:
                    if u_A is not None and u_B is not None:
                        w_bf16 = ks["w_t8"](u_w, u_s, u_A, u_B)  # [V, H] BF16, computed ONCE!
                    else:
                        _, _, _, _, _, _, w_f32, _, _ = _compute_direct_ste_parts(u_w, u_s, None, None, 8, None)
                        w_bf16 = w_f32.to(torch.bfloat16)
                grad_w_bf16 = torch.zeros_like(w_bf16) if unembed_trainable else None
                grad_h = torch.empty_like(h_rot_det)

            raw_sum = wkl_sum = w_sum = 0.0
            top1 = pos = 0
            t_len = int(h_rot_det.shape[0])
            for c0 in range(0, t_len, kl_chunk_tokens):
                c1 = min(c0 + kl_chunk_tokens, t_len)
                h_c = h_rot_det[c0:c1].detach()
                with torch.no_grad():
                    raw_c = (h_c.to(torch.bfloat16) @ w_bf16.T).to(torch.float32)
                raw_c.requires_grad_(True)
                logits_c = torch.tanh(raw_c / cap) * cap
                if tv_weight > 0.0:
                    kl_c, tv_c = _top64_tail_kl_and_tv_per_token(
                        logits_c, top_ids_t[c0:c1], top_lp_t[c0:c1], tail_t[c0:c1], exact_f64=False
                    )
                    obj_c = kl_c + float(tv_weight) * tv_c
                else:
                    kl_c = _top64_tail_kl_per_token(
                        logits_c, top_ids_t[c0:c1], top_lp_t[c0:c1], tail_t[c0:c1], exact_f64=False
                    )
                    obj_c = kl_c
                w_c = w_tok[c0:c1]
                loss_c = (obj_c * coeff_tok[c0:c1]).sum()
                loss_c.backward()
                with torch.no_grad():
                    d_raw_bf16 = raw_c.grad.to(torch.bfloat16)
                    grad_h[c0:c1] = (d_raw_bf16 @ w_bf16).to(torch.float32)
                    if grad_w_bf16 is not None:
                        grad_w_bf16.addmm_(d_raw_bf16.T, h_c.to(torch.bfloat16))
                    kl_cl = torch.clamp(kl_c.detach(), min=0.0)
                    raw_sum += float(kl_cl.sum().item())
                    wkl_sum += float((kl_cl * w_c).sum().item())
                    w_sum += float(w_c.sum().item())
                    top1 += int((logits_c.detach().argmax(dim=-1) == top_ids_t[c0:c1, 0]).sum().item())
                    pos += c1 - c0

            if h_rot_det.grad is None:
                h_rot_det.grad = grad_h
            else:
                h_rot_det.grad.add_(grad_h)

            # Single backward pass for unembed scale & LoRA across all chunks (skipped when frozen!).
            if unembed_trainable and grad_w_bf16 is not None:
                if self.head_tier == "zipf_t8_t4":
                    n8 = int(u8_w.shape[0])
                    vocab_tot = int(self.frozen["unembed_perm"].shape[0])
                    grad_perm = grad_w_bf16.new_zeros((vocab_tot, int(grad_w_bf16.shape[1])))
                    grad_perm.index_copy_(0, self.frozen["unembed_inv_perm_unpadded"], grad_w_bf16)
                    for bwd_key, uw, us, slp, ua, ub, gw in (
                        ("bwd_t8", u8_w, u8_s, s8_log, u8_a, u8_b, grad_perm[:n8]),
                        ("bwd_t4", u4_w, u4_s, s4_log, u4_a, u4_b, grad_perm[n8:]),
                    ):
                        with torch.no_grad():
                            _, gs, gd = ks[bwd_key](uw, us, ua, ub, gw)
                            if ua.requires_grad:
                                ga = (ub.to(torch.bfloat16).T @ gd).to(torch.float32)
                                ua.grad = ga if ua.grad is None else (ua.grad + ga)
                            if ub.requires_grad:
                                gb = (gd @ ua.to(torch.bfloat16).T).to(torch.float32)
                                ub.grad = gb if ub.grad is None else (ub.grad + gb)
                        if slp.requires_grad:
                            us.backward(gs)
                else:
                    with torch.no_grad():
                        _, grad_s_u, grad_delta_bf16 = ks["bwd_t8"](u_w, u_s, u_A, u_B, grad_w_bf16)
                        if u_A.requires_grad:
                            g_A = (u_B.to(torch.bfloat16).T @ grad_delta_bf16).to(torch.float32)
                            u_A.grad = g_A if u_A.grad is None else (u_A.grad + g_A)
                        if u_B.requires_grad:
                            g_B = (grad_delta_bf16 @ u_A.to(torch.bfloat16).T).to(torch.float32)
                            u_B.grad = g_B if u_B.grad is None else (u_B.grad + g_B)
                    if s_log_p.requires_grad:
                        u_s.backward(grad_s_u)
            return raw_sum, wkl_sum, w_sum, top1, pos

        def forward_logits_eval(self, token_ids: Sequence[int], kl_chunk_tokens: int = 128):
            """Exact Direct-STE forward returning `[T, unpadded_vocab]` float32 logits (no grad)."""
            with torch.no_grad():
                h_rot = self.forward_unembed_rot(token_ids, use_checkpoint=False)
                t_len = int(h_rot.shape[0])
                chunks = [
                    self.project_unembed_chunk(h_rot[c0 : min(c0 + kl_chunk_tokens, t_len)])
                    for c0 in range(0, t_len, kl_chunk_tokens)
                ]
                return torch.cat(chunks, dim=0)

        def anchor_regularization_loss(self, norm_anchor_wd: float = 1e-4):
            """Gentle L2 anchor keeping plain norms (and optional su/router) close to base pack."""
            if norm_anchor_wd <= 0.0:
                return None
            reg = None
            for pdict, adict in (
                (self.norm_params, self.norm_init_anchors),
                (self.su_params, self.su_init_anchors),
                (self.router_params, self.router_init_anchors),
            ):
                for k, p in pdict.items():
                    if not p.requires_grad:
                        continue
                    diff = p - adict[k]
                    term = (diff * diff).sum()
                    reg = term if reg is None else (reg + term)
            return (0.5 * norm_anchor_wd * reg) if reg is not None else None

        def trainable_param_groups(
            self,
            lr_scale: float = 3e-4,
            lr_lora: float = 1e-4,
            lr_norm: float = 3e-5,
            lr_lora_t8: Optional[float] = None,
            lr_lora_t4: Optional[float] = None,
            eps_scale: float = 1e-8,
            eps_lora_t8: float = 1e-8,
            eps_lora_t4: float = 1e-8,
            eps_norm: float = 1e-8,
            wd_scale: float = 0.0,
            wd_lora: float = 0.0,
        ) -> List[Dict[str, Any]]:
            groups: List[Dict[str, Any]] = []
            s_ps = [p for p in self.scale_params.values() if p.requires_grad]
            if s_ps:
                groups.append(
                    {
                        "name": "scale",
                        "params": s_ps,
                        "lr": lr_scale,
                        "weight_decay": float(wd_scale),
                        "eps": float(eps_scale),
                    }
                )
            lr8 = float(lr_lora if lr_lora_t8 is None else lr_lora_t8)
            lr4 = float(lr_lora if lr_lora_t4 is None else lr_lora_t4)
            l8_ps = [
                p
                for k, p in self.lora_params.items()
                if p.requires_grad and self.lora_tier.get(k, "t4" if "experts" in k else "t8") == "t8"
            ]
            l4_ps = [
                p
                for k, p in self.lora_params.items()
                if p.requires_grad and self.lora_tier.get(k, "t4" if "experts" in k else "t8") == "t4"
            ]
            if l8_ps:
                groups.append(
                    {
                        "name": "lora_t8",
                        "params": l8_ps,
                        "lr": lr8,
                        "weight_decay": float(wd_lora),
                        "eps": float(eps_lora_t8),
                    }
                )
            if l4_ps:
                groups.append(
                    {
                        "name": "lora_t4",
                        "params": l4_ps,
                        "lr": lr4,
                        "weight_decay": float(wd_lora),
                        "eps": float(eps_lora_t4),
                    }
                )
            n_ps = (
                [p for p in self.norm_params.values() if p.requires_grad]
                + [p for p in self.su_params.values() if p.requires_grad]
                + [p for p in self.router_params.values() if p.requires_grad]
            )
            if n_ps:
                groups.append(
                    {
                        "name": "norm",
                        "params": n_ps,
                        "lr": lr_norm,
                        "weight_decay": 0.0,
                        "eps": float(eps_norm),
                    }
                )
            return groups

        def sample_code_flip_stats(self) -> Dict[str, float]:
            """Fast (<50ms) sample of integer grid code flips & scale drift for live QAD diagnostics."""
            with torch.no_grad():
                t8_flips = 0
                t8_tot = 0
                t4_flips = 0
                t4_tot = 0
                n_layers = len(self.layer_meta)
                probe_layers = sorted({0, n_layers // 2, n_layers - 1})
                for li in probe_layers:
                    lm = self.layer_meta[li]
                    pk_a = lm["k_wo_ud"]
                    a_bits = lm["attn_bits"]
                    wa = self.frozen[f"{pk_a}__w"]
                    sa = self._resolved_scale(f"{pk_a}__s")
                    aa = self.lora_params.get(f"{pk_a}__A")
                    ba = self.lora_params.get(f"{pk_a}__B")
                    qa_new, _, _, _, _, _, _, _, _ = _compute_direct_ste_parts(wa, sa, aa, ba, a_bits, self.block_size)
                    qa_init = unpack_i4_le_torch(wa) if a_bits == 4 else wa.to(torch.int8)
                    flips_a = int((qa_new.to(torch.int8) != qa_init).sum().item())
                    if a_bits == 4:
                        t4_flips += flips_a
                        t4_tot += int(qa_init.numel())
                    else:
                        t8_flips += flips_a
                        t8_tot += int(qa_init.numel())

                    pk4 = lm["k_gu"]
                    bits4 = lm["exp_bits"]
                    n_exp = int(self.frozen[f"{pk4}__w"].shape[0])
                    step_e = max(1, n_exp // 8)
                    for ei in range(0, n_exp, step_e):
                        w4 = self.frozen[f"{pk4}__w"][ei]
                        s4 = self._resolved_scale(f"{pk4}__s", expert_idx=ei)
                        a4 = self.lora_params[f"{pk4}__A"][ei] if f"{pk4}__A" in self.lora_params else None
                        b4 = self.lora_params[f"{pk4}__B"][ei] if f"{pk4}__B" in self.lora_params else None
                        q4_new, _, _, _, _, _, _, _, _ = _compute_direct_ste_parts(
                            w4, s4, a4, b4, bits4, self.block_size
                        )
                        q4_init = unpack_i4_le_torch(w4) if bits4 == 4 else w4.to(torch.int8)
                        t4_flips += int((q4_new.to(torch.int8) != q4_init).sum().item())
                        t4_tot += int(q4_init.numel())

                max_log_s = 0.0
                mean_abs_log_s = 0.0
                s_cnt = 0
                for p in self.scale_params.values():
                    pa = p.detach().abs()
                    max_log_s = max(max_log_s, float(pa.max().item()))
                    mean_abs_log_s += float(pa.sum().item())
                    s_cnt += int(pa.numel())
                return {
                    "t4_flip_pct": 100.0 * float(t4_flips) / float(max(t4_tot, 1)),
                    "t8_flip_pct": 100.0 * float(t8_flips) / float(max(t8_tot, 1)),
                    "mean_scale_rel_pct": 100.0 * (math.exp(mean_abs_log_s / float(max(s_cnt, 1))) - 1.0),
                    "max_scale_rel_pct": 100.0 * (math.exp(min(max_log_s, 4.0)) - 1.0),
                }

        def trainable_state_dict(self) -> Dict[str, Any]:
            with torch.no_grad():
                resolved_scales = {
                    k: (self.scale_init[k] * torch.exp(torch.clamp(v.detach(), -4.0, 4.0))).cpu()
                    for k, v in self.scale_params.items()
                }
            return {
                "format": "hrnax-qad-trainable-v1",
                "config": {
                    "lora_rank_t8": self.lora_rank_t8,
                    "lora_rank_t4": self.lora_rank_t4,
                    "train_norms": self.train_norms,
                    "train_su": self.train_su,
                    "train_router": self.train_router,
                    "block_size": self.block_size,
                    "t8_layers": sorted(self.t8_layers),
                },
                "log_scale_params": {k: v.detach().cpu() for k, v in self.scale_params.items()},
                "scale_params": resolved_scales,
                "lora_params": {k: v.detach().cpu() for k, v in self.lora_params.items()},
                "norm_params": {k: v.detach().cpu() for k, v in self.norm_params.items()},
                "su_params": {k: v.detach().cpu() for k, v in self.su_params.items()},
                "router_params": {k: v.detach().cpu() for k, v in self.router_params.items()},
            }

        def load_trainable_state_dict(self, state: Dict[str, Any]) -> None:
            with torch.no_grad():
                if "log_scale_params" in state:
                    src_ls = state["log_scale_params"]
                    for k, p in self.scale_params.items():
                        if k in src_ls:
                            p.copy_(src_ls[k].to(device=p.device, dtype=p.dtype))
                elif "scale_params" in state:
                    src_s = state["scale_params"]
                    for k, p in self.scale_params.items():
                        if k in src_s:
                            ratio = torch.clamp(
                                src_s[k].to(device=p.device, dtype=p.dtype)
                                / torch.clamp(self.scale_init[k], min=MIN_SCALE_F16),
                                min=1e-4,
                            )
                            p.copy_(torch.log(ratio))
                for section, pdict in (
                    ("lora_params", self.lora_params),
                    ("norm_params", self.norm_params),
                    ("su_params", self.su_params),
                    ("router_params", self.router_params),
                ):
                    src = state.get(section, {})
                    for k, p in pdict.items():
                        if k in src:
                            p.copy_(src[k].to(device=p.device, dtype=p.dtype))

    return DirectSTEInkling2


_DIRECT_STE_MODEL_CLS = None


def get_direct_ste_model_cls():
    global _DIRECT_STE_MODEL_CLS
    if _DIRECT_STE_MODEL_CLS is None:
        _DIRECT_STE_MODEL_CLS = _make_direct_ste_model_class()
    return _DIRECT_STE_MODEL_CLS


# ---------------------------------------------------------------------------
# Exact Top-64 + Tail-Bucket KL + 3x Boundary Weighting
# ---------------------------------------------------------------------------


def _top64_tail_kl_and_tv_per_token(logits, top_ids, top_logprobs, tail_mass, exact_f64: bool = False):
    """Compute per-token top-64 + tail-bucket KL `D_KL(p || q)` and Total Variation `0.5 * ||p - q||_1`."""
    import torch

    dt = torch.float64 if exact_f64 else torch.float32
    log_q = torch.log_softmax(logits.to(dt), dim=-1)
    idx = top_ids.to(device=logits.device, dtype=torch.long)
    log_p_top = top_logprobs.to(device=logits.device, dtype=dt)
    p_tail = torch.clamp(tail_mass.to(device=logits.device, dtype=dt), min=0.0, max=1.0)

    log_q_top = torch.gather(log_q, dim=-1, index=idx)
    p_top = torch.exp(log_p_top)
    q_top = torch.exp(log_q_top)
    kl_top = (p_top * (log_p_top - log_q_top)).sum(dim=-1)

    q_top_sum = q_top.sum(dim=-1)
    q_tail_safe = torch.clamp(1.0 - q_top_sum, min=1e-7 if not exact_f64 else 1e-12)
    p_tail_safe = torch.clamp(p_tail, min=1e-12)
    kl_tail = torch.where(
        p_tail > 1e-7,
        p_tail * (torch.log(p_tail_safe) - torch.log(q_tail_safe)),
        torch.zeros_like(p_tail),
    )
    q_tail_tv = torch.clamp(1.0 - q_top_sum, min=0.0, max=1.0)
    tv = 0.5 * ((p_top - q_top).abs().sum(dim=-1) + (p_tail - q_tail_tv).abs())
    return kl_top + kl_tail, tv


def _top64_tail_kl_per_token(logits, top_ids, top_logprobs, tail_mass, exact_f64: bool = False):
    """Compute per-token top-64 + tail-bucket KL `D_KL(p_teacher || p_student)`."""
    kl, _ = _top64_tail_kl_and_tv_per_token(logits, top_ids, top_logprobs, tail_mass, exact_f64=exact_f64)
    return kl


def _hidden_rel_mse_per_token(s_h, t_h):
    """Scale-invariant per-token relative L2 MSE `||s - t||_2^2 / (||t||_2^2 + 1e-6)`."""
    import torch

    sf = s_h.to(torch.float32)
    tf = t_h.to(torch.float32)
    diff = sf - tf
    denom = (tf * tf).sum(dim=-1) + 1e-6
    return (diff * diff).sum(dim=-1) / denom


def _build_boundary_weights(
    input_ids_t,
    top_ids_t,
    special_token_ids: Sequence[int],
    boundary_weight: float,
):
    """Build per-token loss weights (`boundary_weight` on Inkling's 6 structural control tokens)."""
    import torch

    t_len = int(top_ids_t.shape[0])
    w = torch.ones((t_len,), device=top_ids_t.device, dtype=torch.float32)
    if boundary_weight == 1.0 or not special_token_ids:
        return w
    sp_t = torch.tensor(list(special_token_ids), device=top_ids_t.device, dtype=torch.long)
    top1_is_sp = torch.isin(top_ids_t[:, 0], sp_t)
    if t_len > 1:
        next_in_sp = torch.isin(input_ids_t[1:], sp_t)
        next_is_sp = torch.cat([next_in_sp, torch.zeros((1,), device=top_ids_t.device, dtype=torch.bool)], dim=0)
    else:
        next_is_sp = torch.zeros((t_len,), device=top_ids_t.device, dtype=torch.bool)
    mask = top1_is_sp | next_is_sp
    return torch.where(mask, torch.full_like(w, float(boundary_weight)), w)


def eval_direct_ste_on_teacher_cache(
    model,
    eval_ds: TeacherTop64Dataset,
    kl_chunk_tokens: int = 128,
    eval_batch_seqs: int = 8,
    special_token_ids: Sequence[int] = DEFAULT_SPECIAL_TOKEN_IDS,
    boundary_weight: float = 3.0,
) -> Dict[str, Any]:
    """Evaluate `DirectSTEInkling2` in exact `f64` against cached top-64 teacher logits (no teacher in VRAM!)."""
    import numpy as np
    import torch

    dev = model.dev
    raw_kl_sum = 0.0
    weighted_kl_sum = 0.0
    weight_sum = 0.0
    boundary_kl_sum = 0.0
    boundary_cnt = 0
    top1_hits = 0
    total_pos = 0
    bs = max(int(eval_batch_seqs), 1)

    with torch.no_grad():
        # Pre-compute exact FP32 Direct-STE unembed weight ONCE for the whole eval pass (`10x+` faster!).
        if model.head_tier == "zipf_t8_t4":
            k8, k4 = model._k_unembed_t8, model._k_unembed_t4
            _, _, _, _, _, _, w8_ev, _, _ = _compute_direct_ste_parts(
                model.frozen[f"{k8}__w"],
                model._resolved_scale(f"{k8}__s"),
                model.lora_params.get(f"{k8}__A"),
                model.lora_params.get(f"{k8}__B"),
                bits=8,
                block_size=model.block_size,
            )
            _, _, _, _, _, _, w4_ev, _, _ = _compute_direct_ste_parts(
                model.frozen[f"{k4}__w"],
                model._resolved_scale(f"{k4}__s"),
                model.lora_params.get(f"{k4}__A"),
                model.lora_params.get(f"{k4}__B"),
                bits=4,
                block_size=model.block_size,
            )
            w_u_eval = torch.cat([w8_ev, w4_ev], dim=0).index_select(0, model.frozen["unembed_inv_perm_unpadded"])
        else:
            pk_u = model._k_unembed
            _, _, _, _, _, _, w_u_eval, _, _ = _compute_direct_ste_parts(
                model.frozen[f"{pk_u}__w"],
                model._resolved_scale(f"{pk_u}__s"),
                model.lora_params.get(f"{pk_u}__A"),
                model.lora_params.get(f"{pk_u}__B"),
                bits=8,
                block_size=model.block_size,
            )
        cap_u = float(model.tcfg["final_logit_softcapping"])

        for b0 in range(0, len(eval_ds), bs):
            b1 = min(b0 + bs, len(eval_ds))
            recs = [eval_ds.get_sequence(i) for i in range(b0, b1)]
            seqs = [[int(t) for t in r["input_ids"].tolist()] for r in recs]
            h_rot = model.forward_unembed_rot_batch(seqs, use_checkpoint=False)
            top_ids_t = torch.from_numpy(np.concatenate([r["top_ids"] for r in recs], axis=0).astype("int64")).to(dev)
            top_lp_t = torch.from_numpy(
                np.concatenate([r["top_logprobs"] for r in recs], axis=0).astype("float32")
            ).to(dev)
            tail_t = torch.from_numpy(
                np.concatenate([r["tail_mass"] for r in recs], axis=0).astype("float32")
            ).to(dev)
            w_parts = []
            for r in recs:
                in_r = torch.from_numpy(r["input_ids"].astype("int64")).to(dev)
                tid_r = torch.from_numpy(r["top_ids"].astype("int64")).to(dev)
                w_parts.append(_build_boundary_weights(in_r, tid_r, special_token_ids, boundary_weight))
            w_tok = torch.cat(w_parts, dim=0)

            t_len = int(h_rot.shape[0])
            for c0 in range(0, t_len, kl_chunk_tokens):
                c1 = min(c0 + kl_chunk_tokens, t_len)
                logits_c = torch.tanh((h_rot[c0:c1] @ w_u_eval.T) / cap_u) * cap_u
                kl_c = torch.clamp(
                    _top64_tail_kl_per_token(
                        logits_c, top_ids_t[c0:c1], top_lp_t[c0:c1], tail_t[c0:c1], exact_f64=True
                    ),
                    min=0.0,
                )
                w_c = w_tok[c0:c1].to(torch.float64)
                raw_kl_sum += float(kl_c.sum().item())
                weighted_kl_sum += float((kl_c * w_c).sum().item())
                weight_sum += float(w_c.sum().item())
                b_mask = w_tok[c0:c1] > 1.0
                if bool(b_mask.any().item()):
                    boundary_kl_sum += float(kl_c[b_mask].sum().item())
                    boundary_cnt += int(b_mask.sum().item())
                top1_hits += int((logits_c.argmax(dim=-1) == top_ids_t[c0:c1, 0]).sum().item())
                total_pos += c1 - c0

    return {
        "num_sequences": len(eval_ds),
        "total_positions": total_pos,
        "mean_kl_nats": raw_kl_sum / float(max(total_pos, 1)),
        "weighted_kl_nats": weighted_kl_sum / float(max(weight_sum, 1.0)),
        "boundary_kl_nats": (boundary_kl_sum / float(boundary_cnt)) if boundary_cnt > 0 else 0.0,
        "boundary_positions": boundary_cnt,
        "top1_agreement_pct": 100.0 * float(top1_hits) / float(max(total_pos, 1)),
    }


def eval_pack_against_teacher_top64(
    pack_dir: str,
    teacher_cache_path: str,
    kl_chunk_tokens: int = 256,
    batch_seqs: int = 16,
    chunk_experts: int = 32,
    device: str = "cuda",
    special_token_ids: Sequence[int] = DEFAULT_SPECIAL_TOKEN_IDS,
    boundary_weight: float = 3.0,
) -> Dict[str, Any]:
    """Evaluate any exported `hrnax-v1` pack in exact `f64` against a cached top-64 teacher `.npz`."""
    import torch

    eval_ds = TeacherTop64Dataset(teacher_cache_path)
    raw_kl_sum = 0.0
    boundary_kl_sum = 0.0
    boundary_cnt = 0
    top1_hits = 0
    total_pos = 0

    with FastInkling2GPU(pack_dir, act_f16=True, torch_device=device, load_unembed=True) as runner:
        unembed_ctx = runner.prepare_unembed()
        dev = runner._dev
        for b0 in range(0, len(eval_ds), batch_seqs):
            b1 = min(b0 + batch_seqs, len(eval_ds))
            recs = [eval_ds.get_sequence(i) for i in range(b0, b1)]
            seqs = [[int(t) for t in r["input_ids"].tolist()] for r in recs]
            h_list = runner.forward_logits_batch(
                seqs,
                chunk_experts=chunk_experts,
                compute_logits=False,
                return_unembed_hidden=True,
                return_torch_hidden=True,
            )
            with torch.no_grad():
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
                        raw_kl_sum += float(kl_c.sum().item())
                        b_mask = w_tok[c0:c1] > 1.0
                        if bool(b_mask.any().item()):
                            boundary_kl_sum += float(kl_c[b_mask].sum().item())
                            boundary_cnt += int(b_mask.sum().item())
                        top1_hits += int((logits_c.argmax(dim=-1) == top_ids_t[c0:c1, 0]).sum().item())
                        total_pos += c1 - c0

    return {
        "pack_dir": os.path.abspath(pack_dir),
        "teacher_cache": os.path.abspath(teacher_cache_path),
        "num_sequences": len(eval_ds),
        "total_positions": total_pos,
        "mean_kl_nats": raw_kl_sum / float(max(total_pos, 1)),
        "boundary_kl_nats": (boundary_kl_sum / float(boundary_cnt)) if boundary_cnt > 0 else 0.0,
        "boundary_positions": boundary_cnt,
        "top1_agreement_pct": 100.0 * float(top1_hits) / float(max(total_pos, 1)),
    }


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    prog = min(max(prog, 0.0), 1.0)
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))


def _create_optimizer(
    param_groups: List[Dict[str, Any]],
    optim_kind: str,
    device_type: str,
    betas: Tuple[float, float] = (0.9, 0.999),
):
    import torch

    if optim_kind == "adamw_fused" and device_type == "cuda":
        return torch.optim.AdamW(param_groups, betas=betas, fused=True), "torch_adamw_fused"
    if optim_kind in ("auto", "adamw8bit") and device_type == "cuda":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(param_groups, betas=betas), "bnb_adamw8bit"
        except Exception:
            if optim_kind == "adamw8bit":
                raise RuntimeError("--optim adamw8bit requested, but bitsandbytes is unavailable")
    if device_type == "cuda":
        try:
            return torch.optim.AdamW(param_groups, betas=betas, fused=True), "torch_adamw_fused"
        except Exception:
            pass
    return torch.optim.AdamW(param_groups, betas=betas), "torch_adamw"


def _atomic_torch_save(obj: Any, path: str) -> None:
    import torch

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_direct_ste_qad(
    base_pack_dir: str,
    teacher_cache_path: str,
    out_dir: str,
    eval_teacher_cache: Optional[str] = None,
    hidden_cache_path: Optional[str] = None,
    hidden_loss_weight: float = 0.0,
    dflash_tap_weight: float = 0.0,
    dflash_taps: Sequence[int] = (4, 22, 40, 47),
    tv_weight: float = 0.0,
    steps: Optional[int] = None,
    epochs: float = 1.0,
    grad_accum_seqs: int = 8,
    micro_batch_seqs: int = 1,
    eval_batch_seqs: int = 8,
    kl_chunk_tokens: int = 128,
    allow_tf32: bool = False,
    lora_rank_t8: int = 16,
    lora_rank_t4: int = 8,
    lr_scale: float = 3e-4,
    lr_lora: float = 1e-4,
    lr_lora_t8: Optional[float] = None,
    lr_lora_t4: Optional[float] = None,
    lr_norm: float = 3e-5,
    eps_scale: float = 1e-8,
    eps_lora_t8: float = 1e-8,
    eps_lora_t4: float = 1e-8,
    eps_norm: float = 1e-8,
    wd_scale: float = 0.0,
    wd_lora: float = 0.0,
    beta1: float = 0.9,
    beta2: float = 0.999,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.1,
    grad_clip: float = 1.0,
    boundary_weight: float = 3.0,
    norm_anchor_wd: float = 1e-4,
    train_norms: bool = True,
    train_su: bool = False,
    train_router: bool = False,
    freeze_attn: bool = False,
    freeze_unembed: bool = False,
    freeze_norms: bool = False,
    min_expert_tokens: int = 0,
    step3a_mode: bool = False,
    init_from: Optional[str] = None,
    reset_unembed: bool = False,
    optim_kind: str = "auto",
    use_checkpoint: bool = True,
    eval_every_steps: int = 250,
    save_every_steps: int = 100,
    save_every_sec: float = 600.0,
    mirror_dir: Optional[str] = None,
    resume_path: Optional[str] = None,
    auto_resume: bool = False,
    seed: int = 20261126,
    device: str = "cuda",
    special_token_ids: Sequence[int] = DEFAULT_SPECIAL_TOKEN_IDS,
    return_model: bool = False,
) -> Dict[str, Any]:
    """Stage 2: Direct-STE / Masked-Sparse Scale + LoRA QAD or Step 3A continuous polish."""
    import numpy as np
    import torch

    os.makedirs(out_dir, exist_ok=True)
    ckpt_latest = os.path.join(os.path.abspath(out_dir), "trainable_state.pt")
    ckpt_best = os.path.join(os.path.abspath(out_dir), "best_trainable_state.pt")
    log_path = os.path.join(os.path.abspath(out_dir), "train_log.jsonl")

    if resume_path is None and auto_resume and os.path.isfile(ckpt_latest):
        resume_path = ckpt_latest

    if step3a_mode:
        lora_rank_t8 = 0
        lora_rank_t4 = 0
        freeze_attn = True
        freeze_unembed = True
        train_su = False
        train_router = False

    train_ds = TeacherTop64Dataset(teacher_cache_path, hidden_cache_path=hidden_cache_path)
    eval_ds = TeacherTop64Dataset(eval_teacher_cache) if eval_teacher_cache else None
    use_hidden_loss = bool(float(hidden_loss_weight) > 0.0 and train_ds.has_hidden)
    use_dflash_loss = bool(float(dflash_tap_weight) > 0.0 and train_ds.has_hidden)
    need_taps = use_hidden_loss or use_dflash_loss
    if (float(hidden_loss_weight) > 0.0 or float(dflash_tap_weight) > 0.0) and not train_ds.has_hidden:
        raise ValueError("--hidden-loss-weight / --dflash-tap-weight > 0 requires --hidden-cache")
    dflash_tap_list = [v for v in dflash_taps if v in train_ds.tap_visits] if use_dflash_loss else []
    if use_dflash_loss and not dflash_tap_list:
        raise ValueError(
            f"--dflash-taps={list(dflash_taps)} has no intersection with hidden cache taps={train_ds.tap_visits}"
        )

    if steps is not None:
        total_steps = int(steps)
    else:
        total_steps = max(1, int(round((len(train_ds) * float(epochs)) / float(max(grad_accum_seqs, 1)))))
    warmup_steps = int(round(total_steps * warmup_frac)) if total_steps >= 10 else 0

    model_cls = get_direct_ste_model_cls()
    model = model_cls(
        base_pack_dir=base_pack_dir,
        device=device,
        lora_rank_t8=lora_rank_t8,
        lora_rank_t4=lora_rank_t4,
        train_norms=train_norms,
        train_su=train_su,
        train_router=train_router,
        freeze_attn=freeze_attn,
        freeze_unembed=freeze_unembed,
        freeze_norms=freeze_norms,
        seed=seed,
    )

    if init_from is not None and (resume_path is None or not os.path.isfile(resume_path)):
        init_ckpt = torch.load(init_from, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(init_ckpt)
        if not train_norms and "norm_params" in init_ckpt:
            with torch.no_grad():
                for k, v in init_ckpt["norm_params"].items():
                    if k in model.frozen:
                        model.frozen[k].copy_(v.to(device=model.dev, dtype=model.frozen[k].dtype))
        if reset_unembed:
            model.reset_unembed_to_base()
        print(
            f"[qad] initialized weights from {init_from} (step={init_ckpt.get('step')}, reset_unembed={reset_unembed})",
            flush=True,
        )

    param_groups = model.trainable_param_groups(
        lr_scale=lr_scale,
        lr_lora=lr_lora,
        lr_norm=lr_norm,
        lr_lora_t8=lr_lora_t8,
        lr_lora_t4=lr_lora_t4,
        eps_scale=eps_scale,
        eps_lora_t8=eps_lora_t8,
        eps_lora_t4=eps_lora_t4,
        eps_norm=eps_norm,
        wd_scale=wd_scale,
        wd_lora=wd_lora,
    )
    base_lrs = [float(g["lr"]) for g in param_groups]
    optimizer, optim_used = _create_optimizer(
        param_groups,
        optim_kind=optim_kind,
        device_type=model.dev.type,
        betas=(float(beta1), float(beta2)),
    )
    all_trainable = [p for g in param_groups for p in g["params"]]
    trainable_count = sum(int(p.numel()) for p in all_trainable)

    # Deterministic epoch-shuffled sequence order (stored in checkpoint for exact resume!).
    rng_py = random.Random(seed)
    order: List[int] = list(range(len(train_ds)))
    rng_py.shuffle(order)
    cursor = 0
    start_step = 0
    best_eval_kl = float("inf")
    history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []

    if resume_path is not None and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ckpt)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        cursor = int(ckpt.get("cursor", 0))
        if "order" in ckpt:
            order = [int(i) for i in ckpt["order"]]
        best_eval_kl = float(ckpt.get("best_eval_kl", float("inf")))
        if "py_rng_state" in ckpt:
            rng_py.setstate(ckpt["py_rng_state"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"])
        if model.dev.type == "cuda" and "cuda_rng_state" in ckpt and ckpt["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"], model.dev)
        print(
            f"[qad] resumed from {resume_path} at step {start_step}/{total_steps} (best_eval_kl={best_eval_kl:.6f})",
            flush=True,
        )

    def _save_ckpt(step_done: int, path: str) -> None:
        payload = model.trainable_state_dict()
        payload.update(
            {
                "step": step_done,
                "total_steps": total_steps,
                "cursor": cursor,
                "order": order,
                "best_eval_kl": best_eval_kl,
                "optimizer": optimizer.state_dict(),
                "py_rng_state": rng_py.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state(model.dev) if model.dev.type == "cuda" else None
                ),
            }
        )
        _atomic_torch_save(payload, path)
        if mirror_dir:
            try:
                os.makedirs(mirror_dir, exist_ok=True)
                dst_m = os.path.join(mirror_dir, os.path.basename(path))
                shutil.copy2(path, dst_m + ".tmp")
                os.replace(dst_m + ".tmp", dst_m)
                if os.path.isfile(log_path):
                    shutil.copy2(log_path, os.path.join(mirror_dir, "train_log.jsonl"))
            except Exception as exc:
                print(f"[qad] warning: mirror to {mirror_dir} failed ({exc})", flush=True)

    # Step 0 baseline eval before first gradient step (when not resuming mid-run).
    if eval_ds is not None and start_step == 0:
        model.fast_bf16 = False
        if model.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        ev0 = eval_direct_ste_on_teacher_cache(
            model,
            eval_ds,
            kl_chunk_tokens=kl_chunk_tokens,
            eval_batch_seqs=eval_batch_seqs,
            special_token_ids=special_token_ids,
            boundary_weight=boundary_weight,
        )
        ev0["step"] = 0
        eval_history.append(ev0)
        best_eval_kl = float(ev0["mean_kl_nats"])
        _save_ckpt(0, ckpt_best)
        print(
            f"[qad-eval] step 0: mean_kl={ev0['mean_kl_nats']:.6f} nats "
            f"top1={ev0['top1_agreement_pct']:.2f}% boundary_kl={ev0['boundary_kl_nats']:.6f}",
            flush=True,
        )

    last_save_t = time.monotonic()
    t_train0 = time.monotonic()
    grad_norms_seen: Dict[str, float] = {
        "scale": 0.0,
        "lora_t8_A": 0.0,
        "lora_t8_B": 0.0,
        "lora_t4_A": 0.0,
        "lora_t4_B": 0.0,
        "norm": 0.0,
    }
    mb_sz = max(1, min(int(micro_batch_seqs), int(grad_accum_seqs)))

    for step in range(start_step, total_steps):
        t_st0 = time.monotonic()
        model.fast_bf16 = bool(allow_tf32 and model.dev.type == "cuda")
        if model.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        lr_mult = _cosine_lr_multiplier(step, total_steps, warmup_steps, min_lr_ratio=min_lr_ratio)
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * lr_mult

        optimizer.zero_grad(set_to_none=True)
        if int(min_expert_tokens) > 0:
            model.reset_expert_step_hits()
        else:
            model._step_expert_hits = None
        step_wkl_sum = 0.0
        step_w_sum = 0.0
        step_raw_kl_sum = 0.0
        step_hmse_sum = 0.0
        step_pos = 0
        step_top1 = 0

        seqs_done_in_step = 0
        while seqs_done_in_step < grad_accum_seqs:
            cur_mb = min(mb_sz, grad_accum_seqs - seqs_done_in_step)
            recs_mb = []
            for _ in range(cur_mb):
                if cursor >= len(order):
                    order = list(range(len(train_ds)))
                    rng_py.shuffle(order)
                    cursor = 0
                seq_idx = order[cursor]
                cursor += 1
                recs_mb.append(train_ds.get_sequence(seq_idx))
            seqs_done_in_step += cur_mb

            seqs_ids = [[int(t) for t in r["input_ids"].tolist()] for r in recs_mb]
            # Forward through 48 checkpointed visits -> rotated final hidden `[sum(T), H]` (+ optional taps).
            model._count_expert_hits = bool(int(min_expert_tokens) > 0)
            try:
                if need_taps:
                    h_rot, h_final, taps_out = model.forward_unembed_rot_batch(
                        seqs_ids,
                        use_checkpoint=use_checkpoint,
                        tap_visits=train_ds.tap_visits,
                        return_hidden=True,
                    )
                else:
                    h_rot = model.forward_unembed_rot_batch(seqs_ids, use_checkpoint=use_checkpoint)
                    h_final = None
                    taps_out = {}
            finally:
                model._count_expert_hits = False
            h_rot_det = h_rot.detach().requires_grad_(True)

            top_ids_t = torch.from_numpy(
                np.concatenate([r["top_ids"] for r in recs_mb], axis=0).astype(np.int64)
            ).to(model.dev)
            top_lp_t = torch.from_numpy(
                np.concatenate([r["top_logprobs"] for r in recs_mb], axis=0).astype(np.float32)
            ).to(model.dev)
            tail_t = torch.from_numpy(
                np.concatenate([r["tail_mass"] for r in recs_mb], axis=0).astype(np.float32)
            ).to(model.dev)

            w_parts = []
            coeff_parts = []
            h_coeff_parts = []
            for r in recs_mb:
                in_r = torch.from_numpy(r["input_ids"].astype(np.int64)).to(model.dev)
                tid_r = torch.from_numpy(r["top_ids"].astype(np.int64)).to(model.dev)
                w_r = _build_boundary_weights(in_r, tid_r, special_token_ids, boundary_weight)
                denom_r = float(w_r.sum().item()) * float(grad_accum_seqs)
                w_parts.append(w_r)
                coeff_parts.append(w_r / denom_r)
                if need_taps:
                    h_coeff_parts.append(
                        torch.full((int(in_r.shape[0]),), 1.0 / (float(in_r.shape[0]) * float(grad_accum_seqs)), device=model.dev, dtype=torch.float32)
                    )
            w_tok = torch.cat(w_parts, dim=0)
            coeff_tok = torch.cat(coeff_parts, dim=0)

            # Chunked unembed + exact top-64 + tail KL (+ optional TV) backward.
            r_s, wkl_s, w_s, t1_s, pos_s = model.unembed_chunked_kl_backward_fast(
                h_rot_det,
                top_ids_t,
                top_lp_t,
                tail_t,
                w_tok,
                coeff_tok,
                kl_chunk_tokens=kl_chunk_tokens,
                tv_weight=tv_weight,
            )
            step_raw_kl_sum += r_s
            step_wkl_sum += wkl_s
            step_w_sum += w_s
            step_top1 += t1_s
            step_pos += pos_s

            # Single combined backward pass through all 48 checkpointed visits!
            if need_taps:
                h_coeff_tok = torch.cat(h_coeff_parts, dim=0)
                trunk_extra = 0.0
                if use_hidden_loss:
                    t_fin = torch.from_numpy(
                        np.concatenate([r["h_final"] for r in recs_mb], axis=0).astype(np.float32)
                    ).to(model.dev)
                    hmse_terms = [_hidden_rel_mse_per_token(h_final, t_fin)]
                    for v in train_ds.tap_visits:
                        t_v = torch.from_numpy(
                            np.concatenate([r["h_taps"][v] for r in recs_mb], axis=0).astype(np.float32)
                        ).to(model.dev)
                        hmse_terms.append(_hidden_rel_mse_per_token(taps_out[v], t_v))
                    hmse_tok = sum(hmse_terms) / float(len(hmse_terms))
                    step_hmse_sum += float(hmse_tok.detach().sum().item())
                    trunk_extra = trunk_extra + float(hidden_loss_weight) * (hmse_tok * h_coeff_tok).sum()
                if use_dflash_loss and dflash_tap_list:
                    df_terms = []
                    for v in dflash_tap_list:
                        t_v = torch.from_numpy(
                            np.concatenate([r["h_taps"][v] for r in recs_mb], axis=0).astype(np.float32)
                        ).to(model.dev)
                        df_terms.append(_hidden_rel_mse_per_token(taps_out[v], t_v))
                    df_tok = sum(df_terms) / float(len(df_terms))
                    if not use_hidden_loss:
                        step_hmse_sum += float(df_tok.detach().sum().item())
                    trunk_extra = trunk_extra + float(dflash_tap_weight) * (df_tok * h_coeff_tok).sum()
                trunk_obj = (h_rot * h_rot_det.grad).sum() + trunk_extra
                trunk_obj.backward()
            else:
                h_rot.backward(h_rot_det.grad)

        # Gentle anchor regularization on norms (once per optimizer step).
        reg_loss = model.anchor_regularization_loss(norm_anchor_wd=norm_anchor_wd)
        if reg_loss is not None:
            reg_loss.backward()

        # Masked-Sparse expert gate: zero grads and freeze parameters for experts below `min_expert_tokens`.
        cold_restore: List[Tuple[Any, Any, Any]] = []
        masked_cold_experts = 0
        if int(min_expert_tokens) > 0 and model._step_expert_hits is not None:
            tau = int(min_expert_tokens)
            with torch.no_grad():
                for l, hits in enumerate(model._step_expert_hits):
                    cold_ids = [e for e, cnt in enumerate(hits) if cnt < tau]
                    if not cold_ids:
                        continue
                    masked_cold_experts += len(cold_ids)
                    cold_idx = torch.tensor(cold_ids, device=model.dev, dtype=torch.long)
                    lm = model.layer_meta[l]
                    for base_k in (lm["k_gu"], lm["k_dn"]):
                        for pdict, suffix in (
                            (model.scale_params, "__s"),
                            (model.lora_params, "__A"),
                            (model.lora_params, "__B"),
                        ):
                            pk_full = f"{base_k}{suffix}"
                            if pk_full not in pdict:
                                continue
                            p = pdict[pk_full]
                            if p.grad is not None:
                                p.grad.index_fill_(0, cold_idx, 0.0)
                            if p.requires_grad:
                                cold_restore.append((p, cold_idx, p.data.index_select(0, cold_idx).clone()))

        # Track gradient norms across parameter categories (for diagnostics & smoke tests).
        with torch.no_grad():
            def _cat_norm(ps) -> float:
                sq = 0.0
                for p in ps:
                    if p.grad is not None:
                        sq += float((p.grad.detach() * p.grad.detach()).sum().item())
                return math.sqrt(sq)

            g_scale = _cat_norm(model.scale_params.values())
            g_norm = _cat_norm(model.norm_params.values())
            g_t8_a = _cat_norm(
                v
                for k, v in model.lora_params.items()
                if k.endswith("__A") and model.lora_tier.get(k, "t4" if "experts" in k else "t8") == "t8"
            )
            g_t8_b = _cat_norm(
                v
                for k, v in model.lora_params.items()
                if k.endswith("__B") and model.lora_tier.get(k, "t4" if "experts" in k else "t8") == "t8"
            )
            g_t4_a = _cat_norm(
                v
                for k, v in model.lora_params.items()
                if k.endswith("__A") and model.lora_tier.get(k, "t4" if "experts" in k else "t8") == "t4"
            )
            g_t4_b = _cat_norm(
                v
                for k, v in model.lora_params.items()
                if k.endswith("__B") and model.lora_tier.get(k, "t4" if "experts" in k else "t8") == "t4"
            )
            grad_norms_seen["scale"] = max(grad_norms_seen["scale"], g_scale)
            grad_norms_seen["norm"] = max(grad_norms_seen["norm"], g_norm)
            grad_norms_seen["lora_t8_A"] = max(grad_norms_seen["lora_t8_A"], g_t8_a)
            grad_norms_seen["lora_t8_B"] = max(grad_norms_seen["lora_t8_B"], g_t8_b)
            grad_norms_seen["lora_t4_A"] = max(grad_norms_seen["lora_t4_A"], g_t4_a)
            grad_norms_seen["lora_t4_B"] = max(grad_norms_seen["lora_t4_B"], g_t4_b)

        total_grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=grad_clip).item())
        if not math.isfinite(total_grad_norm):
            raise FloatingPointError(f"non-finite gradient norm at step {step + 1}: {total_grad_norm}")
        optimizer.step()
        if cold_restore:
            with torch.no_grad():
                for p, cold_idx, prev_vals in cold_restore:
                    p.data.index_copy_(0, cold_idx, prev_vals)

        step_done = step + 1
        step_sec = time.monotonic() - t_st0
        rec_log = {
            "step": step_done,
            "weighted_kl": step_wkl_sum / float(max(step_w_sum, 1.0)),
            "mean_kl": step_raw_kl_sum / float(max(step_pos, 1)),
            "hidden_rel_mse": (step_hmse_sum / float(max(step_pos, 1))) if need_taps else None,
            "top1_pct": 100.0 * float(step_top1) / float(max(step_pos, 1)),
            "tokens": step_pos,
            "masked_cold_experts": masked_cold_experts,
            "grad_norm": total_grad_norm,
            "lr_mult": lr_mult,
            "sec": step_sec,
            "tok_per_sec": float(step_pos) / max(step_sec, 1e-6),
        }
        history.append(rec_log)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec_log) + "\n")

        if step_done == 1 or step_done == total_steps or (step_done % 10 == 0):
            vram_gb = (
                torch.cuda.max_memory_allocated(model.dev) / float(1 << 30)
                if model.dev.type == "cuda"
                else 0.0
            )
            hm_str = f" hMSE={rec_log['hidden_rel_mse']:.5f}" if use_hidden_loss else ""
            print(
                f"[qad] step {step_done}/{total_steps} | wKL={rec_log['weighted_kl']:.6f} "
                f"KL={rec_log['mean_kl']:.6f}{hm_str} top1={rec_log['top1_pct']:.2f}% "
                f"gnorm={total_grad_norm:.3f} lr×={lr_mult:.3f} "
                f"({rec_log['tok_per_sec']:.0f} tok/s"
                + (f", peak_vram={vram_gb:.1f}GB)" if model.dev.type == "cuda" else ")"),
                flush=True,
            )

        # Periodic live eval on sealed 256-ctx teacher cache (keeps best checkpoint!).
        if eval_ds is not None and (
            (eval_every_steps > 0 and step_done % eval_every_steps == 0) or step_done == total_steps
        ):
            model.fast_bf16 = False
            if model.dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = False
            ev = eval_direct_ste_on_teacher_cache(
                model,
                eval_ds,
                kl_chunk_tokens=kl_chunk_tokens,
                eval_batch_seqs=eval_batch_seqs,
                special_token_ids=special_token_ids,
                boundary_weight=boundary_weight,
            )
            ev["step"] = step_done
            ev["code_stats"] = model.sample_code_flip_stats()
            eval_history.append(ev)
            improved = ev["mean_kl_nats"] < best_eval_kl
            if improved:
                best_eval_kl = float(ev["mean_kl_nats"])
                _save_ckpt(step_done, ckpt_best)
            cs = ev["code_stats"]
            print(
                f"[qad-eval] step {step_done}: mean_kl={ev['mean_kl_nats']:.6f} nats "
                f"top1={ev['top1_agreement_pct']:.2f}% boundary_kl={ev['boundary_kl_nats']:.6f} "
                f"t4_flips={cs['t4_flip_pct']:.2f}% t8_flips={cs['t8_flip_pct']:.2f}% "
                f"s_drift={cs['mean_scale_rel_pct']:.2f}%"
                + (" [NEW BEST]" if improved else ""),
                flush=True,
            )

        now = time.monotonic()
        if (
            (save_every_steps > 0 and step_done % save_every_steps == 0)
            or (save_every_sec > 0 and (now - last_save_t) >= save_every_sec)
            or step_done == total_steps
        ):
            _save_ckpt(step_done, ckpt_latest)
            last_save_t = now

    if not os.path.isfile(ckpt_best):
        shutil.copy2(ckpt_latest, ckpt_best)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(model.dev) / float(1 << 30)
        if model.dev.type == "cuda"
        else 0.0
    )
    summary: Dict[str, Any] = {
        "out_dir": os.path.abspath(out_dir),
        "latest_ckpt": ckpt_latest,
        "best_ckpt": ckpt_best,
        "optimizer": optim_used,
        "trainable_params": trainable_count,
        "steps_completed": total_steps,
        "elapsed_sec": time.monotonic() - t_train0,
        "peak_vram_gb": peak_vram_gb,
        "initial_loss": history[0]["weighted_kl"] if history else None,
        "final_loss": history[-1]["weighted_kl"] if history else None,
        "best_eval_kl_nats": best_eval_kl if math.isfinite(best_eval_kl) else None,
        "max_grad_norms": grad_norms_seen,
        "history": history,
        "eval_history": eval_history,
    }
    with open(os.path.join(os.path.abspath(out_dir), "qad_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if return_model:
        summary["model"] = model
    return summary


# ---------------------------------------------------------------------------
# Stage 3: Bit-Exact Zero-Bake-In-Loss `hrnax-v1` Export & Verification
# ---------------------------------------------------------------------------


def export_qad_hrnax_pack(
    base_pack_dir: str,
    trainable_state_path: str,
    dst_dir: str,
    max_shard_bytes: int = 5 * GIB,
    chunk_experts: int = 32,
    device: str = "cpu",
    sealed_eval_npz: Optional[str] = None,
    kl_chunk_tokens: int = 256,
    step3a_polish: bool = False,
) -> Dict[str, Any]:
    """Stage 3: Bake trained Direct-STE scales, LoRAs, and norms into a verified `hrnax-v1` / `hrnax-v4` pack.

    Evaluates the EXACT SAME formula as training forward (`_compute_direct_ste_parts`) so exported
    weights are bit-identical to the training Direct-STE weights (`0.000000` bake-in loss!).
    Copies `embed`, `hrq_vocab_perm`, untouched plain trunk tensors, and native `BF16` vision tower byte-for-byte.
    """
    import numpy as np
    import torch

    t0 = time.monotonic()
    base_abs = os.path.abspath(base_pack_dir)
    dst_abs = os.path.abspath(dst_dir)
    os.makedirs(dst_abs, exist_ok=True)

    dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    dev = torch.device(dev_str)

    cfg = load_config(base_abs)
    qcfg = cfg.get("quantization_config") or {}
    fmt_ver = int(qcfg.get("format_version", 0))
    if qcfg.get("quant_method") != "hrnax" or fmt_ver not in (1, 4):
        raise ValueError(f"base pack is not hrnax-v1/hrnax-v4: {qcfg}")
    block_size: Optional[int] = qcfg.get("block_size")
    if fmt_ver == 4:
        expert_tiers = qcfg.get("expert_tiers") or []
        attn_tiers = qcfg.get("attn_tiers") or []
        t8_layers = {l for l, tier in enumerate(expert_tiers) if str(tier) == "t8"}
        attn_t4_layers = {l for l, tier in enumerate(attn_tiers) if str(tier) == "t4"}
        head_tier = str(qcfg.get("head_tier", "t8"))
    else:
        t8_layers = set(int(x) for x in qcfg.get("t8_expert_layers", []))
        attn_t4_layers = set()
        head_tier = "t8"
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    n_exp = int(tc["n_routed_experts"])
    unpadded = int(tc["unpadded_vocab_size"])

    ckpt = torch.load(trainable_state_path, map_location="cpu", weights_only=False)
    scale_sd: Dict[str, torch.Tensor] = ckpt.get("scale_params", {})
    lora_sd: Dict[str, torch.Tensor] = ckpt.get("lora_params", {})
    norm_sd: Dict[str, torch.Tensor] = ckpt.get("norm_params", {})
    su_sd: Dict[str, torch.Tensor] = ckpt.get("su_params", {})
    router_sd: Dict[str, torch.Tensor] = ckpt.get("router_params", {})

    def _pk(name: str) -> str:
        return name.replace(".", "__")

    def _bake_2d(q_init_t: torch.Tensor, pk: str, bits: int):
        s_master = scale_sd[f"{pk}__s"].to(dev)
        a_t = lora_sd[f"{pk}__A"].to(dev) if f"{pk}__A" in lora_sd else None
        b_t = lora_sd[f"{pk}__B"].to(dev) if f"{pk}__B" in lora_sd else None
        with torch.no_grad():
            q_int, _, _, _, s_f16, _, _, _, _ = _compute_direct_ste_parts(
                q_init_t.to(dev), s_master, a_t, b_t, bits=bits, block_size=block_size
            )
            q_i8 = q_int.to(torch.int8)
            w_out = pack_i4_le_torch(q_i8) if bits == 4 else q_i8
            return w_out.cpu().numpy(), s_f16.cpu().numpy()

    def _bake_experts_chunked(store: SafetensorsStore, base_name: str, bits: int):
        pk = _pk(base_name)
        s_all_master = scale_sd[f"{pk}__s"]
        a_all = lora_sd.get(f"{pk}__A")
        b_all = lora_sd.get(f"{pk}__B")
        w_meta = store.meta(f"{base_name}.hrq_w")
        s_meta = store.meta(f"{base_name}.hrq_s")
        w_np_dt = np.int8 if bits == 8 else np.uint8
        w_out_all = np.empty(w_meta.shape, dtype=w_np_dt)
        s_out_all = np.empty(s_meta.shape, dtype=np.float16)

        with torch.no_grad():
            for e0 in range(0, n_exp, chunk_experts):
                e1 = min(e0 + chunk_experts, n_exp)
                w_slice = store.load_raw_slice_axis0_np(f"{base_name}.hrq_w", e0, e1)
                for e in range(e0, e1):
                    q_e = torch.from_numpy(w_slice[e - e0]).to(dev)
                    s_e = s_all_master[e].to(dev)
                    a_e = a_all[e].to(dev) if a_all is not None else None
                    b_e = b_all[e].to(dev) if b_all is not None else None
                    q_int, _, _, _, s_f16, _, _, _, _ = _compute_direct_ste_parts(
                        q_e, s_e, a_e, b_e, bits=bits, block_size=block_size
                    )
                    q_i8 = q_int.to(torch.int8)
                    w_e = pack_i4_le_torch(q_i8) if bits == 4 else q_i8
                    w_out_all[e] = w_e.cpu().numpy()
                    s_out_all[e] = s_f16.cpu().numpy()
        return w_out_all, s_out_all

    # Build lookup of baked replacement tensors we will stream out.
    baked_linear_bases: Dict[str, Tuple[int, bool]] = {}  # base_name -> (bits, is_expert_3d)
    if head_tier == "t8":
        baked_linear_bases["model.llm.unembed"] = (8, False)
    for l in range(n_layers):
        a = f"model.llm.layers.{l}.attn"
        attn_bits = 4 if l in attn_t4_layers else 8
        for pname in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
            baked_linear_bases[f"{a}.{pname}"] = (attn_bits, False)
        exp_bits = 8 if l in t8_layers else 4
        ep = f"model.llm.layers.{l}.mlp.experts"
        baked_linear_bases[f"{ep}.gate_up"] = (exp_bits, True)
        baked_linear_bases[f"{ep}.down"] = (exp_bits, True)

    writer = ShardedSafetensorsWriter(dst_abs, max_shard_bytes=max_shard_bytes)
    handled: set = set()
    baked_linears_count = 0
    updated_norms_count = 0

    with SafetensorsStore(base_abs) as store:
        # Preserve original tensor order so shard layout stays clean and deterministic.
        all_names = list(store.tensors.keys())
        for name in all_names:
            if name in handled:
                continue

            if head_tier == "zipf_t8_t4" and name in (
                "model.llm.unembed.hrq_w_t8",
                "model.llm.unembed.hrq_s_t8",
                "model.llm.unembed.hrq_w_t4",
                "model.llm.unembed.hrq_s_t4",
            ):
                if "model.llm.unembed.hrq_w_t8" not in handled:
                    for suf, u_bits, u_dt in (("t8", 8, "I8"), ("t4", 4, "U8")):
                        w_name = f"model.llm.unembed.hrq_w_{suf}"
                        s_name = f"model.llm.unembed.hrq_s_{suf}"
                        pk_z = _pk(f"model.llm.unembed.{suf}")
                        w_raw = store.load_raw_np(w_name)
                        if f"{pk_z}__s" in scale_sd:
                            w_out, s_out = _bake_2d(torch.from_numpy(w_raw), pk_z, bits=u_bits)
                            baked_linears_count += 1
                        else:
                            w_out = w_raw
                            s_out = store.load_raw_np(s_name)
                        writer.add_numpy(w_name, w_out, u_dt)
                        writer.add_numpy(s_name, s_out, "F16")
                        handled.add(w_name)
                        handled.add(s_name)
                continue

            # 1. Quantized linear pair (`.hrq_w` + `.hrq_s`)
            if name.endswith(".hrq_w"):
                base = name[: -len(".hrq_w")]
                if base in baked_linear_bases and f"{_pk(base)}__s" in scale_sd:
                    bits, is_3d = baked_linear_bases[base]
                    w_dt = "I8" if bits == 8 else "U8"
                    if is_3d:
                        w_out, s_out = _bake_experts_chunked(store, base, bits=bits)
                    elif base == "model.llm.unembed":
                        # Bake active rows [:unpadded], keep padded rows [unpadded:] untouched!
                        w_full = store.load_raw_np(name)
                        s_full = store.load_raw_np(f"{base}.hrq_s")
                        w_act, s_act = _bake_2d(torch.from_numpy(w_full[:unpadded]), _pk(base), bits=8)
                        w_out = w_full.copy()
                        s_out = s_full.copy()
                        w_out[:unpadded] = w_act
                        s_out[:unpadded] = s_act
                    else:
                        w_raw = store.load_raw_np(name)
                        w_out, s_out = _bake_2d(torch.from_numpy(w_raw), _pk(base), bits=bits)
                    writer.add_numpy(f"{base}.hrq_w", w_out, w_dt)
                    writer.add_numpy(f"{base}.hrq_s", s_out, "F16")
                    handled.add(f"{base}.hrq_w")
                    handled.add(f"{base}.hrq_s")
                    baked_linears_count += 1
                    continue

            if name.endswith(".hrq_s"):
                base = name[: -len(".hrq_s")]
                if base in baked_linear_bases and f"{_pk(base)}__s" in scale_sd:
                    # Will be emitted alongside `.hrq_w` (or already emitted).
                    if f"{base}.hrq_w" not in handled:
                        bits, is_3d = baked_linear_bases[base]
                        w_dt = "I8" if bits == 8 else "U8"
                        if is_3d:
                            w_out, s_out = _bake_experts_chunked(store, base, bits=bits)
                        elif base == "model.llm.unembed":
                            w_full = store.load_raw_np(f"{base}.hrq_w")
                            s_full = store.load_raw_np(name)
                            w_act, s_act = _bake_2d(torch.from_numpy(w_full[:unpadded]), _pk(base), bits=8)
                            w_out = w_full.copy()
                            s_out = s_full.copy()
                            w_out[:unpadded] = w_act
                            s_out[:unpadded] = s_act
                        else:
                            w_raw = store.load_raw_np(f"{base}.hrq_w")
                            w_out, s_out = _bake_2d(torch.from_numpy(w_raw), _pk(base), bits=bits)
                        writer.add_numpy(f"{base}.hrq_w", w_out, w_dt)
                        writer.add_numpy(f"{base}.hrq_s", s_out, "F16")
                        handled.add(f"{base}.hrq_w")
                        handled.add(f"{base}.hrq_s")
                        baked_linears_count += 1
                    continue

            # 2. Optional updated `.hrq_su`
            pk = _pk(name)
            if pk in su_sd:
                su_t = su_sd[pk].to(torch.float32)
                sign = torch.where(su_t < 0, -torch.ones_like(su_t), torch.ones_like(su_t))
                su_f16 = (sign * torch.clamp(su_t.abs(), min=0.125, max=8.0)).to(torch.float16).cpu().numpy()
                writer.add_numpy(name, su_f16, "F16")
                handled.add(name)
                continue

            # 3. Updated plain norms or optional router weights (exact BF16 rounding matching `_ste_bf16`!)
            if pk in norm_sd or pk in router_sd:
                src_t = norm_sd[pk] if pk in norm_sd else router_sd[pk]
                m = store.meta(name)
                if m.dtype == "BF16":
                    bf16_f32 = src_t.to(torch.bfloat16).to(torch.float32).cpu().numpy()
                    writer.add_raw(name, "BF16", m.shape, f32_to_bf16_bytes_np(bf16_f32))
                elif m.dtype == "F32":
                    writer.add_numpy(name, src_t.to(torch.float32).cpu().numpy(), "F32")
                elif m.dtype == "F16":
                    writer.add_numpy(name, src_t.to(torch.float16).cpu().numpy(), "F16")
                else:
                    raise ValueError(f"unexpected norm/router dtype {m.dtype} for {name}")
                handled.add(name)
                updated_norms_count += 1
                continue

            # 4. All untouched tensors (`embed`, plain trunk, AND native BF16 vision tower) copied byte-for-byte!
            m = store.meta(name)
            writer.add_raw(name, m.dtype, m.shape, store.raw_bytes(name))
            handled.add(name)

    shard_summary = writer.finalize()

    # Copy config.json and auxiliary tokenizer/template files unchanged.
    shutil.copy2(os.path.join(base_abs, "config.json"), os.path.join(dst_abs, "config.json"))
    copied_aux: List[str] = []
    for fn in AUX_FILES_TO_COPY:
        sp = os.path.join(base_abs, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(dst_abs, fn))
            copied_aux.append(fn)

    verify = verify_hrnax_pack(dst_abs)
    if not verify["ok"]:
        raise RuntimeError(f"exported QAD pack failed verify_hrnax_pack: {verify}")
    _write_sha256sums(dst_abs)

    sealed_eval = None
    if sealed_eval_npz is not None:
        sealed_eval = eval_pack_against_teacher_top64(
            dst_abs,
            sealed_eval_npz,
            kl_chunk_tokens=kl_chunk_tokens,
            chunk_experts=chunk_experts,
            device=dev_str,
        )

    out = {
        "dst_dir": dst_abs,
        "base_pack_dir": base_abs,
        "trainable_state_path": os.path.abspath(trainable_state_path),
        "baked_linears": baked_linears_count,
        "updated_norms_and_router": updated_norms_count,
        "step3a_polish": bool(step3a_polish),
        "shards": shard_summary,
        "copied_aux": copied_aux,
        "verify": verify,
        "sealed_eval": sealed_eval,
        "elapsed_sec": time.monotonic() - t0,
    }
    return out
