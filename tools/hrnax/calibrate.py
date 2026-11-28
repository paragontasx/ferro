"""Inkling 2 looped forward pass (original native & HR-NAX F16 fake-quant) and streaming
visit-by-visit macro-batched calibration Hessian capture.

Matches `crates/model-inkling2/src/twin/forward.rs` semantics exactly:
  - 24-layer / 48-visit looped schedule (`core_start..core_end` x `num_passes`, prelude restart,
    cross-pass bank, depth attention, message gates)
  - Visit-by-visit macro-batching across `batch_seqs` sequences (48 visits per macro-batch instead
    of `N_seq * 48`), loading and dequantizing each layer's weights & expert chunks once per batch
    and executing GEMMs + native/HR-NAX dequantization on GPU when `torch_device` is set.
  - Per-expert routed-token Hessians for `down` (`[E, inter, inter]`) and `gate_up` (exact `[E, H, H]`
    when within budget, or diagonal-rescaled PSD fallback `diag(s_e) @ H_layer @ diag(s_e)` from
    per-expert `gu_expert_sq [E, H]` with linear shrinkage below `min_expert_hits`).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .inkling2_source import (
    DTYPE_SIZES,
    SafetensorsStore,
    _load_scale_2_slice,
    _luts_torch,
    dequantize_native_expert_chunk_np,
    dequantize_native_expert_chunk_torch,
    detect_expert_format,
    is_full_layer,
    is_looped_layer,
    load_config,
    visit_schedule,
)
from .quant import dequant_hrnax_np, dequant_hrnax_torch
from .rotation import full_row_rotate_np, full_row_rotate_torch

RMS_EPS_UNWEIGHTED = 1e-6


def collect_token_counts(sequences: Sequence[Sequence[int]], vocab_size: int) -> Dict[int, int]:
    """Count token frequencies across calibration sequences for Zipf unembed ordering."""
    counts: Dict[int, int] = {}
    for seq in sequences:
        for tid in seq:
            it = int(tid)
            if 0 <= it < vocab_size:
                counts[it] = counts.get(it, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Basic Inkling 2 math primitives (NumPy f32/f64)
# ---------------------------------------------------------------------------


def _rms_np(x, eps: float = RMS_EPS_UNWEIGHTED):
    import numpy as np

    xf = x.astype(np.float64, copy=False)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv).astype(np.float32)


def _rms_w_np(x, w, eps: float):
    import numpy as np

    return (_rms_np(x, eps).astype(np.float64) * w.astype(np.float64)).astype(np.float32)


def _sigmoid_np(x):
    import numpy as np

    xf = np.clip(x.astype(np.float64, copy=False), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-xf))).astype(np.float32)


def _softcap_np(x, cap: float):
    import numpy as np

    return (np.tanh(x.astype(np.float64, copy=False) / cap) * cap).astype(np.float32)


def _softmax_np(x, axis: int = -1):
    import numpy as np

    xf = x.astype(np.float64, copy=False)
    m = np.max(xf, axis=axis, keepdims=True)
    e = np.exp(xf - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def _l2_clip_np(v, scale, thresh: float):
    import numpy as np

    u = v.astype(np.float64, copy=False)
    if scale is not None:
        u = u * scale.astype(np.float64, copy=False)
    norm = np.sqrt(np.sum(u * u, axis=-1, keepdims=True))
    fac = np.minimum(thresh / (norm + 1e-6), 1.0)
    return (u * fac).astype(np.float32)


def _depth_np(blocks: List[Any], partial, queries):
    """Depth attention over `blocks ++ [partial]` (`[T, D]`) for `queries` (`[Q, D]`)."""
    import numpy as np

    rows = np.stack(blocks + [partial], axis=1).astype(np.float64)
    q = queries.astype(np.float64)
    d = rows.shape[-1]
    scale = 1.0 / math.sqrt(float(d))
    scores = np.einsum("tbd,qd->tqb", rows, q) * scale
    w = _softmax_np(scores, axis=-1).astype(np.float64)
    out = np.einsum("tqb,tbd->tqd", w, rows)
    return out.astype(np.float32)


def _static_conv_np(x, w_ck):
    """Causal depthwise static conv over sequence `[T, C]` with weights `[C, K]` (oldest first)."""
    import numpy as np

    t_len, c_dim = x.shape
    k = w_ck.shape[1]
    padded = np.zeros((t_len + k - 1, c_dim), dtype=np.float64)
    padded[k - 1 :] = x.astype(np.float64)
    acc = np.zeros((t_len, c_dim), dtype=np.float64)
    w = w_ck.astype(np.float64)
    for j in range(k):
        acc += padded[j : j + t_len] * w[:, j][None, :]
    return ((acc + x.astype(np.float64)) / math.sqrt(float(k + 1))).astype(np.float32)


def _dynamic_conv_np(x, taps, sw_kc, heads: int):
    """Causal depthwise dynamic conv over `[T, C]`, `taps [T, H*K]`, `sw [K, C]`."""
    import numpy as np

    t_len, c_dim = x.shape
    k = sw_kc.shape[0]
    per = c_dim // heads
    padded = np.zeros((t_len + k - 1, c_dim), dtype=np.float64)
    padded[k - 1 :] = x.astype(np.float64)
    sw = sw_kc.astype(np.float64)
    tp = taps.astype(np.float64).reshape(t_len, heads, k)
    acc = np.zeros((t_len, c_dim), dtype=np.float64)
    for lag in range(k):
        dyn = np.repeat(tp[:, :, lag], per, axis=1)
        acc += (sw[lag][None, :] + dyn) * padded[k - 1 - lag : k - 1 - lag + t_len]
    return ((acc + x.astype(np.float64)) / math.sqrt(float(2 * k + 1))).astype(np.float32)


def _msg_gate_np(down, forget, gain, h, m):
    import numpy as np

    cat = np.concatenate([_rms_np(h), _rms_np(m)], axis=-1).astype(np.float64)
    d = cat @ down.astype(np.float64).T
    f = d @ forget.astype(np.float64).T
    g = d @ gain.astype(np.float64).T
    out = (1.0 - np.tanh(f)) * h.astype(np.float64) + np.tanh(g) * m.astype(np.float64)
    return out.astype(np.float32)


def _split_by_lens(arr, lens: Sequence[int]) -> List[Any]:
    out = []
    pos = 0
    for ln in lens:
        out.append(arr[pos : pos + ln])
        pos += ln
    return out


def _route_topk_np(sel, sig, topk: int, route_scale: float):
    """Vectorized router top-k matching `sorted(range(E), key=lambda e: (-sel[t, e], e))[:topk]`.

    Uses `np.argsort(-sel, axis=1, kind="stable")` so ties break strictly by ascending expert index,
    then sorts the `topk` selected expert IDs ascending per token.
    """
    import numpy as np

    order = np.argsort(-sel, axis=1, kind="stable")[:, :topk]
    top_ids = np.sort(order, axis=1).astype(np.int64)
    sel_sig = np.take_along_axis(sig, top_ids, axis=1)
    s_sum = np.sum(sel_sig, axis=1, keepdims=True)
    top_wts = (sel_sig / (s_sum + 1e-20)) * route_scale
    return top_ids, top_wts


def _group_routed_tokens_np(top_ids, top_wts) -> Dict[int, Tuple[Any, Any]]:
    """Group `(tok_idx, weight)` pairs by active expert ID in pure NumPy (ascending token order)."""
    import numpy as np

    total_t, topk = top_ids.shape
    flat_exp = top_ids.reshape(-1)
    flat_tok = np.repeat(np.arange(total_t, dtype=np.int64), topk)
    flat_wt = top_wts.reshape(-1)
    sort_idx = np.argsort(flat_exp, kind="stable")
    sorted_exp = flat_exp[sort_idx]
    sorted_tok = flat_tok[sort_idx]
    sorted_wt = flat_wt[sort_idx]
    uniq_exp, start_idx = np.unique(sorted_exp, return_index=True)
    if uniq_exp.size == 0:
        return {}
    end_idx = np.empty_like(start_idx)
    end_idx[:-1] = start_idx[1:]
    end_idx[-1] = sorted_exp.shape[0]
    return {
        int(e): (sorted_tok[s0:s1], sorted_wt[s0:s1])
        for e, s0, s1 in zip(uniq_exp.tolist(), start_idx.tolist(), end_idx.tolist())
    }


# ---------------------------------------------------------------------------
# Linear wrappers: HR-NAX fake-quant (exact F16 post-rms_hfull acts)
# ---------------------------------------------------------------------------


def _apply_hrnax_linear_np(
    x_raw,
    w_packed,
    scales_f16,
    su_inv_f16,
    bits: int,
    block_size: Optional[int],
    act_f16: bool = True,
):
    """Simulate exact `hrnax-v1` linear: `x' = F16(Q(x * su_inv))` then `x' @ dequant(W')^T`."""
    import numpy as np

    xf = x_raw.astype(np.float64)
    su = su_inv_f16.astype(np.float64)
    x_rot = full_row_rotate_np(xf * su[None, :])
    if act_f16:
        x_rot = x_rot.astype(np.float32).astype(np.float16).astype(np.float64)
    w_hat = dequant_hrnax_np(w_packed, scales_f16, bits=bits, block_size=block_size)
    return (x_rot @ w_hat.T).astype(np.float32)


def _apply_hrnax_pre_rotated_np(x_rot_f64, w_packed, scales_f16, bits: int, block_size: Optional[int]):
    import numpy as np

    w_hat = dequant_hrnax_np(w_packed, scales_f16, bits=bits, block_size=block_size)
    return (x_rot_f64 @ w_hat.T).astype(np.float32)


# ---------------------------------------------------------------------------
# Calibration stats & diagonal-rescaled PSD fallback
# ---------------------------------------------------------------------------


@dataclass
class LayerCalibStats:
    """Captured activation Hessians and routed-expert statistics for one text layer."""

    layer: int
    is_full: bool
    attn_h: Dict[str, Any] = field(default_factory=dict)  # group -> H [K, K] float64
    attn_sq: Dict[str, Any] = field(default_factory=dict)  # group -> sum(x^2) [K] float64
    attn_tokens: Dict[str, int] = field(default_factory=dict)
    wo_h: Any = None
    wo_sq: Any = None
    wo_tokens: int = 0
    gu_layer_h: Any = None  # [hidden, hidden] float64
    gu_layer_sq: Any = None  # [hidden] float64
    gu_layer_tokens: int = 0
    gu_expert_h: Optional[Any] = None  # [E, hidden, hidden] float32 (when within RAM budget)
    gu_expert_sq: Any = None  # [E, hidden] float64 (always tracked; 2.3 MB/layer on Mini)
    down_expert_h: Any = None  # [E, inter, inter] float32
    down_expert_sq: Any = None  # [E, inter] float64
    expert_hits: Any = None  # [E] int64


@dataclass
class CalibrationResult:
    """Full-model calibration Hessians + coverage summary across all layers + head."""

    layers: Dict[int, LayerCalibStats]
    unembed_h: Any  # [hidden, hidden] float64
    unembed_sq: Any  # [hidden] float64
    unembed_tokens: int
    coverage: Dict[str, Any]

    def effective_gu_hessian(
        self,
        layer: int,
        expert: int,
        min_expert_hits: int = 64,
        diag_clamp_min: float = 0.25,
        diag_clamp_max: float = 4.0,
    ):
        """Return effective `[hidden, hidden]` float64 symmetric PSD Hessian for `(layer, expert)` `gate_up`.

        - When full `[E, H, H]` `gu_expert_h` was captured, uses per-expert routed Hessian with
          linear shrinkage toward `h_layer` whenever `hits < min_expert_hits`.
        - Otherwise (full 26.4B Inkling 2 Mini RAM budget), rescales `h_layer` by expert `e`'s
          routed per-channel RMS ratio `s_e = clamp(sqrt(exp_var / layer_var), 0.25, 4.0)`
          (linearly shrunk toward `1.0` when `hits < min_expert_hits`):
          `H_eff = diag(s_e) @ H_layer @ diag(s_e)` — guaranteed symmetric PSD.
        """
        import numpy as np

        st = self.layers[layer]
        h_layer = st.gu_layer_h / float(max(st.gu_layer_tokens, 1))
        h_layer = 0.5 * (h_layer + h_layer.T)
        hits = int(st.expert_hits[expert])
        if hits <= 0:
            return h_layer

        if st.gu_expert_h is not None:
            h_exp = st.gu_expert_h[expert].astype(np.float64) / float(hits)
            h_exp = 0.5 * (h_exp + h_exp.T)
            if hits >= min_expert_hits:
                return h_exp
            w = float(hits) / float(min_expert_hits)
            return w * h_exp + (1.0 - w) * h_layer

        if st.gu_expert_sq is None:
            return h_layer

        layer_var = np.maximum(np.diag(h_layer), 1e-12)
        exp_var = np.maximum(st.gu_expert_sq[expert].astype(np.float64) / float(hits), 1e-12)
        raw_ratio = np.clip(np.sqrt(exp_var / layer_var), diag_clamp_min, diag_clamp_max)
        if hits < min_expert_hits:
            w = float(hits) / float(min_expert_hits)
            s_e = w * raw_ratio + (1.0 - w) * 1.0
        else:
            s_e = raw_ratio
        h_eff = h_layer * (s_e[:, None] * s_e[None, :])
        return 0.5 * (h_eff + h_eff.T)

    def effective_down_hessian(self, layer: int, expert: int, min_expert_hits: int = 64):
        """Return effective `[inter, inter]` float64 Hessian for `(layer, expert)` `down`."""
        import numpy as np

        st = self.layers[layer]
        hits = int(st.expert_hits[expert])
        cache = getattr(self, "_down_avg_cache", None)
        if cache is None:
            cache = {}
            self._down_avg_cache = cache
        h_avg = cache.get(layer)
        if h_avg is None:
            total_hits = int(np.sum(st.expert_hits))
            if total_hits > 0:
                if hasattr(st.down_expert_h, "detach"):
                    h_avg = st.down_expert_h.sum(dim=0, dtype=st.down_expert_h.dtype).double().cpu().numpy() / float(total_hits)
                else:
                    h_avg = np.sum(st.down_expert_h, axis=0, dtype=np.float64) / float(total_hits)
            else:
                inter = st.down_expert_h.shape[1]
                h_avg = np.eye(inter, dtype=np.float64)
            cache[layer] = h_avg
        if hits <= 0:
            return h_avg
        if hasattr(st.down_expert_h, "detach"):
            h_exp = st.down_expert_h[expert].double().cpu().numpy() / float(hits)
        else:
            h_exp = st.down_expert_h[expert].astype(np.float64) / float(hits)
        if hits >= min_expert_hits:
            return h_exp
        w = float(hits) / float(min_expert_hits)
        return w * h_exp + (1.0 - w) * h_avg

    def effective_gu_hessian_batch_torch(
        self,
        layer: int,
        e0: int,
        e1: int,
        min_expert_hits: int = 64,
        diag_clamp_min: float = 0.25,
        diag_clamp_max: float = 4.0,
        device: Any = "cuda",
    ):
        """Batched GPU/CPU `[B, H, H]` float64 `gate_up` Hessians matching `effective_gu_hessian` bit-closely."""
        import numpy as np
        import torch

        dev = torch.device(device)
        st = self.layers[layer]
        h_layer_np = st.gu_layer_h / float(max(st.gu_layer_tokens, 1))
        h_layer_t = torch.from_numpy(np.ascontiguousarray(h_layer_np, dtype=np.float64)).to(dev)
        h_layer_t = 0.5 * (h_layer_t + h_layer_t.T)
        b_cnt = e1 - e0

        hits_np = np.asarray(st.expert_hits[e0:e1], dtype=np.int64)
        hits_t = torch.from_numpy(hits_np).to(dev, dtype=torch.float64)
        pos_mask = hits_t > 0.0

        if st.gu_expert_h is not None:
            raw_c = st.gu_expert_h[e0:e1]
            h_exp = (
                raw_c.to(dev, dtype=torch.float64)
                if isinstance(raw_c, torch.Tensor)
                else torch.from_numpy(np.ascontiguousarray(raw_c)).to(dev, dtype=torch.float64)
            )
            safe_hits = torch.clamp(hits_t, min=1.0).view(b_cnt, 1, 1)
            h_exp = h_exp / safe_hits
            h_exp = 0.5 * (h_exp + h_exp.transpose(-2, -1))
            w = torch.clamp(hits_t / float(max(min_expert_hits, 1)), 0.0, 1.0).view(b_cnt, 1, 1)
            w = torch.where(pos_mask.view(b_cnt, 1, 1), w, torch.zeros_like(w))
            return w * h_exp + (1.0 - w) * h_layer_t.unsqueeze(0)

        if st.gu_expert_sq is None:
            return h_layer_t.unsqueeze(0).expand(b_cnt, -1, -1).contiguous()

        layer_var = torch.clamp(torch.diagonal(h_layer_t), min=1e-12)
        sq_c = st.gu_expert_sq[e0:e1]
        sq_t = (
            sq_c.to(dev, dtype=torch.float64)
            if isinstance(sq_c, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(sq_c, dtype=np.float64)).to(dev)
        )
        safe_hits = torch.clamp(hits_t, min=1.0).unsqueeze(1)
        exp_var = torch.clamp(sq_t / safe_hits, min=1e-12)
        raw_ratio = torch.clamp(torch.sqrt(exp_var / layer_var.unsqueeze(0)), diag_clamp_min, diag_clamp_max)
        w = torch.clamp(hits_t / float(max(min_expert_hits, 1)), 0.0, 1.0).unsqueeze(1)
        s_e = torch.where(pos_mask.unsqueeze(1), w * raw_ratio + (1.0 - w), torch.ones_like(raw_ratio))
        h_eff = h_layer_t.unsqueeze(0) * (s_e.unsqueeze(2) * s_e.unsqueeze(1))
        return 0.5 * (h_eff + h_eff.transpose(-2, -1))

    def effective_down_hessian_batch_torch(
        self,
        layer: int,
        e0: int,
        e1: int,
        min_expert_hits: int = 64,
        device: Any = "cuda",
    ):
        """Batched GPU/CPU `[B, I, I]` float64 `down` Hessians (computes layer average ONCE per layer)."""
        import numpy as np
        import torch

        dev = torch.device(device)
        st = self.layers[layer]
        b_cnt = e1 - e0
        inter = int(st.down_expert_h.shape[1])

        cache = getattr(self, "_down_avg_torch_cache", None)
        if cache is None:
            cache = {}
            self._down_avg_torch_cache = cache
        cache_key = (layer, str(dev))
        h_avg = cache.get(cache_key)
        if h_avg is None:
            total_hits = int(np.sum(st.expert_hits))
            if total_hits > 0:
                if isinstance(st.down_expert_h, torch.Tensor):
                    h_avg = st.down_expert_h.to(dev).sum(dim=0, dtype=torch.float64) / float(total_hits)
                else:
                    h_avg_np = np.sum(st.down_expert_h, axis=0, dtype=np.float64) / float(total_hits)
                    h_avg = torch.from_numpy(np.ascontiguousarray(h_avg_np, dtype=np.float64)).to(dev)
            else:
                h_avg = torch.eye(inter, device=dev, dtype=torch.float64)
            cache[cache_key] = h_avg

        hits_t = torch.from_numpy(np.asarray(st.expert_hits[e0:e1], dtype=np.int64)).to(dev, dtype=torch.float64)
        pos_mask = hits_t > 0.0
        raw_c = st.down_expert_h[e0:e1]
        h_exp = (
            raw_c.to(dev, dtype=torch.float64)
            if isinstance(raw_c, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(raw_c)).to(dev, dtype=torch.float64)
        )
        safe_hits = torch.clamp(hits_t, min=1.0).view(b_cnt, 1, 1)
        h_exp = h_exp / safe_hits
        w = torch.clamp(hits_t / float(max(min_expert_hits, 1)), 0.0, 1.0).view(b_cnt, 1, 1)
        w = torch.where(pos_mask.view(b_cnt, 1, 1), w, torch.zeros_like(w))
        return w * h_exp + (1.0 - w) * h_avg.unsqueeze(0)

    def attn_rms(self, layer: int, group: str):
        import numpy as np

        st = self.layers[layer]
        n = max(st.attn_tokens.get(group, 0), 1)
        return np.sqrt(np.maximum(st.attn_sq[group] / float(n), 1e-12))

    def wo_rms(self, layer: int):
        import numpy as np

        st = self.layers[layer]
        return np.sqrt(np.maximum(st.wo_sq / float(max(st.wo_tokens, 1)), 1e-12))

    def gu_rms(self, layer: int):
        import numpy as np

        st = self.layers[layer]
        return np.sqrt(np.maximum(st.gu_layer_sq / float(max(st.gu_layer_tokens, 1)), 1e-12))

    def down_expert_rms(self, layer: int, expert: int):
        import numpy as np

        st = self.layers[layer]
        hits = int(st.expert_hits[expert])
        sq_all = st.down_expert_sq.cpu().numpy() if hasattr(st.down_expert_sq, "detach") else st.down_expert_sq
        if hits <= 0:
            total = int(np.sum(st.expert_hits))
            if total <= 0:
                return np.ones(sq_all.shape[1], dtype=np.float64)
            return np.sqrt(np.maximum(np.sum(sq_all, axis=0) / float(total), 1e-12))
        return np.sqrt(np.maximum(sq_all[expert] / float(hits), 1e-12))

    def unembed_rms(self):
        import numpy as np

        return np.sqrt(np.maximum(self.unembed_sq / float(max(self.unembed_tokens, 1)), 1e-12))


# ---------------------------------------------------------------------------
# Inkling 2 Streaming Visit-by-Visit Forward Engine (Original & HR-NAX)
# ---------------------------------------------------------------------------


class Inkling2ForwardNP:
    """Streaming forward pass for Inkling 2 (both original native & `hrnax-v1` packs).

    Processes macro-batches of sequences visit-by-visit (48 visits per macro-batch), loading one
    layer's weights & expert chunks at a time. When `torch_device` is set (e.g. `"cuda"` on Colab
    or RTX 3090), dense GEMMs, native NVFP4/MXFP8 expert dequantization, HR-NAX dequantization,
    rotations, and Hessian accumulations run directly on the PyTorch device.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        act_f16: bool = True,
        torch_device: Optional[str] = None,
    ) -> None:
        self.dir = checkpoint_dir
        self.cfg = load_config(checkpoint_dir)
        self.tcfg = self.cfg["text_config"]
        self.qcfg = self.cfg.get("quantization_config") or {}
        self.is_hrnax = self.qcfg.get("quant_method") == "hrnax"
        self.block_size: Optional[int] = self.qcfg.get("block_size")
        if int(self.qcfg.get("format_version", 1)) == 4 and self.qcfg.get("expert_tiers") is not None:
            exp_tiers = [str(t) for t in self.qcfg["expert_tiers"]]
            self.t8_layers = {l for l, tier in enumerate(exp_tiers) if tier == "t8"}
            self.t8_down_layers = set(self.t8_layers)
        else:
            self.t8_layers = set(int(x) for x in self.qcfg.get("t8_expert_layers", []))
            self.t8_down_layers = set(int(x) for x in self.qcfg.get("t8_down_expert_layers", []))
        self.int8_embed = bool(self.qcfg.get("int8_embed", False))
        self.act_f16 = act_f16
        self.torch_device = torch_device
        self._torch = None
        self._dev = None
        if torch_device is not None:
            import torch

            self._torch = torch
            self._dev = torch.device(torch_device)
        self.store = SafetensorsStore(checkpoint_dir)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Inkling2ForwardNP":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _mat_t(self, x_2d, w_2d):
        """Compute `x_2d @ w_2d.T` in float64 on CPU or float32 on `self._dev`."""
        import numpy as np

        if self._torch is not None:
            torch = self._torch
            tx = torch.from_numpy(np.ascontiguousarray(x_2d, dtype=np.float32)).to(self._dev)
            tw = torch.from_numpy(np.ascontiguousarray(w_2d, dtype=np.float32)).to(self._dev)
            return (tx @ tw.T).cpu().numpy().astype(np.float32)
        return (x_2d.astype(np.float64) @ w_2d.astype(np.float64).T).astype(np.float32)

    def _xtx_and_sq(self, x_2d):
        """Compute `(X^T X [K, K] f64, sum(X^2) [K] f64)` on GPU when `torch_device` is set."""
        import numpy as np

        if self._torch is not None:
            torch = self._torch
            tx = torch.from_numpy(np.ascontiguousarray(x_2d, dtype=np.float32)).to(self._dev)
            h_t = (tx.T @ tx).to(torch.float64)
            sq_t = (tx * tx).sum(dim=0, dtype=torch.float64)
            return h_t.cpu().numpy(), sq_t.cpu().numpy()
        xf = x_2d.astype(np.float64)
        return xf.T @ xf, np.sum(xf * xf, axis=0)

    def _rotate_acts_hrnax(self, arr, su_f16):
        """Apply `x' = Q(x * su_inv)` (+ optional F16 round) on GPU or CPU."""
        import numpy as np

        if self._torch is not None:
            torch = self._torch
            tx = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(self._dev)
            tsu = torch.from_numpy(np.ascontiguousarray(su_f16, dtype=np.float16)).to(self._dev).to(torch.float32)
            xr = full_row_rotate_torch(tx * tsu.unsqueeze(0))
            if self.act_f16:
                xr = xr.to(torch.float16).to(torch.float32)
            return xr
        xr = full_row_rotate_np(arr.astype(np.float64) * su_f16.astype(np.float64)[None, :])
        if self.act_f16:
            xr = xr.astype(np.float32).astype(np.float16).astype(np.float64)
        return xr

    def _hrnax_pre_rotated_linear(self, x_rot, w_packed, scales_f16, bits: int):
        import numpy as np

        if self._torch is not None:
            torch = self._torch
            tw = torch.from_numpy(np.ascontiguousarray(w_packed)).to(self._dev)
            ts = torch.from_numpy(np.ascontiguousarray(scales_f16, dtype=np.float16)).to(self._dev)
            w_hat = dequant_hrnax_torch(tw, ts, bits=bits, block_size=self.block_size, dtype=torch.float32)
            return (x_rot @ w_hat.T).cpu().numpy().astype(np.float32)
        return _apply_hrnax_pre_rotated_np(x_rot, w_packed, scales_f16, bits=bits, block_size=self.block_size)

    def _hrnax_linear(self, x_raw, w_packed, scales_f16, su_inv_f16, bits: int):
        xr = self._rotate_acts_hrnax(x_raw, su_inv_f16)
        return self._hrnax_pre_rotated_linear(xr, w_packed, scales_f16, bits=bits)

    def _embed_rows(self, token_ids: Sequence[int]):
        import numpy as np

        ids = np.asarray(token_ids, dtype=np.int64)
        h = int(self.tcfg["hidden_size"])
        eps = float(self.tcfg["rms_norm_eps"])
        emb_norm = self.store.load_f32_np("model.llm.embed_norm.weight")
        if self.is_hrnax and self.int8_embed:
            w_q = self.store.load_raw_np("model.llm.embed.hrq_w")[ids]
            w_s = self.store.load_raw_np("model.llm.embed.hrq_s")[ids]
            raw = dequant_hrnax_np(w_q, w_s, bits=8, block_size=128).astype(np.float32)
        else:
            m = self.store.meta("model.llm.embed.weight")
            row_bytes = h * 2 if m.dtype in ("BF16", "F16") else h * 4
            rows = []
            for tid in ids.tolist():
                v = self.store.raw_slice("model.llm.embed.weight", int(tid) * row_bytes, row_bytes)
                if m.dtype == "BF16":
                    u16 = np.frombuffer(v, dtype="<u2")
                    rows.append((u16.astype(np.uint32) << np.uint32(16)).view(np.float32))
                elif m.dtype == "F16":
                    rows.append(np.frombuffer(v, dtype="<f2").astype(np.float32))
                else:
                    rows.append(np.frombuffer(v, dtype="<f4").copy())
            raw = np.stack(rows, axis=0)
        return _rms_w_np(raw, emb_norm, eps)

    def _attend_seq_np(
        self,
        qp,
        kc,
        vc,
        rp,
        gate,
        sink,
        q_scale,
        rel_scale,
        rel_proj,
        full: bool,
    ):
        """Per-sequence L2 clip, log-length scaling, causal relative-bias + sink softmax, and sigmoid gate."""
        import numpy as np

        tc = self.tcfg
        hq = int(tc["num_attention_heads"])
        hkv = int(tc["num_key_value_heads"])
        hd = int(tc["head_dim"])
        d_rel = int(tc["d_rel"])
        eps = float(tc["rms_norm_eps"])
        qk_clip = float(tc["qk_l2_clip_threshold"])
        rel_clip = float(tc["rel_l2_clip_threshold"])
        t_len = qp.shape[0]

        q_h = _l2_clip_np(qp.reshape(t_len, hq, hd), q_scale[None, :, :], qk_clip)
        k_h = _l2_clip_np(kc.reshape(t_len, hkv, hd), None, qk_clip)
        v_h = _rms_np(vc.reshape(t_len, hkv, hd), eps)
        r_h = _l2_clip_np(rp.reshape(t_len, hq, d_rel), rel_scale[None, :, :], rel_clip)

        if full:
            pos = np.arange(t_len, dtype=np.float64)
            tau = (
                1.0
                + float(tc["log_scaling_alpha"])
                * np.log(np.maximum((pos + 1.0) / float(tc["log_scaling_n_floor"]), 1.0))
            ).astype(np.float32)
            q_h = q_h * tau[:, None, None]
            r_h = r_h * tau[:, None, None]

        bias_tbl = np.einsum("thd,dr->thr", r_h.astype(np.float64), rel_proj.astype(np.float64))
        rlen = bias_tbl.shape[-1]
        group = hq // hkv
        window = None if full else int(tc["sliding_window_size"])
        inv_sqrt_hd = 1.0 / math.sqrt(float(hd))

        o_heads = np.zeros((t_len, hq, hd), dtype=np.float32)
        k_rep = np.repeat(k_h.astype(np.float64), group, axis=1)
        v_rep = np.repeat(v_h.astype(np.float64), group, axis=1)
        q_f64 = q_h.astype(np.float64)
        sink_f64 = sink.astype(np.float64)

        for t in range(t_len):
            j0 = 0 if window is None else max(0, t - window + 1)
            kj = k_rep[j0 : t + 1]
            vj = v_rep[j0 : t + 1]
            scores = np.einsum("hd,lhd->hl", q_f64[t], kj) * inv_sqrt_hd
            dists = np.arange(t - j0, -1, -1, dtype=np.int64)
            in_range = dists < rlen
            if np.any(in_range):
                scores[:, in_range] += bias_tbl[t][:, dists[in_range]]
            logits_aug = np.concatenate([scores, sink_f64[t][:, None]], axis=1)
            probs = _softmax_np(logits_aug, axis=1).astype(np.float64)[:, :-1]
            o_heads[t] = np.einsum("hl,lhd->hd", probs, vj).astype(np.float32)

        return (o_heads.reshape(t_len, hq * hd) * _sigmoid_np(gate)).astype(np.float32)

    def _attend_seq_torch(
        self,
        qp,
        kc,
        vc,
        rp,
        gate,
        sink,
        q_scale,
        rel_scale,
        rel_proj,
        full: bool,
    ):
        """Vectorized PyTorch GPU/CPU attention (no Python token loop), matching `_attend_seq_np`."""
        import numpy as np

        torch = self._torch
        dev = self._dev
        tc = self.tcfg
        hq = int(tc["num_attention_heads"])
        hkv = int(tc["num_key_value_heads"])
        hd = int(tc["head_dim"])
        d_rel = int(tc["d_rel"])
        eps = float(tc["rms_norm_eps"])
        qk_clip = float(tc["qk_l2_clip_threshold"])
        rel_clip = float(tc["rel_l2_clip_threshold"])
        t_len = qp.shape[0]
        group = hq // hkv
        window = int(tc["sliding_window_size"])
        inv_sqrt_hd = 1.0 / math.sqrt(float(hd))

        def _t(arr):
            return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)

        def _l2_clip_t(v, sc, thresh: float):
            u = v if sc is None else v * sc
            norm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
            return u * torch.clamp(thresh / (norm + 1e-6), max=1.0)

        q_h = _l2_clip_t(_t(qp).reshape(t_len, hq, hd), _t(q_scale).unsqueeze(0), qk_clip)
        k_h = _l2_clip_t(_t(kc).reshape(t_len, hkv, hd), None, qk_clip)
        v_raw = _t(vc).reshape(t_len, hkv, hd)
        v_h = v_raw * torch.rsqrt((v_raw * v_raw).mean(dim=-1, keepdim=True) + eps)
        r_h = _l2_clip_t(_t(rp).reshape(t_len, hq, d_rel), _t(rel_scale).unsqueeze(0), rel_clip)

        if full:
            pos = torch.arange(t_len, device=dev, dtype=torch.float32)
            tau = 1.0 + float(tc["log_scaling_alpha"]) * torch.log(
                torch.clamp((pos + 1.0) / float(tc["log_scaling_n_floor"]), min=1.0)
            )
            q_h = q_h * tau[:, None, None]
            r_h = r_h * tau[:, None, None]

        bias_tbl = torch.einsum("thd,dr->thr", r_h, _t(rel_proj))  # [T, Hq, rlen]
        rlen = int(bias_tbl.shape[-1])

        q_t = q_h.transpose(0, 1)  # [Hq, T, hd]
        k_rep = k_h.repeat_interleave(group, dim=1).transpose(0, 1)  # [Hq, T, hd]
        v_rep = v_h.repeat_interleave(group, dim=1).transpose(0, 1)  # [Hq, T, hd]

        scores = torch.matmul(q_t, k_rep.transpose(-2, -1)) * inv_sqrt_hd  # [Hq, T, T]
        idx = torch.arange(t_len, device=dev)
        dist = idx[:, None] - idx[None, :]  # [T, T], dist[t, j] = t - j
        causal_ok = dist >= 0
        if not full:
            causal_ok = causal_ok & (dist < window)
        in_rel = causal_ok & (dist < rlen)
        dist_clamped = dist.clamp(0, rlen - 1)

        bias_gather = torch.gather(
            bias_tbl.transpose(0, 1),  # [Hq, T, rlen]
            dim=2,
            index=dist_clamped.unsqueeze(0).expand(hq, t_len, t_len),
        )
        scores = scores + torch.where(in_rel.unsqueeze(0), bias_gather, torch.zeros_like(bias_gather))
        scores = scores.masked_fill(~causal_ok.unsqueeze(0), float("-inf"))

        sink_col = _t(sink).transpose(0, 1).unsqueeze(-1)  # [Hq, T, 1]
        logits_aug = torch.cat([scores, sink_col], dim=-1)  # [Hq, T, T + 1]
        probs = torch.softmax(logits_aug, dim=-1)[..., :-1]  # [Hq, T, T]
        o_heads = torch.matmul(probs, v_rep).transpose(0, 1)  # [T, Hq, hd]
        gated = o_heads.reshape(t_len, hq * hd) * torch.sigmoid(_t(gate))
        return gated.cpu().numpy().astype(np.float32)

    def _run_layer_visit_batch(
        self,
        l: int,
        seq_xs: List[Any],
        blocks_list: List[List[Any]],
        messages_list: Optional[List[Any]],
        calib_stats: Optional[LayerCalibStats] = None,
        expert_hook: Optional[Callable[[int, Any, Any, Any], None]] = None,
        expert_chunk_cb: Optional[Callable[[int, int, int, List[int], Dict[int, Any], Dict[int, Any]], None]] = None,
        chunk_experts: int = 32,
    ) -> Tuple[List[Any], List[List[Any]]]:
        """Run one layer visit across all `B` sequences in a macro-batch, loading layer `l` ONCE."""
        import numpy as np

        tc = self.tcfg
        h = int(tc["hidden_size"])
        hkv = int(tc["num_key_value_heads"])
        eps = float(tc["rms_norm_eps"])
        full = is_full_layer(tc, l)
        sliding = not full
        looped = is_looped_layer(tc, l)
        n_seqs = len(seq_xs)
        lens = [int(x.shape[0]) for x in seq_xs]
        total_t = sum(lens)
        p = f"model.llm.layers.{l}"
        a = f"{p}.attn"

        # 1. Pre-attention depth read, optional message gates, and norms (per sequence, weights loaded once).
        aq_2d = None
        if l > 0:
            aq = self.store.load_f32_np(f"model.llm.attn_res.attn_queries.{l - 1}")
            aq_2d = aq[None, :] if aq.ndim == 1 else aq

        ctrl_qkv = None
        if messages_list is not None and looped:
            ctrl_qkv = []
            for cname in ("attn", "k", "v"):
                cp = f"{p}.controllers.{cname}"
                ctrl_qkv.append(
                    (
                        self.store.load_f32_np(f"{cp}.down_weight"),
                        self.store.load_f32_np(f"{cp}.forget_weight"),
                        self.store.load_f32_np(f"{cp}.gain_weight"),
                    )
                )

        if sliding:
            attn_nw = self.store.load_f32_np(f"{p}.attn_norm.weight")
        else:
            q_nw = self.store.load_f32_np(f"{p}.q_input_norm.weight")
            k_nw = self.store.load_f32_np(f"{p}.k_input_norm.weight")
            v_nw = self.store.load_f32_np(f"{p}.v_input_norm.weight")

        normed_list: List[Any] = []
        q_n_list: List[Any] = []
        k_n_list: List[Any] = []
        v_n_list: List[Any] = []

        for b in range(n_seqs):
            x_seq = seq_xs[b]
            normed = _rms_np(x_seq, RMS_EPS_UNWEIGHTED)
            normed_list.append(normed)
            if l == 0:
                qkv = [x_seq.copy(), x_seq.copy(), x_seq.copy()]
            else:
                ain = _depth_np(blocks_list[b], normed, aq_2d)
                if sliding:
                    qkv = [ain[:, 0, :].copy(), ain[:, 0, :].copy(), ain[:, 0, :].copy()]
                else:
                    qkv = [ain[:, 0, :].copy(), ain[:, 1, :].copy(), ain[:, 2, :].copy()]

            if ctrl_qkv is not None:
                msg_b = messages_list[b]
                for idx, (dw, fw, gw) in enumerate(ctrl_qkv):
                    qkv[idx] = _msg_gate_np(dw, fw, gw, qkv[idx], msg_b[:, idx, :])

            if sliding:
                q_n_list.append(_rms_w_np(qkv[0], attn_nw, eps))
                k_n_list.append(_rms_w_np(qkv[1], attn_nw, eps))
                v_n_list.append(_rms_w_np(qkv[2], attn_nw, eps))
            else:
                q_n_list.append(_rms_w_np(qkv[0], q_nw, eps))
                k_n_list.append(_rms_w_np(qkv[1], k_nw, eps))
                v_n_list.append(_rms_w_np(qkv[2], v_nw, eps))

        q_n_all = np.concatenate(q_n_list, axis=0)
        k_n_all = np.concatenate(k_n_list, axis=0)
        v_n_all = np.concatenate(v_n_list, axis=0)

        # 2. Accumulate attention input Hessians once for the entire macro-batch.
        if calib_stats is not None:
            if sliding:
                for arr in (q_n_all, k_n_all, v_n_all) if messages_list is not None else (q_n_all,):
                    h_add, sq_add = self._xtx_and_sq(arr)
                    calib_stats.attn_h["in"] += h_add
                    calib_stats.attn_sq["in"] += sq_add
                    calib_stats.attn_tokens["in"] += arr.shape[0]
            else:
                for grp, arr in (("q_in", q_n_all), ("k_in", k_n_all), ("v_in", v_n_all)):
                    h_add, sq_add = self._xtx_and_sq(arr)
                    calib_stats.attn_h[grp] += h_add
                    calib_stats.attn_sq[grp] += sq_add
                    calib_stats.attn_tokens[grp] += arr.shape[0]

        # 3. Attention projections: ONE batched GEMM per projection across `[total_T, H]`.
        if self.is_hrnax:
            if sliding:
                su_in = self.store.load_raw_np(f"{a}.in.hrq_su")
                su_q, su_k, su_v = su_in, su_in, su_in
            else:
                su_q = self.store.load_raw_np(f"{a}.q_in.hrq_su")
                su_k = self.store.load_raw_np(f"{a}.k_in.hrq_su")
                su_v = self.store.load_raw_np(f"{a}.v_in.hrq_su")

            q_rot = self._rotate_acts_hrnax(q_n_all, su_q)
            k_rot = q_rot if (sliding and messages_list is None) else self._rotate_acts_hrnax(k_n_all, su_k)
            v_rot = q_rot if (sliding and messages_list is None) else self._rotate_acts_hrnax(v_n_all, su_v)

            qp_all = self._hrnax_pre_rotated_linear(
                q_rot, self.store.load_raw_np(f"{a}.wq_du.hrq_w"), self.store.load_raw_np(f"{a}.wq_du.hrq_s"), 8
            )
            kp_all = self._hrnax_pre_rotated_linear(
                k_rot, self.store.load_raw_np(f"{a}.wk_dv.hrq_w"), self.store.load_raw_np(f"{a}.wk_dv.hrq_s"), 8
            )
            vp_all = self._hrnax_pre_rotated_linear(
                v_rot, self.store.load_raw_np(f"{a}.wv_dv.hrq_w"), self.store.load_raw_np(f"{a}.wv_dv.hrq_s"), 8
            )
            rp_all = self._hrnax_pre_rotated_linear(
                q_rot, self.store.load_raw_np(f"{a}.wr_du.hrq_w"), self.store.load_raw_np(f"{a}.wr_du.hrq_s"), 8
            )
            gate_all = self._hrnax_pre_rotated_linear(
                q_rot,
                self.store.load_raw_np(f"{a}.gate_attn.hrq_w"),
                self.store.load_raw_np(f"{a}.gate_attn.hrq_s"),
                8,
            )
        else:
            qp_all = self._mat_t(q_n_all, self.store.load_f32_np(f"{a}.wq_du.weight"))
            kp_all = self._mat_t(k_n_all, self.store.load_f32_np(f"{a}.wk_dv.weight"))
            vp_all = self._mat_t(v_n_all, self.store.load_f32_np(f"{a}.wv_dv.weight"))
            rp_all = self._mat_t(q_n_all, self.store.load_f32_np(f"{a}.wr_du.weight"))
            gate_all = self._mat_t(q_n_all, self.store.load_f32_np(f"{a}.gate_attn.weight"))

        sink_all = self._mat_t(q_n_all, self.store.load_f32_np(f"{a}.attn_sink_proj.weight"))

        # 4. Per-sequence causal K/V conv + causal attention (weights loaded ONCE).
        if sliding:
            kw_sconv = self.store.load_f32_np(f"{a}.k_sconv.weight")[:, 0, :]
            vw_sconv = self.store.load_f32_np(f"{a}.v_sconv.weight")[:, 0, :]
            ktaps_list = None
            vtaps_list = None
        else:
            ksw = self.store.load_f32_np(f"{a}.k_sconv.static_w")
            vsw = self.store.load_f32_np(f"{a}.v_sconv.static_w")
            ktaps_all = self._mat_t(k_n_all, self.store.load_f32_np(f"{a}.k_sconv.weight_proj"))
            vtaps_all = self._mat_t(v_n_all, self.store.load_f32_np(f"{a}.v_sconv.weight_proj"))
            ktaps_list = _split_by_lens(ktaps_all, lens)
            vtaps_list = _split_by_lens(vtaps_all, lens)

        q_scale = self.store.load_f32_np(f"{a}.q_l2_clip.scale")
        rel_scale = self.store.load_f32_np(f"{a}.rel_l2_clip.scale")
        rel_proj = self.store.load_f32_np(f"{a}.rel_logits_proj.proj")

        qp_list = _split_by_lens(qp_all, lens)
        kp_list = _split_by_lens(kp_all, lens)
        vp_list = _split_by_lens(vp_all, lens)
        rp_list = _split_by_lens(rp_all, lens)
        gate_list = _split_by_lens(gate_all, lens)
        sink_list = _split_by_lens(sink_all, lens)

        gated_list: List[Any] = []
        attend_fn = self._attend_seq_torch if self._torch is not None else self._attend_seq_np
        for b in range(n_seqs):
            if sliding:
                kc_b = _static_conv_np(kp_list[b], kw_sconv)
                vc_b = _static_conv_np(vp_list[b], vw_sconv)
            else:
                kc_b = _dynamic_conv_np(kp_list[b], ktaps_list[b], ksw, hkv)
                vc_b = _dynamic_conv_np(vp_list[b], vtaps_list[b], vsw, hkv)
            gated_list.append(
                attend_fn(
                    qp_list[b],
                    kc_b,
                    vc_b,
                    rp_list[b],
                    gate_list[b],
                    sink_list[b],
                    q_scale,
                    rel_scale,
                    rel_proj,
                    full=full,
                )
            )

        gated_all = np.concatenate(gated_list, axis=0)
        if calib_stats is not None:
            h_add, sq_add = self._xtx_and_sq(gated_all)
            calib_stats.wo_h += h_add
            calib_stats.wo_sq += sq_add
            calib_stats.wo_tokens += gated_all.shape[0]

        if self.is_hrnax:
            a_out_all = self._hrnax_linear(
                gated_all,
                self.store.load_raw_np(f"{a}.wo_ud.hrq_w"),
                self.store.load_raw_np(f"{a}.wo_ud.hrq_s"),
                self.store.load_raw_np(f"{a}.wo_ud.hrq_su"),
                bits=8,
            )
        else:
            a_out_all = self._mat_t(gated_all, self.store.load_f32_np(f"{a}.wo_ud.weight"))

        # 5. Post-attention conv, residual boundary, MLP depth read + norm (weights loaded once).
        attn_sconv_w = self.store.load_f32_np(f"{p}.attn_sconv.weight")[:, 0, :]
        mq = self.store.load_f32_np(f"model.llm.attn_res.mlp_queries.{l}")[None, :]
        mlp_nw = self.store.load_f32_np(f"{p}.mlp_norm.weight")
        ctrl_mlp = None
        if messages_list is not None and looped:
            cp = f"{p}.controllers.mlp"
            ctrl_mlp = (
                self.store.load_f32_np(f"{cp}.down_weight"),
                self.store.load_f32_np(f"{cp}.forget_weight"),
                self.store.load_f32_np(f"{cp}.gain_weight"),
            )

        block_stride = int(tc["n_layers_per_attn_res_block"])
        boundary = (l % block_stride) == 0
        a_out_list = _split_by_lens(a_out_all, lens)

        new_blocks_list: List[List[Any]] = []
        r_stream_list: List[Any] = []
        hn_list: List[Any] = []

        for b in range(n_seqs):
            a_conv = _static_conv_np(a_out_list[b], attn_sconv_w)
            blks = blocks_list[b] + [normed_list[b]] if boundary else blocks_list[b]
            new_blocks_list.append(blks)
            r_stream = a_conv if boundary else (seq_xs[b] + a_conv).astype(np.float32)
            r_stream_list.append(r_stream)
            nr = _rms_np(r_stream, RMS_EPS_UNWEIGHTED)
            h_mlp = _depth_np(blks, nr, mq)[:, 0, :]
            if ctrl_mlp is not None:
                h_mlp = _msg_gate_np(ctrl_mlp[0], ctrl_mlp[1], ctrl_mlp[2], h_mlp, messages_list[b][:, 3, :])
            hn_list.append(_rms_w_np(h_mlp, mlp_nw, eps))

        hn_all = np.concatenate(hn_list, axis=0)
        if calib_stats is not None:
            h_add, sq_add = self._xtx_and_sq(hn_all)
            calib_stats.gu_layer_h += h_add
            calib_stats.gu_layer_sq += sq_add
            calib_stats.gu_layer_tokens += hn_all.shape[0]

        # 6. Router over all `[total_T, H]` tokens at once.
        r_w = self.store.load_f32_np(f"{p}.mlp.gate.weight")
        r_b = self.store.load_f32_np(f"{p}.mlp.gate.bias").astype(np.float64)
        scores_raw = self._mat_t(hn_all, r_w).astype(np.float64)
        sig = _sigmoid_np(scores_raw).astype(np.float64)
        topk = int(tc["num_experts_per_tok"])
        n_exp = int(tc["n_routed_experts"])
        inter = int(tc["intermediate_size"])
        route_scale = float(tc["route_scale"])
        gate_cap = float(tc["mlp_gate_softcap"])
        up_cap = float(tc["mlp_up_softcap"])

        sel = sig + r_b[None, :]
        top_ids, top_wts = _route_topk_np(sel, sig, topk=topk, route_scale=route_scale)

        if expert_hook is not None:
            expert_hook(l, hn_all, top_ids, top_wts)

        # Group ALL tokens across the macro-batch by active expert (vectorized NumPy, ascending tok order).
        per_exp = _group_routed_tokens_np(top_ids, top_wts)

        # 7. Routed experts: each chunk `[e0:e1)` loaded & dequantized ONCE for the entire macro-batch!
        ep = f"{p}.mlp.experts"
        if self.is_hrnax:
            gu_bits = 8 if l in self.t8_layers else 4
            dn_bits = 8 if (l in self.t8_layers or l in self.t8_down_layers) else 4
            gu_su = self.store.load_raw_np(f"{ep}.gate_up.hrq_su")
            hn_rot_all = self._rotate_acts_hrnax(hn_all, gu_su)

            if self._torch is not None:
                torch = self._torch
                dev = self._dev
                moe_gpu = torch.zeros((total_t, h), dtype=torch.float32, device=dev)
                for e0 in range(0, n_exp, chunk_experts):
                    e1 = min(e0 + chunk_experts, n_exp)
                    active_in_chunk = [e for e in range(e0, e1) if e in per_exp]
                    if not active_in_chunk:
                        continue
                    gu_w_c = self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_w", e0, e1)
                    gu_s_c = self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_s", e0, e1)
                    dn_w_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_w", e0, e1)
                    dn_s_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_s", e0, e1)
                    dn_su_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_su", e0, e1)
                    gu_wh_c = dequant_hrnax_torch(
                        torch.from_numpy(gu_w_c).to(dev),
                        torch.from_numpy(gu_s_c).to(dev),
                        bits=gu_bits,
                        block_size=self.block_size,
                        dtype=torch.float32,
                    )
                    dn_wh_c = dequant_hrnax_torch(
                        torch.from_numpy(dn_w_c).to(dev),
                        torch.from_numpy(dn_s_c).to(dev),
                        bits=dn_bits,
                        block_size=self.block_size,
                        dtype=torch.float32,
                    )
                    dn_su_t = torch.from_numpy(dn_su_c).to(dev).to(torch.float32)
                    for e in active_in_chunk:
                        tok_idx, wts_np = per_exp[e]
                        idx_t = torch.from_numpy(tok_idx).to(dev)
                        wts_t = torch.from_numpy(wts_np.astype(np.float32)).to(dev)
                        x_e_rot = hn_rot_all[idx_t]
                        gu_out = x_e_rot @ gu_wh_c[e - e0].T
                        g_e = gu_out[:, 0::2]
                        u_e = gu_out[:, 1::2]
                        mid_e = (
                            torch.tanh(g_e / gate_cap)
                            * gate_cap
                            * torch.sigmoid(g_e)
                            * torch.tanh(u_e / up_cap)
                            * up_cap
                        )
                        mid_rot = full_row_rotate_torch(mid_e * dn_su_t[e - e0].unsqueeze(0))
                        if self.act_f16:
                            mid_rot = mid_rot.to(torch.float16).to(torch.float32)
                        dn_t = mid_rot @ dn_wh_c[e - e0].T
                        moe_gpu.index_add_(0, idx_t, dn_t * wts_t.unsqueeze(1))
                moe_out = moe_gpu.cpu().numpy()
            else:
                moe_out = np.zeros((total_t, h), dtype=np.float64)
                for e0 in range(0, n_exp, chunk_experts):
                    e1 = min(e0 + chunk_experts, n_exp)
                    active_in_chunk = [e for e in range(e0, e1) if e in per_exp]
                    if not active_in_chunk:
                        continue
                    gu_w_c = self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_w", e0, e1)
                    gu_s_c = self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_s", e0, e1)
                    dn_w_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_w", e0, e1)
                    dn_s_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_s", e0, e1)
                    dn_su_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_su", e0, e1)
                    for e in active_in_chunk:
                        tok_idx, wts_np = per_exp[e]
                        x_e_rot = hn_rot_all[tok_idx]
                        gu_out = _apply_hrnax_pre_rotated_np(
                            x_e_rot, gu_w_c[e - e0], gu_s_c[e - e0], bits=gu_bits, block_size=self.block_size
                        )
                        g_e = gu_out[:, 0::2]
                        u_e = gu_out[:, 1::2]
                        mid_e = (
                            _softcap_np(g_e, gate_cap) * _sigmoid_np(g_e) * _softcap_np(u_e, up_cap)
                        ).astype(np.float32)
                        dn_out = _apply_hrnax_linear_np(
                            mid_e,
                            dn_w_c[e - e0],
                            dn_s_c[e - e0],
                            dn_su_c[e - e0],
                            bits=dn_bits,
                            block_size=self.block_size,
                            act_f16=self.act_f16,
                        )
                        np.add.at(moe_out, tok_idx, wts_np[:, None] * dn_out.astype(np.float64))
        else:
            # Original native checkpoint: dequantize each chunk ONCE per macro-batch!
            if self._torch is not None:
                torch = self._torch
                dev = self._dev
                hn_gpu = torch.from_numpy(np.ascontiguousarray(hn_all, dtype=np.float32)).to(dev)
                moe_gpu = torch.zeros((total_t, h), dtype=torch.float32, device=dev)
                for e0 in range(0, n_exp, chunk_experts):
                    e1 = min(e0 + chunk_experts, n_exp)
                    active_in_chunk = [e for e in range(e0, e1) if e in per_exp]
                    if not active_in_chunk:
                        continue
                    w13_c = dequantize_native_expert_chunk_torch(
                        self.store, l, "w13", e0, e1, h, inter, device=self.torch_device
                    )
                    w2_c = dequantize_native_expert_chunk_torch(
                        self.store, l, "w2", e0, e1, h, inter, device=self.torch_device
                    )
                    cb_x: Dict[int, Any] = {}
                    cb_y: Dict[int, Any] = {}
                    for e in active_in_chunk:
                        tok_idx, wts_np = per_exp[e]
                        idx_t = torch.from_numpy(tok_idx).to(dev)
                        wts_t = torch.from_numpy(wts_np.astype(np.float32)).to(dev)
                        x_e = hn_gpu[idx_t]
                        if calib_stats is not None:
                            calib_stats.expert_hits[e] += x_e.shape[0]
                            calib_stats.gu_expert_sq[e] += (
                                (x_e * x_e).sum(dim=0, dtype=torch.float64).cpu().numpy()
                            )
                            if calib_stats.gu_expert_h is not None:
                                calib_stats.gu_expert_h[e] += (x_e.T @ x_e).cpu().numpy()
                        gu_out = x_e @ w13_c[e - e0].T
                        g_e = gu_out[:, 0::2]
                        u_e = gu_out[:, 1::2]
                        mid_e = (
                            torch.tanh(g_e / gate_cap)
                            * gate_cap
                            * torch.sigmoid(g_e)
                            * torch.tanh(u_e / up_cap)
                            * up_cap
                        )
                        if calib_stats is not None:
                            calib_stats.down_expert_h[e] += (mid_e.T @ mid_e).cpu().numpy()
                            calib_stats.down_expert_sq[e] += (
                                (mid_e * mid_e).sum(dim=0, dtype=torch.float64).cpu().numpy()
                            )
                        dn_t = mid_e @ w2_c[e - e0].T
                        if expert_chunk_cb is not None:
                            cb_x[e] = x_e
                            cb_y[e] = dn_t
                        moe_gpu.index_add_(0, idx_t, dn_t * wts_t.unsqueeze(1))
                    if expert_chunk_cb is not None:
                        expert_chunk_cb(l, e0, e1, active_in_chunk, cb_x, cb_y)
                moe_out = moe_gpu.cpu().numpy()
            else:
                moe_out = np.zeros((total_t, h), dtype=np.float64)
                for e0 in range(0, n_exp, chunk_experts):
                    e1 = min(e0 + chunk_experts, n_exp)
                    active_in_chunk = [e for e in range(e0, e1) if e in per_exp]
                    if not active_in_chunk:
                        continue
                    w13_c = dequantize_native_expert_chunk_np(self.store, l, "w13", e0, e1, h, inter)
                    w2_c = dequantize_native_expert_chunk_np(self.store, l, "w2", e0, e1, h, inter)
                    cb_x = {}
                    cb_y = {}
                    for e in active_in_chunk:
                        tok_idx, wts_np = per_exp[e]
                        x_e = hn_all[tok_idx].astype(np.float64)
                        if calib_stats is not None:
                            calib_stats.expert_hits[e] += x_e.shape[0]
                            calib_stats.gu_expert_sq[e] += np.sum(x_e * x_e, axis=0)
                            if calib_stats.gu_expert_h is not None:
                                calib_stats.gu_expert_h[e] += (x_e.T @ x_e).astype(np.float32)
                        gu_out = (x_e @ w13_c[e - e0].astype(np.float64).T).astype(np.float32)
                        g_e = gu_out[:, 0::2]
                        u_e = gu_out[:, 1::2]
                        mid_e = (
                            _softcap_np(g_e, gate_cap) * _sigmoid_np(g_e) * _softcap_np(u_e, up_cap)
                        ).astype(np.float64)
                        if calib_stats is not None:
                            calib_stats.down_expert_h[e] += (mid_e.T @ mid_e).astype(np.float32)
                            calib_stats.down_expert_sq[e] += np.sum(mid_e * mid_e, axis=0)
                        dn_out = mid_e @ w2_c[e - e0].astype(np.float64).T
                        if expert_chunk_cb is not None:
                            cb_x[e] = x_e
                            cb_y[e] = dn_out
                        np.add.at(moe_out, tok_idx, wts_np[:, None] * dn_out)
                    if expert_chunk_cb is not None:
                        expert_chunk_cb(l, e0, e1, active_in_chunk, cb_x, cb_y)

        # 8. Post-MLP conv and residual add per sequence (weight loaded once).
        mlp_sconv_w = self.store.load_f32_np(f"{p}.mlp_sconv.weight")[:, 0, :]
        moe_list = _split_by_lens(moe_out.astype(np.float32), lens)
        out_xs: List[Any] = []
        for b in range(n_seqs):
            m_conv = _static_conv_np(moe_list[b], mlp_sconv_w)
            out_xs.append((r_stream_list[b] + m_conv).astype(np.float32))
        return out_xs, new_blocks_list

    def prepare_unembed(self) -> Dict[str, Any]:
        """Load and dequantize `unembed` (sliced to `unpadded_vocab_size`) ONCE for streamed logit projection."""
        import numpy as np

        unpadded = int(self.tcfg["unpadded_vocab_size"])
        cap = float(self.tcfg["final_logit_softcapping"])
        if self._torch is not None:
            torch = self._torch
            dev = self._dev
            if self.is_hrnax:
                u_w = self.store.load_raw_slice_axis0_np("model.llm.unembed.hrq_w", 0, unpadded)
                u_s = self.store.load_raw_slice_axis0_np("model.llm.unembed.hrq_s", 0, unpadded)
                u_su = self.store.load_raw_np("model.llm.unembed.hrq_su")
                w_hat = dequant_hrnax_torch(
                    torch.from_numpy(u_w).to(dev),
                    torch.from_numpy(u_s).to(dev),
                    bits=8,
                    block_size=self.block_size,
                    dtype=torch.float32,
                )
                su_t = (
                    torch.from_numpy(np.ascontiguousarray(u_su, dtype=np.float16))
                    .to(dev)
                    .to(torch.float32)
                )
                return {"mode": "torch_hrnax", "w_hat": w_hat, "su_t": su_t, "cap": cap}
            u_w = self.store.load_f32_np("model.llm.unembed.weight")[:unpadded]
            w_t = torch.from_numpy(np.ascontiguousarray(u_w, dtype=np.float32)).to(dev)
            return {"mode": "torch_native", "w_t": w_t, "cap": cap}

        if self.is_hrnax:
            u_w = self.store.load_raw_slice_axis0_np("model.llm.unembed.hrq_w", 0, unpadded)
            u_s = self.store.load_raw_slice_axis0_np("model.llm.unembed.hrq_s", 0, unpadded)
            u_su = self.store.load_raw_np("model.llm.unembed.hrq_su").astype(np.float64)
            w_hat = dequant_hrnax_np(u_w, u_s, bits=8, block_size=self.block_size)
            return {"mode": "np_hrnax", "w_hat": w_hat, "su_f64": u_su, "cap": cap}
        w_f64 = self.store.load_f32_np("model.llm.unembed.weight")[:unpadded].astype(np.float64)
        return {"mode": "np_native", "w_f64": w_f64, "cap": cap}

    def project_unembed_logits_torch(self, hidden_2d, unembed_ctx: Dict[str, Any]):
        """Project `[T, H]` float32 hidden states to softcapped `[T, unpadded_vocab]` float32 GPU tensor."""
        import numpy as np

        torch = self._torch
        tx = torch.from_numpy(np.ascontiguousarray(hidden_2d, dtype=np.float32)).to(self._dev)
        if unembed_ctx["mode"] == "torch_hrnax":
            xr = full_row_rotate_torch(tx * unembed_ctx["su_t"].unsqueeze(0))
            if self.act_f16:
                xr = xr.to(torch.float16).to(torch.float32)
            raw = xr @ unembed_ctx["w_hat"].T
        else:
            raw = tx @ unembed_ctx["w_t"].T
        cap = unembed_ctx["cap"]
        return torch.tanh(raw / cap) * cap

    def project_unembed_logits_np(self, hidden_2d, unembed_ctx: Dict[str, Any]):
        """Project `[T, H]` float32 hidden states to softcapped `[T, unpadded_vocab]` float32 NumPy array."""
        import numpy as np

        if unembed_ctx["mode"] == "np_hrnax":
            xr = full_row_rotate_np(hidden_2d.astype(np.float64) * unembed_ctx["su_f64"][None, :])
            if self.act_f16:
                xr = xr.astype(np.float32).astype(np.float16).astype(np.float64)
            raw = (xr @ unembed_ctx["w_hat"].T).astype(np.float32)
        else:
            raw = (hidden_2d.astype(np.float64) @ unembed_ctx["w_f64"].T).astype(np.float32)
        return _softcap_np(raw, unembed_ctx["cap"])

    def forward_logits_batch(
        self,
        sequences: Sequence[Sequence[int]],
        calib_layers: Optional[Dict[int, LayerCalibStats]] = None,
        unembed_acc: Optional[Dict[str, Any]] = None,
        expert_hook: Optional[Callable[[int, Any, Any, Any], None]] = None,
        expert_chunk_cb: Optional[Callable[[int, int, int, List[int], Dict[int, Any], Dict[int, Any]], None]] = None,
        chunk_experts: int = 32,
        compute_logits: bool = True,
        return_unembed_hidden: bool = False,
    ) -> List[Any]:
        """Run full 48-visit Inkling 2 forward over a macro-batch of variable-length sequences.

        Loops visit-by-visit (48 visits total per macro-batch):
          - When `return_unembed_hidden=True`: returns per-sequence post-final-norm hidden states
            `[normed_0, ..., normed_{B-1}]` (`[T_i, H]` f32) without materializing `[B*T, V]` logits.
          - When `compute_logits=False`: stops right after `unembed_acc` accumulation and returns `[]`
            (zero `unembed.weight` load and zero logit allocation — ideal for calibration & per-expert eval).
          - When `compute_logits=True`: loads `unembed` ONCE and computes softcapped `[T_i, unpadded_vocab]`
            logits one sequence at a time so peak logit RAM is `[T_i, V]` instead of `[B*T, V]`.
        """
        import numpy as np

        if not sequences:
            return []
        tc = self.tcfg
        lc = tc["loop_config"]
        core_start = int(lc["core_start"])
        core_end = int(lc["core_end"])
        n_core = core_end - core_start
        eps = float(tc["rms_norm_eps"])
        n_seqs = len(sequences)

        q_cross = self.store.load_f32_np("model.llm.middle_cycle_cross_pass_queries")
        kv_cross = self.store.load_f32_np("model.llm.middle_cycle_cross_pass_kv_queries")
        msg_queries = [
            np.stack([q_cross[2 * i], kv_cross[2 * i], kv_cross[2 * i + 1], q_cross[2 * i + 1]], axis=0)
            for i in range(n_core)
        ]

        seq_xs = [self._embed_rows(seq) for seq in sequences]
        blocks_list: List[List[Any]] = [[] for _ in range(n_seqs)]
        prelude_xs: Optional[List[Any]] = None
        prelude_blocks_list: List[List[Any]] = []
        bank_blocks_list: List[List[Any]] = []
        bank_partials: List[Any] = []

        for _v_idx, layer, pass_idx in visit_schedule(tc):
            if pass_idx == 0 and layer == core_start:
                prelude_xs = [x.copy() for x in seq_xs]
                prelude_blocks_list = [[blk.copy() for blk in blks] for blks in blocks_list]
            if pass_idx is not None and pass_idx > 0 and layer == core_start:
                bank_blocks_list = [
                    [blk.copy() for blk in blocks_list[b][len(prelude_blocks_list[b]) + 1 :]]
                    for b in range(n_seqs)
                ]
                bank_partials = [_rms_np(seq_xs[b], RMS_EPS_UNWEIGHTED) for b in range(n_seqs)]
                seq_xs = [x.copy() for x in prelude_xs]
                blocks_list = [[blk.copy() for blk in blks] for blks in prelude_blocks_list]

            messages_list = None
            if pass_idx is not None and pass_idx > 0:
                mq = msg_queries[layer - core_start]
                messages_list = [
                    _depth_np(bank_blocks_list[b], bank_partials[b], mq) for b in range(n_seqs)
                ]

            st = calib_layers[layer] if calib_layers is not None else None
            seq_xs, blocks_list = self._run_layer_visit_batch(
                layer,
                seq_xs,
                blocks_list,
                messages_list,
                calib_stats=st,
                expert_hook=expert_hook,
                expert_chunk_cb=expert_chunk_cb,
                chunk_experts=chunk_experts,
            )

        # Free cross-pass banks immediately before final norm / unembed.
        prelude_xs = None
        prelude_blocks_list.clear()
        bank_blocks_list.clear()
        bank_partials.clear()

        out_q = self.store.load_f32_np("model.llm.attn_res.output_query")[None, :]
        final_nw = self.store.load_f32_np("model.llm.norm.weight")
        normed_list = []
        for b in range(n_seqs):
            partial = _rms_np(seq_xs[b], RMS_EPS_UNWEIGHTED)
            fin = _depth_np(blocks_list[b], partial, out_q)[:, 0, :]
            normed_list.append(_rms_w_np(fin, final_nw, eps))
        seq_xs.clear()
        blocks_list.clear()

        if unembed_acc is not None:
            normed_all = np.concatenate(normed_list, axis=0)
            h_add, sq_add = self._xtx_and_sq(normed_all)
            unembed_acc["h"] += h_add
            unembed_acc["sq"] += sq_add
            unembed_acc["tokens"] += normed_all.shape[0]
            del normed_all

        if return_unembed_hidden:
            return normed_list

        if not compute_logits:
            return []

        # Stream per-sequence unembed + softcap after loading unembed ONCE.
        unembed_ctx = self.prepare_unembed()
        logits_list: List[Any] = []
        if self._torch is not None:
            for normed_b in normed_list:
                logits_b = self.project_unembed_logits_torch(normed_b, unembed_ctx)
                logits_list.append(logits_b.cpu().numpy().astype(np.float32))
        else:
            for normed_b in normed_list:
                logits_list.append(self.project_unembed_logits_np(normed_b, unembed_ctx))
        return logits_list

    def forward_logits(
        self,
        token_ids: Sequence[int],
        calib_layers: Optional[Dict[int, LayerCalibStats]] = None,
        unembed_acc: Optional[Dict[str, Any]] = None,
        expert_hook: Optional[Callable[[int, Any, Any, Any], None]] = None,
        chunk_experts: int = 32,
    ):
        """Run full 48-visit Inkling 2 forward for one sequence, returning `[T, unpadded_vocab]` f32 logits."""
        return self.forward_logits_batch(
            [token_ids],
            calib_layers=calib_layers,
            unembed_acc=unembed_acc,
            expert_hook=expert_hook,
            chunk_experts=chunk_experts,
        )[0]


# ---------------------------------------------------------------------------
# GPU-resident PyTorch Inkling 2 forward engine (`FastInkling2GPU`, H1.4 backport)
# ---------------------------------------------------------------------------


def _rms_torch(x, eps: float = RMS_EPS_UNWEIGHTED):
    import torch

    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)


def _rms_w_torch(x, w, eps: float):
    return _rms_torch(x, eps) * w


def _depth_torch(blocks: List[Any], partial, queries):
    """Depth attention over `blocks ++ [partial]` (`[T, D]`) for `queries` (`[Q, D]`) on device."""
    import torch

    rows = torch.stack(blocks + [partial], dim=1)  # [T, B_depth, D]
    scale = 1.0 / math.sqrt(float(rows.shape[-1]))
    scores = torch.einsum("tbd,qd->tqb", rows, queries) * scale
    w = torch.softmax(scores, dim=-1)
    return torch.einsum("tqb,tbd->tqd", w, rows)


def _static_conv_torch(x, w_ck):
    """Causal depthwise static conv over `[T, C]` with weights `[C, K]` (oldest first) on device."""
    import torch

    t_len, c_dim = x.shape
    k = int(w_ck.shape[1])
    padded = torch.zeros((t_len + k - 1, c_dim), dtype=x.dtype, device=x.device)
    padded[k - 1 :] = x
    acc = torch.zeros_like(x)
    for j in range(k):
        acc = acc + padded[j : j + t_len] * w_ck[:, j].unsqueeze(0)
    return (acc + x) / math.sqrt(float(k + 1))


def _dynamic_conv_torch(x, taps, sw_kc, heads: int):
    """Causal depthwise dynamic conv over `[T, C]`, `taps [T, H*K]`, `sw [K, C]` on device."""
    import torch

    t_len, c_dim = x.shape
    k = int(sw_kc.shape[0])
    per = c_dim // heads
    padded = torch.zeros((t_len + k - 1, c_dim), dtype=x.dtype, device=x.device)
    padded[k - 1 :] = x
    tp = taps.reshape(t_len, heads, k)
    acc = torch.zeros_like(x)
    for lag in range(k):
        dyn = tp[:, :, lag].repeat_interleave(per, dim=1)
        acc = acc + (sw_kc[lag].unsqueeze(0) + dyn) * padded[k - 1 - lag : k - 1 - lag + t_len]
    return (acc + x) / math.sqrt(float(2 * k + 1))


def _msg_gate_torch(down, forget, gain, h, m):
    import torch

    cat = torch.cat([_rms_torch(h), _rms_torch(m)], dim=-1)
    d = cat @ down.T
    f = d @ forget.T
    g = d @ gain.T
    return (1.0 - torch.tanh(f)) * h + torch.tanh(g) * m


def _l2_clip_torch(v, scale, thresh: float):
    import torch

    u = v if scale is None else v * scale
    norm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    return u * torch.clamp(thresh / (norm + 1e-6), max=1.0)


def _route_topk_torch(scores_raw, r_b, topk: int, route_scale: float):
    """Exact tie-breaking GPU router matching `_route_topk_np` bit-for-bit."""
    import torch

    sig = torch.sigmoid(scores_raw.to(torch.float64))
    sel = sig + r_b.to(torch.float64).unsqueeze(0)
    order = torch.argsort(-sel, dim=1, stable=True)[:, :topk]
    top_ids = torch.sort(order, dim=1).values
    sel_sig = torch.gather(sig, 1, top_ids)
    top_wts = (sel_sig / (sel_sig.sum(dim=1, keepdim=True) + 1e-20)) * route_scale
    return top_ids, top_wts.to(torch.float32)


def _group_routed_tokens_torch(top_ids, top_wts) -> Dict[int, Tuple[Any, Any]]:
    """Group `(tok_idx_gpu, weight_gpu)` pairs by active expert ID with minimal host sync."""
    import torch

    total_t, topk = top_ids.shape
    flat_exp = top_ids.reshape(-1)
    flat_tok = torch.arange(total_t, device=top_ids.device, dtype=torch.long).repeat_interleave(topk)
    flat_wt = top_wts.reshape(-1)
    sort_idx = torch.argsort(flat_exp, stable=True)
    sorted_exp = flat_exp[sort_idx]
    sorted_tok = flat_tok[sort_idx]
    sorted_wt = flat_wt[sort_idx]
    uniq_exp, counts = torch.unique_consecutive(sorted_exp, return_counts=True)
    if uniq_exp.numel() == 0:
        return {}
    uniq_list = uniq_exp.cpu().tolist()
    cnt_list = counts.cpu().tolist()
    out: Dict[int, Tuple[Any, Any]] = {}
    pos = 0
    for e, c in zip(uniq_list, cnt_list):
        out[int(e)] = (sorted_tok[pos : pos + c], sorted_wt[pos : pos + c])
        pos += c
    return out


def _load_tensor_native_torch(store: SafetensorsStore, name: str, device, as_f32: bool = False):
    """Load safetensors tensor into PyTorch preserving compact native dtype unless `as_f32=True`."""
    import numpy as np
    import torch

    m = store.meta(name)
    raw = store.raw_bytes(name)
    dt = m.dtype
    if dt == "BF16":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<i2").copy()).view(torch.bfloat16).reshape(m.shape)
        t = t.to(device)
        return t.to(torch.float32) if as_f32 else t
    if dt == "F16":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<f2").copy()).reshape(m.shape).to(device)
        return t.to(torch.float32) if as_f32 else t
    if dt == "F32":
        return torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(m.shape).to(device)
    if dt == "I8":
        t = torch.from_numpy(np.frombuffer(raw, dtype=np.int8).copy()).reshape(m.shape).to(device)
        return t.to(torch.float32) if as_f32 else t
    if dt in ("U8", "F8_E4M3", "F8_E5M2"):
        t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).reshape(m.shape).to(device)
        return t.to(torch.float32) if as_f32 else t
    if dt == "U32":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<u4").astype(np.int64, copy=True)).reshape(m.shape).to(device)
        return t.to(torch.float32) if as_f32 else t
    if dt == "I32":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<i4").copy()).reshape(m.shape).to(device)
        return t.to(torch.float32) if as_f32 else t
    arr = store.load_f32_np(name)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)


def _load_tensor_slice0_native_torch(
    store: SafetensorsStore, name: str, i0: int, i1: int, device
):
    import numpy as np
    import torch

    m = store.meta(name)
    row_elems = 1
    for d in m.shape[1:]:
        row_elems *= d
    row_bytes = row_elems * DTYPE_SIZES[m.dtype]
    view = store.raw_slice(name, i0 * row_bytes, (i1 - i0) * row_bytes)
    shape = (i1 - i0, *m.shape[1:])
    dt = m.dtype
    if dt == "BF16":
        return torch.from_numpy(np.frombuffer(view, dtype="<i2").copy()).view(torch.bfloat16).reshape(shape).to(device)
    if dt == "F16":
        return torch.from_numpy(np.frombuffer(view, dtype="<f2").copy()).reshape(shape).to(device)
    if dt == "F32":
        return torch.from_numpy(np.frombuffer(view, dtype="<f4").copy()).reshape(shape).to(device)
    if dt == "I8":
        return torch.from_numpy(np.frombuffer(view, dtype=np.int8).copy()).reshape(shape).to(device)
    if dt in ("U8", "F8_E4M3", "F8_E5M2"):
        return torch.from_numpy(np.frombuffer(view, dtype=np.uint8).copy()).reshape(shape).to(device)
    raise ValueError(f"unsupported dtype {dt} for {name}")


class FastInkling2GPU:
    """GPU-resident PyTorch Inkling 2 forward engine (`H1.4` backport; native & `hrnax-v1`).

    Loads all text-trunk weights once in compact native/packed form (`~18.3 GB` for native
    26.4B Inkling 2 Mini; `~14.4 GB` for Candidate A `hrnax-v1`; vision tower excluded) and
    executes the entire 48-visit looped forward pass on `device` with zero per-visit disk I/O
    and zero CPU<->GPU activation roundtrips (`rel_rms ~ 7e-7` vs CPU `f64`).
    """

    def __init__(
        self,
        checkpoint_dir: str,
        act_f16: bool = True,
        torch_device: str = "cuda",
        resident_experts: Any = "auto",
        load_unembed: bool = True,
    ) -> None:
        import torch

        self._torch = torch
        dev_str = torch_device if (torch_device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.torch_device = dev_str
        self._dev = torch.device(dev_str)
        self.dir = checkpoint_dir
        self.cfg = load_config(checkpoint_dir)
        self.tcfg = self.cfg["text_config"]
        self.qcfg = self.cfg.get("quantization_config") or {}
        self.is_hrnax = self.qcfg.get("quant_method") == "hrnax"
        self.block_size: Optional[int] = self.qcfg.get("block_size")
        if int(self.qcfg.get("format_version", 1)) == 4 and self.qcfg.get("expert_tiers") is not None:
            exp_tiers = [str(t) for t in self.qcfg["expert_tiers"]]
            self.t8_layers = {l for l, tier in enumerate(exp_tiers) if tier == "t8"}
            self.t8_down_layers = set(self.t8_layers)
        else:
            self.t8_layers = set(int(x) for x in self.qcfg.get("t8_expert_layers", []))
            self.t8_down_layers = set(int(x) for x in self.qcfg.get("t8_down_expert_layers", []))
        self.int8_embed = bool(self.qcfg.get("int8_embed", False))
        self.act_f16 = act_f16
        # Opt-in measurement hooks (Plan N Phase A, `phase_n_a.py`). All default to off, which
        # leaves every code path bit-identical to the original forward:
        # - `act_round`: None | "bf16" | "f16" — round the FP32 activation at the input of every
        #   plain/native weight matmul (attention q/k/v/r/gate/o, sink, conv weight_proj, router,
        #   native experts gate_up/down, plain head). Emulates a BF16/FP16 engine's linear inputs.
        # - `route_hook(layer, scores_raw, top_ids)`: called once per visit after routing.
        # - per-layer `lw["<proj>_wrot"]` (FP32 rotated weight): replaces the T8 dequant of an
        #   HR-NAX attention projection (used for T8 + residual-plane formats).
        self.act_round: Optional[str] = None
        self.act_round_components: Optional[Any] = None  # None = all, or set of {"attn","aux","router","expert","head"}
        self.act_round_tail_fp32: Optional[int] = None  # if set (e.g. 128), keep last N tokens of each seq in FP32
        self._act_round_mask: Optional[Any] = None  # bool tensor [total_t]: True = round, False = keep FP32
        self.kv_round: Optional[str] = None  # None | "bf16" | "f16" (applied to post-clip K and post-RMSNorm V)
        self.route_hook: Optional[Callable[[int, Any, Any], None]] = None

        if resident_experts == "auto":
            if self._dev.type == "cuda":
                total_gib = torch.cuda.get_device_properties(self._dev).total_memory / float(1 << 30)
                self.resident_experts = total_gib >= 32.0
            else:
                self.resident_experts = True
        else:
            self.resident_experts = bool(resident_experts)

        self.store = SafetensorsStore(checkpoint_dir)
        self._load_all_weights(load_unembed=load_unembed)
        if self.resident_experts and load_unembed:
            # All needed text tensors are already resident; release mmap file descriptors.
            self.store.close()
            self._store_closed = True
        else:
            self._store_closed = False

    def close(self) -> None:
        if not getattr(self, "_store_closed", True):
            self.store.close()
            self._store_closed = True

    def _round_act(self, x, component: str = "all", idx: Optional[Any] = None, row_mask: Optional[Any] = None):
        """Identity unless `act_round` is set (then round-trip through BF16 or FP16, optionally filtered by
        `act_round_components` and per-token `_act_round_mask` / `row_mask`)."""
        mode = getattr(self, "act_round", None)
        if mode is None:
            return x
        comps = getattr(self, "act_round_components", None)
        if comps is not None and component not in comps:
            return x
        import torch

        if mode == "bf16":
            xr = x.to(torch.bfloat16).to(torch.float32)
        elif mode == "f16":
            xr = x.to(torch.float16).to(torch.float32)
        else:
            raise ValueError(f"unknown act_round {mode!r}")
        mask = row_mask if row_mask is not None else getattr(self, "_act_round_mask", None)
        if mask is None:
            return xr
        if idx is not None:
            mask = mask[idx]
        if int(mask.shape[0]) != int(x.shape[0]):
            return xr
        return torch.where(mask.unsqueeze(-1), xr, x)

    def __enter__(self) -> "FastInkling2GPU":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _load_all_weights(self, load_unembed: bool) -> None:
        import torch

        dev = self._dev
        exp_dev = dev if self.resident_experts else torch.device("cpu")
        tc = self.tcfg
        n_layers = int(tc["num_hidden_layers"])
        h = int(tc["hidden_size"])
        n_exp = int(tc["n_routed_experts"])
        lc = tc["loop_config"]
        core_start, core_end = int(lc["core_start"]), int(lc["core_end"])
        n_core = core_end - core_start
        unpadded = int(tc["unpadded_vocab_size"])

        # 1. Embeddings, final norm, cross-pass & depth-attention queries.
        if self.is_hrnax and self.int8_embed:
            self.embed_hrq_w = _load_tensor_native_torch(self.store, "model.llm.embed.hrq_w", dev)
            self.embed_hrq_s = _load_tensor_native_torch(self.store, "model.llm.embed.hrq_s", dev)
            self.embed_weight = None
        else:
            self.embed_weight = _load_tensor_native_torch(self.store, "model.llm.embed.weight", dev)
            self.embed_hrq_w = None
            self.embed_hrq_s = None

        self.embed_norm_w = _load_tensor_native_torch(
            self.store, "model.llm.embed_norm.weight", dev, as_f32=True
        )
        self.final_norm_w = _load_tensor_native_torch(
            self.store, "model.llm.norm.weight", dev, as_f32=True
        )
        self.output_query = _load_tensor_native_torch(
            self.store, "model.llm.attn_res.output_query", dev, as_f32=True
        ).unsqueeze(0)

        q_cross = _load_tensor_native_torch(
            self.store, "model.llm.middle_cycle_cross_pass_queries", dev, as_f32=True
        )
        kv_cross = _load_tensor_native_torch(
            self.store, "model.llm.middle_cycle_cross_pass_kv_queries", dev, as_f32=True
        )
        self.msg_queries = [
            torch.stack(
                [q_cross[2 * i], kv_cross[2 * i], kv_cross[2 * i + 1], q_cross[2 * i + 1]], dim=0
            )
            for i in range(n_core)
        ]

        # 2. Optional unembed (sliced to unpadded_vocab_size).
        self._unembed: Optional[Dict[str, Any]] = None
        if load_unembed:
            self._unembed = self._load_unembed_tensors(unpadded)

        # 3. Per-layer trunk + experts.
        self.layer_formats: List[str] = []
        self.layers_w: List[Dict[str, Any]] = []
        for l in range(n_layers):
            p = f"model.llm.layers.{l}"
            a = f"{p}.attn"
            full = is_full_layer(tc, l)
            sliding = not full
            looped = is_looped_layer(tc, l)
            lw: Dict[str, Any] = {"full": full, "sliding": sliding, "looped": looped}

            if l > 0:
                aq = _load_tensor_native_torch(
                    self.store, f"model.llm.attn_res.attn_queries.{l - 1}", dev, as_f32=True
                )
                lw["aq_2d"] = aq.unsqueeze(0) if aq.ndim == 1 else aq
            lw["mq_2d"] = _load_tensor_native_torch(
                self.store, f"model.llm.attn_res.mlp_queries.{l}", dev, as_f32=True
            ).unsqueeze(0)

            if looped:
                lw["ctrl_qkv"] = [
                    (
                        _load_tensor_native_torch(self.store, f"{p}.controllers.{c}.down_weight", dev, as_f32=True),
                        _load_tensor_native_torch(self.store, f"{p}.controllers.{c}.forget_weight", dev, as_f32=True),
                        _load_tensor_native_torch(self.store, f"{p}.controllers.{c}.gain_weight", dev, as_f32=True),
                    )
                    for c in ("attn", "k", "v")
                ]
                lw["ctrl_mlp"] = (
                    _load_tensor_native_torch(self.store, f"{p}.controllers.mlp.down_weight", dev, as_f32=True),
                    _load_tensor_native_torch(self.store, f"{p}.controllers.mlp.forget_weight", dev, as_f32=True),
                    _load_tensor_native_torch(self.store, f"{p}.controllers.mlp.gain_weight", dev, as_f32=True),
                )

            if sliding:
                lw["attn_nw"] = _load_tensor_native_torch(self.store, f"{p}.attn_norm.weight", dev, as_f32=True)
                lw["kw_sconv"] = _load_tensor_native_torch(self.store, f"{a}.k_sconv.weight", dev, as_f32=True)[:, 0, :]
                lw["vw_sconv"] = _load_tensor_native_torch(self.store, f"{a}.v_sconv.weight", dev, as_f32=True)[:, 0, :]
            else:
                lw["q_nw"] = _load_tensor_native_torch(self.store, f"{p}.q_input_norm.weight", dev, as_f32=True)
                lw["k_nw"] = _load_tensor_native_torch(self.store, f"{p}.k_input_norm.weight", dev, as_f32=True)
                lw["v_nw"] = _load_tensor_native_torch(self.store, f"{p}.v_input_norm.weight", dev, as_f32=True)
                lw["ksw"] = _load_tensor_native_torch(self.store, f"{a}.k_sconv.static_w", dev, as_f32=True)
                lw["vsw"] = _load_tensor_native_torch(self.store, f"{a}.v_sconv.static_w", dev, as_f32=True)
                lw["k_wp"] = _load_tensor_native_torch(self.store, f"{a}.k_sconv.weight_proj", dev, as_f32=True)
                lw["v_wp"] = _load_tensor_native_torch(self.store, f"{a}.v_sconv.weight_proj", dev, as_f32=True)

            lw["sink_w"] = _load_tensor_native_torch(self.store, f"{a}.attn_sink_proj.weight", dev, as_f32=True)
            lw["q_scale"] = _load_tensor_native_torch(self.store, f"{a}.q_l2_clip.scale", dev, as_f32=True)
            lw["rel_scale"] = _load_tensor_native_torch(self.store, f"{a}.rel_l2_clip.scale", dev, as_f32=True)
            lw["rel_proj"] = _load_tensor_native_torch(self.store, f"{a}.rel_logits_proj.proj", dev, as_f32=True)
            lw["attn_sconv_w"] = _load_tensor_native_torch(self.store, f"{p}.attn_sconv.weight", dev, as_f32=True)[:, 0, :]
            lw["mlp_sconv_w"] = _load_tensor_native_torch(self.store, f"{p}.mlp_sconv.weight", dev, as_f32=True)[:, 0, :]
            lw["mlp_nw"] = _load_tensor_native_torch(self.store, f"{p}.mlp_norm.weight", dev, as_f32=True)
            lw["r_w"] = _load_tensor_native_torch(self.store, f"{p}.mlp.gate.weight", dev, as_f32=True)
            lw["r_b"] = _load_tensor_native_torch(self.store, f"{p}.mlp.gate.bias", dev, as_f32=True)

            if self.is_hrnax:
                if sliding:
                    su_in = _load_tensor_native_torch(self.store, f"{a}.in.hrq_su", dev, as_f32=True)
                    lw["su_q"] = lw["su_k"] = lw["su_v"] = su_in
                else:
                    lw["su_q"] = _load_tensor_native_torch(self.store, f"{a}.q_in.hrq_su", dev, as_f32=True)
                    lw["su_k"] = _load_tensor_native_torch(self.store, f"{a}.k_in.hrq_su", dev, as_f32=True)
                    lw["su_v"] = _load_tensor_native_torch(self.store, f"{a}.v_in.hrq_su", dev, as_f32=True)
                lw["su_o"] = _load_tensor_native_torch(self.store, f"{a}.wo_ud.hrq_su", dev, as_f32=True)
                first_dt = self.store.meta(f"{a}.wq_du.hrq_w").dtype
                lw["attn_bits"] = 4 if first_dt == "U8" else 8
                for pname in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
                    lw[f"{pname}_w"] = _load_tensor_native_torch(self.store, f"{a}.{pname}.hrq_w", dev)
                    lw[f"{pname}_s"] = _load_tensor_native_torch(self.store, f"{a}.{pname}.hrq_s", dev)
            else:
                for pname in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
                    lw[f"{pname}_w"] = _load_tensor_native_torch(self.store, f"{a}.{pname}.weight", dev)

            fmt = detect_expert_format(self.store, l, h)
            self.layer_formats.append(fmt)
            lw["exp_fmt"] = fmt
            ep = f"{p}.mlp.experts"
            if self.is_hrnax:
                lw["gu_bits"] = 8 if l in self.t8_layers else 4
                lw["dn_bits"] = 8 if (l in self.t8_layers or l in self.t8_down_layers) else 4
                lw["exp_bits"] = lw["gu_bits"]
                lw["gu_su"] = _load_tensor_native_torch(self.store, f"{ep}.gate_up.hrq_su", dev, as_f32=True)
                if self.resident_experts:
                    lw["gu_w"] = _load_tensor_native_torch(self.store, f"{ep}.gate_up.hrq_w", exp_dev)
                    lw["gu_s"] = _load_tensor_native_torch(self.store, f"{ep}.gate_up.hrq_s", exp_dev)
                    lw["dn_w"] = _load_tensor_native_torch(self.store, f"{ep}.down.hrq_w", exp_dev)
                    lw["dn_s"] = _load_tensor_native_torch(self.store, f"{ep}.down.hrq_s", exp_dev)
                    lw["dn_su"] = _load_tensor_native_torch(self.store, f"{ep}.down.hrq_su", exp_dev)
            elif self.resident_experts:
                if fmt == "bf16_stacked":
                    lw["w13_w"] = _load_tensor_native_torch(self.store, f"{ep}.w13_weight", exp_dev)
                    lw["w2_w"] = _load_tensor_native_torch(self.store, f"{ep}.w2_weight", exp_dev)
                elif fmt == "nvfp4":
                    lw["w13_w"] = _load_tensor_native_torch(self.store, f"{ep}.w13_weight", exp_dev)
                    lw["w13_sc"] = _load_tensor_native_torch(self.store, f"{ep}.w13_weight_scale", exp_dev)
                    lw["w13_s2"] = torch.from_numpy(
                        _load_scale_2_slice(self.store, f"{ep}.w13_weight_scale_2", 0, n_exp).copy()
                    ).to(exp_dev)
                    lw["w2_w"] = _load_tensor_native_torch(self.store, f"{ep}.w2_weight", exp_dev)
                    lw["w2_sc"] = _load_tensor_native_torch(self.store, f"{ep}.w2_weight_scale", exp_dev)
                    lw["w2_s2"] = torch.from_numpy(
                        _load_scale_2_slice(self.store, f"{ep}.w2_weight_scale_2", 0, n_exp).copy()
                    ).to(exp_dev)
                elif fmt == "mxfp8":
                    lw["w13_w"] = _load_tensor_native_torch(self.store, f"{ep}.w13_weight", exp_dev)
                    lw["w13_sc"] = _load_tensor_native_torch(self.store, f"{ep}.w13_weight_scale", exp_dev)
                    lw["w2_w"] = _load_tensor_native_torch(self.store, f"{ep}.w2_weight", exp_dev)
                    lw["w2_sc"] = _load_tensor_native_torch(self.store, f"{ep}.w2_weight_scale", exp_dev)
                else:
                    raise ValueError(f"unsupported expert format {fmt} at layer {l}")

            self.layers_w.append(lw)

    def _load_unembed_tensors(self, unpadded: int) -> Dict[str, Any]:
        import torch

        dev = self._dev
        cap = float(self.tcfg["final_logit_softcapping"])
        if self.is_hrnax:
            qcfg = self.cfg.get("quantization_config") or {}
            if qcfg.get("head_tier") == "zipf_t8_t4":

                w8 = _load_tensor_native_torch(self.store, "model.llm.unembed.hrq_w_t8", dev)
                s8 = _load_tensor_native_torch(self.store, "model.llm.unembed.hrq_s_t8", dev)
                w4 = _load_tensor_native_torch(self.store, "model.llm.unembed.hrq_w_t4", dev)
                s4 = _load_tensor_native_torch(self.store, "model.llm.unembed.hrq_s_t4", dev)
                su = _load_tensor_native_torch(self.store, "model.llm.unembed.hrq_su", dev, as_f32=True)
                perm = _load_tensor_native_torch(self.store, "model.llm.unembed.hrq_vocab_perm", dev).to(torch.long)
                w8_h = dequant_hrnax_torch(w8, s8, bits=8, block_size=None, dtype=torch.float32)
                w4_h = dequant_hrnax_torch(w4, s4, bits=4, block_size=None, dtype=torch.float32)
                w_perm = torch.cat([w8_h, w4_h], dim=0)
                vocab_tot = int(perm.shape[0])
                inv_perm = torch.empty((vocab_tot,), device=dev, dtype=torch.long)
                inv_perm[perm] = torch.arange(vocab_tot, device=dev, dtype=torch.long)
                w_unpadded = w_perm.index_select(0, inv_perm[:unpadded])
                return {
                    "mode": "gpu_zipf",
                    "w_unpadded_f32": w_unpadded,
                    "su_t": su,
                    "cap": cap,
                }
            u_w = _load_tensor_slice0_native_torch(self.store, "model.llm.unembed.hrq_w", 0, unpadded, dev)
            u_s = _load_tensor_slice0_native_torch(self.store, "model.llm.unembed.hrq_s", 0, unpadded, dev)
            u_su = _load_tensor_native_torch(self.store, "model.llm.unembed.hrq_su", dev, as_f32=True)
            w_unpadded = dequant_hrnax_torch(
                u_w, u_s, bits=8, block_size=self.block_size, dtype=torch.float32
            )
            return {"mode": "gpu_hrnax", "w_unpadded_f32": w_unpadded, "su_t": u_su, "cap": cap}
        u_w = _load_tensor_slice0_native_torch(self.store, "model.llm.unembed.weight", 0, unpadded, dev)
        return {"mode": "gpu_native", "u_w": u_w, "cap": cap}

    def prepare_unembed(self) -> Dict[str, Any]:
        if self._unembed is None:
            unpadded = int(self.tcfg["unpadded_vocab_size"])
            if self._store_closed:
                with SafetensorsStore(self.dir) as st:
                    old = self.store
                    self.store = st
                    try:
                        self._unembed = self._load_unembed_tensors(unpadded)
                    finally:
                        self.store = old
            else:
                self._unembed = self._load_unembed_tensors(unpadded)
        return self._unembed

    def project_unembed_logits_torch(
        self, hidden_2d, unembed_ctx: Optional[Dict[str, Any]] = None, row_mask: Optional[Any] = None
    ):
        """Project `[T, H]` (GPU tensor or NumPy array) to softcapped `[T, unpadded_vocab]` f32 GPU tensor."""
        import numpy as np
        import torch

        ctx = self.prepare_unembed() if unembed_ctx is None else unembed_ctx
        if isinstance(hidden_2d, torch.Tensor):
            tx = hidden_2d.to(device=self._dev, dtype=torch.float32)
        else:
            tx = torch.from_numpy(np.ascontiguousarray(hidden_2d, dtype=np.float32)).to(self._dev)
        with torch.no_grad():
            if ctx["mode"] in ("gpu_zipf", "gpu_hrnax"):
                xr = full_row_rotate_torch(tx * ctx["su_t"].unsqueeze(0))
                if self.act_f16:
                    xr = xr.to(torch.float16).to(torch.float32)
                raw = xr @ ctx["w_unpadded_f32"].T
            else:
                raw = self._round_act(tx, "head", row_mask=row_mask) @ ctx["u_w"].to(torch.float32).T
            cap = ctx["cap"]
            return torch.tanh(raw / cap) * cap

    def _embed_rows_gpu(self, token_ids: Sequence[int]):
        import torch

        ids = torch.tensor(token_ids, device=self._dev, dtype=torch.long)
        eps = float(self.tcfg["rms_norm_eps"])
        if self.is_hrnax and self.int8_embed:
            raw = dequant_hrnax_torch(
                self.embed_hrq_w[ids], self.embed_hrq_s[ids], bits=8, block_size=128, dtype=torch.float32
            )
        else:
            raw = self.embed_weight[ids].to(torch.float32)
        return _rms_w_torch(raw, self.embed_norm_w, eps)

    def _attend_seq_gpu(
        self, qp, kc, vc, rp, gate, sink, q_scale, rel_scale, rel_proj, full: bool
    ):
        import torch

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
        kv_mode = getattr(self, "kv_round", None)
        if kv_mode == "bf16":
            k_h = k_h.to(torch.bfloat16).to(torch.float32)
            v_h = v_h.to(torch.bfloat16).to(torch.float32)
        elif kv_mode == "f16":
            k_h = k_h.to(torch.float16).to(torch.float32)
            v_h = v_h.to(torch.float16).to(torch.float32)
        elif kv_mode is not None:
            raise ValueError(f"unknown kv_round {kv_mode!r}")
        r_h = _l2_clip_torch(rp.reshape(t_len, hq, d_rel), rel_scale.unsqueeze(0), rel_clip)

        if full:
            pos = torch.arange(t_len, device=self._dev, dtype=torch.float32)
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
        idx = torch.arange(t_len, device=self._dev)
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

    def _dequant_resident_native_experts(self, lw: Dict[str, Any], proj: str, idx_list: List[int]):
        import torch

        dev = self._dev
        fmt = lw["exp_fmt"]
        idx_t = torch.tensor(idx_list, device=dev, dtype=torch.long)
        if fmt == "bf16_stacked":
            return lw[f"{proj}_w"][idx_t].to(torch.float32)
        e2m1_lut, e4m3_lut, e8m0_lut = _luts_torch(dev)
        w_t = lw[f"{proj}_w"][idx_t]
        s_t = lw[f"{proj}_sc"][idx_t]
        chunk, out_d = int(w_t.shape[0]), int(w_t.shape[1])
        groups = int(s_t.shape[2])
        if fmt == "nvfp4":
            in_d = int(w_t.shape[2]) * 2
            group_size = in_d // groups
            lo = e2m1_lut[(w_t & 0x0F).to(torch.long)]
            hi = e2m1_lut[((w_t >> 4) & 0x0F).to(torch.long)]
            vals = torch.empty((chunk, out_d, in_d), dtype=torch.float32, device=dev)
            vals[..., 0::2] = lo
            vals[..., 1::2] = hi
            sc_f32 = e4m3_lut[s_t.to(torch.long)]
            s2_t = lw[f"{proj}_s2"][idx_t]
            return (vals.reshape(chunk, out_d, groups, group_size) * sc_f32.unsqueeze(-1)).reshape(
                chunk, out_d, in_d
            ) * s2_t
        if fmt == "mxfp8":
            in_d = int(w_t.shape[2])
            group_size = in_d // groups
            vals = e4m3_lut[w_t.to(torch.long)]
            sc_f32 = e8m0_lut[s_t.to(torch.long)]
            return (vals.reshape(chunk, out_d, groups, group_size) * sc_f32.unsqueeze(-1)).reshape(
                chunk, out_d, in_d
            )
        raise ValueError(f"unsupported expert format {fmt}")

    def install_quantized_layer(
        self,
        l: int,
        attn_tensors: Dict[str, Any],
        exp_tensors: Dict[str, Any],
        exp_bits: int,
        act_f16: bool = True,
        dn_bits: Optional[int] = None,
        attn_bits: int = 8,
    ) -> None:
        """Install in-memory `hrnax-v1`/`v4` quantized weights for layer `l` (sequential PTQ)."""
        import numpy as np
        import torch

        dev = self._dev
        lw = self.layers_w[l]
        lw["attn_is_hrnax"] = True
        lw["exp_is_hrnax"] = True
        lw["act_f16"] = bool(act_f16)
        lw["attn_bits"] = int(attn_bits)
        lw["exp_bits"] = int(exp_bits)
        lw["gu_bits"] = int(exp_bits)
        lw["dn_bits"] = int(exp_bits if dn_bits is None else dn_bits)

        for k_name in ("su_q", "su_k", "su_v", "su_o"):
            lw[k_name] = torch.from_numpy(np.ascontiguousarray(attn_tensors[k_name], dtype=np.float16)).to(
                device=dev, dtype=torch.float32
            )
        for pname in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
            lw[f"{pname}_w"] = torch.from_numpy(np.ascontiguousarray(attn_tensors[f"{pname}_w"])).to(dev)
            lw[f"{pname}_s"] = torch.from_numpy(np.ascontiguousarray(attn_tensors[f"{pname}_s"])).to(dev)

        # Release native expert tensors for this layer so sequential PTQ stays within ~18 GB VRAM.
        for old_k in ("w13_w", "w13_sc", "w13_s2", "w2_w", "w2_sc", "w2_s2"):
            lw.pop(old_k, None)

        lw["gu_su"] = torch.from_numpy(np.ascontiguousarray(exp_tensors["gu_su"], dtype=np.float16)).to(
            device=dev, dtype=torch.float32
        )
        lw["gu_w"] = torch.from_numpy(np.ascontiguousarray(exp_tensors["gu_w"])).to(dev)
        lw["gu_s"] = torch.from_numpy(np.ascontiguousarray(exp_tensors["gu_s"])).to(dev)
        lw["dn_w"] = torch.from_numpy(np.ascontiguousarray(exp_tensors["dn_w"])).to(dev)
        lw["dn_s"] = torch.from_numpy(np.ascontiguousarray(exp_tensors["dn_s"])).to(dev)
        lw["dn_su"] = torch.from_numpy(np.ascontiguousarray(exp_tensors["dn_su"])).to(dev)
        lw["resident_override"] = True

    def _run_layer_visit_batch_gpu(
        self,
        l: int,
        seq_xs: List[Any],
        blocks_list: List[List[Any]],
        messages_list: Optional[List[Any]],
        calib_stats: Optional[LayerCalibStats] = None,
        expert_hook: Optional[Callable[[int, Any, Any, Any], None]] = None,
        expert_chunk_cb: Optional[Callable[[int, int, int, List[int], Dict[int, Any], Dict[int, Any]], None]] = None,
        chunk_experts: int = 32,
        native_expert_override: Optional[Tuple["FastInkling2GPU", Any]] = None,
    ) -> Tuple[List[Any], List[List[Any]]]:
        import torch

        tc = self.tcfg
        h = int(tc["hidden_size"])
        hkv = int(tc["num_key_value_heads"])
        eps = float(tc["rms_norm_eps"])
        lw = self.layers_w[l]
        full = lw["full"]
        sliding = lw["sliding"]
        looped = lw["looped"]
        attn_is_hrnax = bool(lw.get("attn_is_hrnax", self.is_hrnax))
        exp_is_hrnax = bool(lw.get("exp_is_hrnax", self.is_hrnax))
        layer_act_f16 = bool(lw.get("act_f16", self.act_f16))
        layer_resident = bool(lw.get("resident_override", self.resident_experts))
        if native_expert_override is None:
            override_gu = False
            override_dn = False
        elif len(native_expert_override) == 2:
            override_gu = l in native_expert_override[1]
            override_dn = override_gu
        else:
            override_gu = l in native_expert_override[1]
            override_dn = l in native_expert_override[2]
        n_seqs = len(seq_xs)
        lens = [int(x.shape[0]) for x in seq_xs]
        total_t = sum(lens)
        dev = self._dev

        normed_list: List[Any] = []
        q_n_list: List[Any] = []
        k_n_list: List[Any] = []
        v_n_list: List[Any] = []
        ctrl_qkv = lw.get("ctrl_qkv") if (messages_list is not None and looped) else None

        for b in range(n_seqs):
            x_seq = seq_xs[b]
            normed = _rms_torch(x_seq, RMS_EPS_UNWEIGHTED)
            normed_list.append(normed)
            if l == 0:
                qkv = [x_seq, x_seq, x_seq]
            else:
                ain = _depth_torch(blocks_list[b], normed, lw["aq_2d"])
                if sliding:
                    qkv = [ain[:, 0, :], ain[:, 0, :], ain[:, 0, :]]
                else:
                    qkv = [ain[:, 0, :], ain[:, 1, :], ain[:, 2, :]]

            if ctrl_qkv is not None:
                msg_b = messages_list[b]
                qkv = [
                    _msg_gate_torch(dw, fw, gw, qkv[idx], msg_b[:, idx, :])
                    for idx, (dw, fw, gw) in enumerate(ctrl_qkv)
                ]

            if sliding:
                nw = lw["attn_nw"]
                q_n_list.append(_rms_w_torch(qkv[0], nw, eps))
                k_n_list.append(_rms_w_torch(qkv[1], nw, eps))
                v_n_list.append(_rms_w_torch(qkv[2], nw, eps))
            else:
                q_n_list.append(_rms_w_torch(qkv[0], lw["q_nw"], eps))
                k_n_list.append(_rms_w_torch(qkv[1], lw["k_nw"], eps))
                v_n_list.append(_rms_w_torch(qkv[2], lw["v_nw"], eps))

        q_n_all = torch.cat(q_n_list, dim=0)
        k_n_all = torch.cat(k_n_list, dim=0)
        v_n_all = torch.cat(v_n_list, dim=0)

        if calib_stats is not None:
            if sliding:
                for arr in (q_n_all, k_n_all, v_n_all) if messages_list is not None else (q_n_all,):
                    calib_stats.attn_h["in"] += (arr.T @ arr).to(torch.float64).cpu().numpy()
                    calib_stats.attn_sq["in"] += (arr * arr).sum(dim=0, dtype=torch.float64).cpu().numpy()
                    calib_stats.attn_tokens["in"] += int(arr.shape[0])
            else:
                for grp, arr in (("q_in", q_n_all), ("k_in", k_n_all), ("v_in", v_n_all)):
                    calib_stats.attn_h[grp] += (arr.T @ arr).to(torch.float64).cpu().numpy()
                    calib_stats.attn_sq[grp] += (arr * arr).sum(dim=0, dtype=torch.float64).cpu().numpy()
                    calib_stats.attn_tokens[grp] += int(arr.shape[0])

        # Attention projections on GPU.
        if attn_is_hrnax:
            q_rot = full_row_rotate_torch(q_n_all * lw["su_q"].unsqueeze(0))
            if layer_act_f16:
                q_rot = q_rot.to(torch.float16).to(torch.float32)
            if sliding and messages_list is None:
                k_rot = v_rot = q_rot
            else:
                k_rot = full_row_rotate_torch(k_n_all * lw["su_k"].unsqueeze(0))
                v_rot = full_row_rotate_torch(v_n_all * lw["su_v"].unsqueeze(0))
                if layer_act_f16:
                    k_rot = k_rot.to(torch.float16).to(torch.float32)
                    v_rot = v_rot.to(torch.float16).to(torch.float32)

            attn_bits = int(lw.get("attn_bits", 8))

            def _h_proj(xr, pname: str):
                wh = lw.get(f"{pname}_wrot")
                if wh is None:
                    wh = dequant_hrnax_torch(
                        lw[f"{pname}_w"], lw[f"{pname}_s"], bits=attn_bits, block_size=self.block_size, dtype=torch.float32
                    )
                return xr @ wh.T

            qp_all = _h_proj(q_rot, "wq_du")
            kp_all = _h_proj(k_rot, "wk_dv")
            vp_all = _h_proj(v_rot, "wv_dv")
            rp_all = _h_proj(q_rot, "wr_du")
            gate_all = _h_proj(q_rot, "gate_attn")
        else:
            q_in = self._round_act(q_n_all, "attn")
            k_in = self._round_act(k_n_all, "attn")
            v_in = self._round_act(v_n_all, "attn")
            qp_all = q_in @ lw["wq_du_w"].to(torch.float32).T
            kp_all = k_in @ lw["wk_dv_w"].to(torch.float32).T
            vp_all = v_in @ lw["wv_dv_w"].to(torch.float32).T
            rp_all = q_in @ lw["wr_du_w"].to(torch.float32).T
            gate_all = q_in @ lw["gate_attn_w"].to(torch.float32).T

        sink_all = self._round_act(q_n_all, "aux") @ lw["sink_w"].T

        if not sliding:
            ktaps_list = list(torch.split(self._round_act(k_n_all, "aux") @ lw["k_wp"].T, lens, dim=0))
            vtaps_list = list(torch.split(self._round_act(v_n_all, "aux") @ lw["v_wp"].T, lens, dim=0))
        else:
            ktaps_list = vtaps_list = None

        qp_list = list(torch.split(qp_all, lens, dim=0))
        kp_list = list(torch.split(kp_all, lens, dim=0))
        vp_list = list(torch.split(vp_all, lens, dim=0))
        rp_list = list(torch.split(rp_all, lens, dim=0))
        gate_list = list(torch.split(gate_all, lens, dim=0))
        sink_list = list(torch.split(sink_all, lens, dim=0))

        gated_list: List[Any] = []
        for b in range(n_seqs):
            if sliding:
                kc_b = _static_conv_torch(kp_list[b], lw["kw_sconv"])
                vc_b = _static_conv_torch(vp_list[b], lw["vw_sconv"])
            else:
                kc_b = _dynamic_conv_torch(kp_list[b], ktaps_list[b], lw["ksw"], hkv)
                vc_b = _dynamic_conv_torch(vp_list[b], vtaps_list[b], lw["vsw"], hkv)
            gated_list.append(
                self._attend_seq_gpu(
                    qp_list[b],
                    kc_b,
                    vc_b,
                    rp_list[b],
                    gate_list[b],
                    sink_list[b],
                    lw["q_scale"],
                    lw["rel_scale"],
                    lw["rel_proj"],
                    full=full,
                )
            )

        gated_all = torch.cat(gated_list, dim=0)
        if calib_stats is not None:
            calib_stats.wo_h += (gated_all.T @ gated_all).to(torch.float64).cpu().numpy()
            calib_stats.wo_sq += (gated_all * gated_all).sum(dim=0, dtype=torch.float64).cpu().numpy()
            calib_stats.wo_tokens += int(gated_all.shape[0])

        if attn_is_hrnax:
            attn_bits = int(lw.get("attn_bits", 8))
            g_rot = full_row_rotate_torch(gated_all * lw["su_o"].unsqueeze(0))
            if layer_act_f16:
                g_rot = g_rot.to(torch.float16).to(torch.float32)
            wo_h = lw.get("wo_ud_wrot")
            if wo_h is None:
                wo_h = dequant_hrnax_torch(
                    lw["wo_ud_w"], lw["wo_ud_s"], bits=attn_bits, block_size=self.block_size, dtype=torch.float32
                )
            a_out_all = g_rot @ wo_h.T
        else:
            a_out_all = self._round_act(gated_all, "attn") @ lw["wo_ud_w"].to(torch.float32).T

        block_stride = int(tc["n_layers_per_attn_res_block"])
        boundary = (l % block_stride) == 0
        a_out_list = list(torch.split(a_out_all, lens, dim=0))
        ctrl_mlp = lw.get("ctrl_mlp") if (messages_list is not None and looped) else None

        new_blocks_list: List[List[Any]] = []
        r_stream_list: List[Any] = []
        hn_list: List[Any] = []
        for b in range(n_seqs):
            a_conv = _static_conv_torch(a_out_list[b], lw["attn_sconv_w"])
            blks = blocks_list[b] + [normed_list[b]] if boundary else blocks_list[b]
            new_blocks_list.append(blks)
            r_stream = a_conv if boundary else (seq_xs[b] + a_conv)
            r_stream_list.append(r_stream)
            nr = _rms_torch(r_stream, RMS_EPS_UNWEIGHTED)
            h_mlp = _depth_torch(blks, nr, lw["mq_2d"])[:, 0, :]
            if ctrl_mlp is not None:
                h_mlp = _msg_gate_torch(ctrl_mlp[0], ctrl_mlp[1], ctrl_mlp[2], h_mlp, messages_list[b][:, 3, :])
            hn_list.append(_rms_w_torch(h_mlp, lw["mlp_nw"], eps))

        hn_all = torch.cat(hn_list, dim=0)
        if calib_stats is not None:
            calib_stats.gu_layer_h += (hn_all.T @ hn_all).to(torch.float64).cpu().numpy()
            calib_stats.gu_layer_sq += (hn_all * hn_all).sum(dim=0, dtype=torch.float64).cpu().numpy()
            calib_stats.gu_layer_tokens += int(hn_all.shape[0])

        topk = int(tc["num_experts_per_tok"])
        n_exp = int(tc["n_routed_experts"])
        inter = int(tc["intermediate_size"])
        route_scale = float(tc["route_scale"])
        gate_cap = float(tc["mlp_gate_softcap"])
        up_cap = float(tc["mlp_up_softcap"])

        scores_raw = self._round_act(hn_all, "router") @ lw["r_w"].T
        hn_lin = self._round_act(hn_all, "expert")
        top_ids, top_wts = _route_topk_torch(scores_raw, lw["r_b"], topk=topk, route_scale=route_scale)
        if self.route_hook is not None:
            self.route_hook(l, scores_raw, top_ids)

        if expert_hook is not None:
            expert_hook(l, hn_all.cpu().numpy(), top_ids.cpu().numpy(), top_wts.cpu().numpy())

        per_exp = _group_routed_tokens_torch(top_ids, top_wts)
        moe_gpu = torch.zeros((total_t, h), dtype=torch.float32, device=dev)
        ep = f"model.llm.layers.{l}.mlp.experts"

        if exp_is_hrnax and not override_gu and not override_dn:
            gu_bits = lw.get("gu_bits", lw["exp_bits"])
            dn_bits = lw.get("dn_bits", lw["exp_bits"])
            hn_rot_all = full_row_rotate_torch(hn_all * lw["gu_su"].unsqueeze(0))
            if layer_act_f16:
                hn_rot_all = hn_rot_all.to(torch.float16).to(torch.float32)
            for e0 in range(0, n_exp, chunk_experts):
                e1 = min(e0 + chunk_experts, n_exp)
                active_in_chunk = [e for e in range(e0, e1) if e in per_exp]
                if not active_in_chunk:
                    continue
                if layer_resident:
                    idx_e = torch.tensor(active_in_chunk, device=dev, dtype=torch.long)
                    gu_wh_c = dequant_hrnax_torch(
                        lw["gu_w"][idx_e], lw["gu_s"][idx_e], bits=gu_bits, block_size=self.block_size, dtype=torch.float32
                    )
                    dn_wh_c = dequant_hrnax_torch(
                        lw["dn_w"][idx_e], lw["dn_s"][idx_e], bits=dn_bits, block_size=self.block_size, dtype=torch.float32
                    )
                    dn_su_t = lw["dn_su"][idx_e].to(torch.float32)
                    slot_map = {e: pos for pos, e in enumerate(active_in_chunk)}
                else:
                    gu_w_c = self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_w", e0, e1)
                    gu_s_c = self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_s", e0, e1)
                    dn_w_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_w", e0, e1)
                    dn_s_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_s", e0, e1)
                    dn_su_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_su", e0, e1)
                    gu_wh_c = dequant_hrnax_torch(
                        torch.from_numpy(gu_w_c).to(dev),
                        torch.from_numpy(gu_s_c).to(dev),
                        bits=gu_bits,
                        block_size=self.block_size,
                        dtype=torch.float32,
                    )
                    dn_wh_c = dequant_hrnax_torch(
                        torch.from_numpy(dn_w_c).to(dev),
                        torch.from_numpy(dn_s_c).to(dev),
                        bits=dn_bits,
                        block_size=self.block_size,
                        dtype=torch.float32,
                    )
                    dn_su_t = torch.from_numpy(dn_su_c).to(dev).to(torch.float32)
                    slot_map = {e: e - e0 for e in active_in_chunk}

                for e in active_in_chunk:
                    slot = slot_map[e]
                    idx_t, wts_t = per_exp[e]
                    if calib_stats is not None:
                        x_e_raw = hn_all[idx_t]
                        calib_stats.expert_hits[e] += int(x_e_raw.shape[0])
                        sq_g = (x_e_raw * x_e_raw).sum(dim=0, dtype=torch.float64)
                        if isinstance(calib_stats.gu_expert_sq, torch.Tensor):
                            calib_stats.gu_expert_sq[e].add_(sq_g)
                        else:
                            calib_stats.gu_expert_sq[e] += sq_g.cpu().numpy()
                        if calib_stats.gu_expert_h is not None:
                            h_g = x_e_raw.T @ x_e_raw
                            if isinstance(calib_stats.gu_expert_h, torch.Tensor):
                                calib_stats.gu_expert_h[e].add_(h_g)
                            else:
                                calib_stats.gu_expert_h[e] += h_g.cpu().numpy()
                    x_e_rot = hn_rot_all[idx_t]
                    gu_out = x_e_rot @ gu_wh_c[slot].T
                    g_e = gu_out[:, 0::2]
                    u_e = gu_out[:, 1::2]
                    mid_e = (
                        torch.tanh(g_e / gate_cap)
                        * gate_cap
                        * torch.sigmoid(g_e)
                        * torch.tanh(u_e / up_cap)
                        * up_cap
                    )
                    if calib_stats is not None:
                        hd_g = mid_e.T @ mid_e
                        sqd_g = (mid_e * mid_e).sum(dim=0, dtype=torch.float64)
                        if isinstance(calib_stats.down_expert_h, torch.Tensor):
                            calib_stats.down_expert_h[e].add_(hd_g)
                            calib_stats.down_expert_sq[e].add_(sqd_g)
                        else:
                            calib_stats.down_expert_h[e] += hd_g.cpu().numpy()
                            calib_stats.down_expert_sq[e] += sqd_g.cpu().numpy()
                    mid_rot = full_row_rotate_torch(mid_e * dn_su_t[slot].unsqueeze(0))
                    if layer_act_f16:
                        mid_rot = mid_rot.to(torch.float16).to(torch.float32)
                    dn_t = mid_rot @ dn_wh_c[slot].T
                    moe_gpu.index_add_(0, idx_t, dn_t * wts_t.unsqueeze(1))
        elif exp_is_hrnax and (override_gu != override_dn):
            # Mixed native/HR-NAX override (e.g. down_proj-only T8 sensitivity sweep).
            nat_runner = native_expert_override[0]
            nat_lw = nat_runner.layers_w[l]
            nat_resident = nat_runner.resident_experts
            gu_bits = lw.get("gu_bits", lw["exp_bits"])
            dn_bits = lw.get("dn_bits", lw["exp_bits"])
            hn_rot_all = None
            if not override_gu:
                hn_rot_all = full_row_rotate_torch(hn_all * lw["gu_su"].unsqueeze(0))
                if layer_act_f16:
                    hn_rot_all = hn_rot_all.to(torch.float16).to(torch.float32)
            for e0 in range(0, n_exp, chunk_experts):
                e1 = min(e0 + chunk_experts, n_exp)
                active_in_chunk = [e for e in range(e0, e1) if e in per_exp]
                if not active_in_chunk:
                    continue
                idx_e = torch.tensor(active_in_chunk, device=dev, dtype=torch.long)
                if override_gu:
                    if nat_resident:
                        gu_w_use = nat_runner._dequant_resident_native_experts(nat_lw, "w13", active_in_chunk)
                        gu_slot_map = {e: pos for pos, e in enumerate(active_in_chunk)}
                    else:
                        gu_w_use = dequantize_native_expert_chunk_torch(
                            nat_runner.store, l, "w13", e0, e1, h, inter, device=self.torch_device
                        )
                        gu_slot_map = {e: e - e0 for e in active_in_chunk}
                else:
                    if layer_resident:
                        gu_w_use = dequant_hrnax_torch(
                            lw["gu_w"][idx_e], lw["gu_s"][idx_e], bits=gu_bits, block_size=self.block_size, dtype=torch.float32
                        )
                        gu_slot_map = {e: pos for pos, e in enumerate(active_in_chunk)}
                    else:
                        gu_w_use = dequant_hrnax_torch(
                            torch.from_numpy(self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_w", e0, e1)).to(dev),
                            torch.from_numpy(self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_s", e0, e1)).to(dev),
                            bits=gu_bits,
                            block_size=self.block_size,
                            dtype=torch.float32,
                        )
                        gu_slot_map = {e: e - e0 for e in active_in_chunk}

                if override_dn:
                    if nat_resident:
                        dn_w_use = nat_runner._dequant_resident_native_experts(nat_lw, "w2", active_in_chunk)
                        dn_slot_map = {e: pos for pos, e in enumerate(active_in_chunk)}
                    else:
                        dn_w_use = dequantize_native_expert_chunk_torch(
                            nat_runner.store, l, "w2", e0, e1, h, inter, device=self.torch_device
                        )
                        dn_slot_map = {e: e - e0 for e in active_in_chunk}
                    dn_su_t = None
                else:
                    if layer_resident:
                        dn_w_use = dequant_hrnax_torch(
                            lw["dn_w"][idx_e], lw["dn_s"][idx_e], bits=dn_bits, block_size=self.block_size, dtype=torch.float32
                        )
                        dn_su_t = lw["dn_su"][idx_e].to(torch.float32)
                        dn_slot_map = {e: pos for pos, e in enumerate(active_in_chunk)}
                    else:
                        dn_w_use = dequant_hrnax_torch(
                            torch.from_numpy(self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_w", e0, e1)).to(dev),
                            torch.from_numpy(self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_s", e0, e1)).to(dev),
                            bits=dn_bits,
                            block_size=self.block_size,
                            dtype=torch.float32,
                        )
                        dn_su_t = torch.from_numpy(
                            self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_su", e0, e1)
                        ).to(dev).to(torch.float32)
                        dn_slot_map = {e: e - e0 for e in active_in_chunk}

                for e in active_in_chunk:
                    idx_t, wts_t = per_exp[e]
                    x_in_gu = hn_lin[idx_t] if override_gu else hn_rot_all[idx_t]
                    gu_out = x_in_gu @ gu_w_use[gu_slot_map[e]].T
                    g_e = gu_out[:, 0::2]
                    u_e = gu_out[:, 1::2]
                    mid_e = (
                        torch.tanh(g_e / gate_cap)
                        * gate_cap
                        * torch.sigmoid(g_e)
                        * torch.tanh(u_e / up_cap)
                        * up_cap
                    )
                    if override_dn:
                        dn_t = self._round_act(mid_e, "expert", idx=idx_t) @ dn_w_use[dn_slot_map[e]].T
                    else:
                        mid_rot = full_row_rotate_torch(mid_e * dn_su_t[dn_slot_map[e]].unsqueeze(0))
                        if layer_act_f16:
                            mid_rot = mid_rot.to(torch.float16).to(torch.float32)
                        dn_t = mid_rot @ dn_w_use[dn_slot_map[e]].T
                    moe_gpu.index_add_(0, idx_t, dn_t * wts_t.unsqueeze(1))
        else:
            nat_runner = native_expert_override[0] if (override_gu and override_dn) else self
            nat_lw = nat_runner.layers_w[l]
            nat_resident = nat_runner.resident_experts
            for e0 in range(0, n_exp, chunk_experts):
                e1 = min(e0 + chunk_experts, n_exp)
                active_in_chunk = [e for e in range(e0, e1) if e in per_exp]
                if not active_in_chunk:
                    continue
                if nat_resident:
                    w13_c = nat_runner._dequant_resident_native_experts(nat_lw, "w13", active_in_chunk)
                    w2_c = nat_runner._dequant_resident_native_experts(nat_lw, "w2", active_in_chunk)
                    slot_map = {e: pos for pos, e in enumerate(active_in_chunk)}
                else:
                    w13_c = dequantize_native_expert_chunk_torch(
                        nat_runner.store, l, "w13", e0, e1, h, inter, device=self.torch_device
                    )
                    w2_c = dequantize_native_expert_chunk_torch(
                        nat_runner.store, l, "w2", e0, e1, h, inter, device=self.torch_device
                    )
                    slot_map = {e: e - e0 for e in active_in_chunk}

                cb_x: Dict[int, Any] = {}
                cb_y: Dict[int, Any] = {}
                for e in active_in_chunk:
                    slot = slot_map[e]
                    idx_t, wts_t = per_exp[e]
                    x_e = hn_lin[idx_t]
                    if calib_stats is not None:
                        calib_stats.expert_hits[e] += int(x_e.shape[0])
                        sq_g = (x_e * x_e).sum(dim=0, dtype=torch.float64)
                        if isinstance(calib_stats.gu_expert_sq, torch.Tensor):
                            calib_stats.gu_expert_sq[e].add_(sq_g)
                        else:
                            calib_stats.gu_expert_sq[e] += sq_g.cpu().numpy()
                        if calib_stats.gu_expert_h is not None:
                            h_g = x_e.T @ x_e
                            if isinstance(calib_stats.gu_expert_h, torch.Tensor):
                                calib_stats.gu_expert_h[e].add_(h_g)
                            else:
                                calib_stats.gu_expert_h[e] += h_g.cpu().numpy()
                    gu_out = x_e @ w13_c[slot].T
                    g_e = gu_out[:, 0::2]
                    u_e = gu_out[:, 1::2]
                    mid_e = (
                        torch.tanh(g_e / gate_cap)
                        * gate_cap
                        * torch.sigmoid(g_e)
                        * torch.tanh(u_e / up_cap)
                        * up_cap
                    )
                    if calib_stats is not None:
                        hd_g = mid_e.T @ mid_e
                        sqd_g = (mid_e * mid_e).sum(dim=0, dtype=torch.float64)
                        if isinstance(calib_stats.down_expert_h, torch.Tensor):
                            calib_stats.down_expert_h[e].add_(hd_g)
                            calib_stats.down_expert_sq[e].add_(sqd_g)
                        else:
                            calib_stats.down_expert_h[e] += hd_g.cpu().numpy()
                            calib_stats.down_expert_sq[e] += sqd_g.cpu().numpy()
                    dn_t = self._round_act(mid_e, "expert", idx=idx_t) @ w2_c[slot].T
                    if expert_chunk_cb is not None:
                        cb_x[e] = x_e
                        cb_y[e] = dn_t
                    moe_gpu.index_add_(0, idx_t, dn_t * wts_t.unsqueeze(1))
                if expert_chunk_cb is not None:
                    expert_chunk_cb(l, e0, e1, active_in_chunk, cb_x, cb_y)

        moe_list = list(torch.split(moe_gpu, lens, dim=0))
        out_xs = [
            r_stream_list[b] + _static_conv_torch(moe_list[b], lw["mlp_sconv_w"])
            for b in range(n_seqs)
        ]
        return out_xs, new_blocks_list

    def forward_logits_batch(
        self,
        sequences: Sequence[Sequence[int]],
        calib_layers: Optional[Dict[int, LayerCalibStats]] = None,
        unembed_acc: Optional[Dict[str, Any]] = None,
        expert_hook: Optional[Callable[[int, Any, Any, Any], None]] = None,
        expert_chunk_cb: Optional[Callable[[int, int, int, List[int], Dict[int, Any], Dict[int, Any]], None]] = None,
        chunk_experts: int = 32,
        compute_logits: bool = True,
        return_unembed_hidden: bool = False,
        return_torch_hidden: bool = False,
        tap_visits: Optional[Sequence[int]] = None,
        return_taps: bool = False,
        native_expert_override: Optional[Tuple["FastInkling2GPU", Any]] = None,
        stop_after_visit: Optional[int] = None,
    ) -> Any:
        """Run full 48-visit Inkling 2 forward on GPU across a macro-batch of sequences."""
        import numpy as np
        import torch

        if not sequences:
            return ([], {}) if return_taps else []
        tc = self.tcfg
        lc = tc["loop_config"]
        core_start = int(lc["core_start"])
        eps = float(tc["rms_norm_eps"])
        n_seqs = len(sequences)
        tap_set = set(int(v) for v in tap_visits) if tap_visits else set()
        taps_out: Dict[int, List[Any]] = {}

        with torch.no_grad():
            tail_fp32 = getattr(self, "act_round_tail_fp32", None)
            if tail_fp32 is not None and getattr(self, "act_round", None) is not None:
                masks = []
                for seq in sequences:
                    ln = len(seq)
                    p_len = max(ln - int(tail_fp32), 0)
                    m_seq = torch.zeros(ln, dtype=torch.bool, device=self._dev)
                    if p_len > 0:
                        m_seq[:p_len] = True
                    masks.append(m_seq)
                self._act_round_mask = torch.cat(masks, dim=0)
            else:
                self._act_round_mask = None
            try:
                seq_xs = [self._embed_rows_gpu(seq) for seq in sequences]
                blocks_list: List[List[Any]] = [[] for _ in range(n_seqs)]
                prelude_xs: Optional[List[Any]] = None
                prelude_blocks_list: List[List[Any]] = []
                bank_blocks_list: List[List[Any]] = []
                bank_partials: List[Any] = []

                for _v_idx, layer, pass_idx in visit_schedule(tc):
                    if pass_idx == 0 and layer == core_start:
                        prelude_xs = [x.clone() for x in seq_xs]
                        prelude_blocks_list = [[blk.clone() for blk in blks] for blks in blocks_list]
                    if pass_idx is not None and pass_idx > 0 and layer == core_start:
                        bank_blocks_list = [
                            [blk.clone() for blk in blocks_list[b][len(prelude_blocks_list[b]) + 1 :]]
                            for b in range(n_seqs)
                        ]
                        bank_partials = [_rms_torch(seq_xs[b], RMS_EPS_UNWEIGHTED) for b in range(n_seqs)]
                        seq_xs = [x.clone() for x in prelude_xs]
                        blocks_list = [[blk.clone() for blk in blks] for blks in prelude_blocks_list]

                    messages_list = None
                    if pass_idx is not None and pass_idx > 0:
                        mq = self.msg_queries[layer - core_start]
                        messages_list = [
                            _depth_torch(bank_blocks_list[b], bank_partials[b], mq) for b in range(n_seqs)
                        ]

                    st = calib_layers.get(layer) if calib_layers is not None else None
                    seq_xs, blocks_list = self._run_layer_visit_batch_gpu(
                        layer,
                        seq_xs,
                        blocks_list,
                        messages_list,
                        calib_stats=st,
                        expert_hook=expert_hook,
                        expert_chunk_cb=expert_chunk_cb,
                        chunk_experts=chunk_experts,
                        native_expert_override=native_expert_override,
                    )
                    if tap_set and _v_idx in tap_set:
                        taps_out[_v_idx] = [x.clone() for x in seq_xs]
                    if stop_after_visit is not None and _v_idx >= stop_after_visit:
                        return ([], taps_out) if return_taps else []

                prelude_xs = None
                prelude_blocks_list.clear()
                bank_blocks_list.clear()
                bank_partials.clear()

                normed_list = []
                for b in range(n_seqs):
                    partial = _rms_torch(seq_xs[b], RMS_EPS_UNWEIGHTED)
                    fin = _depth_torch(blocks_list[b], partial, self.output_query)[:, 0, :]
                    normed_list.append(_rms_w_torch(fin, self.final_norm_w, eps))
                seq_xs.clear()
                blocks_list.clear()

                if unembed_acc is not None:
                    normed_all = torch.cat(normed_list, dim=0)
                    unembed_acc["h"] += (normed_all.T @ normed_all).to(torch.float64).cpu().numpy()
                    unembed_acc["sq"] += (normed_all * normed_all).sum(dim=0, dtype=torch.float64).cpu().numpy()
                    unembed_acc["tokens"] += int(normed_all.shape[0])
                    del normed_all

                if return_unembed_hidden:
                    if return_torch_hidden:
                        return (normed_list, taps_out) if return_taps else normed_list
                    np_normed = [x.cpu().numpy().astype(np.float32) for x in normed_list]
                    if return_taps:
                        np_taps = {v: [x.cpu().numpy().astype(np.float32) for x in xs] for v, xs in taps_out.items()}
                        return np_normed, np_taps
                    return np_normed

                if not compute_logits:
                    return []

                unembed_ctx = self.prepare_unembed()
                return [
                    self.project_unembed_logits_torch(normed_b, unembed_ctx).cpu().numpy().astype(np.float32)
                    for normed_b in normed_list
                ]
            finally:
                self._act_round_mask = None

    def generate_batch(
        self,
        prompts: Sequence[Sequence[int]],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        eos_token_ids: Sequence[int] = (200006,),
        seed: int = 0,
        chunk_experts: int = 32,
        return_final_logits: bool = False,
    ) -> List[List[int]]:
        """Exact batched KV-cached autoregressive generator matching `forward_logits_batch`.

        Supports arbitrary variable-length prompts in one batch (exact causal prefill per sequence,
        then synchronized batched 1-token decode across all active sequences with exact static/dynamic
        causal conv tails, sliding/full KV caches, relative bias, and 3x looped cross-pass state).
        """
        import torch

        if not prompts:
            return [] if not return_final_logits else ([], None)

        tc = self.tcfg
        lc = tc["loop_config"]
        core_start = int(lc["core_start"])
        h = int(tc["hidden_size"])
        hq = int(tc["num_attention_heads"])
        hkv = int(tc["num_key_value_heads"])
        hd = int(tc["head_dim"])
        kvw = hkv * hd
        d_rel = int(tc["d_rel"])
        ks = int(tc["sconv_kernel_size"])
        window = int(tc["sliding_window_size"])
        eps = float(tc["rms_norm_eps"])
        qk_clip = float(tc["qk_l2_clip_threshold"])
        rel_clip = float(tc["rel_l2_clip_threshold"])
        block_stride = int(tc["n_layers_per_attn_res_block"])
        topk_exp = int(tc["num_experts_per_tok"])
        n_exp = int(tc["n_routed_experts"])
        inter = int(tc["intermediate_size"])
        route_scale = float(tc["route_scale"])
        gate_cap = float(tc["mlp_gate_softcap"])
        up_cap = float(tc["mlp_up_softcap"])
        inv_sqrt_hd = 1.0 / math.sqrt(float(hd))
        group = hq // hkv

        dev = self._dev
        n_seqs = len(prompts)
        sched = visit_schedule(tc)
        n_visits = len(sched)
        max_prompt = max(len(p) for p in prompts)
        max_total = max_prompt + max_new_tokens + 1
        eos_set = set(int(x) for x in eos_token_ids)

        # Allocate per-visit KV caches and causal conv tails (`[B, ...]`).
        k_caches = [
            torch.zeros((n_seqs, hkv, max_total, hd), dtype=torch.float32, device=dev)
            for _ in range(n_visits)
        ]
        v_caches = [
            torch.zeros((n_seqs, hkv, max_total, hd), dtype=torch.float32, device=dev)
            for _ in range(n_visits)
        ]
        k_tails = [
            torch.zeros((n_seqs, ks - 1, kvw), dtype=torch.float32, device=dev)
            for _ in range(n_visits)
        ]
        v_tails = [
            torch.zeros((n_seqs, ks - 1, kvw), dtype=torch.float32, device=dev)
            for _ in range(n_visits)
        ]
        attn_tails = [
            torch.zeros((n_seqs, ks - 1, h), dtype=torch.float32, device=dev)
            for _ in range(n_visits)
        ]
        mlp_tails = [
            torch.zeros((n_seqs, ks - 1, h), dtype=torch.float32, device=dev)
            for _ in range(n_visits)
        ]

        def _save_tail(x_seq, tail_dst, b_idx: int) -> None:
            t_len = int(x_seq.shape[0])
            need = ks - 1
            if t_len >= need:
                tail_dst[b_idx].copy_(x_seq[-need:])
            elif t_len > 0:
                tail_dst[b_idx].zero_()
                tail_dst[b_idx, need - t_len :].copy_(x_seq)

        def _step_static_conv(x_t, tail_buf, active_idx, w_ck):
            # x_t: [B_act, C], tail_buf[active_idx]: [B_act, K-1, C]
            cur_tail = tail_buf[active_idx]
            win = torch.cat([cur_tail, x_t.unsqueeze(1)], dim=1)  # [B_act, K, C]
            acc = (win * w_ck.T.unsqueeze(0)).sum(dim=1)
            out = (acc + x_t) / math.sqrt(float(ks + 1))
            tail_buf[active_idx] = win[:, 1:, :]
            return out

        def _step_dynamic_conv(x_t, taps_t, tail_buf, active_idx, sw_kc):
            # x_t: [B_act, C], taps_t: [B_act, hkv*K], tail_buf[active_idx]: [B_act, K-1, C]
            cur_tail = tail_buf[active_idx]
            win = torch.cat([cur_tail, x_t.unsqueeze(1)], dim=1)  # [B_act, K, C] (oldest first)
            tp = taps_t.reshape(-1, hkv, ks)
            per = x_t.shape[-1] // hkv
            acc = torch.zeros_like(x_t)
            for lag in range(ks):
                dyn = tp[:, :, lag].repeat_interleave(per, dim=1)
                acc = acc + (sw_kc[lag].unsqueeze(0) + dyn) * win[:, ks - 1 - lag, :]
            out = (acc + x_t) / math.sqrt(float(2 * ks + 1))
            tail_buf[active_idx] = win[:, 1:, :]
            return out

        def _run_moe_gpu(l: int, hn_all):
            lw = self.layers_w[l]
            exp_is_hrnax = bool(lw.get("exp_is_hrnax", self.is_hrnax))
            layer_act_f16 = bool(lw.get("act_f16", self.act_f16))
            layer_resident = bool(lw.get("resident_override", self.resident_experts))
            scores_raw = hn_all @ lw["r_w"].T
            top_ids, top_wts = _route_topk_torch(scores_raw, lw["r_b"], topk=topk_exp, route_scale=route_scale)
            per_exp = _group_routed_tokens_torch(top_ids, top_wts)
            moe_gpu = torch.zeros((int(hn_all.shape[0]), h), dtype=torch.float32, device=dev)
            ep = f"model.llm.layers.{l}.mlp.experts"
            if exp_is_hrnax:
                gu_bits = lw.get("gu_bits", lw["exp_bits"])
                dn_bits = lw.get("dn_bits", lw["exp_bits"])
                hn_rot_all = full_row_rotate_torch(hn_all * lw["gu_su"].unsqueeze(0))
                if layer_act_f16:
                    hn_rot_all = hn_rot_all.to(torch.float16).to(torch.float32)
                for e0 in range(0, n_exp, chunk_experts):
                    e1 = min(e0 + chunk_experts, n_exp)
                    active_in_chunk = [e for e in range(e0, e1) if e in per_exp]
                    if not active_in_chunk:
                        continue
                    if layer_resident:
                        idx_e = torch.tensor(active_in_chunk, device=dev, dtype=torch.long)
                        gu_wh_c = dequant_hrnax_torch(
                            lw["gu_w"][idx_e], lw["gu_s"][idx_e], bits=gu_bits, block_size=self.block_size, dtype=torch.float32
                        )
                        dn_wh_c = dequant_hrnax_torch(
                            lw["dn_w"][idx_e], lw["dn_s"][idx_e], bits=dn_bits, block_size=self.block_size, dtype=torch.float32
                        )
                        dn_su_t = lw["dn_su"][idx_e].to(torch.float32)
                        slot_map = {e: pos for pos, e in enumerate(active_in_chunk)}
                    else:
                        gu_w_c = self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_w", e0, e1)
                        gu_s_c = self.store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_s", e0, e1)
                        dn_w_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_w", e0, e1)
                        dn_s_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_s", e0, e1)
                        dn_su_c = self.store.load_raw_slice_axis0_np(f"{ep}.down.hrq_su", e0, e1)
                        gu_wh_c = dequant_hrnax_torch(
                            torch.from_numpy(gu_w_c).to(dev),
                            torch.from_numpy(gu_s_c).to(dev),
                            bits=gu_bits,
                            block_size=self.block_size,
                            dtype=torch.float32,
                        )
                        dn_wh_c = dequant_hrnax_torch(
                            torch.from_numpy(dn_w_c).to(dev),
                            torch.from_numpy(dn_s_c).to(dev),
                            bits=dn_bits,
                            block_size=self.block_size,
                            dtype=torch.float32,
                        )
                        dn_su_t = torch.from_numpy(dn_su_c).to(dev).to(torch.float32)
                        slot_map = {e: e - e0 for e in active_in_chunk}
                    for e in active_in_chunk:
                        slot = slot_map[e]
                        idx_t, wts_t = per_exp[e]
                        gu_out = hn_rot_all[idx_t] @ gu_wh_c[slot].T
                        g_e, u_e = gu_out[:, 0::2], gu_out[:, 1::2]
                        mid_e = (
                            torch.tanh(g_e / gate_cap)
                            * gate_cap
                            * torch.sigmoid(g_e)
                            * torch.tanh(u_e / up_cap)
                            * up_cap
                        )
                        mid_rot = full_row_rotate_torch(mid_e * dn_su_t[slot].unsqueeze(0))
                        if layer_act_f16:
                            mid_rot = mid_rot.to(torch.float16).to(torch.float32)
                        dn_t = mid_rot @ dn_wh_c[slot].T
                        moe_gpu.index_add_(0, idx_t, dn_t * wts_t.unsqueeze(1))
            else:
                for e0 in range(0, n_exp, chunk_experts):
                    e1 = min(e0 + chunk_experts, n_exp)
                    active_in_chunk = [e for e in range(e0, e1) if e in per_exp]
                    if not active_in_chunk:
                        continue
                    if layer_resident:
                        w13_c = self._dequant_resident_native_experts(lw, "w13", active_in_chunk)
                        w2_c = self._dequant_resident_native_experts(lw, "w2", active_in_chunk)
                        slot_map = {e: pos for pos, e in enumerate(active_in_chunk)}
                    else:
                        w13_c = dequantize_native_expert_chunk_torch(
                            self.store, l, "w13", e0, e1, h, inter, device=self.torch_device
                        )
                        w2_c = dequantize_native_expert_chunk_torch(
                            self.store, l, "w2", e0, e1, h, inter, device=self.torch_device
                        )
                        slot_map = {e: e - e0 for e in active_in_chunk}
                    for e in active_in_chunk:
                        slot = slot_map[e]
                        idx_t, wts_t = per_exp[e]
                        gu_out = hn_all[idx_t] @ w13_c[slot].T
                        g_e, u_e = gu_out[:, 0::2], gu_out[:, 1::2]
                        mid_e = (
                            torch.tanh(g_e / gate_cap)
                            * gate_cap
                            * torch.sigmoid(g_e)
                            * torch.tanh(u_e / up_cap)
                            * up_cap
                        )
                        dn_t = mid_e @ w2_c[slot].T
                        moe_gpu.index_add_(0, idx_t, dn_t * wts_t.unsqueeze(1))
            return moe_gpu

        unembed_ctx = self.prepare_unembed()
        gen_rng = torch.Generator(device=dev)
        gen_rng.manual_seed(int(seed))

        def _sample_next(logits_2d):
            if temperature <= 0.0:
                return logits_2d.argmax(dim=-1)
            scaled = logits_2d / float(temperature)
            if top_k > 0 and top_k < scaled.shape[-1]:
                vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                thresh = vals[:, -1:].contiguous()
                scaled = scaled.masked_fill(scaled < thresh, float("-inf"))
            probs = torch.softmax(scaled, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                mask = (cum_p - sorted_p) > float(top_p)
                sorted_p = sorted_p.masked_fill(mask, 0.0)
                sorted_p = sorted_p / torch.clamp(sorted_p.sum(dim=-1, keepdim=True), min=1e-12)
                picked_pos = torch.multinomial(sorted_p, num_samples=1, generator=gen_rng)
                return torch.gather(sorted_idx, 1, picked_pos).squeeze(1)
            return torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(1)

        with torch.no_grad():
            # --- 1. Exact Prefill populating KV caches & conv tails ---
            lens = [len(p) for p in prompts]
            seq_xs = [self._embed_rows_gpu(p) for p in prompts]
            blocks_list: List[List[Any]] = [[] for _ in range(n_seqs)]
            prelude_xs = None
            prelude_blocks_list: List[List[Any]] = []
            bank_blocks_list: List[List[Any]] = []
            bank_partials: List[Any] = []

            for v_idx, l, pass_idx in sched:
                if pass_idx == 0 and l == core_start:
                    prelude_xs = [x.clone() for x in seq_xs]
                    prelude_blocks_list = [[blk.clone() for blk in blks] for blks in blocks_list]
                if pass_idx is not None and pass_idx > 0 and l == core_start:
                    bank_blocks_list = [
                        [blk.clone() for blk in blocks_list[b][len(prelude_blocks_list[b]) + 1 :]]
                        for b in range(n_seqs)
                    ]
                    bank_partials = [_rms_torch(seq_xs[b], RMS_EPS_UNWEIGHTED) for b in range(n_seqs)]
                    seq_xs = [x.clone() for x in prelude_xs]
                    blocks_list = [[blk.clone() for blk in blks] for blks in prelude_blocks_list]

                lw = self.layers_w[l]
                full = lw["full"]
                sliding = lw["sliding"]
                looped = lw["looped"]
                attn_is_hrnax = bool(lw.get("attn_is_hrnax", self.is_hrnax))
                layer_act_f16 = bool(lw.get("act_f16", self.act_f16))

                messages_list = None
                if pass_idx is not None and pass_idx > 0:
                    mq = self.msg_queries[l - core_start]
                    messages_list = [
                        _depth_torch(bank_blocks_list[b], bank_partials[b], mq) for b in range(n_seqs)
                    ]

                normed_list, q_n_list, k_n_list, v_n_list = [], [], [], []
                ctrl_qkv = lw.get("ctrl_qkv") if (messages_list is not None and looped) else None
                for b in range(n_seqs):
                    x_seq = seq_xs[b]
                    normed = _rms_torch(x_seq, RMS_EPS_UNWEIGHTED)
                    normed_list.append(normed)
                    if l == 0:
                        qkv = [x_seq, x_seq, x_seq]
                    else:
                        ain = _depth_torch(blocks_list[b], normed, lw["aq_2d"])
                        qkv = [ain[:, 0, :], ain[:, 0, :], ain[:, 0, :]] if sliding else [ain[:, 0, :], ain[:, 1, :], ain[:, 2, :]]
                    if ctrl_qkv is not None:
                        msg_b = messages_list[b]
                        qkv = [
                            _msg_gate_torch(dw, fw, gw, qkv[idx], msg_b[:, idx, :])
                            for idx, (dw, fw, gw) in enumerate(ctrl_qkv)
                        ]
                    if sliding:
                        nw = lw["attn_nw"]
                        q_n_list.append(_rms_w_torch(qkv[0], nw, eps))
                        k_n_list.append(_rms_w_torch(qkv[1], nw, eps))
                        v_n_list.append(_rms_w_torch(qkv[2], nw, eps))
                    else:
                        q_n_list.append(_rms_w_torch(qkv[0], lw["q_nw"], eps))
                        k_n_list.append(_rms_w_torch(qkv[1], lw["k_nw"], eps))
                        v_n_list.append(_rms_w_torch(qkv[2], lw["v_nw"], eps))

                q_n_all = torch.cat(q_n_list, dim=0)
                k_n_all = torch.cat(k_n_list, dim=0)
                v_n_all = torch.cat(v_n_list, dim=0)
                if attn_is_hrnax:
                    q_rot = full_row_rotate_torch(q_n_all * lw["su_q"].unsqueeze(0))
                    if layer_act_f16:
                        q_rot = q_rot.to(torch.float16).to(torch.float32)
                    if sliding and messages_list is None:
                        k_rot = v_rot = q_rot
                    else:
                        k_rot = full_row_rotate_torch(k_n_all * lw["su_k"].unsqueeze(0))
                        v_rot = full_row_rotate_torch(v_n_all * lw["su_v"].unsqueeze(0))
                        if layer_act_f16:
                            k_rot = k_rot.to(torch.float16).to(torch.float32)
                            v_rot = v_rot.to(torch.float16).to(torch.float32)
                    def _hp(xr, pn):
                        wh = dequant_hrnax_torch(lw[f"{pn}_w"], lw[f"{pn}_s"], bits=8, block_size=self.block_size, dtype=torch.float32)
                        return xr @ wh.T
                    qp_all, kp_all, vp_all, rp_all, gate_all = (
                        _hp(q_rot, "wq_du"), _hp(k_rot, "wk_dv"), _hp(v_rot, "wv_dv"), _hp(q_rot, "wr_du"), _hp(q_rot, "gate_attn")
                    )
                else:
                    qp_all = q_n_all @ lw["wq_du_w"].to(torch.float32).T
                    kp_all = k_n_all @ lw["wk_dv_w"].to(torch.float32).T
                    vp_all = v_n_all @ lw["wv_dv_w"].to(torch.float32).T
                    rp_all = q_n_all @ lw["wr_du_w"].to(torch.float32).T
                    gate_all = q_n_all @ lw["gate_attn_w"].to(torch.float32).T
                sink_all = q_n_all @ lw["sink_w"].T

                ktaps_list = list(torch.split(k_n_all @ lw["k_wp"].T, lens, dim=0)) if not sliding else None
                vtaps_list = list(torch.split(v_n_all @ lw["v_wp"].T, lens, dim=0)) if not sliding else None
                qp_list = list(torch.split(qp_all, lens, dim=0))
                kp_list = list(torch.split(kp_all, lens, dim=0))
                vp_list = list(torch.split(vp_all, lens, dim=0))
                rp_list = list(torch.split(rp_all, lens, dim=0))
                gate_list = list(torch.split(gate_all, lens, dim=0))
                sink_list = list(torch.split(sink_all, lens, dim=0))

                gated_list = []
                for b in range(n_seqs):
                    _save_tail(kp_list[b], k_tails[v_idx], b)
                    _save_tail(vp_list[b], v_tails[v_idx], b)
                    if sliding:
                        kc_b = _static_conv_torch(kp_list[b], lw["kw_sconv"])
                        vc_b = _static_conv_torch(vp_list[b], lw["vw_sconv"])
                    else:
                        kc_b = _dynamic_conv_torch(kp_list[b], ktaps_list[b], lw["ksw"], hkv)
                        vc_b = _dynamic_conv_torch(vp_list[b], vtaps_list[b], lw["vsw"], hkv)
                    t_b = lens[b]
                    k_h = _l2_clip_torch(kc_b.reshape(t_b, hkv, hd), None, qk_clip)
                    v_raw = vc_b.reshape(t_b, hkv, hd)
                    v_h = v_raw * torch.rsqrt((v_raw * v_raw).mean(dim=-1, keepdim=True) + eps)
                    k_caches[v_idx][b, :, :t_b, :] = k_h.transpose(0, 1)
                    v_caches[v_idx][b, :, :t_b, :] = v_h.transpose(0, 1)
                    gated_list.append(
                        self._attend_seq_gpu(
                            qp_list[b], kc_b, vc_b, rp_list[b], gate_list[b], sink_list[b],
                            lw["q_scale"], lw["rel_scale"], lw["rel_proj"], full=full,
                        )
                    )

                gated_all = torch.cat(gated_list, dim=0)
                if attn_is_hrnax:
                    g_rot = full_row_rotate_torch(gated_all * lw["su_o"].unsqueeze(0))
                    if layer_act_f16:
                        g_rot = g_rot.to(torch.float16).to(torch.float32)
                    wo_h = dequant_hrnax_torch(lw["wo_ud_w"], lw["wo_ud_s"], bits=8, block_size=self.block_size, dtype=torch.float32)
                    a_out_all = g_rot @ wo_h.T
                else:
                    a_out_all = gated_all @ lw["wo_ud_w"].to(torch.float32).T

                boundary = (l % block_stride) == 0
                a_out_list = list(torch.split(a_out_all, lens, dim=0))
                ctrl_mlp = lw.get("ctrl_mlp") if (messages_list is not None and looped) else None
                new_blocks_list, r_stream_list, hn_list = [], [], []
                for b in range(n_seqs):
                    _save_tail(a_out_list[b], attn_tails[v_idx], b)
                    a_conv = _static_conv_torch(a_out_list[b], lw["attn_sconv_w"])
                    blks = blocks_list[b] + [normed_list[b]] if boundary else blocks_list[b]
                    new_blocks_list.append(blks)
                    r_stream = a_conv if boundary else (seq_xs[b] + a_conv)
                    r_stream_list.append(r_stream)
                    nr = _rms_torch(r_stream, RMS_EPS_UNWEIGHTED)
                    h_mlp = _depth_torch(blks, nr, lw["mq_2d"])[:, 0, :]
                    if ctrl_mlp is not None:
                        h_mlp = _msg_gate_torch(ctrl_mlp[0], ctrl_mlp[1], ctrl_mlp[2], h_mlp, messages_list[b][:, 3, :])
                    hn_list.append(_rms_w_torch(h_mlp, lw["mlp_nw"], eps))

                hn_all = torch.cat(hn_list, dim=0)
                moe_gpu = _run_moe_gpu(l, hn_all)
                moe_list = list(torch.split(moe_gpu, lens, dim=0))
                seq_xs = []
                for b in range(n_seqs):
                    _save_tail(moe_list[b], mlp_tails[v_idx], b)
                    seq_xs.append(r_stream_list[b] + _static_conv_torch(moe_list[b], lw["mlp_sconv_w"]))
                blocks_list = new_blocks_list

            # First token logits from last prompt position of each sequence.
            last_h = torch.stack(
                [
                    _rms_w_torch(
                        _depth_torch(
                            [blk[-1:] for blk in blocks_list[b]],
                            _rms_torch(seq_xs[b][-1:], RMS_EPS_UNWEIGHTED),
                            self.output_query,
                        )[0, 0, :].unsqueeze(0),
                        self.final_norm_w,
                        eps,
                    )[0]
                    for b in range(n_seqs)
                ],
                dim=0,
            )
            cur_logits = self.project_unembed_logits_torch(last_h, unembed_ctx)
            generated: List[List[int]] = [[] for _ in range(n_seqs)]
            cur_pos = list(lens)
            active = [True] * n_seqs
            last_step_logits = cur_logits

            if max_new_tokens > 0:
                first_toks = _sample_next(cur_logits).cpu().tolist()
                next_tok_ids = list(first_toks)
                for b in range(n_seqs):
                    tid = int(first_toks[b])
                    generated[b].append(tid)
                    if tid in eos_set:
                        active[b] = False

            # --- 2. Synchronized Batched 1-Token KV-Cached Decode ---
            for _step in range(1, max_new_tokens):
                act_ids = [b for b in range(n_seqs) if active[b]]
                if not act_ids:
                    break
                act_t = torch.tensor(act_ids, device=dev, dtype=torch.long)
                b_act = len(act_ids)
                step_toks = [next_tok_ids[b] for b in act_ids]

                x_cur = self._embed_rows_gpu(step_toks)  # [B_act, H]
                blks_cur: List[Any] = []  # list of [B_act, H] block tensors
                prelude_x = None
                prelude_blks: List[Any] = []
                bank_blks: List[Any] = []
                bank_partial = None

                for v_idx, l, pass_idx in sched:
                    if pass_idx == 0 and l == core_start:
                        prelude_x = x_cur.clone()
                        prelude_blks = [blk.clone() for blk in blks_cur]
                    if pass_idx is not None and pass_idx > 0 and l == core_start:
                        bank_blks = [blk.clone() for blk in blks_cur[len(prelude_blks) + 1 :]]
                        bank_partial = _rms_torch(x_cur, RMS_EPS_UNWEIGHTED)
                        x_cur = prelude_x.clone()
                        blks_cur = [blk.clone() for blk in prelude_blks]

                    lw = self.layers_w[l]
                    full = lw["full"]
                    sliding = lw["sliding"]
                    looped = lw["looped"]
                    attn_is_hrnax = bool(lw.get("attn_is_hrnax", self.is_hrnax))
                    layer_act_f16 = bool(lw.get("act_f16", self.act_f16))

                    msgs = None
                    if pass_idx is not None and pass_idx > 0:
                        mq = self.msg_queries[l - core_start]
                        msgs = _depth_torch(bank_blks, bank_partial, mq)  # [B_act, 4, H]

                    normed = _rms_torch(x_cur, RMS_EPS_UNWEIGHTED)
                    if l == 0:
                        qkv = [x_cur, x_cur, x_cur]
                    else:
                        ain = _depth_torch(blks_cur, normed, lw["aq_2d"])
                        qkv = [ain[:, 0, :], ain[:, 0, :], ain[:, 0, :]] if sliding else [ain[:, 0, :], ain[:, 1, :], ain[:, 2, :]]
                    if msgs is not None and looped:
                        qkv = [
                            _msg_gate_torch(dw, fw, gw, qkv[idx], msgs[:, idx, :])
                            for idx, (dw, fw, gw) in enumerate(lw["ctrl_qkv"])
                        ]
                    if sliding:
                        nw = lw["attn_nw"]
                        q_n = _rms_w_torch(qkv[0], nw, eps)
                        k_n = _rms_w_torch(qkv[1], nw, eps)
                        v_n = _rms_w_torch(qkv[2], nw, eps)
                    else:
                        q_n = _rms_w_torch(qkv[0], lw["q_nw"], eps)
                        k_n = _rms_w_torch(qkv[1], lw["k_nw"], eps)
                        v_n = _rms_w_torch(qkv[2], lw["v_nw"], eps)

                    if attn_is_hrnax:
                        q_rot = full_row_rotate_torch(q_n * lw["su_q"].unsqueeze(0))
                        if layer_act_f16:
                            q_rot = q_rot.to(torch.float16).to(torch.float32)
                        if sliding and msgs is None:
                            k_rot = v_rot = q_rot
                        else:
                            k_rot = full_row_rotate_torch(k_n * lw["su_k"].unsqueeze(0))
                            v_rot = full_row_rotate_torch(v_n * lw["su_v"].unsqueeze(0))
                            if layer_act_f16:
                                k_rot = k_rot.to(torch.float16).to(torch.float32)
                                v_rot = v_rot.to(torch.float16).to(torch.float32)
                        def _hp1(xr, pn):
                            wh = dequant_hrnax_torch(lw[f"{pn}_w"], lw[f"{pn}_s"], bits=8, block_size=self.block_size, dtype=torch.float32)
                            return xr @ wh.T
                        qp, kp, vp, rp, gate = (
                            _hp1(q_rot, "wq_du"), _hp1(k_rot, "wk_dv"), _hp1(v_rot, "wv_dv"), _hp1(q_rot, "wr_du"), _hp1(q_rot, "gate_attn")
                        )
                    else:
                        qp = q_n @ lw["wq_du_w"].to(torch.float32).T
                        kp = k_n @ lw["wk_dv_w"].to(torch.float32).T
                        vp = v_n @ lw["wv_dv_w"].to(torch.float32).T
                        rp = q_n @ lw["wr_du_w"].to(torch.float32).T
                        gate = q_n @ lw["gate_attn_w"].to(torch.float32).T
                    sink = q_n @ lw["sink_w"].T

                    if sliding:
                        kc = _step_static_conv(kp, k_tails[v_idx], act_t, lw["kw_sconv"])
                        vc = _step_static_conv(vp, v_tails[v_idx], act_t, lw["vw_sconv"])
                    else:
                        ktaps = k_n @ lw["k_wp"].T
                        vtaps = v_n @ lw["v_wp"].T
                        kc = _step_dynamic_conv(kp, ktaps, k_tails[v_idx], act_t, lw["ksw"])
                        vc = _step_dynamic_conv(vp, vtaps, v_tails[v_idx], act_t, lw["vsw"])

                    q_h = _l2_clip_torch(qp.reshape(b_act, hq, hd), lw["q_scale"].unsqueeze(0), qk_clip)
                    k_h = _l2_clip_torch(kc.reshape(b_act, hkv, hd), None, qk_clip)
                    v_raw = vc.reshape(b_act, hkv, hd)
                    v_h = v_raw * torch.rsqrt((v_raw * v_raw).mean(dim=-1, keepdim=True) + eps)
                    r_h = _l2_clip_torch(rp.reshape(b_act, hq, d_rel), lw["rel_scale"].unsqueeze(0), rel_clip)

                    if full:
                        pos_t = torch.tensor([cur_pos[b] for b in act_ids], device=dev, dtype=torch.float32)
                        tau = 1.0 + float(tc["log_scaling_alpha"]) * torch.log(
                            torch.clamp((pos_t + 1.0) / float(tc["log_scaling_n_floor"]), min=1.0)
                        )
                        q_h = q_h * tau[:, None, None]
                        r_h = r_h * tau[:, None, None]

                    bias_tbl = torch.einsum("bhd,dr->bhr", r_h, lw["rel_proj"])
                    rlen = int(bias_tbl.shape[-1])
                    o_rows = []
                    for i_loc, b_orig in enumerate(act_ids):
                        pos_b = cur_pos[b_orig]
                        k_caches[v_idx][b_orig, :, pos_b, :] = k_h[i_loc]
                        v_caches[v_idx][b_orig, :, pos_b, :] = v_h[i_loc]
                        k0 = 0 if full else max(0, pos_b + 1 - window)
                        k1 = pos_b + 1
                        k_sl = k_caches[v_idx][b_orig, :, k0:k1, :].repeat_interleave(group, dim=0)
                        v_sl = v_caches[v_idx][b_orig, :, k0:k1, :].repeat_interleave(group, dim=0)
                        sc = torch.einsum("hd,hkd->hk", q_h[i_loc], k_sl) * inv_sqrt_hd
                        dist = torch.arange(k1 - 1 - k0, -1, -1, device=dev, dtype=torch.long)
                        in_r = dist < rlen
                        d_cl = dist.clamp(0, rlen - 1)
                        b_g = bias_tbl[i_loc][:, d_cl]
                        sc = sc + torch.where(in_r.unsqueeze(0), b_g, torch.zeros_like(b_g))
                        aug = torch.cat([sc, sink[i_loc].unsqueeze(-1)], dim=-1)
                        pr = torch.softmax(aug, dim=-1)[:, :-1]
                        oh = torch.einsum("hk,hkd->hd", pr, v_sl).reshape(hq * hd)
                        o_rows.append(oh)
                    gated = torch.stack(o_rows, dim=0) * torch.sigmoid(gate)

                    if attn_is_hrnax:
                        g_rot = full_row_rotate_torch(gated * lw["su_o"].unsqueeze(0))
                        if layer_act_f16:
                            g_rot = g_rot.to(torch.float16).to(torch.float32)
                        wo_h = dequant_hrnax_torch(lw["wo_ud_w"], lw["wo_ud_s"], bits=8, block_size=self.block_size, dtype=torch.float32)
                        a_out = g_rot @ wo_h.T
                    else:
                        a_out = gated @ lw["wo_ud_w"].to(torch.float32).T

                    boundary = (l % block_stride) == 0
                    a_conv = _step_static_conv(a_out, attn_tails[v_idx], act_t, lw["attn_sconv_w"])
                    if boundary:
                        blks_cur = blks_cur + [normed]
                        r_stream = a_conv
                    else:
                        r_stream = x_cur + a_conv
                    nr = _rms_torch(r_stream, RMS_EPS_UNWEIGHTED)
                    h_mlp = _depth_torch(blks_cur, nr, lw["mq_2d"])[:, 0, :]
                    if msgs is not None and looped:
                        cm = lw["ctrl_mlp"]
                        h_mlp = _msg_gate_torch(cm[0], cm[1], cm[2], h_mlp, msgs[:, 3, :])
                    hn = _rms_w_torch(h_mlp, lw["mlp_nw"], eps)
                    moe = _run_moe_gpu(l, hn)
                    x_cur = r_stream + _step_static_conv(moe, mlp_tails[v_idx], act_t, lw["mlp_sconv_w"])

                partial = _rms_torch(x_cur, RMS_EPS_UNWEIGHTED)
                fin = _depth_torch(blks_cur, partial, self.output_query)[:, 0, :]
                h_fin = _rms_w_torch(fin, self.final_norm_w, eps)
                step_logits = self.project_unembed_logits_torch(h_fin, unembed_ctx)
                last_step_logits = step_logits
                picked = _sample_next(step_logits).cpu().tolist()
                for i_loc, b_orig in enumerate(act_ids):
                    cur_pos[b_orig] += 1
                    tid = int(picked[i_loc])
                    generated[b_orig].append(tid)
                    next_tok_ids[b_orig] = tid
                    if tid in eos_set:
                        active[b_orig] = False

        if return_final_logits:
            return generated, last_step_logits
        return generated

    def forward_logits(
        self,
        token_ids: Sequence[int],
        calib_layers: Optional[Dict[int, LayerCalibStats]] = None,
        unembed_acc: Optional[Dict[str, Any]] = None,
        expert_hook: Optional[Callable[[int, Any, Any, Any], None]] = None,
        chunk_experts: int = 32,
    ):
        return self.forward_logits_batch(
            [token_ids],
            calib_layers=calib_layers,
            unembed_acc=unembed_acc,
            expert_hook=expert_hook,
            chunk_experts=chunk_experts,
        )[0]


# ---------------------------------------------------------------------------
# Calibration entry points
# ---------------------------------------------------------------------------


def load_token_sequences(
    tokens_path: Optional[str],
    vocab_size: int,
    n_seqs: int = 8,
    seq_len: int = 16,
    seed: int = 0xCA11_B001,
) -> List[List[int]]:
    """Load pre-tokenized JSONL (`{"input_ids": [...]}` or raw list) or synthesize deterministic sequences."""
    if tokens_path is not None:
        seqs: List[List[int]] = []
        with open(tokens_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                ids = obj["input_ids"] if isinstance(obj, dict) else obj
                ids = [int(t) % vocab_size for t in ids[:seq_len]]
                if ids:
                    seqs.append(ids)
                if len(seqs) >= n_seqs:
                    break
        if not seqs:
            raise ValueError(f"no token sequences loaded from {tokens_path}")
        return seqs

    from .rotation import SplitMix64

    rng = SplitMix64(seed)
    return [[int(rng.next_u64() % vocab_size) for _ in range(seq_len)] for _ in range(n_seqs)]


def calibrate_checkpoint_np(
    checkpoint_dir: str,
    sequences: Sequence[Sequence[int]],
    per_expert_gu_hessian: bool = True,
    max_gu_expert_bytes_per_layer: int = 512 * 1024 * 1024,
    min_expert_hits: int = 64,
    batch_seqs: int = 64,
    chunk_experts: int = 32,
    torch_device: Optional[str] = None,
) -> CalibrationResult:
    """Run visit-by-visit macro-batched Inkling 2 calibration over `sequences`."""
    import numpy as np

    if batch_seqs < 1:
        raise ValueError(f"batch_seqs must be >= 1, got {batch_seqs}")

    if torch_device is not None:
        runner_ctx = FastInkling2GPU(
            checkpoint_dir, act_f16=False, torch_device=torch_device, load_unembed=False
        )
    else:
        runner_ctx = Inkling2ForwardNP(checkpoint_dir, act_f16=False, torch_device=None)

    with runner_ctx as runner:
        tc = runner.tcfg
        n_layers = int(tc["num_hidden_layers"])
        h = int(tc["hidden_size"])
        qw = int(tc["num_attention_heads"]) * int(tc["head_dim"])
        n_exp = int(tc["n_routed_experts"])
        inter = int(tc["intermediate_size"])

        gu_exp_bytes = n_exp * h * h * 4
        use_per_exp_gu = per_expert_gu_hessian and (gu_exp_bytes <= max_gu_expert_bytes_per_layer)

        layers: Dict[int, LayerCalibStats] = {}
        for l in range(n_layers):
            full = is_full_layer(tc, l)
            grps = ("q_in", "k_in", "v_in") if full else ("in",)
            layers[l] = LayerCalibStats(
                layer=l,
                is_full=full,
                attn_h={g: np.zeros((h, h), dtype=np.float64) for g in grps},
                attn_sq={g: np.zeros(h, dtype=np.float64) for g in grps},
                attn_tokens={g: 0 for g in grps},
                wo_h=np.zeros((qw, qw), dtype=np.float64),
                wo_sq=np.zeros(qw, dtype=np.float64),
                wo_tokens=0,
                gu_layer_h=np.zeros((h, h), dtype=np.float64),
                gu_layer_sq=np.zeros(h, dtype=np.float64),
                gu_layer_tokens=0,
                gu_expert_h=(
                    np.zeros((n_exp, h, h), dtype=np.float32) if use_per_exp_gu else None
                ),
                gu_expert_sq=np.zeros((n_exp, h), dtype=np.float64),
                down_expert_h=np.zeros((n_exp, inter, inter), dtype=np.float32),
                down_expert_sq=np.zeros((n_exp, inter), dtype=np.float64),
                expert_hits=np.zeros(n_exp, dtype=np.int64),
            )

        unembed_acc = {
            "h": np.zeros((h, h), dtype=np.float64),
            "sq": np.zeros(h, dtype=np.float64),
            "tokens": 0,
        }

        n_batches = (len(sequences) + batch_seqs - 1) // batch_seqs
        tok_done = 0
        for b_idx, b0 in enumerate(range(0, len(sequences), batch_seqs), start=1):
            batch = sequences[b0 : b0 + batch_seqs]
            t_b0 = time.monotonic()
            runner.forward_logits_batch(
                batch,
                calib_layers=layers,
                unembed_acc=unembed_acc,
                chunk_experts=chunk_experts,
                compute_logits=False,
            )
            tok_done += sum(len(s) for s in batch)
            print(
                f"[calib] batch {b_idx}/{n_batches} ({min(b0 + len(batch), len(sequences))}/{len(sequences)} seqs, "
                f"{tok_done} toks) in {time.monotonic() - t_b0:.1f}s",
                flush=True,
            )

        per_layer_cov = {}
        for l in range(n_layers):
            hits = layers[l].expert_hits
            fmt = (
                runner.layer_formats[l]
                if hasattr(runner, "layer_formats")
                else detect_expert_format(runner.store, l, h)
            )
            per_layer_cov[str(l)] = {
                "source_format": fmt,
                "min_hits": int(np.min(hits)),
                "median_hits": float(np.median(hits)),
                "max_hits": int(np.max(hits)),
                "below_min_hits": int(np.sum(hits < min_expert_hits)),
                "hits_per_expert": [int(v) for v in hits.tolist()],
            }

        coverage = {
            "num_sequences": len(sequences),
            "batch_seqs": batch_seqs,
            "total_tokens": sum(len(s) for s in sequences),
            "per_expert_gu_hessian": use_per_exp_gu,
            "gu_hessian_mode": "exact_per_expert" if use_per_exp_gu else "diag_rescaled_psd",
            "min_expert_hits_threshold": min_expert_hits,
            "layers": per_layer_cov,
        }
        return CalibrationResult(
            layers=layers,
            unembed_h=unembed_acc["h"] / float(max(unembed_acc["tokens"], 1)),
            unembed_sq=unembed_acc["sq"],
            unembed_tokens=int(unembed_acc["tokens"]),
            coverage=coverage,
        )


def calibrate_checkpoint_torch(
    checkpoint_dir: str,
    sequences: Sequence[Sequence[int]],
    device: str = "cuda",
    per_expert_gu_hessian: bool = True,
    max_gu_expert_bytes_per_layer: int = 512 * 1024 * 1024,
    min_expert_hits: int = 64,
    batch_seqs: int = 64,
    chunk_experts: int = 32,
) -> CalibrationResult:
    """PyTorch GPU/CPU accelerated macro-batched calibration pass (Colab H100 / A100 / RTX 3090)."""
    import torch

    dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    return calibrate_checkpoint_np(
        checkpoint_dir=checkpoint_dir,
        sequences=sequences,
        per_expert_gu_hessian=per_expert_gu_hessian,
        max_gu_expert_bytes_per_layer=max_gu_expert_bytes_per_layer,
        min_expert_hits=min_expert_hits,
        batch_seqs=batch_seqs,
        chunk_experts=chunk_experts,
        torch_device=dev,
    )
