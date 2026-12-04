"""Clean-room Qwen4-35B-A3B streaming source loader, shard diet planner, and PyTorch forward engine.

Designed for Colab Pro G4 (96 GB Blackwell / 176 GiB RAM / 236 GiB SSD) 2-phase SSD-diet cooking:
- Phase 0 downloads ONLY the 11 PLE shards + shard 33 (~38.15 GiB) via `select_ple_shards`.
- Phase 1+ downloads ONLY the 22 text-core shards (~65.3 GiB) via `select_text_core_shards`.
- Exact `NextAttnHcMixed` DFlash2 tap capture records `layers[l].attn_hyper_connection.x_in` for
  `l in (20, 24, 28, 32, 36)` (tap IDs `(19, 23, 27, 31, 35)`), matching `crates/model-qwen4/src/layer.rs`.
- Public Hugging Face downloads ALWAYS default to `token=False`.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .qwen4_pack_ple import (
    DTYPE_SIZES,
    SafetensorsHeader,
    _match_hash_buffer,
    _match_ple_weight,
    decode_float_chunk_to_f32_numpy,
    decode_float_chunk_to_f32_python,
    read_safetensors_header,
)

DEFAULT_QWEN4_REPO_ID = "Qwen/Qwen4-35B-A3B"
DEFAULT_QWEN4_DFLASH2_TAP_IDS: Tuple[int, ...] = (19, 23, 27, 31, 35)
# Exact NextAttnHcMixed capture layers (tap_id + 1), verified against crates/model-qwen4/src/layer.rs:108-126.
NEXT_ATTN_HC_MIXED_LAYERS: Tuple[int, ...] = (20, 24, 28, 32, 36)
QWEN4_SPECIAL_TOKEN_START = 248_044
QWEN4_VOCAB_SIZE = 248_320

_LAYER_RE = re.compile(r"^(?:model\.language_model\.|language_model\.model\.|model\.)layers\.(\d+)\.(.+)$")


def next_attn_hc_mixed_layers(tap_ids: Sequence[int] = DEFAULT_QWEN4_DFLASH2_TAP_IDS) -> Tuple[int, ...]:
    """Map DFlash2 tap IDs (e.g. 19,23,27,31,35) to exact NextAttnHcMixed capture layers (20,24,28,32,36)."""
    return tuple(int(t) + 1 for t in tap_ids)


@dataclass(frozen=True)
class Qwen4TextConfig:
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    full_attention_interval: int = 4
    vocab_size: int = 248_320
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    hc_count: int = 4
    hc_lowrank: int = 256
    rms_norm_eps: float = 1e-6
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_topk: int = 2048
    ple_layer_idx: Optional[int] = 1
    ple_embed_dim: int = 2048
    ple_ngram_size: int = 3
    ple_heads_per_ngram: int = 8
    ple_ngram_vocab_size_base: int = 10_000_000
    ple_conv_kernel_size: int = 4
    ple_conv_dilation: int = 2
    ple_seed: int = 1234
    eos_token_id: int = 248_044

    @property
    def hc_width(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def linear_conv_dim(self) -> int:
        return (
            2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
        )

    @property
    def linear_v_total(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    def is_qsa(self, layer_idx: int) -> bool:
        return self.full_attention_interval > 0 and ((layer_idx + 1) % self.full_attention_interval == 0)

    @classmethod
    def tiny(cls) -> "Qwen4TextConfig":
        """Compact 4-layer Qwen4 geometry aligned to 128 matching `hrnax_ref::Qwen4Arch::tiny`."""
        return cls(
            hidden_size=256,
            num_hidden_layers=4,
            full_attention_interval=4,
            vocab_size=256,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            hc_count=4,
            hc_lowrank=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_conv_kernel_dim=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=32,
            indexer_topk=64,
            ple_layer_idx=1,
            ple_embed_dim=256,
            ple_ngram_size=3,
            ple_heads_per_ngram=2,
            ple_ngram_vocab_size_base=64,
            ple_conv_kernel_size=4,
            ple_conv_dilation=2,
            ple_seed=1234,
            eos_token_id=2,
        )

    @classmethod
    def from_hf_config(cls, raw: Dict[str, Any]) -> "Qwen4TextConfig":
        tc = raw.get("text_config", raw)
        ple_layers = tc.get("ple_layers") or ([1] if tc.get("ple_ngram_size") else [1])
        ple_idx = int(ple_layers[0]) if ple_layers else None
        eos = raw.get("eos_token_id", tc.get("eos_token_id", 248_044))
        if isinstance(eos, list):
            eos = int(eos[0]) if eos else 248_044
        return cls(
            hidden_size=int(tc.get("hidden_size", 2048)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 40)),
            full_attention_interval=int(tc.get("full_attention_interval", 4)),
            vocab_size=int(tc.get("vocab_size", 248_320)),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
            hc_count=int(tc.get("hc_count", tc.get("mhc_n", 4))),
            hc_lowrank=int(tc.get("hc_lowrank", tc.get("mhc_lowrank", 256))),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            rope_theta=float(tc.get("rope_theta", 10_000_000.0)),
            partial_rotary_factor=float(tc.get("partial_rotary_factor", 0.25)),
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_topk=int(tc.get("indexer_topk", 2048)),
            ple_layer_idx=ple_idx,
            ple_embed_dim=int(tc.get("ple_embed_dim", tc.get("hidden_size", 2048))),
            ple_ngram_size=int(tc.get("ple_ngram_size", 3)),
            ple_heads_per_ngram=int(tc.get("ple_heads_per_ngram", 8)),
            ple_ngram_vocab_size_base=int(tc.get("ple_ngram_vocab_size_base", 10_000_000)),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            ple_conv_dilation=int(tc.get("ple_conv_dilation", 2)),
            ple_seed=int(tc.get("ple_seed", 1234)),
            eos_token_id=int(eos),
        )


def _is_vision_tensor(name: str) -> bool:
    return (
        name.startswith("model.visual.")
        or name.startswith("visual.")
        or name.startswith("vision_tower.")
        or name.startswith("model.vision_tower.")
    )


def select_ple_shards(index_obj: Dict[str, Any]) -> List[str]:
    """Return sorted shard filenames containing ONLY PLE n-gram tables and I64 hash buffers (Phase 0)."""
    weight_map = index_obj.get("weight_map", {})
    shards = {
        str(fname)
        for tname, fname in weight_map.items()
        if _match_ple_weight(tname) is not None or _match_hash_buffer(tname) is not None
    }
    return sorted(shards)


def select_text_core_shards(index_obj: Dict[str, Any], include_vision: bool = False) -> List[str]:
    """Return sorted shard filenames containing ONLY text-core weights (skipping PLE tables & optionally ViT)."""
    weight_map = index_obj.get("weight_map", {})
    shards = set()
    for tname, fname in weight_map.items():
        if _match_ple_weight(tname) is not None:
            continue
        if not include_vision and _is_vision_tensor(tname):
            continue
        shards.add(str(fname))
    return sorted(shards)


def interleave_gate_up_rows_np(w: Any) -> Any:
    """Convert HF chunked `[..., 2*I, H]` (`[gate_0..I-1, up_0..I-1]`) -> interleaved `[gate_0, up_0, ...]`.

    Matches `crates/hrnax-kernels/msl/mid_softcap_hfull.metal` (even=gate, odd=up).
    """
    import numpy as np

    arr = np.asarray(w)
    if arr.ndim not in (2, 3):
        raise ValueError(f"expected 2D or 3D gate_up array, got shape {arr.shape}")
    n2 = arr.shape[-2]
    if n2 % 2 != 0:
        raise ValueError(f"gate_up out_features must be even, got {n2}")
    inter = n2 // 2
    if arr.ndim == 2:
        g = arr[:inter, :]
        u = arr[inter:, :]
        out = np.empty_like(arr)
        out[0::2, :] = g
        out[1::2, :] = u
        return out
    g = arr[:, :inter, :]
    u = arr[:, inter:, :]
    out = np.empty_like(arr)
    out[:, 0::2, :] = g
    out[:, 1::2, :] = u
    return out


def deinterleave_gate_up_rows_np(w: Any) -> Any:
    """Inverse of `interleave_gate_up_rows_np`: interleaved `[gate_0, up_0, ...]` -> chunked `[gate, up]`."""
    import numpy as np

    arr = np.asarray(w)
    if arr.ndim == 2:
        return np.concatenate([arr[0::2, :], arr[1::2, :]], axis=0)
    if arr.ndim == 3:
        return np.concatenate([arr[:, 0::2, :], arr[:, 1::2, :]], axis=1)
    raise ValueError(f"expected 2D or 3D gate_up array, got shape {arr.shape}")


class StreamingQwen4Source:
    """Header-only streaming safetensors reader for Qwen4-35B-A3B snapshots (1 layer at a time)."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        cfg_path = self.root / "config.json"
        if cfg_path.is_file():
            self.raw_config = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            self.raw_config = {}
        self.config = Qwen4TextConfig.from_hf_config(self.raw_config)
        self._headers: Dict[Path, SafetensorsHeader] = {}
        self._weight_map: Dict[str, Path] = {}

        idx_path = self.root / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            for tname, fname in idx.get("weight_map", {}).items():
                self._weight_map[str(tname)] = self.root / str(fname)
        else:
            for sf in sorted(self.root.glob("*.safetensors")):
                hdr = read_safetensors_header(sf)
                self._headers[sf] = hdr
                for tname in hdr.tensors:
                    self._weight_map[tname] = sf

    @property
    def tensor_names(self) -> List[str]:
        return sorted(self._weight_map.keys())

    def has_tensor(self, name: str) -> bool:
        return name in self._weight_map

    def _header_for(self, path: Path) -> SafetensorsHeader:
        if path not in self._headers:
            self._headers[path] = read_safetensors_header(path)
        return self._headers[path]

    def tensor_info(self, name: str) -> Tuple[str, Tuple[int, ...], int]:
        path = self._weight_map[name]
        entry = self._header_for(path).tensors[name]
        return entry.dtype, entry.shape, entry.nbytes

    def read_raw(self, name: str) -> Tuple[str, Tuple[int, ...], bytes]:
        path = self._weight_map[name]
        hdr = self._header_for(path)
        entry = hdr.tensors[name]
        with path.open("rb") as fp:
            fp.seek(hdr.data_start + entry.begin)
            raw = fp.read(entry.nbytes)
        if len(raw) != entry.nbytes:
            raise IOError(f"{path}: short read on {name!r}: {len(raw)} != {entry.nbytes}")
        return entry.dtype, entry.shape, raw

    def read_f32_numpy(self, name: str) -> Any:
        import numpy as np

        dtype, shape, raw = self.read_raw(name)
        if dtype in ("BF16", "F16", "F32"):
            n = 1
            for d in shape:
                n *= d
            arr = decode_float_chunk_to_f32_numpy(raw, dtype, 1, n)
            return arr.reshape(shape)
        if dtype == "I64":
            return np.frombuffer(raw, dtype="<i8").reshape(shape).copy()
        if dtype == "I8":
            return np.frombuffer(raw, dtype="<i1").reshape(shape).copy()
        if dtype == "U8":
            return np.frombuffer(raw, dtype="<u1").reshape(shape).copy()
        raise ValueError(f"unsupported dtype {dtype} for {name!r}")

    def layer_tensor_names(self, layer_idx: int) -> List[str]:
        out: List[str] = []
        for tname in self._weight_map:
            m = _LAYER_RE.match(tname)
            if m and int(m.group(1)) == layer_idx:
                out.append(tname)
        return sorted(out)

    def read_layer_torch(self, layer_idx: int, device: str = "cpu") -> Dict[str, Any]:
        """Stream all tensors belonging to one transformer layer (skipping PLE tables) to PyTorch."""
        import torch

        out: Dict[str, Any] = {}
        for tname in self.layer_tensor_names(layer_idx):
            if _match_ple_weight(tname) is not None or _match_hash_buffer(tname) is not None:
                continue
            dtype, shape, raw = self.read_raw(tname)
            if dtype == "BF16":
                t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
            elif dtype == "F16":
                t = torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(shape)
            elif dtype == "F32":
                t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape)
            elif dtype == "I64":
                t = torch.frombuffer(bytearray(raw), dtype=torch.int64).reshape(shape)
            else:
                raise ValueError(f"unsupported layer tensor dtype {dtype} on {tname!r}")
            out[tname] = t.to(device=device, copy=True)
        return out


# ---------------------------------------------------------------------------
# Clean-room PyTorch Qwen4 text-core reference helpers (used on Colab Pro G4)
# ---------------------------------------------------------------------------


def grouped_rmsnorm_plus1_torch(x: Any, weight: Any, num_groups: int, eps: float = 1e-6) -> Any:
    """Qwen4 Hyper-Connection / PLE grouped RMSNorm with `(1.0 + weight)` parameterization."""
    import torch

    orig_dtype = x.dtype
    *lead, width = x.shape
    group_dim = width // num_groups
    xf = x.float().reshape(*lead, num_groups, group_dim)
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    wf = (1.0 + weight.float()).reshape(num_groups, group_dim)
    return (xf * rms * wf).reshape(*lead, width).to(orig_dtype)


def hc_pre_block_torch(
    h: Any,
    hc_norm_w: Any,
    mix_down_w: Any,
    mix_up_w: Any,
    inject_w: Optional[Any],
    hc_count: int,
    eps: float = 1e-6,
) -> Tuple[Any, Optional[Any]]:
    """Pre-block 4-stream Hyper-Connection mixer returning `(x_in [..., H], inj [..., hc_count] | None)`.

    Matches `crates/model-qwen4/src/hc.rs` and `layer.rs`:
    `x_in` at `layers[l].attn_hyper_connection` for `l in (20, 24, 28, 32, 36)` is the exact
    `NextAttnHcMixed` DFlash2 tap state!
    """
    import torch
    import torch.nn.functional as F

    normed = grouped_rmsnorm_plus1_torch(h, hc_norm_w, hc_count, eps=eps)
    # Mix residual streams via low-rank projection.
    mixed_full = F.linear(F.linear(normed, mix_down_w), mix_up_w)
    *lead, hc_w = mixed_full.shape
    hidden = hc_w // hc_count
    # Collapse streams into single hidden vector x_in [..., hidden].
    x_in = mixed_full.reshape(*lead, hc_count, hidden).mean(dim=-2)
    inj = F.linear(normed, inject_w) if inject_w is not None else None
    return x_in, inj


def hc_writeback_torch(h: Any, block_out: Any, inj: Any, hc_count: int) -> Any:
    """Broadcast-inject `block_out [..., H]` into 4-stream residual `h [..., hc_count * H]`."""
    *lead, hc_w = h.shape
    hidden = hc_w // hc_count
    h_streams = h.reshape(*lead, hc_count, hidden)
    delta = inj.unsqueeze(-1).to(block_out.dtype) * block_out.unsqueeze(-2)
    return (h_streams + delta.to(h.dtype)).reshape(*lead, hc_w)


def swiglu_clamped_f16_torch(gate: Any, up: Any, clamp_max: float = 65504.0) -> Any:
    """Exact Qwen4 SwiGLU with FP16 overflow guard matching `mid_softcap_hfull.metal`."""
    import torch
    import torch.nn.functional as F

    act = F.silu(gate.float()) * up.float()
    return torch.clamp(act, min=-clamp_max, max=clamp_max)
