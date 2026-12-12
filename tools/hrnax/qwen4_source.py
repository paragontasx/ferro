"""Clean-room Qwen4-35B-A3B streaming source loader, shard diet planner, and PyTorch forward engine.

Designed for Colab Pro G4 (96 GB Blackwell / 176 GiB RAM / 236 GiB SSD) 2-phase SSD-diet cooking:
- Phase 0 downloads ONLY the 11 PLE shards + shard 33 (`token=False`, ~38.15 GiB) via
  `select_ple_shards`, gathers exact Layer-1 BF16 & Q8 PLE outputs to Drive, and deletes ONLY
  `select_ple_only_cleanup_shards` (shards 01..10, ~35.8 GiB), keeping shared shards 11 & 33.
- Phase 1+ downloads ONLY the remaining 21 text-core shards (~61.8 GiB) via `select_text_core_shards`.
- Exact clean-room PyTorch `Qwen4TextModel` matches Ferro's verified M5 Max Metal kernels
  (`crates/model-qwen4/msl/qwen4_{hc,ple,deltanet,qsa,moe}.metal`) bit-for-bit in architecture:
    * 4-stream Hyper-Connections: grouped `(1+w)` RMSNorm -> `silu(down / hc)` -> `up` ->
      `mean_s(sigmoid(up) * h_n)` -> writeback `h += out * 2 * sigmoid(inj / hc)`.
    * Layer-1 PLE: `key_proj`, `value_proj`, grouped `(1+w)` `norm_key`/`norm_query`, signed-sqrt
      dot gate `gv`, grouped `(1+w)` `norm_conv`, dilated causal depthwise conv1d (`k=4, d=3`) + SiLU.
    * Gated DeltaNet (30L): causal depthwise conv1d (`k=4`) + SiLU -> FP32 L2-norm + `q/sqrt(128)`
      -> FP32 WY-chunked delta recurrence (exact match to step-by-step recurrence) -> gated RMSNorm
      (NO `+1.0`, `output_gate_type="sigmoid"`) -> `out_proj`.
    * QSA full attention (10L): per-head `[Q, gate]` split -> `(1+w)` `q_norm`/`k_norm` -> partial
      NeoX RoPE (`rdim=64, theta=1e7`) -> causal GQA -> `sigmoid(gate)` -> `o_proj`.
    * Sparse MoE (40L): FP32 softmax -> top-8 renorm -> chunked `[gate, up]` SwiGLU -> `down` +
      `sigmoid(shared_expert_gate(x)) * shared_expert(x)`.
    * Exact `NextAttnHcMixed` DFlash2 tap capture at `layers[l].attn_hyper_connection.x_in` for
      `l in (20, 24, 28, 32, 36)` (tap IDs `(19, 23, 27, 31, 35)`).
- Public Hugging Face downloads ALWAYS default to `token=False`.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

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
    norm_topk_prob: bool = True
    hc_count: int = 4
    hc_lowrank: int = 256
    rms_norm_eps: float = 1e-6
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"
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
    ple_conv_dilation: int = 3
    ple_seed: int = 1234
    eos_token_id: int = 248_044
    layer_types: Optional[Tuple[str, ...]] = None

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

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    def is_qsa(self, layer_idx: int) -> bool:
        if self.layer_types is not None and 0 <= layer_idx < len(self.layer_types):
            return self.layer_types[layer_idx] == "full_attention"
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
            norm_topk_prob=True,
            hc_count=4,
            hc_lowrank=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_conv_kernel_dim=4,
            output_gate_type="sigmoid",
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            rope_theta=10_000.0,
            partial_rotary_factor=0.25,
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
            ple_conv_dilation=3,
            ple_seed=1234,
            eos_token_id=2,
        )

    @classmethod
    def from_hf_config(cls, raw: Dict[str, Any]) -> "Qwen4TextConfig":
        tc = raw.get("text_config", raw)
        # Official HF config.json uses 1-indexed `ple_layer_ids: [2]` -> 0-indexed layer 1
        # (verified against crates/model-qwen4/src/config.rs:247-251).
        ple_idx: Optional[int]
        if "ple_layer_ids" in tc:
            ids = tc.get("ple_layer_ids") or []
            ple_idx = (int(ids[0]) - 1) if ids else None
        elif "ple_layers" in tc:
            ids = tc.get("ple_layers") or []
            ple_idx = int(ids[0]) if ids else None
        else:
            ple_idx = 1

        # Match crates/model-qwen4/src/config.rs:506-524 for ple_eos_token_id.
        bos = raw.get("bos_token_id", tc.get("bos_token_id", 248_044))
        eos_raw = raw.get("eos_token_id", tc.get("eos_token_id", 248_044))
        if isinstance(eos_raw, list):
            eos_list = [int(x) for x in eos_raw]
        else:
            eos_list = [int(eos_raw)] if eos_raw is not None else [248_044]
        ple_eos = tc.get("ple_eos_token_id", raw.get("ple_eos_token_id"))
        if ple_eos is None:
            ple_eos = int(bos) if (bos is not None and int(bos) in eos_list) else eos_list[0]

        rope_params = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 10_000_000.0)))
        partial_rotary = float(
            rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
        )
        raw_lt = tc.get("layer_types")
        layer_types = tuple(str(x) for x in raw_lt) if isinstance(raw_lt, list) and raw_lt else None

        return cls(
            hidden_size=int(tc.get("hidden_size", 2048)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 40)),
            full_attention_interval=int(tc.get("full_attention_interval", 4)),
            vocab_size=int(tc.get("vocab_size", 248_320)),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            hc_count=int(tc.get("hc_count", tc.get("mhc_n", 4))),
            hc_lowrank=int(tc.get("hc_lowrank", tc.get("mhc_lowrank", 256))),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            output_gate_type=str(tc.get("output_gate_type", "sigmoid")).lower(),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary,
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_topk=int(tc.get("indexer_budget", tc.get("indexer_topk", 2048))),
            ple_layer_idx=ple_idx,
            ple_embed_dim=int(tc.get("ple_embed_dim", tc.get("hidden_size", 2048))),
            ple_ngram_size=int(tc.get("ngram_size", tc.get("ple_ngram_size", 3))),
            ple_heads_per_ngram=int(tc.get("heads_per_ngram", tc.get("ple_heads_per_ngram", 8))),
            ple_ngram_vocab_size_base=int(
                tc.get("ngram_vocab_size_base", tc.get("ple_ngram_vocab_size_base", 10_000_000))
            ),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            ple_conv_dilation=int(tc.get("ple_conv_dilation", 3)),
            ple_seed=int(tc.get("ple_seed", 1234)),
            eos_token_id=int(ple_eos),
            layer_types=layer_types,
        )


def _is_vision_tensor(name: str) -> bool:
    return (
        name.startswith("model.visual.")
        or name.startswith("visual.")
        or name.startswith("vision_tower.")
        or name.startswith("model.vision_tower.")
    )


def _is_mtp_tensor(name: str) -> bool:
    return name.startswith("mtp.") or name.startswith("model.mtp.")


def canonicalize_qwen4_text_name(name: str) -> str:
    """Strip HF / mlx-vlm / mlx-lm text prefixes down to canonical `layers.L.*`, `embed_tokens.*`, `lm_head.*`."""
    for pref in ("model.language_model.", "language_model.model.", "language_model.", "model."):
        if name.startswith(pref):
            return name[len(pref) :]
    return name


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
        if _is_mtp_tensor(tname):
            continue
        shards.add(str(fname))
    return sorted(shards)


def select_ple_only_cleanup_shards(index_obj: Dict[str, Any], include_vision: bool = False) -> List[str]:
    """Return PLE shards safe to delete after Phase-0 gather (keeps shards also needed by Phase-1 text core!).

    On `Qwen/Qwen4-35B-A3B`, shard 11 holds both the last PLE segment and `layers.0.mlp.experts.gate_up_proj`,
    and shard 33 holds I64 hash buffers plus norms/projs; this returns shards 01..10 (~35.8 GiB reclaimed)
    while avoiding redundant re-download of shards 11 and 33.
    """
    ple_set = set(select_ple_shards(index_obj))
    text_set = set(select_text_core_shards(index_obj, include_vision=include_vision))
    return sorted(ple_set - text_set)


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
        self._canon_to_raw: Dict[str, str] = {}

        idx_path = self.root / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            for tname, fname in idx.get("weight_map", {}).items():
                self._weight_map[str(tname)] = self.root / str(fname)
                if not _is_vision_tensor(tname) and not _is_mtp_tensor(tname):
                    self._canon_to_raw[canonicalize_qwen4_text_name(str(tname))] = str(tname)
        else:
            for sf in sorted(self.root.glob("*.safetensors")):
                hdr = read_safetensors_header(sf)
                self._headers[sf] = hdr
                for tname in hdr.tensors:
                    self._weight_map[tname] = sf
                    if not _is_vision_tensor(tname) and not _is_mtp_tensor(tname):
                        self._canon_to_raw[canonicalize_qwen4_text_name(tname)] = tname

    @property
    def tensor_names(self) -> List[str]:
        return sorted(self._weight_map.keys())

    def resolve_name(self, name: str) -> str:
        if name in self._weight_map:
            return name
        if name in self._canon_to_raw:
            return self._canon_to_raw[name]
        raise KeyError(f"tensor {name!r} not found in {self.root}")

    def has_tensor(self, name: str) -> bool:
        return name in self._weight_map or name in self._canon_to_raw

    def _header_for(self, path: Path) -> SafetensorsHeader:
        if path not in self._headers:
            self._headers[path] = read_safetensors_header(path)
        return self._headers[path]

    def tensor_info(self, name: str) -> Tuple[str, Tuple[int, ...], int]:
        raw_name = self.resolve_name(name)
        path = self._weight_map[raw_name]
        entry = self._header_for(path).tensors[raw_name]
        return entry.dtype, entry.shape, entry.nbytes

    def read_raw(self, name: str) -> Tuple[str, Tuple[int, ...], bytes]:
        raw_name = self.resolve_name(name)
        path = self._weight_map[raw_name]
        hdr = self._header_for(path)
        entry = hdr.tensors[raw_name]
        with path.open("rb") as fp:
            fp.seek(hdr.data_start + entry.begin)
            raw = fp.read(entry.nbytes)
        if len(raw) != entry.nbytes:
            raise IOError(f"{path}: short read on {raw_name!r}: {len(raw)} != {entry.nbytes}")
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

    def read_tensor_torch(self, name: str, device: str = "cpu", dtype: Optional[Any] = None) -> Any:
        """Stream one tensor directly into PyTorch without duplicating full shards in RAM."""
        import warnings
        import torch

        st_dtype, shape, raw = self.read_raw(name)
        dt_map = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "I64": torch.int64,
            "U32": torch.int32,
            "I8": torch.int8,
            "U8": torch.uint8,
        }
        src_dt = dt_map.get(st_dtype)
        if src_dt is None:
            raise ValueError(f"unsupported tensor dtype {st_dtype} on {name!r}")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable")
            t = torch.frombuffer(raw, dtype=src_dt).reshape(shape)
        dev_obj = torch.device(device)
        need_copy = dev_obj.type == "cpu"
        if dtype is not None:
            return t.to(device=dev_obj, dtype=dtype, copy=need_copy)
        return t.to(device=dev_obj, copy=need_copy)

    def layer_tensor_names(self, layer_idx: int) -> List[str]:
        out: List[str] = []
        for tname in self._weight_map:
            if _is_vision_tensor(tname) or _is_mtp_tensor(tname):
                continue
            m = _LAYER_RE.match(tname)
            if m and int(m.group(1)) == layer_idx:
                out.append(tname)
        return sorted(out)

    def read_layer_torch(self, layer_idx: int, device: str = "cpu") -> Dict[str, Any]:
        """Stream all tensors belonging to one transformer layer (skipping PLE tables) to PyTorch."""
        out: Dict[str, Any] = {}
        for tname in self.layer_tensor_names(layer_idx):
            if _match_ple_weight(tname) is not None or _match_hash_buffer(tname) is not None:
                continue
            out[tname] = self.read_tensor_torch(tname, device=device)
        return out


# ---------------------------------------------------------------------------
# Clean-room PyTorch Qwen4 text-core math (matches crates/model-qwen4/msl/*.metal)
# ---------------------------------------------------------------------------


def grouped_rmsnorm_plus1_torch(x: Any, weight: Any, num_groups: int, eps: float = 1e-6) -> Any:
    """Qwen4 Hyper-Connection / PLE grouped RMSNorm with `(1.0 + weight)` parameterization.

    Matches `crates/model-qwen4/msl/qwen4_hc.metal::QWEN4_HC_RMSNORM`.
    """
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
    """Exact pre-block 4-stream Hyper-Connection collapse matching `qwen4_hc.metal`.

    1. `h_n = grouped_rmsnorm_plus1(h, hc_norm_w, hc_count, eps)`
    2. `down_act = silu(F.linear(h_n, mix_down_w) / hc_count)`
    3. `up_out = F.linear(down_act, mix_up_w)`
    4. `x_in = mean_s(sigmoid(up_out) * h_n)` (`[..., H]`)
    5. `inj_raw = F.linear(h_n, inject_w)` (`[..., hc_count]`, or `None` for final mixer)

    `x_in` at `layers[l].attn_hyper_connection` for `l in (20, 24, 28, 32, 36)` is the exact
    `NextAttnHcMixed` DFlash2 tap state!
    """
    import torch
    import torch.nn.functional as F

    inv_hc = 1.0 / float(hc_count)
    orig_dtype = h.dtype
    h_n = grouped_rmsnorm_plus1_torch(h, hc_norm_w, hc_count, eps=eps)
    down_raw = F.linear(h_n, mix_down_w.to(h_n.dtype))
    down_act = F.silu(down_raw.float() * inv_hc).to(mix_up_w.dtype)
    up_out = F.linear(down_act, mix_up_w)
    *lead, hc_w = h_n.shape
    hidden = hc_w // hc_count
    mixed = torch.sigmoid(up_out.float()) * h_n.float()
    x_in = mixed.reshape(*lead, hc_count, hidden).mean(dim=-2).to(orig_dtype)
    inj_raw = F.linear(h_n, inject_w.to(h_n.dtype)).float() if inject_w is not None else None
    return x_in, inj_raw


def hc_writeback_torch(h: Any, block_out: Any, inj_raw: Any, hc_count: int) -> Any:
    """Exact Hyper-Connection residual writeback matching `qwen4_hc.metal::QWEN4_HC_INJECT_ADD`.

    `h[t, s, j] += block_out[t, j] * (2.0 * sigmoid(inj_raw[t, s] / hc_count))`
    """
    import torch

    inv_hc = 1.0 / float(hc_count)
    *lead, hc_w = h.shape
    hidden = hc_w // hc_count
    scale = 2.0 * torch.sigmoid(inj_raw.float() * inv_hc)  # [..., hc_count]
    h_streams = h.float().reshape(*lead, hc_count, hidden)
    delta = block_out.float().unsqueeze(-2) * scale.unsqueeze(-1)
    return (h_streams + delta).reshape(*lead, hc_w).to(h.dtype)


def swiglu_clamped_f16_torch(gate: Any, up: Any, clamp_max: float = 65504.0) -> Any:
    """Exact Qwen4 SwiGLU with FP16 overflow guard matching `mid_softcap_hfull.metal`."""
    import torch
    import torch.nn.functional as F

    act = F.silu(gate.float()) * up.float()
    return torch.clamp(act, min=-clamp_max, max=clamp_max)


def ple_forward_torch(
    h: Any,
    ple_embed: Any,
    key_proj_w: Any,
    value_proj_w: Any,
    norm_key_w: Any,
    norm_query_w: Any,
    norm_conv_w: Any,
    conv1d_w: Any,
    hc_count: int,
    conv_k: int = 4,
    conv_dilation: int = 3,
    eps: float = 1e-6,
) -> Any:
    """Exact Layer-1 PLE block matching `crates/model-qwen4/src/ple.rs` & `qwen4_ple.metal`.

    Args:
        h: `[B, T, hc_count * H]` 4-stream residual state
        ple_embed: `[B, T, ple_embed_dim]` pre-gathered Layer-1 PLE n-gram embeddings
    Returns:
        Updated `h` (`[B, T, hc_count * H]`) = `h + gv + silu(causal_dw_conv1d(norm_conv(gv)))`.
    """
    import torch
    import torch.nn.functional as F

    orig_dtype = h.dtype
    bsz, seq_len, hc_w = h.shape
    hidden = hc_w // hc_count

    pe = ple_embed.to(device=h.device, dtype=key_proj_w.dtype)
    key_raw = F.linear(pe, key_proj_w)  # [B, T, hc_w]
    val = F.linear(pe, value_proj_w).float()  # [B, T, H]

    k_norm = grouped_rmsnorm_plus1_torch(key_raw, norm_key_w, hc_count, eps=eps).float()
    q_norm = grouped_rmsnorm_plus1_torch(h, norm_query_w, hc_count, eps=eps).float()

    k_s = k_norm.reshape(bsz, seq_len, hc_count, hidden)
    q_s = q_norm.reshape(bsz, seq_len, hc_count, hidden)
    raw_g = (k_s * q_s).sum(dim=-1) / math.sqrt(float(hidden))  # [B, T, hc_count]
    # Exact metal signed_sqrt: (raw_g == 0) ? 0 : copysign(sqrt(max(|raw_g|, 1e-6)), raw_g)
    mag = torch.sqrt(torch.clamp(raw_g.abs(), min=1e-6))
    signed_sqrt = torch.where(raw_g == 0.0, torch.zeros_like(raw_g), torch.copysign(mag, raw_g))
    sg = torch.sigmoid(signed_sqrt)  # [B, T, hc_count]
    gv = (sg.unsqueeze(-1) * val.unsqueeze(-2)).reshape(bsz, seq_len, hc_w)  # FP32

    normed = grouped_rmsnorm_plus1_torch(gv, norm_conv_w, hc_count, eps=eps).float()  # [B, T, hc_w]
    # Causal depthwise conv1d: left pad = (conv_k - 1) * conv_dilation
    pad_left = (conv_k - 1) * conv_dilation
    cw = conv1d_w.float().reshape(hc_w, 1, conv_k)
    x_conv = F.pad(normed.transpose(1, 2), (pad_left, 0))  # [B, hc_w, T + pad_left]
    conv_out = F.conv1d(x_conv, cw, groups=hc_w, dilation=conv_dilation).transpose(1, 2)  # [B, T, hc_w]
    return (h.float() + gv + F.silu(conv_out)).to(orig_dtype)


def deltanet_recurrent_torch(
    q_norm: Any,
    k_norm: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
) -> Any:
    """Exact FP32 step-by-step Gated DeltaNet recurrence matching `qwen4_deltanet.metal`.

    Args:
        q_norm: `[B, T, Hv, Dk]` (already L2-normalized and scaled by `1/sqrt(Dk)`, repeated to `Hv`)
        k_norm: `[B, T, Hv, Dk]` (already L2-normalized, repeated to `Hv`)
        v: `[B, T, Hv, Dv]`
        log_decay: `[B, T, Hv]` (`g_t = -exp(A_log) * softplus(a_t + dt_bias) <= 0`)
        beta: `[B, T, Hv]` (`sigmoid(b_t)`)
    Returns:
        `y`: `[B, T, Hv, Dv]` (FP32)
    """
    import torch

    bsz, seq_len, nvh, dk = q_norm.shape
    dv = v.shape[-1]
    q = q_norm.float()
    k = k_norm.float()
    vf = v.float()
    dec = torch.exp(log_decay.float())
    bet = beta.float()

    # S layout: [B, Hv, Dk, Dv] so k @ S -> [B, Hv, Dv]
    state = torch.zeros((bsz, nvh, dk, dv), device=q.device, dtype=torch.float32)
    ys = []
    for t in range(seq_len):
        state = state * dec[:, t, :, None, None]
        kt = k[:, t]  # [B, Hv, Dk]
        qt = q[:, t]  # [B, Hv, Dk]
        vt = vf[:, t]  # [B, Hv, Dv]
        kv_mem = torch.einsum("bhk,bhkv->bhv", kt, state)
        delta = (vt - kv_mem) * bet[:, t, :, None]
        state = state + torch.einsum("bhk,bhv->bhkv", kt, delta)
        yt = torch.einsum("bhk,bhkv->bhv", qt, state)
        ys.append(yt)
    return torch.stack(ys, dim=1)


def deltanet_chunked_torch(
    q_norm: Any,
    k_norm: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
    chunk_size: int = 64,
) -> Any:
    """Exact FP32 WY-representation chunked Gated DeltaNet matching `deltanet_recurrent_torch` to ~1e-5.

    Every exponential argument is `<= 0` (`G_i - G_j <= 0` for `i >= j`), guaranteeing zero overflow.
    Runs ~30x faster than step-by-step on CUDA for `T=512` (only 8 batched GEMM + TRSM steps).
    """
    import torch

    bsz, seq_len, nvh, dk = q_norm.shape
    dv = v.shape[-1]
    # Reorder to [B, Hv, T, D] in FP32.
    q = q_norm.float().transpose(1, 2).contiguous()
    k = k_norm.float().transpose(1, 2).contiguous()
    vf = v.float().transpose(1, 2).contiguous()
    g = log_decay.float().transpose(1, 2).contiguous()  # [B, Hv, T] <= 0
    bet = beta.float().transpose(1, 2).contiguous()  # [B, Hv, T]

    state = torch.zeros((bsz, nvh, dk, dv), device=q.device, dtype=torch.float32)
    out_chunks = []

    max_c = min(chunk_size, seq_len)
    idx_full = torch.arange(max_c, device=q.device)
    tril_full = idx_full[:, None] >= idx_full[None, :]
    strict_tril_full = idx_full[:, None] > idx_full[None, :]
    eye_full = torch.eye(max_c, device=q.device, dtype=torch.float32)

    for t0 in range(0, seq_len, chunk_size):
        t1 = min(t0 + chunk_size, seq_len)
        c = t1 - t0
        qc = q[:, :, t0:t1, :]  # [B, Hv, C, Dk]
        kc = k[:, :, t0:t1, :]  # [B, Hv, C, Dk]
        vc = vf[:, :, t0:t1, :]  # [B, Hv, C, Dv]
        gc = g[:, :, t0:t1]  # [B, Hv, C]
        bc = bet[:, :, t0:t1]  # [B, Hv, C]

        g_cum = torch.cumsum(gc, dim=-1)  # [B, Hv, C], <= 0
        # Pairwise decay: exp(G_i - G_j) for i >= j, masked strictly to lower triangle.
        tril_mask = tril_full if c == max_c else tril_full[:c, :c]
        strict_tril = strict_tril_full if c == max_c else strict_tril_full[:c, :c]
        diff_g = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, Hv, C, C]
        # Clamp upper triangle to 0 before exp so no NaN/Inf from positive upper entries.
        decay_tril = torch.exp(torch.where(tril_mask, diff_g, torch.zeros_like(diff_g)))

        # Unit lower-triangular system L: L[i, j] = beta_i * exp(G_i - G_j) * (k_i . k_j) for i > j, diag = 1.
        kk = torch.matmul(kc, kc.transpose(-2, -1))  # [B, Hv, C, C]
        l_strict = torch.where(strict_tril, bc.unsqueeze(-1) * decay_tril * kk, torch.zeros_like(kk))
        eye = eye_full if c == max_c else eye_full[:c, :c]
        l_mat = l_strict + eye

        exp_g = torch.exp(g_cum)  # [B, Hv, C]
        # Solve L @ [W, U] = [beta * exp(G) * K, beta * V] in one batched triangular solve!
        rhs_k = (bc * exp_g).unsqueeze(-1) * kc  # [B, Hv, C, Dk]
        rhs_v = bc.unsqueeze(-1) * vc  # [B, Hv, C, Dv]
        rhs = torch.cat([rhs_k, rhs_v], dim=-1)  # [B, Hv, C, Dk + Dv]
        wu = torch.linalg.solve_triangular(l_mat, rhs, upper=False, unitriangular=True)
        w_mat = wu[..., :dk]  # [B, Hv, C, Dk]
        u_mat = wu[..., dk:]  # [B, Hv, C, Dv]

        d_mat = u_mat - torch.matmul(w_mat, state)  # [B, Hv, C, Dv]

        # Output: Y = (exp(G) * Q) @ S_{-1} + (tril(exp(G_i - G_j)) * (Q @ K^T)) @ D
        qk = torch.matmul(qc, kc.transpose(-2, -1))
        m_causal = torch.where(tril_mask, decay_tril * qk, torch.zeros_like(qk))
        y_chunk = torch.matmul(exp_g.unsqueeze(-1) * qc, state) + torch.matmul(m_causal, d_mat)
        out_chunks.append(y_chunk)

        # State update: S_end = exp(G_{C-1}) * S_{-1} + (exp(G_{C-1} - G) * K)^T @ D
        g_last = g_cum[:, :, -1:]  # [B, Hv, 1]
        exp_tail = torch.exp(g_last - g_cum)  # [B, Hv, C], <= 1
        k_scaled = exp_tail.unsqueeze(-1) * kc  # [B, Hv, C, Dk]
        state = torch.exp(g_last).unsqueeze(-1) * state + torch.matmul(k_scaled.transpose(-2, -1), d_mat)

    return torch.cat(out_chunks, dim=2).transpose(1, 2).contiguous()  # [B, T, Hv, Dv]


def _make_rope_cos_sin_torch(
    seq_len: int, rotary_dim: int, rope_theta: float, device: Any
) -> Tuple[Any, Any]:
    """FP64-derived partial NeoX RoPE cos/sin matching `crates/model-qwen4/src/qsa.rs:338-343`."""
    import torch

    half_r = rotary_dim // 2
    # Compute in FP64 on CPU (Apple Silicon MPS does not support float64), then cast to device FP32.
    j = torch.arange(half_r, dtype=torch.float64)
    inv_freq = (1.0 / (float(rope_theta) ** (2.0 * j / float(rotary_dim)))).to(
        device=device, dtype=torch.float32
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [T, half_r]
    return torch.cos(angles), torch.sin(angles)


def _apply_partial_neox_rope_torch(x: Any, cos: Any, sin: Any, rotary_dim: int) -> Any:
    """Apply partial NeoX RoPE to `[B, T, H, D]` along `[0..rotary_dim)` matching `qwen4_qsa.metal`."""
    import torch

    half_r = rotary_dim // 2
    xf = x.float()
    x0 = xf[..., :half_r]
    x1 = xf[..., half_r:rotary_dim]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    r0 = x0 * c - x1 * s
    r1 = x1 * c + x0 * s
    if rotary_dim < xf.shape[-1]:
        return torch.cat([r0, r1, xf[..., rotary_dim:]], dim=-1).to(x.dtype)
    return torch.cat([r0, r1], dim=-1).to(x.dtype)


def _rmsnorm_plus1_1d_torch(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    """Per-head `(1.0 + weight)` RMSNorm matching `qwen4_qsa.metal` `q_norm` / `k_norm`."""
    import torch

    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + weight.float())).to(x.dtype)


class Qwen4TextModel:
    """Clean-room GPU/CPU PyTorch text-core engine for Qwen4-35B-A3B (`hrnax-v6` Gate G1 & cook).

    Loads ONLY the BF16 text-core weights (~65.26 GiB on 35B-A3B; skips 38.15 GiB PLE tables,
    ViT, and MTP) directly into `device`, accepts pre-gathered Layer-1 PLE tensors (`0 GiB` PLE
    VRAM), and supports layer-major microbatched propagation with per-layer weight overrides and
    exact `NextAttnHcMixed` tap capture.
    """

    def __init__(
        self,
        config: Qwen4TextConfig,
        embed_tokens: Any,
        layers: List[Dict[str, Any]],
        final_hc: Dict[str, Any],
        lm_head: Any,
        device: str = "cuda",
        compute_dtype: Optional[Any] = None,
    ) -> None:
        import torch

        self.config = config
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype if compute_dtype is not None else torch.bfloat16
        self.embed_tokens = embed_tokens
        self.layers = layers
        self.final_hc = final_hc
        self.lm_head = lm_head
        self._rope_cache: Dict[int, Tuple[Any, Any]] = {}

    def _get_rope(self, seq_len: int) -> Tuple[Any, Any]:
        if seq_len not in self._rope_cache:
            self._rope_cache[seq_len] = _make_rope_cos_sin_torch(
                seq_len, self.config.rotary_dim, self.config.rope_theta, self.device
            )
        return self._rope_cache[seq_len]

    @classmethod
    def load_layer_from_source(
        cls,
        src: StreamingQwen4Source,
        l_idx: int,
        device: str = "cuda",
        dtype: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Load ONE decoder layer's BF16 text-core weights onto `device` (for 40 GiB layer-streamed passes)."""
        import torch

        cfg = src.config
        dt = dtype if dtype is not None else torch.bfloat16

        def _load(canon: str, target_dt: Optional[Any] = dt) -> Any:
            return src.read_tensor_torch(canon, device=device, dtype=target_dt)

        def _load_f32(canon: str) -> Any:
            return src.read_tensor_torch(canon, device=device, dtype=torch.float32)

        p = f"layers.{l_idx}"
        ld: Dict[str, Any] = {
            "attn_hc": {
                "hc_norm": _load_f32(f"{p}.attn_hyper_connection.hc_norm.weight"),
                "mix_down": _load(f"{p}.attn_hyper_connection.input_mix_weight_down.weight"),
                "mix_up": _load(f"{p}.attn_hyper_connection.input_mix_weight_up.weight"),
                "inject": _load(f"{p}.attn_hyper_connection.block_inject_weight.weight"),
            },
            "mlp_hc": {
                "hc_norm": _load_f32(f"{p}.mlp_hyper_connection.hc_norm.weight"),
                "mix_down": _load(f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"),
                "mix_up": _load(f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"),
                "inject": _load(f"{p}.mlp_hyper_connection.block_inject_weight.weight"),
            },
        }
        if cfg.ple_layer_idx is not None and l_idx == cfg.ple_layer_idx:
            ld["ple"] = {
                "key_proj": _load(f"{p}.ple.key_proj.weight"),
                "value_proj": _load(f"{p}.ple.value_proj.weight"),
                "norm_key": _load_f32(f"{p}.ple.norm_key.weight"),
                "norm_query": _load_f32(f"{p}.ple.norm_query.weight"),
                "norm_conv": _load_f32(f"{p}.ple.norm_conv.weight"),
                "conv1d": _load_f32(f"{p}.ple.conv1d.weight"),
            }

        if cfg.is_qsa(l_idx):
            sa = f"{p}.self_attn"
            ld["attn_type"] = "qsa"
            ld["attn"] = {
                "q_proj": _load(f"{sa}.q_proj.weight"),
                "k_proj": _load(f"{sa}.k_proj.weight"),
                "v_proj": _load(f"{sa}.v_proj.weight"),
                "o_proj": _load(f"{sa}.o_proj.weight"),
                "q_norm": _load_f32(f"{sa}.q_norm.weight"),
                "k_norm": _load_f32(f"{sa}.k_norm.weight"),
            }
        else:
            la = f"{p}.linear_attn"
            ld["attn_type"] = "deltanet"
            ld["attn"] = {
                "in_proj_qkv": _load(f"{la}.in_proj_qkv.weight"),
                "in_proj_z": _load(f"{la}.in_proj_z.weight"),
                "in_proj_a": _load(f"{la}.in_proj_a.weight"),
                "in_proj_b": _load(f"{la}.in_proj_b.weight"),
                "conv1d": _load_f32(f"{la}.conv1d.weight"),
                "A_log": _load_f32(f"{la}.A_log"),
                "dt_bias": _load_f32(f"{la}.dt_bias"),
                "norm": _load_f32(f"{la}.norm.weight"),
                "out_proj": _load(f"{la}.out_proj.weight"),
            }

        mlp = f"{p}.mlp"
        ld["moe"] = {
            "router": _load(f"{mlp}.gate.weight"),
            "gate_up": _load(f"{mlp}.experts.gate_up_proj"),
            "down": _load(f"{mlp}.experts.down_proj"),
            "shared_gate": _load(f"{mlp}.shared_expert.gate_proj.weight"),
            "shared_up": _load(f"{mlp}.shared_expert.up_proj.weight"),
            "shared_down": _load(f"{mlp}.shared_expert.down_proj.weight"),
            "shared_expert_gate": _load(f"{mlp}.shared_expert_gate.weight"),
        }
        return ld

    @classmethod
    def from_source_streaming_shell(
        cls,
        src: StreamingQwen4Source,
        device: str = "cuda",
        dtype: Optional[Any] = None,
    ) -> "Qwen4TextModel":
        """Load only embed/lm_head/final_hc onto `device`; `layers` stay `None` until `load_layer_from_source`."""
        import torch

        cfg = src.config
        dt = dtype if dtype is not None else torch.bfloat16

        def _load(canon: str, target_dt: Optional[Any] = dt) -> Any:
            return src.read_tensor_torch(canon, device=device, dtype=target_dt)

        def _load_f32(canon: str) -> Any:
            return src.read_tensor_torch(canon, device=device, dtype=torch.float32)

        embed_tokens = _load("embed_tokens.weight")
        lm_head = _load("lm_head.weight") if src.has_tensor("lm_head.weight") else embed_tokens
        final_hc = {
            "hc_norm": _load_f32("hyper_connection_mixer.hc_norm.weight"),
            "mix_down": _load("hyper_connection_mixer.input_mix_weight_down.weight"),
            "mix_up": _load("hyper_connection_mixer.input_mix_weight_up.weight"),
        }
        return cls(
            config=cfg,
            embed_tokens=embed_tokens,
            layers=[None] * cfg.num_hidden_layers,  # type: ignore[list-item]
            final_hc=final_hc,
            lm_head=lm_head,
            device=device,
            compute_dtype=dt,
        )

    @classmethod
    def from_source(
        cls,
        src: StreamingQwen4Source,
        device: str = "cuda",
        dtype: Optional[Any] = None,
        progress_fn: Optional[Callable[[str], None]] = None,
    ) -> "Qwen4TextModel":
        """Stream all text-core BF16 weights into `device` one tensor at a time (0 CPU duplication)."""
        model = cls.from_source_streaming_shell(src, device=device, dtype=dtype)
        n_layers = src.config.num_hidden_layers
        for l_idx in range(n_layers):
            if progress_fn is not None and (l_idx % 8 == 0 or l_idx == n_layers - 1):
                progress_fn(f"loading layer {l_idx}/{n_layers - 1}")
            model.layers[l_idx] = cls.load_layer_from_source(src, l_idx, device=device, dtype=dtype)
        return model


    def embed_to_h(self, input_ids: Any, embed_override: Optional[Any] = None) -> Any:
        """Embed `[N, T]` token IDs and replicate across `hc_count` streams -> `[N, T, hc_width]`."""
        import torch.nn.functional as F

        w_emb = self.embed_tokens if embed_override is None else embed_override
        emb = F.embedding(input_ids.to(self.device), w_emb)  # [N, T, H]
        return emb.repeat(1, 1, self.config.hc_count).contiguous()

    def _deltanet_forward(
        self,
        x: Any,
        w: Dict[str, Any],
        ov: Optional[Dict[str, Any]] = None,
        use_chunked: bool = True,
    ) -> Any:
        import torch
        import torch.nn.functional as F

        cfg = self.config
        bsz, seq_len, _ = x.shape
        ov = ov or {}
        w_qkv = ov.get("in_proj_qkv", w["in_proj_qkv"])
        w_z = ov.get("in_proj_z", w["in_proj_z"])
        w_a = ov.get("in_proj_a", w["in_proj_a"])
        w_b = ov.get("in_proj_b", w["in_proj_b"])
        w_out = ov.get("out_proj", w["out_proj"])

        xd = x.to(w_qkv.dtype)
        qkv_raw = F.linear(xd, w_qkv).float()  # [B, T, conv_dim]
        z = F.linear(xd, w_z).float()  # [B, T, v_total]
        a = F.linear(xd, w_a).float()  # [B, T, Hv]
        b = F.linear(xd, w_b).float()  # [B, T, Hv]

        # Causal depthwise conv1d (k=4, dilation=1) + SiLU.
        conv_dim = cfg.linear_conv_dim
        conv_k = cfg.linear_conv_kernel_dim
        cw = w["conv1d"].float().reshape(conv_dim, 1, conv_k)
        qkv_pad = F.pad(qkv_raw.transpose(1, 2), (conv_k - 1, 0))
        qkv_act = F.silu(F.conv1d(qkv_pad, cw, groups=conv_dim)).transpose(1, 2)  # [B, T, conv_dim]

        nkh = cfg.linear_num_key_heads
        nvh = cfg.linear_num_value_heads
        kd = cfg.linear_key_head_dim
        vd = cfg.linear_value_head_dim
        q_len = nkh * kd
        q_raw = qkv_act[..., :q_len].reshape(bsz, seq_len, nkh, kd)
        k_raw = qkv_act[..., q_len : 2 * q_len].reshape(bsz, seq_len, nkh, kd)
        v_raw = qkv_act[..., 2 * q_len :].reshape(bsz, seq_len, nvh, vd)

        # FP32 L2-norm (eps=1e-6, NO learnable weight) + q_scale = 1/sqrt(kd).
        q_norm = q_raw * (torch.rsqrt(q_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(float(kd)))
        k_norm = k_raw * torch.rsqrt(k_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        repeat = nvh // nkh
        if repeat > 1:
            q_norm = q_norm.repeat_interleave(repeat, dim=2)
            k_norm = k_norm.repeat_interleave(repeat, dim=2)

        # log_decay = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b) in FP32.
        a_log = w["A_log"].float()[None, None, :]
        dt_bias = w["dt_bias"].float()[None, None, :]
        log_decay = -torch.exp(a_log) * F.softplus(a + dt_bias)
        beta = torch.sigmoid(b)

        if use_chunked and seq_len >= 16:
            y = deltanet_chunked_torch(q_norm, k_norm, v_raw, log_decay, beta)
        else:
            y = deltanet_recurrent_torch(q_norm, k_norm, v_raw, log_decay, beta)

        # Qwen4MoeTextRMSNormGated (NO +1.0 on weight, sigmoid or silu gate).
        inv = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
        y_norm = (y * inv) * w["norm"].float()[None, None, None, :]
        z_h = z.reshape(bsz, seq_len, nvh, vd)
        gate = F.silu(z_h) if cfg.output_gate_type == "silu" else torch.sigmoid(z_h)
        y_gated = (y_norm * gate).reshape(bsz, seq_len, nvh * vd).to(w_out.dtype)
        return F.linear(y_gated, w_out).to(x.dtype)

    def _qsa_forward(
        self,
        x: Any,
        w: Dict[str, Any],
        ov: Optional[Dict[str, Any]] = None,
    ) -> Any:
        import torch
        import torch.nn.functional as F

        cfg = self.config
        bsz, seq_len, _ = x.shape
        ov = ov or {}
        w_q = ov.get("q_proj", w["q_proj"])
        w_k = ov.get("k_proj", w["k_proj"])
        w_v = ov.get("v_proj", w["v_proj"])
        w_o = ov.get("o_proj", w["o_proj"])

        nqh = cfg.num_attention_heads
        nkh = cfg.num_key_value_heads
        d = cfg.head_dim
        rdim = cfg.rotary_dim

        xd = x.to(w_q.dtype)
        qg = F.linear(xd, w_q).reshape(bsz, seq_len, nqh, 2 * d)
        q_raw = qg[..., :d]
        gate = qg[..., d:].float()
        k_raw = F.linear(xd, w_k).reshape(bsz, seq_len, nkh, d)
        v_raw = F.linear(xd, w_v).reshape(bsz, seq_len, nkh, d)

        q_normed = _rmsnorm_plus1_1d_torch(q_raw, w["q_norm"], eps=cfg.rms_norm_eps)
        k_normed = _rmsnorm_plus1_1d_torch(k_raw, w["k_norm"], eps=cfg.rms_norm_eps)
        cos, sin = self._get_rope(seq_len)
        q_rot = _apply_partial_neox_rope_torch(q_normed, cos, sin, rdim)
        k_rot = _apply_partial_neox_rope_torch(k_normed, cos, sin, rdim)

        # Transpose to [B, H, T, D] for fast causal SDPA (dense for T <= indexer_budget=2048).
        qt = q_rot.transpose(1, 2)
        kt = k_rot.transpose(1, 2)
        vt = v_raw.transpose(1, 2)
        gqa = nqh // nkh
        if gqa > 1:
            kt = kt.repeat_interleave(gqa, dim=1)
            vt = vt.repeat_interleave(gqa, dim=1)

        attn_out = F.scaled_dot_product_attention(
            qt.to(self.compute_dtype),
            kt.to(self.compute_dtype),
            vt.to(self.compute_dtype),
            is_causal=True,
            scale=1.0 / math.sqrt(float(d)),
        )  # [B, nqh, T, D]
        attn_out = attn_out.transpose(1, 2).float() * torch.sigmoid(gate)
        return F.linear(attn_out.reshape(bsz, seq_len, nqh * d).to(w_o.dtype), w_o).to(x.dtype)

    def _moe_forward(
        self,
        x: Any,
        w: Dict[str, Any],
        ov: Optional[Dict[str, Any]] = None,
        stats_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Any:
        import torch
        import torch.nn.functional as F

        cfg = self.config
        bsz, seq_len, hidden = x.shape
        n_tok = bsz * seq_len
        ov = ov or {}

        x_flat = x.reshape(n_tok, hidden)
        w_router = ov.get("router", w["router"])
        w_gu = ov.get("gate_up", w["gate_up"])  # [E, 2*I, H] (chunked [gate, up])
        w_dn = ov.get("down", w["down"])  # [E, H, I]
        w_sg = ov.get("shared_gate", w["shared_gate"])
        w_su = ov.get("shared_up", w["shared_up"])
        w_sd = ov.get("shared_down", w["shared_down"])
        w_seg = ov.get("shared_expert_gate", w["shared_expert_gate"])

        # 1. FP32 softmax router -> deterministic top-k & renorm.
        router_logits = F.linear(x_flat.float(), w_router.float())  # [N, E]
        probs = F.softmax(router_logits, dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=cfg.num_experts_per_tok, dim=-1, largest=True, sorted=True)
        if cfg.norm_topk_prob:
            topk_w = topk_w / torch.clamp(topk_w.sum(dim=-1, keepdim=True), min=1e-12)

        # 2. Routed experts via expert-sorted grouped GEMMs (0 token-level Python loop!).
        e_count = cfg.num_experts
        inter = cfg.moe_intermediate_size
        flat_eids = topk_ids.reshape(-1)  # [N * top_k]
        flat_w = topk_w.reshape(-1)  # [N * top_k]
        tok_idx = torch.arange(n_tok, device=x.device).repeat_interleave(cfg.num_experts_per_tok)

        order = torch.argsort(flat_eids, stable=True)
        sorted_eids = flat_eids[order]
        sorted_tok = tok_idx[order]
        sorted_w = flat_w[order]

        counts = torch.bincount(sorted_eids, minlength=e_count)
        counts_list = counts.tolist()
        x_sorted = x_flat[sorted_tok].to(w_gu.dtype)  # [slots, H]

        out_flat = torch.zeros((n_tok, hidden), device=x.device, dtype=torch.float32)
        if stats_hook is not None:
            stats_hook(
                {
                    "event": "moe_pre",
                    "x_flat": x_flat,
                    "topk_ids": topk_ids,
                    "topk_w": topk_w,
                    "counts": counts,
                }
            )

        cursor = 0
        for e in range(e_count):
            cnt = counts_list[e]
            if cnt == 0:
                continue
            end = cursor + cnt
            xe = x_sorted[cursor:end]  # [cnt, H]
            gu_out = F.linear(xe, w_gu[e])  # [cnt, 2*I]
            g_part = gu_out[:, :inter]
            u_part = gu_out[:, inter:]
            mid = swiglu_clamped_f16_torch(g_part, u_part)  # FP32 clamped [-65504, 65504]
            if stats_hook is not None:
                stats_hook(
                    {
                        "event": "expert",
                        "expert_id": e,
                        "x_e": xe,
                        "gate": g_part,
                        "up": u_part,
                        "mid": mid,
                        "weights": sorted_w[cursor:end],
                    }
                )
            de = F.linear(mid.to(w_dn.dtype), w_dn[e]).float()  # [cnt, H]
            de.mul_(sorted_w[cursor:end].unsqueeze(-1))
            out_flat.index_add_(0, sorted_tok[cursor:end], de)
            cursor = end

        # 3. Sigmoid-gated shared expert.
        xd = x_flat.to(w_sg.dtype)
        s_gate = F.linear(xd, w_sg)
        s_up = F.linear(xd, w_su)
        s_mid = swiglu_clamped_f16_torch(s_gate, s_up).to(w_sd.dtype)
        s_out = F.linear(s_mid, w_sd).float()
        s_scale = torch.sigmoid(F.linear(x_flat.float(), w_seg.float()))  # [N, 1]
        out_flat.add_(s_out * s_scale)
        return out_flat.reshape(bsz, seq_len, hidden).to(x.dtype)

    def forward_layer_batch(
        self,
        layer_idx: int,
        h_batch: Any,
        ple_batch: Optional[Any] = None,
        layer_override: Optional[Dict[str, Any]] = None,
        stats_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
        use_chunked_deltanet: bool = True,
    ) -> Tuple[Any, Any]:
        """Run one transformer layer on a `[B, T, hc_width]` microbatch; returns `(h_out, x_attn)`."""
        ld = self.layers[layer_idx]
        cfg = self.config
        ov = layer_override or {}
        h = h_batch

        # 1. Optional PLE block before attn_hyper_connection.
        if "ple" in ld and ple_batch is not None:
            pw = {**ld["ple"], **ov["ple"]} if "ple" in ov else ld["ple"]
            h = ple_forward_torch(
                h,
                ple_batch,
                pw["key_proj"],
                pw["value_proj"],
                pw["norm_key"],
                pw["norm_query"],
                pw["norm_conv"],
                pw["conv1d"],
                hc_count=cfg.hc_count,
                conv_k=cfg.ple_conv_kernel_size,
                conv_dilation=cfg.ple_conv_dilation,
                eps=cfg.rms_norm_eps,
            )

        # 2. Pre-attention HC -> (DeltaNet | QSA) -> writeback.
        ahc = {**ld["attn_hc"], **ov["attn_hc"]} if "attn_hc" in ov else ld["attn_hc"]
        x_attn, inj_attn = hc_pre_block_torch(
            h, ahc["hc_norm"], ahc["mix_down"], ahc["mix_up"], ahc["inject"], cfg.hc_count, cfg.rms_norm_eps
        )
        if ld["attn_type"] == "qsa":
            attn_out = self._qsa_forward(x_attn, ld["attn"], ov=ov.get("attn"))
        else:
            attn_out = self._deltanet_forward(
                x_attn, ld["attn"], ov=ov.get("attn"), use_chunked=use_chunked_deltanet
            )
        h = hc_writeback_torch(h, attn_out, inj_attn, cfg.hc_count)

        # 3. Pre-MLP HC -> Sparse MoE + shared expert -> writeback.
        mhc = {**ld["mlp_hc"], **ov["mlp_hc"]} if "mlp_hc" in ov else ld["mlp_hc"]
        x_mlp, inj_mlp = hc_pre_block_torch(
            h, mhc["hc_norm"], mhc["mix_down"], mhc["mix_up"], mhc["inject"], cfg.hc_count, cfg.rms_norm_eps
        )
        mlp_out = self._moe_forward(x_mlp, ld["moe"], ov=ov.get("moe"), stats_hook=stats_hook)
        h = hc_writeback_torch(h, mlp_out, inj_mlp, cfg.hc_count)
        return h, x_attn

    def forward_layer_all(
        self,
        layer_idx: int,
        h_all: Any,
        ple_all: Optional[Any] = None,
        batch_size: int = 8,
        layer_override: Optional[Dict[str, Any]] = None,
        stats_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
        capture_x_attn: bool = False,
        use_chunked_deltanet: bool = True,
    ) -> Tuple[Any, Optional[Any]]:
        """Propagate full `[N_seq, T, hc_width]` state through `layer_idx` in microbatches (in-place!).

        Peak scratch stays ~1-2 GiB even when `N_seq=128, T=512` (`h_all` itself is only 1.00 GiB!).
        """
        import torch

        n_seq, seq_len, _ = h_all.shape
        taps = (
            torch.empty((n_seq, seq_len, self.config.hidden_size), device="cpu", dtype=torch.bfloat16)
            if capture_x_attn
            else None
        )
        with torch.no_grad():
            for i0 in range(0, n_seq, batch_size):
                i1 = min(i0 + batch_size, n_seq)
                hb = h_all[i0:i1].to(self.device, non_blocking=True)
                pb = None if ple_all is None else ple_all[i0:i1].to(self.device, non_blocking=True)
                hb_out, x_attn = self.forward_layer_batch(
                    layer_idx,
                    hb,
                    ple_batch=pb,
                    layer_override=layer_override,
                    stats_hook=stats_hook,
                    use_chunked_deltanet=use_chunked_deltanet,
                )
                h_all[i0:i1].copy_(hb_out.to(h_all.device))
                if taps is not None:
                    taps[i0:i1].copy_(x_attn.to(device="cpu", dtype=torch.bfloat16))
        return h_all, taps

    def final_x_all(
        self,
        h_all: Any,
        batch_size: int = 8,
        final_hc_override: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Apply final `hyper_connection_mixer` collapse `[N_seq, T, hc_w] -> [N_seq, T, H]`."""
        import torch

        n_seq, seq_len, _ = h_all.shape
        out = torch.empty((n_seq, seq_len, self.config.hidden_size), device=h_all.device, dtype=h_all.dtype)
        fhc = {**self.final_hc, **final_hc_override} if final_hc_override else self.final_hc
        with torch.no_grad():
            for i0 in range(0, n_seq, batch_size):
                i1 = min(i0 + batch_size, n_seq)
                hb = h_all[i0:i1].to(self.device)
                xf, _ = hc_pre_block_torch(
                    hb,
                    fhc["hc_norm"],
                    fhc["mix_down"],
                    fhc["mix_up"],
                    None,
                    self.config.hc_count,
                    self.config.rms_norm_eps,
                )
                out[i0:i1].copy_(xf.to(out.device))
        return out

    def forward_logits(
        self,
        input_ids: Any,
        ple_embed: Optional[Any] = None,
        tap_layers: Sequence[int] = (),
        use_chunked_deltanet: bool = True,
    ) -> Tuple[Any, Dict[int, Any]]:
        """Full end-to-end forward for small batches / parity verification (returns FP32 logits & taps)."""
        import torch
        import torch.nn.functional as F

        tap_set = set(int(x) for x in tap_layers)
        captured: Dict[int, Any] = {}
        with torch.no_grad():
            h = self.embed_to_h(input_ids)
            for l_idx in range(self.config.num_hidden_layers):
                pb = ple_embed if (self.config.ple_layer_idx == l_idx) else None
                h, x_attn = self.forward_layer_batch(
                    l_idx, h, ple_batch=pb, use_chunked_deltanet=use_chunked_deltanet
                )
                if l_idx in tap_set:
                    captured[l_idx] = x_attn.clone()
            fhc = self.final_hc
            x_final, _ = hc_pre_block_torch(
                h,
                fhc["hc_norm"],
                fhc["mix_down"],
                fhc["mix_up"],
                None,
                self.config.hc_count,
                self.config.rms_norm_eps,
            )
            logits = F.linear(x_final.to(self.lm_head.dtype), self.lm_head).float()
        return logits, captured
