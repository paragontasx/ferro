"""Sharded `hrnax-v1` safetensors pack writer, Inkling 2 manifest & resident-byte budget
calculator (matching `crates/hrnax-ref/src/spec.rs` byte-for-byte), and pack verifier.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .inkling2_source import (
    DTYPE_SIZES,
    SafetensorsStore,
    dequantize_native_expert_chunk_np,
    dequantize_native_expert_chunk_torch,
    is_full_layer,
    is_looped_layer,
    load_config,
)
from .quant import (
    build_zipf_vocab_perm,
    compute_smoothquant_su_inv_np,
    compute_smoothquant_su_inv_torch,
    decode_f16_le_py,
    encode_f16_le_py,
    optimize_gha_signs_batch_torch,
    pack_i4_le_py,
    quantize_embed_int8_np,
    quantize_embed_int8_torch,
    quantize_experts_batch_torch,
    quantize_linear_hrnax_np,
    quantize_linear_hrnax_torch,
    quantize_row_i4_py,
    quantize_zipf_head_torch,
    validate_vocab_perm_py,
)
from .rotation import DEFAULT_SIGN_SEED

_INKLING_SPECIAL_TOKEN_IDS: Tuple[int, ...] = (200004, 200006, 200008, 200010, 200049, 200057)
_INKLING_TOOL_TOKEN_START = 200000
_INKLING_TOOL_TOKEN_END = 201088  # inclusive 200000..201087


def inkling2_zipf_pinned_ids(vocab_size: int) -> List[int]:
    """Return sorted vocab IDs pinned into the T8 bucket of a Zipf-split unembed head."""
    pinned = set(tid for tid in _INKLING_SPECIAL_TOKEN_IDS if 0 <= tid < vocab_size)
    if vocab_size > _INKLING_TOOL_TOKEN_START:
        hi = min(vocab_size, _INKLING_TOOL_TOKEN_END)
        pinned.update(range(_INKLING_TOOL_TOKEN_START, hi))
    return sorted(pinned)


def _write_sha256sums(out_dir: str) -> str:
    """Write `SHA256SUMS.txt` over all non-macOS-sidecar files in `out_dir`."""
    entries: List[Tuple[str, str]] = []
    for root, _, files in os.walk(out_dir):
        for fn in sorted(files):
            if fn.startswith("._") or fn == "SHA256SUMS.txt":
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, out_dir).replace(os.sep, "/")
            h = hashlib.sha256()
            with open(full, "rb") as f:
                while True:
                    buf = f.read(1 << 20)
                    if not buf:
                        break
                    h.update(buf)
            entries.append((rel, h.hexdigest()))
    entries.sort(key=lambda it: it[0])
    out_path = os.path.join(out_dir, "SHA256SUMS.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        for rel, dig in entries:
            f.write(f"{dig}  {rel}\n")
    return out_path

GIB = 1 << 30
AUX_FILES_TO_COPY = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
)


# ---------------------------------------------------------------------------
# Exact `hrnax-v1` manifest & resident-byte accounting (mirrors `hrnax-ref::spec`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    category: str

    @property
    def nbytes(self) -> int:
        count = 1
        for d in self.shape:
            count *= d
        return count * DTYPE_SIZES[self.dtype]


def build_quantization_config(
    block_size: Optional[int] = None,
    t8_expert_layers: Sequence[int] = (),
    t8_down_expert_layers: Sequence[int] = (),
    int8_embed: bool = False,
    format_version: int = 1,
    expert_tiers: Optional[Sequence[str]] = None,
    attn_tiers: Optional[Sequence[str]] = None,
    head_tier: Optional[str] = None,
    head_t8_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Build exact `config.json` `quantization_config` payload matching `hrnax_ref::spec`."""
    fmt = int(format_version)
    if fmt not in (1, 4):
        raise ValueError(f"unsupported quantization_config format_version: {fmt}")
    cfg: Dict[str, Any] = {
        "quant_method": "hrnax",
        "format_version": fmt,
        "scale_granularity": "per_row" if block_size is None else f"block_{block_size}",
        "rotation": "h128_p_h128",
        "mid_riser": True,
        "act_dtype": "float16",
    }
    if block_size is not None:
        cfg["block_size"] = int(block_size)
    if fmt == 1:
        t8_sorted = sorted(set(int(x) for x in t8_expert_layers))
        if t8_sorted:
            cfg["t8_expert_layers"] = t8_sorted
        t8_dn_only = sorted(set(int(x) for x in t8_down_expert_layers) - set(t8_sorted))
        if t8_dn_only:
            cfg["t8_down_expert_layers"] = t8_dn_only
    else:
        if expert_tiers is None or attn_tiers is None:
            raise ValueError("hrnax-v4 config requires expert_tiers and attn_tiers")
        cfg["expert_tiers"] = [str(x) for x in expert_tiers]
        cfg["attn_tiers"] = [str(x) for x in attn_tiers]
        ht = str(head_tier or "t8")
        if ht not in ("t8", "zipf_t8_t4"):
            raise ValueError(f"invalid head_tier={ht}")
        cfg["head_tier"] = ht
        if ht == "zipf_t8_t4":
            if head_t8_rows is None or int(head_t8_rows) <= 0 or int(head_t8_rows) % 128 != 0:
                raise ValueError(f"zipf_t8_t4 requires positive multiple-of-128 head_t8_rows, got {head_t8_rows}")
            cfg["head_t8_rows"] = int(head_t8_rows)
    if int8_embed:
        cfg["int8_embed"] = True
    return cfg


def inkling2_mini_config_dict() -> Dict[str, Any]:
    """Built-in Inkling 2 Mini architecture config matching `hrnax_ref::spec::Inkling2Arch::mini()`."""
    return {
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
            "sliding_window_size": 1024,
            "sconv_kernel_size": 4,
            "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
            "n_routed_experts": 128,
            "intermediate_size": 1152,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
        },
        "vision_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 23,
            "mlp_ratio": 4.0,
            "native_patch_size": 20,
            "adapter_merge_size": 2,
            "projection_hidden_dim": 4096,
            "projector_bias": False,
            "posemb_grid_size": 32,
            "text_hidden_size": 2304,
        },
    }


def expected_hrnax_manifest(
    cfg: Dict[str, Any],
    block_size: Optional[int] = None,
    t8_expert_layers: Sequence[int] = (),
    t8_down_expert_layers: Sequence[int] = (),
    int8_embed: bool = False,
    format_version: int = 1,
    expert_tiers: Optional[Sequence[str]] = None,
    attn_tiers: Optional[Sequence[str]] = None,
    head_tier: str = "t8",
    head_t8_rows: Optional[int] = None,
) -> List[TensorSpec]:
    """Complete expected `hrnax-v1` / `hrnax-v4` manifest matching `crates/hrnax-ref/src/spec.rs` 1-for-1."""
    t = cfg["text_config"]
    v = cfg["vision_config"]
    h = int(t["hidden_size"])
    n_layers = int(t["num_hidden_layers"])
    vocab = int(t["vocab_size"])
    nq = int(t["num_attention_heads"])
    nkv = int(t["num_key_value_heads"])
    hd = int(t["head_dim"])
    qw = nq * hd
    kvw = nkv * hd
    drel = int(t["d_rel"])
    rel_ext = int(t["rel_extent"])
    win = int(t["sliding_window_size"])
    ks = int(t["sconv_kernel_size"])
    ne = int(t["n_routed_experts"])
    mi = int(t["intermediate_size"])
    lc = t["loop_config"]
    core_start, core_end, rank = int(lc["core_start"]), int(lc["core_end"]), int(lc["gate_rank"])
    looped = core_end - core_start
    t8_set = set(int(x) for x in t8_expert_layers)
    t8_dn_set = set(int(x) for x in t8_down_expert_layers) | t8_set
    fmt = int(format_version)
    if fmt == 4:
        if expert_tiers is None or len(expert_tiers) != n_layers:
            raise ValueError(f"v4 manifest requires {n_layers} expert_tiers")
        if attn_tiers is None or len(attn_tiers) != n_layers:
            raise ValueError(f"v4 manifest requires {n_layers} attn_tiers")

    def scale_shape(rows: Tuple[int, ...], k: int) -> Tuple[int, ...]:
        if block_size is None:
            return rows
        if k % block_size != 0:
            raise ValueError(f"k={k} not divisible by block_size={block_size}")
        return (*rows, k // block_size)

    out: List[TensorSpec] = []

    def add(name: str, dtype: str, shape: Tuple[int, ...], cat: str) -> None:
        out.append(TensorSpec(name=name, dtype=dtype, shape=shape, category=cat))

    llm = "model.llm"
    if int8_embed:
        add(f"{llm}.embed.hrq_w", "I8", (vocab, h), "embed")
        add(f"{llm}.embed.hrq_s", "F16", (vocab, h // 128), "embed")
    else:
        add(f"{llm}.embed.weight", "BF16", (vocab, h), "embed")
    add(f"{llm}.embed_norm.weight", "BF16", (h,), "plain_text")
    add(f"{llm}.norm.weight", "BF16", (h,), "plain_text")

    eff_head_tier = str(head_tier or "t8") if fmt == 4 else "t8"
    if eff_head_tier == "t8":
        add(f"{llm}.unembed.hrq_w", "I8", (vocab, h), "head")
        add(f"{llm}.unembed.hrq_s", "F16", scale_shape((vocab,), h), "head")
        add(f"{llm}.unembed.hrq_su", "F16", (h,), "head")
    elif eff_head_tier == "zipf_t8_t4":
        if head_t8_rows is None or int(head_t8_rows) <= 0 or int(head_t8_rows) % 128 != 0 or int(head_t8_rows) >= vocab:
            raise ValueError(f"head_t8_rows={head_t8_rows} must be in (0, {vocab}) and divisible by 128")
        if h % 2 != 0:
            raise ValueError(f"hidden_size={h} must be even for zipf_t8_t4")
        n8 = int(head_t8_rows)
        n4 = vocab - n8
        add(f"{llm}.unembed.hrq_w_t8", "I8", (n8, h), "head")
        add(f"{llm}.unembed.hrq_s_t8", "F16", scale_shape((n8,), h), "head")
        add(f"{llm}.unembed.hrq_w_t4", "U8", (n4, h // 2), "head")
        add(f"{llm}.unembed.hrq_s_t4", "F16", scale_shape((n4,), h), "head")
        add(f"{llm}.unembed.hrq_su", "F16", (h,), "head")
        add(f"{llm}.unembed.hrq_vocab_perm", "U32", (vocab,), "head")
    else:
        raise ValueError(f"unsupported head_tier={eff_head_tier}")

    for n in range(max(n_layers - 1, 0)):
        sh = (3, h) if is_full_layer(t, n + 1) else (h,)
        add(f"{llm}.attn_res.attn_queries.{n}", "F32", sh, "plain_text")
    for n in range(n_layers):
        add(f"{llm}.attn_res.mlp_queries.{n}", "F32", (h,), "plain_text")
    add(f"{llm}.attn_res.output_query", "F32", (h,), "plain_text")
    for q in ("queries", "kv_queries"):
        add(f"{llm}.middle_cycle_cross_pass_{q}", "F32", (2 * looped, h), "plain_text")

    for l in range(n_layers):
        p = f"{llm}.layers.{l}"
        a = f"{p}.attn"
        full = is_full_layer(t, l)
        a_tier = str(attn_tiers[l]) if (fmt >= 3 and attn_tiers is not None) else "t8"
        if a_tier not in ("t8", "t4", "bf16"):
            raise ValueError(f"layer {l}: unsupported attn_tier={a_tier}")
        for name, out_f, in_f in (
            ("wq_du", qw, h),
            ("wk_dv", kvw, h),
            ("wv_dv", kvw, h),
            ("wr_du", nq * drel, h),
            ("gate_attn", qw, h),
            ("wo_ud", h, qw),
        ):
            if a_tier == "bf16":
                add(f"{a}.{name}.weight", "BF16", (out_f, in_f), "attention")
            elif a_tier == "t4":
                if in_f % 2 != 0:
                    raise ValueError(f"layer {l} {name}: in_f={in_f} must be even for T4")
                add(f"{a}.{name}.hrq_w", "U8", (out_f, in_f // 2), "attention")
                add(f"{a}.{name}.hrq_s", "F16", scale_shape((out_f,), in_f), "attention")
            else:
                add(f"{a}.{name}.hrq_w", "I8", (out_f, in_f), "attention")
                add(f"{a}.{name}.hrq_s", "F16", scale_shape((out_f,), in_f), "attention")
        if a_tier != "bf16":
            if full:
                for grp in ("q_in", "k_in", "v_in"):
                    add(f"{a}.{grp}.hrq_su", "F16", (h,), "attention")
            else:
                add(f"{a}.in.hrq_su", "F16", (h,), "attention")
            add(f"{a}.wo_ud.hrq_su", "F16", (qw,), "attention")

        add(f"{a}.attn_sink_proj.weight", "BF16", (nq, h), "plain_text")
        add(f"{a}.q_l2_clip.scale", "BF16", (nq, hd), "plain_text")
        add(f"{a}.rel_l2_clip.scale", "BF16", (nq, drel), "plain_text")
        add(f"{a}.rel_logits_proj.proj", "BF16", (drel, rel_ext if full else win), "plain_text")
        if full:
            for kv in ("k", "v"):
                add(f"{a}.{kv}_sconv.static_w", "BF16", (ks, kvw), "plain_text")
                add(f"{a}.{kv}_sconv.weight_proj", "BF16", (nkv * ks, h), "plain_text")
            for n in ("q", "k", "v"):
                add(f"{p}.{n}_input_norm.weight", "BF16", (h,), "plain_text")
        else:
            for kv in ("k", "v"):
                add(f"{a}.{kv}_sconv.weight", "BF16", (kvw, 1, ks), "plain_text")
            add(f"{p}.attn_norm.weight", "BF16", (h,), "plain_text")
        add(f"{p}.attn_sconv.weight", "BF16", (h, 1, ks), "plain_text")
        add(f"{p}.mlp_sconv.weight", "BF16", (h, 1, ks), "plain_text")
        add(f"{p}.mlp_norm.weight", "BF16", (h,), "plain_text")
        add(f"{p}.mlp.gate.weight", "BF16", (ne, h), "plain_text")
        add(f"{p}.mlp.gate.bias", "F32", (ne,), "plain_text")

        if fmt >= 3 and expert_tiers is not None:
            e_tier = str(expert_tiers[l])
            if e_tier not in ("t4", "t8"):
                raise ValueError(f"layer {l}: unsupported hrq expert_tier={e_tier}")
            gu_is_t8 = e_tier == "t8"
            dn_is_t8 = e_tier == "t8"
        else:
            gu_is_t8 = l in t8_set
            dn_is_t8 = l in t8_dn_set
        gu_dt = "I8" if gu_is_t8 else "U8"
        dn_dt = "I8" if dn_is_t8 else "U8"
        gu_k = h if gu_is_t8 else h // 2
        dn_k = mi if dn_is_t8 else mi // 2
        add(f"{p}.mlp.experts.gate_up.hrq_w", gu_dt, (ne, 2 * mi, gu_k), "experts")
        add(f"{p}.mlp.experts.gate_up.hrq_s", "F16", scale_shape((ne, 2 * mi), h), "experts")
        add(f"{p}.mlp.experts.gate_up.hrq_su", "F16", (h,), "experts")
        add(f"{p}.mlp.experts.down.hrq_w", dn_dt, (ne, h, dn_k), "experts")
        add(f"{p}.mlp.experts.down.hrq_s", "F16", scale_shape((ne, h), mi), "experts")
        add(f"{p}.mlp.experts.down.hrq_su", "F16", (ne, mi), "experts")

        if is_looped_layer(t, l):
            for g in ("attn", "k", "v", "mlp"):
                cp = f"{p}.controllers.{g}"
                add(f"{cp}.down_weight", "BF16", (rank, 2 * h), "plain_text")
                add(f"{cp}.forget_weight", "BF16", (h, rank), "plain_text")
                add(f"{cp}.gain_weight", "BF16", (h, rank), "plain_text")

    # Vision tower (native BF16 untouched, HR-D5).
    vh = int(v["hidden_size"])
    vm = int(round(float(v["mlp_ratio"]) * vh))
    vb = "model.visual.backbone"
    grid = int(v["posemb_grid_size"])
    patch_in = 3 * int(v["native_patch_size"]) * int(v["native_patch_size"])
    merged = int(v["adapter_merge_size"]) * int(v["adapter_merge_size"]) * vh
    ph = int(v["projection_hidden_dim"])
    proj_bias = bool(v["projector_bias"])

    add(f"{vb}.embeddings.class_embedding", "BF16", (vh,), "vision")
    add(f"{vb}.embeddings.cls_position_embedding", "BF16", (vh,), "vision")
    add(f"{vb}.embeddings.patch_embedding.weight", "BF16", (vh, patch_in), "vision")
    add(f"{vb}.embeddings.position_embedding", "BF16", (grid * grid, vh), "vision")
    for leaf in ("weight", "bias"):
        add(f"{vb}.ln_pre.{leaf}", "BF16", (vh,), "vision")
    for i in range(int(v["num_hidden_layers"])):
        vp = f"{vb}.layers.{i}"
        for ln in ("ln_1", "ln_2"):
            for leaf in ("weight", "bias"):
                add(f"{vp}.{ln}.{leaf}", "BF16", (vh,), "vision")
        for ls in ("ls_1", "ls_2"):
            add(f"{vp}.{ls}.gamma", "BF16", (vh,), "vision")
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            add(f"{vp}.self_attn.{proj}.weight", "BF16", (vh, vh), "vision")
            add(f"{vp}.self_attn.{proj}.bias", "BF16", (vh,), "vision")
        add(f"{vp}.mlp.c_fc.weight", "BF16", (vm, vh), "vision")
        add(f"{vp}.mlp.c_fc.bias", "BF16", (vm,), "vision")
        add(f"{vp}.mlp.c_proj.weight", "BF16", (vh, vm), "vision")
        add(f"{vp}.mlp.c_proj.bias", "BF16", (vh,), "vision")
    add("model.visual.proj_in.weight", "BF16", (ph, merged), "vision")
    if proj_bias:
        add("model.visual.proj_in.bias", "BF16", (ph,), "vision")
    add("model.visual.proj_out.weight", "BF16", (h, ph), "vision")
    if proj_bias:
        add("model.visual.proj_out.bias", "BF16", (h,), "vision")

    return out


def compute_resident_budget(
    cfg: Dict[str, Any],
    block_size: Optional[int] = None,
    t8_expert_layers: Sequence[int] = (),
    t8_down_expert_layers: Sequence[int] = (),
    int8_embed: bool = False,
    format_version: int = 1,
    expert_tiers: Optional[Sequence[str]] = None,
    attn_tiers: Optional[Sequence[str]] = None,
    head_tier: str = "t8",
    head_t8_rows: Optional[int] = None,
) -> Dict[str, int]:
    """Compute exact resident-byte accounting matching `hrnax_ref::spec::resident_budget`."""
    specs = expected_hrnax_manifest(
        cfg,
        block_size=block_size,
        t8_expert_layers=t8_expert_layers,
        t8_down_expert_layers=t8_down_expert_layers,
        int8_embed=int8_embed,
        format_version=format_version,
        expert_tiers=expert_tiers,
        attn_tiers=attn_tiers,
        head_tier=head_tier,
        head_t8_rows=head_t8_rows,
    )
    out = {
        "tensor_count": len(specs),
        "attention_bytes": 0,
        "experts_bytes": 0,
        "head_bytes": 0,
        "embed_bytes": 0,
        "plain_text_bytes": 0,
        "vision_bytes": 0,
        "total_bytes": 0,
    }
    for sp in specs:
        nb = sp.nbytes
        out[f"{sp.category}_bytes"] += nb
        out["total_bytes"] += nb
    return out


# ---------------------------------------------------------------------------
# Strict 8-byte aligned sharded safetensors writer
# ---------------------------------------------------------------------------


def write_safetensors_file(
    path: str,
    entries: Sequence[Tuple[str, str, Tuple[int, ...], bytes]],
) -> int:
    """Write one `.safetensors` shard with 8-byte-aligned space-padded JSON header and contiguous data."""
    header: Dict[str, Any] = {}
    cursor = 0
    for name, dtype, shape, raw in entries:
        count = 1
        for d in shape:
            count *= int(d)
        want_len = count * DTYPE_SIZES[dtype]
        if len(raw) != want_len:
            raise ValueError(
                f"tensor {name} ({dtype} {shape}): got {len(raw)} bytes, expected {want_len}"
            )
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [cursor, cursor + want_len],
        }
        cursor += want_len

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, raw in entries:
            f.write(raw)
    return cursor


class ShardedSafetensorsWriter:
    """Streams tensors into `<= max_shard_bytes` `.safetensors` shards + `model.safetensors.index.json`."""

    def __init__(self, out_dir: str, max_shard_bytes: int = 5 * GIB) -> None:
        self.out_dir = os.path.abspath(out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        self.max_shard_bytes = int(max_shard_bytes)
        self._buf: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
        self._buf_bytes = 0
        self._temp_shards: List[Tuple[str, List[str]]] = []
        self.total_tensor_bytes = 0
        self._seen: set = set()

    def add_raw(self, name: str, dtype: str, shape: Sequence[int], raw: bytes) -> None:
        if name in self._seen:
            raise ValueError(f"duplicate tensor {name}")
        self._seen.add(name)
        sh = tuple(int(d) for d in shape)
        if self._buf and self._buf_bytes + len(raw) > self.max_shard_bytes:
            self._flush_shard()
        self._buf.append((name, dtype, sh, raw))
        self._buf_bytes += len(raw)
        self.total_tensor_bytes += len(raw)

    def add_numpy(self, name: str, arr, dtype_name: Optional[str] = None) -> None:
        import numpy as np

        a = np.ascontiguousarray(arr)
        if dtype_name is None:
            dt_map = {
                np.dtype(np.int8): "I8",
                np.dtype(np.uint8): "U8",
                np.dtype(np.uint32): "U32",
                np.dtype(np.float16): "F16",
                np.dtype(np.float32): "F32",
                np.dtype(np.int32): "I32",
            }
            if a.dtype not in dt_map:
                raise ValueError(f"cannot infer safetensors dtype for {name}: {a.dtype}")
            dtype_name = dt_map[a.dtype]
        self.add_raw(name, dtype_name, a.shape, a.tobytes())

    def _flush_shard(self) -> None:
        if not self._buf:
            return
        idx = len(self._temp_shards) + 1
        tmp_name = f".tmp-shard-{idx:05d}.safetensors"
        tmp_path = os.path.join(self.out_dir, tmp_name)
        write_safetensors_file(tmp_path, self._buf)
        names = [e[0] for e in self._buf]
        self._temp_shards.append((tmp_name, names))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> Dict[str, Any]:
        self._flush_shard()
        total_shards = len(self._temp_shards)
        if total_shards == 0:
            raise RuntimeError("no tensors written to pack")
        weight_map: Dict[str, str] = {}
        shard_files: List[str] = []
        for idx, (tmp_name, names) in enumerate(self._temp_shards, start=1):
            final_name = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
            os.replace(os.path.join(self.out_dir, tmp_name), os.path.join(self.out_dir, final_name))
            shard_files.append(final_name)
            for tname in names:
                weight_map[tname] = final_name
        index_obj = {
            "metadata": {"total_size": self.total_tensor_bytes},
            "weight_map": weight_map,
        }
        with open(os.path.join(self.out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump(index_obj, f, indent=2)
        return {
            "shards": shard_files,
            "tensor_count": len(weight_map),
            "total_size": self.total_tensor_bytes,
        }


# ---------------------------------------------------------------------------
# Full Inkling 2 PTQ quantizer -> sharded `hrnax-v1` pack
# ---------------------------------------------------------------------------


def quantize_inkling2_to_hrnax(
    src_dir: str,
    dst_dir: str,
    calib: Any,
    t8_expert_layers: Sequence[int] = (),
    t8_down_expert_layers: Sequence[int] = (),
    block_size: Optional[int] = None,
    int8_embed: bool = False,
    smooth_alpha: float = 0.5,
    damp_ratio: float = 0.01,
    use_gptq: bool = True,
    refit_scale: bool = True,
    chunk_experts: int = 32,
    min_expert_hits: int = 64,
    max_shard_bytes: int = 5 * GIB,
    sign_seed: int = DEFAULT_SIGN_SEED,
    backend: str = "auto",
    device: str = "cpu",
    clip_steps: Optional[int] = None,
    cd_iters: int = 0,
    gha_iters: int = 0,
) -> Dict[str, Any]:
    """Quantize a native Inkling 2 checkpoint layer-by-layer and emit a verified `hrnax-v1` pack."""
    import numpy as np

    use_torch = False
    torch_mod = None
    torch_dev = None
    if backend in ("auto", "torch"):
        try:
            import torch

            if backend == "torch" or torch.cuda.is_available():
                use_torch = True
                torch_mod = torch
                torch_dev = torch.device(
                    device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
                )
        except ImportError:
            if backend == "torch":
                raise RuntimeError("--backend torch requested, but PyTorch is not installed")

    cfg = load_config(src_dir)
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    h = int(tc["hidden_size"])
    ne = int(tc["n_routed_experts"])
    inter = int(tc["intermediate_size"])
    t8_set = set(int(x) for x in t8_expert_layers)
    t8_dn_set = set(int(x) for x in t8_down_expert_layers) | t8_set

    def _quant_one(w_in, su_inv_f16, h_np, bits: int):
        if use_torch:
            t_w = (
                w_in.to(device=torch_dev, dtype=torch_mod.float64)
                if isinstance(w_in, torch_mod.Tensor)
                else torch_mod.from_numpy(np.asarray(w_in, dtype=np.float64)).to(torch_dev)
            )
            t_su = torch_mod.from_numpy(np.asarray(su_inv_f16, dtype=np.float16)).to(torch_dev)
            t_h = (
                torch_mod.from_numpy(np.asarray(h_np, dtype=np.float64)).to(torch_dev)
                if h_np is not None
                else None
            )
            res = quantize_linear_hrnax_torch(
                t_w,
                t_su,
                h_raw=t_h,
                bits=bits,
                block_size=block_size,
                damp_ratio=damp_ratio,
                use_gptq=use_gptq,
                refit_scale=refit_scale,
                clip_steps=clip_steps,
                cd_iters=cd_iters,
            )
            return res["hrq_w"].cpu().numpy(), res["hrq_s"].cpu().numpy()
        res = quantize_linear_hrnax_np(
            w_in,
            su_inv_f16,
            h_raw=h_np,
            bits=bits,
            block_size=block_size,
            damp_ratio=damp_ratio,
            use_gptq=use_gptq,
            refit_scale=refit_scale,
            clip_steps=clip_steps,
        )
        return res["hrq_w"], res["hrq_s"]

    def _smooth_su(w_list_in, a_rms_np, group_name: str):
        if use_torch:
            t_ws = [
                w.to(device=torch_dev, dtype=torch_mod.float32)
                if isinstance(w, torch_mod.Tensor)
                else torch_mod.from_numpy(np.asarray(w, dtype=np.float32)).to(torch_dev)
                for w in w_list_in
            ]
            t_ar = (
                torch_mod.from_numpy(np.asarray(a_rms_np, dtype=np.float64)).to(torch_dev)
                if a_rms_np is not None
                else None
            )
            su_f16, _ = compute_smoothquant_su_inv_torch(
                t_ws, t_ar, group_name, alpha=smooth_alpha, seed=sign_seed
            )
            return su_f16.cpu().numpy()
        su_f16, _ = compute_smoothquant_su_inv_np(
            w_list_in, a_rms_np, group_name, alpha=smooth_alpha, seed=sign_seed
        )
        return su_f16

    writer = ShardedSafetensorsWriter(dst_dir, max_shard_bytes=max_shard_bytes)

    with SafetensorsStore(src_dir) as store:
        def copy_plain(name: str) -> None:
            m = store.meta(name)
            writer.add_raw(name, m.dtype, m.shape, store.raw_bytes(name))

        # 1. Input embedding (BF16 untouched, or HR-O8 non-rotated block-128 INT8).
        if int8_embed:
            w_emb = store.load_f32_np("model.llm.embed.weight")
            if use_torch:
                q_e, s_e = quantize_embed_int8_torch(
                    torch_mod.from_numpy(w_emb).to(torch_dev), block_size=128
                )
                q_e, s_e = q_e.cpu().numpy(), s_e.cpu().numpy()
            else:
                q_e, s_e = quantize_embed_int8_np(w_emb, block_size=128)
            writer.add_numpy("model.llm.embed.hrq_w", q_e, "I8")
            writer.add_numpy("model.llm.embed.hrq_s", s_e, "F16")
        else:
            copy_plain("model.llm.embed.weight")

        copy_plain("model.llm.embed_norm.weight")
        copy_plain("model.llm.norm.weight")

        # 2. Output head `unembed` (T8).
        w_un = store.load_f32_np("model.llm.unembed.weight")
        un_rms = calib.unembed_rms() if calib is not None else None
        un_h = calib.unembed_h if calib is not None else None
        su_un = _smooth_su([w_un], un_rms, "model.llm.unembed")
        qw_un, qs_un = _quant_one(w_un, su_un, un_h, bits=8)
        writer.add_numpy("model.llm.unembed.hrq_w", qw_un, "I8")
        writer.add_numpy("model.llm.unembed.hrq_s", qs_un, "F16")
        writer.add_numpy("model.llm.unembed.hrq_su", su_un, "F16")

        # 3. Depth-attention & cross-pass queries (plain F32).
        for n in range(max(n_layers - 1, 0)):
            copy_plain(f"model.llm.attn_res.attn_queries.{n}")
        for n in range(n_layers):
            copy_plain(f"model.llm.attn_res.mlp_queries.{n}")
        copy_plain("model.llm.attn_res.output_query")
        copy_plain("model.llm.middle_cycle_cross_pass_queries")
        copy_plain("model.llm.middle_cycle_cross_pass_kv_queries")

        # 4. Layers 0..L-1 (streamed one layer at a time).
        for l in range(n_layers):
            t_l0 = time.monotonic()
            p = f"model.llm.layers.{l}"
            a = f"{p}.attn"
            full = is_full_layer(tc, l)
            st = calib.layers[l] if calib is not None else None

            w_q = store.load_f32_np(f"{a}.wq_du.weight")
            w_k = store.load_f32_np(f"{a}.wk_dv.weight")
            w_v = store.load_f32_np(f"{a}.wv_dv.weight")
            w_r = store.load_f32_np(f"{a}.wr_du.weight")
            w_g = store.load_f32_np(f"{a}.gate_attn.weight")
            w_o = store.load_f32_np(f"{a}.wo_ud.weight")

            if full:
                su_q = _smooth_su(
                    [w_q, w_r, w_g], calib.attn_rms(l, "q_in") if calib else None, f"{a}.q_in"
                )
                su_k = _smooth_su([w_k], calib.attn_rms(l, "k_in") if calib else None, f"{a}.k_in")
                su_v = _smooth_su([w_v], calib.attn_rms(l, "v_in") if calib else None, f"{a}.v_in")
                hq = st.attn_h["q_in"] / max(st.attn_tokens["q_in"], 1) if st else None
                hk = st.attn_h["k_in"] / max(st.attn_tokens["k_in"], 1) if st else None
                hv = st.attn_h["v_in"] / max(st.attn_tokens["v_in"], 1) if st else None
                writer.add_numpy(f"{a}.q_in.hrq_su", su_q, "F16")
                writer.add_numpy(f"{a}.k_in.hrq_su", su_k, "F16")
                writer.add_numpy(f"{a}.v_in.hrq_su", su_v, "F16")
            else:
                su_in = _smooth_su(
                    [w_q, w_k, w_v, w_r, w_g],
                    calib.attn_rms(l, "in") if calib else None,
                    f"{a}.in",
                )
                su_q = su_k = su_v = su_in
                hin = st.attn_h["in"] / max(st.attn_tokens["in"], 1) if st else None
                hq = hk = hv = hin
                writer.add_numpy(f"{a}.in.hrq_su", su_in, "F16")

            for pname, w_mat, su_vec, h_mat in (
                ("wq_du", w_q, su_q, hq),
                ("wk_dv", w_k, su_k, hk),
                ("wv_dv", w_v, su_v, hv),
                ("wr_du", w_r, su_q, hq),
                ("gate_attn", w_g, su_q, hq),
            ):
                qw_m, qs_m = _quant_one(w_mat, su_vec, h_mat, bits=8)
                writer.add_numpy(f"{a}.{pname}.hrq_w", qw_m, "I8")
                writer.add_numpy(f"{a}.{pname}.hrq_s", qs_m, "F16")

            su_o = _smooth_su([w_o], calib.wo_rms(l) if calib else None, f"{a}.wo_ud")
            ho = st.wo_h / max(st.wo_tokens, 1) if st else None
            qw_o, qs_o = _quant_one(w_o, su_o, ho, bits=8)
            writer.add_numpy(f"{a}.wo_ud.hrq_w", qw_o, "I8")
            writer.add_numpy(f"{a}.wo_ud.hrq_s", qs_o, "F16")
            writer.add_numpy(f"{a}.wo_ud.hrq_su", su_o, "F16")

            # Plain layer tensors untouched.
            copy_plain(f"{a}.attn_sink_proj.weight")
            copy_plain(f"{a}.q_l2_clip.scale")
            copy_plain(f"{a}.rel_l2_clip.scale")
            copy_plain(f"{a}.rel_logits_proj.proj")
            if full:
                for kv in ("k", "v"):
                    copy_plain(f"{a}.{kv}_sconv.static_w")
                    copy_plain(f"{a}.{kv}_sconv.weight_proj")
                for n in ("q", "k", "v"):
                    copy_plain(f"{p}.{n}_input_norm.weight")
            else:
                for kv in ("k", "v"):
                    copy_plain(f"{a}.{kv}_sconv.weight")
                copy_plain(f"{p}.attn_norm.weight")
            copy_plain(f"{p}.attn_sconv.weight")
            copy_plain(f"{p}.mlp_sconv.weight")
            copy_plain(f"{p}.mlp_norm.weight")
            copy_plain(f"{p}.mlp.gate.weight")
            copy_plain(f"{p}.mlp.gate.bias")
            if is_looped_layer(tc, l):
                for g in ("attn", "k", "v", "mlp"):
                    cp = f"{p}.controllers.{g}"
                    copy_plain(f"{cp}.down_weight")
                    copy_plain(f"{cp}.forget_weight")
                    copy_plain(f"{cp}.gain_weight")

            # Stacked routed experts (`T4` default, or `T8` per-layer / down_proj-only).
            gu_bits = 8 if l in t8_set else 4
            dn_bits = 8 if l in t8_dn_set else 4
            gu_dt = "I8" if gu_bits == 8 else "U8"
            dn_dt = "I8" if dn_bits == 8 else "U8"
            gu_k_out = h if gu_bits == 8 else h // 2
            dn_k_out = inter if dn_bits == 8 else inter // 2
            gu_s_shape = (ne, 2 * inter) if block_size is None else (ne, 2 * inter, h // block_size)
            dn_s_shape = (ne, h) if block_size is None else (ne, h, inter // block_size)

            # Pass A: compute shared gate_up `su_inv` across all experts via streaming chunk RMS.
            gu_w_rms_sq = np.zeros(h, dtype=np.float64)
            w13_gha_sample = None
            for e0 in range(0, ne, chunk_experts):
                e1 = min(e0 + chunk_experts, ne)
                if use_torch:
                    w13_t = dequantize_native_expert_chunk_torch(
                        store, l, "w13", e0, e1, h, inter, device=str(torch_dev)
                    )
                    if gha_iters > 0 and gu_bits == 4 and w13_gha_sample is None:
                        w13_gha_sample = w13_t[: min(16, int(w13_t.shape[0]))].clone()
                    flat_t = w13_t.to(torch_mod.float64).reshape(-1, h)
                    cur_sq = (flat_t * flat_t).mean(dim=0).cpu().numpy()
                else:
                    w13_c = dequantize_native_expert_chunk_np(store, l, "w13", e0, e1, h, inter)
                    flat = w13_c.astype(np.float64).reshape(-1, h)
                    cur_sq = np.mean(flat * flat, axis=0)
                gu_w_rms_sq = np.maximum(gu_w_rms_sq, cur_sq)
            gu_su = _smooth_su(
                [np.sqrt(gu_w_rms_sq)[None, :]],
                calib.gu_rms(l) if calib else None,
                f"{p}.mlp.experts.gate_up",
            )
            if use_torch and gha_iters > 0 and gu_bits == 4 and w13_gha_sample is not None:
                t_gu_su_opt = optimize_gha_signs_batch_torch(
                    w13_gha_sample,
                    torch_mod.from_numpy(np.asarray(gu_su, dtype=np.float16)).to(torch_dev),
                    bits=4,
                    gha_iters=gha_iters,
                    shared=True,
                    seed=sign_seed + l * 1009,
                )
                gu_su = t_gu_su_opt.cpu().numpy()
                del w13_gha_sample

            gu_w_all = np.empty((ne, 2 * inter, gu_k_out), dtype=np.int8 if gu_bits == 8 else np.uint8)
            gu_s_all = np.empty(gu_s_shape, dtype=np.float16)
            dn_w_all = np.empty((ne, h, dn_k_out), dtype=np.int8 if dn_bits == 8 else np.uint8)
            dn_s_all = np.empty(dn_s_shape, dtype=np.float16)
            dn_su_all = np.empty((ne, inter), dtype=np.float16)

            for e0 in range(0, ne, chunk_experts):
                e1 = min(e0 + chunk_experts, ne)
                if use_torch:
                    w13_c = dequantize_native_expert_chunk_torch(
                        store, l, "w13", e0, e1, h, inter, device=str(torch_dev)
                    )
                    w2_c = dequantize_native_expert_chunk_torch(
                        store, l, "w2", e0, e1, h, inter, device=str(torch_dev)
                    )
                    t_gu_su = torch_mod.from_numpy(np.asarray(gu_su, dtype=np.float16)).to(torch_dev)
                    t_h_gu = (
                        calib.effective_gu_hessian_batch_torch(
                            l, e0, e1, min_expert_hits=min_expert_hits, device=torch_dev
                        )
                        if calib is not None
                        else None
                    )
                    res_gu = quantize_experts_batch_torch(
                        w13_c,
                        t_gu_su,
                        h_raw_b=t_h_gu,
                        bits=gu_bits,
                        block_size=block_size,
                        damp_ratio=damp_ratio,
                        use_gptq=use_gptq,
                        refit_scale=refit_scale,
                        clip_steps=clip_steps,
                        cd_iters=cd_iters,
                    )
                    gu_w_all[e0:e1] = res_gu["hrq_w"].cpu().numpy()
                    gu_s_all[e0:e1] = res_gu["hrq_s"].cpu().numpy()
                    del t_h_gu, res_gu, w13_c

                    dn_su_chunk = np.stack(
                        [
                            _smooth_su(
                                [w2_c[e - e0]],
                                calib.down_expert_rms(l, e) if calib else None,
                                f"{p}.mlp.experts.down.{e}",
                            )
                            for e in range(e0, e1)
                        ],
                        axis=0,
                    )
                    t_dn_su = torch_mod.from_numpy(np.asarray(dn_su_chunk, dtype=np.float16)).to(
                        torch_dev
                    )
                    if gha_iters > 0 and dn_bits == 4:
                        t_dn_su = optimize_gha_signs_batch_torch(
                            w2_c,
                            t_dn_su,
                            bits=4,
                            gha_iters=gha_iters,
                            shared=False,
                            seed=sign_seed + l * 1009 + 500 + e0,
                        )
                    dn_su_all[e0:e1] = t_dn_su.cpu().numpy()
                    t_h_dn = (
                        calib.effective_down_hessian_batch_torch(
                            l, e0, e1, min_expert_hits=min_expert_hits, device=torch_dev
                        )
                        if calib is not None
                        else None
                    )
                    res_dn = quantize_experts_batch_torch(
                        w2_c,
                        t_dn_su,
                        h_raw_b=t_h_dn,
                        bits=dn_bits,
                        block_size=block_size,
                        damp_ratio=damp_ratio,
                        use_gptq=use_gptq,
                        refit_scale=refit_scale,
                        clip_steps=clip_steps,
                        cd_iters=cd_iters,
                    )
                    dn_w_all[e0:e1] = res_dn["hrq_w"].cpu().numpy()
                    dn_s_all[e0:e1] = res_dn["hrq_s"].cpu().numpy()
                    del t_h_dn, res_dn, w2_c
                else:
                    w13_c = dequantize_native_expert_chunk_np(store, l, "w13", e0, e1, h, inter)
                    w2_c = dequantize_native_expert_chunk_np(store, l, "w2", e0, e1, h, inter)
                    for e in range(e0, e1):
                        h_gu = calib.effective_gu_hessian(l, e, min_expert_hits) if calib else None
                        qw_gu, qs_gu = _quant_one(w13_c[e - e0], gu_su, h_gu, bits=gu_bits)
                        gu_w_all[e] = qw_gu
                        gu_s_all[e] = qs_gu

                        dn_su_e = _smooth_su(
                            [w2_c[e - e0]],
                            calib.down_expert_rms(l, e) if calib else None,
                            f"{p}.mlp.experts.down.{e}",
                        )
                        dn_su_all[e] = dn_su_e
                        h_dn = calib.effective_down_hessian(l, e, min_expert_hits) if calib else None
                        qw_dn, qs_dn = _quant_one(w2_c[e - e0], dn_su_e, h_dn, bits=dn_bits)
                        dn_w_all[e] = qw_dn
                        dn_s_all[e] = qs_dn

            ep = f"{p}.mlp.experts"
            writer.add_numpy(f"{ep}.gate_up.hrq_w", gu_w_all, gu_dt)
            writer.add_numpy(f"{ep}.gate_up.hrq_s", gu_s_all, "F16")
            writer.add_numpy(f"{ep}.gate_up.hrq_su", gu_su, "F16")
            writer.add_numpy(f"{ep}.down.hrq_w", dn_w_all, dn_dt)
            writer.add_numpy(f"{ep}.down.hrq_s", dn_s_all, "F16")
            writer.add_numpy(f"{ep}.down.hrq_su", dn_su_all, "F16")
            print(
                f"[quant] layer {l + 1}/{n_layers} "
                f"({'full' if full else 'sliding'}, gu=T{gu_bits}/dn=T{dn_bits}, gha={gha_iters}, cd={cd_iters}) "
                f"in {time.monotonic() - t_l0:.1f}s",
                flush=True,
            )

        # 5. Vision tower (native BF16 untouched, HR-D5).
        vision_names = sorted(k for k in store.tensors if k.startswith("model.visual."))
        for vname in vision_names:
            copy_plain(vname)

    shard_summary = writer.finalize()

    # Write updated config.json with exact `hrnax-v1` `quantization_config`.
    out_cfg = json.loads(json.dumps(cfg))
    out_cfg["quantization_config"] = build_quantization_config(
        block_size=block_size,
        t8_expert_layers=t8_expert_layers,
        t8_down_expert_layers=t8_down_expert_layers,
        int8_embed=int8_embed,
    )
    with open(os.path.join(dst_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, indent=2)

    # Copy tokenizer / chat template / generation config when present.
    copied_aux = []
    for fn in AUX_FILES_TO_COPY:
        sp = os.path.join(src_dir, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(dst_dir, fn))
            copied_aux.append(fn)

    budget = compute_resident_budget(
        out_cfg,
        block_size=block_size,
        t8_expert_layers=t8_expert_layers,
        t8_down_expert_layers=t8_down_expert_layers,
        int8_embed=int8_embed,
    )
    return {
        "dst_dir": os.path.abspath(dst_dir),
        "backend": "torch" if use_torch else "numpy",
        "quantization_config": out_cfg["quantization_config"],
        "shards": shard_summary,
        "copied_aux": copied_aux,
        "budget": budget,
    }


def verify_hrnax_pack(pack_dir: str) -> Dict[str, Any]:
    """Verify an `hrnax-v1` or `hrnax-v4` pack's shard structure, index, config, manifest, and byte budget."""
    cfg = load_config(pack_dir)
    qcfg = cfg.get("quantization_config") or {}
    fmt_ver = int(qcfg.get("format_version", 0))
    if qcfg.get("quant_method") != "hrnax" or fmt_ver not in (1, 4):
        raise ValueError(f"unexpected quantization_config: {qcfg}")
    block_size = qcfg.get("block_size")
    t8_layers = qcfg.get("t8_expert_layers", [])
    t8_down_layers = qcfg.get("t8_down_expert_layers", [])
    int8_embed = bool(qcfg.get("int8_embed", False))
    expert_tiers = qcfg.get("expert_tiers") if fmt_ver == 4 else None
    attn_tiers = qcfg.get("attn_tiers") if fmt_ver == 4 else None
    head_tier = str(qcfg.get("head_tier", "t8")) if fmt_ver == 4 else "t8"
    head_t8_rows = qcfg.get("head_t8_rows") if fmt_ver == 4 else None

    has_full_arch = isinstance(cfg.get("text_config"), dict) and isinstance(cfg.get("vision_config"), dict)
    if has_full_arch:
        expected = expected_hrnax_manifest(
            cfg,
            block_size=block_size,
            t8_expert_layers=t8_layers,
            t8_down_expert_layers=t8_down_layers,
            int8_embed=int8_embed,
            format_version=fmt_ver,
            expert_tiers=expert_tiers,
            attn_tiers=attn_tiers,
            head_tier=head_tier,
            head_t8_rows=head_t8_rows,
        )
        exp_map = {sp.name: sp for sp in expected}
    else:
        exp_map = {}

    index_path = os.path.join(pack_dir, "model.safetensors.index.json")
    with open(index_path, "r", encoding="utf-8") as f:
        idx = json.load(f)
    weight_map = idx["weight_map"]

    with SafetensorsStore(pack_dir) as store:
        # Check shard header alignment & contiguous data structure.
        for sname in store.shard_names:
            spath = os.path.join(pack_dir, sname)
            fsize = os.path.getsize(spath)
            with open(spath, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                if hdr_len % 8 != 0:
                    raise ValueError(f"{sname}: header length {hdr_len} not 8-byte aligned")
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            cursor = 0
            for tname, info in hdr.items():
                if tname == "__metadata__":
                    continue
                b0, b1 = info["data_offsets"]
                if b0 != cursor:
                    raise ValueError(f"{sname}: {tname} offset {b0} != {cursor}")
                cursor = b1
            if fsize != 8 + hdr_len + cursor:
                raise ValueError(f"{sname}: size {fsize} != 8 + {hdr_len} + {cursor}")

        observed = set(store.tensors.keys())
        indexed = set(weight_map.keys())
        if observed != indexed:
            raise ValueError(
                f"index mismatch: {len(indexed - observed)} only in index, {len(observed - indexed)} only in shards"
            )

        if has_full_arch:
            missing = sorted(set(exp_map.keys()) - observed)
            unexpected = sorted(observed - set(exp_map.keys()))
            mismatches = []
            actual_bytes = 0
            for name, sp in exp_map.items():
                if name not in store.tensors:
                    continue
                m = store.meta(name)
                actual_bytes += m.nbytes
                if m.dtype != sp.dtype or m.shape != sp.shape:
                    mismatches.append(
                        f"{name}: got {m.dtype} {m.shape}, want {sp.dtype} {sp.shape}"
                    )
        else:
            missing = []
            unexpected = []
            mismatches = []
            actual_bytes = sum(m.nbytes for m in store.tensors.values())

        if head_tier == "zipf_t8_t4" and "model.llm.unembed.hrq_vocab_perm" in store.tensors:
            vocab = (
                int(cfg["text_config"]["vocab_size"])
                if has_full_arch
                else int(store.meta("model.llm.unembed.hrq_vocab_perm").shape[0])
            )
            perm_bytes = store.raw_bytes("model.llm.unembed.hrq_vocab_perm")
            if len(perm_bytes) == 4 * vocab:
                perm_vals = struct.unpack(f"<{vocab}I", perm_bytes)
                try:
                    validate_vocab_perm_py(perm_vals, vocab)
                except ValueError as exc:
                    mismatches.append(f"model.llm.unembed.hrq_vocab_perm: {exc}")

    if has_full_arch:
        budget = compute_resident_budget(
            cfg,
            block_size=block_size,
            t8_expert_layers=t8_layers,
            t8_down_expert_layers=t8_down_layers,
            int8_embed=int8_embed,
            format_version=fmt_ver,
            expert_tiers=expert_tiers,
            attn_tiers=attn_tiers,
            head_tier=head_tier,
            head_t8_rows=head_t8_rows,
        )
        expected_bytes = budget["total_bytes"]
    else:
        expected_bytes = actual_bytes
        budget = {
            "tensor_count": len(observed),
            "attention_bytes": 0,
            "experts_bytes": 0,
            "head_bytes": 0,
            "embed_bytes": 0,
            "plain_text_bytes": 0,
            "vision_bytes": 0,
            "total_bytes": expected_bytes,
        }
    ok = (
        not missing
        and not unexpected
        and not mismatches
        and actual_bytes == expected_bytes
        and int(idx["metadata"]["total_size"]) == expected_bytes
    )
    return {
        "ok": ok,
        "missing": missing,
        "unexpected": unexpected,
        "mismatches": mismatches,
        "actual_bytes": actual_bytes,
        "expected_bytes": expected_bytes,
        "budget": budget,
    }


def _repack_i8_hrq_rows_to_i4_py(
    w_raw: bytes,
    s_raw: bytes,
    rows: int,
    in_f: int,
) -> Tuple[bytes, bytes]:
    """Dequantize mid-riser `I8` rotated rows (`[rows, in_f]`) and re-quantize to packed `I4` (`U8`)."""
    if in_f % 2 != 0:
        raise ValueError(f"in_features={in_f} must be even for T4")
    if len(w_raw) != rows * in_f or len(s_raw) != rows * 2:
        raise ValueError(f"shape/byte mismatch: w={len(w_raw)} s={len(s_raw)} rows={rows} in_f={in_f}")
    scales = decode_f16_le_py(s_raw)
    vals: List[float] = []
    for r in range(rows):
        s_r = scales[r]
        row_q = struct.unpack_from(f"<{in_f}b", w_raw, r * in_f)
        vals.extend((float(q) + 0.5) * s_r for q in row_q)
    q4, s4 = quantize_row_i4_py(vals, rows, in_f)
    return pack_i4_le_py(q4), encode_f16_le_py(s4)


def build_v4_pack_from_v1(
    src_dir: str,
    dst_dir: str,
    attn_t4_layers: Sequence[int] = (),
    head_tier: str = "zipf_t8_t4",
    head_t8_rows: Optional[int] = None,
    perm: Optional[Sequence[int]] = None,
    token_counts: Optional[Dict[int, int]] = None,
    max_shard_bytes: int = 5 * GIB,
) -> Dict[str, Any]:
    """Convert an `hrnax-v1` pack into a verified `hrnax-v4` pack using pure Python stdlib only."""
    src_abs = os.path.abspath(src_dir)
    dst_abs = os.path.abspath(dst_dir)
    cfg = load_config(src_abs)
    qcfg = cfg.get("quantization_config") or {}
    if qcfg.get("quant_method") != "hrnax" or int(qcfg.get("format_version", 0)) != 1:
        raise ValueError(f"build_v4_pack_from_v1 requires hrnax-v1 source pack, got {qcfg}")
    if qcfg.get("block_size") is not None:
        raise ValueError("build_v4_pack_from_v1 supports per-row scaling only (block_size=None)")

    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        n_layers = int(tc["num_hidden_layers"])
        h = int(tc["hidden_size"])
        vocab = int(tc["vocab_size"])
    else:
        with SafetensorsStore(src_abs) as _st:
            u_meta = _st.meta("model.llm.unembed.hrq_w")
            vocab, h = int(u_meta.shape[0]), int(u_meta.shape[1])
            layer_ids = []
            for k in _st.tensors:
                if k.startswith("model.llm.layers."):
                    parts = k.split(".")
                    if len(parts) > 3 and parts[3].isdigit():
                        layer_ids.append(int(parts[3]))
            if not layer_ids:
                raise ValueError("cannot infer num_hidden_layers from minimal pack")
            n_layers = max(layer_ids) + 1
    t8_exp_set = set(int(x) for x in qcfg.get("t8_expert_layers", []))
    t8_dn_set = set(int(x) for x in qcfg.get("t8_down_expert_layers", []))
    if t8_dn_set - t8_exp_set:
        raise ValueError("build_v4_pack_from_v1 requires symmetric gate_up/down expert tiers per layer")
    attn_t4_set = set(int(x) for x in attn_t4_layers)
    for l in attn_t4_set:
        if not (0 <= l < n_layers):
            raise ValueError(f"attn_t4_layer={l} out of range 0..{n_layers - 1}")

    expert_tiers = ["t8" if l in t8_exp_set else "t4" for l in range(n_layers)]
    attn_tiers = ["t4" if l in attn_t4_set else "t8" for l in range(n_layers)]
    int8_embed = bool(qcfg.get("int8_embed", False))

    eff_head_tier = str(head_tier or "t8")
    if eff_head_tier not in ("t8", "zipf_t8_t4"):
        raise ValueError(f"unsupported head_tier={eff_head_tier}")
    if eff_head_tier == "zipf_t8_t4":
        n8 = int(16384 if (head_t8_rows is None and vocab > 16384) else (head_t8_rows or 0))
        if n8 <= 0 or n8 % 128 != 0 or n8 >= vocab:
            raise ValueError(f"invalid head_t8_rows={n8} for vocab={vocab}")
        if perm is None:
            perm_list = build_zipf_vocab_perm(
                token_counts or {}, vocab, special_ids=inkling2_zipf_pinned_ids(vocab)
            )
        else:
            perm_list = [int(v) for v in perm]
            validate_vocab_perm_py(perm_list, vocab)
    else:
        n8 = None
        perm_list = []

    writer = ShardedSafetensorsWriter(dst_abs, max_shard_bytes=max_shard_bytes)
    handled: set = set()
    attn_t4_prefixes = {f"model.llm.layers.{l}.attn." for l in attn_t4_set}

    with SafetensorsStore(src_abs) as store:
        for name in list(store.tensors.keys()):
            if name in handled:
                continue

            if eff_head_tier == "zipf_t8_t4" and name.startswith("model.llm.unembed."):
                if "model.llm.unembed.hrq_w_t8" not in handled:
                    w_raw = store.raw_bytes("model.llm.unembed.hrq_w")
                    s_raw = store.raw_bytes("model.llm.unembed.hrq_s")
                    su_raw = store.raw_bytes("model.llm.unembed.hrq_su")
                    n4 = vocab - n8  # type: ignore[operator]
                    w8_parts = bytearray()
                    s8_parts = bytearray()
                    w4_src = bytearray()
                    s4_src = bytearray()
                    for r in range(n8):  # type: ignore[arg-type]
                        vid = perm_list[r]
                        w8_parts.extend(w_raw[vid * h : (vid + 1) * h])
                        s8_parts.extend(s_raw[vid * 2 : (vid + 1) * 2])
                    for r in range(n8, vocab):  # type: ignore[arg-type]
                        vid = perm_list[r]
                        w4_src.extend(w_raw[vid * h : (vid + 1) * h])
                        s4_src.extend(s_raw[vid * 2 : (vid + 1) * 2])
                    w4_bytes, s4_bytes = _repack_i8_hrq_rows_to_i4_py(bytes(w4_src), bytes(s4_src), n4, h)
                    perm_bytes = struct.pack(f"<{vocab}I", *perm_list)
                    writer.add_raw("model.llm.unembed.hrq_w_t8", "I8", (n8, h), bytes(w8_parts))  # type: ignore[arg-type]
                    writer.add_raw("model.llm.unembed.hrq_s_t8", "F16", (n8,), bytes(s8_parts))  # type: ignore[arg-type]
                    writer.add_raw("model.llm.unembed.hrq_w_t4", "U8", (n4, h // 2), w4_bytes)
                    writer.add_raw("model.llm.unembed.hrq_s_t4", "F16", (n4,), s4_bytes)
                    writer.add_raw("model.llm.unembed.hrq_su", "F16", (h,), su_raw)
                    writer.add_raw("model.llm.unembed.hrq_vocab_perm", "U32", (vocab,), perm_bytes)
                    handled.update(
                        {
                            "model.llm.unembed.hrq_w",
                            "model.llm.unembed.hrq_s",
                            "model.llm.unembed.hrq_su",
                            "model.llm.unembed.hrq_w_t8",
                        }
                    )
                continue

            if any(name.startswith(pfx) for pfx in attn_t4_prefixes) and (
                name.endswith(".hrq_w") or name.endswith(".hrq_s")
            ):
                base = name[: -len(".hrq_w")] if name.endswith(".hrq_w") else name[: -len(".hrq_s")]
                if f"{base}.hrq_w" not in handled:
                    mw = store.meta(f"{base}.hrq_w")
                    if mw.dtype != "I8" or len(mw.shape) != 2:
                        raise ValueError(f"{base}.hrq_w: expected 2D I8, got {mw.dtype} {mw.shape}")
                    out_f, in_f = int(mw.shape[0]), int(mw.shape[1])
                    w4_bytes, s4_bytes = _repack_i8_hrq_rows_to_i4_py(
                        store.raw_bytes(f"{base}.hrq_w"), store.raw_bytes(f"{base}.hrq_s"), out_f, in_f
                    )
                    writer.add_raw(f"{base}.hrq_w", "U8", (out_f, in_f // 2), w4_bytes)
                    writer.add_raw(f"{base}.hrq_s", "F16", (out_f,), s4_bytes)
                    handled.add(f"{base}.hrq_w")
                    handled.add(f"{base}.hrq_s")
                continue

            m = store.meta(name)
            writer.add_raw(name, m.dtype, m.shape, store.raw_bytes(name))
            handled.add(name)

    shard_summary = writer.finalize()
    out_cfg = json.loads(json.dumps(cfg))
    out_cfg["quantization_config"] = build_quantization_config(
        block_size=None,
        t8_expert_layers=(),
        int8_embed=int8_embed,
        format_version=4,
        expert_tiers=expert_tiers,
        attn_tiers=attn_tiers,
        head_tier=eff_head_tier,
        head_t8_rows=n8,
    )
    with open(os.path.join(dst_abs, "config.json"), "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, indent=2)

    copied_aux: List[str] = []
    for fn in AUX_FILES_TO_COPY:
        sp = os.path.join(src_abs, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(dst_abs, fn))
            copied_aux.append(fn)

    verify = verify_hrnax_pack(dst_abs)
    if not verify["ok"]:
        raise RuntimeError(f"converted hrnax-v4 pack failed verification: {verify}")
    _write_sha256sums(dst_abs)
    return {
        "dst_dir": dst_abs,
        "src_dir": src_abs,
        "quantization_config": out_cfg["quantization_config"],
        "shards": shard_summary,
        "copied_aux": copied_aux,
        "verify": verify,
    }


# ---------------------------------------------------------------------------
# 3-Stage Error-Compensated Sequential PTQ (Prelude -> Looped Core -> Tail)
# ---------------------------------------------------------------------------


def quantize_inkling2_sequential_torch(
    src_dir: str,
    dst_dir: str,
    sequences: Sequence[Sequence[int]],
    t8_expert_layers: Sequence[int] = (),
    t8_down_expert_layers: Sequence[int] = (),
    block_size: Optional[int] = None,
    int8_embed: bool = False,
    smooth_alpha: float = 0.5,
    damp_ratio: float = 0.01,
    use_gptq: bool = True,
    refit_scale: bool = True,
    cd_iters: int = 2,
    gha_iters: int = 0,
    loop_refit: bool = True,
    batch_seqs: int = 64,
    chunk_experts: int = 32,
    min_expert_hits: int = 64,
    max_shard_bytes: int = 5 * GIB,
    sign_seed: int = DEFAULT_SIGN_SEED,
    device: str = "cuda",
    clip_steps: Optional[int] = None,
    per_expert_gu_hessian: bool = True,
    max_gu_expert_bytes_per_layer: int = 512 * 1024 * 1024,
    attn_t4_layers: Sequence[int] = (),
    head_tier: str = "t8",
    head_t8_rows: Optional[int] = None,
    vocab_perm: Optional[Sequence[int]] = None,
    format_version: int = 1,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """3-stage error-compensated sequential PTQ matching Inkling 2's prelude / 3x-loop / tail topology.

    Stage 1 (`L0..core_start-1`): calibrate on native activations, quantize, install into GPU runner.
    Stage 2a (`core_start..core_end-1`): calibrate with quantized prelude across all 3 loop passes,
        quantize, install into GPU runner.
    Stage 2b (`loop_refit=True`): re-collect Hessians on the REAL quantized 3-pass loop residual stream
        and re-quantize the looped-core layers to compensate for 3x loop quantization drift.
    Stage 3 (`core_end..n_layers-1` + `unembed`): calibrate with quantized prelude + quantized 3x loop,
        quantize tail layers & output head, emit verified `hrnax-v1` or `hrnax-v4` pack.
    """
    import numpy as np
    import torch

    from .calibrate import (
        CalibrationResult,
        FastInkling2GPU,
        LayerCalibStats,
        collect_token_counts,
        visit_schedule,
    )

    dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    torch_dev = torch.device(dev_str)
    cfg = load_config(src_dir)
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    vocab_size = int(tc["vocab_size"])
    h = int(tc["hidden_size"])
    qw = int(tc["num_attention_heads"]) * int(tc["head_dim"])
    ne = int(tc["n_routed_experts"])
    inter = int(tc["intermediate_size"])
    lc = tc["loop_config"]
    core_start, core_end = int(lc["core_start"]), int(lc["core_end"])
    t8_set = set(int(x) for x in t8_expert_layers)
    t8_dn_set = set(int(x) for x in t8_down_expert_layers) | t8_set
    attn_t4_set = set(int(x) for x in attn_t4_layers)
    eff_head_tier = str(head_tier or "t8")
    if eff_head_tier not in ("t8", "zipf_t8_t4"):
        raise ValueError(f"unsupported head_tier={eff_head_tier}")
    eff_fmt_ver = 4 if (int(format_version) == 4 or attn_t4_set or eff_head_tier != "t8") else 1
    if eff_fmt_ver == 4 and (t8_dn_set - t8_set):
        raise ValueError("hrnax-v4 requires symmetric gate_up/down expert tiers per layer")
    eff_head_t8_rows: Optional[int] = None
    eff_vocab_perm: Optional[List[int]] = None
    if eff_head_tier == "zipf_t8_t4":
        eff_head_t8_rows = int(16384 if (head_t8_rows is None and vocab_size > 16384) else (head_t8_rows or 0))
        if eff_head_t8_rows <= 0 or eff_head_t8_rows % 128 != 0 or eff_head_t8_rows >= vocab_size:
            raise ValueError(f"invalid head_t8_rows={eff_head_t8_rows} for vocab_size={vocab_size}")
        if vocab_perm is None:
            counts = collect_token_counts(sequences, vocab_size)
            eff_vocab_perm = build_zipf_vocab_perm(
                counts, vocab_size, special_ids=inkling2_zipf_pinned_ids(vocab_size)
            )
        else:
            eff_vocab_perm = [int(v) for v in vocab_perm]
            validate_vocab_perm_py(eff_vocab_perm, vocab_size)

    sched = visit_schedule(tc)
    last_visit_for_layer: Dict[int, int] = {}
    for v_idx, layer, _ in sched:
        last_visit_for_layer[layer] = v_idx

    gu_exp_bytes = ne * h * h * 4
    use_per_exp_gu = per_expert_gu_hessian and (gu_exp_bytes <= max_gu_expert_bytes_per_layer)

    gpu_stats = (
        torch_dev.type == "cuda"
        and (torch.cuda.get_device_properties(torch_dev).total_memory / float(1 << 30)) >= 45.0
    )

    def _alloc_stats(layer_ids: Sequence[int]) -> Dict[int, LayerCalibStats]:
        out: Dict[int, LayerCalibStats] = {}
        for l in layer_ids:
            full = is_full_layer(tc, l)
            grps = ("q_in", "k_in", "v_in") if full else ("in",)
            out[l] = LayerCalibStats(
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
                    torch.zeros((ne, h, h), dtype=torch.float32, device=torch_dev)
                    if (use_per_exp_gu and gpu_stats)
                    else (np.zeros((ne, h, h), dtype=np.float32) if use_per_exp_gu else None)
                ),
                gu_expert_sq=(
                    torch.zeros((ne, h), dtype=torch.float64, device=torch_dev)
                    if gpu_stats
                    else np.zeros((ne, h), dtype=np.float64)
                ),
                down_expert_h=(
                    torch.zeros((ne, inter, inter), dtype=torch.float32, device=torch_dev)
                    if gpu_stats
                    else np.zeros((ne, inter, inter), dtype=np.float32)
                ),
                down_expert_sq=(
                    torch.zeros((ne, inter), dtype=torch.float64, device=torch_dev)
                    if gpu_stats
                    else np.zeros((ne, inter), dtype=np.float64)
                ),
                expert_hits=np.zeros(ne, dtype=np.int64),
            )
        return out

    def _release_stage_stats_gpu(stats_map: Dict[int, LayerCalibStats]) -> None:
        """Free GPU Hessian tensors after a stage's layers are quantized (keeps only small hits summary)."""
        for st in stats_map.values():
            st.down_expert_h = None
            st.down_expert_sq = None
            st.gu_expert_h = None
            st.gu_expert_sq = None
        if torch_dev.type == "cuda":
            torch.cuda.empty_cache()

    def _run_calib_stage(
        runner: FastInkling2GPU,
        target_layers: Sequence[int],
        collect_unembed: bool,
        stage_label: str,
    ) -> Tuple[Dict[int, LayerCalibStats], Optional[Dict[str, Any]]]:
        stats = _alloc_stats(target_layers)
        un_acc = (
            {"h": np.zeros((h, h), dtype=np.float64), "sq": np.zeros(h, dtype=np.float64), "tokens": 0}
            if collect_unembed
            else None
        )
        stop_v = None if collect_unembed else max(last_visit_for_layer[l] for l in target_layers)
        n_batches = (len(sequences) + batch_seqs - 1) // batch_seqs
        t0 = time.monotonic()
        for b_idx, b0 in enumerate(range(0, len(sequences), batch_seqs), start=1):
            batch = sequences[b0 : b0 + batch_seqs]
            runner.forward_logits_batch(
                batch,
                calib_layers=stats,
                unembed_acc=un_acc,
                chunk_experts=chunk_experts,
                compute_logits=False,
                stop_after_visit=stop_v,
            )
            if b_idx == n_batches or b_idx % max(1, n_batches // 2) == 0:
                print(
                    f"[seq-calib:{stage_label}] batch {b_idx}/{n_batches} "
                    f"in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
        return stats, un_acc

    def _smooth_su(w_list_in, a_rms_np, group_name: str):
        t_ws = [
            w.to(device=torch_dev, dtype=torch.float32)
            if isinstance(w, torch.Tensor)
            else torch.from_numpy(np.asarray(w, dtype=np.float32)).to(torch_dev)
            for w in w_list_in
        ]
        t_ar = (
            torch.from_numpy(np.asarray(a_rms_np, dtype=np.float64)).to(torch_dev)
            if a_rms_np is not None
            else None
        )
        su_f16, _ = compute_smoothquant_su_inv_torch(
            t_ws, t_ar, group_name, alpha=smooth_alpha, seed=sign_seed
        )
        return su_f16.cpu().numpy()

    def _quant_one(w_in, su_inv_f16, h_np, bits: int):
        t_w = (
            w_in.to(device=torch_dev, dtype=torch.float64)
            if isinstance(w_in, torch.Tensor)
            else torch.from_numpy(np.asarray(w_in, dtype=np.float64)).to(torch_dev)
        )
        t_su = torch.from_numpy(np.asarray(su_inv_f16, dtype=np.float16)).to(torch_dev)
        t_h = torch.from_numpy(np.asarray(h_np, dtype=np.float64)).to(torch_dev) if h_np is not None else None
        res = quantize_linear_hrnax_torch(
            t_w,
            t_su,
            h_raw=t_h,
            bits=bits,
            block_size=block_size,
            damp_ratio=damp_ratio,
            use_gptq=use_gptq,
            refit_scale=refit_scale,
            clip_steps=clip_steps,
            cd_iters=cd_iters,
        )
        return res["hrq_w"].cpu().numpy(), res["hrq_s"].cpu().numpy()

    def _quantize_layer(store: SafetensorsStore, calib_wrap: CalibrationResult, l: int):
        t_l0 = time.monotonic()
        p = f"model.llm.layers.{l}"
        a = f"{p}.attn"
        full = is_full_layer(tc, l)
        st = calib_wrap.layers[l]

        w_q = store.load_f32_np(f"{a}.wq_du.weight")
        w_k = store.load_f32_np(f"{a}.wk_dv.weight")
        w_v = store.load_f32_np(f"{a}.wv_dv.weight")
        w_r = store.load_f32_np(f"{a}.wr_du.weight")
        w_g = store.load_f32_np(f"{a}.gate_attn.weight")
        w_o = store.load_f32_np(f"{a}.wo_ud.weight")

        attn_out: Dict[str, Any] = {}
        if full:
            su_q = _smooth_su([w_q, w_r, w_g], calib_wrap.attn_rms(l, "q_in"), f"{a}.q_in")
            su_k = _smooth_su([w_k], calib_wrap.attn_rms(l, "k_in"), f"{a}.k_in")
            su_v = _smooth_su([w_v], calib_wrap.attn_rms(l, "v_in"), f"{a}.v_in")
            hq = st.attn_h["q_in"] / max(st.attn_tokens["q_in"], 1)
            hk = st.attn_h["k_in"] / max(st.attn_tokens["k_in"], 1)
            hv = st.attn_h["v_in"] / max(st.attn_tokens["v_in"], 1)
        else:
            su_in = _smooth_su([w_q, w_k, w_v, w_r, w_g], calib_wrap.attn_rms(l, "in"), f"{a}.in")
            su_q = su_k = su_v = su_in
            hq = hk = hv = st.attn_h["in"] / max(st.attn_tokens["in"], 1)
            attn_out["su_in"] = su_in
        attn_out["su_q"], attn_out["su_k"], attn_out["su_v"] = su_q, su_k, su_v

        attn_bits = 4 if l in attn_t4_set else 8
        attn_out["attn_bits"] = attn_bits
        for pname, w_mat, su_vec, h_mat in (
            ("wq_du", w_q, su_q, hq),
            ("wk_dv", w_k, su_k, hk),
            ("wv_dv", w_v, su_v, hv),
            ("wr_du", w_r, su_q, hq),
            ("gate_attn", w_g, su_q, hq),
        ):
            qw_m, qs_m = _quant_one(w_mat, su_vec, h_mat, bits=attn_bits)
            attn_out[f"{pname}_w"] = qw_m
            attn_out[f"{pname}_s"] = qs_m

        su_o = _smooth_su([w_o], calib_wrap.wo_rms(l), f"{a}.wo_ud")
        ho = st.wo_h / max(st.wo_tokens, 1)
        qw_o, qs_o = _quant_one(w_o, su_o, ho, bits=attn_bits)
        attn_out["su_o"] = su_o
        attn_out["wo_ud_w"] = qw_o
        attn_out["wo_ud_s"] = qs_o

        gu_bits = 8 if l in t8_set else 4
        dn_bits = 8 if l in t8_dn_set else 4
        gu_k_out = h if gu_bits == 8 else h // 2
        dn_k_out = inter if dn_bits == 8 else inter // 2
        gu_s_shape = (ne, 2 * inter) if block_size is None else (ne, 2 * inter, h // block_size)
        dn_s_shape = (ne, h) if block_size is None else (ne, h, inter // block_size)

        gu_w_rms_sq = np.zeros(h, dtype=np.float64)
        w13_gha_sample = None
        for e0 in range(0, ne, chunk_experts):
            e1 = min(e0 + chunk_experts, ne)
            w13_t = dequantize_native_expert_chunk_torch(store, l, "w13", e0, e1, h, inter, device=dev_str)
            if gha_iters > 0 and gu_bits == 4 and w13_gha_sample is None:
                w13_gha_sample = w13_t[: min(16, int(w13_t.shape[0]))].clone()
            flat_t = w13_t.to(torch.float64).reshape(-1, h)
            gu_w_rms_sq = np.maximum(gu_w_rms_sq, (flat_t * flat_t).mean(dim=0).cpu().numpy())
        gu_su = _smooth_su([np.sqrt(gu_w_rms_sq)[None, :]], calib_wrap.gu_rms(l), f"{p}.mlp.experts.gate_up")
        if gha_iters > 0 and gu_bits == 4 and w13_gha_sample is not None:
            t_gu_su_opt = optimize_gha_signs_batch_torch(
                w13_gha_sample,
                torch.from_numpy(np.asarray(gu_su, dtype=np.float16)).to(torch_dev),
                bits=4,
                gha_iters=gha_iters,
                shared=True,
                seed=sign_seed + l * 1009,
            )
            gu_su = t_gu_su_opt.cpu().numpy()
            del w13_gha_sample

        gu_w_all = np.empty((ne, 2 * inter, gu_k_out), dtype=np.int8 if gu_bits == 8 else np.uint8)
        gu_s_all = np.empty(gu_s_shape, dtype=np.float16)
        dn_w_all = np.empty((ne, h, dn_k_out), dtype=np.int8 if dn_bits == 8 else np.uint8)
        dn_s_all = np.empty(dn_s_shape, dtype=np.float16)
        dn_su_all = np.empty((ne, inter), dtype=np.float16)

        for e0 in range(0, ne, chunk_experts):
            e1 = min(e0 + chunk_experts, ne)
            w13_c = dequantize_native_expert_chunk_torch(store, l, "w13", e0, e1, h, inter, device=dev_str)
            w2_c = dequantize_native_expert_chunk_torch(store, l, "w2", e0, e1, h, inter, device=dev_str)
            t_gu_su = torch.from_numpy(np.asarray(gu_su, dtype=np.float16)).to(torch_dev)
            t_h_gu = calib_wrap.effective_gu_hessian_batch_torch(
                l, e0, e1, min_expert_hits=min_expert_hits, device=torch_dev
            )
            res_gu = quantize_experts_batch_torch(
                w13_c,
                t_gu_su,
                h_raw_b=t_h_gu,
                bits=gu_bits,
                block_size=block_size,
                damp_ratio=damp_ratio,
                use_gptq=use_gptq,
                refit_scale=refit_scale,
                clip_steps=clip_steps,
                cd_iters=cd_iters,
            )
            gu_w_all[e0:e1] = res_gu["hrq_w"].cpu().numpy()
            gu_s_all[e0:e1] = res_gu["hrq_s"].cpu().numpy()
            del t_h_gu, res_gu, w13_c

            dn_su_chunk = np.stack(
                [
                    _smooth_su([w2_c[e - e0]], calib_wrap.down_expert_rms(l, e), f"{p}.mlp.experts.down.{e}")
                    for e in range(e0, e1)
                ],
                axis=0,
            )
            t_dn_su = torch.from_numpy(np.asarray(dn_su_chunk, dtype=np.float16)).to(torch_dev)
            if gha_iters > 0 and dn_bits == 4:
                t_dn_su = optimize_gha_signs_batch_torch(
                    w2_c,
                    t_dn_su,
                    bits=4,
                    gha_iters=gha_iters,
                    shared=False,
                    seed=sign_seed + l * 1009 + 500 + e0,
                )
            dn_su_all[e0:e1] = t_dn_su.cpu().numpy()
            t_h_dn = calib_wrap.effective_down_hessian_batch_torch(
                l, e0, e1, min_expert_hits=min_expert_hits, device=torch_dev
            )
            res_dn = quantize_experts_batch_torch(
                w2_c,
                t_dn_su,
                h_raw_b=t_h_dn,
                bits=dn_bits,
                block_size=block_size,
                damp_ratio=damp_ratio,
                use_gptq=use_gptq,
                refit_scale=refit_scale,
                clip_steps=clip_steps,
                cd_iters=cd_iters,
            )
            dn_w_all[e0:e1] = res_dn["hrq_w"].cpu().numpy()
            dn_s_all[e0:e1] = res_dn["hrq_s"].cpu().numpy()
            del t_h_dn, res_dn, w2_c

        exp_out = {
            "gu_su": gu_su,
            "gu_w": gu_w_all,
            "gu_s": gu_s_all,
            "dn_w": dn_w_all,
            "dn_s": dn_s_all,
            "dn_su": dn_su_all,
            "exp_bits": gu_bits,
            "gu_bits": gu_bits,
            "dn_bits": dn_bits,
        }
        print(
            f"[seq-quant] layer {l + 1}/{n_layers} ({'full' if full else 'sliding'}, "
            f"gu=T{gu_bits}/dn=T{dn_bits}, gha={gha_iters}, cd={cd_iters}) "
            f"in {time.monotonic() - t_l0:.1f}s",
            flush=True,
        )
        return attn_out, exp_out

    prelude_ids = list(range(0, core_start))
    core_ids = list(range(core_start, core_end))
    tail_ids = list(range(core_end, n_layers))

    quant_layers: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    all_stats: Dict[int, LayerCalibStats] = {}
    un_acc_final: Dict[str, Any] = {}

    with FastInkling2GPU(src_dir, act_f16=False, torch_device=dev_str, load_unembed=False) as runner, SafetensorsStore(
        src_dir
    ) as store:
        # Stage 1: Prelude (L0..core_start-1)
        if prelude_ids:
            st1, _ = _run_calib_stage(runner, prelude_ids, collect_unembed=False, stage_label="prelude")
            all_stats.update(st1)
            cw1 = CalibrationResult(layers=all_stats, unembed_h=None, unembed_sq=None, unembed_tokens=0, coverage={})
            for l in prelude_ids:
                a_out, e_out = _quantize_layer(store, cw1, l)
                quant_layers[l] = (a_out, e_out)
                runner.install_quantized_layer(
                    l, a_out, e_out, e_out["gu_bits"], act_f16=True, dn_bits=e_out["dn_bits"], attn_bits=a_out["attn_bits"]
                )
            _release_stage_stats_gpu(st1)

        # Stage 2a: Looped core (core_start..core_end-1) on quantized prelude
        if core_ids:
            st2, _ = _run_calib_stage(runner, core_ids, collect_unembed=False, stage_label="core_init")
            all_stats.update(st2)
            cw2 = CalibrationResult(layers=all_stats, unembed_h=None, unembed_sq=None, unembed_tokens=0, coverage={})
            for l in core_ids:
                a_out, e_out = _quantize_layer(store, cw2, l)
                quant_layers[l] = (a_out, e_out)
                runner.install_quantized_layer(
                    l, a_out, e_out, e_out["gu_bits"], act_f16=True, dn_bits=e_out["dn_bits"], attn_bits=a_out["attn_bits"]
                )
            _release_stage_stats_gpu(st2)

            # Stage 2b: Optional loop-feedback refit using REAL quantized 3-pass loop activations
            if loop_refit:
                st2b, _ = _run_calib_stage(runner, core_ids, collect_unembed=False, stage_label="core_loop_refit")
                all_stats.update(st2b)
                cw2b = CalibrationResult(layers=all_stats, unembed_h=None, unembed_sq=None, unembed_tokens=0, coverage={})
                for l in core_ids:
                    a_out, e_out = _quantize_layer(store, cw2b, l)
                    quant_layers[l] = (a_out, e_out)
                    runner.install_quantized_layer(
                        l, a_out, e_out, e_out["gu_bits"], act_f16=True, dn_bits=e_out["dn_bits"], attn_bits=a_out["attn_bits"]
                    )
                _release_stage_stats_gpu(st2b)

        # Stage 3: Tail layers + unembed on quantized prelude + quantized 3x loop
        st3, un_acc_final = _run_calib_stage(runner, tail_ids, collect_unembed=True, stage_label="tail_unembed")
        all_stats.update(st3)
        cw3 = CalibrationResult(
            layers=all_stats,
            unembed_h=un_acc_final["h"] / float(max(un_acc_final["tokens"], 1)),
            unembed_sq=un_acc_final["sq"],
            unembed_tokens=int(un_acc_final["tokens"]),
            coverage={},
        )
        for l in tail_ids:
            a_out, e_out = _quantize_layer(store, cw3, l)
            quant_layers[l] = (a_out, e_out)
            runner.install_quantized_layer(
                l, a_out, e_out, e_out["gu_bits"], act_f16=True, dn_bits=e_out["dn_bits"], attn_bits=a_out["attn_bits"]
            )
        _release_stage_stats_gpu(st3)

        # Free runner VRAM (~14-17 GiB) before unembed quantization.
        runner.layers_w.clear()
        runner.close()
        import gc as _gc
        _gc.collect()
        if torch_dev.type == "cuda":
            torch.cuda.empty_cache()

        # Write full verified sharded pack.
        writer = ShardedSafetensorsWriter(dst_dir, max_shard_bytes=max_shard_bytes)

        def copy_plain(name: str) -> None:
            m = store.meta(name)
            writer.add_raw(name, m.dtype, m.shape, store.raw_bytes(name))

        if int8_embed:
            w_emb = store.load_f32_np("model.llm.embed.weight")
            q_e, s_e = quantize_embed_int8_torch(torch.from_numpy(w_emb).to(torch_dev), block_size=128)
            writer.add_numpy("model.llm.embed.hrq_w", q_e.cpu().numpy(), "I8")
            writer.add_numpy("model.llm.embed.hrq_s", s_e.cpu().numpy(), "F16")
        else:
            copy_plain("model.llm.embed.weight")
        copy_plain("model.llm.embed_norm.weight")
        copy_plain("model.llm.norm.weight")

        w_un = store.load_f32_np("model.llm.unembed.weight")
        su_un = _smooth_su([w_un], cw3.unembed_rms(), "model.llm.unembed")
        if eff_head_tier == "zipf_t8_t4":
            t_w_un = torch.from_numpy(w_un)  # keep on CPU; quantize_zipf_head_torch chunks rows to GPU
            t_su_un = torch.from_numpy(np.asarray(su_un, dtype=np.float16)).to(torch_dev)
            t_h_un = torch.from_numpy(np.asarray(cw3.unembed_h, dtype=np.float64)).to(torch_dev) if cw3.unembed_h is not None else None
            z_res = quantize_zipf_head_torch(
                t_w_un,
                t_su_un,
                eff_vocab_perm,  # type: ignore[arg-type]
                eff_head_t8_rows,  # type: ignore[arg-type]
                h_raw=t_h_un,
                damp_ratio=damp_ratio,
                use_gptq=use_gptq,
                refit_scale=refit_scale,
                clip_steps=clip_steps,
                cd_iters=cd_iters,
            )
            writer.add_numpy("model.llm.unembed.hrq_w_t8", z_res["hrq_w_t8"], "I8")
            writer.add_numpy("model.llm.unembed.hrq_s_t8", z_res["hrq_s_t8"], "F16")
            writer.add_numpy("model.llm.unembed.hrq_w_t4", z_res["hrq_w_t4"], "U8")
            writer.add_numpy("model.llm.unembed.hrq_s_t4", z_res["hrq_s_t4"], "F16")
            writer.add_numpy("model.llm.unembed.hrq_su", z_res["hrq_su"], "F16")
            writer.add_numpy("model.llm.unembed.hrq_vocab_perm", z_res["hrq_vocab_perm"], "U32")
            del t_w_un, t_su_un, t_h_un, z_res
        else:
            qw_un, qs_un = _quant_one(w_un, su_un, cw3.unembed_h, bits=8)
            writer.add_numpy("model.llm.unembed.hrq_w", qw_un, "I8")
            writer.add_numpy("model.llm.unembed.hrq_s", qs_un, "F16")
            writer.add_numpy("model.llm.unembed.hrq_su", su_un, "F16")

        for n in range(max(n_layers - 1, 0)):
            copy_plain(f"model.llm.attn_res.attn_queries.{n}")
        for n in range(n_layers):
            copy_plain(f"model.llm.attn_res.mlp_queries.{n}")
        copy_plain("model.llm.attn_res.output_query")
        copy_plain("model.llm.middle_cycle_cross_pass_queries")
        copy_plain("model.llm.middle_cycle_cross_pass_kv_queries")

        for l in range(n_layers):
            p = f"model.llm.layers.{l}"
            a = f"{p}.attn"
            full = is_full_layer(tc, l)
            a_out, e_out = quant_layers[l]
            attn_dt = "I8" if a_out.get("attn_bits", 8) == 8 else "U8"
            if full:
                writer.add_numpy(f"{a}.q_in.hrq_su", a_out["su_q"], "F16")
                writer.add_numpy(f"{a}.k_in.hrq_su", a_out["su_k"], "F16")
                writer.add_numpy(f"{a}.v_in.hrq_su", a_out["su_v"], "F16")
            else:
                writer.add_numpy(f"{a}.in.hrq_su", a_out["su_in"], "F16")
            for pname in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
                writer.add_numpy(f"{a}.{pname}.hrq_w", a_out[f"{pname}_w"], attn_dt)
                writer.add_numpy(f"{a}.{pname}.hrq_s", a_out[f"{pname}_s"], "F16")
            writer.add_numpy(f"{a}.wo_ud.hrq_su", a_out["su_o"], "F16")

            copy_plain(f"{a}.attn_sink_proj.weight")
            copy_plain(f"{a}.q_l2_clip.scale")
            copy_plain(f"{a}.rel_l2_clip.scale")
            copy_plain(f"{a}.rel_logits_proj.proj")
            if full:
                for kv in ("k", "v"):
                    copy_plain(f"{a}.{kv}_sconv.static_w")
                    copy_plain(f"{a}.{kv}_sconv.weight_proj")
                for n in ("q", "k", "v"):
                    copy_plain(f"{p}.{n}_input_norm.weight")
            else:
                for kv in ("k", "v"):
                    copy_plain(f"{a}.{kv}_sconv.weight")
                copy_plain(f"{p}.attn_norm.weight")
            copy_plain(f"{p}.attn_sconv.weight")
            copy_plain(f"{p}.mlp_sconv.weight")
            copy_plain(f"{p}.mlp_norm.weight")
            copy_plain(f"{p}.mlp.gate.weight")
            copy_plain(f"{p}.mlp.gate.bias")
            if is_looped_layer(tc, l):
                for g in ("attn", "k", "v", "mlp"):
                    cp = f"{p}.controllers.{g}"
                    copy_plain(f"{cp}.down_weight")
                    copy_plain(f"{cp}.forget_weight")
                    copy_plain(f"{cp}.gain_weight")

            gu_dt = "I8" if e_out["gu_bits"] == 8 else "U8"
            dn_dt = "I8" if e_out["dn_bits"] == 8 else "U8"
            ep = f"{p}.mlp.experts"
            writer.add_numpy(f"{ep}.gate_up.hrq_w", e_out["gu_w"], gu_dt)
            writer.add_numpy(f"{ep}.gate_up.hrq_s", e_out["gu_s"], "F16")
            writer.add_numpy(f"{ep}.gate_up.hrq_su", e_out["gu_su"], "F16")
            writer.add_numpy(f"{ep}.down.hrq_w", e_out["dn_w"], dn_dt)
            writer.add_numpy(f"{ep}.down.hrq_s", e_out["dn_s"], "F16")
            writer.add_numpy(f"{ep}.down.hrq_su", e_out["dn_su"], "F16")

        vision_names = sorted(k for k in store.tensors if k.startswith("model.visual."))
        for vname in vision_names:
            copy_plain(vname)

    shard_summary = writer.finalize()
    out_cfg = json.loads(json.dumps(cfg))
    expert_tiers = ["t8" if l in t8_set else "t4" for l in range(n_layers)] if eff_fmt_ver == 4 else None
    attn_tiers = ["t4" if l in attn_t4_set else "t8" for l in range(n_layers)] if eff_fmt_ver == 4 else None
    out_cfg["quantization_config"] = build_quantization_config(
        block_size=block_size,
        t8_expert_layers=t8_expert_layers,
        t8_down_expert_layers=t8_down_expert_layers,
        int8_embed=int8_embed,
        format_version=eff_fmt_ver,
        expert_tiers=expert_tiers,
        attn_tiers=attn_tiers,
        head_tier=eff_head_tier if eff_fmt_ver == 4 else None,
        head_t8_rows=eff_head_t8_rows if eff_fmt_ver == 4 else None,
    )
    with open(os.path.join(dst_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, indent=2)

    copied_aux = []
    for fn in AUX_FILES_TO_COPY:
        sp = os.path.join(src_dir, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(dst_dir, fn))
            copied_aux.append(fn)

    budget = compute_resident_budget(
        out_cfg,
        block_size=block_size,
        t8_expert_layers=t8_expert_layers,
        t8_down_expert_layers=t8_down_expert_layers,
        int8_embed=int8_embed,
        format_version=eff_fmt_ver,
        expert_tiers=expert_tiers,
        attn_tiers=attn_tiers,
        head_tier=eff_head_tier,
        head_t8_rows=eff_head_t8_rows,
    )
    _write_sha256sums(dst_dir)
    per_layer_cov = {
        str(l): {
            "min_hits": int(np.min(all_stats[l].expert_hits)),
            "median_hits": float(np.median(all_stats[l].expert_hits)),
            "max_hits": int(np.max(all_stats[l].expert_hits)),
            "below_min_hits": int(np.sum(all_stats[l].expert_hits < min_expert_hits)),
        }
        for l in range(n_layers)
    }
    coverage = {
        "sequential": True,
        "loop_refit": bool(loop_refit),
        "cd_iters": int(cd_iters),
        "gha_iters": int(gha_iters),
        "num_sequences": len(sequences),
        "total_tokens": sum(len(s) for s in sequences),
        "layers": per_layer_cov,
    }
    summary = {
        "dst_dir": os.path.abspath(dst_dir),
        "backend": "torch_sequential",
        "quantization_config": out_cfg["quantization_config"],
        "shards": shard_summary,
        "copied_aux": copied_aux,
        "budget": budget,
    }
    return summary, coverage
