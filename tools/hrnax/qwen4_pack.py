"""Sharded `hrnax-v6` pack writer & verifier for Qwen4-35B-A3B (`Q1-128G` & `S1-32G`).

Produces packs strictly admitted by `crates/hrnax-format` (`format_version: 6`, `model_family: "qwen4"`):
- `config.json` with exact `quantization_config` fields matching `crates/hrnax-ref/src/spec.rs::QuantizationConfig::v6`
- 64-byte-aligned sharded `model-00001-of-NNNNN.safetensors` + `model.safetensors.index.json`
- `SHA256SUMS.txt` covering every file in the pack (zero `._*` AppleDouble files)
- Interleaves Qwen4 HF chunked `gate_up` -> `[gate, up]` even/odd rows for `mid_softcap_hfull.metal`
- Contiguous `[T8, T6, T4]` expert banks (`hrq_w_t8`, `hrq_w_t6_hi`, `hrq_w_t6_lo`, `hrq_w_t4`, `hrq_s`)
- Optional `INT8 block_128` input embedding (`weight_i8`, `scales_f16`) and `Zipf T8/T4` `lm_head`.

Pure-Python + NumPy (zero PyTorch required to write or verify packs).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .qwen4_pack_ple import (
    ROW_ALIGNMENT_BYTES,
    SafetensorsHeader,
    _f32_array_to_bf16_bytes_numpy,
    build_aligned_header,
    decode_float_chunk_to_f32_numpy,
    read_safetensors_header,
    validate_contiguous_safetensors,
)
from .qwen4_ptq import pack_t5_le_np, pack_t6_le_np, quantize_row_t6_np, unpack_t5_le_np, unpack_t6_le_np
from .qwen4_source import Qwen4TextConfig

DEFAULT_SHARD_MAX_BYTES = 4_200_000_000  # ~3.91 GiB (~4 GiB) per shard
AUX_PACK_FILES: Tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tiktoken.model",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "generation_config.json",
    "chat_template.jinja",
    "chat_template.json",
)


@dataclass(frozen=True)
class RawTensorSpec:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    data: bytes

    @property
    def nbytes(self) -> int:
        return len(self.data)


def unpack_tier_counts_5(
    counts: Sequence[int],
    t3_codec: Optional[str] = None,
) -> Tuple[int, int, int, int, int]:
    """Decode split tier counts into `(n8, n6, n5, n4, n3)`.

    Matches `crates/hrnax-ref/src/spec.rs`:
    - `len == 3`: `[n8, n6, n4]` -> `(n8, n6, 0, n4, 0)`
    - `len == 4` with `t3_codec`: `[n8, n6, n4, n3]` -> `(n8, n6, 0, n4, n3)`
    - `len == 4` without `t3_codec`: legacy Gate G1 `[n8, n6, n5, n4]` -> `(n8, n6, n5, n4, 0)`
    """
    if len(counts) == 3:
        return int(counts[0]), int(counts[1]), 0, int(counts[2]), 0
    if len(counts) == 4:
        if t3_codec is not None:
            return int(counts[0]), int(counts[1]), 0, int(counts[2]), int(counts[3])
        return int(counts[0]), int(counts[1]), int(counts[2]), int(counts[3]), 0
    raise ValueError(f"expected 3 or 4 tier counts, got {counts!r}")


def split_n_mid_riser(
    counts: Sequence[int],
    t4_codec: str = "t4",
    t3_codec: Optional[str] = None,
) -> Optional[int]:
    """Number of leading mid-riser (`+0.5`) experts before Direct-L1 (`0.0` offset) experts, or `None` if all mid-riser."""
    n8, n6, n5, n4, _n3 = unpack_tier_counts_5(counts, t3_codec=t3_codec)
    if str(t4_codec) != "t4":
        return n8 + n6 + n5
    if t3_codec is not None:
        return n8 + n6 + n5 + n4
    return None


def build_qwen4_v6_quantization_config(
    *,
    expert_tier_counts: Sequence[Sequence[int]],
    attn_tiers: Sequence[str],
    head_tier: str = "t8",
    head_t8_rows: Optional[int] = None,
    int8_embed: bool = False,
    shared_expert_tier: str = "t8",
    act_dtype: str = "bfloat16",
    kv_dtype: str = "q8",
    ple_format: str = "external_q8_mmap",
    expert_gu_tier_counts: Optional[Sequence[Sequence[int]]] = None,
    expert_dn_tier_counts: Optional[Sequence[Sequence[int]]] = None,
    t4_codec: Optional[str] = None,
    t3_codec: Optional[str] = None,
    head_tail_codec: Optional[str] = None,
    protocol: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build exact `quantization_config` JSON matching `crates/hrnax-ref/src/spec.rs::QuantizationConfig::v6`."""
    cfg: Dict[str, Any] = {
        "quant_method": "hrnax",
        "format_version": 6,
        "scale_granularity": "per_row",
        "rotation": "h128_p_h128",
        "mid_riser": True,
        "act_dtype": act_dtype,
        "int8_embed": bool(int8_embed),
        "attn_tiers": list(attn_tiers),
        "head_tier": head_tier,
        "kv_dtype": kv_dtype,
        "model_family": "qwen4",
        "shared_expert_tier": shared_expert_tier,
        "ple_format": ple_format,
    }
    if t4_codec is not None and str(t4_codec) != "t4":
        cfg["t4_codec"] = str(t4_codec)
    if t3_codec is not None:
        cfg["t3_codec"] = str(t3_codec)
    if head_tail_codec is not None and str(head_tail_codec) != "t4":
        cfg["head_tail_codec"] = str(head_tail_codec)
    if head_t8_rows is not None:
        cfg["head_t8_rows"] = int(head_t8_rows)
    if expert_gu_tier_counts and expert_dn_tier_counts:
        cfg["expert_gu_tier_counts"] = [[int(x) for x in row] for row in expert_gu_tier_counts]
        cfg["expert_dn_tier_counts"] = [[int(x) for x in row] for row in expert_dn_tier_counts]
    else:
        cfg["expert_tier_counts"] = [[int(x) for x in row] for row in expert_tier_counts]
    if protocol is not None:
        _validate_protocol_provenance(protocol)
        cfg["protocol"] = dict(protocol)
    return cfg


def _validate_protocol_provenance(protocol: Any) -> None:
    """Validate optional `protocol` provenance block matching `hrnax_format::ProtocolProvenance`."""
    if not isinstance(protocol, dict):
        raise ValueError(f"protocol provenance must be a dict, got {type(protocol).__name__}")
    for key in ("name", "version", "profile", "corpus_spec"):
        val = protocol.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"protocol.{key} must be a non-empty string")
    if protocol["profile"] not in ("speed", "quality", "compact"):
        raise ValueError(f"protocol.profile={protocol['profile']!r} must be one of speed|quality|compact")
    if "model_spec" in protocol and protocol["model_spec"] is not None:
        ms = protocol["model_spec"]
        if not isinstance(ms, str) or not ms.strip():
            raise ValueError("protocol.model_spec must be a non-empty string when provided")


def write_qwen4_v6_pack(
    out_dir: Path | str,
    tensors: Sequence[RawTensorSpec],
    quantization_config: Dict[str, Any],
    base_config: Optional[Dict[str, Any]] = None,
    shard_max_bytes: int = DEFAULT_SHARD_MAX_BYTES,
) -> Dict[str, Any]:
    """Write a complete sharded `hrnax-v6` pack with `config.json`, `index.json`, and `SHA256SUMS.txt`."""
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    # Clean any stray AppleDouble files if present.
    for p in list(dst.iterdir()):
        if p.name.startswith("._"):
            p.unlink()

    # Partition tensors deterministically by name into <= shard_max_bytes shards.
    ordered = sorted(tensors, key=lambda t: t.name)
    shards: List[List[RawTensorSpec]] = []
    cur: List[RawTensorSpec] = []
    cur_bytes = 0
    for t in ordered:
        if cur and cur_bytes + t.nbytes > shard_max_bytes:
            shards.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(t)
        cur_bytes += t.nbytes
    if cur:
        shards.append(cur)
    if not shards:
        raise ValueError("cannot write empty hrnax-v6 pack")

    n_shards = len(shards)
    weight_map: Dict[str, str] = {}
    total_tensor_bytes = 0
    written_files: List[str] = []

    for idx, sh_tensors in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        fpath = dst / fname
        specs = [(t.name, t.dtype, t.shape, t.nbytes) for t in sh_tensors]
        hdr_bytes, data_len = build_aligned_header(
            specs,
            metadata={"format": "pt", "hrnax_format_version": "6", "model_family": "qwen4"},
            align_bytes=ROW_ALIGNMENT_BYTES,
        )
        with fpath.open("wb") as fp:
            fp.write(struct.pack("<Q", len(hdr_bytes)))
            fp.write(hdr_bytes)
            for t in sh_tensors:
                fp.write(t.data)
                weight_map[t.name] = fname
        total_tensor_bytes += data_len
        written_files.append(fname)

    # Write model.safetensors.index.json
    index_obj = {
        "metadata": {"total_size": total_tensor_bytes},
        "weight_map": weight_map,
    }
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    written_files.append("model.safetensors.index.json")

    # Write config.json
    cfg_obj = dict(base_config) if base_config is not None else {"model_type": "qwen4_moe"}
    cfg_obj["quantization_config"] = quantization_config
    (dst / "config.json").write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
    written_files.append("config.json")

    # Write SHA256SUMS.txt over all files deterministically.
    sums_lines: List[str] = []
    for fname in sorted(written_files):
        h = hashlib.sha256()
        with (dst / fname).open("rb") as fp:
            while True:
                blk = fp.read(1 << 20)
                if not blk:
                    break
                h.update(blk)
        sums_lines.append(f"{h.hexdigest()}  {fname}")
    (dst / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    return {
        "out_dir": str(dst),
        "shards": n_shards,
        "tensors": len(ordered),
        "total_tensor_bytes": total_tensor_bytes,
        "total_gib": total_tensor_bytes / (1024**3),
        "files": sorted(written_files) + ["SHA256SUMS.txt"],
    }


def verify_qwen4_v6_pack_integrity(pack_dir: Path | str) -> Dict[str, Any]:
    """Verify SHA256SUMS.txt, zero AppleDouble files, and contiguous safetensors headers."""
    root = Path(pack_dir)
    apple_double = [p.name for p in root.iterdir() if p.name.startswith("._")]
    if apple_double:
        raise ValueError(f"found forbidden AppleDouble files: {apple_double}")

    sums_path = root / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise FileNotFoundError(f"missing {sums_path}")
    verified = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split("  ", 1)
        fpath = root / fname
        h = hashlib.sha256()
        with fpath.open("rb") as fp:
            while True:
                blk = fp.read(1 << 20)
                if not blk:
                    break
                h.update(blk)
        got = h.hexdigest()
        if got != expected:
            raise ValueError(f"SHA256 mismatch on {fname}: got {got}, expected {expected}")
        if fname.endswith(".safetensors"):
            hdr = read_safetensors_header(fpath)
            validate_contiguous_safetensors(hdr)
        verified += 1
    return {"pack_dir": str(root), "verified_files": verified, "ok": True}


def write_synthetic_tiny_qwen4_v6_pack(
    out_dir: Path | str,
    sku: str = "q1",
    seed: int = 1234,
) -> Dict[str, Any]:
    """Write a complete, admission-valid tiny Qwen4 `hrnax-v6` pack (`sku='q1'` or `'s1'`) from Python.

    Matches `crates/hrnax-ref/src/spec.rs::expected_manifest_qwen4_v6(&Qwen4Arch::tiny(false), ...)`
    verbatim so cross-language tests can verify Rust `HrnaxPack::open` admits Python-written packs!
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    cfg = Qwen4TextConfig.tiny()
    h = cfg.hidden_size
    hc_w = cfg.hc_width
    hc_r = cfg.hc_lowrank
    ne = cfg.num_experts
    mi = cfg.moe_intermediate_size
    si = cfg.shared_expert_intermediate_size
    conv_dim = cfg.linear_conv_dim
    v_tot = cfg.linear_v_total
    q_out = 2 * cfg.num_attention_heads * cfg.head_dim
    kv_out = cfg.num_key_value_heads * cfg.head_dim
    o_in = cfg.num_attention_heads * cfg.head_dim
    idx_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
    lm = "model.language_model"

    if sku == "q1":
        expert_counts = [[2, 6, 0] for _ in range(cfg.num_hidden_layers)]
        attn_tiers = ["t8", "t8", "t8", "bf16"]
        head_tier = "t8"
        head_t8_rows = None
        int8_embed = False
    elif sku == "s1":
        expert_counts = [[1, 2, 5], [1, 2, 5], [2, 6, 0], [2, 6, 0]]
        attn_tiers = ["t8", "t8", "t8", "t8"]
        head_tier = "zipf_t8_t4"
        head_t8_rows = 128
        int8_embed = True
    else:
        raise ValueError(f"unknown sku {sku!r}")

    qcfg = build_qwen4_v6_quantization_config(
        expert_tier_counts=expert_counts,
        attn_tiers=attn_tiers,
        head_tier=head_tier,
        head_t8_rows=head_t8_rows,
        int8_embed=int8_embed,
        shared_expert_tier="t8",
    )

    tensors: List[RawTensorSpec] = []

    def add_bf16(name: str, shape: Sequence[int]) -> None:
        n = 1
        for d in shape:
            n *= int(d)
        # Deterministic finite BF16 ones/small values (0x3F80 = 1.0 in BF16).
        arr = np.full(n, 0x3C00, dtype="<u2")  # small finite BF16
        tensors.append(RawTensorSpec(name, "BF16", tuple(int(d) for d in shape), arr.tobytes()))

    def add_f32(name: str, shape: Sequence[int]) -> None:
        arr = np.ones(tuple(int(d) for d in shape), dtype="<f4")
        tensors.append(RawTensorSpec(name, "F32", tuple(int(d) for d in shape), arr.tobytes()))

    def add_f16_ones(name: str, shape: Sequence[int]) -> None:
        arr = np.ones(tuple(int(d) for d in shape), dtype="<f2")
        tensors.append(RawTensorSpec(name, "F16", tuple(int(d) for d in shape), arr.tobytes()))

    def add_t8_linear(base: str, n_out: int, k_in: int, own_su: bool) -> None:
        w = rng.integers(-64, 64, size=(n_out, k_in), dtype=np.int8)
        tensors.append(RawTensorSpec(f"{base}.hrq_w", "I8", (n_out, k_in), w.tobytes()))
        add_f16_ones(f"{base}.hrq_s", (n_out,))
        if own_su:
            add_f16_ones(f"{base}.hrq_su", (k_in,))

    # Embed
    if int8_embed:
        from .quant import quantize_embed_int8_np

        w_emb = rng.normal(0.0, 0.05, size=(cfg.vocab_size, h)).astype(np.float32)
        q_i8, sc_f16 = quantize_embed_int8_np(w_emb, block_size=128)
        tensors.append(RawTensorSpec(f"{lm}.embed_tokens.weight_i8", "I8", (cfg.vocab_size, h), q_i8.tobytes()))
        tensors.append(
            RawTensorSpec(f"{lm}.embed_tokens.scales_f16", "F16", (cfg.vocab_size, h // 128), sc_f16.astype("<f2").tobytes())
        )
    else:
        add_bf16(f"{lm}.embed_tokens.weight", (cfg.vocab_size, h))

    # Final hyper-connection mixer
    fhc = f"{lm}.hyper_connection_mixer"
    add_bf16(f"{fhc}.hc_norm.weight", (hc_w,))
    add_bf16(f"{fhc}.input_mix_weight_down.weight", (hc_r, hc_w))
    add_bf16(f"{fhc}.input_mix_weight_up.weight", (hc_w, hc_r))

    # Output head
    if head_tier == "t8":
        add_t8_linear("lm_head", cfg.vocab_size, h, own_su=True)
    else:
        assert head_t8_rows is not None
        n4 = cfg.vocab_size - head_t8_rows
        w8 = rng.integers(-64, 64, size=(head_t8_rows, h), dtype=np.int8)
        w4 = rng.integers(0, 256, size=(n4, h // 2), dtype=np.uint8)
        perm = np.arange(cfg.vocab_size, dtype="<u4")[::-1].copy()
        tensors.append(RawTensorSpec("lm_head.hrq_w_t8", "I8", (head_t8_rows, h), w8.tobytes()))
        add_f16_ones("lm_head.hrq_s_t8", (head_t8_rows,))
        tensors.append(RawTensorSpec("lm_head.hrq_w_t4", "U8", (n4, h // 2), w4.tobytes()))
        add_f16_ones("lm_head.hrq_s_t4", (n4,))
        add_f16_ones("lm_head.hrq_su", (h,))
        tensors.append(RawTensorSpec("lm_head.hrq_vocab_perm", "U32", (cfg.vocab_size,), perm.tobytes()))

    for l in range(cfg.num_hidden_layers):
        p = f"{lm}.layers.{l}"
        if cfg.ple_layer_idx == l:
            ple = f"{p}.ple"
            add_bf16(f"{ple}.key_proj.weight", (hc_w, cfg.ple_embed_dim))
            add_bf16(f"{ple}.value_proj.weight", (h, cfg.ple_embed_dim))
            add_bf16(f"{ple}.conv1d.weight", (hc_w, 1, cfg.ple_conv_kernel_size))
            for nm in ("norm_query", "norm_key", "norm_conv"):
                add_bf16(f"{ple}.{nm}.weight", (hc_w,))

        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc = f"{p}.{hc_name}"
            add_bf16(f"{hc}.hc_norm.weight", (hc_w,))
            add_bf16(f"{hc}.input_mix_weight_down.weight", (hc_r, hc_w))
            add_bf16(f"{hc}.input_mix_weight_up.weight", (hc_w, hc_r))
            add_bf16(f"{hc}.block_inject_weight.weight", (cfg.hc_count, hc_w))

        at = attn_tiers[l]
        if cfg.is_qsa(l):
            sa = f"{p}.self_attn"
            if at == "bf16":
                add_bf16(f"{sa}.q_proj.weight", (q_out, h))
                add_bf16(f"{sa}.k_proj.weight", (kv_out, h))
                add_bf16(f"{sa}.v_proj.weight", (kv_out, h))
                add_bf16(f"{sa}.o_proj.weight", (h, o_in))
            else:
                add_t8_linear(f"{sa}.q_proj", q_out, h, own_su=False)
                add_t8_linear(f"{sa}.k_proj", kv_out, h, own_su=False)
                add_t8_linear(f"{sa}.v_proj", kv_out, h, own_su=False)
                add_f16_ones(f"{sa}.in.hrq_su", (h,))
                add_t8_linear(f"{sa}.o_proj", h, o_in, own_su=True)
            add_bf16(f"{sa}.q_norm.weight", (cfg.head_dim,))
            add_bf16(f"{sa}.k_norm.weight", (cfg.head_dim,))
            add_bf16(f"{sa}.indexer.index_qk_proj.weight", (idx_out, h))
            add_bf16(f"{sa}.indexer.q_layernorm.weight", (cfg.indexer_head_dim,))
            add_bf16(f"{sa}.indexer.k_layernorm.weight", (cfg.indexer_head_dim,))
        else:
            la = f"{p}.linear_attn"
            add_t8_linear(f"{la}.in_proj_qkv", conv_dim, h, own_su=False)
            add_t8_linear(f"{la}.in_proj_z", v_tot, h, own_su=False)
            add_f16_ones(f"{la}.in.hrq_su", (h,))
            add_t8_linear(f"{la}.out_proj", h, v_tot, own_su=True)
            add_bf16(f"{la}.in_proj_a.weight", (cfg.linear_num_value_heads, h))
            add_bf16(f"{la}.in_proj_b.weight", (cfg.linear_num_value_heads, h))
            add_bf16(f"{la}.conv1d.weight", (conv_dim, 1, cfg.linear_conv_kernel_dim))
            add_f32(f"{la}.A_log", (cfg.linear_num_value_heads,))
            add_bf16(f"{la}.dt_bias", (cfg.linear_num_value_heads,))
            add_bf16(f"{la}.norm.weight", (cfg.linear_value_head_dim,))

        # MoE router + shared expert
        mlp = f"{p}.mlp"
        add_bf16(f"{mlp}.gate.weight", (ne, h))
        add_bf16(f"{mlp}.shared_expert_gate.weight", (1, h))
        se = f"{mlp}.shared_expert"
        add_t8_linear(f"{se}.gate_proj", si, h, own_su=False)
        add_t8_linear(f"{se}.up_proj", si, h, own_su=False)
        add_f16_ones(f"{se}.in.hrq_su", (h,))
        add_t8_linear(f"{se}.down_proj", h, si, own_su=True)

        # Contiguous split_t8_t6_t4 routed expert bank
        exp = f"{mlp}.experts"
        n8, n6, n4 = expert_counts[l]
        for proj, n_rows, k_dim in (("gate_up", 2 * mi, h), ("down", h, mi)):
            if n8 > 0:
                w8 = rng.integers(-64, 64, size=(n8, n_rows, k_dim), dtype=np.int8)
                tensors.append(RawTensorSpec(f"{exp}.{proj}.hrq_w_t8", "I8", (n8, n_rows, k_dim), w8.tobytes()))
            if n6 > 0:
                w6_f = rng.normal(0.0, 0.06, size=(n6 * n_rows, k_dim))
                q6, _ = quantize_row_t6_np(w6_f, clip_steps=1)
                w6_hi, w6_lo = pack_t6_le_np(q6.reshape(n6, n_rows, k_dim))
                tensors.append(
                    RawTensorSpec(f"{exp}.{proj}.hrq_w_t6_hi", "U8", (n6, n_rows, k_dim // 2), w6_hi.tobytes())
                )
                tensors.append(
                    RawTensorSpec(f"{exp}.{proj}.hrq_w_t6_lo", "U8", (n6, n_rows, k_dim // 4), w6_lo.tobytes())
                )
            if n4 > 0:
                w4 = rng.integers(0, 256, size=(n4, n_rows, k_dim // 2), dtype=np.uint8)
                tensors.append(RawTensorSpec(f"{exp}.{proj}.hrq_w_t4", "U8", (n4, n_rows, k_dim // 2), w4.tobytes()))
            add_f16_ones(f"{exp}.{proj}.hrq_s", (ne, n_rows))
        add_f16_ones(f"{exp}.gate_up.hrq_su", (h,))
        add_f16_ones(f"{exp}.down.hrq_su", (ne, mi))

    return write_qwen4_v6_pack(out_dir, tensors, qcfg)


# ---------------------------------------------------------------------------
# General Streaming `hrnax-v6` Exporter, Schema Validator, & Pack Reader
# ---------------------------------------------------------------------------


def validate_qwen4_v6_quantization_config(qcfg: Dict[str, Any]) -> None:
    """Validate `quantization_config` strictly against `crates/hrnax-format/src/config.rs`."""
    if qcfg.get("quant_method") != "hrnax":
        raise ValueError(f"quant_method must be 'hrnax', got {qcfg.get('quant_method')!r}")
    if int(qcfg.get("format_version", -1)) != 6:
        raise ValueError(f"format_version must be 6, got {qcfg.get('format_version')!r}")
    if qcfg.get("model_family") != "qwen4":
        raise ValueError(f"model_family must be 'qwen4', got {qcfg.get('model_family')!r}")
    if qcfg.get("scale_granularity") != "per_row" or qcfg.get("block_size") is not None:
        raise ValueError("hrnax-v6 requires scale_granularity='per_row' with no block_size")
    if qcfg.get("rotation") != "h128_p_h128":
        raise ValueError(f"rotation must be 'h128_p_h128', got {qcfg.get('rotation')!r}")
    if qcfg.get("mid_riser") is not True:
        raise ValueError("mid_riser must be True")
    if qcfg.get("act_dtype") not in ("float16", "bfloat16"):
        raise ValueError(f"act_dtype must be 'float16' or 'bfloat16', got {qcfg.get('act_dtype')!r}")
    if qcfg.get("t8_expert_layers") or qcfg.get("expert_tiers"):
        raise ValueError("format_version 6 must omit legacy t8_expert_layers and expert_tiers")

    sym = qcfg.get("expert_tier_counts") or []
    gu_c = qcfg.get("expert_gu_tier_counts") or []
    dn_c = qcfg.get("expert_dn_tier_counts") or []
    has_sym = len(sym) > 0
    has_asym = len(gu_c) > 0 or len(dn_c) > 0
    if has_sym == has_asym:
        raise ValueError(
            "format_version 6 requires either expert_tier_counts or both expert_gu_tier_counts & expert_dn_tier_counts"
        )
    if has_asym and len(gu_c) != len(dn_c):
        raise ValueError(f"expert_gu_tier_counts ({len(gu_c)}) != expert_dn_tier_counts ({len(dn_c)})")

    n_layers = len(sym) if has_sym else len(gu_c)
    attn_tiers = qcfg.get("attn_tiers") or []
    if n_layers == 0 or len(attn_tiers) != n_layers:
        raise ValueError(f"attn_tiers length ({len(attn_tiers)}) must match layers ({n_layers})")

    expected_e: Optional[int] = None
    for l_idx in range(n_layers):
        row_gu = sym[l_idx] if has_sym else gu_c[l_idx]
        row_dn = sym[l_idx] if has_sym else dn_c[l_idx]
        if len(row_gu) not in (3, 4) or len(row_dn) not in (3, 4):
            raise ValueError(f"layer {l_idx}: tier counts must have 3 ([n8,n6,n4]) or 4 ([n8,n6,n5,n4]) entries")
        tot_gu = sum(int(x) for x in row_gu)
        tot_dn = sum(int(x) for x in row_dn)
        if tot_gu <= 0 or tot_gu != tot_dn:
            raise ValueError(f"layer {l_idx}: gate_up expert total ({tot_gu}) != down total ({tot_dn})")
        if expected_e is None:
            expected_e = tot_gu
        elif expected_e != tot_gu:
            raise ValueError(f"layer {l_idx}: total experts {tot_gu} mismatches earlier {expected_e}")

    head_tier = qcfg.get("head_tier", "t8")
    head_t8_rows = qcfg.get("head_t8_rows")
    if head_tier == "zipf_t8_t4":
        if head_t8_rows is None or int(head_t8_rows) <= 0 or (int(head_t8_rows) % 128) != 0:
            raise ValueError(f"zipf_t8_t4 requires head_t8_rows > 0 divisible by 128, got {head_t8_rows!r}")
    elif head_tier == "t8":
        if head_t8_rows is not None:
            raise ValueError("head_t8_rows must be omitted when head_tier is 't8'")
    else:
        raise ValueError(f"unsupported head_tier {head_tier!r}")

    kv_dtype = qcfg.get("kv_dtype")
    if kv_dtype is not None and kv_dtype not in ("f16", "bf16", "f32", "q8"):
        raise ValueError(f"unsupported kv_dtype {kv_dtype!r} for format_version 6")
    t4_codec = qcfg.get("t4_codec")
    if t4_codec is not None and t4_codec not in (
        "t4",
        "dl1_4b",
        "dl1_3b",
        "dl1_2b",
        "dl1_2.5b",
        "dl1_3b_fast",
        "dl1_3.5b",
        "dl1_4b_t12",
        "dl1_4b_l13",
        "dl1_4.5b",
    ):
        raise ValueError(f"unsupported t4_codec {t4_codec!r} for format_version 6")
    t3_codec = qcfg.get("t3_codec")
    if t3_codec is not None and t3_codec not in (
        "dl1_3b",
        "dl1_3b_fast",
        "dl1_2b",
        "dl1_2.5b",
        "dl1_3.5b",
    ):
        raise ValueError(f"unsupported t3_codec {t3_codec!r} for format_version 6")
    head_tail_codec = qcfg.get("head_tail_codec")
    if head_tail_codec is not None and head_tail_codec not in ("t4", "dl1_4b", "dl1_4b_t12"):
        raise ValueError(f"unsupported head_tail_codec {head_tail_codec!r} for format_version 6")
    if "protocol" in qcfg and qcfg["protocol"] is not None:
        _validate_protocol_provenance(qcfg["protocol"])


def _is_torch_tensor(x: Any) -> bool:
    return hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "dtype")


def tensor_to_bf16_spec(name: str, x: Any) -> RawTensorSpec:
    """Serialize a PyTorch tensor or NumPy float array to exact IEEE BF16 `RawTensorSpec`."""
    import numpy as np

    if isinstance(x, RawTensorSpec):
        if x.dtype != "BF16":
            raise ValueError(f"{name}: expected BF16 RawTensorSpec, got {x.dtype}")
        return RawTensorSpec(name, "BF16", x.shape, x.data)
    if _is_torch_tensor(x):
        import torch

        t = x.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        shape = tuple(int(d) for d in t.shape)
        raw = t.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        return RawTensorSpec(name, "BF16", shape, raw)
    arr = np.asarray(x)
    shape = tuple(int(d) for d in arr.shape)
    if arr.dtype == np.uint16:
        return RawTensorSpec(name, "BF16", shape, np.ascontiguousarray(arr, dtype="<u2").tobytes())
    raw = _f32_array_to_bf16_bytes_numpy(np.asarray(arr, dtype=np.float32))
    return RawTensorSpec(name, "BF16", shape, raw)


def tensor_to_f16_spec(
    name: str,
    x: Any,
    *,
    check_positive: bool = False,
    check_nonzero: bool = False,
) -> RawTensorSpec:
    """Serialize to IEEE F16 `RawTensorSpec` with fail-closed `hrnax-format` value validation."""
    import numpy as np

    if isinstance(x, RawTensorSpec):
        if x.dtype != "F16":
            raise ValueError(f"{name}: expected F16 RawTensorSpec, got {x.dtype}")
        arr_f16 = np.frombuffer(x.data, dtype="<f2").reshape(x.shape)
    elif _is_torch_tensor(x):
        import torch

        arr_f16 = x.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy().astype("<f2", copy=False)
    else:
        arr_f16 = np.ascontiguousarray(np.asarray(x, dtype=np.float16), dtype="<f2")

    bits = arr_f16.view("<u2")
    if check_positive:
        # Exact match to crates/hrnax-format/src/admit.rs::bad_scale_bits
        bad = ((bits & 0x8000) != 0) | ((bits & 0x7C00) == 0x7C00) | ((bits & 0x7FFF) == 0)
        if np.any(bad):
            idx = int(np.flatnonzero(bad)[0])
            raise ValueError(f"{name}[{idx}] = F16 0x{int(bits.reshape(-1)[idx]):04x} (must be finite and > 0)")
    elif check_nonzero:
        # Exact match to crates/hrnax-format/src/admit.rs::bad_su_bits
        bad = ((bits & 0x7C00) == 0x7C00) | ((bits & 0x7FFF) == 0)
        if np.any(bad):
            idx = int(np.flatnonzero(bad)[0])
            raise ValueError(f"{name}[{idx}] = F16 0x{int(bits.reshape(-1)[idx]):04x} (must be finite and non-zero)")
    return RawTensorSpec(name, "F16", tuple(int(d) for d in arr_f16.shape), arr_f16.tobytes())


def tensor_to_f32_spec(name: str, x: Any) -> RawTensorSpec:
    import numpy as np

    if isinstance(x, RawTensorSpec):
        return RawTensorSpec(name, x.dtype, x.shape, x.data)
    if _is_torch_tensor(x):
        import torch

        arr = x.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().astype("<f4", copy=False)
    else:
        arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32), dtype="<f4")
    return RawTensorSpec(name, "F32", tuple(int(d) for d in arr.shape), arr.tobytes())


def tensor_to_int_spec(name: str, x: Any, dtype_str: str) -> RawTensorSpec:
    import numpy as np

    if isinstance(x, RawTensorSpec):
        if x.dtype != dtype_str:
            raise ValueError(f"{name}: expected {dtype_str}, got {x.dtype}")
        return RawTensorSpec(name, dtype_str, x.shape, x.data)
    np_dt_map = {"I8": "<i1", "U8": "<u1", "U32": "<u4", "I64": "<i8"}
    if dtype_str not in np_dt_map:
        raise ValueError(f"unsupported integer dtype {dtype_str!r}")
    if _is_torch_tensor(x):
        arr = x.detach().cpu().contiguous().numpy()
    else:
        arr = np.asarray(x)
    out = np.ascontiguousarray(arr, dtype=np_dt_map[dtype_str])
    return RawTensorSpec(name, dtype_str, tuple(int(d) for d in out.shape), out.tobytes())


class StreamingHrnaxV6ShardWriter:
    """Memory-bounded sharded `hrnax-v6` safetensors writer (~4 GiB/shard, zero `._*` files)."""

    def __init__(self, out_dir: Path | str, shard_max_bytes: int = DEFAULT_SHARD_MAX_BYTES) -> None:
        self.dst = Path(out_dir)
        self.dst.mkdir(parents=True, exist_ok=True)
        self.shard_max_bytes = int(shard_max_bytes)
        self._buf: List[RawTensorSpec] = []
        self._buf_bytes = 0
        self._tmp_shards: List[Tuple[Path, List[str], int]] = []
        self._seen_names: set[str] = set()
        self.total_tensor_bytes = 0
        self.total_tensors = 0

    def add(self, spec: RawTensorSpec) -> None:
        if spec.name in self._seen_names:
            raise ValueError(f"duplicate tensor name in hrnax-v6 pack: {spec.name!r}")
        self._seen_names.add(spec.name)
        if self._buf and (self._buf_bytes + spec.nbytes > self.shard_max_bytes):
            self._flush_shard()
        self._buf.append(spec)
        self._buf_bytes += spec.nbytes
        self.total_tensors += 1

    def _flush_shard(self) -> None:
        if not self._buf:
            return
        ordered = sorted(self._buf, key=lambda t: t.name)
        shard_idx = len(self._tmp_shards) + 1
        tmp_path = self.dst / f".tmp-shard-{shard_idx:05d}.safetensors"
        specs = [(t.name, t.dtype, t.shape, t.nbytes) for t in ordered]
        hdr_bytes, data_len = build_aligned_header(
            specs,
            metadata={"format": "pt", "hrnax_format_version": "6", "model_family": "qwen4"},
            align_bytes=ROW_ALIGNMENT_BYTES,
        )
        with tmp_path.open("wb") as fp:
            fp.write(struct.pack("<Q", len(hdr_bytes)))
            fp.write(hdr_bytes)
            for t in ordered:
                fp.write(t.data)
            fp.flush()
            os.fsync(fp.fileno())
        self._tmp_shards.append((tmp_path, [t.name for t in ordered], data_len))
        self.total_tensor_bytes += data_len
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(
        self,
        quantization_config: Dict[str, Any],
        base_config: Optional[Dict[str, Any]] = None,
        aux_source_dir: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        validate_qwen4_v6_quantization_config(quantization_config)
        self._flush_shard()
        if not self._tmp_shards:
            raise ValueError("cannot finalize empty hrnax-v6 pack")

        # Remove stale shards & AppleDouble files before installing final shards.
        for p in list(self.dst.iterdir()):
            if p.name.startswith("._"):
                p.unlink()
            elif p.name.startswith("model-") and p.name.endswith(".safetensors"):
                p.unlink()

        n_shards = len(self._tmp_shards)
        weight_map: Dict[str, str] = {}
        written_files: List[str] = []
        for idx, (tmp_path, tnames, _) in enumerate(self._tmp_shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            os.replace(tmp_path, self.dst / fname)
            for tn in tnames:
                weight_map[tn] = fname
            written_files.append(fname)

        # Copy optional tokenizer/aux metadata files (never AppleDouble or safetensors).
        if aux_source_dir is not None:
            aux_root = Path(aux_source_dir)
            for fname in AUX_PACK_FILES:
                src_p = aux_root / fname
                dst_p = self.dst / fname
                if src_p.is_file() and not fname.startswith("._"):
                    if src_p.resolve() != dst_p.resolve():
                        shutil.copy2(src_p, dst_p)
                    if fname not in written_files:
                        written_files.append(fname)

        def _atomic_text(path: Path, text: str) -> None:
            fd, tmp_s = tempfile.mkstemp(prefix=".tmp-", suffix=path.suffix or ".tmp", dir=str(self.dst))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fp:
                    fp.write(text)
                    fp.flush()
                    os.fsync(fp.fileno())
                os.replace(tmp_s, path)
            except BaseException:
                if os.path.exists(tmp_s):
                    os.unlink(tmp_s)
                raise

        index_obj = {
            "metadata": {"total_size": self.total_tensor_bytes},
            "weight_map": weight_map,
        }
        _atomic_text(
            self.dst / "model.safetensors.index.json",
            json.dumps(index_obj, indent=2, sort_keys=True) + "\n",
        )
        written_files.append("model.safetensors.index.json")

        cfg_obj = dict(base_config) if base_config is not None else {"model_type": "qwen4_moe"}
        cfg_obj["quantization_config"] = quantization_config
        _atomic_text(self.dst / "config.json", json.dumps(cfg_obj, indent=2) + "\n")
        written_files.append("config.json")

        # Clean any stray AppleDouble files that macOS may have created, then emit SHA256SUMS.txt.
        for p in list(self.dst.iterdir()):
            if p.name.startswith("._"):
                p.unlink()

        sums_lines: List[str] = []
        for fname in sorted(set(written_files)):
            h = hashlib.sha256()
            with (self.dst / fname).open("rb") as fp:
                while True:
                    blk = fp.read(1 << 20)
                    if not blk:
                        break
                    h.update(blk)
            sums_lines.append(f"{h.hexdigest()}  {fname}")
        _atomic_text(self.dst / "SHA256SUMS.txt", "\n".join(sums_lines) + "\n")

        return {
            "out_dir": str(self.dst),
            "shards": n_shards,
            "tensors": self.total_tensors,
            "total_tensor_bytes": self.total_tensor_bytes,
            "total_gib": self.total_tensor_bytes / (1024**3),
            "files": sorted(set(written_files)) + ["SHA256SUMS.txt"],
        }


def _emit_hrq_linear_specs(
    writer: StreamingHrnaxV6ShardWriter,
    base: str,
    tier: str,
    entry: Dict[str, Any],
    own_su: bool,
) -> None:
    """Emit one `hrnax-v6` linear projection (`bf16`, `t8`, or `t4`) into `writer`."""
    if tier == "bf16":
        writer.add(tensor_to_bf16_spec(f"{base}.weight", entry["weight"]))
        return
    if tier == "t8":
        writer.add(tensor_to_int_spec(f"{base}.hrq_w", entry["hrq_w"], "I8"))
    elif tier == "t4":
        writer.add(tensor_to_int_spec(f"{base}.hrq_w", entry["hrq_w"], "U8"))
    else:
        raise ValueError(f"{base}: unsupported dense linear tier {tier!r}")
    writer.add(tensor_to_f16_spec(f"{base}.hrq_s", entry["hrq_s"], check_positive=True))
    if own_su:
        writer.add(tensor_to_f16_spec(f"{base}.hrq_su", entry["hrq_su"], check_nonzero=True))


def _emit_split_expert_proj_specs(
    writer: StreamingHrnaxV6ShardWriter,
    base: str,
    counts: Sequence[int],
    entry: Dict[str, Any],
    t3_codec: Optional[str] = None,
) -> None:
    """Emit contiguous split routed-expert tensors (`hrq_w_t8`, `hrq_w_t6_{hi,lo}`, opt `t5`/`t3`, `hrq_w_t4`, `hrq_s`, `hrq_su`)."""
    import numpy as np
    from .quant import pack_i4_le_np

    n8, n6, n5, n4, n3 = unpack_tier_counts_5(counts, t3_codec=t3_codec)

    # Support either pre-packed tensors OR contiguous permuted int8 codes `q_int8 [E, N, K]`.
    if "q_int8" in entry:
        if n3 > 0:
            raise ValueError(f"{base}: q_int8 raw packing does not support Direct-L1 t3_codec; pass hrq_w_t3")
        q_raw = entry["q_int8"]
        q_np = q_raw.detach().cpu().numpy() if _is_torch_tensor(q_raw) else np.asarray(q_raw, dtype=np.int8)
        cursor = 0
        if n8 > 0:
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t8", q_np[cursor : cursor + n8], "I8"))
            cursor += n8
        if n6 > 0:
            w6_hi, w6_lo = pack_t6_le_np(q_np[cursor : cursor + n6])
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t6_hi", w6_hi, "U8"))
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t6_lo", w6_lo, "U8"))
            cursor += n6
        if n5 > 0:
            w5_hi, w5_lo = pack_t5_le_np(q_np[cursor : cursor + n5])
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t5_hi", w5_hi, "U8"))
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t5_lo", w5_lo, "U8"))
            cursor += n5
        if n4 > 0:
            w4 = pack_i4_le_np(q_np[cursor : cursor + n4])
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t4", w4, "U8"))
            cursor += n4
    else:
        if n8 > 0:
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t8", entry["hrq_w_t8"], "I8"))
        if n6 > 0:
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t6_hi", entry["hrq_w_t6_hi"], "U8"))
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t6_lo", entry["hrq_w_t6_lo"], "U8"))
        if n5 > 0:
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t5_hi", entry["hrq_w_t5_hi"], "U8"))
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t5_lo", entry["hrq_w_t5_lo"], "U8"))
        if n4 > 0:
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t4", entry["hrq_w_t4"], "U8"))
        if n3 > 0:
            writer.add(tensor_to_int_spec(f"{base}.hrq_w_t3", entry["hrq_w_t3"], "U8"))

    writer.add(tensor_to_f16_spec(f"{base}.hrq_s", entry["hrq_s"], check_positive=True))
    writer.add(tensor_to_f16_spec(f"{base}.hrq_su", entry["hrq_su"], check_nonzero=True))


def export_qwen4_hrnax_v6_pack(
    out_dir: Path | str,
    *,
    config: Qwen4TextConfig,
    quantization_config: Dict[str, Any],
    embed_entry: Dict[str, Any],
    final_hc: Dict[str, Any],
    head_entry: Dict[str, Any],
    layer_iter: Iterable[Tuple[int, Dict[str, Any]]],
    base_config: Optional[Dict[str, Any]] = None,
    extra_tensors: Optional[Sequence[RawTensorSpec]] = None,
    shard_max_bytes: int = DEFAULT_SHARD_MAX_BYTES,
    aux_source_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Stream-export a complete sharded Qwen4 `hrnax-v6` pack matching `crates/hrnax-ref/src/spec.rs` verbatim.

    Writes ~4 GiB shards (`model-00001-of-NNNNN.safetensors`), `model.safetensors.index.json`,
    validated `config.json`, and `SHA256SUMS.txt` (zero `._*` AppleDouble files).
    """
    validate_qwen4_v6_quantization_config(quantization_config)
    writer = StreamingHrnaxV6ShardWriter(out_dir, shard_max_bytes=shard_max_bytes)
    lm = "model.language_model"

    # 1. Input embeddings (`BF16` for Q1-128G, `INT8 block_128` for S1-32G).
    if bool(quantization_config.get("int8_embed", False)):
        writer.add(tensor_to_int_spec(f"{lm}.embed_tokens.weight_i8", embed_entry["weight_i8"], "I8"))
        writer.add(
            tensor_to_f16_spec(f"{lm}.embed_tokens.scales_f16", embed_entry["scales_f16"], check_positive=True)
        )
    else:
        writer.add(tensor_to_bf16_spec(f"{lm}.embed_tokens.weight", embed_entry["weight"]))

    # 2. Final hyper-connection mixer (BF16).
    fhc = f"{lm}.hyper_connection_mixer"
    writer.add(tensor_to_bf16_spec(f"{fhc}.hc_norm.weight", final_hc["hc_norm"]))
    writer.add(tensor_to_bf16_spec(f"{fhc}.input_mix_weight_down.weight", final_hc["mix_down"]))
    writer.add(tensor_to_bf16_spec(f"{fhc}.input_mix_weight_up.weight", final_hc["mix_up"]))

    # 3. Output unembed head (`T8` or `Zipf T8/T4`).
    head_tier = quantization_config.get("head_tier", "t8")
    if head_tier == "t8":
        writer.add(tensor_to_int_spec("lm_head.hrq_w", head_entry["hrq_w"], "I8"))
        writer.add(tensor_to_f16_spec("lm_head.hrq_s", head_entry["hrq_s"], check_positive=True))
        writer.add(tensor_to_f16_spec("lm_head.hrq_su", head_entry["hrq_su"], check_nonzero=True))
    elif head_tier == "zipf_t8_t4":
        writer.add(tensor_to_int_spec("lm_head.hrq_w_t8", head_entry["hrq_w_t8"], "I8"))
        writer.add(tensor_to_f16_spec("lm_head.hrq_s_t8", head_entry["hrq_s_t8"], check_positive=True))
        writer.add(tensor_to_int_spec("lm_head.hrq_w_t4", head_entry["hrq_w_t4"], "U8"))
        writer.add(tensor_to_f16_spec("lm_head.hrq_s_t4", head_entry["hrq_s_t4"], check_positive=True))
        writer.add(tensor_to_f16_spec("lm_head.hrq_su", head_entry["hrq_su"], check_nonzero=True))
        writer.add(tensor_to_int_spec("lm_head.hrq_vocab_perm", head_entry["hrq_vocab_perm"], "U32"))
    else:
        raise ValueError(f"unsupported head_tier {head_tier!r}")

    attn_tiers = list(quantization_config["attn_tiers"])
    shared_tier = str(quantization_config.get("shared_expert_tier", "t8"))
    sym_counts = quantization_config.get("expert_tier_counts")
    gu_counts_all = quantization_config.get("expert_gu_tier_counts") or sym_counts
    dn_counts_all = quantization_config.get("expert_dn_tier_counts") or sym_counts
    assert gu_counts_all is not None and dn_counts_all is not None

    # 4. Stream layers 0..L-1 one at a time.
    seen_layers: set[int] = set()
    for l_idx, ld in layer_iter:
        seen_layers.add(int(l_idx))
        p = f"{lm}.layers.{l_idx}"

        if config.ple_layer_idx == l_idx:
            ple = ld["ple"]
            pp = f"{p}.ple"
            writer.add(tensor_to_bf16_spec(f"{pp}.key_proj.weight", ple["key_proj"]))
            writer.add(tensor_to_bf16_spec(f"{pp}.value_proj.weight", ple["value_proj"]))
            writer.add(tensor_to_bf16_spec(f"{pp}.conv1d.weight", ple["conv1d"]))
            writer.add(tensor_to_bf16_spec(f"{pp}.norm_query.weight", ple["norm_query"]))
            writer.add(tensor_to_bf16_spec(f"{pp}.norm_key.weight", ple["norm_key"]))
            writer.add(tensor_to_bf16_spec(f"{pp}.norm_conv.weight", ple["norm_conv"]))

        for key_hc, hc_name in (("attn_hc", "attn_hyper_connection"), ("mlp_hc", "mlp_hyper_connection")):
            hc = ld[key_hc]
            hp = f"{p}.{hc_name}"
            writer.add(tensor_to_bf16_spec(f"{hp}.hc_norm.weight", hc["hc_norm"]))
            writer.add(tensor_to_bf16_spec(f"{hp}.input_mix_weight_down.weight", hc["mix_down"]))
            writer.add(tensor_to_bf16_spec(f"{hp}.input_mix_weight_up.weight", hc["mix_up"]))
            writer.add(tensor_to_bf16_spec(f"{hp}.block_inject_weight.weight", hc["inject"]))

        at = str(attn_tiers[l_idx])
        attn = ld["attn"]
        if config.is_qsa(l_idx):
            sa = f"{p}.self_attn"
            _emit_hrq_linear_specs(writer, f"{sa}.q_proj", at, attn["q_proj"], own_su=False)
            _emit_hrq_linear_specs(writer, f"{sa}.k_proj", at, attn["k_proj"], own_su=False)
            _emit_hrq_linear_specs(writer, f"{sa}.v_proj", at, attn["v_proj"], own_su=False)
            if at != "bf16":
                writer.add(tensor_to_f16_spec(f"{sa}.in.hrq_su", attn["in_su"], check_nonzero=True))
            _emit_hrq_linear_specs(writer, f"{sa}.o_proj", at, attn["o_proj"], own_su=True)
            writer.add(tensor_to_bf16_spec(f"{sa}.q_norm.weight", attn["q_norm"]))
            writer.add(tensor_to_bf16_spec(f"{sa}.k_norm.weight", attn["k_norm"]))
            writer.add(tensor_to_bf16_spec(f"{sa}.indexer.index_qk_proj.weight", attn["indexer_qk_proj"]))
            writer.add(tensor_to_bf16_spec(f"{sa}.indexer.q_layernorm.weight", attn["indexer_q_norm"]))
            writer.add(tensor_to_bf16_spec(f"{sa}.indexer.k_layernorm.weight", attn["indexer_k_norm"]))
        else:
            la = f"{p}.linear_attn"
            _emit_hrq_linear_specs(writer, f"{la}.in_proj_qkv", at, attn["in_proj_qkv"], own_su=False)
            _emit_hrq_linear_specs(writer, f"{la}.in_proj_z", at, attn["in_proj_z"], own_su=False)
            if at != "bf16":
                writer.add(tensor_to_f16_spec(f"{la}.in.hrq_su", attn["in_su"], check_nonzero=True))
            _emit_hrq_linear_specs(writer, f"{la}.out_proj", at, attn["out_proj"], own_su=True)
            writer.add(tensor_to_bf16_spec(f"{la}.in_proj_a.weight", attn["in_proj_a"]))
            writer.add(tensor_to_bf16_spec(f"{la}.in_proj_b.weight", attn["in_proj_b"]))
            writer.add(tensor_to_bf16_spec(f"{la}.conv1d.weight", attn["conv1d"]))
            writer.add(tensor_to_f32_spec(f"{la}.A_log", attn["A_log"]))
            writer.add(tensor_to_bf16_spec(f"{la}.dt_bias", attn["dt_bias"]))
            writer.add(tensor_to_bf16_spec(f"{la}.norm.weight", attn["norm"]))

        mlp = f"{p}.mlp"
        moe = ld["moe"]
        writer.add(tensor_to_bf16_spec(f"{mlp}.gate.weight", moe["router"]))
        writer.add(tensor_to_bf16_spec(f"{mlp}.shared_expert_gate.weight", moe["shared_expert_gate"]))

        se = f"{mlp}.shared_expert"
        sh = moe["shared_expert"]
        _emit_hrq_linear_specs(writer, f"{se}.gate_proj", shared_tier, sh["gate_proj"], own_su=False)
        _emit_hrq_linear_specs(writer, f"{se}.up_proj", shared_tier, sh["up_proj"], own_su=False)
        if shared_tier != "bf16":
            writer.add(tensor_to_f16_spec(f"{se}.in.hrq_su", sh["in_su"], check_nonzero=True))
        _emit_hrq_linear_specs(writer, f"{se}.down_proj", shared_tier, sh["down_proj"], own_su=True)

        exp = f"{mlp}.experts"
        t3_codec = quantization_config.get("t3_codec")
        _emit_split_expert_proj_specs(writer, f"{exp}.gate_up", gu_counts_all[l_idx], moe["gate_up"], t3_codec=t3_codec)
        _emit_split_expert_proj_specs(writer, f"{exp}.down", dn_counts_all[l_idx], moe["down"], t3_codec=t3_codec)

    if len(seen_layers) != config.num_hidden_layers:
        raise ValueError(f"exported {len(seen_layers)} layers, expected {config.num_hidden_layers}")

    if extra_tensors:
        for spec in extra_tensors:
            writer.add(spec)

    return writer.finalize(
        quantization_config=quantization_config,
        base_config=base_config,
        aux_source_dir=aux_source_dir,
    )


class HrnaxV6PackReader:
    """Header-only streaming reader for exported Qwen4 `hrnax-v6` packs (NumPy + optional PyTorch)."""

    def __init__(self, pack_dir: Path | str) -> None:
        self.root = Path(pack_dir)
        cfg_path = self.root / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"missing {cfg_path}")
        self.raw_config: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        if "quantization_config" not in self.raw_config:
            raise ValueError(f"{cfg_path} missing quantization_config")
        self.quantization_config: Dict[str, Any] = dict(self.raw_config["quantization_config"])
        validate_qwen4_v6_quantization_config(self.quantization_config)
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

    def read_raw(self, name: str) -> Tuple[str, Tuple[int, ...], bytes]:
        if name not in self._weight_map:
            raise KeyError(f"tensor {name!r} not found in {self.root}")
        path = self._weight_map[name]
        hdr = self._header_for(path)
        entry = hdr.tensors[name]
        with path.open("rb") as fp:
            fp.seek(hdr.data_start + entry.begin)
            raw = fp.read(entry.nbytes)
        if len(raw) != entry.nbytes:
            raise IOError(f"short read on {name!r} from {path}")
        return entry.dtype, entry.shape, raw

    def read_numpy(self, name: str) -> Any:
        import numpy as np

        dtype, shape, raw = self.read_raw(name)
        if dtype == "I8":
            return np.frombuffer(raw, dtype="<i1").reshape(shape).copy()
        if dtype == "U8":
            return np.frombuffer(raw, dtype="<u1").reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(shape).copy()
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if dtype == "U32":
            return np.frombuffer(raw, dtype="<u4").reshape(shape).copy()
        if dtype == "I64":
            return np.frombuffer(raw, dtype="<i8").reshape(shape).copy()
        if dtype == "BF16":
            n = 1
            for d in shape:
                n *= d
            return decode_float_chunk_to_f32_numpy(raw, "BF16", 1, n).reshape(shape)
        raise ValueError(f"unsupported dtype {dtype} for {name!r}")

    def read_torch(self, name: str, device: str = "cpu", dtype: Optional[Any] = None) -> Any:
        import torch

        st_dtype, shape, raw = self.read_raw(name)
        if st_dtype == "BF16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
        elif st_dtype == "F16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(shape)
        elif st_dtype == "F32":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape)
        elif st_dtype == "I8":
            t = torch.frombuffer(bytearray(raw), dtype=torch.int8).reshape(shape)
        elif st_dtype == "U8":
            t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape)
        elif st_dtype == "U32":
            # PyTorch uint32 support varies across older versions; view via int32 -> int64 safely.
            import numpy as np

            arr = np.frombuffer(raw, dtype="<u4").reshape(shape).astype(np.int64)
            t = torch.from_numpy(arr)
        elif st_dtype == "I64":
            t = torch.frombuffer(bytearray(raw), dtype=torch.int64).reshape(shape)
        else:
            raise ValueError(f"unsupported dtype {st_dtype} for {name!r}")
        if dtype is not None:
            return t.to(device=device, dtype=dtype, copy=True)
        return t.to(device=device, copy=True)

    def unpack_split_proj_np(self, base: str, counts: Sequence[int]) -> Any:
        """Read and unpack a contiguous split expert projection into signed `int8 [E, N, K]`."""
        import numpy as np
        from .quant import unpack_i4_le_np

        t4_codec = str(self.quantization_config.get("t4_codec") or "t4")
        t3_codec = self.quantization_config.get("t3_codec")
        n8, n6, n5, n4, n3 = unpack_tier_counts_5(counts, t3_codec=t3_codec)
        parts: List[Any] = []
        if n8 > 0:
            parts.append(self.read_numpy(f"{base}.hrq_w_t8").astype(np.int8))
        if n6 > 0:
            parts.append(
                unpack_t6_le_np(self.read_numpy(f"{base}.hrq_w_t6_hi"), self.read_numpy(f"{base}.hrq_w_t6_lo"))
            )
        if n5 > 0:
            parts.append(
                unpack_t5_le_np(self.read_numpy(f"{base}.hrq_w_t5_hi"), self.read_numpy(f"{base}.hrq_w_t5_lo"))
            )
        if n4 > 0:
            raw_t4 = self.read_numpy(f"{base}.hrq_w_t4")
            if t4_codec == "t4":
                parts.append(unpack_i4_le_np(raw_t4))
            else:
                from .direct_l1_trellis import unpack_dl1_stream_np

                parts.append(unpack_dl1_stream_np(raw_t4, t4_codec))
        if n3 > 0:
            from .direct_l1_trellis import unpack_dl1_stream_np

            raw_t3 = self.read_numpy(f"{base}.hrq_w_t3")
            parts.append(unpack_dl1_stream_np(raw_t3, str(t3_codec)))
        return np.concatenate(parts, axis=0)
