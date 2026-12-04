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
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .qwen4_pack_ple import ROW_ALIGNMENT_BYTES, build_aligned_header, read_safetensors_header, validate_contiguous_safetensors
from .qwen4_ptq import pack_t6_le_np, quantize_row_t6_np
from .qwen4_source import Qwen4TextConfig

DEFAULT_SHARD_MAX_BYTES = 4_500_000_000  # ~4.2 GiB per shard


@dataclass(frozen=True)
class RawTensorSpec:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    data: bytes

    @property
    def nbytes(self) -> int:
        return len(self.data)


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
    if head_t8_rows is not None:
        cfg["head_t8_rows"] = int(head_t8_rows)
    if expert_gu_tier_counts and expert_dn_tier_counts:
        cfg["expert_gu_tier_counts"] = [[int(x) for x in row] for row in expert_gu_tier_counts]
        cfg["expert_dn_tier_counts"] = [[int(x) for x in row] for row in expert_dn_tier_counts]
    else:
        cfg["expert_tier_counts"] = [[int(x) for x in row] for row in expert_tier_counts]
    return cfg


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
