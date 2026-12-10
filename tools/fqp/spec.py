"""Declarative `ModelSpec`, `ProtocolProfile`, and `ProtocolProvenance` for `FQP v1.0.0`."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import FQP_CORPUS_SPEC, FQP_PROTOCOL_NAME, FQP_VERSION

VALID_PROFILES: Tuple[str, ...] = ("speed", "quality", "compact")
VALID_TOPOLOGIES: Tuple[str, ...] = ("standard", "looped", "hybrid")
VALID_TOKENIZER_FAMILIES: Tuple[str, ...] = ("qwen4", "inkling2", "generic")
MAX_HFULL_BLOCKS = 32  # NB = K / 128 <= 32 => K <= 4096 (1024-thread TG limit in Metal)


@dataclass(frozen=True)
class ProtocolProvenance:
    """Matches Rust `hrnax_ref::ProtocolProvenance` field-for-field."""

    name: str = FQP_PROTOCOL_NAME
    version: str = FQP_VERSION
    profile: str = "speed"
    corpus_spec: str = FQP_CORPUS_SPEC
    model_spec: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "version": self.version,
            "profile": self.profile,
            "corpus_spec": self.corpus_spec,
        }
        if self.model_spec:
            out["model_spec"] = self.model_spec
        return out


@dataclass(frozen=True)
class DrafterSpec:
    enabled: bool
    drafter_type: str
    tap_layers: Tuple[int, ...]
    tap_semantics: str
    is_causal: bool


@dataclass(frozen=True)
class ModelSpec:
    model_family: str
    model_spec_id: str
    topology: str
    tokenizer_family: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    num_experts: int
    top_k: int
    moe_inter: int
    moe_k_dims: Tuple[int, ...]
    dense_k_dims: Tuple[int, ...]
    keep_bf16_modules: Tuple[str, ...]
    external_tables: Dict[str, str] = field(default_factory=dict)
    loop_range: Optional[Tuple[int, int]] = None
    loop_repeats: int = 1
    early_floor_layers: int = 2
    tail_floor_layers: int = 2
    default_moe_budget_gib_speed: float = 20.5
    default_moe_budget_gib_quality: float = 25.0
    drafter: Optional[DrafterSpec] = None
    notes: str = ""


def _load_structured_file(path: Path) -> Dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(raw)
        except ImportError:
            data = json.loads(raw)
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"ModelSpec {path} must decode to a JSON/YAML object")
    return data


def load_model_spec(path: Path | str) -> ModelSpec:
    p = Path(path)
    d = _load_structured_file(p)
    dr_raw = d.get("drafter")
    drafter: Optional[DrafterSpec] = None
    if isinstance(dr_raw, dict):
        drafter = DrafterSpec(
            enabled=bool(dr_raw.get("enabled", True)),
            drafter_type=str(dr_raw.get("type", "dflash2")),
            tap_layers=tuple(int(x) for x in dr_raw.get("tap_layers", ())),
            tap_semantics=str(dr_raw.get("tap_semantics", "")),
            is_causal=bool(dr_raw.get("is_causal", False)),
        )
    lr = d.get("loop_range")
    loop_range = (int(lr[0]), int(lr[1])) if isinstance(lr, (list, tuple)) and len(lr) == 2 else None
    spec = ModelSpec(
        model_family=str(d["model_family"]),
        model_spec_id=str(d.get("model_spec_id", d["model_family"])),
        topology=str(d["topology"]),
        tokenizer_family=str(d.get("tokenizer_family", "generic")),
        num_layers=int(d["num_layers"]),
        hidden_size=int(d["hidden_size"]),
        vocab_size=int(d["vocab_size"]),
        num_experts=int(d["num_experts"]),
        top_k=int(d["top_k"]),
        moe_inter=int(d["moe_inter"]),
        moe_k_dims=tuple(int(x) for x in d["moe_k_dims"]),
        dense_k_dims=tuple(int(x) for x in d.get("dense_k_dims", ())),
        keep_bf16_modules=tuple(str(x) for x in d.get("keep_bf16_modules", ())),
        external_tables={str(k): str(v) for k, v in dict(d.get("external_tables", {})).items()},
        loop_range=loop_range,
        loop_repeats=int(d.get("loop_repeats", 1)),
        early_floor_layers=int(d.get("early_floor_layers", 2)),
        tail_floor_layers=int(d.get("tail_floor_layers", 2)),
        default_moe_budget_gib_speed=float(d.get("default_moe_budget_gib_speed", 20.5)),
        default_moe_budget_gib_quality=float(d.get("default_moe_budget_gib_quality", 25.0)),
        drafter=drafter,
        notes=str(d.get("notes", "")),
    )
    validate_model_spec(spec)
    return spec


def validate_model_spec(spec: ModelSpec) -> None:
    if spec.topology not in VALID_TOPOLOGIES:
        raise ValueError(f"Unsupported topology {spec.topology!r}; expected {VALID_TOPOLOGIES}")
    if spec.tokenizer_family not in VALID_TOKENIZER_FAMILIES:
        raise ValueError(
            f"Unsupported tokenizer_family {spec.tokenizer_family!r}; expected {VALID_TOKENIZER_FAMILIES}"
        )
    if spec.num_layers <= 0 or spec.num_experts <= 0 or spec.top_k <= 0:
        raise ValueError("num_layers, num_experts, top_k must be > 0")
    if spec.hidden_size % 128 != 0:
        raise ValueError(f"hidden_size={spec.hidden_size} must be divisible by 128 for H_full")

    # H_full requires K % 128 == 0 and NB = K / 128 <= 32 (K <= 4096).
    for k in spec.moe_k_dims:
        if k <= 0 or k % 128 != 0:
            raise ValueError(f"MoE K={k} must be non-zero and divisible by 128 for H_full")
        if k // 128 > MAX_HFULL_BLOCKS:
            raise ValueError(f"MoE K={k} exceeds single-pass H_full limit (K <= 4096 / NB <= 32)")

    for k in spec.dense_k_dims:
        if k <= 0 or k % 128 != 0:
            raise ValueError(f"Dense quantizable K={k} must be divisible by 128")
        if k // 128 > MAX_HFULL_BLOCKS:
            raise ValueError(
                f"Dense K={k} exceeds single-pass H_full limit (K <= 4096); move that module to keep_bf16_modules"
            )

    bf16_set = set(spec.keep_bf16_modules)
    for required_fragile in ("routers", "norms"):
        if required_fragile not in bf16_set:
            raise ValueError(f"Fragile module '{required_fragile}' must be protected in keep_bf16_modules")

    if spec.topology == "looped":
        if spec.loop_range is None or spec.loop_repeats <= 1:
            raise ValueError("Looped topology requires loop_range=(start, end) and loop_repeats > 1")
        if not ("attn_res" in bf16_set or "hc_mixers" in bf16_set):
            raise ValueError("Looped topology must protect residual mixers ('attn_res' or 'hc_mixers') in keep_bf16_modules")

    if spec.drafter is not None and spec.drafter.enabled:
        if not spec.drafter.tap_layers or not spec.drafter.tap_semantics:
            raise ValueError("Enabled drafter requires explicit tap_layers and tap_semantics")


def builtin_model_spec_path(family: str) -> Path:
    base = Path(__file__).resolve().parent / "models"
    mapping = {
        "qwen4": base / "qwen4_35b_a3b.json",
        "qwen4_35b_a3b": base / "qwen4_35b_a3b.json",
        "inkling2": base / "inkling2_mini.json",
        "inkling2_mini": base / "inkling2_mini.json",
    }
    key = family.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unknown builtin model spec {family!r}; valid={sorted(mapping)}")
    return mapping[key]
