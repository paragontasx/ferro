"""Gate S2 — Trunk-First Error Decomposition & Live Layer RMS Calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .spec import VALID_PROFILES


@dataclass(frozen=True)
class TrunkDecompInput:
    """Isolated and combined non-MoE measurements on `sealed_128` with 100% BF16 MoE."""

    bf16_trunk_top1: float
    quantized_trunk_top1: float
    quantized_trunk_kl: float
    # Map module_name -> isolated (top1_drop_vs_bf16, kl_delta_vs_bf16) when quantized.
    module_isolated_drops: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    zipf_head_isolated_top1: float = 1.0
    zipf_head_isolated_kl: float = 0.0
    int8_embed_kl_delta: Optional[float] = None
    external_table_kl_delta: Optional[float] = None


def decide_gate_s2_trunk(
    decomp: TrunkDecompInput,
    profile: str,
    *,
    min_trunk_top1: float = 0.975,
    max_trunk_kl: float = 0.015,
    max_module_top1_drop: float = 0.005,
    max_module_kl_delta: float = 0.005,
    module_candidate_tiers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Lock non-MoE trunk precisions; auto-promote modules costing > 0.5 pp Top-1 to BF16."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; valid={VALID_PROFILES}")

    promoted_bf16: List[str] = []
    module_tiers: Dict[str, str] = {}

    if profile == "quality":
        for mod in sorted(decomp.module_isolated_drops.keys()):
            module_tiers[mod] = "bf16"
            promoted_bf16.append(mod)
        head_tier = "t8"
        head_tail_codec: Optional[str] = None
        embed_tier = "bf16"
        proj_top1 = decomp.bf16_trunk_top1
        proj_kl = 0.0
        trunk_pass = decomp.bf16_trunk_top1 >= min_trunk_top1
    else:
        cand = module_candidate_tiers or {}
        for mod, (t1_drop, kl_d) in sorted(decomp.module_isolated_drops.items()):
            if t1_drop > max_module_top1_drop or kl_d > max_module_kl_delta:
                module_tiers[mod] = "bf16"
                promoted_bf16.append(mod)
            else:
                module_tiers[mod] = str(cand.get(mod, "t8"))

        proj_top1 = min(
            decomp.bf16_trunk_top1,
            decomp.quantized_trunk_top1
            + sum(max(0.0, decomp.module_isolated_drops[m][0]) for m in promoted_bf16),
        )
        proj_kl = max(
            0.0,
            decomp.quantized_trunk_kl
            - sum(max(0.0, decomp.module_isolated_drops[m][1]) for m in promoted_bf16),
        )

        # Iteratively promote remaining worst-impact modules until projected trunk clears bar.
        if proj_top1 < min_trunk_top1 or proj_kl > max_trunk_kl:
            ranked = sorted(
                (
                    (mod, drops)
                    for mod, drops in decomp.module_isolated_drops.items()
                    if module_tiers.get(mod) != "bf16"
                ),
                key=lambda kv: (kv[1][0], kv[1][1]),
                reverse=True,
            )
            for mod, (t1_drop, kl_d) in ranked:
                module_tiers[mod] = "bf16"
                promoted_bf16.append(mod)
                proj_top1 = min(decomp.bf16_trunk_top1, proj_top1 + max(0.0, t1_drop))
                proj_kl = max(0.0, proj_kl - max(0.0, kl_d))
                if proj_top1 >= min_trunk_top1 and proj_kl <= max_trunk_kl:
                    break

        if decomp.module_isolated_drops and all(v == "bf16" for v in module_tiers.values()):
            proj_top1 = decomp.bf16_trunk_top1
            proj_kl = 0.0

        # Never use BF16 lm_head (~0.5 GiB wasted for 0.00 pp gain [M]).
        if decomp.zipf_head_isolated_top1 >= 0.990 and decomp.zipf_head_isolated_kl <= 0.002:
            head_tier = "zipf_t8_t4"
            head_tail_codec = "dl1_4b_t12"
        else:
            head_tier = "t8"
            head_tail_codec = None

        if decomp.int8_embed_kl_delta is not None and decomp.int8_embed_kl_delta <= 0.0005 and profile == "compact":
            embed_tier = "int8"
        elif decomp.int8_embed_kl_delta is not None and decomp.int8_embed_kl_delta <= 0.0002 and profile == "speed":
            embed_tier = "int8"
        else:
            embed_tier = "bf16"

        trunk_pass = (
            decomp.bf16_trunk_top1 >= min_trunk_top1
            and proj_top1 >= min_trunk_top1
            and proj_kl <= max_trunk_kl
        )

    return {
        "gate_s2_trunk_pass": trunk_pass,
        "profile": profile,
        "module_tiers": module_tiers,
        "promoted_bf16_modules": promoted_bf16,
        "projected_trunk_top1": round(proj_top1, 6),
        "projected_trunk_kl": round(proj_kl, 6),
        "requires_remeasure": bool(promoted_bf16) and profile != "quality",
        "head_tier": head_tier,
        "head_tail_codec": head_tail_codec,
        "embed_tier": embed_tier,
        "external_table_ok": (decomp.external_table_kl_delta is None or decomp.external_table_kl_delta <= 0.0015),
    }


def calibrate_tier_mse_from_rms(measured_rel_rms: Dict[str, float]) -> Dict[str, float]:
    """Convert live 3-5 layer post-PTQ `rel_rms` measurements into calibrated MSE proxies."""
    if "t8" not in measured_rel_rms or "t6" not in measured_rel_rms:
        raise ValueError("measured_rel_rms must include at least 't8' and 't6'")
    mse: Dict[str, float] = {}
    for tier, rms in measured_rel_rms.items():
        if rms <= 0.0 or rms >= 1.0:
            raise ValueError(f"Invalid measured rel_rms={rms} for tier {tier!r} (expected 0 < rms < 1)")
        mse[tier] = float(rms) ** 2

    if not (mse["t8"] < mse["t6"]):
        raise ValueError(f"Non-monotonic measured RMS: t8={measured_rel_rms['t8']} >= t6={measured_rel_rms['t6']}")
    for base_t in ("dl1_4.5b", "dl1_4b_l13", "dl1_4b_t12", "dl1_3b_fast", "dl1_3b", "dl1_2b"):
        if base_t in mse and not (mse["t6"] < mse[base_t]):
            raise ValueError(
                f"Non-monotonic measured RMS: t6={measured_rel_rms['t6']} >= {base_t}={measured_rel_rms[base_t]}"
            )
    return mse
