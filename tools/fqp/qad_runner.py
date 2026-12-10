"""Two-tier FQP QAD refinement policy (`Step 3A` + conditional `dl1_viterbi_sparse`) & dispatchers."""

from __future__ import annotations

from typing import Any, Dict

from .spec import VALID_PROFILES


def build_step3a_config(model_family: str) -> Dict[str, Any]:
    """Canonical ultra-gentle Step 3A hyperparameters (0 bit-flips, 0 bake-in loss)."""
    return {
        "mode": "step3a",
        "model_family": model_family,
        "freeze": ["q_codes", "routers", "hrq_su", "attn", "unembed", "external_tables"],
        "train": ["expert_hrq_s", "trunk_rmsnorms", "residual_mixers"],
        "lr_scale": 2e-5,
        "lr_norm_mixer": 3e-6,
        "grad_accum": 32,
        "grad_clip": 0.5,
        "l2_anchor": 1e-3,
        "hidden_w": 0.5,
        "boundary_w": 3.0,
        "early_stop_split": "val_64",
    }


def decide_qad_escalation(
    eval_report: Dict[str, Any],
    *,
    profile: str,
    current_stage: str,
    has_dl1_tier: bool = True,
) -> Dict[str, Any]:
    """Never relax the >= 95.0% Speed floor; escalate Tier 1 -> Tier 2 -> +MoE budget."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}")

    passed = bool(eval_report.get("eval_pass", False))
    if passed:
        return {"action": "accept", "next_mode": None, "reason": "All profile Clean Blind bars passed."}

    if profile == "compact":
        return {
            "action": "accept_compact_below_floor",
            "next_mode": None,
            "reason": "Compact profile is explicitly opt-in < 95%.",
        }

    if current_stage == "ptq":
        return {
            "action": "run_step3a",
            "next_mode": "step3a",
            "reason": "Mandatory Tier-1 Step 3A continuous polish after PTQ.",
        }
    if current_stage == "step3a":
        if not has_dl1_tier:
            return {
                "action": "escalate_moe_budget",
                "next_mode": None,
                "bump_bpw": 0.4,
                "reason": "Clean Blind bar missed after Step 3A and pack has no Direct-L1 tier; increase MoE budget (+0.4 bpw).",
            }
        return {
            "action": "escalate_dl1_viterbi_sparse",
            "next_mode": "dl1_viterbi_sparse_then_step3a",
            "reason": "Clean Blind bar missed after Step 3A; escalate to discrete dl1_viterbi_sparse QAD.",
        }
    return {
        "action": "escalate_moe_budget",
        "next_mode": None,
        "bump_bpw": 0.4,
        "reason": "Clean Blind bar still missed after discrete QAD; increase MoE budget (+0.4 bpw). Never relax >= 95.0% floor.",
    }


def dispatch_qwen4_qad(**kwargs: Any) -> Any:
    """Thin wrapper delegating to `tools.hrnax.qwen4_qad.run_qwen4_qad_gpu`."""
    from tools.hrnax.qwen4_qad import run_qwen4_qad_gpu

    return run_qwen4_qad_gpu(**kwargs)


def dispatch_inkling2_step3a(**kwargs: Any) -> Any:
    """Thin wrapper delegating to `tools.hrnax.inkling2_v3_step3a.run_inkling2_step3a_polish`."""
    from tools.hrnax.inkling2_v3_step3a import run_inkling2_step3a_polish

    return run_inkling2_step3a_polish(**kwargs)
