"""Topology-matched 2-stage Sequential PTQ planner & thin model dispatchers (`Gate S3`)."""

from __future__ import annotations

from typing import Any, Dict, List

from .silicon_m5 import validate_codec_alignment_for_spec, validate_codec_for_profile
from .spec import ModelSpec, validate_model_spec


def build_ptq_execution_plan(
    model_spec: ModelSpec,
    *,
    profile: str,
    base_codec: str,
    embed_tier: str,
    head_tier: str,
    head_tail_codec: str | None = None,
    t3_codec: str | None = None,
) -> Dict[str, Any]:
    """Construct the exact topology-ordered 2-stage sequential PTQ plan (`H_gu -> H_down`)."""
    validate_model_spec(model_spec)
    validate_codec_for_profile(base_codec, profile)
    validate_codec_for_profile("t6", profile)
    validate_codec_for_profile("t8", profile)
    if t3_codec is not None:
        validate_codec_for_profile(t3_codec, profile)
        if profile != "compact":
            raise ValueError("t3_codec is only allowed on profile='compact'")
    if head_tier == "zipf_t8_t4" and head_tail_codec is not None:
        validate_codec_for_profile(head_tail_codec, profile)
    validate_codec_alignment_for_spec(
        model_spec,
        base_codec=base_codec,
        t3_codec=t3_codec,
        head_tail_codec=(head_tail_codec if head_tier == "zipf_t8_t4" else None),
    )

    stages: List[Dict[str, Any]] = [
        {
            "stage": "front_end",
            "embed_tier": embed_tier,
            "external_tables": dict(model_spec.external_tables),
        }
    ]

    if model_spec.topology == "looped" and model_spec.loop_range is not None:
        l_start, l_end = model_spec.loop_range
        if l_start > 0:
            stages.append(
                {
                    "stage": "prelude",
                    "layers": list(range(0, l_start)),
                    "two_stage_moe": ["g2_kish_H_gu", "post_quant_clamped_H_down"],
                }
            )
        stages.append(
            {
                "stage": "looped_core",
                "layers": list(range(l_start, l_end + 1)),
                "loop_repeats": model_spec.loop_repeats,
                "loop_refit": True,
                "two_stage_moe": ["g2_kish_H_gu", "post_quant_clamped_H_down"],
            }
        )
        if l_end + 1 < model_spec.num_layers:
            stages.append(
                {
                    "stage": "tail",
                    "layers": list(range(l_end + 1, model_spec.num_layers)),
                    "two_stage_moe": ["g2_kish_H_gu", "post_quant_clamped_H_down"],
                }
            )
    else:
        stages.append(
            {
                "stage": "sequential_trunk",
                "layers": list(range(0, model_spec.num_layers)),
                "two_stage_moe": ["g2_kish_H_gu", "post_quant_clamped_H_down"],
            }
        )

    stages.append(
        {
            "stage": "unembed_head",
            "head_tier": head_tier,
            "head_tail_codec": head_tail_codec,
        }
    )

    return {
        "model_family": model_spec.model_family,
        "topology": model_spec.topology,
        "profile": profile,
        "base_codec": base_codec,
        "t3_codec": t3_codec,
        "dl1_quantizer": "streaming_bstep_v_lookahead_viterbi_ldlq",
        "dl1_lookahead": 10,
        "dl1_passes": 3,
        "uniform_quantizer": "heq_a0.25_fp64_cholesky_gptq_cd1_su_polish",
        "stages": stages,
    }


def dispatch_qwen4_ptq(**kwargs: Any) -> Any:
    """Thin wrapper delegating to `tools.hrnax.qwen4_ptq.run_qwen4_ptq_gpu`."""
    from tools.hrnax.qwen4_ptq import run_qwen4_ptq_gpu

    return run_qwen4_ptq_gpu(**kwargs)


def dispatch_inkling2_ptq(**kwargs: Any) -> Any:
    """Thin wrapper delegating to `tools.hrnax.inkling2_v3_ptq.quantize_inkling2_v3_ptq`."""
    from tools.hrnax.inkling2_v3_ptq import quantize_inkling2_v3_ptq

    return quantize_inkling2_v3_ptq(**kwargs)
