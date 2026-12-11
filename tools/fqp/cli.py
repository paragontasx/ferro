#!/usr/bin/env python3
"""Unified CLI for `FQP v1.0.0` (`python3 -m tools.fqp <subcommand>`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import FQP_VERSION
from .cook_qwen4 import main as cook_qwen4_main
from .corpus import main as corpus_main
from .gate_s1_audit import main as gate_s1_main
from .gate_s2_q8_trunk import main as gate_s2_q8_main
from .on_policy import main as on_policy_main
from .silicon_m5 import (
    estimate_cloud_ptq_hours,
    estimate_m5_memory_and_bw,
    validate_codec_alignment_for_spec,
    validate_codec_for_profile,
)
from .spec import builtin_model_spec_path, load_model_spec


def _cmd_audit(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="fqp audit", description="Stage 1 ModelSpec + M5 RAM/wall-time audit.")
    ap.add_argument("--model-spec", required=True, help="ModelSpec JSON/YAML path or builtin name (qwen4|inkling2)")
    ap.add_argument("--profile", default="speed", choices=("speed", "quality", "compact"))
    ap.add_argument("--base-codec", default=None)
    ap.add_argument("--gpu", default="h200", choices=("h200", "g4", "a100"))
    args = ap.parse_args(argv)

    p = Path(args.model_spec)
    if not p.is_file():
        p = builtin_model_spec_path(args.model_spec)
    ms = load_model_spec(p)
    base_codec = args.base_codec
    if base_codec is None:
        base_codec = {"quality": "t6", "speed": "dl1_4.5b", "compact": "dl1_4b_t12"}[args.profile]
    cs = validate_codec_for_profile(base_codec, args.profile)
    validate_codec_alignment_for_spec(ms, base_codec=base_codec)

    moe_gib = ms.default_moe_budget_gib_quality if args.profile == "quality" else ms.default_moe_budget_gib_speed
    floor_layers = min(ms.num_layers, ms.early_floor_layers + ms.tail_floor_layers)
    dl1_layers = max(0, ms.num_layers - floor_layers)
    non_moe_gib = 4.8 if ms.model_family == "qwen4" else (2.2 if ms.model_family == "inkling2" else 3.0)
    active_non_moe_gib = 1.4 if ms.model_family == "qwen4" else (0.8 if ms.model_family == "inkling2" else 1.2)
    m5_est = estimate_m5_memory_and_bw(
        ms,
        moe_pack_gib=moe_gib,
        non_moe_gib=non_moe_gib,
        active_non_moe_gib=active_non_moe_gib,
        avg_moe_bpw=min(8.0, cs.bpw + 0.45),
    )
    cloud_est = estimate_cloud_ptq_hours(
        ms,
        dl1_layers=dl1_layers,
        floor_layers=floor_layers,
        base_codec=base_codec,
        gpu=args.gpu,
    )
    print(
        json.dumps(
            {
                "fqp_version": FQP_VERSION,
                "model_spec_id": ms.model_spec_id,
                "profile": args.profile,
                "base_codec": cs.name,
                "m5_estimate": m5_est,
                "cloud_estimate": cloud_est,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in ("-h", "--help"):
        print("usage: python3 -m tools.fqp {audit,corpus,gate-s1,gate-s2-q8,on-policy,cook-qwen4} [args...]")
        return 0
    sub, rest = args_list[0], args_list[1:]
    if sub == "audit":
        return _cmd_audit(rest)
    if sub == "corpus":
        return corpus_main(rest)
    if sub == "gate-s1":
        return gate_s1_main(rest)
    if sub == "gate-s2-q8":
        return gate_s2_q8_main(rest)
    if sub == "on-policy":
        return on_policy_main(rest)
    if sub == "cook-qwen4":
        return cook_qwen4_main(rest)
    raise ValueError(
        f"Unknown fqp subcommand {sub!r}; expected audit, corpus, gate-s1, gate-s2-q8, on-policy, or cook-qwen4"
    )


if __name__ == "__main__":
    raise SystemExit(main())
