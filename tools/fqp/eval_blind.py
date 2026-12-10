"""Clean Blind Top-1 Evaluator (`sealed_256` masked) & Gate G2 `0.000000` Bake-In Check."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from . import FQP_DOMAINS, FQP_PROTOCOL_NAME, FQP_VERSION
from .spec import VALID_PROFILES

_LN_2 = math.log(2.0)
_LN_5 = math.log(5.0)
_LN_20 = math.log(20.0)


@dataclass(frozen=True)
class ProfileEvalBars:
    min_overall_top1: float
    min_domain_top1: float
    min_lt5_top1: float
    max_delta_ppl_pct: float


PROFILE_BARS: Dict[str, ProfileEvalBars] = {
    "speed": ProfileEvalBars(min_overall_top1=0.950, min_domain_top1=0.930, min_lt5_top1=0.965, max_delta_ppl_pct=0.50),
    "quality": ProfileEvalBars(min_overall_top1=0.965, min_domain_top1=0.950, min_lt5_top1=0.980, max_delta_ppl_pct=0.20),
    "compact": ProfileEvalBars(min_overall_top1=0.900, min_domain_top1=0.850, min_lt5_top1=0.920, max_delta_ppl_pct=2.00),
}


def _finite_round(x: float, digits: int = 6) -> Optional[float]:
    return round(x, digits) if math.isfinite(x) else None


def evaluate_clean_blind_from_metrics(
    records: Sequence[Dict[str, Any]],
    *,
    seq_kls: Sequence[Sequence[float]],
    seq_top1_matches: Sequence[Sequence[bool]],
    seq_student_nlls: Sequence[Sequence[float]],
    seq_teacher_nlls: Sequence[Sequence[float]],
    profile: str,
) -> Dict[str, Any]:
    """Evaluate Clean Blind `sealed_256` using exact causal `t -> t+1` alignment against `score_mask[t + 1]`."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}")
    if not (
        len(records) == len(seq_kls) == len(seq_top1_matches) == len(seq_student_nlls) == len(seq_teacher_nlls)
    ):
        raise ValueError("Input sequence lists must have equal length")

    bars = PROFILE_BARS[profile]
    failures: List[str] = []

    all_kls: List[float] = []
    all_t1: List[bool] = []
    all_s_nll: List[float] = []
    all_t_nll: List[float] = []

    dom_kls: Dict[str, List[float]] = {}
    dom_t1: Dict[str, List[bool]] = {}
    dom_seqs: Dict[str, int] = {}

    bucket_t1: Dict[str, List[bool]] = {"lt2": [], "lt5": [], "5_20": [], "ge20": []}
    bucket_kl: Dict[str, List[float]] = {"lt2": [], "lt5": [], "5_20": [], "ge20": []}
    saw_non_finite = False

    for idx, rec in enumerate(records):
        ids = rec["input_ids"]
        mask = rec.get("score_mask")
        if mask is None:
            raise ValueError(f"record[{idx}] missing `score_mask`")
        seq_m1 = len(ids) - 1
        if (
            len(mask) != len(ids)
            or len(seq_kls[idx]) != seq_m1
            or len(seq_top1_matches[idx]) != seq_m1
            or len(seq_student_nlls[idx]) != seq_m1
            or len(seq_teacher_nlls[idx]) != seq_m1
        ):
            raise ValueError(f"record[{idx}] causal length mismatch")

        dom = str(rec.get("domain", "unknown"))
        dom_seqs[dom] = dom_seqs.get(dom, 0) + 1
        dom_kls.setdefault(dom, [])
        dom_t1.setdefault(dom, [])

        for t in range(seq_m1):
            if not bool(mask[t + 1]):
                continue
            kl = float(seq_kls[idx][t])
            t1 = bool(seq_top1_matches[idx][t])
            sn = float(seq_student_nlls[idx][t])
            tn = float(seq_teacher_nlls[idx][t])
            if not (math.isfinite(kl) and math.isfinite(sn) and math.isfinite(tn)):
                saw_non_finite = True

            all_kls.append(kl)
            all_t1.append(t1)
            all_s_nll.append(sn)
            all_t_nll.append(tn)
            dom_kls[dom].append(kl)
            dom_t1[dom].append(t1)

            if tn < _LN_2:
                bucket_t1["lt2"].append(t1)
                bucket_kl["lt2"].append(kl)
            if tn < _LN_5:
                bucket_t1["lt5"].append(t1)
                bucket_kl["lt5"].append(kl)
            elif tn < _LN_20:
                bucket_t1["5_20"].append(t1)
                bucket_kl["5_20"].append(kl)
            else:
                bucket_t1["ge20"].append(t1)
                bucket_kl["ge20"].append(kl)

    if not all_t1:
        raise ValueError("Zero scored tokens in Clean Blind evaluation")
    if saw_non_finite:
        failures.append("non-finite metric in scored tokens")

    overall_top1 = sum(1 for x in all_t1 if x) / len(all_t1)
    overall_kl = sum(all_kls) / len(all_kls)
    med_kl = statistics.median(all_kls)
    sorted_kls = sorted(all_kls)
    p95_kl = sorted_kls[min(len(sorted_kls) - 1, int(0.95 * len(sorted_kls)))]
    student_ppl = math.exp(min(50.0, sum(all_s_nll) / len(all_s_nll)))
    teacher_ppl = math.exp(min(50.0, sum(all_t_nll) / len(all_t_nll)))
    delta_ppl_pct = ((student_ppl - teacher_ppl) / max(1e-9, teacher_ppl)) * 100.0

    if overall_top1 < bars.min_overall_top1:
        failures.append(f"overall_top1={overall_top1:.4f} < {bars.min_overall_top1:.4f}")
    if delta_ppl_pct > bars.max_delta_ppl_pct:
        failures.append(f"delta_ppl_pct={delta_ppl_pct:.3f}% > +{bars.max_delta_ppl_pct:.2f}%")

    if not bucket_t1["lt5"]:
        failures.append("lt5 bucket is empty (no teacher PPL < 5 scored tokens)")
    else:
        lt5_top1 = sum(1 for x in bucket_t1["lt5"] if x) / len(bucket_t1["lt5"])
        if lt5_top1 < bars.min_lt5_top1:
            failures.append(f"lt5_top1={lt5_top1:.4f} < {bars.min_lt5_top1:.4f}")

    domains_out: Dict[str, Any] = {}
    for dom in sorted(dom_t1.keys()):
        d_t1 = sum(1 for x in dom_t1[dom] if x) / len(dom_t1[dom])
        d_kl = sum(dom_kls[dom]) / len(dom_kls[dom])
        domains_out[dom] = {
            "seqs": dom_seqs[dom],
            "scored_tokens": len(dom_t1[dom]),
            "top1": round(d_t1, 6),
            "kl": _finite_round(d_kl, 6),
        }
        if d_t1 < bars.min_domain_top1:
            failures.append(f"domain '{dom}' top1={d_t1:.4f} < {bars.min_domain_top1:.4f}")

    for req in FQP_DOMAINS:
        if req not in domains_out:
            failures.append(f"missing required domain '{req}'")

    buckets_out: Dict[str, Any] = {}
    for b_name in ("lt2", "lt5", "5_20", "ge20"):
        cnt = len(bucket_t1[b_name])
        buckets_out[b_name] = {
            "tokens": cnt,
            "top1": round(sum(1 for x in bucket_t1[b_name] if x) / cnt, 6) if cnt else None,
            "kl": _finite_round(sum(bucket_kl[b_name]) / cnt, 6) if cnt else None,
        }

    return {
        "protocol_name": FQP_PROTOCOL_NAME,
        "protocol_version": FQP_VERSION,
        "profile": profile,
        "below_speed_floor": bool(profile == "compact" or overall_top1 < 0.950),
        "eval_pass": len(failures) == 0,
        "failures": failures,
        "overall": {
            "seqs": len(records),
            "scored_tokens": len(all_t1),
            "top1": round(overall_top1, 6),
            "kl": _finite_round(overall_kl, 6),
            "med_kl": _finite_round(med_kl, 6),
            "p95_kl": _finite_round(p95_kl, 6),
            "student_ppl": _finite_round(student_ppl, 4),
            "teacher_ppl": _finite_round(teacher_ppl, 4),
            "delta_ppl_pct": _finite_round(delta_ppl_pct, 4),
        },
        "domains": domains_out,
        "teacher_ppl_buckets": buckets_out,
    }


def verify_gate_g2_bake_in(
    *,
    max_logit_delta: float,
    bake_in_kl_delta: float,
    bit_flips: int = 0,
    allow_bit_flips: bool = False,
) -> Dict[str, Any]:
    """Assert strict `0.000000` bake-in parity after reloading clean exported shards."""
    m_delta = float(max_logit_delta)
    k_delta = float(bake_in_kl_delta)
    finite = math.isfinite(m_delta) and math.isfinite(k_delta)
    ok = (
        finite
        and abs(m_delta) <= 1e-6
        and abs(k_delta) <= 1e-6
        and (allow_bit_flips or int(bit_flips) == 0)
    )
    return {
        "gate_g2_pass": ok,
        "max_logit_delta": _finite_round(m_delta, 9),
        "bake_in_kl_delta": _finite_round(k_delta, 9),
        "bit_flips": int(bit_flips),
    }
