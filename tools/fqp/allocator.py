"""Tempered SwiGLU-Jacobian MCKP expert allocator with live RMS calibration & zero-indirection permutation."""

from __future__ import annotations

import heapq
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .silicon_m5 import M5_CODECS, validate_codec_alignment_for_spec, validate_codec_for_profile
from .spec import ModelSpec


def _temper_sensitivities(
    sens: Sequence[Sequence[float]],
    power: float = 0.75,
    floor_frac: float = 0.10,
) -> List[List[float]]:
    flat = [float(x) for row in sens for x in row if float(x) > 0.0]
    med = statistics.median(flat) if flat else 1.0
    floor = med * floor_frac
    return [[(max(float(x), floor)) ** power for x in row] for row in sens]


def allocate_fqp_moe_tiers(
    model_spec: ModelSpec,
    *,
    profile: str,
    base_codec: str,
    traffic: Sequence[Sequence[float]],
    sensitivities: Sequence[Sequence[float]],
    calibrated_mse: Dict[str, float],
    moe_budget_bytes: int,
    t3_codec: Optional[str] = None,
    min_high_fidelity_traffic: float = 0.75,
) -> Dict[str, Any]:
    """Solve global Lagrange/MCKP expert bit allocation under exact byte cap + Speed floor."""
    base_codec = base_codec.strip().lower()
    t3_codec = t3_codec.strip().lower() if t3_codec is not None else None

    base_spec = validate_codec_for_profile(base_codec, profile)
    validate_codec_for_profile("t6", profile)
    validate_codec_for_profile("t8", profile)
    if t3_codec is not None:
        validate_codec_for_profile(t3_codec, profile)
        if profile != "compact":
            raise ValueError("4th sub-4-bit tier t3_codec is only allowed on profile='compact'")
        if t3_codec == base_codec or t3_codec in ("t6", "t8") or base_codec == "t8":
            raise ValueError(
                f"Invalid t3_codec={t3_codec!r} with base_codec={base_codec!r}; tiers must be distinct and ordered"
            )
    validate_codec_alignment_for_spec(model_spec, base_codec=base_codec, t3_codec=t3_codec)

    n_layers = model_spec.num_layers
    n_experts = model_spec.num_experts
    if len(traffic) != n_layers or len(sensitivities) != n_layers:
        raise ValueError("traffic/sensitivities layer count mismatch with ModelSpec")
    for l_idx in range(n_layers):
        if len(traffic[l_idx]) != n_experts or len(sensitivities[l_idx]) != n_experts:
            raise ValueError(f"layer {l_idx} expert count mismatch with ModelSpec")

    # Build deduplicated ascending-bpw tier ladder.
    tier_names: List[str] = []
    if t3_codec is not None:
        tier_names.append(t3_codec)
    if base_codec not in tier_names:
        tier_names.append(base_codec)
    if base_spec.bpw < 6.0 and "t6" not in tier_names:
        tier_names.append("t6")
    if "t8" not in tier_names:
        tier_names.append("t8")

    for req_t in tier_names:
        if req_t not in calibrated_mse:
            raise ValueError(f"calibrated_mse missing required tier {req_t!r}")

    # Weights per expert across gate_up + down: 3 * hidden * moe_inter
    weights_per_expert = 3 * model_spec.hidden_size * model_spec.moe_inter

    def _tier_bytes(bpw: float) -> int:
        # Exact integer math for half-bit multiples (2.0..8.0 bpw).
        return (weights_per_expert * int(round(bpw * 2.0))) // 16

    ladder: List[Tuple[str, int, float]] = [
        (t_name, _tier_bytes(M5_CODECS[t_name].bpw), float(calibrated_mse[t_name])) for t_name in tier_names
    ]
    for idx in range(len(ladder) - 1):
        if ladder[idx + 1][1] <= ladder[idx][1]:
            raise ValueError(f"Non-increasing tier bytes in ladder: {ladder}")
        if ladder[idx + 1][2] >= ladder[idx][2]:
            raise ValueError(
                f"Non-decreasing calibrated_mse in ladder ({ladder[idx][0]}={ladder[idx][2]} "
                f"<= {ladder[idx + 1][0]}={ladder[idx + 1][2]})"
            )

    t6_idx = tier_names.index("t6") if "t6" in tier_names else 0

    # Temper sensitivities (p=0.75, 10% floor) so cold experts never starve.
    temp_sens = _temper_sensitivities(sensitivities)

    # Normalize traffic per layer.
    norm_p: List[List[float]] = []
    for l_idx in range(n_layers):
        s_row = sum(max(0.0, float(x)) for x in traffic[l_idx])
        if s_row <= 0.0:
            norm_p.append([1.0 / n_experts] * n_experts)
        else:
            norm_p.append([max(0.0, float(x)) / s_row for x in traffic[l_idx]])

    # Initialize all experts at bottom tier; enforce early/tail layer >= T6 hard floor.
    tier_idx: List[List[int]] = [[0] * n_experts for _ in range(n_layers)]
    floor_layers = set(range(min(model_spec.early_floor_layers, n_layers))) | set(
        range(max(0, n_layers - model_spec.tail_floor_layers), n_layers)
    )
    if profile == "quality":
        floor_layers = set(range(n_layers))

    for l_idx in floor_layers:
        for e in range(n_experts):
            tier_idx[l_idx][e] = max(tier_idx[l_idx][e], t6_idx)

    cur_bytes = sum(ladder[tier_idx[l][e]][1] for l in range(n_layers) for e in range(n_experts))
    if cur_bytes > moe_budget_bytes:
        min_gib = cur_bytes / (1024**3)
        budget_gib = moe_budget_bytes / (1024**3)
        raise ValueError(
            f"MoE budget {budget_gib:.3f} GiB < minimum required {min_gib:.3f} GiB "
            f"for {profile}/{base_codec} with early/tail T6 floors; increase moe_budget_bytes by "
            f"+{min_gib - budget_gib:.3f} GiB"
        )

    def _best_upgrade(cur_t: int) -> Optional[Tuple[int, float]]:
        best_cand: Optional[int] = None
        best_slope = -1.0
        for cand in range(cur_t + 1, len(ladder)):
            d_b = ladder[cand][1] - ladder[cur_t][1]
            d_m = ladder[cur_t][2] - ladder[cand][2]
            slope = max(d_m, 0.0) / max(1, d_b)
            if slope > best_slope:
                best_slope = slope
                best_cand = cand
        return (best_cand, best_slope) if best_cand is not None else None

    # Hull-safe greedy MCKP marginal utility heap: (-gain_per_byte, l, e, cur_t, best_cand).
    heap: List[Tuple[float, int, int, int, int]] = []
    for l_idx in range(n_layers):
        for e in range(n_experts):
            cur_t = tier_idx[l_idx][e]
            up = _best_upgrade(cur_t)
            if up is not None:
                cand, slope = up
                util = norm_p[l_idx][e] * temp_sens[l_idx][e] * slope
                heapq.heappush(heap, (-util, l_idx, e, cur_t, cand))

    while heap:
        _neg_util, l_idx, e, expected_cur, nxt_t = heapq.heappop(heap)
        cur_t = tier_idx[l_idx][e]
        if cur_t != expected_cur:
            continue
        d_bytes = ladder[nxt_t][1] - ladder[cur_t][1]
        if cur_bytes + d_bytes > moe_budget_bytes:
            # If the hull-optimal jump exceeded remaining budget, check cheaper intermediate tiers.
            best_fit: Optional[Tuple[int, float]] = None
            for cand in range(cur_t + 1, nxt_t):
                if cur_bytes + (ladder[cand][1] - ladder[cur_t][1]) <= moe_budget_bytes:
                    slope = max(ladder[cur_t][2] - ladder[cand][2], 0.0) / max(1, ladder[cand][1] - ladder[cur_t][1])
                    if best_fit is None or slope > best_fit[1]:
                        best_fit = (cand, slope)
            if best_fit is not None:
                util_fit = norm_p[l_idx][e] * temp_sens[l_idx][e] * best_fit[1]
                heapq.heappush(heap, (-util_fit, l_idx, e, cur_t, best_fit[0]))
            continue
        tier_idx[l_idx][e] = nxt_t
        cur_bytes += d_bytes
        up2 = _best_upgrade(nxt_t)
        if up2 is not None:
            cand2, slope2 = up2
            util2 = norm_p[l_idx][e] * temp_sens[l_idx][e] * slope2
            heapq.heappush(heap, (-util2, l_idx, e, nxt_t, cand2))

    # Build contiguous [n8, n6, n4(, n3)] counts + exact expert permutation per layer.
    expert_tier_counts: List[List[int]] = []
    expert_permutations: List[List[int]] = []
    high_fidelity_traffic_sum = 0.0
    t6_plus_traffic_sum = 0.0
    t8_traffic_sum = 0.0

    for l_idx in range(n_layers):
        buckets: Dict[str, List[int]] = {name: [] for (name, _, _) in ladder}
        for e in range(n_experts):
            t_name = ladder[tier_idx[l_idx][e]][0]
            buckets[t_name].append(e)
            p_le = norm_p[l_idx][e]
            if M5_CODECS[t_name].high_fidelity_speed_tier:
                high_fidelity_traffic_sum += p_le
            if t_name in ("t6", "t8"):
                t6_plus_traffic_sum += p_le
            if t_name == "t8":
                t8_traffic_sum += p_le

        b8 = buckets.get("t8", [])
        b6 = buckets.get("t6", [])
        b4 = [] if base_codec in ("t6", "t8") else buckets.get(base_codec, [])
        b3 = buckets.get(t3_codec, []) if t3_codec is not None else []
        perm = list(b8) + list(b6) + list(b4) + list(b3)
        if t3_codec is not None:
            counts = [len(b8), len(b6), len(b4), len(b3)]
        else:
            counts = [len(b8), len(b6), len(b4)]

        if sorted(perm) != list(range(n_experts)) or sum(counts) != n_experts:
            raise AssertionError(f"Layer {l_idx} permutation is not a valid bijection!")
        expert_tier_counts.append(counts)
        expert_permutations.append(perm)

    hf_share = high_fidelity_traffic_sum / n_layers
    t6_plus_share = t6_plus_traffic_sum / n_layers
    t8_share = t8_traffic_sum / n_layers

    if profile == "speed" and hf_share + 1e-9 < min_high_fidelity_traffic:
        raise ValueError(
            f"FQP-Speed high-fidelity (>=25 dB) traffic share {hf_share:.3f} < {min_high_fidelity_traffic:.2f}; "
            "use dl1_4.5b or increase moe_budget_bytes by +0.5 GiB"
        )
    if profile == "quality" and (t6_plus_share + 1e-9 < 0.80 or t8_share + 1e-9 < 0.25):
        raise ValueError(
            f"FQP-Quality requires >= 80% T6+T8 (got {t6_plus_share:.3f}) and >= 25% T8 (got {t8_share:.3f}); "
            "increase moe_budget_bytes"
        )

    total_weights = n_layers * n_experts * weights_per_expert
    avg_bpw = (cur_bytes * 8.0) / total_weights
    return {
        "profile": profile,
        "base_codec": base_codec,
        "t3_codec": t3_codec,
        "moe_bytes": cur_bytes,
        "moe_gib": round(cur_bytes / (1024**3), 4),
        "avg_moe_bpw": round(avg_bpw, 4),
        "high_fidelity_traffic_share": round(hf_share, 4),
        "t6_plus_traffic_share": round(t6_plus_share, 4),
        "t8_traffic_share": round(t8_share, 4),
        "expert_tier_counts": expert_tier_counts,
        "expert_permutations": expert_permutations,
    }
