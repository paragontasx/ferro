"""Track B (`Speed v2`) Mixed-Tier Colab Gate Runner, Exact Inkling 2 Mini Bandwidth/Footprint
Estimator, Dual-Budget RCO Allocator (`T6/T4/T2` & `T5/T4/T3`), and Strict Go/No-Go Evaluator.

Piggybacks onto Colab Run 1 (reusing already-downloaded `17 GiB` native model, `calib_512`,
and `sealed_256` teacher cache) with ZERO engine/Rust/Metal code touched unless ALL 4 locked
Go/No-Go bars clear (`PLAN-inkling2-speed-v2.md` §3):
  1. `kl_gain >= 0.0040` nats vs `B0` (`Speed v1.5` `All-T4` `BF16` embed)
  2. `m8_gb_per_round <= 8.95` GB/round (`M=8, D=40`, >= 0.30 GB/rd faster than `All-T4`)
  3. `m1_gb_per_tok <= 3.12` GB/tok (never slower than `All-T4` at `M=1`)
  4. `total_gib <= 12.80` GiB (>= 1.0 GiB smaller than `Speed v1`)

Emits atomic JSON verdict:
  - `"ship_speed_v1_5"` (default if neither `B1` nor `B2` clears all 4 locked bars)
  - `"promote_b1_t6_t4_t2"` (`B1` wins; zero new bitwidth kernels needed)
  - `"promote_b2_t5_t4_t3"` (`B2` wins; requires local M5 Max Gate G0b for `T5` & `T3`)

Standalone CLI: `python3 -m tools.hrnax.speed_v2_gate --help`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .inkling2_v3_ptq import (
    DEFAULT_GATE_CAP,
    DEFAULT_UP_CAP,
    atomic_write_json,
    compute_equilibration_su_torch,
    gptq_quantize_batch_torch,
    kish_adapted_damp,
    softcap_swiglu_torch,
)
from .inkling2_v3_step3a import (
    DEFAULT_DFLASH_TAPS,
    InklingStep3AConfig,
    eval_step3a_student_on_teacher_cache,
    get_inkling2_step3a_student_cls,
)
from .pack_writer import GIB
from .quant import MIN_SCALE_F16, sanitize_scales_f16_torch
from .rotation import DEFAULT_SIGN_SEED, full_row_rotate_torch

# ---------------------------------------------------------------------------
# Exact Inkling 2 Mini Geometry, Resident Bytes, & Active Bandwidth Constants
# (Verified 1-for-1 against `pack_writer.compute_resident_budget` & PLAN §1.1)
# ---------------------------------------------------------------------------

INKLING_NUM_LAYERS = 24
INKLING_NUM_EXPERTS = 128
INKLING_HIDDEN = 2304
INKLING_INTER = 1152
INKLING_CORE_START = 6
INKLING_CORE_END = 18
INKLING_LOOP_PASSES = 3
INKLING_TOTAL_VISITS = 48  # 6 prelude + 3*12 core + 6 tail
INKLING_TOP_K = 8
INKLING_M8_DISTINCT_EXPERTS = 40.0

INKLING_GU_WEIGHTS_PER_EXPERT = 2 * INKLING_INTER * INKLING_HIDDEN  # 5,308,416 (2/3)
INKLING_DN_WEIGHTS_PER_EXPERT = INKLING_HIDDEN * INKLING_INTER  # 2,654,208 (1/3)
INKLING_TOTAL_WEIGHTS_PER_EXPERT = INKLING_GU_WEIGHTS_PER_EXPERT + INKLING_DN_WEIGHTS_PER_EXPERT  # 7,962,624
INKLING_ALL_EXPERT_WEIGHTS = INKLING_NUM_LAYERS * INKLING_NUM_EXPERTS * INKLING_TOTAL_WEIGHTS_PER_EXPERT

# 1 bit/weight across all 24 x 128 Inkling experts = 3,057,647,616 B = 2.84765625 GiB (exact!).
INKLING_BYTES_PER_BIT_ALL_EXPERTS = INKLING_ALL_EXPERT_WEIGHTS // 8
INKLING_GIB_PER_BIT_ALL_EXPERTS = float(INKLING_BYTES_PER_BIT_ALL_EXPERTS) / float(GIB)  # 2.84765625 GiB

# Tier-invariant expert scale + su metadata (`gate_up.{hrq_s,hrq_su}` + `down.{hrq_s,hrq_su}`): 35,500,032 B.
INKLING_EXPERT_META_BYTES = INKLING_NUM_LAYERS * (
    INKLING_NUM_EXPERTS * (2 * INKLING_INTER) * 2
    + INKLING_HIDDEN * 2
    + INKLING_NUM_EXPERTS * INKLING_HIDDEN * 2
    + INKLING_NUM_EXPERTS * INKLING_INTER * 2
)

# Fixed non-expert resident bytes (`hrnax-v4` All-24 T8 attn + Zipf 16,384/184,640 head + plain + BF16 vision):
# BF16 embed: 14,803,572,096 - 12,266,090,496 = 2,537,481,600 B (exact B0 = 13.7869 GiB).
INKLING_NON_EXPERT_RESIDENT_BF16_BYTES = 2_537_481_600
# INT8 block_128 embed saves 455,922,432 B (0.4246 GiB -> exact B0-i8 = 14,347,649,664 B = 13.3623 GiB).
INKLING_EMBED_INT8_SAVING_BYTES = 455_922_432
INKLING_NON_EXPERT_RESIDENT_INT8_BYTES = INKLING_NON_EXPERT_RESIDENT_BF16_BYTES - INKLING_EMBED_INT8_SAVING_BYTES

# Active non-expert DRAM traffic per decode / verify round (48 visits T8 attn + Zipf head + plain norms/routers):
# 1.28981 GB (48 visits T8 attn) + 0.25166 GB (Zipf head) + 0.05353 GB (plain) = 1.59500 GB.
INKLING_NON_EXPERT_ACTIVE_GB = 1.595

TIER_BITS_MAP: Dict[str, int] = {"t2": 2, "t3": 3, "t4": 4, "t5": 5, "t6": 6, "t8": 8}

# Empirical relative MSE proxies normalized to T4 = 1.00 (PLAN-inkling2-speed-v2.md §1.2).
TIER_REL_MSE_VS_T4: Dict[str, float] = {
    "t8": 0.005,
    "t6": 0.082,
    "t5": 0.296,
    "t4": 1.000,
    "t3": 3.000,
    "t2": 9.600,
}

# Locked Track B Go/No-Go Bars (`PLAN-inkling2-speed-v2.md` §3.2).
LOCKED_MIN_KL_GAIN_VS_B0 = 0.0040
LOCKED_MAX_M8_GB_PER_ROUND = 8.95
LOCKED_MAX_M1_GB_PER_TOK = 3.12
LOCKED_MAX_TOTAL_GIB = 12.80
LOCKED_B2_MAX_BPW = 3.75

VERDICT_SHIP_V1_5 = "ship_speed_v1_5"
VERDICT_PROMOTE_B1 = "promote_b1_t6_t4_t2"
VERDICT_PROMOTE_B2 = "promote_b2_t5_t4_t3"


# ---------------------------------------------------------------------------
# Exact Inkling 2 Mini Footprint & M=1 / M=8 (D=40) Bandwidth Estimator
# ---------------------------------------------------------------------------


def default_inkling_zipf_shares(
    num_layers: int = INKLING_NUM_LAYERS,
    num_experts: int = INKLING_NUM_EXPERTS,
) -> List[List[float]]:
    """Default Zipf routing shares matching Inkling 2 Mini's measured skew (top 32=58.3%, top 64=83.3%, bot 40=6.5%)."""
    if num_experts == 128:
        row = [0.583 / 32.0] * 32 + [0.250 / 32.0] * 32 + [0.102 / 24.0] * 24 + [0.065 / 40.0] * 40
    else:
        raw = [(e + 4.0) ** -1.05 for e in range(num_experts)]
        tot = sum(raw)
        row = [v / tot for v in raw]
    return [list(row) for _ in range(num_layers)]


def calibrate_m8_hit_probs_py(
    hit_shares_row: Sequence[float],
    top_k: int = INKLING_TOP_K,
    target_d: float = INKLING_M8_DISTINCT_EXPERTS,
) -> List[float]:
    """Compute per-expert `M=8` hit probability `P_8(e) = 1 - (1 - min(1, top_k * p_e))^{m_eff}`
    with `m_eff` solved via exact 1D bisection so `sum_e P_8(e) == target_d` (`40.0` distinct experts/visit).
    """
    n_e = len(hit_shares_row)
    if n_e == 0:
        return []
    pos = [max(0.0, float(v)) for v in hit_shares_row]
    tot = sum(pos)
    probs = [v / tot for v in pos] if tot > 0.0 else [1.0 / float(n_e)] * n_e
    q = [min(1.0 - 1e-12, max(0.0, float(top_k) * p)) for p in probs]
    cap_d = min(float(target_d), float(sum(1 for qi in q if qi > 0.0)))
    if cap_d <= 0.0:
        return [0.0] * n_e

    def _sum_p(m_val: float) -> float:
        return sum(1.0 - ((1.0 - qi) ** m_val) for qi in q)

    lo, hi = 0.0, 1.0
    for _ in range(40):
        if _sum_p(hi) >= cap_d:
            break
        lo = hi
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _sum_p(mid) < cap_d:
            lo = mid
        else:
            hi = mid
    m_eff = 0.5 * (lo + hi)
    return [1.0 - ((1.0 - qi) ** m_eff) for qi in q]


def layer_visits(
    layer_idx: int,
    core_start: int = INKLING_CORE_START,
    core_end: int = INKLING_CORE_END,
    loop_passes: int = INKLING_LOOP_PASSES,
) -> int:
    return int(loop_passes) if (int(core_start) <= int(layer_idx) < int(core_end)) else 1


def estimate_inkling2_footprint_and_bw(
    gu_tiers: Sequence[Sequence[str]],
    dn_tiers: Sequence[Sequence[str]],
    *,
    int8_embed: bool = False,
    hit_shares: Optional[Sequence[Sequence[float]]] = None,
    m8_hit_probs: Optional[Sequence[Sequence[float]]] = None,
    hidden: int = INKLING_HIDDEN,
    inter: int = INKLING_INTER,
    core_start: int = INKLING_CORE_START,
    core_end: int = INKLING_CORE_END,
    loop_passes: int = INKLING_LOOP_PASSES,
    top_k: int = INKLING_TOP_K,
    target_d_m8: float = INKLING_M8_DISTINCT_EXPERTS,
    non_expert_active_gb: float = INKLING_NON_EXPERT_ACTIVE_GB,
) -> Dict[str, Any]:
    """Exact pure-Python Inkling 2 Mini static footprint (`GiB`) and active `M=1` / `M=8 (D=40)` DRAM bandwidth.

    Uses exact `gu = 2/3` (`2*I*H`), `dn = 1/3` (`H*I`), `48` visits (`L0..5 x1`, `L6..17 x3`, `L18..23 x1`),
    and exact `1 bit/weight = 2.84765625 GiB` across all `24 x 128` Inkling experts.
    """
    n_layers = len(gu_tiers)
    if n_layers == 0 or len(dn_tiers) != n_layers:
        raise ValueError("gu_tiers and dn_tiers must be non-empty and match in layer count")
    n_exp = len(gu_tiers[0])
    if any(len(r) != n_exp for r in gu_tiers) or any(len(r) != n_exp for r in dn_tiers):
        raise ValueError("all layer tier rows must have identical expert count")

    shares = default_inkling_zipf_shares(n_layers, n_exp) if hit_shares is None else hit_shares
    gu_w = 2 * int(inter) * int(hidden)
    dn_w = int(hidden) * int(inter)

    exp_payload_bits = 0
    m1_exp_bytes = 0.0
    m8_exp_bytes = 0.0
    visits_total = 0
    gu_counts: Dict[str, int] = {}
    dn_counts: Dict[str, int] = {}

    for l in range(n_layers):
        v = layer_visits(l, core_start=core_start, core_end=core_end, loop_passes=loop_passes)
        visits_total += v

        row_s = [max(0.0, float(x)) for x in shares[l]]
        s_tot = sum(row_s)
        p_row = [x / s_tot for x in row_s] if s_tot > 0.0 else [1.0 / float(n_exp)] * n_exp
        q1_row = [min(1.0, float(top_k) * p) for p in p_row]
        p8_row = (
            [float(x) for x in m8_hit_probs[l]]
            if m8_hit_probs is not None
            else calibrate_m8_hit_probs_py(p_row, top_k=top_k, target_d=target_d_m8)
        )

        for e in range(n_exp):
            gt = str(gu_tiers[l][e]).lower()
            dt = str(dn_tiers[l][e]).lower()
            if gt not in TIER_BITS_MAP or dt not in TIER_BITS_MAP:
                raise ValueError(f"unsupported tier pair ({gt!r}, {dt!r}) at L{l} E{e}")
            gb = TIER_BITS_MAP[gt]
            db = TIER_BITS_MAP[dt]
            gu_counts[gt] = gu_counts.get(gt, 0) + 1
            dn_counts[dt] = dn_counts.get(dt, 0) + 1

            exp_bits = gu_w * gb + dn_w * db
            exp_payload_bits += exp_bits
            exp_bytes = float(exp_bits) / 8.0
            m1_exp_bytes += float(v) * q1_row[e] * exp_bytes
            m8_exp_bytes += float(v) * p8_row[e] * exp_bytes

    total_exp_weights = n_layers * n_exp * (gu_w + dn_w)
    avg_bpw = float(exp_payload_bits) / float(max(1, total_exp_weights))
    exp_payload_bytes = exp_payload_bits // 8

    # Exact Inkling 2 Mini metadata + non-expert resident bytes (scaled cleanly if toy geometry).
    is_full_mini = (
        n_layers == INKLING_NUM_LAYERS
        and n_exp == INKLING_NUM_EXPERTS
        and hidden == INKLING_HIDDEN
        and inter == INKLING_INTER
    )
    if is_full_mini:
        exp_meta_bytes = INKLING_EXPERT_META_BYTES
        non_exp_bytes = (
            INKLING_NON_EXPERT_RESIDENT_INT8_BYTES if int8_embed else INKLING_NON_EXPERT_RESIDENT_BF16_BYTES
        )
    else:
        exp_meta_bytes = n_layers * (n_exp * 2 * inter * 2 + hidden * 2 + n_exp * hidden * 2 + n_exp * inter * 2)
        non_exp_bytes = 0

    exp_total_bytes = exp_payload_bytes + exp_meta_bytes
    total_bytes = exp_total_bytes + non_exp_bytes

    m1_exp_gb = m1_exp_bytes / 1e9
    m8_exp_gb = m8_exp_bytes / 1e9
    return {
        "int8_embed": bool(int8_embed),
        "avg_expert_bpw": avg_bpw,
        "visits_total": visits_total,
        "experts_payload_bytes": exp_payload_bytes,
        "experts_meta_bytes": exp_meta_bytes,
        "experts_total_bytes": exp_total_bytes,
        "experts_gib": float(exp_total_bytes) / float(GIB),
        "non_expert_resident_bytes": non_exp_bytes,
        "total_bytes": total_bytes,
        "total_gib": float(total_bytes) / float(GIB),
        "m1_expert_gb_per_tok": m1_exp_gb,
        "m1_gb_per_tok": float(non_expert_active_gb) + m1_exp_gb,
        "m8_expert_gb_per_round": m8_exp_gb,
        "m8_gb_per_round": float(non_expert_active_gb) + m8_exp_gb,
        "tier_counts_gu": gu_counts,
        "tier_counts_dn": dn_counts,
    }


# ---------------------------------------------------------------------------
# Pure-Python Dual-Budget MCKP / RCO Allocator for Track B (`B1` & `B2`)
# ---------------------------------------------------------------------------


def _solve_mckp_dp_py(
    scores: Sequence[Sequence[float]],
    int_costs: Sequence[Sequence[int]],
    budget_int: int,
) -> Tuple[List[int], float, int]:
    """Exact pure-Python Multiple-Choice Knapsack DP maximizing `sum scores[i][k_i]` s.t. `sum cost <= budget_int`."""
    n = len(scores)
    max_pos = sum(max(row) for row in int_costs)
    b_max = min(int(budget_int), max_pos)
    min_pos = sum(min(row) for row in int_costs)
    if min_pos > int(budget_int):
        raise ValueError(f"Infeasible MCKP: min cost {min_pos} > budget {int(budget_int)}")

    neg_inf = -1e300
    dp_prev = [neg_inf] * (b_max + 1)
    dp_prev[0] = 0.0
    choice = [[-1] * (b_max + 1) for _ in range(n)]

    for i in range(n):
        dp_cur = [neg_inf] * (b_max + 1)
        ch_i = choice[i]
        s_row = scores[i]
        c_row = int_costs[i]
        for j, (sj, cj) in enumerate(zip(s_row, c_row)):
            if cj > b_max:
                continue
            for b in range(b_max - cj + 1):
                pv = dp_prev[b]
                if pv <= neg_inf * 0.5:
                    continue
                cand = pv + sj
                nb = b + cj
                if cand > dp_cur[nb]:
                    dp_cur[nb] = cand
                    ch_i[nb] = j
        dp_prev = dp_cur

    best_b = max(range(b_max + 1), key=lambda b: dp_prev[b])
    if dp_prev[best_b] <= neg_inf * 0.5:
        raise ValueError(f"No feasible MCKP solution for budget_int={b_max}")

    chosen = [0] * n
    cur_b = best_b
    for i in range(n - 1, -1, -1):
        j = choice[i][cur_b]
        if j < 0:
            raise RuntimeError(f"MCKP backtrack failed at group {i}, budget {cur_b}")
        chosen[i] = j
        cur_b -= int_costs[i][j]
    return chosen, dp_prev[best_b], best_b


def _solve_multi_budget_rco_py(
    scores: Sequence[Sequence[float]],
    size_int_costs: Sequence[Sequence[int]],
    size_budget_int: int,
    m8_costs: Sequence[Sequence[float]],
    m8_budget: float,
    m1_costs: Sequence[Sequence[float]],
    m1_budget: float,
    max_iters: int = 40,
) -> List[int]:
    """Find a high-scoring strictly feasible allocation satisfying ALL THREE budgets:
    `size <= size_budget_int`, `m8 <= m8_budget`, AND `m1 <= m1_budget`, via exact 1D MCKP DP
    nested inside Lagrangian dual ascent on `(lam_m8, lam_m1) >= 0`.
    """
    n = len(scores)

    def _eval(ch: Sequence[int]) -> Tuple[float, int, float, float]:
        sc = sum(scores[i][ch[i]] for i in range(n))
        sz = sum(size_int_costs[i][ch[i]] for i in range(n))
        c8 = sum(m8_costs[i][ch[i]] for i in range(n))
        c1 = sum(m1_costs[i][ch[i]] for i in range(n))
        return sc, sz, c8, c1

    def _is_feas(sz: int, c8: float, c1: float) -> bool:
        return (sz <= size_budget_int) and (c8 <= m8_budget + 1e-12) and (c1 <= m1_budget + 1e-12)

    # 1. Try unpenalized optimal size-feasible choice.
    ch0, _, _ = _solve_mckp_dp_py(scores, size_int_costs, size_budget_int)
    sc0, sz0, c8_0, c1_0 = _eval(ch0)
    if _is_feas(sz0, c8_0, c1_0):
        return ch0

    best_ch: Optional[List[int]] = None
    best_sc = -1e300

    # 2. Verify feasibility by minimizing M=8 + M=1 combined bandwidth subject to size.
    for w1 in (0.0, 1.0, 3.0, 10.0):
        pen_scores = [[-m8_costs[i][j] - w1 * m1_costs[i][j] for j in range(len(scores[i]))] for i in range(n)]
        ch_min, _, _ = _solve_mckp_dp_py(pen_scores, size_int_costs, size_budget_int)
        sc_m, sz_m, c8_m, c1_m = _eval(ch_min)
        if _is_feas(sz_m, c8_m, c1_m) and sc_m > best_sc:
            best_ch, best_sc = ch_min, sc_m

    if best_ch is None:
        raise ValueError(
            f"Multi-budget RCO infeasible under size_int<={size_budget_int}, m8<={m8_budget:.4f}, m1<={m1_budget:.4f}"
        )

    # 3. Projected dual coordinate ascent / bisection on (lam_m8, lam_m1).
    flat_s = [v for row in scores for v in row]
    s_span = max(max(flat_s) - min(flat_s), 1e-6)
    flat_8 = [v for row in m8_costs for v in row]
    b8_span = max(max(flat_8) - min(flat_8), 1e-6)
    step_scale = s_span / b8_span

    lam8 = 0.0
    lam1 = 0.0
    for it in range(1, max_iters + 1):
        eff = [
            [scores[i][j] - lam8 * m8_costs[i][j] - lam1 * m1_costs[i][j] for j in range(len(scores[i]))]
            for i in range(n)
        ]
        ch, _, _ = _solve_mckp_dp_py(eff, size_int_costs, size_budget_int)
        sc, sz, c8, c1 = _eval(ch)
        if _is_feas(sz, c8, c1) and sc > best_sc:
            best_ch, best_sc = ch, sc
        lr = step_scale / math.sqrt(float(it))
        lam8 = max(0.0, lam8 + lr * (c8 - m8_budget))
        lam1 = max(0.0, lam1 + lr * (c1 - m1_budget) * 3.0)

    # 4. Polish via 1D bisection on lam8 (holding lam1 ratio fixed) for tight Pareto boundary.
    lo, hi = 0.0, max(lam8 * 4.0, step_scale * 4.0)
    ratio_1 = lam1 / max(lam8, 1e-9) if lam8 > 0.0 else 0.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        eff = [
            [scores[i][j] - mid * (m8_costs[i][j] + ratio_1 * m1_costs[i][j]) for j in range(len(scores[i]))]
            for i in range(n)
        ]
        ch, _, _ = _solve_mckp_dp_py(eff, size_int_costs, size_budget_int)
        sc, sz, c8, c1 = _eval(ch)
        if _is_feas(sz, c8, c1):
            if sc > best_sc:
                best_ch, best_sc = ch, sc
            hi = mid
        else:
            lo = mid

    # 5. Exact discrete feasibility-preserving greedy polish (closes Lagrangian duality gap on tied layers!).
    cur = list(best_ch)
    cur_sc, cur_sz, cur_c8, cur_c1 = _eval(cur)
    for _ in range(256):
        best_move: Optional[Tuple[float, int, int, float, int, float, float]] = None
        for i in range(n):
            k_old = cur[i]
            for k_new in range(len(scores[i])):
                if k_new == k_old:
                    continue
                ds = scores[i][k_new] - scores[i][k_old]
                if ds <= 1e-12:
                    continue
                n_sz = cur_sz + size_int_costs[i][k_new] - size_int_costs[i][k_old]
                n_c8 = cur_c8 + m8_costs[i][k_new] - m8_costs[i][k_old]
                n_c1 = cur_c1 + m1_costs[i][k_new] - m1_costs[i][k_old]
                if not _is_feas(n_sz, n_c8, n_c1):
                    continue
                dc8 = max(n_c8 - cur_c8, 1e-6)
                ratio = ds / dc8
                if best_move is None or ratio > best_move[0]:
                    best_move = (ratio, i, k_new, cur_sc + ds, n_sz, n_c8, n_c1)
        if best_move is not None:
            _, bi, bk, cur_sc, cur_sz, cur_c8, cur_c1 = best_move
            cur[bi] = bk
            continue

        # Also try beneficial 1-for-1 swaps (downgrade one group to free M=8/size, upgrade another group).
        best_swap: Optional[Tuple[float, int, int, int, int, float, int, float, float]] = None
        down_moves: List[Tuple[float, int, int, float, int, float, float]] = []
        up_moves: List[Tuple[float, int, int, float, int, float, float]] = []
        for i in range(n):
            k_old = cur[i]
            for k_new in range(len(scores[i])):
                if k_new == k_old:
                    continue
                ds = scores[i][k_new] - scores[i][k_old]
                dsz = size_int_costs[i][k_new] - size_int_costs[i][k_old]
                dc8 = m8_costs[i][k_new] - m8_costs[i][k_old]
                dc1 = m1_costs[i][k_new] - m1_costs[i][k_old]
                if ds > 1e-12:
                    up_moves.append((ds / max(dc8, 1e-6), i, k_new, ds, dsz, dc8, dc1))
                elif dc8 < -1e-9 or dsz < 0:
                    down_moves.append(((-ds) / max(-dc8, 1e-6), i, k_new, ds, dsz, dc8, dc1))
        up_moves.sort(key=lambda x: -x[0])
        down_moves.sort(key=lambda x: x[0])
        for _, ui, uk, uds, udsz, udc8, udc1 in up_moves[:24]:
            for _, di, dk, dds, ddsz, ddc8, ddc1 in down_moves[:24]:
                if ui == di:
                    continue
                tot_ds = uds + dds
                if tot_ds <= 1e-9:
                    continue
                n_sz = cur_sz + udsz + ddsz
                n_c8 = cur_c8 + udc8 + ddc8
                n_c1 = cur_c1 + udc1 + ddc1
                if _is_feas(n_sz, n_c8, n_c1):
                    if best_swap is None or tot_ds > best_swap[0]:
                        best_swap = (tot_ds, ui, uk, di, dk, cur_sc + tot_ds, n_sz, n_c8, n_c1)
        if best_swap is None:
            break
        _, ui, uk, di, dk, cur_sc, cur_sz, cur_c8, cur_c1 = best_swap
        cur[ui] = uk
        cur[di] = dk

    return cur if cur_sc >= best_sc else best_ch


def allocate_b1_t6_t4_t2(
    hit_shares: Optional[Sequence[Sequence[float]]] = None,
    *,
    g2_weights: Optional[Sequence[Sequence[float]]] = None,
    max_total_gib: float = LOCKED_MAX_TOTAL_GIB,
    max_m8_gb_per_round: float = LOCKED_MAX_M8_GB_PER_ROUND,
    max_m1_gb_per_tok: float = LOCKED_MAX_M1_GB_PER_TOK,
    max_core_cold_t2: int = 32,
    core_start: int = INKLING_CORE_START,
    core_end: int = INKLING_CORE_END,
) -> Dict[str, Any]:
    """Build strictly feasible Track B `B1` (`T6/T4/T2` asymmetric + `INT8 block_128` embed).

    - `L0..5` (prelude) cold `gu` + coldest `<= max_core_cold_t2` (`32`) `gu` on `L6..23` @ rotated GSQ `T2`
    - Hot `dn` (`1/3` bytes) @ `T6`
    - Rest @ `T4`
    - Strictly satisfies `total_gib <= 12.80`, `m8_gb_per_round <= 8.95`, and `m1_gb_per_tok <= 3.12`.
    - When `g2_weights` (`sum g_{t,e}^2` per expert) is provided, distortion sensitivity follows `g^2`
      while DRAM traffic (`M=1`, `M=8`) follows exact activation frequency `hit_shares`.
    """
    shares = default_inkling_zipf_shares() if hit_shares is None else hit_shares
    n_layers = len(shares)
    n_exp = len(shares[0])
    step_unit = max(1, n_exp // 32)  # 4-expert fine unit on E=128 (so hot T6 dn fits tight M=8 headroom)
    step_gu = max(step_unit, n_exp // 16)  # 8-expert step on E=128

    gu_w = float(INKLING_GU_WEIGHTS_PER_EXPERT)
    dn_w = float(INKLING_DN_WEIGHTS_PER_EXPERT)

    # Groups: 0..L-1 are gate_up (choices: n_t2 cold experts in T2, rest T4),
    #         L..2L-1 are down (choices: n_t6 hot experts in T6, rest T4).
    # Experts in each layer are ranked by descending distortion energy (g^2 when given, else hit_share).
    sorted_orders: List[List[int]] = []
    options_meta: List[List[Tuple[str, int]]] = []  # (kind, count)
    scores: List[List[float]] = []
    size_int: List[List[int]] = []
    m8_c: List[List[float]] = []
    m1_c: List[List[float]] = []

    p1_rows: List[List[float]] = []
    p8_rows: List[List[float]] = []
    w_dist_rows: List[List[float]] = []
    for l in range(n_layers):
        rank_src = g2_weights[l] if g2_weights is not None else shares[l]
        order = sorted(range(n_exp), key=lambda e: (-float(rank_src[e]), -float(shares[l][e]), e))
        sorted_orders.append(order)
        s_ord = [max(0.0, float(shares[l][e])) for e in order]
        tot = sum(s_ord)
        p_ord = [x / tot for x in s_ord] if tot > 0.0 else [1.0 / float(n_exp)] * n_exp
        p1_r = [min(1.0, float(INKLING_TOP_K) * p) for p in p_ord]
        p1_rows.append(p1_r)
        p8_rows.append(calibrate_m8_hit_probs_py(p_ord))
        if g2_weights is not None:
            g_ord = [max(0.0, float(g2_weights[l][e])) for e in order]
            gt = sum(g_ord)
            w_dist_rows.append([float(INKLING_TOP_K) * x / gt for x in g_ord] if gt > 0.0 else p1_r)
        else:
            w_dist_rows.append(p1_r)

    # Gate-up groups (downgrading cold tail from T4 -> T2 saves size & BW, increases distortion).
    for l in range(n_layers):
        v = float(layer_visits(l, core_start=core_start, core_end=core_end))
        max_t2 = (n_exp - step_gu) if l < core_start else min(int(max_core_cold_t2), n_exp)
        cands = list(range(0, max_t2 + 1, step_gu))
        if max_t2 not in cands:
            cands.append(max_t2)
        s_row: List[float] = []
        sz_row: List[int] = []
        c8_row: List[float] = []
        c1_row: List[float] = []
        meta_row: List[Tuple[str, int]] = []
        for n_t2 in cands:
            n_t4 = n_exp - n_t2
            # Negative distortion (higher score = better quality).
            dist = 0.0
            b1 = 0.0
            b8 = 0.0
            for pos in range(n_exp):
                tier = "t4" if pos < n_t4 else "t2"
                bits = TIER_BITS_MAP[tier]
                dist += v * w_dist_rows[l][pos] * TIER_REL_MSE_VS_T4[tier] * 1.0
                eb = (gu_w * bits) / 8.0 / 1e9
                b1 += v * p1_rows[l][pos] * eb
                b8 += v * p8_rows[l][pos] * eb
            s_row.append(-dist)
            # Integer cost in units of (step_unit * 2 bits on dn_w): gu is 2x dn, T2=2b, T4=4b, T6=6b.
            # Shift by baseline T2 on gu -> +2*(n_t4 // step_unit) units per gu group (all non-negative!).
            sz_row.append(2 * (n_t4 // step_unit))
            c8_row.append(b8)
            c1_row.append(b1)
            meta_row.append(("gu_t2", n_t2))
        scores.append(s_row)
        size_int.append(sz_row)
        m8_c.append(c8_row)
        m1_c.append(c1_row)
        options_meta.append(meta_row)

    # Down groups (upgrading hot head from T4 -> T6 costs size & BW, reduces distortion;
    # down feeds the residual stream directly without SwiGLU attenuation -> 1.50x sensitivity).
    raw_dn_cands = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    dn_cands = sorted({min(n_exp, k * step_unit) for k in raw_dn_cands})
    for l in range(n_layers):
        v = float(layer_visits(l, core_start=core_start, core_end=core_end))
        s_row = []
        sz_row = []
        c8_row = []
        c1_row = []
        meta_row = []
        for n_t6 in dn_cands:
            dist = 0.0
            b1 = 0.0
            b8 = 0.0
            for pos in range(n_exp):
                tier = "t6" if pos < n_t6 else "t4"
                bits = TIER_BITS_MAP[tier]
                dist += v * w_dist_rows[l][pos] * TIER_REL_MSE_VS_T4[tier] * 1.50
                eb = (dn_w * bits) / 8.0 / 1e9
                b1 += v * p1_rows[l][pos] * eb
                b8 += v * p8_rows[l][pos] * eb
            s_row.append(-dist)
            # Baseline T4 on dn -> +1*(n_t6 // step_unit) units per dn group.
            sz_row.append(n_t6 // step_unit)
            c8_row.append(b8)
            c1_row.append(b1)
            meta_row.append(("dn_t6", n_t6))
        scores.append(s_row)
        size_int.append(sz_row)
        m8_c.append(c8_row)
        m1_c.append(c1_row)
        options_meta.append(meta_row)

    # Convert max_total_gib -> max integer units above baseline (all gu=T2, all dn=T4 -> avg_bpw = 8/3 = 2.6667).
    base_bytes = (
        INKLING_NON_EXPERT_RESIDENT_INT8_BYTES
        + INKLING_EXPERT_META_BYTES
        + (n_layers * n_exp * (int(gu_w) * 2 + int(dn_w) * 4)) // 8
    )
    unit_bytes = (step_unit * int(dn_w) * 2) // 8  # 2 extra bits on `step_unit` down experts
    max_total_bytes = int(float(max_total_gib) * float(GIB))
    size_budget_int = max(0, (max_total_bytes - base_bytes) // unit_bytes)

    exp_m8_cap = float(max_m8_gb_per_round) - INKLING_NON_EXPERT_ACTIVE_GB
    exp_m1_cap = float(max_m1_gb_per_tok) - INKLING_NON_EXPERT_ACTIVE_GB

    chosen = _solve_multi_budget_rco_py(
        scores, size_int, size_budget_int, m8_c, exp_m8_cap, m1_c, exp_m1_cap
    )

    gu_tiers = [["t4"] * n_exp for _ in range(n_layers)]
    dn_tiers = [["t4"] * n_exp for _ in range(n_layers)]
    gu_t2_counts: List[int] = []
    dn_t6_counts: List[int] = []
    for l in range(n_layers):
        order = sorted_orders[l]
        _, n_t2 = options_meta[l][chosen[l]]
        _, n_t6 = options_meta[n_layers + l][chosen[n_layers + l]]
        gu_t2_counts.append(n_t2)
        dn_t6_counts.append(n_t6)
        for pos in range(n_exp - n_t2, n_exp):
            gu_tiers[l][order[pos]] = "t2"
        for pos in range(0, n_t6):
            dn_tiers[l][order[pos]] = "t6"

    est = estimate_inkling2_footprint_and_bw(gu_tiers, dn_tiers, int8_embed=True, hit_shares=shares)
    return {
        "candidate": "B1",
        "family": "T6/T4/T2",
        "int8_embed": True,
        "gu_tiers": gu_tiers,
        "dn_tiers": dn_tiers,
        "gu_t2_counts": gu_t2_counts,
        "dn_t6_counts": dn_t6_counts,
        "estimate": est,
    }


def allocate_b2_t5_t4_t3(
    hit_shares: Optional[Sequence[Sequence[float]]] = None,
    *,
    g2_weights: Optional[Sequence[Sequence[float]]] = None,
    max_bpw: float = LOCKED_B2_MAX_BPW,
    max_total_gib: float = LOCKED_MAX_TOTAL_GIB,
    max_m8_gb_per_round: float = LOCKED_MAX_M8_GB_PER_ROUND,
    max_m1_gb_per_tok: float = LOCKED_MAX_M1_GB_PER_TOK,
    core_start: int = INKLING_CORE_START,
    core_end: int = INKLING_CORE_END,
) -> Dict[str, Any]:
    """Build strictly feasible Track B `B2` (`T5/T4/T3` asymmetric via dual-budget RCO + `INT8 block_128` embed).

    - Cold `gu` @ `T3` (`2b+1b`, zero LUT), hot `dn`/core @ `T5` (`4b+1b`, zero LUT), rest `T4`
    - Strictly satisfies `avg_bpw <= 3.75`, `total_gib <= 12.80`, `m8_gb_per_round <= 8.95`, `m1_gb_per_tok <= 3.12`.
    """
    shares = default_inkling_zipf_shares() if hit_shares is None else hit_shares
    n_layers = len(shares)
    n_exp = len(shares[0])
    step_e = max(1, n_exp // 8)  # 16-expert steps on E=128

    gu_w = float(INKLING_GU_WEIGHTS_PER_EXPERT)
    dn_w = float(INKLING_DN_WEIGHTS_PER_EXPERT)

    sorted_orders: List[List[int]] = []
    options_meta: List[List[Tuple[str, int]]] = []
    scores: List[List[float]] = []
    size_int: List[List[int]] = []
    m8_c: List[List[float]] = []
    m1_c: List[List[float]] = []

    p1_rows: List[List[float]] = []
    p8_rows: List[List[float]] = []
    w_dist_rows: List[List[float]] = []
    for l in range(n_layers):
        rank_src = g2_weights[l] if g2_weights is not None else shares[l]
        order = sorted(range(n_exp), key=lambda e: (-float(rank_src[e]), -float(shares[l][e]), e))
        sorted_orders.append(order)
        s_ord = [max(0.0, float(shares[l][e])) for e in order]
        tot = sum(s_ord)
        p_ord = [x / tot for x in s_ord] if tot > 0.0 else [1.0 / float(n_exp)] * n_exp
        p1_r = [min(1.0, float(INKLING_TOP_K) * p) for p in p_ord]
        p1_rows.append(p1_r)
        p8_rows.append(calibrate_m8_hit_probs_py(p_ord))
        if g2_weights is not None:
            g_ord = [max(0.0, float(g2_weights[l][e])) for e in order]
            gt = sum(g_ord)
            w_dist_rows.append([float(INKLING_TOP_K) * x / gt for x in g_ord] if gt > 0.0 else p1_r)
        else:
            w_dist_rows.append(p1_r)

    # Gate-up groups: cold n_t3 experts @ T3, rest @ T4.
    for l in range(n_layers):
        v = float(layer_visits(l, core_start=core_start, core_end=core_end))
        cands = list(range(0, n_exp + 1, step_e))
        s_row: List[float] = []
        sz_row: List[int] = []
        c8_row: List[float] = []
        c1_row: List[float] = []
        meta_row: List[Tuple[str, int]] = []
        for n_t3 in cands:
            n_t4 = n_exp - n_t3
            dist = b1 = b8 = 0.0
            for pos in range(n_exp):
                tier = "t4" if pos < n_t4 else "t3"
                bits = TIER_BITS_MAP[tier]
                dist += v * w_dist_rows[l][pos] * TIER_REL_MSE_VS_T4[tier] * 1.0
                eb = (gu_w * bits) / 8.0 / 1e9
                b1 += v * p1_rows[l][pos] * eb
                b8 += v * p8_rows[l][pos] * eb
            s_row.append(-dist)
            # Units of (step_e * 1 bit on dn_w): gu is 2x dn, baseline T3 on gu -> +2*(n_t4 // step_e).
            sz_row.append(2 * (n_t4 // step_e))
            c8_row.append(b8)
            c1_row.append(b1)
            meta_row.append(("gu_t3", n_t3))
        scores.append(s_row)
        size_int.append(sz_row)
        m8_c.append(c8_row)
        m1_c.append(c1_row)
        options_meta.append(meta_row)

    # Down groups: hot n_t5 experts @ T5, rest @ T4 (baseline T4 -> +1*(n_t5 // step_e)).
    for l in range(n_layers):
        v = float(layer_visits(l, core_start=core_start, core_end=core_end))
        cands = list(range(0, n_exp + 1, step_e))
        s_row = []
        sz_row = []
        c8_row = []
        c1_row = []
        meta_row = []
        for n_t5 in cands:
            dist = b1 = b8 = 0.0
            for pos in range(n_exp):
                tier = "t5" if pos < n_t5 else "t4"
                bits = TIER_BITS_MAP[tier]
                dist += v * w_dist_rows[l][pos] * TIER_REL_MSE_VS_T4[tier] * 1.50
                eb = (dn_w * bits) / 8.0 / 1e9
                b1 += v * p1_rows[l][pos] * eb
                b8 += v * p8_rows[l][pos] * eb
            s_row.append(-dist)
            sz_row.append(n_t5 // step_e)
            c8_row.append(b8)
            c1_row.append(b1)
            meta_row.append(("dn_t5", n_t5))
        scores.append(s_row)
        size_int.append(sz_row)
        m8_c.append(c8_row)
        m1_c.append(c1_row)
        options_meta.append(meta_row)

    # Effective byte budget is min(max_total_gib, bpw_cap).
    base_exp_bytes = (n_layers * n_exp * (int(gu_w) * 3 + int(dn_w) * 4)) // 8
    base_total_bytes = INKLING_NON_EXPERT_RESIDENT_INT8_BYTES + INKLING_EXPERT_META_BYTES + base_exp_bytes
    unit_bytes = (step_e * int(dn_w) * 1) // 8  # 1 extra bit on `step_e` down experts

    cap_from_gib = int(float(max_total_gib) * float(GIB))
    cap_from_bpw = (
        INKLING_NON_EXPERT_RESIDENT_INT8_BYTES
        + INKLING_EXPERT_META_BYTES
        + int(float(max_bpw) * float(INKLING_BYTES_PER_BIT_ALL_EXPERTS))
    )
    eff_cap_bytes = min(cap_from_gib, cap_from_bpw)
    size_budget_int = max(0, (eff_cap_bytes - base_total_bytes) // unit_bytes)

    exp_m8_cap = float(max_m8_gb_per_round) - INKLING_NON_EXPERT_ACTIVE_GB
    exp_m1_cap = float(max_m1_gb_per_tok) - INKLING_NON_EXPERT_ACTIVE_GB

    chosen = _solve_multi_budget_rco_py(
        scores, size_int, size_budget_int, m8_c, exp_m8_cap, m1_c, exp_m1_cap
    )

    gu_tiers = [["t4"] * n_exp for _ in range(n_layers)]
    dn_tiers = [["t4"] * n_exp for _ in range(n_layers)]
    gu_t3_counts: List[int] = []
    dn_t5_counts: List[int] = []
    for l in range(n_layers):
        order = sorted_orders[l]
        _, n_t3 = options_meta[l][chosen[l]]
        _, n_t5 = options_meta[n_layers + l][chosen[n_layers + l]]
        gu_t3_counts.append(n_t3)
        dn_t5_counts.append(n_t5)
        for pos in range(n_exp - n_t3, n_exp):
            gu_tiers[l][order[pos]] = "t3"
        for pos in range(0, n_t5):
            dn_tiers[l][order[pos]] = "t5"

    est = estimate_inkling2_footprint_and_bw(gu_tiers, dn_tiers, int8_embed=True, hit_shares=shares)
    return {
        "candidate": "B2",
        "family": "T5/T4/T3",
        "int8_embed": True,
        "gu_tiers": gu_tiers,
        "dn_tiers": dn_tiers,
        "gu_t3_counts": gu_t3_counts,
        "dn_t5_counts": dn_t5_counts,
        "estimate": est,
    }


# ---------------------------------------------------------------------------
# Strict Programmatic Track B Go/No-Go Gate Evaluator (Zero Deps)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackBCandidateMetrics:
    name: str  # "B0" | "B0-i8" | "B1" | "B2"
    sealed_kl_nats: float
    m8_gb_per_round: float
    m1_gb_per_tok: float
    total_gib: float
    p95_kl_nats: Optional[float] = None
    top1_agreement_pct: Optional[float] = None
    dflash_tap_rel_mse: Optional[Dict[int, float]] = None


def evaluate_track_b_gate(
    b0: TrackBCandidateMetrics,
    candidates: Sequence[TrackBCandidateMetrics],
    *,
    min_kl_gain: float = LOCKED_MIN_KL_GAIN_VS_B0,
    max_m8_gb_per_round: float = LOCKED_MAX_M8_GB_PER_ROUND,
    max_m1_gb_per_tok: float = LOCKED_MAX_M1_GB_PER_TOK,
    max_total_gib: float = LOCKED_MAX_TOTAL_GIB,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Check ALL 4 locked Go/No-Go bars for `B1` (`T6/T4/T2`) and `B2` (`T5/T4/T3`) vs `B0` (`Speed v1.5`).

    Locked bars:
      1. `kl_gain = b0.sealed_kl_nats - cand.sealed_kl_nats >= 0.0040`
      2. `cand.m8_gb_per_round <= 8.95`
      3. `cand.m1_gb_per_tok <= 3.12`
      4. `cand.total_gib <= 12.80`
    Also verifies `p95_kl_nats <= b0.p95_kl_nats` and `dflash_tap_rel_mse[t] <= b0.dflash_tap_rel_mse[t]`
    when those fields are provided on both `b0` and the candidate.

    Emits atomic JSON verdict: `"ship_speed_v1_5"` | `"promote_b1_t6_t4_t2"` | `"promote_b2_t5_t4_t3"`.
    """
    eps = 1e-12
    evals: Dict[str, Dict[str, Any]] = {}
    passing: List[TrackBCandidateMetrics] = []

    for cand in candidates:
        kl_gain = float(b0.sealed_kl_nats) - float(cand.sealed_kl_nats)
        bar_kl = math.isfinite(kl_gain) and (kl_gain >= float(min_kl_gain) - eps)
        bar_m8 = math.isfinite(cand.m8_gb_per_round) and (float(cand.m8_gb_per_round) <= float(max_m8_gb_per_round) + eps)
        bar_m1 = math.isfinite(cand.m1_gb_per_tok) and (float(cand.m1_gb_per_tok) <= float(max_m1_gb_per_tok) + eps)
        bar_gib = math.isfinite(cand.total_gib) and (float(cand.total_gib) <= float(max_total_gib) + eps)

        bar_p95 = True
        if b0.p95_kl_nats is not None and cand.p95_kl_nats is not None:
            bar_p95 = float(cand.p95_kl_nats) <= float(b0.p95_kl_nats) + eps

        bar_taps = True
        if b0.dflash_tap_rel_mse is not None and cand.dflash_tap_rel_mse is not None:
            for tid, b_val in b0.dflash_tap_rel_mse.items():
                c_val = cand.dflash_tap_rel_mse.get(tid, cand.dflash_tap_rel_mse.get(str(tid)))  # type: ignore[arg-type]
                if c_val is not None and float(c_val) > float(b_val) + eps:
                    bar_taps = False

        cname_up = str(cand.name).upper()
        is_promotable = cname_up in ("B1", "B2")
        all_bars_pass = bool(bar_kl and bar_m8 and bar_m1 and bar_gib and bar_p95 and bar_taps)
        evals[cand.name] = {
            "name": cand.name,
            "sealed_kl_nats": float(cand.sealed_kl_nats),
            "kl_gain_vs_b0": round(kl_gain, 6),
            "m8_gb_per_round": float(cand.m8_gb_per_round),
            "m1_gb_per_tok": float(cand.m1_gb_per_tok),
            "total_gib": float(cand.total_gib),
            "p95_kl_nats": cand.p95_kl_nats,
            "top1_agreement_pct": cand.top1_agreement_pct,
            "bars": {
                "kl_gain_ge_0_0040": bar_kl,
                "m8_le_8_95": bar_m8,
                "m1_le_3_12": bar_m1,
                "total_gib_le_12_80": bar_gib,
                "p95_le_b0": bar_p95,
                "dflash_taps_le_b0": bar_taps,
            },
            "all_bars_pass": all_bars_pass,
            "promotable_candidate": is_promotable,
        }
        if is_promotable and all_bars_pass:
            passing.append(cand)

    if not passing:
        verdict = VERDICT_SHIP_V1_5
        winner_name = b0.name
        requires_gate_g0b = False
        reason = "Neither B1 (T6/T4/T2) nor B2 (T5/T4/T3) cleared all 4 locked Track B bars; ship Speed v1.5 immediately."
    else:
        # Lowest sealed KL wins; prefer B1 on tie since B1 needs zero new bitwidth kernels.
        passing.sort(key=lambda c: (float(c.sealed_kl_nats), 0 if c.name.upper() == "B1" else 1))
        win = passing[0]
        winner_name = win.name
        if win.name.upper() == "B1":
            verdict = VERDICT_PROMOTE_B1
            requires_gate_g0b = False
            reason = "B1 (T6/T4/T2) cleared all 4 locked bars with zero new bitwidth kernels needed."
        else:
            verdict = VERDICT_PROMOTE_B2
            requires_gate_g0b = True
            reason = "B2 (T5/T4/T3) cleared all 4 locked bars; run local M5 Max Gate G0b for T5/T3 before engine integration."

    payload: Dict[str, Any] = {
        "verdict": verdict,
        "winner": winner_name,
        "requires_gate_g0b_silicon": requires_gate_g0b,
        "reason": reason,
        "locked_bars": {
            "min_kl_gain_vs_b0": float(min_kl_gain),
            "max_m8_gb_per_round": float(max_m8_gb_per_round),
            "max_m1_gb_per_tok": float(max_m1_gb_per_tok),
            "max_total_gib": float(max_total_gib),
        },
        "b0_control": {
            "name": b0.name,
            "sealed_kl_nats": float(b0.sealed_kl_nats),
            "m8_gb_per_round": float(b0.m8_gb_per_round),
            "m1_gb_per_tok": float(b0.m1_gb_per_tok),
            "total_gib": float(b0.total_gib),
            "p95_kl_nats": b0.p95_kl_nats,
            "top1_agreement_pct": b0.top1_agreement_pct,
        },
        "candidates": evals,
    }
    if out_json:
        atomic_write_json(out_json, payload)
    return payload


# ---------------------------------------------------------------------------
# Fast Clean-Room Rotated T2 GSQ Refiner (Cold/Prelude `gu` Subset Only)
# ---------------------------------------------------------------------------


def _fast_rotated_gsq_t2_subset_torch(
    w_rot_t2: Any,
    x_rot_samples: Any,
    j0_signed: Any,
    scales_init: Any,
    *,
    steps: int = 24,
    lr_logits: float = 5e-4,
    lr_scale: float = 1e-4,
    tau_start: float = 1.0,
    tau_end: float = 0.05,
    kappa_start: float = 300.0,
    kappa_end: float = 1000.0,
    seed: int = 1337,
) -> Tuple[Any, Any]:
    """Fast rotated `T2` Gumbel-Softmax refinement on a single cold `gu` expert (`[N, K]`).

    Minimizes `|| x_rot @ (s * u_bar)^T - x_rot @ W_rot^T ||_F^2` over `4` mid-riser levels
    `{-1.5, -0.5, +0.5, +1.5}` with Lion-style sign updates and exact hard `argmax` export.
    Guaranteed never to regress past warm-start GPTQ (`j0_signed`, `scales_init`).
    """
    import torch

    dev = w_rot_t2.device
    if x_rot_samples.numel() == 0 or steps <= 0:
        return j0_signed.to(torch.int8), sanitize_scales_f16_torch(scales_init)

    codebook = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=dev, dtype=torch.float32)
    j0_u2 = torch.clamp(j0_signed.to(torch.long) + 2, 0, 3)  # [N, K] in 0..3
    s0 = sanitize_scales_f16_torch(scales_init).to(torch.float32)

    # Gaussian distance prior centered on GPTQ warm-start `j0_u2`.
    c_idx = torch.arange(4, device=dev, dtype=torch.float32)
    lut = 0.06 * torch.exp(-((c_idx.unsqueeze(0) - c_idx.unsqueeze(1)) ** 2) / (2.0 * 0.7 * 0.7))
    logits = lut[j0_u2].clone().detach().requires_grad_(True)
    log_s = torch.zeros_like(s0, requires_grad=True)

    x_sub = x_rot_samples[: min(int(x_rot_samples.shape[0]), 512)].float()
    y_ref = (x_sub @ w_rot_t2.float().T).detach()
    ref_e = float((y_ref * y_ref).sum().item()) + 1e-12

    def _hard_err(l_t: Any, ls_t: Any) -> Tuple[float, Any, Any]:
        with torch.no_grad():
            idx = l_t.argmax(dim=-1)
            q_s = (idx - 2).to(torch.int8)
            s_c = sanitize_scales_f16_torch(s0 * torch.exp(torch.clamp(ls_t, -4.0, 4.0)))
            y_h = (x_sub @ (q_s.float() + 0.5).T) * s_c.float().unsqueeze(0)
            diff = y_h - y_ref
            return float((diff * diff).sum().item()) / ref_e, q_s, s_c

    best_err, best_q, best_s = _hard_err(logits, log_s)
    m_l = torch.zeros_like(logits)
    m_s = torch.zeros_like(log_s)
    gen = torch.Generator(device=dev if dev.type in ("cpu", "cuda") else "cpu")
    gen.manual_seed(int(seed) & 0x7FFF_FFFF)

    for st in range(int(steps)):
        prog = float(st) / float(max(int(steps) - 1, 1))
        tau = tau_end + 0.5 * (tau_start - tau_end) * (1.0 + math.cos(math.pi * prog))
        kappa = kappa_end + 0.5 * (kappa_start - kappa_end) * (1.0 + math.cos(math.pi * prog))
        lr_mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

        u_rand = torch.empty(logits.shape, device=gen.device, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6, generator=gen).to(dev)
        g_noise = -torch.log(-torch.log(u_rand))
        p = torch.softmax((kappa * logits + g_noise) / tau, dim=-1)
        u_bar = (p * codebook).sum(dim=-1)
        s_cur = s0 * torch.exp(torch.clamp(log_s, -4.0, 4.0))
        y_pred = (x_sub @ u_bar.T) * s_cur.unsqueeze(0)
        loss = ((y_pred - y_ref).pow(2).sum()) / ref_e
        g_l, g_s = torch.autograd.grad(loss, [logits, log_s])

        with torch.no_grad():
            # Clean-room Lion sign update (beta1=0.9, beta2=0.99).
            c_l = 0.9 * m_l + 0.1 * g_l
            logits.add_(torch.sign(c_l), alpha=-(lr_logits * lr_mult))
            m_l.mul_(0.99).add_(g_l, alpha=0.01)

            c_s = 0.9 * m_s + 0.1 * g_s
            log_s.add_(torch.sign(c_s), alpha=-(lr_scale * lr_mult))
            m_s.mul_(0.99).add_(g_s, alpha=0.01)

    fin_err, fin_q, fin_s = _hard_err(logits, log_s)
    if fin_err < best_err:
        return fin_q, fin_s
    return best_q, best_s


# ---------------------------------------------------------------------------
# Colab Run 1 Piggybacked Track B Runner (`B0`, `B0-i8`, `B1`, `B2`)
# ---------------------------------------------------------------------------


def run_track_b_gate_colab_torch(
    src_dir: str,
    b0_pack_dir: str,
    calib_sequences: Sequence[Sequence[int]],
    sealed_teacher_npz: str,
    out_dir: str,
    *,
    b0_i8_pack_dir: Optional[str] = None,
    sealed_hidden_npz: Optional[str] = None,
    batch_seqs: int = 8,
    chunk_experts: int = 32,
    gsq_steps: int = 24,
    device: str = "cuda",
    verdict_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Run piggybacked Track B mixed-tier gate (`B0`, `B0-i8`, `B1`, `B2`) on Colab Run 1.

    Reuses already-downloaded native `src_dir`, `calib_512`, and `sealed_256` teacher cache;
    evaluates every candidate apples-to-apples in compact `int8` VRAM with `act_f16=True`,
    flushes atomic candidate checkpoints to Drive, and writes the strict Go/No-Go verdict JSON.
    """
    import numpy as np
    import torch
    from .calibrate import FastInkling2GPU
    from .inkling2_source import SafetensorsStore, dequantize_native_expert_chunk_torch, load_config
    from .qad import TeacherTop64Dataset

    t0 = time.monotonic()
    os.makedirs(out_dir, exist_ok=True)
    out_verdict_path = verdict_json or os.path.join(os.path.abspath(out_dir), "track_b_verdict.json")
    dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    dev = torch.device(dev_str)

    cfg = load_config(src_dir)
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    h = int(tc["hidden_size"])
    ne = int(tc["n_routed_experts"])
    inter = int(tc["intermediate_size"])
    lc = tc.get("loop_config", {})
    core_start = int(lc.get("core_start", INKLING_CORE_START))
    core_end = int(lc.get("core_end", INKLING_CORE_END))
    eval_ds = TeacherTop64Dataset(sealed_teacher_npz, hidden_cache_path=sealed_hidden_npz)
    student_cls = get_inkling2_step3a_student_cls()

    # 1. Measure real routing shares & g^2 Hessians from B0 pack on calib_sequences (1 pass).
    hit_counts = np.zeros((n_layers, ne), dtype=np.int64)
    gu_g2 = np.zeros((n_layers, ne), dtype=np.float64)
    gu_g4 = np.zeros((n_layers, ne), dtype=np.float64)
    # Keep compact F16 input sample buffer for fast rotated T2 GSQ on cold prelude/gu experts.
    sample_x_by_layer: Dict[int, List[Any]] = {l: [] for l in range(n_layers)}

    def _scan_hook(l_idx: int, hn_np: Any, top_ids_np: Any, top_wts_np: Any) -> None:
        ids = np.asarray(top_ids_np)
        wts = np.asarray(top_wts_np, dtype=np.float64)
        for e_id, w_val in zip(ids.reshape(-1).tolist(), wts.reshape(-1).tolist()):
            hit_counts[l_idx, e_id] += 1
            w2 = w_val * w_val
            gu_g2[l_idx, e_id] += w2
            gu_g4[l_idx, e_id] += w2 * w2
        if len(sample_x_by_layer[l_idx]) < 2:
            sample_x_by_layer[l_idx].append(hn_np[: min(256, len(hn_np))].astype(np.float16).copy())

    scan_seqs = calib_sequences[: min(len(calib_sequences), 128)]
    with FastInkling2GPU(b0_pack_dir, act_f16=True, torch_device=dev_str, load_unembed=False) as runner:
        for b0_i in range(0, len(scan_seqs), max(1, int(batch_seqs))):
            runner.forward_logits_batch(
                scan_seqs[b0_i : b0_i + batch_seqs],
                expert_hook=_scan_hook,
                chunk_experts=chunk_experts,
                compute_logits=False,
            )

    hit_shares: List[List[float]] = []
    for l in range(n_layers):
        row = hit_counts[l].astype(np.float64)
        s = float(row.sum())
        hit_shares.append((row / s).tolist() if s > 0.0 else [1.0 / float(ne)] * ne)

    # 2. Evaluate B0 (Speed v1.5 control: All-T4 BF16 embed) on blind sealed_256.
    b0_student = student_cls(base_pack_dir=b0_pack_dir, cfg_run=InklingStep3AConfig(), device=dev_str)
    b0_eval = eval_step3a_student_on_teacher_cache(
        b0_student, eval_ds, eval_batch_seqs=batch_seqs, dflash_taps=DEFAULT_DFLASH_TAPS
    )
    b0_est = estimate_inkling2_footprint_and_bw(
        [["t4"] * ne for _ in range(n_layers)],
        [["t4"] * ne for _ in range(n_layers)],
        int8_embed=False,
        hit_shares=hit_shares,
        hidden=h,
        inter=inter,
        core_start=core_start,
        core_end=core_end,
    )
    b0_metrics = TrackBCandidateMetrics(
        name="B0",
        sealed_kl_nats=float(b0_eval["mean_kl_nats"]),
        m8_gb_per_round=float(b0_est["m8_gb_per_round"]),
        m1_gb_per_tok=float(b0_est["m1_gb_per_tok"]),
        total_gib=float(b0_est["total_gib"]),
        p95_kl_nats=float(b0_eval["p95_kl_nats"]),
        top1_agreement_pct=float(b0_eval["top1_agreement_pct"]),
        dflash_tap_rel_mse=b0_eval.get("dflash_tap_rel_mse"),
    )
    atomic_write_json(os.path.join(out_dir, "cand_B0.json"), {"eval": b0_eval, "estimate": b0_est})

    cand_metrics_list: List[TrackBCandidateMetrics] = []

    # 3. Optional B0-i8 (All-T4 + INT8 block_128 embed).
    if b0_i8_pack_dir and os.path.isdir(b0_i8_pack_dir):
        b0i8_student = student_cls(base_pack_dir=b0_i8_pack_dir, cfg_run=InklingStep3AConfig(), device=dev_str)
        b0i8_eval = eval_step3a_student_on_teacher_cache(
            b0i8_student, eval_ds, eval_batch_seqs=batch_seqs, dflash_taps=DEFAULT_DFLASH_TAPS
        )
        b0i8_est = estimate_inkling2_footprint_and_bw(
            [["t4"] * ne for _ in range(n_layers)],
            [["t4"] * ne for _ in range(n_layers)],
            int8_embed=True,
            hit_shares=hit_shares,
            hidden=h,
            inter=inter,
            core_start=core_start,
            core_end=core_end,
        )
        cand_metrics_list.append(
            TrackBCandidateMetrics(
                name="B0-i8",
                sealed_kl_nats=float(b0i8_eval["mean_kl_nats"]),
                m8_gb_per_round=float(b0i8_est["m8_gb_per_round"]),
                m1_gb_per_tok=float(b0i8_est["m1_gb_per_tok"]),
                total_gib=float(b0i8_est["total_gib"]),
                p95_kl_nats=float(b0i8_eval["p95_kl_nats"]),
                top1_agreement_pct=float(b0i8_eval["top1_agreement_pct"]),
                dflash_tap_rel_mse=b0i8_eval.get("dflash_tap_rel_mse"),
            )
        )
        atomic_write_json(os.path.join(out_dir, "cand_B0_i8.json"), {"eval": b0i8_eval, "estimate": b0i8_est})
        del b0i8_student
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Build dual-budget feasible allocations for B1 (T6/T4/T2) and B2 (T5/T4/T3) and score via in-place int8 bank swap!
    g2_shares: List[List[float]] = []
    for l in range(n_layers):
        row_g = gu_g2[l].astype(np.float64)
        sg = float(row_g.sum())
        g2_shares.append((row_g / sg).tolist() if sg > 0.0 else hit_shares[l])
    b1_plan = allocate_b1_t6_t4_t2(hit_shares, g2_weights=g2_shares, core_start=core_start, core_end=core_end)
    b2_plan = allocate_b2_t5_t4_t3(hit_shares, g2_weights=g2_shares, core_start=core_start, core_end=core_end)

    with SafetensorsStore(src_dir) as src_store:
        for plan in (b1_plan, b2_plan):
            cname = str(plan["candidate"])
            gu_tiers = plan["gu_tiers"]
            dn_tiers = plan["dn_tiers"]
            overrides: Dict[int, Dict[str, Any]] = {}

            for l in range(n_layers):
                gu_su_f16 = b0_student.frozen[f"L{l}_gu_su"].to(torch.float16)
                dn_su_f16 = b0_student.frozen[f"L{l}_dn_su"].to(torch.float16)
                gu_qi8 = b0_student.frozen[f"L{l}_gu_qi8"].clone()
                dn_qi8 = b0_student.frozen[f"L{l}_dn_qi8"].clone()
                lm = b0_student.layer_meta[l]
                gu_s = b0_student.scale_init[lm["k_gu_s"]].to(torch.float16).clone()
                dn_s = b0_student.scale_init[lm["k_dn_s"]].to(torch.float16).clone()

                su_gu_inv = 1.0 / gu_su_f16.to(torch.float64)
                su_dn_inv = 1.0 / dn_su_f16.to(torch.float64)
                x_samps_l = (
                    torch.from_numpy(np.concatenate(sample_x_by_layer[l], axis=0).astype(np.float32)).to(dev)
                    if sample_x_by_layer[l]
                    else torch.empty((0, h), device=dev)
                )
                x_rot_l = full_row_rotate_torch(x_samps_l * gu_su_f16.float().unsqueeze(0)) if x_samps_l.numel() else x_samps_l
                h_eye_gu = torch.eye(h, device=dev, dtype=torch.float64)
                h_eye_dn = torch.eye(inter, device=dev, dtype=torch.float64)

                # Re-quantize ONLY non-T4 experts (fast targeted tier substitution!).
                for tier_target in ("t6", "t5", "t3", "t2"):
                    gu_ids = [e for e in range(ne) if gu_tiers[l][e] == tier_target]
                    for idx_c in range(0, len(gu_ids), chunk_experts):
                        sub = gu_ids[idx_c : idx_c + chunk_experts]
                        w_sub = torch.cat(
                            [dequantize_native_expert_chunk_torch(src_store, l, "w13", e, e + 1, h, inter, device=dev_str) for e in sub],
                            dim=0,
                        )
                        w_rot = full_row_rotate_torch(w_sub.to(torch.float64) * su_gu_inv[None, None, :])
                        q_b, s_b = gptq_quantize_batch_torch(
                            w_rot, h_eye_gu, tier=tier_target, cd_iters=1, clip_steps=16
                        )
                        for pos, e in enumerate(sub):
                            qe, se = q_b[pos], s_b[pos]
                            if tier_target == "t2" and gsq_steps > 0 and x_rot_l.numel() > 0:
                                qe, se = _fast_rotated_gsq_t2_subset_torch(
                                    w_rot[pos], x_rot_l, qe, se, steps=gsq_steps, seed=1337 + l * 257 + e
                                )
                            gu_qi8[e].copy_(qe)
                            gu_s[e].copy_(se)
                        del w_sub, w_rot, q_b, s_b

                    dn_ids = [e for e in range(ne) if dn_tiers[l][e] == tier_target]
                    for idx_c in range(0, len(dn_ids), chunk_experts):
                        sub = dn_ids[idx_c : idx_c + chunk_experts]
                        w_sub = torch.cat(
                            [dequantize_native_expert_chunk_torch(src_store, l, "w2", e, e + 1, h, inter, device=dev_str) for e in sub],
                            dim=0,
                        )
                        su_sub_inv = torch.stack([su_dn_inv[e] for e in sub], dim=0)
                        w_rot = full_row_rotate_torch(w_sub.to(torch.float64) * su_sub_inv.unsqueeze(1))
                        q_b, s_b = gptq_quantize_batch_torch(
                            w_rot, h_eye_dn, tier=tier_target, cd_iters=1, clip_steps=16
                        )
                        for pos, e in enumerate(sub):
                            dn_qi8[e].copy_(q_b[pos])
                            dn_s[e].copy_(s_b[pos])
                        del w_sub, w_rot, q_b, s_b

                overrides[l] = {
                    "gu_su": gu_su_f16.cpu(),
                    "dn_su": dn_su_f16.cpu(),
                    "gu_qi8": gu_qi8.cpu(),
                    "dn_qi8": dn_qi8.cpu(),
                    "gu_s": gu_s.cpu(),
                    "dn_s": dn_s.cpu(),
                }
                del gu_qi8, dn_qi8, gu_s, dn_s

            eval_base = b0_i8_pack_dir if (b0_i8_pack_dir and os.path.isdir(b0_i8_pack_dir)) else b0_pack_dir
            cand_student = student_cls(
                base_pack_dir=eval_base,
                cfg_run=InklingStep3AConfig(),
                device=dev_str,
                expert_qi8_override=overrides,
            )
            cand_eval = eval_step3a_student_on_teacher_cache(
                cand_student, eval_ds, eval_batch_seqs=batch_seqs, dflash_taps=DEFAULT_DFLASH_TAPS
            )
            est = plan["estimate"]
            cand_metrics_list.append(
                TrackBCandidateMetrics(
                    name=cname,
                    sealed_kl_nats=float(cand_eval["mean_kl_nats"]),
                    m8_gb_per_round=float(est["m8_gb_per_round"]),
                    m1_gb_per_tok=float(est["m1_gb_per_tok"]),
                    total_gib=float(est["total_gib"]),
                    p95_kl_nats=float(cand_eval["p95_kl_nats"]),
                    top1_agreement_pct=float(cand_eval["top1_agreement_pct"]),
                    dflash_tap_rel_mse=cand_eval.get("dflash_tap_rel_mse"),
                )
            )
            atomic_write_json(
                os.path.join(out_dir, f"cand_{cname}.json"),
                {"candidate": cname, "family": plan["family"], "eval": cand_eval, "estimate": est},
            )
            del cand_student, overrides
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    del b0_student
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    verdict = evaluate_track_b_gate(b0_metrics, cand_metrics_list, out_json=out_verdict_path)
    verdict["elapsed_sec"] = round(time.monotonic() - t0, 2)
    atomic_write_json(out_verdict_path, verdict)
    return verdict


# ---------------------------------------------------------------------------
# Standalone CLI (`python3 -m tools.hrnax.speed_v2_gate`)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Inkling 2 Mini Track B (`Speed v2`) Mixed-Tier Gate & Bandwidth Estimator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_est = sub.add_parser("estimate", help="Offline pure-Python footprint + M=1/M=8 bandwidth check for B0/B0-i8/B1/B2")
    p_est.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("verdict", help="Evaluate Go/No-Go verdict from a JSON metrics file")
    p_eval.add_argument("--metrics-json", required=True)
    p_eval.add_argument("--out-json", default=None)

    p_run = sub.add_parser("run-colab", help="Run piggybacked Track B Colab gate (B0/B0-i8/B1/B2)")
    p_run.add_argument("--src", required=True)
    p_run.add_argument("--b0-pack", required=True)
    p_run.add_argument("--b0-i8-pack", default=None)
    p_run.add_argument("--calib-tokens", required=True)
    p_run.add_argument("--sealed-teacher-npz", required=True)
    p_run.add_argument("--sealed-hidden-npz", default=None)
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--verdict-json", default=None)
    p_run.add_argument("--batch-seqs", type=int, default=8)
    p_run.add_argument("--chunk-experts", type=int, default=32)
    p_run.add_argument("--gsq-steps", type=int, default=24)
    p_run.add_argument("--device", default="cuda")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.cmd == "estimate":
        shares = default_inkling_zipf_shares()
        b0 = estimate_inkling2_footprint_and_bw(
            [["t4"] * INKLING_NUM_EXPERTS for _ in range(INKLING_NUM_LAYERS)],
            [["t4"] * INKLING_NUM_EXPERTS for _ in range(INKLING_NUM_LAYERS)],
            int8_embed=False,
            hit_shares=shares,
        )
        b0_i8 = estimate_inkling2_footprint_and_bw(
            [["t4"] * INKLING_NUM_EXPERTS for _ in range(INKLING_NUM_LAYERS)],
            [["t4"] * INKLING_NUM_EXPERTS for _ in range(INKLING_NUM_LAYERS)],
            int8_embed=True,
            hit_shares=shares,
        )
        b1 = allocate_b1_t6_t4_t2(shares)
        b2 = allocate_b2_t5_t4_t3(shares)
        summary = {
            "B0": b0,
            "B0-i8": b0_i8,
            "B1": {"family": b1["family"], "estimate": b1["estimate"]},
            "B2": {"family": b2["family"], "estimate": b2["estimate"]},
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "verdict":
        with open(args.metrics_json, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        b0_d = raw["b0"]
        b0_m = TrackBCandidateMetrics(
            name=str(b0_d.get("name", "B0")),
            sealed_kl_nats=float(b0_d["sealed_kl_nats"]),
            m8_gb_per_round=float(b0_d["m8_gb_per_round"]),
            m1_gb_per_tok=float(b0_d["m1_gb_per_tok"]),
            total_gib=float(b0_d["total_gib"]),
            p95_kl_nats=b0_d.get("p95_kl_nats"),
            top1_agreement_pct=b0_d.get("top1_agreement_pct"),
            dflash_tap_rel_mse=b0_d.get("dflash_tap_rel_mse"),
        )
        cands = [
            TrackBCandidateMetrics(
                name=str(cd["name"]),
                sealed_kl_nats=float(cd["sealed_kl_nats"]),
                m8_gb_per_round=float(cd["m8_gb_per_round"]),
                m1_gb_per_tok=float(cd["m1_gb_per_tok"]),
                total_gib=float(cd["total_gib"]),
                p95_kl_nats=cd.get("p95_kl_nats"),
                top1_agreement_pct=cd.get("top1_agreement_pct"),
                dflash_tap_rel_mse=cd.get("dflash_tap_rel_mse"),
            )
            for cd in raw["candidates"]
        ]
        res = evaluate_track_b_gate(b0_m, cands, out_json=args.out_json)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "run-colab":
        from .inkling2_v3_ptq import _load_jsonl_sequences

        seqs = _load_jsonl_sequences(args.calib_tokens, max_seqs=512, seq_len=512)
        res = run_track_b_gate_colab_torch(
            src_dir=args.src,
            b0_pack_dir=args.b0_pack,
            b0_i8_pack_dir=args.b0_i8_pack,
            calib_sequences=seqs,
            sealed_teacher_npz=args.sealed_teacher_npz,
            sealed_hidden_npz=args.sealed_hidden_npz,
            out_dir=args.out_dir,
            batch_seqs=args.batch_seqs,
            chunk_experts=args.chunk_experts,
            gsq_steps=args.gsq_steps,
            device=args.device,
            verdict_json=args.verdict_json,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
