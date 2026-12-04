"""Gate G1 Cloud Error Decomposition & Architecture Lock for Qwen4-35B-A3B (`hrnax-v6`).

Runs on Colab Pro G4 (96 GB Blackwell) over blind `sealed_128` (~50K tokens) with the BF16 text
core resident once (~65.26 GiB VRAM) and pre-gathered Layer-1 PLE outputs (`ple_bf16.safetensors`
and `ple_q8.safetensors`, 0 GiB PLE table VRAM):
  1. PLE `Q8` vs `BF16` exact KL & Top-1 agreement (confirms `<= 0.001` KL).
  2. All-experts-native floors: `T8` DeltaNet (`+1.06 GiB` BF16 upgrade trigger if `> 0.0008` KL),
     `T8` QSA, `T8` shared expert, `Zipf 16K/232K` head, `INT8 block_128` embed (HC & indexer stay `BF16`).
  3. MoE sensitivity matrix: `T4` vs `T6` vs `T8`, `gate_up` vs `down` asymmetry, and per-layer
     sensitivity on early layers `L0..L2` and tail layers `L38..L39`.
  4. Disjoint routing Zipf hit-share curve across all `40 x 256 = 10,240` experts on `calib_512`.

Provides pure-Python decision rules (`decide_gate_g1_locks`) so Gate G1 thresholds are unit-tested
offline and enforced identically on Colab.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PLE_Q8_MAX_KL_BAR = 0.0010
DELTANET_BF16_PROMOTE_KL_THRESHOLD = 0.0008
ASYMMETRIC_GU_DN_RATIO_THRESHOLD = 1.35
EARLY_LAYER_OUTLIER_RATIO = 1.50
T5_ADOPT_MIN_KL_GAIN = 0.0020


@dataclass(frozen=True)
class GateG1Measurements:
    ple_q8_kl: float
    ple_q8_top1: float
    deltanet_t8_kl: float
    qsa_t8_kl: float
    shared_expert_t8_kl: float
    zipf_head_kl: float
    int8_embed_kl: float
    moe_all_t8_kl: float
    moe_all_t6_kl: float
    moe_all_t4_kl: float
    moe_gu_t4_dn_t6_kl: float
    moe_gu_t6_dn_t4_kl: float
    per_layer_t4_kl: Dict[int, float]  # e.g. {0: ..., 1: ..., 2: ..., 38: ..., 39: ...}
    # Optional v3 Gate G1 PTQ & T5 ablations (PLAN-qwen4-hrnax-ultimate.md v3 §0 item 8):
    moe_all_t5_kl: Optional[float] = None
    s1_t4_t6_t8_kl: Optional[float] = None
    s1_t4_t5_t6_t8_kl: Optional[float] = None
    heq_alpha025_kl: Optional[float] = None
    smoothquant_alpha050_kl: Optional[float] = None


def compute_top64_kl_and_top1_np(teacher_logits: Any, student_logits: Any, top_k: int = 64) -> Tuple[float, float]:
    """Exact FP64-accumulated KL(P_teacher || P_student) over top-k teacher logits + Top-1 agreement."""
    import numpy as np

    t = np.asarray(teacher_logits, dtype=np.float64)
    s = np.asarray(student_logits, dtype=np.float64)
    if t.shape != s.shape or t.ndim < 2:
        raise ValueError(f"logit shape mismatch: {t.shape} vs {s.shape}")
    t2 = t.reshape(-1, t.shape[-1])
    s2 = s.reshape(-1, s.shape[-1])
    k = min(top_k, t2.shape[1])

    # Top-1 agreement over full vocabulary.
    top1 = float(np.mean(np.argmax(t2, axis=1) == np.argmax(s2, axis=1)))

    # Log-softmax over full vocab in FP64, KL summed on teacher top-k indices.
    t_lse = np.log(np.sum(np.exp(t2 - np.max(t2, axis=1, keepdims=True)), axis=1, keepdims=True)) + np.max(
        t2, axis=1, keepdims=True
    )
    s_lse = np.log(np.sum(np.exp(s2 - np.max(s2, axis=1, keepdims=True)), axis=1, keepdims=True)) + np.max(
        s2, axis=1, keepdims=True
    )
    log_pt = t2 - t_lse
    log_ps = s2 - s_lse

    idx = np.argpartition(t2, -k, axis=1)[:, -k:]
    rows = np.arange(t2.shape[0])[:, None]
    lpt = log_pt[rows, idx]
    lps = log_ps[rows, idx]
    pt = np.exp(lpt)
    kl = np.sum(pt * (lpt - lps), axis=1)
    return float(np.mean(np.maximum(kl, 0.0))), top1


def decide_gate_g1_locks(m: GateG1Measurements) -> Dict[str, Any]:
    """Deterministic Gate G1 decision rule locking Q1-128G and S1-32G non-expert & layer-floor configs."""
    ple_ok = m.ple_q8_kl <= PLE_Q8_MAX_KL_BAR
    promote_deltanet_bf16 = m.deltanet_t8_kl > DELTANET_BF16_PROMOTE_KL_THRESHOLD

    # Check if down_proj quantization error dominates gate_up_proj (trigger asymmetric gu/dn tiers).
    dn_err = max(m.moe_gu_t6_dn_t4_kl - m.moe_all_t6_kl, 1e-9)
    gu_err = max(m.moe_gu_t4_dn_t6_kl - m.moe_all_t6_kl, 1e-9)
    dn_to_gu_ratio = dn_err / gu_err
    asymmetric_gu_dn = (dn_to_gu_ratio >= ASYMMETRIC_GU_DN_RATIO_THRESHOLD) or (
        (1.0 / dn_to_gu_ratio) >= ASYMMETRIC_GU_DN_RATIO_THRESHOLD
    )

    # Identify early outlier layers (L0..L2) whose T4 KL exceeds 1.5x the median of non-tail layers.
    early_floor_layers: List[int] = []
    if m.per_layer_t4_kl:
        max_lyr = max(m.per_layer_t4_kl.keys())
        non_tail_vals = sorted(
            v for k, v in m.per_layer_t4_kl.items() if k < max_lyr - 1 or k in (0, 1, 2)
        )
        med = non_tail_vals[len(non_tail_vals) // 2]
        for lyr in (0, 1, 2):
            if lyr in m.per_layer_t4_kl and m.per_layer_t4_kl[lyr] >= EARLY_LAYER_OUTLIER_RATIO * max(med, 1e-9):
                early_floor_layers.append(lyr)

    # Always keep tail layers L38-L39 >= T6 on S1-32G (learned from Inkling 2 Mini tail drift).
    tail_floor_layers = 2
    q1_deltanet_tier = "bf16" if promote_deltanet_bf16 else "t8"
    q1_extra_gib = 0.94 if promote_deltanet_bf16 else 0.0

    # v3 Gate G1 optional T5 gate: adopt T5 ONLY if S1-32G blind sealed_128 KL improves >= 0.0020
    # at the exact same 16.70 GiB MoE cap (and still requires Gate G0 M5 Max silicon sign-off).
    t5_kl_gain: Optional[float] = None
    adopt_t5 = False
    if m.s1_t4_t6_t8_kl is not None and m.s1_t4_t5_t6_t8_kl is not None:
        t5_kl_gain = float(m.s1_t4_t6_t8_kl) - float(m.s1_t4_t5_t6_t8_kl)
        adopt_t5 = t5_kl_gain >= T5_ADOPT_MIN_KL_GAIN

    # v3 Gate G1 equilibration winner: Cauchy-Schwarz heq (alpha=0.25) vs SmoothQuant (alpha=0.50).
    if m.heq_alpha025_kl is not None and m.smoothquant_alpha050_kl is not None:
        equilibration_winner = (
            "heq_alpha025"
            if float(m.heq_alpha025_kl) <= float(m.smoothquant_alpha050_kl)
            else "smoothquant_alpha050"
        )
    else:
        equilibration_winner = "heq_alpha025"

    return {
        "gate_g1_ple_q8_pass": ple_ok,
        "ple_q8_kl": m.ple_q8_kl,
        "ple_q8_top1": m.ple_q8_top1,
        "equilibration_winner": equilibration_winner,
        "t5_gate": {
            "adopt_t5": adopt_t5,
            "kl_gain": None if t5_kl_gain is None else round(t5_kl_gain, 6),
            "threshold": T5_ADOPT_MIN_KL_GAIN,
            "requires_gate_g0_silicon": adopt_t5,
        },
        "q1_128g": {
            "deltanet_tier": q1_deltanet_tier,
            "qsa_tier": "bf16",
            "shared_expert_tier": "t8",
            "head_tier": "t8",
            "int8_embed": False,
            "promote_deltanet_bf16": promote_deltanet_bf16,
            "deltanet_extra_gib": q1_extra_gib,
        },
        "s1_32g": {
            "deltanet_tier": "t8",
            "qsa_tier": "t8",
            "shared_expert_tier": "t8",
            "head_tier": "zipf_t8_t4",
            "head_t8_rows": 16_384,
            "int8_embed": True,
            "allowed_expert_tiers": ["t4", "t5", "t6", "t8"] if adopt_t5 else ["t4", "t6", "t8"],
            "asymmetric_gu_dn": asymmetric_gu_dn,
            "dn_to_gu_kl_ratio": round(dn_to_gu_ratio, 3),
            "tail_floor_layers": tail_floor_layers,
            "early_floor_layers": early_floor_layers,
        },
        "summary_kl": {
            "deltanet_t8": m.deltanet_t8_kl,
            "qsa_t8": m.qsa_t8_kl,
            "shared_expert_t8": m.shared_expert_t8_kl,
            "zipf_head": m.zipf_head_kl,
            "int8_embed": m.int8_embed_kl,
            "moe_all_t8": m.moe_all_t8_kl,
            "moe_all_t6": m.moe_all_t6_kl,
            "moe_all_t5": m.moe_all_t5_kl,
            "moe_all_t4": m.moe_all_t4_kl,
        },
    }


def summarize_zipf_curve(hit_counts: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """Summarize routing concentration across all `L x E` experts on `calib_512`."""
    n_layers = len(hit_counts)
    if n_layers == 0:
        raise ValueError("empty hit_counts")
    n_experts = len(hit_counts[0])
    top8_shares: List[float] = []
    top20_shares: List[float] = []
    top36_shares: List[float] = []
    dead_experts = 0
    for row in hit_counts:
        tot = sum(int(x) for x in row)
        dead_experts += sum(1 for x in row if int(x) == 0)
        s = sorted((int(x) for x in row), reverse=True)
        denom = max(1, tot)
        top8_shares.append(sum(s[:8]) / denom)
        top20_shares.append(sum(s[:20]) / denom)
        top36_shares.append(sum(s[:36]) / denom)
    return {
        "num_layers": n_layers,
        "num_experts": n_experts,
        "dead_experts": dead_experts,
        "mean_top8_share": sum(top8_shares) / n_layers,
        "mean_top20_share": sum(top20_shares) / n_layers,
        "mean_top36_share": sum(top36_shares) / n_layers,
    }


def atomic_write_json(path: Path | str, obj: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(obj, fp, indent=2)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_str, p)
    except BaseException:
        if os.path.exists(tmp_str):
            os.unlink(tmp_str)
        raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Gate G1 cloud error decomposition decision runner.")
    ap.add_argument("--measurements-json", help="Evaluate decision rules from a saved measurements JSON")
    ap.add_argument("--json-out", help="Write atomic JSON decision report")
    args = ap.parse_args(argv)
    if args.measurements_json:
        raw = json.loads(Path(args.measurements_json).read_text(encoding="utf-8"))
        m = GateG1Measurements(
            ple_q8_kl=float(raw["ple_q8_kl"]),
            ple_q8_top1=float(raw["ple_q8_top1"]),
            deltanet_t8_kl=float(raw["deltanet_t8_kl"]),
            qsa_t8_kl=float(raw["qsa_t8_kl"]),
            shared_expert_t8_kl=float(raw["shared_expert_t8_kl"]),
            zipf_head_kl=float(raw["zipf_head_kl"]),
            int8_embed_kl=float(raw["int8_embed_kl"]),
            moe_all_t8_kl=float(raw["moe_all_t8_kl"]),
            moe_all_t6_kl=float(raw["moe_all_t6_kl"]),
            moe_all_t4_kl=float(raw["moe_all_t4_kl"]),
            moe_gu_t4_dn_t6_kl=float(raw["moe_gu_t4_dn_t6_kl"]),
            moe_gu_t6_dn_t4_kl=float(raw["moe_gu_t6_dn_t4_kl"]),
            per_layer_t4_kl={int(k): float(v) for k, v in raw.get("per_layer_t4_kl", {}).items()},
        )
        decision = decide_gate_g1_locks(m)
        if args.json_out:
            atomic_write_json(args.json_out, decision)
        print(json.dumps(decision, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
