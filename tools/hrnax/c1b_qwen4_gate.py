#!/usr/bin/env python3
"""Gate C1b — Whole-Model Held-Out `sealed_256` KL Verification for Multiply-Free `Direct-L1`
Vector Trellis on Real `Qwen4-35B-A3B` (Colab Pro `G4` 96 GB Blackwell).

Owner-run ONLY (never launched automatically by coding sessions).
Reuses existing `/content/drive/MyDrive/ferro-qwen4-cook/` artifacts (`corpus/`, `ple_cache/`,
`teacher_cache/sealed_256_teacher.pt`, `reports/calib_512_scan.json`, `teacher_cache/calib_512_hdiag.pt`)
when present, with atomic JSON checkpointing after every single evaluation point.

Two clean stages:
  1. `--stage rtn-sweep` (~6-10 min, resident 65 GiB BF16 text core on 96 GB G4):
     40-layer whole-model `sealed_128`/`sealed_256` KL, `p95`, Top-1, PPL comparing:
       - `moe_all_t4_heq` (4.0b HR-NAX ref), `moe_all_t5_heq` (5.0b HR-NAX ref)
       - `moe_all_dl1_4b_heq` (`Direct-L1 V=2 L=12 char2`, 4.0 bpw)
       - `moe_all_dl1_3b_heq` (`Direct-L1 V=2 L=12 char2`, 3.0 bpw)
       - `moe_all_dl1_3b_fast_heq` (`Direct-L1 V=2 L=10 half2`, 3.0 bpw)
       - `moe_all_dl1_2b_v4_heq` (`Direct-L1 V=4 L=11 char4`, 2.0 bpw)
       - Exact `16.70 GiB` S1-32G MCKP comparisons (`T4/T6/T8` vs `DL1-4b/T6/T8` vs `DL1-2b/4b/T6/T8`)
  2. `--stage seq-ldlq` (~25-35 min per config, streaming 1 BF16 layer at a time, ~35 GiB peak VRAM):
     Full sequential `L0 -> L39` PTQ with `g^2`-weighted per-expert Hessians, Kish `n_eff` damping,
     Stage-2 post-quantization `H_down` propagation, FP64 Cholesky `hrq_su` polish, and GPU-batched
     Streaming `B_step=V` Lookahead-Viterbi LDLQ (`quantize_dl1_stream_ldlq_batch_torch`):
       - `--config all-t4`        (HR-NAX T4 GPTQ+CD baseline, 15.00 GiB MoE)
       - `--config all-dl1-4b`    (Direct-L1 V=2 L=12 4.0b StreamLDLQ, 15.00 GiB MoE -> Gate C1b-1)
       - `--config all-dl1-3b`    (Direct-L1 V=2 L=12 3.0b StreamLDLQ, 11.25 GiB MoE -> Gate C1b-2)
       - `--config s1-dl1-mixed`  (16.70 GiB MCKP 2b V4 / 4b V2 / T6 / T8 -> Gate C1b-3)

Use `--dry-run --json` locally offline to inspect the full plan, byte caps, and pass/fail bars.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .direct_l1_trellis import (
    DL1_SPECS,
    get_dl1_spec,
    pack_dl1_fresh_np,
    quantize_dl1_rtn_batch_torch,
    quantize_dl1_stream_ldlq_batch_torch,
    unpack_dl1_stream_np,
)
from .qwen4_decomp import (
    S1_MOE_CAP_BYTES,
    atomic_write_json,
    compute_equilibration_su_torch,
    quantize_dequant_hrnax_torch,
)
from .qwen4_ptq import allocate_mckp_split_tiers

C1B_1_MIN_KL_REDUCTION_FRAC = 0.25  # All-4b DL1 must cut KL by >= 25% vs All-4b T4 at identical GiB
C1B_2_MAX_KL_RATIO_VS_T4 = 1.15     # All-3b DL1 within <= +15% KL of All-4b T4 at 25% less RAM

# Empirical relative MSE proxies from Gate C1a real Qwen4-35B-A3B L00/L15/L39 measurements:
#   MSE_rel = 10^(-SQNR_dB / 10)
#   T2: 9.10 dB -> 0.1230, DL1-2b(V4 L11): 10.78 dB -> 0.0836, DL1-3b(V2 L12): 16.75 dB -> 0.0211
#   T4: 19.38 dB -> 0.01153, DL1-4b(V2 L12): 22.10 dB -> 0.00617, T5: 24.71 dB -> 0.00338
#   T6: ~28.3 dB -> 0.00148, T8: ~40.4 dB -> 0.000090
C1B_TIER_MSE_PROXIES: Dict[str, float] = {
    "dl1_2b": 0.0836,
    "dl1_3b": 0.0211,
    "t4": 0.01153,
    "dl1_4b": 0.00617,
    "t5": 0.00338,
    "t6": 0.00148,
    "t8": 0.000090,
}

C1B_TIER_BPW: Dict[str, float] = {
    "dl1_2b": 2.0,
    "dl1_3b": 3.0,
    "t4": 4.0,
    "dl1_4b": 4.0,
    "t5": 5.0,
    "t6": 6.0,
    "t8": 8.0,
}


def allocate_c1b_mckp_tiers(
    sensitivities_gu: Sequence[Sequence[float]],
    sensitivities_dn: Sequence[Sequence[float]],
    hidden: int,
    inter: int,
    max_moe_weight_bytes: int,
    allowed_tiers: Sequence[str],
    tier_mse_proxies: Optional[Dict[str, float]] = None,
    tail_floor_layers: int = 2,
    early_floor_layers: Sequence[int] = (),
) -> Dict[str, Any]:
    """Exact greedy Lagrange MCKP allocator supporting both HR-NAX (`t4/t5/t6/t8`) and Direct-L1 (`dl1_2b/3b/4b`).

    Mirrors `qwen4_ptq.allocate_mckp_split_tiers` with identical `temper_power=0.75`, `10%` median floor,
    and `tail_floor_layers` (`L38, L39 >= min(t6, max_tier)`).
    """
    from .qwen4_ptq import temper_sensitivities

    proxies = C1B_TIER_MSE_PROXIES if tier_mse_proxies is None else tier_mse_proxies
    ordered = sorted(allowed_tiers, key=lambda t: (C1B_TIER_BPW[t], -proxies[t]))
    n_layers = len(sensitivities_gu)
    n_experts = len(sensitivities_gu[0])
    expert_weights = 3 * hidden * inter  # gate_up (2*inter*hidden) + down (hidden*inter)

    def _bytes(t: str) -> int:
        return int(round(expert_weights * C1B_TIER_BPW[t] / 8.0))

    # Temper joint expert sensitivities (matching qwen4_ptq: flat 1D across all L*E experts)
    joint_flat = [
        float(sensitivities_gu[l][e]) + float(sensitivities_dn[l][e])
        for l in range(n_layers)
        for e in range(n_experts)
    ]
    w_eff_flat = temper_sensitivities(joint_flat, power=0.75, median_floor_frac=0.10)
    w_eff = [w_eff_flat[l * n_experts : (l + 1) * n_experts] for l in range(n_layers)]

    floor_set = set(int(l) for l in early_floor_layers if 0 <= int(l) < n_layers)
    for k_t in range(max(0, int(tail_floor_layers))):
        floor_set.add(n_layers - 1 - k_t)

    # Floor tier for protected layers: t6 if available else highest allowed
    floor_tier = "t6" if "t6" in ordered else ordered[-1]
    floor_idx = ordered.index(floor_tier)

    tier_idx = [
        [floor_idx if l in floor_set else 0 for _ in range(n_experts)]
        for l in range(n_layers)
    ]
    cur_bytes = sum(_bytes(ordered[tier_idx[l][e]]) for l in range(n_layers) for e in range(n_experts))

    # Greedy Lagrange marginal dMSE / dBytes upgrades (exact concave envelope over ordered tiers)
    import heapq

    heap: List[Tuple[float, int, int, int, int]] = []

    def _push_best_upgrade(l: int, e: int) -> None:
        ci = tier_idx[l][e]
        if ci + 1 >= len(ordered):
            return
        t_cur = ordered[ci]
        best_ratio = -1.0
        best_ni = -1
        for ni in range(ci + 1, len(ordered)):
            t_next = ordered[ni]
            db = _bytes(t_next) - _bytes(t_cur)
            dmse = proxies[t_cur] - proxies[t_next]
            if db <= 0 or dmse <= 0.0:
                continue
            ratio = (w_eff[l][e] * dmse) / float(db)
            if ratio > best_ratio:
                best_ratio = ratio
                best_ni = ni
        if best_ni >= 0:
            heapq.heappush(heap, (-best_ratio, l, e, ci, best_ni))

    for l in range(n_layers):
        for e in range(n_experts):
            _push_best_upgrade(l, e)

    while heap:
        neg_r, l, e, ci, ni = heapq.heappop(heap)
        if tier_idx[l][e] != ci:
            continue
        delta_b = _bytes(ordered[ni]) - _bytes(ordered[ci])
        if cur_bytes + delta_b <= max_moe_weight_bytes:
            tier_idx[l][e] = ni
            cur_bytes += delta_b
            _push_best_upgrade(l, e)

    counts: Dict[str, int] = {t: 0 for t in ordered}
    tiers_out: List[List[str]] = []
    for l in range(n_layers):
        row = [ordered[tier_idx[l][e]] for e in range(n_experts)]
        for t in row:
            counts[t] += 1
        tiers_out.append(row)

    total_w = n_layers * n_experts * expert_weights
    avg_bpw = (8.0 * cur_bytes) / max(1, total_w)
    return {
        "gu_tiers": tiers_out,
        "dn_tiers": [list(r) for r in tiers_out],
        "counts": counts,
        "total_bytes": cur_bytes,
        "total_gib": round(cur_bytes / (1024**3), 4),
        "cap_gib": round(max_moe_weight_bytes / (1024**3), 4),
        "avg_bpw": round(avg_bpw, 4),
    }


def decide_gate_c1b_verdict(
    all_t4_kl: float,
    all_dl1_4b_kl: Optional[float] = None,
    all_dl1_3b_kl: Optional[float] = None,
    s1_hrnax_kl: Optional[float] = None,
    s1_dl1_mixed_kl: Optional[float] = None,
) -> Dict[str, Any]:
    """Strict Gate C1b pass/fail decision logic (matches PLAN-cptc-nax-C1.md §2, no bars relaxed)."""
    out: Dict[str, Any] = {"all_t4_kl": all_t4_kl}
    if all_dl1_4b_kl is not None:
        red = (all_t4_kl - all_dl1_4b_kl) / max(all_t4_kl, 1e-12)
        out["c1b_1_all_4b"] = {
            "kl": all_dl1_4b_kl,
            "reduction_frac": round(red, 4),
            "bar_min_reduction": C1B_1_MIN_KL_REDUCTION_FRAC,
            "pass": red >= C1B_1_MIN_KL_REDUCTION_FRAC,
        }
    if all_dl1_3b_kl is not None:
        ratio = all_dl1_3b_kl / max(all_t4_kl, 1e-12)
        out["c1b_2_all_3b"] = {
            "kl": all_dl1_3b_kl,
            "ratio_vs_t4": round(ratio, 4),
            "bar_max_ratio": C1B_2_MAX_KL_RATIO_VS_T4,
            "pass": ratio <= C1B_2_MAX_KL_RATIO_VS_T4,
        }
    if s1_hrnax_kl is not None and s1_dl1_mixed_kl is not None:
        gain = s1_hrnax_kl - s1_dl1_mixed_kl
        out["c1b_3_s1_mixed"] = {
            "s1_hrnax_kl": s1_hrnax_kl,
            "s1_dl1_mixed_kl": s1_dl1_mixed_kl,
            "kl_gain": round(gain, 6),
            "pass": gain > 0.0,
        }
    return out


def quantize_dequant_dl1_rtn_torch(
    w: Any,
    tier: str,
    su_inv_f16: Optional[Any] = None,
    tensor_name: str = "dl1",
    passes: int = 2,
) -> Any:
    """Exact RTN Direct-L1 quantize + dequantize in plain space (drop-in match to `quantize_dequant_hrnax_torch`)."""
    import torch
    from .rotation import full_row_inv_rotate_torch, full_row_rotate_torch, tensor_signs_torch

    orig_dtype = w.dtype
    k = int(w.shape[-1])
    w32 = w.to(torch.float32)
    if su_inv_f16 is not None:
        su = su_inv_f16.to(device=w.device, dtype=torch.float64)
        su_exact = (1.0 / su).to(torch.float32)
        if w32.ndim == 3 and su.ndim == 2:
            w_rot = full_row_rotate_torch(w32 * su_exact.unsqueeze(1))
        elif w32.ndim == 3 and su.ndim == 1:
            w_rot = full_row_rotate_torch(w32 * su_exact.view(1, 1, k))
        else:
            w_rot = full_row_rotate_torch(w32 * su_exact.unsqueeze(0))
        q_i8, s_f16, _ = quantize_dl1_rtn_batch_torch(w_rot, tier, passes=passes)
        w_rot_hat = q_i8.to(torch.float32) * s_f16.to(torch.float32).unsqueeze(-1)
        w_plain = full_row_inv_rotate_torch(w_rot_hat)
        su32 = su.to(torch.float32)
        if w32.ndim == 3 and su.ndim == 2:
            return (w_plain * su32.unsqueeze(1)).to(orig_dtype)
        elif w32.ndim == 3 and su.ndim == 1:
            return (w_plain * su32.view(1, 1, k)).to(orig_dtype)
        return (w_plain * su32.unsqueeze(0)).to(orig_dtype)
    else:
        signs = tensor_signs_torch(tensor_name, k, device=w.device, dtype=torch.float32)
        w_rot = full_row_rotate_torch(w32 * signs)
        q_i8, s_f16, _ = quantize_dl1_rtn_batch_torch(w_rot, tier, passes=passes)
        w_rot_hat = q_i8.to(torch.float32) * s_f16.to(torch.float32).unsqueeze(-1)
        return (full_row_inv_rotate_torch(w_rot_hat) * signs).to(orig_dtype)


def run_c1b_rtn_sweep_gpu(
    model_dir: Path | str,
    sealed_jsonl: Path | str,
    ple_cache_dir: Path | str,
    drive_dir: Path | str,
    sealed_seqs_eval: int = 128,
    batch_size: int = 8,
    logit_batch_size: int = 4,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Track 1 (~6-10 min on Colab G4): 40-layer whole-model RTN + MCKP sweep on real Qwen4-35B-A3B."""
    import torch
    from .qwen4_decomp import (
        _compute_teacher_top64_from_x_final,
        _eval_kl_top1_detailed_against_teacher_cache,
        _load_ple_gathered_torch,
    )
    from .qwen4_ple_gather import load_token_sequences_jsonl
    from .qwen4_source import Qwen4TextModel, StreamingQwen4Source

    t0 = time.monotonic()
    dd = Path(drive_dir)
    reports_dir = dd / "reports"
    teacher_dir = dd / "teacher_cache"
    reports_dir.mkdir(parents=True, exist_ok=True)
    prog_path = reports_dir / "gate_c1b_rtn_sweep.json"
    progress: Dict[str, Any] = json.loads(prog_path.read_text()) if prog_path.is_file() else {}

    def _log(msg: str) -> None:
        vram = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        print(f"[c1b_rtn {time.monotonic() - t0:6.1f}s | vram={vram:5.2f}GiB] {msg}", flush=True)

    sealed_seqs = load_token_sequences_jsonl(sealed_jsonl)
    n_eval = min(int(sealed_seqs_eval), len(sealed_seqs))
    seq_len = len(sealed_seqs[0])
    eval_ids = torch.tensor(sealed_seqs[:n_eval], dtype=torch.long)

    # Load pre-gathered PLE (sealed slice sits right after calib_512 in ple_bf16.safetensors)
    ple_bf16_flat, ple_lens = _load_ple_gathered_torch(Path(ple_cache_dir) / "ple_bf16.safetensors")
    n_total_ple = len(ple_lens)
    n_calib_ple = n_total_ple - len(sealed_seqs)
    ple_dim = int(ple_bf16_flat.shape[-1])
    ple_eval_bf16 = ple_bf16_flat[n_calib_ple * seq_len : (n_calib_ple + n_eval) * seq_len].reshape(
        n_eval, seq_len, ple_dim
    )

    _log(f"loading BF16 Qwen4 text core from {model_dir} (eval={n_eval}x{seq_len})")
    src = StreamingQwen4Source(model_dir)
    model = Qwen4TextModel.from_source(src, device=device, dtype=torch.bfloat16, progress_fn=_log)
    cfg = model.config
    n_layers = cfg.num_hidden_layers

    # Reuse existing sealed teacher cache from Drive if available!
    teacher_path = teacher_dir / f"sealed_{len(sealed_seqs)}_teacher.pt"
    if teacher_path.is_file():
        _log(f"reusing cached BF16 teacher from {teacher_path}")
        full_teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
        n_toks = n_eval * seq_len
        eval_teacher = {
            "top64_idx": full_teacher["top64_idx"][:n_toks],
            "top64_logp": full_teacher["top64_logp"][:n_toks],
            "argmax": full_teacher["argmax"][:n_toks],
        }
    else:
        _log("no cached teacher found; computing BF16 teacher logits once")
        h_t = model.embed_to_h(eval_ids).to("cpu")
        for li in range(n_layers):
            pb = ple_eval_bf16 if cfg.ple_layer_idx == li else None
            model.forward_layer_all(li, h_t, ple_all=pb, batch_size=batch_size)
        x_t = model.final_x_all(h_t, batch_size=batch_size)
        eval_teacher = _compute_teacher_top64_from_x_final(model, x_t, batch_size=logit_batch_size)
        if n_eval == len(sealed_seqs):
            teacher_dir.mkdir(parents=True, exist_ok=True)
            torch.save(eval_teacher, teacher_path)
            _log(f"saved reusable BF16 teacher cache -> {teacher_path}")
        del h_t, x_t
        gc.collect()
        torch.cuda.empty_cache()

    # Load calib_512 h_diag & scan sensitivities if present on Drive (for heq alpha=0.25 + MCKP)
    hdiag_path = teacher_dir / "calib_512_hdiag.pt"
    scan_path = reports_dir / "calib_512_scan.json"
    hdiag = torch.load(hdiag_path, map_location="cpu", weights_only=False) if hdiag_path.is_file() else None
    scan = json.loads(scan_path.read_text()) if scan_path.is_file() else None
    _log(f"Drive caches: hdiag={hdiag is not None}, scan={scan is not None}")

    def _eval_sweep(name: str, layer_ov_fn: Callable[[int], Optional[Dict[str, Any]]]) -> Dict[str, float]:
        if name in progress:
            _log(f"[cached] {name}: KL={progress[name]['kl']:.6f} p95={progress[name]['p95_kl']:.6f} top1={progress[name]['top1']*100:.2f}%")
            return progress[name]
        t_s = time.monotonic()
        h_buf = model.embed_to_h(eval_ids).to("cpu")
        for li in range(n_layers):
            pb = ple_eval_bf16 if cfg.ple_layer_idx == li else None
            ov = layer_ov_fn(li)
            model.forward_layer_all(li, h_buf, ple_all=pb, layer_override=ov, batch_size=batch_size)
            del ov
        x_fin = model.final_x_all(h_buf, batch_size=batch_size)
        stats = _eval_kl_top1_detailed_against_teacher_cache(
            model, x_fin, eval_teacher, input_ids=eval_ids, batch_size=logit_batch_size
        )
        stats["elapsed_s"] = round(time.monotonic() - t_s, 1)
        progress[name] = stats
        atomic_write_json(prog_path, progress)
        del h_buf, x_fin
        gc.collect()
        torch.cuda.empty_cache()
        _log(
            f"{name:28s}: KL={stats['kl']:.6f} | p95={stats['p95_kl']:.6f} | "
            f"top1={stats['top1']*100:.2f}% | ppl={stats.get('ppl', 0.0):.3f} ({stats['elapsed_s']:.1f}s)"
        )
        return stats

    def _make_uniform_moe_ov(tier: str) -> Callable[[int], Dict[str, Any]]:
        is_dl1 = tier in DL1_SPECS

        def _ov(li: int) -> Dict[str, Any]:
            w = model.layers[li]["moe"]
            su_gu = None
            su_dn = None
            if hdiag is not None:
                su_gu = compute_equilibration_su_torch(
                    w["gate_up"].reshape(-1, cfg.hidden_size),
                    hdiag["h_diag_gu"][li].to(w["gate_up"].device),
                    mode="heq",
                    tensor_name=f"l{li}.moe.gu",
                )
                su_dn = compute_equilibration_su_torch(
                    w["down"],
                    hdiag["h_diag_dn"][li].to(w["down"].device),
                    mode="heq",
                    tensor_name=f"l{li}.moe.dn",
                )
            if is_dl1:
                gu_hat = quantize_dequant_dl1_rtn_torch(w["gate_up"], tier, su_inv_f16=su_gu, tensor_name=f"l{li}.moe.gu")
                dn_hat = quantize_dequant_dl1_rtn_torch(w["down"], tier, su_inv_f16=su_dn, tensor_name=f"l{li}.moe.dn")
            else:
                gu_hat = quantize_dequant_hrnax_torch(w["gate_up"], tier, su_inv_f16=su_gu, tensor_name=f"l{li}.moe.gu")
                dn_hat = quantize_dequant_hrnax_torch(w["down"], tier, su_inv_f16=su_dn, tensor_name=f"l{li}.moe.dn")
            return {"moe": {"gate_up": gu_hat, "down": dn_hat}}

        return _ov

    # 1. Uniform 40-layer sweeps (apples-to-apples HR-NAX vs Direct-L1)
    s_t4 = _eval_sweep("moe_all_t4_heq", _make_uniform_moe_ov("t4"))
    _eval_sweep("moe_all_t5_heq", _make_uniform_moe_ov("t5"))
    s_dl4 = _eval_sweep("moe_all_dl1_4b_heq", _make_uniform_moe_ov("dl1_4b"))
    s_dl3 = _eval_sweep("moe_all_dl1_3b_heq", _make_uniform_moe_ov("dl1_3b"))
    _eval_sweep("moe_all_dl1_3b_fast_heq", _make_uniform_moe_ov("dl1_3b_fast"))
    _eval_sweep("moe_all_dl1_2b_v4_heq", _make_uniform_moe_ov("dl1_2b"))

    # 2. Exact 16.70 GiB S1-32G MCKP mixed-tier sweeps (when scan sensitivities exist on Drive)
    s1_hr_kl = None
    s1_dl_kl = None
    if scan is not None and "sens_gu" in scan and "sens_dn" in scan:
        for plan_name, allowed in [
            ("s1_mckp_hrnax_t4_t6_t8", ("t4", "t6", "t8")),
            ("s1_mckp_dl1_4b_t6_t8", ("dl1_4b", "t6", "t8")),
            ("s1_mckp_dl1_3b_4b_t6_t8", ("dl1_2b", "dl1_3b", "dl1_4b", "t6", "t8")),
        ]:
            plan = allocate_c1b_mckp_tiers(
                scan["sens_gu"],
                scan["sens_dn"],
                hidden=cfg.hidden_size,
                inter=cfg.moe_intermediate_size,
                max_moe_weight_bytes=S1_MOE_CAP_BYTES,
                allowed_tiers=allowed,
                tail_floor_layers=2,
            )
            _log(f"MCKP {plan_name}: {plan['total_gib']} GiB ({plan['avg_bpw']} bpw) counts={plan['counts']}")

            def _ov_mixed(li: int, _plan: Dict[str, Any] = plan) -> Dict[str, Any]:
                w = model.layers[li]["moe"]
                tiers_l = _plan["gu_tiers"][li]
                su_gu = None
                su_dn = None
                if hdiag is not None:
                    su_gu = compute_equilibration_su_torch(
                        w["gate_up"].reshape(-1, cfg.hidden_size),
                        hdiag["h_diag_gu"][li].to(w["gate_up"].device),
                        mode="heq",
                        tensor_name=f"l{li}.moe.gu",
                    )
                    su_dn = compute_equilibration_su_torch(
                        w["down"],
                        hdiag["h_diag_dn"][li].to(w["down"].device),
                        mode="heq",
                        tensor_name=f"l{li}.moe.dn",
                    )
                gu_out = torch.empty_like(w["gate_up"])
                dn_out = torch.empty_like(w["down"])
                for t_name in set(tiers_l):
                    eids = [e for e, tr in enumerate(tiers_l) if tr == t_name]
                    idx = torch.tensor(eids, device=w["gate_up"].device, dtype=torch.long)
                    su_dn_sub = None if su_dn is None else su_dn[idx]
                    if t_name in DL1_SPECS:
                        gu_out[idx] = quantize_dequant_dl1_rtn_torch(
                            w["gate_up"][idx], t_name, su_inv_f16=su_gu, tensor_name=f"l{li}.moe.gu"
                        )
                        dn_out[idx] = quantize_dequant_dl1_rtn_torch(
                            w["down"][idx], t_name, su_inv_f16=su_dn_sub, tensor_name=f"l{li}.moe.dn"
                        )
                    else:
                        gu_out[idx] = quantize_dequant_hrnax_torch(
                            w["gate_up"][idx], t_name, su_inv_f16=su_gu, tensor_name=f"l{li}.moe.gu"
                        )
                        dn_out[idx] = quantize_dequant_hrnax_torch(
                            w["down"][idx], t_name, su_inv_f16=su_dn_sub, tensor_name=f"l{li}.moe.dn"
                        )
                return {"moe": {"gate_up": gu_out, "down": dn_out}}

            st_p = _eval_sweep(plan_name, _ov_mixed)
            if plan_name == "s1_mckp_hrnax_t4_t6_t8":
                s1_hr_kl = st_p["kl"]
            elif plan_name == "s1_mckp_dl1_3b_4b_t6_t8":
                s1_dl_kl = st_p["kl"]

    verdict = decide_gate_c1b_verdict(
        all_t4_kl=s_t4["kl"],
        all_dl1_4b_kl=s_dl4["kl"],
        all_dl1_3b_kl=s_dl3["kl"],
        s1_hrnax_kl=s1_hr_kl,
        s1_dl1_mixed_kl=s1_dl_kl,
    )
    progress["rtn_verdict"] = verdict
    atomic_write_json(prog_path, progress)
    _log(f"Gate C1b Track 1 (RTN) verdict: {json.dumps(verdict)}")
    return progress


def run_c1b_seq_ldlq_gpu(
    config_name: str,
    model_dir: Path | str,
    calib_jsonl: Path | str,
    sealed_jsonl: Path | str,
    ple_cache_dir: Path | str,
    drive_dir: Path | str,
    batch_size: int = 8,
    logit_batch_size: int = 4,
    expert_batch_gu: int = 16,
    expert_batch_dn: int = 32,
    lookahead_steps: int = 6,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Track 2: Full 40-layer sequential PTQ (`L0 -> L39`, resident 65 GiB BF16 text core on 96 GB G4)
    comparing Streaming `B_step=V` Lookahead-Viterbi LDLQ against `HR-NAX` FP64 Cholesky GPTQ+CD on exact
    full-vocab `sealed_256` KL using `Qwen4TextModel` hooks (`stats_hook` + `layer_override`).
    """
    import torch
    from .qwen4_decomp import (
        _compute_teacher_top64_from_x_final,
        _eval_kl_top1_detailed_against_teacher_cache,
        _load_ple_gathered_torch,
    )
    from .qwen4_ple_gather import load_token_sequences_jsonl
    from .qwen4_ptq import (
        _solve_quadratic_su_polish_torch,
        gptq_quantize_batch_torch,
        save_layer_checkpoint_atomic,
    )
    from .qwen4_source import Qwen4TextModel, StreamingQwen4Source
    from .quant import MIN_SCALE_F16
    from .rotation import full_row_inv_rotate_torch, full_row_rotate_torch

    t0 = time.monotonic()
    dd = Path(drive_dir)
    reports_dir = dd / "reports"
    teacher_dir = dd / "teacher_cache"
    ckpt_root = dd / "ckpts" / f"c1b-{config_name}"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        vram = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        print(f"[c1b_seq:{config_name} {time.monotonic() - t0:6.1f}s | vram={vram:5.2f}GiB] {msg}", flush=True)

    calib_seqs = load_token_sequences_jsonl(calib_jsonl)
    sealed_seqs = load_token_sequences_jsonl(sealed_jsonl)
    n_calib = len(calib_seqs)
    n_sealed = len(sealed_seqs)
    seq_len = len(calib_seqs[0])
    calib_ids = torch.tensor(calib_seqs, dtype=torch.long)
    sealed_ids = torch.tensor(sealed_seqs, dtype=torch.long)

    ple_bf16_flat, ple_lens = _load_ple_gathered_torch(Path(ple_cache_dir) / "ple_bf16.safetensors")
    if len(ple_lens) != n_calib + n_sealed:
        raise ValueError(f"PLE cache seqs {len(ple_lens)} != calib+sealed {n_calib + n_sealed}")
    ple_dim = int(ple_bf16_flat.shape[-1])
    ple_calib = ple_bf16_flat[: n_calib * seq_len].reshape(n_calib, seq_len, ple_dim)
    ple_sealed = ple_bf16_flat[n_calib * seq_len :].reshape(n_sealed, seq_len, ple_dim)

    _log(f"loading BF16 Qwen4 text core from {model_dir} (calib={n_calib}x{seq_len}, sealed={n_sealed}x{seq_len})")
    src = StreamingQwen4Source(model_dir)
    model = Qwen4TextModel.from_source(src, device=device, dtype=torch.bfloat16, progress_fn=_log)
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_experts = cfg.num_experts
    hidden = cfg.hidden_size
    inter = cfg.moe_intermediate_size
    dev = model.device

    # Resolve per-layer expert tier map for this config
    scan_path = reports_dir / "calib_512_scan.json"
    if config_name == "all-t4":
        tier_map = [["t4"] * n_experts for _ in range(n_layers)]
    elif config_name == "all-dl1-4b":
        tier_map = [["dl1_4b"] * n_experts for _ in range(n_layers)]
    elif config_name == "all-dl1-3b":
        tier_map = [["dl1_3b"] * n_experts for _ in range(n_layers)]
    elif config_name == "s1-dl1-mixed":
        scan = json.loads(scan_path.read_text())
        plan = allocate_c1b_mckp_tiers(
            scan["sens_gu"],
            scan["sens_dn"],
            hidden=hidden,
            inter=inter,
            max_moe_weight_bytes=S1_MOE_CAP_BYTES,
            allowed_tiers=("dl1_2b", "dl1_3b", "dl1_4b", "t6", "t8"),
            tail_floor_layers=2,
        )
        tier_map = plan["gu_tiers"]
        _log(f"s1-dl1-mixed MCKP: {plan['total_gib']} GiB ({plan['avg_bpw']} bpw) counts={plan['counts']}")
    else:
        raise ValueError(f"unsupported seq-ldlq config {config_name!r}")

    h_calib = model.embed_to_h(calib_ids).to("cpu")   # ~4.0 GiB CPU
    h_sealed = model.embed_to_h(sealed_ids).to("cpu")  # ~2.0 GiB CPU
    hdiag_path = teacher_dir / "calib_512_hdiag.pt"
    hdiag_cache = torch.load(hdiag_path, map_location="cpu", weights_only=False) if hdiag_path.is_file() else None

    for l_idx in range(n_layers):
        t_l = time.monotonic()
        ckpt_path = ckpt_root / f"layer_{l_idx:02d}.pt"
        pb_c = ple_calib if cfg.ple_layer_idx == l_idx else None
        pb_s = ple_sealed if cfg.ple_layer_idx == l_idx else None
        w_moe = model.layers[l_idx]["moe"]

        if ckpt_path.is_file():
            _log(f"L{l_idx:02d}: loading cached checkpoint {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            gu_hat = ck["gu_hat"].to(device=dev, dtype=torch.bfloat16)
            dn_hat = ck["dn_hat"].to(device=dev, dtype=torch.bfloat16)
            del ck
        else:
            # Stage 1: Accumulate exact g^2-weighted per-expert H_gu [E, H, H] on real sequential h_calib
            h_gu_all = torch.zeros((n_experts, hidden, hidden), device=dev, dtype=torch.float32)  # 4.0 GiB
            sum_g2_gu = [0.0] * n_experts
            sum_g4_gu = [0.0] * n_experts

            def _hook_gu(ev: Dict[str, Any]) -> None:
                if ev["event"] != "expert":
                    return
                e = int(ev["expert_id"])
                we = ev["weights"].float()
                xe = ev["x_e"].float()
                g2 = we * we
                sum_g2_gu[e] += float(g2.sum().item())
                sum_g4_gu[e] += float((g2 * g2).sum().item())
                xg = xe * we.unsqueeze(-1)
                h_gu_all[e].add_(xg.T @ xg)

            h_probe = h_calib.clone()
            model.forward_layer_all(l_idx, h_probe, ple_all=pb_c, batch_size=batch_size, stats_hook=_hook_gu)
            del h_probe

            neff_gu = [
                (sum_g2_gu[e] ** 2) / max(sum_g4_gu[e], 1e-30) if sum_g4_gu[e] > 0.0 else 0.0
                for e in range(n_experts)
            ]
            live_gu = [e for e in range(n_experts) if sum_g2_gu[e] > 0.0]
            h_diag_gu_l = (
                torch.stack(
                    [torch.clamp(torch.diagonal(h_gu_all[e]) / max(sum_g2_gu[e], 1e-12), min=1e-12) for e in live_gu],
                    dim=0,
                ).mean(dim=0)
                if live_gu
                else torch.ones((hidden,), device=dev, dtype=torch.float32)
            )

            w_gu_orig = w_moe["gate_up"]  # [E, 2*I, H]
            su_gu = compute_equilibration_su_torch(
                w_gu_orig.reshape(-1, hidden), h_diag_gu_l, mode="heq", tensor_name=f"l{l_idx}.moe.gu"
            )
            su_gu64 = su_gu.to(torch.float64)
            su_gu_inv32 = (1.0 / su_gu64).to(torch.float32)

            gu_hat = torch.empty_like(w_gu_orig)
            tiers_l = tier_map[l_idx]
            verified_bitstream_l = False

            for t_name in sorted(set(tiers_l)):
                eids = [e for e, tr in enumerate(tiers_l) if tr == t_name]
                is_dl1 = t_name in DL1_SPECS
                for b0 in range(0, len(eids), max(1, int(expert_batch_gu))):
                    be = eids[b0 : b0 + max(1, int(expert_batch_gu))]
                    bs = len(be)
                    w_b32 = torch.stack([w_gu_orig[e].to(torch.float32) for e in be], dim=0)
                    h_b = torch.empty((bs, hidden, hidden), device=dev, dtype=torch.float64)
                    neffs_b = []
                    for bi, e in enumerate(be):
                        if sum_g2_gu[e] > 0.0:
                            he = h_gu_all[e].to(torch.float64)
                            h_b[bi] = 0.5 * (he + he.T)
                            neffs_b.append(neff_gu[e])
                        else:
                            h_b[bi] = torch.diag(h_diag_gu_l.to(torch.float64))
                            neffs_b.append(1.0)
                    h_sc = h_b * (su_gu64[:, None] * su_gu64[None, :]).unsqueeze(0)
                    h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).transpose(-2, -1)).transpose(-2, -1)
                    w_rot = full_row_rotate_torch(w_b32 * su_gu_inv32.view(1, 1, hidden))
                    if is_dl1:
                        q_b, s_b, packed_b = quantize_dl1_stream_ldlq_batch_torch(
                            w_rot, h_rot, t_name, kish_neffs=neffs_b, lookahead_steps=lookahead_steps, passes=2
                        )
                        if not verified_bitstream_l and l_idx in (0, n_layers - 1):
                            u_chk = unpack_dl1_stream_np(packed_b[0, :8].cpu().numpy(), t_name)
                            q_chk = q_b[0, :8].cpu().numpy()
                            assert (u_chk == q_chk).all(), f"bitstream mismatch at L{l_idx} {t_name}"
                            verified_bitstream_l = True
                        m0 = full_row_inv_rotate_torch(q_b.to(torch.float32))
                    else:
                        q_b, s_b = gptq_quantize_batch_torch(
                            w_rot, h_rot, t_name, kish_neffs=neffs_b, cd_iters=(2 if t_name == "t4" else 1)
                        )
                        m0 = full_row_inv_rotate_torch(q_b.to(torch.float32) + 0.5)
                    w_plain = m0 * s_b.to(torch.float32).unsqueeze(-1) * su_gu.to(torch.float32).view(1, 1, hidden)
                    for bi, e in enumerate(be):
                        gu_hat[e].copy_(w_plain[bi].to(torch.bfloat16))
                    del w_b32, h_b, h_sc, h_rot, w_rot, q_b, s_b, m0, w_plain

            del h_gu_all
            torch.cuda.empty_cache()

            # Stage 2: Exact post-quantization H_down collected through ALREADY-QUANTIZED `gu_hat`!
            h_dn_all = torch.zeros((n_experts, inter, inter), device=dev, dtype=torch.float32)
            sum_g2_dn = [0.0] * n_experts
            sum_g4_dn = [0.0] * n_experts

            def _hook_dn(ev: Dict[str, Any]) -> None:
                if ev["event"] != "expert":
                    return
                e = int(ev["expert_id"])
                we = ev["weights"].float()
                mid_q = ev["mid"].float()
                g2 = we * we
                sum_g2_dn[e] += float(g2.sum().item())
                sum_g4_dn[e] += float((g2 * g2).sum().item())
                mg = mid_q * we.unsqueeze(-1)
                h_dn_all[e].add_(mg.T @ mg)

            h_probe2 = h_calib.clone()
            model.forward_layer_all(
                l_idx,
                h_probe2,
                ple_all=pb_c,
                batch_size=batch_size,
                layer_override={"moe": {"gate_up": gu_hat}},
                stats_hook=_hook_dn,
            )
            del h_probe2

            neff_dn = [
                (sum_g2_dn[e] ** 2) / max(sum_g4_dn[e], 1e-30) if sum_g4_dn[e] > 0.0 else 0.0
                for e in range(n_experts)
            ]
            live_dn = [e for e in range(n_experts) if sum_g2_dn[e] > 0.0]
            med_dn_diag = (
                torch.stack(
                    [torch.clamp(torch.diagonal(h_dn_all[e]) / max(sum_g2_dn[e], 1e-12), min=1e-12) for e in live_dn],
                    dim=0,
                ).mean(dim=0)
                if live_dn
                else torch.ones((inter,), device=dev, dtype=torch.float32)
            )

            w_dn_orig = w_moe["down"]  # [E, H, I]
            su_dn_all = torch.empty((n_experts, inter), device=dev, dtype=torch.float16)
            for e in range(n_experts):
                hd_e = (
                    torch.clamp(torch.diagonal(h_dn_all[e]) / sum_g2_dn[e], min=1e-12)
                    if sum_g2_dn[e] > 0.0
                    else (
                        torch.clamp(hdiag_cache["h_diag_dn"][l_idx, e].to(dev), min=1e-12)
                        if (hdiag_cache is not None and "h_diag_dn" in hdiag_cache)
                        else med_dn_diag
                    )
                )
                su_dn_all[e] = compute_equilibration_su_torch(
                    w_dn_orig[e], hd_e, mode="heq", tensor_name=f"l{l_idx}.moe.dn.{e}"
                )

            dn_hat = torch.empty_like(w_dn_orig)
            for t_name in sorted(set(tiers_l)):
                eids = [e for e, tr in enumerate(tiers_l) if tr == t_name]
                is_dl1 = t_name in DL1_SPECS
                for b0 in range(0, len(eids), max(1, int(expert_batch_dn))):
                    be = eids[b0 : b0 + max(1, int(expert_batch_dn))]
                    bs = len(be)
                    w_b32 = torch.stack([w_dn_orig[e].to(torch.float32) for e in be], dim=0)
                    su_b = torch.stack([su_dn_all[e] for e in be], dim=0)
                    su_b64 = su_b.to(torch.float64)
                    su_inv_b32 = (1.0 / su_b64).to(torch.float32)
                    h_b = torch.empty((bs, inter, inter), device=dev, dtype=torch.float64)
                    neffs_b = []
                    for bi, e in enumerate(be):
                        if sum_g2_dn[e] > 0.0:
                            he = h_dn_all[e].to(torch.float64)
                            h_b[bi] = 0.5 * (he + he.T)
                            neffs_b.append(neff_dn[e])
                        else:
                            h_b[bi] = torch.diag(med_dn_diag.to(torch.float64))
                            neffs_b.append(1.0)
                    h_sc = h_b * (su_b64[:, :, None] * su_b64[:, None, :])
                    h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).transpose(-2, -1)).transpose(-2, -1)
                    w_rot = full_row_rotate_torch(w_b32 * su_inv_b32.unsqueeze(1))
                    if is_dl1:
                        q_b, s_b, _ = quantize_dl1_stream_ldlq_batch_torch(
                            w_rot, h_rot, t_name, kish_neffs=neffs_b, lookahead_steps=lookahead_steps, passes=2
                        )
                        m0 = full_row_inv_rotate_torch(q_b.to(torch.float32))
                    else:
                        q_b, s_b = gptq_quantize_batch_torch(
                            w_rot, h_rot, t_name, kish_neffs=neffs_b, cd_iters=(2 if t_name == "t4" else 1)
                        )
                        m0 = full_row_inv_rotate_torch(q_b.to(torch.float32) + 0.5)
                    m_b32 = m0 * s_b.to(torch.float32).unsqueeze(-1)
                    mtm_b64 = torch.bmm(m_b32.transpose(-2, -1), m_b32).to(torch.float64)
                    mtw_b64 = torch.bmm(m_b32.transpose(-2, -1), w_b32).to(torch.float64)
                    u_pol_b = torch.empty_like(su_b)
                    for bi in range(bs):
                        a_e = mtm_b64[bi] * h_b[bi]
                        b_e = (mtw_b64[bi] * h_b[bi]).sum(dim=1)
                        u_p, _, _ = _solve_quadratic_su_polish_torch(a_e, b_e, su_b[bi])
                        u_pol_b[bi] = u_p
                    h_dn_scale = torch.clamp(torch.diagonal(h_b, dim1=-2, dim2=-1).mean(dim=-1), min=1e-12)
                    h_dn_norm32 = (h_b / h_dn_scale[:, None, None]).to(torch.float32)
                    z_b = m0 * u_pol_b.to(torch.float32).unsqueeze(1)
                    zh_b = torch.bmm(z_b, h_dn_norm32)
                    num64 = (w_b32 * zh_b).sum(dim=-1).to(torch.float64)
                    den64 = torch.clamp((z_b * zh_b).sum(dim=-1).to(torch.float64), min=1e-18)
                    s_cur64 = s_b.to(torch.float64)
                    s_cand_b = torch.clamp((num64 / den64).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
                    sc64 = s_cand_b.to(torch.float64)
                    s_fin_b = torch.where(
                        sc64 * (sc64 * den64 - 2.0 * num64) < s_cur64 * (s_cur64 * den64 - 2.0 * num64),
                        s_cand_b,
                        s_b,
                    )
                    w_plain = z_b * s_fin_b.to(torch.float32).unsqueeze(-1)
                    for bi, e in enumerate(be):
                        dn_hat[e].copy_(w_plain[bi].to(torch.bfloat16))
                    del w_b32, su_b, su_b64, su_inv_b32, h_b, h_sc, h_rot, w_rot, q_b, s_b, m0, m_b32, u_pol_b, z_b, zh_b, w_plain

            del h_dn_all, su_dn_all
            save_layer_checkpoint_atomic(ckpt_path, {"gu_hat": gu_hat.cpu(), "dn_hat": dn_hat.cpu()})

        # Advance BOTH h_calib and h_sealed through layer l_idx using quantized MoE weights!
        ov_l = {"moe": {"gate_up": gu_hat, "down": dn_hat}}
        model.forward_layer_all(l_idx, h_calib, ple_all=pb_c, batch_size=batch_size, layer_override=ov_l)
        model.forward_layer_all(l_idx, h_sealed, ple_all=pb_s, batch_size=batch_size, layer_override=ov_l)
        _log(f"L{l_idx:02d}/{n_layers - 1} done ({time.monotonic() - t_l:.1f}s)")
        del gu_hat, dn_hat, ov_l
        gc.collect()
        torch.cuda.empty_cache()

    # Exact full-vocab sealed_256 KL vs cached BF16 teacher!
    teacher_path = teacher_dir / f"sealed_{n_sealed}_teacher.pt"
    if teacher_path.is_file():
        sealed_teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
    else:
        _log("no cached sealed teacher found; computing BF16 teacher logits once")
        h_t = model.embed_to_h(sealed_ids).to("cpu")
        for li in range(n_layers):
            pb = ple_sealed if cfg.ple_layer_idx == li else None
            model.forward_layer_all(li, h_t, ple_all=pb, batch_size=batch_size)
        x_t = model.final_x_all(h_t, batch_size=batch_size)
        sealed_teacher = _compute_teacher_top64_from_x_final(model, x_t, batch_size=logit_batch_size)
        del h_t, x_t

    x_fin = model.final_x_all(h_sealed, batch_size=batch_size)
    stats = _eval_kl_top1_detailed_against_teacher_cache(
        model, x_fin, sealed_teacher, input_ids=sealed_ids, batch_size=logit_batch_size
    )
    stats["config"] = config_name
    stats["elapsed_s"] = round(time.monotonic() - t0, 1)
    out_json = reports_dir / f"gate_c1b_seq_{config_name}.json"
    atomic_write_json(out_json, stats)
    _log(
        f"FINAL sealed_{n_sealed} [{config_name}]: KL={stats['kl']:.6f} | p95={stats['p95_kl']:.6f} | "
        f"top1={stats['top1']*100:.2f}% | ppl={stats.get('ppl', 0.0):.3f}"
    )
    return stats


def build_c1b_dry_run_plan(
    drive_dir: str = "/content/drive/MyDrive/ferro-qwen4-cook",
    work_dir: str = "/content/qwen4_hrnax",
) -> Dict[str, Any]:
    """Offline dry-run verification of Gate C1b Colab Pro G4 plan, budgets, and pass/fail bars."""
    dd = drive_dir.rstrip("/")
    src_dir = f"{work_dir.rstrip('/')}/src"
    # Synthetic Zipf sensitivity check of 16.70 GiB MCKP allocator
    n_l, n_e = 40, 256
    zipf = [[1.0 / ((e + 1) ** 1.15) for e in range(n_e)] for _ in range(n_l)]
    plan_hr = allocate_c1b_mckp_tiers(zipf, zipf, 2048, 512, S1_MOE_CAP_BYTES, ("t4", "t6", "t8"))
    plan_dl4 = allocate_c1b_mckp_tiers(zipf, zipf, 2048, 512, S1_MOE_CAP_BYTES, ("dl1_4b", "t6", "t8"))
    plan_mix = allocate_c1b_mckp_tiers(zipf, zipf, 2048, 512, S1_MOE_CAP_BYTES, ("dl1_2b", "dl1_3b", "dl1_4b", "t6", "t8"))
    return {
        "venue": "Colab Pro --gpu G4 (96 GB Blackwell, 176 GiB RAM, 236 GiB SSD)",
        "reuses_drive_caches": f"{dd}/{{corpus,ple_cache,teacher_cache,reports}}",
        "stages": [
            {
                "stage": "rtn-sweep",
                "est_minutes": "6-10",
                "peak_vram_gib": 72.0,
                "cmd": (
                    f"python3 -u -m tools.hrnax.c1b_qwen4_gate --stage rtn-sweep "
                    f"--model-dir {src_dir} --sealed-jsonl {dd}/corpus/sealed_256.jsonl "
                    f"--ple-cache-dir {dd}/ple_cache --drive-dir {dd}"
                ),
            },
            {
                "stage": "seq-ldlq",
                "configs": ["all-t4", "all-dl1-4b", "all-dl1-3b", "s1-dl1-mixed"],
                "est_minutes_per_config": "25-35",
                "peak_vram_gib": 76.0,
                "cmd_template": (
                    f"python3 -u -m tools.hrnax.c1b_qwen4_gate --stage seq-ldlq --config <CFG> "
                    f"--model-dir {src_dir} --calib-jsonl {dd}/corpus/calib_512.jsonl "
                    f"--sealed-jsonl {dd}/corpus/sealed_256.jsonl --ple-cache-dir {dd}/ple_cache --drive-dir {dd}"
                ),
            },
        ],
        "mckp_16_70_gib_check": {
            "hrnax_t4_t6_t8": {"gib": plan_hr["total_gib"], "avg_bpw": plan_hr["avg_bpw"], "counts": plan_hr["counts"]},
            "dl1_4b_t6_t8": {"gib": plan_dl4["total_gib"], "avg_bpw": plan_dl4["avg_bpw"], "counts": plan_dl4["counts"]},
            "dl1_2b_4b_t6_t8": {"gib": plan_mix["total_gib"], "avg_bpw": plan_mix["avg_bpw"], "counts": plan_mix["counts"]},
        },
        "strict_bars": {
            "C1b-1": "all-dl1-4b cuts sealed_256 KL by >= 25% vs all-t4 at exact same 15.00 GiB",
            "C1b-2": "all-dl1-3b within <= +15% KL of all-t4 at 25% less RAM (11.25 vs 15.00 GiB)",
            "C1b-3": "s1-dl1-mixed strictly beats S1-32G T4/T6/T8 at exact same 16.70 GiB cap",
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Gate C1b Qwen4-35B-A3B Direct-L1 Vector Trellis Runner")
    ap.add_argument("--stage", choices=("rtn-sweep", "seq-ldlq"), default="rtn-sweep")
    ap.add_argument("--config", choices=("all-t4", "all-dl1-4b", "all-dl1-3b", "s1-dl1-mixed"), default="all-dl1-4b")
    ap.add_argument("--model-dir", default="/content/qwen4_hrnax/src")
    ap.add_argument("--calib-jsonl", default="/content/drive/MyDrive/ferro-qwen4-cook/corpus/calib_512.jsonl")
    ap.add_argument("--sealed-jsonl", default="/content/drive/MyDrive/ferro-qwen4-cook/corpus/sealed_256.jsonl")
    ap.add_argument("--ple-cache-dir", default="/content/drive/MyDrive/ferro-qwen4-cook/ple_cache")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/ferro-qwen4-cook")
    ap.add_argument("--sealed-seqs", type=int, default=128)
    ap.add_argument("--lookahead", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        plan = build_c1b_dry_run_plan(drive_dir=args.drive_dir)
        print(json.dumps(plan, indent=2) if args.json else plan)
        return 0

    if args.stage == "rtn-sweep":
        run_c1b_rtn_sweep_gpu(
            model_dir=args.model_dir,
            sealed_jsonl=args.sealed_jsonl,
            ple_cache_dir=args.ple_cache_dir,
            drive_dir=args.drive_dir,
            sealed_seqs_eval=args.sealed_seqs,
        )
    else:
        run_c1b_seq_ldlq_gpu(
            config_name=args.config,
            model_dir=args.model_dir,
            calib_jsonl=args.calib_jsonl,
            sealed_jsonl=args.sealed_jsonl,
            ple_cache_dir=args.ple_cache_dir,
            drive_dir=args.drive_dir,
            lookahead_steps=args.lookahead,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
