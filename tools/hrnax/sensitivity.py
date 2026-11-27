"""Exact 24-layer `T8` sensitivity sweep & greedy Pareto frontier evaluator (`HR-NAX Q1`).

Loads both the native Inkling 2 teacher and a base `hrnax-v1` Candidate A pack (`all-T4` experts)
simultaneously in GPU VRAM (~33 GB on A100-80GB), runs ONE native reference pass (capturing exact
top-K/full logits and the 4 DFlash2 hidden taps), then measures:
  1. Baseline Cand A (0 promoted layers)
  2. All-experts-native floor (isolates `T8` attention/head + `F16` act floor!)
  3. Every individual layer `l in 0..L-1` promoted to native experts (exact upper bound of `T8`
     per layer, ranked by `ΔKL` and `ΔKL / GiB`, plus `DFlash2` tap MSE drop!)
  4. Reference subsets: `L20..23` (Cand B) and greedy cumulative top-`k` layers (`k = 1..max_k`)
     giving the exact size-vs-KL-vs-bytes/tok Pareto curve BEFORE quantizing a single pack!
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .calibrate import FastInkling2GPU, load_config
from .pack_writer import GIB, compute_resident_budget

# DFlash2 0-indexed visit tap positions corresponding to 1-based taps `5, 23, 41, 48` on Inkling 2 Mini.
DEFAULT_DFLASH_TAP_VISITS = (4, 22, 40, 47)


def _eval_against_cached_ref_torch(
    pack_runner: FastInkling2GPU,
    pack_unembed: Dict[str, Any],
    src_runner: FastInkling2GPU,
    ref_batches: List[Dict[str, Any]],
    override_layers: Set[int],
    tap_visits: Sequence[int],
    chunk_experts: int = 32,
    kl_chunk_tokens: int = 256,
    override_down_layers: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Evaluate `pack_runner` with full (`override_layers`) or `down_proj`-only native expert overrides."""
    import numpy as np
    import torch

    kl_vals: List[float] = []
    top1_hits = 0
    total_pos = 0
    err2_sum = 0.0
    ref2_sum = 0.0
    tap_err2: Dict[int, float] = {v: 0.0 for v in tap_visits}
    tap_ref2: Dict[int, float] = {v: 0.0 for v in tap_visits}

    dn_set = override_layers if override_down_layers is None else (override_layers | override_down_layers)
    override = (src_runner, override_layers, dn_set) if (override_layers or dn_set) else None

    for rb in ref_batches:
        q_h_list, q_taps = pack_runner.forward_logits_batch(
            rb["seqs"],
            chunk_experts=chunk_experts,
            compute_logits=False,
            return_unembed_hidden=True,
            return_torch_hidden=True,
            tap_visits=tap_visits,
            return_taps=True,
            native_expert_override=override,
        )
        for v in tap_visits:
            for qt, rt in zip(q_taps[v], rb["taps"][v]):
                rt_dev = rt.to(qt.device, dtype=torch.float32)
                d = (qt - rt_dev).to(torch.float64)
                tap_err2[v] += float((d * d).sum().item())
                r64 = rt_dev.to(torch.float64)
                tap_ref2[v] += float((r64 * r64).sum().item())

        q_h_all = torch.cat(q_h_list, dim=0)
        ref_top_ids = rb["top_ids"]
        ref_top_lp = rb["top_lp"]
        ref_top1 = rb["top1"]
        ref_l_norm2 = rb["logit_norm2"]
        ref_h_all = rb["h_final"]

        t_tot = int(q_h_all.shape[0])
        # Final hidden rel_mse (fast proxy for logit geometry drift).
        dh = (q_h_all - ref_h_all.to(q_h_all.device, dtype=torch.float32)).to(torch.float64)
        rh = ref_h_all.to(q_h_all.device, dtype=torch.float64)
        err2_sum += float((dh * dh).sum().item())
        ref2_sum += float((rh * rh).sum().item())

        for t0 in range(0, t_tot, kl_chunk_tokens):
            t1 = min(t0 + kl_chunk_tokens, t_tot)
            l_q = pack_runner.project_unembed_logits_torch(q_h_all[t0:t1], pack_unembed)
            l_q64 = l_q.to(torch.float64)
            log_q = torch.log_softmax(l_q64, dim=-1)

            ids_c = ref_top_ids[t0:t1].to(l_q.device, dtype=torch.long)
            lp_c = ref_top_lp[t0:t1].to(l_q.device, dtype=torch.float64)
            p_c = torch.exp(lp_c)
            lq_sel = torch.gather(log_q, 1, ids_c)

            # Top-K KL + tail-mass KL (exact lower-bound KL matching H2 top-64 eval).
            p_tail = torch.clamp(1.0 - p_c.sum(dim=-1), min=0.0, max=1.0)
            q_top_mass = torch.clamp(torch.exp(lq_sel).sum(dim=-1), min=0.0, max=1.0 - 1e-12)
            q_tail = torch.clamp(1.0 - q_top_mass, min=1e-12)
            kl_top = (p_c * (lp_c - lq_sel)).sum(dim=-1)
            kl_tail = torch.where(
                p_tail > 1e-12,
                p_tail * (torch.log(torch.clamp(p_tail, min=1e-12)) - torch.log(q_tail)),
                torch.zeros_like(p_tail),
            )
            kl_tok = torch.clamp(kl_top + kl_tail, min=0.0)
            kl_vals.extend(float(v) for v in kl_tok.cpu().tolist())

            top1_hits += int((l_q.argmax(dim=-1) == ref_top1[t0:t1].to(l_q.device)).sum().item())
            total_pos += t1 - t0
            _ = ref_l_norm2

    arr_kl = np.asarray(kl_vals, dtype=np.float64)
    tap_mse = {
        str(v): float(tap_err2[v] / max(tap_ref2[v], 1e-30))
        for v in tap_visits
    }
    return {
        "mean_kl_nats": float(np.mean(arr_kl)) if arr_kl.size else 0.0,
        "p95_kl_nats": float(np.percentile(arr_kl, 95)) if arr_kl.size else 0.0,
        "max_kl_nats": float(np.max(arr_kl)) if arr_kl.size else 0.0,
        "top1_agreement_pct": 100.0 * float(top1_hits) / float(max(total_pos, 1)),
        "h_final_rel_rms": math.sqrt(err2_sum / max(ref2_sum, 1e-30)),
        "tap_rel_mse": tap_mse,
        "total_positions": total_pos,
    }


def run_layer_sensitivity(
    src_dir: str,
    pack_dir: str,
    sequences: Sequence[Sequence[int]],
    max_greedy_k: int = 6,
    top_k_logits: int = 64,
    batch_seqs: int = 32,
    chunk_experts: int = 32,
    kl_chunk_tokens: int = 256,
    tap_visits: Optional[Sequence[int]] = None,
    include_down_only: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run exact 24-layer single-layer sensitivity sweep + cumulative Pareto curve on GPU/CPU."""
    import torch

    dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    cfg = load_config(src_dir)
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    lc = tc["loop_config"]
    core_start, core_end = int(lc["core_start"]), int(lc["core_end"])
    num_passes = int(lc["num_passes"])
    total_visits = core_start + (core_end - core_start) * num_passes + (n_layers - core_end)

    if tap_visits is None:
        taps = [v for v in DEFAULT_DFLASH_TAP_VISITS if v < total_visits]
        if not taps:
            taps = [total_visits - 1]
    else:
        taps = [int(v) for v in tap_visits if 0 <= int(v) < total_visits]

    dev_t = torch.device(dev_str)
    both_resident = (
        True
        if dev_t.type != "cuda"
        else (torch.cuda.get_device_properties(dev_t).total_memory / float(1 << 30)) >= 50.0
    )

    t_start = time.monotonic()
    with FastInkling2GPU(
        src_dir, act_f16=False, torch_device=dev_str, resident_experts=both_resident
    ) as src_runner, FastInkling2GPU(
        pack_dir, act_f16=True, torch_device=dev_str, resident_experts=both_resident
    ) as pack_runner:
        src_unembed = src_runner.prepare_unembed()
        pack_unembed = pack_runner.prepare_unembed()

        # Step 1: One native teacher pass caching top-K logprobs + DFlash2 hidden taps on CPU RAM.
        t_ref0 = time.monotonic()
        ref_batches: List[Dict[str, Any]] = []
        for b0 in range(0, len(sequences), batch_seqs):
            batch = list(sequences[b0 : b0 + batch_seqs])
            ref_h_list, ref_taps = src_runner.forward_logits_batch(
                batch,
                chunk_experts=chunk_experts,
                compute_logits=False,
                return_unembed_hidden=True,
                return_torch_hidden=True,
                tap_visits=taps,
                return_taps=True,
            )
            ref_h_all = torch.cat(ref_h_list, dim=0)
            top_ids_chunks, top_lp_chunks, top1_chunks = [], [], []
            for t0 in range(0, int(ref_h_all.shape[0]), kl_chunk_tokens):
                t1 = min(t0 + kl_chunk_tokens, int(ref_h_all.shape[0]))
                l_ref = src_runner.project_unembed_logits_torch(ref_h_all[t0:t1], src_unembed)
                log_p = torch.log_softmax(l_ref.to(torch.float64), dim=-1)
                k_eff = min(int(top_k_logits), int(log_p.shape[-1]))
                tlp, tids = torch.topk(log_p, k=k_eff, dim=-1, largest=True, sorted=True)
                top_ids_chunks.append(tids.to(torch.int32).cpu())
                top_lp_chunks.append(tlp.to(torch.float32).cpu())
                top1_chunks.append(l_ref.argmax(dim=-1).to(torch.int32).cpu())
            ref_batches.append(
                {
                    "seqs": batch,
                    "h_final": ref_h_all.to(torch.float16).cpu(),
                    "taps": {v: [x.to(torch.float16).cpu() for x in ref_taps[v]] for v in taps},
                    "top_ids": torch.cat(top_ids_chunks, dim=0),
                    "top_lp": torch.cat(top_lp_chunks, dim=0),
                    "top1": torch.cat(top1_chunks, dim=0),
                    "logit_norm2": 0.0,
                }
            )
        print(
            f"[sensitivity] cached native teacher ({len(sequences)} seqs, taps={taps}) "
            f"in {time.monotonic() - t_ref0:.1f}s",
            flush=True,
        )

        def _budget_gib(t8_ls: Sequence[int], t8_dn: Sequence[int] = ()) -> float:
            return (
                compute_resident_budget(cfg, t8_expert_layers=t8_ls, t8_down_expert_layers=t8_dn)["total_bytes"]
                / float(GIB)
            )

        # Step 2: Baseline Cand A (0 promoted) + All-24 native experts floor.
        base_m = _eval_against_cached_ref_torch(
            pack_runner, pack_unembed, src_runner, ref_batches, set(), taps, chunk_experts, kl_chunk_tokens
        )
        base_gib = _budget_gib([])
        print(
            f"[sensitivity] BASE (0 T8, {base_gib:.3f} GiB): kl={base_m['mean_kl_nats']:.6f} "
            f"p95={base_m['p95_kl_nats']:.6f} top1={base_m['top1_agreement_pct']:.2f}% "
            f"h_rms={base_m['h_final_rel_rms']:.4f}",
            flush=True,
        )

        floor_m = _eval_against_cached_ref_torch(
            pack_runner,
            pack_unembed,
            src_runner,
            ref_batches,
            set(range(n_layers)),
            taps,
            chunk_experts,
            kl_chunk_tokens,
        )
        print(
            f"[sensitivity] FLOOR (all {n_layers} experts native): kl={floor_m['mean_kl_nats']:.6f} "
            f"p95={floor_m['p95_kl_nats']:.6f} top1={floor_m['top1_agreement_pct']:.2f}% "
            f"h_rms={floor_m['h_final_rel_rms']:.4f}",
            flush=True,
        )

        # Step 3: All N single-layer leave-one-in promotions.
        single_layer: List[Dict[str, Any]] = []
        delta_gib_1 = _budget_gib([0]) - base_gib
        for l in range(n_layers):
            t_l0 = time.monotonic()
            m = _eval_against_cached_ref_torch(
                pack_runner, pack_unembed, src_runner, ref_batches, {l}, taps, chunk_experts, kl_chunk_tokens
            )
            dkl = base_m["mean_kl_nats"] - m["mean_kl_nats"]
            visits = num_passes if (core_start <= l < core_end) else 1
            entry = {
                "layer": l,
                "visits": visits,
                "source_format": src_runner.layer_formats[l],
                "delta_kl_nats": dkl,
                "delta_kl_pct": 100.0 * dkl / max(base_m["mean_kl_nats"], 1e-12),
                "delta_kl_per_gib": dkl / max(delta_gib_1, 1e-9),
                **m,
            }
            single_layer.append(entry)
            print(
                f"[sensitivity] L{l:02d} (v={visits}, {src_runner.layer_formats[l]:<5}): "
                f"kl={m['mean_kl_nats']:.6f} (Δ={dkl:+.6f}, {entry['delta_kl_pct']:+.2f}%) "
                f"p95={m['p95_kl_nats']:.6f} top1={m['top1_agreement_pct']:.2f}% ({time.monotonic() - t_l0:.1f}s)",
                flush=True,
            )

        ranked = sorted(single_layer, key=lambda r: r["delta_kl_nats"], reverse=True)
        ranked_layers = [int(r["layer"]) for r in ranked]

        # Step 4: Cumulative ranked Pareto curve (k = 1..max_greedy_k, plus full looped core & Cand B).
        pareto: List[Dict[str, Any]] = [
            {
                "label": "base_0",
                "t8_layers": [],
                "resident_gib": base_gib,
                "delta_gib": 0.0,
                **base_m,
            }
        ]
        k_cap = min(max(int(max_greedy_k), 0), n_layers)
        eval_subsets: List[Tuple[str, List[int]]] = [
            (f"top_{k}", sorted(ranked_layers[:k])) for k in range(1, k_cap + 1)
        ]
        if n_layers >= 4:
            cand_b = list(range(n_layers - 4, n_layers))
            if cand_b not in [ls for _, ls in eval_subsets]:
                eval_subsets.append(("candB_tail4", cand_b))
        loop_core = list(range(core_start, core_end))
        if loop_core and loop_core not in [ls for _, ls in eval_subsets]:
            eval_subsets.append((f"loop_core_{len(loop_core)}", loop_core))

        for label, subset in eval_subsets:
            t_s0 = time.monotonic()
            m = _eval_against_cached_ref_torch(
                pack_runner, pack_unembed, src_runner, ref_batches, set(subset), taps, chunk_experts, kl_chunk_tokens
            )
            gib = _budget_gib(subset)
            dkl = base_m["mean_kl_nats"] - m["mean_kl_nats"]
            row = {
                "label": label,
                "t8_layers": subset,
                "resident_gib": gib,
                "delta_gib": gib - base_gib,
                "delta_kl_nats": dkl,
                "delta_kl_pct": 100.0 * dkl / max(base_m["mean_kl_nats"], 1e-12),
                **m,
            }
            pareto.append(row)
            print(
                f"[sensitivity] {label:<14} layers={subset} ({gib:.3f} GiB, +{gib - base_gib:.2f}): "
                f"kl={m['mean_kl_nats']:.6f} ({row['delta_kl_pct']:+.2f}%) "
                f"p95={m['p95_kl_nats']:.6f} top1={m['top1_agreement_pct']:.2f}% ({time.monotonic() - t_s0:.1f}s)",
                flush=True,
            )

        # Step 5: Optional selective `down_proj`-only T8 sensitivity sweep (1/3 the bytes of full T8).
        single_layer_down: List[Dict[str, Any]] = []
        ranked_down_layers: List[int] = []
        pareto_down: List[Dict[str, Any]] = []
        if include_down_only:
            delta_gib_dn1 = _budget_gib([], [0]) - base_gib
            for l in range(n_layers):
                t_l0 = time.monotonic()
                m = _eval_against_cached_ref_torch(
                    pack_runner,
                    pack_unembed,
                    src_runner,
                    ref_batches,
                    set(),
                    taps,
                    chunk_experts,
                    kl_chunk_tokens,
                    override_down_layers={l},
                )
                dkl = base_m["mean_kl_nats"] - m["mean_kl_nats"]
                visits = num_passes if (core_start <= l < core_end) else 1
                entry = {
                    "layer": l,
                    "visits": visits,
                    "source_format": src_runner.layer_formats[l],
                    "delta_kl_nats": dkl,
                    "delta_kl_pct": 100.0 * dkl / max(base_m["mean_kl_nats"], 1e-12),
                    "delta_kl_per_gib": dkl / max(delta_gib_dn1, 1e-9),
                    **m,
                }
                single_layer_down.append(entry)
                print(
                    f"[sensitivity:down] L{l:02d} (v={visits}): "
                    f"kl={m['mean_kl_nats']:.6f} (Δ={dkl:+.6f}, {entry['delta_kl_pct']:+.2f}%, "
                    f"ΔKL/GiB={entry['delta_kl_per_gib']:.4f}) "
                    f"p95={m['p95_kl_nats']:.6f} ({time.monotonic() - t_l0:.1f}s)",
                    flush=True,
                )

            ranked_down = sorted(single_layer_down, key=lambda r: r["delta_kl_nats"], reverse=True)
            ranked_down_layers = [int(r["layer"]) for r in ranked_down]

            dn_subsets: List[Tuple[str, List[int]]] = []
            for k in (4, 8, 12):
                if k <= n_layers:
                    dn_subsets.append((f"down_top_{k}", sorted(ranked_down_layers[:k])))
            if n_layers >= 4:
                dn_tail = list(range(n_layers - 4, n_layers))
                if dn_tail not in [ls for _, ls in dn_subsets]:
                    dn_subsets.append(("down_tail4", dn_tail))
            if loop_core and loop_core not in [ls for _, ls in dn_subsets]:
                dn_subsets.append((f"down_loop_{len(loop_core)}", loop_core))
            all_dn = list(range(n_layers))
            if all_dn not in [ls for _, ls in dn_subsets]:
                dn_subsets.append((f"down_all_{n_layers}", all_dn))

            for label, subset in dn_subsets:
                t_s0 = time.monotonic()
                m = _eval_against_cached_ref_torch(
                    pack_runner,
                    pack_unembed,
                    src_runner,
                    ref_batches,
                    set(),
                    taps,
                    chunk_experts,
                    kl_chunk_tokens,
                    override_down_layers=set(subset),
                )
                gib = _budget_gib([], subset)
                dkl = base_m["mean_kl_nats"] - m["mean_kl_nats"]
                row = {
                    "label": label,
                    "t8_down_layers": subset,
                    "resident_gib": gib,
                    "delta_gib": gib - base_gib,
                    "delta_kl_nats": dkl,
                    "delta_kl_pct": 100.0 * dkl / max(base_m["mean_kl_nats"], 1e-12),
                    "delta_kl_per_gib": dkl / max(gib - base_gib, 1e-9),
                    **m,
                }
                pareto_down.append(row)
                print(
                    f"[sensitivity:down] {label:<14} layers={subset} ({gib:.3f} GiB, +{gib - base_gib:.2f}): "
                    f"kl={m['mean_kl_nats']:.6f} ({row['delta_kl_pct']:+.2f}%) "
                    f"p95={m['p95_kl_nats']:.6f} top1={m['top1_agreement_pct']:.2f}% ({time.monotonic() - t_s0:.1f}s)",
                    flush=True,
                )

    return {
        "src_dir": src_dir,
        "pack_dir": pack_dir,
        "num_sequences": len(sequences),
        "tap_visits": taps,
        "elapsed_sec": time.monotonic() - t_start,
        "baseline": {"resident_gib": base_gib, **base_m},
        "all_experts_native_floor": floor_m,
        "single_layer": single_layer,
        "ranked_layers": ranked_layers,
        "pareto": pareto,
        "single_layer_down": single_layer_down,
        "ranked_down_layers": ranked_down_layers,
        "pareto_down": pareto_down,
    }
