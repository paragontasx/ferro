#!/usr/bin/env python3
"""Unified `FQP v1.0.0` Qwen4-35B-A3B cook driver (`FQP-Quality` & `FQP-Speed`).

Orchestrates all 6 protocol stages with crash-resumable `<work>/stage_<name>.done` markers:
  1. `phase0_ple`:       Verify `fqp-corpus-v1` manifest, gather PLE `[calib, val, sealed]`, write `ple_splits.json`
  2. `stage1_teacher`:   Stream BF16 text core (`1` layer/GPU), cache `calib/val/sealed` teachers + `Gate S1` check
  3. `stage2_rms_calib`: Live `T8`/`T6` `rel_rms` calibration on representative layers + `Gate S2` trunk lock
  4. `stage3_ptq`:       2-stage sequential PTQ (`H_gu -> post-quant clamped H_down`) with calibrated MSEs
  5. `stage4_step3a_g2`: Masked Step 3A polish (early-stopped strictly on `val_64`) + `Gate G2` + Clean Blind eval
  6. `stage5_receipt`:   Assemble strict-JSON `protocol_receipt.json` + verify `SHA256SUMS.txt`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import FQP_CORPUS_SPEC, FQP_VERSION
from .corpus import _atomic_write_text, _file_sha256, _read_jsonl
from .gate_s1_audit import evaluate_gate_s1_from_nlls
from .gate_s2_decomp import TrunkDecompInput, calibrate_tier_mse_from_rms, decide_gate_s2_trunk
from .receipt import build_protocol_receipt, write_protocol_receipt
from .spec import ProtocolProvenance, builtin_model_spec_path, load_model_spec

DEFAULT_QWEN4_REPO = "Qwen/Qwen4-35B-A3B"


def build_qwen4_cook_config(
    *,
    profile: str = "quality",
    moe_cap_gib: Optional[float] = None,
    t4_codec: Optional[str] = None,
) -> Dict[str, Any]:
    """Return canonical FQP cook configuration for `Qwen4-35B-A3B` (`quality` or `speed`)."""
    if profile not in ("quality", "speed"):
        raise ValueError(f"Unsupported cook_qwen4 profile {profile!r}; expected 'quality' or 'speed'")
    ms = load_model_spec(builtin_model_spec_path("qwen4"))
    prov = ProtocolProvenance(
        name="fqp",
        version=FQP_VERSION,
        profile=profile,
        corpus_spec=FQP_CORPUS_SPEC,
        model_spec=ms.model_spec_id,
    ).to_dict()
    if profile == "quality":
        return {
            "profile": "quality",
            "sku": "q1-128g",
            "base_codec": "t6",
            "t4_codec": str(t4_codec or "t4"),
            "deltanet_tier": "bf16",
            "qsa_tier": "bf16",
            "shared_expert_tier": "bf16",
            "int8_embed": False,
            "head_tier": "t8",
            "early_floor_layers": (0, 1),
            "tail_floor_layers": 2,
            "asymmetric_gu_dn": True,
            "moe_cap_gib": float(ms.default_moe_budget_gib_quality if moe_cap_gib is None else moe_cap_gib),
            "protocol_provenance": prov,
        }
    return {
        "profile": "speed",
        "sku": "q1-dl1",
        "base_codec": str(t4_codec or "dl1_4.5b"),
        "t4_codec": str(t4_codec or "dl1_4.5b"),
        "deltanet_tier": "bf16",
        "qsa_tier": "bf16",
        "shared_expert_tier": "bf16",
        "int8_embed": False,
        "head_tier": "t8",
        "early_floor_layers": (0, 1),
        "tail_floor_layers": 2,
        "asymmetric_gu_dn": True,
        "moe_cap_gib": float(ms.default_moe_budget_gib_speed if moe_cap_gib is None else moe_cap_gib),
        "protocol_provenance": prov,
    }


def verify_corpus_manifest_for_cook(
    corpus_dir: Path | str,
    *,
    allow_zero_on_policy: bool = False,
) -> Dict[str, Any]:
    """Validate `fqp-corpus-v1` manifest & return resolved split paths."""
    cdir = Path(corpus_dir)
    man_path = cdir / "dataset_manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing dataset_manifest.json in {cdir}")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if not bool(man.get("disjoint_verified", False)):
        raise ValueError("dataset_manifest.json has disjoint_verified=false")
    if int(man.get("eos_token_hits", -1)) != 0:
        raise ValueError(f"dataset_manifest.json has eos_token_hits={man.get('eos_token_hits')} (expected 0)")
    if not allow_zero_on_policy:
        op_frac = float((man.get("calib") or {}).get("on_policy_frac", 0.0))
        if op_frac + 1e-12 < 0.20:
            raise ValueError(
                f"calib on_policy_frac={op_frac:.4f} < 0.20 (run `python3 -m tools.fqp on-policy` or pass --allow-zero-on-policy)"
            )

    def _resolve(key: str, default_name: str) -> Path:
        raw = man.get(key)
        if raw:
            p = Path(str(raw))
            if p.is_file():
                return p
        p2 = cdir / default_name
        if not p2.is_file():
            raise FileNotFoundError(f"Missing split {default_name} in {cdir}")
        return p2

    return {
        "manifest": man,
        "calib_jsonl": _resolve("calib_path", "calib_1024.jsonl"),
        "val_jsonl": _resolve("val_path", "val_64.jsonl"),
        "sealed_jsonl": _resolve("sealed_path", "sealed_256.jsonl"),
    }


def write_ple_splits_manifest(
    ple_cache_dir: Path | str,
    *,
    seq_len: int,
    split_paths: Sequence[Tuple[str, Path]],
) -> Path:
    """Write `ple_splits.json` recording exact sequence offsets, counts, and JSONL SHA-256s."""
    splits: List[Dict[str, Any]] = []
    offset = 0
    for name, p in split_paths:
        rows = _read_jsonl(Path(p))
        cnt = len(rows)
        splits.append(
            {
                "name": str(name),
                "offset": offset,
                "count": cnt,
                "sha256": _file_sha256(Path(p)),
            }
        )
        offset += cnt
    out_path = Path(ple_cache_dir) / "ple_splits.json"
    _atomic_write_text(
        out_path,
        json.dumps({"seq_len": int(seq_len), "total_seqs": offset, "splits": splits}, indent=2, allow_nan=False) + "\n",
    )
    return out_path


def _stage_done_path(work: Path, name: str) -> Path:
    return work / f"stage_{name}.done"


def _log(msg: str) -> None:
    print(f"[fqp_cook_qwen4] {msg}", flush=True)


def stage_phase0_ple(
    *,
    corpus_info: Dict[str, Any],
    work: Path,
    source_dir: Optional[Path],
    hf_repo: str,
) -> Path:
    """Gather lossless PLE `[calib, val, sealed]` and write `ple_splits.json`."""
    from tools.hrnax.qwen4_ple_gather import gather_ple_corpus_from_source, load_token_sequences_jsonl
    from tools.hrnax.qwen4_source import select_ple_only_cleanup_shards, select_ple_shards

    ple_dir = work / "ple_cache"
    ple_dir.mkdir(parents=True, exist_ok=True)
    calib_p = corpus_info["calib_jsonl"]
    val_p = corpus_info["val_jsonl"]
    sealed_p = corpus_info["sealed_jsonl"]
    seq_len = int(corpus_info["manifest"].get("seq_len", 512))

    idx_obj: Optional[Dict[str, Any]] = None
    if source_dir is not None and source_dir.is_dir():
        ple_src = source_dir
    else:
        from huggingface_hub import snapshot_download

        # Download into `hf_full_src` and clean up PLE-only shards afterward so shared text-core
        # shards (e.g. shards 11 & 33) are reused directly by Stage 1/3 without re-downloading.
        ple_src = work / "hf_full_src"
        _log(f"downloading index + PLE shards from {hf_repo} (token=False)")
        snapshot_download(
            repo_id=hf_repo,
            local_dir=str(ple_src),
            allow_patterns=[
                "config.json",
                "model.safetensors.index.json",
                "tokenizer*",
                "vocab*",
                "merges*",
                "chat_template.jinja",
            ],
            token=False,
        )
        idx_path = ple_src / "model.safetensors.index.json"
        if idx_path.is_file():
            idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
            ple_shards = select_ple_shards(idx_obj)
            if ple_shards:
                snapshot_download(
                    repo_id=hf_repo,
                    local_dir=str(ple_src),
                    allow_patterns=ple_shards,
                    token=False,
                )

    seqs = (
        load_token_sequences_jsonl(calib_p)
        + load_token_sequences_jsonl(val_p)
        + load_token_sequences_jsonl(sealed_p)
    )
    gather_ple_corpus_from_source(ple_src, seqs, ple_dir)
    write_ple_splits_manifest(
        ple_dir,
        seq_len=seq_len,
        split_paths=[("calib", calib_p), ("val", val_p), ("sealed", sealed_p)],
    )
    if source_dir is None and idx_obj is not None:
        for fn in select_ple_only_cleanup_shards(idx_obj, include_vision=False):
            pth = ple_src / fn
            if pth.exists():
                pth.unlink()
    _atomic_write_text(_stage_done_path(work, "phase0_ple"), "ok\n")
    return ple_dir


def stage_teacher_scan(
    *,
    corpus_info: Dict[str, Any],
    work: Path,
    source_dir: Path,
    batch_size: int = 8,
    logit_batch_size: int = 4,
    device: str = "cuda",
) -> None:
    """Stream BF16 text core (`1` layer/GPU) to cache `calib/val/sealed` teachers + `Gate S1` check."""
    import torch
    from collections import Counter
    from tools.hrnax.qwen4_decomp import (
        _atomic_torch_save,
        _compute_teacher_top64_from_x_final,
        _eval_kl_top1_detailed_against_teacher_cache,
        summarize_zipf_curve,
    )
    from tools.hrnax.qwen4_ptq import _load_jsonl_ids_and_mask, _load_ple_splits_for_corpora
    from tools.hrnax.qwen4_source import NEXT_ATTN_HC_MIXED_LAYERS, Qwen4TextModel, StreamingQwen4Source

    calib_seqs, _, _ = _load_jsonl_ids_and_mask(corpus_info["calib_jsonl"])
    val_seqs, _, _ = _load_jsonl_ids_and_mask(corpus_info["val_jsonl"])
    sealed_seqs, _, sealed_records = _load_jsonl_ids_and_mask(corpus_info["sealed_jsonl"])
    n_calib, n_val, n_sealed = len(calib_seqs), len(val_seqs), len(sealed_seqs)
    seq_len = len(calib_seqs[0])

    calib_ids = torch.tensor(calib_seqs, dtype=torch.long)
    val_ids = torch.tensor(val_seqs, dtype=torch.long)
    sealed_ids = torch.tensor(sealed_seqs, dtype=torch.long)

    ple_splits = _load_ple_splits_for_corpora(
        work / "ple_cache",
        {"calib": n_calib, "val": n_val, "sealed": n_sealed},
        seq_len,
        prefer_bf16=True,
    )
    ple_calib, ple_val, ple_sealed = ple_splits["calib"], ple_splits["val"], ple_splits["sealed"]

    dev = torch.device(device)
    src = StreamingQwen4Source(source_dir)
    model = Qwen4TextModel.from_source_streaming_shell(src, device=dev, dtype=torch.bfloat16)
    cfg = model.config
    n_layers, n_exp, inter, hidden = cfg.num_hidden_layers, cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size

    def _embed_chunked(ids: Any, chunk: int = 128) -> Any:
        n_s, t_l = int(ids.shape[0]), int(ids.shape[1])
        out = torch.empty((n_s, t_l, cfg.hc_width), device="cpu", dtype=torch.bfloat16)
        for i0 in range(0, n_s, chunk):
            i1 = min(i0 + chunk, n_s)
            out[i0:i1].copy_(model.embed_to_h(ids[i0:i1]).to("cpu"))
        return out

    h_calib = _embed_chunked(calib_ids)
    h_val = _embed_chunked(val_ids)
    h_sealed = _embed_chunked(sealed_ids)
    tap_set = {l for l in NEXT_ATTN_HC_MIXED_LAYERS if 0 <= l < n_layers}
    taps: Dict[int, Any] = {}

    hit_counts: List[List[int]] = []
    sum_g2: List[List[float]] = []
    sum_g4: List[List[float]] = []
    sens_gu: List[List[float]] = []
    sens_dn: List[List[float]] = []
    h_diag_gu = torch.zeros((n_layers, hidden), dtype=torch.float32)
    h_diag_dn = torch.zeros((n_layers, n_exp, inter), dtype=torch.float32)
    tok_counter: Counter = Counter()
    for s in calib_seqs:
        tok_counter.update(s)

    eff_bs = max(int(batch_size), 32) if dev.type == "cuda" else int(batch_size)
    for l_idx in range(n_layers):
        ld = Qwen4TextModel.load_layer_from_source(src, l_idx, device=dev, dtype=torch.bfloat16)
        model.layers[l_idx] = ld
        hit_py = [0] * n_exp
        g2s = torch.zeros(n_exp, dtype=torch.float64, device=dev)
        g4s = torch.zeros(n_exp, dtype=torch.float64, device=dev)
        sgu = torch.zeros(n_exp, dtype=torch.float64, device=dev)
        sdn = torch.zeros(n_exp, dtype=torch.float64, device=dev)
        hdn = torch.zeros((n_exp, inter), dtype=torch.float64, device=dev)
        hdn_cnt = torch.zeros(n_exp, dtype=torch.float64, device=dev)
        hgu = torch.zeros(hidden, dtype=torch.float64, device=dev)
        hgu_cnt = [0]

        def _hook(ev: Dict[str, Any]) -> None:
            if ev["event"] == "moe_pre":
                xf = ev["x_flat"].float()
                hgu.add_(xf.pow(2).sum(dim=0).to(torch.float64))
                hgu_cnt[0] += int(xf.shape[0])
                return
            e = int(ev["expert_id"])
            g = ev["gate"].float()
            u = ev["up"].float()
            mid = ev["mid"].float()
            rw = ev["weights"].float()
            g2 = rw * rw
            hit_py[e] += int(rw.shape[0])
            g2_sum = g2.sum().to(torch.float64)
            g2s[e].add_(g2_sum)
            g4s[e].add_((g2 * g2).sum().to(torch.float64))
            sig = torch.sigmoid(g)
            silu = g * sig
            in_b = (silu * u).abs() <= 65504.0
            df_dg = torch.where(in_b, u * sig * (1.0 + g * (1.0 - sig)), torch.zeros_like(g))
            df_du = torch.where(in_b, silu, torch.zeros_like(g))
            sgu[e].add_((g2 * (df_dg.pow(2) + df_du.pow(2)).sum(dim=-1)).sum().to(torch.float64))
            sdn[e].add_((g2 * mid.pow(2).sum(dim=-1)).sum().to(torch.float64))
            hdn[e].add_((mid.pow(2) * g2.unsqueeze(-1)).sum(dim=0).to(torch.float64))
            hdn_cnt[e].add_(g2_sum)

        pb_c = ple_calib if cfg.ple_layer_idx == l_idx else None
        pb_v = ple_val if cfg.ple_layer_idx == l_idx else None
        pb_s = ple_sealed if cfg.ple_layer_idx == l_idx else None
        _, tap_l = model.forward_layer_all(
            l_idx, h_calib, ple_all=pb_c, batch_size=eff_bs, stats_hook=_hook, capture_x_attn=(l_idx in tap_set)
        )
        if tap_l is not None:
            taps[l_idx] = tap_l
        model.forward_layer_all(l_idx, h_val, ple_all=pb_v, batch_size=eff_bs)
        model.forward_layer_all(l_idx, h_sealed, ple_all=pb_s, batch_size=eff_bs)

        hit_counts.append(hit_py)
        sum_g2.append(g2s.cpu().tolist())
        sum_g4.append(g4s.cpu().tolist())
        sens_gu.append(sgu.cpu().tolist())
        sens_dn.append(sdn.cpu().tolist())
        h_diag_gu[l_idx] = (hgu / max(1, hgu_cnt[0])).to(torch.float32).cpu()
        dn_avg = (hdn / torch.clamp(hdn_cnt.unsqueeze(-1), min=1e-12)).to(torch.float32).cpu()
        live = (hdn_cnt > 0).cpu()
        med = dn_avg[live].mean(dim=0) if bool(live.any()) else torch.ones(inter)
        for e in range(n_exp):
            if not bool(live[e]):
                dn_avg[e] = med
        h_diag_dn[l_idx] = dn_avg
        model.layers[l_idx] = None
        del ld, g2s, g4s, sgu, sdn, hdn, hdn_cnt, hgu
        gc.collect()
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    tdir = work / "teacher_cache"
    tdir.mkdir(parents=True, exist_ok=True)
    x_sealed = model.final_x_all(h_sealed, batch_size=eff_bs)
    sealed_teacher = _compute_teacher_top64_from_x_final(
        model, x_sealed, batch_size=logit_batch_size, input_ids=sealed_ids
    )
    _atomic_torch_save(tdir / "sealed_256_teacher.pt", sealed_teacher)
    teacher_nll_t = sealed_teacher["teacher_nll"].float()
    sealed_ce_val = float(teacher_nll_t.mean().item()) if teacher_nll_t.numel() > 0 else 0.0
    stats = {"ce": sealed_ce_val, "ppl": math.exp(min(sealed_ce_val, 50.0))}
    del x_sealed, h_sealed

    gate_s1 = evaluate_gate_s1_from_nlls(
        sealed_records,
        sealed_teacher["teacher_nll"].tolist(),
        forbidden_eos_ids=(cfg.eos_token_id,),
    )
    (work / "reports").mkdir(parents=True, exist_ok=True)
    _atomic_write_text(work / "reports" / "gate_s1_report.json", json.dumps(gate_s1, indent=2, allow_nan=False) + "\n")
    if not gate_s1["gate_s1_pass"]:
        raise RuntimeError(f"Gate S1 FAILED on sealed split: {gate_s1['failures']}")

    x_val = model.final_x_all(h_val, batch_size=batch_size)
    val_teacher = _compute_teacher_top64_from_x_final(model, x_val, batch_size=logit_batch_size, input_ids=val_ids)
    _atomic_torch_save(tdir / "val_64_teacher.pt", val_teacher)
    del x_val, h_val, val_teacher

    x_calib = model.final_x_all(h_calib, batch_size=batch_size)
    calib_teacher = _compute_teacher_top64_from_x_final(model, x_calib, batch_size=logit_batch_size)
    _atomic_torch_save(tdir / "calib_1024_teacher.pt", calib_teacher)
    del x_calib, h_calib, calib_teacher

    if taps:
        _atomic_torch_save(tdir / "calib_1024_next_attn_hc_taps.pt", {f"layer_{l}": t for l, t in taps.items()})
    _atomic_torch_save(tdir / "calib_1024_hdiag.pt", {"h_diag_gu": h_diag_gu, "h_diag_dn": h_diag_dn})

    kish = [
        [(sum_g2[l][e] ** 2) / max(sum_g4[l][e], 1e-30) if sum_g4[l][e] > 0 else 0.0 for e in range(n_exp)]
        for l in range(n_layers)
    ]
    zipf = summarize_zipf_curve(hit_counts)
    _atomic_write_text(
        work / "reports" / "calib_1024_scan.json",
        json.dumps(
            {
                "n_calib_seqs": n_calib,
                "seq_len": seq_len,
                "total_tokens": n_calib * seq_len,
                "zipf_summary": zipf,
                "hit_counts": hit_counts,
                "sum_g2": sum_g2,
                "sum_g4": sum_g4,
                "kish_neff": kish,
                "sens_gu": sens_gu,
                "sens_dn": sens_dn,
                "token_counts_top32k": {str(k): v for k, v in tok_counter.most_common(32_768)},
                "teacher_sealed_ce": stats.get("ce"),
                "teacher_sealed_ppl": stats.get("ppl"),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )
    _atomic_write_text(_stage_done_path(work, "stage1_teacher"), "ok\n")


def calibrate_live_layer_rms_qwen4(
    *,
    source_dir: Path | str,
    calib_jsonl: Path | str,
    ple_cache_dir: Path | str,
    profile: str = "quality",
    t4_codec: Optional[str] = None,
    head_tier: str = "t8",
    sample_layers: Optional[Sequence[int]] = None,
    sample_experts: int = 16,
    calib_seqs_limit: int = 64,
    batch_size: int = 8,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Measure live post-PTQ tier `rel_rms` (`T8`/`T6` + `t4_codec` on speed) on representative layers (`PROTOCOL §6.3`)."""
    import torch
    from tools.hrnax.direct_l1_trellis import quantize_dl1_stream_ldlq_batch_torch
    from tools.hrnax.qwen4_decomp import compute_equilibration_su_torch
    from tools.hrnax.qwen4_ptq import (
        _load_jsonl_ids_and_mask,
        _load_ple_splits_for_corpora,
        _solve_quadratic_su_polish_batch_torch,
        gptq_quantize_batch_torch,
    )
    from tools.hrnax.qwen4_source import Qwen4TextModel, StreamingQwen4Source, swiglu_clamped_f16_torch
    from tools.hrnax.rotation import full_row_inv_rotate_torch, full_row_rotate_torch

    dev = torch.device(device)
    src = StreamingQwen4Source(source_dir)
    cfg = src.config
    n_layers = cfg.num_hidden_layers
    n_exp = cfg.num_experts
    hidden = cfg.hidden_size
    inter = cfg.moe_intermediate_size

    calib_seqs, _, _ = _load_jsonl_ids_and_mask(calib_jsonl)
    n_calib = len(calib_seqs)
    n_use = min(int(calib_seqs_limit), n_calib)
    seq_len = len(calib_seqs[0])
    calib_ids = torch.tensor(calib_seqs[:n_use], dtype=torch.long)

    ple_splits = _load_ple_splits_for_corpora(ple_cache_dir, {"calib": n_calib}, seq_len, prefer_bf16=True)
    ple_use = ple_splits["calib"][:n_use]

    if sample_layers is None:
        raw_layers = [0, n_layers // 3, (2 * n_layers) // 3, n_layers - 1]
    else:
        raw_layers = list(sample_layers)
    rep_layers = sorted({l for l in raw_layers if 0 <= l < n_layers})
    max_layer = max(rep_layers)

    w_emb = src.read_tensor_torch("embed_tokens.weight", device="cpu", dtype=torch.bfloat16)
    h_cur = torch.nn.functional.embedding(calib_ids, w_emb).repeat(1, 1, cfg.hc_count).contiguous()
    del w_emb

    tiers_to_calib: List[str] = ["t8", "t6"]
    speed_base = str(t4_codec or "dl1_4.5b") if profile == "speed" else None
    if speed_base is not None and speed_base not in tiers_to_calib:
        tiers_to_calib.append(speed_base)
    rms_acc: Dict[str, List[float]] = {t: [] for t in tiers_to_calib}
    gu_rms: Dict[str, List[float]] = {t: [] for t in tiers_to_calib}
    dn_rms: Dict[str, List[float]] = {t: [] for t in tiers_to_calib}

    eff_bs = max(int(batch_size), 32) if dev.type == "cuda" else int(batch_size)
    shell = Qwen4TextModel.from_source_streaming_shell(src, device=dev, dtype=torch.bfloat16)
    for l_idx in range(max_layer + 1):
        ld = Qwen4TextModel.load_layer_from_source(src, l_idx, device=dev, dtype=torch.bfloat16)
        shell.layers[l_idx] = ld
        pb_l = ple_use if cfg.ple_layer_idx == l_idx else None

        if l_idx in rep_layers:
            x_parts: List[Any] = []

            def _rms_hook(ev: Dict[str, Any]) -> None:
                if ev["event"] == "moe_pre":
                    x_parts.append(ev["x_flat"].detach().to(torch.float32))

            h_cur, _ = shell.forward_layer_all(
                l_idx, h_cur, ple_all=pb_l, batch_size=eff_bs, stats_hook=_rms_hook
            )
            x_flat = torch.cat(x_parts, dim=0)
            n_tok = float(max(1, x_flat.shape[0]))
            h_gu_norm = (x_flat.T @ x_flat).to(torch.float64) / n_tok
            e_pick = list(range(0, n_exp, max(1, n_exp // max(1, sample_experts))))[:sample_experts]
            bs = len(e_pick)
            e_pick_t = torch.tensor(e_pick, device=dev, dtype=torch.long)

            # Reuse already-loaded GPU weights instead of re-reading from disk!
            w_gu_raw = ld["moe"]["gate_up"][e_pick_t].to(torch.float32)
            w_gu_pick = torch.empty_like(w_gu_raw)
            w_gu_pick[:, 0::2, :] = w_gu_raw[:, :inter, :]
            w_gu_pick[:, 1::2, :] = w_gu_raw[:, inter:, :]
            del w_gu_raw
            w_dn_pick = ld["moe"]["down"][e_pick_t].to(torch.float32)

            su_gu = compute_equilibration_su_torch(
                w_gu_pick.reshape(-1, hidden),
                h_gu_norm.diag().clamp_min(1e-12),
                mode="heq",
                alpha=0.25,
                tensor_name=f"rms_gu_{l_idx}",
            )
            su_inv = (1.0 / su_gu.to(torch.float64)).float()
            h_sc = h_gu_norm * (su_gu.to(torch.float64)[:, None] * su_gu.to(torch.float64)[None, :])
            h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).T).T
            h_rot_b = h_rot.unsqueeze(0).expand(bs, hidden, hidden)
            w_gu_rot_b = full_row_rotate_torch(w_gu_pick * su_inv.view(1, 1, hidden))
            h_gu_b = h_gu_norm.unsqueeze(0).expand(bs, hidden, hidden)
            su_gu_b = su_gu.unsqueeze(0).expand(bs, hidden)

            for tier in tiers_to_calib:
                is_dl1 = tier not in ("t8", "t6", "t5", "t4")
                if is_dl1:
                    q_gu_b, s_gu_b, _ = quantize_dl1_stream_ldlq_batch_torch(
                        w_gu_rot_b, h_rot_b, tier, lookahead_steps=10, passes=2, cd_iters=1
                    )
                    m_gu_b = full_row_inv_rotate_torch(q_gu_b.float()) * s_gu_b.float().unsqueeze(-1)
                else:
                    q_gu_b, s_gu_b = gptq_quantize_batch_torch(w_gu_rot_b, h_rot_b, tier, cd_iters=1)
                    m_gu_b = full_row_inv_rotate_torch(q_gu_b.float() + 0.5) * s_gu_b.float().unsqueeze(-1)

                mtm_gu = torch.bmm(m_gu_b.transpose(-2, -1), m_gu_b).to(torch.float64)
                mtw_gu = torch.bmm(m_gu_b.transpose(-2, -1), w_gu_pick).to(torch.float64)
                su_gu_pol_b, _ = _solve_quadratic_su_polish_batch_torch(
                    mtm_gu * h_gu_b, (mtw_gu * h_gu_b).sum(dim=2), su_gu_b
                )
                w_gu_hat_b = m_gu_b * su_gu_pol_b.float().unsqueeze(1)
                dw_gu = (w_gu_hat_b - w_gu_pick).to(torch.float64)
                err_gu_sq = float(((torch.bmm(dw_gu, h_gu_b)) * dw_gu).sum().item())
                ref_gu_sq = float(((torch.bmm(w_gu_pick.to(torch.float64), h_gu_b)) * w_gu_pick.to(torch.float64)).sum().item())

                h_dn_b = torch.empty((bs, inter, inter), device=dev, dtype=torch.float64)
                su_dn_b = torch.empty((bs, inter), device=dev, dtype=torch.float16)
                for idx_s, e_id in enumerate(e_pick):
                    mid_q = x_flat @ w_gu_hat_b[idx_s].T
                    act_q = swiglu_clamped_f16_torch(mid_q[:, 0::2], mid_q[:, 1::2])
                    h_dn = (act_q.T @ act_q).to(torch.float64) / n_tok
                    h_dn_b[idx_s] = h_dn
                    su_dn_b[idx_s] = compute_equilibration_su_torch(
                        w_dn_pick[idx_s],
                        h_dn.diag().clamp_min(1e-12),
                        mode="heq",
                        alpha=0.25,
                        tensor_name=f"rms_dn_{l_idx}_{e_id}",
                    )
                su_dn_64 = su_dn_b.to(torch.float64)
                h_dn_sc_b = h_dn_b * (su_dn_64[:, :, None] * su_dn_64[:, None, :])
                h_dn_rot_b = full_row_rotate_torch(full_row_rotate_torch(h_dn_sc_b).transpose(-2, -1)).transpose(-2, -1)
                wd_rot_b = full_row_rotate_torch(w_dn_pick * (1.0 / su_dn_64).float().unsqueeze(1))

                if is_dl1:
                    q_dn_b, s_dn_b, _ = quantize_dl1_stream_ldlq_batch_torch(
                        wd_rot_b, h_dn_rot_b, tier, lookahead_steps=10, passes=2, cd_iters=1
                    )
                    m_dn_b = full_row_inv_rotate_torch(q_dn_b.float()) * s_dn_b.float().unsqueeze(-1)
                else:
                    q_dn_b, s_dn_b = gptq_quantize_batch_torch(wd_rot_b, h_dn_rot_b, tier, cd_iters=1)
                    m_dn_b = full_row_inv_rotate_torch(q_dn_b.float() + 0.5) * s_dn_b.float().unsqueeze(-1)

                mtm_dn = torch.bmm(m_dn_b.transpose(-2, -1), m_dn_b).to(torch.float64)
                mtw_dn = torch.bmm(m_dn_b.transpose(-2, -1), w_dn_pick).to(torch.float64)
                su_dn_pol_b, _ = _solve_quadratic_su_polish_batch_torch(
                    mtm_dn * h_dn_b, (mtw_dn * h_dn_b).sum(dim=2), su_dn_b
                )
                wd_hat_b = m_dn_b * su_dn_pol_b.float().unsqueeze(1)
                dwd = (wd_hat_b - w_dn_pick).to(torch.float64)
                err_dn_sq = float(((torch.bmm(dwd, h_dn_b)) * dwd).sum().item())
                ref_dn_sq = float(((torch.bmm(w_dn_pick.to(torch.float64), h_dn_b)) * w_dn_pick.to(torch.float64)).sum().item())

                g_r = math.sqrt(err_gu_sq / max(ref_gu_sq, 1e-12))
                d_r = math.sqrt(err_dn_sq / max(ref_dn_sq, 1e-12))
                c_r = math.sqrt((err_gu_sq + err_dn_sq) / max(ref_gu_sq + ref_dn_sq, 1e-12))
                gu_rms[tier].append(g_r)
                dn_rms[tier].append(d_r)
                rms_acc[tier].append(c_r)
                del q_gu_b, s_gu_b, m_gu_b, w_gu_hat_b, h_dn_b, su_dn_b, h_dn_rot_b, wd_rot_b, q_dn_b, s_dn_b, m_dn_b, wd_hat_b
            del w_gu_pick, w_dn_pick, x_parts, x_flat, h_gu_norm, h_rot, h_rot_b, w_gu_rot_b
        else:
            h_cur, _ = shell.forward_layer_all(l_idx, h_cur, ple_all=pb_l, batch_size=eff_bs)

        shell.layers[l_idx] = None
        del ld
        gc.collect()
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    mean_rms = {t: sum(v) / len(v) for t, v in rms_acc.items()}
    cal_mse = calibrate_tier_mse_from_rms(mean_rms)
    mean_gu = {t: sum(v) / len(v) for t, v in gu_rms.items()}
    mean_dn = {t: sum(v) / len(v) for t, v in dn_rms.items()}
    dn_gu_ratio = (mean_dn["t6"] ** 2) / max(mean_gu["t6"] ** 2, 1e-12)
    trunk_decision = decide_gate_s2_trunk(
        TrunkDecompInput(bf16_trunk_top1=1.0, quantized_trunk_top1=1.0, quantized_trunk_kl=0.0),
        profile=profile,
    )
    # Keep receipt head_tier aligned with the resolved cook config (e.g. T8 head on speed unless Zipf is enabled).
    trunk_decision["head_tier"] = str(head_tier)
    return {
        "rep_layers": rep_layers,
        "sample_experts": sample_experts,
        "measured_rel_rms": mean_rms,
        "measured_gu_rms": mean_gu,
        "measured_dn_rms": mean_dn,
        "calibrated_tier_mse": cal_mse,
        "dn_gu_kl_ratio": round(dn_gu_ratio, 6),
        "gate_s2_trunk": trunk_decision,
    }


def run_fqp_qwen4_cook(
    *,
    corpus_dir: Path | str,
    work_dir: Path | str,
    out_pack_dir: Path | str,
    profile: str = "quality",
    source_dir: Optional[Path | str] = None,
    hf_repo: str = DEFAULT_QWEN4_REPO,
    moe_cap_gib: Optional[float] = None,
    t4_codec: Optional[str] = None,
    allow_zero_on_policy: bool = False,
    batch_size: int = 8,
    logit_batch_size: int = 4,
    step3a_steps: int = 32,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run the full 6-stage FQP cook for `Qwen4-35B-A3B` (`quality` or `speed`)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    (work / "reports").mkdir(parents=True, exist_ok=True)

    cook_cfg = build_qwen4_cook_config(profile=profile, moe_cap_gib=moe_cap_gib, t4_codec=t4_codec)
    corpus_info = verify_corpus_manifest_for_cook(corpus_dir, allow_zero_on_policy=allow_zero_on_policy)
    src_path = Path(source_dir) if source_dir is not None else None

    if not _stage_done_path(work, "phase0_ple").is_file():
        stage_phase0_ple(corpus_info=corpus_info, work=work, source_dir=src_path, hf_repo=hf_repo)

    if src_path is None:
        from huggingface_hub import snapshot_download
        from tools.hrnax.qwen4_source import select_text_core_shards

        src_path = work / "hf_full_src"
        if not _stage_done_path(work, "stage3_ptq").is_file():
            _log(f"downloading text-core shards from {hf_repo} (token=False)")
            snapshot_download(
                repo_id=hf_repo,
                local_dir=str(src_path),
                allow_patterns=[
                    "config.json",
                    "model.safetensors.index.json",
                    "tokenizer*",
                    "vocab*",
                    "merges*",
                    "chat_template.jinja",
                ],
                token=False,
            )
            idx_path = src_path / "model.safetensors.index.json"
            if idx_path.is_file():
                idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
                core_shards = select_text_core_shards(idx_obj, include_vision=False)
                if core_shards:
                    snapshot_download(
                        repo_id=hf_repo,
                        local_dir=str(src_path),
                        allow_patterns=core_shards,
                        token=False,
                    )
            else:
                snapshot_download(repo_id=hf_repo, local_dir=str(src_path), token=False)

    if not _stage_done_path(work, "stage1_teacher").is_file():
        stage_teacher_scan(
            corpus_info=corpus_info,
            work=work,
            source_dir=src_path,
            batch_size=batch_size,
            logit_batch_size=logit_batch_size,
            device=device,
        )

    rms_path = work / "reports" / "gate_s2_rms_calib.json"
    if not _stage_done_path(work, "stage2_rms_calib").is_file():
        rms_rep = calibrate_live_layer_rms_qwen4(
            source_dir=src_path,
            calib_jsonl=corpus_info["calib_jsonl"],
            ple_cache_dir=work / "ple_cache",
            profile=profile,
            t4_codec=cook_cfg["t4_codec"],
            head_tier=cook_cfg["head_tier"],
            batch_size=batch_size,
            device=device,
        )
        _atomic_write_text(rms_path, json.dumps(rms_rep, indent=2, allow_nan=False) + "\n")
        _atomic_write_text(_stage_done_path(work, "stage2_rms_calib"), "ok\n")
    else:
        rms_rep = json.loads(rms_path.read_text(encoding="utf-8"))

    ptq_pack = work / "packs" / f"qwen4-fqp-{profile}-ptq"
    ptq_rep_path = work / "reports" / f"ptq_fqp_{profile}_report.json"
    if not _stage_done_path(work, "stage3_ptq").is_file():
        from tools.hrnax.qwen4_ptq import run_qwen4_ptq_gpu

        ptq_rep = run_qwen4_ptq_gpu(
            model_dir=src_path,
            calib_jsonl=corpus_info["calib_jsonl"],
            ple_cache_dir=work / "ple_cache",
            ckpt_dir=work / "ckpts" / f"ptq-fqp-{profile}",
            out_pack_dir=ptq_pack,
            sku=cook_cfg["sku"],
            calib_scan_json=work / "reports" / "calib_1024_scan.json",
            calib_hdiag_pt=work / "teacher_cache" / "calib_1024_hdiag.pt",
            sealed_jsonl=corpus_info["sealed_jsonl"],
            sealed_teacher_pt=work / "teacher_cache" / "sealed_256_teacher.pt",
            report_out=ptq_rep_path,
            moe_cap_gib=cook_cfg["moe_cap_gib"],
            deltanet_tier_override=cook_cfg["deltanet_tier"],
            shared_expert_tier_override=cook_cfg["shared_expert_tier"],
            allow_t5_override=False,
            t4_codec=cook_cfg["t4_codec"],
            asymmetric_gu_dn_override=cook_cfg["asymmetric_gu_dn"],
            normalize_layers=True,
            early_floor_layers_override=cook_cfg["early_floor_layers"],
            dn_gu_kl_ratio_override=rms_rep["dn_gu_kl_ratio"],
            tier_mse_proxies_override=rms_rep["calibrated_tier_mse"],
            protocol_provenance=cook_cfg["protocol_provenance"],
            batch_size=batch_size,
            logit_batch_size=logit_batch_size,
            device=device,
        )
        _atomic_write_text(_stage_done_path(work, "stage3_ptq"), "ok\n")
    else:
        ptq_rep = json.loads(ptq_rep_path.read_text(encoding="utf-8"))

    g2_rep_path = work / "reports" / f"gate_g2_fqp_{profile}_report.json"
    if not _stage_done_path(work, "stage4_step3a_g2").is_file():
        from tools.hrnax.qwen4_qad import run_qwen4_qad_gpu

        is_cuda_dev = str(device).startswith("cuda")
        g2_rep = run_qwen4_qad_gpu(
            in_pack_dir=ptq_pack,
            out_pack_dir=out_pack_dir,
            calib_jsonl=corpus_info["calib_jsonl"],
            val_jsonl=corpus_info["val_jsonl"],
            sealed_jsonl=corpus_info["sealed_jsonl"],
            ple_cache_dir=work / "ple_cache",
            calib_teacher_pt=work / "teacher_cache" / "calib_1024_teacher.pt",
            val_teacher_pt=work / "teacher_cache" / "val_64_teacher.pt",
            calib_taps_pt=work / "teacher_cache" / "calib_1024_next_attn_hc_taps.pt",
            sealed_teacher_pt=work / "teacher_cache" / "sealed_256_teacher.pt",
            sku=cook_cfg["sku"],
            mode="step3a",
            ckpt_dir=work / "ckpts" / f"step3a-fqp-{profile}",
            report_out=g2_rep_path,
            qad_steps=0,
            step3a_steps=step3a_steps,
            eval_every=8,
            patience=3,
            micro_batch_seqs=(4 if is_cuda_dev else 2),
            kl_chunk_tokens=(512 if is_cuda_dev else 128),
            eval_batch_size=batch_size,
            logit_batch_size=logit_batch_size,
            fqp_profile=profile,
            device=device,
        )
        _atomic_write_text(_stage_done_path(work, "stage4_step3a_g2"), "ok\n")
    else:
        g2_rep = json.loads(g2_rep_path.read_text(encoding="utf-8"))

    gate_s1 = json.loads((work / "reports" / "gate_s1_report.json").read_text(encoding="utf-8"))
    prov_obj = ProtocolProvenance(**cook_cfg["protocol_provenance"])
    receipt = build_protocol_receipt(
        model_name=str(corpus_info["manifest"].get("model", "Qwen4-35B-A3B")),
        provenance=prov_obj,
        corpus_manifest=corpus_info["manifest"],
        gate_s1=gate_s1,
        gate_s2=rms_rep["gate_s2_trunk"],
        allocation={
            "profile": profile,
            "base_codec": cook_cfg["base_codec"],
            "moe_gib": ptq_rep.get("total_moe_gib"),
            "avg_moe_bpw": ptq_rep.get("avg_bpw"),
            "high_fidelity_traffic_share": ptq_rep.get("token_share_ge_t6"),
        },
        eval_report=g2_rep.get("clean_blind") or {},
        gate_g2=g2_rep.get("gate_g2") or {},
    )
    receipt_path = Path(out_pack_dir) / "protocol_receipt.json"
    write_protocol_receipt(receipt_path, receipt)
    _atomic_write_text(_stage_done_path(work, "stage5_receipt"), "ok\n")
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Unified `FQP v1.0.0` Qwen4-35B-A3B cook driver.")
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-pack-dir", required=True)
    ap.add_argument("--profile", default="quality", choices=("quality", "speed"))
    ap.add_argument("--source-dir", default=None)
    ap.add_argument("--hf-repo", default=DEFAULT_QWEN4_REPO)
    ap.add_argument("--moe-cap-gib", type=float, default=None)
    ap.add_argument("--t4-codec", default=None)
    ap.add_argument("--allow-zero-on-policy", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--logit-batch-size", type=int, default=4)
    ap.add_argument("--step3a-steps", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run-config", action="store_true", help="Print resolved FQP cook config and exit 0")
    args = ap.parse_args(argv)

    if args.dry_run_config:
        cfg = build_qwen4_cook_config(profile=args.profile, moe_cap_gib=args.moe_cap_gib, t4_codec=args.t4_codec)
        print(json.dumps(cfg, indent=2, allow_nan=False))
        return 0

    receipt = run_fqp_qwen4_cook(
        corpus_dir=args.corpus_dir,
        work_dir=args.work_dir,
        out_pack_dir=args.out_pack_dir,
        profile=args.profile,
        source_dir=args.source_dir,
        hf_repo=args.hf_repo,
        moe_cap_gib=args.moe_cap_gib,
        t4_codec=args.t4_codec,
        allow_zero_on_policy=args.allow_zero_on_policy,
        batch_size=args.batch_size,
        logit_batch_size=args.logit_batch_size,
        step3a_steps=args.step3a_steps,
        device=args.device,
    )
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0 if receipt.get("overall_pass", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
