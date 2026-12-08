"""Command-line interface for HR-NAX (`hrnax-v1`) offline PTQ, pack verification,
resident-byte budget inspection, per-expert / whole-model KL evaluation, and H2 Direct-STE QAD.

Subcommands:
  - `quantize`:       Calibrate -> quantize -> write sharded `hrnax-v1` pack -> verify.
  - `eval-kl`:        Per-expert routed-token error report + whole-model sealed KL & top-1.
  - `inspect-budget`: Print exact resident-byte accounting matching `crates/hrnax-ref`.
  - `verify-pack`:    Verify shard alignment, index, config, manifest completeness, and bytes.
  - `prep-qad-data`:  Build 6-domain `qad_train_2048.jsonl` with strict SHA-256 disjointness.
  - `cache-teacher`:  Stage 1 — stream native teacher into resumable top-64 logit cache shards.
  - `train-qad`:      Stage 2 — Direct-STE Scale + LoRA QAD with zero bake-in loss.
  - `export-qad`:     Stage 3 — bit-exact export to verified `hrnax-v1` pack + sealed KL eval.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Sequence

from .calibrate import calibrate_checkpoint_np, calibrate_checkpoint_torch, load_token_sequences
from .eval_kl import eval_per_expert_routed_error, eval_whole_model_kl
from .inkling2_source import load_config
from .pack_writer import (
    GIB,
    build_v4_pack_from_v1,
    compute_resident_budget,
    inkling2_mini_config_dict,
    quantize_inkling2_sequential_torch,
    quantize_inkling2_to_hrnax,
    verify_hrnax_pack,
)
from .rotation import DEFAULT_SIGN_SEED


def _parse_int_csv(val: Optional[str]) -> List[int]:
    if not val:
        return []
    return [int(tok.strip()) for tok in val.split(",") if tok.strip()]


def _format_budget_lines(budget: dict) -> List[str]:
    lines = [
        f"hrnax-v1 resident budget ({budget['tensor_count']} tensors):",
        f"  attention  : {budget['attention_bytes'] / GIB:8.4f} GiB ({budget['attention_bytes']:,} B)",
        f"  experts    : {budget['experts_bytes'] / GIB:8.4f} GiB ({budget['experts_bytes']:,} B)",
        f"  head       : {budget['head_bytes'] / GIB:8.4f} GiB ({budget['head_bytes']:,} B)",
        f"  embed      : {budget['embed_bytes'] / GIB:8.4f} GiB ({budget['embed_bytes']:,} B)",
        f"  plain_text : {budget['plain_text_bytes'] / GIB:8.4f} GiB ({budget['plain_text_bytes']:,} B)",
        f"  vision     : {budget['vision_bytes'] / GIB:8.4f} GiB ({budget['vision_bytes']:,} B)",
        f"  TOTAL      : {budget['total_bytes'] / GIB:8.4f} GiB ({budget['total_bytes']:,} B)",
    ]
    return lines


def resolve_quantize_preset(
    preset: Optional[str],
    n_layers: int,
    vocab_size: int,
    t8_layers: str = "",
    t8_down_layers: str = "",
    attn_t4_layers: str = "",
    head_tier: str = "t8",
    head_t8_rows: Optional[int] = None,
    zipf_head_t8: Optional[int] = None,
    format_version: Optional[int] = None,
    sequential: bool = False,
    loop_refit: bool = False,
    cd_iters: int = 0,
    gha_iters: int = 0,
) -> dict:
    """Resolve preset + explicit CLI overrides into normalized `hrnax-v1` / `hrnax-v4` parameters."""
    p = str(preset or "none").lower()
    t8_list = _parse_int_csv(t8_layers)
    t8_dn_list = _parse_int_csv(t8_down_layers)
    attn_t4_list = _parse_int_csv(attn_t4_layers)
    eff_head_t8 = zipf_head_t8 if zipf_head_t8 is not None else head_t8_rows
    eff_head_tier = "zipf_t8_t4" if (eff_head_t8 is not None and head_tier == "t8") else str(head_tier or "t8")
    eff_fmt = int(format_version) if format_version is not None else 1
    eff_seq = bool(sequential)
    eff_loop_refit = bool(loop_refit)
    eff_cd = int(cd_iters)
    eff_gha = int(gha_iters)

    if p == "speed-v1":
        eff_fmt = 4 if format_version is None else int(format_version)
        if not attn_t4_list:
            attn_t4_list = list(range(min(18, n_layers), n_layers))
        if head_tier == "t8":
            eff_head_tier = "zipf_t8_t4"
        if eff_head_tier == "zipf_t8_t4" and eff_head_t8 is None:
            eff_head_t8 = 16384 if vocab_size > 16384 else max(128, ((vocab_size // 2) // 128) * 128)
        eff_seq = True
        eff_loop_refit = True
        eff_cd = eff_cd if eff_cd > 0 else 2
        eff_gha = eff_gha if eff_gha > 0 else 12
    elif p != "none":
        raise ValueError(f"unknown preset={preset!r}")

    if attn_t4_list or eff_head_tier != "t8":
        eff_fmt = 4

    t8_set = set(t8_list)
    attn_t4_set = set(attn_t4_list)
    expert_tiers = ["t8" if l in t8_set else "t4" for l in range(n_layers)] if eff_fmt == 4 else None
    attn_tiers = ["t4" if l in attn_t4_set else "t8" for l in range(n_layers)] if eff_fmt == 4 else None

    return {
        "preset": p,
        "format_version": eff_fmt,
        "t8_layers": t8_list,
        "t8_down_layers": t8_dn_list,
        "attn_t4_layers": attn_t4_list,
        "expert_tiers": expert_tiers,
        "attn_tiers": attn_tiers,
        "head_tier": eff_head_tier,
        "head_t8_rows": eff_head_t8,
        "sequential": eff_seq,
        "loop_refit": eff_loop_refit,
        "cd_iters": eff_cd,
        "gha_iters": eff_gha,
    }


def cmd_inspect_budget(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else inkling2_mini_config_dict()
    tc = cfg["text_config"]
    spec = resolve_quantize_preset(
        preset=args.preset,
        n_layers=int(tc["num_hidden_layers"]),
        vocab_size=int(tc["vocab_size"]),
        t8_layers=args.t8_layers,
        t8_down_layers=args.t8_down_layers,
        attn_t4_layers=args.attn_t4_layers,
        head_tier=args.head_tier,
        head_t8_rows=args.head_t8_rows,
        zipf_head_t8=args.zipf_head_t8,
        format_version=args.format_version,
    )
    budget = compute_resident_budget(
        cfg,
        block_size=args.block_size,
        t8_expert_layers=spec["t8_layers"],
        t8_down_expert_layers=spec["t8_down_layers"],
        int8_embed=args.int8_embed,
        format_version=spec["format_version"],
        expert_tiers=spec["expert_tiers"],
        attn_tiers=spec["attn_tiers"],
        head_tier=spec["head_tier"],
        head_t8_rows=spec["head_t8_rows"],
    )
    if args.json:
        print(json.dumps(budget, indent=2))
    else:
        for line in _format_budget_lines(budget):
            print(line)
    return 0


def cmd_convert_v4(args: argparse.Namespace) -> int:
    res = build_v4_pack_from_v1(
        src_dir=args.src,
        dst_dir=args.dst,
        attn_t4_layers=_parse_int_csv(args.attn_t4_layers),
        head_tier=args.head_tier,
        head_t8_rows=args.zipf_head_t8 if args.zipf_head_t8 is not None else args.head_t8_rows,
        max_shard_bytes=int(args.max_shard_gb * GIB),
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for line in _format_budget_lines(res["verify"]["budget"]):
            print(line)
        print(f"convert-v4: ok={res['verify']['ok']} dst={res['dst_dir']}")
    return 0 if res["verify"]["ok"] else 1


def cmd_verify_pack(args: argparse.Namespace) -> int:
    res = verify_hrnax_pack(args.pack)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for line in _format_budget_lines(res["budget"]):
            print(line)
        print(
            f"verify-pack: ok={res['ok']} missing={len(res['missing'])} "
            f"unexpected={len(res['unexpected'])} mismatches={len(res['mismatches'])}"
        )
        if res["missing"]:
            print("  missing sample:", res["missing"][:5])
        if res["unexpected"]:
            print("  unexpected sample:", res["unexpected"][:5])
        if res["mismatches"]:
            print("  mismatches sample:", res["mismatches"][:5])
    return 0 if res["ok"] else 1


def cmd_quantize(args: argparse.Namespace) -> int:
    cfg = load_config(args.src)
    tc = cfg["text_config"]
    vocab_size = int(tc["vocab_size"])
    spec = resolve_quantize_preset(
        preset=args.preset,
        n_layers=int(tc["num_hidden_layers"]),
        vocab_size=vocab_size,
        t8_layers=args.t8_layers,
        t8_down_layers=args.t8_down_layers,
        attn_t4_layers=args.attn_t4_layers,
        head_tier=args.head_tier,
        head_t8_rows=args.head_t8_rows,
        zipf_head_t8=args.zipf_head_t8,
        format_version=args.format_version,
        sequential=args.sequential,
        loop_refit=args.loop_refit,
        cd_iters=args.cd_iters,
        gha_iters=args.gha_iters,
    )
    t8_layers = spec["t8_layers"]
    t8_down_layers = spec["t8_down_layers"]
    torch_dev = _resolve_torch_device(args.backend, args.device)

    if spec["sequential"]:
        if args.skip_calibration:
            raise ValueError("--sequential requires calibration (cannot combine with --skip-calibration)")
        if torch_dev is None:
            torch_dev = _resolve_torch_device("torch", args.device) or "cpu"
        seqs = load_token_sequences(
            args.calib_tokens,
            vocab_size=vocab_size,
            n_seqs=args.calib_seqs,
            seq_len=args.seq_len,
            seed=args.seed,
        )
        summary, coverage = quantize_inkling2_sequential_torch(
            src_dir=args.src,
            dst_dir=args.dst,
            sequences=seqs,
            t8_expert_layers=t8_layers,
            t8_down_expert_layers=t8_down_layers,
            block_size=args.block_size,
            int8_embed=args.int8_embed,
            smooth_alpha=args.smooth_alpha,
            damp_ratio=args.damp,
            use_gptq=not args.no_gptq,
            refit_scale=not args.no_refit,
            cd_iters=spec["cd_iters"],
            gha_iters=spec["gha_iters"],
            loop_refit=spec["loop_refit"],
            batch_seqs=args.batch_seqs,
            chunk_experts=args.chunk_experts,
            min_expert_hits=args.min_expert_hits,
            max_shard_bytes=int(args.max_shard_gb * GIB),
            sign_seed=args.sign_seed,
            device=torch_dev,
            clip_steps=args.clip_steps,
            attn_t4_layers=spec["attn_t4_layers"],
            head_tier=spec["head_tier"],
            head_t8_rows=spec["head_t8_rows"],
            format_version=spec["format_version"],
        )
        verify = verify_hrnax_pack(args.dst)
        result = {"quantize": summary, "calibration_coverage": coverage, "verify": verify}
    else:
        if spec["format_version"] == 4:
            raise ValueError("hrnax-v4 quantization requires --sequential (or --preset speed-v1)")
        calib = None
        if not args.skip_calibration:
            seqs = load_token_sequences(
                args.calib_tokens,
                vocab_size=vocab_size,
                n_seqs=args.calib_seqs,
                seq_len=args.seq_len,
                seed=args.seed,
            )
            if torch_dev is not None:
                calib = calibrate_checkpoint_torch(
                    args.src,
                    seqs,
                    device=torch_dev,
                    min_expert_hits=args.min_expert_hits,
                    batch_seqs=args.batch_seqs,
                    chunk_experts=args.chunk_experts,
                )
            else:
                calib = calibrate_checkpoint_np(
                    args.src,
                    seqs,
                    min_expert_hits=args.min_expert_hits,
                    batch_seqs=args.batch_seqs,
                    chunk_experts=args.chunk_experts,
                )

        summary = quantize_inkling2_to_hrnax(
            src_dir=args.src,
            dst_dir=args.dst,
            calib=calib,
            t8_expert_layers=t8_layers,
            t8_down_expert_layers=t8_down_layers,
            block_size=args.block_size,
            int8_embed=args.int8_embed,
            smooth_alpha=args.smooth_alpha,
            damp_ratio=args.damp,
            use_gptq=not args.no_gptq,
            refit_scale=not args.no_refit,
            chunk_experts=args.chunk_experts,
            min_expert_hits=args.min_expert_hits,
            max_shard_bytes=int(args.max_shard_gb * GIB),
            sign_seed=args.sign_seed,
            backend=args.backend,
            device=torch_dev if torch_dev is not None else args.device,
            clip_steps=args.clip_steps,
            cd_iters=args.cd_iters,
            gha_iters=args.gha_iters,
        )
        verify = verify_hrnax_pack(args.dst)
        result = {
            "quantize": summary,
            "calibration_coverage": calib.coverage if calib is not None else None,
            "verify": verify,
        }

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for line in _format_budget_lines(summary["budget"]):
            print(line)
        print(
            f"quantize complete: backend={summary['backend']} shards={len(summary['shards']['shards'])} "
            f"verify_ok={verify['ok']}"
        )
    return 0 if verify["ok"] else 1


def cmd_sensitivity(args: argparse.Namespace) -> int:
    from .sensitivity import run_layer_sensitivity

    cfg = load_config(args.src)
    vocab_size = int(cfg["text_config"]["vocab_size"])
    seqs = load_token_sequences(
        args.eval_tokens,
        vocab_size=vocab_size,
        n_seqs=args.eval_seqs,
        seq_len=args.seq_len,
        seed=args.seed,
    )
    taps = _parse_int_csv(args.tap_visits) if args.tap_visits else None
    rep = run_layer_sensitivity(
        src_dir=args.src,
        pack_dir=args.pack,
        sequences=seqs,
        max_greedy_k=args.max_greedy_k,
        top_k_logits=args.top_k,
        batch_seqs=args.batch_seqs,
        chunk_experts=args.chunk_experts,
        kl_chunk_tokens=args.kl_chunk_tokens,
        tap_visits=taps,
        include_down_only=not args.no_down_only,
        device=args.device,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"sensitivity complete in {rep['elapsed_sec']:.1f}s | ranked layers: {rep['ranked_layers'][:8]}")
    return 0


def cmd_gen_rollouts(args: argparse.Namespace) -> int:
    from .rollouts import generate_thinking_rollouts

    effs = [float(x.strip()) for x in args.effort_levels.split(",") if x.strip()]
    manifest = generate_thinking_rollouts(
        src_dir=args.src,
        out_jsonl=args.out,
        num_seqs=args.num_seqs,
        raw_code_frac=args.raw_code_frac,
        max_new_tokens=args.max_new_tokens,
        max_seq_len=args.seq_len,
        batch_seqs=args.batch_seqs,
        temperature=args.temperature,
        top_p=args.top_p,
        efforts=effs,
        exclude_paths=args.exclude_jsonl or [],
        raw_code_jsonl=args.raw_code_jsonl,
        prompts_jsonl=args.prompts_jsonl,
        manifest_out=args.manifest_out,
        allow_fallback_tokenizer=args.allow_fallback_tokenizer,
        chunk_experts=args.chunk_experts,
        seed=args.seed,
        device=args.device,
    )
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(
            f"gen-rollouts complete: seqs={manifest['num_seqs']} tokens={manifest['total_tokens']:,} "
            f"thinking_toks={manifest['special_token_counts'].get('<|content_thinking|>', 0)} "
            f"in {manifest['elapsed_sec']:.1f}s"
        )
    return 0


def cmd_gen_rollouts_server(args: argparse.Namespace) -> int:
    from .gen_rollouts_server import generate_server_rollouts

    preset = str(args.preset or "v2").lower()
    is_v3_like = preset in ("v3", "qwen4-60-40")
    num_seqs = int(args.num_seqs) if args.num_seqs is not None else (5000 if is_v3_like else 1152)
    max_new_tokens = int(args.max_new_tokens) if args.max_new_tokens is not None else (1024 if is_v3_like else 512)
    max_seq_len = int(args.seq_len) if args.seq_len is not None else (4096 if is_v3_like else 1024)
    temperature = float(args.temperature) if args.temperature is not None else (
        0.7 if preset == "qwen4-60-40" else (0.9 if is_v3_like else 0.8)
    )
    dev_seqs = int(args.dev_seqs) if args.dev_seqs is not None else (500 if (is_v3_like and args.dev_out) else 0)
    effs = [float(x.strip()) for x in args.effort_levels.split(",") if x.strip()]
    excl_w4 = False if args.no_exclude_w4 else (True if args.exclude_w4 else None)
    manifest = generate_server_rollouts(
        server_url=args.server_url,
        model_dir=args.model_dir,
        out_jsonl=args.out,
        num_seqs=num_seqs,
        raw_code_frac=args.raw_code_frac,
        max_new_tokens=max_new_tokens,
        max_seq_len=max_seq_len,
        concurrency=args.concurrency,
        temperature=temperature,
        top_p=args.top_p,
        efforts=effs,
        exclude_paths=args.exclude_jsonl or [],
        raw_code_jsonl=args.raw_code_jsonl,
        prompts_jsonl=args.prompts_jsonl,
        dev_out=args.dev_out,
        dev_seqs=dev_seqs,
        manifest_out=args.manifest_out,
        model_name=args.model,
        allow_fallback_tokenizer=args.allow_fallback_tokenizer,
        seed=args.seed,
        preset=preset,
        offline_only=args.offline_only,
        exclude_w4=excl_w4,
        greedy_frac=args.greedy_frac,
    )
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(
            f"gen-rollouts-server ({manifest['preset']}) complete: seqs={manifest['num_seqs']} "
            f"(train={manifest['train_seqs']}, dev={manifest['dev_seqs']}, dedup={manifest['dedup_removed_count']}) "
            f"tokens={manifest['total_tokens']:,} thinking={manifest['thinking_seq_pct']}% "
            f"tool_call={manifest['tool_call_seq_pct']}% in {manifest['elapsed_sec']:.1f}s"
        )
    return 0


def _resolve_torch_device(backend: str, device: str) -> Optional[str]:
    if backend == "numpy":
        return None
    try:
        import torch

        if backend == "torch":
            return device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        return device if (device == "cuda" and torch.cuda.is_available()) else None
    except ImportError:
        if backend == "torch":
            raise RuntimeError("--backend torch requested, but PyTorch is not installed")
        return None


def cmd_eval_kl(args: argparse.Namespace) -> int:
    cfg = load_config(args.src)
    vocab_size = int(cfg["text_config"]["vocab_size"])
    seqs = load_token_sequences(
        args.eval_tokens,
        vocab_size=vocab_size,
        n_seqs=args.eval_seqs,
        seq_len=args.seq_len,
        seed=args.seed,
    )
    torch_dev = _resolve_torch_device(args.backend, args.device)
    expert_rep = eval_per_expert_routed_error(
        args.src,
        args.pack,
        seqs,
        chunk_experts=args.chunk_experts,
        batch_seqs=args.batch_seqs,
        torch_device=torch_dev,
    )
    kl_rep = eval_whole_model_kl(
        args.src,
        args.pack,
        seqs,
        batch_seqs=args.batch_seqs,
        chunk_experts=args.chunk_experts,
        torch_device=torch_dev,
        save_teacher_top64=args.save_teacher_top64,
    )
    report = {"per_expert": expert_rep, "whole_model_kl": kl_rep}
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"whole-model KL (F16 post-rms_hfull): mean={kl_rep['mean_kl_nats']:.6f} nats "
            f"p95={kl_rep['p95_kl_nats']:.6f} max={kl_rep['max_kl_nats']:.6f} "
            f"top1={kl_rep['top1_agreement_pct']:.2f}% logit_rel_rms={kl_rep['logit_rel_rms']:.4e}"
        )
        print("per-expert routed-token error by source format:")
        for fmt, stats in expert_rep["by_source_format"].items():
            print(
                f"  {fmt:<12}: layers={stats['layers']} "
                f"mean_median_rel_rms={stats['mean_of_layer_medians']:.4e} "
                f"max_layer_median={stats['max_layer_median']:.4e}"
            )
    return 0


def cmd_prep_qad_data(args: argparse.Namespace) -> int:
    from . import prep_qad_data

    argv: List[str] = [
        "--out",
        args.out,
        "--num-seqs",
        str(args.num_seqs),
        "--seq-len",
        str(args.seq_len),
        "--min-tokens",
        str(args.min_tokens),
        "--effort-levels",
        args.effort_levels,
        "--seed",
        str(args.seed),
        "--fallback-vocab-size",
        str(args.fallback_vocab_size),
    ]
    if args.model_dir:
        argv.extend(["--model-dir", args.model_dir])
    if args.jsonl_input:
        argv.extend(["--jsonl-input", args.jsonl_input])
    if args.manifest_out:
        argv.extend(["--manifest-out", args.manifest_out])
    for ex in args.exclude_jsonl or []:
        argv.extend(["--exclude-jsonl", ex])
    if args.allow_fallback_tokenizer:
        argv.append("--allow-fallback-tokenizer")
    return prep_qad_data.main(argv)


def cmd_cache_teacher(args: argparse.Namespace) -> int:
    from .qad import cache_teacher_top64

    summary = cache_teacher_top64(
        src_dir=args.src,
        tokens_jsonl=args.tokens,
        out_path=args.out,
        top_k=args.top_k,
        batch_seqs=args.batch_seqs,
        shard_seqs=args.shard_seqs,
        kl_chunk_tokens=args.kl_chunk_tokens,
        chunk_experts=args.chunk_experts,
        max_seqs=args.max_seqs,
        device=args.device,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"cache-teacher complete: seqs={summary['num_sequences']} tokens={summary['total_tokens']:,} "
            f"shards={len(summary['shards'])} (computed={summary['computed_shards']}, "
            f"resumed={summary['resumed_skipped_shards']}) size={summary['total_bytes'] / (1 << 20):.1f} MiB"
        )
    return 0


def cmd_cache_teacher_hidden(args: argparse.Namespace) -> int:
    from .qad import cache_teacher_hidden_taps

    taps = tuple(int(x.strip()) for x in args.tap_visits.split(",") if x.strip()) if args.tap_visits else ()
    summary = cache_teacher_hidden_taps(
        src_dir=args.src,
        tokens_jsonl=args.tokens,
        out_path=args.out,
        tap_visits=taps,
        batch_seqs=args.batch_seqs,
        shard_seqs=args.shard_seqs,
        chunk_experts=args.chunk_experts,
        max_seqs=args.max_seqs,
        device=args.device,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"cache-teacher-hidden complete: seqs={summary['num_sequences']} tokens={summary['total_tokens']:,} "
            f"taps={summary['tap_visits']} shards={len(summary['shards'])} "
            f"(computed={summary['computed_shards']}, resumed={summary['resumed_skipped_shards']}) "
            f"size={summary['total_bytes'] / (1 << 30):.2f} GiB"
        )
    return 0


def cmd_train_qad(args: argparse.Namespace) -> int:
    from .qad import train_direct_ste_qad

    dflash_taps = _parse_int_csv(args.dflash_taps)
    summary = train_direct_ste_qad(
        base_pack_dir=args.base_pack,
        teacher_cache_path=args.teacher_cache,
        out_dir=args.out_dir,
        eval_teacher_cache=args.eval_teacher_cache,
        hidden_cache_path=args.hidden_cache,
        hidden_loss_weight=args.hidden_loss_weight,
        dflash_tap_weight=args.dflash_tap_weight,
        dflash_taps=dflash_taps,
        tv_weight=args.tv_weight,
        steps=args.steps,
        epochs=args.epochs,
        grad_accum_seqs=args.grad_accum_seqs,
        micro_batch_seqs=args.micro_batch_seqs,
        eval_batch_seqs=args.eval_batch_seqs,
        kl_chunk_tokens=args.kl_chunk_tokens,
        allow_tf32=args.tf32,
        lora_rank_t8=args.lora_rank_t8,
        lora_rank_t4=args.lora_rank_t4,
        lr_scale=args.lr_scale,
        lr_lora=args.lr_lora,
        lr_lora_t8=args.lr_lora_t8,
        lr_lora_t4=args.lr_lora_t4,
        lr_norm=args.lr_norm,
        eps_scale=args.eps_scale,
        eps_lora_t8=args.eps_lora_t8,
        eps_lora_t4=args.eps_lora_t4,
        eps_norm=args.eps_norm,
        wd_scale=args.wd_scale,
        wd_lora=args.wd_lora,
        beta1=args.beta1,
        beta2=args.beta2,
        warmup_frac=args.warmup_frac,
        min_lr_ratio=args.min_lr_ratio,
        grad_clip=args.grad_clip,
        boundary_weight=args.boundary_weight,
        norm_anchor_wd=args.norm_anchor_wd,
        train_norms=not args.no_train_norms,
        train_su=args.train_su,
        train_router=args.train_router,
        freeze_attn=args.freeze_attn,
        freeze_unembed=args.freeze_unembed,
        freeze_norms=args.freeze_norms,
        min_expert_tokens=args.min_expert_tokens,
        step3a_mode=args.step3a_mode,
        init_from=args.init_from,
        reset_unembed=args.reset_unembed,
        optim_kind=args.optim,
        use_checkpoint=not args.no_checkpoint,
        eval_every_steps=args.eval_every_steps,
        save_every_steps=args.save_every_steps,
        save_every_sec=args.save_every_sec,
        mirror_dir=args.mirror_dir,
        resume_path=args.resume,
        auto_resume=args.auto_resume,
        seed=args.seed,
        device=args.device,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"train-qad complete: steps={summary['steps_completed']} optim={summary['optimizer']} "
            f"params={summary['trainable_params']:,} loss={summary['initial_loss']}->{summary['final_loss']} "
            f"best_eval_kl={summary['best_eval_kl_nats']} peak_vram={summary['peak_vram_gb']:.2f} GB"
        )
    return 0


def cmd_export_qad(args: argparse.Namespace) -> int:
    from .qad import export_qad_hrnax_pack

    res = export_qad_hrnax_pack(
        base_pack_dir=args.base_pack,
        trainable_state_path=args.checkpoint,
        dst_dir=args.dst,
        max_shard_bytes=int(args.max_shard_gb * GIB),
        chunk_experts=args.chunk_experts,
        device=args.device,
        sealed_eval_npz=args.sealed_eval_npz,
        kl_chunk_tokens=args.kl_chunk_tokens,
        step3a_polish=args.step3a_polish,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for line in _format_budget_lines(res["verify"]["budget"]):
            print(line)
        se = res.get("sealed_eval")
        se_str = (
            f" | sealed_f64_kl={se['mean_kl_nats']:.6f} nats top1={se['top1_agreement_pct']:.2f}%"
            if se
            else ""
        )
        print(
            f"export-qad complete: baked_linears={res['baked_linears']} "
            f"updated_norms={res['updated_norms_and_router']} verify_ok={res['verify']['ok']}{se_str}"
        )
    return 0 if res["verify"]["ok"] else 1


def cmd_cache_dflash(args: argparse.Namespace) -> int:
    from .train_dflash2 import cache_hrnax_dflash_data

    taps = tuple(_parse_int_csv(args.target_layer_ids))
    sizes = tuple(_parse_int_csv(args.hot_vocab_sizes))
    summary = cache_hrnax_dflash_data(
        pack_dir=args.pack,
        tokens_jsonl=args.tokens,
        out_dir=args.out,
        target_layer_ids=taps,
        top_k=args.top_k,
        batch_seqs=args.batch_seqs,
        shard_seqs=args.shard_seqs,
        max_seqs=args.max_seqs,
        hot_vocab_sizes=sizes,
        hot_vocab_top_m=args.hot_vocab_top_m,
        hot_vocab_freq_weight=args.hot_vocab_freq_weight,
        hot_vocab_mass_weight=args.hot_vocab_mass_weight,
        min_hot_vocab_coverage=args.min_hot_vocab_coverage,
        ple_path=args.ple_path,
        model_family=args.model_family,
        device=args.device,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"cache-dflash complete: seqs={summary['num_sequences']} tokens={summary['total_tokens']:,} "
            f"shards={len(summary['shards'])} hot_vocabs={sorted(summary['hot_vocab_files'])}"
        )
    return 0


def cmd_build_hot_vocab(args: argparse.Namespace) -> int:
    from . import build_hot_vocab

    argv: List[str] = ["--output", args.output, "--size", str(args.size), "--model-family", args.model_family]
    if args.tokenizer:
        argv.extend(["--tokenizer", args.tokenizer])
    if args.from_zipf_perm:
        argv.extend(["--from-zipf-perm", args.from_zipf_perm])
    if args.corpus:
        argv.append("--corpus")
        argv.extend(args.corpus)
    if args.cache_dir:
        argv.extend(["--cache-dir", args.cache_dir])
    if args.target_mass_json:
        argv.extend(["--target-mass-json", args.target_mass_json])
    if args.valid_vocab is not None:
        argv.extend(["--valid-vocab", str(args.valid_vocab)])
    for rng in args.pin_range or []:
        argv.extend(["--pin-range", rng])
    if args.pin_bytes:
        argv.append("--pin-bytes")
    argv.extend(["--freq-weight", str(args.freq_weight), "--mass-weight", str(args.mass_weight), "--top-m", str(args.top_m)])
    if args.min_coverage is not None:
        argv.extend(["--min-coverage", str(args.min_coverage)])
    if args.report_out:
        argv.extend(["--report-out", args.report_out])
    if args.json:
        argv.append("--json")
    return int(build_hot_vocab.main(argv))


def cmd_train_dflash(args: argparse.Namespace) -> int:
    from .train_dflash2 import train_dflash2_qat

    summary = train_dflash2_qat(
        target_pack_dir=args.target_pack,
        init_drafter_dir=args.init_drafter,
        train_cache_dir=args.train_cache,
        out_dir=args.out_dir,
        dev_cache_dir=args.dev_cache,
        hot_vocab_path=args.hot_vocab,
        steps=args.steps,
        epochs=args.epochs,
        anchors_per_seq=args.anchors_per_seq,
        grad_accum_seqs=args.grad_accum_seqs,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        sel_weight=args.sel_weight,
        cal_weight=args.cal_weight,
        branch_cal_weight=args.branch_cal_weight,
        branch_conf_thresh=args.branch_conf_thresh,
        kl_weight=args.kl_weight,
        ce_weight=args.ce_weight,
        kl_temp=args.kl_temp,
        init_l2=args.init_l2,
        train_head_mode=args.train_head_mode,
        completion_only=not args.no_completion_only,
        max_cached_shards=args.max_cached_shards,
        eval_every_steps=args.eval_every_steps,
        save_every_steps=args.save_every_steps,
        save_milestone_steps=tuple(_parse_int_csv(args.save_milestones)) if args.save_milestones else (),
        mirror_dir=args.mirror_dir,
        seed=args.seed,
        device=args.device,
        json_out=args.json_out,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"train-dflash complete: steps={summary['total_steps']} head={summary['train_head_mode']} "
            f"best_tok_r={summary['best_tok_per_round']}"
        )
    return 0


def cmd_export_dflash(args: argparse.Namespace) -> int:
    from .train_dflash2 import export_dflash2_checkpoint

    res = export_dflash2_checkpoint(
        checkpoint_path=args.checkpoint,
        init_drafter_dir=args.init_drafter,
        dst_dir=args.dst,
        hot_vocab_path=args.hot_vocab,
        device=args.device,
        json_out=args.json_out,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"export-dflash complete: ok={res['ok']} tensors={res['tensor_count']} "
            f"delta={res['export_max_abs_delta']}"
        )
    return 0 if res["ok"] else 1


def cmd_verify_dflash(args: argparse.Namespace) -> int:
    from .train_dflash2 import verify_dflash2_dir

    res = verify_dflash2_dir(args.dir, require_hot_vocab=args.require_hot_vocab)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"verify-dflash: ok={res['ok']} tensors={res['tensor_count']}/{res['expected_count']} "
            f"hot_vocab={res['hot_vocab_len']}"
        )
    return 0 if res["ok"] else 1


def cmd_blend_dflash(args: argparse.Namespace) -> int:
    from .train_dflash2 import blend_dflash2_checkpoints

    res = blend_dflash2_checkpoints(
        shipped_dir=args.shipped,
        tuned_dir=args.tuned,
        alpha=args.alpha,
        dst_dir=args.dst,
        hot_vocab_path=args.hot_vocab,
        json_out=args.json_out,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"blend-dflash complete: ok={res['ok']} alpha={res['alpha']} "
            f"tensors={res['blended_tensors']} hot_vocab={res['hot_vocab_len']}"
        )
    return 0 if res["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tools.hrnax.cli", description="HR-NAX v1 offline PTQ toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    # inspect-budget
    pb = sub.add_parser("inspect-budget", help="Print exact hrnax-v1 / hrnax-v4 resident-byte accounting")
    pb.add_argument("--config", default=None, help="Directory with config.json (default: Inkling 2 Mini)")
    pb.add_argument("--preset", choices=("none", "speed-v1"), default="none", help="Preset layout (e.g. speed-v1)")
    pb.add_argument("--format-version", type=int, choices=(1, 4), default=None, help="Pack format version (1 or 4)")
    pb.add_argument("--t8-layers", default="", help="Comma-separated expert layers promoted to T8 (e.g. 20,21,22,23)")
    pb.add_argument("--t8-down-layers", default="", help="Comma-separated expert layers with down_proj-only T8")
    pb.add_argument("--attn-t4-layers", default="", help="Comma-separated attention layers quantized to T4 (v4)")
    pb.add_argument("--head-tier", choices=("t8", "zipf_t8_t4"), default="t8", help="Unembed head tier (v4)")
    pb.add_argument("--head-t8-rows", type=int, default=None, help="Hot T8 rows in Zipf head")
    pb.add_argument("--zipf-head-t8", type=int, default=None, help="Alias for --head-t8-rows (e.g. 16384)")
    pb.add_argument("--block-size", type=int, default=None, help="Optional block size ablation (e.g. 128)")
    pb.add_argument("--int8-embed", action="store_true", help="Enable non-rotated block-128 INT8 embed (HR-O8)")
    pb.add_argument("--json", action="store_true", help="Emit JSON output")
    pb.set_defaults(func=cmd_inspect_budget)

    # convert-v4 (pure-stdlib v1 -> v4 pack converter)
    pc4 = sub.add_parser("convert-v4", help="Convert an hrnax-v1 pack to hrnax-v4 (pure Python stdlib)")
    pc4.add_argument("--src", required=True, help="Source hrnax-v1 pack directory")
    pc4.add_argument("--dst", required=True, help="Output hrnax-v4 pack directory")
    pc4.add_argument("--attn-t4-layers", default="", help="Comma-separated attention layers quantized to T4")
    pc4.add_argument("--head-tier", choices=("t8", "zipf_t8_t4"), default="zipf_t8_t4", help="Unembed head tier")
    pc4.add_argument("--head-t8-rows", type=int, default=None, help="Hot T8 rows in Zipf head")
    pc4.add_argument("--zipf-head-t8", type=int, default=None, help="Alias for --head-t8-rows")
    pc4.add_argument("--max-shard-gb", type=float, default=5.0, help="Max safetensors shard size in GiB")
    pc4.add_argument("--json-out", default=None, help="Optional JSON output path")
    pc4.add_argument("--json", action="store_true", help="Emit JSON output")
    pc4.set_defaults(func=cmd_convert_v4)

    # verify-pack
    pv = sub.add_parser("verify-pack", help="Verify an hrnax-v1 / hrnax-v4 pack directory")
    pv.add_argument("--pack", required=True, help="Path to hrnax pack directory")
    pv.add_argument("--json", action="store_true", help="Emit JSON output")
    pv.set_defaults(func=cmd_verify_pack)

    # quantize
    pq = sub.add_parser("quantize", help="Calibrate, quantize, write, and verify an hrnax-v1 or hrnax-v4 pack")
    pq.add_argument("--src", required=True, help="Source native Inkling 2 checkpoint directory")
    pq.add_argument("--dst", required=True, help="Output hrnax pack directory")
    pq.add_argument("--preset", choices=("none", "speed-v1"), default="none", help="Quantization preset (e.g. speed-v1)")
    pq.add_argument("--format-version", type=int, choices=(1, 4), default=None, help="Pack format version (1 or 4)")
    pq.add_argument("--calib-tokens", default=None, help="Optional JSONL of calibration token IDs")
    pq.add_argument("--calib-seqs", type=int, default=8, help="Number of calibration sequences")
    pq.add_argument("--seq-len", type=int, default=32, help="Tokens per calibration sequence")
    pq.add_argument("--batch-seqs", type=int, default=64, help="Sequences per visit-by-visit macro-batch")
    pq.add_argument("--skip-calibration", action="store_true", help="Skip Hessian capture (RTN only)")
    pq.add_argument("--t8-layers", default="", help="Comma-separated expert layers promoted to T8 (e.g. 20,21,22,23)")
    pq.add_argument("--t8-down-layers", default="", help="Comma-separated expert layers with down_proj-only T8")
    pq.add_argument("--attn-t4-layers", default="", help="Comma-separated attention layers quantized to T4 (v4)")
    pq.add_argument("--head-tier", choices=("t8", "zipf_t8_t4"), default="t8", help="Unembed head tier (v4)")
    pq.add_argument("--head-t8-rows", type=int, default=None, help="Hot T8 rows in Zipf head")
    pq.add_argument("--zipf-head-t8", type=int, default=None, help="Alias for --head-t8-rows (e.g. 16384)")
    pq.add_argument("--block-size", type=int, default=None, help="Optional block size ablation (e.g. 128)")
    pq.add_argument("--int8-embed", action="store_true", help="Non-rotated block-128 INT8 embed (HR-O8)")
    pq.add_argument("--smooth-alpha", type=float, default=0.5, help="SmoothQuant alpha (0.0 = signs only)")
    pq.add_argument("--damp", type=float, default=0.01, help="GPTQ Hessian damping fraction")
    pq.add_argument("--no-gptq", action="store_true", help="Disable GPTQ error diffusion (clipped RTN)")
    pq.add_argument("--no-refit", action="store_true", help="Disable outer scale-refit pass")
    pq.add_argument("--cd-iters", type=int, default=0, help="Hessian-aware coordinate-descent rounding sweeps after GPTQ")
    pq.add_argument("--gha-iters", type=int, default=0, help="Greedy Hadamard Alignment (GHA) sign search rounds for T4 hrq_su")
    pq.add_argument("--sequential", action="store_true", help="3-stage error-compensated sequential PTQ (prelude -> 3x loop -> tail)")
    pq.add_argument("--loop-refit", action="store_true", help="Re-calibrate & re-quantize looped core using quantized 3-pass activations")
    pq.add_argument("--clip-steps", type=int, default=None, help="Override clip-ratio search grid steps")
    pq.add_argument("--chunk-experts", type=int, default=32, help="Experts dequantized per chunk")
    pq.add_argument("--min-expert-hits", type=int, default=64, help="Shrinkage threshold for per-expert Hessians")
    pq.add_argument("--max-shard-gb", type=float, default=5.0, help="Max safetensors shard size in GiB")
    pq.add_argument("--sign-seed", type=int, default=DEFAULT_SIGN_SEED, help="SplitMix64 sign seed")
    pq.add_argument("--backend", choices=("auto", "numpy", "torch"), default="auto")
    pq.add_argument("--device", default="cuda", help="PyTorch device when backend=torch/auto")
    pq.add_argument("--seed", type=int, default=0xCA11_B001, help="Synthetic calib token PRNG seed")
    pq.add_argument("--json-out", default=None, help="Optional path to write full JSON summary")
    pq.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    pq.set_defaults(func=cmd_quantize)

    # eval-kl
    pe = sub.add_parser("eval-kl", help="Evaluate per-expert routed error and whole-model KL")
    pe.add_argument("--src", required=True, help="Source native Inkling 2 checkpoint directory")
    pe.add_argument("--pack", required=True, help="Quantized hrnax-v1 pack directory")
    pe.add_argument("--eval-tokens", default=None, help="Optional JSONL of held-out eval token IDs")
    pe.add_argument("--eval-seqs", type=int, default=8, help="Number of eval sequences")
    pe.add_argument("--seq-len", type=int, default=32, help="Tokens per eval sequence")
    pe.add_argument("--batch-seqs", type=int, default=64, help="Sequences per visit-by-visit macro-batch")
    pe.add_argument("--chunk-experts", type=int, default=32, help="Experts dequantized per chunk")
    pe.add_argument("--backend", choices=("auto", "numpy", "torch"), default="auto")
    pe.add_argument("--device", default="cuda", help="PyTorch device when backend=torch/auto")
    pe.add_argument("--seed", type=int, default=0xE7A1_0001, help="Synthetic eval token PRNG seed")
    pe.add_argument(
        "--save-teacher-top64",
        default=None,
        help="Optional .npz path to save original teacher top-64 log-probs + tail mass for H2 reuse",
    )
    pe.add_argument("--json-out", default=None, help="Optional path to write JSON eval report")
    pe.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    pe.set_defaults(func=cmd_eval_kl)

    # prep-qad-data
    ppq = sub.add_parser("prep-qad-data", help="Build 6-domain QAD dataset with strict SHA-256 disjointness")
    ppq.add_argument("--model-dir", default=None, help="Local native Inkling 2 Mini checkpoint directory")
    ppq.add_argument("--jsonl-input", default=None, help="Optional local JSONL instead of public HF datasets")
    ppq.add_argument("--out", default="qad_train_2048.jsonl", help="Output QAD training JSONL path")
    ppq.add_argument("--manifest-out", default=None, help="Optional output manifest JSON path")
    ppq.add_argument(
        "--exclude-jsonl",
        action="append",
        default=[],
        help="Path(s) to exclude via SHA-256 (sealed_256.jsonl, calib_512.jsonl, fixtures/prompts/ei-v1.json)",
    )
    ppq.add_argument("--num-seqs", type=int, default=2048, help="Number of QAD sequences")
    ppq.add_argument("--seq-len", type=int, default=1024, help="Max tokens per sequence")
    ppq.add_argument("--min-tokens", type=int, default=512, help="Min tokens per sequence")
    ppq.add_argument("--effort-levels", default="0.0,0.25,0.5,0.75,0.99", help="Comma-separated reasoning_effort values")
    ppq.add_argument("--seed", type=int, default=20261126, help="Deterministic shuffle seed")
    ppq.add_argument("--allow-fallback-tokenizer", action="store_true", help="Offline unit-test fallback tokenizer")
    ppq.add_argument("--fallback-vocab-size", type=int, default=500)
    ppq.set_defaults(func=cmd_prep_qad_data)

    # cache-teacher (Stage 1)
    pct = sub.add_parser("cache-teacher", help="Stage 1: Cache offline top-64 teacher logits via FastInkling2GPU")
    pct.add_argument("--src", required=True, help="Source native Inkling 2 checkpoint directory")
    pct.add_argument("--tokens", required=True, help="Input token JSONL (e.g. qad_train_2048.jsonl)")
    pct.add_argument("--out", required=True, help="Output shard directory (resumable) or single .npz file")
    pct.add_argument("--top-k", type=int, default=64, help="Top-K teacher logits to cache per token")
    pct.add_argument("--batch-seqs", type=int, default=32, help="Sequences per GPU macro-batch")
    pct.add_argument("--shard-seqs", type=int, default=128, help="Sequences per resumable shard")
    pct.add_argument("--kl-chunk-tokens", type=int, default=256, help="Tokens per GPU unembed chunk")
    pct.add_argument("--chunk-experts", type=int, default=32, help="Experts dequantized per chunk")
    pct.add_argument("--max-seqs", type=int, default=None, help="Optional cap on sequences")
    pct.add_argument("--device", default="cuda", help="PyTorch device (cuda or cpu)")
    pct.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    pct.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    pct.set_defaults(func=cmd_cache_teacher)

    # cache-teacher-hidden (Stage 1b: optional hidden-state taps)
    pch = sub.add_parser("cache-teacher-hidden", help="Stage 1b: Cache FP16 teacher hidden taps without unembed")
    pch.add_argument("--src", required=True, help="Source native Inkling 2 checkpoint directory")
    pch.add_argument("--tokens", required=True, help="Input token JSONL (must match cache-teacher)")
    pch.add_argument("--out", required=True, help="Output shard directory (resumable) or single .npz file")
    pch.add_argument("--tap-visits", default="17,41", help="Comma-separated visit indices to tap in addition to h_final")
    pch.add_argument("--batch-seqs", type=int, default=32, help="Sequences per GPU macro-batch")
    pch.add_argument("--shard-seqs", type=int, default=128, help="Sequences per resumable shard")
    pch.add_argument("--chunk-experts", type=int, default=32, help="Experts dequantized per chunk")
    pch.add_argument("--max-seqs", type=int, default=None, help="Optional cap on sequences")
    pch.add_argument("--device", default="cuda", help="PyTorch device (cuda or cpu)")
    pch.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    pch.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    pch.set_defaults(func=cmd_cache_teacher_hidden)

    # train-qad (Stage 2)
    ptq = sub.add_parser("train-qad", help="Stage 2: Direct-STE Scale + LoRA QAD with zero bake-in loss")
    ptq.add_argument("--base-pack", required=True, help="Base PTQ hrnax-v1 pack directory (e.g. Candidate A)")
    ptq.add_argument("--teacher-cache", required=True, help="Stage 1 top-64 teacher cache directory or .npz")
    ptq.add_argument("--out-dir", required=True, help="Output directory for checkpoints & train log")
    ptq.add_argument("--eval-teacher-cache", default=None, help="Optional sealed_256_teacher_top64.npz for live eval")
    ptq.add_argument("--hidden-cache", default=None, help="Optional Stage 1b hidden-state tap cache directory or .npz")
    ptq.add_argument("--hidden-loss-weight", type=float, default=0.0, help="Weight on multi-visit hidden-state relative MSE")
    ptq.add_argument("--dflash-tap-weight", type=float, default=0.0, help="Extra relative MSE weight on DFlash2 tap visits")
    ptq.add_argument("--dflash-taps", default="4,22,40,47", help="Comma-separated 0-based DFlash2 tap visit indices")
    ptq.add_argument("--min-expert-tokens", type=int, default=0, help="Masked-Sparse expert gate tau (0 disables masking)")
    ptq.add_argument("--step3a-mode", action="store_true", help="Step 3A continuous-only polish (lora_rank=0, frozen attn/unembed/su/router)")
    ptq.add_argument("--tv-weight", type=float, default=0.0, help="Weight on logit Total Variation loss alongside KL")
    ptq.add_argument("--steps", type=int, default=None, help="Explicit optimizer steps (overrides --epochs)")
    ptq.add_argument("--epochs", type=float, default=1.0, help="Epochs over teacher cache when --steps is unset")
    ptq.add_argument("--grad-accum-seqs", type=int, default=8, help="Total sequences accumulated per optimizer step")
    ptq.add_argument(
        "--micro-batch-seqs",
        type=int,
        default=1,
        help="Sequences packed per forward/backward microbatch (e.g. 4 or 8 on A100-80GB for 4-8x speedup)",
    )
    ptq.add_argument("--eval-batch-seqs", type=int, default=8, help="Sequences per live sealed eval batch")
    ptq.add_argument("--kl-chunk-tokens", type=int, default=128, help="Unembed backward chunk size")
    ptq.add_argument("--tf32", action="store_true", help="Enable TF32 CUDA matmuls during training (eval remains strict FP32/FP64)")
    ptq.add_argument("--lora-rank-t8", type=int, default=16, help="LoRA rank for T8 attention/unembed")
    ptq.add_argument("--lora-rank-t4", type=int, default=8, help="LoRA rank for T4 routed experts")
    ptq.add_argument("--lr-scale", type=float, default=3e-4, help="Peak LR for per-row hrq_s scales")
    ptq.add_argument("--lr-lora", type=float, default=1e-4, help="Default peak LR for LoRA adapters")
    ptq.add_argument("--lr-lora-t8", type=float, default=None, help="Optional override peak LR for T8 LoRA (attn/unembed)")
    ptq.add_argument("--lr-lora-t4", type=float, default=None, help="Optional override peak LR for T4 LoRA (routed experts)")
    ptq.add_argument("--lr-norm", type=float, default=3e-5, help="Peak LR for plain trunk norms")
    ptq.add_argument("--eps-scale", type=float, default=1e-8, help="AdamW eps for scale group (signal-to-noise gate)")
    ptq.add_argument("--eps-lora-t8", type=float, default=1e-8, help="AdamW eps for T8 LoRA group")
    ptq.add_argument("--eps-lora-t4", type=float, default=1e-8, help="AdamW eps for T4 LoRA group")
    ptq.add_argument("--eps-norm", type=float, default=1e-8, help="AdamW eps for norm group")
    ptq.add_argument("--wd-scale", type=float, default=0.0, help="AdamW decoupled weight decay on log_scale_params")
    ptq.add_argument("--wd-lora", type=float, default=0.0, help="AdamW decoupled weight decay on LoRA params")
    ptq.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1")
    ptq.add_argument("--beta2", type=float, default=0.999, help="AdamW beta2")
    ptq.add_argument("--warmup-frac", type=float, default=0.05, help="Linear warmup fraction of total steps")
    ptq.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine final LR ratio")
    ptq.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient norm clip")
    ptq.add_argument("--boundary-weight", type=float, default=3.0, help="Loss multiplier on 6 Inkling special tokens")
    ptq.add_argument("--norm-anchor-wd", type=float, default=1e-4, help="Gentle L2 anchor keeping norms near base")
    ptq.add_argument("--no-train-norms", action="store_true", help="Freeze plain trunk norms")
    ptq.add_argument("--freeze-attn", action="store_true", help="Freeze all T8 attention scales and LoRA adapters")
    ptq.add_argument("--freeze-unembed", action="store_true", help="Freeze T8 unembed scales and LoRA adapters")
    ptq.add_argument("--freeze-norms", action="store_true", help="Freeze plain trunk norms while preserving checkpoint export")
    ptq.add_argument("--init-from", default=None, help="Initialize trainable weights from a prior checkpoint (fresh step 0)")
    ptq.add_argument("--reset-unembed", action="store_true", help="Reset unembed scale & LoRA to base after --init-from")
    ptq.add_argument("--train-su", action="store_true", help="Also train hrq_su pre-rotation vectors (default OFF)")
    ptq.add_argument("--train-router", action="store_true", help="Also train mlp.gate.weight router (default OFF)")
    ptq.add_argument("--optim", choices=("auto", "adamw", "adamw8bit", "adamw_fused"), default="auto")
    ptq.add_argument("--no-checkpoint", action="store_true", help="Disable per-visit gradient checkpointing")
    ptq.add_argument("--eval-every-steps", type=int, default=250, help="Sealed eval cadence in steps")
    ptq.add_argument("--save-every-steps", type=int, default=100, help="Checkpoint cadence in steps")
    ptq.add_argument("--save-every-sec", type=float, default=600.0, help="Time-based checkpoint cadence (sec)")
    ptq.add_argument("--mirror-dir", default=None, help="Optional Drive directory to mirror checkpoints & train_log.jsonl")
    ptq.add_argument("--resume", default=None, help="Explicit trainable_state.pt checkpoint to resume from")
    ptq.add_argument("--auto-resume", action="store_true", help="Auto-resume from out_dir/trainable_state.pt if present")
    ptq.add_argument("--seed", type=int, default=20261126, help="Deterministic seed")
    ptq.add_argument("--device", default="cuda", help="PyTorch device (cuda or cpu)")
    ptq.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    ptq.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    ptq.set_defaults(func=cmd_train_qad)

    # export-qad (Stage 3)
    peq = sub.add_parser("export-qad", help="Stage 3: Bit-exact export of Direct-STE QAD checkpoint to hrnax-v1")
    peq.add_argument("--base-pack", required=True, help="Base PTQ hrnax-v1 pack directory")
    peq.add_argument("--checkpoint", required=True, help="Trained checkpoint (best_trainable_state.pt)")
    peq.add_argument("--dst", required=True, help="Output verified hrnax-v1 pack directory")
    peq.add_argument("--max-shard-gb", type=float, default=5.0, help="Max safetensors shard size in GiB")
    peq.add_argument("--chunk-experts", type=int, default=32, help="Experts baked per chunk")
    peq.add_argument("--device", default="cpu", help="Device for baking & optional sealed eval (cpu or cuda)")
    peq.add_argument("--sealed-eval-npz", default=None, help="Optional sealed_256_teacher_top64.npz for exact f64 eval")
    peq.add_argument("--kl-chunk-tokens", type=int, default=256, help="Unembed chunk tokens for sealed eval")
    peq.add_argument("--step3a-polish", action="store_true", help="Record Step 3A 0-flip polish provenance & verify bit-exact bake-in")
    peq.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    peq.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    peq.set_defaults(func=cmd_export_qad)

    # sensitivity (Q1 exact 24-layer T8 Pareto sweep)
    ps = sub.add_parser("sensitivity", help="Exact per-layer T8 sensitivity map & greedy Pareto curve")
    ps.add_argument("--src", required=True, help="Source native Inkling 2 checkpoint directory")
    ps.add_argument("--pack", required=True, help="Base Cand A hrnax-v1 pack directory")
    ps.add_argument("--eval-tokens", required=True, help="Held-out eval token JSONL (e.g. sealed_256.jsonl)")
    ps.add_argument("--eval-seqs", type=int, default=128, help="Number of eval sequences")
    ps.add_argument("--seq-len", type=int, default=512, help="Max tokens per eval sequence")
    ps.add_argument("--max-greedy-k", type=int, default=6, help="Max cumulative top-k T8 layers to evaluate")
    ps.add_argument("--top-k", type=int, default=64, help="Top-K teacher logits for KL scoring")
    ps.add_argument("--batch-seqs", type=int, default=32, help="Sequences per GPU macro-batch")
    ps.add_argument("--chunk-experts", type=int, default=32, help="Experts dequantized per chunk")
    ps.add_argument("--kl-chunk-tokens", type=int, default=256, help="Tokens per GPU unembed chunk")
    ps.add_argument("--tap-visits", default=None, help="Optional comma-separated 0-based visit tap indices")
    ps.add_argument("--no-down-only", action="store_true", help="Skip down_proj-only T8 sensitivity sweep")
    ps.add_argument("--device", default="cuda", help="PyTorch device (cuda or cpu)")
    ps.add_argument("--seed", type=int, default=0xE7A1_0001)
    ps.add_argument("--json-out", default=None, help="Optional JSON output path")
    ps.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    ps.set_defaults(func=cmd_sensitivity)

    # gen-rollouts (Q1 on-policy thinking-trace generator)
    pg = sub.add_parser("gen-rollouts", help="Generate on-policy native Inkling 2 thinking rollouts")
    pg.add_argument("--src", required=True, help="Source native Inkling 2 checkpoint directory")
    pg.add_argument("--out", required=True, help="Output JSONL path (resumable)")
    pg.add_argument("--num-seqs", type=int, default=512, help="Total output sequences")
    pg.add_argument("--raw-code-frac", type=float, default=0.20, help="Fraction of raw-code passthrough seqs")
    pg.add_argument("--raw-code-jsonl", default=None, help="Optional qad_train JSONL to draw raw_code seqs from")
    pg.add_argument("--prompts-jsonl", default=None, help="Optional local prompts JSONL instead of HF streaming")
    pg.add_argument("--max-new-tokens", type=int, default=384, help="Max generated tokens per prompt")
    pg.add_argument("--seq-len", type=int, default=1024, help="Max total tokens per sequence")
    pg.add_argument("--batch-seqs", type=int, default=32, help="Batch size for KV-cached rollout generation")
    pg.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (0 = greedy)")
    pg.add_argument("--top-p", type=float, default=0.95, help="Nucleus top-p")
    pg.add_argument("--effort-levels", default="0.0,0.25,0.5,0.75,0.99", help="Comma-separated reasoning_effort values")
    pg.add_argument("--exclude-jsonl", action="append", default=[], help="SHA-256 exclusion JSONL/ei-v1 files")
    pg.add_argument("--manifest-out", default=None, help="Optional JSON manifest output path")
    pg.add_argument("--allow-fallback-tokenizer", action="store_true", help="Offline unit-test fallback tokenizer")
    pg.add_argument("--chunk-experts", type=int, default=32)
    pg.add_argument("--seed", type=int, default=20261126)
    pg.add_argument("--device", default="cuda")
    pg.add_argument("--json", action="store_true")
    pg.set_defaults(func=cmd_gen_rollouts)

    # cache-dflash (DFlash2 Stage 1)
    pcd = sub.add_parser("cache-dflash", help="Cache HR-NAX trunk taps + top-K target logits for DFlash2")
    pcd.add_argument("--pack", required=True, help="Target HR-NAX pack directory")
    pcd.add_argument("--tokens", required=True, help="Input token JSONL")
    pcd.add_argument("--out", required=True, help="Output shard cache directory")
    pcd.add_argument("--target-layer-ids", default="5,23,41,48", help="DFlash2 target_layer_ids")
    pcd.add_argument("--top-k", type=int, default=32, help="Top-K target logits per token")
    pcd.add_argument("--batch-seqs", type=int, default=8)
    pcd.add_argument("--shard-seqs", type=int, default=64)
    pcd.add_argument("--max-seqs", type=int, default=None)
    pcd.add_argument("--hot-vocab-sizes", default="32768,65536")
    pcd.add_argument("--hot-vocab-top-m", type=int, default=8, help="Top-M target logits aggregated for on-policy hot_vocab")
    pcd.add_argument("--hot-vocab-freq-weight", type=float, default=0.5)
    pcd.add_argument("--hot-vocab-mass-weight", type=float, default=0.5)
    pcd.add_argument("--min-hot-vocab-coverage", type=float, default=0.996)
    pcd.add_argument("--ple-path", default=None, help="Optional standalone Qwen4 PLE safetensors (q8 or bf16)")
    pcd.add_argument("--model-family", choices=("auto", "inkling2", "qwen4"), default="auto")
    pcd.add_argument("--device", default="cuda")
    pcd.add_argument("--json-out", default=None)
    pcd.add_argument("--json", action="store_true")
    pcd.set_defaults(func=cmd_cache_dflash)

    # build-hot-vocab (DFlash2 Stage 1 on-policy hot_vocab_65536.json builder + verifier)
    pbhv = sub.add_parser("build-hot-vocab", help="Build & verify on-policy hot_vocab_65536.json (>= 99.6%% target mass)")
    pbhv.add_argument("--tokenizer", default=None, help="Path to tokenizer.json or model directory")
    pbhv.add_argument("--model-family", choices=("auto", "inkling2", "qwen4"), default="auto")
    pbhv.add_argument("--from-zipf-perm", default=None, help="Optional hrnax pack dir with hrq_vocab_perm")
    pbhv.add_argument("--corpus", nargs="+", default=None, help="Calibration/rollout JSONL or text files")
    pbhv.add_argument("--cache-dir", default=None, help="Stage-1 tap/logit cache directory (`shard_*.npz`)")
    pbhv.add_argument("--target-mass-json", default=None, help="JSON with on-policy top-8 target mass stats")
    pbhv.add_argument("--output", "-o", required=True, help="Output hot_vocab.json path")
    pbhv.add_argument("--size", "-n", type=int, default=65536)
    pbhv.add_argument("--valid-vocab", type=int, default=None)
    pbhv.add_argument("--pin-range", action="append", default=[])
    pbhv.add_argument("--pin-bytes", action="store_true", help="Pin 0..256 byte tokens + Inkling special tokens")
    pbhv.add_argument("--freq-weight", type=float, default=0.5)
    pbhv.add_argument("--mass-weight", type=float, default=0.5)
    pbhv.add_argument("--top-m", type=int, default=8)
    pbhv.add_argument("--min-coverage", type=float, default=None, help="Minimum target probability mass gate (e.g. 0.996)")
    pbhv.add_argument("--report-out", default=None)
    pbhv.add_argument("--json", action="store_true")
    pbhv.set_defaults(func=cmd_build_hot_vocab)

    # train-dflash (DFlash2 Stage 2)
    ptd = sub.add_parser("train-dflash", help="Fine-tune DFlash2 under per-row INT8-STE + served Q4-STE draft head")
    ptd.add_argument("--target-pack", required=True, help="Target HR-NAX pack directory (for embed & head)")
    ptd.add_argument("--init-drafter", required=True, help="Initial DFlash2 checkpoint directory")
    ptd.add_argument("--train-cache", required=True, help="Stage 1 train tap/logit cache directory")
    ptd.add_argument("--out-dir", required=True, help="Output directory for checkpoints and logs")
    ptd.add_argument("--dev-cache", default=None, help="Optional Stage 1 dev tap/logit cache directory")
    ptd.add_argument("--hot-vocab", default=None, help="Optional hot_vocab.json for served Q4-STE training & dev eval")
    ptd.add_argument("--train-head-mode", choices=("auto", "hot_q4", "full"), default="auto", help="Draft head in training forward/loss")
    ptd.add_argument("--steps", type=int, default=None)
    ptd.add_argument("--epochs", type=float, default=1.0)
    ptd.add_argument("--anchors-per-seq", type=int, default=16)
    ptd.add_argument("--grad-accum-seqs", type=int, default=8)
    ptd.add_argument("--lr", type=float, default=1e-5)
    ptd.add_argument("--warmup-steps", type=int, default=None, help="Explicit LR warmup steps (e.g. 100 for v3)")
    ptd.add_argument("--weight-decay", type=float, default=0.01)
    ptd.add_argument("--ema-decay", type=float, default=0.995)
    ptd.add_argument("--sel-weight", type=float, default=0.25)
    ptd.add_argument("--cal-weight", type=float, default=0.0)
    ptd.add_argument("--branch-cal-weight", type=float, default=0.0, help="Joint BF16 candidate_selector branch-calibration loss weight")
    ptd.add_argument("--branch-conf-thresh", type=float, default=0.70, help="Target confidence threshold for branch sharpness hinge")
    ptd.add_argument("--kl-weight", type=float, default=0.7)
    ptd.add_argument("--ce-weight", type=float, default=0.3)
    ptd.add_argument("--kl-temp", type=float, default=1.0, help="Forward KL distillation temperature (e.g. 0.9 or 1.0)")
    ptd.add_argument("--init-l2", type=float, default=0.0)
    ptd.add_argument("--no-completion-only", action="store_true", help="Sample anchors across prompts as well as completions")
    ptd.add_argument("--max-cached-shards", type=int, default=32)
    ptd.add_argument("--eval-every-steps", type=int, default=100)
    ptd.add_argument("--save-every-steps", type=int, default=100)
    ptd.add_argument("--save-milestones", default="", help="Optional comma-separated milestone steps (e.g. 250,500,750,1000)")
    ptd.add_argument("--mirror-dir", default=None)
    ptd.add_argument("--seed", type=int, default=20261130)
    ptd.add_argument("--device", default="cuda")
    ptd.add_argument("--json-out", default=None)
    ptd.add_argument("--json", action="store_true")
    ptd.set_defaults(func=cmd_train_dflash)

    # gen-rollouts-server (on-policy thinking/agentic rollouts via live hivengine HTTP server)
    pgr = sub.add_parser("gen-rollouts-server", help="Collect balanced on-policy rollouts via hivengine /v1/completions")
    pgr.add_argument("--server-url", required=True, help="Base URL of running hivengine server (e.g. http://127.0.0.1:18661)")
    pgr.add_argument("--model-dir", required=True, help="Tokenizer/pack directory with tokenizer.json + chat_template.jinja")
    pgr.add_argument("--out", required=True, help="Output train JSONL path")
    pgr.add_argument(
        "--preset",
        choices=("v2", "v3", "qwen4-60-40"),
        default="v2",
        help="Rollout prompt mix preset (v3 = Inkling 35/30/20/15; qwen4-60-40 = Qwen4 60%% non-thinking / 40%% thinking)",
    )
    pgr.add_argument("--num-seqs", type=int, default=None, help="Total sequences (default: 5000 for v3, 1152 for v2)")
    pgr.add_argument("--raw-code-frac", type=float, default=0.15)
    pgr.add_argument("--max-new-tokens", type=int, default=None, help="Max new tokens per rollout (default: 1024 for v3, 512 for v2)")
    pgr.add_argument("--seq-len", type=int, default=None, help="Max total sequence length (default: 4096 for v3, 1024 for v2)")
    pgr.add_argument("--concurrency", type=int, default=2)
    pgr.add_argument("--temperature", type=float, default=None, help="Sampling temperature (default: 0.9 for v3, 0.8 for v2)")
    pgr.add_argument("--top-p", type=float, default=0.95)
    pgr.add_argument("--greedy-frac", type=float, default=None, help="Fraction of greedy T=0.0 rollouts (default: 0.20 for v3)")
    pgr.add_argument("--effort-levels", default="0.0,0.25,0.5,0.75,0.99")
    pgr.add_argument("--exclude-jsonl", action="append", default=[], help="SHA-256 exclusion JSONL/ei-v1/sealed_256 files")
    pgr.add_argument("--exclude-w4", action="store_true", help="Exclude built-in W4 prompts (enabled automatically on --preset v3)")
    pgr.add_argument("--no-exclude-w4", action="store_true", help="Disable automatic W4 prompt exclusion")
    pgr.add_argument("--offline-only", action="store_true", help="Never access network/HF; use local/built-in prompts only")
    pgr.add_argument("--raw-code-jsonl", default=None)
    pgr.add_argument("--prompts-jsonl", default=None)
    pgr.add_argument("--dev-out", default=None, help="Optional dev JSONL output from stratified split")
    pgr.add_argument("--dev-seqs", type=int, default=None, help="Dev sequences to hold out (default: 500 for v3 with --dev-out, 0 for v2)")
    pgr.add_argument("--manifest-out", default=None)
    pgr.add_argument("--model", default=None)
    pgr.add_argument("--allow-fallback-tokenizer", action="store_true")
    pgr.add_argument("--seed", type=int, default=20261201)
    pgr.add_argument("--json", action="store_true")
    pgr.set_defaults(func=cmd_gen_rollouts_server)

    # export-dflash (DFlash2 Stage 3)
    ped = sub.add_parser("export-dflash", help="Export trained DFlash2 EMA checkpoint to BF16 safetensors")
    ped.add_argument("--checkpoint", required=True, help="Trained best_dflash2_state.pt checkpoint")
    ped.add_argument("--init-drafter", required=True, help="Source DFlash2 dir (for config.json)")
    ped.add_argument("--dst", required=True, help="Output dflash2/ directory")
    ped.add_argument("--hot-vocab", default=None, help="Optional hot_vocab.json to bundle")
    ped.add_argument("--device", default="cpu")
    ped.add_argument("--json-out", default=None)
    ped.add_argument("--json", action="store_true")
    ped.set_defaults(func=cmd_export_dflash)

    # verify-dflash
    pvd = sub.add_parser("verify-dflash", help="Verify DFlash2 model.safetensors + optional hot_vocab.json")
    pvd.add_argument("--dir", required=True, help="DFlash2 directory")
    pvd.add_argument("--require-hot-vocab", action="store_true")
    pvd.add_argument("--json", action="store_true")
    pvd.set_defaults(func=cmd_verify_dflash)

    # blend-dflash
    pbd = sub.add_parser("blend-dflash", help="Linearly blend shipped and tuned BF16 DFlash2 checkpoints")
    pbd.add_argument("--shipped", required=True, help="Shipped BF16 DFlash2 directory")
    pbd.add_argument("--tuned", required=True, help="Tuned BF16 DFlash2 directory")
    pbd.add_argument("--alpha", type=float, required=True, help="Blend factor: shipped + alpha * (tuned - shipped)")
    pbd.add_argument("--dst", required=True, help="Output blended dflash2/ directory")
    pbd.add_argument("--hot-vocab", default=None, help="Optional hot_vocab.json to bundle")
    pbd.add_argument("--json-out", default=None)
    pbd.add_argument("--json", action="store_true")
    pbd.set_defaults(func=cmd_blend_dflash)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
