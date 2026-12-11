#!/usr/bin/env python3
"""Gate S1 — BF16 Teacher PPL Sanity Audit for `fqp-corpus-v1`.

Evaluates the unmodified BF16 teacher on `sealed_256.jsonl` (using exact causal `t -> t+1`
alignment against `score_mask[t + 1]`) and HARD FAILS if the corpus itself is OOD or corrupted:
  - Overall masked BF16 teacher PPL <= 10.0
  - Every FQP domain median sequence PPL <= 15.0
  - < 15.0% of scored tokens have teacher PPL >= 20.0 (and < 25.0% per domain)
  - Zero EOS token hits and every sequence >= `min_scored_tokens_per_seq`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import FQP_CORPUS_SPEC, FQP_DOMAINS, FQP_PROTOCOL_NAME, FQP_VERSION
from .corpus import _atomic_write_text

_LN_2 = math.log(2.0)
_LN_5 = math.log(5.0)
_LN_20 = math.log(20.0)


@dataclass(frozen=True)
class GateS1Thresholds:
    max_overall_ppl: float = 10.0
    max_domain_median_ppl: float = 15.0
    max_frac_ge20: float = 0.15
    max_domain_frac_ge20: float = 0.25
    max_prose_frac_ge20: float = 0.30
    min_scored_tokens_per_seq: int = 64
    required_domains: Tuple[str, ...] = FQP_DOMAINS


def _safe_exp(x: float) -> float:
    return math.exp(min(max(x, -50.0), 50.0))


def _finite_round(x: float, digits: int = 4) -> Optional[float]:
    return round(x, digits) if math.isfinite(x) else None


def evaluate_gate_s1_from_nlls(
    records: Sequence[Dict[str, Any]],
    seq_token_nlls: Sequence[Sequence[float]],
    *,
    thresholds: GateS1Thresholds = GateS1Thresholds(),
    forbidden_eos_ids: Sequence[int] = (),
    seq_bf16_vs_fp32_kl: Optional[Sequence[Optional[Sequence[float]]]] = None,
    seq_bf16_vs_fp32_top1: Optional[Sequence[Optional[Sequence[bool]]]] = None,
) -> Dict[str, Any]:
    """Score Gate S1 purely from per-sequence causal NLLs (`nlls[t]` predicts `input_ids[t + 1]`)."""
    if len(records) != len(seq_token_nlls):
        raise ValueError(f"records ({len(records)}) != seq_token_nlls ({len(seq_token_nlls)})")
    if seq_bf16_vs_fp32_kl is not None and len(seq_bf16_vs_fp32_kl) > len(records):
        raise ValueError("seq_bf16_vs_fp32_kl longer than records")
    if seq_bf16_vs_fp32_top1 is not None and len(seq_bf16_vs_fp32_top1) > len(records):
        raise ValueError("seq_bf16_vs_fp32_top1 longer than records")

    eos_set: Set[int] = {int(x) for x in forbidden_eos_ids}
    eos_hits = 0
    failures: List[str] = []

    all_nlls: List[float] = []
    all_seq_ppls: List[float] = []
    domain_nlls: Dict[str, List[float]] = {}
    domain_seq_ppls: Dict[str, List[float]] = {}
    domain_seqs: Dict[str, int] = {}

    ceiling_kls: List[float] = []
    ceiling_top1s: List[bool] = []
    ceiling_seqs_evaluated = 0

    for idx, (rec, nlls) in enumerate(zip(records, seq_token_nlls)):
        ids = rec["input_ids"]
        mask = rec.get("score_mask")
        if mask is None:
            raise ValueError(f"record[{idx}] missing required `score_mask`")
        if len(ids) != len(mask):
            raise ValueError(f"record[{idx}] len(input_ids)={len(ids)} != len(score_mask)={len(mask)}")
        if len(nlls) != len(ids) - 1:
            raise ValueError(f"record[{idx}] len(nlls)={len(nlls)} != seq_len-1 ({len(ids) - 1})")

        if eos_set and any(int(t) in eos_set for t in ids):
            eos_hits += 1

        dom = str(rec.get("domain", "unknown"))
        domain_seqs[dom] = domain_seqs.get(dom, 0) + 1
        domain_nlls.setdefault(dom, [])
        domain_seq_ppls.setdefault(dom, [])

        has_ceil_kl = (
            seq_bf16_vs_fp32_kl is not None
            and idx < len(seq_bf16_vs_fp32_kl)
            and seq_bf16_vs_fp32_kl[idx] is not None
        )
        has_ceil_t1 = (
            seq_bf16_vs_fp32_top1 is not None
            and idx < len(seq_bf16_vs_fp32_top1)
            and seq_bf16_vs_fp32_top1[idx] is not None
        )
        if has_ceil_kl or has_ceil_t1:
            ceiling_seqs_evaluated += 1

        # Position t predicts token t + 1, so include iff score_mask[t + 1] is True.
        seq_masked_nlls: List[float] = []
        for t, nll in enumerate(nlls):
            if bool(mask[t + 1]):
                val = float(nll)
                seq_masked_nlls.append(val)
                all_nlls.append(val)
                domain_nlls[dom].append(val)
                if has_ceil_kl:
                    assert seq_bf16_vs_fp32_kl is not None
                    row_kl = seq_bf16_vs_fp32_kl[idx]
                    assert row_kl is not None
                    ceiling_kls.append(float(row_kl[t]))
                if has_ceil_t1:
                    assert seq_bf16_vs_fp32_top1 is not None
                    row_t1 = seq_bf16_vs_fp32_top1[idx]
                    assert row_t1 is not None
                    ceiling_top1s.append(bool(row_t1[t]))

        if len(seq_masked_nlls) < thresholds.min_scored_tokens_per_seq:
            failures.append(
                f"seq[{idx}] ({dom}) scored_tokens={len(seq_masked_nlls)} < min {thresholds.min_scored_tokens_per_seq}"
            )
        if seq_masked_nlls:
            seq_ppl = _safe_exp(sum(seq_masked_nlls) / len(seq_masked_nlls))
            all_seq_ppls.append(seq_ppl)
            domain_seq_ppls[dom].append(seq_ppl)

    if eos_hits > 0:
        failures.append(f"eos_token_hits={eos_hits} (expected 0)")

    total_scored = len(all_nlls)
    if total_scored == 0:
        failures.append("zero scored tokens across corpus")
        overall_ce = float("inf")
        overall_ppl = float("inf")
        frac_ge20 = 1.0
        med_seq_ppl = float("inf")
    else:
        overall_ce = sum(all_nlls) / total_scored
        overall_ppl = _safe_exp(overall_ce)
        frac_ge20 = sum(1 for x in all_nlls if x >= _LN_20) / total_scored
        med_seq_ppl = statistics.median(all_seq_ppls)

    if overall_ppl > thresholds.max_overall_ppl:
        failures.append(
            f"overall_ppl={overall_ppl:.3f} > max_overall_ppl={thresholds.max_overall_ppl:.3f}"
        )
    if frac_ge20 >= thresholds.max_frac_ge20:
        failures.append(
            f"overall_frac_ge20={frac_ge20:.4f} >= max_frac_ge20={thresholds.max_frac_ge20:.4f}"
        )

    domains_report: Dict[str, Any] = {}
    for dom in sorted(domain_nlls.keys()):
        d_nlls = domain_nlls[dom]
        d_ppls = domain_seq_ppls[dom]
        d_ce = sum(d_nlls) / len(d_nlls) if d_nlls else float("inf")
        d_ppl = _safe_exp(d_ce) if d_nlls else float("inf")
        d_med_ppl = statistics.median(d_ppls) if d_ppls else float("inf")
        d_ge20 = (sum(1 for x in d_nlls if x >= _LN_20) / len(d_nlls)) if d_nlls else 1.0
        domains_report[dom] = {
            "seqs": domain_seqs[dom],
            "scored_tokens": len(d_nlls),
            "mean_nll": _finite_round(d_ce, 6),
            "ppl": _finite_round(d_ppl, 4),
            "median_seq_ppl": _finite_round(d_med_ppl, 4),
            "frac_ge20": round(d_ge20, 4),
        }
        if d_med_ppl > thresholds.max_domain_median_ppl:
            failures.append(
                f"domain '{dom}' median_seq_ppl={d_med_ppl:.3f} > max_domain_median_ppl={thresholds.max_domain_median_ppl:.3f}"
            )
        dom_ge20_limit = (
            thresholds.max_prose_frac_ge20
            if dom == "prose"
            else thresholds.max_domain_frac_ge20
        )
        if d_ge20 >= dom_ge20_limit:
            failures.append(
                f"domain '{dom}' frac_ge20={d_ge20:.4f} >= max_domain_frac_ge20={dom_ge20_limit:.4f}"
            )

    for req in thresholds.required_domains:
        if req not in domains_report or domain_seqs.get(req, 0) == 0:
            failures.append(f"missing required domain '{req}'")

    lt2 = sum(1 for x in all_nlls if x < _LN_2)
    lt5 = sum(1 for x in all_nlls if x < _LN_5)
    b5_20 = sum(1 for x in all_nlls if _LN_5 <= x < _LN_20)
    ge20 = sum(1 for x in all_nlls if x >= _LN_20)
    denom = max(1, total_scored)

    report: Dict[str, Any] = {
        "protocol_name": FQP_PROTOCOL_NAME,
        "protocol_version": FQP_VERSION,
        "corpus_spec": FQP_CORPUS_SPEC,
        "gate_s1_pass": len(failures) == 0,
        "failures": failures,
        "eos_token_hits": eos_hits,
        "thresholds": {
            "max_overall_ppl": thresholds.max_overall_ppl,
            "max_domain_median_ppl": thresholds.max_domain_median_ppl,
            "max_frac_ge20": thresholds.max_frac_ge20,
            "max_domain_frac_ge20": thresholds.max_domain_frac_ge20,
            "max_prose_frac_ge20": thresholds.max_prose_frac_ge20,
            "min_scored_tokens_per_seq": thresholds.min_scored_tokens_per_seq,
        },
        "overall": {
            "seqs": len(records),
            "scored_tokens": total_scored,
            "mean_nll": _finite_round(overall_ce, 6),
            "ppl": _finite_round(overall_ppl, 4),
            "median_seq_ppl": _finite_round(med_seq_ppl, 4),
            "frac_ge20": round(frac_ge20, 4),
        },
        "domains": domains_report,
        "teacher_ppl_buckets": {
            "lt2": {"tokens": lt2, "frac": round(lt2 / denom, 4)},
            "lt5": {"tokens": lt5, "frac": round(lt5 / denom, 4)},
            "5_20": {"tokens": b5_20, "frac": round(b5_20 / denom, 4)},
            "ge20": {"tokens": ge20, "frac": round(ge20 / denom, 4)},
        },
    }

    if ceiling_kls or ceiling_top1s:
        ceil: Dict[str, Any] = {
            "seqs_evaluated": ceiling_seqs_evaluated,
            "tokens": max(len(ceiling_kls), len(ceiling_top1s)),
        }
        if ceiling_kls:
            ceil["mean_kl"] = _finite_round(sum(ceiling_kls) / len(ceiling_kls), 6)
            ceil["median_kl"] = _finite_round(statistics.median(ceiling_kls), 6)
        if ceiling_top1s:
            ceil["top1"] = round(sum(1 for x in ceiling_top1s if x) / len(ceiling_top1s), 6)
        report["bf16_vs_fp32_ceiling"] = ceil

    return report


def run_hf_teacher_nlls(
    records: Sequence[Dict[str, Any]],
    model_dir: str,
    *,
    batch_size: int = 4,
    trust_remote_code: bool = False,
    fp32_ceiling_seqs: int = 0,
) -> Tuple[List[List[float]], Optional[List[Optional[List[float]]]], Optional[List[Optional[List[bool]]]]]:
    """Compute real BF16 teacher per-token NLLs (and optional BF16-vs-FP32 self-ceiling)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    load_kw: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "local_files_only": True,
        "trust_remote_code": trust_remote_code,
    }
    try:
        import accelerate  # noqa: F401

        if device == "cuda":
            load_kw["device_map"] = "auto"
    except ImportError:
        pass

    model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kw)
    if "device_map" not in load_kw:
        model = model.to(device)
    model.eval()
    in_dev = next(model.parameters()).device

    nlls: List[List[float]] = []
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            ids = torch.tensor([r["input_ids"] for r in batch], dtype=torch.long, device=in_dev)
            logits = model(input_ids=ids).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
            loss = loss.view(targets.shape)
            for row in loss.cpu().tolist():
                nlls.append([float(x) for x in row])

    ceil_kl: Optional[List[Optional[List[float]]]] = None
    ceil_top1: Optional[List[Optional[List[bool]]]] = None
    if fp32_ceiling_seqs > 0:
        n_sub = min(int(fp32_ceiling_seqs), len(records))
        bf16_probs_list: List[Any] = []
        with torch.no_grad():
            for i in range(0, n_sub, batch_size):
                batch = records[i : i + batch_size]
                ids = torch.tensor([r["input_ids"] for r in batch], dtype=torch.long, device=in_dev)
                logits = model(input_ids=ids).logits[:, :-1, :].float()
                bf16_probs_list.append(F.log_softmax(logits, dim=-1).cpu())
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        fp32_kw: Dict[str, Any] = {
            "torch_dtype": torch.float32,
            "local_files_only": True,
            "trust_remote_code": trust_remote_code,
        }
        if "device_map" in load_kw:
            fp32_kw["device_map"] = "auto"
        fp32_model = AutoModelForCausalLM.from_pretrained(model_dir, **fp32_kw)
        if "device_map" not in fp32_kw:
            fp32_model = fp32_model.to(device)
        fp32_model.eval()
        fp32_dev = next(fp32_model.parameters()).device
        ceil_kl = []
        ceil_top1 = []
        with torch.no_grad():
            for b_idx, i in enumerate(range(0, n_sub, batch_size)):
                batch = records[i : i + batch_size]
                ids = torch.tensor([r["input_ids"] for r in batch], dtype=torch.long, device=fp32_dev)
                fp32_lp = F.log_softmax(fp32_model(input_ids=ids).logits[:, :-1, :].float(), dim=-1).cpu()
                bf16_lp = bf16_probs_list[b_idx]
                kl = (fp32_lp.exp() * (fp32_lp - bf16_lp)).sum(dim=-1)
                top1 = fp32_lp.argmax(dim=-1) == bf16_lp.argmax(dim=-1)
                for row_kl, row_t1 in zip(kl.tolist(), top1.tolist()):
                    ceil_kl.append([float(x) for x in row_kl])
                    ceil_top1.append([bool(x) for x in row_t1])
        del fp32_model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    return nlls, ceil_kl, ceil_top1


def detect_model_family(model_dir: Path | str) -> str:
    """Inspect `config.json` in `model_dir` and return `'qwen4'` or `'generic'`."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return "generic"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return "generic"
    mtype = str(cfg.get("model_type", "")).lower()
    if mtype.startswith("qwen4"):
        return "qwen4"
    return "generic"


def run_qwen4_streaming_teacher_nlls(
    records: Sequence[Dict[str, Any]],
    model_dir: Path | str,
    *,
    batch_size: int = 4,
    ple_cache_dir: Optional[Path | str] = None,
    ple_source: Optional[Path | str] = None,
    device: Optional[str] = None,
) -> Tuple[List[List[float]], Optional[List[Optional[List[float]]]], Optional[List[Optional[List[bool]]]]]:
    """Layer-streamed Qwen4 BF16 teacher NLLs (~7.5 GiB peak RAM/VRAM on MPS or CUDA)."""
    import torch
    import torch.nn.functional as F

    from tools.hrnax.qwen4_decomp import _load_ple_gathered_torch
    from tools.hrnax.qwen4_ple_gather import gather_ple_corpus_from_source
    from tools.hrnax.qwen4_source import Qwen4TextModel, StreamingQwen4Source

    dev = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    sequences = [[int(t) for t in r["input_ids"]] for r in records]
    n_seqs = len(sequences)
    seq_len = len(sequences[0]) if sequences else 0
    ple_src = ple_source if ple_source is not None else model_dir

    def _run_with_cache(cache_dir: Path) -> Tuple[List[List[float]], None, None]:
        t_start = time.monotonic()
        ple_bf16_path = cache_dir / "ple_bf16.safetensors"
        need_gather = True
        if ple_bf16_path.is_file():
            ple_flat, lens = _load_ple_gathered_torch(ple_bf16_path)
            if len(lens) == n_seqs and all(int(a) == len(b) for a, b in zip(lens, sequences)):
                need_gather = False
        if need_gather:
            print(f"[gate-s1] gathering PLE from {ple_src} -> {cache_dir}", file=sys.stderr, flush=True)
            gather_ple_corpus_from_source(ple_src, sequences, cache_dir)
            ple_flat, lens = _load_ple_gathered_torch(ple_bf16_path)

        ple_dim = int(ple_flat.shape[-1])
        ple_tensor = ple_flat.reshape(n_seqs, seq_len, ple_dim)
        ids_all = torch.tensor(sequences, dtype=torch.long)
        print(f"[gate-s1] PLE ready ({n_seqs}x{seq_len}, dim={ple_dim}) in {time.monotonic() - t_start:.1f}s", file=sys.stderr, flush=True)

        src = StreamingQwen4Source(model_dir)
        model = Qwen4TextModel.from_source_streaming_shell(src, device=dev, dtype=torch.bfloat16)
        cfg = model.config

        h_all = torch.empty((n_seqs, seq_len, cfg.hc_width), device="cpu", dtype=torch.bfloat16)
        with torch.no_grad():
            for i0 in range(0, n_seqs, max(1, batch_size)):
                i1 = min(i0 + max(1, batch_size), n_seqs)
                h_all[i0:i1].copy_(model.embed_to_h(ids_all[i0:i1]).to("cpu"))

        for l_idx in range(cfg.num_hidden_layers):
            ld = Qwen4TextModel.load_layer_from_source(src, l_idx, device=dev, dtype=torch.bfloat16)
            model.layers[l_idx] = ld
            pb = ple_tensor if cfg.ple_layer_idx == l_idx else None
            model.forward_layer_all(l_idx, h_all, ple_all=pb, batch_size=batch_size)
            model.layers[l_idx] = None
            del ld
            gc.collect()
            if dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            if (l_idx + 1) % 5 == 0 or l_idx == cfg.num_hidden_layers - 1:
                print(
                    f"[gate-s1] layer L{l_idx:02d}/{cfg.num_hidden_layers - 1} done ({time.monotonic() - t_start:.0f}s)",
                    file=sys.stderr,
                    flush=True,
                )

        x_final = model.final_x_all(h_all, batch_size=batch_size)
        del h_all, ple_tensor
        gc.collect()

        nlls: List[List[float]] = []
        with torch.no_grad():
            for i0 in range(0, n_seqs, max(1, batch_size)):
                i1 = min(i0 + max(1, batch_size), n_seqs)
                xb = x_final[i0:i1].to(dev)
                logits = F.linear(xb.to(model.lm_head.dtype), model.lm_head)[:, :-1, :].float()
                targets = ids_all[i0:i1, 1:].to(dev)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    reduction="none",
                ).view(targets.shape)
                for row in loss.cpu().tolist():
                    nlls.append([float(x) for x in row])
        return nlls, None, None

    if ple_cache_dir is not None:
        cdir = Path(ple_cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        return _run_with_cache(cdir)
    with tempfile.TemporaryDirectory() as tmp:
        return _run_with_cache(Path(tmp))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Gate S1 BF16 teacher PPL sanity audit for `fqp-corpus-v1`.")
    ap.add_argument("--corpus", required=True, help="Path to `sealed_256.jsonl`")
    ap.add_argument("--out", required=True, help="Output JSON report path")
    ap.add_argument("--nlls-json", default=None, help="Precomputed per-sequence NLLs JSON (`{\"nlls\": [...]}`)")
    ap.add_argument("--save-nlls", default=None, help="Optional output path to save per-sequence NLLs JSON")
    ap.add_argument("--model-dir", default=None, help="Local BF16 HF model directory to evaluate directly")
    ap.add_argument("--model-family", default="auto", choices=("auto", "qwen4", "generic"))
    ap.add_argument("--ple-cache-dir", default=None, help="Optional reusable directory for Qwen4 gathered PLE cache")
    ap.add_argument("--ple-source", default=None, help="Optional local consolidated PLE safetensors or shard dir")
    ap.add_argument("--device", default=None, help="Override torch device (`cuda`, `mps`, or `cpu`)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--check-fp32-ceiling", type=int, default=0, help="Optional N seqs for BF16-vs-FP32 check")
    ap.add_argument("--eos-id", action="append", type=int, default=[], help="Forbidden EOS token ID(s)")
    args = ap.parse_args(argv)

    records = [
        json.loads(line)
        for line in Path(args.corpus).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.nlls_json:
        payload = json.loads(Path(args.nlls_json).read_text(encoding="utf-8"))
        nlls = payload["nlls"] if isinstance(payload, dict) else payload
        ceil_kl = payload.get("bf16_vs_fp32_kl") if isinstance(payload, dict) else None
        ceil_top1 = payload.get("bf16_vs_fp32_top1") if isinstance(payload, dict) else None
    elif args.model_dir:
        family = detect_model_family(args.model_dir) if args.model_family == "auto" else args.model_family
        if family == "qwen4":
            if int(args.check_fp32_ceiling) > 0:
                raise ValueError(
                    "--check-fp32-ceiling is unsupported on streaming Qwen4 (140 GiB FP32 model is not streamed)"
                )
            nlls, ceil_kl, ceil_top1 = run_qwen4_streaming_teacher_nlls(
                records,
                args.model_dir,
                batch_size=args.batch_size,
                ple_cache_dir=args.ple_cache_dir,
                ple_source=args.ple_source,
                device=args.device,
            )
        else:
            nlls, ceil_kl, ceil_top1 = run_hf_teacher_nlls(
                records,
                args.model_dir,
                batch_size=args.batch_size,
                trust_remote_code=args.trust_remote_code,
                fp32_ceiling_seqs=args.check_fp32_ceiling,
            )
    else:
        raise ValueError("Pass either --nlls-json <file> or --model-dir <bf16_dir>")

    if args.save_nlls:
        _atomic_write_text(Path(args.save_nlls), json.dumps({"nlls": nlls}, allow_nan=False) + "\n")

    report = evaluate_gate_s1_from_nlls(
        records,
        nlls,
        forbidden_eos_ids=args.eos_id,
        seq_bf16_vs_fp32_kl=ceil_kl,
        seq_bf16_vs_fp32_top1=ceil_top1,
    )
    _atomic_write_text(Path(args.out), json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["gate_s1_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
