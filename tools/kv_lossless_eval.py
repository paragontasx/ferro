#!/usr/bin/env python3
"""Paired FP16-KV vs Q8-KV "Holy Grail" degradation benchmark for Ferro (`hive-exl3`).

Runs the exact same model weights under `--kv-dtype f16` and `--kv-dtype q8`:
  - Test 1 (`test1`): Depth-scaled teacher-forced KL & Top-1 (`4K -> 32K -> 128K -> 248K`)
  - Test 2 (`test2`): Hard distractor retrieval & multi-hop tracking (`MK-NIAH`, `VT`, `Shadowed Code`)
  - Test 3 (`test3`): Long-horizon `T=0` autoregressive stability (`LCB v6` + `GPQA-short` + `GPQA-32K`)
  - Report (`report`): Paired flips, first-divergence, think-token inflation, and lossless verdict.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_BIN = "/Users/inference/hive-exl3-data/builds/hivengine-topk-opt-4c3d1dc"
DEFAULT_MODEL = "/Users/inference/hive-exl3-data/packs/qwen4-35b-a3b-q1-dl1-4p5b"
DEFAULT_PLE = "/Users/inference/hive-exl3-data/packs/ple_ngram_bf16.safetensors"
DEFAULT_PLANS_DIR = "/Users/inference/Documents/Projects/Hivengine/plans"
DEFAULT_CRATES_DIR = "/Users/inference/Documents/Projects/Hivengine/hive-exl3/crates"
DEFAULT_LCB_PATH = "/Users/inference/hive-exl3-data/runs/2026-12-06-qwen4-looped-eval/lcb_v6/data/test6.jsonl"
DEFAULT_GPQA_PATH = "/Users/inference/hive-exl3-data/runs/2026-12-08-agentic-iq-qwen4/gpqa29.json"

LCB_MEDIUM_IDS = ["abc400_c", "3805", "arc195_a", "abc394_c", "3763", "abc392_d"]
LCB_HARD_IDS = ["3765", "abc399_f", "3744", "abc398_d", "3783", "abc395_f"]

TEST1_DEPTHS = [4096, 32768, 131072, 248000]
TEST2_SPECS = [
    (32768, 6, 60, 20),
    (131072, 4, 80, 30),
    (248000, 2, 100, 40),
]

SYSTEM_HAYSTACK = (
    "You are a precise technical analyst. Read the entire document carefully and follow "
    "the exact output format requested at the end. Output only the requested JSON when asked."
)

LCB_SYSTEM_PROMPT = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all tests."
)

FUNC_PRELUDE = """
import sys, math, collections, heapq, bisect, itertools, functools, string, re, json, operator
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
from collections import Counter, defaultdict, deque, OrderedDict
from bisect import bisect_left, bisect_right, insort
from heapq import heappush, heappop, heapify, heappushpop, heapreplace, nlargest, nsmallest
from functools import lru_cache, cache, cmp_to_key, reduce
from itertools import accumulate, combinations, permutations, product, groupby, zip_longest
from math import inf, gcd, lcm, comb, perm, sqrt, isqrt, ceil, floor, log, log2, log10
sys.setrecursionlimit(10**6)
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)
"""

FUNC_HARNESS = r"""
import json, math, signal, sys

def _eq(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        if math.isfinite(a) and math.isfinite(b):
            return abs(a - b) <= max(1e-5, 1e-5 * max(abs(a), abs(b)))
        return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    return a == b

class _Timeout(Exception):
    pass

def _handler(signum, frame):
    raise _Timeout()

signal.signal(signal.SIGALRM, _handler)
cfg = json.load(open(sys.argv[1], "r", encoding="utf-8"))
ns = {}
try:
    exec(cfg["prelude"], ns)
    exec(cfg["code"], ns)
except SyntaxError:
    print(json.dumps({"ok": False, "status": "syntax_error", "passed": 0}))
    sys.exit(0)
except Exception as e:
    print(json.dumps({"ok": False, "status": f"compile_error:{type(e).__name__}", "passed": 0}))
    sys.exit(0)

fn = None
if "Solution" in ns:
    try:
        fn = getattr(ns["Solution"](), cfg["func_name"], None)
    except Exception:
        fn = None
if fn is None:
    fn = ns.get(cfg["func_name"])
if fn is None:
    print(json.dumps({"ok": False, "status": f"missing_func:{cfg['func_name']}", "passed": 0}))
    sys.exit(0)

passed = 0
for tc in cfg["tests"]:
    args = [json.loads(ln) for ln in tc["input"].splitlines() if ln.strip() != ""]
    expected = json.loads(tc["output"])
    try:
        signal.alarm(cfg["timeout_s"])
        got = fn(*args)
        signal.alarm(0)
    except _Timeout:
        print(json.dumps({"ok": False, "status": "timeout", "passed": passed}))
        sys.exit(0)
    except Exception as e:
        signal.alarm(0)
        print(json.dumps({"ok": False, "status": f"runtime_error:{type(e).__name__}", "passed": passed}))
        sys.exit(0)
    if not _eq(got, expected):
        print(json.dumps({"ok": False, "status": "wrong_answer", "passed": passed}))
        sys.exit(0)
    passed += 1

print(json.dumps({"ok": True, "status": "pass", "passed": passed}))
"""


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


class TokenEstimator:
    """Exact Qwen4 tiktoken counter when available, with safe char-ratio fallback."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self._enc = None
        self.mode = "char_fallback"
        try:
            import tiktoken  # type: ignore

            tik_path = (model_dir / "tiktoken.model") if model_dir else None
            if tik_path is not None and tik_path.is_file():
                ranks: Dict[bytes, int] = {}
                with open(tik_path, "rb") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 2:
                            ranks[base64.b64decode(parts[0])] = int(parts[1])
                pat = (
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
                    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                )
                self._enc = tiktoken.Encoding(
                    name="qwen4", pat_str=pat, mergeable_ranks=ranks, special_tokens={}
                )
                self.mode = "qwen4_tiktoken"
            else:
                self._enc = tiktoken.get_encoding("cl100k_base")
                self.mode = "cl100k_base"
        except Exception:
            self._enc = None

    def count(self, text: str) -> int:
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return max(1, math.ceil(len(text) / 3.2))


def collect_corpus_chunks(
    plans_dir: Path,
    crates_dir: Path,
    *,
    kind: str = "mixed",
    chunk_chars: int = 2400,
) -> List[str]:
    """Deterministically collect real non-repetitive prose/code chunks from local repo."""
    files: List[Path] = []
    if kind in ("prose", "mixed") and plans_dir.is_dir():
        files.extend(sorted(plans_dir.glob("*.md")))
    if kind in ("code", "mixed") and crates_dir.is_dir():
        rs_files = sorted(crates_dir.rglob("*.rs"))
        mtl_files = sorted(crates_dir.rglob("*.metal"))
        files.extend(rs_files + mtl_files)

    chunks: List[str] = []
    for p in files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt.strip()) < 200:
            continue
        header = f"\n// --- source: {p.name} ---\n" if kind == "code" else f"\n\n### Document: {p.name}\n\n"
        for i in range(0, len(txt), chunk_chars):
            part = txt[i : i + chunk_chars].strip()
            if len(part) >= 120:
                chunks.append(header + part)
    if not chunks:
        raise RuntimeError(f"No corpus chunks found in plans={plans_dir} crates={crates_dir}")
    return chunks


def build_haystack_segments(
    chunks: Sequence[str],
    estimator: TokenEstimator,
    target_tokens: int,
    markers: Sequence[Tuple[float, str]],
    *,
    seed: int,
) -> Tuple[str, int]:
    """Stitch real chunks up to `target_tokens` and splice `markers` at fractional depths."""
    rng = random.Random(seed)
    order = list(range(len(chunks)))
    rng.shuffle(order)

    picked: List[str] = []
    tok_total = 0
    idx = 0
    salt = 0
    while tok_total < target_tokens:
        c = chunks[order[idx % len(order)]]
        if idx >= len(order):
            salt += 1
            c = f"\n[Section Archive #{salt} ref-{hashlib.md5((c[:64] + str(salt)).encode()).hexdigest()[:6]}]\n" + c
        ctok = estimator.count(c)
        if tok_total + ctok > target_tokens and picked:
            # Trim final chunk by characters to stay strictly under target_tokens.
            rem = max(0, target_tokens - tok_total)
            if rem > 64:
                approx_chars = int(rem * 2.8)
                sub = c[:approx_chars]
                while sub and estimator.count(sub) > rem:
                    sub = sub[: int(len(sub) * 0.85)]
                if sub:
                    picked.append(sub)
                    tok_total += estimator.count(sub)
            break
        picked.append(c)
        tok_total += ctok
        idx += 1

    # Splice markers at their fractional positions in `picked`.
    sorted_markers = sorted(markers, key=lambda x: x[0])
    out_parts: List[str] = []
    n = max(1, len(picked))
    m_idx = 0
    for i, chunk in enumerate(picked):
        frac = i / n
        while m_idx < len(sorted_markers) and sorted_markers[m_idx][0] <= frac:
            out_parts.append("\n\n" + sorted_markers[m_idx][1] + "\n\n")
            m_idx += 1
        out_parts.append(chunk)
    while m_idx < len(sorted_markers):
        out_parts.append("\n\n" + sorted_markers[m_idx][1] + "\n\n")
        m_idx += 1

    text = "".join(out_parts)
    return text, estimator.count(text)


# ---------------------------------------------------------------------------
# Test 1: Depth-scaled teacher-forced paired logit divergence
# ---------------------------------------------------------------------------

def build_test1_prompts(
    depth: int,
    plans_dir: Path,
    crates_dir: Path,
    estimator: TokenEstimator,
) -> List[Dict[str, Any]]:
    code_chunks = collect_corpus_chunks(plans_dir, crates_dir, kind="code")
    prose_chunks = collect_corpus_chunks(plans_dir, crates_dir, kind="prose")

    # Reserve ~512 tokens for chat wrapper, instructions, markers, and 64-tok generation.
    body_budget = max(512, depth - 512)
    code_markers = [
        (0.10, "// MARKER_ALPHA: cluster_ring_limit = 4096; // pin 10%"),
        (0.35, "// MARKER_BETA: qsa_scale_mode = \"sym_f32_head\"; // pin 35%"),
        (0.65, "// MARKER_GAMMA: deltanet_recurrent_bytes = 66174976; // pin 65%"),
        (0.90, "// MARKER_DELTA: verify_chain_max_width = 16; // pin 90%"),
    ]
    prose_markers = [
        (0.05, "[FACT-1] Facility Northwing primary coolant pressure is 418 kPa."),
        (0.25, "[FACT-2] Backup turbine rotor serial is TRB-8841-K."),
        (0.50, "[FACT-3] Sector 7 telemetry cadence is 250 Hz."),
        (0.75, "[FACT-4] Archive checksum prefix for batch 19 is 9f4c2a."),
        (0.90, "[FACT-5] Night-shift supervisor callsign is Kestrel-4."),
    ]

    code_body, code_tok = build_haystack_segments(code_chunks, estimator, body_budget, code_markers, seed=1000 + depth)
    prose_body, prose_tok = build_haystack_segments(prose_chunks, estimator, body_budget, prose_markers, seed=2000 + depth)

    code_prompt = (
        "<|im_start|>user\n"
        "Review the Rust/Metal source excerpts below and provide a concise technical summary "
        "followed by the exact values of MARKER_ALPHA, MARKER_BETA, MARKER_GAMMA, and MARKER_DELTA.\n\n"
        f"{code_body}\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    )
    prose_prompt = (
        "<|im_start|>user\n"
        "Read the engineering documents below, summarize the main architectural themes, "
        "and list the exact values recorded in FACT-1 through FACT-5.\n\n"
        f"{prose_body}\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    )
    return [
        {"name": f"code_repo_{depth}", "kind": "chat", "text": code_prompt, "max_tokens": 64, "est_body_tok": code_tok},
        {"name": f"recall_doc_{depth}", "kind": "chat", "text": prose_prompt, "max_tokens": 64, "est_body_tok": prose_tok},
    ]


_AGREE_RE = re.compile(
    r"qwen4-agree:\s+format=(?P<format>\S+)\s+kv=(?P<kv>\S+)\s+act=(?P<act>\S+)\s+ple=(?P<ple>\S+)\s+"
    r"rows=(?P<rows>\d+)\s+top1=(?P<top1>[0-9.]+)%\s+top5=(?P<top5>[0-9.]+)%\s+"
    r"mean_kl=(?P<mean_kl>[0-9.]+)\s+prefill_kl=(?P<prefill_kl>[0-9.]+)\s+decode_kl=(?P<decode_kl>[0-9.]+)\s+"
    r"nonfinite=(?P<nonfinite>\d+)\s+elapsed=(?P<elapsed>[0-9.]+)s"
)
_MISS_RE = re.compile(
    r"miss\s+prompt=(?P<prompt>\S+)\s+row=(?P<row>\d+)\s+ref_top1=(?P<ref_top1>\d+)\s+"
    r"our_top1=(?P<our_top1>\d+)\s+kl=(?P<kl>\S+)"
)


def parse_agree_output(text: str) -> Dict[str, Any]:
    m = _AGREE_RE.search(text)
    if not m:
        raise ValueError(f"Could not find `qwen4-agree:` summary line in output:\n{text[-800:]}")
    misses: List[Dict[str, Any]] = []
    for mm in _MISS_RE.finditer(text):
        kl_s = mm.group("kl")
        misses.append(
            {
                "prompt": mm.group("prompt"),
                "row": int(mm.group("row")),
                "ref_top1": int(mm.group("ref_top1")),
                "our_top1": int(mm.group("our_top1")),
                "kl": float(kl_s) if kl_s.lower() != "nan" else float("nan"),
            }
        )
    return {
        "format": m.group("format"),
        "kv": m.group("kv"),
        "rows": int(m.group("rows")),
        "top1_pct": float(m.group("top1")),
        "top5_pct": float(m.group("top5")),
        "mean_kl": float(m.group("mean_kl")),
        "prefill_kl": float(m.group("prefill_kl")),
        "decode_kl": float(m.group("decode_kl")),
        "nonfinite": int(m.group("nonfinite")),
        "elapsed_s": float(m.group("elapsed")),
        "misses": misses,
    }


def top64_top1_prob(logits: Sequence[float]) -> float:
    if not logits:
        return 0.0
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return exps[0] / s if s > 0.0 else 0.0


def analyze_top64_misses(top64_path: Path, misses: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows_prob: Dict[Tuple[str, int], float] = {}
    if top64_path.is_file():
        for rec in read_jsonl(top64_path):
            rows_prob[(str(rec["prompt"]), int(rec["row"]))] = top64_top1_prob(rec.get("top64_logits") or [])
    total_rows = len(rows_prob)
    confident_total = sum(1 for p in rows_prob.values() if p >= 0.50)
    confident_misses = 0
    max_miss_kl = 0.0
    miss_details: List[Dict[str, Any]] = []
    for ms in misses:
        p = rows_prob.get((ms["prompt"], ms["row"]), 0.0)
        if p >= 0.50:
            confident_misses += 1
        kl_val = ms["kl"]
        if math.isfinite(kl_val):
            max_miss_kl = max(max_miss_kl, kl_val)
        miss_details.append({**ms, "p_f16_top1": round(p, 4)})
    conf_match_pct = (
        100.0 * (confident_total - confident_misses) / confident_total if confident_total > 0 else 100.0
    )
    return {
        "top64_rows": total_rows,
        "confident_rows_p50": confident_total,
        "confident_misses": confident_misses,
        "confident_top1_pct": round(conf_match_pct, 3),
        "max_miss_kl": round(max_miss_kl, 6),
        "miss_details": miss_details,
    }


def _cleanup_capture_logits(cap_dir: Path) -> int:
    removed = 0
    for f in cap_dir.rglob("logits.f32"):
        try:
            f.unlink()
            removed += 1
        except Exception:
            pass
    return removed


def run_test1(args: argparse.Namespace) -> Dict[str, Any]:
    out_root = Path(args.out_dir) / "test1_depth"
    out_root.mkdir(parents=True, exist_ok=True)
    estimator = TokenEstimator(Path(args.model))
    plans_dir = Path(args.plans_dir)
    crates_dir = Path(args.crates_dir)

    results: List[Dict[str, Any]] = []
    for depth in TEST1_DEPTHS:
        d_dir = out_root / f"depth_{depth}"
        metrics_path = d_dir / "metrics.json"
        if metrics_path.is_file():
            log(f"Test 1 depth={depth}: reusing existing {metrics_path}")
            results.append(json.loads(metrics_path.read_text(encoding="utf-8")))
            continue

        d_dir.mkdir(parents=True, exist_ok=True)
        prompts = build_test1_prompts(depth, plans_dir, crates_dir, estimator)
        prompts_path = d_dir / "prompts.json"
        atomic_write_text(prompts_path, json.dumps({"prompts": prompts}, indent=2) + "\n")

        cap_dir = d_dir / "capture_f16"
        top64_path = d_dir / "top64_f16.jsonl"
        if not (cap_dir / "manifest.json").is_file():
            if cap_dir.exists():
                shutil.rmtree(cap_dir, ignore_errors=True)
            log(f"Test 1 depth={depth}: capturing FP16-KV oracle...")
            cmd_cap = [
                args.bin,
                "qwen4-capture",
                "--model",
                args.model,
                "--prompts",
                str(prompts_path),
                "--out",
                str(cap_dir),
                "--top64-out",
                str(top64_path),
                "--max-tokens",
                "64",
                "--ctx-size",
                str(args.ctx_size),
                "--chunk",
                "2048",
                "--kv-dtype",
                "f16",
                "--ple-mode",
                "mmap",
                "--ple-path",
                args.ple,
                "--disable-vision",
                "--max-resident-mem",
                args.max_resident_mem,
            ]
            p_cap = subprocess.run(cmd_cap, capture_output=True, text=True)
            atomic_write_text(d_dir / "capture_f16.log", p_cap.stdout + "\n" + p_cap.stderr)
            if p_cap.returncode != 0:
                raise RuntimeError(f"qwen4-capture failed at depth={depth} (rc={p_cap.returncode}): {p_cap.stderr[-500:]}")

        sanity: Optional[Dict[str, Any]] = None
        if depth == 4096:
            log("Test 1 depth=4096: running FP16-vs-FP16 self-consistency sanity check...")
            cmd_san = [
                args.bin,
                "agree",
                "--model",
                args.model,
                "--capture",
                str(cap_dir),
                "--ctx-size",
                str(args.ctx_size),
                "--chunk",
                "2048",
                "--kv-dtype",
                "f16",
                "--ple-mode",
                "mmap",
                "--ple-path",
                args.ple,
                "--disable-vision",
                "--max-resident-mem",
                args.max_resident_mem,
            ]
            p_san = subprocess.run(cmd_san, capture_output=True, text=True)
            atomic_write_text(d_dir / "agree_f16_sanity.log", p_san.stdout + "\n" + p_san.stderr)
            if p_san.returncode != 0:
                raise RuntimeError(f"FP16 self-sanity agree failed (rc={p_san.returncode})")
            sanity = parse_agree_output(p_san.stdout + "\n" + p_san.stderr)
            if sanity["top1_pct"] < 100.0 or sanity["mean_kl"] > 1e-6 or sanity["nonfinite"] != 0:
                raise RuntimeError(f"FP16 self-sanity FAILED: {sanity}")
            log(f"Test 1 depth=4096 sanity PASS: top1={sanity['top1_pct']:.2f}% mean_kl={sanity['mean_kl']:.6f}")

        log(f"Test 1 depth={depth}: running Q8-KV agree...")
        cmd_q8 = [
            args.bin,
            "agree",
            "--model",
            args.model,
            "--capture",
            str(cap_dir),
            "--ctx-size",
            str(args.ctx_size),
            "--chunk",
            "2048",
            "--kv-dtype",
            "q8",
            "--ple-mode",
            "mmap",
            "--ple-path",
            args.ple,
            "--disable-vision",
            "--verbose",
            "--max-resident-mem",
            args.max_resident_mem,
        ]
        p_q8 = subprocess.run(cmd_q8, capture_output=True, text=True)
        q8_out = p_q8.stdout + "\n" + p_q8.stderr
        atomic_write_text(d_dir / "agree_q8.log", q8_out)
        if p_q8.returncode != 0:
            raise RuntimeError(f"Q8 agree failed at depth={depth} (rc={p_q8.returncode}): {p_q8.stderr[-500:]}")

        parsed = parse_agree_output(q8_out)
        miss_stats = analyze_top64_misses(top64_path, parsed["misses"])
        removed = _cleanup_capture_logits(cap_dir)
        log(
            f"Test 1 depth={depth} DONE: rows={parsed['rows']} top1={parsed['top1_pct']:.2f}% "
            f"mean_kl={parsed['mean_kl']:.6f} conf_top1={miss_stats['confident_top1_pct']:.2f}% "
            f"(cleaned {removed} logits.f32)"
        )

        rec = {
            "depth": depth,
            "sanity_f16": sanity,
            **{k: v for k, v in parsed.items() if k != "misses"},
            "miss_count": len(parsed["misses"]),
            **miss_stats,
        }
        atomic_write_text(metrics_path, json.dumps(rec, indent=2) + "\n")
        results.append(rec)

    return {"depths": results}


# ---------------------------------------------------------------------------
# Test 2: Hard distractor retrieval & multi-hop state tracking
# ---------------------------------------------------------------------------

def build_test2_suite(
    plans_dir: Path,
    crates_dir: Path,
    estimator: TokenEstimator,
) -> List[Dict[str, Any]]:
    """Build 12 haystacks (6x32K, 4x128K, 2x248K) × 3 queries = 36 tasks / 120 atomic checks."""
    mixed_chunks = collect_corpus_chunks(plans_dir, crates_dir, kind="mixed")
    tasks: List[Dict[str, Any]] = []
    h_global = 0

    for depth, n_haystacks, n_mk_keys, n_vt_chains in TEST2_SPECS:
        body_budget = max(2048, depth - 2048)
        for h_idx in range(n_haystacks):
            h_global += 1
            rng = random.Random(70000 + depth + h_idx * 131)
            haystack_id = f"h{h_global:02d}_{depth // 1024}k"

            # 1) MK-NIAH: near-duplicate keys sharing 6-char prefixes
            prefixes = ["KX-7A9C", "KX-7A9D", "ZN-4F12", "ZN-4F18"]
            mk_entries: List[Tuple[str, str]] = []
            used_keys = set()
            for i in range(n_mk_keys):
                pref = prefixes[i % len(prefixes)]
                while True:
                    k = f"{pref}-{rng.randint(1000, 9999)}"
                    if k not in used_keys:
                        used_keys.add(k)
                        break
                val = f"{rng.randint(100000, 999999)}"
                mk_entries.append((k, val))

            # Pick 4 target keys spaced across the haystack
            pick_indices = [
                max(0, int(0.10 * n_mk_keys)),
                max(1, int(0.35 * n_mk_keys)),
                max(2, int(0.65 * n_mk_keys)),
                min(n_mk_keys - 1, int(0.90 * n_mk_keys)),
            ]
            mk_targets = {mk_entries[i][0]: mk_entries[i][1] for i in pick_indices}

            # 2) VT: Two 5-hop target chains + distractor chains
            target_a_val = str(rng.randint(10000, 99999))
            target_b_val = str(rng.randint(10000, 99999))
            vt_markers: List[Tuple[float, str]] = []
            # Target A & B hops
            for hop in range(6):
                frac_a = 0.06 + hop * 0.16
                frac_b = 0.08 + hop * 0.16
                if hop == 0:
                    vt_markers.append((frac_a, f"[VAR_TRACE] reg_alpha_0 = {target_a_val}"))
                    vt_markers.append((frac_b, f"[VAR_TRACE] reg_beta_0 = {target_b_val}"))
                else:
                    vt_markers.append((frac_a, f"[VAR_TRACE] reg_alpha_{hop} = reg_alpha_{hop - 1}"))
                    vt_markers.append((frac_b, f"[VAR_TRACE] reg_beta_{hop} = reg_beta_{hop - 1}"))
            # Distractor chains
            for d_i in range(n_vt_chains):
                d_val = str(rng.randint(10000, 99999))
                base_f = 0.04 + (d_i % 10) * 0.09
                vt_markers.append((base_f, f"[VAR_TRACE] tmp_decoy_{d_i}_0 = {d_val}"))
                vt_markers.append((min(0.96, base_f + 0.05), f"[VAR_TRACE] tmp_decoy_{d_i}_1 = tmp_decoy_{d_i}_0"))

            # 3) Shadowed Code Symbols: target module + 3 decoy modules
            t_timeout_init = str(rng.choice([120, 240, 360]))
            t_batch_init = str(rng.choice([8, 16, 32]))
            t_retry_init = str(rng.choice([2, 3, 4]))
            t_schema_init = str(rng.choice([101, 102, 103]))

            t_timeout_final = str(rng.choice([450, 600, 900]))
            t_batch_final = str(rng.choice([64, 128]))
            t_retry_final = str(rng.choice([5, 7, 9]))
            t_schema_final = str(rng.choice([204, 208, 212]))

            shadow_markers: List[Tuple[float, str]] = [
                (
                    0.12,
                    f"```python\n# module: mod_target (initial)\nTIMEOUT_MS = {t_timeout_init}\n"
                    f"MAX_BATCH = {t_batch_init}\nRETRY_CAP = {t_retry_init}\nSCHEMA_VER = {t_schema_init}\n```",
                ),
                (
                    0.28,
                    f"```python\n# module: mod_shadow_a\nTIMEOUT_MS = {rng.randint(1000, 9999)}\n"
                    f"MAX_BATCH = {rng.randint(200, 999)}\nRETRY_CAP = 99\nSCHEMA_VER = 999\n```",
                ),
                (
                    0.48,
                    f"```python\n# module: mod_target (mid override)\nTIMEOUT_MS = {t_timeout_final}\n"
                    f"RETRY_CAP = {t_retry_final}\n```",
                ),
                (
                    0.68,
                    f"```python\n# module: mod_shadow_b\nTIMEOUT_MS = {rng.randint(1000, 9999)}\n"
                    f"MAX_BATCH = {rng.randint(200, 999)}\nRETRY_CAP = 88\nSCHEMA_VER = 888\n```",
                ),
                (
                    0.82,
                    f"```python\n# module: mod_target (late override)\nMAX_BATCH = {t_batch_final}\n"
                    f"SCHEMA_VER = {t_schema_final}\n```",
                ),
                (
                    0.93,
                    "```python\n# module: mod_legacy\nTIMEOUT_MS = 1\nMAX_BATCH = 1\nRETRY_CAP = 0\nSCHEMA_VER = 0\n```",
                ),
            ]
            shadow_expected = {
                "TIMEOUT_MS": t_timeout_final,
                "MAX_BATCH": t_batch_final,
                "RETRY_CAP": t_retry_final,
                "SCHEMA_VER": t_schema_final,
            }

            all_markers: List[Tuple[float, str]] = []
            for idx_m, (k, v) in enumerate(mk_entries):
                frac = 0.04 + 0.91 * (idx_m / max(1, len(mk_entries) - 1))
                all_markers.append((frac, f"[REGISTRY_ENTRY] key={k} value={v}"))
            all_markers.extend(vt_markers)
            all_markers.extend(shadow_markers)

            haystack_text, est_tok = build_haystack_segments(
                mixed_chunks, estimator, body_budget, all_markers, seed=80000 + h_global
            )
            prefix_user = (
                f"Below is a large technical archive ({haystack_id}). Read every entry carefully.\n\n"
                f"{haystack_text}\n\n---\n"
            )

            q1_keys = list(mk_targets.keys())
            tasks.append(
                {
                    "task_id": f"{haystack_id}__mk_niah",
                    "haystack_id": haystack_id,
                    "depth": depth,
                    "task_type": "mk_niah",
                    "est_tokens": est_tok,
                    "messages": [
                        {"role": "system", "content": SYSTEM_HAYSTACK},
                        {
                            "role": "user",
                            "content": prefix_user
                            + f"Query: Return ONLY a JSON object mapping these exact 4 keys to their string values: {json.dumps(q1_keys)}",
                        },
                    ],
                    "expected": mk_targets,
                }
            )
            tasks.append(
                {
                    "task_id": f"{haystack_id}__vt",
                    "haystack_id": haystack_id,
                    "depth": depth,
                    "task_type": "vt",
                    "est_tokens": est_tok,
                    "messages": [
                        {"role": "system", "content": SYSTEM_HAYSTACK},
                        {
                            "role": "user",
                            "content": prefix_user
                            + 'Query: Follow the [VAR_TRACE] assignment chains and return ONLY a JSON object with the final integer values as strings for keys "reg_alpha_5" and "reg_beta_5".',
                        },
                    ],
                    "expected": {"reg_alpha_5": target_a_val, "reg_beta_5": target_b_val},
                }
            )
            tasks.append(
                {
                    "task_id": f"{haystack_id}__shadow_code",
                    "haystack_id": haystack_id,
                    "depth": depth,
                    "task_type": "shadow_code",
                    "est_tokens": est_tok,
                    "messages": [
                        {"role": "system", "content": SYSTEM_HAYSTACK},
                        {
                            "role": "user",
                            "content": prefix_user
                            + 'Query: Considering all overrides ONLY for module `mod_target` (ignoring `mod_shadow_a`, `mod_shadow_b`, `mod_legacy`), return ONLY a JSON object with string values for keys "TIMEOUT_MS", "MAX_BATCH", "RETRY_CAP", and "SCHEMA_VER".',
                        },
                    ],
                    "expected": shadow_expected,
                }
            )

    return tasks


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    # Strip markdown fences if present
    cleaned = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    for m in re.finditer(r"\{[^{}]*\}", cleaned, flags=re.DOTALL):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def grade_test2_response(content: str, expected: Dict[str, str]) -> Tuple[bool, int, int, Dict[str, Any]]:
    obj = extract_json_object(content)
    hits = 0
    total = len(expected)
    parsed_norm: Dict[str, str] = {}
    if obj is not None:
        parsed_norm = {str(k).strip(): str(v).strip() for k, v in obj.items()}
        for k, exp_v in expected.items():
            if parsed_norm.get(k) == str(exp_v):
                hits += 1
    else:
        # Conservative fallback: look for exact `"KEY": VALUE` pairs in content
        for k, exp_v in expected.items():
            pat = re.compile(rf'"{re.escape(k)}"\s*:\s*"?({re.escape(str(exp_v))})"?')
            if pat.search(content or ""):
                hits += 1
    return hits == total, hits, total, parsed_norm


# ---------------------------------------------------------------------------
# Test 3: Long-horizon autoregressive stability (LCB v6 + GPQA + GPQA-32K)
# ---------------------------------------------------------------------------

def decode_lcb_tests(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    pub = json.loads(row["public_test_cases"])
    priv_raw = row["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8")))))
    return pub + priv


def build_lcb_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    starter = (row.get("starter_code") or "").strip()
    q = row["question_content"].strip()
    if starter:
        user = (
            f"### Question:\n{q}\n\n"
            "### Format: You will use the following starter code to write the solution to the problem "
            "and enclose your code within delimiters.\n"
            f"```python\n{starter}\n```\n\n"
            "### Answer: (use the provided format with backticks)\n"
        )
    else:
        user = (
            f"### Question:\n{q}\n\n"
            "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
            "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
            "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
            "```python\n# YOUR CODE HERE\n```\n\n"
            "### Answer: (use the provided format with backticks)\n"
        )
    return [{"role": "system", "content": LCB_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def extract_code(text: str) -> str:
    if not text:
        return ""
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if py_blocks:
        return py_blocks[-1].strip()
    any_blocks = re.findall(r"```\s*\n?(.*?)```", text, flags=re.DOTALL)
    if any_blocks:
        return any_blocks[-1].strip()
    return ""


def _inject_limits(code: str) -> str:
    lines = code.splitlines(keepends=True)
    idx = 0
    while idx < len(lines):
        s = lines[idx].strip()
        if s == "" or s.startswith("#") or s.startswith("from __future__"):
            idx += 1
        else:
            break
    header = (
        "import sys as _lcb_sys\n"
        "_lcb_sys.setrecursionlimit(10**6)\n"
        "if hasattr(_lcb_sys, 'set_int_max_str_digits'): _lcb_sys.set_int_max_str_digits(0)\n"
    )
    return "".join(lines[:idx]) + header + "".join(lines[idx:])


def _norm_lines(s: str) -> List[str]:
    lines = [ln.rstrip() for ln in s.replace("\r\n", "\n").split("\n")]
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def _tokens_match(got_lines: Sequence[str], exp_lines: Sequence[str]) -> bool:
    if list(got_lines) == list(exp_lines):
        return True
    got_toks = " ".join(got_lines).split()
    exp_toks = " ".join(exp_lines).split()
    if len(got_toks) != len(exp_toks):
        return False
    for g, e in zip(got_toks, exp_toks):
        if g == e:
            continue
        try:
            gf, ef = float(g), float(e)
            if math.isfinite(gf) and math.isfinite(ef):
                if abs(gf - ef) <= max(1e-5, 1e-5 * max(abs(gf), abs(ef))):
                    continue
        except ValueError:
            pass
        return False
    return True


def grade_lcb_problem(row: Dict[str, Any], code: str, py_exec: str = sys.executable, timeout_s: int = 6) -> Tuple[bool, str, int, int]:
    tests = decode_lcb_tests(row)
    meta = json.loads(row.get("metadata") or "{}")
    if not code.strip():
        return False, "no_code", 0, len(tests)
    if tests and tests[0].get("testtype") == "functional":
        with tempfile.TemporaryDirectory(prefix="kv_lcb_func_") as td:
            harness = Path(td) / "harness.py"
            cfg_path = Path(td) / "cfg.json"
            harness.write_text(FUNC_HARNESS, encoding="utf-8")
            cfg_path.write_text(
                json.dumps(
                    {
                        "prelude": FUNC_PRELUDE,
                        "code": code,
                        "func_name": meta["func_name"],
                        "tests": tests,
                        "timeout_s": timeout_s,
                    }
                ),
                encoding="utf-8",
            )
            total_timeout = max(20, min(180, len(tests) * timeout_s + 10))
            try:
                res = subprocess.run(
                    [py_exec, str(harness), str(cfg_path)],
                    capture_output=True,
                    text=True,
                    timeout=total_timeout,
                    cwd=td,
                    env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
                )
            except subprocess.TimeoutExpired:
                return False, "timeout", 0, len(tests)
            if res.returncode != 0 or not res.stdout.strip():
                return False, f"crash:{res.returncode}", 0, len(tests)
            try:
                out = json.loads(res.stdout.strip().splitlines()[-1])
            except Exception:
                return False, "bad_harness_out", 0, len(tests)
            return bool(out["ok"]), str(out["status"]), int(out["passed"]), len(tests)

    wrapped = _inject_limits(code)
    with tempfile.TemporaryDirectory(prefix="kv_lcb_stdin_") as td:
        prog = Path(td) / "sol.py"
        prog.write_text(wrapped, encoding="utf-8")
        chk = subprocess.run([py_exec, "-m", "py_compile", str(prog)], capture_output=True, text=True, timeout=5)
        if chk.returncode != 0:
            return False, "syntax_error", 0, len(tests)
        passed = 0
        for tc in tests:
            try:
                res = subprocess.run(
                    [py_exec, str(prog)],
                    input=tc["input"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=td,
                    env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
                )
            except subprocess.TimeoutExpired:
                return False, "timeout", passed, len(tests)
            if res.returncode != 0:
                return False, f"runtime_error:{res.returncode}", passed, len(tests)
            if not _tokens_match(_norm_lines(res.stdout), _norm_lines(tc["output"])):
                return False, "wrong_answer", passed, len(tests)
            passed += 1
        return True, "pass", passed, len(tests)


def extract_gpqa_answer(text: str) -> Optional[str]:
    if not text:
        return None
    matches = re.findall(r"ANSWER\s*:\s*\$?\s*([A-D])\b", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    tail = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if tail:
        m = re.search(r"\b([A-D])\b", tail[-1])
        if m:
            return m.group(1).upper()
    return None


def build_test3_suite(
    lcb_path: Path,
    gpqa_path: Path,
    plans_dir: Path,
    crates_dir: Path,
    estimator: TokenEstimator,
) -> List[Dict[str, Any]]:
    lcb_rows = {r["question_id"]: r for r in read_jsonl(lcb_path)}
    wanted_ids = LCB_MEDIUM_IDS + LCB_HARD_IDS
    items: List[Dict[str, Any]] = []
    for qid in wanted_ids:
        if qid not in lcb_rows:
            raise FileNotFoundError(f"Missing LCB problem {qid} in {lcb_path}")
        row = lcb_rows[qid]
        items.append(
            {
                "item_id": f"lcb_{qid}",
                "suite": "lcb_v6",
                "subsuite": f"lcb_{row['difficulty']}",
                "messages": build_lcb_messages(row),
                "lcb_row": row,
            }
        )

    gpqa_list = json.loads(gpqa_path.read_text(encoding="utf-8"))[:12]
    prose_chunks = collect_corpus_chunks(plans_dir, crates_dir, kind="prose")
    prefix_32k, _ = build_haystack_segments(prose_chunks, estimator, 31500, [], seed=99001)
    for idx, g in enumerate(gpqa_list):
        msgs = [dict(m) for m in g["messages"]]
        is_long = idx >= 6
        if is_long:
            msgs[-1]["content"] = (
                "Background reference notes (ignore unrelated material and focus on the question at the end):\n\n"
                f"{prefix_32k}\n\n---\n\n{msgs[-1]['content']}"
            )
        items.append(
            {
                "item_id": f"gpqa_{g['id']}",
                "suite": "gpqa",
                "subsuite": "gpqa_32k" if is_long else "gpqa_short",
                "messages": msgs,
                "target": str(g["target"]).strip().upper(),
            }
        )
    return items


# ---------------------------------------------------------------------------
# Managed Ferro Server + HTTP Client
# ---------------------------------------------------------------------------

def is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


class FerroServer:
    """Spawn and cleanly tear down an isolated `hivengine --serve` process."""

    def __init__(
        self,
        *,
        binary: str,
        model: str,
        ple: str,
        kv_dtype: str,
        port: int,
        ctx_size: int,
        max_resident_mem: str,
        log_path: Path,
    ) -> None:
        self.binary = binary
        self.model = model
        self.ple = ple
        self.kv_dtype = kv_dtype
        self.port = port
        self.ctx_size = ctx_size
        self.max_resident_mem = max_resident_mem
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen[str]] = None
        self._log_file: Any = None
        self.model_id: str = Path(model).name

    def __enter__(self) -> "FerroServer":
        if is_port_in_use("127.0.0.1", self.port):
            raise RuntimeError(f"Port {self.port} is already in use; refusing to collide")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        cmd = [
            self.binary,
            "--serve",
            "--model",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--ctx-size",
            str(self.ctx_size),
            "--max-concurrent",
            "1",
            "--kv-dtype",
            self.kv_dtype,
            "--max-resident-mem",
            self.max_resident_mem,
            "--ple-mode",
            "mmap",
            "--ple-path",
            self.ple,
            "--disable-vision",
            "--no-menubar",
            "--soft-think-landing",
            "--loop-guard",
        ]
        log(f"Starting FerroServer kv={self.kv_dtype} on :{self.port} ...")
        self.proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        url = f"http://127.0.0.1:{self.port}/health"
        while time.time() - t0 < 180.0:
            if self.proc.poll() is not None:
                raise RuntimeError(f"FerroServer kv={self.kv_dtype} exited early rc={self.proc.returncode}")
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        try:
                            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=2.0) as mr:
                                mobj = json.loads(mr.read().decode("utf-8"))
                                if mobj.get("data"):
                                    self.model_id = str(mobj["data"][0]["id"])
                        except Exception:
                            pass
                        log(
                            f"FerroServer kv={self.kv_dtype} ready in {time.time() - t0:.1f}s "
                            f"(pid={self.proc.pid}, model={self.model_id})"
                        )
                        return self
            except Exception:
                time.sleep(1.0)
        raise TimeoutError(f"FerroServer kv={self.kv_dtype} did not become ready within 180s")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            log(f"Stopping FerroServer kv={self.kv_dtype} (pid={self.proc.pid})...")
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                log(f"SIGKILL FerroServer pid={self.proc.pid}")
                self.proc.kill()
                self.proc.wait(timeout=10.0)
        if self._log_file is not None:
            self._log_file.close()
        t0 = time.time()
        while is_port_in_use("127.0.0.1", self.port) and time.time() - t0 < 10.0:
            time.sleep(0.5)
        time.sleep(3.0)


def post_chat(
    port: int,
    model_id: str,
    messages: Sequence[Dict[str, str]],
    *,
    max_tokens: int,
    reasoning_effort: str,
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": model_id,
        "messages": list(messages),
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    wall_s = time.perf_counter() - t0
    obj = json.loads(raw)
    ch = (obj.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = obj.get("usage") or {}
    pt_det = usage.get("prompt_tokens_details") or {}
    ct_det = usage.get("completion_tokens_details") or {}
    comp_tok = int(usage.get("completion_tokens") or 0)
    return {
        "content": str(msg.get("content") or ""),
        "reasoning": str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
        "finish_reason": str(ch.get("finish_reason") or ""),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": int(pt_det.get("cached_tokens") or 0),
        "completion_tokens": comp_tok,
        "reasoning_tokens": int(ct_det.get("reasoning_tokens") or 0),
        "wall_s": round(wall_s, 3),
        "decode_tps": round(comp_tok / wall_s, 2) if wall_s > 0 and comp_tok > 0 else 0.0,
    }


def run_test2_arm(args: argparse.Namespace, arm: str, port: int, model_id: str) -> Path:
    out_path = Path(args.out_dir) / f"test2_{arm}.jsonl"
    done = {r["task_id"] for r in read_jsonl(out_path)}
    tasks = build_test2_suite(Path(args.plans_dir), Path(args.crates_dir), TokenEstimator(Path(args.model)))
    log(f"Test 2 ({arm}): {len(done)}/{len(tasks)} already done")
    for idx, t in enumerate(tasks, 1):
        if t["task_id"] in done:
            continue
        res = post_chat(port, model_id, t["messages"], max_tokens=1024, reasoning_effort="low", timeout_s=600.0)
        passed, hits, total, parsed = grade_test2_response(res["content"], t["expected"])
        row = {
            "task_id": t["task_id"],
            "haystack_id": t["haystack_id"],
            "depth": t["depth"],
            "task_type": t["task_type"],
            "passed": passed,
            "hits": hits,
            "total": total,
            "expected": t["expected"],
            "parsed": parsed,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "completion_tokens": res["completion_tokens"],
            "reasoning_tokens": res["reasoning_tokens"],
            "finish_reason": res["finish_reason"],
            "wall_s": res["wall_s"],
            "decode_tps": res["decode_tps"],
            "content": res["content"],
        }
        append_jsonl(out_path, row)
        log(
            f"Test 2 ({arm}) [{idx:02d}/{len(tasks)}] {t['task_id']}: "
            f"{'PASS' if passed else 'FAIL'} ({hits}/{total}) ptok={res['prompt_tokens']} "
            f"cached={res['cached_tokens']} tps={res['decode_tps']}"
        )
    return out_path


def run_test3_arm(args: argparse.Namespace, arm: str, port: int, model_id: str) -> Path:
    out_path = Path(args.out_dir) / f"test3_{arm}.jsonl"
    done = {r["item_id"] for r in read_jsonl(out_path)}
    items = build_test3_suite(
        Path(args.lcb_path),
        Path(args.gpqa_path),
        Path(args.plans_dir),
        Path(args.crates_dir),
        TokenEstimator(Path(args.model)),
    )
    log(f"Test 3 ({arm}): {len(done)}/{len(items)} already done")
    for idx, it in enumerate(items, 1):
        if it["item_id"] in done:
            continue
        res = post_chat(port, model_id, it["messages"], max_tokens=16384, reasoning_effort="high", timeout_s=600.0)
        if it["suite"] == "lcb_v6":
            code = extract_code(res["content"])
            passed, status, p_cnt, t_cnt = grade_lcb_problem(it["lcb_row"], code, py_exec=sys.executable)
            extra = {"tests_passed": p_cnt, "tests_total": t_cnt}
        else:
            ans = extract_gpqa_answer(res["content"])
            passed = ans == it["target"]
            status = "pass" if passed else f"wrong:{ans or 'none'}(exp:{it['target']})"
            extra = {"pred": ans, "target": it["target"]}

        row = {
            "item_id": it["item_id"],
            "suite": it["suite"],
            "subsuite": it["subsuite"],
            "passed": passed,
            "grade_status": status,
            "finish_reason": res["finish_reason"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "reasoning_tokens": res["reasoning_tokens"],
            "wall_s": res["wall_s"],
            "decode_tps": res["decode_tps"],
            "content": res["content"],
            "reasoning": res["reasoning"],
            **extra,
        }
        append_jsonl(out_path, row)
        log(
            f"Test 3 ({arm}) [{idx:02d}/{len(items)}] {it['item_id']} ({it['subsuite']}): "
            f"{'PASS' if passed else 'FAIL'} [{status}] ctok={res['completion_tokens']} "
            f"rtok={res['reasoning_tokens']} tps={res['decode_tps']}"
        )
    return out_path


# ---------------------------------------------------------------------------
# Analysis & Report
# ---------------------------------------------------------------------------

def first_divergence_index(a: str, b: str) -> Optional[int]:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def paired_flips(f16_rows: Sequence[Dict[str, Any]], q8_rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    by_f16 = {r[key]: r for r in f16_rows}
    by_q8 = {r[key]: r for r in q8_rows}
    common = [k for k in by_f16 if k in by_q8]
    both_pass = f16_only = q8_only = both_fail = 0
    reg_ids: List[str] = []
    gain_ids: List[str] = []
    for k in common:
        p1 = bool(by_f16[k]["passed"])
        p2 = bool(by_q8[k]["passed"])
        if p1 and p2:
            both_pass += 1
        elif p1 and not p2:
            f16_only += 1
            reg_ids.append(k)
        elif not p1 and p2:
            q8_only += 1
            gain_ids.append(k)
        else:
            both_fail += 1
    return {
        "n": len(common),
        "both_pass": both_pass,
        "f16_only": f16_only,
        "q8_only": q8_only,
        "both_fail": both_fail,
        "f16_pass": both_pass + f16_only,
        "q8_pass": both_pass + q8_only,
        "reg_ids": reg_ids,
        "gain_ids": gain_ids,
    }


def evaluate_verdict(
    t1_depths: Sequence[Dict[str, Any]],
    t2_summary: Dict[str, Any],
    t3_summary: Dict[str, Any],
) -> Dict[str, Any]:
    reasons: List[str] = []
    t1_ok = True
    for d in t1_depths:
        if d["nonfinite"] != 0:
            t1_ok = False
            reasons.append(f"Test1 depth={d['depth']} nonfinite={d['nonfinite']}")
        if d["depth"] >= 131072 and (d["mean_kl"] >= 0.001 or d["top1_pct"] < 99.0):
            t1_ok = False
            reasons.append(f"Test1 depth={d['depth']} mean_kl={d['mean_kl']:.6f} top1={d['top1_pct']:.2f}%")

    t2_ok = True
    if t2_summary["n"] > 0:
        if abs(t2_summary["delta_atomic_pp"]) > 0.5 or t2_summary["flips"]["f16_only"] > t2_summary["flips"]["q8_only"] + 1:
            t2_ok = False
            reasons.append(
                f"Test2 delta_atomic={t2_summary['delta_atomic_pp']:+.2f}pp "
                f"flips(f16_only={t2_summary['flips']['f16_only']}, q8_only={t2_summary['flips']['q8_only']})"
            )

    t3_ok = True
    if t3_summary["n"] > 0:
        if (
            t3_summary["flips"]["f16_only"] > t3_summary["flips"]["q8_only"] + 1
            or t3_summary["think_inflation_pct"] >= 5.0
        ):
            t3_ok = False
            reasons.append(
                f"Test3 flips(f16_only={t3_summary['flips']['f16_only']}, q8_only={t3_summary['flips']['q8_only']}) "
                f"think_inflation={t3_summary['think_inflation_pct']:+.2f}%"
            )

    overall = "Q8_KV_LOSSLESS_PASS" if (t1_ok and t2_ok and t3_ok) else "Q8_KV_NEEDS_UPGRADE"
    return {"verdict": overall, "t1_pass": t1_ok, "t2_pass": t2_ok, "t3_pass": t3_ok, "reasons": reasons}


def generate_report(out_dir: Path) -> Dict[str, Any]:
    t1_dir = out_dir / "test1_depth"
    t1_depths = []
    if t1_dir.is_dir():
        for d in TEST1_DEPTHS:
            mp = t1_dir / f"depth_{d}" / "metrics.json"
            if mp.is_file():
                t1_depths.append(json.loads(mp.read_text(encoding="utf-8")))

    t2_f16 = read_jsonl(out_dir / "test2_f16.jsonl")
    t2_q8 = read_jsonl(out_dir / "test2_q8.jsonl")
    t2_flips = paired_flips(t2_f16, t2_q8, "task_id")
    f16_hits = sum(r["hits"] for r in t2_f16)
    f16_tot = sum(r["total"] for r in t2_f16)
    q8_hits = sum(r["hits"] for r in t2_q8)
    q8_tot = sum(r["total"] for r in t2_q8)
    f16_atomic = 100.0 * f16_hits / f16_tot if f16_tot else 0.0
    q8_atomic = 100.0 * q8_hits / q8_tot if q8_tot else 0.0
    t2_summary = {
        "n": t2_flips["n"],
        "f16_atomic_pct": round(f16_atomic, 2),
        "q8_atomic_pct": round(q8_atomic, 2),
        "delta_atomic_pp": round(q8_atomic - f16_atomic, 2),
        "f16_hits": f16_hits,
        "q8_hits": q8_hits,
        "atomic_total": f16_tot,
        "flips": t2_flips,
    }

    t3_f16 = read_jsonl(out_dir / "test3_f16.jsonl")
    t3_q8 = read_jsonl(out_dir / "test3_q8.jsonl")
    t3_flips = paired_flips(t3_f16, t3_q8, "item_id")
    by_f16 = {r["item_id"]: r for r in t3_f16}
    by_q8 = {r["item_id"]: r for r in t3_q8}
    common = [k for k in by_f16 if k in by_q8]
    exact_same = 0
    div_indices: List[int] = []
    rtok_f16: List[int] = []
    rtok_q8: List[int] = []
    tps_f16: List[float] = []
    tps_q8: List[float] = []
    for k in common:
        a, b = by_f16[k], by_q8[k]
        s_a = a.get("reasoning", "") + "\n" + a.get("content", "")
        s_b = b.get("reasoning", "") + "\n" + b.get("content", "")
        div = first_divergence_index(s_a, s_b)
        if div is None:
            exact_same += 1
        else:
            div_indices.append(div)
        rtok_f16.append(int(a.get("reasoning_tokens") or 0))
        rtok_q8.append(int(b.get("reasoning_tokens") or 0))
        if a.get("decode_tps", 0) > 0:
            tps_f16.append(float(a["decode_tps"]))
        if b.get("decode_tps", 0) > 0:
            tps_q8.append(float(b["decode_tps"]))

    mean_rt_f16 = statistics.mean(rtok_f16) if rtok_f16 else 0.0
    mean_rt_q8 = statistics.mean(rtok_q8) if rtok_q8 else 0.0
    think_infl = ((mean_rt_q8 - mean_rt_f16) / mean_rt_f16 * 100.0) if mean_rt_f16 > 0 else 0.0
    t3_summary = {
        "n": t3_flips["n"],
        "flips": t3_flips,
        "exact_identical": exact_same,
        "median_first_div_char": int(statistics.median(div_indices)) if div_indices else None,
        "mean_rtok_f16": round(mean_rt_f16, 1),
        "mean_rtok_q8": round(mean_rt_q8, 1),
        "think_inflation_pct": round(think_infl, 2),
        "mean_tps_f16": round(statistics.mean(tps_f16), 2) if tps_f16 else 0.0,
        "mean_tps_q8": round(statistics.mean(tps_q8), 2) if tps_q8 else 0.0,
    }

    verdict = evaluate_verdict(t1_depths, t2_summary, t3_summary)
    summary = {"test1": t1_depths, "test2": t2_summary, "test3": t3_summary, "verdict": verdict}
    atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")

    lines = [
        "# Paired FP16-KV vs Q8-KV Holy Grail Report",
        "",
        f"- **Verdict:** `{verdict['verdict']}` (`t1={verdict['t1_pass']}`, `t2={verdict['t2_pass']}`, `t3={verdict['t3_pass']}`)",
        f"- **Model:** `Qwen4-35B-A3B Q1-DL1` (`dl1_4.5b`, `23.46 GiB` + mmap BF16 PLE, M5 Max 128 GiB)",
        "",
        "## Test 1 — Depth-Scaled Teacher-Forced Divergence (FP16 vs Q8 KV)",
        "| Depth | Rows | Top-1 | Top-5 | Mean KL | Prefill KL | Decode KL | Confident (p>=0.5) Top-1 | Max Miss KL |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in t1_depths:
        lines.append(
            f"| {d['depth']:,} | {d['rows']} | {d['top1_pct']:.2f}% | {d['top5_pct']:.2f}% | "
            f"{d['mean_kl']:.6f} | {d['prefill_kl']:.6f} | {d['decode_kl']:.6f} | "
            f"{d['confident_top1_pct']:.2f}% | {d['max_miss_kl']:.6f} |"
        )
    lines += [
        "",
        "## Test 2 — Hard Distractor Retrieval & Multi-Hop Tracking",
        f"- **Tasks:** `{t2_summary['n']}` (`{t2_summary['atomic_total']}` atomic checks across 32K / 128K / 248K)",
        f"- **Atomic accuracy:** FP16 `{t2_summary['f16_atomic_pct']:.2f}%` ({t2_summary['f16_hits']}/{t2_summary['atomic_total']}) vs "
        f"Q8 `{t2_summary['q8_atomic_pct']:.2f}%` ({t2_summary['q8_hits']}/{t2_summary['atomic_total']}) (`Δ = {t2_summary['delta_atomic_pp']:+.2f} pp`)",
        f"- **Task flips:** both_pass={t2_flips['both_pass']}, f16_only={t2_flips['f16_only']}, q8_only={t2_flips['q8_only']}, both_fail={t2_flips['both_fail']}",
        "",
        "## Test 3 — Long-Horizon Autoregressive Stability (`T=0`)",
        f"- **Problems:** `{t3_summary['n']}` (12 LCB v6 + 6 GPQA-short + 6 GPQA-32K)",
        f"- **Pass count:** FP16 `{t3_flips['f16_pass']}/{t3_flips['n']}` vs Q8 `{t3_flips['q8_pass']}/{t3_flips['n']}` "
        f"(both_pass={t3_flips['both_pass']}, f16_only={t3_flips['f16_only']}, q8_only={t3_flips['q8_only']})",
        f"- **Exact identical outputs:** `{t3_summary['exact_identical']}/{t3_summary['n']}` (median first-div char: `{t3_summary['median_first_div_char']}`)",
        f"- **Thinking tokens (mean):** FP16 `{t3_summary['mean_rtok_f16']}` vs Q8 `{t3_summary['mean_rtok_q8']}` (`inflation = {t3_summary['think_inflation_pct']:+.2f}%`)",
        f"- **Decode speed (mean):** FP16 `{t3_summary['mean_tps_f16']} tok/s` vs Q8 `{t3_summary['mean_tps_q8']} tok/s`",
    ]
    if verdict["reasons"]:
        lines += ["", "## Failure Reasons"] + [f"- {r}" for r in verdict["reasons"]]
    atomic_write_text(out_dir / "REPORT.md", "\n".join(lines) + "\n")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Paired FP16-KV vs Q8-KV Holy Grail degradation suite")
    ap.add_argument("cmd", nargs="?", default="all", choices=("test1", "test2", "test3", "report", "all"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ple", default=DEFAULT_PLE)
    ap.add_argument("--plans-dir", default=DEFAULT_PLANS_DIR)
    ap.add_argument("--crates-dir", default=DEFAULT_CRATES_DIR)
    ap.add_argument("--lcb-path", default=DEFAULT_LCB_PATH)
    ap.add_argument("--gpqa-path", default=DEFAULT_GPQA_PATH)
    ap.add_argument("--ctx-size", type=int, default=262144)
    ap.add_argument("--max-resident-mem", default="48GB")
    ap.add_argument("--port", type=int, default=18691)
    ap.add_argument("--arm", choices=("f16", "q8"), default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        est = TokenEstimator(Path(args.model))
        t1_info = [
            (d, [p["est_body_tok"] for p in build_test1_prompts(d, Path(args.plans_dir), Path(args.crates_dir), est)])
            for d in TEST1_DEPTHS
        ]
        t2_tasks = build_test2_suite(Path(args.plans_dir), Path(args.crates_dir), est)
        t3_items = build_test3_suite(
            Path(args.lcb_path), Path(args.gpqa_path), Path(args.plans_dir), Path(args.crates_dir), est
        )
        print(
            json.dumps(
                {
                    "tokenizer_mode": est.mode,
                    "test1_body_tokens": t1_info,
                    "test2_tasks": len(t2_tasks),
                    "test2_atomic": sum(len(t["expected"]) for t in t2_tasks),
                    "test3_items": len(t3_items),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "report":
        s = generate_report(out_dir)
        print(json.dumps(s["verdict"], indent=2))
        return 0

    if args.cmd == "test1":
        run_test1(args)
        return 0

    if args.cmd in ("test2", "test3") and args.arm is not None:
        with FerroServer(
            binary=args.bin,
            model=args.model,
            ple=args.ple,
            kv_dtype=args.arm,
            port=args.port,
            ctx_size=args.ctx_size,
            max_resident_mem=args.max_resident_mem,
            log_path=out_dir / f"server_{args.arm}.log",
        ) as srv:
            if args.cmd == "test2":
                run_test2_arm(args, args.arm, args.port, srv.model_id)
            else:
                run_test3_arm(args, args.arm, args.port, srv.model_id)
        return 0

    if args.cmd == "all":
        run_test1(args)
        for arm in ("f16", "q8"):
            with FerroServer(
                binary=args.bin,
                model=args.model,
                ple=args.ple,
                kv_dtype=arm,
                port=args.port,
                ctx_size=args.ctx_size,
                max_resident_mem=args.max_resident_mem,
                log_path=out_dir / f"server_{arm}.log",
            ) as srv:
                run_test2_arm(args, arm, args.port, srv.model_id)
                run_test3_arm(args, arm, args.port, srv.model_id)
        s = generate_report(out_dir)
        print(json.dumps(s["verdict"], indent=2))
        return 0

    ap.error("--arm is required for standalone test2/test3 without `all`")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
