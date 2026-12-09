#!/usr/bin/env python3
"""Crash-resumable Colab-CLI driver that cooks the `Q1-DL1` pack for Qwen4-35B-A3B.

`Q1-DL1` = full `Q1` non-MoE precision (BF16 DeltaNet/QSA/shared expert/embed, T8 lm_head) + a pure
3-tier `[T8, T6, <t4_codec>]` routed MoE (default `dl1_4.5b`, zero 4-bit / zero `dl1_3b`), cooked on a
code/tool-balanced calibration set that is strictly disjoint from a fixed blind `sealed_clean_256.jsonl`.

Stages (each writes `<work>/stage_<name>.done`, so re-running resumes):
  phase0   download PLE shards + tokenizer, build `calib_1024_bal.jsonl`, gather PLE, drop PLE-only shards
  teacher  download text-core shards, layer-streamed BF16 teacher + calib scan (<10 GiB VRAM)
  ptq      `run_qwen4_ptq_gpu(sku="q1-dl1")`
  qad      `run_qwen4_qad_gpu(mode="step3a")` + hard Gate G2
  eval     per-domain / per-teacher-confidence breakdown on the blind sealed set

Public Hugging Face repos are ALWAYS fetched with `token=False`; any stored HF token is removed from the env.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

for _tok_env in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(_tok_env, None)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from .qwen4_source import DEFAULT_QWEN4_REPO_ID, NEXT_ATTN_HC_MIXED_LAYERS  # noqa: E402

STAGES = ("phase0", "teacher", "ptq", "qad", "eval")
QWEN4_EOS = 248_044
SEQ_LEN = 512
NGRAM = 32
MAX_WINDOWS_PER_DOC = 2
MAX_SEALED_DOC_FREQ = 3  # n-grams present in more sequences than this are template boilerplate, not content
CALIB_QUOTAS: Dict[str, int] = {"code": 200, "tool": 200, "math": 180, "chat": 180, "prose": 136}
ROLLOUT_TARGET = 128


def _log(msg: str) -> None:
    print(f"[colab_q1_dl1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _free_gib(path: str = "/content") -> float:
    p = path if os.path.exists(path) else "/"
    return shutil.disk_usage(p).free / (1024**3)


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Hugging Face downloads (token=False ALWAYS)
# ---------------------------------------------------------------------------


def _load_index(repo_id: str, src_dir: Path) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(repo_id, "model.safetensors.index.json", local_dir=str(src_dir), token=False)
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _download(repo_id: str, src_dir: Path, patterns: Sequence[str]) -> None:
    from huggingface_hub import snapshot_download

    last: Optional[BaseException] = None
    for attempt in range(1, 5):
        try:
            snapshot_download(
                repo_id=repo_id, local_dir=str(src_dir), allow_patterns=list(patterns), token=False, max_workers=8
            )
            return
        except BaseException as exc:  # noqa: BLE001 - retry transient network errors
            last = exc
            _log(f"download attempt {attempt} failed: {exc!r}")
            time.sleep(10 * attempt)
    raise RuntimeError(f"download failed after retries: {last!r}")


TOKENIZER_PATTERNS = (
    "config.json",
    "generation_config.json",
    "tokenizer*",
    "special_tokens_map.json",
    "tiktoken.model",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "tokenizer-compat/*",
    "chat_template*",
    "model.safetensors.index.json",
)


# ---------------------------------------------------------------------------
# Calibration corpus (code/tool balanced, disjoint from the fixed sealed set)
# ---------------------------------------------------------------------------


def _ngram_hashes(ids: Sequence[int], n: int = NGRAM) -> List[int]:
    out: List[int] = []
    for i in range(0, len(ids) - n + 1):
        out.append(hash(tuple(ids[i : i + n])))
    return out


def build_sealed_guard(sealed_seqs: Sequence[Sequence[int]]) -> Tuple[Set[int], Set[str]]:
    """Return (content n-gram hashes seen in <= MAX_SEALED_DOC_FREQ sealed seqs, exact sequence hashes)."""
    doc_freq: Counter = Counter()
    exact: Set[str] = set()
    for s in sealed_seqs:
        exact.add(hashlib.sha256(",".join(map(str, s)).encode("ascii")).hexdigest())
        doc_freq.update(set(_ngram_hashes(s)))
    content = {h for h, c in doc_freq.items() if c <= MAX_SEALED_DOC_FREQ}
    return content, exact


def _stream_domain_items(domain: str, want: int, seed: int) -> List[Dict[str, Any]]:
    """Stream public rows for one domain with `token=False` (resilient fallbacks, deterministic shuffle)."""
    from datasets import load_dataset

    out: List[Dict[str, Any]] = []

    def _take(name: str, cfg: Optional[str], split: str, fn: Any, limit: int) -> None:
        got = 0
        try:
            ds = (
                load_dataset(name, cfg, split=split, streaming=True, token=False)
                if cfg
                else load_dataset(name, split=split, streaming=True, token=False)
            )
            for row in ds:
                item = fn(row)
                if item is not None:
                    out.append(item)
                    got += 1
                    if got >= limit:
                        break
        except Exception as exc:  # noqa: BLE001
            _log(f"warning: {name} failed ({exc!r})")
        _log(f"  {domain}: {name} -> {got} rows")

    s = lambda v: str(v or "").strip()  # noqa: E731
    if domain == "code":
        _take(
            "iamtarun/python_code_instructions_18k_alpaca", None, "train",
            lambda r: {"domain": "code", "prompt": s(r.get("instruction")) + ("\n" + s(r.get("input")) if s(r.get("input")) else ""), "response": s(r.get("output"))}
            if r.get("instruction") and r.get("output") else None,
            want,
        )
        if len(out) < want:
            _take(
                "sahil2801/CodeAlpaca-20k", None, "train",
                lambda r: {"domain": "code", "prompt": s(r.get("instruction")), "response": s(r.get("output"))}
                if r.get("instruction") and r.get("output") else None,
                want - len(out),
            )
        if len(out) < want:
            _take(
                "google-research-datasets/mbpp", "sanitized", "train",
                lambda r: {"domain": "code", "prompt": s(r.get("prompt")), "response": s(r.get("code"))}
                if r.get("prompt") and r.get("code") else None,
                want - len(out),
            )
    elif domain == "tool":
        def _tool(r: dict) -> Optional[Dict[str, Any]]:
            q = s(r.get("query") or r.get("system"))
            a = s(r.get("answers") or r.get("chat"))
            if not q or not a:
                return None
            tools = None
            if r.get("tools"):
                try:
                    parsed = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
                    if isinstance(parsed, list):
                        tools = parsed[:4]
                except Exception:  # noqa: BLE001
                    tools = None
            return {"domain": "tool", "prompt": q, "response": a, "tools": tools}

        _take("Salesforce/xlam-function-calling-60k", None, "train", _tool, want)
        if len(out) < want:
            _take("glaiveai/glaive-function-calling-v2", None, "train", _tool, want - len(out))
    elif domain == "math":
        _take(
            "openai/gsm8k", "main", "train",
            lambda r: {"domain": "math", "prompt": s(r.get("question")), "response": s(r.get("answer"))}
            if r.get("question") and r.get("answer") else None,
            want,
        )
        if len(out) < want:
            _take(
                "meta-math/MetaMathQA", None, "train",
                lambda r: {"domain": "math", "prompt": s(r.get("query")), "response": s(r.get("response"))}
                if r.get("query") and r.get("response") else None,
                want - len(out),
            )
    elif domain == "chat":
        _take(
            "HuggingFaceH4/ultrachat_200k", None, "train_sft",
            lambda r: {"domain": "chat", "messages": r["messages"]}
            if isinstance(r.get("messages"), list) and len(r["messages"]) >= 2 else None,
            want,
        )
    elif domain == "prose":
        try:
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True, token=False)
            buf: List[str] = []
            chars = 0
            for row in ds:
                t = str(row.get("text", "")).strip()
                if not t or t.startswith("="):
                    continue
                buf.append(t)
                chars += len(t)
                if chars >= 2600:
                    out.append({"domain": "prose", "text": "\n\n".join(buf)})
                    buf, chars = [], 0
                    if len(out) >= want:
                        break
        except Exception as exc:  # noqa: BLE001
            _log(f"warning: wikitext failed ({exc!r})")
        _log(f"  prose: wikitext -> {len(out)} rows")
    else:
        raise ValueError(domain)
    random.Random(seed ^ (zlib.crc32(domain.encode()) & 0xFFFF)).shuffle(out)
    return out


def _pack_domain(
    items: Sequence[Dict[str, Any]],
    quota: int,
    encode_fn: Any,
    domain: str,
    guard_ngrams: Set[int],
    guard_exact: Set[str],
    excluded_norm: Sequence[str],
    seen_hashes: Set[str],
    effort_offset: int,
) -> List[Dict[str, Any]]:
    """Pack `quota` zero-EOS 512-token windows for one domain, rejecting sealed/benchmark overlap."""
    from .qwen4_prep_corpus import (
        QWEN4_REASONING_EFFORTS,
        _make_messages_and_tools,
        _norm_text,
        _tokens_hash,
    )

    recs: List[Dict[str, Any]] = []
    rejected = Counter()
    pend_msgs: List[Dict[str, Any]] = []
    pend_tools: Optional[List[Dict[str, Any]]] = None
    pend_hashes: List[str] = []
    pend_effort = "high"

    def _accept(ids: Sequence[int], effort: str, src_hashes: Sequence[str]) -> bool:
        pos = 0
        took = 0
        while pos + SEQ_LEN <= len(ids) and len(recs) < quota and took < MAX_WINDOWS_PER_DOC:
            chunk = [int(t) for t in ids[pos : pos + SEQ_LEN]]
            pos += SEQ_LEN
            fp = _tokens_hash(chunk)
            if fp in seen_hashes or fp in guard_exact:
                rejected["dup"] += 1
                continue
            if any(h in guard_ngrams for h in _ngram_hashes(chunk)):
                rejected["sealed_ngram"] += 1
                continue
            seen_hashes.add(fp)
            recs.append(
                {"input_ids": chunk, "domain": domain, "effort": effort, "sha256": fp, "source_sha256s": sorted(set(src_hashes))}
            )
            took += 1
        return took > 0

    for k, item in enumerate(items):
        if len(recs) >= quota:
            break
        blob = _norm_text(json.dumps(item, sort_keys=True, ensure_ascii=False))
        if excluded_norm and any(ex in blob for ex in excluded_norm):
            rejected["excluded_prompt"] += 1
            continue
        src_fp = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        effort = QWEN4_REASONING_EFFORTS[(effort_offset + k) % len(QWEN4_REASONING_EFFORTS)]
        msgs, tools = _make_messages_and_tools(item, effort_offset + k)
        ids = [int(t) for t in encode_fn(msgs, effort=effort, tools=tools) if int(t) != QWEN4_EOS]
        if len(ids) < 16:
            continue
        if len(ids) >= SEQ_LEN:
            _accept(ids, effort, [src_fp])
            continue
        if not pend_msgs:
            pend_effort, pend_tools, pend_hashes = effort, tools, []
        pend_msgs.extend(msgs)
        if pend_tools is None and tools is not None:
            pend_tools = tools
        pend_hashes.append(src_fp)
        est = sum(len(str(m.get("content", ""))) for m in pend_msgs)
        if est >= SEQ_LEN * 3:
            merged = [int(t) for t in encode_fn(pend_msgs, effort=pend_effort, tools=pend_tools) if int(t) != QWEN4_EOS]
            if len(merged) >= SEQ_LEN:
                _accept(merged, pend_effort, pend_hashes)
                pend_msgs, pend_tools, pend_hashes = [], None, []
    _log(f"  packed {domain}: {len(recs)}/{quota} windows (rejected: {dict(rejected)})")
    if len(recs) < quota:
        raise RuntimeError(f"domain {domain}: only {len(recs)} of {quota} windows packed; stream more rows")
    return recs


def build_calib_balanced(
    src_dir: Path,
    out_path: Path,
    sealed_jsonl: Path,
    rollouts_jsonl: Path,
    exclude_prompt_files: Sequence[Path],
    seed: int,
) -> Dict[str, Any]:
    from .qwen4_ple_gather import load_token_sequences_jsonl
    from .qwen4_prep_corpus import Qwen4TokenizerAdapter, _norm_text, load_excluded_prompt_strings

    tok = Qwen4TokenizerAdapter(str(src_dir), require_official_template=True)
    _log(f"tokenizer template engine: {tok.template_engine}")
    sealed_seqs = load_token_sequences_jsonl(sealed_jsonl)
    guard_ngrams, guard_exact = build_sealed_guard(sealed_seqs)
    _log(f"sealed guard: {len(guard_ngrams)} content {NGRAM}-grams, {len(guard_exact)} exact hashes")
    excluded = [_norm_text(s) for s in load_excluded_prompt_strings([str(p) for p in exclude_prompt_files])]
    _log(f"excluded benchmark prompts: {len(excluded)}")

    seen: Set[str] = set()
    all_recs: List[Dict[str, Any]] = []
    for di, (domain, quota) in enumerate(CALIB_QUOTAS.items()):
        want = quota * 12 if domain in ("code", "tool", "math") else quota * 8
        _log(f"streaming {domain} rows (want ~{want})")
        items = _stream_domain_items(domain, want, seed)
        all_recs.extend(
            _pack_domain(items, quota, tok.encode_messages, domain, guard_ngrams, guard_exact, excluded, seen, 7 * di)
        )

    # On-policy teacher rollouts (already fixed-length, EOS-free); must also be sealed-disjoint.
    rolls: List[Dict[str, Any]] = []
    for line in rollouts_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ids = [int(t) for t in r["input_ids"]]
        if len(ids) != SEQ_LEN or QWEN4_EOS in ids:
            continue
        fp = hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()
        if fp in seen or fp in guard_exact or any(h in guard_ngrams for h in _ngram_hashes(ids)):
            continue
        seen.add(fp)
        rolls.append({"input_ids": ids, "domain": str(r.get("domain", "rollout")), "effort": str(r.get("effort", "high")), "sha256": fp})
        if len(rolls) >= ROLLOUT_TARGET:
            break
    _log(f"rollouts accepted: {len(rolls)}/{ROLLOUT_TARGET}")
    all_recs.extend(rolls)
    random.Random(seed).shuffle(all_recs)

    for r in all_recs:
        if QWEN4_EOS in r["input_ids"] or len(r["input_ids"]) != SEQ_LEN:
            raise AssertionError("EOS / length violation in calib")
        if any(h in guard_ngrams for h in _ngram_hashes(r["input_ids"])):
            raise AssertionError("sealed n-gram overlap in calib")
    if len({r["sha256"] for r in all_recs}) != len(all_recs):
        raise AssertionError("duplicate calib windows")

    lines = [
        json.dumps({"input_ids": r["input_ids"], "domain": r["domain"], "effort": r["effort"], "sha256": r["sha256"]})
        for r in all_recs
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    doms = Counter(r["domain"] for r in all_recs)
    manifest = {
        "n": len(all_recs),
        "seq_len": SEQ_LEN,
        "domains": dict(sorted(doms.items())),
        "template_engine": tok.template_engine,
        "sealed_disjoint": True,
        "ngram": NGRAM,
    }
    _log(f"calib built: {manifest}")
    return manifest


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_phase0(a: argparse.Namespace, work: Path, src: Path) -> None:
    from .qwen4_ple_gather import gather_ple_corpus_from_source, load_token_sequences_jsonl
    from .qwen4_source import select_ple_only_cleanup_shards, select_ple_shards

    idx = _load_index(a.repo_id, src)
    _log(f"free disk {_free_gib():.1f} GiB; downloading PLE shards + tokenizer (token=False)")
    _download(a.repo_id, src, list(TOKENIZER_PATTERNS) + select_ple_shards(idx))
    calib_path = work / "calib_1024_bal.jsonl"
    if not calib_path.is_file():
        excl = sorted(Path(a.exclude_dir).glob("*.json")) if a.exclude_dir else []
        man = build_calib_balanced(src, calib_path, Path(a.sealed_jsonl), Path(a.rollouts_jsonl), excl, a.seed)
        _atomic_json(work / "reports" / "calib_1024_bal_manifest.json", man)
    ple_dir = work / "ple_cache"
    if not (ple_dir / "ple_bf16.safetensors").is_file():
        seqs = load_token_sequences_jsonl(calib_path) + load_token_sequences_jsonl(a.sealed_jsonl)
        rep = gather_ple_corpus_from_source(src, seqs, ple_dir)
        _log(f"PLE gathered: {rep['n_seqs']} seqs, q8_rel_rms={rep['q8_rel_rms']:.5f}")
    for fn in select_ple_only_cleanup_shards(idx, include_vision=False):
        pth = src / fn
        if pth.exists():
            pth.unlink()
            _log(f"deleted PLE-only shard {fn}")
    _log(f"free disk {_free_gib():.1f} GiB after phase0")


def stage_teacher(a: argparse.Namespace, work: Path, src_dir: Path) -> None:
    import torch

    from .qwen4_decomp import (
        _compute_teacher_top64_from_x_final,
        _eval_kl_top1_detailed_against_teacher_cache,
        _load_ple_gathered_torch,
        summarize_zipf_curve,
    )
    from .qwen4_ple_gather import load_token_sequences_jsonl
    from .qwen4_source import Qwen4TextModel, StreamingQwen4Source, select_text_core_shards

    if not getattr(a, "skip_download", False):
        idx = _load_index(a.repo_id, src_dir)
        _log(f"free disk {_free_gib():.1f} GiB; downloading text-core shards (token=False)")
        _download(a.repo_id, src_dir, ["config.json", "model.safetensors.index.json"] + select_text_core_shards(idx, include_vision=False))

    dev = a.device
    calib_seqs = load_token_sequences_jsonl(work / "calib_1024_bal.jsonl")
    sealed_seqs = load_token_sequences_jsonl(a.sealed_jsonl)
    n_calib, n_sealed = len(calib_seqs), len(sealed_seqs)
    seq_len = len(calib_seqs[0])
    calib_ids = torch.tensor(calib_seqs, dtype=torch.long)
    sealed_ids = torch.tensor(sealed_seqs, dtype=torch.long)

    ple_flat, lens = _load_ple_gathered_torch(work / "ple_cache" / "ple_bf16.safetensors")
    if len(lens) != n_calib + n_sealed:
        raise ValueError(f"PLE cache has {len(lens)} seqs, expected {n_calib + n_sealed}")
    ple_dim = int(ple_flat.shape[-1])
    ple_calib = ple_flat[: n_calib * seq_len].reshape(n_calib, seq_len, ple_dim)
    ple_sealed = ple_flat[n_calib * seq_len :].reshape(n_sealed, seq_len, ple_dim)

    src = StreamingQwen4Source(src_dir)
    model = Qwen4TextModel.from_source_streaming_shell(src, device=dev, dtype=torch.bfloat16)
    cfg = model.config
    n_layers, n_exp, inter, hidden = cfg.num_hidden_layers, cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
    _log(f"BF16 shell ready ({n_layers}L, {n_exp}E); streaming layers one at a time")

    def _embed_chunked(ids: Any, chunk: int = 128) -> Any:
        n_s, t_l = int(ids.shape[0]), int(ids.shape[1])
        out = torch.empty((n_s, t_l, cfg.hc_width), device="cpu", dtype=torch.bfloat16)
        for i0 in range(0, n_s, chunk):
            i1 = min(i0 + chunk, n_s)
            out[i0:i1].copy_(model.embed_to_h(ids[i0:i1]).to("cpu"))
        return out

    h_calib = _embed_chunked(calib_ids)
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

    t0 = time.monotonic()
    for l_idx in range(n_layers):
        ld = Qwen4TextModel.load_layer_from_source(src, l_idx, device=dev, dtype=torch.bfloat16)
        model.layers[l_idx] = ld
        d = torch.device(dev)
        hit = torch.zeros(n_exp, dtype=torch.float64, device=d)
        g2s = torch.zeros(n_exp, dtype=torch.float64, device=d)
        g4s = torch.zeros(n_exp, dtype=torch.float64, device=d)
        sgu = torch.zeros(n_exp, dtype=torch.float64, device=d)
        sdn = torch.zeros(n_exp, dtype=torch.float64, device=d)
        hdn = torch.zeros((n_exp, inter), dtype=torch.float64, device=d)
        hdn_cnt = torch.zeros(n_exp, dtype=torch.float64, device=d)
        hgu = torch.zeros(hidden, dtype=torch.float64, device=d)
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
            hit[e] += float(rw.shape[0])
            g2s[e] += g2.sum().to(torch.float64)
            g4s[e] += (g2 * g2).sum().to(torch.float64)
            sig = torch.sigmoid(g)
            silu = g * sig
            in_b = (silu * u).abs() <= 65504.0
            df_dg = torch.where(in_b, u * sig * (1.0 + g * (1.0 - sig)), torch.zeros_like(g))
            df_du = torch.where(in_b, silu, torch.zeros_like(g))
            sgu[e] += (g2 * (df_dg.pow(2) + df_du.pow(2)).sum(dim=-1)).sum().to(torch.float64)
            sdn[e] += (g2 * mid.pow(2).sum(dim=-1)).sum().to(torch.float64)
            hdn[e] += (mid.pow(2) * g2.unsqueeze(-1)).sum(dim=0).to(torch.float64)
            hdn_cnt[e] += g2.sum().to(torch.float64)

        pb_c = ple_calib if cfg.ple_layer_idx == l_idx else None
        pb_s = ple_sealed if cfg.ple_layer_idx == l_idx else None
        _, tap_l = model.forward_layer_all(
            l_idx, h_calib, ple_all=pb_c, batch_size=a.batch_size, stats_hook=_hook, capture_x_attn=(l_idx in tap_set)
        )
        if tap_l is not None:
            taps[l_idx] = tap_l
        model.forward_layer_all(l_idx, h_sealed, ple_all=pb_s, batch_size=a.batch_size)

        hit_counts.append([int(x) for x in hit.cpu().tolist()])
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
        del ld, hit, g2s, g4s, sgu, sdn, hdn, hdn_cnt, hgu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _log(f"teacher+scan L{l_idx:02d}/{n_layers - 1} done ({time.monotonic() - t0:.0f}s, free disk {_free_gib():.0f} GiB)")

    x_sealed = model.final_x_all(h_sealed, batch_size=a.batch_size)
    sealed_teacher = _compute_teacher_top64_from_x_final(model, x_sealed, batch_size=a.logit_batch_size)
    tdir = work / "teacher_cache"
    _atomic_torch_save(tdir / "sealed_clean_256_teacher.pt", sealed_teacher)
    stats = _eval_kl_top1_detailed_against_teacher_cache(
        model, x_sealed, sealed_teacher, input_ids=sealed_ids, batch_size=a.logit_batch_size
    )
    _log(f"BF16 teacher on sealed: CE={stats.get('ce', 0):.4f} PPL={stats.get('ppl', 0):.3f} (self-KL={stats['kl']:.2e})")
    del x_sealed, h_sealed

    x_calib = model.final_x_all(h_calib, batch_size=a.batch_size)
    calib_teacher = _compute_teacher_top64_from_x_final(model, x_calib, batch_size=a.logit_batch_size)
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
    _atomic_json(
        work / "reports" / "calib_1024_scan.json",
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
    )
    _log(f"scan saved: dead_experts={zipf.get('dead_experts')} top8={zipf.get('mean_top8_share'):.3f}")


def _is_low_vram(device: str) -> bool:
    import torch

    return bool(
        device == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory < 30 * 1024**3
    )


VALID_Q1_DL1_T4_CODECS: Tuple[str, ...] = ("dl1_4.5b", "dl1_4b_l13", "dl1_4b_t12", "dl1_4b", "t4")
DEFAULT_Q1_DL1_T4_CODEC = "dl1_4.5b"


def _parse_early_floor_layers(raw: Any) -> Tuple[int, ...]:
    if raw is None:
        return (0, 1)
    if isinstance(raw, (list, tuple)):
        return tuple(int(x) for x in raw)
    s = str(raw).strip()
    if not s:
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def stage_ptq(a: argparse.Namespace, work: Path, src_dir: Path) -> None:
    from .qwen4_ptq import run_qwen4_ptq_gpu

    t4_codec = str(getattr(a, "t4_codec", DEFAULT_Q1_DL1_T4_CODEC))
    if t4_codec not in VALID_Q1_DL1_T4_CODECS:
        raise ValueError(f"unsupported Q1-DL1 t4_codec {t4_codec!r}; valid={VALID_Q1_DL1_T4_CODECS}")
    early_floors = _parse_early_floor_layers(getattr(a, "early_floor_layers", (0, 1)))
    low_vram = _is_low_vram(a.device)
    rep = run_qwen4_ptq_gpu(
        model_dir=src_dir,
        calib_jsonl=work / "calib_1024_bal.jsonl",
        ple_cache_dir=work / "ple_cache",
        ckpt_dir=work / "ckpts" / "ptq-q1-dl1",
        out_pack_dir=work / "packs" / "qwen4-35b-a3b-q1-dl1-ptq",
        sku="q1-dl1",
        calib_scan_json=work / "reports" / "calib_1024_scan.json",
        calib_hdiag_pt=work / "teacher_cache" / "calib_1024_hdiag.pt",
        sealed_jsonl=a.sealed_jsonl,
        sealed_teacher_pt=work / "teacher_cache" / "sealed_clean_256_teacher.pt",
        report_out=work / "reports" / "ptq_q1_dl1_report.json",
        moe_cap_gib=a.moe_cap_gib,
        deltanet_tier_override="bf16",
        allow_t5_override=False,
        t4_codec=t4_codec,
        t3_codec=None,
        dl1_lookahead=a.dl1_lookahead,
        dl1_passes=a.dl1_passes,
        dl1_cd_iters=2,
        cd_iters_t4=2,
        cd_iters_hi=1,
        gha_iters_t4=0,
        macro_seqs=128,
        batch_size=a.batch_size,
        logit_batch_size=a.logit_batch_size,
        expert_batch_gu=8 if low_vram else 16,
        expert_batch_dn=16 if low_vram else 32,
        asymmetric_gu_dn_override=True,
        normalize_layers=True,
        early_floor_layers_override=early_floors,
        dn_gu_kl_ratio_override=0.697,
        device=a.device,
    )
    ev = rep.get("sealed_eval") or {}
    _log(f"PTQ ({t4_codec}) sealed: kl={ev.get('kl')} top1={ev.get('top1')} moe={rep['total_moe_gib']:.3f} GiB")
    if _free_gib() < 40.0:
        _log("low disk: reclaiming BF16 source + PTQ layer checkpoints")
        shutil.rmtree(src_dir, ignore_errors=True)
        shutil.rmtree(work / "ckpts" / "ptq-q1-dl1", ignore_errors=True)


def stage_qad(a: argparse.Namespace, work: Path) -> None:
    from .qwen4_qad import run_qwen4_qad_gpu

    low_vram = _is_low_vram(a.device)
    rep = run_qwen4_qad_gpu(
        in_pack_dir=work / "packs" / "qwen4-35b-a3b-q1-dl1-ptq",
        out_pack_dir=work / "packs" / "qwen4-35b-a3b-q1-dl1-final",
        calib_jsonl=work / "calib_1024_bal.jsonl",
        sealed_jsonl=a.sealed_jsonl,
        ple_cache_dir=work / "ple_cache",
        calib_teacher_pt=work / "teacher_cache" / "calib_1024_teacher.pt",
        calib_taps_pt=work / "teacher_cache" / "calib_1024_next_attn_hc_taps.pt",
        sealed_teacher_pt=work / "teacher_cache" / "sealed_clean_256_teacher.pt",
        sku="q1-dl1",
        mode="step3a",
        ckpt_dir=work / "ckpts" / "qad-q1-dl1",
        report_out=work / "reports" / "gate_g2_q1_dl1_report.json",
        qad_steps=0,
        step3a_steps=a.step3a_steps,
        eval_every=8,
        patience=3,
        micro_batch_seqs=1 if low_vram else 2,
        grad_accum_seqs=32,
        lr_scale=2e-5,
        lr_norm_hc=3e-6,
        l2_anchor=1e-3,
        boundary_kl_weight=3.0,
        dflash_tap_weight=0.5,
        eval_batch_size=a.batch_size,
        logit_batch_size=a.logit_batch_size,
        device=a.device,
        offload_moe_q_cpu=None,
    )
    g2 = rep["gate_g2"]
    _log(
        f"GATE G2: bake_in_pass={g2['bake_in_pass']} kl={g2['exported_pack_kl']:.6f} top1={g2['exported_pack_top1']:.4f} "
        f"bit_flips={rep['t4_bit_flips']}"
    )


def stage_eval(a: argparse.Namespace, work: Path) -> None:
    import torch

    from .qwen4_pack import HrnaxV6PackReader, verify_qwen4_v6_pack_integrity
    from .qwen4_ple_gather import load_token_sequences_jsonl
    from .qwen4_ptq import _load_ple_q8_for_corpora, eval_hrnax_v6_pack_streaming_torch

    pack = work / "packs" / "qwen4-35b-a3b-q1-dl1-final"
    integrity = verify_qwen4_v6_pack_integrity(pack)
    sealed_rows = [json.loads(l) for l in Path(a.sealed_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_ids = torch.tensor([r["input_ids"] for r in sealed_rows], dtype=torch.long)
    n_sealed = len(sealed_rows)
    n_calib = len(load_token_sequences_jsonl(work / "calib_1024_bal.jsonl"))
    seq_len = int(sealed_ids.shape[1])
    _, ple_sealed_q8 = _load_ple_q8_for_corpora(work / "ple_cache", n_calib, n_sealed, seq_len)
    teacher = torch.load(work / "teacher_cache" / "sealed_clean_256_teacher.pt", map_location="cpu", weights_only=True)
    ev = eval_hrnax_v6_pack_streaming_torch(
        pack, sealed_ids, ple_sealed_q8, teacher,
        device=a.device, batch_size=a.batch_size, logit_batch_size=a.logit_batch_size, return_per_token=True,
    )
    kl_tok = ev.pop("per_tok_kl").float()
    hit_tok = ev.pop("per_tok_hit").bool()
    per_seq_kl, per_seq_top1 = ev.pop("per_seq_kl"), ev.pop("per_seq_top1")

    domains: Dict[str, Dict[str, float]] = {}
    for dom in sorted({r["domain"] for r in sealed_rows}):
        ix = [i for i, r in enumerate(sealed_rows) if r["domain"] == dom]
        domains[dom] = {
            "seqs": len(ix),
            "kl": sum(per_seq_kl[i] for i in ix) / len(ix),
            "top1": sum(per_seq_top1[i] for i in ix) / len(ix),
        }

    # Teacher-confidence buckets: teacher PPL of the actual next token (tokens outside top-64 count as >= 20).
    t_idx = teacher["top64_idx"].long().reshape(n_sealed, seq_len, -1)
    t_lp = teacher["top64_logp"].float().reshape(n_sealed, seq_len, -1)
    tgt = sealed_ids[:, 1:]
    match = t_idx[:, :-1, :] == tgt.unsqueeze(-1)
    lp_tgt = torch.where(match, t_lp[:, :-1, :], torch.full_like(t_lp[:, :-1, :], -1e9)).max(dim=-1).values
    tppl = torch.exp(-lp_tgt.clamp(min=-30.0))
    kl_n = kl_tok.reshape(n_sealed, seq_len)[:, :-1]
    hit_n = hit_tok.reshape(n_sealed, seq_len)[:, :-1].float()
    buckets: Dict[str, Dict[str, float]] = {}
    for name, lo, hi in (("lt2", 0.0, 2.0), ("2to5", 2.0, 5.0), ("5to20", 5.0, 20.0), ("ge20", 20.0, 1e30), ("lt5", 0.0, 5.0)):
        m = (tppl >= lo) & (tppl < hi)
        n = int(m.sum().item())
        buckets[name] = {
            "tokens": n,
            "kl": float(kl_n[m].mean().item()) if n else 0.0,
            "top1": float(hit_n[m].mean().item()) if n else 0.0,
        }

    reader = HrnaxV6PackReader(pack)
    qcfg = reader.quantization_config
    size_bytes = sum(p.stat().st_size for p in pack.glob("*.safetensors"))
    t4_codec = str(qcfg.get("t4_codec", "t4"))
    tier_gu = qcfg.get("expert_gu_tier_counts") or qcfg.get("expert_tier_counts")
    tier_dn = qcfg.get("expert_dn_tier_counts") or qcfg.get("expert_tier_counts")
    tot = [sum(r[i] for r in tier_gu) for i in range(3)], [sum(r[i] for r in tier_dn) for i in range(3)]
    report = {
        "overall": ev,
        "domains": domains,
        "teacher_ppl_buckets": buckets,
        "pack_gib": size_bytes / (1024**3),
        "integrity": integrity,
        "t4_codec": t4_codec,
        f"tier_totals_gu_[t8,t6,{t4_codec}]": tot[0],
        f"tier_totals_dn_[t8,t6,{t4_codec}]": tot[1],
        "quantization_config_keys": sorted(qcfg.keys()),
        "t3_codec_present": "t3_codec" in qcfg,
    }
    _atomic_json(work / "reports" / "q1_dl1_final_domain_eval.json", report)
    _log("FINAL EVAL " + json.dumps({k: report[k] for k in ("overall", "domains", "teacher_ppl_buckets", "pack_gib")}))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Colab-CLI Q1-DL1 cook driver")
    ap.add_argument("--work-dir", default="/content/work")
    ap.add_argument("--src-dir", default="/content/qwen4_src")
    ap.add_argument("--repo-id", default=DEFAULT_QWEN4_REPO_ID)
    ap.add_argument("--sealed-jsonl", default="/content/work/sealed_clean_256.jsonl")
    ap.add_argument("--rollouts-jsonl", default="/content/work/qwen4_rollouts_128.jsonl")
    ap.add_argument("--exclude-dir", default="/content/hivengine/fixtures/prompts/ei-v1")
    ap.add_argument("--stages", default="phase0,teacher,ptq,qad,eval")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--logit-batch-size", type=int, default=4)
    ap.add_argument("--moe-cap-gib", type=float, default=18.6)
    ap.add_argument(
        "--t4-codec",
        default=DEFAULT_Q1_DL1_T4_CODEC,
        choices=VALID_Q1_DL1_T4_CODECS,
        help="Base Direct-L1 expert codec for the 3rd tier (default: dl1_4.5b, zero 4-bit)",
    )
    ap.add_argument(
        "--early-floor-layers",
        default="0,1",
        help="Comma-separated early layers floored at >= T6 (default: '0,1'; empty string for none)",
    )
    ap.add_argument("--dl1-lookahead", type=int, default=10)
    ap.add_argument("--dl1-passes", type=int, default=3)
    ap.add_argument("--step3a-steps", type=int, default=64)
    ap.add_argument("--force", action="store_true", help="ignore stage_*.done markers")
    a = ap.parse_args(argv)

    work, src = Path(a.work_dir), Path(a.src_dir)
    work.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    for s in stages:
        if s not in STAGES:
            ap.error(f"unknown stage {s!r}")
    t_all = time.monotonic()
    for s in stages:
        marker = work / f"stage_{s}.done"
        if marker.is_file() and not a.force:
            _log(f"stage {s}: already done, skipping")
            continue
        _log(f"=== stage {s} === (free disk {_free_gib():.1f} GiB)")
        t0 = time.monotonic()
        if s == "phase0":
            stage_phase0(a, work, src)
        elif s == "teacher":
            stage_teacher(a, work, src)
        elif s == "ptq":
            stage_ptq(a, work, src)
        elif s == "qad":
            stage_qad(a, work)
        elif s == "eval":
            stage_eval(a, work)
        marker.write_text(f"{time.time()}\n", encoding="utf-8")
        _log(f"=== stage {s} done in {time.monotonic() - t0:.0f}s ===")
    _log(f"ALL DONE in {time.monotonic() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
