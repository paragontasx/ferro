"""On-policy Inkling 2 Mini thinking-rollout collector via live `/v1/completions` server.

Builds a strictly SHA-256 disjoint multi-domain prompt mix (chat domains rendered through
Inkling's `chat_template.jinja` across `reasoning_effort` levels + raw code prefixes),
streams completions concurrently from a running `hivengine --serve` endpoint, round-trips
Inkling special tokens (`<|content_thinking|>` = `200008`, etc.) back to exact token IDs,
and optionally performs a stratified `train` / `dev` split with manifest reporting.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .eval_kl import INKLING_SPECIAL_TOKENS
from .prep_qad_data import (
    _QADTokenizerWrapper,
    _prefix_token_hashes,
    _text_fingerprints,
    load_exclusion_index,
)
from .prep_tokens import _FallbackByteTokenizer, _InklingTokenizerAdapter
from .rollouts import _SEED_PROMPTS, _extract_prompt_pool_from_hf, _render_prompt_for_generation

_RAW_CODE_FALLBACKS: List[str] = [
    "use std::collections::{BTreeMap, HashMap};\n\npub fn merge_intervals(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {\n",
    "def lru_cache_get(nodes: dict, order: list, key: int, cap: int):\n    if key not in nodes:\n        return None\n",
    "async fn drain_bounded<T>(rx: &mut tokio::sync::mpsc::Receiver<T>, limit: usize) -> Vec<T> {\n",
    "class RingBuffer:\n    def __init__(self, capacity: int) -> None:\n        self.buf = [None] * max(1, capacity)\n",
]


def _encode_completion_text(tok_wrap: _QADTokenizerWrapper, text: str) -> List[int]:
    """Encode completion text preserving added special tokens like `<|content_thinking|>`."""
    hf_tok = getattr(tok_wrap.inner, "_hf_tok", None)
    if hf_tok is not None and hasattr(hf_tok, "encode"):
        return [int(t) for t in hf_tok.encode(text, add_special_tokens=False)]
    return tok_wrap.encode_raw(text)


def _load_raw_code_prompts(
    tok_wrap: _QADTokenizerWrapper,
    count: int,
    raw_code_jsonl: Optional[str],
    seed: int,
    exclude_fps: Set[str],
    prefix_tokens: int = 192,
    offline_only: bool = False,
) -> List[List[int]]:
    """Collect tokenized `raw_code` prefix prompts from local JSONL, public HF, or snippets."""
    if count <= 0:
        return []
    rng = random.Random(seed + 31)
    prefixes: List[List[int]] = []

    if raw_code_jsonl and os.path.isfile(raw_code_jsonl):
        with open(raw_code_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("domain") == "raw_code":
                    ids = [int(t) for t in (obj.get("input_ids") or [])[:prefix_tokens]]
                    if len(ids) >= 32:
                        prefixes.append(ids)

    if len(prefixes) < count and not offline_only:
        try:
            from datasets import load_dataset  # type: ignore

            for repo, split, col in (
                ("bigcode/the-stack-smol", "train", "content"),
                ("codeparrot/github-code-clean", "train", "code"),
            ):
                if len(prefixes) >= count:
                    break
                try:
                    ds = load_dataset(repo, split=split, streaming=True, token=False)
                    for row in ds:
                        code = str(row.get(col) or "").strip()
                        if len(code) < 120:
                            continue
                        if any(fp in exclude_fps for fp in _text_fingerprints(code[:2000])):
                            continue
                        ids = tok_wrap.encode_raw(code[:3000])[:prefix_tokens]
                        if len(ids) >= 32:
                            prefixes.append(ids)
                        if len(prefixes) >= count * 2:
                            break
                except Exception:
                    continue
        except ImportError:
            pass

    if not prefixes:
        for snippet in _RAW_CODE_FALLBACKS:
            ids = tok_wrap.encode_raw(snippet)[:prefix_tokens]
            if ids:
                prefixes.append(ids)

    rng.shuffle(prefixes)
    out: List[List[int]] = []
    idx = 0
    while len(out) < count and prefixes:
        out.append(list(prefixes[idx % len(prefixes)]))
        idx += 1
    return out[:count]


def _post_completion(
    url: str,
    prompt_ids: Sequence[int],
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    model: Optional[str] = None,
    timeout: float = 300.0,
    retries: int = 3,
) -> str:
    """POST a non-streaming `/v1/completions` request with bounded backoff retries."""
    payload: Dict[str, Any] = {
        "prompt": [int(t) for t in prompt_ids],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "seed": int(seed),
        "stream": False,
    }
    if model:
        payload["model"] = model
    body = json.dumps(payload).encode("utf-8")

    last_exc: Optional[Exception] = None
    for attempt in range(max(1, int(retries))):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            obj = json.loads(raw)
            choices = obj.get("choices") or []
            if not choices:
                raise RuntimeError(f"empty choices in response: {raw[:200]}")
            return str(choices[0].get("text") or "")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, RuntimeError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.25 * (2**attempt))
    raise RuntimeError(f"POST {url} failed after {retries} attempts: {last_exc}")


def _build_rollout_manifest(
    records: Sequence[Dict[str, Any]],
    out_jsonl: str,
    dev_out: Optional[str],
    train_count: int,
    dev_count: int,
    excl_sources: Sequence[Dict[str, Any]],
    skipped_excluded: int,
    elapsed_sec: float,
    seed: int,
) -> Dict[str, Any]:
    dom_counts: Dict[str, int] = Counter()
    dom_toks: Dict[str, int] = Counter()
    eff_counts: Dict[str, int] = Counter()
    spec_counts: Dict[str, int] = {name: 0 for name in INKLING_SPECIAL_TOKENS}
    spec_by_id = {tid: name for name, tid in INKLING_SPECIAL_TOKENS.items()}
    thinking_tid = INKLING_SPECIAL_TOKENS["<|content_thinking|>"]

    total_tokens = 0
    gen_tokens = 0
    thinking_seqs = 0
    for r in records:
        ids = r["input_ids"]
        total_tokens += len(ids)
        gen_tokens += int(r.get("gen_len", 0))
        dom = str(r.get("domain", "prose"))
        dom_counts[dom] += 1
        dom_toks[dom] += len(ids)
        eff = r.get("effort")
        eff_key = "none_raw" if eff is None else f"{float(eff):.2f}"
        eff_counts[eff_key] += 1
        if thinking_tid in ids:
            thinking_seqs += 1
        for tid in ids:
            sname = spec_by_id.get(int(tid))
            if sname is not None:
                spec_counts[sname] += 1

    n_seqs = len(records)
    return {
        "seed": int(seed),
        "out_path": os.path.abspath(out_jsonl),
        "dev_out_path": os.path.abspath(dev_out) if dev_out else None,
        "num_seqs": n_seqs,
        "train_seqs": train_count,
        "dev_seqs": dev_count,
        "total_tokens": total_tokens,
        "gen_tokens": gen_tokens,
        "mean_len": (float(total_tokens) / float(n_seqs)) if n_seqs else 0.0,
        "thinking_seqs": thinking_seqs,
        "thinking_seq_pct": round(100.0 * float(thinking_seqs) / float(max(n_seqs, 1)), 2),
        "special_token_counts": spec_counts,
        "domains": {
            d: {"seqs": int(dom_counts[d]), "tokens": int(dom_toks[d])}
            for d in sorted(dom_counts)
        },
        "efforts": dict(sorted(eff_counts.items())),
        "disjoint_verified": True,
        "skipped_excluded_count": skipped_excluded,
        "excluded_sources": list(excl_sources),
        "elapsed_sec": float(elapsed_sec),
    }


def _stratified_train_dev_split(
    records: Sequence[Dict[str, Any]],
    dev_seqs: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deduplicate by SHA-256 and split stratified by domain into disjoint train & dev lists."""
    rng = random.Random(seed + 17)
    deduped: List[Dict[str, Any]] = []
    seen_shas: Set[str] = set()
    for rec in records:
        sha = str(rec.get("sha256") or "")
        if sha and sha in seen_shas:
            continue
        if sha:
            seen_shas.add(sha)
        deduped.append(rec)

    by_dom: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, rec in enumerate(deduped):
        by_dom[str(rec.get("domain", "prose"))].append((idx, rec))

    n_total = len(deduped)
    target_dev = min(int(dev_seqs), max(0, n_total - 1))
    dev_indices: Set[int] = set()
    if target_dev > 0:
        # Proportional floor allocation across domains, then remainder to largest leftovers.
        quotas: Dict[str, int] = {}
        assigned = 0
        for dom in sorted(by_dom):
            q = (len(by_dom[dom]) * target_dev) // n_total
            quotas[dom] = q
            assigned += q
        rem = target_dev - assigned
        if rem > 0:
            by_rem = sorted(
                by_dom.keys(),
                key=lambda d: ((len(by_dom[d]) * target_dev) % n_total, len(by_dom[d])),
                reverse=True,
            )
            for dom in by_rem:
                if rem <= 0:
                    break
                if quotas[dom] < len(by_dom[dom]):
                    quotas[dom] += 1
                    rem -= 1
        for dom, pool in by_dom.items():
            shuffled = list(pool)
            rng.shuffle(shuffled)
            for idx, _rec in shuffled[: quotas.get(dom, 0)]:
                dev_indices.add(idx)

    dev_rows = [deduped[i] for i in range(n_total) if i in dev_indices]
    train_rows = [deduped[i] for i in range(n_total) if i not in dev_indices]
    rng.shuffle(dev_rows)
    rng.shuffle(train_rows)

    train_shas = {r.get("sha256") for r in train_rows}
    dev_shas = {r.get("sha256") for r in dev_rows}
    if not train_shas.isdisjoint(dev_shas):
        raise RuntimeError("train/dev stratified split SHA-256 overlap detected")
    return train_rows, dev_rows


def _write_jsonl_atomic(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp"
    with open(tmp_p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp_p, abs_p)


def generate_server_rollouts(
    server_url: str,
    model_dir: str,
    out_jsonl: str,
    num_seqs: int = 1152,
    raw_code_frac: float = 0.15,
    max_new_tokens: int = 512,
    max_seq_len: int = 1024,
    concurrency: int = 2,
    temperature: float = 0.8,
    top_p: float = 0.95,
    efforts: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 0.99),
    exclude_paths: Sequence[str] = (),
    raw_code_jsonl: Optional[str] = None,
    prompts_jsonl: Optional[str] = None,
    dev_out: Optional[str] = None,
    dev_seqs: int = 0,
    manifest_out: Optional[str] = None,
    model_name: Optional[str] = None,
    allow_fallback_tokenizer: bool = False,
    fallback_vocab_size: int = 500,
    seed: int = 20261201,
) -> Dict[str, Any]:
    """Generate resumable, SHA-256 disjoint on-policy rollouts via `/v1/completions`."""
    t0 = time.monotonic()
    base = server_url.rstrip("/")
    completions_url = base if base.endswith("/v1/completions") else f"{base}/v1/completions"

    if allow_fallback_tokenizer:
        tok_inner: Any = _FallbackByteTokenizer(vocab_size=fallback_vocab_size)
    else:
        tok_inner = _InklingTokenizerAdapter(model_dir)
    tok_wrap = _QADTokenizerWrapper(tok_inner)
    excl_idx = load_exclusion_index(exclude_paths, tok=tok_wrap, efforts=efforts)
    excl_tok_hashes: Set[str] = excl_idx["token_hashes"]
    excl_text_fps: Set[str] = excl_idx["text_fps"]

    # Resume completed `prompt_idx` rows if `out_jsonl` already exists.
    existing_by_idx: Dict[int, Dict[str, Any]] = {}
    if os.path.isfile(out_jsonl):
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "prompt_idx" in obj:
                    existing_by_idx[int(obj["prompt_idx"])] = obj

    n_raw = int(round(float(num_seqs) * float(raw_code_frac)))
    n_chat = max(int(num_seqs) - n_raw, 0)

    if prompts_jsonl and os.path.isfile(prompts_jsonl):
        prompt_pool: List[Tuple[str, str, Optional[List[Dict[str, Any]]]]] = []
        with open(prompts_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                prompt_pool.append(
                    (
                        str(obj.get("domain", "prose")),
                        str(obj.get("prompt", obj.get("text", ""))),
                        obj.get("tools"),
                    )
                )
    else:
        prompt_pool = _extract_prompt_pool_from_hf(max(n_chat * 2, 64), seed=seed, exclude_text_fps=excl_text_fps)

    if not prompt_pool and n_chat > 0:
        prompt_pool = list(_SEED_PROMPTS)

    eff_list = list(efforts) if efforts else [0.5]
    nonzero_eff = [e for e in eff_list if e > 0.0] or eff_list

    # Build indexed prompt specifications up to `num_seqs`, leaving headroom for excluded skips.
    specs: List[Tuple[int, str, Optional[float], List[int], float]] = []
    skipped_excluded = 0

    for i in range(n_chat):
        dom, ptxt, tls = prompt_pool[i % len(prompt_pool)]
        eff = eff_list[0] if (i % 7 == 0 and 0.0 in eff_list) else nonzero_eff[i % len(nonzero_eff)]
        pids = _render_prompt_for_generation(tok_wrap, ptxt, eff, tools=tls)
        if len(pids) >= max_seq_len - 16:
            pids = pids[: max_seq_len - 16]
        if any(h in excl_tok_hashes for h in _prefix_token_hashes(pids)):
            skipped_excluded += 1
            continue
        temp = 0.0 if (i % 2 == 0) else float(temperature)
        specs.append((i, dom, float(eff), pids, temp))

    raw_prompts = _load_raw_code_prompts(
        tok_wrap,
        n_raw,
        raw_code_jsonl,
        seed=seed,
        exclude_fps=excl_text_fps,
        offline_only=bool(allow_fallback_tokenizer),
    )
    for j, rpids in enumerate(raw_prompts):
        p_idx = n_chat + j
        pids = rpids[: max_seq_len - 16]
        if any(h in excl_tok_hashes for h in _prefix_token_hashes(pids)):
            skipped_excluded += 1
            continue
        temp = 0.0 if (p_idx % 2 == 0) else float(temperature)
        specs.append((p_idx, "raw_code", None, pids, temp))

    pending = [sp for sp in specs if sp[0] not in existing_by_idx]

    abs_out = os.path.abspath(out_jsonl)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    write_lock = threading.Lock()
    completed_records: List[Dict[str, Any]] = [existing_by_idx[k] for k in sorted(existing_by_idx)]

    if pending:
        with open(abs_out, "a", encoding="utf-8") as fout:
            def _worker(sp: Tuple[int, str, Optional[float], List[int], float]) -> Optional[Dict[str, Any]]:
                p_idx, dom, eff, pids, temp = sp
                budget = max(16, min(int(max_new_tokens), max_seq_len - len(pids)))
                txt = _post_completion(
                    completions_url,
                    pids,
                    max_tokens=budget,
                    temperature=temp,
                    top_p=top_p,
                    seed=seed + p_idx,
                    model=model_name,
                )
                gids = _encode_completion_text(tok_wrap, txt)
                full_ids = (pids + gids)[:max_seq_len]
                if any(h in excl_tok_hashes for h in _prefix_token_hashes(full_ids)):
                    return None
                seq_sha = _prefix_token_hashes(full_ids)[-1]
                return {
                    "prompt_idx": int(p_idx),
                    "input_ids": full_ids,
                    "prompt_len": len(pids),
                    "gen_len": max(0, len(full_ids) - len(pids)),
                    "domain": dom,
                    "effort": eff,
                    "temperature": float(temp),
                    "sha256": seq_sha,
                    "source": "hivengine_on_policy",
                }

            done_cnt = len(completed_records)
            total_target = len(pending) + done_cnt
            with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
                futs = {pool.submit(_worker, sp): sp for sp in pending}
                for fut in as_completed(futs):
                    rec = fut.result()
                    if rec is None:
                        with write_lock:
                            skipped_excluded += 1
                        continue
                    with write_lock:
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        completed_records.append(rec)
                        done_cnt += 1
                        if done_cnt % 64 == 0 or done_cnt == total_target:
                            dt = time.monotonic() - t0
                            print(
                                f"[gen-rollouts-server] {done_cnt}/{total_target} seqs in {dt:.1f}s",
                                flush=True,
                            )

    completed_records.sort(key=lambda r: int(r.get("prompt_idx", 0)))
    manifest_records: Sequence[Dict[str, Any]] = completed_records
    train_count = len(completed_records)
    dev_count = 0
    if dev_out and int(dev_seqs) > 0 and len(completed_records) > 1:
        train_rows, dev_rows = _stratified_train_dev_split(completed_records, dev_seqs=int(dev_seqs), seed=seed)
        _write_jsonl_atomic(abs_out, train_rows)
        _write_jsonl_atomic(dev_out, dev_rows)
        manifest_records = list(train_rows) + list(dev_rows)
        train_count = len(train_rows)
        dev_count = len(dev_rows)

    manifest = _build_rollout_manifest(
        records=manifest_records,
        out_jsonl=abs_out,
        dev_out=dev_out if dev_count > 0 else None,
        train_count=train_count,
        dev_count=dev_count,
        excl_sources=excl_idx["sources"],
        skipped_excluded=skipped_excluded,
        elapsed_sec=time.monotonic() - t0,
        seed=seed,
    )
    if manifest_out:
        abs_m = os.path.abspath(manifest_out)
        os.makedirs(os.path.dirname(abs_m), exist_ok=True)
        with open(abs_m, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
    return manifest
