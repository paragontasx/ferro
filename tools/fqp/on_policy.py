#!/usr/bin/env python3
"""Model-independent BF16 on-policy completion generator & `calib_1024` blender (`fqp-corpus-v1`).

Collects live `/v1/chat/completions` traces across the 4 structured FQP domains
(`chat`, `code`, `math`, `tool`), packs them via the model's official `chat_template.jinja`,
and blends `>= 20%` (`208` seqs = `52` × 4 domains) into `calib_1024.jsonl` while keeping
`val_64.jsonl`, `sealed_128.jsonl`, and `sealed_256.jsonl` byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import FQP_DOMAINS
from .corpus import (
    OfficialTokenizerAdapter,
    OfflineTestTokenizer,
    TokenizerSpec,
    _atomic_write_text,
    _file_sha256,
    _norm_text,
    _pack_domain_windows,
    _read_jsonl,
    _shingle_hashes,
    _tokens_hash,
    load_excluded_prompt_strings,
    load_public_hf_items,
    sanitize_content,
    validate_and_normalize_item,
)

STRUCTURED_DOMAINS: Tuple[str, ...] = ("chat", "code", "math", "tool")


def _row_prompt_fields(item: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """Extract prompt messages (up to last user/tool message before final assistant turn) + optional tools."""
    msgs = list(item.get("messages") or [])
    last_user = -1
    for idx, m in enumerate(msgs):
        if str(m.get("role", "")).lower() in ("user", "tool"):
            last_user = idx
    if last_user < 0:
        prompt_msgs = [m for m in msgs if str(m.get("role", "")).lower() != "assistant"]
    else:
        prompt_msgs = msgs[: last_user + 1]
    tools = item.get("tools")
    return prompt_msgs, (list(tools) if isinstance(tools, list) and tools else None)


def _prompt_source_hash(item: Dict[str, Any]) -> str:
    prompt_msgs, tools = _row_prompt_fields(item)
    blob = json.dumps({"messages": prompt_msgs, "tools": tools or []}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(_norm_text(blob).encode("utf-8")).hexdigest()


def _load_corpus_guard(
    corpus_dir: Path,
    extra_exclude_paths: Sequence[str] = (),
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Load token hashes, 16-gram token shingles, and excluded normalized strings from blind splits."""
    tok_hashes: Set[str] = set()
    shingles: Set[str] = set()
    candidate_paths: List[Path] = []
    man_path = corpus_dir / "dataset_manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        for key in ("val_path", "sealed_path", "sealed_g1_path"):
            raw = man.get(key)
            if raw:
                p = Path(str(raw))
                candidate_paths.append(p if p.is_file() else (corpus_dir / p.name))
    for fname in ("sealed_256.jsonl", "sealed_128.jsonl", "val_64.jsonl"):
        p = corpus_dir / fname
        if p not in candidate_paths:
            candidate_paths.append(p)
    for p in candidate_paths:
        if not p.is_file():
            continue
        for rec in _read_jsonl(p):
            ids = [int(t) for t in rec["input_ids"]]
            tok_hashes.add(str(rec.get("sha256") or _tokens_hash(ids)))
            shingles.update(_shingle_hashes(ids, mask=rec.get("score_mask"), dense=True))
    excl_strs = {_norm_text(s) for s in load_excluded_prompt_strings(extra_exclude_paths) if _norm_text(s)}
    return tok_hashes, shingles, excl_strs


def _request_chat_completion(
    base_url: str,
    model: str,
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    reasoning_effort: Any = None,
    effort_arg_name: Optional[str] = "reasoning_effort",
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tokens: int = 1536,
    timeout_sec: float = 120.0,
    api_key: Optional[str] = None,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Call OpenAI-compatible `/v1/chat/completions` with bounded retries (never logs prompt/reply text)."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if tools:
        payload["tools"] = list(tools)
    if reasoning_effort is not None and effort_arg_name:
        payload[effort_arg_name] = reasoning_effort
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
            obj = json.loads(raw)
            choices = obj.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise ValueError("missing choices[0] in completion response")
            msg = choices[0].get("message")
            if not isinstance(msg, dict):
                raise ValueError("missing choices[0].message in completion response")
            return msg
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"chat completion request failed after {max_retries} attempts: {type(last_err).__name__}")


def collect_on_policy_completions(
    *,
    base_url: str,
    model: str,
    out_raw_jsonl: Path | str,
    corpus_dir: Path | str,
    target_per_domain: int = 52,
    oversample_factor: float = 1.35,
    concurrency: int = 4,
    max_tokens: int = 1536,
    temperature: float = 0.6,
    seed: int = 20261210,
    prompts_items: Optional[Sequence[Dict[str, Any]]] = None,
    exclude_prompts: Sequence[str] = (),
    forbidden_markers: Sequence[str] = ("<|endoftext|>", "<|im_end|>"),
    spec: Optional[TokenizerSpec] = None,
    efforts_schedule: Optional[Sequence[Any]] = None,
    api_key: Optional[str] = None,
    timeout_sec: float = 120.0,
) -> Dict[str, Any]:
    """Collect crash-resumable on-policy completions across `chat`, `code`, `math`, `tool`."""
    eff_spec = spec or TokenizerSpec.for_family("qwen4")
    if efforts_schedule is not None:
        eff_cycle: Tuple[Any, ...] = tuple(efforts_schedule) or (None,)
    elif eff_spec.family == "qwen4":
        eff_cycle = ("low", "high", "high", "xhigh", "off")
    elif eff_spec.efforts:
        eff_cycle = tuple(eff_spec.efforts)
    else:
        eff_cycle = (None,)
    valid_efforts = set(eff_spec.efforts or ())

    out_path = Path(out_raw_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_root = Path(corpus_dir)

    _, _, excl_strs = _load_corpus_guard(corpus_root, exclude_prompts)
    want_per_dom = int(max(target_per_domain, round(target_per_domain * float(oversample_factor))))

    existing_rows: List[Dict[str, Any]] = _read_jsonl(out_path) if out_path.is_file() else []
    done_counts: Counter = Counter()
    seen_hashes: Set[str] = set()
    for row in existing_rows:
        d = str(row.get("domain", ""))
        if d in STRUCTURED_DOMAINS:
            done_counts[d] += 1
        sh = str(row.get("source_sha256") or "")
        if sh:
            seen_hashes.add(sh)

    if all(done_counts[d] >= want_per_dom for d in STRUCTURED_DOMAINS):
        return {"out_raw_jsonl": str(out_path), "counts": dict(done_counts), "newly_collected": 0}

    if prompts_items is None:
        raw_pool = load_public_hf_items(max(want_per_dom * 3, 256), seed=seed + 91, raw_prose=True)
    else:
        raw_pool = list(prompts_items)

    rng = random.Random(seed + 17)
    by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for raw in raw_pool:
        norm_item, _ = validate_and_normalize_item(raw, forbidden_markers)
        if norm_item is None or norm_item["domain"] not in STRUCTURED_DOMAINS:
            continue
        prompt_msgs, tools = _row_prompt_fields(norm_item)
        if not prompt_msgs:
            continue
        p_blob = _norm_text(json.dumps(prompt_msgs, ensure_ascii=False))
        if excl_strs and any(ex in p_blob for ex in excl_strs):
            continue
        sh = _prompt_source_hash(norm_item)
        if sh in seen_hashes:
            continue
        seen_hashes.add(sh)
        raw_eff = raw.get("effort") if isinstance(raw, dict) else None
        if raw_eff is not None and raw_eff in valid_efforts:
            job_eff = raw_eff
        else:
            dom_list = by_dom[norm_item["domain"]]
            job_eff = eff_cycle[len(dom_list) % len(eff_cycle)]
        by_dom[norm_item["domain"]].append(
            {
                "domain": norm_item["domain"],
                "effort": job_eff,
                "prompt_msgs": prompt_msgs,
                "tools": tools,
                "source_sha256": sh,
            }
        )

    pending_jobs: List[Dict[str, Any]] = []
    for d in STRUCTURED_DOMAINS:
        rng.shuffle(by_dom[d])
        need = max(0, want_per_dom - done_counts[d])
        pending_jobs.extend(by_dom[d][: max(need * 2, need)])
    rng.shuffle(pending_jobs)

    lock = threading.Lock()
    new_rows: List[Dict[str, Any]] = []
    errors = 0

    def _run_one(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        msg = _request_chat_completion(
            base_url=base_url,
            model=model,
            messages=job["prompt_msgs"],
            tools=job["tools"],
            reasoning_effort=job["effort"],
            effort_arg_name=eff_spec.effort_arg_name,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_sec=timeout_sec,
            api_key=api_key,
        )
        raw_rc = msg.get("reasoning_content") if msg.get("reasoning_content") is not None else msg.get("reasoning")
        reasoning = sanitize_content(str(raw_rc or ""), forbidden_markers).strip()
        content = sanitize_content(str(msg.get("content") or ""), forbidden_markers).strip()
        tool_calls = msg.get("tool_calls")
        if not content and not reasoning and not tool_calls:
            return None
        reply: Dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            reply["reasoning_content"] = reasoning
        if isinstance(tool_calls, list) and tool_calls:
            reply["tool_calls"] = tool_calls
        item: Dict[str, Any] = {
            "domain": job["domain"],
            "effort": job["effort"],
            "on_policy": True,
            "split": "calib",
            "source_sha256": job["source_sha256"],
            "messages": list(job["prompt_msgs"]) + [reply],
        }
        if job["tools"]:
            item["tools"] = job["tools"]
        norm_out, _ = validate_and_normalize_item(item, forbidden_markers)
        if norm_out is None:
            return None
        norm_out["source_sha256"] = job["source_sha256"]
        norm_out["effort"] = job["effort"]
        norm_out["on_policy"] = True
        norm_out["split"] = "calib"
        return norm_out

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        in_flight: Set[Any] = set()
        job_iter = iter(pending_jobs)

        def _submit_more() -> None:
            while len(in_flight) < max(1, int(concurrency)) * 2:
                if all(done_counts[d] >= want_per_dom for d in STRUCTURED_DOMAINS):
                    return
                try:
                    j = next(job_iter)
                except StopIteration:
                    return
                if done_counts[j["domain"]] >= want_per_dom:
                    continue
                in_flight.add(pool.submit(_run_one, j))

        _submit_more()
        while in_flight:
            done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done_futs:
                try:
                    res = fut.result()
                except Exception:
                    errors += 1
                    continue
                if res is None:
                    continue
                with lock:
                    d = str(res["domain"])
                    if done_counts[d] < want_per_dom:
                        done_counts[d] += 1
                        new_rows.append(res)
                        if len(new_rows) % 8 == 0:
                            all_so_far = existing_rows + new_rows
                            _atomic_write_text(
                                out_path, "\n".join(json.dumps(r, allow_nan=False) for r in all_so_far) + "\n"
                            )
            _submit_more()

    all_rows = existing_rows + new_rows
    if all_rows:
        _atomic_write_text(out_path, "\n".join(json.dumps(r, allow_nan=False) for r in all_rows) + "\n")
    return {
        "out_raw_jsonl": str(out_path),
        "counts": {d: int(done_counts[d]) for d in STRUCTURED_DOMAINS},
        "newly_collected": len(new_rows),
        "errors": errors,
    }


def blend_on_policy_into_calib(
    *,
    corpus_dir: Path | str,
    on_policy_raw_jsonl: Path | str,
    tokenizer: Any,
    spec: TokenizerSpec,
    target_per_domain: int = 52,
    raw_warmup_tokens: int = 192,
    min_scored_tokens: int = 64,
    min_on_policy_frac: float = 0.20,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """Blend verified on-policy completions into `calib_1024.jsonl` without altering `val`/`sealed`."""
    cdir = Path(corpus_dir)
    manifest_path = cdir / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    calib_path = Path(manifest["calib_path"])
    if not calib_path.is_file():
        calib_path = cdir / calib_path.name
    val_path = Path(manifest["val_path"])
    if not val_path.is_file():
        val_path = cdir / val_path.name
    sealed_path = Path(manifest["sealed_path"])
    if not sealed_path.is_file():
        sealed_path = cdir / sealed_path.name
    g1_path = Path(manifest["sealed_g1_path"])
    if not g1_path.is_file():
        g1_path = cdir / g1_path.name

    pre_hashes = {
        val_path.name: _file_sha256(val_path),
        sealed_path.name: _file_sha256(sealed_path),
        g1_path.name: _file_sha256(g1_path),
    }

    calib_recs = _read_jsonl(calib_path)
    seq_len = int(manifest.get("seq_len", len(calib_recs[0]["input_ids"])))
    tok_guard, shingle_guard, _ = _load_corpus_guard(cdir)
    for r in calib_recs:
        tok_guard.add(str(r.get("sha256") or _tokens_hash(r["input_ids"])))

    raw_items = _read_jsonl(Path(on_policy_raw_jsonl))
    by_dom: Dict[str, List[Tuple[Dict[str, Any], str]]] = defaultdict(list)
    for raw in raw_items:
        norm, _ = validate_and_normalize_item(raw, spec.forbidden_literal_markers)
        if norm is None or norm["domain"] not in STRUCTURED_DOMAINS:
            continue
        norm["on_policy"] = True
        fp = str(raw.get("source_sha256") or _prompt_source_hash(norm))
        by_dom[norm["domain"]].append((norm, fp))

    eos_set = set(int(x) for x in getattr(tokenizer, "eos_token_ids", ()) or spec.eos_token_ids)
    packed_by_dom: Dict[str, List[Dict[str, Any]]] = {}
    deficits: Dict[str, int] = {}
    for idx_d, dom in enumerate(STRUCTURED_DOMAINS):
        recs = _pack_domain_windows(
            by_dom[dom],
            tokenizer,
            spec,
            domain=dom,
            target_seqs=int(target_per_domain),
            seq_len=seq_len,
            raw_warmup_tokens=raw_warmup_tokens,
            min_scored_tokens=min_scored_tokens,
            start_idx=500 + idx_d * 31,
            forbidden_hashes=tok_guard,
            forbidden_sources=set(),
        )
        clean_recs: List[Dict[str, Any]] = []
        for r in recs:
            ids = [int(t) for t in r["input_ids"]]
            if any(t in eos_set for t in ids):
                continue
            sh_r = _shingle_hashes(ids, mask=r.get("score_mask"), dense=False)
            if not sh_r.isdisjoint(shingle_guard):
                continue
            shingle_guard.update(sh_r)
            r["on_policy"] = True
            clean_recs.append(r)
        if len(clean_recs) < int(target_per_domain):
            deficits[dom] = int(target_per_domain) - len(clean_recs)
        packed_by_dom[dom] = clean_recs[: int(target_per_domain)]

    if deficits:
        raise ValueError(f"Insufficient disjoint on-policy sequences to reach target={target_per_domain}: {deficits}")

    # Replace off-policy rows per structured domain while preserving exact domain counts.
    replaced_by_dom: Dict[str, int] = Counter()
    kept_calib: List[Dict[str, Any]] = []
    for r in calib_recs:
        d = str(r.get("domain", ""))
        if d in packed_by_dom and not bool(r.get("on_policy", False)) and replaced_by_dom[d] < len(packed_by_dom[d]):
            replaced_by_dom[d] += 1
            continue
        kept_calib.append(r)

    new_calib = kept_calib + [r for d in STRUCTURED_DOMAINS for r in packed_by_dom[d]]
    random.Random(seed + 77).shuffle(new_calib)

    if len(new_calib) != len(calib_recs):
        raise AssertionError(f"calib count drifted: {len(new_calib)} != {len(calib_recs)}")

    on_pol_cnt = sum(1 for r in new_calib if bool(r.get("on_policy", False)))
    on_pol_frac = on_pol_cnt / float(max(1, len(new_calib)))
    if on_pol_frac + 1e-12 < float(min_on_policy_frac):
        raise ValueError(f"on_policy_frac={on_pol_frac:.4f} < required {min_on_policy_frac:.4f}")

    lines = [
        json.dumps(
            {
                "input_ids": r["input_ids"],
                "score_mask": r["score_mask"],
                "domain": r["domain"],
                "effort": r["effort"],
                "on_policy": bool(r.get("on_policy", False)),
                "raw_continuation": bool(r.get("raw_continuation", False)),
                "scored_tokens": int(r["scored_tokens"]),
                "sha256": r["sha256"],
            },
            allow_nan=False,
        )
        for r in new_calib
    ]
    _atomic_write_text(calib_path, "\n".join(lines) + "\n")

    tot_tok = sum(len(r["input_ids"]) for r in new_calib)
    scored_tok = sum(int(r["scored_tokens"]) for r in new_calib)
    manifest["sha256s"][calib_path.name] = _file_sha256(calib_path)
    manifest["calib"] = {
        "count": len(new_calib),
        "seq_len": seq_len,
        "total_tokens": tot_tok,
        "scored_tokens": scored_tok,
        "scored_token_frac": round(scored_tok / max(1, tot_tok), 4),
        "on_policy_seqs": on_pol_cnt,
        "on_policy_frac": round(on_pol_frac, 4),
        "domains": dict(sorted(Counter(r["domain"] for r in new_calib).items())),
        "efforts": dict(sorted(Counter(r["effort"] for r in new_calib).items())),
    }
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, allow_nan=False) + "\n")

    # Hard verify immutable blind splits.
    for p in (val_path, sealed_path, g1_path):
        if _file_sha256(p) != pre_hashes[p.name]:
            raise AssertionError(f"Immutable split {p.name} SHA-256 changed during on-policy blend!")

    think_id: Optional[int] = None
    hf_tok = getattr(tokenizer, "_hf_tok", None)
    compat_tok = getattr(tokenizer, "_compat_tok", None)
    if hf_tok is not None and hasattr(hf_tok, "convert_tokens_to_ids"):
        try:
            cand = hf_tok.convert_tokens_to_ids("<think>")
            if cand is not None and int(cand) >= 0:
                think_id = int(cand)
        except Exception:
            think_id = None
    elif compat_tok is not None and hasattr(compat_tok, "token_to_id"):
        cand = compat_tok.token_to_id("<think>")
        if cand is not None:
            think_id = int(cand)
    if think_id is None and hasattr(tokenizer, "encode_raw"):
        enc_t = tokenizer.encode_raw("<think>")
        if len(enc_t) == 1:
            think_id = int(enc_t[0])

    on_pol_rows = [r for r in new_calib if bool(r.get("on_policy", False))]
    on_pol_by_dom = dict(sorted(Counter(str(r["domain"]) for r in on_pol_rows).items()))
    on_pol_effs = dict(sorted(Counter(str(r["effort"]) for r in on_pol_rows).items()))
    think_by_dom: Counter = Counter()
    think_rows = 0
    if think_id is not None:
        for r in on_pol_rows:
            if think_id in r["input_ids"]:
                think_rows += 1
                think_by_dom[str(r["domain"])] += 1

    return {
        "calib_path": str(calib_path),
        "calib_count": len(new_calib),
        "on_policy_seqs": on_pol_cnt,
        "on_policy_frac": round(on_pol_frac, 4),
        "on_policy_by_domain": on_pol_by_dom,
        "on_policy_efforts": on_pol_effs,
        "think_token_id": think_id,
        "on_policy_think_rows": think_rows,
        "on_policy_think_by_domain": dict(sorted(think_by_dom.items())),
        "on_policy_think_frac": round(think_rows / max(1, on_pol_cnt), 4),
        "immutable_splits_verified": True,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate & blend BF16 on-policy completions into `fqp-corpus-v1`.")
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--model-family", default="qwen4", choices=("qwen4", "inkling2", "generic"))
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b-bf16")
    ap.add_argument("--out-raw-jsonl", required=True)
    ap.add_argument("--prompts-jsonl", default=None)
    ap.add_argument("--exclude-prompts", action="append", default=[])
    ap.add_argument("--target-per-domain", type=int, default=52)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--blend-only", action="store_true")
    ap.add_argument("--allow-test-tokenizer", action="store_true")
    args = ap.parse_args(argv)

    spec = TokenizerSpec.for_family(args.model_family)
    collect_rep = None
    if not args.blend_only:
        prompts_items = _read_jsonl(Path(args.prompts_jsonl)) if args.prompts_jsonl else None
        collect_rep = collect_on_policy_completions(
            base_url=args.base_url,
            model=args.model,
            out_raw_jsonl=args.out_raw_jsonl,
            corpus_dir=args.corpus_dir,
            target_per_domain=args.target_per_domain,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            prompts_items=prompts_items,
            exclude_prompts=args.exclude_prompts,
            forbidden_markers=spec.forbidden_literal_markers,
            spec=spec,
            api_key=os.environ.get("FQP_API_KEY"),
        )

    blend_rep = None
    if not args.collect_only:
        if args.allow_test_tokenizer:
            tok: Any = OfflineTestTokenizer(eos_token_id=spec.eos_token_ids[0] if spec.eos_token_ids else 2)
        elif args.model_dir:
            tok = OfficialTokenizerAdapter(args.model_dir, spec)
        else:
            raise ValueError("Pass --model-dir <path> (or --allow-test-tokenizer for offline tests)")
        blend_rep = blend_on_policy_into_calib(
            corpus_dir=args.corpus_dir,
            on_policy_raw_jsonl=args.out_raw_jsonl,
            tokenizer=tok,
            spec=spec,
            target_per_domain=args.target_per_domain,
            seed=args.seed,
        )

    print(json.dumps({"collect": collect_rep, "blend": blend_rep}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
