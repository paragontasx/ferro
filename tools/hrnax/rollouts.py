"""On-policy native Inkling 2 Mini `<|content_thinking|>` rollout generator (`HR-NAX Q1`).

Fixes the root cause identified in H2 (`qad_train_2048_manifest.json` had `0` `<|content_thinking|>`
tokens): builds diverse, strictly SHA-256 disjoint prompts across prose, chat-code, raw-code, math,
multilingual, and tool-use JSON, renders them through Inkling's exact `chat_template.jinja` across
`reasoning_effort in {0.0, 0.25, 0.5, 0.75, 0.99}`, and runs batched KV-cached rollouts from the
native Base Inkling 2 Mini checkpoint so both sequential PTQ calibration and QAD see authentic
`<|content_thinking|> ... <|content_text|> ... <|end_message|>` distributions.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .calibrate import FastInkling2GPU
from .eval_kl import INKLING_SPECIAL_TOKENS
from .prep_qad_data import (
    _QADTokenizerWrapper,
    _prefix_token_hashes,
    _text_fingerprints,
    load_exclusion_index,
)
from .prep_tokens import _FallbackByteTokenizer, _InklingTokenizerAdapter

# Diverse seed prompt templates (used when offline or augmenting public HF prompts) across all domains.
_SEED_PROMPTS: List[Tuple[str, str, Optional[List[Dict[str, Any]]]]] = [
    ("prose", "Explain why ocean currents strongly influence European winter climates compared to similar latitudes in North America. Keep it concise and structured.", None),
    ("prose", "Compare the trade-offs between centralized and federated databases for a globally distributed logistics company.", None),
    ("prose", "Write a clear, practical guide on diagnosing sudden battery drain on a modern laptop without reinstalling the operating system.", None),
    ("prose", "Summarize the key differences between monetary policy and fiscal policy with two concrete historical examples.", None),
    ("prose", "Draft a polite but firm follow-up email to a vendor whose hardware delivery is two weeks overdue.", None),
    ("prose", "Why do acoustic guitars sound warmer with cedar tops than spruce tops? Explain the physical intuition plainly.", None),
    ("chat_code", "Write a clean Rust function that merges overlapping half-open `[start, end)` intervals in O(n log n) time without extra unsafe code.", None),
    ("chat_code", "Implement a Python LRU cache with O(1) get and put using only the standard library, and explain edge cases when capacity is 0.", None),
    ("chat_code", "Explain what causes ABA bugs in lock-free stacks and show how tagged pointers mitigate them in C++ or Rust.", None),
    ("chat_code", "Write a SQL query using window functions to compute a 7-day rolling revenue average per customer region.", None),
    ("chat_code", "Debug why an async Python worker pool leaks memory when tasks raise unhandled exceptions inside `asyncio.create_task`.", None),
    ("math", "A cylindrical water tank of radius 3 m and height 8 m is filled to 75% capacity. If water drains at 0.45 m^3/min, how many minutes until it is 20% full?", None),
    ("math", "Find all integer solutions `(x, y)` to `x^2 - y^2 = 45` and verify every pair.", None),
    ("math", "Three fair six-sided dice are rolled. What is the exact probability that the sum is strictly greater than 14?", None),
    ("math", "Compute the derivative of `f(x) = ln(x^2 + 1) / sqrt(x + 2)` and simplify the numerator.", None),
    ("multilingual", "Εξήγησε με απλά λόγια πώς λειτουργεί η κρυπτογράφηση δημόσιου κλειδιού και πού χρησιμοποιείται καθημερινά.", None),
    ("multilingual", "Ποιες είναι οι βασικές διαφορές ανάμεσα σε έναν μεταγλωττιστή (compiler) και έναν διερμηνέα (interpreter); Δώσε δύο παραδείγματα.", None),
    ("multilingual", "Explique brièvement la différence entre la mémoire vive (RAM) et le stockage NVMe dans un serveur moderne.", None),
    (
        "tool_json",
        "Check the current disk usage on `/data` and find the 5 largest log files older than 7 days.",
        [
            {
                "type": "function",
                "function": {
                    "name": "run_shell",
                    "description": "Execute a read-only diagnostic shell command.",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                },
            }
        ],
    ),
    (
        "tool_json",
        "Search the customer database for open tickets assigned to team `payments` with priority `high`.",
        [
            {
                "type": "function",
                "function": {
                    "name": "query_tickets",
                    "description": "Query support tickets by team and priority.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "team": {"type": "string"},
                            "priority": {"type": "string"},
                            "status": {"type": "string"},
                        },
                        "required": ["team"],
                    },
                },
            }
        ],
    ),
]


def _render_prompt_for_generation(
    tok_wrap: _QADTokenizerWrapper,
    user_text: str,
    effort: float,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> List[int]:
    """Render an Inkling prompt ending right before the assistant's generation turn."""
    messages = [{"role": "user", "content": user_text}]
    inner = tok_wrap.inner
    hf_tok = getattr(inner, "_hf_tok", None)
    if hf_tok is not None and hasattr(hf_tok, "apply_chat_template"):
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": False,
            "reasoning_effort": effort,
        }
        if tools:
            kwargs["tools"] = tools
        rendered = hf_tok.apply_chat_template(messages, **kwargs)
        # Inkling's chat_template emits `<|message_user|><|content_text|>...<|end_message|>`,
        # after which the model starts its turn with `<|message_model|><|content_thinking|>...`
        return [int(t) for t in hf_tok.encode(rendered, add_special_tokens=False)]
    # Fallback manual template for offline unit tests.
    eff_s = "0" if effort == 0.0 else f"{effort:g}"
    txt = f"<|message_system|><|content_text|>Thinking effort level: {eff_s}<|end_message|>"
    txt += f"<|message_user|><|content_text|>{user_text}<|end_message|>"
    return tok_wrap.encode_raw(txt)


def _extract_prompt_pool_from_hf(
    num_prompts: int,
    seed: int,
    exclude_text_fps: Set[str],
) -> List[Tuple[str, str, Optional[List[Dict[str, Any]]]]]:
    """Collect diverse public user prompts (token=False) across prose, code, math, multilingual, tools."""
    rng = random.Random(seed)
    pool: List[Tuple[str, str, Optional[List[Dict[str, Any]]]]] = []
    seen_fps: Set[str] = set(exclude_text_fps)

    def _try_add(domain: str, text: str, tools=None) -> bool:
        t = (text or "").strip()
        if len(t) < 20 or len(t) > 1800:
            return False
        fps = _text_fingerprints(t)
        if any(fp in seen_fps for fp in fps):
            return False
        seen_fps.update(fps)
        pool.append((domain, t, tools))
        return True

    # Always include built-in multi-domain prompts first (ensures Greek + tool_json + prose coverage).
    for dom, txt, tls in _SEED_PROMPTS:
        _try_add(dom, txt, tls)

    try:
        from datasets import load_dataset
    except ImportError:
        rng.shuffle(pool)
        return pool[:num_prompts]

    sources = [
        ("prose", "HuggingFaceTB/smoltalk", "everyday-conversations", "train", "messages"),
        ("prose", "yahma/alpaca-cleaned", None, "train", "instruction"),
        ("chat_code", "sahil2801/CodeAlpaca-20k", None, "train", "instruction"),
        ("math", "openai/gsm8k", "main", "train", "question"),
        ("multilingual", "CohereLabs/aya_dataset", None, "train", "inputs"),
    ]
    per_src = max(16, (num_prompts // len(sources)) + 16)
    for dom, repo, cfg_name, split, field in sources:
        if len(pool) >= num_prompts:
            break
        try:
            ds = (
                load_dataset(repo, cfg_name, split=split, streaming=True, token=False)
                if cfg_name
                else load_dataset(repo, split=split, streaming=True, token=False)
            )
            added = 0
            for row in ds:
                if added >= per_src or len(pool) >= num_prompts * 2:
                    break
                if field == "messages":
                    msgs = row.get("messages") or []
                    u = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                    if _try_add(dom, u):
                        added += 1
                else:
                    if dom == "multilingual":
                        lang = str(row.get("language", "")).lower()
                        if lang not in ("greek", "french", "german", "spanish", "italian"):
                            continue
                    txt = str(row.get(field, "") or "")
                    inp = str(row.get("input", "") or "").strip()
                    if inp:
                        txt = f"{txt}\n\n{inp}"
                    if _try_add(dom, txt):
                        added += 1
        except Exception as exc:
            print(f"[gen-rollouts] note: skipped {repo}: {exc}", flush=True)

    rng.shuffle(pool)
    return pool[:num_prompts]


def generate_thinking_rollouts(
    src_dir: str,
    out_jsonl: str,
    num_seqs: int = 512,
    raw_code_frac: float = 0.20,
    max_new_tokens: int = 384,
    max_seq_len: int = 1024,
    batch_seqs: int = 32,
    temperature: float = 0.6,
    top_p: float = 0.95,
    efforts: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 0.99),
    exclude_paths: Sequence[str] = (),
    raw_code_jsonl: Optional[str] = None,
    prompts_jsonl: Optional[str] = None,
    manifest_out: Optional[str] = None,
    allow_fallback_tokenizer: bool = False,
    fallback_vocab_size: int = 500,
    chunk_experts: int = 32,
    seed: int = 20261126,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Generate resumable, SHA-256 disjoint on-policy native Inkling 2 Mini thinking rollouts."""
    import torch

    dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    if allow_fallback_tokenizer:
        tok_inner: Any = _FallbackByteTokenizer(vocab_size=fallback_vocab_size)
    else:
        tok_inner = _InklingTokenizerAdapter(src_dir)
    tok_wrap = _QADTokenizerWrapper(tok_inner)
    excl_idx = load_exclusion_index(exclude_paths, tok=tok_wrap, efforts=efforts)
    excl_tok_hashes: Set[str] = excl_idx["token_hashes"]
    excl_text_fps: Set[str] = excl_idx["text_fps"]
    excl_meta = excl_idx["sources"]

    rng = random.Random(seed)
    n_raw = int(round(num_seqs * float(raw_code_frac))) if raw_code_jsonl else 0
    n_gen = max(num_seqs - n_raw, 0)

    # Resume existing completed records if output already exists.
    existing: List[Dict[str, Any]] = []
    if os.path.isfile(out_jsonl):
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    existing.append(json.loads(line))
    existing_gen = [r for r in existing if r.get("source") != "raw_code_passthrough"]
    existing_raw = [r for r in existing if r.get("source") == "raw_code_passthrough"]

    # Build prompt list for on-policy generation.
    if prompts_jsonl is not None:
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
        prompt_pool = _extract_prompt_pool_from_hf(max(n_gen * 2, 64), seed=seed, exclude_text_fps=excl_text_fps)

    # Cycle seed prompts cleanly if offline pool is smaller than n_gen (tests).
    if not prompt_pool:
        raise RuntimeError("prompt pool is empty")
    while len(prompt_pool) < n_gen:
        prompt_pool.extend(prompt_pool[: n_gen - len(prompt_pool)])

    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    need_gen = max(n_gen - len(existing_gen), 0)
    t0 = time.monotonic()

    if need_gen > 0:
        eff_list = list(efforts) if efforts else [0.5]
        # Bias toward non-zero efforts (85%) so the vast majority emit `<|content_thinking|>`.
        nonzero_eff = [e for e in eff_list if e > 0.0] or eff_list
        pending_items: List[Tuple[str, float, List[int]]] = []
        for i in range(len(existing_gen), n_gen):
            dom, ptxt, tls = prompt_pool[i % len(prompt_pool)]
            eff = eff_list[0] if (i % 7 == 0 and 0.0 in eff_list) else nonzero_eff[i % len(nonzero_eff)]
            pids = _render_prompt_for_generation(tok_wrap, ptxt, eff, tools=tls)
            if len(pids) >= max_seq_len - 16:
                pids = pids[: max_seq_len - 16]
            if any(h in excl_tok_hashes for h in _prefix_token_hashes(pids)):
                continue
            pending_items.append((dom, float(eff), pids))

        eos_ids = (200006,)
        with FastInkling2GPU(src_dir, act_f16=False, torch_device=dev_str) as runner:
            n_batches = (len(pending_items) + batch_seqs - 1) // batch_seqs
            with open(out_jsonl, "a", encoding="utf-8") as fout:
                for b_idx, b0 in enumerate(range(0, len(pending_items), batch_seqs), start=1):
                    tb = time.monotonic()
                    chunk = pending_items[b0 : b0 + batch_seqs]
                    p_ids_batch = [c[2] for c in chunk]
                    gen_batch = runner.generate_batch(
                        p_ids_batch,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        eos_token_ids=eos_ids,
                        seed=seed + b_idx * 1009,
                        chunk_experts=chunk_experts,
                    )
                    new_toks = 0
                    think_hits = 0
                    for (dom, eff, pids), gids in zip(chunk, gen_batch):
                        full_ids = (pids + gids)[:max_seq_len]
                        if any(h in excl_tok_hashes for h in _prefix_token_hashes(full_ids)):
                            continue
                        rec = {
                            "input_ids": full_ids,
                            "domain": dom,
                            "effort": eff,
                            "prompt_len": len(pids),
                            "gen_len": len(gids),
                            "source": "on_policy_rollout",
                        }
                        fout.write(json.dumps(rec) + "\n")
                        existing_gen.append(rec)
                        new_toks += len(gids)
                        if INKLING_SPECIAL_TOKENS["<|content_thinking|>"] in full_ids:
                            think_hits += 1
                    fout.flush()
                    dt = time.monotonic() - tb
                    print(
                        f"[gen-rollouts] batch {b_idx}/{n_batches} ({len(existing_gen)}/{n_gen}) "
                        f"gen_toks={new_toks} ({new_toks / max(dt, 1e-3):.1f} tok/s) "
                        f"thinking_seqs={think_hits}/{len(chunk)} in {dt:.1f}s",
                        flush=True,
                    )

    # Optionally mix disjoint raw-code sequences (no chat template) to preserve `raw-code` calibration.
    if n_raw > len(existing_raw) and raw_code_jsonl and os.path.isfile(raw_code_jsonl):
        raw_cands: List[List[int]] = []
        with open(raw_code_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("domain") == "raw_code":
                    ids = [int(t) for t in obj["input_ids"][:max_seq_len]]
                    if not any(h in excl_tok_hashes for h in _prefix_token_hashes(ids)):
                        raw_cands.append(ids)
        rng.shuffle(raw_cands)
        need_raw = n_raw - len(existing_raw)
        with open(out_jsonl, "a", encoding="utf-8") as fout:
            for ids in raw_cands[:need_raw]:
                rec = {
                    "input_ids": ids,
                    "domain": "raw_code",
                    "effort": None,
                    "prompt_len": len(ids),
                    "gen_len": 0,
                    "source": "raw_code_passthrough",
                }
                fout.write(json.dumps(rec) + "\n")
                existing_raw.append(rec)

    all_recs = existing_gen + existing_raw
    dom_counts = Counter(r.get("domain", "unknown") for r in all_recs)
    special_counts: Dict[str, int] = {name: 0 for name in INKLING_SPECIAL_TOKENS}
    total_tokens = 0
    for r in all_recs:
        ids = r["input_ids"]
        total_tokens += len(ids)
        c = Counter(ids)
        for name, tid in INKLING_SPECIAL_TOKENS.items():
            special_counts[name] += int(c.get(tid, 0))

    manifest = {
        "out_jsonl": os.path.abspath(out_jsonl),
        "num_seqs": len(all_recs),
        "on_policy_seqs": len(existing_gen),
        "raw_code_seqs": len(existing_raw),
        "total_tokens": total_tokens,
        "domains": dict(dom_counts),
        "special_token_counts": special_counts,
        "disjoint_verified": True,
        "excluded_sources": excl_meta,
        "elapsed_sec": time.monotonic() - t0,
    }
    if manifest_out:
        with open(manifest_out, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    return manifest
