"""Real tokenizer & Inkling 2 chat-template calibration/sealed-eval dataset builder.

Builds strictly disjoint `calib_512.jsonl` and `sealed_256.jsonl` token files rendered through
Inkling 2 Mini's `chat_template.jinja` across varied thinking effort levels (`0.0..0.99`),
combining diverse domains (prose, math, code, multi-turn chat, or local `--jsonl-input`).

Public HF datasets are ALWAYS downloaded with `token=False` so no stored HF token is ever sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


DEFAULT_EFFORTS = (0.0, 0.25, 0.5, 0.75, 0.99)


def _norm_hash(text: str) -> str:
    norm = " ".join(text.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _tokens_hash(ids: Sequence[int]) -> str:
    raw = ",".join(str(int(t)) for t in ids).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _unwrap_token_ids(ids: Any) -> List[int]:
    if not isinstance(ids, (list, tuple)) and hasattr(ids, "__getitem__") and "input_ids" in ids:
        ids = ids["input_ids"]
    return [int(t) for t in ids]


class _FallbackByteTokenizer:
    """Deterministic pure-Python byte+word tokenizer used ONLY for offline/unit-test runs."""

    def __init__(self, vocab_size: int = 500) -> None:
        self.vocab_size = int(vocab_size)

    def encode_messages(self, messages: Sequence[Dict[str, str]], effort: float = 0.9) -> List[int]:
        effort_tag = f"<|system|>\nThinking effort level: {0 if effort == 0 else effort}\n"
        parts: List[str] = []
        effort_emitted = False
        for m in messages:
            role = m.get("role", "user")
            if not effort_emitted and role != "system":
                parts.append(effort_tag)
                effort_emitted = True
            parts.append(f"<|{role}|>\n{m.get('content', '')}\n")
        if not effort_emitted:
            parts.append(effort_tag)
        text = "".join(parts)
        out: List[int] = []
        for tok in text.split():
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
            out.append(1 + (h % max(self.vocab_size - 2, 1)))
        return out


class _InklingTokenizerAdapter:
    """Wraps Inkling 2 Mini's real `AutoTokenizer` (or `tokenizers.Tokenizer`) with chat template."""

    def __init__(self, model_dir: str) -> None:
        self.model_dir = os.path.abspath(model_dir)
        self._hf_tok = None
        self._raw_tok = None
        self._template_str: Optional[str] = None
        tpl_path = os.path.join(self.model_dir, "chat_template.jinja")
        if os.path.isfile(tpl_path):
            with open(tpl_path, "r", encoding="utf-8") as f:
                self._template_str = f.read()

        try:
            from transformers import AutoTokenizer

            self._hf_tok = AutoTokenizer.from_pretrained(
                self.model_dir,
                trust_remote_code=False,
                local_files_only=True,
            )
            if self._template_str and not getattr(self._hf_tok, "chat_template", None):
                self._hf_tok.chat_template = self._template_str
            return
        except Exception:
            self._hf_tok = None

        tok_json = os.path.join(self.model_dir, "tokenizer.json")
        if os.path.isfile(tok_json):
            try:
                from tokenizers import Tokenizer

                self._raw_tok = Tokenizer.from_file(tok_json)
                return
            except Exception:
                self._raw_tok = None

        raise RuntimeError(
            f"Could not load real Inkling tokenizer from {self.model_dir}; "
            "install `transformers` (or `tokenizers`), or pass `--allow-fallback-tokenizer` for offline tests."
        )

    def _manual_inkling_render(
        self, messages: Sequence[Dict[str, str]], effort: float = 0.9
    ) -> str:
        # Matches Inkling 2 Mini `chat_template.jinja`: emits the effort header right before
        # the first non-system message.
        role_map = {
            "system": "<|message_system|>",
            "user": "<|message_user|>",
            "assistant": "<|message_model|>",
            "tool": "<|message_tool|>",
        }
        effort_val = 0 if effort == 0 else effort
        effort_chunk = f"<|message_system|><|content_text|>Thinking effort level: {effort_val}<|end_message|>"
        chunks: List[str] = []
        effort_emitted = False
        for m in messages:
            role = m.get("role", "user")
            if not effort_emitted and role != "system":
                chunks.append(effort_chunk)
                effort_emitted = True
            tag = role_map.get(role, "<|message_user|>")
            chunks.append(f"{tag}<|content_text|>{m.get('content', '')}<|end_message|>")
        if not effort_emitted:
            chunks.append(effort_chunk)
        return "".join(chunks)

    def encode_messages(self, messages: Sequence[Dict[str, str]], effort: float = 0.9) -> List[int]:
        if self._hf_tok is not None:
            try:
                ids = self._hf_tok.apply_chat_template(
                    list(messages),
                    tokenize=True,
                    add_generation_prompt=False,
                    reasoning_effort=effort,
                )
                return _unwrap_token_ids(ids)
            except Exception:
                rendered = self._manual_inkling_render(messages, effort=effort)
                return [int(t) for t in self._hf_tok.encode(rendered, add_special_tokens=False)]
        assert self._raw_tok is not None
        rendered = self._manual_inkling_render(messages, effort=effort)
        return [int(t) for t in self._raw_tok.encode(rendered).ids]


def _make_messages(item: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build chat messages without injecting a Thinking-effort system message.

    Inkling 2 Mini's `chat_template.jinja` emits `<|message_system|><|content_text|>Thinking effort level: {num}<|end_message|>`
    automatically from the `reasoning_effort` kwarg passed to `apply_chat_template`.
    """
    if "messages" in item and isinstance(item["messages"], list):
        msgs = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in item["messages"]
            if isinstance(m, dict) and "role" in m and "content" in m
        ]
        if msgs:
            return msgs

    prompt = str(item.get("prompt") or item.get("question") or "")
    response = str(item.get("response") or item.get("answer") or item.get("code") or "")
    text = str(item.get("text") or "")
    if prompt and response:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    return [
        {"role": "user", "content": f"Analyze and continue the following {item.get('domain', 'text')} excerpt."},
        {"role": "assistant", "content": text or prompt or response},
    ]


def _load_local_jsonl_items(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                items.append({"domain": "local", "text": obj})
            elif isinstance(obj, dict):
                obj.setdefault("domain", "local")
                items.append(obj)
    if not items:
        raise ValueError(f"no records found in {path}")
    return items


def _load_public_hf_items(target_total: int, seed: int) -> List[Dict[str, Any]]:
    """Stream diverse public datasets (prose, math, code, chat) with `token=False` ALWAYS."""
    from datasets import load_dataset

    per_domain = max((target_total * 2) // 4 + 64, 128)
    rng = random.Random(seed)
    collected: List[Dict[str, Any]] = []

    def _take_stream(ds_iter, limit: int, fn: Callable[[dict], Optional[Dict[str, Any]]]) -> None:
        got = 0
        for row in ds_iter:
            item = fn(row)
            if item is not None:
                collected.append(item)
                got += 1
                if got >= limit:
                    break

    # 1. General prose (WikiText-103) — `token=False` guaranteed.
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True, token=False)
        buf: List[str] = []
        buf_chars = 0
        prose_items: List[Dict[str, Any]] = []
        for row in ds:
            t = str(row.get("text", "")).strip()
            if not t or t.startswith("="):
                continue
            buf.append(t)
            buf_chars += len(t)
            if buf_chars >= 2200:
                prose_items.append({"domain": "prose", "text": "\n\n".join(buf)})
                buf.clear()
                buf_chars = 0
                if len(prose_items) >= per_domain:
                    break
        collected.extend(prose_items)
    except Exception as exc:
        print(f"warning: wikitext stream failed ({exc})", file=sys.stderr)

    # 2. Math reasoning (GSM8K) — `token=False`.
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True, token=False)
        _take_stream(
            ds,
            per_domain,
            lambda r: {
                "domain": "math",
                "prompt": str(r.get("question", "")).strip(),
                "response": str(r.get("answer", "")).strip(),
            }
            if r.get("question") and r.get("answer")
            else None,
        )
    except Exception as exc:
        print(f"warning: gsm8k stream failed ({exc})", file=sys.stderr)

    # 3. Code (MBPP sanitized) — `token=False`.
    try:
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train", streaming=True, token=False)
        _take_stream(
            ds,
            per_domain,
            lambda r: {
                "domain": "code",
                "prompt": str(r.get("prompt", "")).strip(),
                "response": str(r.get("code", "")).strip(),
            }
            if r.get("prompt") and r.get("code")
            else None,
        )
    except Exception as exc:
        print(f"warning: mbpp stream failed ({exc})", file=sys.stderr)

    # 4. Multi-turn chat / instruction following (UltraChat 200k) — `token=False`.
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, token=False)
        _take_stream(
            ds,
            per_domain,
            lambda r: {"domain": "chat", "messages": r["messages"]}
            if isinstance(r.get("messages"), list) and len(r["messages"]) >= 2
            else None,
        )
    except Exception as exc:
        print(f"warning: ultrachat stream failed ({exc})", file=sys.stderr)

    if len(collected) < target_total:
        raise RuntimeError(
            f"loaded only {len(collected)} public items, need at least {target_total}; "
            "check network access or supply --jsonl-input."
        )
    rng.shuffle(collected)
    return collected


def build_disjoint_datasets(
    items: Sequence[Dict[str, Any]],
    encode_messages_fn: Callable[..., List[int]],
    calib_out: str,
    eval_out: str,
    calib_seqs: int = 512,
    eval_seqs: int = 256,
    seq_len: int = 512,
    min_tokens: int = 32,
    seed: int = 20261125,
    efforts: Sequence[float] = DEFAULT_EFFORTS,
    manifest_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Deduplicate, tokenize through Inkling chat template, and write strictly disjoint JSONLs."""
    rng = random.Random(seed)
    pool = list(items)
    rng.shuffle(pool)

    seen_text_hashes = set()
    seen_tok_hashes = set()
    records: List[Dict[str, Any]] = []
    needed = calib_seqs + eval_seqs

    for idx, item in enumerate(pool):
        # Canonical text fingerprint before formatting so duplicates can never cross calib/eval.
        raw_fp = _norm_hash(json.dumps(item, sort_keys=True, ensure_ascii=False))
        if raw_fp in seen_text_hashes:
            continue
        effort = float(efforts[idx % len(efforts)])
        msgs = _make_messages(item)
        ids = encode_messages_fn(msgs, effort=effort)
        if len(ids) < min_tokens:
            continue
        ids = [int(t) for t in ids[:seq_len]]
        tok_fp = _tokens_hash(ids)
        if tok_fp in seen_tok_hashes:
            continue
        seen_text_hashes.add(raw_fp)
        seen_tok_hashes.add(tok_fp)
        records.append(
            {
                "input_ids": ids,
                "domain": str(item.get("domain", "unknown")),
                "effort": effort,
                "sha256": tok_fp,
                "source_sha256": raw_fp,
            }
        )
        if len(records) >= needed:
            break

    if len(records) < needed:
        raise ValueError(
            f"only {len(records)} unique valid sequences (>= {min_tokens} tokens) available; "
            f"need calib_seqs ({calib_seqs}) + eval_seqs ({eval_seqs}) = {needed}"
        )

    # Stratified/shuffled split: take sealed eval first, remaining for calibration.
    rng.shuffle(records)
    eval_recs = records[:eval_seqs]
    calib_recs = records[eval_seqs : eval_seqs + calib_seqs]

    # Hard disjointness assertion on BOTH source text hashes and exact token-sequence hashes!
    eval_src_h = {r["source_sha256"] for r in eval_recs}
    calib_src_h = {r["source_sha256"] for r in calib_recs}
    eval_tok_h = {r["sha256"] for r in eval_recs}
    calib_tok_h = {r["sha256"] for r in calib_recs}
    if not eval_src_h.isdisjoint(calib_src_h) or not eval_tok_h.isdisjoint(calib_tok_h):
        raise AssertionError("calibration and sealed eval splits overlap!")

    for out_path, recs in ((calib_out, calib_recs), (eval_out, eval_recs)):
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(
                    json.dumps(
                        {
                            "input_ids": r["input_ids"],
                            "domain": r["domain"],
                            "effort": r["effort"],
                            "sha256": r["sha256"],
                        }
                    )
                    + "\n"
                )

    def _split_summary(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        lens = [len(r["input_ids"]) for r in recs]
        return {
            "count": len(recs),
            "total_tokens": int(sum(lens)),
            "min_len": int(min(lens)) if lens else 0,
            "max_len": int(max(lens)) if lens else 0,
            "mean_len": float(sum(lens) / max(len(lens), 1)),
            "domains": dict(sorted(Counter(r["domain"] for r in recs).items())),
            "efforts": dict(sorted(Counter(f"{r['effort']:.2f}" for r in recs).items())),
        }

    manifest = {
        "seed": seed,
        "seq_len": seq_len,
        "min_tokens": min_tokens,
        "disjoint_verified": True,
        "calib_path": os.path.abspath(calib_out),
        "eval_path": os.path.abspath(eval_out),
        "calib": _split_summary(calib_recs),
        "eval": _split_summary(eval_recs),
    }
    if manifest_out is None:
        manifest_out = os.path.join(os.path.dirname(os.path.abspath(calib_out)), "dataset_manifest.json")
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.hrnax.prep_tokens",
        description="Build disjoint Inkling 2 calibration and sealed-eval token JSONL files.",
    )
    p.add_argument("--model-dir", default=None, help="Local native Inkling 2 Mini checkpoint directory")
    p.add_argument("--jsonl-input", default=None, help="Optional local JSONL source instead of public HF datasets")
    p.add_argument("--calib-out", default="calib_512.jsonl", help="Output path for calibration JSONL")
    p.add_argument("--eval-out", default="sealed_256.jsonl", help="Output path for sealed eval JSONL")
    p.add_argument("--manifest-out", default=None, help="Optional output path for summary manifest JSON")
    p.add_argument("--calib-seqs", type=int, default=512, help="Number of calibration sequences")
    p.add_argument("--eval-seqs", type=int, default=256, help="Number of sealed eval sequences")
    p.add_argument("--seq-len", type=int, default=512, help="Maximum tokens per sequence")
    p.add_argument("--min-tokens", type=int, default=32, help="Drop sequences shorter than this")
    p.add_argument("--effort-levels", default="0.0,0.25,0.5,0.75,0.99", help="Comma-separated thinking effort levels")
    p.add_argument("--seed", type=int, default=20261125, help="Deterministic shuffle seed")
    p.add_argument(
        "--allow-fallback-tokenizer",
        action="store_true",
        help="Allow deterministic fallback tokenizer for offline unit tests (never use for real runs)",
    )
    p.add_argument("--fallback-vocab-size", type=int, default=500)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    efforts = [float(x.strip()) for x in args.effort_levels.split(",") if x.strip()]

    if args.model_dir and not args.allow_fallback_tokenizer:
        tok = _InklingTokenizerAdapter(args.model_dir)
    elif args.allow_fallback_tokenizer:
        tok = _FallbackByteTokenizer(vocab_size=args.fallback_vocab_size)
    else:
        raise ValueError("pass --model-dir <Inkling-2-Mini dir> (or --allow-fallback-tokenizer for offline tests)")

    if args.jsonl_input:
        items = _load_local_jsonl_items(args.jsonl_input)
    else:
        items = _load_public_hf_items(args.calib_seqs + args.eval_seqs, seed=args.seed)

    manifest = build_disjoint_datasets(
        items=items,
        encode_messages_fn=tok.encode_messages,
        calib_out=args.calib_out,
        eval_out=args.eval_out,
        calib_seqs=args.calib_seqs,
        eval_seqs=args.eval_seqs,
        seq_len=args.seq_len,
        min_tokens=args.min_tokens,
        seed=args.seed,
        efforts=efforts,
        manifest_out=args.manifest_out,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
