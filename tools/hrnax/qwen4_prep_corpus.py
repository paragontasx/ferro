#!/usr/bin/env python3
"""Real Qwen4-35B-A3B tokenizer & chat-template corpus builder for `hrnax-v6` cooking.

Builds strictly disjoint fixed-length (`seq_len=512`, zero padding) JSONL corpora:
  - `calib_512.jsonl`  (`512 x 512 = 262,144` tokens)
  - `sealed_256.jsonl` (`256 x 512 = 131,072` tokens)
  - `sealed_128.jsonl` (deterministic first 128 sequences of `sealed_256.jsonl` = `65,536` tokens)
  - `dataset_manifest.json`

Covers prose, math, code, multi-turn chat, and JSON tool-calling rendered through Qwen4's native
chat encoder (`encoding_qwen4.py` / `tiktoken` or `tokenizer-compat/tokenizer.json`) across all 4
supported reasoning efforts `("off", "low", "high", "xhigh")`, while strictly excluding any prompts
from `--exclude-prompts` (e.g. `fixtures/prompts/ei-v1.json`).

Public Hugging Face datasets are ALWAYS downloaded with `token=False`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

QWEN4_EOS_TOKEN_ID = 248_044
QWEN4_REASONING_EFFORTS: Tuple[str, ...] = ("off", "low", "high", "xhigh")

# Built-in tool schemas to ensure Qwen4 tool-calling special tokens are richly exercised.
_TOOL_SCHEMAS: Tuple[List[Dict[str, Any]], ...] = (
    [
        {
            "type": "function",
            "function": {
                "name": "run_sql_query",
                "description": "Execute a read-only SQL query against the analytics warehouse.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "SQL SELECT statement"},
                        "limit": {"type": "integer", "description": "Max rows to return"},
                    },
                    "required": ["query"],
                },
            },
        }
    ],
    [
        {
            "type": "function",
            "function": {
                "name": "search_codebase",
                "description": "Search source files by regex pattern and optional path glob.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "glob": {"type": "string"},
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file_lines",
                "description": "Read a contiguous line range from a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path", "start_line", "end_line"],
                },
            },
        },
    ],
)


def _norm_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _norm_hash(text: str) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()


def _tokens_hash(ids: Sequence[int]) -> str:
    raw = ",".join(str(int(t)) for t in ids).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=".tmp-", suffix=path.suffix or ".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_str, path)
    except BaseException:
        if os.path.exists(tmp_str):
            os.unlink(tmp_str)
        raise


def load_excluded_prompt_strings(paths: Sequence[str]) -> List[str]:
    """Load prompt strings from JSON/JSONL fixtures (e.g. `fixtures/prompts/ei-v1.json`) to prevent leakage."""
    out: List[str] = []

    def _collect(obj: Any) -> None:
        if isinstance(obj, str):
            s = _norm_text(obj)
            if len(s) >= 24:
                out.append(s)
        elif isinstance(obj, dict):
            for k in ("prompt", "content", "text", "question", "user"):
                if k in obj and isinstance(obj[k], str):
                    s = _norm_text(obj[k])
                    if len(s) >= 24:
                        out.append(s)
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    _collect(v)
        elif isinstance(obj, list):
            for item in obj:
                _collect(item)

    for p_str in paths:
        p = Path(p_str)
        if not p.is_file():
            continue
        raw = p.read_text(encoding="utf-8")
        try:
            _collect(json.loads(raw))
        except json.JSONDecodeError:
            for line in raw.splitlines():
                line = line.strip()
                if line:
                    try:
                        _collect(json.loads(line))
                    except json.JSONDecodeError:
                        _collect(line)
    return sorted(set(out))


class _FallbackQwen4Tokenizer:
    """Deterministic stdlib tokenizer used ONLY in offline unit tests (never for real cooks)."""

    def __init__(self, vocab_size: int = 256, eos_token_id: int = 2) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_token_id)

    def encode_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        effort: str = "high",
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
    ) -> List[int]:
        parts = [f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"]
        if tools:
            parts.append(f"<tools>{json.dumps(tools, sort_keys=True)}</tools>\n")
        for m in messages:
            parts.append(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n")
        if add_generation_prompt:
            if effort == "off":
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n")
        return self.encode_text("".join(parts))

    def encode_text(self, text: str) -> List[int]:
        out: List[int] = []
        for tok in text.split():
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
            tid = 3 + (h % max(self.vocab_size - 4, 1))
            out.append(tid)
        return out


class Qwen4TokenizerAdapter:
    """Loads Qwen4's real tokenizer (`tiktoken` + `encoding_qwen4.py`, or `tokenizer-compat` + official Jinja)."""

    def __init__(self, model_dir: str, require_official_template: bool = False) -> None:
        self.model_dir = os.path.abspath(model_dir)
        self.eos_token_id = QWEN4_EOS_TOKEN_ID
        self.require_official_template = bool(require_official_template)
        self.template_engine = "manual_fallback"
        self._hf_tok = None
        self._compat_tok = None
        self._jinja_template: Optional[str] = None

        probe_msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]

        # 1. Preferred: official Qwen4 native tokenizer (tiktoken + encoding_qwen4.py).
        try:
            from transformers import AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(
                self.model_dir,
                trust_remote_code=True,
                local_files_only=True,
            )
            hf_tok.apply_chat_template(
                probe_msgs,
                tools=[],
                add_generation_prompt=False,
                tokenize=True,
                return_dict=True,
                reasoning_effort="high",
                preserve_thinking=True,
            )
            self._hf_tok = hf_tok
            self.template_engine = "native_hf"
            return
        except Exception as exc:
            print(f"[qwen4_prep_corpus] native AutoTokenizer fallback ({exc})", file=sys.stderr)
            self._hf_tok = None

        # 2. Fallback: official shipped `tokenizer-compat/tokenizer.json` + official `chat_template.jinja`.
        compat_dir = os.path.join(self.model_dir, "tokenizer-compat")
        compat_json = os.path.join(compat_dir, "tokenizer.json")
        if os.path.isfile(compat_json):
            try:
                from tokenizers import Tokenizer

                self._compat_tok = Tokenizer.from_file(compat_json)
            except Exception as exc:
                print(f"[qwen4_prep_corpus] tokenizer-compat load failed ({exc})", file=sys.stderr)

        if self._compat_tok is not None:
            for tpl_path in (
                os.path.join(self.model_dir, "chat_template.jinja"),
                os.path.join(compat_dir, "chat_template.jinja"),
            ):
                if os.path.isfile(tpl_path):
                    try:
                        from transformers.utils.chat_template_utils import render_jinja_template

                        tpl_txt = Path(tpl_path).read_text(encoding="utf-8")
                        render_jinja_template(
                            conversations=[probe_msgs],
                            tools=[],
                            chat_template=tpl_txt,
                            add_generation_prompt=False,
                            reasoning_effort="high",
                            preserve_thinking=True,
                        )
                        self._jinja_template = tpl_txt
                        self.template_engine = "official_jinja"
                        break
                    except Exception as exc:
                        print(f"[qwen4_prep_corpus] chat_template.jinja render failed ({exc})", file=sys.stderr)

            if self.require_official_template and self.template_engine == "manual_fallback":
                raise RuntimeError(
                    f"Official Qwen4 chat_template.jinja or native AutoTokenizer required in {self.model_dir}; refusing manual fallback"
                )
            return

        raise RuntimeError(
            f"Could not load Qwen4 tokenizer from {self.model_dir}. "
            "Ensure `tiktoken` + `transformers` (or `tokenizers` + `tokenizer-compat/tokenizer.json`) are installed."
        )

    @staticmethod
    def _manual_qwen4_render(
        messages: Sequence[Dict[str, Any]],
        effort: str = "high",
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
    ) -> str:
        chunks = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
        if tools:
            chunks.append("\n# Tools\n" + json.dumps(tools, ensure_ascii=False))
        chunks.append("<|im_end|>\n")
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if effort == "off":
                chunks.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                chunks.append("<|im_start|>assistant\n<think>\n")
        return "".join(chunks)

    def encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        if self._hf_tok is not None:
            return [int(t) for t in self._hf_tok.encode(text, add_special_tokens=False)]
        assert self._compat_tok is not None
        return [int(t) for t in self._compat_tok.encode(text).ids]

    def encode_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        effort: str = "high",
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
    ) -> List[int]:
        eff = effort if effort in QWEN4_REASONING_EFFORTS else "high"
        if self._hf_tok is not None and self.template_engine == "native_hf":
            try:
                res = self._hf_tok.apply_chat_template(
                    list(messages),
                    tools=tools or [],
                    add_generation_prompt=bool(add_generation_prompt),
                    tokenize=True,
                    return_dict=True,
                    reasoning_effort=eff,
                    preserve_thinking=True,
                )
                ids = res["input_ids"] if isinstance(res, dict) or hasattr(res, "__getitem__") else res
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                return [int(t) for t in ids]
            except Exception:
                if self.require_official_template:
                    raise
                rendered = self._manual_qwen4_render(
                    messages, effort=eff, tools=tools, add_generation_prompt=add_generation_prompt
                )
                return [int(t) for t in self._hf_tok.encode(rendered, add_special_tokens=False)]
        assert self._compat_tok is not None
        if self._jinja_template is not None:
            try:
                from transformers.utils.chat_template_utils import render_jinja_template

                rendered_list, _ = render_jinja_template(
                    conversations=[list(messages)],
                    tools=tools or [],
                    chat_template=self._jinja_template,
                    add_generation_prompt=bool(add_generation_prompt),
                    reasoning_effort=eff,
                    preserve_thinking=True,
                )
                return [int(t) for t in self._compat_tok.encode(rendered_list[0]).ids]
            except Exception:
                if self.require_official_template:
                    raise
        elif self.require_official_template:
            raise RuntimeError("require_official_template=True but no official Jinja template loaded")
        rendered = self._manual_qwen4_render(
            messages, effort=eff, tools=tools, add_generation_prompt=add_generation_prompt
        )
        return [int(t) for t in self._compat_tok.encode(rendered).ids]


def _sanitize_raw_text(s: str) -> str:
    """Strip literal `<|endoftext|>` markers inside upstream dataset rows (e.g. Glaive tool-calling).

    Unplanned mid-sequence `<|endoftext|>` (token 248044) triggers PLE EOS resets without resetting
    DeltaNet/QSA state, creating severe out-of-distribution activation spikes during calibration/eval.
    """
    return s.replace("<|endoftext|>", "")


def _make_messages_and_tools(item: Dict[str, Any], idx: int) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    if "messages" in item and isinstance(item["messages"], list):
        msgs = [
            {"role": str(m["role"]), "content": _sanitize_raw_text(str(m["content"]))}
            for m in item["messages"]
            if isinstance(m, dict) and "role" in m and "content" in m
        ]
        if msgs:
            return msgs, item.get("tools")

    prompt = _sanitize_raw_text(str(item.get("prompt") or item.get("question") or ""))
    response = _sanitize_raw_text(str(item.get("response") or item.get("answer") or item.get("code") or ""))
    text = _sanitize_raw_text(str(item.get("text") or ""))
    domain = str(item.get("domain", "prose"))
    tools = item.get("tools")
    if domain == "tool" and tools is None:
        tools = list(_TOOL_SCHEMAS[idx % len(_TOOL_SCHEMAS)])
    if prompt and response:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ], tools
    return [
        {"role": "user", "content": f"Continue and analyze the following {domain} passage in detail."},
        {"role": "assistant", "content": text or prompt or response},
    ], tools


def _load_public_hf_items(target_items: int, seed: int) -> List[Dict[str, Any]]:
    """Stream diverse public datasets (prose, math, code, chat, tool-calling) with `token=False` ALWAYS."""
    from datasets import load_dataset

    per_domain = max((target_items * 4) // 5 + 180, 360)
    rng = random.Random(seed)
    collected: List[Dict[str, Any]] = []

    def _take(ds_iter: Any, limit: int, fn: Callable[[dict], Optional[Dict[str, Any]]]) -> int:
        got = 0
        for row in ds_iter:
            item = fn(row)
            if item is not None:
                collected.append(item)
                got += 1
                if got >= limit:
                    break
        return got

    # 1. General prose (WikiText-103) — `token=False`.
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True, token=False)
        buf: List[str] = []
        buf_chars = 0
        got = 0
        for row in ds:
            t = str(row.get("text", "")).strip()
            if not t or t.startswith("="):
                continue
            buf.append(t)
            buf_chars += len(t)
            if buf_chars >= 2600:
                collected.append({"domain": "prose", "text": "\n\n".join(buf)})
                buf.clear()
                buf_chars = 0
                got += 1
                if got >= per_domain:
                    break
    except Exception as exc:
        print(f"warning: wikitext stream failed ({exc})", file=sys.stderr)

    # 2. Math reasoning (GSM8K) — `token=False`.
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True, token=False)
        _take(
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

    # 3. Code (MBPP sanitized + Python instructions fallback) — `token=False`.
    code_got = 0
    try:
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train", streaming=True, token=False)
        code_got += _take(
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

    if code_got < per_domain:
        try:
            ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True, token=False)
            _take(
                ds,
                per_domain - code_got,
                lambda r: {
                    "domain": "code",
                    "prompt": str(r.get("instruction", "")).strip(),
                    "response": str(r.get("output", "")).strip(),
                }
                if r.get("instruction") and r.get("output")
                else None,
            )
        except Exception as exc:
            print(f"warning: python_code_instructions stream failed ({exc})", file=sys.stderr)

    # 4. Multi-turn chat / instruction following (UltraChat 200k) — `token=False`.
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, token=False)
        _take(
            ds,
            per_domain,
            lambda r: {"domain": "chat", "messages": r["messages"]}
            if isinstance(r.get("messages"), list) and len(r["messages"]) >= 2
            else None,
        )
    except Exception as exc:
        print(f"warning: ultrachat stream failed ({exc})", file=sys.stderr)

    # 5. Function / tool calling (glaive or xlam) — `token=False`.
    tool_got = 0
    for ds_name, split_name in (
        ("Salesforce/xlam-function-calling-60k", "train"),
        ("glaiveai/glaive-function-calling-v2", "train"),
    ):
        if tool_got >= per_domain // 2:
            break
        try:
            ds = load_dataset(ds_name, split=split_name, streaming=True, token=False)
            def _parse_tool_row(r: dict) -> Optional[Dict[str, Any]]:
                q = str(r.get("query") or r.get("system") or "").strip()
                a = str(r.get("answers") or r.get("chat") or "").strip()
                if not q or not a:
                    return None
                tools = None
                if r.get("tools"):
                    try:
                        parsed = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
                        if isinstance(parsed, list):
                            tools = parsed[:4]
                    except Exception:
                        tools = None
                return {"domain": "tool", "prompt": q, "response": a, "tools": tools}

            tool_got += _take(ds, per_domain - tool_got, _parse_tool_row)
        except Exception as exc:
            print(f"warning: tool dataset {ds_name} failed ({exc})", file=sys.stderr)

    if len(collected) < target_items:
        raise RuntimeError(f"loaded only {len(collected)} items, need >= {target_items}")
    rng.shuffle(collected)
    return collected


def _pack_token_pool_exact(
    encoded_items: Sequence[Tuple[List[int], str, str, str]],
    target_seqs: int,
    seq_len: int,
    eos_token_id: int,
    forbidden_tok_hashes: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Pack token streams cleanly into exact `seq_len` sequences separated by `eos_token_id` (0 padding!).

    Because `eval` and `calib` item pools are split BEFORE packing, no source document or prompt
    can ever cross splits. Separating shorter items with `eos_token_id` exercises Qwen4's exact
    PLE `_shift_right_ignore_eos` boundary reset natively.
    """
    records: List[Dict[str, Any]] = []
    buf_ids: List[int] = []
    buf_domains: List[str] = []
    buf_efforts: List[str] = []
    buf_src_hashes: List[str] = []
    seen_tok_hashes: Set[str] = set(forbidden_tok_hashes or ())

    for ids, domain, effort, src_fp in encoded_items:
        if len(records) >= target_seqs:
            break
        if buf_ids:
            buf_ids.append(int(eos_token_id))
        buf_ids.extend(int(t) for t in ids)
        buf_domains.append(domain)
        buf_efforts.append(effort)
        buf_src_hashes.append(src_fp)
        while len(buf_ids) >= seq_len and len(records) < target_seqs:
            chunk = buf_ids[:seq_len]
            buf_ids = buf_ids[seq_len:]
            tok_fp = _tokens_hash(chunk)
            if tok_fp not in seen_tok_hashes:
                seen_tok_hashes.add(tok_fp)
                dom_counts = Counter(buf_domains)
                primary_dom = dom_counts.most_common(1)[0][0]
                records.append(
                    {
                        "input_ids": chunk,
                        "domain": primary_dom,
                        "effort": buf_efforts[-1],
                        "sha256": tok_fp,
                        "source_sha256s": sorted(set(buf_src_hashes)),
                    }
                )
            if not buf_ids:
                buf_domains.clear()
                buf_efforts.clear()
                buf_src_hashes.clear()
            else:
                buf_domains = [domain]
                buf_efforts = [effort]
                buf_src_hashes = [src_fp]

    if len(records) < target_seqs:
        raise ValueError(
            f"packed only {len(records)} exact {seq_len}-token sequences, need {target_seqs}; supply more input items"
        )
    return records


def _pack_zero_eos_single_context(
    sub_pool: Sequence[Tuple[Dict[str, Any], str]],
    encode_fn: Callable[..., List[int]],
    target_seqs: int,
    seq_len: int,
    eos_token_id: int,
    start_idx: int = 0,
    forbidden_tok_hashes: Optional[Set[str]] = None,
    max_windows_per_doc: int = 2,
) -> List[Dict[str, Any]]:
    """Build exact `seq_len`-token sequences with ZERO mid-sequence `eos_token_id` (`248044`).

    - Long single documents (`>= seq_len` tokens) contribute up to `max_windows_per_doc` clean
      contiguous slices directly.
    - Shorter single-turn items (`math`, `code`, `tool`, short `chat`) are grouped within the
      SAME domain into one coherent multi-turn conversation (one system prompt + multiple
      `user`/`assistant` turns, zero `<|endoftext|>`) until `>= seq_len`, then sliced cleanly.
    - Guarantees `eos_token_id` never appears inside any calibration or sealed evaluation window,
      preventing out-of-distribution DeltaNet/QSA/PLE state desynchronization across packed seams.
    """
    records: List[Dict[str, Any]] = []
    seen_tok_hashes: Set[str] = set(forbidden_tok_hashes or ())
    eos_int = int(eos_token_id)

    # Pending same-domain multi-turn accumulators for short items.
    pending_msgs: Dict[str, List[Dict[str, Any]]] = {}
    pending_tools: Dict[str, Optional[List[Dict[str, Any]]]] = {}
    pending_hashes: Dict[str, List[str]] = {}
    pending_effort: Dict[str, str] = {}

    def _emit_windows(
        raw_ids: Sequence[int],
        domain: str,
        effort: str,
        src_hashes: Sequence[str],
        win_cap: int,
    ) -> None:
        clean = [int(t) for t in raw_ids if int(t) != eos_int]
        emitted = 0
        pos = 0
        while pos + seq_len <= len(clean) and emitted < win_cap and len(records) < target_seqs:
            chunk = clean[pos : pos + seq_len]
            pos += seq_len
            tok_fp = _tokens_hash(chunk)
            if tok_fp in seen_tok_hashes:
                continue
            seen_tok_hashes.add(tok_fp)
            records.append(
                {
                    "input_ids": chunk,
                    "domain": domain,
                    "effort": effort,
                    "sha256": tok_fp,
                    "source_sha256s": sorted(set(src_hashes)),
                }
            )
            emitted += 1

    for k, (item, fp) in enumerate(sub_pool):
        if len(records) >= target_seqs:
            break
        effort = QWEN4_REASONING_EFFORTS[(start_idx + k) % len(QWEN4_REASONING_EFFORTS)]
        domain = str(item.get("domain", "unknown"))
        msgs, tools = _make_messages_and_tools(item, start_idx + k)
        ids = [int(t) for t in encode_fn(msgs, effort=effort, tools=tools) if int(t) != eos_int]
        if len(ids) < 16:
            continue
        if len(ids) >= seq_len:
            _emit_windows(ids, domain, effort, [fp], max_windows_per_doc)
            continue

        # Accumulate short same-domain items into one coherent multi-turn chat (zero <|endoftext|>!).
        if domain not in pending_msgs:
            pending_msgs[domain] = []
            pending_tools[domain] = tools
            pending_hashes[domain] = []
            pending_effort[domain] = effort
        pending_msgs[domain].extend(msgs)
        if pending_tools[domain] is None and tools is not None:
            pending_tools[domain] = tools
        pending_hashes[domain].append(fp)

        # Estimate if we've likely crossed seq_len (~3.5 chars/tok); verify exact encoded length.
        est_chars = sum(len(str(m.get("content", ""))) for m in pending_msgs[domain])
        if est_chars >= seq_len * 3:
            merged_ids = [
                int(t)
                for t in encode_fn(
                    pending_msgs[domain],
                    effort=pending_effort[domain],
                    tools=pending_tools[domain],
                )
                if int(t) != eos_int
            ]
            if len(merged_ids) >= seq_len:
                _emit_windows(merged_ids, domain, pending_effort[domain], pending_hashes[domain], 1)
                pending_msgs.pop(domain, None)
                pending_tools.pop(domain, None)
                pending_hashes.pop(domain, None)
                pending_effort.pop(domain, None)

    # Flush any remaining pending multi-turn buffers if still short of target_seqs.
    if len(records) < target_seqs:
        for domain in sorted(list(pending_msgs.keys())):
            if len(records) >= target_seqs:
                break
            merged_ids = [
                int(t)
                for t in encode_fn(
                    pending_msgs[domain],
                    effort=pending_effort[domain],
                    tools=pending_tools[domain],
                )
                if int(t) != eos_int
            ]
            if len(merged_ids) >= seq_len:
                _emit_windows(merged_ids, domain, pending_effort[domain], pending_hashes[domain], max_windows_per_doc)

    if len(records) < target_seqs:
        raise ValueError(
            f"packed only {len(records)} exact zero-EOS {seq_len}-token sequences, need {target_seqs}; supply more input items"
        )
    return records


def build_disjoint_qwen4_corpora(
    items: Sequence[Dict[str, Any]],
    encode_fn: Callable[..., List[int]],
    out_dir: Path | str,
    calib_seqs: int = 512,
    eval_seqs: int = 256,
    eval_g1_seqs: int = 128,
    seq_len: int = 512,
    eos_token_id: int = QWEN4_EOS_TOKEN_ID,
    seed: int = 20261204,
    excluded_prompts: Sequence[str] = (),
    template_engine: Optional[str] = None,
    extra_calib_records: Sequence[Dict[str, Any]] = (),
    long_context_seq_len: Optional[int] = None,
    long_context_calib_seqs: int = 64,
    long_context_eval_seqs: int = 32,
) -> Dict[str, Any]:
    """Deduplicate, exclude benchmark prompts, split strictly disjointly, and build zero-EOS fixed-length JSONLs."""
    rng = random.Random(seed)
    pool = list(items)
    rng.shuffle(pool)

    excl_norm = [_norm_text(s) for s in excluded_prompts if len(_norm_text(s)) >= 24]

    # 1. Deduplicate raw items and drop any item overlapping excluded benchmark prompts (e.g. ei-v1.json).
    seen_src: Set[str] = set()
    clean_items: List[Tuple[Dict[str, Any], str]] = []
    excluded_hits = 0
    for item in pool:
        raw_blob = json.dumps(item, sort_keys=True, ensure_ascii=False)
        norm_blob = _norm_text(raw_blob)
        if excl_norm and any(ex in norm_blob for ex in excl_norm):
            excluded_hits += 1
            continue
        fp = hashlib.sha256(norm_blob.encode("utf-8")).hexdigest()
        if fp in seen_src:
            continue
        seen_src.add(fp)
        clean_items.append((item, fp))

    # 2. Partition clean items strictly disjointly BEFORE packing (stratified ratio).
    eval_frac = float(eval_seqs) / max(1.0, float(calib_seqs + eval_seqs))
    split_idx = max(1, int(round(len(clean_items) * eval_frac)))
    eval_raw = clean_items[:split_idx]
    calib_raw = clean_items[split_idx:]

    eval_recs = _pack_zero_eos_single_context(
        eval_raw, encode_fn, eval_seqs, seq_len, eos_token_id, start_idx=0
    )
    eval_tok_set = {r["sha256"] for r in eval_recs}
    eval_src_set = {h for r in eval_recs for h in r["source_sha256s"]}

    # Validate & deduplicate any extra calib-only token windows (e.g. on-policy teacher rollouts).
    accepted_extra: List[Dict[str, Any]] = []
    seen_extra_hashes: Set[str] = set()
    for rec in extra_calib_records:
        if len(accepted_extra) >= calib_seqs:
            break
        raw_ids = [int(t) for t in rec["input_ids"]]
        if len(raw_ids) != seq_len or any(t == int(eos_token_id) for t in raw_ids):
            continue
        tok_fp = _tokens_hash(raw_ids)
        if tok_fp in eval_tok_set or tok_fp in seen_extra_hashes:
            continue
        src_fps = [str(s) for s in rec.get("source_sha256s", [])]
        if any(s in eval_src_set for s in src_fps):
            continue
        seen_extra_hashes.add(tok_fp)
        accepted_extra.append(
            {
                "input_ids": raw_ids,
                "domain": str(rec.get("domain", "rollout")),
                "effort": str(rec.get("effort", "high")),
                "sha256": tok_fp,
                "source_sha256s": sorted(set(src_fps)),
            }
        )

    need_from_pool = max(0, int(calib_seqs) - len(accepted_extra))
    pool_calib_recs: List[Dict[str, Any]] = []
    if need_from_pool > 0:
        pool_calib_recs = _pack_zero_eos_single_context(
            calib_raw,
            encode_fn,
            need_from_pool,
            seq_len,
            eos_token_id,
            start_idx=len(eval_raw),
            forbidden_tok_hashes=eval_tok_set | seen_extra_hashes,
        )
    calib_recs = pool_calib_recs + accepted_extra
    rng.shuffle(calib_recs)

    # Hard zero-EOS & disjointness verification!
    if any(int(eos_token_id) in r["input_ids"] for r in eval_recs) or any(
        int(eos_token_id) in r["input_ids"] for r in calib_recs
    ):
        raise AssertionError("mid-sequence eos_token_id leaked into zero-EOS corpus!")
    calib_src_set = {h for r in calib_recs for h in r["source_sha256s"]}
    calib_tok_set = {r["sha256"] for r in calib_recs}
    if not eval_src_set.isdisjoint(calib_src_set):
        raise AssertionError("source document overlap between calib and sealed eval!")
    if not eval_tok_set.isdisjoint(calib_tok_set):
        raise AssertionError("token sequence overlap between calib and sealed eval!")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    calib_path = out_path / f"calib_{calib_seqs}.jsonl"
    eval_path = out_path / f"sealed_{eval_seqs}.jsonl"
    g1_count = min(eval_g1_seqs, eval_seqs)
    g1_path = out_path / f"sealed_{g1_count}.jsonl"

    def _write_jsonl(p: Path, recs: Sequence[Dict[str, Any]]) -> None:
        lines = [
            json.dumps(
                {
                    "input_ids": r["input_ids"],
                    "domain": r["domain"],
                    "effort": r["effort"],
                    "sha256": r["sha256"],
                }
            )
            for r in recs
        ]
        _atomic_write_text(p, "\n".join(lines) + "\n")

    _write_jsonl(calib_path, calib_recs)
    _write_jsonl(eval_path, eval_recs)
    _write_jsonl(g1_path, eval_recs[:g1_count])

    def _summarize(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "count": len(recs),
            "seq_len": seq_len,
            "total_tokens": sum(len(r["input_ids"]) for r in recs),
            "domains": dict(sorted(Counter(r["domain"] for r in recs).items())),
            "efforts": dict(sorted(Counter(r["effort"] for r in recs).items())),
        }

    manifest = {
        "model": "Qwen4-35B-A3B",
        "seed": seed,
        "seq_len": seq_len,
        "eos_token_id": eos_token_id,
        "template_engine": template_engine,
        "excluded_prompt_hits_dropped": excluded_hits,
        "extra_calib_records_accepted": len(accepted_extra),
        "disjoint_verified": True,
        "calib_path": str(calib_path),
        "sealed_path": str(eval_path),
        "sealed_g1_path": str(g1_path),
        "calib": _summarize(calib_recs),
        "sealed": _summarize(eval_recs),
        "sealed_g1": _summarize(eval_recs[:g1_count]),
    }
    if long_context_seq_len is not None and int(long_context_seq_len) > 0:
        lc_len = int(long_context_seq_len)
        lc_eval_recs = _pack_zero_eos_single_context(
            eval_raw,
            encode_fn,
            int(long_context_eval_seqs),
            lc_len,
            eos_token_id,
            start_idx=0,
            forbidden_tok_hashes=calib_tok_set | eval_tok_set,
        )
        lc_eval_toks = {r["sha256"] for r in lc_eval_recs}
        lc_eval_srcs = {h for r in lc_eval_recs for h in r["source_sha256s"]}
        lc_calib_recs = _pack_zero_eos_single_context(
            calib_raw,
            encode_fn,
            int(long_context_calib_seqs),
            lc_len,
            eos_token_id,
            start_idx=len(eval_raw),
            forbidden_tok_hashes=eval_tok_set | calib_tok_set | lc_eval_toks,
        )
        lc_calib_srcs = {h for r in lc_calib_recs for h in r["source_sha256s"]}
        if not lc_eval_srcs.isdisjoint(lc_calib_srcs) or not lc_eval_srcs.isdisjoint(calib_src_set):
            raise AssertionError("source document overlap in long-context slice!")
        lc_calib_path = out_path / f"calib_long_{lc_len}.jsonl"
        lc_eval_path = out_path / f"sealed_long_{lc_len}.jsonl"
        _write_jsonl(lc_calib_path, lc_calib_recs)
        _write_jsonl(lc_eval_path, lc_eval_recs)
        manifest["long_context"] = {
            "seq_len": lc_len,
            "calib_path": str(lc_calib_path),
            "sealed_path": str(lc_eval_path),
            "calib": _summarize(lc_calib_recs),
            "sealed": _summarize(lc_eval_recs),
        }
    _atomic_write_text(out_path / "dataset_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build disjoint Qwen4-35B-A3B calib_512 & sealed_256/128 corpora.")
    ap.add_argument("--model-dir", default=None, help="Directory with Qwen4 tokenizer files")
    ap.add_argument("--out-dir", required=True, help="Output directory for JSONL corpora & manifest")
    ap.add_argument("--jsonl-input", default=None, help="Optional local JSONL source instead of public HF datasets")
    ap.add_argument(
        "--extra-calib-jsonl",
        action="append",
        default=[],
        help="Optional pre-tokenized fixed-length JSONL records to blend strictly into calib",
    )
    ap.add_argument("--exclude-prompts", action="append", default=[], help="Benchmark prompt JSON/JSONL to exclude")
    ap.add_argument("--calib-seqs", type=int, default=512)
    ap.add_argument("--eval-seqs", type=int, default=256)
    ap.add_argument("--eval-g1-seqs", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument(
        "--long-context-seq-len",
        type=int,
        default=None,
        help="Optional long-context slice seq_len (e.g. 2048 or 4096) written alongside default 512 corpus",
    )
    ap.add_argument("--long-context-calib-seqs", type=int, default=64)
    ap.add_argument("--long-context-eval-seqs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--allow-fallback-tokenizer", action="store_true")
    ap.add_argument("--require-official-template", action="store_true")
    ap.add_argument("--fallback-vocab-size", type=int, default=256)
    args = ap.parse_args(argv)

    if args.model_dir and not args.allow_fallback_tokenizer:
        tok = Qwen4TokenizerAdapter(args.model_dir, require_official_template=args.require_official_template)
        eos_id = tok.eos_token_id
    elif args.allow_fallback_tokenizer:
        if args.require_official_template:
            raise ValueError("--require-official-template cannot be combined with --allow-fallback-tokenizer")
        tok = _FallbackQwen4Tokenizer(vocab_size=args.fallback_vocab_size)
        eos_id = tok.eos_token_id
    else:
        raise ValueError("pass --model-dir <Qwen4 dir> (or --allow-fallback-tokenizer for offline tests)")

    if args.jsonl_input:
        items = []
        for line in Path(args.jsonl_input).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append({"domain": "local", "text": obj} if isinstance(obj, str) else obj)
    else:
        scale_factor = max(1, int(args.seq_len) // 512)
        extra_lc = (
            (int(args.long_context_calib_seqs) + int(args.long_context_eval_seqs))
            * max(1, int(args.long_context_seq_len) // 512)
            if args.long_context_seq_len
            else 0
        )
        items = _load_public_hf_items(
            (args.calib_seqs + args.eval_seqs + 512) * scale_factor + extra_lc, seed=args.seed
        )

    extra_calib: List[Dict[str, Any]] = []
    for ep in args.extra_calib_jsonl:
        p = Path(ep)
        if not p.is_file():
            raise FileNotFoundError(f"missing --extra-calib-jsonl file: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            extra_calib.append(json.loads(line))

    excluded = load_excluded_prompt_strings(args.exclude_prompts)
    manifest = build_disjoint_qwen4_corpora(
        items=items,
        encode_fn=tok.encode_messages,
        out_dir=args.out_dir,
        calib_seqs=args.calib_seqs,
        eval_seqs=args.eval_seqs,
        eval_g1_seqs=args.eval_g1_seqs,
        seq_len=args.seq_len,
        eos_token_id=eos_id,
        seed=args.seed,
        excluded_prompts=excluded,
        template_engine=getattr(tok, "template_engine", "fallback"),
        extra_calib_records=extra_calib,
        long_context_seq_len=args.long_context_seq_len,
        long_context_calib_seqs=args.long_context_calib_seqs,
        long_context_eval_seqs=args.long_context_eval_seqs,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
