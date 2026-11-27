"""Balanced 6-domain QAD training dataset builder (`qad_train_2048.jsonl`) for HR-NAX Milestone H2.

Builds `num_seqs` (default `2,048`) sequences of `min_tokens..seq_len` (`512–1,024` tokens,
`~1.5–2.0M` tokens total) across 6 domains specifically targeting every PTQ failure mode:
  1. `raw_code`     (25%): raw source code WITHOUT any chat template wrapper (fixes `raw-code` PTQ drift!)
  2. `chat_code`    (20%): chat coding Q&A rendered through Inkling's `chat_template.jinja`
  3. `prose`        (20%): multi-turn chat & general prose (`chat-prose` recovery)
  4. `math`         (15%): step-by-step math & reasoning
  5. `tool_json`    (10%): multi-turn tool declarations, JSON tool calls, and tool responses
  6. `multilingual` (10%): Greek (~60%) + European multilingual articles & Q&A

Strict rules enforced:
  - Public HF datasets are ALWAYS streamed with `token=False` (never transmits any HF token).
  - Strict SHA-256 disjointness verified against every `--exclude-jsonl` input, supporting
    token JSONLs (`sealed_256.jsonl`, `calib_512.jsonl`), text JSONLs, AND `fixtures/prompts/ei-v1.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .eval_kl import INKLING_SPECIAL_TOKENS
from .prep_tokens import (
    DEFAULT_EFFORTS,
    _FallbackByteTokenizer,
    _InklingTokenizerAdapter,
    _make_messages,
    _norm_hash,
    _tokens_hash,
    _unwrap_token_ids,
)

# Exact 6-domain default shares summing to 1.00 (`PLAN-hrnax-H2.md` §1).
QAD_DOMAIN_SHARES: Dict[str, float] = {
    "raw_code": 0.25,
    "chat_code": 0.20,
    "prose": 0.20,
    "math": 0.15,
    "tool_json": 0.10,
    "multilingual": 0.10,
}

_PREFIX_HASH_LENS = (32, 64, 128, 256, 512)
_SHINGLE_TOK_LEN = 24
_EXCL_SHINGLE_MAX_OFF = 48
_CAND_SHINGLE_OFFS = (0, 12, 24)
_TEXT_SHINGLE_LEN = 96


def _prefix_token_hashes(ids: Sequence[int]) -> List[str]:
    out = [_tokens_hash(ids)]
    n = len(ids)
    for plen in _PREFIX_HASH_LENS:
        if n >= plen:
            out.append(_tokens_hash(ids[:plen]))
    for off in _CAND_SHINGLE_OFFS:
        if off + _SHINGLE_TOK_LEN <= n:
            out.append("s:" + _tokens_hash(ids[off : off + _SHINGLE_TOK_LEN]))
    return out


def _exclusion_token_hashes(ids: Sequence[int]) -> List[str]:
    """Dense token hashes (full + prefixes + step-1 body shingles) to catch effort-header shifts."""
    out = _prefix_token_hashes(ids)
    n = len(ids)
    max_off = min(_EXCL_SHINGLE_MAX_OFF, n - _SHINGLE_TOK_LEN)
    for off in range(0, max_off + 1):
        out.append("s:" + _tokens_hash(ids[off : off + _SHINGLE_TOK_LEN]))
    return out


def _text_fingerprints(text: str) -> List[str]:
    norm = " ".join(text.strip().lower().split())
    if not norm:
        return []
    fps = [hashlib.sha256(norm.encode("utf-8")).hexdigest()]
    if len(norm) >= _TEXT_SHINGLE_LEN:
        fps.append(hashlib.sha256(norm[:_TEXT_SHINGLE_LEN].encode("utf-8")).hexdigest())
        mid = len(norm) // 2
        if mid + _TEXT_SHINGLE_LEN <= len(norm):
            fps.append(hashlib.sha256(norm[mid : mid + _TEXT_SHINGLE_LEN].encode("utf-8")).hexdigest())
    return fps


class _QADTokenizerWrapper:
    """Extends Inkling tokenizer with raw-text encoding (no template) and tool-call rendering."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def encode_raw(self, text: str) -> List[int]:
        """Encode raw text WITHOUT any chat template or thinking-effort wrapper."""
        if isinstance(self.inner, _FallbackByteTokenizer):
            out: List[int] = []
            for tok in text.split():
                h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
                out.append(1 + (h % max(self.inner.vocab_size - 2, 1)))
            return out
        hf_tok = getattr(self.inner, "_hf_tok", None)
        if hf_tok is not None:
            return [int(t) for t in hf_tok.encode(text, add_special_tokens=False)]
        raw_tok = getattr(self.inner, "_raw_tok", None)
        if raw_tok is not None:
            return [int(t) for t in raw_tok.encode(text).ids]
        raise RuntimeError("unsupported tokenizer adapter for encode_raw")

    def _manual_tool_render(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]],
        effort: float,
    ) -> str:
        role_map = {
            "system": "<|message_system|>",
            "user": "<|message_user|>",
            "assistant": "<|message_model|>",
            "tool": "<|message_tool|>",
        }
        effort_val = 0 if effort == 0 else effort
        chunks: List[str] = []
        if tools:
            tools_json = json.dumps(list(tools), ensure_ascii=False)
            chunks.append(f"<|message_system|><|content_text|>Available tools: {tools_json}<|end_message|>")
        effort_chunk = f"<|message_system|><|content_text|>Thinking effort level: {effort_val}<|end_message|>"
        effort_emitted = False
        for m in messages:
            role = str(m.get("role", "user"))
            if not effort_emitted and role != "system":
                chunks.append(effort_chunk)
                effort_emitted = True
            tag = role_map.get(role, "<|message_user|>")
            tool_calls = m.get("tool_calls")
            content = str(m.get("content") or "")
            if role == "assistant" and tool_calls:
                body_parts: List[str] = []
                if content:
                    body_parts.append(f"<|content_text|>{content}")
                for tc in tool_calls:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    payload = json.dumps(fn if isinstance(fn, dict) else tc, ensure_ascii=False)
                    body_parts.append(f"<|content_invoke_tool_json|>{payload}")
                chunks.append(f"{tag}{''.join(body_parts)}<|end_message|>")
            else:
                chunks.append(f"{tag}<|content_text|>{content}<|end_message|>")
        if not effort_emitted:
            chunks.append(effort_chunk)
        return "".join(chunks)

    def encode_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        effort: float = 0.5,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[int]:
        if isinstance(self.inner, _FallbackByteTokenizer):
            flat_msgs: List[Dict[str, str]] = []
            if tools:
                flat_msgs.append({"role": "system", "content": json.dumps(list(tools), sort_keys=True)})
            for m in messages:
                content = str(m.get("content") or "")
                if m.get("tool_calls"):
                    content = (content + " " + json.dumps(m["tool_calls"], sort_keys=True)).strip()
                flat_msgs.append({"role": str(m.get("role", "user")), "content": content})
            return self.inner.encode_messages(flat_msgs, effort=effort)

        hf_tok = getattr(self.inner, "_hf_tok", None)
        if hf_tok is not None:
            try:
                kw: Dict[str, Any] = {
                    "tokenize": True,
                    "add_generation_prompt": False,
                    "reasoning_effort": effort,
                }
                if tools:
                    kw["tools"] = list(tools)
                ids = hf_tok.apply_chat_template(list(messages), **kw)
                return _unwrap_token_ids(ids)
            except Exception:
                rendered = self._manual_tool_render(messages, tools=tools, effort=effort)
                return [int(t) for t in hf_tok.encode(rendered, add_special_tokens=False)]
        raw_tok = getattr(self.inner, "_raw_tok", None)
        if raw_tok is not None:
            rendered = self._manual_tool_render(messages, tools=tools, effort=effort)
            return [int(t) for t in raw_tok.encode(rendered).ids]
        return self.inner.encode_messages(messages, effort=effort)


def _extract_texts_from_obj(obj: Any) -> List[str]:
    texts: List[str] = []
    if isinstance(obj, str):
        if obj.strip():
            texts.append(obj)
    elif isinstance(obj, dict):
        for k in ("text", "code", "prompt", "question", "response", "answer", "content"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                texts.append(v)
        msgs = obj.get("messages")
        if isinstance(msgs, list):
            parts = []
            for m in msgs:
                if isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"].strip():
                    texts.append(m["content"])
                    parts.append(m["content"])
            if parts:
                texts.append("\n".join(parts))
    return texts


def load_exclusion_index(
    exclude_paths: Sequence[str],
    tok: Optional[_QADTokenizerWrapper] = None,
    efforts: Sequence[float] = DEFAULT_EFFORTS,
) -> Dict[str, Any]:
    """Load exact SHA-256 token hashes, prefix hashes, and normalized text fingerprints to exclude.

    Supports:
      - Token JSONL files (`sealed_256.jsonl`, `calib_512.jsonl`)
      - Raw text/chat JSONL files
      - `fixtures/prompts/ei-v1.json` manifest (resolving all referenced `ei-v1/*.json` prompts)
    """
    excluded_tok_hashes: Set[str] = set()
    excluded_text_fps: Set[str] = set()
    sources_meta: List[Dict[str, Any]] = []

    expanded_paths: List[str] = []
    for raw_p in exclude_paths:
        if not raw_p:
            continue
        for piece in str(raw_p).split(","):
            piece = piece.strip()
            if piece:
                expanded_paths.append(piece)

    for path in expanded_paths:
        abs_p = os.path.abspath(path)
        if not os.path.isfile(abs_p):
            raise FileNotFoundError(f"exclude file not found: {abs_p}")

        before_tok = len(excluded_tok_hashes)
        before_txt = len(excluded_text_fps)

        # Detect JSON manifest (`ei-v1.json`) vs JSONL.
        kind = "jsonl"
        if abs_p.endswith(".json"):
            with open(abs_p, "r", encoding="utf-8") as f:
                manifest_obj = json.load(f)
            if isinstance(manifest_obj, dict) and isinstance(manifest_obj.get("prompts"), list):
                kind = str(manifest_obj.get("schema", "prompt_manifest"))
                base_dir = os.path.dirname(abs_p)
                for entry in manifest_obj["prompts"]:
                    req_rel = entry.get("request")
                    if not req_rel:
                        continue
                    req_path = os.path.join(base_dir, req_rel)
                    if not os.path.isfile(req_path):
                        continue
                    with open(req_path, "r", encoding="utf-8") as rf:
                        req_obj = json.load(rf)
                    for txt in _extract_texts_from_obj(req_obj):
                        excluded_text_fps.update(_text_fingerprints(txt))
                    if tok is not None:
                        if isinstance(req_obj.get("text"), str) and req_obj["text"].strip():
                            raw_ids = tok.encode_raw(req_obj["text"])
                            if raw_ids:
                                excluded_tok_hashes.update(_exclusion_token_hashes(raw_ids))
                        if isinstance(req_obj.get("messages"), list) and req_obj["messages"]:
                            tools = req_obj.get("tools")
                            for eff in efforts:
                                chat_ids = tok.encode_messages(req_obj["messages"], effort=eff, tools=tools)
                                if chat_ids:
                                    excluded_tok_hashes.update(_exclusion_token_hashes(chat_ids))
            else:
                kind = "json"
                for txt in _extract_texts_from_obj(manifest_obj):
                    excluded_text_fps.update(_text_fingerprints(txt))
        else:
            with open(abs_p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, list):
                        ids = [int(t) for t in obj]
                        if ids:
                            excluded_tok_hashes.update(_exclusion_token_hashes(ids))
                    elif isinstance(obj, dict):
                        if isinstance(obj.get("sha256"), str):
                            excluded_tok_hashes.add(obj["sha256"])
                        if isinstance(obj.get("source_sha256"), str):
                            excluded_text_fps.add(obj["source_sha256"])
                        if isinstance(obj.get("input_ids"), list) and obj["input_ids"]:
                            ids = [int(t) for t in obj["input_ids"]]
                            excluded_tok_hashes.update(_exclusion_token_hashes(ids))
                        for txt in _extract_texts_from_obj(obj):
                            excluded_text_fps.update(_text_fingerprints(txt))
                    elif isinstance(obj, str):
                        excluded_text_fps.update(_text_fingerprints(obj))

        sources_meta.append(
            {
                "path": abs_p,
                "kind": kind,
                "added_token_hashes": len(excluded_tok_hashes) - before_tok,
                "added_text_fingerprints": len(excluded_text_fps) - before_txt,
            }
        )

    return {
        "token_hashes": excluded_tok_hashes,
        "text_fps": excluded_text_fps,
        "sources": sources_meta,
    }


def _compute_domain_quotas(total_seqs: int, shares: Dict[str, float]) -> Dict[str, int]:
    domains = list(shares.keys())
    raw = {d: shares[d] * total_seqs for d in domains}
    quotas = {d: int(raw[d]) for d in domains}
    rem = total_seqs - sum(quotas.values())
    order = sorted(domains, key=lambda d: -(raw[d] - quotas[d]))
    for i in range(rem):
        quotas[order[i % len(order)]] += 1
    return quotas


def _parse_hermes_tool_item(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    convs = row.get("conversations")
    if not isinstance(convs, list) or len(convs) < 2:
        return None
    role_map = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "tool": "tool"}
    msgs: List[Dict[str, Any]] = []
    tools: List[Dict[str, Any]] = []
    tc_idx = 0
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        frm = str(turn.get("from") or turn.get("role") or "").lower()
        val = str(turn.get("value") or turn.get("content") or "").strip()
        if not val:
            continue
        role = role_map.get(frm)
        if role is None:
            continue
        if role == "system" and "<tools>" in val and "</tools>" in val:
            m = re.search(r"<tools>(.*?)</tools>", val, flags=re.DOTALL)
            if m:
                for ln in m.group(1).strip().splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        parsed = json.loads(ln)
                        if isinstance(parsed, list):
                            tools.extend(t for t in parsed if isinstance(t, dict))
                        elif isinstance(parsed, dict):
                            tools.append(parsed)
                    except Exception:
                        pass
            continue
        if role == "assistant" and "<tool_call>" in val:
            calls = []
            for m in re.finditer(r"<tool_call>(.*?)</tool_call>", val, flags=re.DOTALL):
                try:
                    cobj = json.loads(m.group(1).strip())
                    if isinstance(cobj, dict) and "name" in cobj:
                        tc_idx += 1
                        calls.append(
                            {
                                "id": f"call_{tc_idx}",
                                "type": "function",
                                "function": {
                                    "name": str(cobj["name"]),
                                    "arguments": cobj.get("arguments", {}),
                                },
                            }
                        )
                except Exception:
                    pass
            cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", val, flags=re.DOTALL).strip()
            if calls:
                msgs.append({"role": "assistant", "content": cleaned, "tool_calls": calls})
                continue
        if role == "tool" and "<tool_response>" in val:
            cleaned = re.sub(r"</?tool_response>", "", val).strip()
            msgs.append({"role": "tool", "tool_call_id": f"call_{max(tc_idx, 1)}", "content": cleaned})
            continue
        msgs.append({"role": role, "content": val})

    if len(msgs) < 2:
        return None
    item: Dict[str, Any] = {"domain": "tool_json", "messages": msgs}
    if tools:
        item["tools"] = tools
    return item


def _parse_xlam_tool_item(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    query = str(row.get("query") or "").strip()
    if not query:
        return None
    try:
        raw_tools = json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools")
        raw_ans = json.loads(row["answers"]) if isinstance(row.get("answers"), str) else row.get("answers")
    except Exception:
        return None
    if not isinstance(raw_tools, list) or not isinstance(raw_ans, list) or not raw_ans:
        return None
    tools = [
        {"type": "function", "function": t} if "type" not in t else t
        for t in raw_tools
        if isinstance(t, dict)
    ]
    calls = []
    for idx, ans in enumerate(raw_ans, start=1):
        if isinstance(ans, dict) and "name" in ans:
            calls.append(
                {
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {"name": str(ans["name"]), "arguments": ans.get("arguments", {})},
                }
            )
    if not calls:
        return None
    msgs = [
        {"role": "user", "content": query},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {
            "role": "tool",
            "tool_call_id": calls[0]["id"],
            "content": json.dumps({"status": "ok", "result": calls[0]["function"]["arguments"]}, ensure_ascii=False),
        },
        {
            "role": "assistant",
            "content": f"Completed call to `{calls[0]['function']['name']}` with the requested parameters.",
        },
    ]
    return {"domain": "tool_json", "tools": tools, "messages": msgs}


def _load_public_qad_items(quotas: Dict[str, int], seed: int) -> Dict[str, List[Dict[str, Any]]]:
    """Stream public HF parquet/JSON datasets across all 6 domains (`token=False` ALWAYS!)."""
    from datasets import load_dataset

    rng = random.Random(seed)
    by_domain: Dict[str, List[Dict[str, Any]]] = {d: [] for d in quotas}

    def _want(domain: str) -> int:
        # Over-collect 3x quota so length packing, dedup, and exclusion filtering have plenty of headroom.
        return max(quotas.get(domain, 0) * 3 + 64, 128)

    # 1. `raw_code` (25%, NO chat template wrapper — targets `raw-code` PTQ accuracy!)
    # Uses 100% ungated public datasets (`token=False`):
    #   - 60% raw full GitHub Python source files (`codeparrot/codeparrot-clean`)
    #   - 40% raw multi-language code blocks (Rust/C++/JS/TS/Go/Java/etc.) from `ise-uiuc/Magicoder-Evol-Instruct-110K`
    target_rc = _want("raw_code")
    target_rc_py = int(target_rc * 0.60)
    try:
        ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True, token=False)
        for row in ds:
            code = str(row.get("content") or "").strip()
            if len(code) < 200:
                continue
            by_domain["raw_code"].append({"domain": "raw_code", "raw": True, "text": code})
            if len(by_domain["raw_code"]) >= target_rc_py:
                break
    except Exception as exc:
        print(f"warning: codeparrot-clean raw_code stream failed ({exc})", file=sys.stderr)

    if len(by_domain["raw_code"]) < target_rc:
        try:
            ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train", streaming=True, token=False)
            py_backup: List[Dict[str, Any]] = []
            for row in ds:
                resp = str(row.get("response") or "").strip()
                blocks = re.findall(r"```([a-zA-Z0-9_+#.-]*)\n(.*?)```", resp, flags=re.DOTALL)
                for lang, body in blocks:
                    code = body.strip()
                    if len(code) < 200:
                        continue
                    lang_l = lang.strip().lower()
                    rec = {"domain": "raw_code", "raw": True, "text": code}
                    if lang_l in ("", "python", "py", "python3"):
                        if len(py_backup) < target_rc:
                            py_backup.append(rec)
                    else:
                        by_domain["raw_code"].append(rec)
                        if len(by_domain["raw_code"]) >= target_rc:
                            break
                if len(by_domain["raw_code"]) >= target_rc:
                    break
            if len(by_domain["raw_code"]) < target_rc and py_backup:
                need = target_rc - len(by_domain["raw_code"])
                by_domain["raw_code"].extend(py_backup[:need])
        except Exception as exc:
            print(f"warning: Magicoder-Evol raw_code stream failed ({exc})", file=sys.stderr)

    # 2. `chat_code` (20%)
    target_cc = _want("chat_code")
    for ds_id, split, p_key, r_key in (
        ("ise-uiuc/Magicoder-OSS-Instruct-75K", "train", "problem", "solution"),
        ("nickrosh/Evol-Instruct-Code-80k-v1", "train", "instruction", "output"),
    ):
        if len(by_domain["chat_code"]) >= target_cc:
            break
        try:
            ds = load_dataset(ds_id, split=split, streaming=True, token=False)
            for row in ds:
                p = str(row.get(p_key) or "").strip()
                r = str(row.get(r_key) or "").strip()
                if len(p) < 20 or len(r) < 80:
                    continue
                by_domain["chat_code"].append({"domain": "chat_code", "prompt": p, "response": r})
                if len(by_domain["chat_code"]) >= target_cc:
                    break
        except Exception as exc:
            print(f"warning: {ds_id} stream failed ({exc})", file=sys.stderr)

    # 3. `prose` (20%)
    target_pr = _want("prose")
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, token=False)
        for row in ds:
            msgs = row.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 2:
                by_domain["prose"].append({"domain": "prose", "messages": msgs})
                if len(by_domain["prose"]) >= int(target_pr * 0.7):
                    break
    except Exception as exc:
        print(f"warning: ultrachat_200k stream failed ({exc})", file=sys.stderr)

    if len(by_domain["prose"]) < target_pr:
        try:
            ds = load_dataset(
                "Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True, token=False
            )
            buf: List[str] = []
            buf_chars = 0
            for row in ds:
                t = str(row.get("text") or "").strip()
                if not t or t.startswith("="):
                    continue
                buf.append(t)
                buf_chars += len(t)
                if buf_chars >= 2600:
                    by_domain["prose"].append({"domain": "prose", "text": "\n\n".join(buf)})
                    buf.clear()
                    buf_chars = 0
                    if len(by_domain["prose"]) >= target_pr:
                        break
        except Exception as exc:
            print(f"warning: wikitext prose stream failed ({exc})", file=sys.stderr)

    # 4. `math` (15%)
    target_ma = _want("math")
    for ds_id, cfg_name, split, q_key, a_key in (
        ("meta-math/MetaMathQA", None, "train", "query", "response"),
        ("openai/gsm8k", "main", "train", "question", "answer"),
        ("TIGER-Lab/MathInstruct", None, "train", "instruction", "output"),
    ):
        if len(by_domain["math"]) >= target_ma:
            break
        try:
            if cfg_name is None:
                ds = load_dataset(ds_id, split=split, streaming=True, token=False)
            else:
                ds = load_dataset(ds_id, cfg_name, split=split, streaming=True, token=False)
            for row in ds:
                q = str(row.get(q_key) or "").strip()
                a = str(row.get(a_key) or "").strip()
                if len(q) < 15 or len(a) < 40:
                    continue
                by_domain["math"].append({"domain": "math", "prompt": q, "response": a})
                if len(by_domain["math"]) >= target_ma:
                    break
        except Exception as exc:
            print(f"warning: {ds_id} math stream failed ({exc})", file=sys.stderr)

    # 5. `tool_json` (10%)
    target_tj = _want("tool_json")
    for ds_id, cfg_name, parser_fn in (
        ("NousResearch/hermes-function-calling-v1", "func_calling", _parse_hermes_tool_item),
        ("NousResearch/hermes-function-calling-v1", "glaive_func_calling_v1", _parse_hermes_tool_item),
        ("Salesforce/xlam-function-calling-60k", None, _parse_xlam_tool_item),
    ):
        if len(by_domain["tool_json"]) >= target_tj:
            break
        try:
            if cfg_name is None:
                ds = load_dataset(ds_id, split="train", streaming=True, token=False)
            else:
                ds = load_dataset(ds_id, cfg_name, split="train", streaming=True, token=False)
            for row in ds:
                item = parser_fn(row)
                if item is not None:
                    by_domain["tool_json"].append(item)
                    if len(by_domain["tool_json"]) >= target_tj:
                        break
        except Exception as exc:
            print(f"warning: {ds_id} ({cfg_name}) tool stream failed ({exc})", file=sys.stderr)

    # 6. `multilingual` (10%: 60% Greek + 40% French/German/Spanish)
    target_ml = _want("multilingual")
    lang_specs = [
        ("20231101.el", int(target_ml * 0.65), "Συνόψισε και ανέλυσε το παρακάτω κείμενο στα ελληνικά:"),
        ("20231101.fr", int(target_ml * 0.15), "Résume et analyse le texte suivant en français :"),
        ("20231101.de", int(target_ml * 0.15), "Fasse den folgenden Text auf Deutsch zusammen und analysiere ihn:"),
        ("20231101.es", int(target_ml * 0.15), "Resume y analiza el siguiente texto en español:"),
    ]
    for wiki_cfg, lim, prompt_hdr in lang_specs:
        if len(by_domain["multilingual"]) >= target_ml:
            break
        try:
            ds = load_dataset("wikimedia/wikipedia", wiki_cfg, split="train", streaming=True, token=False)
            got = 0
            for row in ds:
                txt = str(row.get("text") or "").strip()
                title = str(row.get("title") or "").strip()
                if len(txt) < 600:
                    continue
                excerpt = txt[:3200]
                by_domain["multilingual"].append(
                    {
                        "domain": "multilingual",
                        "lang": wiki_cfg.split(".")[-1],
                        "prompt": f"{prompt_hdr}\n\n{title}",
                        "response": excerpt,
                    }
                )
                got += 1
                if got >= lim or len(by_domain["multilingual"]) >= target_ml:
                    break
        except Exception as exc:
            print(f"warning: wikimedia/wikipedia ({wiki_cfg}) stream failed ({exc})", file=sys.stderr)

    for d in by_domain:
        rng.shuffle(by_domain[d])
    return by_domain


def _load_local_qad_items(path: str) -> Dict[str, List[Dict[str, Any]]]:
    by_domain: Dict[str, List[Dict[str, Any]]] = {d: [] for d in QAD_DOMAIN_SHARES}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                by_domain["prose"].append({"domain": "prose", "text": obj})
            elif isinstance(obj, dict):
                dom = str(obj.get("domain", "prose"))
                if dom not in by_domain:
                    by_domain[dom] = []
                obj.setdefault("domain", dom)
                if dom == "raw_code":
                    obj.setdefault("raw", True)
                by_domain[dom].append(obj)
    return by_domain


def build_qad_dataset(
    items_by_domain: Dict[str, List[Dict[str, Any]]],
    tok: _QADTokenizerWrapper,
    out_path: str,
    num_seqs: int = 2048,
    seq_len: int = 1024,
    min_tokens: int = 512,
    seed: int = 20261126,
    efforts: Sequence[float] = DEFAULT_EFFORTS,
    exclude_index: Optional[Dict[str, Any]] = None,
    domain_shares: Optional[Dict[str, float]] = None,
    manifest_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble balanced 6-domain `qad_train_*.jsonl`, enforce strict SHA-256 disjointness, and write manifest."""
    shares = QAD_DOMAIN_SHARES if domain_shares is None else domain_shares
    quotas = _compute_domain_quotas(num_seqs, shares)
    rng = random.Random(seed)

    excl_tok: Set[str] = set(exclude_index["token_hashes"]) if exclude_index else set()
    excl_txt: Set[str] = set(exclude_index["text_fps"]) if exclude_index else set()

    seen_src_fps: Set[str] = set()
    seen_tok_hashes: Set[str] = set()
    skipped_excluded = 0
    records: List[Dict[str, Any]] = []

    def _item_excluded(item: Dict[str, Any]) -> bool:
        for txt in _extract_texts_from_obj(item):
            for fp in _text_fingerprints(txt):
                if fp in excl_txt:
                    return True
        raw_fp = _norm_hash(json.dumps(item, sort_keys=True, ensure_ascii=False))
        return raw_fp in excl_txt

    def _ids_excluded(ids: Sequence[int]) -> bool:
        for h in _prefix_token_hashes(ids):
            if h in excl_tok:
                return True
        return False

    for dom, quota in quotas.items():
        if quota <= 0:
            continue
        pool = list(items_by_domain.get(dom, []))
        rng.shuffle(pool)
        dom_recs: List[Dict[str, Any]] = []
        idx = 0
        n_pool = len(pool)

        while len(dom_recs) < quota and idx < n_pool:
            item = pool[idx]
            idx += 1
            if _item_excluded(item):
                skipped_excluded += 1
                continue
            src_fp = _norm_hash(json.dumps(item, sort_keys=True, ensure_ascii=False))
            if src_fp in seen_src_fps:
                continue

            is_raw = bool(item.get("raw", False)) or (dom == "raw_code")
            if is_raw:
                # Raw code: NO chat template wrapper; pack multiple files if shorter than min_tokens.
                parts = [str(item.get("text") or item.get("code") or item.get("response") or "")]
                used_fps = [src_fp]
                ids = tok.encode_raw(parts[0])
                while len(ids) < min_tokens and idx < n_pool:
                    nxt = pool[idx]
                    idx += 1
                    if _item_excluded(nxt):
                        skipped_excluded += 1
                        continue
                    nfp = _norm_hash(json.dumps(nxt, sort_keys=True, ensure_ascii=False))
                    if nfp in seen_src_fps or nfp in used_fps:
                        continue
                    nxt_txt = str(nxt.get("text") or nxt.get("code") or nxt.get("response") or "")
                    if not nxt_txt.strip():
                        continue
                    parts.append(nxt_txt)
                    used_fps.append(nfp)
                    ids = tok.encode_raw("\n\n".join(parts))
                effort_val: Optional[float] = None
            else:
                effort_val = float(efforts[(len(records) + len(dom_recs)) % len(efforts)])
                msgs = list(item["messages"]) if isinstance(item.get("messages"), list) else _make_messages(item)
                tools = item.get("tools")
                used_fps = [src_fp]
                ids = tok.encode_messages(msgs, effort=effort_val, tools=tools)
                # Pack additional same-domain turns if a single sample is shorter than min_tokens
                # (only when tools are absent so tool schemas stay consistent).
                while len(ids) < min_tokens and not tools and idx < n_pool:
                    nxt = pool[idx]
                    idx += 1
                    if nxt.get("tools") or _item_excluded(nxt):
                        if _item_excluded(nxt):
                            skipped_excluded += 1
                        continue
                    nfp = _norm_hash(json.dumps(nxt, sort_keys=True, ensure_ascii=False))
                    if nfp in seen_src_fps or nfp in used_fps:
                        continue
                    nxt_msgs = (
                        list(nxt["messages"]) if isinstance(nxt.get("messages"), list) else _make_messages(nxt)
                    )
                    # Strip leading system message when appending extra turns.
                    nxt_msgs = [m for m in nxt_msgs if m.get("role") != "system"]
                    if not nxt_msgs:
                        continue
                    msgs.extend(nxt_msgs)
                    used_fps.append(nfp)
                    ids = tok.encode_messages(msgs, effort=effort_val, tools=None)

            if len(ids) < min_tokens:
                continue
            ids = [int(t) for t in ids[:seq_len]]
            if _ids_excluded(ids):
                skipped_excluded += 1
                continue
            tok_fp = _tokens_hash(ids)
            if tok_fp in seen_tok_hashes:
                continue

            seen_src_fps.update(used_fps)
            seen_tok_hashes.add(tok_fp)
            dom_recs.append(
                {
                    "input_ids": ids,
                    "domain": dom,
                    "effort": effort_val,
                    "raw": is_raw,
                    "sha256": tok_fp,
                }
            )

        if len(dom_recs) < quota:
            raise ValueError(
                f"domain '{dom}' yielded only {len(dom_recs)} unique sequences >= {min_tokens} tokens "
                f"(needed quota={quota}; excluded_skipped={skipped_excluded})"
            )
        records.extend(dom_recs)

    rng.shuffle(records)

    # Hard final disjointness assertion across full hashes and prefix hashes!
    all_out_hashes: Set[str] = set()
    for r in records:
        all_out_hashes.update(_prefix_token_hashes(r["input_ids"]))
    if excl_tok and not all_out_hashes.isdisjoint(excl_tok):
        raise AssertionError("QAD dataset overlaps with excluded token hashes!")

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    lens = [len(r["input_ids"]) for r in records]
    total_tokens = int(sum(lens))
    dom_counts = Counter(r["domain"] for r in records)
    dom_tokens: Dict[str, int] = Counter()
    special_id_set = set(INKLING_SPECIAL_TOKENS.values())
    special_counts: Dict[str, int] = {name: 0 for name in INKLING_SPECIAL_TOKENS}
    id_to_sp = {tid: name for name, tid in INKLING_SPECIAL_TOKENS.items()}
    for r in records:
        dom_tokens[r["domain"]] += len(r["input_ids"])
        for tid in r["input_ids"]:
            if tid in special_id_set:
                special_counts[id_to_sp[tid]] += 1

    effort_counts = Counter(
        "none_raw" if r["effort"] is None else f"{float(r['effort']):.2f}" for r in records
    )

    manifest = {
        "seed": seed,
        "num_seqs": len(records),
        "total_tokens": total_tokens,
        "seq_len": seq_len,
        "min_tokens": min_tokens,
        "min_len": int(min(lens)) if lens else 0,
        "max_len": int(max(lens)) if lens else 0,
        "mean_len": float(total_tokens / max(len(records), 1)),
        "out_path": os.path.abspath(out_path),
        "disjoint_verified": True,
        "skipped_excluded_count": skipped_excluded,
        "excluded_sources": exclude_index["sources"] if exclude_index else [],
        "domains": {
            d: {
                "seqs": int(dom_counts[d]),
                "share_pct": round(100.0 * dom_counts[d] / max(len(records), 1), 2),
                "tokens": int(dom_tokens[d]),
            }
            for d in sorted(dom_counts)
        },
        "efforts": dict(sorted(effort_counts.items())),
        "special_token_counts": special_counts,
    }
    if manifest_out is None:
        manifest_out = os.path.join(os.path.dirname(os.path.abspath(out_path)), "qad_dataset_manifest.json")
    mparent = os.path.dirname(os.path.abspath(manifest_out))
    if mparent:
        os.makedirs(mparent, exist_ok=True)
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.hrnax.prep_qad_data",
        description="Build 6-domain QAD training dataset (`qad_train_2048.jsonl`) with strict SHA-256 disjointness.",
    )
    p.add_argument("--model-dir", default=None, help="Local native Inkling 2 Mini checkpoint directory")
    p.add_argument("--jsonl-input", default=None, help="Optional local JSONL source instead of public HF streams")
    p.add_argument("--out", default="qad_train_2048.jsonl", help="Output path for QAD training JSONL")
    p.add_argument("--manifest-out", default=None, help="Optional output path for `qad_dataset_manifest.json`")
    p.add_argument(
        "--exclude-jsonl",
        action="append",
        default=[],
        help="Path(s) to exclude via SHA-256 (repeatable or comma-separated; supports sealed_256.jsonl, calib_512.jsonl, fixtures/prompts/ei-v1.json)",
    )
    p.add_argument("--num-seqs", type=int, default=2048, help="Number of QAD training sequences")
    p.add_argument("--seq-len", type=int, default=1024, help="Maximum tokens per sequence")
    p.add_argument("--min-tokens", type=int, default=512, help="Minimum tokens per sequence (short items are packed)")
    p.add_argument("--effort-levels", default="0.0,0.25,0.5,0.75,0.99", help="Comma-separated thinking effort levels")
    p.add_argument("--seed", type=int, default=20261126, help="Deterministic shuffle seed")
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
        inner_tok = _InklingTokenizerAdapter(args.model_dir)
    elif args.allow_fallback_tokenizer:
        inner_tok = _FallbackByteTokenizer(vocab_size=args.fallback_vocab_size)
    else:
        raise ValueError("pass --model-dir <Inkling-2-Mini dir> (or --allow-fallback-tokenizer for offline tests)")
    tok = _QADTokenizerWrapper(inner_tok)

    exclude_index = (
        load_exclusion_index(args.exclude_jsonl, tok=tok, efforts=efforts)
        if args.exclude_jsonl
        else None
    )

    if args.jsonl_input:
        items_by_domain = _load_local_qad_items(args.jsonl_input)
    else:
        quotas = _compute_domain_quotas(args.num_seqs, QAD_DOMAIN_SHARES)
        items_by_domain = _load_public_qad_items(quotas, seed=args.seed)

    manifest = build_qad_dataset(
        items_by_domain=items_by_domain,
        tok=tok,
        out_path=args.out,
        num_seqs=args.num_seqs,
        seq_len=args.seq_len,
        min_tokens=args.min_tokens,
        seed=args.seed,
        efforts=efforts,
        exclude_index=exclude_index,
        manifest_out=args.manifest_out,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
