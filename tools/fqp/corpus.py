#!/usr/bin/env python3
"""Model-independent `fqp-corpus-v1` builder for Ferro Quantization Protocol (`FQP v1.0.0`).

Builds strictly disjoint, zero-EOS, 5-domain-balanced (`20% x 5`: code, math, tool, chat, prose)
corpora (`calib_1024`, `val_64`, `sealed_256`, stratified `sealed_128`, plus optional long-context
slices) with exact per-token `score_mask` marking assistant turns and natural continuations.

Key invariants:
  - Official `chat_template` hard-lock (zero manual string rendering fallback).
  - Structured Glaive v2 & xLAM tool parsing with rejection of nested `SYSTEM:` / raw transcripts.
  - Zero-EOS single-document / coherent-conversation windows.
  - 3-way pairwise disjointness on source SHA-256, sequence SHA-256, prefixes, and 24-tok shingles.
  - Public Hugging Face datasets ALWAYS loaded with `token=False`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import FQP_CORPUS_SPEC, FQP_DOMAINS, FQP_PROTOCOL_NAME, FQP_VERSION

_PREFIX_HASH_LENS: Tuple[int, ...] = (32, 64, 128, 256, 512)
_SHINGLE_TOK_LEN = 24
_CAND_SHINGLE_OFFS: Tuple[int, ...] = (0, 12, 24)
_EXCL_SHINGLE_MAX_OFF = 48

_NESTED_SYSTEM_RE = re.compile(
    r"(?im)^\s*SYSTEM\s*:\s*(?:You are\b|.*(?:helpful assistant|access to the following functions))"
)
_RAW_TRANSCRIPT_RE = re.compile(r"(?ms)\bUSER\s*:.*\bASSISTANT\s*:")
_GLAIVE_TURN_RE = re.compile(r"(?m)^(USER|ASSISTANT|FUNCTION RESPONSE)\s*:")
_GLAIVE_FUNC_CALL_RE = re.compile(r"<functioncall>\s*(\{.*)", re.DOTALL)


# ---------------------------------------------------------------------------
# Basic Hashing & Atomic File Helpers
# ---------------------------------------------------------------------------


def _norm_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _norm_hash(text: str) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()


def _tokens_hash(ids: Sequence[int]) -> str:
    raw = ",".join(str(int(t)) for t in ids).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _lcp_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and int(a[i]) == int(b[i]):
        i += 1
    return i


def _shingle_hashes(
    ids: Sequence[int],
    mask: Optional[Sequence[bool]] = None,
    dense: bool = False,
) -> Set[str]:
    """Hash full sequence + scored-content prefixes/shingles (never identical system headers)."""
    out: Set[str] = {_tokens_hash(ids)}
    scored = [int(t) for t, m in zip(ids, mask) if m] if mask is not None else [int(t) for t in ids]
    n = len(scored)
    for plen in (32, 64, 128, 256):
        if n >= plen:
            out.add(f"p{plen}:" + _tokens_hash(scored[:plen]))
    if dense:
        max_off = min(_EXCL_SHINGLE_MAX_OFF, n - _SHINGLE_TOK_LEN)
        for off in range(0, max_off + 1):
            out.add("s:" + _tokens_hash(scored[off : off + _SHINGLE_TOK_LEN]))
    else:
        for off in _CAND_SHINGLE_OFFS:
            if off + _SHINGLE_TOK_LEN <= n:
                out.add("s:" + _tokens_hash(scored[off : off + _SHINGLE_TOK_LEN]))
    return out


# ---------------------------------------------------------------------------
# TokenizerSpec & Official Template Hard-Lock
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenizerSpec:
    """Declarative tokenizer & chat-template contract for a model family."""

    family: str
    eos_token_ids: Tuple[int, ...] = ()
    forbidden_literal_markers: Tuple[str, ...] = ("<|endoftext|>",)
    effort_arg_name: Optional[str] = None
    efforts: Tuple[Any, ...] = (None,)
    extra_template_kwargs: Dict[str, Any] = field(default_factory=dict)
    trust_remote_code: bool = False

    @classmethod
    def for_family(cls, family: str) -> "TokenizerSpec":
        fam = family.strip().lower()
        if fam == "qwen4":
            return cls(
                family="qwen4",
                eos_token_ids=(248_044,),
                forbidden_literal_markers=("<|endoftext|>", "<|im_start|>", "<|im_end|>"),
                effort_arg_name="reasoning_effort",
                efforts=("off", "low", "high", "xhigh"),
                extra_template_kwargs={"preserve_thinking": True},
                trust_remote_code=True,
            )
        if fam == "inkling2":
            return cls(
                family="inkling2",
                eos_token_ids=(2,),
                forbidden_literal_markers=(
                    "<|endoftext|>",
                    "<|message_system|>",
                    "<|message_user|>",
                    "<|message_model|>",
                    "<|message_tool|>",
                    "<|end_message|>",
                ),
                effort_arg_name="thinking_effort",
                efforts=(0.0, 0.25, 0.5, 0.75, 0.99),
                extra_template_kwargs={},
                trust_remote_code=False,
            )
        if fam == "generic":
            return cls(
                family="generic",
                eos_token_ids=(),
                forbidden_literal_markers=("<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"),
                effort_arg_name=None,
                efforts=(None,),
                extra_template_kwargs={},
                trust_remote_code=False,
            )
        raise ValueError(f"Unsupported model family {family!r}; expected 'qwen4', 'inkling2', or 'generic'")


class OfficialTokenizerAdapter:
    """Loads an official HF tokenizer or `tokenizer.json` + `chat_template.jinja` with ZERO manual fallback."""

    def __init__(self, model_dir: str, spec: TokenizerSpec) -> None:
        self.model_dir = os.path.abspath(model_dir)
        self.spec = spec
        self.template_engine = ""
        self._hf_tok: Any = None
        self._compat_tok: Any = None
        self._jinja_template: Optional[str] = None
        self._discovered_eos_ids: Set[int] = set(int(x) for x in spec.eos_token_ids)

        probe_msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
        ]
        probe_kwargs = self._build_template_kwargs(
            effort=spec.efforts[0] if spec.efforts else None,
            tools=[],
            add_generation_prompt=False,
        )

        # 1. Preferred: transformers AutoTokenizer with official chat_template.
        try:
            from transformers import AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(
                self.model_dir,
                trust_remote_code=spec.trust_remote_code,
                local_files_only=True,
            )
            if not getattr(hf_tok, "chat_template", None):
                for tpl_path in (
                    os.path.join(self.model_dir, "chat_template.jinja"),
                    os.path.join(self.model_dir, "tokenizer-compat", "chat_template.jinja"),
                ):
                    if os.path.isfile(tpl_path):
                        hf_tok.chat_template = Path(tpl_path).read_text(encoding="utf-8")
                        break
            if not getattr(hf_tok, "chat_template", None):
                raise RuntimeError("AutoTokenizer loaded without an official chat_template")

            probe_res = hf_tok.apply_chat_template(
                probe_msgs,
                tokenize=True,
                return_dict=True,
                **probe_kwargs,
            )
            probe_ids = set(self._extract_ids(probe_res))
            for eid in self._discovered_eos_ids:
                if eid in probe_ids:
                    raise RuntimeError(
                        f"Configured EOS token id {eid} appears in rendered chat-template probe for {self.model_dir}"
                    )
            self._hf_tok = hf_tok
            self.template_engine = "native_hf"
            if not spec.eos_token_ids and getattr(hf_tok, "eos_token_id", None) is not None:
                cand_eos = int(hf_tok.eos_token_id)
                if cand_eos not in probe_ids:
                    self._discovered_eos_ids.add(cand_eos)
            return
        except Exception as exc:
            self._hf_tok = None
            hf_err = str(exc)

        # 2. Secondary official path: `tokenizers.Tokenizer` + official `chat_template.jinja`.
        compat_tok = None
        tok_candidates = (
            os.path.join(self.model_dir, "tokenizer.json"),
            os.path.join(self.model_dir, "tokenizer-compat", "tokenizer.json"),
        )
        for tok_json in tok_candidates:
            if os.path.isfile(tok_json):
                try:
                    from tokenizers import Tokenizer

                    compat_tok = Tokenizer.from_file(tok_json)
                    break
                except Exception:
                    compat_tok = None

        if compat_tok is not None:
            for tpl_path in (
                os.path.join(self.model_dir, "chat_template.jinja"),
                os.path.join(self.model_dir, "tokenizer-compat", "chat_template.jinja"),
            ):
                if os.path.isfile(tpl_path):
                    tpl_txt = Path(tpl_path).read_text(encoding="utf-8")
                    try:
                        rendered = self._render_official_jinja(
                            tpl_txt,
                            probe_msgs,
                            tools=[],
                            effort=spec.efforts[0] if spec.efforts else None,
                            add_generation_prompt=False,
                        )
                        probe_ids = set(int(t) for t in compat_tok.encode(rendered).ids)
                        for eid in self._discovered_eos_ids:
                            if eid in probe_ids:
                                raise RuntimeError(
                                    f"Configured EOS token id {eid} appears in rendered chat-template probe for {self.model_dir}"
                                )
                        self._compat_tok = compat_tok
                        self._jinja_template = tpl_txt
                        self.template_engine = "official_jinja"
                        if not spec.eos_token_ids:
                            for eos_str in ("<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>"):
                                tid = compat_tok.token_to_id(eos_str)
                                if tid is not None and int(tid) not in probe_ids:
                                    self._discovered_eos_ids.add(int(tid))
                        return
                    except Exception:
                        pass

        raise RuntimeError(
            f"Official chat_template + tokenizer required in {self.model_dir}; "
            f"refusing manual template fallback (AutoTokenizer error: {hf_err})"
        )

    @property
    def eos_token_ids(self) -> Tuple[int, ...]:
        return tuple(sorted(self._discovered_eos_ids))

    def _build_template_kwargs(
        self,
        *,
        effort: Any,
        tools: Optional[List[Dict[str, Any]]],
        add_generation_prompt: bool,
    ) -> Dict[str, Any]:
        kw: Dict[str, Any] = {
            "add_generation_prompt": bool(add_generation_prompt),
        }
        if tools:
            kw["tools"] = tools
        kw.update(self.spec.extra_template_kwargs)
        if self.spec.effort_arg_name and effort is not None:
            kw[self.spec.effort_arg_name] = effort
        return kw

    @staticmethod
    def _extract_ids(res: Any) -> List[int]:
        if isinstance(res, dict) or hasattr(res, "__getitem__") and not isinstance(res, (list, tuple)):
            ids = res["input_ids"]
        else:
            ids = res
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(t) for t in ids]

    def _render_official_jinja(
        self,
        template_str: str,
        messages: Sequence[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]],
        effort: Any,
        add_generation_prompt: bool,
    ) -> str:
        kw = self._build_template_kwargs(
            effort=effort,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        )
        try:
            from transformers.utils.chat_template_utils import render_jinja_template

            rendered_list, _ = render_jinja_template(
                conversations=[list(messages)],
                chat_template=template_str,
                **kw,
            )
            return str(rendered_list[0])
        except ImportError:
            import jinja2

            env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
            env.filters["tojson"] = lambda v, **jkw: json.dumps(v, ensure_ascii=False)
            tmpl = env.from_string(template_str)
            return str(tmpl.render(messages=list(messages), bos_token="", eos_token="", **kw))

    def encode_raw(self, text: str) -> List[int]:
        if self._hf_tok is not None:
            return [int(t) for t in self._hf_tok.encode(text, add_special_tokens=False)]
        assert self._compat_tok is not None
        return [int(t) for t in self._compat_tok.encode(text).ids]

    def encode_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: Any = None,
        add_generation_prompt: bool = False,
    ) -> List[int]:
        if self._hf_tok is not None and self.template_engine == "native_hf":
            kw = self._build_template_kwargs(
                effort=effort,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
            )
            res = self._hf_tok.apply_chat_template(
                list(messages),
                tokenize=True,
                return_dict=True,
                **kw,
            )
            return self._extract_ids(res)
        assert self._compat_tok is not None and self._jinja_template is not None
        rendered = self._render_official_jinja(
            self._jinja_template,
            messages,
            tools=tools,
            effort=effort,
            add_generation_prompt=add_generation_prompt,
        )
        return [int(t) for t in self._compat_tok.encode(rendered).ids]

    def encode_messages_with_mask(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: Any = None,
    ) -> Tuple[List[int], List[bool]]:
        return compute_assistant_score_mask(
            messages,
            lambda msgs, add_gen: self.encode_messages(
                msgs, tools=tools, effort=effort, add_generation_prompt=add_gen
            ),
        )


class OfflineTestTokenizer:
    """Deterministic stdlib-only tokenizer strictly for offline unit tests (never for real cooks)."""

    def __init__(self, vocab_size: int = 512, eos_token_id: int = 2) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_ids: Tuple[int, ...] = (int(eos_token_id),)
        self.template_engine = "offline_test"

    def _hash_tok(self, tok: str) -> int:
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
        tid = 3 + (h % max(self.vocab_size - 4, 1))
        if tid in self.eos_token_ids:
            tid = 3 + ((tid + 1) % max(self.vocab_size - 4, 1))
        return tid

    def encode_raw(self, text: str) -> List[int]:
        out: List[int] = []
        for tok in text.split():
            if tok == "<|endoftext|>":
                out.append(self.eos_token_ids[0])
            else:
                out.append(self._hash_tok(tok))
        return out

    def encode_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: Any = None,
        add_generation_prompt: bool = False,
    ) -> List[int]:
        parts: List[str] = [f"<|im_start|>system eff={effort}<|im_end|>"]
        if tools:
            parts.append(f"<tools>{json.dumps(tools, sort_keys=True)}</tools>")
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            rc = (
                str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
                if role == "assistant"
                else ""
            )
            rc_str = f"<think> {rc} </think> " if rc else ""
            tc = m.get("tool_calls")
            tc_str = f" <tool_calls>{json.dumps(tc, sort_keys=True)}</tool_calls>" if tc else ""
            parts.append(f"<|im_start|>{role} {rc_str}{content}{tc_str} <|im_end|>")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant")
        return self.encode_raw(" ".join(parts))

    def encode_messages_with_mask(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: Any = None,
    ) -> Tuple[List[int], List[bool]]:
        return compute_assistant_score_mask(
            messages,
            lambda msgs, add_gen: self.encode_messages(
                msgs, tools=tools, effort=effort, add_generation_prompt=add_gen
            ),
        )


def compute_assistant_score_mask(
    messages: Sequence[Dict[str, Any]],
    render_prefix_fn: Callable[[Sequence[Dict[str, Any]], bool], List[int]],
) -> Tuple[List[int], List[bool]]:
    """Mark exact assistant-turn token spans `True` via prefix-diff LCP against full rendering."""
    full_ids = [int(t) for t in render_prefix_fn(messages, False)]
    mask = [False] * len(full_ids)
    for idx, msg in enumerate(messages):
        if str(msg.get("role", "")) != "assistant":
            continue
        p_start = [int(t) for t in render_prefix_fn(messages[:idx], True)]
        p_end = [int(t) for t in render_prefix_fn(messages[: idx + 1], False)]
        s = _lcp_len(full_ids, p_start)
        e = _lcp_len(full_ids, p_end)
        for pos in range(s, min(e, len(full_ids))):
            mask[pos] = True
    return full_ids, mask


# ---------------------------------------------------------------------------
# Anti-Corruption Sanitizer & Structured Tool Parsers
# ---------------------------------------------------------------------------


def sanitize_content(text: str, forbidden_markers: Sequence[str]) -> str:
    cleaned = text.replace("\x00", "")
    for marker in forbidden_markers:
        if marker:
            cleaned = cleaned.replace(marker, "")
    return cleaned


def _extract_json_objects(text: str) -> List[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    objs: List[Dict[str, Any]] = []
    pos = 0
    n = len(text)
    while pos < n:
        brace = text.find("{", pos)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            pos = end
        except json.JSONDecodeError:
            pos = brace + 1
    return objs


def _to_openai_tool(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if obj.get("type") == "function" and isinstance(obj.get("function"), dict):
        fn = obj["function"]
        if isinstance(fn.get("name"), str) and fn["name"].strip():
            return {"type": "function", "function": fn}
    if isinstance(obj.get("name"), str) and obj["name"].strip() and "parameters" in obj:
        return {
            "type": "function",
            "function": {
                "name": obj["name"].strip(),
                "description": str(obj.get("description") or ""),
                "parameters": obj["parameters"],
            },
        }
    return None


def _parse_arguments_dict(raw_args: Any) -> Optional[Dict[str, Any]]:
    """Normalize tool_call `arguments` into a dict (required by Qwen4/HF chat_template.jinja)."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        try:
            parsed_lit = ast.literal_eval(s)
            if isinstance(parsed_lit, dict):
                return parsed_lit
        except Exception:
            pass
    return None


def parse_glaive_v2_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse `glaiveai/glaive-function-calling-v2` into structured tools + turns; reject malformed rows."""
    sys_raw = str(row.get("system") or "")
    chat_raw = str(row.get("chat") or "")
    if not sys_raw or not chat_raw:
        return None

    tools: List[Dict[str, Any]] = []
    for obj in _extract_json_objects(sys_raw):
        tool = _to_openai_tool(obj)
        if tool is not None:
            tools.append(tool)
    if not tools:
        return None

    matches = list(_GLAIVE_TURN_RE.finditer(chat_raw))
    if not matches:
        return None

    messages: List[Dict[str, Any]] = []
    for i, m in enumerate(matches):
        role_tag = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(chat_raw)
        body = chat_raw[start:end].replace("<|endoftext|>", "").strip()
        if not body:
            continue

        if role_tag == "USER":
            if _NESTED_SYSTEM_RE.search(body):
                return None
            messages.append({"role": "user", "content": body})
        elif role_tag == "FUNCTION RESPONSE":
            messages.append({"role": "tool", "content": body})
        elif role_tag == "ASSISTANT":
            fc_match = _GLAIVE_FUNC_CALL_RE.search(body)
            if fc_match:
                pre_text = body[: fc_match.start()].strip()
                call_objs = _extract_json_objects(fc_match.group(1))
                if not call_objs or not isinstance(call_objs[0].get("name"), str):
                    return None
                call = call_objs[0]
                args_dict = _parse_arguments_dict(call.get("arguments", {}))
                if args_dict is None:
                    return None
                messages.append(
                    {
                        "role": "assistant",
                        "content": pre_text,
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": str(call["name"]), "arguments": args_dict},
                            }
                        ],
                    }
                )
            else:
                messages.append({"role": "assistant", "content": body})

    has_user = any(m["role"] == "user" for m in messages)
    has_asst = any(m["role"] == "assistant" for m in messages)
    if not (has_user and has_asst):
        return None
    for m in messages:
        c = str(m.get("content") or "")
        if _NESTED_SYSTEM_RE.search(c) or _RAW_TRANSCRIPT_RE.search(c):
            return None
    return {"domain": "tool", "messages": messages, "tools": tools[:4]}


def parse_hermes_tool_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse `NousResearch/hermes-function-calling-v1` row into canonical OpenAI tool-call schema."""
    raw_tools = row.get("tools")
    convs = row.get("conversations")
    if not raw_tools or not isinstance(convs, list):
        return None
    try:
        tools_parsed = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
    except Exception:
        return None
    if not isinstance(tools_parsed, list):
        return None
    tools = [t for t in (_to_openai_tool(x) for x in tools_parsed if isinstance(x, dict)) if t is not None]
    if not tools:
        return None

    tc_re = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
    tr_re = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)

    msgs: List[Dict[str, Any]] = []
    has_tool_call = False
    for turn in convs:
        if not isinstance(turn, dict):
            return None
        role_raw = str(turn.get("from", "")).strip().lower()
        val = str(turn.get("value") or "")
        if role_raw == "system":
            # Official chat_template.jinja renders <tools> cleanly; skip system turn to avoid double-SYSTEM.
            continue
        if role_raw in ("human", "user"):
            msgs.append({"role": "user", "content": val.strip()})
        elif role_raw == "tool":
            m_tr = tr_re.search(val)
            cleaned = m_tr.group(1).strip() if m_tr else val.strip()
            msgs.append({"role": "tool", "content": cleaned})
        elif role_raw in ("gpt", "assistant"):
            calls_raw = tc_re.findall(val)
            text_rem = tc_re.sub("", val).strip()
            if calls_raw:
                tcs: List[Dict[str, Any]] = []
                for c_txt in calls_raw:
                    try:
                        c_obj = json.loads(c_txt.strip())
                    except Exception:
                        return None
                    if not isinstance(c_obj, dict):
                        return None
                    name = c_obj.get("name")
                    if not isinstance(name, str) or not name.strip():
                        return None
                    args_dict = _parse_arguments_dict(c_obj.get("arguments", {}))
                    if args_dict is None:
                        return None
                    tcs.append(
                        {
                            "type": "function",
                            "function": {"name": name.strip(), "arguments": args_dict},
                        }
                    )
                has_tool_call = True
                msgs.append({"role": "assistant", "content": text_rem, "tool_calls": tcs})
            else:
                if not text_rem:
                    return None
                msgs.append({"role": "assistant", "content": text_rem})
        else:
            return None

    if not has_tool_call or not any(m["role"] == "user" for m in msgs):
        return None
    return {"domain": "tool", "raw_continuation": False, "tools": tools, "messages": msgs}


def parse_xlam_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse `Salesforce/xlam-function-calling-60k` into structured OpenAI tool-call turns."""
    query = str(row.get("query") or "").strip()
    if not query or _NESTED_SYSTEM_RE.search(query):
        return None
    try:
        raw_tools = json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools")
        raw_answers = json.loads(row["answers"]) if isinstance(row.get("answers"), str) else row.get("answers")
    except Exception:
        return None
    if not isinstance(raw_tools, list) or not isinstance(raw_answers, list) or not raw_tools or not raw_answers:
        return None

    tools: List[Dict[str, Any]] = []
    for t in raw_tools[:4]:
        if isinstance(t, dict):
            norm = _to_openai_tool(t)
            if norm is not None:
                tools.append(norm)
    if not tools:
        return None

    tool_calls: List[Dict[str, Any]] = []
    for a in raw_answers:
        if not isinstance(a, dict) or not isinstance(a.get("name"), str) or not a["name"].strip():
            return None
        args_dict = _parse_arguments_dict(a.get("arguments", {}))
        if args_dict is None:
            return None
        tool_calls.append(
            {
                "type": "function",
                "function": {"name": a["name"].strip(), "arguments": args_dict},
            }
        )

    return {
        "domain": "tool",
        "messages": [
            {"role": "user", "content": query},
            {"role": "assistant", "content": "", "tool_calls": tool_calls},
        ],
        "tools": tools,
    }


def validate_and_normalize_item(
    item: Dict[str, Any],
    forbidden_markers: Sequence[str],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate and normalize one raw item; returns `(normalized_item, reject_reason)`."""
    domain = str(item.get("domain", "")).strip().lower()
    if domain not in FQP_DOMAINS:
        return None, "invalid_domain"

    if bool(item.get("raw_continuation", False)):
        text = sanitize_content(str(item.get("text") or ""), forbidden_markers)
        if len(text.strip()) < 160:
            return None, "raw_too_short"
        if _NESTED_SYSTEM_RE.search(text) or _RAW_TRANSCRIPT_RE.search(text):
            return None, "nested_system_or_transcript"
        out: Dict[str, Any] = {"domain": domain, "raw_continuation": True, "text": text}
        if item.get("on_policy"):
            out["on_policy"] = True
        if item.get("split"):
            out["split"] = str(item["split"])
        return out, None

    tools = item.get("tools")
    msgs_raw = item.get("messages")
    msgs: List[Dict[str, Any]] = []

    if isinstance(msgs_raw, list) and msgs_raw:
        for m in msgs_raw:
            if not isinstance(m, dict) or "role" not in m:
                return None, "malformed_message"
            role = str(m["role"]).strip().lower()
            content = sanitize_content(str(m.get("content") or ""), forbidden_markers)
            if role in ("user", "assistant") and (
                _NESTED_SYSTEM_RE.search(content) or _RAW_TRANSCRIPT_RE.search(content)
            ):
                return None, "nested_system_or_transcript"
            entry: Dict[str, Any] = {"role": role, "content": content}
            if role == "assistant":
                raw_rc = m.get("reasoning_content") if m.get("reasoning_content") is not None else m.get("reasoning")
                if raw_rc is not None:
                    rc = sanitize_content(str(raw_rc), forbidden_markers).strip()
                    if _NESTED_SYSTEM_RE.search(rc) or _RAW_TRANSCRIPT_RE.search(rc):
                        return None, "nested_system_or_transcript"
                    if rc:
                        entry["reasoning_content"] = rc
            if m.get("tool_calls"):
                norm_tcs: List[Dict[str, Any]] = []
                for tc in m["tool_calls"]:
                    if not isinstance(tc, dict):
                        return None, "malformed_tool_call"
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    name = fn.get("name")
                    if not isinstance(name, str) or not name.strip():
                        return None, "malformed_tool_call"
                    args_dict = _parse_arguments_dict(fn.get("arguments", {}))
                    if args_dict is None:
                        return None, "tool_call_arguments_not_dict"
                    norm_tcs.append(
                        {
                            "type": "function",
                            "function": {"name": name.strip(), "arguments": args_dict},
                        }
                    )
                entry["tool_calls"] = norm_tcs
            msgs.append(entry)
    else:
        prompt = sanitize_content(str(item.get("prompt") or item.get("question") or ""), forbidden_markers)
        response = sanitize_content(
            str(item.get("response") or item.get("answer") or item.get("code") or ""),
            forbidden_markers,
        )
        if not prompt.strip() or not response.strip():
            return None, "missing_prompt_or_response"
        if _NESTED_SYSTEM_RE.search(prompt) or _RAW_TRANSCRIPT_RE.search(prompt):
            return None, "nested_system_or_transcript"
        if _NESTED_SYSTEM_RE.search(response) or _RAW_TRANSCRIPT_RE.search(response):
            return None, "nested_system_or_transcript"
        msgs = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]

    has_user = any(m["role"] == "user" for m in msgs)
    has_asst = any(
        m["role"] == "assistant"
        and (
            bool(str(m.get("content") or "").strip())
            or bool(str(m.get("reasoning_content") or "").strip())
            or bool(m.get("tool_calls"))
        )
        for m in msgs
    )
    if not (has_user and has_asst):
        return None, "missing_user_or_assistant"

    if domain == "tool":
        if not isinstance(tools, list) or not tools:
            return None, "tool_missing_schema"
        valid_tools = [_to_openai_tool(t) if isinstance(t, dict) else None for t in tools]
        clean_tools = [t for t in valid_tools if t is not None]
        if not clean_tools:
            return None, "tool_invalid_schema"
        tools = clean_tools

    out = {"domain": domain, "raw_continuation": False, "messages": msgs}
    if tools is not None:
        out["tools"] = tools
    if item.get("effort") is not None:
        out["effort"] = item["effort"]
    if item.get("on_policy"):
        out["on_policy"] = True
    if item.get("split"):
        out["split"] = str(item["split"])
    return out, None


# ---------------------------------------------------------------------------
# Benchmark Prompt Exclusion & Public HF Streaming (`token=False` ALWAYS)
# ---------------------------------------------------------------------------


def load_excluded_prompt_strings(paths: Sequence[str]) -> List[str]:
    """Load prompt strings from JSON/JSONL benchmark fixtures to enforce the blind firewall."""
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
            for elem in obj:
                _collect(elem)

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


_PROSE_LIST_PREFIX_RE = re.compile(r"^(?:[-*•]|\d{3,4}\s*[–—-])\s+")


def _extract_clean_prose_text(
    raw_text: str,
    *,
    min_chars: int = 2400,
    max_chars: int = 16000,
) -> Optional[str]:
    """Filter out nav-bars, tables, almanac/date lists, empty-parens, and PTB spacing artifacts."""
    raw = str(raw_text or "").strip()
    if len(raw) < min_chars:
        return None
    bad_markers = (
        "may refer to:",
        "\nEvents\n",
        "\nBirths\n",
        "\nDeaths\n",
        " @-@ ",
        " , ",
        " . ",
        "|",
        "::",
        "()",
        "; ;",
        "\t",
        "http://",
        "https://",
    )
    if raw.startswith(("Events\n", "Births\n", "Deaths\n")) or any(m in raw for m in bad_markers):
        return None

    clean_paras: List[str] = []
    total_len = 0
    for para in raw.splitlines():
        p = para.strip()
        if len(p) < 160 or _PROSE_LIST_PREFIX_RE.match(p):
            continue
        if " , " in p or " . " in p:
            continue
        clean_paras.append(p)
        total_len += len(p) + 2
        if total_len >= max_chars:
            break

    if len(clean_paras) < 4:
        return None
    joined = "\n\n".join(clean_paras)[:max_chars]
    if len(joined) < min_chars:
        return None
    avg_len = sum(len(p) for p in clean_paras) / len(clean_paras)
    if avg_len < 220.0:
        return None
    return joined


def _build_templated_prose_item(clean_text: str) -> Optional[Dict[str, Any]]:
    """Wrap clean narrative prose as an official-template continuation task for instruct models."""
    paras = [p.strip() for p in str(clean_text or "").split("\n\n") if p.strip()]
    if len(paras) < 2:
        return None
    lead = paras[0]
    rest = "\n\n".join(paras[1:]).strip()
    if len(lead) > 750:
        split_at = -1
        for sep in (". ", "? ", "! "):
            pos = lead.rfind(sep, 300, 750)
            if pos != -1 and pos + 1 > split_at:
                split_at = pos + 1
        if split_at == -1:
            split_at = lead.rfind(" ", 300, 750)
        if split_at > 0:
            tail = lead[split_at:].strip()
            lead = lead[:split_at].strip()
            if tail:
                rest = (tail + "\n\n" + rest).strip()
        else:
            lead = lead[:750].strip()
    continuation = rest[:2600].strip()
    if len(lead) < 160 or len(continuation) < 1400:
        return None
    return {
        "domain": "prose",
        "raw_continuation": False,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Continue the following passage seamlessly in the same style and tone, "
                    "maintaining factual and narrative continuity:\n\n" + lead
                ),
            },
            {"role": "assistant", "content": continuation},
        ],
    }


def load_public_hf_items(
    target_per_domain: int,
    seed: int = 20261210,
    *,
    raw_prose: bool = True,
) -> List[Dict[str, Any]]:
    """Stream balanced public HF datasets across all 5 FQP domains with `token=False` ALWAYS."""
    for tok_env in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        os.environ.pop(tok_env, None)
    from datasets import load_dataset

    rng = random.Random(seed)
    collected: List[Dict[str, Any]] = []
    limit = max(int(target_per_domain), 64)

    def _take(ds_iter: Iterable[Dict[str, Any]], cap: int, fn: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]) -> int:
        got = 0
        for row in ds_iter:
            item = fn(row)
            if item is not None:
                collected.append(item)
                got += 1
                if got >= cap:
                    break
        return got

    # 1. Prose (clean high-score FineWeb-Edu educational prose, with Wikipedia fallback) — `token=False`.
    prose_got = 0
    prose_cap = max(450, int(math.ceil(limit / 3.0)))
    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True, token=False)
        for row in ds:
            if float(row.get("score") or 0.0) < 3.8:
                continue
            clean = _extract_clean_prose_text(str(row.get("text", "")))
            if clean is None:
                continue
            item = (
                {"domain": "prose", "raw_continuation": True, "text": clean}
                if raw_prose
                else _build_templated_prose_item(clean)
            )
            if item is None:
                continue
            collected.append(item)
            prose_got += 1
            if prose_got >= prose_cap:
                break
    except Exception as exc:
        print(f"[fqp.corpus] warning: fineweb-edu stream failed ({exc})", file=sys.stderr)

    if prose_got < prose_cap:
        try:
            ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True, token=False)
            for row in ds:
                clean = _extract_clean_prose_text(str(row.get("text", "")))
                if clean is None:
                    continue
                item = (
                    {"domain": "prose", "raw_continuation": True, "text": clean}
                    if raw_prose
                    else _build_templated_prose_item(clean)
                )
                if item is None:
                    continue
                collected.append(item)
                prose_got += 1
                if prose_got >= prose_cap:
                    break
        except Exception as exc:
            print(f"[fqp.corpus] warning: wikipedia stream failed ({exc})", file=sys.stderr)

    # 2. Math (GSM8K) — `token=False`.
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True, token=False)
        _take(
            ds,
            limit,
            lambda r: {
                "domain": "math",
                "prompt": str(r.get("question", "")).strip(),
                "response": str(r.get("answer", "")).strip(),
            }
            if r.get("question") and r.get("answer")
            else None,
        )
    except Exception as exc:
        print(f"[fqp.corpus] warning: gsm8k stream failed ({exc})", file=sys.stderr)

    # 3. Code (MBPP sanitized + Python instructions) — `token=False`.
    code_got = 0
    try:
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train", streaming=True, token=False)
        code_got += _take(
            ds,
            limit,
            lambda r: {
                "domain": "code",
                "prompt": str(r.get("prompt", "")).strip(),
                "response": str(r.get("code", "")).strip(),
            }
            if r.get("prompt") and r.get("code")
            else None,
        )
    except Exception as exc:
        print(f"[fqp.corpus] warning: mbpp stream failed ({exc})", file=sys.stderr)

    if code_got < limit:
        try:
            ds = load_dataset(
                "iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True, token=False
            )
            _take(
                ds,
                limit - code_got,
                lambda r: {
                    "domain": "code",
                    "prompt": str(r.get("instruction", "")).strip(),
                    "response": str(r.get("output", "")).strip(),
                }
                if r.get("instruction") and r.get("output")
                else None,
            )
        except Exception as exc:
            print(f"[fqp.corpus] warning: python_code_instructions stream failed ({exc})", file=sys.stderr)

    # 4. Chat (UltraChat 200k) — `token=False`.
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, token=False)
        _take(
            ds,
            limit,
            lambda r: {"domain": "chat", "messages": r["messages"]}
            if isinstance(r.get("messages"), list) and len(r["messages"]) >= 2
            else None,
        )
    except Exception as exc:
        print(f"[fqp.corpus] warning: ultrachat stream failed ({exc})", file=sys.stderr)

    # 5. Tool calling (ungated Hermes function-calling-v1 + structured Glaive v2) — `token=False`.
    tool_limit = max(limit * 3, 4000)
    tool_got = 0
    for cfg_name in ("func_calling", "func_calling_singleturn"):
        if tool_got >= limit:
            break
        try:
            ds = load_dataset(
                "NousResearch/hermes-function-calling-v1",
                cfg_name,
                split="train",
                streaming=True,
                token=False,
            )
            tool_got += _take(ds, limit - tool_got, parse_hermes_tool_row)
        except Exception as exc:
            print(f"[fqp.corpus] warning: hermes ({cfg_name}) stream failed ({exc})", file=sys.stderr)

    if tool_got < tool_limit:
        try:
            ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True, token=False)
            _take(ds, tool_limit - tool_got, parse_glaive_v2_row)
        except Exception as exc:
            print(f"[fqp.corpus] warning: glaive stream failed ({exc})", file=sys.stderr)

    rng.shuffle(collected)
    return collected


# ---------------------------------------------------------------------------
# Quota Math, Zero-EOS Mask-Aligned Packer & Corpus Builder
# ---------------------------------------------------------------------------


def domain_quotas(total: int, domains: Sequence[str] = FQP_DOMAINS) -> Dict[str, int]:
    """Distribute `total` evenly across `domains` (`20% x 5`)."""
    n = len(domains)
    base, rem = divmod(int(total), n)
    return {d: base + (1 if i < rem else 0) for i, d in enumerate(domains)}


def _merge_tool_schemas(
    existing: Optional[List[Dict[str, Any]]],
    incoming: Optional[List[Dict[str, Any]]],
    max_tools: int = 6,
) -> Optional[List[Dict[str, Any]]]:
    """Union tool schemas by function name; returns None if conflicting or > max_tools."""
    if not incoming:
        return list(existing) if existing else None
    if not existing:
        return list(incoming[:max_tools])
    by_name: Dict[str, Dict[str, Any]] = {}
    ordered: List[Dict[str, Any]] = []
    for t in list(existing) + list(incoming):
        fn = t.get("function", {})
        name = str(fn.get("name") or "")
        if not name:
            return None
        if name in by_name:
            if json.dumps(by_name[name], sort_keys=True) != json.dumps(t, sort_keys=True):
                return None
        else:
            if len(ordered) >= max_tools:
                return None
            by_name[name] = t
            ordered.append(t)
    return ordered


def _pack_domain_windows(
    pool: Sequence[Tuple[Dict[str, Any], str]],
    tokenizer: Any,
    spec: TokenizerSpec,
    *,
    domain: str,
    target_seqs: int,
    seq_len: int,
    raw_warmup_tokens: int,
    min_scored_tokens: int,
    start_idx: int,
    forbidden_hashes: Set[str],
    forbidden_sources: Set[str],
    max_windows_per_doc: int = 2,
) -> List[Dict[str, Any]]:
    """Pack zero-EOS, mask-aligned `seq_len` windows for a single domain."""
    if target_seqs <= 0:
        return []

    eos_set = set(int(x) for x in getattr(tokenizer, "eos_token_ids", ()) or spec.eos_token_ids)
    efforts = spec.efforts or (None,)
    records: List[Dict[str, Any]] = []

    def _emit_slices(
        ids: Sequence[int],
        mask: Sequence[bool],
        effort: Any,
        src_fps: Sequence[str],
        on_policy: bool,
        raw_continuation: bool,
        win_cap: int,
    ) -> None:
        if any(int(t) in eos_set for t in ids):
            return
        if any(s in forbidden_sources for s in src_fps):
            return
        pos = 0
        emitted = 0
        while pos + seq_len <= len(ids) and emitted < win_cap and len(records) < target_seqs:
            c_ids = [int(t) for t in ids[pos : pos + seq_len]]
            c_mask = [bool(b) for b in mask[pos : pos + seq_len]]
            pos += seq_len
            if sum(c_mask) < min_scored_tokens:
                continue
            cand_hashes = _shingle_hashes(c_ids, c_mask, dense=False)
            if not cand_hashes.isdisjoint(forbidden_hashes):
                continue
            tok_fp = _tokens_hash(c_ids)
            forbidden_hashes.update(_shingle_hashes(c_ids, c_mask, dense=True))
            records.append(
                {
                    "input_ids": c_ids,
                    "score_mask": c_mask,
                    "domain": domain,
                    "effort": "none" if effort is None else str(effort),
                    "on_policy": bool(on_policy),
                    "raw_continuation": bool(raw_continuation),
                    "scored_tokens": int(sum(c_mask)),
                    "sha256": tok_fp,
                    "source_sha256s": sorted(set(src_fps)),
                }
            )
            emitted += 1

    def _match_effort(val: Any) -> Optional[Any]:
        if val is None:
            return None
        for e in efforts:
            if e == val or (e is not None and str(e) == str(val)):
                return e
        return None

    pending_bufs: Dict[Tuple[bool, Any], Dict[str, Any]] = {}

    def _get_buf(pol: bool, eff: Any) -> Tuple[Tuple[bool, Any], Dict[str, Any]]:
        key = (pol, eff if pol else None)
        if key not in pending_bufs:
            pending_bufs[key] = {"msgs": [], "tools": None, "srcs": [], "effort": eff}
        return key, pending_bufs[key]

    def _flush_pending(key: Tuple[bool, Any], win_cap: int) -> None:
        buf = pending_bufs.get(key)
        if not buf or not buf["msgs"]:
            return
        pol = key[0]
        m_ids, m_mask = tokenizer.encode_messages_with_mask(
            buf["msgs"], tools=buf["tools"], effort=buf["effort"]
        )
        if len(m_ids) >= seq_len:
            _emit_slices(m_ids, m_mask, buf["effort"], buf["srcs"], pol, False, win_cap)
            buf["msgs"] = []
            buf["tools"] = None
            buf["srcs"] = []

    for k, (item, fp) in enumerate(pool):
        if len(records) >= target_seqs:
            break
        if fp in forbidden_sources:
            continue
        is_on_policy = bool(item.get("on_policy", False))
        matched_eff = _match_effort(item.get("effort")) if is_on_policy else None
        effort = matched_eff if matched_eff is not None else efforts[(start_idx + k) % len(efforts)]

        if item.get("raw_continuation"):
            raw_ids = [int(t) for t in tokenizer.encode_raw(str(item["text"]))]
            segs: List[List[int]] = []
            cur: List[int] = []
            for tid in raw_ids:
                if tid in eos_set:
                    if len(cur) >= seq_len:
                        segs.append(cur)
                    cur = []
                else:
                    cur.append(tid)
            if len(cur) >= seq_len:
                segs.append(cur)
            for seg in segs:
                if len(records) >= target_seqs:
                    break
                warmup = min(int(raw_warmup_tokens), seq_len - min_scored_tokens)
                raw_win_cap = 1 if domain == "prose" else max_windows_per_doc
                pos = 0
                emitted = 0
                while pos + seq_len <= len(seg) and emitted < raw_win_cap and len(records) < target_seqs:
                    w_ids = seg[pos : pos + seq_len]
                    w_mask = [False] * warmup + [True] * (seq_len - warmup)
                    _emit_slices(w_ids, w_mask, "raw", [fp], is_on_policy, True, 1)
                    pos += seq_len
                    emitted += 1
            continue

        msgs = item["messages"]
        tools = item.get("tools")
        ids, mask = tokenizer.encode_messages_with_mask(msgs, tools=tools, effort=effort)
        if any(int(t) in eos_set for t in ids):
            continue
        if len(ids) >= seq_len:
            win_cap = 1 if domain == "prose" else max_windows_per_doc
            _emit_slices(ids, mask, effort, [fp], is_on_policy, False, win_cap)
            continue

        buf_key, buf = _get_buf(is_on_policy, effort)
        if domain == "tool" and buf["msgs"]:
            merged_tools = _merge_tool_schemas(buf["tools"], tools)
            if merged_tools is None:
                _flush_pending(buf_key, 1)
                buf["msgs"] = []
                buf["tools"] = None
                buf["srcs"] = []
                merged_tools = list(tools) if tools else None
            buf["tools"] = merged_tools
        elif not buf["msgs"]:
            buf["tools"] = list(tools) if tools else None

        if not buf["msgs"]:
            buf["effort"] = effort
        buf["msgs"].extend(msgs)
        buf["srcs"].append(fp)

        est_chars = sum(
            len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or ""))
            for m in buf["msgs"]
        )
        if est_chars >= seq_len * 3:
            _flush_pending(buf_key, 1)

    for pol in (True, False):
        for buf_key in [k_b for k_b in list(pending_bufs.keys()) if k_b[0] is pol]:
            if len(records) < target_seqs:
                _flush_pending(buf_key, max_windows_per_doc)

    return records


def build_fqp_corpus_v1(
    items: Sequence[Dict[str, Any]],
    tokenizer: Any,
    out_dir: Path | str,
    *,
    model_name: str,
    spec: TokenizerSpec,
    calib_seqs: int = 1024,
    val_seqs: int = 64,
    sealed_seqs: int = 256,
    sealed_g1_seqs: int = 128,
    seq_len: int = 512,
    raw_warmup_tokens: int = 192,
    min_scored_tokens: int = 64,
    seed: int = 20261210,
    excluded_prompts: Sequence[str] = (),
    on_policy_items: Sequence[Dict[str, Any]] = (),
    min_on_policy_frac: float = 0.0,
    long_context_seq_len: Optional[int] = None,
    long_context_calib_seqs: int = 64,
    long_context_sealed_seqs: int = 32,
) -> Dict[str, Any]:
    """Build 3-way disjoint, 5-domain-balanced, zero-EOS `fqp-corpus-v1` splits with `score_mask`."""
    rng = random.Random(seed)
    excl_norm = [_norm_text(s) for s in excluded_prompts if len(_norm_text(s)) >= 24]

    seen_src: Set[str] = set()
    rejected_counts: Counter = Counter()
    excluded_hits = 0
    by_domain: Dict[str, List[Tuple[Dict[str, Any], str]]] = {d: [] for d in FQP_DOMAINS}

    def _ingest(raw_items: Sequence[Dict[str, Any]], force_on_policy: bool = False) -> None:
        nonlocal excluded_hits
        for raw in raw_items:
            norm_item, reason = validate_and_normalize_item(raw, spec.forbidden_literal_markers)
            if norm_item is None:
                rejected_counts[reason or "invalid"] += 1
                continue
            if force_on_policy:
                norm_item["on_policy"] = True
            blob = json.dumps(norm_item, sort_keys=True, ensure_ascii=False)
            n_blob = _norm_text(blob)
            if excl_norm and any(ex in n_blob for ex in excl_norm):
                excluded_hits += 1
                continue
            fp = hashlib.sha256(n_blob.encode("utf-8")).hexdigest()
            if fp in seen_src:
                rejected_counts["duplicate_source"] += 1
                continue
            seen_src.add(fp)
            by_domain[norm_item["domain"]].append((norm_item, fp))

    _ingest(items, force_on_policy=False)
    _ingest(on_policy_items, force_on_policy=True)

    sealed_q = domain_quotas(sealed_seqs)
    val_q = domain_quotas(val_seqs)
    calib_q = domain_quotas(calib_seqs)

    sealed_pools: Dict[str, List[Tuple[Dict[str, Any], str]]] = {}
    val_pools: Dict[str, List[Tuple[Dict[str, Any], str]]] = {}
    calib_pools: Dict[str, List[Tuple[Dict[str, Any], str]]] = {}

    for d in FQP_DOMAINS:
        pool_d = list(by_domain[d])
        rng.shuffle(pool_d)

        # Keep calib-only tagged on-policy items strictly in calib_pool and prioritize them first.
        calib_only = [(it, fp) for (it, fp) in pool_d if it.get("split") == "calib"]
        shared = [(it, fp) for (it, fp) in pool_d if it.get("split") != "calib"]

        tot_q = max(1, sealed_q[d] + val_q[d] + calib_q[d])
        n_sealed = max(sealed_q[d], int(round(len(shared) * (sealed_q[d] / tot_q)))) if shared else 0
        n_val = max(val_q[d], int(round(len(shared) * (val_q[d] / tot_q)))) if shared else 0
        n_sealed = min(n_sealed, len(shared))
        n_val = min(n_val, max(0, len(shared) - n_sealed))

        sealed_pools[d] = shared[:n_sealed]
        val_pools[d] = shared[n_sealed : n_sealed + n_val]
        calib_pools[d] = calib_only + shared[n_sealed + n_val :]

    forbidden_hashes: Set[str] = set()
    forbidden_sources: Set[str] = set()

    def _pack_split(
        split_name: str,
        pools: Dict[str, List[Tuple[Dict[str, Any], str]]],
        quotas: Dict[str, int],
        target_seq_len: int,
        start_offset: int,
        blocked_sources: Set[str],
    ) -> Tuple[List[Dict[str, Any]], Set[str]]:
        all_recs: List[Dict[str, Any]] = []
        deficits: Dict[str, int] = {}
        for idx_d, d in enumerate(FQP_DOMAINS):
            q = quotas[d]
            recs = _pack_domain_windows(
                pools[d],
                tokenizer,
                spec,
                domain=d,
                target_seqs=q,
                seq_len=target_seq_len,
                raw_warmup_tokens=raw_warmup_tokens,
                min_scored_tokens=min_scored_tokens,
                start_idx=start_offset + idx_d * 17,
                forbidden_hashes=forbidden_hashes,
                forbidden_sources=blocked_sources,
            )
            if len(recs) < q:
                deficits[d] = q - len(recs)
            all_recs.extend(recs)
        if deficits:
            raise ValueError(
                f"{split_name} domain quota deficit at seq_len={target_seq_len}: {deficits}; supply more items"
            )
        used_sources = {h for r in all_recs for h in r["source_sha256s"]}
        return all_recs, used_sources

    sealed_recs, sealed_sources = _pack_split("sealed", sealed_pools, sealed_q, seq_len, 0, forbidden_sources)
    forbidden_sources.update(sealed_sources)
    val_recs, val_sources = _pack_split("val", val_pools, val_q, seq_len, 100, forbidden_sources)
    forbidden_sources.update(val_sources)
    calib_recs, calib_sources = _pack_split("calib", calib_pools, calib_q, seq_len, 200, forbidden_sources)

    # Stratified sealed_g1 subset (also 20% x 5 balanced).
    g1_count = min(int(sealed_g1_seqs), len(sealed_recs))
    g1_q = domain_quotas(g1_count)
    g1_taken: Counter = Counter()
    sealed_g1_recs: List[Dict[str, Any]] = []
    for r in sealed_recs:
        d = r["domain"]
        if g1_taken[d] < g1_q[d]:
            sealed_g1_recs.append(r)
            g1_taken[d] += 1

    rng.shuffle(sealed_recs)
    rng.shuffle(val_recs)
    rng.shuffle(calib_recs)

    # Check on-policy minimum fraction in calib.
    calib_on_policy_frac = (
        sum(1 for r in calib_recs if r["on_policy"]) / float(len(calib_recs)) if calib_recs else 0.0
    )
    if calib_on_policy_frac + 1e-12 < float(min_on_policy_frac):
        raise ValueError(
            f"calib on_policy fraction {calib_on_policy_frac:.3f} < required min_on_policy_frac={min_on_policy_frac:.3f}"
        )

    # Hard post-build invariants: zero EOS + 3-way pairwise disjointness.
    eos_set = set(int(x) for x in getattr(tokenizer, "eos_token_ids", ()) or spec.eos_token_ids)
    for name, recs in (("sealed", sealed_recs), ("val", val_recs), ("calib", calib_recs)):
        for r in recs:
            if len(r["input_ids"]) != seq_len or len(r["score_mask"]) != seq_len:
                raise AssertionError(f"{name} record length mismatch")
            if r["scored_tokens"] < min_scored_tokens:
                raise AssertionError(f"{name} record below min_scored_tokens")
            if any(int(t) in eos_set for t in r["input_ids"]):
                raise AssertionError(f"EOS token leaked into {name}!")

    def _assert_disjoint(a_name: str, a_recs: Sequence[Dict[str, Any]], b_name: str, b_recs: Sequence[Dict[str, Any]]) -> None:
        a_src = {h for r in a_recs for h in r["source_sha256s"]}
        b_src = {h for r in b_recs for h in r["source_sha256s"]}
        if not a_src.isdisjoint(b_src):
            raise AssertionError(f"source_sha256 overlap between {a_name} and {b_name}")
        a_tok = {r["sha256"] for r in a_recs}
        b_tok = {r["sha256"] for r in b_recs}
        if not a_tok.isdisjoint(b_tok):
            raise AssertionError(f"token sha256 overlap between {a_name} and {b_name}")

    _assert_disjoint("sealed", sealed_recs, "calib", calib_recs)
    _assert_disjoint("sealed", sealed_recs, "val", val_recs)
    _assert_disjoint("val", val_recs, "calib", calib_recs)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    calib_path = out_path / f"calib_{calib_seqs}.jsonl"
    val_path = out_path / f"val_{val_seqs}.jsonl"
    sealed_path = out_path / f"sealed_{sealed_seqs}.jsonl"
    g1_path = out_path / f"sealed_{g1_count}.jsonl"

    def _write_jsonl(p: Path, recs: Sequence[Dict[str, Any]]) -> str:
        lines = [
            json.dumps(
                {
                    "input_ids": r["input_ids"],
                    "score_mask": r["score_mask"],
                    "domain": r["domain"],
                    "effort": r["effort"],
                    "on_policy": r["on_policy"],
                    "raw_continuation": bool(r.get("raw_continuation", False)),
                    "scored_tokens": r["scored_tokens"],
                    "sha256": r["sha256"],
                },
                allow_nan=False,
            )
            for r in recs
        ]
        _atomic_write_text(p, "\n".join(lines) + "\n")
        return _file_sha256(p)

    def _summarize(recs: Sequence[Dict[str, Any]], slen: int) -> Dict[str, Any]:
        tot = sum(len(r["input_ids"]) for r in recs)
        scored = sum(r["scored_tokens"] for r in recs)
        on_pol = sum(1 for r in recs if r["on_policy"])
        return {
            "count": len(recs),
            "seq_len": slen,
            "total_tokens": tot,
            "scored_tokens": scored,
            "scored_token_frac": round(scored / max(1, tot), 4),
            "on_policy_seqs": on_pol,
            "on_policy_frac": round(on_pol / max(1, len(recs)), 4),
            "domains": dict(sorted(Counter(r["domain"] for r in recs).items())),
            "efforts": dict(sorted(Counter(r["effort"] for r in recs).items())),
        }

    file_sha256s = {
        calib_path.name: _write_jsonl(calib_path, calib_recs),
        val_path.name: _write_jsonl(val_path, val_recs),
        sealed_path.name: _write_jsonl(sealed_path, sealed_recs),
        g1_path.name: _write_jsonl(g1_path, sealed_g1_recs),
    }

    manifest: Dict[str, Any] = {
        "protocol_name": FQP_PROTOCOL_NAME,
        "protocol_version": FQP_VERSION,
        "corpus_spec": FQP_CORPUS_SPEC,
        "model": model_name,
        "model_family": spec.family,
        "template_engine": getattr(tokenizer, "template_engine", "unknown"),
        "seed": seed,
        "seq_len": seq_len,
        "eos_token_ids": sorted(eos_set),
        "eos_token_hits": 0,
        "disjoint_verified": True,
        "excluded_prompt_hits_dropped": excluded_hits,
        "rejected_items": dict(sorted(rejected_counts.items())),
        "calib_path": str(calib_path),
        "val_path": str(val_path),
        "sealed_path": str(sealed_path),
        "sealed_g1_path": str(g1_path),
        "sha256s": file_sha256s,
        "calib": _summarize(calib_recs, seq_len),
        "val": _summarize(val_recs, seq_len),
        "sealed": _summarize(sealed_recs, seq_len),
        "sealed_g1": _summarize(sealed_g1_recs, seq_len),
    }

    if long_context_seq_len is not None and int(long_context_seq_len) > 0:
        lc_len = int(long_context_seq_len)
        lc_sealed_q = domain_quotas(int(long_context_sealed_seqs))
        lc_calib_q = domain_quotas(int(long_context_calib_seqs))
        lc_sealed, lc_sealed_srcs = _pack_split(
            "long_sealed",
            sealed_pools,
            lc_sealed_q,
            lc_len,
            300,
            val_sources | calib_sources,
        )
        lc_calib, lc_calib_srcs = _pack_split(
            "long_calib",
            calib_pools,
            lc_calib_q,
            lc_len,
            400,
            sealed_sources | val_sources | lc_sealed_srcs,
        )
        _assert_disjoint("long_sealed", lc_sealed, "long_calib", lc_calib)
        _assert_disjoint("long_sealed", lc_sealed, "calib", calib_recs)
        _assert_disjoint("long_sealed", lc_sealed, "val", val_recs)
        _assert_disjoint("long_calib", lc_calib, "sealed", sealed_recs)
        _assert_disjoint("long_calib", lc_calib, "val", val_recs)
        lc_calib_p = out_path / f"calib_long_{lc_len}.jsonl"
        lc_sealed_p = out_path / f"sealed_long_{lc_len}.jsonl"
        manifest["sha256s"][lc_calib_p.name] = _write_jsonl(lc_calib_p, lc_calib)
        manifest["sha256s"][lc_sealed_p.name] = _write_jsonl(lc_sealed_p, lc_sealed)
        manifest["long_context"] = {
            "seq_len": lc_len,
            "calib_path": str(lc_calib_p),
            "sealed_path": str(lc_sealed_p),
            "calib": _summarize(lc_calib, lc_len),
            "sealed": _summarize(lc_sealed, lc_len),
        }

    _atomic_write_text(out_path / "dataset_manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build model-independent `fqp-corpus-v1` corpora.")
    ap.add_argument("--model-dir", default=None, help="Local model directory with official tokenizer & chat_template")
    ap.add_argument("--model-family", default="generic", choices=("qwen4", "inkling2", "generic"))
    ap.add_argument("--model-name", default=None, help="Human-readable model name for manifest")
    ap.add_argument("--out-dir", required=True, help="Output directory for JSONL corpora & manifest")
    ap.add_argument("--jsonl-input", default=None, help="Optional local JSONL source instead of public HF datasets")
    ap.add_argument("--on-policy-jsonl", action="append", default=[], help="Optional on-policy completion JSONL files")
    ap.add_argument("--exclude-prompts", action="append", default=[], help="Benchmark prompt JSON/JSONL to exclude")
    ap.add_argument("--calib-seqs", type=int, default=1024)
    ap.add_argument("--val-seqs", type=int, default=64)
    ap.add_argument("--sealed-seqs", type=int, default=256)
    ap.add_argument("--sealed-g1-seqs", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--raw-warmup-tokens", type=int, default=192)
    ap.add_argument("--min-scored-tokens", type=int, default=64)
    ap.add_argument("--long-context-seq-len", type=int, default=None)
    ap.add_argument("--long-context-calib-seqs", type=int, default=64)
    ap.add_argument("--long-context-sealed-seqs", type=int, default=32)
    ap.add_argument("--min-on-policy-frac", type=float, default=0.20)
    ap.add_argument("--allow-no-on-policy", action="store_true", help="Set min-on-policy-frac=0.0")
    ap.add_argument("--templated-prose", action="store_true", help="Wrap prose in chat template instead of raw continuation")
    ap.add_argument("--allow-test-tokenizer", action="store_true", help="Offline unit-test tokenizer only")
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args(argv)

    spec = TokenizerSpec.for_family(args.model_family)
    if args.allow_test_tokenizer:
        tok: Any = OfflineTestTokenizer(eos_token_id=spec.eos_token_ids[0] if spec.eos_token_ids else 2)
    elif args.model_dir:
        tok = OfficialTokenizerAdapter(args.model_dir, spec)
    else:
        raise ValueError("Pass --model-dir <path> (or --allow-test-tokenizer for offline tests)")

    min_op = 0.0 if args.allow_no_on_policy else float(args.min_on_policy_frac)
    if args.jsonl_input:
        items = _read_jsonl(Path(args.jsonl_input))
    else:
        total_needed = args.calib_seqs + args.val_seqs + args.sealed_seqs + 256
        per_domain = max(400, int(math.ceil((total_needed / len(FQP_DOMAINS)) * 4.5)) + 200)
        items = load_public_hf_items(per_domain, seed=args.seed, raw_prose=not args.templated_prose)

    on_policy_items: List[Dict[str, Any]] = []
    for p_str in args.on_policy_jsonl:
        p = Path(p_str)
        if not p.is_file():
            raise FileNotFoundError(f"Missing --on-policy-jsonl file: {p}")
        on_policy_items.extend(_read_jsonl(p))

    excluded = load_excluded_prompt_strings(args.exclude_prompts)
    model_name = args.model_name or (os.path.basename(os.path.abspath(args.model_dir)) if args.model_dir else spec.family)
    manifest = build_fqp_corpus_v1(
        items=items,
        tokenizer=tok,
        out_dir=args.out_dir,
        model_name=model_name,
        spec=spec,
        calib_seqs=args.calib_seqs,
        val_seqs=args.val_seqs,
        sealed_seqs=args.sealed_seqs,
        sealed_g1_seqs=args.sealed_g1_seqs,
        seq_len=args.seq_len,
        raw_warmup_tokens=args.raw_warmup_tokens,
        min_scored_tokens=args.min_scored_tokens,
        seed=args.seed,
        excluded_prompts=excluded,
        on_policy_items=on_policy_items,
        min_on_policy_frac=min_op,
        long_context_seq_len=args.long_context_seq_len,
        long_context_calib_seqs=args.long_context_calib_seqs,
        long_context_sealed_seqs=args.long_context_sealed_seqs,
    )
    print(json.dumps(manifest, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
