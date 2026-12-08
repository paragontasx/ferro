"""On-policy Inkling 2 Mini rollout collector via live `/v1/completions` server (Stage 0).

Supports two presets:
  - `v2`: legacy multi-domain thinking chat + raw-code mix (`raw_code_frac=0.15`).
  - `v3`: balanced 4-bucket `PLAN-dflash2-v3.md` mix (`5,000` seqs = `4,500` train / `500` dev):
      1. `thinking_code`     (35%): `xhigh`/`high` thinking code generation & debugging (`T=0.9, top_p=0.95`).
      2. `agentic_tool`      (30%): multi-turn Codex/agentic tool-call traces (`<|content_invoke_tool_json|>`,
                                    JSON args, `apply_patch` diffs, tool outputs & follow-up turns).
      3. `stem_math`         (20%): STEM / math step-by-step `<|content_thinking|>` reasoning.
      4. `prose_nonthinking` (15%): non-thinking (`effort=0.0`) prose, summaries & technical explanations.

Strict guarantees:
  - SHA-256 disjoint exclusion against `ei-v1.json`, built-in `W4` prompts (`tools/ei_w4.py`),
    and `sealed_256.jsonl` (or any extra `--exclude-jsonl` files).
  - `--offline-only` makes zero network calls (never imports or calls `datasets` / `huggingface_hub`).
  - Online public HF prompt streaming always passes `token=False`.
  - Pure-stdlib importable under bare `python3 -I`.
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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .eval_kl import INKLING_SPECIAL_TOKENS
from .prep_qad_data import (
    _QADTokenizerWrapper,
    _exclusion_token_hashes,
    _prefix_token_hashes,
    _text_fingerprints,
    load_exclusion_index,
)
from .prep_tokens import _FallbackByteTokenizer, _InklingTokenizerAdapter
from .rollouts import _SEED_PROMPTS, _extract_prompt_pool_from_hf, _render_prompt_for_generation

# Exact 4-bucket Stage 0 target shares from `plans/PLAN-dflash2-v3.md` §2.
V3_BUCKET_SHARES: Dict[str, float] = {
    "thinking_code": 0.35,
    "agentic_tool": 0.30,
    "stem_math": 0.20,
    "prose_nonthinking": 0.15,
}

V3_BUCKET_ORDER: Tuple[str, ...] = (
    "thinking_code",
    "agentic_tool",
    "stem_math",
    "prose_nonthinking",
)

# Balanced 60% non-thinking / 40% thinking preset for Qwen4-35B-A3B on-policy DFlash2:
#   60% non-thinking (effort="off"): prose/chat (25%) + structured/JSON (15%) + direct code (20%)
#   40% thinking (effort="high"/"low"): code (15%) + STEM math (15%) + agentic tool calls (10%)
QWEN4_60_40_BUCKET_SHARES: Dict[str, float] = {
    "nt_prose_chat": 0.25,
    "nt_structured_json": 0.15,
    "nt_code": 0.20,
    "think_code": 0.15,
    "think_math": 0.15,
    "think_agentic_tool": 0.10,
}

QWEN4_60_40_BUCKET_ORDER: Tuple[str, ...] = (
    "nt_prose_chat",
    "nt_structured_json",
    "nt_code",
    "think_code",
    "think_math",
    "think_agentic_tool",
)

_QWEN4_STRUCTURED_JSON_SEEDS: List[str] = [
    "Return a valid JSON object matching schema `{service: string, slo_pct: number, alerts: [{name: string, severity: 'p1'|'p2', threshold_ms: number}]}` for a payments API with 3 alerts. JSON only.",
    "Format a 6-row Markdown comparison table of PostgreSQL, SQLite, DuckDB, ClickHouse, Redis, and RocksDB with columns: Engine, Storage Layout, Best Workload, ACID, Typical Latency.",
    "Extract structured fields `{vendor, invoice_no, currency, subtotal, tax, total, line_items}` as strict JSON from: 'Northstar Labs Invoice #NS-4812 (USD): 3x GPU Node Hours @ $4.50, 2x Storage TB @ $12.00; tax 8.5%.'",
    "Write a concise 8-step incident response runbook as a numbered Markdown checklist with owner role, SLA minutes, and verification command for each step.",
    "Emit a strict JSON OpenAPI 3.1 parameter schema for a paginated `/v2/jobs` endpoint supporting `cursor`, `limit` (1..100), `status` enum, and `created_after` RFC3339 timestamp.",
    "Create a Markdown release matrix table across 5 milestones (Alpha, Beta, RC1, GA, LTS) listing Scope, Freeze Rule, Rollback Plan, and Sign-off Owner.",
]

# Built-in fallback copy of `tools/ei_w4.py::PROMPTS` so W4 exclusion works even if `tools.ei_w4` is unavailable.
_W4_FALLBACK_PROMPTS: Dict[str, str] = {
    "canary": "What is 19 * 23? Reply with just the number.",
    "code": "Write a Python LRU cache class with get and put in O(1), no imports beyond collections. Code only.",
    "prose": "Write a 250-word short story about a lighthouse keeper who finds a message in a bottle.",
    "math": "Prove that there are infinitely many prime numbers of the form 4k + 3. Be concise and clear.",
}

_RAW_CODE_FALLBACKS: List[str] = [
    "use std::collections::{BTreeMap, HashMap};\n\npub fn merge_intervals(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {\n",
    "def compact_sorted_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not spans:\n        return []\n",
    "async fn drain_bounded<T>(rx: &mut tokio::sync::mpsc::Receiver<T>, limit: usize) -> Vec<T> {\n",
    "class RingBuffer:\n    def __init__(self, capacity: int) -> None:\n        self.buf = [None] * max(1, capacity)\n",
]

# Standard Codex-style tool declarations used for `agentic_tool` multi-turn traces.
_CODEX_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command in the repository workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "workdir": {"type": "string"},
                },
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line slice from a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a unified patch (`*** Begin Patch ... *** End Patch`) to modify files.",
            "parameters": {
                "type": "object",
                "properties": {"patch": {"type": "string"}},
                "required": ["patch"],
            },
        },
    },
]

# Clean-room built-in seed prompts for all 4 v3 buckets (strictly disjoint from ei-v1 and W4).
_V3_THINKING_CODE_SEEDS: List[str] = [
    "Write a Rust lock-free SPSC ring buffer using `AtomicUsize` with exact Acquire/Release memory ordering, and explain why Relaxed fails on the producer tail load.",
    "Debug a subtle Python `asyncio` cancellation race where a semaphore acquired before `await` leaks permits when the parent `TaskGroup` cancels mid-flight. Provide a fixed implementation.",
    "Implement a zero-allocation UTF-8 line splitter iterator in Rust that handles `\\n`, `\\r\\n`, and trailing incomplete lines, with unit tests for boundary chunks.",
    "Optimize a Metal compute kernel that accumulates per-row FP32 reductions over `[M, 4096]` BF16 tensors using simdgroup shuffles instead of threadgroup barriers.",
    "Write a SQLite recursive CTE query that detects cycles in a directed dependency graph and returns the shortest cycle path for every cyclic component.",
    "Design a deterministic sharded write-ahead log (WAL) recovery reader in Rust that tolerates torn final frames via CRC32C checksums without losing committed records.",
    "Refactor a recursive TypeScript AST evaluator into an explicit trampoline stack machine so deeply nested expressions (50k nodes) never overflow the call stack.",
    "Find and fix the off-by-one bug in a binary-search sliding-window rate limiter implemented in Go, and prove that burst traffic cannot exceed `limit` in any `window`.",
]

_V3_STEM_MATH_SEEDS: List[str] = [
    "Find the exact number of nonnegative integer solutions to `a + b + c + d = 24` subject to `a <= 7` and `b <= 9`. Show every inclusion-exclusion term.",
    "A particle moves along the x-axis under damping force `-2kv` and restoring force `-w^2 x` with `k < w`. Derive the envelope decay time constant and energy loss per oscillation cycle.",
    "Let `A` be a real `n x n` symmetric positive definite matrix with condition number `kappa`. Prove the convergence rate bound of steepest descent in the `A`-norm.",
    "Two fair 8-sided dice and one fair 6-sided die are rolled. Compute the exact probability that the largest rolled value is strictly equal to 6.",
    "Evaluate the definite integral `int_0^1 (ln(1 + x)) / (1 + x^2) dx` using a trigonometric substitution and symmetry, verifying each algebra step.",
    "In a binary symmetric channel with crossover probability `p = 0.08`, compute the channel capacity in bits per symbol and the minimum code rate needed for reliable transmission.",
    "Prove that every tree on `n >= 2` vertices has at least two leaves, and characterize all trees whose diameter equals 3.",
    "Determine all real values of parameter `c` for which the recurrence `x_{n+1} = x_n^2 + c` has a locally stable fixed point.",
]

_V3_PROSE_NONTHINKING_SEEDS: List[str] = [
    "Write a concise executive summary explaining why tail latency (p99) matters more than average latency for interactive developer tools.",
    "Draft a clear incident postmortem template covering timeline, root cause, customer impact, immediate mitigation, and preventative follow-ups.",
    "Explain the practical differences between copy-on-write filesystems and traditional journaling filesystems for a systems engineer choosing server storage.",
    "Summarize five concrete guidelines for writing helpful code review comments that catch real defects without slowing down team velocity.",
    "Write a plain-language explanation of how TLS 1.3 reduces handshake round trips compared to TLS 1.2 while strengthening forward secrecy.",
    "Compare blue-green deployments, canary rollouts, and rolling updates for stateful backend services, including rollback risks for each.",
    "Write a short technical onboarding note describing how to structure reproducible benchmark reports so teammates can verify hardware numbers.",
    "Outline a practical checklist for migrating a monolithic configuration file to schema-validated environment overrides without breaking production.",
]

_V3_AGENTIC_TOOL_SEEDS: List[Dict[str, Any]] = [
    {
        "tools": _CODEX_TOOL_SCHEMAS,
        "messages": [
            {
                "role": "system",
                "content": "You are a coding agent working in a Rust/Python repository. Inspect files, apply minimal unified patches via apply_patch, and run tests to verify.",
            },
            {
                "role": "user",
                "content": "Fix the division-by-zero panic in `crates/metrics/src/hist.rs` when `merge_buckets` receives an empty slice, and add a regression unit test.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "crates/metrics/src/hist.rs", "start_line": 40, "end_line": 78},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "40: pub fn merge_buckets(buckets: &[u64]) -> f64 {\n41:     let sum: u64 = buckets.iter().sum();\n42:     let total = buckets.len() as f64;\n43:     (sum as f64) / total\n44: }\n",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "apply_patch",
                            "arguments": {
                                "patch": "*** Begin Patch\n*** Update File: crates/metrics/src/hist.rs\n@@\n pub fn merge_buckets(buckets: &[u64]) -> f64 {\n+    if buckets.is_empty() {\n+        return 0.0;\n+    }\n     let sum: u64 = buckets.iter().sum();\n     let total = buckets.len() as f64;\n     (sum as f64) / total\n }\n*** End Patch"
                            },
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Patched crates/metrics/src/hist.rs cleanly (1 hunk applied).",
            },
            {
                "role": "user",
                "content": "Now run the crate unit tests and also check if `percentile_ms` in the same file has the same empty-slice bug.",
            },
        ],
    },
    {
        "tools": _CODEX_TOOL_SCHEMAS,
        "messages": [
            {
                "role": "system",
                "content": "You are an autonomous build engineer debugging CI failures with shell and patch tools.",
            },
            {
                "role": "user",
                "content": "The JSON config loader in `tools/cfg_loader.py` fails on relative include paths when invoked outside the repo root. Diagnose and patch it.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": {"cmd": "python3 -m unittest tests/test_cfg_loader.py -v", "workdir": "."},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "FAIL: test_nested_relative_include\nFileNotFoundError: [Errno 2] No such file or directory: 'shared/defaults.json'",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "tools/cfg_loader.py", "start_line": 1, "end_line": 35},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "12: def resolve_include(base_file: str, rel_path: str) -> str:\n13:     return os.path.abspath(rel_path)\n",
            },
            {
                "role": "user",
                "content": "Apply a minimal patch to resolve relative paths against `os.path.dirname(os.path.abspath(base_file))` and re-run the test.",
            },
        ],
    },
    {
        "tools": _CODEX_TOOL_SCHEMAS,
        "messages": [
            {
                "role": "system",
                "content": "You are a systems performance engineer investigating KV cache eviction logic.",
            },
            {
                "role": "user",
                "content": "Audit `crates/kv/src/evict.rs` for integer underflow when `budget_pages < pinned_pages`, patch it with `saturating_sub`, and verify.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "crates/kv/src/evict.rs", "start_line": 80, "end_line": 110},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "84: pub fn evictable_cap(budget_pages: usize, pinned_pages: usize) -> usize {\n85:     budget_pages - pinned_pages\n86: }\n",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "apply_patch",
                            "arguments": {
                                "patch": "*** Begin Patch\n*** Update File: crates/kv/src/evict.rs\n@@\n pub fn evictable_cap(budget_pages: usize, pinned_pages: usize) -> usize {\n-    budget_pages - pinned_pages\n+    budget_pages.saturating_sub(pinned_pages)\n }\n*** End Patch"
                            },
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Patched crates/kv/src/evict.rs cleanly (1 hunk applied).",
            },
            {
                "role": "user",
                "content": "Add a unit test covering `budget_pages < pinned_pages` and run `cargo test -p kv`.",
            },
        ],
    },
    {
        "tools": _CODEX_TOOL_SCHEMAS,
        "messages": [
            {
                "role": "system",
                "content": "You are a developer assistant helping refactor CLI argument parsing and manifest generation.",
            },
            {
                "role": "user",
                "content": "Inspect why `scripts/check_manifest.py` reports a false mismatch when optional fields are omitted, then patch and verify.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": {"cmd": "grep -n \"required_keys\" scripts/check_manifest.py"},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "19: required_keys = {\"version\", \"sha256\", \"notes\"}\n20: missing = required_keys - set(doc.keys())",
            },
            {
                "role": "user",
                "content": "`notes` is optional in v2 manifests. Emit an `apply_patch` tool call to move `notes` to `optional_keys` and summarize the fix.",
            },
        ],
    },
]


def load_w4_prompt_texts() -> Dict[str, str]:
    """Return the exact W4 benchmark prompt strings (`tools/ei_w4.py::PROMPTS`) for SHA-256 exclusion."""
    try:
        from tools.ei_w4 import PROMPTS as w4_prompts  # type: ignore

        if isinstance(w4_prompts, dict) and w4_prompts:
            return {str(k): str(v) for k, v in w4_prompts.items()}
    except Exception:
        pass
    return dict(_W4_FALLBACK_PROMPTS)


def load_ferro_bench_prompt_texts() -> Dict[str, str]:
    """Return pinned `tools/ferro_bench.py` prompt strings so on-policy rollouts stay strictly disjoint."""
    try:
        from tools.ferro_bench import CANARY_PROMPT, DOMAIN_PROMPTS  # type: ignore

        out: Dict[str, str] = {}
        if isinstance(CANARY_PROMPT, str) and CANARY_PROMPT:
            out["ferro_canary"] = CANARY_PROMPT
        if isinstance(DOMAIN_PROMPTS, dict):
            for k, v in DOMAIN_PROMPTS.items():
                if isinstance(v, str) and v:
                    out[f"ferro_{k}"] = v
        if out:
            return out
    except Exception:
        pass
    return {}


def _augment_exclusion_with_w4(
    excl_idx: Dict[str, Any],
    tok_wrap: _QADTokenizerWrapper,
    efforts: Sequence[float],
) -> None:
    """Add exact SHA-256 text fingerprints and tokenized hashes of all W4 + ferro_bench prompts."""
    prompts = dict(load_w4_prompt_texts())
    prompts.update(load_ferro_bench_prompt_texts())
    tok_hashes: Set[str] = excl_idx["token_hashes"]
    text_fps: Set[str] = excl_idx["text_fps"]
    before_tok = len(tok_hashes)
    before_txt = len(text_fps)

    for _name, prompt_txt in sorted(prompts.items()):
        text_fps.update(_text_fingerprints(prompt_txt))
        raw_ids = tok_wrap.encode_raw(prompt_txt)
        if raw_ids:
            tok_hashes.update(_exclusion_token_hashes(raw_ids))
        for eff in efforts:
            chat_ids = tok_wrap.encode_messages([{"role": "user", "content": prompt_txt}], effort=eff)
            if chat_ids:
                tok_hashes.update(_exclusion_token_hashes(chat_ids))

    excl_idx["sources"].append(
        {
            "path": "builtin:tools/ei_w4.py::PROMPTS",
            "kind": "w4_prompts",
            "added_token_hashes": len(tok_hashes) - before_tok,
            "added_text_fps": len(text_fps) - before_txt,
        }
    )
    if load_ferro_bench_prompt_texts():
        excl_idx["sources"].append(
            {
                "path": "builtin:tools/ferro_bench.py::PROMPTS",
                "kind": "ferro_bench_prompts",
            }
        )


def _encode_completion_text(tok_wrap: _QADTokenizerWrapper, text: str) -> List[int]:
    """Encode completion text preserving added special tokens like `<|content_thinking|>`."""
    hf_tok = getattr(tok_wrap.inner, "_hf_tok", None)
    if hf_tok is not None and hasattr(hf_tok, "encode"):
        return [int(t) for t in hf_tok.encode(text, add_special_tokens=False)]
    return tok_wrap.encode_raw(text)


def _render_messages_for_generation(
    tok_wrap: _QADTokenizerWrapper,
    messages: Sequence[Dict[str, Any]],
    effort: float,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[int], str]:
    """Render single-turn or multi-turn messages (including tool calls) right before assistant turn.

    Returns `(prompt_token_ids, rendered_text)` so special-token markers can be tracked reliably.
    """
    inner = tok_wrap.inner
    hf_tok = getattr(inner, "_hf_tok", None)
    if hf_tok is not None and hasattr(hf_tok, "apply_chat_template"):
        try:
            kwargs: Dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": False,
                "reasoning_effort": effort,
            }
            if tools:
                kwargs["tools"] = list(tools)
            rendered = str(hf_tok.apply_chat_template(list(messages), **kwargs))
            return [int(t) for t in hf_tok.encode(rendered, add_special_tokens=False)], rendered
        except Exception:
            rendered = tok_wrap._manual_tool_render(messages, tools=tools, effort=effort)
            return [int(t) for t in hf_tok.encode(rendered, add_special_tokens=False)], rendered

    rendered = tok_wrap._manual_tool_render(messages, tools=tools, effort=effort)
    return tok_wrap.encode_raw(rendered), rendered


def _allocate_bucket_counts(num_seqs: int, shares: Mapping[str, float]) -> Dict[str, int]:
    """Allocate `num_seqs` across buckets via largest-remainder rounding matching `shares`."""
    if num_seqs <= 0:
        return {k: 0 for k in shares}
    raw = {k: float(num_seqs) * float(v) for k, v in shares.items()}
    counts = {k: int(raw[k]) for k in shares}
    rem = int(num_seqs) - sum(counts.values())
    order = sorted(shares.keys(), key=lambda k: (raw[k] - counts[k], shares[k]), reverse=True)
    for k in order[: max(0, rem)]:
        counts[k] += 1
    return counts


def _make_agentic_trace_from_code_prompt(prompt_txt: str, idx: int) -> Dict[str, Any]:
    """Wrap a coding/debugging task into a multi-turn Codex-style tool-call trace."""
    mod_name = f"src/module_{idx % 37}.py"
    patch_txt = (
        f"*** Begin Patch\n"
        f"*** Update File: {mod_name}\n"
        f"@@\n"
        f"-def handle(x):\n"
        f"-    return x\n"
        f"+def handle(x):\n"
        f"+    if x is None:\n"
        f"+        raise ValueError('unexpected None')\n"
        f"+    return x\n"
        f"*** End Patch"
    )
    return {
        "tools": _CODEX_TOOL_SCHEMAS,
        "messages": [
            {
                "role": "system",
                "content": "You are a Codex-style software engineering agent. Use read_file, run_shell, and apply_patch to inspect, fix, and verify tasks.",
            },
            {"role": "user", "content": prompt_txt},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": mod_name, "start_line": 1, "end_line": 60},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": f"1: # {mod_name}\n2: def handle(x):\n3:     return x\n",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "apply_patch",
                            "arguments": {"patch": patch_txt},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": f"Patched {mod_name} cleanly (1 hunk applied).",
            },
            {
                "role": "user",
                "content": "Now run the test suite via `run_shell` and verify all edge cases described above.",
            },
        ],
    }


def _extract_v3_bucket_pools(
    bucket_counts: Mapping[str, int],
    seed: int,
    exclude_text_fps: Set[str],
    offline_only: bool = False,
    prompts_jsonl: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build per-bucket prompt pools for `--preset v3` (zero network when `offline_only=True`)."""
    rng = random.Random(seed)
    pools: Dict[str, List[Dict[str, Any]]] = {b: [] for b in V3_BUCKET_ORDER}
    seen_fps: Set[str] = set(exclude_text_fps)

    def _is_excluded(text: str) -> bool:
        t = (text or "").strip()
        if not t:
            return True
        return any(fp in seen_fps for fp in _text_fingerprints(t))

    def _register_text(bucket: str, text: str) -> bool:
        t = (text or "").strip()
        if len(t) < 16 or _is_excluded(t):
            return False
        seen_fps.update(_text_fingerprints(t))
        pools[bucket].append(
            {"bucket": bucket, "messages": [{"role": "user", "content": t}], "tools": None, "text": t}
        )
        return True

    def _register_agentic(entry: Dict[str, Any]) -> bool:
        msgs = entry.get("messages") or []
        joined = "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict))
        if _is_excluded(joined):
            return False
        seen_fps.update(_text_fingerprints(joined))
        pools["agentic_tool"].append(
            {
                "bucket": "agentic_tool",
                "messages": list(msgs),
                "tools": entry.get("tools") or _CODEX_TOOL_SCHEMAS,
                "text": joined,
            }
        )
        return True

    # 1. Optional user-supplied local prompts JSONL.
    if prompts_jsonl and os.path.isfile(prompts_jsonl):
        with open(prompts_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                raw_b = str(obj.get("bucket") or obj.get("domain") or "prose_nonthinking")
                b_map = {
                    "chat_code": "thinking_code",
                    "code": "thinking_code",
                    "raw_code": "thinking_code",
                    "tool_json": "agentic_tool",
                    "tool": "agentic_tool",
                    "agentic": "agentic_tool",
                    "math": "stem_math",
                    "stem": "stem_math",
                    "prose": "prose_nonthinking",
                    "multilingual": "prose_nonthinking",
                }
                bucket = raw_b if raw_b in pools else b_map.get(raw_b, "prose_nonthinking")
                if isinstance(obj.get("messages"), list) and obj["messages"]:
                    joined = "\n".join(str(m.get("content") or "") for m in obj["messages"] if isinstance(m, dict))
                    if not _is_excluded(joined):
                        seen_fps.update(_text_fingerprints(joined))
                        pools[bucket].append(
                            {
                                "bucket": bucket,
                                "messages": list(obj["messages"]),
                                "tools": obj.get("tools"),
                                "text": joined,
                            }
                        )
                else:
                    ptxt = str(obj.get("prompt") or obj.get("text") or "")
                    if bucket == "agentic_tool" and obj.get("tools"):
                        _register_agentic(
                            {
                                "messages": [{"role": "user", "content": ptxt}],
                                "tools": obj.get("tools"),
                            }
                        )
                    else:
                        _register_text(bucket, ptxt)

    # 2. Online public HF datasets (strictly `token=False`) when not offline_only.
    if not offline_only:
        try:
            from datasets import load_dataset  # type: ignore

            hf_sources = [
                ("thinking_code", "sahil2801/CodeAlpaca-20k", None, "train", "instruction"),
                ("stem_math", "openai/gsm8k", "main", "train", "question"),
                ("prose_nonthinking", "HuggingFaceTB/smoltalk", "everyday-conversations", "train", "messages"),
                ("prose_nonthinking", "yahma/alpaca-cleaned", None, "train", "instruction"),
            ]
            for bucket, repo, cfg_name, split, field in hf_sources:
                need = max(bucket_counts.get(bucket, 0) * 2, 64)
                if bucket == "thinking_code":
                    need += max(bucket_counts.get("agentic_tool", 0), 32)
                if len(pools[bucket]) >= need:
                    continue
                try:
                    ds = (
                        load_dataset(repo, cfg_name, split=split, streaming=True, token=False)
                        if cfg_name
                        else load_dataset(repo, split=split, streaming=True, token=False)
                    )
                    added = 0
                    for row in ds:
                        if len(pools[bucket]) >= need or added >= need:
                            break
                        if field == "messages":
                            msgs = row.get("messages") or []
                            u = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")
                            if _register_text(bucket, u):
                                added += 1
                        else:
                            txt = str(row.get(field) or "").strip()
                            inp = str(row.get("input") or "").strip()
                            if inp:
                                txt = f"{txt}\n\n{inp}"
                            if _register_text(bucket, txt):
                                added += 1
                except Exception as exc:
                    print(f"[gen-rollouts-server] note: skipped {repo}: {exc}", flush=True)

            # Synthesize additional diverse agentic multi-turn traces from excess code prompts if needed.
            need_ag = bucket_counts.get("agentic_tool", 0)
            if len(pools["agentic_tool"]) < need_ag and len(pools["thinking_code"]) > bucket_counts.get("thinking_code", 0):
                extra_code = pools["thinking_code"][bucket_counts.get("thinking_code", 0) :]
                for idx_c, item in enumerate(extra_code):
                    if len(pools["agentic_tool"]) >= need_ag:
                        break
                    _register_agentic(_make_agentic_trace_from_code_prompt(item["text"], idx_c))
        except ImportError:
            pass

    # 3. Built-in clean-room seeds guarantee offline operation for every bucket.
    for txt in _V3_THINKING_CODE_SEEDS:
        _register_text("thinking_code", txt)
    for ag in _V3_AGENTIC_TOOL_SEEDS:
        _register_agentic(ag)
    for txt in _V3_STEM_MATH_SEEDS:
        _register_text("stem_math", txt)
    for txt in _V3_PROSE_NONTHINKING_SEEDS:
        _register_text("prose_nonthinking", txt)

    for b in V3_BUCKET_ORDER:
        rng.shuffle(pools[b])
    return pools


def _load_raw_code_prompts(
    tok_wrap: _QADTokenizerWrapper,
    count: int,
    raw_code_jsonl: Optional[str],
    seed: int,
    exclude_fps: Set[str],
    prefix_tokens: int = 192,
    offline_only: bool = False,
) -> List[List[int]]:
    """Collect tokenized `raw_code` prefix prompts from local JSONL, public HF (`token=False`), or snippets."""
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
    retries: int = 10,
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
                time.sleep(min(8.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"POST {url} failed after {retries} attempts: {last_exc}")


def _deduplicate_records(records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Deduplicate records by `sha256` preserving order -> `(unique_records, removed_count)`."""
    deduped: List[Dict[str, Any]] = []
    seen_shas: Set[str] = set()
    removed = 0
    for rec in records:
        sha = str(rec.get("sha256") or "")
        if sha and sha in seen_shas:
            removed += 1
            continue
        if sha:
            seen_shas.add(sha)
        deduped.append(rec)
    return deduped, removed


def _build_rollout_manifest(
    records: Sequence[Dict[str, Any]],
    out_jsonl: str,
    dev_out: Optional[str],
    train_rows: Sequence[Dict[str, Any]],
    dev_rows: Sequence[Dict[str, Any]],
    excl_sources: Sequence[Dict[str, Any]],
    skipped_excluded: int,
    dedup_removed: int,
    elapsed_sec: float,
    seed: int,
    preset: str = "v2",
    offline_only: bool = False,
) -> Dict[str, Any]:
    dom_counts: Dict[str, int] = Counter()
    dom_toks: Dict[str, int] = Counter()
    bucket_counts: Dict[str, int] = Counter()
    bucket_toks: Dict[str, int] = Counter()
    train_bucket_counts: Dict[str, int] = Counter()
    dev_bucket_counts: Dict[str, int] = Counter()
    eff_counts: Dict[str, int] = Counter()
    spec_counts: Dict[str, int] = {name: 0 for name in INKLING_SPECIAL_TOKENS}
    spec_by_id = {tid: name for name, tid in INKLING_SPECIAL_TOKENS.items()}
    thinking_tid = INKLING_SPECIAL_TOKENS["<|content_thinking|>"]
    tool_json_tid = INKLING_SPECIAL_TOKENS["<|content_invoke_tool_json|>"]
    tool_text_tid = INKLING_SPECIAL_TOKENS["<|content_invoke_tool_text|>"]

    total_tokens = 0
    gen_tokens = 0
    thinking_seqs = 0
    tool_call_seqs = 0

    for r in records:
        ids = r["input_ids"]
        total_tokens += len(ids)
        gen_tokens += int(r.get("gen_len", 0))
        dom = str(r.get("domain", "prose"))
        bkt = str(r.get("bucket", dom))
        dom_counts[dom] += 1
        dom_toks[dom] += len(ids)
        bucket_counts[bkt] += 1
        bucket_toks[bkt] += len(ids)
        eff = r.get("effort")
        eff_key = "none_raw" if eff is None else f"{float(eff):.2f}"
        eff_counts[eff_key] += 1

        has_think = bool(r.get("has_thinking")) or (thinking_tid in ids)
        if has_think:
            thinking_seqs += 1
        has_tool = bool(r.get("has_tool_call")) or (tool_json_tid in ids) or (tool_text_tid in ids)
        if has_tool:
            tool_call_seqs += 1

        for tid in ids:
            sname = spec_by_id.get(int(tid))
            if sname is not None:
                spec_counts[sname] += 1

    for r in train_rows:
        train_bucket_counts[str(r.get("bucket", r.get("domain", "prose")))] += 1
    for r in dev_rows:
        dev_bucket_counts[str(r.get("bucket", r.get("domain", "prose")))] += 1

    n_seqs = len(records)
    non_thinking_seqs = max(0, n_seqs - thinking_seqs)
    denom_seqs = float(max(n_seqs, 1))
    denom_toks = float(max(total_tokens, 1))

    buckets_report: Dict[str, Any] = {}
    for b in sorted(bucket_counts):
        entry: Dict[str, Any] = {
            "seqs": int(bucket_counts[b]),
            "seq_pct": round(100.0 * float(bucket_counts[b]) / denom_seqs, 2),
            "tokens": int(bucket_toks[b]),
            "token_pct": round(100.0 * float(bucket_toks[b]) / denom_toks, 2),
        }
        if preset == "v3" and b in V3_BUCKET_SHARES:
            entry["target_share_pct"] = round(100.0 * V3_BUCKET_SHARES[b], 2)
        elif preset == "qwen4-60-40" and b in QWEN4_60_40_BUCKET_SHARES:
            entry["target_share_pct"] = round(100.0 * QWEN4_60_40_BUCKET_SHARES[b], 2)
        buckets_report[b] = entry

    return {
        "preset": preset,
        "offline_only": bool(offline_only),
        "seed": int(seed),
        "out_path": os.path.abspath(out_jsonl),
        "dev_out_path": os.path.abspath(dev_out) if dev_out else None,
        "num_seqs": n_seqs,
        "train_seqs": len(train_rows),
        "dev_seqs": len(dev_rows),
        "total_tokens": total_tokens,
        "gen_tokens": gen_tokens,
        "mean_len": (float(total_tokens) / float(n_seqs)) if n_seqs else 0.0,
        "thinking_seqs": thinking_seqs,
        "thinking_seq_pct": round(100.0 * float(thinking_seqs) / denom_seqs, 2),
        "non_thinking_seqs": non_thinking_seqs,
        "non_thinking_seq_pct": round(100.0 * float(non_thinking_seqs) / denom_seqs, 2),
        "tool_call_seqs": tool_call_seqs,
        "tool_call_seq_pct": round(100.0 * float(tool_call_seqs) / denom_seqs, 2),
        "dedup_removed_count": int(dedup_removed),
        "special_token_counts": spec_counts,
        "buckets": buckets_report,
        "train_buckets": dict(sorted(train_bucket_counts.items())),
        "dev_buckets": dict(sorted(dev_bucket_counts.items())),
        "domains": {
            d: {"seqs": int(dom_counts[d]), "tokens": int(dom_toks[d])}
            for d in sorted(dom_counts)
        },
        "efforts": dict(sorted(eff_counts.items())),
        "disjoint_verified": True,
        "split_disjoint_verified": True,
        "skipped_excluded_count": int(skipped_excluded),
        "excluded_sources": list(excl_sources),
        "elapsed_sec": float(elapsed_sec),
    }


def _stratified_train_dev_split(
    records: Sequence[Dict[str, Any]],
    dev_seqs: int,
    seed: int,
    stratify_key: str = "bucket",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Deduplicate by SHA-256 and split stratified by `stratify_key` into disjoint train & dev lists."""
    rng = random.Random(seed + 17)
    deduped, removed = _deduplicate_records(records)

    by_grp: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, rec in enumerate(deduped):
        grp = str(rec.get(stratify_key) or rec.get("domain") or "prose")
        by_grp[grp].append((idx, rec))

    n_total = len(deduped)
    target_dev = min(int(dev_seqs), max(0, n_total - 1))
    dev_indices: Set[int] = set()
    if target_dev > 0:
        quotas: Dict[str, int] = {}
        assigned = 0
        for grp in sorted(by_grp):
            q = (len(by_grp[grp]) * target_dev) // n_total
            quotas[grp] = q
            assigned += q
        rem = target_dev - assigned
        if rem > 0:
            by_rem = sorted(
                by_grp.keys(),
                key=lambda g: ((len(by_grp[g]) * target_dev) % n_total, len(by_grp[g])),
                reverse=True,
            )
            for grp in by_rem:
                if rem <= 0:
                    break
                if quotas[grp] < len(by_grp[grp]):
                    quotas[grp] += 1
                    rem -= 1
        for grp, pool in by_grp.items():
            shuffled = list(pool)
            rng.shuffle(shuffled)
            for idx, _rec in shuffled[: quotas.get(grp, 0)]:
                dev_indices.add(idx)

    dev_rows = [deduped[i] for i in range(n_total) if i in dev_indices]
    train_rows = [deduped[i] for i in range(n_total) if i not in dev_indices]
    rng.shuffle(dev_rows)
    rng.shuffle(train_rows)

    train_shas = {r.get("sha256") for r in train_rows if r.get("sha256")}
    dev_shas = {r.get("sha256") for r in dev_rows if r.get("sha256")}
    if not train_shas.isdisjoint(dev_shas):
        raise RuntimeError("train/dev stratified split SHA-256 overlap detected")
    return train_rows, dev_rows, removed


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
    preset: str = "v2",
    offline_only: bool = False,
    exclude_w4: Optional[bool] = None,
    greedy_frac: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate resumable, SHA-256 disjoint on-policy rollouts via `/v1/completions`."""
    t0 = time.monotonic()
    preset_norm = str(preset or "v2").lower()
    if preset_norm not in ("v2", "v3", "qwen4-60-40"):
        raise ValueError(f"unsupported rollout preset={preset!r} (expected 'v2', 'v3', or 'qwen4-60-40')")

    is_qwen4 = preset_norm == "qwen4-60-40"
    eff_offline = bool(offline_only or allow_fallback_tokenizer)
    eff_excl_w4 = (preset_norm in ("v3", "qwen4-60-40")) if exclude_w4 is None else bool(exclude_w4)

    base = server_url.rstrip("/")
    completions_url = base if base.endswith("/v1/completions") else f"{base}/v1/completions"

    qwen4_tok: Any = None
    if is_qwen4:
        from .qwen4_prep_corpus import Qwen4TokenizerAdapter, _FallbackQwen4Tokenizer, _sanitize_raw_text

        qwen4_tok = (
            _FallbackQwen4Tokenizer(vocab_size=fallback_vocab_size)
            if allow_fallback_tokenizer
            else Qwen4TokenizerAdapter(model_dir)
        )
        tok_inner: Any = _FallbackByteTokenizer(vocab_size=fallback_vocab_size)
        tok_wrap = _QADTokenizerWrapper(tok_inner)
    elif allow_fallback_tokenizer:
        tok_inner = _FallbackByteTokenizer(vocab_size=fallback_vocab_size)
        tok_wrap = _QADTokenizerWrapper(tok_inner)
    else:
        tok_inner = _InklingTokenizerAdapter(model_dir)
        tok_wrap = _QADTokenizerWrapper(tok_inner)

    excl_idx = load_exclusion_index(exclude_paths, tok=tok_wrap, efforts=efforts)
    if eff_excl_w4:
        _augment_exclusion_with_w4(excl_idx, tok_wrap, efforts=efforts)
        if is_qwen4 and qwen4_tok is not None:
            for _nm, ptxt in sorted({**load_w4_prompt_texts(), **load_ferro_bench_prompt_texts()}.items()):
                for q_eff in ("off", "low", "high"):
                    q_ids = qwen4_tok.encode_messages(
                        [{"role": "user", "content": ptxt}], effort=q_eff, add_generation_prompt=True
                    )
                    if q_ids:
                        excl_idx["token_hashes"].update(_exclusion_token_hashes(q_ids))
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

    # Spec tuple: (prompt_idx, domain, bucket, effort, prompt_ids, temp, prompt_has_tool, prompt_has_think)
    specs: List[Tuple[int, str, str, Optional[float], List[int], float, bool, bool]] = []
    skipped_excluded = 0

    if preset_norm == "qwen4-60-40":
        assert qwen4_tok is not None
        bucket_targets = _allocate_bucket_counts(int(num_seqs), QWEN4_60_40_BUCKET_SHARES)
        # Reuse v3 prompt pool extractor for code/math/prose/agentic + structured/JSON seeds.
        v3_proxy_targets = {
            "thinking_code": bucket_targets["nt_code"] + bucket_targets["think_code"],
            "agentic_tool": bucket_targets["think_agentic_tool"],
            "stem_math": bucket_targets["think_math"],
            "prose_nonthinking": bucket_targets["nt_prose_chat"] + bucket_targets["nt_structured_json"],
        }
        v3_pools = _extract_v3_bucket_pools(
            v3_proxy_targets,
            seed=seed,
            exclude_text_fps=excl_text_fps,
            offline_only=eff_offline,
            prompts_jsonl=prompts_jsonl,
        )
        struct_pool = [
            {"messages": [{"role": "user", "content": _sanitize_raw_text(s)}]}
            for s in _QWEN4_STRUCTURED_JSON_SEEDS
            if not any(fp in excl_text_fps for fp in _text_fingerprints(s))
        ]
        # Supplement structured pool with prose_nonthinking tail items if available.
        if len(v3_pools["prose_nonthinking"]) > 4:
            struct_pool = struct_pool + v3_pools["prose_nonthinking"][1::2]
        q4_pools: Dict[str, List[Dict[str, Any]]] = {
            "nt_prose_chat": v3_pools["prose_nonthinking"],
            "nt_structured_json": struct_pool or v3_pools["prose_nonthinking"],
            "nt_code": v3_pools["thinking_code"][0::2] or v3_pools["thinking_code"],
            "think_code": v3_pools["thinking_code"][1::2] or v3_pools["thinking_code"],
            "think_math": v3_pools["stem_math"],
            "think_agentic_tool": v3_pools["agentic_tool"],
        }
        g_frac = 0.20 if greedy_frac is None else max(0.0, min(1.0, float(greedy_frac)))
        p_idx = 0
        for bucket in QWEN4_60_40_BUCKET_ORDER:
            pool = q4_pools[bucket]
            target_n = bucket_targets[bucket]
            if not pool or target_n <= 0:
                continue
            added_b = 0
            cursor_b = 0
            max_attempts = max(target_n * 3, len(pool) + target_n)
            while added_b < target_n and cursor_b < max_attempts:
                item = pool[cursor_b % len(pool)]
                cursor_b += 1
                clean_msgs = [
                    {**m, "content": _sanitize_raw_text(str(m.get("content", "")))}
                    for m in item["messages"]
                    if isinstance(m, dict)
                ]
                is_think = bucket.startswith("think_")
                if not is_think:
                    q_eff = "off"
                    eff_num = 0.0
                    dom = (
                        "prose"
                        if bucket == "nt_prose_chat"
                        else ("structured_json" if bucket == "nt_structured_json" else "code_direct")
                    )
                else:
                    q_eff = "high" if (added_b % 2 == 0) else "low"
                    eff_num = 0.99 if q_eff == "high" else 0.5
                    dom = (
                        "chat_code"
                        if bucket == "think_code"
                        else ("math" if bucket == "think_math" else "tool_json")
                    )
                pids = qwen4_tok.encode_messages(
                    clean_msgs,
                    effort=q_eff,
                    tools=item.get("tools"),
                    add_generation_prompt=True,
                )
                if len(pids) >= max_seq_len - 16:
                    pids = pids[: max_seq_len - 16]
                if any(h in excl_tok_hashes for h in _prefix_token_hashes(pids)):
                    skipped_excluded += 1
                    continue
                is_greedy = (g_frac > 0.0) and ((added_b % max(1, int(round(1.0 / g_frac)))) == 0)
                temp = 0.0 if is_greedy else float(temperature)
                p_has_tool = bool(item.get("tools")) or any("<tool_call>" in str(m.get("content", "")) for m in clean_msgs)
                specs.append((p_idx, dom, bucket, eff_num, pids, temp, p_has_tool, is_think))
                p_idx += 1
                added_b += 1
    elif preset_norm == "v3":
        bucket_targets = _allocate_bucket_counts(int(num_seqs), V3_BUCKET_SHARES)
        bucket_pools = _extract_v3_bucket_pools(
            bucket_targets,
            seed=seed,
            exclude_text_fps=excl_text_fps,
            offline_only=eff_offline,
            prompts_jsonl=prompts_jsonl,
        )
        g_frac = 0.20 if greedy_frac is None else max(0.0, min(1.0, float(greedy_frac)))
        p_idx = 0
        for bucket in V3_BUCKET_ORDER:
            pool = bucket_pools[bucket]
            target_n = bucket_targets[bucket]
            if not pool or target_n <= 0:
                continue
            added_b = 0
            cursor_b = 0
            max_attempts = max(target_n * 3, len(pool) + target_n)
            while added_b < target_n and cursor_b < max_attempts:
                item = pool[cursor_b % len(pool)]
                cursor_b += 1
                if bucket == "thinking_code":
                    eff = 0.99 if (added_b % 2 == 0) else 0.75
                    dom = "chat_code"
                elif bucket == "agentic_tool":
                    eff = (0.99, 0.75, 0.5)[added_b % 3]
                    dom = "tool_json"
                elif bucket == "stem_math":
                    eff = 0.99 if (added_b % 2 == 0) else 0.75
                    dom = "math"
                else:
                    eff = 0.0
                    dom = "prose"

                pids, rendered_txt = _render_messages_for_generation(
                    tok_wrap,
                    item["messages"],
                    effort=eff,
                    tools=item.get("tools"),
                )
                if len(pids) >= max_seq_len - 16:
                    pids = pids[: max_seq_len - 16]
                if any(h in excl_tok_hashes for h in _prefix_token_hashes(pids)):
                    skipped_excluded += 1
                    continue

                is_greedy = (g_frac > 0.0) and ((added_b % max(1, int(round(1.0 / g_frac)))) == 0)
                temp = 0.0 if is_greedy else float(temperature)
                p_has_tool = (
                    "<|content_invoke_tool_json|>" in rendered_txt
                    or "<|content_invoke_tool_text|>" in rendered_txt
                    or INKLING_SPECIAL_TOKENS["<|content_invoke_tool_json|>"] in pids
                    or INKLING_SPECIAL_TOKENS["<|content_invoke_tool_text|>"] in pids
                )
                p_has_think = (
                    "<|content_thinking|>" in rendered_txt
                    or INKLING_SPECIAL_TOKENS["<|content_thinking|>"] in pids
                )
                specs.append((p_idx, dom, bucket, float(eff), pids, temp, p_has_tool, p_has_think))
                p_idx += 1
                added_b += 1
    else:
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
        elif eff_offline:
            prompt_pool = [
                (dom, txt, tls)
                for dom, txt, tls in _SEED_PROMPTS
                if not any(fp in excl_text_fps for fp in _text_fingerprints(txt))
            ]
        else:
            prompt_pool = _extract_prompt_pool_from_hf(
                max(n_chat * 2, 64), seed=seed, exclude_text_fps=excl_text_fps
            )

        if not prompt_pool and n_chat > 0:
            prompt_pool = list(_SEED_PROMPTS)

        eff_list = list(efforts) if efforts else [0.5]
        nonzero_eff = [e for e in eff_list if e > 0.0] or eff_list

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
            p_has_tool = INKLING_SPECIAL_TOKENS["<|content_invoke_tool_json|>"] in pids
            p_has_think = INKLING_SPECIAL_TOKENS["<|content_thinking|>"] in pids
            specs.append((i, dom, dom, float(eff), pids, temp, p_has_tool, p_has_think))

        raw_prompts = _load_raw_code_prompts(
            tok_wrap,
            n_raw,
            raw_code_jsonl,
            seed=seed,
            exclude_fps=excl_text_fps,
            offline_only=eff_offline,
        )
        for j, rpids in enumerate(raw_prompts):
            p_idx = n_chat + j
            pids = rpids[: max_seq_len - 16]
            if any(h in excl_tok_hashes for h in _prefix_token_hashes(pids)):
                skipped_excluded += 1
                continue
            temp = 0.0 if (p_idx % 2 == 0) else float(temperature)
            specs.append((p_idx, "raw_code", "raw_code", None, pids, temp, False, False))

    pending = [sp for sp in specs if sp[0] not in existing_by_idx]

    abs_out = os.path.abspath(out_jsonl)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    write_lock = threading.Lock()
    completed_records: List[Dict[str, Any]] = [existing_by_idx[k] for k in sorted(existing_by_idx)]

    if pending:
        with open(abs_out, "a", encoding="utf-8") as fout:

            def _worker(
                sp: Tuple[int, str, str, Optional[float], List[int], float, bool, bool],
            ) -> Optional[Dict[str, Any]]:
                p_idx, dom, bucket, eff, pids, temp, p_has_tool, p_has_think = sp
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
                if is_qwen4 and qwen4_tok is not None:
                    gids = qwen4_tok.encode_text(txt)
                    full_ids = (pids + gids)[:max_seq_len]
                    if any(h in excl_tok_hashes for h in _prefix_token_hashes(full_ids)):
                        return None
                    seq_sha = _prefix_token_hashes(full_ids)[0]
                    has_think = p_has_think or ("<think>" in txt and "</think>" in txt)
                    has_tool = p_has_tool or ("<tool_call>" in txt)
                else:
                    gids = _encode_completion_text(tok_wrap, txt)
                    full_ids = (pids + gids)[:max_seq_len]
                    if any(h in excl_tok_hashes for h in _prefix_token_hashes(full_ids)):
                        return None
                    seq_sha = _prefix_token_hashes(full_ids)[0]
                    has_think = (
                        p_has_think
                        or (INKLING_SPECIAL_TOKENS["<|content_thinking|>"] in full_ids)
                        or ("<|content_thinking|>" in txt)
                    )
                    has_tool = (
                        p_has_tool
                        or (INKLING_SPECIAL_TOKENS["<|content_invoke_tool_json|>"] in full_ids)
                        or (INKLING_SPECIAL_TOKENS["<|content_invoke_tool_text|>"] in full_ids)
                        or ("<|content_invoke_tool_json|>" in txt)
                        or ("<|content_invoke_tool_text|>" in txt)
                    )
                return {
                    "prompt_idx": int(p_idx),
                    "input_ids": full_ids,
                    "prompt_len": len(pids),
                    "gen_len": max(0, len(full_ids) - len(pids)),
                    "domain": dom,
                    "bucket": bucket,
                    "effort": eff,
                    "temperature": float(temp),
                    "has_thinking": bool(has_think),
                    "has_tool_call": bool(has_tool),
                    "sha256": seq_sha,
                    "source": "hivengine_on_policy",
                }

            done_cnt = len(completed_records)
            total_target = len(pending) + done_cnt
            max_in_flight = max(1, int(concurrency)) * 2
            pending_iter = iter(pending)
            pool = ThreadPoolExecutor(max_workers=max(1, int(concurrency)))
            in_flight: Set[Any] = set()
            try:
                for _ in range(max_in_flight):
                    nxt = next(pending_iter, None)
                    if nxt is None:
                        break
                    in_flight.add(pool.submit(_worker, nxt))
                while in_flight:
                    done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        rec = fut.result()
                        if rec is None:
                            with write_lock:
                                skipped_excluded += 1
                        else:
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
                        nxt = next(pending_iter, None)
                        if nxt is not None:
                            in_flight.add(pool.submit(_worker, nxt))
                pool.shutdown(wait=True)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    completed_records.sort(key=lambda r: int(r.get("prompt_idx", 0)))
    train_rows: List[Dict[str, Any]]
    dev_rows: List[Dict[str, Any]]
    if dev_out and int(dev_seqs) > 0 and len(completed_records) > 1:
        train_rows, dev_rows, dedup_removed = _stratified_train_dev_split(
            completed_records, dev_seqs=int(dev_seqs), seed=seed, stratify_key="bucket"
        )
        _write_jsonl_atomic(abs_out, train_rows)
        _write_jsonl_atomic(dev_out, dev_rows)
        manifest_records: List[Dict[str, Any]] = list(train_rows) + list(dev_rows)
    else:
        deduped, dedup_removed = _deduplicate_records(completed_records)
        if dedup_removed > 0:
            _write_jsonl_atomic(abs_out, deduped)
        train_rows = deduped
        dev_rows = []
        manifest_records = deduped

    manifest = _build_rollout_manifest(
        records=manifest_records,
        out_jsonl=abs_out,
        dev_out=dev_out if dev_rows else None,
        train_rows=train_rows,
        dev_rows=dev_rows,
        excl_sources=excl_idx["sources"],
        skipped_excluded=skipped_excluded,
        dedup_removed=dedup_removed,
        elapsed_sec=time.monotonic() - t0,
        seed=seed,
        preset=preset_norm,
        offline_only=eff_offline,
    )
    if manifest_out:
        abs_m = os.path.abspath(manifest_out)
        os.makedirs(os.path.dirname(abs_m), exist_ok=True)
        with open(abs_m, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
    return manifest
