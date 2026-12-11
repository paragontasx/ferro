from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.fqp.corpus import (
    OfficialTokenizerAdapter,
    OfflineTestTokenizer,
    TokenizerSpec,
    _pack_domain_windows,
    build_fqp_corpus_v1,
    validate_and_normalize_item,
)
from tools.fqp.on_policy import blend_on_policy_into_calib, collect_on_policy_completions


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _MockChatHandler(BaseHTTPRequestHandler):
    seen_efforts: List[Any] = []

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        req = json.loads(raw.decode("utf-8"))
        eff = req.get("reasoning_effort")
        _MockChatHandler.seen_efforts.append(eff)
        user_txt = " ".join(str(m.get("content", "")) for m in (req.get("messages") or []))
        digest = hashlib.sha256(user_txt.encode("utf-8")).hexdigest()[:12]
        words = [f"tok_{digest}_{i}" for i in range(96)]
        msg_obj: Dict[str, Any] = {"role": "assistant"}
        if eff == "off":
            msg_obj["content"] = "On-policy nonthinking: " + " ".join(words)
        elif req.get("tools"):
            msg_obj["reasoning_content"] = " ".join(f"think_{digest}_{i}" for i in range(40))
            msg_obj["content"] = "On-policy tool call: " + " ".join(words[:56])
            msg_obj["tool_calls"] = [
                {"type": "function", "function": {"name": "calc", "arguments": {"x": digest}}}
            ]
        elif len(_MockChatHandler.seen_efforts) % 2 == 0:
            # Test `reasoning` fallback and reasoning-only completion preservation.
            msg_obj["reasoning"] = " ".join(f"think_{digest}_{i}" for i in range(96))
            msg_obj["content"] = ""
        else:
            msg_obj["reasoning_content"] = " ".join(f"think_{digest}_{i}" for i in range(48))
            msg_obj["content"] = "On-policy completion: " + " ".join(words[:48])
        reply = {
            "id": f"chatcmpl-{digest}",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
        }
        body = json.dumps(reply).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestOnPolicyV1(unittest.TestCase):
    def test_collect_and_blend_preserves_immutable_splits_and_disjointness(self) -> None:
        spec = TokenizerSpec.for_family("qwen4")
        tok = OfflineTestTokenizer(eos_token_id=248044)
        domains = ("chat", "code", "math", "prose", "tool")
        base_items = []
        for d in domains:
            for i in range(25):
                if d == "prose":
                    sents = [
                        f"In chapter {i} section {k}, traveler p{i}s{k} crossed bridge b{i}s{k} toward town t{i}s{k} before dusk d{i}s{k}."
                        for k in range(10)
                    ]
                    base_items.append(
                        {
                            "domain": "prose",
                            "effort": "raw",
                            "raw_continuation": True,
                            "text": " ".join(sents),
                        }
                    )
                elif d == "tool":
                    base_items.append(
                        {
                            "domain": "tool",
                            "effort": "high",
                            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}],
                            "messages": [
                                {"role": "user", "content": f"Base tool prompt {i} " + " ".join(f"qt_{i}_{k}" for k in range(35))},
                                {"role": "assistant", "content": f"Base tool answer {i} " + " ".join(f"at_{i}_{k}" for k in range(85))},
                            ],
                        }
                    )
                else:
                    base_items.append(
                        {
                            "domain": d,
                            "effort": "high",
                            "messages": [
                                {"role": "user", "content": f"Base {d} prompt {i} " + " ".join(f"q{d}_{i}_{k}" for k in range(35))},
                                {"role": "assistant", "content": f"Base {d} answer {i} " + " ".join(f"a{d}_{i}_{k}" for k in range(85))},
                            ],
                        }
                    )

        prompt_pool = []
        for d in ("chat", "code", "math", "tool"):
            for i in range(15):
                row_p: Dict[str, Any] = {
                    "domain": d,
                    "messages": [
                        {"role": "user", "content": f"Fresh {d} prompt {i} " + " ".join(f"fp{d}{i}_{k}" for k in range(24))},
                        {"role": "assistant", "content": "placeholder"},
                    ],
                }
                if d == "tool":
                    row_p["tools"] = [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
                prompt_pool.append(row_p)

        _MockChatHandler.seen_efforts = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockChatHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                cdir = Path(td) / "corpus"
                build_fqp_corpus_v1(
                    items=base_items,
                    tokenizer=tok,
                    out_dir=cdir,
                    model_name="qwen4-test",
                    spec=spec,
                    calib_seqs=25,
                    val_seqs=5,
                    sealed_seqs=10,
                    sealed_g1_seqs=5,
                    seq_len=96,
                    raw_warmup_tokens=16,
                    min_scored_tokens=16,
                    min_on_policy_frac=0.0,
                )
                pre_val_sha = _file_sha(cdir / "val_64.jsonl" if (cdir / "val_64.jsonl").exists() else cdir / "val_5.jsonl")
                pre_sealed_sha = _file_sha(cdir / "sealed_10.jsonl")
                pre_g1_sha = _file_sha(cdir / "sealed_5.jsonl")

                raw_out = Path(td) / "on_policy_raw.jsonl"
                base_url = f"http://127.0.0.1:{server.server_port}"
                col1 = collect_on_policy_completions(
                    base_url=base_url,
                    model="mock-qwen4",
                    out_raw_jsonl=raw_out,
                    corpus_dir=cdir,
                    target_per_domain=2,
                    oversample_factor=1.5,
                    concurrency=2,
                    prompts_items=prompt_pool,
                    forbidden_markers=spec.forbidden_literal_markers,
                )
                self.assertEqual(col1["errors"], 0)
                for d in ("chat", "code", "math", "tool"):
                    self.assertGreaterEqual(col1["counts"][d], 2)

                # Calling again is crash-resumable (0 new requests needed).
                col2 = collect_on_policy_completions(
                    base_url=base_url,
                    model="mock-qwen4",
                    out_raw_jsonl=raw_out,
                    corpus_dir=cdir,
                    target_per_domain=2,
                    oversample_factor=1.5,
                    concurrency=2,
                    prompts_items=prompt_pool,
                    forbidden_markers=spec.forbidden_literal_markers,
                )
                self.assertEqual(col2["newly_collected"], 0)

                blend = blend_on_policy_into_calib(
                    corpus_dir=cdir,
                    on_policy_raw_jsonl=raw_out,
                    tokenizer=tok,
                    spec=spec,
                    target_per_domain=2,
                    raw_warmup_tokens=16,
                    min_scored_tokens=16,
                    min_on_policy_frac=0.20,
                )
                self.assertTrue(blend["immutable_splits_verified"])
                self.assertGreaterEqual(blend["on_policy_frac"], 0.20)
                self.assertEqual(blend["on_policy_seqs"], 8)
                self.assertGreater(blend["on_policy_think_rows"], 0)
                self.assertGreater(blend["on_policy_think_frac"], 0.0)
                self.assertGreaterEqual(len(set(_MockChatHandler.seen_efforts)), 2)

                raw_rows = [json.loads(l) for l in raw_out.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertTrue(
                    any(
                        str(m.get("reasoning_content") or "").strip()
                        for r in raw_rows
                        for m in r["messages"]
                        if m.get("role") == "assistant"
                    )
                )

                man = json.loads((cdir / "dataset_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(man["calib"]["on_policy_seqs"], 8)
                self.assertGreaterEqual(man["calib"]["on_policy_frac"], 0.20)
                self.assertEqual(_file_sha(cdir / "val_5.jsonl"), pre_val_sha)
                self.assertEqual(_file_sha(cdir / "sealed_10.jsonl"), pre_sealed_sha)
                self.assertEqual(_file_sha(cdir / "sealed_5.jsonl"), pre_g1_sha)
        finally:
            server.shutdown()
            server.server_close()

    def test_pack_domain_windows_preserves_on_policy_effort_and_never_merges_mismatched_efforts(self) -> None:
        spec = TokenizerSpec.for_family("qwen4")
        tok = OfflineTestTokenizer(eos_token_id=248044)
        # Validate reasoning_content + reasoning-only preservation.
        norm_rc, reason = validate_and_normalize_item(
            {
                "domain": "math",
                "effort": "xhigh",
                "on_policy": True,
                "messages": [
                    {"role": "user", "content": "Solve x+1=2"},
                    {"role": "assistant", "reasoning": "x = 2 - 1 = 1", "content": ""},
                ],
            },
            spec.forbidden_literal_markers,
        )
        self.assertIsNone(reason)
        assert norm_rc is not None
        self.assertEqual(norm_rc["effort"], "xhigh")
        self.assertEqual(norm_rc["messages"][1]["reasoning_content"], "x = 2 - 1 = 1")

        # Short on-policy items with distinct efforts (`high` vs `off`) must stay in separate effort buffers.
        pool = []
        for eff, idx in (("high", 1), ("off", 2), ("high", 3), ("off", 4)):
            item = {
                "domain": "chat",
                "effort": eff,
                "on_policy": True,
                "messages": [
                    {"role": "user", "content": " ".join(f"u_{eff}_{idx}_{k}" for k in range(25))},
                    {
                        "role": "assistant",
                        "reasoning_content": (" ".join(f"r_{eff}_{idx}_{k}" for k in range(20)) if eff == "high" else ""),
                        "content": " ".join(f"c_{eff}_{idx}_{k}" for k in range(30)),
                    },
                ],
            }
            n_it, _ = validate_and_normalize_item(item, spec.forbidden_literal_markers)
            assert n_it is not None
            pool.append((n_it, f"src_{eff}_{idx}"))

        recs = _pack_domain_windows(
            pool,
            tok,
            spec,
            domain="chat",
            target_seqs=4,
            seq_len=96,
            raw_warmup_tokens=16,
            min_scored_tokens=16,
            start_idx=0,
            forbidden_hashes=set(),
            forbidden_sources=set(),
        )
        self.assertGreaterEqual(len(recs), 2)
        seen_effs = {r["effort"] for r in recs}
        self.assertEqual(seen_effs, {"high", "off"})

    def test_real_qwen4_template_thinking_and_effort_alignment(self) -> None:
        qwen4_dir = Path("/Volumes/bulk/models/Qwen4/qwen4-35b-a3b-bf16")
        if not qwen4_dir.is_dir():
            self.skipTest("Local Qwen4 BF16 directory unavailable")
        try:
            spec = TokenizerSpec.for_family("qwen4")
            tok = OfficialTokenizerAdapter(str(qwen4_dir), spec)
        except Exception as exc:
            self.skipTest(f"Official Qwen4 tokenizer unavailable in current Python env: {exc}")

        self.assertIn(tok.template_engine, ("native_hf", "official_jinja"))
        if tok._hf_tok is not None:
            think_o = int(tok._hf_tok.convert_tokens_to_ids("<think>"))
            think_c = int(tok._hf_tok.convert_tokens_to_ids("</think>"))
        else:
            assert tok._compat_tok is not None
            think_o = int(tok._compat_tok.token_to_id("<think>"))
            think_c = int(tok._compat_tok.token_to_id("</think>"))
        self.assertGreaterEqual(think_o, 0)
        self.assertGreaterEqual(think_c, 0)

        # 1. Assistant with reasoning_content + content under effort='high'
        msgs_chat = [
            {"role": "user", "content": "Compute 19 * 23 step by step."},
            {"role": "assistant", "reasoning_content": "19 * 20 = 380 and 19 * 3 = 57.", "content": "437"},
        ]
        ids_chat, mask_chat = tok.encode_messages_with_mask(msgs_chat, effort="high")
        self.assertIn(think_o, ids_chat)
        self.assertIn(think_c, ids_chat)
        pos_o = ids_chat.index(think_o)
        pos_c = ids_chat.index(think_c)
        self.assertLess(pos_o, pos_c)
        # User/system prompt before <think> is masked False; thinking tokens + </think> + answer are True!
        self.assertFalse(any(mask_chat[:pos_o]))
        self.assertTrue(all(mask_chat[pos_o + 1 : pos_c + 1]))
        self.assertTrue(any(mask_chat[pos_c + 1 :]))

        # 2. Assistant with reasoning_content + tool_calls
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ]
        msgs_tool = [
            {"role": "user", "content": "What is the weather in Tokyo?"},
            {
                "role": "assistant",
                "reasoning_content": "Need to call get_weather for Tokyo.",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}],
            },
        ]
        ids_tool, mask_tool = tok.encode_messages_with_mask(msgs_tool, tools=tools, effort="high")
        self.assertIn(think_o, ids_tool)
        self.assertIn(think_c, ids_tool)
        t_pos_o = ids_tool.index(think_o)
        t_pos_c = ids_tool.index(think_c)
        self.assertFalse(any(mask_tool[:t_pos_o]))
        self.assertTrue(all(mask_tool[t_pos_o + 1 : t_pos_c + 1]))
        self.assertTrue(any(mask_tool[t_pos_c + 1 :]))

        # 3. effort='off' vs effort='high' prompt prefix alignment
        p_high = tok.encode_messages(msgs_chat[:1], effort="high", add_generation_prompt=True)
        p_off = tok.encode_messages(msgs_chat[:1], effort="off", add_generation_prompt=True)
        self.assertNotEqual(p_high, p_off)
        self.assertEqual(p_high[-1], think_o)
        self.assertEqual(p_off[-2:], [think_o, think_c])
        self.assertEqual(ids_chat[: len(p_high)], p_high)


if __name__ == "__main__":
    unittest.main()
