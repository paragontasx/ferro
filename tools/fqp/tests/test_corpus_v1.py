"""Offline stdlib unit tests for `fqp-corpus-v1` and `Gate S1` teacher PPL audit."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List

from tools.fqp import FQP_CORPUS_SPEC, FQP_DOMAINS
from tools.fqp.corpus import (
    OfflineTestTokenizer,
    OfficialTokenizerAdapter,
    TokenizerSpec,
    _build_templated_prose_item,
    _extract_clean_prose_text,
    build_fqp_corpus_v1,
    load_public_hf_items,
    parse_glaive_v2_row,
    parse_hermes_tool_row,
    parse_xlam_row,
    validate_and_normalize_item,
)
from tools.fqp.gate_s1_audit import GateS1Thresholds, detect_model_family, evaluate_gate_s1_from_nlls


def _make_synthetic_pool(per_domain: int = 24, repeat_words: int = 110) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for i in range(per_domain):
        # 1. code
        code_body = " ".join(f"def fn_{i}_{j}(x): return x + {j}" for j in range(repeat_words // 3))
        items.append(
            {
                "domain": "code",
                "prompt": f"Write Python helper function {i} with boundary checks.",
                "response": code_body,
            }
        )
        # 2. math
        math_body = " ".join(f"Step {j}: compute ({i} + {j}) * 2 = {(i + j) * 2}." for j in range(repeat_words // 3))
        items.append(
            {
                "domain": "math",
                "prompt": f"Solve arithmetic problem {i} step by step.",
                "response": math_body,
            }
        )
        # 3. tool
        tool_resp = " ".join(f"Observed row {j} for query {i}." for j in range(repeat_words // 3))
        items.append(
            {
                "domain": "tool",
                "messages": [
                    {"role": "user", "content": f"Look up metric {i} from analytics."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": "run_sql", "arguments": json.dumps({"id": i})},
                            }
                        ],
                    },
                    {"role": "tool", "content": json.dumps({"ok": True, "val": i * 10})},
                    {"role": "assistant", "content": tool_resp},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "run_sql",
                            "description": "Query warehouse",
                            "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
                        },
                    }
                ],
            }
        )
        # 4. chat
        chat_body = " ".join(f"Explanation segment {j} for topic {i} in clear detail." for j in range(repeat_words // 3))
        items.append(
            {
                "domain": "chat",
                "messages": [
                    {"role": "user", "content": f"Explain concept {i} clearly."},
                    {"role": "assistant", "content": chat_body},
                ],
            }
        )
        # 5. prose (raw continuation)
        prose_body = " ".join(f"Historical paragraph {i} sentence {j} describing events." for j in range(repeat_words // 2))
        items.append(
            {
                "domain": "prose",
                "raw_continuation": True,
                "text": prose_body,
            }
        )
    return items


class TestFqpCorpusV1(unittest.TestCase):
    def test_glaive_parser_and_double_system_rejection(self) -> None:
        valid_row = {
            "system": (
                "SYSTEM: You are a helpful assistant with access to the following functions. "
                'Use them if required -\n{\n  "name": "get_weather",\n  "description": "Get weather",\n'
                '  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}\n}'
            ),
            "chat": (
                'USER: What is the weather in Athens?\n'
                'ASSISTANT: <functioncall> {"name": "get_weather", "arguments": {"city": "Athens"}}\n'
                'FUNCTION RESPONSE: {"temp_c": 22}\n'
                "ASSISTANT: It is 22C in Athens.<|endoftext|>"
            ),
        }
        parsed = parse_glaive_v2_row(valid_row)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["domain"], "tool")
        self.assertEqual(len(parsed["tools"]), 1)
        self.assertEqual(parsed["tools"][0]["function"]["name"], "get_weather")
        self.assertEqual([m["role"] for m in parsed["messages"]], ["user", "assistant", "tool", "assistant"])
        self.assertIn("tool_calls", parsed["messages"][1])

        # Nested Glaive SYSTEM: inside user content MUST be rejected.
        broken_nested = {
            "domain": "tool",
            "prompt": "SYSTEM: You are a helpful assistant with access to the following functions. USER: hi ASSISTANT: ok",
            "response": "done",
            "tools": parsed["tools"],
        }
        norm, reason = validate_and_normalize_item(broken_nested, ("<|endoftext|>",))
        self.assertIsNone(norm)
        self.assertEqual(reason, "nested_system_or_transcript")

        # Tool domain without valid schema MUST be rejected (never fabricate placeholder schemas).
        missing_tools = {"domain": "tool", "prompt": "Call a tool", "response": "ok"}
        norm2, reason2 = validate_and_normalize_item(missing_tools, ("<|endoftext|>",))
        self.assertIsNone(norm2)
        self.assertEqual(reason2, "tool_missing_schema")

        # Valid xLAM row parses cleanly.
        xlam = parse_xlam_row(
            {
                "query": "Find stock price for AAPL",
                "tools": json.dumps([{"name": "stock_quote", "parameters": {"type": "object"}}]),
                "answers": json.dumps([{"name": "stock_quote", "arguments": {"symbol": "AAPL"}}]),
            }
        )
        self.assertIsNotNone(xlam)

    def test_official_template_hard_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = TokenizerSpec.for_family("qwen4")
            with self.assertRaises(RuntimeError):
                OfficialTokenizerAdapter(tmp, spec)

    def test_score_mask_exact_assistant_and_raw_alignment(self) -> None:
        tok = OfflineTestTokenizer(vocab_size=512, eos_token_id=2)
        msgs = [
            {"role": "user", "content": "first user question"},
            {"role": "assistant", "content": "first assistant answer"},
            {"role": "tool", "content": "tool output payload"},
            {"role": "assistant", "content": "second assistant final reply"},
        ]
        ids, mask = tok.encode_messages_with_mask(msgs, effort="high")
        self.assertEqual(len(ids), len(mask))
        self.assertTrue(any(mask))
        self.assertFalse(all(mask))
        # Verify system/first-user prefix is masked out (False), and assistant tokens are True.
        first_user_prefix = tok.encode_messages(msgs[:1], effort="high", add_generation_prompt=True)
        self.assertTrue(all(not b for b in mask[: len(first_user_prefix)]))
        first_asst_end = tok.encode_messages(msgs[:2], effort="high", add_generation_prompt=False)
        self.assertTrue(any(mask[len(first_user_prefix) : len(first_asst_end)]))
        # Tool turn between assistant turns must be masked False.
        tool_end = tok.encode_messages(msgs[:3], effort="high", add_generation_prompt=True)
        self.assertTrue(any(not b for b in mask[len(first_asst_end) : len(tool_end)]))
        self.assertTrue(any(mask[len(tool_end) :]))

    def test_zero_eos_and_literal_marker_sanitization(self) -> None:
        tok = OfflineTestTokenizer(vocab_size=512, eos_token_id=248_044)
        spec = TokenizerSpec.for_family("qwen4")
        items = _make_synthetic_pool(per_domain=15, repeat_words=90)
        # Inject literal <|endoftext|> inside a valid item to verify sanitization.
        items[0]["response"] = "clean_prefix <|endoftext|> " + items[0]["response"]
        with tempfile.TemporaryDirectory() as tmp:
            man = build_fqp_corpus_v1(
                items,
                tok,
                tmp,
                model_name="test-qwen4",
                spec=spec,
                calib_seqs=15,
                val_seqs=5,
                sealed_seqs=10,
                sealed_g1_seqs=5,
                seq_len=96,
                raw_warmup_tokens=16,
                min_scored_tokens=16,
            )
            self.assertEqual(man["eos_token_hits"], 0)
            for p_key in ("calib_path", "val_path", "sealed_path"):
                for line in Path(man[p_key]).read_text(encoding="utf-8").splitlines():
                    rec = json.loads(line)
                    self.assertNotIn(248_044, rec["input_ids"])

    def test_balanced_quotas_three_way_disjoint_and_exclusions(self) -> None:
        tok = OfflineTestTokenizer(vocab_size=1024, eos_token_id=2)
        spec = TokenizerSpec.for_family("generic")
        items = _make_synthetic_pool(per_domain=24, repeat_words=110)
        excl_str = "Write Python helper function 0 with boundary checks."

        with tempfile.TemporaryDirectory() as tmp:
            man = build_fqp_corpus_v1(
                items,
                tok,
                tmp,
                model_name="test-model",
                spec=spec,
                calib_seqs=25,
                val_seqs=10,
                sealed_seqs=15,
                sealed_g1_seqs=10,
                seq_len=128,
                raw_warmup_tokens=16,
                min_scored_tokens=16,
                excluded_prompts=[excl_str],
            )
            self.assertEqual(man["corpus_spec"], FQP_CORPUS_SPEC)
            self.assertTrue(man["disjoint_verified"])
            self.assertGreaterEqual(man["excluded_prompt_hits_dropped"], 1)
            self.assertEqual(man["calib"]["domains"], {d: 5 for d in FQP_DOMAINS})
            self.assertEqual(man["val"]["domains"], {d: 2 for d in FQP_DOMAINS})
            self.assertEqual(man["sealed"]["domains"], {d: 3 for d in FQP_DOMAINS})
            self.assertEqual(man["sealed_g1"]["domains"], {d: 2 for d in FQP_DOMAINS})

            # Loud failure when a domain has insufficient items.
            starved = [it for it in items if it["domain"] != "code"]
            with self.assertRaises(ValueError):
                build_fqp_corpus_v1(
                    starved,
                    tok,
                    tmp,
                    model_name="test-model",
                    spec=spec,
                    calib_seqs=10,
                    val_seqs=5,
                    sealed_seqs=5,
                    sealed_g1_seqs=5,
                    seq_len=128,
                    raw_warmup_tokens=16,
                    min_scored_tokens=16,
                )

    def test_on_policy_blending_and_long_context_slice(self) -> None:
        tok = OfflineTestTokenizer(vocab_size=1024, eos_token_id=2)
        spec = TokenizerSpec.for_family("generic")
        items = _make_synthetic_pool(per_domain=22, repeat_words=120)
        on_policy = _make_synthetic_pool(per_domain=8, repeat_words=120)
        for it in on_policy:
            it["split"] = "calib"
            if it.get("raw_continuation"):
                it["text"] = "onpolicy " + it["text"]
            elif "prompt" in it:
                it["prompt"] = "On-policy: " + it["prompt"]
            else:
                it["messages"][0]["content"] = "On-policy: " + it["messages"][0]["content"]

        with tempfile.TemporaryDirectory() as tmp:
            man = build_fqp_corpus_v1(
                items,
                tok,
                tmp,
                model_name="test-model",
                spec=spec,
                calib_seqs=15,
                val_seqs=5,
                sealed_seqs=10,
                sealed_g1_seqs=5,
                seq_len=128,
                raw_warmup_tokens=16,
                min_scored_tokens=16,
                on_policy_items=on_policy,
                min_on_policy_frac=0.20,
                long_context_seq_len=256,
                long_context_calib_seqs=5,
                long_context_sealed_seqs=5,
            )
            self.assertGreaterEqual(man["calib"]["on_policy_frac"], 0.20)
            self.assertEqual(man["sealed"]["on_policy_frac"], 0.0)
            self.assertIn("long_context", man)
            self.assertEqual(man["long_context"]["calib"]["count"], 5)
            self.assertEqual(man["long_context"]["sealed"]["count"], 5)

    def test_gate_s1_audit_pass_fail_and_mask_isolation(self) -> None:
        records = []
        nlls_good = []
        ceil_kl = []
        ceil_t1 = []
        seq_len = 96
        for idx, dom in enumerate(FQP_DOMAINS * 2):
            mask = [False] * 32 + [True] * (seq_len - 32)
            records.append(
                {
                    "input_ids": list(range(10, 10 + seq_len)),
                    "score_mask": mask,
                    "domain": dom,
                }
            )
            # Unmasked header positions [0..31] have huge NLL (100.0) — MUST be ignored by mask!
            # Masked positions [32..95] have clean NLL ~1.1 (PPL ~3.0).
            row_nll = [100.0] * 31 + [1.1] * (seq_len - 32)
            nlls_good.append(row_nll)
            ceil_kl.append([0.015] * (seq_len - 1))
            ceil_t1.append([True] * (seq_len - 1))

        rep_pass = evaluate_gate_s1_from_nlls(
            records,
            nlls_good,
            thresholds=GateS1Thresholds(min_scored_tokens_per_seq=32),
            forbidden_eos_ids=[2],
            seq_bf16_vs_fp32_kl=ceil_kl,
            seq_bf16_vs_fp32_top1=ceil_t1,
        )
        self.assertTrue(rep_pass["gate_s1_pass"], rep_pass["failures"])
        self.assertAlmostEqual(rep_pass["overall"]["ppl"], math.exp(1.1), places=2)
        self.assertEqual(rep_pass["bf16_vs_fp32_ceiling"]["top1"], 1.0)

        # Broken tool domain (PPL ~127 => NLL ~4.85) MUST fail and name "tool".
        nlls_bad_tool = [list(r) for r in nlls_good]
        for idx, rec in enumerate(records):
            if rec["domain"] == "tool":
                nlls_bad_tool[idx] = [1.1] * 31 + [4.85] * (seq_len - 32)

        rep_fail = evaluate_gate_s1_from_nlls(
            records,
            nlls_bad_tool,
            thresholds=GateS1Thresholds(min_scored_tokens_per_seq=32),
        )
        self.assertFalse(rep_fail["gate_s1_pass"])
        self.assertTrue(any("tool" in f for f in rep_fail["failures"]), rep_fail["failures"])

        # Prose has a calibrated 0.30 ge20 cap while structured domains keep 0.25.
        # Build rows where 17/64 (~26.6%) scored tokens have NLL=3.2 (PPL~24.5 >= 20), rest NLL=0.9 (PPL~2.46).
        # Domain mean PPL stays well below 15, while frac_ge20 = 0.2656 (>0.25, <0.30).
        def _with_domain_ge20(target_dom: str, high_count: int) -> list:
            rows = [list(r) for r in nlls_good]
            for idx, rec in enumerate(records):
                if rec["domain"] == target_dom:
                    rows[idx] = [1.1] * 31 + [3.2] * high_count + [0.9] * (seq_len - 32 - high_count)
            return rows

        rep_prose_26 = evaluate_gate_s1_from_nlls(
            records,
            _with_domain_ge20("prose", 17),
            thresholds=GateS1Thresholds(min_scored_tokens_per_seq=32),
        )
        self.assertTrue(rep_prose_26["gate_s1_pass"], rep_prose_26["failures"])
        self.assertEqual(rep_prose_26["thresholds"]["max_prose_frac_ge20"], 0.30)

        rep_prose_31 = evaluate_gate_s1_from_nlls(
            records,
            _with_domain_ge20("prose", 20),
            thresholds=GateS1Thresholds(min_scored_tokens_per_seq=32),
        )
        self.assertFalse(rep_prose_31["gate_s1_pass"])
        self.assertTrue(any("prose" in f for f in rep_prose_31["failures"]), rep_prose_31["failures"])

        rep_tool_26 = evaluate_gate_s1_from_nlls(
            records,
            _with_domain_ge20("tool", 17),
            thresholds=GateS1Thresholds(min_scored_tokens_per_seq=32),
        )
        self.assertFalse(rep_tool_26["gate_s1_pass"])
        self.assertTrue(any("tool" in f for f in rep_tool_26["failures"]), rep_tool_26["failures"])

    def test_tool_arguments_dict_normalization_and_single_quotes(self) -> None:
        # Glaive v2 often emits single-quoted dict strings; must normalize to dict (not str) for Qwen4 Jinja.
        glaive_sq = {
            "system": (
                "SYSTEM: You are a helpful assistant with access to the following functions. "
                '{\n  "name": "get_weather",\n  "parameters": {"type": "object"}\n}'
            ),
            "chat": (
                "USER: Weather in Paris?\n"
                "ASSISTANT: <functioncall> {\"name\": \"get_weather\", \"arguments\": \"{'city': 'Paris'}\"}\n"
                "FUNCTION RESPONSE: {\"temp\": 18}\n"
                "ASSISTANT: 18C in Paris."
            ),
        }
        parsed = parse_glaive_v2_row(glaive_sq)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        args_val = parsed["messages"][1]["tool_calls"][0]["function"]["arguments"]
        self.assertIsInstance(args_val, dict)
        self.assertEqual(args_val, {"city": "Paris"})

        # Non-dict arguments (e.g. unparseable string) must be rejected cleanly.
        bad_tc = {
            "domain": "tool",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "not_a_dict"}}],
                },
            ],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        }
        norm, reason = validate_and_normalize_item(bad_tc, ("<|endoftext|>",))
        self.assertIsNone(norm)
        self.assertEqual(reason, "tool_call_arguments_not_dict")

    def test_identical_system_header_no_false_shingle_collision(self) -> None:
        class _SharedHeaderTokenizer(OfflineTestTokenizer):
            def encode_messages(self, messages, *, tools=None, effort=None, add_generation_prompt=False):
                # 48-token identical system header across every sequence
                hdr = " ".join(f"SYS_HDR_{i}" for i in range(48))
                parts = [hdr]
                for m in messages:
                    parts.append(f"<|im_start|>{m['role']} {m['content']} <|im_end|>")
                if add_generation_prompt:
                    parts.append("<|im_start|>assistant")
                return self.encode_raw(" ".join(parts))

        tok = _SharedHeaderTokenizer(vocab_size=2048, eos_token_id=2)
        spec = TokenizerSpec.for_family("qwen4")
        items = _make_synthetic_pool(per_domain=12, repeat_words=110)
        with tempfile.TemporaryDirectory() as tmp:
            man = build_fqp_corpus_v1(
                items,
                tok,
                tmp,
                model_name="shared-hdr",
                spec=spec,
                calib_seqs=10,
                val_seqs=5,
                sealed_seqs=10,
                sealed_g1_seqs=5,
                seq_len=128,
                raw_warmup_tokens=16,
                min_scored_tokens=16,
            )
            self.assertEqual(man["calib"]["count"], 10)
            self.assertEqual(man["sealed"]["count"], 10)

    def test_short_tool_merging_unioned_schemas_and_conflicts(self) -> None:
        tok = OfflineTestTokenizer(vocab_size=2048, eos_token_id=2)
        spec = TokenizerSpec.for_family("generic")
        items = _make_synthetic_pool(per_domain=10, repeat_words=110)
        # Replace tool items with short (10-token) items having DISTINCT tool names (t_0..t_19).
        items = [it for it in items if it["domain"] != "tool"]
        for i in range(40):
            fn_name = f"tool_fn_{i % 5}"  # 5 distinct tools -> union <= 6 works!
            items.append(
                {
                    "domain": "tool",
                    "messages": [
                        {"role": "user", "content": f"Call {fn_name} for item {i}."},
                        {
                            "role": "assistant",
                            "content": f"Invoking {fn_name} for {i}.",
                            "tool_calls": [
                                {"type": "function", "function": {"name": fn_name, "arguments": {"id": i}}}
                            ],
                        },
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "description": "Short tool",
                                "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
                            },
                        }
                    ],
                }
            )
        with tempfile.TemporaryDirectory() as tmp:
            man = build_fqp_corpus_v1(
                items,
                tok,
                tmp,
                model_name="short-tool-merge",
                spec=spec,
                calib_seqs=10,
                val_seqs=5,
                sealed_seqs=5,
                sealed_g1_seqs=5,
                seq_len=128,
                raw_warmup_tokens=16,
                min_scored_tokens=16,
            )
            self.assertEqual(man["calib"]["domains"]["tool"], 2)
            self.assertEqual(man["sealed"]["domains"]["tool"], 1)

    def test_gate_s1_subset_ceiling_and_strict_json_on_empty(self) -> None:
        records = [
            {"input_ids": [10, 11, 12, 13, 14], "score_mask": [False, False, True, True, True], "domain": d}
            for d in FQP_DOMAINS
        ]
        nlls = [[50.0, 0.5, 0.5, 0.5] for _ in records]
        # Only 2 of 5 seqs evaluated for FP32 ceiling (NOT padded with fake 1.0s!).
        ceil_kl = [[0.1, 0.02, 0.02, 0.02], [0.1, 0.04, 0.04, 0.04]]
        ceil_t1 = [[False, True, True, False], [False, True, False, True]]
        rep = evaluate_gate_s1_from_nlls(
            records,
            nlls,
            thresholds=GateS1Thresholds(min_scored_tokens_per_seq=3),
            seq_bf16_vs_fp32_kl=ceil_kl,
            seq_bf16_vs_fp32_top1=ceil_t1,
        )
        self.assertEqual(rep["bf16_vs_fp32_ceiling"]["seqs_evaluated"], 2)
        self.assertAlmostEqual(rep["bf16_vs_fp32_ceiling"]["mean_kl"], 0.03, places=6)
        self.assertAlmostEqual(rep["bf16_vs_fp32_ceiling"]["top1"], 4.0 / 6.0, places=6)

        # Zero scored tokens must still serialize cleanly with allow_nan=False.
        empty_rep = evaluate_gate_s1_from_nlls(
            [{"input_ids": [1, 2, 3], "score_mask": [False, False, False], "domain": "code"}],
            [[0.5, 0.5]],
        )
        self.assertFalse(empty_rep["gate_s1_pass"])
        serialized = json.dumps(empty_rep, allow_nan=False)
        self.assertIn('"ppl": null', serialized)

    def test_load_public_hf_items_scrubs_token_and_passes_token_false(self) -> None:
        calls: List[Dict[str, Any]] = []

        def fake_load_dataset(*args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
            calls.append({"args": args, "kwargs": kwargs})
            return []

        fake_mod = types.ModuleType("datasets")
        fake_mod.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
        old_mod = sys.modules.get("datasets")
        old_tok = os.environ.get("HF_TOKEN")
        os.environ["HF_TOKEN"] = "hf_secret_should_be_scrubbed"
        sys.modules["datasets"] = fake_mod
        try:
            load_public_hf_items(target_per_domain=16, seed=1)
        finally:
            if old_mod is not None:
                sys.modules["datasets"] = old_mod
            else:
                sys.modules.pop("datasets", None)
            if old_tok is not None:
                os.environ["HF_TOKEN"] = old_tok
            else:
                os.environ.pop("HF_TOKEN", None)

        self.assertNotIn("HF_TOKEN", os.environ)
        self.assertGreaterEqual(len(calls), 5)
        called_repos = [c["args"][0] for c in calls]
        self.assertNotIn("Salesforce/wikitext", called_repos)
        self.assertNotIn("Salesforce/xlam-function-calling-60k", called_repos)
        self.assertIn("HuggingFaceFW/fineweb-edu", called_repos)
        for c in calls:
            self.assertIs(c["kwargs"].get("token"), False)

    def test_detect_model_family_and_eos_turn_delimiter_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertEqual(detect_model_family(p), "generic")
            (p / "config.json").write_text('{"model_type": "qwen4_moe"}', encoding="utf-8")
            self.assertEqual(detect_model_family(p), "qwen4")
            (p / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
            self.assertEqual(detect_model_family(p), "generic")

            class _FakeHfTok:
                chat_template = "{{ messages }}"
                eos_token_id = 248046

                @classmethod
                def from_pretrained(cls, *args: Any, **kwargs: Any) -> "_FakeHfTok":
                    return cls()

                def apply_chat_template(self, msgs: Any, **kwargs: Any) -> Dict[str, Any]:
                    return {"input_ids": [10, 248046, 20, 248046]}

            fake_tf = types.ModuleType("transformers")
            fake_tf.AutoTokenizer = _FakeHfTok  # type: ignore[attr-defined]
            old_tf = sys.modules.get("transformers")
            sys.modules["transformers"] = fake_tf
            try:
                adapter = OfficialTokenizerAdapter(tmp, TokenizerSpec.for_family("qwen4"))
            finally:
                if old_tf is not None:
                    sys.modules["transformers"] = old_tf
                else:
                    sys.modules.pop("transformers", None)
            self.assertEqual(adapter.eos_token_ids, (248044,))

    def test_hermes_tool_parser_multi_turn_and_no_double_system(self) -> None:
        row = {
            "tools": json.dumps(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }
                ]
            ),
            "conversations": [
                {"from": "system", "value": "You are a function calling AI model."},
                {"from": "human", "value": "Weather in Tokyo?"},
                {
                    "from": "gpt",
                    "value": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>',
                },
                {"from": "tool", "value": '<tool_response>\n{"temp_c": 21}\n</tool_response>'},
                {"from": "gpt", "value": "It is 21C in Tokyo."},
            ],
        }
        parsed = parse_hermes_tool_row(row)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["domain"], "tool")
        self.assertTrue(all(m["role"] != "system" for m in parsed["messages"]))
        self.assertEqual(parsed["messages"][1]["tool_calls"][0]["function"]["arguments"], {"city": "Tokyo"})
        norm, err = validate_and_normalize_item(parsed, ("<|endoftext|>",))
        self.assertIsNone(err)
        self.assertIsNotNone(norm)

    def test_clean_prose_filter_rejects_nav_tables_lists_and_accepts_narrative(self) -> None:
        long_para = " ".join(["Modern neural inference engines optimize memory bandwidth across layers."] * 14)
        clean_doc = "\n\n".join([long_para] * 4)
        self.assertIsNotNone(_extract_clean_prose_text(clean_doc))
        self.assertIsNone(_extract_clean_prose_text("|Home :: Building Database :: Search|\n\n" + clean_doc))
        self.assertIsNone(_extract_clean_prose_text("Events\n\n215 BC – Temple built.\n\n" + clean_doc))
        self.assertIsNone(_extract_clean_prose_text("Anisotropy () is structural.\n\n" + clean_doc))
        self.assertIsNone(_extract_clean_prose_text("Sentence , with PTB spacing .\n\n" + clean_doc))

    def test_templated_prose_continuation_format_and_raw_flag(self) -> None:
        para = " ".join(["Modern neural inference engines optimize memory bandwidth across layers."] * 14)
        clean_doc = "\n\n".join([para] * 4)
        item = _build_templated_prose_item(clean_doc)
        self.assertIsNotNone(item)
        assert item is not None
        self.assertEqual(item["domain"], "prose")
        self.assertFalse(item["raw_continuation"])
        norm, err = validate_and_normalize_item(item, ("<|endoftext|>",))
        self.assertIsNone(err)
        assert norm is not None
        tok = OfflineTestTokenizer(vocab_size=2048, eos_token_id=2)
        spec = TokenizerSpec.for_family("generic")
        with tempfile.TemporaryDirectory() as tmp:
            man = build_fqp_corpus_v1(
                [norm] * 8 + _make_synthetic_pool(per_domain=10, repeat_words=110),
                tok,
                tmp,
                model_name="prose-opt-a",
                spec=spec,
                calib_seqs=10,
                val_seqs=5,
                sealed_seqs=10,
                sealed_g1_seqs=5,
                seq_len=128,
                raw_warmup_tokens=16,
                min_scored_tokens=16,
            )
            self.assertEqual(man["sealed"]["domains"]["prose"], 2)


if __name__ == "__main__":
    unittest.main()
