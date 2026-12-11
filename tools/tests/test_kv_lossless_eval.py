"""Unit tests for `tools/kv_lossless_eval.py`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kv_lossless_eval as kv  # noqa: E402


class TestKvLosslessEval(unittest.TestCase):
    def test_haystack_and_test2_suite_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plans = root / "plans"
            crates = root / "crates"
            plans.mkdir()
            crates.mkdir()
            (plans / "p1.md").write_text(("Architecture note about Metal 4.1 NAX kernels. " * 120) + "\n", encoding="utf-8")
            (crates / "c1.rs").write_text(("fn step(x: f32) -> f32 { x * 2.0 + 1.0 }\n" * 120), encoding="utf-8")

            est = kv.TokenEstimator(None)
            p4k = kv.build_test1_prompts(4096, plans, crates, est)
            self.assertEqual(len(p4k), 2)
            self.assertLessEqual(p4k[0]["est_body_tok"], 4096)
            self.assertLessEqual(p4k[1]["est_body_tok"], 4096)

            tasks = kv.build_test2_suite(plans, crates, est)
            self.assertEqual(len(tasks), 36)
            self.assertEqual(sum(len(t["expected"]) for t in tasks), 120)
            # Consecutive 3 queries of each haystack share identical system + haystack prefix
            for i in range(0, len(tasks), 3):
                u0 = tasks[i]["messages"][1]["content"].split("---\n")[0]
                u1 = tasks[i + 1]["messages"][1]["content"].split("---\n")[0]
                u2 = tasks[i + 2]["messages"][1]["content"].split("---\n")[0]
                self.assertEqual(u0, u1)
                self.assertEqual(u1, u2)

    def test_grade_test2_response(self) -> None:
        exp = {"KX-7A9C-1001": "123456", "KX-7A9C-1002": "654321"}
        ok, hits, tot, _ = kv.grade_test2_response(
            '```json\n{"KX-7A9C-1001": "123456", "KX-7A9C-1002": "654321"}\n```', exp
        )
        self.assertTrue(ok)
        self.assertEqual((hits, tot), (2, 2))

        ok2, hits2, tot2, _ = kv.grade_test2_response('{"KX-7A9C-1001": "123456", "KX-7A9C-1002": "000000"}', exp)
        self.assertFalse(ok2)
        self.assertEqual((hits2, tot2), (1, 2))

    def test_parse_agree_and_top64_misses(self) -> None:
        sample_log = (
            "  miss prompt=recall_doc_131072 row=12 ref_top1=42 our_top1=99 kl=0.01234\n"
            "  miss prompt=recall_doc_131072 row=15 ref_top1=77 our_top1=88 kl=0.00200\n"
            "qwen4-agree: format=HrnaxV6 kv=q8 act=BF16 ple=mmap rows=128 top1=98.44% top5=100.00% "
            "mean_kl=0.000450 prefill_kl=0.000200 decode_kl=0.000455 nonfinite=0 elapsed=12.34s\n"
        )
        parsed = kv.parse_agree_output(sample_log)
        self.assertEqual(parsed["rows"], 128)
        self.assertAlmostEqual(parsed["top1_pct"], 98.44)
        self.assertAlmostEqual(parsed["mean_kl"], 0.000450)
        self.assertEqual(len(parsed["misses"]), 2)

        with tempfile.TemporaryDirectory() as td:
            t64 = Path(td) / "top64.jsonl"
            rows = [
                {"prompt": "recall_doc_131072", "row": 12, "top64_logits": [10.0, 5.0, 1.0]},  # p >= 0.50
                {"prompt": "recall_doc_131072", "row": 15, "top64_logits": [5.0, 4.95, 4.9]},   # near-tie < 0.50
            ]
            t64.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            ms = kv.analyze_top64_misses(t64, parsed["misses"])
            self.assertEqual(ms["confident_rows_p50"], 1)
            self.assertEqual(ms["confident_misses"], 1)
            self.assertEqual(ms["confident_top1_pct"], 0.0)
            self.assertAlmostEqual(ms["max_miss_kl"], 0.01234)

    def test_first_divergence_and_verdict(self) -> None:
        self.assertIsNone(kv.first_divergence_index("abc", "abc"))
        self.assertEqual(kv.first_divergence_index("abcdef", "abcXef"), 3)

        t1_pass = [{"depth": 131072, "nonfinite": 0, "mean_kl": 0.0002, "top1_pct": 99.6}]
        t2_pass = {"n": 36, "delta_atomic_pp": 0.0, "flips": {"f16_only": 0, "q8_only": 0}}
        t3_pass = {"n": 24, "flips": {"f16_only": 0, "q8_only": 0}, "think_inflation_pct": 1.2}
        v_pass = kv.evaluate_verdict(t1_pass, t2_pass, t3_pass)
        self.assertEqual(v_pass["verdict"], "Q8_KV_LOSSLESS_PASS")

        t1_fail = [{"depth": 248000, "nonfinite": 0, "mean_kl": 0.0035, "top1_pct": 97.5}]
        v_fail = kv.evaluate_verdict(t1_fail, t2_pass, t3_pass)
        self.assertEqual(v_fail["verdict"], "Q8_KV_NEEDS_UPGRADE")


if __name__ == "__main__":
    unittest.main()
