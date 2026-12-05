"""Unit tests for clean-room FR-Spec hot-vocab builder `tools/hrnax/build_hot_vocab.py`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_hot_vocab as bhv  # noqa: E402


class TestBuildHotVocab(unittest.TestCase):
    def test_pins_special_tokens_and_ranks_by_frequency(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        tok_path = repo_root / "fixtures" / "tok" / "inkling2-toy" / "tokenizer.json"
        tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
        added_ids = {
            int(e["id"]) for e in tok_json["added_tokens"] if int(e["id"]) < 200058
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus = tmp_path / "calib.jsonl"
            rows = [
                {"input_ids": [10, 10, 10, 42, 42, 7]},
                {"messages": [{"role": "user", "content": "Hello world"}]},
                {"text": "Hello"},
            ]
            corpus.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            out_path = tmp_path / "hot_vocab.json"
            size = len(added_ids) + 4
            rc = bhv.main(
                [
                    "--tokenizer",
                    str(tok_path),
                    "--corpus",
                    str(corpus),
                    "--output",
                    str(out_path),
                    "--size",
                    str(size),
                    "--valid-vocab",
                    "200058",
                ]
            )
            self.assertEqual(rc, 0)
            hot = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(hot), size)
            self.assertEqual(len(set(hot)), size)
            self.assertTrue(all(0 <= tid < 200058 for tid in hot))
            self.assertTrue(added_ids.issubset(set(hot)))
            # Highest-frequency non-added tokens (10, 42) must be selected.
            self.assertIn(10, hot)
            self.assertIn(42, hot)

    def test_verify_rejects_duplicates_and_oob(self) -> None:
        with self.assertRaises(ValueError):
            bhv.verify_hot_vocab([1, 1, 2], size=3, valid_vocab=10)
        with self.assertRaises(ValueError):
            bhv.verify_hot_vocab([1, 2, 10], size=3, valid_vocab=10)
        with self.assertRaises(ValueError):
            bhv.verify_hot_vocab([1, 2], size=2, valid_vocab=10, pinned_ids={9})

    def test_on_policy_weighted_pin_bytes_and_coverage_gate(self) -> None:
        pinned = bhv.default_inkling_pinned_ids(valid_vocab=320, tokenizer_special_ids={300, 319}, pin_bytes=True)
        self.assertTrue(set(range(256)).issubset(pinned))
        self.assertIn(300, pinned)
        self.assertIn(319, pinned)

        # Heavy target probability mass on 260..279 (99.8%) and tiny tail on 280..299 (0.2%).
        sampled = {260 + i: 50.0 for i in range(20)}
        target_mass = {260 + i: 0.998 / 20.0 for i in range(20)}
        for j in range(20):
            target_mass[280 + j] = 0.002 / 20.0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stats_path = tmp_path / "stats.json"
            stats_path.write_text(
                json.dumps({"sampled_counts": sampled, "top8_target_mass": target_mass}),
                encoding="utf-8",
            )
            out_pass = tmp_path / "hot_pass.json"
            rep_pass = tmp_path / "rep_pass.json"
            rc = bhv.main(
                [
                    "--target-mass-json",
                    str(stats_path),
                    "--output",
                    str(out_pass),
                    "--size",
                    "280",
                    "--valid-vocab",
                    "320",
                    "--pin-bytes",
                    "--min-coverage",
                    "0.996",
                    "--report-out",
                    str(rep_pass),
                ]
            )
            self.assertEqual(rc, 0)
            hot = json.loads(out_pass.read_text(encoding="utf-8"))
            self.assertEqual(len(hot), 280)
            self.assertTrue(set(range(256)).issubset(set(hot)))
            rep = json.loads(rep_pass.read_text(encoding="utf-8"))
            self.assertTrue(rep["ok"])
            self.assertGreaterEqual(rep["target_mass_coverage"], 0.996)

            # Restricting size so heavy tokens cannot all fit fails the 0.996 coverage gate cleanly (exit 1).
            out_fail = tmp_path / "hot_fail.json"
            rc_fail = bhv.main(
                [
                    "--target-mass-json",
                    str(stats_path),
                    "--output",
                    str(out_fail),
                    "--size",
                    "260",
                    "--valid-vocab",
                    "320",
                    "--pin-bytes",
                    "--min-coverage",
                    "0.996",
                ]
            )
            self.assertEqual(rc_fail, 1)


if __name__ == "__main__":
    unittest.main()
