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


if __name__ == "__main__":
    unittest.main()
