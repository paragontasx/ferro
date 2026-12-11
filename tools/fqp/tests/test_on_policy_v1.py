from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.fqp.corpus import OfflineTestTokenizer, TokenizerSpec, build_fqp_corpus_v1
from tools.fqp.on_policy import blend_on_policy_into_calib, collect_on_policy_completions


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _MockChatHandler(BaseHTTPRequestHandler):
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
        user_txt = " ".join(str(m.get("content", "")) for m in (req.get("messages") or []))
        digest = hashlib.sha256(user_txt.encode("utf-8")).hexdigest()[:12]
        # Produce deterministic unique completion >= 40 words so seq_len=96 packs cleanly.
        words = [f"tok_{digest}_{i}" for i in range(96)]
        reply = {
            "id": f"chatcmpl-{digest}",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "On-policy completion: " + " ".join(words),
                    },
                    "finish_reason": "stop",
                }
            ],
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
                    "effort": "high",
                    "messages": [
                        {"role": "user", "content": f"Fresh {d} prompt {i} " + " ".join(f"fp{d}{i}_{k}" for k in range(24))},
                        {"role": "assistant", "content": "placeholder"},
                    ],
                }
                if d == "tool":
                    row_p["tools"] = [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
                prompt_pool.append(row_p)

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

                man = json.loads((cdir / "dataset_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(man["calib"]["on_policy_seqs"], 8)
                self.assertGreaterEqual(man["calib"]["on_policy_frac"], 0.20)
                self.assertEqual(_file_sha(cdir / "val_5.jsonl"), pre_val_sha)
                self.assertEqual(_file_sha(cdir / "sealed_10.jsonl"), pre_sealed_sha)
                self.assertEqual(_file_sha(cdir / "sealed_5.jsonl"), pre_g1_sha)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
