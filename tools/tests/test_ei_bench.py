#!/usr/bin/env python3
"""Tests for tools/ei_bench.py. Standard library only; no model, no network.

Run with: python3 -I tools/tests/test_ei_bench.py

A local stub server speaks the streamed OpenAI chat API with known timing: the first token after TTFT seconds, then
one token every DT seconds, and usage with prompt_tokens = 10 + characters // 4 (+256 per image). The bench's
figures are checked against those numbers, and its rules (tag on every line, unique prefix, sampling, the key never
printed, the image) against what the stub received.
"""
import base64
import http.server
import io
import json
import os
import socket
import struct
import sys
import threading
import time
import unittest
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ei_bench  # noqa: E402

KEY = "sk-test-key-that-must-never-be-printed-0123456789"
ENV = "EI_BENCH_TEST_KEY"
TTFT = 0.10
DT = 0.02
TOKENS = 10


def text_of(content):
    if isinstance(content, str):
        return content, 0
    text = "".join(p.get("text", "") for p in content if p.get("type") == "text")
    return text, sum(1 for p in content if p.get("type") == "image_url")


class Stub(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, mode="ok"):
        super().__init__(("127.0.0.1", 0), Handler)
        self.mode = mode
        self.seen = []
        self.lock = threading.Lock()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def do_POST(self):
        t_arrive = time.monotonic()
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        auth = self.headers.get("Authorization")
        rec = dict(path=self.path, body=body, auth=auth, t=t_arrive, sent=[])
        with self.server.lock:
            self.server.seen.append(rec)
        if self.server.mode == "401":
            msg = json.dumps({"error": {"message": "bad key: %s" % auth}}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        text, images = text_of(body["messages"][0]["content"])
        pt = 10 + len(text) // 4 + 256 * images
        n = min(body["max_tokens"], TOKENS)
        pieces = ["4", "3", "7"] if "19 * 23" in text else ["tok"] * n
        if self.server.mode == "silent1" and body["max_tokens"] == 1:
            pieces = []   # like MLX Serve: one token, but nothing visible streamed
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(obj):
            self.wfile.write(("data: %s\n\n" % (obj if isinstance(obj, str) else json.dumps(obj))).encode())
            self.wfile.flush()

        send({"choices": [{"delta": {"role": "assistant"}, "index": 0}]})  # role chunk: not a token
        time.sleep(TTFT)
        for i, piece in enumerate(pieces):
            if i:
                time.sleep(DT)
            delta = {"reasoning_content": piece} if i == 0 and len(pieces) > 3 else {"content": piece}
            last = i == len(pieces) - 1
            send({"choices": [{"delta": delta, "index": 0, "finish_reason": "stop" if last else None}]})
            rec["sent"].append(time.monotonic())
        if self.server.mode != "nousage":
            send({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": max(1, len(pieces))}})
        send("[DONE]")


def run_bench(server, argv_extra, env_key=KEY):
    url = "http://127.0.0.1:%d/v1" % server.server_address[1]
    out = io.StringIO()
    if env_key is None:
        os.environ.pop(ENV, None)
    else:
        os.environ[ENV] = env_key
    code = ei_bench.main(["--base-url", url, "--model", "stub", "--key-env", ENV] + argv_extra, stream=out)
    return code, out.getvalue()


def fields(line):
    return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)


def summary(text, test):
    rows = [fields(l) for l in text.splitlines() if "test=%s " % test in l + " " and "summary=" in l]
    assert len(rows) == 1, (test, rows)
    return rows[0]


class Arithmetic(unittest.TestCase):
    def test_decode_rate_is_after_the_first_token(self):
        self.assertAlmostEqual(ei_bench.decode_rate(11, 1.0, 2.0), 10.0)
        self.assertIsNone(ei_bench.decode_rate(1, 1.0, 2.0))
        self.assertIsNone(ei_bench.decode_rate(5, 2.0, 2.0))
        self.assertIsNone(ei_bench.decode_rate(None, 1.0, 2.0))

    def test_prefill_rate_is_prompt_over_ttft(self):
        self.assertAlmostEqual(ei_bench.prefill_rate(3300, 3.0), 1100.0)
        self.assertIsNone(ei_bench.prefill_rate(3300, 0))
        self.assertIsNone(ei_bench.prefill_rate(None, 1.0))

    def test_pair_rates(self):
        a = dict(ct=11, t_first=1.0, t_last=2.0)   # 10 tok/s
        b = dict(ct=21, t_first=1.5, t_last=3.5)   # 10 tok/s
        agg, total = ei_bench.pair_rates([a, b])
        self.assertAlmostEqual(agg, 30 / 2.5)      # 30 tokens after the firsts, from 1.0 to 3.5
        self.assertAlmostEqual(total, 20.0)
        self.assertEqual(ei_bench.pair_rates([a, dict(ct=None, t_first=None, t_last=None)]), (None, None))

    def test_median_skips_missing(self):
        self.assertEqual(ei_bench.median([5, None, 1, 3, 9, 7]), 5)
        self.assertEqual(ei_bench.median([2, 4]), 3)
        self.assertIsNone(ei_bench.median([None]))

    def test_calibration(self):
        lines, per_line = ei_bench.calibrate_lines(40, 40 + 22 * 200, 200, 3300)
        self.assertAlmostEqual(per_line, 22.0)
        self.assertEqual(lines, round((3300 - 40) / 22))
        with self.assertRaises(ValueError):
            ei_bench.calibrate_lines(40, 40, 200, 3300)


class Image(unittest.TestCase):
    def test_png_is_1024_square_rgb_and_differs_per_seed(self):
        url = ei_bench.image_data_url(seed=1)
        self.assertTrue(url.startswith("data:image/png;base64,"))
        png = base64.b64decode(url.split(",", 1)[1])
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        w, h, depth, colour = struct.unpack(">IIBB", png[16:26])
        self.assertEqual((w, h, depth, colour), (1024, 1024, 8, 2))
        idat_len = struct.unpack(">I", png[33:37])[0]
        self.assertEqual(png[37:41], b"IDAT")
        raw = zlib.decompress(png[41:41 + idat_len])
        self.assertEqual(len(raw), 1024 * (1 + 1024 * 3))
        self.assertNotEqual(ei_bench.png_rgb(1024, 1024, 1), ei_bench.png_rgb(1024, 1024, 2))


class AgainstStub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Stub()
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.jsonl = os.path.join(os.environ.get("TMPDIR", "/tmp"), "ei_bench_test_%d.jsonl" % os.getpid())
        if os.path.exists(cls.jsonl):
            os.remove(cls.jsonl)
        cls.code, cls.text = run_bench(cls.server, ["--drafter", "on", "--kv", "8", "--runs", "3",
                                                    "--jsonl", cls.jsonl])
        with open(cls.jsonl) as f:
            cls.rows = f.read()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        if os.path.exists(cls.jsonl):
            os.remove(cls.jsonl)

    def test_exit_ok(self):
        self.assertEqual(self.code, 0, self.text)
        self.assertIn("verdict=ok", self.text)

    def test_every_line_has_the_tag(self):
        lines = self.text.splitlines()
        self.assertGreater(len(lines), 20)
        for line in lines:
            self.assertRegex(line, r"^ei_bench family=inkling2 drafter=on kv=8 images=[01] ")
        for line in lines:
            self.assertEqual("images=1" in line, "test=image" in line, line)
        for row in self.rows.splitlines():
            r = json.loads(row)
            self.assertEqual((r["family"], r["drafter"], r["kv"]), ("inkling2", "on", "8"))

    def test_decode_and_prefill_figures(self):
        # The stub's own send times give the true rate of each request; the bench's median must match theirs.
        def true_rates(marker):
            rs = []
            for x in self.server.seen:
                t, _ = text_of(x["body"]["messages"][0]["content"])
                if marker in t and len(x["sent"]) == TOKENS:
                    rs.append((TOKENS - 1) / (x["sent"][-1] - x["sent"][0]))
            return rs
        for test, marker in (("code", "LRU"), ("prose", "lighthouse"), ("image", "Describe")):
            s = summary(self.text, test)
            self.assertEqual(s["summary"], "median_of_3")
            want = ei_bench.median(true_rates(marker)[:3])
            self.assertAlmostEqual(float(s["decode_tps"]), want, delta=want * 0.1, msg=test)
            self.assertLess(abs(want - 1 / DT), 0.5 / DT, msg="the stub itself ran far off its rate")
            self.assertGreaterEqual(float(s["ttft_s"]), TTFT * 0.95, msg=test)
            pt = float(s["prompt"])
            self.assertAlmostEqual(float(s["prefill_tps"]), pt / float(s["ttft_s"]), delta=pt * 0.5)

    def test_canary_passes_and_role_chunk_is_not_a_token(self):
        s = summary(self.text, "canary")
        self.assertEqual(s["canary_pass"], "3/3")
        canaries = [x for x in self.server.seen if "19 * 23" in text_of(x["body"]["messages"][0]["content"])[0]]
        want = ei_bench.median([2 / (x["sent"][-1] - x["sent"][0]) for x in canaries])  # 3 tokens, 2 gaps
        self.assertAlmostEqual(float(s["decode_tps"]), want, delta=want * 0.1)

    def test_prefill_sizes_hit_the_targets(self):
        for test, target in (("prefill3k", 3300), ("prefill25k", 25500)):
            s = summary(self.text, test)
            self.assertAlmostEqual(float(s["prompt"]), target, delta=target * 0.02, msg=test)
            self.assertAlmostEqual(float(s["prefill_tps"]), float(s["prompt"]) / float(s["ttft_s"]),
                                   delta=float(s["prefill_tps"]) * 0.01)
        # TTFT as the client saw it is the stub's time to its first token, plus a little transport.
        for x in self.server.seen:
            if x["sent"]:
                stub_ttft = x["sent"][0] - x["t"]
                self.assertGreaterEqual(stub_ttft, TTFT * 0.95)
        long_ = [x for x in self.server.seen if len(text_of(x["body"]["messages"][0]["content"])[0]) > 50000]
        self.assertEqual(len(long_), 3)
        s = summary(self.text, "prefill25k")
        want = ei_bench.median([x["sent"][0] - x["t"] for x in long_])
        self.assertAlmostEqual(float(s["ttft_s"]), want, delta=want * 0.2 + 0.01)

    def test_pair_runs_together(self):
        s = summary(self.text, "pair")
        pairs = [x for x in self.server.seen if "lighthouse" in text_of(x["body"]["messages"][0]["content"])[0]]
        self.assertEqual(len(pairs), 3 + 2 * 3)   # prose runs + pair runs
        pairs = sorted(pairs, key=lambda x: x["t"])[-6:]
        aggs = []
        for k in range(0, 6, 2):
            a, b = pairs[k], pairs[k + 1]
            self.assertLess(b["t"] - a["t"], 0.05)     # sent together
            span = max(a["sent"][-1], b["sent"][-1]) - min(a["sent"][0], b["sent"][0])
            aggs.append(2 * (TOKENS - 1) / span)
        want = ei_bench.median(aggs)
        self.assertAlmostEqual(float(s["agg_tps"]), want, delta=want * 0.1)
        self.assertGreater(want, 1.4 / DT)              # two streams overlap: well above one stream's rate

    def test_unique_prefix_sampling_and_auth(self):
        firsts = []
        for x in self.server.seen:
            self.assertEqual(x["path"], "/v1/chat/completions")
            b = x["body"]
            self.assertEqual((b["temperature"], b["top_p"], b["top_k"]), (1.0, 0.95, 20))
            self.assertTrue(b["stream"])
            self.assertEqual(b["stream_options"], {"include_usage": True})
            self.assertEqual(x["auth"], "Bearer " + KEY)
            t, _ = text_of(b["messages"][0]["content"])
            self.assertRegex(t, r"^\[ei-bench [0-9a-f]{16}\] ")
            firsts.append(t[:28])
        self.assertEqual(len(firsts), len(set(firsts)))

    def test_images_are_1024_png_and_differ(self):
        urls = [p["image_url"]["url"] for x in self.server.seen if not isinstance(x["body"]["messages"][0]["content"], str)
                for p in x["body"]["messages"][0]["content"] if p["type"] == "image_url"]
        self.assertEqual(len(urls), 3)
        self.assertEqual(len(set(urls)), 3)
        for u in urls:
            png = base64.b64decode(u.split(",", 1)[1])
            self.assertEqual(struct.unpack(">II", png[16:24]), (1024, 1024))

    def test_no_key_no_prompt_no_image_in_output(self):
        for blob in (self.text, self.rows):
            self.assertNotIn(KEY, blob)
            self.assertNotIn("lighthouse", blob)
            self.assertNotIn("base64", blob)
        self.assertIn("key_env=%s" % ENV, self.text)


class Failures(unittest.TestCase):
    def serve(self, mode):
        s = Stub(mode)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        return s

    def test_401_echoing_the_key_is_redacted(self):
        server = self.serve("401")
        code, text = run_bench(server, ["--drafter", "off", "--runs", "3", "--tests", "canary,code"])
        self.assertEqual(code, 1)
        self.assertIn("HTTP_401", text)
        self.assertIn("«key»", text)
        self.assertNotIn(KEY, text)
        # A canary with no answer at all stops the bench after one request.
        self.assertEqual(len(server.seen), 1)
        self.assertIn("verdict=STOPPED_no_answer_to_the_canary", text)
        self.assertNotIn("test=code", text)

    def test_missing_env_var_is_a_usage_error(self):
        err = io.StringIO()
        old = sys.stderr
        sys.stderr = err
        try:
            code, text = run_bench(self.serve("ok"), ["--drafter", "none", "--tests", "canary"], env_key=None)
        finally:
            sys.stderr = old
        self.assertEqual(code, 2)
        self.assertEqual(text, "")
        self.assertIn(ENV, err.getvalue())

    def test_without_usage_tokens_are_counted_from_chunks(self):
        code, text = run_bench(self.serve("nousage"), ["--drafter", "off", "--runs", "1", "--tests", "code"])
        self.assertEqual(code, 0, text)
        run = [fields(l) for l in text.splitlines() if "test=code" in l and "run=1/1" in l][0]
        self.assertEqual((run["usage"], run["gen"]), ("chunks", str(TOKENS)))
        self.assertEqual(run["prompt"], "-")

    def test_calibration_needs_no_visible_token(self):
        code, text = run_bench(self.serve("silent1"), ["--drafter", "on", "--runs", "1", "--tests", "prefill3k"])
        self.assertEqual(code, 0, text)
        self.assertIn("test=calibrate overhead_tokens=", text)
        self.assertIn("test=prefill3k summary=median_of_1 runs_ok=1/1", text)


if __name__ == "__main__":
    unittest.main(verbosity=1)
