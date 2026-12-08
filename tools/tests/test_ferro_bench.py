#!/usr/bin/env python3
"""Comprehensive stdlib unit tests for tools/ferro_bench.py. No real model, no network.

Run with: python3 -I tools/tests/test_ferro_bench.py
"""
from __future__ import annotations

import base64
import hashlib
import http.server
import io
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ferro_bench  # noqa: E402

SECRET_KEY = "sk-ferro-bench-secret-must-never-leak-9876543210"
KEY_ENV = "FERRO_BENCH_TEST_KEY"
SENTINEL_REASONING = "PRIVATE_REASONING_TRACE_MARKER"
SENTINEL_CONTENT = "PRIVATE_MODEL_OUTPUT_MARKER"


def _read_text(path):
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


def _read_jsonl(path):
    return [json.loads(ln) for ln in _read_text(path).splitlines() if ln.strip()]


def _extract_messages_text(messages):
    """Return (system_text, user_text, image_count)."""
    sys_parts = []
    usr_parts = []
    images = 0
    for m in messages:
        role = m.get("role")
        c = m.get("content")
        if isinstance(c, str):
            text = c
        else:
            text = "".join(p.get("text", "") for p in c if p.get("type") == "text")
            images += sum(1 for p in c if p.get("type") == "image_url")
        if role == "system":
            sys_parts.append(text)
        else:
            usr_parts.append(text)
    return "\n".join(sys_parts), "\n".join(usr_parts), images


def _tok_count(text):
    return len(text) // 4


class StubServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        *,
        ferro_mode=True,
        drafter=True,
        prefix_disk=True,
        ram_pool=False,
        slots=4,
        ctx_size=65536,
        vision_ok=True,
        parity_diverge=False,
        auth_401=False,
        cold_ple_slow_first=False,
        dt=0.002,
        ttft_cold=0.02,
        ttft_cached=0.004,
    ):
        super().__init__(("127.0.0.1", 0), StubHandler)
        self.ferro_mode = ferro_mode
        self.drafter = drafter
        self.prefix_disk = prefix_disk
        self.ram_pool = ram_pool
        self.slots = slots
        self.ctx_size = ctx_size
        self.vision_ok = vision_ok
        self.parity_diverge = parity_diverge
        self.auth_401 = auth_401
        self.cold_ple_slow_first = cold_ple_slow_first
        self.dt = dt
        self.ttft_cold = ttft_cold
        self.ttft_cached = ttft_cached

        self.lock = threading.Lock()
        self.seen = []
        self.slot_cache = []  # LRU list of system-prompt hashes (max len = slots)
        self.ram_pool_set = set()
        self.disk_cache = {}  # hash -> token count
        self.cold_prefill_seen = 0

        self.counters = {
            "spec_decode_num_drafts_total": 0,
            "spec_decode_num_draft_tokens_total": 0,
            "spec_decode_num_accepted_tokens_total": 0,
            "prefix_disk_enabled": bool(prefix_disk),
            "prefix_disk_hits_total": 0,
            "prefix_disk_misses_total": 0,
            "prefix_disk_saved_total": 0,
            "prefix_disk_restored_tokens_total": 0,
        }
        self.footprint_bytes = int(20.5 * (1 << 30))
        self.peak_footprint_bytes = int(21.2 * (1 << 30))

    def simulate_restart(self):
        """Clear volatile RAM slot cache and RAM pool while keeping disk cache intact."""
        with self.lock:
            self.slot_cache.clear()
            self.ram_pool_set.clear()


class StubHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/stats":
            if self.server.auth_401:
                self._send_json(401, {"error": {"message": "bad auth: %s" % self.headers.get("Authorization")}})
                return
            if not self.server.ferro_mode:
                self._send_json(404, {"error": {"message": "not found"}})
                return
            with self.server.lock:
                counters = dict(self.server.counters)
                fp = self.server.footprint_bytes
                pk = self.server.peak_footprint_bytes
            body = {
                "schema": 1,
                "state": "ready",
                "model": "qwen4-35b-stub",
                "fingerprint": "hivengine-0.5.0-16c9810",
                "config": {
                    "pack": "qwen4-s1-stub",
                    "ctx_size": self.server.ctx_size,
                    "slots": self.server.slots,
                    "kv_dtype": "q8_0",
                    "act_dtype": "f16",
                    "drafter": self.server.drafter,
                    "drafter_dtype": "int8" if self.server.drafter else None,
                    "prefill_chunk": 4096,
                    "prefix_disk": self.server.prefix_disk,
                    "mem_budget_bytes": int(48 * (1 << 30)),
                },
                "counters": counters,
                "memory": {
                    "footprint_bytes": fp,
                    "peak_footprint_bytes": pk,
                    "host_available_bytes": int(64 * (1 << 30)),
                    "bill": {
                        "weights_bytes": int(18 * (1 << 30)),
                        "kv_bytes": int(2 * (1 << 30)),
                        "scratch_bytes": int(0.5 * (1 << 30)),
                        "safety_bytes": int(0.5 * (1 << 30)),
                        "other_bytes": 0,
                        "total_bytes": int(21 * (1 << 30)),
                    },
                },
            }
            self._send_json(200, body)
            return
        self._send_json(404, {"error": "unknown"})

    def do_POST(self):
        t_arrive = time.monotonic()
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        auth = self.headers.get("Authorization")
        with self.server.lock:
            self.server.seen.append({"path": self.path, "body": body, "auth": auth, "t": t_arrive})

        if self.server.auth_401:
            self._send_json(401, {"error": {"message": "unauthorized header %s" % auth}})
            return

        sys_text, usr_text, images = _extract_messages_text(body["messages"])
        if images > 0 and not self.server.vision_ok:
            self._send_json(400, {"error": {"message": "vision is disabled for this pack"}})
            return

        sys_toks = _tok_count(sys_text) if sys_text else 0
        usr_toks = _tok_count(usr_text)
        pt = 12 + sys_toks + usr_toks + 256 * images
        max_toks = int(body.get("max_tokens", 16))

        # Prefix cache simulation on system message (anchor checkpoint invariant)
        cached_n = 0
        if sys_text:
            sh = hashlib.sha256(sys_text.encode("utf-8")).hexdigest()
            with self.server.lock:
                if sh in self.server.slot_cache:
                    cached_n = sys_toks
                    self.server.slot_cache.remove(sh)
                    self.server.slot_cache.append(sh)
                elif self.server.ram_pool and sh in self.server.ram_pool_set:
                    cached_n = sys_toks
                    self.server.slot_cache.append(sh)
                    if len(self.server.slot_cache) > self.server.slots:
                        self.server.slot_cache.pop(0)
                elif self.server.prefix_disk and sh in self.server.disk_cache:
                    cached_n = self.server.disk_cache[sh]
                    self.server.counters["prefix_disk_hits_total"] += 1
                    self.server.counters["prefix_disk_restored_tokens_total"] += cached_n
                    self.server.slot_cache.append(sh)
                    if len(self.server.slot_cache) > self.server.slots:
                        self.server.slot_cache.pop(0)
                else:
                    # Fresh prime: put in slot cache (+ ram_pool + disk if >= 2048)
                    self.server.slot_cache.append(sh)
                    if len(self.server.slot_cache) > self.server.slots:
                        self.server.slot_cache.pop(0)
                    if self.server.ram_pool and sys_toks >= 2048:
                        self.server.ram_pool_set.add(sh)
                    if self.server.prefix_disk and sys_toks >= 2048:
                        self.server.disk_cache[sh] = sys_toks
                        self.server.counters["prefix_disk_saved_total"] += 1
        else:
            # Non-system request occupies a slot (enables eviction testing!)
            ev_key = "usr:" + hashlib.sha256(usr_text[:80].encode("utf-8")).hexdigest()
            with self.server.lock:
                self.server.slot_cache.append(ev_key)
                if len(self.server.slot_cache) > self.server.slots:
                    self.server.slot_cache.pop(0)

        use_draft = bool(self.server.drafter and body.get("enable_drafter", True))
        if "19 * 23" in usr_text:
            r_pieces = ["thinking "]
            c_pieces = ["4", "3", "7"]
            finish = "stop"
        elif max_toks == 1:
            r_pieces = []
            c_pieces = []  # silent 1-token probe (tests calibration resilience)
            finish = "length"
        else:
            n_out = min(max_toks, 10)
            r_pieces = [SENTINEL_REASONING + "_0", SENTINEL_REASONING + "_1"] if n_out >= 4 else []
            rem = n_out - len(r_pieces)
            suffix = "_DIVERGED" if (self.server.parity_diverge and use_draft and body.get("temperature") == 0.0) else ""
            c_pieces = ["%s_%d%s" % (SENTINEL_CONTENT, i, suffix) for i in range(rem)]
            finish = "stop" if max_toks >= 10 else "length"

        # Timing simulation
        if cached_n > 0:
            prompt_s = self.server.ttft_cached
        else:
            prompt_s = self.server.ttft_cold
            if self.server.cold_ple_slow_first and pt >= 2000 and max_toks > 1:
                with self.server.lock:
                    self.server.cold_prefill_seen += 1
                    if self.server.cold_prefill_seen == 1:
                        prompt_s = self.server.ttft_cold * 2.5

        time.sleep(prompt_s)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(obj):
            line = "data: %s\n\n" % (obj if isinstance(obj, str) else json.dumps(obj))
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        send({"choices": [{"delta": {"role": "assistant"}, "index": 0}]})
        all_pieces = [("r", p) for p in r_pieces] + [("c", p) for p in c_pieces]
        t_dec0 = time.monotonic()
        for idx, (kind, piece) in enumerate(all_pieces):
            if idx:
                time.sleep(self.server.dt)
            delta = {"reasoning_content": piece} if kind == "r" else {"content": piece}
            last = (idx == len(all_pieces) - 1)
            send({"choices": [{"delta": delta, "index": 0, "finish_reason": finish if last else None}]})
        dec_ms = max(1.0, (time.monotonic() - t_dec0) * 1000.0)

        n_gen = max(1, len(all_pieces))
        rounds = max(1, n_gen // 4) if (use_draft and n_gen > 1) else 0
        draft_n = rounds * 6 if rounds else 0
        draft_acc = max(0, n_gen - rounds) if rounds else 0

        if self.server.ferro_mode:
            with self.server.lock:
                if rounds:
                    self.server.counters["spec_decode_num_drafts_total"] += rounds
                    self.server.counters["spec_decode_num_draft_tokens_total"] += draft_n
                    self.server.counters["spec_decode_num_accepted_tokens_total"] += draft_acc
                if pt > 2000:
                    self.server.peak_footprint_bytes = max(
                        self.server.peak_footprint_bytes, int(21.8 * (1 << 30))
                    )
            usage = {
                "prompt_tokens": pt,
                "completion_tokens": n_gen,
                "total_tokens": pt + n_gen,
                "prompt_tokens_details": {"cached_tokens": cached_n},
                "completion_tokens_details": {"reasoning_tokens": len(r_pieces)},
                "timings": {
                    "prompt_n": pt,
                    "cached_n": cached_n,
                    "prompt_ms": round(prompt_s * 1000.0, 2),
                    "predicted_n": n_gen,
                    "predicted_ms": round(dec_ms, 2),
                    "draft_n": draft_n,
                    "draft_accepted_n": draft_acc,
                },
            }
        else:
            usage = {
                "prompt_tokens": pt,
                "completion_tokens": n_gen,
                "total_tokens": pt + n_gen,
            }
        send({"choices": [], "usage": usage})
        send("[DONE]")


def _start_stub(**kwargs):
    srv = StubServer(**kwargs)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


def _run_cli(argv, env_key=SECRET_KEY):
    out = io.StringIO()
    old_val = os.environ.get(KEY_ENV)
    try:
        if env_key is None:
            os.environ.pop(KEY_ENV, None)
        else:
            os.environ[KEY_ENV] = env_key
        code = ferro_bench.main(argv, stream=out)
    finally:
        if old_val is None:
            os.environ.pop(KEY_ENV, None)
        else:
            os.environ[KEY_ENV] = old_val
    return code, out.getvalue()


class TestArithmetic(unittest.TestCase):
    def test_itl_p50_and_p95(self):
        # 10 gaps: 10, 20, ..., 100 ms
        ts = [0.0]
        for i in range(1, 11):
            ts.append(ts[-1] + i * 0.01)
        p50, p95, gaps = ferro_bench.itl_stats(ts)
        self.assertEqual(len(gaps), 10)
        self.assertAlmostEqual(p50, 55.0, places=3)
        self.assertAlmostEqual(p95, 95.5, places=3)
        self.assertEqual(ferro_bench.itl_stats([1.0]), (None, None, []))

    def test_decode_rates(self):
        self.assertAlmostEqual(ferro_bench.decode_rate(11, 1.0, 2.0), 10.0)
        self.assertIsNone(ferro_bench.decode_rate(1, 1.0, 2.0))
        self.assertIsNone(ferro_bench.decode_rate(5, 2.0, 2.0))
        self.assertIsNone(ferro_bench.decode_rate(None, 1.0, 2.0))
        self.assertAlmostEqual(ferro_bench.server_decode_rate(200, 1000.0), 200.0)
        self.assertIsNone(ferro_bench.server_decode_rate(200, 0.0))

    def test_prefill_and_tail_rates(self):
        # Cold prefill prefers server prompt_ms, falls back to ttft_ms, rejects cached_n > 0
        self.assertAlmostEqual(ferro_bench.cold_prefill_rate(4000, 500.0, 600.0, cached_n=0), 8000.0)
        self.assertAlmostEqual(ferro_bench.cold_prefill_rate(4000, None, 500.0, cached_n=0), 8000.0)
        self.assertIsNone(ferro_bench.cold_prefill_rate(4000, 500.0, 500.0, cached_n=2000))
        # Tail prefill strictly uses uncached tokens only (never prompt_n / ttft_s!)
        self.assertAlmostEqual(ferro_bench.tail_prefill_rate(33000, 32000, 250.0), 4000.0)
        self.assertAlmostEqual(ferro_bench.tail_prefill_rate(33000, 32000, None, ttft_ms=500.0), 2000.0)
        self.assertIsNone(ferro_bench.tail_prefill_rate(32000, 32000, 100.0))
        self.assertAlmostEqual(ferro_bench.cache_hit_pct(32000, 33000), 100.0 * 32000 / 33000)
        self.assertAlmostEqual(ferro_bench.ttft_speedup(500.0, 25.0), 20.0)

    def test_speculative_round_math(self):
        self.assertAlmostEqual(ferro_bench.draft_accept_rate(30, 60), 0.5)
        self.assertIsNone(ferro_bench.draft_accept_rate(0, 0))
        # (30 accepted + 10 rounds) / 10 rounds = 4.0 tok/round
        self.assertAlmostEqual(ferro_bench.tok_per_round(30, 10), 4.0)
        self.assertIsNone(ferro_bench.tok_per_round(30, 0))
        self.assertAlmostEqual(ferro_bench.ms_per_round(150.0, 10), 15.0)
        self.assertIsNone(ferro_bench.ms_per_round(150.0, 0))

    def test_batch_rates_and_worst_straggler(self):
        a = dict(ct=21, t_first_abs=10.0, t_last_abs=11.0, ttft_ms=50.0, itl_gaps_ms=[10.0, 12.0])   # 20 tok/s
        b = dict(ct=21, t_first_abs=10.0, t_last_abs=12.0, ttft_ms=100.0, itl_gaps_ms=[20.0, 80.0])  # 10 tok/s
        c = dict(ct=21, t_first_abs=10.5, t_last_abs=11.5, ttft_ms=60.0, itl_gaps_ms=[15.0, 16.0])   # 20 tok/s
        br = ferro_bench.batch_rates([a, b, c])
        # Total (20+20+20) = 60 tokens across span 12.0 - 10.0 = 2.0s => agg = 30 tok/s
        self.assertAlmostEqual(br["agg_tps"], 30.0)
        self.assertAlmostEqual(br["sum_tps"], 50.0)
        self.assertAlmostEqual(br["per_slot_p50_tps"], 20.0)
        self.assertAlmostEqual(br["per_slot_min_tps"], 10.0)  # worst straggler!
        self.assertAlmostEqual(br["ttft_p50_ms"], 60.0)
        self.assertGreater(br["ttft_p95_ms"], 90.0)
        self.assertGreater(br["itl_p95_ms"], 60.0)
        # Failure in any slot invalidates batch rates
        bad = ferro_bench.batch_rates([a, dict(error="HTTP 500")])
        self.assertIsNone(bad["agg_tps"])

    def test_cold_warm_split(self):
        run1, warm, overall = ferro_bench.cold_warm_split([2500.0, 5600.0, 5800.0, 5700.0])
        self.assertAlmostEqual(run1, 2500.0)
        self.assertAlmostEqual(warm, 5700.0)
        self.assertAlmostEqual(overall, 5650.0)
        r1_only, w_none, ov1 = ferro_bench.cold_warm_split([3000.0])
        self.assertAlmostEqual(r1_only, 3000.0)
        self.assertIsNone(w_none)
        self.assertAlmostEqual(ov1, 3000.0)


class TestCorpusAndCalibration(unittest.TestCase):
    def test_diverse_corpus_uniqueness_and_determinism(self):
        a1 = ferro_bench.diverse_corpus(200, "salt-alpha")
        a2 = ferro_bench.diverse_corpus(200, "salt-alpha")
        b1 = ferro_bench.diverse_corpus(200, "salt-beta")
        self.assertEqual(a1, a2)
        self.assertNotEqual(a1, b1)
        lines = [ln for ln in a1.splitlines() if ln.strip()]
        # Every line should be unique (zero canned filler repetition!)
        self.assertGreater(len(set(lines)) / float(len(lines)), 0.98)
        words = set(w.strip(".,:;()[]{}\"'") for w in a1.split())
        self.assertGreater(len(words), 350)

    def test_calibration_hits_target_and_refines_nonlinearity(self):
        # True tokenizer yields 29.0 tok/block while initial estimate was 34.0 (17% off -> would under-shoot!)
        overhead = 18

        def fake_probe(n):
            return overhead + int(round(n * 29.0))

        for target in (2048, 8192, 32768):
            n, tpb = ferro_bench.calibrate_blocks(target, overhead, 34.0, probe_fn=fake_probe)
            actual = fake_probe(n)
            self.assertGreaterEqual(actual, target, msg="target=%d" % target)
            self.assertLessEqual(actual, target * 1.02, msg="target=%d actual=%d" % (target, actual))
            self.assertAlmostEqual(tpb, 29.0, delta=0.5)

    def test_quiet_host_detection(self):
        ps_quiet = [
            "100 524288 python3",
            "200 1048576 WindowServer",
            "999 30000000 hivengine",  # target PID excluded
        ]
        q = ferro_bench.check_quiet_host("http://127.0.0.1:18661/v1", ps_lines=ps_quiet, target_pids={999})
        self.assertFalse(q["noisy_host"])

        ps_noisy = ps_quiet + ["501 3145728 Safari", "502 200000 rustc"]
        n = ferro_bench.check_quiet_host("http://127.0.0.1:18661/v1", ps_lines=ps_noisy, target_pids={999})
        self.assertTrue(n["noisy_host"])
        self.assertEqual(len(n["heavy_procs"]), 1)
        self.assertEqual(n["heavy_procs"][0]["comm"], "safari")
        self.assertEqual(n["active_builders"][0]["comm"], "rustc")

    def test_png_1024_valid_and_unique(self):
        u1 = ferro_bench.image_data_url(11, 1024)
        u2 = ferro_bench.image_data_url(12, 1024)
        self.assertNotEqual(u1, u2)
        png = base64.b64decode(u1.split(",", 1)[1])
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        w, h, depth, ctype = struct.unpack(">IIBB", png[16:26])
        self.assertEqual((w, h, depth, ctype), (1024, 1024, 8, 2))
        idat_len = struct.unpack(">I", png[33:37])[0]
        raw = zlib.decompress(png[41:41 + idat_len])
        self.assertEqual(len(raw), 1024 * (1 + 1024 * 3))


class TestEndToEndFerro(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)

    def _serve(self, **kwargs):
        s = _start_stub(**kwargs)
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        return s

    def test_full_ferro_mode_with_ram_disk_cache_batch_and_vision_skip(self):
        srv = self._serve(
            ferro_mode=True,
            drafter=True,
            prefix_disk=True,
            slots=4,
            ctx_size=16384,
            vision_ok=False,  # tests clean auto-skip on HTTP 400
            cold_ple_slow_first=True,
        )
        url = "http://127.0.0.1:%d/v1" % srv.server_address[1]
        jsonl = os.path.join(self.tmpdir.name, "ferro.jsonl")
        code, stdout = _run_cli([
            "run",
            "--base-url", url,
            "--key-env", KEY_ENV,
            "--profile", "standard",
            "--runs", "2",
            "--domains", "code",
            "--efforts", "low,high",
            "--depths", "2K,8K,32K",  # 32K auto-filtered since ctx_size=16384
            "--concurrency", "2,4,8",  # 8 auto-capped since slots=4
            "--batch-plain",
            "--gen-tokens", "10",
            "--high-gen-tokens", "10",
            "--deep-gen-tokens", "10",
            "--disk-flush-timeout", "0.5",
            "--disk-flush-poll", "0.02",
            "--env-note", "FERRO_PREFILL_INT8=1",
            "--skip-host-check",
            "--jsonl", jsonl,
        ])
        self.assertEqual(code, 0, stdout)
        with open(jsonl, "r", encoding="utf-8") as fp:
            raw_jsonl = fp.read()
        rows = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]

        meta = [r for r in rows if r["record"] == "meta"][0]
        self.assertEqual(meta["schema"], ferro_bench.SCHEMA)
        self.assertEqual(meta["engine"], "ferro")
        self.assertEqual(meta["server"]["model"], "qwen4-35b-stub")
        self.assertEqual(meta["server"]["config"]["kv_dtype"], "q8_0")
        self.assertTrue(meta["server"]["config"]["prefix_disk"])
        self.assertEqual(meta["env_note"], "FERRO_PREFILL_INT8=1")

        # Parity records for both low and high efforts
        parities = [r for r in rows if r["record"] == "parity"]
        self.assertEqual(len(parities), 2)
        self.assertTrue(all(p["match"] for p in parities))

        # Summaries keyed canonically
        summaries = {r["key"]: r for r in rows if r["record"] == "summary"}
        for key in (
            "canary",
            "decode/greedy_plain/low/code",
            "decode/greedy_draft/low/code",
            "decode/sample_plain/low/code",
            "decode/sample_draft/low/code",
            "decode/greedy_draft/high/code",
            "prefill_cold/2K",
            "prefill_cold/8K",
            "decode_deep/sample_draft/2K",
            "prefill_cached/slot_ram/2K/short",
            "prefill_cached/slot_ram/2K/turn",
            "decode_deep/greedy_draft/2K",
            "prefill_cached/disk/2K/short",
            "batch/c2",
            "batch/c4",
            "batch/c4_plain",
        ):
            self.assertIn(key, summaries, msg="missing summary key %s (have: %s)" % (key, sorted(summaries)))

        # 32K filtered by ctx_size=16384; c8 filtered by slots=4; vision auto-skipped without failure
        self.assertNotIn("prefill_cold/32K", summaries)
        self.assertNotIn("batch/c8", summaries)
        self.assertNotIn("vision/1024", summaries)
        self.assertIn("vision_1024 skipped (HTTP 400", stdout)

        # Verify decode_greedy_draft captured tok_per_round & ms_per_round via /stats delta
        gd = summaries["decode/greedy_draft/low/code"]["median"]
        self.assertIsNotNone(gd["tok_per_round"])
        self.assertGreater(gd["tok_per_round"], 1.0)
        self.assertIsNotNone(gd["ms_per_round"])
        self.assertIsNotNone(gd["time_to_content_ms"])
        self.assertIsNotNone(gd["itl_p50_ms"])
        self.assertIsNotNone(gd["itl_p95_ms"])

        # Verify cold_ple_run1_tps < warm_median_tps (first run simulated 2.5x slower)
        pc2k = summaries["prefill_cold/2K"]
        self.assertIsNotNone(pc2k["cold_ple_run1_tps"])
        self.assertIsNotNone(pc2k["warm_median_tps"])
        self.assertLess(pc2k["cold_ple_run1_tps"], pc2k["warm_median_tps"])
        # Verify calibration guaranteed actual prompt_tokens >= 2048 and <= 2048*1.02
        self.assertGreaterEqual(pc2k["median"]["prompt_tokens"], 2048)
        self.assertLessEqual(pc2k["median"]["prompt_tokens"], 2048 * 1.02)

        # Verify cached RAM & Disk metrics and honest tail_prefill_tps
        ram2k = summaries["prefill_cached/slot_ram/2K/short"]
        self.assertEqual(ram2k["cache_tier"], "slot_ram")
        self.assertFalse(ram2k["cache_hit_warn"])
        self.assertGreater(ram2k["median"]["ttft_speedup"], 1.5)
        self.assertLess(ram2k["median"]["uncached_tokens"], 200)

        disk2k = summaries["prefill_cached/disk/2K/short"]
        self.assertEqual(disk2k["cache_tier"], "disk")
        self.assertFalse(disk2k["cache_hit_warn"])
        self.assertTrue(disk2k["disk_saved_observed"])

        # Verify end verdict + peak RAM
        end = [r for r in rows if r["record"] == "end"][0]
        self.assertEqual(end["verdict"], "PASS")
        self.assertEqual(end["parity_passed"], 2)
        self.assertEqual(end["parity_total"], 2)
        self.assertGreater(end["peak_ram_gib"], 21.0)

        # Verify paired parity sequence: greedy_plain(P) -> 1-token flush -> greedy_draft(P) on byte-identical P
        par_reqs = [
            (i, req) for i, req in enumerate(srv.seen)
            if "[fb-par " in _extract_messages_text(req["body"]["messages"])[1]
        ]
        self.assertEqual(len(par_reqs), 4)  # 2 efforts (low, high) * (plain + draft)
        for pair_idx in (0, 2):
            idx_p, req_p = par_reqs[pair_idx]
            idx_d, req_d = par_reqs[pair_idx + 1]
            self.assertEqual(req_p["body"]["enable_drafter"], False)
            self.assertEqual(req_d["body"]["enable_drafter"], True)
            self.assertEqual(req_p["body"]["messages"], req_d["body"]["messages"])
            # 1-token flush request sits strictly between plain and draft
            between = srv.seen[idx_p + 1:idx_d]
            self.assertTrue(
                any(b["body"].get("max_tokens") == 1 and "[fb-flush " in _extract_messages_text(b["body"]["messages"])[1]
                    for b in between),
                msg="expected 1-token flush between paired greedy_plain and greedy_draft",
            )

        # Verify sampled decode modes pin T=1.0, top_p=0.95, top_k=20 and fixed seeds 42, 43
        sampled = [
            req["body"] for req in srv.seen
            if "[fb-dec " in _extract_messages_text(req["body"]["messages"])[1]
            and req["body"].get("temperature") == 1.0
        ]
        self.assertGreaterEqual(len(sampled), 4)
        for b in sampled:
            self.assertEqual((b["temperature"], b["top_p"], b["top_k"]), (1.0, 0.95, 20))
            self.assertIn(b["seed"], (42, 43))

        # Verify cold prefill requests all start with unique nonces and zero cache hits
        cold_reqs = [
            _extract_messages_text(req["body"]["messages"])[1][:40]
            for req in srv.seen
            if "[fb-cold " in _extract_messages_text(req["body"]["messages"])[1]
        ]
        self.assertEqual(len(cold_reqs), len(set(cold_reqs)))

        # Verify cached prefill requests use anchor layout [{"role": "system"}, {"role": "user"}]
        cached_reqs = [
            req["body"]["messages"] for req in srv.seen
            if len(req["body"]["messages"]) == 2 and req["body"]["messages"][0]["role"] == "system"
            and "[fb-short " in req["body"]["messages"][1]["content"]
        ]
        self.assertGreaterEqual(len(cached_reqs), 2)

        # Verify heterogeneous batch requests (varied prompt sizes, distinct seeds, simultaneous arrival)
        batch_reqs = [
            req for req in srv.seen
            if "[fb-bat " in _extract_messages_text(req["body"]["messages"])[1]
        ]
        batch_seeds = [req["body"]["seed"] for req in batch_reqs]
        self.assertGreater(len(set(batch_seeds)), 4)
        batch_lens = [len(_extract_messages_text(req["body"]["messages"])[1]) for req in batch_reqs]
        self.assertGreater(max(batch_lens), min(batch_lens) * 1.5)

        # STRICT PRIVACY CHECK: zero API keys, zero prompt text, zero model output text
        for blob in (stdout, raw_jsonl):
            self.assertNotIn(SECRET_KEY, blob)
            self.assertNotIn("AsyncRateLimiter", blob)
            self.assertNotIn("19 * 23", blob)
            self.assertNotIn(SENTINEL_REASONING, blob)
            self.assertNotIn(SENTINEL_CONTENT, blob)
            self.assertNotIn("base64", blob)

    def test_ram_pool_tier_tagged_honestly_and_two_phase_seed_restore(self):
        srv = self._serve(ferro_mode=True, drafter=False, prefix_disk=True, ram_pool=True, slots=2, ctx_size=16384)
        url = "http://127.0.0.1:%d/v1" % srv.server_address[1]

        # Single-session eviction hits ram_pool (cached_n > 0 with delta_disk_hits == 0)
        j1 = os.path.join(self.tmpdir.name, "rampool.jsonl")
        code, stdout = _run_cli([
            "run", "--base-url", url, "--key-env", KEY_ENV,
            "--tests", "prefill_cached", "--runs", "1", "--depths", "2K", "--cached-tails", "short",
            "--disk-flush-timeout", "0.3", "--disk-flush-poll", "0.02", "--no-warmup", "--skip-host-check",
            "--jsonl", j1,
        ])
        self.assertEqual(code, 0, stdout)
        rows = _read_jsonl(j1)
        summaries = {r["key"]: r for r in rows if r["record"] == "summary"}
        self.assertIn("prefill_cached/ram_pool/2K/short", summaries)
        self.assertEqual(summaries["prefill_cached/ram_pool/2K/short"]["cache_tier"], "ram_pool")

        # Two-phase seed -> simulated server restart -> restore proves true cold-process disk restore!
        state_file = os.path.join(self.tmpdir.name, "cache_state.json")
        c_seed, out_seed = _run_cli([
            "run", "--base-url", url, "--key-env", KEY_ENV,
            "--depths", "2K", "--cache-phase", "seed", "--cache-state", state_file,
            "--disk-flush-timeout", "0.3", "--disk-flush-poll", "0.02", "--skip-host-check",
        ])
        self.assertEqual(c_seed, 0, out_seed)
        with open(state_file, "r", encoding="utf-8") as fp:
            state_raw = fp.read()
        # State manifest stores only {depth, salt, n_blocks}, NEVER prompt text!
        state_obj = json.loads(state_raw)
        self.assertEqual(len(state_obj["entries"]), 1)
        self.assertEqual(set(state_obj["entries"][0].keys()), {"depth", "salt", "n_blocks"})
        self.assertNotIn("distributed systems", state_raw)

        # Wipe volatile RAM (simulating full server restart)
        srv.simulate_restart()

        j_res = os.path.join(self.tmpdir.name, "restore.jsonl")
        c_res, out_res = _run_cli([
            "run", "--base-url", url, "--key-env", KEY_ENV,
            "--cache-phase", "restore", "--cache-state", state_file,
            "--skip-host-check", "--jsonl", j_res,
        ])
        self.assertEqual(c_res, 0, out_res)
        res_rows = _read_jsonl(j_res)
        res_sums = {r["key"]: r for r in res_rows if r["record"] == "summary"}
        self.assertIn("prefill_cached/disk/2K/short", res_sums)
        self.assertEqual(res_sums["prefill_cached/disk/2K/short"]["cache_tier"], "disk")

    def test_vision_200_sends_unique_1024_pngs(self):
        srv = self._serve(ferro_mode=True, drafter=False, vision_ok=True, slots=2, ctx_size=8192)
        url = "http://127.0.0.1:%d/v1" % srv.server_address[1]
        jsonl = os.path.join(self.tmpdir.name, "vis.jsonl")
        code, stdout = _run_cli([
            "run", "--base-url", url, "--key-env", KEY_ENV,
            "--tests", "vision", "--runs", "2", "--no-warmup", "--skip-host-check", "--jsonl", jsonl,
        ])
        self.assertEqual(code, 0, stdout)
        urls = [
            p["image_url"]["url"]
            for req in srv.seen
            for m in req["body"]["messages"]
            if isinstance(m["content"], list)
            for p in m["content"]
            if p.get("type") == "image_url"
        ]
        self.assertEqual(len(urls), 2)
        self.assertEqual(len(set(urls)), 2)
        self.assertNotIn("base64", stdout)
        self.assertNotIn("base64", _read_text(jsonl))

    def test_generic_openai_compat_mode_without_stats(self):
        srv = self._serve(ferro_mode=False, drafter=False, prefix_disk=False, slots=2, ctx_size=8192)
        url = "http://127.0.0.1:%d/v1" % srv.server_address[1]
        jsonl = os.path.join(self.tmpdir.name, "openai.jsonl")
        code, stdout = _run_cli([
            "run", "--base-url", url, "--model", "mlx-qwen", "--key-env", KEY_ENV,
            "--profile", "quick", "--runs", "2", "--depths", "2K", "--efforts", "none",
            "--gen-tokens", "10", "--deep-gen-tokens", "10", "--skip-host-check", "--jsonl", jsonl,
        ])
        self.assertEqual(code, 0, stdout)
        rows = _read_jsonl(jsonl)
        meta = [r for r in rows if r["record"] == "meta"][0]
        self.assertEqual(meta["engine"], "openai_compat")
        self.assertEqual(meta["server"]["model"], "mlx-qwen")
        # Never sends Ferro-only enable_drafter to generic OpenAI server
        for req in srv.seen:
            self.assertNotIn("enable_drafter", req["body"])
            self.assertNotIn("reasoning_effort", req["body"])
        summaries = {r["key"]: r for r in rows if r["record"] == "summary"}
        self.assertIn("decode/greedy_plain/none/code", summaries)
        self.assertIn("prefill_cold/2K", summaries)
        self.assertIn("batch/c2", summaries)
        self.assertIsNotNone(summaries["prefill_cold/2K"]["median"]["cold_prefill_tps"])

    def test_parity_failure_sets_exit_code_1(self):
        srv = self._serve(ferro_mode=True, drafter=True, parity_diverge=True, slots=2, ctx_size=8192)
        url = "http://127.0.0.1:%d/v1" % srv.server_address[1]
        jsonl = os.path.join(self.tmpdir.name, "parfail.jsonl")
        code, stdout = _run_cli([
            "run", "--base-url", url, "--key-env", KEY_ENV,
            "--tests", "decode", "--runs", "1", "--domains", "code", "--efforts", "low",
            "--gen-tokens", "10", "--no-warmup", "--skip-host-check", "--jsonl", jsonl,
        ])
        self.assertEqual(code, 1, stdout)
        rows = _read_jsonl(jsonl)
        par = [r for r in rows if r["record"] == "parity"][0]
        self.assertFalse(par["match"])
        self.assertNotEqual(par["plain_sha256"], par["draft_sha256"])
        end = [r for r in rows if r["record"] == "end"][0]
        self.assertEqual(end["verdict"], "FAIL")
        self.assertEqual(end["parity_fails"], 1)

    def test_secret_redaction_on_401_and_missing_key_env(self):
        srv = self._serve(ferro_mode=True, auth_401=True)
        url = "http://127.0.0.1:%d/v1" % srv.server_address[1]
        jsonl = os.path.join(self.tmpdir.name, "auth401.jsonl")
        code, stdout = _run_cli([
            "run", "--base-url", url, "--model", "stub", "--key-env", KEY_ENV,
            "--tests", "canary,decode", "--no-warmup", "--skip-host-check", "--jsonl", jsonl,
        ])
        self.assertEqual(code, 1)
        raw_jsonl = _read_text(jsonl)
        for blob in (stdout, raw_jsonl):
            self.assertIn("«key»", blob)
            self.assertNotIn(SECRET_KEY, blob)

        # Missing env var -> exit 2
        err_buf = io.StringIO()
        old_err = sys.stderr
        sys.stderr = err_buf
        try:
            code2, out2 = _run_cli(["run", "--base-url", url, "--model", "stub", "--key-env", KEY_ENV], env_key=None)
        finally:
            sys.stderr = old_err
        self.assertEqual(code2, 2)
        self.assertEqual(out2, "")
        self.assertIn(KEY_ENV, err_buf.getvalue())


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)

    def _write_run(self, name, *, kv="q8_0", chip="Apple M5 Max", decode_tps=220.0, cold_tps=5000.0,
                   cached_ttft=40.0, tail_tps=4500.0, agg_tps=600.0, min_slot=145.0, peak_ram=21.0,
                   parity_fails=0):
        path = os.path.join(self.tmpdir.name, name)
        rows = [
            {
                "record": "meta",
                "schema": ferro_bench.SCHEMA,
                "profile": "standard",
                "engine": "ferro",
                "host": {"chip": chip},
                "server": {
                    "model": "qwen4-s1",
                    "fingerprint": "hivengine-0.5.0-16c9810",
                    "config": {
                        "kv_dtype": kv,
                        "act_dtype": "f16",
                        "prefill_chunk": 4096,
                        "drafter": True,
                        "drafter_dtype": "int8",
                    },
                },
                "warnings": [],
            },
            {
                "record": "summary",
                "test": "decode_greedy_draft",
                "key": "decode/greedy_draft/low/code",
                "n_ok": 3, "n_total": 3,
                "median": {"server_decode_tps": decode_tps, "itl_p95_ms": 6.2},
            },
            {
                "record": "summary",
                "test": "prefill_cold",
                "key": "prefill_cold/32K",
                "n_ok": 3, "n_total": 3,
                "median": {"cold_prefill_tps": cold_tps},
                "warm_median_tps": cold_tps * 1.05,
            },
            {
                "record": "summary",
                "test": "prefill_cached",
                "key": "prefill_cached/slot_ram/32K/short",
                "n_ok": 3, "n_total": 3,
                "median": {"ttft_ms": cached_ttft, "tail_prefill_tps": tail_tps},
            },
            {
                "record": "summary",
                "test": "batch_c4",
                "key": "batch/c4",
                "n_ok": 3, "n_total": 3,
                "median": {"agg_tps": agg_tps, "per_slot_min_tps": min_slot},
            },
            {
                "record": "end",
                "wall_s": 120.0,
                "peak_ram_gib": peak_ram,
                "canary_fails": 0,
                "parity_passed": 6 - parity_fails,
                "parity_total": 6,
                "parity_fails": parity_fails,
                "verdict": "PASS" if parity_fails == 0 else "FAIL",
            },
        ]
        with open(path, "w", encoding="utf-8") as fp:
            for r in rows:
                fp.write(json.dumps(r) + "\n")
        return path

    def test_compare_clean_gain_and_regression(self):
        base = self._write_run("base.jsonl")
        gain = self._write_run("gain.jsonl", decode_tps=235.0, cached_ttft=35.0)
        regr = self._write_run("regr.jsonl", decode_tps=205.0, cached_ttft=46.0, peak_ram=22.0)

        code_g, out_g = _run_cli(["compare", base, gain, "--fail-on-regression"])
        self.assertEqual(code_g, 0, out_g)
        self.assertIn("**GAIN**", out_g)
        self.assertNotIn("CONFIG MISMATCH", out_g)

        code_r, out_r = _run_cli(["compare", base, regr, "--fail-on-regression"])
        self.assertEqual(code_r, 1, out_r)
        self.assertIn("**REGRESS**", out_r)
        self.assertIn("peak_ram_gib", out_r)

        # Without --fail-on-regression returns 0 while still printing REGRESS markers
        code_r0, out_r0 = _run_cli(["compare", base, regr])
        self.assertEqual(code_r0, 0)
        self.assertIn("**REGRESS**", out_r0)

    def test_compare_config_mismatch_guard_and_allow_mismatch(self):
        base = self._write_run("base.jsonl", kv="q8_0", chip="Apple M5 Max")
        diff = self._write_run("diff.jsonl", kv="f16", chip="Apple M5 Ultra")

        code_block, out_block = _run_cli(["compare", base, diff, "--fail-on-regression"])
        self.assertEqual(code_block, 1, out_block)
        self.assertIn("CONFIG MISMATCH", out_block)
        self.assertIn("`kv_dtype`: `q8_0` -> `f16`", out_block)
        self.assertIn("`chip`: `Apple M5 Max` -> `Apple M5 Ultra`", out_block)

        code_allow, out_allow = _run_cli(["compare", base, diff, "--allow-mismatch", "--fail-on-regression"])
        self.assertEqual(code_allow, 0, out_allow)
        self.assertIn("CONFIG MISMATCH (allowed via --allow-mismatch)", out_allow)

    def test_compare_parity_failure_flags_regression(self):
        base = self._write_run("base.jsonl", parity_fails=0)
        bad = self._write_run("bad.jsonl", parity_fails=1)
        code, out = _run_cli(["compare", base, bad, "--fail-on-regression"])
        self.assertEqual(code, 1, out)
        self.assertIn("`gate/parity`", out)
        self.assertIn("**REGRESS**", out)


if __name__ == "__main__":
    unittest.main(verbosity=1)
