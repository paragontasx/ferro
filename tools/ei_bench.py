#!/usr/bin/env python3
"""Client-side benchmark for any OpenAI-compatible chat endpoint. Standard library only.

Works against any OpenAI-compatible server directly: only the base URL, the model name and the NAME of the
environment variable that holds the API key are given. The key's value is read from that variable, sent as a
Bearer header and never printed or written; any text the script prints or writes has it replaced by «key».
Prompt text and image bytes are never printed or written either.

Tests (in this order; --tests picks a subset):
  canary     "What is 19 * 23?" ; passes when the reply's content holds 437
  code       a short coding task
  prose      a 250-word story
  prefill3k  a long prompt of about 3,300 tokens (--targets), a short answer
  prefill25k a long prompt of about 25,500 tokens, a short answer
  pair       two prose requests sent at the same moment
  image      a 1024 x 1024 synthetic PNG made by this script, sent as a data URL, "describe in one sentence"

Every request starts with a unique prefix ("[ei-bench <random hex>]"), so no prefix cache can answer it, and the
image differs per run in its pixels (same size, same token count). Sampling: temperature 1.0, top_p 0.95, top_k 20.

Figures, all measured by this client:
  ttft_s      time from sending the request to the first content or reasoning token
  prefill_tps prompt_tokens / ttft_s (prompt_tokens from the server's usage)
  decode_tps  (completion_tokens - 1) / (time of last token - time of first token)
  pair: agg_tps = (sum over both of completion_tokens - 1) / (latest last token - earliest first token);
        sum_tps = the two decode_tps added (shown too; it overstates when one request ends first)
Each test runs --runs times (default 5) and a summary line gives the median of the runs that succeeded.

The prefill prompts are sized by a calibration step first: two tiny requests (max_tokens 1) give the fixed
overhead and the tokens per filler line from the server's own usage, so the targets hold for any tokenizer.

Every printed line carries the benchmark tag of §0.5: family=inkling2 drafter=on|off|none kv=16|8 images=n.

Example:
  python3 -I tools/ei_bench.py --base-url http://127.0.0.1:18650/v1 --model inkling2-mini \\
      --drafter on --kv 16 --jsonl ~/hivengine-runs/wb-on.jsonl
Exit status: 0 when every run succeeded and every canary passed, 1 otherwise, 2 on a usage error.
"""
import argparse
import json
import os
import secrets
import statistics
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

FAMILY = "inkling2"
TESTS = ("canary", "code", "prose", "prefill3k", "prefill25k", "pair", "image")
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

CANARY = "What is 19 * 23? Reply with just the number."
CODE = "Write a Python LRU cache class with get and put in O(1), no imports beyond collections. Code only."
PROSE = "Write a 250-word short story about a lighthouse keeper who finds a message in a bottle."
IMAGE_ASK = "Describe this image in one sentence."
PREFILL_ASK = "Below is a harbour log. Count roughly how many lines mention the fox, then say done.\n\n"
CALIB_LINES = 200


# ---------------------------------------------------------------- arithmetic (tested against a stub server)

def decode_rate(completion_tokens, t_first, t_last):
    """Tokens per second after the first token; None when it cannot be measured."""
    if completion_tokens is None or t_first is None or t_last is None:
        return None
    if completion_tokens < 2 or t_last <= t_first:
        return None
    return (completion_tokens - 1) / (t_last - t_first)


def prefill_rate(prompt_tokens, ttft):
    if not prompt_tokens or not ttft or ttft <= 0:
        return None
    return prompt_tokens / ttft


def pair_rates(results):
    """(agg_tps, sum_tps) for requests run at the same time; None where it cannot be measured."""
    ok = [r for r in results if r.get("t_first") is not None and r.get("t_last") is not None and r.get("ct")]
    if len(ok) != len(results) or not ok:
        return None, None
    span = max(r["t_last"] for r in ok) - min(r["t_first"] for r in ok)
    tokens = sum(r["ct"] - 1 for r in ok)
    agg = tokens / span if span > 0 and tokens > 0 else None
    rates = [decode_rate(r["ct"], r["t_first"], r["t_last"]) for r in ok]
    total = sum(rates) if all(x is not None for x in rates) else None
    return agg, total


def median(values):
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def calibrate_lines(pt_empty, pt_calib, calib_lines, target):
    """Filler lines needed for `target` prompt tokens, from two measured prompt sizes."""
    per_line = (pt_calib - pt_empty) / calib_lines
    if per_line <= 0:
        raise ValueError("calibration gave no tokens per line")
    return max(1, round((target - pt_empty) / per_line)), per_line


# ---------------------------------------------------------------- prompts and the image

def unique_prefix():
    return "[ei-bench %s] " % secrets.token_hex(8)


def filler(lines):
    return "".join(
        "Line %05d: the harbour lights flicker while the quick brown fox jumps over the lazy dog.\n" % i
        for i in range(lines))


def png_rgb(width, height, seed):
    """A synthetic RGB PNG: diagonal gradients shifted by `seed`, so each run's image has different bytes."""
    base = bytes(range(256)) * (width // 256 + 2)
    rows = []
    for y in range(height):
        row = bytearray(width * 3)
        r0 = (y + seed * 37) & 255
        g0 = (y * 3 + seed * 11) & 255
        row[0::3] = base[r0:r0 + width]
        row[1::3] = base[g0:g0 + width]
        row[2::3] = bytes([(y // 64 * 40 + seed * 53) & 255]) * width
        rows.append(b"\x00" + bytes(row))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"".join(rows), 6))
            + chunk(b"IEND", b""))


def image_data_url(seed, size=1024):
    import base64
    return "data:image/png;base64," + base64.b64encode(png_rgb(size, size, seed)).decode()


# ---------------------------------------------------------------- output

class Out:
    """Prints tagged lines and writes JSONL; replaces every secret with «key» in both."""

    def __init__(self, tag, secrets_, jsonl=None, stream=None):
        self.tag = tag
        self.secrets = [s for s in secrets_ if s]
        self.jsonl = jsonl
        self.stream = stream or sys.stdout
        self.lock = threading.Lock()

    def clean(self, text):
        for s in self.secrets:
            text = text.replace(s, "«key»")
        return text

    def line(self, images=0, **fields):
        parts = ["ei_bench", "family=%s" % FAMILY, "drafter=%s" % self.tag["drafter"], "kv=%s" % self.tag["kv"],
                 "images=%d" % images]
        for k, v in fields.items():
            if v is None:
                v = "-"
            elif isinstance(v, float):
                v = "%.3f" % v if abs(v) < 10 else "%.1f" % v
            parts.append("%s=%s" % (k, str(v).replace(" ", "_")))
        text = self.clean(" ".join(parts))
        with self.lock:
            print(text, file=self.stream, flush=True)
            if self.jsonl:
                row = dict(family=FAMILY, drafter=self.tag["drafter"], kv=self.tag["kv"], images=images)
                row.update(fields)
                self.jsonl.write(self.clean(json.dumps(row)) + "\n")
                self.jsonl.flush()


# ---------------------------------------------------------------- one streamed request

def stream_chat(url, model, key, content, max_tokens, timeout, extra=None):
    """Send one streamed chat request; returns timings and counts (never the prompt)."""
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    body.update(SAMPLING)
    if extra:
        body.update(extra)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    res = dict(t_first=None, t_last=None, ct=None, pt=None, usage="server", finish=None, text="", rchars=0,
               error=None)
    chunks = 0
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                d = json.loads(data)
                if d.get("error"):
                    res["error"] = "stream error: %s" % str(d["error"])[:200]
                    break
                if d.get("usage"):
                    res["ct"] = d["usage"].get("completion_tokens")
                    res["pt"] = d["usage"].get("prompt_tokens")
                for c in d.get("choices") or []:
                    delta = c.get("delta") or {}
                    piece = delta.get("content") or ""
                    rpiece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if piece or rpiece or delta.get("tool_calls"):
                        now = time.monotonic()
                        if res["t_first"] is None:
                            res["t_first"] = now
                        res["t_last"] = now
                        chunks += 1
                    res["text"] += piece
                    res["rchars"] += len(rpiece)
                    res["finish"] = c.get("finish_reason") or res["finish"]
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:  # noqa: BLE001 - the status alone is enough then
            detail = ""
        res["error"] = "HTTP %d %s" % (e.code, detail.replace("\n", " "))
    except Exception as e:  # noqa: BLE001 - a failed run is reported, the bench goes on
        res["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
    if res["ct"] is None and chunks:
        res["ct"], res["usage"] = chunks, "chunks"
    if res["t_first"] is not None:
        res["t_first"] -= t0
        res["t_last"] -= t0
    if res["error"] is None and res["t_first"] is None:
        res["error"] = "no token received"
    return res


# ---------------------------------------------------------------- the bench

class Bench:
    def __init__(self, args, key, out):
        self.a = args
        self.key = key
        self.out = out
        self.url = args.base_url.rstrip("/") + "/chat/completions"
        self.extra = json.loads(args.extra) if args.extra else None
        self.failed = 0
        self.canary_fail = 0

    def call(self, content, max_tokens):
        return stream_chat(self.url, self.a.model, self.key, content, max_tokens, self.a.timeout, self.extra)

    def report(self, test, i, r, images=0):
        if r["error"]:
            self.failed += 1
            self.out.line(images, test=test, run="%d/%d" % (i + 1, self.a.runs), error=r["error"])
            return
        fields = dict(test=test, run="%d/%d" % (i + 1, self.a.runs), prompt=r["pt"], ttft_s=r["t_first"],
                      prefill_tps=prefill_rate(r["pt"], r["t_first"]), gen=r["ct"],
                      decode_tps=decode_rate(r["ct"], r["t_first"], r["t_last"]), usage=r["usage"],
                      finish=r["finish"], reasoning_chars=r["rchars"])
        if test == "canary":
            ok = "437" in r["text"]
            fields["canary"] = "pass" if ok else "FAIL"
            if not ok:
                self.canary_fail += 1
        self.out.line(images, **fields)

    def summary(self, test, rs, images=0, **more):
        good = [r for r in rs if not r["error"]]
        self.out.line(images, test=test, summary="median_of_%d" % len(good), runs_ok="%d/%d" % (len(good), len(rs)),
                      prompt=median([r["pt"] for r in good]),
                      ttft_s=median([r["t_first"] for r in good]),
                      prefill_tps=median([prefill_rate(r["pt"], r["t_first"]) for r in good]),
                      decode_tps=median([decode_rate(r["ct"], r["t_first"], r["t_last"]) for r in good]), **more)

    def simple(self, test, ask, max_tokens):
        rs = []
        for i in range(self.a.runs):
            r = self.call(unique_prefix() + ask, max_tokens)
            self.report(test, i, r)
            rs.append(r)
            if test == "canary" and i == 0 and r["error"]:
                break   # no answer at all: the rest would fail the same way
        extra = {}
        if test == "canary":
            extra["canary_pass"] = "%d/%d" % (sum(1 for r in rs if not r["error"] and "437" in r["text"]), len(rs))
        self.summary(test, rs, **extra)
        return rs

    def calibrate(self):
        if self.a.no_calibrate:
            self.per_line, self.overhead = self.a.tokens_per_line, self.a.overhead
            return True
        a = self.call(unique_prefix() + PREFILL_ASK, 1)
        b = self.call(unique_prefix() + PREFILL_ASK + filler(CALIB_LINES), 1)
        # Only the server's prompt count is needed here. With max_tokens 1 a server may send no visible
        # token at all (MLX Serve does: its one token is a stripped marker), which is fine.
        errs = [r["error"] for r in (a, b) if r["error"] and r["error"] != "no token received"]
        if errs or not a["pt"] or not b["pt"]:
            self.failed += 1
            self.out.line(test="calibrate", error=errs[0] if errs else "the server reported no usage")
            return False
        self.overhead = a["pt"]
        _, self.per_line = calibrate_lines(a["pt"], b["pt"], CALIB_LINES, 1)
        self.out.line(test="calibrate", overhead_tokens=a["pt"], tokens_per_line=self.per_line)
        return True

    def prefill(self, test, target):
        lines = max(1, round((target - self.overhead) / self.per_line))
        rs = []
        for i in range(self.a.runs):
            r = self.call(unique_prefix() + PREFILL_ASK + filler(lines), self.a.prefill_tokens)
            self.report(test, i, r)
            rs.append(r)
        self.summary(test, rs, target=target)

    def pair(self):
        rs_all, aggs, sums = [], [], []
        for i in range(self.a.runs):
            gate = threading.Barrier(2)
            slots = [None, None]

            def one(k):
                gate.wait()
                slots[k] = self.call(unique_prefix() + PROSE, self.a.gen_tokens)

            ts = [threading.Thread(target=one, args=(k,)) for k in (0, 1)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            errs = [s["error"] for s in slots if s["error"]]
            if errs:
                self.failed += 1
                self.out.line(test="pair", run="%d/%d" % (i + 1, self.a.runs), error=errs[0])
                rs_all.append({"error": errs[0]})
                continue
            agg, total = pair_rates(slots)
            aggs.append(agg)
            sums.append(total)
            rs_all.append({"error": None})
            self.out.line(test="pair", run="%d/%d" % (i + 1, self.a.runs), agg_tps=agg, sum_tps=total,
                          gen="%s+%s" % (slots[0]["ct"], slots[1]["ct"]),
                          ttft_s="%.3f+%.3f" % (slots[0]["t_first"], slots[1]["t_first"]),
                          decode_tps="%.1f+%.1f" % tuple(decode_rate(s["ct"], s["t_first"], s["t_last"]) or 0
                                                         for s in slots))
        good = sum(1 for r in rs_all if not r["error"])
        self.out.line(test="pair", summary="median_of_%d" % good, runs_ok="%d/%d" % (good, len(rs_all)),
                      agg_tps=median(aggs), sum_tps=median(sums))

    def image(self):
        rs = []
        for i in range(self.a.runs):
            content = [{"type": "text", "text": unique_prefix() + IMAGE_ASK},
                       {"type": "image_url", "image_url": {"url": image_data_url(seed=i + 1 + secrets.randbelow(10**6))}}]
            r = self.call(content, self.a.image_tokens)
            self.report("image", i, r, images=1)
            rs.append(r)
        self.summary("image", rs, images=1, image="1024x1024")

    def run(self, tests):
        host = urllib.parse.urlsplit(self.a.base_url)
        where = "%s://%s%s" % (host.scheme, host.hostname or "", (":%d" % host.port) if host.port else "")
        self.out.line(test="start", endpoint=where, model=self.a.model, runs=self.a.runs, label=self.a.label,
                      sampling="t1.0/p0.95/k20", key_env=self.a.key_env or "none")
        t_start = time.monotonic()
        for t in tests:
            if t == "canary":
                if all(r["error"] for r in self.simple("canary", CANARY, self.a.canary_tokens)):
                    self.out.line(test="end", wall_s=time.monotonic() - t_start, failed_runs=self.failed,
                                  canary_fails=self.canary_fail, verdict="STOPPED_no_answer_to_the_canary")
                    return 1
            elif t == "code":
                self.simple("code", CODE, self.a.gen_tokens)
            elif t == "prose":
                self.simple("prose", PROSE, self.a.gen_tokens)
            elif t in ("prefill3k", "prefill25k"):
                if not hasattr(self, "per_line") and not self.calibrate():
                    continue
                self.prefill(t, self.a.targets[0] if t == "prefill3k" else self.a.targets[1])
            elif t == "pair":
                self.pair()
            elif t == "image":
                self.image()
        ok = self.failed == 0 and self.canary_fail == 0
        self.out.line(test="end", wall_s=time.monotonic() - t_start, failed_runs=self.failed,
                      canary_fails=self.canary_fail, verdict="ok" if ok else "FAILURES")
        return 0 if ok else 1


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base-url", required=True, help="up to and including /v1, e.g. http://127.0.0.1:18650/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--key-env", default=None, help="NAME of the environment variable holding the API key")
    p.add_argument("--drafter", required=True, choices=("on", "off", "none"), help="tag: the server's draft state")
    p.add_argument("--kv", default="16", choices=("32", "16", "8"), help="tag: the server's KV store bits")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--tests", default=",".join(TESTS), help="comma list from: " + ",".join(TESTS))
    p.add_argument("--targets", default="3300,25500", help="prefill prompt sizes in tokens")
    p.add_argument("--canary-tokens", type=int, default=2048)
    p.add_argument("--gen-tokens", type=int, default=1024, help="max_tokens for code, prose and pair")
    p.add_argument("--image-tokens", type=int, default=512)
    p.add_argument("--prefill-tokens", type=int, default=16)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--extra", default=None, help="JSON object merged into every request body")
    p.add_argument("--label", default="")
    p.add_argument("--jsonl", default=None, help="append one JSON row per printed line (no prompts, no key)")
    p.add_argument("--no-calibrate", action="store_true")
    p.add_argument("--tokens-per-line", type=float, default=22.0, help="with --no-calibrate")
    p.add_argument("--overhead", type=int, default=40, help="with --no-calibrate")
    a = p.parse_args(argv)
    a.tests_list = [t.strip() for t in a.tests.split(",") if t.strip()]
    bad = [t for t in a.tests_list if t not in TESTS]
    if bad:
        p.error("unknown test(s): %s" % ",".join(bad))
    try:
        a.targets = [int(x) for x in a.targets.split(",")]
        assert len(a.targets) == 2
    except (ValueError, AssertionError):
        p.error("--targets takes two whole numbers, e.g. 3300,25500")
    if a.runs < 1:
        p.error("--runs must be at least 1")
    if a.extra:
        try:
            assert isinstance(json.loads(a.extra), dict)
        except (ValueError, AssertionError):
            p.error("--extra must be a JSON object")
    return a


def main(argv=None, stream=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    key = None
    if a.key_env:
        key = os.environ.get(a.key_env)
        if not key:
            print("ei_bench: the environment variable %s is not set (give its NAME, not the key)" % a.key_env,
                  file=sys.stderr)
            return 2
    jsonl = open(os.path.expanduser(a.jsonl), "a") if a.jsonl else None
    try:
        out = Out({"drafter": a.drafter, "kv": a.kv}, [key], jsonl, stream)
        return Bench(a, key, out).run(a.tests_list)
    finally:
        if jsonl:
            jsonl.close()


if __name__ == "__main__":
    sys.exit(main())
