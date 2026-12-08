#!/usr/bin/env python3
"""Standardized client-side performance benchmark suite for Ferro (ferro-bench-v1).

Standard library only (Python 3.9+); zero third-party packages. Works against both Ferro
(auto-detecting GET /stats + SSE usage.timings + per-request enable_drafter) and any generic
OpenAI-compatible chat server (MLX Serve, llama.cpp, vLLM, etc.).

Privacy contract:
  - API keys are read ONLY from the environment variable named by --key-env, sent in the
    Authorization Bearer header, and scrubbed to «key» in every stdout line, stderr error,
    and JSONL record.
  - Prompt text, model outputs, and image bytes are NEVER printed or written to stdout,
    JSONL, or cache-state files (only counts, timings, SHA-256 digests, and labels).

Subcommands:
  run      Execute a benchmark profile (quick, standard, deep) and emit summary + JSONL.
  compare  Diff two ferro-bench-v1 JSONL files with config-mismatch and regression guards.

Exit codes:
  0  All tests and gates passed (or compare found no blocking regressions).
  1  Test failure, canary failure, greedy parity failure, or compare regression failure.
  2  CLI usage error or missing key environment variable.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import math
import os
import platform
import random
import secrets
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

SCHEMA = "ferro-bench-v1"
CACHE_STATE_SCHEMA = "ferro-bench-cache-state-v1"
GIB = float(1 << 30)

DOMAINS = ("code", "math", "prose")
EFFORT_CHOICES = ("low", "high", "none", "off")
SAMPLE_PARAMS = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
BATCH_CTX_LADDER = (512, 1024, 2048, 4096)

DECODE_MODES = (
    "decode_greedy_plain",
    "decode_greedy_draft",
    "decode_sample_plain",
    "decode_sample_draft",
)
VALID_TEST_NAMES = (
    "canary",
    "decode",
    "decode_greedy_plain",
    "decode_greedy_draft",
    "decode_sample_plain",
    "decode_sample_draft",
    "prefill_cold",
    "prefill_cached",
    "prefill_cached_ram",
    "prefill_cached_disk",
    "batch",
    "batch_c2",
    "batch_c4",
    "batch_c8",
    "batch_c4_plain",
    "vision",
    "vision_1024",
)

PROFILES = {
    "quick": {
        "runs": 2,
        "efforts": ["low"],
        "gen_tokens": 256,
        "high_gen_tokens": 1024,
        "deep_gen_tokens": 256,
        "domains": ["code"],
        "depths": [2048, 8192, 32768],
        "cached_tails": ["short"],
        "disk_cache": False,
        "concurrency": [2],
        "batch_plain": False,
        "vision": False,
    },
    "standard": {
        "runs": 3,
        "efforts": ["low", "high"],
        "gen_tokens": 512,
        "high_gen_tokens": 1024,
        "deep_gen_tokens": 256,
        "domains": ["code", "math", "prose"],
        "depths": [2048, 8192, 32768, 65536, 131072],
        "cached_tails": ["short", "turn"],
        "disk_cache": True,
        "concurrency": [2, 4, 8],
        "batch_plain": False,
        "vision": True,
    },
    "deep": {
        "runs": 5,
        "efforts": ["low", "high"],
        "gen_tokens": 512,
        "high_gen_tokens": 1024,
        "deep_gen_tokens": 256,
        "domains": ["code", "math", "prose"],
        "depths": [2048, 8192, 32768, 65536, 131072, 196608, 262144],
        "cached_tails": ["short", "turn"],
        "disk_cache": True,
        "concurrency": [2, 4, 8],
        "batch_plain": True,
        "vision": True,
    },
}

# ---------------------------------------------------------------- pinned prompts (never logged)

CANARY_PROMPT = "What is 19 * 23? Reply with just the number."

DOMAIN_PROMPTS = {
    "code": (
        "Review the following Python 3.11 asyncio rate limiter and retry worker. It has two serious bugs: "
        "a concurrency race condition that allows negative token balances under burst load, and flawed retry/cancellation "
        "handling. Perform three tasks in order:\n"
        "1. Diagnose both bugs precisely and trace an exact interleaving of two coroutines that triggers the race.\n"
        "2. Write a clean, production-ready fixed implementation using asyncio.Lock, time.monotonic(), bounded "
        "exponential backoff with jitter, and proper CancelledError propagation.\n"
        "3. Provide a thorough unittest.IsolatedAsyncioTestCase test suite covering burst contention, refill timing, "
        "retry exhaustion, and task cancellation.\n\n"
        "```python\n"
        "import asyncio, random, time\n\n"
        "class AsyncRateLimiter:\n"
        "    def __init__(self, rate: float, capacity: int):\n"
        "        self.rate = rate\n"
        "        self.capacity = capacity\n"
        "        self.tokens = float(capacity)\n"
        "        self.updated = time.time()\n\n"
        "    async def acquire(self, cost: int = 1) -> None:\n"
        "        now = time.time()\n"
        "        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)\n"
        "        self.updated = now\n"
        "        if self.tokens < cost:\n"
        "            wait = (cost - self.tokens) / self.rate\n"
        "            await asyncio.sleep(wait)\n"
        "        self.tokens -= cost\n\n"
        "async def run_with_retry(limiter, fn, max_retries=3, base_delay=0.1):\n"
        "    delay = base_delay\n"
        "    for attempt in range(max_retries):\n"
        "        await limiter.acquire()\n"
        "        try:\n"
        "            return await fn()\n"
        "        except BaseException:\n"
        "            if attempt == max_retries:\n"
        "                raise\n"
        "            await asyncio.sleep(delay + random.random())\n"
        "            delay *= 2\n"
        "```\n"
    ),
    "math": (
        "Solve all three problems below step-by-step, showing complete derivations and verifying boundary cases:\n"
        "Problem 1 (Combinatorics): Seven distinct network packets labeled 1 through 7 are routed to seven distinct "
        "nodes 1 through 7 in a bijection. How many routings satisfy BOTH: (a) no packet goes to its matching node "
        "(a derangement), AND (b) packets 1 and 2 are not swapped with each other (i.e. 1->2 and 2->1 do not both occur)? "
        "Derive a general inclusion-exclusion formula for n >= 3, check it explicitly for n = 3 and n = 4 by listing valid "
        "permutations, and evaluate for n = 7.\n"
        "Problem 2 (Recurrence): Find the closed-form solution for a_n = 3*a_{n-1} - 2*a_{n-2} + n with a_0 = 1 and a_1 = 4. "
        "Show the homogeneous and particular parts, prove the closed form by mathematical induction, and verify n = 0..6.\n"
        "Problem 3 (Stochastic Process): A biased coin lands Heads with probability p = 2/5 and Tails with probability 3/5. "
        "Using Markov-chain first-step analysis, compute both the expected number of flips E[T] and the variance Var(T) "
        "until two consecutive Heads appear. Check your general formulas in p at the boundary cases p = 1 and p = 1/2."
    ),
    "prose": (
        "Write a 750-word technical history and engineering analysis of deep-sea transoceanic telegraph cables between "
        "1858 and 1902. Cover gutta-percha insulation chemistry and pressure behavior, submarine signal attenuation and "
        "William Thomson's law of squares, the mirror galvanometer and siphon recorder, cable-laying vessel machinery "
        "such as SS Great Eastern's paying-out gear, and deep-ocean fault localization and repair grappling. Write in "
        "continuous, well-structured paragraphs of prose without bullet points or numbered headings."
    ),
}

COLD_PREFILL_ASK = (
    "Below is a heterogeneous engineering operations dossier containing telemetry logs, code modules, "
    "unified diffs, and JSON status snapshots. Analyze the recurring architectural risks, identify the "
    "highest-severity subsystems, and write a structured multi-paragraph remediation brief.\n\n"
)

SYSTEM_PREFIX_HEADER = (
    "You are a principal distributed systems engineer reviewing an archival operations dossier. "
    "Use only facts grounded in the dossier below when answering follow-up questions.\n\n"
)

IMAGE_ASK = (
    "Describe the color gradients, geometric bands, and visual structure of this image in two concise sentences."
)

# ---------------------------------------------------------------- diverse non-repeating corpus (~600 words)

_ADJECTIVES = (
    "adaptive", "aligned", "allocated", "ambient", "amortized", "anomalous", "asymmetric", "atomic",
    "auxiliary", "balanced", "banded", "batched", "binary", "bounded", "buffered", "bursty",
    "calibrated", "canonical", "cascading", "cached", "checkpointed", "clustered", "coherent", "compact",
    "compiled", "compressed", "concurrent", "consistent", "contended", "contiguous", "convergent", "coupled",
    "cyclic", "damped", "decoupled", "deferred", "degraded", "dense", "deterministic", "differential",
    "direct", "disjoint", "distributed", "divergent", "drained", "durable", "dynamic", "elastic",
    "encoded", "encrypted", "ephemeral", "evicted", "explicit", "external", "factored", "faulted",
    "federated", "filtered", "finite", "flushed", "forwarded", "fragmented", "frozen", "fused",
    "gated", "global", "granular", "guarded", "hashed", "headed", "hierarchical", "hot",
    "hybrid", "idempotent", "indexed", "indirect", "inline", "interleaved", "isolated", "iterative",
    "jittered", "journaled", "keyed", "layered", "lazy", "linear", "linked", "local",
    "locked", "logged", "logical", "masked", "materialized", "merged", "mirrored", "modular",
    "monotonic", "mutable", "nested", "nominal", "nonblocking", "normalized", "opaque", "ordered",
)

_NOUNS = (
    "accumulator", "adapter", "allocator", "anchor", "aperture", "arbiter", "archive", "arena",
    "array", "artifact", "assembler", "attestation", "audit", "backplane", "backpressure", "barrier",
    "batch", "beacon", "benchmark", "bitmap", "block", "bloomfilter", "boundary", "bracket",
    "branch", "bridge", "broker", "bucket", "buffer", "bus", "cacheline", "cadence",
    "calibrator", "callback", "canary", "capacitor", "capsule", "catalog", "channel", "checkpoint",
    "checksum", "chunk", "circuit", "clause", "client", "clock", "cluster", "codec",
    "collector", "column", "command", "commit", "compactor", "compiler", "conduit", "consensus",
    "consumer", "container", "context", "contract", "controller", "coordinator", "corpus", "counter",
    "cursor", "daemon", "datagram", "deadline", "decoder", "delta", "descriptor", "detector",
    "digest", "directory", "dispatcher", "domain", "drafter", "driver", "egress", "elevator",
    "emitter", "encoder", "endpoint", "enforcer", "engine", "envelope", "epoch", "estimator",
    "evaluator", "evictor", "executor", "exporter", "fabric", "failover", "fence", "fetcher",
    "fiber", "filter", "fingerprint", "fixture", "flusher", "footprint", "formatter", "frame",
    "frontier", "gateway", "generator", "governor", "gradient", "graph", "grid", "guard",
    "handler", "harbor", "hasher", "header", "heap", "heartbeat", "histogram", "horizon",
    "index", "ingress", "inspector", "instance", "interceptor", "interface", "interval", "invariant",
    "iterator", "journal", "kernel", "keyframe", "keystore", "kiosk", "ladder", "lane",
    "latch", "lattice", "ledger", "limiter", "linker", "listener", "loader", "lockfile",
    "logger", "lookup", "mailbox", "manifest", "mapper", "marker", "matrix", "mediator",
    "memory", "merger", "mesh", "metadata", "meter", "metric", "mirror", "module",
)

_VERBS = (
    "absorbs", "accelerates", "accumulates", "acknowledges", "acquires", "activates", "adapts", "adjudicates",
    "adjusts", "aggregates", "aligns", "allocates", "amortizes", "amplifies", "analyzes", "anchors",
    "annotates", "appends", "applies", "arbitrates", "archives", "assembles", "asserts", "assigns",
    "attaches", "audits", "augments", "authenticates", "balances", "batches", "benches", "binds",
    "bisects", "blocks", "boosts", "bounds", "branches", "bridges", "broadcasts", "buffers",
    "bypasses", "caches", "calculates", "calibrates", "cancels", "captures", "cascades", "catalogs",
    "chains", "channels", "checkpoints", "checks", "chunks", "clamps", "classifies", "clears",
    "clones", "coalesces", "collects", "combines", "commits", "compacts", "compares", "compiles",
    "compresses", "computes", "concatenates", "confirms", "connects", "consolidates", "constrains", "consumes",
    "converges", "coordinates", "copies", "correlates", "counts", "couples", "creates", "crosschecks",
    "cycles", "damps", "debounces", "decodes", "decomposes", "decouples", "decrements", "deduplicates",
    "defers", "deflates", "degrades", "delegates", "delivers", "demuxes", "deploys", "derives",
    "deserializes", "detects", "detours", "diagnoses", "diffs", "digests", "dispatches", "drains",
)

_SUBSYSTEMS = (
    "kv-store", "prefix-disk", "metal-cmd", "dflash-verify", "slot-sched", "token-mux", "mmap-ple", "sse-stream",
    "page-table", "ring-alloc", "logit-head", "rope-cache", "moe-router", "norm-fuse", "attn-tile", "quant-unpack",
    "disk-wal", "crc-guard", "ram-pool", "ckpt-grid", "vision-enc", "patch-proj", "batch-wave", "health-probe",
    "tls-edge", "auth-gate", "metric-sink", "trace-bus", "rate-bucket", "retry-loop", "grpc-proxy", "http-pool",
    "clock-sync", "lease-mgr", "raft-log", "snap-store", "bloom-idx", "compaction", "spill-queue", "deadletter",
    "schema-reg", "cfg-watch", "secret-box", "quota-enfrc", "canary-ctl", "rollout-drv", "alert-pipe", "diag-dump",
    "gpu-fence", "heap-trim", "io-uring", "pread-pool", "zstd-frame", "lz4-block", "crc32-lane", "sha-digest",
    "utf8-detok", "bpe-trie", "json-scan", "tool-parse", "think-gate", "stop-match", "seed-prng", "topp-sort",
    "cache-evict", "warm-prime", "cold-fault", "thermal-mon", "power-cap", "numa-pin", "dma-bridge", "pcie-lane",
    "nvme-queue", "fs-journal", "inode-map", "dir-lock", "sock-pair", "pipe-drain", "epol-loop", "kqueue-mux",
)

_REGIONS = (
    "us-west-1a", "us-west-2b", "us-east-1c", "us-central-4d", "eu-north-1a", "eu-west-3b", "eu-central-2c",
    "ap-northeast-1a", "ap-southeast-2b", "ap-south-1c", "sa-east-1a", "ca-central-1b", "me-central-1a",
    "lab-studio-01", "lab-studio-02", "lab-mbp-03", "rack-alpha-04", "rack-beta-05", "rack-gamma-06", "edge-lon-07",
    "edge-fra-08", "edge-nrt-09", "edge-sjc-10", "edge-iad-11", "edge-sin-12", "edge-syd-13", "edge-yyz-14",
    "pod-metal-15", "pod-metal-16", "pod-metal-17", "zone-copper-18", "zone-cobalt-19", "zone-quartz-20",
)

_ADVERBS = (
    "acutely", "aggressively", "asymmetrically", "atomically", "briefly", "cleanly", "coherently", "consistently",
    "continuously", "deterministically", "directly", "durably", "eagerly", "efficiently", "evenly", "explicitly",
    "gracefully", "gradually", "immediacy", "implicitly", "incrementally", "independently", "intermittently", "lazily",
    "linearly", "locally", "monotonically", "narrowly", "nominally", "optimally", "partially", "periodically",
    "persistently", "predictably", "proactively", "quietly", "rapidly", "reliably", "repeatedly", "safely",
    "selectively", "sequentially", "silently", "smoothly", "sparsely", "stably", "steadily", "strictly",
    "subtly", "synchronously", "tightly", "transiently", "transparently", "uniformly", "urgently", "visibly",
)

_STATUSES = (
    "nominal", "elevated", "saturated", "throttled", "recovering", "degraded", "stalled", "rebalancing",
    "warming", "draining", "checkpointing", "verifying", "flushing", "compacting", "replaying", "quiescent",
)

_DOMAINS_EXT = (
    "telemetry", "scheduler", "compiler", "storage", "networking", "inference", "quantization", "consensus",
    "observability", "cryptography", "serialization", "compression", "virtualization", "orchestration",
    "replication", "partitioning", "loadbalancing", "caching", "prefetching", "pipelining", "vectorization",
    "profiling", "diagnostics", "checkpointing", "sandboxing", "provisioning", "migration", "federation",
    "multiplexing", "instrumentation", "backfilling", "autoscaling", "throttling", "sharding", "indexing",
    "dispatching", "routing", "buffering", "streaming", "framing", "decoding", "encoding", "filtering",
    "aggregation", "normalization", "validation", "attestation", "reconciliation", "arbitration", "hydration",
)


def _diverse_block(rng, idx):
    """Build one realistic, non-repeating engineering block (~28-34 tokens, ~125 chars)."""
    kind = idx & 3
    sub1 = rng.choice(_SUBSYSTEMS)
    sub2 = rng.choice(_SUBSYSTEMS)
    adj1 = rng.choice(_ADJECTIVES)
    adj2 = rng.choice(_ADJECTIVES)
    n1 = rng.choice(_NOUNS)
    n2 = rng.choice(_NOUNS)
    v1 = rng.choice(_VERBS)
    adv = rng.choice(_ADVERBS)
    reg = rng.choice(_REGIONS)
    stat = rng.choice(_STATUSES)
    dom = rng.choice(_DOMAINS_EXT)
    hex_id = "%06x%04x" % (rng.getrandbits(24), idx & 0xFFFF)
    val_a = rng.randint(12, 987)
    val_b = rng.randint(105, 8999)
    pct = rng.randint(10, 99)

    if kind == 0:
        return (
            "[LOG #%05d %s %s %s] %s=%s %dms q=%d: %s %s %s %s %s (%d%%).\n"
            % (idx, reg, dom, hex_id, sub1, stat, val_a, val_b % 256, adj1, n1, v1, adj2, n2, pct)
        )
    if kind == 1:
        fn_name = "%s_%s_%04x" % (n1[:7], n2[:7], rng.getrandbits(16))
        return (
            "def %s(x: int) -> int:  # %s %s %s\n"
            "    return (x * %d + %d) %% %d  # %s %s\n"
            % (fn_name, adj1, n1, hex_id[:8], (val_a % 31) + 3, val_b, val_b + 17, sub1, adv)
        )
    if kind == 2:
        line_no = 40 + (idx * 7) % 1800
        return (
            "@@ -%d,2 +%d,2 @@ %s/%s.rs\n"
            "- let %s = %s(%d); // %s\n"
            "+ let %s = %s(%d, 0x%s); // %s %s\n"
            % (
                line_no, line_no, dom, n1,
                n2, sub2.replace("-", "_"), val_a, stat,
                n2, sub2.replace("-", "_"), val_b, hex_id[:6], adv, v1,
            )
        )
    return (
        "{\"seq\":%d,\"id\":\"%s\",\"reg\":\"%s\",\"svc\":\"%s\",\"st\":\"%s\","
        "\"us\":%d,\"msg\":\"%s %s %s %s\"}\n"
        % (idx, hex_id, reg, sub1, stat, val_b, adj1, n1, v1, n2)
    )


def diverse_corpus(n_blocks, salt):
    """Generate `n_blocks` deterministic, non-repeating diverse engineering blocks."""
    if n_blocks <= 0:
        return ""
    rng = random.Random(str(salt))
    return "".join(_diverse_block(rng, i) for i in range(n_blocks))


def unique_prefix(tag="fb"):
    return "[%s %s] " % (tag, secrets.token_hex(8))


# ---------------------------------------------------------------- arithmetic & statistics

def percentile(values, p):
    """Linear-interpolated percentile (0..100) skipping None; None if empty."""
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (p / 100.0) * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (pos - lo) * (vals[hi] - vals[lo])


def median(values):
    vals = [float(v) for v in values if v is not None]
    return statistics.median(vals) if vals else None


def min_val(values):
    vals = [float(v) for v in values if v is not None]
    return min(vals) if vals else None


def max_val(values):
    vals = [float(v) for v in values if v is not None]
    return max(vals) if vals else None


def itl_stats(timestamps):
    """Return (itl_p50_ms, itl_p95_ms, gaps_ms) from monotonic chunk timestamps."""
    if not timestamps or len(timestamps) < 2:
        return None, None, []
    gaps_ms = [(timestamps[i] - timestamps[i - 1]) * 1000.0 for i in range(1, len(timestamps))]
    return percentile(gaps_ms, 50.0), percentile(gaps_ms, 95.0), gaps_ms


def decode_rate(completion_tokens, t_first, t_last):
    """Client decode tok/s: (ct - 1) / (t_last - t_first); None when unmeasurable."""
    if completion_tokens is None or t_first is None or t_last is None:
        return None
    if completion_tokens < 2 or t_last <= t_first:
        return None
    return (completion_tokens - 1) / (t_last - t_first)


def server_decode_rate(predicted_n, predicted_ms):
    """Server decode tok/s from usage.timings."""
    if not predicted_n or not predicted_ms or predicted_ms <= 0:
        return None
    return float(predicted_n) / (float(predicted_ms) / 1000.0)


def cold_prefill_rate(prompt_n, prompt_ms, ttft_ms, cached_n=0):
    """Cold prefill tok/s (valid only when cached_n == 0). Prefers server prompt_ms, falls back to ttft_ms."""
    if cached_n is not None and cached_n > 0:
        return None
    if not prompt_n or prompt_n <= 0:
        return None
    if prompt_ms is not None and prompt_ms > 0:
        return float(prompt_n) / (float(prompt_ms) / 1000.0)
    if ttft_ms is not None and ttft_ms > 0:
        return float(prompt_n) / (float(ttft_ms) / 1000.0)
    return None


def cache_hit_pct(cached_n, prompt_n):
    """Percentage of total prompt tokens served from cache."""
    if cached_n is None or not prompt_n or prompt_n <= 0:
        return None
    return 100.0 * float(cached_n) / float(prompt_n)


def tail_prefill_rate(prompt_n, cached_n, prompt_ms, ttft_ms=None):
    """Honest cached-prefill rate on uncached tail tokens only (NEVER prompt_n / ttft_s)."""
    if prompt_n is None:
        return None
    uncached = float(prompt_n) - float(cached_n or 0)
    if uncached <= 0:
        return None
    if prompt_ms is not None and prompt_ms > 0:
        return uncached / (float(prompt_ms) / 1000.0)
    if ttft_ms is not None and ttft_ms > 0:
        return uncached / (float(ttft_ms) / 1000.0)
    return None


def ttft_speedup(cold_ttft_ms, cached_ttft_ms):
    if not cold_ttft_ms or not cached_ttft_ms or cold_ttft_ms <= 0 or cached_ttft_ms <= 0:
        return None
    return float(cold_ttft_ms) / float(cached_ttft_ms)


def draft_accept_rate(draft_accepted_n, draft_n):
    if draft_accepted_n is None or not draft_n or draft_n <= 0:
        return None
    return float(draft_accepted_n) / float(draft_n)


def tok_per_round(draft_accepted_n, rounds):
    """Mean committed tokens per verify round: (accepted + rounds) / rounds."""
    if draft_accepted_n is None or not rounds or rounds <= 0:
        return None
    return float(draft_accepted_n + rounds) / float(rounds)


def ms_per_round(predicted_ms, rounds):
    """Mean server decode milliseconds per verify round."""
    if not predicted_ms or predicted_ms <= 0 or not rounds or rounds <= 0:
        return None
    return float(predicted_ms) / float(rounds)


def cold_warm_split(values):
    """Return (cold_ple_run1, warm_median, overall_median) from ordered run values."""
    if not values:
        return None, None, None
    run1 = float(values[0]) if values[0] is not None else None
    warm = median(values[1:]) if len(values) > 1 else None
    overall = median(values)
    return run1, warm, overall


def batch_rates(results):
    """Compute concurrent batch throughput and latency distribution across C slot results.

    Accepts result dicts with:
      ct, t_first_abs (or t_first), t_last_abs (or t_last),
      and optional ttft_ms, itl_gaps_ms, itl_p95_ms, error.
    """
    empty = {
        "agg_tps": None,
        "per_slot_p50_tps": None,
        "per_slot_min_tps": None,
        "sum_tps": None,
        "ttft_p50_ms": None,
        "ttft_p95_ms": None,
        "itl_p95_ms": None,
    }
    if not results:
        return empty
    ok = []
    for r in results:
        if r.get("error"):
            return empty
        tf = r.get("t_first_abs") if r.get("t_first_abs") is not None else r.get("t_first")
        tl = r.get("t_last_abs") if r.get("t_last_abs") is not None else r.get("t_last")
        ct = r.get("ct")
        if tf is None or tl is None or not ct:
            return empty
        ok.append((r, tf, tl, ct))

    span = max(tl for _, _, tl, _ in ok) - min(tf for _, tf, _, _ in ok)
    tokens = sum(ct - 1 for _, _, _, ct in ok)
    agg = (float(tokens) / span) if (span > 0 and tokens > 0) else None

    slot_tps = [decode_rate(ct, tf, tl) for _, tf, tl, ct in ok]
    valid_tps = [x for x in slot_tps if x is not None]
    sum_tps = sum(valid_tps) if len(valid_tps) == len(ok) else None
    p50_tps = percentile(valid_tps, 50.0) if valid_tps else None
    min_tps = min(valid_tps) if valid_tps else None

    ttfts = []
    for r, tf, _, _ in ok:
        if r.get("ttft_ms") is not None:
            ttfts.append(r["ttft_ms"])
        elif r.get("t_first") is not None and r.get("t_first_abs") is None:
            ttfts.append(r["t_first"] * 1000.0)
    ttft_p50 = percentile(ttfts, 50.0)
    ttft_p95 = percentile(ttfts, 95.0)

    pooled_gaps = []
    for r, _, _, _ in ok:
        if r.get("itl_gaps_ms"):
            pooled_gaps.extend(r["itl_gaps_ms"])
    if pooled_gaps:
        batch_itl_p95 = percentile(pooled_gaps, 95.0)
    else:
        slot_p95s = [r.get("itl_p95_ms") for r, _, _, _ in ok if r.get("itl_p95_ms") is not None]
        batch_itl_p95 = percentile(slot_p95s, 95.0) if slot_p95s else None

    return {
        "agg_tps": agg,
        "per_slot_p50_tps": p50_tps,
        "per_slot_min_tps": min_tps,
        "sum_tps": sum_tps,
        "ttft_p50_ms": ttft_p50,
        "ttft_p95_ms": ttft_p95,
        "itl_p95_ms": batch_itl_p95,
    }


def calibrate_blocks(target, overhead, tok_per_block, probe_fn=None, safety_margin=1.002, max_over_pct=0.02):
    """Calculate diverse_corpus block count so actual_prompt_tokens >= target (within [target, target*(1+max_over_pct)]).

    If probe_fn(n_blocks) -> actual_prompt_tokens is provided, performs 1 refinement step when actual < target
    or actual > target * (1 + max_over_pct).
    """
    if tok_per_block <= 0:
        raise ValueError("calibration gave non-positive tokens per block")
    needed = max(1, int(math.ceil((target * safety_margin - overhead) / tok_per_block)))
    if probe_fn is None:
        return needed, tok_per_block
    actual = probe_fn(needed)
    if actual is None or actual <= overhead:
        return needed, tok_per_block
    if actual >= target and actual <= target * (1.0 + max_over_pct):
        return needed, (actual - overhead) / float(needed)
    refined_tpb = (actual - overhead) / float(needed)
    if refined_tpb <= 0:
        return needed, tok_per_block
    margin = min(safety_margin, 1.0 + max_over_pct * 0.25)
    refined_n = max(1, int(math.ceil((target * margin - overhead) / refined_tpb)))
    return refined_n, refined_tpb


def depth_label(depth):
    if depth >= 1024 and depth % 1024 == 0:
        return "%dK" % (depth // 1024)
    return str(depth)


def parse_depth_token(raw):
    s = raw.strip().upper()
    if s.endswith("K"):
        return int(round(float(s[:-1]) * 1024))
    return int(s)


def digest_output(reasoning_text, content_text):
    h = hashlib.sha256()
    h.update((reasoning_text or "").encode("utf-8"))
    h.update(b"\x00")
    h.update((content_text or "").encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------- synthetic 1024x1024 PNG (stdlib only)

def png_rgb(width, height, seed):
    """Deterministic synthetic RGB PNG with diagonal gradients shifted by seed."""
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
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"".join(rows), 6))
        + chunk(b"IEND", b"")
    )


def image_data_url(seed, size=1024):
    return "data:image/png;base64," + base64.b64encode(png_rgb(size, size, seed)).decode("ascii")


# ---------------------------------------------------------------- host & quiet-machine inspection (read-only)

def _run_cmd(argv, timeout=3.0):
    try:
        out = subprocess.check_output(argv, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", "replace").strip()
    except Exception:
        return None


def collect_host_info():
    chip = None
    os_str = platform.platform()
    if sys.platform == "darwin":
        chip = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        name = _run_cmd(["sw_vers", "-productName"])
        ver = _run_cmd(["sw_vers", "-productVersion"])
        bld = _run_cmd(["sw_vers", "-buildVersion"])
        if name and ver:
            os_str = "%s %s (%s)" % (name, ver, bld) if bld else "%s %s" % (name, ver)
    if not chip:
        chip = platform.processor() or platform.machine() or "unknown"
    here = os.path.dirname(os.path.abspath(__file__))
    git_sha = _run_cmd(["git", "-C", here, "rev-parse", "--short", "HEAD"])
    return {
        "hostname": socket.gethostname(),
        "chip": chip,
        "os": os_str,
        "git_sha": git_sha,
    }


def _listening_pid_for_port(port):
    if not port:
        return None
    out = _run_cmd(["lsof", "-nP", "-iTCP:%d" % port, "-sTCP:LISTEN", "-t"])
    if not out:
        return None
    pids = set()
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.add(int(line))
    return pids or None


def check_quiet_host(base_url, ps_lines=None, target_pids=None):
    """Read-only localhost process check. Never kills or stops any process.

    Flags noisy_host if any non-target process > 2.0 GiB RSS or active rustc/cargo/clang/mlx exists.
    `ps_lines` can be injected in tests (lines of '<pid> <rss_kib> <comm>').
    """
    parsed = urllib.parse.urlsplit(base_url)
    host = (parsed.hostname or "").lower()
    if ps_lines is None and host not in ("127.0.0.1", "localhost", "::1"):
        return {"checked": False, "noisy_host": False, "heavy_procs": [], "active_builders": []}

    skip_pids = {os.getpid()}
    if target_pids:
        skip_pids.update(target_pids)
    elif ps_lines is None:
        detected = _listening_pid_for_port(parsed.port)
        if detected:
            skip_pids.update(detected)

    if ps_lines is None:
        raw = _run_cmd(["ps", "-axo", "pid=,rss=,comm="])
        ps_lines = raw.splitlines() if raw else []

    builder_names = {"rustc", "cargo", "clang", "clang++", "mlx", "mlx_lm", "mlx_lm.server"}
    heavy = []
    builders = []
    for line in ps_lines:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid_s, rss_s, comm = parts
        if not pid_s.isdigit() or not rss_s.isdigit():
            continue
        pid = int(pid_s)
        if pid in skip_pids:
            continue
        rss_gib = int(rss_s) / float(1024 * 1024)
        base = os.path.basename(comm.strip()).lower()
        if rss_gib > 2.0:
            heavy.append({"pid": pid, "rss_gib": round(rss_gib, 2), "comm": base})
        if base in builder_names or base.startswith("mlx"):
            builders.append({"pid": pid, "rss_gib": round(rss_gib, 2), "comm": base})

    noisy = bool(heavy or builders)
    return {
        "checked": True,
        "noisy_host": noisy,
        "heavy_procs": heavy,
        "active_builders": builders,
    }


# ---------------------------------------------------------------- output & scrubbing

class Writer:
    """Thread-safe stdout + JSONL writer that scrubs all secrets to «key»."""

    def __init__(self, secrets_, jsonl_fp=None, stream=None):
        self.secrets = [s for s in (secrets_ or []) if s]
        self.jsonl_fp = jsonl_fp
        self.stream = stream or sys.stdout
        self.lock = threading.Lock()

    def clean(self, text):
        for s in self.secrets:
            text = text.replace(s, "«key»")
        return text

    def print_line(self, text):
        cleaned = self.clean(text)
        with self.lock:
            print(cleaned, file=self.stream, flush=True)

    def emit_jsonl(self, record):
        if self.jsonl_fp is None:
            return
        payload = self.clean(json.dumps(record, separators=(",", ":")))
        with self.lock:
            self.jsonl_fp.write(payload + "\n")
            self.jsonl_fp.flush()


def _fmt_num(val, decimals=1):
    if val is None:
        return "-"
    return ("%." + str(decimals) + "f") % float(val)


# ---------------------------------------------------------------- HTTP client (Ferro /stats + SSE chat)

def resolve_urls(base_url):
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        chat_url = base + "/chat/completions"
        root_url = base[:-3]
    else:
        chat_url = base + "/v1/chat/completions"
        root_url = base
    stats_url = root_url + "/stats"
    parsed = urllib.parse.urlsplit(root_url)
    endpoint = "%s://%s%s" % (parsed.scheme, parsed.hostname or "", (":%d" % parsed.port) if parsed.port else "")
    return chat_url, stats_url, endpoint


def fetch_stats(stats_url, key=None, timeout=15.0):
    """Query GET /stats. Returns (data_dict, status_code, error_str)."""
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(stats_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            data = json.loads(raw)
            if isinstance(data, dict) and "config" in data and "counters" in data:
                return data, resp.status, None
            return None, resp.status, "non-ferro stats payload"
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")[:200].replace("\n", " ")
        except Exception:
            detail = ""
        return None, e.code, "HTTP %d %s" % (e.code, detail)
    except Exception as e:
        return None, None, "%s: %s" % (type(e).__name__, str(e)[:200])


def stream_chat(url, model, key, messages, max_tokens, timeout, params=None):
    """Send one streamed POST /v1/chat/completions request. Never logs prompt/output text."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if params:
        body.update(params)

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, json.dumps(body).encode("utf-8"), headers)

    res = {
        "t_send_abs": None,
        "t_first_abs": None,
        "t_first_content_abs": None,
        "t_last_abs": None,
        "t_end_abs": None,
        "ttft_ms": None,
        "time_to_content_ms": None,
        "wall_s": None,
        "itl_p50_ms": None,
        "itl_p95_ms": None,
        "itl_gaps_ms": [],
        "pt": None,
        "ct": None,
        "cached_n": None,
        "reasoning_tokens": None,
        "content_tokens": None,
        "timings": {},
        "usage_source": "server",
        "finish_reason": None,
        "reasoning_text": "",
        "content_text": "",
        "http_status": None,
        "error": None,
    }

    chunk_times = []
    content_chunks = 0
    reasoning_chunks = 0
    t0 = time.monotonic()
    res["t_send_abs"] = t0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res["http_status"] = resp.status
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue
                d = json.loads(data)
                if d.get("error"):
                    res["error"] = "stream error: %s" % str(d["error"])[:220].replace("\n", " ")
                    break
                usage = d.get("usage")
                if isinstance(usage, dict):
                    res["pt"] = usage.get("prompt_tokens", res["pt"])
                    res["ct"] = usage.get("completion_tokens", res["ct"])
                    ptd = usage.get("prompt_tokens_details") or {}
                    if "cached_tokens" in ptd:
                        res["cached_n"] = ptd.get("cached_tokens")
                    ctd = usage.get("completion_tokens_details") or {}
                    if "reasoning_tokens" in ctd:
                        res["reasoning_tokens"] = ctd.get("reasoning_tokens")
                    if isinstance(usage.get("timings"), dict):
                        res["timings"] = dict(usage["timings"])
                        if res["timings"].get("prompt_n") is not None:
                            res["pt"] = res["timings"]["prompt_n"]
                        if res["timings"].get("cached_n") is not None:
                            res["cached_n"] = res["timings"]["cached_n"]
                        if res["timings"].get("predicted_n") is not None and res["ct"] is None:
                            res["ct"] = res["timings"]["predicted_n"]
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = delta.get("content") or ""
                    rpiece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    tcalls = delta.get("tool_calls")
                    has_content = bool(piece or tcalls)
                    has_any = bool(piece or rpiece or tcalls)
                    if has_any:
                        now = time.monotonic()
                        if res["t_first_abs"] is None:
                            res["t_first_abs"] = now
                        if has_content and res["t_first_content_abs"] is None:
                            res["t_first_content_abs"] = now
                        res["t_last_abs"] = now
                        chunk_times.append(now)
                        if has_content:
                            content_chunks += 1
                        else:
                            reasoning_chunks += 1
                    if piece:
                        res["content_text"] += piece
                    if rpiece:
                        res["reasoning_text"] += rpiece
                    if ch.get("finish_reason"):
                        res["finish_reason"] = ch["finish_reason"]
    except urllib.error.HTTPError as e:
        res["http_status"] = e.code
        try:
            detail = e.read().decode("utf-8", "replace")[:240].replace("\n", " ")
        except Exception:
            detail = ""
        res["error"] = "HTTP %d %s" % (e.code, detail)
    except Exception as e:
        res["error"] = "%s: %s" % (type(e).__name__, str(e)[:220].replace("\n", " "))

    t_end = time.monotonic()
    res["t_end_abs"] = t_end
    res["wall_s"] = t_end - t0

    if res["ct"] is None and chunk_times:
        res["ct"] = len(chunk_times)
        res["usage_source"] = "chunks"
        if res["reasoning_tokens"] is None:
            res["reasoning_tokens"] = reasoning_chunks
        if res["content_tokens"] is None:
            res["content_tokens"] = content_chunks
    else:
        if res["ct"] is not None:
            if res["reasoning_tokens"] is not None:
                res["content_tokens"] = max(0, int(res["ct"]) - int(res["reasoning_tokens"]))
            elif not res["reasoning_text"]:
                res["reasoning_tokens"] = 0
                res["content_tokens"] = int(res["ct"])
            else:
                res["content_tokens"] = content_chunks

    if res["t_first_abs"] is not None:
        res["ttft_ms"] = (res["t_first_abs"] - t0) * 1000.0
    if res["t_first_content_abs"] is not None:
        res["time_to_content_ms"] = (res["t_first_content_abs"] - t0) * 1000.0

    p50, p95, gaps = itl_stats(chunk_times)
    res["itl_p50_ms"] = p50
    res["itl_p95_ms"] = p95
    res["itl_gaps_ms"] = gaps

    if res["error"] is None and res["t_first_abs"] is None:
        res["error"] = "no token received"

    res["sha256"] = digest_output(res["reasoning_text"], res["content_text"])
    res["client_decode_tps"] = decode_rate(res["ct"], res["t_first_abs"], res["t_last_abs"])
    timings = res["timings"]
    res["server_decode_tps"] = server_decode_rate(timings.get("predicted_n"), timings.get("predicted_ms"))
    res["draft_n"] = timings.get("draft_n")
    res["draft_accepted_n"] = timings.get("draft_accepted_n")
    res["draft_accept_rate"] = draft_accept_rate(res["draft_accepted_n"], res["draft_n"])
    return res


# ---------------------------------------------------------------- benchmark runner

def _bytes_to_gib(n):
    if n is None:
        return None
    return round(float(n) / GIB, 3)


def _majority(items, default="miss"):
    vals = [x for x in items if x is not None]
    if not vals:
        return default
    counts = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


class FerroBench:
    def __init__(self, args, key, writer):
        self.a = args
        self.key = key
        self.w = writer
        self.chat_url, self.stats_url, self.endpoint = resolve_urls(args.base_url)
        self.extra = json.loads(args.extra) if args.extra else {}

        self.engine = "openai_compat"
        self.stats_start = None
        self.model = args.model
        self.fingerprint = None
        self.config = {}
        self.drafter_loaded = False
        self.peak_ram_gib = None
        self.footprint_gib = None

        self.failed = 0
        self.canary_fail = 0
        self.parity_fail = 0
        self.parity_passed = 0
        self.parity_total = 0
        self.warnings = []

        self.overhead_cold = None
        self.overhead_sys = None
        self.tok_per_block = None
        self.cold_ttft_by_depth = {}

    def _update_peak_ram(self, stats):
        if not stats:
            return
        mem = stats.get("memory") or {}
        pk = _bytes_to_gib(mem.get("peak_footprint_bytes"))
        fp = _bytes_to_gib(mem.get("footprint_bytes"))
        if pk is not None:
            if self.peak_ram_gib is None or pk > self.peak_ram_gib:
                self.peak_ram_gib = pk
        if fp is not None:
            self.footprint_gib = fp

    def _get_stats(self):
        if self.engine != "ferro":
            return None
        data, _, _ = fetch_stats(self.stats_url, self.key)
        self._update_peak_ram(data)
        return data

    def _effort_params(self, effort):
        if effort == "none" or not effort:
            return {}
        if effort == "off":
            return {"enable_thinking": False}
        return {"reasoning_effort": effort}

    def _build_params(self, temperature=0.0, top_p=None, top_k=None, seed=None, effort=None, enable_drafter=None):
        p = {"temperature": temperature}
        if top_p is not None:
            p["top_p"] = top_p
        if top_k is not None:
            p["top_k"] = top_k
        if seed is not None:
            p["seed"] = seed
        p.update(self._effort_params(effort))
        if self.engine == "ferro" and enable_drafter is not None:
            p["enable_drafter"] = bool(enable_drafter)
        if self.extra:
            p.update(self.extra)
        return p

    def single_call(self, messages, max_tokens, params):
        """Run one single-stream request with before/after /stats deltas in Ferro mode."""
        before = self._get_stats()
        res = stream_chat(self.chat_url, self.model, self.key, messages, max_tokens, self.a.timeout, params)
        after = self._get_stats()

        rounds = None
        disk_hits_delta = None
        disk_saved_delta = None
        disk_restored_delta = None
        if before and after:
            bc = before.get("counters") or {}
            ac = after.get("counters") or {}
            if "spec_decode_num_drafts_total" in ac and "spec_decode_num_drafts_total" in bc:
                rounds = max(0, int(ac["spec_decode_num_drafts_total"]) - int(bc["spec_decode_num_drafts_total"]))
            if "prefix_disk_hits_total" in ac and "prefix_disk_hits_total" in bc:
                disk_hits_delta = max(0, int(ac["prefix_disk_hits_total"]) - int(bc["prefix_disk_hits_total"]))
            if "prefix_disk_saved_total" in ac and "prefix_disk_saved_total" in bc:
                disk_saved_delta = max(0, int(ac["prefix_disk_saved_total"]) - int(bc["prefix_disk_saved_total"]))
            if "prefix_disk_restored_tokens_total" in ac and "prefix_disk_restored_tokens_total" in bc:
                disk_restored_delta = max(
                    0, int(ac["prefix_disk_restored_tokens_total"]) - int(bc["prefix_disk_restored_tokens_total"])
                )
            if res["draft_accepted_n"] is None and rounds:
                if "spec_decode_num_accepted_tokens_total" in ac and "spec_decode_num_accepted_tokens_total" in bc:
                    res["draft_accepted_n"] = max(
                        0,
                        int(ac["spec_decode_num_accepted_tokens_total"])
                        - int(bc["spec_decode_num_accepted_tokens_total"]),
                    )

        res["draft_rounds"] = rounds
        res["tok_per_round"] = tok_per_round(res["draft_accepted_n"], rounds) if rounds else None
        pred_ms = res["timings"].get("predicted_ms")
        if pred_ms is None and res["t_first_abs"] is not None and res["t_last_abs"] is not None:
            span_ms = (res["t_last_abs"] - res["t_first_abs"]) * 1000.0
            if span_ms > 0:
                pred_ms = span_ms
        res["ms_per_round"] = ms_per_round(pred_ms, rounds) if rounds else None
        res["disk_hits_delta"] = disk_hits_delta
        res["disk_saved_delta"] = disk_saved_delta
        res["disk_restored_delta"] = disk_restored_delta
        res["peak_ram_gib"] = self.peak_ram_gib
        return res

    def _run_record(self, test, run_idx, res, **meta_fields):
        timings = res.get("timings") or {}
        rec = {
            "record": "run",
            "test": test,
            "run_idx": run_idx,
            "domain": meta_fields.get("domain"),
            "mode": meta_fields.get("mode"),
            "effort": meta_fields.get("effort"),
            "depth": meta_fields.get("depth"),
            "tail": meta_fields.get("tail"),
            "cache_tier": meta_fields.get("cache_tier"),
            "client": {
                "ttft_ms": res["ttft_ms"],
                "time_to_content_ms": res["time_to_content_ms"],
                "itl_p50_ms": res["itl_p50_ms"],
                "itl_p95_ms": res["itl_p95_ms"],
                "wall_s": res["wall_s"],
                "client_decode_tps": res["client_decode_tps"],
                "usage_source": res["usage_source"],
            },
            "server": {
                "prompt_tokens": res["pt"],
                "cached_tokens": res["cached_n"],
                "completion_tokens": res["ct"],
                "reasoning_tokens": res["reasoning_tokens"],
                "content_tokens": res["content_tokens"],
                "finish_reason": res["finish_reason"],
                "prompt_ms": timings.get("prompt_ms"),
                "predicted_ms": timings.get("predicted_ms"),
                "server_decode_tps": res["server_decode_tps"],
                "peak_ram_gib": res.get("peak_ram_gib"),
            },
            "spec": {
                "draft_n": res["draft_n"],
                "draft_accepted_n": res["draft_accepted_n"],
                "draft_accept_rate": res["draft_accept_rate"],
                "draft_rounds": res.get("draft_rounds"),
                "tok_per_round": res.get("tok_per_round"),
                "ms_per_round": res.get("ms_per_round"),
            },
            "sha256_prefix": (res.get("sha256") or "")[:16] if not res["error"] else None,
            "error": res["error"],
        }
        for k, v in meta_fields.items():
            if k not in rec:
                rec[k] = v
        return rec

    def _emit_summary(self, test, key, n_ok, n_total, metric_series, extra=None):
        med = {}
        mn = {}
        mx = {}
        p10 = {}
        p90 = {}
        for k, vals in metric_series.items():
            med[k] = median(vals)
            mn[k] = min_val(vals)
            mx[k] = max_val(vals)
            if self.a.profile == "deep":
                p10[k] = percentile(vals, 10.0)
                p90[k] = percentile(vals, 90.0)
        row = {
            "record": "summary",
            "test": test,
            "key": key,
            "n_ok": n_ok,
            "n_total": n_total,
            "median": med,
            "min": mn,
            "max": mx,
        }
        if self.a.profile == "deep":
            row["p10"] = p10
            row["p90"] = p90
        if extra:
            row.update(extra)
        self.w.emit_jsonl(row)
        return row

    # ---- Case 0: meta, quiet-host guard, warmup, canary

    def init_header(self):
        stats, status, err = fetch_stats(self.stats_url, self.key)
        if stats is not None:
            self.engine = "ferro"
            self.stats_start = stats
            self._update_peak_ram(stats)
            self.model = self.a.model or stats.get("model") or "unknown"
            self.fingerprint = stats.get("fingerprint")
            sc = stats.get("config") or {}
            self.config = {
                "pack": sc.get("pack"),
                "ctx_size": int(sc.get("ctx_size") or self.a.ctx_size),
                "slots": int(sc.get("slots") or self.a.slots),
                "kv_dtype": sc.get("kv_dtype"),
                "act_dtype": sc.get("act_dtype"),
                "drafter": bool(sc.get("drafter")),
                "drafter_dtype": sc.get("drafter_dtype"),
                "prefill_chunk": sc.get("prefill_chunk"),
                "prefix_disk": bool(sc.get("prefix_disk")),
                "mem_budget_bytes": sc.get("mem_budget_bytes"),
            }
            if self.a.drafter in ("off", "none"):
                self.drafter_loaded = False
            elif self.a.drafter == "on":
                self.drafter_loaded = True
            else:
                self.drafter_loaded = bool(self.config["drafter"])
        else:
            self.engine = "openai_compat"
            if not self.model:
                self.w.print_line("ferro_bench: error: --model is required when GET /stats is unavailable")
                return False
            self.config = {
                "pack": None,
                "ctx_size": int(self.a.ctx_size),
                "slots": int(self.a.slots),
                "kv_dtype": self.a.kv_dtype,
                "act_dtype": self.a.act_dtype,
                "drafter": self.a.drafter == "on",
                "drafter_dtype": self.a.drafter_dtype,
                "prefill_chunk": self.a.prefill_chunk,
                "prefix_disk": bool(self.a.prefix_disk),
                "mem_budget_bytes": None,
            }
            self.drafter_loaded = (self.a.drafter == "on")
            if status == 401:
                self.warnings.append("stats_auth_401")

        host_info = collect_host_info()
        quiet = (
            {"checked": False, "noisy_host": False, "heavy_procs": [], "active_builders": []}
            if self.a.skip_host_check
            else check_quiet_host(self.a.base_url)
        )
        if quiet["noisy_host"]:
            self.warnings.append("noisy_host")

        mem_start = None
        if self.stats_start:
            sm = self.stats_start.get("memory") or {}
            mem_start = {
                "footprint_bytes": sm.get("footprint_bytes"),
                "footprint_gib": _bytes_to_gib(sm.get("footprint_bytes")),
                "peak_footprint_bytes": sm.get("peak_footprint_bytes"),
                "peak_ram_gib": _bytes_to_gib(sm.get("peak_footprint_bytes")),
                "host_available_bytes": sm.get("host_available_bytes"),
                "host_available_gib": _bytes_to_gib(sm.get("host_available_bytes")),
                "bill": sm.get("bill"),
            }

        meta = {
            "record": "meta",
            "schema": SCHEMA,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "profile": self.a.profile,
            "label": self.a.label,
            "env_note": self.a.env_note,
            "engine": self.engine,
            "endpoint": self.endpoint,
            "key_env": self.a.key_env or "none",
            "host": {
                **host_info,
                "noisy_procs": quiet["heavy_procs"],
                "active_builders": quiet["active_builders"],
            },
            "server": {
                "model": self.model,
                "fingerprint": self.fingerprint,
                "state": (self.stats_start or {}).get("state"),
                "config": self.config,
                "memory_start": mem_start,
            },
            "warnings": list(self.warnings),
        }
        self.w.emit_jsonl(meta)

        self.w.print_line(
            "ferro_bench schema=%s profile=%s engine=%s endpoint=%s model=%s kv=%s act=%s drafter=%s(%s) "
            "slots=%d ctx=%d prefix_disk=%s ram_gib=%s key_env=%s"
            % (
                SCHEMA,
                self.a.profile,
                self.engine,
                self.endpoint,
                self.model,
                self.config.get("kv_dtype") or "-",
                self.config.get("act_dtype") or "-",
                "on" if self.drafter_loaded else "off",
                self.config.get("drafter_dtype") or "-",
                self.config["slots"],
                self.config["ctx_size"],
                "on" if self.config.get("prefix_disk") else "off",
                _fmt_num(self.footprint_gib, 2),
                self.a.key_env or "none",
            )
        )
        if quiet["noisy_host"]:
            procs = ", ".join(
                "%s(%.1fGiB)" % (p["comm"], p["rss_gib"]) for p in (quiet["heavy_procs"] + quiet["active_builders"])[:6]
            )
            self.w.print_line("WARNING warning=noisy_host processes=[%s]" % procs)
        return True

    def run_warmup(self):
        if self.a.no_warmup:
            return
        params = self._build_params(
            temperature=0.0,
            effort=self.a.efforts_list[0] if self.a.efforts_list else None,
            enable_drafter=True if self.drafter_loaded else False,
        )
        msgs = [{"role": "user", "content": unique_prefix("fb-warm") + "Reply with OK."}]
        r = stream_chat(self.chat_url, self.model, self.key, msgs, 32, self.a.timeout, params)
        self.w.print_line(
            "warmup status=%s ttft_ms=%s" % ("ok" if not r["error"] else ("err:" + r["error"]), _fmt_num(r["ttft_ms"]))
        )

    def run_canary(self):
        modes = [("plain", False)]
        if self.engine == "ferro" and self.drafter_loaded:
            modes.append(("draft", True))
        elif self.engine == "openai_compat" and self.drafter_loaded:
            modes = [("draft", None)]

        passed = 0
        rs = []
        for idx, (label, use_draft) in enumerate(modes):
            params = self._build_params(temperature=0.0, enable_drafter=use_draft)
            msgs = [{"role": "user", "content": unique_prefix("fb-can") + CANARY_PROMPT}]
            r = self.single_call(msgs, 128, params)
            rs.append(r)
            ok_437 = (r["error"] is None) and ("437" in (r["content_text"] or ""))
            if r["error"]:
                self.failed += 1
                self.canary_fail += 1
            elif ok_437:
                passed += 1
            else:
                self.canary_fail += 1
            self.w.emit_jsonl(
                self._run_record("canary", idx, r, mode=label, canary_pass=ok_437)
            )
            self.w.print_line(
                "canary mode=%s pass=%s ttft_ms=%s gen=%s finish=%s error=%s"
                % (
                    label,
                    "PASS" if ok_437 else "FAIL",
                    _fmt_num(r["ttft_ms"]),
                    r["ct"] if r["ct"] is not None else "-",
                    r["finish_reason"] or "-",
                    r["error"] or "-",
                )
            )
            if idx == 0 and r["error"]:
                break

        good = [r for r in rs if not r["error"]]
        self._emit_summary(
            "canary",
            "canary",
            len(good),
            len(rs),
            {"ttft_ms": [r["ttft_ms"] for r in good]},
            extra={"canary_pass": "%d/%d" % (passed, len(rs)), "passed": passed == len(rs) and len(rs) > 0},
        )
        return len(good) > 0

    # ---- Cases 1-4: Decode Matrix at 0K + Parity Gate

    def _active_decode_modes(self, requested_tests):
        all_requested = "decode" in requested_tests
        wanted = [m for m in DECODE_MODES if all_requested or m in requested_tests]
        if self.engine == "ferro":
            if not self.drafter_loaded:
                wanted = [m for m in wanted if m.endswith("_plain")]
        else:
            if self.drafter_loaded:
                wanted = [m for m in wanted if m.endswith("_draft")]
            else:
                wanted = [m for m in wanted if m.endswith("_plain")]
        return wanted

    def _send_flush(self):
        params = self._build_params(temperature=0.0, enable_drafter=False)
        msgs = [{"role": "user", "content": unique_prefix("fb-flush") + "x"}]
        stream_chat(self.chat_url, self.model, self.key, msgs, 1, self.a.timeout, params)

    def _record_decode_run(self, mode, effort, domain, run_idx, res):
        if res["error"]:
            self.failed += 1
        rec = self._run_record(mode, run_idx, res, mode=mode, effort=effort, domain=domain)
        self.w.emit_jsonl(rec)
        tps = res["server_decode_tps"] if res["server_decode_tps"] is not None else res["client_decode_tps"]
        self.w.print_line(
            "%s effort=%s domain=%s run=%d/%d tps=%s cli_tps=%s ttft_ms=%s ttc_ms=%s itl_p50=%s itl_p95=%s "
            "ct=%s rtok=%s ctok=%s fin=%s acc=%s tpr=%s mpr=%s err=%s"
            % (
                mode,
                effort,
                domain,
                run_idx + 1,
                self.a.runs,
                _fmt_num(tps),
                _fmt_num(res["client_decode_tps"]),
                _fmt_num(res["ttft_ms"]),
                _fmt_num(res["time_to_content_ms"]),
                _fmt_num(res["itl_p50_ms"]),
                _fmt_num(res["itl_p95_ms"]),
                res["ct"] if res["ct"] is not None else "-",
                res["reasoning_tokens"] if res["reasoning_tokens"] is not None else "-",
                res["content_tokens"] if res["content_tokens"] is not None else "-",
                res["finish_reason"] or "-",
                _fmt_num(res["draft_accept_rate"], 3),
                _fmt_num(res["tok_per_round"], 2),
                _fmt_num(res["ms_per_round"], 2),
                res["error"] or "-",
            )
        )

    def _summarize_decode(self, mode, effort, domain, rs):
        good = [r for r in rs if not r["error"]]
        short = mode[len("decode_"):] if mode.startswith("decode_") else mode
        key = "decode/%s/%s/%s" % (short, effort, domain)
        series = {
            "server_decode_tps": [r["server_decode_tps"] for r in good],
            "client_decode_tps": [r["client_decode_tps"] for r in good],
            "ttft_ms": [r["ttft_ms"] for r in good],
            "time_to_content_ms": [r["time_to_content_ms"] for r in good],
            "itl_p50_ms": [r["itl_p50_ms"] for r in good],
            "itl_p95_ms": [r["itl_p95_ms"] for r in good],
            "wall_s": [r["wall_s"] for r in good],
            "reasoning_tokens": [r["reasoning_tokens"] for r in good],
            "content_tokens": [r["content_tokens"] for r in good],
            "draft_accept_rate": [r["draft_accept_rate"] for r in good],
            "tok_per_round": [r["tok_per_round"] for r in good],
            "ms_per_round": [r["ms_per_round"] for r in good],
        }
        finishes = [r["finish_reason"] for r in good if r["finish_reason"]]
        s = self._emit_summary(
            mode, key, len(good), len(rs), series,
            extra={"effort": effort, "domain": domain, "finish_reasons": finishes},
        )
        tps = s["median"]["server_decode_tps"] or s["median"]["client_decode_tps"]
        self.w.print_line(
            "SUMMARY key=%s ok=%d/%d tps=%s (min=%s max=%s) ttft_ms=%s ttc_ms=%s itl_p95=%s acc=%s tpr=%s"
            % (
                key,
                len(good),
                len(rs),
                _fmt_num(tps),
                _fmt_num(s["min"]["server_decode_tps"] or s["min"]["client_decode_tps"]),
                _fmt_num(s["max"]["server_decode_tps"] or s["max"]["client_decode_tps"]),
                _fmt_num(s["median"]["ttft_ms"]),
                _fmt_num(s["median"]["time_to_content_ms"]),
                _fmt_num(s["median"]["itl_p95_ms"]),
                _fmt_num(s["median"]["draft_accept_rate"], 3),
                _fmt_num(s["median"]["tok_per_round"], 2),
            )
        )

    def run_decode_matrix(self, requested_tests):
        modes = self._active_decode_modes(requested_tests)
        if not modes:
            return
        can_parity = (
            not self.a.no_parity
            and self.engine == "ferro"
            and self.drafter_loaded
            and "decode_greedy_plain" in modes
            and "decode_greedy_draft" in modes
        )
        for effort in self.a.efforts_list:
            max_tok = self.a.high_gen_tokens if effort == "high" else self.a.gen_tokens
            for domain in self.a.domains_list:
                prompt_body = DOMAIN_PROMPTS[domain]
                results_by_mode = {m: [] for m in modes}

                if can_parity:
                    # Paired run 0: greedy_plain(P) -> tiny 1-token flush -> greedy_draft(P)
                    shared_prompt = unique_prefix("fb-par") + prompt_body
                    msgs = [{"role": "user", "content": shared_prompt}]
                    p_plain = self._build_params(temperature=0.0, effort=effort, enable_drafter=False)
                    r_plain = self.single_call(msgs, max_tok, p_plain)
                    results_by_mode["decode_greedy_plain"].append(r_plain)
                    self._record_decode_run("decode_greedy_plain", effort, domain, 0, r_plain)

                    self._send_flush()

                    p_draft = self._build_params(temperature=0.0, effort=effort, enable_drafter=True)
                    r_draft = self.single_call(msgs, max_tok, p_draft)
                    results_by_mode["decode_greedy_draft"].append(r_draft)
                    self._record_decode_run("decode_greedy_draft", effort, domain, 0, r_draft)

                    match = (
                        r_plain["error"] is None
                        and r_draft["error"] is None
                        and r_plain["sha256"] == r_draft["sha256"]
                    )
                    self.parity_total += 1
                    if match:
                        self.parity_passed += 1
                    else:
                        self.parity_fail += 1
                    par_row = {
                        "record": "parity",
                        "key": "parity/%s/%s" % (effort, domain),
                        "effort": effort,
                        "domain": domain,
                        "plain_sha256": r_plain["sha256"] if not r_plain["error"] else None,
                        "draft_sha256": r_draft["sha256"] if not r_draft["error"] else None,
                        "plain_ct": r_plain["ct"],
                        "draft_ct": r_draft["ct"],
                        "match": match,
                    }
                    self.w.emit_jsonl(par_row)
                    self.w.print_line(
                        "parity effort=%s domain=%s status=%s plain_sha=%s draft_sha=%s"
                        % (
                            effort,
                            domain,
                            "PASS" if match else "FAIL",
                            (par_row["plain_sha256"] or "-")[:12],
                            (par_row["draft_sha256"] or "-")[:12],
                        )
                    )

                for mode in modes:
                    start_idx = len(results_by_mode[mode])
                    is_greedy = "greedy" in mode
                    use_draft = mode.endswith("_draft")
                    for run_idx in range(start_idx, self.a.runs):
                        msgs = [{"role": "user", "content": unique_prefix("fb-dec") + prompt_body}]
                        if is_greedy:
                            params = self._build_params(temperature=0.0, effort=effort, enable_drafter=use_draft)
                        else:
                            params = self._build_params(
                                temperature=SAMPLE_PARAMS["temperature"],
                                top_p=SAMPLE_PARAMS["top_p"],
                                top_k=SAMPLE_PARAMS["top_k"],
                                seed=42 + run_idx,
                                effort=effort,
                                enable_drafter=use_draft,
                            )
                        r = self.single_call(msgs, max_tok, params)
                        results_by_mode[mode].append(r)
                        self._record_decode_run(mode, effort, domain, run_idx, r)
                    self._summarize_decode(mode, effort, domain, results_by_mode[mode])

    # ---- Calibration

    def _calib_probe(self, messages):
        params = self._build_params(temperature=0.0, enable_drafter=False)
        r = stream_chat(self.chat_url, self.model, self.key, messages, 1, self.a.timeout, params)
        # max_tokens=1 may yield no visible token on reasoning models; only prompt_tokens is needed.
        if r["error"] and r["error"] != "no token received":
            return None, r["error"]
        if not r["pt"]:
            return None, "server reported no prompt_tokens"
        return int(r["pt"]), None

    def ensure_calibrated(self, optional=False):
        if self.tok_per_block is not None:
            return True
        p0, e0 = self._calib_probe([{"role": "user", "content": unique_prefix("fb-cal") + COLD_PREFILL_ASK}])
        p64, e64 = self._calib_probe(
            [{"role": "user", "content": unique_prefix("fb-cal") + COLD_PREFILL_ASK + diverse_corpus(64, "calib-64")}]
        )
        if e0 or e64 or not p0 or not p64 or p64 <= p0:
            if not optional:
                self.failed += 1
            err = e0 or e64 or "invalid calibration counts"
            self.w.print_line("calibrate error=%s" % err)
            return False
        self.overhead_cold = p0
        self.tok_per_block = (p64 - p0) / 64.0
        # Also measure empty system+user overhead (1 cheap 1-token probe).
        ps0, _ = self._calib_probe([
            {"role": "system", "content": SYSTEM_PREFIX_HEADER},
            {"role": "user", "content": "[fb-cal] OK"},
        ])
        self.overhead_sys = ps0 if ps0 else (p0 + 8)
        self.w.print_line(
            "calibrate overhead_cold=%d overhead_sys=%d tok_per_block=%.2f"
            % (self.overhead_cold, self.overhead_sys, self.tok_per_block)
        )
        return True

    def _active_depths(self, margin_tokens):
        ctx = self.config["ctx_size"]
        active = []
        skipped = []
        for d in self.a.depths_list:
            if d + margin_tokens <= ctx:
                active.append(d)
            else:
                skipped.append(d)
        if skipped:
            self.w.print_line(
                "depths_filtered ctx_size=%d active=%s skipped=%s"
                % (ctx, ",".join(depth_label(x) for x in active) or "none", ",".join(depth_label(x) for x in skipped))
            )
        return active

    def _blocks_for_cold_depth(self, depth):
        def probe(n):
            pt, _ = self._calib_probe(
                [{"role": "user", "content": unique_prefix("fb-cal") + COLD_PREFILL_ASK + diverse_corpus(n, "cal-%d" % depth)}]
            )
            return pt

        probe_fn = probe if depth <= 8192 else None
        n, tpb = calibrate_blocks(depth, self.overhead_cold, self.tok_per_block, probe_fn=probe_fn)
        self.tok_per_block = tpb
        return n

    def _blocks_for_system_depth(self, depth):
        # Target system prefix tokens >= depth (accounting for ~12 tok tiny user turn + template wrappers).
        target_total = depth + 16

        def probe(n):
            pt, _ = self._calib_probe([
                {"role": "system", "content": SYSTEM_PREFIX_HEADER + diverse_corpus(n, "cal-sys-%d" % depth)},
                {"role": "user", "content": "[fb-cal] OK"},
            ])
            return pt

        probe_fn = probe if depth <= 8192 else None
        n, tpb = calibrate_blocks(target_total, self.overhead_sys, self.tok_per_block, probe_fn=probe_fn)
        self.tok_per_block = tpb
        return n

    # ---- Case 5: Prefill Cold Ladder + Bundled decode_deep_sample_draft

    def run_prefill_cold(self):
        if not self.ensure_calibrated():
            return
        depths = self._active_depths(self.a.deep_gen_tokens + 256)
        if not depths:
            return
        effort = "low" if "low" in self.a.efforts_list else (self.a.efforts_list[0] if self.a.efforts_list else "none")
        deep_mode = "sample_draft" if self.drafter_loaded else "sample_plain"

        for depth in depths:
            n_blocks = self._blocks_for_cold_depth(depth)
            rs = []
            cold_tps_ordered = []
            cold_ttft_ordered = []
            for run_idx in range(self.a.runs):
                salt = "cold-%d-%d-%s" % (depth, run_idx, secrets.token_hex(6))
                prompt = unique_prefix("fb-cold") + COLD_PREFILL_ASK + diverse_corpus(n_blocks, salt)
                params = self._build_params(
                    temperature=SAMPLE_PARAMS["temperature"],
                    top_p=SAMPLE_PARAMS["top_p"],
                    top_k=SAMPLE_PARAMS["top_k"],
                    seed=42 + run_idx,
                    effort=effort,
                    enable_drafter=True if self.drafter_loaded else False,
                )
                r = self.single_call([{"role": "user", "content": prompt}], self.a.deep_gen_tokens, params)
                if r["error"]:
                    self.failed += 1
                timings = r["timings"]
                ctps = cold_prefill_rate(r["pt"], timings.get("prompt_ms"), r["ttft_ms"], cached_n=r["cached_n"] or 0)
                r["cold_prefill_tps"] = ctps
                cold_tps_ordered.append(ctps if not r["error"] else None)
                cold_ttft_ordered.append(r["ttft_ms"] if not r["error"] else None)
                rs.append(r)

                cache_unexpected = bool((r["cached_n"] or 0) > 0)
                if cache_unexpected:
                    self.warnings.append("cold_prefill_unexpected_cache_%s" % depth_label(depth))
                self.w.emit_jsonl(
                    self._run_record(
                        "prefill_cold",
                        run_idx,
                        r,
                        depth=depth,
                        mode=deep_mode,
                        effort=effort,
                        cold_prefill_tps=ctps,
                        cache_unexpected=cache_unexpected,
                    )
                )
                self.w.print_line(
                    "prefill_cold depth=%s run=%d/%d pt=%s cached=%s cold_tps=%s ttft_ms=%s deep_tps=%s "
                    "itl_p95=%s acc=%s err=%s"
                    % (
                        depth_label(depth),
                        run_idx + 1,
                        self.a.runs,
                        r["pt"] if r["pt"] is not None else "-",
                        r["cached_n"] if r["cached_n"] is not None else 0,
                        _fmt_num(ctps),
                        _fmt_num(r["ttft_ms"]),
                        _fmt_num(r["server_decode_tps"] or r["client_decode_tps"]),
                        _fmt_num(r["itl_p95_ms"]),
                        _fmt_num(r["draft_accept_rate"], 3),
                        r["error"] or "-",
                    )
                )

            good = [r for r in rs if not r["error"]]
            run1_tps, warm_tps, _ = cold_warm_split(cold_tps_ordered)
            run1_ttft, warm_ttft, med_ttft = cold_warm_split(cold_ttft_ordered)
            if med_ttft is not None:
                self.cold_ttft_by_depth[depth] = med_ttft

            pkey = "prefill_cold/%s" % depth_label(depth)
            ps = self._emit_summary(
                "prefill_cold",
                pkey,
                len(good),
                len(rs),
                {
                    "cold_prefill_tps": [r["cold_prefill_tps"] for r in good],
                    "ttft_ms": [r["ttft_ms"] for r in good],
                    "prompt_tokens": [r["pt"] for r in good],
                },
                extra={
                    "depth": depth,
                    "cold_ple_run1_tps": run1_tps,
                    "warm_median_tps": warm_tps,
                    "cold_ple_run1_ttft_ms": run1_ttft,
                    "warm_median_ttft_ms": warm_ttft,
                },
            )
            self.w.print_line(
                "SUMMARY key=%s ok=%d/%d med_tps=%s run1_tps=%s warm_med_tps=%s ttft_ms=%s"
                % (
                    pkey,
                    len(good),
                    len(rs),
                    _fmt_num(ps["median"]["cold_prefill_tps"]),
                    _fmt_num(run1_tps),
                    _fmt_num(warm_tps),
                    _fmt_num(ps["median"]["ttft_ms"]),
                )
            )

            # Bundled deep sampled decode summary at zero extra prefill cost
            dkey = "decode_deep/%s/%s" % (deep_mode, depth_label(depth))
            ds = self._emit_summary(
                "decode_deep",
                dkey,
                len(good),
                len(rs),
                {
                    "server_decode_tps": [r["server_decode_tps"] for r in good],
                    "client_decode_tps": [r["client_decode_tps"] for r in good],
                    "itl_p50_ms": [r["itl_p50_ms"] for r in good],
                    "itl_p95_ms": [r["itl_p95_ms"] for r in good],
                    "time_to_content_ms": [r["time_to_content_ms"] for r in good],
                    "draft_accept_rate": [r["draft_accept_rate"] for r in good],
                    "tok_per_round": [r["tok_per_round"] for r in good],
                    "ms_per_round": [r["ms_per_round"] for r in good],
                    "reasoning_tokens": [r["reasoning_tokens"] for r in good],
                    "content_tokens": [r["content_tokens"] for r in good],
                },
                extra={"depth": depth, "mode": deep_mode, "effort": effort},
            )
            self.w.print_line(
                "SUMMARY key=%s ok=%d/%d tps=%s itl_p95=%s acc=%s tpr=%s"
                % (
                    dkey,
                    len(good),
                    len(rs),
                    _fmt_num(ds["median"]["server_decode_tps"] or ds["median"]["client_decode_tps"]),
                    _fmt_num(ds["median"]["itl_p95_ms"]),
                    _fmt_num(ds["median"]["draft_accept_rate"], 3),
                    _fmt_num(ds["median"]["tok_per_round"], 2),
                )
            )

    # ---- Case 6: Prefill Cached (slot_ram + disk) + Bundled decode_deep_greedy_draft + Two-Phase seed/restore

    def _short_tail(self, idx):
        return (
            "[fb-short %s #%d] From the operations dossier above, name the single most critical "
            "subsystem bottleneck, cite its state or latency metric, and state one concrete fix in one sentence."
            % (secrets.token_hex(6), idx)
        )

    def _turn_tail(self, idx):
        blocks = max(8, int(round((1024 - 64) / max(self.tok_per_block or 31.0, 8.0))))
        salt = "turn-%d-%s" % (idx, secrets.token_hex(6))
        return (
            "[fb-turn %s #%d] New tool output and diff hunks arrived for review. Compare these new "
            "observations against the system dossier above, list every regression, and propose an "
            "ordered mitigation plan:\n\n%s"
            % (secrets.token_hex(6), idx, diverse_corpus(blocks, salt))
        )

    def _evict_all_slots(self):
        n_slots = max(1, int(self.config.get("slots") or 1))
        for k in range(n_slots):
            salt = "evict-%d-%s" % (k, secrets.token_hex(6))
            msg = [{"role": "user", "content": unique_prefix("fb-evict") + diverse_corpus(2, salt)}]
            params = self._build_params(temperature=0.0, enable_drafter=False)
            stream_chat(self.chat_url, self.model, self.key, msg, 1, self.a.timeout, params)

    def _wait_for_disk_save(self, saved_before):
        if self.engine != "ferro" or saved_before is None:
            return False
        deadline = time.monotonic() + float(self.a.disk_flush_timeout)
        while True:
            st = self._get_stats()
            if st:
                cur = (st.get("counters") or {}).get("prefix_disk_saved_total")
                if cur is not None and int(cur) > int(saved_before):
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(float(self.a.disk_flush_poll))

    def _classify_cached_run(self, r, depth, expect_disk=False):
        cached_n = r["cached_n"] or 0
        dh = r.get("disk_hits_delta") or 0
        if expect_disk:
            if dh > 0:
                tier = "disk"
            elif cached_n > 0:
                tier = "ram_pool"
            else:
                tier = "miss"
        else:
            if cached_n > 0:
                tier = "disk" if dh > 0 else "slot_ram"
            else:
                tier = "miss"
        warn = (r["cached_n"] is None) or (cached_n < 0.85 * depth)
        return tier, warn

    def _eval_cached_metrics(self, r, depth):
        timings = r["timings"]
        pt = r["pt"]
        cn = r["cached_n"] or 0
        uncached = (int(pt) - int(cn)) if pt is not None else None
        hit_pct = cache_hit_pct(cn, pt)
        pref_pct = (100.0 * float(cn) / float(depth)) if depth > 0 else None
        tail_tps = tail_prefill_rate(pt, cn, timings.get("prompt_ms"), r["ttft_ms"])
        speedup = ttft_speedup(self.cold_ttft_by_depth.get(depth), r["ttft_ms"])
        return {
            "cache_hit_pct": hit_pct,
            "prefix_hit_pct": pref_pct,
            "uncached_tokens": uncached,
            "tail_prefill_tps": tail_tps,
            "ttft_speedup": speedup,
        }

    def run_cache_seed(self):
        """Two-phase disk cache mode: seed phase (prime prefixes, wait for save, write state manifest)."""
        if not self.a.cache_state:
            self.w.print_line("ferro_bench: error: --cache-state is required with --cache-phase seed")
            self.failed += 1
            return
        if not self.ensure_calibrated():
            return
        depths = [d for d in self._active_depths(256 + 64) if d >= 2048]
        entries = []
        for depth in depths:
            n_blocks = self._blocks_for_system_depth(depth)
            salt = "seed-%d-%s" % (depth, secrets.token_hex(6))
            doc = SYSTEM_PREFIX_HEADER + diverse_corpus(n_blocks, salt)
            st_before = self._get_stats()
            saved_before = ((st_before or {}).get("counters") or {}).get("prefix_disk_saved_total")
            msgs = [
                {"role": "system", "content": doc},
                {"role": "user", "content": "[fb-seed %s] Acknowledge receipt in one word." % secrets.token_hex(6)},
            ]
            r = self.single_call(msgs, 8, self._build_params(temperature=0.0, enable_drafter=False))
            if r["error"]:
                self.failed += 1
                self.w.print_line("cache_seed depth=%s error=%s" % (depth_label(depth), r["error"]))
                continue
            saved_ok = self._wait_for_disk_save(saved_before)
            entries.append({"depth": depth, "salt": salt, "n_blocks": n_blocks})
            self.w.print_line(
                "cache_seed depth=%s pt=%s disk_saved=%s" % (depth_label(depth), r["pt"], "yes" if saved_ok else "unknown")
            )

        state = {
            "schema": CACHE_STATE_SCHEMA,
            "model": self.model,
            "entries": entries,
        }
        state_path = os.path.expanduser(self.a.cache_state)
        parent = os.path.dirname(os.path.abspath(state_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(state_path, "w", encoding="utf-8") as fp:
            json.dump(state, fp, indent=2)
        self.w.print_line("cache_seed manifest_entries=%d path=%s" % (len(entries), state_path))

    def run_cache_restore(self):
        """Two-phase disk cache mode: restore phase after owner server restart."""
        if not self.a.cache_state or not os.path.exists(os.path.expanduser(self.a.cache_state)):
            self.w.print_line("ferro_bench: error: --cache-state file missing for --cache-phase restore")
            self.failed += 1
            return
        with open(os.path.expanduser(self.a.cache_state), "r", encoding="utf-8") as fp:
            state = json.load(fp)
        entries = state.get("entries") or []
        restore_runs = self.a.runs if self.a.runs_explicit else 1

        for entry in entries:
            depth = int(entry["depth"])
            salt = str(entry["salt"])
            n_blocks = int(entry["n_blocks"])
            doc = SYSTEM_PREFIX_HEADER + diverse_corpus(n_blocks, salt)
            rs = []
            tiers = []
            warns = []
            for run_idx in range(restore_runs):
                if run_idx > 0:
                    self._evict_all_slots()
                msgs = [
                    {"role": "system", "content": doc},
                    {"role": "user", "content": self._short_tail(run_idx)},
                ]
                r = self.single_call(msgs, 16, self._build_params(temperature=0.0, enable_drafter=False))
                if r["error"]:
                    self.failed += 1
                tier, warn = self._classify_cached_run(r, depth, expect_disk=True)
                cm = self._eval_cached_metrics(r, depth)
                r.update(cm)
                r["verified_tier"] = tier
                r["cache_hit_warn"] = warn
                tiers.append(tier)
                warns.append(warn)
                rs.append(r)
                self.w.emit_jsonl(
                    self._run_record(
                        "prefill_cached_disk",
                        run_idx,
                        r,
                        depth=depth,
                        tail="short",
                        cache_tier=tier,
                        cache_hit_warn=warn,
                        disk_hits_delta=r.get("disk_hits_delta"),
                        disk_restored_tokens_delta=r.get("disk_restored_delta"),
                        **cm,
                    )
                )
                self.w.print_line(
                    "prefill_cached_restore depth=%s run=%d/%d tier=%s hit_pct=%s ttft_ms=%s tail_tps=%s "
                    "disk_hits=%s disk_restored=%s warn=%s err=%s"
                    % (
                        depth_label(depth),
                        run_idx + 1,
                        restore_runs,
                        tier,
                        _fmt_num(cm["cache_hit_pct"]),
                        _fmt_num(r["ttft_ms"]),
                        _fmt_num(cm["tail_prefill_tps"]),
                        r.get("disk_hits_delta") if r.get("disk_hits_delta") is not None else "-",
                        r.get("disk_restored_delta") if r.get("disk_restored_delta") is not None else "-",
                        "yes" if warn else "no",
                        r["error"] or "-",
                    )
                )
            good = [r for r in rs if not r["error"]]
            maj_tier = _majority(tiers, "miss")
            key = "prefill_cached/%s/%s/short" % (maj_tier, depth_label(depth))
            self._emit_summary(
                "prefill_cached_disk",
                key,
                len(good),
                len(rs),
                {
                    "ttft_ms": [r["ttft_ms"] for r in good],
                    "cache_hit_pct": [r["cache_hit_pct"] for r in good],
                    "prefix_hit_pct": [r["prefix_hit_pct"] for r in good],
                    "uncached_tokens": [r["uncached_tokens"] for r in good],
                    "tail_prefill_tps": [r["tail_prefill_tps"] for r in good],
                    "ttft_speedup": [r["ttft_speedup"] for r in good],
                },
                extra={"depth": depth, "tail": "short", "cache_tier": maj_tier, "cache_hit_warn": any(warns)},
            )

    def run_prefill_cached(self, run_ram=True, run_disk=True):
        if not self.ensure_calibrated():
            return
        depths = self._active_depths(64 + 16 + 256)
        if not depths:
            return
        disk_enabled = (
            run_disk
            and not self.a.no_disk_test
            and self.engine == "ferro"
            and (bool(self.config.get("prefix_disk")) or bool(self.a.force_disk_test))
        )
        effort = "low" if "low" in self.a.efforts_list else (self.a.efforts_list[0] if self.a.efforts_list else "none")
        deep_greedy_mode = "greedy_draft" if self.drafter_loaded else "greedy_plain"

        for depth in depths:
            n_blocks = self._blocks_for_system_depth(depth)
            salt = "cache-%d-%s" % (depth, secrets.token_hex(6))
            doc = SYSTEM_PREFIX_HEADER + diverse_corpus(n_blocks, salt)

            st_before_prime = self._get_stats()
            saved_before = ((st_before_prime or {}).get("counters") or {}).get("prefix_disk_saved_total")

            # Prime shared prefix
            prime_msgs = [
                {"role": "system", "content": doc},
                {"role": "user", "content": "[fb-prime %s] Acknowledge receipt in one word." % secrets.token_hex(6)},
            ]
            prime_res = self.single_call(prime_msgs, 8, self._build_params(temperature=0.0, enable_drafter=False))
            if prime_res["error"]:
                self.failed += 1
                self.w.print_line("prefill_cached_prime depth=%s error=%s" % (depth_label(depth), prime_res["error"]))
                continue

            # Tier 1: slot_ram
            if run_ram:
                for tail in self.a.cached_tails_list:
                    if tail == "turn" and depth + 1024 + self.a.deep_gen_tokens + 256 > self.config["ctx_size"]:
                        self.w.print_line(
                            "prefill_cached depth=%s tail=turn skipped (exceeds ctx_size=%d)"
                            % (depth_label(depth), self.config["ctx_size"])
                        )
                        continue
                    rs = []
                    tiers = []
                    warns = []
                    for run_idx in range(self.a.runs):
                        if tail == "short":
                            tail_text = self._short_tail(run_idx)
                            max_tok = 16
                            use_draft = False
                        else:
                            tail_text = self._turn_tail(run_idx)
                            max_tok = self.a.deep_gen_tokens
                            use_draft = True if self.drafter_loaded else False
                        msgs = [
                            {"role": "system", "content": doc},
                            {"role": "user", "content": tail_text},
                        ]
                        params = self._build_params(
                            temperature=0.0,
                            effort=effort if tail == "turn" else None,
                            enable_drafter=use_draft,
                        )
                        r = self.single_call(msgs, max_tok, params)
                        if r["error"]:
                            self.failed += 1
                        tier, warn = self._classify_cached_run(r, depth, expect_disk=False)
                        cm = self._eval_cached_metrics(r, depth)
                        r.update(cm)
                        r["verified_tier"] = tier
                        r["cache_hit_warn"] = warn
                        tiers.append(tier)
                        warns.append(warn)
                        rs.append(r)
                        self.w.emit_jsonl(
                            self._run_record(
                                "prefill_cached",
                                run_idx,
                                r,
                                depth=depth,
                                tail=tail,
                                cache_tier=tier,
                                cache_hit_warn=warn,
                                disk_hits_delta=r.get("disk_hits_delta"),
                                **cm,
                            )
                        )
                        self.w.print_line(
                            "prefill_cached tier=%s depth=%s tail=%s run=%d/%d hit_pct=%s uncached=%s "
                            "ttft_ms=%s tail_tps=%s speedup=%sx warn=%s err=%s"
                            % (
                                tier,
                                depth_label(depth),
                                tail,
                                run_idx + 1,
                                self.a.runs,
                                _fmt_num(cm["cache_hit_pct"]),
                                cm["uncached_tokens"] if cm["uncached_tokens"] is not None else "-",
                                _fmt_num(r["ttft_ms"]),
                                _fmt_num(cm["tail_prefill_tps"]),
                                _fmt_num(cm["ttft_speedup"], 2),
                                "yes" if warn else "no",
                                r["error"] or "-",
                            )
                        )

                    good = [r for r in rs if not r["error"]]
                    maj_tier = _majority(tiers, "miss")
                    key = "prefill_cached/%s/%s/%s" % (maj_tier, depth_label(depth), tail)
                    s = self._emit_summary(
                        "prefill_cached",
                        key,
                        len(good),
                        len(rs),
                        {
                            "ttft_ms": [r["ttft_ms"] for r in good],
                            "cache_hit_pct": [r["cache_hit_pct"] for r in good],
                            "prefix_hit_pct": [r["prefix_hit_pct"] for r in good],
                            "uncached_tokens": [r["uncached_tokens"] for r in good],
                            "tail_prefill_tps": [r["tail_prefill_tps"] for r in good],
                            "ttft_speedup": [r["ttft_speedup"] for r in good],
                        },
                        extra={"depth": depth, "tail": tail, "cache_tier": maj_tier, "cache_hit_warn": any(warns)},
                    )
                    self.w.print_line(
                        "SUMMARY key=%s ok=%d/%d ttft_ms=%s hit_pct=%s tail_tps=%s speedup=%sx"
                        % (
                            key,
                            len(good),
                            len(rs),
                            _fmt_num(s["median"]["ttft_ms"]),
                            _fmt_num(s["median"]["cache_hit_pct"]),
                            _fmt_num(s["median"]["tail_prefill_tps"]),
                            _fmt_num(s["median"]["ttft_speedup"], 2),
                        )
                    )

                    # Bundled deep greedy decode summary on `turn` tail
                    if tail == "turn":
                        dkey = "decode_deep/%s/%s" % (deep_greedy_mode, depth_label(depth))
                        ds = self._emit_summary(
                            "decode_deep",
                            dkey,
                            len(good),
                            len(rs),
                            {
                                "server_decode_tps": [r["server_decode_tps"] for r in good],
                                "client_decode_tps": [r["client_decode_tps"] for r in good],
                                "itl_p50_ms": [r["itl_p50_ms"] for r in good],
                                "itl_p95_ms": [r["itl_p95_ms"] for r in good],
                                "time_to_content_ms": [r["time_to_content_ms"] for r in good],
                                "draft_accept_rate": [r["draft_accept_rate"] for r in good],
                                "tok_per_round": [r["tok_per_round"] for r in good],
                                "ms_per_round": [r["ms_per_round"] for r in good],
                                "reasoning_tokens": [r["reasoning_tokens"] for r in good],
                                "content_tokens": [r["content_tokens"] for r in good],
                            },
                            extra={"depth": depth, "mode": deep_greedy_mode},
                        )
                        self.w.print_line(
                            "SUMMARY key=%s ok=%d/%d tps=%s itl_p95=%s acc=%s tpr=%s"
                            % (
                                dkey,
                                len(good),
                                len(rs),
                                _fmt_num(ds["median"]["server_decode_tps"] or ds["median"]["client_decode_tps"]),
                                _fmt_num(ds["median"]["itl_p95_ms"]),
                                _fmt_num(ds["median"]["draft_accept_rate"], 3),
                                _fmt_num(ds["median"]["tok_per_round"], 2),
                            )
                        )

            # Tier 2: Disk persistent prefix cache eviction test
            if disk_enabled and depth >= 2048:
                saved_ok = self._wait_for_disk_save(saved_before)
                rs = []
                tiers = []
                warns = []
                for run_idx in range(self.a.runs):
                    self._evict_all_slots()
                    msgs = [
                        {"role": "system", "content": doc},
                        {"role": "user", "content": self._short_tail(100 + run_idx)},
                    ]
                    r = self.single_call(msgs, 16, self._build_params(temperature=0.0, enable_drafter=False))
                    if r["error"]:
                        self.failed += 1
                    tier, warn = self._classify_cached_run(r, depth, expect_disk=True)
                    cm = self._eval_cached_metrics(r, depth)
                    r.update(cm)
                    r["verified_tier"] = tier
                    r["cache_hit_warn"] = warn
                    tiers.append(tier)
                    warns.append(warn)
                    rs.append(r)
                    self.w.emit_jsonl(
                        self._run_record(
                            "prefill_cached_disk",
                            run_idx,
                            r,
                            depth=depth,
                            tail="short",
                            cache_tier=tier,
                            cache_hit_warn=warn,
                            disk_saved_observed=saved_ok,
                            disk_hits_delta=r.get("disk_hits_delta"),
                            disk_restored_tokens_delta=r.get("disk_restored_delta"),
                            **cm,
                        )
                    )
                    self.w.print_line(
                        "prefill_cached_disk tier=%s depth=%s run=%d/%d hit_pct=%s ttft_ms=%s tail_tps=%s "
                        "speedup=%sx disk_hits=%s restored=%s warn=%s err=%s"
                        % (
                            tier,
                            depth_label(depth),
                            run_idx + 1,
                            self.a.runs,
                            _fmt_num(cm["cache_hit_pct"]),
                            _fmt_num(r["ttft_ms"]),
                            _fmt_num(cm["tail_prefill_tps"]),
                            _fmt_num(cm["ttft_speedup"], 2),
                            r.get("disk_hits_delta") if r.get("disk_hits_delta") is not None else "-",
                            r.get("disk_restored_delta") if r.get("disk_restored_delta") is not None else "-",
                            "yes" if warn else "no",
                            r["error"] or "-",
                        )
                    )

                good = [r for r in rs if not r["error"]]
                maj_tier = _majority(tiers, "miss")
                key = "prefill_cached/%s/%s/short" % (maj_tier, depth_label(depth))
                s = self._emit_summary(
                    "prefill_cached_disk",
                    key,
                    len(good),
                    len(rs),
                    {
                        "ttft_ms": [r["ttft_ms"] for r in good],
                        "cache_hit_pct": [r["cache_hit_pct"] for r in good],
                        "prefix_hit_pct": [r["prefix_hit_pct"] for r in good],
                        "uncached_tokens": [r["uncached_tokens"] for r in good],
                        "tail_prefill_tps": [r["tail_prefill_tps"] for r in good],
                        "ttft_speedup": [r["ttft_speedup"] for r in good],
                    },
                    extra={
                        "depth": depth,
                        "tail": "short",
                        "cache_tier": maj_tier,
                        "disk_saved_observed": saved_ok,
                        "cache_hit_warn": any(warns),
                    },
                )
                self.w.print_line(
                    "SUMMARY key=%s ok=%d/%d ttft_ms=%s hit_pct=%s tail_tps=%s speedup=%sx"
                    % (
                        key,
                        len(good),
                        len(rs),
                        _fmt_num(s["median"]["ttft_ms"]),
                        _fmt_num(s["median"]["cache_hit_pct"]),
                        _fmt_num(s["median"]["tail_prefill_tps"]),
                        _fmt_num(s["median"]["ttft_speedup"], 2),
                    )
                )

    # ---- Case 7: Heterogeneous Multi-Slot Concurrency

    def _run_one_batch_level(self, c, enable_drafter, test_name, key):
        effort = "low" if "low" in self.a.efforts_list else (self.a.efforts_list[0] if self.a.efforts_list else "none")
        ctx_cap = max(256, self.config["ctx_size"] - self.a.gen_tokens - 256)
        tpb = self.tok_per_block or 31.0

        run_metrics = []
        n_ok = 0
        for run_idx in range(self.a.runs):
            # Prepare all C prompts BEFORE barrier so generation overhead never skews launch.
            jobs = []
            for k in range(c):
                domain = DOMAINS[(k + run_idx) % len(DOMAINS)]
                target_ctx = min(BATCH_CTX_LADDER[k % len(BATCH_CTX_LADDER)], ctx_cap)
                bg_tokens = max(0, target_ctx - 220)
                n_bg = int(round(bg_tokens / tpb)) if bg_tokens > 40 else 0
                salt = "batch-c%d-r%d-k%d-%s" % (c, run_idx, k, secrets.token_hex(4))
                bg = ("Context archive:\n" + diverse_corpus(n_bg, salt) + "\nTask:\n") if n_bg > 0 else ""
                prompt = unique_prefix("fb-bat") + bg + DOMAIN_PROMPTS[domain]
                params = self._build_params(
                    temperature=SAMPLE_PARAMS["temperature"],
                    top_p=SAMPLE_PARAMS["top_p"],
                    top_k=SAMPLE_PARAMS["top_k"],
                    seed=100 + run_idx * 16 + k,
                    effort=effort,
                    enable_drafter=enable_drafter,
                )
                jobs.append((domain, target_ctx, [{"role": "user", "content": prompt}], params))

            self._get_stats()
            barrier = threading.Barrier(c)
            slot_results = [None] * c
            stagger_s = float(self.a.batch_stagger_ms) / 1000.0

            def worker(idx):
                _, _, msgs, params = jobs[idx]
                barrier.wait()
                if stagger_s > 0 and idx > 0:
                    time.sleep(stagger_s * idx)
                slot_results[idx] = stream_chat(
                    self.chat_url, self.model, self.key, msgs, self.a.gen_tokens, self.a.timeout, params
                )

            t0 = time.monotonic()
            threads = [threading.Thread(target=worker, args=(k,)) for k in range(c)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            wall_s = time.monotonic() - t0
            self._get_stats()

            errs = [s["error"] for s in slot_results if s is None or s["error"]]
            if errs:
                self.failed += 1
                self.w.emit_jsonl({
                    "record": "run",
                    "test": test_name,
                    "concurrency": c,
                    "run_idx": run_idx,
                    "wall_s": wall_s,
                    "error": errs[0],
                })
                self.w.print_line("%s run=%d/%d error=%s" % (test_name, run_idx + 1, self.a.runs, errs[0]))
                continue

            br = batch_rates(slot_results)
            br["wall_s"] = wall_s
            n_ok += 1
            run_metrics.append(br)
            slots_brief = [
                {
                    "domain": jobs[k][0],
                    "target_ctx": jobs[k][1],
                    "pt": slot_results[k]["pt"],
                    "ct": slot_results[k]["ct"],
                    "ttft_ms": slot_results[k]["ttft_ms"],
                    "client_decode_tps": slot_results[k]["client_decode_tps"],
                    "finish_reason": slot_results[k]["finish_reason"],
                }
                for k in range(c)
            ]
            self.w.emit_jsonl({
                "record": "run",
                "test": test_name,
                "concurrency": c,
                "run_idx": run_idx,
                "enable_drafter": enable_drafter,
                "metrics": br,
                "slots": slots_brief,
                "peak_ram_gib": self.peak_ram_gib,
                "error": None,
            })
            self.w.print_line(
                "%s run=%d/%d agg_tps=%s p50_slot=%s min_slot=%s sum_tps=%s ttft_p50=%s ttft_p95=%s itl_p95=%s wall_s=%s"
                % (
                    test_name,
                    run_idx + 1,
                    self.a.runs,
                    _fmt_num(br["agg_tps"]),
                    _fmt_num(br["per_slot_p50_tps"]),
                    _fmt_num(br["per_slot_min_tps"]),
                    _fmt_num(br["sum_tps"]),
                    _fmt_num(br["ttft_p50_ms"]),
                    _fmt_num(br["ttft_p95_ms"]),
                    _fmt_num(br["itl_p95_ms"]),
                    _fmt_num(wall_s, 2),
                )
            )

        series = {
            "agg_tps": [m["agg_tps"] for m in run_metrics],
            "per_slot_p50_tps": [m["per_slot_p50_tps"] for m in run_metrics],
            "per_slot_min_tps": [m["per_slot_min_tps"] for m in run_metrics],
            "sum_tps": [m["sum_tps"] for m in run_metrics],
            "ttft_p50_ms": [m["ttft_p50_ms"] for m in run_metrics],
            "ttft_p95_ms": [m["ttft_p95_ms"] for m in run_metrics],
            "itl_p95_ms": [m["itl_p95_ms"] for m in run_metrics],
            "wall_s": [m["wall_s"] for m in run_metrics],
        }
        s = self._emit_summary(
            test_name, key, n_ok, self.a.runs, series, extra={"concurrency": c, "enable_drafter": enable_drafter}
        )
        self.w.print_line(
            "SUMMARY key=%s ok=%d/%d agg_tps=%s p50_slot=%s min_slot=%s ttft_p95=%s itl_p95=%s"
            % (
                key,
                n_ok,
                self.a.runs,
                _fmt_num(s["median"]["agg_tps"]),
                _fmt_num(s["median"]["per_slot_p50_tps"]),
                _fmt_num(s["median"]["per_slot_min_tps"]),
                _fmt_num(s["median"]["ttft_p95_ms"]),
                _fmt_num(s["median"]["itl_p95_ms"]),
            )
        )

    def run_batch(self, requested_tests):
        slots = int(self.config.get("slots") or 1)
        if slots < 2:
            self.w.print_line("batch skipped (slots=%d < 2)" % slots)
            return
        if self.tok_per_block is None:
            self.ensure_calibrated(optional=True)

        explicit_levels = []
        for t in requested_tests:
            if t == "batch_c2":
                explicit_levels.append(2)
            elif t == "batch_c4":
                explicit_levels.append(4)
            elif t == "batch_c8":
                explicit_levels.append(8)
        levels = self.a.concurrency_list if "batch" in requested_tests else explicit_levels
        active = []
        for c in levels:
            if 2 <= c <= slots and c not in active:
                active.append(c)
        if not active and levels:
            self.w.print_line("batch skipped (requested=%s > slots=%d)" % (levels, slots))

        use_draft = True if self.drafter_loaded else False
        for c in active:
            self._run_one_batch_level(c, use_draft, "batch_c%d" % c, "batch/c%d" % c)

        want_plain = (
            ("batch_c4_plain" in requested_tests)
            or (self.a.batch_plain and ("batch" in requested_tests or "batch_c4" in requested_tests))
        )
        if want_plain and self.engine == "ferro" and self.drafter_loaded and slots >= 4:
            self._run_one_batch_level(4, False, "batch_c4_plain", "batch/c4_plain")

    # ---- Case 8: Vision Prefill (1024x1024)

    def run_vision(self):
        rs = []
        for run_idx in range(self.a.runs):
            seed = run_idx + 1 + secrets.randbelow(10 ** 6)
            content = [
                {"type": "text", "text": unique_prefix("fb-vis") + IMAGE_ASK},
                {"type": "image_url", "image_url": {"url": image_data_url(seed=seed, size=1024)}},
            ]
            params = self._build_params(temperature=0.0, enable_drafter=True if self.drafter_loaded else False)
            r = self.single_call([{"role": "user", "content": content}], 128, params)
            if run_idx == 0 and r.get("http_status") in (400, 415, 422):
                self.w.print_line("vision_1024 skipped (HTTP %d — vision unsupported/disabled)" % r["http_status"])
                return
            if r["error"]:
                self.failed += 1
            rs.append(r)
            self.w.emit_jsonl(self._run_record("vision_1024", run_idx, r, image="1024x1024"))
            self.w.print_line(
                "vision_1024 run=%d/%d pt=%s ttft_ms=%s tps=%s itl_p95=%s err=%s"
                % (
                    run_idx + 1,
                    self.a.runs,
                    r["pt"] if r["pt"] is not None else "-",
                    _fmt_num(r["ttft_ms"]),
                    _fmt_num(r["server_decode_tps"] or r["client_decode_tps"]),
                    _fmt_num(r["itl_p95_ms"]),
                    r["error"] or "-",
                )
            )

        good = [r for r in rs if not r["error"]]
        s = self._emit_summary(
            "vision_1024",
            "vision/1024",
            len(good),
            len(rs),
            {
                "ttft_ms": [r["ttft_ms"] for r in good],
                "prompt_tokens": [r["pt"] for r in good],
                "server_decode_tps": [r["server_decode_tps"] for r in good],
                "client_decode_tps": [r["client_decode_tps"] for r in good],
                "itl_p50_ms": [r["itl_p50_ms"] for r in good],
                "itl_p95_ms": [r["itl_p95_ms"] for r in good],
            },
            extra={"image": "1024x1024"},
        )
        self.w.print_line(
            "SUMMARY key=vision/1024 ok=%d/%d ttft_ms=%s tps=%s"
            % (
                len(good),
                len(rs),
                _fmt_num(s["median"]["ttft_ms"]),
                _fmt_num(s["median"]["server_decode_tps"] or s["median"]["client_decode_tps"]),
            )
        )

    # ---- Orchestration

    def run(self):
        t_start = time.monotonic()
        if not self.init_header():
            return 2

        if self.a.cache_phase == "seed":
            self.run_cache_seed()
            return self._finish(t_start)
        if self.a.cache_phase == "restore":
            self.run_cache_restore()
            return self._finish(t_start)

        tests = self.a.tests_list
        self.run_warmup()

        if "canary" in tests:
            if not self.run_canary():
                return self._finish(t_start, stopped_reason="STOPPED_no_answer_to_canary")

        if "decode" in tests or any(m in tests for m in DECODE_MODES):
            self.run_decode_matrix(tests)

        if "prefill_cold" in tests:
            self.run_prefill_cold()
            self._get_stats()  # Track peak RAM right after prefill ladder

        want_ram = "prefill_cached" in tests or "prefill_cached_ram" in tests
        want_disk = (
            ("prefill_cached" in tests and self.a.disk_cache_enabled)
            or ("prefill_cached_disk" in tests)
            or self.a.force_disk_test
        )
        if want_ram or want_disk:
            self.run_prefill_cached(run_ram=want_ram, run_disk=want_disk)
            self._get_stats()

        if any(t in tests for t in ("batch", "batch_c2", "batch_c4", "batch_c8", "batch_c4_plain")):
            self.run_batch(tests)

        if ("vision" in tests or "vision_1024" in tests) and not self.a.no_vision:
            self.run_vision()

        return self._finish(t_start)

    def _finish(self, t_start, stopped_reason=None):
        self._get_stats()
        wall_s = time.monotonic() - t_start
        ok = (self.failed == 0) and (self.canary_fail == 0) and (self.parity_fail == 0)
        verdict = "PASS" if ok else "FAIL"
        end_row = {
            "record": "end",
            "wall_s": round(wall_s, 3),
            "peak_ram_gib": self.peak_ram_gib,
            "footprint_gib": self.footprint_gib,
            "failed_runs": self.failed,
            "canary_fails": self.canary_fail,
            "parity_passed": self.parity_passed,
            "parity_total": self.parity_total,
            "parity_fails": self.parity_fail,
            "warnings": list(self.warnings),
            "stopped_reason": stopped_reason,
            "verdict": verdict,
        }
        self.w.emit_jsonl(end_row)
        self.w.print_line(
            "END verdict=%s wall_s=%.2f peak_ram_gib=%s failed=%d canary_fails=%d parity=%d/%d warnings=%s"
            % (
                verdict,
                wall_s,
                _fmt_num(self.peak_ram_gib, 2),
                self.failed,
                self.canary_fail,
                self.parity_passed,
                self.parity_total,
                ",".join(self.warnings) if self.warnings else "none",
            )
        )
        return 0 if ok else 1


# ---------------------------------------------------------------- compare subcommand

def load_jsonl_run(path):
    meta = None
    summaries = {}
    summary_order = []
    parities = []
    end = None
    with open(os.path.expanduser(path), "r", encoding="utf-8") as fp:
        for raw in fp:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            rec = row.get("record")
            if rec == "meta":
                meta = row
            elif rec == "summary":
                k = row.get("key")
                if k:
                    if k not in summaries:
                        summary_order.append(k)
                    summaries[k] = row
            elif rec == "parity":
                parities.append(row)
            elif rec == "end":
                end = row
    return {"meta": meta or {}, "summaries": summaries, "order": summary_order, "parities": parities, "end": end or {}}


def check_config_mismatches(base_meta, cand_meta):
    b_srv = (base_meta or {}).get("server") or {}
    c_srv = (cand_meta or {}).get("server") or {}
    b_cfg = b_srv.get("config") or {}
    c_cfg = c_srv.get("config") or {}
    b_host = (base_meta or {}).get("host") or {}
    c_host = (cand_meta or {}).get("host") or {}

    checks = [
        ("chip", b_host.get("chip"), c_host.get("chip")),
        ("model", b_srv.get("model"), c_srv.get("model")),
        ("kv_dtype", b_cfg.get("kv_dtype"), c_cfg.get("kv_dtype")),
        ("act_dtype", b_cfg.get("act_dtype"), c_cfg.get("act_dtype")),
        ("prefill_chunk", b_cfg.get("prefill_chunk"), c_cfg.get("prefill_chunk")),
        ("drafter", b_cfg.get("drafter"), c_cfg.get("drafter")),
        ("drafter_dtype", b_cfg.get("drafter_dtype"), c_cfg.get("drafter_dtype")),
    ]
    return [(field, bv, cv) for field, bv, cv in checks if bv != cv]


def _pick_metric_specs(key, base_row, cand_row, args):
    """Return list of (metric_label, base_val, cand_val, higher_is_better, threshold_pct) for a joined key."""
    base_med = base_row.get("median") or {}
    cand_med = cand_row.get("median") or {}
    specs = []

    def tps_pair(bm, cm):
        bv = bm.get("server_decode_tps") if bm.get("server_decode_tps") is not None else bm.get("client_decode_tps")
        cv = cm.get("server_decode_tps") if cm.get("server_decode_tps") is not None else cm.get("client_decode_tps")
        return bv, cv

    if key.startswith("decode/") or key.startswith("decode_deep/"):
        bv, cv = tps_pair(base_med, cand_med)
        specs.append(("tps", bv, cv, True, args.speed_thresh))
        if base_med.get("itl_p95_ms") is not None and cand_med.get("itl_p95_ms") is not None:
            specs.append(("itl_p95_ms", base_med["itl_p95_ms"], cand_med["itl_p95_ms"], False, None))
    elif key.startswith("prefill_cold/"):
        specs.append(("cold_tps", base_med.get("cold_prefill_tps"), cand_med.get("cold_prefill_tps"), True, args.speed_thresh))
        if base_row.get("warm_median_tps") is not None and cand_row.get("warm_median_tps") is not None:
            specs.append(("warm_tps", base_row["warm_median_tps"], cand_row["warm_median_tps"], True, None))
    elif key.startswith("prefill_cached/"):
        specs.append(("ttft_ms", base_med.get("ttft_ms"), cand_med.get("ttft_ms"), False, args.ttft_thresh))
        if base_med.get("tail_prefill_tps") is not None and cand_med.get("tail_prefill_tps") is not None:
            specs.append(("tail_tps", base_med["tail_prefill_tps"], cand_med["tail_prefill_tps"], True, args.speed_thresh))
    elif key.startswith("batch/"):
        specs.append(("agg_tps", base_med.get("agg_tps"), cand_med.get("agg_tps"), True, args.speed_thresh))
        if base_med.get("per_slot_min_tps") is not None and cand_med.get("per_slot_min_tps") is not None:
            specs.append(("min_slot", base_med["per_slot_min_tps"], cand_med["per_slot_min_tps"], True, args.speed_thresh))
    elif key.startswith("vision/"):
        specs.append(("ttft_ms", base_med.get("ttft_ms"), cand_med.get("ttft_ms"), False, args.ttft_thresh))
        bv, cv = tps_pair(base_med, cand_med)
        specs.append(("tps", bv, cv, True, args.speed_thresh))
    return specs


def _classify_delta(base_v, cand_v, higher_is_better, thresh_pct):
    if base_v is None or cand_v is None or base_v == 0:
        return None, "INFO"
    delta_pct = 100.0 * (cand_v - base_v) / abs(base_v)
    if thresh_pct is None:
        return delta_pct, "INFO"
    if higher_is_better:
        if delta_pct <= -thresh_pct:
            return delta_pct, "REGRESS"
        if delta_pct >= thresh_pct:
            return delta_pct, "GAIN"
        return delta_pct, "OK"
    if delta_pct >= thresh_pct:
        return delta_pct, "REGRESS"
    if delta_pct <= -thresh_pct:
        return delta_pct, "GAIN"
    return delta_pct, "OK"


def run_compare(args, stream=None):
    out = stream or sys.stdout
    base = load_jsonl_run(args.base)
    cand = load_jsonl_run(args.cand)

    mismatches = check_config_mismatches(base["meta"], cand["meta"])
    regressions = 0
    lines = ["### ferro-bench compare"]

    def _desc(m):
        srv = m.get("server") or {}
        host = m.get("host") or {}
        return "%s (%s, %s, %s)" % (
            srv.get("model") or "?",
            srv.get("fingerprint") or m.get("engine") or "?",
            m.get("profile") or "?",
            host.get("chip") or "?",
        )

    lines.append("- Base: %s" % _desc(base["meta"]))
    lines.append("- Cand: %s" % _desc(cand["meta"]))

    if mismatches:
        suffix = " (allowed via --allow-mismatch)" if args.allow_mismatch else ""
        lines.append("")
        lines.append("**CONFIG MISMATCH%s:**" % suffix)
        for field, bv, cv in mismatches:
            lines.append("- `%s`: `%s` -> `%s`" % (field, bv, cv))
        if not args.allow_mismatch:
            regressions += 1

    for tag, run_obj in (("Base", base), ("Cand", cand)):
        warns = (run_obj["meta"].get("warnings") or [])
        if "noisy_host" in warns:
            lines.append("- WARNING: %s ran on a `noisy_host`" % tag)

    lines.append("")
    lines.append("| Key | Metric | Base | Cand | Delta | Flag |")
    lines.append("|---|---|---:|---:|---:|---|")

    joined = [k for k in base["order"] if k in cand["summaries"]]
    for key in joined:
        if key == "canary":
            continue
        b_row = base["summaries"][key]
        c_row = cand["summaries"][key]
        for metric_name, bv, cv, higher_better, thresh in _pick_metric_specs(key, b_row, c_row, args):
            if bv is None and cv is None:
                continue
            delta_pct, flag = _classify_delta(bv, cv, higher_better, thresh)
            if flag == "REGRESS":
                regressions += 1
            delta_str = ("%+.1f%%" % delta_pct) if delta_pct is not None else "-"
            lines.append(
                "| `%s` | %s | %s | %s | %s | **%s** |"
                % (key, metric_name, _fmt_num(bv), _fmt_num(cv), delta_str, flag)
            )

    # Peak RAM row
    b_ram = base["end"].get("peak_ram_gib")
    c_ram = cand["end"].get("peak_ram_gib")
    if b_ram is not None and c_ram is not None:
        dp, flag = _classify_delta(b_ram, c_ram, higher_is_better=False, thresh_pct=args.ram_thresh)
        if flag == "REGRESS":
            regressions += 1
        lines.append(
            "| `memory` | peak_ram_gib | %s | %s | %s | **%s** |"
            % (_fmt_num(b_ram, 2), _fmt_num(c_ram, 2), ("%+.1f%%" % dp) if dp is not None else "-", flag)
        )

    # Canary and parity gate rows
    b_cf = base["end"].get("canary_fails", 0)
    c_cf = cand["end"].get("canary_fails", 0)
    if b_cf or c_cf or ("canary" in cand["summaries"]):
        c_ok = (c_cf == 0)
        flag = "OK" if c_ok else "REGRESS"
        if not c_ok:
            regressions += 1
        lines.append(
            "| `gate/canary` | pass | %s | %s | - | **%s** |"
            % ("PASS" if b_cf == 0 else "FAIL", "PASS" if c_ok else "FAIL", flag)
        )

    b_pf = base["end"].get("parity_fails", 0)
    c_pf = cand["end"].get("parity_fails", 0)
    b_pt = base["end"].get("parity_total", len(base["parities"]))
    c_pt = cand["end"].get("parity_total", len(cand["parities"]))
    if b_pt or c_pt or b_pf or c_pf:
        c_ok = (c_pf == 0)
        flag = "OK" if c_ok else "REGRESS"
        if not c_ok:
            regressions += 1
        b_pp = base["end"].get("parity_passed", b_pt - b_pf)
        c_pp = cand["end"].get("parity_passed", c_pt - c_pf)
        lines.append("| `gate/parity` | exact | %d/%d | %d/%d | - | **%s** |" % (b_pp, b_pt, c_pp, c_pt, flag))

    only_base = [k for k in base["order"] if k not in cand["summaries"] and k != "canary"]
    only_cand = [k for k in cand["order"] if k not in base["summaries"] and k != "canary"]
    if only_base or only_cand:
        lines.append("")
        if only_base:
            lines.append("- Base-only keys: %s" % ", ".join("`%s`" % k for k in only_base[:8]))
        if only_cand:
            lines.append("- Cand-only keys: %s" % ", ".join("`%s`" % k for k in only_cand[:8]))

    lines.append("")
    lines.append("Result: %s (blocking issues=%d)" % ("PASS" if regressions == 0 else "REGRESSION", regressions))
    print("\n".join(lines), file=out, flush=True)
    if args.fail_on_regression and regressions > 0:
        return 1
    return 0


# ---------------------------------------------------------------- CLI parsing

def build_parser():
    p = argparse.ArgumentParser(prog="ferro_bench.py", description="Standardized Ferro benchmark suite (ferro-bench-v1).")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run benchmark suite against a live Ferro or OpenAI-compatible server.")
    r.add_argument("--base-url", required=True, help="Server base URL, e.g. http://127.0.0.1:18661/v1")
    r.add_argument("--model", default=None, help="Served model ID (auto-detected from /stats in Ferro mode)")
    r.add_argument("--key-env", default=None, help="NAME of environment variable holding the API key")
    r.add_argument("--profile", default="standard", choices=tuple(PROFILES.keys()))
    r.add_argument("--tests", default=None, help="Comma subset from: " + ",".join(VALID_TEST_NAMES))
    r.add_argument("--domains", default=None, help="Comma subset from: code,math,prose")
    r.add_argument("--efforts", default=None, help="Comma list from: low,high,none,off")
    r.add_argument("--runs", type=int, default=None, help="Override repetitions per test")
    r.add_argument("--gen-tokens", type=int, default=None, help="max_tokens for low/none/off decode and batch")
    r.add_argument("--high-gen-tokens", type=int, default=None, help="max_tokens for high-effort decode")
    r.add_argument("--deep-gen-tokens", type=int, default=None, help="max_tokens for bundled deep decode")
    r.add_argument("--depths", default=None, help="Comma depth list, e.g. 2K,8K,32K,64K,128K")
    r.add_argument("--cached-tails", default=None, help="Comma list from: short,turn")
    r.add_argument("--concurrency", default=None, help="Comma concurrency list, e.g. 2,4,8")
    r.add_argument("--batch-stagger-ms", type=float, default=0.0, help="Optional per-slot launch stagger in ms")
    r.add_argument("--batch-plain", action="store_true", help="Also run batch_c4_plain (enable_drafter=false)")
    r.add_argument("--no-vision", action="store_true", help="Skip vision_1024")
    r.add_argument("--no-warmup", action="store_true", help="Skip untimed warmup request")
    r.add_argument("--no-parity", action="store_true", help="Skip paired greedy plain-vs-draft parity check")
    r.add_argument("--force-disk-test", action="store_true", help="Run Tier 2 disk eviction test even if prefix_disk=false")
    r.add_argument("--no-disk-test", action="store_true", help="Skip Tier 2 disk eviction test")
    r.add_argument("--disk-flush-timeout", type=float, default=5.0, help="Seconds to poll for prefix_disk_saved_total")
    r.add_argument("--disk-flush-poll", type=float, default=0.2, help="Poll interval seconds for disk flush")
    r.add_argument("--cache-phase", choices=("seed", "restore"), default=None, help="Two-phase cold-restart disk cache test")
    r.add_argument("--cache-state", default=None, help="Manifest JSON path for --cache-phase seed|restore")
    r.add_argument("--jsonl", default=None, help="Path to write ferro-bench-v1 JSONL output")
    r.add_argument("--timeout", type=float, default=900.0, help="Per-request HTTP timeout in seconds")
    r.add_argument("--extra", default=None, help="JSON object merged into every request body")
    r.add_argument("--env-note", default="", help="Free-form FERRO_* env var note recorded in meta")
    r.add_argument("--label", default="", help="Optional human label recorded in meta")
    r.add_argument("--skip-host-check", action="store_true", help="Skip read-only localhost ps noisy_host check")
    # Fallback metadata for non-Ferro OpenAI servers
    r.add_argument("--ctx-size", type=int, default=32768, help="Fallback ctx_size when /stats is absent")
    r.add_argument("--slots", type=int, default=4, help="Fallback slots when /stats is absent")
    r.add_argument("--kv-dtype", default=None, help="Fallback kv_dtype tag when /stats is absent")
    r.add_argument("--act-dtype", default=None, help="Fallback act_dtype tag when /stats is absent")
    r.add_argument("--drafter", default="auto", choices=("auto", "on", "off", "none"), help="Drafter mode override/tag")
    r.add_argument("--drafter-dtype", default=None, help="Fallback drafter_dtype tag when /stats is absent")
    r.add_argument("--prefill-chunk", type=int, default=None, help="Fallback prefill_chunk tag when /stats is absent")
    r.add_argument("--prefix-disk", action="store_true", help="Fallback prefix_disk tag when /stats is absent")

    c = sub.add_parser("compare", help="Compare two ferro-bench-v1 JSONL benchmark files.")
    c.add_argument("base", help="Baseline JSONL path")
    c.add_argument("cand", help="Candidate JSONL path")
    c.add_argument("--allow-mismatch", action="store_true", help="Allow differing hardware/config without failing")
    c.add_argument("--fail-on-regression", action="store_true", help="Exit 1 on regression, gate fail, or config mismatch")
    c.add_argument("--speed-thresh", type=float, default=3.0, help="Regression %% threshold for tok/s (default 3.0)")
    c.add_argument("--ttft-thresh", type=float, default=5.0, help="Regression %% threshold for cached TTFT (default 5.0)")
    c.add_argument("--ram-thresh", type=float, default=2.0, help="Regression %% threshold for peak RAM (default 2.0)")
    return p


def resolve_run_args(a, parser):
    prof = PROFILES[a.profile]
    a.runs_explicit = a.runs is not None
    a.runs = a.runs if a.runs is not None else prof["runs"]
    if a.runs < 1:
        parser.error("--runs must be >= 1")
    a.gen_tokens = a.gen_tokens if a.gen_tokens is not None else prof["gen_tokens"]
    a.high_gen_tokens = a.high_gen_tokens if a.high_gen_tokens is not None else prof["high_gen_tokens"]
    a.deep_gen_tokens = a.deep_gen_tokens if a.deep_gen_tokens is not None else prof["deep_gen_tokens"]
    a.disk_cache_enabled = prof["disk_cache"]
    if prof["batch_plain"]:
        a.batch_plain = True

    if a.domains:
        a.domains_list = [x.strip() for x in a.domains.split(",") if x.strip()]
        bad = [x for x in a.domains_list if x not in DOMAINS]
        if bad:
            parser.error("unknown domain(s): %s" % ",".join(bad))
    else:
        a.domains_list = list(prof["domains"])

    if a.efforts:
        a.efforts_list = [x.strip().lower() for x in a.efforts.split(",") if x.strip()]
        bad = [x for x in a.efforts_list if x not in EFFORT_CHOICES]
        if bad:
            parser.error("unknown effort(s): %s" % ",".join(bad))
    else:
        a.efforts_list = list(prof["efforts"])

    if a.depths:
        try:
            a.depths_list = [parse_depth_token(x) for x in a.depths.split(",") if x.strip()]
        except ValueError:
            parser.error("--depths must be integers or K-suffixed values, e.g. 2K,8K,32K")
    else:
        a.depths_list = list(prof["depths"])

    if a.cached_tails:
        a.cached_tails_list = [x.strip() for x in a.cached_tails.split(",") if x.strip()]
        bad = [x for x in a.cached_tails_list if x not in ("short", "turn")]
        if bad:
            parser.error("unknown cached tail(s): %s" % ",".join(bad))
    else:
        a.cached_tails_list = list(prof["cached_tails"])

    if a.concurrency:
        try:
            a.concurrency_list = [int(x.strip()) for x in a.concurrency.split(",") if x.strip()]
            if any(c < 2 for c in a.concurrency_list):
                raise ValueError
        except ValueError:
            parser.error("--concurrency must be comma-separated integers >= 2")
    else:
        a.concurrency_list = list(prof["concurrency"])

    if a.tests:
        a.tests_list = [x.strip() for x in a.tests.split(",") if x.strip()]
        bad = [x for x in a.tests_list if x not in VALID_TEST_NAMES]
        if bad:
            parser.error("unknown test(s): %s" % ",".join(bad))
    else:
        a.tests_list = ["canary", "decode", "prefill_cold", "prefill_cached", "batch"]
        if prof["vision"] and not a.no_vision:
            a.tests_list.append("vision")

    if a.extra:
        try:
            parsed = json.loads(a.extra)
            if not isinstance(parsed, dict):
                raise ValueError
        except ValueError:
            parser.error("--extra must be a JSON object")
    return a


def main(argv=None, stream=None):
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.cmd == "compare":
        return run_compare(args, stream=stream)

    resolve_run_args(args, parser)
    key = None
    if args.key_env:
        key = os.environ.get(args.key_env)
        if not key:
            print(
                "ferro_bench: environment variable %s is not set (pass its NAME, not the secret)" % args.key_env,
                file=sys.stderr,
            )
            return 2

    jsonl_fp = None
    if args.jsonl:
        path = os.path.expanduser(args.jsonl)
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        jsonl_fp = open(path, "w", encoding="utf-8")

    try:
        writer = Writer([key], jsonl_fp=jsonl_fp, stream=stream)
        return FerroBench(args, key, writer).run()
    finally:
        if jsonl_fp is not None:
            jsonl_fp.close()


if __name__ == "__main__":
    sys.exit(main())
