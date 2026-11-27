#!/usr/bin/env python3
"""HTTP conformance suite for hivengine serving v1 (hivengine serving v1).

Pure Python 3 standard library only; runnable with `python3 -I`.

Usage:
    python3 -I tools/e4_conformance.py --url http://127.0.0.1:18650 \\
        --key-file /path/to/key --profile <script|toy|real> [--model <id>]

Never prints, logs, or includes the API key in any output or error message.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import os
import re
import secrets
import socket
import struct
import sys
import threading
import time
import urllib.parse
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

# Contract C6 / §6.8: exact 14 E4 metric names and Prometheus types.
E4_METRICS: dict[str, str] = {
    "vllm:prompt_tokens_total": "counter",
    "vllm:generation_tokens_total": "counter",
    "vllm:request_success_total": "counter",
    "vllm:request_cancelled_total": "counter",
    "vllm:num_requests_running": "gauge",
    "vllm:num_requests_waiting": "gauge",
    "vllm:kv_cache_usage_perc": "gauge",
    "hivengine:generation_tokens_live": "counter",
    "hivengine:prefill_tokens_total": "counter",
    "hivengine:prefill_tokens_live": "gauge",
    "hivengine:requests_prefilling": "gauge",
    "hivengine:request_failed_total": "counter",
    "hivengine:request_rejected_total": "counter",
    "hivengine:memory_mb": "gauge",
}

# Contract C6: E5/E6 metric names that must be absent in E4.
E5_E6_METRICS: frozenset[str] = frozenset(
    {
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "hivengine:prefix_cache_tokens_total",
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    }
)

# Speculative decoding counters exposed alongside the base 14 metrics.
SPEC_DECODE_METRICS: dict[str, str] = {
    "vllm:spec_decode_num_drafts_total": "counter",
    "vllm:spec_decode_num_draft_tokens_total": "counter",
    "vllm:spec_decode_num_accepted_tokens_total": "counter",
}

EI_METRICS: dict[str, str] = {**E4_METRICS, **SPEC_DECODE_METRICS}

# E5 prefix-cache counters remain absent on `ei` until E5 merges.
E5_PREFIX_METRICS: frozenset[str] = frozenset(
    {
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "hivengine:prefix_cache_tokens_total",
    }
)

BODY_LIMIT_BYTES = 64 * 1024 * 1024

WEATHER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather forecast for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            },
            "required": ["city"],
        },
    },
}

TIME_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current local time in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
            },
            "required": ["city"],
        },
    },
}


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Pure-stdlib RGB8 PNG encoder for synthetic vision tests."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    idat = zlib.compress(raw)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def make_oversized_png_header(width: int, height: int) -> bytes:
    """Minimal PNG header with arbitrary dimensions (triggers >4096 refusal without large allocation)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", b"") + _png_chunk(b"IEND", b"")


def to_data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def default_image_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "fixtures" / "prompts" / "ei-v1"


def redact(text: str, key: Optional[str]) -> str:
    """Scrub any occurrence of the API key before printing."""
    if key:
        return text.replace(key, "<REDACTED>")
    return text


@dataclass
class HttpResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    elapsed: float

    def json(self) -> Any:
        try:
            return json.loads(self.body.decode("utf-8"))
        except Exception as exc:
            snippet = self.body[:200].decode("utf-8", errors="replace")
            raise AssertionError(f"invalid JSON response (status {self.status}): {snippet!r}") from exc

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


@dataclass
class SseResponse:
    status: int
    headers: dict[str, str]
    events: list[dict[str, Any]] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)
    saw_done: bool = False
    raw_body: bytes = b""
    elapsed: float = 0.0


@dataclass
class ParsedMetrics:
    helps: dict[str, str]
    types: dict[str, str]
    values: dict[str, float]
    labeled_lines: list[str]
    malformed_lines: list[str]


def parse_metrics(text: str) -> ParsedMetrics:
    helps: dict[str, str] = {}
    types: dict[str, str] = {}
    values: dict[str, float] = {}
    labeled_lines: list[str] = []
    malformed_lines: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# HELP "):
            parts = line[7:].split(None, 1)
            if len(parts) >= 1:
                helps[parts[0]] = parts[1] if len(parts) == 2 else ""
            continue
        if line.startswith("# TYPE "):
            parts = line[7:].split()
            if len(parts) == 2:
                types[parts[0]] = parts[1]
            else:
                malformed_lines.append(line)
            continue
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            malformed_lines.append(line)
            continue
        metric_name = parts[0]
        if "{" in metric_name or "}" in metric_name:
            labeled_lines.append(line)
            metric_name = metric_name.split("{", 1)[0]
        try:
            values[metric_name] = float(parts[1])
        except ValueError:
            malformed_lines.append(line)

    return ParsedMetrics(
        helps=helps,
        types=types,
        values=values,
        labeled_lines=labeled_lines,
        malformed_lines=malformed_lines,
    )


class Client:
    """Minimal stdlib HTTP/1.1 client with secret-safe error handling."""

    def __init__(self, base_url: str, key: Optional[str]) -> None:
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
        if not parsed.hostname:
            raise ValueError(f"missing host in URL: {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.prefix = parsed.path.rstrip("/")
        self.key = key

    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def _auth_header(self, auth: str) -> Optional[str]:
        if auth == "none":
            return None
        if auth == "wrong":
            return "Bearer hivengine-conformance-invalid-key"
        if not self.key:
            return None
        if auth == "mixed_case":
            return f"bEaReR {self.key}"
        return f"Bearer {self.key}"

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        raw_body: Optional[bytes] = None,
        headers: Optional[dict[str, str]] = None,
        auth: str = "default",
        timeout: float = 30.0,
    ) -> HttpResponse:
        req_headers: dict[str, str] = {}
        auth_val = self._auth_header(auth)
        if auth_val is not None:
            req_headers["Authorization"] = auth_val
        payload: Optional[bytes]
        if raw_body is not None:
            payload = raw_body
            req_headers.setdefault("Content-Type", "application/json")
        elif body is not None:
            payload = json.dumps(body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        else:
            payload = None
        if headers:
            req_headers.update(headers)

        t0 = time.monotonic()
        conn = self._connect(timeout)
        try:
            conn.request(method, self.prefix + path, body=payload, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return HttpResponse(resp.status, hdrs, data, time.monotonic() - t0)
        finally:
            conn.close()

    def post_oversized(self, path: str, total_bytes: int, timeout: float = 30.0) -> HttpResponse:
        """Send an oversized JSON-ish body in chunks, tolerating early 413 + close."""
        req_headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Content-Length": str(total_bytes),
        }
        auth_val = self._auth_header("default")
        if auth_val is not None:
            req_headers["Authorization"] = auth_val

        t0 = time.monotonic()
        conn = self._connect(timeout)
        try:
            conn.putrequest("POST", self.prefix + path)
            for k, v in req_headers.items():
                conn.putheader(k, v)
            conn.endheaders()

            chunk_size = 1024 * 1024
            chunk = b" " * chunk_size
            sent = 0
            try:
                while sent < total_bytes:
                    n = min(chunk_size, total_bytes - sent)
                    conn.send(chunk if n == chunk_size else b" " * n)
                    sent += n
            except (BrokenPipeError, ConnectionResetError, OSError):
                # Server may immediately write 413 and close before reading the entire body.
                pass

            resp = conn.getresponse()
            data = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return HttpResponse(resp.status, hdrs, data, time.monotonic() - t0)
        finally:
            conn.close()

    def stream_sse(
        self,
        path: str,
        body: dict[str, Any],
        *,
        auth: str = "default",
        timeout: float = 60.0,
        cancel_after_events: Optional[int] = None,
    ) -> SseResponse:
        req_headers = {"Content-Type": "application/json"}
        auth_val = self._auth_header(auth)
        if auth_val is not None:
            req_headers["Authorization"] = auth_val
        payload = json.dumps(body).encode("utf-8")

        t0 = time.monotonic()
        conn = self._connect(timeout)
        try:
            conn.request("POST", self.prefix + path, body=payload, headers=req_headers)
            resp = conn.getresponse()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            if resp.status != 200:
                raw = resp.read()
                return SseResponse(
                    status=resp.status,
                    headers=hdrs,
                    raw_body=raw,
                    elapsed=time.monotonic() - t0,
                )

            events: list[dict[str, Any]] = []
            comments: list[str] = []
            saw_done = False

            while True:
                line_bytes = resp.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    continue
                if line.startswith(":"):
                    comments.append(line)
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        parsed = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise AssertionError(f"invalid SSE JSON event: {data_str!r}") from exc
                    events.append(parsed)
                    if cancel_after_events is not None and len(events) >= cancel_after_events:
                        # Immediately drop TCP connection to trigger cancellation.
                        break

            return SseResponse(
                status=resp.status,
                headers=hdrs,
                events=events,
                comments=comments,
                saw_done=saw_done,
                elapsed=time.monotonic() - t0,
            )
        finally:
            conn.close()


def assert_error_shape(
    resp: HttpResponse,
    expected_status: int,
    *,
    expected_type: Optional[str] = None,
    expected_codes: Optional[str | tuple[str, ...]] = None,
    expected_param: Optional[str] = None,
) -> dict[str, Any]:
    assert resp.status == expected_status, (
        f"expected HTTP {expected_status}, got {resp.status}: {resp.text()[:200]!r}"
    )
    doc = resp.json()
    assert isinstance(doc, dict) and isinstance(doc.get("error"), dict), (
        f"response missing OpenAI error object: {doc!r}"
    )
    err = doc["error"]
    for key in ("message", "type", "code"):
        assert isinstance(err.get(key), str) and err[key], (
            f"error.{key} must be a non-empty string: {err!r}"
        )
    if expected_type is not None:
        assert err["type"] == expected_type, f"expected error.type={expected_type!r}, got {err['type']!r}"
    if expected_codes is not None:
        codes = (expected_codes,) if isinstance(expected_codes, str) else expected_codes
        assert err["code"] in codes, f"expected error.code in {codes!r}, got {err['code']!r}"
    if expected_param is not None:
        assert err.get("param") == expected_param, (
            f"expected error.param={expected_param!r}, got {err.get('param')!r}"
        )
    return err


def fold_chat_stream(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Fold SSE chat.completion.chunk events into the equivalent message (§6.2–§6.3, E4-D6)."""
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    tool_arg_chunks: dict[int, list[str]] = {}
    finish_reason: Optional[str] = None
    usage: Optional[dict[str, Any]] = None
    ids: set[str] = set()
    first_role: Optional[str] = None
    usage_chunk_index: Optional[int] = None

    for idx, ev in enumerate(events):
        if "error" in ev:
            continue
        if "id" in ev:
            ids.add(ev["id"])
        choices = ev.get("choices")
        if choices == [] and "usage" in ev and ev["usage"] is not None:
            usage = ev["usage"]
            usage_chunk_index = idx
            continue
        if not choices:
            continue
        ch0 = choices[0]
        delta = ch0.get("delta") or {}
        if first_role is None and "role" in delta:
            first_role = delta["role"]
        if delta.get("reasoning_content"):
            reasoning_parts.append(delta["reasoning_content"])
        if delta.get("content"):
            content_parts.append(delta["content"])
        if delta.get("tool_calls"):
            for tc in delta["tool_calls"]:
                ti = tc["index"]
                entry = tool_calls.setdefault(
                    ti,
                    {
                        "id": "",
                        "type": "",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    entry["id"] = tc["id"]
                if tc.get("type"):
                    entry["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] = fn["name"]
                if "arguments" in fn and fn["arguments"] is not None:
                    entry["function"]["arguments"] += fn["arguments"]
                    tool_arg_chunks.setdefault(ti, []).append(fn["arguments"])
        if ch0.get("finish_reason") is not None:
            finish_reason = ch0["finish_reason"]

    ordered_calls = [tool_calls[i] for i in sorted(tool_calls)]
    return {
        "ids": ids,
        "first_role": first_role,
        "reasoning_content": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": ordered_calls,
        "tool_arg_chunks": tool_arg_chunks,
        "finish_reason": finish_reason,
        "usage": usage,
        "usage_chunk_index": usage_chunk_index,
    }


def assert_usage_shape(usage: Any, *, require_nonzero_completion: bool = True) -> None:
    assert isinstance(usage, dict), f"usage must be a dict, got {usage!r}"
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    tt = usage.get("total_tokens")
    assert isinstance(pt, int) and pt > 0, f"invalid prompt_tokens: {usage!r}"
    assert isinstance(ct, int) and (ct > 0 if require_nonzero_completion else ct >= 0), (
        f"invalid completion_tokens: {usage!r}"
    )
    assert isinstance(tt, int) and tt == pt + ct, f"total_tokens != prompt + completion: {usage!r}"


class Runner:
    def __init__(self, key: Optional[str], out: Any = None) -> None:
        self.key = key
        self.out = out if out is not None else sys.stdout
        self.passed = 0
        self.total = 0
        self.results: list[tuple[str, bool, str]] = []

    def check(self, name: str, fn: Callable[[], None]) -> bool:
        self.total += 1
        try:
            fn()
        except Exception as exc:
            msg = redact(f"{type(exc).__name__}: {exc}", self.key)
            self.results.append((name, False, msg))
            print(f"FAIL {name}: {msg}", file=self.out, flush=True)
            return False
        self.passed += 1
        self.results.append((name, True, ""))
        print(f"PASS {name}", file=self.out, flush=True)
        return True

    def summary(self) -> int:
        print(f"conformance {self.passed} of {self.total}", file=self.out, flush=True)
        return 0 if self.total > 0 and self.passed == self.total else 1


def discover_model(client: Client, explicit_model: Optional[str]) -> str:
    if explicit_model:
        return explicit_model
    resp = client.request("GET", "/v1/models")
    if resp.status == 200:
        doc = resp.json()
        data = doc.get("data")
        if isinstance(data, list) and data and isinstance(data[0].get("id"), str):
            return data[0]["id"]
    return "unknown-model"


def scrape_metrics(client: Client) -> tuple[HttpResponse, ParsedMetrics]:
    resp = client.request("GET", "/metrics", timeout=5.0)
    assert resp.status == 200, f"GET /metrics status {resp.status}"
    return resp, parse_metrics(resp.text())


def wait_for_idle(client: Client, timeout: float = 5.0) -> ParsedMetrics:
    deadline = time.monotonic() + timeout
    last = parse_metrics("")
    while time.monotonic() < deadline:
        _, m = scrape_metrics(client)
        last = m
        if m.values.get("vllm:num_requests_running", 1) == 0 and m.values.get("vllm:num_requests_waiting", 1) == 0:
            return m
        time.sleep(0.05)
    return last


# ---------------------------------------------------------------------------
# Profile: script (>= 60 checks covering §6.5, §6.6, auth, streaming, tools,
# engine errors, queue, cancellation, metrics deltas)
# ---------------------------------------------------------------------------
def run_script_profile(client: Client, runner: Runner, model_id: str) -> None:
    initial_metrics: dict[str, float] = {}
    plain_ref: dict[str, Any] = {}

    def capture_initial_metrics() -> None:
        resp, m = scrape_metrics(client)
        assert resp.elapsed < 1.0, f"/metrics took {resp.elapsed:.3f}s (>= 1s)"
        ct = resp.headers.get("content-type", "")
        assert ct.startswith("text/plain; version=0.0.4"), f"bad Content-Type: {ct!r}"
        initial_metrics.update(m.values)

    # --- Group A: Auth & Routes ---
    if client.key:
        runner.check(
            "auth_missing_key_models_401",
            lambda: assert_error_shape(
                client.request("GET", "/v1/models", auth="none"),
                401,
                expected_type="invalid_request_error",
                expected_codes="invalid_api_key",
            ),
        )
        runner.check(
            "auth_wrong_key_models_401",
            lambda: assert_error_shape(
                client.request("GET", "/v1/models", auth="wrong"),
                401,
                expected_type="invalid_request_error",
                expected_codes="invalid_api_key",
            ),
        )
        runner.check(
            "auth_missing_key_health_401",
            lambda: assert_error_shape(
                client.request("GET", "/health", auth="none"),
                401,
                expected_type="invalid_request_error",
                expected_codes="invalid_api_key",
            ),
        )
        runner.check(
            "auth_missing_key_metrics_401",
            lambda: assert_error_shape(
                client.request("GET", "/metrics", auth="none"),
                401,
                expected_type="invalid_request_error",
                expected_codes="invalid_api_key",
            ),
        )
        runner.check(
            "auth_missing_key_chat_401",
            lambda: assert_error_shape(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": model_id, "messages": [{"role": "user", "content": "hi"}]},
                    auth="none",
                ),
                401,
                expected_type="invalid_request_error",
                expected_codes="invalid_api_key",
            ),
        )
        runner.check(
            "auth_bearer_case_insensitive",
            lambda: _assert_status(client.request("GET", "/v1/models", auth="mixed_case"), 200),
        )

    def check_health() -> None:
        r = client.request("GET", "/health")
        _assert_status(r, 200)
        assert r.json() == {"status": "ok"}, f"unexpected /health body: {r.json()!r}"

    runner.check("health_ok_200", check_health)

    def check_models_list() -> None:
        r = client.request("GET", "/v1/models")
        _assert_status(r, 200)
        doc = r.json()
        assert doc.get("object") == "list", f"bad object: {doc!r}"
        data = doc.get("data")
        assert isinstance(data, list) and len(data) == 1, f"expected 1 model row: {doc!r}"
        row = data[0]
        assert row.get("id") == model_id, f"model id mismatch: {row!r}"
        assert row.get("object") == "model", f"row object mismatch: {row!r}"
        assert row.get("owned_by") == "hivengine", f"owned_by mismatch: {row!r}"
        assert row.get("state") == "ready", f"state mismatch: {row!r}"

    runner.check("models_list_contract", check_models_list)

    def check_models_get_served() -> None:
        r = client.request("GET", f"/v1/models/{urllib.parse.quote(model_id, safe='')}")
        _assert_status(r, 200)
        row = r.json()
        assert row.get("id") == model_id and row.get("state") == "ready", f"bad row: {row!r}"

    runner.check("models_get_served_id_200", check_models_get_served)

    runner.check(
        "models_get_unknown_404",
        lambda: assert_error_shape(
            client.request("GET", "/v1/models/no-such-model-xyz"),
            404,
            expected_type="invalid_request_error",
            expected_codes="model_not_found",
        ),
    )

    runner.check(
        "route_unknown_404",
        lambda: assert_error_shape(
            client.request("GET", "/v1/does-not-exist"),
            404,
            expected_type="invalid_request_error",
            expected_codes="not_found",
        ),
    )

    def check_wrong_method() -> None:
        r = client.request("DELETE", "/v1/models")
        assert_error_shape(
            r,
            405,
            expected_type="invalid_request_error",
            expected_codes="method_not_allowed",
        )
        assert "allow" in r.headers, f"405 missing Allow header: {r.headers!r}"

    runner.check("route_wrong_method_405", check_wrong_method)

    # --- Group B: Metrics Contract ---
    runner.check("metrics_content_type_and_fast", capture_initial_metrics)

    def check_metrics_14_names() -> None:
        _, m = scrape_metrics(client)
        assert not m.malformed_lines, f"malformed metric lines: {m.malformed_lines[:5]!r}"
        for name, mtype in E4_METRICS.items():
            assert name in m.helps, f"missing # HELP for {name}"
            assert m.types.get(name) == mtype, (
                f"wrong # TYPE for {name}: got {m.types.get(name)!r}, want {mtype!r}"
            )
            assert name in m.values, f"missing sample line for {name}"
        extra = set(m.values) - set(E4_METRICS)
        assert not extra, f"unexpected extra metric names in E4: {sorted(extra)!r}"

    runner.check("metrics_has_all_14_e4_names_and_types", check_metrics_14_names)

    def check_metrics_no_e5_e6() -> None:
        resp, m = scrape_metrics(client)
        text = resp.text()
        for name in E5_E6_METRICS:
            assert name not in m.values and name not in m.types and name not in text, (
                f"E5/E6 metric leaked into E4 /metrics: {name}"
            )

    runner.check("metrics_no_e5_or_e6_names", check_metrics_no_e5_e6)

    def check_metrics_no_labels() -> None:
        _, m = scrape_metrics(client)
        assert not m.labeled_lines, f"metrics must have no labels: {m.labeled_lines[:3]!r}"

    runner.check("metrics_no_labels", check_metrics_no_labels)

    def check_metrics_gauges() -> None:
        _, m = scrape_metrics(client)
        kv = m.values["vllm:kv_cache_usage_perc"]
        assert 0.0 <= kv <= 1.0, f"kv_cache_usage_perc out of 0..1: {kv}"
        assert m.values["hivengine:memory_mb"] >= 0.0, "memory_mb must be >= 0"

    runner.check("metrics_idle_gauges_valid", check_metrics_gauges)

    # --- Group C: Chat Completions (plain & stream) ---
    def check_chat_plain() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "What is 19x23?"}],
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        doc = r.json()
        assert doc.get("object") == "chat.completion", f"bad object: {doc!r}"
        assert doc.get("model") == model_id, f"bad model: {doc!r}"
        assert isinstance(doc.get("id"), str) and doc["id"].startswith("chatcmpl-"), (
            f"bad id: {doc.get('id')!r}"
        )
        assert isinstance(doc.get("system_fingerprint"), str) and doc["system_fingerprint"], (
            "missing system_fingerprint"
        )
        ch0 = doc["choices"][0]
        msg = ch0["message"]
        assert msg.get("role") == "assistant", f"bad role: {msg!r}"
        assert msg.get("content") == "437", f"expected default content '437', got {msg.get('content')!r}"
        assert msg.get("reasoning_content") == "Fine.", (
            f"expected default reasoning 'Fine.', got {msg.get('reasoning_content')!r}"
        )
        assert ch0.get("finish_reason") == "stop", f"bad finish_reason: {ch0!r}"
        usage = doc.get("usage")
        assert_usage_shape(usage)
        assert usage.get("prompt_tokens_details", {}).get("cached_tokens") == 0, f"bad prompt_tokens_details: {usage!r}"
        assert isinstance(usage.get("completion_tokens_details", {}).get("reasoning_tokens"), int), (
            f"missing reasoning_tokens: {usage!r}"
        )
        plain_ref["content"] = msg["content"]
        plain_ref["reasoning_content"] = msg["reasoning_content"]
        plain_ref["finish_reason"] = ch0["finish_reason"]

    runner.check("chat_plain_basic", check_chat_plain)

    def check_chat_model_absent() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hello"}], "temperature": 0},
        )
        _assert_status(r, 200)
        assert r.json().get("model") == model_id, f"absent model did not resolve to {model_id!r}"

    runner.check("chat_model_absent_uses_served_id", check_chat_model_absent)

    stream_ref: dict[str, Any] = {}

    def check_chat_stream() -> None:
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "What is 19x23?"}],
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse.status == 200, f"expected 200 SSE, got {sse.status}"
        assert "text/event-stream" in sse.headers.get("content-type", ""), (
            f"bad stream Content-Type: {sse.headers.get('content-type')!r}"
        )
        assert sse.saw_done, "stream missing data: [DONE]"
        assert len(sse.events) >= 3, f"too few SSE events: {len(sse.events)}"
        for ev in sse.events:
            assert ev.get("object") == "chat.completion.chunk", f"bad chunk object: {ev!r}"
            assert ev.get("model") == model_id, f"bad chunk model: {ev!r}"
        folded = fold_chat_stream(sse.events)
        assert len(folded["ids"]) == 1, f"chunk ids not uniform: {folded['ids']!r}"
        assert folded["first_role"] == "assistant", f"first chunk missing role=assistant: {sse.events[0]!r}"
        assert folded["finish_reason"] == "stop", f"bad stream finish_reason: {folded['finish_reason']!r}"
        assert folded["usage"] is not None, "missing usage chunk with include_usage=true"
        assert folded["usage_chunk_index"] == len(sse.events) - 1, (
            f"usage chunk must be last before [DONE]: idx {folded['usage_chunk_index']} of {len(sse.events)}"
        )
        assert_usage_shape(folded["usage"])
        stream_ref.update(folded)

    runner.check("chat_stream_basic_and_usage", check_chat_stream)

    def check_stream_equals_plain() -> None:
        assert plain_ref and stream_ref, "prerequisite plain/stream checks failed"
        assert stream_ref["content"] == plain_ref["content"], (
            f"stream content {stream_ref['content']!r} != plain {plain_ref['content']!r}"
        )
        assert stream_ref["reasoning_content"] == plain_ref["reasoning_content"], (
            f"stream reasoning {stream_ref['reasoning_content']!r} != plain {plain_ref['reasoning_content']!r}"
        )
        assert stream_ref["finish_reason"] == plain_ref["finish_reason"], (
            f"stream finish {stream_ref['finish_reason']!r} != plain {plain_ref['finish_reason']!r}"
        )

    runner.check("chat_stream_equals_plain", check_stream_equals_plain)

    def check_chat_stream_no_usage() -> None:
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0,
                "stream": True,
            },
        )
        assert sse.status == 200 and sse.saw_done, "stream failed"
        folded = fold_chat_stream(sse.events)
        assert folded["usage"] is None, f"unexpected usage chunk when include_usage omitted: {folded['usage']!r}"

    runner.check("chat_stream_no_usage_when_omitted", check_chat_stream_no_usage)

    def check_max_tokens_length() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2,
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        assert r.json()["choices"][0]["finish_reason"] == "length"

    runner.check("chat_max_tokens_length_finish", check_max_tokens_length)

    def check_max_completion_tokens_supersedes() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 200,
                "max_completion_tokens": 2,
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        assert r.json()["choices"][0]["finish_reason"] == "length"

    runner.check("chat_max_completion_tokens_supersedes", check_max_completion_tokens_supersedes)

    def check_max_tokens_zero_null() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 0,
                "max_completion_tokens": None,
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        assert r.json()["choices"][0]["finish_reason"] == "stop"

    runner.check("chat_max_tokens_zero_and_null_omitted", check_max_tokens_zero_null)

    def check_max_tokens_cut_header() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10_000_000,
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        hdr = r.headers.get("x-hivengine-max-tokens", "")
        assert "->" in hdr and "10000000" in hdr, f"expected x-hivengine-max-tokens cut header, got {hdr!r}"

    runner.check("chat_max_tokens_cut_header", check_max_tokens_cut_header)

    def check_chat_stop_string() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["37"],
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        ch0 = r.json()["choices"][0]
        assert ch0["message"]["content"] == "4", f"stop '37' did not cut '437' to '4': {ch0!r}"
        assert ch0["finish_reason"] == "stop"

    runner.check("chat_stop_string_cuts_answer", check_chat_stop_string)

    def check_chat_roles_developer_and_list_content() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {"role": "developer", "content": "Be brief."},
                    {"role": "user", "content": [{"type": "text", "text": "Say hi"}]},
                ],
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        assert r.json()["choices"][0]["finish_reason"] == "stop"

    runner.check("chat_developer_role_and_text_parts", check_chat_roles_developer_and_list_content)

    # --- Group D: Completions (plain & stream) ---
    def check_completions_plain() -> None:
        r = client.request(
            "POST",
            "/v1/completions",
            {"model": model_id, "prompt": "Hello world", "temperature": 0},
        )
        _assert_status(r, 200)
        doc = r.json()
        assert doc.get("object") == "text_completion", f"bad object: {doc!r}"
        assert doc.get("model") == model_id
        ch0 = doc["choices"][0]
        assert isinstance(ch0.get("text"), str) and len(ch0["text"]) > 0, f"empty text: {ch0!r}"
        assert ch0.get("finish_reason") in ("stop", "length"), f"bad finish_reason: {ch0!r}"
        assert_usage_shape(doc.get("usage"))

    runner.check("completions_plain_text_prompt", check_completions_plain)

    def check_completions_token_ids() -> None:
        r = client.request(
            "POST",
            "/v1/completions",
            {"model": model_id, "prompt": [72, 105], "temperature": 0},
        )
        _assert_status(r, 200)
        assert r.json().get("object") == "text_completion"

    runner.check("completions_plain_token_ids_prompt", check_completions_token_ids)

    def check_completions_single_list() -> None:
        r = client.request(
            "POST",
            "/v1/completions",
            {"model": model_id, "prompt": ["Hello"], "temperature": 0},
        )
        _assert_status(r, 200)
        assert r.json().get("object") == "text_completion"

    runner.check("completions_plain_single_list_prompt", check_completions_single_list)

    def check_completions_stream() -> None:
        sse = client.stream_sse(
            "/v1/completions",
            {
                "model": model_id,
                "prompt": "Hello",
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse.status == 200 and sse.saw_done, "completions stream failed"
        assert "text/event-stream" in sse.headers.get("content-type", "")
        text_parts: list[str] = []
        finish_reason = None
        usage = None
        for idx, ev in enumerate(sse.events):
            assert ev.get("object") == "text_completion", f"bad chunk object: {ev!r}"
            choices = ev.get("choices")
            if choices == [] and ev.get("usage") is not None:
                usage = ev["usage"]
                assert idx == len(sse.events) - 1, "usage chunk must be last before [DONE]"
            elif choices:
                if choices[0].get("text"):
                    text_parts.append(choices[0]["text"])
                if choices[0].get("finish_reason") is not None:
                    finish_reason = choices[0]["finish_reason"]
        assert "".join(text_parts), "completions stream emitted no text"
        assert finish_reason in ("stop", "length"), f"bad finish_reason: {finish_reason!r}"
        assert_usage_shape(usage)

    runner.check("completions_stream_with_usage", check_completions_stream)

    def check_completions_stop() -> None:
        r = client.request(
            "POST",
            "/v1/completions",
            {"model": model_id, "prompt": "Hello", "stop": ["</think>"], "temperature": 0},
        )
        _assert_status(r, 200)
        ch0 = r.json()["choices"][0]
        assert "</think>" not in ch0["text"], f"stop string leaked into text: {ch0!r}"
        assert ch0["finish_reason"] == "stop"

    runner.check("completions_stop_string", check_completions_stop)

    # --- Group E: Effort, Thinking, Headers & Ignored Fields ---
    def check_effort(body_extra: dict[str, Any], expected_header: str) -> None:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
        }
        payload.update(body_extra)
        r = client.request("POST", "/v1/chat/completions", payload)
        _assert_status(r, 200)
        got = r.headers.get("x-hivengine-effort", "")
        assert got == expected_header, f"x-hivengine-effort={got!r}, want {expected_header!r}"

    runner.check("effort_default_high_header", lambda: check_effort({}, "high"))
    runner.check("effort_low_header", lambda: check_effort({"reasoning_effort": "low"}, "low"))
    runner.check("effort_max_header", lambda: check_effort({"reasoning_effort": "max"}, "max"))
    runner.check(
        "effort_medium_folds_to_high",
        lambda: check_effort({"reasoning_effort": "medium"}, "high (asked medium)"),
    )
    runner.check(
        "effort_xhigh_folds_to_max",
        lambda: check_effort({"reasoning_effort": "xhigh"}, "max (asked xhigh)"),
    )

    def check_thinking_off() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        hdr = r.headers.get("x-hivengine-effort", "")
        assert hdr.startswith("low"), f"thinking-off must serve at low, got header {hdr!r}"
        msg = r.json()["choices"][0]["message"]
        assert msg.get("reasoning_content"), f"thinking-off must still return reasoning: {msg!r}"

    runner.check("effort_thinking_off_served_at_low", check_thinking_off)

    def check_chat_template_kwargs_extra() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"clear_thinking": True, "unused_custom_flag": "abc"},
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        # Contract B1: a key the engine does not read is ignored with a warning, never
        # handed to the template.
        hdr = r.headers.get("x-hivengine-ignored", "")
        assert "chat_template_kwargs.unused_custom_flag" in hdr, f"expected the kwarg warned: {hdr!r}"

    runner.check("chat_template_kwargs_extra_key_accepted", check_chat_template_kwargs_extra)

    def check_ignored_unknown_header() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "foo_bar_baz": 42,
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        hdr = r.headers.get("x-hivengine-ignored", "")
        assert "foo_bar_baz" in hdr, f"expected foo_bar_baz in x-hivengine-ignored, got {hdr!r}"

    runner.check("ignored_unknown_field_header", check_ignored_unknown_header)

    def check_silent_ignored_fields() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "user": "tester",
                "store": False,
                "metadata": {"k": "v"},
                "service_tier": "auto",
                "modalities": ["text"],
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        hdr = r.headers.get("x-hivengine-ignored", "")
        for name in ("user", "store", "metadata", "service_tier", "modalities"):
            assert name not in hdr, f"silent field {name} unexpectedly warned in {hdr!r}"

    runner.check("ignored_silent_fields_no_warning", check_silent_ignored_fields)

    def check_response_format_text_and_json_object() -> None:
        r1 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "text"},
                "temperature": 0,
            },
        )
        _assert_status(r1, 200)
        assert "response_format" not in r1.headers.get("x-hivengine-ignored", "")

        r2 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_object"},
                "temperature": 0,
            },
        )
        _assert_status(r2, 200)
        assert "response_format" in r2.headers.get("x-hivengine-ignored", ""), (
            f"json_object must warn in x-hivengine-ignored: {r2.headers!r}"
        )

    runner.check("response_format_text_ok_and_json_object_warned", check_response_format_text_and_json_object)

    # --- Group F: Validation & Error Codes (§6.5, §6.6) ---
    runner.check(
        "err_invalid_json_400",
        lambda: assert_error_shape(
            client.request("POST", "/v1/chat/completions", raw_body=b"{not json"),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_json",
        ),
    )

    runner.check(
        "err_model_not_found_404",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": "definitely-not-this-model", "messages": [{"role": "user", "content": "hi"}]},
            ),
            404,
            expected_type="invalid_request_error",
            expected_codes="model_not_found",
        ),
    )

    runner.check(
        "err_empty_messages_400",
        lambda: assert_error_shape(
            client.request("POST", "/v1/chat/completions", {"model": model_id, "messages": []}),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
        ),
    )

    runner.check(
        "err_bad_role_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "alien", "content": "hi"}]},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
        ),
    )

    runner.check(
        "err_temperature_out_of_range_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "temperature": 2.5},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
            expected_param="temperature",
        ),
    )

    runner.check(
        "err_top_p_out_of_range_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "top_p": 1.5},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
            expected_param="top_p",
        ),
    )

    runner.check(
        "err_top_k_out_of_range_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "top_k": 2000},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
            expected_param="top_k",
        ),
    )

    runner.check(
        "err_min_p_out_of_range_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "min_p": -0.1},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
            expected_param="min_p",
        ),
    )

    runner.check(
        "err_penalties_out_of_range_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "presence_penalty": 3.0},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
            expected_param="presence_penalty",
        ),
    )

    runner.check(
        "err_repetition_penalty_out_of_range_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "repetition_penalty": 12.0},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
        ),
    )

    runner.check(
        "err_negative_max_tokens_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "max_tokens": -5},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
        ),
    )

    runner.check(
        "err_stop_too_many_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stop": [f"s{i}" for i in range(17)],
                },
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
            expected_param="stop",
        ),
    )

    runner.check(
        "err_logit_bias_out_of_range_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "logit_bias": {"0": 200},
                },
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
            expected_param="logit_bias",
        ),
    )

    runner.check(
        "err_effort_invalid_word_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "turbo",
                },
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
        ),
    )

    runner.check(
        "err_n_gt_1_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "n": 2},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes=("invalid_value", "unsupported_parameter"),
        ),
    )

    runner.check(
        "err_logprobs_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "logprobs": True},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="unsupported_parameter",
        ),
    )

    runner.check(
        "err_legacy_functions_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "functions": [{"name": "legacy_fn"}],
                },
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes=("unsupported_parameter", "invalid_value"),
        ),
    )

    runner.check(
        "err_strict_json_schema_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "s", "strict": True, "schema": {"type": "object"}},
                    },
                },
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="unsupported_parameter",
        ),
    )

    runner.check(
        "err_image_part_unsupported_content_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                            ],
                        }
                    ],
                },
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="unsupported_content",
        ),
    )

    runner.check(
        "err_tool_choice_undeclared_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [WEATHER_TOOL],
                    "tool_choice": {"type": "function", "function": {"name": "undeclared_fn"}},
                },
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
        ),
    )

    runner.check(
        "err_tool_duplicate_name_400",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [WEATHER_TOOL, WEATHER_TOOL],
                },
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
        ),
    )

    runner.check(
        "err_completions_empty_prompt_400",
        lambda: assert_error_shape(
            client.request("POST", "/v1/completions", {"model": model_id, "prompt": ""}),
            400,
            expected_type="invalid_request_error",
            expected_codes="empty_prompt",
        ),
    )

    runner.check(
        "err_completions_multi_prompt_400",
        lambda: assert_error_shape(
            client.request("POST", "/v1/completions", {"model": model_id, "prompt": ["a", "b"]}),
            400,
            expected_type="invalid_request_error",
            expected_codes=("invalid_value", "unsupported_parameter"),
        ),
    )

    runner.check(
        "err_completions_echo_unsupported_400",
        lambda: assert_error_shape(
            client.request("POST", "/v1/completions", {"model": model_id, "prompt": "hi", "echo": True}),
            400,
            expected_type="invalid_request_error",
            expected_codes="unsupported_parameter",
        ),
    )

    def check_context_length_exceeded() -> None:
        # Toy tokenizer encodes 1 byte = 1 token; try 40k then 300k if ctx_size is larger.
        for size in (40_000, 300_000):
            r = client.request(
                "POST",
                "/v1/completions",
                {"model": model_id, "prompt": "a" * size, "max_tokens": 1},
            )
            if r.status == 400:
                assert_error_shape(
                    r,
                    400,
                    expected_type="invalid_request_error",
                    expected_codes="context_length_exceeded",
                )
                return
        raise AssertionError("expected 400 context_length_exceeded on oversized prompt")

    runner.check("err_context_length_exceeded_400", check_context_length_exceeded)

    def check_body_too_large() -> None:
        r = client.post_oversized("/v1/chat/completions", BODY_LIMIT_BYTES + 64)
        assert_error_shape(
            r,
            413,
            expected_type="invalid_request_error",
            expected_codes="request_too_large",
        )

    runner.check("err_body_too_large_413", check_body_too_large)

    # --- Group G: Tools, Streaming Tool Calls, Engine Errors, Cancellation, Queue, Metrics Deltas ---
    def check_tool_round_trip() -> None:
        r1 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "@@weather@@"}],
                "tools": [WEATHER_TOOL],
                "temperature": 0,
            },
        )
        _assert_status(r1, 200)
        ch0 = r1.json()["choices"][0]
        assert ch0["finish_reason"] == "tool_calls", f"expected tool_calls, got {ch0!r}"
        msg = ch0["message"]
        tcs = msg.get("tool_calls")
        assert isinstance(tcs, list) and len(tcs) == 1, f"expected 1 tool call: {msg!r}"
        tc = tcs[0]
        assert isinstance(tc.get("id"), str) and tc["id"].startswith("call_"), f"bad call id: {tc!r}"
        assert tc.get("type") == "function"
        assert tc["function"]["name"] == "get_weather"
        parsed_args = json.loads(tc["function"]["arguments"])
        assert parsed_args == {"city": "Paris"}, f"unexpected tool args: {parsed_args!r}"

        # Turn 2: feed tool result back (without @@weather@@ trigger so ScriptCore answers normally).
        r2 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {"role": "user", "content": "What is the weather in Paris?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": msg.get("reasoning_content"),
                        "tool_calls": tcs,
                    },
                    {"role": "tool", "tool_call_id": tc["id"], "content": "Sunny, 21C"},
                ],
                "tools": [WEATHER_TOOL],
                "temperature": 0,
            },
        )
        _assert_status(r2, 200)
        ch2 = r2.json()["choices"][0]
        assert ch2["finish_reason"] == "stop", f"turn 2 expected stop, got {ch2!r}"
        assert ch2["message"].get("content"), f"turn 2 empty content: {ch2!r}"

    runner.check("tool_round_trip_plain", check_tool_round_trip)

    def check_tool_call_stream() -> None:
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "@@weather@@"}],
                "tools": [WEATHER_TOOL],
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse.status == 200 and sse.saw_done, "tool stream failed"
        folded = fold_chat_stream(sse.events)
        assert folded["finish_reason"] == "tool_calls", f"expected tool_calls: {folded!r}"
        assert len(folded["tool_calls"]) == 1, f"expected 1 streamed call: {folded!r}"
        tc = folded["tool_calls"][0]
        assert tc["id"].startswith("call_") and tc["type"] == "function"
        assert tc["function"]["name"] == "get_weather"
        parsed_args = json.loads(tc["function"]["arguments"])
        assert parsed_args == {"city": "Paris"}, f"bad streamed tool args: {parsed_args!r}"
        # Per-argument streaming emits start (arguments=="") then argument/closing fragments.
        arg_chunks = folded["tool_arg_chunks"].get(0, [])
        assert len(arg_chunks) >= 2 and arg_chunks[0] == "", (
            f"expected start chunk with empty arguments followed by arg fragments, got {arg_chunks!r}"
        )
        assert_usage_shape(folded["usage"])

    runner.check("tool_call_stream_per_arg_valid_json", check_tool_call_stream)

    def check_tool_choice_none() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "@@weather@@"}],
                "tools": [WEATHER_TOOL],
                "tool_choice": "none",
                "temperature": 0,
            },
        )
        _assert_status(r, 200)
        ch0 = r.json()["choices"][0]
        assert not ch0["message"].get("tool_calls"), f"tool_choice=none must not return calls: {ch0!r}"
        assert ch0["finish_reason"] == "stop"

    runner.check("tool_choice_none_blocks_tools", check_tool_choice_none)

    runner.check(
        "engine_error_plain_500",
        lambda: assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "@@boom@@"}],
                    "temperature": 0,
                },
            ),
            500,
            expected_type="server_error",
            expected_codes="engine_error",
        ),
    )

    def check_engine_error_stream() -> None:
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "@@boom@@"}],
                "temperature": 0,
                "stream": True,
            },
        )
        assert sse.status == 200, f"expected 200 SSE before mid-stream error, got {sse.status}"
        assert not sse.saw_done, "mid-stream engine error must NOT emit data: [DONE]"
        err_events = [ev["error"] for ev in sse.events if isinstance(ev.get("error"), dict)]
        assert err_events, f"expected SSE error event, got events={sse.events!r}"
        assert err_events[-1].get("code") == "engine_error", f"bad SSE error event: {err_events[-1]!r}"

    runner.check("engine_error_stream_event", check_engine_error_stream)

    def check_cancel_stream() -> None:
        _, before = scrape_metrics(client)
        cancelled_before = before.values["vllm:request_cancelled_total"]

        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "@@slow@@"}],
                "temperature": 0,
                "stream": True,
            },
            cancel_after_events=1,
            timeout=15.0,
        )
        assert sse.status == 200 and len(sse.events) >= 1, "failed to start slow stream"

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _, after = scrape_metrics(client)
            if (
                after.values["vllm:request_cancelled_total"] > cancelled_before
                and after.values["vllm:num_requests_running"] == 0
            ):
                return
            time.sleep(0.05)
        _, final = scrape_metrics(client)
        raise AssertionError(
            f"cancellation not observed: cancelled {cancelled_before} -> "
            f"{final.values['vllm:request_cancelled_total']}, running={final.values['vllm:num_requests_running']}"
        )

    runner.check("cancel_stream_disconnect", check_cancel_stream)

    def check_queue_saturation() -> None:
        results: list[HttpResponse] = []
        errors: list[Exception] = []
        lock = threading.Lock()
        barrier = threading.Barrier(6)

        def worker() -> None:
            try:
                barrier.wait(timeout=5.0)
                r = client.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "@@slow@@"}],
                        "temperature": 0,
                    },
                    timeout=15.0,
                )
                with lock:
                    results.append(r)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)

        assert not errors, f"queue concurrency errors: {errors!r}"
        assert len(results) == 6, f"expected 6 responses, got {len(results)}"
        statuses = [r.status for r in results]
        saw_backpressure = False
        for r in results:
            if r.status == 429:
                assert_error_shape(r, 429, expected_type="rate_limit_error", expected_codes="queue_full")
                assert "retry-after" in r.headers, "429 queue_full missing Retry-After header"
                saw_backpressure = True
            elif r.status == 503:
                assert_error_shape(r, 503, expected_type="server_error", expected_codes="queue_timeout")
                assert "retry-after" in r.headers, "503 queue_timeout missing Retry-After header"
                saw_backpressure = True
            else:
                assert r.status == 200, f"unexpected status under queue load: {statuses!r}"
        assert saw_backpressure, f"expected 429 queue_full or 503 queue_timeout under 6 slow jobs, got {statuses!r}"

    runner.check("queue_saturation_backpressure", check_queue_saturation)

    def check_metrics_deltas() -> None:
        m = wait_for_idle(client, timeout=5.0)
        assert initial_metrics, "initial metrics were not captured"
        for counter in (
            "vllm:prompt_tokens_total",
            "vllm:generation_tokens_total",
            "vllm:request_success_total",
            "vllm:request_cancelled_total",
            "hivengine:generation_tokens_live",
            "hivengine:prefill_tokens_total",
            "hivengine:request_failed_total",
            "hivengine:request_rejected_total",
        ):
            before = initial_metrics.get(counter, 0.0)
            after = m.values.get(counter, 0.0)
            assert after > before, f"counter {counter} did not increase: {before} -> {after}"
        assert m.values["hivengine:generation_tokens_live"] >= m.values["vllm:generation_tokens_total"], (
            "generation_tokens_live < generation_tokens_total"
        )
        assert m.values["vllm:num_requests_running"] == 0, "slots still busy after idle wait"
        assert m.values["vllm:num_requests_waiting"] == 0, "queue still non-empty after idle wait"

    runner.check("metrics_deltas_after_requests", check_metrics_deltas)


# ---------------------------------------------------------------------------
# Profile: toy (live toy pack checks)
# ---------------------------------------------------------------------------
def run_toy_profile(client: Client, runner: Runner, model_id: str) -> None:
    initial_metrics: dict[str, float] = {}
    greedy_plain: dict[str, Any] = {}
    greedy_stream: dict[str, Any] = {}

    if client.key:
        runner.check(
            "toy_auth_missing_key_401",
            lambda: assert_error_shape(
                client.request("GET", "/v1/models", auth="none"),
                401,
                expected_type="invalid_request_error",
                expected_codes="invalid_api_key",
            ),
        )
        runner.check(
            "toy_auth_wrong_key_401",
            lambda: assert_error_shape(
                client.request("GET", "/v1/models", auth="wrong"),
                401,
                expected_type="invalid_request_error",
                expected_codes="invalid_api_key",
            ),
        )
        runner.check(
            "toy_auth_bearer_case_insensitive",
            lambda: _assert_status(client.request("GET", "/v1/models", auth="mixed_case"), 200),
        )

    runner.check(
        "toy_health_ok",
        lambda: _assert_json_eq(client.request("GET", "/health"), 200, {"status": "ok"}),
    )

    def check_models() -> None:
        r = client.request("GET", "/v1/models")
        _assert_status(r, 200)
        doc = r.json()
        assert doc["object"] == "list" and len(doc["data"]) == 1
        row = doc["data"][0]
        assert row["id"] == model_id and row["owned_by"] == "hivengine" and row["state"] == "ready"

    runner.check("toy_models_ready", check_models)

    def check_metrics_init() -> None:
        resp, m = scrape_metrics(client)
        assert resp.elapsed < 1.0
        assert resp.headers.get("content-type", "").startswith("text/plain; version=0.0.4")
        for name, mtype in E4_METRICS.items():
            assert m.types.get(name) == mtype and name in m.values
        assert not m.labeled_lines
        for name in E5_E6_METRICS:
            assert name not in m.values
        initial_metrics.update(m.values)

    runner.check("toy_metrics_contract", check_metrics_init)

    def check_chat_plain_greedy() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Hello"}],
                "temperature": 0,
                "max_tokens": 16,
            },
        )
        _assert_status(r, 200)
        doc = r.json()
        assert doc["object"] == "chat.completion" and doc["model"] == model_id
        ch0 = doc["choices"][0]
        assert ch0["finish_reason"] in ("stop", "length", "tool_calls")
        assert_usage_shape(doc["usage"])
        greedy_plain["content"] = ch0["message"].get("content") or ""
        greedy_plain["reasoning_content"] = ch0["message"].get("reasoning_content") or ""
        greedy_plain["finish_reason"] = ch0["finish_reason"]

    runner.check("toy_chat_plain_greedy", check_chat_plain_greedy)

    def check_chat_stream_greedy() -> None:
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Hello"}],
                "temperature": 0,
                "max_tokens": 16,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse.status == 200 and sse.saw_done
        folded = fold_chat_stream(sse.events)
        assert folded["first_role"] == "assistant"
        assert folded["finish_reason"] in ("stop", "length", "tool_calls")
        assert folded["usage_chunk_index"] == len(sse.events) - 1
        assert_usage_shape(folded["usage"])
        greedy_stream.update(folded)

    runner.check("toy_chat_stream_greedy", check_chat_stream_greedy)

    def check_toy_stream_eq_plain() -> None:
        assert greedy_plain and greedy_stream
        assert greedy_stream["content"] == greedy_plain["content"]
        assert greedy_stream["reasoning_content"] == greedy_plain["reasoning_content"]
        assert greedy_stream["finish_reason"] == greedy_plain["finish_reason"]

    runner.check("toy_chat_stream_equals_plain", check_toy_stream_eq_plain)

    def check_seed_deterministic() -> None:
        body = {
            "model": model_id,
            "messages": [{"role": "user", "content": "Hello"}],
            "temperature": 0.8,
            "seed": 42,
            "max_tokens": 16,
        }
        r1 = client.request("POST", "/v1/chat/completions", body)
        r2 = client.request("POST", "/v1/chat/completions", body)
        _assert_status(r1, 200)
        _assert_status(r2, 200)
        assert r1.json()["choices"][0]["message"] == r2.json()["choices"][0]["message"]

    runner.check("toy_deterministic_seed", check_seed_deterministic)

    def check_completions_plain_and_stream() -> None:
        r = client.request(
            "POST",
            "/v1/completions",
            {"model": model_id, "prompt": "Hello", "temperature": 0, "max_tokens": 12},
        )
        _assert_status(r, 200)
        assert r.json()["object"] == "text_completion"
        sse = client.stream_sse(
            "/v1/completions",
            {
                "model": model_id,
                "prompt": "Hello",
                "temperature": 0,
                "max_tokens": 12,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse.status == 200 and sse.saw_done

    runner.check("toy_completions_plain_and_stream", check_completions_plain_and_stream)

    def check_toy_thinking_off() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0,
                "max_tokens": 8,
            },
        )
        _assert_status(r, 200)
        assert r.headers.get("x-hivengine-effort", "").startswith("low")

    runner.check("toy_thinking_off_served_at_low", check_toy_thinking_off)

    runner.check(
        "toy_validation_errors",
        lambda: (
            assert_error_shape(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "temperature": 5.0},
                ),
                400,
                expected_type="invalid_request_error",
                expected_codes="invalid_value",
            ),
            assert_error_shape(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}]},
                ),
                404,
                expected_type="invalid_request_error",
                expected_codes="model_not_found",
            ),
        ),
    )

    def check_toy_metrics_deltas() -> None:
        m = wait_for_idle(client, timeout=5.0)
        for counter in (
            "vllm:prompt_tokens_total",
            "vllm:generation_tokens_total",
            "vllm:request_success_total",
            "hivengine:generation_tokens_live",
        ):
            assert m.values[counter] > initial_metrics.get(counter, 0.0), (
                f"{counter} did not increase"
            )

    runner.check("toy_metrics_deltas", check_toy_metrics_deltas)


# ---------------------------------------------------------------------------
# Profile: real (W3 checks of §11.4 and §13.5)
# ---------------------------------------------------------------------------
def run_real_profile(client: Client, runner: Runner, model_id: str) -> None:
    canary_prompt = "What is 19 × 23? Answer with the number only."
    canary_stream_folded: dict[str, Any] = {}

    def check_auth_and_readiness() -> None:
        if client.key:
            assert_error_shape(
                client.request("GET", "/v1/models", auth="none"),
                401,
                expected_type="invalid_request_error",
                expected_codes="invalid_api_key",
            )
        _assert_json_eq(client.request("GET", "/health"), 200, {"status": "ok"})
        r = client.request("GET", "/v1/models")
        _assert_status(r, 200)
        doc = r.json()
        assert doc["object"] == "list" and len(doc["data"]) == 1
        assert doc["data"][0]["id"] == model_id and doc["data"][0]["state"] == "ready"

    runner.check("real_auth_and_readiness", check_auth_and_readiness)

    def check_metrics_contract() -> None:
        resp, m = scrape_metrics(client)
        assert resp.elapsed < 1.0, f"/metrics scrape took {resp.elapsed:.3f}s"
        assert resp.headers.get("content-type", "").startswith("text/plain; version=0.0.4")
        for name, mtype in E4_METRICS.items():
            assert m.types.get(name) == mtype and name in m.values
        assert not m.labeled_lines
        for name in E5_E6_METRICS:
            assert name not in m.values

    runner.check("real_metrics_contract_and_speed", check_metrics_contract)

    def check_canary_stream() -> None:
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": canary_prompt}],
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=180.0,
        )
        assert sse.status == 200 and sse.saw_done
        folded = fold_chat_stream(sse.events)
        assert "437" in folded["content"], f"canary stream content missing 437: {folded['content']!r}"
        assert folded["reasoning_content"], "canary stream reasoning_content is empty"
        assert folded["finish_reason"] == "stop", f"canary stream finish_reason={folded['finish_reason']!r}"
        assert folded["usage_chunk_index"] == len(sse.events) - 1
        assert_usage_shape(folded["usage"])
        canary_stream_folded.update(folded)

    runner.check("real_canary_stream", check_canary_stream)

    def check_canary_plain() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": canary_prompt}],
                "temperature": 0,
            },
            timeout=180.0,
        )
        _assert_status(r, 200)
        doc = r.json()
        ch0 = doc["choices"][0]
        msg = ch0["message"]
        assert "437" in (msg.get("content") or ""), f"canary plain missing 437: {msg!r}"
        assert msg.get("reasoning_content"), "canary plain reasoning_content empty"
        assert ch0["finish_reason"] == "stop"
        if canary_stream_folded:
            assert msg["content"] == canary_stream_folded["content"], "plain != folded stream content"
            assert msg["reasoning_content"] == canary_stream_folded["reasoning_content"], (
                "plain != folded stream reasoning"
            )

    runner.check("real_canary_plain_and_equals_stream", check_canary_plain)

    def check_tool_round_trip() -> None:
        r1 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {"role": "user", "content": "What is the weather in Paris for 3 days? Use the tool."}
                ],
                "tools": [WEATHER_TOOL],
                "temperature": 0,
            },
            timeout=180.0,
        )
        _assert_status(r1, 200)
        ch0 = r1.json()["choices"][0]
        assert ch0["finish_reason"] == "tool_calls", f"expected tool_calls, got {ch0!r}"
        msg = ch0["message"]
        tcs = msg.get("tool_calls") or []
        assert len(tcs) >= 1, f"no tool_calls returned: {msg!r}"
        tc = tcs[0]
        assert tc["function"]["name"] == "get_weather", f"wrong tool name: {tc!r}"
        args = json.loads(tc["function"]["arguments"])
        assert isinstance(args.get("city"), str) and args["city"], f"city not string: {args!r}"
        assert type(args.get("days")) is int and args["days"] == 3, (
            f"days must be integer 3, got {args.get('days')!r} ({type(args.get('days')).__name__})"
        )

        r2 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {"role": "user", "content": "What is the weather in Paris for 3 days? Use the tool."},
                    {
                        "role": "assistant",
                        "content": msg.get("content"),
                        "reasoning_content": msg.get("reasoning_content"),
                        "tool_calls": tcs,
                    },
                    {"role": "tool", "tool_call_id": tc["id"], "content": "Sunny, 21C"},
                ],
                "tools": [WEATHER_TOOL],
                "temperature": 0,
            },
            timeout=180.0,
        )
        _assert_status(r2, 200)
        ch2 = r2.json()["choices"][0]
        assert ch2["finish_reason"] == "stop", f"follow-up finish_reason={ch2['finish_reason']!r}"
        txt = (ch2["message"].get("content") or "").lower()
        assert "sunny" in txt or "21" in txt, f"follow-up answer missing Sunny/21: {txt!r}"

    runner.check("real_tool_round_trip_get_weather", check_tool_round_trip)

    def check_thinking_off() -> None:
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                # The canary prompt, not "Say ok.": W3 runs w3-3 and w3-4 (2026-11-22) showed the model writes
                # no thought at all for a trivial prompt (gen=3, think=0), so it cannot test the return.
                "messages": [{"role": "user", "content": canary_prompt}],
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0,
                "max_tokens": 64,
            },
            timeout=180.0,
        )
        _assert_status(r, 200)
        assert r.headers.get("x-hivengine-effort", "").startswith("low")
        assert r.json()["choices"][0]["message"].get("reasoning_content")

    runner.check("real_thinking_off_served_at_low", check_thinking_off)

    def check_long_prompt_keepalive_and_prefill() -> None:
        paragraph = (
            "Harbour lights mark the edge of the dark the way punctuation marks the edge of a sentence. "
            "The keeper of a lighthouse does not fight the sea; he only insists that it be noticed. "
        )
        # ~120 KB (~25k–30k tokens in BPE).
        long_text = (paragraph * 700) + "\nReply with the single word OK."

        stop_scraping = threading.Event()
        prefill_live_samples: list[float] = []
        scrape_latencies: list[float] = []
        scrape_errors: list[str] = []

        def scraper() -> None:
            while not stop_scraping.is_set():
                try:
                    resp, m = scrape_metrics(client)
                    scrape_latencies.append(resp.elapsed)
                    prefill_live_samples.append(m.values.get("hivengine:prefill_tokens_live", 0.0))
                except Exception as exc:
                    scrape_errors.append(str(exc))
                stop_scraping.wait(0.25)

        t = threading.Thread(target=scraper, daemon=True)
        t.start()
        try:
            sse = client.stream_sse(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": long_text}],
                    "temperature": 0,
                    "max_tokens": 64,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                timeout=300.0,
            )
        finally:
            stop_scraping.set()
            t.join(timeout=5.0)

        assert sse.status == 200 and sse.saw_done, "long prompt stream failed"
        assert not scrape_errors, f"/metrics scrape errors during prefill: {scrape_errors[:3]!r}"
        assert scrape_latencies and max(scrape_latencies) < 1.0, (
            f"/metrics exceeded 1s during prefill: max={max(scrape_latencies) if scrape_latencies else -1:.3f}s"
        )
        assert any("keepalive" in c for c in sse.comments), (
            f"expected SSE keepalive comment during long prefill, got comments={sse.comments!r}"
        )
        assert any(v > 0 for v in prefill_live_samples), (
            f"hivengine:prefill_tokens_live never became > 0 during prefill: {prefill_live_samples[:10]!r}"
        )
        folded = fold_chat_stream(sse.events)
        assert_usage_shape(folded["usage"])

    runner.check("real_long_prompt_keepalive_and_live_prefill", check_long_prompt_keepalive_and_prefill)

    def check_metrics_scrape_fast() -> None:
        resp, _ = scrape_metrics(client)
        assert resp.elapsed < 1.0, f"final /metrics took {resp.elapsed:.3f}s"

    runner.check("real_metrics_scrape_under_1s", check_metrics_scrape_fast)


# ---------------------------------------------------------------------------
# Profiles: inkling (real Inkling 2 Mini HR-NAX) & inkling-toy (live toy pack)
# Inkling 2 Mini HTTP conformance
# ---------------------------------------------------------------------------
def run_inkling_profile(
    client: Client,
    runner: Runner,
    model_id: str,
    *,
    toy: bool = False,
    image_dir: Optional[Path] = None,
    full_ctx: int = 0,
    slots: int = 2,
) -> None:
    pfx = "inkling_toy_" if toy else "inkling_"
    img_root = image_dir if image_dir is not None else default_image_dir()
    canary_prompt = "What is 19 × 23? Answer with the number only."
    initial_metrics: dict[str, float] = {}
    canary_stream_folded: dict[str, Any] = {}

    def check_auth_and_readiness() -> None:
        if client.key:
            for method, path, body in (
                ("GET", "/v1/models", None),
                ("GET", "/health", None),
                ("GET", "/metrics", None),
                (
                    "POST",
                    "/v1/chat/completions",
                    {"model": model_id, "messages": [{"role": "user", "content": "hi"}]},
                ),
            ):
                assert_error_shape(
                    client.request(method, path, body, auth="none"),
                    401,
                    expected_type="invalid_request_error",
                    expected_codes="invalid_api_key",
                )
            assert_error_shape(
                client.request("GET", "/v1/models", auth="wrong"),
                401,
                expected_type="invalid_request_error",
                expected_codes="invalid_api_key",
            )
            _assert_status(client.request("GET", "/v1/models", auth="mixed_case"), 200)

        _assert_json_eq(client.request("GET", "/health"), 200, {"status": "ok"})
        r = client.request("GET", "/v1/models")
        _assert_status(r, 200)
        doc = r.json()
        assert doc.get("object") == "list" and len(doc.get("data") or []) == 1, f"bad models list: {doc!r}"
        row = doc["data"][0]
        assert row.get("id") == model_id and row.get("owned_by") == "hivengine" and row.get("state") == "ready", (
            f"bad model row: {row!r}"
        )
        r_one = client.request("GET", f"/v1/models/{urllib.parse.quote(model_id, safe='')}")
        _assert_status(r_one, 200)
        assert r_one.json().get("id") == model_id
        assert_error_shape(
            client.request("GET", "/v1/models/no-such-model-xyz"),
            404,
            expected_type="invalid_request_error",
            expected_codes="model_not_found",
        )
        assert_error_shape(
            client.request("GET", "/v1/does-not-exist"),
            404,
            expected_type="invalid_request_error",
            expected_codes="not_found",
        )
        r_405 = client.request("DELETE", "/v1/models")
        assert_error_shape(
            r_405,
            405,
            expected_type="invalid_request_error",
            expected_codes="method_not_allowed",
        )
        assert "allow" in r_405.headers, f"405 missing Allow header: {r_405.headers!r}"

    runner.check(f"{pfx}auth_and_readiness", check_auth_and_readiness)

    def check_metrics_contract() -> None:
        resp, m = scrape_metrics(client)
        assert resp.elapsed < 1.0, f"/metrics scrape took {resp.elapsed:.3f}s"
        ct = resp.headers.get("content-type", "")
        assert ct.startswith("text/plain; version=0.0.4"), f"bad Content-Type: {ct!r}"
        assert not m.malformed_lines, f"malformed metric lines: {m.malformed_lines[:5]!r}"
        assert not m.labeled_lines, f"metrics must have no labels: {m.labeled_lines[:3]!r}"
        for name, mtype in EI_METRICS.items():
            assert name in m.helps, f"missing # HELP for {name}"
            assert m.types.get(name) == mtype, f"wrong # TYPE for {name}: got {m.types.get(name)!r}, want {mtype!r}"
            assert name in m.values, f"missing sample line for {name}"
        extra = set(m.values) - set(EI_METRICS)
        assert not extra, f"unexpected extra metric names: {sorted(extra)!r}"
        text = resp.text()
        for name in E5_PREFIX_METRICS:
            assert name not in m.values and name not in m.types and name not in text, (
                f"E5 prefix metric leaked into /metrics: {name}"
            )
        kv = m.values["vllm:kv_cache_usage_perc"]
        assert 0.0 <= kv <= 1.0, f"kv_cache_usage_perc out of 0..1: {kv}"
        assert m.values["hivengine:memory_mb"] >= 0.0, "memory_mb must be >= 0"
        initial_metrics.update(m.values)

    runner.check(f"{pfx}metrics_contract", check_metrics_contract)

    def check_canary_stream() -> None:
        prompt = "Hello" if toy else canary_prompt
        max_tok = 16 if toy else 512
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "reasoning_effort": "low",
                "max_tokens": max_tok,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=180.0,
        )
        assert sse.status == 200 and sse.saw_done, f"stream failed: status={sse.status} done={sse.saw_done}"
        assert "text/event-stream" in sse.headers.get("content-type", "")
        assert sse.headers.get("x-hivengine-effort") == "low (0.2)", (
            f"bad effort header: {sse.headers.get('x-hivengine-effort')!r}"
        )
        folded = fold_chat_stream(sse.events)
        assert len(folded["ids"]) == 1, f"chunk ids not uniform: {folded['ids']!r}"
        assert folded["first_role"] == "assistant", f"first chunk missing role=assistant"
        assert folded["usage"] is not None, "missing usage chunk with include_usage=true"
        assert folded["usage_chunk_index"] == len(sse.events) - 1, "usage chunk must be last before [DONE]"
        assert_usage_shape(folded["usage"])
        timings = folded["usage"].get("timings") or {}
        assert isinstance(timings.get("draft_n"), int) and isinstance(timings.get("draft_accepted_n"), int), (
            f"missing draft timings: {timings!r}"
        )
        if toy:
            assert folded["finish_reason"] in ("stop", "length", "tool_calls")
        else:
            assert "437" in folded["content"], f"canary stream content missing 437: {folded['content']!r}"
            assert folded["reasoning_content"], "canary stream reasoning_content is empty at effort=low"
            assert folded["finish_reason"] == "stop", f"canary stream finish_reason={folded['finish_reason']!r}"
        canary_stream_folded.update(folded)

    runner.check(f"{pfx}canary_stream", check_canary_stream)

    def check_canary_plain() -> None:
        prompt = "Hello" if toy else canary_prompt
        max_tok = 16 if toy else 512
        r = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "reasoning_effort": "low",
                "max_tokens": max_tok,
            },
            timeout=180.0,
        )
        _assert_status(r, 200)
        assert r.headers.get("x-hivengine-effort") == "low (0.2)"
        doc = r.json()
        assert doc.get("object") == "chat.completion" and doc.get("model") == model_id
        assert isinstance(doc.get("id"), str) and doc["id"].startswith("chatcmpl-")
        assert isinstance(doc.get("system_fingerprint"), str) and doc["system_fingerprint"]
        ch0 = doc["choices"][0]
        msg = ch0["message"]
        assert_usage_shape(doc.get("usage"))
        plain_content = msg.get("content") or ""
        plain_reasoning = msg.get("reasoning_content") or ""
        if not toy:
            assert "437" in plain_content, f"canary plain missing 437: {msg!r}"
            assert plain_reasoning, "canary plain reasoning_content empty"
            assert ch0["finish_reason"] == "stop"
        if canary_stream_folded:
            assert plain_content == canary_stream_folded["content"], "plain != folded stream content"
            assert plain_reasoning == canary_stream_folded["reasoning_content"], "plain != folded stream reasoning"
            assert ch0["finish_reason"] == canary_stream_folded["finish_reason"], "plain != folded finish_reason"

    runner.check(f"{pfx}canary_plain_and_equals_stream", check_canary_plain)

    def check_sampling_seed_deterministic() -> None:
        tag = secrets.token_hex(4)
        body = {
            "model": model_id,
            "messages": [{"role": "user", "content": f"[{tag}] Name three coastal towns."}],
            "temperature": 1.0,
            "top_p": 0.95,
            "seed": 42,
            "reasoning_effort": "none",
            "max_tokens": 24,
        }
        r1 = client.request("POST", "/v1/chat/completions", body, timeout=180.0)
        r2 = client.request("POST", "/v1/chat/completions", body, timeout=180.0)
        _assert_status(r1, 200)
        _assert_status(r2, 200)
        c1 = r1.json()["choices"][0]
        c2 = r2.json()["choices"][0]
        assert c1["message"] == c2["message"] and c1["finish_reason"] == c2["finish_reason"], (
            f"seed=42 not deterministic: {c1!r} != {c2!r}"
        )

    runner.check(f"{pfx}sampling_seed_deterministic", check_sampling_seed_deterministic)

    def check_effort_headers_and_thinking_off() -> None:
        r_def = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Say ok."}],
                "temperature": 0,
                "max_tokens": 8,
            },
            timeout=120.0,
        )
        _assert_status(r_def, 200)
        assert r_def.headers.get("x-hivengine-effort") == "0.9", (
            f"default Inkling effort must be 0.9, got {r_def.headers.get('x-hivengine-effort')!r}"
        )

        r_num = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Say ok."}],
                "reasoning_effort": 0.5,
                "temperature": 0,
                "max_tokens": 8,
            },
            timeout=120.0,
        )
        _assert_status(r_num, 200)
        assert r_num.headers.get("x-hivengine-effort") == "0.5", (
            f"numeric effort header mismatch: {r_num.headers.get('x-hivengine-effort')!r}"
        )

        r_off = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Hello" if toy else canary_prompt}],
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0,
                "max_tokens": 8 if toy else 64,
            },
            timeout=180.0,
        )
        _assert_status(r_off, 200)
        assert r_off.headers.get("x-hivengine-effort") == "none (0) (asked off)", (
            f"thinking-off header mismatch: {r_off.headers.get('x-hivengine-effort')!r}"
        )
        if not toy:
            assert "437" in (r_off.json()["choices"][0]["message"].get("content") or ""), (
                f"thinking-off canary missing 437: {r_off.json()['choices'][0]!r}"
            )

        for bad_effort in ("turbo", 1.5):
            assert_error_shape(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "hi"}],
                        "reasoning_effort": bad_effort,
                    },
                ),
                400,
                expected_type="invalid_request_error",
                expected_codes="invalid_value",
                expected_param="reasoning_effort",
            )

        r_ign = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Say ok."}],
                "foo_bar_baz": 42,
                "chat_template_kwargs": {"clear_thinking": True},
                "reasoning_effort": "none",
                "temperature": 0,
                "max_tokens": 8,
            },
            timeout=120.0,
        )
        _assert_status(r_ign, 200)
        ign_hdr = r_ign.headers.get("x-hivengine-ignored", "")
        assert "foo_bar_baz" in ign_hdr and "chat_template_kwargs.clear_thinking" in ign_hdr, (
            f"expected ignored warnings, got {ign_hdr!r}"
        )

    runner.check(f"{pfx}effort_headers_and_thinking_off", check_effort_headers_and_thinking_off)

    def check_completions_plain_and_stream() -> None:
        r = client.request(
            "POST",
            "/v1/completions",
            {"model": model_id, "prompt": "Hello", "temperature": 0, "max_tokens": 12},
            timeout=120.0,
        )
        _assert_status(r, 200)
        doc = r.json()
        assert doc.get("object") == "text_completion" and doc.get("model") == model_id
        assert_usage_shape(doc.get("usage"))
        sse = client.stream_sse(
            "/v1/completions",
            {
                "model": model_id,
                "prompt": "Hello",
                "temperature": 0,
                "max_tokens": 12,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=120.0,
        )
        assert sse.status == 200 and sse.saw_done
        assert sse.events and sse.events[-1].get("choices") == [] and sse.events[-1].get("usage") is not None

    runner.check(f"{pfx}completions_plain_and_stream", check_completions_plain_and_stream)

    if not toy:
        def check_tool_round_trip_and_stream() -> None:
            req_body: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "What is the weather in Paris for 3 days? Use the get_weather tool.",
                    }
                ],
                "tools": [WEATHER_TOOL],
                "temperature": 0,
                "reasoning_effort": "low",
                "max_tokens": 512,
            }
            r1 = client.request("POST", "/v1/chat/completions", req_body, timeout=180.0)
            _assert_status(r1, 200)
            ch0 = r1.json()["choices"][0]
            assert ch0["finish_reason"] == "tool_calls", f"expected tool_calls, got {ch0!r}"
            msg = ch0["message"]
            tcs = msg.get("tool_calls") or []
            assert len(tcs) >= 1, f"no tool_calls returned: {msg!r}"
            tc = tcs[0]
            assert isinstance(tc.get("id"), str) and tc["id"].startswith("call_")
            assert tc["function"]["name"] == "get_weather", f"wrong tool name: {tc!r}"
            args = json.loads(tc["function"]["arguments"])
            assert isinstance(args.get("city"), str) and "paris" in args["city"].lower(), f"bad city: {args!r}"
            assert type(args.get("days")) is int and args["days"] == 3, (
                f"days must be integer 3, got {args.get('days')!r}"
            )

            # Same request streamed: folded tool call must match.
            stream_body = dict(req_body, stream=True, stream_options={"include_usage": True})
            sse = client.stream_sse("/v1/chat/completions", stream_body, timeout=180.0)
            assert sse.status == 200 and sse.saw_done
            folded = fold_chat_stream(sse.events)
            assert folded["finish_reason"] == "tool_calls", f"stream finish_reason={folded['finish_reason']!r}"
            assert len(folded["tool_calls"]) >= 1
            stc = folded["tool_calls"][0]
            assert stc["function"]["name"] == "get_weather"
            assert json.loads(stc["function"]["arguments"]) == args
            assert folded["usage_chunk_index"] == len(sse.events) - 1
            assert_usage_shape(folded["usage"])

            # Turn 2: feed string arguments and tool result back through the template.
            r2 = client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is the weather in Paris for 3 days? Use the get_weather tool.",
                        },
                        {
                            "role": "assistant",
                            "content": msg.get("content"),
                            "reasoning_content": msg.get("reasoning_content"),
                            "tool_calls": tcs,
                        },
                        {"role": "tool", "tool_call_id": tc["id"], "content": "Sunny, 21C"},
                    ],
                    "tools": [WEATHER_TOOL],
                    "temperature": 0,
                    "reasoning_effort": "low",
                    "max_tokens": 512,
                },
                timeout=180.0,
            )
            _assert_status(r2, 200)
            ch2 = r2.json()["choices"][0]
            assert ch2["finish_reason"] == "stop", f"turn 2 finish_reason={ch2['finish_reason']!r}"
            txt = (ch2["message"].get("content") or "").lower()
            assert "sunny" in txt or "21" in txt, f"turn 2 answer missing Sunny/21: {txt!r}"

        runner.check(f"{pfx}tool_round_trip_and_stream", check_tool_round_trip_and_stream)

        def check_tool_choices() -> None:
            # 1. tool_choice: "none" suppresses tool calls.
            r_none = client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "What is 19 × 23? Do not call tools."}],
                    "tools": [WEATHER_TOOL],
                    "tool_choice": "none",
                    "temperature": 0,
                    "reasoning_effort": "none",
                    "max_tokens": 256,
                },
                timeout=180.0,
            )
            _assert_status(r_none, 200)
            ch_none = r_none.json()["choices"][0]
            assert not ch_none["message"].get("tool_calls"), f"tool_choice=none emitted calls: {ch_none!r}"
            assert ch_none["finish_reason"] == "stop", (
                f"tool_choice=none expected finish_reason=stop, got {ch_none['finish_reason']!r}"
            )

            # 2. tool_choice: named forces that tool after the first message closes.
            r_named = client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Check Paris weather for 2 days."}],
                    "tools": [WEATHER_TOOL, TIME_TOOL],
                    "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                    "temperature": 0,
                    "reasoning_effort": "low",
                    "max_tokens": 512,
                },
                timeout=180.0,
            )
            _assert_status(r_named, 200)
            ch_named = r_named.json()["choices"][0]
            assert ch_named["finish_reason"] == "tool_calls", f"named tool_choice failed: {ch_named!r}"
            named_tcs = ch_named["message"].get("tool_calls") or []
            assert len(named_tcs) >= 1 and named_tcs[0]["function"]["name"] == "get_weather", (
                f"named tool_choice wrong call: {named_tcs!r}"
            )
            assert isinstance(json.loads(named_tcs[0]["function"]["arguments"]), dict), (
                f"named tool_choice args not JSON object: {named_tcs[0]!r}"
            )

            # 3. tool_choice: "required" with several tools (T17a -> T19 conformance note).
            r_req = client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [
                        {"role": "user", "content": "What is the current local time in Tokyo? Call a tool."}
                    ],
                    "tools": [WEATHER_TOOL, TIME_TOOL],
                    "tool_choice": "required",
                    "temperature": 0,
                    "reasoning_effort": "low",
                    "max_tokens": 512,
                },
                timeout=180.0,
            )
            _assert_status(r_req, 200)
            ch_req = r_req.json()["choices"][0]
            assert ch_req["finish_reason"] == "tool_calls", f"required tool_choice failed: {ch_req!r}"
            req_tcs = ch_req["message"].get("tool_calls") or []
            assert len(req_tcs) >= 1 and req_tcs[0]["function"]["name"] in ("get_weather", "get_time"), (
                f"required tool_choice unexpected call: {req_tcs!r}"
            )
            assert isinstance(json.loads(req_tcs[0]["function"]["arguments"]), dict), (
                f"required tool_choice args not JSON object: {req_tcs[0]!r}"
            )

            # 4. Tool validation 400s.
            assert_error_shape(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": [WEATHER_TOOL],
                        "tool_choice": {"type": "function", "function": {"name": "undeclared_fn"}},
                    },
                ),
                400,
                expected_type="invalid_request_error",
                expected_codes="invalid_value",
            )
            assert_error_shape(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": [WEATHER_TOOL, WEATHER_TOOL],
                    },
                ),
                400,
                expected_type="invalid_request_error",
                expected_codes="invalid_value",
            )

        runner.check(f"{pfx}tool_choices", check_tool_choices)
    else:
        def check_toy_tools_validation() -> None:
            r_none = client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [WEATHER_TOOL],
                    "tool_choice": "none",
                    "temperature": 0,
                    "reasoning_effort": "none",
                    "max_tokens": 8,
                },
                timeout=60.0,
            )
            _assert_status(r_none, 200)
            assert not r_none.json()["choices"][0]["message"].get("tool_calls")
            assert_error_shape(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": [WEATHER_TOOL],
                        "tool_choice": {"type": "function", "function": {"name": "undeclared_fn"}},
                    },
                ),
                400,
                expected_type="invalid_request_error",
                expected_codes="invalid_value",
            )
            assert_error_shape(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": [WEATHER_TOOL, WEATHER_TOOL],
                    },
                ),
                400,
                expected_type="invalid_request_error",
                expected_codes="invalid_value",
            )

        runner.check(f"{pfx}tools_validation", check_toy_tools_validation)

    def check_vision_canary_and_refusals() -> None:
        if toy:
            img_url = to_data_url(make_solid_png(40, 40, (64, 128, 192)))
            v_prompt = "Describe."
            v_max = 12
        else:
            digits_path = img_root / "img-digits.png"
            assert digits_path.is_file(), f"missing vision canary fixture: {digits_path}"
            img_url = to_data_url(digits_path.read_bytes(), "image/png")
            v_prompt = "What number is shown in this image? Reply with the number only."
            v_max = 64

        body = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": v_prompt},
                    ],
                }
            ],
            "temperature": 0,
            "reasoning_effort": "none",
            "max_tokens": v_max,
        }
        r = client.request("POST", "/v1/chat/completions", body, timeout=180.0)
        _assert_status(r, 200)
        doc = r.json()
        assert_usage_shape(doc.get("usage"))
        plain_c = doc["choices"][0]["message"].get("content") or ""
        plain_r = doc["choices"][0]["message"].get("reasoning_content") or ""
        if not toy:
            assert "437" in plain_c, f"vision canary content missing 437: {doc['choices'][0]!r}"

        sse = client.stream_sse(
            "/v1/chat/completions",
            dict(body, stream=True, stream_options={"include_usage": True}),
            timeout=180.0,
        )
        assert sse.status == 200 and sse.saw_done
        folded = fold_chat_stream(sse.events)
        assert folded["content"] == plain_c, "vision stream != plain content"
        assert folded["reasoning_content"] == plain_r, "vision stream != plain reasoning"
        assert_usage_shape(folded["usage"])

        # EI-D13 refusals (400 invalid_value by param name).
        oversized_url = to_data_url(make_oversized_png_header(4097, 1))
        for bad_url in (
            "https://example.com/a.png",
            "data:image/gif;base64,R0lGODlh",
            oversized_url,
        ):
            assert_error_shape(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [
                            {
                                "role": "user",
                                "content": [{"type": "image_url", "image_url": {"url": bad_url}}],
                            }
                        ],
                    },
                ),
                400,
                expected_type="invalid_request_error",
                expected_codes="invalid_value",
                expected_param="messages[0].content[0].image_url.url",
            )

    runner.check(f"{pfx}vision_canary_and_refusals", check_vision_canary_and_refusals)

    def check_image_prefix_isolation() -> None:
        # EI-D15: two distinct images of identical dimensions (80x80 -> 4 image tokens each).
        tag = secrets.token_hex(4)
        img_a = to_data_url(make_solid_png(80, 80, (20, 40, 200)))
        img_b = to_data_url(make_solid_png(80, 80, (230, 200, 20)))

        # Flush slot 0.
        _assert_status(
            client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"flush-img-{tag}"}],
                    "temperature": 0,
                    "reasoning_effort": "none",
                    "max_tokens": 1,
                },
                timeout=120.0,
            ),
            200,
        )

        # Turn 1 with Image A saves a checkpoint at the end of prompt 1 (length p1).
        user_a = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_a}},
                {"type": "text", "text": f"[{tag}] Name the colour."},
            ],
        }
        r1 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [user_a],
                "temperature": 0,
                "reasoning_effort": "none",
                "max_tokens": 4,
            },
            timeout=180.0,
        )
        _assert_status(r1, 200)
        p1 = r1.json()["usage"]["prompt_tokens"]
        assert p1 > 0

        # Turn 2 with identical Image A + follow-up turn reuses the checkpoint at p1.
        r2 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    user_a,
                    {"role": "assistant", "content": "Blue."},
                    {"role": "user", "content": "One word only."},
                ],
                "temperature": 0,
                "reasoning_effort": "none",
                "max_tokens": 4,
            },
            timeout=180.0,
        )
        _assert_status(r2, 200)
        u2 = r2.json()["usage"]
        cached_same = u2.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        assert cached_same == p1 and cached_same > 0, (
            f"same-image continuation did not reuse checkpoint: cached={cached_same}, want {p1}"
        )

        # Turn 3 with Image B (identical size & token ids, different pixels): must NOT reuse past the image.
        user_b = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_b}},
                {"type": "text", "text": f"[{tag}] Name the colour."},
            ],
        }
        r3 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    user_b,
                    {"role": "assistant", "content": "Blue."},
                    {"role": "user", "content": "One word only."},
                ],
                "temperature": 0,
                "reasoning_effort": "none",
                "max_tokens": 4,
            },
            timeout=180.0,
        )
        _assert_status(r3, 200)
        u3 = r3.json()["usage"]
        cached_diff = u3.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        assert cached_diff == 0, (
            f"EI-D15 violation: different image of same size reused {cached_diff} tokens"
        )

    runner.check(f"{pfx}image_prefix_isolation", check_image_prefix_isolation)

    def check_text_prefix_reuse_and_x1() -> None:
        tag = secrets.token_hex(4)
        shared = f"[pfix-{tag}] " + ("Harbour lights mark the edge of the dark. " * (4 if toy else 40))
        msgs_1 = [{"role": "user", "content": shared}]
        msgs_2 = msgs_1 + [
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "List three words from the first message."},
        ]

        def flush(label: str) -> None:
            _assert_status(
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": f"flush-{label}-{tag}"}],
                        "temperature": 0,
                        "reasoning_effort": "none",
                        "max_tokens": 1,
                    },
                    timeout=120.0,
                ),
                200,
            )

        # 1. Cold run of msgs_2.
        flush("a")
        r_cold = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": msgs_2,
                "temperature": 0,
                "reasoning_effort": "none",
                "max_tokens": 24,
            },
            timeout=180.0,
        )
        _assert_status(r_cold, 200)
        cold_doc = r_cold.json()
        assert cold_doc["usage"].get("prompt_tokens_details", {}).get("cached_tokens") == 0, (
            f"cold run unexpectedly had cached_tokens: {cold_doc['usage']!r}"
        )

        # 2. Flush, warm Turn 1, then run msgs_2 warm and verify cached_tokens == p1 and X1 identity.
        flush("b")
        r_warm1 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": msgs_1,
                "temperature": 0,
                "reasoning_effort": "none",
                "max_tokens": 1,
            },
            timeout=180.0,
        )
        _assert_status(r_warm1, 200)
        p1 = r_warm1.json()["usage"]["prompt_tokens"]
        assert p1 > 0

        r_warm2 = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": msgs_2,
                "temperature": 0,
                "reasoning_effort": "none",
                "max_tokens": 24,
            },
            timeout=180.0,
        )
        _assert_status(r_warm2, 200)
        warm_doc = r_warm2.json()
        cached = warm_doc["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        cached_n = (warm_doc["usage"].get("timings") or {}).get("cached_n", 0)
        assert cached == p1 and cached_n == p1 and cached > 0, (
            f"prefix reuse mismatch: cached_tokens={cached}, cached_n={cached_n}, want {p1}"
        )
        assert warm_doc["choices"][0]["message"] == cold_doc["choices"][0]["message"], (
            "X1 violation: warm prefix hit message != cold message"
        )
        assert warm_doc["choices"][0]["finish_reason"] == cold_doc["choices"][0]["finish_reason"], (
            "X1 violation: warm finish_reason != cold finish_reason"
        )
        assert warm_doc["usage"]["completion_tokens"] == cold_doc["usage"]["completion_tokens"], (
            "X1 violation: warm completion_tokens != cold completion_tokens"
        )

    runner.check(f"{pfx}text_prefix_reuse_and_x1", check_text_prefix_reuse_and_x1)

    def check_two_concurrent_requests() -> None:
        tag = secrets.token_hex(4)
        max_tok = 32 if toy else 96
        body_a = {
            "model": model_id,
            "messages": [{"role": "user", "content": f"[conc-a-{tag}] Count from 1 to 15 separated by commas."}],
            "temperature": 0,
            "reasoning_effort": "none",
            "max_tokens": max_tok,
        }
        body_b = {
            "model": model_id,
            "messages": [{"role": "user", "content": f"[conc-b-{tag}] List the days of the week in reverse order."}],
            "temperature": 0,
            "reasoning_effort": "none",
            "max_tokens": max_tok,
        }

        # Serial reference outputs.
        ra_ref = client.request("POST", "/v1/chat/completions", body_a, timeout=180.0)
        rb_ref = client.request("POST", "/v1/chat/completions", body_b, timeout=180.0)
        _assert_status(ra_ref, 200)
        _assert_status(rb_ref, 200)
        ref_a = ra_ref.json()["choices"][0]
        ref_b = rb_ref.json()["choices"][0]
        wait_for_idle(client, timeout=5.0)

        # Flush slots with unique prompts? Not needed: A and B have unique prompts and both run concurrently.
        barrier = threading.Barrier(2)
        stop_poll = threading.Event()
        max_running = [0.0]
        out: dict[str, Any] = {}
        errs: list[Exception] = []

        def poller() -> None:
            while not stop_poll.is_set():
                try:
                    _, m = scrape_metrics(client)
                    cur = m.values.get("vllm:num_requests_running", 0.0)
                    if cur > max_running[0]:
                        max_running[0] = cur
                except Exception:
                    pass
                stop_poll.wait(0.02)

        def worker(name: str, body: dict[str, Any]) -> None:
            try:
                barrier.wait(timeout=10.0)
                resp = client.request("POST", "/v1/chat/completions", body, timeout=240.0)
                out[name] = resp
            except Exception as exc:
                errs.append(exc)

        tp = threading.Thread(target=poller, daemon=True)
        ta = threading.Thread(target=worker, args=("a", body_a))
        tb = threading.Thread(target=worker, args=("b", body_b))
        tp.start()
        ta.start()
        tb.start()
        ta.join(timeout=260.0)
        tb.join(timeout=260.0)
        stop_poll.set()
        tp.join(timeout=5.0)

        assert not errs, f"concurrent request errors: {errs!r}"
        assert "a" in out and "b" in out, "concurrent worker did not finish"
        _assert_status(out["a"], 200)
        _assert_status(out["b"], 200)
        got_a = out["a"].json()["choices"][0]
        got_b = out["b"].json()["choices"][0]
        assert got_a["message"] == ref_a["message"] and got_a["finish_reason"] == ref_a["finish_reason"], (
            "concurrent slot A diverged from serial reference"
        )
        assert got_b["message"] == ref_b["message"] and got_b["finish_reason"] == ref_b["finish_reason"], (
            "concurrent slot B diverged from serial reference"
        )
        if slots >= 2 and not toy:
            assert max_running[0] >= 2.0, (
                f"expected 2 concurrent requests observed in vllm:num_requests_running, max was {max_running[0]}"
            )

    runner.check(f"{pfx}two_concurrent_requests", check_two_concurrent_requests)

    def check_cancel_stream_and_validation() -> None:
        # Validation errors.
        assert_error_shape(
            client.request("POST", "/v1/chat/completions", raw_body=b"{not json"),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_json",
        )
        assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": "definitely-not-this-model", "messages": [{"role": "user", "content": "hi"}]},
            ),
            404,
            expected_type="invalid_request_error",
            expected_codes="model_not_found",
        )
        assert_error_shape(
            client.request("POST", "/v1/chat/completions", {"model": model_id, "messages": []}),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
        )
        assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "temperature": 2.5},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
            expected_param="temperature",
        )
        assert_error_shape(
            client.request(
                "POST",
                "/v1/chat/completions",
                {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "top_p": 1.5},
            ),
            400,
            expected_type="invalid_request_error",
            expected_codes="invalid_value",
            expected_param="top_p",
        )
        assert_error_shape(
            client.post_oversized("/v1/chat/completions", BODY_LIMIT_BYTES + 64),
            413,
            expected_type="invalid_request_error",
            expected_codes="request_too_large",
        )

        # Mid-stream cancellation.
        wait_for_idle(client, timeout=5.0)
        _, before = scrape_metrics(client)
        cancelled_before = before.values["vllm:request_cancelled_total"]

        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Write a detailed 400-word essay about coastal lighthouses and maritime navigation.",
                    }
                ],
                "temperature": 0,
                "reasoning_effort": "none" if toy else "low",
                "max_tokens": 800 if toy else 512,
                "stream": True,
            },
            cancel_after_events=1 if toy else 2,
            timeout=120.0,
        )
        assert sse.status == 200 and len(sse.events) >= 1, "failed to start stream for cancel test"

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            _, after = scrape_metrics(client)
            if (
                after.values["vllm:request_cancelled_total"] > cancelled_before
                and after.values["vllm:num_requests_running"] == 0
            ):
                return
            time.sleep(0.05)
        _, final = scrape_metrics(client)
        raise AssertionError(
            f"cancellation not observed: cancelled {cancelled_before} -> "
            f"{final.values['vllm:request_cancelled_total']}, running={final.values['vllm:num_requests_running']}"
        )

    runner.check(f"{pfx}cancel_stream_and_validation", check_cancel_stream_and_validation)

    if full_ctx > 0:
        def check_full_context_prompt() -> None:
            if full_ctx <= 4096:
                para = "Harbour lights mark the edge of the dark.\n"
                cal_n = 3
            else:
                para = (
                    "Harbour lights mark the edge of the dark the way punctuation marks the edge of a sentence. "
                    "The keeper of a lighthouse does not fight the sea; he only insists that it be noticed.\n"
                )
                cal_n = 20

            def cal_tokens(copies: int) -> int:
                r = client.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [
                            {"role": "user", "content": (para * copies) + "Reply with the single word OK."}
                        ],
                        "temperature": 0,
                        "reasoning_effort": "none",
                        "max_tokens": 1,
                    },
                    timeout=180.0,
                )
                _assert_status(r, 200)
                return int(r.json()["usage"]["prompt_tokens"])

            p1 = cal_tokens(1)
            pn = cal_tokens(cal_n)
            per_copy = max(1.0, (pn - p1) / float(cal_n - 1))
            base = max(0.0, p1 - per_copy)
            margin = min(1024, max(32, full_ctx // 20))
            target = max(p1 + 1, full_ctx - margin)
            copies = max(1, int((target - base) / per_copy))
            long_text = (para * copies) + "Reply with the single word OK."

            stop_scraping = threading.Event()
            prefill_live_samples: list[float] = []
            scrape_latencies: list[float] = []
            memory_samples: list[float] = []
            scrape_errors: list[str] = []

            def scraper() -> None:
                while not stop_scraping.is_set():
                    try:
                        resp, m = scrape_metrics(client)
                        scrape_latencies.append(resp.elapsed)
                        prefill_live_samples.append(m.values.get("hivengine:prefill_tokens_live", 0.0))
                        memory_samples.append(m.values.get("hivengine:memory_mb", 0.0))
                    except Exception as exc:
                        scrape_errors.append(str(exc))
                    stop_scraping.wait(0.25 if full_ctx <= 4096 else 0.5)

            t = threading.Thread(target=scraper, daemon=True)
            t.start()
            try:
                sse = client.stream_sse(
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": long_text}],
                        "temperature": 0,
                        "reasoning_effort": "none",
                        "max_tokens": 16,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    timeout=600.0,
                )
            finally:
                stop_scraping.set()
                t.join(timeout=5.0)

            assert sse.status == 200 and sse.saw_done, f"full-context stream failed: status={sse.status}"
            assert not scrape_errors, f"/metrics scrape errors during full-context prefill: {scrape_errors[:3]!r}"
            assert scrape_latencies and max(scrape_latencies) < 1.0, (
                f"/metrics exceeded 1s during full-context prefill: max={max(scrape_latencies):.3f}s"
            )
            folded = fold_chat_stream(sse.events)
            assert_usage_shape(folded["usage"])
            pt = int(folded["usage"]["prompt_tokens"])
            min_pt = int(0.90 * full_ctx)
            assert min_pt <= pt <= full_ctx, f"full-context prompt_tokens={pt} outside [{min_pt}, {full_ctx}]"
            if not toy:
                assert any(v > 0 for v in prefill_live_samples), (
                    f"hivengine:prefill_tokens_live never became > 0 during full-context prefill"
                )
            if sse.elapsed >= 7.0:
                assert any("keepalive" in c for c in sse.comments), (
                    f"expected SSE keepalive during {sse.elapsed:.1f}s full-context prefill, got {sse.comments!r}"
                )
            peak_mb = max(memory_samples) if memory_samples else 0.0
            prefill_tps = pt / sse.elapsed if sse.elapsed > 0 else 0.0
            print(
                f"INFO {pfx}full_context: prompt_tokens={pt} ctx={full_ctx} elapsed={sse.elapsed:.1f}s "
                f"rate={prefill_tps:.1f}tok/s keepalives={len(sse.comments)} "
                f"metrics_max={max(scrape_latencies):.3f}s peak_memory_mb={peak_mb:.1f}",
                file=runner.out,
                flush=True,
            )

            # Overflow above full_ctx must return 400 context_length_exceeded.
            over_copies = copies + max(4, int(math.ceil((margin + 256) / per_copy)))
            r_over = client.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": (para * over_copies) + "OK."}],
                    "temperature": 0,
                    "reasoning_effort": "none",
                    "max_tokens": 1,
                },
                timeout=120.0,
            )
            assert_error_shape(
                r_over,
                400,
                expected_type="invalid_request_error",
                expected_codes="context_length_exceeded",
            )

        runner.check(f"{pfx}full_context_prompt", check_full_context_prompt)

    def check_metrics_deltas_and_idle() -> None:
        m = wait_for_idle(client, timeout=10.0)
        assert initial_metrics, "initial metrics were not captured"
        for counter in (
            "vllm:prompt_tokens_total",
            "vllm:generation_tokens_total",
            "vllm:request_success_total",
            "vllm:request_cancelled_total",
            "hivengine:generation_tokens_live",
            "hivengine:prefill_tokens_total",
            "hivengine:request_rejected_total",
        ):
            before = initial_metrics.get(counter, 0.0)
            after = m.values.get(counter, 0.0)
            assert after > before, f"counter {counter} did not increase: {before} -> {after}"
        assert m.values["hivengine:generation_tokens_live"] >= m.values["vllm:generation_tokens_total"], (
            "generation_tokens_live < generation_tokens_total"
        )
        assert m.values["vllm:num_requests_running"] == 0, "slots still busy after idle wait"
        assert m.values["vllm:num_requests_waiting"] == 0, "queue still non-empty after idle wait"
        assert m.values["vllm:kv_cache_usage_perc"] == 0.0, (
            f"idle kv_cache_usage_perc must be 0.0 (prefix checkpoints are not live), got {m.values['vllm:kv_cache_usage_perc']}"
        )

    runner.check(f"{pfx}metrics_deltas_and_idle", check_metrics_deltas_and_idle)


def _assert_status(resp: HttpResponse, expected: int) -> None:
    assert resp.status == expected, (
        f"expected HTTP {expected}, got {resp.status}: {resp.text()[:200]!r}"
    )


def _assert_json_eq(resp: HttpResponse, expected_status: int, expected_obj: Any) -> None:
    _assert_status(resp, expected_status)
    got = resp.json()
    assert got == expected_obj, f"expected {expected_obj!r}, got {got!r}"


def run_conformance(
    url: str,
    key: Optional[str],
    profile: str,
    *,
    model: Optional[str] = None,
    out: Any = None,
    image_dir: Optional[Path] = None,
    full_ctx: int = 0,
    slots: int = 2,
) -> int:
    client = Client(url, key)
    runner = Runner(key, out=out)
    model_id = discover_model(client, model)

    if profile == "script":
        run_script_profile(client, runner, model_id)
    elif profile == "toy":
        run_toy_profile(client, runner, model_id)
    elif profile == "real":
        run_real_profile(client, runner, model_id)
    elif profile == "inkling":
        run_inkling_profile(
            client, runner, model_id, toy=False, image_dir=image_dir, full_ctx=full_ctx, slots=slots
        )
    elif profile == "inkling-toy":
        run_inkling_profile(
            client, runner, model_id, toy=True, image_dir=image_dir, full_ctx=full_ctx, slots=slots
        )
    else:
        raise ValueError(f"unknown profile: {profile!r}")

    return runner.summary()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="hivengine E4/EI HTTP conformance suite")
    parser.add_argument("--url", required=True, help="Base URL, e.g. http://127.0.0.1:18650")
    parser.add_argument("--key-file", default=None, help="Path to file containing API key")
    parser.add_argument(
        "--profile",
        required=True,
        choices=("script", "toy", "real", "inkling", "inkling-toy"),
        help="Conformance test profile",
    )
    parser.add_argument("--model", default=None, help="Expected served model id (auto-detected if omitted)")
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Directory holding vision canary PNGs (default: fixtures/prompts/ei-v1)",
    )
    parser.add_argument(
        "--full-ctx",
        type=int,
        default=0,
        help="Run a full-context prompt check targeting this ctx-size (e.g. 262144 in W3; 0 skips)",
    )
    parser.add_argument(
        "--slots",
        type=int,
        default=2,
        help="Configured --max-concurrent slots for the concurrency check (default: 2)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    key: Optional[str] = None
    if args.key_file is not None:
        with open(args.key_file, "r", encoding="utf-8") as fh:
            key = fh.read().strip()
        if not key:
            print("error: key file is empty", file=sys.stderr)
            return 2
    image_dir = Path(args.image_dir) if args.image_dir is not None else None
    return run_conformance(
        args.url,
        key,
        args.profile,
        model=args.model,
        image_dir=image_dir,
        full_ctx=args.full_ctx,
        slots=args.slots,
    )


if __name__ == "__main__":
    raise SystemExit(main())
