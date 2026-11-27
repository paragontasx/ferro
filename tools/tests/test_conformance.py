#!/usr/bin/env python3
"""In-process tests for tools/e4_conformance.py (hivengine serving v1).

Spins up a stdlib ThreadingHTTPServer fake in-process to prove:
  1. e4_conformance.py runs cleanly via `python3 -I` on script (>= 60 checks), toy, and real profiles.
  2. The API key is never printed or leaked to stdout/stderr, even on failures.
  3. Every check category catches broken responses and exits non-zero.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import io
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent.parent
CONFORMANCE_SCRIPT = TOOLS_DIR / "e4_conformance.py"

sys.path.insert(0, str(TOOLS_DIR))
import e4_conformance  # noqa: E402


TEST_KEY = "super-secret-hivengine-key-DO-NOT-PRINT-99182736"
MODEL_ID = "script-inkling2-test"


@dataclass
class Faults:
    skip_auth: bool = False
    echo_key_in_error: bool = False
    bad_health: bool = False
    bad_models_state: bool = False
    metrics_leak_e5: bool = False
    metrics_add_label: bool = False
    stream_omit_done: bool = False
    stream_mismatch_plain: bool = False
    stream_omit_usage: bool = False
    bad_effort_header: bool = False
    reject_thinking_off: bool = False
    missing_ignored_header: bool = False
    accept_bad_temp: bool = False
    bad_error_shape: bool = False
    bad_tool_json: bool = False
    boom_sends_done: bool = False
    ignore_cancel: bool = False
    no_queue_backpressure: bool = False
    real_no_keepalive: bool = False
    real_string_days: bool = False


class FakeState:
    def __init__(self, key: str, model_id: str, faults: Optional[Faults] = None) -> None:
        self.key = key
        self.model_id = model_id
        self.faults = faults or Faults()
        self.lock = threading.Lock()
        self.counters: dict[str, float] = {
            "vllm:prompt_tokens_total": 0.0,
            "vllm:generation_tokens_total": 0.0,
            "vllm:request_success_total": 0.0,
            "vllm:request_cancelled_total": 0.0,
            "vllm:num_requests_running": 0.0,
            "vllm:num_requests_waiting": 0.0,
            "vllm:kv_cache_usage_perc": 0.0,
            "hivengine:generation_tokens_live": 0.0,
            "hivengine:prefill_tokens_total": 0.0,
            "hivengine:prefill_tokens_live": 0.0,
            "hivengine:requests_prefilling": 0.0,
            "hivengine:request_failed_total": 0.0,
            "hivengine:request_rejected_total": 0.0,
            "hivengine:memory_mb": 42.5,
        }
        self.slow_active = 0
        self.max_slots = 1
        self.queue_depth = 2
        self.req_seq = 0

    def next_id(self, prefix: str) -> str:
        with self.lock:
            self.req_seq += 1
            return f"{prefix}-{self.req_seq:06d}"

    def render_metrics(self) -> str:
        with self.lock:
            snap = dict(self.counters)
        lines: list[str] = []
        for name, mtype in e4_conformance.E4_METRICS.items():
            lines.append(f"# HELP {name} Fake metric {name}.")
            lines.append(f"# TYPE {name} {mtype}")
            val = snap[name]
            label = '{model="bad"}' if (self.faults.metrics_add_label and name == "hivengine:memory_mb") else ""
            if mtype == "counter" or val == int(val):
                lines.append(f"{name}{label} {int(val)}")
            else:
                lines.append(f"{name}{label} {val:.4f}")
        if self.faults.metrics_leak_e5:
            lines.append("# HELP vllm:prefix_cache_queries_total Leaked E5 metric.")
            lines.append("# TYPE vllm:prefix_cache_queries_total counter")
            lines.append("vllm:prefix_cache_queries_total 0")
        return "\n".join(lines) + "\n"


def make_handler(state: FakeState) -> type[http.server.BaseHTTPRequestHandler]:
    class FakeHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence stdlib request logging during tests.
            return

        def _send_json(
            self,
            status: int,
            obj: Any,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

        def _send_error_json(
            self,
            status: int,
            err_type: str,
            code: str,
            message: str,
            *,
            param: Optional[str] = None,
            retry_after: Optional[int] = None,
            allow: Optional[str] = None,
            count_rejected: bool = False,
        ) -> None:
            if count_rejected:
                with state.lock:
                    state.counters["hivengine:request_rejected_total"] += 1
            if state.faults.echo_key_in_error:
                message = f"{message} leaked={state.key}"
            extra: dict[str, str] = {}
            if retry_after is not None:
                extra["Retry-After"] = str(retry_after)
            if allow is not None:
                extra["Allow"] = allow
            if state.faults.bad_error_shape:
                self._send_json(status, {"msg": message}, extra)
                return
            err: dict[str, Any] = {"message": message, "type": err_type, "code": code}
            if param is not None:
                err["param"] = param
            self._send_json(status, {"error": err}, extra)

        def _check_auth(self) -> bool:
            if state.faults.skip_auth:
                return True
            hdr = self.headers.get("Authorization", "")
            parts = hdr.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1] == state.key:
                return True
            self._send_error_json(
                401,
                "invalid_request_error",
                "invalid_api_key",
                "missing or invalid API key",
            )
            return False

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path in ("/v1/models", "/health", "/metrics", "/v1/chat/completions", "/v1/completions"):
                self._send_error_json(
                    405,
                    "invalid_request_error",
                    "method_not_allowed",
                    "method DELETE not allowed",
                    allow="GET, POST",
                )
            else:
                self._send_error_json(404, "invalid_request_error", "not_found", "unknown route")

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path == "/health":
                if state.faults.bad_health:
                    self._send_json(503, {"status": "loading"})
                else:
                    self._send_json(200, {"status": "ok"})
                return
            if self.path == "/v1/models":
                st = "loading" if state.faults.bad_models_state else "ready"
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.model_id,
                                "object": "model",
                                "owned_by": "hivengine",
                                "state": st,
                            }
                        ],
                    },
                )
                return
            if self.path.startswith("/v1/models/"):
                wanted = self.path[len("/v1/models/") :]
                if wanted == state.model_id:
                    self._send_json(
                        200,
                        {
                            "id": state.model_id,
                            "object": "model",
                            "owned_by": "hivengine",
                            "state": "ready",
                        },
                    )
                else:
                    self._send_error_json(
                        404,
                        "invalid_request_error",
                        "model_not_found",
                        f"model {wanted} not found",
                        param="model",
                    )
                return
            if self.path == "/metrics":
                body = state.render_metrics().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True
                return
            self._send_error_json(404, "invalid_request_error", "not_found", f"unknown route {self.path}")

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_error_json(404, "invalid_request_error", "not_found", f"unknown route {self.path}")
                return

            length = int(self.headers.get("Content-Length", "0"))
            if length > e4_conformance.BODY_LIMIT_BYTES:
                self._send_error_json(
                    413,
                    "invalid_request_error",
                    "request_too_large",
                    "request body exceeds 64 MiB limit",
                    count_rejected=True,
                )
                self.close_connection = True
                return

            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_error_json(
                    400, "invalid_request_error", "invalid_json", str(exc), count_rejected=True
                )
                return

            if not isinstance(body, dict):
                self._send_error_json(
                    400, "invalid_request_error", "invalid_json", "body must be object", count_rejected=True
                )
                return

            model = body.get("model")
            if model is not None and model != state.model_id:
                self._send_error_json(
                    404,
                    "invalid_request_error",
                    "model_not_found",
                    f"model {model} not found",
                    param="model",
                    count_rejected=True,
                )
                return

            if self.path == "/v1/chat/completions":
                self._handle_chat(body)
            else:
                self._handle_completions(body)

        def _validate_common(self, body: dict[str, Any], known: set[str]) -> Optional[tuple[dict[str, str], Optional[int]]]:
            silent = {"user", "store", "metadata", "service_tier", "safety_identifier", "prompt_cache_key", "modalities"}
            ignored: list[str] = []
            for k in body:
                if k not in known and k not in silent:
                    ignored.append(k)

            if not state.faults.accept_bad_temp:
                temp = body.get("temperature")
                if temp is not None and (not isinstance(temp, (int, float)) or temp < 0 or temp > 2):
                    self._send_error_json(400, "invalid_request_error", "invalid_value", "temperature 0..2", param="temperature", count_rejected=True)
                    return None
            top_p = body.get("top_p")
            if top_p is not None and (not isinstance(top_p, (int, float)) or top_p < 0 or top_p > 1):
                self._send_error_json(400, "invalid_request_error", "invalid_value", "top_p 0..1", param="top_p", count_rejected=True)
                return None
            top_k = body.get("top_k")
            if top_k is not None and (not isinstance(top_k, int) or top_k < 0 or top_k > 1000):
                self._send_error_json(400, "invalid_request_error", "invalid_value", "top_k 0..1000", param="top_k", count_rejected=True)
                return None
            min_p = body.get("min_p")
            if min_p is not None and (not isinstance(min_p, (int, float)) or min_p < 0 or min_p > 1):
                self._send_error_json(400, "invalid_request_error", "invalid_value", "min_p 0..1", param="min_p", count_rejected=True)
                return None
            for pen in ("presence_penalty", "frequency_penalty"):
                val = body.get(pen)
                if val is not None and (not isinstance(val, (int, float)) or val < -2 or val > 2):
                    self._send_error_json(400, "invalid_request_error", "invalid_value", f"{pen} -2..2", param=pen, count_rejected=True)
                    return None
            rep = body.get("repetition_penalty")
            if rep is not None and (not isinstance(rep, (int, float)) or rep < 0 or rep > 10):
                self._send_error_json(400, "invalid_request_error", "invalid_value", "repetition_penalty 0..10", param="repetition_penalty", count_rejected=True)
                return None

            n = body.get("n")
            if n is not None and n != 1:
                self._send_error_json(400, "invalid_request_error", "unsupported_parameter", "n must be 1", param="n", count_rejected=True)
                return None
            if body.get("logprobs") not in (None, False, 0):
                self._send_error_json(400, "invalid_request_error", "unsupported_parameter", "logprobs unsupported", param="logprobs", count_rejected=True)
                return None
            if body.get("echo") is True:
                self._send_error_json(400, "invalid_request_error", "unsupported_parameter", "echo unsupported", param="echo", count_rejected=True)
                return None

            stop = body.get("stop")
            if isinstance(stop, list) and len(stop) > 16:
                self._send_error_json(400, "invalid_request_error", "invalid_value", "max 16 stops", param="stop", count_rejected=True)
                return None

            lb = body.get("logit_bias")
            if isinstance(lb, dict):
                for _, v in lb.items():
                    if not isinstance(v, (int, float)) or v < -100 or v > 100:
                        self._send_error_json(400, "invalid_request_error", "invalid_value", "bias -100..100", param="logit_bias", count_rejected=True)
                        return None

            # max_tokens / max_completion_tokens
            eff_max: Optional[int] = None
            for field_name in ("max_completion_tokens", "max_tokens"):
                if field_name in body and body[field_name] is not None:
                    v = body[field_name]
                    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                        self._send_error_json(400, "invalid_request_error", "invalid_value", "max_tokens >= 0", param=field_name, count_rejected=True)
                        return None
                    if v > 0 and eff_max is None:
                        eff_max = v

            extra_headers: dict[str, str] = {}
            ctx_size = 32_768
            if eff_max is not None and eff_max > ctx_size - 16:
                granted = ctx_size - 16
                extra_headers["x-hivengine-max-tokens"] = f"{eff_max} -> {granted}"
                eff_max = granted

            rf = body.get("response_format")
            if isinstance(rf, dict):
                rtype = rf.get("type")
                if rtype == "json_object":
                    ignored.append("response_format")
                elif rtype == "json_schema":
                    if rf.get("json_schema", {}).get("strict") is True:
                        self._send_error_json(
                            400, "invalid_request_error", "unsupported_parameter", "strict json_schema unsupported", param="response_format", count_rejected=True
                        )
                        return None
                    ignored.append("response_format")
                elif rtype != "text":
                    self._send_error_json(400, "invalid_request_error", "invalid_value", "bad response_format", param="response_format", count_rejected=True)
                    return None

            ctk = body.get("chat_template_kwargs")
            if isinstance(ctk, dict):
                for k in ctk:
                    if k not in ("reasoning_effort", "enable_thinking", "clear_thinking"):
                        ignored.append(f"chat_template_kwargs.{k}")

            if ignored and not state.faults.missing_ignored_header:
                extra_headers["x-hivengine-ignored"] = ", ".join(ignored)

            return extra_headers, eff_max

        def _resolve_effort(self, body: dict[str, Any]) -> Optional[str]:
            ctk = body.get("chat_template_kwargs")
            ctk_dict = ctk if isinstance(ctk, dict) else {}
            enable = body.get("enable_thinking")
            if enable is None:
                enable = ctk_dict.get("enable_thinking")
            word = body.get("reasoning_effort")
            if word is None:
                word = ctk_dict.get("reasoning_effort")

            if enable is False or word in ("off", "none"):
                if state.faults.reject_thinking_off:
                    self._send_error_json(400, "invalid_request_error", "invalid_value", "thinking off not supported", count_rejected=True)
                    return None
                return "low (asked off)"
            if word is None:
                return "high"
            if word == "low":
                return "low"
            if word == "high":
                return "high"
            if word == "max":
                return "max"
            if word == "medium":
                return "high (asked medium)"
            if word == "xhigh":
                return "max (asked xhigh)"
            if word == "minimal":
                return "low (asked minimal)"
            self._send_error_json(400, "invalid_request_error", "invalid_value", "bad reasoning_effort", param="reasoning_effort", count_rejected=True)
            return None

        def _handle_chat(self, body: dict[str, Any]) -> None:
            known = {
                "model", "messages", "tools", "tool_choice", "parallel_tool_calls",
                "stream", "stream_options", "max_tokens", "max_completion_tokens",
                "temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                "repeat_penalty", "presence_penalty", "frequency_penalty", "seed",
                "stop", "logit_bias", "reasoning_effort", "enable_thinking",
                "chat_template_kwargs", "response_format", "n", "logprobs",
                "top_logprobs", "functions", "function_call",
            }
            if "functions" in body or "function_call" in body:
                self._send_error_json(400, "invalid_request_error", "unsupported_parameter", "legacy functions unsupported", count_rejected=True)
                return

            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                self._send_error_json(400, "invalid_request_error", "invalid_value", "messages must be non-empty", param="messages", count_rejected=True)
                return
            valid_roles = {"system", "developer", "user", "assistant", "tool", "function"}
            all_text_parts: list[str] = []
            has_tool_result = False
            for idx, m in enumerate(msgs):
                role = m.get("role")
                if role not in valid_roles:
                    self._send_error_json(400, "invalid_request_error", "invalid_value", f"bad role {role}", param="messages", count_rejected=True)
                    return
                if role in ("tool", "function"):
                    has_tool_result = True
                content = m.get("content")
                if isinstance(content, str):
                    all_text_parts.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") in ("image_url", "input_audio", "video_url", "file"):
                            self._send_error_json(400, "invalid_request_error", "unsupported_content", f"message {idx} unsupported part", param="messages", count_rejected=True)
                            return
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            all_text_parts.append(part["text"])

            tools = body.get("tools") or []
            declared_names: set[str] = set()
            for t in tools:
                name = t.get("function", {}).get("name", "")
                if name in declared_names:
                    self._send_error_json(400, "invalid_request_error", "invalid_value", f"duplicate tool {name}", param="tools", count_rejected=True)
                    return
                declared_names.add(name)
            tc_opt = body.get("tool_choice")
            if isinstance(tc_opt, dict):
                want_name = tc_opt.get("function", {}).get("name")
                if want_name not in declared_names:
                    self._send_error_json(400, "invalid_request_error", "invalid_value", f"undeclared tool {want_name}", param="tool_choice", count_rejected=True)
                    return

            common = self._validate_common(body, known)
            if common is None:
                return
            extra_headers, eff_max = common

            effort_hdr = self._resolve_effort(body)
            if effort_hdr is None:
                return
            if state.faults.bad_effort_header:
                effort_hdr = "wrong-effort"
            extra_headers["x-hivengine-effort"] = effort_hdr

            joined = "\n".join(all_text_parts)
            stream = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False)) if stream else False
            stop_list = body.get("stop")
            if isinstance(stop_list, str):
                stop_list = [stop_list]

            # Engine error trigger: @@boom@@
            if "@@boom@@" in joined:
                with state.lock:
                    state.counters["hivengine:request_failed_total"] += 1
                if not stream:
                    self._send_error_json(500, "server_error", "engine_error", "scripted boom at token 5")
                    return
                self._begin_sse(extra_headers)
                cid = state.next_id("chatcmpl")
                self._sse_event(self._chat_chunk(cid, {"role": "assistant", "content": ""}))
                self._sse_event({"error": {"message": "scripted boom", "type": "server_error", "code": "engine_error"}})
                if state.faults.boom_sends_done:
                    self._sse_done()
                return

            # Slow trigger: @@slow@@ (supports cancellation + queue backpressure)
            if "@@slow@@" in joined:
                rejected_full = False
                with state.lock:
                    if not state.faults.no_queue_backpressure and state.slow_active >= (state.max_slots + state.queue_depth):
                        rejected_full = True
                    else:
                        state.slow_active += 1
                        state.counters["vllm:num_requests_running"] = min(state.max_slots, state.slow_active)
                        state.counters["vllm:num_requests_waiting"] = max(0, state.slow_active - state.max_slots)
                if rejected_full:
                    self._send_error_json(
                        429, "rate_limit_error", "queue_full", "queue is full", retry_after=1, count_rejected=True
                    )
                    return
                try:
                    if stream:
                        self._begin_sse(extra_headers)
                        cid = state.next_id("chatcmpl")
                        try:
                            self._sse_event(self._chat_chunk(cid, {"role": "assistant", "content": ""}))
                            for ch in "Slow thought.":
                                time.sleep(0.05)
                                self._sse_event(self._chat_chunk(cid, {"reasoning_content": ch}))
                            self._sse_event(self._chat_chunk(cid, {"content": "Slow answer."}))
                            self._sse_event(self._chat_chunk(cid, {}, finish_reason="stop"))
                            self._sse_done()
                            self._record_success(12, 16)
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            if not state.faults.ignore_cancel:
                                with state.lock:
                                    state.counters["vllm:request_cancelled_total"] += 1
                    else:
                        time.sleep(0.35)
                        self._record_success(12, 16)
                        self._send_json(
                            200,
                            self._chat_plain_doc("Slow thought.", "Slow answer.", None, "stop", 12, 16),
                            extra_headers,
                        )
                finally:
                    with state.lock:
                        state.slow_active = max(0, state.slow_active - 1)
                        state.counters["vllm:num_requests_running"] = min(state.max_slots, state.slow_active)
                        state.counters["vllm:num_requests_waiting"] = max(0, state.slow_active - state.max_slots)
                return

            # Long prompt (real profile): simulate prefill_tokens_live + SSE keepalive
            if len(joined) > 50_000 and stream:
                self._begin_sse(extra_headers)
                cid = state.next_id("chatcmpl")
                with state.lock:
                    state.counters["hivengine:requests_prefilling"] = 1
                    state.counters["vllm:num_requests_running"] = 1
                    state.counters["hivengine:prefill_tokens_live"] = 4096
                try:
                    if not state.faults.real_no_keepalive:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                    time.sleep(0.35)
                    with state.lock:
                        state.counters["hivengine:prefill_tokens_live"] = 12288
                    time.sleep(0.25)
                finally:
                    with state.lock:
                        state.counters["hivengine:requests_prefilling"] = 0
                        state.counters["hivengine:prefill_tokens_live"] = 0
                        state.counters["vllm:num_requests_running"] = 0
                usage = self._usage(25000, 8, 4)
                self._record_success(25000, 8)
                self._sse_event(self._chat_chunk(cid, {"role": "assistant", "content": ""}))
                self._sse_event(self._chat_chunk(cid, {"reasoning_content": "Done."}))
                self._sse_event(self._chat_chunk(cid, {"content": "OK"}))
                self._sse_event(self._chat_chunk(cid, {}, finish_reason="stop"))
                if include_usage and not state.faults.stream_omit_usage:
                    self._sse_event(self._chat_usage_chunk(cid, usage))
                if not state.faults.stream_omit_done:
                    self._sse_done()
                return

            # Tool call triggers (@@weather@@ for script, "weather in Paris for 3 days" for real)
            wants_real_weather = "weather in Paris for 3 days" in joined and not has_tool_result
            wants_script_weather = "@@weather@@" in joined
            if (wants_script_weather or wants_real_weather) and tools and tc_opt != "none":
                call_id = "call_abcdefghijklmnopqrstuvwx"
                if wants_real_weather:
                    args_obj: dict[str, Any] = {
                        "city": "Paris",
                        "days": "3" if state.faults.real_string_days else 3,
                    }
                    args_frags = ['{"city":"Paris"', ',"days":"3"' if state.faults.real_string_days else ',"days":3', "}"]
                else:
                    args_obj = {"city": "Paris"}
                    args_frags = ['{"city":"Paris"', "}"]
                args_str = "{bad_json" if state.faults.bad_tool_json else json.dumps(args_obj, separators=(",", ":"))
                tcs = [{"id": call_id, "type": "function", "function": {"name": "get_weather", "arguments": args_str}}]
                self._record_success(20, 14)
                if not stream:
                    self._send_json(
                        200,
                        self._chat_plain_doc("Need it.", None, tcs, "tool_calls", 20, 14),
                        extra_headers,
                    )
                else:
                    self._begin_sse(extra_headers)
                    cid = state.next_id("chatcmpl")
                    self._sse_event(self._chat_chunk(cid, {"role": "assistant", "content": ""}))
                    self._sse_event(self._chat_chunk(cid, {"reasoning_content": "Need it."}))
                    self._sse_event(
                        self._chat_chunk(
                            cid,
                            {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": ""},
                                    }
                                ]
                            },
                        )
                    )
                    frags = ["{bad_json"] if state.faults.bad_tool_json else args_frags
                    for frag in frags:
                        self._sse_event(
                            self._chat_chunk(
                                cid,
                                {"tool_calls": [{"index": 0, "function": {"arguments": frag}}]},
                            )
                        )
                    self._sse_event(self._chat_chunk(cid, {}, finish_reason="tool_calls"))
                    if include_usage and not state.faults.stream_omit_usage:
                        self._sse_event(self._chat_usage_chunk(cid, self._usage(20, 14, 5)))
                    if not state.faults.stream_omit_done:
                        self._sse_done()
                return

            # Default chat answer (or follow-up after tool result)
            reasoning = "Fine."
            if has_tool_result and "Sunny, 21C" in joined:
                content = "It is Sunny and 21C in Paris."
            else:
                content = "437"
            finish = "stop"
            if eff_max is not None and eff_max <= 3:
                finish = "length"
            if stop_list:
                for s in stop_list:
                    idx = content.find(s)
                    if idx != -1:
                        content = content[:idx]
                        finish = "stop"
                        break

            self._record_success(16, 10)
            if not stream:
                self._send_json(
                    200,
                    self._chat_plain_doc(reasoning, content, None, finish, 16, 10),
                    extra_headers,
                )
            else:
                stream_content = content + "X" if state.faults.stream_mismatch_plain else content
                self._begin_sse(extra_headers)
                cid = state.next_id("chatcmpl")
                self._sse_event(self._chat_chunk(cid, {"role": "assistant", "content": ""}))
                self._sse_event(self._chat_chunk(cid, {"reasoning_content": reasoning}))
                self._sse_event(self._chat_chunk(cid, {"content": stream_content}))
                self._sse_event(self._chat_chunk(cid, {}, finish_reason=finish))
                if include_usage and not state.faults.stream_omit_usage:
                    self._sse_event(self._chat_usage_chunk(cid, self._usage(16, 10, 5)))
                if not state.faults.stream_omit_done:
                    self._sse_done()

        def _handle_completions(self, body: dict[str, Any]) -> None:
            known = {
                "model", "prompt", "stream", "stream_options", "max_tokens",
                "temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                "repeat_penalty", "presence_penalty", "frequency_penalty",
                "seed", "stop", "logit_bias", "n", "logprobs", "echo", "suffix", "best_of",
            }
            common = self._validate_common(body, known)
            if common is None:
                return
            extra_headers, _ = common

            prompt = body.get("prompt")
            if prompt == "" or prompt == []:
                self._send_error_json(400, "invalid_request_error", "empty_prompt", "prompt is empty", count_rejected=True)
                return
            if isinstance(prompt, list):
                if all(isinstance(x, str) for x in prompt):
                    if len(prompt) != 1:
                        self._send_error_json(400, "invalid_request_error", "unsupported_parameter", "single prompt only", param="prompt", count_rejected=True)
                        return
                    prompt_len = len(prompt[0])
                elif all(isinstance(x, int) for x in prompt):
                    prompt_len = len(prompt)
                else:
                    self._send_error_json(400, "invalid_request_error", "invalid_value", "bad prompt list", param="prompt", count_rejected=True)
                    return
            elif isinstance(prompt, str):
                prompt_len = len(prompt)
            else:
                self._send_error_json(400, "invalid_request_error", "invalid_value", "bad prompt", param="prompt", count_rejected=True)
                return

            if prompt_len >= 32_768:
                self._send_error_json(
                    400,
                    "invalid_request_error",
                    "context_length_exceeded",
                    f"prompt length ({prompt_len}) exceeds context window (32768)",
                    count_rejected=True,
                )
                return

            text = "Fine.</think>437"
            stop_list = body.get("stop")
            if isinstance(stop_list, str):
                stop_list = [stop_list]
            if stop_list:
                for s in stop_list:
                    idx = text.find(s)
                    if idx != -1:
                        text = text[:idx]
                        break

            stream = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False)) if stream else False
            self._record_success(max(1, prompt_len), 8)
            cid = state.next_id("cmpl")
            if not stream:
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": 1700000000,
                        "model": state.model_id,
                        "system_fingerprint": "hivengine-0.4.0-fake",
                        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                        "usage": self._usage(max(1, prompt_len), 8, 0),
                    },
                    extra_headers,
                )
            else:
                self._begin_sse(extra_headers)
                self._sse_event(
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": 1700000000,
                        "model": state.model_id,
                        "system_fingerprint": "hivengine-0.4.0-fake",
                        "choices": [{"index": 0, "text": text, "finish_reason": None}],
                    }
                )
                self._sse_event(
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": 1700000000,
                        "model": state.model_id,
                        "system_fingerprint": "hivengine-0.4.0-fake",
                        "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
                    }
                )
                if include_usage and not state.faults.stream_omit_usage:
                    self._sse_event(
                        {
                            "id": cid,
                            "object": "text_completion",
                            "created": 1700000000,
                            "model": state.model_id,
                            "system_fingerprint": "hivengine-0.4.0-fake",
                            "choices": [],
                            "usage": self._usage(max(1, prompt_len), 8, 0),
                        }
                    )
                if not state.faults.stream_omit_done:
                    self._sse_done()

        def _usage(self, pt: int, ct: int, rt: int) -> dict[str, Any]:
            return {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": rt},
                "timings": {"prompt_n": pt, "cached_n": 0, "prompt_ms": 1.0, "predicted_n": ct, "predicted_ms": 2.0},
            }

        def _chat_plain_doc(
            self,
            reasoning: str,
            content: Optional[str],
            tool_calls: Optional[list[dict[str, Any]]],
            finish_reason: str,
            pt: int,
            ct: int,
        ) -> dict[str, Any]:
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = tool_calls
            return {
                "id": state.next_id("chatcmpl"),
                "object": "chat.completion",
                "created": 1700000000,
                "model": state.model_id,
                "system_fingerprint": "hivengine-0.4.0-fake",
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": self._usage(pt, ct, 5),
            }

        def _chat_chunk(
            self,
            cid: str,
            delta: dict[str, Any],
            *,
            finish_reason: Optional[str] = None,
        ) -> dict[str, Any]:
            return {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": state.model_id,
                "system_fingerprint": "hivengine-0.4.0-fake",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }

        def _chat_usage_chunk(self, cid: str, usage: dict[str, Any]) -> dict[str, Any]:
            return {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": state.model_id,
                "system_fingerprint": "hivengine-0.4.0-fake",
                "choices": [],
                "usage": usage,
            }

        def _begin_sse(self, extra_headers: dict[str, str]) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            for k, v in extra_headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.close_connection = True

        def _sse_event(self, obj: dict[str, Any]) -> None:
            line = f"data: {json.dumps(obj)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        def _sse_done(self) -> None:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _record_success(self, pt: int, ct: int) -> None:
            with state.lock:
                state.counters["vllm:prompt_tokens_total"] += pt
                state.counters["vllm:generation_tokens_total"] += ct
                state.counters["vllm:request_success_total"] += 1
                state.counters["hivengine:generation_tokens_live"] += ct
                state.counters["hivengine:prefill_tokens_total"] += pt

    return FakeHandler


class _QuietThreadingServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Ignore expected client disconnects (cancel/413 tests) in stderr noise.
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class FakeServer:
    def __init__(self, faults: Optional[Faults] = None) -> None:
        self.state = FakeState(TEST_KEY, MODEL_ID, faults=faults)
        self.httpd = _QuietThreadingServer(("127.0.0.1", 0), make_handler(self.state))
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeServer":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5.0)


class InklingFaults:
    def __init__(
        self,
        *,
        leak_e5_prefix: bool = False,
        omit_spec_metrics: bool = False,
        bad_effort_header: bool = False,
        accept_https_image: bool = False,
        ignore_image_hash: bool = False,
        disable_prefix_reuse: bool = False,
        x1_mismatch: bool = False,
        concurrent_corrupt: bool = False,
    ) -> None:
        self.leak_e5_prefix = leak_e5_prefix
        self.omit_spec_metrics = omit_spec_metrics
        self.bad_effort_header = bad_effort_header
        self.accept_https_image = accept_https_image
        self.ignore_image_hash = ignore_image_hash
        self.disable_prefix_reuse = disable_prefix_reuse
        self.x1_mismatch = x1_mismatch
        self.concurrent_corrupt = concurrent_corrupt


class InklingFakeState:
    def __init__(self, key: str, model_id: str, ctx_size: int = 2048, faults: Optional[InklingFaults] = None) -> None:
        self.key = key
        self.model_id = model_id
        self.ctx_size = ctx_size
        self.faults = faults or InklingFaults()
        self.lock = threading.Lock()
        self.counters: dict[str, float] = {k: 0.0 for k in e4_conformance.EI_METRICS}
        self.counters["hivengine:memory_mb"] = 128.0
        self.req_seq = 0
        self.running = 0
        # Single-slot prefix checkpoint list (up to 4 checkpoints, matching InklingCore::ckpts).
        self.ckpts: list[tuple[list[str], list[str], int]] = []

    def next_id(self, prefix: str) -> str:
        with self.lock:
            self.req_seq += 1
            return f"{prefix}-{self.req_seq:06d}"

    def render_metrics(self) -> str:
        with self.lock:
            snap = dict(self.counters)
        lines: list[str] = []
        metrics = e4_conformance.E4_METRICS if self.faults.omit_spec_metrics else e4_conformance.EI_METRICS
        for name, mtype in metrics.items():
            lines.append(f"# HELP {name} Fake Inkling metric {name}.")
            lines.append(f"# TYPE {name} {mtype}")
            val = snap[name]
            if mtype == "counter" or val == int(val):
                lines.append(f"{name} {int(val)}")
            else:
                lines.append(f"{name} {val:.4f}")
        if self.faults.leak_e5_prefix:
            lines.append("# HELP vllm:prefix_cache_queries_total Leaked E5 metric.")
            lines.append("# TYPE vllm:prefix_cache_queries_total counter")
            lines.append("vllm:prefix_cache_queries_total 0")
        return "\n".join(lines) + "\n"


def _parse_inkling_image_url(url: str) -> tuple[Optional[str], Optional[str]]:
    """Return (sha256_hex, None) on valid PNG data URL <= 4096px, else (None, reason)."""
    if url.startswith("http://") or url.startswith("https://"):
        return None, "http(s) image URLs are not supported"
    if not url.startswith("data:"):
        return None, "expected data: URL"
    header, _, b64 = url.partition(",")
    if ";base64" not in header:
        return None, "expected base64 data URL"
    mime = header[5:].split(";", 1)[0].lower()
    if mime not in ("image/png", "image/jpeg", "image/webp"):
        return None, f"unsupported mime {mime}"
    try:
        raw = base64.b64decode(b64, validate=True)
    except Exception:
        return None, "invalid base64"
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24:
        w, h = struct.unpack(">II", raw[16:24])
        if w == 0 or h == 0 or w > 4096 or h > 4096:
            return None, f"image {w}x{h} exceeds 4096"
    return hashlib.sha256(raw).hexdigest(), None


def make_inkling_handler(state: InklingFakeState) -> type[http.server.BaseHTTPRequestHandler]:
    effort_map = {
        "none": "none (0)",
        "minimal": "minimal (0.1)",
        "low": "low (0.2)",
        "medium": "medium (0.7)",
        "high": "high (0.9)",
        "xhigh": "xhigh (0.99)",
        "max": "max (0.99)",
    }

    class InklingHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, obj: Any, extra: Optional[dict[str, str]] = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

        def _send_err(
            self,
            status: int,
            err_type: str,
            code: str,
            msg: str,
            *,
            param: Optional[str] = None,
            allow: Optional[str] = None,
            count_rejected: bool = False,
        ) -> None:
            if count_rejected:
                with state.lock:
                    state.counters["hivengine:request_rejected_total"] += 1
            extra = {"Allow": allow} if allow else {}
            err: dict[str, Any] = {"message": msg, "type": err_type, "code": code}
            if param is not None:
                err["param"] = param
            self._send_json(status, {"error": err}, extra)

        def _check_auth(self) -> bool:
            hdr = self.headers.get("Authorization", "")
            parts = hdr.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1] == state.key:
                return True
            self._send_err(401, "invalid_request_error", "invalid_api_key", "missing or invalid API key")
            return False

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            self._send_err(405, "invalid_request_error", "method_not_allowed", "not allowed", allow="GET, POST")

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": state.model_id, "object": "model", "owned_by": "hivengine", "state": "ready"}],
                    },
                )
                return
            if self.path.startswith("/v1/models/"):
                wanted = self.path[len("/v1/models/") :]
                if wanted == state.model_id:
                    self._send_json(
                        200, {"id": state.model_id, "object": "model", "owned_by": "hivengine", "state": "ready"}
                    )
                else:
                    self._send_err(404, "invalid_request_error", "model_not_found", "not found", param="model")
                return
            if self.path == "/metrics":
                body = state.render_metrics().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True
                return
            self._send_err(404, "invalid_request_error", "not_found", "unknown route")

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_err(404, "invalid_request_error", "not_found", "unknown route")
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length > e4_conformance.BODY_LIMIT_BYTES:
                self._send_err(413, "invalid_request_error", "request_too_large", "too large", count_rejected=True)
                self.close_connection = True
                return
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_err(400, "invalid_request_error", "invalid_json", str(exc), count_rejected=True)
                return
            model = body.get("model")
            if model is not None and model != state.model_id:
                self._send_err(404, "invalid_request_error", "model_not_found", "not found", param="model", count_rejected=True)
                return
            if self.path == "/v1/completions":
                self._handle_completions(body)
            else:
                self._handle_chat(body)

        def _usage(self, pt: int, ct: int, rt: int, cached: int = 0) -> dict[str, Any]:
            return {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "prompt_tokens_details": {"cached_tokens": cached},
                "completion_tokens_details": {"reasoning_tokens": rt},
                "timings": {
                    "prompt_n": pt,
                    "cached_n": cached,
                    "prompt_ms": 1.0,
                    "predicted_n": ct,
                    "predicted_ms": 2.0,
                    "draft_n": 0,
                    "draft_accepted_n": 0,
                },
            }

        def _begin_sse(self, extra: dict[str, str]) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            for k, v in extra.items():
                self.send_header(k, v)
            self.end_headers()
            self.close_connection = True

        def _sse_event(self, obj: dict[str, Any]) -> None:
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _handle_completions(self, body: dict[str, Any]) -> None:
            prompt = body.get("prompt", "")
            pt = max(1, len(str(prompt).split()))
            stream = bool(body.get("stream", False))
            inc_u = bool((body.get("stream_options") or {}).get("include_usage", False)) if stream else False
            cid = state.next_id("cmpl")
            with state.lock:
                state.counters["vllm:prompt_tokens_total"] += pt
                state.counters["vllm:generation_tokens_total"] += 4
                state.counters["vllm:request_success_total"] += 1
                state.counters["hivengine:generation_tokens_live"] += 4
                state.counters["hivengine:prefill_tokens_total"] += pt
            if not stream:
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": 1700000000,
                        "model": state.model_id,
                        "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                        "choices": [{"index": 0, "text": "world", "finish_reason": "stop"}],
                        "usage": self._usage(pt, 4, 0),
                    },
                )
                return
            self._begin_sse({})
            self._sse_event(
                {
                    "id": cid,
                    "object": "text_completion",
                    "created": 1700000000,
                    "model": state.model_id,
                    "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                    "choices": [{"index": 0, "text": "world", "finish_reason": None}],
                }
            )
            self._sse_event(
                {
                    "id": cid,
                    "object": "text_completion",
                    "created": 1700000000,
                    "model": state.model_id,
                    "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                    "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
                }
            )
            if inc_u:
                self._sse_event(
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": 1700000000,
                        "model": state.model_id,
                        "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                        "choices": [],
                        "usage": self._usage(pt, 4, 0),
                    }
                )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _handle_chat(self, body: dict[str, Any]) -> None:
            known = {
                "model", "messages", "tools", "tool_choice", "parallel_tool_calls",
                "stream", "stream_options", "max_tokens", "max_completion_tokens",
                "temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                "presence_penalty", "frequency_penalty", "seed", "stop", "logit_bias",
                "reasoning_effort", "enable_thinking", "chat_template_kwargs",
                "response_format", "enable_drafter",
            }
            ignored = [k for k in body if k not in known]
            ctk = body.get("chat_template_kwargs")
            if isinstance(ctk, dict):
                for k in ctk:
                    if k not in ("reasoning_effort", "enable_thinking"):
                        ignored.append(f"chat_template_kwargs.{k}")

            temp = body.get("temperature")
            if temp is not None and (not isinstance(temp, (int, float)) or temp < 0 or temp > 2):
                self._send_err(400, "invalid_request_error", "invalid_value", "temperature 0..2", param="temperature", count_rejected=True)
                return
            top_p = body.get("top_p")
            if top_p is not None and (not isinstance(top_p, (int, float)) or top_p < 0 or top_p > 1):
                self._send_err(400, "invalid_request_error", "invalid_value", "top_p 0..1", param="top_p", count_rejected=True)
                return

            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                self._send_err(400, "invalid_request_error", "invalid_value", "empty messages", param="messages", count_rejected=True)
                return

            # Resolve Inkling effort header.
            eff_val = body.get("reasoning_effort")
            en_think = body.get("enable_thinking")
            if isinstance(ctk, dict):
                if eff_val is None:
                    eff_val = ctk.get("reasoning_effort")
                if en_think is None:
                    en_think = ctk.get("enable_thinking")
            if en_think is False:
                eff_hdr = "none (0) (asked off)"
            elif eff_val is None:
                eff_hdr = "0.9"
            elif isinstance(eff_val, str) and eff_val.lower() in effort_map:
                eff_hdr = effort_map[eff_val.lower()]
            elif isinstance(eff_val, (int, float)) and not isinstance(eff_val, bool) and 0.0 <= float(eff_val) <= 0.99:
                eff_hdr = str(eff_val)
            else:
                self._send_err(
                    400, "invalid_request_error", "invalid_value", "bad reasoning_effort", param="reasoning_effort", count_rejected=True
                )
                return
            if state.faults.bad_effort_header:
                eff_hdr = "high"

            # Validate tools.
            tools = body.get("tools") or []
            declared: set[str] = set()
            for t in tools:
                nm = t.get("function", {}).get("name", "")
                if nm in declared:
                    self._send_err(400, "invalid_request_error", "invalid_value", f"dup {nm}", param="tools", count_rejected=True)
                    return
                declared.add(nm)
            tc_opt = body.get("tool_choice")
            if isinstance(tc_opt, dict):
                want = tc_opt.get("function", {}).get("name")
                if want not in declared:
                    self._send_err(400, "invalid_request_error", "invalid_value", f"undeclared {want}", param="tool_choice", count_rejected=True)
                    return

            # Extract messages, validate images, compute synthetic token list & image hashes.
            msg_keys: list[str] = []
            img_hashes: list[str] = []
            all_text: list[str] = []
            has_image = False
            has_tool_result = False
            for mi, m in enumerate(msgs):
                role = m.get("role", "")
                if role == "tool":
                    has_tool_result = True
                content = m.get("content")
                if isinstance(content, str):
                    all_text.append(content)
                    msg_keys.append(f"{role}:{content}")
                elif isinstance(content, list):
                    parts_key: list[str] = []
                    for pi, part in enumerate(content):
                        if part.get("type") == "image_url":
                            has_image = True
                            url = (part.get("image_url") or {}).get("url", "")
                            if state.faults.accept_https_image and url.startswith("https://"):
                                h = hashlib.sha256(url.encode()).hexdigest()
                            else:
                                h, err_msg = _parse_inkling_image_url(url)
                                if err_msg is not None:
                                    self._send_err(
                                        400,
                                        "invalid_request_error",
                                        "invalid_value",
                                        err_msg,
                                        param=f"messages[{mi}].content[{pi}].image_url.url",
                                        count_rejected=True,
                                    )
                                    return
                            assert h is not None
                            img_hashes.append(h)
                            parts_key.append("IMG")
                        elif part.get("type") == "text":
                            txt = part.get("text", "")
                            all_text.append(txt)
                            parts_key.append(f"T:{txt}")
                    msg_keys.append(f"{role}:{'|'.join(parts_key)}")

            joined = "\n".join(all_text)
            # Token count: deterministic linear count so full-context calibration lands accurately.
            pt = 12 + sum(max(1, len(k.split())) for k in msg_keys) + 4 * len(img_hashes)
            if pt > state.ctx_size:
                self._send_err(400, "invalid_request_error", "context_length_exceeded", "prompt too long", count_rejected=True)
                return

            extra_headers = {"x-hivengine-effort": eff_hdr}
            if ignored:
                extra_headers["x-hivengine-ignored"] = ", ".join(ignored)

            stream = bool(body.get("stream", False))
            inc_u = bool((body.get("stream_options") or {}).get("include_usage", False)) if stream else False

            # Check prefix checkpoint reuse (up to 4 live checkpoints, matching InklingCore).
            cached = 0
            with state.lock:
                if not state.faults.disable_prefix_reuse:
                    for ck_msgs, ck_hashes, ck_len in reversed(state.ckpts):
                        if len(msg_keys) > len(ck_msgs) and msg_keys[: len(ck_msgs)] == ck_msgs:
                            hashes_ok = state.faults.ignore_image_hash or (
                                img_hashes[: len(ck_hashes)] == ck_hashes
                            )
                            if hashes_ok and ck_len > cached:
                                cached = ck_len
                if cached == 0:
                    state.ckpts.clear()
                else:
                    state.ckpts = [c for c in state.ckpts if c[2] <= cached]
                state.ckpts.append((list(msg_keys), list(img_hashes), pt))
                if len(state.ckpts) > 4:
                    state.ckpts = state.ckpts[-4:]

            # Cancel test trigger: essay prompt streaming.
            if stream and "coastal lighthouses" in joined.lower():
                with state.lock:
                    state.running += 1
                    state.counters["vllm:num_requests_running"] = float(state.running)
                try:
                    self._begin_sse(extra_headers)
                    cid = state.next_id("chatcmpl")
                    self._sse_event(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": state.model_id,
                            "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                        }
                    )
                    for i in range(60):
                        time.sleep(0.03)
                        self._sse_event(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": 1700000000,
                                "model": state.model_id,
                                "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                                "choices": [{"index": 0, "delta": {"content": f"w{i} "}, "finish_reason": None}],
                            }
                        )
                except (BrokenPipeError, ConnectionResetError, OSError):
                    with state.lock:
                        state.counters["vllm:request_cancelled_total"] += 1
                finally:
                    with state.lock:
                        state.running = max(0, state.running - 1)
                        state.counters["vllm:num_requests_running"] = float(state.running)
                return

            # Full-context stream simulation (reports prefill_tokens_live > 0).
            if stream and pt >= int(0.85 * state.ctx_size):
                with state.lock:
                    state.running += 1
                    state.counters["vllm:num_requests_running"] = float(state.running)
                    state.counters["hivengine:prefill_tokens_live"] = float(pt // 2)
                try:
                    self._begin_sse(extra_headers)
                    cid = state.next_id("chatcmpl")
                    self._sse_event(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": state.model_id,
                            "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                        }
                    )
                    time.sleep(0.4)
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    self._sse_event(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": state.model_id,
                            "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                            "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}],
                        }
                    )
                    self._sse_event(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": state.model_id,
                            "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                    )
                    if inc_u:
                        self._sse_event(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": 1700000000,
                                "model": state.model_id,
                                "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                                "choices": [],
                                "usage": self._usage(pt, 2, 0, cached),
                            }
                        )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                finally:
                    with state.lock:
                        state.counters["hivengine:prefill_tokens_live"] = 0.0
                        state.running = max(0, state.running - 1)
                        state.counters["vllm:num_requests_running"] = float(state.running)
                        state.counters["vllm:prompt_tokens_total"] += pt
                        state.counters["vllm:generation_tokens_total"] += 2
                        state.counters["vllm:request_success_total"] += 1
                        state.counters["hivengine:generation_tokens_live"] += 2
                        state.counters["hivengine:prefill_tokens_total"] += pt
                return

            # Concurrency window: brief sleep so 2 concurrent requests overlap in running gauge.
            is_conc = "[conc-" in joined
            with state.lock:
                state.running += 1
                state.counters["vllm:num_requests_running"] = float(state.running)
                conc_seen = state.running
            if is_conc:
                time.sleep(0.15)

            try:
                reasoning = "" if eff_hdr.startswith("none") else "Thinking step."
                content: Optional[str] = "437"
                tool_calls: Optional[list[dict[str, Any]]] = None
                finish = "stop"

                if is_conc:
                    content = "1, 2, 3" if "[conc-a-" in joined else "Sunday, Saturday"
                    if state.faults.concurrent_corrupt and conc_seen >= 2:
                        content = "CORRUPTED"
                elif state.faults.x1_mismatch and cached > 0 and "[pfix-" in joined:
                    content = "X1_DRIFT"
                elif has_tool_result:
                    content = "It will be sunny and 21C in Paris."
                elif tools and tc_opt != "none":
                    if isinstance(tc_opt, dict):
                        fn_name = tc_opt["function"]["name"]
                        fn_args = json.dumps({"city": "Paris", "days": 2})
                    elif tc_opt == "required":
                        fn_name = "get_time"
                        fn_args = json.dumps({"city": "Tokyo"})
                    else:
                        fn_name = "get_weather"
                        fn_args = json.dumps({"city": "Paris", "days": 3})
                    tool_calls = [
                        {
                            "id": "call_000000000000000000000001",
                            "type": "function",
                            "function": {"name": fn_name, "arguments": fn_args},
                        }
                    ]
                    content = None
                    finish = "tool_calls"
                elif has_image:
                    content = "437"

                ct = 8
                with state.lock:
                    state.counters["vllm:prompt_tokens_total"] += pt
                    state.counters["vllm:generation_tokens_total"] += ct
                    state.counters["vllm:request_success_total"] += 1
                    state.counters["hivengine:generation_tokens_live"] += ct
                    state.counters["hivengine:prefill_tokens_total"] += max(1, pt - cached)

                cid = state.next_id("chatcmpl")
                usage = self._usage(pt, ct, 4 if reasoning else 0, cached)
                if not stream:
                    msg: dict[str, Any] = {"role": "assistant", "content": content}
                    if reasoning:
                        msg["reasoning_content"] = reasoning
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                    self._send_json(
                        200,
                        {
                            "id": cid,
                            "object": "chat.completion",
                            "created": 1700000000,
                            "model": state.model_id,
                            "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                            "usage": usage,
                        },
                        extra_headers,
                    )
                else:
                    self._begin_sse(extra_headers)
                    self._sse_event(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": state.model_id,
                            "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                        }
                    )
                    if reasoning:
                        self._sse_event(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": 1700000000,
                                "model": state.model_id,
                                "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                                "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}],
                            }
                        )
                    if content:
                        self._sse_event(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": 1700000000,
                                "model": state.model_id,
                                "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
                            }
                        )
                    if tool_calls:
                        tc = tool_calls[0]
                        self._sse_event(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": 1700000000,
                                "model": state.model_id,
                                "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": tc["id"],
                                                    "type": "function",
                                                    "function": {"name": tc["function"]["name"], "arguments": ""},
                                                }
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                        self._sse_event(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": 1700000000,
                                "model": state.model_id,
                                "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {"index": 0, "function": {"arguments": tc["function"]["arguments"]}}
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                    self._sse_event(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": state.model_id,
                            "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        }
                    )
                    if inc_u:
                        self._sse_event(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": 1700000000,
                                "model": state.model_id,
                                "system_fingerprint": "hivengine-0.4.0-inkling-fake",
                                "choices": [],
                                "usage": usage,
                            }
                        )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            finally:
                with state.lock:
                    state.running = max(0, state.running - 1)
                    state.counters["vllm:num_requests_running"] = float(state.running)

    return InklingHandler


class InklingFakeServer:
    def __init__(self, ctx_size: int = 2048, faults: Optional[InklingFaults] = None) -> None:
        self.state = InklingFakeState(TEST_KEY, "inkling2-mini-hrnax", ctx_size=ctx_size, faults=faults)
        self.httpd = _QuietThreadingServer(("127.0.0.1", 0), make_inkling_handler(self.state))
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "InklingFakeServer":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5.0)


class TestConformanceSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.key_file = Path(self.tmpdir.name) / "api.key"
        self.key_file.write_text(TEST_KEY + "\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _run_cli(self, url: str, profile: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-I",
                str(CONFORMANCE_SCRIPT),
                "--url",
                url,
                "--key-file",
                str(self.key_file),
                "--profile",
                profile,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_script_profile_passes_via_cli_and_never_prints_key(self) -> None:
        with FakeServer() as srv:
            proc = self._run_cli(srv.url, "script")
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            self.assertNotIn(TEST_KEY, proc.stdout)
            self.assertNotIn(TEST_KEY, proc.stderr)
            m = re.search(r"conformance (\d+) of (\d+)\s*$", proc.stdout)
            self.assertIsNotNone(m, f"missing summary line in:\n{proc.stdout}")
            passed, total = int(m.group(1)), int(m.group(2))
            self.assertEqual(passed, total)
            self.assertGreaterEqual(total, 60, f"script profile must run >= 60 checks, ran {total}")

    def test_toy_profile_passes_via_cli(self) -> None:
        with FakeServer() as srv:
            proc = self._run_cli(srv.url, "toy")
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            self.assertNotIn(TEST_KEY, proc.stdout)
            self.assertNotIn(TEST_KEY, proc.stderr)
            self.assertRegex(proc.stdout, r"conformance (\d+) of \1\s*$")

    def test_real_profile_passes_via_cli(self) -> None:
        with FakeServer() as srv:
            proc = self._run_cli(srv.url, "real")
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            self.assertNotIn(TEST_KEY, proc.stdout)
            self.assertNotIn(TEST_KEY, proc.stderr)
            self.assertRegex(proc.stdout, r"conformance (\d+) of \1\s*$")

    def test_key_is_redacted_even_when_server_echoes_it_in_failure(self) -> None:
        with FakeServer(Faults(echo_key_in_error=True, accept_bad_temp=False, bad_error_shape=True)) as srv:
            proc = self._run_cli(srv.url, "script")
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn(TEST_KEY, proc.stdout)
            self.assertNotIn(TEST_KEY, proc.stderr)
            self.assertIn("<REDACTED>", proc.stdout)

    def test_fault_injection_catches_every_category(self) -> None:
        # Each tuple: (profile, Faults, expected_failing_check_substring)
        cases: list[tuple[str, Faults, str]] = [
            ("script", Faults(skip_auth=True), "FAIL auth_missing_key_models_401"),
            ("script", Faults(bad_health=True), "FAIL health_ok_200"),
            ("script", Faults(bad_models_state=True), "FAIL models_list_contract"),
            ("script", Faults(metrics_leak_e5=True), "FAIL metrics_no_e5_or_e6_names"),
            ("script", Faults(metrics_add_label=True), "FAIL metrics_no_labels"),
            ("script", Faults(stream_omit_done=True), "FAIL chat_stream_basic_and_usage"),
            ("script", Faults(stream_mismatch_plain=True), "FAIL chat_stream_equals_plain"),
            ("script", Faults(stream_omit_usage=True), "FAIL chat_stream_basic_and_usage"),
            ("script", Faults(bad_effort_header=True), "FAIL effort_default_high_header"),
            ("script", Faults(reject_thinking_off=True), "FAIL effort_thinking_off_served_at_low"),
            ("script", Faults(missing_ignored_header=True), "FAIL ignored_unknown_field_header"),
            ("script", Faults(accept_bad_temp=True), "FAIL err_temperature_out_of_range_400"),
            ("script", Faults(bad_error_shape=True), "FAIL err_invalid_json_400"),
            ("script", Faults(bad_tool_json=True), "FAIL tool_round_trip_plain"),
            ("script", Faults(boom_sends_done=True), "FAIL engine_error_stream_event"),
            ("script", Faults(ignore_cancel=True), "FAIL cancel_stream_disconnect"),
            ("script", Faults(no_queue_backpressure=True), "FAIL queue_saturation_backpressure"),
            ("real", Faults(real_no_keepalive=True), "FAIL real_long_prompt_keepalive_and_live_prefill"),
            ("real", Faults(real_string_days=True), "FAIL real_tool_round_trip_get_weather"),
        ]
        for profile, faults, expected_fail in cases:
            with self.subTest(fault=expected_fail):
                buf = io.StringIO()
                with FakeServer(faults) as srv:
                    rc = e4_conformance.run_conformance(srv.url, TEST_KEY, profile, out=buf)
                out = buf.getvalue()
                self.assertEqual(rc, 1, f"expected non-zero exit for {expected_fail}, got {rc}\n{out}")
                self.assertIn(expected_fail, out, f"missing {expected_fail!r} in:\n{out}")
                self.assertNotIn(TEST_KEY, out)

    def test_inkling_profile_passes_via_cli(self) -> None:
        with InklingFakeServer(ctx_size=2048) as srv:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(CONFORMANCE_SCRIPT),
                    "--url",
                    srv.url,
                    "--key-file",
                    str(self.key_file),
                    "--profile",
                    "inkling",
                    "--full-ctx",
                    "2048",
                    "--slots",
                    "2",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            self.assertNotIn(TEST_KEY, proc.stdout)
            self.assertNotIn(TEST_KEY, proc.stderr)
            m = re.search(r"conformance (\d+) of (\d+)\s*$", proc.stdout)
            self.assertIsNotNone(m, f"missing summary line in:\n{proc.stdout}")
            passed, total = int(m.group(1)), int(m.group(2))
            self.assertEqual(passed, total)
            self.assertGreaterEqual(total, 15, f"inkling profile ran too few checks: {total}")

    def test_inkling_toy_profile_passes_via_cli(self) -> None:
        with InklingFakeServer(ctx_size=512) as srv:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(CONFORMANCE_SCRIPT),
                    "--url",
                    srv.url,
                    "--key-file",
                    str(self.key_file),
                    "--profile",
                    "inkling-toy",
                    "--full-ctx",
                    "512",
                    "--slots",
                    "2",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            self.assertNotIn(TEST_KEY, proc.stdout)
            self.assertNotIn(TEST_KEY, proc.stderr)
            self.assertRegex(proc.stdout, r"conformance (\d+) of \1\s*$")

    def test_inkling_fault_injection_catches_regressions(self) -> None:
        cases: list[tuple[InklingFaults, str]] = [
            (InklingFaults(leak_e5_prefix=True), "FAIL inkling_metrics_contract"),
            (InklingFaults(omit_spec_metrics=True), "FAIL inkling_metrics_contract"),
            (InklingFaults(bad_effort_header=True), "FAIL inkling_canary_stream"),
            (InklingFaults(accept_https_image=True), "FAIL inkling_vision_canary_and_refusals"),
            (InklingFaults(ignore_image_hash=True), "FAIL inkling_image_prefix_isolation"),
            (InklingFaults(disable_prefix_reuse=True), "FAIL inkling_text_prefix_reuse_and_x1"),
            (InklingFaults(x1_mismatch=True), "FAIL inkling_text_prefix_reuse_and_x1"),
            (InklingFaults(concurrent_corrupt=True), "FAIL inkling_two_concurrent_requests"),
        ]
        for faults, expected_fail in cases:
            with self.subTest(fault=expected_fail):
                buf = io.StringIO()
                with InklingFakeServer(ctx_size=2048, faults=faults) as srv:
                    rc = e4_conformance.run_conformance(
                        srv.url, TEST_KEY, "inkling", out=buf, full_ctx=0, slots=2
                    )
                out = buf.getvalue()
                self.assertEqual(rc, 1, f"expected non-zero exit for {expected_fail}, got {rc}\n{out}")
                self.assertIn(expected_fail, out, f"missing {expected_fail!r} in:\n{out}")
                self.assertNotIn(TEST_KEY, out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
