#!/usr/bin/env python3
"""Render Inkling 2's chat template on a fixed set of conversations through the reference path.

Inkling 2 chat-template oracle generator. The reference path is transformers' own chat-template renderer
(`transformers.utils.chat_template_utils.render_jinja_template`: a sandboxed Jinja2 environment with
`trim_blocks`, `lstrip_blocks`, the `generation` extension, transformers' `tojson` and
`raise_exception`). The engine renders the same template with minijinja after removing the
`{% generation %}` tags; `crates/chat/tests/inkling2_template.rs` checks every render byte for byte and
every raising case for the template's message.

Run by hand (no network, no token, no model):

    ~/inkling2-test/.venv/bin/python tools/inkling_template_oracle.py

Reads `fixtures/chat/inkling2_chat_template.jinja` (the pack's `chat_template.jinja`, Apache-2.0) and
writes `fixtures/chat/inkling2_template_oracle.json`.
"""

import hashlib
import json
import sys
from pathlib import Path

import jinja2
import transformers
from transformers.utils.chat_template_utils import render_jinja_template

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "fixtures" / "chat" / "inkling2_chat_template.jinja"
OUT = ROOT / "fixtures" / "chat" / "inkling2_template_oracle.json"

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"unit": {"type": "string", "enum": ["c", "f"]}, "city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web — returns “snippets”",
        "parameters": {
            "type": "object",
            "properties": {"q": {"type": "string"}, "Max": {"type": "integer"}, "after": {"type": "string"}},
        },
    },
}
BARE = {"type": "function", "function": {"name": "ping"}}
FLAT = {"name": "flat_tool", "description": "Declared without a function wrapper", "parameters": {"type": "object"}}

U = {"role": "user", "content": "What is the weather in Paris?"}
SYS = {"role": "system", "content": "You are a helpful assistant."}


def call(name, args, cid=None):
    c = {"type": "function", "function": {"name": name, "arguments": args}}
    if cid is not None:
        c["id"] = cid
    return c


def case(name, messages, tools=None, **kwargs):
    return {"name": name, "messages": messages, "tools": tools, "kwargs": kwargs}


CASES = [
    # Plain conversations.
    case("user_only", [U]),
    case("system_user", [SYS, U]),
    case("two_systems_then_user", [SYS, {"role": "system", "content": "Answer briefly."}, U]),
    case("system_only", [SYS]),
    case("empty_conversation", []),
    case("multi_turn", [SYS, U, {"role": "assistant", "content": "It is sunny."}, {"role": "user", "content": "And tomorrow?"}]),
    case("assistant_last", [U, {"role": "assistant", "content": "Sunny."}]),
    case("empty_user_content", [{"role": "user", "content": ""}]),
    case("non_ascii_and_newlines", [{"role": "user", "content": "Καλημέρα 🌍\n\n  indented\ttab \"quoted\" \\ back"}]),
    case("special_spellings_in_text", [{"role": "user", "content": "say <|end_message|> and <|content_model_end_sampling|>"}]),
    # Reasoning.
    case("assistant_reasoning_and_content", [U, {"role": "assistant", "reasoning_content": "Check the forecast.", "content": "Sunny, 21C."}, {"role": "user", "content": "Thanks"}]),
    case("assistant_reasoning_only", [U, {"role": "assistant", "reasoning_content": "Thinking only.", "content": ""}]),
    case("assistant_reasoning_empty", [U, {"role": "assistant", "reasoning_content": "", "content": "Plain."}]),
    case("assistant_content_none_no_calls", [U, {"role": "assistant", "content": None}]),
    # Content parts.
    case("user_text_parts", [{"role": "user", "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]}]),
    case("user_string_and_untyped_parts", [{"role": "user", "content": ["bare string", {"text": "no type"}, {"type": "input_text", "text": "input text"}]}]),
    case("text_part_without_text", [{"role": "user", "content": [{"type": "text"}]}]),
    case("user_image_parts", [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "image"}, {"type": "input_image"}]}]),
    case("tool_image_part", [U, {"role": "assistant", "tool_calls": [call("get_weather", {"city": "Paris"}, "c1")]}, {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]),
    case("assistant_content_parts", [U, {"role": "assistant", "content": [{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}]}]),
    # Tools declared.
    case("tools_one", [U], tools=[WEATHER]),
    case("tools_two_sorted_keys", [U], tools=[WEATHER, SEARCH]),
    case("tools_bare_and_flat", [U], tools=[BARE, FLAT]),
    case("tools_with_system", [SYS, U], tools=[WEATHER]),
    # Tool calls and results.
    case("one_call_result_by_id", [U, {"role": "assistant", "content": "", "tool_calls": [call("get_weather", {"city": "Paris"}, "call_1")]}, {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21C"}], tools=[WEATHER]),
    case("one_call_result_by_name", [U, {"role": "assistant", "content": None, "tool_calls": [call("get_weather", {"city": "Paris"})]}, {"role": "tool", "name": "get_weather", "content": "Sunny, 21C"}], tools=[WEATHER]),
    case("result_unknown_id", [U, {"role": "assistant", "tool_calls": [call("get_weather", {"city": "Paris"}, "a")]}, {"role": "tool", "tool_call_id": "zzz", "content": "orphan"}]),
    case("result_no_name_no_id", [U, {"role": "tool", "content": "anonymous result"}]),
    case("two_calls_two_results", [U, {"role": "assistant", "reasoning_content": "Two cities.", "content": "", "tool_calls": [call("get_weather", {"city": "Paris"}, "c1"), call("get_weather", {"city": "Rome", "unit": "c"}, "c2")]}, {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}, {"role": "tool", "tool_call_id": "c2", "content": "Rain"}, {"role": "assistant", "content": "Paris sunny, Rome rain."}], tools=[WEATHER]),
    case("call_with_content_before", [U, {"role": "assistant", "content": "Let me check.", "tool_calls": [call("get_weather", {"city": "Paris"}, "c1")]}]),
    case("call_args_sorted_and_typed", [U, {"role": "assistant", "tool_calls": [call("web_search", {"q": "inkling", "Max": 5, "after": "2026-01-01", "a": 1.5, "Z": None, "flag": True, "nested": {"b": [1, 2.0, "x"], "a": {"k": "v"}}})]}], tools=[SEARCH]),
    case("call_args_unicode_and_escapes", [U, {"role": "assistant", "tool_calls": [call("web_search", {"q": "naïve “quotes” \"x\" \\ \n tab\t 🌍", "after": "</script>&<"})]}], tools=[SEARCH]),
    case("call_args_numbers", [U, {"role": "assistant", "tool_calls": [call("f", {"big": 12345678901234567890, "neg": -3, "tiny": 1e-07, "huge": 1e+22, "frac": 0.1, "zero": 0.0, "negzero": -0.0})]}]),
    case("call_args_empty", [U, {"role": "assistant", "tool_calls": [call("ping", {})]}], tools=[BARE]),
    case("call_args_absent", [U, {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "ping"}}]}], tools=[BARE]),
    case("assistant_name_matches_call", [U, {"role": "assistant", "name": "get_weather", "tool_calls": [call("get_weather", {"city": "Oslo"})]}]),
    case("assistant_with_name_text", [U, {"role": "assistant", "name": "helper", "content": "Named reply."}]),
    case("tool_name_wins_over_id", [U, {"role": "assistant", "tool_calls": [call("get_weather", {"city": "Paris"}, "c1")]}, {"role": "tool", "name": "other_name", "tool_call_id": "c1", "content": "x"}]),
    # Effort forms.
    *[case(f"effort_word_{w}", [U], reasoning_effort=w) for w in ["none", "minimal", "low", "medium", "high", "xhigh", "max"]],
    case("effort_word_padded", [U], reasoning_effort=" high "),
    *[case(f"effort_number_{str(n).replace('.', '_').replace('-', 'm')}", [U], reasoning_effort=n) for n in [0, 0.0, 0.5, 0.25, 0.99, 0.1, 0.333]],
    case("effort_none_value", [U], reasoning_effort=None),
    case("effort_with_system_first", [SYS, U], reasoning_effort="low"),
    case("effort_system_only", [SYS], reasoning_effort=0.3),
    # The family's self-test conversation (crates/chat/src/family/inkling2.rs SELF_TEST_EXPECTED).
    case("self_test", [{"role": "system", "content": "You are helpful."}, U, {"role": "assistant", "content": "", "reasoning_content": "Need the weather.", "tool_calls": [call("get_weather", {"city": "Paris"}, "call_1")]}, {"role": "tool", "content": "Sunny, 21C", "tool_call_id": "call_1"}], tools=[{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}], reasoning_effort="low"),
    # Raising cases (the template's own messages).
    case("raise_unknown_role", [{"role": "narrator", "content": "x"}]),
    case("raise_unknown_effort", [U], reasoning_effort="extreme"),
    case("raise_effort_above", [U], reasoning_effort=1.0),
    case("raise_effort_below", [U], reasoning_effort=-0.1),
    case("raise_image_in_assistant", [U, {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]),
    case("raise_audio_part", [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}]}]),
    case("raise_unknown_part", [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]),
    case("raise_call_name_not_string", [U, {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": 7, "arguments": {}}}]}]),
    case("raise_assistant_name_mismatch", [U, {"role": "assistant", "name": "a", "tool_calls": [call("b", {})]}]),
    case("raise_args_string", [U, {"role": "assistant", "tool_calls": [call("f", "{\"x\": 1}")]}]),
    case("raise_args_list", [U, {"role": "assistant", "tool_calls": [call("f", [1, 2])]}]),
]


def render(c, template):
    kwargs = dict(c["kwargs"])
    out = render_jinja_template(
        conversations=[c["messages"]],
        tools=c["tools"],
        chat_template=template,
        add_generation_prompt=False,
        **kwargs,
    )
    rendered = out[0] if isinstance(out, tuple) else out
    if isinstance(rendered, list):
        rendered = rendered[0]
    return rendered


def main() -> int:
    template = TEMPLATE.read_text(encoding="utf-8")
    names = set()
    cases = []
    for c in CASES:
        assert c["name"] not in names, c["name"]
        names.add(c["name"])
        entry = {"name": c["name"], "messages": c["messages"]}
        if c["tools"] is not None:
            entry["tools"] = c["tools"]
        if c["kwargs"]:
            entry["kwargs"] = c["kwargs"]
        try:
            entry["rendered"] = render(c, template)
        except jinja2.exceptions.TemplateError as e:
            entry["raises"] = str(e)
        if c["name"].startswith("raise_") != ("raises" in entry):
            print(f"error: {c['name']}: expected {'a raise' if c['name'].startswith('raise_') else 'a render'}: {entry}", file=sys.stderr)
            return 1
        cases.append(entry)
    doc = {
        "source": "tools/inkling_template_oracle.py",
        "template": "fixtures/chat/inkling2_chat_template.jinja",
        "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "reference": f"transformers {transformers.__version__} render_jinja_template, jinja2 {jinja2.__version__}",
        "count": len(cases),
        "cases": cases,
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(cases)} cases ({sum('raises' in c for c in cases)} raising)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
