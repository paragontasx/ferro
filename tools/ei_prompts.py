#!/usr/bin/env python3
"""Builds the `ei-v1` prompt set for Inkling 2 Mini: manifest, request files, and images.

    python3 -I tools/ei_prompts.py          # rewrites fixtures/prompts/ei-v1.json and fixtures/prompts/ei-v1/
    python3 -I tools/ei_prompts.py --out-dir DIR --out-json FILE

Standard library only (Python 3.9+). Seven text prompts and three image prompts, 128 teacher-forced positions
each. Chat prompts are stored as OpenAI-style requests (`messages`, and `tools` for the tool turn) and are
rendered by the model's own chat template at capture time (`tools/inkling_capture.py`); the raw prompt is
plain code tokenized as is. Every request file and image is deterministic and pinned by the SHA-256 of its
bytes. The images are synthetic, from `tools/ei_images.py`.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "fixtures" / "prompts" / "ei-v1.json"
OUT_DIR = ROOT / "fixtures" / "prompts" / "ei-v1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ei_images  # noqa: E402

NEW_TOKENS = 128

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}


def long_text():
    """Deterministic long technical engineering log (>8,192 tokens) crossing both the 1,024-token
    sliding window and the 8,192-token log-scaling floor before the first generated row."""
    intro = (
        "Below are the telemetry logs and verification notes from an Inkling 2 Mini HR-NAX benchmark campaign.\n\n"
        "# Inkling 2 Mini HR-NAX — Engineering Verification Log\n\n"
        "Architecture summary: 24 transformer layers executed across 48 looped visits (prelude layers 0..5, "
        "looped core layers 6..17 run three passes, tail layers 18..23), hidden size 2304, 128 routed experts "
        "with top-8 sigmoid routing, full-row orthogonal Hadamard rotation (H_128 -> P -> H_128), per-row F16 "
        "scales, T8 attention/head linears, and T4/T8 routed experts. Sliding-window attention uses window 1024; "
        "full attention layers (5, 11, 17, 23) apply logarithmic temperature scaling above position 8192.\n\n"
    )
    sections = []
    subsystems = [
        ("attention", "relative-bias sliding/full attention with sink logit and tau scaling"),
        ("short_conv", "static and dynamic 4-tap depthwise causal convolutions with tail carry"),
        ("depth_res", "block-boundary depth-attention residual reads across prelude, core, and tail"),
        ("msg_gate", "cross-pass looped message gates connecting passes 1, 2, and 3"),
        ("moe_router", "fused sigmoid top-8 router and expert bucket compaction"),
        ("hrnax_t4", "per-row 4-bit mid-riser INT4 Metal SIMD decode and NAX prefill kernels"),
        ("hrnax_t8", "per-row 8-bit mid-riser INT8 Metal SIMD decode and NAX prefill kernels"),
        ("dflash2", "5-layer DFlash2 block drafter with 2-tap grouped convs and tree verification"),
        ("prefix_disk", "CRC-32C verified persistent disk prefix cache across full server restarts"),
        ("vision_tower", "2-D RoPE patch encoder with 2x2 merger projecting image blocks into text space"),
    ]
    for idx in range(1, 141):
        sub_name, sub_desc = subsystems[(idx - 1) % len(subsystems)]
        visit = (idx * 7) % 48
        layer = visit if visit < 6 else (6 + (visit - 6) % 12 if visit < 42 else 18 + (visit - 42))
        ctx_pos = 128 + idx * 64
        rel_rms = 1.25e-4 + ((idx * 37) % 91) * 1.1e-6
        bw_gbs = 540.0 + ((idx * 19) % 47) * 0.9
        tflops = 56.2 + ((idx * 13) % 31) * 0.15
        sections.append(
            f"## Entry {idx:03d} — `{sub_name}` (visit {visit:02d}, layer {layer:02d}, pos {ctx_pos})\n"
            f"- Scope: {sub_desc}.\n"
            f"- Parity: GPU output vs FP64 CPU twin rel_rms={rel_rms:.6e}, row-invariance M=1 vs M=8 exact (0 ULP), "
            f"chunk-invariance 2048 vs 512 exact (0/288 state diffs).\n"
            f"- Throughput: memory bandwidth {bw_gbs:.1f} GB/s on decode, {tflops:.2f} TFLOPs on dense prefill; "
            f"resident buffer accounting matches preflight memory bill to the byte.\n"
            f"- Observation: verify that long-context positions past {ctx_pos} preserve numerical headroom under "
            f"both greedy decoding and speculative tree verification without altering committed K/V rows.\n\n"
        )
    question = (
        "In three concise bullet points, summarize the main architectural invariants verified across these entries."
    )
    return intro + "".join(sections) + question


def raw_text():
    """Deterministic Python source snippet tokenized raw without a chat template."""
    return (
        '#!/usr/bin/env python3\n'
        '"""Orthogonal block-128 Hadamard rotation and interval helpers (self-contained snippet)."""\n\n'
        'from __future__ import annotations\n'
        'import math\n'
        'from typing import List, Sequence, Tuple\n\n'
        'HAD_BLOCK = 128\n\n\n'
        'def fwht_inplace(vec: List[float]) -> None:\n'
        '    """Normalized fast Walsh-Hadamard transform on a power-of-two list in place."""\n'
        '    n = len(vec)\n'
        '    if n == 0 or (n & (n - 1)) != 0:\n'
        '        raise ValueError(f"length must be a power of two, got {n}")\n'
        '    h = 1\n'
        '    while h < n:\n'
        '        step = h * 2\n'
        '        for i in range(0, n, step):\n'
        '            for j in range(i, i + h):\n'
        '                u = vec[j]\n'
        '                v = vec[j + h]\n'
        '                vec[j] = u + v\n'
        '                vec[j + h] = u - v\n'
        '        h = step\n'
        '    scale = 1.0 / math.sqrt(n)\n'
        '    for i in range(n):\n'
        '        vec[i] *= scale\n\n\n'
        'def full_row_rotate(row: Sequence[float]) -> List[float]:\n'
        '    """Two-stage orthogonal full-row rotation: H_128 -> block-transpose P -> H_128."""\n'
        '    n = len(row)\n'
        '    if n % HAD_BLOCK != 0:\n'
        '        raise ValueError(f"width {n} must be divisible by {HAD_BLOCK}")\n'
        '    nb = n // HAD_BLOCK\n'
        '    buf = [float(x) for x in row]\n'
        '    for b in range(nb):\n'
        '        block = buf[b * HAD_BLOCK : (b + 1) * HAD_BLOCK]\n'
        '        fwht_inplace(block)\n'
        '        buf[b * HAD_BLOCK : (b + 1) * HAD_BLOCK] = block\n'
        '    # Stage-2 cross-block permutation preserves orthogonality across every 128-wide block.\n'
        '    perm = [0.0] * n\n'
        '    for b in range(nb):\n'
        '        for k in range(HAD_BLOCK):\n'
        '            dst = ((b + k) % nb) * HAD_BLOCK + k\n'
        '            perm[dst] = buf[b * HAD_BLOCK + k]\n'
    )


def user(content):
    return {"messages": [{"role": "user", "content": content}]}


def image_request(question):
    return user([{"type": "image"}, {"type": "text", "text": question}])


# name, kind, request, taps, images, what it covers
PROMPTS = [
    ("chat-code", "chat",
     user("Write a Python function merge_intervals(intervals) that merges overlapping closed intervals and "
          "returns them sorted by start. Include a short docstring and one example."),
     True, [], "code"),
    ("chat-prose", "chat",
     user("Explain in one short paragraph why the sea looks blue on a clear day."),
     True, [], "prose"),
    ("chat-maths", "chat",
     user("A train leaves at 09:40 and travels 285 km at an average speed of 76 km/h. At what time does it "
          "arrive? Show your working."),
     False, [], "maths"),
    ("chat-tool", "chat",
     {
         "tools": [WEATHER_TOOL],
         "messages": [
             {"role": "user", "content": "What is the weather in Thessaloniki right now, in Celsius?"},
             {"role": "assistant", "content": "", "tool_calls": [{
                 "id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": {"city": "Thessaloniki", "unit": "celsius"}},
             }]},
             {"role": "tool", "tool_call_id": "call_1",
              "content": "{\"city\":\"Thessaloniki\",\"temperature\":14,\"condition\":\"light rain\",\"humidity\":82}"},
         ],
     },
     False, [], "a tool-call turn: tools declared, the model's call, the tool's answer; the model continues"),
    ("chat-long", "chat", None, False, [],
     "long context: crosses the 1,024-token sliding window and position 8,192 before the first recorded row"),
    ("chat-greek", "chat",
     user("Γράψε μια σύντομη παράγραφο για την ιστορία της Θεσσαλονίκης και για το γιατί το λιμάνι της "
          "ήταν σημαντικό."),
     False, [], "non-English (Greek)"),
    ("raw-code", "raw", None, False, [], "raw code, no template"),
    ("img-digits", "chat",
     image_request("What number is written in this image? Answer with the number only."),
     False, ["img-digits.png"], "vision canary: the digits 437; 230 x 97 px, neither side a multiple of 40"),
    ("img-blocks", "chat",
     image_request("List the colours of the four blocks in this image, from top left to bottom right."),
     False, ["img-blocks.png"], "colour blocks; RGBA PNG with transparent and half-transparent pixels"),
    ("img-chart", "chat",
     image_request("This bar chart has four bars. Which bar is the tallest, and what value is written above it?"),
     False, ["img-chart.png"], "a simple bar chart with value labels"),
]


def dump(obj):
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def png_facts(data):
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    return width, height, data[25] == 6


def build(out_dir=OUT_DIR, out_json=OUT_JSON):
    out_dir = Path(out_dir)
    out_json = Path(out_json)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = ei_images.write_all(out_dir)
    entries = []
    rel_prefix = out_dir.name
    for name, kind, request, taps, image_files, what in PROMPTS:
        if name == "chat-long":
            request = user(long_text())
        elif name == "raw-code":
            request = {"text": raw_text()}
        data = dump(request)
        (out_dir / f"{name}.json").write_bytes(data)
        entry = {
            "name": name,
            "kind": kind,
            "covers": what,
            "request": f"{rel_prefix}/{name}.json",
            "sha256": sha256(data),
            "new_tokens": NEW_TOKENS,
            "logit_rows": NEW_TOKENS,
            "taps": taps,
            "images": [],
        }
        for f in image_files:
            w, h, alpha = png_facts(images[f])
            entry["images"].append(
                {"file": f"{rel_prefix}/{f}", "sha256": sha256(images[f]), "width": w, "height": h, "alpha": alpha}
            )
        entries.append(entry)
    manifest = {
        "schema": "hivengine-prompts-ei-v1",
        "note": (
            "Inkling 2 Mini ei-v1 prompt set, built by tools/ei_prompts.py. Chat requests are rendered by the "
            "model's own chat_template.jinja at capture time (default effort 0.9, no generation prompt: the "
            "template has none); raw text is tokenized as is. new_tokens caps the reference's greedy "
            "continuation, which is also the teacher-forced sequence; logit_rows rows are recorded. taps: the "
            "four drafter taps are captured for that prompt. Every request file and image is pinned by the "
            "SHA-256 of its bytes; images are synthetic (tools/ei_images.py)."
        ),
        "prompts": entries,
    }
    out_json.write_bytes(dump(manifest))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    args = ap.parse_args()
    m = build(args.out_dir, args.out_json)
    for p in m["prompts"]:
        print(f"{p['name']:<11} {p['kind']:<4} {p['sha256'][:12]} images {len(p['images'])} taps {p['taps']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
