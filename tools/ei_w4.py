#!/usr/bin/env python3
"""Window W4 harness for Inkling 2 DFlash2: drafter identity, acceptance, and speed.

Talks to a running `hivengine --serve` instance (local HTTP) over `/v1/chat/completions` and `/metrics`:
  1. Identity (§9.4, EI-D8): canary, code, and prose prompts at fixed seeds (greedy AND sampled T=1.0),
     each sent with `enable_drafter: true` and `enable_drafter: false`. Asserts byte-identical
     `content`, `reasoning_content`, `finish_reason`, and `completion_tokens`.
  2. Acceptance & speed (§11, §14, U8): code, prose, math, and canary prompts with `drafter=on` vs
     `drafter=off` (unique prefixes per run so no prefix reuse interferes). Reports per-prompt
     `draft_n`, `draft_accepted_n`, acceptance rate (`accepted / drafted`), mean tokens per round,
     client-side decode tok/s, ratio `on / off`, and `/metrics` `vllm:spec_decode_*` deltas.
     Flags any prompt whose mean accepted+1 per round falls below 0.90 × card (3.90 prose, 4.80 code/math).

Standard library only. Never logs prompt text or API keys.
"""
import argparse
import json
import os
import secrets
import statistics
import sys
import time
import urllib.error
import urllib.request

PROMPTS = {
    "canary": "What is 19 * 23? Reply with just the number.",
    "code": "Write a Python LRU cache class with get and put in O(1), no imports beyond collections. Code only.",
    "prose": "Write a 250-word short story about a lighthouse keeper who finds a message in a bottle.",
    "math": "Prove that there are infinitely many prime numbers of the form 4k + 3. Be concise and clear.",
}

CARD_TOKENS_PER_ROUND = {
    "prose": 3.90,
    "code": 4.80,
    "math": 4.80,
}


def http_req(base_url, path, key, body=None, timeout=600):
    url = base_url.rstrip("/") + path
    headers = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        elapsed = time.monotonic() - t0
        return resp.status, dict(resp.headers), raw, elapsed


def parse_spec_metrics(metrics_text):
    out = {}
    for line in metrics_text.splitlines():
        if line.startswith("vllm:spec_decode_"):
            k, v = line.split(" ", 1)
            out[k] = float(v)
    return out


def stream_chat(base_url, model, key, prompt_text, *, max_tokens, temperature, seed, enable_drafter, effort=None):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_drafter": enable_drafter,
    }
    if temperature > 0:
        body["top_p"] = 0.95
        body["top_k"] = 20
    if effort is not None:
        body["reasoning_effort"] = effort
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    t_start = time.monotonic()
    t_first = None
    t_last = None
    content = []
    reasoning = []
    finish_reason = None
    usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if "usage" in chunk and chunk["usage"]:
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if c or r:
                    now = time.monotonic()
                    if t_first is None:
                        t_first = now
                    t_last = now
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
                fr = choices[0].get("finish_reason")
                if fr is not None:
                    finish_reason = fr
    t_end = time.monotonic()
    ct = (usage or {}).get("completion_tokens", 0)
    timings = (usage or {}).get("timings") or {}
    decode_tps = (ct - 1) / (t_last - t_first) if (ct >= 2 and t_first and t_last and t_last > t_first) else 0.0
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "finish_reason": finish_reason,
        "prompt_tokens": (usage or {}).get("prompt_tokens", 0),
        "completion_tokens": ct,
        "draft_n": timings.get("draft_n", 0),
        "draft_accepted_n": timings.get("draft_accepted_n", 0),
        "predicted_ms": timings.get("predicted_ms", 0.0),
        "ttft_s": (t_first - t_start) if t_first else (t_end - t_start),
        "decode_tps": decode_tps,
        "wall_s": t_end - t_start,
    }


def main():
    ap = argparse.ArgumentParser(description="Inkling 2 Window W4: drafter identity, acceptance, speed.")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--key-env", default="")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--id-tokens", type=int, default=64)
    ap.add_argument("--temps", default="0.0,1.0", help="Comma-separated bench temperatures (e.g. 0.0,1.0)")
    ap.add_argument("--jsonl", default="")
    args = ap.parse_args()

    key = os.environ.get(args.key_env, "") if args.key_env else ""
    if args.model == "auto":
        _, _, raw_models, _ = http_req(args.base_url, "/v1/models", key)
        args.model = json.loads(raw_models)["data"][0]["id"]
    records = []

    def emit(rec):
        records.append(rec)
        if args.jsonl:
            with open(args.jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    # 1. Identity check (§9.4): greedy + sampled at fixed seeds, drafter on vs off.
    print("=== W4 Step 1: §9.4 identity (drafter=on vs drafter=off, same seed) ===")
    id_ok = True
    for name, temp, seed, effort in [
        ("canary", 0.0, 1, "none"),
        ("code", 0.0, 7, "none"),
        ("prose", 1.0, 42, "none"),
    ]:
        prefix = f"[w4-id {secrets.token_hex(6)}] "
        text = prefix + PROMPTS[name]
        on = stream_chat(
            args.base_url, args.model, key, text,
            max_tokens=args.id_tokens, temperature=temp, seed=seed, enable_drafter=True, effort=effort,
        )
        off = stream_chat(
            args.base_url, args.model, key, text,
            max_tokens=args.id_tokens, temperature=temp, seed=seed, enable_drafter=False, effort=effort,
        )
        same = (
            on["content"] == off["content"]
            and on["reasoning"] == off["reasoning"]
            and on["finish_reason"] == off["finish_reason"]
            and on["completion_tokens"] == off["completion_tokens"]
        )
        drafted_ok = (on["draft_n"] > 0) if name != "canary" else True
        if not same or not drafted_ok:
            id_ok = False
        canary_pass = ("437" in on["content"]) if name == "canary" else True
        if not canary_pass:
            id_ok = False
        verdict = "PASS" if (same and canary_pass and drafted_ok) else "FAIL"
        print(
            f"IDENTITY {verdict}: prompt={name} temp={temp} seed={seed} tokens={on['completion_tokens']} "
            f"draft_n={on['draft_n']} accepted={on['draft_accepted_n']} "
            f"family=inkling2 drafter=on kv=16 images=0"
        )
        emit({
            "phase": "identity",
            "prompt": name,
            "temp": temp,
            "seed": seed,
            "verdict": verdict,
            "tokens": on["completion_tokens"],
            "draft_n": on["draft_n"],
            "draft_accepted_n": on["draft_accepted_n"],
            "canary_pass": canary_pass,
        })

    if not id_ok:
        print("W4 IDENTITY FAILED", file=sys.stderr)
        return 1
    print("W4 IDENTITY PASS")

    # 2. Acceptance and speed (code, prose, math): drafter on vs off at each temperature.
    temps = [float(t.strip()) for t in args.temps.split(",") if t.strip()]
    for temp in temps:
        print(f"\n=== W4 Step 2 (T={temp:.1f}): acceptance and speed (unique prefix per run) ===")
        for name in ("code", "prose", "math"):
            on_tps, off_tps = [], []
            on_acc_rates, on_tok_per_round = [], []
            for r in range(args.runs):
                prefix_on = f"[w4-on {secrets.token_hex(6)}] "
                _, _, m_before, _ = http_req(args.base_url, "/metrics", key)
                mb = parse_spec_metrics(m_before)
                res_on = stream_chat(
                    args.base_url, args.model, key, prefix_on + PROMPTS[name],
                    max_tokens=args.max_tokens, temperature=temp, seed=100 + r, enable_drafter=True, effort="none",
                )
                _, _, m_after, _ = http_req(args.base_url, "/metrics", key)
                ma = parse_spec_metrics(m_after)
                d_rounds = ma.get("vllm:spec_decode_num_drafts_total", 0.0) - mb.get("vllm:spec_decode_num_drafts_total", 0.0)
                d_drafted = res_on["draft_n"]
                d_acc = res_on["draft_accepted_n"]
                acc_rate = (d_acc / d_drafted) if d_drafted > 0 else 0.0
                tok_per_round = (1.0 + d_acc / d_rounds) if d_rounds > 0 else 1.0
                on_tps.append(res_on["decode_tps"])
                on_acc_rates.append(acc_rate)
                on_tok_per_round.append(tok_per_round)

                prefix_off = f"[w4-off {secrets.token_hex(6)}] "
                res_off = stream_chat(
                    args.base_url, args.model, key, prefix_off + PROMPTS[name],
                    max_tokens=args.max_tokens, temperature=temp, seed=100 + r, enable_drafter=False, effort="none",
                )
                off_tps.append(res_off["decode_tps"])
                emit({
                    "phase": "bench",
                    "temp": temp,
                    "prompt": name,
                    "run": r,
                    "on_tps": res_on["decode_tps"],
                    "off_tps": res_off["decode_tps"],
                    "rounds": d_rounds,
                    "draft_n": d_drafted,
                    "draft_accepted_n": d_acc,
                    "acc_rate": acc_rate,
                    "tok_per_round": tok_per_round,
                })

            med_on = statistics.median(on_tps)
            med_off = statistics.median(off_tps)
            speedup = (med_on / med_off) if med_off > 0 else 0.0
            med_acc = statistics.median(on_acc_rates)
            med_tpr = statistics.median(on_tok_per_round)
            card = CARD_TOKENS_PER_ROUND[name]
            flag = "FLAG(<0.90x card)" if med_tpr < 0.90 * card else "OK"
            print(
                f"W4 T={temp:.1f} {name:5s}: on={med_on:5.1f} tok/s  off={med_off:5.1f} tok/s  speedup={speedup:.2f}x  "
                f"acc={med_acc*100:4.1f}%  tok/round={med_tpr:.2f} (card {card:.2f}, {flag})  "
                f"family=inkling2 drafter=on kv=16 images=0"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
