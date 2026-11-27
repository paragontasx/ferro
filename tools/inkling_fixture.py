#!/usr/bin/env python3
"""Tiny Inkling 2 text fixtures from the mlx-lm reference (tiny text model, random weights).

Run BY HAND, never by tests:

    ~/inkling2-test/.venv/bin/python tools/inkling_fixture.py [--out fixtures/inkling2]

It builds a TINY model with seeded RANDOM weights through the mlx-lm `inkling2` classes
(`jundot/mlx-lm@0c4c991922`, read, not copied) and records every intermediate of plan §5.2-§5.6 for two
prompts, once token by token and once as one chunk. Nothing real is read: no checkpoint, no pack, nothing
under /opt. The weights are written in the CHECKPOINT's names and layouts (`model.llm.*`, convs `(C, 1, 4)`,
per-expert `gate_proj` / `up_proj` / `down_proj` plain layout) and go through mlx-lm's own `sanitize`,
so the renames, the conv transpose, the query index shift and the message reorder are the reference's.

The structure keeps the real one at a small size: hidden 128, 8 layers, block 2, loop core 2..6 run 3 times
(16 visits: prelude v0-v1, passes v2-v5 / v6-v9 / v10-v13, tail v14-v15), full layers 1, 5, 7 (the last layer
of a block, as 5, 11, 17, 23 are), sliding window 6 < relative extent 10 < prompt A (14 tokens), tau active
from position 4, 8 experts with top 2, vocabulary 256 cut to 250. The soft caps and clips are set low so that
each is active on these random weights.

Output (all committed; random weights only):
  inkling2_tiny.json                  config, prompts, seed, source hashes, file hashes, key convention
  inkling2_tiny_weights.safetensors   checkpoint-named weights (BF16 where the checkpoint is BF16, else F32)
  inkling2_tiny_trace.safetensors     `<prompt>.<mode>.<ctx>.<name>` F32 (I32 for expert ids)

Trace keys: prompt `a` | `b`; mode `chunk` | `token`; ctx `v<visit>` or `top`; name is the mlx-lm module
path below `layers.N.` (or below `language_model.`), e.g. `self_attn.q_proj`, with `.in` for a recorded
input, plus `x`, `out`, `r`, `kv.k`, `kv.v`, `self_attn.q` (after tau), `self_attn.o` (before the gate),
`mlp.gate.idx` / `mlp.gate.w`, `message_input`, `tail.<0..3>` (the conv tails after the prompt), `logits`.
Every per-token tensor has the token axis first; token mode concatenates the steps on it. A module called
more than once in a visit (the sliding norm with messages) is stacked on the axis before the last.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

import mlx_lm
from mlx_lm.models.inkling2 import layers as L
from mlx_lm.models.inkling2 import model as M
from mlx_lm.models.inkling2.config import ModelArgs

SEED = 20261124

TEXT = {
    "hidden_size": 128,
    "num_hidden_layers": 8,
    "vocab_size": 256,
    "unpadded_vocab_size": 250,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "swa_num_attention_heads": 6,
    "swa_num_key_value_heads": 2,
    "swa_head_dim": 16,
    "sliding_window_size": 6,
    "local_layer_ids": [0, 2, 3, 4, 6],
    "d_rel": 8,
    "rel_extent": 10,
    "log_scaling_n_floor": 4,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "qk_l2_clip_threshold": 3.0,
    "rel_l2_clip_threshold": 2.0,
    "sconv_kernel_size": 4,
    "n_layers_per_attn_res_block": 2,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "intermediate_size": 32,
    "mlp_gate_softcap": 1.5,
    "mlp_up_softcap": 3.0,
    "route_scale": 2.5,
    "final_logit_softcapping": 5.0,
    "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 16},
}

PROMPTS = {
    # Lengths chosen to cross the window (6), the relative extent (10, prompt a only) and tau's floor (4).
    "a": [3, 17, 200, 41, 5, 99, 128, 7, 64, 249, 12, 180, 33, 77],
    "b": [11, 240, 2, 150, 90, 61, 8, 199, 45],
}

REFERENCE = Path(L.__file__).parent
SOURCES = ["model.py", "layers.py", "checkpoint.py", "config.py"]


class Rng:
    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def normal(self, shape, std):
        return (self.g.standard_normal(shape) * std).astype(np.float32)

    def uniform(self, shape, lo, hi):
        return self.g.uniform(lo, hi, shape).astype(np.float32)


def bf16_round(a: np.ndarray) -> np.ndarray:
    """`a` rounded to BF16 (nearest even), held as F32."""
    u = a.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def make_weights(rng: Rng):
    """Checkpoint-named weights: name -> (array F32, stored dtype 'BF16' | 'F32')."""
    t = TEXT
    D, V = t["hidden_size"], t["vocab_size"]
    Hq, Hkv, hd, dr = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"], t["d_rel"]
    K, E, I = t["sconv_kernel_size"], t["n_routed_experts"], t["intermediate_size"]
    rank = t["loop_config"]["gate_rank"]
    core = range(t["loop_config"]["core_start"], t["loop_config"]["core_end"])
    full = [i for i in range(t["num_hidden_layers"]) if i not in t["local_layer_ids"]]
    w = {}

    def bf(name, a):
        w[name] = (bf16_round(a), "BF16")

    def f32(name, a):
        w[name] = (a.astype(np.float32), "F32")

    def norm_w():
        return 1.0 + rng.normal((D,), 0.15)

    lin = 1.0 / math.sqrt(D)
    bf("model.llm.embed.weight", rng.normal((V, D), 1.0))
    bf("model.llm.embed_norm.weight", norm_w())
    bf("model.llm.norm.weight", norm_w())
    bf("model.llm.unembed.weight", rng.normal((V, D), 2.0 * lin))
    for i in range(t["num_hidden_layers"] - 1):
        shape = (3, D) if (i + 1) in full else (D,)
        f32(f"model.llm.attn_res.attn_queries.{i}", rng.normal(shape, 0.5))
    for i in range(t["num_hidden_layers"]):
        f32(f"model.llm.attn_res.mlp_queries.{i}", rng.normal((D,), 0.5))
    f32("model.llm.attn_res.output_query", rng.normal((D,), 0.5))
    f32("model.llm.middle_cycle_cross_pass_queries", rng.normal((2 * len(core), D), 0.5))
    f32("model.llm.middle_cycle_cross_pass_kv_queries", rng.normal((2 * len(core), D), 0.5))
    for l in range(t["num_hidden_layers"]):
        p = f"model.llm.layers.{l}."
        sliding = l in t["local_layer_ids"]
        R = t["sliding_window_size"] if sliding else t["rel_extent"]
        bf(p + "attn.wq_du.weight", rng.normal((Hq * hd, D), 1.5 * lin))
        bf(p + "attn.wk_dv.weight", rng.normal((Hkv * hd, D), 1.5 * lin))
        bf(p + "attn.wv_dv.weight", rng.normal((Hkv * hd, D), lin))
        bf(p + "attn.wr_du.weight", rng.normal((Hq * dr, D), 1.5 * lin))
        bf(p + "attn.wo_ud.weight", rng.normal((D, Hq * hd), 1.0 / math.sqrt(Hq * hd)))
        bf(p + "attn.gate_attn.weight", rng.normal((Hq * hd, D), 2.0 * lin))
        bf(p + "attn.attn_sink_proj.weight", rng.normal((Hq, D), 2.0 * lin))
        bf(p + "attn.q_l2_clip.scale", rng.uniform((Hq, hd), 0.4, 1.4))
        bf(p + "attn.rel_l2_clip.scale", rng.uniform((Hq, dr), 0.4, 1.4))
        bf(p + "attn.rel_logits_proj.proj", rng.normal((dr, R), 1.0))
        if sliding:
            bf(p + "attn.k_sconv.weight", rng.normal((Hkv * hd, 1, K), 0.6))
            bf(p + "attn.v_sconv.weight", rng.normal((Hkv * hd, 1, K), 0.6))
            bf(p + "attn_norm.weight", norm_w())
        else:
            for c in ("k", "v"):
                bf(p + f"attn.{c}_sconv.static_w", rng.normal((K, Hkv * hd), 0.6))
                bf(p + f"attn.{c}_sconv.weight_proj", rng.normal((Hkv * K, D), 0.5 * lin))
            for c in ("q", "k", "v"):
                bf(p + f"{c}_input_norm.weight", norm_w())
        bf(p + "attn_sconv.weight", rng.normal((D, 1, K), 0.6))
        bf(p + "mlp_sconv.weight", rng.normal((D, 1, K), 0.6))
        bf(p + "mlp_norm.weight", norm_w())
        bf(p + "mlp.gate.weight", rng.normal((E, D), 2.0 * lin))
        f32(p + "mlp.gate.bias", rng.normal((E,), 0.3))
        for e in range(E):
            bf(p + f"mlp.experts.{e}.gate_proj.weight", rng.normal((I, D), 2.5 * lin))
            bf(p + f"mlp.experts.{e}.up_proj.weight", rng.normal((I, D), 2.5 * lin))
            bf(p + f"mlp.experts.{e}.down_proj.weight", rng.normal((D, I), 1.0 / math.sqrt(I)))
        if l in core:
            for c in ("attn", "k", "v", "mlp"):
                bf(p + f"controllers.{c}.down_weight", rng.normal((rank, 2 * D), 1.0 / math.sqrt(2 * D)))
                bf(p + f"controllers.{c}.forget_weight", rng.normal((D, rank), 0.5 / math.sqrt(rank)))
                bf(p + f"controllers.{c}.gain_weight", rng.normal((D, rank), 0.5 / math.sqrt(rank)))
    return w


def build_model(weights):
    args = ModelArgs.from_dict({"model_type": "inkling2", "text_config": TEXT})
    model = M.Model(args)
    t = TEXT
    E = t["n_routed_experts"]
    ckpt, experts = {}, {}
    for name, (a, _) in weights.items():
        if ".mlp.experts." in name:
            experts[name] = a
        else:
            ckpt[name] = mx.array(a)
    sanitized = model.sanitize(ckpt)
    for l in range(t["num_hidden_layers"]):
        p = f"model.llm.layers.{l}.mlp.experts."
        g = np.stack([experts[p + f"{e}.gate_proj.weight"] for e in range(E)])
        u = np.stack([experts[p + f"{e}.up_proj.weight"] for e in range(E)])
        # mlx-lm's gate_up_proj alternates rows: gate row i at 2i, up row i at 2i + 1 (layers.py `Experts`).
        gu = np.empty((E, 2 * g.shape[1], g.shape[2]), np.float32)
        gu[:, 0::2], gu[:, 1::2] = g, u
        d = np.stack([experts[p + f"{e}.down_proj.weight"] for e in range(E)])
        q = f"model.language_model.layers.{l}.mlp.experts."
        sanitized[q + "gate_up_proj.weight"] = mx.array(gu)
        sanitized[q + "down_proj.weight"] = mx.array(d)
    model.load_weights(list(sanitized.items()), strict=True)
    mx.eval(model.parameters())
    return model


class Recorder:
    """Collects module outputs per (context, name) during one forward."""

    def __init__(self):
        self.ctx = "top"
        self.visit = -1
        self.pending = {}
        self.cur = {}
        self.roles = {}

    def begin_forward(self):
        self.ctx, self.visit, self.cur = "top", -1, {}

    def put(self, name, a, ctx=None):
        a = np.array(a)
        self.cur.setdefault((ctx or self.ctx, name), []).append(a)


REC = Recorder()


def squeeze_b(a):
    assert a.shape[0] == 1, a.shape
    return a[0]


def install_hooks(model):
    for path, mod in model.named_modules():
        if ".layers." in path:
            role = path.split(".layers.", 1)[1].split(".", 1)
            role = role[1] if len(role) == 2 else None
        else:
            role = path.replace("model.language_model.", "")
        if role:
            REC.roles[id(mod)] = role
    skip = ("_message_gate.down_proj", "_message_gate.forget_gate_proj", "_message_gate.message_gate_proj")

    def wrap(cls, record_in=False, out_index=None):
        orig = cls.__call__

        def call(self, *a, **k):
            out = orig(self, *a, **k)
            role = REC.roles.get(id(self))
            if role and not role.endswith(skip):
                o = out[out_index] if out_index is not None else out
                REC.put(role, squeeze_b(o))
                if record_in:
                    REC.put(role + ".in", squeeze_b(a[1] if isinstance(self, L.BlockAttentionResidual) else a[0]))
            return out

        cls.__call__ = call

    wrap(nn.Linear, record_in=False)
    wrap(nn.RMSNorm)
    wrap(L.ShortConvolution, out_index=0)
    wrap(L.DynamicShortConvolution, out_index=0)
    wrap(L.ScaledL2Clip)
    wrap(L.L2Clip)
    wrap(L.RelativeLogits, record_in=True)
    wrap(L.BlockAttentionResidual, record_in=True)
    wrap(L.MessageGate)
    wrap(L.SparseMoeBlock)

    o_router = L.TopKRouter.__call__

    def router(self, h):
        idx, wts = o_router(self, h)
        role = REC.roles[id(self)]
        REC.put(role + ".idx", squeeze_b(idx.astype(mx.int32)))
        REC.put(role + ".w", squeeze_b(wts))
        return idx, wts

    L.TopKRouter.__call__ = router

    o_msg = L.MessageInput.__call__

    def message(self, bank, i):
        out = o_msg(self, bank, i)
        # Computed in `_run_loop` just before its layer is called: kept for the next visit.
        REC.pending["message_input"] = squeeze_b(out)
        return out

    L.MessageInput.__call__ = message

    o_att = L.Attention._attention

    def attention(self, query, key, value, position_bias, sinks, cache):
        out = o_att(self, query, key, value, position_bias, sinks, cache)
        REC.put("self_attn.q", squeeze_b(query).transpose(1, 0, 2))
        REC.put("self_attn.o", squeeze_b(out))
        return out

    L.Attention._attention = attention

    o_layer = L.DecoderLayer.__call__

    def layer(self, hidden_states, block_states, **k):
        REC.visit += 1
        REC.ctx = f"v{REC.visit}"
        for name, a in REC.pending.items():
            REC.put(name, a)
        REC.pending = {}
        REC.put("x", squeeze_b(hidden_states))
        out = o_layer(self, hidden_states, block_states, **k)
        REC.put("out", squeeze_b(out[0]))
        return out

    L.DecoderLayer.__call__ = layer

    o_loop = M.TextModel._run_loop

    def run_loop(self, *a, **k):
        out = o_loop(self, *a, **k)
        REC.ctx = "top"
        return out

    M.TextModel._run_loop = run_loop


def wrap_caches(caches):
    for c in caches:
        kv = c[0]
        orig = kv.update_and_fetch

        def update(keys, values, orig=orig):
            REC.put("kv.k", squeeze_b(keys).transpose(1, 0, 2))
            REC.put("kv.v", squeeze_b(values).transpose(1, 0, 2))
            return orig(keys, values)

        kv.update_and_fetch = update
    return caches


def forward(model, ids, caches):
    REC.begin_forward()
    logits = model(mx.array([ids]), cache=caches)
    REC.put("logits", squeeze_b(logits), ctx="top")
    mx.eval(logits)
    rec = REC.cur
    # The residual entering the expert step's sum: out - post_mlp_convolution.
    for v in range(REC.visit + 1):
        out = rec[(f"v{v}", "out")][0]
        h = rec[(f"v{v}", "post_mlp_convolution")][0]
        rec[(f"v{v}", "r")] = [out - h]
    return rec


def assemble(rec):
    """(ctx, name) -> one array: a module called more than once is stacked on the axis before the last."""
    out = {}
    for key, arrs in rec.items():
        out[key] = arrs[0] if len(arrs) == 1 else np.stack(arrs, axis=-2)
    return out


def run_prompt(model, ids, mode):
    caches = wrap_caches(model.make_cache())
    if mode == "chunk":
        steps = [assemble(forward(model, ids, caches))]
    else:
        steps = [assemble(forward(model, [i], caches)) for i in ids]
    joined = {k: np.concatenate([s[k] for s in steps], axis=0) for k in steps[0]}
    for v, c in enumerate(caches):
        for i in range(4):
            joined[(f"v{v}", f"tail.{i}")] = squeeze_b(np.array(c[1][i]))
    return joined


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative_rms(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b**2)) + 1e-300))


def run_all(model):
    trace = {}
    for p, ids in PROMPTS.items():
        for mode in ("chunk", "token"):
            for (ctx, name), a in run_prompt(model, ids, mode).items():
                trace[f"{p}.{mode}.{ctx}.{name}"] = a
    return trace


def worst_pair(trace, pairs):
    worst, at = 0.0, None
    for k, a in trace.items():
        if k.endswith(".idx"):
            continue
        for frm, to in pairs:
            if frm in k:
                r = relative_rms(a, trace[k.replace(frm, to)])
                if r > worst:
                    worst, at = r, k
    return worst, at


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "fixtures" / "inkling2"))
    args = ap.parse_args()
    # The CPU device: mlx-lm then takes its reference paths (no Metal kernels).
    mx.set_default_device(mx.cpu)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    weights = make_weights(Rng(SEED))
    model = build_model(weights)
    install_hooks(model)

    trace = run_all(model)
    for k, a in trace.items():
        if k.endswith(".idx") and ".chunk." in k:
            b = trace[k.replace(".chunk.", ".token.")]
            assert (np.sort(a, -1) == np.sort(b, -1)).all(), f"routing differs chunk vs token: {k}"
    # The reference's own FP32 noise floor: chunk and token mode differ only in summation order. Over 16
    # visits of random weights it grows about 1.3x per visit (1.3e-5 at v15 on seed 20261124 with these scales; up to 2.4e-4 on other seeds), so a twin
    # computing in FP64 lands within that distance of this file, inside the 1e-4 bar of plan §11. (MLX's
    # float64 on the CPU is no way out: its rms_norm, exp, sigmoid, softmax and sdpa round as FP32.)
    spread, spread_at = worst_pair(trace, [(".chunk.", ".token.")])
    print(f"chunk vs token: worst relative RMS {spread:.3e} at {spread_at}")
    assert spread < 1e-4, spread

    wpath = out / "inkling2_tiny_weights.safetensors"
    tpath = out / "inkling2_tiny_trace.safetensors"
    mx.save_safetensors(
        str(wpath),
        {n: (mx.array(a).astype(mx.bfloat16) if d == "BF16" else mx.array(a)) for n, (a, d) in sorted(weights.items())},
    )
    mx.save_safetensors(
        str(tpath),
        {
            k: mx.array(a.astype(np.int32) if k.endswith(".idx") else a.astype(np.float32))
            for k, a in sorted(trace.items())
        },
    )
    meta = {
        "what": "tiny Inkling 2 text model, seeded random weights, mlx-lm reference trace",
        "generator": "tools/inkling_fixture.py",
        "seed": SEED,
        "mlx": mx.__version__,
        "mlx_lm": mlx_lm.__version__,
        "device": "cpu (mlx-lm reference paths), FP32 weights and activations as the reference casts them",
        "source_hashes": {s: sha256(REFERENCE / s) for s in SOURCES},
        "config": {"model_type": "inkling2_loop", "text_config": TEXT},
        "prompts": PROMPTS,
        "visits": 2 + 4 * 3 + 2,
        "files": {wpath.name: sha256(wpath), tpath.name: sha256(tpath)},
        "chunk_vs_token_worst_relative_rms": [spread, spread_at],
    }
    (out / "inkling2_tiny.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {wpath.name} ({wpath.stat().st_size} B), {tpath.name} ({tpath.stat().st_size} B), {len(trace)} keys")


if __name__ == "__main__":
    sys.exit(main())
