#!/usr/bin/env python3
"""The `ei-v1` reference capture for Inkling 2 Mini.

Run BY HAND with the Inkling venv:

    ~/inkling2-test/.venv/bin/python tools/inkling_capture.py \
        --model /path/to/thinkingmachines/Inkling-2-Mini [--out ~/hivengine-data/captures/ei-v1]

Two modes that load NO weights:

    --dry-run        the tokenizer only: renders every prompt through the model's chat template and prints its
                     token count (and image token count); checks the long prompt crosses 8,192.
    --selftest OUT   writes a tiny capture of the same layout from synthetic numbers, standard library only
                     (Python 3.9+, no mlx). The test `ei_capture_selftest_round_trips` reads it back through
                     `hrnax-eval`'s reader.

What a capture run does: loads the ORIGINAL checkpoint (NVFP4/MXFP8 experts, BF16 elsewhere) read-only through
mlx-lm's own `inkling2` classes (`mlx_lm.load`, `jundot/mlx-lm@0c4c991922`; `mtp.safetensors` is not matched by
its `model*.safetensors` glob, so it is never read), then for each prompt of fixtures/prompts/ei-v1.json:

  1. renders it with the tokenizer's chat template (chat) or takes the text as is (raw), tokenizes it without
     added specials; for an image prompt, decodes the PNG with the reference's `Processor.load_image`
     (alpha composited on its checkerboard), expands the placeholder with `Processor`, and encodes the image;
  2. prefills in chunks of 2,048 rows (mlx-lm's own prefill step), then decodes greedily one row at a time,
     argmax of the raw (soft-capped, 200,058-wide) logits, ties to the lowest id, until EOS 200006 or 128
     tokens. That continuation is the teacher-forced sequence the engine is compared on;
  3. records the FP32 logits row behind each decision, and for `taps` prompts the four drafter taps of EVERY
     row fed (prompt and continuation; the last continuation token is fed once more for its taps only).

Output under OUT (never in the repo; nothing here is committed):

  OUT/text/    an `hrnax-eval` capture (`hivengine-capture-v1`) of the seven text prompts, vision false
  OUT/image/   the same format for the three image prompts, vision true
  OUT/extra/   extra.json and, per prompt, `taps.bf16` [T][4][2304] (tap order 5, 23, 41, 48: the stream
               entering visits 5, 23 and 41, and the output after the final norm; BF16 bit patterns) and
               `image_rows.f32` [N][2304] (the vision tower's rows for the image tokens, in order)

Each of the three folders is written as `<folder>.partial` and renamed when complete; the manifest is written
last. The tool prints names, counts, sizes and timings only: never prompt text, never image bytes.
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "./Inkling-2-Mini"
DEFAULT_PROMPTS = ROOT / "fixtures" / "prompts" / "ei-v1.json"
DEFAULT_OUT = Path.home() / "hivengine-data" / "captures" / "ei-v1"

SCHEMA = "hivengine-capture-v1"
EXTRA_SCHEMA = "hivengine-ei-extra-v1"
REFERENCE_COMMIT = "0c4c991922"
REFERENCE_SOURCES = [
    "checkpoint.py", "config.py", "kernels.py", "layers.py", "model.py", "processor.py", "vision.py",
]

EOS = 200006
IMAGE_TOKEN_ID = 200054
TAP_VISITS = [5, 23, 41]  # plus 48: the output after the final norm
TAP_IDS = TAP_VISITS + [48]
CHUNK = 2048
LOG_SCALING_FLOOR = 8192
SLIDING_WINDOW = 1024
MIN_FREE_DISK = 4 << 30  # the capture is about 1.1 GB


# ----------------------------------------------------------------------------------------------------------
# The writer: `hrnax-eval`'s CaptureWriter, in Python (crates/hrnax-eval/src/capture.rs). Arrays are passed as
# little-endian bytes, so the same code serves the standard-library selftest and the numpy run.
# ----------------------------------------------------------------------------------------------------------


def u32_bytes(values):
    return struct.pack("<%dI" % len(values), *values)


def f32_bytes(values):
    return struct.pack("<%df" % len(values), *values)


def u16_bytes(values):
    return struct.pack("<%dH" % len(values), *values)


def staging(root):
    return root.with_name(root.name + ".partial")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


class CaptureWriter:
    """Writes `<root>.partial/prompts/<name>/{prompt.txt, ids.u32, gen.u32, logits.f32}`; `finish` checks the
    sizes against the manifest, writes `manifest.json` last and renames the folder to `<root>`."""

    def __init__(self, root):
        self.root = Path(root)
        self.stage = staging(self.root)
        if self.root.exists():
            raise SystemExit(f"capture {self.root} already exists")
        if self.stage.exists():
            raise SystemExit(f"staging folder {self.stage} exists: an earlier run did not finish; remove it")
        (self.stage / "prompts").mkdir(parents=True)
        self.tally = {}

    def _dir(self, name):
        return self.stage / "prompts" / name

    def begin_prompt(self, name):
        if name in self.tally:
            raise SystemExit(f"prompt {name} begun twice")
        self._dir(name).mkdir()
        self.tally[name] = {"ids": 0, "gen": 0, "rows": 0, "width": 0}

    def write_prompt_text(self, name, text):
        (self._dir(name) / "prompt.txt").write_bytes(text.encode("utf-8"))

    def write_ids(self, name, ids):
        (self._dir(name) / "ids.u32").write_bytes(u32_bytes(ids))
        self.tally[name]["ids"] = len(ids)

    def append_gen(self, name, token):
        with open(self._dir(name) / "gen.u32", "ab") as f:
            f.write(u32_bytes([token]))
        self.tally[name]["gen"] += 1

    def append_logits_row(self, name, row_bytes, width):
        t = self.tally[name]
        if len(row_bytes) != 4 * width or (t["width"] and t["width"] != width):
            raise SystemExit(f"prompt {name}: logits row of {len(row_bytes)} B does not fit width {width}")
        t["width"] = width
        with open(self._dir(name) / "logits.f32", "ab") as f:
            f.write(row_bytes)
        t["rows"] += 1

    def finish(self, manifest):
        for p in manifest["prompts"]:
            t = self.tally.get(p["name"])
            k = min(p["generated"], p["logits_rows"])
            want = {
                "ids.u32": p["prompt_tokens"] * 4,
                "gen.u32": p["generated"] * 4,
                "logits.f32": k * manifest["geometry"]["vocab"] * 4,
            }
            if t is None or t["ids"] != p["prompt_tokens"] or t["gen"] != p["generated"] or t["rows"] != k:
                raise SystemExit(f"prompt {p['name']}: what was written does not match the manifest")
            for f, size in want.items():
                got = (self._dir(p["name"]) / f).stat().st_size
                if got != size:
                    raise SystemExit(f"prompt {p['name']}: {f} is {got} B, the manifest says {size}")
        if sorted(self.tally) != sorted(p["name"] for p in manifest["prompts"]):
            raise SystemExit("the manifest's prompts are not the prompts written")
        write_json(self.stage / "manifest.json", manifest)
        os.rename(self.stage, self.root)


class ExtraWriter:
    """`<root>.partial/extra.json` and `<name>/{taps.bf16, image_rows.f32}`, renamed when complete."""

    def __init__(self, root, hidden):
        self.root = Path(root)
        self.stage = staging(self.root)
        if self.root.exists() or self.stage.exists():
            raise SystemExit(f"{self.root} or its .partial already exists")
        self.stage.mkdir(parents=True)
        self.doc = {
            "schema": EXTRA_SCHEMA,
            "hidden": hidden,
            "taps": {"ids": TAP_IDS, "dtype": "bf16", "layout": "[rows][4][hidden]", "prompts": {}},
            "images": {"dtype": "f32", "layout": "[tokens][hidden]", "prompts": {}},
        }

    def _dir(self, name):
        d = self.stage / name
        d.mkdir(exist_ok=True)
        return d

    def append_taps(self, name, bits_bytes, rows):
        with open(self._dir(name) / "taps.bf16", "ab") as f:
            f.write(bits_bytes)
        rec = self.doc["taps"]["prompts"].setdefault(name, {"file": f"{name}/taps.bf16", "rows": 0})
        rec["rows"] += rows

    def write_image_rows(self, name, row_bytes, info):
        (self._dir(name) / "image_rows.f32").write_bytes(row_bytes)
        self.doc["images"]["prompts"][name] = dict(info, file=f"{name}/image_rows.f32")

    def finish(self, extra_fields):
        h = self.doc["hidden"]
        for name, rec in self.doc["taps"]["prompts"].items():
            size = (self.stage / rec["file"]).stat().st_size
            if size != rec["rows"] * len(TAP_IDS) * h * 2:
                raise SystemExit(f"taps of {name}: {size} B for {rec['rows']} rows")
        for name, rec in self.doc["images"]["prompts"].items():
            size = (self.stage / rec["file"]).stat().st_size
            if size != rec["tokens"] * h * 4:
                raise SystemExit(f"image rows of {name}: {size} B for {rec['tokens']} tokens")
        self.doc.update(extra_fields)
        self.doc["complete"] = True
        write_json(self.stage / "extra.json", self.doc)
        os.rename(self.stage, self.root)


def manifest_for(producer, pack, vision, geometry, records, effort):
    return {
        "schema": SCHEMA,
        "producer": producer,
        "pack": pack,
        "settings": {"latent_bits": 16, "drafter": False, "vision": vision, "chunk": CHUNK, "effort": effort},
        "geometry": geometry,
        "prompts": records,
        "walks": [],
        "complete": True,
    }


def prompt_record(name, kind, prompt_tokens, generated, logit_rows, stop):
    return {
        "name": name,
        "kind": kind,
        "prompt_tokens": prompt_tokens,
        "generated": generated,
        "logits_rows": logit_rows,
        "layers": False,
        "masked_changes": 0,
        "stop": stop,
        "cut_from": 0,
    }


def prepare_out(out):
    out = Path(out).expanduser()
    for sub in ("text", "image", "extra"):
        for p in (out / sub, staging(out / sub)):
            if p.exists():
                raise SystemExit(f"{p} already exists: refusing to overwrite a capture")
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    if free < MIN_FREE_DISK:
        raise SystemExit(f"only {free / 2**30:.1f} GiB free at {out}; the capture wants at least 4 GiB")
    return out


# ----------------------------------------------------------------------------------------------------------
# --selftest: the same writers on synthetic numbers (standard library only). The Rust test re-derives these
# values, so change them only together with crates/hrnax-eval/tests/ei_capture.rs.
# ----------------------------------------------------------------------------------------------------------

SELFTEST_GEOMETRY = {"vocab": 7, "hidden": 4, "streams": 1, "layers": 3, "experts": 4, "topk": 2}


def selftest_row(prompt_index, j, vocab):
    """Logits row j of prompt `prompt_index`: argmax at (j + prompt_index) % vocab, exact in FP32."""
    best = (j + prompt_index) % vocab
    return [10.0 if v == best else 0.25 * v - 0.5 * j for v in range(vocab)], best


def selftest(out):
    out = prepare_out(out)
    g = SELFTEST_GEOMETRY
    producer = {"engine": "mlx-lm", "version": "selftest", "commit": REFERENCE_COMMIT, "binary_sha256": "0" * 64}
    pack = {"name": "selftest", "config_sha256": "1" * 64}
    plans = {
        "text": [("t-chat", "chat", [1, 2, 3], 4, 3, "budget"), ("t-raw", "raw", [4, 5], 2, 2, "eos")],
        "image": [("i-chat", "chat", [1, IMAGE_TOKEN_ID % 7, 6], 3, 3, "budget")],
    }
    extra = ExtraWriter(out / "extra", g["hidden"])
    index = 0
    for sub, plan in plans.items():
        w = CaptureWriter(out / sub)
        records = []
        for name, kind, ids, n, rows, stop in plan:
            w.begin_prompt(name)
            w.write_prompt_text(name, f"selftest prompt {name}")
            w.write_ids(name, ids)
            for j in range(n):
                row, best = selftest_row(index, j, g["vocab"])
                w.append_gen(name, best)
                if j < rows:
                    w.append_logits_row(name, f32_bytes(row), g["vocab"])
            records.append(prompt_record(name, kind, len(ids), n, rows, stop))
            if name == "t-chat":
                fed = len(ids) + n
                bits = [(r * 16 + k) & 0xFFFF for r in range(fed) for k in range(len(TAP_IDS) * g["hidden"])]
                extra.append_taps(name, u16_bytes(bits), fed)
            if name == "i-chat":
                rows_f32 = [0.5 * k for k in range(2 * g["hidden"])]
                extra.write_image_rows(
                    name,
                    f32_bytes(rows_f32),
                    {"tokens": 2, "grid": [1, 2], "first_pos": 1, "width": 80, "height": 40,
                     "pixels_sha256": "2" * 64, "source_dtype": "bfloat16"},
                )
            index += 1
        w.finish(manifest_for(producer, pack, sub == "image", g, records, "0.9"))
    extra.finish({"producer": producer, "pack": pack})
    print(f"selftest capture written to {out}")
    return 0


# ----------------------------------------------------------------------------------------------------------
# The prompt set.
# ----------------------------------------------------------------------------------------------------------


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_prompt_set(path):
    path = Path(path)
    doc = json.loads(path.read_text())
    if doc.get("schema") != "hivengine-prompts-ei-v1":
        raise SystemExit(f"{path}: not an ei-v1 prompt set")
    base = path.parent
    prompts = []
    for p in doc["prompts"]:
        data = (base / p["request"]).read_bytes()
        if sha256_bytes(data) != p["sha256"]:
            raise SystemExit(f"prompt {p['name']}: request file does not match its SHA-256")
        images = []
        for im in p["images"]:
            blob = (base / im["file"]).read_bytes()
            if sha256_bytes(blob) != im["sha256"]:
                raise SystemExit(f"prompt {p['name']}: {im['file']} does not match its SHA-256")
            images.append(base / im["file"])
        prompts.append(dict(p, request_doc=json.loads(data), image_paths=images))
    return prompts


def render(tok, p):
    """The text that is tokenized: the model's chat template on the request, or the raw text."""
    req = p["request_doc"]
    if p["kind"] == "raw":
        return req["text"]
    kwargs = {"tokenize": False}
    if req.get("tools"):
        kwargs["tools"] = req["tools"]
    return tok.apply_chat_template(req["messages"], **kwargs)


def encode(tok, text):
    return list(tok.encode(text, add_special_tokens=False))


# ----------------------------------------------------------------------------------------------------------
# The reference run (mlx-lm). Everything below imports mlx lazily.
# ----------------------------------------------------------------------------------------------------------


def reference_dir():
    from mlx_lm.models.inkling2 import model as M

    return Path(M.__file__).parent


def producer_info():
    import mlx_lm

    d = reference_dir()
    joined = "".join(f"{s} {sha256_bytes((d / s).read_bytes())}\n" for s in REFERENCE_SOURCES)
    return {
        "engine": "mlx-lm",
        "version": mlx_lm.__version__,
        "commit": REFERENCE_COMMIT,
        # Not a binary: the SHA-256 of the lines "<file> <sha256>\n" of the reference's sources, sorted.
        "binary_sha256": sha256_bytes(joined.encode()),
    }


def to_bf16_bits(np, a):
    """FP32 values rounded to BF16 (nearest even) as uint16 bit patterns; exact for BF16-valued input."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


class Taps:
    """Hooks mlx-lm's DecoderLayer and TextModel calls: per forward, the stream entering visits 5, 23, 41 and the
    output after the final norm."""

    def __init__(self):
        self.on = False
        self.visit = -1
        self.got = {}

    def install(self):
        from mlx_lm.models.inkling2 import layers as L
        from mlx_lm.models.inkling2 import model as M

        taps = self
        o_layer = L.DecoderLayer.__call__

        def layer(self_, hidden_states, block_states, **k):
            taps.visit += 1
            if taps.on and taps.visit in TAP_VISITS:
                taps.got[taps.visit] = hidden_states
            return o_layer(self_, hidden_states, block_states, **k)

        L.DecoderLayer.__call__ = layer
        o_text = M.TextModel.__call__

        def text(self_, *a, **k):
            taps.visit = -1
            out = o_text(self_, *a, **k)
            if taps.on:
                taps.got[48] = out
            return out

        M.TextModel.__call__ = text

    def take(self, np, mx):
        """[rows][4][hidden] BF16 bits of the last forward."""
        if sorted(self.got) != sorted(TAP_IDS):
            raise SystemExit(f"taps: saw visits {sorted(self.got)}, want {TAP_IDS} (visit count {self.visit + 1})")
        parts = [np.array(self.got[i][0].astype(mx.float32)) for i in TAP_IDS]
        self.got = {}
        return to_bf16_bits(np, np.stack(parts, axis=1))


def capture(args):
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from mlx_lm.models.inkling2.processor import Processor

    prompts = load_prompt_set(args.prompts)
    out = prepare_out(args.out)
    model_dir = Path(args.model)
    config_bytes = (model_dir / "config.json").read_bytes()
    config = json.loads(config_bytes)

    t0 = time.time()
    model, tok = load(str(model_dir))
    load_s = time.time() - t0
    resident = mx.get_active_memory()
    print(f"loaded in {load_s:.1f} s, active memory {resident / 2**30:.2f} GiB", flush=True)

    text_cfg = config["text_config"]
    vocab = text_cfg["unpadded_vocab_size"]
    hidden = text_cfg["hidden_size"]
    geometry = {
        "vocab": vocab, "hidden": hidden, "streams": 1, "layers": text_cfg["num_hidden_layers"],
        "experts": text_cfg["n_routed_experts"], "topk": text_cfg["num_experts_per_tok"],
    }
    producer = producer_info()
    pack = {"name": "thinkingmachines/Inkling-2-Mini (original)", "config_sha256": sha256_bytes(config_bytes)}
    processor = Processor.from_config(config)
    taps = Taps()
    taps.install()

    writers = {"text": CaptureWriter(out / "text"), "image": CaptureWriter(out / "image")}
    extra = ExtraWriter(out / "extra", hidden)
    records = {"text": [], "image": []}
    summary = []

    for p in prompts:
        name = p["name"]
        sub = "image" if p["images"] else "text"
        w = writers[sub]
        t1 = time.time()
        text = render(tok, p)
        pixel_values, image_info = None, None
        if p["images"]:
            pixels = [processor.load_image(str(path)) for path in p["image_paths"]]
            text, extras = processor(text, images=pixels)
            pixel_values = extras["pixel_values"]
        ids = encode(tok, text)
        if p["images"]:
            positions = [i for i, t in enumerate(ids) if t == IMAGE_TOKEN_ID]
            im = p["images"][0]
            rows, cols = -(-im["height"] // processor.block_size), -(-im["width"] // processor.block_size)
            if len(p["images"]) != 1 or positions != list(range(positions[0], positions[0] + rows * cols)):
                raise SystemExit(f"prompt {name}: image placeholders are not one run of {rows}x{cols}")
            image_rows = model.encode_image(pixel_values)
            mx.eval(image_rows)
            source_dtype = str(image_rows.dtype)
            rows_np = np.array(image_rows.astype(mx.float32))
            if rows_np.shape != (rows * cols, hidden) or not np.isfinite(rows_np).all():
                raise SystemExit(f"prompt {name}: image rows {rows_np.shape} not finite or not {rows * cols} rows")
            image_info = {
                "tokens": rows * cols, "grid": [rows, cols], "first_pos": positions[0],
                "width": im["width"], "height": im["height"],
                "pixels_sha256": sha256_bytes(np.ascontiguousarray(pixels[0]).tobytes()),
                "source_dtype": source_dtype,
            }
            extra.write_image_rows(name, rows_np.astype("<f4").tobytes(), image_info)
            emb = model.embed_inputs(mx.array([ids]), pixel_values=pixel_values)
        else:
            emb = model.model.language_model.embed(mx.array([ids]))

        w.begin_prompt(name)
        w.write_prompt_text(name, text)
        w.write_ids(name, ids)
        taps.on = bool(p["taps"])
        cache = model.make_cache()
        logits = None
        for s in range(0, len(ids), CHUNK):
            e = min(len(ids), s + CHUNK)
            logits = model(mx.array([ids[s:e]]), cache=cache, input_embeddings=emb[:, s:e])
            mx.eval(logits)
            if taps.on:
                bits = taps.take(np, mx)
                extra.append_taps(name, bits.astype("<u2").tobytes(), e - s)
        n, stop = p["new_tokens"], "budget"
        generated = 0
        row = np.array(logits[0, -1])
        del emb
        for j in range(n):
            if row.shape != (vocab,) or not np.isfinite(row).all():
                raise SystemExit(f"prompt {name}: row {j} is not finite or not {vocab} wide")
            token = int(np.argmax(row))  # the first of equal maxima, as hrnax-eval's argmax
            w.append_gen(name, token)
            if j < p["logit_rows"]:
                w.append_logits_row(name, row.astype("<f4").tobytes(), vocab)
            generated += 1
            last = j == n - 1 or token == EOS
            if last and not taps.on:
                if token == EOS:
                    stop = "eos"
                break
            logits = model(mx.array([[token]]), cache=cache)
            mx.eval(logits)
            if taps.on:
                extra.append_taps(name, taps.take(np, mx).astype("<u2").tobytes(), 1)
            if last:
                if token == EOS:
                    stop = "eos"
                break
            row = np.array(logits[0, -1])
        taps.on = False
        records[sub].append(prompt_record(name, p["kind"], len(ids), generated, p["logit_rows"], stop))
        dt = time.time() - t1
        line = f"{name:<11} prompt {len(ids):>5} tok  gen {generated:>3} ({stop})  {dt:6.1f} s"
        if image_info:
            line += f"  image {image_info['grid'][0]}x{image_info['grid'][1]} at {image_info['first_pos']}"
        print(line, flush=True)
        summary.append({"name": name, "prompt_tokens": len(ids), "generated": generated, "stop": stop, "seconds": dt})
        del cache, logits
        mx.clear_cache()

    for sub in ("text", "image"):
        writers[sub].finish(manifest_for(producer, pack, sub == "image", geometry, records[sub], "0.9"))
    peak = mx.get_peak_memory()
    extra.finish({
        "producer": producer, "pack": pack,
        "run": {
            "load_seconds": load_s, "active_after_load_gib": resident / 2**30, "peak_gib": peak / 2**30,
            "device": str(mx.default_device()), "mlx": mx.__version__, "prompts": summary,
            "loaded_directly": True,
        },
    })
    print(f"done: peak memory {peak / 2**30:.2f} GiB, wrote {out}", flush=True)
    return 0


def dry_run(args):
    from mlx_lm.utils import load_tokenizer

    prompts = load_prompt_set(args.prompts)
    model_dir = Path(args.model)
    config = json.loads((model_dir / "config.json").read_text())
    tok = load_tokenizer(model_dir)
    block = config["vision_config"]["native_patch_size"] * config["vision_config"]["adapter_merge_size"]
    ok = True
    for p in prompts:
        ids = encode(tok, render(tok, p))
        n = len(ids)
        line = f"{p['name']:<11} {p['kind']:<4} {n:>5} tok"
        for im in p["images"]:
            t = -(-im["height"] // block) * -(-im["width"] // block)
            line += f"  image {im['width']}x{im['height']} -> {t} tok ({n - 1 + t} after expansion)"
            if ids.count(IMAGE_TOKEN_ID) != 1:
                line += "  PLACEHOLDER NOT ONE TOKEN"
                ok = False
        if p["name"] == "chat-long":
            crosses = n > LOG_SCALING_FLOOR and n > SLIDING_WINDOW
            line += "  crosses 1,024 and 8,192: " + ("yes" if crosses else "NO")
            ok &= crosses
        print(line)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="tokenizer only: token counts, no weights")
    mode.add_argument("--selftest", metavar="OUT", help="tiny synthetic capture, standard library only")
    args = ap.parse_args()
    if args.selftest:
        return selftest(args.selftest)
    if args.dry_run:
        return dry_run(args)
    return capture(args)


if __name__ == "__main__":
    sys.exit(main())
