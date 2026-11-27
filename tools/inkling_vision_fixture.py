#!/usr/bin/env python3
"""Tiny Inkling 2 VISION fixtures from the mlx-lm reference (tiny vision tower, synthetic images).

Run BY HAND, never by tests:

    ~/inkling2-test/.venv/bin/python -I tools/inkling_vision_fixture.py [--out fixtures/inkling2/vision]

Two parts, both from the mlx-lm `inkling2` sources (`jundot/mlx-lm@0c4c991922`, MIT, (c) Apple; imported, not
copied):

1. Images. Synthetic images (gradients, noise, shapes; drawn here with numpy, nothing third-party) are encoded
   as PNG (every colour type and bit depth, tRNS, interlaced), JPEG (4:2:0, 4:2:2, 4:4:4, grey, progressive,
   restart markers, optimised tables) and WebP (lossy, lossless, with alpha) by Pillow, then read back by the
   reference `Processor.load_image` (Pillow decode + checkerboard composite) and `Processor.preprocess_image`
   (pad to 40 px with -1, normalise). The encoded files are committed under `images/`; the decoded uint8 RGB and
   the F32 pixel values are in the trace.
2. Tower. A TINY vision tower with seeded RANDOM weights (hidden 128, 2 layers, 4 heads x 32, MLP 512, merge 2,
   position grid 6, projector 512 -> 256 -> 128) through mlx-lm's `VisionModel`, on the CPU in FP32 with
   BF16-representable weights. The weights are written under the CHECKPOINT's names (`model.visual.*`) and go
   through mlx-lm's own `_rename`. Recorded for 5 images (1 x 1, 41 x 79, 80 x 120, a PNG with transparency,
   40 x 4096): the patches, the position term, the embeddings with the class row, `ln_pre`, every layer's
   output, `proj_in` before the GELU, and the final image rows.

Output (all committed; random weights and generated images only):
  vision.json                    config, seed, versions, source hashes, image list, file hashes
  vision_weights.safetensors     checkpoint-named tower weights (BF16)
  vision_trace.safetensors       `img.<name>.rgb` U8 [H][W][3] (every image), `img.tower_<name>.pixels` F32
                                 [3][H'][W'] (the tower images),
                                 `tower.<name>.<stage>` F32 (see `STAGES`; no patches for `wide`)
  images/<name>.<png|jpeg|webp>  the encoded inputs
"""

import argparse
import hashlib
import io
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, features

import mlx_lm
from mlx_lm.models.inkling2 import checkpoint as C
from mlx_lm.models.inkling2 import vision as V
from mlx_lm.models.inkling2.config import VisionArgs
from mlx_lm.models.inkling2.processor import Processor

SEED = 20261124

VISION = {
    "model_type": "inkling2_vision",
    "text_hidden_size": 128,
    "temporal_patch_size": 2,
    "native_patch_size": 20,
    "adapter_merge_size": 2,
    "projection_hidden_dim": 256,
    "projector_bias": False,
    "hidden_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "mlp_ratio": 4.0,
    "posemb_grid_size": 6,
    "layer_norm_eps": 1e-5,
}

REFERENCE = Path(mlx_lm.__file__).parent / "models" / "inkling2"
SOURCES = ["vision.py", "processor.py", "checkpoint.py", "config.py"]

# Tower images: name -> (height, width, kind).
TOWER = {
    "one": (1, 1, "rgb"),
    "odd": (41, 79, "rgb"),
    "even": (80, 120, "rgb"),
    "alpha": (53, 67, "rgba"),
    "wide": (40, 4096, "rgb"),
}
STAGES = ["patches", "pos", "embed", "ln_pre", "layer0", "layer1", "proj_in", "rows"]


class Rng:
    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def normal(self, shape, std):
        return (self.g.standard_normal(shape) * std).astype(np.float32)

    def uniform(self, shape, lo, hi):
        return self.g.uniform(lo, hi, shape).astype(np.float32)

    def ints(self, lo, hi, shape):
        return self.g.integers(lo, hi, shape)


def bf16_round(a):
    u = a.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


# ---------------------------------------------------------------------------------------------------------- images


def picture(rng, h, w):
    """Gradients, a disc, stripes and noise: uint8 (h, w, 3)."""
    y, x = np.mgrid[:h, :w]
    r = x * 255 // max(w - 1, 1)
    g = y * 255 // max(h - 1, 1)
    b = ((x // 5 + y // 3) * 37) % 256
    disc = (x - w * 0.6) ** 2 + (y - h * 0.4) ** 2 < (min(h, w) * 0.3) ** 2
    img = np.stack([r, g, b], -1).astype(np.int32)
    img[disc] = [230, 40, 90]
    img += rng.ints(-30, 31, (h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def alpha_of(rng, h, w):
    y, x = np.mgrid[:h, :w]
    a = (x * 255 // max(w - 1, 1) + y * 3) % 256
    a[: h // 4] = 255
    a[h // 4 : h // 2, : w // 3] = 0
    return a.astype(np.uint8)


def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def raw_png(w, h, depth, ctype, rows, extra=b""):
    """A PNG from packed rows (filter 0), for the bit depths and tRNS cases Pillow does not write."""
    raw = b"".join(b"\x00" + r for r in rows)
    ihdr = struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + extra + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def pack_bits(vals, depth):
    bits = "".join(format(int(v), f"0{depth}b") for v in vals)
    bits += "0" * ((-len(bits)) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""


def encode(img, fmt, **kw):
    b = io.BytesIO()
    img.save(b, fmt, **kw)
    return b.getvalue()


def make_images(rng):
    """name -> encoded bytes (extension from the name)."""
    out = {}
    for name, (h, w, kind) in TOWER.items():
        rgb = picture(rng, h, w)
        if kind == "rgba":
            out[f"tower_{name}.png"] = encode(Image.fromarray(np.dstack([rgb, alpha_of(rng, h, w)]), "RGBA"), "PNG")
        else:
            out[f"tower_{name}.png"] = encode(Image.fromarray(rgb), "PNG")

    for h, w in [(41, 79), (97, 53), (1, 1), (17, 3)]:
        tag = f"{h}x{w}"
        rgb = picture(rng, h, w)
        a = alpha_of(rng, h, w)
        im, ima = Image.fromarray(rgb), Image.fromarray(np.dstack([rgb, a]), "RGBA")
        # PNG through Pillow
        out[f"png_rgb_{tag}.png"] = encode(im, "PNG")
        out[f"png_rgba_{tag}.png"] = encode(ima, "PNG")
        out[f"png_gray_{tag}.png"] = encode(im.convert("L"), "PNG")
        out[f"png_la_{tag}.png"] = encode(ima.convert("LA"), "PNG")
        out[f"png_pal_{tag}.png"] = encode(im.convert("P"), "PNG")
        out[f"png_paltrns_{tag}.png"] = encode(im.convert("P"), "PNG", transparency=3)
        out[f"png_palalpha_{tag}.png"] = encode(ima.convert("PA").convert("RGBA").quantize(16), "PNG")
        out[f"png_interlaced_{tag}.png"] = encode(ima, "PNG", interlace=1) if h > 1 else encode(ima, "PNG")
        # PNG by hand: 16 bits, low bit depths, tRNS on grey and RGB
        r16 = rgb.astype(np.uint16) * 257 + rng.ints(0, 200, (h, w, 3)).astype(np.uint16)
        a16 = a.astype(np.uint16) * 257
        be = lambda arr: [arr[i].astype(">u2").tobytes() for i in range(h)]
        out[f"png_rgb16_{tag}.png"] = raw_png(w, h, 16, 2, be(r16))
        out[f"png_rgba16_{tag}.png"] = raw_png(w, h, 16, 6, be(np.dstack([r16, a16])))
        out[f"png_gray16_{tag}.png"] = raw_png(w, h, 16, 0, be(r16[..., 0] // 64))
        out[f"png_la16_{tag}.png"] = raw_png(w, h, 16, 4, be(np.dstack([r16[..., 1], a16])))
        out[f"png_rgb16trns_{tag}.png"] = raw_png(
            w, h, 16, 2, be(r16), chunk(b"tRNS", struct.pack(">HHH", *[int(v) for v in rgb[0, 0]]))
        )
        out[f"png_gray16trns_{tag}.png"] = raw_png(
            w, h, 16, 0, be(r16[..., 2] // 256), chunk(b"tRNS", struct.pack(">H", int(r16[0, 0, 2] // 256)))
        )
        out[f"png_rgbtrns_{tag}.png"] = raw_png(
            w, h, 8, 2, [rgb[i].tobytes() for i in range(h)], chunk(b"tRNS", struct.pack(">HHH", *[int(v) for v in rgb[0, 0]]))
        )
        g8 = rgb[..., 1] // 16 * 16
        out[f"png_graytrns_{tag}.png"] = raw_png(
            w, h, 8, 0, [g8[i].tobytes() for i in range(h)], chunk(b"tRNS", struct.pack(">H", int(g8[0, 0])))
        )
        for depth in (1, 2, 4):
            vals = rgb[..., 0] >> (8 - depth)
            rows = [pack_bits(vals[i], depth) for i in range(h)]
            out[f"png_gray{depth}_{tag}.png"] = raw_png(w, h, depth, 0, rows)
            # Pillow compares the tRNS value with the RAW sample at depth 1 and with the SCALED one at 2 and 4;
            # 1 and the scaled 85 / 17 are both written, so either rule shows.
            for t in sorted({1, (255 // ((1 << depth) - 1))}):
                out[f"png_gray{depth}trns{t}_{tag}.png"] = raw_png(w, h, depth, 0, rows, chunk(b"tRNS", struct.pack(">H", t)))
            pal_idx = (rgb[..., 2] >> (8 - depth)).astype(np.uint8)
            n = 1 << depth
            plte = bytes(int(v) for i in range(n) for v in ((i * 53) % 256, (i * 97) % 256, (255 - i * 31) % 256))
            trns = bytes((i * 71) % 256 for i in range(max(1, n - 1)))
            rows = [pack_bits(pal_idx[i], depth) for i in range(h)]
            out[f"png_pal{depth}_{tag}.png"] = raw_png(w, h, depth, 3, rows, chunk(b"PLTE", plte) + chunk(b"tRNS", trns))
        # JPEG
        out[f"jpeg_420_{tag}.jpeg"] = encode(im, "JPEG", quality=90)
        out[f"jpeg_422_{tag}.jpeg"] = encode(im, "JPEG", quality=90, subsampling=1)
        out[f"jpeg_444_{tag}.jpeg"] = encode(im, "JPEG", quality=90, subsampling=0)
        out[f"jpeg_q30_{tag}.jpeg"] = encode(im, "JPEG", quality=30)
        out[f"jpeg_gray_{tag}.jpeg"] = encode(im.convert("L"), "JPEG", quality=90)
        out[f"jpeg_prog_{tag}.jpeg"] = encode(im, "JPEG", quality=85, progressive=True)
        out[f"jpeg_prog444_{tag}.jpeg"] = encode(im, "JPEG", quality=85, progressive=True, subsampling=0)
        out[f"jpeg_proggray_{tag}.jpeg"] = encode(im.convert("L"), "JPEG", quality=85, progressive=True)
        out[f"jpeg_opt_{tag}.jpeg"] = encode(im, "JPEG", quality=75, optimize=True)
        out[f"jpeg_rst_{tag}.jpeg"] = encode(im, "JPEG", quality=80, restart_marker_blocks=2)
        out[f"jpeg_progrst_{tag}.jpeg"] = encode(im, "JPEG", quality=80, progressive=True, restart_marker_blocks=3)
        # WebP
        out[f"webp_lossy_{tag}.webp"] = encode(im, "WEBP", quality=80)
        out[f"webp_lossless_{tag}.webp"] = encode(im, "WEBP", lossless=True)
        out[f"webp_alpha_{tag}.webp"] = encode(ima, "WEBP", quality=80)
        out[f"webp_alphall_{tag}.webp"] = encode(ima, "WEBP", lossless=True)
    return out


# ----------------------------------------------------------------------------------------------------------- tower


def make_weights(rng):
    """Checkpoint-named tower weights, BF16-representable, held as F32."""
    v = VISION
    D, M = v["hidden_size"], int(v["hidden_size"] * v["mlp_ratio"])
    P = 3 * v["native_patch_size"] ** 2
    G = v["posemb_grid_size"]
    merged = v["adapter_merge_size"] ** 2 * D
    ph, th = v["projection_hidden_dim"], v["text_hidden_size"]
    b = "model.visual.backbone"
    w = {}

    def put(name, a):
        w[name] = bf16_round(a)

    put(f"{b}.embeddings.class_embedding", rng.normal((D,), 1.0))
    put(f"{b}.embeddings.cls_position_embedding", rng.normal((D,), 0.5))
    put(f"{b}.embeddings.patch_embedding.weight", rng.normal((D, P), 1.0 / math.sqrt(P)))
    put(f"{b}.embeddings.position_embedding", rng.normal((G * G, D), 0.5))
    put(f"{b}.ln_pre.weight", 1.0 + rng.normal((D,), 0.15))
    put(f"{b}.ln_pre.bias", rng.normal((D,), 0.1))
    for i in range(v["num_hidden_layers"]):
        p = f"{b}.layers.{i}"
        for ln in ("ln_1", "ln_2"):
            put(f"{p}.{ln}.weight", 1.0 + rng.normal((D,), 0.15))
            put(f"{p}.{ln}.bias", rng.normal((D,), 0.1))
        for ls in ("ls_1", "ls_2"):
            put(f"{p}.{ls}.gamma", rng.uniform((D,), 0.2, 1.0))
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            put(f"{p}.self_attn.{proj}.weight", rng.normal((D, D), 1.5 / math.sqrt(D)))
            put(f"{p}.self_attn.{proj}.bias", rng.normal((D,), 0.1))
        put(f"{p}.mlp.c_fc.weight", rng.normal((M, D), 1.0 / math.sqrt(D)))
        put(f"{p}.mlp.c_fc.bias", rng.normal((M,), 0.1))
        put(f"{p}.mlp.c_proj.weight", rng.normal((D, M), 1.0 / math.sqrt(M)))
        put(f"{p}.mlp.c_proj.bias", rng.normal((D,), 0.1))
    put("model.visual.proj_in.weight", rng.normal((ph, merged), 1.0 / math.sqrt(merged)))
    put("model.visual.proj_out.weight", rng.normal((th, ph), 1.0 / math.sqrt(ph)))
    return w


def build_tower(weights):
    args = VisionArgs.from_dict(VISION)
    tower = V.VisionModel(args, VISION["text_hidden_size"])
    prefix = "model.vision_tower."
    renamed = []
    for name, a in weights.items():
        k = C._rename(name)
        assert k.startswith(prefix), (name, k)
        renamed.append((k[len(prefix) :], mx.array(a)))
    tower.load_weights(renamed, strict=True)
    mx.eval(tower.parameters())
    return tower


def run_tower(tower, pixel_values):
    """The reference forward of `VisionModel.__call__`, step by step through its own modules, recording."""
    rec = {}
    args = tower.args
    C_, H, W = pixel_values.shape
    p, m = args.native_patch_size, args.adapter_merge_size
    rows, cols = H // (p * m), W // (p * m)
    patches = pixel_values.transpose(1, 2, 0).reshape(rows, m, p, cols, m, p, C_)
    patches = patches.transpose(0, 3, 1, 4, 2, 5, 6).reshape(-1, p * p * C_)
    rec["patches"] = patches
    emb = tower.embeddings
    gh, gw = rows * m, cols * m
    row, col = V._grid_positions(gh, gw, m)
    row_taps, row_weights = V._bilinear_taps(row, gh, emb.grid_size)
    col_taps, col_weights = V._bilinear_taps(col, gw, emb.grid_size)
    idx = row_taps[:, :, None] * emb.grid_size + col_taps[:, None, :]
    wts = row_weights[:, :, None] * col_weights[:, None, :]
    pos = emb.position_embedding(idx.reshape(-1, 4)).astype(mx.float32) * wts.reshape(-1, 4, 1)
    rec["pos"] = pos.sum(axis=1)
    h = tower.embeddings(patches.astype(emb.patch_embedding.weight.dtype), gh, gw)
    rec["embed"] = h
    h = tower.pre_layernorm(h)
    rec["ln_pre"] = h
    zero = mx.zeros((1,), dtype=row.dtype)
    cos, sin = tower.rotary_emb(mx.concatenate([zero, row + 1]), mx.concatenate([zero, col + 1]))
    for i, layer in enumerate(tower.layers):
        h = layer(h, cos, sin)
        rec[f"layer{i}"] = h
    merged = h[1:].reshape(rows * cols, -1)
    rec["proj_in"] = tower.merger.linear_1(merged)
    out = tower.merger(merged)
    rec["rows"] = out
    whole = tower(pixel_values)
    assert np.array_equal(np.array(whole), np.array(out)), "the step-by-step forward differs from VisionModel"
    return {k: np.array(v, dtype=np.float32) for k, v in rec.items()}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "fixtures" / "inkling2" / "vision"))
    args = ap.parse_args()
    mx.set_default_device(mx.cpu)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = Rng(SEED)

    proc = Processor()
    trace, listing = {}, {}
    images = make_images(rng)
    for fname, data in sorted(images.items()):
        path = out / "images" / fname
        path.write_bytes(data)
        name = fname.rsplit(".", 1)[0]
        rgb = proc.load_image(str(path))
        pixels, tokens = proc.preprocess_image(rgb)
        trace[f"img.{name}.rgb"] = np.ascontiguousarray(rgb)
        if name.startswith("tower_"):
            # The normalisation is a fixed function of the RGB bytes: its output is kept for the tower images only.
            trace[f"img.{name}.pixels"] = np.array(pixels, dtype=np.float32)
        with Image.open(path) as im:
            listing[name] = {
                "file": f"images/{fname}",
                "pil_mode": im.mode,
                "height": rgb.shape[0],
                "width": rgb.shape[1],
                "tokens": tokens,
            }

    weights = make_weights(rng)
    tower = build_tower(weights)
    for name in TOWER:
        pv = mx.array(trace[f"img.tower_{name}.pixels"])
        for stage, a in run_tower(tower, pv).items():
            if stage == "patches" and name == "wide":
                continue  # 2 MB; the patch order is checked on the other four
            trace[f"tower.{name}.{stage}"] = a

    wpath, tpath = out / "vision_weights.safetensors", out / "vision_trace.safetensors"
    mx.save_safetensors(str(wpath), {n: mx.array(a).astype(mx.bfloat16) for n, a in sorted(weights.items())})
    mx.save_safetensors(str(tpath), {k: mx.array(a) for k, a in sorted(trace.items())})
    meta = {
        "what": "reference processor pixels on generated images; tiny random vision tower trace",
        "generator": "tools/inkling_vision_fixture.py",
        "seed": SEED,
        "mlx": mx.__version__,
        "mlx_lm": mlx_lm.__version__,
        "pillow": Image.__version__ if hasattr(Image, "__version__") else __import__("PIL").__version__,
        "libjpeg_turbo": features.version("libjpeg_turbo"),
        "libwebp": features.version("webp"),
        "device": "cpu, FP32 activations, BF16-representable weights",
        "source_hashes": {s: sha256(REFERENCE / s) for s in SOURCES},
        "vision_config": VISION,
        "tower_images": {k: f"tower_{k}" for k in TOWER},
        "stages": STAGES,
        "images": listing,
        "files": {wpath.name: sha256(wpath), tpath.name: sha256(tpath)},
    }
    (out / "vision.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(images)} images, {wpath.name} ({wpath.stat().st_size} B), {tpath.name} ({tpath.stat().st_size} B)")


if __name__ == "__main__":
    sys.exit(main())
