"""Stdlib tests for `tools/hrnax/native_pack.py` (the hrnax-v3 byte-copy packer).

Tiny synthetic inputs only: a fake "release" (native NVFP4 / MXFP8 experts, BF16 attention and
head) and a fake v1 pack (T8 attention / head `.hrq_*`, T4 expert banks, the same plain tensors).
The cross-language check (a Python-written pack admitted by Rust `HrnaxPack::open`) lives in
`crates/hrnax-format/tests/python_pack.rs`.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.hrnax import native_pack as npk  # noqa: E402

E, H, I = 2, 128, 128
LAYERS = 3  # layers 0-1 NVFP4, layer 2 MXFP8


def write_st(path, tensors):
    """tensors: list of (name, dtype, shape, bytes)."""
    hdr, cur = {}, 0
    for n, d, s, b in tensors:
        hdr[n] = {"dtype": d, "shape": list(s), "data_offsets": [cur, cur + len(b)]}
        cur += len(b)
    raw = json.dumps(hdr).encode()
    raw += b" " * ((-len(raw)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for t in tensors:
            f.write(t[3])


def pattern(n, seed):
    h = hashlib.sha256(seed.encode()).digest()
    return (h * (n // len(h) + 1))[:n]


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def numel(shape):
    out = 1
    for d in shape:
        out *= d
    return out


def release_tensors():
    out = [
        ("model.llm.embed.weight", "BF16", (64, H)),
        ("model.llm.norm.weight", "BF16", (H,)),
        ("model.llm.unembed.weight", "BF16", (64, H)),
    ]
    for l in range(LAYERS):
        p = f"model.llm.layers.{l}"
        for proj in npk.ATTN_PROJS:
            out.append((f"{p}.attn.{proj}.weight", "BF16", (H, H)))
        out.append((f"{p}.mlp.gate.weight", "BF16", (E, H)))
        out.append((f"{p}.mlp.gate.bias", "F32", (E,)))
        e = f"{p}.mlp.experts"
        if l < 2:
            for w, n, k in (("w13", 2 * I, H), ("w2", H, I)):
                out += [
                    (f"{e}.{w}_weight", "U8", (E, n, k // 2)),
                    (f"{e}.{w}_weight_scale", "F8_E4M3", (E, n, k // 16)),
                    (f"{e}.{w}_weight_amax", "F32", (E,)),
                    (f"{e}.{w}_weight_outer_scale_denominator", "F32", (1,)),
                ]
        else:
            for w, n, k in (("w13", 2 * I, H), ("w2", H, I)):
                out += [
                    (f"{e}.{w}_weight", "F8_E4M3", (E, n, k)),
                    (f"{e}.{w}_weight_scale", "U8", (E, n, k // 32)),
                ]
    return [(n, d, s, pattern(numel(s) * npk.DTYPE_SIZES[d], n)) for n, d, s in out]


def base_tensors(release):
    rel = {t[0]: t for t in release}
    out = []
    for n, d, s, b in release:
        if ".mlp.experts." in n:
            continue
        if n.endswith(".weight") and (".attn." in n or n == "model.llm.unembed.weight"):
            base = n[: -len(".weight")]
            out.append((f"{base}.hrq_w", "I8", s, pattern(numel(s), base + "w")))
            out.append((f"{base}.hrq_s", "F16", s[:1], b"\x00\x3c" * s[0]))
            continue
        out.append((n, d, s, b))
    out.append(("model.llm.unembed.hrq_su", "F16", (H,), b"\x00\x3c" * H))
    for l in range(LAYERS):
        p = f"model.llm.layers.{l}"
        out.append((f"{p}.attn.in.hrq_su", "F16", (H,), b"\x00\x3c" * H))
        out.append((f"{p}.attn.wo_ud.hrq_su", "F16", (H,), b"\x00\x3c" * H))
        e = f"{p}.mlp.experts"
        out += [
            (f"{e}.gate_up.hrq_w", "U8", (E, 2 * I, H // 2), b"\x11" * (E * 2 * I * H // 2)),
            (f"{e}.gate_up.hrq_s", "F16", (E, 2 * I), b"\x00\x3c" * (E * 2 * I)),
            (f"{e}.gate_up.hrq_su", "F16", (H,), b"\x00\x3c" * H),
            (f"{e}.down.hrq_w", "U8", (E, H, I // 2), b"\x22" * (E * H * I // 2)),
            (f"{e}.down.hrq_s", "F16", (E, H), b"\x00\x3c" * (E * H)),
            (f"{e}.down.hrq_su", "F16", (E, I), b"\x00\x3c" * (E * I)),
        ]
    assert rel  # keep the mapping alive for readers
    return out


V1_QCFG = {
    "quant_method": "hrnax", "format_version": 1, "scale_granularity": "per_row",
    "rotation": "h128_p_h128", "mid_riser": True, "act_dtype": "float16",
}


class NativePackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        self.rel_dir = os.path.join(root, "release")
        self.base_dir = os.path.join(root, "base")
        os.makedirs(self.rel_dir)
        os.makedirs(self.base_dir)
        self.release = release_tensors()
        write_st(os.path.join(self.rel_dir, "model-00001-of-00001.safetensors"), self.release)
        write_st(os.path.join(self.rel_dir, "mtp.safetensors"), [("mtp.x", "BF16", (2,), b"\0" * 4)])
        self.write_base(base_tensors(self.release))
        with open(os.path.join(self.base_dir, "tokenizer.json"), "w") as f:
            f.write("{}")

    def tearDown(self):
        self.tmp.cleanup()

    def write_base(self, tensors):
        half = len(tensors) // 2
        shards = [("model-00001-of-00002.safetensors", tensors[:half]),
                  ("model-00002-of-00002.safetensors", tensors[half:])]
        wm = {}
        for fn, ts in shards:
            write_st(os.path.join(self.base_dir, fn), ts)
            wm.update({t[0]: fn for t in ts})
        with open(os.path.join(self.base_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": wm}, f)
        with open(os.path.join(self.base_dir, "config.json"), "w") as f:
            json.dump({"model_type": "inkling2_loop", "quantization_config": V1_QCFG}, f)

    def build(self, name="out", **kw):
        out = os.path.join(self.tmp.name, name)
        rep = npk.build(self.rel_dir, self.base_dir, out, "org/model", log=lambda *_: None, **kw)
        return out, rep

    def test_builds_v3_pack_with_release_bytes(self):
        out, rep = self.build(expect_tiers=["nvfp4", "nvfp4", "mxfp8"], shard_bytes=200_000)
        self.assertGreater(rep["shards"], 1)
        self.assertEqual(rep["expert_tiers"], ["nvfp4", "nvfp4", "mxfp8"])
        self.assertEqual(rep["attn_tiers"], ["t8"] * 3)
        got = npk.load_tensors(out)
        rel = {t[0]: t for t in self.release}
        # Native expert bytes and every plain tensor are the release's, byte for byte.
        for n, t in got.items():
            with open(t.path, "rb") as f:
                f.seek(t.offset)
                data = f.read(t.nbytes)
            if n in rel:
                self.assertEqual(data, rel[n][3], n)
                self.assertEqual((t.dtype, t.shape), (rel[n][1], tuple(rel[n][2])), n)
        self.assertIn("model.llm.layers.0.mlp.experts.w13_weight_amax", got)
        self.assertNotIn("model.llm.layers.2.mlp.experts.w13_weight_amax", got)
        self.assertFalse(any(".gate_up." in n or ".down." in n for n in got))
        self.assertIn("model.llm.layers.1.attn.wq_du.hrq_w", got)
        self.assertNotIn("model.llm.layers.1.attn.wq_du.weight", got)
        self.assertFalse(any(n.startswith("mtp.") for n in got))
        cfg = read_json(os.path.join(out, "config.json"))
        q = cfg["quantization_config"]
        self.assertEqual(q["format_version"], 3)
        self.assertIs(q["int8_embed"], False)
        self.assertEqual(q["source"]["repo"], "org/model")
        rel_file = os.path.join(self.rel_dir, "model-00001-of-00001.safetensors")
        self.assertEqual(q["source"]["files"]["model-00001-of-00001.safetensors"], npk.sha256_file(rel_file))
        self.assertEqual(len(q["source"]["base_pack"]), 2)
        self.assertEqual(cfg["model_type"], "inkling2_loop")
        # SHA256SUMS covers every regular file and matches.
        sums = {}
        with open(os.path.join(out, "SHA256SUMS.txt"), encoding="utf-8") as f:
            for line in f:
                h, fn = line.rstrip("\n").split("  ")
                sums[fn] = h
        files = sorted(f for f in os.listdir(out) if f != "SHA256SUMS.txt")
        self.assertEqual(sorted(sums), files)
        for fn, h in sums.items():
            self.assertEqual(npk.sha256_file(os.path.join(out, fn)), h, fn)
        self.assertIn("tokenizer.json", files)
        self.assertFalse(any(f.startswith("._") for f in os.listdir(out)))
        manifest = read_json(os.path.join(out, "hrnax_v3_tensors.json"))
        self.assertEqual(set(manifest), set(got))
        w13 = manifest["model.llm.layers.0.mlp.experts.w13_weight"]
        self.assertEqual(w13["sha256"], hashlib.sha256(rel["model.llm.layers.0.mlp.experts.w13_weight"][3]).hexdigest())
        self.assertTrue(w13["origin"].startswith("release:"))
        self.assertTrue(manifest["model.llm.unembed.hrq_w"]["origin"].startswith("base:"))
        self.assertEqual(rep["tensor_bytes"], sum(t.nbytes for t in got.values()))

    def test_attn_bf16_layers_take_release_attention(self):
        out, rep = self.build(attn_bf16={0, 2}, file_hashes=False)
        self.assertEqual(rep["attn_tiers"], ["bf16", "t8", "bf16"])
        got = npk.load_tensors(out)
        for l in (0, 2):
            self.assertFalse(any(n.startswith(f"model.llm.layers.{l}.attn.") and ".hrq_" in n for n in got))
            for proj in npk.ATTN_PROJS:
                self.assertIn(f"model.llm.layers.{l}.attn.{proj}.weight", got)
        self.assertIn("model.llm.layers.1.attn.in.hrq_su", got)

    def test_refuses_when_a_plain_tensor_differs(self):
        ts = base_tensors(self.release)
        ts = [(n, d, s, (b"\x01" + b[1:]) if n == "model.llm.layers.1.mlp.gate.weight" else b) for n, d, s, b in ts]
        self.write_base(ts)
        with self.assertRaisesRegex(npk.PackError, "differ from the release.*layers.1.mlp.gate.weight"):
            self.build()
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "out.partial")))

    def test_refuses_lost_or_unknown_tensors(self):
        # Base tensor not in the release.
        ts = base_tensors(self.release) + [("model.llm.extra.weight", "BF16", (2,), b"\0" * 4)]
        self.write_base(ts)
        with self.assertRaisesRegex(npk.PackError, "not in the release"):
            self.build()
        # Release tensor that the base neither has nor replaces.
        ts = [t for t in base_tensors(self.release) if t[0] != "model.llm.norm.weight"]
        self.write_base(ts)
        with self.assertRaisesRegex(npk.PackError, "would be lost"):
            self.build()
        # Shape mismatch.
        ts = [(n, d, (s[0] // 2,) + tuple(s[1:]), b[: len(b) // 2]) if n == "model.llm.embed.weight" else (n, d, s, b)
              for n, d, s, b in base_tensors(self.release)]
        self.write_base(ts)
        with self.assertRaisesRegex(npk.PackError, "model.llm.embed.weight"):
            self.build()

    def test_expect_tiers_and_existing_out(self):
        with self.assertRaisesRegex(npk.PackError, "expected"):
            self.build(expect_tiers=["nvfp4"] * 3)
        out, _ = self.build(file_hashes=False)
        with self.assertRaisesRegex(npk.PackError, "exists"):
            npk.build(self.rel_dir, self.base_dir, out, "r", log=lambda *_: None)
        with self.assertRaisesRegex(npk.PackError, "past the 3 text layers"):
            self.build(name="o2", attn_bf16={5})

    def test_cli_parsers(self):
        self.assertEqual(npk.parse_layers("0-2,5"), {0, 1, 2, 5})
        self.assertEqual(npk.parse_layers(""), set())
        self.assertEqual(npk.parse_expect("nvfp4:2,mxfp8:1"), ["nvfp4", "nvfp4", "mxfp8"])
        out = os.path.join(self.tmp.name, "cli")
        rc = npk.main(["--release", self.rel_dir, "--base", self.base_dir, "--out", out,
                       "--expect-tiers", "nvfp4:2,mxfp8:1", "--no-file-hashes"])
        self.assertEqual(rc, 0)
        self.assertEqual(npk.main(["--release", self.rel_dir, "--base", self.base_dir, "--out", out]), 1)


if __name__ == "__main__":
    unittest.main()
