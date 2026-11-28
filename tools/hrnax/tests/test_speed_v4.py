"""Unit tests for `hrnax-v4` / Speed v1 packing, Zipf head perm/quant, CLI presets, and Colab runbook.

Pure-stdlib paths run unconditionally offline on Mac (`test_speed_v4.py`); NumPy/Torch tests skip
cleanly when those optional packages are absent.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

from tools.hrnax.cli import resolve_quantize_preset
from tools.hrnax.colab_speed_v1 import atomic_write_json, build_speed_v1_runbook
from tools.hrnax.pack_writer import (
    AUX_FILES_TO_COPY,
    ShardedSafetensorsWriter,
    build_quantization_config,
    build_v4_pack_from_v1,
    compute_resident_budget,
    expected_hrnax_manifest,
    inkling2_mini_config_dict,
    inkling2_zipf_pinned_ids,
    verify_hrnax_pack,
)
from tools.hrnax.quant import (
    build_zipf_vocab_perm,
    decode_f16_le_py,
    encode_f16_le_py,
    quantize_zipf_head_py,
    unpack_i4_le_py,
    validate_vocab_perm_py,
)
from tools.hrnax.rotation import full_row_rotate_py

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _tiny_v4_cfg(vocab: int = 256, hidden: int = 128) -> dict:
    cfg = inkling2_mini_config_dict()
    cfg["text_config"].update(
        {
            "hidden_size": hidden,
            "num_hidden_layers": 24,
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "d_rel": 16,
            "rel_extent": 32,
            "sliding_window_size": 32,
            "sconv_kernel_size": 4,
            "n_routed_experts": 4,
            "intermediate_size": hidden,
        }
    )
    cfg["vision_config"].update(
        {
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "mlp_ratio": 2.0,
            "spatial_merge_size": 2,
            "patch_size": 4,
        }
    )
    return cfg


class TestSpeedV4Stdlib(unittest.TestCase):
    def test_validate_and_build_zipf_vocab_perm(self) -> None:
        validate_vocab_perm_py([2, 0, 3, 1], 4)
        for bad in ([0, 1], [0, 1, 1, 3], [0, 1, 2, 4]):
            with self.assertRaises(ValueError):
                validate_vocab_perm_py(bad, 4)

        counts = {5: 100, 2: 50, 9: 10, 1: 1}
        perm = build_zipf_vocab_perm(counts, vocab_size=12, special_ids=(0, 11))
        # Special tokens 0, 11 pinned first; then remaining ordered by (-count, id).
        self.assertEqual(perm[:2], [0, 11])
        self.assertEqual(perm[2:6], [5, 2, 9, 1])
        validate_vocab_perm_py(perm, 12)

    def test_inkling2_zipf_pinned_ids_covers_tool_and_special_tokens(self) -> None:
        pinned = inkling2_zipf_pinned_ids(201088)
        self.assertIn(200004, pinned)
        self.assertIn(200008, pinned)
        self.assertIn(200000, pinned)
        self.assertIn(201087, pinned)
        self.assertEqual(len(pinned), 1088)
        perm = build_zipf_vocab_perm({10: 500, 20: 100}, 201088, special_ids=pinned)
        hot_set = set(perm[:16384])
        for tid in range(200000, 201088):
            self.assertIn(tid, hot_set)
        self.assertLess(perm.index(10), perm.index(20))

    def test_quantize_zipf_head_py_parity(self) -> None:
        vocab, k, n8 = 256, 128, 128
        w = [
            [((r * 17 + c * 31) % 23 - 11) * 0.05 for c in range(k)]
            for r in range(vocab)
        ]
        perm = list(reversed(range(vocab)))
        su_inv = [1.0 + 0.125 * (c % 4) for c in range(k)]
        out = quantize_zipf_head_py(w, vocab, k, n8, perm, su_inv)
        self.assertEqual(len(out["w_t8_bytes"]), n8 * k)
        self.assertEqual(len(out["s_t8_bytes"]), n8 * 2)
        self.assertEqual(len(out["w_t4_bytes"]), (vocab - n8) * (k // 2))
        self.assertEqual(len(out["s_t4_bytes"]), (vocab - n8) * 2)
        self.assertEqual(len(out["su_bytes"]), k * 2)
        self.assertEqual(len(out["vocab_perm_bytes"]), vocab * 4)

        s8 = decode_f16_le_py(out["s_t8_bytes"])
        s4 = decode_f16_le_py(out["s_t4_bytes"])
        q8 = struct.unpack(f"<{n8 * k}b", out["w_t8_bytes"])
        q4 = unpack_i4_le_py(out["w_t4_bytes"])
        perm_dec = struct.unpack(f"<{vocab}I", out["vocab_perm_bytes"])
        self.assertEqual(list(perm_dec), perm)

        # Spot-check dequantized dot product vs rotated original row for one T8 and one T4 row.
        x = [((c % 7) - 3) * 0.25 for c in range(k)]
        su_f16 = decode_f16_le_py(out["su_bytes"])
        x_rot = full_row_rotate_py([xv * sv for xv, sv in zip(x, su_f16)], k)
        for r, is_t8 in ((3, True), (n8 + 5, False)):
            orig_row = w[perm[r]]
            true_dot = sum(xv * wv for xv, wv in zip(x, orig_row))
            if is_t8:
                q_row = q8[r * k : (r + 1) * k]
                sc = s8[r]
            else:
                rr = r - n8
                q_row = q4[rr * k : (rr + 1) * k]
                sc = s4[rr]
            hat_dot = sum(xr * ((qq + 0.5) * sc) for xr, qq in zip(x_rot, q_row))
            tol = 0.08 if is_t8 else 0.75
            self.assertLess(abs(true_dot - hat_dot), tol)

    def test_speed_v1_manifest_and_exact_head_budget(self) -> None:
        cfg = inkling2_mini_config_dict()
        vocab = int(cfg["text_config"]["vocab_size"])
        v1_budget = compute_resident_budget(cfg)
        self.assertEqual(v1_budget["head_bytes"], 463_565_952)

        spec = resolve_quantize_preset("speed-v1", n_layers=24, vocab_size=vocab)
        self.assertEqual(spec["format_version"], 4)
        self.assertEqual(spec["t8_layers"], [])
        self.assertEqual(spec["attn_t4_layers"], [18, 19, 20, 21, 22, 23])
        self.assertEqual(spec["head_tier"], "zipf_t8_t4")
        self.assertEqual(spec["head_t8_rows"], 16384)
        self.assertEqual(spec["cd_iters"], 2)
        self.assertEqual(spec["gha_iters"], 12)
        self.assertTrue(spec["sequential"])
        self.assertTrue(spec["loop_refit"])

        v4_budget = compute_resident_budget(
            cfg,
            format_version=spec["format_version"],
            expert_tiers=spec["expert_tiers"],
            attn_tiers=spec["attn_tiers"],
            head_tier=spec["head_tier"],
            head_t8_rows=spec["head_t8_rows"],
        )
        # 16384*(2304+2) + 184704*(1152+2) + 2304*2 + 201088*4 = 251,664,768 B
        self.assertEqual(v4_budget["head_bytes"], 251_664_768)
        reduction = 1.0 - (v4_budget["head_bytes"] / v1_budget["head_bytes"])
        self.assertAlmostEqual(reduction, 0.4571, places=3)

        # CLI `inspect-budget --preset speed-v1 --json` agrees identically.
        proc = subprocess.run(
            [sys.executable, "-m", "tools.hrnax.cli", "inspect-budget", "--preset", "speed-v1", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        cli_budget = json.loads(proc.stdout)
        self.assertEqual(cli_budget, v4_budget)

    def test_convert_v1_to_v4_stdlib_and_verify_pack(self) -> None:
        cfg = _tiny_v4_cfg(vocab=256, hidden=128)
        specs = expected_hrnax_manifest(cfg)
        with tempfile.TemporaryDirectory() as td:
            src_dir = os.path.join(td, "v1")
            dst_dir = os.path.join(td, "v4")
            os.makedirs(src_dir, exist_ok=True)
            writer = ShardedSafetensorsWriter(src_dir, max_shard_bytes=1 << 20)
            for sp in specs:
                nb = sp.nbytes
                if sp.name.endswith(".hrq_s") or sp.name.endswith(".hrq_su"):
                    raw = encode_f16_le_py([1.0] * (nb // 2))
                elif sp.dtype == "I8":
                    raw = bytes([(i % 7) for i in range(nb)])
                else:
                    raw = b"\x00" * nb
                writer.add_raw(sp.name, sp.dtype, sp.shape, raw)
            writer.finalize()
            cfg_v1 = dict(cfg)
            cfg_v1["quantization_config"] = build_quantization_config()
            with open(os.path.join(src_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_v1, f)
            with open(os.path.join(src_dir, AUX_FILES_TO_COPY[0]), "w", encoding="utf-8") as f:
                f.write("{}")

            res = build_v4_pack_from_v1(
                src_dir=src_dir,
                dst_dir=dst_dir,
                attn_t4_layers=[18, 19, 20, 21, 22, 23],
                head_tier="zipf_t8_t4",
                head_t8_rows=128,
            )
            self.assertTrue(res["verify"]["ok"], res)
            self.assertEqual(res["quantization_config"]["format_version"], 4)
            self.assertEqual(res["quantization_config"]["head_tier"], "zipf_t8_t4")
            self.assertEqual(res["quantization_config"]["head_t8_rows"], 128)
            self.assertTrue(os.path.isfile(os.path.join(dst_dir, "SHA256SUMS.txt")))
            self.assertTrue(verify_hrnax_pack(dst_dir)["ok"])

    def test_colab_speed_v1_dry_run_and_atomic_json(self) -> None:
        plan = build_speed_v1_runbook(stage="all", gpu="G4")
        self.assertTrue(plan["token_false_public_hf"])
        self.assertEqual(plan["tap_visits"], [4, 22, 40, 47])
        self.assertEqual(plan["env"]["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        proc = subprocess.run(
            [sys.executable, "-m", "tools.hrnax.colab_speed_v1", "--dry-run", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["format_version"], 4)
        self.assertGreaterEqual(len(parsed["steps"]), 9)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "status.json")
            atomic_write_json(p, {"step": 16, "ok": True})
            with open(p, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"step": 16, "ok": True})


@unittest.skipUnless(_HAS_NUMPY and _HAS_TORCH, "numpy/torch optional on offline host")
class TestSpeedV4Torch(unittest.TestCase):
    def test_quantize_zipf_head_torch_shapes(self) -> None:
        from tools.hrnax.quant import quantize_zipf_head_torch

        vocab, k, n8 = 256, 128, 128
        w = torch.randn((vocab, k), dtype=torch.float32) * 0.05
        su = torch.ones((k,), dtype=torch.float16)
        perm = list(reversed(range(vocab)))
        res = quantize_zipf_head_torch(w, su, perm, t8_rows=n8, h_raw=None, use_gptq=False, cd_iters=1)
        self.assertEqual(res["hrq_w_t8"].shape, (n8, k))
        self.assertEqual(res["hrq_w_t4"].shape, (vocab - n8, k // 2))
        self.assertEqual(res["hrq_vocab_perm"].dtype, np.uint32)


if __name__ == "__main__":
    unittest.main()
