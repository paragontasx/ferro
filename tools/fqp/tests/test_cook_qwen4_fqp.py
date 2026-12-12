from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.fqp.cli import main as fqp_cli_main
from tools.fqp.cook_qwen4 import (
    build_qwen4_cook_config,
    verify_corpus_manifest_for_cook,
    write_ple_splits_manifest,
)


class TestCookQwen4Fqp(unittest.TestCase):
    def test_cook_configs_and_cli_dry_run(self) -> None:
        q_cfg = build_qwen4_cook_config(profile="quality")
        self.assertEqual(q_cfg["sku"], "q1-128g")
        self.assertEqual(q_cfg["shared_expert_tier"], "bf16")
        self.assertEqual(q_cfg["deltanet_tier"], "bf16")
        self.assertEqual(q_cfg["qsa_tier"], "bf16")
        self.assertFalse(q_cfg["int8_embed"])
        self.assertEqual(q_cfg["head_tier"], "t8")
        self.assertEqual(q_cfg["early_floor_layers"], (0, 1))
        self.assertEqual(q_cfg["moe_cap_gib"], 25.0)
        self.assertEqual(q_cfg["protocol_provenance"]["profile"], "quality")

        s_cfg = build_qwen4_cook_config(profile="speed")
        self.assertEqual(s_cfg["sku"], "q1-dl1")
        self.assertEqual(s_cfg["t4_codec"], "dl1_4.5b")
        self.assertEqual(s_cfg["protocol_provenance"]["profile"], "speed")

        rc = fqp_cli_main(
            [
                "cook-qwen4",
                "--corpus-dir",
                "/tmp/nonexistent",
                "--work-dir",
                "/tmp/nonexistent",
                "--out-pack-dir",
                "/tmp/nonexistent",
                "--profile",
                "quality",
                "--dry-run-config",
            ]
        )
        self.assertEqual(rc, 0)

    def test_verify_corpus_manifest_and_ple_splits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            for fname, cnt in (("calib_1024.jsonl", 4), ("val_64.jsonl", 2), ("sealed_256.jsonl", 3)):
                (cdir / fname).write_text(
                    "\n".join(json.dumps({"input_ids": [1, 2, 3, 4]}) for _ in range(cnt)) + "\n",
                    encoding="utf-8",
                )
            man = {
                "disjoint_verified": True,
                "eos_token_hits": 0,
                "seq_len": 4,
                "calib_path": str(cdir / "calib_1024.jsonl"),
                "val_path": str(cdir / "val_64.jsonl"),
                "sealed_path": str(cdir / "sealed_256.jsonl"),
                "calib": {"on_policy_frac": 0.0},
            }
            (cdir / "dataset_manifest.json").write_text(json.dumps(man), encoding="utf-8")

            with self.assertRaises(ValueError):
                verify_corpus_manifest_for_cook(cdir, allow_zero_on_policy=False)

            info = verify_corpus_manifest_for_cook(cdir, allow_zero_on_policy=True)
            self.assertEqual(info["calib_jsonl"], cdir / "calib_1024.jsonl")

            ple_dir = cdir / "ple"
            ple_dir.mkdir()
            sp_path = write_ple_splits_manifest(
                ple_dir,
                seq_len=4,
                split_paths=[
                    ("calib", cdir / "calib_1024.jsonl"),
                    ("val", cdir / "val_64.jsonl"),
                    ("sealed", cdir / "sealed_256.jsonl"),
                ],
            )
            sp_obj = json.loads(sp_path.read_text(encoding="utf-8"))
            self.assertEqual(sp_obj["total_seqs"], 9)
            self.assertEqual([s["offset"] for s in sp_obj["splits"]], [0, 4, 6])
            self.assertEqual([s["count"] for s in sp_obj["splits"]], [4, 2, 3])

    def test_qwen4_pack_protocol_provenance_validation(self) -> None:
        from tools.hrnax.qwen4_pack import build_qwen4_v6_quantization_config, validate_qwen4_v6_quantization_config

        qcfg = build_qwen4_v6_quantization_config(
            expert_tier_counts=[[2, 6, 0], [2, 6, 0]],
            attn_tiers=["bf16", "bf16"],
            shared_expert_tier="bf16",
            head_tier="zipf_t8_t4",
            head_t8_rows=128,
            head_tail_codec="dl1_4b_t12",
            protocol={
                "name": "fqp",
                "version": "1.0.0",
                "profile": "quality",
                "corpus_spec": "fqp-corpus-v1",
                "model_spec": "qwen4_35b_a3b@1.0",
            },
        )
        validate_qwen4_v6_quantization_config(qcfg)
        self.assertEqual(qcfg["head_tail_codec"], "dl1_4b_t12")
        self.assertEqual(qcfg["protocol"]["profile"], "quality")

        bad = dict(qcfg)
        bad["protocol"] = dict(qcfg["protocol"], version=" ")
        with self.assertRaises(ValueError):
            validate_qwen4_v6_quantization_config(bad)

    def test_resolve_policy_maps_dl1_override_to_t4_and_supports_dl1_4p5b_l13(self) -> None:
        from tools.hrnax.qwen4_ptq import resolve_qwen4_sku_policy
        from tools.hrnax.qwen4_source import Qwen4TextConfig

        cfg = Qwen4TextConfig()
        pol = resolve_qwen4_sku_policy(
            "q1-dl1",
            cfg,
            t4_codec="dl1_4.5b",
            tier_mse_proxies_override={"t8": 1e-4, "t6": 1.5e-3, "dl1_4.5b": 3.5e-3},
        )
        self.assertAlmostEqual(pol["tier_mse_proxies"]["t4"], 3.5e-3, places=12)
        self.assertEqual(pol["tier_bits"]["t4"], 4.5)

        pol_l13 = resolve_qwen4_sku_policy(
            "q1-dl1",
            cfg,
            t4_codec="dl1_4.5b_l13",
            tier_mse_proxies_override={"t8": 1e-4, "t6": 1.5e-3, "dl1_4.5b_l13": 3.1e-3},
        )
        self.assertAlmostEqual(pol_l13["tier_mse_proxies"]["t4"], 3.1e-3, places=12)
        self.assertEqual(pol_l13["tier_bits"]["t4"], 4.5)

    def test_direct_l1_cuda_hardening_invariants(self) -> None:
        cuda_src = (ROOT / "tools" / "hrnax" / "direct_l1_cuda.py").read_text(encoding="utf-8")
        # C1: f_bits < s_bits guard in both RTN & LDLQ kernels
        self.assertGreaterEqual(cuda_src.count("if (tid < n_states)"), 2)
        self.assertIn('TORCH_CHECK(s_bits >= 2 && s_bits <= 8', cuda_src)
        # C2: static+dynamic SMEM guard for L=13 & no s_cn2 smem bloat
        self.assertIn("RTN_STATIC_SMEM_PAD", cuda_src)
        self.assertIn("dyn_smem + RTN_STATIC_SMEM_PAD > 49152", cuda_src)
        self.assertNotIn("float* s_cn2", cuda_src)
        # C3: 1e30f non-start penalty (no weak 1e9f penalty)
        self.assertNotIn("1e9f", cuda_src)
        self.assertIn("1e30f", cuda_src)
        # P4: SMEM backpointers in weighted Viterbi + v4 extension cache bump
        self.assertIn("hrnax_direct_l1_cuda_v4", cuda_src)
        self.assertIn("rows_per_d", cuda_src)


if __name__ == "__main__":
    unittest.main()
