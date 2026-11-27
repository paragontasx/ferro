#!/usr/bin/env python3
"""Unit tests for HR-NAX Q1: blocked Gauss-Seidel coordinate-descent rounding, exact per-layer
T8 sensitivity map, 3-stage sequential error-compensated PTQ (+ loop refit), and KV-cached
batched on-policy rollout generation.
"""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


class TestQ1Stdlib(unittest.TestCase):
    def test_py_compile_q1_modules(self) -> None:
        for rel in (
            "tools/hrnax/quant.py",
            "tools/hrnax/calibrate.py",
            "tools/hrnax/pack_writer.py",
            "tools/hrnax/sensitivity.py",
            "tools/hrnax/rollouts.py",
            "tools/hrnax/cli.py",
            "tools/hrnax/tests/test_q1_ptq.py",
        ):
            py_compile.compile(os.path.join(REPO_ROOT, rel), doraise=True)

    def test_cli_parses_q1_subcommands(self) -> None:
        from tools.hrnax.cli import build_parser

        p = build_parser()
        a1 = p.parse_args(
            [
                "quantize",
                "--src",
                "/tmp/s",
                "--dst",
                "/tmp/d",
                "--sequential",
                "--loop-refit",
                "--cd-iters",
                "3",
                "--gha-iters",
                "12",
                "--t8-layers",
                "9,10,13",
                "--t8-down-layers",
                "6,7,8",
            ]
        )
        self.assertTrue(a1.sequential)
        self.assertTrue(a1.loop_refit)
        self.assertEqual(a1.cd_iters, 3)
        self.assertEqual(a1.gha_iters, 12)
        self.assertEqual(a1.t8_layers, "9,10,13")
        self.assertEqual(a1.t8_down_layers, "6,7,8")

        a2 = p.parse_args(
            [
                "sensitivity",
                "--src",
                "/tmp/s",
                "--pack",
                "/tmp/p",
                "--eval-tokens",
                "/tmp/e.jsonl",
                "--max-greedy-k",
                "6",
            ]
        )
        self.assertEqual(a2.command, "sensitivity")
        self.assertEqual(a2.max_greedy_k, 6)

        a3 = p.parse_args(
            [
                "gen-rollouts",
                "--src",
                "/tmp/s",
                "--out",
                "/tmp/r.jsonl",
                "--num-seqs",
                "64",
                "--max-new-tokens",
                "128",
            ]
        )
        self.assertEqual(a3.command, "gen-rollouts")
        self.assertEqual(a3.num_seqs, 64)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "PyTorch + NumPy required for Q1 torch tests")
class TestQ1Torch(unittest.TestCase):
    def test_coord_descent_monotonically_reduces_hessian_mse(self) -> None:
        from tools.hrnax.quant import (
            dequant_hrnax_torch,
            quantize_experts_batch_torch,
            quantize_linear_hrnax_torch,
        )
        from tools.hrnax.rotation import full_row_rotate_torch

        torch.manual_seed(20261126)
        b_cnt, n, k = 3, 48, 256
        # Correlated inputs -> non-diagonal Hessian where CD shines over single-pass GPTQ.
        x_act = torch.randn((b_cnt, 512, k), dtype=torch.float64)
        mix = torch.randn((k, k), dtype=torch.float64) / (k**0.5)
        x_corr = x_act @ mix
        h_raw_b = torch.bmm(x_corr.transpose(1, 2), x_corr) / 512.0
        w_raw_b = torch.randn((b_cnt, n, k), dtype=torch.float64) * 0.25
        su_inv_b = torch.ones((b_cnt, k), dtype=torch.float16)

        res0 = quantize_experts_batch_torch(
            w_raw_b, su_inv_b, h_raw_b=h_raw_b, bits=4, use_gptq=True, refit_scale=True, cd_iters=0
        )
        res2 = quantize_experts_batch_torch(
            w_raw_b, su_inv_b, h_raw_b=h_raw_b, bits=4, use_gptq=True, refit_scale=True, cd_iters=3
        )

        # Evaluate exact FP64 damped Hessian MSE per row on both.
        h_rot = full_row_rotate_torch(full_row_rotate_torch(h_raw_b).transpose(-2, -1))
        h_rot = 0.5 * (h_rot + h_rot.transpose(-2, -1))
        mean_diag = torch.diagonal(h_rot, dim1=-2, dim2=-1).clamp(min=0.0).mean(dim=-1)
        lam = torch.clamp(0.01 * mean_diag, min=1e-6).reshape(b_cnt, 1, 1)
        h_d = h_rot + lam * torch.eye(k, dtype=torch.float64).unsqueeze(0)

        w_rot = res0["w_rot"]
        wh0 = dequant_hrnax_torch(res0["hrq_w"], res0["hrq_s"], bits=4, dtype=torch.float64)
        wh2 = dequant_hrnax_torch(res2["hrq_w"], res2["hrq_s"], bits=4, dtype=torch.float64)
        e0 = (torch.bmm(w_rot - wh0, h_d) * (w_rot - wh0)).sum(dim=2)
        e2 = (torch.bmm(w_rot - wh2, h_d) * (w_rot - wh2)).sum(dim=2)

        # Strictly non-increasing on EVERY single row, and strictly better overall!
        self.assertTrue(bool((e2 <= e0 + 1e-12).all().item()))
        self.assertLess(float(e2.sum().item()), float(e0.sum().item()))

        # Also verify 2D `quantize_linear_hrnax_torch` matches item 0 of batched path closely.
        r_single = quantize_linear_hrnax_torch(
            w_raw_b[0], su_inv_b[0], h_raw=h_raw_b[0], bits=4, use_gptq=True, refit_scale=True, cd_iters=3
        )
        wh_s = dequant_hrnax_torch(r_single["hrq_w"], r_single["hrq_s"], bits=4, dtype=torch.float64)
        es = (((w_rot[0] - wh_s) @ h_d[0]) * (w_rot[0] - wh_s)).sum(dim=1)
        self.assertTrue(bool((es <= e0[0] + 1e-12).all().item()))

    def test_gha_sign_alignment_strictly_reduces_t4_mse(self) -> None:
        from tools.hrnax.quant import (
            dequant_hrnax_torch,
            optimize_gha_signs_batch_torch,
            quantize_experts_batch_torch,
        )

        torch.manual_seed(20261127)
        b_cnt, n, k = 4, 64, 256
        # Structured outlier matrix (correlated columns that constructively interfere under H128).
        base = torch.randn((b_cnt, n, k), dtype=torch.float32) * 0.2
        spike_u = torch.randn((b_cnt, n, 4), dtype=torch.float32) * 1.5
        spike_v = torch.randn((b_cnt, 4, k), dtype=torch.float32) * 0.4
        w_raw_b = base + torch.bmm(spike_u, spike_v)
        su_mag = (0.5 + torch.rand((b_cnt, k), dtype=torch.float32)).to(torch.float16)
        su_sgn = torch.where(torch.randn((b_cnt, k)) < 0, -1.0, 1.0).to(torch.float16)
        su_in = (su_mag * su_sgn).to(torch.float16)

        su_opt = optimize_gha_signs_batch_torch(
            w_raw_b, su_in, bits=4, gha_iters=12, num_random=6, shared=False, seed=42
        )
        # Magnitudes must be bit-identical in F16!
        self.assertTrue(torch.equal(su_opt.abs(), su_in.abs()))

        # Compare exact T4 quantization MSE (no GPTQ, pure rotation+clipped RTN).
        r0 = quantize_experts_batch_torch(w_raw_b, su_in, h_raw_b=None, bits=4, use_gptq=False)
        r1 = quantize_experts_batch_torch(w_raw_b, su_opt, h_raw_b=None, bits=4, use_gptq=False)
        e0 = ((r0["w_rot"] - dequant_hrnax_torch(r0["hrq_w"], r0["hrq_s"], bits=4, dtype=torch.float64)) ** 2).sum(
            dim=(1, 2)
        )
        e1 = ((r1["w_rot"] - dequant_hrnax_torch(r1["hrq_w"], r1["hrq_s"], bits=4, dtype=torch.float64)) ** 2).sum(
            dim=(1, 2)
        )
        self.assertTrue(bool((e1 <= e0 + 1e-9).all().item()))
        self.assertLess(float(e1.sum().item()), float(e0.sum().item()))

        # Also test shared=True mode (`gate_up`).
        su_sh_in = su_in[0]
        su_sh_opt = optimize_gha_signs_batch_torch(
            w_raw_b, su_sh_in, bits=4, gha_iters=8, num_random=4, shared=True, seed=77
        )
        self.assertEqual(tuple(su_sh_opt.shape), (k,))
        self.assertTrue(torch.equal(su_sh_opt.abs(), su_sh_in.abs()))

    def test_batched_hessian_torch_matches_numpy_exact(self) -> None:
        from tools.hrnax.calibrate import CalibrationResult, LayerCalibStats

        rng = np.random.default_rng(20261126)
        ne, h, inter = 8, 32, 16
        a_gu = rng.normal(size=(64, h))
        gu_layer_h = a_gu.T @ a_gu
        gu_sq = np.abs(rng.normal(size=(ne, h))) * 10.0 + 1.0
        dn_h = np.zeros((ne, inter, inter), dtype=np.float32)
        for e in range(ne):
            m = rng.normal(size=(24, inter)).astype(np.float32)
            dn_h[e] = m.T @ m
        hits = np.array([0, 5, 32, 64, 128, 1, 63, 200], dtype=np.int64)
        st = LayerCalibStats(
            layer=0,
            is_full=False,
            gu_layer_h=gu_layer_h,
            gu_layer_sq=np.diag(gu_layer_h).copy(),
            gu_layer_tokens=64,
            gu_expert_h=None,
            gu_expert_sq=gu_sq,
            down_expert_h=dn_h,
            down_expert_sq=np.abs(rng.normal(size=(ne, inter))) + 1.0,
            expert_hits=hits,
        )
        cal = CalibrationResult(layers={0: st}, unembed_h=None, unembed_sq=None, unembed_tokens=0, coverage={})
        gu_batch = cal.effective_gu_hessian_batch_torch(0, 0, ne, min_expert_hits=64, device="cpu").numpy()
        dn_batch = cal.effective_down_hessian_batch_torch(0, 0, ne, min_expert_hits=64, device="cpu").numpy()
        for e in range(ne):
            gu_ref = cal.effective_gu_hessian(0, e, min_expert_hits=64)
            dn_ref = cal.effective_down_hessian(0, e, min_expert_hits=64)
            self.assertLess(float(np.max(np.abs(gu_batch[e] - gu_ref))), 1e-11)
            self.assertLess(float(np.max(np.abs(dn_batch[e] - dn_ref))), 1e-11)

    def test_sensitivity_sequential_ptq_and_kv_generate_parity(self) -> None:
        from tools.hrnax.calibrate import FastInkling2GPU, calibrate_checkpoint_torch
        from tools.hrnax.eval_kl import eval_whole_model_kl
        from tools.hrnax.pack_writer import (
            quantize_inkling2_sequential_torch,
            quantize_inkling2_to_hrnax,
            verify_hrnax_pack,
        )
        from tools.hrnax.rollouts import generate_thinking_rollouts
        from tools.hrnax.sensitivity import run_layer_sensitivity
        from tools.hrnax.tests.test_oracle_parity import build_tiny_native_inkling2_checkpoint

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory(prefix="hrnax_q1_test_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            ptq_base = os.path.join(tmp, "ptq_base")
            ptq_seq = os.path.join(tmp, "ptq_seq")
            roll_jsonl = os.path.join(tmp, "rollouts.jsonl")
            roll_man = os.path.join(tmp, "rollouts_man.json")
            prompts_jsonl = os.path.join(tmp, "prompts.jsonl")

            build_tiny_native_inkling2_checkpoint(src_dir, seed=20261126)

            calib_seqs = [
                [2, 16, 30, 44, 58, 72, 86, 100, 114, 128],
                [4, 20, 36, 52, 68, 84, 100, 116, 132, 148],
                [7, 19, 31, 43, 55, 67, 79, 91, 103, 115],
                [11, 23, 35, 47, 59, 71, 83, 95, 107, 119],
            ]
            eval_seqs = [
                [3, 17, 31, 45, 59, 73, 87, 101],
                [9, 25, 41, 57, 73, 89, 105, 121],
            ]

            # 1. KV-cached `generate_batch` exact parity against full `forward_logits_batch`!
            with FastInkling2GPU(src_dir, act_f16=False, torch_device=dev) as runner:
                var_prompts = [
                    [5, 12, 29, 44, 61],
                    [8, 19, 33, 47, 62, 77, 91, 105],
                ]
                gens, final_logits = runner.generate_batch(
                    var_prompts,
                    max_new_tokens=6,
                    temperature=0.0,
                    eos_token_ids=(999999,),
                    seed=123,
                    return_final_logits=True,
                )
                self.assertEqual(len(gens[0]), 6)
                self.assertEqual(len(gens[1]), 6)

                # Verify step-by-step greedy output matches full non-cached forward on `[prompt + gen[:-1]]`!
                full_seqs = [p + g[:-1] for p, g in zip(var_prompts, gens)]
                ref_logits = runner.forward_logits_batch(full_seqs, compute_logits=True)
                for b in range(2):
                    l_ref = torch.from_numpy(ref_logits[b][-1]).to(final_logits.device)
                    l_kv = final_logits[b]
                    rel_err = float((l_kv - l_ref).norm().item() / max(float(l_ref.norm().item()), 1e-12))
                    self.assertLess(rel_err, 1e-4, f"KV decode logit parity failed on seq {b}: rel={rel_err}")
                    self.assertEqual(int(l_ref.argmax().item()), gens[b][-1])

            # 2. Standard PTQ pack -> sensitivity sweep
            calib = calibrate_checkpoint_torch(src_dir, calib_seqs, device=dev, min_expert_hits=1, batch_seqs=4)
            quantize_inkling2_to_hrnax(
                src_dir=src_dir,
                dst_dir=ptq_base,
                calib=calib,
                backend="torch",
                device=dev,
                min_expert_hits=1,
            )
            self.assertTrue(verify_hrnax_pack(ptq_base)["ok"])

            sens = run_layer_sensitivity(
                src_dir=src_dir,
                pack_dir=ptq_base,
                sequences=eval_seqs,
                max_greedy_k=2,
                top_k_logits=32,
                batch_seqs=2,
                device=dev,
            )
            self.assertEqual(len(sens["single_layer"]), 4)  # tiny checkpoint has 4 layers
            self.assertEqual(len(sens["single_layer_down"]), 4)
            self.assertGreaterEqual(len(sens["pareto_down"]), 1)
            self.assertLess(
                sens["all_experts_native_floor"]["mean_kl_nats"],
                sens["baseline"]["mean_kl_nats"],
            )
            self.assertGreaterEqual(len(sens["pareto"]), 3)

            # 3. 3-stage sequential PTQ + loop_refit + CD + GHA + selective T8 & down_proj-only T8!
            seq_sum, seq_cov = quantize_inkling2_sequential_torch(
                src_dir=src_dir,
                dst_dir=ptq_seq,
                sequences=calib_seqs,
                t8_expert_layers=[sens["ranked_layers"][0]],
                cd_iters=2,
                gha_iters=6,
                loop_refit=True,
                batch_seqs=2,
                min_expert_hits=1,
                device=dev,
            )
            self.assertTrue(verify_hrnax_pack(ptq_seq)["ok"])
            self.assertTrue(seq_cov["sequential"])
            self.assertTrue(seq_cov["loop_refit"])
            self.assertEqual(seq_cov["gha_iters"], 6)

            kl_base = eval_whole_model_kl(src_dir, ptq_base, eval_seqs, batch_seqs=2, torch_device=dev)
            kl_seq = eval_whole_model_kl(src_dir, ptq_seq, eval_seqs, batch_seqs=2, torch_device=dev)
            self.assertLess(kl_seq["mean_kl_nats"], kl_base["mean_kl_nats"])

            # 3b. Mixed-tier pack (`gate_up=T4`, `down=T8` on all layers): verify & strict KL drop.
            ptq_dn = os.path.join(tmp, "ptq_dn_only")
            dn_sum = quantize_inkling2_to_hrnax(
                src_dir=src_dir,
                dst_dir=ptq_dn,
                calib=calib,
                t8_down_expert_layers=[0, 1, 2, 3],
                backend="torch",
                device=dev,
                min_expert_hits=1,
            )
            self.assertTrue(verify_hrnax_pack(ptq_dn)["ok"])
            self.assertEqual(dn_sum["quantization_config"].get("t8_down_expert_layers"), [0, 1, 2, 3])
            kl_dn = eval_whole_model_kl(src_dir, ptq_dn, eval_seqs, batch_seqs=2, torch_device=dev)
            self.assertLess(kl_dn["mean_kl_nats"], kl_base["mean_kl_nats"])

            # 4. On-policy rollout generator (offline fallback tokenizer + local prompts)
            with open(prompts_jsonl, "w", encoding="utf-8") as f:
                for i in range(4):
                    f.write(json.dumps({"domain": "prose", "prompt": f"Explain concept {i} cleanly."}) + "\n")
            man = generate_thinking_rollouts(
                src_dir=src_dir,
                out_jsonl=roll_jsonl,
                num_seqs=4,
                raw_code_frac=0.0,
                max_new_tokens=6,
                max_seq_len=64,
                batch_seqs=2,
                temperature=0.0,
                prompts_jsonl=prompts_jsonl,
                manifest_out=roll_man,
                allow_fallback_tokenizer=True,
                fallback_vocab_size=256,
                device=dev,
            )
            self.assertEqual(man["num_seqs"], 4)
            self.assertTrue(man["disjoint_verified"])
            self.assertTrue(os.path.isfile(roll_man))


if __name__ == "__main__":
    unittest.main()
