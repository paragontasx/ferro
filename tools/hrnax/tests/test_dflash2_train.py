#!/usr/bin/env python3
"""Offline stdlib + PyTorch CPU parity tests for DFlash2 INT8-QAT tuning (`train_dflash2.py`)."""

from __future__ import annotations

import json
import math
import os
import py_compile
import subprocess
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


class TestDFlash2Stdlib(unittest.TestCase):
    def test_py_compile_dflash2_modules(self) -> None:
        for rel in (
            "tools/hrnax/train_dflash2.py",
            "tools/hrnax/gen_rollouts_server.py",
            "tools/hrnax/colab_dflash2_tune.py",
            "tools/hrnax/cli.py",
            "tools/hrnax/tests/test_dflash2_train.py",
        ):
            py_compile.compile(os.path.join(REPO_ROOT, rel), doraise=True)

    def test_expected_81_tensors_and_int8_partition(self) -> None:
        from tools.hrnax.train_dflash2 import expected_dflash2_tensors, is_dflash2_int8_tensor

        cfg = {
            "hidden_size": 2304,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 6912,
            "vocab_size": 201024,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "final_logit_softcapping": 30.0,
                "mask_token_id": 200056,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [5, 23, 41, 48],
            },
        }
        specs = expected_dflash2_tensors(cfg)
        self.assertEqual(len(specs), 81)
        int8_names = [k for k in specs if is_dflash2_int8_tensor(k)]
        bf16_names = [k for k in specs if not is_dflash2_int8_tensor(k)]
        self.assertEqual(len(int8_names), 46)
        self.assertEqual(len(bf16_names), 35)
        self.assertEqual(specs["fc.weight"], (2304, 9216))
        self.assertEqual(specs["layers.0.attention_conv.kernel_projection.weight"], (576, 2304))

    def test_quantize_row_i8_and_q4_edge_cases(self) -> None:
        from tools.hrnax.train_dflash2 import (
            SUBNORMAL_SCALE_F16,
            quantize_dflash_row_i8_py,
            quantize_dflash_row_mid_riser_q4_py,
        )

        # Zero row -> scale 0.0 and all zero codes.
        q8_z, s8_z = quantize_dflash_row_i8_py([0.0, 0.0, 0.0, 0.0])
        self.assertEqual(s8_z, 0.0)
        self.assertEqual(q8_z, [0, 0, 0, 0])
        q4_z, s4_z = quantize_dflash_row_mid_riser_q4_py([0.0, 0.0, 0.0, 0.0])
        self.assertEqual(s4_z, 0.0)
        self.assertEqual(q4_z, [0, 0, 0, 0])

        # Subnormal < 1e-7 clamps scale to smallest F16 subnormal (2^-24).
        _q8_s, s8_sub = quantize_dflash_row_i8_py([1e-9, -1e-9])
        self.assertEqual(s8_sub, SUBNORMAL_SCALE_F16)
        _q4_s, s4_sub = quantize_dflash_row_mid_riser_q4_py([1e-9, -1e-9])
        self.assertEqual(s4_sub, SUBNORMAL_SCALE_F16)

        # Half-away-from-zero rounding on 0.5 boundaries for i8.
        row = [127.0, 0.5, -0.5, 1.5, -1.5, -127.0]
        q8, s8 = quantize_dflash_row_i8_py(row)
        self.assertAlmostEqual(s8, 1.0, places=6)
        self.assertEqual(q8, [127, 1, -1, 2, -2, -127])

        # Mid-riser Q4 floor + clamp [-8, 7].
        q4, s4 = quantize_dflash_row_mid_riser_q4_py([-7.5, -0.1, 0.0, 0.9, 7.5])
        self.assertAlmostEqual(s4, 1.0, places=6)
        self.assertEqual(q4, [-8, -1, 0, 0, 7])

    def test_build_hot_vocab_from_counts_and_cli_parse(self) -> None:
        from tools.hrnax.cli import build_parser
        from tools.hrnax.train_dflash2 import build_hot_vocab_from_counts

        hot = build_hot_vocab_from_counts({10: 50, 20: 100, 5: 1}, valid_vocab=32, size=8, pinned_ids=[0, 1, 31])
        self.assertEqual(len(hot), 8)
        self.assertEqual(hot, sorted(hot))
        for tid in (0, 1, 31, 20, 10, 5):
            self.assertIn(tid, hot)

        parser = build_parser()
        ns = parser.parse_args(["cache-dflash", "--pack", "/tmp/p", "--tokens", "/tmp/t.jsonl", "--out", "/tmp/o"])
        self.assertEqual(ns.command, "cache-dflash")
        ns2 = parser.parse_args(
            [
                "train-dflash",
                "--target-pack", "/tmp/p",
                "--init-drafter", "/tmp/d",
                "--train-cache", "/tmp/c",
                "--out-dir", "/tmp/o",
            ]
        )
        self.assertEqual(ns2.command, "train-dflash")
        ns3 = parser.parse_args(
            ["export-dflash", "--checkpoint", "/tmp/c.pt", "--init-drafter", "/tmp/d", "--dst", "/tmp/out"]
        )
        self.assertEqual(ns3.command, "export-dflash")
        ns4 = parser.parse_args(["verify-dflash", "--dir", "/tmp/out", "--require-hot-vocab"])
        self.assertEqual(ns4.command, "verify-dflash")
        self.assertEqual(ns2.cal_weight, 0.0)
        self.assertEqual(ns2.kl_weight, 0.7)
        self.assertEqual(ns2.ce_weight, 0.3)
        self.assertEqual(ns2.init_l2, 0.0)
        self.assertEqual(ns2.max_cached_shards, 32)
        ns5 = parser.parse_args(
            [
                "gen-rollouts-server",
                "--server-url", "http://127.0.0.1:18661",
                "--model-dir", "/tmp/p",
                "--out", "/tmp/out.jsonl",
                "--dev-out", "/tmp/dev.jsonl",
                "--dev-seqs", "16",
            ]
        )
        self.assertEqual(ns5.command, "gen-rollouts-server")
        self.assertEqual(ns5.dev_seqs, 16)

    def test_gen_rollouts_server_mock_resume_split_and_exclusion(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import random
        import threading
        from tools.hrnax.gen_rollouts_server import generate_server_rollouts

        class _MockHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps({"choices": [{"text": "thinking trace and answer"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory(prefix="grs_mock_") as tmp:
                prompts_p = os.path.join(tmp, "prompts.jsonl")
                excl_p = os.path.join(tmp, "excl.jsonl")
                out_p = os.path.join(tmp, "train.jsonl")
                dev_p = os.path.join(tmp, "dev.jsonl")
                man_p = os.path.join(tmp, "manifest.json")

                prompts = [
                    {"domain": "chat_code", "prompt": "Write a Rust interval merge function."},
                    {"domain": "math", "prompt": "Solve x^2 - y^2 = 45 for positive integers."},
                    {"domain": "prose", "prompt": "Explain why ocean currents warm Europe."},
                    {"domain": "multilingual", "prompt": "Explain public key cryptography simply."},
                    {"domain": "prose", "prompt": "Excluded secret prompt string for SHA check."},
                ]
                with open(prompts_p, "w", encoding="utf-8") as f:
                    for p in prompts:
                        f.write(json.dumps(p) + "\n")

                # Pre-populate prompt_idx=0 (resume check) and add exclusion for Excluded prompt.
                with open(excl_p, "w", encoding="utf-8") as f:
                    f.write(json.dumps({"text": "Excluded secret prompt string for SHA check."}) + "\n")

                m1 = generate_server_rollouts(
                    server_url=f"http://127.0.0.1:{port}",
                    model_dir=tmp,
                    out_jsonl=out_p,
                    num_seqs=6,
                    raw_code_frac=0.33,
                    max_new_tokens=32,
                    max_seq_len=256,
                    concurrency=2,
                    exclude_paths=[excl_p],
                    prompts_jsonl=prompts_p,
                    manifest_out=man_p,
                    allow_fallback_tokenizer=True,
                    seed=123,
                )
                self.assertEqual(m1["num_seqs"], 6)
                self.assertTrue(m1["disjoint_verified"])

                # Resume + run stratified split into train & dev.
                m2 = generate_server_rollouts(
                    server_url=f"http://127.0.0.1:{port}",
                    model_dir=tmp,
                    out_jsonl=out_p,
                    dev_out=dev_p,
                    dev_seqs=2,
                    num_seqs=6,
                    raw_code_frac=0.33,
                    max_new_tokens=32,
                    max_seq_len=256,
                    concurrency=2,
                    exclude_paths=[excl_p],
                    prompts_jsonl=prompts_p,
                    manifest_out=man_p,
                    allow_fallback_tokenizer=True,
                    seed=123,
                )
                self.assertEqual(m2["train_seqs"], 4)
                self.assertEqual(m2["dev_seqs"], 2)
                with open(out_p, encoding="utf-8") as f_tr:
                    tr_rows = [json.loads(line) for line in f_tr if line.strip()]
                with open(dev_p, encoding="utf-8") as f_dv:
                    dv_rows = [json.loads(line) for line in f_dv if line.strip()]
                self.assertEqual(len(tr_rows), 4)
                self.assertEqual(len(dv_rows), 2)
                self.assertTrue({r["sha256"] for r in tr_rows}.isdisjoint({r["sha256"] for r in dv_rows}))
                for r in tr_rows + dv_rows:
                    self.assertGreater(r["prompt_len"], 0)
                    self.assertLessEqual(r["prompt_len"], len(r["input_ids"]))

                # Completion-only anchor helper check.
                from tools.hrnax.train_dflash2 import _sample_anchor_starts
                ancs = _sample_anchor_starts(seq_len=40, block_size=8, anchors_per_seq=16, rng=random.Random(1), min_pos=20)
                self.assertTrue(all(a >= 20 for a in ancs))
                ancs_fb = _sample_anchor_starts(seq_len=24, block_size=8, anchors_per_seq=16, rng=random.Random(1), min_pos=20)
                self.assertTrue(ancs_fb and ancs_fb[0] == 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_colab_dflash2_dry_run_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "tools.hrnax.colab_dflash2_tune", "--dry-run", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        plan = json.loads(proc.stdout)
        self.assertTrue(plan["token_false_public_hf"])
        self.assertEqual(plan["target_layer_ids"], [5, 23, 41, 48])
        self.assertEqual(plan["tap_visits"], [4, 22, 40])
        self.assertEqual(plan["tap_final"], "h_final")
        self.assertEqual(plan["env"]["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        names = [s["name"] for s in plan["steps"]]
        for req in (
            "download_public_dflash2_and_tokenizer_token_false",
            "prep_disjoint_train_corpus",
            "cache_train_taps_and_top32",
            "train_dflash2_int8_qat",
            "export_and_verify_dflash2",
            "verify_exported_dflash2",
        ):
            self.assertIn(req, names)


def _write_synthetic_dflash2_dir(out_dir: str, text_cfg: dict, target_layer_ids: list[int], seed: int = 123) -> dict:
    from tools.hrnax.inkling2_source import f32_to_bf16_bytes_np
    from tools.hrnax.pack_writer import write_safetensors_file
    from tools.hrnax.train_dflash2 import expected_dflash2_tensors

    rng = np.random.default_rng(seed)
    h = int(text_cfg["hidden_size"])
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "block_size": 4,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": 30.0,
            "mask_token_id": int(text_cfg["unpadded_vocab_size"]) - 1,
            "selector_rank": 32,
            "selector_softcap_mode": "after_correction",
            "selector_top_k": 16,
            "target_layer_ids": list(target_layer_ids),
        },
        "dtype": "bfloat16",
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": h,
        "intermediate_size": 256,
        "is_causal": False,
        "max_position_embeddings": 1024,
        "model_type": "qwen3",
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": 32,
        "tie_word_embeddings": False,
        "vocab_size": int(text_cfg["vocab_size"]),
    }
    specs = expected_dflash2_tensors(cfg)
    entries = []
    for name, shape in specs.items():
        if name.endswith("norm.weight") or name.endswith("_norm.weight"):
            arr = np.ones(shape, dtype=np.float32) + rng.normal(0.0, 0.02, shape).astype(np.float32)
        elif name.endswith("base_kernel"):
            arr = np.zeros(shape, dtype=np.float32)
            arr[:, 0, :] = 1.0
        else:
            arr = (rng.normal(0.0, 0.04, shape)).astype(np.float32)
        entries.append((name, "BF16", shape, f32_to_bf16_bytes_np(arr)))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    write_safetensors_file(os.path.join(out_dir, "model.safetensors"), entries)
    return cfg


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "PyTorch + NumPy required for DFlash2 CPU parity suite")
class TestDFlash2Torch(unittest.TestCase):
    def test_quantizers_bit_exact_with_rust_oracles(self) -> None:
        from tools.hrnax.train_dflash2 import (
            quantize_dflash_row_i8_py,
            quantize_dflash_row_mid_riser_q4_py,
            quantize_row_i8_hard,
            quantize_row_mid_riser_q4_hard,
        )

        rows = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1e-9, -1e-9, 0.0, 5e-10, 0.0, 0.0],
            [127.0, 0.5, -0.5, 1.5, -1.5, -127.0],
            [-7.5, -0.25, 0.0, 0.99, 7.5, 3.25],
        ]
        # Round-trip through BF16 for i8 since `quantize_row_i8` reads BF16 bytes in Rust.
        w_bf16 = torch.tensor(rows, dtype=torch.bfloat16)
        w_f32_from_bf16 = w_bf16.to(torch.float32)
        got_i8 = quantize_row_i8_hard(w_bf16)
        for r_idx in range(len(rows)):
            q_py, s_py = quantize_dflash_row_i8_py(w_f32_from_bf16[r_idx].tolist())
            exp_row = torch.tensor([float(q) * s_py for q in q_py], dtype=torch.float32)
            self.assertTrue(torch.equal(got_i8[r_idx], exp_row), f"i8 mismatch row {r_idx}")

        w_f32 = torch.tensor(rows, dtype=torch.float32)
        got_q4 = quantize_row_mid_riser_q4_hard(w_f32)
        for r_idx in range(len(rows)):
            q_py, s_py = quantize_dflash_row_mid_riser_q4_py(rows[r_idx])
            exp_row = torch.tensor(
                [0.0 if s_py == 0.0 else s_py * (float(q) + 0.5) for q in q_py],
                dtype=torch.float32,
            )
            self.assertTrue(torch.equal(got_q4[r_idx], exp_row), f"q4 mismatch row {r_idx}")

    def test_tap_alignment_h_final_vs_h_v_last_and_core_reentry_guard(self) -> None:
        from tools.hrnax.calibrate import calibrate_checkpoint_torch
        from tools.hrnax.pack_writer import build_v4_pack_from_v1, quantize_inkling2_to_hrnax
        from tools.hrnax.qad import get_direct_ste_model_cls
        from tools.hrnax.tests.test_oracle_parity import build_tiny_native_inkling2_checkpoint
        from tools.hrnax.train_dflash2 import resolve_dflash2_tap_visits

        with tempfile.TemporaryDirectory(prefix="df2_taps_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            v1_dir = os.path.join(tmp, "v1")
            v4_dir = os.path.join(tmp, "v4")
            build_tiny_native_inkling2_checkpoint(src_dir, seed=20261128)
            seqs = [[2, 16, 30, 44, 58, 72, 86, 100], [4, 20, 36, 52, 68, 84, 100, 116]]
            cal = calibrate_checkpoint_torch(src_dir, seqs, device="cpu", batch_seqs=2, chunk_experts=4, min_expert_hits=2)
            quantize_inkling2_to_hrnax(src_dir, v1_dir, calib=cal, chunk_experts=4, min_expert_hits=2, clip_steps=4, backend="torch", device="cpu")
            build_v4_pack_from_v1(v1_dir, v4_dir, attn_t4_layers=[3], head_tier="zipf_t8_t4", head_t8_rows=256)

            DirectSTE = get_direct_ste_model_cls()
            trunk = DirectSTE(v4_dir, device="cpu", lora_rank_t8=0, lora_rank_t4=0, train_norms=False)
            trunk.eval()

            # Tiny schedule has 6 visits: v0(L0), v1(L1 p0), v2(L2 p0), v3(L1 p1 core_start), v4(L2 p1), v5(L3).
            self.assertEqual(resolve_dflash2_tap_visits(trunk.tcfg, [1, 4, 5, 6]), (0, 3, 4))
            with self.assertRaises(ValueError):
                resolve_dflash2_tap_visits(trunk.tcfg, [1, 3, 5, 6])  # v3 is core_start reentry!

            with torch.no_grad():
                _h_rot, h_final, taps = trunk.forward_unembed_rot_batch(
                    seqs[:1], use_checkpoint=False, tap_visits=(0, 3, 4, 5), return_hidden=True
                )
            # Final tap 6 MUST be `h_final` (after output_query + final_norm), NOT `taps[5]`.
            rel = float((h_final - taps[5]).norm().item() / max(float(h_final.norm().item()), 1e-12))
            self.assertGreater(rel, 0.1)

    def test_dflash2_forward_parity_and_end_to_end_cpu_pipeline(self) -> None:
        from tools.hrnax.calibrate import calibrate_checkpoint_torch
        from tools.hrnax.pack_writer import build_v4_pack_from_v1, quantize_inkling2_to_hrnax
        from tools.hrnax.tests.test_oracle_parity import build_tiny_native_inkling2_checkpoint
        from tools.hrnax.train_dflash2 import (
            FrozenHrnaxEmbedAndHead,
            build_dflash2_model_cls,
            cache_hrnax_dflash_data,
            export_dflash2_checkpoint,
            train_dflash2_qat,
            verify_dflash2_dir,
        )

        with tempfile.TemporaryDirectory(prefix="df2_e2e_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            v1_dir = os.path.join(tmp, "v1")
            v4_dir = os.path.join(tmp, "v4")
            init_df = os.path.join(tmp, "init_df")
            train_jsonl = os.path.join(tmp, "train.jsonl")
            dev_jsonl = os.path.join(tmp, "dev.jsonl")
            train_cache = os.path.join(tmp, "train_cache")
            dev_cache = os.path.join(tmp, "dev_cache")
            train_out = os.path.join(tmp, "train_out")
            export_dir = os.path.join(tmp, "exported_df")

            cfg = build_tiny_native_inkling2_checkpoint(src_dir, seed=20261129)
            calib_seqs = [[2, 16, 30, 44, 58, 72, 86, 100], [4, 20, 36, 52, 68, 84, 100, 116]]
            train_seqs = [
                [1, 7, 19, 31, 42, 65, 99, 121, 140, 155, 170, 185, 200, 215, 230, 245],
                [5, 13, 27, 42, 71, 88, 99, 150, 162, 174, 186, 198, 210, 222, 234, 246],
            ]
            dev_seqs = [
                [3, 9, 21, 33, 45, 67, 89, 111, 133, 155, 177, 199, 221, 243, 265, 287],
            ]
            with open(train_jsonl, "w", encoding="utf-8") as f:
                for s in train_seqs:
                    f.write(json.dumps({"input_ids": s, "prompt_len": 6}) + "\n")
            with open(dev_jsonl, "w", encoding="utf-8") as f:
                for s in dev_seqs:
                    f.write(json.dumps({"input_ids": s, "prompt_len": 6}) + "\n")

            cal = calibrate_checkpoint_torch(src_dir, calib_seqs, device="cpu", batch_seqs=2, chunk_experts=4, min_expert_hits=2)
            quantize_inkling2_to_hrnax(src_dir, v1_dir, calib=cal, chunk_experts=4, min_expert_hits=2, clip_steps=4, backend="torch", device="cpu")
            build_v4_pack_from_v1(v1_dir, v4_dir, attn_t4_layers=[3], head_tier="zipf_t8_t4", head_t8_rows=256)
            df_cfg = _write_synthetic_dflash2_dir(init_df, cfg["text_config"], target_layer_ids=[1, 4, 5, 6], seed=99)

            # Verify loop-by-loop conv2tap + sliding window + selector parity against scalar reference.
            DFlash2TrainModel = build_dflash2_model_cls()
            m = DFlash2TrainModel.from_pretrained_dir(init_df, device="cpu", quant_mode="hard_i8")
            m.eval()
            eh = FrozenHrnaxEmbedAndHead(v4_dir, device="cpu")
            with torch.no_grad():
                taps = torch.randn((10, 4 * 256), dtype=torch.float32)
                pos = torch.arange(10, dtype=torch.long)
                kv = m.encode_context(taps, pos)
                blk_ids = torch.tensor([[12, df_cfg["dflash_config"]["mask_token_id"], 499, 499]], dtype=torch.long)
                pred_h = m.forward_blocks(kv, eh.embed_normed(blk_ids), torch.tensor([5], dtype=torch.long))
                self.assertEqual(tuple(pred_h.shape), (1, 3, 256))
                self.assertTrue(torch.isfinite(pred_h).all())

                # Independent reference for `after_correction` softcap + greedy walk.
                logits = eh.head_logits_full(pred_h)
                vals, cands = torch.topk(logits, k=16, dim=-1)
                lat = m.score_selector_lattice(pred_h, vals, cands, torch.tensor([12]))
                walk = m.greedy_walk_tokens(cands, lat)
                hp = torch.nn.functional.linear(pred_h, m.weights[m._pkey("candidate_selector.hidden_projection.weight")].to(torch.bfloat16).to(torch.float32))
                pred_cb = m.weights[m._pkey("candidate_selector.predecessor_codebook")].to(torch.bfloat16).to(torch.float32)
                succ_cb = m.weights[m._pkey("candidate_selector.successor_codebook")].to(torch.bfloat16).to(torch.float32)
                prev_tok = 12
                for s in range(3):
                    a_vec = pred_cb[prev_tok] * hp[0, s]
                    sc_row = []
                    for c in range(16):
                        cid = int(cands[0, s, c].item())
                        edge = float(torch.dot(a_vec, succ_cb[cid]).item())
                        sc_row.append(30.0 * math.tanh((float(vals[0, s, c].item()) + edge) / 30.0))
                    best_c = max(range(16), key=lambda idx: sc_row[idx])
                    prev_tok = int(cands[0, s, best_c].item())
                    self.assertEqual(int(walk[0, s].item()), prev_tok)

            # Stage 1: Cache taps + top-32 logits + 384-entry hot_vocab.
            c_tr = cache_hrnax_dflash_data(
                v4_dir, train_jsonl, train_cache, target_layer_ids=[1, 4, 5, 6],
                top_k=32, batch_seqs=2, shard_seqs=2, hot_vocab_sizes=(384,), device="cpu",
            )
            self.assertEqual(c_tr["tap_visits_0based"], [0, 3, 4])
            self.assertIn("384", c_tr["hot_vocab_files"])
            hot_json = c_tr["hot_vocab_files"]["384"]
            cache_hrnax_dflash_data(
                v4_dir, dev_jsonl, dev_cache, target_layer_ids=[1, 4, 5, 6],
                top_k=32, batch_seqs=1, shard_seqs=2, hot_vocab_sizes=(), device="cpu",
            )

            # Stage 2: 5-step INT8-STE QAT training on CPU -> loss drops, zero NaNs, sharpness + LRU + init_l2.
            from unittest.mock import patch
            from tools.hrnax.train_dflash2 import CachedDFlashDataset

            ds_probe = CachedDFlashDataset(train_cache)
            self.assertEqual([rec[3] for rec in ds_probe.index], [6, 6])

            orig_load = CachedDFlashDataset.load_shard
            load_calls = {"n": 0}

            def _counted_load(self_ds, shard_idx):
                load_calls["n"] += 1
                return orig_load(self_ds, shard_idx)

            with patch.object(CachedDFlashDataset, "load_shard", _counted_load):
                tr_res = train_dflash2_qat(
                    target_pack_dir=v4_dir,
                    init_drafter_dir=init_df,
                    train_cache_dir=train_cache,
                    dev_cache_dir=dev_cache,
                    hot_vocab_path=hot_json,
                    out_dir=train_out,
                    steps=5,
                    anchors_per_seq=2,
                    grad_accum_seqs=2,
                    lr=5e-4,
                    cal_weight=0.0,
                    init_l2=0.05,
                    completion_only=True,
                    max_cached_shards=4,
                    eval_every_steps=5,
                    save_every_steps=5,
                    seed=11,
                    device="cpu",
                )
            # 1 train shard (cached across all 5 steps) + 2 dev eval passes (step 0 & step 5) = 3 total loads.
            self.assertEqual(load_calls["n"], 3)
            self.assertTrue(tr_res["ok"])
            self.assertLess(tr_res["history"][-1]["loss"], tr_res["history"][0]["loss"])
            self.assertEqual(tr_res["history"][-1]["l_cal"], 0.0)
            self.assertGreater(tr_res["history"][-1]["l_l2"], 0.0)
            self.assertIn("mean_top1_prob", tr_res["baseline_dev_eval"])
            self.assertIn("mean_slot0_top1_prob", tr_res["baseline_dev_eval"])
            self.assertIsNotNone(tr_res["best_tok_per_round"])

            # Stage 3: Export to BF16 safetensors + verify 0.000000 STE-vs-hard-INT8 delta.
            exp_res = export_dflash2_checkpoint(
                checkpoint_path=tr_res["best_checkpoint"],
                init_drafter_dir=init_df,
                dst_dir=export_dir,
                hot_vocab_path=hot_json,
                device="cpu",
            )
            self.assertTrue(exp_res["ok"])
            self.assertEqual(exp_res["export_max_abs_delta"], 0.0)
            self.assertEqual(exp_res["hot_vocab_len"], 384)
            ver = verify_dflash2_dir(export_dir, require_hot_vocab=True)
            self.assertTrue(ver["ok"])


if __name__ == "__main__":
    unittest.main()
