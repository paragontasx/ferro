#!/usr/bin/env python3
"""Offline stdlib + PyTorch CPU tests for Qwen4-35B-A3B DFlash2 on-policy pipeline & HotHead."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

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


def _write_tiny_qwen4_dflash2(
    out_dir: str,
    *,
    vocab_size: int = 256,
    hidden_size: int = 128,
    num_layers: int = 2,
    tap_ids: List[int] = (0, 1, 2),
    is_causal: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    from tools.hrnax.inkling2_source import f32_to_bf16_bytes_np
    from tools.hrnax.pack_writer import _write_sha256sums, write_safetensors_file
    from tools.hrnax.train_dflash2 import expected_dflash2_tensors

    rng = np.random.default_rng(seed)
    cfg: Dict[str, Any] = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "draft_vocab_size": vocab_size,
        "max_position_embeddings": 2048,
        "num_hidden_layers": num_layers,
        "intermediate_size": hidden_size * 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden_size // 4,
        "rms_norm_eps": 1e-6,
        "sliding_window": 64,
        "is_causal": bool(is_causal),
        "rope_theta": 10000000.0,
        "dflash_config": {
            "block_size": 4,
            "target_layer_ids": list(tap_ids),
            "mask_token_id": vocab_size - 1,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 4,
            "final_logit_softcapping": None,
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    specs = expected_dflash2_tensors(cfg)
    entries = []
    for name, shape in sorted(specs.items()):
        arr = (rng.standard_normal(shape).astype(np.float32) * 0.05)
        if name.endswith(".weight") and len(shape) == 1:
            arr = np.ones(shape, dtype=np.float32)
        entries.append((name, "BF16", shape, f32_to_bf16_bytes_np(arr)))
    write_safetensors_file(os.path.join(out_dir, "model.safetensors"), entries)
    _write_sha256sums(out_dir)
    return cfg


class TestQwen4HotVocabAndRunbookStdlib(unittest.TestCase):
    def test_default_qwen4_pinned_ids_does_not_overpin_inkling_range(self) -> None:
        from tools.hrnax.build_hot_vocab import QWEN4_SPECIAL_RANGE_START, QWEN4_VOCAB_SIZE, default_qwen4_pinned_ids

        pinned = default_qwen4_pinned_ids(QWEN4_VOCAB_SIZE, tokenizer_special_ids=[248044, 248077], pin_bytes=True)
        # 0..256 (256) + 248044..248320 (276) = 532 tokens (NOT 48,320 from Inkling's 200000!).
        self.assertEqual(len(pinned), 256 + (QWEN4_VOCAB_SIZE - QWEN4_SPECIAL_RANGE_START))
        self.assertIn(0, pinned)
        self.assertIn(255, pinned)
        self.assertNotIn(200000, pinned)
        self.assertIn(248044, pinned)
        self.assertIn(248077, pinned)
        self.assertIn(248319, pinned)

    def test_load_qwen4_tokenizer_special_ids_and_cli_from_zipf_perm(self) -> None:
        from tools.hrnax.build_hot_vocab import (
            load_qwen4_tokenizer_special_ids,
            main as hot_main,
            read_zipf_vocab_perm_from_pack,
        )
        from tools.hrnax.qwen4_pack import write_synthetic_tiny_qwen4_v6_pack

        if not HAS_NUMPY:
            self.skipTest("numpy not installed")

        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td) / "s1_pack"
            write_synthetic_tiny_qwen4_v6_pack(pack_dir, sku="s1", seed=77)
            (pack_dir / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "added_tokens_decoder": {
                            "250": {"content": "<|im_start|>", "special": True},
                            "251": {"content": "<|im_end|>", "special": True},
                        }
                    }
                ),
                encoding="utf-8",
            )
            sp = load_qwen4_tokenizer_special_ids(pack_dir)
            self.assertEqual(sp, {250, 251})
            perm = read_zipf_vocab_perm_from_pack(pack_dir)
            self.assertEqual(len(perm), 256)

            out_hv = Path(td) / "hot_vocab_128.json"
            rep_p = Path(td) / "rep.json"
            rc = hot_main(
                [
                    "--from-zipf-perm",
                    str(pack_dir),
                    "--model-family",
                    "qwen4",
                    "--size",
                    "128",
                    "--output",
                    str(out_hv),
                    "--report-out",
                    str(rep_p),
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            ids = json.loads(out_hv.read_text(encoding="utf-8"))
            self.assertEqual(len(ids), 128)
            self.assertEqual(ids, sorted(set(ids)))
            self.assertIn(250, ids)
            self.assertIn(251, ids)
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            self.assertEqual(rep["model_family"], "qwen4")

    def test_colab_qwen4_dflash2_runbook_dry_run(self) -> None:
        from tools.hrnax.colab_dflash2_tune import build_dflash2_colab_runbook

        plan = build_dflash2_colab_runbook(
            stage="all",
            gpu="G4",
            model_family="qwen4",
            ple_path="/content/drive/MyDrive/ple_ngram_q8.safetensors",
            train_jsonl="/content/drive/MyDrive/train_4500.jsonl",
            dev_jsonl="/content/drive/MyDrive/dev_500.jsonl",
        )
        self.assertEqual(plan["model_family"], "qwen4")
        self.assertEqual(plan["target_layer_ids"], [19, 23, 27, 31, 35])
        self.assertEqual(plan["tap_visits"], [20, 24, 28, 32, 36])
        self.assertIsNone(plan["tap_final"])
        self.assertEqual(plan["hot_vocab_size"], 65536)
        self.assertEqual(plan["hyperparams"]["save_milestones"], "250,500,750,1000")
        cache_step = [s for s in plan["steps"] if s["name"] == "cache_train_taps_and_top32"][0]
        self.assertIn("--ple-path", cache_step["cmd"])
        self.assertIn("qwen4", cache_step["cmd"])
        train_step = [s for s in plan["steps"] if s["name"] == "train_dflash2_int8_qat"][0]
        self.assertIn("--save-milestones", train_step["cmd"])
        self.assertIn("250,500,750,1000", train_step["cmd"])

        # CLI subprocess dry-run under isolated python3 -I.
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.hrnax.colab_dflash2_tune",
                "--model-family",
                "qwen4",
                "--gpu",
                "G4",
                "--dry-run",
                "--json",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["model_family"], "qwen4")
        self.assertTrue(parsed["token_false_public_hf"])

    def test_qwen4_60_40_rollout_collector_and_ferro_bench_exclusion(self) -> None:
        from tools.hrnax.gen_rollouts_server import (
            QWEN4_60_40_BUCKET_SHARES,
            generate_server_rollouts,
            load_ferro_bench_prompt_texts,
        )

        self.assertAlmostEqual(
            sum(v for k, v in QWEN4_60_40_BUCKET_SHARES.items() if k.startswith("nt_")), 0.60, places=6
        )
        self.assertAlmostEqual(
            sum(v for k, v in QWEN4_60_40_BUCKET_SHARES.items() if k.startswith("think_")), 0.40, places=6
        )
        fb = load_ferro_bench_prompt_texts()
        self.assertIn("ferro_canary", fb)

        class _MockHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                reply = f"mock answer for {len(body.get('prompt', []))} prompt tokens"
                self.wfile.write(json.dumps({"choices": [{"text": reply}]}).encode("utf-8"))

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        srv = HTTPServer(("127.0.0.1", 0), _MockHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                train_p = os.path.join(td, "train.jsonl")
                dev_p = os.path.join(td, "dev.jsonl")
                man_p = os.path.join(td, "manifest.json")
                manifest = generate_server_rollouts(
                    server_url=f"http://127.0.0.1:{port}",
                    model_dir=td,
                    out_jsonl=train_p,
                    dev_out=dev_p,
                    dev_seqs=4,
                    manifest_out=man_p,
                    num_seqs=20,
                    max_new_tokens=32,
                    max_seq_len=256,
                    concurrency=2,
                    preset="qwen4-60-40",
                    allow_fallback_tokenizer=True,
                    offline_only=True,
                    seed=20261208,
                )
                self.assertEqual(manifest["preset"], "qwen4-60-40")
                self.assertEqual(manifest["train_seqs"], 16)
                self.assertEqual(manifest["dev_seqs"], 4)
                buckets = manifest["buckets"]
                nt_cnt = sum(
                    int(buckets[k]["seqs"])
                    for k in ("nt_prose_chat", "nt_structured_json", "nt_code")
                    if k in buckets
                )
                th_cnt = sum(
                    int(buckets[k]["seqs"])
                    for k in ("think_code", "think_math", "think_agentic_tool")
                    if k in buckets
                )
                self.assertEqual(nt_cnt, 12)  # exact 60% of 20
                self.assertEqual(th_cnt, 8)   # exact 40% of 20
        finally:
            srv.shutdown()
            srv.server_close()


@unittest.skipUnless(HAS_NUMPY and HAS_TORCH, "numpy and torch required")
class TestQwen4DFlash2TorchPipeline(unittest.TestCase):
    def test_dflash2_is_causal_blocks_future_token_leakage(self) -> None:
        from tools.hrnax.train_dflash2 import build_dflash2_model_cls

        DFlash2TrainModel = build_dflash2_model_cls()
        with tempfile.TemporaryDirectory() as td:
            d_causal = os.path.join(td, "causal")
            d_bidir = os.path.join(td, "bidir")
            _write_tiny_qwen4_dflash2(d_causal, is_causal=True, seed=11)
            _write_tiny_qwen4_dflash2(d_bidir, is_causal=False, seed=11)

            m_c = DFlash2TrainModel.from_pretrained_dir(d_causal, device="cpu", quant_mode="ste_i8")
            m_b = DFlash2TrainModel.from_pretrained_dir(d_bidir, device="cpu", quant_mode="ste_i8")
            self.assertTrue(m_c.is_causal)
            self.assertFalse(m_b.is_causal)

            torch.manual_seed(9)
            taps = torch.randn((6, 3 * 128), dtype=torch.float32)
            pos = torch.arange(6, dtype=torch.long)
            blk1 = torch.randn((1, 4, 128), dtype=torch.float32)
            blk2 = blk1.clone()
            blk2[0, 3, :] += 5.0  # perturb only the LAST token in the draft block!
            anc = torch.tensor([3], dtype=torch.long)

            with torch.no_grad():
                oc1 = m_c.forward_blocks(m_c.encode_context(taps, pos), blk1, anc)
                oc2 = m_c.forward_blocks(m_c.encode_context(taps, pos), blk2, anc)
                ob1 = m_b.forward_blocks(m_b.encode_context(taps, pos), blk1, anc)
                ob2 = m_b.forward_blocks(m_b.encode_context(taps, pos), blk2, anc)

            # Causal: pred_h[:, 0:2] (block rows 1, 2) must be IDENTICAL when block row 3 changes!
            self.assertEqual(float((oc1[:, :2, :] - oc2[:, :2, :]).abs().max().item()), 0.0)
            self.assertGreater(float((oc1[:, 2, :] - oc2[:, 2, :]).abs().max().item()), 1e-4)
            # Bidirectional: perturbing block row 3 changes earlier block row 1 too!
            self.assertGreater(float((ob1[:, 0, :] - ob2[:, 0, :]).abs().max().item()), 1e-4)

    def test_qwen4_v6_end_to_end_cache_train_milestones_export_and_blend(self) -> None:
        from tools.hrnax.pack_writer import write_safetensors_file
        from tools.hrnax.qwen4_pack import write_synthetic_tiny_qwen4_v6_pack
        from tools.hrnax.qwen4_ple_gather import PleHashParams
        from tools.hrnax.qwen4_source import Qwen4TextConfig
        from tools.hrnax.train_dflash2 import (
            FrozenHrnaxEmbedAndHead,
            blend_dflash2_checkpoints,
            cache_hrnax_dflash_data,
            export_dflash2_checkpoint,
            train_dflash2_qat,
        )

        with tempfile.TemporaryDirectory() as td:
            pack_dir = os.path.join(td, "qwen4_s1")
            write_synthetic_tiny_qwen4_v6_pack(pack_dir, sku="s1", seed=123)
            # Rescale synthetic scales (`hrq_s*` = 1.0 -> 0.002, `A_log` = 1.0 -> -1.0) so forward passes stay finite.
            from tools.hrnax.inkling2_source import SafetensorsStore
            sf_entries = []
            with SafetensorsStore(pack_dir) as st:
                for tname, meta in sorted(st.tensors.items()):
                    raw = st.raw_bytes(tname)
                    if ".hrq_s" in tname and not tname.endswith(".hrq_su") and meta.dtype == "F16":
                        arr = np.full(meta.shape, 0.002, dtype="<f2")
                        raw = arr.tobytes()
                    elif tname.endswith(".A_log") and meta.dtype == "F32":
                        arr = np.full(meta.shape, -1.0, dtype="<f4")
                        raw = arr.tobytes()
                    sf_entries.append((tname, meta.dtype, meta.shape, raw))
            for fn in os.listdir(pack_dir):
                if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
                    os.remove(os.path.join(pack_dir, fn))
            write_safetensors_file(os.path.join(pack_dir, "model.safetensors"), sf_entries)
            tcfg_tiny = Qwen4TextConfig.tiny()
            cfg_p = os.path.join(pack_dir, "config.json")
            with open(cfg_p, "r", encoding="utf-8") as f:
                raw_cfg = json.load(f)
            raw_cfg["text_config"] = {
                "hidden_size": tcfg_tiny.hidden_size,
                "num_hidden_layers": tcfg_tiny.num_hidden_layers,
                "full_attention_interval": tcfg_tiny.full_attention_interval,
                "vocab_size": tcfg_tiny.vocab_size,
                "num_experts": tcfg_tiny.num_experts,
                "num_experts_per_tok": tcfg_tiny.num_experts_per_tok,
                "moe_intermediate_size": tcfg_tiny.moe_intermediate_size,
                "shared_expert_intermediate_size": tcfg_tiny.shared_expert_intermediate_size,
                "norm_topk_prob": tcfg_tiny.norm_topk_prob,
                "hc_count": tcfg_tiny.hc_count,
                "hc_lowrank": tcfg_tiny.hc_lowrank,
                "linear_num_key_heads": tcfg_tiny.linear_num_key_heads,
                "linear_num_value_heads": tcfg_tiny.linear_num_value_heads,
                "linear_key_head_dim": tcfg_tiny.linear_key_head_dim,
                "linear_value_head_dim": tcfg_tiny.linear_value_head_dim,
                "linear_conv_kernel_dim": tcfg_tiny.linear_conv_kernel_dim,
                "output_gate_type": tcfg_tiny.output_gate_type,
                "num_attention_heads": tcfg_tiny.num_attention_heads,
                "num_key_value_heads": tcfg_tiny.num_key_value_heads,
                "head_dim": tcfg_tiny.head_dim,
                "rope_parameters": {
                    "rope_theta": tcfg_tiny.rope_theta,
                    "partial_rotary_factor": tcfg_tiny.partial_rotary_factor,
                },
                "indexer_n_heads": tcfg_tiny.indexer_n_heads,
                "indexer_kv_heads": tcfg_tiny.indexer_kv_heads,
                "indexer_head_dim": tcfg_tiny.indexer_head_dim,
                "ple_layer_ids": [tcfg_tiny.ple_layer_idx + 1],
                "ple_embed_dim": tcfg_tiny.ple_embed_dim,
                "ngram_size": tcfg_tiny.ple_ngram_size,
                "heads_per_ngram": tcfg_tiny.ple_heads_per_ngram,
                "ngram_vocab_size_base": tcfg_tiny.ple_ngram_vocab_size_base,
                "ple_conv_kernel_size": tcfg_tiny.ple_conv_kernel_size,
                "ple_conv_dilation": tcfg_tiny.ple_conv_dilation,
                "ple_seed": tcfg_tiny.ple_seed,
                "eos_token_id": 2,
            }
            with open(cfg_p, "w", encoding="utf-8") as f:
                json.dump(raw_cfg, f, indent=2)

            # Write a tiny standalone lossless Q8 PLE safetensors matching `qwen4_pack_ple.py`.
            ple_params = PleHashParams.compute(
                vocab_size=tcfg_tiny.vocab_size,
                ngram_size=tcfg_tiny.ple_ngram_size,
                heads_per_ngram=tcfg_tiny.ple_heads_per_ngram,
                ngram_vocab_size_base=tcfg_tiny.ple_ngram_vocab_size_base,
                ple_layer_index=0,
                seed=tcfg_tiny.ple_seed,
                eos_token_id=2,
            )
            ple_head_dim = tcfg_tiny.ple_embed_dim // ple_params.total_heads
            ple_rng = np.random.default_rng(55)
            ple_w = ple_rng.integers(-64, 64, size=(ple_params.total_rows, ple_head_dim), dtype=np.int8)
            ple_s = np.full((ple_params.total_rows,), 0.01, dtype="<f2")
            ple_path = os.path.join(td, "ple_ngram_q8.safetensors")
            write_safetensors_file(
                ple_path,
                [
                    ("weight", "I8", tuple(ple_w.shape), ple_w.tobytes()),
                    ("scales", "F16", tuple(ple_s.shape), ple_s.tobytes()),
                    (
                        "layer_multipliers",
                        "I64",
                        (len(ple_params.layer_multipliers),),
                        np.asarray(ple_params.layer_multipliers, dtype="<i8").tobytes(),
                    ),
                    (
                        "ngram_heads_vocab_sizes",
                        "I64",
                        (len(ple_params.ngram_heads_vocab_sizes),),
                        np.asarray(ple_params.ngram_heads_vocab_sizes, dtype="<i8").tobytes(),
                    ),
                    (
                        "ngram_heads_offsets",
                        "I64",
                        (len(ple_params.ngram_heads_offsets),),
                        np.asarray(ple_params.ngram_heads_offsets, dtype="<i8").tobytes(),
                    ),
                ],
            )

            # 1. Verify FrozenHrnaxEmbedAndHead auto-detects Qwen4 S1 (INT8 embed + Zipf T8/T4 head).
            eh = FrozenHrnaxEmbedAndHead(pack_dir, device="cpu")
            self.assertEqual(eh.model_family, "qwen4")
            self.assertTrue(eh.int8_embed)
            self.assertEqual(eh.head_tier, "zipf_t8_t4")
            self.assertIsNone(eh._emb_norm)
            eh.set_hot_vocab(list(range(64)))
            h_probe = torch.randn((2, 256), dtype=torch.float32)
            l_full = eh.head_logits_full(h_probe)
            l_hot, h_ids = eh.head_logits_hot_q4(h_probe, use_q4_ste=True, use_f16_ste=True)
            self.assertEqual(tuple(l_full.shape), (2, 256))
            self.assertEqual(tuple(l_hot.shape), (2, 64))
            self.assertEqual(int(h_ids.shape[0]), 64)

            # 2. Write synthetic rollout JSONL and run auto-dispatched Qwen4 tap caching (NextAttnHcMixed + PLE).
            tok_jsonl = os.path.join(td, "rollouts.jsonl")
            rng = np.random.default_rng(7)
            with open(tok_jsonl, "w", encoding="utf-8") as f:
                for i in range(4):
                    seq = rng.integers(1, 240, size=14).tolist()
                    f.write(json.dumps({"input_ids": seq, "prompt_len": 4}) + "\n")

            cache_dir = os.path.join(td, "cache")
            c_sum = cache_hrnax_dflash_data(
                pack_dir=pack_dir,
                tokens_jsonl=tok_jsonl,
                out_dir=cache_dir,
                target_layer_ids=(0, 1, 2),
                top_k=16,
                shard_seqs=4,
                hot_vocab_sizes=(128,),
                min_hot_vocab_coverage=0.0,
                ple_path=ple_path,
                device="cpu",
            )
            self.assertEqual(c_sum["model_family"], "qwen4")
            self.assertEqual(c_sum["tap_mode"], "NextAttnHcMixed")
            self.assertEqual(c_sum["tap_visits_0based"], [1, 2, 3])
            hv_path = c_sum["hot_vocab_files"]["128"]
            self.assertTrue(os.path.isfile(hv_path))

            # 3. Train 2 steps with causal Qwen4 DFlash2 + served Q4-STE HotHead + milestones=(1, 2).
            init_df = os.path.join(td, "init_df")
            _write_tiny_qwen4_dflash2(init_df, vocab_size=256, hidden_size=256, tap_ids=[0, 1, 2], is_causal=True)
            out_tr = os.path.join(td, "train_out")
            t_sum = train_dflash2_qat(
                target_pack_dir=pack_dir,
                init_drafter_dir=init_df,
                train_cache_dir=cache_dir,
                dev_cache_dir=cache_dir,
                hot_vocab_path=hv_path,
                out_dir=out_tr,
                steps=2,
                anchors_per_seq=2,
                grad_accum_seqs=2,
                eval_every_steps=2,
                save_every_steps=2,
                save_milestone_steps=(1, 2),
                train_head_mode="hot_q4",
                device="cpu",
            )
            self.assertTrue(t_sum["ok"])
            self.assertEqual(t_sum["model_family"], "qwen4")
            self.assertTrue(t_sum["is_causal"])
            self.assertIn("1", t_sum["milestone_checkpoints"])
            self.assertIn("2", t_sum["milestone_checkpoints"])
            self.assertTrue(os.path.isfile(t_sum["milestone_checkpoints"]["1"]))

            # 4. Export milestone step 1 (0.000000 STE-vs-hard-INT8 parity) + linear weight blend alpha=0.5!
            exp_dir = os.path.join(td, "exported_s1")
            exp_ver = export_dflash2_checkpoint(
                checkpoint_path=t_sum["milestone_checkpoints"]["1"],
                init_drafter_dir=init_df,
                dst_dir=exp_dir,
                hot_vocab_path=hv_path,
                device="cpu",
            )
            self.assertTrue(exp_ver["ok"])
            self.assertEqual(exp_ver["export_max_abs_delta"], 0.0)

            blend_dir = os.path.join(td, "blended_05")
            b_ver = blend_dflash2_checkpoints(
                shipped_dir=init_df,
                tuned_dir=exp_dir,
                alpha=0.5,
                dst_dir=blend_dir,
                hot_vocab_path=hv_path,
            )
            self.assertTrue(b_ver["ok"])
            self.assertEqual(b_ver["alpha"], 0.5)
            self.assertEqual(b_ver["hot_vocab_len"], 128)


if __name__ == "__main__":
    unittest.main()
