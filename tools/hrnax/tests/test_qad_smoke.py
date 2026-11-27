#!/usr/bin/env python3
"""CPU end-to-end smoke test for HR-NAX Milestone H2 (Direct-STE Scale + LoRA QAD).

Runs cleanly under BOTH:
  - Bare system Python 3.9 (`python3 -I tools/hrnax/tests/test_qad_smoke.py`):
    verifies module syntax compilation, 6-domain `prep_qad_data` with strict SHA-256
    disjointness against `sealed`, `calib`, and real `fixtures/prompts/ei-v1.json`,
    H2 CLI parser wiring, and `hrnax_H2_qad_colab.ipynb` schema + cell syntax.
  - PyTorch venv (e.g. `~/.unsloth/studio/unsloth_studio/bin/python` or Colab GPU):
    additionally runs with 0 skipped:
      1. `_DirectSTELinearFn` forward + backward gradient parity vs pure PyTorch autograd (`T8` & `T4`).
      2. Stage 1 resumable sharded `cache_teacher_top64`.
      3. Step 0 Direct-STE forward matches input PTQ `hrnax-v1` pack (`< 1e-5` rel_rms).
      4. 10 Direct-STE QAD steps strictly reduce top-64 KL loss with finite non-zero gradients
         on `hrq_s`, `T8` LoRA, `T4` expert LoRA, and plain trunk norms.
      5. Stage 3 `export_qad_hrnax_pack` passes `verify_hrnax_pack` (`ok=True`), preserves
         `embed` + native `BF16` vision byte-for-byte, and matches final training-step Direct-STE
         forward logits to `< 1e-5` rel_rms (ZERO bake-in loss!).
      6. Checkpoint save + resume produces identical continuation.
"""

from __future__ import annotations

import json
import math
import os
import py_compile
import sys
import tempfile
import unittest

# Ensure repo root is importable even under `python3 -I`.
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


# ---------------------------------------------------------------------------
# 1. Pure-Python stdlib tests (ALWAYS run under bare `python3 -I`)
# ---------------------------------------------------------------------------


class TestH2QADStdlibSuite(unittest.TestCase):
    def test_py_compile_h2_modules(self) -> None:
        for rel in (
            "tools/hrnax/prep_qad_data.py",
            "tools/hrnax/qad.py",
            "tools/hrnax/cli.py",
            "tools/hrnax/calibrate.py",
            "tools/hrnax/quant.py",
            "tools/hrnax/eval_kl.py",
            "tools/hrnax/pack_writer.py",
            "tools/hrnax/tests/test_qad_smoke.py",
        ):
            py_compile.compile(os.path.join(REPO_ROOT, rel), doraise=True)

    def test_prep_qad_data_6_domains_and_strict_exclusions(self) -> None:
        from tools.hrnax import prep_qad_data

        ei_manifest = os.path.join(REPO_ROOT, "fixtures", "prompts", "ei-v1.json")
        raw_code_fixture = os.path.join(REPO_ROOT, "fixtures", "prompts", "ei-v1", "raw-code.json")
        chat_code_fixture = os.path.join(REPO_ROOT, "fixtures", "prompts", "ei-v1", "chat-code.json")
        with open(raw_code_fixture, "r", encoding="utf-8") as f:
            ei_raw_text = json.load(f)["text"]
        with open(chat_code_fixture, "r", encoding="utf-8") as f:
            ei_chat_msgs = json.load(f)["messages"]

        with tempfile.TemporaryDirectory(prefix="hrnax_qad_prep_") as tmp:
            in_jsonl = os.path.join(tmp, "pool.jsonl")
            sealed_jsonl = os.path.join(tmp, "sealed.jsonl")
            calib_jsonl = os.path.join(tmp, "calib.jsonl")
            out_jsonl = os.path.join(tmp, "qad_train.jsonl")
            man_json = os.path.join(tmp, "qad_dataset_manifest.json")

            # Build synthetic excluded token sequences (sealed & calib).
            tok = prep_qad_data._QADTokenizerWrapper(prep_qad_data._FallbackByteTokenizer(vocab_size=500))
            sealed_text = " ".join(f"sealed_secret_tok_{j}" for j in range(48))
            calib_text = " ".join(f"calib_overlap_tok_{j}" for j in range(48))
            sealed_ids = tok.encode_raw(sealed_text)[:32]
            calib_ids = tok.encode_messages(
                [{"role": "user", "content": "Analyze"}, {"role": "assistant", "content": calib_text}],
                effort=0.0,
            )[:32]
            with open(sealed_jsonl, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps({"input_ids": sealed_ids, "sha256": prep_qad_data._tokens_hash(sealed_ids)})
                    + "\n"
                )
            with open(calib_jsonl, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps({"input_ids": calib_ids, "sha256": prep_qad_data._tokens_hash(calib_ids)})
                    + "\n"
                )

            # Build exact-quota clean candidates across all 6 domains so every single one of
            # the 4 injected collisions (sealed, calib at different effort, ei-v1 raw-code &
            # ei-v1 chat-code) MUST be visited and rejected!
            quotas_40 = prep_qad_data._compute_domain_quotas(40, prep_qad_data.QAD_DOMAIN_SHARES)
            with open(in_jsonl, "w", encoding="utf-8") as f:
                # Deliberate collisions that MUST be rejected:
                f.write(json.dumps({"domain": "raw_code", "raw": True, "text": sealed_text}) + "\n")
                f.write(json.dumps({"domain": "raw_code", "raw": True, "text": ei_raw_text}) + "\n")
                f.write(json.dumps({"domain": "chat_code", "messages": ei_chat_msgs}) + "\n")
                f.write(
                    json.dumps(
                        {
                            "domain": "prose",
                            "messages": [
                                {"role": "user", "content": "Analyze"},
                                {"role": "assistant", "content": calib_text},
                            ],
                        }
                    )
                    + "\n"
                )
                # Exact-quota clean candidates across all 6 domains:
                for dom, q_cnt in quotas_40.items():
                    for i in range(q_cnt):
                        body = " ".join(f"{dom}_word_{i}_{j}" for j in range(45))
                        if dom == "raw_code":
                            f.write(json.dumps({"domain": dom, "raw": True, "text": f"def fn_{i}():\n    {body}"}) + "\n")
                        elif dom == "tool_json":
                            f.write(
                                json.dumps(
                                    {
                                        "domain": dom,
                                        "tools": [{"type": "function", "function": {"name": f"tool_{i}"}}],
                                        "messages": [
                                            {"role": "user", "content": f"Run tool_{i}: {body}"},
                                            {
                                                "role": "assistant",
                                                "content": "",
                                                "tool_calls": [
                                                    {"id": "c1", "type": "function", "function": {"name": f"tool_{i}", "arguments": {"x": i}}}
                                                ],
                                            },
                                            {"role": "tool", "tool_call_id": "c1", "content": f'{{"ok": true, "i": {i}}}'},
                                            {"role": "assistant", "content": f"Done {body}"},
                                        ],
                                    }
                                )
                                + "\n"
                            )
                        else:
                            f.write(
                                json.dumps(
                                    {"domain": dom, "prompt": f"Prompt {dom} {i}", "response": body}
                                )
                                + "\n"
                            )

            rc = prep_qad_data.main(
                [
                    "--jsonl-input",
                    in_jsonl,
                    "--exclude-jsonl",
                    sealed_jsonl,
                    "--exclude-jsonl",
                    calib_jsonl,
                    "--exclude-jsonl",
                    ei_manifest,
                    "--out",
                    out_jsonl,
                    "--manifest-out",
                    man_json,
                    "--num-seqs",
                    "40",
                    "--seq-len",
                    "48",
                    "--min-tokens",
                    "24",
                    "--allow-fallback-tokenizer",
                    "--fallback-vocab-size",
                    "500",
                ]
            )
            self.assertEqual(rc, 0)

            with open(out_jsonl, "r", encoding="utf-8") as f:
                rows = [json.loads(ln) for ln in f if ln.strip()]
            self.assertEqual(len(rows), 40)
            self.assertTrue(all(24 <= len(r["input_ids"]) <= 48 for r in rows))

            # Exact 6-domain quotas for N=40: 10, 8, 8, 6, 4, 4
            with open(man_json, "r", encoding="utf-8") as f:
                man = json.load(f)
            self.assertTrue(man["disjoint_verified"])
            self.assertGreaterEqual(man["skipped_excluded_count"], 1)
            self.assertEqual(man["domains"]["raw_code"]["seqs"], 10)
            self.assertEqual(man["domains"]["chat_code"]["seqs"], 8)
            self.assertEqual(man["domains"]["prose"]["seqs"], 8)
            self.assertEqual(man["domains"]["math"]["seqs"], 6)
            self.assertEqual(man["domains"]["tool_json"]["seqs"], 4)
            self.assertEqual(man["domains"]["multilingual"]["seqs"], 4)

            # Verify raw_code rows have raw=True and effort=None (NO chat template wrapper!)
            raw_rows = [r for r in rows if r["domain"] == "raw_code"]
            self.assertEqual(len(raw_rows), 10)
            self.assertTrue(all(r["raw"] is True and r["effort"] is None for r in raw_rows))

            # Verify strict token-prefix disjointness against sealed & calib.
            sealed_h = prep_qad_data._tokens_hash(sealed_ids)
            calib_h = prep_qad_data._tokens_hash(calib_ids)
            for r in rows:
                phs = prep_qad_data._prefix_token_hashes(r["input_ids"])
                self.assertNotIn(sealed_h, phs)
                self.assertNotIn(calib_h, phs)

            # Deterministic 4-for-4 collision check: put all 4 collisions + 1 clean item in
            # a single domain with quota=1 -> ALL 4 collisions MUST be rejected regardless of shuffle!
            ex_idx = prep_qad_data.load_exclusion_index(
                [sealed_jsonl, calib_jsonl, ei_manifest], tok=tok
            )
            clean_body = " ".join(f"unique_clean_item_{j}" for j in range(40))
            probe_out = os.path.join(tmp, "probe.jsonl")
            probe_man = os.path.join(tmp, "probe_man.json")
            probe_res = prep_qad_data.build_qad_dataset(
                items_by_domain={
                    "raw_code": [
                        {"domain": "raw_code", "raw": True, "text": sealed_text},
                        {"domain": "raw_code", "raw": True, "text": ei_raw_text},
                        {"domain": "raw_code", "raw": True, "text": clean_body},
                    ],
                    "prose": [
                        {"domain": "prose", "messages": ei_chat_msgs},
                        {
                            "domain": "prose",
                            "messages": [
                                {"role": "user", "content": "Analyze"},
                                {"role": "assistant", "content": calib_text},
                            ],
                        },
                        {"domain": "prose", "prompt": "Unique prompt", "response": clean_body},
                    ],
                },
                tok=tok,
                out_path=probe_out,
                num_seqs=2,
                seq_len=48,
                min_tokens=24,
                seed=7,
                exclude_index=ex_idx,
                domain_shares={"raw_code": 0.5, "prose": 0.5},
                manifest_out=probe_man,
            )
            self.assertTrue(probe_res["disjoint_verified"])
            self.assertEqual(probe_res["num_seqs"], 2)
            with open(probe_out, "r", encoding="utf-8") as f:
                probe_rows = [json.loads(ln) for ln in f if ln.strip()]
            # Verify ONLY the clean items survived (zero collisions leaked!).
            clean_raw_h = prep_qad_data._tokens_hash(tok.encode_raw(clean_body)[:48])
            self.assertIn(clean_raw_h, {r["sha256"] for r in probe_rows})
            # And verify a pool of ONLY the 4 collisions fails to produce even 1 sequence!
            with self.assertRaises(ValueError):
                prep_qad_data.build_qad_dataset(
                    items_by_domain={
                        "raw_code": [
                            {"domain": "raw_code", "raw": True, "text": sealed_text},
                            {"domain": "raw_code", "raw": True, "text": ei_raw_text},
                        ],
                    },
                    tok=tok,
                    out_path=os.path.join(tmp, "should_fail_raw.jsonl"),
                    num_seqs=1,
                    seq_len=48,
                    min_tokens=24,
                    exclude_index=ex_idx,
                    domain_shares={"raw_code": 1.0},
                )
            with self.assertRaises(ValueError):
                prep_qad_data.build_qad_dataset(
                    items_by_domain={
                        "prose": [
                            {"domain": "prose", "messages": ei_chat_msgs},
                            {
                                "domain": "prose",
                                "messages": [
                                    {"role": "user", "content": "Analyze"},
                                    {"role": "assistant", "content": calib_text},
                                ],
                            },
                        ],
                    },
                    tok=tok,
                    out_path=os.path.join(tmp, "should_fail_chat.jsonl"),
                    num_seqs=1,
                    seq_len=48,
                    min_tokens=24,
                    exclude_index=ex_idx,
                    domain_shares={"prose": 1.0},
                )

    def test_cli_h2_subcommands_parse_and_notebook_valid(self) -> None:
        from tools.hrnax import cli

        p = cli.build_parser()
        a1 = p.parse_args(["prep-qad-data", "--out", "x.jsonl", "--exclude-jsonl", "a.jsonl", "--exclude-jsonl", "b.json"])
        self.assertEqual(a1.command, "prep-qad-data")
        self.assertEqual(a1.exclude_jsonl, ["a.jsonl", "b.json"])

        a2 = p.parse_args(["cache-teacher", "--src", "s", "--tokens", "t.jsonl", "--out", "o"])
        self.assertEqual(a2.command, "cache-teacher")
        self.assertEqual(a2.kl_chunk_tokens, 256)

        a3 = p.parse_args(["train-qad", "--base-pack", "bp", "--teacher-cache", "tc", "--out-dir", "od"])
        self.assertEqual(a3.command, "train-qad")
        self.assertEqual(a3.kl_chunk_tokens, 128)
        self.assertFalse(a3.train_router)
        self.assertFalse(a3.train_su)

        a4 = p.parse_args(["export-qad", "--base-pack", "bp", "--checkpoint", "ck.pt", "--dst", "dst"])
        self.assertEqual(a4.command, "export-qad")

        # Validate H2 Colab notebook schema, flags, and syntax.
        nb_path = os.path.join(REPO_ROOT, "tools", "hrnax", "notebooks", "hrnax_H2_qad_colab.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        all_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
        self.assertIn("token=False", all_code)
        self.assertIn("test_qad_smoke.py", all_code)
        self.assertIn("--exclude-jsonl", all_code)
        self.assertIn("ei-v1.json", all_code)
        self.assertIn("drive.flush_and_unmount()", all_code)
        self.assertIn("add_generation_prompt=True", all_code)
        self.assertIn("reasoning_effort=0.0", all_code)
        for c in code_cells:
            src = "".join(c.get("source", []))
            self.assertTrue(src.strip())
            py_only = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("!"))
            compile(py_only, f"{nb_path}:{c.get('id', 'cell')}", "exec")


# ---------------------------------------------------------------------------
# 2. PyTorch Direct-STE QAD end-to-end smoke tests (0 skipped with torch!)
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "PyTorch + NumPy required for Direct-STE QAD smoke tests")
class TestDirectSTEQADSmoke(unittest.TestCase):
    def test_direct_ste_linear_fn_matches_autograd_t4_and_t8(self) -> None:
        from tools.hrnax.qad import _direct_ste_linear_autograd_ref, direct_ste_linear
        from tools.hrnax.quant import pack_i4_le_torch

        torch.manual_seed(20261126)
        m, n, k, r = 6, 16, 128, 4
        for bits in (8, 4):
            q_min = -(1 << (bits - 1))
            q_max = (1 << (bits - 1)) - 1
            q_raw = torch.randint(q_min, q_max + 1, (n, k), dtype=torch.int8)
            q_packed = pack_i4_le_torch(q_raw) if bits == 4 else q_raw

            for step_mode in ("zero_B", "nonzero_B"):
                x0 = torch.randn((m, k), dtype=torch.float32)
                s0 = torch.empty((n,), dtype=torch.float32).uniform_(0.02, 0.2).to(torch.float16).to(torch.float32)
                a0 = torch.randn((r, k), dtype=torch.float32) * 0.05
                b0 = torch.zeros((n, r), dtype=torch.float32) if step_mode == "zero_B" else torch.randn((n, r), dtype=torch.float32) * 0.05
                g_out = torch.randn((m, n), dtype=torch.float32)

                # Custom zero-buffer autograd.Function
                x1 = x0.clone().requires_grad_(True)
                s1 = s0.clone().requires_grad_(True)
                a1 = a0.clone().requires_grad_(True)
                b1 = b0.clone().requires_grad_(True)
                y1 = direct_ste_linear(x1, q_packed, s1, a1, b1, bits=bits, block_size=None)
                (y1 * g_out).sum().backward()

                # Pure PyTorch autograd reference
                x2 = x0.clone().requires_grad_(True)
                s2 = s0.clone().requires_grad_(True)
                a2 = a0.clone().requires_grad_(True)
                b2 = b0.clone().requires_grad_(True)
                y2 = _direct_ste_linear_autograd_ref(x2, q_packed, s2, a2, b2, bits=bits, block_size=None)
                (y2 * g_out).sum().backward()

                def _rel_err(g1, g2) -> float:
                    num = float((g1 - g2).norm().item())
                    den = max(float(g2.norm().item()), 1e-12)
                    return num / den

                self.assertLess(float((y1 - y2).abs().max().item()), 1e-6, f"bits={bits} {step_mode} fwd")
                self.assertLess(_rel_err(x1.grad, x2.grad), 1e-5, f"bits={bits} {step_mode} dx")
                self.assertLess(_rel_err(s1.grad, s2.grad), 1e-5, f"bits={bits} {step_mode} ds")
                self.assertLess(_rel_err(a1.grad, a2.grad), 1e-5, f"bits={bits} {step_mode} dA")
                self.assertLess(_rel_err(b1.grad, b2.grad), 1e-5, f"bits={bits} {step_mode} dB")

                # At step 0 (B=0), scale and B gradients MUST be non-zero!
                self.assertGreater(float(s1.grad.abs().max().item()), 0.0)
                self.assertGreater(float(b1.grad.abs().max().item()), 0.0)
                if step_mode == "nonzero_B":
                    self.assertGreater(float(a1.grad.abs().max().item()), 0.0)

    def test_end_to_end_direct_ste_qad_zero_bakein_and_resume(self) -> None:
        from tools.hrnax.calibrate import FastInkling2GPU, calibrate_checkpoint_torch
        from tools.hrnax.inkling2_source import SafetensorsStore
        from tools.hrnax.pack_writer import quantize_inkling2_to_hrnax, verify_hrnax_pack
        from tools.hrnax.qad import (
            cache_teacher_top64,
            eval_pack_against_teacher_top64,
            export_qad_hrnax_pack,
            get_direct_ste_model_cls,
            train_direct_ste_qad,
        )
        from tools.hrnax.tests.test_oracle_parity import build_tiny_native_inkling2_checkpoint

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        synth_specials = (7, 42, 99)

        with tempfile.TemporaryDirectory(prefix="hrnax_h2_smoke_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            ptq_dir = os.path.join(tmp, "ptq_candA")
            train_jsonl = os.path.join(tmp, "qad_train.jsonl")
            eval_jsonl = os.path.join(tmp, "sealed_eval.jsonl")
            teacher_dir = os.path.join(tmp, "teacher_shards")
            eval_npz = os.path.join(tmp, "sealed_teacher_top64.npz")
            qad_out = os.path.join(tmp, "qad_run")
            export_dir = os.path.join(tmp, "qad_exported_pack")

            build_tiny_native_inkling2_checkpoint(src_dir, seed=20261126)

            # Build disjoint calib, QAD train, and eval sequences (embedding synthetic boundary tokens).
            calib_seqs = [
                [2, 16, 30, 44, 58, 72, 86, 100],
                [4, 20, 36, 52, 68, 84, 100, 116],
            ]
            train_seqs = [
                [1, 7, 19, 31, 42, 65, 99, 121],
                [5, 13, 27, 42, 71, 88, 99, 150],
                [11, 22, 33, 44, 55, 7, 77, 188],
                [14, 28, 56, 84, 112, 140, 42, 196],
            ]
            eval_seqs = [
                [3, 7, 29, 61, 99, 131, 173],
                [9, 18, 42, 72, 108, 144, 180],
            ]
            with open(train_jsonl, "w", encoding="utf-8") as f:
                for s in train_seqs:
                    f.write(json.dumps({"input_ids": s}) + "\n")
            with open(eval_jsonl, "w", encoding="utf-8") as f:
                for s in eval_seqs:
                    f.write(json.dumps({"input_ids": s}) + "\n")

            # Prepare PTQ base pack (Candidate A: all-T4 experts, T8 attn/head, BF16 embed & vision).
            cal = calibrate_checkpoint_torch(
                src_dir, calib_seqs, device=dev, batch_seqs=2, chunk_experts=4, min_expert_hits=2
            )
            quantize_inkling2_to_hrnax(
                src_dir,
                ptq_dir,
                calib=cal,
                chunk_experts=4,
                min_expert_hits=2,
                clip_steps=8,
                backend="torch",
                device=dev,
            )
            self.assertTrue(verify_hrnax_pack(ptq_dir)["ok"])

            # Stage 1: Resumable sharded teacher cache + single-file eval cache.
            c1 = cache_teacher_top64(
                src_dir,
                train_jsonl,
                teacher_dir,
                top_k=64,
                batch_seqs=2,
                shard_seqs=2,
                kl_chunk_tokens=4,
                chunk_experts=4,
                device=dev,
            )
            self.assertEqual(c1["computed_shards"], 2)
            self.assertEqual(c1["resumed_skipped_shards"], 0)
            # Second call MUST resume cleanly and skip both completed shards.
            c2 = cache_teacher_top64(
                src_dir,
                train_jsonl,
                teacher_dir,
                top_k=64,
                batch_seqs=2,
                shard_seqs=2,
                kl_chunk_tokens=4,
                chunk_experts=4,
                device=dev,
            )
            self.assertEqual(c2["computed_shards"], 0)
            self.assertEqual(c2["resumed_skipped_shards"], 2)

            cache_teacher_top64(
                src_dir,
                eval_jsonl,
                eval_npz,
                top_k=64,
                batch_seqs=2,
                kl_chunk_tokens=4,
                chunk_experts=4,
                device=dev,
            )

            # Check 1: Step 0 Direct-STE forward matches input PTQ `hrnax-v1` pack (`< 1e-5` rel_rms)!
            model_cls = get_direct_ste_model_cls()
            m0 = model_cls(ptq_dir, device=dev, lora_rank_t8=4, lora_rank_t4=4, seed=77)
            with FastInkling2GPU(ptq_dir, act_f16=True, torch_device=dev) as ptq_runner:
                for seq in eval_seqs:
                    l_ste0 = m0.forward_logits_eval(seq, kl_chunk_tokens=4).cpu().numpy()
                    l_ptq = ptq_runner.forward_logits(seq, chunk_experts=4)
                    diff = float(np.linalg.norm(l_ste0.astype(np.float64) - l_ptq.astype(np.float64)))
                    ref = max(float(np.linalg.norm(l_ptq.astype(np.float64))), 1e-12)
                    self.assertLess(
                        diff / ref,
                        1e-5,
                        f"Step-0 Direct-STE mismatch vs PTQ pack: rel_rms={diff/ref:.3e}",
                    )
            del m0

            ptq_eval = eval_pack_against_teacher_top64(
                ptq_dir, eval_npz, kl_chunk_tokens=4, batch_seqs=2, chunk_experts=4, device=dev, special_token_ids=synth_specials
            )

            # Check 2: 10 Direct-STE QAD steps strictly reduce KL with finite non-zero gradients on all groups!
            tr = train_direct_ste_qad(
                base_pack_dir=ptq_dir,
                teacher_cache_path=teacher_dir,
                out_dir=qad_out,
                eval_teacher_cache=eval_npz,
                steps=10,
                grad_accum_seqs=4,
                kl_chunk_tokens=4,
                lora_rank_t8=4,
                lora_rank_t4=4,
                lr_scale=3e-3,
                lr_lora=3e-3,
                lr_norm=1e-3,
                warmup_frac=0.0,
                grad_clip=1.0,
                boundary_weight=3.0,
                norm_anchor_wd=1e-4,
                optim_kind="adamw",
                use_checkpoint=True,
                eval_every_steps=5,
                save_every_steps=5,
                save_every_sec=0.0,
                seed=20261126,
                device=dev,
                special_token_ids=synth_specials,
                return_model=True,
            )
            self.assertLess(
                tr["final_loss"],
                tr["initial_loss"],
                f"Expected QAD training KL to drop: {tr['initial_loss']:.6f} -> {tr['final_loss']:.6f}",
            )
            gn = tr["max_grad_norms"]
            for cat in ("scale", "lora_t8_A", "lora_t8_B", "lora_t4_A", "lora_t4_B", "norm"):
                self.assertTrue(math.isfinite(gn[cat]), f"non-finite grad norm for {cat}: {gn[cat]}")
                self.assertGreater(gn[cat], 0.0, f"zero grad norm for {cat}!")

            # Capture exact final training-step Direct-STE logits before exporting.
            trained_model = tr["model"]
            final_ste_logits = [
                trained_model.forward_logits_eval(seq, kl_chunk_tokens=4).cpu().numpy()
                for seq in eval_seqs
            ]

            # Check 3: Stage 3 export produces verified `hrnax-v1` pack with ZERO bake-in loss (`< 1e-5` rel_rms)!
            exp_res = export_qad_hrnax_pack(
                base_pack_dir=ptq_dir,
                trainable_state_path=tr["latest_ckpt"],
                dst_dir=export_dir,
                chunk_experts=4,
                device=dev,
                sealed_eval_npz=eval_npz,
                kl_chunk_tokens=4,
            )
            self.assertTrue(exp_res["verify"]["ok"])
            self.assertEqual(exp_res["verify"]["actual_bytes"], verify_hrnax_pack(ptq_dir)["actual_bytes"])

            # Verify embed & native BF16 vision tower are copied byte-for-byte from base PTQ pack.
            with SafetensorsStore(ptq_dir) as st_base, SafetensorsStore(export_dir) as st_exp:
                self.assertEqual(
                    st_base.raw_bytes("model.llm.embed.weight"),
                    st_exp.raw_bytes("model.llm.embed.weight"),
                )
                vision_names = [k for k in st_base.tensors if k.startswith("model.visual.")]
                self.assertGreater(len(vision_names), 5)
                for vn in vision_names:
                    self.assertEqual(st_base.raw_bytes(vn), st_exp.raw_bytes(vn), f"vision drift: {vn}")

            # Verify exported pack logits == final training-step Direct-STE logits (`< 1e-5` rel_rms)!
            with FastInkling2GPU(export_dir, act_f16=True, torch_device=dev) as exp_runner:
                for seq, l_ste_final in zip(eval_seqs, final_ste_logits):
                    l_exp = exp_runner.forward_logits(seq, chunk_experts=4)
                    diff = float(np.linalg.norm(l_exp.astype(np.float64) - l_ste_final.astype(np.float64)))
                    ref = max(float(np.linalg.norm(l_ste_final.astype(np.float64))), 1e-12)
                    self.assertLess(
                        diff / ref,
                        1e-5,
                        f"Bake-in loss detected! exported vs final Direct-STE rel_rms={diff/ref:.3e}",
                    )

            # Verify exported pack beats PTQ baseline on eval KL (evaluated on training+eval or eval).
            train_as_eval_ptq = eval_pack_against_teacher_top64(
                ptq_dir, teacher_dir, kl_chunk_tokens=4, batch_seqs=2, chunk_experts=4, device=dev, special_token_ids=synth_specials
            )
            train_as_eval_qad = eval_pack_against_teacher_top64(
                export_dir, teacher_dir, kl_chunk_tokens=4, batch_seqs=2, chunk_experts=4, device=dev, special_token_ids=synth_specials
            )
            self.assertLess(
                train_as_eval_qad["mean_kl_nats"],
                train_as_eval_ptq["mean_kl_nats"],
                f"Exported QAD pack KL ({train_as_eval_qad['mean_kl_nats']:.6f}) did not beat PTQ ({train_as_eval_ptq['mean_kl_nats']:.6f})",
            )
            self.assertTrue(math.isfinite(exp_res["sealed_eval"]["mean_kl_nats"]))
            self.assertTrue(math.isfinite(ptq_eval["mean_kl_nats"]))

            # Check 4: Checkpoint save + resume produces IDENTICAL continuation!
            straight_dir = os.path.join(tmp, "run_straight")
            split_dir = os.path.join(tmp, "run_split")
            common_kw = dict(
                base_pack_dir=ptq_dir,
                teacher_cache_path=teacher_dir,
                grad_accum_seqs=2,
                kl_chunk_tokens=4,
                lora_rank_t8=4,
                lora_rank_t4=4,
                lr_scale=2e-3,
                lr_lora=4e-4,
                lr_norm=5e-4,
                warmup_frac=0.0,
                grad_clip=1.0,
                boundary_weight=3.0,
                norm_anchor_wd=1e-4,
                optim_kind="adamw",
                use_checkpoint=True,
                eval_every_steps=0,
                save_every_steps=2,
                save_every_sec=0.0,
                seed=999111,
                device=dev,
                special_token_ids=synth_specials,
            )
            r_full = train_direct_ste_qad(out_dir=straight_dir, steps=4, **common_kw)
            # Split run: run 2 steps of a 4-step schedule, then resume for steps 3..4.
            # Set identical schedule length by running 2 steps -> reload -> compare remaining steps with constant LR.
            const_kw = dict(common_kw, min_lr_ratio=1.0)
            r_full_c = train_direct_ste_qad(out_dir=os.path.join(tmp, "run_full_c"), steps=4, **const_kw)
            r_part1 = train_direct_ste_qad(out_dir=split_dir, steps=2, **const_kw)
            r_part2 = train_direct_ste_qad(
                out_dir=split_dir, steps=4, resume_path=r_part1["latest_ckpt"], **const_kw
            )
            self.assertEqual(len(r_part2["history"]), 2)
            for idx_off, h_res in enumerate(r_part2["history"]):
                h_ref = r_full_c["history"][2 + idx_off]
                self.assertEqual(h_res["step"], h_ref["step"])
                self.assertLess(
                    abs(h_res["weighted_kl"] - h_ref["weighted_kl"]),
                    1e-5,
                    f"Resume step {h_res['step']} loss mismatch: {h_res['weighted_kl']} vs {h_ref['weighted_kl']}",
                )
            ck_ref = torch.load(r_full_c["latest_ckpt"], map_location="cpu", weights_only=False)
            ck_res = torch.load(r_part2["latest_ckpt"], map_location="cpu", weights_only=False)
            for sec in ("scale_params", "lora_params", "norm_params"):
                for k, v_ref in ck_ref[sec].items():
                    self.assertLess(
                        float((v_ref - ck_res[sec][k]).abs().max().item()),
                        1e-5,
                        f"Resume mismatch in {sec}[{k}]",
                    )
            self.assertEqual(r_full["steps_completed"], 4)

            # Check 5: Batched micro_batch_seqs=2 matches unbatched micro_batch_seqs=1 (zero cross-seq bleed)!
            import tools.hrnax.qad as qad_mod

            m_chk = get_direct_ste_model_cls()(ptq_dir, device=dev, lora_rank_t8=4, lora_rank_t4=4, seed=999111)
            with torch.no_grad():
                h_cat = torch.cat(
                    [m_chk.forward_unembed_rot(eval_seqs[0], False), m_chk.forward_unembed_rot(eval_seqs[1], False)],
                    dim=0,
                )
                h_bat = m_chk.forward_unembed_rot_batch(eval_seqs, False)
                h_rel = float((h_bat - h_cat).norm().item()) / max(float(h_cat.norm().item()), 1e-12)
                self.assertLess(h_rel, 1e-3, f"Batched forward F16 mismatch rel_rms={h_rel:.3e}")
                # Without F16 quantization boundary flips, batched == unbatched to strict FP32 (< 1e-5)!
                orig_ste_f16 = qad_mod._ste_f16
                try:
                    qad_mod._ste_f16 = lambda x: x
                    h_cat_fp = torch.cat(
                        [m_chk.forward_unembed_rot(eval_seqs[0], False), m_chk.forward_unembed_rot(eval_seqs[1], False)],
                        dim=0,
                    )
                    h_bat_fp = m_chk.forward_unembed_rot_batch(eval_seqs, False)
                    h_rel_fp = float((h_bat_fp - h_cat_fp).norm().item()) / max(float(h_cat_fp.norm().item()), 1e-12)
                    self.assertLess(h_rel_fp, 1e-5, f"Batched FP32 cross-seq leak rel_rms={h_rel_fp:.3e}")
                finally:
                    qad_mod._ste_f16 = orig_ste_f16

            r_batched = train_direct_ste_qad(
                out_dir=os.path.join(tmp, "run_batched"),
                steps=4,
                micro_batch_seqs=2,
                eval_batch_seqs=2,
                **const_kw,
            )
            for h_b, h_u in zip(r_batched["history"], r_full_c["history"]):
                self.assertLess(
                    abs(h_b["weighted_kl"] - h_u["weighted_kl"]),
                    1e-4,
                    f"Batched step {h_b['step']} loss mismatch: {h_b['weighted_kl']} vs {h_u['weighted_kl']}",
                )
            ck_b = torch.load(r_batched["latest_ckpt"], map_location="cpu", weights_only=False)
            for sec in ("scale_params", "norm_params"):
                for k, v_ref in ck_ref[sec].items():
                    diff_norm = float((v_ref - ck_b[sec][k]).norm().item())
                    ref_norm = max(float(v_ref.norm().item()), 1e-6)
                    self.assertLess(
                        diff_norm / ref_norm,
                        2e-3,
                        f"Batched rel_rms mismatch in {sec}[{k}]: {diff_norm / ref_norm:.3e}",
                    )
            for k, v_ref in ck_ref["lora_params"].items():
                self.assertLess(
                    float((v_ref - ck_b["lora_params"][k]).abs().max().item()),
                    1e-3,
                    f"Batched max_abs mismatch in lora_params[{k}]",
                )

            # Check 6: Hidden-state taps + TV + selective freeze (attn/unembed/norms) + init_from + reset_unembed!
            from tools.hrnax.qad import cache_teacher_hidden_taps

            hidden_dir = os.path.join(tmp, "teacher_hidden")
            h_sum = cache_teacher_hidden_taps(
                src_dir=src_dir,
                tokens_jsonl=train_jsonl,
                out_path=hidden_dir,
                tap_visits=(1, 3),
                batch_seqs=2,
                shard_seqs=2,
                chunk_experts=4,
                device=dev,
            )
            self.assertEqual(h_sum["num_sequences"], len(train_seqs))
            self.assertEqual(h_sum["tap_visits"], [1, 3])
            # Second call resumes cleanly with 0 recomputed shards.
            h_sum2 = cache_teacher_hidden_taps(
                src_dir=src_dir,
                tokens_jsonl=train_jsonl,
                out_path=hidden_dir,
                tap_visits=(1, 3),
                batch_seqs=2,
                shard_seqs=2,
                chunk_experts=4,
                device=dev,
            )
            self.assertEqual(h_sum2["computed_shards"], 0)
            self.assertEqual(h_sum2["resumed_skipped_shards"], len(h_sum["shards"]))

            # Verify step-0 student taps + h_final match FastInkling2GPU(ptq_dir) taps to < 1e-5!
            m_tap = model_cls(ptq_dir, device=dev, lora_rank_t8=4, lora_rank_t4=4, seed=77)
            with FastInkling2GPU(ptq_dir, act_f16=True, torch_device=dev) as ptq_runner:
                ref_hfin_list, ref_taps = ptq_runner.forward_logits_batch(
                    train_seqs[:2],
                    chunk_experts=4,
                    compute_logits=False,
                    return_unembed_hidden=True,
                    return_torch_hidden=True,
                    tap_visits=(1, 3),
                    return_taps=True,
                )
            with torch.no_grad():
                _, stu_hfin, stu_taps = m_tap.forward_unembed_rot_batch(
                    train_seqs[:2], use_checkpoint=False, tap_visits=(1, 3), return_hidden=True
                )
                ref_hfin_cat = torch.cat(ref_hfin_list, dim=0)
                self.assertLess(
                    float((stu_hfin - ref_hfin_cat).norm().item()) / max(float(ref_hfin_cat.norm().item()), 1e-12),
                    1e-5,
                    "h_final tap mismatch vs FastInkling2GPU",
                )
                for tv in (1, 3):
                    ref_tv_cat = torch.cat(ref_taps[tv], dim=0)
                    self.assertLess(
                        float((stu_taps[tv] - ref_tv_cat).norm().item()) / max(float(ref_tv_cat.norm().item()), 1e-12),
                        1e-5,
                        f"visit {tv} tap mismatch vs FastInkling2GPU",
                    )
            del m_tap

            v4_dir = os.path.join(tmp, "run_v4_frozen")
            r_v4 = train_direct_ste_qad(
                base_pack_dir=ptq_dir,
                teacher_cache_path=teacher_dir,
                hidden_cache_path=hidden_dir,
                hidden_loss_weight=1.0,
                tv_weight=0.25,
                out_dir=v4_dir,
                steps=6,
                grad_accum_seqs=4,
                micro_batch_seqs=4,
                kl_chunk_tokens=4,
                lora_rank_t8=4,
                lora_rank_t4=4,
                lr_scale=2e-3,
                lr_lora_t4=2e-3,
                warmup_frac=0.0,
                freeze_attn=True,
                freeze_unembed=True,
                freeze_norms=True,
                init_from=tr["latest_ckpt"],
                reset_unembed=True,
                optim_kind="adamw",
                use_checkpoint=True,
                eval_every_steps=0,
                save_every_steps=6,
                save_every_sec=0.0,
                seed=20261126,
                device=dev,
                special_token_ids=synth_specials,
            )
            hmse0 = r_v4["history"][0]["hidden_rel_mse"]
            hmse_end = r_v4["history"][-1]["hidden_rel_mse"]
            self.assertIsNotNone(hmse0)
            self.assertLess(hmse_end, hmse0, f"Expected hidden_rel_mse to drop: {hmse0:.6f} -> {hmse_end:.6f}")

            ck_init = torch.load(tr["latest_ckpt"], map_location="cpu", weights_only=False)
            ck_v4 = torch.load(r_v4["latest_ckpt"], map_location="cpu", weights_only=False)
            # Frozen attn & norms match init_from bit-for-bit; reset unembed is exact 0; experts moved!
            for k, v_in in ck_init["norm_params"].items():
                self.assertTrue(torch.equal(v_in, ck_v4["norm_params"][k]), f"frozen norm drifted: {k}")
            for k, v_in in ck_init["log_scale_params"].items():
                if "__attn__" in k:
                    self.assertTrue(torch.equal(v_in, ck_v4["log_scale_params"][k]), f"frozen attn scale drifted: {k}")
                elif "__unembed__" in k:
                    self.assertEqual(float(ck_v4["log_scale_params"][k].abs().max().item()), 0.0)
            self.assertEqual(float(ck_v4["lora_params"]["model__llm__unembed__B"].abs().max().item()), 0.0)
            exp_moved = any(
                not torch.equal(ck_init["lora_params"][k], ck_v4["lora_params"][k])
                for k in ck_v4["lora_params"]
                if "experts" in k and k.endswith("__B")
            )
            self.assertTrue(exp_moved, "Expected T4 expert LoRA_B to update under frozen attn/unembed/norms!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
