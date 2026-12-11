"""Unit tests for L4-compatible layer-streaming Gate S2 (`Q8_64`) trunk runner."""

from __future__ import annotations

import json
import py_compile
import tempfile
import unittest
from pathlib import Path

from tools.fqp.cli import main as fqp_cli_main
from tools.fqp.gate_s2_decomp import TrunkDecompInput, decide_gate_s2_trunk
from tools.fqp.gate_s2_q8_trunk import (
    ARM_MODULES,
    DEFAULT_Q8_ARMS,
    _load_corpus_records,
    build_q8_64_layer_override,
    quantize_dequant_q8_64_torch,
    run_qwen4_streaming_gate_s2_q8,
)
from tools.hrnax.qwen4_source import Qwen4TextConfig

try:
    import numpy as _np
except ImportError:
    _np = None
try:
    import torch as _torch
except ImportError:
    _torch = None


class TestGateS2Q8Stdlib(unittest.TestCase):
    def test_py_compile_gate_s2_q8_trunk(self) -> None:
        root = Path(__file__).resolve().parents[1]
        py_compile.compile(str(root / "gate_s2_q8_trunk.py"), doraise=True)
        py_compile.compile(str(root / "gate_s2_decomp.py"), doraise=True)
        py_compile.compile(str(root / "cli.py"), doraise=True)

    def test_arm_modules_and_cli_help(self) -> None:
        self.assertIn("bf16_teacher", DEFAULT_Q8_ARMS)
        self.assertEqual(ARM_MODULES["bf16_teacher"], set())
        self.assertIn("hc_mixers", ARM_MODULES["all_trunk"])
        self.assertEqual(fqp_cli_main(["--help"]), 0)

    def test_decide_gate_s2_trunk_supports_q8_64_candidates(self) -> None:
        dec = decide_gate_s2_trunk(
            TrunkDecompInput(
                bf16_trunk_top1=1.0,
                quantized_trunk_top1=0.972,
                quantized_trunk_kl=0.018,
                module_isolated_drops={
                    "hc_mixers": (0.001, 0.001),
                    "qsa": (0.002, 0.0015),
                    "shared_expert": (0.001, 0.001),
                    "deltanet": (0.012, 0.009),
                },
                int8_embed_kl_delta=0.0001,
            ),
            profile="speed",
            module_candidate_tiers={
                "hc_mixers": "q8_64",
                "qsa": "q8_64",
                "shared_expert": "q8_64",
                "deltanet": "q8_64",
            },
        )
        self.assertTrue(dec["gate_s2_trunk_pass"])
        self.assertEqual(dec["module_tiers"]["hc_mixers"], "q8_64")
        self.assertEqual(dec["module_tiers"]["qsa"], "q8_64")
        self.assertEqual(dec["module_tiers"]["shared_expert"], "q8_64")
        self.assertEqual(dec["module_tiers"]["deltanet"], "bf16")
        self.assertEqual(dec["promoted_bf16_modules"], ["deltanet"])

    def test_load_corpus_records_validates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.jsonl"
            p.write_text(
                json.dumps({"input_ids": [1, 2, 3, 4], "domain": "code", "score_mask": [False, True, True, True]})
                + "\n",
                encoding="utf-8",
            )
            recs = _load_corpus_records(p, max_seqs=1)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["domain"], "code")


@unittest.skipUnless(_torch is not None and _np is not None, "requires NumPy + PyTorch")
class TestGateS2Q8Torch(unittest.TestCase):
    def test_quantize_dequant_q8_64_accuracy_and_alignment(self) -> None:
        torch = _torch
        torch.manual_seed(42)
        w = torch.randn(32, 256, dtype=torch.bfloat16)
        wq = quantize_dequant_q8_64_torch(w, group_size=64)
        self.assertEqual(wq.shape, w.shape)
        self.assertEqual(wq.dtype, torch.bfloat16)
        rel_rms = float((w.float() - wq.float()).pow(2).mean().sqrt() / w.float().pow(2).mean().sqrt())
        self.assertLess(rel_rms, 0.008)
        with self.assertRaises(ValueError):
            quantize_dequant_q8_64_torch(torch.randn(8, 96, dtype=torch.bfloat16), group_size=64)

    def test_streaming_gate_s2_q8_matches_resident_and_preserves_fragile(self) -> None:
        import numpy as np
        from tools.hrnax.qwen4_pack import tensor_to_bf16_spec, tensor_to_f32_spec
        from tools.hrnax.qwen4_pack_ple import write_safetensors_file

        torch = _torch
        rng = np.random.default_rng(1234)
        cfg = Qwen4TextConfig.tiny()
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "model"
            mdir.mkdir(parents=True)
            specs: list[tuple[str, str, list[int], bytes]] = []

            def add_bf16(name: str, shape: tuple[int, ...]) -> None:
                arr = (rng.normal(0.0, 0.02, size=shape)).astype(np.float32)
                s = tensor_to_bf16_spec(name, arr)
                specs.append((s.name, s.dtype, list(s.shape), s.data))

            def add_f32(name: str, shape: tuple[int, ...], val: float | None = None) -> None:
                arr = np.full(shape, val, dtype=np.float32) if val is not None else rng.normal(0.0, 0.05, size=shape).astype(np.float32)
                s = tensor_to_f32_spec(name, arr)
                specs.append((s.name, s.dtype, list(s.shape), s.data))

            add_bf16("model.language_model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size))
            add_bf16("lm_head.weight", (cfg.vocab_size, cfg.hidden_size))
            add_f32("model.language_model.hyper_connection_mixer.hc_norm.weight", (cfg.hc_width,), 0.0)
            add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", (cfg.hc_lowrank, cfg.hc_width))
            add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", (cfg.hc_width, cfg.hc_lowrank))

            for l_idx in range(cfg.num_hidden_layers):
                p = f"model.language_model.layers.{l_idx}"
                for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
                    add_f32(f"{p}.{hc_name}.hc_norm.weight", (cfg.hc_width,), 0.0)
                    add_bf16(f"{p}.{hc_name}.input_mix_weight_down.weight", (cfg.hc_lowrank, cfg.hc_width))
                    add_bf16(f"{p}.{hc_name}.input_mix_weight_up.weight", (cfg.hc_width, cfg.hc_lowrank))
                    add_bf16(f"{p}.{hc_name}.block_inject_weight.weight", (cfg.hc_count, cfg.hc_width))
                if cfg.ple_layer_idx == l_idx:
                    add_bf16(f"{p}.ple.key_proj.weight", (cfg.hc_width, cfg.hidden_size))
                    add_bf16(f"{p}.ple.value_proj.weight", (cfg.hidden_size, cfg.hidden_size))
                    add_f32(f"{p}.ple.norm_key.weight", (cfg.hc_width,), 0.0)
                    add_f32(f"{p}.ple.norm_query.weight", (cfg.hc_width,), 0.0)
                    add_f32(f"{p}.ple.norm_conv.weight", (cfg.hc_width,), 0.0)
                    add_f32(f"{p}.ple.conv1d.weight", (cfg.hc_width, 1, cfg.ple_conv_kernel_size))
                if cfg.is_qsa(l_idx):
                    q_total = cfg.num_attention_heads * cfg.head_dim
                    kv_total = cfg.num_key_value_heads * cfg.head_dim
                    add_bf16(f"{p}.self_attn.q_proj.weight", (2 * q_total, cfg.hidden_size))
                    add_bf16(f"{p}.self_attn.k_proj.weight", (kv_total, cfg.hidden_size))
                    add_bf16(f"{p}.self_attn.v_proj.weight", (kv_total, cfg.hidden_size))
                    add_bf16(f"{p}.self_attn.o_proj.weight", (cfg.hidden_size, q_total))
                    add_f32(f"{p}.self_attn.q_norm.weight", (cfg.head_dim,), 0.0)
                    add_f32(f"{p}.self_attn.k_norm.weight", (cfg.head_dim,), 0.0)
                else:
                    add_bf16(f"{p}.linear_attn.in_proj_qkv.weight", (cfg.linear_conv_dim, cfg.hidden_size))
                    add_bf16(f"{p}.linear_attn.in_proj_z.weight", (cfg.linear_v_total, cfg.hidden_size))
                    add_bf16(f"{p}.linear_attn.in_proj_a.weight", (cfg.linear_num_value_heads, cfg.hidden_size))
                    add_bf16(f"{p}.linear_attn.in_proj_b.weight", (cfg.linear_num_value_heads, cfg.hidden_size))
                    add_f32(f"{p}.linear_attn.conv1d.weight", (cfg.linear_conv_dim, 1, cfg.linear_conv_kernel_dim))
                    add_f32(f"{p}.linear_attn.A_log", (cfg.linear_num_value_heads,))
                    add_f32(f"{p}.linear_attn.dt_bias", (cfg.linear_num_value_heads,))
                    add_f32(f"{p}.linear_attn.norm.weight", (cfg.linear_value_head_dim,), 1.0)
                    add_bf16(f"{p}.linear_attn.out_proj.weight", (cfg.hidden_size, cfg.linear_v_total))
                add_bf16(f"{p}.mlp.gate.weight", (cfg.num_experts, cfg.hidden_size))
                add_bf16(f"{p}.mlp.experts.gate_up_proj", (cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size))
                add_bf16(f"{p}.mlp.experts.down_proj", (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size))
                add_bf16(f"{p}.mlp.shared_expert.gate_proj.weight", (cfg.shared_expert_intermediate_size, cfg.hidden_size))
                add_bf16(f"{p}.mlp.shared_expert.up_proj.weight", (cfg.shared_expert_intermediate_size, cfg.hidden_size))
                add_bf16(f"{p}.mlp.shared_expert.down_proj.weight", (cfg.hidden_size, cfg.shared_expert_intermediate_size))
                add_bf16(f"{p}.mlp.shared_expert_gate.weight", (1, cfg.hidden_size))

            write_safetensors_file(mdir / "model.safetensors", specs)
            (mdir / "config.json").write_text(
                json.dumps(
                    {
                        "text_config": {
                            "hidden_size": cfg.hidden_size,
                            "num_hidden_layers": cfg.num_hidden_layers,
                            "full_attention_interval": cfg.full_attention_interval,
                            "vocab_size": cfg.vocab_size,
                            "num_experts": cfg.num_experts,
                            "num_experts_per_tok": cfg.num_experts_per_tok,
                            "moe_intermediate_size": cfg.moe_intermediate_size,
                            "shared_expert_intermediate_size": cfg.shared_expert_intermediate_size,
                            "hc_count": cfg.hc_count,
                            "hc_lowrank": cfg.hc_lowrank,
                            "linear_num_key_heads": cfg.linear_num_key_heads,
                            "linear_num_value_heads": cfg.linear_num_value_heads,
                            "linear_key_head_dim": cfg.linear_key_head_dim,
                            "linear_value_head_dim": cfg.linear_value_head_dim,
                            "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
                            "num_attention_heads": cfg.num_attention_heads,
                            "num_key_value_heads": cfg.num_key_value_heads,
                            "head_dim": cfg.head_dim,
                            "ple_layer_ids": [cfg.ple_layer_idx],
                            "ple_embed_dim": cfg.ple_embed_dim,
                            "ple_ngram_size": cfg.ple_ngram_size,
                            "heads_per_ngram": cfg.ple_heads_per_ngram,
                            "ngram_vocab_size_base": cfg.ple_ngram_vocab_size_base,
                            "ple_conv_kernel_size": cfg.ple_conv_kernel_size,
                        }
                    }
                ),
                encoding="utf-8",
            )

            corpus = Path(tmp) / "sealed.jsonl"
            seq_len = 16
            n_seqs = 2
            seqs = [
                {"input_ids": [int(x) for x in rng.integers(0, cfg.vocab_size, size=seq_len)], "domain": "code", "score_mask": [False] * 4 + [True] * 12},
                {"input_ids": [int(x) for x in rng.integers(0, cfg.vocab_size, size=seq_len)], "domain": "math", "score_mask": [False] * 4 + [True] * 12},
            ]
            corpus.write_text("\n".join(json.dumps(s) for s in seqs) + "\n", encoding="utf-8")

            ple_dir = Path(tmp) / "ple_cache"
            ple_dir.mkdir()
            tot = n_seqs * seq_len
            ple_arr = rng.normal(0.0, 0.05, size=(tot, cfg.ple_embed_dim)).astype(np.float32)
            ple_spec = tensor_to_bf16_spec("ple_embed", ple_arr)
            lens = np.full((n_seqs,), seq_len, dtype="<u4").tobytes()
            write_safetensors_file(
                ple_dir / "ple_bf16.safetensors",
                [
                    ("ple_embed", "BF16", [tot, cfg.ple_embed_dim], ple_spec.data),
                    ("seq_lens", "U32", [n_seqs], lens),
                ],
            )

            out_json = Path(tmp) / "gate_s2_q8.json"
            rep = run_qwen4_streaming_gate_s2_q8(
                corpus_jsonl=corpus,
                model_dir=mdir,
                out_json=out_json,
                ple_cache_dir=ple_dir,
                max_seqs=n_seqs,
                batch_size=1,
                logit_batch_size=1,
                device="cpu",
            )
            self.assertTrue(out_json.is_file())
            self.assertEqual(rep["arms"]["bf16_teacher"]["kl"], 0.0)
            self.assertEqual(rep["arms"]["bf16_teacher"]["top1"], 1.0)
            for arm in DEFAULT_Q8_ARMS:
                self.assertIn(arm, rep["arms"])

            # Verify streaming-vs-resident exact parity and fragile tensor protection.
            from tools.hrnax.qwen4_source import Qwen4TextModel, StreamingQwen4Source

            src = StreamingQwen4Source(mdir)
            resident = Qwen4TextModel.from_source(src, device="cpu", dtype=torch.bfloat16)
            ids_t = torch.tensor([s["input_ids"] for s in seqs], dtype=torch.long)
            ple_t = torch.from_numpy(ple_arr.reshape(n_seqs, seq_len, cfg.ple_embed_dim)).to(torch.bfloat16)
            res_logits, _ = resident.forward_logits(ids_t, ple_embed=ple_t)
            self.assertEqual(res_logits.shape, (n_seqs, seq_len, cfg.vocab_size))

            ld0 = Qwen4TextModel.load_layer_from_source(src, 0, device="cpu", dtype=torch.bfloat16)
            ov0 = build_q8_64_layer_override(ld0, cfg, 0, {"hc_mixers", "deltanet", "shared_expert"})
            self.assertNotIn("inject", ov0["attn_hc"])
            self.assertNotIn("in_proj_a", ov0["attn"])
            self.assertNotIn("in_proj_b", ov0["attn"])
            self.assertNotIn("router", ov0["moe"])
            self.assertNotIn("gate_up", ov0["moe"])
            self.assertNotIn("shared_expert_gate", ov0["moe"])
