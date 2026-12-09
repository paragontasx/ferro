"""Offline tests for the Colab-CLI `Q1-DL1` cook driver (`colab_q1_dl1.py`).

The tiny end-to-end test runs the real `teacher -> ptq -> qad -> eval` stages on a synthetic 4-layer Qwen4
source (no network) and checks the layer-streamed teacher is bit-identical to the resident-model teacher.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path

from tools.hrnax.qwen4_pack import tensor_to_bf16_spec, tensor_to_f32_spec
from tools.hrnax.qwen4_pack_ple import write_safetensors_file
from tools.hrnax.qwen4_source import Qwen4TextConfig

try:
    import numpy as _np
except ImportError:
    _np = None
try:
    import torch as _torch
except ImportError:
    _torch = None


class TestColabQ1Dl1Helpers(unittest.TestCase):
    def test_env_tokens_are_cleared_on_import(self) -> None:
        os.environ["HF_TOKEN"] = "x"
        import importlib

        import tools.hrnax.colab_q1_dl1 as drv

        importlib.reload(drv)
        for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
            self.assertNotIn(k, os.environ)

    def test_sealed_guard_rejects_overlap_but_ignores_boilerplate(self) -> None:
        from tools.hrnax.colab_q1_dl1 import NGRAM, build_sealed_guard, _ngram_hashes

        boiler = list(range(1000, 1000 + NGRAM + 4))
        sealed = []
        for i in range(6):
            sealed.append(boiler + [5000 + i * 100 + j for j in range(80)])
        content, exact = build_sealed_guard(sealed)
        self.assertEqual(len(exact), 6)
        # Shared boilerplate n-grams occur in 6 > 3 sequences: not content.
        self.assertFalse(any(h in content for h in _ngram_hashes(boiler)))
        # Unique body n-grams are content.
        body = sealed[0][-60:]
        self.assertTrue(any(h in content for h in _ngram_hashes(body)))
        # Disjoint candidate is not flagged.
        cand = [9000 + j for j in range(120)]
        self.assertFalse(any(h in content for h in _ngram_hashes(cand)))

    def test_pack_domain_balanced_zero_eos_and_sealed_disjoint(self) -> None:
        from tools.hrnax.colab_q1_dl1 import QWEN4_EOS, SEQ_LEN, _ngram_hashes, _pack_domain, build_sealed_guard
        from tools.hrnax.qwen4_prep_corpus import _FallbackQwen4Tokenizer

        tok = _FallbackQwen4Tokenizer(vocab_size=50_000)
        words = [f"w{i}" for i in range(20_000)]

        def _doc(k: int, n: int) -> str:
            return " ".join(words[(k * 37 + j * 7) % len(words)] for j in range(n))

        items = [{"domain": "code", "prompt": _doc(k, 40), "response": _doc(k + 5000, 600)} for k in range(40)]
        # The sealed set contains exactly item 0's content -> its windows must be rejected.
        sealed_ids = tok.encode_messages(
            [{"role": "user", "content": items[0]["prompt"]}, {"role": "assistant", "content": items[0]["response"]}],
            effort="off",
        )
        sealed_seqs = [sealed_ids[:SEQ_LEN]]
        g_ng, g_ex = build_sealed_guard(sealed_seqs)
        seen: set = set()
        recs = _pack_domain(items, 6, tok.encode_messages, "code", g_ng, g_ex, [], seen, 0)
        self.assertEqual(len(recs), 6)
        self.assertEqual(len({r["sha256"] for r in recs}), 6)
        for r in recs:
            self.assertEqual(len(r["input_ids"]), SEQ_LEN)
            self.assertNotIn(QWEN4_EOS, r["input_ids"])
            self.assertFalse(any(h in g_ng for h in _ngram_hashes(r["input_ids"])))
            self.assertEqual(r["domain"], "code")

    def test_t4_codec_default_and_early_floor_parser(self) -> None:
        from tools.hrnax.colab_q1_dl1 import (
            DEFAULT_Q1_DL1_T4_CODEC,
            VALID_Q1_DL1_T4_CODECS,
            _parse_early_floor_layers,
        )

        self.assertEqual(DEFAULT_Q1_DL1_T4_CODEC, "dl1_4.5b")
        self.assertIn("dl1_4.5b", VALID_Q1_DL1_T4_CODECS)
        self.assertIn("dl1_4b_l13", VALID_Q1_DL1_T4_CODECS)
        self.assertIn("dl1_4b", VALID_Q1_DL1_T4_CODECS)
        self.assertEqual(_parse_early_floor_layers("0,1"), (0, 1))
        self.assertEqual(_parse_early_floor_layers(""), ())
        self.assertEqual(_parse_early_floor_layers(None), (0, 1))
        self.assertEqual(_parse_early_floor_layers([0, 2]), (0, 2))


def _tiny_cfg() -> Qwen4TextConfig:
    return Qwen4TextConfig(
        vocab_size=256,
        hidden_size=256,
        hc_count=4,
        hc_lowrank=32,
        num_hidden_layers=4,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.25,
        rope_theta=10_000_000.0,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_value_head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        ple_layer_idx=1,
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ple_conv_dilation=1,
        output_gate_type="sigmoid",
        norm_topk_prob=True,
    )


@unittest.skipIf(_np is None or _torch is None, "requires NumPy + PyTorch")
class TestColabQ1Dl1TinyEndToEnd(unittest.TestCase):
    def test_teacher_ptq_qad_eval_stages_on_tiny_source(self) -> None:
        from tools.hrnax import colab_q1_dl1 as drv
        from tools.hrnax.qwen4_decomp import _compute_teacher_top64_from_x_final
        from tools.hrnax.qwen4_source import Qwen4TextModel, StreamingQwen4Source

        _torch.manual_seed(7)
        rng = _np.random.default_rng(7)
        cfg = _tiny_cfg()
        h, hc_w, hc_r = cfg.hidden_size, cfg.hc_width, cfg.hc_lowrank
        ne, mi, si = cfg.num_experts, cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size
        conv_dim, v_tot = cfg.linear_conv_dim, cfg.linear_v_total
        q_out = 2 * cfg.num_attention_heads * cfg.head_dim
        kv_out = cfg.num_key_value_heads * cfg.head_dim
        o_in = cfg.num_attention_heads * cfg.head_dim
        idx_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
        lm = "model.language_model"

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "src"
            src_dir.mkdir()
            work = root / "work"
            work.mkdir()
            raw_cfg = {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": h,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "full_attention_interval": cfg.full_attention_interval,
                    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                    "vocab_size": cfg.vocab_size,
                    "num_experts": ne,
                    "num_experts_per_tok": cfg.num_experts_per_tok,
                    "moe_intermediate_size": mi,
                    "shared_expert_intermediate_size": si,
                    "norm_topk_prob": True,
                    "hc_count": cfg.hc_count,
                    "hc_lowrank": hc_r,
                    "linear_num_key_heads": cfg.linear_num_key_heads,
                    "linear_num_value_heads": cfg.linear_num_value_heads,
                    "linear_key_head_dim": cfg.linear_key_head_dim,
                    "linear_value_head_dim": cfg.linear_value_head_dim,
                    "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
                    "output_gate_type": "sigmoid",
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "rope_parameters": {
                        "rope_theta": cfg.rope_theta,
                        "partial_rotary_factor": cfg.partial_rotary_factor,
                        "mrope_section": [3, 3, 2],
                    },
                    "indexer_n_heads": cfg.indexer_n_heads,
                    "indexer_kv_heads": cfg.indexer_kv_heads,
                    "indexer_head_dim": cfg.indexer_head_dim,
                    "ple_layer_ids": [2],
                    "ple_embed_dim": cfg.ple_embed_dim,
                    "ple_conv_kernel_size": cfg.ple_conv_kernel_size,
                    "ple_conv_dilation": cfg.ple_conv_dilation,
                    "rms_norm_eps": cfg.rms_norm_eps,
                },
            }
            (src_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

            st = []

            def bf(name: str, shape: tuple, scale: float = 0.04) -> None:
                sp = tensor_to_bf16_spec(name, rng.normal(0.0, scale, shape).astype(_np.float32))
                st.append((sp.name, sp.dtype, list(sp.shape), sp.data))

            bf(f"{lm}.embed_tokens.weight", (cfg.vocab_size, h), 0.1)
            bf("lm_head.weight", (cfg.vocab_size, h), 0.05)
            fhc = f"{lm}.hyper_connection_mixer"
            bf(f"{fhc}.hc_norm.weight", (hc_w,), 0.02)
            bf(f"{fhc}.input_mix_weight_down.weight", (hc_r, hc_w), 0.03)
            bf(f"{fhc}.input_mix_weight_up.weight", (hc_w, hc_r), 0.03)
            for l in range(cfg.num_hidden_layers):
                p = f"{lm}.layers.{l}"
                if cfg.ple_layer_idx == l:
                    pp = f"{p}.ple"
                    bf(f"{pp}.key_proj.weight", (hc_w, cfg.ple_embed_dim), 0.03)
                    bf(f"{pp}.value_proj.weight", (h, cfg.ple_embed_dim), 0.03)
                    bf(f"{pp}.conv1d.weight", (hc_w, 1, cfg.ple_conv_kernel_size), 0.05)
                    for nm in ("norm_query", "norm_key", "norm_conv"):
                        bf(f"{pp}.{nm}.weight", (hc_w,), 0.02)
                for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
                    hp = f"{p}.{hcn}"
                    bf(f"{hp}.hc_norm.weight", (hc_w,), 0.02)
                    bf(f"{hp}.input_mix_weight_down.weight", (hc_r, hc_w), 0.03)
                    bf(f"{hp}.input_mix_weight_up.weight", (hc_w, hc_r), 0.03)
                    bf(f"{hp}.block_inject_weight.weight", (cfg.hc_count, hc_w), 0.03)
                if cfg.is_qsa(l):
                    sa = f"{p}.self_attn"
                    bf(f"{sa}.q_proj.weight", (q_out, h))
                    bf(f"{sa}.k_proj.weight", (kv_out, h))
                    bf(f"{sa}.v_proj.weight", (kv_out, h))
                    bf(f"{sa}.o_proj.weight", (h, o_in))
                    bf(f"{sa}.q_norm.weight", (cfg.head_dim,), 0.02)
                    bf(f"{sa}.k_norm.weight", (cfg.head_dim,), 0.02)
                    bf(f"{sa}.indexer.index_qk_proj.weight", (idx_out, h), 0.03)
                    bf(f"{sa}.indexer.q_layernorm.weight", (cfg.indexer_head_dim,), 0.02)
                    bf(f"{sa}.indexer.k_layernorm.weight", (cfg.indexer_head_dim,), 0.02)
                else:
                    la = f"{p}.linear_attn"
                    bf(f"{la}.in_proj_qkv.weight", (conv_dim, h))
                    bf(f"{la}.in_proj_z.weight", (v_tot, h))
                    bf(f"{la}.out_proj.weight", (h, v_tot))
                    bf(f"{la}.in_proj_a.weight", (cfg.linear_num_value_heads, h), 0.03)
                    bf(f"{la}.in_proj_b.weight", (cfg.linear_num_value_heads, h), 0.03)
                    bf(f"{la}.conv1d.weight", (conv_dim, 1, cfg.linear_conv_kernel_dim), 0.05)
                    sa_ = tensor_to_f32_spec(f"{la}.A_log", _np.full((cfg.linear_num_value_heads,), -1.0, dtype=_np.float32))
                    st.append((sa_.name, sa_.dtype, list(sa_.shape), sa_.data))
                    bf(f"{la}.dt_bias", (cfg.linear_num_value_heads,), 0.02)
                    sn = tensor_to_bf16_spec(f"{la}.norm.weight", _np.ones((cfg.linear_value_head_dim,), dtype=_np.float32))
                    st.append((sn.name, sn.dtype, list(sn.shape), sn.data))
                mlp = f"{p}.mlp"
                bf(f"{mlp}.gate.weight", (ne, h), 0.05)
                bf(f"{mlp}.shared_expert_gate.weight", (1, h), 0.05)
                bf(f"{mlp}.shared_expert.gate_proj.weight", (si, h))
                bf(f"{mlp}.shared_expert.up_proj.weight", (si, h))
                bf(f"{mlp}.shared_expert.down_proj.weight", (h, si))
                bf(f"{mlp}.experts.gate_up_proj", (ne, 2 * mi, h))
                bf(f"{mlp}.experts.down_proj", (ne, h, mi))
            write_safetensors_file(src_dir / "model.safetensors", st)

            n_calib, n_sealed, seq_len = 4, 3, 16
            calib = rng.integers(3, cfg.vocab_size, size=(n_calib, seq_len)).tolist()
            sealed = rng.integers(3, cfg.vocab_size, size=(n_sealed, seq_len)).tolist()
            doms = ["chat", "code", "chat"]
            (work / "calib_1024_bal.jsonl").write_text("\n".join(json.dumps({"input_ids": s}) for s in calib) + "\n")
            sealed_path = work / "sealed_clean_256.jsonl"
            sealed_path.write_text(
                "\n".join(json.dumps({"input_ids": s, "domain": d}) for s, d in zip(sealed, doms)) + "\n"
            )

            ple_dir = work / "ple_cache"
            ple_dir.mkdir()
            tot = (n_calib + n_sealed) * seq_len
            ple_arr = rng.normal(0.0, 0.05, size=(tot, cfg.ple_embed_dim)).astype(_np.float32)
            ple_spec = tensor_to_bf16_spec("ple_embed", ple_arr)
            lens = _np.full((n_calib + n_sealed,), seq_len, dtype="<u4").tobytes()
            for fn in ("ple_bf16.safetensors", "ple_q8.safetensors"):
                write_safetensors_file(
                    ple_dir / fn,
                    [
                        ("ple_embed", "BF16", [tot, cfg.ple_embed_dim], ple_spec.data),
                        ("seq_lens", "U32", [n_calib + n_sealed], lens),
                    ],
                )

            a = argparse.Namespace(
                repo_id="unused",
                device="cpu",
                batch_size=2,
                logit_batch_size=2,
                sealed_jsonl=str(sealed_path),
                moe_cap_gib=4.35e6 / float(1024**3),
                t4_codec="dl1_4.5b",
                early_floor_layers="",
                dl1_lookahead=4,
                dl1_passes=1,
                step3a_steps=2,
                skip_download=True,
            )

            drv.stage_teacher(a, work, src_dir)

            # Layer-streamed teacher must be bit-identical to the resident-model teacher.
            src = StreamingQwen4Source(src_dir)
            teacher = Qwen4TextModel.from_source(src, device="cpu", dtype=_torch.bfloat16)
            ple_t = _torch.from_numpy(ple_arr).to(_torch.bfloat16).reshape(n_calib + n_sealed, seq_len, cfg.ple_embed_dim)
            h_s = teacher.embed_to_h(_torch.tensor(sealed, dtype=_torch.long))
            for l in range(cfg.num_hidden_layers):
                teacher.forward_layer_all(l, h_s, ple_all=ple_t[n_calib:] if cfg.ple_layer_idx == l else None, batch_size=2)
            ref = _compute_teacher_top64_from_x_final(teacher, teacher.final_x_all(h_s, batch_size=2), batch_size=2)
            got = _torch.load(work / "teacher_cache" / "sealed_clean_256_teacher.pt", weights_only=True)
            self.assertTrue(_torch.equal(ref["top64_idx"], got["top64_idx"]))
            self.assertTrue(_torch.equal(ref["argmax"], got["argmax"]))
            self.assertTrue(_torch.allclose(ref["top64_logp"], got["top64_logp"], atol=1e-6))

            scan = json.loads((work / "reports" / "calib_1024_scan.json").read_text())
            for l in range(cfg.num_hidden_layers):
                self.assertEqual(sum(scan["hit_counts"][l]), n_calib * seq_len * cfg.num_experts_per_tok)
                self.assertTrue(all(v >= 0.0 for v in scan["sens_gu"][l]))
            # NextAttnHcMixed taps exist only for layers (20, 24, ...) which a 4-layer tiny model lacks.
            hd = _torch.load(work / "teacher_cache" / "calib_1024_hdiag.pt", weights_only=True)
            self.assertEqual(tuple(hd["h_diag_gu"].shape), (cfg.num_hidden_layers, h))
            self.assertEqual(tuple(hd["h_diag_dn"].shape), (cfg.num_hidden_layers, ne, mi))

            drv.stage_ptq(a, work, src_dir)
            drv.stage_qad(a, work)
            drv.stage_eval(a, work)

            rep = json.loads((work / "reports" / "q1_dl1_final_domain_eval.json").read_text())
            self.assertIn("chat", rep["domains"])
            self.assertIn("code", rep["domains"])
            self.assertEqual(rep["domains"]["chat"]["seqs"], 2)
            self.assertEqual(rep["t4_codec"], "dl1_4.5b")
            self.assertFalse(rep["t3_codec_present"])
            self.assertTrue(rep["integrity"]["ok"])
            self.assertGreater(rep["tier_totals_gu_[t8,t6,dl1_4.5b]"][2], 0)
            self.assertGreater(rep["tier_totals_dn_[t8,t6,dl1_4.5b]"][2], 0)
            self.assertIn("lt5", rep["teacher_ppl_buckets"])

            ptq_rep = json.loads((work / "reports" / "ptq_q1_dl1_report.json").read_text())
            self.assertEqual(ptq_rep["policy"]["t4_codec"], "dl1_4.5b")
            self.assertIsInstance(ptq_rep["policy"]["moe_budget_bytes"], int)

            from tools.hrnax.qwen4_pack import HrnaxV6PackReader

            rdr = HrnaxV6PackReader(work / "packs" / "qwen4-35b-a3b-q1-dl1-final")
            self.assertEqual(rdr.quantization_config["t4_codec"], "dl1_4.5b")
            gu_checked = False
            dn_checked = False
            for l_idx in range(cfg.num_hidden_layers):
                gu_key = f"model.language_model.layers.{l_idx}.mlp.experts.gate_up.hrq_w_t4"
                if rdr.has_tensor(gu_key):
                    self.assertEqual(rdr.read_torch(gu_key).shape[-1], (h * 9) // 16)
                    gu_checked = True
                dn_key = f"model.language_model.layers.{l_idx}.mlp.experts.down.hrq_w_t4"
                if rdr.has_tensor(dn_key):
                    self.assertEqual(rdr.read_torch(dn_key).shape[-1], (mi * 9) // 16)
                    dn_checked = True
            self.assertTrue(gu_checked and dn_checked)

            g2 = json.loads((work / "reports" / "gate_g2_q1_dl1_report.json").read_text())
            self.assertTrue(g2["gate_g2"]["bake_in_pass"])
            self.assertEqual(g2["t4_bit_flips"], 0)


if __name__ == "__main__":
    unittest.main()
