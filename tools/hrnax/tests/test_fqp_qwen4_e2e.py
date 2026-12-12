from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import numpy as _np
    import torch as _torch
except ImportError:
    _np = None  # type: ignore[assignment]
    _torch = None  # type: ignore[assignment]

_HAS_TORCH = _torch is not None and _np is not None


def _write_tiny_qwen4_bf16_src(src_dir: Path, seed: int = 20261211) -> Any:
    from tools.hrnax.qwen4_pack import tensor_to_bf16_spec, tensor_to_f32_spec
    from tools.hrnax.qwen4_ple_gather import write_safetensors_file
    from tools.hrnax.qwen4_source import Qwen4TextConfig

    _torch.manual_seed(seed)
    rng = _np.random.default_rng(seed)
    cfg = Qwen4TextConfig.tiny()
    h, hc_w, hc_r = cfg.hidden_size, cfg.hc_width, cfg.hc_lowrank
    ne, mi, si = cfg.num_experts, cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size
    conv_dim, v_tot = cfg.linear_conv_dim, cfg.linear_v_total
    q_out = 2 * cfg.num_attention_heads * cfg.head_dim
    kv_out = cfg.num_key_value_heads * cfg.head_dim
    o_in = cfg.num_attention_heads * cfg.head_dim
    idx_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
    lm = "model.language_model"

    raw_cfg = {
        "model_type": "qwen4_moe",
        "bos_token_id": 2,
        "eos_token_id": 2,
        "text_config": {
            "hidden_size": h,
            "num_hidden_layers": cfg.num_hidden_layers,
            "full_attention_interval": cfg.full_attention_interval,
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
            "rope_parameters": {"rope_theta": cfg.rope_theta, "partial_rotary_factor": cfg.partial_rotary_factor},
            "indexer_n_heads": cfg.indexer_n_heads,
            "indexer_kv_heads": cfg.indexer_kv_heads,
            "indexer_head_dim": cfg.indexer_head_dim,
            "ple_layer_ids": [2],
            "ple_embed_dim": cfg.ple_embed_dim,
            "ple_conv_kernel_size": cfg.ple_conv_kernel_size,
            "ple_conv_dilation": cfg.ple_conv_dilation,
        },
    }
    (src_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    st_specs = []

    def _add_bf16(name: str, shape: tuple, scale: float = 0.04) -> None:
        spec = tensor_to_bf16_spec(name, rng.normal(0.0, scale, shape).astype(_np.float32))
        st_specs.append((spec.name, spec.dtype, list(spec.shape), spec.data))

    _add_bf16(f"{lm}.embed_tokens.weight", (cfg.vocab_size, h), 0.1)
    _add_bf16("lm_head.weight", (cfg.vocab_size, h), 0.05)
    fhc = f"{lm}.hyper_connection_mixer"
    _add_bf16(f"{fhc}.hc_norm.weight", (hc_w,), 0.02)
    _add_bf16(f"{fhc}.input_mix_weight_down.weight", (hc_r, hc_w), 0.03)
    _add_bf16(f"{fhc}.input_mix_weight_up.weight", (hc_w, hc_r), 0.03)

    for l in range(cfg.num_hidden_layers):
        p = f"{lm}.layers.{l}"
        if cfg.ple_layer_idx == l:
            pp = f"{p}.ple"
            _add_bf16(f"{pp}.key_proj.weight", (hc_w, cfg.ple_embed_dim), 0.03)
            _add_bf16(f"{pp}.value_proj.weight", (h, cfg.ple_embed_dim), 0.03)
            _add_bf16(f"{pp}.conv1d.weight", (hc_w, 1, cfg.ple_conv_kernel_size), 0.05)
            for nm in ("norm_query", "norm_key", "norm_conv"):
                _add_bf16(f"{pp}.{nm}.weight", (hc_w,), 0.02)
        for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
            hp = f"{p}.{hcn}"
            _add_bf16(f"{hp}.hc_norm.weight", (hc_w,), 0.02)
            _add_bf16(f"{hp}.input_mix_weight_down.weight", (hc_r, hc_w), 0.03)
            _add_bf16(f"{hp}.input_mix_weight_up.weight", (hc_w, hc_r), 0.03)
            _add_bf16(f"{hp}.block_inject_weight.weight", (cfg.hc_count, hc_w), 0.03)
        if cfg.is_qsa(l):
            sa = f"{p}.self_attn"
            _add_bf16(f"{sa}.q_proj.weight", (q_out, h), 0.04)
            _add_bf16(f"{sa}.k_proj.weight", (kv_out, h), 0.04)
            _add_bf16(f"{sa}.v_proj.weight", (kv_out, h), 0.04)
            _add_bf16(f"{sa}.o_proj.weight", (h, o_in), 0.04)
            _add_bf16(f"{sa}.q_norm.weight", (cfg.head_dim,), 0.02)
            _add_bf16(f"{sa}.k_norm.weight", (cfg.head_dim,), 0.02)
            _add_bf16(f"{sa}.indexer.index_qk_proj.weight", (idx_out, h), 0.03)
            _add_bf16(f"{sa}.indexer.q_layernorm.weight", (cfg.indexer_head_dim,), 0.02)
            _add_bf16(f"{sa}.indexer.k_layernorm.weight", (cfg.indexer_head_dim,), 0.02)
        else:
            la = f"{p}.linear_attn"
            _add_bf16(f"{la}.in_proj_qkv.weight", (conv_dim, h), 0.04)
            _add_bf16(f"{la}.in_proj_z.weight", (v_tot, h), 0.04)
            _add_bf16(f"{la}.out_proj.weight", (h, v_tot), 0.04)
            _add_bf16(f"{la}.in_proj_a.weight", (cfg.linear_num_value_heads, h), 0.03)
            _add_bf16(f"{la}.in_proj_b.weight", (cfg.linear_num_value_heads, h), 0.03)
            _add_bf16(f"{la}.conv1d.weight", (conv_dim, 1, cfg.linear_conv_kernel_dim), 0.05)
            sp_a = tensor_to_f32_spec(f"{la}.A_log", _np.full((cfg.linear_num_value_heads,), -1.0, dtype=_np.float32))
            st_specs.append((sp_a.name, sp_a.dtype, list(sp_a.shape), sp_a.data))
            _add_bf16(f"{la}.dt_bias", (cfg.linear_num_value_heads,), 0.02)
            sp_n = tensor_to_bf16_spec(f"{la}.norm.weight", _np.ones((cfg.linear_value_head_dim,), dtype=_np.float32))
            st_specs.append((sp_n.name, sp_n.dtype, list(sp_n.shape), sp_n.data))
        mlp = f"{p}.mlp"
        _add_bf16(f"{mlp}.gate.weight", (ne, h), 0.05)
        _add_bf16(f"{mlp}.shared_expert_gate.weight", (1, h), 0.05)
        _add_bf16(f"{mlp}.shared_expert.gate_proj.weight", (si, h), 0.04)
        _add_bf16(f"{mlp}.shared_expert.up_proj.weight", (si, h), 0.04)
        _add_bf16(f"{mlp}.shared_expert.down_proj.weight", (h, si), 0.04)
        _add_bf16(f"{mlp}.experts.gate_up_proj", (ne, 2 * mi, h), 0.04)
        _add_bf16(f"{mlp}.experts.down_proj", (ne, h, mi), 0.04)

    write_safetensors_file(src_dir / "model.safetensors", st_specs)
    return cfg


class TestFqpQwen4E2E(unittest.TestCase):
    def test_fqp_quality_e2e_ple_splits_val_firewall_masked_eval_and_gate_g2(self) -> None:
        if _torch is None or _np is None:
            self.skipTest("NumPy + PyTorch required for FQP Qwen4 E2E test")

        from tools.fqp import FQP_DOMAINS
        from tools.fqp.cook_qwen4 import (
            build_qwen4_cook_config,
            calibrate_live_layer_rms_qwen4,
            write_ple_splits_manifest,
        )
        from tools.fqp.eval_blind import evaluate_clean_blind_from_metrics
        from tools.fqp.receipt import build_protocol_receipt, write_protocol_receipt
        from tools.fqp.spec import ProtocolProvenance
        from tools.hrnax.qwen4_decomp import _compute_teacher_top64_from_x_final
        from tools.hrnax.qwen4_pack import tensor_to_bf16_spec, validate_qwen4_v6_quantization_config
        from tools.hrnax.qwen4_ple_gather import write_safetensors_file
        from tools.hrnax.qwen4_ptq import (
            _load_ple_splits_for_corpora,
            eval_hrnax_v6_pack_streaming_torch,
            run_qwen4_ptq_gpu,
        )
        from tools.hrnax.qwen4_qad import _make_qwen4_student_class, run_qwen4_qad_gpu
        from tools.hrnax.qwen4_source import Qwen4TextModel, StreamingQwen4Source

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "bf16_src"
            src_dir.mkdir()
            cfg = _write_tiny_qwen4_bf16_src(src_dir)

            # 1. Build tiny synthetic corpus (calib=5, val=5, sealed=5, seq_len=12) with real score_mask!
            seq_len = 12
            cdir = root / "corpus"
            cdir.mkdir()
            rng = _np.random.default_rng(77)

            def _make_split(fname: str, count: int, offset_seed: int) -> Path:
                rows: List[Dict[str, Any]] = []
                for idx in range(count):
                    dom = FQP_DOMAINS[idx % len(FQP_DOMAINS)]
                    ids = rng.integers(3, cfg.vocab_size, size=(seq_len,)).tolist()
                    mask = [False] * 4 + [True] * (seq_len - 4)
                    rows.append(
                        {
                            "input_ids": ids,
                            "score_mask": mask,
                            "domain": dom,
                            "effort": "high",
                            "on_policy": (idx % 2 == 0 and "calib" in fname),
                            "raw_continuation": (dom == "prose"),
                            "scored_tokens": sum(1 for x in mask if x),
                            "sha256": f"{fname}_{offset_seed}_{idx}",
                        }
                    )
                p = cdir / fname
                p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                return p

            calib_p = _make_split("calib_5.jsonl", 5, 1)
            val_p = _make_split("val_5.jsonl", 5, 2)
            sealed_p = _make_split("sealed_5.jsonl", 5, 3)

            # 2. Write synthetic PLE cache [calib(5), val(5), sealed(5)] + ple_splits.json.
            ple_dir = root / "ple_cache"
            ple_dir.mkdir()
            total_seqs = 15
            ple_arr = rng.normal(0.0, 0.05, size=(total_seqs * seq_len, cfg.ple_embed_dim)).astype(_np.float32)
            q8_bytes = tensor_to_bf16_spec("ple_embed", ple_arr).data
            lens_bytes = _np.full((total_seqs,), seq_len, dtype="<i4").tobytes()
            write_safetensors_file(
                ple_dir / "ple_q8.safetensors",
                [
                    ("ple_embed", "BF16", [total_seqs * seq_len, cfg.ple_embed_dim], q8_bytes),
                    ("seq_lens", "I32", [total_seqs], lens_bytes),
                ],
            )
            write_ple_splits_manifest(
                ple_dir,
                seq_len=seq_len,
                split_paths=[("calib", calib_p), ("val", val_p), ("sealed", sealed_p)],
            )

            # Verify negative guard on ple_splits count mismatch.
            with self.assertRaises(ValueError):
                _load_ple_splits_for_corpora(ple_dir, {"calib": 5, "val": 99}, seq_len)

            ple_splits = _load_ple_splits_for_corpora(ple_dir, {"calib": 5, "val": 5, "sealed": 5}, seq_len)

            # 3. Compute BF16 teacher caches with causal teacher_nll.
            src = StreamingQwen4Source(src_dir)
            model = Qwen4TextModel.from_source_streaming_shell(src, device="cpu", dtype=_torch.bfloat16)
            for l_idx in range(cfg.num_hidden_layers):
                model.layers[l_idx] = Qwen4TextModel.load_layer_from_source(src, l_idx, device="cpu", dtype=_torch.bfloat16)

            def _teacher_for(split_p: Path, ple_t: Any) -> Dict[str, Any]:
                recs = [json.loads(l) for l in split_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                ids = _torch.tensor([r["input_ids"] for r in recs], dtype=_torch.long)
                h = model.embed_to_h(ids)
                for l_idx in range(cfg.num_hidden_layers):
                    pb = ple_t if cfg.ple_layer_idx == l_idx else None
                    h, _ = model.forward_layer_all(l_idx, h, ple_all=pb, batch_size=5)
                xf = model.final_x_all(h, batch_size=5)
                return _compute_teacher_top64_from_x_final(model, xf, batch_size=5, input_ids=ids)

            calib_teacher = _teacher_for(calib_p, ple_splits["calib"])
            val_teacher = _teacher_for(val_p, ple_splits["val"])
            sealed_teacher = _teacher_for(sealed_p, ple_splits["sealed"])
            self.assertEqual(tuple(sealed_teacher["teacher_nll"].shape), (5, seq_len - 1))

            tdir = root / "teachers"
            tdir.mkdir()
            _torch.save(calib_teacher, tdir / "calib_teacher.pt")
            _torch.save(val_teacher, tdir / "val_teacher.pt")
            _torch.save(sealed_teacher, tdir / "sealed_teacher.pt")

            # 4. Run live layer RMS calibration (FQP-Quality) on tiny model.
            rms_rep = calibrate_live_layer_rms_qwen4(
                source_dir=src_dir,
                calib_jsonl=calib_p,
                ple_cache_dir=ple_dir,
                profile="quality",
                sample_layers=[0, cfg.num_hidden_layers - 1],
                sample_experts=4,
                calib_seqs_limit=5,
                batch_size=5,
                device="cpu",
            )
            self.assertLess(rms_rep["calibrated_tier_mse"]["t8"], rms_rep["calibrated_tier_mse"]["t6"])
            self.assertTrue(rms_rep["gate_s2_trunk"]["gate_s2_trunk_pass"])

            # 5. Run PTQ with FQP-Quality policy + protocol provenance + calibrated MSEs.
            cook_cfg = build_qwen4_cook_config(profile="quality")
            ptq_pack = root / "ptq_pack"
            ptq_rep = run_qwen4_ptq_gpu(
                model_dir=src_dir,
                calib_jsonl=calib_p,
                ple_cache_dir=ple_dir,
                ckpt_dir=root / "ptq_ckpt",
                out_pack_dir=ptq_pack,
                sku=cook_cfg["sku"],
                sealed_jsonl=sealed_p,
                sealed_teacher_pt=tdir / "sealed_teacher.pt",
                deltanet_tier_override="bf16",
                shared_expert_tier_override="bf16",
                early_floor_layers_override=(0,),
                asymmetric_gu_dn_override=True,
                normalize_layers=True,
                dn_gu_kl_ratio_override=rms_rep["dn_gu_kl_ratio"],
                tier_mse_proxies_override=rms_rep["calibrated_tier_mse"],
                protocol_provenance=cook_cfg["protocol_provenance"],
                batch_size=5,
                logit_batch_size=5,
                macro_seqs=5,
                device="cpu",
            )
            disk_qcfg = json.loads((ptq_pack / "config.json").read_text(encoding="utf-8"))["quantization_config"]
            validate_qwen4_v6_quantization_config(disk_qcfg)
            self.assertEqual(disk_qcfg["protocol"]["profile"], "quality")
            self.assertEqual(disk_qcfg["shared_expert_tier"], "bf16")
            self.assertEqual(sum(r[2] for r in disk_qcfg["expert_gu_tier_counts"]), 0)  # Zero 4-bit!
            self.assertEqual(ptq_rep["sealed_eval"]["tokens"], 5 * (seq_len - 4))

            # 6. Verify masked-eval equivalence + unmasked prompt-header isolation!
            sealed_recs = [json.loads(l) for l in sealed_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            sealed_ids = _torch.tensor([r["input_ids"] for r in sealed_recs], dtype=_torch.long)
            sealed_mask = _torch.tensor([r["score_mask"] for r in sealed_recs], dtype=_torch.bool)
            ev_stream = eval_hrnax_v6_pack_streaming_torch(
                ptq_pack,
                sealed_ids,
                ple_splits["sealed"],
                sealed_teacher,
                device="cpu",
                batch_size=5,
                logit_batch_size=5,
                score_mask=sealed_mask,
                return_causal_per_seq=True,
            )
            StudentCls = _make_qwen4_student_class()
            stu = StudentCls(ptq_pack, device="cpu")
            ev_stu = stu.evaluate_sealed(
                sealed_ids,
                ple_splits["sealed"],
                sealed_teacher,
                batch_size=5,
                logit_batch_size=5,
                score_mask=sealed_mask,
            )
            self.assertAlmostEqual(ev_stream["kl"], ev_stu["kl"], places=6)
            self.assertAlmostEqual(ev_stream["top1"], ev_stu["top1"], places=6)

            cb = evaluate_clean_blind_from_metrics(
                sealed_recs,
                seq_kls=ev_stream["seq_kls"],
                seq_top1_matches=ev_stream["seq_top1_matches"],
                seq_student_nlls=ev_stream["seq_student_nlls"],
                seq_teacher_nlls=sealed_teacher["teacher_nll"].tolist(),
                profile="quality",
            )
            self.assertAlmostEqual(cb["overall"]["kl"], ev_stream["kl"], places=5)
            self.assertAlmostEqual(cb["overall"]["top1"], ev_stream["top1"], places=5)

            # Corrupting unmasked header positions [0..2] (predicting tokens [1..3] where mask=False)
            # MUST change masked KL and Top-1 by exact 0.0!
            corrupt_teacher = {
                "top64_idx": sealed_teacher["top64_idx"].clone(),
                "top64_logp": sealed_teacher["top64_logp"].clone(),
                "argmax": sealed_teacher["argmax"].clone(),
            }
            arg_2d = corrupt_teacher["argmax"].view(5, seq_len)
            arg_2d[:, :3] = (arg_2d[:, :3] + 1) % cfg.vocab_size
            lp_3d = corrupt_teacher["top64_logp"].view(5, seq_len, -1)
            lp_3d[:, :3, :] = -10.0
            ev_corrupt = eval_hrnax_v6_pack_streaming_torch(
                ptq_pack,
                sealed_ids,
                ple_splits["sealed"],
                corrupt_teacher,
                device="cpu",
                batch_size=5,
                logit_batch_size=5,
                score_mask=sealed_mask,
            )
            self.assertEqual(ev_corrupt["kl"], ev_stream["kl"])
            self.assertEqual(ev_corrupt["top1"], ev_stream["top1"])
            del stu

            # 7. Run Step 3A + Gate G2 using val_64 firewall (never sealed during opt!).
            final_pack = root / "final_pack"
            g2_rep = run_qwen4_qad_gpu(
                in_pack_dir=ptq_pack,
                out_pack_dir=final_pack,
                calib_jsonl=calib_p,
                val_jsonl=val_p,
                sealed_jsonl=sealed_p,
                ple_cache_dir=ple_dir,
                calib_teacher_pt=tdir / "calib_teacher.pt",
                val_teacher_pt=tdir / "val_teacher.pt",
                sealed_teacher_pt=tdir / "sealed_teacher.pt",
                sku=cook_cfg["sku"],
                mode="step3a",
                ckpt_dir=root / "qad_ckpt",
                qad_steps=0,
                step3a_steps=2,
                eval_every=1,
                micro_batch_seqs=5,
                grad_accum_seqs=1,
                eval_batch_size=5,
                logit_batch_size=5,
                fqp_profile="quality",
                device="cpu",
            )
            self.assertTrue(g2_rep["gate_g2"]["bake_in_pass"])
            self.assertEqual(g2_rep["gate_g2"]["max_logit_delta"], 0.0)
            self.assertEqual(g2_rep["gate_g2"]["bake_in_kl_delta"], 0.0)
            self.assertIsNotNone(g2_rep["clean_blind"])
            self.assertEqual(g2_rep["clean_blind"]["overall"]["scored_tokens"], 5 * (seq_len - 4))

            # 8. Assemble strict-JSON protocol_receipt.json.
            receipt = build_protocol_receipt(
                model_name="tiny-qwen4",
                provenance=ProtocolProvenance(**cook_cfg["protocol_provenance"]),
                corpus_manifest={"disjoint_verified": True},
                gate_s1={"gate_s1_pass": True},
                gate_s2=rms_rep["gate_s2_trunk"],
                allocation={
                    "profile": "quality",
                    "base_codec": "t6",
                    "moe_gib": ptq_rep["total_moe_gib"],
                    "avg_moe_bpw": ptq_rep["avg_bpw"],
                    "high_fidelity_traffic_share": 1.0,
                },
                eval_report=g2_rep["clean_blind"],
                gate_g2=g2_rep["gate_g2"],
            )
            write_protocol_receipt(final_pack / "protocol_receipt.json", receipt)
            self.assertTrue((final_pack / "protocol_receipt.json").is_file())

    @unittest.skipUnless(_HAS_TORCH, "PyTorch required for streaming teacher scan test")
    def test_stage_teacher_scan_writes_teachers_hdiag_and_zipf_scan(self) -> None:
        from unittest.mock import patch

        from tools.fqp import FQP_DOMAINS
        from tools.fqp.cook_qwen4 import stage_teacher_scan, write_ple_splits_manifest
        from tools.hrnax.qwen4_pack import tensor_to_bf16_spec
        from tools.hrnax.qwen4_pack_ple import write_safetensors_file

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "bf16_src"
            src_dir.mkdir()
            cfg = _write_tiny_qwen4_bf16_src(src_dir)

            seq_len = 12
            cdir = root / "corpus"
            cdir.mkdir()
            rng = _np.random.default_rng(123)

            def _make_split(fname: str, count: int) -> Path:
                rows: List[Dict[str, Any]] = []
                for idx in range(count):
                    dom = FQP_DOMAINS[idx % len(FQP_DOMAINS)]
                    ids = rng.integers(3, cfg.vocab_size, size=(seq_len,)).tolist()
                    mask = [False] * 4 + [True] * (seq_len - 4)
                    rows.append(
                        {
                            "input_ids": ids,
                            "score_mask": mask,
                            "domain": dom,
                            "effort": "high",
                            "on_policy": False,
                            "raw_continuation": (dom == "prose"),
                            "scored_tokens": sum(1 for x in mask if x),
                            "sha256": f"{fname}_{idx}",
                        }
                    )
                p = cdir / fname
                p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                return p

            calib_p = _make_split("calib_5.jsonl", 5)
            val_p = _make_split("val_5.jsonl", 5)
            sealed_p = _make_split("sealed_5.jsonl", 5)

            work = root / "work"
            ple_dir = work / "ple_cache"
            ple_dir.mkdir(parents=True)
            total_seqs = 15
            ple_arr = rng.normal(0.0, 0.05, size=(total_seqs * seq_len, cfg.ple_embed_dim)).astype(_np.float32)
            write_safetensors_file(
                ple_dir / "ple_q8.safetensors",
                [
                    ("ple_embed", "BF16", [total_seqs * seq_len, cfg.ple_embed_dim], tensor_to_bf16_spec("ple_embed", ple_arr).data),
                    ("seq_lens", "I32", [total_seqs], _np.full((total_seqs,), seq_len, dtype="<i4").tobytes()),
                ],
            )
            write_ple_splits_manifest(
                ple_dir,
                seq_len=seq_len,
                split_paths=[("calib", calib_p), ("val", val_p), ("sealed", sealed_p)],
            )

            corpus_info = {
                "calib_jsonl": calib_p,
                "val_jsonl": val_p,
                "sealed_jsonl": sealed_p,
                "manifest": {"eos_token_hits": 0, "disjoint_verified": True},
            }
            with patch(
                "tools.fqp.cook_qwen4.evaluate_gate_s1_from_nlls",
                return_value={"gate_s1_pass": True, "failures": []},
            ):
                stage_teacher_scan(
                    corpus_info=corpus_info,
                    work=work,
                    source_dir=src_dir,
                    batch_size=5,
                    logit_batch_size=5,
                    device="cpu",
                )

            self.assertTrue((work / "stage_stage1_teacher.done").is_file())
            self.assertTrue((work / "teacher_cache" / "calib_1024_hdiag.pt").is_file())
            scan = json.loads((work / "reports" / "calib_1024_scan.json").read_text(encoding="utf-8"))
            self.assertIn("zipf_summary", scan)
            self.assertEqual(scan["n_calib_seqs"], 5)

    @unittest.skipUnless(_HAS_TORCH, "PyTorch required for PTQ/QAD kernel hardening tests")
    def test_flipped_cholesky_blocked_cd_and_batched_su_polish_exactness(self) -> None:
        from tools.hrnax.qwen4_ptq import (
            _prepare_gptq_matrix_hessian_torch,
            _solve_quadratic_su_polish_batch_torch,
            _solve_quadratic_su_polish_torch,
            gptq_quantize_batch_torch,
            gptq_quantize_matrix_torch,
        )

        _torch.manual_seed(20261212)
        b_sz, n, k = 3, 24, 256
        x = _torch.randn((b_sz, 64, k), dtype=_torch.float64)
        h_b = _torch.bmm(x.transpose(-2, -1), x) / 64.0
        w_b = _torch.randn((b_sz, n, k), dtype=_torch.float32) * 0.05

        # 1. Flipped single-Cholesky inverse factor matches double-Cholesky reference to FP64 epsilon.
        h_inv32, h32, _ = _prepare_gptq_matrix_hessian_torch(h_b[0], device=_torch.device("cpu"))
        h0 = 0.5 * (h_b[0] + h_b[0].T)
        h0.diagonal().add_(0.01 * _torch.diagonal(h0).mean())
        chol_ref = _torch.linalg.cholesky(h0)
        hi_ref = _torch.cholesky_inverse(chol_ref)
        hi_ref = 0.5 * (hi_ref + hi_ref.T)
        u_ref = _torch.linalg.cholesky(hi_ref, upper=True)
        u_ref32 = (u_ref / _torch.diagonal(u_ref).mean()).to(_torch.float32)
        self.assertLess(float((h_inv32 - u_ref32).abs().max().item()), 1e-5)

        # 2. Lazy-blocked CD matches unblocked reference CD and batch == per-matrix!
        q_b, s_b = gptq_quantize_batch_torch(w_b, h_b, "t6", block_size=64, cd_iters=1)
        for bi in range(b_sz):
            q_m, s_m = gptq_quantize_matrix_torch(w_b[bi], h_b[bi], "t6", block_size=64, cd_iters=1)
            self.assertTrue(_torch.equal(q_b[bi], q_m))
            self.assertTrue(_torch.equal(s_b[bi], s_m))

        # 3. Batched quadratic su polish matches scalar solver exactly.
        u_cur = _torch.ones((b_sz, k), dtype=_torch.float16)
        a_b = h_b + _torch.eye(k, dtype=_torch.float64).unsqueeze(0) * 0.1
        b_vec = _torch.randn((b_sz, k), dtype=_torch.float64)
        u_pol_b, acc_cnt = _solve_quadratic_su_polish_batch_torch(a_b, b_vec, u_cur)
        ref_acc = 0
        for bi in range(b_sz):
            u_p, eta, _ = _solve_quadratic_su_polish_torch(a_b[bi], b_vec[bi], u_cur[bi])
            if eta > 0.0:
                ref_acc += 1
            self.assertTrue(_torch.equal(u_pol_b[bi], u_p))
        self.assertEqual(acc_cnt, ref_acc)

    @unittest.skipUnless(_HAS_TORCH, "PyTorch required for blocked Direct-L1 LDLQ & GPU unpack tests")
    def test_blocked_dl1_ldlq_pack_unpack_roundtrip_and_speed_calib(self) -> None:
        from tools.hrnax.direct_l1_trellis import (
            quantize_dl1_stream_ldlq_batch_torch,
            unpack_dl1_stream_torch,
        )

        _torch.manual_seed(99)
        for tier in ("dl1_4.5b", "dl1_2.5b"):
            b_sz, n, k = 2, 8, 512
            x = _torch.randn((b_sz, 32, k), dtype=_torch.float64)
            h_b = _torch.bmm(x.transpose(-2, -1), x) / 32.0 + _torch.eye(k, dtype=_torch.float64) * 0.05
            w_b = _torch.randn((b_sz, n, k), dtype=_torch.float32) * 0.05
            q_out, s_f16, packed = quantize_dl1_stream_ldlq_batch_torch(
                w_b, h_b, tier, lookahead_steps=4, passes=2, cd_iters=1, use_cuda_kernel=False
            )
            q_unp = unpack_dl1_stream_torch(packed, tier, device="cpu")
            self.assertTrue(_torch.equal(q_out, q_unp), f"pack/unpack mismatch for {tier}")
            self.assertTrue(bool(_torch.all(_torch.isfinite(s_f16.float())).item()))


if __name__ == "__main__":
    unittest.main()
