"""Offline stdlib unit tests for `FQP v1.0.0` core (`spec`, `silicon_m5`, `gate_s2`, `allocator`, `eval_blind`, `receipt`)."""

from __future__ import annotations

import ast
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import List

from tools.fqp import FQP_CORPUS_SPEC, FQP_DOMAINS, FQP_VERSION
from tools.fqp.allocator import allocate_fqp_moe_tiers
from tools.fqp.cli import main as fqp_cli_main
from tools.fqp.corpus import OfflineTestTokenizer, TokenizerSpec, build_fqp_corpus_v1
from tools.fqp.eval_blind import evaluate_clean_blind_from_metrics, verify_gate_g2_bake_in
from tools.fqp.gate_s1_audit import GateS1Thresholds, evaluate_gate_s1_from_nlls
from tools.fqp.gate_s2_decomp import TrunkDecompInput, calibrate_tier_mse_from_rms, decide_gate_s2_trunk
from tools.fqp.ptq_runner import build_ptq_execution_plan
from tools.fqp.qad_runner import decide_qad_escalation
from tools.fqp.receipt import build_protocol_receipt, stamp_protocol_provenance, write_protocol_receipt
from tools.fqp.silicon_m5 import estimate_cloud_ptq_hours, validate_codec_for_profile
from tools.fqp.spec import ModelSpec, ProtocolProvenance, builtin_model_spec_path, load_model_spec, validate_model_spec
from tools.fqp.tests.test_corpus_v1 import _make_synthetic_pool


class TestFqpCore(unittest.TestCase):
    def test_builtin_model_specs_and_alignment_guards(self) -> None:
        q4 = load_model_spec(builtin_model_spec_path("qwen4"))
        ink = load_model_spec(builtin_model_spec_path("inkling2"))
        self.assertEqual(q4.topology, "hybrid")
        self.assertEqual(ink.topology, "looped")

        # Unaligned K (not divisible by 128) must fail.
        bad_k = ModelSpec(
            model_family="generic",
            model_spec_id="bad_k",
            topology="standard",
            tokenizer_family="generic",
            num_layers=4,
            hidden_size=2048,
            vocab_size=1024,
            num_experts=8,
            top_k=2,
            moe_inter=300,
            moe_k_dims=(2048, 300),
            dense_k_dims=(2048,),
            keep_bf16_modules=("routers", "norms"),
        )
        with self.assertRaises(ValueError):
            validate_model_spec(bad_k)

        # Unprotected K > 4096 dense dim must fail.
        bad_wide = ModelSpec(
            model_family="generic",
            model_spec_id="bad_wide",
            topology="standard",
            tokenizer_family="generic",
            num_layers=4,
            hidden_size=2048,
            vocab_size=1024,
            num_experts=8,
            top_k=2,
            moe_inter=512,
            moe_k_dims=(2048, 512),
            dense_k_dims=(8192,),
            keep_bf16_modules=("routers", "norms"),
        )
        with self.assertRaises(ValueError):
            validate_model_spec(bad_wide)

    def test_silicon_m5_banned_codecs_and_wall_time_scaling(self) -> None:
        for banned in ("t4", "dl1_3.5b", "block128_scales", "bf16_lm_head"):
            with self.assertRaises(ValueError):
                validate_codec_for_profile(banned, "speed")
        with self.assertRaises(ValueError):
            validate_codec_for_profile("dl1_3b", "speed")
        self.assertEqual(validate_codec_for_profile("dl1_4.5b", "speed").fresh_bits, 9)
        self.assertEqual(validate_codec_for_profile("dl1_3b_fast", "compact").bpw, 3.0)

        q4 = load_model_spec(builtin_model_spec_path("qwen4"))
        est_4b = estimate_cloud_ptq_hours(q4, dl1_layers=36, floor_layers=4, base_codec="dl1_4b_t12", gpu="h200")
        est_45b = estimate_cloud_ptq_hours(q4, dl1_layers=36, floor_layers=4, base_codec="dl1_4.5b", gpu="h200")
        self.assertEqual(est_4b["fresh_branch_scale"], 1.0)
        self.assertEqual(est_45b["fresh_branch_scale"], 2.0)
        self.assertGreater(est_45b["ptq_hours"], est_4b["ptq_hours"])

    def test_gate_s2_trunk_promotion_and_rms_calibration(self) -> None:
        # Reproduce Qwen4 S1 trunk cap (91.52% -> promotes non-MoE modules costing > 0.5 pp to BF16).
        decomp = TrunkDecompInput(
            bf16_trunk_top1=0.985,
            quantized_trunk_top1=0.9152,
            quantized_trunk_kl=0.0692,
            module_isolated_drops={
                "deltanet": (0.040, 0.036),
                "qsa": (0.018, 0.016),
                "shared_expert": (0.010, 0.008),
                "embed": (0.001, 0.0004),
            },
            zipf_head_isolated_top1=0.992,
            zipf_head_isolated_kl=0.0015,
            int8_embed_kl_delta=0.0004,
            external_table_kl_delta=0.0005,
        )
        lock = decide_gate_s2_trunk(decomp, "speed")
        self.assertTrue(lock["gate_s2_trunk_pass"])
        self.assertEqual(set(lock["promoted_bf16_modules"]), {"deltanet", "qsa", "shared_expert"})
        self.assertEqual(lock["head_tier"], "zipf_t8_t4")
        self.assertEqual(lock["head_tail_codec"], "dl1_4b_t12")

        # bf16_trunk_top1 < min_trunk_top1 must fail on all profiles.
        low_bf16 = TrunkDecompInput(
            bf16_trunk_top1=0.960,
            quantized_trunk_top1=0.910,
            quantized_trunk_kl=0.060,
            module_isolated_drops={"deltanet": (0.050, 0.050)},
        )
        self.assertFalse(decide_gate_s2_trunk(low_bf16, "speed")["gate_s2_trunk_pass"])
        self.assertFalse(decide_gate_s2_trunk(low_bf16, "quality")["gate_s2_trunk_pass"])

        # Empty module_isolated_drops with failing trunk must fail.
        empty_fail = TrunkDecompInput(
            bf16_trunk_top1=0.985,
            quantized_trunk_top1=0.920,
            quantized_trunk_kl=0.050,
            module_isolated_drops={},
        )
        self.assertFalse(decide_gate_s2_trunk(empty_fail, "speed")["gate_s2_trunk_pass"])

        # Iterative promotion when no single module exceeds 0.5 pp.
        iter_decomp = TrunkDecompInput(
            bf16_trunk_top1=0.985,
            quantized_trunk_top1=0.970,
            quantized_trunk_kl=0.018,
            module_isolated_drops={
                "m1": (0.004, 0.004),
                "m2": (0.004, 0.004),
                "m3": (0.001, 0.001),
            },
        )
        iter_lock = decide_gate_s2_trunk(iter_decomp, "speed")
        self.assertTrue(iter_lock["gate_s2_trunk_pass"])
        self.assertEqual(set(iter_lock["promoted_bf16_modules"]), {"m1", "m2"})

        with self.assertRaises(ValueError):
            decide_gate_s2_trunk(decomp, "turbo")

        mse = calibrate_tier_mse_from_rms({"t8": 0.011, "t6": 0.038, "dl1_4.5b": 0.070})
        self.assertLess(mse["t8"], mse["t6"])
        self.assertLess(mse["t6"], mse["dl1_4.5b"])
        with self.assertRaises(ValueError):
            calibrate_tier_mse_from_rms({"t8": 0.05, "t6": 0.03})

    def test_allocator_floors_bijection_and_budget_guard(self) -> None:
        toy = ModelSpec(
            model_family="generic",
            model_spec_id="toy@1",
            topology="standard",
            tokenizer_family="generic",
            num_layers=6,
            hidden_size=256,
            vocab_size=512,
            num_experts=8,
            top_k=2,
            moe_inter=256,
            moe_k_dims=(256,),
            dense_k_dims=(256,),
            keep_bf16_modules=("routers", "norms"),
            early_floor_layers=1,
            tail_floor_layers=1,
        )
        # Zipf-skewed traffic: experts 0..2 carry ~80% of tokens.
        traffic = [[0.40, 0.25, 0.15, 0.06, 0.05, 0.04, 0.03, 0.02] for _ in range(6)]
        sens = [[1.0] * 8 for _ in range(6)]
        mse = calibrate_tier_mse_from_rms({"t8": 0.01, "t6": 0.038, "dl1_4.5b": 0.070})
        w_per_e = 3 * 256 * 256
        # Budget enough for L0/L5 at T6 + ~55% of remaining experts upgraded.
        budget = int(6 * 8 * w_per_e * (5.6 / 8.0))
        alloc = allocate_fqp_moe_tiers(
            toy,
            profile="speed",
            base_codec="dl1_4.5b",
            traffic=traffic,
            sensitivities=sens,
            calibrated_mse=mse,
            moe_budget_bytes=budget,
        )
        self.assertLessEqual(alloc["moe_bytes"], budget)
        self.assertGreaterEqual(alloc["high_fidelity_traffic_share"], 0.75)
        # Early & tail layers must have 0 dl1_4.5b experts.
        self.assertEqual(alloc["expert_tier_counts"][0][2], 0)
        self.assertEqual(alloc["expert_tier_counts"][-1][2], 0)
        for p in alloc["expert_permutations"]:
            self.assertEqual(sorted(p), list(range(8)))

        # Too-small budget must fail loudly.
        with self.assertRaises(ValueError):
            allocate_fqp_moe_tiers(
                toy,
                profile="speed",
                base_codec="dl1_4.5b",
                traffic=traffic,
                sensitivities=sens,
                calibrated_mse=mse,
                moe_budget_bytes=1024,
            )

    def test_allocator_quality_t6_nonconvex_hull_and_t3_validation(self) -> None:
        toy = ModelSpec(
            model_family="generic",
            model_spec_id="toy_q@1",
            topology="standard",
            tokenizer_family="generic",
            num_layers=4,
            hidden_size=256,
            vocab_size=512,
            num_experts=8,
            top_k=2,
            moe_inter=256,
            moe_k_dims=(256,),
            dense_k_dims=(256,),
            keep_bf16_modules=("routers", "norms"),
            early_floor_layers=1,
            tail_floor_layers=1,
        )
        traffic = [[0.45, 0.25, 0.15, 0.05, 0.04, 0.03, 0.02, 0.01] for _ in range(4)]
        sens = [[1.0] * 8 for _ in range(4)]
        mse_q = calibrate_tier_mse_from_rms({"t8": 0.01, "t6": 0.038})
        w_per_e = 3 * 256 * 256
        budget_q = int(4 * 8 * w_per_e * (6.8 / 8.0))
        alloc_q = allocate_fqp_moe_tiers(
            toy,
            profile="quality",
            base_codec="t6",
            traffic=traffic,
            sensitivities=sens,
            calibrated_mse=mse_q,
            moe_budget_bytes=budget_q,
        )
        for counts, perm in zip(alloc_q["expert_tier_counts"], alloc_q["expert_permutations"]):
            self.assertEqual(len(counts), 3)
            self.assertEqual(counts[2], 0)
            self.assertEqual(sorted(perm), list(range(8)))

        # Non-convex calibrated MSE: t6->t8 has higher slope than dl1_4.5b->t6.
        mse_nc = {"t8": 0.0001, "t6": 0.0040, "dl1_4.5b": 0.0049}
        budget_s = int(4 * 8 * w_per_e * (5.8 / 8.0))
        alloc_nc = allocate_fqp_moe_tiers(
            toy,
            profile="speed",
            base_codec="dl1_4.5b",
            traffic=traffic,
            sensitivities=sens,
            calibrated_mse=mse_nc,
            moe_budget_bytes=budget_s,
        )
        self.assertLessEqual(alloc_nc["moe_bytes"], budget_s)
        self.assertGreater(alloc_nc["t8_traffic_share"], 0.0)

        # Missing t3_codec in calibrated_mse raises ValueError cleanly (no KeyError).
        with self.assertRaises(ValueError):
            allocate_fqp_moe_tiers(
                toy,
                profile="compact",
                base_codec="dl1_4b_t12",
                t3_codec="dl1_3b",
                traffic=traffic,
                sensitivities=sens,
                calibrated_mse={"t8": 0.0001, "t6": 0.0014, "dl1_4b_t12": 0.005},
                moe_budget_bytes=budget_s,
            )

    def test_eval_blind_and_qad_escalation_never_relax_95_floor(self) -> None:
        records = [
            {"input_ids": list(range(10, 42)), "score_mask": [False] * 8 + [True] * 24, "domain": d}
            for d in FQP_DOMAINS
        ]
        # Exact 95%+ Top-1 on masked positions, while unmasked [0..7] have garbage (ignored).
        t1_good = [[False] * 7 + [True] * 24 for _ in records]
        kls_good = [[9.9] * 7 + [0.01] * 24 for _ in records]
        nll_good = [[9.9] * 7 + [0.80] * 24 for _ in records]
        rep_pass = evaluate_clean_blind_from_metrics(
            records,
            seq_kls=kls_good,
            seq_top1_matches=t1_good,
            seq_student_nlls=nll_good,
            seq_teacher_nlls=nll_good,
            profile="speed",
        )
        self.assertTrue(rep_pass["eval_pass"], rep_pass["failures"])
        self.assertEqual(decide_qad_escalation(rep_pass, profile="speed", current_stage="step3a")["action"], "accept")

        # Drop prose domain to 90% -> must fail >= 93% domain floor and escalate!
        t1_bad = [list(r) for r in t1_good]
        t1_bad[4] = [False] * 7 + [True] * 21 + [False] * 3  # 21/24 = 87.5%
        rep_fail = evaluate_clean_blind_from_metrics(
            records,
            seq_kls=kls_good,
            seq_top1_matches=t1_bad,
            seq_student_nlls=nll_good,
            seq_teacher_nlls=nll_good,
            profile="speed",
        )
        self.assertFalse(rep_fail["eval_pass"])
        esc1 = decide_qad_escalation(rep_fail, profile="speed", current_stage="step3a")
        self.assertEqual(esc1["action"], "escalate_dl1_viterbi_sparse")
        esc2 = decide_qad_escalation(rep_fail, profile="speed", current_stage="dl1_viterbi_sparse_then_step3a")
        self.assertEqual(esc2["action"], "escalate_moe_budget")

        # Non-DL1 pack (has_dl1_tier=False) skips dl1_viterbi_sparse and escalates MoE budget directly.
        esc_no_dl1 = decide_qad_escalation(
            rep_fail, profile="quality", current_stage="step3a", has_dl1_tier=False
        )
        self.assertEqual(esc_no_dl1["action"], "escalate_moe_budget")

        # Empty lt5 bucket must fail (never silently skipped).
        nll_high = [[9.9] * 7 + [2.0] * 24 for _ in records]  # exp(2.0) > 5
        rep_no_lt5 = evaluate_clean_blind_from_metrics(
            records,
            seq_kls=kls_good,
            seq_top1_matches=t1_good,
            seq_student_nlls=nll_high,
            seq_teacher_nlls=nll_high,
            profile="speed",
        )
        self.assertFalse(rep_no_lt5["eval_pass"])
        self.assertTrue(any("lt5 bucket" in f for f in rep_no_lt5["failures"]))

        # NaN metric in eval or Gate G2 must fail and serialize cleanly with allow_nan=False.
        kls_nan = [[9.9] * 7 + [math.nan] + [0.01] * 23] + kls_good[1:]
        rep_nan = evaluate_clean_blind_from_metrics(
            records,
            seq_kls=kls_nan,
            seq_top1_matches=t1_good,
            seq_student_nlls=nll_good,
            seq_teacher_nlls=nll_good,
            profile="speed",
        )
        self.assertFalse(rep_nan["eval_pass"])
        self.assertTrue(any("non-finite" in f for f in rep_nan["failures"]))

        g2_nan = verify_gate_g2_bake_in(max_logit_delta=math.nan, bake_in_kl_delta=0.0, bit_flips=0)
        self.assertFalse(g2_nan["gate_g2_pass"])
        json.dumps(g2_nan, allow_nan=False)

    def test_synthetic_end_to_end_fqp_speed_dry_run_and_provenance_schema(self) -> None:
        tok = OfflineTestTokenizer(vocab_size=1024, eos_token_id=2)
        spec_tok = TokenizerSpec.for_family("generic")
        q4_spec = load_model_spec(builtin_model_spec_path("qwen4"))
        ink_spec = load_model_spec(builtin_model_spec_path("inkling2"))
        items = _make_synthetic_pool(per_domain=14, repeat_words=110)

        # Inkling2 has moe_k_dims=(2304, 1152) where 1152 % 256 != 0 -> Direct-L1 must raise ValueError.
        with self.assertRaises(ValueError):
            build_ptq_execution_plan(
                ink_spec,
                profile="speed",
                base_codec="dl1_4.5b",
                embed_tier="bf16",
                head_tier="zipf_t8_t4",
                head_tail_codec="dl1_4b_t12",
            )
        # Inkling2 quality/t6 looped plan succeeds with loop_refit=True.
        ink_plan = build_ptq_execution_plan(
            ink_spec,
            profile="quality",
            base_codec="t6",
            embed_tier="bf16",
            head_tier="t8",
        )
        self.assertTrue(any(s["stage"] == "looped_core" and s["loop_refit"] for s in ink_plan["stages"]))

        with tempfile.TemporaryDirectory() as tmp:
            man = build_fqp_corpus_v1(
                items,
                tok,
                tmp,
                model_name="qwen4-toy",
                spec=spec_tok,
                calib_seqs=10,
                val_seqs=5,
                sealed_seqs=10,
                sealed_g1_seqs=5,
                seq_len=128,
                raw_warmup_tokens=16,
                min_scored_tokens=16,
            )
            sealed_recs = [
                json.loads(line)
                for line in Path(man["sealed_path"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            nlls: List[List[float]] = [[0.7] * 127 for _ in sealed_recs]
            g_s1 = evaluate_gate_s1_from_nlls(
                sealed_recs, nlls, thresholds=GateS1Thresholds(min_scored_tokens_per_seq=16)
            )
            self.assertTrue(g_s1["gate_s1_pass"], g_s1["failures"])

            g_s2 = decide_gate_s2_trunk(
                TrunkDecompInput(
                    bf16_trunk_top1=0.985,
                    quantized_trunk_top1=0.980,
                    quantized_trunk_kl=0.010,
                    module_isolated_drops={"attn": (0.002, 0.001)},
                ),
                "speed",
            )
            ptq_plan = build_ptq_execution_plan(
                q4_spec,
                profile="speed",
                base_codec="dl1_4.5b",
                embed_tier=g_s2["embed_tier"],
                head_tier=g_s2["head_tier"],
                head_tail_codec=g_s2["head_tail_codec"],
            )
            self.assertTrue(any(s["stage"] == "sequential_trunk" for s in ptq_plan["stages"]))

            t1 = [[True] * 127 for _ in sealed_recs]
            kls = [[0.01] * 127 for _ in sealed_recs]
            ev = evaluate_clean_blind_from_metrics(
                sealed_recs,
                seq_kls=kls,
                seq_top1_matches=t1,
                seq_student_nlls=nlls,
                seq_teacher_nlls=nlls,
                profile="speed",
            )
            g2 = verify_gate_g2_bake_in(max_logit_delta=0.0, bake_in_kl_delta=0.0, bit_flips=0)
            prov = ProtocolProvenance(
                version=FQP_VERSION,
                profile="speed",
                corpus_spec=FQP_CORPUS_SPEC,
                model_spec=q4_spec.model_spec_id,
            )
            qcfg = stamp_protocol_provenance({"quant_method": "hrnax", "format_version": 6}, prov)
            self.assertEqual(
                set(qcfg["protocol"].keys()),
                {"name", "version", "profile", "corpus_spec", "model_spec"},
            )
            receipt = build_protocol_receipt(
                model_name="qwen4-toy",
                provenance=prov,
                corpus_manifest=man,
                gate_s1=g_s1,
                gate_s2=g_s2,
                allocation={"profile": "speed", "base_codec": "dl1_4.5b", "moe_gib": 20.5, "avg_moe_bpw": 5.1, "high_fidelity_traffic_share": 1.0},
                eval_report=ev,
                gate_g2=g2,
            )
            self.assertTrue(receipt["overall_pass"])
            # Receipt must fail overall_pass if disjoint_verified, external_table_ok, or m5_pass is False.
            self.assertFalse(
                build_protocol_receipt(
                    model_name="qwen4-toy",
                    provenance=prov,
                    corpus_manifest={**man, "disjoint_verified": False},
                    gate_s1=g_s1,
                    gate_s2=g_s2,
                    allocation={},
                    eval_report=ev,
                    gate_g2=g2,
                )["overall_pass"]
            )
            self.assertFalse(
                build_protocol_receipt(
                    model_name="qwen4-toy",
                    provenance=prov,
                    corpus_manifest=man,
                    gate_s1=g_s1,
                    gate_s2={**g_s2, "external_table_ok": False},
                    allocation={},
                    eval_report=ev,
                    gate_g2=g2,
                )["overall_pass"]
            )
            self.assertFalse(
                build_protocol_receipt(
                    model_name="qwen4-toy",
                    provenance=prov,
                    corpus_manifest=man,
                    gate_s1=g_s1,
                    gate_s2=g_s2,
                    allocation={},
                    eval_report=ev,
                    gate_g2=g2,
                    m5_acceptance={"m5_pass": False},
                )["overall_pass"]
            )
            out_r = Path(tmp) / "protocol_receipt.json"
            write_protocol_receipt(out_r, receipt)
            self.assertTrue(out_r.is_file())

    def test_dispatcher_ast_entrypoints_and_cli_audit(self) -> None:
        hrnax_dir = Path(__file__).resolve().parents[2] / "hrnax"
        ptq_src = (hrnax_dir / "inkling2_v3_ptq.py").read_text(encoding="utf-8")
        s3a_src = (hrnax_dir / "inkling2_v3_step3a.py").read_text(encoding="utf-8")
        ptq_defs = {n.name for n in ast.parse(ptq_src).body if isinstance(n, ast.FunctionDef)}
        s3a_defs = {n.name for n in ast.parse(s3a_src).body if isinstance(n, ast.FunctionDef)}
        self.assertIn("quantize_inkling2_v3_ptq", ptq_defs)
        self.assertIn("run_inkling2_step3a_polish", s3a_defs)

        self.assertEqual(fqp_cli_main(["audit", "--model-spec", "qwen4", "--profile", "speed"]), 0)
        self.assertEqual(fqp_cli_main(["audit", "--model-spec", "qwen4", "--profile", "quality"]), 0)
        self.assertEqual(fqp_cli_main(["audit", "--model-spec", "inkling2", "--profile", "quality"]), 0)
        with self.assertRaises(ValueError):
            fqp_cli_main(["audit", "--model-spec", "inkling2", "--profile", "speed", "--base-codec", "dl1_4.5b"])


if __name__ == "__main__":
    unittest.main()
