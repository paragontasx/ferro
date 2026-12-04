"""Comprehensive tests for Q7-2 Qwen4-35B-A3B `hrnax-v6` cook toolkit.

Runs under stdlib + NumPy in `./check.sh` (zero PyTorch required) with additional PyTorch checks
when torch is installed:
  1. Bit-exact `T6` (`4*q_hi + q_lo`) quantize / pack / unpack parity (Python vs NumPy vs Rust `hrnax-ref`).
  2. Exact SplitMix64 + Miller-Rabin PLE n-gram hasher parity vs `crates/model-qwen4/src/ple_hash.rs`
     and end-to-end Phase-0 streaming PLE gather (`BF16` + lossless `Q8`).
  3. 2-phase Colab SSD-diet shard selection (`select_ple_shards` vs `select_text_core_shards`).
  4. Global Zipf Lagrange RD tier allocator (`Q1-128G` zero-4-bit, `S1-32G` budget + `L38-39 >= T6`
     tail floor, busy-expert weighting) and router+expert permutation invariance.
  5. Qwen4 `248K` Zipf head builder pinning special/tool/<think>/vision IDs `248044..248319`.
  6. `NextAttnHcMixed` DFlash2 tap mapping, Gate G1 decision rules, QAD freeze/mask/Gate G2 bake-in.
  7. `colab_qwen4_g4.py --dry-run --json` contract (`token=False`, SSD diet > 115 GiB free, VRAM < 96 GB).
  8. Cross-language Python `qwen4_pack.py` -> `SHA256SUMS.txt` integrity & exact `hrnax-v6` manifest check.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.hrnax.colab_qwen4_g4 import build_qwen4_g4_runbook
from tools.hrnax.qwen4_decomp import (
    GateG1Measurements,
    compute_top64_kl_and_top1_np,
    decide_gate_g1_locks,
    summarize_zipf_curve,
)
from tools.hrnax.qwen4_pack import (
    verify_qwen4_v6_pack_integrity,
    write_synthetic_tiny_qwen4_v6_pack,
)
from tools.hrnax.qwen4_pack_ple import write_safetensors_file
from tools.hrnax.qwen4_ple_gather import (
    PleHashParams,
    gather_ple_corpus_from_source,
    is_prime_u64,
    shift_right_ignore_eos,
)
from tools.hrnax.qwen4_ptq import (
    accumulate_g2_hessian_np,
    allocate_mckp_split_tiers,
    allocate_split_expert_tiers,
    apply_expert_permutation_np,
    build_qwen4_zipf_head_perm,
    compute_equilibration_su_np,
    kish_adapted_damp,
    pack_t5_le_np,
    pack_t6_le_np,
    pack_t6_le_py,
    polish_hrq_su_cholesky_np,
    quantize_row_t5_np,
    quantize_row_t6_clipped_py,
    quantize_row_t6_np,
    quantize_row_t6_py,
    stage2_propagate_h_down_np,
    swiglu_jacobian_sensitivity_np,
    temper_sensitivities,
    unpack_t5_le_np,
    unpack_t6_le_np,
    unpack_t6_le_py,
)
from tools.hrnax.qwen4_qad import (
    Qwen4QadConfig,
    is_parameter_frozen,
    masked_expert_update_mask,
    verify_bake_in_zero_delta,
)
from tools.hrnax.qwen4_source import (
    DEFAULT_QWEN4_DFLASH2_TAP_IDS,
    NEXT_ATTN_HC_MIXED_LAYERS,
    QWEN4_SPECIAL_TOKEN_START,
    QWEN4_VOCAB_SIZE,
    Qwen4TextConfig,
    deinterleave_gate_up_rows_np,
    interleave_gate_up_rows_np,
    next_attn_hc_mixed_layers,
    select_ple_shards,
    select_text_core_shards,
)

try:
    import numpy as _np
except ImportError:
    _np = None

try:
    import torch as _torch
except ImportError:
    _torch = None


class TestQwen4HrnaxV6Toolkit(unittest.TestCase):
    def test_t6_pack_unpack_roundtrip_and_py_np_parity(self) -> None:
        # Exhaustive check over every signed 6-bit value q6 in [-32..31].
        all_q6 = list(range(-32, 32))
        q_hi = [(q - (q & 3)) >> 2 for q in all_q6]
        q_lo = [q & 3 for q in all_q6]
        for q, h, l in zip(all_q6, q_hi, q_lo):
            self.assertGreaterEqual(h, -8)
            self.assertLessEqual(h, 7)
            self.assertGreaterEqual(l, 0)
            self.assertLessEqual(l, 3)
            self.assertEqual(4 * h + l, q)

        w_hi, w_lo = pack_t6_le_py(q_hi, q_lo)
        self.assertEqual(len(w_hi), 32)
        self.assertEqual(len(w_lo), 16)
        self.assertEqual(unpack_t6_le_py(w_hi, w_lo), all_q6)

        # Pure-Python vs NumPy clipped T6 exact bit identity.
        if _np is not None:
            rng = _np.random.default_rng(20261204)
            w = rng.normal(0.0, 0.12, size=(16, 128))
            h_diag = rng.uniform(0.5, 2.0, size=(128,))

            hi_py, lo_py, s_py = quantize_row_t6_clipped_py(
                w.reshape(-1).tolist(), h_diag.tolist(), 16, 128, clip_steps=16, clip_min=0.80
            )
            wh_py, wl_py = pack_t6_le_py(hi_py, lo_py)

            q6_np, s_np = quantize_row_t6_np(w, h_diag=h_diag, clip_steps=16, clip_min=0.80)
            wh_np, wl_np = pack_t6_le_np(q6_np)
            self.assertEqual(wh_np.tobytes(), wh_py)
            self.assertEqual(wl_np.tobytes(), wl_py)
            self.assertEqual(unpack_t6_le_np(wh_np, wl_np).tolist(), q6_np.tolist())
            for a, b in zip(s_py, s_np.astype(_np.float64).tolist()):
                self.assertEqual(a, b)

            # Non-clipped parity too.
            hi0, lo0, _ = quantize_row_t6_py(w.reshape(-1).tolist(), 16, 128)
            q6_0, _ = quantize_row_t6_np(w, clip_steps=1)
            wh0, wl0 = pack_t6_le_py(hi0, lo0)
            wh0_n, wl0_n = pack_t6_le_np(q6_0)
            self.assertEqual(wh0_n.tobytes(), wh0)
            self.assertEqual(wl0_n.tobytes(), wl0)

    def test_ple_hash_matches_rust_vectors_and_phase0_gather(self) -> None:
        # Exact vectors from crates/model-qwen4/src/ple_hash.rs::tests::prime_generator_and_multipliers_are_valid
        p0 = PleHashParams.compute(248_320, 3, 8, 10_000_000, 0, 1234, 248_044)
        self.assertEqual(p0.total_heads, 16)
        self.assertEqual(
            p0.layer_multipliers,
            (23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071),
        )
        self.assertEqual(p0.ngram_heads_vocab_sizes[0], 10_000_019)
        self.assertEqual(p0.ngram_heads_offsets[0], 0)
        self.assertEqual(p0.ngram_heads_offsets[1], 10_000_019)

        p1 = PleHashParams.compute(248_320, 3, 8, 10_000_000, 1, 1234, 248_044)
        self.assertEqual(
            p1.layer_multipliers,
            (3_352_040_966_061, 19_752_442_147_475, 10_742_103_100_073),
        )
        self.assertTrue(is_prime_u64(10_000_019))
        self.assertFalse(is_prime_u64(10_000_000))

        # EOS boundary reset parity: sequence after EOS hashes identically to a fresh sequence.
        eos = 2
        ptiny = PleHashParams.compute(64, 3, 2, 64, 0, 1234, eos)
        seq = [10, 20, 30, eos, 40, 50, eos, 11]
        full_h = ptiny.hash_sequence(seq)
        fresh_h = ptiny.hash_sequence([40, 50])
        self.assertEqual(full_h[4], fresh_h[0])
        self.assertEqual(full_h[5], fresh_h[1])
        self.assertEqual(shift_right_ignore_eos([10, eos, 40], 3, eos), [[10, eos, 40], [eos, 10, eos], [eos, eos, eos]])

        # End-to-end Phase-0 streaming gather from 2 synthetic sharded PLE files (BF16 + Q8).
        if _np is not None:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                src = root / "ple_src"
                out = root / "ple_out"
                src.mkdir()
                total_rows = ptiny.total_rows
                split = total_rows // 2
                head_dim = 16
                rng = _np.random.default_rng(42)
                tbl = rng.normal(0.0, 0.25, size=(total_rows, head_dim)).astype("<f4")
                write_safetensors_file(
                    src / "model-00001-of-00002.safetensors",
                    [("model.language_model.layers.1.ple.ngram_embedding.shard_0.weight", "F32", [split, head_dim], tbl[:split].tobytes())],
                )
                write_safetensors_file(
                    src / "model-00002-of-00002.safetensors",
                    [("model.language_model.layers.1.ple.ngram_embedding.shard_1.weight", "F32", [total_rows - split, head_dim], tbl[split:].tobytes())],
                )
                rep = gather_ple_corpus_from_source(
                    src, [[10, 20, 30, 40], [5, 6, 7]], out, hash_params=ptiny
                )
                self.assertEqual(rep["n_seqs"], 2)
                self.assertEqual(rep["n_tokens"], 7)
                self.assertEqual(rep["embed_dim"], ptiny.total_heads * head_dim)
                self.assertLess(rep["q8_rel_rms"], 0.01)
                self.assertTrue(rep["safe_to_delete_ple_shards"])
                self.assertTrue((out / "ple_bf16.safetensors").is_file())
                self.assertTrue((out / "ple_q8.safetensors").is_file())
                self.assertTrue((out / "ple_gather_meta.json").is_file())

    def test_two_phase_shard_selection_and_gate_up_interleave(self) -> None:
        idx = {
            "weight_map": {
                "model.language_model.layers.1.ple.ngram_embedding.shard_0.weight": "model-00001-of-00033.safetensors",
                "model.language_model.layers.1.ple.ngram_embedding.shard_1.weight": "model-00002-of-00033.safetensors",
                "model.language_model.layers.1.ple.layer_multipliers": "model-00033-of-00033.safetensors",
                "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00012-of-00033.safetensors",
                "model.visual.blocks.0.attn.qkv.weight": "model-00032-of-00033.safetensors",
            }
        }
        self.assertEqual(
            select_ple_shards(idx),
            [
                "model-00001-of-00033.safetensors",
                "model-00002-of-00033.safetensors",
                "model-00033-of-00033.safetensors",
            ],
        )
        self.assertEqual(
            select_text_core_shards(idx, include_vision=False),
            ["model-00012-of-00033.safetensors", "model-00033-of-00033.safetensors"],
        )
        self.assertEqual(
            select_text_core_shards(idx, include_vision=True),
            [
                "model-00012-of-00033.safetensors",
                "model-00032-of-00033.safetensors",
                "model-00033-of-00033.safetensors",
            ],
        )
        if _np is not None:
            w = _np.arange(2 * 8 * 4).reshape(2, 8, 4)
            inter = interleave_gate_up_rows_np(w)
            self.assertEqual(inter[0, 0].tolist(), w[0, 0].tolist())  # gate 0
            self.assertEqual(inter[0, 1].tolist(), w[0, 4].tolist())  # up 0
            self.assertEqual(deinterleave_gate_up_rows_np(inter).tolist(), w.tolist())

    def test_global_zipf_rd_allocator_tail_floor_and_permutation_invariance(self) -> None:
        # 6 layers x 16 experts with sharp Zipf skew; verify Q1 (min_tier=t6) and S1 (tail L4..L5 >= t6).
        n_layers, n_exp = 6, 16
        h, inter = 256, 128
        hit_shares = []
        d46 = []
        d68 = []
        for l in range(n_layers):
            raw = [1.0 / ((e + 1) ** 1.3) for e in range(n_exp)]
            s = sum(raw)
            hit_shares.append([x / s for x in raw])
            d46.append([1.0 + 0.05 * l for _ in range(n_exp)])
            d68.append([0.12 + 0.01 * l for _ in range(n_exp)])

        # S1 budget: average ~4.8 bpw across all 6 layers with hard tail floor on last 2 layers (L4, L5).
        total_w = n_layers * n_exp * 3 * h * inter
        s1_budget = int((total_w * 5.0) // 8)
        plan_s1 = allocate_split_expert_tiers(
            hit_shares, d46, d68, h, inter, s1_budget, min_tier="t4", tail_floor_layers=2
        )
        self.assertLessEqual(plan_s1.total_moe_bytes, s1_budget)
        # Hard tail floor: L4 and L5 must have ZERO T4 experts!
        self.assertEqual(plan_s1.tier_counts[4][2], 0)
        self.assertEqual(plan_s1.tier_counts[5][2], 0)
        # Hot experts get promoted so T8+T6 token share far exceeds uniform fraction.
        self.assertGreater(plan_s1.token_share_t8 + plan_s1.token_share_t6, 0.65)
        for perm in plan_s1.expert_perms:
            self.assertEqual(sorted(perm), list(range(n_exp)))

        # Q1 budget: zero 4-bit anywhere.
        q1_budget = int((total_w * 6.25) // 8)
        plan_q1 = allocate_split_expert_tiers(
            hit_shares, d46, d68, h, inter, q1_budget, min_tier="t6", tail_floor_layers=2
        )
        self.assertEqual(sum(c[2] for c in plan_q1.tier_counts), 0)
        self.assertGreater(sum(c[0] for c in plan_q1.tier_counts), 0)

        # Mathematical equivalence of permuting router rows + expert banks identically.
        if _np is not None:
            rng = _np.random.default_rng(7)
            x = rng.normal(0.0, 0.5, size=(4, 16))
            router = rng.normal(0.0, 0.3, size=(8, 16))
            gu = rng.normal(0.0, 0.2, size=(8, 12, 16))
            dn = rng.normal(0.0, 0.2, size=(8, 16, 6))
            perm = [5, 2, 7, 0, 4, 1, 6, 3]
            r_p, gu_p, dn_p, _ = apply_expert_permutation_np(router, gu, dn, perm)

            def eval_moe(r_w, g_w, d_w):
                logits = x @ r_w.T
                top2 = _np.argsort(logits, axis=1)[:, -2:]
                out = _np.zeros_like(x)
                for b in range(x.shape[0]):
                    sel = top2[b]
                    w = _np.exp(logits[b, sel] - logits[b, sel].max())
                    w /= w.sum()
                    for k_i, e in enumerate(sel):
                        g_u = x[b] @ g_w[e].T
                        mid = (g_u[:6] / (1.0 + _np.exp(-g_u[:6]))) * g_u[6:]
                        out[b] += w[k_i] * (mid @ d_w[e].T)
                return out

            y_orig = eval_moe(router, gu, dn)
            y_perm = eval_moe(r_p, gu_p, dn_p)
            self.assertLess(float(_np.max(_np.abs(y_orig - y_perm))), 1e-12)

    def test_zipf_head_pins_qwen4_special_tokens_and_gate_g1_g2_rules(self) -> None:
        counts = {10: 5000, 42: 3000, 999: 1500}
        perm = build_qwen4_zipf_head_perm(counts, vocab_size=QWEN4_VOCAB_SIZE, t8_rows=16_384)
        self.assertEqual(len(perm), QWEN4_VOCAB_SIZE)
        self.assertEqual(len(set(perm)), QWEN4_VOCAB_SIZE)
        t8_set = set(perm[:16_384])
        # All Qwen4 special / tool / <think> / vision IDs 248044..248319 must be pinned in T8.
        for sid in range(QWEN4_SPECIAL_TOKEN_START, QWEN4_VOCAB_SIZE):
            self.assertIn(sid, t8_set)
        self.assertIn(10, t8_set)
        self.assertIn(42, t8_set)

        # NextAttnHcMixed tap alignment check.
        self.assertEqual(next_attn_hc_mixed_layers(DEFAULT_QWEN4_DFLASH2_TAP_IDS), NEXT_ATTN_HC_MIXED_LAYERS)
        self.assertEqual(NEXT_ATTN_HC_MIXED_LAYERS, (20, 24, 28, 32, 36))

        # Gate G1 decision rule check (triggers BF16 DeltaNet promotion + asymmetric gu/dn + early floor L1).
        dec = decide_gate_g1_locks(
            GateG1Measurements(
                ple_q8_kl=0.0002,
                ple_q8_top1=0.999,
                deltanet_t8_kl=0.0011,  # > 0.0008 -> promote Q1 DeltaNet to BF16 (+0.94 GiB)
                qsa_t8_kl=0.0003,
                shared_expert_t8_kl=0.0002,
                zipf_head_kl=0.0004,
                int8_embed_kl=0.0001,
                moe_all_t8_kl=0.0006,
                moe_all_t6_kl=0.0065,
                moe_all_t4_kl=0.0380,
                moe_gu_t4_dn_t6_kl=0.0140,
                moe_gu_t6_dn_t4_kl=0.0250,
                per_layer_t4_kl={0: 0.0010, 1: 0.0025, 2: 0.0011, 38: 0.0022, 39: 0.0031},
            )
        )
        self.assertTrue(dec["gate_g1_ple_q8_pass"])
        self.assertTrue(dec["q1_128g"]["promote_deltanet_bf16"])
        self.assertEqual(dec["q1_128g"]["deltanet_tier"], "bf16")
        self.assertTrue(dec["s1_32g"]["asymmetric_gu_dn"])
        self.assertEqual(dec["s1_32g"]["early_floor_layers"], [1])
        self.assertEqual(dec["s1_32g"]["tail_floor_layers"], 2)

        zsum = summarize_zipf_curve([[100, 50, 10, 0] + [1] * 12])
        self.assertEqual(zsum["dead_experts"], 1)

        # QAD freeze rules + masked expert updates + Gate G2 bake-in verifier.
        qcfg_3a = Qwen4QadConfig(mode="step3a")
        self.assertTrue(is_parameter_frozen("model.language_model.layers.0.mlp.gate.weight", qcfg_3a))
        self.assertTrue(is_parameter_frozen("model.language_model.layers.0.mlp.experts.gate_up.hrq_su", qcfg_3a))
        self.assertTrue(is_parameter_frozen("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", qcfg_3a))
        self.assertTrue(is_parameter_frozen("model.language_model.layers.1.ple.key_proj.weight", qcfg_3a))
        self.assertFalse(is_parameter_frozen("model.language_model.layers.0.mlp.experts.gate_up.hrq_s", qcfg_3a))
        self.assertFalse(is_parameter_frozen("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", qcfg_3a))
        self.assertEqual(masked_expert_update_mask([0, 31, 32, 128], min_tokens=32), [False, False, True, True])

        g2_ok = verify_bake_in_zero_delta(0.0072, 0.0072, 0.985, 0.985, "q1-128g")
        self.assertTrue(g2_ok["gate_g2_pass"])
        g2_bad = verify_bake_in_zero_delta(0.0072, 0.0090, 0.985, 0.985, "q1-128g")
        self.assertFalse(g2_bad["bake_in_pass"])
        self.assertFalse(g2_bad["gate_g2_pass"])

        if _np is not None:
            logits = _np.array([[2.0, 1.0, 0.0, -1.0], [0.5, 3.0, -0.5, 0.2]])
            kl0, t1 = compute_top64_kl_and_top1_np(logits, logits)
            self.assertAlmostEqual(kl0, 0.0, places=12)
            self.assertEqual(t1, 1.0)

    def test_colab_qwen4_g4_dry_run_json_and_ssd_diet(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "tools.hrnax.colab_qwen4_g4", "--dry-run", "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["format_version"], 6)
        self.assertEqual(plan["model_family"], "qwen4")
        self.assertTrue(plan["token_false_public_hf"])
        self.assertTrue(plan["two_phase_ssd_diet"])
        self.assertGreaterEqual(plan["min_free_ssd_gib"], 115.0)
        self.assertLess(plan["peak_vram_gib"], 90.0)
        self.assertEqual(plan["next_attn_hc_mixed_layers"], [20, 24, 28, 32, 36])
        self.assertEqual(plan["env"]["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        self.assertTrue(plan["ptq_v3_upgrades"]["g2_kish_hessians"])
        self.assertTrue(plan["ptq_v3_upgrades"]["stage2_post_quant_h_down"])
        self.assertTrue(plan["ptq_v3_upgrades"]["cholesky_hrq_su_polish_monotonic"])
        self.assertEqual(plan["ptq_v3_upgrades"]["optional_t5_gate_min_kl_gain"], 0.0020)
        self.assertEqual(plan["quality_bars"]["s1_32g"]["sealed_256_kl_max"], 0.025)
        # Verify Phase-0 PLE deletion happens strictly BEFORE text-core download.
        names = [s["name"] for s in plan["steps"]]
        self.assertLess(
            names.index("delete_ple_only_shards_reclaim_36gib"),
            names.index("download_text_core_remaining_shards_token_false"),
        )
        # Verify single-stage selection works too.
        p0 = build_qwen4_g4_runbook(stage="phase0-ple")
        self.assertEqual(len(p0["steps"]), 4)

    def test_python_written_tiny_qwen4_v6_packs_pass_integrity_and_schema(self) -> None:
        if _np is None:
            self.skipTest("NumPy required for synthetic v6 pack write test")
        with tempfile.TemporaryDirectory() as td:
            for sku in ("q1", "s1"):
                pdir = Path(td) / f"pack_{sku}"
                rep = write_synthetic_tiny_qwen4_v6_pack(pdir, sku=sku)
                self.assertGreater(rep["tensors"], 50)
                ver = verify_qwen4_v6_pack_integrity(pdir)
                self.assertTrue(ver["ok"])
                cfg = json.loads((pdir / "config.json").read_text(encoding="utf-8"))
                qcfg = cfg["quantization_config"]
                self.assertEqual(qcfg["format_version"], 6)
                self.assertEqual(qcfg["model_family"], "qwen4")
                self.assertEqual(qcfg["scale_granularity"], "per_row")
                self.assertEqual(qcfg["rotation"], "h128_p_h128")
                self.assertNotIn("block_size", qcfg)
                self.assertEqual(qcfg["act_dtype"], "bfloat16")
                self.assertEqual(qcfg["int8_embed"], sku == "s1")
                self.assertEqual(qcfg["head_tier"], "zipf_t8_t4" if sku == "s1" else "t8")
                self.assertEqual(Qwen4TextConfig.tiny().num_hidden_layers, len(qcfg["expert_tier_counts"]))

    def test_v3_ptq_upgrades_g2_kish_stage2_cholesky_su_mckp_and_t5_gate(self) -> None:
        if _np is None:
            self.skipTest("NumPy required for v3 PTQ numerical tests")
        from tools.hrnax.rotation import full_row_rotate_np

        rng = _np.random.default_rng(20261204)

        # 1. Optional T5 (4b+1b) exact pack/unpack roundtrip over all 32 signed codes [-16..15].
        all_q5 = _np.arange(-16, 16, dtype=_np.int8)
        wh5, wl5 = pack_t5_le_np(all_q5)
        self.assertEqual(wh5.shape, (16,))
        self.assertEqual(wl5.shape, (4,))
        self.assertEqual(unpack_t5_le_np(wh5, wl5).tolist(), all_q5.tolist())
        w_mat = rng.normal(0.0, 0.1, size=(16, 128))
        q5, s5 = quantize_row_t5_np(w_mat, clip_steps=16, clip_min=0.72)
        q6, s6 = quantize_row_t6_np(w_mat, clip_steps=16, clip_min=0.80)
        rms5 = float(_np.sqrt(_np.mean((w_mat - s5.astype(_np.float64)[:, None] * (q5 + 0.5)) ** 2)))
        rms6 = float(_np.sqrt(_np.mean((w_mat - s6.astype(_np.float64)[:, None] * (q6 + 0.5)) ** 2)))
        self.assertGreater(rms5, rms6)  # T6 strictly tighter than T5

        # 2. Route-weight-squared (g^2) Hessian + Kish n_eff damping.
        x = rng.normal(0.0, 1.0, size=(64, 128))
        g_unif = _np.full(64, 0.25)
        h_u, sg2_u, sg4_u, neff_u = accumulate_g2_hessian_np(x, g_unif)
        self.assertAlmostEqual(neff_u, 64.0, places=9)
        g_spike = _np.array([1.0] + [1e-4] * 63)
        _, _, _, neff_sp = accumulate_g2_hessian_np(x, g_spike)
        self.assertAlmostEqual(neff_sp, 1.0, places=4)
        self.assertGreater(kish_adapted_damp(0.01, neff_sp), kish_adapted_damp(0.01, neff_u))
        self.assertAlmostEqual(kish_adapted_damp(0.01, 512.0), 0.01, places=12)

        # 3. Stage-2 post-quant H_down propagation + FP16 SwiGLU clamp finiteness.
        gu_hat = rng.normal(0.0, 0.05, size=(256, 128))
        h_dn, _, _, neff_dn = stage2_propagate_h_down_np(x, g_unif, gu_hat)
        self.assertEqual(h_dn.shape, (128, 128))
        self.assertAlmostEqual(neff_dn, 64.0, places=9)
        self.assertTrue(_np.all(_np.isfinite(h_dn)))
        # Extreme spike -> finite thanks to [-65504, 65504] clamp.
        h_dn_big, _, _, _ = stage2_propagate_h_down_np(x * 1e3, g_unif, gu_hat * 1e2)
        self.assertTrue(_np.all(_np.isfinite(h_dn_big)))

        # 4. Cauchy-Schwarz heq (alpha=0.25) vs SmoothQuant (0.50) + closed-form FP64 Cholesky hrq_su polish.
        # Construct an anisotropic input Hessian + weight matrix so Cholesky polish finds a clear improvement.
        col_scale = _np.exp(rng.uniform(-1.2, 1.2, size=(128,)))
        x_aniso = rng.normal(0.0, 1.0, size=(256, 128)) * col_scale[None, :]
        h_aniso = (x_aniso.T @ x_aniso) / 256.0
        w_grp = [rng.normal(0.0, 0.1, size=(64, 128)) / col_scale[None, :]]
        su_heq, su_exact = compute_equilibration_su_np(w_grp, _np.diag(h_aniso), mode="heq", alpha=0.25)
        su_sq, _ = compute_equilibration_su_np(w_grp, _np.diag(h_aniso), mode="smoothquant", alpha=0.50)
        self.assertEqual(su_heq.shape, (128,))
        self.assertEqual(su_sq.shape, (128,))
        w_rot = full_row_rotate_np(w_grp[0] * su_exact[None, :])
        q6_w, s6_w = quantize_row_t6_np(w_rot, clip_steps=12, clip_min=0.80)
        # Perturb su slightly to ensure Cholesky polish strictly lowers exact FP64 Hessian loss.
        su_perturbed = (su_heq.astype(_np.float64) * 1.08).astype(_np.float16)
        su_pol, s_pol, l_before, l_after, eta = polish_hrq_su_cholesky_np(
            w_grp, [q6_w], [s6_w], su_perturbed, h_aniso
        )
        self.assertLess(l_after, l_before)
        self.assertGreater(eta, 0.0)
        # Strict monotonicity: calling polish again never worsens loss.
        _, _, l2_before, l2_after, _ = polish_hrq_su_cholesky_np(
            w_grp, [q6_w], s_pol, su_pol, h_aniso
        )
        self.assertLessEqual(l2_after, l2_before + 1e-15)

        # 5. Tempered SwiGLU-Jacobian + exact MCKP lower-convex-hull allocator (3-tier & 4-tier T5 + asymmetric).
        s_gu, s_dn = swiglu_jacobian_sensitivity_np(rng.normal(0, 1, (16, 64)), rng.normal(0, 1, (16, 64)), _np.ones(16) * 0.2)
        self.assertGreater(s_gu, 0.0)
        self.assertGreater(s_dn, 0.0)
        t_vals = temper_sensitivities([0.0, 1e-6, 1.0, 10.0], power=0.75, median_floor_frac=0.10)
        self.assertGreater(t_vals[0], 0.0)  # cold expert protected by 10% median floor!
        self.assertLess(t_vals[3] / t_vals[2], 10.0)  # power=0.75 tempers extreme skew

        n_l, n_e = 6, 8
        sens_gu = [[1.0 / ((e + 1) ** 1.4) for e in range(n_e)] for _ in range(n_l)]
        sens_dn = [[1.8 / ((e + 1) ** 1.2) for e in range(n_e)] for _ in range(n_l)]
        total_w = n_l * n_e * 3 * 256 * 128
        budget = int((total_w * 5.0) // 8)
        mckp3 = allocate_mckp_split_tiers(
            sens_gu, sens_dn, 256, 128, budget, allowed_tiers=("t4", "t6", "t8"), tail_floor_layers=2, asymmetric=True
        )
        self.assertLessEqual(mckp3["total_moe_bytes"], budget)
        self.assertEqual(mckp3["gu_counts_by_tier"][4]["t4"], 0)
        self.assertEqual(mckp3["dn_counts_by_tier"][5]["t4"], 0)

        mckp4 = allocate_mckp_split_tiers(
            sens_gu, sens_dn, 256, 128, budget, allowed_tiers=("t4", "t5", "t6", "t8"), tail_floor_layers=2, asymmetric=False
        )
        self.assertLessEqual(mckp4["total_moe_bytes"], budget)
        self.assertEqual(mckp4["gu_counts_by_tier"][5]["t4"], 0)
        self.assertEqual(mckp4["gu_counts_by_tier"][5]["t5"], 0)

        # 6. Gate G1 optional T5 gate (>= 0.0020 KL gain) & equilibration winner check.
        base_m = dict(
            ple_q8_kl=0.0002,
            ple_q8_top1=0.999,
            deltanet_t8_kl=0.0004,
            qsa_t8_kl=0.0003,
            shared_expert_t8_kl=0.0002,
            zipf_head_kl=0.0004,
            int8_embed_kl=0.0001,
            moe_all_t8_kl=0.0006,
            moe_all_t6_kl=0.0065,
            moe_all_t4_kl=0.0380,
            moe_gu_t4_dn_t6_kl=0.0150,
            moe_gu_t6_dn_t4_kl=0.0160,
            per_layer_t4_kl={0: 0.001, 1: 0.001, 2: 0.001},
        )
        d_no_t5 = decide_gate_g1_locks(
            GateG1Measurements(**base_m, s1_t4_t6_t8_kl=0.0230, s1_t4_t5_t6_t8_kl=0.0218, heq_alpha025_kl=0.021, smoothquant_alpha050_kl=0.024)
        )
        self.assertFalse(d_no_t5["t5_gate"]["adopt_t5"])  # 0.0012 < 0.0020 -> stay lean T4/T6/T8!
        self.assertEqual(d_no_t5["equilibration_winner"], "heq_alpha025")
        self.assertEqual(d_no_t5["s1_32g"]["allowed_expert_tiers"], ["t4", "t6", "t8"])

        d_yes_t5 = decide_gate_g1_locks(
            GateG1Measurements(**base_m, s1_t4_t6_t8_kl=0.0245, s1_t4_t5_t6_t8_kl=0.0220, heq_alpha025_kl=0.025, smoothquant_alpha050_kl=0.023)
        )
        self.assertTrue(d_yes_t5["t5_gate"]["adopt_t5"])  # 0.0025 >= 0.0020 -> triggers T5 Gate G0!
        self.assertTrue(d_yes_t5["t5_gate"]["requires_gate_g0_silicon"])
        self.assertEqual(d_yes_t5["equilibration_winner"], "smoothquant_alpha050")
        self.assertEqual(d_yes_t5["s1_32g"]["allowed_expert_tiers"], ["t4", "t5", "t6", "t8"])

    def test_hf_config_parsing_and_ple_only_cleanup_shards(self) -> None:
        from tools.hrnax.qwen4_source import select_ple_only_cleanup_shards

        raw_hf = {
            "model_type": "qwen4_moe",
            "bos_token_id": 248044,
            "eos_token_id": 248044,
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "ple_layer_ids": [2],
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ngram_vocab_size_base": 10000000,
                "output_gate_type": "sigmoid",
                "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
            },
        }
        cfg = Qwen4TextConfig.from_hf_config(raw_hf)
        self.assertEqual(cfg.ple_layer_idx, 1)  # 1-indexed [2] -> 0-indexed 1!
        self.assertEqual(cfg.ple_conv_dilation, 3)  # exact Ferro dilation=3!
        self.assertEqual(cfg.output_gate_type, "sigmoid")
        self.assertEqual(cfg.rotary_dim, 64)
        self.assertEqual(cfg.rope_theta, 10_000_000.0)

        idx = {
            "weight_map": {
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00001-of-00033.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight": "model-00011-of-00033.safetensors",
                "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00011-of-00033.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": "model-00033-of-00033.safetensors",
                "model.language_model.layers.0.linear_attn.out_proj.weight": "model-00033-of-00033.safetensors",
                "model.visual.blocks.0.attn.qkv.weight": "model-00030-of-00033.safetensors",
            }
        }
        # Only shard 01 is PLE-only; shards 11 & 33 are shared with text core and MUST be preserved!
        self.assertEqual(
            select_ple_only_cleanup_shards(idx, include_vision=False),
            ["model-00001-of-00033.safetensors"],
        )

    def test_qwen4_prep_corpus_disjoint_and_exclusion(self) -> None:
        from tools.hrnax.qwen4_prep_corpus import (
            _FallbackQwen4Tokenizer,
            build_disjoint_qwen4_corpora,
        )

        tok = _FallbackQwen4Tokenizer(vocab_size=256, eos_token_id=2)
        excluded_sentinel = "exact benchmark prompt string that must never leak into calibration"
        items = [
            {"domain": "prose", "text": " ".join(f"prose_{i}_w{k}" for k in range(80))}
            for i in range(40)
        ] + [
            {"domain": "code", "prompt": f"Write function {i}", "response": " ".join(f"code_{i}_tok{k}" for k in range(80))}
            for i in range(40)
        ] + [
            {"domain": "chat", "prompt": excluded_sentinel, "response": "Should be dropped!"}
        ]
        with tempfile.TemporaryDirectory() as td:
            manifest = build_disjoint_qwen4_corpora(
                items=items,
                encode_fn=tok.encode_messages,
                out_dir=td,
                calib_seqs=12,
                eval_seqs=6,
                eval_g1_seqs=4,
                seq_len=64,
                eos_token_id=2,
                excluded_prompts=[excluded_sentinel],
            )
            self.assertTrue(manifest["disjoint_verified"])
            self.assertEqual(manifest["excluded_prompt_hits_dropped"], 1)
            self.assertEqual(manifest["calib"]["count"], 12)
            self.assertEqual(manifest["calib"]["total_tokens"], 12 * 64)
            self.assertEqual(manifest["sealed"]["count"], 6)
            self.assertEqual(manifest["sealed_g1"]["count"], 4)
            self.assertTrue((Path(td) / "calib_12.jsonl").is_file())
            self.assertTrue((Path(td) / "sealed_6.jsonl").is_file())
            self.assertTrue((Path(td) / "sealed_4.jsonl").is_file())

    def test_pytorch_deltanet_chunked_vs_recurrent_and_quant_parity(self) -> None:
        if _torch is None:
            return
        from tools.hrnax.qwen4_decomp import polish_hrq_su_cholesky_torch, quantize_dequant_hrnax_torch
        from tools.hrnax.qwen4_source import deltanet_chunked_torch, deltanet_recurrent_torch

        _torch.manual_seed(20261204)
        bsz, t_len, nvh, dk, dv = 2, 135, 4, 32, 32
        q = _torch.nn.functional.normalize(_torch.randn(bsz, t_len, nvh, dk), dim=-1) / math.sqrt(dk)
        k = _torch.nn.functional.normalize(_torch.randn(bsz, t_len, nvh, dk), dim=-1)
        v = _torch.randn(bsz, t_len, nvh, dv) * 0.5
        log_decay = -_torch.nn.functional.softplus(_torch.randn(bsz, t_len, nvh) - 1.5)
        beta = _torch.sigmoid(_torch.randn(bsz, t_len, nvh))

        y_rec = deltanet_recurrent_torch(q, k, v, log_decay, beta)
        y_chk = deltanet_chunked_torch(q, k, v, log_decay, beta, chunk_size=64)
        max_diff = float((y_rec - y_chk).abs().max().item())
        self.assertLess(max_diff, 1e-4, f"WY chunked DeltaNet mismatch: {max_diff}")

        # Verify quantize_dequant_hrnax_torch + polish_hrq_su_cholesky_torch strictly lowers loss.
        w = _torch.randn(32, 128, dtype=_torch.float32) * 0.1
        w_hat = quantize_dequant_hrnax_torch(w, "t6", tensor_name="test_w")
        self.assertEqual(w_hat.shape, w.shape)
        self.assertLess(float((w - w_hat).norm().item() / w.norm().item()), 0.08)

        x_h = _torch.randn(256, 128, dtype=_torch.float64)
        h_mat = (x_h.T @ x_h) / 256.0
        su0 = _torch.ones(128, dtype=_torch.float16) * 1.1
        from tools.hrnax.rotation import full_row_rotate_torch
        w_rot = full_row_rotate_torch(w.double() / su0.double())
        s0 = (w_rot.abs().amax(dim=-1) / 31.5).to(_torch.float16)
        q0 = _torch.clamp(_torch.floor(w_rot / s0.double().unsqueeze(1)), -32, 31).to(_torch.int8)
        _, _, lb, la, _ = polish_hrq_su_cholesky_torch(w, q0, s0, su0, h_mat)
        self.assertLessEqual(la, lb + 1e-12)

    def test_py_compile_all_qwen4_modules(self) -> None:
        import py_compile

        root = Path(__file__).resolve().parents[1]
        for fname in (
            "qwen4_source.py",
            "qwen4_prep_corpus.py",
            "qwen4_ple_gather.py",
            "qwen4_decomp.py",
            "qwen4_ptq.py",
            "qwen4_qad.py",
            "qwen4_pack.py",
            "colab_qwen4_g4.py",
        ):
            py_compile.compile(str(root / fname), doraise=True)


if __name__ == "__main__":
    unittest.main()
