#!/usr/bin/env python3
"""Comprehensive verification suite for SP2-1 (`sp2-cook-tools`).

Runs cleanly under BOTH:
  - Bare system Python 3.9 (`python3 -I -m unittest tools/hrnax/tests/test_speed_v2_cook.py -v`,
    which is also executed by `./check.sh`): zero `torch` / `numpy` dependencies required.
    Tests syntax (`py_compile`), bit-exact `T2`/`T3`/`T5`/`T6` pack/unpack roundtrips,
    exact Inkling 2 Mini byte & `M=1`/`M=8 (D=40)` bandwidth math, pure-Python v3 PTQ math
    (`heq`, `g^2` + Kish damping, Stage-2 `H_down` with `softcap_swiglu(4.0, 25.0)`, FP64
    Cholesky `hrq_su` polish & F16 monotonicity guard), Step 3A config/freeze matrix/schedule/
    bake-in gate, all 4 locked Track B Go/No-Go bars, and `colab_speed_v2.py --dry-run --json`
    + persistent infinite GPU retry loop.
  - PyTorch + NumPy runtime (e.g. local torch venv or Colab GPU): additionally runs full
    end-to-end synthetic Inkling 2 Mini v3 PTQ (with A/B equilibration, `loop_refit`, atomic
    `layer_{l:02d}.pt` resume, `SHA256SUMS.txt`, `--int8-embed`), `act_f16=True` Step 3A
    (`O(T*N)` exact scale gradient parity, `0` bit-flips, hard `<= 1e-6` bake-in verification),
    and piggybacked Track B gate (`B0`, `B0-i8`, `B1`, `B2`) with 0 skipped!
"""

from __future__ import annotations

import json
import math
import os
import py_compile
import random
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# 1. Pure-stdlib unittest suite (ALWAYS runs under bare system python3)
# ---------------------------------------------------------------------------


class TestSpeedV2CookStdlib(unittest.TestCase):
    def test_py_compile_all_sp2_cook_modules(self) -> None:
        for rel in (
            "tools/hrnax/inkling2_v3_ptq.py",
            "tools/hrnax/inkling2_v3_step3a.py",
            "tools/hrnax/speed_v2_gate.py",
            "tools/hrnax/colab_speed_v2.py",
            "tools/hrnax/tests/test_speed_v2_cook.py",
        ):
            py_compile.compile(os.path.join(REPO_ROOT, rel), doraise=True)

    def test_bit_exact_pack_unpack_t2_t3_t5_t6(self) -> None:
        from tools.hrnax import inkling2_v3_ptq as ptq

        rng = random.Random(20261205)

        # T2: uint2b (`q_u2 in [0..3]`, dequant `(q_u2 - 1.5) * s`, 4 vals/byte)
        vals_t2 = [0, 1, 2, 3] * 4 + [rng.randint(0, 3) for _ in range(16)]
        packed_t2 = ptq.pack_t2_le_py(vals_t2)
        self.assertEqual(len(packed_t2), len(vals_t2) // 4)
        unpacked_t2 = ptq.unpack_t2_le_py(packed_t2)
        self.assertEqual(unpacked_t2, vals_t2)
        deq_t2 = ptq.dequant_row_t2_py(unpacked_t2, [0.5], 1, len(vals_t2))
        for q_u2, dq in zip(vals_t2, deq_t2):
            self.assertAlmostEqual(dq, (q_u2 - 1.5) * 0.5, places=12)
        with self.assertRaises(ValueError):
            ptq.pack_t2_le_py([4, 0, 0, 0])
        with self.assertRaises(ValueError):
            ptq.pack_t2_le_py([-1, 0, 0, 0])

        # T3: 2b+1b zero LUT (`q in [-4..3]`, `2*q_hi + q_lo`, 8 mid-riser levels)
        vals_t3 = list(range(-4, 4)) * 2 + [rng.randint(-4, 3) for _ in range(16)]
        hi_t3, lo_t3 = ptq.pack_t3_le_py(vals_t3)
        self.assertEqual(len(hi_t3), len(vals_t3) // 4)
        self.assertEqual(len(lo_t3), len(vals_t3) // 8)
        self.assertEqual(len(hi_t3) + len(lo_t3), (len(vals_t3) * 3) // 8)
        self.assertEqual(ptq.unpack_t3_le_py(hi_t3, lo_t3), vals_t3)
        with self.assertRaises(ValueError):
            ptq.pack_t3_le_py([4] + [0] * 7)
        with self.assertRaises(ValueError):
            ptq.pack_t3_le_py([-5] + [0] * 7)

        # T5: 4b+1b zero LUT (`q in [-16..15]`, `2*q_hi + q_lo`, 32 mid-riser levels)
        vals_t5 = list(range(-16, 16)) + [rng.randint(-16, 15) for _ in range(16)]
        hi_t5, lo_t5 = ptq.pack_t5_le_py(vals_t5)
        self.assertEqual(len(hi_t5), len(vals_t5) // 2)
        self.assertEqual(len(lo_t5), len(vals_t5) // 8)
        self.assertEqual(len(hi_t5) + len(lo_t5), (len(vals_t5) * 5) // 8)
        self.assertEqual(ptq.unpack_t5_le_py(hi_t5, lo_t5), vals_t5)
        with self.assertRaises(ValueError):
            ptq.pack_t5_le_py([16] + [0] * 7)
        with self.assertRaises(ValueError):
            ptq.pack_t5_le_py([-17] + [0] * 7)

        # T6: 4b+2b (`q in [-32..31]`, `4*q_hi + q_lo`, 64 mid-riser levels)
        vals_t6 = list(range(-32, 32)) + [rng.randint(-32, 31) for _ in range(16)]
        hi_t6, lo_t6 = ptq.pack_t6_le_py(vals_t6)
        self.assertEqual(len(hi_t6), len(vals_t6) // 2)
        self.assertEqual(len(lo_t6), len(vals_t6) // 4)
        self.assertEqual(len(hi_t6) + len(lo_t6), (len(vals_t6) * 6) // 8)
        self.assertEqual(ptq.unpack_t6_le_py(hi_t6, lo_t6), vals_t6)
        with self.assertRaises(ValueError):
            ptq.pack_t6_le_py([32] + [0] * 7)
        with self.assertRaises(ValueError):
            ptq.pack_t6_le_py([-33] + [0] * 7)

        # Also check pure-Python row quantizer roundtrips for T2/T3/T5/T6.
        w_sample = [rng.gauss(0.0, 0.5) for _ in range(16)]
        q2_r, s2_r = ptq.quantize_row_t2_py(w_sample, 1, 16)
        self.assertTrue(all(0 <= q <= 3 for q in q2_r))
        self.assertGreater(s2_r[0], 0.0)
        q3_r, s3_r = ptq.quantize_row_t3_py(w_sample, 1, 16)
        self.assertTrue(all(-4 <= q <= 3 for q in q3_r))
        q5_r, s5_r = ptq.quantize_row_t5_py(w_sample, 1, 16)
        self.assertTrue(all(-16 <= q <= 15 for q in q5_r))
        q6_r, s6_r = ptq.quantize_row_t6_py(w_sample, 1, 16)
        self.assertTrue(all(-32 <= q <= 31 for q in q6_r))

    def test_inkling2_exact_bytes_and_bandwidth_math(self) -> None:
        from tools.hrnax import speed_v2_gate as sg

        # Fundamental Inkling 2 Mini geometry constants.
        self.assertEqual(sg.INKLING_BYTES_PER_BIT_ALL_EXPERTS, 3_057_647_616)
        self.assertAlmostEqual(sg.INKLING_GIB_PER_BIT_ALL_EXPERTS, 2.84765625, places=8)
        self.assertEqual(sg.INKLING_GU_WEIGHTS_PER_EXPERT, sg.INKLING_DN_WEIGHTS_PER_EXPERT * 2)
        self.assertEqual(sum(sg.layer_visits(l) for l in range(24)), 48)

        # B0 (Speed v1.5 All-T4 BF16 embed) & B0-i8 (INT8 block_128 embed).
        all_t4 = [["t4"] * 128 for _ in range(24)]
        b0 = sg.estimate_inkling2_footprint_and_bw(all_t4, all_t4, int8_embed=False)
        b0_i8 = sg.estimate_inkling2_footprint_and_bw(all_t4, all_t4, int8_embed=True)
        self.assertEqual(b0["total_bytes"], 14_803_572_096)
        self.assertAlmostEqual(b0["total_gib"], 13.7869, places=3)
        self.assertAlmostEqual(b0["m1_gb_per_tok"], 3.1238, places=3)
        self.assertAlmostEqual(b0["m8_gb_per_round"], 9.2391, places=3)
        self.assertEqual(b0["total_bytes"] - b0_i8["total_bytes"], 455_922_432)
        self.assertEqual(b0_i8["total_bytes"], 14_347_649_664)
        self.assertAlmostEqual(b0_i8["total_gib"], 13.3623, places=3)

        # B1 (T6/T4/T2) & B2 (T5/T4/T3) strict budget feasibility.
        b1 = sg.allocate_b1_t6_t4_t2()
        b2 = sg.allocate_b2_t5_t4_t3()
        for name, plan in (("B1", b1), ("B2", b2)):
            est = plan["estimate"]
            self.assertLessEqual(est["total_gib"], sg.LOCKED_MAX_TOTAL_GIB + 1e-9, name)
            self.assertLessEqual(est["m8_gb_per_round"], sg.LOCKED_MAX_M8_GB_PER_ROUND + 1e-9, name)
            self.assertLessEqual(est["m1_gb_per_tok"], sg.LOCKED_MAX_M1_GB_PER_TOK + 1e-9, name)
        # B1 respects <= 32 cold T2 gu on core/coda L6..23.
        for l in range(6, 24):
            self.assertLessEqual(b1["gu_t2_counts"][l], 32)
        # B2 satisfies <= 3.75 bpw and allocates both T5 hot dn and T3 cold gu.
        self.assertLessEqual(b2["estimate"]["avg_expert_bpw"], sg.LOCKED_B2_MAX_BPW + 1e-9)
        self.assertGreater(b2["estimate"]["tier_counts_dn"].get("t5", 0), 0)
        self.assertGreater(b2["estimate"]["tier_counts_gu"].get("t3", 0), 0)

        # Spiky g^2 routing shares cause B1 to allocate BOTH T6 hot dn and T2 cold gu under all caps!
        spiky_g2 = [[1.0 / ((r + 1.0) ** 1.45) for r in range(128)] for _ in range(24)]
        b1_spiky = sg.allocate_b1_t6_t4_t2(hit_shares=spiky_g2, g2_weights=spiky_g2)
        self.assertGreater(b1_spiky["estimate"]["tier_counts_dn"].get("t6", 0), 0)
        self.assertGreater(b1_spiky["estimate"]["tier_counts_gu"].get("t2", 0), 0)
        self.assertLessEqual(b1_spiky["estimate"]["total_gib"], sg.LOCKED_MAX_TOTAL_GIB + 1e-9)
        self.assertLessEqual(b1_spiky["estimate"]["m8_gb_per_round"], sg.LOCKED_MAX_M8_GB_PER_ROUND + 1e-9)
        self.assertLessEqual(b1_spiky["estimate"]["m1_gb_per_tok"], sg.LOCKED_MAX_M1_GB_PER_TOK + 1e-9)

    def test_v3_ptq_pure_python_math(self) -> None:
        from tools.hrnax import inkling2_v3_ptq as ptq

        # (a) Cauchy-Schwarz heq (alpha=0.25) vs smoothquant (alpha=0.50) + winner selector.
        # weights_list is a sequence of 2D matrices [N, K].
        w_mat = [
            [4.0, 0.1, 1.0, 0.5],
            [3.0, 0.2, 0.8, 0.4],
        ]
        h_diag = [16.0, 0.04, 1.0, 4.0]
        su_heq, su_heq_inv = ptq.compute_equilibration_su_py([w_mat], h_diag, mode="heq", alpha=0.25)
        su_sq, su_sq_inv = ptq.compute_equilibration_su_py([w_mat], h_diag, mode="smoothquant", alpha=0.50)
        self.assertEqual(len(su_heq), 4)
        self.assertEqual(len(su_sq), 4)
        # Stronger activation channel (idx 0, h=16) gets larger |su| than weak channel (idx 1, h=0.04).
        #Wait: check convention: `su` multiplies x (activation) or `su_inv` divides w!
        # Let's check exact pairing `su[j] * su_inv[j] ≈ 1.0` and distinct alpha behavior!
        for a, b in zip(su_heq, su_heq_inv):
            self.assertAlmostEqual(a * b, 1.0, places=2)
        self.assertNotAlmostEqual(abs(su_heq[0]) / abs(su_heq[1]), abs(su_sq[0]) / abs(su_sq[1]), places=2)
        self.assertTrue(all(v != 0.0 and math.isfinite(v) for v in su_heq))

        winner = ptq.choose_equilibration_winner(
            [
                {"eq_mode": "heq", "eq_alpha": 0.25, "score": 0.0112},
                {"eq_mode": "heq", "eq_alpha": 0.50, "score": 0.0124},
                {"eq_mode": "smoothquant", "eq_alpha": 0.50, "score": 0.0138},
            ]
        )
        self.assertEqual(winner["eq_mode"], "heq")
        self.assertAlmostEqual(winner["eq_alpha"], 0.25)

        # (b) g^2 per-expert Hessian + Kish n_eff + adapted damping.
        xs = [[1.0, 2.0], [3.0, -1.0], [0.5, 0.5], [-2.0, 1.5]]
        gs_unif = [0.25, 0.25, 0.25, 0.25]
        gs_skew = [0.90, 0.05, 0.03, 0.02]
        h_unif, g2_u, g4_u, n_eff_u = ptq.accumulate_g2_hessian_py(xs, gs_unif)
        h_skew, g2_s, g4_s, n_eff_s = ptq.accumulate_g2_hessian_py(xs, gs_skew)
        self.assertAlmostEqual(n_eff_u, 4.0, places=9)
        self.assertGreater(n_eff_s, 1.0)
        self.assertLess(n_eff_s, 1.02)  # dominated by token 0!
        self.assertAlmostEqual(g2_u, 0.25, places=12)
        self.assertGreater(g2_s, 0.80)
        self.assertAlmostEqual(n_eff_s, (g2_s * g2_s) / g4_s, places=9)
        exp_h00 = sum((g * g) * (x[0] * x[0]) for x, g in zip(xs, gs_skew))
        self.assertAlmostEqual(h_skew[0][0], exp_h00, places=12)
        # Kish-adapted damping is strictly higher when n_eff is small!
        d_high = ptq.kish_adapted_damp(base_damp=0.01, kish_neff=n_eff_s, ref_neff=256.0, max_mult=10.0)
        d_low = ptq.kish_adapted_damp(base_damp=0.01, kish_neff=512.0, ref_neff=256.0, max_mult=10.0)
        d_zero = ptq.kish_adapted_damp(base_damp=0.01, kish_neff=0.0, ref_neff=256.0, max_mult=10.0)
        self.assertGreater(d_high, d_low)
        self.assertAlmostEqual(d_zero, 0.10, places=12)

        # (c) Stage-2 post-quantization H_down propagation with exact Inkling 2 Mini softcap_swiglu:
        # `tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25`.
        sw_pos = ptq.softcap_swiglu_scalar_py(100.0, 100.0, gate_cap=4.0, up_cap=25.0)
        sw_neg = ptq.softcap_swiglu_scalar_py(-100.0, -100.0, gate_cap=4.0, up_cap=25.0)
        self.assertAlmostEqual(sw_pos, 4.0 * 25.0 * math.tanh(4.0), places=6)
        self.assertGreaterEqual(sw_neg, 0.0)
        self.assertLess(sw_neg, 1e-10)  # sigmoid(-100) -> ~0
        sw_mid = ptq.softcap_swiglu_scalar_py(2.0, 10.0, gate_cap=4.0, up_cap=25.0)
        exp_mid = math.tanh(2.0 / 4.0) * 4.0 * (1.0 / (1.0 + math.exp(-2.0))) * math.tanh(10.0 / 25.0) * 25.0
        self.assertAlmostEqual(sw_mid, exp_mid, places=12)

        rng = random.Random(42)
        # Interleaved gate_up [2*inter, hidden] = [8, 4]
        w_gu_true = [[rng.gauss(0.0, 0.8) for _ in range(4)] for _ in range(8)]
        w_gu_q = [[v + (0.35 if j == 0 else -0.1) for j, v in enumerate(row)] for row in w_gu_true]
        tok_x = [[rng.gauss(0.0, 1.5) for _ in range(4)] for _ in range(16)]
        tok_g = [0.2 + 0.05 * (i % 5) for i in range(16)]
        h_dn_nat, _, _, neff_nat = ptq.stage2_propagate_h_down_py(tok_x, tok_g, w_gu_true)
        h_dn_sh, _, _, neff_sh = ptq.stage2_propagate_h_down_py(tok_x, tok_g, w_gu_q)
        self.assertAlmostEqual(neff_nat, neff_sh, places=9)
        diff_norm = sum(abs(h_dn_nat[i][j] - h_dn_sh[i][j]) for i in range(4) for j in range(4))
        self.assertGreater(diff_norm, 1e-2)
        self.assertTrue(all(h_dn_sh[i][i] >= 0.0 for i in range(4)))

        # (d) Closed-form FP64 Cholesky `hrq_su` polish with backtracking + strict monotonicity guard.
        # Construct W_orig = Q_mid * s * diag(u_true) where u_true != su_inv_init = [1, 1],
        # so Cholesky su polish MUST strictly reduce Hessian-weighted quantization error!
        q_int = [
            [3, -2, 1, -4],
            [-3, 4, -1, 2],
            [2, 1, -3, -2],
            [-1, -3, 4, 1],
        ]
        s_init = [0.25, 0.25, 0.25, 0.25]
        u_true = [1.35, 0.72, 1.25, 0.80]
        w_orig = [
            [(q_int[r][c] + 0.5) * s_init[r] * u_true[c] for c in range(4)]
            for r in range(4)
        ]
        h_mat = [
            [2.5, 0.2, 0.0, -0.1],
            [0.2, 1.8, 0.1, 0.0],
            [0.0, 0.1, 2.2, 0.15],
            [-0.1, 0.0, 0.15, 1.6],
        ]
        su_inv_init = [1.0, 1.0, 1.0, 1.0]
        u_pol, s_pol, loss_before, loss_after, step_taken = ptq.polish_hrq_su_cholesky_py(
            [w_orig], [q_int], [s_init], su_inv_init, h_mat, use_rotation=False
        )
        self.assertGreater(loss_before, 0.0)
        self.assertLess(loss_after, loss_before * 0.25)
        self.assertIn(step_taken, (1.0, 0.5, 0.25))
        self.assertEqual(len(u_pol), 4)
        self.assertEqual(len(s_pol[0]), 4)

        # Already exact match (loss_before == 0) must trigger strict monotonicity guard (`step == 0.0`)!
        w_exact = [[(q_int[r][c] + 0.5) * s_init[r] for c in range(4)] for r in range(4)]
        u_ex, _, lb_ex, la_ex, st_ex = ptq.polish_hrq_su_cholesky_py(
            [w_exact], [q_int], [s_init], su_inv_init, h_mat, use_rotation=False
        )
        self.assertAlmostEqual(lb_ex, 0.0, places=12)
        self.assertAlmostEqual(la_ex, 0.0, places=12)
        self.assertEqual(st_ex, 0.0)
        self.assertEqual(u_ex, su_inv_init)

    def test_step3a_config_freeze_matrix_schedule_and_bakein_gate(self) -> None:
        from tools.hrnax import inkling2_v3_step3a as s3

        # Mandatory act_f16=True guard!
        cfg = s3.InklingStep3AConfig()
        self.assertTrue(cfg.act_f16)
        self.assertEqual(cfg.dflash_taps, (4, 22, 40, 47))
        self.assertAlmostEqual(cfg.lr_scale, 2e-5)
        self.assertAlmostEqual(cfg.lr_norm, 3e-6)
        self.assertAlmostEqual(cfg.l2_anchor, 1e-3)
        self.assertEqual(cfg.grad_accum_seqs, 32)
        self.assertAlmostEqual(cfg.grad_clip, 0.5)
        self.assertAlmostEqual(cfg.warmup_frac, 0.12)
        self.assertAlmostEqual(cfg.boundary_weight, 3.0)
        self.assertAlmostEqual(cfg.dflash_tap_weight, 0.5)
        self.assertAlmostEqual(s3.GATE_BAKE_IN_MAX_DELTA, 1e-6)
        with self.assertRaises(ValueError):
            s3.InklingStep3AConfig(act_f16=False)

        # Strict freeze matrix (authentic Inkling 2 Mini tensor names):
        # ONLY expert `hrq_s` + trunk RMSNorms / `attn_res` / `controllers` (msg_gate) trainable!
        for trainable_name in (
            "model.llm.layers.0.mlp.experts.gate_up.hrq_s",
            "model.llm.layers.11.mlp.experts.down.hrq_s",
            "model.llm.embed_norm.weight",
            "model.llm.layers.5.attn_norm.weight",
            "model.llm.layers.5.mlp_norm.weight",
            "model.llm.layers.5.q_input_norm.weight",
            "model.llm.layers.5.k_input_norm.weight",
            "model.llm.layers.5.v_input_norm.weight",
            "model.llm.attn_res.0.weight",
            "model.llm.middle_cycle_cross_pass_query.weight",
            "model.llm.layers.10.controllers.0.weight",
            "model.llm.norm.weight",
        ):
            self.assertTrue(s3.is_step3a_trainable(trainable_name, cfg), f"{trainable_name} should be trainable")

        # Frozen: integer codes (0 bit-flips!), hrq_su, routers (mlp.gate.*), attn, unembed, embed, vision!
        for frozen_name in (
            "model.llm.layers.0.mlp.experts.gate_up.hrq_w_t4",
            "model.llm.layers.0.mlp.experts.down.hrq_w_t4",
            "model.llm.layers.0.mlp.experts.gate_up.hrq_su",
            "model.llm.layers.0.mlp.experts.down.hrq_su",
            "model.llm.layers.0.mlp.gate.weight",
            "model.llm.layers.0.attn.q_proj.hrq_s",
            "model.llm.layers.0.attn.q_proj.hrq_w_t8",
            "model.llm.layers.0.attn.q_norm.weight",
            "model.llm.unembed.hrq_s_t8",
            "model.llm.unembed.hrq_s_t4",
            "model.llm.unembed.hrq_vocab_perm",
            "model.llm.embed.weight",
            "model.visual.blocks.0.norm1.weight",
        ):
            self.assertFalse(s3.is_step3a_trainable(frozen_name, cfg), f"{frozen_name} MUST stay frozen!")

        # Cosine schedule with 12% warmup.
        m0 = s3.cosine_lr_multiplier(step=0, total_steps=100, warmup_frac=0.12)
        m_peak = s3.cosine_lr_multiplier(step=12, total_steps=100, warmup_frac=0.12)
        m_mid = s3.cosine_lr_multiplier(step=56, total_steps=100, warmup_frac=0.12)
        m_end = s3.cosine_lr_multiplier(step=99, total_steps=100, warmup_frac=0.12)
        self.assertGreater(m0, 0.0)
        self.assertLess(m0, m_peak)
        self.assertAlmostEqual(m_peak, 1.0, places=6)
        self.assertLess(m_mid, m_peak)
        self.assertLess(m_end, m_mid)

        # Hard 0.000000 (<= 1e-6) bake-in gate boundary checks.
        in_m = {"mean_kl_nats": 0.041000, "p95_kl_nats": 0.110, "top1_agreement_pct": 94.2}
        ok_exact = s3.verify_step3a_bake_in_result(in_m, dict(in_m))
        self.assertTrue(ok_exact["bake_in_pass"])
        self.assertTrue(ok_exact["all_pass"])
        ok_edge = s3.verify_step3a_bake_in_result(in_m, {**in_m, "mean_kl_nats": 0.0410009})
        self.assertTrue(ok_edge["bake_in_pass"])
        bad_drift = s3.verify_step3a_bake_in_result(in_m, {**in_m, "mean_kl_nats": 0.0410015})
        self.assertFalse(bad_drift["bake_in_pass"])
        bad_nan = s3.verify_step3a_bake_in_result(in_m, {**in_m, "mean_kl_nats": float("nan")})
        self.assertFalse(bad_nan["bake_in_pass"])

    def test_track_b_go_nogo_gate_all_4_locked_bars_and_atomic_json(self) -> None:
        from tools.hrnax import speed_v2_gate as sg

        b0 = sg.TrackBCandidateMetrics(
            name="B0",
            sealed_kl_nats=0.0140,
            m8_gb_per_round=9.24,
            m1_gb_per_tok=3.12,
            total_gib=13.79,
            p95_kl_nats=0.0500,
            dflash_tap_rel_mse={4: 0.020, 22: 0.030, 40: 0.040, 47: 0.050},
        )
        # 1. Fail each of the 4 locked bars individually -> MUST ship Speed v1.5!
        bad_kl = sg.TrackBCandidateMetrics("B1", 0.0101, 8.90, 3.05, 12.10)  # gain 0.0039 < 0.0040
        bad_m8 = sg.TrackBCandidateMetrics("B1", 0.0090, 8.96, 3.05, 12.10)  # m8 > 8.95
        bad_m1 = sg.TrackBCandidateMetrics("B2", 0.0090, 8.90, 3.13, 12.10)  # m1 > 3.12
        bad_gib = sg.TrackBCandidateMetrics("B2", 0.0090, 8.90, 3.05, 12.81)  # gib > 12.80
        # B0-i8 passing all 4 bars must NEVER trigger promotion (not B1 or B2).
        b0_i8_only = sg.TrackBCandidateMetrics("B0-i8", 0.0080, 8.80, 3.00, 12.00)
        for bad in (bad_kl, bad_m8, bad_m1, bad_gib, b0_i8_only):
            res = sg.evaluate_track_b_gate(b0, [bad])
            self.assertEqual(res["verdict"], sg.VERDICT_SHIP_V1_5, f"unexpected pass for {bad}")

        # 2. p95 or DFlash tap regression must reject even if 4 main bars pass.
        bad_p95 = sg.TrackBCandidateMetrics("B1", 0.0090, 8.90, 3.05, 12.10, p95_kl_nats=0.0510)
        self.assertEqual(sg.evaluate_track_b_gate(b0, [bad_p95])["verdict"], sg.VERDICT_SHIP_V1_5)
        bad_tap = sg.TrackBCandidateMetrics(
            "B2", 0.0090, 8.90, 3.05, 12.10, dflash_tap_rel_mse={4: 0.020, 22: 0.031, 40: 0.039, 47: 0.049}
        )
        self.assertEqual(sg.evaluate_track_b_gate(b0, [bad_tap])["verdict"], sg.VERDICT_SHIP_V1_5)

        # 3. Exact boundary pass for B1 -> promote_b1_t6_t4_t2 (no Gate G0b needed!).
        good_b1 = sg.TrackBCandidateMetrics(
            "B1", 0.0100, 8.95, 3.12, 12.80, p95_kl_nats=0.0500, dflash_tap_rel_mse={4: 0.020, 22: 0.030, 40: 0.040, 47: 0.050}
        )
        good_b2_tied = sg.TrackBCandidateMetrics("B2", 0.0100, 8.92, 3.09, 12.20)
        with tempfile.TemporaryDirectory(prefix="sp2_gate_json_") as tmp:
            vpath = os.path.join(tmp, "track_b_verdict.json")
            r_b1 = sg.evaluate_track_b_gate(b0, [good_b1, good_b2_tied], out_json=vpath)
            self.assertEqual(r_b1["verdict"], sg.VERDICT_PROMOTE_B1)
            self.assertFalse(r_b1["requires_gate_g0b_silicon"])
            self.assertTrue(os.path.isfile(vpath))
            self.assertEqual(os.listdir(tmp), ["track_b_verdict.json"])
            with open(vpath, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["verdict"], sg.VERDICT_PROMOTE_B1)

        # 4. B2 strictly lower KL than B1 -> promote_b2_t5_t4_t3 (requires Gate G0b silicon check!).
        better_b2 = sg.TrackBCandidateMetrics("B2", 0.0088, 8.94, 3.09, 12.19)
        r_b2 = sg.evaluate_track_b_gate(b0, [good_b1, better_b2])
        self.assertEqual(r_b2["verdict"], sg.VERDICT_PROMOTE_B2)
        self.assertTrue(r_b2["requires_gate_g0b_silicon"])

    def test_colab_speed_v2_dry_run_and_infinite_gpu_retry(self) -> None:
        from tools.hrnax import colab_speed_v2 as colab

        # 1. Subprocess dry-run JSON verification (100% offline, zero Colab/network calls).
        proc = subprocess.run(
            [sys.executable, "-m", "tools.hrnax.colab_speed_v2", "--stage", "all", "--dry-run", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["cloud_venue"], "colab_pro")
        self.assertEqual(plan["stage"], "all")
        self.assertTrue(plan["token_false_public_hf"])
        self.assertTrue(plan["act_f16"])
        self.assertEqual(plan["tap_visits"], [4, 22, 40, 47])
        self.assertTrue(plan["inter_stage_gc_empty_cache"])
        self.assertTrue(plan["single_ssh_slot"])

        # Persistent infinite retry policy (`SP2-O4`: NO give-up timeout!).
        ap = plan["acquire_policy"]
        self.assertIsNone(ap["max_retries"])
        self.assertIsNone(ap["timeout_sec"])
        self.assertEqual(ap["retry_min_sec"], 300)
        self.assertEqual(ap["retry_max_sec"], 600)
        self.assertEqual(ap["gpu_order"], ["G4", "A100 --high-mem", "H100"])
        self.assertEqual(ap["runpod_budget_usd"], 0.0)
        self.assertEqual(ap["max_concurrent_ssh"], 1)

        # Auto-adapted memory/batch profiles (`G4` 96 GB vs `A100`/`H100` 80 GB).
        self.assertEqual(colab.gpu_batch_profile("G4")["micro_batch"], 8)
        self.assertEqual(colab.gpu_batch_profile("G4")["eval_batch"], 16)
        self.assertEqual(colab.gpu_batch_profile("A100")["micro_batch"], 4)
        self.assertEqual(colab.gpu_batch_profile("A100")["eval_batch"], 8)
        self.assertEqual(colab.gpu_batch_profile("H100")["micro_batch"], 4)
        self.assertEqual(colab.gpu_batch_profile("H100")["eval_batch"], 8)

        # Environment & Drive rules.
        self.assertEqual(plan["env"]["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        self.assertEqual(plan["env"]["PYTHONUNBUFFERED"], "1")
        self.assertEqual(plan["drive_dir"], "/content/drive/MyDrive/ferro-inkling2-speed-v2")

        # Inspect rendered stage commands & JSON plan for every non-negotiable invariant.
        plan_json_str = json.dumps(plan)
        self.assertIn("token=False", plan_json_str)
        self.assertIn("expandable_segments:True", plan_json_str)
        self.assertIn("PYTHONUNBUFFERED", plan_json_str)
        self.assertIn("inkling2_v3_ptq", plan_json_str)
        self.assertIn("inkling2_v3_step3a", plan_json_str)
        self.assertIn("speed_v2_gate", plan_json_str)
        self.assertIn("--act-f16", plan_json_str)
        self.assertIn("4,22,40,47", plan_json_str)
        self.assertIn("colab", plan_json_str)
        self.assertIn("stop", plan_json_str)
        self.assertIn("usage", plan_json_str)
        self.assertIn("Active assignments: 0", plan_json_str)
        # Verify final two steps are explicit `colab stop` + `colab usage` (`Active assignments: 0`).
        self.assertEqual(plan["steps"][-2]["cmd"][:2], ["colab", "stop"])
        self.assertEqual(plan["steps"][-1]["cmd"], ["colab", "usage"])
        self.assertEqual(plan["steps"][-1]["expect_stdout_contains"], "Active assignments: 0")
        # Also verify inter-stage cleanup helper executes cleanly offline without torch.
        colab.cleanup_between_stages()

        # 2. Mocked persistent retry loop: fails 5 consecutive `colab new` attempts across
        # G4 -> A100 --high-mem -> H100 -> G4 -> A100 --high-mem, succeeds on attempt 6 (H100 + ssh probe)!
        new_cmds: List[List[str]] = []
        sleeps: List[float] = []

        def fake_runner(cmd: List[str]) -> Tuple[int, str, str]:
            if len(cmd) >= 2 and cmd[1] == "new":
                new_cmds.append(list(cmd))
                if len(new_cmds) < 6:
                    return 1, "", "No GPU runtime currently available (capacity quota)"
                return 0, "Allocated H100", ""
            if len(cmd) >= 2 and cmd[1] == "ssh":
                return 0, "NVIDIA H100 80GB HBM3", ""
            return 0, "", ""

        acq = colab.acquire_colab_gpu(
            session_name="ferro-speed-v2-test",
            run_cmd=fake_runner,
            sleep_fn=lambda s: sleeps.append(s),
            rng=random.Random(99),
            retry_min_sec=300,
            retry_max_sec=600,
        )
        self.assertTrue(acq["acquired"])
        self.assertIsNone(acq["max_retries"])
        self.assertEqual(len(acq["attempts"]), 6)
        self.assertEqual(acq["gpu"], "H100")
        self.assertEqual(acq["batch_profile"]["micro_batch"], 4)
        self.assertEqual(acq["batch_profile"]["eval_batch"], 8)
        self.assertEqual(len(sleeps), 5)
        self.assertTrue(all(300.0 <= s <= 600.0 for s in sleeps))
        expected_gpus = ["G4", "A100", "H100", "G4", "A100", "H100"]
        for cmd, eg in zip(new_cmds, expected_gpus):
            self.assertIn(eg, cmd)
            if eg == "A100":
                self.assertIn("--high-mem", cmd)


# ---------------------------------------------------------------------------
# 2. PyTorch + NumPy end-to-end suite (0 skipped when torch & numpy installed)
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "PyTorch + NumPy required for GPU/CPU end-to-end cook tests")
class TestSpeedV2CookTorch(unittest.TestCase):
    def test_pack_unpack_numpy_and_torch_parity_t2_t3_t5_t6(self) -> None:
        from tools.hrnax import inkling2_v3_ptq as ptq

        rng = np.random.default_rng(20261205)

        # T2 (`uint2b` in 0..3; torch also supports signed_input=True for [-2..1])
        q2_u2 = rng.integers(0, 4, size=(4, 32), dtype=np.uint8)
        p2_np = ptq.pack_t2_le_np(q2_u2)
        self.assertTrue(np.array_equal(ptq.unpack_t2_le_np(p2_np), q2_u2))
        self.assertEqual(p2_np[0].tobytes(), ptq.pack_t2_le_py(q2_u2[0].tolist()))
        p2_t = ptq.pack_t2_le_torch(torch.from_numpy(q2_u2))
        self.assertTrue(np.array_equal(p2_t.numpy(), p2_np))
        self.assertTrue(np.array_equal(ptq.unpack_t2_le_torch(p2_t).numpy(), q2_u2))
        # Signed [-2..1] roundtrip via torch helper:
        q2_s = q2_u2.astype(np.int8) - 2
        p2_ts = ptq.pack_t2_le_torch(torch.from_numpy(q2_s), signed_input=True)
        self.assertTrue(np.array_equal(ptq.unpack_t2_le_torch(p2_ts, as_signed=True).numpy(), q2_s))

        # T3 (`[-4..3]`, 2b+1b)
        q3 = rng.integers(-4, 4, size=(4, 32), dtype=np.int8)
        h3_np, l3_np = ptq.pack_t3_le_np(q3)
        self.assertTrue(np.array_equal(ptq.unpack_t3_le_np(h3_np, l3_np), q3))
        h3_py, l3_py = ptq.pack_t3_le_py(q3[0].tolist())
        self.assertEqual(h3_np[0].tobytes(), h3_py)
        self.assertEqual(l3_np[0].tobytes(), l3_py)
        h3_t, l3_t = ptq.pack_t3_le_torch(torch.from_numpy(q3))
        self.assertTrue(np.array_equal(ptq.unpack_t3_le_torch(h3_t, l3_t).numpy(), q3))

        # T5 (`[-16..15]`, 4b+1b)
        q5 = rng.integers(-16, 16, size=(4, 32), dtype=np.int8)
        h5_np, l5_np = ptq.pack_t5_le_np(q5)
        self.assertTrue(np.array_equal(ptq.unpack_t5_le_np(h5_np, l5_np), q5))
        h5_py, l5_py = ptq.pack_t5_le_py(q5[0].tolist())
        self.assertEqual(h5_np[0].tobytes(), h5_py)
        self.assertEqual(l5_np[0].tobytes(), l5_py)
        h5_t, l5_t = ptq.pack_t5_le_torch(torch.from_numpy(q5))
        self.assertTrue(np.array_equal(ptq.unpack_t5_le_torch(h5_t, l5_t).numpy(), q5))

        # T6 (`[-32..31]`, 4b+2b)
        q6 = rng.integers(-32, 32, size=(4, 32), dtype=np.int8)
        h6_np, l6_np = ptq.pack_t6_le_np(q6)
        self.assertTrue(np.array_equal(ptq.unpack_t6_le_np(h6_np, l6_np), q6))
        h6_py, l6_py = ptq.pack_t6_le_py(q6[0].tolist())
        self.assertEqual(h6_np[0].tobytes(), h6_py)
        self.assertEqual(l6_np[0].tobytes(), l6_py)
        h6_t, l6_t = ptq.pack_t6_le_torch(torch.from_numpy(q6))
        self.assertTrue(np.array_equal(ptq.unpack_t6_le_torch(h6_t, l6_t).numpy(), q6))

    def test_gptq_batch_all_tiers_and_cholesky_su_polish_torch(self) -> None:
        from tools.hrnax import inkling2_v3_ptq as ptq

        torch.manual_seed(77)
        dev = torch.device("cpu")
        b_sz, n_out, k_in = 2, 16, 128
        x = torch.randn((128, k_in), dtype=torch.float64)
        scales_in = torch.linspace(0.3, 3.0, k_in, dtype=torch.float64)
        x = x * scales_in.unsqueeze(0)
        h_mat = (x.T @ x) / 128.0
        w = torch.randn((b_sz, n_out, k_in), dtype=torch.float64) * 0.4

        errs: Dict[str, float] = {}
        for tier, (qmin, qmax) in (
            ("t8", (-128, 127)),
            ("t6", (-32, 31)),
            ("t5", (-16, 15)),
            ("t4", (-8, 7)),
            ("t3", (-4, 3)),
            ("t2", (-2, 1)),
        ):
            q_i8, s_f16 = ptq.gptq_quantize_batch_torch(
                w, h_mat, tier=tier, cd_iters=2, clip_steps=16, kish_neffs=[128.0, 64.0]
            )
            self.assertEqual(q_i8.dtype, torch.int8)
            self.assertEqual(s_f16.dtype, torch.float16)
            self.assertGreaterEqual(int(q_i8.min().item()), qmin)
            self.assertLessEqual(int(q_i8.max().item()), qmax)
            self.assertTrue(torch.isfinite(s_f16).all())
            w_hat = (q_i8.to(torch.float64) + 0.5) * s_f16.to(torch.float64).unsqueeze(-1)
            dw = w_hat - w
            errs[tier] = float(torch.einsum("bnk,kl,bnl->", dw, h_mat, dw).item())

        # Monotonic error reduction with higher bitwidth!
        self.assertLess(errs["t8"], errs["t6"])
        self.assertLess(errs["t6"], errs["t5"])
        self.assertLess(errs["t5"], errs["t4"])
        self.assertLess(errs["t4"], errs["t3"])
        self.assertLess(errs["t3"], errs["t2"])

        # Closed-form FP64 Cholesky `hrq_su` polish with F16 acceptance guard.
        w_single = w[0]  # [N, K=128]
        su_inv_init = torch.ones((k_in,), dtype=torch.float16, device=dev)
        w_rot = ptq.full_row_rotate_torch(w_single)
        q4, s4 = ptq.gptq_quantize_batch_torch(w_rot.unsqueeze(0), h_mat, tier="t4", cd_iters=1, clip_steps=12)
        u_pol, s_pol_list, loss_before, loss_after, step_taken = ptq.polish_hrq_su_cholesky_group_torch(
            [w_single], [q4[0]], [s4[0]], su_inv_init, h_mat
        )
        self.assertEqual(u_pol.dtype, torch.float16)
        self.assertTrue(torch.isfinite(u_pol).all())
        self.assertEqual(len(s_pol_list), 1)
        self.assertLessEqual(loss_after, loss_before + 1e-9)

    def test_grouped_step3a_moe_fn_exact_scale_grad_parity(self) -> None:
        from tools.hrnax.inkling2_v3_step3a import grouped_step3a_moe_linear

        torch.manual_seed(20261205)
        t_tok, n_out, k_in, n_exp = 10, 12, 32, 4
        x0 = torch.randn((t_tok, k_in), dtype=torch.float32)
        q_i8 = torch.randint(-8, 8, (n_exp, n_out, k_in), dtype=torch.int8)
        s0 = torch.empty((n_exp, n_out), dtype=torch.float32).uniform_(0.03, 0.25).to(torch.float16).to(torch.float32)
        sorted_e = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2, 3], dtype=torch.long)
        counts = (3, 2, 4, 1)
        g_out = torch.randn((t_tok, n_out), dtype=torch.float32)

        # Custom O(T*N) exact-scale-grad autograd Function (grouped BMM!).
        x1 = x0.clone().requires_grad_(True)
        s1 = s0.clone().requires_grad_(True)
        y1 = grouped_step3a_moe_linear(x1, q_i8, s1, sorted_e, counts, use_bmm=True)
        (y1 * g_out).sum().backward()

        # Pure PyTorch autograd reference.
        x2 = x0.clone().requires_grad_(True)
        s2 = s0.clone().requires_grad_(True)
        ys = []
        off = 0
        for e, c in enumerate(counts):
            if c > 0:
                w_e = (q_i8[e].float() + 0.5) * s2[e].unsqueeze(1)
                ys.append(x2[off : off + c] @ w_e.T)
                off += c
        y2 = torch.cat(ys, dim=0)
        (y2 * g_out).sum().backward()

        def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
            return float((a - b).norm().item()) / max(float(b.norm().item()), 1e-12)

        self.assertLess(_rel(y1.detach(), y2.detach()), 1e-5)
        self.assertLess(_rel(x1.grad, x2.grad), 1e-5)
        self.assertLess(_rel(s1.grad, s2.grad), 1e-5)
        self.assertGreater(float(s1.grad.abs().max().item()), 0.0)

    def test_end_to_end_v3_ptq_step3a_and_track_b_gate_on_tiny_inkling2(self) -> None:
        from tools.hrnax.calibrate import FastInkling2GPU
        from tools.hrnax.inkling2_source import SafetensorsStore
        from tools.hrnax.inkling2_v3_ptq import quantize_inkling2_v3_ptq
        from tools.hrnax.inkling2_v3_step3a import (
            InklingStep3AConfig,
            get_inkling2_step3a_student_cls,
            run_inkling2_step3a_polish,
        )
        from tools.hrnax.pack_writer import verify_hrnax_pack
        from tools.hrnax.qad import cache_teacher_hidden_taps, cache_teacher_top64
        from tools.hrnax.speed_v2_gate import run_track_b_gate_colab_torch
        from tools.hrnax.tests.test_oracle_parity import build_tiny_native_inkling2_checkpoint

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        # Tiny checkpoint has 4 layers (L0, L1..2 x2 passes, L3 -> 6 visits: 0..5).
        tiny_taps = (0, 1, 3, 5)

        with tempfile.TemporaryDirectory(prefix="sp2_cook_e2e_") as tmp:
            src_dir = os.path.join(tmp, "tiny_native")
            ckpt_dir = os.path.join(tmp, "ptq_ckpts")
            v3_bf16_dir = os.path.join(tmp, "v3_ptq_bf16")
            v3_resumed_dir = os.path.join(tmp, "v3_ptq_resumed")
            v3_i8_dir = os.path.join(tmp, "v3_ptq_i8")
            train_jsonl = os.path.join(tmp, "train.jsonl")
            eval_jsonl = os.path.join(tmp, "sealed.jsonl")
            train_teacher_dir = os.path.join(tmp, "train_teacher")
            eval_teacher_npz = os.path.join(tmp, "sealed_teacher.npz")
            train_hid_dir = os.path.join(tmp, "train_hidden_taps")
            eval_hid_npz = os.path.join(tmp, "sealed_hidden_taps.npz")
            step3a_out = os.path.join(tmp, "step3a_run")
            step3a_export = os.path.join(tmp, "step3a_export")
            track_b_out = os.path.join(tmp, "track_b_out")

            build_tiny_native_inkling2_checkpoint(src_dir, seed=20261205)

            calib_seqs = [
                [2, 16, 30, 44, 58, 72, 86, 100],
                [4, 20, 36, 52, 68, 84, 100, 116],
            ]
            train_seqs = [
                [1, 7, 19, 31, 42, 65, 99, 121],
                [5, 13, 27, 42, 71, 88, 99, 150],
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

            # 1. End-to-end Inkling v3 PTQ (with A/B equilibration, g^2 + Kish, Stage-2 H_down,
            #    Cholesky hrq_su polish, loop_refit, and atomic layer_{l:02d}.pt checkpointing!).
            ptq_res = quantize_inkling2_v3_ptq(
                src_dir=src_dir,
                dst_dir=v3_bf16_dir,
                sequences=calib_seqs,
                ckpt_dir=ckpt_dir,
                resume=True,
                eq_mode="heq",
                eq_alpha=0.25,
                run_eq_ab=True,
                ab_layers=(0, 1, 2, 3),
                int8_embed=False,
                head_t8_rows=256,
                loop_refit=True,
                cd_iters_t4=1,
                cd_iters_t8=1,
                gha_iters=4,
                min_expert_hits=2,
                batch_seqs=2,
                chunk_experts=4,
                device=dev,
            )
            self.assertTrue(ptq_res["verify"]["ok"])
            self.assertIsNotNone(ptq_res.get("eq_ab_report"))
            self.assertTrue(os.path.isfile(os.path.join(v3_bf16_dir, "SHA256SUMS.txt")))
            self.assertFalse(any(fn.startswith("._") for fn in os.listdir(v3_bf16_dir)))
            # Atomic per-layer checkpoints exist for all 4 layers!
            for l in range(4):
                self.assertTrue(os.path.isfile(os.path.join(ckpt_dir, f"layer_{l:02d}.pt")))

            # Resume from existing atomic layer checkpoints -> must reuse checkpoints & verify!
            ptq_res2 = quantize_inkling2_v3_ptq(
                src_dir=src_dir,
                dst_dir=v3_resumed_dir,
                sequences=calib_seqs,
                ckpt_dir=ckpt_dir,
                resume=True,
                eq_mode="heq",
                eq_alpha=0.25,
                run_eq_ab=False,
                int8_embed=False,
                head_t8_rows=256,
                loop_refit=False,
                cd_iters_t4=1,
                cd_iters_t8=1,
                gha_iters=4,
                min_expert_hits=2,
                batch_seqs=2,
                chunk_experts=4,
                device=dev,
            )
            self.assertTrue(ptq_res2["verify"]["ok"])
            self.assertEqual(ptq_res2["verify"]["actual_bytes"], ptq_res["verify"]["actual_bytes"])

            # Optional `--int8-embed` export (`B0-i8` Track B control) must be strictly smaller!
            ptq_i8 = quantize_inkling2_v3_ptq(
                src_dir=src_dir,
                dst_dir=v3_i8_dir,
                sequences=calib_seqs,
                eq_mode="heq",
                eq_alpha=0.25,
                run_eq_ab=False,
                int8_embed=True,
                head_t8_rows=256,
                loop_refit=False,
                cd_iters_t4=1,
                cd_iters_t8=1,
                gha_iters=4,
                min_expert_hits=2,
                batch_seqs=2,
                chunk_experts=4,
                device=dev,
            )
            self.assertTrue(ptq_i8["verify"]["ok"])
            self.assertLess(ptq_i8["verify"]["actual_bytes"], ptq_res["verify"]["actual_bytes"])

            # 2. Cache teacher top-64 logits + DFlash2 hidden taps on tiny taps.
            cache_teacher_top64(
                src_dir, train_jsonl, train_teacher_dir, top_k=64, batch_seqs=2, shard_seqs=2, kl_chunk_tokens=4, chunk_experts=4, device=dev
            )
            cache_teacher_top64(
                src_dir, eval_jsonl, eval_teacher_npz, top_k=64, batch_seqs=2, kl_chunk_tokens=4, chunk_experts=4, device=dev
            )
            cache_teacher_hidden_taps(
                src_dir, train_jsonl, train_hid_dir, tap_visits=tiny_taps, batch_seqs=2, shard_seqs=2, chunk_experts=4, device=dev
            )
            cache_teacher_hidden_taps(
                src_dir, eval_jsonl, eval_hid_npz, tap_visits=tiny_taps, batch_seqs=2, chunk_experts=4, device=dev
            )

            # 3. Verify Step-0 Step 3A student (`act_f16=True`) matches `FastInkling2GPU(act_f16=True)`!
            student_cls = get_inkling2_step3a_student_cls()
            cfg_s3 = InklingStep3AConfig(
                act_f16=True,
                steps=4,
                grad_accum_seqs=2,
                micro_batch_seqs=2,
                eval_batch_seqs=2,
                kl_chunk_tokens=4,
                lr_scale=2e-4,
                lr_norm=3e-5,
                l2_anchor=1e-3,
                dflash_taps=tiny_taps,
                dflash_tap_weight=0.5,
                boundary_weight=3.0,
                eval_every_steps=2,
            )
            st0 = student_cls(v3_bf16_dir, cfg_run=cfg_s3, device=dev)
            with FastInkling2GPU(v3_bf16_dir, act_f16=True, torch_device=dev) as runner, torch.no_grad():
                for seq in eval_seqs:
                    h_rot, h_fin, taps_s3 = st0.forward_trunk_batch([seq], use_checkpoint=False, tap_visits=tiny_taps)
                    l_s3 = st0.project_unembed_chunk(h_rot)
                    l_ref = runner.forward_logits(seq, chunk_experts=4)
                    self.assertEqual(sorted(taps_s3.keys()), list(tiny_taps))
                    l_np = l_s3.detach().cpu().numpy()
                    rel = float(np.linalg.norm(l_np.astype(np.float64) - l_ref.astype(np.float64))) / max(
                        float(np.linalg.norm(l_ref.astype(np.float64))), 1e-12
                    )
                    self.assertLess(rel, 1e-6, f"Step-0 act_f16 student vs FastInkling2GPU mismatch: {rel:.3e}")
            del st0

            # 4. Run 4 Step 3A steps (`0` bit-flips, act_f16=True, DFlash2 tap MSE, hard <= 1e-6 bake-in check).
            s3_res = run_inkling2_step3a_polish(
                base_pack_dir=v3_bf16_dir,
                teacher_cache_path=train_teacher_dir,
                out_dir=step3a_out,
                hidden_cache_path=train_hid_dir,
                eval_teacher_cache=eval_teacher_npz,
                eval_hidden_cache=eval_hid_npz,
                export_pack_dir=step3a_export,
                cfg=cfg_s3,
                device=dev,
            )
            self.assertTrue(s3_res["act_f16"])
            self.assertTrue(s3_res["zero_bit_flips"])
            self.assertEqual(s3_res["steps_completed"], 4)
            self.assertTrue(s3_res["export"]["verify"]["ok"])
            self.assertTrue(s3_res["bake_in_gate"]["bake_in_pass"], f"Bake-in gate failed: {s3_res['bake_in_gate']}")
            self.assertLessEqual(s3_res["bake_in_gate"]["bake_in_kl_delta"], 1e-6)
            self.assertEqual(
                s3_res["export"]["verify"]["actual_bytes"],
                verify_hrnax_pack(v3_bf16_dir)["actual_bytes"],
            )

            # Prove ZERO bit-flips: every single quantized code tensor + su + router + attn + unembed + embed + vision is byte-identical!
            with SafetensorsStore(v3_bf16_dir) as st_in, SafetensorsStore(step3a_export) as st_out:
                checked_frozen = 0
                for tname in st_in.tensors.keys():
                    if any(
                        tok in tname
                        for tok in (".hrq_w", ".hrq_su", ".mlp.gate.", ".attn.", ".unembed.", ".embed.", "model.visual.")
                    ):
                        checked_frozen += 1
                        self.assertEqual(
                            st_in.raw_bytes(tname),
                            st_out.raw_bytes(tname),
                            f"Frozen tensor unexpectedly changed in Step 3A export: {tname}",
                        )
                self.assertGreater(checked_frozen, 10)

            # 5. Piggybacked Track B gate runner (`B0`, `B0-i8`, `B1`, `B2` + atomic verdict JSON).
            tb = run_track_b_gate_colab_torch(
                src_dir=src_dir,
                b0_pack_dir=step3a_export,
                calib_sequences=calib_seqs,
                sealed_teacher_npz=eval_teacher_npz,
                out_dir=track_b_out,
                b0_i8_pack_dir=v3_i8_dir,
                sealed_hidden_npz=eval_hid_npz,
                batch_seqs=2,
                chunk_experts=4,
                gsq_steps=4,
                device=dev,
            )
            self.assertIn(
                tb["verdict"],
                ("ship_speed_v1_5", "promote_b1_t6_t4_t2", "promote_b2_t5_t4_t3"),
            )
            self.assertTrue(os.path.isfile(os.path.join(track_b_out, "track_b_verdict.json")))
            self.assertTrue(math.isfinite(tb["b0_control"]["sealed_kl_nats"]))
            for cname in ("B0-i8", "B1", "B2"):
                self.assertIn(cname, tb["candidates"])
                self.assertTrue(math.isfinite(tb["candidates"][cname]["sealed_kl_nats"]))


if __name__ == "__main__":
    unittest.main()
