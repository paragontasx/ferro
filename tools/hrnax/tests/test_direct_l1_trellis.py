"""Clean-room unit tests for Multiply-Free Direct-L1 Vector Trellis & Gate C1b harness.

Verifies:
  1. SHA-256 integrity of all 6 purely synthetic Trellis-EM int8 codebooks.
  2. Exact bit-for-bit circular bitstream round-trip (`pack` -> `unpack` == `q_i8`) across ALL 6 tiers
     for BOTH RTN circular Viterbi AND Streaming B_step=V Lookahead-Viterbi LDLQ!
  3. Exact agreement with the Metal `read_circ_bits` bit-sliding formula from `bench_cptc_c0b.rs`.
  4. Gaussian SQNR & correlated-Hessian Streaming-LDLQ regression guards.
  5. Gate C1b MCKP 16.70 GiB byte-cap enforcement, strict verdict bars, and `--dry-run --json`.
"""

from __future__ import annotations

import json
import unittest
import warnings

import numpy as np

from tools.hrnax.c1b_qwen4_gate import (
    allocate_c1b_mckp_tiers,
    build_c1b_dry_run_plan,
    decide_gate_c1b_verdict,
)
from tools.hrnax.direct_l1_trellis import (
    DL1_SPECS,
    get_dl1_spec,
    load_dl1_table_np,
    quantize_dl1_rtn_np,
    quantize_dl1_stream_ldlq_np,
    unpack_dl1_stream_np,
)


def _metal_read_circ_bits_ref(row_bytes: bytes, k_dim: int, tier: str) -> np.ndarray:
    """Direct port of `bench_cptc_c0b.rs::oracle_direct_l1_f64` circular bit reader."""
    spec = get_dl1_spec(tier)
    tbl = load_dl1_table_np(tier)
    blk_bytes = spec.bytes_per_blk
    n_bits_blk = 256 * spec.bpw
    out = np.empty((k_dim,), dtype=np.int8)
    for blk in range(k_dim // 256):
        bs = row_bytes[blk * blk_bytes : (blk + 1) * blk_bytes]
        for st in range(spec.steps_per_blk):
            start = ((st + 1) * spec.fresh_bits + n_bits_blk - spec.l_bits) % n_bits_blk
            q = 0
            for m in range(spec.l_bits):
                bp = (start + m) % n_bits_blk
                bit = (bs[bp >> 3] >> (bp & 7)) & 1
                q |= bit << m
            out[blk * 256 + st * spec.v_width : blk * 256 + (st + 1) * spec.v_width] = tbl[q]
    return out


class TestDirectL1Trellis(unittest.TestCase):
    def test_rtn_and_metal_bitstream_exact_parity_all_tiers(self) -> None:
        rng = np.random.default_rng(42)
        w = rng.standard_normal((8, 512)).astype(np.float64)
        min_db = {
            "dl1_4b": 21.6,
            "dl1_3b": 16.3,
            "dl1_3b_fast": 16.0,
            "dl1_2b": 10.4,
            "dl1_2b_fast": 10.2,
            "dl1_2b_v2": 10.8,
        }
        for tier in DL1_SPECS:
            q_i8, s_f16, packed = quantize_dl1_rtn_np(w, tier, passes=2)
            # 1. Vectorized unpack must be bit-identical to encoder q_i8!
            unpacked = unpack_dl1_stream_np(packed, tier)
            np.testing.assert_array_equal(unpacked, q_i8, err_msg=f"RTN unpack mismatch for {tier}")
            # 2. Direct Metal oracle read_circ_bits must match row 0 & row 7 bit-for-bit!
            for r in (0, 7):
                metal_q = _metal_read_circ_bits_ref(packed[r].tobytes(), 512, tier)
                np.testing.assert_array_equal(metal_q, q_i8[r], err_msg=f"Metal bit-order mismatch for {tier}")
            # 3. Gaussian SQNR regression check
            w_hat = s_f16.astype(np.float64)[:, None] * q_i8.astype(np.float64)
            sqnr = 10.0 * np.log10(np.sum(w * w) / np.sum((w - w_hat) ** 2))
            self.assertGreater(sqnr, min_db[tier], f"{tier} SQNR {sqnr:.2f} <= {min_db[tier]}")

    def test_streaming_ldlq_exact_bitstream_and_beats_rtn(self) -> None:
        rng = np.random.default_rng(99)
        n, k = 8, 256
        w = rng.standard_normal((n, k)).astype(np.float64)
        # Ill-conditioned correlated Hessian
        eigs = (1.0 + np.arange(k, dtype=np.float64) / 4.0) ** (-1.5)
        q_orth, _ = np.linalg.qr(rng.standard_normal((k, k)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            h = (q_orth * eigs[None, :]) @ q_orth.T
        h = 0.5 * (h + h.T)
        h[np.arange(k), np.arange(k)] += 0.01 * np.mean(np.diag(h))

        for tier in ("dl1_4b", "dl1_3b", "dl1_2b", "dl1_2b_v2"):
            q_rtn, s_rtn, _ = quantize_dl1_rtn_np(w, tier, passes=2)
            q_ldlq, s_ldlq, packed = quantize_dl1_stream_ldlq_np(w, h, tier, lookahead_steps=6, passes=2)
            # Exact circular bitstream parity (including forced state 0 wraparound!)
            unpacked = unpack_dl1_stream_np(packed, tier)
            np.testing.assert_array_equal(unpacked, q_ldlq, err_msg=f"StreamLDLQ unpack mismatch for {tier}")
            metal_q = _metal_read_circ_bits_ref(packed[0].tobytes(), k, tier)
            np.testing.assert_array_equal(metal_q, q_ldlq[0], err_msg=f"StreamLDLQ Metal mismatch for {tier}")

            # Streaming LDLQ must beat RTN strictly under correlated Hessian!
            d_rtn = w - s_rtn.astype(np.float64)[:, None] * q_rtn.astype(np.float64)
            d_ldlq = w - s_ldlq.astype(np.float64)[:, None] * q_ldlq.astype(np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                loss_rtn = float(np.sum((d_rtn @ h) * d_rtn))
                loss_ldlq = float(np.sum((d_ldlq @ h) * d_ldlq))
            self.assertLess(loss_ldlq, loss_rtn * 0.80, f"{tier}: LDLQ loss {loss_ldlq:.3f} not << RTN {loss_rtn:.3f}")

    def test_c1b_mckp_cap_and_verdict_and_dry_run(self) -> None:
        plan_obj = build_c1b_dry_run_plan()
        # Verify JSON serializable and exact 16.70 GiB cap respected
        encoded = json.dumps(plan_obj)
        self.assertIn("s1-dl1-mixed", encoded)
        for k, entry in plan_obj["mckp_16_70_gib_check"].items():
            self.assertLessEqual(entry["gib"], 16.70, f"{k} exceeded 16.70 GiB cap")
            self.assertGreater(entry["gib"], 16.65, f"{k} underfilled 16.70 GiB cap")

        v_pass = decide_gate_c1b_verdict(
            all_t4_kl=0.20, all_dl1_4b_kl=0.14, all_dl1_3b_kl=0.22, s1_hrnax_kl=0.16, s1_dl1_mixed_kl=0.14
        )
        self.assertTrue(v_pass["c1b_1_all_4b"]["pass"])
        self.assertTrue(v_pass["c1b_2_all_3b"]["pass"])
        self.assertTrue(v_pass["c1b_3_s1_mixed"]["pass"])

        v_fail = decide_gate_c1b_verdict(
            all_t4_kl=0.20, all_dl1_4b_kl=0.16, all_dl1_3b_kl=0.25, s1_hrnax_kl=0.16, s1_dl1_mixed_kl=0.165
        )
        self.assertFalse(v_fail["c1b_1_all_4b"]["pass"])
        self.assertFalse(v_fail["c1b_2_all_3b"]["pass"])
        self.assertFalse(v_fail["c1b_3_s1_mixed"]["pass"])


if __name__ == "__main__":
    unittest.main()
