"""Unit tests for Track 3 Stage T3-0: fractional Direct-L1, dynamic SMEM CUDA source, blk-256 FP8, and GHA crest search."""

from __future__ import annotations

import unittest
from pathlib import Path

try:
    import numpy as np
    import torch

    from tools.hrnax.direct_l1_trellis import (
        DL1_SPECS,
        get_dl1_spec,
        pack_dl1_fresh_np,
        pack_dl1_fresh_torch,
        unpack_dl1_stream_np,
        unpack_dl1_stream_torch,
    )
    from tools.hrnax.gate_t3_local import (
        optimize_dl1_gha_crest_torch,
        quantize_dl1_blk256_fp8_np,
        quantize_fp8_e4m3_np,
        run_synthetic_gate,
        sqnr_stats_db,
    )
    from tools.hrnax.quant import full_row_rotate_torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional in bare system python check.sh
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "requires NumPy + PyTorch")
class TestGateT3Synth(unittest.TestCase):
    def test_fractional_specs_and_pack_torch_np_parity(self) -> None:
        expected = {
            "dl1_2.5b": (2, 12, 5, 128, 80, 2.5),
            "dl1_3.5b": (2, 12, 7, 32, 112, 3.5),
            "dl1_4.5b": (2, 12, 9, 8, 144, 4.5),
            "dl1_4.5b_l13": (2, 13, 9, 16, 144, 4.5),
        }
        rng = np.random.default_rng(7)
        for tier, (v, l_b, f_b, n_st, b_pb, bpw) in expected.items():
            s = get_dl1_spec(tier)
            self.assertEqual((s.v_width, s.l_bits, s.fresh_bits, s.n_states, s.bytes_per_blk), (v, l_b, f_b, n_st, b_pb))
            self.assertAlmostEqual(s.bpw, bpw)

        # Pack parity (NumPy == Torch) + unpack round-trip across ALL tiers (fresh_bits in {4,5,6,7,8,9})
        for tier, spec in DL1_SPECS.items():
            pf = rng.integers(0, spec.n_fresh, size=(4, 2, spec.steps_per_blk), dtype=np.int16)
            pk_np = pack_dl1_fresh_np(pf, tier)
            pk_th = pack_dl1_fresh_torch(torch.from_numpy(pf), tier).numpy()
            np.testing.assert_array_equal(pk_np, pk_th, err_msg=f"pack mismatch for {tier}")
            u_np = unpack_dl1_stream_np(pk_np, tier)
            u_th = unpack_dl1_stream_torch(torch.from_numpy(pk_th), tier).numpy()
            np.testing.assert_array_equal(u_np, u_th, err_msg=f"unpack mismatch for {tier}")

    def test_blk256_fp8_scale_helps_skewed_blocks(self) -> None:
        rng = np.random.default_rng(123)
        w = rng.standard_normal((8, 512)).astype(np.float64)
        w[:, 256:] *= 4.0
        wh, s_row, s_blk = quantize_dl1_blk256_fp8_np(w, "dl1_3.5b", passes=2)
        self.assertEqual(s_row.shape, (8,))
        self.assertEqual(s_blk.shape, (8, 2))
        np.testing.assert_allclose(s_blk, quantize_fp8_e4m3_np(s_blk), rtol=0, atol=1e-6)
        st = sqnr_stats_db(w, wh)
        self.assertGreater(st["mean_db"], 19.0)

    def test_gha_crest_preserves_magnitudes_and_lowers_crest(self) -> None:
        rng = np.random.default_rng(77)
        w = rng.standard_normal((8, 256)).astype(np.float32)
        w[:, ::16] *= 6.0
        w_t = torch.from_numpy(w)
        su0 = (1.0 + 0.25 * rng.random(256)).astype(np.float16)
        su0_t = torch.from_numpy(su0)
        su_gha = optimize_dl1_gha_crest_torch(w_t, su0_t, gha_iters=16, num_random=8, seed=77)
        # |su| preserved bit-for-bit
        np.testing.assert_array_equal(su0_t.abs().numpy(), su_gha.abs().numpy())

        r0 = full_row_rotate_torch(w_t / su0_t.float().unsqueeze(0))
        r1 = full_row_rotate_torch(w_t / su_gha.float().unsqueeze(0))
        c0 = float((r0.abs().amax(dim=-1) / torch.sqrt((r0 * r0).mean(dim=-1))).mean().item())
        c1 = float((r1.abs().amax(dim=-1) / torch.sqrt((r1 * r1).mean(dim=-1))).mean().item())
        self.assertLess(c1, c0)

    def test_cuda_source_dynamic_smem_and_f_bits(self) -> None:
        cuda_src = Path("tools/hrnax/direct_l1_cuda.py").read_text()
        self.assertNotIn("__shared__ int8_t s_tbl[8192]", cuda_src)
        self.assertNotIn("__shared__ float s_cn2[4096]", cuda_src)
        self.assertNotIn("(pf << 8)", cuda_src)
        self.assertIn("extern __shared__", cuda_src)
        self.assertIn("cudaFuncAttributeMaxDynamicSharedMemorySize", cuda_src)
        self.assertIn("int f_bits", cuda_src)

    def test_synthetic_gate_sqnr_bars(self) -> None:
        res = run_synthetic_gate(seed=42)
        t35 = res["tiers"]["dl1_3.5b"]
        t45 = res["tiers"]["dl1_4.5b"]
        t45_l13 = res["tiers"]["dl1_4.5b_l13"]
        t4_scalar = res["scalar"]["T4"]
        self.assertGreater(t35["rtn_n01"]["mean_db"], t4_scalar["rtn_n01"]["mean_db"])
        self.assertGreater(t45["rtn_n01"]["mean_db"], 24.5)
        self.assertGreater(t45_l13["rtn_n01"]["mean_db"], t45["rtn_n01"]["mean_db"])


if __name__ == "__main__":
    unittest.main()
