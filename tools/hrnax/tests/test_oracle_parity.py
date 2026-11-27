#!/usr/bin/env python3
"""Cross-language Rust (`crates/hrnax-ref`) <-> Python (`tools/hrnax/`) parity and
end-to-end synthetic Inkling 2 PTQ roundtrip CI suite (`PLAN-hrnax-H1.md` §2 H1.3).

Runs cleanly under BOTH:
  - Bare system Python 3.9 (`python3 -I tools/hrnax/tests/test_oracle_parity.py`):
    executes full Rust<->Python byte parity, f64 oracle parity, Inkling 2 Mini budget
    parity, and `py_compile` across all modules.
  - NumPy + `safetensors` Python (e.g. `tfpy312`): additionally runs vectorized NumPy
    parity, Gaussian clipping / GPTQ superiority checks, and the full real-safetensors
    synthetic Inkling 2 Mini `calibrate -> quantize -> verify-pack -> eval-kl` pipeline
    across all 4 modes (default per-row, `--t8-layers`, `--block-size 128`, `--int8-embed`).
  - PyTorch Python (when installed): additionally verifies PyTorch backend parity.
"""

from __future__ import annotations

import json
import math
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest

# Ensure repo root is importable even under `python3 -I`.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.hrnax import (  # noqa: E402
    DEFAULT_SIGN_SEED,
    decode_f16_le_py,
    dequant_row_i4_py,
    dequant_row_i8_py,
    encode_f16_le_py,
    full_row_inv_rotate_py,
    full_row_rotate_py,
    matmul_row_f64_py,
    pack_i4_le_py,
    pack_u2_le_py,
    quantize_row_i4_clipped_py,
    quantize_row_i4_py,
    quantize_row_i8_py,
    rms_hfull_f16_py,
    rms_hfull_py,
    row_mid_riser_scalar_py,
    tensor_signs_py,
    unpack_i4_le_py,
    unpack_u2_le_py,
)
from tools.hrnax.pack_writer import (  # noqa: E402
    build_quantization_config,
    compute_resident_budget,
    inkling2_mini_config_dict,
)

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

try:
    import safetensors

    HAS_SAFETENSORS = True
except ImportError:
    safetensors = None
    HAS_SAFETENSORS = False

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


def _load_rust_vectors() -> dict:
    env_path = os.environ.get("HRNAX_VECTORS_JSON")
    if env_path and os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            return json.load(f)
    bundled = os.path.join(REPO_ROOT, "hrnax_golden_vectors.json")
    if os.path.isfile(bundled):
        with open(bundled, "r", encoding="utf-8") as f:
            return json.load(f)
    cmd = ["cargo", "run", "--quiet", "-p", "hrnax-ref", "--example", "dump_vectors"]
    out = subprocess.check_output(cmd, cwd=REPO_ROOT)
    return json.loads(out.decode("utf-8"))


def _try_load_rust_vectors():
    try:
        return _load_rust_vectors()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------------------
# 1. Pure-Python stdlib <-> Rust `hrnax-ref` exact byte & f64 parity
# ---------------------------------------------------------------------------


class TestRustPythonOracleParity(unittest.TestCase):
    vectors: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.vectors = _load_rust_vectors()
        if cls.vectors.get("format") != "hrnax-v1-golden-vectors":
            raise AssertionError("unexpected golden vector format")

    def test_py_compile_all_modules(self) -> None:
        hrnax_dir = os.path.join(REPO_ROOT, "tools", "hrnax")
        checked = 0
        for root, _, files in os.walk(hrnax_dir):
            for fn in sorted(files):
                if fn.endswith(".py"):
                    py_compile.compile(os.path.join(root, fn), doraise=True)
                    checked += 1
        self.assertGreaterEqual(checked, 9)

    def test_splitmix64_tensor_signs_exact_match(self) -> None:
        self.assertEqual(self.vectors["default_sign_seed"], DEFAULT_SIGN_SEED)
        for case in self.vectors["sign_cases"]:
            signs = tensor_signs_py(case["name"], case["len"], case["seed"])
            neg_bits = bytes(1 if s < 0.0 else 0 for s in signs)
            self.assertEqual(neg_bits.hex(), case["neg_bits_hex"], case["name"])
            self.assertEqual(signs[:16], case["head_signs"], case["name"])

    def test_rotation_rms_hfull_and_packing_byte_exact(self) -> None:
        for case in self.vectors["k_cases"]:
            m, n, k = case["m"], case["n"], case["k"]
            eps = case["eps"]
            x = case["x"]
            rms_w = case["rms_w"]
            su_inv = case["su_inv"]
            w = case["w"]
            w_rot_rust = case["w_rot"]

            # Q and Q^T parity < 1e-12
            x_rot = full_row_rotate_py(x, k)
            x_rt = full_row_inv_rotate_py(x_rot, k)
            c_dir = row_mid_riser_scalar_py(x_rot, m, k)
            for a, b in zip(x_rot, case["x_rot_direct"]):
                self.assertLess(abs(a - b), 1e-12, f"K={k} full_row_rotate")
            for a, b in zip(x_rt, x):
                self.assertLess(abs(a - b), 1e-12, f"K={k} Q^T Q != I")
            for a, b in zip(c_dir, case["c_direct"]):
                self.assertLess(abs(a - b), 1e-12, f"K={k} c_direct")

            # rms_hfull f64 & F16 parity
            y_f64, c_f64 = rms_hfull_py(x, rms_w, su_inv, m, k, eps)
            for a, b in zip(y_f64, case["rms_hfull_y_f64"]):
                self.assertLess(abs(a - b), 1e-12, f"K={k} rms_hfull y_f64")
            for a, b in zip(c_f64, case["rms_hfull_c_f64"]):
                self.assertLess(abs(a - b), 1e-12, f"K={k} rms_hfull c_f64")

            y_f16_bytes, y_f16_f64, c_f16 = rms_hfull_f16_py(x, rms_w, su_inv, m, k, eps)
            self.assertEqual(y_f16_bytes.hex(), case["rms_hfull_y_f16_hex"], f"K={k} rms_hfull F16 bytes")
            for a, b in zip(c_f16, case["rms_hfull_c_f16"]):
                self.assertLess(abs(a - b), 1e-12, f"K={k} rms_hfull c_f16")

            # Weight rotation parity
            w_rot_py = full_row_rotate_py(w, k)
            for a, b in zip(w_rot_py, w_rot_rust):
                self.assertLess(abs(a - b), 1e-12, f"K={k} w_rot")

            # T8 exact byte parity on I8 and F16 scales + matmul f64 parity
            q8, s8 = quantize_row_i8_py(w_rot_rust, n, k)
            q8_bytes = bytes(q & 0xFF for q in q8)
            self.assertEqual(q8_bytes.hex(), case["t8"]["q_hex"], f"K={k} T8 I8 bytes")
            self.assertEqual(encode_f16_le_py(s8).hex(), case["t8"]["s_f16_hex"], f"K={k} T8 F16 scale bytes")
            self.assertEqual(decode_f16_le_py(bytes.fromhex(case["t8"]["s_f16_hex"])), s8)
            w8_deq = dequant_row_i8_py(q8, s8, n, k)
            for a, b in zip(w8_deq[:16], case["t8"]["dequant_head"]):
                self.assertLess(abs(a - b), 1e-12)
            y8 = matmul_row_f64_py(y_f16_f64, q8, s8, m, n, k)
            for a, b in zip(y8, case["t8"]["y_matmul_f64"]):
                self.assertLess(abs(a - b), 1e-12, f"K={k} T8 matmul_row_f64")

            # T4 exact byte parity on pack_i4_le + F16 scales + matmul f64 parity
            q4, s4 = quantize_row_i4_py(w_rot_rust, n, k)
            p4 = pack_i4_le_py(q4)
            self.assertEqual(p4.hex(), case["t4"]["packed_hex"], f"K={k} T4 pack_i4_le bytes")
            self.assertEqual(unpack_i4_le_py(p4), q4, f"K={k} unpack_i4_le roundtrip")
            self.assertEqual(encode_f16_le_py(s4).hex(), case["t4"]["s_f16_hex"], f"K={k} T4 F16 scale bytes")
            w4_deq = dequant_row_i4_py(p4, s4, n, k)
            for a, b in zip(w4_deq[:16], case["t4"]["dequant_head"]):
                self.assertLess(abs(a - b), 1e-12)
            y4 = matmul_row_f64_py(y_f16_f64, q4, s4, m, n, k)
            for a, b in zip(y4, case["t4"]["y_matmul_f64"]):
                self.assertLess(abs(a - b), 1e-12, f"K={k} T4 matmul_row_f64")

            # T4 optimal Hessian-weighted clipped parity (exact bytes!)
            c4 = case["t4_clipped"]
            q4c, s4c = quantize_row_i4_clipped_py(w_rot_rust, c4["h_diag"], n, k, c4["clip_steps"])
            self.assertEqual(pack_i4_le_py(q4c).hex(), c4["packed_hex"], f"K={k} T4 clipped bytes")
            self.assertEqual(encode_f16_le_py(s4c).hex(), c4["s_f16_hex"], f"K={k} T4 clipped scale bytes")
            y4c = matmul_row_f64_py(y_f16_f64, q4c, s4c, m, n, k)
            for a, b in zip(y4c, c4["y_matmul_f64"]):
                self.assertLess(abs(a - b), 1e-12, f"K={k} T4 clipped matmul_row_f64")

            # pack_u2_le exact byte parity
            p2 = pack_u2_le_py(case["u2_vals"])
            self.assertEqual(p2.hex(), case["u2_packed_hex"], f"K={k} pack_u2_le bytes")
            self.assertEqual(unpack_u2_le_py(p2), case["u2_vals"])

    def test_inkling2_mini_budget_exact_parity_with_rust(self) -> None:
        cfg = inkling2_mini_config_dict()
        rust_budgets = self.vectors["inkling2_mini_budgets"]

        py_def = compute_resident_budget(cfg)
        py_t8 = compute_resident_budget(cfg, t8_expert_layers=[20, 21, 22, 23])
        py_i8e = compute_resident_budget(cfg, int8_embed=True)

        self.assertEqual(py_def, rust_budgets["default"])
        self.assertEqual(py_t8, rust_budgets["t8_20_23"])
        self.assertEqual(py_i8e, rust_budgets["int8_embed"])

        # Default quantization_config JSON schema matches DESIGN-hrnax.md §3.3 exactly.
        qcfg = build_quantization_config()
        self.assertEqual(
            qcfg,
            {
                "quant_method": "hrnax",
                "format_version": 1,
                "scale_granularity": "per_row",
                "rotation": "h128_p_h128",
                "mid_riser": True,
                "act_dtype": "float16",
            },
        )

    def test_prep_tokens_offline_disjoint_and_colab_notebook_valid(self) -> None:
        from tools.hrnax import prep_tokens

        # 1. Verify offline `prep_tokens` produces strictly disjoint calib & eval JSONL splits.
        with tempfile.TemporaryDirectory(prefix="hrnax_prep_") as tmp:
            in_jsonl = os.path.join(tmp, "raw.jsonl")
            calib_out = os.path.join(tmp, "calib.jsonl")
            eval_out = os.path.join(tmp, "eval.jsonl")
            manifest_out = os.path.join(tmp, "manifest.json")
            with open(in_jsonl, "w", encoding="utf-8") as f:
                for i in range(20):
                    domain = ("prose", "math", "code", "chat")[i % 4]
                    body = " ".join(f"tok_{i}_{j}_{domain}" for j in range(40))
                    f.write(json.dumps({"domain": domain, "text": body}) + "\n")
                # Inject deliberate duplicates to verify dedup before split.
                dup_body = " ".join(f"tok_0_{j}_prose" for j in range(40))
                f.write(json.dumps({"domain": "prose", "text": dup_body}) + "\n")

            rc = prep_tokens.main(
                [
                    "--jsonl-input",
                    in_jsonl,
                    "--calib-out",
                    calib_out,
                    "--eval-out",
                    eval_out,
                    "--manifest-out",
                    manifest_out,
                    "--calib-seqs",
                    "10",
                    "--eval-seqs",
                    "6",
                    "--seq-len",
                    "32",
                    "--min-tokens",
                    "16",
                    "--allow-fallback-tokenizer",
                    "--fallback-vocab-size",
                    "500",
                ]
            )
            self.assertEqual(rc, 0)
            with open(calib_out, "r", encoding="utf-8") as f:
                calib_rows = [json.loads(ln) for ln in f if ln.strip()]
            with open(eval_out, "r", encoding="utf-8") as f:
                eval_rows = [json.loads(ln) for ln in f if ln.strip()]
            self.assertEqual(len(calib_rows), 10)
            self.assertEqual(len(eval_rows), 6)
            self.assertTrue(all(16 <= len(r["input_ids"]) <= 32 for r in calib_rows + eval_rows))
            calib_hashes = {r["sha256"] for r in calib_rows}
            eval_hashes = {r["sha256"] for r in eval_rows}
            self.assertTrue(calib_hashes.isdisjoint(eval_hashes))
            with open(manifest_out, "r", encoding="utf-8") as f:
                man = json.load(f)
            self.assertTrue(man["disjoint_verified"])

        # 1b. Verify Inkling chat_template reasoning_effort handling (no duplicate system header,
        # BatchEncoding/Mapping unwrapping, and exact manual render order before first non-system turn).
        from collections import UserDict

        m_qa = prep_tokens._make_messages({"prompt": "19*23?", "response": "437"})
        self.assertEqual(
            m_qa,
            [{"role": "user", "content": "19*23?"}, {"role": "assistant", "content": "437"}],
        )
        m_sys = prep_tokens._make_messages(
            {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]}
        )
        self.assertEqual(m_sys[0], {"role": "system", "content": "Be brief."})
        self.assertNotIn("Thinking effort level:", m_sys[0]["content"])

        adapter = prep_tokens._InklingTokenizerAdapter.__new__(prep_tokens._InklingTokenizerAdapter)
        adapter._hf_tok = None
        adapter._raw_tok = None
        adapter._template_str = None
        self.assertEqual(
            adapter._manual_inkling_render(m_qa, effort=0.0),
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>19*23?<|end_message|>"
            "<|message_model|><|content_text|>437<|end_message|>",
        )
        self.assertEqual(
            adapter._manual_inkling_render(m_sys, effort=0.5),
            "<|message_system|><|content_text|>Be brief.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0.5<|end_message|>"
            "<|message_user|><|content_text|>Hi<|end_message|>",
        )

        class _FakeBatchEncoding(UserDict):
            pass

        captured = {}

        class _FakeHFTok:
            def apply_chat_template(self, messages, **kwargs):
                captured["messages"] = messages
                captured["kwargs"] = kwargs
                return _FakeBatchEncoding({"input_ids": [11, 22, 33], "attention_mask": [1, 1, 1]})

            def encode(self, text, add_special_tokens=False):
                captured["fallback_text"] = text
                return [99, 100]

        adapter._hf_tok = _FakeHFTok()
        self.assertEqual(adapter.encode_messages(m_qa, effort=0.25), [11, 22, 33])
        self.assertEqual(captured["messages"], m_qa)
        self.assertEqual(
            captured["kwargs"],
            {"tokenize": True, "add_generation_prompt": False, "reasoning_effort": 0.25},
        )
        # Fallback path when apply_chat_template raises:
        class _FailingHFTok(_FakeHFTok):
            def apply_chat_template(self, messages, **kwargs):
                raise RuntimeError("boom")

        adapter._hf_tok = _FailingHFTok()
        self.assertEqual(adapter.encode_messages(m_qa, effort=0.0), [99, 100])
        self.assertIn("Thinking effort level: 0<|end_message|>", captured["fallback_text"])

        # 2. Verify Colab notebook is valid nbformat 4 JSON with non-empty code cells, `token=False`,
        # and exact Inkling canary chat_template usage (`add_generation_prompt=True`, `reasoning_effort=0.0`).
        nb_path = os.path.join(REPO_ROOT, "tools", "hrnax", "notebooks", "hrnax_H1_4_ptq_colab.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb["nbformat"], 4)
        self.assertIn("cells", nb)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        all_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
        self.assertIn("token=False", all_code)
        self.assertIn("TestTorchBackendParity", all_code)
        self.assertIn("--save-teacher-top64", all_code)
        cell6_src = "".join(next(c["source"] for c in code_cells if c.get("id") == "h14-cell6-code"))
        self.assertIn("add_generation_prompt=True", cell6_src)
        self.assertIn("reasoning_effort=0.0", cell6_src)
        self.assertNotIn("Thinking effort level:", cell6_src)
        self.assertIn('"input_ids" in prompt_ids', cell6_src)
        for c in code_cells:
            src = "".join(c.get("source", []))
            self.assertTrue(src.strip())
            # Strip IPython `!` shell magics before syntax-checking cell code.
            py_only = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("!"))
            compile(py_only, f"{nb_path}:{c.get('id', 'cell')}", "exec")


# ---------------------------------------------------------------------------
# Helper: build a real-safetensors tiny synthetic native Inkling 2 checkpoint
# ---------------------------------------------------------------------------


def _quantize_nvfp4_np(w_f32):
    """Encode float32 `[E, out, in]` into synthetic native NVFP4 (`w_u8`, `sc_u8`, `sc2_f32`)."""
    from tools.hrnax.inkling2_source import build_e2m1_lut_f32, build_e4m3_lut_f32

    e2m1_lut = build_e2m1_lut_f32()
    e4m3_lut = build_e4m3_lut_f32()
    # Positive non-NaN E4M3 codes `1..126` (avoiding 0x7f NaN).
    pos_codes = np.arange(1, 127, dtype=np.uint8)
    pos_vals = e4m3_lut[pos_codes]

    e_cnt, out_d, in_d = w_f32.shape
    assert in_d % 16 == 0
    groups = in_d // 16
    w_packed = np.empty((e_cnt, out_d, in_d // 2), dtype=np.uint8)
    sc_u8 = np.empty((e_cnt, out_d, groups), dtype=np.uint8)
    sc2_f32 = np.empty((e_cnt,), dtype=np.float32)

    for e in range(e_cnt):
        we = w_f32[e].astype(np.float32)
        amax = float(np.max(np.abs(we)))
        s2 = max(amax / (6.0 * 32.0), 1e-4)
        sc2_f32[e] = np.float32(s2)
        we_norm = we / s2
        wg = we_norm.reshape(out_d, groups, 16)
        blk_max = np.max(np.abs(wg), axis=-1)  # [out, groups]
        target_s = np.maximum(blk_max / 6.0, float(pos_vals[0]))
        idx = np.argmin(np.abs(pos_vals[None, None, :] - target_s[:, :, None]), axis=-1)
        sc_codes = pos_codes[idx]
        sc_u8[e] = sc_codes
        sc_eff = e4m3_lut[sc_codes]
        normed = wg / sc_eff[:, :, None]
        # Nearest OCP E2M1 code per element.
        nib = np.argmin(np.abs(e2m1_lut[None, None, None, :] - normed[:, :, :, None]), axis=-1).astype(
            np.uint8
        )
        nib = nib.reshape(out_d, in_d)
        w_packed[e] = (nib[:, 0::2] & 0x0F) | ((nib[:, 1::2] & 0x0F) << 4)
    return w_packed, sc_u8, sc2_f32


def _quantize_mxfp8_np(w_f32):
    """Encode float32 `[E, out, in]` into synthetic native MXFP8 (`w_e4m3_u8`, `sc_e8m0_u8`)."""
    from tools.hrnax.inkling2_source import build_e4m3_lut_f32

    e4m3_lut = build_e4m3_lut_f32()
    valid_codes = np.array([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=np.uint8)
    valid_vals = e4m3_lut[valid_codes]

    e_cnt, out_d, in_d = w_f32.shape
    assert in_d % 32 == 0
    groups = in_d // 32
    wg = w_f32.reshape(e_cnt, out_d, groups, 32).astype(np.float32)
    blk_max = np.max(np.abs(wg), axis=-1)
    # E8M0 exponent so max(|w| / 2^(e-127)) <= 240.
    raw_exp = np.ceil(np.log2(np.maximum(blk_max / 240.0, 2.0 ** -30))).astype(np.int32) + 127
    sc_u8 = np.clip(raw_exp, 1, 254).astype(np.uint8)
    sc_f32 = (2.0 ** (sc_u8.astype(np.int32) - 127)).astype(np.float32)
    normed = wg / sc_f32[..., None]
    idx = np.argmin(np.abs(valid_vals[None, None, None, None, :] - normed[..., None]), axis=-1)
    w_u8 = valid_codes[idx].reshape(e_cnt, out_d, in_d)
    return w_u8, sc_u8


def build_tiny_native_inkling2_checkpoint(out_dir: str, seed: int = 20261125) -> dict:
    """Create a real `.safetensors` synthetic Inkling 2 checkpoint with mixed NVFP4 & MXFP8 experts.

    Geometry:
      - 4 layers: 0 (sliding NVFP4), 1 (sliding looped NVFP4), 2 (full looped NVFP4), 3 (full MXFP8)
      - hidden = 256, inter = 128, 8 experts, top-2 routing, 4 Q heads x 64 / 2 KV heads x 64
      - vocab = 512, unpadded = 500, 1-layer BF16 vision tower, auxiliary tokenizer/template stubs.
    """
    from tools.hrnax.inkling2_source import f32_to_bf16_bytes_np
    from tools.hrnax.pack_writer import ShardedSafetensorsWriter

    rng = np.random.default_rng(seed)
    h = 256
    n_layers = 4
    vocab = 512
    unpadded = 500
    nq, nkv, hd = 4, 2, 64
    qw, kvw = nq * hd, nkv * hd
    d_rel, rel_ext, win, ks = 16, 16, 16, 4
    ne, topk, inter = 8, 2, 128
    core_start, core_end, passes, rank = 1, 3, 2, 16
    local_ids = [0, 1]  # layers 2 and 3 are full attention
    full_set = {2, 3}
    looped = core_end - core_start

    vh, vm, v_layers, v_heads = 128, 128, 1, 2
    v_patch, v_merge, v_proj, v_grid = 4, 2, 128, 2

    cfg = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 499,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 4096,
            "torch_dtype": "bfloat16",
            "hidden_size": h,
            "num_hidden_layers": n_layers,
            "vocab_size": vocab,
            "unpadded_vocab_size": unpadded,
            "num_attention_heads": nq,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "swa_head_dim": hd,
            "swa_num_attention_heads": nq,
            "swa_num_key_value_heads": nkv,
            "d_rel": d_rel,
            "rel_extent": rel_ext,
            "q_bias": False,
            "o_bias": False,
            "log_scaling_n_floor": 8,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "use_value_norm_no_gamma": True,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": local_ids,
            "sconv_kernel_size": ks,
            "final_logit_softcapping": 30.0,
            "sliding_window_size": win,
            "n_layers_per_attn_res_block": 2,
            "attn_res_normalize_values": True,
            "n_routed_experts": ne,
            "num_experts_per_tok": topk,
            "n_shared_experts": 0,
            "intermediate_size": inter,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 2.5,
            "use_gate_bias": True,
            "loop_config": {
                "core_start": core_start,
                "core_end": core_end,
                "num_passes": passes,
                "gate_rank": rank,
                "is_varloop": False,
            },
        },
        "vision_config": {
            "model_type": "inkling2_vision",
            "text_hidden_size": h,
            "temporal_patch_size": 2,
            "native_patch_size": v_patch,
            "adapter_merge_size": v_merge,
            "projection_hidden_dim": v_proj,
            "projector_bias": False,
            "hidden_size": vh,
            "num_hidden_layers": v_layers,
            "num_attention_heads": v_heads,
            "mlp_ratio": 1.0,
            "posemb_grid_size": v_grid,
            "layer_norm_eps": 1e-5,
        },
    }

    writer = ShardedSafetensorsWriter(out_dir, max_shard_bytes=8 * 1024 * 1024)

    def rand_w(shape, scale=None):
        fan_in = shape[-1] if shape else 1
        sc = (0.7 / math.sqrt(float(fan_in))) if scale is None else scale
        return rng.normal(0.0, sc, size=shape).astype(np.float32)

    def add_bf16(name: str, arr) -> None:
        writer.add_raw(name, "BF16", arr.shape, f32_to_bf16_bytes_np(arr))

    def add_f32(name: str, arr) -> None:
        writer.add_numpy(name, arr.astype(np.float32), "F32")

    llm = "model.llm"
    add_bf16(f"{llm}.embed.weight", rand_w((vocab, h), 0.15))
    add_bf16(f"{llm}.embed_norm.weight", (1.0 + 0.05 * rng.normal(size=(h,))).astype(np.float32))
    add_bf16(f"{llm}.norm.weight", (1.0 + 0.05 * rng.normal(size=(h,))).astype(np.float32))
    add_bf16(f"{llm}.unembed.weight", rand_w((vocab, h)))

    for n in range(n_layers - 1):
        sh = (3, h) if (n + 1) in full_set else (h,)
        add_f32(f"{llm}.attn_res.attn_queries.{n}", rand_w(sh, 0.05))
    for n in range(n_layers):
        add_f32(f"{llm}.attn_res.mlp_queries.{n}", rand_w((h,), 0.05))
    add_f32(f"{llm}.attn_res.output_query", rand_w((h,), 0.05))
    for q in ("queries", "kv_queries"):
        add_f32(f"{llm}.middle_cycle_cross_pass_{q}", rand_w((2 * looped, h), 0.05))

    for l in range(n_layers):
        p = f"{llm}.layers.{l}"
        a = f"{p}.attn"
        full = l in full_set
        for name, out_f, in_f in (
            ("wq_du", qw, h),
            ("wk_dv", kvw, h),
            ("wv_dv", kvw, h),
            ("wr_du", nq * d_rel, h),
            ("gate_attn", qw, h),
            ("wo_ud", h, qw),
        ):
            add_bf16(f"{a}.{name}.weight", rand_w((out_f, in_f)))

        add_bf16(f"{a}.attn_sink_proj.weight", rand_w((nq, h)))
        add_bf16(f"{a}.q_l2_clip.scale", (1.0 + 0.05 * rng.normal(size=(nq, hd))).astype(np.float32))
        add_bf16(f"{a}.rel_l2_clip.scale", (1.0 + 0.05 * rng.normal(size=(nq, d_rel))).astype(np.float32))
        add_bf16(f"{a}.rel_logits_proj.proj", rand_w((d_rel, rel_ext if full else win), 0.05))
        if full:
            for kv in ("k", "v"):
                add_bf16(f"{a}.{kv}_sconv.static_w", rand_w((ks, kvw), 0.1))
                add_bf16(f"{a}.{kv}_sconv.weight_proj", rand_w((nkv * ks, h), 0.05))
            for n in ("q", "k", "v"):
                add_bf16(f"{p}.{n}_input_norm.weight", (1.0 + 0.05 * rng.normal(size=(h,))).astype(np.float32))
        else:
            for kv in ("k", "v"):
                add_bf16(f"{a}.{kv}_sconv.weight", rand_w((kvw, 1, ks), 0.1))
            add_bf16(f"{p}.attn_norm.weight", (1.0 + 0.05 * rng.normal(size=(h,))).astype(np.float32))
        add_bf16(f"{p}.attn_sconv.weight", rand_w((h, 1, ks), 0.1))
        add_bf16(f"{p}.mlp_sconv.weight", rand_w((h, 1, ks), 0.1))
        add_bf16(f"{p}.mlp_norm.weight", (1.0 + 0.05 * rng.normal(size=(h,))).astype(np.float32))
        add_bf16(f"{p}.mlp.gate.weight", rand_w((ne, h), 0.2))
        add_f32(f"{p}.mlp.gate.bias", rand_w((ne,), 0.05))

        # Native experts: layers 0..2 NVFP4, layer 3 MXFP8 (matching real Mini's NVFP4 + MXFP8 split!).
        w13 = rand_w((ne, 2 * inter, h))
        w2 = rand_w((ne, h, inter))
        ep = f"{p}.mlp.experts"
        if l < 3:
            w13_q, w13_s, w13_s2 = _quantize_nvfp4_np(w13)
            w2_q, w2_s, w2_s2 = _quantize_nvfp4_np(w2)
            writer.add_numpy(f"{ep}.w13_weight", w13_q, "U8")
            writer.add_raw(f"{ep}.w13_weight_scale", "F8_E4M3", w13_s.shape, w13_s.tobytes())
            add_f32(f"{ep}.w13_weight_scale_2", w13_s2)
            writer.add_numpy(f"{ep}.w2_weight", w2_q, "U8")
            writer.add_raw(f"{ep}.w2_weight_scale", "F8_E4M3", w2_s.shape, w2_s.tobytes())
            add_f32(f"{ep}.w2_weight_scale_2", w2_s2)
        else:
            w13_q, w13_s = _quantize_mxfp8_np(w13)
            w2_q, w2_s = _quantize_mxfp8_np(w2)
            writer.add_raw(f"{ep}.w13_weight", "F8_E4M3", w13_q.shape, w13_q.tobytes())
            writer.add_numpy(f"{ep}.w13_weight_scale", w13_s, "U8")
            writer.add_raw(f"{ep}.w2_weight", "F8_E4M3", w2_q.shape, w2_q.tobytes())
            writer.add_numpy(f"{ep}.w2_weight_scale", w2_s, "U8")

        if core_start <= l < core_end:
            for g in ("attn", "k", "v", "mlp"):
                cp = f"{p}.controllers.{g}"
                add_bf16(f"{cp}.down_weight", rand_w((rank, 2 * h), 0.05))
                add_bf16(f"{cp}.forget_weight", rand_w((h, rank), 0.05))
                add_bf16(f"{cp}.gain_weight", rand_w((h, rank), 0.05))

    # Vision tower (BF16 untouched, HR-D5).
    vb = "model.visual.backbone"
    patch_in = 3 * v_patch * v_patch
    merged = v_merge * v_merge * vh
    add_bf16(f"{vb}.embeddings.class_embedding", rand_w((vh,), 0.05))
    add_bf16(f"{vb}.embeddings.cls_position_embedding", rand_w((vh,), 0.05))
    add_bf16(f"{vb}.embeddings.patch_embedding.weight", rand_w((vh, patch_in)))
    add_bf16(f"{vb}.embeddings.position_embedding", rand_w((v_grid * v_grid, vh), 0.05))
    add_bf16(f"{vb}.ln_pre.weight", np.ones((vh,), dtype=np.float32))
    add_bf16(f"{vb}.ln_pre.bias", np.zeros((vh,), dtype=np.float32))
    for i in range(v_layers):
        vp = f"{vb}.layers.{i}"
        for ln in ("ln_1", "ln_2"):
            add_bf16(f"{vp}.{ln}.weight", np.ones((vh,), dtype=np.float32))
            add_bf16(f"{vp}.{ln}.bias", np.zeros((vh,), dtype=np.float32))
        for ls in ("ls_1", "ls_2"):
            add_bf16(f"{vp}.{ls}.gamma", np.ones((vh,), dtype=np.float32))
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            add_bf16(f"{vp}.self_attn.{proj}.weight", rand_w((vh, vh)))
            add_bf16(f"{vp}.self_attn.{proj}.bias", np.zeros((vh,), dtype=np.float32))
        add_bf16(f"{vp}.mlp.c_fc.weight", rand_w((vm, vh)))
        add_bf16(f"{vp}.mlp.c_fc.bias", np.zeros((vm,), dtype=np.float32))
        add_bf16(f"{vp}.mlp.c_proj.weight", rand_w((vh, vm)))
        add_bf16(f"{vp}.mlp.c_proj.bias", np.zeros((vh,), dtype=np.float32))
    add_bf16("model.visual.proj_in.weight", rand_w((v_proj, merged)))
    add_bf16("model.visual.proj_out.weight", rand_w((h, v_proj)))

    writer.finalize()
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump({"version": "1.0", "synthetic": True}, f)
    with open(os.path.join(out_dir, "generation_config.json"), "w", encoding="utf-8") as f:
        json.dump({"do_sample": True, "temperature": 1.0, "eos_token_id": 499}, f)
    with open(os.path.join(out_dir, "chat_template.jinja"), "w", encoding="utf-8") as f:
        f.write("{{ messages }}")
    return cfg


# ---------------------------------------------------------------------------
# 2. Vectorized NumPy quantizer + end-to-end synthetic Inkling 2 PTQ pipeline
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestNumpyQuantizerAndSyntheticPipeline(unittest.TestCase):
    vectors = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.vectors = _try_load_rust_vectors()

    def test_numpy_vectorized_matches_rust_golden_vectors(self) -> None:
        if self.vectors is None:
            self.skipTest("cargo and HRNAX_VECTORS_JSON both unavailable")
        from tools.hrnax.quant import pack_i4_le_np, search_clipped_scales_np, unpack_i4_le_np
        from tools.hrnax.rotation import (
            full_row_inv_rotate_np,
            full_row_rotate_np,
            rms_hfull_np,
            row_mid_riser_scalar_np,
        )

        for case in self.vectors["k_cases"]:
            m, n, k = case["m"], case["n"], case["k"]
            x = np.asarray(case["x"], dtype=np.float64).reshape(m, k)
            rms_w = np.asarray(case["rms_w"], dtype=np.float64)
            su_inv = np.asarray(case["su_inv"], dtype=np.float64)
            w_rot = np.asarray(case["w_rot"], dtype=np.float64).reshape(n, k)

            x_rot = full_row_rotate_np(x)
            x_rt = full_row_inv_rotate_np(x_rot)
            self.assertLess(
                float(np.max(np.abs(x_rot.reshape(-1) - np.asarray(case["x_rot_direct"])))),
                1e-12,
            )
            self.assertLess(float(np.max(np.abs(x_rt - x))), 1e-12)
            c_np = row_mid_riser_scalar_np(x_rot)
            self.assertLess(float(np.max(np.abs(c_np - np.asarray(case["c_direct"])))), 1e-12)

            y_f16, c_f16 = rms_hfull_np(x, rms_w, su_inv, eps=case["eps"], out_f16=True)
            self.assertEqual(y_f16.tobytes().hex(), case["rms_hfull_y_f16_hex"], f"K={k} np rms_hfull F16")
            self.assertLess(float(np.max(np.abs(c_f16 - np.asarray(case["rms_hfull_c_f16"])))), 1e-12)

            c4 = case["t4_clipped"]
            h_diag = np.asarray(c4["h_diag"], dtype=np.float64)
            s_np = search_clipped_scales_np(
                w_rot, bits=4, h_diag=h_diag, block_size=None, clip_min=0.65, clip_steps=c4["clip_steps"]
            )
            self.assertEqual(s_np.tobytes().hex(), c4["s_f16_hex"], f"K={k} np clipped F16 scales")
            q_np = np.clip(np.floor(w_rot / s_np.astype(np.float64)[:, None]), -8, 7).astype(np.int8)
            p_np = pack_i4_le_np(q_np)
            self.assertEqual(p_np.tobytes().hex(), c4["packed_hex"], f"K={k} np clipped pack_i4_le")
            self.assertTrue(np.array_equal(unpack_i4_le_np(p_np), q_np))

    def test_clipping_beats_naive_max_abs_and_gptq_beats_rtn(self) -> None:
        from tools.hrnax.quant import (
            dequant_hrnax_np,
            quantize_linear_hrnax_np,
            search_clipped_scales_np,
        )
        from tools.hrnax.rotation import full_row_rotate_np

        rng = np.random.default_rng(777)
        # 1. Optimal Gaussian clipping > 1 dB better than naive max-abs on K=2304 rotated rows.
        n, k = 32, 2304
        w = rng.normal(0.0, 0.05, size=(n, k))
        w_rot = full_row_rotate_np(w)
        s_naive = (np.max(np.abs(w_rot), axis=1) / 7.5).astype(np.float32).astype(np.float16)
        q_naive = np.clip(np.floor(w_rot / s_naive.astype(np.float64)[:, None]), -8, 7).astype(np.int8)
        w_naive = s_naive.astype(np.float64)[:, None] * (q_naive.astype(np.float64) + 0.5)

        s_clip = search_clipped_scales_np(w_rot, bits=4, clip_steps=36)
        q_clip = np.clip(np.floor(w_rot / s_clip.astype(np.float64)[:, None]), -8, 7).astype(np.int8)
        w_clip = s_clip.astype(np.float64)[:, None] * (q_clip.astype(np.float64) + 0.5)

        mse_naive = float(np.mean((w_rot - w_naive) ** 2))
        mse_clip = float(np.mean((w_rot - w_clip) ** 2))
        gain_db = 10.0 * math.log10(mse_naive / mse_clip)
        self.assertGreater(gain_db, 1.0, f"clipping gain too small: {gain_db:.3f} dB")

        # 2. GPTQ strictly beats RTN on a strongly correlated synthetic Hessian H = X^T X.
        k_small, n_small = 256, 32
        # Low-rank + noise activations create strong cross-column correlations.
        latents = rng.normal(0.0, 1.0, size=(512, 32))
        proj = rng.normal(0.0, 1.0, size=(32, k_small))
        x_corr = latents @ proj + 0.1 * rng.normal(0.0, 1.0, size=(512, k_small))
        h_mat = (x_corr.T @ x_corr) / float(x_corr.shape[0])
        w_mat = rng.normal(0.0, 0.08, size=(n_small, k_small))
        su_inv = np.ones(k_small, dtype=np.float16)

        res_rtn = quantize_linear_hrnax_np(w_mat, su_inv, h_raw=h_mat, bits=4, use_gptq=False)
        res_gptq = quantize_linear_hrnax_np(w_mat, su_inv, h_raw=h_mat, bits=4, use_gptq=True)

        x_rot = full_row_rotate_np(x_corr)
        y_ref = x_corr @ w_mat.T
        y_rtn = x_rot @ dequant_hrnax_np(res_rtn["hrq_w"], res_rtn["hrq_s"], bits=4).T
        y_gptq = x_rot @ dequant_hrnax_np(res_gptq["hrq_w"], res_gptq["hrq_s"], bits=4).T
        err_rtn = float(np.mean((y_ref - y_rtn) ** 2))
        err_gptq = float(np.mean((y_ref - y_gptq) ** 2))
        self.assertLess(
            err_gptq,
            err_rtn * 0.85,
            f"expected GPTQ to beat RTN clearly: err_gptq={err_gptq:.6e} vs err_rtn={err_rtn:.6e}",
        )

    def test_synthetic_inkling2_full_cli_pipeline_all_modes(self) -> None:
        from tools.hrnax import cli
        from tools.hrnax.eval_kl import eval_canary_greedy
        from tools.hrnax.inkling2_source import SafetensorsStore
        from tools.hrnax.pack_writer import verify_hrnax_pack

        with tempfile.TemporaryDirectory(prefix="hrnax_h1_test_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            build_tiny_native_inkling2_checkpoint(src_dir)

            # Verify safetensors library can open our written native shards if installed.
            if HAS_SAFETENSORS:
                shard_path = os.path.join(src_dir, "model-00001-of-00001.safetensors")
                with safetensors.safe_open(shard_path, framework="numpy") as sf:
                    self.assertIn("model.llm.layers.0.mlp.experts.w13_weight", sf.keys())

            # Write deterministic calib & disjoint eval JSONL files.
            calib_jsonl = os.path.join(tmp, "calib.jsonl")
            eval_jsonl = os.path.join(tmp, "eval.jsonl")
            with open(calib_jsonl, "w", encoding="utf-8") as f:
                for i in range(6):
                    ids = [(i * 37 + j * 13) % 490 for j in range(12)]
                    f.write(json.dumps({"input_ids": ids}) + "\n")
            with open(eval_jsonl, "w", encoding="utf-8") as f:
                for i in range(3):
                    ids = [(300 + i * 29 + j * 17) % 490 for j in range(10)]
                    f.write(json.dumps({"input_ids": ids}) + "\n")

            modes = [
                ("default_per_row", ["--max-shard-gb", "0.002"]),
                ("t8_layer3", ["--t8-layers", "3"]),
                ("block_128", ["--block-size", "128"]),
                ("int8_embed", ["--int8-embed"]),
            ]
            eval_by_mode = {}
            for label, extra in modes:
                dst_dir = os.path.join(tmp, f"pack_{label}")
                q_json = os.path.join(tmp, f"q_{label}.json")
                e_json = os.path.join(tmp, f"e_{label}.json")

                rc_q = cli.main(
                    [
                        "quantize",
                        "--src",
                        src_dir,
                        "--dst",
                        dst_dir,
                        "--calib-tokens",
                        calib_jsonl,
                        "--calib-seqs",
                        "6",
                        "--seq-len",
                        "12",
                        "--batch-seqs",
                        "3",
                        "--clip-steps",
                        "12",
                        "--chunk-experts",
                        "4",
                        "--min-expert-hits",
                        "4",
                        "--backend",
                        "numpy",
                        "--json-out",
                        q_json,
                        *extra,
                    ]
                )
                self.assertEqual(rc_q, 0, f"quantize failed for {label}")
                rc_v = cli.main(["verify-pack", "--pack", dst_dir])
                self.assertEqual(rc_v, 0, f"verify-pack failed for {label}")

                ver = verify_hrnax_pack(dst_dir)
                self.assertTrue(ver["ok"], f"verify_hrnax_pack failed for {label}: {ver}")
                self.assertEqual(ver["missing"], [])
                self.assertEqual(ver["unexpected"], [])
                self.assertEqual(ver["mismatches"], [])
                self.assertTrue(os.path.isfile(os.path.join(dst_dir, "tokenizer.json")))
                self.assertTrue(os.path.isfile(os.path.join(dst_dir, "chat_template.jinja")))

                if label == "default_per_row":
                    # Small max-shard-gb forces genuine multi-shard output!
                    with open(os.path.join(dst_dir, "model.safetensors.index.json")) as f:
                        idx = json.load(f)
                    self.assertGreaterEqual(len(set(idx["weight_map"].values())), 2)
                    # Verify real safetensors library reads an HR-NAX shard cleanly.
                    if HAS_SAFETENSORS:
                        first_shard = sorted(set(idx["weight_map"].values()))[0]
                        with safetensors.safe_open(
                            os.path.join(dst_dir, first_shard), framework="numpy"
                        ) as sf:
                            self.assertGreater(len(list(sf.keys())), 0)

                # Reload parity check against pure-Python `hrnax-ref` oracle for one T4/T8 expert!
                with SafetensorsStore(dst_dir) as st:
                    ep = "model.llm.layers.0.mlp.experts"
                    w_raw = st.load_raw_np(f"{ep}.gate_up.hrq_w")[0]  # [256, 128] U8
                    s_raw = st.load_raw_np(f"{ep}.gate_up.hrq_s")[0]  # [256] or [256, 2] F16
                    if label != "block_128":
                        py_deq = dequant_row_i4_py(
                            w_raw.tobytes(),
                            s_raw.astype(np.float64).tolist(),
                            w_raw.shape[0],
                            w_raw.shape[1] * 2,
                        )
                        from tools.hrnax.quant import dequant_hrnax_np

                        np_deq = dequant_hrnax_np(w_raw, s_raw, bits=4).reshape(-1)
                        self.assertLess(float(np.max(np.abs(np_deq - np.asarray(py_deq)))), 1e-12)

                extra_eval = []
                teacher_npz = os.path.join(tmp, f"teacher_top64_{label}.npz")
                if label == "default_per_row":
                    extra_eval = ["--save-teacher-top64", teacher_npz]

                rc_e = cli.main(
                    [
                        "eval-kl",
                        "--src",
                        src_dir,
                        "--pack",
                        dst_dir,
                        "--eval-tokens",
                        eval_jsonl,
                        "--eval-seqs",
                        "3",
                        "--seq-len",
                        "10",
                        "--batch-seqs",
                        "2",
                        "--chunk-experts",
                        "4",
                        "--json-out",
                        e_json,
                        *extra_eval,
                    ]
                )
                self.assertEqual(rc_e, 0, f"eval-kl failed for {label}")
                with open(e_json, "r", encoding="utf-8") as f:
                    ev = json.load(f)
                eval_by_mode[label] = ev
                kl = ev["whole_model_kl"]
                self.assertTrue(math.isfinite(kl["mean_kl_nats"]))
                self.assertGreaterEqual(kl["mean_kl_nats"], 0.0)
                self.assertIn("nvfp4", ev["per_expert"]["by_source_format"])
                self.assertIn("mxfp8", ev["per_expert"]["by_source_format"])

                if label == "default_per_row":
                    # Verify saved teacher top-64 .npz cache has exact shapes, finite log-probs & valid tail mass.
                    self.assertTrue(os.path.isfile(teacher_npz))
                    with np.load(teacher_npz) as z:
                        self.assertEqual(z["top_ids"].shape, (30, 64))
                        self.assertEqual(z["top_logprobs"].shape, (30, 64))
                        self.assertEqual(z["tail_mass"].shape, (30,))
                        self.assertEqual(z["seq_lens"].tolist(), [10, 10, 10])
                        self.assertEqual(z["input_ids"].shape, (30,))
                        self.assertTrue(np.all(np.isfinite(z["top_logprobs"])))
                        self.assertTrue(np.all(z["top_logprobs"] <= 0.0))
                        self.assertTrue(np.all((z["tail_mass"] >= 0.0) & (z["tail_mass"] <= 1.0)))
                    # Canary greedy decode smoke check on default pack.
                    toks = eval_canary_greedy(dst_dir, [1, 2, 3, 4], max_new_tokens=3)
                    self.assertEqual(len(toks), 3)
                    self.assertTrue(all(0 <= t < 500 for t in toks))

            # Promoting layer 3 (MXFP8) from T4 -> T8 MUST sharply cut layer 3 expert error!
            err_l3_t4 = eval_by_mode["default_per_row"]["per_expert"]["layers"]["3"]["median_rel_rms"]
            err_l3_t8 = eval_by_mode["t8_layer3"]["per_expert"]["layers"]["3"]["median_rel_rms"]
            self.assertLess(
                err_l3_t8,
                err_l3_t4 * 0.25,
                f"expected T8 layer 3 error ({err_l3_t8:.4e}) << T4 ({err_l3_t4:.4e})",
            )

            # inspect-budget CLI smoke check.
            self.assertEqual(cli.main(["inspect-budget", "--config", src_dir, "--json"]), 0)

    def test_batched_forward_calibration_and_diag_hessian_fallback(self) -> None:
        from unittest import mock

        from tools.hrnax import cli
        from tools.hrnax.calibrate import Inkling2ForwardNP, calibrate_checkpoint_np
        from tools.hrnax.pack_writer import quantize_inkling2_to_hrnax

        with tempfile.TemporaryDirectory(prefix="hrnax_h1_batch_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            pack_dir = os.path.join(tmp, "hrnax_pack")
            build_tiny_native_inkling2_checkpoint(src_dir, seed=9911)

            # 5 variable-length sequences to stress macro-batch slicing & causal isolation.
            var_seqs = [
                [1, 17, 42, 99, 203],
                [5, 8, 13, 21, 34, 55, 89],
                [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                [401, 312, 223, 134, 45, 6],
                [7, 14, 28, 56, 112, 224, 448, 301, 150],
            ]

            # 1. Native checkpoint: batched (`batch_seqs=2`) == single-sequence (`< 1e-5`).
            with Inkling2ForwardNP(src_dir, act_f16=False) as runner:
                single_native = [runner.forward_logits(s, chunk_experts=4) for s in var_seqs]
                batched_native = []
                for b0 in range(0, len(var_seqs), 2):
                    batched_native.extend(
                        runner.forward_logits_batch(var_seqs[b0 : b0 + 2], chunk_experts=4)
                    )
            self.assertEqual(len(single_native), len(batched_native))
            for idx, (a, b) in enumerate(zip(single_native, batched_native)):
                self.assertEqual(a.shape, b.shape)
                self.assertLess(
                    float(np.max(np.abs(a - b))),
                    1e-5,
                    f"native seq {idx} batched vs single mismatch",
                )

            # 2. Calibration: `batch_seqs=2` matches `batch_seqs=1` with exact `expert_hits` & `< 1e-5` rel err.
            cal1 = calibrate_checkpoint_np(
                src_dir, var_seqs, min_expert_hits=4, batch_seqs=1, chunk_experts=4
            )
            cal2 = calibrate_checkpoint_np(
                src_dir, var_seqs, min_expert_hits=4, batch_seqs=2, chunk_experts=4
            )

            def assert_rel_close(a, b, label: str) -> None:
                diff = np.linalg.norm(a - b)
                ref = max(float(np.linalg.norm(a)), 1e-12)
                self.assertLess(float(diff) / ref, 1e-5, f"{label}: rel_err={float(diff)/ref:.3e}")

            assert_rel_close(cal1.unembed_h, cal2.unembed_h, "unembed_h")
            for l in range(4):
                s1, s2 = cal1.layers[l], cal2.layers[l]
                self.assertTrue(
                    np.array_equal(s1.expert_hits, s2.expert_hits),
                    f"layer {l} expert_hits mismatch: {s1.expert_hits} vs {s2.expert_hits}",
                )
                for grp in s1.attn_h:
                    assert_rel_close(s1.attn_h[grp], s2.attn_h[grp], f"L{l}.attn_h.{grp}")
                assert_rel_close(s1.wo_h, s2.wo_h, f"L{l}.wo_h")
                assert_rel_close(s1.gu_layer_h, s2.gu_layer_h, f"L{l}.gu_layer_h")
                assert_rel_close(s1.down_expert_h, s2.down_expert_h, f"L{l}.down_expert_h")
                assert_rel_close(s1.gu_expert_sq, s2.gu_expert_sq, f"L{l}.gu_expert_sq")

            # 3. Quantize to HR-NAX and verify batched (`batch_seqs=2`) == single-sequence (`< 1e-5`).
            quantize_inkling2_to_hrnax(
                src_dir,
                pack_dir,
                calib=cal2,
                chunk_experts=4,
                min_expert_hits=4,
                clip_steps=10,
                backend="numpy",
            )
            with Inkling2ForwardNP(pack_dir, act_f16=True) as runner:
                single_q = [runner.forward_logits(s, chunk_experts=4) for s in var_seqs]
                batched_q = []
                for b0 in range(0, len(var_seqs), 2):
                    batched_q.extend(
                        runner.forward_logits_batch(var_seqs[b0 : b0 + 2], chunk_experts=4)
                    )
            for idx, (a, b) in enumerate(zip(single_q, batched_q)):
                self.assertEqual(a.shape, b.shape)
                self.assertLess(
                    float(np.max(np.abs(a - b))),
                    1e-5,
                    f"hrnax seq {idx} batched vs single mismatch",
                )

            # 4. `gu_expert_sq` diagonal-rescaled PSD fallback (`per_expert_gu_hessian=False`).
            cal_diag = calibrate_checkpoint_np(
                src_dir,
                var_seqs,
                per_expert_gu_hessian=False,
                min_expert_hits=4,
                batch_seqs=2,
                chunk_experts=4,
            )
            self.assertEqual(cal_diag.coverage["gu_hessian_mode"], "diag_rescaled_psd")
            checked_ge = False
            for l in range(4):
                st = cal_diag.layers[l]
                self.assertIsNone(st.gu_expert_h)
                self.assertIsNotNone(st.gu_expert_sq)
                h_layer = st.gu_layer_h / float(max(st.gu_layer_tokens, 1))
                h_layer = 0.5 * (h_layer + h_layer.T)
                layer_var = np.maximum(np.diag(h_layer), 1e-12)
                for e in range(8):
                    hits = int(st.expert_hits[e])
                    h_eff = cal_diag.effective_gu_hessian(l, e, min_expert_hits=4)
                    # Symmetric & PSD
                    self.assertLess(float(np.max(np.abs(h_eff - h_eff.T))), 1e-12)
                    min_eig = float(np.min(np.linalg.eigvalsh(h_eff)))
                    self.assertGreaterEqual(min_eig, -1e-10, f"L{l}.E{e} non-PSD min_eig={min_eig}")
                    if hits == 0:
                        self.assertLess(float(np.max(np.abs(h_eff - h_layer))), 1e-12)
                    else:
                        exp_var = np.maximum(st.gu_expert_sq[e] / float(hits), 1e-12)
                        raw_ratio = np.clip(np.sqrt(exp_var / layer_var), 0.25, 4.0)
                        if hits >= 4:
                            checked_ge = True
                            want_diag = np.diag(h_layer) * (raw_ratio ** 2)
                            self.assertLess(
                                float(np.max(np.abs(np.diag(h_eff) - want_diag))),
                                1e-10,
                            )
                        else:
                            w = float(hits) / 4.0
                            s_e = w * raw_ratio + (1.0 - w) * 1.0
                            want_diag = np.diag(h_layer) * (s_e ** 2)
                            self.assertLess(
                                float(np.max(np.abs(np.diag(h_eff) - want_diag))),
                                1e-10,
                            )
            self.assertTrue(checked_ge, "expected at least one expert with hits >= 4")

            # Verify shrinkage behaves smoothly for a synthetic partial-hit expert (`hits=2 < 4`).
            st0 = cal_diag.layers[0]
            st0.expert_hits[0] = 2
            st0.gu_expert_sq[0] = 2.0 * (4.0 * np.maximum(np.diag(st0.gu_layer_h / st0.gu_layer_tokens), 1e-12))
            h_shrunk = cal_diag.effective_gu_hessian(0, 0, min_expert_hits=4)
            # raw_ratio = sqrt(4) = 2.0; w = 2/4 = 0.5 -> s_e = 1.5 -> diag = 2.25 * layer_diag
            h_l0 = 0.5 * (st0.gu_layer_h + st0.gu_layer_h.T) / float(st0.gu_layer_tokens)
            self.assertLess(float(np.max(np.abs(np.diag(h_shrunk) - 2.25 * np.diag(h_l0)))), 1e-10)

            # 5. Verify `cmd_quantize` routes `--backend auto` through `_resolve_torch_device` -> `calibrate_checkpoint_torch`.
            calls = {}

            def fake_calib_torch(src, seqs, **kwargs):
                calls["calib_torch"] = kwargs
                return cal2

            def fake_quantize(*args, **kwargs):
                calls["quantize"] = kwargs
                return {
                    "dst_dir": pack_dir,
                    "backend": "torch",
                    "quantization_config": {},
                    "shards": {"shards": ["model-00001-of-00001.safetensors"]},
                    "copied_aux": [],
                    "budget": {
                        "tensor_count": 0,
                        "attention_bytes": 0,
                        "experts_bytes": 0,
                        "head_bytes": 0,
                        "embed_bytes": 0,
                        "plain_text_bytes": 0,
                        "vision_bytes": 0,
                        "total_bytes": 0,
                    },
                }

            with mock.patch.object(cli, "_resolve_torch_device", return_value="cuda") as m_res, mock.patch.object(
                cli, "calibrate_checkpoint_torch", side_effect=fake_calib_torch
            ), mock.patch.object(cli, "quantize_inkling2_to_hrnax", side_effect=fake_quantize), mock.patch.object(
                cli, "verify_hrnax_pack", return_value={"ok": True, "missing": [], "unexpected": [], "mismatches": []}
            ):
                rc = cli.main(
                    [
                        "quantize",
                        "--src",
                        src_dir,
                        "--dst",
                        pack_dir,
                        "--calib-seqs",
                        "2",
                        "--seq-len",
                        "6",
                        "--batch-seqs",
                        "3",
                        "--backend",
                        "auto",
                    ]
                )
            self.assertEqual(rc, 0)
            m_res.assert_called_once_with("auto", "cuda")
            self.assertEqual(calls["calib_torch"]["device"], "cuda")
            self.assertEqual(calls["calib_torch"]["batch_seqs"], 3)
            self.assertEqual(calls["quantize"]["device"], "cuda")

            # 6. Verify streaming `eval_per_expert_routed_error` matches direct buffered calculation to `< 1e-6`.
            from tools.hrnax.calibrate import (
                _apply_hrnax_linear_np,
                _apply_hrnax_pre_rotated_np,
                _sigmoid_np,
                _softcap_np,
            )
            from tools.hrnax.eval_kl import eval_per_expert_routed_error
            from tools.hrnax.inkling2_source import SafetensorsStore, dequantize_native_expert_chunk_np
            from tools.hrnax.rotation import full_row_rotate_np

            stream_rep = eval_per_expert_routed_error(
                src_dir, pack_dir, var_seqs, chunk_experts=4, batch_seqs=2
            )
            buffered: dict = {l: {} for l in range(4)}

            def _collect_hook(layer: int, hn, top_ids, _top_wts) -> None:
                for t in range(top_ids.shape[0]):
                    for k_i in range(top_ids.shape[1]):
                        buffered[layer].setdefault(int(top_ids[t, k_i]), []).append(hn[t].copy())

            with Inkling2ForwardNP(src_dir, act_f16=False) as r_src:
                for s in var_seqs:
                    r_src.forward_logits(s, expert_hook=_collect_hook, chunk_experts=4)

            with SafetensorsStore(src_dir) as s_src, SafetensorsStore(pack_dir) as s_pk:
                for l in range(4):
                    w13_all = dequantize_native_expert_chunk_np(s_src, l, "w13", 0, 8, 256, 128)
                    w2_all = dequantize_native_expert_chunk_np(s_src, l, "w2", 0, 8, 256, 128)
                    ep = f"model.llm.layers.{l}.mlp.experts"
                    gu_w = s_pk.load_raw_np(f"{ep}.gate_up.hrq_w")
                    gu_s = s_pk.load_raw_np(f"{ep}.gate_up.hrq_s")
                    gu_su = s_pk.load_raw_np(f"{ep}.gate_up.hrq_su")
                    dn_w = s_pk.load_raw_np(f"{ep}.down.hrq_w")
                    dn_s = s_pk.load_raw_np(f"{ep}.down.hrq_s")
                    dn_su = s_pk.load_raw_np(f"{ep}.down.hrq_su")
                    direct_vals = []
                    for e, rows in buffered[l].items():
                        xs = np.stack(rows, axis=0).astype(np.float64)
                        gu_r = (xs @ w13_all[e].astype(np.float64).T).astype(np.float32)
                        mid_r = (_softcap_np(gu_r[:, 0::2], 4.0) * _sigmoid_np(gu_r[:, 0::2]) * _softcap_np(gu_r[:, 1::2], 25.0)).astype(np.float64)
                        y_r = mid_r @ w2_all[e].astype(np.float64).T
                        xr = full_row_rotate_np(xs * gu_su.astype(np.float64)[None, :]).astype(np.float32).astype(np.float16).astype(np.float64)
                        gu_q = _apply_hrnax_pre_rotated_np(xr, gu_w[e], gu_s[e], bits=4, block_size=None)
                        mid_q = (_softcap_np(gu_q[:, 0::2], 4.0) * _sigmoid_np(gu_q[:, 0::2]) * _softcap_np(gu_q[:, 1::2], 25.0)).astype(np.float32)
                        y_q = _apply_hrnax_linear_np(mid_q, dn_w[e], dn_s[e], dn_su[e], bits=4, block_size=None, act_f16=True).astype(np.float64)
                        d = y_q - y_r
                        direct_vals.append(math.sqrt(float(np.sum(d * d)) / max(float(np.sum(y_r * y_r)), 1e-30)))
                    s_l = stream_rep["layers"][str(l)]
                    self.assertLess(abs(s_l["median_rel_rms"] - float(np.median(direct_vals))), 1e-6)
                    self.assertLess(abs(s_l["worst_rel_rms"] - max(direct_vals)), 1e-6)

    def test_nvfp4_amax_and_outer_scale_denominator_dequant(self) -> None:
        from tools.hrnax.inkling2_source import (
            SafetensorsStore,
            build_e2m1_lut_f32,
            build_e4m3_lut_f32,
            dequantize_native_expert_chunk_np,
        )
        from tools.hrnax.pack_writer import ShardedSafetensorsWriter

        rng = np.random.default_rng(20261125)
        e_cnt, hidden, inter = 4, 64, 32
        denom_val = np.float32(2688.0)  # 448 * 6 as stored in real Inkling 2 Mini NVFP4 layers
        e2m1_lut = build_e2m1_lut_f32()
        e4m3_lut = build_e4m3_lut_f32()
        valid_e4m3 = np.array([b for b in range(1, 127)], dtype=np.uint8)

        with tempfile.TemporaryDirectory(prefix="hrnax_nvfp4_amax_") as tmp:
            amax_dir = os.path.join(tmp, "amax_fmt")
            s2_dir = os.path.join(tmp, "s2_fmt")
            only_amax_dir = os.path.join(tmp, "only_amax")
            only_denom_dir = os.path.join(tmp, "only_denom")

            w_amax = ShardedSafetensorsWriter(amax_dir)
            w_s2 = ShardedSafetensorsWriter(s2_dir)
            w_only_amax = ShardedSafetensorsWriter(only_amax_dir)
            w_only_denom = ShardedSafetensorsWriter(only_denom_dir)

            expected = {}
            ep = "model.llm.layers.0.mlp.experts"
            for proj, out_d, in_d in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
                nibs = rng.integers(0, 16, size=(e_cnt, out_d, in_d), dtype=np.uint8)
                w_packed = (nibs[..., 0::2] & np.uint8(0x0F)) | ((nibs[..., 1::2] & np.uint8(0x0F)) << np.uint8(4))
                groups = in_d // 16
                s_codes = valid_e4m3[rng.integers(0, len(valid_e4m3), size=(e_cnt, out_d, groups))]
                amax = rng.uniform(0.5, 4.0, size=(e_cnt,)).astype(np.float32)
                s2 = (amax / float(denom_val)).astype(np.float32)

                # Analytical reference: E2M1 * E4M3_block16 * (amax / denom)
                e2m1_vals = e2m1_lut[nibs].reshape(e_cnt, out_d, groups, 16)
                e4m3_vals = e4m3_lut[s_codes][..., None]
                ref = (e2m1_vals * e4m3_vals).reshape(e_cnt, out_d, in_d) * s2[:, None, None]
                expected[proj] = ref

                for wr in (w_amax, w_s2, w_only_amax, w_only_denom):
                    wr.add_numpy(f"{ep}.{proj}_weight", w_packed, "U8")
                    wr.add_raw(f"{ep}.{proj}_weight_scale", "F8_E4M3", s_codes.shape, s_codes.tobytes())
                w_amax.add_numpy(f"{ep}.{proj}_weight_amax", amax, "F32")
                w_amax.add_numpy(f"{ep}.{proj}_weight_outer_scale_denominator", np.array([denom_val], dtype=np.float32), "F32")
                w_s2.add_numpy(f"{ep}.{proj}_weight_scale_2", s2, "F32")
                w_only_amax.add_numpy(f"{ep}.{proj}_weight_amax", amax, "F32")
                w_only_denom.add_numpy(f"{ep}.{proj}_weight_outer_scale_denominator", np.array([denom_val], dtype=np.float32), "F32")

            for wr in (w_amax, w_s2, w_only_amax, w_only_denom):
                wr.finalize()

            with SafetensorsStore(amax_dir) as st_amax, SafetensorsStore(s2_dir) as st_s2:
                for proj in ("w13", "w2"):
                    for e0, e1 in ((0, 4), (1, 3)):
                        got = dequantize_native_expert_chunk_np(st_amax, 0, proj, e0, e1, hidden, inter)
                        got_s2 = dequantize_native_expert_chunk_np(st_s2, 0, proj, e0, e1, hidden, inter)
                        self.assertEqual(float(np.max(np.abs(got - got_s2))), 0.0)
                        self.assertLess(float(np.max(np.abs(got - expected[proj][e0:e1]))), 1e-6)

            with SafetensorsStore(only_amax_dir) as st_bad1:
                with self.assertRaises(KeyError):
                    dequantize_native_expert_chunk_np(st_bad1, 0, "w13", 0, 2, hidden, inter)
            with SafetensorsStore(only_denom_dir) as st_bad2:
                with self.assertRaises(KeyError):
                    dequantize_native_expert_chunk_np(st_bad2, 0, "w2", 0, 2, hidden, inter)

    def test_vectorized_router_tiebreak_skip_logits_and_streamed_kl(self) -> None:
        from tools.hrnax.calibrate import (
            Inkling2ForwardNP,
            LayerCalibStats,
            _route_topk_np,
            calibrate_checkpoint_np,
        )
        from tools.hrnax.eval_kl import _log_softmax_f64, eval_whole_model_kl
        from tools.hrnax.pack_writer import quantize_inkling2_to_hrnax

        # 1. Exact bit-identical router tie-breaking vs naive Python `sorted()`.
        sel = np.array(
            [
                [0.5, 0.5, 0.5, 0.5, 0.1, 0.5, 0.0, -0.2],  # 5-way tie at top
                [-1.0, 0.2, 0.2, 0.9, 0.2, 0.9, 0.9, 0.2],  # 3-way tie at 0.9, 4-way at 0.2
                [0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # all-zero / -0.0 tie
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],   # strictly increasing
                [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],   # strictly decreasing
                [-0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5],  # all-negative tie
            ],
            dtype=np.float64,
        )
        sig = np.linspace(0.05, 0.95, sel.size, dtype=np.float64).reshape(sel.shape)
        topk = 3
        route_scale = 2.5
        vec_ids, vec_wts = _route_topk_np(sel, sig, topk=topk, route_scale=route_scale)

        ref_ids = np.zeros_like(vec_ids)
        ref_wts = np.zeros_like(vec_wts)
        for t in range(sel.shape[0]):
            order = sorted(range(sel.shape[1]), key=lambda e: (-float(sel[t, e]), e))[:topk]
            order.sort()
            ref_ids[t] = order
            s_sum = sum(float(sig[t, e]) for e in order)
            for k_idx, e in enumerate(order):
                ref_wts[t, k_idx] = (float(sig[t, e]) / (s_sum + 1e-20)) * route_scale

        self.assertTrue(np.array_equal(vec_ids, ref_ids), f"tie-break ids mismatch:\n{vec_ids}\nvs\n{ref_ids}")
        self.assertLess(float(np.max(np.abs(vec_wts - ref_wts))), 1e-15)

        with tempfile.TemporaryDirectory(prefix="hrnax_stream_kl_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            pack_dir = os.path.join(tmp, "hrnax_pack")
            build_tiny_native_inkling2_checkpoint(src_dir, seed=5544)
            seqs = [
                [1, 17, 42, 99, 203],
                [5, 8, 13, 21, 34, 55, 89],
                [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            ]

            # 2. Verify `compute_logits=False` skips loading `unembed.weight` and matches Hessians identically.
            def _make_calib_state():
                layers = {}
                for l in range(4):
                    full = l in (2, 3)
                    grps = ("q_in", "k_in", "v_in") if full else ("in",)
                    layers[l] = LayerCalibStats(
                        layer=l,
                        is_full=full,
                        attn_h={g: np.zeros((256, 256), dtype=np.float64) for g in grps},
                        attn_sq={g: np.zeros(256, dtype=np.float64) for g in grps},
                        attn_tokens={g: 0 for g in grps},
                        wo_h=np.zeros((256, 256), dtype=np.float64),
                        wo_sq=np.zeros(256, dtype=np.float64),
                        wo_tokens=0,
                        gu_layer_h=np.zeros((256, 256), dtype=np.float64),
                        gu_layer_sq=np.zeros(256, dtype=np.float64),
                        gu_layer_tokens=0,
                        gu_expert_h=np.zeros((8, 256, 256), dtype=np.float32),
                        gu_expert_sq=np.zeros((8, 256), dtype=np.float64),
                        down_expert_h=np.zeros((8, 128, 128), dtype=np.float32),
                        down_expert_sq=np.zeros((8, 128), dtype=np.float64),
                        expert_hits=np.zeros(8, dtype=np.int64),
                    )
                un_acc = {"h": np.zeros((256, 256), dtype=np.float64), "sq": np.zeros(256, dtype=np.float64), "tokens": 0}
                return layers, un_acc

            layers_full, un_full = _make_calib_state()
            layers_skip, un_skip = _make_calib_state()
            with Inkling2ForwardNP(src_dir, act_f16=False) as runner:
                logits_full = runner.forward_logits_batch(
                    seqs, calib_layers=layers_full, unembed_acc=un_full, chunk_experts=4, compute_logits=True
                )
                orig_load = runner.store.load_f32_np
                loaded_names = []

                def _spy_load(name):
                    loaded_names.append(name)
                    return orig_load(name)

                runner.store.load_f32_np = _spy_load
                logits_skip = runner.forward_logits_batch(
                    seqs, calib_layers=layers_skip, unembed_acc=un_skip, chunk_experts=4, compute_logits=False
                )
            self.assertEqual(len(logits_full), len(seqs))
            self.assertEqual(logits_skip, [])
            self.assertNotIn("model.llm.unembed.weight", loaded_names)
            self.assertLess(float(np.max(np.abs(un_full["h"] - un_skip["h"]))), 1e-12)
            for l in range(4):
                self.assertTrue(np.array_equal(layers_full[l].expert_hits, layers_skip[l].expert_hits))
                self.assertLess(float(np.max(np.abs(layers_full[l].gu_layer_h - layers_skip[l].gu_layer_h))), 1e-12)
                self.assertLess(float(np.max(np.abs(layers_full[l].down_expert_h - layers_skip[l].down_expert_h))), 1e-6)

            # 3. Verify streamed `eval_whole_model_kl` (tiny `kl_chunk_tokens=3`) matches direct-logit KL & top-64 `< 1e-6`.
            cal = calibrate_checkpoint_np(src_dir, seqs, batch_seqs=2, chunk_experts=4, min_expert_hits=2)
            quantize_inkling2_to_hrnax(
                src_dir, pack_dir, calib=cal, chunk_experts=4, min_expert_hits=2, clip_steps=8, backend="numpy"
            )
            npz_path = os.path.join(tmp, "teacher_top64.npz")
            specials = {"tok_a": 7, "tok_b": 42}
            rep_stream = eval_whole_model_kl(
                src_dir,
                pack_dir,
                seqs,
                special_token_ids=specials,
                batch_seqs=2,
                chunk_experts=4,
                save_teacher_top64=npz_path,
                kl_chunk_tokens=3,
            )

            with Inkling2ForwardNP(src_dir, act_f16=False) as r_src, Inkling2ForwardNP(pack_dir, act_f16=True) as r_pk:
                direct_ref = [r_src.forward_logits(s, chunk_experts=4) for s in seqs]
                direct_q = [r_pk.forward_logits(s, chunk_experts=4) for s in seqs]

            ref_kl, ref_top1, ref_pos, ref_e2, ref_r2 = [], 0, 0, 0.0, 0.0
            ref_ids_list, ref_lp_list, ref_tail_list = [], [], []
            for lr, lq in zip(direct_ref, direct_q):
                lp = _log_softmax_f64(lr)
                lq_ls = _log_softmax_f64(lq)
                p = np.exp(lp)
                ref_kl.extend(np.maximum(np.sum(p * (lp - lq_ls), axis=-1), 0.0).tolist())
                ref_top1 += int(np.sum(np.argmax(lr, axis=-1) == np.argmax(lq, axis=-1)))
                ref_pos += lr.shape[0]
                d = lq.astype(np.float64) - lr.astype(np.float64)
                ref_e2 += float(np.sum(d * d))
                ref_r2 += float(np.sum(lr.astype(np.float64) ** 2))
                p_idx = np.argpartition(-lp, kth=63, axis=-1)[:, :64]
                p_lp = np.take_along_axis(lp, p_idx, axis=-1)
                ord_i = np.argsort(-p_lp, axis=-1)
                ref_ids_list.append(np.take_along_axis(p_idx, ord_i, axis=-1).astype(np.int32))
                t_lp = np.take_along_axis(p_lp, ord_i, axis=-1)
                ref_lp_list.append(t_lp.astype(np.float16))
                ref_tail_list.append(np.clip(1.0 - np.sum(np.exp(t_lp), axis=-1), 0.0, 1.0).astype(np.float32))

            self.assertLess(abs(rep_stream["mean_kl_nats"] - float(np.mean(ref_kl))), 1e-6)
            self.assertLess(abs(rep_stream["p95_kl_nats"] - float(np.percentile(ref_kl, 95))), 1e-6)
            self.assertLess(abs(rep_stream["max_kl_nats"] - float(np.max(ref_kl))), 1e-6)
            self.assertLess(abs(rep_stream["top1_agreement_pct"] - 100.0 * ref_top1 / ref_pos), 1e-6)
            self.assertLess(abs(rep_stream["logit_rel_rms"] - math.sqrt(ref_e2 / ref_r2)), 1e-6)
            with np.load(npz_path) as z:
                self.assertTrue(np.array_equal(z["top_ids"], np.concatenate(ref_ids_list, axis=0)))
                self.assertLess(float(np.max(np.abs(z["top_logprobs"] - np.concatenate(ref_lp_list, axis=0)))), 1e-6)
                self.assertLess(float(np.max(np.abs(z["tail_mass"] - np.concatenate(ref_tail_list, axis=0)))), 1e-6)


# ---------------------------------------------------------------------------
# 3. PyTorch backend parity (skipped cleanly when torch is not installed)
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestTorchBackendParity(unittest.TestCase):
    vectors = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.vectors = _try_load_rust_vectors()

    def test_torch_matches_rust_golden_vectors(self) -> None:
        if self.vectors is None:
            self.skipTest("cargo and HRNAX_VECTORS_JSON both unavailable")
        from tools.hrnax.quant import pack_i4_le_torch, search_clipped_scales_torch, unpack_i4_le_torch
        from tools.hrnax.rotation import full_row_inv_rotate_torch, full_row_rotate_torch, rms_hfull_torch

        for case in self.vectors["k_cases"]:
            m, n, k = case["m"], case["n"], case["k"]
            x = torch.tensor(case["x"], dtype=torch.float64).reshape(m, k)
            rms_w = torch.tensor(case["rms_w"], dtype=torch.float64)
            su_inv = torch.tensor(case["su_inv"], dtype=torch.float64)
            w_rot = torch.tensor(case["w_rot"], dtype=torch.float64).reshape(n, k)

            x_rot = full_row_rotate_torch(x)
            x_rt = full_row_inv_rotate_torch(x_rot)
            self.assertLess(
                float((x_rot.reshape(-1) - torch.tensor(case["x_rot_direct"], dtype=torch.float64)).abs().max()),
                1e-12,
            )
            self.assertLess(float((x_rt - x).abs().max()), 1e-12)

            y_f16, c_f16 = rms_hfull_torch(
                x, rms_w, su_inv, eps=case["eps"], out_f16=True, compute_dtype=torch.float64
            )
            self.assertEqual(y_f16.numpy().tobytes().hex(), case["rms_hfull_y_f16_hex"])
            self.assertLess(
                float((c_f16 - torch.tensor(case["rms_hfull_c_f16"], dtype=torch.float64)).abs().max()),
                1e-12,
            )

            c4 = case["t4_clipped"]
            h_diag = torch.tensor(c4["h_diag"], dtype=torch.float64)
            s_t = search_clipped_scales_torch(
                w_rot, bits=4, h_diag=h_diag, block_size=None, clip_min=0.65, clip_steps=c4["clip_steps"]
            )
            self.assertEqual(s_t.numpy().tobytes().hex(), c4["s_f16_hex"])
            q_t = torch.clamp(torch.floor(w_rot / s_t.to(torch.float64).unsqueeze(1)), -8, 7).to(torch.int8)
            p_t = pack_i4_le_torch(q_t)
            self.assertEqual(p_t.numpy().tobytes().hex(), c4["packed_hex"])
            self.assertTrue(torch.equal(unpack_i4_le_torch(p_t), q_t))

    def test_torch_native_expert_dequant_and_batched_forward_match_numpy(self) -> None:
        from tools.hrnax.calibrate import (
            FastInkling2GPU,
            Inkling2ForwardNP,
            calibrate_checkpoint_np,
            calibrate_checkpoint_torch,
        )
        from tools.hrnax.inkling2_source import (
            SafetensorsStore,
            dequantize_native_expert_chunk_np,
            dequantize_native_expert_chunk_torch,
        )

        with tempfile.TemporaryDirectory(prefix="hrnax_h1_torch_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            build_tiny_native_inkling2_checkpoint(src_dir, seed=4242)
            # Layer 0 = NVFP4, Layer 3 = MXFP8
            with SafetensorsStore(src_dir) as store:
                for layer in (0, 3):
                    for proj in ("w13", "w2"):
                        w_np = dequantize_native_expert_chunk_np(store, layer, proj, 0, 8, 256, 128)
                        w_t = (
                            dequantize_native_expert_chunk_torch(
                                store, layer, proj, 0, 8, 256, 128, device="cpu"
                            )
                            .cpu()
                            .numpy()
                        )
                        self.assertLess(
                            float(np.max(np.abs(w_np - w_t))),
                            1e-6,
                            f"L{layer}.{proj} torch vs numpy dequant mismatch",
                        )

            seqs = [[1, 2, 3, 4, 5], [10, 20, 30, 40, 50, 60]]
            with Inkling2ForwardNP(src_dir, act_f16=False) as r_np, Inkling2ForwardNP(
                src_dir, act_f16=False, torch_device="cpu"
            ) as r_t:
                out_np = r_np.forward_logits_batch(seqs, chunk_experts=4)
                out_t = r_t.forward_logits_batch(seqs, chunk_experts=4)
            for a, b in zip(out_np, out_t):
                self.assertLess(float(np.max(np.abs(a - b))), 1e-4)

            cal_np = calibrate_checkpoint_np(src_dir, seqs, batch_seqs=2, chunk_experts=4)
            cal_t = calibrate_checkpoint_torch(src_dir, seqs, device="cpu", batch_seqs=2, chunk_experts=4)
            for l in range(4):
                self.assertTrue(
                    np.array_equal(cal_np.layers[l].expert_hits, cal_t.layers[l].expert_hits)
                )
                diff = float(np.linalg.norm(cal_np.layers[l].gu_layer_h - cal_t.layers[l].gu_layer_h))
                ref = max(float(np.linalg.norm(cal_np.layers[l].gu_layer_h)), 1e-12)
                self.assertLess(diff / ref, 1e-4)

            # Verify BF16 path (`<i2` -> view(bfloat16)) in `dequantize_native_expert_chunk_torch`.
            from tools.hrnax.inkling2_source import f32_to_bf16_bytes_np
            from tools.hrnax.pack_writer import ShardedSafetensorsWriter

            bf_dir = os.path.join(tmp, "bf16_exp")
            wr = ShardedSafetensorsWriter(bf_dir)
            rng = np.random.default_rng(123)
            w_bf = rng.normal(0.0, 0.1, size=(2, 256, 256)).astype(np.float32)
            wr.add_raw("model.llm.layers.0.mlp.experts.w13_weight", "BF16", w_bf.shape, f32_to_bf16_bytes_np(w_bf))
            wr.finalize()
            with SafetensorsStore(bf_dir) as st_bf:
                a_np = dequantize_native_expert_chunk_np(st_bf, 0, "w13", 0, 2, 256, 128)
                a_t = dequantize_native_expert_chunk_torch(st_bf, 0, "w13", 0, 2, 256, 128, device="cpu").cpu().numpy()
                self.assertLess(float(np.max(np.abs(a_np - a_t))), 1e-6)

    def test_torch_gpu_attention_matches_numpy(self) -> None:
        from tools.hrnax.calibrate import Inkling2ForwardNP

        with tempfile.TemporaryDirectory(prefix="hrnax_h1_attn_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            build_tiny_native_inkling2_checkpoint(src_dir, seed=31337)
            rng = np.random.default_rng(31337)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            with Inkling2ForwardNP(src_dir, act_f16=False, torch_device=dev) as r:
                t_len = 24
                qp = rng.normal(0.0, 0.5, size=(t_len, 256)).astype(np.float32)
                kc = rng.normal(0.0, 0.5, size=(t_len, 128)).astype(np.float32)
                vc = rng.normal(0.0, 0.5, size=(t_len, 128)).astype(np.float32)
                rp = rng.normal(0.0, 0.5, size=(t_len, 64)).astype(np.float32)
                gate = rng.normal(0.0, 0.5, size=(t_len, 256)).astype(np.float32)
                sink = rng.normal(0.0, 0.5, size=(t_len, 4)).astype(np.float32)
                q_sc = (1.0 + 0.1 * rng.normal(size=(4, 64))).astype(np.float32)
                r_sc = (1.0 + 0.1 * rng.normal(size=(4, 16))).astype(np.float32)
                r_pj = rng.normal(0.0, 0.1, size=(16, 16)).astype(np.float32)
                for full in (False, True):
                    out_np = r._attend_seq_np(qp, kc, vc, rp, gate, sink, q_sc, r_sc, r_pj, full=full)
                    out_t = r._attend_seq_torch(qp, kc, vc, rp, gate, sink, q_sc, r_sc, r_pj, full=full)
                    self.assertLess(
                        float(np.max(np.abs(out_np - out_t))),
                        1e-4,
                        f"_attend_seq_torch mismatch for full={full}",
                    )

    def test_torch_nvfp4_amax_outer_scale_denominator_matches_numpy(self) -> None:
        from tools.hrnax.inkling2_source import (
            SafetensorsStore,
            dequantize_native_expert_chunk_np,
            dequantize_native_expert_chunk_torch,
        )
        from tools.hrnax.pack_writer import ShardedSafetensorsWriter

        rng = np.random.default_rng(7711)
        e_cnt, hidden, inter = 4, 64, 32
        denom_val = np.float32(2688.0)
        valid_e4m3 = np.array([b for b in range(1, 127)], dtype=np.uint8)
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        with tempfile.TemporaryDirectory(prefix="hrnax_nvfp4_amax_torch_") as tmp:
            amax_dir = os.path.join(tmp, "amax_fmt")
            bad_dir = os.path.join(tmp, "only_amax")
            wr = ShardedSafetensorsWriter(amax_dir)
            wr_bad = ShardedSafetensorsWriter(bad_dir)
            ep = "model.llm.layers.0.mlp.experts"
            for proj, out_d, in_d in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
                nibs = rng.integers(0, 16, size=(e_cnt, out_d, in_d), dtype=np.uint8)
                w_packed = (nibs[..., 0::2] & np.uint8(0x0F)) | ((nibs[..., 1::2] & np.uint8(0x0F)) << np.uint8(4))
                s_codes = valid_e4m3[rng.integers(0, len(valid_e4m3), size=(e_cnt, out_d, in_d // 16))]
                amax = rng.uniform(0.5, 4.0, size=(e_cnt,)).astype(np.float32)
                for w_obj in (wr, wr_bad):
                    w_obj.add_numpy(f"{ep}.{proj}_weight", w_packed, "U8")
                    w_obj.add_raw(f"{ep}.{proj}_weight_scale", "F8_E4M3", s_codes.shape, s_codes.tobytes())
                    w_obj.add_numpy(f"{ep}.{proj}_weight_amax", amax, "F32")
                wr.add_numpy(
                    f"{ep}.{proj}_weight_outer_scale_denominator",
                    np.array([denom_val], dtype=np.float32),
                    "F32",
                )
            wr.finalize()
            wr_bad.finalize()

            with SafetensorsStore(amax_dir) as st:
                for proj in ("w13", "w2"):
                    for e0, e1 in ((0, 4), (1, 3)):
                        w_np = dequantize_native_expert_chunk_np(st, 0, proj, e0, e1, hidden, inter)
                        w_t = (
                            dequantize_native_expert_chunk_torch(st, 0, proj, e0, e1, hidden, inter, device=dev)
                            .cpu()
                            .numpy()
                        )
                        self.assertLess(float(np.max(np.abs(w_np - w_t))), 1e-6)

            with SafetensorsStore(bad_dir) as st_bad:
                with self.assertRaises(KeyError):
                    dequantize_native_expert_chunk_torch(st_bad, 0, "w13", 0, 2, hidden, inter, device=dev)

    def test_torch_streamed_eval_kl_and_skip_logits_match_numpy(self) -> None:
        from tools.hrnax.calibrate import (
            FastInkling2GPU,
            Inkling2ForwardNP,
            calibrate_checkpoint_np,
            calibrate_checkpoint_torch,
        )
        from tools.hrnax.eval_kl import _log_softmax_f64, eval_whole_model_kl
        from tools.hrnax.pack_writer import quantize_inkling2_to_hrnax

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory(prefix="hrnax_torch_kl_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            pack_dir = os.path.join(tmp, "hrnax_pack")
            build_tiny_native_inkling2_checkpoint(src_dir, seed=8822)
            seqs = [
                [1, 17, 42, 99, 203],
                [5, 8, 13, 21, 34, 55, 89],
                [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            ]

            cal_np = calibrate_checkpoint_np(src_dir, seqs, batch_seqs=2, chunk_experts=4, min_expert_hits=2)
            cal_t = calibrate_checkpoint_torch(
                src_dir, seqs, device=dev, batch_seqs=2, chunk_experts=4, min_expert_hits=2
            )
            for l in range(4):
                self.assertTrue(np.array_equal(cal_np.layers[l].expert_hits, cal_t.layers[l].expert_hits))

            quantize_inkling2_to_hrnax(
                src_dir, pack_dir, calib=cal_np, chunk_experts=4, min_expert_hits=2, clip_steps=8, backend="numpy"
            )

            npz_t = os.path.join(tmp, "teacher_torch.npz")
            npz_np = os.path.join(tmp, "teacher_np.npz")
            rep_t = eval_whole_model_kl(
                src_dir,
                pack_dir,
                seqs,
                special_token_ids={"tok_a": 7},
                batch_seqs=2,
                chunk_experts=4,
                torch_device=dev,
                save_teacher_top64=npz_t,
                kl_chunk_tokens=3,
            )
            rep_np = eval_whole_model_kl(
                src_dir,
                pack_dir,
                seqs,
                special_token_ids={"tok_a": 7},
                batch_seqs=2,
                chunk_experts=4,
                torch_device=None,
                save_teacher_top64=npz_np,
                kl_chunk_tokens=3,
            )

            # Direct GPU logits vs streamed GPU `eval_whole_model_kl` must agree `< 1e-5`
            # (allows cuBLAS batch-1 vs batch-2 float32 rounding; CPU f64 parity is checked below).
            with FastInkling2GPU(src_dir, act_f16=False, torch_device=dev) as r_src, FastInkling2GPU(
                pack_dir, act_f16=True, torch_device=dev
            ) as r_pk:
                dir_ref = [r_src.forward_logits(s, chunk_experts=4) for s in seqs]
                dir_q = [r_pk.forward_logits(s, chunk_experts=4) for s in seqs]
            dir_kl = []
            for lr, lq in zip(dir_ref, dir_q):
                lp = _log_softmax_f64(lr)
                lq_ls = _log_softmax_f64(lq)
                dir_kl.extend(np.maximum(np.sum(np.exp(lp) * (lp - lq_ls), axis=-1), 0.0).tolist())
            self.assertLess(abs(rep_t["mean_kl_nats"] - float(np.mean(dir_kl))), 1e-5)
            self.assertLess(abs(rep_t["p95_kl_nats"] - float(np.percentile(dir_kl, 95))), 1e-4)
            self.assertLess(abs(rep_t["max_kl_nats"] - float(np.max(dir_kl))), 1e-4)

            # GPU vs CPU NumPy KL & top-64 teacher cache agreement (`< 1e-4` float32 GEMM tol).
            self.assertLess(abs(rep_t["mean_kl_nats"] - rep_np["mean_kl_nats"]), 1e-4)
            self.assertLess(abs(rep_t["logit_rel_rms"] - rep_np["logit_rel_rms"]), 1e-4)
            with np.load(npz_t) as zt, np.load(npz_np) as zn:
                self.assertEqual(zt["top_ids"].shape, zn["top_ids"].shape)
                self.assertLess(float(np.max(np.abs(zt["tail_mass"] - zn["tail_mass"]))), 1e-3)

    def test_fast_inkling2_gpu_and_batched_gptq_parity(self) -> None:
        from tools.hrnax.calibrate import FastInkling2GPU, Inkling2ForwardNP, calibrate_checkpoint_np
        from tools.hrnax.pack_writer import quantize_inkling2_to_hrnax
        from tools.hrnax.quant import quantize_experts_batch_torch, quantize_linear_hrnax_torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        rng = np.random.default_rng(20261126)

        # 1. Bit-exact parity: `quantize_experts_batch_torch` vs serial `quantize_linear_hrnax_torch`.
        b_cnt, n_out, k_in = 6, 32, 128
        w_b = torch.from_numpy(rng.normal(0.0, 0.08, size=(b_cnt, n_out, k_in)).astype(np.float64)).to(dev)
        su_b = torch.from_numpy(rng.choice([-1.0, 1.0], size=(b_cnt, k_in)).astype(np.float16)).to(dev)
        h_list = []
        for _ in range(b_cnt):
            x_c = rng.normal(0.0, 1.0, size=(256, k_in))
            h_list.append((x_c.T @ x_c) / 256.0)
        h_b = torch.from_numpy(np.stack(h_list, axis=0)).to(dev)

        for bits in (4, 8):
            res_batch = quantize_experts_batch_torch(
                w_b, su_b, h_raw_b=h_b, bits=bits, clip_steps=16, use_gptq=True, refit_scale=True
            )
            for idx in range(b_cnt):
                res_one = quantize_linear_hrnax_torch(
                    w_b[idx], su_b[idx], h_raw=h_b[idx], bits=bits, clip_steps=16, use_gptq=True, refit_scale=True
                )
                self.assertTrue(
                    torch.equal(res_batch["hrq_w"][idx], res_one["hrq_w"]),
                    f"bits={bits} expert {idx} hrq_w mismatch",
                )
                self.assertTrue(
                    torch.equal(res_batch["hrq_s"][idx], res_one["hrq_s"]),
                    f"bits={bits} expert {idx} hrq_s mismatch",
                )

        # 2. `FastInkling2GPU` parity vs `Inkling2ForwardNP` on both native and HR-NAX checkpoints.
        with tempfile.TemporaryDirectory(prefix="hrnax_fastgpu_") as tmp:
            src_dir = os.path.join(tmp, "native_src")
            pack_dir = os.path.join(tmp, "hrnax_pack")
            build_tiny_native_inkling2_checkpoint(src_dir, seed=7788)
            seqs = [[1, 17, 42, 99, 203], [5, 8, 13, 21, 34, 55, 89]]

            cal = calibrate_checkpoint_np(src_dir, seqs, batch_seqs=2, chunk_experts=4, min_expert_hits=2)
            quantize_inkling2_to_hrnax(
                src_dir, pack_dir, calib=cal, chunk_experts=4, min_expert_hits=2, clip_steps=8, backend="torch", device=dev
            )

            for ckpt_dir, act_f16, tol_rel, tol_abs in (
                (src_dir, False, 1e-5, 1e-4),
                (pack_dir, False, 1e-5, 1e-4),
                (pack_dir, True, 2e-3, 1e-2),  # F16 1-ULP boundary between float32 and float64 pre-round
            ):
                with Inkling2ForwardNP(ckpt_dir, act_f16=act_f16) as r_np, FastInkling2GPU(
                    ckpt_dir, act_f16=act_f16, torch_device=dev
                ) as r_gpu:
                    out_np = r_np.forward_logits_batch(seqs, chunk_experts=4)
                    out_gpu = r_gpu.forward_logits_batch(seqs, chunk_experts=4)
                for a, b in zip(out_np, out_gpu):
                    diff = float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)))
                    ref = max(float(np.linalg.norm(a.astype(np.float64))), 1e-12)
                    self.assertLess(diff / ref, tol_rel, f"{ckpt_dir} act_f16={act_f16}: rel_rms={diff/ref:.3e}")
                    self.assertLess(float(np.max(np.abs(a - b))), tol_abs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
