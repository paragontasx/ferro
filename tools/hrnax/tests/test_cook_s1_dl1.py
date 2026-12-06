"""Tests for `t4_codec` support in `qwen4_pack.py`/`qwen4_ptq.py` and surgical `cook_s1_dl1_pack.py`."""

from __future__ import annotations

import json
import math
import py_compile
import tempfile
import unittest
from pathlib import Path

from tools.hrnax.cook_s1_dl1_pack import cook_s1_dl1_pack
from tools.hrnax.direct_l1_trellis import (
    DL1_BLOCK_WEIGHTS,
    get_dl1_spec,
    quantize_dl1_rtn_np,
    unpack_dl1_stream_np,
)
from tools.hrnax.qwen4_pack import (
    HrnaxV6PackReader,
    RawTensorSpec,
    build_qwen4_v6_quantization_config,
    tensor_to_bf16_spec,
    tensor_to_f16_spec,
    tensor_to_f32_spec,
    tensor_to_int_spec,
    validate_qwen4_v6_quantization_config,
    verify_qwen4_v6_pack_integrity,
    write_qwen4_v6_pack,
)
from tools.hrnax.qwen4_pack_ple import write_safetensors_file
from tools.hrnax.qwen4_ptq import pack_t6_le_np, quantize_row_t6_np
from tools.hrnax.qwen4_source import Qwen4TextConfig, interleave_gate_up_rows_np
from tools.hrnax.quant import pack_i4_le_np, quantize_embed_int8_np, search_clipped_scales_np

try:
    import numpy as _np
except ImportError:
    _np = None

try:
    import torch as _torch
except ImportError:
    _torch = None


class TestCookS1Dl1Pack(unittest.TestCase):
    def test_py_compile_cook_s1_dl1_pack(self) -> None:
        root = Path(__file__).resolve().parents[1]
        py_compile.compile(str(root / "cook_s1_dl1_pack.py"), doraise=True)

    @unittest.skipIf(_np is None, "requires NumPy")
    def test_pack_config_validation_and_dl1_unpack_roundtrip_numpy(self) -> None:
        for codec in ("dl1_4b", "dl1_3b", "dl1_2b"):
            qcfg = build_qwen4_v6_quantization_config(
                expert_tier_counts=[[1, 1, 2]],
                attn_tiers=["t8"],
                t4_codec=codec,
            )
            self.assertEqual(qcfg["t4_codec"], codec)
            validate_qwen4_v6_quantization_config(qcfg)

        bad_cfg = build_qwen4_v6_quantization_config(
            expert_tier_counts=[[1, 1, 2]],
            attn_tiers=["t8"],
            t4_codec="bogus",
        )
        with self.assertRaises(ValueError):
            validate_qwen4_v6_quantization_config(bad_cfg)

        # Verify HrnaxV6PackReader.unpack_split_proj_np dispatches to unpack_dl1_stream_np when t4_codec != t4
        rng = _np.random.default_rng(77)
        w4_in = rng.normal(0.0, 0.08, size=(2 * 16, 256))
        q4_i8, _, pk4 = quantize_dl1_rtn_np(w4_in, "dl1_4b", passes=1)
        q4_i8 = q4_i8.reshape(2, 16, 256)
        pk4 = pk4.reshape(2, 16, 128)
        w8 = rng.integers(-60, 60, size=(1, 16, 256), dtype=_np.int8)
        q6, _ = quantize_row_t6_np(rng.normal(0.0, 0.08, size=(16, 256)), clip_steps=1)
        w6_hi, w6_lo = pack_t6_le_np(q6.reshape(1, 16, 256))

        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td)
            qcfg = build_qwen4_v6_quantization_config(
                expert_tier_counts=[[1, 1, 2]],
                attn_tiers=["t8"],
                t4_codec="dl1_4b",
            )
            exp = "model.language_model.layers.0.mlp.experts.gate_up"
            specs = [
                tensor_to_int_spec(f"{exp}.hrq_w_t8", w8, "I8"),
                tensor_to_int_spec(f"{exp}.hrq_w_t6_hi", w6_hi, "U8"),
                tensor_to_int_spec(f"{exp}.hrq_w_t6_lo", w6_lo, "U8"),
                tensor_to_int_spec(f"{exp}.hrq_w_t4", pk4, "U8"),
                tensor_to_f16_spec(f"{exp}.hrq_s", _np.ones((4, 16), dtype=_np.float16), check_positive=True),
                tensor_to_f16_spec(f"{exp}.hrq_su", _np.ones((256,), dtype=_np.float16), check_nonzero=True),
            ]
            write_qwen4_v6_pack(pack_dir, specs, qcfg)
            reader = HrnaxV6PackReader(pack_dir)
            unpacked = reader.unpack_split_proj_np(exp, [1, 1, 2])
            self.assertEqual(unpacked.shape, (4, 16, 256))
            self.assertEqual(unpacked[0].tolist(), w8[0].tolist())
            self.assertEqual(unpacked[1].tolist(), q6.tolist())
            self.assertEqual(unpacked[2:].tolist(), q4_i8.tolist())

    @unittest.skipIf(_np is None or _torch is None, "requires NumPy + PyTorch")
    def test_surgical_s1_dl1_cook_perm_asymmetric_and_eval(self) -> None:
        rng = _np.random.default_rng(20261205)
        cfg = Qwen4TextConfig(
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
        h = cfg.hidden_size
        hc_w = cfg.hc_width
        hc_r = cfg.hc_lowrank
        ne = cfg.num_experts
        mi = cfg.moe_intermediate_size
        si = cfg.shared_expert_intermediate_size
        conv_dim = cfg.linear_conv_dim
        v_tot = cfg.linear_v_total
        q_out = 2 * cfg.num_attention_heads * cfg.head_dim
        kv_out = cfg.num_key_value_heads * cfg.head_dim
        o_in = cfg.num_attention_heads * cfg.head_dim
        idx_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
        lm = "model.language_model"

        def _quant_t4_simple(w2d: _np.ndarray) -> tuple[_np.ndarray, _np.ndarray]:
            sc = search_clipped_scales_np(w2d, bits=4, clip_steps=1)
            q4 = _np.clip(_np.floor(w2d / sc.astype(_np.float64)[:, None]), -8, 7).astype(_np.int8)
            return q4, sc

        def _quant_t8_simple(w2d: _np.ndarray) -> tuple[_np.ndarray, _np.ndarray]:
            sc = search_clipped_scales_np(w2d, bits=8, clip_steps=1)
            q8 = _np.clip(_np.floor(w2d / sc.astype(_np.float64)[:, None]), -128, 127).astype(_np.int8)
            return q8, sc

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "src"
            base_dir = root / "base_s1"
            out_dir = root / "out_dl1_s1"
            ckpt_dir = root / "ckpts"
            eval_json = root / "eval.json"
            src_dir.mkdir()

            raw_cfg = {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "vocab_size": cfg.vocab_size,
                    "hidden_size": h,
                    "hc_count": cfg.hc_count,
                    "hc_lowrank": hc_r,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "full_attention_interval": cfg.full_attention_interval,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "rope_parameters": {"rope_theta": cfg.rope_theta, "partial_rotary_factor": cfg.partial_rotary_factor},
                    "indexer_n_heads": cfg.indexer_n_heads,
                    "indexer_kv_heads": cfg.indexer_kv_heads,
                    "indexer_head_dim": cfg.indexer_head_dim,
                    "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
                    "linear_key_head_dim": cfg.linear_key_head_dim,
                    "linear_num_key_heads": cfg.linear_num_key_heads,
                    "linear_num_value_heads": cfg.linear_num_value_heads,
                    "linear_value_head_dim": cfg.linear_value_head_dim,
                    "num_experts": ne,
                    "num_experts_per_tok": cfg.num_experts_per_tok,
                    "moe_intermediate_size": mi,
                    "shared_expert_intermediate_size": si,
                    "ple_layer_ids": [2],
                    "ple_embed_dim": cfg.ple_embed_dim,
                    "ple_conv_kernel_size": cfg.ple_conv_kernel_size,
                    "ple_conv_dilation": cfg.ple_conv_dilation,
                    "rms_norm_eps": cfg.rms_norm_eps,
                },
            }
            (src_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

            src_specs = []
            pack_specs: list[RawTensorSpec] = []

            def add_bf16_both(name: str, shape: tuple, scale: float = 0.04, constant_one: bool = False) -> _np.ndarray:
                arr = _np.ones(shape, dtype=_np.float32) if constant_one else rng.normal(0.0, scale, shape).astype(_np.float32)
                sp = tensor_to_bf16_spec(name, arr)
                src_specs.append((sp.name, sp.dtype, list(sp.shape), sp.data))
                pack_specs.append(sp)
                return arr

            def add_bf16_src(name: str, shape: tuple, scale: float = 0.04) -> _np.ndarray:
                arr = rng.normal(0.0, scale, shape).astype(_np.float32)
                sp = tensor_to_bf16_spec(name, arr)
                src_specs.append((sp.name, sp.dtype, list(sp.shape), sp.data))
                return arr

            def add_t8_pack(base: str, n_out: int, k_in: int, own_su: bool) -> None:
                w8 = rng.integers(-64, 64, size=(n_out, k_in), dtype=_np.int8)
                pack_specs.append(tensor_to_int_spec(f"{base}.hrq_w", w8, "I8"))
                pack_specs.append(tensor_to_f16_spec(f"{base}.hrq_s", _np.full((n_out,), 0.001, dtype=_np.float16), check_positive=True))
                if own_su:
                    pack_specs.append(tensor_to_f16_spec(f"{base}.hrq_su", _np.ones((k_in,), dtype=_np.float16)))

            emb_arr = add_bf16_src(f"{lm}.embed_tokens.weight", (cfg.vocab_size, h), 0.1)
            q_emb, s_emb = quantize_embed_int8_np(emb_arr, block_size=128)
            pack_specs.append(tensor_to_int_spec(f"{lm}.embed_tokens.weight_i8", q_emb, "I8"))
            pack_specs.append(tensor_to_f16_spec(f"{lm}.embed_tokens.scales_f16", s_emb))

            add_bf16_src("lm_head.weight", (cfg.vocab_size, h), 0.05)
            w8_h = rng.integers(-64, 64, size=(128, h), dtype=_np.int8)
            w4_h = rng.integers(0, 256, size=(128, h // 2), dtype=_np.uint8)
            v_perm = _np.arange(cfg.vocab_size, dtype="<u4")[::-1].copy()
            pack_specs.append(tensor_to_int_spec("lm_head.hrq_w_t8", w8_h, "I8"))
            pack_specs.append(tensor_to_f16_spec("lm_head.hrq_s_t8", _np.ones((128,), dtype=_np.float16)))
            pack_specs.append(tensor_to_int_spec("lm_head.hrq_w_t4", w4_h, "U8"))
            pack_specs.append(tensor_to_f16_spec("lm_head.hrq_s_t4", _np.ones((128,), dtype=_np.float16)))
            pack_specs.append(tensor_to_f16_spec("lm_head.hrq_su", _np.ones((h,), dtype=_np.float16)))
            pack_specs.append(tensor_to_int_spec("lm_head.hrq_vocab_perm", v_perm, "U32"))

            fhc = f"{lm}.hyper_connection_mixer"
            add_bf16_both(f"{fhc}.hc_norm.weight", (hc_w,), 0.02)
            add_bf16_both(f"{fhc}.input_mix_weight_down.weight", (hc_r, hc_w), 0.03)
            add_bf16_both(f"{fhc}.input_mix_weight_up.weight", (hc_w, hc_r), 0.03)

            gu_counts_all = [[1, 2, 5], [1, 2, 5], [2, 6, 0], [2, 6, 0]]
            dn_counts_all = [[2, 1, 5], [0, 3, 5], [2, 6, 0], [2, 6, 0]]
            perms = [
                [3, 7, 1, 0, 5, 2, 6, 4],
                [5, 2, 0, 6, 1, 7, 4, 3],
                list(range(ne)),
                list(range(ne)),
            ]

            for l in range(cfg.num_hidden_layers):
                p = f"{lm}.layers.{l}"
                if cfg.ple_layer_idx == l:
                    pp = f"{p}.ple"
                    add_bf16_both(f"{pp}.key_proj.weight", (hc_w, cfg.ple_embed_dim), 0.03)
                    add_bf16_both(f"{pp}.value_proj.weight", (h, cfg.ple_embed_dim), 0.03)
                    add_bf16_both(f"{pp}.conv1d.weight", (hc_w, 1, cfg.ple_conv_kernel_size), 0.05)
                    for nm in ("norm_query", "norm_key", "norm_conv"):
                        add_bf16_both(f"{pp}.{nm}.weight", (hc_w,), 0.02)
                for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
                    hp = f"{p}.{hcn}"
                    add_bf16_both(f"{hp}.hc_norm.weight", (hc_w,), 0.02)
                    add_bf16_both(f"{hp}.input_mix_weight_down.weight", (hc_r, hc_w), 0.03)
                    add_bf16_both(f"{hp}.input_mix_weight_up.weight", (hc_w, hc_r), 0.03)
                    add_bf16_both(f"{hp}.block_inject_weight.weight", (cfg.hc_count, hc_w), 0.03)
                if cfg.is_qsa(l):
                    sa = f"{p}.self_attn"
                    add_bf16_src(f"{sa}.q_proj.weight", (q_out, h), 0.04)
                    add_bf16_src(f"{sa}.k_proj.weight", (kv_out, h), 0.04)
                    add_bf16_src(f"{sa}.v_proj.weight", (kv_out, h), 0.04)
                    add_bf16_src(f"{sa}.o_proj.weight", (h, o_in), 0.04)
                    add_t8_pack(f"{sa}.q_proj", q_out, h, own_su=False)
                    add_t8_pack(f"{sa}.k_proj", kv_out, h, own_su=False)
                    add_t8_pack(f"{sa}.v_proj", kv_out, h, own_su=False)
                    pack_specs.append(tensor_to_f16_spec(f"{sa}.in.hrq_su", _np.ones((h,), dtype=_np.float16)))
                    add_t8_pack(f"{sa}.o_proj", h, o_in, own_su=True)
                    add_bf16_both(f"{sa}.q_norm.weight", (cfg.head_dim,), 0.02)
                    add_bf16_both(f"{sa}.k_norm.weight", (cfg.head_dim,), 0.02)
                    add_bf16_both(f"{sa}.indexer.index_qk_proj.weight", (idx_out, h), 0.03)
                    add_bf16_both(f"{sa}.indexer.q_layernorm.weight", (cfg.indexer_head_dim,), 0.02)
                    add_bf16_both(f"{sa}.indexer.k_layernorm.weight", (cfg.indexer_head_dim,), 0.02)
                else:
                    la = f"{p}.linear_attn"
                    add_bf16_src(f"{la}.in_proj_qkv.weight", (conv_dim, h), 0.04)
                    add_bf16_src(f"{la}.in_proj_z.weight", (v_tot, h), 0.04)
                    add_bf16_src(f"{la}.out_proj.weight", (h, v_tot), 0.04)
                    add_t8_pack(f"{la}.in_proj_qkv", conv_dim, h, own_su=False)
                    add_t8_pack(f"{la}.in_proj_z", v_tot, h, own_su=False)
                    pack_specs.append(tensor_to_f16_spec(f"{la}.in.hrq_su", _np.ones((h,), dtype=_np.float16)))
                    add_t8_pack(f"{la}.out_proj", h, v_tot, own_su=True)
                    add_bf16_both(f"{la}.in_proj_a.weight", (cfg.linear_num_value_heads, h), 0.03)
                    add_bf16_both(f"{la}.in_proj_b.weight", (cfg.linear_num_value_heads, h), 0.03)
                    add_bf16_both(f"{la}.conv1d.weight", (conv_dim, 1, cfg.linear_conv_kernel_dim), 0.05)
                    sp_a = tensor_to_f32_spec(f"{la}.A_log", _np.full((cfg.linear_num_value_heads,), -1.0, dtype=_np.float32))
                    src_specs.append((sp_a.name, sp_a.dtype, list(sp_a.shape), sp_a.data))
                    pack_specs.append(sp_a)
                    add_bf16_both(f"{la}.dt_bias", (cfg.linear_num_value_heads,), 0.02)
                    add_bf16_both(f"{la}.norm.weight", (cfg.linear_value_head_dim,), constant_one=True)

                mlp = f"{p}.mlp"
                r_arr = add_bf16_src(f"{mlp}.gate.weight", (ne, h), 0.15)
                pack_specs.append(tensor_to_bf16_spec(f"{mlp}.gate.weight", r_arr[_np.array(perms[l])]))
                add_bf16_both(f"{mlp}.shared_expert_gate.weight", (1, h), 0.05)

                se = f"{mlp}.shared_expert"
                add_bf16_src(f"{se}.gate_proj.weight", (si, h), 0.04)
                add_bf16_src(f"{se}.up_proj.weight", (si, h), 0.04)
                add_bf16_src(f"{se}.down_proj.weight", (h, si), 0.04)
                add_t8_pack(f"{se}.gate_proj", si, h, own_su=False)
                add_t8_pack(f"{se}.up_proj", si, h, own_su=False)
                pack_specs.append(tensor_to_f16_spec(f"{se}.in.hrq_su", _np.ones((h,), dtype=_np.float16)))
                add_t8_pack(f"{se}.down_proj", h, si, own_su=True)

                w_gu_src = add_bf16_src(f"{mlp}.experts.gate_up_proj", (ne, 2 * mi, h), 0.05)
                w_dn_src = add_bf16_src(f"{mlp}.experts.down_proj", (ne, h, mi), 0.05)

                exp = f"{mlp}.experts"
                w_gu_p = interleave_gate_up_rows_np(w_gu_src[_np.array(perms[l])])
                w_dn_p = w_dn_src[_np.array(perms[l])]
                for proj, arr_p, counts, k_dim in (
                    ("gate_up", w_gu_p, gu_counts_all[l], h),
                    ("down", w_dn_p, dn_counts_all[l], mi),
                ):
                    n8, n6, n4 = counts
                    cur = 0
                    s_parts = []
                    if n8 > 0:
                        q8, s8 = _quant_t8_simple(arr_p[cur : cur + n8].reshape(-1, k_dim))
                        pack_specs.append(tensor_to_int_spec(f"{exp}.{proj}.hrq_w_t8", q8.reshape(n8, -1, k_dim), "I8"))
                        s_parts.append(s8.reshape(n8, -1))
                        cur += n8
                    if n6 > 0:
                        q6, s6 = quantize_row_t6_np(arr_p[cur : cur + n6].reshape(-1, k_dim), clip_steps=1)
                        w6_hi, w6_lo = pack_t6_le_np(q6.reshape(n6, -1, k_dim))
                        pack_specs.append(tensor_to_int_spec(f"{exp}.{proj}.hrq_w_t6_hi", w6_hi, "U8"))
                        pack_specs.append(tensor_to_int_spec(f"{exp}.{proj}.hrq_w_t6_lo", w6_lo, "U8"))
                        s_parts.append(s6.reshape(n6, -1))
                        cur += n6
                    if n4 > 0:
                        q4, s4 = _quant_t4_simple(arr_p[cur : cur + n4].reshape(-1, k_dim))
                        w4 = pack_i4_le_np(q4.reshape(n4, -1, k_dim))
                        pack_specs.append(tensor_to_int_spec(f"{exp}.{proj}.hrq_w_t4", w4, "U8"))
                        s_parts.append(s4.reshape(n4, -1))
                        cur += n4
                    pack_specs.append(
                        tensor_to_f16_spec(f"{exp}.{proj}.hrq_s", _np.concatenate(s_parts, axis=0), check_positive=True)
                    )
                pack_specs.append(tensor_to_f16_spec(f"{exp}.gate_up.hrq_su", _np.ones((h,), dtype=_np.float16)))
                pack_specs.append(tensor_to_f16_spec(f"{exp}.down.hrq_su", _np.ones((ne, mi), dtype=_np.float16)))

            write_safetensors_file(src_dir / "model.safetensors", src_specs)

            qcfg_base = build_qwen4_v6_quantization_config(
                expert_tier_counts=[],
                expert_gu_tier_counts=gu_counts_all,
                expert_dn_tier_counts=dn_counts_all,
                attn_tiers=["t8"] * cfg.num_hidden_layers,
                head_tier="zipf_t8_t4",
                head_t8_rows=128,
                int8_embed=True,
                shared_expert_tier="t8",
                ple_format="external_q8_mmap",
            )
            write_qwen4_v6_pack(base_dir, pack_specs, qcfg_base, base_config=raw_cfg)
            self.assertTrue(verify_qwen4_v6_pack_integrity(base_dir)["ok"])

            n_calib, n_sealed, seq_len = 4, 2, 16
            calib_seqs = rng.integers(3, cfg.vocab_size, size=(n_calib, seq_len)).tolist()
            sealed_seqs = rng.integers(3, cfg.vocab_size, size=(n_sealed, seq_len)).tolist()
            calib_jsonl = root / "calib.jsonl"
            sealed_jsonl = root / "sealed.jsonl"
            calib_jsonl.write_text("\n".join(json.dumps({"input_ids": s}) for s in calib_seqs) + "\n", encoding="utf-8")
            sealed_jsonl.write_text("\n".join(json.dumps({"input_ids": s}) for s in sealed_seqs) + "\n", encoding="utf-8")

            ple_dir = root / "ple_cache"
            ple_dir.mkdir()
            tot_toks = (n_calib + n_sealed) * seq_len
            ple_arr = rng.normal(0.0, 0.05, size=(tot_toks, cfg.ple_embed_dim)).astype(_np.float32)
            ple_spec = tensor_to_bf16_spec("ple_embed", ple_arr)
            lens_bytes = _np.full((n_calib + n_sealed,), seq_len, dtype="<u4").tobytes()
            write_safetensors_file(
                ple_dir / "ple_q8.safetensors",
                [
                    ("ple_embed", "BF16", [tot_toks, cfg.ple_embed_dim], ple_spec.data),
                    ("seq_lens", "U32", [n_calib + n_sealed], lens_bytes),
                ],
            )

            rep = cook_s1_dl1_pack(
                base_pack=base_dir,
                src_dir=src_dir,
                calib_jsonl=calib_jsonl,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                codec="dl1_4b",
                sealed_jsonl=sealed_jsonl,
                ple_cache_dir=ple_dir,
                teacher_cache_pt=root / "sealed_teacher.pt",
                eval_out=eval_json,
                lookahead_steps=3,
                passes=1,
                batch_size=2,
                logit_batch_size=2,
                expert_batch_gu=3,
                expert_batch_dn=3,
                device="cpu",
                skip_eval=False,
            )

            self.assertTrue(rep["integrity"]["ok"])
            self.assertTrue(eval_json.is_file())
            self.assertIn("eval_base_s1", rep)
            self.assertIn("eval_s1_dl1", rep)
            self.assertTrue(math.isfinite(rep["eval_base_s1"]["kl"]))
            self.assertTrue(math.isfinite(rep["eval_s1_dl1"]["kl"]))
            self.assertTrue(math.isfinite(rep["layers"][0]["sqnr_gu_dl1_db"]))
            self.assertTrue(math.isfinite(rep["layers"][1]["sqnr_gu_dl1_db"]))
            self.assertGreater(rep["layers"][0]["sqnr_gu_dl1_db"], rep["layers"][0]["sqnr_gu_t4_db"])
            self.assertGreater(rep["layers"][0]["sqnr_dn_dl1_db"], rep["layers"][0]["sqnr_dn_t4_db"])
            self.assertGreater(rep["layers"][1]["sqnr_gu_dl1_db"], rep["layers"][1]["sqnr_gu_t4_db"])
            self.assertGreater(rep["layers"][1]["sqnr_dn_dl1_db"], rep["layers"][1]["sqnr_dn_t4_db"])

            r_base = HrnaxV6PackReader(base_dir)
            r_out = HrnaxV6PackReader(out_dir)
            self.assertEqual(r_out.quantization_config["t4_codec"], "dl1_4b")
            self.assertEqual(set(r_out.tensor_names), set(r_base.tensor_names))

            spec = get_dl1_spec("dl1_4b")
            for tname in r_base.tensor_names:
                is_upgraded_l01 = any(
                    tname.startswith(f"{lm}.layers.{li}.mlp.experts.")
                    and (
                        tname.endswith(".hrq_w_t4")
                        or tname.endswith(".hrq_s")
                        or tname.endswith(".down.hrq_su")
                    )
                    for li in (0, 1)
                )
                if not is_upgraded_l01:
                    self.assertEqual(r_out.read_raw(tname), r_base.read_raw(tname), msg=f"unexpected edit on {tname}")

            for li in (0, 1):
                exp = f"{lm}.layers.{li}.mlp.experts"
                n_pre_gu = sum(gu_counts_all[li][:-1])
                n_pre_dn = sum(dn_counts_all[li][:-1])
                if n_pre_gu > 0:
                    self.assertEqual(
                        r_out.read_numpy(f"{exp}.gate_up.hrq_s")[:n_pre_gu].tobytes(),
                        r_base.read_numpy(f"{exp}.gate_up.hrq_s")[:n_pre_gu].tobytes(),
                    )
                if n_pre_dn > 0:
                    self.assertEqual(
                        r_out.read_numpy(f"{exp}.down.hrq_s")[:n_pre_dn].tobytes(),
                        r_base.read_numpy(f"{exp}.down.hrq_s")[:n_pre_dn].tobytes(),
                    )
                    self.assertEqual(
                        r_out.read_numpy(f"{exp}.down.hrq_su")[:n_pre_dn].tobytes(),
                        r_base.read_numpy(f"{exp}.down.hrq_su")[:n_pre_dn].tobytes(),
                    )
                w_gu4 = r_out.read_numpy(f"{exp}.gate_up.hrq_w_t4")
                self.assertEqual(w_gu4.shape, (5, 2 * mi, (h // DL1_BLOCK_WEIGHTS) * spec.bytes_per_blk))
                q_gu_full = r_out.unpack_split_proj_np(f"{exp}.gate_up", gu_counts_all[li])
                self.assertEqual(q_gu_full.shape, (ne, 2 * mi, h))
                self.assertEqual(
                    q_gu_full[n_pre_gu:].tolist(),
                    unpack_dl1_stream_np(w_gu4, "dl1_4b").tolist(),
                )


if __name__ == "__main__":
    unittest.main()
