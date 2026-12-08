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
                    "rope_parameters": {
                        "rope_theta": cfg.rope_theta,
                        "partial_rotary_factor": cfg.partial_rotary_factor,
                        "mrope_section": [3, 3, 2],
                    },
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

    @unittest.skipIf(_np is None or _torch is None, "requires NumPy + PyTorch")
    def test_four_tier_dl1_ptq_ferro_admit_and_qad_gate_g2(self) -> None:
        import subprocess
        from tools.hrnax.qwen4_decomp import _compute_teacher_top64_from_x_final
        from tools.hrnax.qwen4_prep_corpus import Qwen4TokenizerAdapter
        from tools.hrnax.qwen4_ptq import run_qwen4_ptq_gpu
        from tools.hrnax.qwen4_qad import run_qwen4_qad_gpu
        from tools.hrnax.qwen4_source import Qwen4TextModel, StreamingQwen4Source

        pack_s1 = Path("/Users/inference/hive-exl3-data/packs/qwen4-35b-a3b-dl1-s1")
        if pack_s1.is_dir():
            adapter = Qwen4TokenizerAdapter(str(pack_s1), require_official_template=True)
            self.assertIn(adapter.template_engine, ("native_hf", "official_jinja"))
            ids = adapter.encode_messages(
                [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
                effort="low",
            )
            self.assertGreater(len(ids), 4)

        _torch.manual_seed(20261206)
        rng = _np.random.default_rng(20261206)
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
            src_dir = root / "bf16_src"
            src_dir.mkdir()
            raw_cfg = {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "bos_token_id": 2,
                "eos_token_id": 2,
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": h,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "full_attention_interval": cfg.full_attention_interval,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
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

            src = StreamingQwen4Source(src_dir)
            teacher = Qwen4TextModel.from_source(src, device="cpu", dtype=_torch.bfloat16)
            # 40 GiB path: layer-streamed shell + per-layer loads must be bit-identical to the full load.
            shell = Qwen4TextModel.from_source_streaming_shell(src, device="cpu", dtype=_torch.bfloat16)
            self.assertTrue(all(x is None for x in shell.layers))
            self.assertTrue(_torch.equal(shell.embed_tokens, teacher.embed_tokens))
            self.assertTrue(_torch.equal(shell.lm_head, teacher.lm_head))
            for l_chk in range(cfg.num_hidden_layers):
                ld_chk = Qwen4TextModel.load_layer_from_source(src, l_chk, device="cpu", dtype=_torch.bfloat16)
                self.assertEqual(ld_chk["attn_type"], teacher.layers[l_chk]["attn_type"])
                for gk in ("router", "gate_up", "down", "shared_down"):
                    self.assertTrue(_torch.equal(ld_chk["moe"][gk], teacher.layers[l_chk]["moe"][gk]))
            del shell
            ple_t = _torch.from_numpy(ple_arr).to(_torch.bfloat16).reshape(n_calib + n_sealed, seq_len, cfg.ple_embed_dim)
            h_cal = teacher.embed_to_h(_torch.tensor(calib_seqs, dtype=_torch.long))
            taps_cal = {}
            for l in range(cfg.num_hidden_layers):
                pb = ple_t[:n_calib] if cfg.ple_layer_idx == l else None
                _, tap_l = teacher.forward_layer_all(l, h_cal, ple_all=pb, batch_size=2, capture_x_attn=(l == 2))
                if tap_l is not None:
                    taps_cal[f"layer_{l}"] = tap_l
            xf_cal = teacher.final_x_all(h_cal, batch_size=2)
            cal_tc = _compute_teacher_top64_from_x_final(teacher, xf_cal, batch_size=2)
            calib_teacher_pt = root / "calib_teacher.pt"
            calib_taps_pt = root / "calib_taps.pt"
            _torch.save(cal_tc, calib_teacher_pt)
            _torch.save(taps_cal, calib_taps_pt)

            h_seal = teacher.embed_to_h(_torch.tensor(sealed_seqs, dtype=_torch.long))
            for l in range(cfg.num_hidden_layers):
                pb = ple_t[n_calib:] if cfg.ple_layer_idx == l else None
                teacher.forward_layer_all(l, h_seal, ple_all=pb, batch_size=2)
            xf_seal = teacher.final_x_all(h_seal, batch_size=2)
            seal_tc = _compute_teacher_top64_from_x_final(teacher, xf_seal, batch_size=2)
            sealed_teacher_pt = root / "sealed_teacher.pt"
            _torch.save(seal_tc, sealed_teacher_pt)
            del teacher

            # Create steep asymmetric sensitivities so MCKP allocates asymmetric 4-tier [T8, T6, dl1_4b, dl1_3b]
            scan_path = root / "calib_scan.json"
            sens_gu_row = [1e-4, 1e-4, 0.05, 0.15, 0.35, 0.5, 2.0, 20.0]
            sens_dn_row = [2e-4, 1e-4, 0.04, 0.12, 0.30, 0.6, 4.0, 15.0]
            scan_path.write_text(
                json.dumps(
                    {
                        "sens_gu": [sens_gu_row] * cfg.num_hidden_layers,
                        "sens_dn": [sens_dn_row] * cfg.num_hidden_layers,
                    }
                ),
                encoding="utf-8",
            )

            ptq_pack = root / "ptq_4tier"
            ptq_ckpt = root / "ptq_ckpt_4tier"
            ptq_rep = run_qwen4_ptq_gpu(
                model_dir=src_dir,
                calib_jsonl=calib_jsonl,
                ple_cache_dir=ple_dir,
                ckpt_dir=ptq_ckpt,
                out_pack_dir=ptq_pack,
                sku="s1-32g",
                calib_scan_json=scan_path,
                sealed_jsonl=sealed_jsonl,
                sealed_teacher_pt=sealed_teacher_pt,
                allow_t5_override=False,
                t4_codec="dl1_4b",
                t3_codec="dl1_3b",
                dl1_lookahead=4,
                dl1_passes=1,
                dl1_cd_iters=1,
                gha_iters_t4=0,
                cd_iters_t4=1,
                cd_iters_hi=1,
                macro_seqs=2,
                batch_size=2,
                logit_batch_size=2,
                expert_batch_gu=4,
                expert_batch_dn=4,
                head_chunk_rows=128,
                asymmetric_gu_dn_override=True,
                normalize_layers=True,
                dn_gu_kl_ratio_override=0.697,
                device="cpu",
            )
            self.assertTrue(ptq_rep["integrity"]["ok"])
            r_ptq = HrnaxV6PackReader(ptq_pack)
            qcfg = r_ptq.quantization_config
            self.assertEqual(qcfg["t4_codec"], "dl1_4b")
            self.assertEqual(qcfg["t3_codec"], "dl1_3b")
            tc = qcfg.get("expert_tier_counts") or qcfg.get("expert_gu_tier_counts")
            self.assertTrue(all(len(row) == 4 for row in tc))
            self.assertGreater(sum(row[3] for row in tc), 0)
            self.assertGreater(sum(row[2] for row in tc), 0)
            self.assertIn("per_seq_kl", ptq_rep["sealed_eval"])
            self.assertIn("per_seq_top1", ptq_rep["sealed_eval"])

            ferro_bin = Path("/Users/inference/hive-exl3-data/builds/hivengine-cptc-dl1-ferro")
            ple_ext = root / "ext_ple.safetensors"
            w_ple_stub = tensor_to_bf16_spec("weight", _np.zeros((16, 8), dtype=_np.float32))
            write_safetensors_file(ple_ext, [("weight", "BF16", [16, 8], w_ple_stub.data)])
            admit_extra = ["--ple-path", str(ple_ext)]
            if ferro_bin.is_file():
                res_admit = subprocess.run(
                    [str(ferro_bin), "admit", *admit_extra, str(ptq_pack)], capture_output=True, text=True, check=False
                )
                self.assertEqual(res_admit.returncode, 0, res_admit.stderr + res_admit.stdout)
                self.assertIn("ADMITTED", res_admit.stdout)

            qad_pack = root / "qad_4tier"
            qad_rep_path = root / "gate_g2_4tier.json"
            g2_rep = run_qwen4_qad_gpu(
                in_pack_dir=ptq_pack,
                out_pack_dir=qad_pack,
                calib_jsonl=calib_jsonl,
                sealed_jsonl=sealed_jsonl,
                ple_cache_dir=ple_dir,
                calib_teacher_pt=calib_teacher_pt,
                calib_taps_pt=calib_taps_pt,
                sealed_teacher_pt=sealed_teacher_pt,
                sku="s1-32g",
                mode="step3a",
                report_out=qad_rep_path,
                qad_steps=0,
                step3a_steps=2,
                eval_every=1,
                patience=0,
                micro_batch_seqs=2,
                grad_accum_seqs=2,
                kl_chunk_tokens=16,
                eval_batch_size=2,
                logit_batch_size=2,
                grad_checkpoint=True,
                device="cpu",
            )
            self.assertTrue(g2_rep["integrity"]["ok"])
            self.assertTrue(g2_rep["gate_g2"]["bake_in_pass"])
            self.assertEqual(g2_rep["t4_bit_flips"], 0)
            self.assertLessEqual(g2_rep["gate_g2"]["max_logit_delta"], 1e-6)
            self.assertLessEqual(g2_rep["gate_g2"]["bake_in_kl_delta"], 1e-6)

            # Same QAD with the MoE int8 banks forced through the CPU-offload code path (40 GiB GPUs).
            qad_pack_off = root / "qad_4tier_offload"
            g2_off = run_qwen4_qad_gpu(
                in_pack_dir=ptq_pack,
                out_pack_dir=qad_pack_off,
                calib_jsonl=calib_jsonl,
                sealed_jsonl=sealed_jsonl,
                ple_cache_dir=ple_dir,
                calib_teacher_pt=calib_teacher_pt,
                calib_taps_pt=calib_taps_pt,
                sealed_teacher_pt=sealed_teacher_pt,
                sku="s1-32g",
                mode="step3a",
                report_out=root / "gate_g2_4tier_offload.json",
                qad_steps=0,
                step3a_steps=2,
                eval_every=1,
                patience=0,
                micro_batch_seqs=2,
                grad_accum_seqs=2,
                kl_chunk_tokens=16,
                eval_batch_size=2,
                logit_batch_size=2,
                grad_checkpoint=True,
                device="cpu",
                offload_moe_q_cpu=True,
            )
            self.assertTrue(g2_off["gate_g2"]["bake_in_pass"])
            self.assertLessEqual(g2_off["gate_g2"]["max_logit_delta"], 1e-6)
            self.assertAlmostEqual(
                g2_off["gate_g2"]["exported_pack_kl"], g2_rep["gate_g2"]["exported_pack_kl"], places=9
            )

            if ferro_bin.is_file():
                res_admit2 = subprocess.run(
                    [str(ferro_bin), "admit", *admit_extra, str(qad_pack)], capture_output=True, text=True, check=False
                )
                self.assertEqual(res_admit2.returncode, 0, res_admit2.stderr + res_admit2.stdout)
                self.assertIn("ADMITTED", res_admit2.stdout)

    def test_q1_dl1_policy_is_pure_three_tier_q1_trunk(self) -> None:
        from tools.hrnax.qwen4_ptq import normalize_qwen4_sku, resolve_qwen4_sku_policy

        self.assertEqual(normalize_qwen4_sku("q1_dl1"), "q1-dl1")
        cfg = Qwen4TextConfig.tiny()
        pol = resolve_qwen4_sku_policy("q1-dl1", cfg, t4_codec="dl1_4b")
        self.assertEqual(pol["sku"], "q1-dl1")
        self.assertEqual(pol["shared_expert_tier"], "bf16")
        self.assertEqual(pol["head_tier"], "t8")
        self.assertFalse(pol["int8_embed"])
        self.assertEqual(set(pol["attn_tiers"]), {"bf16"})
        self.assertEqual(tuple(pol["allowed_expert_tiers"]), ("t4", "t6", "t8"))
        self.assertIsNone(pol["t3_codec"])
        self.assertTrue(pol["asymmetric_gu_dn"])
        self.assertAlmostEqual(pol["dn_gu_kl_ratio"], 0.697)
        with self.assertRaises(ValueError):
            resolve_qwen4_sku_policy("q1-dl1", cfg, t4_codec="dl1_4b", t3_codec="dl1_3b")
        with self.assertRaises(ValueError):
            resolve_qwen4_sku_policy("q1-dl1", cfg, t4_codec="dl1_4b", allow_t5_override=True)

    @unittest.skipIf(_np is None or _torch is None, "requires NumPy + PyTorch")
    def test_q1_dl1_ptq_ferro_admit_and_qad_gate_g2(self) -> None:
        import subprocess
        from tools.hrnax.qwen4_decomp import _compute_teacher_top64_from_x_final
        from tools.hrnax.qwen4_prep_corpus import Qwen4TokenizerAdapter
        from tools.hrnax.qwen4_ptq import run_qwen4_ptq_gpu
        from tools.hrnax.qwen4_qad import run_qwen4_qad_gpu
        from tools.hrnax.qwen4_source import Qwen4TextModel, StreamingQwen4Source

        _torch.manual_seed(20261206)
        rng = _np.random.default_rng(20261206)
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
            src_dir = root / "bf16_src"
            src_dir.mkdir()
            raw_cfg = {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "bos_token_id": 2,
                "eos_token_id": 2,
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": h,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "full_attention_interval": cfg.full_attention_interval,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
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

            src = StreamingQwen4Source(src_dir)
            teacher = Qwen4TextModel.from_source(src, device="cpu", dtype=_torch.bfloat16)
            # 40 GiB path: layer-streamed shell + per-layer loads must be bit-identical to the full load.
            shell = Qwen4TextModel.from_source_streaming_shell(src, device="cpu", dtype=_torch.bfloat16)
            self.assertTrue(all(x is None for x in shell.layers))
            self.assertTrue(_torch.equal(shell.embed_tokens, teacher.embed_tokens))
            self.assertTrue(_torch.equal(shell.lm_head, teacher.lm_head))
            for l_chk in range(cfg.num_hidden_layers):
                ld_chk = Qwen4TextModel.load_layer_from_source(src, l_chk, device="cpu", dtype=_torch.bfloat16)
                self.assertEqual(ld_chk["attn_type"], teacher.layers[l_chk]["attn_type"])
                for gk in ("router", "gate_up", "down", "shared_down"):
                    self.assertTrue(_torch.equal(ld_chk["moe"][gk], teacher.layers[l_chk]["moe"][gk]))
            del shell
            ple_t = _torch.from_numpy(ple_arr).to(_torch.bfloat16).reshape(n_calib + n_sealed, seq_len, cfg.ple_embed_dim)
            h_cal = teacher.embed_to_h(_torch.tensor(calib_seqs, dtype=_torch.long))
            taps_cal = {}
            for l in range(cfg.num_hidden_layers):
                pb = ple_t[:n_calib] if cfg.ple_layer_idx == l else None
                _, tap_l = teacher.forward_layer_all(l, h_cal, ple_all=pb, batch_size=2, capture_x_attn=(l == 2))
                if tap_l is not None:
                    taps_cal[f"layer_{l}"] = tap_l
            xf_cal = teacher.final_x_all(h_cal, batch_size=2)
            cal_tc = _compute_teacher_top64_from_x_final(teacher, xf_cal, batch_size=2)
            calib_teacher_pt = root / "calib_teacher.pt"
            calib_taps_pt = root / "calib_taps.pt"
            _torch.save(cal_tc, calib_teacher_pt)
            _torch.save(taps_cal, calib_taps_pt)

            h_seal = teacher.embed_to_h(_torch.tensor(sealed_seqs, dtype=_torch.long))
            for l in range(cfg.num_hidden_layers):
                pb = ple_t[n_calib:] if cfg.ple_layer_idx == l else None
                teacher.forward_layer_all(l, h_seal, ple_all=pb, batch_size=2)
            xf_seal = teacher.final_x_all(h_seal, batch_size=2)
            seal_tc = _compute_teacher_top64_from_x_final(teacher, xf_seal, batch_size=2)
            sealed_teacher_pt = root / "sealed_teacher.pt"
            _torch.save(seal_tc, sealed_teacher_pt)
            del teacher

            # Create steep asymmetric sensitivities so MCKP allocates asymmetric 4-tier [T8, T6, dl1_4b, dl1_3b]
            scan_path = root / "calib_scan.json"
            sens_gu_row = [1e-4, 1e-4, 0.05, 0.15, 0.35, 0.5, 2.0, 20.0]
            sens_dn_row = [2e-4, 1e-4, 0.04, 0.12, 0.30, 0.6, 4.0, 15.0]
            scan_path.write_text(
                json.dumps(
                    {
                        "sens_gu": [sens_gu_row] * cfg.num_hidden_layers,
                        "sens_dn": [sens_dn_row] * cfg.num_hidden_layers,
                    }
                ),
                encoding="utf-8",
            )

            ptq_pack = root / "ptq_q1dl1"
            ptq_ckpt = root / "ptq_ckpt_q1dl1"
            ptq_rep = run_qwen4_ptq_gpu(
                model_dir=src_dir,
                calib_jsonl=calib_jsonl,
                ple_cache_dir=ple_dir,
                ckpt_dir=ptq_ckpt,
                out_pack_dir=ptq_pack,
                sku="q1-dl1",
                calib_scan_json=scan_path,
                sealed_jsonl=sealed_jsonl,
                sealed_teacher_pt=sealed_teacher_pt,
                allow_t5_override=False,
                t4_codec="dl1_4b",
                t3_codec=None,
                moe_cap_gib=4.6e6 / float(1024**3),
                deltanet_tier_override="bf16",
                early_floor_layers_override=(0,),
                dl1_lookahead=4,
                dl1_passes=1,
                dl1_cd_iters=1,
                gha_iters_t4=0,
                cd_iters_t4=1,
                cd_iters_hi=1,
                macro_seqs=2,
                batch_size=2,
                logit_batch_size=2,
                expert_batch_gu=4,
                expert_batch_dn=4,
                head_chunk_rows=128,
                asymmetric_gu_dn_override=True,
                normalize_layers=True,
                dn_gu_kl_ratio_override=0.697,
                device="cpu",
            )
            self.assertTrue(ptq_rep["integrity"]["ok"])
            r_ptq = HrnaxV6PackReader(ptq_pack)
            qcfg = r_ptq.quantization_config
            self.assertEqual(qcfg["t4_codec"], "dl1_4b")
            self.assertNotIn("t3_codec", qcfg)
            self.assertFalse(qcfg["int8_embed"])
            self.assertEqual(qcfg["head_tier"], "t8")
            self.assertEqual(qcfg["shared_expert_tier"], "bf16")
            self.assertEqual(qcfg["attn_tiers"], ["bf16"] * cfg.num_hidden_layers)
            tc_rows = (qcfg.get("expert_gu_tier_counts") or qcfg.get("expert_tier_counts")) + (
                qcfg.get("expert_dn_tier_counts") or []
            )
            self.assertTrue(all(len(row) == 3 for row in tc_rows))
            gu_rows = qcfg.get("expert_gu_tier_counts") or qcfg.get("expert_tier_counts")
            dn_rows = qcfg.get("expert_dn_tier_counts") or qcfg.get("expert_tier_counts")
            for l_floor in (0, 2, 3):
                self.assertEqual(gu_rows[l_floor][2], 0)
                self.assertEqual(dn_rows[l_floor][2], 0)
            self.assertGreater(gu_rows[1][2] + dn_rows[1][2], 0)
            self.assertIn("per_seq_kl", ptq_rep["sealed_eval"])
            self.assertIn("per_seq_top1", ptq_rep["sealed_eval"])

            ferro_bin = Path("/Users/inference/hive-exl3-data/builds/hivengine-cptc-dl1-ferro")
            ple_ext = root / "ext_ple.safetensors"
            w_ple_stub = tensor_to_bf16_spec("weight", _np.zeros((16, 8), dtype=_np.float32))
            write_safetensors_file(ple_ext, [("weight", "BF16", [16, 8], w_ple_stub.data)])
            admit_extra = ["--ple-path", str(ple_ext)]
            if ferro_bin.is_file():
                res_admit = subprocess.run(
                    [str(ferro_bin), "admit", *admit_extra, str(ptq_pack)], capture_output=True, text=True, check=False
                )
                self.assertEqual(res_admit.returncode, 0, res_admit.stderr + res_admit.stdout)
                self.assertIn("ADMITTED", res_admit.stdout)

            qad_pack = root / "qad_q1dl1"
            qad_rep_path = root / "gate_g2_q1dl1.json"
            g2_rep = run_qwen4_qad_gpu(
                in_pack_dir=ptq_pack,
                out_pack_dir=qad_pack,
                calib_jsonl=calib_jsonl,
                sealed_jsonl=sealed_jsonl,
                ple_cache_dir=ple_dir,
                calib_teacher_pt=calib_teacher_pt,
                calib_taps_pt=calib_taps_pt,
                sealed_teacher_pt=sealed_teacher_pt,
                sku="q1-dl1",
                mode="step3a",
                report_out=qad_rep_path,
                qad_steps=0,
                step3a_steps=2,
                eval_every=1,
                patience=0,
                micro_batch_seqs=2,
                grad_accum_seqs=2,
                kl_chunk_tokens=16,
                eval_batch_size=2,
                logit_batch_size=2,
                grad_checkpoint=True,
                device="cpu",
            )
            self.assertTrue(g2_rep["integrity"]["ok"])
            self.assertTrue(g2_rep["gate_g2"]["bake_in_pass"])
            self.assertEqual(g2_rep["t4_bit_flips"], 0)
            self.assertLessEqual(g2_rep["gate_g2"]["max_logit_delta"], 1e-6)
            self.assertLessEqual(g2_rep["gate_g2"]["bake_in_kl_delta"], 1e-6)

            # Same QAD with the MoE int8 banks forced through the CPU-offload code path (40 GiB GPUs).
            qad_pack_off = root / "qad_q1dl1_offload"
            g2_off = run_qwen4_qad_gpu(
                in_pack_dir=ptq_pack,
                out_pack_dir=qad_pack_off,
                calib_jsonl=calib_jsonl,
                sealed_jsonl=sealed_jsonl,
                ple_cache_dir=ple_dir,
                calib_teacher_pt=calib_teacher_pt,
                calib_taps_pt=calib_taps_pt,
                sealed_teacher_pt=sealed_teacher_pt,
                sku="q1-dl1",
                mode="step3a",
                report_out=root / "gate_g2_q1dl1_offload.json",
                qad_steps=0,
                step3a_steps=2,
                eval_every=1,
                patience=0,
                micro_batch_seqs=2,
                grad_accum_seqs=2,
                kl_chunk_tokens=16,
                eval_batch_size=2,
                logit_batch_size=2,
                grad_checkpoint=True,
                device="cpu",
                offload_moe_q_cpu=True,
            )
            self.assertTrue(g2_off["gate_g2"]["bake_in_pass"])
            self.assertLessEqual(g2_off["gate_g2"]["max_logit_delta"], 1e-6)
            self.assertAlmostEqual(
                g2_off["gate_g2"]["exported_pack_kl"], g2_rep["gate_g2"]["exported_pack_kl"], places=9
            )

            if ferro_bin.is_file():
                res_admit2 = subprocess.run(
                    [str(ferro_bin), "admit", *admit_extra, str(qad_pack)], capture_output=True, text=True, check=False
                )
                self.assertEqual(res_admit2.returncode, 0, res_admit2.stderr + res_admit2.stdout)
                self.assertIn("ADMITTED", res_admit2.stdout)

    @unittest.skipIf(_np is None or _torch is None, "requires NumPy + PyTorch")
    def test_mckp_normalized_asymmetric_ple_preference_and_rollout_blend(self) -> None:
        from tools.hrnax.qwen4_prep_corpus import build_disjoint_qwen4_corpora
        from tools.hrnax.qwen4_ptq import (
            DL1_KL_RATIO_VS_T4,
            _load_ple_q8_for_corpora,
            plan_qwen4_ptq_allocation,
            resolve_qwen4_sku_policy,
        )

        # 1. Pure-MoE proxy subtraction check
        self.assertAlmostEqual(DL1_KL_RATIO_VS_T4["dl1_4b"], 0.713731, places=5)
        self.assertAlmostEqual(DL1_KL_RATIO_VS_T4["dl1_3b"], 1.556169, places=5)

        cfg = Qwen4TextConfig()
        g1_mock = {
            "decision": {
                "ple_q8_kl": 0.09879198,
                "t5_gate": {"adopt_t5": True},
                "s1_32g": {
                    "asymmetric_gu_dn": True,
                    "dn_to_gu_kl_ratio": 0.697,
                    "tail_floor_layers": 2,
                    "early_floor_layers": [],
                },
                "summary_kl": {
                    "moe_all_t8": 0.1021405,
                    "moe_all_t6": 0.1218255,
                    "moe_all_t5": 0.1573889,
                    "moe_all_t4": 0.2200191,
                },
            }
        }
        pol = resolve_qwen4_sku_policy(
            "s1-32g",
            cfg,
            g1_mock,
            allow_t5_override=False,
            t4_codec="dl1_4b",
            t3_codec="dl1_3b",
            normalize_layers=True,
            early_floor_layers_override=(0, 1),
        )
        self.assertTrue(pol["asymmetric_gu_dn"])
        self.assertTrue(pol["normalize_layers"])
        self.assertAlmostEqual(pol["dn_gu_kl_ratio"], 0.697, places=6)
        self.assertEqual(pol["early_floor_layers"], [0, 1])
        self.assertLess(pol["tier_mse_proxies"]["t8"], 0.005)
        self.assertAlmostEqual(pol["tier_mse_proxies"]["t6"], 0.1218255 - 0.09879198, places=6)

        # Build synthetic scan where raw sens_dn grows 50x with depth and L0/L1 sens_dn is smaller
        rng = _np.random.default_rng(1234)
        sens_gu = []
        sens_dn = []
        for l in range(cfg.num_hidden_layers):
            base_gu = rng.lognormal(0.0, 0.8, size=cfg.num_experts) * (1000.0 * (1.0 + 0.2 * l))
            base_dn = rng.lognormal(0.0, 0.8, size=cfg.num_experts) * (200.0 * ((1.0 + 0.5 * l) ** 1.5))
            sens_gu.append(base_gu.tolist())
            sens_dn.append(base_dn.tolist())
        plan = plan_qwen4_ptq_allocation(cfg, pol, sens_gu=sens_gu, sens_dn=sens_dn, t4_codec="dl1_4b", t3_codec="dl1_3b")
        gu_c = plan["gu_tier_counts"]
        dn_c = plan["dn_tier_counts"]
        # L0, L1, L38, L39 must have zero T4/T3 due to early_floor=(0,1) + tail_floor=2
        for l in (0, 1, 38, 39):
            self.assertEqual(gu_c[l][2] + gu_c[l][3], 0)
            self.assertEqual(dn_c[l][2] + dn_c[l][3], 0)
        # Because down is half the bytes of gate_up with 0.697 KL ratio (1.394x KL/byte), avg dn bpw > avg gu bpw
        gu_bpw = sum(r[0] * 8 + r[1] * 6 + r[2] * 4 + r[3] * 3 for r in gu_c) / (cfg.num_hidden_layers * cfg.num_experts)
        dn_bpw = sum(r[0] * 8 + r[1] * 6 + r[2] * 4 + r[3] * 3 for r in dn_c) / (cfg.num_hidden_layers * cfg.num_experts)
        self.assertGreater(dn_bpw, gu_bpw)
        self.assertAlmostEqual(plan["avg_bpw"], 4.4533, places=3)

        # 2. _load_ple_q8_for_corpora prefers ple_bf16.safetensors when both exist
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ple_dir = root / "ple"
            ple_dir.mkdir()
            lens_bytes = _np.full((3,), 4, dtype="<u4").tobytes()
            bf16_arr = _np.full((12, 8), 2.0, dtype=_np.float32)
            q8_arr = _np.full((12, 8), 1.0, dtype=_np.float32)
            write_safetensors_file(
                ple_dir / "ple_q8.safetensors",
                [("ple_embed", "BF16", [12, 8], tensor_to_bf16_spec("ple_embed", q8_arr).data), ("seq_lens", "U32", [3], lens_bytes)],
            )
            cal_q8, _ = _load_ple_q8_for_corpora(ple_dir, 2, 1, 4)
            self.assertAlmostEqual(float(cal_q8.float().mean().item()), 1.0, places=3)

            write_safetensors_file(
                ple_dir / "ple_bf16.safetensors",
                [("ple_embed", "BF16", [12, 8], tensor_to_bf16_spec("ple_embed", bf16_arr).data), ("seq_lens", "U32", [3], lens_bytes)],
            )
            cal_bf16, sealed_bf16 = _load_ple_q8_for_corpora(ple_dir, 2, 1, 4)
            self.assertAlmostEqual(float(cal_bf16.float().mean().item()), 2.0, places=3)
            self.assertAlmostEqual(float(sealed_bf16.float().mean().item()), 2.0, places=3)
            # Explicit Q8 path still loads Q8
            cal_exp_q8, _ = _load_ple_q8_for_corpora(ple_dir / "ple_q8.safetensors", 2, 1, 4)
            self.assertAlmostEqual(float(cal_exp_q8.float().mean().item()), 1.0, places=3)

            # 3. build_disjoint_qwen4_corpora blends extra_calib_records strictly into calib with zero EOS/overlap
            items = [{"domain": "prose", "text": f"Doc {i} " + ("word " * 40)} for i in range(40)]

            def _enc(msgs, effort="off", tools=None):
                txt = " ".join(m["content"] for m in msgs)
                return [10 + (ord(c) % 100) for c in txt[:80]]

            extra = [{"input_ids": [50 + (i % 50) for i in range(16)], "domain": "rollout", "effort": "high"}]
            manifest = build_disjoint_qwen4_corpora(
                items=items,
                encode_fn=_enc,
                out_dir=root / "corpora",
                calib_seqs=4,
                eval_seqs=2,
                eval_g1_seqs=1,
                seq_len=16,
                eos_token_id=248044,
                seed=99,
                extra_calib_records=extra,
            )
            self.assertEqual(manifest["extra_calib_records_accepted"], 1)
            self.assertEqual(manifest["calib"]["count"], 4)
            self.assertEqual(manifest["calib"]["domains"].get("rollout"), 1)


if __name__ == "__main__":
    unittest.main()
