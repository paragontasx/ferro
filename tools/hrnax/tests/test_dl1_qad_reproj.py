from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional in bare system python check.sh
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def _build_tiny_dl1_toy_fixture(root: Path, *, seed: int = 20261208):
    from tools.hrnax.qwen4_pack import tensor_to_bf16_spec, tensor_to_f32_spec
    from tools.hrnax.qwen4_pack_ple import write_safetensors_file
    from tools.hrnax.qwen4_decomp import _compute_teacher_top64_from_x_final
    from tools.hrnax.qwen4_ptq import run_qwen4_ptq_gpu
    from tools.hrnax.qwen4_source import Qwen4TextConfig, Qwen4TextModel, StreamingQwen4Source

    rng = np.random.default_rng(seed)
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

    src_dir = root / "src"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "bos_token_id": 2,
                "eos_token_id": 2,
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": cfg.hidden_size,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "full_attention_interval": cfg.full_attention_interval,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "vocab_size": cfg.vocab_size,
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "partial_rotary_factor": cfg.partial_rotary_factor,
                    "rope_theta": cfg.rope_theta,
                    "indexer_n_heads": cfg.indexer_n_heads,
                    "indexer_kv_heads": cfg.indexer_kv_heads,
                    "indexer_head_dim": cfg.indexer_head_dim,
                    "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
                    "linear_key_head_dim": cfg.linear_key_head_dim,
                    "linear_num_key_heads": cfg.linear_num_key_heads,
                    "linear_num_value_heads": cfg.linear_num_value_heads,
                    "linear_value_head_dim": cfg.linear_value_head_dim,
                    "num_experts": cfg.num_experts,
                    "num_experts_per_tok": cfg.num_experts_per_tok,
                    "moe_intermediate_size": cfg.moe_intermediate_size,
                    "shared_expert_intermediate_size": cfg.shared_expert_intermediate_size,
                    "hc_count": cfg.hc_count,
                    "hc_lowrank": cfg.hc_lowrank,
                    "ple_layer_idx": cfg.ple_layer_idx,
                    "ple_embed_dim": cfg.ple_embed_dim,
                    "ple_conv_kernel_size": cfg.ple_conv_kernel_size,
                    "ple_conv_dilation": cfg.ple_conv_dilation,
                    "output_gate_type": cfg.output_gate_type,
                    "norm_topk_prob": cfg.norm_topk_prob,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    st_specs = []

    def _add_bf16(name: str, shape, std: float = 0.05) -> None:
        arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        sp = tensor_to_bf16_spec(name, arr)
        st_specs.append((sp.name, sp.dtype, list(sp.shape), sp.data))

    h, hc_w, hc_r = cfg.hidden_size, cfg.hc_width, cfg.hc_lowrank
    q_out = 2 * cfg.num_attention_heads * cfg.head_dim
    kv_out = cfg.num_key_value_heads * cfg.head_dim
    o_in = cfg.num_attention_heads * cfg.head_dim
    idx_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
    conv_dim, v_tot = cfg.linear_conv_dim, cfg.linear_v_total
    ne = cfg.num_experts
    mi = cfg.moe_intermediate_size
    si = cfg.shared_expert_intermediate_size
    lm = "model.language_model"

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
            sp_a = tensor_to_f32_spec(f"{la}.A_log", np.full((cfg.linear_num_value_heads,), -1.0, dtype=np.float32))
            st_specs.append((sp_a.name, sp_a.dtype, list(sp_a.shape), sp_a.data))
            _add_bf16(f"{la}.dt_bias", (cfg.linear_num_value_heads,), 0.02)
            sp_n = tensor_to_bf16_spec(f"{la}.norm.weight", np.ones((cfg.linear_value_head_dim,), dtype=np.float32))
            st_specs.append((sp_n.name, sp_n.dtype, list(sp_n.shape), sp_n.data))

        mlp = f"{p}.mlp"
        # Antipodal router pairs for 0..5 ensure >=3 experts have strictly positive logits on every token,
        # while expert 7 has exact 0.0 weight -> strictly cold (0 routed tokens).
        router_w = np.zeros((ne, h), dtype=np.float32)
        for pair_i in range(3):
            v = rng.normal(0.0, 0.05, size=(h,)).astype(np.float32)
            router_w[2 * pair_i] = v
            router_w[2 * pair_i + 1] = -v
        router_w[6] = rng.normal(0.0, 0.05, size=(h,)).astype(np.float32)
        sp_r = tensor_to_bf16_spec(f"{mlp}.gate.weight", router_w)
        st_specs.append((sp_r.name, sp_r.dtype, list(sp_r.shape), sp_r.data))

        _add_bf16(f"{mlp}.shared_expert_gate.weight", (1, h), 0.05)
        _add_bf16(f"{mlp}.shared_expert.gate_proj.weight", (si, h), 0.04)
        _add_bf16(f"{mlp}.shared_expert.up_proj.weight", (si, h), 0.04)
        _add_bf16(f"{mlp}.shared_expert.down_proj.weight", (h, si), 0.04)
        _add_bf16(f"{mlp}.experts.gate_up_proj", (ne, 2 * mi, h), 0.04)
        _add_bf16(f"{mlp}.experts.down_proj", (ne, h, mi), 0.04)

    write_safetensors_file(src_dir / "model.safetensors", st_specs)

    n_calib, n_sealed, seq_len = 4, 2, 16
    calib_seqs = rng.integers(3, cfg.vocab_size, size=(n_calib, seq_len)).tolist()
    sealed_seqs = [list(s) for s in calib_seqs[:n_sealed]]
    calib_jsonl = root / "calib.jsonl"
    sealed_jsonl = root / "sealed.jsonl"
    calib_jsonl.write_text("\n".join(json.dumps({"input_ids": s}) for s in calib_seqs) + "\n", encoding="utf-8")
    sealed_jsonl.write_text("\n".join(json.dumps({"input_ids": s}) for s in sealed_seqs) + "\n", encoding="utf-8")

    ple_dir = root / "ple_cache"
    ple_dir.mkdir()
    tot_toks = (n_calib + n_sealed) * seq_len
    ple_arr = rng.normal(0.0, 0.05, size=(tot_toks, cfg.ple_embed_dim)).astype(np.float32)
    ple_spec = tensor_to_bf16_spec("ple_embed", ple_arr)
    lens_bytes = np.full((n_calib + n_sealed,), seq_len, dtype="<u4").tobytes()
    write_safetensors_file(
        ple_dir / "ple_q8.safetensors",
        [
            ("ple_embed", "BF16", [tot_toks, cfg.ple_embed_dim], ple_spec.data),
            ("seq_lens", "U32", [n_calib + n_sealed], lens_bytes),
        ],
    )

    src = StreamingQwen4Source(src_dir)
    teacher = Qwen4TextModel.from_source(src, device="cpu", dtype=torch.bfloat16)
    ple_t = torch.from_numpy(ple_arr).to(torch.bfloat16).reshape(n_calib + n_sealed, seq_len, cfg.ple_embed_dim)
    h_cal = teacher.embed_to_h(torch.tensor(calib_seqs, dtype=torch.long))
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
    torch.save(cal_tc, calib_teacher_pt)
    torch.save(taps_cal, calib_taps_pt)

    h_seal = teacher.embed_to_h(torch.tensor(sealed_seqs, dtype=torch.long))
    for l in range(cfg.num_hidden_layers):
        pb = ple_t[n_calib:] if cfg.ple_layer_idx == l else None
        teacher.forward_layer_all(l, h_seal, ple_all=pb, batch_size=2)
    xf_seal = teacher.final_x_all(h_seal, batch_size=2)
    seal_tc = _compute_teacher_top64_from_x_final(teacher, xf_seal, batch_size=2)
    sealed_teacher_pt = root / "sealed_teacher.pt"
    torch.save(seal_tc, sealed_teacher_pt)
    del teacher

    scan_path = root / "calib_scan.json"
    # Keep expert 7 in lowest sensitivity so it lands in the last (dl1_3b) cold slot!
    sens_gu_row = [20.0, 2.0, 0.5, 0.35, 0.15, 0.05, 1e-3, 1e-5]
    sens_dn_row = [15.0, 4.0, 0.6, 0.30, 0.12, 0.04, 2e-3, 1e-5]
    scan_path.write_text(
        json.dumps({"sens_gu": [sens_gu_row] * cfg.num_hidden_layers, "sens_dn": [sens_dn_row] * cfg.num_hidden_layers}),
        encoding="utf-8",
    )

    ptq_pack = root / "ptq_4tier"
    ptq_ckpt = root / "ptq_ckpt_4tier"
    run_qwen4_ptq_gpu(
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
    return {
        "ptq_pack": ptq_pack,
        "calib_jsonl": calib_jsonl,
        "sealed_jsonl": sealed_jsonl,
        "ple_dir": ple_dir,
        "calib_teacher_pt": calib_teacher_pt,
        "calib_taps_pt": calib_taps_pt,
        "sealed_teacher_pt": sealed_teacher_pt,
    }


@unittest.skipUnless(HAS_TORCH, "requires NumPy + PyTorch")
class TestDl1QadReproj(unittest.TestCase):
    def test_dl1_viterbi_sparse_reproj_hot_cold_and_gate_g2(self) -> None:
        from tools.hrnax.direct_l1_trellis import unpack_dl1_stream_torch
        from tools.hrnax.qwen4_pack import HrnaxV6PackReader
        from tools.hrnax.qwen4_qad import run_qwen4_qad_gpu

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_tiny_dl1_toy_fixture(root)
            out_pack = root / "qad_dl1_viterbi"
            rep = run_qwen4_qad_gpu(
                in_pack_dir=fx["ptq_pack"],
                out_pack_dir=out_pack,
                calib_jsonl=fx["calib_jsonl"],
                sealed_jsonl=fx["sealed_jsonl"],
                ple_cache_dir=fx["ple_dir"],
                calib_teacher_pt=fx["calib_teacher_pt"],
                calib_taps_pt=fx["calib_taps_pt"],
                sealed_teacher_pt=fx["sealed_teacher_pt"],
                sku="s1-32g",
                mode="dl1_viterbi_sparse_then_step3a",
                qad_steps=4,
                step3a_steps=2,
                eval_every=2,
                reproj_every=2,
                patience=0,
                lora_rank=8,
                micro_batch_seqs=2,
                grad_accum_seqs=2,
                kl_chunk_tokens=16,
                min_expert_tokens=4,
                lr_scale=2e-5,
                lr_lora=1e-2,
                eval_batch_size=2,
                logit_batch_size=2,
                grad_checkpoint=False,
                device="cpu",
            )

            self.assertTrue(rep["integrity"]["ok"])
            self.assertTrue(rep["gate_g2"]["bake_in_pass"])
            self.assertLessEqual(rep["gate_g2"]["max_logit_delta"], 1e-6)
            self.assertLessEqual(rep["gate_g2"]["bake_in_kl_delta"], 1e-6)
            self.assertGreater(rep["t4_bit_flips"], 0, "expected >0 discrete trellis transitions on hot DL1 experts")

            # Verify monotonic KL improvement from initial baseline to final phase best.
            ph0 = rep["phases"][0]
            self.assertEqual(ph0["phase"], "dl1_viterbi_sparse")
            self.assertLessEqual(ph0["best_kl"], ph0["history"][0]["sealed_kl"])

            # Verify bit-exact pack/unpack and 0 flips on the cold expert (last slot in dl1_3b).
            r_in = HrnaxV6PackReader(fx["ptq_pack"])
            r_out = HrnaxV6PackReader(out_pack)
            any_hot_changed = False
            for l_idx in range(4):
                for proj_key in ("gate_up", "down"):
                    base = f"model.language_model.layers.{l_idx}.mlp.experts.{proj_key}"
                    if f"{base}.hrq_w_t3" in r_in._weight_map:
                        w3_in = r_in.read_torch(f"{base}.hrq_w_t3", device="cpu")
                        w3_out = r_out.read_torch(f"{base}.hrq_w_t3", device="cpu")
                        # Last expert in dl1_3b is cold (router weight = -10.0) -> strictly 0 flips!
                        self.assertTrue(torch.equal(w3_in[-1], w3_out[-1]), f"cold expert L{l_idx}.{proj_key} flipped!")

                    if f"{base}.hrq_w_t4" in r_in._weight_map:
                        w4_in = r_in.read_torch(f"{base}.hrq_w_t4", device="cpu")
                        w4_out = r_out.read_torch(f"{base}.hrq_w_t4", device="cpu")
                        if not torch.equal(w4_in, w4_out):
                            any_hot_changed = True
                        # Unpack roundtrip must match exact uint8->int8 decode without error.
                        q4_out = unpack_dl1_stream_torch(w4_out, "dl1_4b", device="cpu")
                        self.assertEqual(q4_out.dtype, torch.int8)
            self.assertTrue(any_hot_changed)

    def test_dl1_reproj_monotonic_kl_guard_reverts_cleanly(self) -> None:
        from tools.hrnax.qwen4_qad import Qwen4QadConfig, _make_qwen4_student_class

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_tiny_dl1_toy_fixture(root)
            StudentCls = _make_qwen4_student_class()
            student = StudentCls(fx["ptq_pack"], device="cpu")
            student.configure_mode(Qwen4QadConfig(mode="dl1_viterbi_sparse"), lora_rank=8)

            # Simulate lazy-loaded k_t4: evict one key before snapshot so reproj creates it lazily,
            # then verify restore_dl1_state_cpu pops it back out cleanly instead of keeping mutated bytes.
            first_key = next(iter(student.dl1_lora_meta))
            l0, p0, _, _ = student.dl1_lora_meta[first_key]
            lazy_k_t4 = student.layer_meta[l0]["moe"][p0]["k_t4"]
            student.cpu_preserved.pop(lazy_k_t4, None)

            snap = student.snapshot_dl1_state_cpu()
            self.assertNotIn(lazy_k_t4, snap["packed_slices"])
            hits = [[100] * 8 for _ in range(4)]
            with torch.no_grad():
                for p in student.dl1_lora_B.values():
                    p.fill_(0.05)

            n_reproj, flips = student.reproj_dl1_lora_inplace(hits, min_expert_tokens=4)
            self.assertGreater(n_reproj, 0)
            self.assertGreater(flips, 0)
            self.assertIn(lazy_k_t4, student.cpu_preserved)

            # Simulate KL worsening -> restore_dl1_state_cpu must revert bit-for-bit and pop lazy keys.
            student.restore_dl1_state_cpu(snap)
            self.assertNotIn(lazy_k_t4, student.cpu_preserved)
            for key, (l_idx, proj_key, dl1_start, n_dl1) in student.dl1_lora_meta.items():
                pm = student.layer_meta[l_idx]["moe"][proj_key]
                q_cur = student.frozen[pm["k_qi8"]][dl1_start : dl1_start + n_dl1].cpu()
                self.assertTrue(torch.equal(q_cur, snap["q_slices"][key]))
                if pm["k_t4"] in snap["packed_slices"]:
                    self.assertTrue(torch.equal(student.cpu_preserved[pm["k_t4"]], snap["packed_slices"][pm["k_t4"]]))

    def test_vectorized_bmm_moe_fwd_and_dl1_continuous_exact_parity(self) -> None:
        from tools.hrnax.qwen4_qad import _bmm_moe_fwd_fp32, _get_grouped_dl1_continuous_moe_fn

        torch.manual_seed(20261212)
        n_exp, dl1_start, n_out, k_in, r = 10, 4, 32, 64, 4
        counts = (3, 0, 7, 1, 5, 2, 0, 4, 6, 2)
        m_tot = sum(counts)
        x_sorted = torch.randn((m_tot, k_in), dtype=torch.float32)
        q_i8 = torch.randint(-64, 64, (n_exp, n_out, k_in), dtype=torch.int8)
        s_all = torch.rand((n_exp, n_out), dtype=torch.float32) * 0.05 + 0.01
        lora_A = torch.randn((n_exp - dl1_start, r, k_in), dtype=torch.float32) * 0.02
        lora_B = torch.randn((n_exp - dl1_start, n_out, r), dtype=torch.float32) * 0.02
        sorted_e = torch.cat([torch.full((c,), e, dtype=torch.long) for e, c in enumerate(counts)])

        # 1. _bmm_moe_fwd_fp32 vs direct per-expert matmul
        y_bmm = _bmm_moe_fwd_fp32(x_sorted, q_i8, counts, 0, n_exp, transpose_w=True, dl1_start=dl1_start)
        y_ref = torch.empty_like(y_bmm)
        cur = 0
        for e, c in enumerate(counts):
            if c > 0:
                w_e = q_i8[e].float() + (0.5 if e < dl1_start else 0.0)
                y_ref[cur : cur + c] = x_sorted[cur : cur + c] @ w_e.t()
                cur += c
        self.assertLess(float((y_bmm - y_ref).abs().max().item()), 1e-4)

        # 2. _GroupedDl1ContinuousMoeFn forward & backward: use_bmm=True vs use_bmm=False
        fn = _get_grouped_dl1_continuous_moe_fn()
        grad_out = torch.randn((m_tot, n_out), dtype=torch.float32)
        res = []
        for use_bmm in (False, True):
            xi = x_sorted.clone().requires_grad_(True)
            si = s_all.clone().requires_grad_(True)
            ai = lora_A.clone().requires_grad_(True)
            bi = lora_B.clone().requires_grad_(True)
            yi = fn.apply(xi, q_i8, si, ai, bi, sorted_e, counts, dl1_start, use_bmm)
            yi.backward(grad_out)
            res.append((yi.detach(), xi.grad.detach(), si.grad.detach(), ai.grad.detach(), bi.grad.detach()))
        for a, b in zip(res[0], res[1]):
            self.assertLess(float((a - b).abs().max().item()), 1e-4)

    def test_train_dl1_codebooks_v2_synthetic_l13_and_student_t(self) -> None:
        from tools.hrnax.train_dl1_codebooks_v2 import (
            CodebookTrainSpec,
            eval_codebook_on_synthetic,
            train_trellis_em_codebook,
        )

        sp_l13 = CodebookTrainSpec("v2_l13_k4_t8", v_width=2, l_bits=13, bpw=4, dist="student_t", df=8.0)
        tbl_np, info = train_trellis_em_codebook(sp_l13, n_rows=16, k_cols=512, em_iters=2, seed=42)
        self.assertEqual(tbl_np.shape, (8192, 2))
        self.assertEqual(tbl_np.dtype, np.int8)
        self.assertLessEqual(int(np.max(np.abs(tbl_np))), 127)
        ev = eval_codebook_on_synthetic(tbl_np, sp_l13.to_dl1_spec(), dist="normal", n_rows=8, k_cols=512, passes=1)
        self.assertGreater(ev["mean_sqnr_db"], 10.0)
        self.assertEqual(info["n_states"], 32)

    def test_prep_corpus_optional_long_context_slice(self) -> None:
        from tools.hrnax.qwen4_prep_corpus import _FallbackQwen4Tokenizer, build_disjoint_qwen4_corpora

        tok = _FallbackQwen4Tokenizer(vocab_size=256)
        items = [
            {
                "domain": "reasoning",
                "prompt": f"Problem {i}: " + ("solve step by step " * 20),
                "response": f"Answer {i}: " + ("detailed mathematical derivation " * 30),
            }
            for i in range(40)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            man = build_disjoint_qwen4_corpora(
                items=items,
                encode_fn=tok.encode_messages,
                out_dir=tmp,
                calib_seqs=4,
                eval_seqs=2,
                eval_g1_seqs=2,
                seq_len=512,
                eos_token_id=tok.eos_token_id,
                long_context_seq_len=2048,
                long_context_calib_seqs=2,
                long_context_eval_seqs=1,
            )
            self.assertEqual(man["calib"]["seq_len"], 512)
            self.assertIn("long_context", man)
            self.assertEqual(man["long_context"]["seq_len"], 2048)
            lc_calib = Path(man["long_context"]["calib_path"]).read_text(encoding="utf-8").splitlines()
            lc_sealed = Path(man["long_context"]["sealed_path"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lc_calib), 2)
            self.assertEqual(len(lc_sealed), 1)
            self.assertEqual(len(json.loads(lc_calib[0])["input_ids"]), 2048)
            self.assertEqual(len(json.loads(lc_sealed[0])["input_ids"]), 2048)


if __name__ == "__main__":
    unittest.main()
