"""Streaming per-expert routed-token error evaluator (~72 KB RAM, zero activation buffering)
and whole-model sealed KL / top-1 evaluator with optional teacher top-64 cache export
(`PLAN-hrnax-H1.md` §2 H1.2 item 6 & `DESIGN-hrnax.md` §6.2).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence

from .calibrate import (
    FastInkling2GPU,
    Inkling2ForwardNP,
    _apply_hrnax_linear_np,
    _apply_hrnax_pre_rotated_np,
    _sigmoid_np,
    _softcap_np,
)
from .inkling2_source import (
    SafetensorsStore,
    detect_expert_format,
    load_config,
)
from .quant import dequant_hrnax_torch
from .rotation import full_row_rotate_np, full_row_rotate_torch

# Inkling 2 Mini structural control token IDs.
INKLING_SPECIAL_TOKENS: Dict[str, int] = {
    "<|content_text|>": 200004,
    "<|content_model_end_sampling|>": 200006,
    "<|content_thinking|>": 200008,
    "<|end_message|>": 200010,
    "<|content_invoke_tool_json|>": 200049,
    "<|content_invoke_tool_text|>": 200057,
}


def _log_softmax_f64(logits):
    import numpy as np

    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def eval_per_expert_routed_error(
    src_dir: str,
    pack_dir: str,
    sequences: Sequence[Sequence[int]],
    chunk_experts: int = 32,
    batch_seqs: int = 64,
    torch_device: Optional[str] = None,
) -> Dict[str, Any]:
    """Stream per-expert `rel_rms` of `hrnax-v1` vs original native NVFP4/MXFP8 experts
    on the exact tokens routed to each expert across all 48 visits, with O(L * E) RAM (~72 KB).
    """
    import numpy as np

    if batch_seqs < 1:
        raise ValueError(f"batch_seqs must be >= 1, got {batch_seqs}")

    cfg_src = load_config(src_dir)
    cfg_pack = load_config(pack_dir)
    tc = cfg_src["text_config"]
    qcfg = cfg_pack.get("quantization_config") or {}
    block_size: Optional[int] = qcfg.get("block_size")
    t8_layers = set(int(x) for x in qcfg.get("t8_expert_layers", []))
    t8_down_layers = set(int(x) for x in qcfg.get("t8_down_expert_layers", []))

    n_layers = int(tc["num_hidden_layers"])
    h = int(tc["hidden_size"])
    n_exp = int(tc["n_routed_experts"])
    gate_cap = float(tc["mlp_gate_softcap"])
    up_cap = float(tc["mlp_up_softcap"])

    # Constant-size streaming accumulators (~72 KB total on 24 x 128 Inkling 2 Mini).
    err2 = np.zeros((n_layers, n_exp), dtype=np.float64)
    ref2 = np.zeros((n_layers, n_exp), dtype=np.float64)
    hits = np.zeros((n_layers, n_exp), dtype=np.int64)

    torch_mod = None
    torch_dev = None
    if torch_device is not None:
        import torch

        torch_mod = torch
        torch_dev = torch.device(torch_device)

    src_ctx = (
        FastInkling2GPU(src_dir, act_f16=False, torch_device=torch_device, load_unembed=False)
        if torch_device is not None
        else Inkling2ForwardNP(src_dir, act_f16=False, torch_device=None)
    )
    with src_ctx as src_runner, SafetensorsStore(pack_dir) as pack_store:
        src_formats = (
            list(src_runner.layer_formats)
            if hasattr(src_runner, "layer_formats")
            else [detect_expert_format(src_runner.store, l, h) for l in range(n_layers)]
        )
        gu_su_cache: Dict[int, Any] = {}

        def _get_gu_su(layer: int):
            su = gu_su_cache.get(layer)
            if su is None:
                su_np = pack_store.load_raw_np(f"model.llm.layers.{layer}.mlp.experts.gate_up.hrq_su")
                if torch_mod is not None:
                    su = torch_mod.from_numpy(su_np.copy()).to(torch_dev).to(torch_mod.float32)
                else:
                    su = su_np
                gu_su_cache[layer] = su
            return su

        def expert_chunk_cb(
            layer: int,
            e0: int,
            e1: int,
            active: List[int],
            x_by_e: Dict[int, Any],
            y_ref_by_e: Dict[int, Any],
        ) -> None:
            gu_bits = 8 if layer in t8_layers else 4
            dn_bits = 8 if (layer in t8_layers or layer in t8_down_layers) else 4
            ep = f"model.llm.layers.{layer}.mlp.experts"
            gu_su = _get_gu_su(layer)
            gu_w_c = pack_store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_w", e0, e1)
            gu_s_c = pack_store.load_raw_slice_axis0_np(f"{ep}.gate_up.hrq_s", e0, e1)
            dn_w_c = pack_store.load_raw_slice_axis0_np(f"{ep}.down.hrq_w", e0, e1)
            dn_s_c = pack_store.load_raw_slice_axis0_np(f"{ep}.down.hrq_s", e0, e1)
            dn_su_c = pack_store.load_raw_slice_axis0_np(f"{ep}.down.hrq_su", e0, e1)

            if torch_mod is not None:
                torch = torch_mod
                gu_wh_c = dequant_hrnax_torch(
                    torch.from_numpy(gu_w_c).to(torch_dev),
                    torch.from_numpy(gu_s_c).to(torch_dev),
                    bits=gu_bits,
                    block_size=block_size,
                    dtype=torch.float32,
                )
                dn_wh_c = dequant_hrnax_torch(
                    torch.from_numpy(dn_w_c).to(torch_dev),
                    torch.from_numpy(dn_s_c).to(torch_dev),
                    bits=dn_bits,
                    block_size=block_size,
                    dtype=torch.float32,
                )
                dn_su_t = torch.from_numpy(dn_su_c).to(torch_dev).to(torch.float32)
                for e in active:
                    x_e = x_by_e[e]  # GPU float32 tensor [n_tok, H]
                    y_ref = y_ref_by_e[e].to(torch.float64)
                    x_rot = full_row_rotate_torch(x_e * gu_su.unsqueeze(0)).to(torch.float16).to(torch.float32)
                    gu_q = x_rot @ gu_wh_c[e - e0].T
                    g_q, u_q = gu_q[:, 0::2], gu_q[:, 1::2]
                    mid_q = (
                        torch.tanh(g_q / gate_cap)
                        * gate_cap
                        * torch.sigmoid(g_q)
                        * torch.tanh(u_q / up_cap)
                        * up_cap
                    )
                    mid_rot = (
                        full_row_rotate_torch(mid_q * dn_su_t[e - e0].unsqueeze(0))
                        .to(torch.float16)
                        .to(torch.float32)
                    )
                    y_q = (mid_rot @ dn_wh_c[e - e0].T).to(torch.float64)
                    diff = y_q - y_ref
                    err2[layer, e] += float((diff * diff).sum().item())
                    ref2[layer, e] += float((y_ref * y_ref).sum().item())
                    hits[layer, e] += int(x_e.shape[0])
            else:
                su_f64 = gu_su.astype(np.float64)
                for e in active:
                    x_e = x_by_e[e]  # float64 [n_tok, H]
                    y_ref = y_ref_by_e[e]  # float64 [n_tok, H]
                    x_rot = full_row_rotate_np(x_e * su_f64[None, :])
                    x_rot = x_rot.astype(np.float32).astype(np.float16).astype(np.float64)
                    gu_q = _apply_hrnax_pre_rotated_np(
                        x_rot, gu_w_c[e - e0], gu_s_c[e - e0], bits=gu_bits, block_size=block_size
                    )
                    g_q, u_q = gu_q[:, 0::2], gu_q[:, 1::2]
                    mid_q = (
                        _softcap_np(g_q, gate_cap)
                        * _sigmoid_np(g_q)
                        * _softcap_np(u_q, up_cap)
                    ).astype(np.float32)
                    y_q = _apply_hrnax_linear_np(
                        mid_q,
                        dn_w_c[e - e0],
                        dn_s_c[e - e0],
                        dn_su_c[e - e0],
                        bits=dn_bits,
                        block_size=block_size,
                        act_f16=True,
                    ).astype(np.float64)
                    diff = y_q - y_ref
                    err2[layer, e] += float(np.sum(diff * diff))
                    ref2[layer, e] += float(np.sum(y_ref * y_ref))
                    hits[layer, e] += int(x_e.shape[0])

        n_batches = (len(sequences) + batch_seqs - 1) // batch_seqs
        for b_idx, b0 in enumerate(range(0, len(sequences), batch_seqs), start=1):
            t_b0 = time.monotonic()
            batch = sequences[b0 : b0 + batch_seqs]
            src_runner.forward_logits_batch(
                batch,
                expert_chunk_cb=expert_chunk_cb,
                chunk_experts=chunk_experts,
                compute_logits=False,
            )
            print(
                f"[eval-expert] batch {b_idx}/{n_batches} "
                f"({min(b0 + len(batch), len(sequences))}/{len(sequences)} seqs) "
                f"in {time.monotonic() - t_b0:.1f}s",
                flush=True,
            )

    layer_reports: Dict[str, Any] = {}
    for l in range(n_layers):
        tier = "T8" if l in t8_layers else ("T4+dnT8" if l in t8_down_layers else "T4")
        exp_rel_rms = {
            e: math.sqrt(float(err2[l, e]) / max(float(ref2[l, e]), 1e-30))
            for e in range(n_exp)
            if hits[l, e] > 0
        }
        vals = sorted(exp_rel_rms.values())
        if vals:
            worst_e = max(exp_rel_rms, key=lambda k: exp_rel_rms[k])
            layer_reports[str(l)] = {
                "source_format": src_formats[l],
                "hrnax_tier": tier,
                "active_experts": len(vals),
                "total_routed_tokens": int(np.sum(hits[l])),
                "median_rel_rms": float(np.median(vals)),
                "p95_rel_rms": float(np.percentile(vals, 95)),
                "worst_rel_rms": float(exp_rel_rms[worst_e]),
                "worst_expert": int(worst_e),
            }
        else:
            layer_reports[str(l)] = {
                "source_format": src_formats[l],
                "hrnax_tier": tier,
                "active_experts": 0,
                "total_routed_tokens": 0,
                "median_rel_rms": 0.0,
                "p95_rel_rms": 0.0,
                "worst_rel_rms": 0.0,
                "worst_expert": -1,
            }

    by_fmt: Dict[str, List[float]] = {}
    for rep in layer_reports.values():
        if rep["active_experts"] > 0:
            by_fmt.setdefault(rep["source_format"], []).append(rep["median_rel_rms"])
    fmt_summary = {
        fmt: {
            "layers": len(xs),
            "mean_of_layer_medians": float(sum(xs) / len(xs)),
            "max_layer_median": float(max(xs)),
        }
        for fmt, xs in by_fmt.items()
    }
    return {"layers": layer_reports, "by_source_format": fmt_summary}


def eval_whole_model_kl(
    src_dir: str,
    pack_dir: str,
    sequences: Sequence[Sequence[int]],
    special_token_ids: Optional[Dict[str, int]] = None,
    batch_seqs: int = 64,
    chunk_experts: int = 32,
    torch_device: Optional[str] = None,
    save_teacher_top64: Optional[str] = None,
    top_k_cache: int = 64,
    kl_chunk_tokens: int = 128,
) -> Dict[str, Any]:
    """Compare whole-model logits (`hrnax-v1` F16 fake-quant vs original native checkpoint).

    Streams post-final-norm hidden states (`[T_i, H]`) through a single-loaded `unembed` matrix
    in chunks of `<= kl_chunk_tokens` tokens (on GPU in float64 log-softmax when `torch_device`
    is set) so peak logit/KL memory stays `< 1.5 GB` even at `batch_seqs=64` and `vocab=201,024`.

    When `save_teacher_top64` is set, writes a compact `.npz` containing the original teacher's
    `top_ids` (`int32 [N_pos, K]`), `top_logprobs` (`float16 [N_pos, K]`), `tail_mass`
    (`float32 [N_pos]`), `seq_lens` (`int32 [N_seq]`), and `input_ids` (`int32 [N_pos]`) for
    apples-to-apples HR-NAX PTQ and `H2` QAD comparisons.
    """
    import numpy as np

    if batch_seqs < 1:
        raise ValueError(f"batch_seqs must be >= 1, got {batch_seqs}")
    if kl_chunk_tokens < 1:
        raise ValueError(f"kl_chunk_tokens must be >= 1, got {kl_chunk_tokens}")

    specials = INKLING_SPECIAL_TOKENS if special_token_ids is None else special_token_ids

    kl_vals: List[float] = []
    top1_hits = 0
    total_pos = 0
    err2_sum = 0.0
    ref2_sum = 0.0
    special_stats: Dict[str, Dict[str, float]] = {}

    cache_ids_list: List[Any] = []
    cache_lp_list: List[Any] = []
    cache_tail_list: List[Any] = []
    cache_in_list: List[Any] = []
    cache_lens: List[int] = []

    torch_mod = None
    if torch_device is not None:
        import torch

        torch_mod = torch

    if torch_device is not None:
        dev_t = torch_mod.device(
            torch_device if (torch_device != "cuda" or torch_mod.cuda.is_available()) else "cpu"
        )
        both_resident = (
            True
            if dev_t.type != "cuda"
            else (torch_mod.cuda.get_device_properties(dev_t).total_memory / float(1 << 30)) >= 50.0
        )
        src_ctx = FastInkling2GPU(
            src_dir, act_f16=False, torch_device=torch_device, resident_experts=both_resident
        )
        pack_ctx = FastInkling2GPU(
            pack_dir, act_f16=True, torch_device=torch_device, resident_experts=both_resident
        )
    else:
        src_ctx = Inkling2ForwardNP(src_dir, act_f16=False, torch_device=None)
        pack_ctx = Inkling2ForwardNP(pack_dir, act_f16=True, torch_device=None)

    with src_ctx as src_runner, pack_ctx as pack_runner:
        unpadded_vocab = int(src_runner.tcfg["unpadded_vocab_size"])
        active_specials = {k: tid for k, tid in specials.items() if 0 <= tid < unpadded_vocab}
        for k in active_specials:
            special_stats[k] = {"prob_abs_err_sum": 0.0, "kl_contrib_sum": 0.0, "count": 0.0}

        # Load & dequantize both unembed projections ONCE across all macro-batches.
        src_unembed = src_runner.prepare_unembed()
        pack_unembed = pack_runner.prepare_unembed()
        n_batches = (len(sequences) + batch_seqs - 1) // batch_seqs

        for b_idx, b0 in enumerate(range(0, len(sequences), batch_seqs), start=1):
            t_b0 = time.monotonic()
            batch = sequences[b0 : b0 + batch_seqs]
            extra_kw = {"return_torch_hidden": True} if torch_mod is not None else {}
            ref_h_list = src_runner.forward_logits_batch(
                batch,
                chunk_experts=chunk_experts,
                compute_logits=False,
                return_unembed_hidden=True,
                **extra_kw,
            )
            q_h_list = pack_runner.forward_logits_batch(
                batch,
                chunk_experts=chunk_experts,
                compute_logits=False,
                return_unembed_hidden=True,
                **extra_kw,
            )
            for seq_ids, h_ref, h_q in zip(batch, ref_h_list, q_h_list):
                t_len = int(h_ref.shape[0])
                for t0 in range(0, t_len, kl_chunk_tokens):
                    t1 = min(t0 + kl_chunk_tokens, t_len)
                    if torch_mod is not None:
                        torch = torch_mod
                        l_ref_t = src_runner.project_unembed_logits_torch(h_ref[t0:t1], src_unembed)
                        l_q_t = pack_runner.project_unembed_logits_torch(h_q[t0:t1], pack_unembed)
                        l_ref_f64 = l_ref_t.to(torch.float64)
                        l_q_f64 = l_q_t.to(torch.float64)
                        log_p = torch.log_softmax(l_ref_f64, dim=-1)
                        log_q = torch.log_softmax(l_q_f64, dim=-1)
                        p = torch.exp(log_p)
                        kl_tok = torch.clamp((p * (log_p - log_q)).sum(dim=-1), min=0.0)
                        kl_vals.extend(float(v) for v in kl_tok.cpu().tolist())

                        top1_hits += int((l_ref_t.argmax(dim=-1) == l_q_t.argmax(dim=-1)).sum().item())
                        total_pos += t1 - t0

                        diff = l_q_f64 - l_ref_f64
                        err2_sum += float((diff * diff).sum().item())
                        ref2_sum += float((l_ref_f64 * l_ref_f64).sum().item())

                        for name, tid in active_specials.items():
                            st = special_stats[name]
                            p_sp = p[:, tid]
                            q_sp = torch.exp(log_q[:, tid])
                            st["prob_abs_err_sum"] += float((p_sp - q_sp).abs().sum().item())
                            st["kl_contrib_sum"] += float((p_sp * (log_p[:, tid] - log_q[:, tid])).sum().item())
                            st["count"] += float(t1 - t0)

                        if save_teacher_top64 is not None:
                            k_eff = min(int(top_k_cache), int(log_p.shape[-1]))
                            top_lp_t, top_idx_t = torch.topk(log_p, k=k_eff, dim=-1, largest=True, sorted=True)
                            tail_t = torch.clamp(1.0 - torch.exp(top_lp_t).sum(dim=-1), min=0.0, max=1.0)
                            cache_ids_list.append(top_idx_t.cpu().numpy().astype(np.int32))
                            cache_lp_list.append(top_lp_t.cpu().numpy().astype(np.float16))
                            cache_tail_list.append(tail_t.cpu().numpy().astype(np.float32))
                    else:
                        l_ref = src_runner.project_unembed_logits_np(h_ref[t0:t1], src_unembed)
                        l_q = pack_runner.project_unembed_logits_np(h_q[t0:t1], pack_unembed)
                        log_p = _log_softmax_f64(l_ref)
                        log_q = _log_softmax_f64(l_q)
                        p = np.exp(log_p)
                        q = np.exp(log_q)
                        kl_tok = np.maximum(np.sum(p * (log_p - log_q), axis=-1), 0.0)
                        kl_vals.extend(float(v) for v in kl_tok.tolist())

                        top1_hits += int(np.sum(np.argmax(l_ref, axis=-1) == np.argmax(l_q, axis=-1)))
                        total_pos += t1 - t0

                        diff = l_q.astype(np.float64) - l_ref.astype(np.float64)
                        err2_sum += float(np.sum(diff * diff))
                        ref2_sum += float(np.sum(l_ref.astype(np.float64) ** 2))

                        for name, tid in active_specials.items():
                            st = special_stats[name]
                            st["prob_abs_err_sum"] += float(np.sum(np.abs(p[:, tid] - q[:, tid])))
                            st["kl_contrib_sum"] += float(np.sum(p[:, tid] * (log_p[:, tid] - log_q[:, tid])))
                            st["count"] += float(t1 - t0)

                        if save_teacher_top64 is not None:
                            k_eff = min(int(top_k_cache), int(log_p.shape[-1]))
                            part_idx = np.argpartition(-log_p, kth=k_eff - 1, axis=-1)[:, :k_eff]
                            part_lp = np.take_along_axis(log_p, part_idx, axis=-1)
                            order = np.argsort(-part_lp, axis=-1)
                            top_idx = np.take_along_axis(part_idx, order, axis=-1)
                            top_lp = np.take_along_axis(part_lp, order, axis=-1)
                            tail = np.clip(1.0 - np.sum(np.exp(top_lp), axis=-1), 0.0, 1.0)
                            cache_ids_list.append(top_idx.astype(np.int32))
                            cache_lp_list.append(top_lp.astype(np.float16))
                            cache_tail_list.append(tail.astype(np.float32))

                if save_teacher_top64 is not None:
                    cache_in_list.append(np.asarray(seq_ids, dtype=np.int32))
                    cache_lens.append(len(seq_ids))

            running_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
            print(
                f"[eval-kl] batch {b_idx}/{n_batches} "
                f"({min(b0 + len(batch), len(sequences))}/{len(sequences)} seqs) "
                f"in {time.monotonic() - t_b0:.1f}s | running mean_kl={running_kl:.6f} nats",
                flush=True,
            )

    teacher_cache_meta = None
    if save_teacher_top64 is not None and cache_ids_list:
        parent = os.path.dirname(os.path.abspath(save_teacher_top64))
        if parent:
            os.makedirs(parent, exist_ok=True)
        top_ids_arr = np.concatenate(cache_ids_list, axis=0)
        top_lp_arr = np.concatenate(cache_lp_list, axis=0)
        tail_arr = np.concatenate(cache_tail_list, axis=0)
        in_arr = np.concatenate(cache_in_list, axis=0)
        lens_arr = np.asarray(cache_lens, dtype=np.int32)
        with open(save_teacher_top64, "wb") as fh:
            np.savez(
                fh,
                top_ids=top_ids_arr,
                top_logprobs=top_lp_arr,
                tail_mass=tail_arr,
                seq_lens=lens_arr,
                input_ids=in_arr,
            )
        teacher_cache_meta = {
            "path": os.path.abspath(save_teacher_top64),
            "positions": int(top_ids_arr.shape[0]),
            "top_k": int(top_ids_arr.shape[1]),
            "bytes": int(os.path.getsize(save_teacher_top64)),
        }

    kl_arr = np.asarray(kl_vals, dtype=np.float64)
    special_out = {}
    for name, st in special_stats.items():
        cnt = max(st["count"], 1.0)
        special_out[name] = {
            "token_id": active_specials[name],
            "mean_prob_abs_err": st["prob_abs_err_sum"] / cnt,
            "mean_kl_contrib_nats": st["kl_contrib_sum"] / cnt,
        }

    out: Dict[str, Any] = {
        "num_sequences": len(sequences),
        "total_positions": total_pos,
        "mean_kl_nats": float(np.mean(kl_arr)) if kl_arr.size else 0.0,
        "p95_kl_nats": float(np.percentile(kl_arr, 95)) if kl_arr.size else 0.0,
        "max_kl_nats": float(np.max(kl_arr)) if kl_arr.size else 0.0,
        "top1_agreement_pct": 100.0 * float(top1_hits) / float(max(total_pos, 1)),
        "logit_rel_rms": math.sqrt(err2_sum / max(ref2_sum, 1e-30)),
        "special_tokens": special_out,
    }
    if teacher_cache_meta is not None:
        out["teacher_top64_cache"] = teacher_cache_meta
    return out


def eval_canary_greedy(
    pack_dir: str,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 8,
    eos_token_id: Optional[int] = None,
    torch_device: Optional[str] = None,
) -> List[int]:
    """Deterministic greedy decode from an `hrnax-v1` pack (e.g. `19x23->437` canary check)."""
    import numpy as np

    ids = [int(t) for t in prompt_ids]
    generated: List[int] = []
    runner_ctx = (
        FastInkling2GPU(pack_dir, act_f16=True, torch_device=torch_device)
        if torch_device is not None
        else Inkling2ForwardNP(pack_dir, act_f16=True, torch_device=None)
    )
    with runner_ctx as runner:
        eos = int(runner.cfg.get("eos_token_id", -1)) if eos_token_id is None else eos_token_id
        for _ in range(max_new_tokens):
            logits = runner.forward_logits(ids)
            nxt = int(np.argmax(logits[-1]))
            generated.append(nxt)
            ids.append(nxt)
            if nxt == eos:
                break
    return generated
