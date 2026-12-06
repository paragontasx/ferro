#!/usr/bin/env python3
"""Clean-room surgical `S1-DL1` pack cooker (`Direct-L1` upgrade of an `S1-32G-final` `hrnax-v6` pack).

Preserves all non-MoE layers (DeltaNet/QSA, HC, PLE, INT8 embed, Zipf T8/T4 lm_head, shared_expert),
all `T8` and `T6` routed experts, all routers, `L38-L39` (`n4=0`), and shared `gate_up.hrq_su`
bit-for-bit verbatim from `--base-pack`, while upgrading every `n4` expert slice (`gate_up` & `down`)
to Multiply-Free `Direct-L1` (`dl1_4b`, `dl1_3b`, or `dl1_2b`) via exact sequential `L0 -> L39`
post-quantization `g^2`-weighted Hessian Streaming Lookahead-Viterbi LDLQ + FP64 Cholesky `down.hrq_su` polish.

Peak GPU memory: < 12 GiB (streams 1 layer at a time, atomic per-layer checkpoints).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .direct_l1_trellis import (
    DL1_BLOCK_WEIGHTS,
    get_dl1_spec,
    quantize_dl1_stream_ldlq_batch_torch,
    unpack_dl1_stream_np,
)
from .qwen4_decomp import atomic_write_json, compute_equilibration_su_torch
from .qwen4_pack import (
    DEFAULT_SHARD_MAX_BYTES,
    HrnaxV6PackReader,
    RawTensorSpec,
    StreamingHrnaxV6ShardWriter,
    tensor_to_f16_spec,
    tensor_to_int_spec,
    verify_qwen4_v6_pack_integrity,
)
from .qwen4_source import (
    Qwen4TextConfig,
    StreamingQwen4Source,
    hc_pre_block_torch,
    hc_writeback_torch,
    ple_forward_torch,
    swiglu_clamped_f16_torch,
)


def _recover_expert_perm(router_pack: Any, router_src: Any, l_idx: int) -> List[int]:
    """Recover exact bijection `pack_e -> src_e` by matching frozen router rows."""
    import torch

    rp = router_pack.detach().to(device="cpu", dtype=torch.float32)
    rs = router_src.detach().to(device="cpu", dtype=torch.float32)
    if rp.shape != rs.shape:
        raise ValueError(f"L{l_idx}: router shape mismatch {rp.shape} != {rs.shape}")
    # Pairwise max-abs row difference [E, E]
    diffs = (rp.unsqueeze(1) - rs.unsqueeze(0)).abs().amax(dim=-1)
    perm = diffs.argmin(dim=1).tolist()
    min_err = float(diffs.min(dim=1).values.amax().item())
    n_e = int(rp.shape[0])
    if len(set(perm)) != n_e:
        # Hungarian / greedy unique fallback if near-duplicate synthetic rows ever occur
        used: set[int] = set()
        perm = [-1] * n_e
        flat_order = torch.argsort(diffs.reshape(-1)).tolist()
        for idx in flat_order:
            pi, si = divmod(int(idx), n_e)
            if perm[pi] == -1 and si not in used:
                perm[pi] = si
                used.add(si)
                if len(used) == n_e:
                    break
        min_err = max(float(diffs[i, perm[i]].item()) for i in range(n_e))
    if min_err > 1e-2:
        raise ValueError(f"L{l_idx}: failed to match router weights cleanly (max row err={min_err:.4e})")
    return [int(x) for x in perm]


def _load_ple_for_cook(
    ple_cache_dir: Optional[Path | str],
    n_calib: int,
    n_sealed: int,
    seq_len: int,
    cfg: Qwen4TextConfig,
) -> Tuple[Optional[Any], Optional[Any]]:
    if cfg.ple_layer_idx is None or int(cfg.ple_layer_idx) < 0 or ple_cache_dir is None:
        return None, None
    from .qwen4_decomp import _load_ple_gathered_torch

    p = Path(ple_cache_dir)
    q8_path = p if p.is_file() else (p / "ple_q8.safetensors")
    bf16_path = p / "ple_bf16.safetensors" if p.is_dir() else None
    ple_path = q8_path if q8_path.is_file() else bf16_path
    if ple_path is None or not ple_path.is_file():
        raise FileNotFoundError(f"missing PLE cache under {p} (expected ple_q8.safetensors or ple_bf16.safetensors)")
    ple_flat, ple_lens = _load_ple_gathered_torch(ple_path)
    ple_dim = int(ple_flat.shape[-1])
    if len(ple_lens) < n_calib:
        raise ValueError(f"{ple_path} has {len(ple_lens)} seqs < n_calib={n_calib}")
    ple_calib = ple_flat[: n_calib * seq_len].reshape(n_calib, seq_len, ple_dim).contiguous()
    ple_sealed = None
    if n_sealed > 0 and len(ple_lens) >= n_calib + n_sealed:
        ple_sealed = (
            ple_flat[n_calib * seq_len : (n_calib + n_sealed) * seq_len]
            .reshape(n_sealed, seq_len, ple_dim)
            .contiguous()
        )
    return ple_calib, ple_sealed


def _compute_streaming_bf16_teacher_top64(
    src: StreamingQwen4Source,
    sealed_ids: Any,
    ple_sealed: Optional[Any],
    *,
    device: str,
    batch_size: int = 8,
    logit_batch_size: int = 4,
    top_k: int = 64,
    log_fn: Any = print,
) -> Dict[str, Any]:
    """Compute exact BF16 teacher `{top64_idx, top64_logp, argmax}` streaming 1 BF16 layer at a time."""
    import torch
    import torch.nn.functional as F
    from .qwen4_source import Qwen4TextModel

    cfg = src.config
    dev = torch.device(device)
    n_seq, seq_len = int(sealed_ids.shape[0]), int(sealed_ids.shape[1])

    def _rd(canon: str, dt: Optional[Any] = torch.bfloat16) -> Any:
        return src.read_tensor_torch(canon, device=device, dtype=dt)

    w_emb = _rd("embed_tokens.weight", torch.bfloat16)
    h_all = (
        F.embedding(sealed_ids.to(device="cpu", dtype=torch.long), w_emb.to("cpu"))
        .repeat(1, 1, cfg.hc_count)
        .contiguous()
    )
    del w_emb

    runner = Qwen4TextModel(
        config=cfg,
        embed_tokens=torch.empty(0),
        layers=[],
        final_hc={},
        lm_head=torch.empty(0),
        device=device,
        compute_dtype=torch.bfloat16,
    )

    for l_idx in range(cfg.num_hidden_layers):
        p = f"layers.{l_idx}"
        ld: Dict[str, Any] = {
            "attn_hc": {
                "hc_norm": _rd(f"{p}.attn_hyper_connection.hc_norm.weight", torch.float32),
                "mix_down": _rd(f"{p}.attn_hyper_connection.input_mix_weight_down.weight"),
                "mix_up": _rd(f"{p}.attn_hyper_connection.input_mix_weight_up.weight"),
                "inject": _rd(f"{p}.attn_hyper_connection.block_inject_weight.weight"),
            },
            "mlp_hc": {
                "hc_norm": _rd(f"{p}.mlp_hyper_connection.hc_norm.weight", torch.float32),
                "mix_down": _rd(f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"),
                "mix_up": _rd(f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"),
                "inject": _rd(f"{p}.mlp_hyper_connection.block_inject_weight.weight"),
            },
        }
        if cfg.ple_layer_idx is not None and l_idx == cfg.ple_layer_idx:
            ld["ple"] = {
                "key_proj": _rd(f"{p}.ple.key_proj.weight"),
                "value_proj": _rd(f"{p}.ple.value_proj.weight"),
                "norm_key": _rd(f"{p}.ple.norm_key.weight", torch.float32),
                "norm_query": _rd(f"{p}.ple.norm_query.weight", torch.float32),
                "norm_conv": _rd(f"{p}.ple.norm_conv.weight", torch.float32),
                "conv1d": _rd(f"{p}.ple.conv1d.weight", torch.float32),
            }
        if cfg.is_qsa(l_idx):
            sa = f"{p}.self_attn"
            ld["attn_type"] = "qsa"
            ld["attn"] = {
                "q_proj": _rd(f"{sa}.q_proj.weight"),
                "k_proj": _rd(f"{sa}.k_proj.weight"),
                "v_proj": _rd(f"{sa}.v_proj.weight"),
                "o_proj": _rd(f"{sa}.o_proj.weight"),
                "q_norm": _rd(f"{sa}.q_norm.weight", torch.float32),
                "k_norm": _rd(f"{sa}.k_norm.weight", torch.float32),
            }
        else:
            la = f"{p}.linear_attn"
            ld["attn_type"] = "deltanet"
            ld["attn"] = {
                "in_proj_qkv": _rd(f"{la}.in_proj_qkv.weight"),
                "in_proj_z": _rd(f"{la}.in_proj_z.weight"),
                "in_proj_a": _rd(f"{la}.in_proj_a.weight"),
                "in_proj_b": _rd(f"{la}.in_proj_b.weight"),
                "conv1d": _rd(f"{la}.conv1d.weight", torch.float32),
                "A_log": _rd(f"{la}.A_log", torch.float32),
                "dt_bias": _rd(f"{la}.dt_bias", torch.float32),
                "norm": _rd(f"{la}.norm.weight", torch.float32),
                "out_proj": _rd(f"{la}.out_proj.weight"),
            }
        mlp = f"{p}.mlp"
        ld["moe"] = {
            "router": _rd(f"{mlp}.gate.weight"),
            "gate_up": _rd(f"{mlp}.experts.gate_up_proj"),
            "down": _rd(f"{mlp}.experts.down_proj"),
            "shared_gate": _rd(f"{mlp}.shared_expert.gate_proj.weight"),
            "shared_up": _rd(f"{mlp}.shared_expert.up_proj.weight"),
            "shared_down": _rd(f"{mlp}.shared_expert.down_proj.weight"),
            "shared_expert_gate": _rd(f"{mlp}.shared_expert_gate.weight"),
        }
        runner.layers = [ld]
        with torch.no_grad():
            for i0 in range(0, n_seq, batch_size):
                i1 = min(i0 + batch_size, n_seq)
                hb = h_all[i0:i1].to(dev, non_blocking=True)
                pb = None if ple_sealed is None else ple_sealed[i0:i1].to(dev, non_blocking=True)
                hb_out, _ = runner.forward_layer_batch(0, hb, ple_batch=pb)
                h_all[i0:i1].copy_(hb_out.to(h_all.device))
        runner.layers = []
        del ld
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if l_idx % 8 == 0 or l_idx == cfg.num_hidden_layers - 1:
            log_fn(f"teacher stream L{l_idx:02d}/{cfg.num_hidden_layers - 1}")

    fhc_norm = _rd("hyper_connection_mixer.hc_norm.weight", torch.float32)
    fhc_dn = _rd("hyper_connection_mixer.input_mix_weight_down.weight")
    fhc_up = _rd("hyper_connection_mixer.input_mix_weight_up.weight")
    x_final = torch.empty((n_seq, seq_len, cfg.hidden_size), device="cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        for i0 in range(0, n_seq, batch_size):
            i1 = min(i0 + batch_size, n_seq)
            xf, _ = hc_pre_block_torch(
                h_all[i0:i1].to(dev), fhc_norm, fhc_dn, fhc_up, None, cfg.hc_count, cfg.rms_norm_eps
            )
            x_final[i0:i1].copy_(xf.to("cpu"))
    del h_all, fhc_norm, fhc_dn, fhc_up

    w_head = _rd("lm_head.weight") if src.has_tensor("lm_head.weight") else _rd("embed_tokens.weight")
    n_tok = n_seq * seq_len
    k = min(top_k, cfg.vocab_size)
    top_idx = torch.empty((n_tok, k), dtype=torch.int32)
    top_logp = torch.empty((n_tok, k), dtype=torch.float32)
    argmax_all = torch.empty((n_tok,), dtype=torch.int32)
    cursor = 0
    with torch.no_grad():
        for i0 in range(0, n_seq, logit_batch_size):
            i1 = min(i0 + logit_batch_size, n_seq)
            xb = x_final[i0:i1].to(dev, dtype=w_head.dtype)
            logits = F.linear(xb, w_head).float().reshape(-1, cfg.vocab_size)
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            vals, idxs = torch.topk(logits, k=k, dim=-1, largest=True, sorted=True)
            cnt = int(logits.shape[0])
            top_idx[cursor : cursor + cnt].copy_(idxs.to("cpu", dtype=torch.int32))
            top_logp[cursor : cursor + cnt].copy_((vals - lse).to("cpu", dtype=torch.float32))
            argmax_all[cursor : cursor + cnt].copy_(idxs[:, 0].to("cpu", dtype=torch.int32))
            cursor += cnt
            del logits
    del w_head, x_final
    return {"top64_idx": top_idx, "top64_logp": top_logp, "argmax": argmax_all}


def _compute_h_weighted_sqnr_db(w_ref_b: Any, w_hat_b: Any, h_b: Any) -> float:
    import torch

    with torch.no_grad():
        err = (w_ref_b.to(torch.float32) - w_hat_b.to(torch.float32))
        h32 = h_b.to(torch.float32)
        sig_e = float(torch.clamp((torch.bmm(w_ref_b.to(torch.float32), h32) * w_ref_b.to(torch.float32)).sum(), min=1e-24).item())
        err_e = float(torch.clamp((torch.bmm(err, h32) * err).sum(), min=1e-24).item())
    return 10.0 * math.log10(sig_e / err_e)


def _splice_layer_ckpt_into_payload(
    ld: Dict[str, Any],
    gu_counts: Sequence[int],
    dn_counts: Sequence[int],
    ck: Dict[str, Any],
) -> None:
    prefix_gu = sum(int(c) for c in gu_counts[:-1])
    prefix_dn = sum(int(c) for c in dn_counts[:-1])
    if "gu_w_t4" in ck:
        ld["moe"]["gate_up"]["hrq_w_t4"] = ck["gu_w_t4"].cpu()
        s_gu = ld["moe"]["gate_up"]["hrq_s"].clone()
        s_gu[prefix_gu:] = ck["gu_s_tail"].to(dtype=s_gu.dtype, device=s_gu.device)
        ld["moe"]["gate_up"]["hrq_s"] = s_gu
    if "dn_w_t4" in ck:
        ld["moe"]["down"]["hrq_w_t4"] = ck["dn_w_t4"].cpu()
        s_dn = ld["moe"]["down"]["hrq_s"].clone()
        s_dn[prefix_dn:] = ck["dn_s_tail"].to(dtype=s_dn.dtype, device=s_dn.device)
        ld["moe"]["down"]["hrq_s"] = s_dn
        su_dn = ld["moe"]["down"]["hrq_su"].clone()
        su_dn[prefix_dn:] = ck["dn_su_tail"].to(dtype=su_dn.dtype, device=su_dn.device)
        ld["moe"]["down"]["hrq_su"] = su_dn


def cook_s1_dl1_pack(
    *,
    base_pack: Path | str,
    src_dir: Path | str,
    calib_jsonl: Path | str,
    out_dir: Path | str,
    ckpt_dir: Path | str,
    codec: str = "dl1_4b",
    sealed_jsonl: Optional[Path | str] = None,
    ple_cache_dir: Optional[Path | str] = None,
    teacher_cache_pt: Optional[Path | str] = None,
    eval_out: Optional[Path | str] = None,
    lookahead_steps: int = 6,
    passes: int = 2,
    batch_size: int = 8,
    logit_batch_size: int = 4,
    expert_batch_gu: int = 16,
    expert_batch_dn: int = 32,
    device: str = "cuda",
    skip_eval: bool = False,
) -> Dict[str, Any]:
    """Surgically upgrade all `n4` expert slices of `base_pack` to Multiply-Free Direct-L1 (`codec`)."""
    import torch
    import torch.nn.functional as F
    from .quant import dequant_hrnax_torch, MIN_SCALE_F16
    from .qwen4_decomp import _eval_kl_top1_detailed_against_teacher_cache
    from .qwen4_ple_gather import load_token_sequences_jsonl
    from .qwen4_ptq import (
        _deltanet_quant_forward_torch,
        _forward_quantized_layer_chunks_inplace,
        _load_pack_layer_for_eval,
        _moe_quant_forward_torch,
        _qsa_quant_forward_torch,
        _solve_quadratic_su_polish_torch,
        eval_hrnax_v6_pack_streaming_torch,
        save_layer_checkpoint_atomic,
        unpack_split_codes_torch,
    )
    from .rotation import full_row_inv_rotate_torch, full_row_rotate_torch

    t0 = time.monotonic()
    spec = get_dl1_spec(codec)
    dev = torch.device(device)
    reader = HrnaxV6PackReader(base_pack)
    src = StreamingQwen4Source(src_dir)
    cfg = reader.config
    qcfg = dict(reader.quantization_config)

    hidden = int(cfg.hidden_size)
    inter = int(cfg.moe_intermediate_size)
    n_layers = int(cfg.num_hidden_layers)
    n_experts = int(cfg.num_experts)
    if hidden % DL1_BLOCK_WEIGHTS != 0 or inter % DL1_BLOCK_WEIGHTS != 0:
        raise ValueError(f"Direct-L1 requires hidden ({hidden}) & inter ({inter}) divisible by 256")
    if (
        int(src.config.hidden_size) != hidden
        or int(src.config.moe_intermediate_size) != inter
        or int(src.config.num_hidden_layers) != n_layers
        or int(src.config.num_experts) != n_experts
    ):
        raise ValueError("base_pack and src_dir config mismatch")

    def _log(msg: str) -> None:
        vram = torch.cuda.memory_allocated() / (1024**3) if (dev.type == "cuda" and torch.cuda.is_available()) else 0.0
        print(f"[cook_s1_dl1:{codec} {time.monotonic() - t0:6.1f}s | vram={vram:5.2f}GiB] {msg}", flush=True)

    calib_seqs = load_token_sequences_jsonl(calib_jsonl)
    n_calib = len(calib_seqs)
    seq_len = len(calib_seqs[0])
    calib_ids = torch.tensor(calib_seqs, dtype=torch.long)

    sealed_seqs = load_token_sequences_jsonl(sealed_jsonl) if (sealed_jsonl is not None and Path(sealed_jsonl).is_file()) else []
    n_sealed = len(sealed_seqs)
    sealed_ids = torch.tensor(sealed_seqs, dtype=torch.long) if n_sealed > 0 else None

    ple_calib, ple_sealed = _load_ple_for_cook(ple_cache_dir, n_calib, n_sealed, seq_len, cfg)
    ple_calib_chunks = None if ple_calib is None else [ple_calib]

    # Embed calib tokens identically to base_pack runtime
    lm = "model.language_model"
    if bool(qcfg.get("int8_embed", False)):
        w_i8 = reader.read_torch(f"{lm}.embed_tokens.weight_i8", device="cpu")
        s_f16 = reader.read_torch(f"{lm}.embed_tokens.scales_f16", device="cpu", dtype=torch.float16)
        emb = dequant_hrnax_torch(w_i8[calib_ids], s_f16[calib_ids], bits=8, block_size=128, dtype=torch.float32).to(
            torch.bfloat16
        )
        del w_i8, s_f16
    else:
        w_emb = reader.read_torch(f"{lm}.embed_tokens.weight", device="cpu", dtype=torch.bfloat16)
        emb = F.embedding(calib_ids, w_emb)
        del w_emb
    h_chunks = [emb.repeat(1, 1, cfg.hc_count).contiguous()]
    del emb

    ckpt_root = Path(ckpt_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    sym_c = qcfg.get("expert_tier_counts")
    gu_counts_all = qcfg.get("expert_gu_tier_counts") or sym_c
    dn_counts_all = qcfg.get("expert_dn_tier_counts") or sym_c
    assert gu_counts_all is not None and dn_counts_all is not None

    layer_metrics: List[Dict[str, Any]] = []
    verified_bitstream = False

    _log(
        f"starting {n_layers}L cook from {base_pack} (src={src_dir}, calib={n_calib}x{seq_len}, "
        f"codec={codec}, lookahead={lookahead_steps}, passes={passes})"
    )

    for l_idx in range(n_layers):
        t_l = time.monotonic()
        ld_base, gu_counts, dn_counts = _load_pack_layer_for_eval(reader, l_idx)
        prefix_gu = sum(int(c) for c in gu_counts[:-1])
        n4_gu = int(gu_counts[-1])
        prefix_dn = sum(int(c) for c in dn_counts[:-1])
        n4_dn = int(dn_counts[-1])

        if n4_gu == 0 and n4_dn == 0:
            _forward_quantized_layer_chunks_inplace(
                h_chunks,
                ld_base,
                l_idx,
                gu_counts,
                dn_counts,
                cfg,
                device=dev,
                ple_chunks=ple_calib_chunks if cfg.ple_layer_idx == l_idx else None,
                batch_size=batch_size,
                t4_codec="t4",
            )
            layer_metrics.append({"layer": l_idx, "n4_gu": 0, "n4_dn": 0, "mode": "verbatim"})
            _log(f"L{l_idx:02d}/{n_layers - 1}: n4_gu=0 n4_dn=0 -> verbatim S1 copy ({time.monotonic() - t_l:.1f}s)")
            del ld_base
            continue

        ckpt_path = ckpt_root / f"layer_{l_idx:02d}.pt"
        if ckpt_path.is_file():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            _splice_layer_ckpt_into_payload(ld_base, gu_counts, dn_counts, ck)
            _forward_quantized_layer_chunks_inplace(
                h_chunks,
                ld_base,
                l_idx,
                gu_counts,
                dn_counts,
                cfg,
                device=dev,
                ple_chunks=ple_calib_chunks if cfg.ple_layer_idx == l_idx else None,
                batch_size=batch_size,
                t4_codec=codec,
            )
            layer_metrics.append(dict(ck.get("metrics", {"layer": l_idx, "mode": "cached"})))
            _log(f"L{l_idx:02d}/{n_layers - 1}: loaded checkpoint ({time.monotonic() - t_l:.1f}s)")
            del ld_base, ck
            continue

        # 1. Recover exact bijection perm_l (pack_e -> src_e) via router rows
        w_router_src = src.read_tensor_torch(f"layers.{l_idx}.mlp.gate.weight", device="cpu", dtype=torch.float32)
        perm_l = _recover_expert_perm(ld_base["moe"]["router"], w_router_src, l_idx)
        del w_router_src

        # 2. Propagate PLE + Attention + attn_hc once, caching x_mlp & inj_mlp on CPU
        is_qsa = cfg.is_qsa(l_idx)
        rope_cache: Dict[int, Tuple[Any, Any]] = {}
        ahc = {k: v.to(device=dev) for k, v in ld_base["attn_hc"].items()}
        mhc = {k: v.to(device=dev) for k, v in ld_base["mlp_hc"].items()}
        ple_w = {k: v.to(device=dev) for k, v in ld_base["ple"].items()} if "ple" in ld_base else None
        attn_gpu = {
            k: ({sk: (sv.to(device=dev) if hasattr(sv, "to") else sv) for sk, sv in v.items()} if isinstance(v, dict) else v.to(device=dev))
            for k, v in ld_base["attn"].items()
        }
        w_router_gpu = ld_base["moe"]["router"].to(device=dev, dtype=torch.float32)

        h_buf = h_chunks[0]
        x_mlp_cpu = torch.empty((n_calib, seq_len, hidden), device="cpu", dtype=torch.bfloat16)
        inj_mlp_cpu = torch.empty((n_calib, seq_len, cfg.hc_count), device="cpu", dtype=torch.float32)

        h_gu_tail = torch.zeros((max(1, n4_gu), hidden, hidden), device=dev, dtype=torch.float32)
        sum_g2_gu = [0.0] * max(1, n4_gu)
        sum_g4_gu = [0.0] * max(1, n4_gu)
        h_shared_diag_acc = torch.zeros((hidden,), device=dev, dtype=torch.float64)
        tok_count_acc = 0

        with torch.no_grad():
            for i0 in range(0, n_calib, batch_size):
                i1 = min(i0 + batch_size, n_calib)
                hb = h_buf[i0:i1].to(device=dev)
                if ple_w is not None and ple_calib is not None:
                    hb = ple_forward_torch(
                        hb,
                        ple_calib[i0:i1].to(device=dev),
                        ple_w["key_proj"],
                        ple_w["value_proj"],
                        ple_w["norm_key"],
                        ple_w["norm_query"],
                        ple_w["norm_conv"],
                        ple_w["conv1d"],
                        hc_count=cfg.hc_count,
                        conv_k=cfg.ple_conv_kernel_size,
                        conv_dilation=cfg.ple_conv_dilation,
                        eps=cfg.rms_norm_eps,
                    )
                x_attn, inj_attn = hc_pre_block_torch(
                    hb, ahc["hc_norm"], ahc["mix_down"], ahc["mix_up"], ahc["inject"], cfg.hc_count, cfg.rms_norm_eps
                )
                a_out = _qsa_quant_forward_torch(x_attn, attn_gpu, cfg, rope_cache) if is_qsa else _deltanet_quant_forward_torch(x_attn, attn_gpu, cfg)
                hb = hc_writeback_torch(hb, a_out, inj_attn, cfg.hc_count)
                h_buf[i0:i1].copy_(hb.to(h_buf.device))

                x_mlp, inj_mlp = hc_pre_block_torch(
                    hb, mhc["hc_norm"], mhc["mix_down"], mhc["mix_up"], mhc["inject"], cfg.hc_count, cfg.rms_norm_eps
                )
                x_mlp_cpu[i0:i1].copy_(x_mlp.to("cpu"))
                inj_mlp_cpu[i0:i1].copy_(inj_mlp.to("cpu", dtype=torch.float32))

                if n4_gu > 0:
                    xf = x_mlp.reshape(-1, hidden).float()
                    h_shared_diag_acc.add_((xf * xf).sum(dim=0).to(torch.float64))
                    tok_count_acc += int(xf.shape[0])
                    r_logits = F.linear(xf, w_router_gpu)
                    probs = F.softmax(r_logits, dim=-1)
                    tw, tids = torch.topk(probs, k=cfg.num_experts_per_tok, dim=-1, largest=True, sorted=True)
                    if cfg.norm_topk_prob:
                        tw = tw / torch.clamp(tw.sum(dim=-1, keepdim=True), min=1e-12)
                    fe = tids.reshape(-1)
                    fw = tw.reshape(-1)
                    tidx = torch.arange(xf.shape[0], device=dev).repeat_interleave(cfg.num_experts_per_tok)
                    # Filter only routed slots targeting e >= prefix_gu to avoid touching T8/T6
                    mask_tail = fe >= prefix_gu
                    if bool(torch.any(mask_tail).item()):
                        fe_t = fe[mask_tail] - prefix_gu
                        fw_t = fw[mask_tail]
                        st_t = tidx[mask_tail]
                        ord_e = torch.argsort(fe_t, stable=True)
                        se, st, sw = fe_t[ord_e], st_t[ord_e], fw_t[ord_e]
                        cnts = torch.bincount(se, minlength=n4_gu).tolist()
                        cur = 0
                        for li, c in enumerate(cnts):
                            if c == 0:
                                continue
                            we = sw[cur : cur + c]
                            g2 = we * we
                            sum_g2_gu[li] += float(g2.sum().item())
                            sum_g4_gu[li] += float((g2 * g2).sum().item())
                            xg = xf[st[cur : cur + c]] * we.unsqueeze(-1)
                            h_gu_tail[li].add_(xg.T @ xg)
                            cur += c

        del ahc, mhc, ple_w, attn_gpu

        ckpt_payload: Dict[str, Any] = {}
        sqnr_gu_old: Optional[float] = None
        sqnr_gu_new: Optional[float] = None
        sqnr_dn_old: Optional[float] = None
        sqnr_dn_new: Optional[float] = None

        # 3. Stage 1: gate_up (`n4_gu` tail experts, preserving shared `gate_up.hrq_su` verbatim!)
        if n4_gu > 0:
            neff_gu = [
                (sum_g2_gu[li] ** 2) / max(sum_g4_gu[li], 1e-30) if sum_g4_gu[li] > 0.0 else 0.0
                for li in range(n4_gu)
            ]
            h_diag_gu_l = torch.clamp((h_shared_diag_acc / float(max(1, tok_count_acc))).to(torch.float32), min=1e-12)
            h_gu_fb = torch.diag(h_diag_gu_l.to(torch.float64))

            w_gu_raw = src.read_tensor_torch(f"layers.{l_idx}.mlp.experts.gate_up_proj", device="cpu", dtype=torch.bfloat16)
            # Reorder to [prefix_gu..E) pack order & interleave [gate_0, up_0, ...]
            src_idx_gu = torch.tensor([perm_l[e] for e in range(prefix_gu, n_experts)], dtype=torch.long)
            w_gu_sub = w_gu_raw[src_idx_gu].contiguous()
            del w_gu_raw
            w_gu_tail = torch.empty_like(w_gu_sub)
            w_gu_tail[:, 0::2, :] = w_gu_sub[:, :inter, :]
            w_gu_tail[:, 1::2, :] = w_gu_sub[:, inter:, :]
            del w_gu_sub

            su_gu_f16 = ld_base["moe"]["gate_up"]["hrq_su"].to(device=dev, dtype=torch.float16)
            su_gu64 = su_gu_f16.to(torch.float64)
            su_gu_inv32 = (1.0 / su_gu64).to(torch.float32)

            # Old T4 unpacked codes on CPU -> GPU chunked MSE comparison
            q_gu_old_full = unpack_split_codes_torch(ld_base["moe"]["gate_up"], gu_counts, device="cpu", t4_codec="t4")
            s_gu_old_tail = ld_base["moe"]["gate_up"]["hrq_s"][prefix_gu:]

            packed_gu_u8 = torch.empty((n4_gu, 2 * inter, spec.n_blks_bytes(hidden) if hasattr(spec, "n_blks_bytes") else (hidden // DL1_BLOCK_WEIGHTS) * spec.bytes_per_blk), device="cpu", dtype=torch.uint8)
            s_gu_tail = torch.empty((n4_gu, 2 * inter), device="cpu", dtype=torch.float16)

            sig_old_acc = 0.0
            err_old_acc = 0.0
            err_new_acc = 0.0

            bs_gu = max(1, int(expert_batch_gu))
            with torch.no_grad():
                for b0 in range(0, n4_gu, bs_gu):
                    b1 = min(b0 + bs_gu, n4_gu)
                    bs = b1 - b0
                    w_b32 = w_gu_tail[b0:b1].to(device=dev, dtype=torch.float32)
                    h_b = torch.empty((bs, hidden, hidden), device=dev, dtype=torch.float64)
                    neffs_b: List[float] = []
                    for bi in range(bs):
                        li = b0 + bi
                        if sum_g2_gu[li] > 0.0:
                            he = h_gu_tail[li].to(torch.float64)
                            h_b[bi] = 0.5 * (he + he.T)
                            neffs_b.append(neff_gu[li])
                        else:
                            h_b[bi] = h_gu_fb
                            neffs_b.append(1.0)
                    h_sc = h_b * (su_gu64[:, None] * su_gu64[None, :]).unsqueeze(0)
                    h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).transpose(-2, -1)).transpose(-2, -1)
                    w_rot = full_row_rotate_torch(w_b32 * su_gu_inv32.view(1, 1, hidden))

                    q_b, s_b, pk_b = quantize_dl1_stream_ldlq_batch_torch(
                        w_rot, h_rot, codec, kish_neffs=neffs_b, lookahead_steps=lookahead_steps, passes=passes
                    )
                    if not verified_bitstream:
                        u_chk = unpack_dl1_stream_np(pk_b[0, :8].cpu().numpy(), codec)
                        assert (u_chk == q_b[0, :8].cpu().numpy()).all(), f"bitstream mismatch at L{l_idx} {codec}"
                        verified_bitstream = True

                    w_new_hat = full_row_inv_rotate_torch(q_b.to(torch.float32)) * s_b.to(torch.float32).unsqueeze(-1) * su_gu_f16.to(torch.float32).view(1, 1, hidden)
                    q_old_b = q_gu_old_full[prefix_gu + b0 : prefix_gu + b1].to(device=dev, dtype=torch.float32) + 0.5
                    s_old_b = s_gu_old_tail[b0:b1].to(device=dev, dtype=torch.float32).unsqueeze(-1)
                    w_old_hat = full_row_inv_rotate_torch(q_old_b) * s_old_b * su_gu_f16.to(torch.float32).view(1, 1, hidden)

                    h32 = h_b.to(torch.float32)
                    sig_old_acc += float((torch.bmm(w_b32, h32) * w_b32).sum().item())
                    d_old = w_b32 - w_old_hat
                    d_new = w_b32 - w_new_hat
                    err_old_acc += float((torch.bmm(d_old, h32) * d_old).sum().item())
                    err_new_acc += float((torch.bmm(d_new, h32) * d_new).sum().item())

                    packed_gu_u8[b0:b1].copy_(pk_b.to("cpu"))
                    s_gu_tail[b0:b1].copy_(s_b.to("cpu"))
                    del w_b32, h_b, h_sc, h_rot, w_rot, q_b, s_b, pk_b, w_new_hat, q_old_b, w_old_hat, h32, d_old, d_new

            sqnr_gu_old = 10.0 * math.log10(max(sig_old_acc, 1e-24) / max(err_old_acc, 1e-24))
            sqnr_gu_new = 10.0 * math.log10(max(sig_old_acc, 1e-24) / max(err_new_acc, 1e-24))
            del w_gu_tail, q_gu_old_full, su_gu_f16

            ld_base["moe"]["gate_up"]["hrq_w_t4"] = packed_gu_u8
            s_gu_full = ld_base["moe"]["gate_up"]["hrq_s"].clone()
            s_gu_full[prefix_gu:] = s_gu_tail
            ld_base["moe"]["gate_up"]["hrq_s"] = s_gu_full
            ckpt_payload["gu_w_t4"] = packed_gu_u8
            ckpt_payload["gu_s_tail"] = s_gu_tail

        del h_gu_tail
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 4. Stage 2: Post-quant H_down through UPDATED `q_gu` + `down` DL1 LDLQ + FP64 Cholesky `down.hrq_su` polish
        q_gu_new = unpack_split_codes_torch(
            ld_base["moe"]["gate_up"],
            gu_counts,
            device=dev,
            t4_codec=(codec if n4_gu > 0 else "t4"),
        )
        gu_n_mr = None if n4_gu == 0 else prefix_gu

        if n4_dn > 0:
            gu_su_gpu = ld_base["moe"]["gate_up"]["hrq_su"].to(device=dev, dtype=torch.float16).float()
            gu_s_gpu = ld_base["moe"]["gate_up"]["hrq_s"].to(device=dev, dtype=torch.float16).float()
            h_dn_tail = torch.zeros((n4_dn, inter, inter), device=dev, dtype=torch.float32)
            sum_g2_dn = [0.0] * n4_dn
            sum_g4_dn = [0.0] * n4_dn
            dn_diag_acc = torch.zeros((inter,), device=dev, dtype=torch.float64)
            dn_tok_acc = 0

            with torch.no_grad():
                for i0 in range(0, n_calib, batch_size):
                    i1 = min(i0 + batch_size, n_calib)
                    xf = x_mlp_cpu[i0:i1].to(device=dev).reshape(-1, hidden)
                    r_logits = F.linear(xf.float(), w_router_gpu)
                    probs = F.softmax(r_logits, dim=-1)
                    tw, tids = torch.topk(probs, k=cfg.num_experts_per_tok, dim=-1, largest=True, sorted=True)
                    if cfg.norm_topk_prob:
                        tw = tw / torch.clamp(tw.sum(dim=-1, keepdim=True), min=1e-12)
                    fe = tids.reshape(-1)
                    fw = tw.reshape(-1)
                    tidx = torch.arange(xf.shape[0], device=dev).repeat_interleave(cfg.num_experts_per_tok)
                    mask_tail = fe >= prefix_dn
                    if bool(torch.any(mask_tail).item()):
                        fe_t = fe[mask_tail]
                        fw_t = fw[mask_tail]
                        st_t = tidx[mask_tail]
                        x_rot = full_row_rotate_torch(xf.float() * gu_su_gpu.unsqueeze(0)).to(torch.float16).float()
                        ord_e = torch.argsort(fe_t, stable=True)
                        se_abs, st, sw = fe_t[ord_e], st_t[ord_e], fw_t[ord_e]
                        cnts = torch.bincount(se_abs - prefix_dn, minlength=n4_dn).tolist()
                        cur = 0
                        for li, c in enumerate(cnts):
                            if c == 0:
                                continue
                            e_abs = prefix_dn + li
                            we = sw[cur : cur + c]
                            w_gu_e = (q_gu_new[e_abs].float() + 0.5) if (gu_n_mr is None or e_abs < gu_n_mr) else q_gu_new[e_abs].float()
                            gu_out = F.linear(x_rot[st[cur : cur + c]], w_gu_e) * gu_s_gpu[e_abs]
                            mid = swiglu_clamped_f16_torch(gu_out[:, 0::2], gu_out[:, 1::2]).float()
                            dn_diag_acc.add_((mid * mid).sum(dim=0).to(torch.float64))
                            dn_tok_acc += c
                            g2 = we * we
                            sum_g2_dn[li] += float(g2.sum().item())
                            sum_g4_dn[li] += float((g2 * g2).sum().item())
                            mg = mid * we.unsqueeze(-1)
                            h_dn_tail[li].add_(mg.T @ mg)
                            cur += c

            del gu_su_gpu, gu_s_gpu
            neff_dn = [
                (sum_g2_dn[li] ** 2) / max(sum_g4_dn[li], 1e-30) if sum_g4_dn[li] > 0.0 else 0.0
                for li in range(n4_dn)
            ]
            live_dn = [li for li in range(n4_dn) if sum_g2_dn[li] > 0.0]
            if live_dn:
                med_dn_diag = torch.stack(
                    [torch.clamp(torch.diagonal(h_dn_tail[li]) / max(sum_g2_dn[li], 1e-12), min=1e-12) for li in live_dn],
                    dim=0,
                ).mean(dim=0)
            elif dn_tok_acc > 0:
                med_dn_diag = torch.clamp((dn_diag_acc / float(dn_tok_acc)).to(torch.float32), min=1e-12)
            else:
                med_dn_diag = torch.ones((inter,), device=dev, dtype=torch.float32)

            w_dn_raw = src.read_tensor_torch(f"layers.{l_idx}.mlp.experts.down_proj", device="cpu", dtype=torch.bfloat16)
            src_idx_dn = torch.tensor([perm_l[e] for e in range(prefix_dn, n_experts)], dtype=torch.long)
            w_dn_tail = w_dn_raw[src_idx_dn].contiguous()
            del w_dn_raw

            su_dn_tail = torch.empty((n4_dn, inter), device=dev, dtype=torch.float16)
            for li in range(n4_dn):
                hd_e = (
                    torch.clamp(torch.diagonal(h_dn_tail[li]) / sum_g2_dn[li], min=1e-12)
                    if sum_g2_dn[li] > 0.0
                    else med_dn_diag
                )
                su_dn_tail[li] = compute_equilibration_su_torch(
                    w_dn_tail[li].to(dev), hd_e, mode="heq", tensor_name=f"l{l_idx}.moe.dn.{prefix_dn + li}"
                )

            q_dn_old_full = unpack_split_codes_torch(ld_base["moe"]["down"], dn_counts, device="cpu", t4_codec="t4")
            s_dn_old_tail = ld_base["moe"]["down"]["hrq_s"][prefix_dn:]
            su_dn_old_tail = ld_base["moe"]["down"]["hrq_su"][prefix_dn:]

            packed_dn_u8 = torch.empty((n4_dn, hidden, (inter // DL1_BLOCK_WEIGHTS) * spec.bytes_per_blk), device="cpu", dtype=torch.uint8)
            s_dn_tail = torch.empty((n4_dn, inter if False else hidden), device="cpu", dtype=torch.float16)
            su_dn_pol_tail = torch.empty((n4_dn, inter), device="cpu", dtype=torch.float16)

            sig_dn_acc = 0.0
            err_dn_old_acc = 0.0
            err_dn_new_acc = 0.0
            h_dn_fb = torch.diag(med_dn_diag.to(torch.float64))

            bs_dn = max(1, int(expert_batch_dn))
            with torch.no_grad():
                for b0 in range(0, n4_dn, bs_dn):
                    b1 = min(b0 + bs_dn, n4_dn)
                    bs = b1 - b0
                    w_b32 = w_dn_tail[b0:b1].to(device=dev, dtype=torch.float32)
                    su_b = su_dn_tail[b0:b1]
                    su_b64 = su_b.to(torch.float64)
                    su_inv_b32 = (1.0 / su_b64).to(torch.float32)
                    h_b = torch.empty((bs, inter, inter), device=dev, dtype=torch.float64)
                    neffs_b = []
                    for bi in range(bs):
                        li = b0 + bi
                        if sum_g2_dn[li] > 0.0:
                            he = h_dn_tail[li].to(torch.float64)
                            h_b[bi] = 0.5 * (he + he.T)
                            neffs_b.append(neff_dn[li])
                        else:
                            h_b[bi] = h_dn_fb
                            neffs_b.append(1.0)
                    h_sc = h_b * (su_b64[:, :, None] * su_b64[:, None, :])
                    h_rot = full_row_rotate_torch(full_row_rotate_torch(h_sc).transpose(-2, -1)).transpose(-2, -1)
                    w_rot = full_row_rotate_torch(w_b32 * su_inv_b32.unsqueeze(1))

                    q_b, s_b, pk_b = quantize_dl1_stream_ldlq_batch_torch(
                        w_rot, h_rot, codec, kish_neffs=neffs_b, lookahead_steps=lookahead_steps, passes=passes
                    )
                    if not verified_bitstream:
                        u_chk = unpack_dl1_stream_np(pk_b[0, :8].cpu().numpy(), codec)
                        assert (u_chk == q_b[0, :8].cpu().numpy()).all(), f"bitstream mismatch at L{l_idx} dn {codec}"
                        verified_bitstream = True

                    # Exact FP64 Cholesky per-expert hrq_su polish + strictly monotonic F16 scale refit (NO +0.5!)
                    m0 = full_row_inv_rotate_torch(q_b.to(torch.float32))
                    m_b32 = m0 * s_b.to(torch.float32).unsqueeze(-1)
                    mtm_b64 = torch.bmm(m_b32.transpose(-2, -1), m_b32).to(torch.float64)
                    mtw_b64 = torch.bmm(m_b32.transpose(-2, -1), w_b32).to(torch.float64)
                    u_pol_b = torch.empty_like(su_b)
                    for bi in range(bs):
                        a_e = mtm_b64[bi] * h_b[bi]
                        b_e = (mtw_b64[bi] * h_b[bi]).sum(dim=1)
                        u_p, _, _ = _solve_quadratic_su_polish_torch(a_e, b_e, su_b[bi])
                        u_pol_b[bi] = u_p
                    h_dn_scale = torch.clamp(torch.diagonal(h_b, dim1=-2, dim2=-1).mean(dim=-1), min=1e-12)
                    h_dn_norm32 = (h_b / h_dn_scale[:, None, None]).to(torch.float32)
                    z_b = m0 * u_pol_b.to(torch.float32).unsqueeze(1)
                    zh_b = torch.bmm(z_b, h_dn_norm32)
                    num64 = (w_b32 * zh_b).sum(dim=-1).to(torch.float64)
                    den64 = torch.clamp((z_b * zh_b).sum(dim=-1).to(torch.float64), min=1e-18)
                    s_cur64 = s_b.to(torch.float64)
                    s_cand_b = torch.clamp((num64 / den64).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
                    sc64 = s_cand_b.to(torch.float64)
                    s_fin_b = torch.where(
                        sc64 * (sc64 * den64 - 2.0 * num64) < s_cur64 * (s_cur64 * den64 - 2.0 * num64),
                        s_cand_b,
                        s_b,
                    )
                    w_new_hat = z_b * s_fin_b.to(torch.float32).unsqueeze(-1)

                    q_old_b = q_dn_old_full[prefix_dn + b0 : prefix_dn + b1].to(device=dev, dtype=torch.float32) + 0.5
                    s_old_b = s_dn_old_tail[b0:b1].to(device=dev, dtype=torch.float32).unsqueeze(-1)
                    su_old_b = su_dn_old_tail[b0:b1].to(device=dev, dtype=torch.float32).unsqueeze(1)
                    w_old_hat = full_row_inv_rotate_torch(q_old_b) * s_old_b * su_old_b

                    h32 = h_b.to(torch.float32)
                    sig_dn_acc += float((torch.bmm(w_b32, h32) * w_b32).sum().item())
                    d_old = w_b32 - w_old_hat
                    d_new = w_b32 - w_new_hat
                    err_dn_old_acc += float((torch.bmm(d_old, h32) * d_old).sum().item())
                    err_dn_new_acc += float((torch.bmm(d_new, h32) * d_new).sum().item())

                    packed_dn_u8[b0:b1].copy_(pk_b.to("cpu"))
                    s_dn_tail[b0:b1].copy_(s_fin_b.to("cpu"))
                    su_dn_pol_tail[b0:b1].copy_(u_pol_b.to("cpu"))
                    del w_b32, su_b, su_b64, su_inv_b32, h_b, h_sc, h_rot, w_rot, q_b, s_b, pk_b, m0, m_b32, mtm_b64, mtw_b64, u_pol_b, z_b, zh_b, w_new_hat, q_old_b, s_old_b, su_old_b, w_old_hat, h32, d_old, d_new

            sqnr_dn_old = 10.0 * math.log10(max(sig_dn_acc, 1e-24) / max(err_dn_old_acc, 1e-24))
            sqnr_dn_new = 10.0 * math.log10(max(sig_dn_acc, 1e-24) / max(err_dn_new_acc, 1e-24))
            del w_dn_tail, q_dn_old_full, su_dn_tail, h_dn_tail

            ld_base["moe"]["down"]["hrq_w_t4"] = packed_dn_u8
            s_dn_full = ld_base["moe"]["down"]["hrq_s"].clone()
            s_dn_full[prefix_dn:] = s_dn_tail
            ld_base["moe"]["down"]["hrq_s"] = s_dn_full
            su_dn_full = ld_base["moe"]["down"]["hrq_su"].clone()
            su_dn_full[prefix_dn:] = su_dn_pol_tail
            ld_base["moe"]["down"]["hrq_su"] = su_dn_full
            ckpt_payload["dn_w_t4"] = packed_dn_u8
            ckpt_payload["dn_s_tail"] = s_dn_tail
            ckpt_payload["dn_su_tail"] = su_dn_pol_tail

        q_dn_new = unpack_split_codes_torch(
            ld_base["moe"]["down"],
            dn_counts,
            device=dev,
            t4_codec=(codec if n4_dn > 0 else "t4"),
        )
        dn_n_mr = None if n4_dn == 0 else prefix_dn

        # 5. Advance post-attention `h_buf` through updated MoE + `mlp_hc` writeback
        moe_raw = ld_base["moe"]
        moe_gpu = {
            "router": w_router_gpu,
            "shared_expert_gate": moe_raw["shared_expert_gate"].to(device=dev),
            "shared_expert": {
                k: (
                    {sk: (sv.to(device=dev) if hasattr(sv, "to") else sv) for sk, sv in v.items()}
                    if isinstance(v, dict)
                    else (v.to(device=dev) if hasattr(v, "to") else v)
                )
                for k, v in moe_raw["shared_expert"].items()
            },
            "gate_up": {
                "hrq_s": moe_raw["gate_up"]["hrq_s"].to(device=dev),
                "hrq_su": moe_raw["gate_up"]["hrq_su"].to(device=dev),
            },
            "down": {
                "hrq_s": moe_raw["down"]["hrq_s"].to(device=dev),
                "hrq_su": moe_raw["down"]["hrq_su"].to(device=dev),
            },
        }
        with torch.no_grad():
            for i0 in range(0, n_calib, batch_size):
                i1 = min(i0 + batch_size, n_calib)
                hb = h_buf[i0:i1].to(device=dev)
                xm = x_mlp_cpu[i0:i1].to(device=dev)
                inj_m = inj_mlp_cpu[i0:i1].to(device=dev)
                m_out = _moe_quant_forward_torch(
                    xm,
                    moe_gpu,
                    q_gu_new,
                    q_dn_new,
                    cfg,
                    gu_n_mid_riser=gu_n_mr,
                    dn_n_mid_riser=dn_n_mr,
                )
                hb = hc_writeback_torch(hb, m_out, inj_m, cfg.hc_count)
                h_buf[i0:i1].copy_(hb.to(h_buf.device))

        m_rec = {
            "layer": l_idx,
            "n4_gu": n4_gu,
            "n4_dn": n4_dn,
            "sqnr_gu_t4_db": None if sqnr_gu_old is None else round(sqnr_gu_old, 3),
            "sqnr_gu_dl1_db": None if sqnr_gu_new is None else round(sqnr_gu_new, 3),
            "sqnr_dn_t4_db": None if sqnr_dn_old is None else round(sqnr_dn_old, 3),
            "sqnr_dn_dl1_db": None if sqnr_dn_new is None else round(sqnr_dn_new, 3),
            "elapsed_s": round(time.monotonic() - t_l, 1),
        }
        ckpt_payload["metrics"] = m_rec
        save_layer_checkpoint_atomic(ckpt_path, ckpt_payload)
        layer_metrics.append(m_rec)

        gu_str = (
            f"gu {sqnr_gu_old:.2f}->{sqnr_gu_new:.2f}dB (+{sqnr_gu_new - sqnr_gu_old:.2f})"
            if sqnr_gu_old is not None and sqnr_gu_new is not None
            else "gu n4=0"
        )
        dn_str = (
            f"dn {sqnr_dn_old:.2f}->{sqnr_dn_new:.2f}dB (+{sqnr_dn_new - sqnr_dn_old:.2f})"
            if sqnr_dn_old is not None and sqnr_dn_new is not None
            else "dn n4=0"
        )
        _log(f"L{l_idx:02d}/{n_layers - 1} [n4={n4_gu}/{n4_dn}]: {gu_str} | {dn_str} ({m_rec['elapsed_s']:.1f}s)")

        del ld_base, x_mlp_cpu, inj_mlp_cpu, q_gu_new, q_dn_new, moe_gpu, w_router_gpu, ckpt_payload
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    del h_chunks, ple_calib, ple_calib_chunks
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 6. Build replacement map from checkpoints and stream-export full sharded `hrnax-v6` pack!
    _log(f"assembling sharded hrnax-v6 pack -> {out_dir}")
    replacements: Dict[str, RawTensorSpec] = {}
    for l_idx in range(n_layers):
        ckpt_path = ckpt_root / f"layer_{l_idx:02d}.pt"
        if not ckpt_path.is_file():
            continue
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        exp = f"{lm}.layers.{l_idx}.mlp.experts"
        gu_c = gu_counts_all[l_idx]
        dn_c = dn_counts_all[l_idx]
        prefix_gu = sum(int(c) for c in gu_c[:-1])
        prefix_dn = sum(int(c) for c in dn_c[:-1])
        if "gu_w_t4" in ck:
            replacements[f"{exp}.gate_up.hrq_w_t4"] = tensor_to_int_spec(
                f"{exp}.gate_up.hrq_w_t4", ck["gu_w_t4"], "U8"
            )
            s_gu_base = reader.read_torch(f"{exp}.gate_up.hrq_s", device="cpu", dtype=torch.float16)
            s_gu_base[prefix_gu:] = ck["gu_s_tail"].to(dtype=torch.float16)
            replacements[f"{exp}.gate_up.hrq_s"] = tensor_to_f16_spec(
                f"{exp}.gate_up.hrq_s", s_gu_base, check_positive=True
            )
        if "dn_w_t4" in ck:
            replacements[f"{exp}.down.hrq_w_t4"] = tensor_to_int_spec(
                f"{exp}.down.hrq_w_t4", ck["dn_w_t4"], "U8"
            )
            s_dn_base = reader.read_torch(f"{exp}.down.hrq_s", device="cpu", dtype=torch.float16)
            s_dn_base[prefix_dn:] = ck["dn_s_tail"].to(dtype=torch.float16)
            replacements[f"{exp}.down.hrq_s"] = tensor_to_f16_spec(
                f"{exp}.down.hrq_s", s_dn_base, check_positive=True
            )
            su_dn_base = reader.read_torch(f"{exp}.down.hrq_su", device="cpu", dtype=torch.float16)
            su_dn_base[prefix_dn:] = ck["dn_su_tail"].to(dtype=torch.float16)
            replacements[f"{exp}.down.hrq_su"] = tensor_to_f16_spec(
                f"{exp}.down.hrq_su", su_dn_base, check_nonzero=True
            )
        del ck

    writer = StreamingHrnaxV6ShardWriter(out_dir, shard_max_bytes=DEFAULT_SHARD_MAX_BYTES)
    for tname in reader.tensor_names:
        if tname in replacements:
            writer.add(replacements.pop(tname))
        else:
            dt, shp, raw = reader.read_raw(tname)
            writer.add(RawTensorSpec(tname, dt, shp, raw))
    if replacements:
        raise RuntimeError(f"unmatched replacement tensors: {sorted(replacements)}")

    qcfg_out = dict(qcfg)
    if codec != "t4":
        qcfg_out["t4_codec"] = codec
    base_cfg_out = dict(reader.raw_config)
    export_rep = writer.finalize(
        quantization_config=qcfg_out,
        base_config=base_cfg_out,
        aux_source_dir=base_pack,
    )
    integrity = verify_qwen4_v6_pack_integrity(out_dir)
    _log(
        f"EXPORTED {out_dir}: {export_rep['shards']} shards, {export_rep['tensors']} tensors, "
        f"{export_rep['total_gib']:.3f} GiB (SHA256 verified {integrity['verified_files']} files)"
    )

    result: Dict[str, Any] = {
        "codec": codec,
        "lookahead_steps": lookahead_steps,
        "passes": passes,
        "base_pack": str(base_pack),
        "out_dir": str(out_dir),
        "export": export_rep,
        "integrity": integrity,
        "layers": layer_metrics,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }

    # 7. Blind `sealed` full-vocab KL comparison against the exact same BF16 teacher!
    if not skip_eval and sealed_ids is not None:
        n_toks_sealed = n_sealed * seq_len
        teacher: Optional[Dict[str, Any]] = None
        if teacher_cache_pt is not None and Path(teacher_cache_pt).is_file():
            cand = torch.load(teacher_cache_pt, map_location="cpu", weights_only=False)
            if (
                isinstance(cand, dict)
                and "top64_idx" in cand
                and int(cand["top64_idx"].shape[0]) == n_toks_sealed
            ):
                _log(f"loaded sealed_{n_sealed} teacher cache from {teacher_cache_pt}")
                teacher = cand
            else:
                _log(f"teacher cache {teacher_cache_pt} shape mismatch; computing fresh streaming BF16 teacher")

        if teacher is None:
            _log(f"computing streaming BF16 teacher for sealed_{n_sealed} (1 layer at a time)")
            teacher = _compute_streaming_bf16_teacher_top64(
                src,
                sealed_ids,
                ple_sealed,
                device=device,
                batch_size=batch_size,
                logit_batch_size=logit_batch_size,
                log_fn=_log,
            )
            if teacher_cache_pt is not None:
                Path(teacher_cache_pt).parent.mkdir(parents=True, exist_ok=True)
                torch.save(teacher, teacher_cache_pt)

        _log(f"evaluating base_pack ({base_pack}) on sealed_{n_sealed}...")
        eval_base = eval_hrnax_v6_pack_streaming_torch(
            base_pack,
            sealed_ids,
            ple_sealed,
            teacher,
            device=device,
            batch_size=batch_size,
            logit_batch_size=logit_batch_size,
        )
        _log(
            f"BASE S1     : KL={eval_base['kl']:.6f} | p95={eval_base['p95_kl']:.6f} | "
            f"top1={eval_base['top1']*100:.2f}% | ppl={eval_base.get('ppl', 0.0):.3f}"
        )

        _log(f"evaluating S1-DL1 ({out_dir}) on sealed_{n_sealed}...")
        eval_dl1 = eval_hrnax_v6_pack_streaming_torch(
            out_dir,
            sealed_ids,
            ple_sealed,
            teacher,
            device=device,
            batch_size=batch_size,
            logit_batch_size=logit_batch_size,
        )
        kl_gain = eval_base["kl"] - eval_dl1["kl"]
        kl_red_pct = 100.0 * kl_gain / max(eval_base["kl"], 1e-12)
        _log(
            f"S1-DL1 ({codec}): KL={eval_dl1['kl']:.6f} | p95={eval_dl1['p95_kl']:.6f} | "
            f"top1={eval_dl1['top1']*100:.2f}% | ppl={eval_dl1.get('ppl', 0.0):.3f} | "
            f"gain={kl_gain:+.6f} ({kl_red_pct:+.1f}%)"
        )
        result["eval_base_s1"] = eval_base
        result["eval_s1_dl1"] = eval_dl1
        result["kl_gain"] = round(kl_gain, 6)
        result["kl_reduction_pct"] = round(kl_red_pct, 2)

    if eval_out is not None:
        atomic_write_json(eval_out, result)
        _log(f"wrote report -> {eval_out}")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Surgical S1-DL1 pack cooker for Qwen4-35B-A3B")
    ap.add_argument("--base-pack", default="/content/qwen4_loop/packs/s1")
    ap.add_argument("--src", default="/content/qwen4_loop/src")
    ap.add_argument("--calib", default="/content/qwen4_loop/corpus/calib_512.jsonl")
    ap.add_argument("--sealed", default="/content/qwen4_loop/corpus/sealed_256.jsonl")
    ap.add_argument("--ple-cache", default="/content/qwen4_loop/ple_cache")
    ap.add_argument("--teacher-cache", default="/content/cptc_c1b/cache_view/teacher_cache/sealed_256_teacher.pt")
    ap.add_argument("--ckpt-dir", default="/content/cptc_c1b/ckpts/s1-dl1-4b")
    ap.add_argument("--out-dir", default="/content/cptc_c1b/packs/qwen4-35b-a3b-dl1-s1")
    ap.add_argument("--eval-out", default="/content/cptc_c1b/reports/s1_dl1_eval.json")
    ap.add_argument("--codec", choices=("dl1_4b", "dl1_3b", "dl1_2b"), default="dl1_4b")
    ap.add_argument("--lookahead", type=int, default=6)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--logit-batch-size", type=int, default=4)
    ap.add_argument("--expert-batch-gu", type=int, default=16)
    ap.add_argument("--expert-batch-dn", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args(argv)

    cook_s1_dl1_pack(
        base_pack=args.base_pack,
        src_dir=args.src,
        calib_jsonl=args.calib,
        out_dir=args.out_dir,
        ckpt_dir=args.ckpt_dir,
        codec=args.codec,
        sealed_jsonl=args.sealed,
        ple_cache_dir=args.ple_cache,
        teacher_cache_pt=args.teacher_cache,
        eval_out=args.eval_out,
        lookahead_steps=args.lookahead,
        passes=args.passes,
        batch_size=args.batch_size,
        logit_batch_size=args.logit_batch_size,
        expert_batch_gu=args.expert_batch_gu,
        expert_batch_dn=args.expert_batch_dn,
        device=args.device,
        skip_eval=args.skip_eval,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
