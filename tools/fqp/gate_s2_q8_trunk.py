"""L4-compatible layer-streaming Gate S2 (`Q8_64`) non-MoE trunk ablation for Qwen4."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_Q8_ARMS: Tuple[str, ...] = (
    "bf16_teacher",
    "hc_mixers",
    "qsa",
    "shared_expert",
    "deltanet",
    "embed",
    "all_trunk",
)

ARM_MODULES: Dict[str, Set[str]] = {
    "bf16_teacher": set(),
    "hc_mixers": {"hc_mixers"},
    "qsa": {"qsa"},
    "shared_expert": {"shared_expert"},
    "deltanet": {"deltanet"},
    "embed": {"embed"},
    "ple_proj": {"ple_proj"},
    "all_trunk": {"hc_mixers", "qsa", "shared_expert", "deltanet", "embed"},
    "all_trunk_plus_ple": {"hc_mixers", "qsa", "shared_expert", "deltanet", "embed", "ple_proj"},
}


def quantize_dequant_q8_64_torch(w: Any, group_size: int = 64) -> Any:
    """Clean-room unsigned 8-bit MLX-affine (`bits=8, group_size=64`) quantize+dequant."""
    import torch

    if w.ndim != 2 or w.shape[1] % group_size != 0:
        raise ValueError(f"Q8_64 requires 2D [N, K] with K % {group_size} == 0, got {tuple(w.shape)}")
    n, k = w.shape
    ng = k // group_size
    g = w.float().reshape(n, ng, group_size)
    w_min = g.amin(dim=-1, keepdim=True)
    w_max = g.amax(dim=-1, keepdim=True)
    span = w_max - w_min
    scale = torch.where(span > 0.0, span / 255.0, torch.ones_like(span)).to(torch.bfloat16).float()
    bias = w_min.to(torch.bfloat16).float()
    q = torch.clamp(torch.round((g - bias) / scale), 0.0, 255.0)
    return (q * scale + bias).reshape(n, k).to(w.dtype)


def build_q8_64_layer_override(
    ld: Dict[str, Any],
    cfg: Any,
    layer_idx: int,
    module_set: Set[str],
    *,
    group_size: int = 64,
) -> Dict[str, Any]:
    """Build per-layer `Q8_64` override dict, keeping all routed MoE and fragile tensors BF16."""
    ov: Dict[str, Any] = {}
    if not module_set:
        return ov

    if "hc_mixers" in module_set:
        ov["attn_hc"] = {
            "mix_down": quantize_dequant_q8_64_torch(ld["attn_hc"]["mix_down"], group_size=group_size),
            "mix_up": quantize_dequant_q8_64_torch(ld["attn_hc"]["mix_up"], group_size=group_size),
        }
        ov["mlp_hc"] = {
            "mix_down": quantize_dequant_q8_64_torch(ld["mlp_hc"]["mix_down"], group_size=group_size),
            "mix_up": quantize_dequant_q8_64_torch(ld["mlp_hc"]["mix_up"], group_size=group_size),
        }

    if "qsa" in module_set and cfg.is_qsa(layer_idx):
        attn = ld["attn"]
        ov["attn"] = {
            "q_proj": quantize_dequant_q8_64_torch(attn["q_proj"], group_size=group_size),
            "k_proj": quantize_dequant_q8_64_torch(attn["k_proj"], group_size=group_size),
            "v_proj": quantize_dequant_q8_64_torch(attn["v_proj"], group_size=group_size),
            "o_proj": quantize_dequant_q8_64_torch(attn["o_proj"], group_size=group_size),
        }

    if "deltanet" in module_set and not cfg.is_qsa(layer_idx):
        attn = ld["attn"]
        ov["attn"] = {
            "in_proj_qkv": quantize_dequant_q8_64_torch(attn["in_proj_qkv"], group_size=group_size),
            "in_proj_z": quantize_dequant_q8_64_torch(attn["in_proj_z"], group_size=group_size),
            "out_proj": quantize_dequant_q8_64_torch(attn["out_proj"], group_size=group_size),
        }

    if "shared_expert" in module_set:
        moe = ld["moe"]
        ov["moe"] = {
            "shared_gate": quantize_dequant_q8_64_torch(moe["shared_gate"], group_size=group_size),
            "shared_up": quantize_dequant_q8_64_torch(moe["shared_up"], group_size=group_size),
            "shared_down": quantize_dequant_q8_64_torch(moe["shared_down"], group_size=group_size),
        }

    if "ple_proj" in module_set and "ple" in ld:
        ple = ld["ple"]
        ov["ple"] = {
            "key_proj": quantize_dequant_q8_64_torch(ple["key_proj"], group_size=group_size),
            "value_proj": quantize_dequant_q8_64_torch(ple["value_proj"], group_size=group_size),
        }

    return ov


def _load_corpus_records(jsonl_path: Path | str, max_seqs: Optional[int] = None) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if "input_ids" not in obj:
                raise ValueError(f"Corpus record missing 'input_ids' in {jsonl_path}")
            records.append(obj)
            if max_seqs is not None and len(records) >= max_seqs:
                break
    if not records:
        raise ValueError(f"Empty corpus: {jsonl_path}")
    return records


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{int(time.time() * 1000)}")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _eval_x_final_against_teacher(
    model: Any,
    x_final: Any,
    teacher_x_final: Any,
    input_ids: Any,
    *,
    domains: Sequence[str],
    score_masks: Sequence[Sequence[bool]],
    logit_batch_size: int = 2,
) -> Dict[str, Any]:
    """Compute masked + unmasked full-vocab KL, Top-1, PPL, and per-domain breakdown."""
    import torch
    import torch.nn.functional as F

    n_seqs, seq_len, _ = x_final.shape
    t_steps = seq_len - 1
    dev = model.device
    w_head = model.lm_head

    kl_all: List[float] = []
    kl_masked: List[float] = []
    top1_all_hits = 0
    top1_all_tot = 0
    top1_m_hits = 0
    top1_m_tot = 0
    ce_m_sum = 0.0
    lt5_hits = 0
    lt5_tot = 0

    dom_kl: Dict[str, List[float]] = defaultdict(list)
    dom_hits: Dict[str, int] = defaultdict(int)
    dom_tot: Dict[str, int] = defaultdict(int)

    with torch.no_grad():
        for i0 in range(0, n_seqs, max(1, logit_batch_size)):
            i1 = min(i0 + max(1, logit_batch_size), n_seqs)
            xb_q = x_final[i0:i1, :-1, :].to(dev)
            xb_t = teacher_x_final[i0:i1, :-1, :].to(dev)
            targets = input_ids[i0:i1, 1:].to(dev)

            logits_q = F.linear(xb_q.to(w_head.dtype), w_head).float()
            logits_t = F.linear(xb_t.to(w_head.dtype), w_head).float()

            logp_q = F.log_softmax(logits_q, dim=-1)
            logp_t = F.log_softmax(logits_t, dim=-1)
            p_t = logp_t.exp()

            kl_tok = torch.sum(p_t * (logp_t - logp_q), dim=-1).clamp(min=0.0)
            arg_t = logits_t.argmax(dim=-1)
            arg_q = logits_q.argmax(dim=-1)
            match = (arg_t == arg_q)
            nll_q = F.cross_entropy(
                logits_q.reshape(-1, logits_q.shape[-1]),
                targets.reshape(-1),
                reduction="none",
            ).view(targets.shape)
            t_nll = -torch.gather(logp_t, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            lt5_mask = t_nll < math.log(5.0)

            kl_cpu = kl_tok.cpu()
            match_cpu = match.cpu()
            nll_cpu = nll_q.cpu()
            lt5_cpu = lt5_mask.cpu()

            for b_off in range(i1 - i0):
                seq_idx = i0 + b_off
                dom = domains[seq_idx]
                sm = score_masks[seq_idx]
                row_kl = kl_cpu[b_off]
                row_match = match_cpu[b_off]
                row_nll = nll_cpu[b_off]
                row_lt5 = lt5_cpu[b_off]

                kl_all.extend(float(v) for v in row_kl.tolist())
                top1_all_hits += int(row_match.sum().item())
                top1_all_tot += int(t_steps)

                for t_pos in range(t_steps):
                    if not sm[t_pos + 1]:
                        continue
                    kv = float(row_kl[t_pos].item())
                    mv = bool(row_match[t_pos].item())
                    kl_masked.append(kv)
                    top1_m_tot += 1
                    if mv:
                        top1_m_hits += 1
                    ce_m_sum += float(row_nll[t_pos].item())
                    dom_kl[dom].append(kv)
                    dom_tot[dom] += 1
                    if mv:
                        dom_hits[dom] += 1
                    if bool(row_lt5[t_pos].item()):
                        lt5_tot += 1
                        if mv:
                            lt5_hits += 1

    def _stats(vals: List[float], hits: int, tot: int) -> Dict[str, Any]:
        if not vals or tot == 0:
            return {"kl": 0.0, "med_kl": 0.0, "p95_kl": 0.0, "top1": 1.0, "tokens": 0}
        sv = sorted(vals)
        n = len(sv)
        return {
            "kl": sum(sv) / n,
            "med_kl": sv[n // 2],
            "p95_kl": sv[min(n - 1, int(0.95 * (n - 1)))],
            "top1": hits / tot,
            "tokens": tot,
        }

    masked_stats = _stats(kl_masked, top1_m_hits, top1_m_tot)
    unmasked_stats = _stats(kl_all, top1_all_hits, top1_all_tot)
    ce_m = (ce_m_sum / top1_m_tot) if top1_m_tot > 0 else 0.0
    ppl_m = math.exp(min(ce_m, 20.0))
    per_domain = {
        d: {
            "kl": sum(dom_kl[d]) / len(dom_kl[d]),
            "top1": dom_hits[d] / dom_tot[d],
            "tokens": dom_tot[d],
        }
        for d in sorted(dom_tot.keys())
        if dom_tot[d] > 0
    }
    return {
        "kl": masked_stats["kl"],
        "med_kl": masked_stats["med_kl"],
        "p95_kl": masked_stats["p95_kl"],
        "top1": masked_stats["top1"],
        "ce": ce_m,
        "ppl": ppl_m,
        "tokens": masked_stats["tokens"],
        "lt5_top1": (lt5_hits / lt5_tot) if lt5_tot > 0 else 1.0,
        "lt5_tokens": lt5_tot,
        "unmasked": unmasked_stats,
        "domains": per_domain,
    }


def run_qwen4_streaming_gate_s2_q8(
    *,
    corpus_jsonl: Path | str,
    model_dir: Path | str,
    out_json: Optional[Path | str] = None,
    ple_cache_dir: Optional[Path | str] = None,
    ple_source: Optional[Path | str] = None,
    arms: Sequence[str] = DEFAULT_Q8_ARMS,
    max_seqs: int = 128,
    batch_size: int = 4,
    logit_batch_size: int = 2,
    group_size: int = 64,
    profile: str = "speed",
    device: Optional[str] = None,
    use_chunked_deltanet: bool = True,
) -> Dict[str, Any]:
    """Run L4-safe single-pass layer-streamed `Q8_64` Gate S2 trunk ablation on Qwen4."""
    import torch

    from tools.hrnax.qwen4_decomp import _load_ple_gathered_torch
    from tools.hrnax.qwen4_ple_gather import gather_ple_corpus_from_source
    from tools.hrnax.qwen4_source import Qwen4TextModel, StreamingQwen4Source

    from .gate_s2_decomp import TrunkDecompInput, decide_gate_s2_trunk

    t_start = time.monotonic()
    dev = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    arm_list = list(dict.fromkeys(arms))
    if "bf16_teacher" not in arm_list:
        arm_list.insert(0, "bf16_teacher")
    for arm in arm_list:
        if arm not in ARM_MODULES:
            raise ValueError(f"Unknown Gate S2 Q8 arm {arm!r}; valid={sorted(ARM_MODULES.keys())}")

    records = _load_corpus_records(corpus_jsonl, max_seqs=max_seqs)
    sequences = [[int(t) for t in r["input_ids"]] for r in records]
    n_seqs = len(sequences)
    seq_len = len(sequences[0])
    if any(len(s) != seq_len for s in sequences):
        raise ValueError("Gate S2 Q8 streaming runner expects fixed-length sequences")

    domains = [str(r.get("domain", "unknown")) for r in records]
    score_masks = [
        [bool(x) for x in r["score_mask"]] if "score_mask" in r else [True] * seq_len
        for r in records
    ]
    ple_src = ple_source if ple_source is not None else model_dir

    def _run_with_cache(cache_dir: Path) -> Dict[str, Any]:
        ple_bf16_path = cache_dir / "ple_bf16.safetensors"
        need_gather = True
        if ple_bf16_path.is_file():
            ple_flat, lens = _load_ple_gathered_torch(ple_bf16_path)
            if len(lens) == n_seqs and all(int(a) == len(b) for a, b in zip(lens, sequences)):
                need_gather = False
        if need_gather:
            print(f"[gate-s2-q8] gathering PLE from {ple_src} -> {cache_dir}", file=sys.stderr, flush=True)
            gather_ple_corpus_from_source(ple_src, sequences, cache_dir)
            ple_flat, lens = _load_ple_gathered_torch(ple_bf16_path)

        ple_dim = int(ple_flat.shape[-1])
        ple_tensor = ple_flat.reshape(n_seqs, seq_len, ple_dim)
        ids_all = torch.tensor(sequences, dtype=torch.long)

        src = StreamingQwen4Source(model_dir)
        model = Qwen4TextModel.from_source_streaming_shell(src, device=dev, dtype=torch.bfloat16)
        cfg = model.config

        h_arms: Dict[str, Any] = {}
        h_plain = torch.empty((n_seqs, seq_len, cfg.hc_width), device="cpu", dtype=torch.bfloat16)
        with torch.no_grad():
            for i0 in range(0, n_seqs, max(1, batch_size)):
                i1 = min(i0 + max(1, batch_size), n_seqs)
                h_plain[i0:i1].copy_(model.embed_to_h(ids_all[i0:i1]).to("cpu"))

        need_q8_embed = any("embed" in ARM_MODULES[a] for a in arm_list)
        h_q8_embed = None
        if need_q8_embed:
            w_emb_q8 = quantize_dequant_q8_64_torch(model.embed_tokens, group_size=group_size)
            h_q8_embed = torch.empty((n_seqs, seq_len, cfg.hc_width), device="cpu", dtype=torch.bfloat16)
            with torch.no_grad():
                for i0 in range(0, n_seqs, max(1, batch_size)):
                    i1 = min(i0 + max(1, batch_size), n_seqs)
                    h_q8_embed[i0:i1].copy_(model.embed_to_h(ids_all[i0:i1], embed_override=w_emb_q8).to("cpu"))
            del w_emb_q8

        for arm in arm_list:
            if arm == "bf16_teacher":
                h_arms[arm] = h_plain
            elif "embed" in ARM_MODULES[arm]:
                assert h_q8_embed is not None
                h_arms[arm] = h_q8_embed.clone()
            else:
                h_arms[arm] = h_plain.clone()
        del h_q8_embed
        gc.collect()

        for l_idx in range(cfg.num_hidden_layers):
            ld = Qwen4TextModel.load_layer_from_source(src, l_idx, device=dev, dtype=torch.bfloat16)
            model.layers[l_idx] = ld
            pb = ple_tensor if (cfg.ple_layer_idx == l_idx) else None
            for arm in arm_list:
                mods = ARM_MODULES[arm]
                ov = build_q8_64_layer_override(ld, cfg, l_idx, mods, group_size=group_size)
                model.forward_layer_all(
                    l_idx,
                    h_arms[arm],
                    ple_all=pb,
                    batch_size=batch_size,
                    layer_override=ov if ov else None,
                    use_chunked_deltanet=use_chunked_deltanet,
                )
                del ov
            model.layers[l_idx] = None
            del ld
            gc.collect()
            if dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            if (l_idx + 1) % 5 == 0 or l_idx == cfg.num_hidden_layers - 1:
                print(
                    f"[gate-s2-q8] layer L{l_idx:02d}/{cfg.num_hidden_layers - 1} done ({time.monotonic() - t_start:.0f}s)",
                    file=sys.stderr,
                    flush=True,
                )

        del ple_tensor
        gc.collect()

        fhc_q8 = {
            "mix_down": quantize_dequant_q8_64_torch(model.final_hc["mix_down"], group_size=group_size),
            "mix_up": quantize_dequant_q8_64_torch(model.final_hc["mix_up"], group_size=group_size),
        }

        x_teacher = model.final_x_all(h_arms["bf16_teacher"], batch_size=batch_size)
        arm_results: Dict[str, Any] = {}
        for arm in arm_list:
            if arm == "bf16_teacher":
                x_arm = x_teacher
            else:
                fhc_ov = fhc_q8 if "hc_mixers" in ARM_MODULES[arm] else None
                x_arm = model.final_x_all(h_arms[arm], batch_size=batch_size, final_hc_override=fhc_ov)
            arm_results[arm] = _eval_x_final_against_teacher(
                model,
                x_arm,
                x_teacher,
                ids_all,
                domains=domains,
                score_masks=score_masks,
                logit_batch_size=logit_batch_size,
            )
            if arm != "bf16_teacher":
                del x_arm
        del x_teacher, h_arms, fhc_q8
        gc.collect()

        isolated_drops: Dict[str, Tuple[float, float]] = {}
        candidate_tiers: Dict[str, str] = {}
        for mod in ("hc_mixers", "qsa", "shared_expert", "deltanet", "ple_proj"):
            if mod in arm_results:
                r = arm_results[mod]
                isolated_drops[mod] = (max(0.0, 1.0 - float(r["top1"])), float(r["kl"]))
                candidate_tiers[mod] = "q8_64"

        all_res = arm_results.get("all_trunk") or arm_results.get("all_trunk_plus_ple")
        embed_kl = float(arm_results["embed"]["kl"]) if "embed" in arm_results else None
        decision = decide_gate_s2_trunk(
            TrunkDecompInput(
                bf16_trunk_top1=1.0,
                quantized_trunk_top1=float(all_res["top1"]) if all_res else 1.0,
                quantized_trunk_kl=float(all_res["kl"]) if all_res else 0.0,
                module_isolated_drops=isolated_drops,
                int8_embed_kl_delta=embed_kl,
            ),
            profile=profile,
            module_candidate_tiers=candidate_tiers,
        )

        report: Dict[str, Any] = {
            "gate": "gate_s2_q8_trunk",
            "group_size": group_size,
            "n_seqs": n_seqs,
            "seq_len": seq_len,
            "device": dev,
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "arms": arm_results,
            "decision": decision,
        }
        if out_json is not None:
            _atomic_write_json(Path(out_json), report)
        return report

    if ple_cache_dir is not None:
        cdir = Path(ple_cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        return _run_with_cache(cdir)
    with tempfile.TemporaryDirectory() as tmp:
        return _run_with_cache(Path(tmp))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="L4-safe layer-streaming Gate S2 Q8_64 trunk ablation.")
    ap.add_argument("--corpus", required=True, help="Path to sealed_256.jsonl")
    ap.add_argument("--model-dir", required=True, help="Local BF16 HF Qwen4 model directory")
    ap.add_argument("--out", required=True, help="Output JSON report path")
    ap.add_argument("--ple-cache-dir", default=None, help="Reusable directory for gathered PLE cache")
    ap.add_argument("--ple-source", default=None, help="Optional local consolidated PLE safetensors/dir")
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_Q8_ARMS), help="Subset of arms to run")
    ap.add_argument("--max-seqs", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--logit-batch-size", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--profile", default="speed", choices=("speed", "quality", "compact"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    rep = run_qwen4_streaming_gate_s2_q8(
        corpus_jsonl=args.corpus,
        model_dir=args.model_dir,
        out_json=args.out,
        ple_cache_dir=args.ple_cache_dir,
        ple_source=args.ple_source,
        arms=args.arms,
        max_seqs=args.max_seqs,
        batch_size=args.batch_size,
        logit_batch_size=args.logit_batch_size,
        group_size=args.group_size,
        profile=args.profile,
        device=args.device,
    )
    print(json.dumps({"decision": rep["decision"], "elapsed_s": rep["elapsed_s"]}, indent=2))
    return 0
