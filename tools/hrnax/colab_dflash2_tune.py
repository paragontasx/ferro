"""Turnkey Colab Pro A100 (80 GB) / G4 (96 GB Blackwell) runbook for DFlash2 v3 tuning (`$0` Runpod).

Owner-run only (never launched automatically by coding sessions):
  1. `prep`:   Download public `incoai/Inkling-2-Mini-DFlash2` + tokenizer (`token=False`), and
               stage Stage-0 balanced on-policy rollouts (`4,500` train / `500` dev) or fallback prep.
  2. `cache`:  Run frozen `inkling2-hrnax-speed-v1` to cache `[h_v4, h_v22, h_v40, h_final]` BF16
               taps + top-32 logits, then build & verify on-policy `hot_vocab_65536.json`
               (50% sampled freq + 50% top-8 target mass, `0..256` + Inkling specials pinned,
               target mass coverage `>= 99.6%`).
  3. `train`:  Fine-tune all 81 DFlash2 tensors under 46 `INT8-STE` body projections + exact
               served mid-riser `Q4-STE` 64K draft head + joint BF16 `candidate_selector`
               branch-calibration (`completion_only=True`, `cal_weight=0.0`, `kl_temp=0.9`,
               `init_l2=1e-4`, cosine `lr=1e-5`, `warmup_steps=100`, `ema_decay=0.995`, `2000` steps).
  4. `export`: Export EMA weights to verified 81-tensor BF16 `model.safetensors` +
               `hot_vocab.json` + `SHA256SUMS.txt` (`0.000000` STE-vs-hard-INT8 delta).

Use `--dry-run --json` locally offline to inspect the full command plan without touching Colab.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
from typing import Any, Dict, List, Optional

from .colab_speed_v1 import atomic_write_json
from .train_dflash2 import (
    DFLASH2_TAP_VISITS_0BASED,
    DFLASH2_TARGET_LAYER_IDS,
    QWEN4_DFLASH2_TARGET_LAYER_IDS,
)

DEFAULT_DRAFTER_REPO = "incoai/Inkling-2-Mini-DFlash2"
DEFAULT_TOKENIZER_REPO = "thinkingmachines/Inkling-2-Mini"
DEFAULT_QWEN4_DRAFTER_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
DEFAULT_QWEN4_TOKENIZER_REPO = "Qwen/Qwen4-35B-A3B"


def build_dflash2_colab_runbook(
    stage: str = "all",
    gpu: str = "A100",
    version: str = "v3",
    model_family: str = "inkling2",
    target_pack: Optional[str] = None,
    init_drafter_repo: Optional[str] = None,
    tokenizer_repo: Optional[str] = None,
    ple_path: Optional[str] = None,
    work_dir: Optional[str] = None,
    drive_dir: Optional[str] = None,
    train_jsonl: Optional[str] = None,
    dev_jsonl: Optional[str] = None,
    hot_vocab_size: Optional[int] = None,
    steps: Optional[int] = None,
    save_milestones: Optional[str] = None,
    lr: Optional[float] = None,
    warmup_steps: int = 100,
    ema_decay: float = 0.995,
    init_l2: Optional[float] = None,
    kl_temp: Optional[float] = None,
    branch_cal_weight: Optional[float] = None,
    train_head_mode: Optional[str] = None,
    min_hot_vocab_coverage: float = 0.996,
) -> Dict[str, Any]:
    """Build deterministic Colab Pro A100/G4 execution plan for Inkling2 or Qwen4 DFlash2 QAT."""
    ver = str(version or "v3").lower()
    if ver not in ("v2", "v3"):
        raise ValueError(f"unsupported version={version!r} (expected 'v2' or 'v3')")
    fam = str(model_family or "inkling2").lower()
    if fam not in ("inkling2", "qwen4"):
        raise ValueError(f"unsupported model_family={model_family!r} (expected 'inkling2' or 'qwen4')")
    is_v3 = ver == "v3"
    is_qwen4 = fam == "qwen4"

    eff_target_pack = target_pack or (
        "/content/drive/MyDrive/ferro-qwen4-cook/qwen4-35b-a3b-hrnax-s1-final"
        if is_qwen4
        else "/content/drive/MyDrive/hrnax_speed_v1/inkling2-hrnax-speed-v1"
    )
    eff_init_repo = init_drafter_repo or (DEFAULT_QWEN4_DRAFTER_REPO if is_qwen4 else DEFAULT_DRAFTER_REPO)
    eff_tok_repo = tokenizer_repo or (DEFAULT_QWEN4_TOKENIZER_REPO if is_qwen4 else DEFAULT_TOKENIZER_REPO)
    eff_work_dir = work_dir or ("/content/qwen4_dflash2" if is_qwen4 else "/content/dflash2_v3")
    eff_drive_dir = drive_dir or (
        "/content/drive/MyDrive/qwen4_dflash2_onpolicy" if is_qwen4 else "/content/drive/MyDrive/dflash2_v3"
    )

    eff_hv = int(hot_vocab_size) if hot_vocab_size is not None else (65536 if is_v3 else 32768)
    eff_steps = int(steps) if steps is not None else (1000 if is_qwen4 else (2000 if is_v3 else 800))
    eff_milestones = (
        save_milestones
        if save_milestones is not None
        else ("250,500,750,1000" if is_qwen4 else "")
    )
    eff_lr = float(lr) if lr is not None else (1e-5 if is_v3 else 2e-5)
    eff_l2 = float(init_l2) if init_l2 is not None else (1e-4 if is_v3 else 0.0)
    eff_kl_temp = float(kl_temp) if kl_temp is not None else (1.0 if is_qwen4 else (0.9 if is_v3 else 1.0))
    eff_branch_w = float(branch_cal_weight) if branch_cal_weight is not None else (
        0.0 if is_qwen4 else (0.15 if is_v3 else 0.0)
    )
    eff_head_mode = str(train_head_mode) if train_head_mode is not None else ("hot_q4" if is_v3 else "full")

    wd = eff_work_dir.rstrip("/")
    dd = eff_drive_dir.rstrip("/")
    init_dir = f"{wd}/init_dflash2"
    tok_dir = f"{wd}/tokenizer_src"
    data_dir = f"{wd}/data"
    eff_train_jsonl = train_jsonl or (
        f"{data_dir}/qwen4_train_rollouts_4500.jsonl"
        if is_qwen4
        else (f"{data_dir}/train_rollouts_4500.jsonl" if is_v3 else f"{data_dir}/qad_train_2048.jsonl")
    )
    eff_dev_jsonl = dev_jsonl or (
        f"{data_dir}/qwen4_dev_rollouts_500.jsonl"
        if is_qwen4
        else (f"{data_dir}/dev_rollouts_500.jsonl" if is_v3 else f"{data_dir}/dev_128.jsonl")
    )
    train_cache = f"{wd}/caches/train_taps"
    dev_cache = f"{wd}/caches/dev_taps"
    ckpt_dir = f"{wd}/checkpoints"
    final_dir = f"{dd}/dflash2"
    hot_json = f"{train_cache}/hot_vocab_{eff_hv}.json"

    cache_batch = 8 if gpu.upper() == "G4" else 4
    tap_ids = QWEN4_DFLASH2_TARGET_LAYER_IDS if is_qwen4 else DFLASH2_TARGET_LAYER_IDS
    taps_csv = ",".join(str(x) for x in tap_ids)

    env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }

    tok_allow = (
        "['config.json','tiktoken.model','tokenizer_config.json','encoding_qwen4.py','tokenization_qwen4.py','tokenizer-compat/*']"
        if is_qwen4
        else "['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja']"
    )
    prep_steps: List[Dict[str, Any]] = [
        {
            "name": "download_public_dflash2_and_tokenizer_token_false",
            "cmd": [
                "python3",
                "-c",
                (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download(repo_id={eff_init_repo!r}, local_dir={init_dir!r}, token=False); "
                    f"snapshot_download(repo_id={eff_tok_repo!r}, local_dir={tok_dir!r}, "
                    f"allow_patterns={tok_allow}, "
                    "token=False)"
                ),
            ],
            "note": "Public repo downloads with token=False; never send stored HF token.",
        },
    ]
    if train_jsonl is None and dev_jsonl is None and not is_qwen4:
        prep_steps.extend(
            [
                {
                    "name": "prep_disjoint_train_corpus",
                    "cmd": [
                        "python3", "-m", "tools.hrnax.cli", "prep-qad-data",
                        "--model-dir", tok_dir,
                        "--out", eff_train_jsonl,
                        "--num-seqs", "4500" if is_v3 else "2048",
                        "--seq-len", "1024", "--min-tokens", "512",
                        "--seed", "20261201" if is_v3 else "20261130",
                        "--manifest-out", f"{dd}/reports/train_corpus_manifest.json",
                    ],
                    "note": "Fallback corpus builder when Stage-0 on-policy --train-jsonl/--dev-jsonl are not provided.",
                },
                {
                    "name": "prep_disjoint_dev_corpus",
                    "cmd": [
                        "python3", "-m", "tools.hrnax.cli", "prep-qad-data",
                        "--model-dir", tok_dir,
                        "--out", eff_dev_jsonl,
                        "--num-seqs", "500" if is_v3 else "128",
                        "--seq-len", "512", "--min-tokens", "256",
                        "--exclude-jsonl", eff_train_jsonl,
                        "--seed", "20261202" if is_v3 else "20261201",
                        "--manifest-out", f"{dd}/reports/dev_corpus_manifest.json",
                    ],
                },
            ]
        )

    cache_train_cmd = [
        "python3", "-m", "tools.hrnax.cli", "cache-dflash",
        "--pack", eff_target_pack,
        "--model-family", fam,
        "--tokens", eff_train_jsonl,
        "--out", train_cache,
        "--target-layer-ids", taps_csv,
        "--top-k", "32",
        "--batch-seqs", str(cache_batch),
        "--shard-seqs", "64",
        "--hot-vocab-sizes", str(eff_hv),
        "--hot-vocab-top-m", "8",
        "--min-hot-vocab-coverage", str(min_hot_vocab_coverage),
        "--device", "cuda",
        "--json-out", f"{dd}/reports/cache_train.json",
    ]
    cache_dev_cmd = [
        "python3", "-m", "tools.hrnax.cli", "cache-dflash",
        "--pack", eff_target_pack,
        "--model-family", fam,
        "--tokens", eff_dev_jsonl,
        "--out", dev_cache,
        "--target-layer-ids", taps_csv,
        "--top-k", "32",
        "--batch-seqs", str(cache_batch),
        "--shard-seqs", "64",
        "--hot-vocab-sizes", "",
        "--device", "cuda",
        "--json-out", f"{dd}/reports/cache_dev.json",
    ]
    if ple_path:
        cache_train_cmd.extend(["--ple-path", ple_path])
        cache_dev_cmd.extend(["--ple-path", ple_path])
    cache_steps: List[Dict[str, Any]] = [
        {
            "name": "cache_train_taps_and_top32",
            "cmd": cache_train_cmd,
        },
        {
            "name": "cache_dev_taps_and_top32",
            "cmd": cache_dev_cmd,
        },
    ]
    if is_v3:
        cache_steps.append(
            {
                "name": "verify_on_policy_hot_vocab_65536",
                "cmd": [
                    "python3", "-m", "tools.hrnax.cli", "build-hot-vocab",
                    "--model-family", fam,
                    "--cache-dir", train_cache,
                    "--output", hot_json,
                    "--size", str(eff_hv),
                    "--pin-bytes",
                    "--freq-weight", "0.5",
                    "--mass-weight", "0.5",
                    "--top-m", "8",
                    "--min-coverage", str(min_hot_vocab_coverage),
                    "--report-out", f"{dd}/reports/hot_vocab_{eff_hv}_coverage.json",
                    "--json",
                ],
                "note": f"Enforces >= {min_hot_vocab_coverage*100:.1f}% on-policy target probability mass coverage with 0..256 + {fam} specials pinned.",
            }
        )

    train_cmd = [
        "python3", "-m", "tools.hrnax.cli", "train-dflash",
        "--target-pack", eff_target_pack,
        "--init-drafter", init_dir,
        "--train-cache", train_cache,
        "--dev-cache", dev_cache,
        "--hot-vocab", hot_json,
        "--train-head-mode", eff_head_mode,
        "--out-dir", ckpt_dir,
        "--mirror-dir", f"{dd}/checkpoints",
        "--steps", str(eff_steps),
        "--anchors-per-seq", "16",
        "--grad-accum-seqs", "8",
        "--lr", str(eff_lr),
        "--warmup-steps", str(int(warmup_steps)),
        "--ema-decay", str(float(ema_decay)),
        "--cal-weight", "0.0",
        "--branch-cal-weight", str(eff_branch_w),
        "--kl-temp", str(eff_kl_temp),
        "--init-l2", str(eff_l2),
        "--max-cached-shards", "32",
        "--eval-every-steps", "100",
        "--save-every-steps", "100",
        "--device", "cuda",
        "--json-out", f"{dd}/reports/train_dflash2.json",
    ]
    if eff_milestones:
        train_cmd.extend(["--save-milestones", eff_milestones])
    train_steps: List[Dict[str, Any]] = [
        {
            "name": "train_dflash2_int8_qat",
            "cmd": train_cmd,
        },
    ]

    export_steps: List[Dict[str, Any]] = [
        {
            "name": "export_and_verify_dflash2",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "export-dflash",
                "--checkpoint", f"{ckpt_dir}/best_dflash2_state.pt",
                "--init-drafter", init_dir,
                "--dst", final_dir,
                "--hot-vocab", hot_json,
                "--device", "cuda",
                "--json-out", f"{dd}/reports/export_dflash2.json",
            ],
        },
        {
            "name": "verify_exported_dflash2",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "verify-dflash",
                "--dir", final_dir,
                "--require-hot-vocab",
                "--json",
            ],
        },
    ]

    stage_map = {
        "prep": prep_steps,
        "cache": cache_steps,
        "train": train_steps,
        "export": export_steps,
    }
    if stage == "all":
        selected = prep_steps + cache_steps + train_steps + export_steps
    else:
        selected = stage_map[stage]

    return {
        "task": f"{fam}-dflash2-{ver}-qat" if is_qwen4 else f"dflash2-{ver}-qat",
        "model_family": fam,
        "version": ver,
        "compute_policy": "colab_pro_a100_g4_zero_runpod",
        "gpu": gpu.upper(),
        "stage": stage,
        "target_pack": eff_target_pack,
        "init_drafter_repo": eff_init_repo,
        "ple_path": ple_path,
        "token_false_public_hf": True,
        "train_head_mode": eff_head_mode,
        "hot_vocab_size": eff_hv,
        "min_hot_vocab_coverage": float(min_hot_vocab_coverage),
        "steps": selected,
        "hyperparams": {
            "steps": eff_steps,
            "save_milestones": eff_milestones,
            "lr": eff_lr,
            "warmup_steps": int(warmup_steps),
            "ema_decay": float(ema_decay),
            "init_l2": eff_l2,
            "kl_temp": eff_kl_temp,
            "cal_weight": 0.0,
            "branch_cal_weight": eff_branch_w,
            "completion_only": True,
        },
        "target_layer_ids": list(tap_ids),
        "tap_visits": [x + 1 for x in tap_ids] if is_qwen4 else list(DFLASH2_TAP_VISITS_0BASED),
        "tap_final": None if is_qwen4 else "h_final",
        "env": env,
    }


def _cleanup_between_stages() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab Pro A100/G4 DFlash2 v3 tuning runbook ($0 Runpod)")
    ap.add_argument("--stage", choices=("all", "prep", "cache", "train", "export"), default="all")
    ap.add_argument("--model-family", choices=("inkling2", "qwen4"), default="inkling2")
    ap.add_argument("--version", choices=("v3", "v2"), default="v3")
    ap.add_argument("--gpu", choices=("A100", "G4"), default="A100")
    ap.add_argument("--target-pack", default=None)
    ap.add_argument("--init-drafter-repo", default=None)
    ap.add_argument("--tokenizer-repo", default=None)
    ap.add_argument("--ple-path", default=None, help="Optional standalone ple_ngram_{q8,bf16}.safetensors for Qwen4")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--drive-dir", default=None)
    ap.add_argument("--train-jsonl", default=None, help="Stage-0 on-policy train rollouts JSONL (4,500 seqs)")
    ap.add_argument("--dev-jsonl", default=None, help="Stage-0 on-policy dev rollouts JSONL (500 seqs)")
    ap.add_argument("--hot-vocab-size", type=int, default=None, help="Default: 65536 (v3) / 32768 (v2)")
    ap.add_argument("--steps", type=int, default=None, help="Default: 1000 (qwen4) / 2000 (inkling2 v3) / 800 (v2)")
    ap.add_argument("--save-milestones", default=None, help="Comma-separated milestone steps (e.g. 250,500,750,1000)")
    ap.add_argument("--lr", type=float, default=None, help="Default: 1e-5 (v3) / 2e-5 (v2)")
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--init-l2", type=float, default=None, help="Default: 1e-4 (v3) / 0.0 (v2)")
    ap.add_argument("--kl-temp", type=float, default=None, help="Default: 0.9 (v3) / 1.0 (v2)")
    ap.add_argument("--branch-cal-weight", type=float, default=None, help="Default: 0.15 (v3) / 0.0 (v2)")
    ap.add_argument("--train-head-mode", choices=("auto", "hot_q4", "full"), default=None)
    ap.add_argument("--min-hot-vocab-coverage", type=float, default=0.996)
    ap.add_argument("--status-json", default=None, help="Optional status JSON updated atomically after each step")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without executing commands")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    plan = build_dflash2_colab_runbook(
        stage=args.stage,
        gpu=args.gpu,
        version=args.version,
        model_family=args.model_family,
        target_pack=args.target_pack,
        init_drafter_repo=args.init_drafter_repo,
        tokenizer_repo=args.tokenizer_repo,
        ple_path=args.ple_path,
        work_dir=args.work_dir,
        drive_dir=args.drive_dir,
        train_jsonl=args.train_jsonl,
        dev_jsonl=args.dev_jsonl,
        hot_vocab_size=args.hot_vocab_size,
        steps=args.steps,
        save_milestones=args.save_milestones,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        init_l2=args.init_l2,
        kl_temp=args.kl_temp,
        branch_cal_weight=args.branch_cal_weight,
        train_head_mode=args.train_head_mode,
        min_hot_vocab_coverage=args.min_hot_vocab_coverage,
    )
    if args.dry_run:
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(f"[dry-run] DFlash2 {plan['version']} Colab Pro runbook ({plan['gpu']}, stage={plan['stage']}):")
            for i, st in enumerate(plan["steps"], 1):
                print(f"  {i}. {st['name']}: {' '.join(st['cmd'])}")
        return 0

    proc_env = os.environ.copy()
    proc_env.update(plan["env"])
    completed: List[str] = []
    for st in plan["steps"]:
        print(f"[colab-dflash2] running {st['name']}...", flush=True)
        subprocess.run(st["cmd"], env=proc_env, check=True)
        completed.append(st["name"])
        if args.status_json:
            atomic_write_json(args.status_json, {"task": plan["task"], "completed": completed, "last": st["name"]})
        _cleanup_between_stages()
    if args.json:
        print(json.dumps({"ok": True, "completed": completed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
