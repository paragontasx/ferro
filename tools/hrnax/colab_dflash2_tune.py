"""Turnkey Colab Pro G4 (96 GB Blackwell) / A100 (80 GB) runbook for DFlash2 INT8-QAT tuning.

Owner-run only (never launched automatically by coding sessions):
  1. `prep`:   Build disjoint 6-domain `qad_train_2048.jsonl` + `dev_128.jsonl` (`token=False`).
  2. `cache`:  Run frozen `inkling2-hrnax-speed-v1-qad` to cache `[h_v4, h_v22, h_v40, h_final]` BF16
               taps + top-32 logits + refreshed `32K`/`64K` `hot_vocab.json` candidates.
  3. `train`:  Fine-tune all 81 DFlash2 tensors under per-row symmetric INT8 STE (`ste_i8`) with
               periodic `dev_128` eval under served `hard_i8` body + hard Q4 `hot_vocab.json`.
  4. `export`: Export EMA weights to verified 81-tensor BF16 `model.safetensors` + `hot_vocab.json`
               + `SHA256SUMS.txt` (`0.000000` STE-vs-hard-INT8 delta).

Use `--dry-run --json` locally offline to inspect the full command plan without touching Colab.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
from typing import Any, Dict, List

from .colab_speed_v1 import atomic_write_json
from .train_dflash2 import DFLASH2_TAP_VISITS_0BASED, DFLASH2_TARGET_LAYER_IDS

DEFAULT_DRAFTER_REPO = "incoai/Inkling-2-Mini-DFlash2"
DEFAULT_TOKENIZER_REPO = "thinkingmachines/Inkling-2-Mini"


def build_dflash2_colab_runbook(
    stage: str = "all",
    gpu: str = "G4",
    target_pack: str = "/content/drive/MyDrive/hrnax_speed_v1/inkling2-hrnax-speed-v1-qad",
    init_drafter_repo: str = DEFAULT_DRAFTER_REPO,
    tokenizer_repo: str = DEFAULT_TOKENIZER_REPO,
    work_dir: str = "/content/dflash2_tune",
    drive_dir: str = "/content/drive/MyDrive/dflash2_tune",
    hot_vocab_size: int = 32768,
    steps: int = 800,
    lr: float = 2e-5,
) -> Dict[str, Any]:
    """Build deterministic Colab Pro G4/A100 execution plan for DFlash2 INT8-QAT."""
    wd = work_dir.rstrip("/")
    dd = drive_dir.rstrip("/")
    init_dir = f"{wd}/init_dflash2"
    tok_dir = f"{wd}/tokenizer_src"
    data_dir = f"{wd}/data"
    train_jsonl = f"{data_dir}/qad_train_2048.jsonl"
    dev_jsonl = f"{data_dir}/dev_128.jsonl"
    train_cache = f"{wd}/caches/train_taps"
    dev_cache = f"{wd}/caches/dev_taps"
    ckpt_dir = f"{wd}/checkpoints"
    final_dir = f"{dd}/dflash2"
    hot_json = f"{train_cache}/hot_vocab_{int(hot_vocab_size)}.json"

    cache_batch = 8 if gpu.upper() == "G4" else 4
    taps_csv = ",".join(str(x) for x in DFLASH2_TARGET_LAYER_IDS)

    env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }

    prep_steps: List[Dict[str, Any]] = [
        {
            "name": "download_public_dflash2_and_tokenizer_token_false",
            "cmd": [
                "python3",
                "-c",
                (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download(repo_id={init_drafter_repo!r}, local_dir={init_dir!r}, token=False); "
                    f"snapshot_download(repo_id={tokenizer_repo!r}, local_dir={tok_dir!r}, "
                    "allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja'], "
                    "token=False)"
                ),
            ],
            "note": "Public repo downloads with token=False; never send stored HF token.",
        },
        {
            "name": "prep_disjoint_train_corpus",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "prep-qad-data",
                "--model-dir", tok_dir,
                "--out", train_jsonl,
                "--num-seqs", "2048", "--seq-len", "1024", "--min-tokens", "512",
                "--seed", "20261130",
                "--manifest-out", f"{dd}/reports/train_corpus_manifest.json",
            ],
        },
        {
            "name": "prep_disjoint_dev_corpus",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "prep-qad-data",
                "--model-dir", tok_dir,
                "--out", dev_jsonl,
                "--num-seqs", "128", "--seq-len", "512", "--min-tokens", "256",
                "--exclude-jsonl", train_jsonl,
                "--seed", "20261201",
                "--manifest-out", f"{dd}/reports/dev_corpus_manifest.json",
            ],
        },
    ]

    cache_steps: List[Dict[str, Any]] = [
        {
            "name": "cache_train_taps_and_top32",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "cache-dflash",
                "--pack", target_pack,
                "--tokens", train_jsonl,
                "--out", train_cache,
                "--target-layer-ids", taps_csv,
                "--top-k", "32",
                "--batch-seqs", str(cache_batch),
                "--shard-seqs", "64",
                "--device", "cuda",
                "--json-out", f"{dd}/reports/cache_train.json",
            ],
        },
        {
            "name": "cache_dev_taps_and_top32",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "cache-dflash",
                "--pack", target_pack,
                "--tokens", dev_jsonl,
                "--out", dev_cache,
                "--target-layer-ids", taps_csv,
                "--top-k", "32",
                "--batch-seqs", str(cache_batch),
                "--shard-seqs", "64",
                "--device", "cuda",
                "--json-out", f"{dd}/reports/cache_dev.json",
            ],
        },
    ]

    train_steps: List[Dict[str, Any]] = [
        {
            "name": "train_dflash2_int8_qat",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "train-dflash",
                "--target-pack", target_pack,
                "--init-drafter", init_dir,
                "--train-cache", train_cache,
                "--dev-cache", dev_cache,
                "--hot-vocab", hot_json,
                "--out-dir", ckpt_dir,
                "--mirror-dir", f"{dd}/checkpoints",
                "--steps", str(int(steps)),
                "--anchors-per-seq", "16",
                "--grad-accum-seqs", "8",
                "--lr", str(lr),
                "--eval-every-steps", "100",
                "--save-every-steps", "100",
                "--device", "cuda",
                "--json-out", f"{dd}/reports/train_dflash2.json",
            ],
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
        "task": "dflash2-int8-qat",
        "gpu": gpu.upper(),
        "stage": stage,
        "target_pack": target_pack,
        "init_drafter_repo": init_drafter_repo,
        "token_false_public_hf": True,
        "target_layer_ids": list(DFLASH2_TARGET_LAYER_IDS),
        "tap_visits": list(DFLASH2_TAP_VISITS_0BASED),
        "tap_final": "h_final",
        "env": env,
        "steps": selected,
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
    ap = argparse.ArgumentParser(description="Colab Pro G4/A100 DFlash2 INT8-QAT tuning runbook")
    ap.add_argument("--stage", choices=("all", "prep", "cache", "train", "export"), default="all")
    ap.add_argument("--gpu", choices=("G4", "A100"), default="G4")
    ap.add_argument("--target-pack", default="/content/drive/MyDrive/hrnax_speed_v1/inkling2-hrnax-speed-v1-qad")
    ap.add_argument("--init-drafter-repo", default=DEFAULT_DRAFTER_REPO)
    ap.add_argument("--tokenizer-repo", default=DEFAULT_TOKENIZER_REPO)
    ap.add_argument("--work-dir", default="/content/dflash2_tune")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/dflash2_tune")
    ap.add_argument("--hot-vocab-size", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--status-json", default=None, help="Optional status JSON updated atomically after each step")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without executing commands")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    plan = build_dflash2_colab_runbook(
        stage=args.stage,
        gpu=args.gpu,
        target_pack=args.target_pack,
        init_drafter_repo=args.init_drafter_repo,
        tokenizer_repo=args.tokenizer_repo,
        work_dir=args.work_dir,
        drive_dir=args.drive_dir,
        hot_vocab_size=args.hot_vocab_size,
        steps=args.steps,
        lr=args.lr,
    )
    if args.dry_run:
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(f"[dry-run] DFlash2 Colab runbook ({plan['gpu']}, stage={plan['stage']}):")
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
            atomic_write_json(args.status_json, {"task": "dflash2-int8-qat", "completed": completed, "last": st["name"]})
        _cleanup_between_stages()
    if args.json:
        print(json.dumps({"ok": True, "completed": completed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
