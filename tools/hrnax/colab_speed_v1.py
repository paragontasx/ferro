"""Turnkey Colab Pro G4 (96 GB Blackwell) / A100 (80 GB) runbook for cooking Inkling 2 Mini Speed v1 (`hrnax-v4`).

Owner-run only (never launched automatically by coding sessions):
  1. Run 1 (`--stage run1`): public HF download (`token=False`), sequential PTQ (`--preset speed-v1`,
     GHA=12, CD=2, loop-refit), P0/P1/P2 ablation screening on `test_256`, offline top-64 teacher logit
     caching (`cache-teacher`), and DFlash2 hidden-tap caching (`4, 22, 40, 47`).
  2. Run 2 (`--stage run2`): Masked-Sparse QAD (`grad_accum=64`, `min_expert_tokens=32`, frozen router/`su`,
     `0.5x` DFlash2 tap MSE, `3x` boundary KL), followed by Step 3A continuous polish (`lora_rank=0`,
     `0` bit-flips), bit-exact `export-qad --step3a-polish`, and full-vocab verification (`SHA256SUMS.txt`).

Use `--dry-run --json` locally offline to inspect the complete command plan without touching Colab or HF.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict, List

DEFAULT_REPO_ID = "thinkingmachines/Inkling-2-Mini"
DEFAULT_DFLASH_TAPS = (4, 22, 40, 47)


def atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    """Atomically flush a JSON checkpoint/report via same-dir temp file + `os.replace`."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def build_speed_v1_runbook(
    stage: str = "all",
    gpu: str = "G4",
    repo_id: str = DEFAULT_REPO_ID,
    work_dir: str = "/content/hrnax_speed_v1",
    drive_dir: str = "/content/drive/MyDrive/hrnax_speed_v1",
    calib_tokens: str = "/content/data/calib_512.jsonl",
    qad_tokens: str = "/content/data/qad_train_2048.jsonl",
    eval_tokens: str = "/content/data/test_256.jsonl",
    dev_tokens: str = "/content/data/dev_128.jsonl",
) -> Dict[str, Any]:
    """Build deterministic Colab Pro G4/A100 execution plan for Speed v1 (`hrnax-v4`)."""
    wd = work_dir.rstrip("/")
    dd = drive_dir.rstrip("/")
    src_dir = f"{wd}/native_src"
    p0_dir = f"{wd}/packs/p0_all_t4"
    p1_dir = f"{wd}/packs/p1_zipf_head"
    p2_dir = f"{wd}/packs/p2_speed_v1_base"
    qad_ckpt_dir = f"{wd}/qad_sparse"
    step3a_ckpt_dir = f"{wd}/qad_step3a"
    final_pack_dir = f"{dd}/inkling2-hrnax-speed-v1"
    eval_npz = f"{dd}/caches/test_256_teacher_top64.npz"
    dev_npz = f"{dd}/caches/dev_128_teacher_top64.npz"
    teacher_cache = f"{wd}/caches/qad_teacher_top64"
    hidden_cache = f"{wd}/caches/qad_teacher_hidden"
    taps_csv = ",".join(str(t) for t in DEFAULT_DFLASH_TAPS)

    micro_batch = 8 if gpu.upper() == "G4" else 4
    eval_batch = 16 if gpu.upper() == "G4" else 8

    env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }

    run1_steps: List[Dict[str, Any]] = [
        {
            "name": "preflight_budget",
            "cmd": ["python3", "-m", "tools.hrnax.cli", "inspect-budget", "--preset", "speed-v1", "--json"],
        },
        {
            "name": "download_public_model_token_false",
            "cmd": [
                "python3",
                "-c",
                (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download(repo_id={repo_id!r}, local_dir={src_dir!r}, token=False)"
                ),
            ],
            "note": "Public repo download with token=False; never send stored HF token.",
        },
        {
            "name": "ptq_p2_speed_v1",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "quantize",
                "--src", src_dir, "--dst", p2_dir,
                "--preset", "speed-v1",
                "--calib-tokens", calib_tokens, "--calib-seqs", "512", "--seq-len", "512",
                "--gha-iters", "12", "--cd-iters", "2", "--sequential", "--loop-refit",
                "--json-out", f"{dd}/reports/p2_quantize.json",
            ],
        },
        {
            "name": "eval_p2_and_cache_test256",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "eval-kl",
                "--src", src_dir, "--pack", p2_dir,
                "--eval-tokens", eval_tokens, "--eval-seqs", "256", "--seq-len", "512",
                "--save-teacher-top64", eval_npz,
                "--json-out", f"{dd}/reports/p2_eval_test256.json",
            ],
            "gate": "Verify P0 (T8 head/attn), P1 (+Zipf head <= +0.0005 KL), P2 (+L18-23 T4 <= +0.0015 KL); keep P2 unless delta_KL > +0.0015 (else use P1).",
            "optional_ablation_packs": {"P0": p0_dir, "P1": p1_dir},
        },
        {
            "name": "cache_dev_top64",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "eval-kl",
                "--src", src_dir, "--pack", p2_dir,
                "--eval-tokens", dev_tokens, "--eval-seqs", "128", "--seq-len", "512",
                "--save-teacher-top64", dev_npz,
                "--json-out", f"{dd}/reports/p2_eval_dev128.json",
            ],
        },
        {
            "name": "cache_teacher_logits",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "cache-teacher",
                "--src", src_dir, "--tokens", qad_tokens, "--out", teacher_cache,
                "--batch-seqs", str(micro_batch),
            ],
        },
        {
            "name": "cache_teacher_hidden_dflash_taps",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "cache-teacher-hidden",
                "--src", src_dir, "--tokens", qad_tokens, "--out", hidden_cache,
                "--tap-visits", taps_csv, "--batch-seqs", str(micro_batch),
            ],
        },
    ]

    run2_steps: List[Dict[str, Any]] = [
        {
            "name": "masked_sparse_qad",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "train-qad",
                "--base-pack", p2_dir,
                "--teacher-cache", teacher_cache,
                "--hidden-cache", hidden_cache,
                "--eval-teacher-cache", dev_npz,
                "--out-dir", qad_ckpt_dir,
                "--mirror-dir", f"{dd}/qad_sparse",
                "--hidden-loss-weight", "0.5",
                "--dflash-tap-weight", "0.5",
                "--dflash-taps", taps_csv,
                "--boundary-weight", "3.0",
                "--grad-accum-seqs", "64",
                "--micro-batch-seqs", str(micro_batch),
                "--eval-batch-seqs", str(eval_batch),
                "--min-expert-tokens", "32",
                "--lora-rank-t8", "16",
                "--lora-rank-t4", "8",
                "--eval-every-steps", "16",
                "--auto-resume",
                "--json-out", f"{dd}/reports/masked_sparse_qad.json",
            ],
        },
        {
            "name": "step3a_continuous_polish",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "train-qad",
                "--base-pack", p2_dir,
                "--teacher-cache", teacher_cache,
                "--hidden-cache", hidden_cache,
                "--eval-teacher-cache", dev_npz,
                "--init-from", f"{qad_ckpt_dir}/best_trainable_state.pt",
                "--out-dir", step3a_ckpt_dir,
                "--mirror-dir", f"{dd}/qad_step3a",
                "--step3a-mode",
                "--lr-scale", "2e-5",
                "--lr-norm", "3e-6",
                "--hidden-loss-weight", "0.5",
                "--dflash-tap-weight", "0.5",
                "--dflash-taps", taps_csv,
                "--boundary-weight", "3.0",
                "--grad-accum-seqs", "32",
                "--micro-batch-seqs", str(micro_batch),
                "--eval-batch-seqs", str(eval_batch),
                "--eval-every-steps", "8",
                "--auto-resume",
                "--json-out", f"{dd}/reports/step3a_polish.json",
            ],
        },
        {
            "name": "export_and_verify_speed_v1",
            "cmd": [
                "python3", "-m", "tools.hrnax.cli", "export-qad",
                "--base-pack", p2_dir,
                "--checkpoint", f"{step3a_ckpt_dir}/best_trainable_state.pt",
                "--dst", final_pack_dir,
                "--device", "cuda",
                "--sealed-eval-npz", eval_npz,
                "--step3a-polish",
                "--json-out", f"{dd}/reports/speed_v1_export.json",
            ],
        },
        {
            "name": "verify_pack_manifest",
            "cmd": ["python3", "-m", "tools.hrnax.cli", "verify-pack", "--pack", final_pack_dir, "--json"],
        },
    ]

    selected: List[Dict[str, Any]] = []
    if stage in ("all", "run1"):
        selected.extend(run1_steps)
    if stage in ("all", "run2"):
        selected.extend(run2_steps)

    return {
        "preset": "speed-v1",
        "format_version": 4,
        "gpu": gpu.upper(),
        "stage": stage,
        "repo_id": repo_id,
        "token_false_public_hf": True,
        "tap_visits": list(DEFAULT_DFLASH_TAPS),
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
    ap = argparse.ArgumentParser(description="Colab Pro G4/A100 Speed v1 (hrnax-v4) cook runbook")
    ap.add_argument("--stage", choices=("all", "run1", "run2"), default="all")
    ap.add_argument("--gpu", choices=("G4", "A100"), default="G4")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--work-dir", default="/content/hrnax_speed_v1")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/hrnax_speed_v1")
    ap.add_argument("--calib-tokens", default="/content/data/calib_512.jsonl")
    ap.add_argument("--qad-tokens", default="/content/data/qad_train_2048.jsonl")
    ap.add_argument("--eval-tokens", default="/content/data/test_256.jsonl")
    ap.add_argument("--dev-tokens", default="/content/data/dev_128.jsonl")
    ap.add_argument("--status-json", default=None, help="Optional status JSON updated atomically after each step")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without executing commands")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    plan = build_speed_v1_runbook(
        stage=args.stage,
        gpu=args.gpu,
        repo_id=args.repo_id,
        work_dir=args.work_dir,
        drive_dir=args.drive_dir,
        calib_tokens=args.calib_tokens,
        qad_tokens=args.qad_tokens,
        eval_tokens=args.eval_tokens,
        dev_tokens=args.dev_tokens,
    )
    if args.dry_run:
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(f"[dry-run] Speed v1 Colab runbook ({plan['gpu']}, stage={plan['stage']}):")
            for i, st in enumerate(plan["steps"], 1):
                print(f"  {i}. {st['name']}: {' '.join(st['cmd'])}")
        return 0

    proc_env = os.environ.copy()
    proc_env.update(plan["env"])
    completed: List[str] = []
    for st in plan["steps"]:
        print(f"[colab-speed-v1] running {st['name']}...", flush=True)
        subprocess.run(st["cmd"], env=proc_env, check=True)
        completed.append(st["name"])
        if args.status_json:
            atomic_write_json(args.status_json, {"preset": "speed-v1", "completed": completed, "last": st["name"]})
        _cleanup_between_stages()
    if args.json:
        print(json.dumps({"ok": True, "completed": completed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
