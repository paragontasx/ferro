"""Turnkey 100% Colab Pro Runbook (`SP2-O4`) for Inkling 2 Mini `Speed v1.5` (Track A) +
`Speed v2` Mixed-Tier Gate (Track B) with Persistent Infinite GPU Retry.

Owner-run only (NEVER launched automatically by coding sessions):
  - **Persistent GPU acquisition (`SP2-O4`):** cycles `G4 -> A100 --high-mem -> H100`
    every `5-10 min` (`300-600s`) with jitter and **NO give-up timeout** (`max_retries=None`,
    `timeout_sec=None`) until a Colab Pro GPU runtime is secured and `colab ssh` answers.
  - **Auto-adapted batch sizing:** `G4` (96 GB Blackwell) -> `mb=8, eval_b=16`;
    `A100` / `H100` (80 GB) -> `mb=4, eval_b=8`.
  - **Strict Colab hygiene (`colab-cloud-ops.md`):**
      * `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
      * `PYTHONUNBUFFERED=1`
      * `token=False` on public Hugging Face `snapshot_download("thinkingmachines/Inkling-2-Mini", ...)`
      * Single active `colab ssh` slot (never concurrent SSH, never self-matching `pkill -f`)
      * Atomic Google Drive JSON & layer checkpoints under `/content/drive/MyDrive/ferro-inkling2-speed-v2/`
      * `gc.collect(); torch.cuda.empty_cache()` between stages
      * Explicit `colab stop -s <session>` + `colab usage` (`Active assignments: 0`) final step

Use `--dry-run --json` locally offline to inspect and verify the full plan with zero network/Colab calls.

Standalone CLI: `python3 -m tools.hrnax.colab_speed_v2 --dry-run --json`
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .colab_speed_v1 import DEFAULT_DFLASH_TAPS, DEFAULT_REPO_ID, atomic_write_json

DEFAULT_SESSION_NAME = "ferro-speed-v2"
DEFAULT_WORK_DIR = "/content/ferro-inkling2-speed-v2"
DEFAULT_DRIVE_DIR = "/content/drive/MyDrive/ferro-inkling2-speed-v2"
DEFAULT_RETRY_MIN_SEC = 300
DEFAULT_RETRY_MAX_SEC = 600

# Priority ladder locked by owner decision SP2-O4 (100% Colab Pro, $0 Runpod).
GPU_PRIORITY_LADDER: Tuple[Dict[str, Any], ...] = (
    {
        "gpu": "G4",
        "label": "G4",
        "cli_args": ["--gpu", "G4"],
        "vram_gb": 96,
        "cu_per_hr": 11.20,
        "micro_batch": 8,
        "eval_batch": 16,
    },
    {
        "gpu": "A100",
        "label": "A100 --high-mem",
        "cli_args": ["--gpu", "A100", "--high-mem"],
        "vram_gb": 80,
        "cu_per_hr": 10.99,
        "micro_batch": 4,
        "eval_batch": 8,
    },
    {
        "gpu": "H100",
        "label": "H100",
        "cli_args": ["--gpu", "H100"],
        "vram_gb": 80,
        "cu_per_hr": 14.00,
        "micro_batch": 4,
        "eval_batch": 8,
    },
)


def gpu_batch_profile(gpu: str) -> Dict[str, Any]:
    """Return batch profile (`micro_batch`, `eval_batch`, `vram_gb`) for `G4` vs `A100`/`H100`."""
    g_up = str(gpu).strip().upper()
    if g_up == "AUTO":
        g_up = "G4"
    for entry in GPU_PRIORITY_LADDER:
        if entry["gpu"] == g_up:
            return dict(entry)
    raise ValueError(f"unsupported Colab Pro GPU {gpu!r} (expected G4, A100, H100, or auto)")


def compute_retry_sleep_sec(
    retry_min_sec: int = DEFAULT_RETRY_MIN_SEC,
    retry_max_sec: int = DEFAULT_RETRY_MAX_SEC,
    rng: Optional[random.Random] = None,
) -> float:
    """Compute jittered retry delay strictly within `[retry_min_sec, retry_max_sec]` (`300..600s`)."""
    lo = int(retry_min_sec)
    hi = int(retry_max_sec)
    if lo < 0 or hi < lo:
        raise ValueError(f"invalid retry range [{lo}, {hi}]")
    r = rng if rng is not None else random.Random()
    return float(r.uniform(float(lo), float(hi)))


def build_colab_new_cmd(session_name: str, gpu_spec: Dict[str, Any]) -> List[str]:
    """Build exact `colab new` CLI invocation for a GPU ladder entry."""
    return ["colab", "new", "-s", str(session_name), *[str(x) for x in gpu_spec["cli_args"]]]


def build_colab_ssh_probe_cmd(session_name: str) -> List[str]:
    """Single-slot SSH probe verifying GPU runtime responsiveness."""
    return [
        "colab",
        "ssh",
        "-s",
        str(session_name),
        "--",
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
    ]


def build_colab_stop_cmds(session_name: str) -> List[List[str]]:
    """Explicit Colab Pro shutdown + `Active assignments: 0` verification commands."""
    return [
        ["colab", "stop", "-s", str(session_name)],
        ["colab", "usage"],
    ]


def acquire_colab_gpu(
    session_name: str = DEFAULT_SESSION_NAME,
    *,
    gpu_ladder: Sequence[Dict[str, Any]] = GPU_PRIORITY_LADDER,
    retry_min_sec: int = DEFAULT_RETRY_MIN_SEC,
    retry_max_sec: int = DEFAULT_RETRY_MAX_SEC,
    max_retries: Optional[int] = None,
    status_json: Optional[str] = None,
    run_cmd: Optional[Callable[[List[str]], Tuple[int, str, str]]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Persistently acquire a Colab Pro GPU cycling `G4 -> A100 --high-mem -> H100` with 5-10 min jitter.

    By default (`max_retries=None`), **NEVER gives up** (`SP2-O4`: zero timeout; retries indefinitely
    until `colab new` allocates AND single-slot `colab ssh` responds cleanly).
    """
    if not gpu_ladder:
        raise ValueError("gpu_ladder must be non-empty")

    def _default_run(cmd: List[str]) -> Tuple[int, str, str]:
        p = subprocess.run(cmd, capture_output=True, text=True)
        return int(p.returncode), p.stdout or "", p.stderr or ""

    runner = run_cmd if run_cmd is not None else _default_run
    r_gen = rng if rng is not None else random.Random()
    attempts: List[Dict[str, Any]] = []
    idx = 0

    while True:
        spec = gpu_ladder[idx % len(gpu_ladder)]
        attempt_num = idx + 1
        new_cmd = build_colab_new_cmd(session_name, spec)
        rc, out, err = runner(new_cmd)
        ssh_ok = False
        gpu_info = ""

        if rc == 0:
            probe_rc, probe_out, probe_err = runner(build_colab_ssh_probe_cmd(session_name))
            if probe_rc == 0:
                ssh_ok = True
                gpu_info = probe_out.strip()
            else:
                err = (err + "\n" + probe_err).strip()
                # Cleanly release half-allocated runtime before next attempt.
                runner(["colab", "stop", "-s", str(session_name)])

        rec = {
            "attempt": attempt_num,
            "gpu": spec["gpu"],
            "label": spec["label"],
            "cmd": new_cmd,
            "returncode": rc,
            "ssh_ok": ssh_ok,
            "gpu_info": gpu_info,
        }
        attempts.append(rec)

        if status_json:
            atomic_write_json(
                status_json,
                {
                    "session_name": session_name,
                    "acquired": ssh_ok,
                    "selected_gpu": spec["gpu"] if ssh_ok else None,
                    "attempts": attempts,
                },
            )

        if ssh_ok:
            profile = gpu_batch_profile(spec["gpu"])
            return {
                "acquired": True,
                "session_name": session_name,
                "gpu": spec["gpu"],
                "label": spec["label"],
                "gpu_info": gpu_info,
                "batch_profile": profile,
                "attempts": attempts,
                "max_retries": max_retries,
            }

        if max_retries is not None and attempt_num >= int(max_retries):
            raise RuntimeError(f"Failed to acquire Colab GPU after {attempt_num} attempts")

        delay = compute_retry_sleep_sec(retry_min_sec=retry_min_sec, retry_max_sec=retry_max_sec, rng=r_gen)
        rec["sleep_sec"] = round(delay, 2)
        print(
            f"[colab-acquire] attempt {attempt_num} ({spec['label']}) unavailable (rc={rc}); "
            f"retrying next GPU in {delay:.1f}s...",
            flush=True,
        )
        sleep_fn(delay)
        idx += 1


# ---------------------------------------------------------------------------
# Deterministic Colab Pro Speed v2 Runbook Plan Builder
# ---------------------------------------------------------------------------


def build_speed_v2_runbook(
    stage: str = "all",
    gpu: str = "auto",
    session_name: str = DEFAULT_SESSION_NAME,
    repo_id: str = DEFAULT_REPO_ID,
    work_dir: str = DEFAULT_WORK_DIR,
    drive_dir: str = DEFAULT_DRIVE_DIR,
    calib_tokens: str = "/content/data/calib_512.jsonl",
    step3a_tokens: str = "/content/data/qad_train_2048.jsonl",
    sealed_tokens: str = "/content/data/sealed_256.jsonl",
    retry_min_sec: int = DEFAULT_RETRY_MIN_SEC,
    retry_max_sec: int = DEFAULT_RETRY_MAX_SEC,
) -> Dict[str, Any]:
    """Build deterministic 100% Colab Pro plan for `Speed v1.5` (Track A) + `Speed v2` Gate (Track B)."""
    valid_stages = ("all", "run1", "track-a", "track-b", "acquire-only")
    if stage not in valid_stages:
        raise ValueError(f"invalid stage {stage!r}; expected one of {valid_stages}")

    wd = work_dir.rstrip("/")
    dd = drive_dir.rstrip("/")
    src_dir = f"{wd}/native_src"
    ptq_ckpt_dir = f"{dd}/ckpts/v3_ptq"
    b0_ptq_dir = f"{wd}/packs/speed_v1_5_ptq"
    b0_i8_ptq_dir = f"{wd}/packs/speed_v1_5_ptq_i8"
    step3a_out_dir = f"{wd}/step3a_act_f16"
    b0_final_dir = f"{dd}/inkling2-hrnax-speed-v1-5"
    sealed_npz = f"{dd}/caches/sealed_256_teacher_top64.npz"
    sealed_hidden_npz = f"{dd}/caches/sealed_256_teacher_hidden.npz"
    train_teacher_cache = f"{wd}/caches/step3a_teacher_top64"
    train_hidden_cache = f"{wd}/caches/step3a_teacher_hidden"
    track_b_dir = f"{dd}/track_b_gate"
    verdict_json = f"{dd}/reports/track_b_verdict.json"
    taps_csv = ",".join(str(t) for t in DEFAULT_DFLASH_TAPS)

    prof = gpu_batch_profile(gpu)
    mb = int(prof["micro_batch"])
    ev_b = int(prof["eval_batch"])

    env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }

    acquire_policy = {
        "cloud_venue": "colab_pro",
        "runpod_budget_usd": 0,
        "gpu_order": [e["label"] for e in GPU_PRIORITY_LADDER],
        "gpu_ladder": [dict(e) for e in GPU_PRIORITY_LADDER],
        "retry_min_sec": int(retry_min_sec),
        "retry_max_sec": int(retry_max_sec),
        "jitter": True,
        "max_retries": None,
        "timeout_sec": None,
        "single_ssh_slot": True,
        "max_concurrent_ssh": 1,
    }

    gpu_profiles = {e["gpu"]: {"vram_gb": e["vram_gb"], "micro_batch": e["micro_batch"], "eval_batch": e["eval_batch"]} for e in GPU_PRIORITY_LADDER}

    acquire_step: Dict[str, Any] = {
        "name": "acquire_colab_gpu_persistent",
        "stage": "acquire",
        "cmd": [
            "python3", "-m", "tools.hrnax.colab_speed_v2",
            "--stage", "acquire-only",
            "--session-name", session_name,
            "--drive-dir", dd,
        ],
        "policy": acquire_policy,
        "note": "Persistent infinite retry cycling G4 -> A100 --high-mem -> H100 every 5-10 min with jitter.",
    }

    download_step: Dict[str, Any] = {
        "name": "download_public_model_token_false",
        "stage": "track-a",
        "cmd": [
            "python3",
            "-u",
            "-c",
            (
                "from huggingface_hub import snapshot_download; "
                f"snapshot_download(repo_id={repo_id!r}, local_dir={src_dir!r}, token=False)"
            ),
        ],
        "note": "Public HF download with token=False; never send stored HF token.",
    }

    track_a_steps: List[Dict[str, Any]] = [
        download_step,
        {
            "name": "ptq_v3_with_4layer_eq_ab_and_loop_refit",
            "stage": "track-a",
            "cmd": [
                "python3", "-u", "-m", "tools.hrnax.inkling2_v3_ptq",
                "--src", src_dir,
                "--dst", b0_ptq_dir,
                "--calib-tokens", calib_tokens,
                "--calib-seqs", "512",
                "--seq-len", "512",
                "--ckpt-dir", ptq_ckpt_dir,
                "--eq-mode", "auto",
                "--run-eq-ab",
                "--ab-layers", "0,6,12,23",
                "--gha-iters", "12",
                "--cd-iters-t4", "2",
                "--cd-iters-t8", "1",
                "--batch-seqs", str(ev_b),
                "--json-out", f"{dd}/reports/v3_ptq_summary.json",
            ],
            "note": "Runs 5-min 4-layer heq A/B on L0,L6,L12,L23 (alpha=0.25 vs 0.50), then 3-stage v3 PTQ + loop_refit with atomic layer_{l:02d}.pt Drive checkpoints.",
        },
        {
            "name": "cache_sealed256_teacher_and_eval_b0_ptq",
            "stage": "track-a",
            "cmd": [
                "python3", "-u", "-m", "tools.hrnax.cli", "eval-kl",
                "--src", src_dir,
                "--pack", b0_ptq_dir,
                "--eval-tokens", sealed_tokens,
                "--eval-seqs", "256",
                "--seq-len", "512",
                "--save-teacher-top64", sealed_npz,
                "--json-out", f"{dd}/reports/b0_ptq_sealed256.json",
            ],
        },
        {
            "name": "cache_step3a_teacher_logits",
            "stage": "track-a",
            "cmd": [
                "python3", "-u", "-m", "tools.hrnax.cli", "cache-teacher",
                "--src", src_dir,
                "--tokens", step3a_tokens,
                "--out", train_teacher_cache,
                "--batch-seqs", str(mb),
            ],
        },
        {
            "name": "cache_step3a_dflash2_hidden_taps",
            "stage": "track-a",
            "cmd": [
                "python3", "-u", "-m", "tools.hrnax.cli", "cache-teacher-hidden",
                "--src", src_dir,
                "--tokens", step3a_tokens,
                "--out", train_hidden_cache,
                "--tap-visits", taps_csv,
                "--batch-seqs", str(mb),
            ],
        },
        {
            "name": "cache_sealed256_dflash2_hidden_taps",
            "stage": "track-a",
            "cmd": [
                "python3", "-u", "-m", "tools.hrnax.cli", "cache-teacher-hidden",
                "--src", src_dir,
                "--tokens", sealed_tokens,
                "--out", sealed_hidden_npz,
                "--tap-visits", taps_csv,
                "--batch-seqs", str(mb),
            ],
        },
        {
            "name": "step3a_act_f16_continuous_polish_and_bakein_gate",
            "stage": "track-a",
            "cmd": [
                "python3", "-u", "-m", "tools.hrnax.inkling2_v3_step3a",
                "--base-pack", b0_ptq_dir,
                "--teacher-cache", train_teacher_cache,
                "--hidden-cache", train_hidden_cache,
                "--eval-teacher-cache", sealed_npz,
                "--eval-hidden-cache", sealed_hidden_npz,
                "--out-dir", step3a_out_dir,
                "--export-pack", b0_final_dir,
                "--mirror-dir", f"{dd}/ckpts/step3a",
                "--act-f16",
                "--steps", "40",
                "--lr-scale", "2e-5",
                "--lr-norm", "3e-6",
                "--l2-anchor", "1e-3",
                "--grad-accum-seqs", "32",
                "--micro-batch-seqs", str(mb),
                "--eval-batch-seqs", str(ev_b),
                "--grad-clip", "0.5",
                "--warmup-frac", "0.12",
                "--boundary-weight", "3.0",
                "--dflash-tap-weight", "0.5",
                "--dflash-taps", taps_csv,
                "--json-out", f"{dd}/reports/step3a_metrics.json",
            ],
            "note": "0 bit-flips, act_f16=True, grouped-BMM O(T*N) grad_s, hard 0.000000 (<=1e-6) bake-in gate.",
        },
    ]

    track_b_steps: List[Dict[str, Any]] = [
        {
            "name": "ptq_v3_b0_i8_embed_control",
            "stage": "track-b",
            "cmd": [
                "python3", "-u", "-m", "tools.hrnax.inkling2_v3_ptq",
                "--src", src_dir,
                "--dst", b0_i8_ptq_dir,
                "--calib-tokens", calib_tokens,
                "--calib-seqs", "512",
                "--seq-len", "512",
                "--ckpt-dir", ptq_ckpt_dir,
                "--int8-embed",
                "--batch-seqs", str(ev_b),
                "--json-out", f"{dd}/reports/b0_i8_ptq_summary.json",
            ],
            "note": "Reuses all 24 atomic Drive layer checkpoints from Track A; repacks embed as INT8 block_128 (-0.425 GiB).",
        },
        {
            "name": "track_b_mixed_tier_gate_b0_b1_b2",
            "stage": "track-b",
            "cmd": [
                "python3", "-u", "-m", "tools.hrnax.speed_v2_gate", "run-colab",
                "--src", src_dir,
                "--b0-pack", b0_final_dir,
                "--b0-i8-pack", b0_i8_ptq_dir,
                "--calib-tokens", calib_tokens,
                "--sealed-teacher-npz", sealed_npz,
                "--sealed-hidden-npz", sealed_hidden_npz,
                "--out-dir", track_b_dir,
                "--verdict-json", verdict_json,
                "--batch-seqs", str(ev_b),
            ],
            "note": "Evaluates B0, B0-i8, B1 (T6/T4/T2), B2 (T5/T4/T3) against all 4 locked bars; emits atomic verdict JSON.",
        },
    ]

    stop_cmds = build_colab_stop_cmds(session_name)
    shutdown_steps: List[Dict[str, Any]] = [
        {
            "name": "colab_stop_runtime",
            "stage": "shutdown",
            "cmd": stop_cmds[0],
            "note": "Immediately stop Colab Pro runtime on completion so zero CU burn idle.",
        },
        {
            "name": "colab_verify_zero_active_assignments",
            "stage": "shutdown",
            "cmd": stop_cmds[1],
            "expect_stdout_contains": "Active assignments: 0",
        },
    ]

    selected: List[Dict[str, Any]] = []
    if stage == "acquire-only":
        selected.append(acquire_step)
    elif stage == "track-a":
        selected.append(acquire_step)
        selected.extend(track_a_steps)
        selected.extend(shutdown_steps)
    elif stage == "track-b":
        selected.append(acquire_step)
        selected.extend(track_b_steps)
        selected.extend(shutdown_steps)
    else:  # "all" or "run1"
        selected.append(acquire_step)
        selected.extend(track_a_steps)
        selected.extend(track_b_steps)
        selected.extend(shutdown_steps)

    return {
        "pipeline": "inkling2_speed_v2_colab_pro",
        "cloud_venue": "colab_pro",
        "stage": stage,
        "session_name": session_name,
        "gpu_selected": prof["gpu"],
        "micro_batch": mb,
        "eval_batch": ev_b,
        "gpu_profiles": gpu_profiles,
        "acquire_policy": acquire_policy,
        "repo_id": repo_id,
        "work_dir": wd,
        "drive_dir": dd,
        "token_false_public_hf": True,
        "act_f16": True,
        "tap_visits": list(DEFAULT_DFLASH_TAPS),
        "inter_stage_gc_empty_cache": True,
        "single_ssh_slot": True,
        "env": env,
        "steps": selected,
    }


def cleanup_between_stages() -> None:
    """Explicit `gc.collect(); torch.cuda.empty_cache()` between pipeline stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Standalone CLI (`python3 -m tools.hrnax.colab_speed_v2`)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="100% Colab Pro Runbook for Inkling 2 Mini Speed v1.5 + Speed v2 Gate (SP2-O4 persistent retry)"
    )
    ap.add_argument("--stage", choices=("all", "run1", "track-a", "track-b", "acquire-only"), default="all")
    ap.add_argument("--gpu", choices=("auto", "G4", "A100", "H100"), default="auto")
    ap.add_argument("--session-name", default=DEFAULT_SESSION_NAME)
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    ap.add_argument("--drive-dir", default=DEFAULT_DRIVE_DIR)
    ap.add_argument("--calib-tokens", default="/content/data/calib_512.jsonl")
    ap.add_argument("--step3a-tokens", default="/content/data/qad_train_2048.jsonl")
    ap.add_argument("--sealed-tokens", default="/content/data/sealed_256.jsonl")
    ap.add_argument("--retry-min-sec", type=int, default=DEFAULT_RETRY_MIN_SEC)
    ap.add_argument("--retry-max-sec", type=int, default=DEFAULT_RETRY_MAX_SEC)
    ap.add_argument("--status-json", default=None)
    ap.add_argument("--dry-run", action="store_true", help="Emit deterministic plan offline with zero Colab/HF calls")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    plan = build_speed_v2_runbook(
        stage=args.stage,
        gpu=args.gpu,
        session_name=args.session_name,
        repo_id=args.repo_id,
        work_dir=args.work_dir,
        drive_dir=args.drive_dir,
        calib_tokens=args.calib_tokens,
        step3a_tokens=args.step3a_tokens,
        sealed_tokens=args.sealed_tokens,
        retry_min_sec=args.retry_min_sec,
        retry_max_sec=args.retry_max_sec,
    )

    if args.dry_run:
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(
                f"[dry-run] Colab Pro Speed v2 runbook (stage={plan['stage']}, gpu={plan['gpu_selected']}, "
                f"mb={plan['micro_batch']}, eval_b={plan['eval_batch']}):"
            )
            for idx, st in enumerate(plan["steps"], start=1):
                print(f"  {idx}. [{st['stage']}] {st['name']}: {' '.join(st['cmd'])}")
        return 0

    if args.stage == "acquire-only":
        acq = acquire_colab_gpu(
            session_name=args.session_name,
            retry_min_sec=args.retry_min_sec,
            retry_max_sec=args.retry_max_sec,
            max_retries=None,
            status_json=args.status_json,
        )
        print(json.dumps(acq, indent=2))
        return 0

    # Live execution on an acquired Colab runtime: execute steps sequentially with inter-stage GC & atomic status.
    proc_env = os.environ.copy()
    proc_env.update(plan["env"])
    status_path = args.status_json or f"{plan['drive_dir']}/reports/runbook_status.json"
    completed: List[str] = []

    for st in plan["steps"]:
        name = st["name"]
        if name == "acquire_colab_gpu_persistent":
            acq = acquire_colab_gpu(
                session_name=args.session_name,
                retry_min_sec=args.retry_min_sec,
                retry_max_sec=args.retry_max_sec,
                max_retries=None,
                status_json=status_path,
            )
            completed.append(f"{name}:{acq['gpu']}")
            continue
        print(f"[colab-speed-v2] running {name}...", flush=True)
        subprocess.run(st["cmd"], env=proc_env, check=True)
        completed.append(name)
        atomic_write_json(
            status_path,
            {
                "pipeline": plan["pipeline"],
                "stage": plan["stage"],
                "completed": completed,
                "last_step": name,
            },
        )
        cleanup_between_stages()

    if args.json:
        print(json.dumps({"ok": True, "completed": completed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
