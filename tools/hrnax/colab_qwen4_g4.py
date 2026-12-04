#!/usr/bin/env python3
"""Turnkey Colab Pro G4 (96 GB Blackwell / 176 GiB RAM / 236 GiB SSD) runbook for Qwen4-35B-A3B `hrnax-v6`.

Owner-run ONLY (never launched automatically by coding sessions):
  - Stage `phase0-ple` (~5 min): downloads ONLY the 11 BF16 PLE shards + shard 33 (`token=False`,
    ~38.15 GiB), gathers exact BF16 + Q8 Layer-1 PLE outputs (~1.2 GiB) for `calib_512 + sealed_256`
    to Google Drive, and deletes the 38.15 GiB PLE shards BEFORE text download (>115 GiB free SSD!).
  - Stage `gate-g1` (~1.5h): downloads ONLY the 22 text-core shards (~65.3 GiB, `token=False`),
    caches BF16 teacher top-64 logits + exact `NextAttnHcMixed` DFlash2 taps at layers
    `[20, 24, 28, 32, 36]`, runs Gate G1 error decomposition on `sealed_128`, and saves atomic JSON
    decision locks to Drive.
  - Stage `ptq-q1` / `ptq-s1` (~20 min each): streams 1 BF16 layer at a time (`~42-48 GiB` peak VRAM),
    global Zipf Lagrange RD tier allocation (`Q1`: zero-4-bit `T8/T6`; `S1`: `T8/T6/T4` with
    `L38-39 >= T6`), GHA + FP64 Cholesky GPTQ + CD, atomic per-layer Drive checkpoints.
  - Stage `polish-q1` / `qad-s1` (~1.5–2h): offline-teacher Step 3A continuous polish (`Q1`, 0 bit-flips)
    and Masked-Sparse QAD + Step 3A (`S1`, `tau >= 32`, `~52-58 GiB` peak VRAM / 96 GB), Gate G2
    `0.000000` bake-in check, and sharded `hrnax-v6` export with `SHA256SUMS.txt`.

Use `--dry-run --json` locally offline to verify the full plan, SSD/VRAM budgets, and `token=False`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

from .qwen4_source import (
    DEFAULT_QWEN4_DFLASH2_TAP_IDS,
    DEFAULT_QWEN4_REPO_ID,
    NEXT_ATTN_HC_MIXED_LAYERS,
)

VALID_STAGES = (
    "all",
    "phase0-ple",
    "gate-g1",
    "ptq-q1",
    "ptq-s1",
    "polish-q1",
    "qad-s1",
    "pack-verify",
)


def build_qwen4_g4_runbook(
    stage: str = "all",
    repo_id: str = DEFAULT_QWEN4_REPO_ID,
    work_dir: str = "/content/qwen4_hrnax",
    drive_dir: str = "/content/drive/MyDrive/ferro-qwen4-cook",
    calib_tokens: str = "/content/drive/MyDrive/ferro-qwen4-cook/corpus/calib_512.jsonl",
    sealed_tokens: str = "/content/drive/MyDrive/ferro-qwen4-cook/corpus/sealed_256.jsonl",
) -> Dict[str, Any]:
    """Build deterministic Colab Pro G4 execution plan with strict 2-phase SSD diet."""
    if stage not in VALID_STAGES:
        raise ValueError(f"unsupported stage {stage!r}; choose from {VALID_STAGES}")

    wd = work_dir.rstrip("/")
    dd = drive_dir.rstrip("/")
    src_dir = f"{wd}/src"
    corpus_dir = f"{dd}/corpus"
    ple_cache = f"{dd}/ple_cache"
    teacher_cache = f"{dd}/teacher_cache"
    reports_dir = f"{dd}/reports"
    ckpts_dir = f"{dd}/ckpts"
    q1_ptq_pack = f"{dd}/packs/qwen4-35b-a3b-hrnax-v6-q1-128g-ptq"
    s1_ptq_pack = f"{dd}/packs/qwen4-35b-a3b-hrnax-v6-s1-32g-ptq"
    q1_pack = f"{dd}/packs/qwen4-35b-a3b-hrnax-v6-q1-128g"
    s1_pack = f"{dd}/packs/qwen4-35b-a3b-hrnax-v6-s1-32g"

    env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }

    phase0_steps: List[Dict[str, Any]] = [
        {
            "stage": "phase0-ple",
            "name": "download_ple_shards_and_tokenizer_token_false",
            "peak_ssd_gib": 42.0,
            "peak_vram_gib": 0.0,
            "cmd": [
                "python3",
                "-c",
                (
                    "import json; from pathlib import Path; "
                    "from huggingface_hub import hf_hub_download, snapshot_download; "
                    "from tools.hrnax.qwen4_source import select_ple_shards; "
                    f"idx_p = hf_hub_download({repo_id!r}, 'model.safetensors.index.json', local_dir={src_dir!r}, token=False); "
                    "idx = json.loads(Path(idx_p).read_text()); "
                    "pats = ['config.json', 'tokenizer*', 'tiktoken.model', 'encoding_qwen4.py', "
                    "'tokenization_qwen4.py', 'tokenizer-compat/*', 'model.safetensors.index.json'] + select_ple_shards(idx); "
                    f"snapshot_download(repo_id={repo_id!r}, local_dir={src_dir!r}, allow_patterns=pats, token=False)"
                ),
            ],
            "note": "Downloads ONLY 11 BF16 PLE shards + shard 33 + tokenizer (~38.15 GiB) with token=False.",
        },
        {
            "stage": "phase0-ple",
            "name": "build_disjoint_qwen4_corpora_token_false",
            "peak_ssd_gib": 42.5,
            "peak_vram_gib": 0.0,
            "cmd": [
                "python3",
                "-m",
                "tools.hrnax.qwen4_prep_corpus",
                "--model-dir",
                src_dir,
                "--out-dir",
                corpus_dir,
                "--calib-seqs",
                "512",
                "--eval-seqs",
                "256",
                "--eval-g1-seqs",
                "128",
                "--seq-len",
                "512",
            ],
            "note": "Builds strictly disjoint calib_512 (262K tok) & sealed_256/128 (131K/65K tok) with token=False.",
        },
        {
            "stage": "phase0-ple",
            "name": "gather_layer1_ple_bf16_and_q8",
            "peak_ssd_gib": 45.5,
            "peak_vram_gib": 0.0,
            "cmd": [
                "python3",
                "-m",
                "tools.hrnax.qwen4_ple_gather",
                "--ple-source",
                src_dir,
                "--tokens-jsonl",
                calib_tokens,
                "--tokens-jsonl",
                sealed_tokens,
                "--out-dir",
                ple_cache,
            ],
        },
        {
            "stage": "phase0-ple",
            "name": "delete_ple_only_shards_reclaim_36gib",
            "peak_ssd_gib": 6.5,
            "peak_vram_gib": 0.0,
            "cmd": [
                "python3",
                "-c",
                (
                    "import json; from pathlib import Path; "
                    "from tools.hrnax.qwen4_source import select_ple_only_cleanup_shards; "
                    f"root = Path({src_dir!r}); "
                    "idx = json.loads((root / 'model.safetensors.index.json').read_text()); "
                    "for fn in select_ple_only_cleanup_shards(idx, include_vision=False): "
                    "    p = root / fn; p.unlink(missing_ok=True); print('deleted', p.name)"
                ),
            ],
            "note": "Deletes PLE-only shards 01..10 (~35.8 GiB reclaimed) while keeping shared shards 11 & 33 for Phase 1.",
        },
    ]

    gate_g1_steps: List[Dict[str, Any]] = [
        {
            "stage": "gate-g1",
            "name": "download_text_core_remaining_shards_token_false",
            "peak_ssd_gib": 72.0,
            "peak_vram_gib": 0.0,
            "cmd": [
                "python3",
                "-c",
                (
                    "import json; from pathlib import Path; "
                    "from huggingface_hub import hf_hub_download, snapshot_download; "
                    "from tools.hrnax.qwen4_source import select_text_core_shards; "
                    f"idx_p = hf_hub_download({repo_id!r}, 'model.safetensors.index.json', local_dir={src_dir!r}, token=False); "
                    "idx = json.loads(Path(idx_p).read_text()); "
                    "pats = ['config.json', 'model.safetensors.index.json'] + select_text_core_shards(idx, include_vision=False); "
                    f"snapshot_download(repo_id={repo_id!r}, local_dir={src_dir!r}, allow_patterns=pats, token=False)"
                ),
            ],
            "note": "Downloads remaining 21 text-core shards (~61.8 GiB) with token=False (shards 11 & 33 reused).",
        },
        {
            "stage": "gate-g1",
            "name": "run_gate_g1_decomp_and_cache_teacher",
            "peak_ssd_gib": 85.0,
            "peak_vram_gib": 71.5,
            "cmd": [
                "python3",
                "-m",
                "tools.hrnax.qwen4_decomp",
                "--run-gpu",
                "--model-dir",
                src_dir,
                "--calib-jsonl",
                calib_tokens,
                "--sealed-jsonl",
                sealed_tokens,
                "--ple-cache-dir",
                ple_cache,
                "--out-dir",
                dd,
                "--json-out",
                f"{reports_dir}/gate_g1_locks.json",
            ],
            "note": (
                "Resident 65.26 GiB BF16 text core on 96 GB G4: caches top-64 teacher logits + "
                f"NextAttnHcMixed taps at layers {list(NEXT_ATTN_HC_MIXED_LAYERS)} to {teacher_cache}, "
                "runs full v3 Gate G1 error decomposition + 5-layer PTQ ablation + T5 gate on sealed_128."
            ),
        },
    ]

    ptq_q1_steps: List[Dict[str, Any]] = [
        {
            "stage": "ptq-q1",
            "name": "sequential_ptq_q1_128g_zero_4bit",
            "peak_ssd_gib": 112.0,
            "peak_vram_gib": 25.0,
            "cmd": [
                "python3",
                "-m",
                "tools.hrnax.qwen4_ptq",
                "--run-gpu",
                "--sku",
                "q1-128g",
                "--model-dir",
                src_dir,
                "--calib-jsonl",
                calib_tokens,
                "--sealed-jsonl",
                sealed_tokens,
                "--ple-cache-dir",
                ple_cache,
                "--gate-g1-locks",
                f"{reports_dir}/gate_g1_locks.json",
                "--calib-scan-json",
                f"{reports_dir}/calib_512_scan.json",
                "--calib-hdiag-pt",
                f"{teacher_cache}/calib_512_hdiag.pt",
                "--sealed-teacher-pt",
                f"{teacher_cache}/sealed_256_teacher.pt",
                "--ckpt-dir",
                f"{ckpts_dir}/ptq-q1-128g",
                "--out-pack-dir",
                q1_ptq_pack,
                "--report-out",
                f"{reports_dir}/ptq_q1_128g_report.json",
                "--gha-iters-t4",
                "0",
                "--cd-iters-hi",
                "1",
            ],
            "note": (
                "Streams 1 BF16 layer (1.63 GiB) at a time (~15-25 GiB VRAM; safe on 80 GB & 96 GB GPUs) -> "
                "Q1-128G zero-4-bit (T8/T6, <=23.10 GiB MoE, v3 g^2+Kish+Stage-2 H_down+Cholesky su polish) "
                "with atomic per-layer Drive checkpoints."
            ),
        }
    ]

    ptq_s1_steps: List[Dict[str, Any]] = [
        {
            "stage": "ptq-s1",
            "name": "sequential_ptq_s1_32g_tail_safe",
            "peak_ssd_gib": 106.0,
            "peak_vram_gib": 25.0,
            "cmd": [
                "python3",
                "-m",
                "tools.hrnax.qwen4_ptq",
                "--run-gpu",
                "--sku",
                "s1-32g",
                "--model-dir",
                src_dir,
                "--calib-jsonl",
                calib_tokens,
                "--sealed-jsonl",
                sealed_tokens,
                "--ple-cache-dir",
                ple_cache,
                "--gate-g1-locks",
                f"{reports_dir}/gate_g1_locks.json",
                "--calib-scan-json",
                f"{reports_dir}/calib_512_scan.json",
                "--calib-hdiag-pt",
                f"{teacher_cache}/calib_512_hdiag.pt",
                "--sealed-teacher-pt",
                f"{teacher_cache}/sealed_256_teacher.pt",
                "--ckpt-dir",
                f"{ckpts_dir}/ptq-s1-32g",
                "--out-pack-dir",
                s1_ptq_pack,
                "--report-out",
                f"{reports_dir}/ptq_s1_32g_report.json",
                "--gha-iters-t4",
                "12",
                "--cd-iters-t4",
                "2",
                "--cd-iters-hi",
                "1",
            ],
            "note": (
                "Streams 1 BF16 layer at a time (~15-25 GiB VRAM) -> S1-32G (<=16.70 GiB MoE, L38-39>=T6 + "
                "Gate G1 early floors, Zipf 16K/232K head pinning [248044..248320), INT8 block_128 embed)."
            ),
        }
    ]

    polish_q1_steps: List[Dict[str, Any]] = [
        {
            "stage": "polish-q1",
            "name": "step3a_continuous_polish_q1_128g",
            "peak_ssd_gib": 115.0,
            "peak_vram_gib": 48.0,
            "cmd": [
                "python3",
                "-m",
                "tools.hrnax.qwen4_qad",
                "--run-gpu",
                "--mode",
                "step3a",
                "--sku",
                "q1-128g",
                "--in-pack-dir",
                q1_ptq_pack,
                "--out-pack-dir",
                q1_pack,
                "--calib-jsonl",
                calib_tokens,
                "--sealed-jsonl",
                sealed_tokens,
                "--ple-cache-dir",
                ple_cache,
                "--calib-teacher-pt",
                f"{teacher_cache}/calib_512_teacher.pt",
                "--calib-taps-pt",
                f"{teacher_cache}/calib_512_next_attn_hc_taps.pt",
                "--sealed-teacher-pt",
                f"{teacher_cache}/sealed_256_teacher.pt",
                "--ckpt-dir",
                f"{ckpts_dir}/polish-q1-128g",
                "--report-out",
                f"{reports_dir}/gate_g2_q1_128g_report.json",
                "--lr-scale",
                "2e-5",
                "--lr-norm-hc",
                "3e-6",
                "--l2-anchor",
                "1e-3",
                "--boundary-weight",
                "3.0",
                "--tap-weight",
                "0.5",
            ],
            "note": (
                "Offline teacher (0 GiB VRAM), 0 bit-flips, O(T*N) scale grad, NextAttnHcMixed taps "
                f"{list(NEXT_ATTN_HC_MIXED_LAYERS)}, hard Gate G2 0.000000 bake-in verification."
            ),
        }
    ]

    qad_s1_steps: List[Dict[str, Any]] = [
        {
            "stage": "qad-s1",
            "name": "masked_sparse_qad_plus_step3a_s1_32g",
            "peak_ssd_gib": 115.0,
            "peak_vram_gib": 52.0,
            "cmd": [
                "python3",
                "-m",
                "tools.hrnax.qwen4_qad",
                "--run-gpu",
                "--mode",
                "masked_sparse_then_step3a",
                "--sku",
                "s1-32g",
                "--in-pack-dir",
                s1_ptq_pack,
                "--out-pack-dir",
                s1_pack,
                "--calib-jsonl",
                calib_tokens,
                "--sealed-jsonl",
                sealed_tokens,
                "--ple-cache-dir",
                ple_cache,
                "--calib-teacher-pt",
                f"{teacher_cache}/calib_512_teacher.pt",
                "--calib-taps-pt",
                f"{teacher_cache}/calib_512_next_attn_hc_taps.pt",
                "--sealed-teacher-pt",
                f"{teacher_cache}/sealed_256_teacher.pt",
                "--ckpt-dir",
                f"{ckpts_dir}/qad-s1-32g",
                "--report-out",
                f"{reports_dir}/gate_g2_s1_32g_report.json",
                "--min-expert-tokens",
                "32",
                "--lr-scale",
                "2e-5",
                "--lr-norm-hc",
                "3e-6",
                "--l2-anchor",
                "1e-3",
                "--boundary-weight",
                "3.0",
                "--tap-weight",
                "0.5",
            ],
            "note": (
                "Masked-Sparse T4 STE QAD (tau>=32, frozen routers/su/indexer/PLE/HC) + Step 3A polish "
                f"(NextAttnHcMixed taps {list(NEXT_ATTN_HC_MIXED_LAYERS)}) + hard Gate G2 0.000000 bake-in verify."
            ),
        }
    ]

    verify_steps: List[Dict[str, Any]] = [
        {
            "stage": "pack-verify",
            "name": "verify_q1_and_s1_sha256_and_headers",
            "peak_ssd_gib": 115.0,
            "peak_vram_gib": 0.0,
            "cmd": [
                "python3",
                "-c",
                (
                    "from tools.hrnax.qwen4_pack import verify_qwen4_v6_pack_integrity; "
                    f"print(verify_qwen4_v6_pack_integrity({q1_pack!r})); "
                    f"print(verify_qwen4_v6_pack_integrity({s1_pack!r}))"
                ),
            ],
        }
    ]

    by_stage = {
        "phase0-ple": phase0_steps,
        "gate-g1": gate_g1_steps,
        "ptq-q1": ptq_q1_steps,
        "ptq-s1": ptq_s1_steps,
        "polish-q1": polish_q1_steps,
        "qad-s1": qad_s1_steps,
        "pack-verify": verify_steps,
    }
    ordered_stages = (
        ["phase0-ple", "gate-g1", "ptq-q1", "ptq-s1", "polish-q1", "qad-s1", "pack-verify"]
        if stage == "all"
        else [stage]
    )
    steps: List[Dict[str, Any]] = []
    for st in ordered_stages:
        steps.extend(by_stage[st])

    peak_ssd = max((s["peak_ssd_gib"] for s in steps), default=0.0)
    peak_vram = max((s["peak_vram_gib"] for s in steps), default=0.0)

    return {
        "model": "Qwen4-35B-A3B",
        "format_version": 6,
        "model_family": "qwen4",
        "venue": "Colab Pro G4 (96 GB Blackwell / 176 GiB RAM / 236 GiB SSD)",
        "stage": stage,
        "repo_id": repo_id,
        "token_false_public_hf": True,
        "two_phase_ssd_diet": True,
        "ple_mode_target": "mmap (external ple_ngram_q8.safetensors, 0.000 GiB GPU wired)",
        "dflash2_tap_ids": list(DEFAULT_QWEN4_DFLASH2_TAP_IDS),
        "next_attn_hc_mixed_layers": list(NEXT_ATTN_HC_MIXED_LAYERS),
        "ptq_v3_upgrades": {
            "g2_kish_hessians": True,
            "stage2_post_quant_h_down": True,
            "cholesky_hrq_su_polish_monotonic": True,
            "tempered_swiglu_jacobian_mckp": {"power": 0.75, "median_floor_frac": 0.10},
            "equilibration_ablation": ["heq_alpha025", "smoothquant_alpha050"],
            "optional_t5_gate_min_kl_gain": 0.0020,
        },
        "quality_bars": {
            "q1_128g": {"sealed_256_kl_max": 0.010, "top1_min": 0.980},
            "s1_32g": {"sealed_256_kl_max": 0.025, "stretch_kl": 0.0233, "top1_min": 0.955},
        },
        "peak_ssd_gib": peak_ssd,
        "min_free_ssd_gib": round(236.0 - peak_ssd, 1),
        "peak_vram_gib": peak_vram,
        "env": env,
        "steps": steps,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Colab Pro G4 Qwen4-35B-A3B hrnax-v6 cook runbook.")
    ap.add_argument("--stage", default="all", choices=VALID_STAGES)
    ap.add_argument("--repo-id", default=DEFAULT_QWEN4_REPO_ID)
    ap.add_argument("--work-dir", default="/content/qwen4_hrnax")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/ferro-qwen4-cook")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without executing commands")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON plan")
    args = ap.parse_args(argv)

    plan = build_qwen4_g4_runbook(
        stage=args.stage,
        repo_id=args.repo_id,
        work_dir=args.work_dir,
        drive_dir=args.drive_dir,
    )
    if args.dry_run or args.json:
        print(json.dumps(plan, indent=2))
        return 0

    run_env = {**os.environ, **plan["env"]}
    for step in plan["steps"]:
        print(f"[colab_qwen4_g4] running {step['stage']}:{step['name']}", flush=True)
        subprocess.run(step["cmd"], check=True, env=run_env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
