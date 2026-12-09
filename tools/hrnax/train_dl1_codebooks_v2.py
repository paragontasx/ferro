"""Synthetic Trellis-EM codebook trainer for Direct-L1 v2 (L=13 32-state & Student-t heavy-tail).

100% clean-room synthetic draws (N(0,1) and Student-t(df in {6, 8, 12}), unit-RMS normalized).
Zero real model weights are read in `--synthetic-only` mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .direct_l1_trellis import (
    DL1_BLOCK_WEIGHTS,
    DirectL1Spec,
    _viterbi_step_metal_torch,
    load_dl1_table_torch,
)
from .quant import MIN_SCALE_F16


@dataclass(frozen=True)
class CodebookTrainSpec:
    name: str
    v_width: int
    l_bits: int
    bpw: int
    dist: str  # "normal" | "student_t"
    df: Optional[float] = None

    def to_dl1_spec(self) -> DirectL1Spec:
        return DirectL1Spec(
            tier=self.name,
            table_name=self.name,
            v_width=self.v_width,
            l_bits=self.l_bits,
            fresh_bits=self.v_width * self.bpw,
        )


def sample_synthetic_blocks_torch(
    n_rows: int,
    k_cols: int,
    dist: str,
    *,
    df: Optional[float] = None,
    seed: int = 20261208,
    device: Any = "cpu",
) -> torch.Tensor:
    """Draw purely synthetic `[n_rows, k_cols]` weights from `N(0,1)` or unit-RMS `Student-t(df)`."""
    if k_cols % DL1_BLOCK_WEIGHTS != 0:
        raise ValueError(f"k_cols={k_cols} must be a multiple of {DL1_BLOCK_WEIGHTS}")
    rng = np.random.default_rng(seed)
    if dist == "normal":
        arr = rng.standard_normal((n_rows, k_cols)).astype(np.float32)
    elif dist == "student_t":
        if df is None or df <= 2.0:
            raise ValueError(f"Student-t requires df > 2.0, got {df}")
        raw = rng.standard_t(df, size=(n_rows, k_cols)).astype(np.float64)
        # Unit-RMS normalize per draw matrix (and match expected unit variance).
        rms = float(np.sqrt(np.mean(raw * raw)))
        arr = (raw / max(rms, 1e-12)).astype(np.float32)
    else:
        raise ValueError(f"unknown synthetic dist {dist!r}")
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def _viterbi_encode_blocks_torch(
    blks: torch.Tensor,
    tbl_unit: torch.Tensor,
    spec: DirectL1Spec,
    blk_chunk: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run exact 2-pass circular block-256 Viterbi on `[n_blks, 256]` normalized blocks.

    Returns:
      - `q_idx_all`: `[n_blks, steps_per_blk]` int64 indices into `[0, 2^L)`
      - `err_blk`: `[n_blks]` float32 MSE per block
    """
    dev = blks.device
    r_tot = int(blks.shape[0])
    steps = spec.steps_per_blk
    c_n2 = (tbl_unit * tbl_unit).sum(dim=1)  # [2^L]
    ns_ar = torch.arange(spec.n_states, device=dev, dtype=torch.long).unsqueeze(0)

    q_idx_all = torch.empty((r_tot, steps), device=dev, dtype=torch.long)
    err_blk = torch.empty((r_tot,), device=dev, dtype=torch.float32)

    with torch.no_grad():
        for r0 in range(0, r_tot, blk_chunk):
            r1 = min(r0 + blk_chunk, r_tot)
            nb = r1 - r0
            xv = blks[r0:r1].reshape(nb * steps, spec.v_width)
            cost_all = (c_n2.unsqueeze(0) - 2.0 * (xv @ tbl_unit.T)).view(nb, steps, spec.n_entries)

            init_dp = torch.zeros((nb, spec.n_states), device=dev, dtype=torch.float32)
            forced_end = None
            r_ar = torch.arange(nb, device=dev, dtype=torch.long)
            for p_i in range(2):
                dp = init_dp.clone()
                bp_ps = torch.empty((steps, nb, spec.n_states), device=dev, dtype=torch.int16)
                bp_pf = torch.empty((steps, nb, spec.n_states), device=dev, dtype=torch.int16)
                for st in range(steps):
                    dp, bp_ps[st], bp_pf[st] = _viterbi_step_metal_torch(dp, cost_all[:, st, :], spec, ns_ar)
                if p_i == 0:
                    forced_end = dp.argmin(dim=1)
                    init_dp = torch.full((nb, spec.n_states), 1e15, device=dev, dtype=torch.float32)
                    init_dp[r_ar, forced_end] = 0.0

            assert forced_end is not None
            st_cur = forced_end
            for st in range(steps - 1, -1, -1):
                ps = bp_ps[st, r_ar, st_cur].to(torch.long)
                pf = bp_pf[st, r_ar, st_cur].to(torch.long)
                q_idx = (pf << spec.state_bits) | ps
                q_idx_all[r0:r1, st] = q_idx
                st_cur = ps

            recon = tbl_unit[q_idx_all[r0:r1]].reshape(nb, DL1_BLOCK_WEIGHTS)
            err_blk[r0:r1] = ((blks[r0:r1] - recon) ** 2).mean(dim=1)
    return q_idx_all, err_blk


def _quantize_table_to_i8(tbl_f32: torch.Tensor) -> torch.Tensor:
    """Scale float32 codebook `[2^L, V]` cleanly into `int8 [-127..127]` maximizing dynamic range."""
    max_abs = float(tbl_f32.abs().max().item())
    if max_abs < 1e-12:
        return torch.zeros_like(tbl_f32, dtype=torch.int8)
    scale = 127.0 / max_abs
    return torch.clamp(torch.round(tbl_f32 * scale), -127.0, 127.0).to(torch.int8)


def train_trellis_em_codebook(
    train_spec: CodebookTrainSpec,
    *,
    n_rows: int = 512,
    k_cols: int = 1024,
    em_iters: int = 12,
    seed: int = 20261208,
    device: Any = "cpu",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Train a universal `int8 [2^L, V]` Direct-L1 codebook via Trellis-EM on synthetic draws."""
    spec = train_spec.to_dl1_spec()
    w_train = sample_synthetic_blocks_torch(
        n_rows, k_cols, train_spec.dist, df=train_spec.df, seed=seed, device=device
    )
    blks = w_train.reshape(-1, DL1_BLOCK_WEIGHTS)  # [n_blks, 256]
    n_blks = int(blks.shape[0])
    steps = spec.steps_per_blk

    rng = np.random.default_rng(seed + 17)
    tbl_f32 = torch.from_numpy(
        rng.standard_normal((spec.n_entries, spec.v_width)).astype(np.float32)
    ).to(device=device)

    xv_all = blks.reshape(n_blks * steps, spec.v_width)
    hist_mse: List[float] = []

    for it in range(em_iters):
        rms = float(torch.sqrt(torch.mean(tbl_f32 * tbl_f32)).item())
        tbl_unit = tbl_f32 / max(rms, 1e-12)
        q_idx_all, err_blk = _viterbi_encode_blocks_torch(blks, tbl_unit, spec)
        mse = float(err_blk.mean().item())
        hist_mse.append(mse)

        flat_idx = q_idx_all.reshape(-1)
        counts = torch.bincount(flat_idx, minlength=spec.n_entries).to(torch.float32)
        sums = torch.zeros_like(tbl_f32)
        sums.index_add_(0, flat_idx, xv_all)

        # Update populated entries; re-seed dead entries from highest-error vectors.
        alive = counts > 0.0
        new_tbl = tbl_unit.clone()
        new_tbl[alive] = sums[alive] / counts[alive].unsqueeze(1)
        n_dead = int((~alive).sum().item())
        if n_dead > 0:
            dead_ids = torch.nonzero(~alive, as_tuple=False).squeeze(1)
            worst_blks = torch.topk(err_blk, k=min(n_blks, max(1, n_dead))).indices
            cand_vecs = blks[worst_blks].reshape(-1, spec.v_width)
            take = cand_vecs[:n_dead]
            if take.shape[0] < n_dead:
                pad = torch.randn((n_dead - take.shape[0], spec.v_width), device=device)
                take = torch.cat([take, pad], dim=0)
            new_tbl[dead_ids] = take
        tbl_f32 = new_tbl

    tbl_i8 = _quantize_table_to_i8(tbl_f32)
    raw_bytes = tbl_i8.cpu().numpy().tobytes()
    sha16 = hashlib.sha256(raw_bytes).hexdigest()[:16]
    c_rms = float(torch.sqrt(torch.mean(tbl_i8.float() ** 2)).item())
    info = {
        "name": train_spec.name,
        "v_width": spec.v_width,
        "l_bits": spec.l_bits,
        "n_states": spec.n_states,
        "n_entries": spec.n_entries,
        "table_kb": (spec.n_entries * spec.v_width) / 1024.0,
        "dist": train_spec.dist,
        "df": train_spec.df,
        "em_iters": em_iters,
        "final_train_mse": hist_mse[-1] if hist_mse else None,
        "c_rms": c_rms,
        "sha256_16": sha16,
    }
    return tbl_i8.cpu().numpy(), info


def eval_codebook_on_weights(
    tbl_i8_np: np.ndarray,
    spec: DirectL1Spec,
    w: torch.Tensor,
    *,
    passes: int = 2,
    device: Any = "cpu",
) -> Dict[str, float]:
    """Evaluate an `int8 [2^L, V]` codebook on `[n_rows, k_cols]` weights with per-row F16 scale."""
    w = w.to(device=device, dtype=torch.float32)
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    tbl_i8 = torch.from_numpy(tbl_i8_np).to(device=device, dtype=torch.int8)
    tbl_f32 = tbl_i8.to(torch.float32)
    c_rms = float(torch.sqrt(torch.mean(tbl_f32 * tbl_f32)).item())
    tbl_unit = tbl_f32 / max(c_rms, 1e-12)

    row_rms = torch.clamp(torch.sqrt(torch.mean(w * w, dim=1)), min=1e-12)
    s_f16 = torch.clamp(row_rms / max(c_rms, 1e-12), min=MIN_SCALE_F16).to(torch.float16)

    best_err = torch.full((n_rows,), float("inf"), device=device, dtype=torch.float32)
    n_blks = k_cols // DL1_BLOCK_WEIGHTS

    with torch.no_grad():
        for _ in range(max(1, passes)):
            s_eff = s_f16.to(torch.float32) * c_rms
            blks = (w / s_eff.unsqueeze(1)).reshape(n_rows * n_blks, DL1_BLOCK_WEIGHTS)
            q_idx_all, _ = _viterbi_encode_blocks_torch(blks, tbl_unit, spec)
            q_mat = tbl_i8[q_idx_all].reshape(n_rows, k_cols).to(torch.float32)
            num = (w * q_mat).sum(dim=1)
            den = torch.clamp((q_mat * q_mat).sum(dim=1), min=1e-12)
            s_cand = torch.clamp(num / den, min=MIN_SCALE_F16).to(torch.float16)
            err = ((w - s_cand.to(torch.float32).unsqueeze(1) * q_mat) ** 2).mean(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            s_f16 = s_cand

        sig_pow = (w * w).mean(dim=1)
        sqnr_db = 10.0 * torch.log10(torch.clamp(sig_pow, min=1e-12) / torch.clamp(best_err, min=1e-12))

    sqnr_np = sqnr_db.cpu().numpy()
    return {
        "mean_sqnr_db": float(np.mean(sqnr_np)),
        "p01_sqnr_db": float(np.percentile(sqnr_np, 1.0)),
        "p05_sqnr_db": float(np.percentile(sqnr_np, 5.0)),
        "min_sqnr_db": float(np.min(sqnr_np)),
    }


def eval_codebook_on_synthetic(
    tbl_i8_np: np.ndarray,
    spec: DirectL1Spec,
    *,
    dist: str,
    df: Optional[float] = None,
    n_rows: int = 256,
    k_cols: int = 1024,
    seed: int = 999001,
    passes: int = 2,
    device: Any = "cpu",
) -> Dict[str, float]:
    """Evaluate an `int8 [2^L, V]` codebook on disjoint synthetic weights with per-row F16 scale."""
    w = sample_synthetic_blocks_torch(n_rows, k_cols, dist, df=df, seed=seed, device=device)
    return eval_codebook_on_weights(tbl_i8_np, spec, w, passes=passes, device=device)


def run_synthetic_suite(
    out_dir: Path | str,
    *,
    train_rows: int = 512,
    eval_rows: int = 256,
    k_cols: int = 1024,
    em_iters: int = 12,
    seed: int = 20261208,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Train & benchmark Student-t (df=6,8,12) and L=13 (32-state) codebooks purely synthetically."""
    t0 = time.monotonic()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    # Baseline shipped v2_l12_k4
    base_spec = DirectL1Spec("dl1_4b", "v2_l12_k4", v_width=2, l_bits=12, bpw=4)
    base_tbl = load_dl1_table_torch("dl1_4b", device="cpu").numpy()
    base_norm_eval = eval_codebook_on_synthetic(
        base_tbl, base_spec, dist="normal", n_rows=eval_rows, k_cols=k_cols, seed=seed + 1001, device=dev
    )
    base_t8_eval = eval_codebook_on_synthetic(
        base_tbl, base_spec, dist="student_t", df=8.0, n_rows=eval_rows, k_cols=k_cols, seed=seed + 2001, device=dev
    )

    specs: List[CodebookTrainSpec] = [
        CodebookTrainSpec("v2_l12_k4_normal", v_width=2, l_bits=12, bpw=4, dist="normal"),
        CodebookTrainSpec("v2_l12_k4_t6", v_width=2, l_bits=12, bpw=4, dist="student_t", df=6.0),
        CodebookTrainSpec("v2_l12_k4_t8", v_width=2, l_bits=12, bpw=4, dist="student_t", df=8.0),
        CodebookTrainSpec("v2_l12_k4_t12", v_width=2, l_bits=12, bpw=4, dist="student_t", df=12.0),
        CodebookTrainSpec("v2_l13_k4_normal", v_width=2, l_bits=13, bpw=4, dist="normal"),
        CodebookTrainSpec("v2_l13_k4_t8", v_width=2, l_bits=13, bpw=4, dist="student_t", df=8.0),
    ]

    results: Dict[str, Any] = {
        "shipped_v2_l12_k4": {
            "spec": {"v_width": 2, "l_bits": 12, "n_states": 16, "table_kb": 8.0},
            "eval_normal": base_norm_eval,
            "eval_student_t8": base_t8_eval,
        }
    }

    for idx, sp in enumerate(specs):
        tbl_np, info = train_trellis_em_codebook(
            sp, n_rows=train_rows, k_cols=k_cols, em_iters=em_iters, seed=seed + idx * 31, device=dev
        )
        dl1_sp = sp.to_dl1_spec()
        ev_norm = eval_codebook_on_synthetic(
            tbl_np, dl1_sp, dist="normal", n_rows=eval_rows, k_cols=k_cols, seed=seed + 1001, device=dev
        )
        ev_t8 = eval_codebook_on_synthetic(
            tbl_np, dl1_sp, dist="student_t", df=8.0, n_rows=eval_rows, k_cols=k_cols, seed=seed + 2001, device=dev
        )
        npz_path = out_root / f"{sp.name}.npz"
        np.savez(npz_path, table_i8=tbl_np, l_bits=np.int32(sp.l_bits), v_width=np.int32(sp.v_width))
        results[sp.name] = {
            "info": info,
            "artifact_npz": str(npz_path),
            "eval_normal": ev_norm,
            "eval_student_t8": ev_t8,
            "delta_vs_shipped_normal_db": ev_norm["mean_sqnr_db"] - base_norm_eval["mean_sqnr_db"],
            "delta_vs_shipped_t8_db": ev_t8["mean_sqnr_db"] - base_t8_eval["mean_sqnr_db"],
            "delta_p01_vs_shipped_t8_db": ev_t8["p01_sqnr_db"] - base_t8_eval["p01_sqnr_db"],
        }

    report = {
        "mode": "synthetic_only",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "train_rows": train_rows,
        "eval_rows": eval_rows,
        "k_cols": k_cols,
        "em_iters": em_iters,
        "results": results,
    }
    (out_root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_real_slice_eval(
    model_dir: str,
    out_dir: str,
    *,
    layers: Sequence[int] = (0, 15, 39),
    device: str = "cpu",
    report_out: str = "/Users/inference/hive-exl3-data/runs/2026-12-08-dl1-v2-gates/t4a_real_slice.json",
) -> Dict[str, Any]:
    """Owner-approved L00/15/39 real-model slice gate comparing L=13 & Student-t LUTs vs shipped v2_l12_k4."""
    from safetensors import safe_open
    from .rotation import full_row_rotate_torch

    t0 = time.monotonic()
    mdir = Path(model_dir)
    idx_path = mdir / "model.safetensors.index.json"
    weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    def _load_slice(l_idx: int, proj: str) -> torch.Tensor:
        for prefix in ("model.language_model", "model"):
            key = f"{prefix}.layers.{l_idx}.mlp.experts.{proj}"
            if key in weight_map:
                with safe_open(str(mdir / weight_map[key]), framework="pt", device="cpu") as f:
                    w = f.get_tensor(key)[:4, :256, :].to(torch.float32)
                return full_row_rotate_torch(w.reshape(-1, w.shape[-1])).to(device=device)
        raise KeyError(f"missing L{l_idx} {proj} in {idx_path}")

    tensors: List[Tuple[str, torch.Tensor]] = []
    for l_idx in layers:
        for proj in ("down_proj", "gate_up_proj"):
            tensors.append((f"L{l_idx:02d}_{proj}", _load_slice(l_idx, proj)))

    out_root = Path(out_dir)
    base_spec = DirectL1Spec("dl1_4b", "v2_l12_k4", v_width=2, l_bits=12, bpw=4)
    base_tbl = load_dl1_table_torch("dl1_4b", device="cpu").numpy()

    candidates: List[Tuple[str, np.ndarray, DirectL1Spec]] = [
        ("shipped_v2_l12_k4", base_tbl, base_spec),
    ]
    for name, l_bits in (
        ("v2_l12_k4_normal", 12),
        ("v2_l12_k4_t6", 12),
        ("v2_l12_k4_t8", 12),
        ("v2_l12_k4_t12", 12),
        ("v2_l13_k4_normal", 13),
        ("v2_l13_k4_t8", 13),
    ):
        npz_path = out_root / f"{name}.npz"
        if npz_path.is_file():
            arr = np.load(npz_path)["table_i8"]
            sp = DirectL1Spec(name, name, v_width=2, l_bits=l_bits, bpw=4)
            candidates.append((name, arr, sp))

    summary: Dict[str, Any] = {}
    for name, tbl_np, sp in candidates:
        means, p01s = [], []
        for _tname, w_rot in tensors:
            ev = eval_codebook_on_weights(tbl_np, sp, w_rot, passes=2, device=device)
            means.append(ev["mean_sqnr_db"])
            p01s.append(ev["p01_sqnr_db"])
        summary[name] = {
            "l_bits": sp.l_bits,
            "n_states": sp.n_states,
            "mean_sqnr_db": float(np.mean(means)),
            "p01_sqnr_db": float(np.mean(p01s)),
        }

    base_m = summary["shipped_v2_l12_k4"]["mean_sqnr_db"]
    base_p = summary["shipped_v2_l12_k4"]["p01_sqnr_db"]
    for name, d in summary.items():
        d["delta_mean_db"] = d["mean_sqnr_db"] - base_m
        d["delta_p01_db"] = d["p01_sqnr_db"] - base_p

    report = {
        "mode": "real_slice",
        "model_dir": str(mdir),
        "layers": list(layers),
        "n_tensors": len(tensors),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "results": summary,
    }
    Path(report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(report_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Synthetic Trellis-EM codebook trainer for Direct-L1 v2 (L=13 & Student-t).")
    ap.add_argument(
        "--out-dir",
        default="/Users/inference/hive-exl3-data/runs/2026-12-08-dl1-t4a-synth",
        help="Directory for synthetic .npz artifacts and JSON report",
    )
    ap.add_argument("--synthetic-only", action="store_true", help="Run 100% synthetic training & evaluation")
    ap.add_argument(
        "--real-slice",
        default=None,
        help="Optional owner-approved real-model L00/15/39 slice path (requires explicit owner 'go')",
    )
    ap.add_argument("--train-rows", type=int, default=512)
    ap.add_argument("--eval-rows", type=int, default=256)
    ap.add_argument("--k-cols", type=int, default=1024)
    ap.add_argument("--em-iters", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    if args.real_slice is not None and not args.synthetic_only:
        rep = run_real_slice_eval(args.real_slice, args.out_dir, device=args.device)
        print(json.dumps(rep, indent=2))
        return 0

    rep = run_synthetic_suite(
        args.out_dir,
        train_rows=args.train_rows,
        eval_rows=args.eval_rows,
        k_cols=args.k_cols,
        em_iters=args.em_iters,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
