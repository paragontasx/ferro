"""Clean-room INT8-QAT + Served-Q4-STE DFlash2 fine-tuning, tap caching, and on-policy hot-vocab builder for HR-NAX.

Pure-stdlib helpers (manifest checks, `quantize_dflash_row_i8_py`, `quantize_dflash_row_mid_riser_q4_py`,
`pack_row_mid_riser_q4_py`, `selector_edge_py`, `selector_score_py`, `build_hot_vocab_from_counts`,
`build_on_policy_hot_vocab`, `verify_dflash2_dir`) import cleanly with zero NumPy/PyTorch
dependencies so offline unit tests run under bare `python3 -I`.

PyTorch functions (`DFlash2TrainModel`, `FrozenHrnaxEmbedAndHead`, `cache_hrnax_dflash_data`,
`train_dflash2_qat`, `export_dflash2_checkpoint`) match `crates/dflash` and
`crates/model-inkling2/src/taps.rs` numerics:
  - Per-row symmetric INT8 (`scale = F16(max_abs / 127.0)` with `2^-24` subnormal floor,
    round half away from zero clamped to `[-127, 127]`) on `fc.weight` and the 9 projections
    per drafter layer (46 tensors total for 5 layers).
  - BF16 on the remaining 35 tensors (norms, conv bases, `hidden_projection`, codebooks).
  - Per-row mid-riser Q4 (`scale = F16(max_abs / 7.5)` with `2^-24` subnormal floor,
    `round_half_away((v / scale) - 0.5)` clamped to `[-8, 7]`) on the served `hot_vocab.json` draft head.
  - Exact BF16 `candidate_selector` edge & softcap score math matching `crates/dflash/src/twin/select.rs`.
  - Exact Inkling 2 Mini tap alignment: `target_layer_ids = [5, 23, 41, 48]` maps to
    0-based visit outputs `[h_v4, h_v22, h_v40]` + post-`final_norm` `h_final`.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
import time
from collections import Counter, OrderedDict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .pack_writer import DTYPE_SIZES, _write_sha256sums, write_safetensors_file
from .quant import decode_f16_le_py, encode_f16_le_py

DFLASH2_TARGET_LAYER_IDS: Tuple[int, ...] = (5, 23, 41, 48)
DFLASH2_TAP_VISITS_0BASED: Tuple[int, ...] = (4, 22, 40)
QWEN4_DFLASH2_TARGET_LAYER_IDS: Tuple[int, ...] = (19, 23, 27, 31, 35)
SUBNORMAL_SCALE_F16_BITS: int = 0x0001
SUBNORMAL_SCALE_F16: float = struct.unpack("<e", struct.pack("<H", SUBNORMAL_SCALE_F16_BITS))[0]

_LAYER_INT8_SUFFIXES: Tuple[str, ...] = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "attention_conv.kernel_projection.weight",
    "mlp_conv.kernel_projection.weight",
)


# ---------------------------------------------------------------------------
# Pure-stdlib helpers & served-numerics oracles
# ---------------------------------------------------------------------------


def is_dflash2_int8_tensor(name: str) -> bool:
    """Return True iff `crates/dflash` quantizes `name` to per-row symmetric INT8 on load."""
    if name == "fc.weight":
        return True
    if name.startswith("layers."):
        parts = name.split(".", 2)
        if len(parts) == 3:
            return parts[2] in _LAYER_INT8_SUFFIXES
    return False


def resolve_dflash2_tap_visits(text_cfg: Mapping[str, Any], target_layer_ids: Sequence[int]) -> Tuple[int, ...]:
    """Map `target_layer_ids` to 0-based post-visit indices `v_idx` before `h_final`.

    Matches `crates/model-inkling2/src/looprun.rs:182-189`: entering visit `tid` (before
    the final post-`final_norm` tap) equals `x_out` after visit `tid - 1`, provided `tid`
    is not a `core_start` loop-reentry visit (`pass_idx > 0`).
    """
    from .inkling2_source import visit_schedule

    sched = visit_schedule(dict(text_cfg))
    total_visits = len(sched)
    if len(target_layer_ids) < 2 or int(target_layer_ids[-1]) != total_visits:
        raise ValueError(
            f"expected final target_layer_id == total_visits ({total_visits}), got {list(target_layer_ids)}"
        )
    lc = text_cfg["loop_config"]
    core_start = int(lc["core_start"])
    out: List[int] = []
    for raw_id in target_layer_ids[:-1]:
        tid = int(raw_id)
        if tid <= 0 or tid >= total_visits:
            raise ValueError(f"tap id {tid} out of range 1..{total_visits - 1}")
        _v, layer, pass_idx = sched[tid]
        if pass_idx is not None and pass_idx > 0 and layer == core_start:
            raise ValueError(f"tap id {tid} lands on core_start loop reentry (needs prelude_x)")
        out.append(tid - 1)
    return tuple(out)


def expected_dflash2_tensors(cfg: Mapping[str, Any]) -> Dict[str, Tuple[int, ...]]:
    """Return exact expected BF16 tensor names and shapes for a `DFlash2DraftModel` config."""
    dc = cfg["dflash_config"]
    h = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    nq = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    inter = int(cfg["intermediate_size"])
    vocab = int(cfg["vocab_size"])
    rank = int(dc["selector_rank"])
    c_grp = int(dc["conv_group_size"])
    c_k = int(dc["conv_kernel_size"])
    n_taps = len(dc["target_layer_ids"])
    if h % c_grp != 0:
        raise ValueError(f"hidden_size={h} not divisible by conv_group_size={c_grp}")
    c_rows = 2 * c_k * (h // c_grp)
    qw = nq * hd
    kvw = nkv * hd

    out: Dict[str, Tuple[int, ...]] = {
        "fc.weight": (h, n_taps * h),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (rank, h),
        "candidate_selector.predecessor_codebook": (vocab, rank),
        "candidate_selector.successor_codebook": (vocab, rank),
    }
    for l in range(n_layers):
        p = f"layers.{l}"
        out[f"{p}.input_layernorm.weight"] = (h,)
        out[f"{p}.post_attention_layernorm.weight"] = (h,)
        out[f"{p}.self_attn.q_proj.weight"] = (qw, h)
        out[f"{p}.self_attn.k_proj.weight"] = (kvw, h)
        out[f"{p}.self_attn.v_proj.weight"] = (kvw, h)
        out[f"{p}.self_attn.o_proj.weight"] = (h, qw)
        out[f"{p}.self_attn.q_norm.weight"] = (hd,)
        out[f"{p}.self_attn.k_norm.weight"] = (hd,)
        out[f"{p}.mlp.gate_proj.weight"] = (inter, h)
        out[f"{p}.mlp.up_proj.weight"] = (inter, h)
        out[f"{p}.mlp.down_proj.weight"] = (h, inter)
        out[f"{p}.attention_conv.base_kernel"] = (2, c_k, h)
        out[f"{p}.attention_conv.kernel_projection.weight"] = (c_rows, h)
        out[f"{p}.mlp_conv.base_kernel"] = (2, c_k, h)
        out[f"{p}.mlp_conv.kernel_projection.weight"] = (c_rows, h)
    return out


def _round_half_away_f32_py(x: float) -> float:
    """Match Rust `f32::round()` (half away from zero) in pure Python."""
    if x >= 0.0:
        return float(math.floor(x + 0.5))
    return float(-math.floor(-x + 0.5))


def _encode_scale_with_subnormal_py(max_abs: float, denom: float) -> float:
    if max_abs == 0.0:
        return 0.0
    raw = max_abs / denom
    scale_q = decode_f16_le_py(encode_f16_le_py([raw]))[0]
    if scale_q == 0.0 or not math.isfinite(scale_q):
        if scale_q == 0.0:
            return SUBNORMAL_SCALE_F16
        return 65504.0
    return scale_q


def quantize_dflash_row_i8_py(row: Sequence[float]) -> Tuple[List[int], float]:
    """Pure-stdlib oracle matching `crates/dflash/src/forward.rs:81-114` (`quantize_row_i8`)."""
    max_abs = max((abs(float(v)) for v in row), default=0.0)
    scale_q = _encode_scale_with_subnormal_py(max_abs, 127.0)
    inv_s = 0.0 if scale_q == 0.0 else 1.0 / scale_q
    qs: List[int] = []
    for v in row:
        q = _round_half_away_f32_py(float(v) * inv_s)
        if q < -127.0:
            q = -127.0
        elif q > 127.0:
            q = 127.0
        qs.append(int(q))
    return qs, scale_q


def quantize_dflash_row_mid_riser_q4_py(row: Sequence[float]) -> Tuple[List[int], float]:
    """Pure-stdlib oracle matching `crates/model-inkling2/src/taps.rs:290-319` (`quantize_row_mid_riser_q4`)."""
    max_abs = max((abs(float(v)) for v in row), default=0.0)
    scale_q = _encode_scale_with_subnormal_py(max_abs, 7.5)
    inv_s = 0.0 if scale_q == 0.0 else 1.0 / scale_q
    qs: List[int] = []
    for v in row:
        if scale_q == 0.0:
            qs.append(0)
            continue
        q = _round_half_away_f32_py((float(v) * inv_s) - 0.5)
        if q < -8.0:
            q = -8.0
        elif q > 7.0:
            q = 7.0
        qs.append(int(q))
    return qs, scale_q


def pack_row_mid_riser_q4_py(row: Sequence[float]) -> Tuple[bytes, bytes]:
    """Pack a single even-length row to `(w_bytes, s_f16_le)` matching `taps.rs:290-319` byte-for-byte."""
    if len(row) % 2 != 0:
        raise ValueError(f"mid-riser Q4 row length must be even, got {len(row)}")
    qs, scale_q = quantize_dflash_row_mid_riser_q4_py(row)
    if scale_q == 0.0:
        s_bytes = struct.pack("<H", 0)
    elif scale_q == SUBNORMAL_SCALE_F16 and max((abs(float(v)) for v in row), default=0.0) > 0.0:
        s_bytes = struct.pack("<H", SUBNORMAL_SCALE_F16_BITS)
    else:
        s_bytes = encode_f16_le_py([scale_q])
    w_out = bytearray(len(qs) // 2)
    for j in range(0, len(qs), 2):
        n0 = (qs[j] + 8) & 0x0F
        n1 = (qs[j + 1] + 8) & 0x0F
        w_out[j // 2] = n0 | (n1 << 4)
    return bytes(w_out), s_bytes


def dequant_row_mid_riser_q4_py(w_bytes: bytes, s_bytes: bytes) -> List[float]:
    """Dequantize packed mid-riser Q4 row matching `crates/dflash/msl/head_q4_hot.metal`."""
    scale_q = decode_f16_le_py(s_bytes)[0]
    out: List[float] = []
    for byte in w_bytes:
        n0 = byte & 0x0F
        n1 = (byte >> 4) & 0x0F
        out.append(0.0 if scale_q == 0.0 else scale_q * (float(n0) - 7.5))
        out.append(0.0 if scale_q == 0.0 else scale_q * (float(n1) - 7.5))
    return out


def round_bf16_py(x: float) -> float:
    """Round an IEEE-754 float32 value to BF16 (round-to-nearest-even) matching `ops::cpu::round(Elem::BF16, x)`."""
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7F800000) == 0x7F800000:
        # Inf or NaN: preserve top 16 bits (quiet NaN if payload non-zero).
        if (u & 0x007FFFFF) != 0:
            u |= 0x00400000
        return struct.unpack("<f", struct.pack("<I", u & 0xFFFF0000))[0]
    lsb = (u >> 16) & 1
    rounded = (u + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def selector_edge_py(pred_row: Sequence[float], hp: Sequence[float], succ_row: Sequence[float]) -> float:
    """Pure-stdlib oracle matching `crates/dflash/src/twin/select.rs:60-69` (`edge`)."""
    if not (len(pred_row) == len(hp) == len(succ_row)):
        raise ValueError("selector_edge_py requires equal-length pred_row, hp, succ_row")
    acc = 0.0
    for a_r, h_r, b_r in zip(pred_row, hp, succ_row):
        # fmul in f32 -> BF16 round -> fmul in f32 -> fadd in f32
        prod = struct.unpack("<f", struct.pack("<f", float(a_r) * float(h_r)))[0]
        wr = round_bf16_py(prod)
        term = struct.unpack("<f", struct.pack("<f", wr * float(b_r)))[0]
        acc = struct.unpack("<f", struct.pack("<f", acc + term))[0]
    return acc


def selector_score_py(
    u: float,
    e: float,
    cap: Optional[float] = 30.0,
    mode: str = "after_correction",
) -> float:
    """Pure-stdlib oracle matching `crates/dflash/src/twin/select.rs:72-84` (`score`)."""
    u_f = struct.unpack("<f", struct.pack("<f", float(u)))[0]
    e_f = struct.unpack("<f", struct.pack("<f", float(e)))[0]

    def _softcap(x: float, c: float) -> float:
        cf = float(c)
        return struct.unpack("<f", struct.pack("<f", cf * math.tanh(float(x) / cf)))[0]

    if cap is None or float(cap) <= 0.0:
        return struct.unpack("<f", struct.pack("<f", u_f + e_f))[0]
    m = str(mode or "after_correction").lower()
    if m == "after_correction":
        s = struct.unpack("<f", struct.pack("<f", u_f + e_f))[0]
        return _softcap(s, float(cap))
    if m == "before_correction":
        cu = _softcap(u_f, float(cap))
        return struct.unpack("<f", struct.pack("<f", cu + e_f))[0]
    raise ValueError(f"unsupported selector softcap mode={mode!r}")


def build_hot_vocab_from_counts(
    counts: Mapping[int, int],
    valid_vocab: int,
    size: int,
    pinned_ids: Iterable[int] = (),
) -> List[int]:
    """Select `size` unique sorted token IDs `< valid_vocab`, pinning `pinned_ids` first."""
    from .build_hot_vocab import select_hot_vocab

    cnt = Counter({int(k): int(v) for k, v in counts.items() if 0 <= int(k) < valid_vocab})
    return select_hot_vocab(cnt, pinned_ids=pinned_ids, size=int(size), valid_vocab=int(valid_vocab))


def build_on_policy_hot_vocab(
    sampled_counts: Mapping[int, float],
    target_prob_mass: Mapping[int, float],
    valid_vocab: int,
    size: int = 65536,
    pinned_ids: Optional[Iterable[int]] = None,
    freq_weight: float = 0.5,
    mass_weight: float = 0.5,
    min_coverage: float = 0.996,
) -> Tuple[List[int], Dict[str, Any]]:
    """Build Stage 1 on-policy `hot_vocab` blending sampled freqs + top-8 target mass & verify coverage."""
    from .build_hot_vocab import (
        combine_on_policy_token_scores,
        default_inkling_pinned_ids,
        select_hot_vocab_weighted,
        verify_hot_vocab_coverage,
    )

    pinned = (
        set(int(t) for t in pinned_ids if 0 <= int(t) < valid_vocab)
        if pinned_ids is not None
        else default_inkling_pinned_ids(valid_vocab=valid_vocab, pin_bytes=True)
    )
    scores = combine_on_policy_token_scores(
        sampled_counts=sampled_counts,
        target_prob_mass=target_prob_mass,
        valid_vocab=valid_vocab,
        freq_weight=freq_weight,
        mass_weight=mass_weight,
    )
    hot = select_hot_vocab_weighted(scores, pinned_ids=pinned, size=int(size), valid_vocab=int(valid_vocab))
    cov = verify_hot_vocab_coverage(
        hot,
        target_prob_mass=target_prob_mass,
        sampled_counts=sampled_counts,
        size=int(size),
        valid_vocab=int(valid_vocab),
        pinned_ids=pinned,
        min_coverage=float(min_coverage),
    )
    return hot, cov


def read_safetensors_header_only(path: str) -> Tuple[int, Dict[str, Any], int]:
    """Parse a `.safetensors` header in pure stdlib -> `(header_len, header_dict, file_size)`."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        if 8 + hdr_len > file_size:
            raise ValueError(f"{path}: header_len {hdr_len} exceeds file_size {file_size}")
        hdr_raw = f.read(hdr_len)
    hdr = json.loads(hdr_raw.decode("utf-8"))
    hdr.pop("__metadata__", None)
    return int(hdr_len), hdr, int(file_size)


def verify_dflash2_dir(drafter_dir: str, require_hot_vocab: bool = False) -> Dict[str, Any]:
    """Verify `<dir>/{config.json,model.safetensors}` and optional `hot_vocab.json`."""
    abs_dir = os.path.abspath(drafter_dir)
    cfg_path = os.path.join(abs_dir, "config.json")
    weights_path = os.path.join(abs_dir, "model.safetensors")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"missing {cfg_path}")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"missing {weights_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    expected = expected_dflash2_tensors(cfg)
    hdr_len, hdr, file_size = read_safetensors_header_only(weights_path)

    missing = sorted(set(expected) - set(hdr))
    extra = sorted(set(hdr) - set(expected))
    shape_mismatches: List[str] = []
    dtype_mismatches: List[str] = []
    max_end = 0
    for name, want_shape in expected.items():
        meta = hdr.get(name)
        if meta is None:
            continue
        if meta.get("dtype") != "BF16":
            dtype_mismatches.append(f"{name}:{meta.get('dtype')}")
        got_shape = tuple(int(x) for x in meta.get("shape", ()))
        if got_shape != want_shape:
            shape_mismatches.append(f"{name}:{got_shape}!={want_shape}")
        off0, off1 = meta.get("data_offsets", [0, 0])
        want_bytes = 2
        for d in want_shape:
            want_bytes *= int(d)
        if int(off1) - int(off0) != want_bytes:
            shape_mismatches.append(f"{name}:bytes={int(off1)-int(off0)}!={want_bytes}")
        if int(off1) > max_end:
            max_end = int(off1)

    hot_vocab_len: Optional[int] = None
    hot_path = os.path.join(abs_dir, "hot_vocab.json")
    if os.path.isfile(hot_path):
        from .build_hot_vocab import verify_hot_vocab

        with open(hot_path, "r", encoding="utf-8") as f:
            hot = json.load(f)
        valid_vocab = int(cfg.get("valid_vocab_size") or cfg.get("vocab_size") or 200058)
        # Allow target unpadded_vocab <= cfg["vocab_size"].
        valid_vocab = min(valid_vocab, int(cfg["vocab_size"]))
        verify_hot_vocab(hot, size=len(hot), valid_vocab=valid_vocab)
        hot_vocab_len = len(hot)
    elif require_hot_vocab:
        raise FileNotFoundError(f"missing required {hot_path}")

    ok = (
        not missing
        and not extra
        and not shape_mismatches
        and not dtype_mismatches
        and (8 + hdr_len + max_end == file_size)
    )
    return {
        "ok": ok,
        "dir": abs_dir,
        "tensor_count": len(hdr),
        "expected_count": len(expected),
        "missing": missing,
        "extra": extra,
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches": dtype_mismatches,
        "file_bytes": file_size,
        "hot_vocab_len": hot_vocab_len,
    }


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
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


# ---------------------------------------------------------------------------
# PyTorch served-numerics quantizers & STE primitives
# ---------------------------------------------------------------------------


def _ste_bf16(x):
    import torch

    x_bf16 = x.to(torch.bfloat16).to(x.dtype)
    return x + (x_bf16 - x).detach()


def _ste_f16(x):
    import torch

    x_f16 = torch.clamp(x, min=-65504.0, max=65504.0).to(torch.float16).to(x.dtype)
    return x + (x_f16 - x).detach()


def _f16_scale_torch(raw_scale, nonzero_mask):
    """Round `raw_scale` to F16, clamping nonzero underflows to `2^-24` (`0x0001`)."""
    import torch

    s_f16 = torch.clamp(raw_scale, max=65504.0).to(torch.float16).to(torch.float32)
    underflow = nonzero_mask & (s_f16 == 0.0)
    return torch.where(underflow, torch.full_like(s_f16, SUBNORMAL_SCALE_F16), s_f16)


def quantize_row_i8_hard(w):
    """Vectorized PyTorch match to `crates/dflash/src/forward.rs:81-114`."""
    import torch

    w_f32 = w.to(torch.bfloat16).to(torch.float32)
    max_abs = w_f32.abs().amax(dim=1, keepdim=True)
    nz = max_abs > 0.0
    raw_scale = torch.where(nz, max_abs / 127.0, torch.zeros_like(max_abs))
    scale_q = _f16_scale_torch(raw_scale, nz)
    inv_s = torch.where(scale_q == 0.0, torch.zeros_like(scale_q), 1.0 / scale_q)
    scaled = w_f32 * inv_s
    q = torch.sign(scaled) * torch.floor(torch.abs(scaled) + 0.5)
    q = torch.clamp(q, -127.0, 127.0)
    return q * scale_q


def quantize_row_i8_ste(w):
    """Per-row symmetric INT8 STE matching `quantize_row_i8_hard` bit-for-bit in forward."""
    w_q = quantize_row_i8_hard(w)
    return w + (w_q - w).detach()


def quantize_row_mid_riser_q4_hard(w):
    """Vectorized PyTorch match to `crates/model-inkling2/src/taps.rs:290-319` (`quantize_row_mid_riser_q4`)."""
    import torch

    w_f32 = w.to(torch.float32)
    max_abs = w_f32.abs().amax(dim=1, keepdim=True)
    nz = max_abs > 0.0
    raw_scale = torch.where(nz, max_abs / 7.5, torch.zeros_like(max_abs))
    scale_q = _f16_scale_torch(raw_scale, nz)
    inv_s = torch.where(scale_q == 0.0, torch.zeros_like(scale_q), 1.0 / scale_q)
    u = (w_f32 * inv_s) - 0.5
    q_round = torch.sign(u) * torch.floor(torch.abs(u) + 0.5)
    q = torch.where(
        scale_q == 0.0,
        torch.zeros_like(w_f32),
        torch.clamp(q_round, -8.0, 7.0),
    )
    return scale_q * (q + 0.5)


def quantize_row_mid_riser_q4_ste(w):
    """Per-row mid-riser Q4 STE matching `crates/model-inkling2/src/taps.rs:290-319` bit-for-bit in forward."""
    w_q = quantize_row_mid_riser_q4_hard(w)
    return w + (w_q - w).detach()


# ---------------------------------------------------------------------------
# Clean-room DFlash2 PyTorch model (`docs/dflash2-notes.md` §3-§4)
# ---------------------------------------------------------------------------


def _rms_norm_torch(x, weight, eps: float):
    import torch

    x_f = x.to(torch.float32)
    inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (x_f * inv) * weight.to(torch.float32)


def _rope_neox_torch(x, positions, rope_theta: float, head_dim: int):
    """Apply NeoX rotate-half RoPE to `[..., n_heads, head_dim]` at integer `positions`."""
    import torch

    half = head_dim // 2
    idx = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = float(rope_theta) ** (-2.0 * idx / float(head_dim))
    ang = positions.to(torch.float64).unsqueeze(-1) * inv_freq
    cos = torch.cos(ang).to(torch.float32).unsqueeze(-2)
    sin = torch.sin(ang).to(torch.float32).unsqueeze(-2)
    x_f = x.to(torch.float32)
    x0 = x_f[..., :half]
    x1 = x_f[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)


def _conv2tap_block_torch(x, base_side, delta_side, conv_group_size: int):
    """2-tap grouped causal conv strictly within each block (`docs/dflash2-notes.md` §4.3).

    `x`: `[A, B, H]`, `base_side`: `[2, H]`, `delta_side`: `[A, B, 2, n_groups]`.
    """
    import torch

    a_cnt, b_len, h = x.shape
    c0 = base_side[0].view(1, 1, h) + delta_side[:, :, 0, :].repeat_interleave(conv_group_size, dim=-1)
    c1 = base_side[1].view(1, 1, h) + delta_side[:, :, 1, :].repeat_interleave(conv_group_size, dim=-1)
    x_f = x.to(torch.float32)
    x_prev = torch.cat([torch.zeros((a_cnt, 1, h), device=x.device, dtype=torch.float32), x_f[:, :-1, :]], dim=1)
    return c0 * x_f + c1 * x_prev


def build_dflash2_model_cls():
    """Return `DFlash2TrainModel` nn.Module matching `docs/dflash2-notes.md`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DFlash2TrainModel(nn.Module):
        def __init__(self, cfg: Mapping[str, Any], quant_mode: str = "ste_i8") -> None:
            super().__init__()
            if quant_mode not in ("ste_i8", "hard_i8", "bf16"):
                raise ValueError(f"unsupported quant_mode={quant_mode!r}")
            self.cfg = dict(cfg)
            self.dc = dict(cfg["dflash_config"])
            self.quant_mode = quant_mode
            self.hidden = int(cfg["hidden_size"])
            self.num_layers = int(cfg["num_hidden_layers"])
            self.nq = int(cfg["num_attention_heads"])
            self.nkv = int(cfg["num_key_value_heads"])
            self.head_dim = int(cfg["head_dim"])
            self.inter = int(cfg["intermediate_size"])
            self.vocab_size = int(cfg["vocab_size"])
            self.eps = float(cfg["rms_norm_eps"])
            self.sliding_window = int(cfg["sliding_window"])
            self.is_causal = bool(cfg.get("is_causal", False))
            self.rope_theta = float(
                (cfg.get("rope_parameters") or {}).get("rope_theta")
                or (cfg.get("rope_scaling") or {}).get("rope_theta")
                or cfg.get("rope_theta")
                or 10000.0
            )
            self.block_size = int(self.dc["block_size"])
            self.conv_group_size = int(self.dc["conv_group_size"])
            self.conv_kernel_size = int(self.dc["conv_kernel_size"])
            self.n_groups = self.hidden // self.conv_group_size
            self.selector_rank = int(self.dc["selector_rank"])
            self.selector_top_k = int(self.dc["selector_top_k"])
            self.logit_cap = float(self.dc.get("final_logit_softcapping") or 0.0)
            self.selector_softcap_mode = str(self.dc.get("selector_softcap_mode", "after_correction")).lower()
            self.mask_token_id = int(self.dc["mask_token_id"])
            self.target_layer_ids = tuple(int(x) for x in self.dc["target_layer_ids"])

            specs = expected_dflash2_tensors(cfg)
            self.weights = nn.ParameterDict()
            for name, shape in specs.items():
                pk = self._pkey(name)
                self.weights[pk] = nn.Parameter(torch.zeros(shape, dtype=torch.float32))

        @staticmethod
        def _pkey(name: str) -> str:
            return name.replace(".", "__")

        @staticmethod
        def _orig_name(pk: str) -> str:
            return pk.replace("__", ".")

        @classmethod
        def from_pretrained_dir(cls, drafter_dir: str, device: str = "cpu", quant_mode: str = "ste_i8"):
            from .inkling2_source import SafetensorsStore

            with open(os.path.join(drafter_dir, "config.json"), "r", encoding="utf-8") as f:
                cfg = json.load(f)
            model = cls(cfg, quant_mode=quant_mode)
            dev = torch.device(device)
            model.to(dev)
            with SafetensorsStore(drafter_dir) as store:
                with torch.no_grad():
                    for pk, param in model.weights.items():
                        tname = model._orig_name(pk)
                        arr = store.load_f32_np(tname)
                        param.copy_(torch.from_numpy(arr).to(device=dev, dtype=torch.float32))
            return model

        def _w_proj(self, name: str):
            p = self.weights[self._pkey(name)]
            if self.quant_mode == "bf16" or not is_dflash2_int8_tensor(name):
                return _ste_bf16(p)
            if self.quant_mode == "hard_i8":
                return quantize_row_i8_hard(p)
            return quantize_row_i8_ste(p)

        def _w_vec(self, name: str):
            return _ste_bf16(self.weights[self._pkey(name)])

        def _linear(self, x, name: str):
            return F.linear(x.to(torch.float32), self._w_proj(name))

        def encode_context(self, taps, positions):
            """Encode committed target taps `[T, n_taps * H]` -> per-layer `(K, V)` cache."""
            enc = _rms_norm_torch(self._linear(taps, "fc.weight"), self._w_vec("hidden_norm.weight"), self.eps)
            t_len = int(enc.shape[0])
            kv_list = []
            for l in range(self.num_layers):
                p = f"layers.{l}"
                k = self._linear(enc, f"{p}.self_attn.k_proj.weight").view(t_len, self.nkv, self.head_dim)
                v = self._linear(enc, f"{p}.self_attn.v_proj.weight").view(t_len, self.nkv, self.head_dim)
                k = _rms_norm_torch(k, self._w_vec(f"{p}.self_attn.k_norm.weight"), self.eps)
                k = _rope_neox_torch(k, positions, self.rope_theta, self.head_dim)
                kv_list.append((k, v))
            return kv_list

        def forward_blocks(self, ctx_kv, block_embeds, anchor_positions):
            """Run 5 drafter layers on `[A, B, H]` blocks -> `pred_h [A, B-1, H]` (anchors dropped)."""
            a_cnt, b_len, _h = block_embeds.shape
            dev = block_embeds.device
            offs = torch.arange(b_len, device=dev, dtype=torch.long)
            block_pos = anchor_positions.unsqueeze(1) + offs.unsqueeze(0)  # [A, B]
            t_ctx = int(ctx_kv[0][0].shape[0])
            ctx_pos = torch.arange(t_ctx, device=dev, dtype=torch.long)
            # Key visibility: committed prefix keys strictly before `anchor_pos` within sliding window.
            q_pos = block_pos.unsqueeze(-1)  # [A, B, 1]
            a_pos = anchor_positions.view(a_cnt, 1, 1)
            k_pos = ctx_pos.view(1, 1, t_ctx)
            ctx_ok = (k_pos < a_pos) & ((q_pos - k_pos) < self.sliding_window)  # [A, B, T_ctx]
            if self.is_causal:
                blk_ok = (
                    torch.tril(torch.ones((b_len, b_len), device=dev, dtype=torch.bool))
                    .unsqueeze(0)
                    .expand(a_cnt, b_len, b_len)
                )
            else:
                blk_ok = torch.ones((a_cnt, b_len, b_len), device=dev, dtype=torch.bool)
            attn_mask = torch.cat([ctx_ok, blk_ok], dim=-1)  # [A, B, T_ctx + B]

            x = block_embeds.to(torch.float32)
            group = self.nq // self.nkv
            scale = 1.0 / math.sqrt(float(self.head_dim))

            for l in range(self.num_layers):
                p = f"layers.{l}"
                n1 = _rms_norm_torch(x, self._w_vec(f"{p}.input_layernorm.weight"), self.eps)
                c_attn = self._linear(n1, f"{p}.attention_conv.kernel_projection.weight").view(
                    a_cnt, b_len, 2, self.conv_kernel_size, self.n_groups
                )
                base_attn = self._w_vec(f"{p}.attention_conv.base_kernel")
                a_in = _conv2tap_block_torch(n1, base_attn[0], c_attn[:, :, 0], self.conv_group_size)

                q = self._linear(a_in, f"{p}.self_attn.q_proj.weight").view(a_cnt, b_len, self.nq, self.head_dim)
                k = self._linear(a_in, f"{p}.self_attn.k_proj.weight").view(a_cnt, b_len, self.nkv, self.head_dim)
                v = self._linear(a_in, f"{p}.self_attn.v_proj.weight").view(a_cnt, b_len, self.nkv, self.head_dim)
                q = _rms_norm_torch(q, self._w_vec(f"{p}.self_attn.q_norm.weight"), self.eps)
                k = _rms_norm_torch(k, self._w_vec(f"{p}.self_attn.k_norm.weight"), self.eps)
                q = _rope_neox_torch(q, block_pos, self.rope_theta, self.head_dim)
                k = _rope_neox_torch(k, block_pos, self.rope_theta, self.head_dim)

                k_ctx, v_ctx = ctx_kv[l]
                k_all = torch.cat([k_ctx.unsqueeze(0).expand(a_cnt, t_ctx, self.nkv, self.head_dim), k], dim=1)
                v_all = torch.cat([v_ctx.unsqueeze(0).expand(a_cnt, t_ctx, self.nkv, self.head_dim), v], dim=1)
                k_rep = k_all.repeat_interleave(group, dim=2).permute(0, 2, 1, 3)  # [A, nq, T+B, hd]
                v_rep = v_all.repeat_interleave(group, dim=2).permute(0, 2, 1, 3)
                q_t = q.permute(0, 2, 1, 3)  # [A, nq, B, hd]

                scores = torch.matmul(q_t, k_rep.transpose(-2, -1)) * scale
                scores = scores.masked_fill(~attn_mask.unsqueeze(1), float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                attn_out = torch.matmul(probs, v_rep).permute(0, 2, 1, 3).reshape(a_cnt, b_len, self.nq * self.head_dim)
                o = self._linear(attn_out, f"{p}.self_attn.o_proj.weight")
                h = x + _conv2tap_block_torch(o, base_attn[1], c_attn[:, :, 1], self.conv_group_size)

                n2 = _rms_norm_torch(h, self._w_vec(f"{p}.post_attention_layernorm.weight"), self.eps)
                c_mlp = self._linear(n2, f"{p}.mlp_conv.kernel_projection.weight").view(
                    a_cnt, b_len, 2, self.conv_kernel_size, self.n_groups
                )
                base_mlp = self._w_vec(f"{p}.mlp_conv.base_kernel")
                m_in = _conv2tap_block_torch(n2, base_mlp[0], c_mlp[:, :, 0], self.conv_group_size)
                gate = self._linear(m_in, f"{p}.mlp.gate_proj.weight")
                up = self._linear(m_in, f"{p}.mlp.up_proj.weight")
                m_mid = F.silu(gate) * up
                m_dn = self._linear(m_mid, f"{p}.mlp.down_proj.weight")
                x = h + _conv2tap_block_torch(m_dn, base_mlp[1], c_mlp[:, :, 1], self.conv_group_size)

            fin = _rms_norm_torch(x, self._w_vec("norm.weight"), self.eps)
            return fin[:, 1:, :]  # [A, B - 1, H]

        def score_selector_lattice(self, pred_h, unary_top_vals, unary_top_ids, anchor_ids):
            """Compute `[A, m, K, K]` selector lattice matching `crates/dflash/src/twin/select.rs`.

            - `hp = BF16(hidden_projection(pred_h))`
            - `w_r = BF16(predecessor_codebook[pred][r] * hp[r])`, FP32 dot with `successor_codebook[cand]`
            - `score(u, e)` applies `final_logit_softcapping` per `selector_softcap_mode`
              (`after_correction`, `before_correction`, or uncapped when `logit_cap <= 0`).
            """
            import torch

            a_cnt, m_slots, k_top = unary_top_ids.shape
            hp = _ste_bf16(self._linear(pred_h, "candidate_selector.hidden_projection.weight"))  # [A, m, rank]
            pred_cb = self._w_vec("candidate_selector.predecessor_codebook")
            succ_cb = self._w_vec("candidate_selector.successor_codebook")

            cap = float(self.logit_cap)
            mode = self.selector_softcap_mode
            scores_out = []
            for s in range(m_slots):
                if s == 0:
                    pred_ids = anchor_ids.unsqueeze(1).expand(a_cnt, k_top)
                else:
                    pred_ids = unary_top_ids[:, s - 1, :]
                a_emb = pred_cb[pred_ids]  # [A, K, rank]
                b_emb = succ_cb[unary_top_ids[:, s, :]]  # [A, K, rank]
                ah = _ste_bf16(a_emb * hp[:, s, :].unsqueeze(1))  # [A, K, rank]
                edge = torch.einsum("apr,acr->apc", ah, b_emb)  # [A, K, K]
                u_s = unary_top_vals[:, s, :].unsqueeze(1)
                if cap <= 0.0:
                    sc = u_s + edge
                elif mode == "before_correction":
                    sc = (cap * torch.tanh(u_s / cap)) + edge
                else:
                    sc = cap * torch.tanh((u_s + edge) / cap)
                scores_out.append(sc)
            return torch.stack(scores_out, dim=1)  # [A, m, K, K]

        def greedy_walk_tokens(self, unary_top_ids, lattice_scores):
            """Follow `docs/dflash2-notes.md` §4.10 greedy chain -> `[A, m]` drafted token IDs."""
            import torch

            a_cnt, m_slots, _k, _ = lattice_scores.shape
            drafted = []
            prev_idx = torch.zeros((a_cnt,), device=lattice_scores.device, dtype=torch.long)
            for s in range(m_slots):
                row = lattice_scores[torch.arange(a_cnt, device=lattice_scores.device), s, prev_idx, :]
                c_idx = torch.argmax(row, dim=-1)
                tok = unary_top_ids[torch.arange(a_cnt, device=lattice_scores.device), s, c_idx]
                drafted.append(tok)
                prev_idx = c_idx
            return torch.stack(drafted, dim=1)  # [A, m]

        def export_bf16_entries(self) -> List[Tuple[str, str, Tuple[int, ...], bytes]]:
            """Serialize all 81 parameters to little-endian BF16 safetensors entries."""
            from .inkling2_source import f32_to_bf16_bytes_np

            out: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
            for pk, param in self.weights.items():
                name = self._orig_name(pk)
                arr = param.detach().to(torch.float32).cpu().numpy()
                out.append((name, "BF16", tuple(int(d) for d in arr.shape), f32_to_bf16_bytes_np(arr)))
            return out

    return DFlash2TrainModel


# ---------------------------------------------------------------------------
# Frozen target embed + unembed / HotDraftHead (`taps.rs:276-470`)
# ---------------------------------------------------------------------------


def _detect_pack_model_family(cfg: Mapping[str, Any], tensor_keys: Iterable[str] = ()) -> str:
    qcfg = cfg.get("quantization_config") or {}
    if str(qcfg.get("model_family", "")).lower() == "qwen4":
        return "qwen4"
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
    mt = str(cfg.get("model_type", "")).lower()
    tmt = str((tcfg or {}).get("model_type", "")).lower()
    if "qwen4" in mt or "qwen4" in tmt:
        return "qwen4"
    for k in tensor_keys:
        if k.startswith("model.language_model.") or k.startswith("lm_head."):
            return "qwen4"
    return "inkling2"


class FrozenHrnaxEmbedAndHead:
    """Frozen target embed (+ optional `embed_norm`) + full `unembed`/`lm_head` + Q4 `HotDraftHead`.

    Auto-detects both Inkling 2 Mini (`hrnax-v1..v4`, `model.llm.*` + `embed_norm`) and
    Qwen4-35B-A3B (`hrnax-v6` or BF16, `model.language_model.embed_tokens.*` + `lm_head.*`,
    raw un-normed embedding matching `crates/model-qwen4/src/taps.rs`).
    """

    def __init__(self, pack_dir: str, device: str = "cpu") -> None:
        import torch
        from .calibrate import _load_tensor_native_torch
        from .inkling2_source import SafetensorsStore, load_config
        from .quant import dequant_hrnax_torch

        self.pack_dir = os.path.abspath(pack_dir)
        dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.dev = torch.device(dev_str)
        self.cfg = load_config(self.pack_dir)
        self.tcfg = self.cfg.get("text_config") if isinstance(self.cfg.get("text_config"), dict) else self.cfg
        self.qcfg = self.cfg.get("quantization_config") or {}
        self.eps = float(self.tcfg.get("rms_norm_eps", 1e-6))
        cfg_vocab = self.tcfg.get("vocab_size")
        cfg_valid_vocab = self.tcfg.get("unpadded_vocab_size") or cfg_vocab

        with SafetensorsStore(self.pack_dir) as store:
            keys = set(store.tensors.keys())
            self.model_family = _detect_pack_model_family(self.cfg, keys)
            if self.model_family == "qwen4":
                lm = "model.language_model"
                has_i8 = f"{lm}.embed_tokens.weight_i8" in keys
                self.int8_embed = bool(self.qcfg.get("int8_embed", False) or has_i8)
                if self.int8_embed:
                    self._emb_w = _load_tensor_native_torch(store, f"{lm}.embed_tokens.weight_i8", self.dev)
                    self._emb_s = _load_tensor_native_torch(store, f"{lm}.embed_tokens.scales_f16", self.dev)
                    inferred_v = int(self._emb_w.shape[0])
                else:
                    self._emb_bf16 = _load_tensor_native_torch(
                        store, f"{lm}.embed_tokens.weight", self.dev, as_f32=True
                    )
                    inferred_v = int(self._emb_bf16.shape[0])
                self.vocab_size = int(cfg_vocab or inferred_v)
                self.valid_vocab = int(cfg_valid_vocab or self.vocab_size)
                self._emb_norm = None

                if "lm_head.hrq_w_t8" in keys:
                    self.head_tier = "zipf_t8_t4"
                    self.unembed_su = _load_tensor_native_torch(store, "lm_head.hrq_su", self.dev, as_f32=True)
                    w8 = _load_tensor_native_torch(store, "lm_head.hrq_w_t8", self.dev)
                    s8 = _load_tensor_native_torch(store, "lm_head.hrq_s_t8", self.dev, as_f32=True)
                    w4 = _load_tensor_native_torch(store, "lm_head.hrq_w_t4", self.dev)
                    s4 = _load_tensor_native_torch(store, "lm_head.hrq_s_t4", self.dev, as_f32=True)
                    perm = _load_tensor_native_torch(store, "lm_head.hrq_vocab_perm", self.dev).to(torch.long)
                    d8 = dequant_hrnax_torch(w8, s8, bits=8, block_size=None, dtype=torch.float32)
                    d4 = dequant_hrnax_torch(w4, s4, bits=4, block_size=None, dtype=torch.float32)
                    inv_perm = torch.empty((self.vocab_size,), device=self.dev, dtype=torch.long)
                    inv_perm[perm] = torch.arange(self.vocab_size, device=self.dev, dtype=torch.long)
                    self.head_rot_valid = torch.cat([d8, d4], dim=0).index_select(0, inv_perm[: self.valid_vocab])
                elif "lm_head.hrq_w" in keys:
                    self.head_tier = str(self.qcfg.get("head_tier", "t8"))
                    bits = 4 if self.head_tier == "t4" else 8
                    self.unembed_su = _load_tensor_native_torch(store, "lm_head.hrq_su", self.dev, as_f32=True)
                    wq = _load_tensor_native_torch(store, "lm_head.hrq_w", self.dev)
                    sq = _load_tensor_native_torch(store, "lm_head.hrq_s", self.dev, as_f32=True)
                    dq = dequant_hrnax_torch(wq, sq, bits=bits, block_size=None, dtype=torch.float32)
                    self.head_rot_valid = dq[: self.valid_vocab]
                else:
                    self.head_tier = "bf16"
                    self.unembed_su = None
                    wbf = _load_tensor_native_torch(store, "lm_head.weight", self.dev, as_f32=True)
                    self.head_rot_valid = wbf[: self.valid_vocab]
            else:
                self.vocab_size = int(cfg_vocab)
                self.valid_vocab = int(cfg_valid_vocab)
                self.int8_embed = bool(self.qcfg.get("int8_embed", False))
                self.head_tier = str(self.qcfg.get("head_tier", "t8"))
                if self.int8_embed:
                    self._emb_w = _load_tensor_native_torch(store, "model.llm.embed.hrq_w", self.dev)
                    self._emb_s = _load_tensor_native_torch(store, "model.llm.embed.hrq_s", self.dev)
                else:
                    self._emb_bf16 = _load_tensor_native_torch(
                        store, "model.llm.embed.weight", self.dev, as_f32=True
                    )
                self._emb_norm = _load_tensor_native_torch(
                    store, "model.llm.embed_norm.weight", self.dev, as_f32=True
                )

                self.unembed_su = _load_tensor_native_torch(
                    store, "model.llm.unembed.hrq_su", self.dev, as_f32=True
                )
                if self.head_tier == "zipf_t8_t4":
                    w8 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_w_t8", self.dev)
                    s8 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_s_t8", self.dev, as_f32=True)
                    w4 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_w_t4", self.dev)
                    s4 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_s_t4", self.dev, as_f32=True)
                    perm = _load_tensor_native_torch(store, "model.llm.unembed.hrq_vocab_perm", self.dev).to(
                        torch.long
                    )
                    d8 = dequant_hrnax_torch(w8, s8, bits=8, block_size=None, dtype=torch.float32)
                    d4 = dequant_hrnax_torch(w4, s4, bits=4, block_size=None, dtype=torch.float32)
                    inv_perm = torch.empty((self.vocab_size,), device=self.dev, dtype=torch.long)
                    inv_perm[perm] = torch.arange(self.vocab_size, device=self.dev, dtype=torch.long)
                    self.head_rot_valid = torch.cat([d8, d4], dim=0).index_select(0, inv_perm[: self.valid_vocab])
                else:
                    w8 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_w", self.dev)
                    s8 = _load_tensor_native_torch(store, "model.llm.unembed.hrq_s", self.dev, as_f32=True)
                    d8 = dequant_hrnax_torch(w8, s8, bits=8, block_size=None, dtype=torch.float32)
                    self.head_rot_valid = d8[: self.valid_vocab]

        self._hot_ids: Optional[Any] = None
        self._hot_rows_rot: Optional[Any] = None
        self._hot_q4_rot: Optional[Any] = None
        self._vocab_to_hot: Optional[Any] = None

    def embed_normed(self, token_ids):
        """Return target input embedding (`embed_norm(embed(ids))` for Inkling; raw `embed(ids)` for Qwen4)."""
        import torch
        from .quant import dequant_hrnax_torch

        flat = token_ids.reshape(-1).to(device=self.dev, dtype=torch.long)
        with torch.no_grad():
            if self.int8_embed:
                raw = dequant_hrnax_torch(
                    self._emb_w[flat],
                    self._emb_s[flat],
                    bits=8,
                    block_size=128,
                    dtype=torch.float32,
                )
            else:
                raw = self._emb_bf16[flat]
        out = raw if self._emb_norm is None else _rms_norm_torch(raw, self._emb_norm, self.eps)
        return out.view(*token_ids.shape, -1)

    def head_logits_full(self, h):
        """Uncapped target draft-head logits `[..., valid_vocab]`."""
        from .rotation import full_row_rotate_torch

        flat = h.reshape(-1, h.shape[-1]).to(self.dev)
        if self.unembed_su is not None:
            flat = full_row_rotate_torch(flat * self.unembed_su.unsqueeze(0))
        logits = flat @ self.head_rot_valid.T
        return logits.view(*h.shape[:-1], self.valid_vocab)

    def set_hot_vocab(self, hot_ids: Optional[Sequence[int]]) -> None:
        """Build exact served mid-riser Q4 hot-vocab head matching `taps.rs` (`HotDraftHead` / `Qwen4HotDraftHead`)."""
        import torch

        if hot_ids is None:
            self._hot_ids = None
            self._hot_rows_rot = None
            self._hot_q4_rot = None
            self._vocab_to_hot = None
            return
        ids_list = [int(t) for t in hot_ids]
        ids_t = torch.tensor(ids_list, device=self.dev, dtype=torch.long)
        self._hot_ids = ids_t
        rows_rot = self.head_rot_valid.index_select(0, ids_t)
        self._hot_rows_rot = rows_rot
        self._hot_q4_rot = quantize_row_mid_riser_q4_hard(rows_rot)
        v2h = torch.full((self.valid_vocab,), -1, device=self.dev, dtype=torch.long)
        v2h[ids_t] = torch.arange(len(ids_list), device=self.dev, dtype=torch.long)
        self._vocab_to_hot = v2h

    def map_vocab_to_hot(self, token_ids):
        """Map full-vocab token IDs -> local hot-vocab indices (`-1` when OOV)."""
        if self._vocab_to_hot is None:
            raise RuntimeError("hot_vocab not configured on FrozenHrnaxEmbedAndHead")
        return self._vocab_to_hot[token_ids]

    def head_logits_hot_q4(self, h, use_q4_ste: bool = False, use_f16_ste: bool = False):
        """Served mid-riser Q4 hot-vocab logits -> `(logits [..., hot_n], hot_ids [hot_n])`.

        Matches both Inkling `HotDraftHead` and Qwen4 `Qwen4HotDraftHead` (`hfull_only` -> F16 `x_rot`
        -> `head_q4_hot` for rotated HR-NAX heads, or direct `BF16` -> `head_q4_hot` for plain heads).
        """
        from .rotation import full_row_rotate_torch

        if self._hot_ids is None or self._hot_q4_rot is None or self._hot_rows_rot is None:
            raise RuntimeError("hot_vocab not configured on FrozenHrnaxEmbedAndHead")
        flat = h.reshape(-1, h.shape[-1]).to(self.dev)
        if use_f16_ste:
            flat = _ste_bf16(flat)
        if self.unembed_su is not None:
            h_in = full_row_rotate_torch(flat * self.unembed_su.unsqueeze(0))
            if use_f16_ste:
                h_in = _ste_f16(h_in)
        else:
            h_in = flat
        w_q4 = quantize_row_mid_riser_q4_ste(self._hot_rows_rot) if use_q4_ste else self._hot_q4_rot
        logits = h_in @ w_q4.T
        return logits.view(*h.shape[:-1], int(self._hot_ids.shape[0])), self._hot_ids


# ---------------------------------------------------------------------------
# Stage 1: Cache HR-NAX trunk taps & top-K target logits + hot_vocab counts
# ---------------------------------------------------------------------------


def _load_jsonl_sequences_with_meta(
    tokens_jsonl: str,
    max_seqs: Optional[int] = None,
) -> Tuple[List[List[int]], List[int]]:
    """Load token sequences and optional `prompt_len` metadata from a JSONL corpus."""
    seqs: List[List[int]] = []
    prompt_lens: List[int] = []
    with open(tokens_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, list):
                ids = [int(t) for t in obj]
                plen = 0
            elif isinstance(obj, dict):
                raw_ids = obj.get("input_ids") or obj.get("tokens") or obj.get("token_ids") or []
                ids = [int(t) for t in raw_ids]
                raw_plen = int(obj.get("prompt_len", 0) or 0)
                plen = max(0, min(raw_plen, len(ids)))
            else:
                continue
            if not ids:
                continue
            seqs.append(ids)
            prompt_lens.append(plen)
            if max_seqs is not None and len(seqs) >= int(max_seqs):
                break
    return seqs, prompt_lens


def _open_standalone_ple_reader(
    ple_path: str,
    eos_token_id: int = 248044,
    *,
    vocab_size: int = 248320,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    ngram_vocab_size_base: int = 10_000_000,
    ple_seed: int = 1234,
):
    """Memory-mapped reader for standalone `ple_ngram_q8.safetensors` or `ple_ngram_bf16.safetensors`."""
    import mmap
    import numpy as np
    import torch
    from .qwen4_ple_gather import PleHashParams

    abs_p = os.path.abspath(ple_path)
    fp = open(abs_p, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    hlen = struct.unpack("<Q", mm[:8])[0]
    hdr = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
    data_base = 8 + hlen

    def _slice_np(key: str, np_dtype: Any) -> Any:
        info = hdr[key]
        off0, off1 = info["data_offsets"]
        arr = np.frombuffer(
            mm,
            dtype=np_dtype,
            count=(int(off1) - int(off0)) // np.dtype(np_dtype).itemsize,
            offset=data_base + int(off0),
        )
        return arr.reshape(tuple(int(d) for d in info["shape"]))

    w_info = hdr["weight"]
    w_dtype = str(w_info["dtype"])
    _total_rows, head_dim = int(w_info["shape"][0]), int(w_info["shape"][1])
    if (
        "ngram_heads_vocab_sizes" in hdr
        and "ngram_heads_offsets" in hdr
        and "layer_multipliers" in hdr
    ):
        head_vocab_sizes = tuple(int(x) for x in _slice_np("ngram_heads_vocab_sizes", "<i8").tolist())
        head_offsets = tuple(int(x) for x in _slice_np("ngram_heads_offsets", "<i8").tolist())
        layer_mults = tuple(int(x) for x in _slice_np("layer_multipliers", "<i8").tolist())
        n_gram = max(2, len(layer_mults))
        hpn = max(1, len(head_vocab_sizes) // max(1, n_gram - 1))
        params = PleHashParams(
            ngram_size=n_gram,
            heads_per_ngram=hpn,
            eos_token_id=int(eos_token_id),
            layer_multipliers=layer_mults,
            ngram_heads_vocab_sizes=head_vocab_sizes,
            ngram_heads_offsets=head_offsets,
        )
    else:
        params = PleHashParams.compute(
            vocab_size=int(vocab_size),
            ngram_size=int(ngram_size),
            heads_per_ngram=int(heads_per_ngram),
            ngram_vocab_size_base=int(ngram_vocab_size_base),
            ple_layer_index=0,
            seed=int(ple_seed),
            eos_token_id=int(eos_token_id),
        )
    if w_dtype == "I8":
        w_mm = _slice_np("weight", np.int8)
        s_info = hdr["scales"]
        s_dt = str(s_info["dtype"])
        if s_dt == "F16":
            s_mm = _slice_np("scales", "<f2")
        elif s_dt == "F32":
            s_mm = _slice_np("scales", "<f4")
        else:
            s_mm = _slice_np("scales", "<u2")
        s_kind = s_dt
    elif w_dtype == "BF16":
        w_mm = _slice_np("weight", "<u2")
        s_mm = None
        s_kind = "NONE"
    else:
        mm.close()
        fp.close()
        raise ValueError(f"unsupported standalone PLE weight dtype {w_dtype!r} in {abs_p}")

    class _StandalonePleReader:
        def __init__(self, _fp: Any, _mm: Any, _w_mm: Any, _s_mm: Any) -> None:
            self._fp = _fp
            self._mm = _mm
            self._w_mm = _w_mm
            self._s_mm = _s_mm

        def gather_seq_bf16(self, seq: Sequence[int]) -> Any:
            row_ids = params.hash_sequence(seq)  # [T, H_ple]
            idx = np.asarray(row_ids, dtype=np.int64)
            t_len, n_h = idx.shape
            flat = idx.reshape(-1)
            if w_dtype == "I8":
                q_rows = self._w_mm[flat].astype(np.float32)
                if s_kind == "F16" or s_kind == "F32":
                    sc = self._s_mm[flat].astype(np.float32)[:, None]
                else:
                    sc_u32 = self._s_mm[flat].astype(np.uint32) << 16
                    sc = sc_u32.view(np.float32)[:, None]
                vals = (q_rows * sc).reshape(1, t_len, n_h * head_dim)
                return torch.from_numpy(vals).to(torch.bfloat16)
            u16 = self._w_mm[flat]
            f32 = (u16.astype(np.uint32) << 16).view(np.float32).reshape(1, t_len, n_h * head_dim)
            return torch.from_numpy(f32).to(torch.bfloat16)

        def close(self) -> None:
            self._w_mm = None
            self._s_mm = None
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._fp is not None:
                self._fp.close()
                self._fp = None

    return _StandalonePleReader(fp, mm, w_mm, s_mm)


def cache_qwen4_hrnax_dflash_data(
    pack_dir: str,
    tokens_jsonl: str,
    out_dir: str,
    target_layer_ids: Sequence[int] = QWEN4_DFLASH2_TARGET_LAYER_IDS,
    top_k: int = 32,
    shard_seqs: int = 64,
    max_seqs: Optional[int] = None,
    hot_vocab_sizes: Sequence[int] = (32768, 65536),
    hot_vocab_top_m: int = 8,
    hot_vocab_freq_weight: float = 0.5,
    hot_vocab_mass_weight: float = 0.5,
    min_hot_vocab_coverage: float = 0.996,
    ple_path: Optional[str] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run frozen Qwen4 `hrnax-v6` trunk to cache exact `NextAttnHcMixed` BF16 taps + top-K logits
    and build on-policy Qwen4 `hot_vocab` shortlists (`0..256` + Qwen4 specials pinned).
    """
    import numpy as np
    import torch
    from .build_hot_vocab import default_qwen4_pinned_ids, load_qwen4_tokenizer_special_ids
    from .inkling2_source import f32_to_bf16_bytes_np
    from .qwen4_qad import _make_qwen4_student_class
    from .qwen4_source import next_attn_hc_mixed_layers

    t0 = time.monotonic()
    seqs, prompt_lens = _load_jsonl_sequences_with_meta(tokens_jsonl, max_seqs=max_seqs)
    if not seqs:
        raise ValueError(f"no sequences loaded from {tokens_jsonl}")

    dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    Qwen4HrnaxStudent = _make_qwen4_student_class()
    trunk = Qwen4HrnaxStudent(pack_dir=pack_dir, device=dev_str)
    trunk.eval()

    valid_vocab = int(trunk.cfg.vocab_size)
    tap_layers = next_attn_hc_mixed_layers(tuple(int(x) for x in target_layer_ids))
    k_eff = min(int(top_k), valid_vocab)
    m_mass = max(1, min(int(hot_vocab_top_m), k_eff))

    ple_reader = None
    if ple_path:
        ple_reader = _open_standalone_ple_reader(
            ple_path,
            eos_token_id=int(trunk.cfg.eos_token_id),
            vocab_size=int(trunk.cfg.vocab_size),
            ngram_size=int(trunk.cfg.ple_ngram_size),
            heads_per_ngram=int(trunk.cfg.ple_heads_per_ngram),
            ngram_vocab_size_base=int(trunk.cfg.ple_ngram_vocab_size_base),
            ple_seed=int(trunk.cfg.ple_seed),
        )

    abs_out = os.path.abspath(out_dir)
    os.makedirs(abs_out, exist_ok=True)
    shard_ranges = [
        (i, min(i + shard_seqs, len(seqs)), os.path.join(abs_out, f"shard_{idx:05d}.npz"))
        for idx, i in enumerate(range(0, len(seqs), shard_seqs))
    ]

    sampled_counts: Counter[int] = Counter()
    top_mass_accum: Dict[int, float] = {}
    skipped_shards = 0
    computed_shards = 0
    total_bytes = 0

    def _accumulate_on_policy_stats(
        in_arr: Any,
        top_ids_arr: Any,
        top_logits_f16_arr: Any,
        s_lens: Any,
        p_lens: Any,
    ) -> None:
        off = 0
        for ln, plen in zip(s_lens.tolist(), p_lens.tolist()):
            ln_i = int(ln)
            pl_i = max(0, min(int(plen), ln_i))
            start = (off + pl_i) if (pl_i > 0 and pl_i < ln_i) else off
            end = off + ln_i
            off = end
            if end <= start:
                continue
            for tid in in_arr[start:end].tolist():
                ti = int(tid)
                if 0 <= ti < valid_vocab:
                    sampled_counts[ti] += 1
            sub_ids = top_ids_arr[start:end, :m_mass]
            sub_log = top_logits_f16_arr[start:end, :m_mass].astype(np.float32)
            mx = np.max(sub_log, axis=-1, keepdims=True)
            ex = np.exp(sub_log - mx)
            probs = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)
            flat_ids = sub_ids.reshape(-1)
            flat_p = probs.reshape(-1)
            mask = (flat_ids >= 0) & (flat_ids < valid_vocab)
            if np.any(mask):
                v_ids = flat_ids[mask]
                v_p = flat_p[mask]
                uniq, inv = np.unique(v_ids, return_inverse=True)
                summed = np.bincount(inv, weights=v_p)
                for tid_u, mass_u in zip(uniq.tolist(), summed.tolist()):
                    ti = int(tid_u)
                    top_mass_accum[ti] = top_mass_accum.get(ti, 0.0) + float(mass_u)

    try:
        with torch.no_grad():
            for i0, i1, spath in shard_ranges:
                shard_sub = seqs[i0:i1]
                shard_plens = np.asarray(prompt_lens[i0:i1], dtype=np.int32)
                exp_lens = np.asarray([len(s) for s in shard_sub], dtype=np.int32)
                exp_in = np.asarray([t for s in shard_sub for t in s], dtype=np.int32)
                exp_taps = np.asarray(list(tap_layers), dtype=np.int32)
                if os.path.isfile(spath):
                    try:
                        with np.load(spath) as z:
                            plens_ok = ("prompt_lens" not in z) or np.array_equal(z["prompt_lens"], shard_plens)
                            if (
                                "taps_bf16" in z
                                and "top_ids" in z
                                and "top_logits_f16" in z
                                and np.array_equal(z["tap_visits_0based"], exp_taps)
                                and np.array_equal(z["seq_lens"], exp_lens)
                                and np.array_equal(z["input_ids"], exp_in)
                                and plens_ok
                            ):
                                _accumulate_on_policy_stats(
                                    z["input_ids"], z["top_ids"], z["top_logits_f16"], exp_lens, shard_plens
                                )
                                skipped_shards += 1
                                total_bytes += os.path.getsize(spath)
                                continue
                    except Exception:
                        pass

                taps_chunks = []
                top_ids_chunks = []
                top_logits_chunks = []
                for seq in shard_sub:
                    ids_t = torch.tensor([seq], dtype=torch.long, device=trunk.dev)
                    pb = ple_reader.gather_seq_bf16(seq) if ple_reader is not None else None
                    x_final, taps_dict = trunk.forward_trunk(
                        ids_t,
                        ple_batch=pb,
                        tap_layers=tap_layers,
                        use_checkpoint=False,
                    )
                    # Exact NextAttnHcMixed tap layout: [T, len(tap_layers) * H] BF16.
                    cat_h = torch.cat([taps_dict[l][0] for l in tap_layers], dim=-1)
                    if not torch.isfinite(cat_h).all():
                        raise RuntimeError("non-finite Qwen4 NextAttnHcMixed taps encountered during DFlash2 cache")
                    taps_u16 = np.frombuffer(
                        f32_to_bf16_bytes_np(cat_h.to(torch.float32).cpu().numpy()),
                        dtype=np.uint16,
                    ).reshape(cat_h.shape)
                    taps_chunks.append(taps_u16)

                    xf_2d = x_final[0]
                    n_tok = int(xf_2d.shape[0])
                    for c0 in range(0, n_tok, 256):
                        c1 = min(c0 + 256, n_tok)
                        logits = trunk.project_lm_head(xf_2d[c0:c1])[:, :valid_vocab]
                        if not torch.isfinite(logits).all():
                            raise RuntimeError("non-finite Qwen4 lm_head logits encountered during DFlash2 cache")
                        vals, ids = torch.topk(logits, k=k_eff, dim=-1, largest=True, sorted=True)
                        top_ids_chunks.append(ids.to(torch.int32).cpu().numpy())
                        top_logits_chunks.append(vals.to(torch.float16).cpu().numpy())

                shard_top_ids = np.concatenate(top_ids_chunks, axis=0)
                shard_top_logits = np.concatenate(top_logits_chunks, axis=0)
                _accumulate_on_policy_stats(exp_in, shard_top_ids, shard_top_logits, exp_lens, shard_plens)

                tmp_npz = f"{spath}.tmp.npz"
                np.savez(
                    tmp_npz,
                    taps_bf16=np.concatenate(taps_chunks, axis=0),
                    top_ids=shard_top_ids,
                    top_logits_f16=shard_top_logits,
                    input_ids=exp_in,
                    seq_lens=exp_lens,
                    prompt_lens=shard_plens,
                    tap_visits_0based=exp_taps,
                )
                os.replace(tmp_npz, spath)
                computed_shards += 1
                total_bytes += os.path.getsize(spath)
    finally:
        if ple_reader is not None:
            ple_reader.close()

    from pathlib import Path

    tok_specials = load_qwen4_tokenizer_special_ids(Path(pack_dir))
    hot_files: Dict[str, str] = {}
    hot_coverage: Dict[str, Dict[str, Any]] = {}
    for sz in hot_vocab_sizes:
        sz_i = int(sz)
        pinned = default_qwen4_pinned_ids(
            valid_vocab=valid_vocab,
            tokenizer_special_ids=tok_specials,
            pin_bytes=(valid_vocab > 256 and sz_i > 256),
        )
        if 0 < sz_i <= valid_vocab and sz_i >= len(pinned):
            hot, cov = build_on_policy_hot_vocab(
                sampled_counts=sampled_counts,
                target_prob_mass=top_mass_accum,
                valid_vocab=valid_vocab,
                size=sz_i,
                pinned_ids=pinned,
                freq_weight=hot_vocab_freq_weight,
                mass_weight=hot_vocab_mass_weight,
                min_coverage=min_hot_vocab_coverage,
            )
            hp = os.path.join(abs_out, f"hot_vocab_{sz_i}.json")
            with open(hp, "w", encoding="utf-8") as f:
                json.dump(hot, f)
                f.write("\n")
            hot_files[str(sz_i)] = hp
            hot_coverage[str(sz_i)] = cov

    stats_path = os.path.join(abs_out, "on_policy_token_stats.json")
    _atomic_write_json(
        stats_path,
        {
            "model_family": "qwen4",
            "valid_vocab": valid_vocab,
            "top_m": m_mass,
            "sampled_counts": {str(k): int(v) for k, v in sampled_counts.items()},
            "top8_target_mass": {str(k): float(v) for k, v in top_mass_accum.items()},
        },
    )

    summary = {
        "model_family": "qwen4",
        "tap_mode": "NextAttnHcMixed",
        "out_dir": abs_out,
        "pack_dir": os.path.abspath(pack_dir),
        "ple_path": os.path.abspath(ple_path) if ple_path else None,
        "num_sequences": len(seqs),
        "total_tokens": sum(len(s) for s in seqs),
        "valid_vocab": valid_vocab,
        "top_k": k_eff,
        "hot_vocab_top_m": m_mass,
        "target_layer_ids": list(target_layer_ids),
        "tap_visits_0based": list(tap_layers),
        "tap_final": None,
        "shards": [os.path.basename(sp) for _, _, sp in shard_ranges],
        "computed_shards": computed_shards,
        "skipped_shards": skipped_shards,
        "total_bytes": total_bytes,
        "hot_vocab_files": hot_files,
        "hot_vocab_coverage": hot_coverage,
        "on_policy_token_stats": stats_path,
        "elapsed_sec": time.monotonic() - t0,
    }
    _atomic_write_json(os.path.join(abs_out, "manifest.json"), summary)
    return summary


def cache_hrnax_dflash_data(
    pack_dir: str,
    tokens_jsonl: str,
    out_dir: str,
    target_layer_ids: Sequence[int] = DFLASH2_TARGET_LAYER_IDS,
    top_k: int = 32,
    batch_seqs: int = 8,
    shard_seqs: int = 64,
    max_seqs: Optional[int] = None,
    hot_vocab_sizes: Sequence[int] = (32768, 65536),
    hot_vocab_top_m: int = 8,
    hot_vocab_freq_weight: float = 0.5,
    hot_vocab_mass_weight: float = 0.5,
    min_hot_vocab_coverage: float = 0.996,
    ple_path: Optional[str] = None,
    model_family: str = "auto",
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run frozen HR-NAX trunk (Inkling2 or Qwen4) to cache BF16 taps + top-`K` target logits
    and build on-policy `hot_vocab` shortlists (sampled freq + top-8 target probability mass).
    """
    fam = str(model_family or "auto").lower()
    if fam == "auto":
        cfg_p = os.path.join(os.path.abspath(pack_dir), "config.json")
        if os.path.isfile(cfg_p):
            with open(cfg_p, "r", encoding="utf-8") as cf:
                fam = _detect_pack_model_family(json.load(cf))
        else:
            fam = "inkling2"
    if fam == "qwen4":
        eff_taps = (
            QWEN4_DFLASH2_TARGET_LAYER_IDS
            if tuple(int(x) for x in target_layer_ids) == DFLASH2_TARGET_LAYER_IDS
            else tuple(int(x) for x in target_layer_ids)
        )
        return cache_qwen4_hrnax_dflash_data(
            pack_dir=pack_dir,
            tokens_jsonl=tokens_jsonl,
            out_dir=out_dir,
            target_layer_ids=eff_taps,
            top_k=top_k,
            shard_seqs=shard_seqs,
            max_seqs=max_seqs,
            hot_vocab_sizes=hot_vocab_sizes,
            hot_vocab_top_m=hot_vocab_top_m,
            hot_vocab_freq_weight=hot_vocab_freq_weight,
            hot_vocab_mass_weight=hot_vocab_mass_weight,
            min_hot_vocab_coverage=min_hot_vocab_coverage,
            ple_path=ple_path,
            device=device,
        )
    import numpy as np
    import torch
    from .build_hot_vocab import default_inkling_pinned_ids
    from .inkling2_source import f32_to_bf16_bytes_np
    from .pack_writer import inkling2_zipf_pinned_ids
    from .qad import get_direct_ste_model_cls

    t0 = time.monotonic()
    seqs, prompt_lens = _load_jsonl_sequences_with_meta(tokens_jsonl, max_seqs=max_seqs)
    if not seqs:
        raise ValueError(f"no sequences loaded from {tokens_jsonl}")

    DirectSTEInkling2 = get_direct_ste_model_cls()
    trunk = DirectSTEInkling2(
        base_pack_dir=pack_dir,
        device=device,
        lora_rank_t8=0,
        lora_rank_t4=0,
        train_norms=False,
        train_su=False,
        train_router=False,
        freeze_attn=True,
        freeze_unembed=True,
        freeze_norms=True,
    )
    trunk.eval()

    tc = trunk.tcfg
    valid_vocab = int(tc.get("unpadded_vocab_size") or tc["vocab_size"])
    tap_visits_0 = resolve_dflash2_tap_visits(tc, target_layer_ids)
    k_eff = min(int(top_k), valid_vocab)
    m_mass = max(1, min(int(hot_vocab_top_m), k_eff))

    abs_out = os.path.abspath(out_dir)
    os.makedirs(abs_out, exist_ok=True)
    shard_ranges = [
        (i, min(i + shard_seqs, len(seqs)), os.path.join(abs_out, f"shard_{idx:05d}.npz"))
        for idx, i in enumerate(range(0, len(seqs), shard_seqs))
    ]

    sampled_counts: Counter[int] = Counter()
    top_mass_accum: Dict[int, float] = {}
    skipped_shards = 0
    computed_shards = 0
    total_bytes = 0

    def _accumulate_on_policy_stats(
        in_arr: Any,
        top_ids_arr: Any,
        top_logits_f16_arr: Any,
        s_lens: Any,
        p_lens: Any,
    ) -> None:
        off = 0
        for ln, plen in zip(s_lens.tolist(), p_lens.tolist()):
            ln_i = int(ln)
            pl_i = max(0, min(int(plen), ln_i))
            start = (off + pl_i) if (pl_i > 0 and pl_i < ln_i) else off
            end = off + ln_i
            off = end
            if end <= start:
                continue
            for tid in in_arr[start:end].tolist():
                ti = int(tid)
                if 0 <= ti < valid_vocab:
                    sampled_counts[ti] += 1
            sub_ids = top_ids_arr[start:end, :m_mass]
            sub_log = top_logits_f16_arr[start:end, :m_mass].astype(np.float32)
            mx = np.max(sub_log, axis=-1, keepdims=True)
            ex = np.exp(sub_log - mx)
            probs = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)
            flat_ids = sub_ids.reshape(-1)
            flat_p = probs.reshape(-1)
            mask = (flat_ids >= 0) & (flat_ids < valid_vocab)
            if np.any(mask):
                v_ids = flat_ids[mask]
                v_p = flat_p[mask]
                uniq, inv = np.unique(v_ids, return_inverse=True)
                summed = np.bincount(inv, weights=v_p)
                for tid_u, mass_u in zip(uniq.tolist(), summed.tolist()):
                    ti = int(tid_u)
                    top_mass_accum[ti] = top_mass_accum.get(ti, 0.0) + float(mass_u)

    with torch.no_grad():
        for i0, i1, spath in shard_ranges:
            shard_sub = seqs[i0:i1]
            shard_plens = np.asarray(prompt_lens[i0:i1], dtype=np.int32)
            exp_lens = np.asarray([len(s) for s in shard_sub], dtype=np.int32)
            exp_in = np.asarray([t for s in shard_sub for t in s], dtype=np.int32)
            exp_taps = np.asarray(list(tap_visits_0), dtype=np.int32)
            if os.path.isfile(spath):
                try:
                    with np.load(spath) as z:
                        plens_ok = ("prompt_lens" not in z) or np.array_equal(z["prompt_lens"], shard_plens)
                        if (
                            "taps_bf16" in z
                            and "top_ids" in z
                            and "top_logits_f16" in z
                            and np.array_equal(z["tap_visits_0based"], exp_taps)
                            and np.array_equal(z["seq_lens"], exp_lens)
                            and np.array_equal(z["input_ids"], exp_in)
                            and plens_ok
                        ):
                            _accumulate_on_policy_stats(
                                z["input_ids"], z["top_ids"], z["top_logits_f16"], exp_lens, shard_plens
                            )
                            skipped_shards += 1
                            total_bytes += os.path.getsize(spath)
                            continue
                except Exception:
                    pass

            taps_chunks = []
            top_ids_chunks = []
            top_logits_chunks = []
            for b0 in range(0, len(shard_sub), batch_seqs):
                batch = shard_sub[b0 : b0 + batch_seqs]
                h_rot, h_final, taps_dict = trunk.forward_unembed_rot_batch(
                    batch,
                    use_checkpoint=False,
                    tap_visits=tap_visits_0,
                    return_hidden=True,
                )
                cat_h = torch.cat([taps_dict[v] for v in tap_visits_0] + [h_final], dim=-1)
                taps_u16 = np.frombuffer(
                    f32_to_bf16_bytes_np(cat_h.to(torch.float32).cpu().numpy()),
                    dtype=np.uint16,
                ).reshape(cat_h.shape)
                taps_chunks.append(taps_u16)

                n_tok = int(h_rot.shape[0])
                for c0 in range(0, n_tok, 256):
                    c1 = min(c0 + 256, n_tok)
                    logits = trunk.project_unembed_chunk(h_rot[c0:c1])[:, :valid_vocab]
                    vals, ids = torch.topk(logits, k=k_eff, dim=-1, largest=True, sorted=True)
                    top_ids_np = ids.to(torch.int32).cpu().numpy()
                    top_ids_chunks.append(top_ids_np)
                    top_logits_chunks.append(vals.to(torch.float16).cpu().numpy())

            shard_top_ids = np.concatenate(top_ids_chunks, axis=0)
            shard_top_logits = np.concatenate(top_logits_chunks, axis=0)
            _accumulate_on_policy_stats(exp_in, shard_top_ids, shard_top_logits, exp_lens, shard_plens)

            tmp_npz = f"{spath}.tmp.npz"
            np.savez(
                tmp_npz,
                taps_bf16=np.concatenate(taps_chunks, axis=0),
                top_ids=shard_top_ids,
                top_logits_f16=shard_top_logits,
                input_ids=exp_in,
                seq_lens=exp_lens,
                prompt_lens=shard_plens,
                tap_visits_0based=exp_taps,
            )
            os.replace(tmp_npz, spath)
            computed_shards += 1
            total_bytes += os.path.getsize(spath)

    # Pin `0..256` byte tokens + all Inkling special tokens `< valid_vocab`.
    pinned = default_inkling_pinned_ids(valid_vocab=valid_vocab, pin_bytes=True)
    if valid_vocab >= 200058:
        pinned.update(tid for tid in inkling2_zipf_pinned_ids(valid_vocab) if 0 <= tid < valid_vocab)
    else:
        for tid in range(max(0, valid_vocab - 8), valid_vocab):
            pinned.add(tid)

    hot_files: Dict[str, str] = {}
    hot_coverage: Dict[str, Dict[str, Any]] = {}
    for sz in hot_vocab_sizes:
        sz_i = int(sz)
        if 0 < sz_i <= valid_vocab and sz_i >= len(pinned):
            hot, cov = build_on_policy_hot_vocab(
                sampled_counts=sampled_counts,
                target_prob_mass=top_mass_accum,
                valid_vocab=valid_vocab,
                size=sz_i,
                pinned_ids=pinned,
                freq_weight=hot_vocab_freq_weight,
                mass_weight=hot_vocab_mass_weight,
                min_coverage=min_hot_vocab_coverage,
            )
            hp = os.path.join(abs_out, f"hot_vocab_{sz_i}.json")
            with open(hp, "w", encoding="utf-8") as f:
                json.dump(hot, f)
                f.write("\n")
            hot_files[str(sz_i)] = hp
            hot_coverage[str(sz_i)] = cov

    stats_path = os.path.join(abs_out, "on_policy_token_stats.json")
    _atomic_write_json(
        stats_path,
        {
            "valid_vocab": valid_vocab,
            "top_m": m_mass,
            "sampled_counts": {str(k): int(v) for k, v in sampled_counts.items()},
            "top8_target_mass": {str(k): float(v) for k, v in top_mass_accum.items()},
        },
    )

    summary = {
        "out_dir": abs_out,
        "pack_dir": os.path.abspath(pack_dir),
        "num_sequences": len(seqs),
        "total_tokens": sum(len(s) for s in seqs),
        "valid_vocab": valid_vocab,
        "top_k": k_eff,
        "hot_vocab_top_m": m_mass,
        "target_layer_ids": list(target_layer_ids),
        "tap_visits_0based": list(tap_visits_0),
        "tap_final": "h_final",
        "shards": [os.path.basename(sp) for _, _, sp in shard_ranges],
        "computed_shards": computed_shards,
        "skipped_shards": skipped_shards,
        "total_bytes": total_bytes,
        "hot_vocab_files": hot_files,
        "hot_vocab_coverage": hot_coverage,
        "on_policy_token_stats": stats_path,
        "elapsed_sec": time.monotonic() - t0,
    }
    _atomic_write_json(os.path.join(abs_out, "manifest.json"), summary)
    return summary


# ---------------------------------------------------------------------------
# Cached dataset reader & multi-anchor block helpers
# ---------------------------------------------------------------------------


class CachedDFlashDataset:
    """Loads sharded Stage-1 `.npz` files into per-sequence index records."""

    def __init__(self, cache_dir: str) -> None:
        import numpy as np

        self.cache_dir = os.path.abspath(cache_dir)
        self.shards = sorted(glob.glob(os.path.join(self.cache_dir, "shard_*.npz")))
        if not self.shards:
            raise FileNotFoundError(f"no shard_*.npz found in {self.cache_dir}")
        self.index: List[Tuple[int, int, int, int]] = []  # (shard_idx, tok_start, tok_end, prompt_len)
        for s_idx, sp in enumerate(self.shards):
            with np.load(sp) as z:
                lens = z["seq_lens"].tolist()
                plens = z["prompt_lens"].tolist() if "prompt_lens" in z else [0] * len(lens)
            off = 0
            for ln, pl in zip(lens, plens):
                ln_i = int(ln)
                pl_i = max(0, min(int(pl), ln_i))
                self.index.append((s_idx, off, off + ln_i, pl_i))
                off += ln_i

    def __len__(self) -> int:
        return len(self.index)

    def load_shard(self, shard_idx: int) -> Dict[str, Any]:
        import numpy as np

        with np.load(self.shards[shard_idx]) as z:
            return {
                "taps_bf16": z["taps_bf16"],
                "top_ids": z["top_ids"],
                "top_logits_f16": z["top_logits_f16"],
                "input_ids": z["input_ids"],
            }


class _ShardLRU:
    """Bounded in-RAM LRU cache for decompressed Stage-1 `.npz` shards."""

    def __init__(self, ds: CachedDFlashDataset, max_cached: int = 32) -> None:
        self.ds = ds
        self.max_cached = max(1, int(max_cached))
        self._cache: OrderedDict[int, Dict[str, Any]] = OrderedDict()

    def get(self, shard_idx: int) -> Dict[str, Any]:
        if shard_idx in self._cache:
            self._cache.move_to_end(shard_idx)
            return self._cache[shard_idx]
        data = self.ds.load_shard(shard_idx)
        self._cache[shard_idx] = data
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)
        return data


def _sample_anchor_starts(
    seq_len: int,
    block_size: int,
    anchors_per_seq: int,
    rng,
    min_pos: int = 1,
) -> List[int]:
    """Sample non-overlapping anchor positions `p` in `[min_pos, seq_len - block_size]`."""
    max_p = seq_len - block_size
    if max_p < 1:
        return []
    start_p = max(1, int(min_pos))
    if start_p > max_p:
        start_p = 1
    candidates = list(range(start_p, max_p + 1, block_size))
    if len(candidates) <= anchors_per_seq:
        return candidates
    chosen = rng.sample(candidates, anchors_per_seq)
    chosen.sort()
    return chosen


def _prepare_seq_tensors(shard_data: Dict[str, Any], t0: int, t1: int, dev):
    import numpy as np
    import torch

    taps_u16 = np.ascontiguousarray(shard_data["taps_bf16"][t0:t1])
    taps = torch.from_numpy(taps_u16.view(np.int16)).view(torch.bfloat16).to(dev)
    input_ids = torch.from_numpy(np.ascontiguousarray(shard_data["input_ids"][t0:t1], dtype=np.int64)).to(dev)
    top_ids = torch.from_numpy(np.ascontiguousarray(shard_data["top_ids"][t0:t1], dtype=np.int64)).to(dev)
    top_logits = torch.from_numpy(np.ascontiguousarray(shard_data["top_logits_f16"][t0:t1])).to(
        device=dev, dtype=torch.float32
    )
    return taps, input_ids, top_ids, top_logits


def _top16_with_forced_target(logits_valid, target_id, top_k: int = 16):
    """Gather top-`K` candidates per row and inject `target_id` if absent and `>= 0` (for `L_sel`)."""
    import torch

    vals, ids = torch.topk(logits_valid, k=top_k, dim=-1, largest=True, sorted=True)
    valid_tgt = target_id >= 0
    has_tgt = (ids == target_id.unsqueeze(-1)).any(dim=-1) | (~valid_tgt)
    if has_tgt.all():
        return vals, ids
    safe_tgt = target_id.clamp_min(0)
    tgt_val = torch.gather(logits_valid, dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
    vals_out = vals.clone()
    ids_out = ids.clone()
    miss = ~has_tgt
    vals_out[miss, -1] = tgt_val[miss]
    ids_out[miss, -1] = safe_tgt[miss]
    return vals_out, ids_out


# ---------------------------------------------------------------------------
# Stage 2: INT8-QAT + Served-Q4-STE training + hard-INT8/Q4 dev acceptance evaluator
# ---------------------------------------------------------------------------


def evaluate_dflash2_dev_acceptance(
    drafter,
    embed_head: FrozenHrnaxEmbedAndHead,
    dev_ds: CachedDFlashDataset,
    hot_vocab_ids: Optional[Sequence[int]] = None,
    anchors_per_seq: int = 8,
    max_seqs: Optional[int] = None,
    completion_only: bool = True,
    max_cached_shards: int = 32,
    branch_reach_thresh: float = 0.05,
    seed: int = 20261130,
) -> Dict[str, Any]:
    """Evaluate simulated greedy `tok/round`, sharpness, and branching rate under served `hard_i8` + Q4."""
    import random
    import torch

    prev_mode = drafter.quant_mode
    drafter.quant_mode = "hard_i8"
    drafter.eval()
    if hot_vocab_ids is not None:
        embed_head.set_hot_vocab(hot_vocab_ids)

    rng = random.Random(seed)
    n_seqs = len(dev_ds) if max_seqs is None else min(int(max_seqs), len(dev_ds))
    block_size = drafter.block_size
    m_slots = block_size - 1
    k_top = min(drafter.selector_top_k, embed_head.valid_vocab)

    total_blocks = 0
    total_accepted = 0
    sum_top1_prob = 0.0
    total_slots = 0
    sum_slot0_top1_prob = 0.0
    branched_blocks = 0
    shard_lru = _ShardLRU(dev_ds, max_cached=max_cached_shards)

    with torch.no_grad():
        for seq_idx in range(n_seqs):
            s_idx, t0, t1, prompt_len = dev_ds.index[seq_idx]
            shard_data = shard_lru.get(s_idx)
            taps, input_ids, top_ids, _top_logits = _prepare_seq_tensors(shard_data, t0, t1, embed_head.dev)
            seq_len = int(input_ids.shape[0])
            min_pos = prompt_len if (completion_only and prompt_len > 0 and seq_len - block_size >= prompt_len) else 1
            anchors = _sample_anchor_starts(seq_len, block_size, anchors_per_seq, rng, min_pos=min_pos)
            if not anchors:
                continue

            pos = torch.arange(seq_len, device=embed_head.dev, dtype=torch.long)
            ctx_kv = drafter.encode_context(taps, pos)
            anc_t = torch.tensor(anchors, device=embed_head.dev, dtype=torch.long)
            a_cnt = len(anchors)

            anchor_tok_ids = input_ids[anc_t]
            blk_toks = torch.full((a_cnt, block_size), drafter.mask_token_id, device=embed_head.dev, dtype=torch.long)
            blk_toks[:, 0] = anchor_tok_ids
            blk_emb = embed_head.embed_normed(blk_toks)
            pred_h = drafter.forward_blocks(ctx_kv, blk_emb, anc_t)  # [A, m, H]

            if hot_vocab_ids is not None:
                logits_hot, hot_map = embed_head.head_logits_hot_q4(pred_h)
                vals, local_ids = torch.topk(logits_hot, k=min(k_top, int(hot_map.shape[0])), dim=-1)
                top_cand_ids = hot_map[local_ids]
            else:
                logits_full = embed_head.head_logits_full(pred_h)
                vals, top_cand_ids = torch.topk(logits_full, k=k_top, dim=-1)

            lat = drafter.score_selector_lattice(pred_h, vals, top_cand_ids, anchor_tok_ids)
            drafted = drafter.greedy_walk_tokens(top_cand_ids, lat)  # [A, m]

            # Track selector lattice sharpness & `tree.rs` sibling-branch pressure along greedy spine.
            row_idx = torch.zeros((a_cnt,), device=embed_head.dev, dtype=torch.long)
            batch_ar = torch.arange(a_cnt, device=embed_head.dev)
            cum_reach = torch.ones((a_cnt,), device=embed_head.dev, dtype=torch.float32)
            max_alt_reach = torch.zeros((a_cnt,), device=embed_head.dev, dtype=torch.float32)
            for s in range(m_slots):
                row_scores = lat[batch_ar, s, row_idx, :]  # [A, K]
                probs = torch.softmax(row_scores, dim=-1)
                c_idx = torch.argmax(row_scores, dim=-1)
                if probs.shape[-1] >= 2:
                    top2_p = torch.topk(probs, k=2, dim=-1).values
                    max_p = top2_p[:, 0]
                    alt_p = top2_p[:, 1]
                else:
                    max_p = probs[:, 0]
                    alt_p = torch.zeros_like(max_p)
                max_alt_reach = torch.maximum(max_alt_reach, cum_reach * alt_p)
                cum_reach = cum_reach * max_p
                sum_top1_prob += float(max_p.sum().item())
                total_slots += a_cnt
                if s == 0:
                    sum_slot0_top1_prob += float(max_p.sum().item())
                row_idx = c_idx
            branched_blocks += int((max_alt_reach >= float(branch_reach_thresh)).sum().item())

            target_argmax = torch.stack([top_ids[anc_t + s, 0] for s in range(m_slots)], dim=1)  # [A, m]
            matches = drafted == target_argmax
            acc = torch.zeros((a_cnt,), device=embed_head.dev, dtype=torch.long)
            alive = torch.ones((a_cnt,), device=embed_head.dev, dtype=torch.bool)
            for s in range(m_slots):
                alive = alive & matches[:, s]
                acc = acc + alive.to(torch.long)
            total_blocks += a_cnt
            total_accepted += int(acc.sum().item())

    drafter.quant_mode = prev_mode
    mean_acc = (float(total_accepted) / float(total_blocks)) if total_blocks > 0 else 0.0
    mean_top1 = (sum_top1_prob / float(total_slots)) if total_slots > 0 else 0.0
    mean_slot0_top1 = (sum_slot0_top1_prob / float(total_blocks)) if total_blocks > 0 else 0.0
    est_branch_rate = (float(branched_blocks) / float(total_blocks)) if total_blocks > 0 else 0.0
    return {
        "blocks": total_blocks,
        "mean_accepted_drafts": mean_acc,
        "mean_tok_per_round": 1.0 + mean_acc,
        "mean_top1_prob": mean_top1,
        "mean_slot0_top1_prob": mean_slot0_top1,
        "est_branch_rate": est_branch_rate,
        "hot_vocab_size": len(hot_vocab_ids) if hot_vocab_ids is not None else None,
    }


def _dflash_block_loss(
    drafter,
    embed_head: FrozenHrnaxEmbedAndHead,
    taps,
    input_ids,
    top_ids,
    top_logits,
    anchors: Sequence[int],
    sel_weight: float = 0.25,
    cal_weight: float = 0.0,
    kl_weight: float = 0.7,
    ce_weight: float = 0.3,
    slot_decay: float = 0.85,
    kl_temp: float = 1.0,
    use_hot_q4_head: bool = False,
    branch_cal_weight: float = 0.0,
    branch_conf_thresh: float = 0.70,
):
    import torch
    import torch.nn.functional as F

    dev = embed_head.dev
    seq_len = int(input_ids.shape[0])
    pos = torch.arange(seq_len, device=dev, dtype=torch.long)
    ctx_kv = drafter.encode_context(taps, pos)

    anc_t = torch.tensor(list(anchors), device=dev, dtype=torch.long)
    a_cnt = len(anchors)
    block_size = drafter.block_size
    m_slots = block_size - 1

    anchor_tok_ids = input_ids[anc_t]
    blk_toks = torch.full((a_cnt, block_size), drafter.mask_token_id, device=dev, dtype=torch.long)
    blk_toks[:, 0] = anchor_tok_ids
    blk_emb = embed_head.embed_normed(blk_toks)

    pred_h = drafter.forward_blocks(ctx_kv, blk_emb, anc_t)  # [A, m, H]

    # Target slots `s = 0..m-1` correspond to target predictions at `anc_t + s`.
    tgt_top_ids = torch.stack([top_ids[anc_t + s] for s in range(m_slots)], dim=1)  # [A, m, K_t]
    tgt_top_logits = torch.stack([top_logits[anc_t + s] for s in range(m_slots)], dim=1)
    t_scale = max(1e-4, float(kl_temp))
    tgt_probs_t = torch.softmax(tgt_top_logits / t_scale, dim=-1)
    tgt_argmax = tgt_top_ids[:, :, 0]  # [A, m]

    slot_weights = torch.tensor(
        [slot_decay ** s for s in range(m_slots)], device=dev, dtype=torch.float32
    ).unsqueeze(0)  # [1, m]
    norm_w = slot_weights / slot_weights.sum()

    if use_hot_q4_head:
        logits_head, hot_map = embed_head.head_logits_hot_q4(pred_h, use_q4_ste=True, use_f16_ste=True)
        log_q_t = F.log_softmax(logits_head / t_scale, dim=-1)
        log_q_1 = log_q_t if abs(t_scale - 1.0) < 1e-6 else F.log_softmax(logits_head, dim=-1)

        mapped_top = embed_head.map_vocab_to_hot(tgt_top_ids)  # [A, m, K_t], -1 when OOV
        in_hot = mapped_top >= 0
        tgt_p_hot = tgt_probs_t * in_hot.to(tgt_probs_t.dtype)
        mass_in_hot = tgt_p_hot.sum(dim=-1, keepdim=True)
        valid_kl = (mass_in_hot.squeeze(-1) > 1e-8).to(torch.float32)
        tgt_p_norm = tgt_p_hot / mass_in_hot.clamp_min(1e-8)
        q_top = torch.gather(log_q_t, dim=-1, index=mapped_top.clamp_min(0))
        kl_slot = (t_scale * t_scale) * (
            -(tgt_p_norm * (q_top - torch.log(tgt_p_norm.clamp_min(1e-12)))).sum(dim=-1)
        ) * valid_kl

        arg_hot = mapped_top[:, :, 0]
        arg_valid = (arg_hot >= 0).to(torch.float32)
        ce_slot = (
            -torch.gather(log_q_1, dim=-1, index=arg_hot.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        ) * arg_valid
        l_head = ((float(kl_weight) * kl_slot + float(ce_weight) * ce_slot) * norm_w).sum() / float(a_cnt)

        k_sel = min(drafter.selector_top_k, int(hot_map.shape[0]))
        cand_vals, local_cand_ids = _top16_with_forced_target(
            logits_head.reshape(a_cnt * m_slots, -1),
            arg_hot.reshape(-1),
            top_k=k_sel,
        )
        cand_vals = cand_vals.view(a_cnt, m_slots, k_sel)
        cand_ids = hot_map[local_cand_ids.view(a_cnt, m_slots, k_sel)]
        log_q_all = log_q_1
        pred_argmax_global = hot_map[log_q_1.argmax(dim=-1)]
    else:
        logits_head = embed_head.head_logits_full(pred_h)  # [A, m, valid_vocab]
        log_q_t = F.log_softmax(logits_head / t_scale, dim=-1)
        log_q_1 = log_q_t if abs(t_scale - 1.0) < 1e-6 else F.log_softmax(logits_head, dim=-1)
        q_top = torch.gather(log_q_t, dim=-1, index=tgt_top_ids)
        kl_slot = (t_scale * t_scale) * (
            -(tgt_probs_t * (q_top - torch.log(tgt_probs_t.clamp_min(1e-12)))).sum(dim=-1)
        )
        ce_slot = -torch.gather(log_q_1, dim=-1, index=tgt_argmax.unsqueeze(-1)).squeeze(-1)
        l_head = ((float(kl_weight) * kl_slot + float(ce_weight) * ce_slot) * norm_w).sum() / float(a_cnt)

        k_sel = min(drafter.selector_top_k, embed_head.valid_vocab)
        cand_vals, cand_ids = _top16_with_forced_target(
            logits_head.reshape(a_cnt * m_slots, -1),
            tgt_argmax.reshape(-1),
            top_k=k_sel,
        )
        cand_vals = cand_vals.view(a_cnt, m_slots, k_sel)
        cand_ids = cand_ids.view(a_cnt, m_slots, k_sel)
        log_q_all = log_q_1
        pred_argmax_global = log_q_1.argmax(dim=-1)

    lat = drafter.score_selector_lattice(pred_h, cand_vals, cand_ids, anchor_tok_ids)  # [A, m, K, K]

    batch_ar = torch.arange(a_cnt, device=dev)
    l_sel = logits_head.new_zeros(())
    l_branch = logits_head.new_zeros(())
    use_branch = float(branch_cal_weight) > 0.0

    for s in range(m_slots):
        if s == 0:
            row_idx = torch.zeros((a_cnt,), device=dev, dtype=torch.long)
        else:
            prev_eq = cand_ids[:, s - 1, :] == tgt_argmax[:, s - 1].unsqueeze(-1)
            row_idx = torch.argmax(prev_eq.to(torch.long), dim=-1)
        row_scores = lat[batch_ar, s, row_idx, :]  # [A, K]
        cur_eq = cand_ids[:, s, :] == tgt_argmax[:, s].unsqueeze(-1)
        has_cur = cur_eq.any(dim=-1)
        tgt_col = torch.argmax(cur_eq.to(torch.long), dim=-1)

        slot_w = float(norm_w[0, s].item())
        if has_cur.any():
            ce_row = F.cross_entropy(row_scores, tgt_col, reduction="none")
            mask_f = has_cur.to(torch.float32)
            l_sel = l_sel + (slot_w * (ce_row * mask_f).sum() / mask_f.sum().clamp_min(1.0))

        if use_branch:
            q_sel_log = F.log_softmax(row_scores, dim=-1)
            q_sel = torch.exp(q_sel_log)
            # (a) One-sided sharpness hinge on confident blocks so they stay on `v8` instead of spilling to `v16`.
            p_tgt_1 = tgt_probs_t[:, s, 0]
            q_sel_tgt = torch.gather(q_sel, dim=-1, index=tgt_col.unsqueeze(-1)).squeeze(-1)
            conf_mask = ((p_tgt_1 >= float(branch_conf_thresh)) & has_cur).to(torch.float32)
            l_sharp = (torch.relu(p_tgt_1 - q_sel_tgt).pow(2) * conf_mask).sum() / conf_mask.sum().clamp_min(1.0)

            # (b) Selector-row forward KL to target top-K mass projected onto the K selector candidates.
            eq_mat = cand_ids[:, s, :].unsqueeze(-1) == tgt_top_ids[:, s, :].unsqueeze(1)  # [A, K, K_t]
            p_cand_raw = (eq_mat.to(tgt_probs_t.dtype) * tgt_probs_t[:, s, :].unsqueeze(1)).sum(dim=-1)  # [A, K]
            p_cand_sum = p_cand_raw.sum(dim=-1, keepdim=True)
            valid_b = (p_cand_sum.squeeze(-1) > 1e-8).to(torch.float32)
            p_cand = p_cand_raw / p_cand_sum.clamp_min(1e-8)
            kl_b = -(p_cand * (q_sel_log - torch.log(p_cand.clamp_min(1e-12)))).sum(dim=-1)
            l_sel_kl = (kl_b * valid_b).sum() / valid_b.sum().clamp_min(1.0)

            l_branch = l_branch + (slot_w * (0.5 * l_sharp + 0.5 * l_sel_kl))

    if float(cal_weight) > 0.0:
        max_log_p = log_q_all.max(dim=-1).values
        p1 = torch.exp(max_log_p).clamp(1e-6, 1.0 - 1e-6)
        hit = (pred_argmax_global == tgt_argmax).to(torch.float32)
        bce = F.binary_cross_entropy(p1, hit, reduction="none")
        l_cal = (bce * norm_w).sum() / float(a_cnt)
    else:
        l_cal = logits_head.new_zeros(())

    total = l_head + float(sel_weight) * l_sel + float(cal_weight) * l_cal + float(branch_cal_weight) * l_branch
    return (
        total,
        float(l_head.detach().item()),
        float(l_sel.detach().item()),
        float(l_cal.detach().item()),
        float(l_branch.detach().item()),
    )


def train_dflash2_qat(
    target_pack_dir: str,
    init_drafter_dir: str,
    train_cache_dir: str,
    out_dir: str,
    dev_cache_dir: Optional[str] = None,
    hot_vocab_path: Optional[str] = None,
    steps: Optional[int] = None,
    epochs: float = 1.0,
    anchors_per_seq: int = 16,
    grad_accum_seqs: int = 8,
    lr: float = 1e-5,
    warmup_steps: Optional[int] = None,
    weight_decay: float = 0.01,
    ema_decay: float = 0.995,
    sel_weight: float = 0.25,
    cal_weight: float = 0.0,
    branch_cal_weight: float = 0.0,
    branch_conf_thresh: float = 0.70,
    kl_weight: float = 0.7,
    ce_weight: float = 0.3,
    kl_temp: float = 1.0,
    init_l2: float = 0.0,
    train_head_mode: str = "auto",
    completion_only: bool = True,
    max_cached_shards: int = 32,
    eval_every_steps: int = 100,
    save_every_steps: int = 100,
    save_milestone_steps: Sequence[int] = (),
    mirror_dir: Optional[str] = None,
    seed: int = 20261130,
    device: str = "cuda",
    json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Fine-tune all 81 DFlash2 parameters under served per-row INT8-STE + optional Q4-STE draft head."""
    import random
    import torch

    t0 = time.monotonic()
    mode_norm = str(train_head_mode or "auto").lower()
    if mode_norm not in ("auto", "hot_q4", "full"):
        raise ValueError(f"unsupported train_head_mode={train_head_mode!r}")

    torch.manual_seed(int(seed))
    rng = random.Random(int(seed))

    abs_out = os.path.abspath(out_dir)
    os.makedirs(abs_out, exist_ok=True)
    if mirror_dir:
        os.makedirs(os.path.abspath(mirror_dir), exist_ok=True)

    embed_head = FrozenHrnaxEmbedAndHead(target_pack_dir, device=device)
    DFlash2TrainModel = build_dflash2_model_cls()
    drafter = DFlash2TrainModel.from_pretrained_dir(init_drafter_dir, device=str(embed_head.dev), quant_mode="ste_i8")

    train_ds = CachedDFlashDataset(train_cache_dir)
    dev_ds = CachedDFlashDataset(dev_cache_dir) if dev_cache_dir else None

    hot_ids: Optional[List[int]] = None
    if hot_vocab_path:
        with open(hot_vocab_path, "r", encoding="utf-8") as f:
            hot_ids = [int(x) for x in json.load(f)]
        embed_head.set_hot_vocab(hot_ids)

    if mode_norm == "hot_q4":
        if hot_ids is None:
            raise ValueError("train_head_mode='hot_q4' requires --hot-vocab")
        use_hot_q4_head = True
    elif mode_norm == "auto":
        use_hot_q4_head = hot_ids is not None
    else:
        use_hot_q4_head = False

    # Baseline stock eval before step 0.
    baseline_eval = (
        evaluate_dflash2_dev_acceptance(
            drafter,
            embed_head,
            dev_ds,
            hot_vocab_ids=hot_ids,
            completion_only=completion_only,
            max_cached_shards=max_cached_shards,
            seed=seed,
        )
        if dev_ds is not None
        else None
    )

    total_steps = (
        int(steps)
        if steps is not None
        else max(1, int(math.ceil((len(train_ds) * float(epochs)) / float(max(grad_accum_seqs, 1)))))
    )
    opt = torch.optim.AdamW(drafter.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    eff_warmup = (
        max(1, min(int(warmup_steps), total_steps))
        if warmup_steps is not None
        else max(1, int(0.05 * total_steps))
    )
    ema_state: Dict[str, Any] = {k: v.detach().clone() for k, v in drafter.state_dict().items()}
    init_params: Optional[Dict[str, Any]] = (
        {k: p.detach().clone() for k, p in drafter.named_parameters()}
        if float(init_l2) > 0.0
        else None
    )

    def _lr_mult(st: int) -> float:
        if st < eff_warmup:
            return float(st + 1) / float(eff_warmup)
        prog = float(st - eff_warmup) / float(max(1, total_steps - eff_warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    order = list(range(len(train_ds)))
    rng.shuffle(order)
    cursor = 0
    shard_lru = _ShardLRU(train_ds, max_cached=max_cached_shards)
    history: List[Dict[str, Any]] = []
    best_tok_r = float(baseline_eval["mean_tok_per_round"]) if baseline_eval is not None else -1.0
    best_loss = float("inf")
    best_path = os.path.join(abs_out, "best_dflash2_state.pt")
    torch.save({"ema": ema_state, "step": 0, "cfg": drafter.cfg, "dev_eval": baseline_eval}, best_path)
    milestone_set = {int(s) for s in save_milestone_steps if int(s) > 0}
    milestone_paths: Dict[str, str] = {}

    for step in range(1, total_steps + 1):
        drafter.train()
        opt.zero_grad(set_to_none=True)
        mult = _lr_mult(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = float(lr) * mult

        acc_loss = 0.0
        acc_head = 0.0
        acc_sel = 0.0
        acc_cal = 0.0
        acc_branch = 0.0
        used = 0
        tries = 0
        while used < grad_accum_seqs and tries < grad_accum_seqs * 3:
            tries += 1
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            seq_idx = order[cursor]
            cursor += 1
            s_idx, tok0, tok1, prompt_len = train_ds.index[seq_idx]
            shard_data = shard_lru.get(s_idx)
            taps, input_ids, top_ids, top_logits = _prepare_seq_tensors(
                shard_data, tok0, tok1, embed_head.dev
            )
            seq_len = int(input_ids.shape[0])
            min_pos = (
                prompt_len
                if (completion_only and prompt_len > 0 and seq_len - drafter.block_size >= prompt_len)
                else 1
            )
            anchors = _sample_anchor_starts(seq_len, drafter.block_size, anchors_per_seq, rng, min_pos=min_pos)
            if not anchors:
                continue
            loss, lh, ls, lc, lb = _dflash_block_loss(
                drafter,
                embed_head,
                taps,
                input_ids,
                top_ids,
                top_logits,
                anchors,
                sel_weight=sel_weight,
                cal_weight=cal_weight,
                kl_weight=kl_weight,
                ce_weight=ce_weight,
                kl_temp=kl_temp,
                use_hot_q4_head=use_hot_q4_head,
                branch_cal_weight=branch_cal_weight,
                branch_conf_thresh=branch_conf_thresh,
            )
            (loss / float(grad_accum_seqs)).backward()
            acc_loss += float(loss.detach().item())
            acc_head += lh
            acc_sel += ls
            acc_cal += lc
            acc_branch += lb
            used += 1

        if used > 0:
            l2_val = 0.0
            if init_params is not None and float(init_l2) > 0.0:
                l2_terms = [(p - init_params[k]).pow(2).mean() for k, p in drafter.named_parameters()]
                l2_reg = 0.5 * float(init_l2) * sum(l2_terms)
                l2_reg.backward()
                l2_val = float(l2_reg.detach().item())
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k, v in drafter.state_dict().items():
                    ema_state[k].mul_(float(ema_decay)).add_(v.detach(), alpha=1.0 - float(ema_decay))
            mean_loss = (acc_loss / float(used)) + l2_val
        else:
            l2_val = 0.0
            mean_loss = float("nan")

        rec: Dict[str, Any] = {
            "step": step,
            "loss": mean_loss,
            "l_head": acc_head / float(max(used, 1)),
            "l_sel": acc_sel / float(max(used, 1)),
            "l_cal": acc_cal / float(max(used, 1)),
            "l_branch": acc_branch / float(max(used, 1)),
            "l_l2": l2_val,
            "lr": float(opt.param_groups[0]["lr"]),
        }

        if dev_ds is not None and (step % eval_every_steps == 0 or step == total_steps):
            live_backup = {k: v.detach().clone() for k, v in drafter.state_dict().items()}
            drafter.load_state_dict(ema_state)
            ev = evaluate_dflash2_dev_acceptance(
                drafter,
                embed_head,
                dev_ds,
                hot_vocab_ids=hot_ids,
                completion_only=completion_only,
                max_cached_shards=max_cached_shards,
                seed=seed,
            )
            rec["dev_eval"] = ev
            if ev["mean_tok_per_round"] >= best_tok_r:
                best_tok_r = float(ev["mean_tok_per_round"])
                torch.save({"ema": ema_state, "step": step, "cfg": drafter.cfg, "dev_eval": ev}, best_path)
            drafter.load_state_dict(live_backup)
        elif dev_ds is None and math.isfinite(mean_loss) and mean_loss <= best_loss:
            best_loss = mean_loss
            torch.save({"ema": ema_state, "step": step, "cfg": drafter.cfg, "loss": mean_loss}, best_path)

        history.append(rec)
        if step in milestone_set:
            if dev_ds is not None and "dev_eval" not in rec:
                live_backup = {k: v.detach().clone() for k, v in drafter.state_dict().items()}
                drafter.load_state_dict(ema_state)
                rec["dev_eval"] = evaluate_dflash2_dev_acceptance(
                    drafter,
                    embed_head,
                    dev_ds,
                    hot_vocab_ids=hot_ids,
                    completion_only=completion_only,
                    max_cached_shards=max_cached_shards,
                    seed=seed,
                )
                drafter.load_state_dict(live_backup)
            m_name = f"step_{step:05d}_dflash2_state.pt"
            m_path = os.path.join(abs_out, m_name)
            torch.save(
                {"ema": ema_state, "step": step, "cfg": drafter.cfg, "dev_eval": rec.get("dev_eval")},
                m_path,
            )
            milestone_paths[str(step)] = m_path
            if mirror_dir:
                shutil.copy2(m_path, os.path.join(os.path.abspath(mirror_dir), m_name))
        if step % save_every_steps == 0 or step == total_steps:
            last_path = os.path.join(abs_out, "last_dflash2_state.pt")
            torch.save({"ema": ema_state, "live": drafter.state_dict(), "step": step}, last_path)
            if mirror_dir:
                shutil.copy2(best_path, os.path.join(os.path.abspath(mirror_dir), "best_dflash2_state.pt"))

    summary = {
        "ok": True,
        "model_family": embed_head.model_family,
        "is_causal": bool(drafter.is_causal),
        "target_pack_dir": os.path.abspath(target_pack_dir),
        "init_drafter_dir": os.path.abspath(init_drafter_dir),
        "out_dir": abs_out,
        "best_checkpoint": best_path,
        "milestone_checkpoints": milestone_paths,
        "total_steps": total_steps,
        "warmup_steps": eff_warmup,
        "train_head_mode": "hot_q4" if use_hot_q4_head else "full",
        "hot_vocab_size": len(hot_ids) if hot_ids is not None else None,
        "kl_temp": float(kl_temp),
        "branch_cal_weight": float(branch_cal_weight),
        "branch_conf_thresh": float(branch_conf_thresh),
        "cal_weight": float(cal_weight),
        "init_l2": float(init_l2),
        "ema_decay": float(ema_decay),
        "baseline_dev_eval": baseline_eval,
        "best_tok_per_round": best_tok_r if dev_ds is not None else None,
        "history": history,
        "elapsed_sec": time.monotonic() - t0,
    }
    _atomic_write_json(os.path.join(abs_out, "train_summary.json"), summary)
    if json_out:
        _atomic_write_json(json_out, summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 3: Bit-exact BF16 export + 0-delta served INT8 parity check
# ---------------------------------------------------------------------------


def export_dflash2_checkpoint(
    checkpoint_path: str,
    init_drafter_dir: str,
    dst_dir: str,
    hot_vocab_path: Optional[str] = None,
    device: str = "cpu",
    json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Export trained EMA DFlash2 checkpoint to `<dst_dir>/{config.json,model.safetensors,hot_vocab.json}`."""
    import torch

    dev_str = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    ckpt = torch.load(checkpoint_path, map_location=dev_str, weights_only=False)
    with open(os.path.join(init_drafter_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    DFlash2TrainModel = build_dflash2_model_cls()
    model_ste = DFlash2TrainModel(cfg, quant_mode="ste_i8").to(dev_str)
    state_dict = ckpt["ema"] if "ema" in ckpt else ckpt
    model_ste.load_state_dict(state_dict, strict=True)
    model_ste.eval()

    abs_dst = os.path.abspath(dst_dir)
    os.makedirs(abs_dst, exist_ok=True)
    shutil.copy2(os.path.join(init_drafter_dir, "config.json"), os.path.join(abs_dst, "config.json"))
    entries = model_ste.export_bf16_entries()
    write_safetensors_file(os.path.join(abs_dst, "model.safetensors"), entries)
    if hot_vocab_path:
        shutil.copy2(hot_vocab_path, os.path.join(abs_dst, "hot_vocab.json"))

    # Verify reloaded BF16 checkpoint under hard_i8 matches STE checkpoint output 0.000000!
    model_reloaded = DFlash2TrainModel.from_pretrained_dir(abs_dst, device=dev_str, quant_mode="hard_i8")
    model_reloaded.eval()
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(42)
        n_taps = len(cfg["dflash_config"]["target_layer_ids"])
        h = int(cfg["hidden_size"])
        b_len = int(cfg["dflash_config"]["block_size"])
        probe_taps = torch.randn((4, n_taps * h), generator=gen, dtype=torch.float32).to(dev_str)
        probe_pos = torch.arange(4, device=dev_str, dtype=torch.long)
        probe_blk = torch.randn((1, b_len, h), generator=gen, dtype=torch.float32).to(dev_str)
        probe_anc = torch.tensor([2], device=dev_str, dtype=torch.long)

        out_ste = model_ste.forward_blocks(model_ste.encode_context(probe_taps, probe_pos), probe_blk, probe_anc)
        out_rel = model_reloaded.forward_blocks(
            model_reloaded.encode_context(probe_taps, probe_pos), probe_blk, probe_anc
        )
        export_max_diff = float((out_ste - out_rel).abs().max().item())

    _write_sha256sums(abs_dst)
    ver = verify_dflash2_dir(abs_dst, require_hot_vocab=bool(hot_vocab_path))
    ver["export_max_abs_delta"] = export_max_diff
    ver["ok"] = bool(ver["ok"] and export_max_diff == 0.0)
    if json_out:
        _atomic_write_json(json_out, ver)
    if not ver["ok"]:
        raise RuntimeError(f"exported DFlash2 verification failed: {ver}")
    return ver


def blend_dflash2_checkpoints(
    shipped_dir: str,
    tuned_dir: str,
    alpha: float,
    dst_dir: str,
    hot_vocab_path: Optional[str] = None,
    json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Linearly blend two verified BF16 DFlash2 checkpoints: `w = shipped + alpha * (tuned - shipped)`.

    Pure NumPy + safetensors (zero PyTorch required). Copies `config.json` and optional `hot_vocab.json`,
    writes `SHA256SUMS.txt`, and verifies the output directory via `verify_dflash2_dir`.
    """
    import numpy as np
    from .inkling2_source import SafetensorsStore, f32_to_bf16_bytes_np

    a = float(alpha)
    if not math.isfinite(a):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    abs_ship = os.path.abspath(shipped_dir)
    abs_tuned = os.path.abspath(tuned_dir)
    abs_dst = os.path.abspath(dst_dir)
    os.makedirs(abs_dst, exist_ok=True)

    with open(os.path.join(abs_ship, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    specs = expected_dflash2_tensors(cfg)
    shutil.copy2(os.path.join(abs_ship, "config.json"), os.path.join(abs_dst, "config.json"))

    entries: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
    with SafetensorsStore(abs_ship) as st_s, SafetensorsStore(abs_tuned) as st_t:
        for name in sorted(specs):
            ws = st_s.load_f32_np(name)
            wt = st_t.load_f32_np(name)
            if ws.shape != wt.shape:
                raise ValueError(f"tensor {name} shape mismatch: shipped={ws.shape} vs tuned={wt.shape}")
            blended = (ws.astype(np.float32) + a * (wt.astype(np.float32) - ws.astype(np.float32))).astype(np.float32)
            entries.append((name, "BF16", tuple(int(d) for d in blended.shape), f32_to_bf16_bytes_np(blended)))

    write_safetensors_file(os.path.join(abs_dst, "model.safetensors"), entries)
    eff_hv = hot_vocab_path
    if eff_hv is None:
        cand_hv = os.path.join(abs_tuned, "hot_vocab.json")
        if os.path.isfile(cand_hv):
            eff_hv = cand_hv
    if eff_hv is not None:
        shutil.copy2(eff_hv, os.path.join(abs_dst, "hot_vocab.json"))
    _write_sha256sums(abs_dst)
    ver = verify_dflash2_dir(abs_dst, require_hot_vocab=bool(eff_hv))
    ver["alpha"] = a
    ver["shipped_dir"] = abs_ship
    ver["tuned_dir"] = abs_tuned
    ver["blended_tensors"] = len(entries)
    if json_out:
        _atomic_write_json(json_out, ver)
    if not ver["ok"]:
        raise RuntimeError(f"blended DFlash2 verification failed: {ver}")
    return ver
