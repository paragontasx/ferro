#!/usr/bin/env python3
"""Phase-0 Colab Pro G4 SSD-diet PLE pre-gatherer for Qwen4-35B-A3B.

Streams ONLY the 11 BF16 PLE shards + shard 33 (`I64` hash buffers) one shard at a time (peak
RAM << 1 GiB), hashes `calib_512 + sealed_256` token IDs using the EXACT SplitMix64 + Miller-Rabin
prime n-gram algorithm from `crates/model-qwen4/src/ple_hash.rs`, and saves BOTH:
  - `ple_bf16.safetensors` (`BF16 [N_tok, total_heads * head_dim]`): exact BF16 gathered Layer-1 PLE
  - `ple_q8.safetensors`   (`BF16 [N_tok, total_heads * head_dim]`): exact symmetric per-row Q8
    (`F16` scale, identical to `qwen4_pack_ple.py`) dequantized back to BF16 for Gate G1 comparison

Once flushed atomically to Google Drive, Colab can safely delete the 38.15 GiB PLE shards BEFORE
downloading the 65.3 GiB text-core shards, keeping peak Colab SSD ~85 GiB / 236 GiB (>115 GiB free).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .qwen4_pack_ple import (
    DTYPE_SIZES,
    PleSourcePlan,
    _f32_to_bf16_u16_scalar,
    _quantize_chunk_q8_numpy,
    _quantize_chunk_q8_python,
    decode_float_chunk_to_f32_numpy,
    decode_float_chunk_to_f32_python,
    discover_ple_sources,
    write_safetensors_file,
)

MASK64 = (1 << 64) - 1
I64_MAX = (1 << 63) - 1
SPLITMIX_GAMMA = 0x9E37_79B9_7F4A_7C15
SPLITMIX_M1 = 0xBF58_476D_1CE4_E5B9
SPLITMIX_M2 = 0x94D0_49BB_1331_11EB
PLE_SEED_PRIME = 10_007


def splitmix64_mix(value: int) -> int:
    """Exact 64-bit SplitMix64 finalizer matching `crates/model-qwen4/src/ple_hash.rs::splitmix64_mix`."""
    z = (value + SPLITMIX_GAMMA) & MASK64
    z = ((z ^ (z >> 30)) * SPLITMIX_M1) & MASK64
    z = ((z ^ (z >> 27)) * SPLITMIX_M2) & MASK64
    return (z ^ (z >> 31)) & MASK64


def is_prime_u64(n: int) -> bool:
    """Deterministic 64-bit Miller-Rabin primality test matching `ple_hash.rs::is_prime_u64`."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450_775, 9_780_504, 1_795_265_022):
        a_mod = a % n
        if a_mod == 0:
            continue
        x = pow(a_mod, d, n)
        if x == 1 or x == n - 1:
            continue
        composite = True
        for _ in range(1, s):
            x = (x * x) % n
            if x == n - 1:
                composite = False
                break
        if composite:
            return False
    return True


def next_primes(base: int, count: int) -> List[int]:
    out: List[int] = []
    cand = max(2, int(base))
    if cand == 2 and count > 0:
        out.append(2)
        cand = 3
    elif cand % 2 == 0:
        cand += 1
    while len(out) < count:
        if is_prime_u64(cand):
            out.append(cand)
        cand += 2
    return out


def _i64_wrap(x: int) -> int:
    u = x & MASK64
    return u - (1 << 64) if u >= (1 << 63) else u


def _rem_euclid_i64(a: int, m: int) -> int:
    """Rust `i64::rem_euclid` (always in `[0, m)` for `m > 0`)."""
    r = a % m
    return r + m if r < 0 else r


def shift_right_ignore_eos(tokens: Sequence[int], ngram_size: int, eos_token_id: int) -> List[List[int]]:
    """Exact EOS-aware right shift matching `ple_hash.rs::shift_right_ignore_eos`."""
    n = len(tokens)
    eos = int(eos_token_id)
    if ngram_size <= 0:
        return []
    shifts: List[List[int]] = [[int(t) for t in tokens]]
    for lag in range(1, ngram_size):
        prev = shifts[lag - 1]
        cur = [eos] * n
        for i in range(1, n):
            if int(tokens[i - 1]) != eos and prev[i - 1] != eos:
                cur[i] = prev[i - 1]
        shifts.append(cur)
    return shifts


@dataclass(frozen=True)
class PleHashParams:
    ngram_size: int
    heads_per_ngram: int
    eos_token_id: int
    layer_multipliers: Tuple[int, ...]
    ngram_heads_vocab_sizes: Tuple[int, ...]
    ngram_heads_offsets: Tuple[int, ...]

    @property
    def total_heads(self) -> int:
        return len(self.ngram_heads_vocab_sizes)

    @property
    def total_rows(self) -> int:
        return max(
            (o + v for o, v in zip(self.ngram_heads_offsets, self.ngram_heads_vocab_sizes)),
            default=0,
        )

    @classmethod
    def compute(
        cls,
        vocab_size: int = 248_320,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 10_000_000,
        ple_layer_index: int = 0,
        seed: int = 1234,
        eos_token_id: int = 248_044,
    ) -> "PleHashParams":
        total_heads = (ngram_size - 1) * heads_per_ngram
        skip = ple_layer_index * total_heads
        need = skip + total_heads
        primes = next_primes(ngram_vocab_size_base, need)[skip:need]
        offsets: List[int] = []
        acc = 0
        for p in primes:
            offsets.append(acc)
            acc += p
        half_bound = max(1, (I64_MAX // max(1, vocab_size)) // 2)
        base_seed = (seed + PLE_SEED_PRIME * ple_layer_index) & MASK64
        multipliers: List[int] = []
        for idx in range(ngram_size):
            val = (base_seed + SPLITMIX_GAMMA * (idx + 1)) & MASK64
            mult = ((2 * (splitmix64_mix(val) % half_bound)) + 1) & MASK64
            multipliers.append(_i64_wrap(mult))
        return cls(
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            eos_token_id=eos_token_id,
            layer_multipliers=tuple(multipliers),
            ngram_heads_vocab_sizes=tuple(primes),
            ngram_heads_offsets=tuple(offsets),
        )

    def hash_sequence(self, token_ids: Sequence[int]) -> List[List[int]]:
        """Return `[len(token_ids)][total_heads]` row indices matching `ple_hash.rs::hash_prefill_vectorized`."""
        shifted = shift_right_ignore_eos(token_ids, self.ngram_size, self.eos_token_id)
        hpn = self.heads_per_ngram
        mults = self.layer_multipliers
        vsizes = self.ngram_heads_vocab_sizes
        offs = self.ngram_heads_offsets
        out: List[List[int]] = []
        for i in range(len(token_ids)):
            row: List[int] = []
            mixed = _i64_wrap(shifted[0][i] * mults[0])
            for order in range(2, self.ngram_size + 1):
                mixed = _i64_wrap(mixed ^ _i64_wrap(shifted[order - 1][i] * mults[order - 1]))
                base_h = (order - 2) * hpn
                for j in range(hpn):
                    h = base_h + j
                    row.append(_rem_euclid_i64(mixed, vsizes[h]) + offs[h])
            out.append(row)
        return out


def _read_i64_buffer(plan: PleSourcePlan, canon: str) -> Optional[Tuple[int, ...]]:
    spec = plan.hash_buffers.get(canon)
    if spec is None:
        return None
    with spec.file_path.open("rb") as fp:
        fp.seek(spec.data_start + spec.entry.begin)
        raw = fp.read(spec.entry.nbytes)
    n = spec.entry.numel
    return struct.unpack(f"<{n}q", raw)


def resolve_ple_hash_params(
    plan: PleSourcePlan,
    vocab_size: int = 248_320,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    ngram_vocab_size_base: int = 10_000_000,
    ple_layer_index: int = 0,
    seed: int = 1234,
    eos_token_id: int = 248_044,
) -> PleHashParams:
    """Prefer source safetensors I64 hash buffers when present; fall back to SplitMix64 compute."""
    mults = _read_i64_buffer(plan, "layer_multipliers")
    vsizes = _read_i64_buffer(plan, "ngram_heads_vocab_sizes")
    offs = _read_i64_buffer(plan, "ngram_heads_offsets")
    if mults is not None and vsizes is not None and offs is not None:
        hpn = len(vsizes) // max(1, len(mults) - 1)
        return PleHashParams(
            ngram_size=len(mults),
            heads_per_ngram=hpn,
            eos_token_id=eos_token_id,
            layer_multipliers=mults,
            ngram_heads_vocab_sizes=vsizes,
            ngram_heads_offsets=offs,
        )
    return PleHashParams.compute(
        vocab_size=vocab_size,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=ngram_vocab_size_base,
        ple_layer_index=ple_layer_index,
        seed=seed,
        eos_token_id=eos_token_id,
    )


def _atomic_write_bytes(path: Path, writer_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=".tmp-", suffix=path.suffix or ".bin", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_str)
    try:
        writer_fn(tmp)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def gather_ple_corpus_from_source(
    ple_source: Path | str,
    sequences: Sequence[Sequence[int]],
    out_dir: Path | str,
    hash_params: Optional[PleHashParams] = None,
    use_numpy: Optional[bool] = None,
) -> Dict[str, Any]:
    """Stream PLE shards one-by-one and gather BOTH BF16 and lossless Q8-dequantized Layer-1 PLE outputs.

    Args:
        ple_source: Directory containing the 11 BF16 PLE shards (+ shard 33) OR a single safetensors file.
        sequences: List of token-ID sequences `[N_seq][L]` (may be ragged; stored flat + `seq_lens`).
        out_dir: Output directory where `ple_bf16.safetensors`, `ple_q8.safetensors`, and `ple_gather_meta.json`
                 are atomically written.
    """
    t0 = time.monotonic()
    plan = discover_ple_sources(Path(ple_source))
    params = hash_params or resolve_ple_hash_params(plan)
    head_dim = plan.head_dim
    total_heads = params.total_heads

    # 1. Hash all tokens across all sequences and deduplicate unique PLE row IDs.
    all_row_ids: List[List[int]] = []
    seq_lens: List[int] = []
    unique_rows: set[int] = set()
    for seq in sequences:
        seq_lens.append(len(seq))
        seq_ids = params.hash_sequence(seq)
        all_row_ids.extend(seq_ids)
        for heads in seq_ids:
            for r in heads:
                if r < 0 or r >= plan.total_rows:
                    raise ValueError(f"PLE hashed row {r} out of bounds [0, {plan.total_rows})")
                unique_rows.add(r)

    n_tok = len(all_row_ids)
    sorted_unique = sorted(unique_rows)

    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None
    want_np = (np is not None) if use_numpy is None else bool(use_numpy)
    if want_np and np is None:
        raise RuntimeError("numpy requested but not installed")

    # 2. Stream ONE PLE shard at a time, reading ONLY needed unique rows -> exact BF16 & Q8 dequant.
    bf16_row_cache: Dict[int, bytes] = {}
    q8_bf16_row_cache: Dict[int, bytes] = {}
    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    max_abs_err = 0.0

    # Partition sorted_unique by shard range [start_row, start_row + rows).
    u_pos = 0
    u_len = len(sorted_unique)
    for sh in plan.shards:
        sh_end = sh.start_row + sh.rows
        sh_rows: List[int] = []
        while u_pos < u_len and sorted_unique[u_pos] < sh_end:
            r = sorted_unique[u_pos]
            if r >= sh.start_row:
                sh_rows.append(r)
            u_pos += 1
        if not sh_rows:
            continue

        elem_sz = DTYPE_SIZES[sh.entry.dtype]
        row_bytes = head_dim * elem_sz
        raw_parts = bytearray(len(sh_rows) * row_bytes)
        with sh.file_path.open("rb") as fp:
            base_off = sh.data_start + sh.entry.begin
            for idx, global_r in enumerate(sh_rows):
                local_r = global_r - sh.start_row
                fp.seek(base_off + local_r * row_bytes)
                chunk = fp.read(row_bytes)
                if len(chunk) != row_bytes:
                    raise IOError(f"short read on PLE shard {sh.file_path} row {local_r}")
                raw_parts[idx * row_bytes : (idx + 1) * row_bytes] = chunk

        raw_blob = bytes(raw_parts)
        n_rows = len(sh_rows)

        if want_np and np is not None:
            x_f32 = decode_float_chunk_to_f32_numpy(raw_blob, sh.entry.dtype, n_rows, head_dim)
            # Encode exact BF16 bytes.
            if sh.entry.dtype == "BF16":
                bf16_bytes = raw_blob
            else:
                from .qwen4_pack_ple import _f32_array_to_bf16_bytes_numpy

                bf16_bytes = _f32_array_to_bf16_bytes_numpy(x_f32)
            # Quantize to lossless Q8 (F16 scales) using the EXACT qwen4_pack_ple.py kernel!
            q_bytes, sc_bytes, sse, ssr, mae = _quantize_chunk_q8_numpy(
                raw_blob, sh.entry.dtype, n_rows, head_dim, "F16"
            )
            q_i8 = np.frombuffer(q_bytes, dtype=np.int8).reshape(n_rows, head_dim)
            sc_f32 = np.frombuffer(sc_bytes, dtype="<f2").astype(np.float32)
            x_q8_f32 = q_i8.astype(np.float32) * sc_f32[:, None]
            from .qwen4_pack_ple import _f32_array_to_bf16_bytes_numpy

            q8_bf16_bytes = _f32_array_to_bf16_bytes_numpy(x_q8_f32)
        else:
            vals = decode_float_chunk_to_f32_python(raw_blob, sh.entry.dtype, n_rows * head_dim)
            if sh.entry.dtype == "BF16":
                bf16_bytes = raw_blob
            else:
                bf16_bytes = struct.pack(
                    f"<{len(vals)}H", *(_f32_to_bf16_u16_scalar(v) for v in vals)
                )
            q_bytes, sc_bytes, sse, ssr, mae = _quantize_chunk_q8_python(
                raw_blob, sh.entry.dtype, n_rows, head_dim, "F16"
            )
            q_vals = struct.unpack(f"<{n_rows * head_dim}b", q_bytes)
            sc_vals = struct.unpack(f"<{n_rows}e", sc_bytes)
            q8_u16 = [
                _f32_to_bf16_u16_scalar(float(q_vals[r * head_dim + c]) * float(sc_vals[r]))
                for r in range(n_rows)
                for c in range(head_dim)
            ]
            q8_bf16_bytes = struct.pack(f"<{len(q8_u16)}H", *q8_u16)

        sum_sq_err += sse
        sum_sq_ref += ssr
        max_abs_err = max(max_abs_err, mae)
        stride_bf16 = head_dim * 2
        for idx, global_r in enumerate(sh_rows):
            s = idx * stride_bf16
            bf16_row_cache[global_r] = bf16_bytes[s : s + stride_bf16]
            q8_bf16_row_cache[global_r] = q8_bf16_bytes[s : s + stride_bf16]

    # 3. Assemble token-ordered [N_tok, total_heads * head_dim] BF16 tensors and write atomically.
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    embed_dim = total_heads * head_dim
    row_bf16_bytes = head_dim * 2
    out_bf16 = bytearray(n_tok * embed_dim * 2)
    out_q8 = bytearray(n_tok * embed_dim * 2)
    pos = 0
    for heads in all_row_ids:
        for r in heads:
            out_bf16[pos : pos + row_bf16_bytes] = bf16_row_cache[r]
            out_q8[pos : pos + row_bf16_bytes] = q8_bf16_row_cache[r]
            pos += row_bf16_bytes

    seq_lens_bytes = struct.pack(f"<{len(seq_lens)}I", *seq_lens) if seq_lens else b""
    meta = {
        "format": "qwen4_ple_gathered_v1",
        "n_seqs": str(len(seq_lens)),
        "n_tokens": str(n_tok),
        "total_heads": str(total_heads),
        "head_dim": str(head_dim),
        "unique_rows": str(len(sorted_unique)),
    }
    bf16_file = out_path / "ple_bf16.safetensors"
    q8_file = out_path / "ple_q8.safetensors"
    _atomic_write_bytes(
        bf16_file,
        lambda p: write_safetensors_file(
            p,
            [
                ("ple_embed", "BF16", [n_tok, embed_dim], bytes(out_bf16)),
                ("seq_lens", "U32", [len(seq_lens)], seq_lens_bytes),
            ],
            metadata={**meta, "ple_variant": "bf16"},
        ),
    )
    _atomic_write_bytes(
        q8_file,
        lambda p: write_safetensors_file(
            p,
            [
                ("ple_embed", "BF16", [n_tok, embed_dim], bytes(out_q8)),
                ("seq_lens", "U32", [len(seq_lens)], seq_lens_bytes),
            ],
            metadata={**meta, "ple_variant": "q8_f16_scale"},
        ),
    )

    rel_rms = math.sqrt(sum_sq_err / max(sum_sq_ref, 1e-30))
    report = {
        "source": str(ple_source),
        "out_dir": str(out_path),
        "n_seqs": len(seq_lens),
        "n_tokens": n_tok,
        "total_heads": total_heads,
        "head_dim": head_dim,
        "embed_dim": embed_dim,
        "unique_rows_gathered": len(sorted_unique),
        "total_table_rows": plan.total_rows,
        "q8_rel_rms": rel_rms,
        "q8_max_abs_err": max_abs_err,
        "bf16_bytes": bf16_file.stat().st_size,
        "q8_bytes": q8_file.stat().st_size,
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "safe_to_delete_ple_shards": True,
    }
    meta_file = out_path / "ple_gather_meta.json"
    _atomic_write_bytes(
        meta_file,
        lambda p: p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8"),
    )
    return report


def load_token_sequences_jsonl(path: Path | str) -> List[List[int]]:
    seqs: List[List[int]] = []
    with Path(path).open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids = obj["input_ids"] if isinstance(obj, dict) else obj
            seqs.append([int(x) for x in ids])
    return seqs


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase-0 streaming Qwen4 Layer-1 PLE gatherer (BF16 + Q8).")
    ap.add_argument("--ple-source", required=True, help="Dir with PLE shards or standalone safetensors")
    ap.add_argument("--tokens-jsonl", required=True, action="append", help="One or more token JSONL files")
    ap.add_argument("--out-dir", required=True, help="Output directory (e.g. Drive cache)")
    ap.add_argument("--pure-python", action="store_true", help="Force stdlib path without NumPy")
    args = ap.parse_args(argv)

    seqs: List[List[int]] = []
    for p in args.tokens_jsonl:
        seqs.extend(load_token_sequences_jsonl(p))
    rep = gather_ple_corpus_from_source(
        args.ple_source,
        seqs,
        args.out_dir,
        use_numpy=False if args.pure_python else None,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
