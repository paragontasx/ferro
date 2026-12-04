#!/usr/bin/env python3
"""Streaming lossless PLE n-gram table packer & verifier for Qwen4-35B-A3B.

Converts multi-shard BF16/F16/F32 PLE n-gram embedding tables (such as official
``Qwen/Qwen4-35B-A3B`` shards ``model-00001-of-00033.safetensors`` ..
``model-00011-of-00033.safetensors`` plus ``model-00033-of-00033.safetensors``
for the ``I64`` hash buffers) **one shard at a time** (peak RAM << 1 GiB) into
a single standalone lossless safetensors file matching
``crates/model-qwen4/src/{admit,ple,toypack}.rs`` verbatim:

- Lossless Q8 (default, ``ple_ngram_q8.safetensors``, ~19.37 GiB w/ F16 scales):
    * ``weight``: ``I8``, shape ``[total_rows, head_dim]``
    * ``scales``: ``F16`` (or ``F32`` / ``BF16``), shape ``[total_rows]``
    * (no ``biases`` tensor -> admitted as ``PleFormat::Q8`` / ``Q8Symmetric``)
    * Optional preserved ``I64`` hash buffers when present in source:
      ``layer_multipliers``, ``ngram_heads_offsets``, ``ngram_heads_vocab_sizes``
- Consolidated BF16 (``--dtype bf16``, ``ple_ngram_bf16.safetensors``, ~38.15 GiB):
    * ``weight``: ``BF16``, shape ``[total_rows, head_dim]`` (bitwise exact from BF16)
    * Optional preserved ``I64`` hash buffers when present in source.

Zero mandatory third-party dependencies: uses Python standard library + ``struct``
with an automatic ``numpy`` fast path when available (and ``--pure-python`` to
force the stdlib path).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional fast path
    _np = None

# ---------------------------------------------------------------------------
# Constants matching crates/safetensors-mmap & crates/model-qwen4
# ---------------------------------------------------------------------------

MAX_HEADER_LEN = 100_000_000
ROW_ALIGNMENT_BYTES = 64
DEFAULT_CHUNK_ROWS = 65_536

DTYPE_SIZES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

FLOAT_DTYPES = frozenset({"BF16", "F16", "F32"})
SCALE_DTYPE_MAP: Dict[str, str] = {
    "f16": "F16",
    "f32": "F32",
    "bf16": "BF16",
}

HASH_BUFFER_CANONICAL_NAMES = (
    "layer_multipliers",
    "ngram_heads_offsets",
    "ngram_heads_vocab_sizes",
)

# Regexes matching all verified PLE weight dialects in crates/model-qwen4/src/admit.rs
_PLE_SHARD_RE = re.compile(
    r"^(?:(?:language_model\.model\.|language_model\.|model\.language_model\.|model\.)?"
    r"(?:layers\.(\d+)\.)?(?:ple\.)?(?:ple_embedding\.)?(?:ngram_embedding\.)?)?"
    r"(?:shard_|shards\.)(\d+)\.weight$"
)
_PLE_HEAD_RE = re.compile(
    r"^(?:(?:language_model\.model\.|language_model\.|model\.language_model\.|model\.)?"
    r"(?:layers\.(\d+)\.)?(?:ple\.)?(?:ple_embedding\.)?)ngram_embedding\.(\d+)\.weight$"
)
_PLE_CONSOLIDATED_RE = re.compile(
    r"^(?:(?:language_model\.model\.|language_model\.|model\.language_model\.|model\.)?"
    r"(?:layers\.(\d+)\.)?(?:ple\.)?(?:ple_embedding\.)?)?(?:ngram_embedding\.weight|weight)$"
)
_PLE_HASH_BUF_RE = re.compile(
    r"^(?:(?:language_model\.model\.|language_model\.|model\.language_model\.|model\.)?"
    r"(?:layers\.(\d+)\.)?(?:ple\.)?(?:ple_embedding\.)?)"
    r"(layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$"
)

_F16_MAX_FINITE = 65504.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetensorsEntry:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass(frozen=True)
class SafetensorsHeader:
    path: Path
    file_len: int
    header_len: int
    data_start: int
    metadata: Dict[str, str]
    tensors: Dict[str, SafetensorsEntry]


@dataclass(frozen=True)
class PleShardSpec:
    index: int
    tensor_name: str
    file_path: Path
    data_start: int
    entry: SafetensorsEntry
    start_row: int

    @property
    def rows(self) -> int:
        return self.entry.shape[0]

    @property
    def head_dim(self) -> int:
        return self.entry.shape[1]


@dataclass(frozen=True)
class HashBufferSpec:
    canonical_name: str
    tensor_name: str
    file_path: Path
    data_start: int
    entry: SafetensorsEntry


@dataclass(frozen=True)
class PleSourcePlan:
    input_path: Path
    layout: str  # "sharded" | "per_head" | "consolidated"
    ple_layer: Optional[int]
    total_rows: int
    head_dim: int
    shards: Tuple[PleShardSpec, ...]
    hash_buffers: Dict[str, HashBufferSpec]


@dataclass(frozen=True)
class PackReport:
    output_path: Path
    dtype: str
    scale_dtype: Optional[str]
    total_rows: int
    head_dim: int
    num_source_shards: int
    output_bytes: int
    output_gib: float
    rel_rms: float
    rms_err: float
    max_abs_err: float
    sha256: str
    preserved_i64_buffers: Tuple[str, ...]
    backend: str
    elapsed_sec: float


@dataclass(frozen=True)
class VerifyReport:
    packed_path: Path
    dtype: str
    scale_dtype: Optional[str]
    total_rows: int
    head_dim: int
    samples_checked: int
    rel_rms: float
    rms_err: float
    max_abs_err: float
    verified_i64_buffers: Tuple[str, ...]
    passed: bool
    errors: Tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Header-only safetensors parsing & validation
# ---------------------------------------------------------------------------


def read_safetensors_header(path: Path) -> SafetensorsHeader:
    """Reads and validates only the safetensors JSON header without reading tensor bodies."""
    file_len = path.stat().st_size
    if file_len < 8:
        raise ValueError(f"{path}: truncated safetensors file ({file_len} bytes)")
    with path.open("rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        if header_len > MAX_HEADER_LEN or header_len > file_len - 8:
            raise ValueError(
                f"{path}: invalid header_len={header_len} for file_len={file_len}"
            )
        raw_header = fp.read(header_len)

    obj = json.loads(raw_header.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: safetensors header must be a JSON object")

    metadata: Dict[str, str] = {}
    tensors: Dict[str, SafetensorsEntry] = {}
    data_start = 8 + header_len
    data_len = file_len - data_start

    for key, val in obj.items():
        if key == "__metadata__":
            if val is not None:
                if not isinstance(val, dict):
                    raise ValueError(f"{path}: __metadata__ must be an object or null")
                metadata = {str(k): str(v) for k, v in val.items()}
            continue
        if not isinstance(val, dict):
            raise ValueError(f"{path}: invalid entry for tensor {key!r}")
        dtype = str(val["dtype"])
        shape = tuple(int(d) for d in val["shape"])
        offsets = val["data_offsets"]
        if len(offsets) != 2:
            raise ValueError(f"{path}: tensor {key!r} has invalid data_offsets")
        begin, end = int(offsets[0]), int(offsets[1])
        if begin < 0 or begin > end or end > data_len:
            raise ValueError(
                f"{path}: tensor {key!r} offsets [{begin}, {end}] out of bounds (data_len={data_len})"
            )
        entry = SafetensorsEntry(
            name=key,
            dtype=dtype,
            shape=shape,
            begin=begin,
            end=end,
        )
        elem_size = DTYPE_SIZES.get(dtype)
        if elem_size is not None:
            expected_bytes = entry.numel * elem_size
            if entry.nbytes != expected_bytes:
                raise ValueError(
                    f"{path}: tensor {key!r} byte len {entry.nbytes} != expected {expected_bytes}"
                )
        tensors[key] = entry

    return SafetensorsHeader(
        path=path,
        file_len=file_len,
        header_len=header_len,
        data_start=data_start,
        metadata=metadata,
        tensors=tensors,
    )


def validate_contiguous_safetensors(hdr: SafetensorsHeader) -> None:
    """Verifies zero-gap, non-overlapping layout matching crates/safetensors-mmap/src/shard.rs."""
    ordered = sorted(hdr.tensors.values(), key=lambda t: (t.begin, t.end))
    cursor = 0
    for t in ordered:
        if t.begin > cursor:
            raise ValueError(
                f"{hdr.path}: gap of {t.begin - cursor} bytes before tensor {t.name!r}"
            )
        if t.begin < cursor:
            raise ValueError(
                f"{hdr.path}: tensor {t.name!r} overlaps previous data at offset {t.begin}"
            )
        cursor = t.end
    expected_file_len = hdr.data_start + cursor
    if expected_file_len != hdr.file_len:
        raise ValueError(
            f"{hdr.path}: file_len {hdr.file_len} != data_start + data_end {expected_file_len}"
        )


def build_aligned_header(
    tensor_specs: Sequence[Tuple[str, str, Sequence[int], int]],
    metadata: Optional[Dict[str, str]] = None,
    align_bytes: int = ROW_ALIGNMENT_BYTES,
) -> Tuple[bytes, int]:
    """Builds a contiguous safetensors header padded so (8 + len(header)) % align_bytes == 0.

    Returns ``(header_bytes, total_data_bytes)``.
    """
    header_obj: Dict[str, Any] = {}
    if metadata:
        header_obj["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    cursor = 0
    for name, dtype, shape, nbytes in tensor_specs:
        begin = cursor
        end = cursor + nbytes
        header_obj[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [begin, end],
        }
        cursor = end

    raw = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    total_prefix = 8 + len(raw)
    rem = total_prefix % align_bytes
    if rem != 0:
        raw += b" " * (align_bytes - rem)
    return raw, cursor


def write_safetensors_file(
    path: Path,
    tensors: Sequence[Tuple[str, str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
    align_bytes: int = ROW_ALIGNMENT_BYTES,
) -> None:
    """Writes a small in-memory safetensors file (used by selftest & unit tests)."""
    specs = [(name, dt, shape, len(buf)) for name, dt, shape, buf in tensors]
    header_bytes, _ = build_aligned_header(specs, metadata=metadata, align_bytes=align_bytes)
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        for _, _, _, buf in tensors:
            fp.write(buf)


# ---------------------------------------------------------------------------
# Source discovery
# ---------------------------------------------------------------------------


def _match_ple_weight(name: str) -> Optional[Tuple[str, Optional[int], int]]:
    """Matches a tensor name against supported PLE weight layouts.

    Returns ``(layout, layer_idx_or_none, shard_or_head_index)`` or ``None``.
    """
    m = _PLE_SHARD_RE.match(name)
    if m:
        layer = int(m.group(1)) if m.group(1) is not None else None
        return ("sharded", layer, int(m.group(2)))
    m = _PLE_HEAD_RE.match(name)
    if m:
        layer = int(m.group(1)) if m.group(1) is not None else None
        return ("per_head", layer, int(m.group(2)))
    m = _PLE_CONSOLIDATED_RE.match(name)
    if m:
        layer = int(m.group(1)) if m.group(1) is not None else None
        return ("consolidated", layer, 0)
    return None


def _match_hash_buffer(name: str) -> Optional[Tuple[Optional[int], str]]:
    m = _PLE_HASH_BUF_RE.match(name)
    if not m:
        return None
    layer = int(m.group(1)) if m.group(1) is not None else None
    return (layer, m.group(2))


def discover_ple_sources(
    input_path: Path,
    layer: Optional[int] = None,
) -> PleSourcePlan:
    """Discovers PLE shards and optional I64 hash buffers via header-only inspection.

    When ``model.safetensors.index.json`` is present, inspects only the shard files
    that contain matched PLE tensors or hash buffers (so partial downloads containing
    only the PLE shards + hash-buffer shard work cleanly).
    """
    if not input_path.exists():
        raise FileNotFoundError(f"input path does not exist: {input_path}")

    # Collect candidate (tensor_name -> file_path) without opening non-PLE shards when indexed.
    candidates_by_file: Dict[Path, List[str]] = {}
    if input_path.is_file():
        hdr = read_safetensors_header(input_path)
        headers_cache: Dict[Path, SafetensorsHeader] = {input_path: hdr}
        candidates_by_file[input_path] = list(hdr.tensors.keys())
    else:
        headers_cache = {}
        index_path = input_path / "model.safetensors.index.json"
        if index_path.is_file():
            idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = idx_obj.get("weight_map", {})
            if not isinstance(weight_map, dict):
                raise ValueError(f"{index_path}: invalid weight_map")
            for tname, fname in weight_map.items():
                if _match_ple_weight(tname) is not None or _match_hash_buffer(tname) is not None:
                    fpath = input_path / str(fname)
                    candidates_by_file.setdefault(fpath, []).append(str(tname))
        else:
            st_files = sorted(
                p for p in input_path.iterdir() if p.is_file() and p.suffix == ".safetensors"
            )
            if not st_files:
                raise ValueError(f"{input_path}: no .safetensors files found")
            for fpath in st_files:
                hdr = read_safetensors_header(fpath)
                headers_cache[fpath] = hdr
                for tname in hdr.tensors:
                    if _match_ple_weight(tname) is not None or _match_hash_buffer(tname) is not None:
                        candidates_by_file.setdefault(fpath, []).append(tname)

    def get_header(fpath: Path) -> SafetensorsHeader:
        if fpath not in headers_cache:
            if not fpath.is_file():
                raise FileNotFoundError(
                    f"PLE shard file referenced in index is missing: {fpath}"
                )
            headers_cache[fpath] = read_safetensors_header(fpath)
        return headers_cache[fpath]

    raw_weights: List[Tuple[str, Optional[int], int, str, Path, SafetensorsHeader, SafetensorsEntry]] = []
    raw_hash_bufs: List[Tuple[Optional[int], str, str, Path, SafetensorsHeader, SafetensorsEntry]] = []

    for fpath in sorted(candidates_by_file.keys()):
        hdr = get_header(fpath)
        for tname in candidates_by_file[fpath]:
            if tname not in hdr.tensors:
                raise ValueError(f"{fpath}: indexed tensor {tname!r} missing from header")
            entry = hdr.tensors[tname]
            wm = _match_ple_weight(tname)
            if wm is not None:
                layout_k, lyr, idx = wm
                if layer is not None and lyr is not None and lyr != layer:
                    continue
                raw_weights.append((layout_k, lyr, idx, tname, fpath, hdr, entry))
                continue
            hm = _match_hash_buffer(tname)
            if hm is not None:
                lyr, canon = hm
                if layer is not None and lyr is not None and lyr != layer:
                    continue
                raw_hash_bufs.append((lyr, canon, tname, fpath, hdr, entry))

    if not raw_weights:
        raise ValueError(f"{input_path}: no PLE n-gram embedding weight tensors found")

    # Prefer sharded > per_head > consolidated if a directory somehow had mixed names.
    layouts_present = {w[0] for w in raw_weights}
    if "sharded" in layouts_present:
        chosen_layout = "sharded"
    elif "per_head" in layouts_present:
        chosen_layout = "per_head"
    else:
        chosen_layout = "consolidated"
    raw_weights = [w for w in raw_weights if w[0] == chosen_layout]

    # Ensure we only pack one PLE layer at a time.
    layers_present = sorted({w[1] for w in raw_weights if w[1] is not None})
    if len(layers_present) > 1:
        raise ValueError(
            f"{input_path}: multiple PLE layers found ({layers_present}); pass --layer <idx>"
        )
    ple_layer = layers_present[0] if layers_present else layer

    # Sort numerically by shard/head index and validate contiguity & shapes.
    raw_weights.sort(key=lambda w: (w[2], w[3]))
    seen_indices: set[int] = set()
    head_dim: Optional[int] = None
    shards: List[PleShardSpec] = []
    cursor_row = 0

    for _, _, idx, tname, fpath, hdr, entry in raw_weights:
        if idx in seen_indices:
            raise ValueError(f"{input_path}: duplicate PLE shard index {idx} ({tname!r})")
        seen_indices.add(idx)
        if entry.dtype not in FLOAT_DTYPES:
            raise ValueError(
                f"{fpath}: PLE tensor {tname!r} has dtype {entry.dtype}, expected one of {sorted(FLOAT_DTYPES)}"
            )
        if len(entry.shape) != 2 or entry.shape[0] <= 0 or entry.shape[1] <= 0:
            raise ValueError(
                f"{fpath}: PLE tensor {tname!r} must be 2D with nonzero dims, got {entry.shape}"
            )
        if head_dim is None:
            head_dim = entry.shape[1]
        elif entry.shape[1] != head_dim:
            raise ValueError(
                f"{fpath}: PLE tensor {tname!r} head_dim {entry.shape[1]} != {head_dim}"
            )
        shards.append(
            PleShardSpec(
                index=idx,
                tensor_name=tname,
                file_path=fpath,
                data_start=hdr.data_start,
                entry=entry,
                start_row=cursor_row,
            )
        )
        cursor_row += entry.shape[0]

    expected_indices = list(range(len(shards)))
    actual_indices = [s.index for s in shards]
    if actual_indices != expected_indices:
        raise ValueError(
            f"{input_path}: non-contiguous PLE shard indices {actual_indices[:8]}... "
            f"(expected 0..{len(shards) - 1})"
        )

    assert head_dim is not None

    # Validate optional I64 hash buffers.
    hash_buffers: Dict[str, HashBufferSpec] = {}
    for lyr, canon, tname, fpath, hdr, entry in raw_hash_bufs:
        if ple_layer is not None and lyr is not None and lyr != ple_layer:
            continue
        if entry.dtype != "I64":
            raise ValueError(
                f"{fpath}: PLE hash buffer {tname!r} has dtype {entry.dtype}, expected I64"
            )
        if len(entry.shape) != 1 or entry.shape[0] <= 0:
            raise ValueError(
                f"{fpath}: PLE hash buffer {tname!r} must be 1D nonzero, got {entry.shape}"
            )
        if canon in hash_buffers:
            raise ValueError(f"{input_path}: duplicate PLE hash buffer {canon!r}")
        hash_buffers[canon] = HashBufferSpec(
            canonical_name=canon,
            tensor_name=tname,
            file_path=fpath,
            data_start=hdr.data_start,
            entry=entry,
        )

    return PleSourcePlan(
        input_path=input_path,
        layout=chosen_layout,
        ple_layer=ple_layer,
        total_rows=cursor_row,
        head_dim=head_dim,
        shards=tuple(shards),
        hash_buffers=hash_buffers,
    )


# ---------------------------------------------------------------------------
# Pure-Python + optional NumPy float / BF16 / F16 / Q8 kernels
# ---------------------------------------------------------------------------


def _resolve_use_numpy(use_numpy: Optional[bool]) -> bool:
    if use_numpy is None:
        return _np is not None
    if use_numpy and _np is None:
        raise RuntimeError("numpy requested (--numpy) but numpy is not installed")
    return use_numpy


def _f32_to_bf16_u16_scalar(val: float) -> int:
    """IEEE round-to-nearest-even FP32 -> BF16 (matches Rust half::bf16::from_f32)."""
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    if (u32 & 0x7FFF_FFFF) > 0x7F80_0000:
        return ((u32 >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def _bf16_u16_to_f32_scalar(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def _f32_array_to_bf16_bytes_numpy(arr: Any) -> bytes:
    """Vectorized IEEE round-to-nearest-even FP32 -> BF16."""
    assert _np is not None
    f32 = _np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    is_nan = (u32 & _np.uint32(0x7FFF_FFFF)) > _np.uint32(0x7F80_0000)
    lsb = (u32 >> _np.uint32(16)) & _np.uint32(1)
    rounded = ((u32 + _np.uint32(0x7FFF) + lsb) >> _np.uint32(16)).astype("<u2")
    if _np.any(is_nan):
        nan_bits = ((u32 >> _np.uint32(16)) | _np.uint32(0x0040)).astype("<u2")
        rounded = _np.where(is_nan, nan_bits, rounded)
    return rounded.tobytes()


def decode_float_chunk_to_f32_numpy(raw: bytes, dtype: str, rows: int, cols: int) -> Any:
    assert _np is not None
    if dtype == "BF16":
        u16 = _np.frombuffer(raw, dtype="<u2").reshape(rows, cols)
        return (u16.astype(_np.uint32) << _np.uint32(16)).view(_np.float32)
    if dtype == "F16":
        return _np.frombuffer(raw, dtype="<f2").reshape(rows, cols).astype(_np.float32)
    if dtype == "F32":
        return _np.frombuffer(raw, dtype="<f4").reshape(rows, cols)
    raise ValueError(f"unsupported float dtype: {dtype}")


def decode_float_chunk_to_f32_python(raw: bytes, dtype: str, count: int) -> Tuple[float, ...]:
    if dtype == "BF16":
        u16s = struct.unpack(f"<{count}H", raw)
        u32_bytes = struct.pack(f"<{count}I", *(u << 16 for u in u16s))
        return struct.unpack(f"<{count}f", u32_bytes)
    if dtype == "F16":
        return struct.unpack(f"<{count}e", raw)
    if dtype == "F32":
        return struct.unpack(f"<{count}f", raw)
    raise ValueError(f"unsupported float dtype: {dtype}")


def _encode_scales_numpy(scales_f32: Any, scale_dtype: str) -> Tuple[bytes, Any]:
    """Quantizes per-row FP32 scales into ``scale_dtype`` and returns ``(bytes, sc_eff_f32)``."""
    assert _np is not None
    if scale_dtype == "F16":
        if _np.any(scales_f32 > _F16_MAX_FINITE):
            raise ValueError(
                f"row scale exceeds F16 max finite ({_F16_MAX_FINITE}); pass --scale-dtype f32"
            )
        sc_f16 = scales_f32.astype("<f2")
        return sc_f16.tobytes(), sc_f16.astype(_np.float32)
    if scale_dtype == "BF16":
        raw = _f32_array_to_bf16_bytes_numpy(scales_f32)
        u16 = _np.frombuffer(raw, dtype="<u2")
        sc_eff = (u16.astype(_np.uint32) << _np.uint32(16)).view(_np.float32)
        return raw, sc_eff
    if scale_dtype == "F32":
        sc_f32 = _np.ascontiguousarray(scales_f32, dtype="<f4")
        return sc_f32.tobytes(), sc_f32
    raise ValueError(f"unsupported scale dtype: {scale_dtype}")


def _quantize_chunk_q8_numpy(
    raw: bytes,
    src_dtype: str,
    rows: int,
    head_dim: int,
    scale_dtype: str,
) -> Tuple[bytes, bytes, float, float, float]:
    """Symmetric per-row Q8 quantization matching crates/model-qwen4/src/{toypack,ple}.rs.

    Returns ``(q_i8_bytes, scale_bytes, sum_sq_err, sum_sq_ref, max_abs_err)``.
    """
    assert _np is not None
    x = decode_float_chunk_to_f32_numpy(raw, src_dtype, rows, head_dim)
    if not _np.all(_np.isfinite(x)):
        raise ValueError("non-finite value (NaN/Inf) encountered in source PLE tensor")

    max_abs = _np.max(_np.abs(x), axis=1)
    inv_127 = _np.float32(1.0 / 127.0)
    raw_scales = _np.where(max_abs == 0.0, inv_127, max_abs / _np.float32(127.0)).astype(
        _np.float32
    )
    scale_bytes, sc_eff = _encode_scales_numpy(raw_scales, scale_dtype)

    # Guard against underflow of ultra-tiny subnormal rows where F16 scale rounds to 0.0.
    nonzero_sc = sc_eff > 0.0
    safe_sc = _np.where(nonzero_sc, sc_eff, _np.float32(1.0))[:, None]
    scaled = _np.where(nonzero_sc[:, None], x / safe_sc, _np.float32(0.0))
    q_i8 = _np.clip(_np.rint(scaled), -127.0, 127.0).astype(_np.int8)

    # Exact dequantization formula from crates/model-qwen4/src/ple.rs: f32(q_i8) * sc_eff
    x_hat = q_i8.astype(_np.float32) * sc_eff[:, None]
    diff = (x - x_hat).astype(_np.float64)
    sum_sq_err = float(_np.sum(diff * diff))
    x64 = x.astype(_np.float64)
    sum_sq_ref = float(_np.sum(x64 * x64))
    max_abs_err = float(_np.max(_np.abs(diff))) if diff.size else 0.0
    return q_i8.tobytes(), scale_bytes, sum_sq_err, sum_sq_ref, max_abs_err


def _quantize_chunk_q8_python(
    raw: bytes,
    src_dtype: str,
    rows: int,
    head_dim: int,
    scale_dtype: str,
) -> Tuple[bytes, bytes, float, float, float]:
    """Pure-Python + struct symmetric per-row Q8 quantization (bit-identical to NumPy path)."""
    vals = decode_float_chunk_to_f32_python(raw, src_dtype, rows * head_dim)
    q_out = bytearray(rows * head_dim)
    scale_elem_size = DTYPE_SIZES[scale_dtype]
    sc_out = bytearray(rows * scale_elem_size)

    pack_f32 = struct.pack
    unpack_f32 = struct.unpack
    f32_127 = 127.0
    f32_inv_127 = unpack_f32("<f", pack_f32("<f", 1.0 / 127.0))[0]

    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    max_abs_err = 0.0

    for r in range(rows):
        base = r * head_dim
        row = vals[base : base + head_dim]
        row_max = 0.0
        for v in row:
            if not math.isfinite(v):
                raise ValueError("non-finite value (NaN/Inf) encountered in source PLE tensor")
            av = -v if v < 0.0 else v
            if av > row_max:
                row_max = av

        if row_max == 0.0:
            raw_sc = f32_inv_127
        else:
            raw_sc = unpack_f32("<f", pack_f32("<f", row_max / f32_127))[0]

        if scale_dtype == "F16":
            if raw_sc > _F16_MAX_FINITE:
                raise ValueError(
                    f"row scale {raw_sc} exceeds F16 max finite ({_F16_MAX_FINITE}); pass --scale-dtype f32"
                )
            sc_bytes = pack_f32("<e", raw_sc)
            sc_eff = unpack_f32("<e", sc_bytes)[0]
        elif scale_dtype == "BF16":
            u16 = _f32_to_bf16_u16_scalar(raw_sc)
            sc_bytes = pack_f32("<H", u16)
            sc_eff = _bf16_u16_to_f32_scalar(u16)
        elif scale_dtype == "F32":
            sc_bytes = pack_f32("<f", raw_sc)
            sc_eff = unpack_f32("<f", sc_bytes)[0]
        else:
            raise ValueError(f"unsupported scale dtype: {scale_dtype}")

        sc_off = r * scale_elem_size
        sc_out[sc_off : sc_off + scale_elem_size] = sc_bytes

        if sc_eff == 0.0:
            for c, v in enumerate(row):
                q_out[base + c] = 0
                sum_sq_ref += v * v
                sum_sq_err += v * v
                av = -v if v < 0.0 else v
                if av > max_abs_err:
                    max_abs_err = av
        else:
            for c, v in enumerate(row):
                # Match IEEE-754 float32 division & round-to-nearest-even of NumPy fast path.
                q_f32 = unpack_f32("<f", pack_f32("<f", v / sc_eff))[0]
                qi = round(q_f32)
                if qi > 127:
                    qi = 127
                elif qi < -127:
                    qi = -127
                q_out[base + c] = qi & 0xFF
                x_hat = unpack_f32("<f", pack_f32("<f", float(qi) * sc_eff))[0]
                err = v - x_hat
                ae = -err if err < 0.0 else err
                if ae > max_abs_err:
                    max_abs_err = ae
                sum_sq_err += err * err
                sum_sq_ref += v * v

    return bytes(q_out), bytes(sc_out), sum_sq_err, sum_sq_ref, max_abs_err


def _convert_chunk_bf16(
    raw: bytes,
    src_dtype: str,
    rows: int,
    head_dim: int,
    use_numpy: bool,
) -> Tuple[bytes, float, float, float]:
    """Converts a source float chunk to BF16 bytes (zero-copy passthrough if already BF16)."""
    if src_dtype == "BF16":
        if use_numpy and _np is not None:
            x = decode_float_chunk_to_f32_numpy(raw, "BF16", rows, head_dim)
            if not _np.all(_np.isfinite(x)):
                raise ValueError("non-finite value (NaN/Inf) encountered in source PLE tensor")
            x64 = x.astype(_np.float64)
            return raw, 0.0, float(_np.sum(x64 * x64)), 0.0
        vals = decode_float_chunk_to_f32_python(raw, "BF16", rows * head_dim)
        sum_sq_ref = 0.0
        for v in vals:
            if not math.isfinite(v):
                raise ValueError("non-finite value (NaN/Inf) encountered in source PLE tensor")
            sum_sq_ref += v * v
        return raw, 0.0, sum_sq_ref, 0.0

    if use_numpy and _np is not None:
        x = decode_float_chunk_to_f32_numpy(raw, src_dtype, rows, head_dim)
        if not _np.all(_np.isfinite(x)):
            raise ValueError("non-finite value (NaN/Inf) encountered in source PLE tensor")
        bf16_bytes = _f32_array_to_bf16_bytes_numpy(x)
        x_hat = decode_float_chunk_to_f32_numpy(bf16_bytes, "BF16", rows, head_dim)
        diff = (x - x_hat).astype(_np.float64)
        x64 = x.astype(_np.float64)
        return (
            bf16_bytes,
            float(_np.sum(diff * diff)),
            float(_np.sum(x64 * x64)),
            float(_np.max(_np.abs(diff))) if diff.size else 0.0,
        )

    vals = decode_float_chunk_to_f32_python(raw, src_dtype, rows * head_dim)
    out = bytearray(rows * head_dim * 2)
    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    max_abs_err = 0.0
    for i, v in enumerate(vals):
        if not math.isfinite(v):
            raise ValueError("non-finite value (NaN/Inf) encountered in source PLE tensor")
        u16 = _f32_to_bf16_u16_scalar(v)
        struct.pack_into("<H", out, i * 2, u16)
        x_hat = _bf16_u16_to_f32_scalar(u16)
        err = v - x_hat
        ae = -err if err < 0.0 else err
        if ae > max_abs_err:
            max_abs_err = ae
        sum_sq_err += err * err
        sum_sq_ref += v * v
    return bytes(out), sum_sq_err, sum_sq_ref, max_abs_err


# ---------------------------------------------------------------------------
# Streaming packer
# ---------------------------------------------------------------------------


def _read_hash_buffer_bytes(spec: HashBufferSpec) -> bytes:
    with spec.file_path.open("rb") as fp:
        fp.seek(spec.data_start + spec.entry.begin)
        data = fp.read(spec.entry.nbytes)
    if len(data) != spec.entry.nbytes:
        raise ValueError(
            f"{spec.file_path}: short read on {spec.tensor_name!r} "
            f"({len(data)} != {spec.entry.nbytes})"
        )
    return data


def pack_ple(
    input_path: Path,
    output_path: Path,
    *,
    dtype: str = "q8",
    scale_dtype: str = "f16",
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    layer: Optional[int] = None,
    use_numpy: Optional[bool] = None,
    include_hash_buffers: bool = True,
    quiet: bool = False,
    on_shard_hook: Optional[Callable[[int, int], None]] = None,
) -> PackReport:
    """Streams PLE shards one at a time and writes a standalone lossless Q8 or BF16 safetensors file."""
    t0 = time.monotonic()
    dtype_norm = dtype.lower()
    if dtype_norm not in ("q8", "bf16"):
        raise ValueError(f"unsupported output --dtype {dtype!r}; expected 'q8' or 'bf16'")

    scale_dtype_st: Optional[str] = None
    if dtype_norm == "q8":
        sd_key = scale_dtype.lower()
        if sd_key not in SCALE_DTYPE_MAP:
            raise ValueError(
                f"unsupported --scale-dtype {scale_dtype!r}; expected one of {sorted(SCALE_DTYPE_MAP)}"
            )
        scale_dtype_st = SCALE_DTYPE_MAP[sd_key]

    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be > 0, got {chunk_rows}")

    np_enabled = _resolve_use_numpy(use_numpy)
    plan = discover_ple_sources(input_path, layer=layer)

    # Read tiny I64 hash buffers (a few hundred bytes total) if present and requested.
    preserved_buffers: List[Tuple[str, Tuple[int, ...], bytes]] = []
    if include_hash_buffers and plan.hash_buffers:
        for canon in HASH_BUFFER_CANONICAL_NAMES:
            if canon in plan.hash_buffers:
                spec = plan.hash_buffers[canon]
                preserved_buffers.append((canon, spec.entry.shape, _read_hash_buffer_bytes(spec)))

    # Build contiguous header specs upfront (weight at offset 0 -> 64-byte row aligned).
    tensor_specs: List[Tuple[str, str, Sequence[int], int]] = []
    if dtype_norm == "q8":
        assert scale_dtype_st is not None
        weight_nbytes = plan.total_rows * plan.head_dim
        scales_nbytes = plan.total_rows * DTYPE_SIZES[scale_dtype_st]
        tensor_specs.append(("weight", "I8", (plan.total_rows, plan.head_dim), weight_nbytes))
        tensor_specs.append(("scales", scale_dtype_st, (plan.total_rows,), scales_nbytes))
    else:
        weight_nbytes = plan.total_rows * plan.head_dim * 2
        tensor_specs.append(("weight", "BF16", (plan.total_rows, plan.head_dim), weight_nbytes))

    for cname, cshape, cbytes in preserved_buffers:
        tensor_specs.append((cname, "I64", cshape, len(cbytes)))

    metadata: Dict[str, str] = {
        "format": f"ferro-qwen4-ple-{dtype_norm}",
        "quant_scheme": "symmetric_per_row_i8" if dtype_norm == "q8" else "none",
        "total_rows": str(plan.total_rows),
        "head_dim": str(plan.head_dim),
        "num_source_shards": str(len(plan.shards)),
        "source_layout": plan.layout,
        "row_alignment_bytes": str(ROW_ALIGNMENT_BYTES),
    }
    if scale_dtype_st is not None:
        metadata["scale_dtype"] = scale_dtype_st
    if plan.ple_layer is not None:
        metadata["ple_layer"] = str(plan.ple_layer)

    header_bytes, total_data_bytes = build_aligned_header(
        tensor_specs, metadata=metadata, align_bytes=ROW_ALIGNMENT_BYTES
    )
    expected_file_len = 8 + len(header_bytes) + total_data_bytes

    output_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_name(output_path.name + ".part")
    scales_tmp_path = output_path.with_name(output_path.name + ".scales.tmp")

    hasher = hashlib.sha256()
    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    max_abs_err = 0.0

    def write_hashed(fp: Any, data: bytes) -> None:
        fp.write(data)
        hasher.update(data)

    try:
        with part_path.open("wb") as out_fp:
            prefix = struct.pack("<Q", len(header_bytes))
            write_hashed(out_fp, prefix)
            write_hashed(out_fp, header_bytes)

            scales_fp = scales_tmp_path.open("wb") if dtype_norm == "q8" else None
            try:
                num_shards = len(plan.shards)
                for s_pos, shard in enumerate(plan.shards):
                    if on_shard_hook is not None:
                        on_shard_hook(s_pos, num_shards)
                    src_elem_size = DTYPE_SIZES[shard.entry.dtype]
                    row_bytes = shard.head_dim * src_elem_size

                    # Open strictly ONE source shard at a time and stream in chunks.
                    with shard.file_path.open("rb") as src_fp:
                        src_fp.seek(shard.data_start + shard.entry.begin)
                        rows_left = shard.rows
                        while rows_left > 0:
                            take = min(chunk_rows, rows_left)
                            raw = src_fp.read(take * row_bytes)
                            if len(raw) != take * row_bytes:
                                raise ValueError(
                                    f"{shard.file_path}: short read on {shard.tensor_name!r}"
                                )
                            if dtype_norm == "q8":
                                assert scale_dtype_st is not None and scales_fp is not None
                                if np_enabled:
                                    q_b, sc_b, sse, ssr, mae = _quantize_chunk_q8_numpy(
                                        raw,
                                        shard.entry.dtype,
                                        take,
                                        shard.head_dim,
                                        scale_dtype_st,
                                    )
                                else:
                                    q_b, sc_b, sse, ssr, mae = _quantize_chunk_q8_python(
                                        raw,
                                        shard.entry.dtype,
                                        take,
                                        shard.head_dim,
                                        scale_dtype_st,
                                    )
                                write_hashed(out_fp, q_b)
                                scales_fp.write(sc_b)
                            else:
                                bf_b, sse, ssr, mae = _convert_chunk_bf16(
                                    raw,
                                    shard.entry.dtype,
                                    take,
                                    shard.head_dim,
                                    np_enabled,
                                )
                                write_hashed(out_fp, bf_b)

                            sum_sq_err += sse
                            sum_sq_ref += ssr
                            if mae > max_abs_err:
                                max_abs_err = mae
                            rows_left -= take

                    if not quiet and (num_shards <= 16 or (s_pos + 1) % 16 == 0 or s_pos + 1 == num_shards):
                        print(
                            f"[qwen4_pack_ple] shard {s_pos + 1}/{num_shards} "
                            f"({shard.rows:,} rows, {shard.file_path.name})",
                            file=sys.stderr,
                        )
            finally:
                if scales_fp is not None:
                    scales_fp.close()

            # Append scales sequentially from temp file (8 MiB copy buffer).
            if dtype_norm == "q8":
                copy_buf = 8 * 1024 * 1024
                with scales_tmp_path.open("rb") as sc_in:
                    while True:
                        blk = sc_in.read(copy_buf)
                        if not blk:
                            break
                        write_hashed(out_fp, blk)

            # Append preserved I64 hash buffers.
            for _, _, cbytes in preserved_buffers:
                write_hashed(out_fp, cbytes)

            out_fp.flush()
            actual_len = out_fp.tell()
            if actual_len != expected_file_len:
                raise RuntimeError(
                    f"internal size mismatch: wrote {actual_len} bytes != expected {expected_file_len}"
                )

        os.replace(part_path, output_path)
    finally:
        if part_path.exists():
            part_path.unlink()
        if scales_tmp_path.exists():
            scales_tmp_path.unlink()

    total_elems = plan.total_rows * plan.head_dim
    rms_err = math.sqrt(sum_sq_err / total_elems) if total_elems > 0 else 0.0
    rel_rms = math.sqrt(sum_sq_err / sum_sq_ref) if sum_sq_ref > 0.0 else 0.0
    elapsed = time.monotonic() - t0
    gib = expected_file_len / float(1024 ** 3)

    return PackReport(
        output_path=output_path,
        dtype=dtype_norm,
        scale_dtype=scale_dtype_st,
        total_rows=plan.total_rows,
        head_dim=plan.head_dim,
        num_source_shards=len(plan.shards),
        output_bytes=expected_file_len,
        output_gib=gib,
        rel_rms=rel_rms,
        rms_err=rms_err,
        max_abs_err=max_abs_err,
        sha256=hasher.hexdigest(),
        preserved_i64_buffers=tuple(c[0] for c in preserved_buffers),
        backend="numpy" if np_enabled else "pure_python",
        elapsed_sec=elapsed,
    )


# ---------------------------------------------------------------------------
# Spot-check verifier
# ---------------------------------------------------------------------------


def _find_shard_for_row(shards: Sequence[PleShardSpec], global_row: int) -> PleShardSpec:
    lo = 0
    hi = len(shards) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        s = shards[mid]
        if global_row < s.start_row:
            hi = mid - 1
        elif global_row >= s.start_row + s.rows:
            lo = mid + 1
        else:
            return s
    raise IndexError(f"row {global_row} out of bounds")


def _read_single_row_f32(
    file_path: Path,
    data_start: int,
    entry: SafetensorsEntry,
    local_row: int,
    head_dim: int,
) -> Tuple[float, ...]:
    elem_size = DTYPE_SIZES[entry.dtype]
    row_bytes = head_dim * elem_size
    with file_path.open("rb") as fp:
        fp.seek(data_start + entry.begin + local_row * row_bytes)
        raw = fp.read(row_bytes)
    if len(raw) != row_bytes:
        raise ValueError(f"{file_path}: short row read at local_row={local_row}")
    return decode_float_chunk_to_f32_python(raw, entry.dtype, head_dim)


def _read_packed_row_f32(
    fp: Any,
    hdr: SafetensorsHeader,
    w_entry: SafetensorsEntry,
    s_entry: Optional[SafetensorsEntry],
    row_idx: int,
    head_dim: int,
) -> Tuple[float, ...]:
    """Dequantizes one row using the exact formula in crates/model-qwen4/src/ple.rs."""
    if w_entry.dtype == "I8":
        assert s_entry is not None
        fp.seek(hdr.data_start + w_entry.begin + row_idx * head_dim)
        q_raw = fp.read(head_dim)
        q_vals = struct.unpack(f"<{head_dim}b", q_raw)

        s_size = DTYPE_SIZES[s_entry.dtype]
        fp.seek(hdr.data_start + s_entry.begin + row_idx * s_size)
        s_raw = fp.read(s_size)
        sc = decode_float_chunk_to_f32_python(s_raw, s_entry.dtype, 1)[0]
        return tuple(
            struct.unpack("<f", struct.pack("<f", float(q) * sc))[0] for q in q_vals
        )
    if w_entry.dtype in FLOAT_DTYPES:
        elem_size = DTYPE_SIZES[w_entry.dtype]
        row_bytes = head_dim * elem_size
        fp.seek(hdr.data_start + w_entry.begin + row_idx * row_bytes)
        raw = fp.read(row_bytes)
        return decode_float_chunk_to_f32_python(raw, w_entry.dtype, head_dim)
    raise ValueError(f"unsupported packed weight dtype: {w_entry.dtype}")


def verify_ple(
    input_path: Path,
    packed_path: Path,
    *,
    samples: int = 256,
    seed: int = 1234,
    max_rel_rms: Optional[float] = None,
    layer: Optional[int] = None,
) -> VerifyReport:
    """Validates packed safetensors contract & spot-checks random rows against source shards."""
    errors: List[str] = []
    plan = discover_ple_sources(input_path, layer=layer)
    hdr = read_safetensors_header(packed_path)
    try:
        validate_contiguous_safetensors(hdr)
    except ValueError as exc:
        errors.append(str(exc))

    if hdr.data_start % ROW_ALIGNMENT_BYTES != 0:
        errors.append(
            f"data_start ({hdr.data_start}) not aligned to {ROW_ALIGNMENT_BYTES} bytes"
        )

    if "weight" not in hdr.tensors:
        raise ValueError(f"{packed_path}: missing required tensor 'weight'")
    if "biases" in hdr.tensors:
        errors.append("standalone symmetric PLE file must not contain 'biases'")

    w_entry = hdr.tensors["weight"]
    s_entry = hdr.tensors.get("scales")
    if w_entry.shape != (plan.total_rows, plan.head_dim):
        errors.append(
            f"weight shape {w_entry.shape} != expected {(plan.total_rows, plan.head_dim)}"
        )

    if w_entry.dtype == "I8":
        packed_dtype = "q8"
        if s_entry is None:
            errors.append("Q8 PLE file missing required 'scales' tensor")
            scale_dtype = None
        else:
            scale_dtype = s_entry.dtype
            if s_entry.dtype not in FLOAT_DTYPES:
                errors.append(f"scales dtype {s_entry.dtype} not in {sorted(FLOAT_DTYPES)}")
            if s_entry.shape not in ((plan.total_rows,), (plan.total_rows, 1)):
                errors.append(
                    f"scales shape {s_entry.shape} != expected ({plan.total_rows},)"
                )
    elif w_entry.dtype in FLOAT_DTYPES:
        packed_dtype = w_entry.dtype.lower()
        scale_dtype = None
        if s_entry is not None:
            errors.append(f"float PLE file should not contain 'scales' (found {s_entry.dtype})")
    else:
        raise ValueError(f"{packed_path}: unsupported weight dtype {w_entry.dtype}")

    # Verify preserved I64 hash buffers byte-for-byte.
    verified_bufs: List[str] = []
    for canon in HASH_BUFFER_CANONICAL_NAMES:
        if canon in plan.hash_buffers:
            src_spec = plan.hash_buffers[canon]
            if canon not in hdr.tensors:
                errors.append(f"missing preserved I64 buffer {canon!r}")
                continue
            dst_entry = hdr.tensors[canon]
            if dst_entry.dtype != "I64" or dst_entry.shape != src_spec.entry.shape:
                errors.append(
                    f"hash buffer {canon!r} mismatch: got {dst_entry.dtype} {dst_entry.shape}, "
                    f"expected I64 {src_spec.entry.shape}"
                )
                continue
            src_bytes = _read_hash_buffer_bytes(src_spec)
            with packed_path.open("rb") as fp:
                fp.seek(hdr.data_start + dst_entry.begin)
                dst_bytes = fp.read(dst_entry.nbytes)
            if src_bytes != dst_bytes:
                errors.append(f"hash buffer {canon!r} bytes differ from source")
            else:
                verified_bufs.append(canon)

    # Select deterministic boundary + random rows for spot-checking.
    row_set: set[int] = {0, plan.total_rows - 1}
    for s in plan.shards:
        row_set.add(s.start_row)
        row_set.add(s.start_row + s.rows - 1)
    rng = random.Random(seed)
    target_count = min(plan.total_rows, max(samples, len(row_set)))
    if target_count >= plan.total_rows:
        chosen_rows = list(range(plan.total_rows))
    else:
        while len(row_set) < target_count:
            row_set.add(rng.randrange(plan.total_rows))
        chosen_rows = sorted(row_set)

    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    max_abs_err = 0.0

    if not errors:
        with packed_path.open("rb") as packed_fp:
            for global_row in chosen_rows:
                shard = _find_shard_for_row(plan.shards, global_row)
                local_row = global_row - shard.start_row
                ref_row = _read_single_row_f32(
                    shard.file_path,
                    shard.data_start,
                    shard.entry,
                    local_row,
                    plan.head_dim,
                )
                got_row = _read_packed_row_f32(
                    packed_fp, hdr, w_entry, s_entry, global_row, plan.head_dim
                )
                for a, b in zip(ref_row, got_row):
                    err = a - b
                    ae = -err if err < 0.0 else err
                    if ae > max_abs_err:
                        max_abs_err = ae
                    sum_sq_err += err * err
                    sum_sq_ref += a * a

    total_checked_elems = len(chosen_rows) * plan.head_dim
    rms_err = math.sqrt(sum_sq_err / total_checked_elems) if total_checked_elems > 0 else 0.0
    rel_rms = math.sqrt(sum_sq_err / sum_sq_ref) if sum_sq_ref > 0.0 else 0.0

    if max_rel_rms is None:
        if packed_dtype == "q8":
            max_rel_rms = 0.01
        elif all(s.entry.dtype == "BF16" for s in plan.shards) and packed_dtype == "bf16":
            max_rel_rms = 0.0
        else:
            max_rel_rms = 0.01

    if rel_rms > max_rel_rms:
        errors.append(
            f"spot-check rel_rms {rel_rms:.6f} exceeds limit {max_rel_rms:.6f}"
        )

    return VerifyReport(
        packed_path=packed_path,
        dtype=packed_dtype,
        scale_dtype=scale_dtype,
        total_rows=plan.total_rows,
        head_dim=plan.head_dim,
        samples_checked=len(chosen_rows),
        rel_rms=rel_rms,
        rms_err=rms_err,
        max_abs_err=max_abs_err,
        verified_i64_buffers=tuple(verified_bufs),
        passed=(len(errors) == 0),
        errors=tuple(errors),
    )


# ---------------------------------------------------------------------------
# Synthetic 4-shard fixture & selftest
# ---------------------------------------------------------------------------


def synthesize_tiny_bf16_ple_dir(
    dst_dir: Path,
    *,
    num_shards: int = 4,
    rows_per_shard: int = 128,
    head_dim: int = 128,
    seed: int = 20261204,
    include_edge_rows: bool = True,
) -> Dict[str, Any]:
    """Creates a realistic multi-shard HF BF16 PLE directory with index.json & I64 hash buffers.

    Layout mirrors official ``Qwen/Qwen4-35B-A3B``:
    - PLE shards ``shard_0 .. shard_{N-1}`` split across 2 safetensors shard files
    - ``I64`` hash buffers (``layer_multipliers [3]``, ``ngram_heads_offsets [16]``,
      ``ngram_heads_vocab_sizes [16]``) placed in a final separate shard file
    - ``model.safetensors.index.json`` mapping every tensor to its shard file
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    prefix = "model.language_model.layers.1.ple"
    total_rows = num_shards * rows_per_shard

    # Split shard_0..shard_{N-1} across 2 data files + 1 metadata/buffers file (3 files total).
    mid = max(1, num_shards // 2)
    file1_tensors: List[Tuple[str, str, Sequence[int], bytes]] = []
    file2_tensors: List[Tuple[str, str, Sequence[int], bytes]] = []
    weight_map: Dict[str, str] = {}

    f1_name = "model-00001-of-00003.safetensors"
    f2_name = "model-00002-of-00003.safetensors"
    f3_name = "model-00003-of-00003.safetensors"

    for s in range(num_shards):
        buf = bytearray(rows_per_shard * head_dim * 2)
        for r in range(rows_per_shard):
            global_r = s * rows_per_shard + r
            for c in range(head_dim):
                if include_edge_rows and global_r == 0:
                    val = 0.0  # All-zero row edge case
                elif include_edge_rows and global_r == 1:
                    val = 1e-12 * ((c % 3) - 1)  # Ultra-tiny subnormal row edge case
                elif include_edge_rows and global_r == 2:
                    val = 1.5 * math.sin(c * 0.27 + 0.1)  # Larger magnitude bounded row
                else:
                    # Uniform [-0.25, 0.25], matching crates/model-qwen4/src/toypack.rs::rand_f32_vec.
                    val = rng.uniform(-0.25, 0.25)
                u16 = _f32_to_bf16_u16_scalar(val)
                struct.pack_into("<H", buf, (r * head_dim + c) * 2, u16)
        tname = f"{prefix}.ngram_embedding.shard_{s}.weight"
        item = (tname, "BF16", (rows_per_shard, head_dim), bytes(buf))
        if s < mid:
            file1_tensors.append(item)
            weight_map[tname] = f1_name
        else:
            file2_tensors.append(item)
            weight_map[tname] = f2_name

    # Realistic 64-bit I64 hash buffers (including > 2^53 odd positive multipliers).
    layer_multipliers = [
        4_519_027_419_123_456_789,
        1_987_654_321_987_654_321,
        7_331_229_117_553_991_003,
    ]
    # Partition total_rows across 16 heads cleanly.
    base_vs = total_rows // 16
    vocab_sizes = [base_vs for _ in range(16)]
    offsets: List[int] = []
    acc = 0
    for vs in vocab_sizes:
        offsets.append(acc)
        acc += vs

    file3_tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
        (
            f"{prefix}.layer_multipliers",
            "I64",
            (len(layer_multipliers),),
            struct.pack(f"<{len(layer_multipliers)}q", *layer_multipliers),
        ),
        (
            f"{prefix}.ngram_heads_offsets",
            "I64",
            (len(offsets),),
            struct.pack(f"<{len(offsets)}q", *offsets),
        ),
        (
            f"{prefix}.ngram_heads_vocab_sizes",
            "I64",
            (len(vocab_sizes),),
            struct.pack(f"<{len(vocab_sizes)}q", *vocab_sizes),
        ),
    ]
    for tname, _, _, _ in file3_tensors:
        weight_map[tname] = f3_name

    write_safetensors_file(dst_dir / f1_name, file1_tensors)
    write_safetensors_file(dst_dir / f2_name, file2_tensors)
    write_safetensors_file(dst_dir / f3_name, file3_tensors)

    total_bytes = sum(
        len(t[3]) for t in (*file1_tensors, *file2_tensors, *file3_tensors)
    )
    index_obj = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "num_shards": num_shards,
        "rows_per_shard": rows_per_shard,
        "total_rows": total_rows,
        "head_dim": head_dim,
        "layer_multipliers": layer_multipliers,
        "ngram_heads_offsets": offsets,
        "ngram_heads_vocab_sizes": vocab_sizes,
    }


def run_selftest(tmp_dir: Path, *, use_numpy: Optional[bool] = None, quiet: bool = False) -> int:
    """Synthesizes a 4-shard BF16 PLE directory in ``tmp_dir``, packs to Q8 & BF16, and verifies both."""
    src_dir = tmp_dir / "src_bf16_4shard"
    q8_path = tmp_dir / "ple_ngram_q8.safetensors"
    bf16_path = tmp_dir / "ple_ngram_bf16.safetensors"

    synthesize_tiny_bf16_ple_dir(src_dir, num_shards=4, rows_per_shard=128, head_dim=128)

    q8_rep = pack_ple(
        src_dir,
        q8_path,
        dtype="q8",
        scale_dtype="f16",
        chunk_rows=64,
        use_numpy=use_numpy,
        quiet=quiet,
    )
    if q8_rep.rel_rms >= 0.004:
        raise RuntimeError(
            f"selftest Q8 rel_rms {q8_rep.rel_rms:.6f} >= 0.004 (0.4%)"
        )
    q8_ver = verify_ple(src_dir, q8_path, samples=128, max_rel_rms=0.0045)
    if not q8_ver.passed:
        raise RuntimeError(f"selftest Q8 verify failed: {q8_ver.errors}")

    bf16_rep = pack_ple(
        src_dir,
        bf16_path,
        dtype="bf16",
        chunk_rows=64,
        use_numpy=use_numpy,
        quiet=quiet,
    )
    if bf16_rep.max_abs_err != 0.0:
        raise RuntimeError(
            f"selftest BF16 max_abs_err {bf16_rep.max_abs_err} != 0.0"
        )
    bf16_ver = verify_ple(src_dir, bf16_path, samples=128, max_rel_rms=0.0)
    if not bf16_ver.passed:
        raise RuntimeError(f"selftest BF16 verify failed: {bf16_ver.errors}")

    if not quiet:
        print(
            f"SELFTEST PASS ({q8_rep.backend}): "
            f"Q8 rel_rms={q8_rep.rel_rms * 100:.4f}% max_abs={q8_rep.max_abs_err:.6f} "
            f"size={q8_rep.output_bytes:,}B sha256={q8_rep.sha256[:16]}... | "
            f"BF16 max_abs={bf16_rep.max_abs_err:.1f} buffers={list(q8_rep.preserved_i64_buffers)}"
        )
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _format_pack_report(rep: PackReport) -> str:
    return (
        f"Packed Qwen4 PLE ({rep.dtype.upper()}"
        + (f", scales={rep.scale_dtype}" if rep.scale_dtype else "")
        + f", backend={rep.backend}):\n"
        f"  output:      {rep.output_path}\n"
        f"  shape:       [{rep.total_rows:,}, {rep.head_dim}] ({rep.num_source_shards} source shards)\n"
        f"  size:        {rep.output_bytes:,} bytes ({rep.output_gib:.3f} GiB)\n"
        f"  rel_rms:     {rep.rel_rms * 100:.4f}% (rms={rep.rms_err:.6g}, max_abs={rep.max_abs_err:.6g})\n"
        f"  i64_buffers: {', '.join(rep.preserved_i64_buffers) if rep.preserved_i64_buffers else 'none'}\n"
        f"  sha256:      {rep.sha256}\n"
        f"  elapsed:     {rep.elapsed_sec:.2f}s"
    )


def _format_verify_report(ver: VerifyReport) -> str:
    status = "PASS" if ver.passed else "FAIL"
    lines = [
        f"Verify Qwen4 PLE [{status}]: {ver.packed_path}",
        f"  dtype:       {ver.dtype.upper()}"
        + (f" (scales={ver.scale_dtype})" if ver.scale_dtype else ""),
        f"  shape:       [{ver.total_rows:,}, {ver.head_dim}]",
        f"  samples:     {ver.samples_checked:,} rows",
        f"  rel_rms:     {ver.rel_rms * 100:.4f}% (rms={ver.rms_err:.6g}, max_abs={ver.max_abs_err:.6g})",
        f"  i64_buffers: {', '.join(ver.verified_i64_buffers) if ver.verified_i64_buffers else 'none'}",
    ]
    for err in ver.errors:
        lines.append(f"  ERROR:       {err}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Stream official Qwen4-35B-A3B BF16 PLE shards into a single standalone lossless "
            "ple_ngram_q8.safetensors (or ple_ngram_bf16.safetensors) matching crates/model-qwen4."
        )
    )
    p.add_argument(
        "--input",
        type=Path,
        help="Source directory containing Qwen4 safetensors shards (or single PLE safetensors file).",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="Output safetensors path (e.g. ple_ngram_q8.safetensors) or target file for --verify.",
    )
    p.add_argument(
        "--packed",
        type=Path,
        help="Alias for --output when running --verify.",
    )
    p.add_argument(
        "--dtype",
        choices=("q8", "bf16"),
        default="q8",
        help="Output PLE storage dtype: lossless symmetric per-row Q8 (default) or consolidated BF16.",
    )
    p.add_argument(
        "--scale-dtype",
        choices=("f16", "f32", "bf16"),
        default="f16",
        help="Per-row scale dtype for --dtype q8 (default: f16, matching model-qwen4 toypack.rs).",
    )
    p.add_argument(
        "--chunk-rows",
        type=int,
        default=DEFAULT_CHUNK_ROWS,
        help=f"Rows streamed per chunk (default: {DEFAULT_CHUNK_ROWS}).",
    )
    p.add_argument(
        "--layer",
        type=int,
        default=None,
        help="0-indexed PLE layer ID if source contains multiple PLE layers (default: auto-detect).",
    )
    p.add_argument(
        "--no-hash-buffers",
        action="store_true",
        help="Do not copy I64 PLE hash buffers (layer_multipliers, offsets, vocab_sizes).",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Verify an existing packed PLE file (--output or --packed) against --input shards.",
    )
    p.add_argument(
        "--verify-after",
        action="store_true",
        help="Run spot-check verification immediately after packing.",
    )
    p.add_argument(
        "--verify-samples",
        type=int,
        default=256,
        help="Number of random + boundary rows to spot-check in --verify mode (default: 256).",
    )
    p.add_argument(
        "--max-rel-rms",
        type=float,
        default=None,
        help="Optional custom relative RMS error ceiling for --verify (default: 0.01 for Q8, 0.0 for BF16).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Deterministic seed for --verify row sampling (default: 1234).",
    )
    p.add_argument(
        "--selftest",
        type=Path,
        default=None,
        metavar="TMP_DIR",
        help="Synthesize a 4-shard BF16 PLE directory inside TMP_DIR, pack Q8 & BF16, and verify.",
    )
    p.add_argument(
        "--pure-python",
        action="store_true",
        help="Force pure-Python + struct path even when numpy is installed.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON summary to stdout.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress logs on stderr.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    use_numpy: Optional[bool] = False if args.pure_python else None

    if args.selftest is not None:
        return run_selftest(args.selftest, use_numpy=use_numpy, quiet=args.quiet)

    if args.verify:
        packed = args.packed or args.output
        if args.input is None or packed is None:
            parser.error("--verify requires --input and --output (or --packed)")
        ver = verify_ple(
            args.input,
            packed,
            samples=args.verify_samples,
            seed=args.seed,
            max_rel_rms=args.max_rel_rms,
            layer=args.layer,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "packed_path": str(ver.packed_path),
                        "dtype": ver.dtype,
                        "scale_dtype": ver.scale_dtype,
                        "total_rows": ver.total_rows,
                        "head_dim": ver.head_dim,
                        "samples_checked": ver.samples_checked,
                        "rel_rms": ver.rel_rms,
                        "rms_err": ver.rms_err,
                        "max_abs_err": ver.max_abs_err,
                        "verified_i64_buffers": list(ver.verified_i64_buffers),
                        "passed": ver.passed,
                        "errors": list(ver.errors),
                    },
                    indent=2,
                )
            )
        else:
            print(_format_verify_report(ver))
        return 0 if ver.passed else 1

    if args.input is None or args.output is None:
        parser.error("packing requires --input and --output (or pass --selftest TMP_DIR)")

    rep = pack_ple(
        args.input,
        args.output,
        dtype=args.dtype,
        scale_dtype=args.scale_dtype,
        chunk_rows=args.chunk_rows,
        layer=args.layer,
        use_numpy=use_numpy,
        include_hash_buffers=not args.no_hash_buffers,
        quiet=args.quiet,
    )
    ver_after: Optional[VerifyReport] = None
    if args.verify_after:
        ver_after = verify_ple(
            args.input,
            args.output,
            samples=args.verify_samples,
            seed=args.seed,
            max_rel_rms=args.max_rel_rms,
            layer=args.layer,
        )

    if args.json:
        payload: Dict[str, Any] = {
            "output_path": str(rep.output_path),
            "dtype": rep.dtype,
            "scale_dtype": rep.scale_dtype,
            "total_rows": rep.total_rows,
            "head_dim": rep.head_dim,
            "num_source_shards": rep.num_source_shards,
            "output_bytes": rep.output_bytes,
            "output_gib": rep.output_gib,
            "rel_rms": rep.rel_rms,
            "rms_err": rep.rms_err,
            "max_abs_err": rep.max_abs_err,
            "sha256": rep.sha256,
            "preserved_i64_buffers": list(rep.preserved_i64_buffers),
            "backend": rep.backend,
            "elapsed_sec": rep.elapsed_sec,
        }
        if ver_after is not None:
            payload["verify"] = {
                "passed": ver_after.passed,
                "samples_checked": ver_after.samples_checked,
                "rel_rms": ver_after.rel_rms,
                "max_abs_err": ver_after.max_abs_err,
                "errors": list(ver_after.errors),
            }
        print(json.dumps(payload, indent=2))
    else:
        print(_format_pack_report(rep))
        if ver_after is not None:
            print(_format_verify_report(ver_after))

    if ver_after is not None and not ver_after.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
