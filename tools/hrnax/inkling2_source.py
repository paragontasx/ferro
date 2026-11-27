"""Streaming safetensors reader and native Inkling 2 Mini expert dequantizer.

Supports:
  - Sharded (`model.safetensors.index.json`) and single-file (`model.safetensors`) checkpoints.
  - Zero-copy mmap safetensors loading of ALL dtypes (`BF16`, `F16`, `F32`, `I8`, `U8`, `F8_E4M3`,
    `I32`) without requiring `torch` or `ml_dtypes` (and also interoperable with PyTorch).
  - Exact on-the-fly dequantization of native Inkling 2 Mini experts (`pack_facts.rs:344-400, 494-539`):
      * NVFP4: OCP E2M1 nibbles (lo=even, hi=odd) + E4M3 block-16 scales + outer FP32 scale
        (`*_scale_2` or `*_amax / *_outer_scale_denominator`)
      * MXFP8: OCP E4M3 bytes + E8M0 block-32 scales (`2^(b - 127)`)
      * Alternating even=gate / odd=up rows in `w13_weight`
      * Chunked expert iteration (`chunk_experts=32`) to keep peak layer RAM < 4 GB.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

DTYPE_SIZES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def build_e4m3_lut_f32():
    """Exact 256-entry OCP FP8 E4M3 -> float32 lookup table matching `pack_facts.rs:352-361`."""
    import numpy as np

    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = float(b & 0x07)
        if exp == 0:
            val = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            val = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[b] = np.float32(val)
    return lut


def build_e2m1_lut_f32():
    """Exact 16-entry OCP FP4 E2M1 -> float32 lookup table matching `pack_facts.rs:345-349`."""
    import numpy as np

    return np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )


def build_e8m0_lut_f32():
    """Exact 256-entry OCP E8M0 scale -> float32 table (`2^(b - 127)` for 0..254, NaN for 255)."""
    import numpy as np

    lut = np.empty(256, dtype=np.float32)
    for b in range(255):
        lut[b] = np.float32(2.0 ** (b - 127))
    lut[255] = np.float32(np.nan)
    return lut


_E4M3_LUT = None
_E2M1_LUT = None
_E8M0_LUT = None


def _luts():
    global _E4M3_LUT, _E2M1_LUT, _E8M0_LUT
    if _E4M3_LUT is None:
        _E4M3_LUT = build_e4m3_lut_f32()
        _E2M1_LUT = build_e2m1_lut_f32()
        _E8M0_LUT = build_e8m0_lut_f32()
    return _E2M1_LUT, _E4M3_LUT, _E8M0_LUT


def bf16_bytes_to_f32_np(raw: memoryview, shape: Tuple[int, ...]):
    """Convert raw little-endian BF16 bytes to float32 NumPy array."""
    import numpy as np

    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16_bytes_np(arr) -> bytes:
    """Round float32/float64 array to IEEE round-to-nearest-even BF16 little-endian bytes."""
    import numpy as np

    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    # Round-to-nearest-even: add 0x7FFF + lsb of upper 16 bits, then shift right by 16.
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    u16 = (rounded >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


@dataclass(frozen=True)
class TensorMeta:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    shard: str
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start


class SafetensorsStore:
    """Zero-copy mmap reader over a sharded or single-file `.safetensors` directory."""

    def __init__(self, checkpoint_dir: str) -> None:
        self.root = os.path.abspath(checkpoint_dir)
        self._files: Dict[str, Tuple[object, mmap.mmap, int]] = {}
        self.tensors: Dict[str, TensorMeta] = {}
        self.shard_names: List[str] = []

        index_path = os.path.join(self.root, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            shard_set = sorted(set(idx["weight_map"].values()))
        else:
            shard_set = sorted(
                fn
                for fn in os.listdir(self.root)
                if fn.endswith(".safetensors") and fn != "mtp.safetensors"
            )
        if not shard_set:
            raise FileNotFoundError(f"no .safetensors shards found in {self.root}")

        self.shard_names = shard_set
        for sname in shard_set:
            spath = os.path.join(self.root, sname)
            fh = open(spath, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
            data_base = 8 + hdr_len
            self._files[sname] = (fh, mm, data_base)
            for tname, info in hdr.items():
                if tname == "__metadata__":
                    continue
                off0, off1 = info["data_offsets"]
                self.tensors[tname] = TensorMeta(
                    name=tname,
                    dtype=info["dtype"],
                    shape=tuple(int(d) for d in info["shape"]),
                    shard=sname,
                    data_start=data_base + int(off0),
                    data_end=data_base + int(off1),
                )

    def close(self) -> None:
        for fh, mm, _ in self._files.values():
            mm.close()
            fh.close()
        self._files.clear()

    def __enter__(self) -> "SafetensorsStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def has(self, name: str) -> bool:
        return name in self.tensors

    def meta(self, name: str) -> TensorMeta:
        return self.tensors[name]

    def raw_bytes(self, name: str) -> bytes:
        m = self.tensors[name]
        _, mm, _ = self._files[m.shard]
        return mm[m.data_start : m.data_end]

    def raw_slice(self, name: str, byte_offset: int, byte_len: int) -> memoryview:
        m = self.tensors[name]
        _, mm, _ = self._files[m.shard]
        return memoryview(mm)[m.data_start + byte_offset : m.data_start + byte_offset + byte_len]

    def load_f32_np(self, name: str):
        """Load any supported plain tensor (`BF16`, `F16`, `F32`, `F64`, `I8`, `U8`) as float32 NumPy."""
        import numpy as np

        m = self.tensors[name]
        _, mm, _ = self._files[m.shard]
        view = memoryview(mm)[m.data_start : m.data_end]
        dt = m.dtype
        if dt == "BF16":
            return bf16_bytes_to_f32_np(view, m.shape)
        if dt == "F16":
            return np.frombuffer(view, dtype="<f2").reshape(m.shape).astype(np.float32)
        if dt == "F32":
            return np.frombuffer(view, dtype="<f4").reshape(m.shape).copy()
        if dt == "F64":
            return np.frombuffer(view, dtype="<f8").reshape(m.shape).astype(np.float32)
        if dt == "I8":
            return np.frombuffer(view, dtype=np.int8).reshape(m.shape).astype(np.float32)
        if dt == "U8":
            return np.frombuffer(view, dtype=np.uint8).reshape(m.shape).astype(np.float32)
        if dt == "F8_E4M3":
            _, e4m3_lut, _ = _luts()
            u8 = np.frombuffer(view, dtype=np.uint8).reshape(m.shape)
            return e4m3_lut[u8]
        raise ValueError(f"unsupported dtype {dt} for float32 load of {name}")

    def load_raw_np(self, name: str):
        """Load tensor as exact raw NumPy dtype (`U8` for F8_E4M3/BF16-u16 if needed)."""
        import numpy as np

        m = self.tensors[name]
        _, mm, _ = self._files[m.shard]
        view = memoryview(mm)[m.data_start : m.data_end]
        dt_map = {
            "U8": np.uint8,
            "I8": np.int8,
            "F8_E4M3": np.uint8,
            "F8_E5M2": np.uint8,
            "F16": "<f2",
            "BF16": "<u2",
            "F32": "<f4",
            "I32": "<i4",
            "U32": "<u4",
        }
        if m.dtype not in dt_map:
            raise ValueError(f"unsupported raw dtype {m.dtype} for {name}")
        return np.frombuffer(view, dtype=dt_map[m.dtype]).reshape(m.shape).copy()

    def load_raw_slice_axis0_np(self, name: str, i0: int, i1: int):
        """Load axis-0 slice `[i0:i1)` of a tensor directly from mmap without reading the full tensor."""
        import numpy as np

        m = self.tensors[name]
        if not m.shape:
            raise ValueError(f"cannot slice scalar tensor {name}")
        dt_map = {
            "U8": np.uint8,
            "I8": np.int8,
            "F8_E4M3": np.uint8,
            "F8_E5M2": np.uint8,
            "F16": "<f2",
            "BF16": "<u2",
            "F32": "<f4",
            "I32": "<i4",
            "U32": "<u4",
        }
        if m.dtype not in dt_map:
            raise ValueError(f"unsupported raw dtype {m.dtype} for {name}")
        row_elems = 1
        for d in m.shape[1:]:
            row_elems *= d
        row_bytes = row_elems * DTYPE_SIZES[m.dtype]
        view = self.raw_slice(name, i0 * row_bytes, (i1 - i0) * row_bytes)
        return np.frombuffer(view, dtype=dt_map[m.dtype]).reshape((i1 - i0, *m.shape[1:])).copy()


def _load_scale_2_slice(store: SafetensorsStore, scale2_name: str, e0: int, e1: int):
    import numpy as np

    if store.has(scale2_name):
        s2 = store.load_f32_np(scale2_name)
        if s2.ndim == 0 or s2.size == 1:
            val = float(s2.reshape(-1)[0])
            return np.full((e1 - e0, 1, 1), val, dtype=np.float32)
        return s2.reshape(-1)[e0:e1].reshape(e1 - e0, 1, 1).astype(np.float32)

    if scale2_name.endswith("_scale_2"):
        base = scale2_name[: -len("_scale_2")]
        amax_name = f"{base}_amax"
        denom_name = f"{base}_outer_scale_denominator"
        has_amax = store.has(amax_name)
        has_denom = store.has(denom_name)
        if has_amax and has_denom:
            amax = store.load_f32_np(amax_name).reshape(-1)
            denom = float(store.load_f32_np(denom_name).reshape(-1)[0])
            if denom == 0.0:
                raise ValueError(f"{denom_name} must be non-zero")
            if amax.size == 1:
                val = float(amax[0]) / denom
                return np.full((e1 - e0, 1, 1), val, dtype=np.float32)
            return (amax[e0:e1] / denom).reshape(e1 - e0, 1, 1).astype(np.float32)
        if has_amax != has_denom:
            missing = denom_name if has_amax else amax_name
            present = amax_name if has_amax else denom_name
            raise KeyError(
                f"incomplete NVFP4 outer scale metadata: found {present} without {missing}"
            )

    return np.ones((e1 - e0, 1, 1), dtype=np.float32)


def detect_expert_format(store: SafetensorsStore, layer: int, hidden: int) -> str:
    """Return one of `'nvfp4'`, `'mxfp8'`, `'bf16_stacked'`, or `'hrnax'` for layer `layer`."""
    prefix = f"model.llm.layers.{layer}.mlp.experts"
    if store.has(f"{prefix}.gate_up.hrq_w"):
        return "hrnax"
    w13 = f"{prefix}.w13_weight"
    if not store.has(w13):
        raise KeyError(f"missing expert weights at layer {layer} ({w13})")
    m = store.meta(w13)
    if m.dtype in ("BF16", "F16", "F32"):
        return "bf16_stacked"
    # Native Inkling 2 Mini: shape [E, 2*inter, hidden/2] (NVFP4) vs [E, 2*inter, hidden] (MXFP8).
    row_bytes = m.nbytes // (m.shape[0] * m.shape[1])
    if row_bytes * 2 == hidden:
        return "nvfp4"
    if row_bytes == hidden:
        return "mxfp8"
    raise ValueError(
        f"{w13}: unexpected row_bytes={row_bytes} for hidden={hidden} (shape={m.shape}, dtype={m.dtype})"
    )


def dequantize_native_expert_chunk_np(
    store: SafetensorsStore,
    layer: int,
    proj: str,
    e0: int,
    e1: int,
    hidden: int,
    inter: int,
):
    """Dequantize experts `[e0:e1)` for `proj in {'w13', 'w2'}` to float32 `[chunk, out, in]`.

    Exact native Inkling 2 Mini layout (`pack_facts.rs:344-400, 494-539`):
      - `w13`: `[E, 2*inter, hidden]` with alternating even=gate, odd=up rows.
      - `w2`:  `[E, hidden, inter]`.
      - NVFP4: E2M1 nibbles (lo=even col, hi=odd col) * E4M3 block-16 scales * FP32 `scale_2`.
      - MXFP8: E4M3 bytes * E8M0 block-32 scales (`2^(b - 127)`).
    """
    import numpy as np

    e2m1_lut, e4m3_lut, e8m0_lut = _luts()
    prefix = f"model.llm.layers.{layer}.mlp.experts"
    w_name = f"{prefix}.{proj}_weight"
    sc_name = f"{w_name}_scale"
    sc2_name = f"{w_name}_scale_2"

    m = store.meta(w_name)
    out_dim = 2 * inter if proj == "w13" else hidden
    in_dim = hidden if proj == "w13" else inter
    chunk = e1 - e0
    if m.shape[1] != out_dim:
        raise ValueError(f"{w_name}: shape {m.shape}, expected out_dim={out_dim}")

    if m.dtype in ("BF16", "F16", "F32"):
        elem_b = DTYPE_SIZES[m.dtype]
        exp_bytes = out_dim * in_dim * elem_b
        view = store.raw_slice(w_name, e0 * exp_bytes, chunk * exp_bytes)
        if m.dtype == "BF16":
            return bf16_bytes_to_f32_np(view, (chunk, out_dim, in_dim))
        if m.dtype == "F16":
            return np.frombuffer(view, dtype="<f2").reshape(chunk, out_dim, in_dim).astype(np.float32)
        return np.frombuffer(view, dtype="<f4").reshape(chunk, out_dim, in_dim).copy()

    row_bytes = m.nbytes // (m.shape[0] * m.shape[1])
    exp_w_bytes = out_dim * row_bytes
    w_view = store.raw_slice(w_name, e0 * exp_w_bytes, chunk * exp_w_bytes)
    w_u8 = np.frombuffer(w_view, dtype=np.uint8).reshape(chunk, out_dim, row_bytes)

    sm = store.meta(sc_name)
    groups = sm.nbytes // (sm.shape[0] * sm.shape[1])
    exp_s_bytes = out_dim * groups
    s_view = store.raw_slice(sc_name, e0 * exp_s_bytes, chunk * exp_s_bytes)
    s_u8 = np.frombuffer(s_view, dtype=np.uint8).reshape(chunk, out_dim, groups)
    group_size = in_dim // groups

    if row_bytes * 2 == in_dim:
        # NVFP4: low nibble = even col, high nibble = odd col; E4M3 scales per 16; FP32 scale_2.
        lo = e2m1_lut[w_u8 & np.uint8(0x0F)]
        hi = e2m1_lut[(w_u8 >> np.uint8(4)) & np.uint8(0x0F)]
        vals = np.empty((chunk, out_dim, in_dim), dtype=np.float32)
        vals[..., 0::2] = lo
        vals[..., 1::2] = hi
        sc_f32 = e4m3_lut[s_u8]
        s2 = _load_scale_2_slice(store, sc2_name, e0, e1)
        out = (vals.reshape(chunk, out_dim, groups, group_size) * sc_f32[..., None]).reshape(
            chunk, out_dim, in_dim
        )
        return out * s2

    if row_bytes == in_dim:
        # MXFP8: OCP FP8 E4M3 weights + E8M0 scales per 32.
        vals = e4m3_lut[w_u8]
        sc_f32 = e8m0_lut[s_u8]
        return (vals.reshape(chunk, out_dim, groups, group_size) * sc_f32[..., None]).reshape(
            chunk, out_dim, in_dim
        )

    raise ValueError(f"{w_name}: cannot infer NVFP4/MXFP8 from row_bytes={row_bytes}, in_dim={in_dim}")


_TORCH_LUT_CACHE: Dict[str, Tuple[object, object, object]] = {}


def _luts_torch(device):
    import torch

    dev = torch.device(device)
    key = str(dev)
    cached = _TORCH_LUT_CACHE.get(key)
    if cached is None:
        e2m1_np, e4m3_np, e8m0_np = _luts()
        cached = (
            torch.from_numpy(e2m1_np.copy()).to(dev),
            torch.from_numpy(e4m3_np.copy()).to(dev),
            torch.from_numpy(e8m0_np.copy()).to(dev),
        )
        _TORCH_LUT_CACHE[key] = cached
    return cached


def dequantize_native_expert_chunk_torch(
    store: SafetensorsStore,
    layer: int,
    proj: str,
    e0: int,
    e1: int,
    hidden: int,
    inter: int,
    device: str = "cuda",
):
    """GPU-native PyTorch dequantizer for native Inkling 2 experts `[e0:e1)` -> float32 `[chunk, out, in]`.

    Transfers only raw packed `uint8` / `bf16` / `f16` bytes to `device` and performs E2M1/E4M3/E8M0
    LUT expansion and block scaling directly on GPU, matching `dequantize_native_expert_chunk_np`
    to `< 1e-6`.
    """
    import numpy as np
    import torch

    dev = torch.device(device)
    prefix = f"model.llm.layers.{layer}.mlp.experts"
    w_name = f"{prefix}.{proj}_weight"
    sc_name = f"{w_name}_scale"
    sc2_name = f"{w_name}_scale_2"

    m = store.meta(w_name)
    out_dim = 2 * inter if proj == "w13" else hidden
    in_dim = hidden if proj == "w13" else inter
    chunk = e1 - e0
    if m.shape[1] != out_dim:
        raise ValueError(f"{w_name}: shape {m.shape}, expected out_dim={out_dim}")

    if m.dtype in ("BF16", "F16", "F32"):
        elem_b = DTYPE_SIZES[m.dtype]
        exp_bytes = out_dim * in_dim * elem_b
        view = store.raw_slice(w_name, e0 * exp_bytes, chunk * exp_bytes)
        if m.dtype == "BF16":
            i16 = np.frombuffer(view, dtype="<i2").copy()
            return (
                torch.from_numpy(i16)
                .to(dev)
                .view(torch.bfloat16)
                .to(torch.float32)
                .reshape(chunk, out_dim, in_dim)
            )
        if m.dtype == "F16":
            f16 = np.frombuffer(view, dtype="<f2").copy()
            return torch.from_numpy(f16).to(dev).to(torch.float32).reshape(chunk, out_dim, in_dim)
        f32 = np.frombuffer(view, dtype="<f4").copy()
        return torch.from_numpy(f32).to(dev).reshape(chunk, out_dim, in_dim)

    e2m1_lut, e4m3_lut, e8m0_lut = _luts_torch(dev)
    row_bytes = m.nbytes // (m.shape[0] * m.shape[1])
    exp_w_bytes = out_dim * row_bytes
    w_view = store.raw_slice(w_name, e0 * exp_w_bytes, chunk * exp_w_bytes)
    w_u8 = np.frombuffer(w_view, dtype=np.uint8).reshape(chunk, out_dim, row_bytes).copy()
    w_t = torch.from_numpy(w_u8).to(dev)

    sm = store.meta(sc_name)
    groups = sm.nbytes // (sm.shape[0] * sm.shape[1])
    exp_s_bytes = out_dim * groups
    s_view = store.raw_slice(sc_name, e0 * exp_s_bytes, chunk * exp_s_bytes)
    s_u8 = np.frombuffer(s_view, dtype=np.uint8).reshape(chunk, out_dim, groups).copy()
    s_t = torch.from_numpy(s_u8).to(dev)
    group_size = in_dim // groups

    if row_bytes * 2 == in_dim:
        lo = e2m1_lut[(w_t & 0x0F).to(torch.long)]
        hi = e2m1_lut[((w_t >> 4) & 0x0F).to(torch.long)]
        vals = torch.empty((chunk, out_dim, in_dim), dtype=torch.float32, device=dev)
        vals[..., 0::2] = lo
        vals[..., 1::2] = hi
        sc_f32 = e4m3_lut[s_t.to(torch.long)]
        s2_np = _load_scale_2_slice(store, sc2_name, e0, e1)
        s2_t = torch.from_numpy(s2_np.copy()).to(dev)
        out = (vals.reshape(chunk, out_dim, groups, group_size) * sc_f32.unsqueeze(-1)).reshape(
            chunk, out_dim, in_dim
        )
        return out * s2_t

    if row_bytes == in_dim:
        vals = e4m3_lut[w_t.to(torch.long)]
        sc_f32 = e8m0_lut[s_t.to(torch.long)]
        return (vals.reshape(chunk, out_dim, groups, group_size) * sc_f32.unsqueeze(-1)).reshape(
            chunk, out_dim, in_dim
        )

    raise ValueError(f"{w_name}: cannot infer NVFP4/MXFP8 from row_bytes={row_bytes}, in_dim={in_dim}")


def iter_native_expert_chunks_np(
    store: SafetensorsStore,
    layer: int,
    proj: str,
    n_experts: int,
    hidden: int,
    inter: int,
    chunk_experts: int = 32,
) -> Iterator[Tuple[int, int, object]]:
    """Yield `(e0, e1, w_f32 [e1-e0, out, in])` chunks so peak RAM stays < 4 GB per layer."""
    for e0 in range(0, n_experts, chunk_experts):
        e1 = min(e0 + chunk_experts, n_experts)
        yield e0, e1, dequantize_native_expert_chunk_np(store, layer, proj, e0, e1, hidden, inter)


def load_config(checkpoint_dir: str) -> dict:
    with open(os.path.join(checkpoint_dir, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def is_full_layer(text_cfg: dict, layer: int) -> bool:
    return layer not in set(int(x) for x in text_cfg["local_layer_ids"])


def is_looped_layer(text_cfg: dict, layer: int) -> bool:
    lc = text_cfg["loop_config"]
    return int(lc["core_start"]) <= layer < int(lc["core_end"])


def visit_schedule(text_cfg: dict) -> List[Tuple[int, int, Optional[int]]]:
    """Return `[(visit_idx, layer_idx, pass_idx_or_None), ...]` matching `looprun.rs`."""
    lc = text_cfg["loop_config"]
    core_start = int(lc["core_start"])
    core_end = int(lc["core_end"])
    passes = int(lc["num_passes"])
    n_layers = int(text_cfg["num_hidden_layers"])
    out: List[Tuple[int, int, Optional[int]]] = []
    for l in range(0, core_start):
        out.append((len(out), l, None))
    for p in range(passes):
        for l in range(core_start, core_end):
            out.append((len(out), l, p))
    for l in range(core_end, n_layers):
        out.append((len(out), l, None))
    return out
