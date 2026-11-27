#!/usr/bin/env python3
"""Build an `hrnax-v3` pack from an `hrnax-v1` pack and the release checkpoint by byte copying.

Spec: `docs/HRNAX-V3-format.md`. Standard library only (no numpy, no torch): the packer never
decodes a weight, it copies bytes.

What it does
- Experts: every layer's release expert tensors (`mlp.experts.w13_weight*`, `w2_weight*`) are
  copied unchanged under their release names; the tier (`nvfp4` / `mxfp8`) is read from the codes
  dtype. The v1 pack's `gate_up` / `down` `.hrq_*` banks are dropped.
- Attention: `t8` layers keep the v1 pack's `.hrq_*` tensors; `--attn-bf16` layers take the
  release's BF16 `attn.{wq_du,...,wo_ud}.weight` instead (and drop that layer's `.hrq_*`).
- Every other tensor of the v1 pack is checked byte-identical (SHA-256) to the release tensor of
  the same name, then copied from the release. The router (`mlp.gate.weight` / `bias`) is one of
  them, so the expert order can never silently differ from the release banks.
- `.hrq_*` tensors (T8 attention, T8 head) are copied from the v1 pack.
- Every release tensor must end up in the pack, either copied or replaced by a v1 `.hrq_w` of the
  same base (`X.weight` <- `X.hrq_w`). Anything else fails the build.
- Writes `config.json` (v1 config with `quantization_config` replaced by v3 + `source`), shards,
  `model.safetensors.index.json`, `hrnax_v3_tensors.json` (SHA-256 and origin of every tensor),
  the v1 pack's tokenizer / template files, and `SHA256SUMS.txt`. No `._*` files.

Usage
    python3 -I tools/hrnax/native_pack.py --release DIR --base DIR --out DIR
        [--repo thinkingmachines/Inkling-2-Mini] [--attn-bf16 0-17] [--expect-tiers nvfp4:20,mxfp8:4]
        [--shard-gib 5] [--no-file-hashes]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

DTYPE_SIZES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
GIB = 1 << 30
COPY_CHUNK = 64 << 20
ATTN_PROJS = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud")
NATIVE_LEAVES = {
    "nvfp4": (
        "w13_weight", "w13_weight_scale", "w13_weight_amax", "w13_weight_outer_scale_denominator",
        "w2_weight", "w2_weight_scale", "w2_weight_amax", "w2_weight_outer_scale_denominator",
    ),
    "mxfp8": ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
}
# Files copied from the v1 pack besides weights (dereferenced if they are symlinks).
SIDE_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
)

RE_EXPERT_HRQ = re.compile(r"^(.*\.layers\.(\d+)\.mlp\.experts)\.(gate_up|down)\.hrq_(w|s|su)$")
RE_ATTN_HRQ = re.compile(r"^(.*\.layers\.(\d+)\.attn)\.[a-z_]+\.hrq_(w|s|su)$")
RE_NATIVE = re.compile(r"^(.*\.layers\.(\d+)\.mlp\.experts)\.(w13|w2)_weight[a-z_]*$")


class PackError(Exception):
    """The inputs cannot make a valid v3 pack (fail closed)."""


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    path: str  # absolute shard path
    offset: int  # absolute file offset of the first byte
    nbytes: int


def read_header(path: str) -> Tuple[Dict[str, dict], int]:
    """Return `(header without __metadata__, data start offset)` of one safetensors file."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise PackError(f"{path}: truncated header length")
        (n,) = struct.unpack("<Q", raw)
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


def load_tensors(directory: str, skip_files: Sequence[str] = ("mtp.safetensors",)) -> Dict[str, Tensor]:
    """All tensors of a pack/checkpoint directory (index-listed shards, or every `*.safetensors`)."""
    directory = os.path.abspath(directory)
    idx_path = os.path.join(directory, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    else:
        files = sorted(x for x in os.listdir(directory) if x.endswith(".safetensors"))
    files = [x for x in files if x not in skip_files and not x.startswith("._")]
    if not files:
        raise PackError(f"{directory}: no safetensors shards")
    out: Dict[str, Tensor] = {}
    for fn in files:
        path = os.path.realpath(os.path.join(directory, fn))
        hdr, start = read_header(path)
        for name, e in hdr.items():
            if name in out:
                raise PackError(f"{directory}: duplicate tensor {name}")
            b, en = e["data_offsets"]
            shape = tuple(int(d) for d in e["shape"])
            dt = e["dtype"]
            if dt not in DTYPE_SIZES:
                raise PackError(f"{name}: unknown dtype {dt}")
            count = 1
            for d in shape:
                count *= d
            if en - b != count * DTYPE_SIZES[dt]:
                raise PackError(f"{name}: {en - b} bytes for {dt} {list(shape)}")
            out[name] = Tensor(name, dt, shape, path, start + b, en - b)
    return out


def sha256_region(path: str, offset: int, nbytes: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        left = nbytes
        while left:
            buf = f.read(min(COPY_CHUNK, left))
            if not buf:
                raise PackError(f"{path}: short read at {offset + nbytes - left}")
            h.update(buf)
            left -= len(buf)
    return h.hexdigest()


def sha256_file(path: str) -> str:
    return sha256_region(path, 0, os.path.getsize(path))


def parse_layers(spec: str) -> Set[int]:
    """`"0-17,20"` -> {0..17, 20}."""
    out: Set[int] = set()
    for part in filter(None, (p.strip() for p in spec.split(","))):
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


@dataclass
class Planned:
    name: str
    src: Tensor
    origin: str  # "release" | "base"
    sha256: str = ""


@dataclass
class Plan:
    tensors: List[Planned]
    expert_tiers: List[str]
    attn_tiers: List[str]
    verified_plain: int
    notes: List[str] = field(default_factory=list)


def native_tier(release: Dict[str, Tensor], prefix: str) -> str:
    w13 = release.get(f"{prefix}.w13_weight")
    if w13 is None:
        raise PackError(f"{prefix}: release has no w13_weight")
    if w13.dtype == "U8":
        return "nvfp4"
    if w13.dtype == "F8_E4M3":
        return "mxfp8"
    raise PackError(f"{prefix}.w13_weight: dtype {w13.dtype} is neither NVFP4 (U8) nor MXFP8 (F8_E4M3)")


def plan_pack(
    release: Dict[str, Tensor],
    base: Dict[str, Tensor],
    attn_bf16: Set[int],
    hash_workers: int = 4,
) -> Plan:
    """Decide every output tensor and its source, and verify plain tensors byte-identical."""
    base_order = sorted(base.values(), key=lambda t: (t.path, t.offset))
    layers = sorted(
        {int(m.group(2)) for n in base for m in [RE_EXPERT_HRQ.match(n) or RE_ATTN_HRQ.match(n)] if m}
        | {int(m.group(2)) for n in release for m in [RE_NATIVE.match(n)] if m}
    )
    if not layers or layers != list(range(len(layers))):
        raise PackError(f"text layers must be 0..n-1, found {layers[:5]}...{layers[-3:]}")
    n_layers = len(layers)
    bad_bf16 = sorted(x for x in attn_bf16 if x >= n_layers)
    if bad_bf16:
        raise PackError(f"--attn-bf16 layers {bad_bf16} past the {n_layers} text layers")

    prefix_of: Dict[int, str] = {}
    for n in release:
        m = RE_NATIVE.match(n)
        if m:
            prefix_of[int(m.group(2))] = m.group(1)
    expert_tiers: List[str] = []
    for layer in range(n_layers):
        if layer not in prefix_of:
            raise PackError(f"layer {layer}: release has no native expert tensors")
        expert_tiers.append(native_tier(release, prefix_of[layer]))
    attn_tiers = ["bf16" if layer in attn_bf16 else "t8" for layer in range(n_layers)]

    out: List[Planned] = []
    used_release: Set[str] = set()
    emitted_experts: Set[int] = set()
    emitted_attn: Set[int] = set()
    plain_pairs: List[Tuple[Tensor, Tensor]] = []

    def emit_release(name: str) -> None:
        t = release.get(name)
        if t is None:
            raise PackError(f"release has no {name}")
        out.append(Planned(name, t, "release"))
        used_release.add(name)

    for t in base_order:
        n = t.name
        m = RE_EXPERT_HRQ.match(n)
        if m:
            layer = int(m.group(2))
            if layer not in emitted_experts:
                emitted_experts.add(layer)
                prefix = prefix_of[layer]
                for leaf in NATIVE_LEAVES[expert_tiers[layer]]:
                    emit_release(f"{prefix}.{leaf}")
            continue
        m = RE_ATTN_HRQ.match(n)
        if m and int(m.group(2)) in attn_bf16:
            layer = int(m.group(2))
            if layer not in emitted_attn:
                emitted_attn.add(layer)
                for proj in ATTN_PROJS:
                    emit_release(f"{m.group(1)}.{proj}.weight")
            continue
        if ".hrq_" in n:
            out.append(Planned(n, t, "base"))
            continue
        r = release.get(n)
        if r is None:
            raise PackError(f"v1 tensor {n} is not in the release (cannot verify it)")
        if (r.dtype, r.shape) != (t.dtype, t.shape):
            raise PackError(
                f"{n}: v1 {t.dtype} {list(t.shape)} vs release {r.dtype} {list(r.shape)}"
            )
        plain_pairs.append((t, r))
        out.append(Planned(n, r, "release"))
        used_release.add(n)

    missing_layers = sorted(set(range(n_layers)) - emitted_experts)
    if missing_layers:
        raise PackError(f"v1 pack has no expert bank for layers {missing_layers}")
    missing_attn = sorted(attn_bf16 - emitted_attn)
    if missing_attn:
        raise PackError(f"v1 pack has no attention .hrq_* tensors for --attn-bf16 layers {missing_attn}")

    # Every release tensor is either copied or replaced by a v1 `.hrq_w` of the same base.
    base_names = set(base)
    uncovered = []
    for n in release:
        if n in used_release:
            continue
        if n.endswith(".weight") and f"{n[: -len('.weight')]}.hrq_w" in base_names:
            continue
        m = RE_NATIVE.match(n)
        if m:  # an expert leaf the tier does not list
            uncovered.append(n)
            continue
        uncovered.append(n)
    if uncovered:
        raise PackError(
            f"{len(uncovered)} release tensors would be lost, e.g. {sorted(uncovered)[:5]}"
        )

    # Byte-identity of every plain tensor (v1 copy vs release), hashed in parallel.
    def pair_hash(pair: Tuple[Tensor, Tensor]) -> Tuple[str, str, str]:
        b, r = pair
        return b.name, sha256_region(b.path, b.offset, b.nbytes), sha256_region(r.path, r.offset, r.nbytes)

    mismatched = []
    release_hash: Dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=hash_workers) as ex:
        for name, hb, hr in ex.map(pair_hash, plain_pairs):
            release_hash[name] = hr
            if hb != hr:
                mismatched.append(name)
    if mismatched:
        raise PackError(
            f"{len(mismatched)} v1 plain tensors differ from the release, e.g. {sorted(mismatched)[:5]}"
        )
    for p in out:
        if p.name in release_hash:
            p.sha256 = release_hash[p.name]
    names = [p.name for p in out]
    if len(set(names)) != len(names):
        raise PackError("duplicate output tensor names")
    return Plan(out, expert_tiers, attn_tiers, len(plain_pairs))


def shard_groups(tensors: Sequence[Planned], max_bytes: int) -> List[List[Planned]]:
    groups: List[List[Planned]] = []
    cur: List[Planned] = []
    size = 0
    for p in tensors:
        if cur and size + p.src.nbytes > max_bytes:
            groups.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += p.src.nbytes
    if cur:
        groups.append(cur)
    return groups


def shard_header(group: Sequence[Planned]) -> bytes:
    header: Dict[str, dict] = {"__metadata__": {"format": "pt"}}
    cursor = 0
    for p in group:
        header[p.name] = {
            "dtype": p.src.dtype,
            "shape": list(p.src.shape),
            "data_offsets": [cursor, cursor + p.src.nbytes],
        }
        cursor += p.src.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)
    return struct.pack("<Q", len(raw)) + raw


def write_shard(path: str, group: Sequence[Planned]) -> str:
    """Stream-copy `group` into `path`; fill/verify each tensor's SHA-256; return the file SHA-256."""
    fh = hashlib.sha256()
    hdr = shard_header(group)
    with open(path, "wb") as out:
        out.write(hdr)
        fh.update(hdr)
        for p in group:
            th = hashlib.sha256()
            with open(p.src.path, "rb") as src:
                src.seek(p.src.offset)
                left = p.src.nbytes
                while left:
                    buf = src.read(min(COPY_CHUNK, left))
                    if not buf:
                        raise PackError(f"{p.src.path}: short read copying {p.name}")
                    out.write(buf)
                    th.update(buf)
                    fh.update(buf)
                    left -= len(buf)
            digest = th.hexdigest()
            if p.sha256 and p.sha256 != digest:
                raise PackError(f"{p.name}: bytes changed while copying")
            p.sha256 = digest
    return fh.hexdigest()


def v3_quantization_config(
    base_qcfg: dict, expert_tiers: List[str], attn_tiers: List[str], source: dict
) -> dict:
    if base_qcfg.get("quant_method") != "hrnax" or base_qcfg.get("format_version") != 1:
        raise PackError(f"base pack quantization_config is not hrnax v1: {base_qcfg}")
    if base_qcfg.get("int8_embed"):
        raise PackError("base pack has int8_embed (not admitted in v3 yet)")
    q = {
        k: base_qcfg[k]
        for k in ("quant_method", "scale_granularity", "rotation", "mid_riser", "act_dtype")
    }
    q["format_version"] = 3
    q["int8_embed"] = False
    q["expert_tiers"] = expert_tiers
    q["attn_tiers"] = attn_tiers
    q["source"] = source
    return q


def parse_expect(spec: str) -> List[str]:
    """`"nvfp4:20,mxfp8:4"` -> 20 x nvfp4 + 4 x mxfp8."""
    out: List[str] = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        tier, n = part.split(":")
        out.extend([tier] * int(n))
    return out


def build(
    release_dir: str,
    base_dir: str,
    out_dir: str,
    repo: str,
    attn_bf16: Set[int] = frozenset(),
    expect_tiers: Optional[List[str]] = None,
    shard_bytes: int = 5 * GIB,
    file_hashes: bool = True,
    log=print,
) -> dict:
    t0 = time.time()
    out_dir = os.path.abspath(out_dir)
    if os.path.exists(out_dir):
        raise PackError(f"{out_dir} exists (refusing to overwrite)")
    release = load_tensors(release_dir)
    base = load_tensors(base_dir)
    log(f"release {len(release)} tensors, v1 pack {len(base)} tensors")
    plan = plan_pack(release, base, set(attn_bf16))
    if expect_tiers is not None and plan.expert_tiers != expect_tiers:
        raise PackError(f"expert tiers {plan.expert_tiers} != expected {expect_tiers}")
    log(
        f"plan: {len(plan.tensors)} tensors, {plan.verified_plain} plain tensors byte-identical "
        f"to the release, expert tiers {plan.expert_tiers.count('nvfp4')} nvfp4 + "
        f"{plan.expert_tiers.count('mxfp8')} mxfp8, attn bf16 layers {sorted(attn_bf16)}"
    )

    with open(os.path.join(base_dir, "config.json"), encoding="utf-8") as f:
        base_cfg = json.load(f)
    source = {"repo": repo, "files": {}, "base_pack": {}}
    if file_hashes:
        rel_files = sorted({os.path.basename(t.path) for t in release.values()})
        base_files = sorted({os.path.basename(t.path) for t in base.values()})
        jobs = [("files", release_dir, fn) for fn in rel_files] + [
            ("base_pack", base_dir, fn) for fn in base_files
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for (key, d, fn), h in zip(
                jobs, ex.map(lambda j: sha256_file(os.path.realpath(os.path.join(j[1], j[2]))), jobs)
            ):
                source[key][fn] = h
        log(f"source file hashes done ({time.time() - t0:.0f} s)")
    cfg = dict(base_cfg)
    cfg["quantization_config"] = v3_quantization_config(
        base_cfg["quantization_config"], plan.expert_tiers, plan.attn_tiers, source
    )

    tmp = out_dir + ".partial"
    if os.path.exists(tmp):
        raise PackError(f"{tmp} exists (a previous build died; remove it first)")
    os.makedirs(tmp)
    groups = shard_groups(plan.tensors, shard_bytes)
    sums: Dict[str, str] = {}
    weight_map: Dict[str, str] = {}
    total = 0
    for i, g in enumerate(groups, start=1):
        fn = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        sums[fn] = write_shard(os.path.join(tmp, fn), g)
        for p in g:
            weight_map[p.name] = fn
            total += p.src.nbytes
        log(f"wrote {fn} ({sum(p.src.nbytes for p in g) / GIB:.3f} GiB, {time.time() - t0:.0f} s)")

    def write_json(fn: str, obj) -> None:
        with open(os.path.join(tmp, fn), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.write("\n")

    write_json("model.safetensors.index.json", {"metadata": {"total_size": total}, "weight_map": weight_map})
    write_json("config.json", cfg)
    write_json(
        "hrnax_v3_tensors.json",
        {
            p.name: {
                "sha256": p.sha256,
                "origin": f"{p.origin}:{os.path.basename(p.src.path)}",
                "dtype": p.src.dtype,
                "shape": list(p.src.shape),
                "bytes": p.src.nbytes,
            }
            for p in plan.tensors
        },
    )
    for fn in SIDE_FILES:
        src = os.path.join(base_dir, fn)
        if os.path.exists(src):
            shutil.copyfile(os.path.realpath(src), os.path.join(tmp, fn))
    dflash = os.path.join(base_dir, "dflash2")
    if os.path.isdir(dflash):
        os.symlink(os.path.realpath(dflash), os.path.join(tmp, "dflash2"))

    for fn in os.listdir(tmp):
        if fn.startswith("._"):
            os.remove(os.path.join(tmp, fn))
    regular = sorted(
        fn for fn in os.listdir(tmp)
        if os.path.isfile(os.path.join(tmp, fn)) and not os.path.islink(os.path.join(tmp, fn))
    )
    for fn in regular:
        if fn not in sums:
            sums[fn] = sha256_file(os.path.join(tmp, fn))
    with open(os.path.join(tmp, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for fn in regular:
            f.write(f"{sums[fn]}  {fn}\n")
    os.rename(tmp, out_dir)
    report = {
        "out": out_dir,
        "tensors": len(plan.tensors),
        "tensor_bytes": total,
        "tensor_gib": total / GIB,
        "shards": len(groups),
        "expert_tiers": plan.expert_tiers,
        "attn_tiers": plan.attn_tiers,
        "verified_plain": plan.verified_plain,
        "from_release": sum(1 for p in plan.tensors if p.origin == "release"),
        "from_base": sum(1 for p in plan.tensors if p.origin == "base"),
        "seconds": round(time.time() - t0, 1),
    }
    log(json.dumps(report))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, help="release checkpoint directory (read only)")
    ap.add_argument("--base", required=True, help="hrnax-v1 pack directory (read only)")
    ap.add_argument("--out", required=True, help="new pack directory (must not exist)")
    ap.add_argument("--repo", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--attn-bf16", default="", help="layers taking release BF16 attention, e.g. 0-17")
    ap.add_argument("--expect-tiers", default="", help="e.g. nvfp4:20,mxfp8:4 (fail if different)")
    ap.add_argument("--shard-gib", type=float, default=5.0)
    ap.add_argument("--no-file-hashes", action="store_true", help="skip whole-file source SHA-256")
    a = ap.parse_args(argv)
    try:
        build(
            a.release,
            a.base,
            a.out,
            a.repo,
            parse_layers(a.attn_bf16),
            parse_expect(a.expect_tiers) if a.expect_tiers else None,
            int(a.shard_gib * GIB),
            not a.no_file_hashes,
        )
    except PackError as e:
        print(f"native_pack: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
