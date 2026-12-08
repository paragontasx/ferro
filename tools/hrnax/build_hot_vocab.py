#!/usr/bin/env python3
"""Clean-room FR-Spec hot-vocab builder for DFlash2 (`hot_vocab.json`).

Counts token frequencies over a calibration corpus (pre-tokenized JSONL or raw text/chat JSONL
using pure-stdlib `tokenizer.json` BPE), pins 100% of special/added tokens `< valid_vocab`,
selects the top `N` tokens (default `65536`), verifies uniqueness and bounds, and writes
`hot_vocab.json`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

# Inkling 2 Mini structural control token IDs (kept in sync with `eval_kl.py`).
INKLING_STRUCTURAL_TOKEN_IDS: Tuple[int, ...] = (
    200004,  # <|content_text|>
    200006,  # <|content_model_end_sampling|>
    200008,  # <|content_thinking|>
    200010,  # <|end_message|>
    200049,  # <|content_invoke_tool_json|>
    200057,  # <|content_invoke_tool_text|>
)
INKLING_SPECIAL_RANGE_START: int = 200000
QWEN4_SPECIAL_RANGE_START: int = 248044
QWEN4_VOCAB_SIZE: int = 248320
DEFAULT_MIN_HOT_VOCAB_COVERAGE: float = 0.996


def _bytes_to_unicode() -> Dict[int, str]:
    """Invertible byte-to-printable-unicode map used by byte-level BPE `tokenizer.json`."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class StdlibTokenizer:
    """Minimal pure-stdlib `tokenizer.json` encoder (added_tokens + byte-level BPE)."""

    def __init__(self, tok_json: Dict[str, object]) -> None:
        self.added: Dict[str, int] = {}
        added_raw = tok_json.get("added_tokens") or []
        if isinstance(added_raw, list):
            for entry in added_raw:
                if isinstance(entry, dict) and "content" in entry and "id" in entry:
                    self.added[str(entry["content"])] = int(entry["id"])

        self.special_ids: Set[int] = set(self.added.values())
        model = tok_json.get("model") or {}
        if not isinstance(model, dict):
            model = {}
        vocab_raw = model.get("vocab") or {}
        self.vocab: Dict[str, int] = (
            {str(k): int(v) for k, v in vocab_raw.items()}
            if isinstance(vocab_raw, dict)
            else {}
        )
        merges_raw = model.get("merges") or []
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        if isinstance(merges_raw, list):
            for idx, m in enumerate(merges_raw):
                if isinstance(m, str):
                    parts = m.split(" ", 1)
                    if len(parts) == 2:
                        self.bpe_ranks[(parts[0], parts[1])] = idx
                elif isinstance(m, (list, tuple)) and len(m) == 2:
                    self.bpe_ranks[(str(m[0]), str(m[1]))] = idx

        self.byte_encoder = _bytes_to_unicode()
        self._bpe_cache: Dict[str, List[str]] = {}
        self._chunk_re = re.compile(r"\s+|\S+")
        if self.added:
            escaped = sorted((re.escape(k) for k in self.added), key=len, reverse=True)
            self._added_re: Optional[re.Pattern[str]] = re.compile(
                "(" + "|".join(escaped) + ")"
            )
        else:
            self._added_re = None

    def _bpe(self, token: str) -> List[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1 or not self.bpe_ranks:
            self._bpe_cache[token] = word
            return word
        while len(word) > 1:
            best_pair: Optional[Tuple[str, str]] = None
            best_rank: Optional[int] = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        self._bpe_cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        segments = (
            self._added_re.split(text) if self._added_re is not None else [text]
        )
        out: List[int] = []
        for seg in segments:
            if not seg:
                continue
            added_id = self.added.get(seg)
            if added_id is not None:
                out.append(added_id)
                continue
            for piece in self._chunk_re.findall(seg):
                if piece in self.vocab and not self.bpe_ranks:
                    out.append(self.vocab[piece])
                    continue
                encoded = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
                for sym in self._bpe(encoded):
                    tid = self.vocab.get(sym)
                    if tid is not None:
                        out.append(tid)
        return out


def _render_messages(messages: Sequence[Dict[str, object]]) -> str:
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, list):
            txt = "".join(
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            )
        else:
            txt = str(content)
        tag = {
            "system": "<|message_system|>",
            "user": "<|message_user|>",
            "assistant": "<|message_model|>",
            "tool": "<|message_tool|>",
        }.get(role, f"<|message_{role}|>")
        parts.append(f"{tag}<|content_text|>{txt}<|end_message|>")
    return "".join(parts)


def count_corpus_tokens(
    corpus_paths: Iterable[Path],
    tokenizer: StdlibTokenizer,
    valid_vocab: int,
) -> Tuple[Counter[int], int]:
    """Count token frequencies `< valid_vocab` across `.jsonl` or plain text corpus files."""
    counts: Counter[int] = Counter()
    total_tokens = 0
    for path in corpus_paths:
        is_jsonl = path.suffix.lower() == ".jsonl"
        with path.open("r", encoding="utf-8") as f:
            if is_jsonl:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    ids: Optional[List[int]] = None
                    if isinstance(row, dict):
                        for key in ("input_ids", "ids", "tokens"):
                            val = row.get(key)
                            if isinstance(val, list):
                                ids = [int(x) for x in val]
                                break
                        if ids is None:
                            if isinstance(row.get("messages"), list):
                                text = _render_messages(row["messages"])
                                ids = tokenizer.encode(text)
                            else:
                                for key in ("text", "prompt", "content"):
                                    if isinstance(row.get(key), str):
                                        ids = tokenizer.encode(row[key])
                                        break
                    elif isinstance(row, list):
                        ids = [int(x) for x in row]
                    if ids is None:
                        continue
                    for tid in ids:
                        if 0 <= tid < valid_vocab:
                            counts[tid] += 1
                            total_tokens += 1
            else:
                for line in f:
                    for tid in tokenizer.encode(line):
                        if 0 <= tid < valid_vocab:
                            counts[tid] += 1
                            total_tokens += 1
    return counts, total_tokens


def default_qwen4_pinned_ids(
    valid_vocab: int,
    tokenizer_special_ids: Iterable[int] = (),
    pin_bytes: bool = True,
) -> Set[int]:
    """Return pinned Qwen4 token IDs: `0..256` byte tokens + all Qwen4 special tokens (`>= 248044`)."""
    pinned: Set[int] = set()
    if pin_bytes:
        for tid in range(min(256, max(0, int(valid_vocab)))):
            pinned.add(tid)
    for tid in tokenizer_special_ids:
        ti = int(tid)
        if 0 <= ti < valid_vocab:
            pinned.add(ti)
    if valid_vocab >= QWEN4_SPECIAL_RANGE_START:
        for tid in range(QWEN4_SPECIAL_RANGE_START, valid_vocab):
            pinned.add(tid)
    return pinned


def load_qwen4_tokenizer_special_ids(model_dir: Path) -> Set[int]:
    """Read special/added token IDs from Qwen4 `tokenizer_config.json` (`added_tokens_decoder`)."""
    cfg_path = model_dir / "tokenizer_config.json" if model_dir.is_dir() else model_dir
    if not cfg_path.is_file():
        return set()
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    out: Set[int] = set()
    dec = raw.get("added_tokens_decoder")
    if isinstance(dec, dict):
        for k in dec:
            try:
                out.add(int(k))
            except ValueError:
                pass
    return out


def detect_hot_vocab_model_family(
    model_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    valid_vocab: Optional[int] = None,
) -> str:
    """Infer `'qwen4'` vs `'inkling2'` from `config.json`, cache manifest, or `valid_vocab`."""
    if model_dir is not None:
        base = model_dir if model_dir.is_dir() else model_dir.parent
        cfg_path = base / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                qcfg = cfg.get("quantization_config") or {}
                if str(qcfg.get("model_family", "")).lower() == "qwen4":
                    return "qwen4"
                mt = str(cfg.get("model_type", "")).lower()
                tmt = str((cfg.get("text_config") or {}).get("model_type", "")).lower()
                if "qwen4" in mt or "qwen4" in tmt:
                    return "qwen4"
            except Exception:
                pass
        if (base / "tiktoken.model").is_file() or (base / "encoding_qwen4.py").is_file():
            return "qwen4"
    if cache_dir is not None:
        man_path = cache_dir / "manifest.json"
        if man_path.is_file():
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
                if str(man.get("model_family", "")).lower() == "qwen4":
                    return "qwen4"
                vv = man.get("valid_vocab")
                if isinstance(vv, int) and vv >= QWEN4_SPECIAL_RANGE_START:
                    return "qwen4"
            except Exception:
                pass
    if valid_vocab is not None and int(valid_vocab) >= QWEN4_SPECIAL_RANGE_START:
        return "qwen4"
    return "inkling2"


def read_zipf_vocab_perm_from_pack(pack_dir: Path) -> List[int]:
    """Read `lm_head.hrq_vocab_perm` (or `model.llm.unembed.hrq_vocab_perm`) `U32` IDs pure-stdlib."""
    pdir = pack_dir if pack_dir.is_dir() else pack_dir.parent
    candidates = ("lm_head.hrq_vocab_perm", "model.llm.unembed.hrq_vocab_perm")
    shard_file: Optional[Path] = None
    tensor_key: Optional[str] = None
    idx_path = pdir / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map") or {}
        for k in candidates:
            if k in wm:
                shard_file = pdir / wm[k]
                tensor_key = k
                break
    if shard_file is None:
        for sf in sorted(pdir.glob("*.safetensors")):
            with sf.open("rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            for k in candidates:
                if k in hdr:
                    shard_file = sf
                    tensor_key = k
                    break
            if shard_file is not None:
                break
    if shard_file is None or tensor_key is None or not shard_file.is_file():
        raise FileNotFoundError(f"hrq_vocab_perm tensor not found in {pdir}")
    with shard_file.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        info = hdr[tensor_key]
        if info.get("dtype") != "U32":
            raise ValueError(f"{tensor_key} dtype={info.get('dtype')} != U32")
        off0, off1 = info["data_offsets"]
        f.seek(8 + hlen + int(off0))
        raw = f.read(int(off1) - int(off0))
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}I", raw))


def default_inkling_pinned_ids(
    valid_vocab: int,
    tokenizer_special_ids: Iterable[int] = (),
    pin_bytes: bool = True,
) -> Set[int]:
    """Return pinned token IDs: `0..256` byte tokens (if `pin_bytes`) + all Inkling special tokens."""
    pinned: Set[int] = set()
    if pin_bytes:
        for tid in range(min(256, max(0, int(valid_vocab)))):
            pinned.add(tid)
    for tid in tokenizer_special_ids:
        ti = int(tid)
        if 0 <= ti < valid_vocab:
            pinned.add(ti)
    if valid_vocab >= INKLING_SPECIAL_RANGE_START:
        for tid in range(INKLING_SPECIAL_RANGE_START, valid_vocab):
            pinned.add(tid)
    for tid in INKLING_STRUCTURAL_TOKEN_IDS:
        if 0 <= tid < valid_vocab:
            pinned.add(tid)
    return pinned


def combine_on_policy_token_scores(
    sampled_counts: Mapping[int, float],
    target_prob_mass: Mapping[int, float],
    valid_vocab: int,
    freq_weight: float = 0.5,
    mass_weight: float = 0.5,
) -> Dict[int, float]:
    """Blend normalized on-policy sampled token frequencies with top-K target probability mass."""
    if valid_vocab <= 0:
        raise ValueError(f"valid_vocab must be positive, got {valid_vocab}")
    fw = float(freq_weight)
    mw = float(mass_weight)
    if fw < 0.0 or mw < 0.0 or (fw == 0.0 and mw == 0.0):
        raise ValueError(f"weights must be non-negative with positive sum, got ({fw}, {mw})")

    clean_freq: Dict[int, float] = {}
    freq_sum = 0.0
    for k, v in sampled_counts.items():
        tid = int(k)
        val = float(v)
        if 0 <= tid < valid_vocab and val > 0.0 and math.isfinite(val):
            clean_freq[tid] = clean_freq.get(tid, 0.0) + val
            freq_sum += val

    clean_mass: Dict[int, float] = {}
    mass_sum = 0.0
    for k, v in target_prob_mass.items():
        tid = int(k)
        val = float(v)
        if 0 <= tid < valid_vocab and val > 0.0 and math.isfinite(val):
            clean_mass[tid] = clean_mass.get(tid, 0.0) + val
            mass_sum += val

    scores: Dict[int, float] = {}
    if freq_sum > 0.0 and fw > 0.0:
        inv_f = fw / freq_sum
        for tid, val in clean_freq.items():
            scores[tid] = scores.get(tid, 0.0) + val * inv_f
    if mass_sum > 0.0 and mw > 0.0:
        inv_m = mw / mass_sum
        for tid, val in clean_mass.items():
            scores[tid] = scores.get(tid, 0.0) + val * inv_m
    return scores


def select_hot_vocab_weighted(
    scores: Mapping[int, float],
    pinned_ids: Iterable[int],
    size: int,
    valid_vocab: int,
) -> List[int]:
    """Select `size` unique sorted token IDs `< valid_vocab`, pinning `pinned_ids` first."""
    if valid_vocab <= 0:
        raise ValueError(f"valid_vocab must be positive, got {valid_vocab}")
    if size <= 0 or size > valid_vocab:
        raise ValueError(f"size {size} must be in 1..={valid_vocab}")

    pinned_set: Set[int] = set()
    for tid in pinned_ids:
        ti = int(tid)
        if 0 <= ti < valid_vocab:
            pinned_set.add(ti)
    if len(pinned_set) > size:
        raise ValueError(
            f"pinned special/added tokens ({len(pinned_set)}) exceed target size ({size})"
        )

    pinned_sorted = sorted(pinned_set)
    need = size - len(pinned_sorted)
    candidates = [tid for tid in range(valid_vocab) if tid not in pinned_set]
    candidates.sort(key=lambda tid: (-float(scores.get(tid, 0.0)), tid))
    hot = sorted(pinned_sorted + candidates[:need])
    verify_hot_vocab(hot, size=size, valid_vocab=valid_vocab, pinned_ids=pinned_set)
    return hot


def select_hot_vocab(
    counts: Counter[int],
    pinned_ids: Iterable[int],
    size: int,
    valid_vocab: int,
) -> List[int]:
    """Select `size` unique token IDs `< valid_vocab`, pinning all `pinned_ids` first."""
    return select_hot_vocab_weighted(counts, pinned_ids=pinned_ids, size=size, valid_vocab=valid_vocab)


def verify_hot_vocab(
    hot: Sequence[int],
    *,
    size: int,
    valid_vocab: int,
    pinned_ids: Iterable[int] = (),
) -> None:
    """Verify length, uniqueness, bounds, and pinned token coverage."""
    if len(hot) != size:
        raise ValueError(f"expected {size} IDs, got {len(hot)}")
    seen: Set[int] = set()
    for tid in hot:
        if not isinstance(tid, int) or isinstance(tid, bool):
            raise ValueError(f"non-integer token ID: {tid!r}")
        if tid < 0 or tid >= valid_vocab:
            raise ValueError(f"token ID {tid} out of range 0..{valid_vocab}")
        if tid in seen:
            raise ValueError(f"duplicate token ID {tid}")
        seen.add(tid)
    missing = set(pinned_ids) - seen
    if missing:
        raise ValueError(f"missing {len(missing)} pinned special/added tokens")


def verify_hot_vocab_coverage(
    hot: Sequence[int],
    target_prob_mass: Mapping[int, float],
    sampled_counts: Optional[Mapping[int, float]] = None,
    *,
    size: int,
    valid_vocab: int,
    pinned_ids: Iterable[int] = (),
    min_coverage: float = DEFAULT_MIN_HOT_VOCAB_COVERAGE,
) -> Dict[str, Any]:
    """Verify hot-vocab integrity AND on-policy target probability mass coverage (`>= min_coverage`)."""
    pinned_set = {int(t) for t in pinned_ids if 0 <= int(t) < valid_vocab}
    verify_hot_vocab(hot, size=size, valid_vocab=valid_vocab, pinned_ids=pinned_set)
    hot_set = set(int(t) for t in hot)

    total_mass = 0.0
    covered_mass = 0.0
    for k, v in target_prob_mass.items():
        tid = int(k)
        val = float(v)
        if 0 <= tid < valid_vocab and val > 0.0 and math.isfinite(val):
            total_mass += val
            if tid in hot_set:
                covered_mass += val
    mass_cov = (covered_mass / total_mass) if total_mass > 0.0 else 0.0

    sampled_cov: Optional[float] = None
    if sampled_counts is not None:
        total_cnt = 0.0
        cov_cnt = 0.0
        for k, v in sampled_counts.items():
            tid = int(k)
            val = float(v)
            if 0 <= tid < valid_vocab and val > 0.0 and math.isfinite(val):
                total_cnt += val
                if tid in hot_set:
                    cov_cnt += val
        sampled_cov = (cov_cnt / total_cnt) if total_cnt > 0.0 else 0.0

    ok = bool(total_mass > 0.0 and mass_cov >= float(min_coverage))
    return {
        "ok": ok,
        "size": len(hot),
        "valid_vocab": int(valid_vocab),
        "pinned_count": len(pinned_set),
        "target_mass_total": total_mass,
        "target_mass_covered": covered_mass,
        "target_mass_coverage": mass_cov,
        "target_mass_coverage_pct": round(100.0 * mass_cov, 4),
        "min_coverage": float(min_coverage),
        "sampled_token_coverage": sampled_cov,
        "sampled_token_coverage_pct": round(100.0 * sampled_cov, 4) if sampled_cov is not None else None,
    }


def collect_on_policy_stats_from_cache(
    cache_dir: Path,
    valid_vocab: int,
    top_m: int = 8,
    completion_only: bool = True,
) -> Tuple[Dict[int, float], Dict[int, float], int]:
    """Read Stage-1 `shard_*.npz` caches -> `(sampled_counts, top_m_target_prob_mass, n_tokens)`."""
    import numpy as np

    shards = sorted(glob.glob(os.path.join(str(cache_dir), "shard_*.npz")))
    if not shards:
        raise FileNotFoundError(f"no shard_*.npz found in {cache_dir}")

    sampled_counts: Counter[int] = Counter()
    mass_accum: Dict[int, float] = {}
    n_tokens = 0
    m_keep = max(1, int(top_m))

    for sp in shards:
        with np.load(sp) as z:
            in_ids = z["input_ids"]
            top_ids = z["top_ids"]
            top_logits = z["top_logits_f16"].astype(np.float32)
            seq_lens = z["seq_lens"].tolist()
            prompt_lens = z["prompt_lens"].tolist() if "prompt_lens" in z else [0] * len(seq_lens)

        off = 0
        for ln, plen in zip(seq_lens, prompt_lens):
            ln_i = int(ln)
            pl_i = max(0, min(int(plen), ln_i))
            start = (off + pl_i) if (completion_only and pl_i > 0 and pl_i < ln_i) else off
            end = off + ln_i
            off = end
            if end <= start:
                continue

            sub_in = in_ids[start:end]
            for tid in sub_in.tolist():
                ti = int(tid)
                if 0 <= ti < valid_vocab:
                    sampled_counts[ti] += 1

            sub_ids = top_ids[start:end, :m_keep]
            sub_log = top_logits[start:end, :m_keep]
            mx = np.max(sub_log, axis=-1, keepdims=True)
            ex = np.exp(sub_log - mx)
            probs = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)

            flat_ids = sub_ids.reshape(-1)
            flat_p = probs.reshape(-1)
            valid_mask = (flat_ids >= 0) & (flat_ids < valid_vocab)
            if np.any(valid_mask):
                v_ids = flat_ids[valid_mask]
                v_p = flat_p[valid_mask]
                uniq, inv = np.unique(v_ids, return_inverse=True)
                summed = np.bincount(inv, weights=v_p)
                for tid_u, mass_u in zip(uniq.tolist(), summed.tolist()):
                    ti = int(tid_u)
                    mass_accum[ti] = mass_accum.get(ti, 0.0) + float(mass_u)
            n_tokens += end - start

    return {int(k): float(v) for k, v in sampled_counts.items()}, mass_accum, n_tokens


def _resolve_tokenizer_path(tok_arg: Path) -> Optional[Path]:
    if tok_arg.is_dir():
        for cand in (tok_arg / "tokenizer.json", tok_arg / "tokenizer-compat" / "tokenizer.json"):
            if cand.is_file():
                return cand
        return None
    return tok_arg if tok_arg.is_file() else None


def _parse_pin_range(spec: str) -> range:
    if ":" not in spec:
        raise argparse.ArgumentTypeError(f"expected START:END, got {spec!r}")
    a_str, b_str = spec.split(":", 1)
    a, b = int(a_str), int(b_str)
    if a < 0 or b < a:
        raise argparse.ArgumentTypeError(f"invalid range {spec!r}")
    return range(a, b)


def _load_mass_mapping_json(path: Path) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Load target mass mapping from JSON (`{tid: mass}` or `{sampled_counts, top8_target_mass}`)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and ("top8_target_mass" in raw or "target_prob_mass" in raw):
        mass_raw = raw.get("top8_target_mass") or raw.get("target_prob_mass") or {}
        freq_raw = raw.get("sampled_counts") or {}
        return (
            {int(k): float(v) for k, v in freq_raw.items()},
            {int(k): float(v) for k, v in mass_raw.items()},
        )
    if isinstance(raw, dict):
        return {}, {int(k): float(v) for k, v in raw.items()}
    raise ValueError(f"unsupported target mass JSON format in {path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build verified FR-Spec / on-policy hot_vocab.json for DFlash2."
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Path to tokenizer.json or model directory containing it.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        nargs="+",
        default=None,
        help="Calibration corpus files (.jsonl with input_ids/messages/text, or .txt).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional Stage-1 tap/logit cache directory (`shard_*.npz`) for on-policy top-8 mass + freq.",
    )
    parser.add_argument(
        "--target-mass-json",
        type=Path,
        default=None,
        help="Optional JSON with on-policy target probability mass (`{tid: mass}` or `on_policy_token_stats.json`).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Output hot_vocab.json path.",
    )
    parser.add_argument(
        "--size",
        "-n",
        type=int,
        default=65536,
        help="Number of hot token IDs to select (default: 65536).",
    )
    parser.add_argument(
        "--valid-vocab",
        type=int,
        default=None,
        help="Exclusive upper bound on valid token IDs (default: inferred from config.json or 200058).",
    )
    parser.add_argument(
        "--pin-range",
        type=_parse_pin_range,
        action="append",
        default=[],
        help="Optional half-open START:END range of extra token IDs < valid_vocab to pin.",
    )
    parser.add_argument(
        "--model-family",
        choices=("auto", "inkling2", "qwen4"),
        default="auto",
        help="Model family for default special-token pinning (default: auto).",
    )
    parser.add_argument(
        "--from-zipf-perm",
        type=Path,
        default=None,
        help="Optional hrnax pack dir with `hrq_vocab_perm` for rank-based bootstrap shortlist.",
    )
    parser.add_argument(
        "--pin-bytes",
        action="store_true",
        help="Pin byte-fallback tokens 0..256 and model family special tokens.",
    )
    parser.add_argument(
        "--freq-weight",
        type=float,
        default=0.5,
        help="Blend weight for on-policy sampled token frequency (default: 0.5).",
    )
    parser.add_argument(
        "--mass-weight",
        type=float,
        default=0.5,
        help="Blend weight for top-M target probability mass (default: 0.5).",
    )
    parser.add_argument(
        "--top-m",
        type=int,
        default=8,
        help="Top-M target logits aggregated from --cache-dir (default: 8).",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=None,
        help="Optional minimum target mass coverage gate (e.g. 0.996 for v3 Stage 1); fails exit 1 if below.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional JSON verification/coverage report path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON summary to stdout.",
    )
    args = parser.parse_args(argv)

    if not args.corpus and not args.cache_dir and not args.target_mass_json and not args.from_zipf_perm:
        parser.error("at least one of --corpus, --cache-dir, --target-mass-json, or --from-zipf-perm is required")

    tokenizer: Optional[StdlibTokenizer] = None
    tok_path: Optional[Path] = None
    tok_specials_extra: Set[int] = set()
    model_dir_hint: Optional[Path] = None
    if args.tokenizer is not None:
        model_dir_hint = args.tokenizer if args.tokenizer.is_dir() else args.tokenizer.parent
        tok_specials_extra.update(load_qwen4_tokenizer_special_ids(args.tokenizer))
        tok_path = _resolve_tokenizer_path(args.tokenizer)
        if tok_path is not None and tok_path.name == "tokenizer.json":
            tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
            tokenizer = StdlibTokenizer(tok_json)
    elif args.from_zipf_perm is not None:
        model_dir_hint = args.from_zipf_perm if args.from_zipf_perm.is_dir() else args.from_zipf_perm.parent
        tok_specials_extra.update(load_qwen4_tokenizer_special_ids(model_dir_hint))

    perm_ids: Optional[List[int]] = None
    if args.from_zipf_perm is not None:
        perm_ids = read_zipf_vocab_perm_from_pack(args.from_zipf_perm)

    valid_vocab = args.valid_vocab
    if valid_vocab is None and perm_ids is not None:
        valid_vocab = len(perm_ids)
    if valid_vocab is None and model_dir_hint is not None:
        cfg_path = model_dir_hint / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            if isinstance(tc, dict) and isinstance(tc.get("unpadded_vocab_size"), int):
                valid_vocab = int(tc["unpadded_vocab_size"])
            elif isinstance(tc, dict) and isinstance(tc.get("vocab_size"), int):
                valid_vocab = int(tc["vocab_size"])
    if valid_vocab is None and args.cache_dir is not None:
        man_path = args.cache_dir / "manifest.json"
        if man_path.is_file():
            man = json.loads(man_path.read_text(encoding="utf-8"))
            if isinstance(man.get("valid_vocab"), int):
                valid_vocab = int(man["valid_vocab"])
    family = (
        detect_hot_vocab_model_family(model_dir_hint, args.cache_dir, valid_vocab)
        if args.model_family == "auto"
        else args.model_family
    )
    if valid_vocab is None:
        valid_vocab = QWEN4_VOCAB_SIZE if family == "qwen4" else 200058

    tok_specials: Set[int] = set(tok_specials_extra)
    if tokenizer is not None:
        tok_specials.update(tokenizer.special_ids)
    pin_default = bool(
        args.pin_bytes
        or args.cache_dir is not None
        or args.target_mass_json is not None
        or args.from_zipf_perm is not None
    )
    pin_bytes_eff = bool(args.pin_bytes or (pin_default and valid_vocab > 256 and args.size > 256))
    if pin_default:
        if family == "qwen4":
            pinned = default_qwen4_pinned_ids(
                valid_vocab=valid_vocab,
                tokenizer_special_ids=tok_specials,
                pin_bytes=pin_bytes_eff,
            )
        else:
            pinned = default_inkling_pinned_ids(
                valid_vocab=valid_vocab,
                tokenizer_special_ids=tok_specials,
                pin_bytes=pin_bytes_eff,
            )
    else:
        pinned = {tid for tid in tok_specials if 0 <= tid < valid_vocab}
    for rng in args.pin_range:
        for tid in rng:
            if 0 <= tid < valid_vocab:
                pinned.add(tid)

    sampled_counts: Dict[int, float] = {}
    target_mass: Dict[int, float] = {}
    total_tokens = 0

    if perm_ids is not None:
        for rank, tid in enumerate(perm_ids):
            if 0 <= tid < valid_vocab:
                # Smooth Zipf prior preserving exact `hrq_vocab_perm` ranking when no corpus/cache overrides it.
                sampled_counts[tid] = sampled_counts.get(tid, 0.0) + (1.0 / float(rank + 1))

    if args.corpus:
        if tokenizer is None:
            tokenizer = StdlibTokenizer({})
        c_counts, c_tot = count_corpus_tokens(args.corpus, tokenizer, valid_vocab)
        for tid, cnt in c_counts.items():
            sampled_counts[tid] = sampled_counts.get(tid, 0.0) + float(cnt)
        total_tokens += c_tot

    if args.cache_dir is not None:
        c_freq, c_mass, c_toks = collect_on_policy_stats_from_cache(
            args.cache_dir, valid_vocab=valid_vocab, top_m=args.top_m
        )
        for tid, val in c_freq.items():
            sampled_counts[tid] = sampled_counts.get(tid, 0.0) + val
        for tid, val in c_mass.items():
            target_mass[tid] = target_mass.get(tid, 0.0) + val
        total_tokens += c_toks

    if args.target_mass_json is not None:
        j_freq, j_mass = _load_mass_mapping_json(args.target_mass_json)
        for tid, val in j_freq.items():
            if 0 <= tid < valid_vocab:
                sampled_counts[tid] = sampled_counts.get(tid, 0.0) + val
        for tid, val in j_mass.items():
            if 0 <= tid < valid_vocab:
                target_mass[tid] = target_mass.get(tid, 0.0) + val

    if target_mass:
        scores = combine_on_policy_token_scores(
            sampled_counts=sampled_counts,
            target_prob_mass=target_mass,
            valid_vocab=valid_vocab,
            freq_weight=args.freq_weight if sampled_counts else 0.0,
            mass_weight=args.mass_weight,
        )
        hot = select_hot_vocab_weighted(scores, pinned, size=args.size, valid_vocab=valid_vocab)
        min_cov = float(args.min_coverage) if args.min_coverage is not None else 0.0
        cov_rep = verify_hot_vocab_coverage(
            hot,
            target_prob_mass=target_mass,
            sampled_counts=sampled_counts if sampled_counts else None,
            size=args.size,
            valid_vocab=valid_vocab,
            pinned_ids=pinned,
            min_coverage=min_cov,
        )
        cov_pct = cov_rep["target_mass_coverage_pct"]
    else:
        hot = select_hot_vocab_weighted(sampled_counts, pinned, size=args.size, valid_vocab=valid_vocab)
        tot_weight = sum(float(v) for v in sampled_counts.values() if float(v) > 0.0)
        covered_w = sum(float(sampled_counts.get(tid, 0.0)) for tid in hot)
        cov_frac = (covered_w / tot_weight) if tot_weight > 0.0 else 0.0
        cov_pct = 100.0 * cov_frac
        min_cov = float(args.min_coverage) if args.min_coverage is not None else 0.0
        cov_rep = {
            "ok": bool(cov_frac >= min_cov) if args.min_coverage is not None else True,
            "size": len(hot),
            "valid_vocab": int(valid_vocab),
            "model_family": family,
            "pinned_count": len(pinned),
            "target_mass_coverage": cov_frac,
            "target_mass_coverage_pct": round(cov_pct, 4),
            "min_coverage": min_cov,
            "sampled_token_coverage": cov_frac,
            "sampled_token_coverage_pct": round(cov_pct, 4),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(hot) + "\n", encoding="utf-8")

    report = {
        **cov_rep,
        "output": str(args.output.resolve()),
        "corpus_tokens": int(total_tokens),
    }
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"wrote {len(hot)} IDs to {args.output} "
            f"(valid_vocab={valid_vocab}, pinned={len(pinned)}, "
            f"corpus_tokens={total_tokens}, coverage={cov_pct:.2f}%)"
        )
    if args.min_coverage is not None and not report["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
