#!/usr/bin/env python3
"""Clean-room FR-Spec hot-vocab builder for DFlash2 (`hot_vocab.json`).

Counts token frequencies over a calibration corpus (pre-tokenized JSONL or raw text/chat JSONL
using pure-stdlib `tokenizer.json` BPE), pins 100% of special/added tokens `< valid_vocab`,
selects the top `N` tokens (default `65536`), verifies uniqueness and bounds, and writes
`hot_vocab.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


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


def select_hot_vocab(
    counts: Counter[int],
    pinned_ids: Iterable[int],
    size: int,
    valid_vocab: int,
) -> List[int]:
    """Select `size` unique token IDs `< valid_vocab`, pinning all `pinned_ids` first."""
    if valid_vocab <= 0:
        raise ValueError(f"valid_vocab must be positive, got {valid_vocab}")
    if size <= 0 or size > valid_vocab:
        raise ValueError(f"size {size} must be in 1..={valid_vocab}")

    pinned_set: Set[int] = set()
    for tid in pinned_ids:
        if 0 <= tid < valid_vocab:
            pinned_set.add(int(tid))
    if len(pinned_set) > size:
        raise ValueError(
            f"pinned special/added tokens ({len(pinned_set)}) exceed target size ({size})"
        )

    pinned_sorted = sorted(pinned_set)
    need = size - len(pinned_sorted)
    candidates = [tid for tid in range(valid_vocab) if tid not in pinned_set]
    candidates.sort(key=lambda tid: (-counts.get(tid, 0), tid))
    hot = sorted(pinned_sorted + candidates[:need])
    verify_hot_vocab(hot, size=size, valid_vocab=valid_vocab, pinned_ids=pinned_set)
    return hot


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


def _resolve_tokenizer_path(tok_arg: Path) -> Path:
    if tok_arg.is_dir():
        cand = tok_arg / "tokenizer.json"
        if cand.is_file():
            return cand
    return tok_arg


def _parse_pin_range(spec: str) -> range:
    if ":" not in spec:
        raise argparse.ArgumentTypeError(f"expected START:END, got {spec!r}")
    a_str, b_str = spec.split(":", 1)
    a, b = int(a_str), int(b_str)
    if a < 0 or b < a:
        raise argparse.ArgumentTypeError(f"invalid range {spec!r}")
    return range(a, b)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build verified FR-Spec hot_vocab.json for DFlash2."
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to tokenizer.json or model directory containing it.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        nargs="+",
        required=True,
        help="Calibration corpus files (.jsonl with input_ids/messages/text, or .txt).",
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
    args = parser.parse_args(argv)

    tok_path = _resolve_tokenizer_path(args.tokenizer)
    tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    tokenizer = StdlibTokenizer(tok_json)

    valid_vocab = args.valid_vocab
    if valid_vocab is None:
        cfg_path = tok_path.parent / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            if isinstance(tc, dict) and isinstance(tc.get("unpadded_vocab_size"), int):
                valid_vocab = int(tc["unpadded_vocab_size"])
            elif isinstance(tc, dict) and isinstance(tc.get("vocab_size"), int):
                valid_vocab = int(tc["vocab_size"])
    if valid_vocab is None:
        valid_vocab = 200058

    pinned: Set[int] = {tid for tid in tokenizer.special_ids if 0 <= tid < valid_vocab}
    for rng in args.pin_range:
        for tid in rng:
            if 0 <= tid < valid_vocab:
                pinned.add(tid)

    counts, total_tokens = count_corpus_tokens(args.corpus, tokenizer, valid_vocab)
    hot = select_hot_vocab(counts, pinned, size=args.size, valid_vocab=valid_vocab)

    covered = sum(counts[tid] for tid in hot)
    cov_pct = (100.0 * covered / total_tokens) if total_tokens > 0 else 0.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(hot) + "\n", encoding="utf-8")
    print(
        f"wrote {len(hot)} IDs to {args.output} "
        f"(valid_vocab={valid_vocab}, pinned={len(pinned)}, "
        f"corpus_tokens={total_tokens}, coverage={cov_pct:.2f}%)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
