#!/usr/bin/env python3
"""Generate the toy Inkling 2 tokenizer: 256 ByteLevel byte tokens at ids 0..=255 and
Inkling 2's 60 added tokens with their exact spellings at their real ids 199998..=200057, all
flagged special. No merges: every byte of text is one token. Used by the chat family's tests in place of
the real 26 MB tokenizer.

Usage:
    python3 -I tools/make_inkling_toy_tokenizer.py [out_path]

Defaults to `fixtures/tok/inkling2-toy/tokenizer.json`.
"""

import json
import sys
from pathlib import Path


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 ByteLevel bijection mapping every byte 0..=255 to a printable Unicode character."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}

FIRST_ID = 199998
NAMED = {
    199998: "<|unused|>",
    199999: "<|endoftext|>",
    200000: "<|message_user|>",
    200001: "<|message_model|>",
    200002: "<|message_system|>",
    200003: "<|message_tool|>",
    200004: "<|content_text|>",
    200005: "<|content_image|>",
    200006: "<|content_model_end_sampling|>",
    200008: "<|content_thinking|>",
    200010: "<|end_message|>",
    200022: "<|content_tool_error|>",
    200024: "<|content_xml|>",
    200028: "<|begin_of_text|>",
    200049: "<|content_invoke_tool_json|>",
    200057: "<|content_invoke_tool_text|>",
}
LAST_ID = 200057


def build() -> dict:
    b2u = bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    added = []
    for tid in range(FIRST_ID, LAST_ID + 1):
        # In the model vocabulary too, or the tokenizer renumbers them from 256.
        vocab[NAMED.get(tid, f"<|unused_{tid}|>")] = tid
        added.append(
            {
                "id": tid,
                "content": NAMED.get(tid, f"<|unused_{tid}|>"),
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
    bl = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": bl,
        "post_processor": {**bl, "trim_offsets": False},
        "decoder": bl,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            # False: a whole piece spelled like an added token must still split into bytes.
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "fixtures" / "tok" / "inkling2-toy" / "tokenizer.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = build()
    out.write_text(json.dumps(tok, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: 256 bytes + {len(tok['added_tokens'])} added")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
