"""Ferro Quantization Protocol (`FQP v1.0.0`) tooling package."""

from __future__ import annotations

from typing import Tuple

FQP_PROTOCOL_NAME = "fqp"
FQP_VERSION = "1.0.0"
FQP_CORPUS_SPEC = "fqp-corpus-v1"
FQP_DOMAINS: Tuple[str, ...] = ("code", "math", "tool", "chat", "prose")

__all__ = [
    "FQP_PROTOCOL_NAME",
    "FQP_VERSION",
    "FQP_CORPUS_SPEC",
    "FQP_DOMAINS",
]
