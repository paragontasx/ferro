"""Protocol provenance stamper and strict-JSON `protocol_receipt.json` generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from . import FQP_CORPUS_SPEC, FQP_PROTOCOL_NAME, FQP_VERSION
from .corpus import _atomic_write_text
from .spec import ProtocolProvenance


def stamp_protocol_provenance(
    quantization_config: Dict[str, Any],
    provenance: ProtocolProvenance,
) -> Dict[str, Any]:
    """Stamp `"protocol"` block matching Rust `hrnax_ref::ProtocolProvenance` onto `quantization_config`."""
    out = dict(quantization_config)
    out["protocol"] = provenance.to_dict()
    return out


def build_protocol_receipt(
    *,
    model_name: str,
    provenance: ProtocolProvenance,
    corpus_manifest: Dict[str, Any],
    gate_s1: Dict[str, Any],
    gate_s2: Dict[str, Any],
    allocation: Dict[str, Any],
    eval_report: Dict[str, Any],
    gate_g2: Dict[str, Any],
    m5_acceptance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble strict-JSON `protocol_receipt.json` verifying all FQP gates."""
    overall_pass = (
        bool(corpus_manifest.get("disjoint_verified", False))
        and bool(gate_s1.get("gate_s1_pass", False))
        and bool(gate_s2.get("gate_s2_trunk_pass", False))
        and bool(gate_s2.get("external_table_ok", True))
        and bool(eval_report.get("eval_pass", False))
        and bool(gate_g2.get("gate_g2_pass", False))
        and (m5_acceptance is None or bool(m5_acceptance.get("m5_pass", False)))
    )
    return {
        "protocol_name": FQP_PROTOCOL_NAME,
        "protocol_version": FQP_VERSION,
        "corpus_spec": FQP_CORPUS_SPEC,
        "model": model_name,
        "provenance": provenance.to_dict(),
        "overall_pass": overall_pass,
        "corpus_disjoint_verified": bool(corpus_manifest.get("disjoint_verified", False)),
        "gate_s1": gate_s1,
        "gate_s2": gate_s2,
        "allocation_summary": {
            "profile": allocation.get("profile"),
            "base_codec": allocation.get("base_codec"),
            "moe_gib": allocation.get("moe_gib"),
            "avg_moe_bpw": allocation.get("avg_moe_bpw"),
            "high_fidelity_traffic_share": allocation.get("high_fidelity_traffic_share"),
        },
        "eval_blind": eval_report,
        "gate_g2": gate_g2,
        "gate_s5_m5_acceptance": m5_acceptance,
    }


def write_protocol_receipt(path: Path | str, receipt: Dict[str, Any]) -> None:
    _atomic_write_text(Path(path), json.dumps(receipt, indent=2, allow_nan=False) + "\n")
