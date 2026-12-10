"""Verified Apple M5 Metal 4.1 codec catalog, banned-feature guard, and RAM/cloud estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .spec import ModelSpec, VALID_PROFILES


@dataclass(frozen=True)
class M5CodecSpec:
    name: str
    bpw: float
    fresh_bits: int
    lut_bytes: int
    real_sqnr_db: float
    real_p01_db: float
    m5_decode_gbs: float
    m5_decode_gws: float
    m5_nax_tg_tops: float
    m5_nax_deconce_tops: float
    allowed_profiles: Tuple[str, ...]
    high_fidelity_speed_tier: bool


# Verified on Apple M5 Max (`applegpu_g17s`, 32-bank cold DRAM, M=2048 NAX, real Qwen4 L00/15/39).
M5_CODECS: Dict[str, M5CodecSpec] = {
    "t8": M5CodecSpec("t8", 8.0, 8, 0, 40.60, 38.00, 588.0, 588.0, 61.0, 83.4, VALID_PROFILES, True),
    "t6": M5CodecSpec("t6", 6.0, 6, 0, 28.80, 26.50, 515.0, 687.0, 45.0, 61.0, VALID_PROFILES, True),
    "dl1_4.5b": M5CodecSpec(
        "dl1_4.5b", 4.5, 9, 8192, 25.06, 23.97, 557.3, 989.0, 55.5, 82.9, ("speed", "compact"), True
    ),
    "dl1_4b_l13": M5CodecSpec(
        "dl1_4b_l13", 4.0, 8, 16384, 22.35, 21.58, 549.9, 1097.6, 59.8, 83.0, ("speed", "compact"), False
    ),
    "dl1_4b_t12": M5CodecSpec(
        "dl1_4b_t12", 4.0, 8, 8192, 22.15, 21.33, 567.1, 1132.0, 63.5, 83.5, ("speed", "compact"), False
    ),
    "dl1_3b_fast": M5CodecSpec(
        "dl1_3b_fast", 3.0, 6, 2048, 16.41, 15.99, 498.6, 1326.0, 65.0, 82.1, ("compact",), False
    ),
    "dl1_3b": M5CodecSpec(
        "dl1_3b", 3.0, 6, 8192, 16.75, 16.29, 441.6, 1174.7, 58.1, 82.5, ("compact",), False
    ),
    "dl1_2b": M5CodecSpec(
        "dl1_2b", 2.0, 8, 8192, 10.78, 10.49, 467.0, 1860.9, 73.9, 86.7, ("compact",), False
    ),
}

BANNED_CODECS_AND_FEATURES: Dict[str, str] = {
    "t4": "Scalar T4 (19.36 dB) is dominated by dl1_4b_t12 (+2.79 dB mean / +3.79 dB tail at 97% speed).",
    "dl1_3.5b": "Failed M5 32-bank decode gate (304.7 GB/s, 46% slower than dl1_4b).",
    "dl1_2.5b": "Compact-only research tier; unaligned 5-bit shifts and < 95% speed floor.",
    "block128_scales": "Causes 2.5x Metal 4 NAX prefill cliff (60 -> 23.6 TF).",
    "block256_fp8_scales": "Killed at Gate T3-0 (+0.016..+0.022 dB gain).",
    "dl1_gha": "Killed at Gate T3-0 (+0.011..+0.022 dB gain on Direct-L1).",
    "lut_16kb_half2": "Causes -11% M5 decode bandwidth regression on dl1_3b / dl1_4b.",
    "block256_ldlq": "Loses -1.77 dB vs GPTQ+CD on correlated Hessians; use Streaming B_step=V Lookahead-Viterbi.",
    "bf16_lm_head": "Wastes ~0.5 GiB active RAM for 0.00 pp Top-1 gain (verified 2026-12-10).",
}

M5_SKU_BW_GBS: Dict[str, float] = {
    "m5": 153.6,
    "m5_pro": 307.2,
    "m5_max": 614.4,
    "m5_ultra": 1228.8,
}


def validate_codec_for_profile(codec: str, profile: str) -> M5CodecSpec:
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; valid={VALID_PROFILES}")
    key = codec.strip().lower()
    if key in BANNED_CODECS_AND_FEATURES:
        raise ValueError(f"Codec/feature {key!r} is permanently banned in FQP: {BANNED_CODECS_AND_FEATURES[key]}")
    if key not in M5_CODECS:
        raise ValueError(f"Unknown M5 codec {key!r}; approved={sorted(M5_CODECS)}")
    spec = M5_CODECS[key]
    if profile not in spec.allowed_profiles:
        raise ValueError(
            f"Codec {key!r} ({spec.bpw:.1f} bpw, {spec.real_sqnr_db:.2f} dB) is disallowed on profile={profile!r}; "
            f"allowed_profiles={spec.allowed_profiles}"
        )
    return spec


def validate_codec_alignment_for_spec(
    model_spec: ModelSpec,
    *,
    base_codec: str,
    t3_codec: Optional[str] = None,
    head_tail_codec: Optional[str] = None,
) -> None:
    """Enforce Rust `hrnax-format` K % 256 == 0 alignment for Direct-L1 codecs."""
    base_key = base_codec.strip().lower()
    t3_key = t3_codec.strip().lower() if t3_codec is not None else None
    if base_key.startswith("dl1_") or (t3_key is not None and t3_key.startswith("dl1_")):
        bad_dims = [k for k in model_spec.moe_k_dims if k % 256 != 0]
        if bad_dims:
            raise ValueError(
                f"Direct-L1 MoE codec ({base_key}"
                f"{', ' + t3_key if t3_key else ''}) requires K % 256 == 0 for all moe_k_dims, "
                f"but {model_spec.model_spec_id} has moe_k_dims={model_spec.moe_k_dims} (offending={bad_dims}); "
                "Rust hrnax-format rejects K % 256 != 0 for Direct-L1. Use profile='quality'/base_codec='t6' "
                "or an asymmetric T6 fallback for K % 256 != 0 projections."
            )
    if head_tail_codec is not None:
        ht_key = head_tail_codec.strip().lower()
        if ht_key.startswith("dl1_") and model_spec.hidden_size % 256 != 0:
            raise ValueError(
                f"Direct-L1 head_tail_codec={ht_key!r} requires hidden_size % 256 == 0 "
                f"(got hidden_size={model_spec.hidden_size} on {model_spec.model_spec_id})"
            )


def estimate_m5_memory_and_bw(
    model_spec: ModelSpec,
    *,
    moe_pack_gib: float,
    non_moe_gib: float,
    avg_moe_bpw: float,
    active_non_moe_gib: Optional[float] = None,
    kv_gib: float = 0.5,
    drafter_gib: float = 0.5,
    m5_sku: str = "m5_max",
) -> Dict[str, float]:
    """Compute M5 resident memory bill and active per-token DRAM read floor."""
    sku_bw = M5_SKU_BW_GBS.get(m5_sku.lower(), 614.4)
    sustained_gbs = sku_bw * 0.90
    total_resident_gib = float(moe_pack_gib) + float(non_moe_gib) + float(kv_gib) + float(drafter_gib)

    # Active routed MoE weights per token: L * top_k * 3 * hidden * moe_inter
    active_moe_weights = (
        model_spec.num_layers * model_spec.top_k * 3 * model_spec.hidden_size * model_spec.moe_inter
    )
    active_moe_gb = (active_moe_weights * (float(avg_moe_bpw) / 8.0)) / 1e9
    active_non_moe = float(non_moe_gib) if active_non_moe_gib is None else float(active_non_moe_gib)
    active_total_gb = active_moe_gb + (active_non_moe * (1024**3) / 1e9)
    dram_floor_ms = (active_total_gb / sustained_gbs) * 1000.0
    return {
        "resident_gib": round(total_resident_gib, 3),
        "active_moe_gb_per_tok": round(active_moe_gb, 4),
        "active_total_gb_per_tok": round(active_total_gb, 4),
        "sustained_gbs": round(sustained_gbs, 1),
        "dram_floor_ms_per_tok": round(dram_floor_ms, 2),
        "fits_32g_mac": float(total_resident_gib <= 24.5),
        "fits_64g_mac": float(total_resident_gib <= 52.0),
        "fits_128g_mac": float(total_resident_gib <= 112.0),
    }


def estimate_cloud_ptq_hours(
    model_spec: ModelSpec,
    *,
    dl1_layers: int,
    floor_layers: int,
    base_codec: str,
    gpu: str = "h200",
    include_qad: bool = True,
) -> Dict[str, float]:
    """Scale Direct-L1 PTQ wall-time by 2^(fresh_bits - 8) per m-b85238323d."""
    key = base_codec.strip().lower()
    if key not in M5_CODECS:
        raise ValueError(f"Unknown M5 codec {key!r}; approved={sorted(M5_CODECS)}")
    c = M5_CODECS[key]
    fresh_scale = 2.0 ** max(0, c.fresh_bits - 8)
    gpu_factor = {"h200": 1.0, "g4": 1.15, "a100": 1.45}.get(gpu.lower(), 1.25)
    layer_scale = max(
        0.25,
        (model_spec.num_experts * model_spec.hidden_size * model_spec.moe_inter)
        / (256.0 * 2048.0 * 512.0),
    )

    # Measured H200 baselines: setup 4m + teacher 23m + floor_layer ~65s + dl1_4b_layer ~63.5s * 2^(fresh-8).
    setup_teacher_s = (4.0 + 23.0) * 60.0 * gpu_factor
    ptq_s = (floor_layers * 65.0 + dl1_layers * 63.5 * fresh_scale) * layer_scale * gpu_factor + 180.0
    qad_s = (32.0 * 60.0 * gpu_factor) if include_qad else 0.0
    total_s = setup_teacher_s + ptq_s + qad_s
    return {
        "fresh_branch_scale": fresh_scale,
        "ptq_hours": round(ptq_s / 3600.0, 2),
        "total_hours": round(total_s / 3600.0, 2),
    }
