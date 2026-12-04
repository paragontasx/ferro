//! Exact byte-accounting summary of an `hrnax-v1` / `hrnax-v3` admission.

use std::collections::BTreeMap;

use serde::Serialize;

/// Count and byte total of one plain dtype.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PlainStat {
    pub count: u64,
    pub bytes: u64,
}

/// Totals over a pack. Byte and group counters include **admitted** tensors only;
/// refused and unknown tensors are tracked in `refused_tensors` and `unknown`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Summary {
    pub shards: u64,
    pub tensors: u64,
    pub skipped_files: u64,
    pub skipped_tensors: u64,
    pub dense_groups: u64,
    pub t6_dense_groups: u64,
    pub expert_banks: u64,
    pub split_expert_banks: u64,
    pub t8_expert_banks: u64,
    pub t4_expert_banks: u64,
    /// `hrnax-v3` native release expert banks.
    pub nvfp4_expert_banks: u64,
    pub mxfp8_expert_banks: u64,
    /// MXFP8 rows (`w13` + `w2`, all banks) whose E8M0 exponents span > 15 (bfloat prefill tile).
    pub mxfp8_wide_rows: u64,
    /// `hrnax-v3` / `hrnax-v4` / `hrnax-v6` `BF16` attention linears; their bytes are also in `plain_bytes`.
    pub dense_bf16_groups: u64,
    pub dense_bf16_bytes: u64,
    /// `hrnax-v4` / `hrnax-v6` `T4` dense attention linears (`attn_tiers = t4`).
    pub t4_attn_groups: u64,
    /// `hrnax-v4` / `hrnax-v6` Zipf-split unembed head (`head_tier = zipf_t8_t4`).
    pub zipf_head: bool,
    pub zipf_head_t8_rows: u32,
    pub zipf_perm_bytes: u64,
    /// `hrnax-v6` non-rotated block-128 `INT8` input embedding table (`int8_embed: true`).
    pub int8_embed: bool,
    pub int8_embed_bytes: u64,
    pub plain_tensors: u64,
    pub unknown: u64,
    pub refused_tensors: u64,
    pub t8_weight_bytes: u64,
    pub t6_weight_bytes: u64,
    pub t4_weight_bytes: u64,
    pub scale_bytes: u64,
    pub su_bytes: u64,
    /// Native expert codes (`*_weight`), block scales (`*_weight_scale`), and per-expert
    /// `amax` + denominators.
    pub native_code_bytes: u64,
    pub native_scale_bytes: u64,
    pub native_global_bytes: u64,
    pub plain_bytes: u64,
    pub total_bytes: u64,
    pub plain: BTreeMap<String, PlainStat>,
}

impl Summary {
    /// Total admitted resident bytes in GiB (`total_bytes / 2^30`).
    pub fn total_gib(&self) -> f64 {
        self.total_bytes as f64 / (1u64 << 30) as f64
    }
}
