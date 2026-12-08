//! Exact preflight memory bill for Qwen4 (`Qwen4-35B-A3B`) targeting both 32 GiB Macs
//! and 128 GiB M5 Max profiles (`PLAN-qwen4-35b-a3b.md §2.2 & §2.3`).

use std::path::Path;

use hrnax_ref::{Qwen4Arch, ResidentBudget, V6Layout, resident_budget_qwen4_v6};

use crate::admit::{AdmissionReport, AdmitOpts, admit_dir};
use crate::config::{Qwen4Config, TextConfig};
use crate::error::Result;

/// One MiB (`2^20` bytes).
pub const MIB: u64 = 1 << 20;
/// One GiB (`2^30` bytes).
pub const GIB: u64 = 1 << 30;

/// PLE n-gram embedding table residency mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PleMode {
    /// Memory-mapped from SSD / OS page cache (`0` wired GPU bytes).
    Mmap,
    /// Resident in wired Unified RAM (exact Q8 or BF16 table bytes).
    Resident,
}

/// QSA KV cache element dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvDtype {
    /// 16-bit FP16 KV (`2` bytes per element).
    Fp16,
    /// 8-bit quantized KV (`1` byte per element).
    Q8,
}

impl KvDtype {
    pub const fn elem_bytes(self) -> u64 {
        match self {
            KvDtype::Fp16 => 2,
            KvDtype::Q8 => 1,
        }
    }
}

/// Raw weight sizes fed into [`compute_bill`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4WeightBytes {
    /// Core text weights (routed MoE + dense core + embed + LM head, excluding PLE table).
    pub core_bytes: u64,
    /// PLE n-gram embedding table bytes on disk (lossless Q8 or BF16).
    pub ple_disk_bytes: u64,
    /// Optional 27L ViT vision tower bytes.
    pub vision_bytes: u64,
    /// Optional external DFlash2 (or built-in MTP) drafter weight bytes.
    pub drafter_bytes: u64,
}

/// Policy for EXL3/EXLR8 dense trunk projections + `lm_head` at load time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Exl3TrunkMode {
    /// Losslessly unpack dense trunk linears with `k >= 8` (and `lm_head` if `k >= 8`) to BF16
    /// at load time while keeping `k < 8` dense + all routed MoE experts compressed.
    #[default]
    Auto,
    /// Unpack all EXL3 dense trunk linears + `lm_head` to BF16 at load time.
    Bf16,
    /// Keep all EXL3 dense trunk linears compressed as EXL3 trellis tiles in GPU memory.
    Off,
}

/// Parameters controlling a Qwen4 preflight memory bill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4BillParams {
    /// Number of concurrent inference slots.
    pub slots: u32,
    /// Maximum context length per slot (tokens).
    pub max_context: u32,
    /// KV cache dtype (`KvDtype::Q8` or `KvDtype::Fp16`).
    pub kv_dtype: KvDtype,
    /// PLE residency (`PleMode::Mmap` = 0 wired, `PleMode::Resident` = full table wired).
    pub ple_mode: PleMode,
    /// Whether vision tower weights are loaded into GPU memory.
    pub include_vision: bool,
    /// Whether a speculative drafter (e.g. DFlash2) is enabled (adds drafter weights +
    /// recurrent state rollback snapshot).
    pub include_drafter: bool,
    /// Scratch + compile/runtime safety margin bytes.
    pub scratch_and_safety_bytes: u64,
    /// EXL3/EXLR8 dense trunk unpack policy (`Auto`, `Bf16`, or `Off`).
    pub exl3_trunk_mode: Exl3TrunkMode,
}

impl Qwen4BillParams {
    /// `PLAN §2.3` P1: 32 GiB Mac compact text-only (`1 × 128K` Q8 KV, `mmap` PLE, `1.20 GiB` scratch).
    pub fn profile_32g_compact() -> Self {
        Self {
            slots: 1,
            max_context: 131_072,
            kv_dtype: KvDtype::Q8,
            ple_mode: PleMode::Mmap,
            include_vision: false,
            include_drafter: false,
            scratch_and_safety_bytes: (1.20 * GIB as f64).round() as u64,
            exl3_trunk_mode: Exl3TrunkMode::Auto,
        }
    }

    /// `PLAN §2.3` P2: 32 GiB Mac Vision + DFlash2 (`1 × 128K` Q8 KV + rollback snapshot, `mmap` PLE).
    pub fn profile_32g_vision_draft() -> Self {
        Self {
            slots: 1,
            max_context: 131_072,
            kv_dtype: KvDtype::Q8,
            ple_mode: PleMode::Mmap,
            include_vision: true,
            include_drafter: true,
            scratch_and_safety_bytes: (1.30 * GIB as f64).round() as u64,
            exl3_trunk_mode: Exl3TrunkMode::Auto,
        }
    }

    /// `PLAN §2.3` P3: 128 GiB M5 Max Daily Driver (`2 × 256K` Q8 KV, `resident` Q8 PLE, Vision + DFlash2).
    pub fn profile_128g_daily() -> Self {
        Self {
            slots: 2,
            max_context: 262_144,
            kv_dtype: KvDtype::Q8,
            ple_mode: PleMode::Resident,
            include_vision: true,
            include_drafter: true,
            scratch_and_safety_bytes: 2 * GIB,
            exl3_trunk_mode: Exl3TrunkMode::Auto,
        }
    }

    /// `PLAN §2.3` P4/P5: 128 GiB M5 Max Full 1M context (`1 × 1,048,576` Q8 KV, `resident` PLE, Vision + DFlash2).
    pub fn profile_128g_1m() -> Self {
        Self {
            slots: 1,
            max_context: 1_048_576,
            kv_dtype: KvDtype::Q8,
            ple_mode: PleMode::Resident,
            include_vision: true,
            include_drafter: true,
            scratch_and_safety_bytes: (2.50 * GIB as f64).round() as u64,
            exl3_trunk_mode: Exl3TrunkMode::Auto,
        }
    }
}

/// Exact preflight memory bill for Qwen4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4Bill {
    /// Resident GPU weights (`core + optional vision + optional drafter`).
    pub gpu_weights_bytes: u64,
    /// Wired PLE RAM (`0` in `PleMode::Mmap`, exact Q8/BF16 size in `PleMode::Resident`).
    pub ple_wired_bytes: u64,
    /// PLE n-gram table size on disk.
    pub ple_disk_bytes: u64,
    /// Fixed per-slot recurrent state (`30L` FP32 GatedDeltaNet + conv + PLE dilated conv) × `slots`.
    pub recurrent_state_bytes: u64,
    /// Variable QSA KV cache + compressed MQA indexer K cache across `slots × max_context`.
    pub kv_and_indexer_bytes: u64,
    /// Speculative rollback snapshot (`recurrent_state_bytes` when drafter enabled, else `0`).
    pub rollback_snapshot_bytes: u64,
    /// Activation scratch + compile/runtime safety margin.
    pub scratch_and_safety_bytes: u64,
}

impl Qwen4Bill {
    /// Total wired Unified/GPU RAM billed across all components.
    pub const fn total_wired_bytes(&self) -> u64 {
        self.gpu_weights_bytes
            + self.ple_wired_bytes
            + self.recurrent_state_bytes
            + self.kv_and_indexer_bytes
            + self.rollback_snapshot_bytes
            + self.scratch_and_safety_bytes
    }

    /// Total wired memory in GiB.
    pub fn total_wired_gib(&self) -> f64 {
        self.total_wired_bytes() as f64 / GIB as f64
    }

    /// Fixed recurrent state in MiB.
    pub fn recurrent_state_mib(&self) -> f64 {
        self.recurrent_state_bytes as f64 / MIB as f64
    }

    /// Combined KV + indexer + fixed recurrent state in GiB (matches `PLAN §2.2` slot totals).
    pub fn state_and_kv_gib(&self) -> f64 {
        (self.recurrent_state_bytes + self.kv_and_indexer_bytes) as f64 / GIB as f64
    }

    /// Combined KV + indexer + recurrent state + rollback snapshot in GiB (matches `PLAN §2.3` slot column).
    pub fn state_kv_and_snapshot_gib(&self) -> f64 {
        (self.recurrent_state_bytes + self.kv_and_indexer_bytes + self.rollback_snapshot_bytes)
            as f64
            / GIB as f64
    }
}

/// Exact fixed recurrent state bytes per slot matching actual Metal GPU allocations:
/// `n_lin * (v_heads * k_dim * v_dim * 4 + conv_dim * (conv_k - 1) * 4)`
/// `+ n_ple * (hc_count * d * (ple_conv_k - 1) * ple_conv_dilation * 4)`
/// `+ n_full * (compress_ratio * indexer_kv_heads * indexer_head_dim * 4)`.
///
/// Both GDN and PLE conv rings and the QSA indexer `k_raw_tail` ring are allocated as `Elem::F32`
/// on GPU and copied verbatim by `snapshot_recurrent` for speculative rollback.
pub fn recurrent_state_bytes_per_slot(tc: &TextConfig) -> u64 {
    let n_lin = tc.num_linear_layers() as u64;
    let ssm_per_layer = u64::from(tc.linear_num_value_heads)
        * u64::from(tc.linear_key_head_dim)
        * u64::from(tc.linear_value_head_dim)
        * 4;
    let lin_conv_per_layer = u64::from(tc.linear_conv_dim())
        * u64::from(tc.linear_conv_kernel_dim.saturating_sub(1))
        * 4;

    let n_ple = tc.ple_layer_ids.len() as u64;
    let ple_conv_per_layer = u64::from(tc.hc_width())
        * u64::from(tc.ple_conv_kernel_size.saturating_sub(1))
        * u64::from(tc.ple_conv_dilation)
        * 4;

    let n_full = tc.num_full_layers() as u64;
    let idx_tail_per_layer = u64::from(tc.indexer_compress_ratio.max(1))
        * u64::from(tc.indexer_kv_heads)
        * u64::from(tc.indexer_head_dim)
        * 4;

    n_lin * (ssm_per_layer + lin_conv_per_layer)
        + n_ple * ple_conv_per_layer
        + n_full * idx_tail_per_layer
}

/// Exact QSA KV + compressed MQA indexer bytes per slot matching actual Metal GPU allocations:
/// `ctx * n_full * (2 * kv_heads * head_dim * kv_elem + kv_scales_per_tok)`
/// `+ n_full * ceil(ctx / compress_ratio) * indexer_kv_heads * indexer_head_dim * 2`,
/// where `kv_scales_per_tok = 2 * kv_heads * 4` (`F32` per-head K/V scales) for `KvDtype::Q8`
/// and `0` for `KvDtype::Fp16`.
pub fn kv_and_indexer_bytes_per_slot(tc: &TextConfig, max_context: u32, kv_dtype: KvDtype) -> u64 {
    let n_full = tc.num_full_layers() as u64;
    let ctx = u64::from(max_context);
    let kv_codes_per_tok =
        2 * u64::from(tc.num_key_value_heads) * u64::from(tc.head_dim) * kv_dtype.elem_bytes();
    let kv_scales_per_tok = match kv_dtype {
        KvDtype::Q8 => 2 * u64::from(tc.num_key_value_heads) * 4,
        KvDtype::Fp16 => 0,
    };
    let kv_per_tok = kv_codes_per_tok + kv_scales_per_tok;
    let idx_groups = ctx.div_ceil(u64::from(tc.indexer_compress_ratio.max(1)));
    let idx_per_group = u64::from(tc.indexer_kv_heads) * u64::from(tc.indexer_head_dim) * 2;
    n_full * (ctx * kv_per_tok + idx_groups * idx_per_group)
}

/// Converts a [`Qwen4Config`] into an [`hrnax_ref::Qwen4Arch`] for exact `hrnax-v6` manifest
/// and GPU weight byte accounting.
pub fn qwen4_arch_from_config(cfg: &Qwen4Config, include_vision: bool) -> Qwen4Arch {
    let tc = &cfg.text_config;
    let vc = cfg.vision_config.as_ref();
    let has_vis = include_vision && vc.is_some();
    Qwen4Arch {
        hidden_size: u64::from(tc.hidden_size),
        num_hidden_layers: tc.num_hidden_layers,
        full_attention_interval: tc.full_attention_interval,
        vocab_size: u64::from(tc.vocab_size),
        num_experts: u64::from(tc.num_experts),
        moe_intermediate_size: u64::from(tc.moe_intermediate_size),
        shared_expert_intermediate_size: u64::from(tc.shared_expert_intermediate_size),
        hc_count: u64::from(tc.hc_count),
        hc_lowrank: u64::from(tc.hc_lowrank),
        linear_num_key_heads: u64::from(tc.linear_num_key_heads),
        linear_num_value_heads: u64::from(tc.linear_num_value_heads),
        linear_key_head_dim: u64::from(tc.linear_key_head_dim),
        linear_value_head_dim: u64::from(tc.linear_value_head_dim),
        linear_conv_kernel_dim: u64::from(tc.linear_conv_kernel_dim),
        num_attention_heads: u64::from(tc.num_attention_heads),
        num_key_value_heads: u64::from(tc.num_key_value_heads),
        head_dim: u64::from(tc.head_dim),
        indexer_n_heads: u64::from(tc.indexer_n_heads),
        indexer_kv_heads: u64::from(tc.indexer_kv_heads),
        indexer_head_dim: u64::from(tc.indexer_head_dim),
        ple_layer_idx: tc.ple_layer_ids.first().map(|&id| id.saturating_sub(1)),
        ple_embed_dim: u64::from(tc.ple_embed_dim),
        ple_conv_kernel_size: u64::from(tc.ple_conv_kernel_size),
        include_vision: has_vis,
        vision_depth: vc.map_or(0, |v| v.depth),
        vision_hidden_size: vc.map_or(0, |v| u64::from(v.hidden_size)),
        vision_intermediate_size: vc.map_or(0, |v| u64::from(v.intermediate_size)),
        vision_patch_size: vc.map_or(0, |v| u64::from(v.patch_size)),
        vision_temporal_patch_size: vc.map_or(0, |v| u64::from(v.temporal_patch_size)),
        vision_spatial_merge_size: vc.map_or(0, |v| u64::from(v.spatial_merge_size)),
        vision_num_position_embeddings: vc.map_or(0, |v| u64::from(v.num_position_embeddings)),
    }
}

/// Exact preflight `hrnax-v6` GPU weight byte bill (`SplitT8T6T4` routed MoE with optional
/// independent `gu`/`dn` counts, `T8`/`T4`/`BF16` dense attention & shared expert, `T8` or
/// `ZipfT8T4` `lm_head`, `INT8 block_128` or `BF16` embed, `BF16` HC/control/indexer/PLE-proj/ViT).
///
/// External `--ple-mode mmap` PLE disk bytes are passed in `ple_disk_bytes` and contribute `0` GiB
/// wired GPU RAM when `PleMode::Mmap` is selected in [`compute_bill`].
pub fn hrnax_v6_weight_bytes(
    cfg: &Qwen4Config,
    layout: &V6Layout,
    include_vision: bool,
    ple_disk_bytes: u64,
    drafter_bytes: u64,
) -> (Qwen4WeightBytes, ResidentBudget) {
    const DL1_LUT_BYTES: u64 = 8192;
    let arch = qwen4_arch_from_config(cfg, include_vision);
    let budget = resident_budget_qwen4_v6(&arch, layout);
    let lut_bytes = if layout.t4_codec.is_dl1() {
        DL1_LUT_BYTES
    } else {
        0
    } + if layout
        .t3_codec
        .is_some_and(hrnax_ref::BaseExpertCodec::is_dl1)
    {
        DL1_LUT_BYTES
    } else {
        0
    };
    let weights = Qwen4WeightBytes {
        core_bytes: (budget.total_bytes - budget.vision_bytes) + lut_bytes,
        ple_disk_bytes,
        vision_bytes: budget.vision_bytes,
        drafter_bytes,
    };
    (weights, budget)
}

/// Computes the exact preflight memory bill from a [`Qwen4Config`], raw weight sizes, and runtime params.
pub fn compute_bill(
    cfg: &Qwen4Config,
    weights: Qwen4WeightBytes,
    params: Qwen4BillParams,
) -> Qwen4Bill {
    let tc = &cfg.text_config;
    let slots = u64::from(params.slots.max(1));

    let gpu_weights_bytes = weights.core_bytes
        + if params.include_vision {
            weights.vision_bytes
        } else {
            0
        }
        + if params.include_drafter {
            weights.drafter_bytes
        } else {
            0
        };

    let ple_wired_bytes = match params.ple_mode {
        PleMode::Mmap => 0,
        PleMode::Resident => weights.ple_disk_bytes,
    };

    let recurrent_state_bytes = slots * recurrent_state_bytes_per_slot(tc);
    let kv_and_indexer_bytes =
        slots * kv_and_indexer_bytes_per_slot(tc, params.max_context, params.kv_dtype);
    let rollback_snapshot_bytes = if params.include_drafter {
        recurrent_state_bytes
    } else {
        0
    };

    Qwen4Bill {
        gpu_weights_bytes,
        ple_wired_bytes,
        ple_disk_bytes: weights.ple_disk_bytes,
        recurrent_state_bytes,
        kv_and_indexer_bytes,
        rollback_snapshot_bytes,
        scratch_and_safety_bytes: params.scratch_and_safety_bytes,
    }
}

/// Computes a preflight memory bill directly from an [`AdmissionReport`].
pub fn bill_from_report(
    report: &AdmissionReport,
    drafter_bytes: u64,
    params: Qwen4BillParams,
) -> Qwen4Bill {
    let exl3_delta = match params.exl3_trunk_mode {
        Exl3TrunkMode::Auto => report.exl3_dense_unpack_auto_delta_bytes,
        Exl3TrunkMode::Bf16 => report.exl3_dense_unpack_all_delta_bytes,
        Exl3TrunkMode::Off => 0,
    };
    const DL1_LUT_BYTES: u64 = 8192;
    let lut_bytes = report.config.hrnax_config().ok().flatten().map_or(0, |hc| {
        (if hc.t4_codec.is_dl1() {
            DL1_LUT_BYTES
        } else {
            0
        }) + (if hc.t3_codec.is_some_and(hrnax_ref::BaseExpertCodec::is_dl1) {
            DL1_LUT_BYTES
        } else {
            0
        })
    });
    let weights = Qwen4WeightBytes {
        core_bytes: report.core_bytes + exl3_delta + lut_bytes,
        ple_disk_bytes: report.ple_bytes,
        vision_bytes: report.vision_bytes,
        drafter_bytes,
    };
    compute_bill(&report.config, weights, params)
}

/// Header-only admission + memory bill for a Qwen4 pack directory.
pub fn bill_dir(
    dir: &Path,
    admit_opts: &AdmitOpts,
    drafter_bytes: u64,
    params: Qwen4BillParams,
) -> Result<(AdmissionReport, Qwen4Bill)> {
    let report = admit_dir(dir, admit_opts)?;
    let bill = bill_from_report(&report, drafter_bytes, params);
    Ok((report, bill))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_35b_a3b_recurrent_and_kv_numbers() {
        let cfg = Qwen4Config::full_35b_a3b();
        let rec = recurrent_state_bytes_per_slot(&cfg.text_config);
        // 30 * (32*128*128*4 + 8192*3*4) + 1 * (8192*3*3*4) + 10 * (4*1*128*4)
        // = 62_914_560 + 2_949_120 + 294_912 + 20_480 = 66_179_072 B = 63.11328125 MiB
        assert_eq!(rec, 66_179_072);
        let rec_mib = rec as f64 / MIB as f64;
        assert!((rec_mib - 63.11).abs() < 0.01, "got {rec_mib:.4} MiB");

        // 128K Q8 KV (with F32 per-head scales) + indexer + recurrent = 1.4093 GiB (~1.41 GiB)
        let kv_128k_q8 = kv_and_indexer_bytes_per_slot(&cfg.text_config, 131_072, KvDtype::Q8);
        assert_eq!(kv_128k_q8, 1_447_034_880);
        let slot_128k_q8_gib = (kv_128k_q8 + rec) as f64 / GIB as f64;
        assert!(
            (slot_128k_q8_gib - 1.41).abs() < 0.01,
            "got {slot_128k_q8_gib:.4} GiB"
        );

        // 128K FP16 KV + indexer + recurrent = 2.6398 GiB (~2.64 GiB)
        let kv_128k_f16 = kv_and_indexer_bytes_per_slot(&cfg.text_config, 131_072, KvDtype::Fp16);
        let slot_128k_f16_gib = (kv_128k_f16 + rec) as f64 / GIB as f64;
        assert!(
            (slot_128k_f16_gib - 2.64).abs() < 0.01,
            "got {slot_128k_f16_gib:.4} GiB"
        );

        // 1M Q8 KV (with F32 per-head scales) + indexer + recurrent = 10.8429 GiB (~10.84 GiB)
        let kv_1m_q8 = kv_and_indexer_bytes_per_slot(&cfg.text_config, 1_048_576, KvDtype::Q8);
        assert_eq!(kv_1m_q8, 11_576_279_040);
        let slot_1m_q8_gib = (kv_1m_q8 + rec) as f64 / GIB as f64;
        assert!(
            (slot_1m_q8_gib - 10.84).abs() < 0.02,
            "got {slot_1m_q8_gib:.4} GiB"
        );
    }

    #[test]
    fn exact_32g_and_128g_machine_profiles() {
        let cfg = Qwen4Config::full_35b_a3b();
        let ple_q8_bytes = (19.65 * GIB as f64).round() as u64;

        // P1: 32G Compact (18.90 GiB core, mmap Q8 PLE -> 0 wired, 1x128K Q8, 1.20 GiB scratch -> ~21.51 GiB)
        let w_32g = Qwen4WeightBytes {
            core_bytes: (18.90 * GIB as f64).round() as u64,
            ple_disk_bytes: ple_q8_bytes,
            vision_bytes: (0.43 * GIB as f64).round() as u64,
            drafter_bytes: (0.48 * GIB as f64).round() as u64,
        };
        let p1 = compute_bill(&cfg, w_32g, Qwen4BillParams::profile_32g_compact());
        assert_eq!(p1.ple_wired_bytes, 0);
        assert_eq!(p1.ple_disk_bytes, ple_q8_bytes);
        assert_eq!(p1.rollback_snapshot_bytes, 0);
        assert!(
            (p1.total_wired_gib() - 21.51).abs() < 0.02,
            "P1 got {:.3} GiB",
            p1.total_wired_gib()
        );

        // P4: 128G Full 1M (27.86 GiB core+ViT+DFlash2, resident Q8 PLE, 1x1M Q8+snap, 2.50 GiB scratch -> ~60.91 GiB)
        let w_128g = Qwen4WeightBytes {
            core_bytes: (26.55 * GIB as f64).round() as u64,
            ple_disk_bytes: ple_q8_bytes,
            vision_bytes: (0.83 * GIB as f64).round() as u64,
            drafter_bytes: (0.48 * GIB as f64).round() as u64,
        };
        let p4 = compute_bill(&cfg, w_128g, Qwen4BillParams::profile_128g_1m());
        assert_eq!(p4.ple_wired_bytes, ple_q8_bytes);
        assert_eq!(p4.rollback_snapshot_bytes, p4.recurrent_state_bytes);
        assert!(
            (p4.total_wired_gib() - 60.91).abs() < 0.05,
            "P4 got {:.3} GiB",
            p4.total_wired_gib()
        );
    }

    #[test]
    fn exact_hrnax_v6_q1_and_s1_bills() {
        let cfg = Qwen4Config::full_35b_a3b();
        let ple_q8_bytes = (19.65 * GIB as f64).round() as u64;

        // S1-32G (`Zipf T8/T6/T4` MoE w/ L38-39 >= T6, T8 dense, Zipf 248K head, INT8 block_128 embed).
        let s1_layout = V6Layout::qwen4_s1_32g();
        let (s1_w, s1_budget) = hrnax_v6_weight_bytes(&cfg, &s1_layout, false, ple_q8_bytes, 0);
        let s1_bill = compute_bill(&cfg, s1_w, Qwen4BillParams::profile_32g_compact());
        assert_eq!(
            s1_bill.ple_wired_bytes, 0,
            "mmap PLE must bill 0.000 GiB GPU"
        );
        assert_eq!(
            s1_bill.gpu_weights_bytes,
            s1_budget.total_bytes - s1_budget.vision_bytes
        );
        // Core GPU weights should land right around ~18.95-19.6 GiB, total 32G compact <= 22.5 GiB.
        let s1_core_gib = s1_w.core_bytes as f64 / GIB as f64;
        assert!(
            (18.5..=20.0).contains(&s1_core_gib),
            "S1-32G core got {s1_core_gib:.3} GiB"
        );
        assert!(
            s1_bill.total_wired_gib() <= 23.0,
            "S1-32G total wired {:.3} GiB exceeds 32 GiB comfort margin",
            s1_bill.total_wired_gib()
        );

        // Q1-128G (`[20, 236, 0]` zero-T4 MoE, BF16 QSA, T8 DeltaNet, T8 head, BF16 embed + ViT).
        let q1_layout = V6Layout::qwen4_q1_128g(false);
        let (q1_w, q1_budget) = hrnax_v6_weight_bytes(&cfg, &q1_layout, true, ple_q8_bytes, 0);
        let q1_bill = compute_bill(&cfg, q1_w, Qwen4BillParams::profile_128g_1m());
        assert_eq!(q1_bill.gpu_weights_bytes, q1_budget.total_bytes);
        let q1_core_gib = q1_w.core_bytes as f64 / GIB as f64;
        assert!(
            (25.5..=28.0).contains(&q1_core_gib),
            "Q1-128G core got {q1_core_gib:.3} GiB"
        );
        // Verify mmap mode bills 0 GPU bytes for PLE even on Q1.
        let mut q1_mmap_params = Qwen4BillParams::profile_128g_1m();
        q1_mmap_params.ple_mode = PleMode::Mmap;
        let q1_mmap_bill = compute_bill(&cfg, q1_w, q1_mmap_params);
        assert_eq!(q1_mmap_bill.ple_wired_bytes, 0);
    }
}
