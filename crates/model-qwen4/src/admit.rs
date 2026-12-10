//! Header-only safetensors admission for Qwen4 (`Qwen4-35B-A3B`) across all 3 verified
//! tensor-naming dialects (`PLAN-qwen4-35b-a3b.md §1.2`) plus external lossless `--ple-path`
//! attachment and lossy PLE refusal (Owner decision #2).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hrnax_format::HrnaxConfig;
use hrnax_ref::{AttnTier, BaseExpertCodec, HeadTier};
use safetensors_mmap::{Dtype, Pack, Shard, TensorEntry};

use crate::config::{LayerType, Qwen4Config, TextConfig, VisionConfig};
use crate::error::{Qwen4Error, Result};

/// Admission options for opening a Qwen4 pack.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdmitOpts {
    /// Optional external lossless PLE n-gram table (either a single `.safetensors` file such as
    /// `ple_ngram_q8.safetensors` / `ple_ngram_bf16.safetensors` or a directory of shards).
    pub ple_path: Option<PathBuf>,
    /// Allow lossy `< 8`-bit PLE tables (default `false`: Owner decision #2 refuses `< 8`-bit PLE).
    pub allow_lossy_ple: bool,
    /// Skip validating vision tower tensors (default `true` for text-only serving).
    pub disable_vision: bool,
    /// Skip validating built-in MTP tensors (default `true`).
    pub disable_mtp: bool,
}

impl AdmitOpts {
    /// Default text-only strict admission (lossless PLE required).
    pub fn text_only() -> Self {
        Self {
            ple_path: None,
            allow_lossy_ple: false,
            disable_vision: true,
            disable_mtp: true,
        }
    }
}

/// Verified tensor-naming dialect detected in a Qwen4 pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dialect {
    /// Official HF BF16 / HR-NAX (`model.language_model.layers.{N}.*`, fused `experts.gate_up_proj`,
    /// `shard_{0..127}.weight`).
    OfficialHf,
    /// `mlx-lm` text-only (`model.layers.{N}.*`, split `switch_mlp.{gate,up,down}_proj`,
    /// `ngram_embedding.{0..15}.*`).
    MlxLm,
    /// `mlx-vlm` / mixed-bit `oQ4e-mtp` (`language_model.model.layers.{N}.*`,
    /// `language_model.lm_head.*`, split `switch_mlp.*`, `shards.{0..127}.*`).
    MlxVlm,
}

/// Weight storage format detected across core linear/MoE/embedding modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    /// Unquantized floating-point weights (`BF16`, `F16`, or `F32`).
    Bf16,
    /// Uniform MLX affine quantization across quantized modules.
    MlxAffine { bits: u32, group_size: u32 },
    /// Mixed-bit / selective MLX affine (e.g. `oQ4e-mtp` with 4/6/8-bit + BF16 dense modules).
    Mixed,
    /// `hrnax-v6` orthogonal Hadamard mixed-precision pack (`SplitT8T6T4` MoE, `T8`/`T6`/`BF16`
    /// dense projections, `T8` or `ZipfT8T4` `lm_head`, optional `INT8 block_128` embed).
    HrnaxV6,
    /// Native EXL3 (`mul1`/`mcg`) or EXLR8 (`E4M3`) trellis-quantized pack.
    Exl3,
}

/// Storage format of the PLE n-gram embedding table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PleFormat {
    /// Unquantized BF16 / F16 / F32 table (lossless).
    Bf16,
    /// Lossless 8-bit table (standalone `I8` + per-row scale OR 8-bit MLX affine).
    Q8,
    /// Lossy `< 8`-bit quantized table (e.g. 4-bit MLX affine — only admitted with `allow_lossy_ple`).
    LossyQ4,
    /// Lossy `< 8`-bit quantized table with another bit width (e.g. 6-bit).
    LossyOther { bits: u32 },
    /// Model config has no PLE layers.
    None,
}

/// Where the admitted PLE n-gram embedding table resides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PleSource {
    /// Bundled inside the main model pack directory.
    Bundled,
    /// Attached from an external single `.safetensors` file (`--ple-path <file>`).
    ExternalFile(PathBuf),
    /// Attached from an external shard directory (`--ple-path <dir>`).
    ExternalDir(PathBuf),
    /// No PLE layers configured.
    None,
}

/// Structural layout of the PLE n-gram embedding table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleTableLayout {
    /// Row-sharded table across `num_shards` tensors (`shard_{0..S-1}` or `shards.{0..S-1}`).
    Sharded { num_shards: usize },
    /// One tensor per n-gram head (`ngram_embedding.{0..H-1}`).
    PerHead { num_heads: usize },
    /// Single consolidated table tensor (`weight` + optional `scales` / `biases`).
    Consolidated,
    /// No PLE layers.
    None,
}

/// Expert weight layout in the pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertLayout {
    /// Official HF fused `mlp.experts.{gate_up_proj,down_proj}`.
    FusedGateUp,
    /// MLX split `mlp.switch_mlp.{gate_proj,up_proj,down_proj}`.
    SplitSwitchMlp,
    /// `hrnax-v6` contiguous 3-tier `mlp.experts.{gate_up,down}.hrq_*` (`SplitT8T6T4`).
    HrnaxSplit,
    /// Per-expert EXL3/EXLR8 tensors `mlp.experts.{E}.{gate_proj,up_proj,down_proj}.{trellis,suh,svh,...}`.
    Exl3PerExpert,
}

/// Result of header-only admission for a Qwen4 pack.
#[derive(Clone, Debug)]
pub struct AdmissionReport {
    pub config: Qwen4Config,
    pub dialect: Dialect,
    pub expert_layout: ExpertLayout,
    pub weight_format: WeightFormat,
    pub ple_format: PleFormat,
    pub ple_source: PleSource,
    pub ple_layout: PleTableLayout,
    /// Total tensors in the main pack.
    pub total_tensors: usize,
    /// Core text tensors (excluding PLE n-gram embedding shards/tables).
    pub core_tensors: usize,
    /// PLE n-gram embedding table tensors (from external `--ple-path` if attached, else bundled).
    pub ple_tensors: usize,
    /// Vision tower tensors present in the main pack.
    pub vision_tensors: usize,
    /// Built-in MTP tensors present in the main pack.
    pub mtp_tensors: usize,
    /// Raw byte size of core text tensors (excluding PLE n-gram embedding table).
    pub core_bytes: u64,
    /// Raw byte size of the admitted PLE n-gram embedding table.
    pub ple_bytes: u64,
    /// Raw byte size of vision tower tensors in the main pack.
    pub vision_bytes: u64,
    /// Raw byte size of MTP tensors in the main pack.
    pub mtp_bytes: u64,
    /// Total raw byte size across all tensors in the main pack.
    pub total_pack_bytes: u64,
    /// Map from normalized canonical tensor name -> raw tensor name in the main pack.
    pub canonical_to_raw: BTreeMap<String, String>,
    /// Map from normalized canonical vision tensor name -> raw tensor name in the main pack
    /// (populated whenever vision tensors are present in the pack).
    pub vision_canonical_to_raw: BTreeMap<String, String>,
    /// True when vision was NOT disabled and a complete, validated vision tower is present.
    pub has_vision: bool,
    /// Whether the main pack provides stored `I64` PLE hash buffers (`layer_multipliers`, etc.).
    pub has_stored_ple_hash_buffers: bool,
    /// Additional wired bytes (above `core_bytes`) when EXL3 dense trunk linears with `k >= 8`
    /// are losslessly unpacked to BF16 at load time (`Exl3TrunkMode::Auto`).
    pub exl3_dense_unpack_auto_delta_bytes: u64,
    /// Additional wired bytes (above `core_bytes`) when all EXL3 dense trunk linears are
    /// unpacked to BF16 at load time (`Exl3TrunkMode::Bf16`).
    pub exl3_dense_unpack_all_delta_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tower {
    Text,
    Vision,
    Mtp,
}

/// Canonicalizes text-tower tensor names after stripping the dialect root prefix.
///
/// Official HF `Qwen/Qwen4-35B-A3B` nests the PLE table & `I64` hash buffers under
/// `layers.{i}.ple.ple_embedding.{ngram_embedding.shard_*,layer_multipliers,ngram_heads_*}`;
/// collapsing `.ple.ple_embedding.` to `.ple.` unifies it with community MLX dialects.
fn canonicalize_text_name(rest: &str) -> String {
    rest.replace(".ple.ple_embedding.", ".ple.")
}

/// Normalizes a raw safetensors key into `(Tower, canonical_name, Option<DialectHint>)`.
pub(crate) fn normalize_name(raw: &str) -> (Tower, String, Option<Dialect>) {
    if let Some(rest) = raw
        .strip_prefix("model.visual.")
        .or_else(|| raw.strip_prefix("vision_tower."))
        .or_else(|| raw.strip_prefix("visual."))
        .or_else(|| raw.strip_prefix("embed_vision."))
    {
        return (Tower::Vision, rest.to_string(), None);
    }
    if raw.starts_with("mtp.") || raw.starts_with("model.mtp.") {
        return (Tower::Mtp, raw.to_string(), None);
    }
    if let Some(rest) = raw.strip_prefix("language_model.model.") {
        return (
            Tower::Text,
            canonicalize_text_name(rest),
            Some(Dialect::MlxVlm),
        );
    }
    if let Some(rest) = raw.strip_prefix("language_model.") {
        return (
            Tower::Text,
            canonicalize_text_name(rest),
            Some(Dialect::MlxVlm),
        );
    }
    if let Some(rest) = raw.strip_prefix("model.language_model.") {
        return (
            Tower::Text,
            canonicalize_text_name(rest),
            Some(Dialect::OfficialHf),
        );
    }
    if let Some(rest) = raw.strip_prefix("model.") {
        return (
            Tower::Text,
            canonicalize_text_name(rest),
            Some(Dialect::MlxLm),
        );
    }
    (Tower::Text, canonicalize_text_name(raw), None)
}

fn is_float_dtype(dt: Option<Dtype>) -> bool {
    matches!(dt, Some(Dtype::BF16 | Dtype::F16 | Dtype::F32))
}

fn fmt_dtype(e: &TensorEntry) -> &str {
    match e.dtype {
        Some(d) => d.name(),
        None => &e.dtype_raw,
    }
}

/// Checks if a canonical text tensor name belongs to a PLE n-gram embedding table.
fn is_ple_table_tensor(canonical: &str) -> bool {
    // Matches:
    // - layers.{i}.ple.ngram_embedding.shard_{s}.*
    // - layers.{i}.ple.ngram_embedding.shards.{s}.*
    // - layers.{i}.ple.ngram_embedding.{h}.*
    // - layers.{i}.ple.ngram_embedding.{weight,scales,biases}
    // - layers.{i}.ple.shard_{s}.*
    // - layers.{i}.ple.shards.{s}.*
    if !canonical.starts_with("layers.") {
        return false;
    }
    canonical.contains(".ple.ngram_embedding.")
        || canonical.contains(".ple.shard_")
        || canonical.contains(".ple.shards.")
}

pub(crate) fn auto_attach_sidecar_ple(
    dir: &Path,
    config: &Qwen4Config,
    pack: &Pack,
    opts: &mut AdmitOpts,
) {
    if opts.ple_path.is_none() && !config.text_config.ple_layer_ids.is_empty() {
        let has_bundled_ple = pack
            .ids()
            .any(|id| is_ple_table_tensor(&normalize_name(&pack.entry(id).name).1));
        if !has_bundled_ple {
            let sidecar_ple = dir.join("ngram_embedding.safetensors");
            if sidecar_ple.is_file() {
                opts.ple_path = Some(sidecar_ple);
            }
        }
    }
}

/// Header-only admission of a Qwen4 pack directory.
pub fn admit_dir(dir: &Path, opts: &AdmitOpts) -> Result<AdmissionReport> {
    let config = Qwen4Config::from_dir(dir)?;
    let pack = Pack::open(dir)?;
    let mut eff_opts = opts.clone();
    auto_attach_sidecar_ple(dir, &config, &pack, &mut eff_opts);
    admit_pack(&config, &pack, &eff_opts)
}

/// Header-only admission given an already-parsed [`Qwen4Config`] and opened [`Pack`].
pub fn admit_pack(config: &Qwen4Config, pack: &Pack, opts: &AdmitOpts) -> Result<AdmissionReport> {
    config.validate()?;
    let tc = &config.text_config;

    let mut canonical_to_raw: BTreeMap<String, String> = BTreeMap::new();
    let mut vision_canonical_to_raw: BTreeMap<String, String> = BTreeMap::new();
    let mut dialect_hint: Option<Dialect> = None;
    let mut vision_tensors = 0usize;
    let mut vision_bytes = 0u64;
    let mut mtp_tensors = 0usize;
    let mut mtp_bytes = 0u64;
    let mut total_pack_bytes = 0u64;

    for id in pack.ids() {
        let e = pack.entry(id);
        let bytes = e.len();
        total_pack_bytes += bytes;
        let (tower, canon, hint) = normalize_name(&e.name);
        match tower {
            Tower::Vision => {
                vision_tensors += 1;
                vision_bytes += bytes;
                if vision_canonical_to_raw
                    .insert(canon.clone(), e.name.clone())
                    .is_some()
                {
                    return Err(Qwen4Error::Admit(format!(
                        "duplicate normalized vision tensor `{canon}` in pack"
                    )));
                }
            }
            Tower::Mtp => {
                mtp_tensors += 1;
                mtp_bytes += bytes;
            }
            Tower::Text => {
                if let Some(h) = hint {
                    match dialect_hint {
                        None => dialect_hint = Some(h),
                        Some(prev) if prev == h => {}
                        Some(prev) => {
                            // `language_model.*` overrides bare `model.*` if somehow mixed.
                            if h == Dialect::MlxVlm || prev == Dialect::MlxVlm {
                                dialect_hint = Some(Dialect::MlxVlm);
                            }
                        }
                    }
                }
                if canonical_to_raw
                    .insert(canon.clone(), e.name.clone())
                    .is_some()
                {
                    return Err(Qwen4Error::Admit(format!(
                        "duplicate normalized tensor `{canon}` in pack"
                    )));
                }
            }
        }
    }

    // Also inspect skipped files (such as unindexed `mtp.safetensors`) for MTP counts.
    for sf in pack.skipped() {
        if sf.file_name.contains("mtp") {
            mtp_tensors += sf.tensors;
            mtp_bytes += sf.file_len;
        }
    }

    let has_vision = if opts.disable_vision {
        false
    } else if vision_tensors == 0 {
        if !config.language_model_only && config.vision_config.is_some() {
            return Err(Qwen4Error::Admit(
                "vision enabled and config declares vision_config, but pack contains no vision tower tensors"
                    .into(),
            ));
        }
        false
    } else {
        let vc = config.vision_config.as_ref().ok_or_else(|| {
            Qwen4Error::Admit(
                "pack contains vision tower tensors but config.json lacks `vision_config`".into(),
            )
        })?;
        admit_vision_tower(pack, &vision_canonical_to_raw, vc)?;
        true
    };

    let hrnax_cfg = config.hrnax_config()?;

    // Detect expert layout from layer 0.
    let has_hrnax_experts = canonical_to_raw.contains_key("layers.0.mlp.experts.gate_up.hrq_s");
    let has_exl3_experts =
        canonical_to_raw.contains_key("layers.0.mlp.experts.0.gate_proj.trellis");
    let expert_layout = if hrnax_cfg.is_some() {
        if !has_hrnax_experts {
            return Err(Qwen4Error::Admit(
                "config declares hrnax-v6 quantization_config, but layer 0 is missing `mlp.experts.gate_up.hrq_s`"
                    .into(),
            ));
        }
        ExpertLayout::HrnaxSplit
    } else if has_hrnax_experts {
        return Err(Qwen4Error::Admit(
            "pack contains hrnax-v6 `mlp.experts.gate_up.hrq_*` tensors without `quantization_config`"
                .into(),
        ));
    } else if has_exl3_experts {
        ExpertLayout::Exl3PerExpert
    } else if canonical_to_raw.contains_key("layers.0.mlp.experts.gate_up_proj")
        || canonical_to_raw.contains_key("layers.0.mlp.experts.gate_up_proj.weight")
    {
        ExpertLayout::FusedGateUp
    } else if canonical_to_raw.contains_key("layers.0.mlp.switch_mlp.gate_proj.weight") {
        ExpertLayout::SplitSwitchMlp
    } else {
        return Err(Qwen4Error::Admit(
            "could not detect MoE expert layout at layer 0 (expected `mlp.experts.gate_up_proj`, `mlp.switch_mlp.gate_proj.weight`, `mlp.experts.0.gate_proj.trellis`, or hrnax-v6 `mlp.experts.gate_up.hrq_s`)"
                .into(),
        ));
    };

    let dialect = dialect_hint.unwrap_or(match expert_layout {
        ExpertLayout::FusedGateUp | ExpertLayout::HrnaxSplit | ExpertLayout::Exl3PerExpert => {
            Dialect::OfficialHf
        }
        ExpertLayout::SplitSwitchMlp => Dialect::MlxLm,
    });

    let mut state = CoreAdmitState {
        pack,
        canonical_to_raw: &canonical_to_raw,
        seen: BTreeSet::new(),
        core_tensors: 0,
        core_bytes: 0,
        quant_specs: BTreeSet::new(),
        has_dense_linear: false,
        has_stored_ple_hash_buffers: false,
        has_exl3: config.is_exl3 || has_exl3_experts,
        exl3_dense_unpack_auto_delta_bytes: 0,
        exl3_dense_unpack_all_delta_bytes: 0,
    };

    let h = tc.hidden_size;
    let hc_w = tc.hc_width();

    // 1. Embeddings, final HC mixer, and LM head.
    if let Some(ref hc) = hrnax_cfg {
        if hc.int8_embed {
            state.check_exact(
                "embed_tokens.weight_i8",
                Dtype::I8,
                &[u64::from(tc.vocab_size), u64::from(h)],
            )?;
            state.check_exact(
                "embed_tokens.scales_f16",
                Dtype::F16,
                &[u64::from(tc.vocab_size), u64::from(h / 128)],
            )?;
        } else {
            state.check_matrix_2d("embed_tokens", tc.vocab_size, h)?;
        }
    } else {
        state.check_matrix_2d("embed_tokens", tc.vocab_size, h)?;
    }
    state.check_1d_float("hyper_connection_mixer.hc_norm.weight", hc_w)?;
    state.check_matrix_2d(
        "hyper_connection_mixer.input_mix_weight_down",
        tc.hc_lowrank,
        hc_w,
    )?;
    state.check_matrix_2d(
        "hyper_connection_mixer.input_mix_weight_up",
        hc_w,
        tc.hc_lowrank,
    )?;
    if let Some(ref hc) = hrnax_cfg {
        state.check_hrnax_head(hc, tc.vocab_size, h)?;
    } else if !config.tie_word_embeddings || state.has_module("lm_head") {
        state.check_matrix_2d("lm_head", tc.vocab_size, h)?;
    }

    // 2. Per-layer core validation.
    for i in 0..tc.num_hidden_layers as usize {
        state.check_layer(tc, i, expert_layout, hrnax_cfg.as_ref())?;
    }

    // 3. Validate PLE n-gram embedding table (external `--ple-path` OR bundled).
    let (ple_format, ple_source, ple_layout, ple_tensors, ple_bytes) =
        if tc.ple_layer_ids.is_empty() {
            (
                PleFormat::None,
                PleSource::None,
                PleTableLayout::None,
                0usize,
                0u64,
            )
        } else if let Some(ref ext_path) = opts.ple_path {
            // When external `--ple-path` is attached, mark any bundled PLE table tensors as
            // acknowledged/overridden (they will NOT be loaded, and a bundled 4-bit table will NOT
            // fail admission because the lossless external table replaces it!).
            for canon in canonical_to_raw.keys() {
                if is_ple_table_tensor(canon) {
                    state.seen.insert(canon.clone());
                }
            }
            admit_external_ple(ext_path, tc, opts.allow_lossy_ple)?
        } else {
            admit_bundled_ple(&mut state, tc, opts.allow_lossy_ple)?
        };

    // 4. Reject any unconsumed text tensors so no silent schema drift slips past admission.
    for canon in canonical_to_raw.keys() {
        if !state.seen.contains(canon) {
            return Err(Qwen4Error::Admit(format!(
                "unexpected text tensor `{canon}` (raw `{}`)",
                canonical_to_raw[canon]
            )));
        }
    }

    let core_tensors = state.core_tensors;
    let core_bytes = state.core_bytes;
    let has_stored_ple_hash_buffers = state.has_stored_ple_hash_buffers;
    let exl3_dense_unpack_auto_delta_bytes = state.exl3_dense_unpack_auto_delta_bytes;
    let exl3_dense_unpack_all_delta_bytes = state.exl3_dense_unpack_all_delta_bytes;
    let weight_format = if hrnax_cfg.is_some() {
        WeightFormat::HrnaxV6
    } else if state.has_exl3 {
        WeightFormat::Exl3
    } else {
        match (state.quant_specs.len(), state.has_dense_linear) {
            (0, _) => WeightFormat::Bf16,
            (1, false) => {
                let &(bits, group_size) = state.quant_specs.iter().next().expect("one spec");
                WeightFormat::MlxAffine { bits, group_size }
            }
            _ => WeightFormat::Mixed,
        }
    };

    Ok(AdmissionReport {
        config: config.clone(),
        dialect,
        expert_layout,
        weight_format,
        ple_format,
        ple_source,
        ple_layout,
        total_tensors: pack.len(),
        core_tensors,
        ple_tensors,
        vision_tensors,
        mtp_tensors,
        core_bytes,
        ple_bytes,
        vision_bytes,
        mtp_bytes,
        total_pack_bytes,
        canonical_to_raw,
        vision_canonical_to_raw,
        has_vision,
        has_stored_ple_hash_buffers,
        exl3_dense_unpack_auto_delta_bytes,
        exl3_dense_unpack_all_delta_bytes,
    })
}

struct CoreAdmitState<'a> {
    pack: &'a Pack,
    canonical_to_raw: &'a BTreeMap<String, String>,
    seen: BTreeSet<String>,
    core_tensors: usize,
    core_bytes: u64,
    quant_specs: BTreeSet<(u32, u32)>,
    has_dense_linear: bool,
    has_stored_ple_hash_buffers: bool,
    has_exl3: bool,
    exl3_dense_unpack_auto_delta_bytes: u64,
    exl3_dense_unpack_all_delta_bytes: u64,
}

impl<'a> CoreAdmitState<'a> {
    fn entry_opt(&self, canonical: &str) -> Option<&'a TensorEntry> {
        let raw = self.canonical_to_raw.get(canonical)?;
        let id = self.pack.find(raw)?;
        Some(self.pack.entry(id))
    }

    fn has_module(&self, prefix: &str) -> bool {
        self.canonical_to_raw
            .contains_key(&format!("{prefix}.weight"))
            || self.canonical_to_raw.contains_key(prefix)
            || self
                .canonical_to_raw
                .contains_key(&format!("{prefix}.trellis"))
    }

    fn consume(&mut self, canonical: &str, e: &TensorEntry) {
        if self.seen.insert(canonical.to_string()) {
            self.core_tensors += 1;
            self.core_bytes += e.len();
        }
    }

    fn check_exact(&mut self, canonical: &str, dtype: Dtype, shape: &[u64]) -> Result<()> {
        let e = self
            .entry_opt(canonical)
            .ok_or_else(|| Qwen4Error::Admit(format!("missing required tensor `{canonical}`")))?;
        if e.dtype != Some(dtype) {
            return Err(Qwen4Error::Admit(format!(
                "`{canonical}` has dtype {}, expected {dtype}",
                fmt_dtype(e)
            )));
        }
        if e.shape != shape {
            return Err(Qwen4Error::Admit(format!(
                "`{canonical}` has shape {:?}, expected {shape:?}",
                e.shape
            )));
        }
        self.consume(canonical, e);
        Ok(())
    }

    fn check_hrnax_head(&mut self, hc: &HrnaxConfig, vocab_size: u32, hidden: u32) -> Result<()> {
        let v = u64::from(vocab_size);
        let h = u64::from(hidden);
        match hc.head_tier {
            HeadTier::T8 => {
                self.check_exact("lm_head.hrq_w", Dtype::I8, &[v, h])?;
                self.check_exact("lm_head.hrq_s", Dtype::F16, &[v])?;
                self.check_exact("lm_head.hrq_su", Dtype::F16, &[h])?;
            }
            HeadTier::ZipfT8T4 => {
                let k_align = if matches!(
                    hc.head_tail_codec,
                    hrnax_format::BaseExpertCodec::Dl1_4b
                        | hrnax_format::BaseExpertCodec::Dl1_4bT12
                ) {
                    256
                } else {
                    128
                };
                if !hidden.is_multiple_of(k_align) {
                    return Err(Qwen4Error::Admit(format!(
                        "zipf head hidden={hidden} must be a multiple of {k_align} for head_tail_codec={}",
                        hc.head_tail_codec.name()
                    )));
                }
                let n8 = u64::from(hc.head_t8_rows.ok_or_else(|| {
                    Qwen4Error::Admit("zipf_t8_t4 head requires head_t8_rows".into())
                })?);
                if n8 == 0 || n8 >= v || !n8.is_multiple_of(128) {
                    return Err(Qwen4Error::Admit(format!(
                        "invalid zipf head_t8_rows={n8} for vocab_size={v}"
                    )));
                }
                let n4 = v - n8;
                self.check_exact("lm_head.hrq_w_t8", Dtype::I8, &[n8, h])?;
                self.check_exact("lm_head.hrq_s_t8", Dtype::F16, &[n8])?;
                self.check_exact("lm_head.hrq_w_t4", Dtype::U8, &[n4, h / 2])?;
                self.check_exact("lm_head.hrq_s_t4", Dtype::F16, &[n4])?;
                self.check_exact("lm_head.hrq_su", Dtype::F16, &[h])?;
                self.check_exact("lm_head.hrq_vocab_perm", Dtype::U32, &[v])?;
            }
        }
        Ok(())
    }

    /// Validates one dense `hrnax-v6` projection (`BF16`, `T8`, `T4`, or `T6` if `hrq_w_hi` is present),
    /// consuming any shared `in.hrq_su` at most once so core byte accounting never double-counts.
    fn check_hrnax_linear(
        &mut self,
        prefix: &str,
        tier: AttnTier,
        out_features: u32,
        in_features: u32,
        shared_su: Option<&str>,
    ) -> Result<()> {
        if tier == AttnTier::Bf16 {
            return self.check_matrix_2d(prefix, out_features, in_features);
        }
        let n = u64::from(out_features);
        let k = u64::from(in_features);
        if !in_features.is_multiple_of(128) {
            return Err(Qwen4Error::Admit(format!(
                "hrnax linear `{prefix}` in_features={in_features} must be divisible by 128"
            )));
        }
        let w_hi_key = format!("{prefix}.hrq_w_hi");
        if self.entry_opt(&w_hi_key).is_some() {
            self.check_exact(&w_hi_key, Dtype::U8, &[n, k / 2])?;
            self.check_exact(&format!("{prefix}.hrq_w_lo"), Dtype::U8, &[n, k / 4])?;
        } else {
            match tier {
                AttnTier::T8 => {
                    self.check_exact(&format!("{prefix}.hrq_w"), Dtype::I8, &[n, k])?;
                }
                AttnTier::T4 => {
                    self.check_exact(&format!("{prefix}.hrq_w"), Dtype::U8, &[n, k / 2])?;
                }
                AttnTier::Bf16 => unreachable!(),
            }
        }
        self.check_exact(&format!("{prefix}.hrq_s"), Dtype::F16, &[n])?;
        let own_su = format!("{prefix}.hrq_su");
        let su_key = if self.entry_opt(&own_su).is_some() {
            own_su
        } else if let Some(shared) = shared_su
            && self.entry_opt(shared).is_some()
        {
            shared.to_string()
        } else {
            return Err(Qwen4Error::Admit(format!(
                "missing hrnax input rotation `{own_su}`{}",
                shared_su.map_or_else(String::new, |s| format!(" (or shared `{s}`)"))
            )));
        };
        self.check_exact(&su_key, Dtype::F16, &[k])?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn check_hrnax_split_proj(
        &mut self,
        prefix: &str,
        counts: [u32; 4],
        t4_codec: BaseExpertCodec,
        t3_codec: Option<BaseExpertCodec>,
        num_experts: u32,
        out_features: u32,
        in_features: u32,
    ) -> Result<()> {
        let [n8, n6, n4, n3] = counts;
        let ne = u64::from(num_experts);
        let n = u64::from(out_features);
        let k = u64::from(in_features);
        if n4 > 0 && !k.is_multiple_of(t4_codec.k_alignment()) {
            return Err(Qwen4Error::Admit(format!(
                "`{prefix}` in_features={in_features} must align to {} for t4_codec {}",
                t4_codec.k_alignment(),
                t4_codec.name()
            )));
        }
        if n8 > 0 {
            self.check_exact(
                &format!("{prefix}.hrq_w_t8"),
                Dtype::I8,
                &[u64::from(n8), n, k],
            )?;
        }
        if n6 > 0 {
            self.check_exact(
                &format!("{prefix}.hrq_w_t6_hi"),
                Dtype::U8,
                &[u64::from(n6), n, k / 2],
            )?;
            self.check_exact(
                &format!("{prefix}.hrq_w_t6_lo"),
                Dtype::U8,
                &[u64::from(n6), n, k / 4],
            )?;
        }
        if n4 > 0 {
            self.check_exact(
                &format!("{prefix}.hrq_w_t4"),
                Dtype::U8,
                &[u64::from(n4), n, t4_codec.row_bytes(k)],
            )?;
        }
        if n3 > 0 {
            let c3 = t3_codec.filter(|c| c.is_sub4_dl1()).ok_or_else(|| {
                Qwen4Error::Admit(format!(
                    "`{prefix}` has n3={n3} without t3_codec dl1_3b/dl1_2b"
                ))
            })?;
            if !k.is_multiple_of(c3.k_alignment()) {
                return Err(Qwen4Error::Admit(format!(
                    "`{prefix}` in_features={in_features} must align to {} for t3_codec {}",
                    c3.k_alignment(),
                    c3.name()
                )));
            }
            self.check_exact(
                &format!("{prefix}.hrq_w_t3"),
                Dtype::U8,
                &[u64::from(n3), n, c3.row_bytes(k)],
            )?;
        }
        self.check_exact(&format!("{prefix}.hrq_s"), Dtype::F16, &[ne, n])?;
        Ok(())
    }

    fn check_1d_float(&mut self, canonical: &str, len: u32) -> Result<()> {
        let e = self
            .entry_opt(canonical)
            .ok_or_else(|| Qwen4Error::Admit(format!("missing required tensor `{canonical}`")))?;
        if !is_float_dtype(e.dtype) {
            return Err(Qwen4Error::Admit(format!(
                "`{canonical}` has dtype {}, expected BF16/F16/F32",
                fmt_dtype(e)
            )));
        }
        if e.shape != [u64::from(len)] {
            return Err(Qwen4Error::Admit(format!(
                "`{canonical}` has shape {:?}, expected [{len}]",
                e.shape
            )));
        }
        self.consume(canonical, e);
        Ok(())
    }

    fn check_1d_i64_optional(&mut self, canonical: &str, len: u32) -> Result<bool> {
        let Some(e) = self.entry_opt(canonical) else {
            return Ok(false);
        };
        if e.dtype != Some(Dtype::I64) {
            return Err(Qwen4Error::Admit(format!(
                "`{canonical}` has dtype {}, expected I64",
                fmt_dtype(e)
            )));
        }
        if e.shape != [u64::from(len)] {
            return Err(Qwen4Error::Admit(format!(
                "`{canonical}` has shape {:?}, expected [{len}]",
                e.shape
            )));
        }
        self.consume(canonical, e);
        Ok(true)
    }

    fn check_conv1d(&mut self, canonical: &str, channels: u32, kernel: u32) -> Result<()> {
        let e = self
            .entry_opt(canonical)
            .ok_or_else(|| Qwen4Error::Admit(format!("missing required tensor `{canonical}`")))?;
        if !is_float_dtype(e.dtype) {
            return Err(Qwen4Error::Admit(format!(
                "`{canonical}` has dtype {}, expected BF16/F16/F32",
                fmt_dtype(e)
            )));
        }
        let hf_shape = [u64::from(channels), 1, u64::from(kernel)];
        let mlx_shape = [u64::from(channels), u64::from(kernel), 1];
        if e.shape != hf_shape && e.shape != mlx_shape {
            return Err(Qwen4Error::Admit(format!(
                "`{canonical}` has shape {:?}, expected {hf_shape:?} (HF) or {mlx_shape:?} (MLX)",
                e.shape
            )));
        }
        self.consume(canonical, e);
        Ok(())
    }

    fn check_exl3_side(
        &mut self,
        prefix: &str,
        h_suffix: &str,
        p_suffix: &str,
        len: u32,
    ) -> Result<u64> {
        let h_key = format!("{prefix}.{h_suffix}");
        if let Some(e) = self.entry_opt(&h_key) {
            if !is_float_dtype(e.dtype) {
                return Err(Qwen4Error::Admit(format!(
                    "`{h_key}` has dtype {}, expected BF16/F16/F32",
                    fmt_dtype(e)
                )));
            }
            if e.shape != [u64::from(len)] && e.shape != [u64::from(len), 1] {
                return Err(Qwen4Error::Admit(format!(
                    "`{h_key}` has shape {:?}, expected [{len}]",
                    e.shape
                )));
            }
            let bytes = e.len();
            self.consume(&h_key, e);
            return Ok(bytes);
        }
        let p_key = format!("{prefix}.{p_suffix}");
        let Some(e) = self.entry_opt(&p_key) else {
            return Err(Qwen4Error::Admit(format!(
                "EXL3 linear `{prefix}` missing `{h_key}` or `{p_key}`"
            )));
        };
        let ok_shape = match e.dtype {
            Some(Dtype::I16 | Dtype::U16) => e.shape == [u64::from(len / 16)],
            Some(Dtype::I32 | Dtype::U32) => e.shape == [u64::from(len / 32)],
            _ => false,
        };
        if !ok_shape {
            return Err(Qwen4Error::Admit(format!(
                "`{p_key}` has invalid packed sign dtype={} shape={:?} for len={len}",
                fmt_dtype(e),
                e.shape
            )));
        }
        let bytes = e.len();
        self.consume(&p_key, e);
        Ok(bytes)
    }

    fn check_exl3_linear(
        &mut self,
        prefix: &str,
        out_features: u32,
        in_features: u32,
        is_dense_trunk: bool,
    ) -> Result<()> {
        if !in_features.is_multiple_of(128) || !out_features.is_multiple_of(128) {
            return Err(Qwen4Error::Admit(format!(
                "EXL3 linear `{prefix}` dims {out_features}x{in_features} must be multiples of 128"
            )));
        }
        let tr_key = format!("{prefix}.trellis");
        let tr_e = self
            .entry_opt(&tr_key)
            .ok_or_else(|| Qwen4Error::Admit(format!("missing EXL3 tensor `{tr_key}`")))?;
        if !matches!(tr_e.dtype, Some(Dtype::I16 | Dtype::U16)) {
            return Err(Qwen4Error::Admit(format!(
                "`{tr_key}` has dtype {}, expected I16/U16",
                fmt_dtype(tr_e)
            )));
        }
        let it = u64::from(in_features) / 16;
        let ot = u64::from(out_features) / 16;
        let k_bpw = match *tr_e.shape.as_slice() {
            [d0, d1, d2] if d0 == it && d1 == ot && d2 > 0 && d2 % 16 == 0 => d2 / 16,
            [d0, d1] if d0 == it && d1 > 0 && d1 % (ot * 16) == 0 => d1 / (ot * 16),
            _ => {
                return Err(Qwen4Error::Admit(format!(
                    "`{tr_key}` has invalid shape {:?} for {out_features}x{in_features}",
                    tr_e.shape
                )));
            }
        };
        if !(1..=8).contains(&k_bpw) {
            return Err(Qwen4Error::Admit(format!(
                "`{tr_key}` inferred invalid rate k_bpw={k_bpw}"
            )));
        }
        let tr_bytes = tr_e.len();
        self.consume(&tr_key, tr_e);

        let su_bytes = self.check_exl3_side(prefix, "suh", "su", in_features)?;
        let sv_bytes = self.check_exl3_side(prefix, "svh", "sv", out_features)?;

        let mul1_key = format!("{prefix}.mul1");
        let mcg_key = format!("{prefix}.mcg");
        let mul1_e = self.entry_opt(&mul1_key);
        let mcg_e = self.entry_opt(&mcg_key);
        if mul1_e.is_some() && mcg_e.is_some() {
            return Err(Qwen4Error::Admit(format!(
                "`{prefix}` declares both `.mul1` and `.mcg`"
            )));
        }
        let mut extra_bytes = 0u64;
        if let Some((mk, me)) = mul1_e
            .map(|e| (mul1_key, e))
            .or_else(|| mcg_e.map(|e| (mcg_key, e)))
        {
            extra_bytes += me.len();
            self.consume(&mk, me);
        }
        let bias_key = format!("{prefix}.bias");
        if let Some(be) = self.entry_opt(&bias_key) {
            if !is_float_dtype(be.dtype) || be.shape != [u64::from(out_features)] {
                return Err(Qwen4Error::Admit(format!(
                    "`{bias_key}` expected float [{out_features}], got {} {:?}",
                    fmt_dtype(be),
                    be.shape
                )));
            }
            extra_bytes += be.len();
            self.consume(&bias_key, be);
        }

        self.has_exl3 = true;
        if is_dense_trunk {
            let group_bytes = tr_bytes + su_bytes + sv_bytes + extra_bytes;
            let bf16_bytes = 2 * u64::from(out_features) * u64::from(in_features);
            let delta = bf16_bytes.saturating_sub(group_bytes);
            self.exl3_dense_unpack_all_delta_bytes += delta;
            if k_bpw >= 8 {
                self.exl3_dense_unpack_auto_delta_bytes += delta;
            }
        }
        Ok(())
    }

    /// Validates a 2D weight matrix `[out_features, in_features]` (EXL3, float, or MLX affine).
    /// Supports both `prefix.weight` (standard nn.Linear) and bare `prefix` (nn.Parameter).
    fn check_matrix_2d(&mut self, prefix: &str, out_features: u32, in_features: u32) -> Result<()> {
        if self.entry_opt(&format!("{prefix}.trellis")).is_some() {
            return self.check_exl3_linear(prefix, out_features, in_features, true);
        }
        let w_key = format!("{prefix}.weight");
        let (actual_w_key, w_entry) = if let Some(e) = self.entry_opt(&w_key) {
            (w_key, e)
        } else if let Some(e) = self.entry_opt(prefix) {
            (prefix.to_string(), e)
        } else {
            return Err(Qwen4Error::Admit(format!(
                "missing required linear/embedding tensor `{prefix}.weight`"
            )));
        };

        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        let s_opt = self.entry_opt(&s_key);
        let b_opt = self.entry_opt(&b_key);

        match (w_entry.dtype, s_opt, b_opt) {
            (Some(Dtype::U32), Some(s_entry), Some(b_entry)) => {
                let (bits, gs) = validate_mlx_affine_nd(
                    prefix,
                    w_entry,
                    s_entry,
                    b_entry,
                    &[u64::from(out_features)],
                    u64::from(in_features),
                )?;
                self.consume(&actual_w_key, w_entry);
                self.consume(&s_key, s_entry);
                self.consume(&b_key, b_entry);
                self.quant_specs.insert((bits, gs));
                Ok(())
            }
            (dt, None, None) if is_float_dtype(dt) => {
                let want = [u64::from(out_features), u64::from(in_features)];
                if w_entry.shape != want {
                    return Err(Qwen4Error::Admit(format!(
                        "`{actual_w_key}` has shape {:?}, expected {want:?}",
                        w_entry.shape
                    )));
                }
                self.consume(&actual_w_key, w_entry);
                self.has_dense_linear = true;
                Ok(())
            }
            _ => Err(Qwen4Error::Admit(format!(
                "`{prefix}` has unsupported weight/quant combo: dtype={}, scales={}, biases={}",
                fmt_dtype(w_entry),
                s_opt.is_some(),
                b_opt.is_some()
            ))),
        }
    }

    /// Validates a 3D batched expert matrix `[num_experts, out_features, in_features]`.
    fn check_matrix_3d(
        &mut self,
        prefix: &str,
        num_experts: u32,
        out_features: u32,
        in_features: u32,
    ) -> Result<()> {
        let w_key = format!("{prefix}.weight");
        let (actual_w_key, w_entry) = if let Some(e) = self.entry_opt(&w_key) {
            (w_key, e)
        } else if let Some(e) = self.entry_opt(prefix) {
            (prefix.to_string(), e)
        } else {
            return Err(Qwen4Error::Admit(format!(
                "missing required expert tensor `{prefix}`"
            )));
        };

        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        let s_opt = self.entry_opt(&s_key);
        let b_opt = self.entry_opt(&b_key);

        match (w_entry.dtype, s_opt, b_opt) {
            (Some(Dtype::U32), Some(s_entry), Some(b_entry)) => {
                let (bits, gs) = validate_mlx_affine_nd(
                    prefix,
                    w_entry,
                    s_entry,
                    b_entry,
                    &[u64::from(num_experts), u64::from(out_features)],
                    u64::from(in_features),
                )?;
                self.consume(&actual_w_key, w_entry);
                self.consume(&s_key, s_entry);
                self.consume(&b_key, b_entry);
                self.quant_specs.insert((bits, gs));
                Ok(())
            }
            (dt, None, None) if is_float_dtype(dt) => {
                let want = [
                    u64::from(num_experts),
                    u64::from(out_features),
                    u64::from(in_features),
                ];
                if w_entry.shape != want {
                    return Err(Qwen4Error::Admit(format!(
                        "`{actual_w_key}` has shape {:?}, expected {want:?}",
                        w_entry.shape
                    )));
                }
                self.consume(&actual_w_key, w_entry);
                self.has_dense_linear = true;
                Ok(())
            }
            _ => Err(Qwen4Error::Admit(format!(
                "`{prefix}` has unsupported expert dtype/quant combo: dtype={}, scales={}, biases={}",
                fmt_dtype(w_entry),
                s_opt.is_some(),
                b_opt.is_some()
            ))),
        }
    }

    fn check_hc(&mut self, prefix: &str, tc: &TextConfig) -> Result<()> {
        let hc_w = tc.hc_width();
        self.check_1d_float(&format!("{prefix}.hc_norm.weight"), hc_w)?;
        let inj_prefix = format!("{prefix}.block_inject_weight");
        let has_separate_inject = self.entry_opt(&format!("{inj_prefix}.weight")).is_some()
            || self.entry_opt(&inj_prefix).is_some();
        if has_separate_inject {
            self.check_matrix_2d(
                &format!("{prefix}.input_mix_weight_down"),
                tc.hc_lowrank,
                hc_w,
            )?;
            self.check_matrix_2d(&inj_prefix, tc.hc_count, hc_w)?;
        } else {
            // Community MLX / Unsloth packs fuse `block_inject_weight` (last `hc_count` rows)
            // onto `input_mix_weight_down` (`[hc_lowrank + hc_count, hc_width]`).
            self.check_matrix_2d(
                &format!("{prefix}.input_mix_weight_down"),
                tc.hc_lowrank + tc.hc_count,
                hc_w,
            )?;
        }
        self.check_matrix_2d(
            &format!("{prefix}.input_mix_weight_up"),
            hc_w,
            tc.hc_lowrank,
        )?;
        Ok(())
    }

    fn check_layer(
        &mut self,
        tc: &TextConfig,
        i: usize,
        experts: ExpertLayout,
        hrnax: Option<&HrnaxConfig>,
    ) -> Result<()> {
        let base = format!("layers.{i}");
        let h = tc.hidden_size;
        let hc_w = tc.hc_width();

        // Optional PLE block (active at layer 1 on 35B-A3B).
        if tc.has_ple_at(i) {
            let p = format!("{base}.ple");
            self.check_matrix_2d(&format!("{p}.key_proj"), hc_w, tc.ple_embed_dim)?;
            self.check_matrix_2d(&format!("{p}.value_proj"), h, tc.ple_embed_dim)?;
            self.check_1d_float(&format!("{p}.norm_key.weight"), hc_w)?;
            self.check_1d_float(&format!("{p}.norm_query.weight"), hc_w)?;
            self.check_1d_float(&format!("{p}.norm_conv.weight"), hc_w)?;
            self.check_conv1d(&format!("{p}.conv1d.weight"), hc_w, tc.ple_conv_kernel_size)?;
            let has_m =
                self.check_1d_i64_optional(&format!("{p}.layer_multipliers"), tc.ngram_size)?;
            let has_v = self.check_1d_i64_optional(
                &format!("{p}.ngram_heads_vocab_sizes"),
                tc.ple_total_heads(),
            )?;
            let has_o = self
                .check_1d_i64_optional(&format!("{p}.ngram_heads_offsets"), tc.ple_total_heads())?;
            if has_m || has_v || has_o {
                if !(has_m && has_v && has_o) {
                    return Err(Qwen4Error::Admit(format!(
                        "`{p}` has partial PLE hash buffers (multipliers={has_m}, vocab_sizes={has_v}, offsets={has_o})"
                    )));
                }
                self.has_stored_ple_hash_buffers = true;
            }
        }

        // Pre-attention Hyper-Connection.
        self.check_hc(&format!("{base}.attn_hyper_connection"), tc)?;

        // Attention block: Gated DeltaNet or QSA.
        match tc.layer_types[i] {
            LayerType::LinearAttention => {
                let la = format!("{base}.linear_attn");
                let conv_dim = tc.linear_conv_dim();
                let v_total = tc.linear_num_value_heads * tc.linear_value_head_dim;
                if let Some(hc) = hrnax {
                    let at = hc.attn_tier(i as u32).unwrap_or(AttnTier::T8);
                    let shared_su = format!("{la}.in.hrq_su");
                    self.check_hrnax_linear(
                        &format!("{la}.in_proj_qkv"),
                        at,
                        conv_dim,
                        h,
                        Some(&shared_su),
                    )?;
                    self.check_hrnax_linear(
                        &format!("{la}.in_proj_z"),
                        at,
                        v_total,
                        h,
                        Some(&shared_su),
                    )?;
                    self.check_hrnax_linear(&format!("{la}.out_proj"), at, h, v_total, None)?;
                } else {
                    self.check_matrix_2d(&format!("{la}.in_proj_qkv"), conv_dim, h)?;
                    self.check_matrix_2d(&format!("{la}.in_proj_z"), v_total, h)?;
                    self.check_matrix_2d(&format!("{la}.out_proj"), h, v_total)?;
                }
                self.check_matrix_2d(&format!("{la}.in_proj_a"), tc.linear_num_value_heads, h)?;
                self.check_matrix_2d(&format!("{la}.in_proj_b"), tc.linear_num_value_heads, h)?;
                self.check_conv1d(
                    &format!("{la}.conv1d.weight"),
                    conv_dim,
                    tc.linear_conv_kernel_dim,
                )?;
                self.check_1d_float(&format!("{la}.A_log"), tc.linear_num_value_heads)?;
                self.check_1d_float(&format!("{la}.dt_bias"), tc.linear_num_value_heads)?;
                self.check_1d_float(&format!("{la}.norm.weight"), tc.linear_value_head_dim)?;
            }
            LayerType::FullAttention => {
                let sa = format!("{base}.self_attn");
                let q_total = tc.num_attention_heads * tc.head_dim;
                let kv_total = tc.num_key_value_heads * tc.head_dim;
                let idx_qk_out = (tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim;
                // q_proj emits concatenated (Q, gate) per head -> 2 * q_total rows.
                if let Some(hc) = hrnax {
                    let at = hc.attn_tier(i as u32).unwrap_or(AttnTier::T8);
                    let shared_su = format!("{sa}.in.hrq_su");
                    self.check_hrnax_linear(
                        &format!("{sa}.q_proj"),
                        at,
                        2 * q_total,
                        h,
                        Some(&shared_su),
                    )?;
                    self.check_hrnax_linear(
                        &format!("{sa}.k_proj"),
                        at,
                        kv_total,
                        h,
                        Some(&shared_su),
                    )?;
                    self.check_hrnax_linear(
                        &format!("{sa}.v_proj"),
                        at,
                        kv_total,
                        h,
                        Some(&shared_su),
                    )?;
                    self.check_hrnax_linear(&format!("{sa}.o_proj"), at, h, q_total, None)?;
                } else {
                    self.check_matrix_2d(&format!("{sa}.q_proj"), 2 * q_total, h)?;
                    self.check_matrix_2d(&format!("{sa}.k_proj"), kv_total, h)?;
                    self.check_matrix_2d(&format!("{sa}.v_proj"), kv_total, h)?;
                    self.check_matrix_2d(&format!("{sa}.o_proj"), h, q_total)?;
                }
                self.check_1d_float(&format!("{sa}.q_norm.weight"), tc.head_dim)?;
                self.check_1d_float(&format!("{sa}.k_norm.weight"), tc.head_dim)?;
                self.check_matrix_2d(&format!("{sa}.indexer.index_qk_proj"), idx_qk_out, h)?;
                self.check_1d_float(
                    &format!("{sa}.indexer.q_layernorm.weight"),
                    tc.indexer_head_dim,
                )?;
                self.check_1d_float(
                    &format!("{sa}.indexer.k_layernorm.weight"),
                    tc.indexer_head_dim,
                )?;
            }
        }

        // Pre-MLP Hyper-Connection.
        self.check_hc(&format!("{base}.mlp_hyper_connection"), tc)?;

        // Sparse MoE + shared expert.
        let mlp = format!("{base}.mlp");
        self.check_matrix_2d(&format!("{mlp}.gate"), tc.num_experts, h)?;
        match experts {
            ExpertLayout::FusedGateUp => {
                self.check_matrix_3d(
                    &format!("{mlp}.experts.gate_up_proj"),
                    tc.num_experts,
                    2 * tc.moe_intermediate_size,
                    h,
                )?;
                self.check_matrix_3d(
                    &format!("{mlp}.experts.down_proj"),
                    tc.num_experts,
                    h,
                    tc.moe_intermediate_size,
                )?;
            }
            ExpertLayout::SplitSwitchMlp => {
                self.check_matrix_3d(
                    &format!("{mlp}.switch_mlp.gate_proj"),
                    tc.num_experts,
                    tc.moe_intermediate_size,
                    h,
                )?;
                self.check_matrix_3d(
                    &format!("{mlp}.switch_mlp.up_proj"),
                    tc.num_experts,
                    tc.moe_intermediate_size,
                    h,
                )?;
                self.check_matrix_3d(
                    &format!("{mlp}.switch_mlp.down_proj"),
                    tc.num_experts,
                    h,
                    tc.moe_intermediate_size,
                )?;
            }
            ExpertLayout::Exl3PerExpert => {
                for e in 0..tc.num_experts {
                    let ep = format!("{mlp}.experts.{e}");
                    self.check_exl3_linear(
                        &format!("{ep}.gate_proj"),
                        tc.moe_intermediate_size,
                        h,
                        false,
                    )?;
                    self.check_exl3_linear(
                        &format!("{ep}.up_proj"),
                        tc.moe_intermediate_size,
                        h,
                        false,
                    )?;
                    self.check_exl3_linear(
                        &format!("{ep}.down_proj"),
                        h,
                        tc.moe_intermediate_size,
                        false,
                    )?;
                }
            }
            ExpertLayout::HrnaxSplit => {
                let hc = hrnax.expect("hrnax config checked for HrnaxSplit");
                let gu_c = hc.gu_tier_counts(i as u32).ok_or_else(|| {
                    Qwen4Error::Admit(format!("missing hrnax gate_up counts at layer {i}"))
                })?;
                let dn_c = hc.dn_tier_counts(i as u32).ok_or_else(|| {
                    Qwen4Error::Admit(format!("missing hrnax down counts at layer {i}"))
                })?;
                let exp = format!("{mlp}.experts");
                self.check_hrnax_split_proj(
                    &format!("{exp}.gate_up"),
                    gu_c,
                    hc.t4_codec,
                    hc.t3_codec,
                    tc.num_experts,
                    2 * tc.moe_intermediate_size,
                    h,
                )?;
                self.check_exact(
                    &format!("{exp}.gate_up.hrq_su"),
                    Dtype::F16,
                    &[u64::from(h)],
                )?;
                self.check_hrnax_split_proj(
                    &format!("{exp}.down"),
                    dn_c,
                    hc.t4_codec,
                    hc.t3_codec,
                    tc.num_experts,
                    h,
                    tc.moe_intermediate_size,
                )?;
                self.check_exact(
                    &format!("{exp}.down.hrq_su"),
                    Dtype::F16,
                    &[
                        u64::from(tc.num_experts),
                        u64::from(tc.moe_intermediate_size),
                    ],
                )?;
            }
        }
        if let Some(hc) = hrnax {
            let st = hc.shared_expert_tier.unwrap_or(AttnTier::T8);
            let se = format!("{mlp}.shared_expert");
            let shared_su = format!("{se}.in.hrq_su");
            self.check_hrnax_linear(
                &format!("{se}.gate_proj"),
                st,
                tc.shared_expert_intermediate_size,
                h,
                Some(&shared_su),
            )?;
            self.check_hrnax_linear(
                &format!("{se}.up_proj"),
                st,
                tc.shared_expert_intermediate_size,
                h,
                Some(&shared_su),
            )?;
            self.check_hrnax_linear(
                &format!("{se}.down_proj"),
                st,
                h,
                tc.shared_expert_intermediate_size,
                None,
            )?;
        } else {
            self.check_matrix_2d(
                &format!("{mlp}.shared_expert.gate_proj"),
                tc.shared_expert_intermediate_size,
                h,
            )?;
            self.check_matrix_2d(
                &format!("{mlp}.shared_expert.up_proj"),
                tc.shared_expert_intermediate_size,
                h,
            )?;
            self.check_matrix_2d(
                &format!("{mlp}.shared_expert.down_proj"),
                h,
                tc.shared_expert_intermediate_size,
            )?;
        }
        self.check_matrix_2d(&format!("{mlp}.shared_expert_gate"), 1, h)?;
        Ok(())
    }
}

/// Validates an N-D MLX affine quantized tensor (`leading_dims + [in_features]`), returning `(bits, group_size)`.
pub(crate) fn validate_mlx_affine_nd(
    label: &str,
    w: &TensorEntry,
    s: &TensorEntry,
    b: &TensorEntry,
    leading_dims: &[u64],
    in_features: u64,
) -> Result<(u32, u32)> {
    if w.dtype != Some(Dtype::U32) {
        return Err(Qwen4Error::Admit(format!(
            "`{label}.weight` has dtype {}, expected U32 for MLX affine",
            fmt_dtype(w)
        )));
    }
    if !is_float_dtype(s.dtype) || !is_float_dtype(b.dtype) {
        return Err(Qwen4Error::Admit(format!(
            "`{label}` scales/biases must be BF16/F16/F32, got {} / {}",
            fmt_dtype(s),
            fmt_dtype(b)
        )));
    }
    let rank = leading_dims.len() + 1;
    if w.shape.len() != rank || s.shape.len() != rank || b.shape.len() != rank {
        return Err(Qwen4Error::Admit(format!(
            "`{label}` rank mismatch: weight={:?}, scales={:?}, biases={:?} (expected rank {rank})",
            w.shape, s.shape, b.shape
        )));
    }
    if &w.shape[..leading_dims.len()] != leading_dims
        || &s.shape[..leading_dims.len()] != leading_dims
        || &b.shape[..leading_dims.len()] != leading_dims
    {
        return Err(Qwen4Error::Admit(format!(
            "`{label}` leading dims mismatch: weight={:?}, scales={:?}, biases={:?}, expected {leading_dims:?}",
            w.shape, s.shape, b.shape
        )));
    }
    let w_last = *w.shape.last().expect("rank >= 1");
    let s_last = *s.shape.last().expect("rank >= 1");
    let b_last = *b.shape.last().expect("rank >= 1");
    if s_last != b_last || s_last == 0 || !in_features.is_multiple_of(s_last) {
        return Err(Qwen4Error::Admit(format!(
            "`{label}` invalid scales/biases last dim (s={s_last}, b={b_last}) for in_features={in_features}"
        )));
    }
    let group_size = (in_features / s_last) as u32;
    if !matches!(group_size, 8 | 16 | 32 | 64 | 128) {
        return Err(Qwen4Error::Admit(format!(
            "`{label}` inferred unsupported group_size={group_size}"
        )));
    }
    if w_last == 0 || !(w_last * 32).is_multiple_of(in_features) {
        return Err(Qwen4Error::Admit(format!(
            "`{label}.weight` last dim {w_last} incompatible with in_features={in_features}"
        )));
    }
    let bits = ((w_last * 32) / in_features) as u32;
    if !matches!(bits, 4 | 6 | 8) {
        return Err(Qwen4Error::Admit(format!(
            "`{label}` inferred unsupported bits={bits} (expected 4, 6, or 8)"
        )));
    }
    Ok((bits, group_size))
}

fn check_ple_lossless_policy(bits: u32, allow_lossy_ple: bool, detail: &str) -> Result<PleFormat> {
    if bits >= 8 {
        Ok(PleFormat::Q8)
    } else if !allow_lossy_ple {
        Err(Qwen4Error::LossyPleRefused {
            bits,
            detail: detail.to_string(),
        })
    } else if bits == 4 {
        Ok(PleFormat::LossyQ4)
    } else {
        Ok(PleFormat::LossyOther { bits })
    }
}

fn admit_bundled_ple(
    state: &mut CoreAdmitState<'_>,
    tc: &TextConfig,
    allow_lossy_ple: bool,
) -> Result<(PleFormat, PleSource, PleTableLayout, usize, u64)> {
    let head_dim = u64::from(tc.ple_head_dim());
    let total_heads = tc.ple_total_heads() as usize;
    let parts = tc.split_ngram_parts as usize;

    let mut ple_tensors = 0usize;
    let mut ple_bytes = 0u64;
    let mut detected_format: Option<PleFormat> = None;
    let mut detected_layout = PleTableLayout::None;

    for &lid in &tc.ple_layer_ids {
        let layer_idx = (lid - 1) as usize;
        let p = format!("layers.{layer_idx}.ple");

        // Try layout 1: HF sharded (`{p}.ngram_embedding.shard_{s}.weight` or `{p}.shard_{s}.weight`)
        // Try layout 2: MLX-VLM sharded (`{p}.ngram_embedding.shards.{s}.weight` or `{p}.shards.{s}.weight`)
        // Try layout 3: MLX-LM per-head (`{p}.ngram_embedding.{h}.weight`)
        // Try layout 4: Consolidated (`{p}.ngram_embedding.weight`)
        let shard_prefix = if state
            .entry_opt(&format!("{p}.ngram_embedding.shard_0.weight"))
            .is_some()
        {
            Some((format!("{p}.ngram_embedding.shard_"), true))
        } else if state.entry_opt(&format!("{p}.shard_0.weight")).is_some() {
            Some((format!("{p}.shard_"), true))
        } else if state
            .entry_opt(&format!("{p}.ngram_embedding.shards.0.weight"))
            .is_some()
        {
            Some((format!("{p}.ngram_embedding.shards."), false))
        } else if state.entry_opt(&format!("{p}.shards.0.weight")).is_some() {
            Some((format!("{p}.shards."), false))
        } else {
            None
        };

        if let Some((prefix, _)) = shard_prefix {
            detected_layout = PleTableLayout::Sharded { num_shards: parts };
            for s in 0..parts {
                let mod_prefix = format!("{prefix}{s}");
                let (fmt, t_cnt, b_cnt) =
                    check_ple_table_module(state, &mod_prefix, head_dim, allow_lossy_ple)?;
                ple_tensors += t_cnt;
                ple_bytes += b_cnt;
                detected_format = Some(merge_ple_format(detected_format, fmt)?);
            }
        } else if state
            .entry_opt(&format!("{p}.ngram_embedding.0.weight"))
            .is_some()
        {
            detected_layout = PleTableLayout::PerHead {
                num_heads: total_heads,
            };
            for h in 0..total_heads {
                let mod_prefix = format!("{p}.ngram_embedding.{h}");
                let (fmt, t_cnt, b_cnt) =
                    check_ple_table_module(state, &mod_prefix, head_dim, allow_lossy_ple)?;
                ple_tensors += t_cnt;
                ple_bytes += b_cnt;
                detected_format = Some(merge_ple_format(detected_format, fmt)?);
            }
        } else if state
            .entry_opt(&format!("{p}.ngram_embedding.weight"))
            .is_some()
        {
            detected_layout = PleTableLayout::Consolidated;
            let (fmt, t_cnt, b_cnt) = check_ple_table_module(
                state,
                &format!("{p}.ngram_embedding"),
                head_dim,
                allow_lossy_ple,
            )?;
            ple_tensors += t_cnt;
            ple_bytes += b_cnt;
            detected_format = Some(merge_ple_format(detected_format, fmt)?);
        } else {
            return Err(Qwen4Error::Admit(format!(
                "missing PLE n-gram embedding table at `{p}` (provide bundled shards/tables or pass `--ple-path <dir|file>`)"
            )));
        }
    }

    Ok((
        detected_format.unwrap_or(PleFormat::None),
        PleSource::Bundled,
        detected_layout,
        ple_tensors,
        ple_bytes,
    ))
}

fn check_ple_table_module(
    state: &mut CoreAdmitState<'_>,
    mod_prefix: &str,
    head_dim: u64,
    allow_lossy_ple: bool,
) -> Result<(PleFormat, usize, u64)> {
    let w_key = format!("{mod_prefix}.weight");
    let w_entry = state
        .entry_opt(&w_key)
        .ok_or_else(|| Qwen4Error::Admit(format!("missing PLE tensor `{w_key}`")))?;
    let s_key = format!("{mod_prefix}.scales");
    let b_key = format!("{mod_prefix}.biases");
    let s_opt = state.entry_opt(&s_key);
    let b_opt = state.entry_opt(&b_key);

    if w_entry.shape.len() != 2 || w_entry.shape[0] == 0 {
        return Err(Qwen4Error::Admit(format!(
            "PLE tensor `{w_key}` must be 2D with nonzero rows, got {:?}",
            w_entry.shape
        )));
    }
    let rows = w_entry.shape[0];

    match (w_entry.dtype, s_opt, b_opt) {
        (dt, None, None) if is_float_dtype(dt) => {
            if w_entry.shape[1] != head_dim {
                return Err(Qwen4Error::Admit(format!(
                    "PLE tensor `{w_key}` has dim {}, expected {head_dim}",
                    w_entry.shape[1]
                )));
            }
            state.seen.insert(w_key);
            Ok((PleFormat::Bf16, 1, w_entry.len()))
        }
        (Some(Dtype::I8), Some(s_entry), None) => {
            if w_entry.shape[1] != head_dim {
                return Err(Qwen4Error::Admit(format!(
                    "PLE Q8 tensor `{w_key}` has dim {}, expected {head_dim}",
                    w_entry.shape[1]
                )));
            }
            if !is_float_dtype(s_entry.dtype)
                || (s_entry.shape != [rows] && s_entry.shape != [rows, 1])
            {
                return Err(Qwen4Error::Admit(format!(
                    "PLE Q8 scales `{s_key}` expected float [{rows}] or [{rows}, 1], got {} {:?}",
                    fmt_dtype(s_entry),
                    s_entry.shape
                )));
            }
            state.seen.insert(w_key);
            state.seen.insert(s_key);
            Ok((PleFormat::Q8, 2, w_entry.len() + s_entry.len()))
        }
        (Some(Dtype::U32), Some(s_entry), Some(b_entry)) => {
            let (bits, _gs) =
                validate_mlx_affine_nd(mod_prefix, w_entry, s_entry, b_entry, &[rows], head_dim)?;
            let fmt = check_ple_lossless_policy(
                bits,
                allow_lossy_ple,
                &format!("bundled `{mod_prefix}` is {bits}-bit MLX affine"),
            )?;
            state.seen.insert(w_key);
            state.seen.insert(s_key);
            state.seen.insert(b_key);
            Ok((fmt, 3, w_entry.len() + s_entry.len() + b_entry.len()))
        }
        _ => Err(Qwen4Error::Admit(format!(
            "unsupported PLE tensor format at `{mod_prefix}`: dtype={}, scales={}, biases={}",
            fmt_dtype(w_entry),
            s_opt.is_some(),
            b_opt.is_some()
        ))),
    }
}

fn admit_external_ple(
    path: &Path,
    tc: &TextConfig,
    allow_lossy_ple: bool,
) -> Result<(PleFormat, PleSource, PleTableLayout, usize, u64)> {
    let head_dim = u64::from(tc.ple_head_dim());
    let meta = std::fs::metadata(path).map_err(|e| Qwen4Error::io(path, e))?;
    if meta.is_file() {
        let shard = Shard::open(path)?;
        let (fmt, t_cnt, b_cnt, layout) =
            validate_single_ple_shard(&shard, head_dim, allow_lossy_ple)?;
        Ok((
            fmt,
            PleSource::ExternalFile(path.to_path_buf()),
            layout,
            t_cnt,
            b_cnt,
        ))
    } else if meta.is_dir() {
        let ext_pack = Pack::open(path)?;
        let mut by_canon: BTreeMap<String, &TensorEntry> = BTreeMap::new();
        for id in ext_pack.ids() {
            let e = ext_pack.entry(id);
            let (_, canon, _) = normalize_name(&e.name);
            by_canon.insert(canon, e);
        }
        // Inspect every `.weight` tensor in the external directory (supports 128-shard BF16,
        // 16-head MLX Q8, or consolidated `weight`+`scales`).
        let mut fmt: Option<PleFormat> = None;
        let mut t_cnt = 0usize;
        let mut b_cnt = 0u64;
        let mut weight_keys: Vec<String> = by_canon
            .keys()
            .filter(|k| k.ends_with(".weight") || k.as_str() == "weight")
            .cloned()
            .collect();
        weight_keys.sort();
        if weight_keys.is_empty() {
            return Err(Qwen4Error::Admit(format!(
                "external `--ple-path` dir {} contains no `.weight` tensors",
                path.display()
            )));
        }
        for wk in &weight_keys {
            let prefix = wk.strip_suffix(".weight").unwrap_or("");
            let w_entry = by_canon[wk];
            let s_entry = if prefix.is_empty() {
                by_canon.get("scales").copied()
            } else {
                by_canon.get(&format!("{prefix}.scales")).copied()
            };
            let b_entry = if prefix.is_empty() {
                by_canon.get("biases").copied()
            } else {
                by_canon.get(&format!("{prefix}.biases")).copied()
            };
            let (f, tc_i, bc_i) =
                validate_ple_entries(wk, w_entry, s_entry, b_entry, head_dim, allow_lossy_ple)?;
            fmt = Some(merge_ple_format(fmt, f)?);
            t_cnt += tc_i;
            b_cnt += bc_i;
        }
        let layout = if weight_keys.len() == 1 {
            PleTableLayout::Consolidated
        } else if weight_keys.len() == tc.ple_total_heads() as usize {
            PleTableLayout::PerHead {
                num_heads: weight_keys.len(),
            }
        } else {
            PleTableLayout::Sharded {
                num_shards: weight_keys.len(),
            }
        };
        Ok((
            fmt.unwrap_or(PleFormat::None),
            PleSource::ExternalDir(path.to_path_buf()),
            layout,
            t_cnt,
            b_cnt,
        ))
    } else {
        Err(Qwen4Error::Admit(format!(
            "external `--ple-path` {} is neither a file nor a directory",
            path.display()
        )))
    }
}

fn validate_single_ple_shard(
    shard: &Shard,
    head_dim: u64,
    allow_lossy_ple: bool,
) -> Result<(PleFormat, usize, u64, PleTableLayout)> {
    let mut by_name: BTreeMap<&str, &TensorEntry> = BTreeMap::new();
    for t in shard.tensors() {
        by_name.insert(t.name.as_str(), t);
    }
    if let Some(w_entry) = by_name
        .get("weight")
        .or_else(|| by_name.get("ple.ngram_embedding.weight"))
        .or_else(|| by_name.get("ngram_embedding.weight"))
        .copied()
    {
        let prefix = w_entry.name.strip_suffix(".weight").unwrap_or("");
        let s_key = if prefix.is_empty() {
            "scales".to_string()
        } else {
            format!("{prefix}.scales")
        };
        let b_key = if prefix.is_empty() {
            "biases".to_string()
        } else {
            format!("{prefix}.biases")
        };
        let (fmt, t_cnt, b_cnt) = validate_ple_entries(
            &w_entry.name,
            w_entry,
            by_name.get(s_key.as_str()).copied(),
            by_name.get(b_key.as_str()).copied(),
            head_dim,
            allow_lossy_ple,
        )?;
        return Ok((fmt, t_cnt, b_cnt, PleTableLayout::Consolidated));
    }

    let mut sharded: Vec<(usize, &TensorEntry)> = by_name
        .iter()
        .filter_map(|(&name, &e)| {
            let prefix = name.strip_suffix(".weight")?;
            let (_, idx_str) = prefix
                .rsplit_once(".shard_")
                .or_else(|| prefix.rsplit_once(".shards."))?;
            let idx = idx_str.parse::<usize>().ok()?;
            Some((idx, e))
        })
        .collect();
    if sharded.is_empty() {
        return Err(Qwen4Error::Admit(format!(
            "external PLE file {} missing `weight` or `*.shard_*.weight` tensors",
            shard.path().display()
        )));
    }
    sharded.sort_by_key(|(idx, _)| *idx);
    let mut fmt: Option<PleFormat> = None;
    let mut t_cnt = 0usize;
    let mut b_cnt = 0u64;
    for (_, w_entry) in &sharded {
        let prefix = w_entry.name.strip_suffix(".weight").expect("weight suffix");
        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        let (f, tc_i, bc_i) = validate_ple_entries(
            &w_entry.name,
            w_entry,
            by_name.get(s_key.as_str()).copied(),
            by_name.get(b_key.as_str()).copied(),
            head_dim,
            allow_lossy_ple,
        )?;
        fmt = Some(merge_ple_format(fmt, f)?);
        t_cnt += tc_i;
        b_cnt += bc_i;
    }
    Ok((
        fmt.unwrap_or(PleFormat::None),
        t_cnt,
        b_cnt,
        PleTableLayout::Sharded {
            num_shards: sharded.len(),
        },
    ))
}

fn validate_ple_entries(
    label: &str,
    w: &TensorEntry,
    s: Option<&TensorEntry>,
    b: Option<&TensorEntry>,
    head_dim: u64,
    allow_lossy_ple: bool,
) -> Result<(PleFormat, usize, u64)> {
    if w.shape.len() != 2 || w.shape[0] == 0 {
        return Err(Qwen4Error::Admit(format!(
            "external PLE tensor `{label}` must be 2D with nonzero rows, got {:?}",
            w.shape
        )));
    }
    let rows = w.shape[0];
    match (w.dtype, s, b) {
        (dt, None, None) if is_float_dtype(dt) => {
            if w.shape[1] != head_dim {
                return Err(Qwen4Error::Admit(format!(
                    "external PLE `{label}` has dim {}, expected {head_dim}",
                    w.shape[1]
                )));
            }
            Ok((PleFormat::Bf16, 1, w.len()))
        }
        (Some(Dtype::I8), Some(s_e), None) => {
            if w.shape[1] != head_dim {
                return Err(Qwen4Error::Admit(format!(
                    "external PLE Q8 `{label}` has dim {}, expected {head_dim}",
                    w.shape[1]
                )));
            }
            if !is_float_dtype(s_e.dtype) || (s_e.shape != [rows] && s_e.shape != [rows, 1]) {
                return Err(Qwen4Error::Admit(format!(
                    "external PLE Q8 `{label}` scales expected float [{rows}] or [{rows}, 1], got {} {:?}",
                    fmt_dtype(s_e),
                    s_e.shape
                )));
            }
            Ok((PleFormat::Q8, 2, w.len() + s_e.len()))
        }
        (Some(Dtype::U32), Some(s_e), Some(b_e)) => {
            let (bits, _gs) = validate_mlx_affine_nd(label, w, s_e, b_e, &[rows], head_dim)?;
            let fmt = check_ple_lossless_policy(
                bits,
                allow_lossy_ple,
                &format!("external PLE `{label}` is {bits}-bit MLX affine"),
            )?;
            Ok((fmt, 3, w.len() + s_e.len() + b_e.len()))
        }
        _ => Err(Qwen4Error::Admit(format!(
            "unsupported external PLE format `{label}`: dtype={}, scales={}, biases={}",
            fmt_dtype(w),
            s.is_some(),
            b.is_some()
        ))),
    }
}

fn merge_ple_format(prev: Option<PleFormat>, next: PleFormat) -> Result<PleFormat> {
    match prev {
        None => Ok(next),
        Some(p) if p == next => Ok(p),
        Some(p) => Err(Qwen4Error::Admit(format!(
            "inconsistent PLE shard formats: {p:?} vs {next:?}"
        ))),
    }
}

/// Strictly validates all `Qwen4MoeVisionModel` tensors (`patch_embed`, `pos_embed`, `depth`
/// ViT blocks with LayerNorm + QKV/proj + MLP, and `merger`), supporting both BF16/F16/F32 and
/// MLX affine quantized linear projections as well as HF `[O, C, T, P, P]` and MLX `[O, T, P, P, C]`
/// Conv3d patch weights.
fn admit_vision_tower(
    pack: &Pack,
    vis_map: &BTreeMap<String, String>,
    vc: &VisionConfig,
) -> Result<()> {
    let mut seen: BTreeSet<String> = BTreeSet::new();

    let entry_opt = |canon: &str| -> Option<&TensorEntry> {
        let raw = vis_map.get(canon)?;
        let id = pack.find(raw)?;
        Some(pack.entry(id))
    };

    let check_1d_float = |seen: &mut BTreeSet<String>, canon: &str, len: u32| -> Result<()> {
        let e = entry_opt(canon).ok_or_else(|| {
            Qwen4Error::Admit(format!("missing required vision tensor `{canon}`"))
        })?;
        if !is_float_dtype(e.dtype) {
            return Err(Qwen4Error::Admit(format!(
                "vision `{canon}` has dtype {}, expected BF16/F16/F32",
                fmt_dtype(e)
            )));
        }
        if e.shape != [u64::from(len)] {
            return Err(Qwen4Error::Admit(format!(
                "vision `{canon}` has shape {:?}, expected [{len}]",
                e.shape
            )));
        }
        seen.insert(canon.to_string());
        Ok(())
    };

    let check_linear_2d = |seen: &mut BTreeSet<String>,
                           prefix: &str,
                           out_f: u32,
                           in_f: u32|
     -> Result<()> {
        let w_key = format!("{prefix}.weight");
        let w = entry_opt(&w_key).ok_or_else(|| {
            Qwen4Error::Admit(format!("missing required vision linear `{w_key}`"))
        })?;
        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        let s_opt = entry_opt(&s_key);
        let b_opt = entry_opt(&b_key);
        match (w.dtype, s_opt, b_opt) {
            (Some(Dtype::U32), Some(s), Some(b)) => {
                validate_mlx_affine_nd(prefix, w, s, b, &[u64::from(out_f)], u64::from(in_f))?;
                seen.insert(w_key);
                seen.insert(s_key);
                seen.insert(b_key);
                Ok(())
            }
            (dt, None, None) if is_float_dtype(dt) => {
                let want = [u64::from(out_f), u64::from(in_f)];
                if w.shape != want {
                    return Err(Qwen4Error::Admit(format!(
                        "vision `{w_key}` has shape {:?}, expected {want:?}",
                        w.shape
                    )));
                }
                seen.insert(w_key);
                Ok(())
            }
            _ => Err(Qwen4Error::Admit(format!(
                "vision `{prefix}` unsupported weight/quant combo: dtype={}, scales={}, biases={}",
                fmt_dtype(w),
                s_opt.is_some(),
                b_opt.is_some()
            ))),
        }
    };

    let h = vc.hidden_size;
    let inter = vc.intermediate_size;
    let merged_h = vc.merged_hidden_size();
    let out_h = vc.out_hidden_size;

    // 1. patch_embed.proj.{weight,bias}
    let pe_w_key = "patch_embed.proj.weight";
    let pe_w = entry_opt(pe_w_key)
        .ok_or_else(|| Qwen4Error::Admit(format!("missing required vision tensor `{pe_w_key}`")))?;
    if !is_float_dtype(pe_w.dtype) {
        return Err(Qwen4Error::Admit(format!(
            "vision `{pe_w_key}` has dtype {}, expected BF16/F16/F32",
            fmt_dtype(pe_w)
        )));
    }
    let c = u64::from(vc.in_channels());
    let tp = u64::from(vc.temporal_patch_size);
    let ps = u64::from(vc.patch_size);
    let hf_5d = [u64::from(h), c, tp, ps, ps];
    let mlx_5d = [u64::from(h), tp, ps, ps, c];
    let flat_2d = [u64::from(h), u64::from(vc.patch_in_dim())];
    if pe_w.shape != hf_5d && pe_w.shape != mlx_5d && pe_w.shape != flat_2d {
        return Err(Qwen4Error::Admit(format!(
            "vision `{pe_w_key}` has shape {:?}, expected {hf_5d:?} (HF), {mlx_5d:?} (MLX), or {flat_2d:?}",
            pe_w.shape
        )));
    }
    seen.insert(pe_w_key.to_string());
    check_1d_float(&mut seen, "patch_embed.proj.bias", h)?;

    // 2. pos_embed.weight [num_position_embeddings, hidden_size]
    let pos_key = "pos_embed.weight";
    let pos_e = entry_opt(pos_key)
        .ok_or_else(|| Qwen4Error::Admit(format!("missing required vision tensor `{pos_key}`")))?;
    if !is_float_dtype(pos_e.dtype) {
        return Err(Qwen4Error::Admit(format!(
            "vision `{pos_key}` has dtype {}, expected BF16/F16/F32",
            fmt_dtype(pos_e)
        )));
    }
    let pos_want = [u64::from(vc.num_position_embeddings), u64::from(h)];
    if pos_e.shape != pos_want {
        return Err(Qwen4Error::Admit(format!(
            "vision `{pos_key}` has shape {:?}, expected {pos_want:?}",
            pos_e.shape
        )));
    }
    seen.insert(pos_key.to_string());

    // 3. ViT blocks 0..depth
    for i in 0..vc.depth {
        let b = format!("blocks.{i}");
        check_1d_float(&mut seen, &format!("{b}.norm1.weight"), h)?;
        check_1d_float(&mut seen, &format!("{b}.norm1.bias"), h)?;
        check_1d_float(&mut seen, &format!("{b}.norm2.weight"), h)?;
        check_1d_float(&mut seen, &format!("{b}.norm2.bias"), h)?;

        check_linear_2d(&mut seen, &format!("{b}.attn.qkv"), 3 * h, h)?;
        check_1d_float(&mut seen, &format!("{b}.attn.qkv.bias"), 3 * h)?;
        check_linear_2d(&mut seen, &format!("{b}.attn.proj"), h, h)?;
        check_1d_float(&mut seen, &format!("{b}.attn.proj.bias"), h)?;

        check_linear_2d(&mut seen, &format!("{b}.mlp.linear_fc1"), inter, h)?;
        check_1d_float(&mut seen, &format!("{b}.mlp.linear_fc1.bias"), inter)?;
        check_linear_2d(&mut seen, &format!("{b}.mlp.linear_fc2"), h, inter)?;
        check_1d_float(&mut seen, &format!("{b}.mlp.linear_fc2.bias"), h)?;
    }

    // 4. PatchMerger (use_postshuffle_norm = false -> norm on hidden_size)
    check_1d_float(&mut seen, "merger.norm.weight", h)?;
    check_1d_float(&mut seen, "merger.norm.bias", h)?;
    check_linear_2d(&mut seen, "merger.linear_fc1", merged_h, merged_h)?;
    check_1d_float(&mut seen, "merger.linear_fc1.bias", merged_h)?;
    check_linear_2d(&mut seen, "merger.linear_fc2", out_h, merged_h)?;
    check_1d_float(&mut seen, "merger.linear_fc2.bias", out_h)?;

    // 5. Reject any unconsumed vision tensors.
    for canon in vis_map.keys() {
        if !seen.contains(canon) {
            return Err(Qwen4Error::Admit(format!(
                "unexpected vision tensor `{canon}` (raw `{}`)",
                vis_map[canon]
            )));
        }
    }
    Ok(())
}
