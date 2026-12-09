//! An admitted `hrnax-v1` or `hrnax-v3` Inkling 2 pack as a [`WeightSource`]: streams plain
//! tensors, `T8`/`T4` dense linears (with stable `su_key` for shared-`su` buffer deduplication),
//! stacked `T4`/`T8` routed-expert banks, and (v3) native NVFP4 / MXFP8 expert banks directly from
//! mmap storage.

use std::collections::BTreeMap;

use hrnax_format::{AttnTier, ExpertTier, HeadTier, HrnaxPack, NativeFormat, Tier};
use hrnax_kernels::NativeFmt;
use hrnax_ref::{
    Inkling2Arch, PackOptions, expected_manifest, expected_manifest_v3, expected_manifest_v4,
    verify_manifest_names,
};
use model_common::source::{
    HrnaxBankRef, HrnaxLinearRef, NativeBankRef, NativeMatRef, PlainTensor, ZipfHeadRef, elem_of,
};
use model_common::{ModelError, Result, WeightSource};
use safetensors_mmap::Dtype;

use crate::config::Config;

/// The six attention linears an `attn_tiers` entry covers.
const ATTN_PROJS: [&str; 6] = ["wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"];

/// Convert an Inkling 2 [`Config`] to the canonical [`Inkling2Arch`] manifest descriptor.
pub fn hrnax_arch_from_config(cfg: &Config) -> Inkling2Arch {
    let t = &cfg.text;
    let v = &cfg.vision;
    Inkling2Arch {
        hidden_size: u64::from(t.hidden_size),
        num_hidden_layers: t.num_hidden_layers,
        vocab_size: u64::from(t.vocab_size),
        num_attention_heads: u64::from(t.num_attention_heads),
        num_key_value_heads: u64::from(t.num_key_value_heads),
        head_dim: u64::from(t.head_dim),
        d_rel: u64::from(t.d_rel),
        rel_extent: u64::from(t.rel_extent),
        sliding_window_size: u64::from(t.sliding_window_size),
        sconv_kernel_size: u64::from(t.sconv_kernel_size),
        local_layer_ids: t.local_layer_ids.clone(),
        n_routed_experts: u64::from(t.n_routed_experts),
        intermediate_size: u64::from(t.intermediate_size),
        loop_core_start: t.loop_config.core_start,
        loop_core_end: t.loop_config.core_end,
        loop_gate_rank: u64::from(t.loop_config.gate_rank),
        vision_hidden_size: u64::from(v.hidden_size),
        vision_num_hidden_layers: v.num_hidden_layers,
        vision_mlp_width: u64::from(v.mlp_width()),
        vision_native_patch_size: u64::from(v.native_patch_size),
        vision_adapter_merge_size: u64::from(v.adapter_merge_size),
        vision_projection_hidden_dim: u64::from(v.projection_hidden_dim),
        vision_projector_bias: v.projector_bias,
        vision_posemb_grid_size: u64::from(v.posemb_grid_size),
    }
}

/// Validate an opened [`HrnaxPack`] against an Inkling 2 [`Config`]:
/// verifies admission, `quantization_config`, `t8_expert_layers` bounds, zero missing / zero
/// unexpected tensors, exact dtypes and shapes across all text (`T8` attn/head, `T4`/`T8` stacked
/// experts, plain trunk) and native `BF16` vision tensors.
pub fn validate_hrnax_pack(cfg: &Config, pack: &HrnaxPack) -> Result<()> {
    if !pack.admission().ok() {
        return Err(ModelError::Unsupported {
            name: pack.pack().dir().display().to_string(),
            why: format!(
                "hrnax admission is not ok: {} refused, {} unknown",
                pack.summary().refused_tensors,
                pack.summary().unknown
            ),
        });
    }
    let qcfg = pack.config().ok_or_else(|| ModelError::Unsupported {
        name: pack.pack().dir().display().to_string(),
        why: "hrnax pack missing validated quantization_config".into(),
    })?;
    for &layer in &qcfg.t8_expert_layers {
        if layer >= cfg.text.num_hidden_layers {
            return Err(ModelError::Unsupported {
                name: "quantization_config.t8_expert_layers".into(),
                why: format!(
                    "layer {layer} out of range for num_hidden_layers {}",
                    cfg.text.num_hidden_layers
                ),
            });
        }
    }
    let layers = cfg.text.num_hidden_layers;
    let unsupported = |name: &str, why: String| ModelError::Unsupported {
        name: name.to_string(),
        why,
    };
    let v4_layout = qcfg.raw.v4_layout();
    let v3_layout = qcfg.raw.v3_layout();
    if let Some(l) = &v4_layout
        && (l.expert_tiers.len() != layers as usize || l.attn_tiers.len() != layers as usize)
    {
        return Err(unsupported(
            "quantization_config.expert_tiers",
            format!(
                "{} expert / {} attention tiers for {layers} text layers",
                l.expert_tiers.len(),
                l.attn_tiers.len()
            ),
        ));
    }
    if let Some(l) = &v3_layout
        && (l.expert_tiers.len() != layers as usize || l.attn_tiers.len() != layers as usize)
    {
        return Err(unsupported(
            "quantization_config.expert_tiers",
            format!(
                "{} expert / {} attention tiers for {layers} text layers",
                l.expert_tiers.len(),
                l.attn_tiers.len()
            ),
        ));
    }
    let arch = hrnax_arch_from_config(cfg);
    let opts = PackOptions {
        block_size: None,
        t8_expert_layers: qcfg.t8_expert_layers.iter().copied().collect(),
        int8_embed: false,
    };
    let expected = match (&v4_layout, &v3_layout) {
        (Some(l), _) => expected_manifest_v4(&arch, &opts, l),
        (None, Some(l)) => expected_manifest_v3(&arch, &opts, l),
        (None, None) => expected_manifest(&arch, &opts),
    };
    let mut observed: BTreeMap<String, (String, Vec<u64>)> = BTreeMap::new();
    for id in pack.pack().ids() {
        let e = pack.entry(id);
        observed.insert(e.name.clone(), (e.dtype_raw.clone(), e.shape.clone()));
    }
    let (missing, unexpected, mismatches) = verify_manifest_names(&expected, &observed);
    if let Some(m) = missing.first() {
        return Err(ModelError::MissingWeight(m.clone()));
    }
    if let Some(u) = unexpected.first() {
        return Err(ModelError::Unsupported {
            name: u.clone(),
            why: "not a tensor of this hrnax Inkling 2 model".into(),
        });
    }
    if let Some(mm) = mismatches.first() {
        return Err(ModelError::Unsupported {
            name: mm.clone(),
            why: "dtype or shape does not match the hrnax Inkling 2 manifest".into(),
        });
    }
    // Attention: 6 HR-NAX dense groups per `t8`/`t4` layer (plus 1 if the head is T8 dense, 0 if
    // ZipfT8T4), 6 exact BF16 groups per `bf16` layer (`hrnax-n-dense`).
    let bf16_layers = (0..layers)
        .filter(|&l| qcfg.attn_tier(l) == Some(AttnTier::Bf16))
        .count();
    let zipf_head_expected = v4_layout
        .as_ref()
        .is_some_and(|l| l.head_tier == HeadTier::ZipfT8T4);
    let head_dense = if zipf_head_expected { 0 } else { 1 };
    let want_dense = head_dense + 6 * (layers as usize - bf16_layers);
    let got_dense = pack.admission().dense_groups.len();
    let want_bf16 = 6 * bf16_layers;
    let got_bf16 = pack.admission().dense_bf16.len();
    if got_dense != want_dense || got_bf16 != want_bf16 {
        return Err(ModelError::Unsupported {
            name: pack.pack().dir().display().to_string(),
            why: format!(
                "expected {want_dense} hrnax dense + {want_bf16} BF16 attention groups, got {got_dense} + {got_bf16}"
            ),
        });
    }
    if zipf_head_expected
        && !pack
            .zipf_head()
            .is_some_and(|z| z.base == "model.llm.unembed")
    {
        return Err(ModelError::MissingWeight("model.llm.unembed".into()));
    }
    for l in 0..layers {
        let want_tier = qcfg.attn_tier(l);
        for proj in ATTN_PROJS {
            let base = format!("model.llm.layers.{l}.attn.{proj}");
            let ok = match want_tier {
                Some(AttnTier::Bf16) => {
                    pack.dense_bf16(&base).is_some() && pack.dense(&base).is_none()
                }
                Some(AttnTier::T4) => {
                    pack.dense(&base).is_some_and(|g| g.tier == Tier::T4)
                        && pack.dense_bf16(&base).is_none()
                }
                Some(AttnTier::T8) | None => {
                    pack.dense(&base).is_some_and(|g| g.tier == Tier::T8)
                        && pack.dense_bf16(&base).is_none()
                }
            };
            if !ok {
                return Err(unsupported(
                    &base,
                    format!("attention linear does not match the declared tier {want_tier:?}"),
                ));
            }
        }
    }
    let want_banks = layers as usize;
    let got_banks = pack.admission().expert_banks.len() + pack.admission().native_banks.len();
    if got_banks != want_banks {
        return Err(ModelError::Unsupported {
            name: pack.pack().dir().display().to_string(),
            why: format!("expected {want_banks} expert banks, got {got_banks}"),
        });
    }
    // Every layer's bank is of its declared tier.
    for l in 0..layers {
        let prefix = format!("model.llm.layers.{l}.mlp.experts");
        let tier = qcfg.expert_tier(l);
        let ok = match tier {
            Some(ExpertTier::T4 | ExpertTier::T8) => pack.expert_bank(&prefix).is_some(),
            Some(ExpertTier::Nvfp4) => pack
                .native_bank(&prefix)
                .is_some_and(|b| b.format == NativeFormat::Nvfp4),
            Some(ExpertTier::Mxfp8) => pack
                .native_bank(&prefix)
                .is_some_and(|b| b.format == NativeFormat::Mxfp8),
            None => false,
        };
        if !ok {
            return Err(unsupported(
                &prefix,
                format!("bank does not match the declared expert tier {tier:?}"),
            ));
        }
    }
    Ok(())
}

/// An admitted `hrnax-v1` Inkling 2 pack as a [`WeightSource`]: streams plain tensors, `T8`/`T4`
/// dense linears (with stable `su_key` for shared-`su` buffer deduplication), and stacked `T4`/`T8`
/// routed-expert banks directly from mmap storage.
pub struct HrnaxPackSource<'a> {
    pack: &'a HrnaxPack,
}

impl<'a> HrnaxPackSource<'a> {
    /// Validate `pack` against `cfg` and wrap it as a [`WeightSource`].
    pub fn new(cfg: &Config, pack: &'a HrnaxPack) -> Result<Self> {
        validate_hrnax_pack(cfg, pack)?;
        Ok(HrnaxPackSource { pack })
    }

    pub fn pack(&self) -> &'a HrnaxPack {
        self.pack
    }
}

impl WeightSource for HrnaxPackSource<'_> {
    fn attn_bf16(&self, layer: u32) -> bool {
        self.pack
            .config()
            .is_some_and(|c| c.attn_tier(layer) == Some(AttnTier::Bf16))
    }

    fn plain(&self, name: &str) -> Option<PlainTensor> {
        let id = self.pack.plain(name)?;
        let e = self.pack.entry(id);
        let dtype = e.dtype?;
        elem_of(dtype)?;
        Some(PlainTensor {
            dtype,
            shape: e.shape.clone(),
            bytes: self.pack.bytes(id).to_vec(),
        })
    }

    fn with_plain(&self, name: &str, f: &mut dyn FnMut(Dtype, &[u64], &[u8])) -> bool {
        let Some(id) = self.pack.plain(name) else {
            return false;
        };
        let e = self.pack.entry(id);
        let Some(dtype) = e.dtype else {
            return false;
        };
        f(dtype, &e.shape, self.pack.bytes(id));
        true
    }

    fn with_hrnax_linear(&self, base: &str, f: &mut dyn FnMut(HrnaxLinearRef<'_>)) -> bool {
        let Some(g) = self.pack.dense(base) else {
            return false;
        };
        let su_key = Some((u64::from(g.su.shard) << 32) | u64::from(g.su.tensor));
        f(HrnaxLinearRef {
            in_features: g.in_features,
            out_features: g.out_features,
            tier: g.tier,
            w: self.pack.bytes(g.w),
            s: self.pack.bytes(g.s),
            su: self.pack.bytes(g.su),
            su_key,
        });
        true
    }

    fn with_hrnax_bank(&self, experts_prefix: &str, f: &mut dyn FnMut(HrnaxBankRef<'_>)) -> bool {
        let Some(b) = self.pack.expert_bank(experts_prefix) else {
            return false;
        };
        f(HrnaxBankRef {
            experts: b.experts,
            hidden: b.hidden,
            inter: b.inter,
            tier: b.tier,
            codec: b.codec,
            gate_up_w: self.pack.bytes(b.gate_up_w),
            gate_up_s: self.pack.bytes(b.gate_up_s),
            gate_up_su: self.pack.bytes(b.gate_up_su),
            down_w: self.pack.bytes(b.down_w),
            down_s: self.pack.bytes(b.down_s),
            down_su: self.pack.bytes(b.down_su),
        });
        true
    }

    fn with_native_bank(&self, experts_prefix: &str, f: &mut dyn FnMut(NativeBankRef<'_>)) -> bool {
        let Some(b) = self.pack.native_bank(experts_prefix) else {
            return false;
        };
        let p = self.pack;
        let fmt = match b.format {
            NativeFormat::Nvfp4 => NativeFmt::NvFp4,
            NativeFormat::Mxfp8 => NativeFmt::MxFp8,
        };
        let wide = |set: &hrnax_format::RowSet| {
            (b.values_checked && fmt == NativeFmt::MxFp8).then(|| set.count())
        };
        f(NativeBankRef {
            fmt,
            experts: b.experts,
            hidden: b.hidden,
            inter: b.inter,
            w13: NativeMatRef {
                codes: p.bytes(b.w13),
                scales: p.bytes(b.w13_scale),
                amax: b.w13_amax.map(|id| p.bytes(id)),
                denom: b.w13_denom.map(|id| p.bytes(id)),
                wide_rows: wide(&b.w13_wide_rows),
            },
            w2: NativeMatRef {
                codes: p.bytes(b.w2),
                scales: p.bytes(b.w2_scale),
                amax: b.w2_amax.map(|id| p.bytes(id)),
                denom: b.w2_denom.map(|id| p.bytes(id)),
                wide_rows: wide(&b.w2_wide_rows),
            },
        });
        true
    }

    fn with_zipf_head(&self, base: &str, f: &mut dyn FnMut(ZipfHeadRef<'_>)) -> bool {
        let Some(z) = self.pack.zipf_head() else {
            return false;
        };
        if z.base != base {
            return false;
        }
        f(ZipfHeadRef {
            in_features: z.in_features,
            vocab_size: z.vocab_size,
            t8_rows: z.t8_rows,
            t4_rows: z.t4_rows,
            tail_codec: z.tail_codec,
            w_t8: self.pack.bytes(z.w_t8),
            s_t8: self.pack.bytes(z.s_t8),
            w_t4: self.pack.bytes(z.w_t4),
            s_t4: self.pack.bytes(z.s_t4),
            su: self.pack.bytes(z.su),
            vocab_perm: self.pack.bytes(z.vocab_perm),
        });
        true
    }
}
