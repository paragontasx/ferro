//! High-level validated `HrnaxPack` wrapper with O(log N) lookup of dense linears,
//! stacked routed-expert banks, native expert banks, `BF16` dense linears, and plain tensors.

use std::collections::BTreeMap;
use std::path::Path;

use safetensors_mmap::{Pack, TensorEntry, TensorId};

use crate::admit::{Admission, AdmitPolicy, admit_with_config};
use crate::classify::{
    DenseBf16Group, DenseGroup, ExpertBankGroup, Int8EmbedGroup, NativeBankGroup,
    SplitExpertBankGroup, T6DenseGroup, TensorClass, Verdict, ZipfHeadGroup,
};
use crate::config::{HrnaxConfig, read_quantization_config};
use crate::error::{HrnaxFormatError, Result};
use crate::summary::Summary;

/// An opened and admitted `hrnax-v1`, `hrnax-v3`, `hrnax-v4`, or `hrnax-v6` pack.
#[derive(Debug)]
pub struct HrnaxPack {
    pack: Pack,
    config: Option<HrnaxConfig>,
    admission: Admission,
    dense_idx: BTreeMap<String, usize>,
    t6_dense_idx: BTreeMap<String, usize>,
    bank_idx: BTreeMap<String, usize>,
    split_bank_idx: BTreeMap<String, usize>,
    native_idx: BTreeMap<String, usize>,
    bf16_idx: BTreeMap<String, usize>,
    plain_idx: BTreeMap<String, TensorId>,
}

impl HrnaxPack {
    /// Open `dir`, read and validate `config.json`'s `quantization_config` (v1 or v3), and admit
    /// every tensor under [`AdmitPolicy::v1`] (value checks on). Refuses the pack if any tensor
    /// is unknown or refused, or a v3 layer lacks its declared tensors.
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_with_policy(dir, &AdmitPolicy::v1())
    }

    /// Like [`HrnaxPack::open`], with a custom [`AdmitPolicy`].
    pub fn open_with_policy(dir: &Path, policy: &AdmitPolicy) -> Result<Self> {
        let config = read_quantization_config(dir)?;
        let pack = Pack::open(dir)?;
        let admission = admit_with_config(&pack, Some(&config.raw), policy);
        Self::from_parts(pack, Some(config), admission)
    }

    /// Open `dir` without reading `config.json` (storage-only admission under `policy`). Only
    /// `hrnax-v1` tensor classes can be admitted this way; native expert banks and `BF16`
    /// attention need the v3 config and are refused.
    pub fn open_storage_only(dir: &Path, policy: &AdmitPolicy) -> Result<Self> {
        let pack = Pack::open(dir)?;
        let admission = admit_with_config(&pack, None, policy);
        Self::from_parts(pack, None, admission)
    }

    fn from_parts(pack: Pack, config: Option<HrnaxConfig>, admission: Admission) -> Result<Self> {
        if !admission.ok() {
            let detail = admission
                .config_error
                .clone()
                .or_else(|| {
                    admission
                        .tensors
                        .iter()
                        .find(|tv| tv.verdict != Verdict::Admitted)
                        .map(|tv| {
                            format!(
                                "{}: {} ({})",
                                pack.entry(tv.id).name,
                                tv.verdict.name(),
                                tv.detail
                            )
                        })
                })
                .or_else(|| admission.layout_errors.first().cloned())
                .unwrap_or_default();
            return Err(HrnaxFormatError::AdmissionRefused {
                unknown: admission.summary.unknown,
                refused: admission.summary.refused_tensors,
                detail,
            });
        }

        let dense_idx = admission
            .dense_groups
            .iter()
            .enumerate()
            .map(|(i, g)| (g.base.clone(), i))
            .collect();
        let t6_dense_idx = admission
            .t6_dense_groups
            .iter()
            .enumerate()
            .map(|(i, g)| (g.base.clone(), i))
            .collect();
        let bank_idx = admission
            .expert_banks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.prefix.clone(), i))
            .collect();
        let split_bank_idx = admission
            .split_expert_banks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.prefix.clone(), i))
            .collect();
        let native_idx = admission
            .native_banks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.prefix.clone(), i))
            .collect();
        let bf16_idx = admission
            .dense_bf16
            .iter()
            .enumerate()
            .map(|(i, g)| (g.base.clone(), i))
            .collect();
        let plain_idx = admission
            .tensors
            .iter()
            .filter(|tv| {
                tv.verdict == Verdict::Admitted && matches!(tv.class, TensorClass::Plain(_))
            })
            .map(|tv| (pack.entry(tv.id).name.clone(), tv.id))
            .collect();

        Ok(Self {
            pack,
            config,
            admission,
            dense_idx,
            t6_dense_idx,
            bank_idx,
            split_bank_idx,
            native_idx,
            bf16_idx,
            plain_idx,
        })
    }

    pub fn pack(&self) -> &Pack {
        &self.pack
    }

    pub fn config(&self) -> Option<&HrnaxConfig> {
        self.config.as_ref()
    }

    pub fn admission(&self) -> &Admission {
        &self.admission
    }

    pub fn summary(&self) -> &Summary {
        &self.admission.summary
    }

    /// Look up an admitted dense quantized linear by `<base>` (e.g. `model.llm.unembed`).
    pub fn dense(&self, base: &str) -> Option<&DenseGroup> {
        self.dense_idx
            .get(base)
            .map(|&i| &self.admission.dense_groups[i])
    }

    /// Look up an admitted `hrnax-v6` `T6` dense quantized linear by `<base>`.
    pub fn t6_dense(&self, base: &str) -> Option<&T6DenseGroup> {
        self.t6_dense_idx
            .get(base)
            .map(|&i| &self.admission.t6_dense_groups[i])
    }

    /// Look up an admitted stacked expert bank by `<prefix>` (e.g. `model.llm.layers.0.mlp.experts`).
    pub fn expert_bank(&self, prefix: &str) -> Option<&ExpertBankGroup> {
        self.bank_idx
            .get(prefix)
            .map(|&i| &self.admission.expert_banks[i])
    }

    /// Look up an admitted `hrnax-v6` contiguous split expert bank by `<prefix>`.
    pub fn split_expert_bank(&self, prefix: &str) -> Option<&SplitExpertBankGroup> {
        self.split_bank_idx
            .get(prefix)
            .map(|&i| &self.admission.split_expert_banks[i])
    }

    /// The admitted `hrnax-v6` block-128 `INT8` input embedding table, if present (`int8_embed: true`).
    pub fn int8_embed(&self) -> Option<&Int8EmbedGroup> {
        self.admission.int8_embed.as_ref()
    }

    /// Look up an admitted native expert bank by `<prefix>` (e.g. `model.llm.layers.0.mlp.experts`).
    pub fn native_bank(&self, prefix: &str) -> Option<&NativeBankGroup> {
        self.native_idx
            .get(prefix)
            .map(|&i| &self.admission.native_banks[i])
    }

    /// Look up an admitted `BF16` dense linear by `<base>` (e.g. `model.llm.layers.0.attn.wq_du`).
    pub fn dense_bf16(&self, base: &str) -> Option<&DenseBf16Group> {
        self.bf16_idx
            .get(base)
            .map(|&i| &self.admission.dense_bf16[i])
    }

    /// The admitted `hrnax-v4` Zipf unembed head, if present (`head_tier = zipf_t8_t4`).
    pub fn zipf_head(&self) -> Option<&ZipfHeadGroup> {
        self.admission.zipf_head.as_ref()
    }

    /// Look up an admitted plain tensor by full name (e.g. `model.llm.embed.weight`).
    pub fn plain(&self, name: &str) -> Option<TensorId> {
        self.plain_idx.get(name).copied()
    }

    pub fn entry(&self, id: TensorId) -> &TensorEntry {
        self.pack.entry(id)
    }

    pub fn bytes(&self, id: TensorId) -> &[u8] {
        self.pack.bytes(id)
    }

    pub fn release_pages(&self) {
        self.pack.release_pages();
    }
}
