//! Synthetic `hrnax-v1` / `hrnax-v3` pack writer for unit and integration tests (feature `testkit`
//! or `#[cfg(test)]`).
//!
//! Writes valid `.safetensors` shards, `model.safetensors.index.json`, and `config.json` into a
//! caller-provided directory, supporting tiny Inkling-shaped packs with Candidate A (all-`T4`
//! experts), Candidate B (selected `T8` expert layers), and `hrnax-v3` layouts (native `NVFP4` /
//! `MXFP8` banks, `BF16` attention), plus targeted mutation helpers for negative admission tests.
//!
//! Manifest tensors are zero except where admission checks values: `hrq_s` / `hrq_su` = 1.0,
//! NVFP4 block scales = E4M3 1.0 (`0x38`), `amax` = 1.0, denominators = 2688.0, MXFP8 E8M0 = 127.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use hrnax_ref::{
    AttnTier, BaseExpertCodec, DType, HeadTier, Inkling2Arch, ModelFamily, PackOptions,
    QuantizationConfig, Qwen4Arch, TensorSpec, V3Layout, V4Layout, V6Layout, expected_manifest,
    expected_manifest_qwen4_v6, expected_manifest_v3, expected_manifest_v4,
};

/// One owned tensor specification ready to serialize into a `.safetensors` shard.
#[derive(Clone, Debug)]
pub struct RawTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

impl RawTensor {
    pub fn zeros(
        name: impl Into<String>,
        dtype: impl Into<String>,
        shape: Vec<u64>,
        elem_bytes: usize,
    ) -> Self {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        Self {
            name: name.into(),
            dtype: dtype.into(),
            shape,
            bytes: vec![0u8; count * elem_bytes],
        }
    }
}

impl RawTensor {
    /// A tensor whose every element is the little-endian `elem` bytes.
    pub fn filled(
        name: impl Into<String>,
        dtype: impl Into<String>,
        shape: Vec<u64>,
        elem: &[u8],
    ) -> Self {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        Self {
            name: name.into(),
            dtype: dtype.into(),
            shape,
            bytes: elem.repeat(count),
        }
    }

    /// An `F16` tensor of ones (a valid `hrq_s` / `hrq_su` under value checks).
    pub fn f16_ones(name: impl Into<String>, shape: Vec<u64>) -> Self {
        Self::filled(name, "F16", shape, &0x3C00u16.to_le_bytes())
    }
}

fn json_str(s: &str) -> String {
    serde_json::to_string(s).expect("serialize string")
}

/// Write a single valid `.safetensors` shard.
pub fn write_shard(path: &Path, tensors: &[RawTensor]) {
    let mut parts = Vec::with_capacity(tensors.len());
    let mut cursor = 0u64;
    for t in tensors {
        let begin = cursor;
        let end = cursor + t.bytes.len() as u64;
        cursor = end;
        let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        parts.push(format!(
            "{}:{{\"dtype\":{},\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            json_str(&t.name),
            json_str(&t.dtype),
            shape.join(","),
            begin,
            end
        ));
    }
    let mut header = format!("{{{}}}", parts.join(",")).into_bytes();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut f = std::fs::File::create(path).expect("create shard");
    f.write_all(&(header.len() as u64).to_le_bytes())
        .expect("write header len");
    f.write_all(&header).expect("write header");
    for t in tensors {
        f.write_all(&t.bytes).expect("write tensor bytes");
    }
}

/// Write `model.safetensors.index.json` mapping every tensor in `shards` (`(filename, tensors)`).
pub fn write_index(path: &Path, shards: &[(&str, &[RawTensor])]) {
    let mut total_size = 0u64;
    let mut entries = Vec::new();
    for (fname, tensors) in shards {
        for t in *tensors {
            total_size += t.bytes.len() as u64;
            entries.push(format!("{}:{}", json_str(&t.name), json_str(fname)));
        }
    }
    let body = format!(
        "{{\"metadata\":{{\"total_size\":{total_size}}},\"weight_map\":{{{}}}}}",
        entries.join(",")
    );
    std::fs::write(path, body).expect("write index");
}

/// Write a `config.json` containing the given `quantization_config`.
pub fn write_config_json(dir: &Path, qcfg: &QuantizationConfig) {
    let root = serde_json::json!({
        "model_type": "inkling2_loop",
        "quantization_config": qcfg,
    });
    let text = serde_json::to_string_pretty(&root).expect("serialize config.json");
    std::fs::write(dir.join("config.json"), text).expect("write config.json");
}

/// Write a complete single-shard or multi-shard pack directory with `config.json` and index.
pub fn write_pack(dir: &Path, qcfg: Option<&QuantizationConfig>, tensors: &[RawTensor]) {
    std::fs::create_dir_all(dir).expect("create pack dir");
    let shard_name = "model-00001-of-00001.safetensors";
    write_shard(&dir.join(shard_name), tensors);
    write_index(
        &dir.join("model.safetensors.index.json"),
        &[(shard_name, tensors)],
    );
    if let Some(cfg) = qcfg {
        write_config_json(dir, cfg);
    }
}

/// Tiny 24-layer Inkling 2 geometry (`hidden=128`, `inter=128`, `E=4`, `vocab=128`) whose layer
/// structure (full/sliding layers, loop core `6..18`, layers `20..23` for Candidate B) matches
/// Inkling 2 Mini while fitting in a few megabytes on disk.
pub fn tiny_inkling2_arch() -> Inkling2Arch {
    Inkling2Arch {
        hidden_size: 128,
        num_hidden_layers: 24,
        vocab_size: 128,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 64,
        d_rel: 16,
        rel_extent: 32,
        sliding_window_size: 32,
        sconv_kernel_size: 4,
        local_layer_ids: vec![
            0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
        ],
        n_routed_experts: 4,
        intermediate_size: 128,
        loop_core_start: 6,
        loop_core_end: 18,
        loop_gate_rank: 16,
        vision_hidden_size: 32,
        vision_num_hidden_layers: 2,
        vision_mlp_width: 64,
        vision_native_patch_size: 4,
        vision_adapter_merge_size: 2,
        vision_projection_hidden_dim: 64,
        vision_projector_bias: false,
        vision_posemb_grid_size: 4,
    }
}

/// The admission-valid fill element for a manifest tensor (see the module docs), or `None` for 0.
fn fill_elem(spec: &TensorSpec) -> Option<Vec<u8>> {
    let n = spec.name.as_str();
    if n.ends_with(".hrq_s")
        || n.ends_with(".hrq_s_t8")
        || n.ends_with(".hrq_s_t4")
        || n.ends_with(".hrq_su")
        || n.ends_with(".scales_f16")
    {
        return Some(0x3C00u16.to_le_bytes().to_vec()); // F16 1.0
    }
    if n.ends_with("_weight_amax") {
        return Some(1.0f32.to_le_bytes().to_vec());
    }
    if n.ends_with("_weight_outer_scale_denominator") {
        return Some(2688.0f32.to_le_bytes().to_vec());
    }
    if n.ends_with("_weight_scale") {
        return Some(match spec.dtype {
            DType::F8E4M3 => vec![0x38], // E4M3 1.0 (NVFP4 block scale)
            _ => vec![127],              // E8M0 2^0 (MXFP8 block scale)
        });
    }
    None
}

/// One [`RawTensor`] for a manifest entry, filled as described in the module docs.
pub fn spec_tensor(spec: TensorSpec) -> RawTensor {
    if spec.name.ends_with(".hrq_vocab_perm") && spec.dtype == DType::U32 {
        let vocab = spec.shape[0] as usize;
        let mut bytes = Vec::with_capacity(vocab * 4);
        // Valid non-trivial bijection (reversed blocks of 4 or rotated by 1).
        for i in 0..vocab {
            let v = ((i + 7) % vocab) as u32;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        return RawTensor {
            name: spec.name,
            dtype: spec.dtype.name().to_string(),
            shape: spec.shape,
            bytes,
        };
    }
    let elem_bytes = spec.dtype.byte_size() as usize;
    let fill = fill_elem(&spec);
    let mut t = RawTensor::zeros(spec.name, spec.dtype.name(), spec.shape, elem_bytes);
    if let Some(f) = fill {
        for c in t.bytes.chunks_exact_mut(elem_bytes) {
            c.copy_from_slice(&f);
        }
    }
    t
}

/// Build the full list of [`RawTensor`]s matching `hrnax_ref::expected_manifest(arch, opts)`.
pub fn manifest_tensors(arch: &Inkling2Arch, opts: &PackOptions) -> Vec<RawTensor> {
    expected_manifest(arch, opts)
        .into_iter()
        .map(spec_tensor)
        .collect()
}

/// Build the full list of [`RawTensor`]s matching `hrnax_ref::expected_manifest_v3`.
pub fn manifest_tensors_v3(
    arch: &Inkling2Arch,
    opts: &PackOptions,
    layout: &V3Layout,
) -> Vec<RawTensor> {
    expected_manifest_v3(arch, opts, layout)
        .into_iter()
        .map(spec_tensor)
        .collect()
}

/// The tiny-arch N0 layout: `NVFP4` layers `0..20`, `MXFP8` `20..24`, `T8` attention.
pub fn tiny_n0_layout() -> V3Layout {
    V3Layout::n0(24, 20)
}

/// Build a tiny valid Inkling-shaped `hrnax-v3` pack for `layout` (one tier per layer of the
/// 24-layer tiny arch), optionally mutating the tensor list before writing.
pub fn write_tiny_inkling_v3_pack(
    dir: &Path,
    layout: &V3Layout,
    mutate: impl FnOnce(&mut Vec<RawTensor>),
) -> (Inkling2Arch, QuantizationConfig) {
    let arch = tiny_inkling2_arch();
    let qcfg = QuantizationConfig::v3(layout.expert_tiers.clone(), layout.attn_tiers.clone());
    let mut tensors = manifest_tensors_v3(&arch, &PackOptions::default(), layout);
    mutate(&mut tensors);
    write_pack(dir, Some(&qcfg), &tensors);
    (arch, qcfg)
}

/// Tiny Speed v1 layout (`vocab = 256` recommended when `head_tier == ZipfT8T4` so `n8 = 128 < V`):
/// all-24 `T4` experts, `T8` L0..18 + `T4` L18..24 attention, Zipf `128 / 128` head.
pub fn tiny_speed_v1_layout() -> V4Layout {
    let mut attn_tiers = vec![AttnTier::T8; 18];
    attn_tiers.extend([AttnTier::T4; 6]);
    V4Layout {
        expert_tiers: vec![hrnax_ref::ExpertTier::T4; 24],
        attn_tiers,
        head_tier: HeadTier::ZipfT8T4,
        head_t8_rows: Some(128),
    }
}

/// Tiny 24-layer Inkling 2 geometry with `vocab_size = 256` so `head_t8_rows = 128 < vocab`.
pub fn tiny_inkling2_arch_v4() -> Inkling2Arch {
    let mut arch = tiny_inkling2_arch();
    arch.vocab_size = 256;
    arch
}

/// Build the full list of [`RawTensor`]s matching `hrnax_ref::expected_manifest_v4`.
pub fn manifest_tensors_v4(
    arch: &Inkling2Arch,
    opts: &PackOptions,
    layout: &V4Layout,
) -> Vec<RawTensor> {
    expected_manifest_v4(arch, opts, layout)
        .into_iter()
        .map(spec_tensor)
        .collect()
}

/// Build a tiny valid Inkling-shaped `hrnax-v4` pack for `layout`.
pub fn write_tiny_inkling_v4_pack(
    dir: &Path,
    arch: &Inkling2Arch,
    layout: &V4Layout,
    mutate: impl FnOnce(&mut Vec<RawTensor>),
) -> QuantizationConfig {
    let qcfg = QuantizationConfig::v4(
        layout.expert_tiers.clone(),
        layout.attn_tiers.clone(),
        layout.head_tier,
        layout.head_t8_rows,
    );
    let mut tensors = manifest_tensors_v4(arch, &PackOptions::default(), layout);
    mutate(&mut tensors);
    write_pack(dir, Some(&qcfg), &tensors);
    qcfg
}

/// Mutable access to the tensor called `name` in a list built by this module.
pub fn tensor_mut<'a>(tensors: &'a mut [RawTensor], name: &str) -> &'a mut RawTensor {
    tensors
        .iter_mut()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no tensor {name}"))
}

/// Build a tiny valid Inkling-shaped `hrnax-v1` pack (all-`T4` Cand A or mixed-`T8` Cand B)
/// inside `dir`, optionally mutating the tensor list before writing.
pub fn write_tiny_inkling_pack(
    dir: &Path,
    opts: &PackOptions,
    mutate: impl FnOnce(&mut Vec<RawTensor>),
) -> (Inkling2Arch, QuantizationConfig) {
    let arch = tiny_inkling2_arch();
    let qcfg = QuantizationConfig::from_options(opts);
    let mut tensors = manifest_tensors(&arch, opts);
    mutate(&mut tensors);
    write_pack(dir, Some(&qcfg), &tensors);
    (arch, qcfg)
}

/// Helper to build a minimal custom pack containing explicit dense/bank/plain tensors.
pub fn pack_map(tensors: Vec<RawTensor>) -> BTreeMap<String, RawTensor> {
    tensors.into_iter().map(|t| (t.name.clone(), t)).collect()
}

/// Tiny Qwen4 `Q1-128G`-style `hrnax-v6` layout (`4` layers: `3` DeltaNet `T8` + `1` QSA `BF16`,
/// zero 4-bit experts `[2, 6, 0]`, `T8` head, `BF16` embed, `BF16` acts).
pub fn tiny_qwen4_q1_layout() -> V6Layout {
    V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: vec![[2, 6, 0, 0]; 4],
        expert_gu_tier_counts: Vec::new(),
        expert_dn_tier_counts: Vec::new(),
        attn_tiers: vec![AttnTier::T8, AttnTier::T8, AttnTier::T8, AttnTier::Bf16],
        shared_expert_tier: Some(AttnTier::T8),
        head_tier: HeadTier::T8,
        head_t8_rows: None,
        int8_embed: false,
        act_dtype: "bfloat16".to_string(),
        kv_dtype: Some("q8".to_string()),
        ple_format: Some("external_q8_mmap".to_string()),
        t4_codec: BaseExpertCodec::T4,
        t3_codec: None,
    }
}

/// Tiny Qwen4 `S1-32G`-style `hrnax-v6` layout (`4` layers, `T8` DeltaNet/QSA, `[1, 2, 5]` on L0–L1
/// and tail-protected `[2, 6, 0]` on L2–L3, Zipf `128/128` head, `INT8 block_128` embed).
pub fn tiny_qwen4_s1_layout() -> V6Layout {
    V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: vec![[1, 2, 5, 0], [1, 2, 5, 0], [2, 6, 0, 0], [2, 6, 0, 0]],
        expert_gu_tier_counts: Vec::new(),
        expert_dn_tier_counts: Vec::new(),
        attn_tiers: vec![AttnTier::T8; 4],
        shared_expert_tier: Some(AttnTier::T8),
        head_tier: HeadTier::ZipfT8T4,
        head_t8_rows: Some(128),
        int8_embed: true,
        act_dtype: "bfloat16".to_string(),
        kv_dtype: Some("q8".to_string()),
        ple_format: Some("external_q8_mmap".to_string()),
        t4_codec: BaseExpertCodec::T4,
        t3_codec: None,
    }
}

/// Build the full list of [`RawTensor`]s matching `hrnax_ref::expected_manifest_qwen4_v6`.
pub fn manifest_tensors_qwen4_v6(arch: &Qwen4Arch, layout: &V6Layout) -> Vec<RawTensor> {
    expected_manifest_qwen4_v6(arch, layout)
        .into_iter()
        .map(spec_tensor)
        .collect()
}

/// Write a tiny valid Qwen4 `hrnax-v6` pack inside `dir`, optionally mutating its tensors.
pub fn write_tiny_qwen4_v6_pack(
    dir: &Path,
    arch: &Qwen4Arch,
    layout: &V6Layout,
    mutate: impl FnOnce(&mut Vec<RawTensor>),
) -> QuantizationConfig {
    let qcfg = QuantizationConfig::v6(layout);
    let mut tensors = manifest_tensors_qwen4_v6(arch, layout);
    mutate(&mut tensors);
    std::fs::create_dir_all(dir).expect("create pack dir");
    let shard_name = "model-00001-of-00001.safetensors";
    write_shard(&dir.join(shard_name), &tensors);
    write_index(
        &dir.join("model.safetensors.index.json"),
        &[(shard_name, &tensors)],
    );
    let root = serde_json::json!({
        "model_type": "qwen4_moe",
        "quantization_config": &qcfg,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&root).expect("serialize config.json"),
    )
    .expect("write config.json");
    qcfg
}
