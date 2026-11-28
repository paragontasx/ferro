//! The toy `hrnax-v1` Inkling 2 pack (feature `testkit`): a seeded random model with the real
//! structure, small enough for tests, so the real admission, bill, loader and serving path run on it.
//!
//! Shape: 4 layers, a 2-layer core (layers 1–2) run twice (visits 0, 1, 2, 1, 2, 3), one full layer
//! (3, visited once), hidden 128, 8 × 32 query and 4 × 32 key heads, 8 experts of width 128 (top 2),
//! a 2-layer vision tower of width 128. The vocabulary is the real id range (200,064 rows, 200,058
//! defined) so the toy tokenizer keeps Inkling's special ids (`fixtures/tok/inkling2-toy`).
//! Random weights only: nothing real is read.
//!
//! The `hrnax-v3` variant ([`write_toy_hrnax_v3_pack`]) keeps the same T8 attention and head and
//! stores the experts as synthetic native NVFP4 / MXFP8 banks under the release's tensor names
//! (`mlp.experts.w13_weight`, `w13_weight_scale`, …), per the layout's expert tiers.

use std::collections::HashMap;
use std::path::Path;

use hrnax_format::Tier;
use hrnax_ref::{
    AttnTier, DType, ExpertTier, HeadTier, PackOptions, QuantizationConfig, TensorSpec, V3Layout,
    V4Layout, expected_manifest, expected_manifest_v3, expected_manifest_v4,
};
use safetensors_mmap::Dtype;
use safetensors_mmap::testkit::{write_index, write_shard};
use serde_json::{Value, json};

use crate::config::Config;
use crate::pack::hrnax_arch_from_config;

pub use crate::TOY_MARKER;

/// The real config, which the toy config overrides.
const REAL_CONFIG: &str = include_str!("../tests/data/inkling2_config.json");
/// The toy tokenizer with Inkling's added tokens at their real ids, and its generation config.
pub const TOY_TOKENIZER: &str = include_str!("../../../fixtures/tok/inkling2-toy/tokenizer.json");
pub const TOY_GENERATION_CONFIG: &str =
    include_str!("../../../fixtures/tok/inkling2-toy/generation_config.json");
/// The pack's chat template (byte-identical to the original's).
pub const TEMPLATE: &str = include_str!("../../../fixtures/chat/inkling2_chat_template.jinja");

/// The toy `config.json` with `quantization_config` set to `hrnax-v1` (all-`T4` experts when
/// `t8_expert_layers` is empty, or promoted `T8` expert layers such as `&[3]`).
pub fn toy_hrnax_config_json(t8_expert_layers: &[u32]) -> String {
    let opts = PackOptions {
        block_size: None,
        t8_expert_layers: t8_expert_layers.to_vec(),
        int8_embed: false,
    };
    toy_config_json_with(&QuantizationConfig::from_options(&opts))
}

/// The toy `config.json` with an `hrnax-v3` `quantization_config` for `layout` (4 layers).
pub fn toy_hrnax_v3_config_json(layout: &V3Layout) -> String {
    toy_config_json_with(&QuantizationConfig::v3(
        layout.expert_tiers.clone(),
        layout.attn_tiers.clone(),
    ))
}

/// The toy N0 layout: NVFP4 experts on layers 0–1, MXFP8 on 2–3, T8 attention (the release's
/// split, scaled to the toy's 4 layers).
pub fn toy_n0_layout() -> V3Layout {
    V3Layout::n0(4, 2)
}

/// The toy `hrnax-v4` Speed layout: all-`T4` experts, `T8` attention on layers 0–2, `T4` attention
/// on layer 3, and `ZipfT8T4` head (`128` T8 rows, `199,936` T4 rows = `200,064` total vocab).
pub fn toy_speed_v4_layout() -> V4Layout {
    V4Layout {
        expert_tiers: vec![ExpertTier::T4; 4],
        attn_tiers: vec![AttnTier::T8, AttnTier::T8, AttnTier::T8, AttnTier::T4],
        head_tier: HeadTier::ZipfT8T4,
        head_t8_rows: Some(128),
    }
}

/// The toy `config.json` with an `hrnax-v4` `quantization_config` for `layout` (4 layers).
pub fn toy_hrnax_v4_config_json(layout: &V4Layout) -> String {
    toy_config_json_with(&QuantizationConfig::v4(
        layout.expert_tiers.clone(),
        layout.attn_tiers.clone(),
        layout.head_tier,
        layout.head_t8_rows,
    ))
}

fn toy_config_json_with(qcfg: &QuantizationConfig) -> String {
    let mut v: Value = serde_json::from_str(REAL_CONFIG).expect("the real config parses");
    let t = v["text_config"].as_object_mut().expect("text_config");
    for (k, x) in [
        ("hidden_size", json!(128)),
        ("num_hidden_layers", json!(4)),
        ("vocab_size", json!(200_064)),
        ("unpadded_vocab_size", json!(200_058)),
        ("num_attention_heads", json!(8)),
        ("num_key_value_heads", json!(4)),
        ("head_dim", json!(32)),
        ("swa_num_attention_heads", json!(8)),
        ("swa_num_key_value_heads", json!(4)),
        ("swa_head_dim", json!(32)),
        ("d_rel", json!(16)),
        ("rel_extent", json!(16)),
        ("sliding_window_size", json!(16)),
        ("local_layer_ids", json!([0, 1, 2])),
        ("log_scaling_n_floor", json!(8)),
        ("n_layers_per_attn_res_block", json!(2)),
        ("n_routed_experts", json!(8)),
        ("num_experts_per_tok", json!(2)),
        ("intermediate_size", json!(128)),
        ("route_scale", json!(2.5)),
        (
            "loop_config",
            json!({"core_start": 1, "core_end": 3, "num_passes": 2, "gate_rank": 16, "is_varloop": false}),
        ),
    ] {
        t.insert(k.into(), x);
    }
    let vis = v["vision_config"].as_object_mut().expect("vision_config");
    for (k, x) in [
        ("text_hidden_size", json!(128)),
        ("projection_hidden_dim", json!(128)),
        ("hidden_size", json!(128)),
        ("num_hidden_layers", json!(2)),
        ("num_attention_heads", json!(2)),
        ("mlp_ratio", json!(1.0)),
        ("posemb_grid_size", json!(4)),
    ] {
        vis.insert(k.into(), x);
    }
    v["quantization_config"] = serde_json::to_value(qcfg).expect("qcfg json");
    serde_json::to_string_pretty(&v).expect("json")
}

/// The toy pack's config, parsed without pins.
pub fn toy_config() -> Config {
    Config::parse(&toy_hrnax_config_json(&[])).expect("the toy config parses")
}

/// xorshift64*, seeded per tensor name.
struct Rng(u64);

impl Rng {
    fn new(seed: u64, name: &str) -> Rng {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
        for b in name.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        Rng(h | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    /// Uniform in [-1, 1).
    fn sym(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Values of plain tensor `name` of `shape`: norm weights and scales near 1, biases and queries small, matrices
/// about `1/√fan_in`.
fn plain_values(rng: &mut Rng, name: &str, shape: &[u64]) -> Vec<f32> {
    let n = shape.iter().product::<u64>() as usize;
    let fan_in = *shape.last().unwrap_or(&1) as f32;
    let near_one = name.ends_with("norm.weight")
        || name.ends_with(".scale")
        || name.ends_with(".gamma")
        || (name.contains(".ln_") && name.ends_with(".weight"));
    (0..n)
        .map(|_| {
            let r = rng.sym();
            if near_one {
                1.0 + 0.1 * r
            } else if name.ends_with(".bias")
                || name.contains(".attn_res.")
                || name.contains("_queries")
            {
                0.1 * r
            } else {
                r * 1.7 / fan_in.sqrt()
            }
        })
        .collect()
}

fn encode(dtype: Dtype, v: &[f32]) -> Vec<u8> {
    match dtype {
        Dtype::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Dtype::BF16 => v
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_bits().to_le_bytes())
            .collect(),
        Dtype::F16 => v
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes())
            .collect(),
        other => panic!("toy pack: no plain values of {other:?}"),
    }
}

/// The text layer of a `model.llm.layers.{l}.…` name.
fn layer_of(name: &str) -> Option<u32> {
    name.strip_prefix("model.llm.layers.")?
        .split('.')
        .next()?
        .parse()
        .ok()
}

/// Synthetic native expert tensor bytes (weight RMS ≈ 0.06–0.09), or `None` for other tensors.
/// NVFP4: random E2M1 codes, E4M3 block scales near 1 (exponent field 6..=8), `amax` such that
/// `g = amax / 2688 ≈ 0.03`. MXFP8: E4M3 codes with exponent field 5..=9 (never NaN), E8M0
/// 121..=123; in a `wide` layer the first block of row 0 is lowered by 20 (span > 15: the
/// bfloat prefill tile).
fn native_tensor_bytes(rng: &mut Rng, spec: &TensorSpec, n: usize, wide: bool) -> Option<Vec<u8>> {
    let name = spec.name.as_str();
    if !name.contains(".mlp.experts.w") {
        return None;
    }
    if name.ends_with(".w13_weight") || name.ends_with(".w2_weight") {
        return Some(match spec.dtype {
            DType::F8E4M3 => (0..n)
                .map(|_| {
                    let r = rng.next();
                    ((((r >> 16) & 1) << 7) | ((5 + r % 5) << 3) | ((r >> 8) & 7)) as u8
                })
                .collect(),
            _ => (0..n).map(|_| (rng.next() >> 24) as u8).collect(),
        });
    }
    if name.ends_with("_weight_scale") {
        return Some(match spec.dtype {
            DType::F8E4M3 => (0..n)
                .map(|_| {
                    let r = rng.next();
                    (((6 + r % 3) << 3) | ((r >> 8) & 7)) as u8
                })
                .collect(),
            _ => {
                let mut v: Vec<u8> = (0..n).map(|_| 121 + (rng.next() % 3) as u8).collect();
                if wide {
                    v[0] -= 20;
                }
                v
            }
        });
    }
    if name.ends_with("_weight_amax") {
        return Some(
            (0..n)
                .flat_map(|e| (0.03f32 * (1.0 + 0.05 * e as f32) * 2688.0).to_le_bytes())
                .collect(),
        );
    }
    if name.ends_with("_weight_outer_scale_denominator") {
        return Some(2688.0f32.to_le_bytes().repeat(n));
    }
    None
}

/// Deterministic seeded bytes for one tensor of a toy Inkling 2 pack (`hrnax-v1` or `-v3`).
fn hrnax_tensor_bytes(
    seed: u64,
    spec: &TensorSpec,
    weight_meta: &HashMap<&str, (Tier, u64)>,
    wide_layers: &[u32],
) -> Vec<u8> {
    let mut rng = Rng::new(seed, &spec.name);
    let n = spec.shape.iter().product::<u64>() as usize;
    let wide = layer_of(&spec.name).is_some_and(|l| wide_layers.contains(&l));
    if let Some(b) = native_tensor_bytes(&mut rng, spec, n, wide) {
        return b;
    }
    if spec.name.ends_with(".hrq_w")
        || spec.name.ends_with(".hrq_w_t8")
        || spec.name.ends_with(".hrq_w_t4")
    {
        let mut out = Vec::with_capacity(n);
        let full = n / 8;
        for _ in 0..full {
            out.extend_from_slice(&rng.next().to_le_bytes());
        }
        let rem = n % 8;
        if rem > 0 {
            let tail = rng.next().to_le_bytes();
            out.extend_from_slice(&tail[..rem]);
        }
        return out;
    }
    if spec.name.ends_with(".hrq_vocab_perm") {
        let mut perm: Vec<u32> = (0..n as u32).collect();
        for i in (1..n).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        let mut out = Vec::with_capacity(n * 4);
        for v in perm {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return out;
    }
    if spec.name.ends_with(".hrq_su") {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let sign = if rng.unit() < 0.5 { -1.0f32 } else { 1.0f32 };
            let mag = 0.75 + 0.5 * rng.unit();
            out.extend_from_slice(&half::f16::from_f32(sign * mag).to_bits().to_le_bytes());
        }
        return out;
    }
    if let Some(base) = spec
        .name
        .strip_suffix(".hrq_s")
        .or_else(|| spec.name.strip_suffix(".hrq_s_t8"))
        .or_else(|| spec.name.strip_suffix(".hrq_s_t4"))
    {
        let key = if spec.name.ends_with(".hrq_s_t8") {
            format!("{base}.zipf_t8")
        } else if spec.name.ends_with(".hrq_s_t4") {
            format!("{base}.zipf_t4")
        } else {
            base.to_string()
        };
        let (tier, logical_k) = weight_meta
            .get(key.as_str())
            .copied()
            .expect("hrq_s has sibling hrq_w");
        let base_scale = match tier {
            Tier::T8 => 0.014 / (logical_k as f32).sqrt(),
            Tier::T4 => 0.22 / (logical_k as f32).sqrt(),
        };
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let s = base_scale * (0.5 + rng.unit());
            out.extend_from_slice(&half::f16::from_f32(s).to_bits().to_le_bytes());
        }
        return out;
    }
    let dtype = Dtype::parse(spec.dtype.name()).expect("known dtype");
    encode(dtype, &plain_values(&mut rng, &spec.name, &spec.shape))
}

/// Writes a seeded `hrnax-v1` toy Inkling 2 pack into `dir` (created if missing):
/// two shards, `model.safetensors.index.json`, `config.json` (`quant_method: "hrnax"`),
/// toy tokenizer, `generation_config.json`, `chat_template.jinja`, and [`TOY_MARKER`].
///
/// Pass `t8_expert_layers = &[]` for all-`T4` experts or e.g. `&[3]` for promoted `T8` layers.
pub fn write_toy_hrnax_pack(
    dir: &Path,
    seed: u64,
    t8_expert_layers: &[u32],
) -> std::io::Result<()> {
    let cfg_json = toy_hrnax_config_json(t8_expert_layers);
    let cfg = Config::parse(&cfg_json).expect("toy hrnax config parses");
    let opts = PackOptions {
        block_size: None,
        t8_expert_layers: t8_expert_layers.to_vec(),
        int8_embed: false,
    };
    let specs = expected_manifest(&hrnax_arch_from_config(&cfg), &opts);
    write_toy(dir, seed, &cfg_json, &specs, &[])
}

/// Writes a seeded `hrnax-v3` toy Inkling 2 pack into `dir` (layout of 4 layers, e.g.
/// [`toy_n0_layout`]): native NVFP4 / MXFP8 expert banks per the layout's tiers, T8 attention and
/// head; `wide_layers` lists MXFP8 layers given one row of E8M0 span > 15. Same files as
/// [`write_toy_hrnax_pack`].
pub fn write_toy_hrnax_v3_pack(
    dir: &Path,
    seed: u64,
    layout: &V3Layout,
    wide_layers: &[u32],
) -> std::io::Result<()> {
    for &l in wide_layers {
        assert_eq!(
            layout.expert_tiers.get(l as usize),
            Some(&ExpertTier::Mxfp8),
            "wide layer {l} must be MXFP8"
        );
    }
    let cfg_json = toy_hrnax_v3_config_json(layout);
    let cfg = Config::parse(&cfg_json).expect("toy hrnax-v3 config parses");
    let specs = expected_manifest_v3(
        &hrnax_arch_from_config(&cfg),
        &PackOptions::default(),
        layout,
    );
    write_toy(dir, seed, &cfg_json, &specs, wide_layers)
}

/// Writes a seeded `hrnax-v4` Speed toy Inkling 2 pack into `dir` (layout of 4 layers, e.g.
/// [`toy_speed_v4_layout`]): `T8`/`T4` attention per `attn_tiers`, `T4`/`T8` experts, and
/// `ZipfT8T4` (or `T8`) unembed head under `model.llm.unembed`.
pub fn write_toy_hrnax_v4_pack(dir: &Path, seed: u64, layout: &V4Layout) -> std::io::Result<()> {
    let cfg_json = toy_hrnax_v4_config_json(layout);
    let cfg = Config::parse(&cfg_json).expect("toy hrnax-v4 config parses");
    let specs = expected_manifest_v4(
        &hrnax_arch_from_config(&cfg),
        &PackOptions::default(),
        layout,
    );
    write_toy(dir, seed, &cfg_json, &specs, &[])
}

fn write_toy(
    dir: &Path,
    seed: u64,
    cfg_json: &str,
    specs: &[TensorSpec],
    wide_layers: &[u32],
) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut weight_meta: HashMap<String, (Tier, u64)> = HashMap::new();
    for s in specs {
        if let Some(base) = s.name.strip_suffix(".hrq_w") {
            let tier = match s.dtype {
                hrnax_ref::DType::I8 => Tier::T8,
                hrnax_ref::DType::U8 => Tier::T4,
                other => panic!("unexpected hrq_w dtype {other:?}"),
            };
            let stored_k = *s.shape.last().expect("hrq_w shape non-empty");
            let logical_k = tier.logical_k(stored_k).expect("logical_k");
            weight_meta.insert(base.to_string(), (tier, logical_k));
        } else if let Some(base) = s.name.strip_suffix(".hrq_w_t8") {
            let stored_k = *s.shape.last().expect("hrq_w_t8 shape non-empty");
            weight_meta.insert(format!("{base}.zipf_t8"), (Tier::T8, stored_k));
        } else if let Some(base) = s.name.strip_suffix(".hrq_w_t4") {
            let stored_k = *s.shape.last().expect("hrq_w_t4 shape non-empty");
            weight_meta.insert(format!("{base}.zipf_t4"), (Tier::T4, stored_k * 2));
        }
    }
    let borrowed: HashMap<&str, (Tier, u64)> =
        weight_meta.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let data: Vec<(&TensorSpec, Vec<u8>)> = specs
        .iter()
        .map(|s| (s, hrnax_tensor_bytes(seed, s, &borrowed, wide_layers)))
        .collect();
    let mut names = Vec::new();
    for (i, early) in [true, false].into_iter().enumerate() {
        let file = format!("model-0000{}-of-00002.safetensors", i + 1);
        let part: Vec<&(&TensorSpec, Vec<u8>)> = data
            .iter()
            .filter(|(s, _)| {
                let first = s.name.starts_with("model.llm.embed")
                    || s.name.starts_with("model.llm.unembed")
                    || s.name.contains(".layers.0.")
                    || s.name.contains(".layers.1.");
                first == early
            })
            .collect();
        let refs: Vec<(&str, &str, &[u64], &[u8])> = part
            .iter()
            .map(|(s, b)| {
                (
                    s.name.as_str(),
                    s.dtype.name(),
                    s.shape.as_slice(),
                    b.as_slice(),
                )
            })
            .collect();
        write_shard(&dir.join(&file), &refs, &[]);
        names.extend(part.iter().map(|(s, _)| (s.name.clone(), file.clone())));
    }
    let ix: Vec<(&str, &str)> = names
        .iter()
        .map(|(n, f)| (n.as_str(), f.as_str()))
        .collect();
    write_index(&dir.join("model.safetensors.index.json"), &ix);
    std::fs::write(dir.join("config.json"), cfg_json)?;
    std::fs::write(dir.join("tokenizer.json"), TOY_TOKENIZER)?;
    std::fs::write(dir.join("generation_config.json"), TOY_GENERATION_CONFIG)?;
    std::fs::write(dir.join("chat_template.jinja"), TEMPLATE)?;
    std::fs::write(
        dir.join(TOY_MARKER),
        "A toy hrnax Inkling 2 pack of random weights (hivengine make-toy-pack).\n",
    )?;
    Ok(())
}
