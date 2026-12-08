//! Header-only admission & memory billing for Fish Audio Drama 3 packs.
//!
//! Admits BOTH:
//! - Clean-room Ferro EXL3 packs (`drama3-exl3-k192-2.5bpw`: `E=192` or `256` routed experts in
//!   EXL3 trellis format with uniform or mixed `K in {2, 3, 4}`, 8-bit g64 dense/tower/head).
//! - Standard MLX mixed-quant packs (`mlx-community/fish-audio-drama-3-3bit` / `4bit` / `8bit`:
//!   `switch_mlp` routed experts in MLX affine 3/4/6/8-bit, 8-bit g64 dense/tower/head).
//!
//! Enforces the critical quality guard: dense backbone projections, routers, shared experts,
//! `semantic_head`, and 13-block audio tower linears are NEVER admitted below 8-bit.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use ops::q_affine::{QAffineBits, QAffineGroup};
use safetensors_mmap::{Dtype, Shard, TensorEntry};
use serde::Deserialize;

use crate::bill::{Drama3Bill, round_page};
use crate::config::{Drama3Config, Drama3ExpertFormat, NUM_RESIDUAL_CODEBOOKS, QAffineSpec};
use crate::error::{Drama3Error, Result};

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

/// Header-only tensor metadata collected across all model shards.
#[derive(Clone, Debug)]
pub struct TensorLoc {
    pub shard_idx: usize,
    pub tensor_idx: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub nbytes: u64,
}

/// Validated Drama 3 pack descriptor produced without loading weights into GPU memory.
#[derive(Clone, Debug)]
pub struct Drama3Admission {
    pub root_dir: PathBuf,
    pub config: Drama3Config,
    pub expert_format: Drama3ExpertFormat,
    pub model_shards: Vec<PathBuf>,
    pub tensor_map: BTreeMap<String, TensorLoc>,
    pub codec_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub exl3_avg_k_bpw: Option<f32>,
    pub bill: Drama3Bill,
}

impl Drama3Admission {
    /// Returns true if this pack fits the compact 24–32 GB tier (`<= 12.5 GB` live GPU).
    pub fn is_compact_tier(&self) -> bool {
        self.bill.live_gpu_bytes() <= 12_500_000_000
    }

    /// Short human-readable pack tag for `/health` and logs.
    pub fn pack_kind_str(&self) -> &'static str {
        match self.expert_format {
            Drama3ExpertFormat::Exl3 => "exl3",
            Drama3ExpertFormat::MlxQAffine(spec) => match spec.bits {
                QAffineBits::B3 => "mlx-3bit",
                QAffineBits::B4 => "mlx-4bit",
                QAffineBits::B6 => "mlx-6bit",
                QAffineBits::B8 => "mlx-8bit",
            },
        }
    }
}

fn entry_nbytes(entry: &TensorEntry) -> u64 {
    entry.len()
}

fn require_tensor<'a>(map: &'a BTreeMap<String, TensorLoc>, name: &str) -> Result<&'a TensorLoc> {
    map.get(name)
        .ok_or_else(|| Drama3Error::Admit(format!("missing required tensor `{name}`")))
}

fn check_shape(name: &str, loc: &TensorLoc, expected: &[usize]) -> Result<()> {
    if loc.shape != expected {
        return Err(Drama3Error::Admit(format!(
            "tensor `{name}` shape {:?} != expected {expected:?}",
            loc.shape
        )));
    }
    Ok(())
}

fn check_dtype_any(name: &str, loc: &TensorLoc, allowed: &[Dtype]) -> Result<()> {
    if !allowed.contains(&loc.dtype) {
        return Err(Drama3Error::Admit(format!(
            "tensor `{name}` dtype {:?} not in {allowed:?}",
            loc.dtype
        )));
    }
    Ok(())
}

/// Validates a dense/tower linear projection stored either as BF16/F16/F32 OR MLX >=8-bit affine.
fn check_high_prec_linear(
    map: &BTreeMap<String, TensorLoc>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
) -> Result<u64> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scales");
    let b_name = format!("{prefix}.biases");
    let w = require_tensor(map, &w_name)?;

    if let (Some(sc), Some(bi)) = (map.get(&s_name), map.get(&b_name)) {
        // Quantized affine linear: MUST be >= 8-bit!
        check_dtype_any(&w_name, w, &[Dtype::U32])?;
        check_dtype_any(&s_name, sc, &[Dtype::BF16, Dtype::F32])?;
        check_dtype_any(&b_name, bi, &[Dtype::BF16, Dtype::F32])?;
        if sc.dtype != bi.dtype || sc.shape != bi.shape {
            return Err(Drama3Error::Admit(format!(
                "`{prefix}` scales/biases mismatch: {:?}/{:?} vs {:?}/{:?}",
                sc.dtype, sc.shape, bi.dtype, bi.shape
            )));
        }
        if w.shape.len() != 2 || w.shape[0] != out_f || sc.shape.len() != 2 || sc.shape[0] != out_f
        {
            return Err(Drama3Error::Admit(format!(
                "`{prefix}` quantized shape mismatch: w={:?}, s={:?}, expected out_f={out_f}",
                w.shape, sc.shape
            )));
        }
        let n_groups = sc.shape[1];
        if n_groups == 0 || !in_f.is_multiple_of(n_groups) {
            return Err(Drama3Error::Admit(format!(
                "`{prefix}` invalid group count {n_groups} for in_f={in_f}"
            )));
        }
        let gs = (in_f / n_groups) as u32;
        if QAffineGroup::from_group_size(gs).is_none() {
            return Err(Drama3Error::Admit(format!(
                "`{prefix}` unsupported group_size {gs}"
            )));
        }
        let packed_w = w.shape[1];
        let expected_b8 = QAffineBits::B8.packed_words(in_f as u32) as usize;
        if packed_w != expected_b8 {
            return Err(Drama3Error::Admit(format!(
                "refusing `{prefix}` quantized below 8-bit: packed_words={packed_w}, expected 8-bit {expected_b8} (dense/tower must stay >= 8-bit)"
            )));
        }
        Ok(round_page(w.nbytes) + round_page(sc.nbytes) + round_page(bi.nbytes))
    } else {
        check_dtype_any(&w_name, w, &[Dtype::BF16, Dtype::F16, Dtype::F32])?;
        check_shape(&w_name, w, &[out_f, in_f])?;
        // Uploaded as BF16 on GPU.
        Ok(round_page((out_f as u64) * (in_f as u64) * 2))
    }
}

fn discover_model_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let text = fs::read_to_string(&idx_path)?;
        let idx: SafetensorsIndex = serde_json::from_str(&text)?;
        let mut names: Vec<String> = idx.weight_map.values().cloned().collect();
        names.sort();
        names.dedup();
        if names.is_empty() {
            return Err(Drama3Error::Admit(
                "model.safetensors.index.json has empty weight_map".into(),
            ));
        }
        let mut paths = Vec::with_capacity(names.len());
        for name in names {
            let p = dir.join(&name);
            if !p.is_file() {
                return Err(Drama3Error::Admit(format!(
                    "shard `{name}` referenced in index.json does not exist"
                )));
            }
            paths.push(p);
        }
        return Ok(paths);
    }

    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }

    let mut shards = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with("model-") && name_str.ends_with(".safetensors") {
            shards.push(entry.path());
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(Drama3Error::Admit(format!(
            "no model-*.safetensors or model.safetensors found in {}",
            dir.display()
        )));
    }
    Ok(shards)
}

/// Fast non-failing check for auto-detecting whether `dir` is a Fish Audio Drama 3 pack.
pub fn is_drama3_pack(dir: &Path) -> bool {
    let cfg_path = dir.join("config.json");
    let Ok(text) = fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    val.get("model_type").and_then(serde_json::Value::as_str) == Some("fish_drama3")
}

/// Admits a Fish Audio Drama 3 pack directory by validating headers only (zero GPU allocation).
pub fn admit_drama3_dir(dir: &Path) -> Result<Drama3Admission> {
    let root_dir = dir.to_path_buf();
    let cfg_path = root_dir.join("config.json");
    if !cfg_path.is_file() {
        return Err(Drama3Error::Admit(format!(
            "missing config.json in {}",
            root_dir.display()
        )));
    }
    let config = Drama3Config::from_file(&cfg_path)?;

    let tokenizer_path = root_dir.join("tokenizer.json");
    if !tokenizer_path.is_file() {
        return Err(Drama3Error::Admit(format!(
            "missing tokenizer.json in {}",
            root_dir.display()
        )));
    }

    let codec_path = root_dir.join("codec.safetensors");
    if !codec_path.is_file() {
        return Err(Drama3Error::Admit(format!(
            "missing codec.safetensors in {}",
            root_dir.display()
        )));
    }

    let model_shards = discover_model_shards(&root_dir)?;
    let mut tensor_map = BTreeMap::new();
    for (shard_idx, shard_path) in model_shards.iter().enumerate() {
        let shard = Shard::open(shard_path)?;
        for (tensor_idx, entry) in shard.tensors().iter().enumerate() {
            let dtype = entry.dtype.ok_or_else(|| {
                Drama3Error::Admit(format!(
                    "tensor `{}` has unknown safetensors dtype `{}`",
                    entry.name, entry.dtype_raw
                ))
            })?;
            let shape: Vec<usize> = entry.shape.iter().map(|&d| d as usize).collect();
            tensor_map.insert(
                entry.name.clone(),
                TensorLoc {
                    shard_idx,
                    tensor_idx,
                    dtype,
                    shape,
                    nbytes: entry_nbytes(entry),
                },
            );
        }
    }

    let tc = &config.text_config;
    let ac = &config.audio_decoder_config;
    let d = tc.hidden_size;
    let n_layers = tc.num_hidden_layers;
    let n_experts = tc.num_experts;
    let moe_inter = tc.moe_intermediate_size;
    let sh_inter = tc.shared_expert_intermediate_size;

    // 1. Backbone embeddings, final norm, and semantic_head.
    let emb = require_tensor(&tensor_map, "backbone.model.embed_tokens.weight")?;
    check_dtype_any(
        "backbone.model.embed_tokens.weight",
        emb,
        &[Dtype::BF16, Dtype::F16, Dtype::F32],
    )?;
    if emb.shape.len() != 2
        || emb.shape[1] != d
        || emb.shape[0] <= config.semantic_end_token_id as usize
    {
        return Err(Drama3Error::Admit(format!(
            "invalid embed_tokens shape {:?} for hidden_size={d}, sem_end={}",
            emb.shape, config.semantic_end_token_id
        )));
    }
    let host_mmap_embed_bytes = emb.nbytes;

    let norm = require_tensor(&tensor_map, "backbone.model.norm.weight")?;
    check_shape("backbone.model.norm.weight", norm, &[d])?;
    check_dtype_any(
        "backbone.model.norm.weight",
        norm,
        &[Dtype::F32, Dtype::BF16, Dtype::F16],
    )?;

    let mut backbone_dense_bytes = round_page(norm.nbytes)
        + round_page((config.semantic_head_rows() as u64) * (d as u64) * 2) // GPU semantic embed slice
        + check_high_prec_linear(&tensor_map, "semantic_head", config.semantic_head_rows(), d)?;

    // Detect routed expert format from layer 0.
    let l0_exl3_probe = "backbone.model.layers.0.mlp.experts.0.gate_proj.trellis";
    let l0_mlx_probe = "backbone.model.layers.0.mlp.switch_mlp.gate_proj.weight";
    let expert_format = if tensor_map.contains_key(l0_exl3_probe) {
        Drama3ExpertFormat::Exl3
    } else if let Some(w_loc) = tensor_map.get(l0_mlx_probe) {
        let sc_loc = require_tensor(
            &tensor_map,
            "backbone.model.layers.0.mlp.switch_mlp.gate_proj.scales",
        )?;
        if w_loc.shape.len() != 3 || sc_loc.shape.len() != 3 {
            return Err(Drama3Error::Admit(format!(
                "invalid switch_mlp rank: w={:?}, s={:?}",
                w_loc.shape, sc_loc.shape
            )));
        }
        let n_groups = sc_loc.shape[2];
        if n_groups == 0 || !d.is_multiple_of(n_groups) {
            return Err(Drama3Error::Admit(format!(
                "invalid switch_mlp group count {n_groups} for d={d}"
            )));
        }
        let gs = QAffineGroup::from_group_size((d / n_groups) as u32).ok_or_else(|| {
            Drama3Error::Admit(format!(
                "unsupported switch_mlp group_size {}",
                d / n_groups
            ))
        })?;
        let pw = w_loc.shape[2] as u32;
        let bits = QAffineBits::ALL
            .into_iter()
            .find(|b| b.packed_words(d as u32) == pw)
            .ok_or_else(|| {
                Drama3Error::Admit(format!(
                    "unsupported switch_mlp packed_words={pw} for in_features={d}"
                ))
            })?;
        Drama3ExpertFormat::MlxQAffine(QAffineSpec {
            bits,
            group_size: gs,
        })
    } else {
        return Err(Drama3Error::Admit(
            "could not detect Drama 3 routed expert tensors (expected EXL3 `mlp.experts.*` or MLX `mlp.switch_mlp.*`)"
                .into(),
        ));
    };

    // 2. Validate all 40 backbone layers.
    let mut routed_experts_bytes = 0u64;
    let mut exl3_total_k: u64 = 0;
    let mut exl3_total_mats: u64 = 0;

    let conv_dim = tc.linear_num_key_heads * tc.linear_key_head_dim * 2
        + tc.linear_num_value_heads * tc.linear_value_head_dim;
    let v_dim_total = tc.linear_num_value_heads * tc.linear_value_head_dim;
    let q_dim = tc.num_attention_heads * tc.head_dim;
    let kv_dim = tc.num_key_value_heads * tc.head_dim;

    for li in 0..n_layers {
        let lp = format!("backbone.model.layers.{li}");
        for nm in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            let k = format!("{lp}.{nm}");
            let loc = require_tensor(&tensor_map, &k)?;
            check_shape(&k, loc, &[d])?;
            backbone_dense_bytes += round_page((d as u64) * 4);
        }

        if config.is_linear_layer(li) {
            backbone_dense_bytes += check_high_prec_linear(
                &tensor_map,
                &format!("{lp}.linear_attn.in_proj_qkv"),
                conv_dim,
                d,
            )?;
            backbone_dense_bytes += check_high_prec_linear(
                &tensor_map,
                &format!("{lp}.linear_attn.in_proj_z"),
                v_dim_total,
                d,
            )?;
            backbone_dense_bytes += check_high_prec_linear(
                &tensor_map,
                &format!("{lp}.linear_attn.out_proj"),
                d,
                v_dim_total,
            )?;
            for sm in ["in_proj_a.weight", "in_proj_b.weight"] {
                let k = format!("{lp}.linear_attn.{sm}");
                let loc = require_tensor(&tensor_map, &k)?;
                check_shape(&k, loc, &[tc.linear_num_value_heads, d])?;
                backbone_dense_bytes += round_page((tc.linear_num_value_heads * d * 2) as u64);
            }
            for v1 in ["A_log", "dt_bias"] {
                let k = format!("{lp}.linear_attn.{v1}");
                let loc = require_tensor(&tensor_map, &k)?;
                check_shape(&k, loc, &[tc.linear_num_value_heads])?;
                backbone_dense_bytes += round_page((tc.linear_num_value_heads * 4) as u64);
            }
            let ln_k = format!("{lp}.linear_attn.norm.weight");
            let ln_loc = require_tensor(&tensor_map, &ln_k)?;
            check_shape(&ln_k, ln_loc, &[tc.linear_value_head_dim])?;
            backbone_dense_bytes += round_page((tc.linear_value_head_dim * 4) as u64);

            let conv_k = format!("{lp}.linear_attn.conv1d.weight");
            let conv_loc = require_tensor(&tensor_map, &conv_k)?;
            if conv_loc.shape != [conv_dim, tc.linear_conv_kernel_dim, 1]
                && conv_loc.shape != [conv_dim, 1, tc.linear_conv_kernel_dim]
            {
                return Err(Drama3Error::Admit(format!(
                    "`{conv_k}` unexpected shape {:?}",
                    conv_loc.shape
                )));
            }
            backbone_dense_bytes += round_page((conv_dim * tc.linear_conv_kernel_dim * 4) as u64);
        } else {
            // Full gated GQA layer: q_proj outputs [2 * q_dim, d] (per-head interleaved [Q, gate]).
            backbone_dense_bytes += check_high_prec_linear(
                &tensor_map,
                &format!("{lp}.self_attn.q_proj"),
                2 * q_dim,
                d,
            )?;
            backbone_dense_bytes +=
                check_high_prec_linear(&tensor_map, &format!("{lp}.self_attn.k_proj"), kv_dim, d)?;
            backbone_dense_bytes +=
                check_high_prec_linear(&tensor_map, &format!("{lp}.self_attn.v_proj"), kv_dim, d)?;
            backbone_dense_bytes +=
                check_high_prec_linear(&tensor_map, &format!("{lp}.self_attn.o_proj"), d, q_dim)?;
            for qkn in ["q_norm.weight", "k_norm.weight"] {
                let k = format!("{lp}.self_attn.{qkn}");
                let loc = require_tensor(&tensor_map, &k)?;
                check_shape(&k, loc, &[tc.head_dim])?;
                backbone_dense_bytes += round_page((tc.head_dim * 4) as u64);
            }
        }

        // Router & shared expert (MUST stay >= 8-bit / BF16).
        let gate_k = format!("{lp}.mlp.gate.weight");
        let gate_loc = require_tensor(&tensor_map, &gate_k)?;
        check_shape(&gate_k, gate_loc, &[n_experts, d])?;
        check_dtype_any(&gate_k, gate_loc, &[Dtype::BF16, Dtype::F16, Dtype::F32])?;
        backbone_dense_bytes += round_page((n_experts * d * 2) as u64);

        let shg_k = format!("{lp}.mlp.shared_expert_gate.weight");
        let shg_loc = require_tensor(&tensor_map, &shg_k)?;
        check_shape(&shg_k, shg_loc, &[1, d])?;
        backbone_dense_bytes += round_page((d * 4) as u64);

        backbone_dense_bytes += check_high_prec_linear(
            &tensor_map,
            &format!("{lp}.mlp.shared_expert.gate_proj"),
            sh_inter,
            d,
        )?;
        backbone_dense_bytes += check_high_prec_linear(
            &tensor_map,
            &format!("{lp}.mlp.shared_expert.up_proj"),
            sh_inter,
            d,
        )?;
        backbone_dense_bytes += check_high_prec_linear(
            &tensor_map,
            &format!("{lp}.mlp.shared_expert.down_proj"),
            d,
            sh_inter,
        )?;

        // Routed experts.
        match expert_format {
            Drama3ExpertFormat::Exl3 => {
                for (proj, in_f, out_f) in [
                    ("gate", d, moe_inter),
                    ("up", d, moe_inter),
                    ("down", moe_inter, d),
                ] {
                    let mut trellis_bytes = 0u64;
                    let mut suh_bytes = 0u64;
                    let mut svh_bytes = 0u64;
                    for e in 0..n_experts {
                        let base = format!("{lp}.mlp.experts.{e}.{proj}_proj");
                        let tr = require_tensor(&tensor_map, &format!("{base}.trellis"))?;
                        let su = require_tensor(&tensor_map, &format!("{base}.suh"))?;
                        let sv = require_tensor(&tensor_map, &format!("{base}.svh"))?;
                        check_dtype_any(&format!("{base}.trellis"), tr, &[Dtype::I16, Dtype::U16])?;
                        check_dtype_any(&format!("{base}.suh"), su, &[Dtype::F16])?;
                        check_dtype_any(&format!("{base}.svh"), sv, &[Dtype::F16])?;
                        check_shape(&format!("{base}.suh"), su, &[in_f])?;
                        check_shape(&format!("{base}.svh"), sv, &[out_f])?;
                        if tr.shape.len() != 3
                            || tr.shape[0] != in_f / 16
                            || tr.shape[1] != out_f / 16
                            || tr.shape[2] == 0
                            || !tr.shape[2].is_multiple_of(16)
                        {
                            return Err(Drama3Error::Admit(format!(
                                "`{base}.trellis` invalid shape {:?} for {in_f}x{out_f}",
                                tr.shape
                            )));
                        }
                        let k_bpw = tr.shape[2] / 16;
                        if !(2..=8).contains(&k_bpw) {
                            return Err(Drama3Error::Admit(format!(
                                "`{base}.trellis` unsupported K={k_bpw}"
                            )));
                        }
                        if !tensor_map.contains_key(&format!("{base}.mcg"))
                            && !tensor_map.contains_key(&format!("{base}.mul1"))
                        {
                            return Err(Drama3Error::Admit(format!(
                                "`{base}` missing `.mcg` or `.mul1` codebook marker"
                            )));
                        }
                        trellis_bytes += tr.nbytes;
                        suh_bytes += su.nbytes;
                        svh_bytes += sv.nbytes;
                        exl3_total_k += k_bpw as u64;
                        exl3_total_mats += 1;
                    }
                    routed_experts_bytes += round_page(trellis_bytes)
                        + round_page(suh_bytes)
                        + round_page(svh_bytes)
                        + round_page((n_experts * 8 * 4) as u64);
                }
            }
            Drama3ExpertFormat::MlxQAffine(spec) => {
                for (proj, out_f, in_f) in [
                    ("gate", moe_inter, d),
                    ("up", moe_inter, d),
                    ("down", d, moe_inter),
                ] {
                    let base = format!("{lp}.mlp.switch_mlp.{proj}_proj");
                    let w = require_tensor(&tensor_map, &format!("{base}.weight"))?;
                    let sc = require_tensor(&tensor_map, &format!("{base}.scales"))?;
                    let bi = require_tensor(&tensor_map, &format!("{base}.biases"))?;
                    let pw = spec.bits.packed_words(in_f as u32) as usize;
                    let ng = in_f / spec.group_size.group_size() as usize;
                    check_dtype_any(&format!("{base}.weight"), w, &[Dtype::U32])?;
                    check_shape(&format!("{base}.weight"), w, &[n_experts, out_f, pw])?;
                    check_dtype_any(&format!("{base}.scales"), sc, &[Dtype::BF16, Dtype::F32])?;
                    check_shape(&format!("{base}.scales"), sc, &[n_experts, out_f, ng])?;
                    check_dtype_any(&format!("{base}.biases"), bi, &[sc.dtype])?;
                    check_shape(&format!("{base}.biases"), bi, &[n_experts, out_f, ng])?;
                    routed_experts_bytes +=
                        round_page(w.nbytes) + round_page(sc.nbytes) + round_page(bi.nbytes);
                }
            }
        }
    }

    // 3. Validate 13-block Audio MTP Tower (all linears MUST be >= 8-bit).
    let mut tower_bytes = 0u64;
    let cb_emb = require_tensor(&tensor_map, "tower.codebook_embeddings.weight")?;
    check_shape(
        "tower.codebook_embeddings.weight",
        cb_emb,
        &[ac.num_codebooks * ac.vocab_size, ac.dim],
    )?;
    tower_bytes += round_page(cb_emb.nbytes);

    let tw_qkv_out = 2 * ac.n_head * ac.head_dim + 2 * ac.n_local_heads * ac.head_dim;
    let tw_q_dim = ac.n_head * ac.head_dim;
    let tw_inter = ac.intermediate_size;

    for (kind, count, emb_sub) in [
        ("shared_layers", ac.num_shared_layers, "semantic_embedding"),
        (
            "residual_layers",
            NUM_RESIDUAL_CODEBOOKS,
            "codebook_embedding",
        ),
    ] {
        for idx in 0..count {
            let p = format!("tower.{kind}.{idx}");
            let e_loc = require_tensor(&tensor_map, &format!("{p}.{emb_sub}.weight"))?;
            check_shape(
                &format!("{p}.{emb_sub}.weight"),
                e_loc,
                &[ac.vocab_size, ac.dim],
            )?;
            tower_bytes += round_page(e_loc.nbytes);

            for nm in [
                "enorm.weight",
                "hnorm.weight",
                "final_layernorm.weight",
                "transformer_layer.attention_norm.weight",
                "transformer_layer.ffn_norm.weight",
            ] {
                let k = format!("{p}.{nm}");
                let loc = require_tensor(&tensor_map, &k)?;
                check_shape(&k, loc, &[ac.dim])?;
                tower_bytes += round_page((ac.dim * 4) as u64);
            }
            for qkn in [
                "transformer_layer.attention.q_norm.weight",
                "transformer_layer.attention.k_norm.weight",
            ] {
                let k = format!("{p}.{qkn}");
                let loc = require_tensor(&tensor_map, &k)?;
                check_shape(&k, loc, &[ac.head_dim])?;
                tower_bytes += round_page((ac.head_dim * 4) as u64);
            }
            tower_bytes +=
                check_high_prec_linear(&tensor_map, &format!("{p}.eh_proj"), ac.dim, 2 * ac.dim)?;
            tower_bytes += check_high_prec_linear(
                &tensor_map,
                &format!("{p}.transformer_layer.attention.wqkv"),
                tw_qkv_out,
                ac.dim,
            )?;
            tower_bytes += check_high_prec_linear(
                &tensor_map,
                &format!("{p}.transformer_layer.attention.wo"),
                ac.dim,
                tw_q_dim,
            )?;
            tower_bytes += check_high_prec_linear(
                &tensor_map,
                &format!("{p}.transformer_layer.feed_forward.w1"),
                tw_inter,
                ac.dim,
            )?;
            tower_bytes += check_high_prec_linear(
                &tensor_map,
                &format!("{p}.transformer_layer.feed_forward.w2"),
                ac.dim,
                tw_inter,
            )?;
            tower_bytes += check_high_prec_linear(
                &tensor_map,
                &format!("{p}.transformer_layer.feed_forward.w3"),
                tw_inter,
                ac.dim,
            )?;
        }
    }

    for ri in 0..NUM_RESIDUAL_CODEBOOKS {
        tower_bytes += check_high_prec_linear(
            &tensor_map,
            &format!("tower.codebook_heads.{ri}"),
            ac.vocab_size,
            ac.dim,
        )?;
    }

    // 4. Validate Fish S1 DAC codec.safetensors headers (split decoder resident vs encoder lazy).
    let codec_shard = Shard::open(&codec_path)?;
    let mut codec_names = BTreeMap::new();
    let mut dac_decoder_bytes = 0u64;
    let mut lazy_dac_encoder_bytes = 0u64;
    for entry in codec_shard.tensors() {
        let nb = entry_nbytes(entry);
        codec_names.insert(entry.name.as_str(), entry);
        if entry.name.starts_with("encoder.")
            || entry.name.starts_with("quantizer.downsample.")
            || entry.name.starts_with("quantizer.pre_module.")
            || entry.name.contains(".in_proj.")
        {
            lazy_dac_encoder_bytes += round_page(nb);
        } else {
            dac_decoder_bytes += round_page(nb);
        }
    }
    for req in [
        "decoder.model.0.conv.bias",
        "decoder.model.6.conv.bias",
        "encoder.block.0.conv.bias",
        "quantizer.semantic_quantizer.quantizers.0.codebook.weight",
        "quantizer.quantizer.quantizers.8.codebook.weight",
        "quantizer.post_module.norm.weight",
        "quantizer.pre_module.norm.weight",
        "quantizer.upsample.1.1.pwconv2.weight",
        "quantizer.downsample.1.1.pwconv2.weight",
    ] {
        if !codec_names.contains_key(req) {
            return Err(Drama3Error::Admit(format!(
                "codec.safetensors missing required Fish DAC tensor `{req}`"
            )));
        }
    }

    // Persistent runtime state estimate (~350 MB: 30 DeltaNet SSM/conv + 10 full KV + 13 tower KV + scratch).
    let runtime_state_bytes = 350 * 1024 * 1024;
    let bill = Drama3Bill {
        backbone_dense_bytes,
        routed_experts_bytes,
        tower_bytes,
        dac_decoder_bytes,
        runtime_state_bytes,
        host_mmap_embed_bytes,
        lazy_dac_encoder_bytes,
    };

    let exl3_avg_k_bpw = if exl3_total_mats > 0 {
        Some(exl3_total_k as f32 / exl3_total_mats as f32)
    } else {
        None
    };

    Ok(Drama3Admission {
        root_dir,
        config,
        expert_format,
        model_shards,
        tensor_map,
        codec_path,
        tokenizer_path,
        exl3_avg_k_bpw,
        bill,
    })
}
