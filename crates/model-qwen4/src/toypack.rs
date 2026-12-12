//! Deterministic seeded generator for synthetic valid Qwen4 packs across all 3 naming dialects
//! (HF BF16, `mlx-lm`, and `mlx-vlm` mixed-bit) plus standalone lossless Q8/BF16 external PLE files.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use exl3_ref::{MCG_MULT, MUL1_MULT};
use half::{bf16, f16};
use hrnax_ref::{
    AttnTier, HeadTier, QuantizationConfig as HrnaxQuantConfig, V6Layout, encode_f16_le,
};
use tempfile::TempDir;

use crate::config::{LayerType, Qwen4Config, TextConfig, VisionConfig};
use crate::error::{Qwen4Error, Result};
use crate::ple_hash::{PleHashParams, SplitMix64};
use crate::weights::pack_mlx_affine_f32;
use crate::weights_hrnax::{
    pack_embed_int8_block128_f32, pack_hrnax_t4_f32, pack_hrnax_t6_f32, pack_hrnax_t8_f32,
};

/// Dialect and quantization layout for a generated synthetic toy pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToyPackKind {
    /// Dialect 1: Official HF BF16 (`model.language_model.*`, fused `experts.gate_up_proj`,
    /// `shard_{0..S-1}.weight` BF16 PLE, sharded with `model.safetensors.index.json`).
    HfBf16,
    /// Dialect 2: `mlx-lm` text-only (`model.*`, split `switch_mlp`, `ngram_embedding.{0..H-1}.*`).
    MlxLm {
        bits: u32,
        group_size: u32,
        ple_bits: u32,
    },
    /// Dialect 3: `mlx-vlm` mixed-bit (`language_model.model.*`, `language_model.lm_head.*`,
    /// split `switch_mlp`, `shards.{0..S-1}.*`, mixed 4/6/8-bit + BF16 dense routers).
    MlxVlmMixed {
        default_bits: u32,
        group_size: u32,
        ple_bits: u32,
    },
    /// Native EXL3 (`e4m3=false`) or EXLR8 (`e4m3=true`) Qwen4 pack with `K=8` `mul1` dense trunk +
    /// `lm_head`, mixed `K in 3..=6` `mul1`/`mcg` per-expert MoE, `F16` `in_proj_{a,b}`, and
    /// unindexed `ngram_embedding.safetensors` + `mtp_hyper_connection_mixer_patch.safetensors`.
    Exl3Mixed { e4m3: bool },
}

/// Generated synthetic toy pack living in a temporary directory.
pub struct ToyPack {
    pub dir: TempDir,
    pub config: Qwen4Config,
    pub kind: ToyPackKind,
}

impl ToyPack {
    pub fn path(&self) -> &Path {
        self.dir.path()
    }
}

struct OwnedTensor {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_slice_bytes(vals: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn write_safetensors(path: &Path, tensors: &[OwnedTensor]) -> Result<()> {
    let mut parts = Vec::with_capacity(tensors.len());
    let mut cursor = 0u64;
    for t in tensors {
        let begin = cursor;
        let end = cursor + t.bytes.len() as u64;
        cursor = end;
        let name_json = serde_json::to_string(&t.name).expect("json string");
        let dtype_json = serde_json::to_string(&t.dtype).expect("json dtype");
        let shape_str: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        parts.push(format!(
            "{name_json}:{{\"dtype\":{dtype_json},\"shape\":[{}],\"data_offsets\":[{begin},{end}]}}",
            shape_str.join(",")
        ));
    }
    let mut header = format!("{{{}}}", parts.join(",")).into_bytes();
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut f = std::fs::File::create(path).map_err(|e| Qwen4Error::io(path, e))?;
    f.write_all(&(header.len() as u64).to_le_bytes())
        .map_err(|e| Qwen4Error::io(path, e))?;
    f.write_all(&header).map_err(|e| Qwen4Error::io(path, e))?;
    for t in tensors {
        f.write_all(&t.bytes).map_err(|e| Qwen4Error::io(path, e))?;
    }
    Ok(())
}

fn rand_f32_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        // Uniform in [-1, 1] scaled by `scale`.
        let u = (rng.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn rand_small_norm(rng: &mut SplitMix64, len: usize) -> Vec<f32> {
    // Centered around 0.0 (used with 1.0 + weight).
    rand_f32_vec(rng, len, 0.08)
}

fn rand_gated_norm(rng: &mut SplitMix64, len: usize) -> Vec<f32> {
    // Centered around 1.0 (Qwen4MoeTextRMSNormGated has NO +1.0).
    let mut v = rand_f32_vec(rng, len, 0.08);
    for x in &mut v {
        *x += 1.0;
    }
    v
}

fn ple_table_rows_f32(cfg: &Qwen4Config, seed: u64) -> Result<(PleHashParams, Vec<f32>, usize)> {
    let tc = &cfg.text_config;
    let hash = PleHashParams::compute(
        tc.vocab_size,
        tc.ngram_size,
        tc.heads_per_ngram,
        tc.ngram_vocab_size_base,
        0,
        tc.ple_seed,
        cfg.ple_eos_token_id,
    )?;
    let total_rows = hash.padded_rows(tc.split_ngram_parts) as usize;
    let head_dim = tc.ple_head_dim() as usize;
    let mut rng = SplitMix64::new(seed ^ 0x504C_4554_4142_4C45);
    let data = rand_f32_vec(&mut rng, total_rows * head_dim, 0.25);
    Ok((hash, data, total_rows))
}

/// Writes a standalone lossless Q8 PLE table (`I8 weight [rows, head_dim]` + `F16 scales [rows]`)
/// to `path`, matching the exact deterministic PLE weights of `seed`.
pub fn write_external_ple_q8(path: &Path, cfg: &Qwen4Config, seed: u64) -> Result<()> {
    let tc = &cfg.text_config;
    let head_dim = tc.ple_head_dim() as usize;
    let (_hash, data, total_rows) = ple_table_rows_f32(cfg, seed)?;

    let mut q_bytes = Vec::with_capacity(total_rows * head_dim);
    let mut scales = Vec::with_capacity(total_rows);
    for r in 0..total_rows {
        let row = &data[r * head_dim..(r + 1) * head_dim];
        let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let sc = if max_abs == 0.0 {
            1.0 / 127.0
        } else {
            max_abs / 127.0
        };
        let sc_f16 = f16::from_f32(sc);
        let sc_eff = sc_f16.to_f32();
        scales.push(sc_eff);
        for &v in row {
            let q = (v / sc_eff).round().clamp(-127.0, 127.0) as i8;
            q_bytes.push(q as u8);
        }
    }

    let tensors = vec![
        OwnedTensor {
            name: "weight".to_string(),
            dtype: "I8".to_string(),
            shape: vec![total_rows as u64, head_dim as u64],
            bytes: q_bytes,
        },
        OwnedTensor {
            name: "scales".to_string(),
            dtype: "F16".to_string(),
            shape: vec![total_rows as u64],
            bytes: f16_bytes(&scales),
        },
    ];
    write_safetensors(path, &tensors)
}

/// Writes a standalone lossless BF16 PLE table (`BF16 weight [rows, head_dim]`) to `path`.
pub fn write_external_ple_bf16(path: &Path, cfg: &Qwen4Config, seed: u64) -> Result<()> {
    let tc = &cfg.text_config;
    let head_dim = tc.ple_head_dim() as usize;
    let (_hash, data, total_rows) = ple_table_rows_f32(cfg, seed)?;
    let tensors = vec![OwnedTensor {
        name: "weight".to_string(),
        dtype: "BF16".to_string(),
        shape: vec![total_rows as u64, head_dim as u64],
        bytes: bf16_bytes(&data),
    }];
    write_safetensors(path, &tensors)
}

/// Generates a deterministic synthetic valid Qwen4 toy pack in a fresh `TempDir`.
pub fn generate_toy_pack(cfg: &Qwen4Config, kind: ToyPackKind, seed: u64) -> Result<ToyPack> {
    cfg.validate()?;
    let dir = TempDir::new().map_err(|e| Qwen4Error::io(Path::new("tempdir"), e))?;
    write_toy_pack_into(dir.path(), cfg, kind, seed)?;
    let parsed_cfg = Qwen4Config::from_dir(dir.path())?;
    Ok(ToyPack {
        dir,
        config: parsed_cfg,
        kind,
    })
}

/// Writes a deterministic synthetic valid Qwen4 pack into `dir`.
pub fn write_toy_pack_into(
    dir: &Path,
    cfg: &Qwen4Config,
    kind: ToyPackKind,
    seed: u64,
) -> Result<()> {
    if let ToyPackKind::Exl3Mixed { e4m3 } = kind {
        return write_exl3_toy_pack_into(dir, cfg, e4m3, seed);
    }
    let tc = &cfg.text_config;
    let mut rng = SplitMix64::new(seed);
    let mut tensors: Vec<OwnedTensor> = Vec::new();

    let (text_prefix, lm_head_name, split_experts, mlx_conv_layout) = match kind {
        ToyPackKind::HfBf16 => ("model.language_model.", "lm_head", false, false),
        ToyPackKind::MlxLm { .. } => ("model.", "lm_head", true, true),
        ToyPackKind::MlxVlmMixed { .. } => (
            "language_model.model.",
            "language_model.lm_head",
            true,
            true,
        ),
        ToyPackKind::Exl3Mixed { .. } => unreachable!(),
    };

    let push_bf16_1d = |tensors: &mut Vec<OwnedTensor>, name: String, vals: &[f32]| {
        tensors.push(OwnedTensor {
            name,
            dtype: "BF16".to_string(),
            shape: vec![vals.len() as u64],
            bytes: bf16_bytes(vals),
        });
    };

    let push_conv =
        |tensors: &mut Vec<OwnedTensor>, name: String, channels: usize, k: usize, vals: &[f32]| {
            let shape = if mlx_conv_layout {
                vec![channels as u64, k as u64, 1]
            } else {
                vec![channels as u64, 1, k as u64]
            };
            tensors.push(OwnedTensor {
                name,
                dtype: "BF16".to_string(),
                shape,
                bytes: bf16_bytes(vals),
            });
        };

    let quant_for_2d = |canonical_mod: &str, in_features: usize| -> Option<(u32, u32)> {
        match kind {
            ToyPackKind::HfBf16 => None,
            ToyPackKind::MlxLm {
                bits, group_size, ..
            } => {
                if in_features >= group_size as usize
                    && in_features.is_multiple_of(group_size as usize)
                {
                    Some((bits, group_size))
                } else {
                    None
                }
            }
            ToyPackKind::MlxVlmMixed {
                default_bits,
                group_size,
                ..
            } => {
                // Keep small routers & gates BF16 (matching real `oQ4e-mtp` selective quant!).
                if canonical_mod.ends_with(".mlp.gate")
                    || canonical_mod.ends_with(".mlp.shared_expert_gate")
                    || canonical_mod.ends_with(".block_inject_weight")
                    || canonical_mod.ends_with(".in_proj_a")
                    || canonical_mod.ends_with(".in_proj_b")
                {
                    return None;
                }
                let bits = if canonical_mod == "embed_tokens" {
                    8
                } else if canonical_mod == "lm_head" {
                    6
                } else {
                    default_bits
                };
                if in_features >= group_size as usize
                    && in_features.is_multiple_of(group_size as usize)
                {
                    Some((bits, group_size))
                } else {
                    None
                }
            }
            ToyPackKind::Exl3Mixed { .. } => unreachable!(),
        }
    };

    let push_linear_2d = |tensors: &mut Vec<OwnedTensor>,
                          raw_prefix: String,
                          canonical_mod: &str,
                          out_f: usize,
                          in_f: usize,
                          vals: &[f32]|
     -> Result<()> {
        if let Some((bits, gs)) = quant_for_2d(canonical_mod, in_f) {
            let (w, s, b) = pack_mlx_affine_f32(vals, out_f, in_f, bits, gs)?;
            let w_cols = (in_f * bits as usize) / 32;
            let g_cols = in_f / gs as usize;
            tensors.push(OwnedTensor {
                name: format!("{raw_prefix}.weight"),
                dtype: "U32".to_string(),
                shape: vec![out_f as u64, w_cols as u64],
                bytes: u32_bytes(&w),
            });
            tensors.push(OwnedTensor {
                name: format!("{raw_prefix}.scales"),
                dtype: "BF16".to_string(),
                shape: vec![out_f as u64, g_cols as u64],
                bytes: bf16_slice_bytes(&s),
            });
            tensors.push(OwnedTensor {
                name: format!("{raw_prefix}.biases"),
                dtype: "BF16".to_string(),
                shape: vec![out_f as u64, g_cols as u64],
                bytes: bf16_slice_bytes(&b),
            });
        } else {
            tensors.push(OwnedTensor {
                name: format!("{raw_prefix}.weight"),
                dtype: "BF16".to_string(),
                shape: vec![out_f as u64, in_f as u64],
                bytes: bf16_bytes(vals),
            });
        }
        Ok(())
    };

    let push_batched_3d = |tensors: &mut Vec<OwnedTensor>,
                           raw_prefix: String,
                           use_weight_suffix: bool,
                           num_e: usize,
                           out_f: usize,
                           in_f: usize,
                           vals: &[f32],
                           quant: Option<(u32, u32)>|
     -> Result<()> {
        if let Some((bits, gs)) = quant {
            let (w, s, b) = pack_mlx_affine_f32(vals, num_e * out_f, in_f, bits, gs)?;
            let w_cols = (in_f * bits as usize) / 32;
            let g_cols = in_f / gs as usize;
            tensors.push(OwnedTensor {
                name: format!("{raw_prefix}.weight"),
                dtype: "U32".to_string(),
                shape: vec![num_e as u64, out_f as u64, w_cols as u64],
                bytes: u32_bytes(&w),
            });
            tensors.push(OwnedTensor {
                name: format!("{raw_prefix}.scales"),
                dtype: "BF16".to_string(),
                shape: vec![num_e as u64, out_f as u64, g_cols as u64],
                bytes: bf16_slice_bytes(&s),
            });
            tensors.push(OwnedTensor {
                name: format!("{raw_prefix}.biases"),
                dtype: "BF16".to_string(),
                shape: vec![num_e as u64, out_f as u64, g_cols as u64],
                bytes: bf16_slice_bytes(&b),
            });
        } else {
            let name = if use_weight_suffix {
                format!("{raw_prefix}.weight")
            } else {
                raw_prefix
            };
            tensors.push(OwnedTensor {
                name,
                dtype: "BF16".to_string(),
                shape: vec![num_e as u64, out_f as u64, in_f as u64],
                bytes: bf16_bytes(vals),
            });
        }
        Ok(())
    };

    let h = tc.hidden_size as usize;
    let hc_w = tc.hc_width() as usize;
    let lowrank = tc.hc_lowrank as usize;
    let vocab = tc.vocab_size as usize;

    // 1. Embeddings, final HC mixer, LM head (always draw from RNG in identical order across dialects!).
    let emb_vals = rand_f32_vec(&mut rng, vocab * h, 0.25);
    push_linear_2d(
        &mut tensors,
        format!("{text_prefix}embed_tokens"),
        "embed_tokens",
        vocab,
        h,
        &emb_vals,
    )?;

    let fhc_norm = rand_small_norm(&mut rng, hc_w);
    let fhc_down = rand_f32_vec(&mut rng, lowrank * hc_w, 0.12);
    let fhc_up = rand_f32_vec(&mut rng, hc_w * lowrank, 0.12);
    push_bf16_1d(
        &mut tensors,
        format!("{text_prefix}hyper_connection_mixer.hc_norm.weight"),
        &fhc_norm,
    );
    push_linear_2d(
        &mut tensors,
        format!("{text_prefix}hyper_connection_mixer.input_mix_weight_down"),
        "hyper_connection_mixer.input_mix_weight_down",
        lowrank,
        hc_w,
        &fhc_down,
    )?;
    push_linear_2d(
        &mut tensors,
        format!("{text_prefix}hyper_connection_mixer.input_mix_weight_up"),
        "hyper_connection_mixer.input_mix_weight_up",
        hc_w,
        lowrank,
        &fhc_up,
    )?;

    let lm_head_vals = rand_f32_vec(&mut rng, vocab * h, 0.20);
    push_linear_2d(
        &mut tensors,
        lm_head_name.to_string(),
        "lm_head",
        vocab,
        h,
        &lm_head_vals,
    )?;

    // 2. Layers
    for i in 0..tc.num_hidden_layers as usize {
        let lraw = format!("{text_prefix}layers.{i}");
        let lcan = format!("layers.{i}");

        // PLE
        if tc.has_ple_at(i) {
            let ple_d = tc.ple_embed_dim as usize;
            let ple_k = tc.ple_conv_kernel_size as usize;
            let key_p = rand_f32_vec(&mut rng, hc_w * ple_d, 0.12);
            let val_p = rand_f32_vec(&mut rng, h * ple_d, 0.12);
            let nk = rand_small_norm(&mut rng, hc_w);
            let nq = rand_small_norm(&mut rng, hc_w);
            let nc = rand_small_norm(&mut rng, hc_w);
            let c1d = rand_f32_vec(&mut rng, hc_w * ple_k, 0.15);

            push_linear_2d(
                &mut tensors,
                format!("{lraw}.ple.key_proj"),
                &format!("{lcan}.ple.key_proj"),
                hc_w,
                ple_d,
                &key_p,
            )?;
            push_linear_2d(
                &mut tensors,
                format!("{lraw}.ple.value_proj"),
                &format!("{lcan}.ple.value_proj"),
                h,
                ple_d,
                &val_p,
            )?;
            push_bf16_1d(&mut tensors, format!("{lraw}.ple.norm_key.weight"), &nk);
            push_bf16_1d(&mut tensors, format!("{lraw}.ple.norm_query.weight"), &nq);
            push_bf16_1d(&mut tensors, format!("{lraw}.ple.norm_conv.weight"), &nc);
            push_conv(
                &mut tensors,
                format!("{lraw}.ple.conv1d.weight"),
                hc_w,
                ple_k,
                &c1d,
            );

            let (hash, ple_data, total_rows) = ple_table_rows_f32(cfg, seed)?;
            tensors.push(OwnedTensor {
                name: format!("{lraw}.ple.layer_multipliers"),
                dtype: "I64".to_string(),
                shape: vec![hash.layer_multipliers.len() as u64],
                bytes: i64_bytes(&hash.layer_multipliers),
            });
            tensors.push(OwnedTensor {
                name: format!("{lraw}.ple.ngram_heads_vocab_sizes"),
                dtype: "I64".to_string(),
                shape: vec![hash.ngram_heads_vocab_sizes.len() as u64],
                bytes: i64_bytes(&hash.ngram_heads_vocab_sizes),
            });
            tensors.push(OwnedTensor {
                name: format!("{lraw}.ple.ngram_heads_offsets"),
                dtype: "I64".to_string(),
                shape: vec![hash.ngram_heads_offsets.len() as u64],
                bytes: i64_bytes(&hash.ngram_heads_offsets),
            });

            write_ple_table_tensors(
                &mut tensors,
                &format!("{lraw}.ple"),
                tc,
                &hash,
                &ple_data,
                total_rows,
                kind,
            )?;
        }

        // Pre-attention HC
        emit_hc(
            &mut tensors,
            &mut rng,
            &format!("{lraw}.attn_hyper_connection"),
            &format!("{lcan}.attn_hyper_connection"),
            tc,
            &push_bf16_1d,
            &push_linear_2d,
        )?;

        // Attention
        match tc.layer_types[i] {
            LayerType::LinearAttention => {
                let conv_dim = tc.linear_conv_dim() as usize;
                let v_heads = tc.linear_num_value_heads as usize;
                let v_dim = tc.linear_value_head_dim as usize;
                let v_total = v_heads * v_dim;
                let conv_k = tc.linear_conv_kernel_dim as usize;

                let w_qkv = rand_f32_vec(&mut rng, conv_dim * h, 0.12);
                let w_z = rand_f32_vec(&mut rng, v_total * h, 0.12);
                let w_a = rand_f32_vec(&mut rng, v_heads * h, 0.12);
                let w_b = rand_f32_vec(&mut rng, v_heads * h, 0.12);
                let w_conv = rand_f32_vec(&mut rng, conv_dim * conv_k, 0.15);
                let mut a_log = rand_f32_vec(&mut rng, v_heads, 0.3);
                for x in &mut a_log {
                    *x -= 1.0; // negative A_log -> gentle decay
                }
                let dt_bias = rand_f32_vec(&mut rng, v_heads, 0.2);
                let norm_w = rand_gated_norm(&mut rng, v_dim);
                let w_out = rand_f32_vec(&mut rng, h * v_total, 0.12);

                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.linear_attn.in_proj_qkv"),
                    &format!("{lcan}.linear_attn.in_proj_qkv"),
                    conv_dim,
                    h,
                    &w_qkv,
                )?;
                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.linear_attn.in_proj_z"),
                    &format!("{lcan}.linear_attn.in_proj_z"),
                    v_total,
                    h,
                    &w_z,
                )?;
                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.linear_attn.in_proj_a"),
                    &format!("{lcan}.linear_attn.in_proj_a"),
                    v_heads,
                    h,
                    &w_a,
                )?;
                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.linear_attn.in_proj_b"),
                    &format!("{lcan}.linear_attn.in_proj_b"),
                    v_heads,
                    h,
                    &w_b,
                )?;
                push_conv(
                    &mut tensors,
                    format!("{lraw}.linear_attn.conv1d.weight"),
                    conv_dim,
                    conv_k,
                    &w_conv,
                );
                push_bf16_1d(&mut tensors, format!("{lraw}.linear_attn.A_log"), &a_log);
                push_bf16_1d(
                    &mut tensors,
                    format!("{lraw}.linear_attn.dt_bias"),
                    &dt_bias,
                );
                push_bf16_1d(
                    &mut tensors,
                    format!("{lraw}.linear_attn.norm.weight"),
                    &norm_w,
                );
                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.linear_attn.out_proj"),
                    &format!("{lcan}.linear_attn.out_proj"),
                    h,
                    v_total,
                    &w_out,
                )?;
            }
            LayerType::FullAttention => {
                let q_total = (tc.num_attention_heads * tc.head_dim) as usize;
                let kv_total = (tc.num_key_value_heads * tc.head_dim) as usize;
                let hd = tc.head_dim as usize;
                let idx_out =
                    ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as usize;
                let idx_hd = tc.indexer_head_dim as usize;

                let w_q = rand_f32_vec(&mut rng, 2 * q_total * h, 0.12);
                let w_k = rand_f32_vec(&mut rng, kv_total * h, 0.12);
                let w_v = rand_f32_vec(&mut rng, kv_total * h, 0.12);
                let w_o = rand_f32_vec(&mut rng, h * q_total, 0.12);
                let qn = rand_small_norm(&mut rng, hd);
                let kn = rand_small_norm(&mut rng, hd);
                let w_iqk = rand_f32_vec(&mut rng, idx_out * h, 0.15);
                let iqn = rand_small_norm(&mut rng, idx_hd);
                let ikn = rand_small_norm(&mut rng, idx_hd);

                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.self_attn.q_proj"),
                    &format!("{lcan}.self_attn.q_proj"),
                    2 * q_total,
                    h,
                    &w_q,
                )?;
                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.self_attn.k_proj"),
                    &format!("{lcan}.self_attn.k_proj"),
                    kv_total,
                    h,
                    &w_k,
                )?;
                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.self_attn.v_proj"),
                    &format!("{lcan}.self_attn.v_proj"),
                    kv_total,
                    h,
                    &w_v,
                )?;
                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.self_attn.o_proj"),
                    &format!("{lcan}.self_attn.o_proj"),
                    h,
                    q_total,
                    &w_o,
                )?;
                push_bf16_1d(&mut tensors, format!("{lraw}.self_attn.q_norm.weight"), &qn);
                push_bf16_1d(&mut tensors, format!("{lraw}.self_attn.k_norm.weight"), &kn);
                push_linear_2d(
                    &mut tensors,
                    format!("{lraw}.self_attn.indexer.index_qk_proj"),
                    &format!("{lcan}.self_attn.indexer.index_qk_proj"),
                    idx_out,
                    h,
                    &w_iqk,
                )?;
                push_bf16_1d(
                    &mut tensors,
                    format!("{lraw}.self_attn.indexer.q_layernorm.weight"),
                    &iqn,
                );
                push_bf16_1d(
                    &mut tensors,
                    format!("{lraw}.self_attn.indexer.k_layernorm.weight"),
                    &ikn,
                );
            }
        }

        // Pre-MLP HC
        emit_hc(
            &mut tensors,
            &mut rng,
            &format!("{lraw}.mlp_hyper_connection"),
            &format!("{lcan}.mlp_hyper_connection"),
            tc,
            &push_bf16_1d,
            &push_linear_2d,
        )?;

        // Sparse MoE + shared expert
        let num_e = tc.num_experts as usize;
        let inter = tc.moe_intermediate_size as usize;
        let s_inter = tc.shared_expert_intermediate_size as usize;

        let router = rand_f32_vec(&mut rng, num_e * h, 0.2);
        let e_gate = rand_f32_vec(&mut rng, num_e * inter * h, 0.12);
        let e_up = rand_f32_vec(&mut rng, num_e * inter * h, 0.12);
        let e_down = rand_f32_vec(&mut rng, num_e * h * inter, 0.12);
        let s_gate = rand_f32_vec(&mut rng, s_inter * h, 0.12);
        let s_up = rand_f32_vec(&mut rng, s_inter * h, 0.12);
        let s_down = rand_f32_vec(&mut rng, h * s_inter, 0.12);
        let s_eg = rand_f32_vec(&mut rng, h, 0.15);

        push_linear_2d(
            &mut tensors,
            format!("{lraw}.mlp.gate"),
            &format!("{lcan}.mlp.gate"),
            num_e,
            h,
            &router,
        )?;

        let exp_quant_in_h = match kind {
            ToyPackKind::HfBf16 => None,
            ToyPackKind::MlxLm {
                bits, group_size, ..
            } => Some((bits, group_size)),
            ToyPackKind::MlxVlmMixed {
                default_bits,
                group_size,
                ..
            } => Some((default_bits, group_size)),
            ToyPackKind::Exl3Mixed { .. } => unreachable!(),
        };
        let exp_quant_in_inter = exp_quant_in_h
            .filter(|&(_, gs)| inter >= gs as usize && inter.is_multiple_of(gs as usize));

        if !split_experts {
            // Fused `[E, 2*inter, h]`
            let mut fused = Vec::with_capacity(num_e * 2 * inter * h);
            let stride = inter * h;
            for e in 0..num_e {
                fused.extend_from_slice(&e_gate[e * stride..(e + 1) * stride]);
                fused.extend_from_slice(&e_up[e * stride..(e + 1) * stride]);
            }
            push_batched_3d(
                &mut tensors,
                format!("{lraw}.mlp.experts.gate_up_proj"),
                false,
                num_e,
                2 * inter,
                h,
                &fused,
                None,
            )?;
            push_batched_3d(
                &mut tensors,
                format!("{lraw}.mlp.experts.down_proj"),
                false,
                num_e,
                h,
                inter,
                &e_down,
                None,
            )?;
        } else {
            push_batched_3d(
                &mut tensors,
                format!("{lraw}.mlp.switch_mlp.gate_proj"),
                true,
                num_e,
                inter,
                h,
                &e_gate,
                exp_quant_in_h,
            )?;
            push_batched_3d(
                &mut tensors,
                format!("{lraw}.mlp.switch_mlp.up_proj"),
                true,
                num_e,
                inter,
                h,
                &e_up,
                exp_quant_in_h,
            )?;
            push_batched_3d(
                &mut tensors,
                format!("{lraw}.mlp.switch_mlp.down_proj"),
                true,
                num_e,
                h,
                inter,
                &e_down,
                exp_quant_in_inter,
            )?;
        }

        push_linear_2d(
            &mut tensors,
            format!("{lraw}.mlp.shared_expert.gate_proj"),
            &format!("{lcan}.mlp.shared_expert.gate_proj"),
            s_inter,
            h,
            &s_gate,
        )?;
        push_linear_2d(
            &mut tensors,
            format!("{lraw}.mlp.shared_expert.up_proj"),
            &format!("{lcan}.mlp.shared_expert.up_proj"),
            s_inter,
            h,
            &s_up,
        )?;
        push_linear_2d(
            &mut tensors,
            format!("{lraw}.mlp.shared_expert.down_proj"),
            &format!("{lcan}.mlp.shared_expert.down_proj"),
            h,
            s_inter,
            &s_down,
        )?;
        push_linear_2d(
            &mut tensors,
            format!("{lraw}.mlp.shared_expert_gate"),
            &format!("{lcan}.mlp.shared_expert_gate"),
            1,
            h,
            &s_eg,
        )?;
    }

    // Optional synthetic 27L-spec Vision Tower (e.g. tiny 2-block ViT for fast multimodal tests).
    if let Some(ref vc) = cfg.vision_config
        && !cfg.language_model_only
    {
        emit_vision_tower(&mut tensors, &mut rng, vc, kind)?;
    }

    // Write safetensors (sharded + index.json for HfBf16 to exercise sharded Pack::open!).
    match kind {
        ToyPackKind::HfBf16 => {
            let mid = tensors.len() / 2;
            let s1 = "model-00001-of-00002.safetensors";
            let s2 = "model-00002-of-00002.safetensors";
            write_safetensors(&dir.join(s1), &tensors[..mid])?;
            write_safetensors(&dir.join(s2), &tensors[mid..])?;
            let mut wm = BTreeMap::new();
            for t in &tensors[..mid] {
                wm.insert(t.name.clone(), s1);
            }
            for t in &tensors[mid..] {
                wm.insert(t.name.clone(), s2);
            }
            let total_size: u64 = tensors.iter().map(|t| t.bytes.len() as u64).sum();
            let idx = serde_json::json!({
                "metadata": { "total_size": total_size },
                "weight_map": wm,
            });
            let idx_path = dir.join("model.safetensors.index.json");
            std::fs::write(&idx_path, serde_json::to_vec_pretty(&idx).expect("json"))
                .map_err(|e| Qwen4Error::io(&idx_path, e))?;
        }
        ToyPackKind::MlxLm { .. } | ToyPackKind::MlxVlmMixed { .. } => {
            write_safetensors(&dir.join("model.safetensors"), &tensors)?;
        }
        ToyPackKind::Exl3Mixed { .. } => unreachable!(),
    }

    // Write config.json matching the dialect.
    write_config_json(dir, cfg, kind)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_hc(
    tensors: &mut Vec<OwnedTensor>,
    rng: &mut SplitMix64,
    raw_prefix: &str,
    can_prefix: &str,
    tc: &TextConfig,
    push_bf16_1d: &impl Fn(&mut Vec<OwnedTensor>, String, &[f32]),
    push_linear_2d: &impl Fn(&mut Vec<OwnedTensor>, String, &str, usize, usize, &[f32]) -> Result<()>,
) -> Result<()> {
    let hc_w = tc.hc_width() as usize;
    let lowrank = tc.hc_lowrank as usize;
    let hc_c = tc.hc_count as usize;
    let norm = rand_small_norm(rng, hc_w);
    let down = rand_f32_vec(rng, lowrank * hc_w, 0.12);
    let up = rand_f32_vec(rng, hc_w * lowrank, 0.12);
    let inj = rand_f32_vec(rng, hc_c * hc_w, 0.12);

    push_bf16_1d(tensors, format!("{raw_prefix}.hc_norm.weight"), &norm);
    push_linear_2d(
        tensors,
        format!("{raw_prefix}.input_mix_weight_down"),
        &format!("{can_prefix}.input_mix_weight_down"),
        lowrank,
        hc_w,
        &down,
    )?;
    push_linear_2d(
        tensors,
        format!("{raw_prefix}.input_mix_weight_up"),
        &format!("{can_prefix}.input_mix_weight_up"),
        hc_w,
        lowrank,
        &up,
    )?;
    push_linear_2d(
        tensors,
        format!("{raw_prefix}.block_inject_weight"),
        &format!("{can_prefix}.block_inject_weight"),
        hc_c,
        hc_w,
        &inj,
    )?;
    Ok(())
}

fn write_ple_table_tensors(
    tensors: &mut Vec<OwnedTensor>,
    ple_raw_prefix: &str,
    tc: &TextConfig,
    hash: &PleHashParams,
    ple_data: &[f32],
    total_rows: usize,
    kind: ToyPackKind,
) -> Result<()> {
    let head_dim = tc.ple_head_dim() as usize;
    let parts = tc.split_ngram_parts as usize;
    let rows_per_shard = total_rows / parts;

    match kind {
        ToyPackKind::HfBf16 => {
            for s in 0..parts {
                let r0 = s * rows_per_shard;
                let slice = &ple_data[r0 * head_dim..(r0 + rows_per_shard) * head_dim];
                tensors.push(OwnedTensor {
                    name: format!("{ple_raw_prefix}.ngram_embedding.shard_{s}.weight"),
                    dtype: "BF16".to_string(),
                    shape: vec![rows_per_shard as u64, head_dim as u64],
                    bytes: bf16_bytes(slice),
                });
            }
        }
        ToyPackKind::MlxLm { ple_bits, .. } => {
            // 16 (or `total_heads`) per-head tables: `ngram_embedding.{h}.{weight,scales,biases}`
            let ple_gs = (head_dim as u32).min(64);
            for h in 0..hash.total_heads() {
                let off = hash.ngram_heads_offsets[h] as usize;
                let vs = hash.ngram_heads_vocab_sizes[h] as usize;
                let slice = &ple_data[off * head_dim..(off + vs) * head_dim];
                let (w, s, b) = pack_mlx_affine_f32(slice, vs, head_dim, ple_bits, ple_gs)?;
                let w_cols = (head_dim * ple_bits as usize) / 32;
                let g_cols = head_dim / ple_gs as usize;
                let p = format!("{ple_raw_prefix}.ngram_embedding.{h}");
                tensors.push(OwnedTensor {
                    name: format!("{p}.weight"),
                    dtype: "U32".to_string(),
                    shape: vec![vs as u64, w_cols as u64],
                    bytes: u32_bytes(&w),
                });
                tensors.push(OwnedTensor {
                    name: format!("{p}.scales"),
                    dtype: "BF16".to_string(),
                    shape: vec![vs as u64, g_cols as u64],
                    bytes: bf16_slice_bytes(&s),
                });
                tensors.push(OwnedTensor {
                    name: format!("{p}.biases"),
                    dtype: "BF16".to_string(),
                    shape: vec![vs as u64, g_cols as u64],
                    bytes: bf16_slice_bytes(&b),
                });
            }
        }
        ToyPackKind::MlxVlmMixed { ple_bits, .. } => {
            // Sharded `shards.{s}.{weight,scales,biases}`
            let ple_gs = (head_dim as u32).min(64);
            for s in 0..parts {
                let r0 = s * rows_per_shard;
                let slice = &ple_data[r0 * head_dim..(r0 + rows_per_shard) * head_dim];
                let (w, sc, bi) =
                    pack_mlx_affine_f32(slice, rows_per_shard, head_dim, ple_bits, ple_gs)?;
                let w_cols = (head_dim * ple_bits as usize) / 32;
                let g_cols = head_dim / ple_gs as usize;
                let p = format!("{ple_raw_prefix}.ngram_embedding.shards.{s}");
                tensors.push(OwnedTensor {
                    name: format!("{p}.weight"),
                    dtype: "U32".to_string(),
                    shape: vec![rows_per_shard as u64, w_cols as u64],
                    bytes: u32_bytes(&w),
                });
                tensors.push(OwnedTensor {
                    name: format!("{p}.scales"),
                    dtype: "BF16".to_string(),
                    shape: vec![rows_per_shard as u64, g_cols as u64],
                    bytes: bf16_slice_bytes(&sc),
                });
                tensors.push(OwnedTensor {
                    name: format!("{p}.biases"),
                    dtype: "BF16".to_string(),
                    shape: vec![rows_per_shard as u64, g_cols as u64],
                    bytes: bf16_slice_bytes(&bi),
                });
            }
        }
        ToyPackKind::Exl3Mixed { .. } => unreachable!(),
    }
    Ok(())
}

fn emit_vision_tower(
    tensors: &mut Vec<OwnedTensor>,
    rng: &mut SplitMix64,
    vc: &VisionConfig,
    kind: ToyPackKind,
) -> Result<()> {
    let (v_prefix, mlx_conv5d, quant_spec) = match kind {
        ToyPackKind::HfBf16 => ("model.visual.", false, None),
        ToyPackKind::MlxLm {
            bits, group_size, ..
        } => ("vision_tower.", true, Some((bits, group_size))),
        ToyPackKind::MlxVlmMixed {
            default_bits,
            group_size,
            ..
        } => ("vision_tower.", true, Some((default_bits, group_size))),
        ToyPackKind::Exl3Mixed { .. } => unreachable!(),
    };

    let push_1d = |tensors: &mut Vec<OwnedTensor>, name: String, data: &[f32]| {
        tensors.push(OwnedTensor {
            name,
            dtype: "BF16".to_string(),
            shape: vec![data.len() as u64],
            bytes: bf16_bytes(data),
        });
    };

    let push_v_linear = |tensors: &mut Vec<OwnedTensor>,
                         prefix: String,
                         rows: usize,
                         cols: usize,
                         data: &[f32]|
     -> Result<()> {
        if let Some((bits, gs)) = quant_spec
            && cols >= gs as usize
            && cols.is_multiple_of(gs as usize)
        {
            let (w, s, b) = pack_mlx_affine_f32(data, rows, cols, bits, gs)?;
            let w_cols = (cols * bits as usize) / 32;
            let g_cols = cols / gs as usize;
            tensors.push(OwnedTensor {
                name: format!("{prefix}.weight"),
                dtype: "U32".to_string(),
                shape: vec![rows as u64, w_cols as u64],
                bytes: u32_bytes(&w),
            });
            tensors.push(OwnedTensor {
                name: format!("{prefix}.scales"),
                dtype: "BF16".to_string(),
                shape: vec![rows as u64, g_cols as u64],
                bytes: bf16_slice_bytes(&s),
            });
            tensors.push(OwnedTensor {
                name: format!("{prefix}.biases"),
                dtype: "BF16".to_string(),
                shape: vec![rows as u64, g_cols as u64],
                bytes: bf16_slice_bytes(&b),
            });
            return Ok(());
        }
        tensors.push(OwnedTensor {
            name: format!("{prefix}.weight"),
            dtype: "BF16".to_string(),
            shape: vec![rows as u64, cols as u64],
            bytes: bf16_bytes(data),
        });
        Ok(())
    };

    let h = vc.hidden_size as usize;
    let inter = vc.intermediate_size as usize;
    let merged_h = vc.merged_hidden_size() as usize;
    let out_h = vc.out_hidden_size as usize;
    let c = vc.in_channels() as usize;
    let tp = vc.temporal_patch_size as usize;
    let ps = vc.patch_size as usize;
    let patch_in = vc.patch_in_dim() as usize;

    // 1. patch_embed.proj.{weight,bias}
    let pe_w_hf = rand_f32_vec(rng, h * patch_in, 0.08);
    if mlx_conv5d {
        // Transpose [O, C, T, P, P] -> [O, T, P, P, C] (exact MLX layout).
        let mut pe_w_mlx = vec![0.0f32; h * patch_in];
        for o in 0..h {
            for ci in 0..c {
                for ti in 0..tp {
                    for py in 0..ps {
                        for px in 0..ps {
                            let hf_idx = ((((o * c + ci) * tp + ti) * ps + py) * ps) + px;
                            let mlx_idx = ((((o * tp + ti) * ps + py) * ps + px) * c) + ci;
                            pe_w_mlx[mlx_idx] = pe_w_hf[hf_idx];
                        }
                    }
                }
            }
        }
        tensors.push(OwnedTensor {
            name: format!("{v_prefix}patch_embed.proj.weight"),
            dtype: "BF16".to_string(),
            shape: vec![h as u64, tp as u64, ps as u64, ps as u64, c as u64],
            bytes: bf16_bytes(&pe_w_mlx),
        });
    } else {
        tensors.push(OwnedTensor {
            name: format!("{v_prefix}patch_embed.proj.weight"),
            dtype: "BF16".to_string(),
            shape: vec![h as u64, c as u64, tp as u64, ps as u64, ps as u64],
            bytes: bf16_bytes(&pe_w_hf),
        });
    }
    let pe_b = rand_f32_vec(rng, h, 0.05);
    push_1d(tensors, format!("{v_prefix}patch_embed.proj.bias"), &pe_b);

    // 2. pos_embed.weight [num_position_embeddings, hidden_size]
    let pos_w = rand_f32_vec(rng, vc.num_position_embeddings as usize * h, 0.08);
    tensors.push(OwnedTensor {
        name: format!("{v_prefix}pos_embed.weight"),
        dtype: "BF16".to_string(),
        shape: vec![vc.num_position_embeddings as u64, h as u64],
        bytes: bf16_bytes(&pos_w),
    });

    // 3. ViT blocks 0..depth
    for i in 0..vc.depth {
        let b = format!("{v_prefix}blocks.{i}");
        // LayerNorm weights centered around 1.0, biases around 0.0.
        let n1_w = rand_gated_norm(rng, h);
        let n1_b = rand_f32_vec(rng, h, 0.04);
        let n2_w = rand_gated_norm(rng, h);
        let n2_b = rand_f32_vec(rng, h, 0.04);
        push_1d(tensors, format!("{b}.norm1.weight"), &n1_w);
        push_1d(tensors, format!("{b}.norm1.bias"), &n1_b);
        push_1d(tensors, format!("{b}.norm2.weight"), &n2_w);
        push_1d(tensors, format!("{b}.norm2.bias"), &n2_b);

        let qkv_w = rand_f32_vec(rng, 3 * h * h, 0.08);
        let qkv_b = rand_f32_vec(rng, 3 * h, 0.04);
        let proj_w = rand_f32_vec(rng, h * h, 0.08);
        let proj_b = rand_f32_vec(rng, h, 0.04);
        push_v_linear(tensors, format!("{b}.attn.qkv"), 3 * h, h, &qkv_w)?;
        push_1d(tensors, format!("{b}.attn.qkv.bias"), &qkv_b);
        push_v_linear(tensors, format!("{b}.attn.proj"), h, h, &proj_w)?;
        push_1d(tensors, format!("{b}.attn.proj.bias"), &proj_b);

        let fc1_w = rand_f32_vec(rng, inter * h, 0.08);
        let fc1_b = rand_f32_vec(rng, inter, 0.04);
        let fc2_w = rand_f32_vec(rng, h * inter, 0.08);
        let fc2_b = rand_f32_vec(rng, h, 0.04);
        push_v_linear(tensors, format!("{b}.mlp.linear_fc1"), inter, h, &fc1_w)?;
        push_1d(tensors, format!("{b}.mlp.linear_fc1.bias"), &fc1_b);
        push_v_linear(tensors, format!("{b}.mlp.linear_fc2"), h, inter, &fc2_w)?;
        push_1d(tensors, format!("{b}.mlp.linear_fc2.bias"), &fc2_b);
    }

    // 4. PatchMerger
    let m_nw = rand_gated_norm(rng, h);
    let m_nb = rand_f32_vec(rng, h, 0.04);
    let m_fc1_w = rand_f32_vec(rng, merged_h * merged_h, 0.08);
    let m_fc1_b = rand_f32_vec(rng, merged_h, 0.04);
    let m_fc2_w = rand_f32_vec(rng, out_h * merged_h, 0.08);
    let m_fc2_b = rand_f32_vec(rng, out_h, 0.04);
    push_1d(tensors, format!("{v_prefix}merger.norm.weight"), &m_nw);
    push_1d(tensors, format!("{v_prefix}merger.norm.bias"), &m_nb);
    push_v_linear(
        tensors,
        format!("{v_prefix}merger.linear_fc1"),
        merged_h,
        merged_h,
        &m_fc1_w,
    )?;
    push_1d(
        tensors,
        format!("{v_prefix}merger.linear_fc1.bias"),
        &m_fc1_b,
    );
    push_v_linear(
        tensors,
        format!("{v_prefix}merger.linear_fc2"),
        out_h,
        merged_h,
        &m_fc2_w,
    )?;
    push_1d(
        tensors,
        format!("{v_prefix}merger.linear_fc2.bias"),
        &m_fc2_b,
    );
    Ok(())
}

fn write_config_json(dir: &Path, cfg: &Qwen4Config, kind: ToyPackKind) -> Result<()> {
    let tc = &cfg.text_config;
    let text_obj = serde_json::to_value(tc).expect("serialize TextConfig");

    let mut top = serde_json::json!({
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "language_model_only": cfg.language_model_only,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "bos_token_id": cfg.bos_token_id,
        "eos_token_id": cfg.eos_token_ids,
        "ple_eos_token_id": cfg.ple_eos_token_id,
        "text_config": text_obj,
    });
    if let Some(id) = cfg.vision_start_token_id {
        top["vision_start_token_id"] = serde_json::json!(id);
    }
    if let Some(id) = cfg.vision_end_token_id {
        top["vision_end_token_id"] = serde_json::json!(id);
    }
    if let Some(id) = cfg.image_token_id {
        top["image_token_id"] = serde_json::json!(id);
    }
    if let Some(id) = cfg.video_token_id {
        top["video_token_id"] = serde_json::json!(id);
    }
    if let Some(ref vc) = cfg.vision_config {
        top["vision_config"] = serde_json::to_value(vc).expect("serialize VisionConfig");
    }

    let ple_gs = tc.ple_head_dim().min(64);
    match kind {
        ToyPackKind::HfBf16 => {}
        ToyPackKind::MlxLm {
            bits,
            group_size,
            ple_bits,
        } => {
            top["quantization"] = serde_json::json!({
                "bits": bits,
                "group_size": group_size,
                "mode": "affine",
                "model.layers.1.ple.ngram_embedding": { "bits": ple_bits, "group_size": ple_gs }
            });
        }
        ToyPackKind::MlxVlmMixed {
            default_bits,
            group_size,
            ple_bits,
        } => {
            top["quantization"] = serde_json::json!({
                "bits": default_bits,
                "group_size": group_size,
                "mode": "affine",
                "language_model.model.embed_tokens": { "bits": 8, "group_size": group_size },
                "language_model.lm_head": { "bits": 6, "group_size": group_size },
                "language_model.model.layers.1.ple.ngram_embedding": { "bits": ple_bits, "group_size": ple_gs },
                "language_model.model.layers.0.mlp.gate": false
            });
        }
        ToyPackKind::Exl3Mixed { .. } => unreachable!(),
    }

    let cfg_path = dir.join("config.json");
    std::fs::write(&cfg_path, serde_json::to_vec_pretty(&top).expect("json"))
        .map_err(|e| Qwen4Error::io(&cfg_path, e))?;
    Ok(())
}

/// Generated synthetic `hrnax-v6` toy pack (optionally paired with a standalone lossless Q8 PLE file).
pub struct HrnaxToyPack {
    pub dir: TempDir,
    pub pack_dir: std::path::PathBuf,
    pub config: Qwen4Config,
    pub layout: V6Layout,
    pub external_ple_path: Option<std::path::PathBuf>,
}

impl HrnaxToyPack {
    pub fn path(&self) -> &Path {
        &self.pack_dir
    }
}

fn rand_su_inv_f64(rng: &mut SplitMix64, len: usize) -> Vec<f64> {
    (0..len)
        .map(|_| {
            let bits = rng.next_u64();
            let sign = if (bits & 1) == 0 { 1.0f32 } else { -1.0f32 };
            let mag = 0.75f32 + ((bits >> 40) as f32 / ((1u32 << 24) as f32)) * 0.50;
            f64::from(f16::from_f32(sign * mag).to_f32())
        })
        .collect()
}

/// Generates a deterministic synthetic valid `hrnax-v6` Qwen4 pack in a fresh `TempDir`.
///
/// When `external_ple` is `true`, no PLE embedding table is written inside the pack; instead a
/// standalone lossless Q8 PLE safetensors file is written beside it as `ple_ngram_q8.safetensors`
/// (mirroring real `Q1-128G` / `S1-32G` packs). When `external_ple` is `false`, a bundled BF16
/// sharded PLE table is included in the pack.
pub fn generate_hrnax_v6_toy_pack(
    cfg: &Qwen4Config,
    layout: &V6Layout,
    seed: u64,
    external_ple: bool,
) -> Result<HrnaxToyPack> {
    let dir = TempDir::new().map_err(|e| Qwen4Error::io(Path::new("tempdir"), e))?;
    let pack_dir = dir.path().join("pack");
    std::fs::create_dir_all(&pack_dir).map_err(|e| Qwen4Error::io(&pack_dir, e))?;
    write_hrnax_v6_toy_pack_into(&pack_dir, cfg, layout, seed, !external_ple)?;
    let external_ple_path = if external_ple && !cfg.text_config.ple_layer_ids.is_empty() {
        let p = dir.path().join("ple_ngram_q8.safetensors");
        write_external_ple_q8(&p, cfg, seed)?;
        Some(p)
    } else {
        None
    };
    let parsed_cfg = Qwen4Config::from_dir(&pack_dir)?;
    Ok(HrnaxToyPack {
        dir,
        pack_dir,
        config: parsed_cfg,
        layout: layout.clone(),
        external_ple_path,
    })
}

/// Writes a deterministic synthetic valid `hrnax-v6` Qwen4 pack into `dir`.
pub fn write_hrnax_v6_toy_pack_into(
    dir: &Path,
    cfg: &Qwen4Config,
    layout: &V6Layout,
    seed: u64,
    bundle_ple: bool,
) -> Result<()> {
    let tc = &cfg.text_config;
    let mut rng = SplitMix64::new(seed ^ 0x4852_4E41_5856_3600);
    let mut tensors: Vec<OwnedTensor> = Vec::new();
    let lm = "model.language_model";

    let push_bf16_1d = |tensors: &mut Vec<OwnedTensor>, name: String, vals: &[f32]| {
        tensors.push(OwnedTensor {
            name,
            dtype: "BF16".to_string(),
            shape: vec![vals.len() as u64],
            bytes: bf16_bytes(vals),
        });
    };
    let push_bf16_2d =
        |tensors: &mut Vec<OwnedTensor>, name: String, r: usize, c: usize, vals: &[f32]| {
            tensors.push(OwnedTensor {
                name,
                dtype: "BF16".to_string(),
                shape: vec![r as u64, c as u64],
                bytes: bf16_bytes(vals),
            });
        };
    let push_hrnax_dense = |tensors: &mut Vec<OwnedTensor>,
                            base: String,
                            tier: AttnTier,
                            out_f: usize,
                            in_f: usize,
                            vals: &[f32],
                            su_inv: &[f64],
                            emit_own_su: bool| {
        match tier {
            AttnTier::Bf16 => {
                tensors.push(OwnedTensor {
                    name: format!("{base}.weight"),
                    dtype: "BF16".to_string(),
                    shape: vec![out_f as u64, in_f as u64],
                    bytes: bf16_bytes(vals),
                });
            }
            AttnTier::T8 => {
                let (w_b, s_b) = pack_hrnax_t8_f32(vals, su_inv, out_f, in_f);
                tensors.push(OwnedTensor {
                    name: format!("{base}.hrq_w"),
                    dtype: "I8".to_string(),
                    shape: vec![out_f as u64, in_f as u64],
                    bytes: w_b,
                });
                tensors.push(OwnedTensor {
                    name: format!("{base}.hrq_s"),
                    dtype: "F16".to_string(),
                    shape: vec![out_f as u64],
                    bytes: s_b,
                });
                if emit_own_su {
                    tensors.push(OwnedTensor {
                        name: format!("{base}.hrq_su"),
                        dtype: "F16".to_string(),
                        shape: vec![in_f as u64],
                        bytes: encode_f16_le(su_inv),
                    });
                }
            }
            AttnTier::T4 => {
                let (w_b, s_b) = pack_hrnax_t4_f32(vals, su_inv, out_f, in_f);
                tensors.push(OwnedTensor {
                    name: format!("{base}.hrq_w"),
                    dtype: "U8".to_string(),
                    shape: vec![out_f as u64, (in_f / 2) as u64],
                    bytes: w_b,
                });
                tensors.push(OwnedTensor {
                    name: format!("{base}.hrq_s"),
                    dtype: "F16".to_string(),
                    shape: vec![out_f as u64],
                    bytes: s_b,
                });
                if emit_own_su {
                    tensors.push(OwnedTensor {
                        name: format!("{base}.hrq_su"),
                        dtype: "F16".to_string(),
                        shape: vec![in_f as u64],
                        bytes: encode_f16_le(su_inv),
                    });
                }
            }
        }
    };

    let h = tc.hidden_size as usize;
    let hc_w = tc.hc_width() as usize;
    let lowrank = tc.hc_lowrank as usize;
    let vocab = tc.vocab_size as usize;

    // 1. Embeddings (`INT8 block_128` or `BF16`).
    let emb_vals = rand_f32_vec(&mut rng, vocab * h, 0.25);
    if layout.int8_embed {
        let (w_b, s_b) = pack_embed_int8_block128_f32(&emb_vals, vocab, h);
        tensors.push(OwnedTensor {
            name: format!("{lm}.embed_tokens.weight_i8"),
            dtype: "I8".to_string(),
            shape: vec![vocab as u64, h as u64],
            bytes: w_b,
        });
        tensors.push(OwnedTensor {
            name: format!("{lm}.embed_tokens.scales_f16"),
            dtype: "F16".to_string(),
            shape: vec![vocab as u64, (h / 128) as u64],
            bytes: s_b,
        });
    } else {
        push_bf16_2d(
            &mut tensors,
            format!("{lm}.embed_tokens.weight"),
            vocab,
            h,
            &emb_vals,
        );
    }

    // 2. Final Hyper-Connection mixer (BF16).
    let fhc_norm = rand_small_norm(&mut rng, hc_w);
    let fhc_down = rand_f32_vec(&mut rng, lowrank * hc_w, 0.12);
    let fhc_up = rand_f32_vec(&mut rng, hc_w * lowrank, 0.12);
    push_bf16_1d(
        &mut tensors,
        format!("{lm}.hyper_connection_mixer.hc_norm.weight"),
        &fhc_norm,
    );
    push_bf16_2d(
        &mut tensors,
        format!("{lm}.hyper_connection_mixer.input_mix_weight_down.weight"),
        lowrank,
        hc_w,
        &fhc_down,
    );
    push_bf16_2d(
        &mut tensors,
        format!("{lm}.hyper_connection_mixer.input_mix_weight_up.weight"),
        hc_w,
        lowrank,
        &fhc_up,
    );

    // 3. `lm_head` (`T8` or `ZipfT8T4`).
    let lm_head_vals = rand_f32_vec(&mut rng, vocab * h, 0.20);
    let head_su = rand_su_inv_f64(&mut rng, h);
    match layout.head_tier {
        HeadTier::T8 => {
            push_hrnax_dense(
                &mut tensors,
                "lm_head".to_string(),
                AttnTier::T8,
                vocab,
                h,
                &lm_head_vals,
                &head_su,
                true,
            );
        }
        HeadTier::ZipfT8T4 => {
            let n8 = layout.head_t8_rows.expect("zipf head_t8_rows") as usize;
            let n4 = vocab - n8;
            // Deterministic Fisher-Yates permutation of 0..vocab.
            let mut perm: Vec<u32> = (0..vocab as u32).collect();
            for i in (1..vocab).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
            let mut rows_t8 = Vec::with_capacity(n8 * h);
            let mut rows_t4 = Vec::with_capacity(n4 * h);
            for (r, &vid) in perm.iter().enumerate() {
                let row = &lm_head_vals[vid as usize * h..(vid as usize + 1) * h];
                if r < n8 {
                    rows_t8.extend_from_slice(row);
                } else {
                    rows_t4.extend_from_slice(row);
                }
            }
            let (w8_b, s8_b) = pack_hrnax_t8_f32(&rows_t8, &head_su, n8, h);
            let (w4_b, s4_b) = pack_hrnax_t4_f32(&rows_t4, &head_su, n4, h);
            tensors.push(OwnedTensor {
                name: "lm_head.hrq_w_t8".to_string(),
                dtype: "I8".to_string(),
                shape: vec![n8 as u64, h as u64],
                bytes: w8_b,
            });
            tensors.push(OwnedTensor {
                name: "lm_head.hrq_s_t8".to_string(),
                dtype: "F16".to_string(),
                shape: vec![n8 as u64],
                bytes: s8_b,
            });
            tensors.push(OwnedTensor {
                name: "lm_head.hrq_w_t4".to_string(),
                dtype: "U8".to_string(),
                shape: vec![n4 as u64, (h / 2) as u64],
                bytes: w4_b,
            });
            tensors.push(OwnedTensor {
                name: "lm_head.hrq_s_t4".to_string(),
                dtype: "F16".to_string(),
                shape: vec![n4 as u64],
                bytes: s4_b,
            });
            tensors.push(OwnedTensor {
                name: "lm_head.hrq_su".to_string(),
                dtype: "F16".to_string(),
                shape: vec![h as u64],
                bytes: encode_f16_le(&head_su),
            });
            tensors.push(OwnedTensor {
                name: "lm_head.hrq_vocab_perm".to_string(),
                dtype: "U32".to_string(),
                shape: vec![vocab as u64],
                bytes: u32_bytes(&perm),
            });
        }
    }

    // 4. Transformer layers.
    let shared_tier = layout.shared_expert_tier.unwrap_or(AttnTier::T8);
    for i in 0..tc.num_hidden_layers as usize {
        let lraw = format!("{lm}.layers.{i}");

        // Optional PLE block.
        if tc.has_ple_at(i) {
            let ple_d = tc.ple_embed_dim as usize;
            let ple_k = tc.ple_conv_kernel_size as usize;
            let key_p = rand_f32_vec(&mut rng, hc_w * ple_d, 0.12);
            let val_p = rand_f32_vec(&mut rng, h * ple_d, 0.12);
            let nk = rand_small_norm(&mut rng, hc_w);
            let nq = rand_small_norm(&mut rng, hc_w);
            let nc = rand_small_norm(&mut rng, hc_w);
            let c1d = rand_f32_vec(&mut rng, hc_w * ple_k, 0.15);

            push_bf16_2d(
                &mut tensors,
                format!("{lraw}.ple.key_proj.weight"),
                hc_w,
                ple_d,
                &key_p,
            );
            push_bf16_2d(
                &mut tensors,
                format!("{lraw}.ple.value_proj.weight"),
                h,
                ple_d,
                &val_p,
            );
            push_bf16_1d(&mut tensors, format!("{lraw}.ple.norm_key.weight"), &nk);
            push_bf16_1d(&mut tensors, format!("{lraw}.ple.norm_query.weight"), &nq);
            push_bf16_1d(&mut tensors, format!("{lraw}.ple.norm_conv.weight"), &nc);
            tensors.push(OwnedTensor {
                name: format!("{lraw}.ple.conv1d.weight"),
                dtype: "BF16".to_string(),
                shape: vec![hc_w as u64, 1, ple_k as u64],
                bytes: bf16_bytes(&c1d),
            });

            if bundle_ple {
                let (hash, ple_data, total_rows) = ple_table_rows_f32(cfg, seed)?;
                write_ple_table_tensors(
                    &mut tensors,
                    &format!("{lraw}.ple"),
                    tc,
                    &hash,
                    &ple_data,
                    total_rows,
                    ToyPackKind::HfBf16,
                )?;
            }
        }

        // Pre-attn & pre-MLP HCs (BF16).
        for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let hc_p = format!("{lraw}.{hc_name}");
            let norm = rand_small_norm(&mut rng, hc_w);
            let down = rand_f32_vec(&mut rng, lowrank * hc_w, 0.12);
            let up = rand_f32_vec(&mut rng, hc_w * lowrank, 0.12);
            let inj = rand_f32_vec(&mut rng, (tc.hc_count as usize) * hc_w, 0.12);
            push_bf16_1d(&mut tensors, format!("{hc_p}.hc_norm.weight"), &norm);
            push_bf16_2d(
                &mut tensors,
                format!("{hc_p}.input_mix_weight_down.weight"),
                lowrank,
                hc_w,
                &down,
            );
            push_bf16_2d(
                &mut tensors,
                format!("{hc_p}.input_mix_weight_up.weight"),
                hc_w,
                lowrank,
                &up,
            );
            push_bf16_2d(
                &mut tensors,
                format!("{hc_p}.block_inject_weight.weight"),
                tc.hc_count as usize,
                hc_w,
                &inj,
            );
        }

        // Attention block.
        let at = layout.attn_tiers[i];
        match tc.layer_types[i] {
            LayerType::LinearAttention => {
                let la = format!("{lraw}.linear_attn");
                let conv_dim = tc.linear_conv_dim() as usize;
                let v_heads = tc.linear_num_value_heads as usize;
                let v_dim = tc.linear_value_head_dim as usize;
                let v_total = v_heads * v_dim;
                let conv_k = tc.linear_conv_kernel_dim as usize;

                let w_qkv = rand_f32_vec(&mut rng, conv_dim * h, 0.12);
                let w_z = rand_f32_vec(&mut rng, v_total * h, 0.12);
                let w_a = rand_f32_vec(&mut rng, v_heads * h, 0.12);
                let w_b = rand_f32_vec(&mut rng, v_heads * h, 0.12);
                let w_conv = rand_f32_vec(&mut rng, conv_dim * conv_k, 0.15);
                let mut a_log = rand_f32_vec(&mut rng, v_heads, 0.3);
                for x in &mut a_log {
                    *x -= 1.0;
                }
                let dt_bias = rand_f32_vec(&mut rng, v_heads, 0.2);
                let norm_w = rand_gated_norm(&mut rng, v_dim);
                let w_out = rand_f32_vec(&mut rng, h * v_total, 0.12);

                let in_su = rand_su_inv_f64(&mut rng, h);
                let out_su = rand_su_inv_f64(&mut rng, v_total);
                push_hrnax_dense(
                    &mut tensors,
                    format!("{la}.in_proj_qkv"),
                    at,
                    conv_dim,
                    h,
                    &w_qkv,
                    &in_su,
                    false,
                );
                push_hrnax_dense(
                    &mut tensors,
                    format!("{la}.in_proj_z"),
                    at,
                    v_total,
                    h,
                    &w_z,
                    &in_su,
                    false,
                );
                if at != AttnTier::Bf16 {
                    tensors.push(OwnedTensor {
                        name: format!("{la}.in.hrq_su"),
                        dtype: "F16".to_string(),
                        shape: vec![h as u64],
                        bytes: encode_f16_le(&in_su),
                    });
                }
                push_hrnax_dense(
                    &mut tensors,
                    format!("{la}.out_proj"),
                    at,
                    h,
                    v_total,
                    &w_out,
                    &out_su,
                    true,
                );
                push_bf16_2d(
                    &mut tensors,
                    format!("{la}.in_proj_a.weight"),
                    v_heads,
                    h,
                    &w_a,
                );
                push_bf16_2d(
                    &mut tensors,
                    format!("{la}.in_proj_b.weight"),
                    v_heads,
                    h,
                    &w_b,
                );
                tensors.push(OwnedTensor {
                    name: format!("{la}.conv1d.weight"),
                    dtype: "BF16".to_string(),
                    shape: vec![conv_dim as u64, 1, conv_k as u64],
                    bytes: bf16_bytes(&w_conv),
                });
                let a_log_bytes: Vec<u8> = a_log.iter().flat_map(|v| v.to_le_bytes()).collect();
                tensors.push(OwnedTensor {
                    name: format!("{la}.A_log"),
                    dtype: "F32".to_string(),
                    shape: vec![v_heads as u64],
                    bytes: a_log_bytes,
                });
                push_bf16_1d(&mut tensors, format!("{la}.dt_bias"), &dt_bias);
                push_bf16_1d(&mut tensors, format!("{la}.norm.weight"), &norm_w);
            }
            LayerType::FullAttention => {
                let sa = format!("{lraw}.self_attn");
                let q_total = (tc.num_attention_heads * tc.head_dim) as usize;
                let kv_total = (tc.num_key_value_heads * tc.head_dim) as usize;
                let hd = tc.head_dim as usize;
                let idx_out =
                    ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as usize;
                let idx_hd = tc.indexer_head_dim as usize;

                let w_q = rand_f32_vec(&mut rng, 2 * q_total * h, 0.12);
                let w_k = rand_f32_vec(&mut rng, kv_total * h, 0.12);
                let w_v = rand_f32_vec(&mut rng, kv_total * h, 0.12);
                let w_o = rand_f32_vec(&mut rng, h * q_total, 0.12);
                let qn = rand_small_norm(&mut rng, hd);
                let kn = rand_small_norm(&mut rng, hd);
                let w_iqk = rand_f32_vec(&mut rng, idx_out * h, 0.15);
                let iqn = rand_small_norm(&mut rng, idx_hd);
                let ikn = rand_small_norm(&mut rng, idx_hd);

                let in_su = rand_su_inv_f64(&mut rng, h);
                let o_su = rand_su_inv_f64(&mut rng, q_total);
                push_hrnax_dense(
                    &mut tensors,
                    format!("{sa}.q_proj"),
                    at,
                    2 * q_total,
                    h,
                    &w_q,
                    &in_su,
                    false,
                );
                push_hrnax_dense(
                    &mut tensors,
                    format!("{sa}.k_proj"),
                    at,
                    kv_total,
                    h,
                    &w_k,
                    &in_su,
                    false,
                );
                push_hrnax_dense(
                    &mut tensors,
                    format!("{sa}.v_proj"),
                    at,
                    kv_total,
                    h,
                    &w_v,
                    &in_su,
                    false,
                );
                if at != AttnTier::Bf16 {
                    tensors.push(OwnedTensor {
                        name: format!("{sa}.in.hrq_su"),
                        dtype: "F16".to_string(),
                        shape: vec![h as u64],
                        bytes: encode_f16_le(&in_su),
                    });
                }
                push_hrnax_dense(
                    &mut tensors,
                    format!("{sa}.o_proj"),
                    at,
                    h,
                    q_total,
                    &w_o,
                    &o_su,
                    true,
                );
                push_bf16_1d(&mut tensors, format!("{sa}.q_norm.weight"), &qn);
                push_bf16_1d(&mut tensors, format!("{sa}.k_norm.weight"), &kn);
                push_bf16_2d(
                    &mut tensors,
                    format!("{sa}.indexer.index_qk_proj.weight"),
                    idx_out,
                    h,
                    &w_iqk,
                );
                push_bf16_1d(
                    &mut tensors,
                    format!("{sa}.indexer.q_layernorm.weight"),
                    &iqn,
                );
                push_bf16_1d(
                    &mut tensors,
                    format!("{sa}.indexer.k_layernorm.weight"),
                    &ikn,
                );
            }
        }

        // MoE router + shared expert + SplitT8T6T4 routed experts.
        let mlp = format!("{lraw}.mlp");
        let num_e = tc.num_experts as usize;
        let inter = tc.moe_intermediate_size as usize;
        let s_inter = tc.shared_expert_intermediate_size as usize;

        let router = rand_f32_vec(&mut rng, num_e * h, 0.2);
        let s_gate = rand_f32_vec(&mut rng, s_inter * h, 0.12);
        let s_up = rand_f32_vec(&mut rng, s_inter * h, 0.12);
        let s_down = rand_f32_vec(&mut rng, h * s_inter, 0.12);
        let s_eg = rand_f32_vec(&mut rng, h, 0.15);

        push_bf16_2d(
            &mut tensors,
            format!("{mlp}.gate.weight"),
            num_e,
            h,
            &router,
        );
        push_bf16_2d(
            &mut tensors,
            format!("{mlp}.shared_expert_gate.weight"),
            1,
            h,
            &s_eg,
        );

        let se = format!("{mlp}.shared_expert");
        let se_in_su = rand_su_inv_f64(&mut rng, h);
        let se_dn_su = rand_su_inv_f64(&mut rng, s_inter);
        push_hrnax_dense(
            &mut tensors,
            format!("{se}.gate_proj"),
            shared_tier,
            s_inter,
            h,
            &s_gate,
            &se_in_su,
            false,
        );
        push_hrnax_dense(
            &mut tensors,
            format!("{se}.up_proj"),
            shared_tier,
            s_inter,
            h,
            &s_up,
            &se_in_su,
            false,
        );
        if shared_tier != AttnTier::Bf16 {
            tensors.push(OwnedTensor {
                name: format!("{se}.in.hrq_su"),
                dtype: "F16".to_string(),
                shape: vec![h as u64],
                bytes: encode_f16_le(&se_in_su),
            });
        }
        push_hrnax_dense(
            &mut tensors,
            format!("{se}.down_proj"),
            shared_tier,
            h,
            s_inter,
            &s_down,
            &se_dn_su,
            true,
        );

        // Routed SplitT8T6T4 bank (interleaved even=gate, odd=up).
        let exp = format!("{mlp}.experts");
        let gu_c = layout.gu_counts(i).expect("gu counts");
        let dn_c = layout.dn_counts(i).expect("dn counts");
        let gu_su = rand_su_inv_f64(&mut rng, h);
        let mut dn_su_all = Vec::with_capacity(num_e * inter);

        let mut gu_w8 = Vec::new();
        let mut gu_w6_hi = Vec::new();
        let mut gu_w6_lo = Vec::new();
        let mut gu_w4 = Vec::new();
        let mut gu_s_all = Vec::new();

        let mut dn_w8 = Vec::new();
        let mut dn_w6_hi = Vec::new();
        let mut dn_w6_lo = Vec::new();
        let mut dn_w4 = Vec::new();
        let mut dn_s_all = Vec::new();

        for e in 0..num_e {
            let gu_rows = rand_f32_vec(&mut rng, 2 * inter * h, 0.12);
            if e < gu_c[0] as usize {
                let (wb, sb) = pack_hrnax_t8_f32(&gu_rows, &gu_su, 2 * inter, h);
                gu_w8.extend_from_slice(&wb);
                gu_s_all.extend_from_slice(&sb);
            } else if e < (gu_c[0] + gu_c[1]) as usize {
                let (wh, wl, sb) = pack_hrnax_t6_f32(&gu_rows, &gu_su, 2 * inter, h);
                gu_w6_hi.extend_from_slice(&wh);
                gu_w6_lo.extend_from_slice(&wl);
                gu_s_all.extend_from_slice(&sb);
            } else if layout.t4_codec.is_dl1() {
                let rb = layout.t4_codec.row_bytes(h as u64) as usize;
                let mut wb = vec![0u8; 2 * inter * rb];
                for chunk in wb.chunks_mut(8) {
                    let v = rng.next_u64().to_le_bytes();
                    chunk.copy_from_slice(&v[..chunk.len()]);
                }
                let sc: Vec<f64> = (0..2 * inter).map(|_| 0.0025 / (h as f64).sqrt()).collect();
                gu_w4.extend_from_slice(&wb);
                gu_s_all.extend_from_slice(&encode_f16_le(&sc));
            } else {
                let (wb, sb) = pack_hrnax_t4_f32(&gu_rows, &gu_su, 2 * inter, h);
                gu_w4.extend_from_slice(&wb);
                gu_s_all.extend_from_slice(&sb);
            }

            let dn_rows = rand_f32_vec(&mut rng, h * inter, 0.12);
            let dn_su = rand_su_inv_f64(&mut rng, inter);
            dn_su_all.extend_from_slice(&dn_su);
            if e < dn_c[0] as usize {
                let (wb, sb) = pack_hrnax_t8_f32(&dn_rows, &dn_su, h, inter);
                dn_w8.extend_from_slice(&wb);
                dn_s_all.extend_from_slice(&sb);
            } else if e < (dn_c[0] + dn_c[1]) as usize {
                let (wh, wl, sb) = pack_hrnax_t6_f32(&dn_rows, &dn_su, h, inter);
                dn_w6_hi.extend_from_slice(&wh);
                dn_w6_lo.extend_from_slice(&wl);
                dn_s_all.extend_from_slice(&sb);
            } else if layout.t4_codec.is_dl1() {
                let rb = layout.t4_codec.row_bytes(inter as u64) as usize;
                let mut wb = vec![0u8; h * rb];
                for chunk in wb.chunks_mut(8) {
                    let v = rng.next_u64().to_le_bytes();
                    chunk.copy_from_slice(&v[..chunk.len()]);
                }
                let sc: Vec<f64> = (0..h).map(|_| 0.0025 / (inter as f64).sqrt()).collect();
                dn_w4.extend_from_slice(&wb);
                dn_s_all.extend_from_slice(&encode_f16_le(&sc));
            } else {
                let (wb, sb) = pack_hrnax_t4_f32(&dn_rows, &dn_su, h, inter);
                dn_w4.extend_from_slice(&wb);
                dn_s_all.extend_from_slice(&sb);
            }
        }

        let push_split_tensors = |tensors: &mut Vec<OwnedTensor>,
                                  p: String,
                                  counts: [u32; 4],
                                  n_out: usize,
                                  k_in: usize,
                                  w8: Vec<u8>,
                                  w6h: Vec<u8>,
                                  w6l: Vec<u8>,
                                  w4: Vec<u8>,
                                  s: Vec<u8>| {
            if counts[0] > 0 {
                tensors.push(OwnedTensor {
                    name: format!("{p}.hrq_w_t8"),
                    dtype: "I8".to_string(),
                    shape: vec![u64::from(counts[0]), n_out as u64, k_in as u64],
                    bytes: w8,
                });
            }
            if counts[1] > 0 {
                tensors.push(OwnedTensor {
                    name: format!("{p}.hrq_w_t6_hi"),
                    dtype: "U8".to_string(),
                    shape: vec![u64::from(counts[1]), n_out as u64, (k_in / 2) as u64],
                    bytes: w6h,
                });
                tensors.push(OwnedTensor {
                    name: format!("{p}.hrq_w_t6_lo"),
                    dtype: "U8".to_string(),
                    shape: vec![u64::from(counts[1]), n_out as u64, (k_in / 4) as u64],
                    bytes: w6l,
                });
            }
            if counts[2] > 0 {
                tensors.push(OwnedTensor {
                    name: format!("{p}.hrq_w_t4"),
                    dtype: "U8".to_string(),
                    shape: vec![
                        u64::from(counts[2]),
                        n_out as u64,
                        layout.t4_codec.row_bytes(k_in as u64),
                    ],
                    bytes: w4,
                });
            }
            tensors.push(OwnedTensor {
                name: format!("{p}.hrq_s"),
                dtype: "F16".to_string(),
                shape: vec![num_e as u64, n_out as u64],
                bytes: s,
            });
        };
        push_split_tensors(
            &mut tensors,
            format!("{exp}.gate_up"),
            gu_c,
            2 * inter,
            h,
            gu_w8,
            gu_w6_hi,
            gu_w6_lo,
            gu_w4,
            gu_s_all,
        );
        tensors.push(OwnedTensor {
            name: format!("{exp}.gate_up.hrq_su"),
            dtype: "F16".to_string(),
            shape: vec![h as u64],
            bytes: encode_f16_le(&gu_su),
        });
        push_split_tensors(
            &mut tensors,
            format!("{exp}.down"),
            dn_c,
            h,
            inter,
            dn_w8,
            dn_w6_hi,
            dn_w6_lo,
            dn_w4,
            dn_s_all,
        );
        tensors.push(OwnedTensor {
            name: format!("{exp}.down.hrq_su"),
            dtype: "F16".to_string(),
            shape: vec![num_e as u64, inter as u64],
            bytes: encode_f16_le(&dn_su_all),
        });
    }

    if let Some(ref vc) = cfg.vision_config
        && !cfg.language_model_only
    {
        emit_vision_tower(&mut tensors, &mut rng, vc, ToyPackKind::HfBf16)?;
    }

    write_safetensors(&dir.join("model.safetensors"), &tensors)?;

    let text_obj = serde_json::to_value(tc).expect("serialize TextConfig");
    let qcfg = HrnaxQuantConfig::v6(layout);
    let mut top = serde_json::json!({
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "language_model_only": cfg.language_model_only,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "bos_token_id": cfg.bos_token_id,
        "eos_token_id": cfg.eos_token_ids,
        "ple_eos_token_id": cfg.ple_eos_token_id,
        "text_config": text_obj,
        "quantization_config": qcfg,
    });
    if let Some(ref vc) = cfg.vision_config {
        top["vision_config"] = serde_json::to_value(vc).expect("serialize VisionConfig");
    }
    let cfg_path = dir.join("config.json");
    std::fs::write(&cfg_path, serde_json::to_vec_pretty(&top).expect("json"))
        .map_err(|e| Qwen4Error::io(&cfg_path, e))?;
    Ok(())
}

/// Generates a deterministic synthetic valid EXL3 (`e4m3=false`) or EXLR8 (`e4m3=true`) Qwen4 pack
/// in a fresh `TempDir` with `K=8` `mul1` dense trunk + mixed `K=3..=6` `mul1`/`mcg` per-expert MoE
/// + unindexed `ngram_embedding.safetensors` & `mtp_hyper_connection_mixer_patch.safetensors`.
pub fn generate_exl3_toy_pack(seed: u64, e4m3: bool) -> Result<ToyPack> {
    let dir = TempDir::new().map_err(|e| Qwen4Error::io(Path::new("<tempdir>"), e))?;
    let cfg = Qwen4Config::tiny_exl3_toy(e4m3);
    write_exl3_toy_pack_into(dir.path(), &cfg, e4m3, seed)?;
    Ok(ToyPack {
        dir,
        config: cfg,
        kind: ToyPackKind::Exl3Mixed { e4m3 },
    })
}

/// Writes an EXL3/EXLR8 synthetic Qwen4 pack into `dir`.
pub fn write_exl3_toy_pack_into(
    dir: &Path,
    cfg: &Qwen4Config,
    e4m3: bool,
    seed: u64,
) -> Result<()> {
    let tc = &cfg.text_config;
    let mut rng = SplitMix64::new(seed);
    let mut tensors: Vec<OwnedTensor> = Vec::new();
    let lm = "model.language_model";

    let push_bf16_1d = |tensors: &mut Vec<OwnedTensor>, name: String, vals: &[f32]| {
        tensors.push(OwnedTensor {
            name,
            dtype: "BF16".to_string(),
            shape: vec![vals.len() as u64],
            bytes: bf16_bytes(vals),
        });
    };
    let push_bf16_2d =
        |tensors: &mut Vec<OwnedTensor>, name: String, out_f: usize, in_f: usize, vals: &[f32]| {
            tensors.push(OwnedTensor {
                name,
                dtype: "BF16".to_string(),
                shape: vec![out_f as u64, in_f as u64],
                bytes: bf16_bytes(vals),
            });
        };
    let push_f16_2d =
        |tensors: &mut Vec<OwnedTensor>, name: String, out_f: usize, in_f: usize, vals: &[f32]| {
            tensors.push(OwnedTensor {
                name,
                dtype: "F16".to_string(),
                shape: vec![out_f as u64, in_f as u64],
                bytes: f16_bytes(vals),
            });
        };
    let push_exl3 = |tensors: &mut Vec<OwnedTensor>,
                     rng: &mut SplitMix64,
                     base: String,
                     out_f: usize,
                     in_f: usize,
                     k_bpw: usize,
                     use_mcg: bool| {
        let it = in_f / 16;
        let ot = out_f / 16;
        let words = it * ot * (16 * k_bpw);
        let mut tr_bytes = Vec::with_capacity(words * 2);
        for _ in 0..words {
            let hw = (rng.next_u64() as u16) as i16;
            tr_bytes.extend_from_slice(&hw.to_le_bytes());
        }
        let suh: Vec<f64> = (0..in_f)
            .map(|_| if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
            .collect();
        let sv_mag = if e4m3 && k_bpw == 8 {
            0.0625 / 128.0
        } else {
            0.0625
        };
        let svh: Vec<f64> = (0..out_f)
            .map(|_| {
                if (rng.next_u64() & 1) == 0 {
                    sv_mag
                } else {
                    -sv_mag
                }
            })
            .collect();
        tensors.push(OwnedTensor {
            name: format!("{base}.trellis"),
            dtype: "I16".to_string(),
            shape: vec![it as u64, ot as u64, (16 * k_bpw) as u64],
            bytes: tr_bytes,
        });
        tensors.push(OwnedTensor {
            name: format!("{base}.suh"),
            dtype: "F16".to_string(),
            shape: vec![in_f as u64],
            bytes: encode_f16_le(&suh),
        });
        tensors.push(OwnedTensor {
            name: format!("{base}.svh"),
            dtype: "F16".to_string(),
            shape: vec![out_f as u64],
            bytes: encode_f16_le(&svh),
        });
        let (m_name, m_val) = if use_mcg {
            ("mcg", MCG_MULT as i32)
        } else {
            ("mul1", MUL1_MULT as i32)
        };
        tensors.push(OwnedTensor {
            name: format!("{base}.{m_name}"),
            dtype: "I32".to_string(),
            shape: vec![1],
            bytes: m_val.to_le_bytes().to_vec(),
        });
    };

    let h = tc.hidden_size as usize;
    let hc_w = tc.hc_width() as usize;
    let lowrank = tc.hc_lowrank as usize;
    let vocab = tc.vocab_size as usize;

    let emb = rand_f32_vec(&mut rng, vocab * h, 0.25);
    push_bf16_2d(
        &mut tensors,
        format!("{lm}.embed_tokens.weight"),
        vocab,
        h,
        &emb,
    );

    let fhc_norm = rand_small_norm(&mut rng, hc_w);
    let fhc_down = rand_f32_vec(&mut rng, lowrank * hc_w, 0.12);
    let fhc_up = rand_f32_vec(&mut rng, hc_w * lowrank, 0.12);
    push_bf16_1d(
        &mut tensors,
        format!("{lm}.hyper_connection_mixer.hc_norm.weight"),
        &fhc_norm,
    );
    push_bf16_2d(
        &mut tensors,
        format!("{lm}.hyper_connection_mixer.input_mix_weight_down.weight"),
        lowrank,
        hc_w,
        &fhc_down,
    );
    push_bf16_2d(
        &mut tensors,
        format!("{lm}.hyper_connection_mixer.input_mix_weight_up.weight"),
        hc_w,
        lowrank,
        &fhc_up,
    );
    push_exl3(
        &mut tensors,
        &mut rng,
        "lm_head".to_string(),
        vocab,
        h,
        8,
        false,
    );

    let mut sidecar_ple_tensors: Vec<OwnedTensor> = Vec::new();
    for i in 0..tc.num_hidden_layers as usize {
        let lraw = format!("{lm}.layers.{i}");
        if tc.has_ple_at(i) {
            let ple_d = tc.ple_embed_dim as usize;
            let ple_k = tc.ple_conv_kernel_size as usize;
            let key_p = rand_f32_vec(&mut rng, hc_w * ple_d, 0.12);
            let val_p = rand_f32_vec(&mut rng, h * ple_d, 0.12);
            let nk = rand_small_norm(&mut rng, hc_w);
            let nq = rand_small_norm(&mut rng, hc_w);
            let nc = rand_small_norm(&mut rng, hc_w);
            let c1d = rand_f32_vec(&mut rng, hc_w * ple_k, 0.15);
            push_bf16_2d(
                &mut tensors,
                format!("{lraw}.ple.key_proj.weight"),
                hc_w,
                ple_d,
                &key_p,
            );
            push_bf16_2d(
                &mut tensors,
                format!("{lraw}.ple.value_proj.weight"),
                h,
                ple_d,
                &val_p,
            );
            push_bf16_1d(&mut tensors, format!("{lraw}.ple.norm_key.weight"), &nk);
            push_bf16_1d(&mut tensors, format!("{lraw}.ple.norm_query.weight"), &nq);
            push_bf16_1d(&mut tensors, format!("{lraw}.ple.norm_conv.weight"), &nc);
            tensors.push(OwnedTensor {
                name: format!("{lraw}.ple.conv1d.weight"),
                dtype: "BF16".to_string(),
                shape: vec![hc_w as u64, 1, ple_k as u64],
                bytes: bf16_bytes(&c1d),
            });

            let (hash, ple_data, total_rows) = ple_table_rows_f32(cfg, seed)?;
            write_ple_table_tensors(
                &mut sidecar_ple_tensors,
                &format!("{lraw}.ple.ple_embedding"),
                tc,
                &hash,
                &ple_data,
                total_rows,
                ToyPackKind::HfBf16,
            )?;
        }

        for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let hc_p = format!("{lraw}.{hc_name}");
            let norm = rand_small_norm(&mut rng, hc_w);
            let down = rand_f32_vec(&mut rng, lowrank * hc_w, 0.12);
            let up = rand_f32_vec(&mut rng, hc_w * lowrank, 0.12);
            let inj = rand_f32_vec(&mut rng, (tc.hc_count as usize) * hc_w, 0.12);
            push_bf16_1d(&mut tensors, format!("{hc_p}.hc_norm.weight"), &norm);
            push_bf16_2d(
                &mut tensors,
                format!("{hc_p}.input_mix_weight_down.weight"),
                lowrank,
                hc_w,
                &down,
            );
            push_bf16_2d(
                &mut tensors,
                format!("{hc_p}.input_mix_weight_up.weight"),
                hc_w,
                lowrank,
                &up,
            );
            push_bf16_2d(
                &mut tensors,
                format!("{hc_p}.block_inject_weight.weight"),
                tc.hc_count as usize,
                hc_w,
                &inj,
            );
        }

        match tc.layer_types[i] {
            LayerType::LinearAttention => {
                let la = format!("{lraw}.linear_attn");
                let conv_dim = tc.linear_conv_dim() as usize;
                let v_heads = tc.linear_num_value_heads as usize;
                let v_dim = tc.linear_value_head_dim as usize;
                let v_total = v_heads * v_dim;
                let conv_k = tc.linear_conv_kernel_dim as usize;
                push_exl3(
                    &mut tensors,
                    &mut rng,
                    format!("{la}.in_proj_qkv"),
                    conv_dim,
                    h,
                    8,
                    false,
                );
                push_exl3(
                    &mut tensors,
                    &mut rng,
                    format!("{la}.in_proj_z"),
                    v_total,
                    h,
                    8,
                    false,
                );
                push_exl3(
                    &mut tensors,
                    &mut rng,
                    format!("{la}.out_proj"),
                    h,
                    v_total,
                    8,
                    false,
                );
                let w_a = rand_f32_vec(&mut rng, v_heads * h, 0.12);
                let w_b = rand_f32_vec(&mut rng, v_heads * h, 0.12);
                push_f16_2d(
                    &mut tensors,
                    format!("{la}.in_proj_a.weight"),
                    v_heads,
                    h,
                    &w_a,
                );
                push_f16_2d(
                    &mut tensors,
                    format!("{la}.in_proj_b.weight"),
                    v_heads,
                    h,
                    &w_b,
                );
                let w_conv = rand_f32_vec(&mut rng, conv_dim * conv_k, 0.15);
                let mut a_log = rand_f32_vec(&mut rng, v_heads, 0.3);
                for x in &mut a_log {
                    *x -= 1.0;
                }
                let dt_bias = rand_f32_vec(&mut rng, v_heads, 0.2);
                let norm_w = rand_gated_norm(&mut rng, v_dim);
                tensors.push(OwnedTensor {
                    name: format!("{la}.conv1d.weight"),
                    dtype: "BF16".to_string(),
                    shape: vec![conv_dim as u64, 1, conv_k as u64],
                    bytes: bf16_bytes(&w_conv),
                });
                let a_log_bytes: Vec<u8> = a_log.iter().flat_map(|v| v.to_le_bytes()).collect();
                tensors.push(OwnedTensor {
                    name: format!("{la}.A_log"),
                    dtype: "F32".to_string(),
                    shape: vec![v_heads as u64],
                    bytes: a_log_bytes,
                });
                push_bf16_1d(&mut tensors, format!("{la}.dt_bias"), &dt_bias);
                push_bf16_1d(&mut tensors, format!("{la}.norm.weight"), &norm_w);
            }
            LayerType::FullAttention => {
                let sa = format!("{lraw}.self_attn");
                let q_total = (tc.num_attention_heads * tc.head_dim) as usize;
                let kv_total = (tc.num_key_value_heads * tc.head_dim) as usize;
                let hd = tc.head_dim as usize;
                let idx_out =
                    ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as usize;
                let idx_hd = tc.indexer_head_dim as usize;
                push_exl3(
                    &mut tensors,
                    &mut rng,
                    format!("{sa}.q_proj"),
                    2 * q_total,
                    h,
                    8,
                    false,
                );
                push_exl3(
                    &mut tensors,
                    &mut rng,
                    format!("{sa}.k_proj"),
                    kv_total,
                    h,
                    8,
                    false,
                );
                push_exl3(
                    &mut tensors,
                    &mut rng,
                    format!("{sa}.v_proj"),
                    kv_total,
                    h,
                    8,
                    false,
                );
                push_exl3(
                    &mut tensors,
                    &mut rng,
                    format!("{sa}.o_proj"),
                    h,
                    q_total,
                    8,
                    false,
                );
                let qn = rand_small_norm(&mut rng, hd);
                let kn = rand_small_norm(&mut rng, hd);
                let w_iqk = rand_f32_vec(&mut rng, idx_out * h, 0.15);
                let iqn = rand_small_norm(&mut rng, idx_hd);
                let ikn = rand_small_norm(&mut rng, idx_hd);
                push_bf16_1d(&mut tensors, format!("{sa}.q_norm.weight"), &qn);
                push_bf16_1d(&mut tensors, format!("{sa}.k_norm.weight"), &kn);
                push_bf16_2d(
                    &mut tensors,
                    format!("{sa}.indexer.index_qk_proj.weight"),
                    idx_out,
                    h,
                    &w_iqk,
                );
                push_bf16_1d(
                    &mut tensors,
                    format!("{sa}.indexer.q_layernorm.weight"),
                    &iqn,
                );
                push_bf16_1d(
                    &mut tensors,
                    format!("{sa}.indexer.k_layernorm.weight"),
                    &ikn,
                );
            }
        }

        let mlp = format!("{lraw}.mlp");
        let num_e = tc.num_experts as usize;
        let inter = tc.moe_intermediate_size as usize;
        let s_inter = tc.shared_expert_intermediate_size as usize;
        let mut router = rand_f32_vec(&mut rng, num_e * h, 0.2);
        for e in 0..num_e {
            for k in 0..8 {
                let col = (i * 11 + e * 16 + k) % h;
                router[e * h + col] += 0.5 * if (k + e).is_multiple_of(2) { 1.0 } else { -0.5 };
            }
        }
        let s_eg = rand_f32_vec(&mut rng, h, 0.15);
        push_bf16_2d(
            &mut tensors,
            format!("{mlp}.gate.weight"),
            num_e,
            h,
            &router,
        );
        push_bf16_2d(
            &mut tensors,
            format!("{mlp}.shared_expert_gate.weight"),
            1,
            h,
            &s_eg,
        );
        let se = format!("{mlp}.shared_expert");
        push_exl3(
            &mut tensors,
            &mut rng,
            format!("{se}.gate_proj"),
            s_inter,
            h,
            8,
            false,
        );
        push_exl3(
            &mut tensors,
            &mut rng,
            format!("{se}.up_proj"),
            s_inter,
            h,
            8,
            false,
        );
        push_exl3(
            &mut tensors,
            &mut rng,
            format!("{se}.down_proj"),
            h,
            s_inter,
            8,
            false,
        );

        let rates = [3usize, 4, 5, 6];
        for e in 0..num_e {
            let k_bpw = rates[(i + e) % rates.len()];
            let use_mcg = (i + e).is_multiple_of(3);
            let ep = format!("{mlp}.experts.{e}");
            push_exl3(
                &mut tensors,
                &mut rng,
                format!("{ep}.gate_proj"),
                inter,
                h,
                k_bpw,
                use_mcg,
            );
            push_exl3(
                &mut tensors,
                &mut rng,
                format!("{ep}.up_proj"),
                inter,
                h,
                k_bpw,
                use_mcg,
            );
            push_exl3(
                &mut tensors,
                &mut rng,
                format!("{ep}.down_proj"),
                h,
                inter,
                k_bpw,
                use_mcg,
            );
        }
    }

    let shard_name = "model-00001-of-00001.safetensors";
    write_safetensors(&dir.join(shard_name), &tensors)?;
    let mut wm = BTreeMap::new();
    let mut total_size = 0u64;
    for t in &tensors {
        wm.insert(t.name.clone(), shard_name);
        total_size += t.bytes.len() as u64;
    }
    let idx = serde_json::json!({
        "metadata": { "total_size": total_size },
        "weight_map": wm,
    });
    let idx_path = dir.join("model.safetensors.index.json");
    std::fs::write(&idx_path, serde_json::to_vec_pretty(&idx).expect("json"))
        .map_err(|e| Qwen4Error::io(&idx_path, e))?;

    // Unindexed sidecars matching REXL3-4.65 layout.
    if !sidecar_ple_tensors.is_empty() {
        write_safetensors(
            &dir.join("ngram_embedding.safetensors"),
            &sidecar_ple_tensors,
        )?;
    }
    let mtp_patch = vec![OwnedTensor {
        name: "mtp.hyper_connection_mixer.hc_norm.weight".to_string(),
        dtype: "BF16".to_string(),
        shape: vec![hc_w as u64],
        bytes: bf16_bytes(&rand_small_norm(&mut rng, hc_w)),
    }];
    write_safetensors(
        &dir.join("mtp_hyper_connection_mixer_patch.safetensors"),
        &mtp_patch,
    )?;

    let text_obj = serde_json::to_value(tc).expect("serialize TextConfig");
    let qmethod = if e4m3 { "exlr8" } else { "exl3" };
    let top = serde_json::json!({
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "language_model_only": cfg.language_model_only,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "bos_token_id": cfg.bos_token_id,
        "eos_token_id": cfg.eos_token_ids,
        "ple_eos_token_id": cfg.ple_eos_token_id,
        "text_config": text_obj,
        "quantization_config": {
            "quant_method": qmethod
        }
    });
    let cfg_path = dir.join("config.json");
    std::fs::write(&cfg_path, serde_json::to_vec_pretty(&top).expect("json"))
        .map_err(|e| Qwen4Error::io(&cfg_path, e))?;
    Ok(())
}
