//! Header-only admission of a `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` snapshot directory:
//! - `config.json` + `speech_tokenizer/config.json`
//! - `vocab.json`, `merges.txt`, `tokenizer_config.json`
//! - `model.safetensors` (`900` tensors: `249` Q8G64 affine triplets + `151` BF16 weights + `2` BF16 biases)
//! - `speech_tokenizer/model.safetensors` (decoder-only: `271` F32 `decoder.*` tensors, skipping all
//!   `225` `encoder.*` tensors!)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use safetensors_mmap::{Dtype, Shard, TensorEntry};

use crate::bill::{Qwen3TtsBill, VocoderPrecision};
use crate::config::{Qwen3TtsConfig, SpeechTokenizerConfig};
use crate::error::{Qwen3TtsError, Result};

/// Main weights filename inside a Qwen3-TTS snapshot.
pub const MAIN_MODEL_FILENAME: &str = "model.safetensors";

/// Main config filename.
pub const MAIN_CONFIG_FILENAME: &str = "config.json";

/// Speech tokenizer subdirectory.
pub const SPEECH_TOKENIZER_DIR: &str = "speech_tokenizer";

/// Expected tensor count in `model.safetensors` for `0.6B-CustomVoice-8bit`.
pub const EXPECTED_MAIN_TENSOR_COUNT: usize = 900;

/// Expected number of 8-bit g64 affine quantized linear modules in `model.safetensors`.
pub const EXPECTED_QUANTIZED_LINEAR_COUNT: usize = 249;

/// Expected `decoder.*` tensor count in `speech_tokenizer/model.safetensors`.
pub const EXPECTED_DECODER_TENSOR_COUNT: usize = 271;

/// Expected `encoder.*` tensor count skipped in `speech_tokenizer/model.safetensors`.
pub const EXPECTED_ENCODER_TENSOR_COUNT: usize = 225;

/// Tensor name of the large text embedding table kept mmap'd on host.
pub const TEXT_EMBEDDING_KEY: &str = "talker.model.text_embedding.weight";

/// Expected shape and dtype of one safetensors entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
}

/// Verified header-only admission summary of a Qwen3-TTS snapshot directory.
#[derive(Clone, Debug)]
pub struct Qwen3TtsAdmission {
    pub root_dir: PathBuf,
    pub main_model_path: PathBuf,
    pub speech_tokenizer_model_path: PathBuf,
    pub vocab_path: PathBuf,
    pub merges_path: PathBuf,
    pub tokenizer_config_path: PathBuf,
    pub config: Qwen3TtsConfig,
    pub speech_tokenizer_config: SpeechTokenizerConfig,
    pub main_tensor_count: usize,
    pub quantized_linear_count: usize,
    pub decoder_tensor_count: usize,
    pub skipped_encoder_tensor_count: usize,
    /// Raw bytes of `talker.model.text_embedding.weight` (kept host-mmap'd, never uploaded to VRAM).
    pub text_embedding_mmap_bytes: u64,
    /// Raw bytes of all Talker + CodePredictor GPU weights (Q8G64 + BF16, excluding `text_embedding`).
    pub talker_gpu_weight_bytes: u64,
    /// Element count of heavy vocoder decoder weights (conv/linear/codebook tables, excluding unused `input_proj`).
    pub vocoder_heavy_elements: u64,
    /// Element count of small always-F32 vocoder weights (biases, norms, SnakeBeta alpha/beta, LayerScale).
    pub vocoder_f32_elements: u64,
    /// Total raw bytes of `decoder.*` tensors in `speech_tokenizer/model.safetensors` (excluding unused `input_proj`).
    pub vocoder_raw_bytes: u64,
    /// True when `speaker_encoder.*` tensors (ECAPA-TDNN for `Base` voice cloning) are present.
    pub has_speaker_encoder: bool,
    /// Raw bytes of `speaker_encoder.*` tensors in `model.safetensors`.
    pub speaker_encoder_bytes: u64,
}

impl Qwen3TtsAdmission {
    /// Computes the page-rounded Metal unified memory bill for the admitted checkpoint.
    pub fn bill(&self, vocoder_precision: VocoderPrecision) -> Qwen3TtsBill {
        Qwen3TtsBill::from_admission(self, vocoder_precision)
    }
}

/// Returns true if a `decoder.*` tensor in `speech_tokenizer/model.safetensors` is unused during
/// synthesis (`rvq_*.input_proj.weight` is encoder-only).
pub(crate) fn is_unused_decoder_tensor(name: &str) -> bool {
    name == "decoder.quantizer.rvq_first.input_proj.weight"
        || name == "decoder.quantizer.rvq_rest.input_proj.weight"
}

/// Returns true if a used `decoder.*` tensor is a heavy weight eligible for `VocoderPrecision`.
pub(crate) fn is_vocoder_heavy_tensor(name: &str) -> bool {
    if is_unused_decoder_tensor(name) {
        return false;
    }
    !(name.ends_with(".bias")
        || name.ends_with(".alpha")
        || name.ends_with(".beta")
        || name.ends_with(".gamma")
        || name.ends_with(".scale")
        || name.ends_with("layernorm.weight")
        || name.ends_with(".norm.weight")
        || name.ends_with(".cluster_usage")
        || name.starts_with("decoder.decoder.6."))
}

fn add_q8(
    m: &mut BTreeMap<String, TensorSpec>,
    prefix: &str,
    out_features: usize,
    in_features: usize,
) {
    m.insert(
        format!("{prefix}.weight"),
        TensorSpec {
            dtype: Dtype::U32,
            shape: vec![out_features as u64, (in_features / 4) as u64],
        },
    );
    m.insert(
        format!("{prefix}.scales"),
        TensorSpec {
            dtype: Dtype::BF16,
            shape: vec![out_features as u64, (in_features / 64) as u64],
        },
    );
    m.insert(
        format!("{prefix}.biases"),
        TensorSpec {
            dtype: Dtype::BF16,
            shape: vec![out_features as u64, (in_features / 64) as u64],
        },
    );
}

fn add_bf16(m: &mut BTreeMap<String, TensorSpec>, name: String, shape: Vec<usize>) {
    m.insert(
        name,
        TensorSpec {
            dtype: Dtype::BF16,
            shape: shape.into_iter().map(|d| d as u64).collect(),
        },
    );
}

fn add_f32(m: &mut BTreeMap<String, TensorSpec>, name: String, shape: Vec<usize>) {
    m.insert(
        name,
        TensorSpec {
            dtype: Dtype::F32,
            shape: shape.into_iter().map(|d| d as u64).collect(),
        },
    );
}

/// Builds the exact expected `(tensor_name -> TensorSpec)` table for `model.safetensors`.
pub fn expected_main_tensors(cfg: &Qwen3TtsConfig) -> BTreeMap<String, TensorSpec> {
    let mut m = BTreeMap::new();
    let tc = &cfg.talker_config;
    let cp = &tc.code_predictor_config;

    let d = tc.hidden_size;
    let inter = tc.intermediate_size;
    let q_dim = tc.num_attention_heads * tc.head_dim;
    let kv_dim = tc.num_key_value_heads * tc.head_dim;

    // Embeddings & text projection
    add_bf16(
        &mut m,
        TEXT_EMBEDDING_KEY.into(),
        vec![tc.text_vocab_size, tc.text_hidden_size],
    );
    add_bf16(
        &mut m,
        "talker.model.codec_embedding.weight".into(),
        vec![tc.vocab_size, d],
    );
    add_q8(
        &mut m,
        "talker.text_projection.linear_fc1",
        tc.text_hidden_size,
        tc.text_hidden_size,
    );
    add_bf16(
        &mut m,
        "talker.text_projection.linear_fc1.bias".into(),
        vec![tc.text_hidden_size],
    );
    add_q8(
        &mut m,
        "talker.text_projection.linear_fc2",
        d,
        tc.text_hidden_size,
    );
    add_bf16(
        &mut m,
        "talker.text_projection.linear_fc2.bias".into(),
        vec![d],
    );

    // Talker layers
    for i in 0..tc.num_hidden_layers {
        let p = format!("talker.model.layers.{i}");
        add_bf16(&mut m, format!("{p}.input_layernorm.weight"), vec![d]);
        add_bf16(
            &mut m,
            format!("{p}.post_attention_layernorm.weight"),
            vec![d],
        );
        add_q8(&mut m, &format!("{p}.self_attn.q_proj"), q_dim, d);
        add_q8(&mut m, &format!("{p}.self_attn.k_proj"), kv_dim, d);
        add_q8(&mut m, &format!("{p}.self_attn.v_proj"), kv_dim, d);
        add_q8(&mut m, &format!("{p}.self_attn.o_proj"), d, q_dim);
        add_bf16(
            &mut m,
            format!("{p}.self_attn.q_norm.weight"),
            vec![tc.head_dim],
        );
        add_bf16(
            &mut m,
            format!("{p}.self_attn.k_norm.weight"),
            vec![tc.head_dim],
        );
        add_q8(&mut m, &format!("{p}.mlp.gate_proj"), inter, d);
        add_q8(&mut m, &format!("{p}.mlp.up_proj"), inter, d);
        add_q8(&mut m, &format!("{p}.mlp.down_proj"), d, inter);
    }
    add_bf16(&mut m, "talker.model.norm.weight".into(), vec![d]);
    add_q8(&mut m, "talker.codec_head", tc.vocab_size, d);

    // Code Predictor (`1.7B` has `d = 2048 != cp_d = 1024`, so codec embeddings live in Talker
    // dim `d` and `small_to_mtp_projection` maps `d -> cp_d`!).
    let cp_d = cp.hidden_size;
    let cp_inter = cp.intermediate_size;
    let cp_q = cp.num_attention_heads * cp.head_dim;
    let cp_kv = cp.num_key_value_heads * cp.head_dim;

    if d != cp_d {
        add_q8(
            &mut m,
            "talker.code_predictor.small_to_mtp_projection",
            cp_d,
            d,
        );
        add_bf16(
            &mut m,
            "talker.code_predictor.small_to_mtp_projection.bias".into(),
            vec![cp_d],
        );
    }

    for i in 0..cp.num_steps() {
        add_bf16(
            &mut m,
            format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
            vec![cp.vocab_size, d],
        );
        add_q8(
            &mut m,
            &format!("talker.code_predictor.lm_head.{i}"),
            cp.vocab_size,
            cp_d,
        );
    }
    for i in 0..cp.num_hidden_layers {
        let p = format!("talker.code_predictor.model.layers.{i}");
        add_bf16(&mut m, format!("{p}.input_layernorm.weight"), vec![cp_d]);
        add_bf16(
            &mut m,
            format!("{p}.post_attention_layernorm.weight"),
            vec![cp_d],
        );
        add_q8(&mut m, &format!("{p}.self_attn.q_proj"), cp_q, cp_d);
        add_q8(&mut m, &format!("{p}.self_attn.k_proj"), cp_kv, cp_d);
        add_q8(&mut m, &format!("{p}.self_attn.v_proj"), cp_kv, cp_d);
        add_q8(&mut m, &format!("{p}.self_attn.o_proj"), cp_d, cp_q);
        add_bf16(
            &mut m,
            format!("{p}.self_attn.q_norm.weight"),
            vec![cp.head_dim],
        );
        add_bf16(
            &mut m,
            format!("{p}.self_attn.k_norm.weight"),
            vec![cp.head_dim],
        );
        add_q8(&mut m, &format!("{p}.mlp.gate_proj"), cp_inter, cp_d);
        add_q8(&mut m, &format!("{p}.mlp.up_proj"), cp_inter, cp_d);
        add_q8(&mut m, &format!("{p}.mlp.down_proj"), cp_d, cp_inter);
    }
    add_bf16(
        &mut m,
        "talker.code_predictor.model.norm.weight".into(),
        vec![cp_d],
    );

    m
}

/// Builds the exact expected `(tensor_name -> TensorSpec)` table for all `decoder.*` tensors in
/// `speech_tokenizer/model.safetensors`.
pub fn expected_decoder_tensors(cfg: &SpeechTokenizerConfig) -> BTreeMap<String, TensorSpec> {
    let mut m = BTreeMap::new();
    let dc = &cfg.decoder_config;
    let cb_dim = dc.codebook_embed_dim(); // 256
    let vq_dim = dc.vector_quantization_hidden_dimension; // 512
    let lat = dc.latent_dim; // 1024
    let cb_sz = dc.codebook_size; // 2048

    // SplitRVQ
    add_f32(
        &mut m,
        "decoder.quantizer.rvq_first.input_proj.weight".into(),
        vec![cb_dim, vq_dim, 1],
    );
    add_f32(
        &mut m,
        "decoder.quantizer.rvq_first.output_proj.weight".into(),
        vec![vq_dim, cb_dim, 1],
    );
    add_f32(
        &mut m,
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage".into(),
        vec![cb_sz],
    );
    add_f32(
        &mut m,
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum".into(),
        vec![cb_sz, cb_dim],
    );

    add_f32(
        &mut m,
        "decoder.quantizer.rvq_rest.input_proj.weight".into(),
        vec![cb_dim, vq_dim, 1],
    );
    add_f32(
        &mut m,
        "decoder.quantizer.rvq_rest.output_proj.weight".into(),
        vec![vq_dim, cb_dim, 1],
    );
    for i in 0..(dc.num_quantizers - dc.num_semantic_quantizers) {
        add_f32(
            &mut m,
            format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage"),
            vec![cb_sz],
        );
        add_f32(
            &mut m,
            format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum"),
            vec![cb_sz, cb_dim],
        );
    }

    // pre_conv
    add_f32(
        &mut m,
        "decoder.pre_conv.conv.weight".into(),
        vec![lat, vq_dim, 3],
    );
    add_f32(&mut m, "decoder.pre_conv.conv.bias".into(), vec![lat]);

    // pre_transformer
    let pt_d = dc.hidden_size; // 512
    let pt_inter = dc.intermediate_size; // 1024
    let pt_q = dc.num_attention_heads * dc.head_dim; // 1024
    let pt_kv = dc.num_key_value_heads * dc.head_dim; // 1024

    add_f32(
        &mut m,
        "decoder.pre_transformer.input_proj.weight".into(),
        vec![pt_d, lat],
    );
    add_f32(
        &mut m,
        "decoder.pre_transformer.input_proj.bias".into(),
        vec![pt_d],
    );
    for i in 0..dc.num_hidden_layers {
        let p = format!("decoder.pre_transformer.layers.{i}");
        add_f32(&mut m, format!("{p}.input_layernorm.weight"), vec![pt_d]);
        add_f32(
            &mut m,
            format!("{p}.post_attention_layernorm.weight"),
            vec![pt_d],
        );
        add_f32(
            &mut m,
            format!("{p}.self_attn.q_proj.weight"),
            vec![pt_q, pt_d],
        );
        add_f32(
            &mut m,
            format!("{p}.self_attn.k_proj.weight"),
            vec![pt_kv, pt_d],
        );
        add_f32(
            &mut m,
            format!("{p}.self_attn.v_proj.weight"),
            vec![pt_kv, pt_d],
        );
        add_f32(
            &mut m,
            format!("{p}.self_attn.o_proj.weight"),
            vec![pt_d, pt_q],
        );
        add_f32(
            &mut m,
            format!("{p}.self_attn_layer_scale.scale"),
            vec![pt_d],
        );
        add_f32(
            &mut m,
            format!("{p}.mlp.gate_proj.weight"),
            vec![pt_inter, pt_d],
        );
        add_f32(
            &mut m,
            format!("{p}.mlp.up_proj.weight"),
            vec![pt_inter, pt_d],
        );
        add_f32(
            &mut m,
            format!("{p}.mlp.down_proj.weight"),
            vec![pt_d, pt_inter],
        );
        add_f32(&mut m, format!("{p}.mlp_layer_scale.scale"), vec![pt_d]);
    }
    add_f32(
        &mut m,
        "decoder.pre_transformer.norm.weight".into(),
        vec![pt_d],
    );
    add_f32(
        &mut m,
        "decoder.pre_transformer.output_proj.weight".into(),
        vec![lat, pt_d],
    );
    add_f32(
        &mut m,
        "decoder.pre_transformer.output_proj.bias".into(),
        vec![lat],
    );

    // upsample stages (ConvTranspose1d + ConvNeXtBlock)
    for (i, &r) in dc.upsampling_ratios.iter().enumerate() {
        let p = format!("decoder.upsample.{i}");
        add_f32(&mut m, format!("{p}.0.conv.weight"), vec![lat, lat, r]);
        add_f32(&mut m, format!("{p}.0.conv.bias"), vec![lat]);
        add_f32(&mut m, format!("{p}.1.dwconv.conv.weight"), vec![lat, 1, 7]);
        add_f32(&mut m, format!("{p}.1.dwconv.conv.bias"), vec![lat]);
        add_f32(&mut m, format!("{p}.1.norm.weight"), vec![lat]);
        add_f32(&mut m, format!("{p}.1.norm.bias"), vec![lat]);
        add_f32(&mut m, format!("{p}.1.pwconv1.weight"), vec![4 * lat, lat]);
        add_f32(&mut m, format!("{p}.1.pwconv1.bias"), vec![4 * lat]);
        add_f32(&mut m, format!("{p}.1.pwconv2.weight"), vec![lat, 4 * lat]);
        add_f32(&mut m, format!("{p}.1.pwconv2.bias"), vec![lat]);
        add_f32(&mut m, format!("{p}.1.gamma"), vec![lat]);
    }

    // BigVGAN / SnakeBeta decoder
    let dec_dim = dc.decoder_dim; // 1536
    add_f32(
        &mut m,
        "decoder.decoder.0.conv.weight".into(),
        vec![dec_dim, lat, 7],
    );
    add_f32(&mut m, "decoder.decoder.0.conv.bias".into(), vec![dec_dim]);

    let mut cur_c = dec_dim;
    for (idx, &rate) in dc.upsample_rates.iter().enumerate() {
        let next_c = cur_c / 2;
        let b = format!("decoder.decoder.{}.block", idx + 1);
        add_f32(&mut m, format!("{b}.0.alpha"), vec![cur_c]);
        add_f32(&mut m, format!("{b}.0.beta"), vec![cur_c]);
        add_f32(
            &mut m,
            format!("{b}.1.conv.weight"),
            vec![cur_c, next_c, 2 * rate],
        );
        add_f32(&mut m, format!("{b}.1.conv.bias"), vec![next_c]);
        for u in 2..=4 {
            add_f32(&mut m, format!("{b}.{u}.act1.alpha"), vec![next_c]);
            add_f32(&mut m, format!("{b}.{u}.act1.beta"), vec![next_c]);
            add_f32(&mut m, format!("{b}.{u}.act2.alpha"), vec![next_c]);
            add_f32(&mut m, format!("{b}.{u}.act2.beta"), vec![next_c]);
            add_f32(
                &mut m,
                format!("{b}.{u}.conv1.conv.weight"),
                vec![next_c, next_c, 7],
            );
            add_f32(&mut m, format!("{b}.{u}.conv1.conv.bias"), vec![next_c]);
            add_f32(
                &mut m,
                format!("{b}.{u}.conv2.conv.weight"),
                vec![next_c, next_c, 1],
            );
            add_f32(&mut m, format!("{b}.{u}.conv2.conv.bias"), vec![next_c]);
        }
        cur_c = next_c;
    }

    add_f32(&mut m, "decoder.decoder.5.alpha".into(), vec![cur_c]);
    add_f32(&mut m, "decoder.decoder.5.beta".into(), vec![cur_c]);
    add_f32(
        &mut m,
        "decoder.decoder.6.conv.weight".into(),
        vec![1, cur_c, 7],
    );
    add_f32(&mut m, "decoder.decoder.6.conv.bias".into(), vec![1]);

    m
}

fn check_entry(name: &str, entry: &TensorEntry, spec: &TensorSpec) -> Result<()> {
    if entry.dtype != Some(spec.dtype) {
        return Err(Qwen3TtsError::Admission(format!(
            "tensor `{name}` dtype mismatch: expected {:?}, got {:?} (`{}`)",
            spec.dtype, entry.dtype, entry.dtype_raw
        )));
    }
    if entry.shape != spec.shape {
        return Err(Qwen3TtsError::Admission(format!(
            "tensor `{name}` shape mismatch: expected {:?}, got {:?}",
            spec.shape, entry.shape
        )));
    }
    Ok(())
}

fn shard_map(shard: &Shard) -> BTreeMap<&str, &TensorEntry> {
    shard
        .tensors()
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect()
}

/// Performs header-only admission of a `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` snapshot directory.
///
/// Validates both `model.safetensors` (`900` tensors) and `speech_tokenizer/model.safetensors`
/// (`271` `decoder.*` tensors, ignoring `encoder.*`), plus tokenizer assets, without reading
/// weight payloads into RAM.
pub fn admit_qwen3_tts_dir(dir: &Path) -> Result<Qwen3TtsAdmission> {
    let config_path = dir.join(MAIN_CONFIG_FILENAME);
    let main_model_path = dir.join(MAIN_MODEL_FILENAME);
    let st_dir = dir.join(SPEECH_TOKENIZER_DIR);
    let st_config_path = st_dir.join(MAIN_CONFIG_FILENAME);
    let st_model_path = st_dir.join(MAIN_MODEL_FILENAME);
    let vocab_path = dir.join("vocab.json");
    let merges_path = dir.join("merges.txt");
    let tokenizer_config_path = dir.join("tokenizer_config.json");

    for (label, p) in [
        ("config.json", &config_path),
        ("model.safetensors", &main_model_path),
        ("speech_tokenizer/config.json", &st_config_path),
        ("speech_tokenizer/model.safetensors", &st_model_path),
        ("vocab.json", &vocab_path),
        ("merges.txt", &merges_path),
        ("tokenizer_config.json", &tokenizer_config_path),
    ] {
        if !p.is_file() {
            return Err(Qwen3TtsError::Admission(format!(
                "missing required snapshot file `{label}` at {}",
                p.display()
            )));
        }
    }

    let config = Qwen3TtsConfig::from_file(&config_path)?;
    let speech_tokenizer_config = SpeechTokenizerConfig::from_file(&st_config_path)?;

    // 1. Header-only validation of model.safetensors
    let main_shard = Shard::open(&main_model_path)?;
    let main_index = shard_map(&main_shard);
    let expected_main = expected_main_tensors(&config);

    let mut main_tensor_count = 0usize;
    let mut quantized_linear_count = 0usize;
    let mut text_embedding_mmap_bytes = 0u64;
    let mut talker_gpu_weight_bytes = 0u64;

    for (name, spec) in &expected_main {
        let entry = main_index.get(name.as_str()).copied().ok_or_else(|| {
            Qwen3TtsError::Admission(format!("missing tensor `{name}` in model.safetensors"))
        })?;
        check_entry(name, entry, spec)?;
        main_tensor_count += 1;
        if name.ends_with(".scales") {
            quantized_linear_count += 1;
        }
        let nbytes = entry.len();
        if name == TEXT_EMBEDDING_KEY {
            text_embedding_mmap_bytes = nbytes;
        } else {
            talker_gpu_weight_bytes += nbytes;
        }
    }

    let mut speaker_encoder_count = 0usize;
    let mut speaker_encoder_bytes = 0u64;
    for entry in main_shard.tensors() {
        let name = entry.name.as_str();
        if name.starts_with("speaker_encoder.") {
            speaker_encoder_count += 1;
            speaker_encoder_bytes += entry.len();
        } else if !expected_main.contains_key(name) {
            return Err(Qwen3TtsError::Admission(format!(
                "unexpected tensor `{name}` in model.safetensors"
            )));
        }
    }
    let has_speaker_encoder = speaker_encoder_count > 0;
    if config.is_base() && !has_speaker_encoder {
        return Err(Qwen3TtsError::Admission(
            "Base checkpoint missing `speaker_encoder.*` weights in model.safetensors".into(),
        ));
    }
    let actual_main_count = main_shard.tensors().len();
    if actual_main_count != expected_main.len() + speaker_encoder_count {
        return Err(Qwen3TtsError::Admission(format!(
            "unexpected tensor count in model.safetensors: expected {}, found {actual_main_count}",
            expected_main.len() + speaker_encoder_count
        )));
    }

    // 2. Header-only validation of speech_tokenizer/model.safetensors (decoder.* only!)
    let st_shard = Shard::open(&st_model_path)?;
    let st_index = shard_map(&st_shard);
    let expected_dec = expected_decoder_tensors(&speech_tokenizer_config);

    let mut decoder_tensor_count = 0usize;
    let mut vocoder_heavy_elements = 0u64;
    let mut vocoder_f32_elements = 0u64;
    let mut vocoder_raw_bytes = 0u64;

    for (name, spec) in &expected_dec {
        let entry = st_index.get(name.as_str()).copied().ok_or_else(|| {
            Qwen3TtsError::Admission(format!(
                "missing decoder tensor `{name}` in speech_tokenizer/model.safetensors"
            ))
        })?;
        check_entry(name, entry, spec)?;
        decoder_tensor_count += 1;
        if !is_unused_decoder_tensor(name) {
            let elems: u64 = entry.shape.iter().product();
            vocoder_raw_bytes += entry.len();
            if is_vocoder_heavy_tensor(name) {
                vocoder_heavy_elements += elems;
            } else {
                vocoder_f32_elements += elems;
            }
        }
    }

    let mut skipped_encoder_tensor_count = 0usize;
    let mut actual_decoder_count = 0usize;
    for entry in st_shard.tensors() {
        let name = entry.name.as_str();
        if name.starts_with("decoder.") {
            actual_decoder_count += 1;
            if !expected_dec.contains_key(name) {
                return Err(Qwen3TtsError::Admission(format!(
                    "unexpected decoder tensor `{name}` in speech_tokenizer/model.safetensors"
                )));
            }
        } else if name.starts_with("encoder.") {
            skipped_encoder_tensor_count += 1;
        } else {
            return Err(Qwen3TtsError::Admission(format!(
                "unexpected top-level tensor `{name}` in speech_tokenizer/model.safetensors"
            )));
        }
    }
    if actual_decoder_count != expected_dec.len() {
        return Err(Qwen3TtsError::Admission(format!(
            "decoder tensor count mismatch: expected {}, found {actual_decoder_count}",
            expected_dec.len()
        )));
    }

    Ok(Qwen3TtsAdmission {
        root_dir: dir.to_path_buf(),
        main_model_path,
        speech_tokenizer_model_path: st_model_path,
        vocab_path,
        merges_path,
        tokenizer_config_path,
        config,
        speech_tokenizer_config,
        main_tensor_count,
        quantized_linear_count,
        decoder_tensor_count,
        skipped_encoder_tensor_count,
        text_embedding_mmap_bytes,
        talker_gpu_weight_bytes,
        vocoder_heavy_elements,
        vocoder_f32_elements,
        vocoder_raw_bytes,
        has_speaker_encoder,
        speaker_encoder_bytes,
    })
}
