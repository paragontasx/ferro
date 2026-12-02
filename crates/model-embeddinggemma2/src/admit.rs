//! Header-only safetensors admission for EmbeddingGemma 2 packs.
//!
//! Supports both MLX 8-bit group-64 affine packs (`mlx-community/embeddinggemma-2-8bit`) and
//! official BF16 checkpoints (`google/embeddinggemma-2`, with optional leading `model.` prefix).

use std::collections::HashSet;
use std::path::Path;

use safetensors_mmap::{Dtype, Pack, TensorId};

use crate::config::{Eg2Config, PoolingConfig, TextConfig};
use crate::error::{Eg2Error, Result};

/// Admission options controlling which towers are admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmitOptions {
    /// Skip `vision_tower.*` and `embed_vision.*` tensors (default `true` for text-only serving).
    pub disable_vision: bool,
    /// Skip `audio_tower.*` and `embed_audio.*` tensors (default `true` for text-only serving).
    pub disable_audio: bool,
}

impl Default for AdmitOptions {
    fn default() -> Self {
        Self::text_only()
    }
}

impl AdmitOptions {
    /// Text-only mode (`--disable-vision --disable-audio`): admits only `language_model.*`.
    pub const fn text_only() -> Self {
        AdmitOptions {
            disable_vision: true,
            disable_audio: true,
        }
    }

    /// Full multimodal admission (checks presence of vision and audio towers too).
    pub const fn full() -> Self {
        AdmitOptions {
            disable_vision: false,
            disable_audio: false,
        }
    }
}

/// Overall verdict of pack admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitStatus {
    Admitted,
}

impl std::fmt::Display for AdmitStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdmitStatus::Admitted => f.write_str("ADMITTED"),
        }
    }
}

/// Weight storage format detected for `language_model.*` linear/embedding modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    /// MLX 8-bit group-64 affine (`weight` U32 `[out, in/4]`, `scales`/`biases` BF16|F32 `[out, in/64]`).
    Q8G64,
    /// Unquantized floating-point weights (`BF16`, `F16`, or `F32` `[out, in]`).
    Bf16,
}

/// Result of header-only admission for an EmbeddingGemma 2 directory.
#[derive(Clone, Debug)]
pub struct AdmitReport {
    pub status: AdmitStatus,
    pub config: Eg2Config,
    pub pooling: Option<PoolingConfig>,
    pub options: AdmitOptions,
    pub weight_format: WeightFormat,
    /// `true` if safetensors tensor names carried a leading `model.` prefix that was stripped.
    pub stripped_model_prefix: bool,
    /// Total tensors present across all shards in the pack (`1,816` for EG2-8bit).
    pub total_tensors: usize,
    /// Number of tensors admitted for loading (`851` for text-only EG2-8bit).
    pub admitted_tensors: usize,
    /// Number of `language_model.*` tensors validated.
    pub text_tensors: usize,
    /// Number of `vision_tower.*` / `embed_vision.*` tensors present in the pack.
    pub vision_tensors: usize,
    /// Number of `audio_tower.*` / `embed_audio.*` tensors present in the pack.
    pub audio_tensors: usize,
    /// Number of quantized (Q8G64) linear/embedding modules in `language_model`.
    pub quantized_modules: usize,
    /// Number of dense (BF16/F16/F32) linear/embedding modules in `language_model`.
    pub dense_modules: usize,
    /// Raw byte size of all `language_model.*` tensors.
    pub text_weight_bytes: u64,
    /// Raw byte size of vision tensors in the pack.
    pub vision_weight_bytes: u64,
    /// Raw byte size of audio tensors in the pack.
    pub audio_weight_bytes: u64,
    /// Total raw byte size across all tensors in the pack.
    pub total_pack_bytes: u64,
    /// Device tensor IDs admitted for loading (text tensors, plus vision/audio if enabled).
    pub admitted_tensor_ids: Vec<TensorId>,
    /// Text-only tensor IDs (excluding `layer_scalar` host scalars is handled in `bill`).
    pub text_tensor_ids: Vec<TensorId>,
}

/// Strips an optional leading `"model."` prefix from a safetensors tensor name.
pub fn strip_model_prefix(name: &str) -> (&str, bool) {
    match name.strip_prefix("model.") {
        Some(rest) => (rest, true),
        None => (name, false),
    }
}

/// Resolves a canonical `language_model.*` tensor name in `pack`, trying both bare and `model.`-prefixed keys.
pub(crate) fn resolve_tensor(
    pack: &Pack,
    canonical: &str,
    has_model_prefix: bool,
) -> Option<TensorId> {
    if has_model_prefix {
        let prefixed = format!("model.{canonical}");
        pack.find(&prefixed).or_else(|| pack.find(canonical))
    } else {
        pack.find(canonical)
            .or_else(|| pack.find(&format!("model.{canonical}")))
    }
}

fn tensor_bytes(pack: &Pack, id: TensorId) -> u64 {
    let e = pack.entry(id);
    e.end - e.begin
}

fn is_float_dtype(dt: Option<Dtype>) -> bool {
    matches!(dt, Some(Dtype::BF16 | Dtype::F16 | Dtype::F32))
}

fn is_scale_dtype(dt: Option<Dtype>) -> bool {
    matches!(dt, Some(Dtype::BF16 | Dtype::F32))
}

fn fmt_dtype(dt: Option<Dtype>, raw: &str) -> &str {
    match dt {
        Some(d) => d.name(),
        None => raw,
    }
}

/// Header-only admission of an EmbeddingGemma 2 pack directory.
pub fn admit_dir(dir: &Path, options: AdmitOptions) -> Result<AdmitReport> {
    let config = Eg2Config::from_dir(dir)?;
    let pooling = PoolingConfig::from_dir_optional(dir)?;
    if let Some(ref p) = pooling
        && p.embedding_dimension != config.text_config.embedding_dim
    {
        return Err(Eg2Error::Admit(format!(
            "1_Pooling/config.json embedding_dimension ({}) != text_config.embedding_dim ({})",
            p.embedding_dimension, config.text_config.embedding_dim
        )));
    }
    let pack = Pack::open(dir)?;
    admit_pack(&config, pooling, &pack, options)
}

/// Header-only admission given an already-parsed [`Eg2Config`] and opened [`Pack`].
pub fn admit_pack(
    config: &Eg2Config,
    pooling: Option<PoolingConfig>,
    pack: &Pack,
    options: AdmitOptions,
) -> Result<AdmitReport> {
    let tc = &config.text_config;

    // Detect whether tensor keys carry a leading `model.` prefix.
    let mut stripped_model_prefix = false;
    let mut vision_ids = Vec::new();
    let mut audio_ids = Vec::new();
    let mut text_key_set = HashSet::new();
    let mut total_pack_bytes = 0u64;
    let mut vision_weight_bytes = 0u64;
    let mut audio_weight_bytes = 0u64;

    for id in pack.ids() {
        let entry = pack.entry(id);
        let bytes = entry.end - entry.begin;
        total_pack_bytes += bytes;
        let (norm_name, stripped) = strip_model_prefix(&entry.name);
        if stripped {
            stripped_model_prefix = true;
        }
        if norm_name.starts_with("language_model.") {
            if !text_key_set.insert(norm_name.to_string()) {
                return Err(Eg2Error::Admit(format!(
                    "duplicate normalized tensor `{norm_name}` after stripping `model.` prefix"
                )));
            }
        } else if norm_name.starts_with("vision_tower.") || norm_name.starts_with("embed_vision.") {
            vision_ids.push(id);
            vision_weight_bytes += bytes;
        } else if norm_name.starts_with("audio_tower.") || norm_name.starts_with("embed_audio.") {
            audio_ids.push(id);
            audio_weight_bytes += bytes;
        } else {
            return Err(Eg2Error::Admit(format!(
                "unexpected tensor `{}` outside language_model/vision/audio towers",
                entry.name
            )));
        }
    }

    if !options.disable_vision && vision_ids.is_empty() {
        return Err(Eg2Error::Admit(
            "vision enabled but pack contains no vision_tower/embed_vision tensors".into(),
        ));
    }
    if !options.disable_audio && audio_ids.is_empty() {
        return Err(Eg2Error::Admit(
            "audio enabled but pack contains no audio_tower/embed_audio tensors".into(),
        ));
    }

    let mut state = TextAdmitState {
        pack,
        expected_quant: config.quantization.is_some(),
        stripped_model_prefix,
        seen_text: HashSet::new(),
        text_tensor_ids: Vec::new(),
        text_weight_bytes: 0,
        quantized_modules: 0,
        dense_modules: 0,
    };

    // 1. Embeddings, PLE projection, final norm, and embedding_projection.
    state.check_linear_or_embed("language_model.embed_tokens", tc.vocab_size, tc.hidden_size)?;
    state.check_linear_or_embed(
        "language_model.ple.per_layer_model_projection",
        tc.num_hidden_layers * tc.hidden_size_per_layer_input,
        tc.hidden_size,
    )?;
    state.check_1d_norm(
        "language_model.ple.per_layer_projection_norm.weight",
        tc.hidden_size_per_layer_input,
    )?;
    state.check_1d_norm("language_model.norm.weight", tc.hidden_size)?;
    state.check_linear_or_embed(
        "language_model.embedding_projection",
        tc.embedding_dim,
        tc.hidden_size,
    )?;

    // 2. Per-layer weights (`0..num_hidden_layers`).
    for i in 0..tc.num_hidden_layers as usize {
        state.check_layer(tc, i)?;
    }

    // 3. Reject any unconsumed `language_model.*` tensors so no silent drift can slip in.
    for key in &text_key_set {
        if !state.seen_text.contains(key) {
            return Err(Eg2Error::Admit(format!(
                "unexpected tensor `{key}` in language_model"
            )));
        }
    }

    let mut admitted_tensor_ids = state.text_tensor_ids.clone();
    if !options.disable_vision {
        admitted_tensor_ids.extend_from_slice(&vision_ids);
    }
    if !options.disable_audio {
        admitted_tensor_ids.extend_from_slice(&audio_ids);
    }

    let weight_format = if state.expected_quant {
        WeightFormat::Q8G64
    } else {
        WeightFormat::Bf16
    };

    Ok(AdmitReport {
        status: AdmitStatus::Admitted,
        config: config.clone(),
        pooling,
        options,
        weight_format,
        stripped_model_prefix,
        total_tensors: pack.len(),
        admitted_tensors: admitted_tensor_ids.len(),
        text_tensors: state.text_tensor_ids.len(),
        vision_tensors: vision_ids.len(),
        audio_tensors: audio_ids.len(),
        quantized_modules: state.quantized_modules,
        dense_modules: state.dense_modules,
        text_weight_bytes: state.text_weight_bytes,
        vision_weight_bytes,
        audio_weight_bytes,
        total_pack_bytes,
        admitted_tensor_ids,
        text_tensor_ids: state.text_tensor_ids,
    })
}

struct TextAdmitState<'a> {
    pack: &'a Pack,
    expected_quant: bool,
    stripped_model_prefix: bool,
    seen_text: HashSet<String>,
    text_tensor_ids: Vec<TensorId>,
    text_weight_bytes: u64,
    quantized_modules: usize,
    dense_modules: usize,
}

impl TextAdmitState<'_> {
    fn check_1d_norm(&mut self, canonical: &str, expected_len: u32) -> Result<()> {
        let id = resolve_tensor(self.pack, canonical, self.stripped_model_prefix)
            .ok_or_else(|| Eg2Error::Admit(format!("missing required tensor `{canonical}`")))?;
        let e = self.pack.entry(id);
        if !is_float_dtype(e.dtype) {
            return Err(Eg2Error::Admit(format!(
                "`{canonical}` has dtype {}, expected BF16/F16/F32",
                fmt_dtype(e.dtype, &e.dtype_raw)
            )));
        }
        if e.shape != [u64::from(expected_len)] {
            return Err(Eg2Error::Admit(format!(
                "`{canonical}` has shape {:?}, expected [{expected_len}]",
                e.shape
            )));
        }
        self.seen_text.insert(canonical.to_string());
        self.text_tensor_ids.push(id);
        self.text_weight_bytes += tensor_bytes(self.pack, id);
        Ok(())
    }

    fn check_scalar(&mut self, canonical: &str) -> Result<()> {
        let id = resolve_tensor(self.pack, canonical, self.stripped_model_prefix)
            .ok_or_else(|| Eg2Error::Admit(format!("missing required tensor `{canonical}`")))?;
        let e = self.pack.entry(id);
        if !is_float_dtype(e.dtype) {
            return Err(Eg2Error::Admit(format!(
                "`{canonical}` has dtype {}, expected BF16/F16/F32",
                fmt_dtype(e.dtype, &e.dtype_raw)
            )));
        }
        if e.shape != [1] && !e.shape.is_empty() {
            return Err(Eg2Error::Admit(format!(
                "`{canonical}` has shape {:?}, expected [1] or []",
                e.shape
            )));
        }
        self.seen_text.insert(canonical.to_string());
        self.text_tensor_ids.push(id);
        self.text_weight_bytes += tensor_bytes(self.pack, id);
        Ok(())
    }

    fn check_linear_or_embed(
        &mut self,
        prefix: &str,
        out_features: u32,
        in_features: u32,
    ) -> Result<()> {
        let w_name = format!("{prefix}.weight");
        let w_id = resolve_tensor(self.pack, &w_name, self.stripped_model_prefix)
            .ok_or_else(|| Eg2Error::Admit(format!("missing required tensor `{w_name}`")))?;
        let w_entry = self.pack.entry(w_id);
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");
        let s_opt = resolve_tensor(self.pack, &s_name, self.stripped_model_prefix);
        let b_opt = resolve_tensor(self.pack, &b_name, self.stripped_model_prefix);

        match (self.expected_quant, w_entry.dtype, s_opt, b_opt) {
            (true, Some(Dtype::U32), Some(s_id), Some(b_id)) => {
                if !in_features.is_multiple_of(ops::Q8_G64_GROUP_SIZE) {
                    return Err(Eg2Error::Admit(format!(
                        "`{prefix}` in_features {in_features} is not divisible by 64 for Q8G64"
                    )));
                }
                let want_w = [u64::from(out_features), u64::from(in_features / 4)];
                let want_g = [
                    u64::from(out_features),
                    u64::from(in_features / ops::Q8_G64_GROUP_SIZE),
                ];
                if w_entry.shape != want_w {
                    return Err(Eg2Error::Admit(format!(
                        "`{w_name}` has shape {:?}, expected {want_w:?}",
                        w_entry.shape
                    )));
                }
                let s_entry = self.pack.entry(s_id);
                if !is_scale_dtype(s_entry.dtype) || s_entry.shape != want_g {
                    return Err(Eg2Error::Admit(format!(
                        "`{s_name}` has dtype {} shape {:?}, expected BF16|F32 {want_g:?}",
                        fmt_dtype(s_entry.dtype, &s_entry.dtype_raw),
                        s_entry.shape
                    )));
                }
                let b_entry = self.pack.entry(b_id);
                if !is_scale_dtype(b_entry.dtype) || b_entry.shape != want_g {
                    return Err(Eg2Error::Admit(format!(
                        "`{b_name}` has dtype {} shape {:?}, expected BF16|F32 {want_g:?}",
                        fmt_dtype(b_entry.dtype, &b_entry.dtype_raw),
                        b_entry.shape
                    )));
                }
                self.seen_text.insert(w_name);
                self.seen_text.insert(s_name);
                self.seen_text.insert(b_name);
                self.text_tensor_ids.push(w_id);
                self.text_tensor_ids.push(s_id);
                self.text_tensor_ids.push(b_id);
                self.text_weight_bytes += tensor_bytes(self.pack, w_id)
                    + tensor_bytes(self.pack, s_id)
                    + tensor_bytes(self.pack, b_id);
                self.quantized_modules += 1;
                Ok(())
            }
            (false, dt, None, None) if is_float_dtype(dt) => {
                let want_w = [u64::from(out_features), u64::from(in_features)];
                if w_entry.shape != want_w {
                    return Err(Eg2Error::Admit(format!(
                        "`{w_name}` has shape {:?}, expected {want_w:?}",
                        w_entry.shape
                    )));
                }
                self.seen_text.insert(w_name);
                self.text_tensor_ids.push(w_id);
                self.text_weight_bytes += tensor_bytes(self.pack, w_id);
                self.dense_modules += 1;
                Ok(())
            }
            (true, _, _, _) => Err(Eg2Error::Admit(format!(
                "`{prefix}` expected Q8G64 (U32 weight + BF16/F32 scales & biases), found weight dtype {}",
                fmt_dtype(w_entry.dtype, &w_entry.dtype_raw)
            ))),
            (false, _, s, b) => Err(Eg2Error::Admit(format!(
                "`{prefix}` expected unquantized BF16/F16/F32 weight without scales/biases, found dtype {}, scales={}, biases={}",
                fmt_dtype(w_entry.dtype, &w_entry.dtype_raw),
                s.is_some(),
                b.is_some()
            ))),
        }
    }

    fn check_layer(&mut self, tc: &TextConfig, i: usize) -> Result<()> {
        let hd = tc.layer_head_dim(i);
        let q_dim = tc.layer_q_dim(i);
        let kv_dim = tc.layer_kv_dim(i);
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let ple_d = tc.hidden_size_per_layer_input;

        let base = format!("language_model.layers.{i}");
        self.check_1d_norm(&format!("{base}.input_layernorm.weight"), h)?;
        self.check_1d_norm(&format!("{base}.post_attention_layernorm.weight"), h)?;
        self.check_1d_norm(&format!("{base}.pre_feedforward_layernorm.weight"), h)?;
        self.check_1d_norm(&format!("{base}.post_feedforward_layernorm.weight"), h)?;
        self.check_scalar(&format!("{base}.layer_scalar"))?;

        self.check_linear_or_embed(&format!("{base}.self_attn.q_proj"), q_dim, h)?;
        self.check_linear_or_embed(&format!("{base}.self_attn.k_proj"), kv_dim, h)?;
        self.check_linear_or_embed(&format!("{base}.self_attn.v_proj"), kv_dim, h)?;
        self.check_linear_or_embed(&format!("{base}.self_attn.o_proj"), h, q_dim)?;
        self.check_1d_norm(&format!("{base}.self_attn.q_norm.weight"), hd)?;
        self.check_1d_norm(&format!("{base}.self_attn.k_norm.weight"), hd)?;

        self.check_linear_or_embed(&format!("{base}.mlp.gate_proj"), inter, h)?;
        self.check_linear_or_embed(&format!("{base}.mlp.up_proj"), inter, h)?;
        self.check_linear_or_embed(&format!("{base}.mlp.down_proj"), h, inter)?;

        self.check_linear_or_embed(&format!("{base}.ple_block.per_layer_input_gate"), ple_d, h)?;
        self.check_linear_or_embed(&format!("{base}.ple_block.per_layer_projection"), h, ple_d)?;
        self.check_1d_norm(
            &format!("{base}.ple_block.post_per_layer_input_norm.weight"),
            h,
        )?;
        Ok(())
    }
}
