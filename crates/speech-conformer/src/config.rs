//! Parakeet-TDT-0.6B (v2 & v3) `config.json` parser and validator.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{ConformerError, Result};

/// Default preemphasis coefficient for NeMo / Parakeet-TDT audio preprocessing.
pub const DEFAULT_PREEMPH: f32 = 0.97;

/// Default log zero-guard value (`2^-24`).
pub const DEFAULT_LOG_ZERO_GUARD: f32 = 5.960_464_5e-8; // 2^-24 exact in f32

/// Default per-feature normalization epsilon (`1e-5`).
pub const DEFAULT_NORM_EPS: f32 = 1e-5;

/// Default BatchNorm and LayerNorm epsilon (`1e-5`).
pub const DEFAULT_LAYER_NORM_EPS: f32 = 1e-5;

/// Top-level `config.json` for Parakeet-TDT-0.6B packs (e.g., `parakeet-tdt-0.6b-v2` with
/// `vocab_size = 1024` and `parakeet-tdt-0.6b-v3` with `vocab_size = 8192`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ParakeetConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    pub preprocessor: PreprocessorConfig,
    pub encoder: EncoderConfig,
    pub decoder: DecoderConfig,
    pub joint: JointConfig,
    #[serde(default)]
    pub decoding: Option<DecodingConfig>,
    #[serde(default)]
    pub model_defaults: Option<ModelDefaultsConfig>,
}

fn default_sample_rate() -> u32 {
    16_000
}

fn default_true() -> bool {
    true
}

fn default_subsampling() -> String {
    "dw_striding".to_string()
}

fn default_self_attn_model() -> String {
    "rel_pos".to_string()
}

fn default_conv_norm_type() -> String {
    "batch_norm".to_string()
}

fn default_ff_expansion() -> usize {
    4
}

fn default_subsampling_factor() -> usize {
    8
}

fn default_subsampling_channels() -> usize {
    256
}

fn default_conv_kernel_size() -> usize {
    9
}

fn default_pos_emb_max_len() -> usize {
    5000
}

fn default_max_symbols() -> usize {
    10
}

fn default_durations() -> Vec<usize> {
    vec![0, 1, 2, 3, 4]
}

fn default_activation() -> String {
    "relu".to_string()
}

/// Optional `model_defaults` section carrying fallback TDT durations.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ModelDefaultsConfig {
    #[serde(default)]
    pub enc_hidden: Option<usize>,
    #[serde(default)]
    pub pred_hidden: Option<usize>,
    #[serde(default)]
    pub joint_hidden: Option<usize>,
    #[serde(default)]
    pub tdt_durations: Option<Vec<usize>>,
}

/// Audio-to-mel preprocessor section (`preprocessor`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PreprocessorConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_normalize")]
    pub normalize: String,
    #[serde(default = "default_window_size")]
    pub window_size: f64,
    #[serde(default = "default_window_stride")]
    pub window_stride: f64,
    #[serde(default = "default_window")]
    pub window: String,
    #[serde(default = "default_features")]
    pub features: usize,
    #[serde(default = "default_n_fft")]
    pub n_fft: usize,
    #[serde(default = "default_true")]
    pub log: bool,
    #[serde(default)]
    pub pad_to: usize,
    #[serde(default)]
    pub pad_value: f32,
}

fn default_normalize() -> String {
    "per_feature".to_string()
}
fn default_window_size() -> f64 {
    0.025
}
fn default_window_stride() -> f64 {
    0.01
}
fn default_window() -> String {
    "hann".to_string()
}
fn default_features() -> usize {
    128
}
fn default_n_fft() -> usize {
    512
}

impl PreprocessorConfig {
    /// Window length in samples (`round(window_size * sample_rate)`, `400` at 16 kHz).
    pub fn win_length(&self) -> usize {
        (self.window_size * f64::from(self.sample_rate)).round() as usize
    }

    /// Hop length in samples (`round(window_stride * sample_rate)`, `160` at 16 kHz).
    pub fn hop_length(&self) -> usize {
        (self.window_stride * f64::from(self.sample_rate)).round() as usize
    }
}

/// FastConformer encoder section (`encoder`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EncoderConfig {
    pub feat_in: usize,
    pub n_layers: usize,
    pub d_model: usize,
    #[serde(default)]
    pub use_bias: bool,
    #[serde(default = "default_subsampling")]
    pub subsampling: String,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    #[serde(default = "default_subsampling_channels")]
    pub subsampling_conv_channels: usize,
    #[serde(default = "default_ff_expansion")]
    pub ff_expansion_factor: usize,
    #[serde(default = "default_self_attn_model")]
    pub self_attention_model: String,
    pub n_heads: usize,
    #[serde(default)]
    pub xscaling: bool,
    #[serde(default = "default_true")]
    pub untie_biases: bool,
    #[serde(default = "default_pos_emb_max_len")]
    pub pos_emb_max_len: usize,
    #[serde(default = "default_conv_kernel_size")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_conv_norm_type")]
    pub conv_norm_type: String,
}

impl EncoderConfig {
    /// Attention head dimension (`d_model / n_heads`).
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Feed-forward intermediate width (`d_model * ff_expansion_factor`).
    pub fn ff_dim(&self) -> usize {
        self.d_model * self.ff_expansion_factor
    }

    /// Number of stride-2 stages in `dw_striding` subsampling (`log2(subsampling_factor)` = 3).
    pub fn subsampling_stages(&self) -> usize {
        self.subsampling_factor.trailing_zeros() as usize
    }

    /// Output frequency bins after `dw_striding` subsampling (`128 -> 16` for 8x).
    pub fn subsampled_freq(&self) -> usize {
        subsampling_out_len(self.feat_in, self.subsampling_stages())
    }

    /// Linear input width to `encoder.pre_encode.out` (`subsampling_conv_channels * subsampled_freq` = `4096`).
    pub fn subsampling_out_in_features(&self) -> usize {
        self.subsampling_conv_channels * self.subsampled_freq()
    }
}

/// RNNT / TDT prediction network section (`decoder`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DecoderConfig {
    #[serde(default = "default_true")]
    pub blank_as_pad: bool,
    pub prednet: PredNetConfig,
    pub vocab_size: usize,
}

/// LSTM prediction network hyperparameters (`decoder.prednet`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PredNetConfig {
    pub pred_hidden: usize,
    pub pred_rnn_layers: usize,
}

/// Joint network and SentencePiece vocabulary (`joint`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JointConfig {
    pub jointnet: JointNetConfig,
    #[serde(default)]
    pub num_extra_outputs: usize,
    pub num_classes: usize,
    pub vocabulary: Vec<String>,
}

/// Joint projection dimensions (`joint.jointnet`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JointNetConfig {
    pub joint_hidden: usize,
    #[serde(default = "default_activation")]
    pub activation: String,
    pub encoder_hidden: usize,
    pub pred_hidden: usize,
}

/// TDT decoding configuration (`decoding`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DecodingConfig {
    #[serde(default)]
    pub strategy: String,
    #[serde(default)]
    pub model_type: String,
    #[serde(default = "default_durations")]
    pub durations: Vec<usize>,
    #[serde(default)]
    pub greedy: GreedyConfig,
}

/// Greedy decoding options (`decoding.greedy`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GreedyConfig {
    #[serde(default = "default_max_symbols")]
    pub max_symbols: usize,
}

impl Default for GreedyConfig {
    fn default() -> Self {
        GreedyConfig {
            max_symbols: default_max_symbols(),
        }
    }
}

/// Computes the spatial output length of `stages` stacked `k=3, s=2, p=1` convolutions.
///
/// Each stage applies `floor((L + 2 - 3) / 2) + 1 = floor((L - 1) / 2) + 1` (returning `0` when `L == 0`).
pub fn subsampling_out_len(mut len: usize, stages: usize) -> usize {
    for _ in 0..stages {
        if len == 0 {
            return 0;
        }
        len = (len - 1) / 2 + 1;
    }
    len
}

impl ParakeetConfig {
    /// Loads and validates `config.json` from a model snapshot directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).map_err(|source| ConformerError::Io {
            path: path.clone(),
            source,
        })?;
        let cfg: ParakeetConfig =
            serde_json::from_slice(&bytes).map_err(|source| ConformerError::Json {
                path: path.clone(),
                source,
            })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parses and validates a `config.json` string.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let cfg: ParakeetConfig =
            serde_json::from_str(json).map_err(|e| ConformerError::InvalidConfig(e.to_string()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// SentencePiece vocabulary size (excluding blank; `1024` for v2, `8192` for v3).
    pub fn vocab_size(&self) -> usize {
        self.decoder.vocab_size
    }

    /// Number of rows in `decoder.prediction.embed.weight` (`vocab_size + 1`; `1025` for v2,
    /// `8193` for v3).
    pub fn embed_rows(&self) -> usize {
        self.vocab_size() + 1
    }

    /// Blank token ID (`vocab_size`; `1024` for v2, `8192` for v3).
    pub fn blank_id(&self) -> usize {
        self.vocab_size()
    }

    /// TDT frame-advance durations (`[0, 1, 2, 3, 4]`).
    pub fn durations(&self) -> Vec<usize> {
        if let Some(dec) = &self.decoding
            && !dec.durations.is_empty()
        {
            return dec.durations.clone();
        }
        if let Some(md) = &self.model_defaults
            && let Some(durs) = &md.tdt_durations
            && !durs.is_empty()
        {
            return durs.clone();
        }
        default_durations()
    }

    /// Maximum consecutive zero-duration symbols emitted on a single encoder frame (`10`).
    pub fn max_symbols(&self) -> usize {
        self.decoding
            .as_ref()
            .map(|d| d.greedy.max_symbols)
            .unwrap_or_else(default_max_symbols)
    }

    /// Total joint output logits (`vocab_size + 1 (blank) + durations.len()`; `1030` for v2,
    /// `8198` for v3).
    pub fn joint_output_dim(&self) -> usize {
        self.vocab_size() + 1 + self.durations().len()
    }

    /// Frame step in seconds per encoder output step (`subsampling_factor * hop_length / sample_rate` = `0.08 s`).
    pub fn encoder_frame_sec(&self) -> f64 {
        (self.encoder.subsampling_factor * self.preprocessor.hop_length()) as f64
            / f64::from(self.preprocessor.sample_rate)
    }

    /// Validates architectural invariants required by this FastConformer + TDT implementation.
    pub fn validate(&self) -> Result<()> {
        let err = |msg: String| ConformerError::InvalidConfig(msg);
        if self.preprocessor.sample_rate == 0 {
            return Err(err("preprocessor.sample_rate must be > 0".into()));
        }
        if self.preprocessor.features == 0 || self.preprocessor.n_fft == 0 {
            return Err(err("preprocessor.features and n_fft must be > 0".into()));
        }
        if self.preprocessor.win_length() == 0
            || self.preprocessor.win_length() > self.preprocessor.n_fft
        {
            return Err(err(format!(
                "invalid win_length {} for n_fft {}",
                self.preprocessor.win_length(),
                self.preprocessor.n_fft
            )));
        }
        if self.preprocessor.hop_length() == 0 {
            return Err(err("preprocessor.hop_length must be > 0".into()));
        }
        if self.encoder.feat_in != self.preprocessor.features {
            return Err(err(format!(
                "encoder.feat_in ({}) != preprocessor.features ({})",
                self.encoder.feat_in, self.preprocessor.features
            )));
        }
        if self.encoder.n_layers == 0 || self.encoder.d_model == 0 || self.encoder.n_heads == 0 {
            return Err(err(
                "encoder n_layers, d_model, and n_heads must be > 0".into()
            ));
        }
        if !self.encoder.d_model.is_multiple_of(self.encoder.n_heads) {
            return Err(err(format!(
                "encoder.d_model ({}) not divisible by n_heads ({})",
                self.encoder.d_model, self.encoder.n_heads
            )));
        }
        if !self.encoder.d_model.is_multiple_of(2) {
            return Err(err(format!(
                "encoder.d_model ({}) must be even for sinusoidal RelPositionalEncoding",
                self.encoder.d_model
            )));
        }
        if self.encoder.subsampling != "dw_striding" {
            return Err(err(format!(
                "unsupported encoder.subsampling {:?}; expected \"dw_striding\"",
                self.encoder.subsampling
            )));
        }
        if self.encoder.subsampling_factor != 8 {
            return Err(err(format!(
                "unsupported encoder.subsampling_factor {}; expected 8 (3 stride-2 stages)",
                self.encoder.subsampling_factor
            )));
        }
        if self.encoder.self_attention_model != "rel_pos" {
            return Err(err(format!(
                "unsupported self_attention_model {:?}; expected \"rel_pos\"",
                self.encoder.self_attention_model
            )));
        }
        if self.encoder.conv_kernel_size == 0 || self.encoder.conv_kernel_size.is_multiple_of(2) {
            return Err(err(format!(
                "encoder.conv_kernel_size ({}) must be positive and odd",
                self.encoder.conv_kernel_size
            )));
        }
        if self.encoder.conv_norm_type != "batch_norm" {
            return Err(err(format!(
                "unsupported conv_norm_type {:?}; expected \"batch_norm\"",
                self.encoder.conv_norm_type
            )));
        }
        if self.encoder.use_bias {
            return Err(err("encoder.use_bias=true is not supported".into()));
        }
        if self.encoder.xscaling {
            return Err(err("encoder.xscaling=true is not supported".into()));
        }
        if self.decoder.prednet.pred_rnn_layers == 0 || self.decoder.prednet.pred_hidden == 0 {
            return Err(err(
                "decoder pred_rnn_layers and pred_hidden must be > 0".into()
            ));
        }
        if self.decoder.vocab_size == 0 {
            return Err(err("decoder.vocab_size must be > 0".into()));
        }
        if self.joint.vocabulary.len() != self.decoder.vocab_size {
            return Err(err(format!(
                "joint.vocabulary length ({}) != decoder.vocab_size ({})",
                self.joint.vocabulary.len(),
                self.decoder.vocab_size
            )));
        }
        if self.joint.num_classes != self.decoder.vocab_size {
            return Err(err(format!(
                "joint.num_classes ({}) != decoder.vocab_size ({})",
                self.joint.num_classes, self.decoder.vocab_size
            )));
        }
        if self.joint.jointnet.encoder_hidden != self.encoder.d_model {
            return Err(err(format!(
                "joint.jointnet.encoder_hidden ({}) != encoder.d_model ({})",
                self.joint.jointnet.encoder_hidden, self.encoder.d_model
            )));
        }
        if self.joint.jointnet.pred_hidden != self.decoder.prednet.pred_hidden {
            return Err(err(format!(
                "joint.jointnet.pred_hidden ({}) != decoder.prednet.pred_hidden ({})",
                self.joint.jointnet.pred_hidden, self.decoder.prednet.pred_hidden
            )));
        }
        let durs = self.durations();
        if durs.is_empty() {
            return Err(err("TDT durations must be non-empty".into()));
        }
        if self.joint.num_extra_outputs != 0 && self.joint.num_extra_outputs != durs.len() {
            return Err(err(format!(
                "joint.num_extra_outputs ({}) != durations.len() ({})",
                self.joint.num_extra_outputs,
                durs.len()
            )));
        }
        if self.max_symbols() == 0 {
            return Err(err("decoding.greedy.max_symbols must be >= 1".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsampling_length_matches_oracle() {
        assert_eq!(subsampling_out_len(128, 3), 16);
        assert_eq!(subsampling_out_len(665, 3), 84);
        assert_eq!(subsampling_out_len(223, 3), 28);
        assert_eq!(subsampling_out_len(1, 3), 1);
        assert_eq!(subsampling_out_len(0, 3), 0);
    }

    #[test]
    fn parse_minimal_parakeet_config() {
        let vocab: Vec<String> = (0..16).map(|i| format!("▁t{i}")).collect();
        let json = serde_json::json!({
            "sample_rate": 16000,
            "preprocessor": {
                "sample_rate": 16000,
                "normalize": "per_feature",
                "window_size": 0.025,
                "window_stride": 0.01,
                "window": "hann",
                "features": 128,
                "n_fft": 512,
                "log": true
            },
            "encoder": {
                "feat_in": 128,
                "n_layers": 2,
                "d_model": 64,
                "use_bias": false,
                "subsampling": "dw_striding",
                "subsampling_factor": 8,
                "subsampling_conv_channels": 16,
                "ff_expansion_factor": 4,
                "self_attention_model": "rel_pos",
                "n_heads": 4,
                "xscaling": false,
                "untie_biases": true,
                "pos_emb_max_len": 5000,
                "conv_kernel_size": 9,
                "conv_norm_type": "batch_norm"
            },
            "decoder": {
                "blank_as_pad": true,
                "prednet": {
                    "pred_hidden": 32,
                    "pred_rnn_layers": 2
                },
                "vocab_size": 16
            },
            "joint": {
                "jointnet": {
                    "joint_hidden": 32,
                    "activation": "relu",
                    "encoder_hidden": 64,
                    "pred_hidden": 32
                },
                "num_extra_outputs": 5,
                "num_classes": 16,
                "vocabulary": vocab
            },
            "decoding": {
                "strategy": "greedy_batch",
                "model_type": "tdt",
                "durations": [0, 1, 2, 3, 4],
                "greedy": { "max_symbols": 10 }
            }
        });
        let cfg = ParakeetConfig::from_json_str(&json.to_string()).expect("valid config");
        assert_eq!(cfg.preprocessor.win_length(), 400);
        assert_eq!(cfg.preprocessor.hop_length(), 160);
        assert_eq!(cfg.encoder.head_dim(), 16);
        assert_eq!(cfg.encoder.ff_dim(), 256);
        assert_eq!(cfg.encoder.subsampled_freq(), 16);
        assert_eq!(cfg.encoder.subsampling_out_in_features(), 256);
        assert_eq!(cfg.vocab_size(), 16);
        assert_eq!(cfg.embed_rows(), 17);
        assert_eq!(cfg.blank_id(), 16);
        assert_eq!(cfg.joint_output_dim(), 22);
        assert!((cfg.encoder_frame_sec() - 0.08).abs() < 1e-12);
    }

    #[test]
    fn parse_v2_and_v3_vocab_sizes() {
        for (vocab_size, want_embed, want_joint) in [(1024, 1025, 1030), (8192, 8193, 8198)] {
            let vocab: Vec<String> = (0..vocab_size).map(|i| format!("▁t{i}")).collect();
            let json = serde_json::json!({
                "sample_rate": 16000,
                "preprocessor": { "features": 128, "n_fft": 512 },
                "encoder": {
                    "feat_in": 128, "n_layers": 24, "d_model": 1024, "n_heads": 8,
                    "subsampling": "dw_striding", "subsampling_factor": 8,
                    "subsampling_conv_channels": 256, "ff_expansion_factor": 4,
                    "self_attention_model": "rel_pos", "conv_kernel_size": 9,
                    "conv_norm_type": "batch_norm"
                },
                "decoder": {
                    "blank_as_pad": true,
                    "prednet": { "pred_hidden": 640, "pred_rnn_layers": 2 },
                    "vocab_size": vocab_size
                },
                "joint": {
                    "jointnet": { "joint_hidden": 640, "encoder_hidden": 1024, "pred_hidden": 640 },
                    "num_extra_outputs": 5,
                    "num_classes": vocab_size,
                    "vocabulary": vocab
                }
            });
            let cfg = ParakeetConfig::from_json_str(&json.to_string()).expect("valid config");
            assert_eq!(cfg.vocab_size(), vocab_size);
            assert_eq!(cfg.blank_id(), vocab_size);
            assert_eq!(cfg.embed_rows(), want_embed);
            assert_eq!(cfg.joint_output_dim(), want_joint);
        }
    }
}
