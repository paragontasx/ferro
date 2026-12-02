//! Clean-room Smart-Turn v3 (`79` F32 tensors, `30.52 MiB`) admission, memory billing,
//! Whisper 80-mel audio preprocessing (`<= 8 s` @ `16 kHz`), exact FP32 CPU twin, and
//! single-batch Metal GPU forward pass.
//!
//! Architecture:
//! - Conv stem: `conv1(80->384, k=3, s=1, p=1) -> GELU(exact)` ->
//!   `conv2(384->384, k=3, s=2, p=1) -> GELU(exact)` (`800 -> 400` frames)
//! - Positional embeddings: `+ embed_positions(0..400)` (`[400, 384]`)
//! - `4x` pre-LN `WhisperEncoderLayer` (`d=384, 6H, head_dim=64, ffn=1536`, `k_proj` has no bias,
//!   `LayerNorm eps=1e-5`, bidirectional SDPA `scale=1/sqrt(64)`, exact GELU)
//! - Final `encoder.layer_norm` -> attention pooling (`384->256->tanh->1->softmax`)
//! - 3-layer classifier MLP (`384->256->LN->GELU->64->GELU->1`) -> sigmoid probability.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use audio_dsp::AudioDsp;
use audio_dsp::conv1d::{Conv1dPadding, Conv1dParams, conv1d_cpu};
use audio_dsp::stft::{MelConfig, MelFilterbank, PadMode, StftConfig, StftPlan, WindowKind};
use gpu_rt::{
    Arg, Backend, BufKind, Elem, KernelDef, Lang, PipeCache, ScratchPool, TemplateValue, View,
};
use ops::bidir_attn::{BidirAttnParams, bidir_attn_cpu};
use ops::{Ops, PlainWeight};
use safetensors_mmap::{Dtype, Pack, TensorId};
use serde::Deserialize;

use crate::error::{EarError, Result};

/// Input audio sample rate (Hz).
pub const SMART_TURN_SAMPLE_RATE: u32 = 16_000;
/// Maximum audio window duration (seconds).
pub const SMART_TURN_MAX_AUDIO_SECONDS: usize = 8;
/// Padded / truncated waveform length (`8 s * 16 kHz = 128,000` samples).
pub const SMART_TURN_MAX_SAMPLES: usize =
    SMART_TURN_MAX_AUDIO_SECONDS * SMART_TURN_SAMPLE_RATE as usize;
/// Number of Whisper mel filterbank bins.
pub const SMART_TURN_N_MELS: usize = 80;
/// Input mel frame count (`800` frames = `8 s` at `10 ms` hop).
pub const SMART_TURN_N_FRAMES: usize = 800;
/// Encoder frame count after stride-2 `conv2`.
pub const SMART_TURN_ENC_FRAMES: usize = 400;
/// Whisper-tiny hidden width.
pub const SMART_TURN_D_MODEL: usize = 384;
/// Number of attention heads.
pub const SMART_TURN_N_HEADS: usize = 6;
/// Dimension per attention head (`384 / 6 = 64`).
pub const SMART_TURN_HEAD_DIM: usize = 64;
/// Feed-forward intermediate width.
pub const SMART_TURN_FFN_DIM: usize = 1536;
/// Number of Transformer encoder layers.
pub const SMART_TURN_N_LAYERS: usize = 4;
/// Attention pooling hidden width.
pub const SMART_TURN_POOL_DIM: usize = 256;
/// Classifier MLP layer 0/1 width.
pub const SMART_TURN_CLS_H1: usize = 256;
/// Classifier MLP layer 4 width.
pub const SMART_TURN_CLS_H2: usize = 64;
/// LayerNorm epsilon.
pub const SMART_TURN_LAYER_NORM_EPS: f32 = 1e-5;
/// Default completion decision threshold.
pub const SMART_TURN_DEFAULT_THRESHOLD: f32 = 0.5;
/// Total required F32 tensors in Smart-Turn v3.
pub const SMART_TURN_NUM_TENSORS: usize = 79;

const STFT_N_FFT: usize = 400;
const STFT_HOP_LENGTH: usize = 160;
const METAL_PAGE_ROUND: u64 = 16 << 10;

/// Peak GPU scratch bytes for one Smart-Turn v3 forward batch (rounded conservatively to MiB).
const SMART_TURN_SCRATCH_BYTES: u64 = 16 << 20;

const GELU_HEADER: &str = "\
inline float ear_erf(float x) {\n\
  float ax = metal::fabs(x);\n\
  if (ax >= 6.0f) return x >= 0.0f ? 1.0f : -1.0f;\n\
  float t = 1.0f / (1.0f + 0.3275911f * ax);\n\
  float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t\n\
                 - 0.284496736f) * t + 0.254829592f) * t;\n\
  float y = 1.0f - poly * metal::exp(-ax * ax);\n\
  return x >= 0.0f ? y : -y;\n\
}\n\
inline float ear_gelu_exact(float x) {\n\
  return 0.5f * x * (1.0f + ear_erf(x * 0.7071067811865475f));\n\
}\n";

struct Kdef {
    name: &'static str,
    header: &'static str,
    body: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
}

impl Kdef {
    fn def(&self) -> KernelDef {
        KernelDef {
            name: self.name,
            lang: Lang::Msl,
            header: self.header.to_string(),
            body: self.body.to_string(),
            inputs: self.inputs.to_vec(),
            outputs: self.outputs.to_vec(),
        }
    }
}

const GELU_EXACT_KERNEL: Kdef = Kdef {
    name: "ear_st_gelu_exact",
    header: GELU_HEADER,
    body: include_str!("../msl/gelu_exact.metal"),
    inputs: &["x", "n"],
    outputs: &["out"],
};

const BIAS_ACT_KERNEL: Kdef = Kdef {
    name: "ear_st_bias_act",
    header: GELU_HEADER,
    body: include_str!("../msl/bias_act.metal"),
    inputs: &["x", "bias", "res", "d", "n"],
    outputs: &["out"],
};

const CONV2_TO_SEQ_POS_KERNEL: Kdef = Kdef {
    name: "ear_st_conv2_to_seq_pos",
    header: GELU_HEADER,
    body: include_str!("../msl/conv2_to_seq_pos.metal"),
    inputs: &["conv2", "pos", "c_dim", "t_len"],
    outputs: &["out"],
};

const ATTN_POOL_KERNEL: Kdef = Kdef {
    name: "ear_st_attn_pool",
    header: "",
    body: include_str!("../msl/attn_pool.metal"),
    inputs: &["hidden", "logits", "seq_len", "d_model"],
    outputs: &["out"],
};

/// Turn-completion prediction returned by Smart-Turn v3.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnPrediction {
    pub logit: f32,
    pub probability: f32,
    pub is_complete: bool,
}

/// Header-only admission report for a Smart-Turn v3 pack directory.
#[derive(Clone, Debug, PartialEq)]
pub struct SmartTurnAdmitReport {
    pub tensors: usize,
    pub weight_bytes: u64,
    pub stripped_inner_prefix_count: usize,
    pub threshold: f32,
    pub sample_rate: u32,
    pub max_audio_seconds: usize,
}

/// Memory bill for Smart-Turn v3 (GPU device buffers + scratch).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmartTurnBill {
    pub tensors: usize,
    /// Raw FP32 weight bytes on disk.
    pub raw_weight_bytes: u64,
    /// Metal device weight bytes (each tensor buffer rounded up to 16 KiB).
    pub weight_bytes: u64,
    /// Peak scratch bytes during one forward pass.
    pub scratch_bytes: u64,
    /// Total device memory bill (`weight_bytes + scratch_bytes`).
    pub total_bytes: u64,
}

#[derive(Deserialize)]
struct RawSmartTurnConfig {
    model_type: Option<String>,
    architecture: Option<String>,
    sample_rate: Option<u32>,
    max_audio_seconds: Option<usize>,
    threshold: Option<f32>,
}

/// Strips an optional leading `"inner."` prefix from Smart-Turn safetensors keys.
#[inline]
pub fn strip_inner_prefix(name: &str) -> &str {
    name.strip_prefix("inner.").unwrap_or(name)
}

fn required_smart_turn_specs() -> Vec<(String, Vec<u64>)> {
    let mut specs = Vec::with_capacity(SMART_TURN_NUM_TENSORS);
    specs.push(("encoder.conv1.weight".into(), vec![384, 80, 3]));
    specs.push(("encoder.conv1.bias".into(), vec![384]));
    specs.push(("encoder.conv2.weight".into(), vec![384, 384, 3]));
    specs.push(("encoder.conv2.bias".into(), vec![384]));
    specs.push(("encoder.embed_positions.weight".into(), vec![400, 384]));

    for i in 0..SMART_TURN_N_LAYERS {
        let p = format!("encoder.layers.{i}");
        specs.push((format!("{p}.self_attn_layer_norm.weight"), vec![384]));
        specs.push((format!("{p}.self_attn_layer_norm.bias"), vec![384]));
        specs.push((format!("{p}.self_attn.q_proj.weight"), vec![384, 384]));
        specs.push((format!("{p}.self_attn.q_proj.bias"), vec![384]));
        specs.push((format!("{p}.self_attn.k_proj.weight"), vec![384, 384]));
        specs.push((format!("{p}.self_attn.v_proj.weight"), vec![384, 384]));
        specs.push((format!("{p}.self_attn.v_proj.bias"), vec![384]));
        specs.push((format!("{p}.self_attn.out_proj.weight"), vec![384, 384]));
        specs.push((format!("{p}.self_attn.out_proj.bias"), vec![384]));
        specs.push((format!("{p}.final_layer_norm.weight"), vec![384]));
        specs.push((format!("{p}.final_layer_norm.bias"), vec![384]));
        specs.push((format!("{p}.fc1.weight"), vec![1536, 384]));
        specs.push((format!("{p}.fc1.bias"), vec![1536]));
        specs.push((format!("{p}.fc2.weight"), vec![384, 1536]));
        specs.push((format!("{p}.fc2.bias"), vec![384]));
    }

    specs.push(("encoder.layer_norm.weight".into(), vec![384]));
    specs.push(("encoder.layer_norm.bias".into(), vec![384]));

    specs.push(("pool_attention.0.weight".into(), vec![256, 384]));
    specs.push(("pool_attention.0.bias".into(), vec![256]));
    specs.push(("pool_attention.2.weight".into(), vec![1, 256]));
    specs.push(("pool_attention.2.bias".into(), vec![1]));

    specs.push(("classifier.0.weight".into(), vec![256, 384]));
    specs.push(("classifier.0.bias".into(), vec![256]));
    specs.push(("classifier.1.weight".into(), vec![256]));
    specs.push(("classifier.1.bias".into(), vec![256]));
    specs.push(("classifier.4.weight".into(), vec![64, 256]));
    specs.push(("classifier.4.bias".into(), vec![64]));
    specs.push(("classifier.6.weight".into(), vec![1, 64]));
    specs.push(("classifier.6.bias".into(), vec![1]));

    debug_assert_eq!(specs.len(), SMART_TURN_NUM_TENSORS);
    specs
}

fn read_smart_turn_config(dir: &Path) -> Result<(f32, u32, usize)> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.exists() {
        return Ok((
            SMART_TURN_DEFAULT_THRESHOLD,
            SMART_TURN_SAMPLE_RATE,
            SMART_TURN_MAX_AUDIO_SECONDS,
        ));
    }
    let text = std::fs::read_to_string(&cfg_path).map_err(|e| EarError::io(&cfg_path, e))?;
    let raw: RawSmartTurnConfig =
        serde_json::from_str(&text).map_err(|e| EarError::ConfigJson {
            path: cfg_path.clone(),
            message: e.to_string(),
        })?;
    if let Some(mt) = raw.model_type.or(raw.architecture)
        && mt != "smart_turn"
    {
        return Err(EarError::Admit(format!(
            "config.json model_type is `{mt}`, expected `smart_turn`"
        )));
    }
    let sr = raw.sample_rate.unwrap_or(SMART_TURN_SAMPLE_RATE);
    if sr != SMART_TURN_SAMPLE_RATE {
        return Err(EarError::Admit(format!(
            "config.json sample_rate is {sr}, expected {SMART_TURN_SAMPLE_RATE}"
        )));
    }
    let max_s = raw
        .max_audio_seconds
        .unwrap_or(SMART_TURN_MAX_AUDIO_SECONDS);
    if max_s != SMART_TURN_MAX_AUDIO_SECONDS {
        return Err(EarError::Admit(format!(
            "config.json max_audio_seconds is {max_s}, expected {SMART_TURN_MAX_AUDIO_SECONDS}"
        )));
    }
    let threshold = raw.threshold.unwrap_or(SMART_TURN_DEFAULT_THRESHOLD);
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(EarError::Admit(format!(
            "config.json threshold {threshold} out of [0, 1]"
        )));
    }
    Ok((threshold, sr, max_s))
}

fn index_pack_stripped(pack: &Pack) -> Result<(HashMap<String, TensorId>, usize)> {
    let mut map = HashMap::with_capacity(pack.len());
    let mut stripped_count = 0usize;
    for id in pack.ids() {
        let raw_name = &pack.entry(id).name;
        let stripped = strip_inner_prefix(raw_name);
        if stripped.len() != raw_name.len() {
            stripped_count += 1;
        }
        if map.insert(stripped.to_string(), id).is_some() {
            return Err(EarError::Admit(format!(
                "duplicate tensor key `{stripped}` after stripping optional `inner.` prefix"
            )));
        }
    }
    Ok((map, stripped_count))
}

/// Validates a Smart-Turn v3 pack directory from `config.json` and safetensors headers alone
/// (never touches tensor bodies).
pub fn admit_smart_turn(dir: &Path) -> Result<SmartTurnAdmitReport> {
    let (threshold, sample_rate, max_audio_seconds) = read_smart_turn_config(dir)?;
    let pack = Pack::open(dir)?;
    let (by_stripped, stripped_inner_prefix_count) = index_pack_stripped(&pack)?;

    let mut weight_bytes = 0u64;
    for (name, want_shape) in required_smart_turn_specs() {
        let &id = by_stripped
            .get(&name)
            .ok_or_else(|| EarError::Admit(format!("missing required tensor `{name}`")))?;
        let ent = pack.entry(id);
        if ent.dtype != Some(Dtype::F32) {
            return Err(EarError::Admit(format!(
                "tensor `{}` has dtype `{}`, expected `F32`",
                ent.name, ent.dtype_raw
            )));
        }
        if ent.shape != want_shape {
            return Err(EarError::Admit(format!(
                "tensor `{}` has shape {:?}, expected {:?}",
                ent.name, ent.shape, want_shape
            )));
        }
        weight_bytes += ent.len();
    }

    Ok(SmartTurnAdmitReport {
        tensors: SMART_TURN_NUM_TENSORS,
        weight_bytes,
        stripped_inner_prefix_count,
        threshold,
        sample_rate,
        max_audio_seconds,
    })
}

/// Computes the Smart-Turn v3 memory bill from headers alone without loading weights.
pub fn bill_smart_turn(dir: &Path) -> Result<SmartTurnBill> {
    let report = admit_smart_turn(dir)?;
    let pack = Pack::open(dir)?;
    let (by_stripped, _) = index_pack_stripped(&pack)?;

    let mut device_weight_bytes = 0u64;
    for (name, _) in required_smart_turn_specs() {
        let id = by_stripped[&name];
        let len = pack.entry(id).len().max(4);
        let rounded = len.div_ceil(METAL_PAGE_ROUND) * METAL_PAGE_ROUND;
        device_weight_bytes += rounded;
    }

    Ok(SmartTurnBill {
        tensors: report.tensors,
        raw_weight_bytes: report.weight_bytes,
        weight_bytes: device_weight_bytes,
        scratch_bytes: SMART_TURN_SCRATCH_BYTES,
        total_bytes: device_weight_bytes + SMART_TURN_SCRATCH_BYTES,
    })
}

/// Clean-room FP32 error function `erf(x)` (Abramowitz & Stegun 7.1.26, max error `<= 1.5e-7`),
/// matching `ear_erf` in `msl/*.metal` bit-for-bit.
#[inline]
pub fn erf_f32(x: f32) -> f32 {
    let ax = x.abs();
    if ax >= 6.0 {
        return if x >= 0.0 { 1.0 } else { -1.0 };
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_74) * t
        + 0.254_829_6)
        * t;
    let y = 1.0 - poly * (-ax * ax).exp();
    if x >= 0.0 { y } else { -y }
}

/// Exact GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`.
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn safe_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Truncates to trailing `128,000` samples or LEFT-pads zeros to `128,000`, then applies
/// population zero-mean unit-std normalization (`ddof = 0`, `max(std, 1e-7)`).
pub fn prepare_smart_turn_audio(audio_16k: &[f32]) -> Vec<f32> {
    let mut buf = vec![0.0_f32; SMART_TURN_MAX_SAMPLES];
    if audio_16k.len() >= SMART_TURN_MAX_SAMPLES {
        buf.copy_from_slice(&audio_16k[audio_16k.len() - SMART_TURN_MAX_SAMPLES..]);
    } else if !audio_16k.is_empty() {
        let pad_left = SMART_TURN_MAX_SAMPLES - audio_16k.len();
        buf[pad_left..].copy_from_slice(audio_16k);
    }

    let inv_n = 1.0_f64 / (SMART_TURN_MAX_SAMPLES as f64);
    let sum: f64 = buf.iter().map(|&x| f64::from(x)).sum();
    let mean = sum * inv_n;
    let var: f64 = buf
        .iter()
        .map(|&x| {
            let d = f64::from(x) - mean;
            d * d
        })
        .sum::<f64>()
        * inv_n;
    let std = var.sqrt().max(1e-7_f64);
    let inv_std = 1.0_f64 / std;

    for v in &mut buf {
        *v = ((f64::from(*v) - mean) * inv_std) as f32;
    }
    buf
}

/// Reusable Whisper 80-mel preprocessor for Smart-Turn v3 (caches the Bluestein `n_fft=400`
/// STFT plan and Slaney 80-mel filterbank).
#[derive(Clone, Debug)]
pub struct SmartTurnPreprocessor {
    stft: StftPlan,
    mel: MelFilterbank,
}

impl SmartTurnPreprocessor {
    /// Builds the cached `n_fft=400, hop=160` periodic Hann STFT plan and Slaney 80-mel filterbank.
    pub fn new() -> Result<Self> {
        let stft = StftPlan::new(StftConfig {
            n_fft: STFT_N_FFT,
            hop_length: STFT_HOP_LENGTH,
            win_length: STFT_N_FFT,
            window: WindowKind::Periodic,
            center: true,
            pad_mode: PadMode::Reflect,
        })?;
        let mel = MelFilterbank::new(MelConfig::smart_turn_80())?;
        Ok(SmartTurnPreprocessor { stft, mel })
    }

    /// Converts raw `16 kHz` mono PCM (`<= 8 s`, tail-kept or left-padded) into the exact
    /// Smart-Turn v3 Whisper log-mel input `[80, 800]` (row-major).
    pub fn extract_mel(&self, audio_16k: &[f32]) -> Result<Vec<f32>> {
        let norm_audio = prepare_smart_turn_audio(audio_16k);
        let stft_out = self.stft.stft(&norm_audio)?;
        if stft_out.n_frames < 2 {
            return Err(EarError::Shape(format!(
                "smart-turn STFT produced {} frames, expected >= 2",
                stft_out.n_frames
            )));
        }

        // Drop final STFT frame (801 -> 800 frames) and compute power |X|^2.
        let n_freq = stft_out.n_freq;
        let full_frames = stft_out.n_frames;
        let kept_frames = full_frames - 1;
        let mut power = vec![0.0_f32; n_freq * kept_frames];
        for f in 0..n_freq {
            let src_row = &stft_out.data[f * full_frames..f * full_frames + kept_frames];
            let dst_row = &mut power[f * kept_frames..(f + 1) * kept_frames];
            for (dst, c) in dst_row.iter_mut().zip(src_row.iter()) {
                *dst = c.norm_sq();
            }
        }

        let mut log_spec = self.mel.apply_log10_mel(&power, kept_frames, 1e-10)?;
        let max_val = log_spec.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let floor_val = max_val - 8.0;
        for v in &mut log_spec {
            *v = (v.max(floor_val) + 4.0) * 0.25;
        }

        // Align frames to exact SMART_TURN_N_FRAMES (800): tail-keep or left-pad zeros.
        if kept_frames == SMART_TURN_N_FRAMES {
            return Ok(log_spec);
        }
        let mut aligned = vec![0.0_f32; SMART_TURN_N_MELS * SMART_TURN_N_FRAMES];
        for m in 0..SMART_TURN_N_MELS {
            let src = &log_spec[m * kept_frames..(m + 1) * kept_frames];
            let dst = &mut aligned[m * SMART_TURN_N_FRAMES..(m + 1) * SMART_TURN_N_FRAMES];
            if kept_frames > SMART_TURN_N_FRAMES {
                dst.copy_from_slice(&src[kept_frames - SMART_TURN_N_FRAMES..]);
            } else {
                let pad_left = SMART_TURN_N_FRAMES - kept_frames;
                dst[pad_left..].copy_from_slice(src);
            }
        }
        Ok(aligned)
    }
}

/// One-shot convenience wrapper around [`SmartTurnPreprocessor::extract_mel`].
pub fn extract_smart_turn_mel(audio_16k: &[f32]) -> Result<Vec<f32>> {
    SmartTurnPreprocessor::new()?.extract_mel(audio_16k)
}

/// One Transformer encoder layer's FP32 weights on CPU.
#[derive(Clone, Debug)]
pub struct EncoderLayerWeightsCpu {
    pub self_attn_ln_w: Vec<f32>,
    pub self_attn_ln_b: Vec<f32>,
    pub q_w: Vec<f32>,
    pub q_b: Vec<f32>,
    pub k_w: Vec<f32>,
    pub v_w: Vec<f32>,
    pub v_b: Vec<f32>,
    pub out_w: Vec<f32>,
    pub out_b: Vec<f32>,
    pub final_ln_w: Vec<f32>,
    pub final_ln_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

/// Full Smart-Turn v3 FP32 weights on CPU (also used to upload to GPU and for synthetic tests).
#[derive(Clone, Debug)]
pub struct SmartTurnWeightsCpu {
    pub conv1_w: Vec<f32>,
    pub conv1_b: Vec<f32>,
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    pub embed_positions: Vec<f32>,
    pub layers: Vec<EncoderLayerWeightsCpu>,
    pub enc_ln_w: Vec<f32>,
    pub enc_ln_b: Vec<f32>,
    pub pool0_w: Vec<f32>,
    pub pool0_b: Vec<f32>,
    pub pool2_w: Vec<f32>,
    pub pool2_b: Vec<f32>,
    pub cls0_w: Vec<f32>,
    pub cls0_b: Vec<f32>,
    pub cls1_ln_w: Vec<f32>,
    pub cls1_ln_b: Vec<f32>,
    pub cls4_w: Vec<f32>,
    pub cls4_b: Vec<f32>,
    pub cls6_w: Vec<f32>,
    pub cls6_b: Vec<f32>,
}

fn read_f32_by_id(pack: &Pack, id: TensorId) -> Result<Vec<f32>> {
    let bytes = pack.bytes(id);
    if !bytes.len().is_multiple_of(4) {
        return Err(EarError::Admit(format!(
            "tensor `{}` byte length {} not divisible by 4",
            pack.entry(id).name,
            bytes.len()
        )));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

impl SmartTurnWeightsCpu {
    /// Loads and validates all `79` F32 tensors from a Smart-Turn v3 snapshot directory.
    pub fn load_dir(dir: &Path) -> Result<(Self, f32)> {
        let report = admit_smart_turn(dir)?;
        let pack = Pack::open(dir)?;
        let (by_stripped, _) = index_pack_stripped(&pack)?;

        let get = |name: &str| -> Result<Vec<f32>> {
            let &id = by_stripped
                .get(name)
                .ok_or_else(|| EarError::Admit(format!("missing tensor `{name}`")))?;
            read_f32_by_id(&pack, id)
        };

        let mut layers = Vec::with_capacity(SMART_TURN_N_LAYERS);
        for i in 0..SMART_TURN_N_LAYERS {
            let p = format!("encoder.layers.{i}");
            layers.push(EncoderLayerWeightsCpu {
                self_attn_ln_w: get(&format!("{p}.self_attn_layer_norm.weight"))?,
                self_attn_ln_b: get(&format!("{p}.self_attn_layer_norm.bias"))?,
                q_w: get(&format!("{p}.self_attn.q_proj.weight"))?,
                q_b: get(&format!("{p}.self_attn.q_proj.bias"))?,
                k_w: get(&format!("{p}.self_attn.k_proj.weight"))?,
                v_w: get(&format!("{p}.self_attn.v_proj.weight"))?,
                v_b: get(&format!("{p}.self_attn.v_proj.bias"))?,
                out_w: get(&format!("{p}.self_attn.out_proj.weight"))?,
                out_b: get(&format!("{p}.self_attn.out_proj.bias"))?,
                final_ln_w: get(&format!("{p}.final_layer_norm.weight"))?,
                final_ln_b: get(&format!("{p}.final_layer_norm.bias"))?,
                fc1_w: get(&format!("{p}.fc1.weight"))?,
                fc1_b: get(&format!("{p}.fc1.bias"))?,
                fc2_w: get(&format!("{p}.fc2.weight"))?,
                fc2_b: get(&format!("{p}.fc2.bias"))?,
            });
        }

        let weights = SmartTurnWeightsCpu {
            conv1_w: get("encoder.conv1.weight")?,
            conv1_b: get("encoder.conv1.bias")?,
            conv2_w: get("encoder.conv2.weight")?,
            conv2_b: get("encoder.conv2.bias")?,
            embed_positions: get("encoder.embed_positions.weight")?,
            layers,
            enc_ln_w: get("encoder.layer_norm.weight")?,
            enc_ln_b: get("encoder.layer_norm.bias")?,
            pool0_w: get("pool_attention.0.weight")?,
            pool0_b: get("pool_attention.0.bias")?,
            pool2_w: get("pool_attention.2.weight")?,
            pool2_b: get("pool_attention.2.bias")?,
            cls0_w: get("classifier.0.weight")?,
            cls0_b: get("classifier.0.bias")?,
            cls1_ln_w: get("classifier.1.weight")?,
            cls1_ln_b: get("classifier.1.bias")?,
            cls4_w: get("classifier.4.weight")?,
            cls4_b: get("classifier.4.bias")?,
            cls6_w: get("classifier.6.weight")?,
            cls6_b: get("classifier.6.bias")?,
        };
        weights.validate()?;
        Ok((weights, report.threshold))
    }

    /// Validates all tensor shapes match Smart-Turn v3 dimensions.
    pub fn validate(&self) -> Result<()> {
        let check = |name: &str, got: usize, want: usize| -> Result<()> {
            if got != want {
                return Err(EarError::Shape(format!(
                    "smart-turn `{name}` len {got} != expected {want}"
                )));
            }
            Ok(())
        };
        check("conv1_w", self.conv1_w.len(), 384 * 80 * 3)?;
        check("conv1_b", self.conv1_b.len(), 384)?;
        check("conv2_w", self.conv2_w.len(), 384 * 384 * 3)?;
        check("conv2_b", self.conv2_b.len(), 384)?;
        check("embed_positions", self.embed_positions.len(), 400 * 384)?;
        if self.layers.len() != SMART_TURN_N_LAYERS {
            return Err(EarError::Shape(format!(
                "smart-turn layers {} != {SMART_TURN_N_LAYERS}",
                self.layers.len()
            )));
        }
        for (i, l) in self.layers.iter().enumerate() {
            check(&format!("l{i}.self_attn_ln_w"), l.self_attn_ln_w.len(), 384)?;
            check(&format!("l{i}.self_attn_ln_b"), l.self_attn_ln_b.len(), 384)?;
            check(&format!("l{i}.q_w"), l.q_w.len(), 384 * 384)?;
            check(&format!("l{i}.q_b"), l.q_b.len(), 384)?;
            check(&format!("l{i}.k_w"), l.k_w.len(), 384 * 384)?;
            check(&format!("l{i}.v_w"), l.v_w.len(), 384 * 384)?;
            check(&format!("l{i}.v_b"), l.v_b.len(), 384)?;
            check(&format!("l{i}.out_w"), l.out_w.len(), 384 * 384)?;
            check(&format!("l{i}.out_b"), l.out_b.len(), 384)?;
            check(&format!("l{i}.final_ln_w"), l.final_ln_w.len(), 384)?;
            check(&format!("l{i}.final_ln_b"), l.final_ln_b.len(), 384)?;
            check(&format!("l{i}.fc1_w"), l.fc1_w.len(), 1536 * 384)?;
            check(&format!("l{i}.fc1_b"), l.fc1_b.len(), 1536)?;
            check(&format!("l{i}.fc2_w"), l.fc2_w.len(), 384 * 1536)?;
            check(&format!("l{i}.fc2_b"), l.fc2_b.len(), 384)?;
        }
        check("enc_ln_w", self.enc_ln_w.len(), 384)?;
        check("enc_ln_b", self.enc_ln_b.len(), 384)?;
        check("pool0_w", self.pool0_w.len(), 256 * 384)?;
        check("pool0_b", self.pool0_b.len(), 256)?;
        check("pool2_w", self.pool2_w.len(), 256)?;
        check("pool2_b", self.pool2_b.len(), 1)?;
        check("cls0_w", self.cls0_w.len(), 256 * 384)?;
        check("cls0_b", self.cls0_b.len(), 256)?;
        check("cls1_ln_w", self.cls1_ln_w.len(), 256)?;
        check("cls1_ln_b", self.cls1_ln_b.len(), 256)?;
        check("cls4_w", self.cls4_w.len(), 64 * 256)?;
        check("cls4_b", self.cls4_b.len(), 64)?;
        check("cls6_w", self.cls6_w.len(), 64)?;
        check("cls6_b", self.cls6_b.len(), 1)?;
        Ok(())
    }
}

fn layer_norm_cpu(x: &[f32], rows: usize, d: usize, w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    let inv_d = 1.0_f32 / (d as f32);
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mut sum = 0.0_f32;
        for &v in row {
            sum += v;
        }
        let mean = sum * inv_d;
        let mut sq = 0.0_f32;
        for &v in row {
            let c = v - mean;
            sq += c * c;
        }
        let inv_std = 1.0_f32 / (sq * inv_d + eps).sqrt();
        let dst = &mut out[r * d..(r + 1) * d];
        for c in 0..d {
            dst[c] = (row[c] - mean) * inv_std * w[c] + b[c];
        }
    }
    out
}

fn linear_cpu(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let yr = &mut out[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias.map_or(0.0_f32, |b| b[o]);
            for i in 0..in_dim {
                acc += xr[i] * wr[i];
            }
            yr[o] = acc;
        }
    }
    out
}

/// Exact FP32 CPU twin of Smart-Turn v3.
#[derive(Clone, Debug)]
pub struct SmartTurnCpu {
    weights: SmartTurnWeightsCpu,
    preprocessor: SmartTurnPreprocessor,
    threshold: f32,
}

impl SmartTurnCpu {
    /// Loads Smart-Turn v3 on CPU from a snapshot directory.
    pub fn load(dir: &Path) -> Result<Self> {
        let (weights, threshold) = SmartTurnWeightsCpu::load_dir(dir)?;
        Self::from_weights(weights, threshold)
    }

    /// Builds a CPU twin from explicit weights (primarily for unit tests).
    pub fn from_weights(weights: SmartTurnWeightsCpu, threshold: f32) -> Result<Self> {
        weights.validate()?;
        let preprocessor = SmartTurnPreprocessor::new()?;
        Ok(SmartTurnCpu {
            weights,
            preprocessor,
            threshold,
        })
    }

    /// Decision threshold (`0.5` by default).
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Extracts the `[80, 800]` Whisper mel spectrogram for `audio_16k`.
    pub fn extract_mel(&self, audio_16k: &[f32]) -> Result<Vec<f32>> {
        self.preprocessor.extract_mel(audio_16k)
    }

    /// Runs the full network forward from a `[80, 800]` mel spectrogram and returns both the
    /// [`TurnPrediction`] and the final encoder hidden state `[400, 384]`.
    pub fn forward_mel_with_hidden(
        &self,
        mel_80x800: &[f32],
    ) -> Result<(TurnPrediction, Vec<f32>)> {
        let expected = SMART_TURN_N_MELS * SMART_TURN_N_FRAMES;
        if mel_80x800.len() != expected {
            return Err(EarError::Shape(format!(
                "smart-turn mel len {} != {expected} (80x800)",
                mel_80x800.len()
            )));
        }
        let w = &self.weights;

        // 1. Conv stem: conv1(80->384, k=3, s=1, p=1) -> GELU -> conv2(384->384, k=3, s=2, p=1) -> GELU
        let mut c1 = conv1d_cpu(
            mel_80x800,
            SMART_TURN_N_FRAMES,
            &w.conv1_w,
            Some(&w.conv1_b),
            &Conv1dParams {
                c_in: SMART_TURN_N_MELS,
                c_out: SMART_TURN_D_MODEL,
                kernel_size: 3,
                stride: 1,
                dilation: 1,
                groups: 1,
                padding: Conv1dPadding::same_zero(1),
            },
        )?;
        for v in &mut c1 {
            *v = gelu_exact(*v);
        }

        let c2 = conv1d_cpu(
            &c1,
            SMART_TURN_N_FRAMES,
            &w.conv2_w,
            Some(&w.conv2_b),
            &Conv1dParams {
                c_in: SMART_TURN_D_MODEL,
                c_out: SMART_TURN_D_MODEL,
                kernel_size: 3,
                stride: 2,
                dilation: 1,
                groups: 1,
                padding: Conv1dPadding::same_zero(1),
            },
        )?;

        // 2. GELU + transpose [384, 400] -> [400, 384] + embed_positions.
        let t_enc = SMART_TURN_ENC_FRAMES;
        let d = SMART_TURN_D_MODEL;
        let mut x = vec![0.0_f32; t_enc * d];
        for t in 0..t_enc {
            for c in 0..d {
                let v = gelu_exact(c2[c * t_enc + t]);
                x[t * d + c] = v + w.embed_positions[t * d + c];
            }
        }

        // 3. 4x pre-LN WhisperEncoderLayer.
        let attn_params = BidirAttnParams {
            batch: 1,
            seq_len: t_enc as u32,
            num_q_heads: SMART_TURN_N_HEADS as u32,
            num_kv_heads: SMART_TURN_N_HEADS as u32,
            head_dim: SMART_TURN_HEAD_DIM as u32,
            scale: 1.0 / (SMART_TURN_HEAD_DIM as f32).sqrt(),
            window: None,
        };
        let seq_lens = [t_enc as u32];

        for layer in &w.layers {
            let h = layer_norm_cpu(
                &x,
                t_enc,
                d,
                &layer.self_attn_ln_w,
                &layer.self_attn_ln_b,
                SMART_TURN_LAYER_NORM_EPS,
            );
            let q = linear_cpu(&h, t_enc, d, &layer.q_w, Some(&layer.q_b), d);
            let k = linear_cpu(&h, t_enc, d, &layer.k_w, None, d);
            let v = linear_cpu(&h, t_enc, d, &layer.v_w, Some(&layer.v_b), d);
            let attn = bidir_attn_cpu(&q, &k, &v, &seq_lens, &attn_params, Elem::F32);
            let o = linear_cpu(&attn, t_enc, d, &layer.out_w, Some(&layer.out_b), d);
            for (xi, oi) in x.iter_mut().zip(o.iter()) {
                *xi += *oi;
            }

            let h2 = layer_norm_cpu(
                &x,
                t_enc,
                d,
                &layer.final_ln_w,
                &layer.final_ln_b,
                SMART_TURN_LAYER_NORM_EPS,
            );
            let mut ff = linear_cpu(
                &h2,
                t_enc,
                d,
                &layer.fc1_w,
                Some(&layer.fc1_b),
                SMART_TURN_FFN_DIM,
            );
            for val in &mut ff {
                *val = gelu_exact(*val);
            }
            let fc2 = linear_cpu(
                &ff,
                t_enc,
                SMART_TURN_FFN_DIM,
                &layer.fc2_w,
                Some(&layer.fc2_b),
                d,
            );
            for (xi, fi) in x.iter_mut().zip(fc2.iter()) {
                *xi += *fi;
            }
        }

        // 4. Final encoder LayerNorm -> [400, 384].
        let hidden = layer_norm_cpu(
            &x,
            t_enc,
            d,
            &w.enc_ln_w,
            &w.enc_ln_b,
            SMART_TURN_LAYER_NORM_EPS,
        );

        // 5. Attention pooling: 384 -> 256 -> tanh -> 1 -> softmax -> weighted sum [384].
        let mut p0 = linear_cpu(
            &hidden,
            t_enc,
            d,
            &w.pool0_w,
            Some(&w.pool0_b),
            SMART_TURN_POOL_DIM,
        );
        for val in &mut p0 {
            *val = val.tanh();
        }
        let logits = linear_cpu(
            &p0,
            t_enc,
            SMART_TURN_POOL_DIM,
            &w.pool2_w,
            Some(&w.pool2_b),
            1,
        );
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = Vec::with_capacity(t_enc);
        let mut sum_exp = 0.0_f32;
        for &l in &logits {
            let e = (l - max_l).exp();
            weights.push(e);
            sum_exp += e;
        }
        let mut pooled = vec![0.0_f32; d];
        if sum_exp > 0.0 {
            let inv_sum = 1.0 / sum_exp;
            for (t, &wt) in weights.iter().enumerate() {
                let sw = wt * inv_sum;
                let h_row = &hidden[t * d..(t + 1) * d];
                for c in 0..d {
                    pooled[c] += sw * h_row[c];
                }
            }
        }

        // 6. Classifier MLP: 384 -> 256 -> LN -> GELU -> 64 -> GELU -> 1.
        let c0 = linear_cpu(&pooled, 1, d, &w.cls0_w, Some(&w.cls0_b), SMART_TURN_CLS_H1);
        let mut c1 = layer_norm_cpu(
            &c0,
            1,
            SMART_TURN_CLS_H1,
            &w.cls1_ln_w,
            &w.cls1_ln_b,
            SMART_TURN_LAYER_NORM_EPS,
        );
        for val in &mut c1 {
            *val = gelu_exact(*val);
        }
        let mut c4 = linear_cpu(
            &c1,
            1,
            SMART_TURN_CLS_H1,
            &w.cls4_w,
            Some(&w.cls4_b),
            SMART_TURN_CLS_H2,
        );
        for val in &mut c4 {
            *val = gelu_exact(*val);
        }
        let c6 = linear_cpu(&c4, 1, SMART_TURN_CLS_H2, &w.cls6_w, Some(&w.cls6_b), 1);
        let logit = c6[0];
        let probability = safe_sigmoid(logit);
        let pred = TurnPrediction {
            logit,
            probability,
            is_complete: probability > self.threshold,
        };
        Ok((pred, hidden))
    }

    /// Runs Smart-Turn v3 forward on a precomputed `[80, 800]` mel spectrogram.
    pub fn forward_mel(&self, mel_80x800: &[f32]) -> Result<TurnPrediction> {
        Ok(self.forward_mel_with_hidden(mel_80x800)?.0)
    }

    /// End-to-end prediction from raw `16 kHz` mono PCM.
    pub fn predict_audio(&self, audio_16k: &[f32]) -> Result<TurnPrediction> {
        let mel = self.extract_mel(audio_16k)?;
        self.forward_mel(&mel)
    }
}

struct EncoderLayerDevice<B: Backend> {
    self_attn_ln_w: View<B>,
    self_attn_ln_b: View<B>,
    q_w: PlainWeight<B>,
    q_b: View<B>,
    k_w: PlainWeight<B>,
    v_w: PlainWeight<B>,
    v_b: View<B>,
    out_w: PlainWeight<B>,
    out_b: View<B>,
    final_ln_w: View<B>,
    final_ln_b: View<B>,
    fc1_w: PlainWeight<B>,
    fc1_b: View<B>,
    fc2_w: PlainWeight<B>,
    fc2_b: View<B>,
}

struct SmartTurnDeviceWeights<B: Backend> {
    conv1_w: View<B>,
    conv1_b: View<B>,
    conv2_w: View<B>,
    conv2_b: View<B>,
    embed_positions: View<B>,
    layers: Vec<EncoderLayerDevice<B>>,
    enc_ln_w: View<B>,
    enc_ln_b: View<B>,
    pool0_w: PlainWeight<B>,
    pool0_b: View<B>,
    pool2_w: PlainWeight<B>,
    pool2_b: View<B>,
    cls0_w: PlainWeight<B>,
    cls0_b: View<B>,
    cls1_ln_w: View<B>,
    cls1_ln_b: View<B>,
    cls4_w: PlainWeight<B>,
    cls4_b: View<B>,
    cls6_w: PlainWeight<B>,
    cls6_b: View<B>,
    seq_lens_400: View<B>,
}

fn f32_to_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn upload_f32_weights<B: Backend>(device: &B, data: &[f32]) -> Result<View<B>> {
    let bytes = f32_to_le_bytes(data);
    let buf = device.alloc(bytes.len() as u64, BufKind::Weights)?;
    device.write(&buf, 0, &bytes)?;
    Ok(View::new(buf, Elem::F32, data.len() as u64))
}

fn upload_plain<B: Backend>(
    device: &B,
    data: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<PlainWeight<B>> {
    let w = upload_f32_weights(device, data)?;
    Ok(PlainWeight {
        w,
        groups: 1,
        out_features: out_features as u32,
        in_features: in_features as u32,
    })
}

/// GPU-accelerated Smart-Turn v3 engine (`ops` + `audio-dsp` + custom clean-room MSL kernels)
/// executing the entire forward pass in a single command buffer.
pub struct SmartTurnV3<B: Backend> {
    device: Arc<B>,
    pool: ScratchPool<B>,
    ops: Ops<B>,
    dsp: AudioDsp<B>,
    pipes: PipeCache<B>,
    weights: SmartTurnDeviceWeights<B>,
    preprocessor: SmartTurnPreprocessor,
    threshold: f32,
}

impl<B: Backend> SmartTurnV3<B> {
    /// Validates headers, loads all `79` F32 weights onto `device`, and initializes pipelines.
    pub fn load(dir: &Path, device: Arc<B>) -> Result<Self> {
        let (weights_cpu, threshold) = SmartTurnWeightsCpu::load_dir(dir)?;
        Self::from_weights(&weights_cpu, threshold, device)
    }

    /// Uploads explicit CPU weights onto `device` (useful for synthetic CPU-vs-Metal parity tests).
    pub fn from_weights(
        weights_cpu: &SmartTurnWeightsCpu,
        threshold: f32,
        device: Arc<B>,
    ) -> Result<Self> {
        weights_cpu.validate()?;
        let pool = ScratchPool::fine();
        let ops = Ops::new(Arc::clone(&device), pool.clone())?;
        let dsp = AudioDsp::new(Arc::clone(&device), pool.clone());
        let pipes = PipeCache::new(Arc::clone(&device));
        let preprocessor = SmartTurnPreprocessor::new()?;

        let dev = device.as_ref();
        let mut layers = Vec::with_capacity(SMART_TURN_N_LAYERS);
        for l in &weights_cpu.layers {
            layers.push(EncoderLayerDevice {
                self_attn_ln_w: upload_f32_weights(dev, &l.self_attn_ln_w)?,
                self_attn_ln_b: upload_f32_weights(dev, &l.self_attn_ln_b)?,
                q_w: upload_plain(dev, &l.q_w, SMART_TURN_D_MODEL, SMART_TURN_D_MODEL)?,
                q_b: upload_f32_weights(dev, &l.q_b)?,
                k_w: upload_plain(dev, &l.k_w, SMART_TURN_D_MODEL, SMART_TURN_D_MODEL)?,
                v_w: upload_plain(dev, &l.v_w, SMART_TURN_D_MODEL, SMART_TURN_D_MODEL)?,
                v_b: upload_f32_weights(dev, &l.v_b)?,
                out_w: upload_plain(dev, &l.out_w, SMART_TURN_D_MODEL, SMART_TURN_D_MODEL)?,
                out_b: upload_f32_weights(dev, &l.out_b)?,
                final_ln_w: upload_f32_weights(dev, &l.final_ln_w)?,
                final_ln_b: upload_f32_weights(dev, &l.final_ln_b)?,
                fc1_w: upload_plain(dev, &l.fc1_w, SMART_TURN_FFN_DIM, SMART_TURN_D_MODEL)?,
                fc1_b: upload_f32_weights(dev, &l.fc1_b)?,
                fc2_w: upload_plain(dev, &l.fc2_w, SMART_TURN_D_MODEL, SMART_TURN_FFN_DIM)?,
                fc2_b: upload_f32_weights(dev, &l.fc2_b)?,
            });
        }

        let seq_buf = dev.alloc(4, BufKind::Weights)?;
        dev.write(&seq_buf, 0, &(SMART_TURN_ENC_FRAMES as u32).to_le_bytes())?;
        let seq_lens_400 = View::new(seq_buf, Elem::U32, 1);

        let weights = SmartTurnDeviceWeights {
            conv1_w: upload_f32_weights(dev, &weights_cpu.conv1_w)?,
            conv1_b: upload_f32_weights(dev, &weights_cpu.conv1_b)?,
            conv2_w: upload_f32_weights(dev, &weights_cpu.conv2_w)?,
            conv2_b: upload_f32_weights(dev, &weights_cpu.conv2_b)?,
            embed_positions: upload_f32_weights(dev, &weights_cpu.embed_positions)?,
            layers,
            enc_ln_w: upload_f32_weights(dev, &weights_cpu.enc_ln_w)?,
            enc_ln_b: upload_f32_weights(dev, &weights_cpu.enc_ln_b)?,
            pool0_w: upload_plain(
                dev,
                &weights_cpu.pool0_w,
                SMART_TURN_POOL_DIM,
                SMART_TURN_D_MODEL,
            )?,
            pool0_b: upload_f32_weights(dev, &weights_cpu.pool0_b)?,
            pool2_w: upload_plain(dev, &weights_cpu.pool2_w, 1, SMART_TURN_POOL_DIM)?,
            pool2_b: upload_f32_weights(dev, &weights_cpu.pool2_b)?,
            cls0_w: upload_plain(
                dev,
                &weights_cpu.cls0_w,
                SMART_TURN_CLS_H1,
                SMART_TURN_D_MODEL,
            )?,
            cls0_b: upload_f32_weights(dev, &weights_cpu.cls0_b)?,
            cls1_ln_w: upload_f32_weights(dev, &weights_cpu.cls1_ln_w)?,
            cls1_ln_b: upload_f32_weights(dev, &weights_cpu.cls1_ln_b)?,
            cls4_w: upload_plain(
                dev,
                &weights_cpu.cls4_w,
                SMART_TURN_CLS_H2,
                SMART_TURN_CLS_H1,
            )?,
            cls4_b: upload_f32_weights(dev, &weights_cpu.cls4_b)?,
            cls6_w: upload_plain(dev, &weights_cpu.cls6_w, 1, SMART_TURN_CLS_H2)?,
            cls6_b: upload_f32_weights(dev, &weights_cpu.cls6_b)?,
            seq_lens_400,
        };

        Ok(SmartTurnV3 {
            device,
            pool,
            ops,
            dsp,
            pipes,
            weights,
            preprocessor,
            threshold,
        })
    }

    /// Decision threshold (`0.5` by default).
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Extracts the `[80, 800]` Whisper mel spectrogram for `audio_16k`.
    pub fn extract_mel(&self, audio_16k: &[f32]) -> Result<Vec<f32>> {
        self.preprocessor.extract_mel(audio_16k)
    }

    fn launch_gelu_exact(&self, batch: &mut B::Batch, x: &View<B>, out: &View<B>) -> Result<()> {
        let n = x.len as u32;
        let pipe = self.pipes.pipe(
            GELU_EXACT_KERNEL.name,
            None,
            || GELU_EXACT_KERNEL.def(),
            &[],
            &[(Elem::F32, false), (Elem::U32, true)],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            GELU_EXACT_KERNEL.name,
            &pipe,
            &[Arg::Buf(x), Arg::scalar_u32(n)],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bias_act(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        bias: &View<B>,
        res: Option<&View<B>>,
        d: u32,
        act_mode: i32,
        out: &View<B>,
    ) -> Result<()> {
        let n = x.len as u32;
        let has_res = res.is_some();
        let res_view = res.unwrap_or(x);
        let pipe = self.pipes.pipe(
            BIAS_ACT_KERNEL.name,
            None,
            || BIAS_ACT_KERNEL.def(),
            &[
                ("ACT", TemplateValue::Int(act_mode)),
                ("HAS_RES", TemplateValue::Bool(has_res)),
            ],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            BIAS_ACT_KERNEL.name,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(bias),
                Arg::Buf(res_view),
                Arg::scalar_u32(d),
                Arg::scalar_u32(n),
            ],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    fn launch_conv2_to_seq_pos(
        &self,
        batch: &mut B::Batch,
        conv2: &View<B>,
        pos: &View<B>,
        c_dim: u32,
        t_len: u32,
        out: &View<B>,
    ) -> Result<()> {
        let pipe = self.pipes.pipe(
            CONV2_TO_SEQ_POS_KERNEL.name,
            None,
            || CONV2_TO_SEQ_POS_KERNEL.def(),
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            CONV2_TO_SEQ_POS_KERNEL.name,
            &pipe,
            &[
                Arg::Buf(conv2),
                Arg::Buf(pos),
                Arg::scalar_u32(c_dim),
                Arg::scalar_u32(t_len),
            ],
            &[out],
            [t_len, c_dim, 1],
            [64, 4, 1],
        )?;
        Ok(())
    }

    fn launch_attn_pool(
        &self,
        batch: &mut B::Batch,
        hidden: &View<B>,
        logits: &View<B>,
        seq_len: u32,
        d_model: u32,
        out: &View<B>,
    ) -> Result<()> {
        let pipe = self.pipes.pipe(
            ATTN_POOL_KERNEL.name,
            None,
            || ATTN_POOL_KERNEL.def(),
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            ATTN_POOL_KERNEL.name,
            &pipe,
            &[
                Arg::Buf(hidden),
                Arg::Buf(logits),
                Arg::scalar_u32(seq_len),
                Arg::scalar_u32(d_model),
            ],
            &[out],
            [d_model, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    fn run_gpu_forward(
        &self,
        mel_80x800: &[f32],
        capture_hidden: bool,
    ) -> Result<(TurnPrediction, Option<Vec<f32>>)> {
        let expected = SMART_TURN_N_MELS * SMART_TURN_N_FRAMES;
        if mel_80x800.len() != expected {
            return Err(EarError::Shape(format!(
                "smart-turn mel len {} != {expected} (80x800)",
                mel_80x800.len()
            )));
        }

        let dev = self.device.as_ref();
        let mel_bytes = f32_to_le_bytes(mel_80x800);
        let mel_buf = dev.alloc(mel_bytes.len() as u64, BufKind::Scratch)?;
        dev.write(&mel_buf, 0, &mel_bytes)?;
        let mel_v = View::new(mel_buf, Elem::F32, expected as u64);

        let logit_buf = dev.alloc(4, BufKind::Scratch)?;
        let logit_v = View::new(logit_buf.clone(), Elem::F32, 1);

        let t_enc = SMART_TURN_ENC_FRAMES;
        let d = SMART_TURN_D_MODEL;
        let td = (t_enc * d) as u64;
        let t_ffn = (t_enc * SMART_TURN_FFN_DIM) as u64;

        let hidden_out_buf = if capture_hidden {
            Some(dev.alloc(td * 4, BufKind::Scratch)?)
        } else {
            None
        };

        let mut batch = dev.begin();
        let w = &self.weights;

        // 1. Conv stem on GPU.
        let c1 = self
            .pool
            .view(dev, &mut batch, Elem::F32, (d * SMART_TURN_N_FRAMES) as u64)?;
        let c1_act =
            self.pool
                .view(dev, &mut batch, Elem::F32, (d * SMART_TURN_N_FRAMES) as u64)?;
        let c2 = self.pool.view(dev, &mut batch, Elem::F32, td)?;

        self.dsp.conv1d(
            &mut batch,
            &mel_v,
            SMART_TURN_N_FRAMES,
            &w.conv1_w,
            Some(&w.conv1_b),
            &Conv1dParams {
                c_in: SMART_TURN_N_MELS,
                c_out: d,
                kernel_size: 3,
                stride: 1,
                dilation: 1,
                groups: 1,
                padding: Conv1dPadding::same_zero(1),
            },
            &c1,
        )?;
        self.launch_gelu_exact(&mut batch, &c1, &c1_act)?;

        self.dsp.conv1d(
            &mut batch,
            &c1_act,
            SMART_TURN_N_FRAMES,
            &w.conv2_w,
            Some(&w.conv2_b),
            &Conv1dParams {
                c_in: d,
                c_out: d,
                kernel_size: 3,
                stride: 2,
                dilation: 1,
                groups: 1,
                padding: Conv1dPadding::same_zero(1),
            },
            &c2,
        )?;

        // 2. GELU + transpose [384, 400] -> [400, 384] + embed_positions into x_a.
        let x_a = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        let x_b = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        self.launch_conv2_to_seq_pos(
            &mut batch,
            &c2,
            &w.embed_positions,
            d as u32,
            t_enc as u32,
            &x_a,
        )?;

        // Reusable per-layer scratch buffers (automatic gpu-rt hazard barriers).
        let norm_buf = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        let q_raw = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        let q_buf = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        let k_buf = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        let v_raw = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        let v_buf = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        let attn_buf = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        let o_raw = self.pool.view(dev, &mut batch, Elem::F32, td)?;
        let ff_raw = self.pool.view(dev, &mut batch, Elem::F32, t_ffn)?;
        let ff_act = self.pool.view(dev, &mut batch, Elem::F32, t_ffn)?;

        let attn_params = BidirAttnParams {
            batch: 1,
            seq_len: t_enc as u32,
            num_q_heads: SMART_TURN_N_HEADS as u32,
            num_kv_heads: SMART_TURN_N_HEADS as u32,
            head_dim: SMART_TURN_HEAD_DIM as u32,
            scale: 1.0 / (SMART_TURN_HEAD_DIM as f32).sqrt(),
            window: None,
        };

        // 3. 4x pre-LN WhisperEncoderLayer.
        for layer in &w.layers {
            self.ops.layer_norm(
                &mut batch,
                &x_a,
                t_enc as u32,
                d as u32,
                &layer.self_attn_ln_w,
                &layer.self_attn_ln_b,
                SMART_TURN_LAYER_NORM_EPS,
                &norm_buf,
            )?;
            self.ops
                .matmul(&mut batch, &layer.q_w, &norm_buf, t_enc as u32, &q_raw)?;
            self.ops
                .matmul(&mut batch, &layer.k_w, &norm_buf, t_enc as u32, &k_buf)?;
            self.ops
                .matmul(&mut batch, &layer.v_w, &norm_buf, t_enc as u32, &v_raw)?;
            self.launch_bias_act(&mut batch, &q_raw, &layer.q_b, None, d as u32, 0, &q_buf)?;
            self.launch_bias_act(&mut batch, &v_raw, &layer.v_b, None, d as u32, 0, &v_buf)?;

            self.ops.bidir_attn(
                &mut batch,
                &q_buf,
                &k_buf,
                &v_buf,
                &w.seq_lens_400,
                &attn_params,
                &attn_buf,
            )?;
            self.ops
                .matmul(&mut batch, &layer.out_w, &attn_buf, t_enc as u32, &o_raw)?;
            self.launch_bias_act(
                &mut batch,
                &o_raw,
                &layer.out_b,
                Some(&x_a),
                d as u32,
                0,
                &x_b,
            )?;

            self.ops.layer_norm(
                &mut batch,
                &x_b,
                t_enc as u32,
                d as u32,
                &layer.final_ln_w,
                &layer.final_ln_b,
                SMART_TURN_LAYER_NORM_EPS,
                &norm_buf,
            )?;
            self.ops
                .matmul(&mut batch, &layer.fc1_w, &norm_buf, t_enc as u32, &ff_raw)?;
            self.launch_bias_act(
                &mut batch,
                &ff_raw,
                &layer.fc1_b,
                None,
                SMART_TURN_FFN_DIM as u32,
                1,
                &ff_act,
            )?;
            self.ops
                .matmul(&mut batch, &layer.fc2_w, &ff_act, t_enc as u32, &o_raw)?;
            self.launch_bias_act(
                &mut batch,
                &o_raw,
                &layer.fc2_b,
                Some(&x_b),
                d as u32,
                0,
                &x_a,
            )?;
        }

        // 4. Final encoder LayerNorm.
        let hidden_v = match &hidden_out_buf {
            Some(buf) => View::new(buf.clone(), Elem::F32, td),
            None => x_b.clone(),
        };
        self.ops.layer_norm(
            &mut batch,
            &x_a,
            t_enc as u32,
            d as u32,
            &w.enc_ln_w,
            &w.enc_ln_b,
            SMART_TURN_LAYER_NORM_EPS,
            &hidden_v,
        )?;

        // 5. Attention pooling.
        let pool0_raw = self.pool.view(
            dev,
            &mut batch,
            Elem::F32,
            (t_enc * SMART_TURN_POOL_DIM) as u64,
        )?;
        let pool0_act = self.pool.view(
            dev,
            &mut batch,
            Elem::F32,
            (t_enc * SMART_TURN_POOL_DIM) as u64,
        )?;
        let pool2_raw = self.pool.view(dev, &mut batch, Elem::F32, t_enc as u64)?;
        let pool2_v = self.pool.view(dev, &mut batch, Elem::F32, t_enc as u64)?;
        let pooled_v = self.pool.view(dev, &mut batch, Elem::F32, d as u64)?;

        self.ops
            .matmul(&mut batch, &w.pool0_w, &hidden_v, t_enc as u32, &pool0_raw)?;
        self.launch_bias_act(
            &mut batch,
            &pool0_raw,
            &w.pool0_b,
            None,
            SMART_TURN_POOL_DIM as u32,
            2,
            &pool0_act,
        )?;
        self.ops
            .matmul(&mut batch, &w.pool2_w, &pool0_act, t_enc as u32, &pool2_raw)?;
        self.launch_bias_act(&mut batch, &pool2_raw, &w.pool2_b, None, 1, 0, &pool2_v)?;
        self.launch_attn_pool(
            &mut batch,
            &hidden_v,
            &pool2_v,
            t_enc as u32,
            d as u32,
            &pooled_v,
        )?;

        // 6. Classifier MLP (rows = 1).
        let cls0_raw = self
            .pool
            .view(dev, &mut batch, Elem::F32, SMART_TURN_CLS_H1 as u64)?;
        let cls0_v = self
            .pool
            .view(dev, &mut batch, Elem::F32, SMART_TURN_CLS_H1 as u64)?;
        let cls1_ln = self
            .pool
            .view(dev, &mut batch, Elem::F32, SMART_TURN_CLS_H1 as u64)?;
        let cls1_act = self
            .pool
            .view(dev, &mut batch, Elem::F32, SMART_TURN_CLS_H1 as u64)?;
        let cls4_raw = self
            .pool
            .view(dev, &mut batch, Elem::F32, SMART_TURN_CLS_H2 as u64)?;
        let cls4_act = self
            .pool
            .view(dev, &mut batch, Elem::F32, SMART_TURN_CLS_H2 as u64)?;
        let cls6_raw = self.pool.view(dev, &mut batch, Elem::F32, 1)?;

        self.ops
            .matmul(&mut batch, &w.cls0_w, &pooled_v, 1, &cls0_raw)?;
        self.launch_bias_act(
            &mut batch,
            &cls0_raw,
            &w.cls0_b,
            None,
            SMART_TURN_CLS_H1 as u32,
            0,
            &cls0_v,
        )?;
        self.ops.layer_norm(
            &mut batch,
            &cls0_v,
            1,
            SMART_TURN_CLS_H1 as u32,
            &w.cls1_ln_w,
            &w.cls1_ln_b,
            SMART_TURN_LAYER_NORM_EPS,
            &cls1_ln,
        )?;
        self.launch_gelu_exact(&mut batch, &cls1_ln, &cls1_act)?;
        self.ops
            .matmul(&mut batch, &w.cls4_w, &cls1_act, 1, &cls4_raw)?;
        self.launch_bias_act(
            &mut batch,
            &cls4_raw,
            &w.cls4_b,
            None,
            SMART_TURN_CLS_H2 as u32,
            1,
            &cls4_act,
        )?;
        self.ops
            .matmul(&mut batch, &w.cls6_w, &cls4_act, 1, &cls6_raw)?;
        self.launch_bias_act(&mut batch, &cls6_raw, &w.cls6_b, None, 1, 0, &logit_v)?;

        let ticket = dev.commit(batch);
        dev.wait(ticket)?;

        let mut logit_bytes = [0u8; 4];
        dev.read(&logit_buf, 0, &mut logit_bytes)?;
        let logit = f32::from_le_bytes(logit_bytes);
        let probability = safe_sigmoid(logit);
        let pred = TurnPrediction {
            logit,
            probability,
            is_complete: probability > self.threshold,
        };

        let hidden = if let Some(buf) = hidden_out_buf {
            let mut raw = vec![0u8; (td * 4) as usize];
            dev.read(&buf, 0, &mut raw)?;
            let (chunks, _) = raw.as_chunks::<4>();
            Some(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
        } else {
            None
        };

        Ok((pred, hidden))
    }

    /// Runs Smart-Turn v3 on GPU from a precomputed `[80, 800]` mel spectrogram.
    pub fn forward_mel(&self, mel_80x800: &[f32]) -> Result<TurnPrediction> {
        Ok(self.run_gpu_forward(mel_80x800, false)?.0)
    }

    /// Runs Smart-Turn v3 on GPU and returns both the prediction and the `[400, 384]` encoder
    /// hidden state (for oracle parity verification).
    pub fn forward_mel_with_hidden(
        &self,
        mel_80x800: &[f32],
    ) -> Result<(TurnPrediction, Vec<f32>)> {
        let (pred, hidden) = self.run_gpu_forward(mel_80x800, true)?;
        Ok((pred, hidden.expect("hidden captured")))
    }

    /// End-to-end GPU prediction from raw `16 kHz` mono PCM.
    pub fn predict_audio(&self, audio_16k: &[f32]) -> Result<TurnPrediction> {
        let mel = self.extract_mel(audio_16k)?;
        self.forward_mel(&mel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        let mut x = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn synthetic_weights() -> SmartTurnWeightsCpu {
        let mut layers = Vec::with_capacity(SMART_TURN_N_LAYERS);
        for i in 0..SMART_TURN_N_LAYERS {
            let s = 100 + i * 31;
            layers.push(EncoderLayerWeightsCpu {
                self_attn_ln_w: vec![1.0; 384],
                self_attn_ln_b: vec![0.0; 384],
                q_w: det_vec(384 * 384, s + 1, 0.03),
                q_b: det_vec(384, s + 2, 0.01),
                k_w: det_vec(384 * 384, s + 3, 0.03),
                v_w: det_vec(384 * 384, s + 4, 0.03),
                v_b: det_vec(384, s + 5, 0.01),
                out_w: det_vec(384 * 384, s + 6, 0.03),
                out_b: det_vec(384, s + 7, 0.01),
                final_ln_w: vec![1.0; 384],
                final_ln_b: vec![0.0; 384],
                fc1_w: det_vec(1536 * 384, s + 8, 0.02),
                fc1_b: det_vec(1536, s + 9, 0.01),
                fc2_w: det_vec(384 * 1536, s + 10, 0.02),
                fc2_b: det_vec(384, s + 11, 0.01),
            });
        }
        SmartTurnWeightsCpu {
            conv1_w: det_vec(384 * 80 * 3, 1, 0.04),
            conv1_b: det_vec(384, 2, 0.01),
            conv2_w: det_vec(384 * 384 * 3, 3, 0.02),
            conv2_b: det_vec(384, 4, 0.01),
            embed_positions: det_vec(400 * 384, 5, 0.05),
            layers,
            enc_ln_w: vec![1.0; 384],
            enc_ln_b: vec![0.0; 384],
            pool0_w: det_vec(256 * 384, 6, 0.03),
            pool0_b: det_vec(256, 7, 0.01),
            pool2_w: det_vec(256, 8, 0.05),
            pool2_b: vec![0.02],
            cls0_w: det_vec(256 * 384, 9, 0.03),
            cls0_b: det_vec(256, 10, 0.01),
            cls1_ln_w: vec![1.0; 256],
            cls1_ln_b: vec![0.0; 256],
            cls4_w: det_vec(64 * 256, 11, 0.04),
            cls4_b: det_vec(64, 12, 0.01),
            cls6_w: det_vec(64, 13, 0.1),
            cls6_b: vec![0.15],
        }
    }

    fn write_synthetic_smart_turn_pack(dir: &Path, omit: Option<&str>) {
        let specs = required_smart_turn_specs();
        let mut sorted = BTreeMap::new();
        for (idx, (name, shape)) in specs.into_iter().enumerate() {
            if Some(name.as_str()) == omit {
                continue;
            }
            // Mirror real snapshot mixed `inner.` prefixing.
            let disk_name = if idx % 2 == 0 {
                format!("inner.{name}")
            } else {
                name
            };
            sorted.insert(disk_name, shape);
        }

        let mut header_map = serde_json::Map::new();
        let mut data = Vec::<u8>::new();
        let mut offset = 0usize;
        for (name, shape) in sorted {
            let elems: usize = shape.iter().map(|&d| d as usize).product();
            let byte_len = elems * 4;
            let start = offset;
            let end = offset + byte_len;
            offset = end;
            data.resize(end, 0);

            let mut info = serde_json::Map::new();
            info.insert("dtype".into(), serde_json::Value::String("F32".into()));
            info.insert(
                "shape".into(),
                serde_json::Value::Array(shape.into_iter().map(Into::into).collect()),
            );
            info.insert(
                "data_offsets".into(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header_map.insert(name, serde_json::Value::Object(info));
        }

        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();

        let cfg = serde_json::json!({
            "architecture": "smart_turn",
            "model_type": "smart_turn",
            "sample_rate": 16000,
            "max_audio_seconds": 8,
            "threshold": 0.5
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn smart_turn_admit_and_bill_strip_inner_prefix() {
        let tmp = tempfile::tempdir().unwrap();
        write_synthetic_smart_turn_pack(tmp.path(), None);

        let report = admit_smart_turn(tmp.path()).unwrap();
        assert_eq!(report.tensors, SMART_TURN_NUM_TENSORS);
        assert!(report.stripped_inner_prefix_count > 0);
        assert_eq!(report.sample_rate, 16_000);
        assert_eq!(report.max_audio_seconds, 8);
        assert!(report.weight_bytes > 30_000_000);

        let bill = bill_smart_turn(tmp.path()).unwrap();
        assert_eq!(bill.tensors, SMART_TURN_NUM_TENSORS);
        assert_eq!(bill.raw_weight_bytes, report.weight_bytes);
        assert!(bill.weight_bytes >= bill.raw_weight_bytes);
        assert_eq!(bill.total_bytes, bill.weight_bytes + bill.scratch_bytes);
    }

    #[test]
    fn smart_turn_admit_refuses_missing_tensor() {
        let tmp = tempfile::tempdir().unwrap();
        write_synthetic_smart_turn_pack(
            tmp.path(),
            Some("encoder.layers.2.self_attn.k_proj.weight"),
        );
        let err = admit_smart_turn(tmp.path()).unwrap_err();
        assert!(err.to_string().contains("k_proj.weight"), "got {err}");
    }

    #[test]
    fn smart_turn_audio_left_pad_tail_truncate_and_mel_shape() {
        // Short audio is LEFT-padded so non-zero signal sits at the tail.
        let short = vec![0.5_f32; 16_000];
        let norm = prepare_smart_turn_audio(&short);
        assert_eq!(norm.len(), SMART_TURN_MAX_SAMPLES);
        let mean: f64 = norm.iter().map(|&v| f64::from(v)).sum::<f64>() / (norm.len() as f64);
        let var: f64 = norm
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (norm.len() as f64);
        assert!(mean.abs() < 1e-5, "mean={mean}");
        assert!((var.sqrt() - 1.0).abs() < 1e-5, "std={}", var.sqrt());
        // Tail sample must be greater than leading zero-padded sample.
        assert!(norm[SMART_TURN_MAX_SAMPLES - 1] > norm[0]);

        // Long audio keeps trailing 128,000 samples.
        let mut long = vec![0.0_f32; 200_000];
        for (i, v) in long[180_000..].iter_mut().enumerate() {
            *v = (i as f32 * 0.02).sin();
        }
        let mel = extract_smart_turn_mel(&long).unwrap();
        assert_eq!(mel.len(), SMART_TURN_N_MELS * SMART_TURN_N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn smart_turn_gelu_exact_accuracy() {
        // Reference values from 0.5 * x * (1 + erf(x / sqrt(2))).
        let cases = [
            (-3.0_f32, -0.004_049_69_f32),
            (-1.0, -0.158_655_26),
            (0.0, 0.0),
            (0.5, 0.345_731_23),
            (1.0, 0.841_344_7),
            (3.0, 2.995_950_2),
        ];
        for (x, want) in cases {
            let got = gelu_exact(x);
            assert!(
                (got - want).abs() < 1e-5,
                "gelu_exact({x}) = {got}, want {want}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn smart_turn_metal_matches_cpu_twin() {
        let weights = synthetic_weights();
        let cpu = SmartTurnCpu::from_weights(weights.clone(), 0.5).unwrap();
        let dev = Arc::new(gpu_rt::metal().expect("Metal device"));
        let gpu = SmartTurnV3::from_weights(&weights, 0.5, dev).unwrap();

        let mel = det_vec(SMART_TURN_N_MELS * SMART_TURN_N_FRAMES, 777, 0.8);
        let (pred_cpu, hid_cpu) = cpu.forward_mel_with_hidden(&mel).unwrap();
        let (pred_gpu, hid_gpu) = gpu.forward_mel_with_hidden(&mel).unwrap();

        let max_hid_diff = hid_cpu
            .iter()
            .zip(hid_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let logit_diff = (pred_cpu.logit - pred_gpu.logit).abs();
        let prob_diff = (pred_cpu.probability - pred_gpu.probability).abs();

        assert!(
            max_hid_diff < 1e-4,
            "encoder hidden CPU vs Metal max_abs={max_hid_diff:e}"
        );
        assert!(
            logit_diff < 1e-4,
            "logit CPU ({}) vs Metal ({}) diff={logit_diff:e}",
            pred_cpu.logit,
            pred_gpu.logit
        );
        assert!(
            prob_diff < 1e-5,
            "prob CPU ({}) vs Metal ({}) diff={prob_diff:e}",
            pred_cpu.probability,
            pred_gpu.probability
        );
        assert_eq!(pred_cpu.is_complete, pred_gpu.is_complete);
    }
}
