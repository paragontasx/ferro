//! Clean-room Silero VAD (`vad_16k`, F32) admission, memory billing, and zero-allocation
//! streaming inference (`512` samples = `32 ms` @ `16 kHz`).
//!
//! Weight layout matches `mlx-community/silero-vad` safetensors directly (`[C_out, K, C_in]`),
//! executing activations in channels-last `[T, C]` order on the stack with zero per-chunk heap
//! allocations.

use std::path::Path;

use safetensors_mmap::{Dtype, Pack};
use serde::Deserialize;

use crate::error::{EarError, Result};

/// Sample rate for the `vad_16k` branch (Hz).
pub const SILERO_SAMPLE_RATE: u32 = 16_000;
/// Streaming chunk size (`32 ms` @ `16 kHz`).
pub const SILERO_CHUNK_SAMPLES: usize = 512;
/// Trailing context prepended to each chunk (`4 ms` @ `16 kHz`).
pub const SILERO_CONTEXT_SAMPLES: usize = 64;
/// Right-only reflect padding appended before `stft_conv`.
pub const SILERO_PAD_SAMPLES: usize = 64;
/// LSTM hidden and cell state dimension.
pub const SILERO_HIDDEN_SIZE: usize = 128;

const STFT_LEN: usize = 256;
const STFT_STRIDE: usize = 128;
const STFT_BINS: usize = 129;
const STFT_OUT_CH: usize = 258;
const WINDOW_LEN: usize = SILERO_CONTEXT_SAMPLES + SILERO_CHUNK_SAMPLES; // 576
const PADDED_LEN: usize = WINDOW_LEN + SILERO_PAD_SAMPLES; // 640
const STFT_FRAMES: usize = (PADDED_LEN - STFT_LEN) / STFT_STRIDE + 1; // 4

/// Required `vad_16k` tensors and their exact F32 shapes (`[C_out, K, C_in]` MLX conv layout).
const REQUIRED_16K_TENSORS: &[(&str, &[u64])] = &[
    ("vad_16k.stft_conv.weight", &[258, 256, 1]),
    ("vad_16k.conv1.weight", &[128, 3, 129]),
    ("vad_16k.conv1.bias", &[128]),
    ("vad_16k.conv2.weight", &[64, 3, 128]),
    ("vad_16k.conv2.bias", &[64]),
    ("vad_16k.conv3.weight", &[64, 3, 64]),
    ("vad_16k.conv3.bias", &[64]),
    ("vad_16k.conv4.weight", &[128, 3, 64]),
    ("vad_16k.conv4.bias", &[128]),
    ("vad_16k.lstm.Wx", &[512, 128]),
    ("vad_16k.lstm.Wh", &[512, 128]),
    ("vad_16k.lstm.bias", &[512]),
    ("vad_16k.final_conv.weight", &[1, 1, 128]),
    ("vad_16k.final_conv.bias", &[1]),
];

/// Stack working buffers used by [`SileroVad::step_chunk_512`] (bytes).
const SILERO_SCRATCH_BYTES: u64 =
    ((PADDED_LEN + STFT_FRAMES * STFT_BINS + 4 * 128 + 2 * 64 + 64 + 128 + 512) * 4) as u64;

/// Parsed configuration from `config.json` (when present).
#[derive(Clone, Debug, PartialEq)]
pub struct SileroConfig {
    pub model_type: String,
    pub threshold: f32,
    pub sample_rate: u32,
    pub chunk_size: usize,
    pub context_size: usize,
    pub pad: usize,
}

impl Default for SileroConfig {
    fn default() -> Self {
        SileroConfig {
            model_type: "silero_vad".into(),
            threshold: 0.5,
            sample_rate: SILERO_SAMPLE_RATE,
            chunk_size: SILERO_CHUNK_SAMPLES,
            context_size: SILERO_CONTEXT_SAMPLES,
            pad: SILERO_PAD_SAMPLES,
        }
    }
}

#[derive(Deserialize)]
struct RawSileroConfig {
    model_type: Option<String>,
    architecture: Option<String>,
    threshold: Option<f32>,
    branch_16k: Option<RawBranch16k>,
}

#[derive(Deserialize)]
struct RawBranch16k {
    sample_rate: Option<u32>,
    filter_length: Option<usize>,
    hop_length: Option<usize>,
    pad: Option<usize>,
    cutoff: Option<usize>,
    context_size: Option<usize>,
    chunk_size: Option<usize>,
}

/// Header-only admission report for a Silero VAD pack directory.
#[derive(Clone, Debug, PartialEq)]
pub struct SileroAdmitReport {
    pub tensors_total: usize,
    pub tensors_16k: usize,
    pub has_8k_branch: bool,
    pub pack_weight_bytes: u64,
    pub active_weight_bytes: u64,
    pub config: SileroConfig,
}

/// Memory bill for Silero VAD (`vad_16k`, CPU FP32).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SileroBill {
    /// Total tensor bytes across the safetensors pack on disk (both `vad_16k` and `vad_8k` if present).
    pub pack_weight_bytes: u64,
    /// Resident FP32 weight bytes for the loaded `vad_16k` branch.
    pub active_weight_bytes: u64,
    /// Bytes per streaming [`SileroVadState`] (`context[64] + h[128] + c[128]`).
    pub state_bytes: u64,
    /// Stack working bytes per chunk step.
    pub scratch_bytes: u64,
    /// Total resident RAM bill (`active_weight_bytes + state_bytes + scratch_bytes`).
    pub total_bytes: u64,
}

fn read_silero_config(dir: &Path) -> Result<SileroConfig> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.exists() {
        return Ok(SileroConfig::default());
    }
    let text = std::fs::read_to_string(&cfg_path).map_err(|e| EarError::io(&cfg_path, e))?;
    let raw: RawSileroConfig = serde_json::from_str(&text).map_err(|e| EarError::ConfigJson {
        path: cfg_path.clone(),
        message: e.to_string(),
    })?;

    let model_type = raw
        .model_type
        .or(raw.architecture)
        .unwrap_or_else(|| "silero_vad".into());
    if model_type != "silero_vad" {
        return Err(EarError::Admit(format!(
            "config.json model_type is `{model_type}`, expected `silero_vad`"
        )));
    }
    let mut cfg = SileroConfig {
        model_type,
        threshold: raw.threshold.unwrap_or(0.5),
        ..SileroConfig::default()
    };
    if let Some(b) = raw.branch_16k {
        if let Some(sr) = b.sample_rate
            && sr != SILERO_SAMPLE_RATE
        {
            return Err(EarError::Admit(format!(
                "branch_16k.sample_rate is {sr}, expected {SILERO_SAMPLE_RATE}"
            )));
        }
        if let Some(fl) = b.filter_length
            && fl != STFT_LEN
        {
            return Err(EarError::Admit(format!(
                "branch_16k.filter_length is {fl}, expected {STFT_LEN}"
            )));
        }
        if let Some(hl) = b.hop_length
            && hl != STFT_STRIDE
        {
            return Err(EarError::Admit(format!(
                "branch_16k.hop_length is {hl}, expected {STFT_STRIDE}"
            )));
        }
        if let Some(pad) = b.pad
            && pad != SILERO_PAD_SAMPLES
        {
            return Err(EarError::Admit(format!(
                "branch_16k.pad is {pad}, expected {SILERO_PAD_SAMPLES}"
            )));
        }
        if let Some(cut) = b.cutoff
            && cut != STFT_BINS
        {
            return Err(EarError::Admit(format!(
                "branch_16k.cutoff is {cut}, expected {STFT_BINS}"
            )));
        }
        if let Some(ctx) = b.context_size
            && ctx != SILERO_CONTEXT_SAMPLES
        {
            return Err(EarError::Admit(format!(
                "branch_16k.context_size is {ctx}, expected {SILERO_CONTEXT_SAMPLES}"
            )));
        }
        if let Some(cs) = b.chunk_size
            && cs != SILERO_CHUNK_SAMPLES
        {
            return Err(EarError::Admit(format!(
                "branch_16k.chunk_size is {cs}, expected {SILERO_CHUNK_SAMPLES}"
            )));
        }
        cfg.sample_rate = SILERO_SAMPLE_RATE;
        cfg.chunk_size = SILERO_CHUNK_SAMPLES;
        cfg.context_size = SILERO_CONTEXT_SAMPLES;
        cfg.pad = SILERO_PAD_SAMPLES;
    }
    Ok(cfg)
}

/// Validates a Silero VAD pack directory from `config.json` and safetensors headers alone
/// (never touches tensor bodies).
pub fn admit_silero(dir: &Path) -> Result<SileroAdmitReport> {
    let config = read_silero_config(dir)?;
    let pack = Pack::open(dir)?;

    let mut pack_weight_bytes = 0u64;
    let mut has_8k_branch = false;
    for id in pack.ids() {
        let ent = pack.entry(id);
        pack_weight_bytes += ent.len();
        if ent.name.starts_with("vad_8k.") {
            has_8k_branch = true;
        }
    }

    let mut active_weight_bytes = 0u64;
    for &(name, want_shape) in REQUIRED_16K_TENSORS {
        let id = pack
            .find(name)
            .ok_or_else(|| EarError::Admit(format!("missing required tensor `{name}`")))?;
        let ent = pack.entry(id);
        if ent.dtype != Some(Dtype::F32) {
            return Err(EarError::Admit(format!(
                "tensor `{name}` has dtype `{}`, expected `F32`",
                ent.dtype_raw
            )));
        }
        if ent.shape.as_slice() != want_shape {
            return Err(EarError::Admit(format!(
                "tensor `{name}` has shape {:?}, expected {:?}",
                ent.shape, want_shape
            )));
        }
        active_weight_bytes += ent.len();
    }

    Ok(SileroAdmitReport {
        tensors_total: pack.len(),
        tensors_16k: REQUIRED_16K_TENSORS.len(),
        has_8k_branch,
        pack_weight_bytes,
        active_weight_bytes,
        config,
    })
}

/// Computes the Silero VAD (`vad_16k`) memory bill from headers alone without loading weights.
pub fn bill_silero(dir: &Path) -> Result<SileroBill> {
    let report = admit_silero(dir)?;
    let state_bytes = ((SILERO_CONTEXT_SAMPLES + 2 * SILERO_HIDDEN_SIZE) * 4) as u64;
    let total_bytes = report.active_weight_bytes + state_bytes + SILERO_SCRATCH_BYTES;
    Ok(SileroBill {
        pack_weight_bytes: report.pack_weight_bytes,
        active_weight_bytes: report.active_weight_bytes,
        state_bytes,
        scratch_bytes: SILERO_SCRATCH_BYTES,
        total_bytes,
    })
}

/// Per-stream state for [`SileroVad`]: `64`-sample trailing audio context plus LSTM `(h, c)`.
#[derive(Clone, Debug, PartialEq)]
pub struct SileroVadState {
    context: [f32; SILERO_CONTEXT_SAMPLES],
    h: [f32; SILERO_HIDDEN_SIZE],
    c: [f32; SILERO_HIDDEN_SIZE],
}

impl Default for SileroVadState {
    fn default() -> Self {
        Self::new()
    }
}

impl SileroVadState {
    /// Creates a zero-initialized streaming state.
    pub fn new() -> Self {
        SileroVadState {
            context: [0.0; SILERO_CONTEXT_SAMPLES],
            h: [0.0; SILERO_HIDDEN_SIZE],
            c: [0.0; SILERO_HIDDEN_SIZE],
        }
    }

    /// Resets trailing context and LSTM `(h, c)` state to zeros.
    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    /// Current trailing audio context (`64` samples).
    pub fn context(&self) -> &[f32; SILERO_CONTEXT_SAMPLES] {
        &self.context
    }

    /// Current LSTM hidden state `h` (`128` elements).
    pub fn h(&self) -> &[f32; SILERO_HIDDEN_SIZE] {
        &self.h
    }

    /// Current LSTM cell state `c` (`128` elements).
    pub fn c(&self) -> &[f32; SILERO_HIDDEN_SIZE] {
        &self.c
    }
}

/// Raw FP32 weights for Silero VAD `vad_16k` in MLX `[C_out, K, C_in]` layout.
#[derive(Clone, Debug)]
pub struct SileroWeights {
    /// `[258, 256, 1]`
    pub stft_w: Vec<f32>,
    /// `[128, 3, 129]`
    pub conv1_w: Vec<f32>,
    /// `[128]`
    pub conv1_b: Vec<f32>,
    /// `[64, 3, 128]`
    pub conv2_w: Vec<f32>,
    /// `[64]`
    pub conv2_b: Vec<f32>,
    /// `[64, 3, 64]`
    pub conv3_w: Vec<f32>,
    /// `[64]`
    pub conv3_b: Vec<f32>,
    /// `[128, 3, 64]`
    pub conv4_w: Vec<f32>,
    /// `[128]`
    pub conv4_b: Vec<f32>,
    /// `[512, 128]` (`i, f, g, o`)
    pub lstm_wx: Vec<f32>,
    /// `[512, 128]` (`i, f, g, o`)
    pub lstm_wh: Vec<f32>,
    /// `[512]`
    pub lstm_bias: Vec<f32>,
    /// `[1, 1, 128]`
    pub final_w: Vec<f32>,
    /// `[1]`
    pub final_b: f32,
}

impl SileroWeights {
    fn validate(&self) -> Result<()> {
        let checks = [
            ("stft_w", self.stft_w.len(), STFT_OUT_CH * STFT_LEN),
            ("conv1_w", self.conv1_w.len(), 128 * 3 * 129),
            ("conv1_b", self.conv1_b.len(), 128),
            ("conv2_w", self.conv2_w.len(), 64 * 3 * 128),
            ("conv2_b", self.conv2_b.len(), 64),
            ("conv3_w", self.conv3_w.len(), 64 * 3 * 64),
            ("conv3_b", self.conv3_b.len(), 64),
            ("conv4_w", self.conv4_w.len(), 128 * 3 * 64),
            ("conv4_b", self.conv4_b.len(), 128),
            ("lstm_wx", self.lstm_wx.len(), 512 * 128),
            ("lstm_wh", self.lstm_wh.len(), 512 * 128),
            ("lstm_bias", self.lstm_bias.len(), 512),
            ("final_w", self.final_w.len(), 128),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(EarError::Shape(format!(
                    "silero `{name}` len {got} != expected {want}"
                )));
            }
        }
        Ok(())
    }
}

/// Loaded Silero VAD (`vad_16k`, FP32 CPU) engine.
#[derive(Clone, Debug)]
pub struct SileroVad {
    config: SileroConfig,
    w: SileroWeights,
}

fn read_f32_tensor(pack: &Pack, name: &str) -> Result<Vec<f32>> {
    let id = pack
        .find(name)
        .ok_or_else(|| EarError::Admit(format!("missing tensor `{name}`")))?;
    let bytes = pack.bytes(id);
    if !bytes.len().is_multiple_of(4) {
        return Err(EarError::Admit(format!(
            "tensor `{name}` byte length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let n = a.len();
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        acc += a[i] * b[i];
    }
    acc
}

/// Channels-last Conv1d (`k = 3`, `pad = 1`, zero padding) + ReLU using MLX `[C_out, 3, C_in]` weights.
#[allow(clippy::too_many_arguments)]
fn conv1d_k3_p1_relu(
    x: &[f32],
    t_in: usize,
    c_in: usize,
    w: &[f32],
    bias: &[f32],
    c_out: usize,
    stride: usize,
    out: &mut [f32],
) {
    let t_out = (t_in + 2 - 3) / stride + 1;
    debug_assert_eq!(x.len(), t_in * c_in);
    debug_assert_eq!(w.len(), c_out * 3 * c_in);
    debug_assert_eq!(bias.len(), c_out);
    debug_assert_eq!(out.len(), t_out * c_out);

    for to in 0..t_out {
        let center = to * stride;
        let has_prev = center > 0;
        let has_next = center + 1 < t_in;
        let x_prev = if has_prev {
            &x[(center - 1) * c_in..center * c_in]
        } else {
            &[]
        };
        let x_cur = &x[center * c_in..(center + 1) * c_in];
        let x_next = if has_next {
            &x[(center + 1) * c_in..(center + 2) * c_in]
        } else {
            &[]
        };
        let out_row = &mut out[to * c_out..(to + 1) * c_out];

        for co in 0..c_out {
            let w_base = co * 3 * c_in;
            let mut acc = bias[co];
            if has_prev {
                acc += dot_f32(x_prev, &w[w_base..w_base + c_in]);
            }
            acc += dot_f32(x_cur, &w[w_base + c_in..w_base + 2 * c_in]);
            if has_next {
                acc += dot_f32(x_next, &w[w_base + 2 * c_in..w_base + 3 * c_in]);
            }
            out_row[co] = acc.max(0.0);
        }
    }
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

impl SileroVad {
    /// Validates headers and loads the `vad_16k` F32 weights from a snapshot directory.
    pub fn load(dir: &Path) -> Result<Self> {
        let report = admit_silero(dir)?;
        let pack = Pack::open(dir)?;

        let final_b_vec = read_f32_tensor(&pack, "vad_16k.final_conv.bias")?;
        let w = SileroWeights {
            stft_w: read_f32_tensor(&pack, "vad_16k.stft_conv.weight")?,
            conv1_w: read_f32_tensor(&pack, "vad_16k.conv1.weight")?,
            conv1_b: read_f32_tensor(&pack, "vad_16k.conv1.bias")?,
            conv2_w: read_f32_tensor(&pack, "vad_16k.conv2.weight")?,
            conv2_b: read_f32_tensor(&pack, "vad_16k.conv2.bias")?,
            conv3_w: read_f32_tensor(&pack, "vad_16k.conv3.weight")?,
            conv3_b: read_f32_tensor(&pack, "vad_16k.conv3.bias")?,
            conv4_w: read_f32_tensor(&pack, "vad_16k.conv4.weight")?,
            conv4_b: read_f32_tensor(&pack, "vad_16k.conv4.bias")?,
            lstm_wx: read_f32_tensor(&pack, "vad_16k.lstm.Wx")?,
            lstm_wh: read_f32_tensor(&pack, "vad_16k.lstm.Wh")?,
            lstm_bias: read_f32_tensor(&pack, "vad_16k.lstm.bias")?,
            final_w: read_f32_tensor(&pack, "vad_16k.final_conv.weight")?,
            final_b: final_b_vec[0],
        };
        w.validate()?;
        Ok(SileroVad {
            config: report.config,
            w,
        })
    }

    /// Constructs a `SileroVad` from explicit weights (primarily for unit tests).
    pub fn from_weights(weights: SileroWeights, config: SileroConfig) -> Result<Self> {
        weights.validate()?;
        Ok(SileroVad { config, w: weights })
    }

    /// Model configuration loaded from `config.json` (or default 16 kHz settings).
    pub fn config(&self) -> &SileroConfig {
        &self.config
    }

    /// Processes one exact `512`-sample (`32 ms` @ `16 kHz`) chunk with zero heap allocations,
    /// advancing `state` and returning speech probability `p in [0, 1]`.
    pub fn step_frame_512(
        &self,
        state: &mut SileroVadState,
        chunk_512: &[f32; SILERO_CHUNK_SAMPLES],
    ) -> f32 {
        // 1. Prepend 64-sample context -> 576, and update context = chunk[-64..].
        let mut padded = [0.0_f32; PADDED_LEN];
        padded[..SILERO_CONTEXT_SAMPLES].copy_from_slice(&state.context);
        padded[SILERO_CONTEXT_SAMPLES..WINDOW_LEN].copy_from_slice(chunk_512);
        state
            .context
            .copy_from_slice(&chunk_512[SILERO_CHUNK_SAMPLES - SILERO_CONTEXT_SAMPLES..]);

        // 2. Right-only reflect pad 64: window[574], window[573], ..., window[511].
        for i in 0..SILERO_PAD_SAMPLES {
            padded[WINDOW_LEN + i] = padded[WINDOW_LEN - 2 - i];
        }

        // 3. Pre-baked STFT Conv1d (1 -> 258, k=256, s=128) -> [4, 258] -> mag [4, 129].
        let mut mag = [0.0_f32; STFT_FRAMES * STFT_BINS];
        for t in 0..STFT_FRAMES {
            let win = &padded[t * STFT_STRIDE..t * STFT_STRIDE + STFT_LEN];
            let mag_row = &mut mag[t * STFT_BINS..(t + 1) * STFT_BINS];
            for (f, slot) in mag_row.iter_mut().enumerate() {
                let re = dot_f32(win, &self.w.stft_w[f * STFT_LEN..(f + 1) * STFT_LEN]);
                let im_idx = STFT_BINS + f;
                let im = dot_f32(
                    win,
                    &self.w.stft_w[im_idx * STFT_LEN..(im_idx + 1) * STFT_LEN],
                );
                *slot = (re * re + im * im).sqrt();
            }
        }

        // 4. 4x Conv1d + ReLU:
        //    conv1 (129->128, s=1, T=4->4)
        //    conv2 (128->64,  s=2, T=4->2)
        //    conv3 (64->64,   s=2, T=2->1)
        //    conv4 (64->128,  s=1, T=1->1)
        let mut c1 = [0.0_f32; 4 * 128];
        conv1d_k3_p1_relu(
            &mag,
            4,
            129,
            &self.w.conv1_w,
            &self.w.conv1_b,
            128,
            1,
            &mut c1,
        );

        let mut c2 = [0.0_f32; 2 * 64];
        conv1d_k3_p1_relu(
            &c1,
            4,
            128,
            &self.w.conv2_w,
            &self.w.conv2_b,
            64,
            2,
            &mut c2,
        );

        let mut c3 = [0.0_f32; 64];
        conv1d_k3_p1_relu(&c2, 2, 64, &self.w.conv3_w, &self.w.conv3_b, 64, 2, &mut c3);

        let mut c4 = [0.0_f32; 128];
        conv1d_k3_p1_relu(
            &c3,
            1,
            64,
            &self.w.conv4_w,
            &self.w.conv4_b,
            128,
            1,
            &mut c4,
        );

        // 5. 1-layer LSTM (128 -> 128, gate order i, f, g, o).
        let mut gates = [0.0_f32; 4 * SILERO_HIDDEN_SIZE];
        for (g, slot) in gates.iter_mut().enumerate() {
            let row = g * SILERO_HIDDEN_SIZE;
            let wx = &self.w.lstm_wx[row..row + SILERO_HIDDEN_SIZE];
            let wh = &self.w.lstm_wh[row..row + SILERO_HIDDEN_SIZE];
            *slot = self.w.lstm_bias[g] + dot_f32(&c4, wx) + dot_f32(&state.h, wh);
        }

        for j in 0..SILERO_HIDDEN_SIZE {
            let i_g = safe_sigmoid(gates[j]);
            let f_g = safe_sigmoid(gates[SILERO_HIDDEN_SIZE + j]);
            let g_g = gates[2 * SILERO_HIDDEN_SIZE + j].tanh();
            let o_g = safe_sigmoid(gates[3 * SILERO_HIDDEN_SIZE + j]);
            let c_new = f_g * state.c[j] + i_g * g_g;
            let h_new = o_g * c_new.tanh();
            state.c[j] = c_new;
            state.h[j] = h_new;
        }

        // 6. ReLU(h) -> final_conv(128 -> 1) -> sigmoid.
        let mut logit = self.w.final_b;
        for j in 0..SILERO_HIDDEN_SIZE {
            let rh = state.h[j].max(0.0);
            logit += rh * self.w.final_w[j];
        }
        safe_sigmoid(logit)
    }

    /// Processes a `512`-sample slice (`32 ms` @ `16 kHz`), returning `Err(EarError::Shape)` if
    /// `chunk_512.len() != 512`.
    pub fn step_chunk_512(&self, state: &mut SileroVadState, chunk_512: &[f32]) -> Result<f32> {
        let arr: &[f32; SILERO_CHUNK_SAMPLES] = chunk_512.try_into().map_err(|_| {
            EarError::Shape(format!(
                "silero chunk length {} != {SILERO_CHUNK_SAMPLES}",
                chunk_512.len()
            ))
        })?;
        Ok(self.step_frame_512(state, arr))
    }

    /// Runs streaming inference over an entire `16 kHz` waveform from a fresh zero state,
    /// right-zero-padding any trailing partial chunk to `512` samples.
    pub fn predict_proba(&self, audio_16k: &[f32]) -> Result<Vec<f32>> {
        if audio_16k.is_empty() {
            return Ok(Vec::new());
        }
        let n_chunks = audio_16k.len().div_ceil(SILERO_CHUNK_SAMPLES);
        let mut state = SileroVadState::new();
        let mut probs = Vec::with_capacity(n_chunks);
        let mut tail = [0.0_f32; SILERO_CHUNK_SAMPLES];

        for idx in 0..n_chunks {
            let start = idx * SILERO_CHUNK_SAMPLES;
            let end = (start + SILERO_CHUNK_SAMPLES).min(audio_16k.len());
            let p = if end - start == SILERO_CHUNK_SAMPLES {
                let slice: &[f32; SILERO_CHUNK_SAMPLES] =
                    audio_16k[start..end].try_into().expect("exact 512 slice");
                self.step_frame_512(&mut state, slice)
            } else {
                tail.fill(0.0);
                tail[..end - start].copy_from_slice(&audio_16k[start..end]);
                self.step_frame_512(&mut state, &tail)
            };
            probs.push(p);
        }
        Ok(probs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn write_synthetic_silero_pack(dir: &Path, include_8k: bool, omit: Option<&str>) {
        let mut header_map = serde_json::Map::new();
        let mut data = Vec::<u8>::new();
        let mut entries: Vec<(&str, Vec<u64>)> = REQUIRED_16K_TENSORS
            .iter()
            .filter(|(name, _)| Some(*name) != omit)
            .map(|(name, shape)| (*name, shape.to_vec()))
            .collect();
        if include_8k {
            entries.push(("vad_8k.stft_conv.weight", vec![130, 128, 1]));
        }

        let mut offset = 0usize;
        let mut sorted = BTreeMap::new();
        for (name, shape) in entries {
            sorted.insert(name, shape);
        }
        for (name, shape) in sorted {
            let elems: usize = shape.iter().map(|&d| d as usize).product();
            let byte_len = elems * 4;
            let start = offset;
            let end = offset + byte_len;
            offset = end;
            // Deterministic small weights so forward outputs stay finite and non-trivial.
            for i in 0..elems {
                let v = if name.ends_with(".bias") {
                    0.01 * ((i % 7) as f32 - 3.0)
                } else {
                    0.005 * (((i * 13 + name.len()) % 11) as f32 - 5.0)
                };
                data.extend_from_slice(&v.to_le_bytes());
            }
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
            header_map.insert(name.into(), serde_json::Value::Object(info));
        }

        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();

        let cfg = serde_json::json!({
            "model_type": "silero_vad",
            "threshold": 0.5,
            "branch_16k": {
                "sample_rate": 16000,
                "filter_length": 256,
                "hop_length": 128,
                "pad": 64,
                "cutoff": 129,
                "context_size": 64,
                "chunk_size": 512
            }
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn silero_admit_bill_and_synthetic_streaming() {
        let tmp = tempfile::tempdir().unwrap();
        write_synthetic_silero_pack(tmp.path(), true, None);

        let report = admit_silero(tmp.path()).unwrap();
        assert_eq!(report.tensors_16k, 14);
        assert_eq!(report.tensors_total, 15);
        assert!(report.has_8k_branch);
        assert!(report.active_weight_bytes > 0);
        assert!(report.pack_weight_bytes > report.active_weight_bytes);

        let bill = bill_silero(tmp.path()).unwrap();
        assert_eq!(bill.active_weight_bytes, report.active_weight_bytes);
        assert_eq!(bill.state_bytes, (64 + 256) * 4);
        assert_eq!(
            bill.total_bytes,
            bill.active_weight_bytes + bill.state_bytes + bill.scratch_bytes
        );

        let vad = SileroVad::load(tmp.path()).unwrap();
        let mut st = SileroVadState::new();
        let mut chunk = vec![0.0_f32; 512];
        for (i, v) in chunk.iter_mut().enumerate() {
            *v = (i as f32 * 0.05).sin() * 0.25;
        }
        let p0 = vad.step_chunk_512(&mut st, &chunk).unwrap();
        let p1 = vad.step_chunk_512(&mut st, &chunk).unwrap();
        assert!((0.0..=1.0).contains(&p0));
        assert!((0.0..=1.0).contains(&p1));
        assert_eq!(&st.context()[..], &chunk[512 - 64..]);

        // Reset reproduces the exact first-chunk probability.
        st.reset();
        assert!(st.h().iter().all(|&x| x == 0.0));
        assert!(st.c().iter().all(|&x| x == 0.0));
        let p0_again = vad.step_chunk_512(&mut st, &chunk).unwrap();
        assert_eq!(p0, p0_again);

        // Wrong chunk length is rejected cleanly.
        assert!(vad.step_chunk_512(&mut st, &chunk[..511]).is_err());

        // predict_proba matches sequential step_chunk_512 with trailing zero pad.
        let mut audio = Vec::with_capacity(700);
        audio.extend_from_slice(&chunk);
        audio.extend_from_slice(&chunk[..188]);
        let batch_probs = vad.predict_proba(&audio).unwrap();
        assert_eq!(batch_probs.len(), 2);
        assert_eq!(batch_probs[0], p0);
    }

    #[test]
    fn silero_admit_refuses_missing_tensor() {
        let tmp = tempfile::tempdir().unwrap();
        write_synthetic_silero_pack(tmp.path(), false, Some("vad_16k.lstm.Wh"));
        let err = admit_silero(tmp.path()).unwrap_err();
        assert!(
            err.to_string().contains("vad_16k.lstm.Wh"),
            "unexpected error: {err}"
        );
    }
}
