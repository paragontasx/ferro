//! Clean-room ECAPA-TDNN speaker encoder + LRU voice-clone embedding cache for
//! `Qwen3-TTS-12Hz-1.7B-Base` (and `0.6B-Base`).
//!
//! Computes a single `[enc_dim]` (`2048` for `1.7B-Base`, `1024` for `0.6B-Base`) speaker
//! embedding from a 3–15 s mono `24 kHz` reference WAV clip via:
//! 1. `128`-mel Slaney log-spectrogram (`n_fft=1024, hop=256, win=1024, fmin=0, fmax=12000`).
//! 2. `blocks.0`: reflect-padded `TDNNBlock(128 -> 512, k=5, d=1)` + ReLU.
//! 3. `blocks.1..=3`: `SE-Res2NetBlock(512, k=3, d=[2,3,4], scale=8, se_ch=128)`.
//! 4. `mfa`: `TDNNBlock(1536 -> 1536, k=1)` + ReLU over `[h1, h2, h3]`.
//! 5. `asp`: `AttentiveStatisticsPooling(1536 -> 128 -> 1536)` -> `[3072]`.
//! 6. `fc`: linear `3072 -> enc_dim` + bias.
//!
//! Cached by `sha256(wav_bytes)` in [`SpeakerEmbedCache`] (`capacity = 8`) so warm voice-cloned
//! turns incur `0.0 ms` speaker-encoder overhead!

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use audio_dsp::resample::RationalResampler;
use audio_dsp::stft::{
    MelConfig, MelFilterbank, MelNorm, MelScale, PadMode, StftConfig, StftPlan, WindowKind,
};
use half::bf16;
use safetensors_mmap::{Dtype, Shard, TensorEntry};
use sha2::{Digest, Sha256};

use crate::config::{SAMPLE_RATE, SpeakerEncoderConfig};
use crate::error::{Qwen3TtsError, Result};

/// Maximum reference audio duration fed to the speaker encoder (`15 s`; 3 s is standard).
pub const MAX_CLONE_AUDIO_SECS: f32 = 15.0;

/// Default LRU capacity for cached speaker embeddings.
pub const DEFAULT_SPEAKER_CACHE_CAPACITY: usize = 8;

#[derive(Clone)]
struct Conv1dCpu {
    weight: Vec<f32>, // [c_out, c_in, k]
    bias: Vec<f32>,   // [c_out]
    c_in: usize,
    c_out: usize,
    k_size: usize,
    dilation: usize,
}

impl Conv1dCpu {
    fn load(
        shard: &Shard,
        index: &BTreeMap<&str, &TensorEntry>,
        prefix: &str,
        dilation: usize,
    ) -> Result<Self> {
        let (w, w_shape) = read_tensor_f32(shard, index, &format!("{prefix}.weight"))?;
        let (b, b_shape) = read_tensor_f32(shard, index, &format!("{prefix}.bias"))?;
        if w_shape.len() != 3 || b_shape.len() != 1 || w_shape[0] != b_shape[0] {
            return Err(Qwen3TtsError::Admission(format!(
                "invalid speaker_encoder conv `{prefix}`: w={w_shape:?}, b={b_shape:?}"
            )));
        }
        Ok(Self {
            weight: w,
            bias: b,
            c_out: w_shape[0],
            c_in: w_shape[1],
            k_size: w_shape[2],
            dilation,
        })
    }

    /// Reflect-padded same-length 1D convolution over NCL `[c_in, t_len]` -> `[c_out, t_len]`.
    fn forward_reflect(&self, x: &[f32], t_len: usize) -> Vec<f32> {
        let pad = ((self.k_size - 1) * self.dilation) / 2;
        let mut out = vec![0.0f32; self.c_out * t_len];
        for co in 0..self.c_out {
            let b = self.bias[co];
            let out_row = &mut out[co * t_len..(co + 1) * t_len];
            out_row.fill(b);
            for ci in 0..self.c_in {
                let x_row = &x[ci * t_len..(ci + 1) * t_len];
                let w_row = &self.weight
                    [(co * self.c_in + ci) * self.k_size..(co * self.c_in + ci + 1) * self.k_size];
                if self.k_size == 1 {
                    let w0 = w_row[0];
                    for t in 0..t_len {
                        out_row[t] += x_row[t] * w0;
                    }
                } else {
                    for (k, &wk) in w_row.iter().enumerate() {
                        let offset = (k * self.dilation) as isize - pad as isize;
                        for (t, out_val) in out_row.iter_mut().enumerate() {
                            let idx = reflect_idx(t as isize + offset, t_len);
                            *out_val += x_row[idx] * wk;
                        }
                    }
                }
            }
        }
        out
    }

    fn forward_reflect_relu(&self, x: &[f32], t_len: usize) -> Vec<f32> {
        let mut y = self.forward_reflect(x, t_len);
        for v in &mut y {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        y
    }
}

#[inline]
fn reflect_idx(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * (len - 1)) as isize;
    let m = idx.rem_euclid(period) as usize;
    if m < len { m } else { (period as usize) - m }
}

struct SeRes2NetBlock {
    tdnn1: Conv1dCpu,
    res2net_convs: Vec<Conv1dCpu>,
    tdnn2: Conv1dCpu,
    se_conv1: Conv1dCpu,
    se_conv2: Conv1dCpu,
    scale: usize,
}

impl SeRes2NetBlock {
    fn forward(&self, x: &[f32], t_len: usize) -> Vec<f32> {
        let h1 = self.tdnn1.forward_reflect_relu(x, t_len);
        let c_total = self.tdnn1.c_out;
        let c_sub = c_total / self.scale;

        // Res2Net multi-scale hierarchical split-transform-merge.
        let mut y_chunks: Vec<Vec<f32>> = Vec::with_capacity(self.scale);
        // Chunk 0 passes through directly.
        y_chunks.push(h1[0..c_sub * t_len].to_vec());
        for s in 1..self.scale {
            let chunk = &h1[s * c_sub * t_len..(s + 1) * c_sub * t_len];
            let conv_in = if s == 1 {
                chunk.to_vec()
            } else {
                let prev = &y_chunks[s - 1];
                chunk
                    .iter()
                    .zip(prev.iter())
                    .map(|(&a, &b)| a + b)
                    .collect()
            };
            let ys = self.res2net_convs[s - 1].forward_reflect_relu(&conv_in, t_len);
            y_chunks.push(ys);
        }
        let mut h2 = Vec::with_capacity(c_total * t_len);
        for yc in y_chunks {
            h2.extend_from_slice(&yc);
        }

        let mut h3 = self.tdnn2.forward_reflect_relu(&h2, t_len);

        // Squeeze-and-Excitation temporal pooling -> 1x1 conv -> ReLU -> 1x1 conv -> sigmoid.
        let mut mean = vec![0.0f32; c_total];
        let inv_t = 1.0f32 / (t_len.max(1) as f32);
        for c in 0..c_total {
            let row = &h3[c * t_len..(c + 1) * t_len];
            mean[c] = row.iter().sum::<f32>() * inv_t;
        }
        let se1 = self.se_conv1.forward_reflect_relu(&mean, 1);
        let se2 = self.se_conv2.forward_reflect(&se1, 1);
        for c in 0..c_total {
            let g = 1.0f32 / (1.0f32 + (-se2[c]).exp());
            let row = &mut h3[c * t_len..(c + 1) * t_len];
            let x_row = &x[c * t_len..(c + 1) * t_len];
            for t in 0..t_len {
                row[t] = row[t] * g + x_row[t];
            }
        }
        h3
    }
}

/// Clean-room CPU ECAPA-TDNN speaker encoder for `Qwen3-TTS-12Hz-1.7B-Base` / `0.6B-Base`.
pub struct SpeakerEncoder {
    pub cfg: SpeakerEncoderConfig,
    mel_fb: MelFilterbank,
    block0: Conv1dCpu,
    res_blocks: Vec<SeRes2NetBlock>,
    mfa: Conv1dCpu,
    asp_tdnn: Conv1dCpu,
    asp_conv: Conv1dCpu,
    fc: Conv1dCpu,
}

impl SpeakerEncoder {
    /// Loads `speaker_encoder.*` tensors from an opened `model.safetensors` shard.
    pub fn load(
        shard: &Shard,
        index: &BTreeMap<&str, &TensorEntry>,
        cfg: &SpeakerEncoderConfig,
    ) -> Result<Self> {
        let mel_fb = MelFilterbank::new(MelConfig {
            sample_rate: cfg.sample_rate,
            n_fft: 1024,
            n_mels: cfg.mel_dim,
            f_min: 0.0,
            f_max: (cfg.sample_rate / 2) as f64,
            scale: MelScale::Slaney,
            norm: MelNorm::Slaney,
        })?;

        let block0 = Conv1dCpu::load(shard, index, "speaker_encoder.blocks.0.conv", 1)?;
        let n_res = cfg.enc_channels.len().saturating_sub(2);
        let mut res_blocks = Vec::with_capacity(n_res);
        for bi in 0..n_res {
            let p = format!("speaker_encoder.blocks.{}", bi + 1);
            let dil = cfg.enc_dilations.get(bi + 1).copied().unwrap_or(bi + 2);
            let tdnn1 = Conv1dCpu::load(shard, index, &format!("{p}.tdnn1.conv"), 1)?;
            let mut res2net_convs = Vec::with_capacity(cfg.enc_res2net_scale - 1);
            for s in 0..(cfg.enc_res2net_scale - 1) {
                res2net_convs.push(Conv1dCpu::load(
                    shard,
                    index,
                    &format!("{p}.res2net_block.blocks.{s}.conv"),
                    dil,
                )?);
            }
            let tdnn2 = Conv1dCpu::load(shard, index, &format!("{p}.tdnn2.conv"), 1)?;
            let se_conv1 = Conv1dCpu::load(shard, index, &format!("{p}.se_block.conv1"), 1)?;
            let se_conv2 = Conv1dCpu::load(shard, index, &format!("{p}.se_block.conv2"), 1)?;
            res_blocks.push(SeRes2NetBlock {
                tdnn1,
                res2net_convs,
                tdnn2,
                se_conv1,
                se_conv2,
                scale: cfg.enc_res2net_scale,
            });
        }
        let mfa = Conv1dCpu::load(shard, index, "speaker_encoder.mfa.conv", 1)?;
        let asp_tdnn = Conv1dCpu::load(shard, index, "speaker_encoder.asp.tdnn.conv", 1)?;
        let asp_conv = Conv1dCpu::load(shard, index, "speaker_encoder.asp.conv", 1)?;
        let fc = Conv1dCpu::load(shard, index, "speaker_encoder.fc", 1)?;

        Ok(Self {
            cfg: cfg.clone(),
            mel_fb,
            block0,
            res_blocks,
            mfa,
            asp_tdnn,
            asp_conv,
            fc,
        })
    }

    /// Computes `[mel_dim, T]` log-mel spectrogram from mono `24 kHz` PCM.
    pub fn extract_log_mel(&self, pcm_24k: &[f32]) -> Result<(Vec<f32>, usize)> {
        if pcm_24k.is_empty() {
            return Err(Qwen3TtsError::InvalidInput(
                "cannot extract speaker embedding from empty audio".into(),
            ));
        }
        let stft_cfg = StftConfig {
            n_fft: 1024,
            hop_length: 256,
            win_length: 1024,
            window: WindowKind::Periodic,
            center: true,
            pad_mode: PadMode::Reflect,
        };
        let plan = StftPlan::new(stft_cfg)?;
        let spec = plan.stft(pcm_24k)?;
        let mag: Vec<f32> = spec
            .data
            .iter()
            .map(|c| (c.norm_sq() + 1e-9).sqrt())
            .collect();
        let mel = self.mel_fb.apply_log_mel(&mag, spec.n_frames, 1e-5)?;
        Ok((mel, spec.n_frames))
    }

    /// Runs the full ECAPA-TDNN speaker encoder on mono `24 kHz` PCM -> `[enc_dim]` F32 embedding.
    pub fn encode_pcm_24k(&self, pcm_24k: &[f32]) -> Result<Vec<f32>> {
        let max_samples = (MAX_CLONE_AUDIO_SECS * self.cfg.sample_rate as f32) as usize;
        let clipped = if pcm_24k.len() > max_samples {
            &pcm_24k[..max_samples]
        } else {
            pcm_24k
        };
        let (mel, t_len) = self.extract_log_mel(clipped)?;
        Ok(self.forward_mel(&mel, t_len))
    }

    /// Runs ECAPA-TDNN directly on `[mel_dim, t_len]` log-mel features -> `[enc_dim]` F32 embedding.
    pub fn forward_mel(&self, mel: &[f32], t_len: usize) -> Vec<f32> {
        let mut h = self.block0.forward_reflect_relu(mel, t_len);
        let mut block_outs: Vec<Vec<f32>> = Vec::with_capacity(self.res_blocks.len());
        for blk in &self.res_blocks {
            h = blk.forward(&h, t_len);
            block_outs.push(h.clone());
        }
        // Concat all SE-Res2Net outputs along channels -> MFA.
        let mut mfa_in = Vec::with_capacity(self.mfa.c_in * t_len);
        for bo in block_outs {
            mfa_in.extend_from_slice(&bo);
        }
        let mfa_out = self.mfa.forward_reflect_relu(&mfa_in, t_len);
        let c = self.mfa.c_out;

        // Attentive Statistics Pooling: concat [x, mean, std] -> [3*c, t_len].
        let inv_t = 1.0f32 / (t_len.max(1) as f32);
        let mut asp_in = vec![0.0f32; 3 * c * t_len];
        asp_in[0..c * t_len].copy_from_slice(&mfa_out);
        for ch in 0..c {
            let row = &mfa_out[ch * t_len..(ch + 1) * t_len];
            let mean = row.iter().sum::<f32>() * inv_t;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_t;
            let std = (var + 1e-12).sqrt();
            asp_in[(c + ch) * t_len..(c + ch + 1) * t_len].fill(mean);
            asp_in[(2 * c + ch) * t_len..(2 * c + ch + 1) * t_len].fill(std);
        }

        let mut att = self.asp_tdnn.forward_reflect_relu(&asp_in, t_len);
        for v in &mut att {
            *v = v.tanh();
        }
        let att_logits = self.asp_conv.forward_reflect(&att, t_len); // [c, t_len]

        // Softmax over time per channel -> weighted mean & weighted std -> [2*c, 1].
        let mut pooled = vec![0.0f32; 2 * c];
        for ch in 0..c {
            let l_row = &att_logits[ch * t_len..(ch + 1) * t_len];
            let x_row = &mfa_out[ch * t_len..(ch + 1) * t_len];
            let mx = l_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut w_sum = 0.0f64;
            let mut weights = vec![0.0f64; t_len];
            for (w, &l) in weights.iter_mut().zip(l_row.iter()) {
                let e = f64::from(l - mx).exp();
                *w = e;
                w_sum += e;
            }
            let inv_w = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 };
            let mut w_mean = 0.0f64;
            for (&w, &x) in weights.iter().zip(x_row.iter()) {
                w_mean += (w * inv_w) * f64::from(x);
            }
            let mut w_var = 0.0f64;
            for (&w, &x) in weights.iter().zip(x_row.iter()) {
                let diff = f64::from(x) - w_mean;
                w_var += (w * inv_w) * diff * diff;
            }
            pooled[ch] = w_mean as f32;
            pooled[c + ch] = (w_var.max(0.0) + 1e-12).sqrt() as f32;
        }

        self.fc.forward_reflect(&pooled, 1)
    }

    /// Decodes raw RIFF/WAVE bytes (resampling to `24 kHz` automatically) and encodes the speaker embedding.
    pub fn encode_wav_bytes(&self, wav_bytes: &[u8]) -> Result<Vec<f32>> {
        let pcm = decode_wav_bytes_mono_24k(wav_bytes)?;
        self.encode_pcm_24k(&pcm)
    }

    #[cfg(test)]
    pub(crate) fn synthetic_for_test(enc_dim: usize) -> Self {
        let cfg = SpeakerEncoderConfig {
            mel_dim: 128,
            enc_dim,
            enc_channels: vec![512, 512, 512, 512, 1536],
            enc_kernel_sizes: vec![5, 3, 3, 3, 1],
            enc_dilations: vec![1, 2, 3, 4, 1],
            enc_attention_channels: 128,
            enc_res2net_scale: 8,
            enc_se_channels: 128,
            sample_rate: SAMPLE_RATE,
        };
        let mel_fb = MelFilterbank::new(MelConfig {
            sample_rate: SAMPLE_RATE,
            n_fft: 1024,
            n_mels: 128,
            f_min: 0.0,
            f_max: 12_000.0,
            scale: MelScale::Slaney,
            norm: MelNorm::Slaney,
        })
        .expect("mel_fb");
        let mut s = 0x517C_C1B7_2722_0A95u64;
        let mut mk = |c_in: usize, c_out: usize, k: usize, dil: usize| -> Conv1dCpu {
            let mut next = || {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((((s >> 40) as f32) / ((1u32 << 24) as f32)) - 0.5) * 0.02
            };
            Conv1dCpu {
                weight: (0..c_out * c_in * k).map(|_| next()).collect(),
                bias: (0..c_out).map(|_| next()).collect(),
                c_in,
                c_out,
                k_size: k,
                dilation: dil,
            }
        };
        let block0 = mk(128, 512, 5, 1);
        let mut res_blocks = Vec::new();
        for dil in [2, 3, 4] {
            let tdnn1 = mk(512, 512, 1, 1);
            let res2net_convs = (0..7).map(|_| mk(64, 64, 3, dil)).collect();
            let tdnn2 = mk(512, 512, 1, 1);
            let se_conv1 = mk(512, 128, 1, 1);
            let se_conv2 = mk(128, 512, 1, 1);
            res_blocks.push(SeRes2NetBlock {
                tdnn1,
                res2net_convs,
                tdnn2,
                se_conv1,
                se_conv2,
                scale: 8,
            });
        }
        let mfa = mk(1536, 1536, 1, 1);
        let asp_tdnn = mk(4608, 128, 1, 1);
        let asp_conv = mk(128, 1536, 1, 1);
        let fc = mk(3072, enc_dim, 1, 1);
        Self {
            cfg,
            mel_fb,
            block0,
            res_blocks,
            mfa,
            asp_tdnn,
            asp_conv,
            fc,
        }
    }
}

/// LRU cache mapping `sha256(wav_bytes)` -> precomputed `[enc_dim]` speaker embedding (`0.0 ms` on hit).
#[derive(Clone, Debug)]
pub struct SpeakerEmbedCache {
    capacity: usize,
    entries: Vec<([u8; 32], Vec<f32>)>,
}

impl SpeakerEmbedCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
        }
    }

    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_SPEAKER_CACHE_CAPACITY)
    }

    pub fn hash_bytes(bytes: &[u8]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(bytes);
        h.finalize().into()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get_mut(&mut self, key: &[u8; 32]) -> Option<&[f32]> {
        let idx = self.entries.iter().position(|(k, _)| k == key)?;
        let last = self.entries.len() - 1;
        if idx != last {
            let item = self.entries.remove(idx);
            self.entries.push(item);
        }
        self.entries.last().map(|(_, v)| v.as_slice())
    }

    pub fn insert(&mut self, key: [u8; 32], embed: Vec<f32>) {
        if let Some(idx) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(idx);
        } else if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, embed));
    }
}

/// Resolves a voice-clone reference WAV path for `Base` checkpoints from explicit override or
/// `~/.lowatt/voices/<name>.wav`.
pub fn resolve_base_voice_wav(speaker: &str, explicit_wav: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit_wav
        && p.is_file()
    {
        return Some(p.to_path_buf());
    }
    let voices_dir = std::env::var("LOWATT_VOICES_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".lowatt").join("voices"))
        })?;
    let trimmed = speaker.trim();
    for cand in [trimmed, "relay-drama3", "haru-warm"] {
        if cand.is_empty() || cand.contains('/') || cand.contains("..") {
            continue;
        }
        let wav = voices_dir.join(format!("{cand}.wav"));
        if wav.is_file() {
            return Some(wav);
        }
    }
    None
}

/// Decodes raw RIFF/WAVE bytes (PCM16/24/32 or IEEE F32) to mono `24 kHz` F32 samples.
pub fn decode_wav_bytes_mono_24k(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Qwen3TtsError::InvalidInput(
            "reference audio is not a valid RIFF/WAVE file".into(),
        ));
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = (pos + size).min(bytes.len());
        if id == b"fmt " && end >= pos + 16 {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            if audio_format == 0xFFFE && end >= pos + 40 {
                audio_format = u16::from_le_bytes([bytes[pos + 24], bytes[pos + 25]]);
            }
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..end]);
        }
        pos = end + (size & 1);
    }

    let data =
        data_slice.ok_or_else(|| Qwen3TtsError::InvalidInput("WAV missing `data` chunk".into()))?;
    let ch = channels as usize;
    let bps = (bits_per_sample as usize) / 8;
    let frame_bytes = ch * bps;
    if ch == 0 || sample_rate == 0 || frame_bytes == 0 {
        return Err(Qwen3TtsError::InvalidInput(
            "invalid WAV `fmt ` header".into(),
        ));
    }
    let n_frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(n_frames);
    let inv_ch = 1.0f32 / (ch as f32);
    for f in 0..n_frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = f * frame_bytes + c * bps;
            let s = match (audio_format, bits_per_sample) {
                (1, 16) => f32::from(i16::from_le_bytes([data[off], data[off + 1]])) / 32768.0,
                (1, 24) => {
                    let sign = if (data[off + 2] & 0x80) != 0 {
                        0xFF
                    } else {
                        0x00
                    };
                    let v = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], sign]);
                    (v as f32) / 8_388_608.0
                }
                (1, 32) => {
                    let v = i32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]);
                    (v as f32) / 2_147_483_648.0
                }
                (3, 32) => {
                    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                }
                other => {
                    return Err(Qwen3TtsError::InvalidInput(format!(
                        "unsupported WAV format/bits: {other:?}"
                    )));
                }
            };
            sum += s;
        }
        mono.push(sum * inv_ch);
    }
    if sample_rate == SAMPLE_RATE {
        Ok(mono)
    } else {
        let rs = RationalResampler::from_rates(sample_rate, SAMPLE_RATE)?;
        Ok(rs.resample_offline(&mono))
    }
}

/// Reads a reference WAV file from disk into raw bytes.
pub fn read_wav_file(path: &Path) -> Result<Vec<u8>> {
    Ok(fs::read(path)?)
}

fn read_tensor_f32(
    shard: &Shard,
    index: &BTreeMap<&str, &TensorEntry>,
    name: &str,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let entry = index.get(name).copied().ok_or_else(|| {
        Qwen3TtsError::Admission(format!("missing speaker_encoder tensor `{name}`"))
    })?;
    let bytes = shard.bytes(entry);
    let shape: Vec<usize> = entry.shape.iter().map(|&d| d as usize).collect();
    let elems: usize = shape.iter().product();
    let mut out = Vec::with_capacity(elems);
    match entry.dtype {
        Some(Dtype::F32) => {
            for &c in bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(c));
            }
        }
        Some(Dtype::BF16) => {
            for &c in bytes.as_chunks::<2>().0 {
                out.push(bf16::from_bits(u16::from_le_bytes(c)).to_f32());
            }
        }
        Some(Dtype::F16) => {
            for &c in bytes.as_chunks::<2>().0 {
                out.push(half::f16::from_bits(u16::from_le_bytes(c)).to_f32());
            }
        }
        other => {
            return Err(Qwen3TtsError::Admission(format!(
                "`{name}` unsupported dtype {other:?}"
            )));
        }
    }
    Ok((out, shape))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ecapa_tdnn_1b7_base_forward_deterministic_and_finite() {
        let enc = SpeakerEncoder::synthetic_for_test(2048);
        let pcm: Vec<f32> = (0..72_000)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / 24_000.0).sin() * 0.4)
            .collect();
        let e1 = enc.encode_pcm_24k(&pcm).expect("encode 3s clip");
        let e2 = enc.encode_pcm_24k(&pcm).expect("encode 3s clip repeat");
        assert_eq!(e1.len(), 2048);
        assert_eq!(e1, e2);
        assert!(e1.iter().all(|v| v.is_finite()));
        assert!(e1.iter().map(|v| v * v).sum::<f32>() > 0.0);
    }

    #[test]
    fn speaker_embed_cache_lru_eviction() {
        let mut cache = SpeakerEmbedCache::new(2);
        let k1 = SpeakerEmbedCache::hash_bytes(b"voice-1");
        let k2 = SpeakerEmbedCache::hash_bytes(b"voice-2");
        let k3 = SpeakerEmbedCache::hash_bytes(b"voice-3");
        cache.insert(k1, vec![1.0; 4]);
        cache.insert(k2, vec![2.0; 4]);
        assert!(cache.get_mut(&k1).is_some()); // promotes k1 to MRU
        cache.insert(k3, vec![3.0; 4]); // evicts k2 (LRU)
        assert!(cache.get_mut(&k1).is_some());
        assert!(cache.get_mut(&k2).is_none());
        assert!(cache.get_mut(&k3).is_some());
    }
}
