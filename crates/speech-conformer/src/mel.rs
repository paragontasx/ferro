//! Exact 128-mel feature extractor for Parakeet-TDT-0.6B-v2 (reusing `audio_dsp::stft`).
//!
//! Pinned pipeline (`sample_rate = 16000, n_fft = 512, win = 400, hop = 160`):
//! 1. Preemphasis (`alpha = 0.97`): `y[0] = x[0]`, `y[n] = x[n] - 0.97 * x[n - 1]`.
//! 2. Symmetric Hann window of length `400`, center-padded with `56` zeros on each side to `512`.
//! 3. Centered zero-padded STFT (`pad_mode = PadMode::Zero`, `pad = 256` each side), power `|X|^2`.
//! 4. `128`-bin Slaney mel filterbank (`0..8000 Hz`, `MelScale::Slaney`, `MelNorm::Slaney`).
//! 5. Natural log with additive guard: `ln(mel + 2^-24)`.
//! 6. Per-feature normalization across time axis `T` with unbiased (Bessel `N - 1`) std:
//!    `(x - mean) / (std + 1e-5)`.
//!
//! Output is time-major `[T, 128]`.

use audio_dsp::stft::{
    MelConfig, MelFilterbank, MelNorm, MelScale, PadMode, StftConfig, StftPlan, WindowKind,
};

use crate::config::{
    DEFAULT_LOG_ZERO_GUARD, DEFAULT_NORM_EPS, DEFAULT_PREEMPH, PreprocessorConfig,
};
use crate::error::{ConformerError, Result};

/// Reusable 128-mel extractor for Parakeet-TDT.
#[derive(Clone, Debug)]
pub struct ParakeetMelExtractor {
    stft: StftPlan,
    mel: MelFilterbank,
    n_mels: usize,
    preemph: f32,
    log_zero_guard: f32,
    norm_eps: f32,
    use_log: bool,
    per_feature_norm: bool,
}

/// Extracted log-mel spectrogram in time-major `[n_frames, n_mels]` layout.
#[derive(Clone, Debug, PartialEq)]
pub struct MelFeatures {
    pub n_frames: usize,
    pub n_mels: usize,
    /// Row-major `[n_frames, n_mels]`.
    pub data: Vec<f32>,
}

impl ParakeetMelExtractor {
    /// Builds an extractor matching `cfg` (standard Parakeet-TDT-0.6B-v2 preprocessor).
    pub fn from_config(cfg: &PreprocessorConfig) -> Result<Self> {
        let win_length = cfg.win_length();
        let hop_length = cfg.hop_length();
        let stft_cfg = StftConfig {
            n_fft: cfg.n_fft,
            hop_length,
            win_length,
            window: WindowKind::Symmetric,
            center: true,
            pad_mode: PadMode::Zero,
        };
        let stft = StftPlan::new(stft_cfg)?;
        let mel_cfg = MelConfig {
            sample_rate: cfg.sample_rate,
            n_fft: cfg.n_fft,
            n_mels: cfg.features,
            f_min: 0.0,
            f_max: f64::from(cfg.sample_rate) * 0.5,
            scale: MelScale::Slaney,
            norm: MelNorm::Slaney,
        };
        let mel = MelFilterbank::new(mel_cfg)?;
        Ok(ParakeetMelExtractor {
            stft,
            mel,
            n_mels: cfg.features,
            preemph: DEFAULT_PREEMPH,
            log_zero_guard: DEFAULT_LOG_ZERO_GUARD,
            norm_eps: DEFAULT_NORM_EPS,
            use_log: cfg.log,
            per_feature_norm: cfg.normalize == "per_feature",
        })
    }

    /// Standard 16 kHz / 128-mel Parakeet-TDT-0.6B-v2 extractor.
    pub fn parakeet_16k() -> Result<Self> {
        let stft = StftPlan::new(StftConfig {
            n_fft: 512,
            hop_length: 160,
            win_length: 400,
            window: WindowKind::Symmetric,
            center: true,
            pad_mode: PadMode::Zero,
        })?;
        let mel = MelFilterbank::new(MelConfig::parakeet_128())?;
        Ok(ParakeetMelExtractor {
            stft,
            mel,
            n_mels: 128,
            preemph: DEFAULT_PREEMPH,
            log_zero_guard: DEFAULT_LOG_ZERO_GUARD,
            norm_eps: DEFAULT_NORM_EPS,
            use_log: true,
            per_feature_norm: true,
        })
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// Extracts normalized log-mel features `[n_frames, n_mels]` from mono 16 kHz `f32` audio.
    pub fn extract(&self, audio_16k: &[f32]) -> Result<MelFeatures> {
        if audio_16k.is_empty() {
            return Err(ConformerError::Shape("audio_16k must be non-empty".into()));
        }

        // 1. Preemphasis: y[0] = x[0], y[n] = x[n] - 0.97 * x[n - 1]
        let mut pre = Vec::with_capacity(audio_16k.len());
        pre.push(audio_16k[0]);
        for i in 1..audio_16k.len() {
            pre.push(audio_16k[i] - self.preemph * audio_16k[i - 1]);
        }

        // 2 & 3. Symmetric Hann(400) center-padded to 512 + centered zero-padded STFT + power |X|^2
        let stft_out = self.stft.stft(&pre)?;
        let n_frames = stft_out.n_frames;
        let power = stft_out.power();

        // 4. 128-bin Slaney mel filterbank -> [n_mels, n_frames]
        let mut feat_major = self.mel.apply(&power, n_frames)?;

        // 5. Natural log with additive 2^-24 guard
        if self.use_log {
            let guard = self.log_zero_guard;
            for v in &mut feat_major {
                *v = (*v + guard).ln();
            }
        }

        // 6. Per-feature normalization (unbiased Bessel N-1 std) and transpose to [n_frames, n_mels]
        let mut out = vec![0.0_f32; n_frames * self.n_mels];
        if self.per_feature_norm {
            let inv_t = 1.0_f64 / (n_frames as f64);
            let denom_var = (n_frames.saturating_sub(1)).max(1) as f64;
            let eps = f64::from(self.norm_eps);
            for m in 0..self.n_mels {
                let row = &feat_major[m * n_frames..(m + 1) * n_frames];
                let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_t;
                let var = row
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / denom_var;
                let inv_std = 1.0_f64 / (var.sqrt() + eps);
                for (t, &v) in row.iter().enumerate() {
                    out[t * self.n_mels + m] = ((f64::from(v) - mean) * inv_std) as f32;
                }
            }
        } else {
            for m in 0..self.n_mels {
                let row = &feat_major[m * n_frames..(m + 1) * n_frames];
                for (t, &v) in row.iter().enumerate() {
                    out[t * self.n_mels + m] = v;
                }
            }
        }

        Ok(MelFeatures {
            n_frames,
            n_mels: self.n_mels,
            data: out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_extractor_shape_and_bessel_normalization() {
        let ext = ParakeetMelExtractor::parakeet_16k().expect("extractor");
        // 35,600 samples = 2.225 s -> 223 frames (matching clip1_hello)
        let sr = 16_000.0_f32;
        let audio: Vec<f32> = (0..35_600)
            .map(|i| {
                let t = i as f32 / sr;
                0.2 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.1 * (2.0 * std::f32::consts::PI * 1320.0 * t).sin()
            })
            .collect();
        let mel = ext.extract(&audio).expect("extract");
        assert_eq!(mel.n_frames, 223);
        assert_eq!(mel.n_mels, 128);
        assert_eq!(mel.data.len(), 223 * 128);
        assert!(mel.data.iter().all(|v| v.is_finite()));

        // Verify per-feature mean is ~0 and unbiased std is ~1 on non-constant bands.
        for m in [5, 20, 64] {
            let col: Vec<f64> = (0..mel.n_frames)
                .map(|t| f64::from(mel.data[t * 128 + m]))
                .collect();
            let mean = col.iter().sum::<f64>() / (mel.n_frames as f64);
            let var =
                col.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / ((mel.n_frames - 1) as f64);
            assert!(mean.abs() < 1e-5, "band {m} mean {mean}");
            assert!(
                (var.sqrt() - 1.0).abs() < 1e-3,
                "band {m} std {}",
                var.sqrt()
            );
        }
    }

    #[test]
    fn mel_window_is_symmetric_and_center_padded() {
        let ext = ParakeetMelExtractor::parakeet_16k().expect("extractor");
        let w = ext.stft.window();
        assert_eq!(w.len(), 512);
        // 56 leading and trailing zeros
        assert!(w[..56].iter().all(|&v| v == 0.0));
        assert!(w[456..].iter().all(|&v| v == 0.0));
        // Symmetric Hann: w[56] == 0, w[455] == 0, w[56 + i] == w[455 - i]
        assert!(w[56].abs() < 1e-7);
        assert!(w[455].abs() < 1e-7);
        for i in 0..200 {
            assert!(
                (w[56 + i] - w[455 - i]).abs() < 1e-6,
                "asymmetric window at {i}"
            );
        }
    }
}
