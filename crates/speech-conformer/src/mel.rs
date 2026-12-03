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

use std::f64::consts::PI;

use audio_dsp::stft::{
    MelConfig, MelFilterbank, MelNorm, MelScale, PadMode, StftConfig, StftPlan, WindowKind,
};

use crate::config::{
    DEFAULT_LOG_ZERO_GUARD, DEFAULT_NORM_EPS, DEFAULT_PREEMPH, PreprocessorConfig,
};
use crate::error::{ConformerError, Result};

/// Precomputed radix-2 packed real-to-complex FFT plan for power-of-two `n_fft >= 4`.
///
/// Packs `n_fft` real samples into `half = n_fft / 2` complex pairs `(x[2m], x[2m+1])`, runs an
/// in-place `half`-point complex FFT, and unpacks the `half + 1` Hermitian power bins in L1 cache.
#[derive(Clone, Debug)]
struct FastRealFftPlan {
    n_fft: usize,
    half: usize,
    bit_rev: Vec<usize>,
    /// Stage twiddles `cos(-pi*k/m), sin(-pi*k/m)` concatenated per stage `m = 1, 2, ..., half/2`.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
    /// Unpack twiddles `cos(-2*pi*k/n_fft), sin(-2*pi*k/n_fft)` for `k = 0..=half/2`.
    unpack_re: Vec<f32>,
    unpack_im: Vec<f32>,
}

impl FastRealFftPlan {
    fn new(n_fft: usize) -> Option<Self> {
        if !n_fft.is_power_of_two() || n_fft < 4 {
            return None;
        }
        let half = n_fft / 2;
        let bits = half.trailing_zeros();
        let bit_rev: Vec<usize> = (0..half)
            .map(|i| i.reverse_bits() >> (usize::BITS - bits))
            .collect();

        let mut tw_re = Vec::with_capacity(half);
        let mut tw_im = Vec::with_capacity(half);
        let mut m = 1usize;
        while m < half {
            let step = -PI / (m as f64);
            for k in 0..m {
                let ang = step * (k as f64);
                tw_re.push(ang.cos() as f32);
                tw_im.push(ang.sin() as f32);
            }
            m <<= 1;
        }

        let quarter = half / 2;
        let mut unpack_re = Vec::with_capacity(quarter + 1);
        let mut unpack_im = Vec::with_capacity(quarter + 1);
        let ustep = -2.0 * PI / (n_fft as f64);
        for k in 0..=quarter {
            let ang = ustep * (k as f64);
            unpack_re.push(ang.cos() as f32);
            unpack_im.push(ang.sin() as f32);
        }

        Some(FastRealFftPlan {
            n_fft,
            half,
            bit_rev,
            tw_re,
            tw_im,
            unpack_re,
            unpack_im,
        })
    }

    /// Computes power spectrum `|X[k]|^2` for `k = 0..=n_fft/2` from real `frame[0..n_fft]`.
    fn rfft_power(&self, frame: &[f32], re: &mut [f32], im: &mut [f32], power: &mut [f32]) {
        let half = self.half;
        debug_assert_eq!(frame.len(), self.n_fft);
        debug_assert_eq!(re.len(), half);
        debug_assert_eq!(im.len(), half);
        debug_assert_eq!(power.len(), half + 1);

        // Bit-reversed pack of even/odd real samples into complex buffer.
        for (i, &br) in self.bit_rev.iter().enumerate() {
            re[i] = frame[2 * br];
            im[i] = frame[2 * br + 1];
        }

        // Stage 0 (m = 1, twiddle = 1 + 0i): trivial butterfly without trig multiplies.
        let mut base = 0usize;
        while base < half {
            let ur = re[base];
            let ui = im[base];
            let vr = re[base + 1];
            let vi = im[base + 1];
            re[base] = ur + vr;
            im[base] = ui + vi;
            re[base + 1] = ur - vr;
            im[base + 1] = ui - vi;
            base += 2;
        }

        // Remaining radix-2 stages m = 2, 4, ..., half/2.
        let mut tw_off = 1usize;
        let mut m = 2usize;
        while m < half {
            let len = m << 1;
            let tr = &self.tw_re[tw_off..tw_off + m];
            let ti = &self.tw_im[tw_off..tw_off + m];
            let mut b = 0usize;
            while b < half {
                for k in 0..m {
                    let i0 = b + k;
                    let i1 = i0 + m;
                    let wr = tr[k];
                    let wi = ti[k];
                    let x1r = re[i1];
                    let x1i = im[i1];
                    let vr = x1r * wr - x1i * wi;
                    let vi = x1r * wi + x1i * wr;
                    let ur = re[i0];
                    let ui = im[i0];
                    re[i0] = ur + vr;
                    im[i0] = ui + vi;
                    re[i1] = ur - vr;
                    im[i1] = ui - vi;
                }
                b += len;
            }
            tw_off += m;
            m = len;
        }

        // Unpack Hermitian spectrum power for k = 0..=half.
        let z0r = re[0];
        let z0i = im[0];
        let dc = z0r + z0i;
        let nyq = z0r - z0i;
        power[0] = dc * dc;
        power[half] = nyq * nyq;

        let quarter = half / 2;
        let zqr = re[quarter];
        let zqi = im[quarter];
        power[quarter] = zqr * zqr + zqi * zqi;

        for k in 1..quarter {
            let mk = half - k;
            let zkr = re[k];
            let zki = im[k];
            let zmr = re[mk];
            let zmi = im[mk];

            let er = 0.5 * (zkr + zmr);
            let ei = 0.5 * (zki - zmi);
            let or = 0.5 * (zki + zmi);
            let oi = 0.5 * (zmr - zkr);

            let wr = self.unpack_re[k];
            let wi = self.unpack_im[k];
            let tr = wr * or - wi * oi;
            let ti = wr * oi + wi * or;

            let xkr = er + tr;
            let xki = ei + ti;
            power[k] = xkr * xkr + xki * xki;

            let xmr = er - tr;
            let xmi = ti - ei;
            power[mk] = xmr * xmr + xmi * xmi;
        }
    }
}

/// Sparse non-zero bin range for one triangular mel filter band.
#[derive(Clone, Debug)]
struct SparseMelBand {
    start: usize,
    weights: Vec<f32>,
}

fn build_sparse_mel(mel: &MelFilterbank) -> Vec<SparseMelBand> {
    let n_mels = mel.n_mels();
    let n_freq = mel.n_freq();
    let w = mel.weights();
    let mut bands = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let row = &w[m * n_freq..(m + 1) * n_freq];
        let first = row.iter().position(|&v| v != 0.0);
        let last = row.iter().rposition(|&v| v != 0.0);
        match (first, last) {
            (Some(s), Some(e)) => bands.push(SparseMelBand {
                start: s,
                weights: row[s..=e].to_vec(),
            }),
            _ => bands.push(SparseMelBand {
                start: 0,
                weights: Vec::new(),
            }),
        }
    }
    bands
}

/// Reusable 128-mel extractor for Parakeet-TDT.
#[derive(Clone, Debug)]
pub struct ParakeetMelExtractor {
    stft: StftPlan,
    mel: MelFilterbank,
    fast_fft: Option<FastRealFftPlan>,
    sparse_mel: Vec<SparseMelBand>,
    win_start: usize,
    win_end: usize,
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
    fn from_plans(
        stft: StftPlan,
        mel: MelFilterbank,
        n_mels: usize,
        use_log: bool,
        per_feature_norm: bool,
    ) -> Self {
        let cfg = stft.config();
        let fast_fft = if cfg.center && cfg.pad_mode == PadMode::Zero {
            FastRealFftPlan::new(cfg.n_fft)
        } else {
            None
        };
        let sparse_mel = build_sparse_mel(&mel);
        let win = stft.window();
        let win_start = win.iter().position(|&v| v != 0.0).unwrap_or(0);
        let win_end = win
            .iter()
            .rposition(|&v| v != 0.0)
            .map(|i| i + 1)
            .unwrap_or(win.len());
        ParakeetMelExtractor {
            stft,
            mel,
            fast_fft,
            sparse_mel,
            win_start,
            win_end,
            n_mels,
            preemph: DEFAULT_PREEMPH,
            log_zero_guard: DEFAULT_LOG_ZERO_GUARD,
            norm_eps: DEFAULT_NORM_EPS,
            use_log,
            per_feature_norm,
        }
    }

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
        Ok(Self::from_plans(
            stft,
            mel,
            cfg.features,
            cfg.log,
            cfg.normalize == "per_feature",
        ))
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
        Ok(Self::from_plans(stft, mel, 128, true, true))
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
        let mut pre = vec![0.0_f32; audio_16k.len()];
        pre[0] = audio_16k[0];
        let alpha = self.preemph;
        for i in 1..audio_16k.len() {
            pre[i] = audio_16k[i] - alpha * audio_16k[i - 1];
        }

        if let Some(fft) = &self.fast_fft {
            return self.extract_fast(&pre, fft);
        }

        // General fallback for non-power-of-two n_fft.
        let stft_out = self.stft.stft(&pre)?;
        let n_frames = stft_out.n_frames;
        let power = stft_out.power();
        let mut feat_major = self.mel.apply(&power, n_frames)?;
        if self.use_log {
            let guard = self.log_zero_guard;
            for v in &mut feat_major {
                *v = (*v + guard).ln();
            }
        }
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

    /// Zero-per-frame-allocation packed real FFT + sparse Slaney mel + sequential normalization.
    fn extract_fast(&self, pre: &[f32], fft: &FastRealFftPlan) -> Result<MelFeatures> {
        let cfg = self.stft.config();
        let n_fft = cfg.n_fft;
        let hop = cfg.hop_length;
        let pad = n_fft / 2;
        let pre_len = pre.len();
        let padded_len = pre_len + 2 * pad;
        let n_frames = (padded_len - n_fft) / hop + 1;
        let n_mels = self.n_mels;
        let win = self.stft.window();
        let ws = self.win_start;
        let we = self.win_end;
        let win_nz = &win[ws..we];
        let win_span = we - ws;
        let guard = self.log_zero_guard;
        let use_log = self.use_log;

        let mut frame = vec![0.0_f32; n_fft];
        let mut re = vec![0.0_f32; fft.half];
        let mut im = vec![0.0_f32; fft.half];
        let mut power = vec![0.0_f32; fft.half + 1];
        let mut out = vec![0.0_f32; n_frames * n_mels];
        let mut sum = vec![0.0_f64; n_mels];

        for t in 0..n_frames {
            let base = (t * hop) as isize - (pad as isize);
            let s_idx = base + (ws as isize);
            let e_idx = base + (we as isize);
            if s_idx >= 0 && (e_idx as usize) <= pre_len {
                let src = &pre[s_idx as usize..e_idx as usize];
                let dst = &mut frame[ws..we];
                for i in 0..win_span {
                    dst[i] = src[i] * win_nz[i];
                }
            } else {
                for i in 0..win_span {
                    let p_idx = s_idx + (i as isize);
                    frame[ws + i] = if p_idx >= 0 && (p_idx as usize) < pre_len {
                        pre[p_idx as usize] * win_nz[i]
                    } else {
                        0.0
                    };
                }
            }

            fft.rfft_power(&frame, &mut re, &mut im, &mut power);

            let dst_row = &mut out[t * n_mels..(t + 1) * n_mels];
            for (m, band) in self.sparse_mel.iter().enumerate() {
                let mut acc = 0.0_f32;
                let p_slice = &power[band.start..band.start + band.weights.len()];
                for (&p, &w) in p_slice.iter().zip(band.weights.iter()) {
                    acc += p * w;
                }
                let v = if use_log { (acc + guard).ln() } else { acc };
                dst_row[m] = v;
                sum[m] += f64::from(v);
            }
        }

        if self.per_feature_norm {
            let inv_t = 1.0_f64 / (n_frames as f64);
            let denom_var = (n_frames.saturating_sub(1)).max(1) as f64;
            let eps = f64::from(self.norm_eps);

            let mut mean = vec![0.0_f64; n_mels];
            for m in 0..n_mels {
                mean[m] = sum[m] * inv_t;
            }
            let mut var_sum = vec![0.0_f64; n_mels];
            for t in 0..n_frames {
                let row = &out[t * n_mels..(t + 1) * n_mels];
                for m in 0..n_mels {
                    let d = f64::from(row[m]) - mean[m];
                    var_sum[m] += d * d;
                }
            }
            let mut mean_f32 = vec![0.0_f32; n_mels];
            let mut inv_std_f32 = vec![0.0_f32; n_mels];
            for m in 0..n_mels {
                mean_f32[m] = mean[m] as f32;
                inv_std_f32[m] = (1.0_f64 / ((var_sum[m] / denom_var).sqrt() + eps)) as f32;
            }
            for t in 0..n_frames {
                let row = &mut out[t * n_mels..(t + 1) * n_mels];
                for m in 0..n_mels {
                    row[m] = (row[m] - mean_f32[m]) * inv_std_f32[m];
                }
            }
        }

        Ok(MelFeatures {
            n_frames,
            n_mels,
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

    #[test]
    fn fast_packed_rfft_sparse_mel_matches_reference() {
        let fast = ParakeetMelExtractor::parakeet_16k().expect("fast extractor");
        let mut slow = fast.clone();
        slow.fast_fft = None;

        let sr = 16_000.0_f32;
        let audio: Vec<f32> = (0..12_345)
            .map(|i| {
                let t = i as f32 / sr;
                0.35 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 1760.0 * t).cos()
                    + 0.05 * (((i * 37) % 101) as f32 / 50.0 - 1.0)
            })
            .collect();
        let got = fast.extract(&audio).expect("fast");
        let want = slow.extract(&audio).expect("slow");
        assert_eq!(got.n_frames, want.n_frames);
        assert_eq!(got.n_mels, want.n_mels);
        let max_diff = got
            .data
            .iter()
            .zip(want.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 2e-4,
            "fast packed real-FFT sparse mel max_diff = {max_diff}"
        );
    }
}
