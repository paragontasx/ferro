//! Clean-room exact rational Kaiser-windowed sinc polyphase FIR resampler.
//!
//! Supports arbitrary rational rate ratios `up / down` (automatically reduced by `gcd`),
//! including `24 kHz → 16 kHz` (`2 / 3`) and `16 kHz → 24 kHz` (`3 / 2`), with both:
//! - Zero-phase offline slice resampling ([`RationalResampler::resample_offline`],
//!   [`resample_24k_to_16k`], [`resample_16k_to_24k`], [`resample_rational`]).
//! - Click-free causal stateful streaming ([`RationalResampler::process_chunk`],
//!   [`RationalResampler::flush`]) whose chunked output is bit-for-bit identical to
//!   processing the concatenated stream in a single call.

use std::f64::consts::PI;

use crate::error::{DspError, Result};

/// Configuration for the Kaiser-windowed sinc prototype low-pass filter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResamplerConfig {
    /// Number of sinc zero-crossings per side (in units of `max(up, down)` upsampled samples).
    /// Larger values narrow the transition band at the cost of more taps per phase.
    pub num_zeros: usize,
    /// Kaiser window shape parameter `beta` (`9.0` yields ~90 dB stopband attenuation).
    pub beta: f64,
    /// Cutoff frequency as a fraction of the lower Nyquist frequency (`0 < cutoff_ratio <= 1`).
    pub cutoff_ratio: f64,
}

impl Default for ResamplerConfig {
    fn default() -> Self {
        ResamplerConfig {
            num_zeros: 24,
            beta: 9.0,
            cutoff_ratio: 0.92,
        }
    }
}

/// Exact rational polyphase FIR resampler (`output_rate / input_rate == up / down`).
#[derive(Clone, Debug)]
pub struct RationalResampler {
    up: usize,
    down: usize,
    half_width: usize,
    taps_per_phase: usize,
    /// `phase_taps[p][r]` = normalized prototype tap `h[r * up + p]`, length `up * taps_per_phase`.
    phase_taps: Vec<f32>,
    /// Streaming history + unconsumed input samples.
    buf: Vec<f32>,
    /// Current input index in `buf`.
    pos: usize,
    /// Current polyphase sub-filter index in `0..up`.
    phase: usize,
}

impl RationalResampler {
    /// Builds a resampler for rational factor `up / down` using default filter settings.
    pub fn new(up: usize, down: usize) -> Result<Self> {
        Self::with_config(up, down, ResamplerConfig::default())
    }

    /// Builds a resampler from integer input and output sample rates (e.g. `24_000, 16_000`).
    pub fn from_rates(in_rate: u32, out_rate: u32) -> Result<Self> {
        if in_rate == 0 || out_rate == 0 {
            return Err(DspError::InvalidParam(format!(
                "sample rates must be non-zero: in={in_rate}, out={out_rate}"
            )));
        }
        Self::new(out_rate as usize, in_rate as usize)
    }

    /// Builds a resampler with explicit Kaiser-sinc filter parameters.
    pub fn with_config(up: usize, down: usize, cfg: ResamplerConfig) -> Result<Self> {
        if up == 0 || down == 0 {
            return Err(DspError::InvalidParam(format!(
                "resampler factors must be non-zero: up={up}, down={down}"
            )));
        }
        if cfg.num_zeros == 0 {
            return Err(DspError::InvalidParam("num_zeros must be >= 1".into()));
        }
        if !cfg.beta.is_finite() || cfg.beta < 0.0 {
            return Err(DspError::InvalidParam(format!(
                "beta must be finite and >= 0, got {}",
                cfg.beta
            )));
        }
        if !cfg.cutoff_ratio.is_finite() || cfg.cutoff_ratio <= 0.0 || cfg.cutoff_ratio > 1.0 {
            return Err(DspError::InvalidParam(format!(
                "cutoff_ratio must be in (0, 1], got {}",
                cfg.cutoff_ratio
            )));
        }

        let g = gcd(up, down);
        let l = up / g;
        let m = down / g;

        let max_rate = l.max(m);
        let half_width = cfg.num_zeros.checked_mul(max_rate).ok_or_else(|| {
            DspError::InvalidParam(format!(
                "filter half-width overflow: num_zeros={}, max_rate={max_rate}",
                cfg.num_zeros
            ))
        })?;
        let proto_len = 2 * half_width + 1;
        let taps_per_phase = proto_len.div_ceil(l);

        // Cutoff frequency relative to the upsampled rate (cycles per upsampled sample).
        let fc = 0.5 * cfg.cutoff_ratio / (max_rate as f64);
        let inv_i0_beta = 1.0 / bessel_i0(cfg.beta);
        let half_f = half_width as f64;

        let mut proto = vec![0.0_f64; proto_len];
        for (k, slot) in proto.iter_mut().enumerate() {
            let offset = (k as f64) - half_f;
            let x = offset / half_f;
            let rad = (1.0 - x * x).max(0.0).sqrt();
            let win = bessel_i0(cfg.beta * rad) * inv_i0_beta;
            let sinc = if offset == 0.0 {
                1.0
            } else {
                let arg = 2.0 * PI * fc * offset;
                arg.sin() / arg
            };
            // Upsampling by L scales DC gain by L; multiply by 2 * fc * L.
            *slot = (l as f64) * 2.0 * fc * sinc * win;
        }

        // Decompose into `l` polyphase branches and normalize each branch to exact unity DC gain.
        let mut phase_taps = vec![0.0_f32; l * taps_per_phase];
        for p in 0..l {
            let mut sum = 0.0_f64;
            for r in 0..taps_per_phase {
                let k = r * l + p;
                if k < proto_len {
                    sum += proto[k];
                }
            }
            let scale = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
            for r in 0..taps_per_phase {
                let k = r * l + p;
                let v = if k < proto_len { proto[k] * scale } else { 0.0 };
                phase_taps[p * taps_per_phase + r] = v as f32;
            }
        }

        let mut resampler = RationalResampler {
            up: l,
            down: m,
            half_width,
            taps_per_phase,
            phase_taps,
            buf: Vec::new(),
            pos: 0,
            phase: 0,
        };
        resampler.reset();
        Ok(resampler)
    }

    /// Reduced upsampling factor `L`.
    pub fn up(&self) -> usize {
        self.up
    }

    /// Reduced downsampling factor `M`.
    pub fn down(&self) -> usize {
        self.down
    }

    /// Filter taps per polyphase branch.
    pub fn taps_per_phase(&self) -> usize {
        self.taps_per_phase
    }

    /// Causal streaming group delay in input samples (`half_width / up`).
    pub fn latency_input_samples(&self) -> f64 {
        (self.half_width as f64) / (self.up as f64)
    }

    /// Causal streaming group delay in output samples (`half_width / down`).
    pub fn latency_output_samples(&self) -> f64 {
        (self.half_width as f64) / (self.down as f64)
    }

    /// Resets streaming state to initial zero history.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.buf.resize(self.taps_per_phase - 1, 0.0);
        self.pos = self.taps_per_phase - 1;
        self.phase = 0;
    }

    /// Processes a chunk of streaming input samples and appends resampled output to `out`.
    ///
    /// Chunking the input at arbitrary boundaries produces output bit-for-bit identical to
    /// passing the entire stream at once.
    pub fn process_chunk_into(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.up == 1 && self.down == 1 {
            out.extend_from_slice(input);
            return;
        }
        if input.is_empty() {
            return;
        }
        self.buf.extend_from_slice(input);
        let tp = self.taps_per_phase;
        let l = self.up;
        let m = self.down;

        while self.pos < self.buf.len() {
            let taps = &self.phase_taps[self.phase * tp..(self.phase + 1) * tp];
            let mut acc = 0.0_f64;
            let p = self.pos;
            for (r, &h) in taps.iter().enumerate() {
                acc += f64::from(h) * f64::from(self.buf[p - r]);
            }
            out.push(acc as f32);

            let next_u = self.phase + m;
            self.pos += next_u / l;
            self.phase = next_u % l;
        }

        // Retain only the history samples that future outputs can still reference.
        let drop_n = self.pos.saturating_sub(tp - 1).min(self.buf.len());
        if drop_n > 0 {
            self.buf.drain(..drop_n);
            self.pos -= drop_n;
        }
    }

    /// Processes a chunk of streaming input samples and returns the newly produced output samples.
    pub fn process_chunk(&mut self, input: &[f32]) -> Vec<f32> {
        let cap = (input.len() * self.up).div_ceil(self.down) + 2;
        let mut out = Vec::with_capacity(cap);
        self.process_chunk_into(input, &mut out);
        out
    }

    /// Flushes the causal filter delay tail by feeding `ceil(half_width / up)` zero samples,
    /// then resets the resampler state.
    pub fn flush(&mut self) -> Vec<f32> {
        if self.up == 1 && self.down == 1 {
            self.reset();
            return Vec::new();
        }
        let pad_in = self.half_width.div_ceil(self.up);
        let zeros = vec![0.0_f32; pad_in];
        let out = self.process_chunk(&zeros);
        self.reset();
        out
    }

    /// Zero-phase offline resampling of an entire slice.
    ///
    /// Output length is `(input.len() * up).div_ceil(down)`. Output sample `j` is aligned to
    /// exact input time `t = j * down / up` (group delay compensated, zero phase lag).
    pub fn resample_offline(&self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.up == 1 && self.down == 1 {
            return input.to_vec();
        }
        let l = self.up;
        let m = self.down;
        let tp = self.taps_per_phase;
        let out_len = (input.len() * l).div_ceil(m);
        let mut out = Vec::with_capacity(out_len);

        let n = input.len();
        for j in 0..out_len {
            let u = j * m + self.half_width;
            let p = u % l;
            let q = u / l;
            let taps = &self.phase_taps[p * tp..(p + 1) * tp];
            let mut acc = 0.0_f64;
            // Valid r satisfy 0 <= q - r < n  <=>  q + 1 - n <= r <= q
            let r_start = (q + 1).saturating_sub(n);
            let r_end = (q + 1).min(tp);
            for (r, &h) in taps.iter().enumerate().take(r_end).skip(r_start) {
                acc += f64::from(h) * f64::from(input[q - r]);
            }
            out.push(acc as f32);
        }
        out
    }
}

/// Offline zero-phase resampling by exact rational ratio `up / down`.
pub fn resample_rational(input: &[f32], up: usize, down: usize) -> Result<Vec<f32>> {
    let r = RationalResampler::new(up, down)?;
    Ok(r.resample_offline(input))
}

/// Offline zero-phase resampling from `24 kHz` to `16 kHz` (exact `2 / 3`).
pub fn resample_24k_to_16k(input: &[f32]) -> Vec<f32> {
    RationalResampler::new(2, 3)
        .expect("2/3 is valid")
        .resample_offline(input)
}

/// Offline zero-phase resampling from `16 kHz` to `24 kHz` (exact `3 / 2`).
pub fn resample_16k_to_24k(input: &[f32]) -> Vec<f32> {
    RationalResampler::new(3, 2)
        .expect("3/2 is valid")
        .resample_offline(input)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Modified Bessel function of the first kind of order 0, `I_0(x)`.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x_sq = 0.25 * x * x;
    for k in 1..64 {
        term *= half_x_sq / ((k * k) as f64);
        sum += term;
        if term <= sum * 1e-16 {
            break;
        }
    }
    sum
}
