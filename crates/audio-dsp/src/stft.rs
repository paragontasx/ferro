//! Clean-room real/complex FFT, STFT/ISTFT, Hann windows, and Slaney/HTK mel filterbanks.
//!
//! Supports arbitrary `n_fft`:
//! - Power-of-two sizes (`256`, `512`, `1024`, …) via iterative radix-2 Cooley-Tukey FFT.
//! - Small non-power-of-two sizes (`<= 64`, e.g. Kokoro's `n_fft = 20`) via precomputed exact DFT.
//! - Larger non-power-of-two sizes (`> 64`, e.g. `400`, `480`) via Bluestein's chirp-Z FFT.

use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};

use crate::error::{DspError, Result};

/// Single-precision complex number.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

impl Complex32 {
    pub const ZERO: Self = Complex32 { re: 0.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Complex32 { re, im }
    }

    #[inline]
    pub fn from_polar(mag: f32, phase: f32) -> Self {
        let (s, c) = phase.sin_cos();
        Complex32 {
            re: mag * c,
            im: mag * s,
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Complex32 {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn norm(self) -> f32 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn arg(self) -> f32 {
        self.im.atan2(self.re)
    }
}

impl Add for Complex32 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Complex32 {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex32 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Complex32 {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex32 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Complex32 {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    const fn new(re: f64, im: f64) -> Self {
        C64 { re, im }
    }
    #[inline]
    fn conj(self) -> Self {
        C64 {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        C64 {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        C64 {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        C64 {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

#[derive(Clone, Debug)]
struct Radix2Tables {
    n: usize,
    bit_rev: Vec<usize>,
    /// Stage twiddles `e^{-i 2*pi*k / len}` concatenated per stage `len = 2, 4, ..., n`.
    twiddles_fwd: Vec<C64>,
}

impl Radix2Tables {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two());
        let bits = n.trailing_zeros();
        let bit_rev = (0..n)
            .map(|i| {
                if bits == 0 {
                    0
                } else {
                    i.reverse_bits() >> (usize::BITS - bits)
                }
            })
            .collect();
        let mut twiddles_fwd = Vec::with_capacity(n);
        let mut half = 1usize;
        while half < n {
            let step = -PI / (half as f64);
            for k in 0..half {
                let ang = step * (k as f64);
                twiddles_fwd.push(C64::new(ang.cos(), ang.sin()));
            }
            half <<= 1;
        }
        Radix2Tables {
            n,
            bit_rev,
            twiddles_fwd,
        }
    }

    fn transform_in_place(&self, buf: &mut [C64], inverse: bool) {
        let n = self.n;
        debug_assert_eq!(buf.len(), n);
        if n <= 1 {
            return;
        }
        for i in 0..n {
            let j = self.bit_rev[i];
            if i < j {
                buf.swap(i, j);
            }
        }
        let mut tw_off = 0usize;
        let mut half = 1usize;
        while half < n {
            let len = half << 1;
            let tw = &self.twiddles_fwd[tw_off..tw_off + half];
            for base in (0..n).step_by(len) {
                for (k, &w_fwd) in tw.iter().enumerate() {
                    let w = if inverse { w_fwd.conj() } else { w_fwd };
                    let u = buf[base + k];
                    let v = buf[base + k + half].mul(w);
                    buf[base + k] = u.add(v);
                    buf[base + k + half] = u.sub(v);
                }
            }
            tw_off += half;
            half = len;
        }
        if inverse {
            let inv_n = 1.0 / (n as f64);
            for x in buf.iter_mut() {
                x.re *= inv_n;
                x.im *= inv_n;
            }
        }
    }
}

#[derive(Clone, Debug)]
enum FftStrategy {
    Radix2(Radix2Tables),
    /// Direct precomputed DFT for small non-power-of-two sizes (`n <= 64`, e.g. Kokoro `n = 20`).
    Direct {
        /// `table[k * n + t] = e^{-i 2*pi*k*t / n}` for `k in 0..n`, `t in 0..n`.
        table: Vec<C64>,
    },
    /// Bluestein chirp-Z algorithm for arbitrary non-power-of-two `n > 64`.
    Bluestein {
        m: usize,
        radix2: Radix2Tables,
        /// `chirp[k] = e^{-i * pi * k^2 / n}` for `k in 0..n`.
        chirp: Vec<C64>,
        /// Precomputed `FFT_m(b)` where `b[k] = conj(chirp[k])` wrapped into length `m`.
        b_fft: Vec<C64>,
    },
}

/// Reusable FFT plan supporting any `n_fft >= 1`.
#[derive(Clone, Debug)]
pub struct FftPlan {
    n: usize,
    strategy: FftStrategy,
}

impl FftPlan {
    /// Creates an FFT plan of size `n >= 1`.
    pub fn new(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(DspError::InvalidParam("FFT size must be >= 1".into()));
        }
        let strategy = if n.is_power_of_two() {
            FftStrategy::Radix2(Radix2Tables::new(n))
        } else if n <= 64 {
            let mut table = Vec::with_capacity(n * n);
            let scale = -2.0 * PI / (n as f64);
            for k in 0..n {
                for t in 0..n {
                    let ang = scale * ((k * t) as f64);
                    table.push(C64::new(ang.cos(), ang.sin()));
                }
            }
            FftStrategy::Direct { table }
        } else {
            let m = (2 * n - 1).next_power_of_two();
            let radix2 = Radix2Tables::new(m);
            let mut chirp = Vec::with_capacity(n);
            for k in 0..n {
                // Reduce `k^2 mod (2*n)` to keep angle small and accurate.
                let k2_mod = ((k as u128 * k as u128) % (2 * n as u128)) as f64;
                let ang = -PI * k2_mod / (n as f64);
                chirp.push(C64::new(ang.cos(), ang.sin()));
            }
            let mut b = vec![C64::new(0.0, 0.0); m];
            b[0] = chirp[0].conj();
            for k in 1..n {
                let c = chirp[k].conj();
                b[k] = c;
                b[m - k] = c;
            }
            radix2.transform_in_place(&mut b, false);
            FftStrategy::Bluestein {
                m,
                radix2,
                chirp,
                b_fft: b,
            }
        };
        Ok(FftPlan { n, strategy })
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn n_freq(&self) -> usize {
        self.n / 2 + 1
    }

    fn fft_c64(&self, input: &[C64], inverse: bool) -> Vec<C64> {
        let n = self.n;
        debug_assert_eq!(input.len(), n);
        match &self.strategy {
            FftStrategy::Radix2(tab) => {
                let mut buf = input.to_vec();
                tab.transform_in_place(&mut buf, inverse);
                buf
            }
            FftStrategy::Direct { table } => {
                let mut out = vec![C64::new(0.0, 0.0); n];
                let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
                for (k, slot) in out.iter_mut().enumerate() {
                    let row = &table[k * n..(k + 1) * n];
                    let mut acc = C64::new(0.0, 0.0);
                    for (t, &x) in input.iter().enumerate() {
                        let w = if inverse { row[t].conj() } else { row[t] };
                        acc = acc.add(x.mul(w));
                    }
                    *slot = C64::new(acc.re * scale, acc.im * scale);
                }
                out
            }
            FftStrategy::Bluestein {
                m,
                radix2,
                chirp,
                b_fft,
            } => {
                let mut a = vec![C64::new(0.0, 0.0); *m];
                if inverse {
                    // IFFT(X) = conj(FFT(conj(X))) / n
                    for k in 0..n {
                        a[k] = input[k].conj().mul(chirp[k]);
                    }
                } else {
                    for k in 0..n {
                        a[k] = input[k].mul(chirp[k]);
                    }
                }
                radix2.transform_in_place(&mut a, false);
                for i in 0..*m {
                    a[i] = a[i].mul(b_fft[i]);
                }
                radix2.transform_in_place(&mut a, true);
                let mut out = Vec::with_capacity(n);
                if inverse {
                    let inv_n = 1.0 / (n as f64);
                    for k in 0..n {
                        let v = a[k].mul(chirp[k]).conj();
                        out.push(C64::new(v.re * inv_n, v.im * inv_n));
                    }
                } else {
                    for k in 0..n {
                        out.push(a[k].mul(chirp[k]));
                    }
                }
                out
            }
        }
    }

    /// Forward complex DFT of length `n`.
    pub fn fft(&self, input: &[Complex32]) -> Result<Vec<Complex32>> {
        if input.len() != self.n {
            return Err(DspError::Shape(format!(
                "fft input length {} != plan size {}",
                input.len(),
                self.n
            )));
        }
        let buf: Vec<C64> = input
            .iter()
            .map(|c| C64::new(f64::from(c.re), f64::from(c.im)))
            .collect();
        Ok(self
            .fft_c64(&buf, false)
            .into_iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect())
    }

    /// Inverse complex DFT of length `n` (scaled by `1 / n`).
    pub fn ifft(&self, input: &[Complex32]) -> Result<Vec<Complex32>> {
        if input.len() != self.n {
            return Err(DspError::Shape(format!(
                "ifft input length {} != plan size {}",
                input.len(),
                self.n
            )));
        }
        let buf: Vec<C64> = input
            .iter()
            .map(|c| C64::new(f64::from(c.re), f64::from(c.im)))
            .collect();
        Ok(self
            .fft_c64(&buf, true)
            .into_iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect())
    }

    /// Real-to-half-complex FFT: `input` of length `n` -> `n/2 + 1` complex frequency bins.
    pub fn rfft(&self, input: &[f32]) -> Result<Vec<Complex32>> {
        if input.len() != self.n {
            return Err(DspError::Shape(format!(
                "rfft input length {} != plan size {}",
                input.len(),
                self.n
            )));
        }
        let n_freq = self.n_freq();
        if let FftStrategy::Direct { table } = &self.strategy {
            let mut out = Vec::with_capacity(n_freq);
            for k in 0..n_freq {
                let row = &table[k * self.n..(k + 1) * self.n];
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for (t, &x) in input.iter().enumerate() {
                    let xf = f64::from(x);
                    re += xf * row[t].re;
                    im += xf * row[t].im;
                }
                out.push(Complex32::new(re as f32, im as f32));
            }
            return Ok(out);
        }
        let buf: Vec<C64> = input.iter().map(|&x| C64::new(f64::from(x), 0.0)).collect();
        let full = self.fft_c64(&buf, false);
        Ok(full[..n_freq]
            .iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect())
    }

    /// Half-complex-to-real inverse FFT: `n/2 + 1` bins -> real signal of length `n`.
    pub fn irfft(&self, spectrum: &[Complex32]) -> Result<Vec<f32>> {
        let n_freq = self.n_freq();
        if spectrum.len() != n_freq {
            return Err(DspError::Shape(format!(
                "irfft spectrum length {} != n_freq {}",
                spectrum.len(),
                n_freq
            )));
        }
        let mut full = vec![C64::new(0.0, 0.0); self.n];
        for (k, &c) in spectrum.iter().enumerate() {
            full[k] = C64::new(f64::from(c.re), f64::from(c.im));
        }
        // Reconstruct Hermitian conjugate symmetry for bins `n_freq..n`.
        for k in n_freq..self.n {
            full[k] = full[self.n - k].conj();
        }
        let td = self.fft_c64(&full, true);
        Ok(td.into_iter().map(|c| c.re as f32).collect())
    }
}

/// Hann window periodicity mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowKind {
    /// Periodic Hann window (`torch.hann_window(n, periodic=True)`): `0.5 * (1 - cos(2*pi*i / n))`.
    Periodic,
    /// Symmetric Hann window (`torch.hann_window(n, periodic=False)`): `0.5 * (1 - cos(2*pi*i / (n - 1)))`.
    Symmetric,
}

/// Builds a Hann window of length `len`.
pub fn hann_window(len: usize, kind: WindowKind) -> Result<Vec<f32>> {
    if len == 0 {
        return Err(DspError::InvalidParam("window length must be >= 1".into()));
    }
    if len == 1 {
        return Ok(vec![1.0]);
    }
    let denom = match kind {
        WindowKind::Periodic => len as f64,
        WindowKind::Symmetric => (len - 1) as f64,
    };
    Ok((0..len)
        .map(|i| (0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos())) as f32)
        .collect())
}

/// Padding mode used when `center == true` in STFT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    Reflect,
    Zero,
}

/// STFT / ISTFT configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StftConfig {
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub window: WindowKind,
    pub center: bool,
    pub pad_mode: PadMode,
}

impl StftConfig {
    /// Standard centered periodic Hann STFT with `win_length == n_fft` and reflect padding.
    pub fn new(n_fft: usize, hop_length: usize) -> Self {
        StftConfig {
            n_fft,
            hop_length,
            win_length: n_fft,
            window: WindowKind::Periodic,
            center: true,
            pad_mode: PadMode::Reflect,
        }
    }

    /// Kokoro ISTFTNet configuration (`n_fft = 20, hop = 5, win = 20`).
    pub fn kokoro() -> Self {
        Self::new(20, 5)
    }

    /// Silero VAD STFT configuration (`n_fft = 256, hop = 128, win = 256`).
    pub fn silero() -> Self {
        Self::new(256, 128)
    }

    /// Parakeet-TDT & EmbeddingGemma 2 Audio STFT configuration (`n_fft = 512, win = 400, hop = 160`).
    pub fn parakeet() -> Self {
        StftConfig {
            n_fft: 512,
            hop_length: 160,
            win_length: 400,
            window: WindowKind::Periodic,
            center: true,
            pad_mode: PadMode::Reflect,
        }
    }
}

/// Complex STFT output in `[n_freq, n_frames]` row-major layout (`data[f * n_frames + t]`).
#[derive(Clone, Debug, PartialEq)]
pub struct StftOutput {
    pub n_freq: usize,
    pub n_frames: usize,
    pub data: Vec<Complex32>,
}

impl StftOutput {
    /// Constructs an `StftOutput` from separate `[n_freq, n_frames]` magnitude and phase arrays.
    pub fn from_mag_phase(
        n_freq: usize,
        n_frames: usize,
        mag: &[f32],
        phase: &[f32],
    ) -> Result<Self> {
        let total = n_freq
            .checked_mul(n_frames)
            .ok_or_else(|| DspError::Shape("stft size overflow".into()))?;
        if mag.len() != total || phase.len() != total {
            return Err(DspError::Shape(format!(
                "mag ({}) and phase ({}) must have length n_freq*n_frames = {total}",
                mag.len(),
                phase.len()
            )));
        }
        let data = mag
            .iter()
            .zip(phase.iter())
            .map(|(&m, &p)| Complex32::from_polar(m, p))
            .collect();
        Ok(StftOutput {
            n_freq,
            n_frames,
            data,
        })
    }

    /// Magnitude spectrum `|X|` in `[n_freq, n_frames]`.
    pub fn magnitude(&self) -> Vec<f32> {
        self.data.iter().map(|c| c.norm()).collect()
    }

    /// Phase spectrum `arg(X)` in `[n_freq, n_frames]`.
    pub fn phase(&self) -> Vec<f32> {
        self.data.iter().map(|c| c.arg()).collect()
    }

    /// Power spectrum `|X|^2` in `[n_freq, n_frames]`.
    pub fn power(&self) -> Vec<f32> {
        self.data.iter().map(|c| c.norm_sq()).collect()
    }
}

/// Reusable STFT / ISTFT processor holding the FFT plan and center-padded window.
#[derive(Clone, Debug)]
pub struct StftPlan {
    cfg: StftConfig,
    fft: FftPlan,
    /// Window zero-padded symmetrically to length `n_fft`.
    window: Vec<f32>,
}

impl StftPlan {
    /// Builds an STFT/ISTFT plan from `cfg`.
    pub fn new(cfg: StftConfig) -> Result<Self> {
        if cfg.n_fft == 0 {
            return Err(DspError::InvalidParam("n_fft must be >= 1".into()));
        }
        if cfg.hop_length == 0 {
            return Err(DspError::InvalidParam("hop_length must be >= 1".into()));
        }
        if cfg.win_length == 0 || cfg.win_length > cfg.n_fft {
            return Err(DspError::InvalidParam(format!(
                "win_length ({}) must be in 1..=n_fft ({})",
                cfg.win_length, cfg.n_fft
            )));
        }
        let fft = FftPlan::new(cfg.n_fft)?;
        let raw_win = hann_window(cfg.win_length, cfg.window)?;
        let mut window = vec![0.0_f32; cfg.n_fft];
        let pad_left = (cfg.n_fft - cfg.win_length) / 2;
        window[pad_left..pad_left + cfg.win_length].copy_from_slice(&raw_win);
        Ok(StftPlan { cfg, fft, window })
    }

    pub fn config(&self) -> StftConfig {
        self.cfg
    }

    pub fn window(&self) -> &[f32] {
        &self.window
    }

    /// Forward STFT of `signal` -> `[n_fft/2 + 1, n_frames]`.
    pub fn stft(&self, signal: &[f32]) -> Result<StftOutput> {
        if signal.is_empty() {
            return Err(DspError::Shape("stft signal must be non-empty".into()));
        }
        let n_fft = self.cfg.n_fft;
        let hop = self.cfg.hop_length;
        let pad = if self.cfg.center { n_fft / 2 } else { 0 };
        let padded = pad_signal(signal, pad, pad, self.cfg.pad_mode);
        if padded.len() < n_fft {
            return Err(DspError::Shape(format!(
                "padded signal length {} < n_fft {}",
                padded.len(),
                n_fft
            )));
        }
        let n_frames = (padded.len() - n_fft) / hop + 1;
        let n_freq = self.fft.n_freq();
        let mut data = vec![Complex32::ZERO; n_freq * n_frames];
        let mut frame = vec![0.0_f32; n_fft];

        for t in 0..n_frames {
            let start = t * hop;
            for i in 0..n_fft {
                frame[i] = padded[start + i] * self.window[i];
            }
            let spec = self.fft.rfft(&frame)?;
            for f in 0..n_freq {
                data[f * n_frames + t] = spec[f];
            }
        }
        Ok(StftOutput {
            n_freq,
            n_frames,
            data,
        })
    }

    /// Overlap-add inverse STFT with COLA window-squared envelope normalization.
    ///
    /// When `target_len` is `Some(len)`, trims (or zero-pads) the centered signal to `len`.
    pub fn istft(&self, stft: &StftOutput, target_len: Option<usize>) -> Result<Vec<f32>> {
        let n_fft = self.cfg.n_fft;
        let hop = self.cfg.hop_length;
        let n_freq = self.fft.n_freq();
        if stft.n_freq != n_freq {
            return Err(DspError::Shape(format!(
                "stft n_freq {} != expected {n_freq}",
                stft.n_freq
            )));
        }
        if stft.n_frames == 0 {
            return Err(DspError::Shape("stft n_frames must be >= 1".into()));
        }
        if stft.data.len() != stft.n_freq * stft.n_frames {
            return Err(DspError::Shape(format!(
                "stft data len {} != n_freq*n_frames {}",
                stft.data.len(),
                stft.n_freq * stft.n_frames
            )));
        }

        let n_frames = stft.n_frames;
        let full_len = n_fft + hop * (n_frames - 1);
        let mut y = vec![0.0_f64; full_len];
        let mut env = vec![0.0_f64; full_len];
        let mut col = vec![Complex32::ZERO; n_freq];

        for t in 0..n_frames {
            for (f, slot) in col.iter_mut().enumerate() {
                *slot = stft.data[f * n_frames + t];
            }
            let td = self.fft.irfft(&col)?;
            let offset = t * hop;
            for i in 0..n_fft {
                let w = f64::from(self.window[i]);
                y[offset + i] += f64::from(td[i]) * w;
                env[offset + i] += w * w;
            }
        }

        let pad = if self.cfg.center { n_fft / 2 } else { 0 };
        let default_len = full_len.saturating_sub(2 * pad);
        let out_len = target_len.unwrap_or(default_len);
        let mut out = vec![0.0_f32; out_len];
        let avail = full_len.saturating_sub(pad).min(out_len);
        for i in 0..avail {
            let e = env[pad + i];
            out[i] = if e > 1e-11 {
                (y[pad + i] / e) as f32
            } else {
                0.0
            };
        }
        Ok(out)
    }
}

/// Pads a 1D signal with `left` and `right` samples using `Zero` or `Reflect` padding.
pub fn pad_signal(signal: &[f32], left: usize, right: usize, mode: PadMode) -> Vec<f32> {
    let n = signal.len();
    let mut out = Vec::with_capacity(left + n + right);
    match mode {
        PadMode::Zero => {
            out.resize(left, 0.0);
            out.extend_from_slice(signal);
            out.resize(left + n + right, 0.0);
        }
        PadMode::Reflect => {
            for i in 0..left {
                let src = -(left as isize) + (i as isize);
                out.push(signal[reflect_index(src, n)]);
            }
            out.extend_from_slice(signal);
            for i in 0..right {
                let src = (n as isize) + (i as isize);
                out.push(signal[reflect_index(src, n)]);
            }
        }
    }
    out
}

/// Closed-form reflect index into `0..len` (matches PyTorch/librosa reflect padding without
/// repeating boundary elements, and safely handles padding wider than `len`).
#[inline]
pub(crate) fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * (len - 1)) as isize;
    let m = idx.rem_euclid(period) as usize;
    if m < len { m } else { (period as usize) - m }
}

/// Mel frequency scale formula.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MelScale {
    /// Piecewise linear below 1000 Hz and logarithmic above 1000 Hz (librosa / Slaney default).
    Slaney,
    /// HTK formula `2595 * log10(1 + f / 700)`.
    Htk,
}

/// Triangular mel band normalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MelNorm {
    /// Unnormalized peak-1 triangles.
    None,
    /// Constant area normalization `2 / (f_{m+2} - f_m)` (Slaney / librosa / Whisper / NeMo).
    Slaney,
}

/// Converts frequency in Hz to mel scale.
pub fn hz_to_mel(hz: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Htk => 2595.0 * (1.0 + hz / 700.0).log10(),
        MelScale::Slaney => {
            let f_sp = 200.0 / 3.0;
            let min_log_hz = 1000.0;
            let min_log_mel = min_log_hz / f_sp;
            if hz < min_log_hz {
                hz / f_sp
            } else {
                let logstep = 6.4_f64.ln() / 27.0;
                min_log_mel + (hz / min_log_hz).ln() / logstep
            }
        }
    }
}

/// Converts mel value back to frequency in Hz.
pub fn mel_to_hz(mel: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Htk => 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0),
        MelScale::Slaney => {
            let f_sp = 200.0 / 3.0;
            let min_log_hz = 1000.0;
            let min_log_mel = min_log_hz / f_sp;
            if mel < min_log_mel {
                mel * f_sp
            } else {
                let logstep = 6.4_f64.ln() / 27.0;
                min_log_hz * (logstep * (mel - min_log_mel)).exp()
            }
        }
    }
}

/// Mel filterbank configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub n_mels: usize,
    pub f_min: f64,
    pub f_max: f64,
    pub scale: MelScale,
    pub norm: MelNorm,
}

impl MelConfig {
    /// 80-mel Slaney filterbank (Whisper / Smart-Turn v3 at 16 kHz, `n_fft = 400`).
    pub fn smart_turn_80() -> Self {
        MelConfig {
            sample_rate: 16_000,
            n_fft: 400,
            n_mels: 80,
            f_min: 0.0,
            f_max: 8_000.0,
            scale: MelScale::Slaney,
            norm: MelNorm::Slaney,
        }
    }

    /// 128-mel Slaney filterbank (Parakeet-TDT & EmbeddingGemma 2 Audio at 16 kHz, `n_fft = 512`).
    pub fn parakeet_128() -> Self {
        MelConfig {
            sample_rate: 16_000,
            n_fft: 512,
            n_mels: 128,
            f_min: 0.0,
            f_max: 8_000.0,
            scale: MelScale::Slaney,
            norm: MelNorm::Slaney,
        }
    }
}

/// Precomputed mel filterbank matrix `[n_mels, n_fft/2 + 1]` in row-major order.
#[derive(Clone, Debug)]
pub struct MelFilterbank {
    n_mels: usize,
    n_freq: usize,
    weights: Vec<f32>,
}

impl MelFilterbank {
    /// Builds a triangular mel filterbank matrix from `cfg`.
    pub fn new(cfg: MelConfig) -> Result<Self> {
        if cfg.sample_rate == 0 {
            return Err(DspError::InvalidParam("sample_rate must be > 0".into()));
        }
        if cfg.n_fft == 0 || cfg.n_mels == 0 {
            return Err(DspError::InvalidParam(
                "n_fft and n_mels must be >= 1".into(),
            ));
        }
        let nyquist = f64::from(cfg.sample_rate) * 0.5;
        if !cfg.f_min.is_finite()
            || !cfg.f_max.is_finite()
            || cfg.f_min < 0.0
            || cfg.f_max <= cfg.f_min
            || cfg.f_max > nyquist + 1e-6
        {
            return Err(DspError::InvalidParam(format!(
                "invalid frequency range [{}, {}] for nyquist {nyquist}",
                cfg.f_min, cfg.f_max
            )));
        }

        let n_freq = cfg.n_fft / 2 + 1;
        let fft_freqs: Vec<f64> = (0..n_freq)
            .map(|k| (k as f64) * f64::from(cfg.sample_rate) / (cfg.n_fft as f64))
            .collect();

        let mel_min = hz_to_mel(cfg.f_min, cfg.scale);
        let mel_max = hz_to_mel(cfg.f_max, cfg.scale);
        let n_pts = cfg.n_mels + 2;
        let mel_freqs: Vec<f64> = (0..n_pts)
            .map(|i| {
                let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_pts - 1) as f64);
                mel_to_hz(m, cfg.scale)
            })
            .collect();

        let mut weights = vec![0.0_f32; cfg.n_mels * n_freq];
        for m in 0..cfg.n_mels {
            let f_left = mel_freqs[m];
            let f_center = mel_freqs[m + 1];
            let f_right = mel_freqs[m + 2];
            let denom_l = f_center - f_left;
            let denom_r = f_right - f_center;
            let norm = match cfg.norm {
                MelNorm::None => 1.0,
                MelNorm::Slaney => 2.0 / (f_right - f_left),
            };
            for (k, &f) in fft_freqs.iter().enumerate() {
                let lower = if denom_l > 0.0 {
                    (f - f_left) / denom_l
                } else {
                    0.0
                };
                let upper = if denom_r > 0.0 {
                    (f_right - f) / denom_r
                } else {
                    0.0
                };
                let w = lower.min(upper).max(0.0) * norm;
                weights[m * n_freq + k] = w as f32;
            }
        }

        Ok(MelFilterbank {
            n_mels: cfg.n_mels,
            n_freq,
            weights,
        })
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    pub fn n_freq(&self) -> usize {
        self.n_freq
    }

    /// Filterbank matrix `[n_mels, n_freq]`.
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Projects a `[n_freq, n_frames]` power (or magnitude) spectrogram -> `[n_mels, n_frames]`.
    pub fn apply(&self, spec: &[f32], n_frames: usize) -> Result<Vec<f32>> {
        let expected = self
            .n_freq
            .checked_mul(n_frames)
            .ok_or_else(|| DspError::Shape("mel spectrogram size overflow".into()))?;
        if spec.len() != expected {
            return Err(DspError::Shape(format!(
                "spec length {} != n_freq({}) * n_frames({})",
                spec.len(),
                self.n_freq,
                n_frames
            )));
        }
        let mut out = vec![0.0_f32; self.n_mels * n_frames];
        for m in 0..self.n_mels {
            let row = &self.weights[m * self.n_freq..(m + 1) * self.n_freq];
            for t in 0..n_frames {
                let mut acc = 0.0_f64;
                for (f, &w) in row.iter().enumerate() {
                    if w != 0.0 {
                        acc += f64::from(w) * f64::from(spec[f * n_frames + t]);
                    }
                }
                out[m * n_frames + t] = acc as f32;
            }
        }
        Ok(out)
    }

    /// Projects a `[n_freq, n_frames]` power spectrogram and applies natural log `ln(max(mel, floor))`.
    pub fn apply_log_mel(
        &self,
        power_spec: &[f32],
        n_frames: usize,
        floor: f32,
    ) -> Result<Vec<f32>> {
        let mut mel = self.apply(power_spec, n_frames)?;
        for v in &mut mel {
            *v = v.max(floor).ln();
        }
        Ok(mel)
    }

    /// Projects a `[n_freq, n_frames]` power spectrogram and applies base-10 log `log10(max(mel, floor))`.
    pub fn apply_log10_mel(
        &self,
        power_spec: &[f32],
        n_frames: usize,
        floor: f32,
    ) -> Result<Vec<f32>> {
        let mut mel = self.apply(power_spec, n_frames)?;
        for v in &mut mel {
            *v = v.max(floor).log10();
        }
        Ok(mel)
    }
}
