//! Stage 4b: ISTFTNet `Generator` (`m_source` harmonic NSF, source STFT, upsample stages,
//! `AdaINResBlock1` with Snake activation, `conv_post`, phase unwrap, and periodic Hann COLA ISTFT).

use std::f32::consts::PI;

use audio_dsp::stft::{PadMode, StftConfig, StftOutput, StftPlan, WindowKind};
use gpu_rt::{Backend, Elem, View};

use crate::config::{KokoroConfig, SAMPLE_RATE};
use crate::error::{KokoroError, Result};
use crate::kernels::{
    Conv1dGpu, ConvTranspose1dGpu, KokoroGpu, LEAKY_SLOPE_GEN_POST, LEAKY_SLOPE_GEN_UP, LinearGpu,
    NORM_EPS, TensorLoader,
};

/// Harmonic-plus-noise excitation mode for ISTFTNet `m_source`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceMode {
    /// Deterministic zero-noise mode (`rand_ini = 0`, `noise = 0`) for exact neural parity
    /// against `oracle.npz` `zeronoise` waveforms (`SNR >= 50 dB` F32 / `>= 42 dB` BF16).
    ZeroNoise,
    /// Natural speech mode with Kokoro `SineGen` pre-downsample `rand_ini` semantics and
    /// Gaussian voiced/unvoiced noise, seeded deterministically via SplitMix64 + Box-Muller.
    Stochastic { seed: u64 },
}

struct AdaInResBlock1Gpu<B: Backend> {
    channels: usize,
    max_pad: usize,
    /// Stacked style projections `[adain1.0, adain2.0, adain1.1, adain2.1, adain1.2, adain2.2]`
    /// (`[12 * C, style_dim]`), evaluated in one launch per block instead of 6×2 tiny launches.
    adain_all: LinearGpu<B>,
    alpha1: [View<B>; 3],
    alpha2: [View<B>; 3],
    convs1: [Conv1dGpu<B>; 3],
    convs2: [Conv1dGpu<B>; 3],
}

impl<B: Backend> AdaInResBlock1Gpu<B> {
    fn load(
        loader: &TensorLoader<'_>,
        gpu: &KokoroGpu<B>,
        prefix: &str,
        channels: usize,
        kernel_size: usize,
        dilations: &[usize],
    ) -> Result<Self> {
        let mut adain_prefixes = Vec::with_capacity(6);
        let mut alpha1 = Vec::with_capacity(3);
        let mut alpha2 = Vec::with_capacity(3);
        let mut convs1 = Vec::with_capacity(3);
        let mut convs2 = Vec::with_capacity(3);

        let pad2 = (kernel_size - 1) / 2;
        let mut max_pad = pad2;
        for (j, &dil) in dilations.iter().take(3).enumerate() {
            adain_prefixes.push(format!("{prefix}.adain1.{j}.fc"));
            adain_prefixes.push(format!("{prefix}.adain2.{j}.fc"));
            alpha1.push(loader.upload_f32(gpu, &format!("{prefix}.alpha1.{j}"))?);
            alpha2.push(loader.upload_f32(gpu, &format!("{prefix}.alpha2.{j}"))?);
            let pad1 = (kernel_size * dil - dil) / 2;
            max_pad = max_pad.max(pad1);
            convs1.push(loader.load_wn_conv1d(
                gpu,
                &format!("{prefix}.convs1.{j}"),
                1,
                dil,
                pad1,
                true,
                false,
            )?);
            convs2.push(loader.load_wn_conv1d(
                gpu,
                &format!("{prefix}.convs2.{j}"),
                1,
                1,
                pad2,
                true,
                false,
            )?);
        }
        let adain_all = loader.load_stacked_linears(gpu, &adain_prefixes, true)?;

        Ok(AdaInResBlock1Gpu {
            channels,
            max_pad,
            adain_all,
            alpha1: alpha1.try_into().ok().expect("3 alpha1"),
            alpha2: alpha2.try_into().ok().expect("3 alpha2"),
            convs1: convs1.try_into().ok().expect("3 convs1"),
            convs2: convs2.try_into().ok().expect("3 convs2"),
        })
    }

    fn forward(
        &self,
        gpu: &KokoroGpu<B>,
        batch: &mut B::Batch,
        x_in: &View<B>,
        t_len: usize,
        s_ref: &View<B>,
    ) -> Result<View<B>> {
        let c = self.channels;
        let elems = (c * t_len) as u64;
        let mut x = x_in.clone();
        let gb_all = gpu.scratch(batch, Elem::F32, (12 * c) as u64)?;
        gpu.linear(batch, &self.adain_all, s_ref, 1, &gb_all)?;

        let use_nax_padded =
            gpu.has_nax && self.convs1[0].koc_packed && self.convs1[0].weight.elem == Elem::BF16;
        let xt2 = gpu.scratch(batch, Elem::F32, elems)?;

        if use_nax_padded {
            // Pre-pad left/right margins in adain_act so 100% of NAX Conv1d tiles run direct
            // device-to-matmul2d with zero threadgroup memory and zero barriers.
            let x_pad_left = self.max_pad.next_multiple_of(16).max(16);
            let x_stride = (x_pad_left + t_len + self.max_pad + 64).next_multiple_of(16);
            let pad_elems = (c * x_stride) as u64;
            let xt1 = gpu.scratch(batch, Elem::F16, pad_elems)?;
            let xt3 = gpu.scratch(batch, Elem::F16, pad_elems)?;
            for j in 0..3 {
                let gb1 = gb_all.slice(((2 * j) * 2 * c) as u64, (2 * c) as u64);
                let gb2 = gb_all.slice(((2 * j + 1) * 2 * c) as u64, (2 * c) as u64);
                gpu.adain_act_padded(
                    batch,
                    &x,
                    &gb1,
                    Some(&self.alpha1[j]),
                    c,
                    t_len,
                    NORM_EPS,
                    0.0,
                    2,
                    x_pad_left,
                    x_stride,
                    &xt1,
                )?;
                gpu.conv1d_nax_padded(
                    batch,
                    &self.convs1[j],
                    &xt1,
                    x_stride,
                    x_pad_left,
                    t_len,
                    None,
                    &xt2,
                )?;

                gpu.adain_act_padded(
                    batch,
                    &xt2,
                    &gb2,
                    Some(&self.alpha2[j]),
                    c,
                    t_len,
                    NORM_EPS,
                    0.0,
                    2,
                    x_pad_left,
                    x_stride,
                    &xt3,
                )?;
                let next_x = gpu.scratch(batch, Elem::F32, elems)?;
                gpu.conv1d_nax_padded(
                    batch,
                    &self.convs2[j],
                    &xt3,
                    x_stride,
                    x_pad_left,
                    t_len,
                    Some(&x),
                    &next_x,
                )?;
                x = next_x;
            }
        } else {
            let xt1 = gpu.scratch(batch, Elem::F32, elems)?;
            let xt3 = gpu.scratch(batch, Elem::F32, elems)?;
            for j in 0..3 {
                let gb1 = gb_all.slice(((2 * j) * 2 * c) as u64, (2 * c) as u64);
                let gb2 = gb_all.slice(((2 * j + 1) * 2 * c) as u64, (2 * c) as u64);
                gpu.adain_act(
                    batch,
                    &x,
                    &gb1,
                    Some(&self.alpha1[j]),
                    c,
                    t_len,
                    NORM_EPS,
                    0.0,
                    2,
                    &xt1,
                )?;
                gpu.conv1d(batch, &self.convs1[j], &xt1, t_len, &xt2)?;

                gpu.adain_act(
                    batch,
                    &xt2,
                    &gb2,
                    Some(&self.alpha2[j]),
                    c,
                    t_len,
                    NORM_EPS,
                    0.0,
                    2,
                    &xt3,
                )?;
                let next_x = gpu.scratch(batch, Elem::F32, elems)?;
                gpu.conv1d_with_residual(batch, &self.convs2[j], &xt3, t_len, Some(&x), &next_x)?;
                x = next_x;
            }
        }
        Ok(x)
    }
}

/// Per-substage timings (ms) for `GeneratorGpu::forward_neural_profiled`.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct GeneratorStageTimings {
    pub ups0_ms: f64,
    pub noise0_ms: f64,
    pub res0_ms: f64,
    pub ups1_ms: f64,
    pub noise1_ms: f64,
    pub res1_ms: f64,
    pub conv_post_ms: f64,
    pub res1_adain_ms: f64,
    pub res1_conv_ms: f64,
}

/// Precomputed 20-point real DFT/IDFT + periodic Hann COLA tables for Kokoro's fixed
/// `n_fft = 20, hop = 5` STFT/ISTFT (bit-accurate to `audio_dsp::StftPlan`, ~10× faster).
struct FastKokoroStft20 {
    hann: [f32; 20],
    hann_f64: [f64; 20],
    /// `fwd_cos[k][n] = cos(2*pi*k*n / 20)` in `f64` (exact `audio_dsp::StftPlan` DFT order).
    fwd_cos: [[f64; 20]; 11],
    /// `fwd_sin[k][n] = -sin(2*pi*k*n / 20)` in `f64` (exact `audio_dsp::StftPlan` DFT order).
    fwd_sin: [[f64; 20]; 11],
    /// `inv_cos[n-1][k] = (hann[n] / 20) * (1 if k==0||k==10 else 2) * cos(2*pi*k*n / 20)`.
    inv_cos: [[f32; 11]; 9],
    /// `inv_sin[n-1][k-1] = -(hann[n] / 10) * sin(2*pi*k*n / 20)` for `k in 1..10`.
    inv_sin: [[f32; 9]; 9],
}

impl FastKokoroStft20 {
    fn new() -> Self {
        let n_fft = 20.0_f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut hann = [0.0_f32; 20];
        let mut hann_f64 = [0.0_f64; 20];
        for n in 0..20 {
            let h = 0.5 * (1.0 - (two_pi * n as f64 / n_fft).cos());
            hann[n] = h as f32;
            hann_f64[n] = f64::from(hann[n]);
        }
        let mut fwd_cos = [[0.0_f64; 20]; 11];
        let mut fwd_sin = [[0.0_f64; 20]; 11];
        for k in 0..11 {
            for n in 0..20 {
                let ang = -two_pi * (k * n) as f64 / n_fft;
                fwd_cos[k][n] = ang.cos();
                fwd_sin[k][n] = ang.sin();
            }
        }
        let mut inv_cos = [[0.0_f32; 11]; 9];
        let mut inv_sin = [[0.0_f32; 9]; 9];
        for n in 1..10 {
            let h = 0.5 * (1.0 - (two_pi * n as f64 / n_fft).cos());
            for (k, slot) in inv_cos[n - 1].iter_mut().enumerate() {
                let mult = if k == 0 || k == 10 { 1.0 } else { 2.0 };
                let ang = two_pi * (k * n) as f64 / n_fft;
                *slot = ((h / n_fft) * mult * ang.cos()) as f32;
            }
            for (idx, slot) in inv_sin[n - 1].iter_mut().enumerate() {
                let k = idx + 1;
                let ang = two_pi * (k * n) as f64 / n_fft;
                *slot = (-(h / 10.0) * ang.sin()) as f32;
            }
        }
        FastKokoroStft20 {
            hann,
            hann_f64,
            fwd_cos,
            fwd_sin,
            inv_cos,
            inv_sin,
        }
    }

    #[inline]
    fn reflect_idx(idx: isize, len: usize) -> usize {
        if len <= 1 {
            return 0;
        }
        let period = (2 * (len - 1)) as isize;
        let mut r = idx.rem_euclid(period);
        if r >= len as isize {
            r = period - r;
        }
        r as usize
    }

    fn stft_mag_phase(&self, signal: &[f32]) -> (Vec<f32>, usize) {
        let len = signal.len();
        let pad = 10usize;
        let hop = 5usize;
        let n_frames = (len + 2 * pad - 20) / hop + 1;
        let mut har = vec![0.0_f32; 22 * n_frames];
        let (mag_all, phase_all) = har.split_at_mut(11 * n_frames);

        for f in 0..n_frames {
            let start = (f * hop) as isize - pad as isize;
            let mut w = [0.0_f64; 20];
            if start >= 0 && (start as usize) + 20 <= len {
                let s = &signal[start as usize..start as usize + 20];
                for n in 1..20 {
                    w[n] = f64::from(s[n]) * self.hann_f64[n];
                }
            } else {
                for n in 1..20 {
                    w[n] = f64::from(signal[Self::reflect_idx(start + n as isize, len)])
                        * self.hann_f64[n];
                }
            }

            for k in 0..11 {
                let fc = &self.fwd_cos[k];
                let fs = &self.fwd_sin[k];
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for n in 1..20 {
                    re += w[n] * fc[n];
                    im += w[n] * fs[n];
                }
                let re32 = re as f32;
                let im32 = im as f32;
                let idx = k * n_frames + f;
                mag_all[idx] = (re32 * re32 + im32 * im32).sqrt();
                phase_all[idx] = im32.atan2(re32);
            }
        }
        (har, n_frames)
    }

    fn post_istft(
        &self,
        post: &[f32],
        n_frames: usize,
        target_samples: usize,
        capture_spec: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let nf = 11usize;
        let hop = 5usize;
        let pad = 10usize;
        let half = nf * n_frames;
        let full_len = (n_frames - 1) * hop + 20;

        let mut spec_mag = if capture_spec {
            vec![0.0_f32; half]
        } else {
            Vec::new()
        };
        let mut spec_phase = if capture_spec {
            vec![0.0_f32; half]
        } else {
            Vec::new()
        };
        let mut buf = vec![0.0_f32; full_len];

        for f in 0..n_frames {
            let mut re = [0.0_f32; 11];
            let mut im = [0.0_f32; 11];
            for k in 0..11 {
                let idx = k * n_frames + f;
                let mag = post[idx].exp();
                // sin(v) in [-1, 1] => consecutive frame diffs <= 2 < pi, so phase unwrap is a no-op.
                let ph = post[half + idx].sin();
                if capture_spec {
                    spec_mag[idx] = mag;
                    spec_phase[idx] = ph;
                }
                let (s, c) = ph.sin_cos();
                re[k] = mag * c;
                im[k] = mag * s;
            }

            let base = f * hop;
            // n = 0 has hann[0] == 0.0 (contributes 0)
            for n in 1..10 {
                let ic = &self.inv_cos[n - 1];
                let is = &self.inv_sin[n - 1];
                let mut ev = ic[0] * re[0] + ic[10] * re[10];
                let mut od = 0.0_f32;
                for k in 1..10 {
                    ev += ic[k] * re[k];
                    od += is[k - 1] * im[k];
                }
                buf[base + n] += ev + od;
                buf[base + 20 - n] += ev - od;
            }
            // n = 10 (hann[10] == 1.0, sin(k*pi) == 0.0)
            let mut y10 = re[0] + re[10];
            for (k, &rk) in re.iter().enumerate().take(10).skip(1) {
                y10 += if k & 1 == 0 { 2.0 * rk } else { -2.0 * rk };
            }
            buf[base + 10] += y10 * 0.05;
        }

        // Exact COLA normalization: periodic Hann(20) with hop=5 sums to 1.5 in [10 .. full_len - 10).
        let end = (pad + target_samples).min(full_len);
        let mut audio = vec![0.0_f32; target_samples];
        let interior_end = full_len.saturating_sub(10).min(end);
        let inv_cola = 1.0_f32 / 1.5_f32;
        if pad < interior_end {
            for (dst, &src) in audio[..interior_end - pad]
                .iter_mut()
                .zip(buf[pad..interior_end].iter())
            {
                *dst = src * inv_cola;
            }
        }
        // Boundary tail if target_samples extends past full_len - 10
        if interior_end < end {
            let mut win_sq = vec![0.0_f32; end - interior_end];
            let first_f = interior_end.saturating_sub(19) / hop;
            for f in first_f..n_frames {
                let base = f * hop;
                for n in 0..20 {
                    let pos = base + n;
                    if pos >= interior_end && pos < end {
                        let h = self.hann[n];
                        win_sq[pos - interior_end] += h * h;
                    }
                }
            }
            for pos in interior_end..end {
                let d = win_sq[pos - interior_end];
                audio[pos - pad] = if d > 1e-8 { buf[pos] / d } else { 0.0 };
            }
        }

        (spec_mag, spec_phase, audio)
    }
}

/// GPU + DSP weights for ISTFTNet `Generator`.
pub struct GeneratorGpu<B: Backend> {
    upsample_factor: usize,
    n_fft: usize,
    n_freq: usize,
    num_kernels: usize,
    stft_plan: StftPlan,
    fast_stft20: Option<FastKokoroStft20>,
    // m_source.l_linear (9 -> 1) kept on host
    source_w: [f32; 9],
    source_b: f32,
    // Upsample & residual blocks
    ups: [ConvTranspose1dGpu<B>; 2],
    noise_convs: [Conv1dGpu<B>; 2],
    noise_res: [AdaInResBlock1Gpu<B>; 2],
    resblocks: Vec<AdaInResBlock1Gpu<B>>,
    conv_post: Conv1dGpu<B>,
}

impl<B: Backend> GeneratorGpu<B> {
    pub fn load(cfg: &KokoroConfig, loader: &TensorLoader<'_>, gpu: &KokoroGpu<B>) -> Result<Self> {
        let g = &cfg.istftnet;
        let upsample_factor = g.total_upsample_factor();
        let n_fft = g.gen_istft_n_fft;
        let hop = g.gen_istft_hop_size;
        let n_freq = g.n_freq();
        let c0 = g.upsample_initial_channel; // 512
        let c1 = c0 / 2; // 256
        let c2 = c0 / 4; // 128

        let stft_plan = StftPlan::new(StftConfig {
            n_fft,
            hop_length: hop,
            win_length: n_fft,
            window: WindowKind::Periodic,
            center: true,
            pad_mode: PadMode::Reflect,
        })?;

        let (_, sw) = loader.read_f32("decoder.generator.m_source.l_linear.weight")?;
        let (_, sb) = loader.read_f32("decoder.generator.m_source.l_linear.bias")?;
        let mut source_w = [0.0_f32; 9];
        source_w.copy_from_slice(&sw[..9]);
        let source_b = sb[0];

        let pad0 = (g.upsample_kernel_sizes[0] - g.upsample_rates[0]) / 2;
        let pad1 = (g.upsample_kernel_sizes[1] - g.upsample_rates[1]) / 2;
        let ups = [
            loader.load_wn_conv_transpose1d(
                gpu,
                "decoder.generator.ups.0",
                g.upsample_rates[0],
                pad0,
                1,
                false,
            )?,
            loader.load_wn_conv_transpose1d(
                gpu,
                "decoder.generator.ups.1",
                g.upsample_rates[1],
                pad1,
                1,
                false,
            )?,
        ];

        let noise_s0 = g.upsample_rates[1]; // 6
        let noise_p0 = (noise_s0 * 2 - noise_s0) / 2; // 3
        let noise_convs = [
            loader.load_plain_conv1d(
                gpu,
                "decoder.generator.noise_convs.0",
                noise_s0,
                1,
                noise_p0,
                false,
            )?,
            loader.load_plain_conv1d(gpu, "decoder.generator.noise_convs.1", 1, 1, 0, false)?,
        ];

        let noise_res = [
            AdaInResBlock1Gpu::load(
                loader,
                gpu,
                "decoder.generator.noise_res.0",
                c1,
                7,
                &[1, 3, 5],
            )?,
            AdaInResBlock1Gpu::load(
                loader,
                gpu,
                "decoder.generator.noise_res.1",
                c2,
                11,
                &[1, 3, 5],
            )?,
        ];

        let num_kernels = g.resblock_kernel_sizes.len();
        let mut resblocks = Vec::with_capacity(2 * num_kernels);
        for i in 0..2 {
            let ch = if i == 0 { c1 } else { c2 };
            for (j, (&k, dils)) in g
                .resblock_kernel_sizes
                .iter()
                .zip(g.resblock_dilation_sizes.iter())
                .enumerate()
            {
                resblocks.push(AdaInResBlock1Gpu::load(
                    loader,
                    gpu,
                    &format!("decoder.generator.resblocks.{}", i * num_kernels + j),
                    ch,
                    k,
                    dils,
                )?);
            }
        }

        let conv_post =
            loader.load_wn_conv1d(gpu, "decoder.generator.conv_post", 1, 1, 3, true, true)?;

        let fast_stft20 = if n_fft == 20 && hop == 5 {
            Some(FastKokoroStft20::new())
        } else {
            None
        };

        Ok(GeneratorGpu {
            upsample_factor,
            n_fft,
            n_freq,
            num_kernels,
            stft_plan,
            fast_stft20,
            source_w,
            source_b,
            ups,
            noise_convs,
            noise_res,
            resblocks,
            conv_post,
        })
    }

    pub fn upsample_factor(&self) -> usize {
        self.upsample_factor
    }

    pub fn n_freq(&self) -> usize {
        self.n_freq
    }

    /// Computes source STFT `har [2 * n_freq, n_frames]` from an existing `har_source` waveform.
    pub fn stft_of_source(&self, har_source: &[f32]) -> Result<(Vec<f32>, usize)> {
        if let Some(fast) = &self.fast_stft20
            && har_source.len() >= 11
        {
            return Ok(fast.stft_mag_phase(har_source));
        }
        let stft = self.stft_plan.stft(har_source)?;
        let n_frames = stft.n_frames;
        let mag = stft.magnitude();
        let phase = stft.phase();
        let mut har = Vec::with_capacity(2 * self.n_freq * n_frames);
        har.extend_from_slice(&mag);
        har.extend_from_slice(&phase);
        Ok((har, n_frames))
    }

    /// Generates `har_source [n_samples]` and source STFT `har [2 * n_freq, n_frames]` on CPU.
    pub fn build_source_and_stft(
        &self,
        f0: &[f32],
        mode: SourceMode,
    ) -> Result<(Vec<f32>, Vec<f32>, usize)> {
        let har_source = generate_harmonic_source(
            f0,
            &self.source_w,
            self.source_b,
            self.upsample_factor,
            SAMPLE_RATE as f32,
            mode,
        );
        let (har, n_frames) = self.stft_of_source(&har_source)?;
        Ok((har_source, har, n_frames))
    }

    /// Runs the neural upsampling + `AdaINResBlock1` + `conv_post` stages on GPU, returning
    /// `conv_post_out [2 * n_freq, n_frames]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_neural(
        &self,
        gpu: &KokoroGpu<B>,
        batch: &mut B::Batch,
        x_in: &View<B>,
        t_in: usize,
        har: &View<B>,
        har_frames: usize,
        s_ref: &View<B>,
    ) -> Result<(View<B>, usize)> {
        let mut x = x_in.clone();
        let mut cur_t = t_in;

        for i in 0..2 {
            let x_act = gpu.scratch(batch, Elem::F32, x.len)?;
            gpu.leaky_relu(batch, &x, LEAKY_SLOPE_GEN_UP, &x_act)?;

            let c_out = self.ups[i].params.c_out;
            let src_t = self.noise_convs[i].params.output_len(har_frames)?;
            let src_conv = gpu.scratch(batch, Elem::F32, (c_out * src_t) as u64)?;
            gpu.conv1d(batch, &self.noise_convs[i], har, har_frames, &src_conv)?;
            let x_source = self.noise_res[i].forward(gpu, batch, &src_conv, src_t, s_ref)?;

            let up_t = self.ups[i].params.output_len(cur_t)?;
            let x_up = gpu.scratch(batch, Elem::F32, (c_out * up_t) as u64)?;
            gpu.conv_transpose1d(batch, &self.ups[i], &x_act, cur_t, &x_up)?;

            // Last upsample quirk: left zero-pad by 1 sample (matches mlx_audio reflection_pad).
            let (x_aligned, next_t) = if i == 1 {
                let padded_t = up_t + 1;
                let padded = gpu.scratch(batch, Elem::F32, (c_out * padded_t) as u64)?;
                gpu.slice_pad_t(batch, &x_up, c_out, up_t, padded_t, 1, &padded)?;
                (padded, padded_t)
            } else {
                (x_up, up_t)
            };

            if next_t != src_t {
                return Err(KokoroError::Shape(format!(
                    "generator stage {i} upsampled len {next_t} != source len {src_t}"
                )));
            }

            let x_sum = gpu.scratch(batch, Elem::F32, (c_out * next_t) as u64)?;
            gpu.ops.add(batch, &x_aligned, &x_source, &x_sum)?;

            let base = i * self.num_kernels;
            if self.num_kernels == 3 {
                let r0 = self.resblocks[base].forward(gpu, batch, &x_sum, next_t, s_ref)?;
                let r1 = self.resblocks[base + 1].forward(gpu, batch, &x_sum, next_t, s_ref)?;
                let r2 = self.resblocks[base + 2].forward(gpu, batch, &x_sum, next_t, s_ref)?;
                let avg = gpu.scratch(batch, Elem::F32, (c_out * next_t) as u64)?;
                gpu.avg3(batch, &r0, &r1, &r2, 1.0 / 3.0, &avg)?;
                x = avg;
            } else {
                let mut acc = self.resblocks[base].forward(gpu, batch, &x_sum, next_t, s_ref)?;
                for j in 1..self.num_kernels {
                    let rb = self.resblocks[base + j].forward(gpu, batch, &x_sum, next_t, s_ref)?;
                    let tmp = gpu.scratch(batch, Elem::F32, (c_out * next_t) as u64)?;
                    gpu.ops.add(batch, &acc, &rb, &tmp)?;
                    acc = tmp;
                }
                let scaled = gpu.scratch(batch, Elem::F32, (c_out * next_t) as u64)?;
                gpu.ops
                    .scale(batch, &acc, 1.0 / (self.num_kernels as f32), &scaled)?;
                x = scaled;
            }
            cur_t = next_t;
        }

        let x_post_act = gpu.scratch(batch, Elem::F32, x.len)?;
        gpu.leaky_relu(batch, &x, LEAKY_SLOPE_GEN_POST, &x_post_act)?;
        let out_t = self.conv_post.params.output_len(cur_t)?;
        let out_c = self.conv_post.params.c_out;
        let post_out = gpu.scratch(batch, Elem::F32, (out_c * out_t) as u64)?;
        gpu.conv1d(batch, &self.conv_post, &x_post_act, cur_t, &post_out)?;
        Ok((post_out, out_t))
    }

    /// Profiled version of `forward_neural` committing after each sub-stage to measure GPU time.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_neural_profiled(
        &self,
        gpu: &KokoroGpu<B>,
        x_in: &View<B>,
        t_in: usize,
        har: &View<B>,
        har_frames: usize,
        s_ref: &View<B>,
    ) -> Result<GeneratorStageTimings> {
        use std::time::Instant;
        let persist = |v: &View<B>, b: &mut B::Batch| -> Result<View<B>> {
            let buf = gpu.backend.alloc(v.len * 4, gpu_rt::BufKind::Scratch)?;
            let keep = View::new(buf, Elem::F32, v.len);
            gpu.ops.copy(b, v, &keep)?;
            Ok(keep)
        };

        let mut timings = GeneratorStageTimings::default();
        let mut x = x_in.clone();
        let mut cur_t = t_in;

        for i in 0..2 {
            let c_out = self.ups[i].params.c_out;
            let src_t = self.noise_convs[i].params.output_len(har_frames)?;
            let up_t = self.ups[i].params.output_len(cur_t)?;

            // 1. leaky_relu + ups[i] (+ optional pad)
            let t0 = Instant::now();
            let mut b = gpu.backend.begin();
            let x_act = gpu.scratch(&mut b, Elem::F32, x.len)?;
            gpu.leaky_relu(&mut b, &x, LEAKY_SLOPE_GEN_UP, &x_act)?;
            let x_up = gpu.scratch(&mut b, Elem::F32, (c_out * up_t) as u64)?;
            gpu.conv_transpose1d(&mut b, &self.ups[i], &x_act, cur_t, &x_up)?;
            let (x_aligned, next_t) = if i == 1 {
                let padded_t = up_t + 1;
                let padded = gpu.scratch(&mut b, Elem::F32, (c_out * padded_t) as u64)?;
                gpu.slice_pad_t(&mut b, &x_up, c_out, up_t, padded_t, 1, &padded)?;
                (padded, padded_t)
            } else {
                (x_up, up_t)
            };
            let x_aligned_keep = persist(&x_aligned, &mut b)?;
            let tk = gpu.backend.commit(b);
            gpu.backend.wait(tk)?;
            let ups_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 2. noise_convs[i] + noise_res[i] + add
            let t1 = Instant::now();
            let mut b = gpu.backend.begin();
            let src_conv = gpu.scratch(&mut b, Elem::F32, (c_out * src_t) as u64)?;
            gpu.conv1d(&mut b, &self.noise_convs[i], har, har_frames, &src_conv)?;
            let x_source = self.noise_res[i].forward(gpu, &mut b, &src_conv, src_t, s_ref)?;
            let x_sum = gpu.scratch(&mut b, Elem::F32, (c_out * next_t) as u64)?;
            gpu.ops.add(&mut b, &x_aligned_keep, &x_source, &x_sum)?;
            let x_sum_keep = persist(&x_sum, &mut b)?;
            let tk = gpu.backend.commit(b);
            gpu.backend.wait(tk)?;
            let noise_ms = t1.elapsed().as_secs_f64() * 1000.0;

            // 3. resblocks[base..base+num_kernels] + avg3
            let t2 = Instant::now();
            let mut b = gpu.backend.begin();
            let base = i * self.num_kernels;
            let r0 = self.resblocks[base].forward(gpu, &mut b, &x_sum_keep, next_t, s_ref)?;
            let r1 = self.resblocks[base + 1].forward(gpu, &mut b, &x_sum_keep, next_t, s_ref)?;
            let r2 = self.resblocks[base + 2].forward(gpu, &mut b, &x_sum_keep, next_t, s_ref)?;
            let avg = gpu.scratch(&mut b, Elem::F32, (c_out * next_t) as u64)?;
            gpu.avg3(&mut b, &r0, &r1, &r2, 1.0 / 3.0, &avg)?;
            let x_next_keep = persist(&avg, &mut b)?;
            let tk = gpu.backend.commit(b);
            gpu.backend.wait(tk)?;
            let res_ms = t2.elapsed().as_secs_f64() * 1000.0;

            // Sub-profile stage-1 resblocks (k=3,7,11) in ONE batch per op kind (zero commit overhead)
            if i == 1 {
                let elems = (c_out * next_t) as u64;
                let use_nax_padded = gpu.has_nax
                    && self.resblocks[base].convs1[0].koc_packed
                    && self.resblocks[base].convs1[0].weight.elem == Elem::BF16;
                let x_pad_left = 32usize;
                let x_stride = (x_pad_left + next_t + 32 + 64).next_multiple_of(16);

                // Measure all 18 adain_act + stacked linear calls in one batch
                let ta = Instant::now();
                let mut b = gpu.backend.begin();
                let gb_all = gpu.scratch(&mut b, Elem::F32, (12 * c_out) as u64)?;
                let tmp_out = if use_nax_padded {
                    gpu.scratch(&mut b, Elem::F16, (c_out * x_stride) as u64)?
                } else {
                    gpu.scratch(&mut b, Elem::F32, elems)?
                };
                for k_idx in 0..self.num_kernels {
                    let rb = &self.resblocks[base + k_idx];
                    gpu.linear(&mut b, &rb.adain_all, s_ref, 1, &gb_all)?;
                    for j in 0..3 {
                        let gb1 = gb_all.slice(((2 * j) * 2 * c_out) as u64, (2 * c_out) as u64);
                        let gb2 =
                            gb_all.slice(((2 * j + 1) * 2 * c_out) as u64, (2 * c_out) as u64);
                        if use_nax_padded {
                            gpu.adain_act_padded(
                                &mut b,
                                &x_sum_keep,
                                &gb1,
                                Some(&rb.alpha1[j]),
                                c_out,
                                next_t,
                                NORM_EPS,
                                0.0,
                                2,
                                x_pad_left,
                                x_stride,
                                &tmp_out,
                            )?;
                            gpu.adain_act_padded(
                                &mut b,
                                &x_sum_keep,
                                &gb2,
                                Some(&rb.alpha2[j]),
                                c_out,
                                next_t,
                                NORM_EPS,
                                0.0,
                                2,
                                x_pad_left,
                                x_stride,
                                &tmp_out,
                            )?;
                        } else {
                            gpu.adain_act(
                                &mut b,
                                &x_sum_keep,
                                &gb1,
                                Some(&rb.alpha1[j]),
                                c_out,
                                next_t,
                                NORM_EPS,
                                0.0,
                                2,
                                &tmp_out,
                            )?;
                            gpu.adain_act(
                                &mut b,
                                &x_sum_keep,
                                &gb2,
                                Some(&rb.alpha2[j]),
                                c_out,
                                next_t,
                                NORM_EPS,
                                0.0,
                                2,
                                &tmp_out,
                            )?;
                        }
                    }
                }
                let tk = gpu.backend.commit(b);
                gpu.backend.wait(tk)?;
                timings.res1_adain_ms = ta.elapsed().as_secs_f64() * 1000.0;

                // Measure all 18 conv1d calls in one batch
                let tc = Instant::now();
                let mut b = gpu.backend.begin();
                let tmp_out = gpu.scratch(&mut b, Elem::F32, elems)?;
                let tmp_pad = if use_nax_padded {
                    Some(gpu.scratch(&mut b, Elem::F16, (c_out * x_stride) as u64)?)
                } else {
                    None
                };
                for k_idx in 0..self.num_kernels {
                    let rb = &self.resblocks[base + k_idx];
                    for j in 0..3 {
                        if let Some(ref xp) = tmp_pad {
                            gpu.conv1d_nax_padded(
                                &mut b,
                                &rb.convs1[j],
                                xp,
                                x_stride,
                                x_pad_left,
                                next_t,
                                None,
                                &tmp_out,
                            )?;
                            gpu.conv1d_nax_padded(
                                &mut b,
                                &rb.convs2[j],
                                xp,
                                x_stride,
                                x_pad_left,
                                next_t,
                                Some(&x_sum_keep),
                                &tmp_out,
                            )?;
                        } else {
                            gpu.conv1d(&mut b, &rb.convs1[j], &x_sum_keep, next_t, &tmp_out)?;
                            gpu.conv1d_with_residual(
                                &mut b,
                                &rb.convs2[j],
                                &x_sum_keep,
                                next_t,
                                Some(&x_sum_keep),
                                &tmp_out,
                            )?;
                        }
                    }
                }
                let tk = gpu.backend.commit(b);
                gpu.backend.wait(tk)?;
                timings.res1_conv_ms = tc.elapsed().as_secs_f64() * 1000.0;
            }

            if i == 0 {
                timings.ups0_ms = ups_ms;
                timings.noise0_ms = noise_ms;
                timings.res0_ms = res_ms;
            } else {
                timings.ups1_ms = ups_ms;
                timings.noise1_ms = noise_ms;
                timings.res1_ms = res_ms;
            }
            x = x_next_keep;
            cur_t = next_t;
        }

        let t3 = Instant::now();
        let mut b = gpu.backend.begin();
        let x_post_act = gpu.scratch(&mut b, Elem::F32, x.len)?;
        gpu.leaky_relu(&mut b, &x, LEAKY_SLOPE_GEN_POST, &x_post_act)?;
        let out_t = self.conv_post.params.output_len(cur_t)?;
        let out_c = self.conv_post.params.c_out;
        let post_out = gpu.scratch(&mut b, Elem::F32, (out_c * out_t) as u64)?;
        gpu.conv1d(&mut b, &self.conv_post, &x_post_act, cur_t, &post_out)?;
        let tk = gpu.backend.commit(b);
        gpu.backend.wait(tk)?;
        timings.conv_post_ms = t3.elapsed().as_secs_f64() * 1000.0;

        Ok(timings)
    }

    /// Converts `conv_post` output `[2 * n_freq, n_frames]` into `(spec_mag, spec_phase, audio)`.
    pub fn post_istft(
        &self,
        post: &[f32],
        n_frames: usize,
        target_samples: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.post_istft_opt(post, n_frames, target_samples, true)
    }

    /// Same as [`Self::post_istft`], optionally skipping `spec_mag`/`spec_phase` capture when
    /// only the waveform is needed.
    pub fn post_istft_opt(
        &self,
        post: &[f32],
        n_frames: usize,
        target_samples: usize,
        capture_spec: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let nf = self.n_freq;
        let half = nf * n_frames;
        if post.len() != 2 * half {
            return Err(KokoroError::Shape(format!(
                "conv_post len {} != 2 * n_freq({nf}) * n_frames({n_frames})",
                post.len()
            )));
        }
        if let Some(fast) = &self.fast_stft20
            && n_frames >= 1
        {
            return Ok(fast.post_istft(post, n_frames, target_samples, capture_spec));
        }

        let spec_mag: Vec<f32> = post[..half].iter().map(|&v| v.exp()).collect();
        let spec_phase: Vec<f32> = post[half..].iter().map(|&v| v.sin()).collect();
        let phase_cont = unwrap_phase_time(&spec_phase, nf, n_frames);
        let stft_out = StftOutput::from_mag_phase(nf, n_frames, &spec_mag, &phase_cont)?;
        let audio = self.stft_plan.istft(&stft_out, Some(target_samples))?;
        let _ = self.n_fft;
        Ok((spec_mag, spec_phase, audio))
    }
}

// ---------------------------------------------------------------------------
// Clean-room harmonic NSF source, linear 1D interpolation, and phase unwrap
// ---------------------------------------------------------------------------

/// 1D linear interpolation matching `align_corners = false` with coordinates clamped to `[0, N-1]`.
pub fn linear_interp_1d(input: &[f32], out_len: usize) -> Vec<f32> {
    let in_len = input.len();
    if in_len == 0 || out_len == 0 {
        return Vec::new();
    }
    if in_len == 1 {
        return vec![input[0]; out_len];
    }
    let scale = (in_len as f32) / (out_len as f32);
    let max_idx = (in_len - 1) as f32;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let coord = ((i as f32 + 0.5) * scale - 0.5).clamp(0.0, max_idx);
        let x0 = coord.floor() as usize;
        let x1 = (x0 + 1).min(in_len - 1);
        let w = coord - (x0 as f32);
        out.push(input[x0] * (1.0 - w) + input[x1] * w);
    }
    out
}

/// Phase unwrapping along the time axis for `[n_freq, n_frames]` phase spectra (`discont = pi`).
pub fn unwrap_phase_time(phase: &[f32], n_freq: usize, n_frames: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; n_freq * n_frames];
    let two_pi = 2.0 * PI;
    for f in 0..n_freq {
        let row = &phase[f * n_frames..(f + 1) * n_frames];
        let o = &mut out[f * n_frames..(f + 1) * n_frames];
        if n_frames == 0 {
            continue;
        }
        o[0] = row[0];
        let mut offset = 0.0_f32;
        for t in 1..n_frames {
            let diff = row[t] - row[t - 1];
            let wrapped = (diff + PI).rem_euclid(two_pi) - PI;
            offset += wrapped - diff;
            o[t] = row[t] + offset;
        }
    }
    out
}

/// Deterministic SplitMix64 PRNG for `SourceMode::Stochastic { seed }`.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f32 {
        // Uniform in [0, 1) using top 24 mantissa bits.
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    fn next_normal_pair(&mut self) -> (f32, f32) {
        let u1 = self.next_uniform().max(1e-7);
        let u2 = self.next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

/// Clean-room Kokoro `SourceModuleHnNSF` (`m_source`) generating `har_source` at `24 kHz`.
pub fn generate_harmonic_source(
    f0: &[f32],
    l_linear_w: &[f32; 9],
    l_linear_b: f32,
    upsample_scale: usize,
    sample_rate: f32,
    mode: SourceMode,
) -> Vec<f32> {
    const SINE_AMP: f32 = 0.1;
    const NOISE_STD: f32 = 0.003;
    const VOICED_THRESHOLD: f32 = 10.0;

    let f0_len = f0.len();
    let n_samples = f0_len * upsample_scale;
    if n_samples == 0 {
        return Vec::new();
    }

    let mut rng = match mode {
        SourceMode::ZeroNoise => None,
        SourceMode::Stochastic { seed } => Some(SplitMix64::new(seed)),
    };

    // Kokoro's `SineGen._f02sine` adds `rand_ini ~ Uniform[0, 1)` (harmonics 2..=9) to sample 0
    // of the high-rate `rad_values` array BEFORE linear downsampling by `1 / upsample_scale`
    // (`align_corners = false`). Output index 0 samples source coordinate
    // `0.5 * (upsample_scale - 1)`, so sample 0 carries weight
    // `w0 = (1.0 - 0.5 * (upsample_scale - 1)).max(0.0)`:
    // - `upsample_scale == 1`: `w0 = 1.0`, `w0 * upsample_scale = 1.0` -> `r_ini * 2*pi`
    // - `upsample_scale == 2`: `w0 = 0.5`, `w0 * upsample_scale = 1.0` -> `r_ini * 2*pi`
    // - `upsample_scale >= 3` (Kokoro: `300`, coord `149.5`): `w0 = 0.0` -> `0.0`
    //
    // Preserving pre-downsample `rand_ini` keeps all 9 harmonics phase-locked at Kokoro's
    // `upsample_scale = 300`, matching training and reference `SineGen` and preventing
    // out-of-distribution inter-harmonic interference inside the 20-sample (0.83 ms) source STFT.
    let mut rand_ini = [0.0_f32; 9];
    if upsample_scale <= 2
        && let Some(r) = rng.as_mut()
    {
        for slot in rand_ini.iter_mut().skip(1) {
            *slot = r.next_uniform();
        }
    }

    let mut acc = vec![f64::from(l_linear_b); n_samples];
    let inv_sr = 1.0_f64 / f64::from(sample_rate);
    let two_pi = 2.0_f64 * std::f64::consts::PI;
    let up_f = upsample_scale as f64;
    let max_f0_idx = (f0_len.saturating_sub(1)) as f64;
    let scale_up = (f0_len as f64) / (n_samples as f64);

    // Fast path: when upsample_scale is a multiple of 4 (Kokoro: 300) and f0_len >= 2,
    // each half-block (len = upsample_scale / 2 = 150) has both constant voiced flag and
    // strictly linear phase, so complex phasor recurrence replaces 150 f64::sin() calls
    // with 2 f64::sin_cos() calls (<1e-13 error, bit-identical in f32).
    if upsample_scale.is_multiple_of(4) && f0_len >= 2 {
        let half_u = upsample_scale / 2;
        let inv_u = 1.0_f64 / up_f;
        let sine_amp = f64::from(SINE_AMP);
        let noise_voiced = f64::from(NOISE_STD);
        let noise_unvoiced = f64::from(SINE_AMP) / 3.0;
        let voiced_flags: Vec<bool> = f0.iter().map(|&v| v > VOICED_THRESHOLD).collect();

        // `upsample_scale` is a positive multiple of 4 (>= 4 >= 3), so pre-downsample `rand_ini`
        // has weight 0 and every harmonic starts phase-locked at 0.
        for (h, &w_h) in l_linear_w.iter().enumerate() {
            let mult = (h + 1) as f64;
            let w_h64 = f64::from(w_h);
            let w_sine = w_h64 * sine_amp;
            let mut phase = Vec::with_capacity(f0_len);
            let mut running = 0.0_f64;
            for &f in f0 {
                running += (f64::from(f) * mult * inv_sr).rem_euclid(1.0);
                phase.push(running * two_pi * up_f);
            }

            if let Some(r) = rng.as_mut() {
                for (k, &voiced) in voiced_flags.iter().enumerate() {
                    for half in 0..2 {
                        let base = k * upsample_scale + half * half_u;
                        let (p_start, dp) = if half == 0 {
                            if k == 0 {
                                (phase[0], 0.0)
                            } else {
                                let d = (phase[k] - phase[k - 1]) * inv_u;
                                (phase[k - 1] + d * (half_u as f64 + 0.5), d)
                            }
                        } else if k + 1 == f0_len {
                            (phase[f0_len - 1], 0.0)
                        } else {
                            let d = (phase[k + 1] - phase[k]) * inv_u;
                            (phase[k] + d * 0.5, d)
                        };
                        let dst = &mut acc[base..base + half_u];
                        if voiced {
                            let (mut s, mut c) = p_start.sin_cos();
                            let (sd, cd) = dp.sin_cos();
                            let w_n = w_h64 * noise_voiced;
                            let mut m = 0usize;
                            while m < half_u {
                                let (n0, n1) = r.next_normal_pair();
                                dst[m] += w_sine * s + w_n * f64::from(n0);
                                let ns = s * cd + c * sd;
                                let nc = c * cd - s * sd;
                                s = ns;
                                c = nc;
                                dst[m + 1] += w_sine * s + w_n * f64::from(n1);
                                let ns2 = s * cd + c * sd;
                                let nc2 = c * cd - s * sd;
                                s = ns2;
                                c = nc2;
                                m += 2;
                            }
                        } else {
                            let w_n = w_h64 * noise_unvoiced;
                            let mut m = 0usize;
                            while m < half_u {
                                let (n0, n1) = r.next_normal_pair();
                                dst[m] += w_n * f64::from(n0);
                                dst[m + 1] += w_n * f64::from(n1);
                                m += 2;
                            }
                        }
                    }
                }
            } else {
                for (k, &voiced) in voiced_flags.iter().enumerate() {
                    if !voiced {
                        continue;
                    }
                    for half in 0..2 {
                        let base = k * upsample_scale + half * half_u;
                        let (p_start, dp) = if half == 0 {
                            if k == 0 {
                                (phase[0], 0.0)
                            } else {
                                let d = (phase[k] - phase[k - 1]) * inv_u;
                                (phase[k - 1] + d * (half_u as f64 + 0.5), d)
                            }
                        } else if k + 1 == f0_len {
                            (phase[f0_len - 1], 0.0)
                        } else {
                            let d = (phase[k + 1] - phase[k]) * inv_u;
                            (phase[k] + d * 0.5, d)
                        };
                        let dst = &mut acc[base..base + half_u];
                        if dp == 0.0 {
                            let val = w_sine * p_start.sin();
                            for slot in dst.iter_mut() {
                                *slot += val;
                            }
                        } else {
                            let (mut s, mut c) = p_start.sin_cos();
                            let (sd, cd) = dp.sin_cos();
                            for slot in dst.iter_mut() {
                                *slot += w_sine * s;
                                let ns = s * cd + c * sd;
                                let nc = c * cd - s * sd;
                                s = ns;
                                c = nc;
                            }
                        }
                    }
                }
            }
        }

        return acc.into_iter().map(|v| (v.tanh()) as f32).collect();
    }

    // General fallback for non-multiple-of-4 upsample_scale or f0_len <= 1.
    let mut uv = Vec::with_capacity(n_samples);
    for &val in f0 {
        let voiced = if val > VOICED_THRESHOLD {
            1.0_f32
        } else {
            0.0_f32
        };
        for _ in 0..upsample_scale {
            uv.push(voiced);
        }
    }

    for (h, (&w_h, &r_ini)) in l_linear_w.iter().zip(rand_ini.iter()).enumerate() {
        let mult = (h + 1) as f64;
        let w_h64 = f64::from(w_h);
        let mut phase = Vec::with_capacity(f0_len);
        let mut running = 0.0_f64;
        let init_phase = f64::from(r_ini) * two_pi;
        for &f in f0 {
            running += (f64::from(f) * mult * inv_sr).rem_euclid(1.0);
            phase.push(running * two_pi * up_f + init_phase);
        }

        if let Some(r) = rng.as_mut() {
            let mut idx = 0usize;
            while idx < n_samples {
                let (n0, n1) = r.next_normal_pair();
                let p0 = linear_sample_f64(&phase, idx, scale_up, max_f0_idx);
                let u0 = f64::from(uv[idx]);
                let na0 = u0 * f64::from(NOISE_STD) + (1.0 - u0) * (f64::from(SINE_AMP) / 3.0);
                let s0 = p0.sin() * f64::from(SINE_AMP) * u0 + na0 * f64::from(n0);
                acc[idx] += w_h64 * s0;
                idx += 1;
                if idx < n_samples {
                    let p1 = linear_sample_f64(&phase, idx, scale_up, max_f0_idx);
                    let u1 = f64::from(uv[idx]);
                    let na1 = u1 * f64::from(NOISE_STD) + (1.0 - u1) * (f64::from(SINE_AMP) / 3.0);
                    let s1 = p1.sin() * f64::from(SINE_AMP) * u1 + na1 * f64::from(n1);
                    acc[idx] += w_h64 * s1;
                    idx += 1;
                }
            }
        } else {
            for (n, acc_n) in acc.iter_mut().enumerate() {
                let p = linear_sample_f64(&phase, n, scale_up, max_f0_idx);
                let s = p.sin() * f64::from(SINE_AMP) * f64::from(uv[n]);
                *acc_n += w_h64 * s;
            }
        }
    }

    acc.into_iter().map(|v| (v.tanh()) as f32).collect()
}

#[inline]
fn linear_sample_f64(input: &[f64], i: usize, scale: f64, max_idx: f64) -> f64 {
    if input.len() <= 1 {
        return input.first().copied().unwrap_or(0.0);
    }
    let coord = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, max_idx);
    let x0 = coord.floor() as usize;
    let x1 = (x0 + 1).min(input.len() - 1);
    let w = coord - (x0 as f64);
    input[x0] * (1.0 - w) + input[x1] * w
}
