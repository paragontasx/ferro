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
    /// Natural speech mode with random harmonic initial phases and Gaussian unvoiced/voiced noise,
    /// seeded deterministically via SplitMix64 + Box-Muller.
    Stochastic { seed: u64 },
}

struct AdaInResBlock1Gpu<B: Backend> {
    channels: usize,
    adain1: [LinearGpu<B>; 3],
    adain2: [LinearGpu<B>; 3],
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
        let mut adain1 = Vec::with_capacity(3);
        let mut adain2 = Vec::with_capacity(3);
        let mut alpha1 = Vec::with_capacity(3);
        let mut alpha2 = Vec::with_capacity(3);
        let mut convs1 = Vec::with_capacity(3);
        let mut convs2 = Vec::with_capacity(3);

        let pad2 = (kernel_size - 1) / 2;
        for (j, &dil) in dilations.iter().take(3).enumerate() {
            adain1.push(loader.load_linear(gpu, &format!("{prefix}.adain1.{j}.fc"), true)?);
            adain2.push(loader.load_linear(gpu, &format!("{prefix}.adain2.{j}.fc"), true)?);
            alpha1.push(loader.upload_f32(gpu, &format!("{prefix}.alpha1.{j}"))?);
            alpha2.push(loader.upload_f32(gpu, &format!("{prefix}.alpha2.{j}"))?);
            let pad1 = (kernel_size * dil - dil) / 2;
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

        Ok(AdaInResBlock1Gpu {
            channels,
            adain1: adain1.try_into().ok().expect("3 adain1"),
            adain2: adain2.try_into().ok().expect("3 adain2"),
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
        let gb = gpu.scratch(batch, Elem::F32, (2 * c) as u64)?;
        let xt1 = gpu.scratch(batch, Elem::F32, elems)?;
        let xt2 = gpu.scratch(batch, Elem::F32, elems)?;
        let xt3 = gpu.scratch(batch, Elem::F32, elems)?;
        let xt4 = gpu.scratch(batch, Elem::F32, elems)?;

        for j in 0..3 {
            gpu.linear(batch, &self.adain1[j], s_ref, 1, &gb)?;
            gpu.adain_act(
                batch,
                &x,
                &gb,
                Some(&self.alpha1[j]),
                c,
                t_len,
                NORM_EPS,
                0.0,
                2,
                &xt1,
            )?;
            gpu.conv1d(batch, &self.convs1[j], &xt1, t_len, &xt2)?;

            gpu.linear(batch, &self.adain2[j], s_ref, 1, &gb)?;
            gpu.adain_act(
                batch,
                &xt2,
                &gb,
                Some(&self.alpha2[j]),
                c,
                t_len,
                NORM_EPS,
                0.0,
                2,
                &xt3,
            )?;
            gpu.conv1d(batch, &self.convs2[j], &xt3, t_len, &xt4)?;

            let next_x = gpu.scratch(batch, Elem::F32, elems)?;
            gpu.ops.add(batch, &x, &xt4, &next_x)?;
            x = next_x;
        }
        Ok(x)
    }
}

/// GPU + DSP weights for ISTFTNet `Generator`.
pub struct GeneratorGpu<B: Backend> {
    upsample_factor: usize,
    n_fft: usize,
    n_freq: usize,
    num_kernels: usize,
    stft_plan: StftPlan,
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

        Ok(GeneratorGpu {
            upsample_factor,
            n_fft,
            n_freq,
            num_kernels,
            stft_plan,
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

    /// Converts `conv_post` output `[2 * n_freq, n_frames]` into `(spec_mag, spec_phase, audio)`.
    pub fn post_istft(
        &self,
        post: &[f32],
        n_frames: usize,
        target_samples: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let nf = self.n_freq;
        let half = nf * n_frames;
        if post.len() != 2 * half {
            return Err(KokoroError::Shape(format!(
                "conv_post len {} != 2 * n_freq({nf}) * n_frames({n_frames})",
                post.len()
            )));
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

    // Nearest-neighbor upsample voiced mask by upsample_scale (300×).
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

    let mut rng = match mode {
        SourceMode::ZeroNoise => None,
        SourceMode::Stochastic { seed } => Some(SplitMix64::new(seed)),
    };

    let mut rand_ini = [0.0_f32; 9];
    if let Some(r) = rng.as_mut() {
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

    for (h, (&w_h, &r_ini)) in l_linear_w.iter().zip(rand_ini.iter()).enumerate() {
        let mult = (h + 1) as f64;
        let w_h64 = f64::from(w_h);
        // Because f0_up is piecewise-constant across each `upsample_scale` block, downsampling
        // `rad = (f0_up * mult / sr) mod 1` by `1/upsample_scale` with `align_corners=false`
        // samples the exact midpoint of each block. Computing `cumsum` and linear interpolation
        // in f64 avoids f32 phase precision loss on long utterances with negative unvoiced F0.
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
