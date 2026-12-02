//! Parity and numerical verification tests for `audio-dsp`:
//! - Rational polyphase resampling (`24k -> 16k`, `16k -> 24k`, general, streaming chunk continuity)
//! - FFT (radix-2, direct small DFT, Bluestein), STFT -> ISTFT round-trip, Slaney/HTK mel filterbanks
//! - Weight-norm folding exact identity
//! - Conv1D (causal, reflect, dilated, depthwise, grouped) Metal vs CPU twin parity
//! - ConvTranspose1D (Kokoro `stride=10, k=20`, VibeVoice ratios, output_padding) Metal vs CPU twin parity
//! - Unidirectional & Bidirectional LSTM (stateful step + sequence) Metal vs CPU twin parity

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use audio_dsp::AudioDsp;
use audio_dsp::conv1d::{
    Conv1dPadding, Conv1dParams, ConvTranspose1dParams, conv_transpose1d_cpu, conv1d_cpu,
    fold_weight_norm_conv1d, fold_weight_norm_conv1d_with_eps,
};
use audio_dsp::lstm::{
    LstmStateCpu, LstmWeights, LstmWeightsCpu, bilstm_forward_cpu, lstm_forward_cpu, lstm_step_cpu,
};
use audio_dsp::resample::{
    RationalResampler, resample_16k_to_24k, resample_24k_to_16k, resample_rational,
};
use audio_dsp::stft::{
    Complex32, FftPlan, MelConfig, MelFilterbank, MelNorm, MelScale, PadMode, StftConfig,
    StftOutput, StftPlan, WindowKind,
};
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, MetalBatch, ScratchPool, View, metal};

type B = MetalBackend;
type V = View<B>;

fn backend() -> Arc<B> {
    static BACKEND: OnceLock<Arc<MetalBackend>> = OnceLock::new();
    BACKEND
        .get_or_init(|| Arc::new(metal().expect("Metal device available")))
        .clone()
}

fn dsp() -> &'static AudioDsp<B> {
    static DSP: OnceLock<AudioDsp<MetalBackend>> = OnceLock::new();
    DSP.get_or_init(|| AudioDsp::new(backend(), ScratchPool::default()))
}

fn run_batch<T>(f: impl FnOnce(&mut MetalBatch) -> T) -> T {
    let b = backend();
    let mut batch = b.begin();
    let out = f(&mut batch);
    b.wait(b.commit(batch)).expect("metal batch completed");
    out
}

fn upload(elem: Elem, vals: &[f32]) -> V {
    let b = backend();
    let bytes = host::encode_f32(elem, vals);
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
        .expect("alloc");
    b.write(&buf, 0, &bytes).expect("write");
    View::new(buf, elem, vals.len() as u64)
}

fn zeros(elem: Elem, len: usize) -> V {
    let b = backend();
    let buf = b
        .alloc((len * elem.size()).max(4) as u64, BufKind::Scratch)
        .expect("alloc");
    View::new(buf, elem, len as u64)
}

fn read_f32(v: &V) -> Vec<f32> {
    let mut bytes = vec![0u8; v.bytes() as usize];
    backend().read(&v.buf, v.offset, &mut bytes).expect("read");
    host::decode_f32(v.elem, &bytes)
}

/// Deterministic PRNG (SplitMix64) so tests need zero extra dev-dependencies.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(-scale, scale)).collect()
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = f64::from(g) - f64::from(w);
        err_sq += d * d;
        ref_sq += f64::from(w) * f64::from(w);
    }
    (err_sq / ref_sq.max(1e-30)).sqrt()
}

fn snr_db(got: &[f32], want: &[f32]) -> f64 {
    let r = rel_rms(got, want);
    -20.0 * r.max(1e-15).log10()
}

// =============================================================================
// 1. Polyphase Resampler Tests
// =============================================================================

#[test]
fn resample_24k_to_16k_and_16k_to_24k_sine_snr_gt_70db() {
    let freqs = [220.0_f64, 440.0, 1_000.0, 3_200.0, 5_500.0];
    let margin = 128usize;

    for &freq in &freqs {
        // 24 kHz -> 16 kHz (up=2, down=3)
        let n_24k = 24_000usize;
        let x_24k: Vec<f32> = (0..n_24k)
            .map(|i| (2.0 * PI * freq * (i as f64) / 24_000.0).sin() as f32)
            .collect();
        let y_16k = resample_24k_to_16k(&x_24k);
        assert_eq!(y_16k.len(), 16_000);
        let ref_16k: Vec<f32> = (0..y_16k.len())
            .map(|i| (2.0 * PI * freq * (i as f64) / 16_000.0).sin() as f32)
            .collect();
        let snr_down = snr_db(
            &y_16k[margin..y_16k.len() - margin],
            &ref_16k[margin..ref_16k.len() - margin],
        );
        assert!(
            snr_down > 70.0,
            "24k->16k freq={freq} Hz SNR={snr_down:.2} dB <= 70 dB"
        );

        // 16 kHz -> 24 kHz (up=3, down=2)
        let y_24k = resample_16k_to_24k(&ref_16k);
        assert_eq!(y_24k.len(), 24_000);
        let snr_up = snr_db(
            &y_24k[margin..y_24k.len() - margin],
            &x_24k[margin..x_24k.len() - margin],
        );
        assert!(
            snr_up > 70.0,
            "16k->24k freq={freq} Hz SNR={snr_up:.2} dB <= 70 dB"
        );
    }

    // General rational ratio: 48 kHz -> 16 kHz (1/3) and 16 kHz -> 48 kHz (3/1)
    let x_48k: Vec<f32> = (0..12_000)
        .map(|i| (2.0 * PI * 1_234.0 * (i as f64) / 48_000.0).sin() as f32)
        .collect();
    let y_16k = resample_rational(&x_48k, 1, 3).expect("1/3");
    assert_eq!(y_16k.len(), 4_000);
    let ref_16k: Vec<f32> = (0..4_000)
        .map(|i| (2.0 * PI * 1_234.0 * (i as f64) / 16_000.0).sin() as f32)
        .collect();
    let snr_48_16 = snr_db(&y_16k[128..3_872], &ref_16k[128..3_872]);
    assert!(snr_48_16 > 70.0, "48k->16k SNR={snr_48_16:.2} dB");
}

#[test]
fn resample_streaming_chunk_continuity_bit_exact() {
    for (in_rate, out_rate) in [(24_000u32, 16_000u32), (16_000, 24_000), (48_000, 16_000)] {
        let total = 4_800usize;
        let x: Vec<f32> = (0..total)
            .map(|i| {
                let t = (i as f64) / f64::from(in_rate);
                (0.6 * (2.0 * PI * 440.0 * t).sin() + 0.3 * (2.0 * PI * 1_760.0 * t).cos()) as f32
            })
            .collect();

        // Single-shot streaming pass + flush.
        let mut r_full = RationalResampler::from_rates(in_rate, out_rate).expect("resampler");
        let mut full = r_full.process_chunk(&x);
        full.extend_from_slice(&r_full.flush());

        // Irregular chunk sizes (including 1-sample and prime-sized chunks) + flush.
        let chunk_sizes = [1usize, 7, 13, 64, 199, 512, 3, 257, 1000];
        let mut r_stream = RationalResampler::from_rates(in_rate, out_rate).expect("resampler");
        let mut streamed = Vec::new();
        let mut cursor = 0usize;
        let mut idx = 0usize;
        while cursor < x.len() {
            let sz = chunk_sizes[idx % chunk_sizes.len()].min(x.len() - cursor);
            r_stream.process_chunk_into(&x[cursor..cursor + sz], &mut streamed);
            cursor += sz;
            idx += 1;
        }
        streamed.extend_from_slice(&r_stream.flush());

        assert_eq!(
            full.len(),
            streamed.len(),
            "rate {in_rate}->{out_rate}: streaming len mismatch"
        );
        for (i, (&a, &b)) in full.iter().zip(streamed.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "rate {in_rate}->{out_rate}: chunk boundary diverged at sample {i}: {a} vs {b}"
            );
        }
    }
}

// =============================================================================
// 2. FFT, STFT/ISTFT Round-Trip & Mel Filterbank Tests
// =============================================================================

#[test]
fn stft_istft_roundtrip_kokoro_silero_parakeet_and_bluestein() {
    let mut rng = Rng::new(0x57F7_157F);
    let signal = rng.vec(8_000, 1.0);

    let cases: [(&str, StftConfig); 5] = [
        ("kokoro (20/5)", StftConfig::kokoro()),
        ("silero (256/128)", StftConfig::silero()),
        ("parakeet (512/400/160)", StftConfig::parakeet()),
        (
            "bluestein smart-turn (400/160)",
            StftConfig {
                n_fft: 400,
                hop_length: 160,
                win_length: 400,
                window: WindowKind::Periodic,
                center: true,
                pad_mode: PadMode::Reflect,
            },
        ),
        (
            "kokoro zero-pad symmetric",
            StftConfig {
                n_fft: 20,
                hop_length: 5,
                win_length: 20,
                window: WindowKind::Symmetric,
                center: true,
                pad_mode: PadMode::Zero,
            },
        ),
    ];

    for (name, cfg) in cases {
        let plan = StftPlan::new(cfg).expect("stft plan");
        let spec = plan.stft(&signal).expect("stft");
        assert_eq!(spec.n_freq, cfg.n_fft / 2 + 1);
        let recon = plan.istft(&spec, Some(signal.len())).expect("istft");
        let err = rel_rms(&recon, &signal);
        assert!(
            err < 1e-5,
            "{name}: STFT->ISTFT rel_rms = {err:.3e} >= 1e-5"
        );

        // Also test mag + phase reconstruction (Kokoro ISTFTNet path).
        let mag = spec.magnitude();
        let phase = spec.phase();
        let rebuilt =
            StftOutput::from_mag_phase(spec.n_freq, spec.n_frames, &mag, &phase).expect("polar");
        let recon_polar = plan.istft(&rebuilt, Some(signal.len())).expect("istft");
        let err_polar = rel_rms(&recon_polar, &signal);
        assert!(
            err_polar < 1e-5,
            "{name} (mag+phase): rel_rms = {err_polar:.3e} >= 1e-5"
        );
    }
}

#[test]
fn fft_bluestein_matches_direct_dft() {
    let mut rng = Rng::new(0xB10E_57E1);
    let n = 400usize;
    let x: Vec<Complex32> = (0..n)
        .map(|_| Complex32::new(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)))
        .collect();
    let plan = FftPlan::new(n).expect("plan");
    let got = plan.fft(&x).expect("fft");

    // Reference direct DFT in f64.
    let mut max_err = 0.0_f64;
    for (k, &g) in got.iter().enumerate() {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (t, &xt) in x.iter().enumerate() {
            let ang = -2.0 * PI * ((k * t) as f64) / (n as f64);
            let (s, c) = ang.sin_cos();
            re += f64::from(xt.re) * c - f64::from(xt.im) * s;
            im += f64::from(xt.re) * s + f64::from(xt.im) * c;
        }
        let err = ((f64::from(g.re) - re).powi(2) + (f64::from(g.im) - im).powi(2)).sqrt();
        max_err = max_err.max(err);
    }
    assert!(max_err < 1e-4, "Bluestein DFT max error = {max_err:.3e}");

    let roundtrip = plan.ifft(&got).expect("ifft");
    let rt_err = x
        .iter()
        .zip(roundtrip.iter())
        .map(|(a, b)| ((a.re - b.re).powi(2) + (a.im - b.im).powi(2)).sqrt())
        .fold(0.0_f32, f32::max);
    assert!(rt_err < 1e-5, "Bluestein IFFT roundtrip err = {rt_err:.3e}");
}

#[test]
fn mel_filterbanks_80_and_128_slaney_and_htk() {
    // 1. Smart-Turn 80-mel & Parakeet 128-mel presets
    let fb80 = MelFilterbank::new(MelConfig::smart_turn_80()).expect("80-mel");
    assert_eq!(fb80.n_mels(), 80);
    assert_eq!(fb80.n_freq(), 201);

    let fb128 = MelFilterbank::new(MelConfig::parakeet_128()).expect("128-mel");
    assert_eq!(fb128.n_mels(), 128);
    assert_eq!(fb128.n_freq(), 257);

    // Every mel filter must be non-negative and non-zero.
    for fb in [&fb80, &fb128] {
        for m in 0..fb.n_mels() {
            let row = &fb.weights()[m * fb.n_freq()..(m + 1) * fb.n_freq()];
            assert!(row.iter().all(|&w| w >= 0.0 && w.is_finite()));
            let row_sum: f32 = row.iter().sum();
            assert!(row_sum > 0.0, "empty mel band {m}");
        }
    }

    // 2. HTK unnormalized filterbank
    let fb_htk = MelFilterbank::new(MelConfig {
        sample_rate: 16_000,
        n_fft: 512,
        n_mels: 80,
        f_min: 0.0,
        f_max: 8_000.0,
        scale: MelScale::Htk,
        norm: MelNorm::None,
    })
    .expect("htk");
    assert!(
        fb_htk
            .weights()
            .iter()
            .all(|&w| (0.0..=1.0001).contains(&w))
    );

    // 3. Frequency selectivity: 1 kHz sine wave at 16 kHz must peak near the expected 128-mel band.
    let n = 16_000usize;
    let tone: Vec<f32> = (0..n)
        .map(|i| (2.0 * PI * 1_000.0 * (i as f64) / 16_000.0).sin() as f32)
        .collect();
    let stft = StftPlan::new(StftConfig::parakeet())
        .expect("parakeet stft")
        .stft(&tone)
        .expect("stft");
    let power = stft.power();
    let log_mel = fb128
        .apply_log_mel(&power, stft.n_frames, 1e-10)
        .expect("log_mel");
    assert_eq!(log_mel.len(), 128 * stft.n_frames);
    let mid_frame = stft.n_frames / 2;
    let (peak_mel, _) = (0..128)
        .map(|m| (m, log_mel[m * stft.n_frames + mid_frame]))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    // 1000 Hz in Slaney mel is 15.0 out of [0, ~45.24] => band ~42 of 128.
    assert!(
        (38..=46).contains(&peak_mel),
        "1 kHz tone peaked at unexpected mel bin {peak_mel}"
    );
}

// =============================================================================
// 3. Weight-Norm Folding Exact Identity Tests
// =============================================================================

#[test]
fn weight_norm_folding_exact_identity_conv1d_and_conv_transpose1d() {
    let mut rng = Rng::new(0xDEADBEEF);

    // Conv1D [C_out=16, C_in=8, K=7], out_dim_axis = 0
    let shape_c1 = [16, 8, 7];
    let g_c1: Vec<f32> = (0..16).map(|_| rng.uniform(0.1, 3.0)).collect();
    let v_c1 = rng.vec(16 * 8 * 7, 1.5);
    let w_c1 = fold_weight_norm_conv1d(&g_c1, &v_c1, shape_c1, 0).expect("fold axis 0");
    for c in 0..16 {
        let slice = &w_c1[c * 56..(c + 1) * 56];
        let norm: f64 = slice
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        assert!(
            (norm - f64::from(g_c1[c])).abs() < 1e-5,
            "Conv1D channel {c}: ||W||_2 = {norm} != g = {}",
            g_c1[c]
        );
        // Check exact proportionality to v
        let v_slice = &v_c1[c * 56..(c + 1) * 56];
        let v_norm: f64 = v_slice
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        for (&wi, &vi) in slice.iter().zip(v_slice.iter()) {
            let want = (f64::from(g_c1[c]) * f64::from(vi) / v_norm) as f32;
            assert!((wi - want).abs() < 1e-6);
        }
    }

    // ConvTranspose1D [C_in=12, C_out=6, K=20], out_dim_axis = 1
    let shape_ct = [12, 6, 20];
    let g_ct: Vec<f32> = (0..6).map(|_| rng.uniform(0.2, 2.5)).collect();
    let v_ct = rng.vec(12 * 6 * 20, 1.0);
    let w_ct = fold_weight_norm_conv1d(&g_ct, &v_ct, shape_ct, 1).expect("fold axis 1");
    for co in 0..6 {
        let mut norm_sq = 0.0_f64;
        for ci in 0..12 {
            for k in 0..20 {
                let val = f64::from(w_ct[(ci * 6 + co) * 20 + k]);
                norm_sq += val * val;
            }
        }
        assert!((norm_sq.sqrt() - f64::from(g_ct[co])).abs() < 1e-5);
    }

    // Zero vector clamped by eps produces finite zeros (no NaN/Inf).
    let w_zero = fold_weight_norm_conv1d_with_eps(&[1.0, 2.0], &[0.0; 12], [2, 2, 3], 0, 1e-12)
        .expect("zero norm");
    assert!(w_zero.iter().all(|&x| x == 0.0));
}

// =============================================================================
// 4. Conv1D Metal vs CPU Twin Parity Tests
// =============================================================================

#[test]
fn conv1d_metal_vs_cpu_causal_reflect_dilated_depthwise() {
    let mut rng = Rng::new(0xC04F_1D00);

    struct Case {
        name: &'static str,
        t_in: usize,
        params: Conv1dParams,
        with_bias: bool,
    }

    let cases = [
        Case {
            name: "causal left-only pad",
            t_in: 64,
            params: Conv1dParams {
                c_in: 16,
                c_out: 24,
                kernel_size: 7,
                stride: 1,
                dilation: 2,
                groups: 1,
                padding: Conv1dPadding::causal(7, 2),
            },
            with_bias: true,
        },
        Case {
            name: "reflect pad",
            t_in: 53,
            params: Conv1dParams {
                c_in: 12,
                c_out: 18,
                kernel_size: 7,
                stride: 1,
                dilation: 1,
                groups: 1,
                padding: Conv1dPadding::Reflect(3),
            },
            with_bias: true,
        },
        Case {
            name: "dilated kokoro resblock (k=11, d=5)",
            t_in: 80,
            params: Conv1dParams {
                c_in: 32,
                c_out: 32,
                kernel_size: 11,
                stride: 1,
                dilation: 5,
                groups: 1,
                padding: Conv1dPadding::same_zero(25),
            },
            with_bias: true,
        },
        Case {
            name: "depthwise strided (groups=c_in)",
            t_in: 97,
            params: Conv1dParams {
                c_in: 32,
                c_out: 32,
                kernel_size: 9,
                stride: 2,
                dilation: 1,
                groups: 32,
                padding: Conv1dPadding::same_zero(4),
            },
            with_bias: false,
        },
        Case {
            name: "grouped (groups=4)",
            t_in: 41,
            params: Conv1dParams {
                c_in: 16,
                c_out: 20,
                kernel_size: 5,
                stride: 2,
                dilation: 2,
                groups: 4,
                padding: Conv1dPadding::Zero { left: 6, right: 2 },
            },
            with_bias: true,
        },
    ];

    let d = dsp();
    for c in &cases {
        let p = &c.params;
        let t_out = p.output_len(c.t_in).expect("t_out");
        let x = rng.vec(p.c_in * c.t_in, 1.0);
        let w = rng.vec(p.c_out * (p.c_in / p.groups) * p.kernel_size, 0.5);
        let bias = c.with_bias.then(|| rng.vec(p.c_out, 0.3));

        let cpu = conv1d_cpu(&x, c.t_in, &w, bias.as_deref(), p).expect("cpu conv1d");
        assert_eq!(cpu.len(), p.c_out * t_out);

        let x_v = upload(Elem::F32, &x);
        let w_v = upload(Elem::F32, &w);
        let b_v = bias.as_deref().map(|b| upload(Elem::F32, b));
        let out_v = zeros(Elem::F32, p.c_out * t_out);

        run_batch(|batch| {
            d.conv1d(batch, &x_v, c.t_in, &w_v, b_v.as_ref(), p, &out_v)
                .expect("metal conv1d");
        });
        let gpu = read_f32(&out_v);
        let diff = max_abs_diff(&gpu, &cpu);
        assert!(
            diff < 1e-4,
            "Conv1D `{}` Metal vs CPU max_abs = {diff:.3e} >= 1e-4",
            c.name
        );
    }

    // Explicit causality invariant check: changing future samples t > t0 must not affect out[:, t0].
    let causal_p = Conv1dParams {
        c_in: 4,
        c_out: 6,
        kernel_size: 5,
        stride: 1,
        dilation: 3,
        groups: 1,
        padding: Conv1dPadding::causal(5, 3),
    };
    let t_in = 32usize;
    let x1 = rng.vec(4 * t_in, 1.0);
    let mut x2 = x1.clone();
    for ch in 0..4 {
        for t in 16..t_in {
            x2[ch * t_in + t] += 5.0;
        }
    }
    let w = rng.vec(6 * 4 * 5, 0.5);
    let y1 = conv1d_cpu(&x1, t_in, &w, None, &causal_p).expect("y1");
    let y2 = conv1d_cpu(&x2, t_in, &w, None, &causal_p).expect("y2");
    for ch in 0..6 {
        for t in 0..16 {
            assert_eq!(
                y1[ch * t_in + t],
                y2[ch * t_in + t],
                "causal leak at ch={ch}, t={t}"
            );
        }
    }
}

// =============================================================================
// 5. ConvTranspose1D Metal vs CPU Twin Parity Tests
// =============================================================================

/// Reference scatter implementation of ConvTranspose1D to cross-verify our gather formula.
fn conv_transpose1d_scatter_ref(
    x: &[f32],
    t_in: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    p: &ConvTranspose1dParams,
) -> Vec<f32> {
    let t_out = p.output_len(t_in).unwrap();
    let c_in_g = p.c_in / p.groups;
    let c_out_g = p.c_out / p.groups;
    let mut out = vec![0.0_f64; p.c_out * t_out];
    if let Some(b) = bias {
        for co in 0..p.c_out {
            for to in 0..t_out {
                out[co * t_out + to] = f64::from(b[co]);
            }
        }
    }
    for g in 0..p.groups {
        for ci in 0..c_in_g {
            let ci_abs = g * c_in_g + ci;
            for ti in 0..t_in {
                let xv = f64::from(x[ci_abs * t_in + ti]);
                for co_l in 0..c_out_g {
                    let co_abs = g * c_out_g + co_l;
                    for k in 0..p.kernel_size {
                        let pos = (ti * p.stride + k * p.dilation) as isize - (p.padding as isize);
                        if pos >= 0 && (pos as usize) < t_out {
                            let wv = f64::from(w[(ci_abs * c_out_g + co_l) * p.kernel_size + k]);
                            out[co_abs * t_out + pos as usize] += xv * wv;
                        }
                    }
                }
            }
        }
    }
    out.into_iter().map(|v| v as f32).collect()
}

#[test]
fn conv_transpose1d_metal_vs_cpu_kokoro_and_vibevoice() {
    let mut rng = Rng::new(0x74A5_905E);

    struct Case {
        name: &'static str,
        t_in: usize,
        params: ConvTranspose1dParams,
        with_bias: bool,
    }

    let cases = [
        Case {
            name: "kokoro upsample 10x (stride=10, k=20, pad=5)",
            t_in: 32,
            params: ConvTranspose1dParams {
                c_in: 24,
                c_out: 12,
                kernel_size: 20,
                stride: 10,
                padding: 5,
                output_padding: 0,
                dilation: 1,
                groups: 1,
            },
            with_bias: true,
        },
        Case {
            name: "kokoro upsample 6x (stride=6, k=12, pad=3)",
            t_in: 40,
            params: ConvTranspose1dParams {
                c_in: 16,
                c_out: 8,
                kernel_size: 12,
                stride: 6,
                padding: 3,
                output_padding: 0,
                dilation: 1,
                groups: 1,
            },
            with_bias: true,
        },
        Case {
            name: "vibevoice upsample 8x (stride=8, k=16, pad=4)",
            t_in: 25,
            params: ConvTranspose1dParams {
                c_in: 16,
                c_out: 16,
                kernel_size: 16,
                stride: 8,
                padding: 4,
                output_padding: 0,
                dilation: 1,
                groups: 1,
            },
            with_bias: false,
        },
        Case {
            name: "grouped with output_padding and dilation",
            t_in: 19,
            params: ConvTranspose1dParams {
                c_in: 12,
                c_out: 18,
                kernel_size: 5,
                stride: 4,
                padding: 2,
                output_padding: 2,
                dilation: 2,
                groups: 3,
            },
            with_bias: true,
        },
    ];

    let d = dsp();
    for c in &cases {
        let p = &c.params;
        let t_out = p.output_len(c.t_in).expect("t_out");
        let x = rng.vec(p.c_in * c.t_in, 1.0);
        let w = rng.vec(p.c_in * (p.c_out / p.groups) * p.kernel_size, 0.5);
        let bias = c.with_bias.then(|| rng.vec(p.c_out, 0.25));

        let scatter_ref = conv_transpose1d_scatter_ref(&x, c.t_in, &w, bias.as_deref(), p);
        let cpu = conv_transpose1d_cpu(&x, c.t_in, &w, bias.as_deref(), p).expect("cpu");
        assert!(
            max_abs_diff(&cpu, &scatter_ref) < 1e-5,
            "ConvTranspose1D `{}` gather vs scatter mismatch",
            c.name
        );

        let x_v = upload(Elem::F32, &x);
        let w_v = upload(Elem::F32, &w);
        let b_v = bias.as_deref().map(|b| upload(Elem::F32, b));
        let out_v = zeros(Elem::F32, p.c_out * t_out);

        run_batch(|batch| {
            d.conv_transpose1d(batch, &x_v, c.t_in, &w_v, b_v.as_ref(), p, &out_v)
                .expect("metal conv_transpose1d");
        });
        let gpu = read_f32(&out_v);
        let diff = max_abs_diff(&gpu, &cpu);
        assert!(
            diff < 1e-4,
            "ConvTranspose1D `{}` Metal vs CPU max_abs = {diff:.3e} >= 1e-4",
            c.name
        );
    }
}

// =============================================================================
// 6. Unidirectional & Bidirectional LSTM Metal vs CPU Twin Parity Tests
// =============================================================================

#[test]
fn lstm_uni_step_and_sequence_metal_vs_cpu() {
    let mut rng = Rng::new(0x157A_0001);
    let d = dsp();

    // Test both non-multiple-of-32 dims (I=37, H=65) and Kokoro/Silero-style dims (I=128, H=128).
    for &(seq_len, inp, hid, with_init, with_bias, reverse) in &[
        (16usize, 37usize, 65usize, false, true, false),
        (12, 64, 96, true, true, false),
        (10, 48, 64, true, false, true),
        (1, 32, 48, true, true, false),
    ] {
        let x = rng.vec(seq_len * inp, 0.8);
        let w_ih = rng.vec(4 * hid * inp, 0.25);
        let w_hh = rng.vec(4 * hid * hid, 0.25);
        let b_ih = with_bias.then(|| rng.vec(4 * hid, 0.2));
        let b_hh = with_bias.then(|| rng.vec(4 * hid, 0.2));

        let w_cpu = LstmWeightsCpu {
            input_size: inp,
            hidden_size: hid,
            w_ih: &w_ih,
            w_hh: &w_hh,
            b_ih: b_ih.as_deref(),
            b_hh: b_hh.as_deref(),
        };
        let init_h = if with_init {
            rng.vec(hid, 0.5)
        } else {
            vec![0.0; hid]
        };
        let init_c = if with_init {
            rng.vec(hid, 0.5)
        } else {
            vec![0.0; hid]
        };
        let mut cpu_state = LstmStateCpu {
            h: init_h.clone(),
            c: init_c.clone(),
        };
        let y_cpu = lstm_forward_cpu(&w_cpu, &x, seq_len, &mut cpu_state, reverse).expect("cpu");

        let x_v = upload(Elem::F32, &x);
        let wih_v = upload(Elem::F32, &w_ih);
        let whh_v = upload(Elem::F32, &w_hh);
        let bih_v = b_ih.as_deref().map(|b| upload(Elem::F32, b));
        let bhh_v = b_hh.as_deref().map(|b| upload(Elem::F32, b));
        let w_gpu = LstmWeights {
            input_size: inp,
            hidden_size: hid,
            w_ih: &wih_v,
            w_hh: &whh_v,
            b_ih: bih_v.as_ref(),
            b_hh: bhh_v.as_ref(),
        };
        let hi_v = with_init.then(|| upload(Elem::F32, &init_h));
        let ci_v = with_init.then(|| upload(Elem::F32, &init_c));
        let y_v = zeros(Elem::F32, seq_len * hid);
        let ho_v = zeros(Elem::F32, hid);
        let co_v = zeros(Elem::F32, hid);

        run_batch(|batch| {
            d.lstm_forward(
                batch,
                &w_gpu,
                &x_v,
                seq_len,
                hi_v.as_ref(),
                ci_v.as_ref(),
                &y_v,
                &ho_v,
                &co_v,
                reverse,
            )
            .expect("metal lstm_forward");
        });

        let y_gpu = read_f32(&y_v);
        let ho_gpu = read_f32(&ho_v);
        let co_gpu = read_f32(&co_v);

        assert!(
            max_abs_diff(&y_gpu, &y_cpu) < 1e-4,
            "LSTM seq T={seq_len} I={inp} H={hid} rev={reverse}: y diff={:.3e}",
            max_abs_diff(&y_gpu, &y_cpu)
        );
        assert!(
            max_abs_diff(&ho_gpu, &cpu_state.h) < 1e-4,
            "LSTM final h diff={:.3e}",
            max_abs_diff(&ho_gpu, &cpu_state.h)
        );
        assert!(
            max_abs_diff(&co_gpu, &cpu_state.c) < 1e-4,
            "LSTM final c diff={:.3e}",
            max_abs_diff(&co_gpu, &cpu_state.c)
        );

        // Verify Metal stateful single-step chained matches full-sequence output (forward case).
        if !reverse && seq_len > 1 {
            let mut cur_h = upload(Elem::F32, &init_h);
            let mut cur_c = upload(Elem::F32, &init_c);
            let mut step_ys = Vec::with_capacity(seq_len * hid);
            for t in 0..seq_len {
                let xt_v = upload(Elem::F32, &x[t * inp..(t + 1) * inp]);
                let next_h = zeros(Elem::F32, hid);
                let next_c = zeros(Elem::F32, hid);
                run_batch(|batch| {
                    d.lstm_step(
                        batch,
                        &w_gpu,
                        &xt_v,
                        Some(&cur_h),
                        Some(&cur_c),
                        &next_h,
                        &next_c,
                    )
                    .expect("metal lstm_step");
                });
                step_ys.extend_from_slice(&read_f32(&next_h));
                cur_h = next_h;
                cur_c = next_c;
            }
            assert!(
                max_abs_diff(&step_ys, &y_cpu) < 1e-4,
                "LSTM chained step vs cpu diff={:.3e}",
                max_abs_diff(&step_ys, &y_cpu)
            );
            assert!(max_abs_diff(&read_f32(&cur_c), &cpu_state.c) < 1e-4);
        }
    }
}

#[test]
fn bilstm_metal_vs_cpu_parity() {
    let mut rng = Rng::new(0xB115_7A00);
    let d = dsp();

    let seq_len = 24usize;
    let inp = 80usize;
    let hid = 128usize;

    let x = rng.vec(seq_len * inp, 0.7);
    let fw_ih = rng.vec(4 * hid * inp, 0.2);
    let fw_hh = rng.vec(4 * hid * hid, 0.2);
    let fb_ih = rng.vec(4 * hid, 0.15);
    let fb_hh = rng.vec(4 * hid, 0.15);

    let bw_ih = rng.vec(4 * hid * inp, 0.2);
    let bw_hh = rng.vec(4 * hid * hid, 0.2);
    let bb_ih = rng.vec(4 * hid, 0.15);
    let bb_hh = rng.vec(4 * hid, 0.15);

    let fwd_cpu = LstmWeightsCpu {
        input_size: inp,
        hidden_size: hid,
        w_ih: &fw_ih,
        w_hh: &fw_hh,
        b_ih: Some(&fb_ih),
        b_hh: Some(&fb_hh),
    };
    let bwd_cpu = LstmWeightsCpu {
        input_size: inp,
        hidden_size: hid,
        w_ih: &bw_ih,
        w_hh: &bw_hh,
        b_ih: Some(&bb_ih),
        b_hh: Some(&bb_hh),
    };
    let mut fwd_st = LstmStateCpu::zeros(hid);
    let mut bwd_st = LstmStateCpu::zeros(hid);
    let y_cpu =
        bilstm_forward_cpu(&fwd_cpu, &bwd_cpu, &x, seq_len, &mut fwd_st, &mut bwd_st).expect("cpu");
    assert_eq!(y_cpu.len(), seq_len * 2 * hid);

    let x_v = upload(Elem::F32, &x);
    let fw_ih_v = upload(Elem::F32, &fw_ih);
    let fw_hh_v = upload(Elem::F32, &fw_hh);
    let fb_ih_v = upload(Elem::F32, &fb_ih);
    let fb_hh_v = upload(Elem::F32, &fb_hh);
    let bw_ih_v = upload(Elem::F32, &bw_ih);
    let bw_hh_v = upload(Elem::F32, &bw_hh);
    let bb_ih_v = upload(Elem::F32, &bb_ih);
    let bb_hh_v = upload(Elem::F32, &bb_hh);

    let fwd_gpu = LstmWeights {
        input_size: inp,
        hidden_size: hid,
        w_ih: &fw_ih_v,
        w_hh: &fw_hh_v,
        b_ih: Some(&fb_ih_v),
        b_hh: Some(&fb_hh_v),
    };
    let bwd_gpu = LstmWeights {
        input_size: inp,
        hidden_size: hid,
        w_ih: &bw_ih_v,
        w_hh: &bw_hh_v,
        b_ih: Some(&bb_ih_v),
        b_hh: Some(&bb_hh_v),
    };

    let y_v = zeros(Elem::F32, seq_len * 2 * hid);
    let f_ho = zeros(Elem::F32, hid);
    let f_co = zeros(Elem::F32, hid);
    let b_ho = zeros(Elem::F32, hid);
    let b_co = zeros(Elem::F32, hid);

    run_batch(|batch| {
        d.bilstm_forward(
            batch, &fwd_gpu, &bwd_gpu, &x_v, seq_len, None, None, None, None, &y_v, &f_ho, &f_co,
            &b_ho, &b_co,
        )
        .expect("metal bilstm");
    });

    let y_gpu = read_f32(&y_v);
    assert!(
        max_abs_diff(&y_gpu, &y_cpu) < 1e-4,
        "BiLSTM y max_abs = {:.3e} >= 1e-4",
        max_abs_diff(&y_gpu, &y_cpu)
    );
    assert!(max_abs_diff(&read_f32(&f_ho), &fwd_st.h) < 1e-4);
    assert!(max_abs_diff(&read_f32(&f_co), &fwd_st.c) < 1e-4);
    assert!(max_abs_diff(&read_f32(&b_ho), &bwd_st.h) < 1e-4);
    assert!(max_abs_diff(&read_f32(&b_co), &bwd_st.c) < 1e-4);
}

#[test]
fn lstm_extreme_gate_values_stay_finite() {
    let d = dsp();
    let inp = 4usize;
    let hid = 4usize;
    let x = vec![100.0_f32, -100.0, 50.0, -50.0];
    let w_ih = vec![1.0_f32; 4 * hid * inp];
    let w_hh = vec![0.5_f32; 4 * hid * hid];
    let b_ih = vec![
        50.0, -50.0, 80.0, -80.0, // i
        -60.0, 60.0, -90.0, 90.0, // f
        120.0, -120.0, 40.0, -40.0, // g
        70.0, -70.0, 30.0, -30.0, // o
    ];

    let w_cpu = LstmWeightsCpu {
        input_size: inp,
        hidden_size: hid,
        w_ih: &w_ih,
        w_hh: &w_hh,
        b_ih: Some(&b_ih),
        b_hh: None,
    };
    let mut st = LstmStateCpu::zeros(hid);
    lstm_step_cpu(&w_cpu, &x, &mut st).expect("cpu");
    assert!(st.h.iter().all(|v| v.is_finite()));
    assert!(st.c.iter().all(|v| v.is_finite()));

    let x_v = upload(Elem::F32, &x);
    let wih_v = upload(Elem::F32, &w_ih);
    let whh_v = upload(Elem::F32, &w_hh);
    let bih_v = upload(Elem::F32, &b_ih);
    let ho_v = zeros(Elem::F32, hid);
    let co_v = zeros(Elem::F32, hid);
    let w_gpu = LstmWeights {
        input_size: inp,
        hidden_size: hid,
        w_ih: &wih_v,
        w_hh: &whh_v,
        b_ih: Some(&bih_v),
        b_hh: None,
    };
    run_batch(|batch| {
        d.lstm_step(batch, &w_gpu, &x_v, None, None, &ho_v, &co_v)
            .expect("metal step");
    });
    let ho = read_f32(&ho_v);
    let co = read_f32(&co_v);
    assert!(ho.iter().all(|v| v.is_finite()));
    assert!(co.iter().all(|v| v.is_finite()));
    assert!(max_abs_diff(&ho, &st.h) < 1e-4);
    assert!(max_abs_diff(&co, &st.c) < 1e-4);
}

#[test]
fn bf16_and_f16_metal_parity_conv1d_conv_transpose1d_and_lstm() {
    let mut rng = Rng::new(0xBF16_F160);
    let d = dsp();

    for elem in [Elem::BF16, Elem::F16] {
        // Round inputs/weights through target float elem so CPU sees exact same values as GPU.
        let round_vec = |v: &[f32]| host::decode_f32(elem, &host::encode_f32(elem, v));

        // 1. Conv1D
        let p1 = Conv1dParams {
            c_in: 12,
            c_out: 16,
            kernel_size: 5,
            stride: 1,
            dilation: 2,
            groups: 1,
            padding: Conv1dPadding::Reflect(4),
        };
        let t_in = 32usize;
        let t_out = p1.output_len(t_in).unwrap();
        let x1 = round_vec(&rng.vec(12 * t_in, 0.5));
        let w1 = round_vec(&rng.vec(16 * 12 * 5, 0.25));
        let b1 = round_vec(&rng.vec(16, 0.1));
        let cpu1 = conv1d_cpu(&x1, t_in, &w1, Some(&b1), &p1).unwrap();
        let x1_v = upload(elem, &x1);
        let w1_v = upload(elem, &w1);
        let b1_v = upload(elem, &b1);
        let o1_v = zeros(Elem::F32, 16 * t_out);
        run_batch(|batch| {
            d.conv1d(batch, &x1_v, t_in, &w1_v, Some(&b1_v), &p1, &o1_v)
                .unwrap();
        });
        let diff1 = max_abs_diff(&read_f32(&o1_v), &cpu1);
        assert!(diff1 < 1e-4, "{elem:?} conv1d diff={diff1:.3e}");

        // 2. ConvTranspose1D
        let pt = ConvTranspose1dParams {
            c_in: 8,
            c_out: 6,
            kernel_size: 12,
            stride: 6,
            padding: 3,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        };
        let tt_out = pt.output_len(10).unwrap();
        let xt = round_vec(&rng.vec(8 * 10, 0.5));
        let wt = round_vec(&rng.vec(8 * 6 * 12, 0.25));
        let bt = round_vec(&rng.vec(6, 0.1));
        let cput = conv_transpose1d_cpu(&xt, 10, &wt, Some(&bt), &pt).unwrap();
        let xt_v = upload(elem, &xt);
        let wt_v = upload(elem, &wt);
        let bt_v = upload(elem, &bt);
        let ot_v = zeros(Elem::F32, 6 * tt_out);
        run_batch(|batch| {
            d.conv_transpose1d(batch, &xt_v, 10, &wt_v, Some(&bt_v), &pt, &ot_v)
                .unwrap();
        });
        let difft = max_abs_diff(&read_f32(&ot_v), &cput);
        assert!(difft < 1e-4, "{elem:?} conv_transpose1d diff={difft:.3e}");

        // 3. LSTM (weights in BF16/F16, recurrent state & output in F32 for exact parity)
        let (seq, inp, hid) = (8usize, 24usize, 32usize);
        let xl = round_vec(&rng.vec(seq * inp, 0.5));
        let wih = round_vec(&rng.vec(4 * hid * inp, 0.2));
        let whh = round_vec(&rng.vec(4 * hid * hid, 0.2));
        let bih = round_vec(&rng.vec(4 * hid, 0.1));
        let w_cpu = LstmWeightsCpu {
            input_size: inp,
            hidden_size: hid,
            w_ih: &wih,
            w_hh: &whh,
            b_ih: Some(&bih),
            b_hh: None,
        };
        let mut st_cpu = LstmStateCpu::zeros(hid);
        let y_cpu = lstm_forward_cpu(&w_cpu, &xl, seq, &mut st_cpu, false).unwrap();

        let xl_v = upload(elem, &xl);
        let wih_v = upload(elem, &wih);
        let whh_v = upload(elem, &whh);
        let bih_v = upload(elem, &bih);
        let y_v = zeros(Elem::F32, seq * hid);
        let ho_v = zeros(Elem::F32, hid);
        let co_v = zeros(Elem::F32, hid);
        let w_gpu = LstmWeights {
            input_size: inp,
            hidden_size: hid,
            w_ih: &wih_v,
            w_hh: &whh_v,
            b_ih: Some(&bih_v),
            b_hh: None,
        };
        run_batch(|batch| {
            d.lstm_forward(
                batch, &w_gpu, &xl_v, seq, None, None, &y_v, &ho_v, &co_v, false,
            )
            .unwrap();
        });
        let diffl = max_abs_diff(&read_f32(&y_v), &y_cpu);
        assert!(diffl < 1e-4, "{elem:?} lstm diff={diffl:.3e}");
    }
}
