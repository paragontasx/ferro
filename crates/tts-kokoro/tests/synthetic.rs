//! Unconditional synthetic unit and GPU parity tests for `tts-kokoro` (zero real weights).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use audio_dsp::conv1d::{
    Conv1dPadding, Conv1dParams, ConvTranspose1dParams, conv_transpose1d_cpu, conv1d_cpu,
    fold_weight_norm_conv1d_with_eps,
};
use audio_dsp::stft::{StftConfig, StftPlan};
use gpu_rt::{Backend, Elem};
use tempfile::TempDir;
use tts_kokoro::admit::{
    CONFIG_FILENAME, MODEL_FILENAME, VOICE_TENSOR_KEY, VOICES_DIRNAME, admit_kokoro_dir,
    expected_tensor_shapes,
};
use tts_kokoro::bill::{KokoroBill, KokoroPrecision, PAGE_BYTES};
use tts_kokoro::config::{IstftNetConfig, KokoroConfig, PlbertConfig, SAMPLE_RATE};
use tts_kokoro::engine::KokoroEngine;
use tts_kokoro::istftnet::{
    SourceMode, generate_harmonic_source, linear_interp_1d, unwrap_phase_time,
};
use tts_kokoro::kernels::{
    AdainResBlk1dGpu, Conv1dGpu, ConvTranspose1dGpu, KokoroGpu, LEAKY_SLOPE_RESBLK, LinearGpu,
    NORM_EPS, WEIGHT_NORM_EPS, adain_resblk1d_cpu, adain1d_cpu, adalayernorm_cpu, layer_norm_cpu,
    leaky_relu_scalar, snake_cpu, transpose_2d_cpu,
};
use tts_kokoro::predictor::compute_durations_and_alignment;
use tts_kokoro::voices::{VoicePack, blend_voice_packs, parse_voice_spec};

/// Deterministic pseudo-random float generator in `[-scale, scale]`.
fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

/// Writes a minimal valid safetensors file from `(name, shape, f32_data)` entries.
fn write_safetensors_f32(path: &Path, tensors: &[(&str, Vec<u64>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, vals) in tensors {
        let begin = data.len() as u64;
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len() as u64;
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".into(), serde_json::Value::String("F32".into()));
        entry.insert(
            "shape".into(),
            serde_json::Value::Array(shape.iter().map(|&d| serde_json::json!(d)).collect()),
        );
        entry.insert("data_offsets".into(), serde_json::json!([begin, end]));
        header.insert((*name).to_string(), serde_json::Value::Object(entry));
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    fs::write(path, out).unwrap();
}

#[test]
fn config_parse_and_phoneme_tokenization() {
    let json = r#"{
        "istftnet": {
            "upsample_kernel_sizes": [20, 12],
            "upsample_rates": [10, 6],
            "gen_istft_hop_size": 5,
            "gen_istft_n_fft": 20,
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            "resblock_kernel_sizes": [3, 7, 11],
            "upsample_initial_channel": 512
        },
        "dim_in": 64,
        "dropout": 0.2,
        "hidden_dim": 512,
        "max_conv_dim": 512,
        "max_dur": 50,
        "multispeaker": true,
        "n_layer": 3,
        "n_mels": 80,
        "n_token": 178,
        "style_dim": 128,
        "text_encoder_kernel_size": 5,
        "plbert": {
            "hidden_size": 768,
            "num_attention_heads": 12,
            "intermediate_size": 2048,
            "max_position_embeddings": 512,
            "num_hidden_layers": 12,
            "dropout": 0.1
        },
        "vocab": {
            "h": 50,
            "ə": 83,
            "l": 54,
            "ˈ": 156,
            "O": 31,
            ".": 4
        }
    }"#;

    let cfg = KokoroConfig::from_json_str(json).expect("valid config");
    assert_eq!(cfg.n_token, 178);
    assert_eq!(cfg.hidden_dim, 512);
    assert_eq!(cfg.style_dim, 128);
    assert_eq!(cfg.plbert.embedding_size, 128);
    assert_eq!(cfg.plbert.layer_norm_eps, 1e-12);
    assert_eq!(cfg.istftnet.total_upsample_factor(), 300);

    // Unknown char '!' is dropped; BOS=0 and EOS=0 wrap the sequence.
    let ids = cfg.tokenize_phonemes("həlˈO!.").expect("tokenize");
    assert_eq!(ids, vec![0, 50, 83, 54, 156, 31, 4, 0]);
    assert_eq!(expected_tensor_shapes(&cfg).len(), 548);
}

#[test]
fn voice_spec_parsing_blending_and_indexing() {
    let single = parse_voice_spec("af_heart").unwrap();
    assert_eq!(single, vec![("af_heart".to_string(), 1.0)]);

    let blend = parse_voice_spec("af_heart:0.7, af_bella:0.3").unwrap();
    assert_eq!(blend.len(), 2);
    assert_eq!(blend[0].0, "af_heart");
    assert!((blend[0].1 - 0.7).abs() < 1e-6);
    assert_eq!(blend[1].0, "af_bella");
    assert!((blend[1].1 - 0.3).abs() < 1e-6);

    // Unnormalized weights are normalized to sum to 1.0.
    let unnorm = parse_voice_spec("af_heart:7,af_bella:3").unwrap();
    assert!((unnorm[0].1 - 0.7).abs() < 1e-6);
    assert!((unnorm[1].1 - 0.3).abs() < 1e-6);

    assert!(parse_voice_spec("").is_err());
    assert!(parse_voice_spec("af_heart:0").is_err());
    assert!(parse_voice_spec("../escape").is_err());

    let p_a = VoicePack::new(510, 128, vec![1.0; 510 * 256]).unwrap();
    let mut b_data = vec![0.0; 510 * 256];
    for r in 0..510 {
        for c in 0..128 {
            b_data[r * 256 + c] = 2.0 + r as f32;
            b_data[r * 256 + 128 + c] = 10.0 + r as f32;
        }
    }
    let p_b = VoicePack::new(510, 128, b_data).unwrap();
    let mixed = blend_voice_packs(&[(&p_a, 0.7), (&p_b, 0.3)]).unwrap();

    // phoneme_len = 22 -> index 21.
    let (s_ref, s_dur) = mixed.split_for_phoneme_len(22);
    assert_eq!(s_ref.len(), 128);
    assert_eq!(s_dur.len(), 128);
    assert!((s_ref[0] - (0.7 * 1.0 + 0.3 * 23.0)).abs() < 1e-5);
    assert!((s_dur[0] - (0.7 * 1.0 + 0.3 * 31.0)).abs() < 1e-5);

    // Clamp at ends: 0 -> idx 0, 999 -> idx 509.
    assert_eq!(mixed.row_for_phoneme_len(0), mixed.row_for_phoneme_len(1));
    assert_eq!(
        mixed.row_for_phoneme_len(999),
        mixed.row_for_phoneme_len(510)
    );
}

#[test]
fn weight_norm_folding_and_memory_bill() {
    let g = vec![2.0_f32, 0.5];
    let v = vec![3.0_f32, 4.0, 0.0, 0.0, 0.0, 0.0]; // row0 norm=5, row1 norm=0 -> eps clamp
    let folded = fold_weight_norm_conv1d_with_eps(&g, &v, [2, 1, 3], 0, WEIGHT_NORM_EPS).unwrap();
    assert!((folded[0] - 2.0 * 3.0 / 5.0).abs() < 1e-6);
    assert!((folded[1] - 2.0 * 4.0 / 5.0).abs() < 1e-6);
    assert_eq!(folded[3], 0.0);

    // Memory bill arithmetic for canonical Kokoro-82M element counts.
    let cfg = KokoroConfig {
        istftnet: IstftNetConfig {
            upsample_kernel_sizes: vec![20, 12],
            upsample_rates: vec![10, 6],
            gen_istft_hop_size: 5,
            gen_istft_n_fft: 20,
            resblock_dilation_sizes: vec![vec![1, 3, 5]; 3],
            resblock_kernel_sizes: vec![3, 7, 11],
            upsample_initial_channel: 512,
        },
        dim_in: 64,
        dropout: 0.2,
        hidden_dim: 512,
        max_conv_dim: 512,
        max_dur: 50,
        multispeaker: true,
        n_layer: 3,
        n_mels: 80,
        n_token: 178,
        style_dim: 128,
        text_encoder_kernel_size: 5,
        plbert: PlbertConfig {
            hidden_size: 768,
            num_attention_heads: 12,
            intermediate_size: 2048,
            max_position_embeddings: 512,
            num_hidden_layers: 12,
            dropout: 0.1,
            embedding_size: 128,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
        },
        vocab: BTreeMap::new(),
    };

    let voice_bytes = 54 * 510 * 256 * 4;
    let bill_bf16 = KokoroBill::estimate(
        &cfg,
        74_500_000,
        6_800_000,
        voice_bytes,
        KokoroPrecision::Bf16,
    );
    let bill_f32 = KokoroBill::estimate(
        &cfg,
        74_500_000,
        6_800_000,
        voice_bytes,
        KokoroPrecision::F32,
    );
    assert_eq!(bill_bf16.total_bytes % PAGE_BYTES, 0);
    assert_eq!(bill_f32.total_bytes % PAGE_BYTES, 0);
    assert!(bill_bf16.total_bytes < bill_f32.total_bytes);
    assert!(
        bill_bf16.total_gib() > 0.30 && bill_bf16.total_gib() < 0.45,
        "BF16 bill = {:.3} GiB",
        bill_bf16.total_gib()
    );
    assert!(
        bill_f32.total_gib() > 0.45 && bill_f32.total_gib() < 0.60,
        "F32 bill = {:.3} GiB",
        bill_f32.total_gib()
    );
}

#[test]
fn duration_bankers_rounding_and_istft_dsp_helpers() {
    // 50 zeros -> sum(sigmoid(0)) = 25.0; at speed=1.0 -> 25; test ties-to-even (2.5 -> 2, 3.5 -> 4).
    // 5 ones (sigmoid ~ 1) -> construct exact sum by using logits where sigmoid = 0.5 -> 5*0.5 = 2.5.
    let logits_a = vec![0.0_f32; 5]; // sum = 2.5 -> ties to even = 2
    let logits_b = vec![0.0_f32; 7]; // sum = 3.5 -> ties to even = 4
    let (_, dur_a, idx_a) = compute_durations_and_alignment(&logits_a, 1, 5, 1.0).unwrap();
    let (_, dur_b, idx_b) = compute_durations_and_alignment(&logits_b, 1, 7, 1.0).unwrap();
    assert_eq!(dur_a, vec![2]);
    assert_eq!(idx_a, vec![0, 0]);
    assert_eq!(dur_b, vec![4]);
    assert_eq!(idx_b, vec![0, 0, 0, 0]);

    // linear_interp_1d identity & 2x upsample
    let lin = linear_interp_1d(&[0.0, 2.0, 4.0], 6);
    assert_eq!(lin.len(), 6);
    assert!((lin[0] - 0.0).abs() < 1e-6);
    assert!((lin[5] - 4.0).abs() < 1e-6);

    // unwrap_phase_time recovers continuous ramp across +/-pi jumps
    let raw_phase = vec![0.0, 2.5, -1.2831853, 1.2168147];
    let unwrapped = unwrap_phase_time(&raw_phase, 1, 4);
    assert!((unwrapped[2] - 5.0).abs() < 1e-4);
    assert!((unwrapped[3] - 7.5).abs() < 1e-4);

    // generate_harmonic_source deterministic vs stochastic
    let f0 = vec![0.0, 220.0, 220.0, 0.0];
    let w = [0.2; 9];
    let zn1 =
        generate_harmonic_source(&f0, &w, 0.0, 300, SAMPLE_RATE as f32, SourceMode::ZeroNoise);
    let zn2 =
        generate_harmonic_source(&f0, &w, 0.0, 300, SAMPLE_RATE as f32, SourceMode::ZeroNoise);
    assert_eq!(zn1.len(), 1200);
    assert_eq!(zn1, zn2);
    // Unvoiced frames in ZeroNoise mode are exact tanh(0) = 0.
    assert!(zn1[..300].iter().all(|&v| v == 0.0));
    let st1 = generate_harmonic_source(
        &f0,
        &w,
        0.0,
        300,
        SAMPLE_RATE as f32,
        SourceMode::Stochastic { seed: 42 },
    );
    let st2 = generate_harmonic_source(
        &f0,
        &w,
        0.0,
        300,
        SAMPLE_RATE as f32,
        SourceMode::Stochastic { seed: 42 },
    );
    assert_eq!(st1, st2);
    assert!(st1[..300].iter().any(|&v| v.abs() > 1e-4));

    // Kokoro STFT/ISTFT round-trip (n_fft=20, hop=5)
    let plan = StftPlan::new(StftConfig::kokoro()).unwrap();
    let sig: Vec<f32> = (0..600).map(|i| (i as f32 * 0.07).sin() * 0.5).collect();
    let spec = plan.stft(&sig).unwrap();
    let rec = plan.istft(&spec, Some(sig.len())).unwrap();
    assert!(max_abs_diff(&sig, &rec) < 1e-5);
}

#[test]
fn harmonic_source_matches_pre_downsample_rand_ini_and_noise_stats() {
    fn pearson(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let n = a.len() as f64;
        let ma = a.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let mb = b.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let mut num = 0.0_f64;
        let mut da = 0.0_f64;
        let mut db = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let vx = f64::from(x) - ma;
            let vy = f64::from(y) - mb;
            num += vx * vy;
            da += vx * vx;
            db += vy * vy;
        }
        num / (da * db).sqrt()
    }

    // Representative Kokoro `m_source.l_linear` profile (harmonics 8 & 9 dominate).
    let w = [
        -0.0815_f32,
        -0.1852,
        -0.1826,
        -0.1784,
        -0.0987,
        0.0826,
        0.0874,
        -0.3907,
        -0.5477,
    ];
    let b = -0.0295_f32;
    let w_norm: f64 = w
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let f0 = vec![0.0_f32, 175.0, 180.0, 185.0, 170.0, 0.0, 160.0, 155.0];

    // 1. At Kokoro's upsample_scale = 300, pre-downsample `rand_ini` at sample 0 is dropped by
    //    linear downsampling (coord = 149.5), so all 64 seeds stay phase-locked with ZeroNoise.
    let zn = generate_harmonic_source(&f0, &w, b, 300, SAMPLE_RATE as f32, SourceMode::ZeroNoise);
    let voiced_range = 300..1500;
    let unvoiced_range = 1500..1800;

    let mut min_corr = 1.0_f64;
    let mut voiced_res_sq = 0.0_f64;
    let mut voiced_res_n = 0usize;
    let mut unvoiced_sq = 0.0_f64;
    let mut unvoiced_n = 0usize;
    let mut prev: Option<Vec<f32>> = None;

    for seed in 0..64u64 {
        let st = generate_harmonic_source(
            &f0,
            &w,
            b,
            300,
            SAMPLE_RATE as f32,
            SourceMode::Stochastic { seed },
        );
        if let Some(p) = prev.as_ref() {
            assert_ne!(&st, p, "distinct seeds must produce distinct noise draws");
        }
        let corr = pearson(&st[voiced_range.clone()], &zn[voiced_range.clone()]);
        min_corr = min_corr.min(corr);
        for (&s, &z) in st[voiced_range.clone()]
            .iter()
            .zip(zn[voiced_range.clone()].iter())
        {
            let d = f64::from(s) - f64::from(z);
            voiced_res_sq += d * d;
            voiced_res_n += 1;
        }
        for (&s, &z) in st[unvoiced_range.clone()]
            .iter()
            .zip(zn[unvoiced_range.clone()].iter())
        {
            let d = f64::from(s) - f64::from(z);
            unvoiced_sq += d * d;
            unvoiced_n += 1;
        }
        prev = Some(st);
    }

    assert!(
        min_corr > 0.99,
        "upsample_scale=300 must keep harmonics phase-locked across all seeds (min_corr={min_corr:.5})"
    );
    let voiced_res_rms = (voiced_res_sq / voiced_res_n as f64).sqrt();
    let expected_voiced_rms = 0.003 * w_norm;
    assert!(
        (voiced_res_rms - expected_voiced_rms).abs() / expected_voiced_rms < 0.15,
        "voiced residual RMS {voiced_res_rms:.6} != expected ~{expected_voiced_rms:.6}"
    );
    let unvoiced_rms = (unvoiced_sq / unvoiced_n as f64).sqrt();
    let expected_unvoiced_rms = (0.1 / 3.0) * w_norm;
    assert!(
        (unvoiced_rms - expected_unvoiced_rms).abs() / expected_unvoiced_rms < 0.15,
        "unvoiced noise RMS {unvoiced_rms:.6} != expected ~{expected_unvoiced_rms:.6}"
    );

    // 2. General fallback (non-multiple-of-4 upsample_scale >= 3) also stays phase-locked,
    //    whereas upsample_scale <= 2 retains pre-downsample `rand_ini` phase randomization.
    let f0_long = vec![175.0_f32; 60];
    for up in [3usize, 4, 302] {
        let z = generate_harmonic_source(
            &f0_long,
            &w,
            b,
            up,
            SAMPLE_RATE as f32,
            SourceMode::ZeroNoise,
        );
        for seed in 0..8u64 {
            let s = generate_harmonic_source(
                &f0_long,
                &w,
                b,
                up,
                SAMPLE_RATE as f32,
                SourceMode::Stochastic { seed },
            );
            let corr = pearson(&s, &z);
            assert!(
                corr > 0.98,
                "upsample_scale={up} seed={seed} lost phase lock (corr={corr:.5})"
            );
        }
    }
    for up in [1usize, 2] {
        let z = generate_harmonic_source(
            &f0_long,
            &w,
            b,
            up,
            SAMPLE_RATE as f32,
            SourceMode::ZeroNoise,
        );
        let min_c = (0..16u64)
            .map(|seed| {
                let s = generate_harmonic_source(
                    &f0_long,
                    &w,
                    b,
                    up,
                    SAMPLE_RATE as f32,
                    SourceMode::Stochastic { seed },
                );
                pearson(&s, &z)
            })
            .fold(1.0_f64, f64::min);
        assert!(
            min_c < 0.85,
            "upsample_scale={up} should still apply pre-downsample rand_ini (min_corr={min_c:.5})"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_kernels_match_cpu_twins() {
    let dev = Arc::new(gpu_rt::metal().expect("metal backend"));
    let gpu = KokoroGpu::new(Arc::clone(&dev)).expect("gpu ctx");

    // 1. conv1d_tiled vs conv1d_cpu across non-multiple-of-32 shapes, dilations, and strides.
    for &(c_in, c_out, t_in, k, stride, dil, pad, w_elem, tol) in &[
        (37, 41, 73, 3, 1, 1, 1, Elem::F32, 2e-4),
        (64, 64, 129, 7, 1, 3, 9, Elem::F32, 3e-4),
        (22, 64, 121, 12, 6, 1, 3, Elem::F32, 3e-4),
        (48, 32, 65, 11, 1, 5, 25, Elem::BF16, 2e-2),
    ] {
        let params = Conv1dParams {
            c_in,
            c_out,
            kernel_size: k,
            stride,
            dilation: dil,
            groups: 1,
            padding: Conv1dPadding::same_zero(pad),
        };
        let t_out = params.output_len(t_in).unwrap();
        let x = det_vec(c_in * t_in, 101, 0.5);
        let w = det_vec(c_out * c_in * k, 202, 0.2);
        let b = det_vec(c_out, 303, 0.1);
        let cpu_out = conv1d_cpu(&x, t_in, &w, Some(&b), &params).unwrap();

        let conv = Conv1dGpu::from_oik(
            &gpu,
            params,
            &w,
            Some(gpu.upload_weights(Elem::F32, &b).unwrap()),
            w_elem,
        )
        .unwrap();
        let x_v = gpu.upload_scratch_f32(&x).unwrap();
        let out_v = gpu.upload_scratch_f32(&vec![0.0; c_out * t_out]).unwrap();
        let mut batch = dev.begin();
        gpu.conv1d(&mut batch, &conv, &x_v, t_in, &out_v).unwrap();
        let t = dev.commit(batch);
        dev.wait(t).unwrap();
        let gpu_out = gpu.read_f32(&out_v).unwrap();
        let diff = max_abs_diff(&cpu_out, &gpu_out);
        assert!(
            diff < tol,
            "conv1d_tiled mismatch (c_in={c_in}, c_out={c_out}, k={k}, s={stride}, d={dil}, {w_elem:?}): {diff}"
        );

        // Also test fused residual add on the same Conv1d
        let res = det_vec(c_out * t_out, 350 + (c_in as u64), 0.5);
        let cpu_res_out: Vec<f32> = cpu_out.iter().zip(res.iter()).map(|(a, b)| a + b).collect();
        let res_v = gpu.upload_scratch_f32(&res).unwrap();
        let out_res_v = gpu.upload_scratch_f32(&vec![0.0; c_out * t_out]).unwrap();
        let mut batch = dev.begin();
        gpu.conv1d_with_residual(&mut batch, &conv, &x_v, t_in, Some(&res_v), &out_res_v)
            .unwrap();
        let t = dev.commit(batch);
        dev.wait(t).unwrap();
        let diff_res = max_abs_diff(&cpu_res_out, &gpu.read_f32(&out_res_v).unwrap());
        assert!(
            diff_res < tol,
            "conv1d_tiled+residual mismatch (c_in={c_in}, c_out={c_out}, {w_elem:?}): {diff_res}"
        );
    }

    // 1b. Polyphase ConvTranspose1d parity (F32 & BF16, Kokoro ups0/ups1 shapes + odd K/S)
    for (c_in, c_out, t_in, k, stride, pad, w_elem, tol) in [
        (
            64usize,
            32usize,
            19usize,
            20usize,
            10usize,
            5usize,
            Elem::F32,
            1e-4_f32,
        ),
        (64, 32, 19, 20, 10, 5, Elem::BF16, 2e-2),
        (48, 36, 70, 12, 6, 3, Elem::F32, 1e-4),
        (36, 20, 17, 5, 2, 1, Elem::F32, 1e-4),
    ] {
        let params = ConvTranspose1dParams {
            c_in,
            c_out,
            kernel_size: k,
            stride,
            padding: pad,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        };
        let t_out = params.output_len(t_in).unwrap();
        let x = det_vec(c_in * t_in, 1201 + k as u64, 0.5);
        let w = det_vec(c_in * c_out * k, 1302 + stride as u64, 0.2);
        let b = det_vec(c_out, 1403 + pad as u64, 0.1);
        let cpu_out = conv_transpose1d_cpu(&x, t_in, &w, Some(&b), &params).unwrap();
        let conv = ConvTranspose1dGpu::from_iok(
            &gpu,
            params,
            &w,
            Some(gpu.upload_weights(Elem::F32, &b).unwrap()),
            w_elem,
        )
        .unwrap();
        assert!(conv.polyphase_taps > 0);
        let x_v = gpu.upload_scratch_f32(&x).unwrap();
        let out_v = gpu.upload_scratch_f32(&vec![0.0; c_out * t_out]).unwrap();
        let mut batch = dev.begin();
        gpu.conv_transpose1d(&mut batch, &conv, &x_v, t_in, &out_v)
            .unwrap();
        let t = dev.commit(batch);
        dev.wait(t).unwrap();
        let gpu_out = gpu.read_f32(&out_v).unwrap();
        let diff = max_abs_diff(&cpu_out, &gpu_out);
        assert!(
            diff < tol,
            "conv_transpose1d_poly mismatch (c_in={c_in}, c_out={c_out}, k={k}, s={stride}, p={pad}, {w_elem:?}): {diff}"
        );
    }

    // 2. AdaIN1d + Snake & LeakyReLU
    let (c, t_len) = (32, 95);
    let x = det_vec(c * t_len, 404, 1.2);
    let gb = det_vec(2 * c, 505, 0.4);
    let alpha: Vec<f32> = (0..c).map(|i| 0.5 + 0.05 * i as f32).collect();
    let cpu_adain = adain1d_cpu(&x, c, t_len, &gb, NORM_EPS);
    let cpu_snake = snake_cpu(&cpu_adain, c, t_len, &alpha);
    let cpu_leaky: Vec<f32> = cpu_adain
        .iter()
        .map(|&v| leaky_relu_scalar(v, LEAKY_SLOPE_RESBLK))
        .collect();

    let x_v = gpu.upload_scratch_f32(&x).unwrap();
    let gb_v = gpu.upload_scratch_f32(&gb).unwrap();
    let alpha_v = gpu.upload_scratch_f32(&alpha).unwrap();
    let out_snake = gpu.upload_scratch_f32(&vec![0.0; c * t_len]).unwrap();
    let out_leaky = gpu.upload_scratch_f32(&vec![0.0; c * t_len]).unwrap();
    let mut batch = dev.begin();
    gpu.adain_act(
        &mut batch,
        &x_v,
        &gb_v,
        Some(&alpha_v),
        c,
        t_len,
        NORM_EPS,
        0.0,
        2,
        &out_snake,
    )
    .unwrap();
    gpu.adain_act(
        &mut batch,
        &x_v,
        &gb_v,
        None,
        c,
        t_len,
        NORM_EPS,
        LEAKY_SLOPE_RESBLK,
        1,
        &out_leaky,
    )
    .unwrap();
    let tk = dev.commit(batch);
    dev.wait(tk).unwrap();
    assert!(max_abs_diff(&cpu_snake, &gpu.read_f32(&out_snake).unwrap()) < 1e-5);
    assert!(max_abs_diff(&cpu_leaky, &gpu.read_f32(&out_leaky).unwrap()) < 1e-5);

    // 2b. Padded adain_act + zero-TG NAX Conv1d (with fused residual) parity when NAX is present
    if gpu.has_nax {
        let (c_n, t_n, k_n, dil_n) = (32usize, 137usize, 7usize, 3usize);
        let pad_n = (k_n * dil_n - dil_n) / 2;
        let x_pad_left = pad_n.next_multiple_of(16).max(16);
        let x_stride = (x_pad_left + t_n + pad_n + 64).next_multiple_of(16);
        let xn = det_vec(c_n * t_n, 2001, 1.0);
        let gbn = det_vec(2 * c_n, 2002, 0.3);
        let alphan: Vec<f32> = (0..c_n).map(|i| 0.6 + 0.04 * i as f32).collect();
        let wn = det_vec(c_n * c_n * k_n, 2003, 0.15);
        let bn = det_vec(c_n, 2004, 0.05);
        let resn = det_vec(c_n * t_n, 2005, 0.4);
        let cpu_act = snake_cpu(
            &adain1d_cpu(&xn, c_n, t_n, &gbn, NORM_EPS),
            c_n,
            t_n,
            &alphan,
        );
        let params_n = Conv1dParams {
            c_in: c_n,
            c_out: c_n,
            kernel_size: k_n,
            stride: 1,
            dilation: dil_n,
            groups: 1,
            padding: Conv1dPadding::same_zero(pad_n),
        };
        let mut cpu_nax = conv1d_cpu(&cpu_act, t_n, &wn, Some(&bn), &params_n).unwrap();
        for (o, r) in cpu_nax.iter_mut().zip(resn.iter()) {
            *o += *r;
        }
        let conv_n = Conv1dGpu::from_oik(
            &gpu,
            params_n,
            &wn,
            Some(gpu.upload_weights(Elem::F32, &bn).unwrap()),
            Elem::BF16,
        )
        .unwrap();
        let xn_v = gpu.upload_scratch_f32(&xn).unwrap();
        let gbn_v = gpu.upload_scratch_f32(&gbn).unwrap();
        let alphan_v = gpu.upload_scratch_f32(&alphan).unwrap();
        let resn_v = gpu.upload_scratch_f32(&resn).unwrap();
        let out_n = gpu.upload_scratch_f32(&vec![0.0; c_n * t_n]).unwrap();
        let mut batch = dev.begin();
        let padded_f16 = gpu
            .scratch(&mut batch, Elem::F16, (c_n * x_stride) as u64)
            .unwrap();
        gpu.adain_act_padded(
            &mut batch,
            &xn_v,
            &gbn_v,
            Some(&alphan_v),
            c_n,
            t_n,
            NORM_EPS,
            0.0,
            2,
            x_pad_left,
            x_stride,
            &padded_f16,
        )
        .unwrap();
        gpu.conv1d_nax_padded(
            &mut batch,
            &conv_n,
            &padded_f16,
            x_stride,
            x_pad_left,
            t_n,
            Some(&resn_v),
            &out_n,
        )
        .unwrap();
        let tk = dev.commit(batch);
        dev.wait(tk).unwrap();
        let diff_n = max_abs_diff(&cpu_nax, &gpu.read_f32(&out_n).unwrap());
        assert!(diff_n < 3e-2, "conv1d_nax_padded mismatch: {diff_n}");
    }

    // 3. AdaLayerNorm + style concat
    let (l_seq, ch, s_dim) = (17, 32, 8);
    let x_lc = det_vec(l_seq * ch, 606, 1.0);
    let gb_lc = det_vec(2 * ch, 707, 0.3);
    let s_vec = det_vec(s_dim, 808, 0.5);
    let cpu_aln = adalayernorm_cpu(&x_lc, l_seq, ch, &gb_lc, NORM_EPS);
    let mut cpu_cat = Vec::with_capacity(l_seq * (ch + s_dim));
    for r in 0..l_seq {
        cpu_cat.extend_from_slice(&cpu_aln[r * ch..(r + 1) * ch]);
        cpu_cat.extend_from_slice(&s_vec);
    }
    let x_lc_v = gpu.upload_scratch_f32(&x_lc).unwrap();
    let gb_lc_v = gpu.upload_scratch_f32(&gb_lc).unwrap();
    let s_v = gpu.upload_scratch_f32(&s_vec).unwrap();
    let out_aln = gpu
        .upload_scratch_f32(&vec![0.0; l_seq * (ch + s_dim)])
        .unwrap();
    let mut batch = dev.begin();
    gpu.adalayernorm(
        &mut batch,
        &x_lc_v,
        &gb_lc_v,
        Some(&s_v),
        l_seq,
        ch,
        s_dim,
        NORM_EPS,
        &out_aln,
    )
    .unwrap();
    let tk = dev.commit(batch);
    dev.wait(tk).unwrap();
    assert!(max_abs_diff(&cpu_cat, &gpu.read_f32(&out_aln).unwrap()) < 1e-5);

    // 4. layer_norm_ct_leaky
    let (c_ln, t_ln) = (24, 15);
    let x_ct = det_vec(c_ln * t_ln, 909, 0.9);
    let gam = det_vec(c_ln, 910, 0.4);
    let bet = det_vec(c_ln, 911, 0.2);
    let x_tc = transpose_2d_cpu(&x_ct, c_ln, t_ln);
    let ln_tc: Vec<f32> = layer_norm_cpu(&x_tc, t_ln, c_ln, &gam, &bet, NORM_EPS)
        .into_iter()
        .map(|v| leaky_relu_scalar(v, LEAKY_SLOPE_RESBLK))
        .collect();
    let cpu_ln_ct = transpose_2d_cpu(&ln_tc, t_ln, c_ln);
    let out_ln_ct = gpu.upload_scratch_f32(&vec![0.0; c_ln * t_ln]).unwrap();
    let mut batch = dev.begin();
    gpu.layer_norm_ct_leaky(
        &mut batch,
        &gpu.upload_scratch_f32(&x_ct).unwrap(),
        &gpu.upload_scratch_f32(&gam).unwrap(),
        &gpu.upload_scratch_f32(&bet).unwrap(),
        c_ln,
        t_ln,
        NORM_EPS,
        LEAKY_SLOPE_RESBLK,
        &out_ln_ct,
    )
    .unwrap();
    let tk = dev.commit(batch);
    dev.wait(tk).unwrap();
    assert!(max_abs_diff(&cpu_ln_ct, &gpu.read_f32(&out_ln_ct).unwrap()) < 1e-5);

    // 5. AdainResBlk1d with upsample=true and dim_in != dim_out
    let (din, dout, t_rb, sd) = (32, 16, 13, 8);
    let xr = det_vec(din * t_rb, 1001, 0.5);
    let sr = det_vec(sd, 1002, 0.3);
    let n1w = det_vec(2 * din * sd, 1003, 0.2);
    let n1b = det_vec(2 * din, 1004, 0.1);
    let n2w = det_vec(2 * dout * sd, 1005, 0.2);
    let n2b = det_vec(2 * dout, 1006, 0.1);
    let c1w = det_vec(dout * din * 3, 1007, 0.15);
    let c1b = det_vec(dout, 1008, 0.05);
    let c2w = det_vec(dout * dout * 3, 1009, 0.15);
    let c2b = det_vec(dout, 1010, 0.05);
    let c1x1 = det_vec(dout * din, 1011, 0.2);
    let pw = det_vec(din * 3, 1012, 0.3);
    let pb = det_vec(din, 1013, 0.05);

    let (cpu_rb, cpu_t) = adain_resblk1d_cpu(
        &xr,
        din,
        dout,
        t_rb,
        &sr,
        &n1w,
        &n1b,
        &n2w,
        &n2b,
        &c1w,
        &c1b,
        &c2w,
        &c2b,
        Some(&c1x1),
        Some((&pw, &pb)),
    )
    .unwrap();

    let mk_lin = |w: &[f32], b: &[f32], out_f: usize, in_f: usize| LinearGpu {
        in_features: in_f,
        out_features: out_f,
        weight: ops::PlainWeight {
            w: gpu.upload_weights(Elem::F32, w).unwrap(),
            groups: 1,
            out_features: out_f as u32,
            in_features: in_f as u32,
        },
        bias: Some(gpu.upload_weights(Elem::F32, b).unwrap()),
    };
    let blk = AdainResBlk1dGpu {
        dim_in: din,
        dim_out: dout,
        norm1_fc: mk_lin(&n1w, &n1b, 2 * din, sd),
        norm2_fc: mk_lin(&n2w, &n2b, 2 * dout, sd),
        conv1: Conv1dGpu::from_oik(
            &gpu,
            Conv1dParams {
                c_in: din,
                c_out: dout,
                kernel_size: 3,
                stride: 1,
                dilation: 1,
                groups: 1,
                padding: Conv1dPadding::same_zero(1),
            },
            &c1w,
            Some(gpu.upload_weights(Elem::F32, &c1b).unwrap()),
            Elem::F32,
        )
        .unwrap(),
        conv2: Conv1dGpu::from_oik(
            &gpu,
            Conv1dParams {
                c_in: dout,
                c_out: dout,
                kernel_size: 3,
                stride: 1,
                dilation: 1,
                groups: 1,
                padding: Conv1dPadding::same_zero(1),
            },
            &c2w,
            Some(gpu.upload_weights(Elem::F32, &c2b).unwrap()),
            Elem::F32,
        )
        .unwrap(),
        conv1x1: Some(
            Conv1dGpu::from_oik(
                &gpu,
                Conv1dParams {
                    c_in: din,
                    c_out: dout,
                    kernel_size: 1,
                    stride: 1,
                    dilation: 1,
                    groups: 1,
                    padding: Conv1dPadding::same_zero(0),
                },
                &c1x1,
                None,
                Elem::F32,
            )
            .unwrap(),
        ),
        pool: Some(
            ConvTranspose1dGpu::from_iok(
                &gpu,
                ConvTranspose1dParams {
                    c_in: din,
                    c_out: din,
                    kernel_size: 3,
                    stride: 2,
                    padding: 0,
                    output_padding: 0,
                    dilation: 1,
                    groups: din,
                },
                &pw,
                Some(gpu.upload_weights(Elem::F32, &pb).unwrap()),
                Elem::F32,
            )
            .unwrap(),
        ),
    };
    let mut batch = dev.begin();
    let (gpu_rb_v, gpu_t) = gpu
        .adain_resblk1d(
            &mut batch,
            &blk,
            &gpu.upload_scratch_f32(&xr).unwrap(),
            t_rb,
            &gpu.upload_scratch_f32(&sr).unwrap(),
        )
        .unwrap();
    let gpu_rb_keep = gpu.upload_scratch_f32(&vec![0.0; dout * gpu_t]).unwrap();
    gpu.ops.copy(&mut batch, &gpu_rb_v, &gpu_rb_keep).unwrap();
    let tk = dev.commit(batch);
    dev.wait(tk).unwrap();
    assert_eq!(cpu_t, gpu_t);
    assert!(max_abs_diff(&cpu_rb, &gpu.read_f32(&gpu_rb_keep).unwrap()) < 1e-4);
}

#[cfg(target_os = "macos")]
#[test]
fn tiny_synthetic_kokoro_end_to_end_smoke() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join(VOICES_DIRNAME)).unwrap();

    // Miniature valid KokoroConfig (tiny dims so creation + load + forward runs in < 0.5s).
    let mut vocab = BTreeMap::new();
    vocab.insert("a".into(), 1);
    vocab.insert("b".into(), 2);
    vocab.insert(" ".into(), 3);

    let cfg = KokoroConfig {
        istftnet: IstftNetConfig {
            upsample_kernel_sizes: vec![8, 4],
            upsample_rates: vec![4, 2],
            gen_istft_hop_size: 5,
            gen_istft_n_fft: 20,
            resblock_dilation_sizes: vec![vec![1, 3, 5]; 3],
            resblock_kernel_sizes: vec![3, 7, 11],
            upsample_initial_channel: 32,
        },
        dim_in: 8,
        dropout: 0.0,
        hidden_dim: 16,
        max_conv_dim: 16,
        max_dur: 6,
        multispeaker: true,
        n_layer: 2,
        n_mels: 8,
        n_token: 8,
        style_dim: 8,
        text_encoder_kernel_size: 3,
        plbert: PlbertConfig {
            hidden_size: 16,
            num_attention_heads: 2,
            intermediate_size: 32,
            max_position_embeddings: 32,
            num_hidden_layers: 2,
            dropout: 0.0,
            embedding_size: 8,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
        },
        vocab,
    };

    fs::write(
        root.join(CONFIG_FILENAME),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    // Build all expected tensors with small deterministic weights (alphas positive >= 0.5).
    let shapes = expected_tensor_shapes(&cfg);
    let mut owned_tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::with_capacity(shapes.len());
    for (idx, (name, shape)) in shapes.iter().enumerate() {
        let elems: usize = shape.iter().map(|&d| d as usize).product();
        let vals = if name.contains(".alpha") {
            vec![1.0_f32; elems]
        } else if name.ends_with(".weight_g") {
            vec![0.5_f32; elems]
        } else if name.contains("LayerNorm.weight")
            || name.contains("layer_norm.weight")
            || name.ends_with(".gamma")
        {
            vec![1.0_f32; elems]
        } else {
            det_vec(elems, 5000 + idx as u64, 0.05)
        };
        owned_tensors.push((name.clone(), shape.clone(), vals));
    }
    let refs: Vec<(&str, Vec<u64>, Vec<f32>)> = owned_tensors
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
        .collect();
    write_safetensors_f32(&root.join(MODEL_FILENAME), &refs);

    // Build 2 synthetic voice packs ([16, 1, 16] F32 since style_dim = 8 -> 2*8 = 16).
    let v_a = det_vec(16 * 16, 8001, 0.3);
    let v_b = det_vec(16 * 16, 8002, 0.3);
    write_safetensors_f32(
        &root.join(VOICES_DIRNAME).join("v_a.safetensors"),
        &[(VOICE_TENSOR_KEY, vec![16, 1, 16], v_a)],
    );
    write_safetensors_f32(
        &root.join(VOICES_DIRNAME).join("v_b.safetensors"),
        &[(VOICE_TENSOR_KEY, vec![16, 1, 16], v_b)],
    );

    let admit = admit_kokoro_dir(root).expect("synthetic admission");
    assert_eq!(admit.tensor_count, shapes.len());
    assert_eq!(admit.voice_names, vec!["v_a", "v_b"]);
    assert_eq!(admit.voice_pack_rows, 16);

    let dev = Arc::new(gpu_rt::metal().expect("metal backend"));
    let eng_f32 =
        KokoroEngine::load(root, KokoroPrecision::F32, Arc::clone(&dev)).expect("load F32");
    let eng_bf16 = KokoroEngine::load(root, KokoroPrecision::Bf16, dev).expect("load Bf16");

    let out_f32 = eng_f32
        .synthesize_phonemes("ab a", "v_a:0.7,v_b:0.3", 1.0, SourceMode::ZeroNoise)
        .expect("synth F32");
    let out_bf16 = eng_bf16
        .synthesize_phonemes("ab a", "v_a:0.7,v_b:0.3", 1.0, SourceMode::ZeroNoise)
        .expect("synth Bf16");
    let out_stoch = eng_f32
        .synthesize_phonemes("ab a", "v_a", 1.0, SourceMode::Stochastic { seed: 42 })
        .expect("synth stochastic");

    assert_eq!(out_f32.sample_rate, SAMPLE_RATE);
    assert_eq!(out_f32.input_ids, vec![0, 1, 2, 3, 1, 0]);
    assert_eq!(out_f32.pred_dur.len(), 6);
    let expected_samples: usize =
        out_f32.pred_dur.iter().map(|&d| d as usize).sum::<usize>() * 2 * 40;
    assert_eq!(out_f32.samples.len(), expected_samples);
    assert!(out_f32.samples.iter().all(|v| v.is_finite()));
    assert!(out_bf16.samples.iter().all(|v| v.is_finite()));
    assert!(out_stoch.samples.iter().all(|v| v.is_finite()));
}
