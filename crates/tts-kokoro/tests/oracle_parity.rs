//! Real-pack K0 oracle parity tests (ignored by default so `./check.sh` never loads real weights).
//!
//! Run explicitly with:
//! `CARGO_NET_OFFLINE=true cargo test --offline -p tts-kokoro --test oracle_parity -- --ignored --nocapture`

#[cfg(target_os = "macos")]
mod real_oracle {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::Arc;
    use std::time::Instant;

    use audio_dsp::stft::{PadMode, StftConfig, StftOutput, StftPlan, WindowKind};
    use gpu_rt::Backend;
    use serde::Deserialize;
    use tempfile::TempDir;
    use tts_kokoro::admit::{EXPECTED_TENSOR_COUNT, admit_kokoro_dir};
    use tts_kokoro::bill::KokoroPrecision;
    use tts_kokoro::engine::KokoroEngine;
    use tts_kokoro::istftnet::{SourceMode, unwrap_phase_time};

    const SNAPSHOT_REL: &str = ".cache/huggingface/hub/models--mlx-community--Kokoro-82M-bf16/snapshots/a71e4d38b236d968966a2002c4c895dbd12b1c3c";
    const ORACLE_REL: &str = "hive-exl3-data/captures/kokoro-v1";

    #[derive(Deserialize)]
    struct OracleMeta {
        speed: f32,
        cases: BTreeMap<String, OracleCase>,
    }

    #[derive(Deserialize)]
    struct OracleCase {
        utterance_id: String,
        voice: String,
        phonemes: String,
        input_ids: Vec<u32>,
        pred_dur: Vec<u32>,
        audio_samples: usize,
    }

    fn home_dir() -> PathBuf {
        PathBuf::from(std::env::var("HOME").expect("HOME env var"))
    }

    fn python_bin() -> PathBuf {
        let venv_py = home_dir().join(".lowatt/venvs/voice-nemotron/bin/python");
        if venv_py.is_file() {
            venv_py
        } else {
            PathBuf::from("python3")
        }
    }

    fn extract_npz_to_dir(npz_path: &Path, out_dir: &Path) {
        let script = r#"
import sys, os, numpy as np
npz_path, out_dir = sys.argv[1], sys.argv[2]
d = np.load(npz_path)
for k in d.files:
    arr = d[k]
    if arr.dtype == np.float32:
        arr.astype('<f4').tofile(os.path.join(out_dir, k + '.f32'))
    elif arr.dtype == np.int32:
        arr.astype('<i4').tofile(os.path.join(out_dir, k + '.i32'))
# Precompute exact MLX rfft source STFT for the utt0_hello har_source captures so
# Decoder+Generator neural parity can be verified without ZeroNoise atan2(0,0)/Nyquist -0.0 noise.
try:
    import mlx.core as mx
    win = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(20) / 20.0))).astype(np.float32)
    for tag in ("utt0_hello__af_heart", "utt0_hello__blend_heart07_bella03"):
        key = f"{tag}__har_source_zeronoise"
        if key not in d.files:
            continue
        har = d[key].reshape(-1)
        x_pad = np.pad(har, (10, 10), mode="reflect")
        nf = (len(x_pad) - 20) // 5 + 1
        frames = np.lib.stride_tricks.as_strided(x_pad, shape=(nf, 20), strides=(5 * 4, 4)).copy()
        spec = mx.fft.rfft(mx.array(frames * win), n=20, axis=-1)
        re = np.array(mx.real(spec))
        im = np.array(mx.imag(spec))
        mag = np.sqrt(re * re + im * im).T.astype('<f4')
        ph = np.array(mx.arctan2(mx.imag(spec), mx.real(spec))).T.astype('<f4')
        np.concatenate([mag, ph], axis=0).tofile(os.path.join(out_dir, f"{tag}__har_mx_stft.f32"))
except Exception as e:
    print("mlx har_stft helper skipped:", e)
"#;
        let status = Command::new(python_bin())
            .args(["-c", script])
            .arg(npz_path)
            .arg(out_dir)
            .status()
            .expect("spawn python to unpack oracle.npz");
        assert!(status.success(), "python unpack oracle.npz failed");
    }

    fn read_f32_bin(path: &Path) -> Vec<f32> {
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn snr_db(reference: &[f32], actual: &[f32]) -> f64 {
        assert_eq!(reference.len(), actual.len(), "tensor length mismatch");
        let sig: f64 = reference.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let err: f64 = reference
            .iter()
            .zip(actual.iter())
            .map(|(&r, &a)| {
                let d = f64::from(r) - f64::from(a);
                d * d
            })
            .sum();
        if err <= 1e-20 {
            return 140.0;
        }
        10.0 * (sig / err).log10()
    }

    fn rms(xs: &[f32]) -> f64 {
        let s: f64 = xs.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        (s / xs.len().max(1) as f64).sqrt()
    }

    fn voice_spec_for_case(voice_tag: &str) -> &'static str {
        match voice_tag {
            "af_heart" => "af_heart",
            "blend_heart07_bella03" => "af_heart:0.7,af_bella:0.3",
            other => panic!("unexpected voice tag in oracle: {other}"),
        }
    }

    #[test]
    #[ignore = "loads real Kokoro-82M weights (~0.52 GiB F32 / ~0.37 GiB BF16) and verifies K0 oracle parity"]
    fn kokoro_k0_oracle_parity_f32_and_bf16() {
        let home = home_dir();
        let snap_dir = home.join(SNAPSHOT_REL);
        let oracle_dir = home.join(ORACLE_REL);
        assert!(
            snap_dir.is_dir(),
            "Kokoro snapshot not found at {}",
            snap_dir.display()
        );
        let oracle_json_path = oracle_dir.join("oracle.json");
        let oracle_npz_path = oracle_dir.join("oracle.npz");
        assert!(oracle_json_path.is_file(), "oracle.json missing");
        assert!(oracle_npz_path.is_file(), "oracle.npz missing");

        // 1. Header-only admission & preflight memory bill
        let admit = admit_kokoro_dir(&snap_dir).expect("admit_kokoro_dir failed");
        assert_eq!(admit.tensor_count, EXPECTED_TENSOR_COUNT);
        assert_eq!(admit.voice_names.len(), 54);
        assert_eq!(admit.voice_pack_rows, 510);
        let bill_f32 = admit.bill(KokoroPrecision::F32);
        let bill_bf16 = admit.bill(KokoroPrecision::Bf16);
        assert!(
            (0.45..=0.58).contains(&bill_f32.total_gib()),
            "unexpected F32 bill: {:.3} GiB",
            bill_f32.total_gib()
        );
        assert!(
            (0.32..=0.42).contains(&bill_bf16.total_gib()),
            "unexpected BF16 bill: {:.3} GiB",
            bill_bf16.total_gib()
        );
        println!(
            "[ADMIT] tensors={}, raw={:.2} MiB, voices={} ({} rows), bill F32={:.3} GiB, bill BF16={:.3} GiB",
            admit.tensor_count,
            admit.raw_weight_bytes as f64 / (1024.0 * 1024.0),
            admit.voice_names.len(),
            admit.voice_pack_rows,
            bill_f32.total_gib(),
            bill_bf16.total_gib(),
        );

        let meta: OracleMeta =
            serde_json::from_slice(&fs::read(&oracle_json_path).unwrap()).unwrap();
        let tmp = TempDir::new().unwrap();
        extract_npz_to_dir(&oracle_npz_path, tmp.path());

        let dev = Arc::new(gpu_rt::metal().expect("metal backend"));
        let t_load_f32 = Instant::now();
        let eng_f32 =
            KokoroEngine::load_from_admission(&admit, KokoroPrecision::F32, Arc::clone(&dev))
                .expect("load F32 engine");
        let f32_load_ms = t_load_f32.elapsed().as_secs_f64() * 1000.0;
        let f32_mem_mib = dev.memory().weights_bytes as f64 / (1024.0 * 1024.0);

        let t_load_bf16 = Instant::now();
        let eng_bf16 =
            KokoroEngine::load_from_admission(&admit, KokoroPrecision::Bf16, Arc::clone(&dev))
                .expect("load BF16 engine");
        let bf16_load_ms = t_load_bf16.elapsed().as_secs_f64() * 1000.0;
        let bf16_mem_mib = dev.memory().weights_bytes as f64 / (1024.0 * 1024.0) - f32_mem_mib;
        println!(
            "[LOAD] F32: {f32_load_ms:.1} ms ({f32_mem_mib:.1} MiB) | BF16: {bf16_load_ms:.1} ms ({bf16_mem_mib:.1} MiB)"
        );

        let stft_kokoro = StftPlan::new(StftConfig::kokoro()).unwrap();
        let stft_512 = StftPlan::new(StftConfig {
            n_fft: 512,
            hop_length: 128,
            win_length: 512,
            window: WindowKind::Periodic,
            center: true,
            pad_mode: PadMode::Reflect,
        })
        .unwrap();

        for (case_key, case) in &meta.cases {
            let voice_spec = voice_spec_for_case(&case.voice);
            let ref_audio =
                read_f32_bin(&tmp.path().join(format!("{case_key}__audio_zeronoise.f32")));
            let ref_f0 = read_f32_bin(&tmp.path().join(format!("{case_key}__F0.f32")));
            let ref_n = read_f32_bin(&tmp.path().join(format!("{case_key}__N.f32")));
            let ref_mag = read_f32_bin(
                &tmp.path()
                    .join(format!("{case_key}__spec_mag_zeronoise.f32")),
            );
            let ref_ph = read_f32_bin(
                &tmp.path()
                    .join(format!("{case_key}__spec_phase_zeronoise.f32")),
            );

            let t0 = Instant::now();
            let tr_f32 = eng_f32
                .synthesize_phonemes_with_trace(
                    &case.phonemes,
                    voice_spec,
                    meta.speed,
                    SourceMode::ZeroNoise,
                )
                .expect("F32 synthesis");
            let ms_f32 = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let tr_bf16 = eng_bf16
                .synthesize_phonemes_with_trace(
                    &case.phonemes,
                    voice_spec,
                    meta.speed,
                    SourceMode::ZeroNoise,
                )
                .expect("BF16 synthesis");
            let ms_bf16 = t1.elapsed().as_secs_f64() * 1000.0;

            // 2. Exact token IDs, integer durations, and sample count (all 12 pairs)
            assert_eq!(tr_f32.audio.input_ids, case.input_ids, "{case_key} F32 ids");
            assert_eq!(
                tr_bf16.audio.input_ids, case.input_ids,
                "{case_key} BF16 ids"
            );
            assert_eq!(tr_f32.audio.pred_dur, case.pred_dur, "{case_key} F32 dur");
            assert_eq!(tr_bf16.audio.pred_dur, case.pred_dur, "{case_key} BF16 dur");
            assert_eq!(tr_f32.audio.samples.len(), case.audio_samples);
            assert_eq!(tr_bf16.audio.samples.len(), case.audio_samples);

            // 3. Neural stage parity vs oracle.npz (F0, N, ISTFT, plus bert & asr on utt0_hello)
            let f0_f32 = snr_db(&ref_f0, &tr_f32.f0);
            let n_f32 = snr_db(&ref_n, &tr_f32.n_feat);
            let f0_bf16 = snr_db(&ref_f0, &tr_bf16.f0);
            let n_bf16 = snr_db(&ref_n, &tr_bf16.n_feat);
            assert!(f0_f32 >= 55.0, "{case_key} F32 F0 SNR {f0_f32:.2} < 55 dB");
            assert!(n_f32 >= 62.0, "{case_key} F32 N SNR {n_f32:.2} < 62 dB");
            assert!(
                f0_bf16 >= 55.0,
                "{case_key} BF16 F0 SNR {f0_bf16:.2} < 55 dB"
            );
            assert!(n_bf16 >= 62.0, "{case_key} BF16 N SNR {n_bf16:.2} < 62 dB");

            let ph_cont = unwrap_phase_time(&ref_ph, 11, tr_f32.spec_frames);
            let stft_out =
                StftOutput::from_mag_phase(11, tr_f32.spec_frames, &ref_mag, &ph_cont).unwrap();
            let istft_only = stft_kokoro.istft(&stft_out, Some(ref_audio.len())).unwrap();
            let istft_snr = snr_db(&ref_audio, &istft_only);
            assert!(
                istft_snr >= 100.0,
                "{case_key} istft_only SNR {istft_snr:.2} < 100 dB"
            );

            // 5. End-to-end audio sanity + spectral envelope parity
            let ref_s512 = stft_512.stft(&ref_audio).unwrap().magnitude();
            let f32_s512 = stft_512.stft(&tr_f32.audio.samples).unwrap().magnitude();
            let bf16_s512 = stft_512.stft(&tr_bf16.audio.samples).unwrap().magnitude();
            let s512_f32 = snr_db(&ref_s512, &f32_s512);
            let s512_bf16 = snr_db(&ref_s512, &bf16_s512);
            let ref_rms = rms(&ref_audio);
            let f32_rms = rms(&tr_f32.audio.samples);
            let bf16_rms = rms(&tr_bf16.audio.samples);

            assert!(tr_f32.audio.samples.iter().all(|x| x.is_finite()));
            assert!(tr_bf16.audio.samples.iter().all(|x| x.is_finite()));
            assert!(f32_rms > 0.01 && bf16_rms > 0.01, "{case_key} silent audio");
            assert!(
                ((f32_rms - ref_rms).abs() / ref_rms) < 0.15,
                "{case_key} F32 RMS drift: got={f32_rms:.4}, ref={ref_rms:.4}"
            );
            assert!(
                ((bf16_rms - ref_rms).abs() / ref_rms) < 0.15,
                "{case_key} BF16 RMS drift: got={bf16_rms:.4}, ref={ref_rms:.4}"
            );
            assert!(
                s512_f32 >= 17.0,
                "{case_key} F32 stft512 SNR {s512_f32:.2} < 17 dB"
            );
            assert!(
                s512_bf16 >= 17.0,
                "{case_key} BF16 stft512 SNR {s512_bf16:.2} < 17 dB"
            );

            println!(
                "  {case_key:38} | dur=EXACT | F32: F0={f0_f32:5.2} N={n_f32:5.2} stft512={s512_f32:5.2} dB ({ms_f32:5.1} ms) | BF16: F0={f0_bf16:5.2} N={n_bf16:5.2} stft512={s512_bf16:5.2} dB ({ms_bf16:5.1} ms) | istft={istft_snr:6.2} dB"
            );

            // 3b & 4. Stage traces (bert, asr) + Decoder+Generator parity on utt0_hello captures
            if case.utterance_id == "utt0_hello" {
                let ref_bert = read_f32_bin(&tmp.path().join(format!("{case_key}__bert_dur.f32")));
                let ref_asr = read_f32_bin(&tmp.path().join(format!("{case_key}__asr.f32")));
                let ref_har = read_f32_bin(
                    &tmp.path()
                        .join(format!("{case_key}__har_source_zeronoise.f32")),
                );
                let bert_snr = snr_db(&ref_bert, &tr_f32.bert_dur);
                let asr_snr = snr_db(&ref_asr, &tr_f32.asr);
                assert!(
                    bert_snr >= 48.0,
                    "{case_key} F32 bert SNR {bert_snr:.2} < 48 dB"
                );
                assert!(
                    asr_snr >= 60.0,
                    "{case_key} F32 asr SNR {asr_snr:.2} < 60 dB"
                );

                let t_frames: usize = case.pred_dur.iter().map(|&d| d as usize).sum();
                let plen = case.phonemes.chars().count();

                // 4a. F32 vs BF16 on identical (ref_asr, ref_f0, ref_n, ref_har) via audio_dsp STFT
                let (m_self_f32, _p_self_f32, w_self_f32) = eng_f32
                    .run_decoder_generator_from_tensors(
                        &ref_asr, &ref_f0, &ref_n, &ref_har, t_frames, voice_spec, plen,
                    )
                    .unwrap();
                let (m_self_bf16, _p_self_bf16, w_self_bf16) = eng_bf16
                    .run_decoder_generator_from_tensors(
                        &ref_asr, &ref_f0, &ref_n, &ref_har, t_frames, voice_spec, plen,
                    )
                    .unwrap();
                let self_wav_snr = snr_db(&w_self_f32, &w_self_bf16);
                let self_mag_snr = snr_db(&m_self_f32, &m_self_bf16);
                assert!(
                    self_wav_snr >= 48.0,
                    "{case_key} dec+gen F32 vs BF16 wav SNR {self_wav_snr:.2} < 48 dB"
                );
                assert!(
                    self_mag_snr >= 60.0,
                    "{case_key} dec+gen F32 vs BF16 mag SNR {self_mag_snr:.2} < 60 dB"
                );

                // 4b. F32 & BF16 vs oracle.npz on identical (ref_asr, ref_f0, ref_n, har_mx)
                let har_mx_path = tmp.path().join(format!("{case_key}__har_mx_stft.f32"));
                assert!(
                    har_mx_path.is_file(),
                    "MLX source STFT fixture missing at {}",
                    har_mx_path.display()
                );
                let har_mx = read_f32_bin(&har_mx_path);
                let nt_mx = har_mx.len() / 22;
                let (m_ora_f32, p_ora_f32, w_ora_f32) = eng_f32
                    .run_decoder_generator_from_har_stft(
                        &ref_asr, &ref_f0, &ref_n, &har_mx, nt_mx, t_frames, voice_spec, plen,
                    )
                    .unwrap();
                let (m_ora_bf16, p_ora_bf16, w_ora_bf16) = eng_bf16
                    .run_decoder_generator_from_har_stft(
                        &ref_asr, &ref_f0, &ref_n, &har_mx, nt_mx, t_frames, voice_spec, plen,
                    )
                    .unwrap();
                let f32_ora_wav = snr_db(&ref_audio, &w_ora_f32);
                let f32_ora_mag = snr_db(&ref_mag, &m_ora_f32);
                let f32_ora_ph = snr_db(&ref_ph, &p_ora_f32);
                let bf16_ora_wav = snr_db(&ref_audio, &w_ora_bf16);
                let bf16_ora_mag = snr_db(&ref_mag, &m_ora_bf16);
                let bf16_ora_ph = snr_db(&ref_ph, &p_ora_bf16);

                assert!(
                    f32_ora_wav >= 48.0,
                    "{case_key} dec+gen F32 vs oracle wav SNR {f32_ora_wav:.2} < 48 dB"
                );
                assert!(
                    f32_ora_mag >= 52.0,
                    "{case_key} dec+gen F32 vs oracle mag SNR {f32_ora_mag:.2} < 52 dB"
                );
                assert!(
                    bf16_ora_wav >= 44.0,
                    "{case_key} dec+gen BF16 vs oracle wav SNR {bf16_ora_wav:.2} < 44 dB"
                );
                assert!(
                    bf16_ora_mag >= 52.0,
                    "{case_key} dec+gen BF16 vs oracle mag SNR {bf16_ora_mag:.2} < 52 dB"
                );

                println!(
                    "    [stage+decgen] bert={bert_snr:.2} dB, asr={asr_snr:.2} dB | self(F32vsBF16): wav={self_wav_snr:.2} mag={self_mag_snr:.2} dB | ora_F32: wav={f32_ora_wav:.2} mag={f32_ora_mag:.2} ph={f32_ora_ph:.2} dB | ora_BF16: wav={bf16_ora_wav:.2} mag={bf16_ora_mag:.2} ph={bf16_ora_ph:.2} dB"
                );
            }
        }

        // Warm post-compile timings on utt0_hello__af_heart (2.175s audio)
        let c0 = &meta.cases["utt0_hello__af_heart"];
        let tw_f32 = Instant::now();
        let _ = eng_f32
            .synthesize_phonemes(&c0.phonemes, "af_heart", meta.speed, SourceMode::ZeroNoise)
            .unwrap();
        let warm_f32_ms = tw_f32.elapsed().as_secs_f64() * 1000.0;

        let tw_bf16 = Instant::now();
        let _ = eng_bf16
            .synthesize_phonemes(&c0.phonemes, "af_heart", meta.speed, SourceMode::ZeroNoise)
            .unwrap();
        let warm_bf16_ms = tw_bf16.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[WARM] utt0_hello__af_heart (2.175s): F32={warm_f32_ms:.2} ms (RTF={:.4}) | BF16={warm_bf16_ms:.2} ms (RTF={:.4})",
            (warm_f32_ms / 1000.0) / 2.175,
            (warm_bf16_ms / 1000.0) / 2.175,
        );

        for (label, eng) in [("F32", &eng_f32), ("BF16", &eng_bf16)] {
            let p = eng
                .profile_utterance(&c0.phonemes, "af_heart", meta.speed, SourceMode::ZeroNoise)
                .expect("profile_utterance");
            println!(
                "[PROFILE {label}] total={:.2} ms (T={}, dec_t={}, har={}) | b1={:.2} (albert={:.2}, text_enc={:.2}, pred_dur={:.2}) | b2={:.2} (f0n={:.2}, dec={:.2}) | cpu_src={:.2} | b3={:.2} (ups0={:.2}, noise0={:.2}, res0={:.2}, ups1={:.2}, noise1={:.2}, res1={:.2} [adain={:.2}, conv={:.2}], post={:.2}) | cpu_istft={:.2}",
                p.total_ms,
                p.t_frames,
                p.dec_t,
                p.har_frames,
                p.b1_ms,
                p.b1_albert_ms,
                p.b1_text_enc_ms,
                p.b1_pred_dur_ms,
                p.b2_ms,
                p.b2_f0n_ms,
                p.b2_decoder_ms,
                p.cpu_source_stft_ms,
                p.b3_ms,
                p.generator.ups0_ms,
                p.generator.noise0_ms,
                p.generator.res0_ms,
                p.generator.ups1_ms,
                p.generator.noise1_ms,
                p.generator.res1_ms,
                p.generator.res1_adain_ms,
                p.generator.res1_conv_ms,
                p.generator.conv_post_ms,
                p.cpu_post_istft_ms,
            );
        }
    }

    /// Median harmonics-to-noise ratio (dB) over voiced 40 ms Hann-windowed frames
    /// (autocorrelation peak in 75..=400 Hz with Boersma Hann-window normalization,
    /// `10 * log10(r / (1 - r))`). Also returns the fraction of voiced frames below 120 Hz
    /// and the voiced frame count.
    fn median_hnr_db(samples: &[f32], sample_rate: usize) -> (f64, f64, usize) {
        let win_len = sample_rate * 40 / 1_000; // 960 @ 24 kHz
        let hop = sample_rate * 10 / 1_000; // 240 @ 24 kHz
        let lag_min = sample_rate / 400; // 60 @ 24 kHz
        let lag_max = sample_rate / 75; // 320 @ 24 kHz
        let lag_120hz = sample_rate / 120; // 200 @ 24 kHz

        let two_pi = 2.0 * std::f64::consts::PI;
        let hann: Vec<f64> = (0..win_len)
            .map(|n| 0.5 * (1.0 - (two_pi * n as f64 / (win_len - 1) as f64).cos()))
            .collect();
        let rw0: f64 = hann.iter().map(|&w| w * w).sum();
        let mut rw_norm = vec![1.0_f64; lag_max + 1];
        for lag in lag_min..=lag_max {
            let mut acc = 0.0_f64;
            for n in 0..(win_len - lag) {
                acc += hann[n] * hann[n + lag];
            }
            rw_norm[lag] = (acc / rw0).max(1e-6);
        }

        let global_rms = rms(samples);
        let energy_floor = 0.1 * global_rms;
        let mut xw = vec![0.0_f64; win_len];
        let mut frame_hnrs = Vec::new();
        let mut low_pitch_frames = 0usize;

        let mut start = 0usize;
        while start + win_len <= samples.len() {
            let frame = &samples[start..start + win_len];
            start += hop;
            if rms(frame) < energy_floor {
                continue;
            }
            let mean = frame.iter().map(|&s| f64::from(s)).sum::<f64>() / win_len as f64;
            let mut r0 = 0.0_f64;
            for (dst, (&s, &w)) in xw.iter_mut().zip(frame.iter().zip(hann.iter())) {
                let v = (f64::from(s) - mean) * w;
                *dst = v;
                r0 += v * v;
            }
            if r0 <= 1e-12 {
                continue;
            }

            let mut best_r = -1.0_f64;
            let mut best_lag = lag_min;
            for lag in lag_min..=lag_max {
                let mut acc = 0.0_f64;
                for n in 0..(win_len - lag) {
                    acc += xw[n] * xw[n + lag];
                }
                let r = (acc / r0) / rw_norm[lag];
                if r > best_r {
                    best_r = r;
                    best_lag = lag;
                }
            }

            if best_r > 0.45 {
                let r_clamped = best_r.min(0.999_999);
                frame_hnrs.push(10.0 * (r_clamped / (1.0 - r_clamped)).log10());
                if best_lag > lag_120hz {
                    low_pitch_frames += 1;
                }
            }
        }

        assert!(
            !frame_hnrs.is_empty(),
            "expected voiced frames in HNR measurement"
        );
        frame_hnrs.sort_by(|a, b| a.total_cmp(b));
        let mid = frame_hnrs.len() / 2;
        let med = if frame_hnrs.len() % 2 == 1 {
            frame_hnrs[mid]
        } else {
            0.5 * (frame_hnrs[mid - 1] + frame_hnrs[mid])
        };
        let low_frac = low_pitch_frames as f64 / frame_hnrs.len() as f64;
        (med, low_frac, frame_hnrs.len())
    }

    #[test]
    #[ignore = "loads real Kokoro-82M weights (~0.37 GiB BF16) and runs 256-seed HNR regression sweep"]
    fn kokoro_seed_sweep_hnr_256() {
        use tts_frontend::audio_shape::{
            DEFAULT_BREATH_PAUSE_MS, KOKORO_SAMPLE_RATE, join_segments_with_breath_pause,
            shape_tts_segment,
        };
        use tts_frontend::g2p::phonemize;
        use tts_frontend::speech_norm::normalize_for_speech_spans;

        const TEXT: &str = "You've got three open reminders in your list. One is the Global Trader sign up, due tomorrow morning, and the other two can wait until next week.";
        const VOICE: &str = "af_heart:0.7,af_bella:0.3";
        const BASE_SPEED: f32 = 0.97;
        const SEEDS: u64 = 256;

        let snap_dir = home_dir().join(SNAPSHOT_REL);
        assert!(
            snap_dir.is_dir(),
            "Kokoro snapshot not found at {}",
            snap_dir.display()
        );
        let admit = admit_kokoro_dir(&snap_dir).expect("admit_kokoro_dir failed");
        let dev = Arc::new(gpu_rt::metal().expect("metal backend"));
        let eng = KokoroEngine::load_from_admission(&admit, KokoroPrecision::Bf16, dev)
            .expect("load BF16 engine");

        let mut phoneme_spans = Vec::new();
        for (span_text, speed_scale) in normalize_for_speech_spans(TEXT, true) {
            let ipa = phonemize(&span_text);
            if !ipa.is_empty() {
                phoneme_spans.push((ipa, (BASE_SPEED * speed_scale).clamp(0.5, 2.0)));
            }
        }
        assert!(
            !phoneme_spans.is_empty(),
            "expected non-empty phoneme spans"
        );

        let synth_for_mode = |seed_opt: Option<u64>| -> Vec<f32> {
            let mut segments = Vec::with_capacity(phoneme_spans.len());
            for (idx, (ph, spd)) in phoneme_spans.iter().enumerate() {
                let mode = match seed_opt {
                    None => SourceMode::ZeroNoise,
                    Some(base) => SourceMode::Stochastic {
                        seed: base.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    },
                };
                let mut audio = eng
                    .synthesize_phonemes(ph, VOICE, *spd, mode)
                    .expect("kokoro synth");
                if !audio.samples.is_empty() {
                    shape_tts_segment(&mut audio.samples, KOKORO_SAMPLE_RATE);
                    segments.push(audio.samples);
                }
            }
            join_segments_with_breath_pause(&segments, KOKORO_SAMPLE_RATE, DEFAULT_BREATH_PAUSE_MS)
        };

        let zn_audio = synth_for_mode(None);
        let expected_len = zn_audio.len();
        let (zn_hnr, zn_low, zn_frames) = median_hnr_db(&zn_audio, KOKORO_SAMPLE_RATE as usize);
        println!(
            "[HNR ZeroNoise] len={expected_len} ({:.2}s), voiced={zn_frames}, HNR={zn_hnr:.2} dB, <120Hz={:.1}%",
            expected_len as f64 / f64::from(KOKORO_SAMPLE_RATE),
            zn_low * 100.0
        );

        let t0 = Instant::now();
        let mut results: Vec<(u64, f64, f64)> = Vec::with_capacity(SEEDS as usize);
        for seed in 0..SEEDS {
            let wav = synth_for_mode(Some(seed));
            assert_eq!(
                wav.len(),
                expected_len,
                "seed {seed} length changed ({} != {expected_len})",
                wav.len()
            );
            let (hnr, low_frac, voiced) = median_hnr_db(&wav, KOKORO_SAMPLE_RATE as usize);
            assert!(voiced >= 50, "seed {seed} too few voiced frames: {voiced}");
            assert!(hnr.is_finite(), "seed {seed} non-finite HNR");
            results.push((seed, hnr, low_frac));
        }
        let elapsed_s = t0.elapsed().as_secs_f64();

        let mut hnrs: Vec<f64> = results.iter().map(|&(_, h, _)| h).collect();
        hnrs.sort_by(|a, b| a.total_cmp(b));
        let median = 0.5 * (hnrs[hnrs.len() / 2 - 1] + hnrs[hnrs.len() / 2]);
        let p05 = hnrs[(hnrs.len() * 5) / 100];
        let (worst_seed, min_hnr, worst_low) = results
            .iter()
            .copied()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let (best_seed, max_hnr, _) = results
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let max_low_pct = results
            .iter()
            .map(|&(_, _, lf)| lf * 100.0)
            .fold(0.0_f64, f64::max);
        let min_low_pct = results
            .iter()
            .map(|&(_, _, lf)| lf * 100.0)
            .fold(100.0_f64, f64::min);

        println!(
            "[HNR SWEEP 0..{SEEDS}] elapsed={elapsed_s:.2}s | min={min_hnr:.2} dB (seed {worst_seed}, <120Hz={:.1}%) | p05={p05:.2} | median={median:.2} | max={max_hnr:.2} (seed {best_seed}) | spread={:.2} dB | drop_from_med={:.2} dB | <120Hz={min_low_pct:.1}%..{max_low_pct:.1}%",
            worst_low * 100.0,
            max_hnr - min_hnr,
            median - min_hnr,
        );

        assert!(
            min_hnr >= median - 0.7,
            "seed {worst_seed} dropped {:.2} dB below median ({min_hnr:.2} vs {median:.2} dB, limit 0.70 dB)",
            median - min_hnr
        );
        assert!(
            max_hnr - min_hnr <= 1.0,
            "256-seed HNR spread {:.2} dB exceeds 1.0 dB ({min_hnr:.2}..{max_hnr:.2} dB)",
            max_hnr - min_hnr
        );
    }
}
