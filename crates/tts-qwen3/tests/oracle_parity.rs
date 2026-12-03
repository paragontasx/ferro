//! Real-pack oracle parity, streaming TTFA/RTF benchmark, and barge-in cancel tests against
//! `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` and
//! `/Users/inference/hive-exl3-data/captures/voice-v2-parity/qwen3-tts/oracle.npz`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gpu_rt::metal::metal;
use tts_qwen3::admit::{
    EXPECTED_DECODER_TENSOR_COUNT, EXPECTED_ENCODER_TENSOR_COUNT, EXPECTED_MAIN_TENSOR_COUNT,
    EXPECTED_QUANTIZED_LINEAR_COUNT, admit_qwen3_tts_dir,
};
use tts_qwen3::bill::VocoderPrecision;
use tts_qwen3::config::DEFAULT_LEFT_CONTEXT_FRAMES;
use tts_qwen3::engine::{Qwen3SynthParams, Qwen3TtsEngine};
use tts_qwen3::talker::SamplingConfig;

fn snapshot_dir() -> PathBuf {
    let home = std::env::var("HOME").expect("HOME env");
    PathBuf::from(home).join(
        ".cache/huggingface/hub/models--mlx-community--Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit/snapshots/049ef77fe8816b536193c0c25f9a214d17921282",
    )
}

fn oracle_dir() -> PathBuf {
    PathBuf::from("/Users/inference/hive-exl3-data/captures/voice-v2-parity/qwen3-tts")
}

// ---------------------------------------------------------------------------
// Minimal zero-dep uncompressed .npz / .npy reader
// ---------------------------------------------------------------------------

struct NpzArchive {
    entries: BTreeMap<String, Vec<u8>>,
}

impl NpzArchive {
    fn open(path: &Path) -> Self {
        let data = fs::read(path).expect("read oracle.npz");
        let mut entries = BTreeMap::new();
        let mut off = 0usize;
        while off + 30 <= data.len() {
            let sig = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            if sig != 0x0403_4b50 {
                break;
            }
            let method = u16::from_le_bytes(data[off + 8..off + 10].try_into().unwrap());
            assert_eq!(method, 0, "expected uncompressed ZIP_STORED in oracle.npz");
            let mut comp_sz =
                u32::from_le_bytes(data[off + 18..off + 22].try_into().unwrap()) as usize;
            let name_len =
                u16::from_le_bytes(data[off + 26..off + 28].try_into().unwrap()) as usize;
            let extra_len =
                u16::from_le_bytes(data[off + 28..off + 30].try_into().unwrap()) as usize;
            let name = String::from_utf8(data[off + 30..off + 30 + name_len].to_vec()).unwrap();
            let extra_start = off + 30 + name_len;
            let extra_end = extra_start + extra_len;
            if comp_sz == 0xFFFF_FFFF {
                // Parse ZIP64 extra field (header id 0x0001): uncomp_sz (u64), comp_sz (u64)
                let mut ep = extra_start;
                while ep + 4 <= extra_end {
                    let hid = u16::from_le_bytes([data[ep], data[ep + 1]]);
                    let hsz = u16::from_le_bytes([data[ep + 2], data[ep + 3]]) as usize;
                    if hid == 0x0001 && hsz >= 16 {
                        comp_sz =
                            u64::from_le_bytes(data[ep + 12..ep + 20].try_into().unwrap()) as usize;
                        break;
                    }
                    ep += 4 + hsz;
                }
            }
            let body_start = extra_end;
            let body_end = body_start + comp_sz;
            let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
            entries.insert(key, data[body_start..body_end].to_vec());
            off = body_end;
        }
        NpzArchive { entries }
    }

    fn npy_payload(&self, key: &str) -> &[u8] {
        let buf = self
            .entries
            .get(key)
            .unwrap_or_else(|| panic!("missing `{key}` in oracle.npz"));
        assert_eq!(&buf[0..6], b"\x93NUMPY", "bad npy magic for `{key}`");
        let major = buf[6];
        let (hdr_len, hdr_start) = if major == 1 {
            (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
        } else {
            (
                u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize,
                12,
            )
        };
        &buf[hdr_start + hdr_len..]
    }

    fn get_f32(&self, key: &str) -> Vec<f32> {
        let payload = self.npy_payload(key);
        payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    fn get_i32(&self, key: &str) -> Vec<i32> {
        let payload = self.npy_payload(key);
        payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect()
    }
}

fn snr_db(reference: &[f32], actual: &[f32]) -> f64 {
    assert_eq!(reference.len(), actual.len());
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        let rf = r as f64;
        let df = (r - a) as f64;
        sig += rf * rf;
        err += df * df;
    }
    if err <= 0.0 {
        return f64::INFINITY;
    }
    10.0 * (sig / err).log10()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn argmax_f32(vals: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v)
}

#[test]
#[ignore]
fn admit_and_bill_cached_snapshot() {
    let dir = snapshot_dir();
    let admit = admit_qwen3_tts_dir(&dir).expect("admit cached Qwen3-TTS snapshot");
    assert_eq!(admit.main_tensor_count, EXPECTED_MAIN_TENSOR_COUNT);
    assert_eq!(
        admit.quantized_linear_count,
        EXPECTED_QUANTIZED_LINEAR_COUNT
    );
    assert_eq!(admit.decoder_tensor_count, EXPECTED_DECODER_TENSOR_COUNT);
    assert_eq!(
        admit.skipped_encoder_tensor_count,
        EXPECTED_ENCODER_TENSOR_COUNT
    );
    assert_eq!(admit.text_embedding_mmap_bytes, 151_936 * 2048 * 2);

    let bill = admit.bill(VocoderPrecision::F32);
    println!(
        "[admit] main={} ({} Q8G64) | decoder={} (skipped {} encoder) | text_mmap={:.1} MiB | Metal bill={:.3} GiB (talker={:.1} MiB, vocoder={:.1} MiB, kv={:.1} MiB, scratch={:.1} MiB)",
        admit.main_tensor_count,
        admit.quantized_linear_count,
        admit.decoder_tensor_count,
        admit.skipped_encoder_tensor_count,
        bill.text_embedding_mmap_bytes as f64 / (1024.0 * 1024.0),
        bill.total_metal_gib(),
        bill.talker_gpu_weights_bytes as f64 / (1024.0 * 1024.0),
        bill.vocoder_gpu_weights_bytes as f64 / (1024.0 * 1024.0),
        bill.kv_cache_bytes as f64 / (1024.0 * 1024.0),
        bill.scratch_bytes as f64 / (1024.0 * 1024.0),
    );
    assert!(
        (1.0..=1.40).contains(&bill.total_metal_gib()),
        "unexpected Metal bill: {:.3} GiB",
        bill.total_metal_gib()
    );
}

#[test]
#[ignore]
fn oracle_parity_full_pipeline_and_streaming_ttfa() {
    let snap = snapshot_dir();
    let oracle = NpzArchive::open(&oracle_dir().join("oracle.npz"));

    let t_load = Instant::now();
    let backend = Arc::new(metal().expect("Metal backend"));
    let mut engine =
        Qwen3TtsEngine::load(backend, &snap, VocoderPrecision::F32).expect("load Qwen3TtsEngine");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[load] loaded in {load_ms:.1} ms | has_nax={} | Metal bill={:.3} GiB",
        engine.gpu.has_nax,
        engine.bill.total_metal_gib()
    );

    // 1. Verify Qwen2 tokenizer on both main chat prompt and 1b7 instruct prompt
    let expected_prompt_ids: Vec<u32> = oracle
        .get_i32("prompt_token_ids")
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let inst_tokens = engine
        .tokenizer
        .encode("<|im_start|>user\nWarm, friendly, natural conversational tone.<|im_end|>\n")
        .expect("encode 1b7 instruct");
    assert_eq!(
        inst_tokens,
        vec![
            151644, 872, 198, 95275, 11, 11657, 11, 5810, 7517, 1663, 16232, 13, 151645, 198
        ],
        "1b7 instruct token IDs mismatch"
    );

    // 2. Greedy trace on "Hello, Ferro is ready." (serena, English, persona="warm" -> dropped on 0b6)
    let mut greedy_params = Qwen3SynthParams::new("Hello, Ferro is ready.");
    greedy_params.speaker = "serena".into();
    greedy_params.language = "English".into();
    greedy_params.persona = Some("warm".into());
    greedy_params.sampling = SamplingConfig::greedy();
    greedy_params.max_frames = 256;

    let trace = engine
        .synthesize_with_trace(&greedy_params)
        .expect("synthesize_with_trace");

    assert_eq!(
        trace.prompt_tokens.prompt_token_ids, expected_prompt_ids,
        "prompt_token_ids mismatch"
    );
    assert!(
        trace.prompt_tokens.instruct_token_ids.is_none(),
        "0b6 must drop instruct to None"
    );

    let oracle_prefill = oracle.get_f32("prefill_embeds");
    let prefill_diff = max_abs_diff(&trace.prefill_embeds, &oracle_prefill);
    let prefill_mean_abs: f64 = trace
        .prefill_embeds
        .iter()
        .zip(&oracle_prefill)
        .map(|(a, b)| (a - b).abs() as f64)
        .sum::<f64>()
        / oracle_prefill.len() as f64;
    let oracle_pad = oracle.get_f32("tts_pad_embed");
    let pad_diff = max_abs_diff(&trace.tts_pad_embed, &oracle_pad);
    println!(
        "[prefill] max_abs={prefill_diff:.3e} (mean_abs={prefill_mean_abs:.3e}) | tts_pad max_abs={pad_diff:.3e}"
    );
    assert!(
        prefill_diff < 5e-3 && prefill_mean_abs < 1e-4,
        "prefill_embeds max_abs={prefill_diff:.3e}, mean_abs={prefill_mean_abs:.3e}"
    );
    assert!(
        pad_diff < 1e-3,
        "tts_pad_embed max_abs={pad_diff:.3e} >= 1e-3"
    );

    // 3. Step-0 Talker hidden, logits & argmax parity
    let oracle_s0_hidden = oracle.get_f32("step0_talker_hidden");
    let oracle_s0_logits = oracle.get_f32("step0_talker_logits");
    let hidden_diff = max_abs_diff(&trace.step0_talker_hidden, &oracle_s0_hidden);
    let logits_diff = max_abs_diff(&trace.step0_talker_logits, &oracle_s0_logits);
    let (got_c0, got_c0_v) = argmax_f32(&trace.step0_talker_logits[..2048]);
    let (exp_c0, exp_c0_v) = argmax_f32(&oracle_s0_logits[..2048]);
    println!(
        "[talker step0] hidden_max_abs={hidden_diff:.3e} | logits_max_abs={logits_diff:.3e} | argmax={got_c0} ({got_c0_v:.3}) vs oracle {exp_c0} ({exp_c0_v:.3})"
    );
    assert_eq!(got_c0, exp_c0, "step-0 Talker argmax mismatch");
    assert_eq!(got_c0, 1995);

    // 4. Step-0 CodePredictor 15-step logits & argmax parity
    let oracle_cp_logits = oracle.get_f32("step0_code_predictor_logits");
    let cp_logits_diff = max_abs_diff(&trace.step0_cp_logits, &oracle_cp_logits);
    let mut cp_exact_matches = 0usize;
    let mut exp_s0_codes = vec![1995u32];
    for step in 0..15 {
        let got_sl = &trace.step0_cp_logits[step * 2048..(step + 1) * 2048];
        let exp_sl = &oracle_cp_logits[step * 2048..(step + 1) * 2048];
        let (gi, _) = argmax_f32(got_sl);
        let (ei, _) = argmax_f32(exp_sl);
        exp_s0_codes.push(ei as u32);
        if gi == ei {
            cp_exact_matches += 1;
        }
    }
    println!(
        "[code_predictor step0] logits_max_abs={cp_logits_diff:.3e} | exact argmax={cp_exact_matches}/15 | got={:?} vs oracle={:?}",
        trace.codes[0], exp_s0_codes
    );
    assert_eq!(
        cp_exact_matches, 15,
        "step-0 CodePredictor should match all 15 oracle codes"
    );

    // Compare multi-frame greedy sequence against oracle [33, 16]
    let oracle_codes_flat = oracle.get_i32("codes_matrix");
    let n_oracle_frames = oracle_codes_flat.len() / 16;
    assert_eq!(n_oracle_frames, 33);
    let oracle_frames: Vec<[u32; 16]> = (0..n_oracle_frames)
        .map(|t| {
            let mut arr = [0u32; 16];
            for q in 0..16 {
                arr[q] = oracle_codes_flat[t * 16 + q] as u32;
            }
            arr
        })
        .collect();

    let min_f = trace.codes.len().min(n_oracle_frames);
    let c0_matches = (0..min_f)
        .filter(|&t| trace.codes[t][0] == oracle_frames[t][0])
        .count();
    let total_code_matches = (0..min_f)
        .map(|t| {
            (0..16)
                .filter(|&q| trace.codes[t][q] == oracle_frames[t][q])
                .count()
        })
        .sum::<usize>();
    println!(
        "[greedy sequence] generated={} frames (oracle={}) | c0 matches={c0_matches}/{min_f} | total code matches={total_code_matches}/{}",
        trace.codes.len(),
        n_oracle_frames,
        min_f * 16
    );
    let got_c0_10: Vec<u32> = trace.codes.iter().take(10).map(|f| f[0]).collect();
    let exp_c0_10: Vec<u32> = oracle_frames.iter().take(10).map(|f| f[0]).collect();
    println!("[greedy first 10 c0] got={got_c0_10:?} vs oracle={exp_c0_10:?}");
    assert!(
        c0_matches >= 3 && trace.codes.len() >= 15,
        "expected multi-frame greedy agreement (got {c0_matches}/{min_f}, len={})",
        trace.codes.len()
    );

    // 5. Vocoder parity on exact oracle [33, 16] codes (stage-by-stage + full SNR + LC25 chunked SNR)
    let t_voc = Instant::now();
    let voc_trace = engine
        .vocoder
        .decode_with_trace(&engine.gpu, &oracle_frames)
        .expect("vocoder decode_with_trace");
    let voc_full_ms = t_voc.elapsed().as_secs_f64() * 1000.0;

    let rvq_diff = max_abs_diff(&voc_trace.rvq_nlc, &oracle.get_f32("dec_rvq_nlc"));
    let pre_conv_diff = max_abs_diff(&voc_trace.pre_conv, &oracle.get_f32("dec_pre_conv"));
    let pre_tf_diff = max_abs_diff(
        &voc_trace.pre_transformer,
        &oracle.get_f32("dec_pre_transformer"),
    );
    let upsample_diff = max_abs_diff(&voc_trace.upsample, &oracle.get_f32("dec_upsample"));
    let oracle_wav_full = oracle.get_f32("wav_full_24k");
    let wav_full_snr = snr_db(&oracle_wav_full, &voc_trace.wav);
    let wav_full_max_diff = max_abs_diff(&oracle_wav_full, &voc_trace.wav);
    println!(
        "[vocoder full] {voc_full_ms:.1} ms | rvq={rvq_diff:.3e} | pre_conv={pre_conv_diff:.3e} | pre_tf={pre_tf_diff:.3e} | upsample={upsample_diff:.3e} | wav max_diff={wav_full_max_diff:.3e} | SNR={wav_full_snr:.2} dB"
    );
    assert!(
        wav_full_snr >= 45.0,
        "vocoder full SNR={wav_full_snr:.2} dB < 45 dB"
    );

    // Left-context-25 chunked decode (5 frames/chunk)
    let mut lc25_wav = Vec::with_capacity(oracle_wav_full.len());
    let t_lc = Instant::now();
    let mut pos = 0usize;
    while pos < oracle_frames.len() {
        let n = 5usize.min(oracle_frames.len() - pos);
        let chunk = engine
            .vocoder
            .decode_chunk_left_context(
                &engine.gpu,
                &oracle_frames,
                pos,
                n,
                DEFAULT_LEFT_CONTEXT_FRAMES,
            )
            .expect("lc25 chunk");
        lc25_wav.extend_from_slice(&chunk);
        pos += n;
    }
    let lc25_ms = t_lc.elapsed().as_secs_f64() * 1000.0;
    let oracle_wav_lc25 = oracle.get_f32("wav_chunked_lc25_04_24k");
    let lc25_vs_full_snr = snr_db(&oracle_wav_full, &lc25_wav);
    let lc25_vs_oracle_lc25_snr = snr_db(&oracle_wav_lc25, &lc25_wav);
    println!(
        "[vocoder lc25] {lc25_ms:.1} ms | vs wav_full SNR={lc25_vs_full_snr:.2} dB | vs oracle_lc25 SNR={lc25_vs_oracle_lc25_snr:.2} dB"
    );
    assert!(
        lc25_vs_full_snr >= 45.0,
        "vocoder lc25 vs full SNR={lc25_vs_full_snr:.2} dB < 45 dB"
    );
    assert!(
        lc25_vs_oracle_lc25_snr >= 45.0,
        "vocoder lc25 vs oracle_lc25 SNR={lc25_vs_oracle_lc25_snr:.2} dB < 45 dB"
    );

    // 6. Warm streaming benchmark: TTFA <= 200 ms & >= 4x real-time
    // Warm up once (already mostly warm from above; run one quick streaming pass to warm all chunk shapes)
    let _ = engine
        .synthesize_streaming(&greedy_params, || false, |_| true)
        .expect("warmup stream");

    let mut streamed_chunks: Vec<Vec<f32>> = Vec::new();
    let stats = engine
        .synthesize_streaming(
            &greedy_params,
            || false,
            |chunk| {
                streamed_chunks.push(chunk.to_vec());
                true
            },
        )
        .expect("warm stream");

    let ttfa = stats.ttfa_ms.expect("at least one chunk emitted");
    let rtf = stats.rtf();
    let speedup = if rtf > 0.0 { 1.0 / rtf } else { 0.0 };
    println!(
        "[warm stream] frames={} chunks={} samples={} ({:.3}s) | TTFA={ttfa:.1} ms | total={:.1} ms | RTF={rtf:.3} ({speedup:.2}x RT) | hit_eos={}",
        stats.frames_generated,
        stats.chunks_emitted,
        stats.samples_emitted,
        stats.audio_duration_secs(),
        stats.total_ms,
        stats.hit_eos
    );
    assert!(stats.hit_eos, "expected clean EOS");
    assert!(!stats.cancelled);
    assert!(
        !streamed_chunks.is_empty() && streamed_chunks[0][0] == 0.0,
        "first emitted sample should be 0.0 from 5ms linear fade-in"
    );
    assert!(ttfa <= 200.0, "warm streaming TTFA={ttfa:.1} ms > 200 ms");
    assert!(
        rtf <= 0.25,
        "warm streaming RTF={rtf:.3} ({speedup:.2}x RT) < 4.0x real-time"
    );

    // 7. Mid-sentence barge-in cancel_check abort after chunk 1
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_reader = Arc::clone(&cancel);
    let cancel_writer = Arc::clone(&cancel);
    let mut abort_chunks = 0usize;
    let cancel_stats = engine
        .synthesize_streaming(
            &greedy_params,
            move || cancel_reader.load(Ordering::Relaxed),
            |_chunk| {
                abort_chunks += 1;
                if abort_chunks >= 1 {
                    cancel_writer.store(true, Ordering::Relaxed);
                }
                true
            },
        )
        .expect("cancel stream");
    println!(
        "[barge-in cancel] cancelled={} | chunks={} | frames={} | total={:.1} ms",
        cancel_stats.cancelled,
        cancel_stats.chunks_emitted,
        cancel_stats.frames_generated,
        cancel_stats.total_ms
    );
    assert!(cancel_stats.cancelled, "expected cancelled=true");
    assert_eq!(cancel_stats.chunks_emitted, 1, "should stop after chunk 1");
    assert_eq!(
        cancel_stats.frames_generated, 5,
        "should abort immediately before frame 6"
    );

    // 8. Natural sampling smoke test (temp=0.9, top_k=50, rep=1.05)
    let mut nat_params = Qwen3SynthParams::new("Hello, Ferro is ready.");
    nat_params.speaker = "serena".into();
    nat_params.language = "English".into();
    nat_params.sampling = SamplingConfig::natural(42);
    let mut nat_samples = Vec::new();
    let nat_stats = engine
        .synthesize_streaming(
            &nat_params,
            || false,
            |c| {
                nat_samples.extend_from_slice(c);
                true
            },
        )
        .expect("natural sampling stream");
    let nat_rms = (nat_samples
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        / nat_samples.len().max(1) as f64)
        .sqrt();
    println!(
        "[natural sampling] frames={} samples={} ({:.3}s) rms={nat_rms:.4} | TTFA={:.1} ms | total={:.1} ms | RTF={:.3} ({:.2}x RT) | hit_eos={}",
        nat_stats.frames_generated,
        nat_stats.samples_emitted,
        nat_stats.audio_duration_secs(),
        nat_stats.ttfa_ms.unwrap_or(-1.0),
        nat_stats.total_ms,
        nat_stats.rtf(),
        if nat_stats.rtf() > 0.0 {
            1.0 / nat_stats.rtf()
        } else {
            0.0
        },
        nat_stats.hit_eos
    );
    assert!(nat_samples.iter().all(|v| v.is_finite()));
    assert!(nat_rms > 0.005, "natural speech RMS too low: {nat_rms}");
    assert!(
        nat_stats.ttfa_ms.unwrap_or(999.0) <= 200.0,
        "natural sampling TTFA={:.1} ms > 200 ms",
        nat_stats.ttfa_ms.unwrap_or(999.0)
    );
}
