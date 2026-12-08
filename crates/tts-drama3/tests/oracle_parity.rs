//! Real-model M5 Max verification suite for Fish Audio Drama 3 (`tts-drama3`).
//!
//! All tests in this file are `#[ignore]` and MUST only be run inside an owner-approved memory
//! window (`AGENTS.md`). They verify:
//! 1. Fish DAC streaming waveform SNR `>= 40 dB` vs `mlx-audio` `fish_drama3` oracle + zero seams
//! 2. Step-0 semantic logit parity vs `mlx-audio` `fish_drama3` oracle
//! 3. Warm cloned TTFA `<= 150 ms` (using `~/.lowatt/voices/relay-drama3.{wav,txt}`)
//! 4. Decode RTF `<= 0.35x`
//! 5. Barge-in cancel `<= 60 ms` preserving the cached voice prefix (`voice_cache_hit == true`)
//! 6. Resident GPU memory within tier budget (`<= 11.5 GB` EXL3 2.5bpw / `<= 21.0 GB` MLX 3-bit)

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gpu_rt::Backend;
use tts_drama3::{
    DEFAULT_FIRST_CHUNK_FRAMES, DEFAULT_STREAMING_INTERVAL_SECS, Drama3Engine, Drama3Request,
    Drama3Sampling, LIVE_SAMPLE_RATE, NATIVE_SAMPLE_RATE, NUM_CODEBOOKS, VoiceSpec,
};

const ORACLE_PYTHON: &str =
    "/Users/inference/Documents/Projects/Lowatt/sidecars/voice-tts/.venv/bin/python";
const EXL3_PACK_DIR: &str = "/Users/inference/hive-exl3-data/packs/drama3-exl3-k192-2.5bpw";

fn find_mlx_3bit_pack() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("DRAMA3_MLX_PACK") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return Some(pb);
        }
    }
    let home = std::env::var("HOME").ok()?;
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--mlx-community--fish-audio-drama-3-3bit/snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(snaps)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.pop()
}

fn compute_snr_db(reference: &[f32], candidate: &[f32]) -> f64 {
    let n = reference.len().min(candidate.len());
    assert!(n > 0, "empty waveform for SNR");
    let mut sig_pow = 0.0f64;
    let mut err_pow = 0.0f64;
    for i in 0..n {
        let r = f64::from(reference[i]);
        let d = r - f64::from(candidate[i]);
        sig_pow += r * r;
        err_pow += d * d;
    }
    if err_pow <= 1e-20 {
        return 120.0;
    }
    10.0 * (sig_pow / err_pow).log10()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn read_f32_le_file(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read binary f32 file");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Runs the `mlx-audio` `fish_drama3` oracle in a subprocess (so Python releases its GPU memory
/// BEFORE Rust loads the model!) to dump reference step-0 semantic logits AND Fish DAC waveform
/// for the exact same input text and deterministic codebook frames.
fn run_mlx_oracle(
    pack_dir: &Path,
    text: &str,
    out_dir: &Path,
    dac_codes: &[[u32; NUM_CODEBOOKS]],
) -> (Vec<f32>, Vec<f32>) {
    let codes_json = serde_json::to_string(dac_codes).unwrap();
    let py = r#"
import json, os, sys
import numpy as np
import mlx.core as mx
from mlx_audio.tts.utils import load_model

pack_dir, text, out_dir, codes_json = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
model = load_model(pack_dir)

# 1. Step-0 semantic logits on zero-shot prompt using mlx_audio's own frame builder & prefill.
frames, system_rows = model.build_frames([], [], text)
caches = (model.backbone.make_cache(), model.tower.make_cache())
hidden = model._prefill(frames, caches, 0, int(frames.shape[0]))
last_h = hidden[-1:] if hidden.ndim == 2 else hidden[:, -1:, :]
logits = model.semantic_head(last_h).astype(mx.float32)
mx.eval(logits)
np.asarray(logits, dtype=np.float32).reshape(-1).tofile(os.path.join(out_dir, "step0_logits.bin"))

# 2. Fish DAC decode of deterministic [T, 10] codebook frames.
codes_np = np.array(json.loads(codes_json), dtype=np.int32) # [T, 10]
codes_mx = mx.array(codes_np.T)[None, :, :] # [1, 10, T]
codec = getattr(model, "codec", None) or getattr(model, "audio_codec", None)
if codec is None:
    raise RuntimeError(f"Could not find codec on model; attrs={list(model.children().keys())}")
wav = codec.decode(codes_mx, mx.array([codes_np.shape[0]], dtype=mx.int32))
if isinstance(wav, tuple):
    wav = wav[0]
wav = wav.astype(mx.float32)
mx.eval(wav)
np.asarray(wav, dtype=np.float32).reshape(-1).tofile(os.path.join(out_dir, "dac_wav.bin"))
"#;
    let status = Command::new(ORACLE_PYTHON)
        .args([
            "-c",
            py,
            pack_dir.to_str().unwrap(),
            text,
            out_dir.to_str().unwrap(),
            &codes_json,
        ])
        .status()
        .expect("launch mlx_audio oracle");
    assert!(status.success(), "mlx_audio oracle failed: {status}");
    let step0 = read_f32_le_file(&out_dir.join("step0_logits.bin"));
    let dac_wav = read_f32_le_file(&out_dir.join("dac_wav.bin"));
    (step0, dac_wav)
}

fn verify_engine_benchmarks(
    engine: &mut Drama3Engine<gpu_rt::MetalBackend>,
    backend: &gpu_rt::MetalBackend,
    pack_dir: &Path,
    max_gpu_gb: f64,
) {
    let gpu_gb = backend.memory().device_allocated as f64 / 1e9;
    eprintln!(
        "[drama3_verify] pack={} format={} Metal allocated={:.2} GB (limit {:.2} GB)",
        pack_dir.display(),
        engine.admission().pack_kind_str(),
        gpu_gb,
        max_gpu_gb
    );
    assert!(
        gpu_gb <= max_gpu_gb,
        "Metal allocated {gpu_gb:.2} GB exceeds tier limit {max_gpu_gb:.2} GB"
    );

    // 1. Cold voice warm (`relay-drama3`) -> caches Fish DAC codes + (Backbone, Tower) snapshot.
    let warm = engine
        .warm_voice(&VoiceSpec::Named("relay-drama3".to_string()))
        .expect("warm relay-drama3");
    eprintln!("[drama3_verify] cold warm: {warm:?}");
    assert!(!warm.cache_hit);
    assert!(engine.cached_voices_len() >= 1);

    // 2. Warm cloned synthesis @ 24 kHz (streaming chunks: first_chunk=4, interval=0.32s).
    let mut req = Drama3Request::new("Good morning! [chuckle] Everything is ready to go.");
    req.voice = VoiceSpec::Named("relay-drama3".to_string());
    req.sample_rate = LIVE_SAMPLE_RATE;
    req.first_chunk_frames = DEFAULT_FIRST_CHUNK_FRAMES;
    req.streaming_interval_secs = DEFAULT_STREAMING_INTERVAL_SECS;
    req.max_frames = 120;
    req.sampling = Drama3Sampling {
        seed: 42,
        ..Default::default()
    };

    let mut chunk_sizes = Vec::new();
    let mut pcm_24k = Vec::new();
    let stats = engine
        .synthesize_streaming(
            &req,
            |chunk| {
                chunk_sizes.push(chunk.len());
                pcm_24k.extend_from_slice(chunk);
                true
            },
            || false,
        )
        .expect("warm synthesis 24 kHz");
    eprintln!(
        "[drama3_verify] warm 24kHz stats: ttfa={:.1} ms, total={:.1} ms, rtf={:.3}x, frames={}, audio={:.2}s | warm={:.1}ms prefill={:.1}ms bb={:.1}ms ({:.2}ms/f) sem={:.1}ms ({:.2}ms/f) tw={:.1}ms ({:.2}ms/f) dac={:.1}ms ({:.2}ms/f)",
        stats.ttfa_ms,
        stats.total_ms,
        stats.rtf,
        stats.generated_frames,
        stats.audio_secs,
        stats.voice_warm_ms,
        stats.suffix_prefill_ms,
        stats.bb_decode_ms,
        stats.bb_decode_ms / (stats.generated_frames.max(1) as f64),
        stats.sem_head_ms,
        stats.sem_head_ms / (stats.generated_frames.max(1) as f64),
        stats.tower_decode_ms,
        stats.tower_decode_ms / (stats.generated_frames.max(1) as f64),
        stats.dac_decode_ms,
        stats.dac_decode_ms / (stats.generated_frames.max(1) as f64),
    );
    assert!(stats.voice_cache_hit, "expected warm voice cache hit");
    assert!(stats.generated_frames >= 4, "too few generated frames");
    assert!(
        stats.ttfa_ms <= 150.0,
        "warm cloned TTFA {:.1} ms > 150 ms bar",
        stats.ttfa_ms
    );
    assert!(
        stats.rtf <= 0.35,
        "decode RTF {:.3}x > 0.35x bar",
        stats.rtf
    );

    // Verify no NaN/Inf and check seam continuity across chunk boundaries.
    let mut max_step = 0.0f32;
    for w in pcm_24k.windows(2) {
        assert!(w[0].is_finite() && w[1].is_finite());
        max_step = max_step.max((w[1] - w[0]).abs());
    }
    eprintln!("[drama3_verify] 24kHz max adjacent delta = {max_step:.4}");
    assert!(max_step < 0.85, "potential click spike: {max_step:.4}");

    // 3. Native 44.1 kHz synthesis with legacy alias mapping (`haru-warm` -> `relay-drama3`).
    let mut req_44k =
        Drama3Request::new("Native studio quality at forty four point one kilohertz.");
    req_44k.voice = VoiceSpec::Named("haru-warm".to_string());
    req_44k.sample_rate = NATIVE_SAMPLE_RATE;
    req_44k.max_frames = 80;
    let (pcm_44k, stats_44k) = engine.synthesize(&req_44k).expect("44.1 kHz synthesis");
    assert!(
        stats_44k.voice_cache_hit,
        "legacy alias haru-warm must reuse cached relay-drama3 prefix"
    );
    assert!(!pcm_44k.is_empty());

    // 4. Barge-in cancel <= 60 ms preserving cached voice prefix!
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let mut cancel_armed_at: Option<Instant> = None;
    let mut req_barge = Drama3Request::new(
        "This is a longer sentence meant to be interrupted immediately after the first chunk arrives.",
    );
    req_barge.voice = VoiceSpec::Named("relay-drama3".to_string());
    req_barge.sample_rate = LIVE_SAMPLE_RATE;
    req_barge.max_frames = 200;
    let flag_cb = Arc::clone(&cancel_flag);
    let flag_chk = Arc::clone(&cancel_flag);
    let stats_barge = engine
        .synthesize_streaming(
            &req_barge,
            |_chunk| {
                if !flag_cb.swap(true, Ordering::SeqCst) {
                    cancel_armed_at = Some(Instant::now());
                }
                true
            },
            move || flag_chk.load(Ordering::SeqCst),
        )
        .expect("barge-in synthesis");
    let cancel_ms = cancel_armed_at
        .expect("should have emitted first chunk before cancel")
        .elapsed()
        .as_secs_f64()
        * 1000.0;
    eprintln!(
        "[drama3_verify] barge-in cancel_ms={:.2} ms (cancelled={}, frames={})",
        cancel_ms, stats_barge.cancelled, stats_barge.generated_frames
    );
    assert!(stats_barge.cancelled, "expected cancelled=true on barge-in");
    assert!(
        cancel_ms <= 60.0,
        "barge-in cancel {cancel_ms:.2} ms > 60 ms bar"
    );

    // Subsequent turn MUST still hit cached voice prefix after barge-in!
    let mut req_post = Drama3Request::new("Still warm right after barge-in.");
    req_post.voice = VoiceSpec::Named("relay-drama3".to_string());
    req_post.max_frames = 40;
    let (_pcm_post, stats_post) = engine
        .synthesize(&req_post)
        .expect("post-barge-in synthesis");
    assert!(
        stats_post.voice_cache_hit,
        "barge-in must preserve cached voice prefix!"
    );

    // 5. Multi-sentence ~8-10 s streaming utterance with inline cues: verify sustained RTF <= 0.35x,
    //    warm TTFA <= 150 ms, zero seam clicks at every chunk boundary, and clean EOS termination.
    let mut req_long = Drama3Request::new(
        "Here is a longer two-sentence check for steady streaming. [chuckle] Notice how [sighs] every chunk stays smooth without clipping.",
    );
    req_long.voice = VoiceSpec::Named("relay-drama3".to_string());
    req_long.sample_rate = LIVE_SAMPLE_RATE;
    req_long.first_chunk_frames = DEFAULT_FIRST_CHUNK_FRAMES;
    req_long.streaming_interval_secs = DEFAULT_STREAMING_INTERVAL_SECS;
    req_long.max_frames = 450;
    req_long.sampling = Drama3Sampling {
        seed: 7,
        ..Default::default()
    };
    let mut long_chunks: Vec<Vec<f32>> = Vec::new();
    let stats_long = engine
        .synthesize_streaming(
            &req_long,
            |chunk| {
                long_chunks.push(chunk.to_vec());
                true
            },
            || false,
        )
        .expect("long multi-sentence synthesis");
    let mut max_seam_delta = 0.0f32;
    for pair in long_chunks.windows(2) {
        if let (Some(&a), Some(&b)) = (pair[0].last(), pair[1].first()) {
            max_seam_delta = max_seam_delta.max((b - a).abs());
        }
    }
    eprintln!(
        "[drama3_verify] multi-sentence stats: ttfa={:.1} ms, rtf={:.3}x, frames={}, audio={:.2}s, chunks={}, max_seam_delta={:.4}",
        stats_long.ttfa_ms,
        stats_long.rtf,
        stats_long.generated_frames,
        stats_long.audio_secs,
        long_chunks.len(),
        max_seam_delta,
    );
    assert!(stats_long.voice_cache_hit);
    assert!(
        stats_long.audio_secs >= 6.0,
        "expected >= 6s multi-sentence audio, got {:.2}s",
        stats_long.audio_secs
    );
    assert!(
        stats_long.generated_frames < req_long.max_frames,
        "multi-sentence hit max_frames without clean EOS"
    );
    assert!(
        stats_long.ttfa_ms <= 150.0,
        "multi-sentence TTFA {:.1} ms > 150 ms bar",
        stats_long.ttfa_ms
    );
    assert!(
        stats_long.rtf <= 0.35,
        "multi-sentence RTF {:.3}x > 0.35x bar",
        stats_long.rtf
    );
    assert!(
        max_seam_delta < 0.45,
        "chunk boundary click detected: max_seam_delta={max_seam_delta:.4}"
    );
}

#[test]
#[ignore = "requires owner memory window + local EXL3 pack on Apple Silicon"]
fn real_drama3_exl3_k192_benchmarks_and_barge_in() {
    let pack = Path::new(EXL3_PACK_DIR);
    assert!(pack.is_dir(), "EXL3 pack missing: {}", pack.display());
    let backend = Arc::new(gpu_rt::metal().expect("Metal backend"));
    let t_load = Instant::now();
    let mut engine = Drama3Engine::load(Arc::clone(&backend), pack).expect("load EXL3 Drama3");
    eprintln!(
        "[drama3_verify] EXL3 loaded in {:.2}s",
        t_load.elapsed().as_secs_f64()
    );
    verify_engine_benchmarks(&mut engine, &backend, pack, 11.5);
}

#[test]
#[ignore = "requires owner memory window + local MLX 3-bit pack + mlx-audio oracle on Apple Silicon"]
fn real_drama3_mlx_3bit_oracle_parity_and_benchmarks() {
    let pack = find_mlx_3bit_pack().expect("MLX 3-bit Drama 3 pack not found in HF cache");
    let tmp = tempfile::tempdir().unwrap();
    let test_text = "Hello from Ferro Drama 3.";
    let dac_codes: Vec<[u32; NUM_CODEBOOKS]> = (0..12)
        .map(|f| std::array::from_fn(|cb| ((f * 137 + cb * 251 + 19) % 4096) as u32))
        .collect();

    // 1. Run Python mlx-audio oracle FIRST in a separate process so it frees GPU RAM before Rust loads.
    let (ref_step0, ref_dac_wav) = run_mlx_oracle(&pack, test_text, tmp.path(), &dac_codes);
    assert_eq!(ref_step0.len(), 4097);
    assert!(!ref_dac_wav.is_empty());

    // 2. Load Rust engine and compare step-0 semantic logits + Fish DAC SNR.
    let backend = Arc::new(gpu_rt::metal().expect("Metal backend"));
    let mut engine =
        Drama3Engine::load(Arc::clone(&backend), &pack).expect("load MLX 3-bit Drama3");

    let mut req = Drama3Request::new(test_text);
    req.voice = VoiceSpec::ZeroShot;
    req.max_frames = 4;
    req.sampling = Drama3Sampling {
        greedy: true,
        ..Default::default()
    };
    let trace = engine.synthesize_with_trace(&req).expect("trace");
    assert_eq!(trace.step0_semantic_logits.len(), ref_step0.len());

    let cos = cosine_sim(&ref_step0, &trace.step0_semantic_logits);
    let ref_argmax = ref_step0
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let rust_argmax = trace
        .step0_semantic_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    eprintln!(
        "[drama3_oracle] step-0 semantic logits: cosine={cos:.6}, ref_argmax={ref_argmax}, rust_argmax={rust_argmax}"
    );
    assert!(cos >= 0.999, "step-0 cosine {cos:.6} < 0.999");
    assert_eq!(rust_argmax, ref_argmax, "step-0 semantic argmax mismatch");

    // Fish DAC SNR >= 40 dB (chunked streaming [4, 4, 4] vs Python oracle full decode!).
    let rust_dac_wav = engine
        .decode_dac_codes_chunked(&dac_codes, 4)
        .expect("rust dac decode");
    let snr_db = compute_snr_db(&ref_dac_wav, &rust_dac_wav);
    eprintln!("[drama3_oracle] Fish DAC chunked streaming SNR = {snr_db:.2} dB (bar >= 40 dB)");
    assert!(snr_db >= 40.0, "Fish DAC SNR {snr_db:.2} dB < 40 dB bar");

    // 3. Run full warm TTFA / RTF / barge-in / memory benchmarks on the already-loaded MLX 3-bit engine.
    verify_engine_benchmarks(&mut engine, &backend, &pack, 21.0);
}
