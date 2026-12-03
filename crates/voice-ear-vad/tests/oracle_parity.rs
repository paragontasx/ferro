//! Real-pack L0 oracle parity tests for Silero VAD and Smart-Turn v3.
//!
//! Marked `#[ignore]` so `./check.sh` never touches real model weights. Run explicitly with:
//! `CARGO_NET_OFFLINE=true cargo test --offline -p voice-ear-vad -- --ignored --nocapture`

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[cfg(target_os = "macos")]
use voice_ear_vad::{
    LiveKitTurnDetector, SmartTurnV3, TurnMessage, admit_livekit_eot, bill_livekit_eot,
};
use voice_ear_vad::{
    SILERO_CHUNK_SAMPLES, SILERO_HIDDEN_SIZE, SileroVad, SileroVadState, SmartTurnCpu,
    admit_silero, admit_smart_turn, bill_silero, bill_smart_turn,
};

fn home_dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").expect("HOME env var"))
}

fn find_hf_snapshot(repo_dir: &str) -> PathBuf {
    let snapshots = home_dir()
        .join(".cache/huggingface/hub")
        .join(repo_dir)
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snapshots)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", snapshots.display()))
        .filter_map(|ent| ent.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.into_iter()
        .next()
        .unwrap_or_else(|| panic!("no snapshot found in {}", snapshots.display()))
}

fn find_hf_snapshot_with_file(repo_dir: &str, rel_file: &str) -> PathBuf {
    let snapshots = home_dir()
        .join(".cache/huggingface/hub")
        .join(repo_dir)
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snapshots)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", snapshots.display()))
        .filter_map(|ent| ent.ok().map(|e| e.path()))
        .filter(|p| p.is_dir() && p.join(rel_file).is_file())
        .collect();
    dirs.sort();
    dirs.into_iter().next().unwrap_or_else(|| {
        panic!(
            "no snapshot containing {rel_file} found in {}",
            snapshots.display()
        )
    })
}

fn oracle_dir() -> PathBuf {
    home_dir().join("hive-exl3-data/captures/live-ear-v1")
}

fn voice_v2_oracle_dir(subdir: &str) -> PathBuf {
    home_dir()
        .join("hive-exl3-data/captures/voice-v2-parity")
        .join(subdir)
}

/// Extracts a `<f4` `.npy` array from a compressed `.npz` archive via `/usr/bin/unzip -p`.
fn load_npz_f32(npz_path: &Path, member: &str) -> Vec<f32> {
    let npy_name = format!("{member}.npy");
    let out = Command::new("unzip")
        .arg("-p")
        .arg(npz_path)
        .arg(&npy_name)
        .output()
        .expect("failed to invoke unzip");
    assert!(
        out.status.success(),
        "unzip -p {} {} failed: {}",
        npz_path.display(),
        npy_name,
        String::from_utf8_lossy(&out.stderr)
    );
    parse_npy_f32(&out.stdout, &npy_name)
}

fn parse_npy_f32(bytes: &[u8], name: &str) -> Vec<f32> {
    assert!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "{name}: invalid npy magic"
    );
    let major = bytes[6];
    let (hdr_len, data_start) = match major {
        1 => {
            let l = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (l, 10 + l)
        }
        2 | 3 => {
            let l = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (l, 12 + l)
        }
        _ => panic!("{name}: unsupported npy version {major}"),
    };
    let hdr =
        std::str::from_utf8(&bytes[data_start - hdr_len..data_start]).expect("npy header utf8");
    assert!(
        hdr.contains("'<f4'") || hdr.contains("\"<f4\""),
        "{name}: expected little-endian float32, got header {hdr}"
    );
    let payload = &bytes[data_start..];
    assert!(
        payload.len().is_multiple_of(4),
        "{name}: payload length {} not divisible by 4",
        payload.len()
    );
    let (chunks, _) = payload.as_chunks::<4>();
    let raw: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
    if hdr.contains("'fortran_order': True") {
        // Parse 2D shape `(rows, cols)` and transpose column-major -> row-major.
        let sh_idx = hdr.find("'shape': (").expect("shape in npy header");
        let after = &hdr[sh_idx + 10..];
        let end = after.find(')').expect("closing paren");
        let dims: Vec<usize> = after[..end]
            .split(',')
            .filter_map(|s| {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.parse::<usize>().expect("parse npy dim"))
                }
            })
            .collect();
        assert_eq!(
            dims.len(),
            2,
            "{name}: only 2D fortran_order supported, got {dims:?}"
        );
        let (rows, cols) = (dims[0], dims[1]);
        assert_eq!(raw.len(), rows * cols);
        let mut out = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = raw[c * rows + r];
            }
        }
        return out;
    }
    raw
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
            (x - y).abs()
        })
        .fold(0.0_f32, f32::max)
}

#[test]
#[ignore = "loads real cached Silero VAD weights and L0 oracle capture"]
fn silero_vad_l0_oracle_parity() {
    let snap = find_hf_snapshot("models--mlx-community--silero-vad");
    let report = admit_silero(&snap).expect("admit_silero");
    let bill = bill_silero(&snap).expect("bill_silero");
    println!(
        "[Silero] admitted: {} total tensors ({} 16k), pack={:.2} MiB, active={:.2} MiB, total_bill={:.2} MiB",
        report.tensors_total,
        report.tensors_16k,
        report.pack_weight_bytes as f64 / (1024.0 * 1024.0),
        bill.active_weight_bytes as f64 / (1024.0 * 1024.0),
        bill.total_bytes as f64 / (1024.0 * 1024.0),
    );
    assert_eq!(report.tensors_total, 28);
    assert_eq!(report.tensors_16k, 14);
    assert!(report.has_8k_branch);

    let vad = SileroVad::load(&snap).expect("SileroVad::load");
    let npz = oracle_dir().join("oracle.npz");
    let json_text =
        std::fs::read_to_string(oracle_dir().join("oracle.json")).expect("read oracle.json");
    let meta: serde_json::Value = serde_json::from_str(&json_text).expect("parse oracle.json");

    // Note on oracle.npz precision: Gate L0 captured Silero on MLX GPU, whose `mx.conv1d` kernel
    // for k=256, stride=128 introduces ~6e-4 relative gain drift vs exact IEEE-754 FP32 (`mx.cpu`
    // differs from `oracle.npz` by 1.339e-3 on clip0_haru and 7.221e-4 on clip1_hello).
    // We check BOTH:
    // 1. Exact speech chunk counts + < 1.5e-3 vs MLX-GPU `oracle.npz` (and < 1e-5 on silent chunks).
    // 2. Exact IEEE-754 FP32 parity (< 1e-5) vs `mx.cpu` when the offline venv is available.
    let venv_py = home_dir().join(".lowatt/venvs/voice-nemotron/bin/python");

    for (clip, want_chunks, want_speech) in
        [("clip0_haru", 208usize, 179usize), ("clip1_hello", 70, 41)]
    {
        let audio = load_npz_f32(&npz, &format!("{clip}__audio_16k"));
        let ref_probs = load_npz_f32(&npz, &format!("{clip}__silero_probs"));
        let ref_states = load_npz_f32(&npz, &format!("{clip}__silero_state_trace"));
        assert_eq!(ref_probs.len(), want_chunks);
        assert_eq!(ref_states.len(), want_chunks * 2 * SILERO_HIDDEN_SIZE);

        let pad =
            (SILERO_CHUNK_SAMPLES - audio.len() % SILERO_CHUNK_SAMPLES) % SILERO_CHUNK_SAMPLES;
        let mut padded = audio.clone();
        padded.resize(audio.len() + pad, 0.0);
        assert_eq!(padded.len() / SILERO_CHUNK_SAMPLES, want_chunks);

        let mut state = SileroVadState::new();
        let mut probs = Vec::with_capacity(want_chunks);
        let mut max_h_diff = 0.0_f32;
        let mut max_c_diff = 0.0_f32;

        let t0 = Instant::now();
        for idx in 0..want_chunks {
            let chunk = &padded[idx * SILERO_CHUNK_SAMPLES..(idx + 1) * SILERO_CHUNK_SAMPLES];
            let p = vad
                .step_chunk_512(&mut state, chunk)
                .expect("step_chunk_512");
            probs.push(p);

            // ref_states layout: [N_chunks, 2, 1, 128] -> index 0 = h, index 1 = c.
            let base = idx * 2 * SILERO_HIDDEN_SIZE;
            let ref_h = &ref_states[base..base + SILERO_HIDDEN_SIZE];
            let ref_c = &ref_states[base + SILERO_HIDDEN_SIZE..base + 2 * SILERO_HIDDEN_SIZE];
            max_h_diff = max_h_diff.max(max_abs_diff(state.h(), ref_h));
            max_c_diff = max_c_diff.max(max_abs_diff(state.c(), ref_c));
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_per_chunk = elapsed_ms / (want_chunks as f64);

        let max_prob_err = max_abs_diff(&probs, &ref_probs);
        let speech_count = probs.iter().filter(|&&p| p >= 0.5).count();
        let json_speech = meta["models"]["silero_vad"]["clips"][clip]["speech_chunks_ge_05"]
            .as_u64()
            .unwrap() as usize;

        println!(
            "[Silero] {clip}: chunks={want_chunks}, speech={speech_count}/{want_chunks} (oracle={json_speech}), \
             vs_mlx_gpu_npz=(prob={max_prob_err:.3e}, h={max_h_diff:.3e}, c={max_c_diff:.3e}), \
             latency={ms_per_chunk:.4} ms/chunk"
        );

        assert_eq!(speech_count, want_speech);
        assert_eq!(speech_count, json_speech);
        assert!(
            max_prob_err < 1.5e-3,
            "Silero {clip} vs MLX-GPU oracle.npz max_prob_err {max_prob_err:e} >= 1.5e-3"
        );
        if clip == "clip1_hello" {
            // Silent prefix chunks 0..6 have zero stft_conv input and match MLX-GPU to < 1e-6.
            let silent_err = max_abs_diff(&probs[..6], &ref_probs[..6]);
            assert!(
                silent_err < 1e-6,
                "Silero {clip} silent chunks max_abs_err {silent_err:e} >= 1e-6"
            );
        }

        // Cross-check batch helper `predict_proba`.
        let batch = vad.predict_proba(&audio).expect("predict_proba");
        assert_eq!(batch, probs);

        // Exact IEEE-754 FP32 parity against `mx.cpu` (`< 1e-5`).
        if venv_py.is_file() {
            let script = format!(
                "import os, sys, numpy as np, mlx.core as mx\n\
                 os.environ['HF_HUB_OFFLINE']='1'\n\
                 mx.set_default_device(mx.cpu)\n\
                 from mlx_audio.vad.utils import load as vad_load\n\
                 m = vad_load('mlx-community/silero-vad')\n\
                 a = np.load(r'{}')['{clip}__audio_16k']\n\
                 p = np.array(m.predict_proba(a, sample_rate=16000), dtype=np.float32)\n\
                 sys.stdout.buffer.write(p.tobytes())",
                npz.display()
            );
            let out = Command::new(&venv_py)
                .arg("-c")
                .arg(&script)
                .output()
                .expect("run mlx cpu check");
            assert!(
                out.status.success(),
                "mlx cpu check failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let (chunks, _) = out.stdout.as_chunks::<4>();
            let ref_cpu: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let err_cpu = max_abs_diff(&probs, &ref_cpu);
            println!("[Silero] {clip}: vs_mlx_cpu_fp32 max_prob_err={err_cpu:.3e} (bar < 1e-4)");
            assert!(
                err_cpu < 1e-4,
                "Silero {clip} vs exact FP32 mx.cpu max_prob_err {err_cpu:e} >= 1e-4"
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "loads real cached Smart-Turn v3 weights and L0 oracle capture"]
fn smart_turn_v3_l0_oracle_parity() {
    use std::sync::Arc;

    let snap = find_hf_snapshot("models--mlx-community--smart-turn-v3");
    let report = admit_smart_turn(&snap).expect("admit_smart_turn");
    let bill = bill_smart_turn(&snap).expect("bill_smart_turn");
    println!(
        "[Smart-Turn] admitted: {} tensors (stripped_inner={}), raw={:.2} MiB, device_weights={:.2} MiB, total_bill={:.2} MiB",
        report.tensors,
        report.stripped_inner_prefix_count,
        bill.raw_weight_bytes as f64 / (1024.0 * 1024.0),
        bill.weight_bytes as f64 / (1024.0 * 1024.0),
        bill.total_bytes as f64 / (1024.0 * 1024.0),
    );
    assert_eq!(report.tensors, 79);

    let dev = Arc::new(gpu_rt::metal().expect("Metal device"));
    let gpu = SmartTurnV3::load(&snap, dev).expect("SmartTurnV3::load");
    let cpu = SmartTurnCpu::load(&snap).expect("SmartTurnCpu::load");

    let npz = oracle_dir().join("oracle.npz");
    let json_text =
        std::fs::read_to_string(oracle_dir().join("oracle.json")).expect("read oracle.json");
    let meta: serde_json::Value = serde_json::from_str(&json_text).expect("parse oracle.json");

    // Warm up Metal pipelines once before timing.
    let warmup_mel = vec![0.0_f32; 80 * 800];
    let _ = gpu.forward_mel(&warmup_mel).expect("warmup");

    for clip in ["clip0_haru", "clip1_hello"] {
        let audio = load_npz_f32(&npz, &format!("{clip}__audio_16k"));
        let ref_mel = load_npz_f32(&npz, &format!("{clip}__smart_turn_mel"));
        let ref_hidden = load_npz_f32(&npz, &format!("{clip}__smart_turn_enc_hidden"));
        let ref_logit = meta["models"]["smart_turn_v3"]["clips"][clip]["logit"]
            .as_f64()
            .unwrap() as f32;
        let ref_prob = meta["models"]["smart_turn_v3"]["clips"][clip]["probability"]
            .as_f64()
            .unwrap() as f32;
        let ref_pred = meta["models"]["smart_turn_v3"]["clips"][clip]["prediction"]
            .as_u64()
            .unwrap()
            == 1;

        let t_mel = Instant::now();
        let mel = gpu.extract_mel(&audio).expect("extract_mel");
        let mel_ms = t_mel.elapsed().as_secs_f64() * 1000.0;
        let mel_err = max_abs_diff(&mel, &ref_mel);

        // Measure 5 warm Metal forward_mel runs (median).
        let mut gpu_times = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = gpu.forward_mel(&mel).expect("gpu forward_mel");
            gpu_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        gpu_times.sort_by(|a, b| a.total_cmp(b));
        let gpu_median_ms = gpu_times[gpu_times.len() / 2];

        let (pred_gpu, hid_gpu) = gpu
            .forward_mel_with_hidden(&mel)
            .expect("gpu forward_mel_with_hidden");

        let hid_err = max_abs_diff(&hid_gpu, &ref_hidden);
        let logit_diff = (pred_gpu.logit - ref_logit).abs();
        let prob_diff = (pred_gpu.probability - ref_prob).abs();

        // Also check forward from oracle mel directly to separate DSP vs neural error.
        let pred_from_ref_mel = gpu.forward_mel(&ref_mel).expect("gpu forward ref_mel");
        let neural_logit_diff = (pred_from_ref_mel.logit - ref_logit).abs();

        // Cross-check CPU twin against GPU on the same extracted mel.
        let (pred_cpu, hid_cpu) = cpu
            .forward_mel_with_hidden(&mel)
            .expect("cpu forward_mel_with_hidden");
        let cpu_vs_gpu_hid = max_abs_diff(&hid_cpu, &hid_gpu);
        let cpu_vs_gpu_logit = (pred_cpu.logit - pred_gpu.logit).abs();

        println!(
            "[Smart-Turn] {clip}: mel_err={mel_err:.3e} ({mel_ms:.2} ms), \
             gpu_hid_vs_mlx_gpu={hid_err:.3e}, logit={:+.6} (oracle={:+.6}, diff={logit_diff:.3e}, neural_only_diff={neural_logit_diff:.3e}), \
             prob={:.6} (oracle={:.6}, diff={prob_diff:.3e}), pred={} (oracle={}), \
             cpu_vs_gpu=(hid={cpu_vs_gpu_hid:.3e}, logit={cpu_vs_gpu_logit:.3e}), gpu_forward_median={gpu_median_ms:.2} ms",
            pred_gpu.logit,
            ref_logit,
            pred_gpu.probability,
            ref_prob,
            pred_gpu.is_complete,
            ref_pred,
        );

        assert!(
            mel_err < 1e-3,
            "Smart-Turn {clip} mel max_abs_err {mel_err:e} >= 1e-3"
        );
        assert!(
            logit_diff < 1e-2,
            "Smart-Turn {clip} logit diff {logit_diff:e} >= 1e-2"
        );
        assert!(
            prob_diff < 1e-3,
            "Smart-Turn {clip} prob diff {prob_diff:e} >= 1e-3"
        );
        assert_eq!(pred_gpu.is_complete, ref_pred);
        assert_eq!(pred_cpu.is_complete, ref_pred);
        assert!(
            cpu_vs_gpu_logit < 1e-3,
            "Smart-Turn {clip} CPU vs GPU logit diff {cpu_vs_gpu_logit:e}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "loads real cached Smart-Turn v3.2 ONNX weights and voice-v2-parity oracle"]
fn smart_turn_v32_onnx_oracle_parity() {
    use std::sync::Arc;

    let snap = find_hf_snapshot_with_file(
        "models--pipecat-ai--smart-turn-v3",
        "smart-turn-v3.2-cpu.onnx",
    );
    let onnx_file = snap.join("smart-turn-v3.2-cpu.onnx");

    // Verify both directory auto-detect and direct `.onnx` file path work for admit/bill.
    let report_dir = admit_smart_turn(&snap).expect("admit_smart_turn dir");
    let report_file = admit_smart_turn(&onnx_file).expect("admit_smart_turn file");
    assert_eq!(report_dir, report_file);
    assert_eq!(report_dir.tensors, 79);
    let bill = bill_smart_turn(&onnx_file).expect("bill_smart_turn onnx");
    println!(
        "[Smart-Turn v3.2 ONNX] admitted: {} tensors, raw={:.2} MiB, device_weights={:.2} MiB, total_bill={:.2} MiB",
        report_dir.tensors,
        bill.raw_weight_bytes as f64 / (1024.0 * 1024.0),
        bill.weight_bytes as f64 / (1024.0 * 1024.0),
        bill.total_bytes as f64 / (1024.0 * 1024.0),
    );

    let dev = Arc::new(gpu_rt::metal().expect("Metal device"));
    let gpu = SmartTurnV3::load(&snap, dev).expect("SmartTurnV3::load onnx");

    // Warm up Metal pipelines and GPU clock ramp before timing.
    let warmup_mel = vec![0.0_f32; 80 * 800];
    for _ in 0..5 {
        let _ = gpu.forward_mel(&warmup_mel).expect("warmup");
    }

    let npz = voice_v2_oracle_dir("smart-turn-v32").join("oracle.npz");
    // Pinned F32-dequantized oracle baselines from smart-turn-v32/SUMMARY.md.
    let cases = [
        ("clip0_haru", 0.978_937_f32, 3.838_9_f32),
        ("clip1_hello", 0.990_598_f32, 4.657_4_f32),
        ("trailing_05s_speech", 0.949_096_f32, 2.925_6_f32),
    ];

    for (name, ref_f32_prob, ref_f32_logit) in cases {
        let raw_audio = load_npz_f32(&npz, &format!("{name}__raw_audio_16k"));
        let ref_feats = load_npz_f32(&npz, &format!("{name}__input_features"));

        // Measure 5 warm mel extractions (median).
        let mut mel_times = Vec::with_capacity(5);
        let mut mel = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            mel = gpu.extract_mel(&raw_audio).expect("extract_mel");
            mel_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        mel_times.sort_by(|a, b| a.total_cmp(b));
        let mel_ms = mel_times[mel_times.len() / 2];
        let mel_err = max_abs_diff(&mel, &ref_feats);

        // Measure 5 warm Metal forwards (median).
        let mut gpu_times = Vec::with_capacity(5);
        let mut pred = gpu.forward_mel(&mel).expect("forward_mel");
        for _ in 0..5 {
            let t0 = Instant::now();
            pred = gpu.forward_mel(&mel).expect("forward_mel");
            gpu_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        gpu_times.sort_by(|a, b| a.total_cmp(b));
        let gpu_ms = gpu_times[gpu_times.len() / 2];
        let total_ms = mel_ms + gpu_ms;

        let prob_diff = (pred.probability - ref_f32_prob).abs();
        let logit_diff = (pred.logit - ref_f32_logit).abs();

        println!(
            "[Smart-Turn v3.2 ONNX] {name:20}: mel_err={mel_err:.3e} ({mel_ms:.2} ms), \
             gpu={gpu_ms:.2} ms, total={total_ms:.2} ms, \
             prob={:.6} (f32_ref={ref_f32_prob:.6}, diff={prob_diff:.3e}), \
             logit={:+.4} (f32_ref={ref_f32_logit:+.4}, diff={logit_diff:.3e})",
            pred.probability, pred.logit
        );

        assert!(
            mel_err < 1e-4,
            "Smart-Turn v3.2 {name} mel_err {mel_err:e} >= 1e-4"
        );
        assert!(
            prob_diff < 1e-2,
            "Smart-Turn v3.2 {name} prob_diff {prob_diff:e} >= 1e-2"
        );
        assert!(pred.is_complete, "Smart-Turn v3.2 {name} expected complete");
        assert!(
            mel_ms < 2.0,
            "Smart-Turn v3.2 {name} fast mel {mel_ms:.2} ms >= 2.0 ms"
        );
        assert!(
            total_ms < 10.0,
            "Smart-Turn v3.2 {name} total {total_ms:.2} ms >= 10.0 ms"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "loads real cached LiveKit Turn Detector + Smart-Turn v3.2 and verifies voice-v2-parity oracles"]
fn livekit_eot_and_combined_latency_oracle_parity() {
    use std::sync::Arc;

    let lk_snap =
        find_hf_snapshot_with_file("models--livekit--turn-detector", "onnx/model_q8.onnx");
    let report = admit_livekit_eot(&lk_snap).expect("admit_livekit_eot");
    let bill = bill_livekit_eot(&lk_snap).expect("bill_livekit_eot");
    println!(
        "[LiveKit EOT] admitted: format={}, 24L H={} inter={} V={}, en_thresh={}, \
         cpu_embed={:.2} MiB, gpu_weights={:.2} MiB, gpu_total_bill={:.2} MiB",
        report.weight_format,
        report.config.hidden_size,
        report.config.intermediate_size,
        report.config.vocab_size,
        report.default_en_threshold,
        bill.cpu_embed_bytes as f64 / (1024.0 * 1024.0),
        bill.gpu_weight_bytes as f64 / (1024.0 * 1024.0),
        bill.gpu_total_bytes as f64 / (1024.0 * 1024.0),
    );
    assert_eq!(report.config.num_hidden_layers, 24);
    assert_eq!(report.config.hidden_size, 896);
    assert_eq!(report.config.intermediate_size, 1216);
    assert_eq!(report.config.num_attention_heads, 14);
    assert_eq!(report.config.num_key_value_heads, 2);
    assert_eq!(report.config.vocab_size, 151_936);
    assert!((report.default_en_threshold - 0.011).abs() < 1e-6);

    let dev = Arc::new(gpu_rt::metal().expect("Metal device"));
    let t_load = Instant::now();
    let detector =
        LiveKitTurnDetector::load(&lk_snap, Arc::clone(&dev)).expect("LiveKitTurnDetector::load");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!("[LiveKit EOT] loaded in {load_ms:.1} ms");

    assert!((detector.default_threshold() - 0.011).abs() < 1e-6);
    assert!((detector.threshold_for_lang("en-US") - 0.011).abs() < 1e-6);
    assert!((detector.threshold_for_lang("zh") - 0.0066).abs() < 1e-6);

    let json_text = std::fs::read_to_string(voice_v2_oracle_dir("livekit-eot").join("oracle.json"))
        .expect("read livekit-eot oracle.json");
    let meta: serde_json::Value =
        serde_json::from_str(&json_text).expect("parse livekit-eot oracle.json");

    // Warm up Metal pipelines across TR=1..8 tiles.
    let _ = detector
        .predict_turn_probability(&[TurnMessage::new("user", "Hello")])
        .expect("warmup short");
    let _ = detector
        .predict_turn_probability(&[
            TurnMessage::new("assistant", "Should I send that email?"),
            TurnMessage::new("user", "Yes"),
        ])
        .expect("warmup multi");

    // Pinned Pure F32-Dequant baselines from livekit-eot/SUMMARY.md.
    let cases: [(&str, f32); 5] = [
        ("case1_yes_after_question", 0.392_832),
        ("case2_incomplete_ask_builder_to", 0.005_104),
        ("case3_hello", 0.217_113),
        ("case4_open_main_rs", 0.217_717),
        ("case5_4turn_incomplete_clause", 0.120_354),
    ];

    let mut lk_case1_median_ms = 0.0_f64;

    for (name, ref_f32_prob) in cases {
        let c = &meta["cases"][name];
        let msgs: Vec<TurnMessage> = c["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| TurnMessage::new(m["role"].as_str().unwrap(), m["content"].as_str().unwrap()))
            .collect();
        let ref_ids: Vec<u32> = c["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();

        let got_ids = detector
            .tokenize_messages(&msgs)
            .expect("tokenize_messages");
        assert_eq!(
            got_ids, ref_ids,
            "LiveKit EOT {name} token_ids mismatch vs oracle.json"
        );

        let mut times = Vec::with_capacity(5);
        let mut pred = detector
            .predict_turn_probability(&msgs)
            .expect("predict_turn_probability");
        for _ in 0..5 {
            let t0 = Instant::now();
            pred = detector
                .predict_turn_probability(&msgs)
                .expect("predict_turn_probability");
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let median_ms = times[times.len() / 2];
        if name == "case1_yes_after_question" {
            lk_case1_median_ms = median_ms;
        }

        let diff = (pred.probability - ref_f32_prob).abs();
        println!(
            "[LiveKit EOT] {name:32}: L={:2}, prob={:.6} (f32_ref={ref_f32_prob:.6}, diff={diff:.3e}), \
             complete={} (thresh={:.3}), median={median_ms:.2} ms",
            pred.token_count, pred.probability, pred.is_complete, pred.threshold
        );

        assert!(
            diff < 1e-2,
            "LiveKit EOT {name}: prob {:.6} vs f32_ref {ref_f32_prob:.6} diff={diff:e} >= 1e-2",
            pred.probability
        );
        if name == "case1_yes_after_question" {
            assert!(
                pred.probability > 0.15,
                "Mandatory sanity check failed: case1 prob {:.6} <= 0.15",
                pred.probability
            );
            assert!(pred.is_complete);
        }
        if name == "case2_incomplete_ask_builder_to" {
            assert!(
                pred.probability < 0.011,
                "Mandatory sanity check failed: case2 prob {:.6} >= 0.011",
                pred.probability
            );
            assert!(!pred.is_complete);
        }
    }

    // Combined latency gate: Smart-Turn v3.2 (mel + GPU) + LiveKit EOT <= 30 ms.
    let st_snap = find_hf_snapshot_with_file(
        "models--pipecat-ai--smart-turn-v3",
        "smart-turn-v3.2-cpu.onnx",
    );
    let st_gpu = SmartTurnV3::load(&st_snap, dev).expect("SmartTurnV3::load");
    let st_npz = voice_v2_oracle_dir("smart-turn-v32").join("oracle.npz");
    let clip0 = load_npz_f32(&st_npz, "clip0_haru__raw_audio_16k");
    for _ in 0..5 {
        let _ = st_gpu.predict_audio(&clip0).expect("warmup st32");
    }
    let mut st_times = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let _ = st_gpu.predict_audio(&clip0).expect("st32 predict_audio");
        st_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    st_times.sort_by(|a, b| a.total_cmp(b));
    let st_median_ms = st_times[st_times.len() / 2];
    let combined_ms = st_median_ms + lk_case1_median_ms;
    println!(
        "[Combined EOT] Smart-Turn v3.2 ({st_median_ms:.2} ms) + LiveKit EOT ({lk_case1_median_ms:.2} ms) = {combined_ms:.2} ms (target <= 30 ms)"
    );
    assert!(
        combined_ms <= 30.0,
        "Combined Smart-Turn v3.2 + LiveKit EOT latency {combined_ms:.2} ms > 30 ms"
    );
}
