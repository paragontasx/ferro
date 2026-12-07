//! Real-pack L0 oracle parity tests for Parakeet-TDT-0.6B-v2 and Parakeet-TDT-0.6B-v3 (`#[ignore]`
//! so `./check.sh` never loads real weights).
//!
//! Run explicitly with:
//! `CARGO_NET_OFFLINE=true HF_HUB_OFFLINE=1 cargo test --release --offline -p speech-conformer -- --ignored --nocapture --test-threads=1`

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use speech_conformer::{
    AdmitStatus, MelFeatures, ParakeetBillParams, ParakeetTdtEngine, Script, TokenScriptMask,
    admit_dir, bill_dir, char_script,
};

fn snapshot_dir_for(repo_dir: &str) -> PathBuf {
    let home = std::env::var("HOME").expect("HOME set");
    let base = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(repo_dir)
        .join("snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&base)
        .unwrap_or_else(|e| panic!("read snapshots dir {}: {e}", base.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();
    entries
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("at least one cached snapshot under {}", base.display()))
}

fn snapshot_dir() -> PathBuf {
    snapshot_dir_for("models--mlx-community--parakeet-tdt-0.6b-v2")
}

fn snapshot_dir_v3() -> PathBuf {
    snapshot_dir_for("models--mlx-community--parakeet-tdt-0.6b-v3")
}

fn oracle_dir() -> PathBuf {
    let home = std::env::var("HOME").expect("HOME set");
    PathBuf::from(home).join("hive-exl3-data/captures/live-ear-v1")
}

fn oracle_dir_v3() -> PathBuf {
    let home = std::env::var("HOME").expect("HOME set");
    PathBuf::from(home).join("hive-exl3-data/captures/voice-v2-parity/parakeet-v3")
}

/// Extracts a single `.npy` entry from a compressed `.npz` archive via system `unzip -p` and
/// parses its float32 payload in pure Rust.
fn read_npz_f32(npz_path: &Path, key: &str) -> (Vec<usize>, Vec<f32>) {
    let entry_name = format!("{key}.npy");
    let out = Command::new("unzip")
        .args(["-p", npz_path.to_str().unwrap(), &entry_name])
        .output()
        .expect("run unzip -p");
    assert!(
        out.status.success(),
        "unzip -p {} {} failed: {}",
        npz_path.display(),
        entry_name,
        String::from_utf8_lossy(&out.stderr)
    );
    parse_npy_f32(&out.stdout)
}

fn parse_npy_f32(bytes: &[u8]) -> (Vec<usize>, Vec<f32>) {
    assert!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "invalid npy magic"
    );
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        ),
        other => panic!("unsupported npy version {other}"),
    };
    let hdr = std::str::from_utf8(&bytes[hdr_start..hdr_start + hdr_len]).expect("utf8 npy header");
    assert!(
        hdr.contains("'<f4'") || hdr.contains("\"<f4\""),
        "expected float32 npy array, header was: {hdr}"
    );
    let fortran_order =
        hdr.contains("'fortran_order': True") || hdr.contains("\"fortran_order\": True");
    let shape_marker = "'shape': (";
    let s0 = hdr.find(shape_marker).expect("shape in npy header") + shape_marker.len();
    let s1 = hdr[s0..].find(')').expect("closing paren in shape") + s0;
    let shape: Vec<usize> = hdr[s0..s1]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("parse shape dim"))
        .collect();
    let data = &bytes[hdr_start + hdr_len..];
    let expected_elems: usize = shape.iter().product();
    assert_eq!(data.len(), expected_elems * 4, "npy payload byte length");
    let raw_vals: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    if !fortran_order || shape.len() <= 1 {
        return (shape, raw_vals);
    }
    // Convert Fortran (column-major) payload to C (row-major) order.
    let mut c_vals = vec![0.0_f32; expected_elems];
    let ndim = shape.len();
    let mut c_strides = vec![1usize; ndim];
    for d in (0..ndim - 1).rev() {
        c_strides[d] = c_strides[d + 1] * shape[d + 1];
    }
    let mut f_strides = vec![1usize; ndim];
    for d in 1..ndim {
        f_strides[d] = f_strides[d - 1] * shape[d - 1];
    }
    for (c_idx, dst) in c_vals.iter_mut().enumerate() {
        let mut rem = c_idx;
        let mut f_idx = 0usize;
        for d in 0..ndim {
            let coord = rem / c_strides[d];
            rem %= c_strides[d];
            f_idx += coord * f_strides[d];
        }
        *dst = raw_vals[f_idx];
    }
    (shape, c_vals)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = f64::from(g) - f64::from(w);
        diff_sq += d * d;
        ref_sq += f64::from(w) * f64::from(w);
    }
    (diff_sq / ref_sq.max(1e-12)).sqrt()
}

#[derive(Deserialize)]
struct OracleJson {
    models: OracleModels,
}

#[derive(Deserialize)]
struct OracleModels {
    parakeet_tdt_06b_v2: OracleParakeet,
}

#[derive(Deserialize)]
struct OracleParakeet {
    clips: BTreeMap<String, OracleParakeetClip>,
}

#[derive(Deserialize)]
struct OracleParakeetClip {
    mel_shape: Vec<usize>,
    enc_shape: Vec<usize>,
    enc_len: usize,
    token_ids: Vec<usize>,
    text: String,
}

#[test]
#[ignore]
fn real_pack_l0_oracle_parity() {
    let snap = snapshot_dir();
    let odir = oracle_dir();
    let oracle_json_path = odir.join("oracle.json");
    let oracle_npz_path = odir.join("oracle.npz");
    assert!(snap.exists(), "snapshot missing: {}", snap.display());
    assert!(oracle_json_path.exists(), "oracle.json missing");
    assert!(oracle_npz_path.exists(), "oracle.npz missing");

    // 1. Header-only admission & bill
    let report = admit_dir(&snap).expect("admit_dir");
    assert_eq!(
        report.status,
        AdmitStatus::Admitted,
        "admission failed: {:?}",
        report.reasons
    );
    assert_eq!(report.tensor_count, 697);
    let (_, bill) = bill_dir(&snap, ParakeetBillParams::default()).expect("bill_dir");
    println!(
        "[Parakeet] ADMITTED: {} tensors, disk={:.2} MiB, raw_bf16={:.3} GiB, device_weights={:.3} GiB ({} bufs), host_weights={:.2} MiB, scratch={:.2} MiB, total={:.3} GiB",
        report.tensor_count,
        bill.disk_bytes as f64 / (1024.0 * 1024.0),
        bill.raw_bf16_weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        bill.device_weights_gib(),
        bill.device_weight_buffers,
        bill.host_weights_bytes as f64 / (1024.0 * 1024.0),
        bill.scratch_bytes as f64 / (1024.0 * 1024.0),
        bill.total_gib(),
    );

    // 2. Load BF16 engine on Metal
    let t_load = Instant::now();
    let dev = Arc::new(gpu_rt::metal().expect("MetalBackend"));
    let engine = ParakeetTdtEngine::load_bf16(&snap, dev).expect("load_bf16");
    println!(
        "[Parakeet] Loaded BF16 engine in {:.2} s",
        t_load.elapsed().as_secs_f64()
    );

    let oracle: OracleJson =
        serde_json::from_slice(&std::fs::read(&oracle_json_path).unwrap()).unwrap();

    for clip_id in ["clip0_haru", "clip1_hello"] {
        let clip_meta = &oracle.models.parakeet_tdt_06b_v2.clips[clip_id];
        let (_, audio_16k) = read_npz_f32(&oracle_npz_path, &format!("{clip_id}__audio_16k"));
        let (want_mel_shape, want_mel_f32) = read_npz_f32(
            &oracle_npz_path,
            &format!("{clip_id}__parakeet_mel_f32_audio"),
        );
        let (_, want_mel_bf16) =
            read_npz_f32(&oracle_npz_path, &format!("{clip_id}__parakeet_mel"));
        let (want_enc_shape, want_enc) =
            read_npz_f32(&oracle_npz_path, &format!("{clip_id}__parakeet_enc_out"));

        // Mel parity (F32 audio path)
        let mel = engine.extract_mel(&audio_16k).expect("extract_mel");
        assert_eq!(want_mel_shape, clip_meta.mel_shape);
        assert_eq!(mel.n_frames, clip_meta.mel_shape[1]);
        assert_eq!(mel.n_mels, clip_meta.mel_shape[2]);
        let mel_max_abs = max_abs_diff(&mel.data, &want_mel_f32);
        let mel_rel_rms = rel_rms(&mel.data, &want_mel_f32);

        // Encoder parity given exact oracle BF16-audio mel (isolates encoder vs oracle enc_out)
        let oracle_mel_feat = MelFeatures {
            n_frames: clip_meta.mel_shape[1],
            n_mels: clip_meta.mel_shape[2],
            data: want_mel_bf16,
        };
        let (got_enc_oracle_mel, t_enc) = engine.encode_mel(&oracle_mel_feat).expect("encode_mel");
        assert_eq!(t_enc, clip_meta.enc_len);
        assert_eq!(want_enc_shape, clip_meta.enc_shape);
        let enc_max_abs = max_abs_diff(&got_enc_oracle_mel, &want_enc);
        let enc_rel_rms = rel_rms(&got_enc_oracle_mel, &want_enc);

        // Also check encoder output from our clean F32 mel
        let (got_enc_f32_mel, _) = engine.encode_mel(&mel).expect("encode_mel f32");
        let enc_f32_max_abs = max_abs_diff(&got_enc_f32_mel, &want_enc);
        let enc_f32_rel_rms = rel_rms(&got_enc_f32_mel, &want_enc);

        // End-to-end transcription (warm timing breakdown on second run)
        let _warmup = engine.transcribe_16k(&audio_16k).expect("warmup");
        let t0 = Instant::now();
        let mel_w = engine.extract_mel(&audio_16k).expect("extract_mel");
        let mel_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let _enc_w = engine.encode_mel(&mel_w).expect("encode_mel warm");
        let enc_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let t2 = Instant::now();
        let res = engine.transcribe_mel(&mel_w).expect("transcribe_mel");
        let enc_plus_tdt_ms = t2.elapsed().as_secs_f64() * 1000.0;
        let tdt_ms = (enc_plus_tdt_ms - enc_ms).max(0.0);
        let elapsed_ms = mel_ms + enc_plus_tdt_ms;

        println!(
            "[Parakeet] {clip_id}: mel_max_abs={mel_max_abs:.4e} (rel_rms={mel_rel_rms:.4e}), enc(oracle_mel)=[{t_enc}, 1024] rel_rms={enc_rel_rms:.4e} (max_abs={enc_max_abs:.4e}), enc(f32_mel) rel_rms={enc_f32_rel_rms:.4e} (max_abs={enc_f32_max_abs:.4e}), warm={elapsed_ms:.2} ms (mel={mel_ms:.2}, enc={enc_ms:.2}, tdt~={tdt_ms:.2})"
        );
        println!(
            "[Parakeet] {clip_id} text ({} tokens): {:?}",
            res.token_ids.len(),
            res.text
        );
        println!(
            "[Parakeet] {clip_id} token_ids match: {} (got {:?} vs want {:?})",
            res.token_ids == clip_meta.token_ids,
            res.token_ids.len(),
            clip_meta.token_ids.len()
        );

        assert!(
            mel_max_abs < 1e-3,
            "{clip_id}: mel max_abs {mel_max_abs} >= 1e-3"
        );
        assert!(
            enc_rel_rms < 2e-2,
            "{clip_id}: encoder rel_rms {enc_rel_rms} >= 2e-2"
        );
        assert_eq!(
            res.token_ids, clip_meta.token_ids,
            "{clip_id}: v2 token_ids mismatch"
        );
        assert_eq!(res.text, clip_meta.text, "{clip_id}: transcript mismatch");
    }
}

#[derive(Deserialize)]
struct OracleV3Json {
    vocab_size: usize,
    blank_id: usize,
    joint_output_dim: usize,
    clips: BTreeMap<String, OracleV3Clip>,
}

#[derive(Deserialize)]
struct OracleV3Clip {
    mel_shape: Vec<usize>,
    enc_shape: Vec<usize>,
    enc_len: usize,
    text_f32mel: String,
    token_ids_f32mel: Vec<usize>,
}

#[test]
#[ignore]
fn real_pack_parakeet_v3_oracle_parity() {
    let snap = snapshot_dir_v3();
    let odir = oracle_dir_v3();
    let oracle_json_path = odir.join("oracle.json");
    let oracle_npz_path = odir.join("oracle.npz");
    assert!(snap.exists(), "v3 snapshot missing: {}", snap.display());
    assert!(oracle_json_path.exists(), "v3 oracle.json missing");
    assert!(oracle_npz_path.exists(), "v3 oracle.npz missing");

    let oracle: OracleV3Json =
        serde_json::from_slice(&std::fs::read(&oracle_json_path).unwrap()).unwrap();
    assert_eq!(oracle.vocab_size, 8192);
    assert_eq!(oracle.blank_id, 8192);
    assert_eq!(oracle.joint_output_dim, 8198);

    // 1. Header-only admission & bill
    let report = admit_dir(&snap).expect("admit_dir v3");
    assert_eq!(
        report.status,
        AdmitStatus::Admitted,
        "v3 admission failed: {:?}",
        report.reasons
    );
    assert_eq!(report.tensor_count, 697);
    assert_eq!(report.config.vocab_size(), 8192);
    assert_eq!(report.config.blank_id(), 8192);
    assert_eq!(report.config.embed_rows(), 8193);
    assert_eq!(report.config.joint_output_dim(), 8198);

    let (_, bill) = bill_dir(&snap, ParakeetBillParams::default()).expect("bill_dir v3");
    println!(
        "[Parakeet-v3] ADMITTED: {} tensors, vocab={}, joint_out={}, disk={:.2} MiB, raw_bf16={:.3} GiB, device_weights={:.3} GiB ({} bufs), host_weights={:.2} MiB, scratch={:.2} MiB, total={:.3} GiB",
        report.tensor_count,
        report.config.vocab_size(),
        report.config.joint_output_dim(),
        bill.disk_bytes as f64 / (1024.0 * 1024.0),
        bill.raw_bf16_weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        bill.device_weights_gib(),
        bill.device_weight_buffers,
        bill.host_weights_bytes as f64 / (1024.0 * 1024.0),
        bill.scratch_bytes as f64 / (1024.0 * 1024.0),
        bill.total_gib(),
    );

    // 2. Load BF16 engine on Metal
    let t_load = Instant::now();
    let dev = Arc::new(gpu_rt::metal().expect("MetalBackend"));
    let engine = ParakeetTdtEngine::load_bf16(&snap, dev).expect("load_bf16 v3");
    println!(
        "[Parakeet-v3] Loaded BF16 engine in {:.2} s",
        t_load.elapsed().as_secs_f64()
    );

    for (clip_id, want_tokens) in [("clip0_haru", 37usize), ("clip1_hello", 10usize)] {
        let clip_meta = &oracle.clips[clip_id];
        assert_eq!(clip_meta.token_ids_f32mel.len(), want_tokens);

        let (_, audio_16k) = read_npz_f32(&oracle_npz_path, &format!("{clip_id}__audio_16k"));
        let (want_mel_shape, want_mel_f32) =
            read_npz_f32(&oracle_npz_path, &format!("{clip_id}__mel_f32"));
        let (_, want_mel_bf16) = read_npz_f32(&oracle_npz_path, &format!("{clip_id}__mel_bf16"));
        let (want_enc_shape, want_enc) =
            read_npz_f32(&oracle_npz_path, &format!("{clip_id}__enc_out"));
        let (_, want_enc_bf16) =
            read_npz_f32(&oracle_npz_path, &format!("{clip_id}__enc_out_bf16audio"));

        // Mel parity (F32 audio path)
        let mel = engine.extract_mel(&audio_16k).expect("extract_mel");
        assert_eq!(want_mel_shape, clip_meta.mel_shape);
        assert_eq!(mel.n_frames, clip_meta.mel_shape[1]);
        assert_eq!(mel.n_mels, clip_meta.mel_shape[2]);
        let mel_max_abs = max_abs_diff(&mel.data, &want_mel_f32);
        let mel_rel_rms = rel_rms(&mel.data, &want_mel_f32);

        // Encoder parity (F32 mel -> enc_out AND oracle BF16-audio mel -> enc_out_bf16audio)
        let (got_enc_f32_mel, t_enc) = engine.encode_mel(&mel).expect("encode_mel f32");
        assert_eq!(t_enc, clip_meta.enc_len);
        assert_eq!(want_enc_shape, clip_meta.enc_shape);
        let enc_f32_max_abs = max_abs_diff(&got_enc_f32_mel, &want_enc);
        let enc_f32_rel_rms = rel_rms(&got_enc_f32_mel, &want_enc);

        let oracle_mel_bf16 = MelFeatures {
            n_frames: clip_meta.mel_shape[1],
            n_mels: clip_meta.mel_shape[2],
            data: want_mel_bf16,
        };
        let (got_enc_bf16_mel, _) = engine
            .encode_mel(&oracle_mel_bf16)
            .expect("encode_mel bf16");
        let enc_bf16_max_abs = max_abs_diff(&got_enc_bf16_mel, &want_enc_bf16);
        let enc_bf16_rel_rms = rel_rms(&got_enc_bf16_mel, &want_enc_bf16);

        // End-to-end transcription (warm timing breakdown on second run)
        let _warmup = engine.transcribe_16k(&audio_16k).expect("warmup v3");
        let t0 = Instant::now();
        let mel_w = engine.extract_mel(&audio_16k).expect("extract_mel");
        let mel_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let _enc_w = engine.encode_mel(&mel_w).expect("encode_mel warm");
        let enc_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let t2 = Instant::now();
        let res = engine.transcribe_mel(&mel_w).expect("transcribe_mel v3");
        let enc_plus_tdt_ms = t2.elapsed().as_secs_f64() * 1000.0;
        let tdt_ms = (enc_plus_tdt_ms - enc_ms).max(0.0);
        let elapsed_ms = mel_ms + enc_plus_tdt_ms;

        println!(
            "[Parakeet-v3] {clip_id}: mel_max_abs={mel_max_abs:.4e} (rel_rms={mel_rel_rms:.4e}), enc(f32_mel)=[{t_enc}, 1024] rel_rms={enc_f32_rel_rms:.4e} (max_abs={enc_f32_max_abs:.4e}), enc(bf16_mel) rel_rms={enc_bf16_rel_rms:.4e} (max_abs={enc_bf16_max_abs:.4e}), warm={elapsed_ms:.2} ms (mel={mel_ms:.2}, enc={enc_ms:.2}, tdt~={tdt_ms:.2})"
        );
        println!(
            "[Parakeet-v3] {clip_id} text ({} tokens): {:?}",
            res.token_ids.len(),
            res.text
        );
        println!(
            "[Parakeet-v3] {clip_id} token_ids match: {} (got {} vs want {})",
            res.token_ids == clip_meta.token_ids_f32mel,
            res.token_ids.len(),
            clip_meta.token_ids_f32mel.len()
        );

        assert!(
            mel_max_abs < 1e-3,
            "{clip_id}: v3 mel max_abs {mel_max_abs} >= 1e-3"
        );
        assert!(
            enc_f32_rel_rms < 2e-2,
            "{clip_id}: v3 encoder(f32_mel) rel_rms {enc_f32_rel_rms} >= 2e-2"
        );
        assert!(
            enc_bf16_rel_rms < 2e-2,
            "{clip_id}: v3 encoder(bf16_mel) rel_rms {enc_bf16_rel_rms} >= 2e-2"
        );
        assert_eq!(
            res.token_ids, clip_meta.token_ids_f32mel,
            "{clip_id}: v3 token_ids mismatch"
        );
        assert_eq!(
            res.text, clip_meta.text_f32mel,
            "{clip_id}: v3 transcript mismatch"
        );
    }
}

fn read_pcm16_wav_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read wav {}: {e}", path.display()));
    assert!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let size = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let data_start = off + 8;
        let data_end = (data_start + size).min(bytes.len());
        if id == b"data" {
            let pcm = &bytes[data_start..data_end];
            return pcm
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(i16::from_le_bytes(*c)) / 32_768.0)
                .collect();
        }
        off = data_start + size + (size & 1);
    }
    panic!("wav {} missing data chunk", path.display());
}

fn synth_16k_via_macos_say(dir: &Path, stem: &str, voice: &str, text: &str) -> Vec<f32> {
    let aiff = dir.join(format!("{stem}.aiff"));
    let wav = dir.join(format!("{stem}.wav"));
    let say = Command::new("say")
        .args(["-v", voice, "-o", aiff.to_str().unwrap(), text])
        .output()
        .expect("run macOS say");
    assert!(
        say.status.success(),
        "say -v {voice} failed: {}",
        String::from_utf8_lossy(&say.stderr)
    );
    let conv = Command::new("afconvert")
        .args([
            "-f",
            "WAVE",
            "-d",
            "LEI16@16000",
            "-c",
            "1",
            aiff.to_str().unwrap(),
            wav.to_str().unwrap(),
        ])
        .output()
        .expect("run afconvert");
    assert!(
        conv.status.success(),
        "afconvert failed: {}",
        String::from_utf8_lossy(&conv.stderr)
    );
    read_pcm16_wav_f32(&wav)
}

fn has_script(text: &str, script: Script) -> bool {
    text.chars().any(|c| char_script(c) == Some(script))
}

#[test]
#[ignore]
fn real_pack_parakeet_v3_language_script_mask() {
    let snap = snapshot_dir_v3();
    let odir = oracle_dir_v3();
    let oracle_npz_path = odir.join("oracle.npz");
    assert!(snap.exists(), "v3 snapshot missing: {}", snap.display());
    assert!(oracle_npz_path.exists(), "v3 oracle.npz missing");

    let dev = Arc::new(gpu_rt::metal().expect("MetalBackend"));
    let engine = ParakeetTdtEngine::load_bf16(&snap, dev).expect("load_bf16 v3");

    // 1. Exact vocabulary mask counts on real 8192-token Parakeet v3 vocab.
    let mask_en_el = engine
        .build_language_mask(&["en", "el"])
        .expect("en+el mask");
    assert_eq!(mask_en_el.masked_count(), 1_161);
    assert!(mask_en_el.is_allowed(engine.config().blank_id()));
    let mask_en = engine.build_language_mask(&["en"]).expect("en mask");
    assert_eq!(mask_en.masked_count(), 1_161 + 559);
    assert!(engine.build_language_mask(&["en", "el", "ru"]).is_none());
    assert!(engine.build_language_mask(&[] as &[&str]).is_none());
    assert!(
        TokenScriptMask::from_languages(
            &engine.config().joint.vocabulary,
            engine.config().blank_id(),
            &["en-US", "el-GR"],
        )
        .as_ref()
            == Some(&mask_en_el)
    );

    // 2. Oracle clips produce identical tokens unmasked vs ["en", "el"], with negligible overhead.
    for clip_id in ["clip1_hello", "clip0_haru"] {
        let (_, audio_16k) = read_npz_f32(&oracle_npz_path, &format!("{clip_id}__audio_16k"));
        let warm_unmasked = engine.transcribe_16k(&audio_16k).expect("unmasked");
        let warm_masked = engine
            .transcribe_16k_with_mask(&audio_16k, Some(&mask_en_el))
            .expect("masked");
        assert_eq!(warm_unmasked.token_ids, warm_masked.token_ids);
        assert_eq!(warm_unmasked.text, warm_masked.text);

        let n_runs = 21usize;
        let mut t_unmasked = Vec::with_capacity(n_runs);
        let mut t_masked = Vec::with_capacity(n_runs);
        for _ in 0..n_runs {
            let t0 = Instant::now();
            let r0 = engine.transcribe_16k(&audio_16k).expect("unmasked run");
            t_unmasked.push(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            let r1 = engine
                .transcribe_16k_with_mask(&audio_16k, Some(&mask_en_el))
                .expect("masked run");
            t_masked.push(t1.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(r0.token_ids, r1.token_ids);
        }
        t_unmasked.sort_by(f64::total_cmp);
        t_masked.sort_by(f64::total_cmp);
        let med_unmasked = t_unmasked[n_runs / 2];
        let med_masked = t_masked[n_runs / 2];
        println!(
            "[Parakeet-v3 mask timing] {clip_id}: unmasked_med={med_unmasked:.2} ms, masked_med={med_masked:.2} ms, delta={:+.2} ms",
            med_masked - med_unmasked
        );
    }

    // 3. Acceptance checks: short English, Cyrillic-leaning speech forced to Latin, and Greek preserved.
    let tmp = tempfile::tempdir().expect("tempdir");

    let start_what_pcm = match std::env::var("PARAKEET_START_WHAT_WAV") {
        Ok(p) if !p.is_empty() => read_pcm16_wav_f32(Path::new(&p)),
        _ => synth_16k_via_macos_say(tmp.path(), "start_what", "Daniel", "Start what?"),
    };
    let stop_pcm = match std::env::var("PARAKEET_STOP_WAV") {
        Ok(p) if !p.is_empty() => read_pcm16_wav_f32(Path::new(&p)),
        _ => synth_16k_via_macos_say(tmp.path(), "stop", "Daniel", "Stop."),
    };
    let cyr_stop_pcm = synth_16k_via_macos_say(tmp.path(), "cyr_stop", "Milena", "Стоп.");
    let cyr_start_pcm = synth_16k_via_macos_say(tmp.path(), "cyr_start", "Milena", "Старт Вотс.");
    let greek_pcm =
        synth_16k_via_macos_say(tmp.path(), "greek", "Melina", "Καλημέρα, τι κάνεις σήμερα;");

    let res_start_what = engine
        .transcribe_16k_with_mask(&start_what_pcm, Some(&mask_en_el))
        .expect("start_what");
    let res_stop = engine
        .transcribe_16k_with_mask(&stop_pcm, Some(&mask_en_el))
        .expect("stop");
    println!(
        "[Parakeet-v3 mask] Start what? -> {:?}",
        res_start_what.text
    );
    println!("[Parakeet-v3 mask] Stop. -> {:?}", res_stop.text);
    assert!(has_script(&res_start_what.text, Script::Latin));
    assert!(!has_script(&res_start_what.text, Script::Cyrillic));
    assert!(has_script(&res_stop.text, Script::Latin));
    assert!(!has_script(&res_stop.text, Script::Cyrillic));

    // Cyrillic-leaning audio: unmasked produces Cyrillic; masked ["en", "el"] produces zero Cyrillic.
    for (label, pcm) in [("cyr_stop", &cyr_stop_pcm), ("cyr_start", &cyr_start_pcm)] {
        let unmasked = engine.transcribe_16k(pcm).expect("cyr unmasked");
        let masked = engine
            .transcribe_16k_with_mask(pcm, Some(&mask_en_el))
            .expect("cyr masked");
        println!(
            "[Parakeet-v3 mask] {label}: unmasked={:?} -> masked={:?}",
            unmasked.text, masked.text
        );
        assert!(
            has_script(&unmasked.text, Script::Cyrillic),
            "{label}: expected Cyrillic unmasked, got {:?}",
            unmasked.text
        );
        assert!(
            !has_script(&masked.text, Script::Cyrillic),
            "{label}: masked must contain no Cyrillic, got {:?}",
            masked.text
        );
        assert!(
            has_script(&masked.text, Script::Latin),
            "{label}: masked expected Latin letters, got {:?}",
            masked.text
        );
    }

    // Greek sentence still comes back in Greek with ["en", "el"].
    let greek_unmasked = engine.transcribe_16k(&greek_pcm).expect("greek unmasked");
    let greek_masked = engine
        .transcribe_16k_with_mask(&greek_pcm, Some(&mask_en_el))
        .expect("greek masked");
    println!(
        "[Parakeet-v3 mask] greek: unmasked={:?} -> masked={:?}",
        greek_unmasked.text, greek_masked.text
    );
    assert!(
        has_script(&greek_masked.text, Script::Greek),
        "Greek sentence must stay in Greek with [\"en\", \"el\"], got {:?}",
        greek_masked.text
    );
    assert!(!has_script(&greek_masked.text, Script::Cyrillic));
}
