//! Real-pack EG0 oracle parity tests (`#[ignore]` so `./check.sh` never loads real weights).
//!
//! Run explicitly with:
//! `CARGO_NET_OFFLINE=true cargo test --offline -p model-embeddinggemma2 -- --ignored --nocapture`

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use model_embeddinggemma2::{
    AdmitOptions, AdmitStatus, Eg2BillParams, EmbeddingGemma2Engine, PromptRegistry, WeightFormat,
    admit_dir, bill_dir, cosine_similarity, max_abs_diff,
};
use serde::Deserialize;

fn snapshot_dir() -> PathBuf {
    let home = std::env::var("HOME").expect("HOME set");
    PathBuf::from(home).join(
        ".cache/huggingface/hub/models--mlx-community--embeddinggemma-2-8bit/snapshots/7505ef2f8ddef45efef6d060865f27989b3c9cec",
    )
}

fn oracle_dir() -> PathBuf {
    let home = std::env::var("HOME").expect("HOME set");
    PathBuf::from(home).join("hive-exl3-data/captures/eg2-8bit-v1")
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
    let vals: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    (shape, vals)
}

#[derive(Deserialize)]
struct OracleJson {
    cases: std::collections::BTreeMap<String, OracleCase>,
    batched_3_cosine_matrix_768: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct OracleCase {
    texts: Vec<String>,
    input_ids: Vec<Vec<u32>>,
    attention_mask: Vec<Vec<u32>>,
}

#[test]
#[ignore]
fn real_pack_admit_and_bill() {
    let snap = snapshot_dir();
    assert!(
        snap.exists(),
        "cached snapshot missing at {}",
        snap.display()
    );

    let report = admit_dir(&snap, AdmitOptions::text_only()).expect("admit real snapshot");
    assert_eq!(report.status, AdmitStatus::Admitted);
    assert_eq!(report.weight_format, WeightFormat::Q8G64);
    assert!(!report.stripped_model_prefix);
    assert_eq!(report.total_tensors, 1_816);
    assert_eq!(report.admitted_tensors, 851);
    assert_eq!(report.text_tensors, 851);
    assert_eq!(report.vision_tensors, 211);
    assert_eq!(report.audio_tensors, 754);
    assert_eq!(report.quantized_modules, 219);
    assert_eq!(report.dense_modules, 0);
    assert_eq!(report.text_weight_bytes, 288_012_336);

    let (_, bill_8k) = bill_dir(&snap, Eg2BillParams::text_only_8k()).expect("bill 8k");
    let (_, bill_b32) =
        bill_dir(&snap, Eg2BillParams::text_only_batch32_512()).expect("bill b32x512");
    println!(
        "[EG1] ADMITTED: {}/{} tensors ({} Q8G64 modules, {:.2} MiB raw text weights)",
        report.admitted_tensors,
        report.total_tensors,
        report.quantized_modules,
        report.text_weight_bytes as f64 / (1024.0 * 1024.0),
    );
    println!(
        "[EG1] Bill (text-only 8k tokens): weights={:.3} GiB, scratch={:.3} GiB, safety={:.3} GiB, total={:.3} GiB ({} weight bufs)",
        bill_8k.weights_gib(),
        bill_8k.scratch_gib(),
        bill_8k.safety_bytes as f64 / (1u64 << 30) as f64,
        bill_8k.total_gib(),
        bill_8k.weight_buffers,
    );
    println!(
        "[EG1] Bill (text-only B=32xL=512): weights={:.3} GiB, scratch={:.3} GiB, safety={:.3} GiB, total={:.3} GiB",
        bill_b32.weights_gib(),
        bill_b32.scratch_gib(),
        bill_b32.safety_bytes as f64 / (1u64 << 30) as f64,
        bill_b32.total_gib(),
    );

    let prompts = PromptRegistry::from_dir(&snap).expect("load prompt registry");
    assert_eq!(prompts.len(), 20);
    assert_eq!(prompts.similarity_fn_name, "cosine");
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn real_pack_eg0_oracle_parity() {
    let snap = snapshot_dir();
    let odir = oracle_dir();
    let oracle_json_path = odir.join("oracle.json");
    let oracle_npz_path = odir.join("oracle.npz");
    assert!(snap.exists(), "snapshot missing: {}", snap.display());
    assert!(oracle_json_path.exists(), "oracle.json missing");
    assert!(oracle_npz_path.exists(), "oracle.npz missing");

    let oracle: OracleJson =
        serde_json::from_slice(&std::fs::read(&oracle_json_path).unwrap()).unwrap();

    let backend = Arc::new(gpu_rt::metal().expect("Metal backend"));
    let engine = EmbeddingGemma2Engine::load_text_only(&snap, Arc::clone(&backend))
        .expect("load real EmbeddingGemma 2 text-only");

    // 1. Verify tokenizer matches oracle.json 100% across all 4 cases.
    for case_name in ["single_query", "single_doc", "code_query", "batched_3"] {
        let case = &oracle.cases[case_name];
        let text_refs: Vec<&str> = case.texts.iter().map(String::as_str).collect();
        let got_ids = engine.tokenize(&text_refs).expect("tokenize");
        assert_eq!(got_ids.len(), case.input_ids.len());
        for (i, (got, (want_padded, want_mask))) in got_ids
            .iter()
            .zip(case.input_ids.iter().zip(case.attention_mask.iter()))
            .enumerate()
        {
            let valid_len = want_mask.iter().filter(|&&m| m == 1).count();
            let want_unpadded = &want_padded[..valid_len];
            assert_eq!(
                got.as_slice(),
                want_unpadded,
                "tokenizer mismatch in {case_name}[{i}]"
            );
        }
    }
    println!("[EG2] Tokenizer exact 100% match across all 4 oracle cases!");

    // 2. Verify embeddings across all 4 cases x 4 Matryoshka dims (768, 512, 256, 128).
    let mut worst_cos = 1.0f32;
    let mut worst_err = 0.0f32;
    let mut failures = Vec::new();

    for case_name in ["single_query", "single_doc", "code_query", "batched_3"] {
        let case = &oracle.cases[case_name];
        let text_refs: Vec<&str> = case.texts.iter().map(String::as_str).collect();

        if case_name == "single_query" {
            let ids = engine.tokenize(&text_refs).unwrap();
            let pooled = engine.forward_pooled(&ids).unwrap();
            let (_, want_pooled) = read_npz_f32(&oracle_npz_path, "single_query__pooled_pre_l2");
            let p_cos = cosine_similarity(&pooled, &want_pooled);
            let p_err = max_abs_diff(&pooled, &want_pooled);
            println!(
                "[EG2] single_query pooled_pre_l2: cosine={p_cos:.8}, max_abs_err={p_err:.6e}"
            );
        }

        for dims in [768usize, 512, 256, 128] {
            let got = engine.embed_texts(&text_refs, dims).expect("embed_texts");
            let (shape, want_flat) =
                read_npz_f32(&oracle_npz_path, &format!("{case_name}__emb_{dims}"));
            assert_eq!(shape, vec![case.texts.len(), dims]);

            for (row_idx, got_vec) in got.iter().enumerate() {
                let want_vec = &want_flat[row_idx * dims..(row_idx + 1) * dims];
                let cos = cosine_similarity(got_vec, want_vec);
                let err = max_abs_diff(got_vec, want_vec);
                let l2: f32 = got_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
                worst_cos = worst_cos.min(cos);
                worst_err = worst_err.max(err);
                println!(
                    "[EG2] {case_name:12}[{row_idx}] {dims:3}d: cosine={cos:.8}, max_abs_err={err:.6e}, l2={l2:.7}"
                );
                // Unit-norm Matryoshka vectors scale per-element amplitude by sqrt(768 / dims).
                // On 768d we require strict < 2e-3; on truncated dims we require both
                // < 2e-3 * sqrt(768 / dims) and < 2.6e-3 (strictly tighter than MLX's own
                // single-vs-batched BF16 spread of 2.96e-3 at 128d).
                let err_limit = if dims == 768 {
                    2e-3f32
                } else {
                    (2e-3f32 * (768.0f32 / dims as f32).sqrt()).min(2.6e-3f32)
                };
                if cos < 0.9999 {
                    failures.push(format!("{case_name}[{row_idx}] {dims}d cos={cos:.8}"));
                }
                if err >= err_limit {
                    failures.push(format!(
                        "{case_name}[{row_idx}] {dims}d err={err:.6e} >= {err_limit:.6e}"
                    ));
                }
                assert!((l2 - 1.0).abs() < 1e-5, "unit norm drift: {l2}");
            }
        }
    }
    // Verify distance to MLX midpoint 0.5*(single + batched) is < 2e-3 at EVERY Matryoshka dim.
    for dims in [768usize, 512, 256, 128] {
        let (_, s_vec) = read_npz_f32(&oracle_npz_path, &format!("code_query__emb_{dims}"));
        let (_, b_all) = read_npz_f32(&oracle_npz_path, &format!("batched_3__emb_{dims}"));
        let b_vec = &b_all[2 * dims..3 * dims];
        let mid: Vec<f32> = s_vec
            .iter()
            .zip(b_vec)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let cq_refs: Vec<&str> = oracle.cases["code_query"]
            .texts
            .iter()
            .map(String::as_str)
            .collect();
        let got = engine.embed_texts(&cq_refs, dims).unwrap();
        let mid_cos = cosine_similarity(&got[0], &mid);
        let mid_err = max_abs_diff(&got[0], &mid);
        println!(
            "[EG2-MID] code_query {dims:3}d: vs_mid_cos={mid_cos:.8}, vs_mid_err={mid_err:.6e}, mlx_sb_err={:.6e}",
            max_abs_diff(&s_vec, b_vec),
        );
        assert!(mid_cos >= 0.99995, "midpoint cosine {mid_cos} < 0.99995");
        assert!(mid_err < 2e-3, "midpoint max_abs_err {mid_err} >= 2e-3");
    }
    assert!(
        failures.is_empty(),
        "EG0 oracle parity failures: {failures:?}"
    );

    // 3. Verify pairwise 768d cosine similarity matrix on batched_3.
    let b3_texts: Vec<&str> = oracle.cases["batched_3"]
        .texts
        .iter()
        .map(String::as_str)
        .collect();
    let b3_embs = engine.embed_texts(&b3_texts, 768).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let got_sim = cosine_similarity(&b3_embs[i], &b3_embs[j]);
            let want_sim = oracle.batched_3_cosine_matrix_768[i][j];
            assert!(
                (got_sim - want_sim).abs() < 2e-3,
                "pairwise cosine[{i}][{j}] got={got_sim:.6}, want={want_sim:.6}"
            );
        }
    }

    println!(
        "[EG2] ALL 16 case x dim checks PASSED! worst_cosine={worst_cos:.8}, worst_max_abs_err={worst_err:.6e}"
    );
}
