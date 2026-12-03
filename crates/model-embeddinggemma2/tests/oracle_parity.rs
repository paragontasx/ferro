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

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn real_pack_eg2_perf_check() {
    use std::time::Instant;
    let snap = snapshot_dir();
    let backend = Arc::new(gpu_rt::metal().expect("Metal backend"));
    let t_load = Instant::now();
    let engine =
        EmbeddingGemma2Engine::load_text_only(&snap, Arc::clone(&backend)).expect("load engine");
    println!(
        "[PERF] load_text_only: {:.2} ms",
        t_load.elapsed().as_secs_f64() * 1000.0
    );

    let text = "task: search result | query: What is Ferro?";
    let ids = engine.tokenize(&[text]).unwrap();
    for _ in 0..5 {
        let _ = engine.forward_pooled(&ids).unwrap();
    }

    let mut wall = Vec::new();
    let mut enc = Vec::new();
    let mut wait = Vec::new();
    let mut gpu = Vec::new();
    let mut lt = backend.last_batch_timing();
    for _ in 0..30 {
        let t = Instant::now();
        let _ = engine.forward_pooled(&ids).unwrap();
        wall.push(t.elapsed().as_secs_f64() * 1000.0);
        lt = backend.last_batch_timing();
        enc.push(lt.encode_seconds * 1000.0);
        wait.push(lt.commit_to_wait_seconds * 1000.0);
        gpu.push(lt.gpu_seconds * 1000.0);
    }
    for v in [&mut wall, &mut enc, &mut wait, &mut gpu] {
        v.sort_by(|a, b| a.total_cmp(b));
    }
    println!(
        "[PERF] B=1, L={}: wall_p50={:.3} ms (min={:.3}), encode_p50={:.3} ms, wait_p50={:.3} ms, gpu_p50={:.3} ms, dispatches={}, barriers={}",
        ids[0].len(),
        wall[15],
        wall[0],
        enc[15],
        wait[15],
        gpu[15],
        lt.dispatches,
        lt.barriers
    );

    let seq128: Vec<u32> = (0..128).map(|i| (i % 1000 + 10) as u32).collect();
    let b8: Vec<Vec<u32>> = vec![seq128; 8];
    let _ = engine.forward_pooled(&b8).unwrap();
    let mut b8_wall = Vec::new();
    for _ in 0..10 {
        let t = Instant::now();
        let _ = engine.forward_pooled(&b8).unwrap();
        b8_wall.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    b8_wall.sort_by(|a, b| a.total_cmp(b));
    let lt8 = backend.last_batch_timing();
    println!(
        "[PERF] B=8, L=128: wall_p50={:.3} ms, gpu={:.3} ms, dispatches={}, barriers={}",
        b8_wall[5],
        lt8.gpu_seconds * 1000.0,
        lt8.dispatches,
        lt8.barriers
    );
}

#[test]
#[ignore]
fn real_pack_compact_tokenizer_exact_parity() {
    use model_embeddinggemma2::CompactBpeTokenizer;
    use std::time::Instant;

    let tok_path = snapshot_dir().join("tokenizer.json");
    let t0 = Instant::now();
    let compact = CompactBpeTokenizer::try_load(&tok_path)
        .expect("load compact")
        .expect("expected Gemma-BPE schema to match");
    let compact_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let hf = tokenizers::Tokenizer::from_file(&tok_path).expect("load hf tokenizer");
    let hf_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!("[TOK] load: compact={compact_ms:.2} ms vs hf={hf_ms:.2} ms");

    let long_spaces = " ".repeat(50);
    let long_newlines = "\n".repeat(40);
    let long_tabs = "\t".repeat(40);
    let long_a = "a".repeat(200);
    let cases: Vec<&str> = vec![
        "",
        " ",
        "  ",
        "   hello   world  ",
        "\n",
        "\t",
        "\r\n\t ",
        "task: search result | query: What is Ferro?",
        "title: none | text: Ferro is a clean-room EXL3 Rust/Metal inference engine for Apple Silicon.",
        "task: code retrieval | query: fn matryoshka_l2_normalize(v: &[f32], dims: usize) -> Vec<f32> { /* 100% */ }",
        "▁hello▁world",
        "hello ▁ world",
        "Hello, 世界! 日本語テスト 한국어 العربية हिन्दी Ελληνικά Русский",
        "Emoji byte fallback: 🚀🔥🦀🧠👩‍🔬🏳️‍🌈 — zero-width \u{200d} and combining e\u{0301}!",
        "Numbers: 0 1 42 3.1415926535 1e-6 0xFF 100% $99.99",
        "Punctuation: !@#$%^&*()_+-=[]{}|;':\",./<>?`~\\",
        "Specials: <bos>hi<eos><pad><unk><mask>",
        "More specials: <|tool>foo<tool|><|tool_call>bar<tool_call|><|tool_response>baz<tool_response|>",
        "Multimodal specials: <|image><|audio><|image|><|audio|><image|><audio|><|video|><|think|><|channel><channel|><|turn><turn|><|\"|>",
        "Partial special: <|ima <|tool <bo <eo <> <<>> <|image||>",
        "Adjacent specials: <bos><eos><pad><|image|><|image>",
        "Control chars: \x00\x01\x07\x0b\x0c\x1f\x7f",
        "Surrogate-adjacent BMP & astral: \u{FFFF} \u{10000} \u{1F600} \u{10FFFF}",
        "JSON escapes: \"quoted\" \\backslash\\ /slash/",
        "SQL & code: SELECT * FROM users WHERE name = 'O''Brien' AND score >= 0.9999;",
        "Python:\n\ndef foo(x: int) -> list[int]:\n    return [i * 2 for i in range(x)]\n",
        &long_spaces,
        &long_newlines,
        &long_tabs,
        &long_a,
    ];

    for (idx, text) in cases.iter().enumerate() {
        for add_special in [true, false] {
            let got = compact.encode_ids(text, add_special);
            let want = hf.encode(*text, add_special).unwrap().get_ids().to_vec();
            assert_eq!(
                got, want,
                "mismatch on case #{idx} (add_special={add_special}) text={text:?}"
            );
        }
    }

    // Measure encode speed on the W-EG2-1 query.
    let q = "task: search result | query: What is Ferro?";
    for _ in 0..100 {
        let _ = compact.encode_ids(q, true);
    }
    let t2 = Instant::now();
    for _ in 0..1000 {
        std::hint::black_box(compact.encode_ids(q, true));
    }
    let us_per_enc = t2.elapsed().as_secs_f64() * 1e6 / 1000.0;
    println!(
        "[TOK] 100% EXACT match on all {} torture cases (both special=true/false)! encode={us_per_enc:.2} us",
        cases.len()
    );
}
