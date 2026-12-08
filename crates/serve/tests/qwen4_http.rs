//! End-to-end Qwen4 (`PackKind::Qwen4`) CLI, preflight, load, tokenizer (`tiktoken.model` +
//! `tokenizer-compat/tokenizer.json`), and live loopback HTTP (`/v1/models`,
//! `/v1/chat/completions` plain & SSE, `/v1/responses` plain & SSE) integration tests.
//!
//! Uses synthetic toy packs generated in `tempfile::TempDir` via `model_qwen4::toypack`
//! (zero downloads, zero real weights).

#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;

use chat::api::check_chat_for;
use chat::family::Qwen4;
use chat::family::qwen4::{
    BUILTIN_QWEN4_TEMPLATE, TOK_ENDOFTEXT, TOK_IM_END, TOK_IM_START, TOK_IMAGE_PAD,
    TOK_THINK_CLOSE, TOK_THINK_OPEN, TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN, TOK_TOOL_RESP_CLOSE,
    TOK_TOOL_RESP_OPEN, TOK_VIDEO_PAD, TOK_VISION_END, TOK_VISION_START,
};
use chat::fold::Folded;
use chat::output::{Mode, OutputConfig};
use chat::types::{Finish, Next};
use gpu_rt::metal;
use model_qwen4::{
    KvDtype as Qwen4KvDtype, MediaPlacement, PleMode as Qwen4PleMode, Qwen4Config, Qwen4LoadOpts,
    Qwen4Model, RgbImage, ToyPackKind, VisionConfig, generate_toy_pack, write_external_ple_q8,
};
use serde_json::{Map, Value, json};
use serve::boot::{self, PackKind, is_qwen4_pack, pack_kind};
use serve::cli::{CliError, PleMode, parse_serve_with_env};
use serve::exit::{EXIT_NO_FIT, EXIT_PACK_REFUSED, EXIT_USAGE};
use serve::http::{AppState, PromptKit, router};
use serve::metrics::Metrics;
use serve::qwen4::Qwen4Core;
use serve::seam::{Core, CoreError, MediaItem};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const BIN: &str = env!("CARGO_BIN_EXE_hivengine");
const SEED: u64 = 0x0000_0000_5157_4E34;

// Toy special token IDs (`256..=268`) sitting cleanly above the 256 byte-level BPE tokens (`0..256`).
const ID_ENDOFTEXT: u32 = 256;
const ID_IM_START: u32 = 257;
const ID_IM_END: u32 = 258;
const ID_THINK_OPEN: u32 = 259;
const ID_THINK_CLOSE: u32 = 260;
const ID_TOOL_CALL_OPEN: u32 = 261;
const ID_TOOL_CALL_CLOSE: u32 = 262;
const ID_TOOL_RESP_OPEN: u32 = 263;
const ID_TOOL_RESP_CLOSE: u32 = 264;
const ID_VISION_START: u32 = 265;
const ID_VISION_END: u32 = 266;
const ID_IMAGE_PAD: u32 = 267;
const ID_VIDEO_PAD: u32 = 268;
const TOY_VOCAB_SIZE: u32 = 320;

const SPECIALS: [(&str, u32); 13] = [
    (TOK_ENDOFTEXT, ID_ENDOFTEXT),
    (TOK_IM_START, ID_IM_START),
    (TOK_IM_END, ID_IM_END),
    (TOK_THINK_OPEN, ID_THINK_OPEN),
    (TOK_THINK_CLOSE, ID_THINK_CLOSE),
    (TOK_TOOL_CALL_OPEN, ID_TOOL_CALL_OPEN),
    (TOK_TOOL_CALL_CLOSE, ID_TOOL_CALL_CLOSE),
    (TOK_TOOL_RESP_OPEN, ID_TOOL_RESP_OPEN),
    (TOK_TOOL_RESP_CLOSE, ID_TOOL_RESP_CLOSE),
    (TOK_VISION_START, ID_VISION_START),
    (TOK_VISION_END, ID_VISION_END),
    (TOK_IMAGE_PAD, ID_IMAGE_PAD),
    (TOK_VIDEO_PAD, ID_VIDEO_PAD),
];

fn run_bin(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .output()
        .expect("run hivengine binary")
}

/// Compact 4-layer Qwen4 config aligned to `group_size = 32` with `vocab_size = 320` so full
/// 256-byte BPE + all 13 Qwen4 special tokens fit cleanly and every MLX affine / BF16 projection
/// runs on Metal.
fn toy_qwen4_config() -> Qwen4Config {
    let mut cfg = Qwen4Config::tiny_toy();
    cfg.bos_token_id = ID_ENDOFTEXT;
    cfg.eos_token_ids = vec![ID_IM_END, ID_ENDOFTEXT];
    cfg.ple_eos_token_id = ID_ENDOFTEXT;
    cfg.vision_start_token_id = Some(ID_VISION_START);
    cfg.vision_end_token_id = Some(ID_VISION_END);
    cfg.image_token_id = Some(ID_IMAGE_PAD);
    cfg.video_token_id = Some(ID_VIDEO_PAD);

    let tc = &mut cfg.text_config;
    tc.vocab_size = TOY_VOCAB_SIZE;
    tc.hidden_size = 64;
    tc.hc_lowrank = 32;
    tc.linear_key_head_dim = 16;
    tc.linear_value_head_dim = 16;
    tc.head_dim = 32;
    tc.mrope_section = [2, 1, 1];
    tc.moe_intermediate_size = 32;
    tc.shared_expert_intermediate_size = 32;
    tc.ple_embed_dim = 64;
    tc.indexer_budget = 512;
    tc.max_position_embeddings = 512;
    cfg.validate().expect("toy_qwen4_config valid");
    cfg
}

fn encode_base64_single_byte(b: u8) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let c0 = TABLE[(b >> 2) as usize] as char;
    let c1 = TABLE[((b & 0x03) << 4) as usize] as char;
    format!("{c0}{c1}==")
}

/// Write a valid `tiktoken.model` (256 byte-level BPE ranks `0..256`) and `tokenizer_config.json`
/// (`added_tokens_decoder` for `256..=268`) into `dir`.
fn write_toy_tiktoken_files(dir: &Path) {
    let mut tik = String::new();
    for b in 0u8..=255 {
        tik.push_str(&encode_base64_single_byte(b));
        tik.push(' ');
        tik.push_str(&b.to_string());
        tik.push('\n');
    }
    std::fs::write(dir.join("tiktoken.model"), tik).expect("write tiktoken.model");

    let mut dec = Map::new();
    for (spelling, id) in SPECIALS {
        dec.insert(
            id.to_string(),
            json!({
                "content": spelling,
                "lstrip": false,
                "normalized": false,
                "rstrip": false,
                "single_word": false,
                "special": true,
            }),
        );
    }
    let tok_cfg = json!({
        "added_tokens_decoder": dec,
    });
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_string_pretty(&tok_cfg).unwrap(),
    )
    .expect("write tokenizer_config.json");

    std::fs::write(
        dir.join("generation_config.json"),
        json!({
            "eos_token_id": [ID_IM_END, ID_ENDOFTEXT],
            "temperature": 0.0,
            "top_p": 1.0,
        })
        .to_string(),
    )
    .expect("write generation_config.json");
}

/// Standard GPT-2 / HuggingFace ByteLevel byte-to-char mapping for building a toy `tokenizer.json`.
fn byte_to_gpt2_char(b: u8) -> char {
    if (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174 {
        char::from(b)
    } else {
        let mut n = 0u32;
        for c in 0u8..b {
            if !((33..=126).contains(&c) || (161..=172).contains(&c) || c >= 174) {
                n += 1;
            }
        }
        char::from_u32(256 + n).expect("valid unicode scalar")
    }
}

/// Write a valid `tokenizer-compat/tokenizer.json` + `tokenizer-compat/chat_template.jinja`
/// (with NO root `tiktoken.model` or root `tokenizer.json`) into `dir`.
fn write_toy_compat_tokenizer_files(dir: &Path) {
    let compat = dir.join("tokenizer-compat");
    std::fs::create_dir_all(&compat).expect("create tokenizer-compat");

    let mut vocab: BTreeMap<String, u32> = BTreeMap::new();
    for b in 0u8..=255 {
        vocab.insert(byte_to_gpt2_char(b).to_string(), u32::from(b));
    }
    let added: Vec<Value> = SPECIALS
        .iter()
        .map(|&(spelling, id)| {
            json!({
                "id": id,
                "content": spelling,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();

    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    });
    std::fs::write(
        compat.join("tokenizer.json"),
        serde_json::to_string(&tok_json).unwrap(),
    )
    .expect("write tokenizer-compat/tokenizer.json");

    std::fs::write(compat.join("chat_template.jinja"), BUILTIN_QWEN4_TEMPLATE)
        .expect("write tokenizer-compat/chat_template.jinja");

    std::fs::write(
        dir.join("generation_config.json"),
        json!({
            "eos_token_id": [ID_IM_END, ID_ENDOFTEXT],
            "temperature": 0.0,
            "top_p": 1.0,
        })
        .to_string(),
    )
    .expect("write generation_config.json");
}

/// Minimal dependency-free HTTP/1.1 loopback client over TCP (`Connection: close`), decoding
/// `Transfer-Encoding: chunked` bodies cleanly for SSE and plain JSON responses.
async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, Vec<(String, String)>, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect loopback");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    if let Some(b) = body {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n\r\n", b.len()));
        req.push_str(b);
    } else {
        req.push_str("\r\n");
    }
    stream
        .write_all(req.as_bytes())
        .await
        .expect("write request");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read response");
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP header/body separator");
    let head = std::str::from_utf8(&raw[..split]).expect("UTF-8 headers");
    let mut lines = head.split("\r\n");
    let status_line = lines.next().expect("status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status");
    let mut headers = Vec::new();
    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim().to_owned();
            if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
            headers.push((kl, vl));
        }
    }
    let body_bytes = if is_chunked {
        decode_chunked(&raw[split + 4..])
    } else {
        raw[split + 4..].to_vec()
    };
    (
        status,
        headers,
        String::from_utf8(body_bytes).expect("UTF-8 response body"),
    )
}

fn decode_chunked(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let Some(crlf) = data.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_hex = std::str::from_utf8(&data[..crlf])
            .expect("chunk size hex")
            .split(';')
            .next()
            .unwrap()
            .trim();
        let size = usize::from_str_radix(size_hex, 16).expect("parse chunk size");
        data = &data[crlf + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size + 2..];
    }
    out
}

/// Run direct greedy `Qwen4Model` decode on `pack_dir` for the exact same `body` request and
/// fold tokens through `Qwen4::output_for_request`, returning `(reasoning, content, finish_str,
/// completion_tokens, raw_prompt_ids)` as the ground-truth reference.
fn direct_greedy_reference(
    pack_dir: &Path,
    kit: &PromptKit,
    body: &Value,
    max_tokens: u32,
) -> (String, String, &'static str, u64, Vec<u32>) {
    let req = check_chat_for(body, &kit.limits, kit.family).expect("check_chat_for");
    let rendered = kit.family.render(&kit.template, &req).expect("render");
    let prompt_ids = kit
        .encoder
        .encode_rendered(&rendered)
        .expect("encode_rendered");

    let backend = metal().expect("metal backend");
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 512,
        max_chunk: 64,
        ..Qwen4LoadOpts::default()
    };
    let model = Qwen4Model::load(backend, pack_dir, &opts).expect("load reference Qwen4Model");
    let mut state = model.new_state(512).expect("new_state");
    model.prefill(&mut state, &prompt_ids).expect("prefill");

    let cfg = OutputConfig {
        mode: Mode::Chat,
        tools: Vec::new(),
        tool_choice: req.tool_choice.clone(),
        parallel_tool_calls: req.parallel_tool_calls,
        stop: req.stop.clone(),
        forced_name_ids: Vec::new(),
        call_id_seed: 0,
        think_budget: None,
        loop_guard: None,
    };
    let mut out =
        kit.family
            .output_for_request(Arc::clone(&kit.specials), Arc::clone(&kit.table), cfg, &req);
    let mut folded = Folded::default();
    let mut pending: Option<u32> = None;
    let mut generated = 0u32;

    while generated < max_tokens {
        match out.next() {
            Next::End => break,
            Next::Force(tok) => {
                if let Some(p) = pending.take() {
                    model.decode_step(&mut state, p).expect("decode_step");
                }
                pending = Some(tok);
                generated += 1;
                for ev in out.push(tok) {
                    folded.push(&ev);
                }
            }
            Next::Free => {
                if let Some(p) = pending.take() {
                    model.decode_step(&mut state, p).expect("decode_step");
                }
                let tok = model.argmax(&state).expect("argmax");
                pending = Some(tok);
                generated += 1;
                for ev in out.push(tok) {
                    folded.push(&ev);
                }
            }
        }
    }
    let finish = if let Some(f) = out.ended() {
        f
    } else {
        for ev in out.finish(Finish::Length) {
            folded.push(&ev);
        }
        Finish::Length
    };
    (
        folded.reasoning,
        folded.content,
        finish.as_str(),
        out.completion_tokens(),
        prompt_ids,
    )
}

#[test]
fn cli_parses_qwen4_ple_flags_and_rejects_bad_values() {
    let args = [
        "--serve",
        "--model",
        "/packs/qwen4-35b-a3b",
        "--port",
        "18660",
        "--kv-dtype",
        "q8",
        "--ple-mode",
        "resident",
        "--ple-path",
        "/data/ple_ngram_q8.safetensors",
        "--allow-lossy-ple",
    ];
    let parsed = parse_serve_with_env(&args, |_| None).expect("qwen4 flags parse");
    assert_eq!(parsed.ple_mode, PleMode::Resident);
    assert_eq!(
        parsed.ple_path.as_deref(),
        Some(Path::new("/data/ple_ngram_q8.safetensors"))
    );
    assert!(parsed.allow_lossy_ple);

    // Defaults when omitted.
    let defaults = parse_serve_with_env(
        &["--serve", "--model", "/packs/qwen4", "--port", "18660"],
        |_| None,
    )
    .expect("defaults parse");
    assert_eq!(defaults.ple_mode, PleMode::Mmap);
    assert_eq!(defaults.ple_path, None);
    assert!(!defaults.allow_lossy_ple);

    // Bad --ple-mode -> exit 2.
    let err = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/packs/qwen4",
            "--port",
            "18660",
            "--ple-mode",
            "disk",
        ],
        |_| None,
    )
    .unwrap_err();
    assert_eq!(err, CliError::BadValue("--ple-mode".to_owned()));
    assert_eq!(err.exit_code(), EXIT_USAGE);

    // Duplicate --allow-lossy-ple -> exit 2.
    let dup = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/packs/qwen4",
            "--port",
            "18660",
            "--allow-lossy-ple",
            "--allow-lossy-ple",
        ],
        |_| None,
    )
    .unwrap_err();
    assert_eq!(dup, CliError::BadValue("--allow-lossy-ple".to_owned()));
}

#[test]
fn pack_kind_detects_qwen4_moe_and_qwen4_moe_text() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "qwen4_moe"}"#,
    )
    .unwrap();
    assert!(is_qwen4_pack(dir.path()));
    assert_eq!(pack_kind(dir.path()).unwrap(), PackKind::Qwen4);

    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "qwen4_moe_text"}"#,
    )
    .unwrap();
    assert!(is_qwen4_pack(dir.path()));
    assert_eq!(pack_kind(dir.path()).unwrap(), PackKind::Qwen4);
}

#[test]
fn admit_bf16_and_mlx_4bit_lossy_ple_guard_and_external_q8_ple() {
    let cfg = toy_qwen4_config();

    // 1. Official HF BF16 toy pack -> admitted (text & JSON).
    let bf16_pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen bf16 pack");
    let bf16_dir = bf16_pack.path().to_str().unwrap();

    let out_txt = run_bin(&["admit", bf16_dir]);
    let s_txt = String::from_utf8(out_txt.stdout).unwrap();
    assert_eq!(out_txt.status.code(), Some(0), "text admit:\n{s_txt}");
    assert!(s_txt.contains("dialect  official_hf"), "{s_txt}");
    assert!(s_txt.contains("weights  bf16"), "{s_txt}");
    assert!(
        s_txt.contains("ple      format=bf16   source=bundled"),
        "{s_txt}"
    );
    assert_eq!(s_txt.lines().last(), Some("ADMITTED"));

    let out_json = run_bin(&["admit", bf16_dir, "--json"]);
    assert_eq!(out_json.status.code(), Some(0));
    let j: Value = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(j["ok"], true);
    assert_eq!(j["dialect"], "official_hf");
    assert_eq!(j["weight_format"], "bf16");
    assert_eq!(j["ple_format"], "bf16");
    assert_eq!(j["ple_source"], "bundled");
    assert!(j["core_bytes"].as_u64().unwrap() > 0);
    assert!(j["ple_bytes"].as_u64().unwrap() > 0);

    // 2. MLX 4-bit toy pack with lossy 4-bit bundled PLE -> refused without flag (exit 1).
    let mlx_pack = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxLm {
            bits: 4,
            group_size: 32,
            ple_bits: 4,
        },
        SEED,
    )
    .expect("gen mlx 4-bit pack");
    let mlx_dir = mlx_pack.path().to_str().unwrap();

    let refused = run_bin(&["admit", mlx_dir]);
    let s_ref = String::from_utf8(refused.stdout).unwrap();
    assert_eq!(
        refused.status.code(),
        Some(1),
        "must refuse lossy PLE:\n{s_ref}"
    );
    assert!(s_ref.contains("--ple-path"), "{s_ref}");
    assert!(s_ref.contains("--allow-lossy-ple"), "{s_ref}");
    assert_eq!(s_ref.lines().last(), Some("REFUSED"));

    let refused_json = run_bin(&["admit", mlx_dir, "--json"]);
    assert_eq!(refused_json.status.code(), Some(1));
    let j_ref: Value = serde_json::from_slice(&refused_json.stdout).unwrap();
    assert_eq!(j_ref["ok"], false);
    assert_eq!(j_ref["status"], "REFUSED");

    // 3. Opt-in --allow-lossy-ple -> admitted (exit 0).
    let allow = run_bin(&["admit", mlx_dir, "--allow-lossy-ple", "--json"]);
    assert_eq!(allow.status.code(), Some(0));
    let j_allow: Value = serde_json::from_slice(&allow.stdout).unwrap();
    assert_eq!(j_allow["ok"], true);
    assert_eq!(j_allow["ple_format"], "lossy_q4");

    // 4. External lossless Q8 PLE via --ple-path -> admitted (exit 0) without --allow-lossy-ple!
    let ext_dir = tempfile::tempdir().unwrap();
    let ext_ple = ext_dir.path().join("ple_ngram_q8.safetensors");
    write_external_ple_q8(&ext_ple, &cfg, SEED).expect("write external q8 ple");

    let with_ple = run_bin(&[
        "admit",
        mlx_dir,
        "--ple-path",
        ext_ple.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        with_ple.status.code(),
        Some(0),
        "external lossless Q8 PLE must admit: {}",
        String::from_utf8_lossy(&with_ple.stdout)
    );
    let j_ple: Value = serde_json::from_slice(&with_ple.stdout).unwrap();
    assert_eq!(j_ple["ok"], true);
    assert_eq!(j_ple["ple_format"], "q8");
    assert!(
        j_ple["ple_source"]
            .as_str()
            .unwrap()
            .starts_with("external_file:"),
        "{j_ple}"
    );
}

#[test]
fn preflight_and_load_check_budget_and_exit_75_when_short() {
    let cfg = toy_qwen4_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen bf16 pack");
    let dir = pack.path().to_str().unwrap();

    // Generous budget -> fits (exit 0).
    let ok = run_bin(&[
        "preflight",
        "--model",
        dir,
        "--ctx-size",
        "256",
        "--max-resident-mem",
        "4GB",
        "--kv-dtype",
        "q8",
        "--ple-mode",
        "mmap",
    ]);
    let s_ok = String::from_utf8(ok.stdout).unwrap();
    assert_eq!(
        ok.status.code(),
        Some(0),
        "stdout:\n{s_ok}\nstderr:\n{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(s_ok.contains("PREFLIGHT OK"), "{s_ok}");

    // Tiny budget -> refused with exit 75 (EXIT_NO_FIT).
    let short = run_bin(&[
        "preflight",
        "--model",
        dir,
        "--ctx-size",
        "256",
        "--max-resident-mem",
        "1MB",
    ]);
    assert_eq!(
        short.status.code(),
        Some(i32::from(EXIT_NO_FIT)),
        "expected exit 75; stderr: {}",
        String::from_utf8_lossy(&short.stderr)
    );
    assert!(
        String::from_utf8_lossy(&short.stderr).contains("PREFLIGHT REFUSED"),
        "{}",
        String::from_utf8_lossy(&short.stderr)
    );

    // Lossy PLE pack refused by preflight with exit 78 (EXIT_PACK_REFUSED).
    let lossy = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxLm {
            bits: 4,
            group_size: 32,
            ple_bits: 4,
        },
        SEED,
    )
    .expect("gen lossy mlx pack");
    let pre_refused = run_bin(&[
        "preflight",
        "--model",
        lossy.path().to_str().unwrap(),
        "--ctx-size",
        "256",
        "--max-resident-mem",
        "4GB",
    ]);
    assert_eq!(
        pre_refused.status.code(),
        Some(i32::from(EXIT_PACK_REFUSED)),
        "stderr: {}",
        String::from_utf8_lossy(&pre_refused.stderr)
    );

    // `load` subcommand succeeds on Metal with generous budget.
    let loaded = run_bin(&[
        "load",
        "--model",
        dir,
        "--ctx-size",
        "256",
        "--max-resident-mem",
        "4GB",
        "--kv-dtype",
        "q8",
        "--ple-mode",
        "mmap",
    ]);
    let load_err = String::from_utf8_lossy(&loaded.stderr);
    assert_eq!(loaded.status.code(), Some(0), "load stderr:\n{load_err}");
    assert!(load_err.contains("LOADED qwen4:"), "{load_err}");
}

#[test]
fn qwen4_core_rejects_media_items_cleanly() {
    let cfg = toy_qwen4_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen bf16 pack");
    let backend = metal().expect("metal backend");
    let model = Qwen4Model::load(
        backend,
        pack.path(),
        &Qwen4LoadOpts {
            max_ctx: 128,
            ..Qwen4LoadOpts::default()
        },
    )
    .expect("load model");
    let mut core =
        Qwen4Core::new(model, 128, 1, TOY_VOCAB_SIZE, vec![ID_IM_END, ID_ENDOFTEXT]).unwrap();

    assert!(core.media(0, &[]).is_ok());
    let dummy_img = MediaItem {
        first_pos: 0,
        rows: 16,
        cols: 16,
        pixels: vec![0; 16 * 16 * 3],
        sha256: [0; 32],
    };
    let err = core.media(0, &[dummy_img]).unwrap_err();
    assert!(matches!(
        err,
        CoreError::MediaUnsupported { slot: 0, count: 1 }
    ));
}

async fn verify_loopback_http_for_pack(pack_dir: &Path, expect_tiktoken: bool, served_id: &str) {
    let argv = vec![
        "--serve".to_owned(),
        "--model".to_owned(),
        pack_dir.to_str().unwrap().to_owned(),
        "--host".to_owned(),
        "127.0.0.1".to_owned(),
        "--port".to_owned(),
        "18699".to_owned(),
        "--ctx-size".to_owned(),
        "512".to_owned(),
        "--max-concurrent".to_owned(),
        "1".to_owned(),
        "--max-resident-mem".to_owned(),
        "4GB".to_owned(),
        "--kv-dtype".to_owned(),
        "q8".to_owned(),
        "--ple-mode".to_owned(),
        "mmap".to_owned(),
    ];
    let mut args = parse_serve_with_env(&argv, |_| None).expect("parse serve args");
    args.served_id = served_id.to_owned();

    let kind = boot::check_pack(pack_dir).expect("check_pack");
    assert_eq!(kind, PackKind::Qwen4);

    let metrics = Arc::new(Metrics::new(args.ctx_size, args.max_concurrent));
    let ready = boot::load(&args, kind, Arc::clone(&metrics)).expect("boot::load Qwen4");
    assert_eq!(
        ready.kit.encoder.is_tiktoken(),
        expect_tiktoken,
        "tokenizer backend mismatch"
    );

    // Build an independent PromptKit for ground-truth greedy decode comparison.
    let ref_kit = PromptKit::from_pack_dir_for(pack_dir, 512, None, &Qwen4).expect("ref PromptKit");

    let state = Arc::new(AppState::new(served_id.to_owned(), None, metrics));
    if let Some(info) = ready.info {
        state.set_boot_info(info);
    }
    state.set_ready(ready.kit.into_serving(ready.engine.scheduler()));

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let app = router(Arc::clone(&state));
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // 1. GET /v1/models
    let (status, _, models_body) = http_request(addr, "GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{models_body}");
    let models_json: Value = serde_json::from_str(&models_body).unwrap();
    assert_eq!(models_json["data"][0]["id"], served_id);

    // 2. POST /v1/chat/completions (non-streaming AND streaming SSE) for BOTH
    //    `reasoning_effort: "high"` (thinking open) and `reasoning_effort: "off"` (content direct),
    //    with `<think>` embedded inside user text to prove `allow_special` protection!
    let user_text = "Explain <think>literal tag</think> briefly.";
    let max_toks = 6u32;

    for (effort, preserve_thinking) in [("high", true), ("off", false)] {
        let plain_req = json!({
            "model": served_id,
            "messages": [{"role": "user", "content": user_text}],
            "reasoning_effort": effort,
            "preserve_thinking": preserve_thinking,
            "temperature": 0.0,
            "max_tokens": max_toks,
        });
        let (ref_reasoning, ref_content, ref_finish, ref_comp_toks, prompt_ids) =
            direct_greedy_reference(pack_dir, &ref_kit, &plain_req, max_toks);

        // Verify caller `<think>` did NOT become an extra `ID_THINK_OPEN` special token!
        // The prompt has only ONE `<think>` special token (the assistant generation prompt).
        let think_open_count = prompt_ids.iter().filter(|&&id| id == ID_THINK_OPEN).count();
        assert_eq!(
            think_open_count, 1,
            "caller `<think>` must encode as ordinary BPE tokens, got {think_open_count} special <think> ids"
        );

        // 2a. Non-streaming `/v1/chat/completions`
        let (status, headers, raw) = http_request(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&plain_req.to_string()),
        )
        .await;
        assert_eq!(status, 200, "effort={effort}: {raw}");
        assert!(
            headers
                .iter()
                .any(|(k, v)| k == "x-hivengine-effort" && v == effort),
            "missing x-hivengine-effort={effort}: {headers:?}"
        );
        assert!(
            !headers.iter().any(|(k, _)| k == "x-hivengine-ignored"),
            "preserve_thinking / reasoning_effort must not be ignored: {headers:?}"
        );
        let resp: Value = serde_json::from_str(&raw).unwrap();
        let msg = &resp["choices"][0]["message"];
        let got_reasoning = msg["reasoning_content"].as_str().unwrap_or("");
        let got_content = msg["content"].as_str().unwrap_or("");
        let got_finish = resp["choices"][0]["finish_reason"].as_str().unwrap();
        let got_comp_toks = resp["usage"]["completion_tokens"].as_u64().unwrap();
        assert_eq!(got_reasoning, ref_reasoning, "effort={effort} reasoning");
        assert_eq!(got_content, ref_content, "effort={effort} content");
        assert_eq!(got_finish, ref_finish, "effort={effort} finish");
        assert_eq!(
            got_comp_toks, ref_comp_toks,
            "effort={effort} completion_tokens"
        );

        // 2b. Streaming SSE `/v1/chat/completions`
        let mut stream_req = plain_req.clone();
        stream_req["stream"] = Value::Bool(true);
        let (status, headers, sse_body) = http_request(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&stream_req.to_string()),
        )
        .await;
        assert_eq!(status, 200, "stream effort={effort}: {sse_body}");
        assert!(
            headers
                .iter()
                .any(|(k, v)| k == "content-type" && v.contains("text/event-stream")),
            "headers={headers:?}"
        );
        assert!(sse_body.contains("data: [DONE]"), "{sse_body}");

        let mut sse_reasoning = String::new();
        let mut sse_content = String::new();
        let mut sse_finish = None;
        for frame in sse_body.split("\n\n") {
            let Some(data) = frame.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let chunk: Value = serde_json::from_str(data).unwrap();
            if let Some(ch) = chunk["choices"].get(0) {
                sse_reasoning.push_str(ch["delta"]["reasoning_content"].as_str().unwrap_or(""));
                sse_content.push_str(ch["delta"]["content"].as_str().unwrap_or(""));
                if let Some(f) = ch["finish_reason"].as_str() {
                    sse_finish = Some(f.to_owned());
                }
            }
        }
        assert_eq!(
            sse_reasoning, ref_reasoning,
            "stream effort={effort} reasoning"
        );
        assert_eq!(sse_content, ref_content, "stream effort={effort} content");
        assert_eq!(
            sse_finish.as_deref(),
            Some(ref_finish),
            "stream effort={effort} finish"
        );
    }

    // 3. POST /v1/responses (non-streaming AND streaming SSE)
    let resp_req = json!({
        "model": served_id,
        "input": "Hello Qwen4",
        "reasoning": {"effort": "off"},
        "temperature": 0.0,
        "max_output_tokens": 5,
    });
    let (status, _, resp_body) =
        http_request(addr, "POST", "/v1/responses", Some(&resp_req.to_string())).await;
    assert_eq!(status, 200, "/v1/responses plain: {resp_body}");
    let resp_json: Value = serde_json::from_str(&resp_body).unwrap();
    assert_eq!(resp_json["object"], "response");
    assert_eq!(resp_json["model"], served_id);
    assert!(
        matches!(
            resp_json["status"].as_str(),
            Some("completed" | "incomplete")
        ),
        "unexpected status: {resp_json}"
    );
    assert!(resp_json["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert!(resp_json["usage"]["output_tokens"].as_u64().unwrap() > 0);

    let mut resp_stream_req = resp_req.clone();
    resp_stream_req["stream"] = Value::Bool(true);
    let (status, headers, resp_sse) = http_request(
        addr,
        "POST",
        "/v1/responses",
        Some(&resp_stream_req.to_string()),
    )
    .await;
    assert_eq!(status, 200, "/v1/responses stream: {resp_sse}");
    assert!(
        headers
            .iter()
            .any(|(k, v)| k == "content-type" && v.contains("text/event-stream"))
    );
    assert!(resp_sse.contains("event: response.created"), "{resp_sse}");
    assert!(
        resp_sse.contains("event: response.completed")
            || resp_sse.contains("event: response.incomplete"),
        "{resp_sse}"
    );

    server.abort();
    let mut engine = ready.engine;
    engine.shutdown_and_join();
}

#[tokio::test]
async fn live_loopback_http_serves_qwen4_with_tiktoken_model() {
    let cfg = toy_qwen4_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen bf16 pack");
    write_toy_tiktoken_files(pack.path());

    verify_loopback_http_for_pack(pack.path(), true, "qwen4-toy-tiktoken").await;
}

#[tokio::test]
async fn live_loopback_http_serves_qwen4_with_tokenizer_compat_json() {
    let cfg = toy_qwen4_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen bf16 pack");
    write_toy_compat_tokenizer_files(pack.path());

    verify_loopback_http_for_pack(pack.path(), false, "qwen4-toy-compat").await;
}

#[test]
fn boot_load_attaches_external_lossless_q8_ple_to_mlx_4bit_pack() {
    let cfg = toy_qwen4_config();
    let pack = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxLm {
            bits: 4,
            group_size: 32,
            ple_bits: 4,
        },
        SEED,
    )
    .expect("gen mlx 4-bit pack");
    write_toy_tiktoken_files(pack.path());

    let ext_dir = tempfile::tempdir().unwrap();
    let ext_ple = ext_dir.path().join("ple_ngram_q8.safetensors");
    write_external_ple_q8(&ext_ple, &cfg, SEED).expect("write external q8 ple");

    // Without --ple-path -> refused (exit 78).
    let argv_no_ple = vec![
        "--serve".to_owned(),
        "--model".to_owned(),
        pack.path().to_str().unwrap().to_owned(),
        "--port".to_owned(),
        "18698".to_owned(),
        "--ctx-size".to_owned(),
        "256".to_owned(),
        "--max-resident-mem".to_owned(),
        "4GB".to_owned(),
    ];
    let args_no_ple = parse_serve_with_env(&argv_no_ple, |_| None).unwrap();
    let metrics = Arc::new(Metrics::new(256, 1));
    let err = boot::load(&args_no_ple, PackKind::Qwen4, Arc::clone(&metrics))
        .err()
        .expect("lossy PLE must be refused");
    assert_eq!(err.code, EXIT_PACK_REFUSED, "{}", err.line);

    // With --ple-path -> boots cleanly!
    let mut argv_with_ple = argv_no_ple;
    argv_with_ple.push("--ple-path".to_owned());
    argv_with_ple.push(ext_ple.to_str().unwrap().to_owned());
    let args_with_ple = parse_serve_with_env(&argv_with_ple, |_| None).unwrap();
    let mut ready =
        boot::load(&args_with_ple, PackKind::Qwen4, metrics).expect("boot with external Q8 PLE");
    ready.engine.shutdown_and_join();
}

fn toy_multimodal_qwen4_config() -> Qwen4Config {
    let mut cfg = toy_qwen4_config();
    cfg.language_model_only = false;
    cfg.vision_config = Some(VisionConfig::tiny_toy(cfg.text_config.hidden_size));
    cfg.validate().expect("toy_multimodal_qwen4_config valid");
    cfg
}

fn encode_b64_bytes(bytes: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map(u32::from).unwrap_or(0);
        let b2 = chunk.get(2).copied().map(u32::from).unwrap_or(0);
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            T[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn png_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

/// Pure-Rust minimal valid RGB8 PNG encoder (uncompressed stored DEFLATE block).
fn encode_uncompressed_rgb_png(height: u32, width: u32, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), (height * width * 3) as usize);
    let mut raw = Vec::with_capacity(height as usize * (1 + width as usize * 3));
    for y in 0..height as usize {
        raw.push(0); // Filter type 0 (None)
        raw.extend_from_slice(&rgb[y * width as usize * 3..(y + 1) * width as usize * 3]);
    }
    assert!(raw.len() <= 65_535);
    let len = raw.len() as u16;
    let mut zlib = Vec::with_capacity(2 + 5 + raw.len() + 4);
    zlib.extend_from_slice(&[0x78, 0x01]); // zlib header (deflate, no compression)
    zlib.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let push_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        let crc = png_crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    };

    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", &zlib);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

fn make_test_png_data_url(height: u32, width: u32, salt: u32) -> (RgbImage, String) {
    let mut rgb = Vec::with_capacity((height * width * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            rgb.push(((x * 17 + y * 9 + salt * 41) % 256) as u8);
            rgb.push(((x * 7 + y * 29 + salt * 13) % 256) as u8);
            rgb.push(((x * 23 + y * 5 + salt * 53 + 60) % 256) as u8);
        }
    }
    let png_bytes = encode_uncompressed_rgb_png(height, width, &rgb);
    let url = format!("data:image/png;base64,{}", encode_b64_bytes(&png_bytes));
    let img = RgbImage::from_rgb(height, width, rgb).unwrap();
    (img, url)
}

#[tokio::test]
async fn live_loopback_http_multimodal_chat_with_inline_png_matches_direct_model() {
    let cfg = toy_multimodal_qwen4_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen multimodal pack");
    write_toy_tiktoken_files(pack.path());

    let served_id = "qwen4-toy-vision";
    let argv = vec![
        "--serve".to_owned(),
        "--model".to_owned(),
        pack.path().to_str().unwrap().to_owned(),
        "--host".to_owned(),
        "127.0.0.1".to_owned(),
        "--port".to_owned(),
        "18697".to_owned(),
        "--ctx-size".to_owned(),
        "512".to_owned(),
        "--max-concurrent".to_owned(),
        "1".to_owned(),
        "--max-resident-mem".to_owned(),
        "4GB".to_owned(),
        "--kv-dtype".to_owned(),
        "q8".to_owned(),
        "--ple-mode".to_owned(),
        "mmap".to_owned(),
    ];
    let mut args = parse_serve_with_env(&argv, |_| None).expect("parse serve args");
    args.served_id = served_id.to_owned();
    assert!(!args.disable_vision_explicit);

    let metrics = Arc::new(Metrics::new(args.ctx_size, args.max_concurrent));
    let ready = boot::load(&args, PackKind::Qwen4, Arc::clone(&metrics))
        .expect("boot::load multimodal Qwen4");
    assert!(matches!(
        ready.kit.media_spec,
        serve::media::MediaSpec::Qwen4(Some(_))
    ));

    let ref_kit =
        PromptKit::from_pack_dir_for(pack.path(), 512, None, &Qwen4).expect("ref PromptKit");

    let state = Arc::new(AppState::new(served_id.to_owned(), None, metrics));
    state.set_ready(ready.kit.into_serving(ready.engine.scheduler()));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = router(Arc::clone(&state));
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Non-square 8x16 PNG -> grid [1, 2, 4] -> 1*2 = 2 merged <|image_pad|> tokens.
    let (rgb_a, url_a) = make_test_png_data_url(8, 16, 1);
    let body_a = json!({
        "model": served_id,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "See: "},
                {"type": "image_url", "image_url": {"url": url_a}},
                {"type": "text", "text": " ?"}
            ]
        }],
        "temperature": 0.0,
        "max_tokens": 8,
        "reasoning_effort": "off",
    });

    let (status, _, resp_text) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&body_a.to_string()),
    )
    .await;
    assert_eq!(status, 200, "multimodal chat failed: {resp_text}");
    let resp_json: Value = serde_json::from_str(&resp_text).unwrap();

    // Verify direct Qwen4Model::encode_image + prefill_with_media matches HTTP response token-for-token!
    let req = check_chat_for(&body_a, &ref_kit.limits, ref_kit.family).unwrap();
    let rendered = ref_kit.family.render(&ref_kit.template, &req).unwrap();
    let raw_ids = ref_kit.encoder.encode_rendered(&rendered).unwrap();
    let (expanded_ids, media_items) = serve::media::prepare_chat_media_for(
        &req.messages,
        raw_ids,
        &ref_kit.specials,
        ref_kit.limits.ctx_size,
        &ref_kit.media_spec,
    )
    .unwrap();
    assert_eq!(media_items.len(), 1);
    assert_eq!(
        expanded_ids.iter().filter(|&&t| t == ID_IMAGE_PAD).count(),
        2,
        "8x16 image with patch=4, merge=2 must expand to 2 <|image_pad|> tokens"
    );
    assert_eq!(
        resp_json["usage"]["prompt_tokens"].as_u64().unwrap(),
        expanded_ids.len() as u64
    );

    let bk = metal().expect("metal");
    let ref_model = Qwen4Model::load(
        bk,
        pack.path(),
        &Qwen4LoadOpts {
            kv_dtype: Qwen4KvDtype::Q8,
            max_ctx: 512,
            ..Qwen4LoadOpts::default()
        },
    )
    .unwrap();
    let enc_a = ref_model.encode_image(&rgb_a).unwrap();
    let mut ref_st = ref_model.new_state(512).unwrap();
    ref_model
        .prefill_with_media(
            &mut ref_st,
            &expanded_ids,
            &[MediaPlacement {
                first_pos: media_items[0].first_pos as u32,
                image: &enc_a,
            }],
        )
        .unwrap();

    let out_cfg = OutputConfig {
        mode: Mode::Chat,
        tools: Vec::new(),
        tool_choice: req.tool_choice.clone(),
        parallel_tool_calls: req.parallel_tool_calls,
        stop: req.stop.clone(),
        forced_name_ids: Vec::new(),
        call_id_seed: 0,
        think_budget: None,
        loop_guard: None,
    };
    let mut out = ref_kit.family.output_for_request(
        Arc::clone(&ref_kit.specials),
        Arc::clone(&ref_kit.table),
        out_cfg,
        &req,
    );
    let mut folded = Folded::default();
    let mut pending: Option<u32> = None;
    let mut generated = 0u32;
    while generated < 8 {
        match out.next() {
            Next::End => break,
            Next::Force(tok) => {
                if let Some(p) = pending.take() {
                    ref_model.decode_step(&mut ref_st, p).unwrap();
                }
                pending = Some(tok);
                generated += 1;
                for ev in out.push(tok) {
                    folded.push(&ev);
                }
            }
            Next::Free => {
                if let Some(p) = pending.take() {
                    ref_model.decode_step(&mut ref_st, p).unwrap();
                }
                let tok = ref_model.argmax(&ref_st).unwrap();
                pending = Some(tok);
                generated += 1;
                for ev in out.push(tok) {
                    folded.push(&ev);
                }
            }
        }
    }
    if out.ended().is_none() {
        for ev in out.finish(Finish::Length) {
            folded.push(&ev);
        }
    }

    let got_content = resp_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert_eq!(
        got_content, folded.content,
        "HTTP multimodal output must match direct Qwen4Model::prefill_with_media"
    );

    // Also verify the image embedding actually affects the model's logits (not ignored!).
    let (rgb_b, _) = make_test_png_data_url(8, 16, 99);
    let enc_b = ref_model.encode_image(&rgb_b).unwrap();
    let mut st_a = ref_model.new_state(512).unwrap();
    ref_model
        .prefill_with_media(
            &mut st_a,
            &expanded_ids,
            &[MediaPlacement {
                first_pos: media_items[0].first_pos as u32,
                image: &enc_a,
            }],
        )
        .unwrap();
    let mut st_b = ref_model.new_state(512).unwrap();
    ref_model
        .prefill_with_media(
            &mut st_b,
            &expanded_ids,
            &[MediaPlacement {
                first_pos: media_items[0].first_pos as u32,
                image: &enc_b,
            }],
        )
        .unwrap();
    let la = ref_model.logits_f32(&st_a).unwrap();
    let lb = ref_model.logits_f32(&st_b).unwrap();
    let img_delta = model_qwen4::max_abs_diff(&la, &lb);
    assert!(
        img_delta > 1e-4,
        "different images must produce different logits, got delta={img_delta}"
    );

    server.abort();
    let mut engine = ready.engine;
    engine.shutdown_and_join();
}

#[tokio::test]
async fn disable_vision_flag_skips_vision_weights_and_rejects_images_cleanly() {
    let cfg = toy_multimodal_qwen4_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen multimodal pack");
    write_toy_tiktoken_files(pack.path());
    let dir = pack.path().to_str().unwrap();

    // 1. CLI preflight with and without --disable-vision both succeed, and --disable-vision skips vision billing.
    let pre_on = run_bin(&[
        "preflight",
        "--model",
        dir,
        "--ctx-size",
        "256",
        "--max-resident-mem",
        "4GB",
    ]);
    assert_eq!(pre_on.status.code(), Some(0));
    let pre_off = run_bin(&[
        "preflight",
        "--model",
        dir,
        "--ctx-size",
        "256",
        "--max-resident-mem",
        "4GB",
        "--disable-vision",
    ]);
    assert_eq!(pre_off.status.code(), Some(0));

    // 2. Direct Qwen4Core loaded with disable_vision = true rejects MediaItem with MediaUnsupported.
    let bk = Arc::new(metal().expect("metal"));
    let model_novis = Qwen4Model::load_arc_with_vision(
        bk,
        pack.path(),
        &Qwen4LoadOpts {
            max_ctx: 256,
            ..Qwen4LoadOpts::default()
        },
        true,
    )
    .expect("load with disable_vision");
    assert!(!model_novis.has_vision());
    let mut core_novis = Qwen4Core::new(
        model_novis,
        256,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
    )
    .unwrap();
    let dummy_img = MediaItem {
        first_pos: 0,
        rows: 8,
        cols: 16,
        pixels: vec![0; 8 * 16 * 3],
        sha256: [0; 32],
    };
    assert!(matches!(
        core_novis.media(0, &[dummy_img]),
        Err(CoreError::MediaUnsupported { slot: 0, count: 1 })
    ));

    // 3. Boot HTTP server with --disable-vision: text requests return 200, image requests return 400!
    let served_id = "qwen4-toy-novis";
    let argv = vec![
        "--serve".to_owned(),
        "--model".to_owned(),
        dir.to_owned(),
        "--host".to_owned(),
        "127.0.0.1".to_owned(),
        "--port".to_owned(),
        "18696".to_owned(),
        "--ctx-size".to_owned(),
        "256".to_owned(),
        "--max-concurrent".to_owned(),
        "1".to_owned(),
        "--max-resident-mem".to_owned(),
        "4GB".to_owned(),
        "--disable-vision".to_owned(),
    ];
    let mut args = parse_serve_with_env(&argv, |_| None).expect("parse serve args");
    args.served_id = served_id.to_owned();
    assert!(args.disable_vision_explicit);

    let metrics = Arc::new(Metrics::new(args.ctx_size, args.max_concurrent));
    let ready = boot::load(&args, PackKind::Qwen4, Arc::clone(&metrics))
        .expect("boot::load with --disable-vision");
    assert_eq!(ready.kit.media_spec, serve::media::MediaSpec::Qwen4(None));

    let state = Arc::new(AppState::new(served_id.to_owned(), None, metrics));
    state.set_ready(ready.kit.into_serving(ready.engine.scheduler()));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = router(Arc::clone(&state));
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Text-only request -> HTTP 200.
    let text_req = json!({
        "model": served_id,
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.0,
        "max_tokens": 4,
        "reasoning_effort": "off",
    });
    let (st_txt, _, body_txt) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&text_req.to_string()),
    )
    .await;
    assert_eq!(st_txt, 200, "text request should succeed: {body_txt}");

    // Image request -> clean HTTP 400 (never leaking base64 bytes).
    let (_, url_img) = make_test_png_data_url(8, 16, 3);
    let secret_b64 = url_img.split(',').nth(1).unwrap();
    let img_req = json!({
        "model": served_id,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe"},
                {"type": "image_url", "image_url": {"url": url_img}},
            ]
        }],
        "temperature": 0.0,
        "max_tokens": 4,
    });
    let (st_img, _, body_img) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&img_req.to_string()),
    )
    .await;
    assert_eq!(
        st_img, 400,
        "image request with --disable-vision must return 400: {body_img}"
    );
    assert!(
        !body_img.contains(secret_b64),
        "error response must never leak image bytes: {body_img}"
    );

    server.abort();
    let mut engine = ready.engine;
    engine.shutdown_and_join();
}
