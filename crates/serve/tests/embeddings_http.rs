#![forbid(unsafe_code)]
//! Integration tests for EmbeddingGemma 2 (`embedding_gemma2`) CLI, `admit`, `preflight`,
//! `/v1/embeddings` HTTP contract, `--lazy` + `--idle-unload-secs` lifecycle, and real-pack
//! EG0 oracle parity (`#[ignore]`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use gpu_rt::Elem;
use half::bf16;
use http_body_util::BodyExt;
use model_embeddinggemma2::{cosine_similarity, max_abs_diff};
use ops::q8_g64::pack_q8_g64_cpu;
use safetensors_mmap::testkit::{u16_bytes, write_shard};
use serde::Deserialize;
use serde_json::{Value, json};
use serve::cli::{
    ApiKey, CliError, DEFAULT_EMBEDDING_DIMENSIONS, DEFAULT_IDLE_UNLOAD_SECS,
    MAX_EMBEDDING_DIMENSIONS, MIN_EMBEDDING_DIMENSIONS, parse_serve_with_env,
};
use serve::embed_core::{EmbedConfig, EmbedCore, decode_f32_le_base64};
use serve::exit::EXIT_USAGE;
use serve::http::embeddings::{EmbedAppState, embeddings_router};
use serve::lazy_host::LazyHostConfig;
use serve::metrics::PROMETHEUS_CONTENT_TYPE;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tower::ServiceExt;

const BIN: &str = env!("CARGO_BIN_EXE_hivengine");

fn empty_env(_: &str) -> Option<String> {
    None
}

// ---------------------------------------------------------------------------
// Synthetic EmbeddingGemma 2 toy pack builder (2L, H=64, D_emb=768, vocab=64)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn uniform(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(scale)).collect()
    }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let bits: Vec<u16> = vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    u16_bytes(&bits)
}

fn u32_vec_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|w| w.to_le_bytes()).collect()
}

struct OwnedTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

/// Builds a compact, valid 2-layer Q8G64 EmbeddingGemma 2 pack (`embedding_dim = 768`) with a
/// minimal WordLevel `tokenizer.json` and `config_sentence_transformers.json`.
fn build_toy_eg2_pack(dir: &Path) {
    let config_json = r#"{
  "model_type": "embedding_gemma2",
  "quantization": {"bits": 8, "group_size": 64, "mode": "affine"},
  "text_config": {
    "model_type": "embedding_gemma2_text",
    "vocab_size": 64,
    "hidden_size": 64,
    "hidden_size_per_layer_input": 64,
    "intermediate_size": 128,
    "embedding_dim": 768,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "sliding_window": 4,
    "rms_norm_eps": 1e-6,
    "hidden_activation": "gelu_pytorch_tanh",
    "attention_bias": false,
    "max_position_embeddings": 1024,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
    "layer_types": ["sliding_attention", "full_attention"],
    "per_layer_config": {
      "01": {
        "head_dim": 128,
        "num_key_value_heads": 1
      }
    },
    "rope_parameters": {
      "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
      "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"}
    }
  }
}"#;
    std::fs::write(dir.join("config.json"), config_json).unwrap();
    std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
    std::fs::write(
        dir.join("1_Pooling/config.json"),
        r#"{"embedding_dimension": 768, "pooling_mode": "mean", "include_prompt": true}"#,
    )
    .unwrap();

    // Minimal WordLevel tokenizer with <pad>=0, <eos>=1, <bos>=2, <unk>=3, plus common test words.
    let mut vocab = serde_json::Map::new();
    let tokens = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "hello",
        "world",
        "rust",
        "metal",
        "embeddings",
        "task:",
        "search",
        "result",
        "|",
        "query:",
        "title:",
        "none",
        "text:",
        "code",
        "retrieval",
        "architecture",
        "notes",
        "ferro",
        "lowatt",
        "fast",
        "local",
        "inference",
    ];
    for (idx, tok) in tokens.iter().enumerate() {
        vocab.insert((*tok).to_owned(), json!(idx));
    }
    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": {"type": "Lowercase"},
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}}
            ],
            "pair": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
                {"SpecialToken": {"id": "<eos>", "type_id": 1}}
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]},
                "<eos>": {"id": "<eos>", "ids": [1], "tokens": ["<eos>"]}
            }
        },
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tokenizer_json).unwrap(),
    )
    .unwrap();

    struct ToyBuilder {
        rng: Rng,
        tensors: Vec<OwnedTensor>,
    }

    impl ToyBuilder {
        fn add_linear(&mut self, base: &str, out_f: usize, in_f: usize, scale: f32) {
            let dense = self.rng.vec(out_f * in_f, scale);
            let packed = pack_q8_g64_cpu(&dense, out_f, in_f, Elem::BF16);
            self.tensors.push(OwnedTensor {
                name: format!("{base}.weight"),
                dtype: "U32",
                shape: vec![out_f as u64, (in_f / 4) as u64],
                bytes: u32_vec_bytes(&packed.weight),
            });
            self.tensors.push(OwnedTensor {
                name: format!("{base}.scales"),
                dtype: "BF16",
                shape: vec![out_f as u64, (in_f / 64) as u64],
                bytes: bf16_bytes(&packed.scales),
            });
            self.tensors.push(OwnedTensor {
                name: format!("{base}.biases"),
                dtype: "BF16",
                shape: vec![out_f as u64, (in_f / 64) as u64],
                bytes: bf16_bytes(&packed.biases),
            });
        }

        fn add_norm(&mut self, name: &str, len: usize, center: f32) {
            let w: Vec<f32> = (0..len).map(|_| center + self.rng.uniform(0.25)).collect();
            self.tensors.push(OwnedTensor {
                name: name.to_owned(),
                dtype: "BF16",
                shape: vec![len as u64],
                bytes: bf16_bytes(&w),
            });
        }
    }

    let mut b = ToyBuilder {
        rng: Rng::new(0xE630_2026_1203),
        tensors: Vec::new(),
    };

    b.add_linear("language_model.embed_tokens", 64, 64, 0.15);
    b.add_linear(
        "language_model.ple.per_layer_model_projection",
        128,
        64,
        0.12,
    );
    b.add_norm(
        "language_model.ple.per_layer_projection_norm.weight",
        64,
        1.2,
    );
    b.add_norm("language_model.norm.weight", 64, 1.5);
    b.add_linear("language_model.embedding_projection", 768, 64, 0.12);

    for (i, &(hd, nkv)) in [(64usize, 2usize), (128usize, 1usize)].iter().enumerate() {
        let q_dim = 4 * hd;
        let kv_dim = nkv * hd;
        let base = format!("language_model.layers.{i}");
        b.add_norm(&format!("{base}.input_layernorm.weight"), 64, 1.0);
        b.add_norm(&format!("{base}.post_attention_layernorm.weight"), 64, 1.0);
        b.add_norm(&format!("{base}.pre_feedforward_layernorm.weight"), 64, 1.0);
        b.add_norm(
            &format!("{base}.post_feedforward_layernorm.weight"),
            64,
            1.0,
        );
        b.tensors.push(OwnedTensor {
            name: format!("{base}.layer_scalar"),
            dtype: "BF16",
            shape: vec![1],
            bytes: bf16_bytes(&[0.95 - 0.05 * i as f32]),
        });
        b.add_linear(&format!("{base}.self_attn.q_proj"), q_dim, 64, 0.1);
        b.add_linear(&format!("{base}.self_attn.k_proj"), kv_dim, 64, 0.1);
        b.add_linear(&format!("{base}.self_attn.v_proj"), kv_dim, 64, 0.1);
        b.add_linear(&format!("{base}.self_attn.o_proj"), 64, q_dim, 0.1);
        b.add_norm(&format!("{base}.self_attn.q_norm.weight"), hd, 1.0);
        b.add_norm(&format!("{base}.self_attn.k_norm.weight"), hd, 1.0);
        b.add_linear(&format!("{base}.mlp.gate_proj"), 128, 64, 0.1);
        b.add_linear(&format!("{base}.mlp.up_proj"), 128, 64, 0.1);
        b.add_linear(&format!("{base}.mlp.down_proj"), 64, 128, 0.1);
        b.add_linear(
            &format!("{base}.ple_block.per_layer_input_gate"),
            64,
            64,
            0.1,
        );
        b.add_linear(
            &format!("{base}.ple_block.per_layer_projection"),
            64,
            64,
            0.1,
        );
        b.add_norm(
            &format!("{base}.ple_block.post_per_layer_input_norm.weight"),
            64,
            1.0,
        );
    }

    // Add dummy vision/audio tensors to verify text-only skip reporting in `admit`.
    b.tensors.push(OwnedTensor {
        name: "vision_tower.dummy.weight".to_owned(),
        dtype: "BF16",
        shape: vec![8],
        bytes: bf16_bytes(&[0.0; 8]),
    });
    b.tensors.push(OwnedTensor {
        name: "audio_tower.dummy.weight".to_owned(),
        dtype: "BF16",
        shape: vec![8],
        bytes: bf16_bytes(&[0.0; 8]),
    });

    let specs: Vec<(&str, &str, &[u64], &[u8])> = b
        .tensors
        .iter()
        .map(|t| {
            (
                t.name.as_str(),
                t.dtype,
                t.shape.as_slice(),
                t.bytes.as_slice(),
            )
        })
        .collect();
    write_shard(&dir.join("model.safetensors"), &specs, &[]);
}

// ---------------------------------------------------------------------------
// Minimal zero-dep HTTP/1.1 loopback client for real TCP tests
// ---------------------------------------------------------------------------

async fn http_request_tcp(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    auth_bearer: Option<&str>,
) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).await.expect("connect loopback");
    let body_bytes = body.unwrap_or(&[]);
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    if let Some(tok) = auth_bearer {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).await.unwrap();
    }
    stream.flush().await.unwrap();

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.unwrap();
    let split = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP header separator");
    let header_str = String::from_utf8(resp[..split].to_vec()).unwrap();
    let status_line = header_str.lines().next().unwrap();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let resp_body = resp[split + 4..].to_vec();
    (status, header_str, resp_body)
}

async fn send_oneshot(
    app: &axum::Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
    bearer: Option<&str>,
) -> (StatusCode, String, Vec<u8>) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(tok) = bearer {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let req = if let Some(v) = body {
        builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_vec(&v).unwrap()))
            .unwrap()
    } else {
        builder.body(Body::empty()).unwrap()
    };
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    (status, ct, bytes)
}

// ---------------------------------------------------------------------------
// 1. CLI flag parsing tests (unconditional)
// ---------------------------------------------------------------------------

#[test]
fn eg2_cli_flags_defaults_ranges_and_errors() {
    assert_eq!(DEFAULT_EMBEDDING_DIMENSIONS, 768);
    assert_eq!(MIN_EMBEDDING_DIMENSIONS, 64);
    assert_eq!(MAX_EMBEDDING_DIMENSIONS, 768);
    assert_eq!(DEFAULT_IDLE_UNLOAD_SECS, 0);

    let default = parse_serve_with_env(&["--serve", "--model", "/m", "--port", "18663"], empty_env)
        .expect("minimal flags parse");
    assert_eq!(default.dimensions, 768);
    assert!(default.disable_vision);
    assert!(default.disable_audio);
    assert!(!default.lazy);
    assert_eq!(default.idle_unload_secs, 0);

    let full = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/models/embeddinggemma-2-8bit",
            "--port",
            "18663",
            "--dimensions",
            "512",
            "--disable-vision",
            "--disable-audio",
            "--lazy",
            "--idle-unload-secs",
            "300",
        ],
        empty_env,
    )
    .expect("all EG2 flags parse");
    assert_eq!(full.dimensions, 512);
    assert!(full.disable_vision);
    assert!(full.disable_audio);
    assert!(full.lazy);
    assert_eq!(full.idle_unload_secs, 300);

    // Valid dimension bounds.
    for dims in ["64", "128", "256", "512", "768"] {
        let p = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "18663",
                "--dimensions",
                dims,
            ],
            empty_env,
        )
        .unwrap();
        assert_eq!(p.dimensions, dims.parse::<usize>().unwrap());
    }

    // Invalid dimension values.
    for bad in ["0", "63", "769", "-1", "+128", "abc", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "18663",
                "--dimensions",
                bad,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--dimensions".to_owned()));
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // Invalid --idle-unload-secs values.
    for bad in ["-1", "+10", "5s", "abc", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "18663",
                "--idle-unload-secs",
                bad,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--idle-unload-secs".to_owned()));
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // Duplicate flags rejected.
    for (flag, argv) in [
        (
            "--dimensions",
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "18663",
                "--dimensions",
                "256",
                "--dimensions",
                "512",
            ][..],
        ),
        (
            "--lazy",
            &[
                "--serve", "--model", "/m", "--port", "18663", "--lazy", "--lazy",
            ],
        ),
        (
            "--disable-vision",
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "18663",
                "--disable-vision",
                "--disable-vision",
            ],
        ),
        (
            "--disable-audio",
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "18663",
                "--disable-audio",
                "--disable-audio",
            ],
        ),
        (
            "--idle-unload-secs",
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "18663",
                "--idle-unload-secs",
                "10",
                "--idle-unload-secs",
                "20",
            ],
        ),
    ] {
        let err = parse_serve_with_env(argv, empty_env).unwrap_err();
        assert_eq!(err, CliError::BadValue(flag.to_owned()));
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // Pass 1 still beats Pass 2.
    let err = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "18663",
            "--dimensions",
            "9999",
            "--bogus",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err, CliError::UnknownFlag("--bogus".to_owned()));
}

// ---------------------------------------------------------------------------
// 2. CLI `admit` & `preflight` auto-detection on synthetic EG2 pack
// ---------------------------------------------------------------------------

#[test]
fn cli_admit_and_preflight_auto_detect_eg2_toy() {
    let dir = TempDir::new().unwrap();
    build_toy_eg2_pack(dir.path());
    let dir_str = dir.path().to_str().unwrap();

    // Text admit
    let o = Command::new(BIN).args(["admit", dir_str]).output().unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    assert_eq!(o.status.code(), Some(0), "stdout={out}");
    assert!(out.contains("arch     embedding_gemma2"), "{out}");
    assert!(out.contains("q8_g64"), "{out}");
    assert!(out.contains("vision=true"), "{out}");
    assert!(out.contains("audio=true"), "{out}");
    assert!(out.lines().last() == Some("ADMITTED"), "{out}");

    // JSON admit
    let o = Command::new(BIN)
        .args(["admit", dir_str, "--json"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0));
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["status"], "ADMITTED");
    assert_eq!(v["model_type"], "embedding_gemma2");
    assert_eq!(v["weight_format"], "q8_g64");
    assert_eq!(v["disable_vision"], true);
    assert_eq!(v["disable_audio"], true);
    assert_eq!(v["vision_tensors"], 1);
    assert_eq!(v["audio_tensors"], 1);
    assert!(v["text_weight_bytes"].as_u64().unwrap() > 0);

    // Preflight OK with generous budget
    let o = Command::new(BIN)
        .args(["preflight", "--model", dir_str, "--max-resident-mem", "4GB"])
        .output()
        .unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    let err = String::from_utf8(o.stderr).unwrap();
    assert_eq!(o.status.code(), Some(0), "stdout={out}\nstderr={err}");
    assert!(out.contains("embedding_gemma2"), "{out}");
    assert!(out.contains("PREFLIGHT OK"), "{out}");

    // Preflight REFUSED with tiny budget (exit 3)
    let o = Command::new(BIN)
        .args([
            "preflight",
            "--model",
            dir_str,
            "--max-resident-mem",
            "1MiB",
        ])
        .output()
        .unwrap();
    let err = String::from_utf8(o.stderr).unwrap();
    assert_eq!(o.status.code(), Some(3), "stderr={err}");
    assert!(err.contains("PREFLIGHT REFUSED"), "{err}");

    // Broken EG2 pack -> REFUSED exit 1
    let bad = TempDir::new().unwrap();
    std::fs::copy(
        dir.path().join("config.json"),
        bad.path().join("config.json"),
    )
    .unwrap();
    write_shard(
        &bad.path().join("model.safetensors"),
        &[(
            "language_model.norm.weight",
            "BF16",
            &[64],
            &bf16_bytes(&[1.0; 64]),
        )],
        &[],
    );
    let o = Command::new(BIN)
        .args(["admit", bad.path().to_str().unwrap()])
        .output()
        .unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    assert_eq!(o.status.code(), Some(1), "{out}");
    assert_eq!(out.lines().last(), Some("REFUSED"), "{out}");
}

// ---------------------------------------------------------------------------
// 3. Synthetic HTTP contract + lazy load + idle unload + reload tests
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
#[tokio::test]
async fn synthetic_embeddings_http_contract_and_lazy_lifecycle() {
    let dir = TempDir::new().unwrap();
    build_toy_eg2_pack(dir.path());

    let core = Arc::new(
        EmbedCore::from_config(EmbedConfig {
            model_dir: dir.path().to_path_buf(),
            served_id: "toy-eg2-8bit".to_owned(),
            default_dimensions: 768,
            disable_vision: true,
            disable_audio: true,
            lazy: LazyHostConfig::lazy(Some(Duration::from_millis(250))),
        })
        .expect("build EmbedCore"),
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let reaper = core.spawn_reaper(Duration::from_millis(40), shutdown_rx);
    let app = embeddings_router(Arc::new(EmbedAppState::new(Arc::clone(&core), None)));

    // 1. GET /health starts unloaded in lazy mode.
    let (st, _, raw) = send_oneshot(&app, Method::GET, "/health", None, None).await;
    assert_eq!(st, StatusCode::OK);
    let h: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(h["ok"], true);
    assert_eq!(h["mode"], "live");
    assert_eq!(h["model"], "toy-eg2-8bit");
    assert_eq!(h["dimensions"], 768);
    assert_eq!(h["loaded"], false);
    assert_eq!(h["lazy"], true);
    assert_eq!(h["activeLeases"], 0);
    assert_eq!(h["loadCount"], 0);
    assert_eq!(h["unloadCount"], 0);
    assert!(h["error"].is_null());

    // 2. GET /v1/models
    let (st, _, raw) = send_oneshot(&app, Method::GET, "/v1/models", None, None).await;
    assert_eq!(st, StatusCode::OK);
    let m: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(m["object"], "list");
    assert_eq!(
        m["data"][0],
        json!({"id": "toy-eg2-8bit", "object": "model", "owned_by": "ferro"})
    );

    // 3. Invalid requests return 400 and do NOT trigger cold load.
    let bad_bodies = [
        json!({}),
        json!({"input": ""}),
        json!({"input": []}),
        json!({"input": [""]}),
        json!({"input": [[]]}),
        json!({"input": "hello", "dimensions": 32}),
        json!({"input": "hello", "dimensions": 769}),
        json!({"input": "hello", "encoding_format": "int8"}),
        json!({"input": "hello", "prompt_name": "NoSuchPrompt"}),
        json!({"input": [-1, 2]}),
        json!({"input": [2, 9999]}),
        json!({"input": [2, 4, 1], "prompt_name": "SearchQuery"}),
    ];
    for bad in bad_bodies {
        let (st, _, _) = send_oneshot(&app, Method::POST, "/v1/embeddings", Some(bad), None).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
    }
    assert!(
        !core.status().loaded,
        "400 requests must not trigger lazy load"
    );

    // 4. First valid POST /v1/embeddings (single string, default 768d) triggers lazy load.
    let (st, _, raw) = send_oneshot(
        &app,
        Method::POST,
        "/v1/embeddings",
        Some(json!({"input": "hello world", "model": "custom-echo"})),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let r1: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(r1["object"], "list");
    assert_eq!(r1["model"], "custom-echo");
    assert_eq!(r1["data"].as_array().unwrap().len(), 1);
    assert_eq!(r1["data"][0]["object"], "embedding");
    assert_eq!(r1["data"][0]["index"], 0);
    let vec_768: Vec<f32> = r1["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(vec_768.len(), 768);
    let norm: f32 = vec_768.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "unit norm: {norm}");
    assert_eq!(r1["usage"]["prompt_tokens"], 4); // <bos> hello world <eos>
    assert_eq!(r1["usage"]["total_tokens"], 4);

    let st_after = core.status();
    assert!(st_after.loaded);
    assert_eq!(st_after.load_count, 1);
    assert_eq!(st_after.unload_count, 0);

    // 5. string[] + dimensions=128 / 512 / 768 + base64 exact match
    for dims in [128usize, 512, 768] {
        let (st_f, _, raw_f) = send_oneshot(
            &app,
            Method::POST,
            "/v1/embeddings",
            Some(json!({
                "input": ["hello world", "rust metal embeddings"],
                "dimensions": dims,
                "encoding_format": "float"
            })),
            None,
        )
        .await;
        assert_eq!(st_f, StatusCode::OK);
        let rf: Value = serde_json::from_slice(&raw_f).unwrap();
        assert_eq!(rf["model"], "toy-eg2-8bit");
        assert_eq!(rf["data"].as_array().unwrap().len(), 2);

        let (st_b, _, raw_b) = send_oneshot(
            &app,
            Method::POST,
            "/embeddings",
            Some(json!({
                "input": ["hello world", "rust metal embeddings"],
                "dimensions": dims,
                "encoding_format": "base64"
            })),
            None,
        )
        .await;
        assert_eq!(st_b, StatusCode::OK);
        let rb: Value = serde_json::from_slice(&raw_b).unwrap();
        assert_eq!(rb["data"].as_array().unwrap().len(), 2);

        for idx in 0..2 {
            let vf: Vec<f32> = rf["data"][idx]["embedding"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let b64 = rb["data"][idx]["embedding"].as_str().unwrap();
            let vb = decode_f32_le_base64(b64).expect("decode base64 f32");
            assert_eq!(vf.len(), dims);
            assert_eq!(vb.len(), dims);
            assert!(
                max_abs_diff(&vf, &vb) < 1e-6,
                "base64 vs float mismatch at dims={dims} idx={idx}"
            );
        }
    }

    // 6. Token ID inputs: u32[] and u32[][]
    let (st, _, raw) = send_oneshot(
        &app,
        Method::POST,
        "/v1/embeddings",
        Some(json!({"input": [2, 4, 5, 1], "dimensions": 128})),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let rtok: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(rtok["data"].as_array().unwrap().len(), 1);
    assert_eq!(rtok["data"][0]["embedding"].as_array().unwrap().len(), 128);
    assert_eq!(rtok["usage"]["prompt_tokens"], 4);

    let (st, _, raw) = send_oneshot(
        &app,
        Method::POST,
        "/v1/embeddings",
        Some(json!({"input": [[2, 4, 1], [2, 5, 6, 1]], "dimensions": 128})),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let rtok2: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(rtok2["data"].as_array().unwrap().len(), 2);
    assert_eq!(rtok2["usage"]["prompt_tokens"], 7);

    // 7. prompt_name + title alter the embedded sequence cleanly
    let (st, _, raw_q) = send_oneshot(
        &app,
        Method::POST,
        "/v1/embeddings",
        Some(json!({
            "input": "ferro lowatt",
            "prompt_name": "SearchQuery",
            "dimensions": 128
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let rq: Value = serde_json::from_slice(&raw_q).unwrap();

    let (st, _, raw_d) = send_oneshot(
        &app,
        Method::POST,
        "/v1/embeddings",
        Some(json!({
            "input": "ferro lowatt",
            "prompt_name": "Document",
            "title": "architecture notes",
            "dimensions": 128
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let rd: Value = serde_json::from_slice(&raw_d).unwrap();
    let vq: Vec<f32> = rq["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    let vd: Vec<f32> = rd["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    assert!(
        max_abs_diff(&vq, &vd) > 1e-4,
        "SearchQuery vs Document+title must produce distinct embeddings"
    );

    // 8. GET /metrics exposes embed_requests_total, embed_tokens_total, embed_loaded
    let (st, ct, raw) = send_oneshot(&app, Method::GET, "/metrics", None, None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, PROMETHEUS_CONTENT_TYPE);
    let metrics_text = String::from_utf8(raw).unwrap();
    assert!(
        metrics_text.contains("embed_requests_total "),
        "{metrics_text}"
    );
    assert!(
        metrics_text.contains("embed_tokens_total "),
        "{metrics_text}"
    );
    assert!(metrics_text.contains("embed_loaded 1\n"), "{metrics_text}");

    // 9. Idle unload + clean reload returning identical vectors!
    let mut unloaded = false;
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let s = core.status();
        if !s.loaded && s.unload_count >= 1 {
            unloaded = true;
            break;
        }
    }
    assert!(
        unloaded,
        "reaper must unload idle model: {:?}",
        core.status()
    );

    let (st, _, raw) = send_oneshot(&app, Method::GET, "/metrics", None, None).await;
    assert_eq!(st, StatusCode::OK);
    let metrics_text = String::from_utf8(raw).unwrap();
    assert!(metrics_text.contains("embed_loaded 0\n"), "{metrics_text}");

    let (st, _, raw_reload) = send_oneshot(
        &app,
        Method::POST,
        "/v1/embeddings",
        Some(json!({"input": "hello world"})),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let rr: Value = serde_json::from_slice(&raw_reload).unwrap();
    let vec_reload: Vec<f32> = rr["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(core.status().load_count, 2);
    assert!(
        max_abs_diff(&vec_768, &vec_reload) < 1e-6,
        "reloaded vector must match initial vector"
    );

    let _ = shutdown_tx.send(true);
    let _ = reaper.await;
}

#[cfg(target_os = "macos")]
#[tokio::test]
async fn embeddings_auth_middleware_enforces_api_key() {
    let dir = TempDir::new().unwrap();
    build_toy_eg2_pack(dir.path());

    let core = Arc::new(
        EmbedCore::from_config(EmbedConfig {
            model_dir: dir.path().to_path_buf(),
            served_id: "toy-eg2-auth".to_owned(),
            default_dimensions: 768,
            disable_vision: true,
            disable_audio: true,
            lazy: LazyHostConfig::lazy(None),
        })
        .unwrap(),
    );
    let app = embeddings_router(Arc::new(EmbedAppState::new(
        core,
        Some(ApiKey::new("ferro-secret-key")),
    )));

    let (st, _, _) = send_oneshot(&app, Method::GET, "/health", None, None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let (st, _, _) = send_oneshot(&app, Method::GET, "/health", None, Some("wrong")).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let (st, _, _) =
        send_oneshot(&app, Method::GET, "/health", None, Some("ferro-secret-key")).await;
    assert_eq!(st, StatusCode::OK);

    let (st, _, _) = send_oneshot(
        &app,
        Method::POST,
        "/v1/embeddings",
        Some(json!({"input": "hello"})),
        Some("ferro-secret-key"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
}

// ---------------------------------------------------------------------------
// 4. Real-pack EG0 oracle parity & CLI integration tests (`#[ignore]`)
// ---------------------------------------------------------------------------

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
    let hdr = std::str::from_utf8(&bytes[hdr_start..hdr_start + hdr_len]).unwrap();
    assert!(hdr.contains("'<f4'") || hdr.contains("\"<f4\""));
    let shape_marker = "'shape': (";
    let s0 = hdr.find(shape_marker).unwrap() + shape_marker.len();
    let s1 = hdr[s0..].find(')').unwrap() + s0;
    let shape: Vec<usize> = hdr[s0..s1]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().unwrap())
        .collect();
    let data = &bytes[hdr_start + hdr_len..];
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
    cases: BTreeMap<String, OracleCase>,
}

#[derive(Deserialize)]
struct OracleCase {
    texts: Vec<String>,
}

#[test]
#[ignore]
fn real_pack_cli_admit_and_preflight() {
    let snap = snapshot_dir();
    assert!(
        snap.exists(),
        "cached snapshot missing at {}",
        snap.display()
    );
    let snap_str = snap.to_str().unwrap();

    // `hivengine admit <snapshot>`
    let o = Command::new(BIN)
        .args(["admit", snap_str])
        .output()
        .unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    let err = String::from_utf8(o.stderr).unwrap();
    assert_eq!(o.status.code(), Some(0), "stdout={out}\nstderr={err}");
    assert!(out.contains("ADMITTED"), "{out}");
    assert!(out.contains("851/1816"), "{out}");
    println!("[EG3-CLI] admit:\n{out}");

    // `hivengine admit <snapshot> --json`
    let o = Command::new(BIN)
        .args(["admit", snap_str, "--json"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0));
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["admitted_tensors"], 851);
    assert_eq!(v["total_tensors"], 1816);
    assert_eq!(v["text_weight_bytes"], 288_012_336);

    // `hivengine preflight --model <snapshot>`
    let o = Command::new(BIN)
        .args(["preflight", "--model", snap_str])
        .output()
        .unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    let err = String::from_utf8(o.stderr).unwrap();
    assert_eq!(o.status.code(), Some(0), "stdout={out}\nstderr={err}");
    assert!(out.contains("PREFLIGHT OK"), "{out}");
    println!("[EG3-CLI] preflight:\n{out}");

    // `hivengine preflight --model <snapshot> --max-resident-mem 1MiB` -> exit 3
    let o = Command::new(BIN)
        .args([
            "preflight",
            "--model",
            snap_str,
            "--max-resident-mem",
            "1MiB",
        ])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(3));
}

#[cfg(target_os = "macos")]
#[tokio::test]
#[ignore]
async fn real_pack_http_lazy_oracle_parity_and_reload() {
    let snap = snapshot_dir();
    let odir = oracle_dir();
    let oracle_json_path = odir.join("oracle.json");
    let oracle_npz_path = odir.join("oracle.npz");
    assert!(snap.exists(), "snapshot missing: {}", snap.display());
    assert!(oracle_json_path.exists(), "oracle.json missing");
    assert!(oracle_npz_path.exists(), "oracle.npz missing");

    let oracle: OracleJson =
        serde_json::from_slice(&std::fs::read(&oracle_json_path).unwrap()).unwrap();

    let core = Arc::new(
        EmbedCore::from_config(EmbedConfig {
            model_dir: snap,
            served_id: "embeddinggemma-2-8bit".to_owned(),
            default_dimensions: 768,
            disable_vision: true,
            disable_audio: true,
            lazy: LazyHostConfig::lazy(Some(Duration::from_secs(1))),
        })
        .expect("build real EmbedCore"),
    );

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    let reaper = core.spawn_reaper(Duration::from_millis(100), shutdown_rx.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = embeddings_router(Arc::new(EmbedAppState::new(Arc::clone(&core), None)));
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                while !*shutdown_rx.borrow() {
                    if shutdown_rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await;
    });

    // 1. Confirm `/health` starts with `loaded == false`.
    let (st, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
    assert_eq!(st, 200);
    let h0: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(h0["ok"], true);
    assert_eq!(h0["loaded"], false);
    assert_eq!(h0["lazy"], true);
    assert_eq!(h0["idleUnloadSecs"], 1);
    assert_eq!(h0["loadCount"], 0);
    assert_eq!(h0["unloadCount"], 0);
    println!("[EG3-HTTP] initial /health: {h0}");

    // 2. Send all 4 EG0 oracle cases at 768d & 512d in both `float` and `base64`!
    let mut worst_cos = 1.0f32;
    let mut first_single_query_768 = Vec::new();

    for case_name in ["single_query", "single_doc", "code_query", "batched_3"] {
        let case = &oracle.cases[case_name];
        for dims in [768usize, 512] {
            let (shape, want_flat) =
                read_npz_f32(&oracle_npz_path, &format!("{case_name}__emb_{dims}"));
            assert_eq!(shape, vec![case.texts.len(), dims]);

            for fmt in ["float", "base64"] {
                let payload = json!({
                    "input": case.texts,
                    "dimensions": dims,
                    "encoding_format": fmt,
                });
                let body = serde_json::to_vec(&payload).unwrap();
                let (st, _, raw) =
                    http_request_tcp(addr, "POST", "/v1/embeddings", Some(&body), None).await;
                assert_eq!(st, 200, "case={case_name} dims={dims} fmt={fmt}");
                let resp: Value = serde_json::from_slice(&raw).unwrap();
                let data = resp["data"].as_array().unwrap();
                assert_eq!(data.len(), case.texts.len());

                for (row_idx, row) in data.iter().enumerate() {
                    let got: Vec<f32> = if fmt == "float" {
                        row["embedding"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_f64().unwrap() as f32)
                            .collect()
                    } else {
                        decode_f32_le_base64(row["embedding"].as_str().unwrap())
                            .expect("decode base64")
                    };
                    let want = &want_flat[row_idx * dims..(row_idx + 1) * dims];
                    let cos = cosine_similarity(&got, want);
                    let err = max_abs_diff(&got, want);
                    worst_cos = worst_cos.min(cos);
                    assert!(
                        cos >= 0.9999,
                        "HTTP oracle parity failed: {case_name}[{row_idx}] {dims}d {fmt}: cos={cos:.8}, err={err:.6e}"
                    );
                    if case_name == "single_query" && dims == 768 && fmt == "float" {
                        first_single_query_768 = got;
                    }
                }
            }
        }
    }
    println!(
        "[EG3-HTTP] All 4 EG0 cases x (768d, 512d) x (float, base64) PASSED! worst_cosine={worst_cos:.8}"
    );

    // 3. Confirm `/health` reports loaded=true, loadCount=1, unloadCount=0.
    let (st, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
    assert_eq!(st, 200);
    let h1: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(h1["loaded"], true);
    assert_eq!(h1["loadCount"], 1);
    assert_eq!(h1["unloadCount"], 0);

    // 4. Wait > 1s and confirm idle reaper unloads weights (`loaded=false`, `unloadCount >= 1`).
    let mut h_unloaded = Value::Null;
    for _ in 0..35 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let (st, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
        assert_eq!(st, 200);
        let h: Value = serde_json::from_slice(&raw).unwrap();
        if h["loaded"] == false && h["unloadCount"].as_u64().unwrap_or(0) >= 1 {
            h_unloaded = h;
            break;
        }
    }
    assert_eq!(
        h_unloaded["loaded"], false,
        "model failed to idle-unload after 1s: {h_unloaded}"
    );
    assert!(h_unloaded["unloadCount"].as_u64().unwrap() >= 1);
    println!("[EG3-HTTP] idle-unloaded /health: {h_unloaded}");

    // 5. Follow-up request cleanly reloads (`loadCount >= 2`) and returns identical vector.
    let reload_body = serde_json::to_vec(&json!({
        "input": oracle.cases["single_query"].texts[0],
        "dimensions": 768,
    }))
    .unwrap();
    let (st, _, raw) =
        http_request_tcp(addr, "POST", "/v1/embeddings", Some(&reload_body), None).await;
    assert_eq!(st, 200);
    let r_reload: Value = serde_json::from_slice(&raw).unwrap();
    let reloaded_vec: Vec<f32> = r_reload["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    let reload_diff = max_abs_diff(&first_single_query_768, &reloaded_vec);
    assert!(
        reload_diff < 1e-6,
        "reloaded vector drifted: max_abs_diff={reload_diff:.6e}"
    );

    let (st, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
    assert_eq!(st, 200);
    let h2: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(h2["loaded"], true);
    assert!(h2["loadCount"].as_u64().unwrap() >= 2);
    println!("[EG3-HTTP] reloaded /health: {h2}, max_abs_diff={reload_diff:.6e}");

    let _ = shutdown_tx.send(true);
    let _ = reaper.await;
    let _ = server.await;
}
