#![cfg(target_os = "macos")]
//! Toy end-to-end tests for Task 4 (`n1-fast-dflash`):
//! - Exact `bill.rs` byte & buffer match for `Int8` drafter (`--drafter-dtype i8`), `Bf16` drafter
//!   (`--drafter-dtype bf16`), and optional `dflash2/hot_vocab.json` (`HotDraftHead` over `T8`
//!   `HrnaxDenseLinear`).
//! - `--serve` with `dflash2/hot_vocab.json` drafts (`draft_n > 0`) and matches `enable_drafter: false`
//!   (`drafted == plain`).
//! - Corrupt `dflash2/hot_vocab.json` exits 78.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use model_inkling2::toypack::write_toy_hrnax_pack;
use serde_json::Value;
use serve::inkling::{PrecisionArgs, load_model_with_precision};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_hivengine"))
}

fn p(d: &Path) -> &str {
    d.to_str().unwrap()
}

fn write_toy_drafter(pack_dir: &Path, seed: u64) {
    let pin = dflash::Pin {
        name: "toy-inkling-dflash2",
        num_layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        intermediate: 96,
        sliding_window: 64,
        rope_theta: 10_000.0,
        rms_eps: 1e-6,
        block_size: 8,
        conv_group: 16,
        selector_rank: 8,
        selector_top_k: 4,
    };
    let facts = dflash::TargetFacts {
        tap_ids: vec![1, 3, 5, 6],
        tap_width: 128,
        hidden: 128,
        vocab_rows: 200_064,
        valid_vocab: 200_058,
        mask_id: model_inkling2::INKLING2_MASK_ID,
        softcap: Some(dflash::Softcap {
            cap: 30.0,
            mode: dflash::SoftcapMode::AfterCorrection,
        }),
        embedding: dflash::Embedding::Normed,
    };
    let cfg_val = dflash::testkit::tiny::config_json(&pin, &facts);
    let cfg_bytes = serde_json::to_vec(&cfg_val).unwrap();
    let cfg = dflash::config::admit_config(&cfg_bytes, &pin, &facts).expect("toy drafter admits");
    let tensors = dflash::testkit::tiny::random_tensors(&cfg, seed);
    dflash::testkit::tiny::write_drafter(&pack_dir.join("dflash2"), &cfg_val, &tensors, "BF16");
}

#[test]
fn drafter_int8_and_hot_vocab_match_bill_exact() {
    let d = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(d.path(), 51, &[]).unwrap();
    write_toy_drafter(d.path(), 52);

    // 1. BF16 baseline load vs bill.
    let bf16 = load_model_with_precision(
        d.path(),
        512,
        1,
        8 << 30,
        false,
        PrecisionArgs {
            kv_dtype: None,
            act_dtype: None,
            drafter_dtype: Some(serve::cli::DrafterDtype::Bf16),
        },
    )
    .unwrap();
    let bf16_bill = bf16.bill.term("drafter.weights").unwrap().clone();
    assert_eq!(bf16.report.drafter_weights_bytes, bf16_bill.exact);
    assert_eq!(bf16.report.drafter_buffers, bf16_bill.buffers);
    drop(bf16);

    // 2. Default INT8 drafter load vs bill (smaller exact bytes than BF16).
    let i8 = load_model_with_precision(d.path(), 512, 1, 8 << 30, false, PrecisionArgs::default())
        .unwrap();
    let i8_bill = i8.bill.term("drafter.weights").unwrap().clone();
    assert_eq!(i8.report.drafter_weights_bytes, i8_bill.exact);
    assert_eq!(i8.report.drafter_buffers, i8_bill.buffers);
    assert!(i8.report.drafter_weights_bytes < bf16_bill.exact);
    drop(i8);

    // 3. INT8 drafter + hot_vocab.json (`HotDraftHead` 3 Buffers) vs bill.
    let hot_ids: Vec<u32> = (0..1024u32).map(|i| (i * 193) % 200_058).collect();
    std::fs::write(
        d.path().join("dflash2/hot_vocab.json"),
        serde_json::to_vec(&hot_ids).unwrap(),
    )
    .unwrap();
    let hot = load_model_with_precision(d.path(), 512, 1, 8 << 30, false, PrecisionArgs::default())
        .unwrap();
    let hot_bill = hot.bill.term("drafter.weights").unwrap();
    assert_eq!(hot.report.drafter_weights_bytes, hot_bill.exact);
    assert_eq!(hot.report.drafter_buffers, hot_bill.buffers);
    assert_eq!(hot.report.drafter_buffers, i8_bill.buffers + 3);
    assert!(hot.drafter.as_ref().unwrap().hot_head.is_some());
}

#[test]
fn serve_with_hot_vocab_drafts_matches_plain_and_refuses_bad_hot_vocab() {
    struct Guard(std::process::Child);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let d = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(d.path(), 61, &[]).unwrap();
    write_toy_drafter(d.path(), 62);
    // Include special/chat tokens + spread regular tokens across 0..200_058.
    let mut hot_ids: Vec<u32> = (0..2048u32).collect();
    hot_ids.extend(199_998..200_058u32);
    std::fs::write(
        d.path().join("dflash2/hot_vocab.json"),
        serde_json::to_vec(&hot_ids).unwrap(),
    )
    .unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let home = tempfile::tempdir().unwrap();
    let key = "inkling-hot-vocab-key";
    let mut child = bin()
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
        .env("HOME", home.path())
        .env("TMPDIR", home.path())
        .env("HIVENGINE_API_KEY", key)
        .args([
            "--serve",
            "--model",
            p(d.path()),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--api-key-env",
            "HIVENGINE_API_KEY",
            "--ctx-size",
            "512",
            "--max-concurrent",
            "1",
            "--max-resident-mem",
            "8GB",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --serve with hot_vocab");
    let err = child.stderr.take().unwrap();
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let lines_bg = Arc::clone(&lines);
    std::thread::spawn(move || {
        for line in BufReader::new(err).lines().map_while(Result::ok) {
            lines_bg.lock().unwrap().push(line);
        }
    });
    let mut srv = Guard(child);

    let wait_for = |srv: &mut Guard, needle: &str, timeout: Duration| -> bool {
        let t0 = Instant::now();
        while t0.elapsed() < timeout {
            if lines.lock().unwrap().iter().any(|l| l.contains(needle)) {
                return true;
            }
            if srv.0.try_wait().unwrap().is_some() {
                std::thread::sleep(Duration::from_millis(50));
                return lines.lock().unwrap().iter().any(|l| l.contains(needle));
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    };
    let stderr = || lines.lock().unwrap().join("\n");

    assert!(
        wait_for(&mut srv, "model ready", Duration::from_secs(60)),
        "server did not become ready:\n{}",
        stderr()
    );
    assert!(
        stderr().contains("INT8, hot "),
        "expected INT8 + hot log line:\n{}",
        stderr()
    );

    let send_http = |body: String| -> (String, String) {
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        let (h, b) = raw.split_once("\r\n\r\n").expect("HTTP response");
        (h.to_owned(), b.to_owned())
    };

    let req_on = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 10,
        "temperature": 0.0,
    })
    .to_string();
    let (h_on, b_on) = send_http(req_on);
    assert!(h_on.starts_with("HTTP/1.1 200 "), "{h_on}\n{b_on}");
    let v_on: Value = serde_json::from_str(&b_on).unwrap();
    let draft_n = v_on["usage"]["timings"]["draft_n"].as_u64().unwrap();
    assert!(draft_n > 0, "expected drafting on: {v_on}");

    let req_off = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 10,
        "temperature": 0.0,
        "enable_drafter": false,
    })
    .to_string();
    let (h_off, b_off) = send_http(req_off);
    assert!(h_off.starts_with("HTTP/1.1 200 "), "{h_off}\n{b_off}");
    let v_off: Value = serde_json::from_str(&b_off).unwrap();
    assert_eq!(v_off["usage"]["timings"]["draft_n"], 0);
    assert_eq!(v_on["choices"], v_off["choices"], "drafted == plain");
    assert_eq!(
        v_on["usage"]["completion_tokens"],
        v_off["usage"]["completion_tokens"]
    );

    Command::new("/bin/kill")
        .args(["-TERM", &srv.0.id().to_string()])
        .status()
        .unwrap();
    let _ = srv.0.wait();

    // Corrupt hot_vocab.json with duplicate ID -> exits 78.
    std::fs::write(d.path().join("dflash2/hot_vocab.json"), b"[1, 2, 1]").unwrap();
    let bad_port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let o = bin()
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
        .env("HOME", home.path())
        .env("TMPDIR", home.path())
        .args([
            "--serve",
            "--model",
            p(d.path()),
            "--host",
            "127.0.0.1",
            "--port",
            &bad_port.to_string(),
            "--ctx-size",
            "256",
            "--max-resident-mem",
            "8GB",
        ])
        .output()
        .expect("run bad hot_vocab");
    let bad_err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(
        o.status.code(),
        Some(78),
        "bad hot_vocab must exit 78:\n{bad_err}"
    );
    assert!(bad_err.contains("hot_vocab.json"), "{bad_err}");
}
