#![cfg(target_os = "macos")]
//! End-to-end tests on the toy Inkling 2 HR-NAX pack (`model_inkling2::toypack`, random weights; never the real pack):
//! the by-hand `preflight`, `load` and `generate` run through the real admission, bill and loader; a seed gives the
//! same tokens; a wrong `model_type` exits 78; a toy config without its marker is refused by the pins.

use std::path::Path;
use std::process::{Command, Output};

use model_inkling2::toypack::write_toy_hrnax_pack;
use serde_json::Value;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_hivengine"))
}

fn run(args: &[&str]) -> Output {
    bin().args(args).output().expect("the binary runs")
}

fn text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn toy(seed: u64) -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(d.path(), seed, &[]).unwrap();
    d
}

fn p(d: &Path) -> &str {
    d.to_str().unwrap()
}

#[test]
fn preflight_prints_the_named_bill() {
    let d = toy(1);
    let o = run(&[
        "preflight",
        "--model",
        p(d.path()),
        "--ctx-size",
        "4096",
        "--slots",
        "2",
        "--max-resident-mem",
        "64GB",
    ]);
    let (out, err) = text(&o);
    assert!(matches!(o.status.code(), Some(0) | Some(3)), "{out}{err}");
    for want in [
        "bill: family=inkling2 ctx 4096 slots 2 kv=16 vision=billed drafter=none",
        "weights.text",
        "weights.vision",
        "kv.full",
        "kv.rings",
        "kv.tails",
        "checkpoints",
        "scratch.text",
        "safety",
        "total",
        "readings:",
    ] {
        assert!(out.contains(want), "{want}: {out}");
    }
    assert!(
        !out.contains("billed, not loaded"),
        "vision is loaded now: {out}"
    );
}

#[test]
fn load_matches_the_bill() {
    let d = toy(2);
    let o = run(&[
        "load",
        "--model",
        p(d.path()),
        "--ctx-size",
        "512",
        "--max-resident-mem",
        "8GB",
    ]);
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(err.contains("PREFLIGHT OK"), "{err}");
    assert!(
        err.lines()
            .any(|l| l.contains("weights.text") && l.contains("billed exact (equal)")),
        "{err}"
    );
    assert!(
        err.lines()
            .any(|l| l.contains("weights.vision") && l.contains("billed exact (equal)")),
        "{err}"
    );
    assert!(
        err.contains("LOADED inkling2: 4 layers, 6 visits, 2 vision layers"),
        "{err}"
    );
}

fn generate(dir: &Path, extra: &[&str]) -> Value {
    let mut a = vec![
        "generate",
        "--model",
        p(dir),
        "--ctx-size",
        "256",
        "--max-resident-mem",
        "8GB",
        "--max-new",
        "6",
        "--json",
    ];
    a.extend_from_slice(extra);
    let o = run(&a);
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    serde_json::from_str(out.lines().last().unwrap()).expect("one JSON line")
}

#[test]
fn generate_is_deterministic_for_a_seed() {
    let d = toy(3);
    let a = generate(d.path(), &["--user", "Hi there", "--seed", "5"]);
    let b = generate(d.path(), &["--user", "Hi there", "--seed", "5"]);
    assert_eq!(a["ids"], b["ids"]);
    assert_eq!(a["nonfinite"], 0);
    assert!(a["tag"].as_str().unwrap().contains("family=inkling2"));
    let g1 = generate(d.path(), &["--user", "Hi there", "--greedy"]);
    let g2 = generate(d.path(), &["--user", "Hi there", "--greedy"]);
    assert_eq!(g1["ids"], g2["ids"]);
    assert!(g1["tag"].as_str().unwrap().contains("greedy"));
    assert!(a["prompt_tokens"].as_u64().unwrap() > 2);
}

#[test]
fn wrong_model_type_exits_78() {
    let d = toy(4);
    let cfg = std::fs::read_to_string(d.path().join("config.json")).unwrap();
    std::fs::write(
        d.path().join("config.json"),
        cfg.replacen("\"inkling2_loop\"", "\"inkling3_loop\"", 1),
    )
    .unwrap();
    let o = run(&[
        "--serve",
        "--model",
        p(d.path()),
        "--port",
        "1",
        "--ctx-size",
        "256",
    ]);
    let (_, err) = text(&o);
    assert_eq!(o.status.code(), Some(78), "{err}");
    assert!(err.contains("wrong architecture"), "{err}");
}

#[test]
fn toy_config_without_its_marker_is_refused_by_the_pins() {
    let d = toy(5);
    std::fs::remove_file(d.path().join(model_inkling2::TOY_MARKER)).unwrap();
    let o = run(&["preflight", "--model", p(d.path()), "--plan-only"]);
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(2), "{out}{err}");
    assert!(err.contains("config.json"), "{err}");
}

#[test]
fn serve_boots_warms_up_and_answers_chat_completions() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::Stdio;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    struct Guard(std::process::Child);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    const { assert!(serve::inkling::CORE_BUILT) };
    let d = toy(6);
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let home = tempfile::tempdir().unwrap();
    let key = "inkling-toy-serve-key";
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
        .expect("spawn --serve");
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
        wait_for(&mut srv, "warm-up", Duration::from_secs(5)),
        "warm-up line missing:\n{}",
        stderr()
    );

    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 6,
        "temperature": 0.0,
    })
    .to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Authorization: Bearer {key}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    stream.write_all(req.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, resp_body) = raw.split_once("\r\n\r\n").expect("HTTP response");
    assert!(
        head.starts_with("HTTP/1.1 200 "),
        "expected 200 OK, got:\n{head}\n{resp_body}\nstderr:\n{}",
        stderr()
    );
    let v: Value = serde_json::from_str(resp_body).expect("JSON response");
    assert!(v["choices"][0]["message"].is_object(), "{v}");
    let finish = v["choices"][0]["finish_reason"].as_str().unwrap_or("");
    assert!(
        matches!(finish, "stop" | "length"),
        "unexpected finish_reason {finish:?}: {v}"
    );
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0, "{v}");
    assert!(
        v["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0,
        "{v}"
    );

    // T15 end-to-end on the live `--serve` process: a real PNG data: URL is decoded, expanded,
    // encoded through the loaded VisionTower, and served with 200 OK.
    let img_url = {
        let img_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/inkling2/vision/images/tower_odd.png");
        let raw_png = std::fs::read(&img_path).expect("fixture png");
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64 = String::with_capacity(raw_png.len().div_ceil(3) * 4);
        for chunk in raw_png.chunks(3) {
            let n = (u32::from(chunk[0]) << 16)
                | (u32::from(chunk.get(1).copied().unwrap_or(0)) << 8)
                | u32::from(chunk.get(2).copied().unwrap_or(0));
            b64.push(T[((n >> 18) & 63) as usize] as char);
            b64.push(T[((n >> 12) & 63) as usize] as char);
            b64.push(if chunk.len() > 1 {
                T[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            b64.push(if chunk.len() > 2 {
                T[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        format!("data:image/png;base64,{b64}")
    };
    let img_body = serde_json::json!({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is in this image?"},
            {"type": "image_url", "image_url": {"url": img_url}}
        ]}],
        "max_tokens": 4,
        "temperature": 0.0,
    })
    .to_string();
    let img_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Authorization: Bearer {key}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{img_body}",
        img_body.len()
    );
    let mut img_stream = TcpStream::connect(("127.0.0.1", port)).expect("connect img");
    img_stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    img_stream.write_all(img_req.as_bytes()).unwrap();
    let mut img_raw = String::new();
    img_stream.read_to_string(&mut img_raw).unwrap();
    let (img_head, img_resp_body) = img_raw.split_once("\r\n\r\n").expect("HTTP img response");
    assert!(
        img_head.starts_with("HTTP/1.1 200 "),
        "expected 200 OK for image request, got:\n{img_head}\n{img_resp_body}\nstderr:\n{}",
        stderr()
    );
    let img_v: Value = serde_json::from_str(img_resp_body).expect("JSON img response");
    assert!(
        img_v["usage"]["prompt_tokens"].as_u64().unwrap_or(0)
            > v["usage"]["prompt_tokens"].as_u64().unwrap_or(0) + 3,
        "expanded 4-token image must grow prompt_tokens: {img_v} vs {v}"
    );

    Command::new("/bin/kill")
        .args(["-TERM", &srv.0.id().to_string()])
        .status()
        .unwrap();
    let t0 = Instant::now();
    let code = loop {
        if let Some(s) = srv.0.try_wait().unwrap() {
            break s.code();
        }
        assert!(
            t0.elapsed() < Duration::from_secs(15),
            "did not exit on SIGTERM:\n{}",
            stderr()
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(code, Some(0), "SIGTERM exit:\n{}", stderr());
    assert!(
        wait_for(&mut srv, "stopped", Duration::from_secs(2)),
        "missing stopped line:\n{}",
        stderr()
    );
}

/// A capture of the toy model by itself (labelled as mlx-lm's so `agree` takes it), greedy, prefilled at 64 rows a
/// chunk: `agree` at the same chunk must find every top-1, KLD 0 and MET; the chunk check at 7 rows must PASS.
fn self_capture(pack: &Path, out: &Path) {
    use hrnax_eval::capture::{
        CaptureWriter, Geometry, Manifest, PackInfo, Producer, PromptRecord, SCHEMA, Settings,
    };
    use serve::inkling::{decode_one, load_model, prefill_chunks};
    let l = load_model(pack, 512, 1, 8 << 30).expect("toy load");
    let m = &l.model;
    let mut slot = m.new_slot(512).unwrap();
    let mut w = CaptureWriter::create(out).unwrap();
    let prompts: Vec<(&str, Vec<u32>)> = vec![
        ("short", vec![200_000, 40, 41, 42, 200_010, 200_001]),
        (
            "long",
            (0..300u32).map(|i| 30 + (i * 7919) % 5000).collect(),
        ),
    ];
    let rows = 12u32;
    let mut recs = Vec::new();
    for (name, ids) in &prompts {
        w.begin_prompt(name, false).unwrap();
        w.write_prompt_text(name, "toy").unwrap();
        w.write_ids(name, ids).unwrap();
        m.reset(&mut slot).unwrap();
        let mut row = prefill_chunks(m, &mut slot, ids, 64).unwrap();
        let mut out_ids = Vec::new();
        for j in 0..rows {
            let id = hrnax_eval::metrics::argmax(&row) as u32;
            w.append_logits_row(name, &row).unwrap();
            out_ids.push(id);
            if j + 1 < rows {
                row = decode_one(m, &mut slot, id).unwrap();
            }
        }
        w.append_gen(name, &out_ids).unwrap();
        recs.push(PromptRecord {
            name: (*name).to_owned(),
            kind: "raw".into(),
            prompt_tokens: ids.len() as u32,
            generated: rows,
            logits_rows: rows,
            layers: false,
            masked_changes: 0,
            stop: "budget".into(),
            cut_from: 0,
        });
    }
    w.finish(&Manifest {
        schema: SCHEMA.into(),
        producer: Producer {
            engine: "mlx-lm".into(),
            version: "toy".into(),
            commit: "toy".into(),
            binary_sha256: "0".repeat(64),
        },
        pack: PackInfo {
            name: "toy".into(),
            config_sha256: "toy".into(),
        },
        settings: Settings {
            latent_bits: 16,
            drafter: false,
            vision: false,
            chunk: 64,
            effort: "0.9".into(),
        },
        geometry: Geometry {
            vocab: 200_058,
            hidden: 128,
            streams: 1,
            layers: 4,
            experts: 8,
            topk: 2,
        },
        prompts: recs,
        walks: Vec::new(),
        complete: true,
    })
    .unwrap();
}

#[test]
fn agree_on_a_self_capture_meets_every_bar() {
    let d = toy(7);
    let caps = tempfile::tempdir().unwrap();
    let cap = caps.path().join("cap");
    self_capture(d.path(), &cap);
    let o = run(&[
        "agree",
        "--model",
        p(d.path()),
        "--capture",
        cap.to_str().unwrap(),
        "--ctx-size",
        "512",
        "--chunk",
        "64",
        "--max-resident-mem",
        "8GB",
        "--chunk-check",
        "7",
        "--chunk-check-prompt",
        "long",
        "--row-check",
        "--row-check-prompt",
        "short",
        "--scratch-probe",
    ]);
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(out.contains("agree-ref:"), "{out}");
    assert!(out.contains("AGREE QUALIFICATION MET"), "{out}");
    assert!(out.contains("AGREE REGRESSION MET"), "{out}");
    assert!(out.contains("AGREE MET"), "{out}");
    assert!(out.contains("top1 100.00% (met"), "{out}");
    assert!(out.contains("CHUNK CHECK PASS"), "{out}");
    assert!(out.contains("ROW CHECK PASS"), "{out}");
    assert!(out.contains("SCRATCH PROBE: long (300 rows"), "{out}");
}

#[test]
fn agree_enforces_frozen_regression_bars_and_full_prompt_suite() {
    use hrnax_eval::capture::Capture;
    use hrnax_eval::metrics::Aggregator;
    use model_inkling2::toypack::toy_hrnax_config_json;
    use model_inkling2::twin::TextConfig;
    use serve::inkling::{agree_report_lines, capture_problems};

    // 1. Text KLD 0.015 meets proposed qualification (<= 0.020) but MUST fail frozen W1 regression (<= 0.0099).
    let mut agg = Aggregator::new(5);
    agg.begin_prompt("chat-prose");
    let ref_logits = [10.0f32, 9.0, 0.0, 0.0, 0.0, 0.0];
    // Perturb logits so top-1 still matches 100% while KL(ref || ours) ≈ 0.0147 ∈ (0.0099, 0.020].
    let ours_logits = [10.0f32, 8.6, 0.0, 0.0, 0.0, 0.0];
    agg.add_row(&ref_logits, &ours_logits);
    agg.end_prompt();
    let kld = agg.totals().mean_kl();
    assert!(
        kld > 0.0099 && kld <= 0.020,
        "expected synthetic KLD in (0.0099, 0.020], got {kld}"
    );
    let (lines, qual_ok, reg_ok) = agree_report_lines(&agg, false);
    assert!(qual_ok, "should meet proposed §11 bar: {lines:?}");
    assert!(!reg_ok, "must fail frozen W1 regression bar: {lines:?}");
    let joined = lines.join("\n");
    assert!(joined.contains("AGREE QUALIFICATION MET"), "{joined}");
    assert!(joined.contains("AGREE REGRESSION MISSED"), "{joined}");
    assert!(joined.contains("AGREE MISSED"), "{joined}");

    // 2. A valid capture with only 2 of the 7 required text prompts is refused by `capture_problems`.
    let d = toy(19);
    let caps = tempfile::tempdir().unwrap();
    let cap_dir = caps.path().join("partial");
    self_capture(d.path(), &cap_dir);
    let cap = Capture::open(&cap_dir).unwrap();
    let v: Value = serde_json::from_str(&toy_hrnax_config_json(&[])).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let probs = capture_problems(&tc, &cap);
    assert!(
        probs
            .iter()
            .any(|p| p.contains("capture prompt set mismatch")),
        "partial capture must be refused: {probs:?}"
    );

    // 3. `torch-fp32` is accepted as a reference teacher producer alongside `mlx-lm`.
    let fp32_dir = caps.path().join("partial_fp32");
    let manifest_text = std::fs::read_to_string(cap_dir.join("manifest.json")).unwrap();
    let mut m: Value = serde_json::from_str(&manifest_text).unwrap();
    m["producer"]["engine"] = serde_json::json!("torch-fp32");
    m["settings"]["latent_bits"] = serde_json::json!(32);
    fn cp_dir(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).unwrap();
        for e in std::fs::read_dir(src).unwrap() {
            let e = e.unwrap();
            let p = dst.join(e.file_name());
            if e.file_type().unwrap().is_dir() {
                cp_dir(&e.path(), &p);
            } else {
                std::fs::copy(e.path(), &p).unwrap();
            }
        }
    }
    cp_dir(&cap_dir, &fp32_dir);
    std::fs::write(
        fp32_dir.join("manifest.json"),
        serde_json::to_string_pretty(&m).unwrap(),
    )
    .unwrap();
    let fp32_cap = Capture::open(&fp32_dir).unwrap();
    let fp32_probs = serve::inkling::capture_problems_for(&tc, &fp32_cap, false);
    assert!(
        fp32_probs.is_empty(),
        "torch-fp32 teacher capture must be accepted: {fp32_probs:?}"
    );
}

/// Write a valid toy `dflash2/` drafter matching `model_inkling2::toypack` into `pack_dir/dflash2`.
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
fn serve_with_toy_drafter_drafts_matches_plain_and_respects_no_drafter_and_bad_dir() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::Stdio;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    struct Guard(std::process::Child);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let d = toy(8);
    write_toy_drafter(d.path(), 88);

    // 1. Boot with `<pack>/dflash2/` present: drafter auto-loads, drafts, matches `enable_drafter: false`,
    //    and moves the three `vllm:spec_decode_*` counters.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let home = tempfile::tempdir().unwrap();
    let key = "inkling-toy-draft-key";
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
        .expect("spawn --serve with drafter");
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
        stderr().contains("hivengine: drafter: dflash2 2 layers"),
        "missing drafter log line:\n{}",
        stderr()
    );

    let send_http = |method: &str, path: &str, body: Option<String>| -> (String, String) {
        let req = match body {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"
            ),
        };
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        let (h, b) = raw.split_once("\r\n\r\n").expect("HTTP response");
        (h.to_owned(), b.to_owned())
    };

    // Request with drafting ON (default).
    let req_on = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 10,
        "temperature": 0.0,
    })
    .to_string();
    let (h_on, b_on) = send_http("POST", "/v1/chat/completions", Some(req_on));
    assert!(h_on.starts_with("HTTP/1.1 200 "), "{h_on}\n{b_on}");
    let v_on: Value = serde_json::from_str(&b_on).unwrap();
    let draft_n = v_on["usage"]["timings"]["draft_n"].as_u64().unwrap();
    assert!(draft_n > 0, "expected drafting on: {v_on}");

    // Same request with `enable_drafter: false`: plain decode, identical answer, not in ignored header.
    let req_off = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 10,
        "temperature": 0.0,
        "enable_drafter": false,
    })
    .to_string();
    let (h_off, b_off) = send_http("POST", "/v1/chat/completions", Some(req_off));
    assert!(h_off.starts_with("HTTP/1.1 200 "), "{h_off}\n{b_off}");
    assert!(
        !h_off.to_ascii_lowercase().contains("x-hivengine-ignored"),
        "enable_drafter must not be ignored when drafter is loaded: {h_off}"
    );
    let v_off: Value = serde_json::from_str(&b_off).unwrap();
    assert_eq!(v_off["usage"]["timings"]["draft_n"], 0);
    assert_eq!(v_off["usage"]["timings"]["draft_accepted_n"], 0);
    assert_eq!(v_on["choices"], v_off["choices"], "drafted == plain");
    assert_eq!(
        v_on["usage"]["completion_tokens"],
        v_off["usage"]["completion_tokens"]
    );

    // `/metrics` exposes the three `vllm:spec_decode_*` counters reflecting the drafted request.
    let (hm, bm) = send_http("GET", "/metrics", None);
    assert!(hm.starts_with("HTTP/1.1 200 "), "{hm}");
    assert!(
        bm.contains(&format!(
            "vllm:spec_decode_num_draft_tokens_total {draft_n}"
        )),
        "metrics missing draft_n {draft_n}:\n{bm}"
    );
    assert!(
        bm.lines()
            .any(|l| l.starts_with("vllm:spec_decode_num_drafts_total ") && !l.ends_with(" 0")),
        "spec_decode_num_drafts_total must be > 0:\n{bm}"
    );

    Command::new("/bin/kill")
        .args(["-TERM", &srv.0.id().to_string()])
        .status()
        .unwrap();
    let t0 = Instant::now();
    loop {
        if srv.0.try_wait().unwrap().is_some() {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(15));
        std::thread::sleep(Duration::from_millis(20));
    }

    // 2. Corrupt `dflash2/config.json`: without `--no-drafter` must exit 78 (EI-D6).
    std::fs::write(d.path().join("dflash2/config.json"), b"{not json").unwrap();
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
        .expect("run bad dflash2");
    let (_, bad_err) = text(&o);
    assert_eq!(
        o.status.code(),
        Some(78),
        "bad dflash2 must exit 78:\n{bad_err}"
    );
    assert!(bad_err.contains("dflash2/config.json"), "{bad_err}");

    // 3. With `--no-drafter`, the corrupt `dflash2/` folder is never opened and the server boots!
    let off_port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child2 = bin()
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
            &off_port.to_string(),
            "--ctx-size",
            "256",
            "--max-resident-mem",
            "8GB",
            "--no-drafter",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --no-drafter");
    let err2 = child2.stderr.take().unwrap();
    let lines2 = Arc::new(Mutex::new(Vec::<String>::new()));
    let lines2_bg = Arc::clone(&lines2);
    std::thread::spawn(move || {
        for line in BufReader::new(err2).lines().map_while(Result::ok) {
            lines2_bg.lock().unwrap().push(line);
        }
    });
    let mut srv2 = Guard(child2);
    let t0 = Instant::now();
    let ready2 = loop {
        if lines2
            .lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("model ready"))
        {
            break true;
        }
        if srv2.0.try_wait().unwrap().is_some() || t0.elapsed() > Duration::from_secs(60) {
            break false;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let err2_text = lines2.lock().unwrap().join("\n");
    assert!(
        ready2,
        "--no-drafter should boot past corrupt dflash2/:\n{err2_text}"
    );
    assert!(
        err2_text.contains("hivengine: drafter: off (--no-drafter)"),
        "{err2_text}"
    );
    Command::new("/bin/kill")
        .args(["-TERM", &srv2.0.id().to_string()])
        .status()
        .unwrap();
    let _ = srv2.0.wait();
}

/// Vision `generate --image` and vision `agree` (image-row rel_rms, decoded RGB
/// SHA-256 check, patched prefill teacher-forcing, and mid-image chunk check) on the toy pack.
#[test]
fn generate_and_agree_with_vision_on_toy_pack() {
    use hrnax_eval::capture::{
        CaptureWriter, Geometry, Manifest, PackInfo, Producer, PromptRecord, SCHEMA, Settings,
    };
    use model_inkling2::vision::{self, Tiles, VisionScratch};
    use serve::inkling::{decode_one, encode_rgb_image, load_model, prefill_chunks_patched};
    use sha2::{Digest, Sha256};

    let d = toy(9);
    let png_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/inkling2/vision/images/tower_odd.png");
    let png_bytes = std::fs::read(&png_path).unwrap();
    let png_sha: String = Sha256::digest(&png_bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let rgb = vision::decode(&png_bytes).unwrap();
    let rgb_sha: String = Sha256::digest(&rgb.data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let tokens = vision::image_tokens(rgb.height, rgb.width);
    assert_eq!(tokens, 4);

    // 1. `generate --image` is deterministic and tags `images=1`.
    let g1 = generate(
        d.path(),
        &[
            "--image",
            p(&png_path),
            "--user",
            "Describe this image.",
            "--greedy",
        ],
    );
    let g2 = generate(
        d.path(),
        &[
            "--image",
            p(&png_path),
            "--user",
            "Describe this image.",
            "--greedy",
        ],
    );
    assert_eq!(g1["ids"], g2["ids"]);
    assert_eq!(g1["nonfinite"], 0);
    assert!(g1["tag"].as_str().unwrap().contains("images=1"), "{g1}");

    // 2. Self-captured vision capture (image/ + extra/ + ei-v1.json) verified by `agree`.
    let root = tempfile::tempdir().unwrap();
    let cap_dir = root.path().join("image");
    let extra_dir = root.path().join("extra");
    let prompt_name = "toy-img";
    std::fs::create_dir_all(extra_dir.join(prompt_name)).unwrap();

    let l = load_model(d.path(), 512, 1, 8 << 30).expect("toy load");
    let m = &l.model;
    let b = std::sync::Arc::clone(m.cx.backend());
    let ws = VisionScratch::new(&b, &l.vision.cfg, tokens, Tiles::default()).unwrap();
    let img_view = encode_rgb_image(&l, &ws, &rgb).unwrap();
    let img_f32 = m.read(&img_view).unwrap();
    let img_bytes: Vec<u8> = img_f32.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(
        extra_dir.join(prompt_name).join("image_rows.f32"),
        &img_bytes,
    )
    .unwrap();

    // Prompt with 4 image placeholders at positions 6..10.
    let mut ids = vec![200_000, 40, 41, 42, 43, 200_005];
    let first_pos = ids.len();
    ids.extend(std::iter::repeat_n(200_054, tokens as usize));
    ids.extend([200_010, 44, 45, 46, 200_010, 200_001]);

    let mut slot = m.new_slot(512).unwrap();
    let mut w = CaptureWriter::create(&cap_dir).unwrap();
    w.begin_prompt(prompt_name, false).unwrap();
    w.write_prompt_text(prompt_name, "toy vision").unwrap();
    w.write_ids(prompt_name, &ids).unwrap();
    let mut row =
        prefill_chunks_patched(m, &mut slot, &ids, &[(first_pos, &img_view)], 64).unwrap();
    let n_gen = 10u32;
    let mut out_ids = Vec::new();
    for j in 0..n_gen {
        let id = hrnax_eval::metrics::argmax(&row) as u32;
        w.append_logits_row(prompt_name, &row).unwrap();
        out_ids.push(id);
        if j + 1 < n_gen {
            row = decode_one(m, &mut slot, id).unwrap();
        }
    }
    w.append_gen(prompt_name, &out_ids).unwrap();
    let manifest = Manifest {
        schema: SCHEMA.into(),
        producer: Producer {
            engine: "mlx-lm".into(),
            version: "toy".into(),
            commit: "0000000".into(),
            binary_sha256: "0".repeat(64),
        },
        pack: PackInfo {
            name: "toy".into(),
            config_sha256: "0".repeat(64),
        },
        settings: Settings {
            latent_bits: 16,
            drafter: false,
            vision: true,
            chunk: 64,
            effort: "0.9".into(),
        },
        geometry: Geometry {
            vocab: m.cfg.unpadded_vocab as u32,
            hidden: m.cfg.hidden as u32,
            streams: 1,
            layers: m.cfg.layers as u32,
            experts: m.cfg.experts as u32,
            topk: m.cfg.topk as u32,
        },
        prompts: vec![PromptRecord {
            name: prompt_name.into(),
            kind: "chat".into(),
            prompt_tokens: ids.len() as u32,
            generated: n_gen,
            logits_rows: n_gen,
            layers: false,
            masked_changes: 0,
            stop: "budget".into(),
            cut_from: 0,
        }],
        walks: vec![],
        complete: true,
    };
    w.finish(&manifest).unwrap();

    let extra_json = serde_json::json!({
        "schema": "hivengine-ei-extra-v1",
        "hidden": m.cfg.hidden,
        "images": {
            "dtype": "f32",
            "layout": "[tokens][hidden]",
            "prompts": {
                prompt_name: {
                    "tokens": tokens,
                    "grid": [rgb.height.div_ceil(40), rgb.width.div_ceil(40)],
                    "first_pos": first_pos,
                    "width": rgb.width,
                    "height": rgb.height,
                    "pixels_sha256": rgb_sha,
                    "file": format!("{prompt_name}/image_rows.f32"),
                }
            }
        },
        "complete": true,
    });
    std::fs::write(
        extra_dir.join("extra.json"),
        serde_json::to_string_pretty(&extra_json).unwrap(),
    )
    .unwrap();

    std::fs::copy(&png_path, root.path().join("toy-img.png")).unwrap();
    let prompts_json_path = root.path().join("ei-v1.json");
    let prompts_doc = serde_json::json!({
        "schema": "hivengine-prompts-ei-v1",
        "prompts": [{
            "name": prompt_name,
            "kind": "chat",
            "images": [{
                "file": "toy-img.png",
                "sha256": png_sha,
                "width": rgb.width,
                "height": rgb.height,
            }]
        }]
    });
    std::fs::write(
        &prompts_json_path,
        serde_json::to_string_pretty(&prompts_doc).unwrap(),
    )
    .unwrap();

    // Run `hivengine agree` with `--chunk-check 7` (splits right across the 4-token image at 6..10!).
    let o = run(&[
        "agree",
        "--model",
        p(d.path()),
        "--capture",
        p(&cap_dir),
        "--prompts",
        p(&prompts_json_path),
        "--ctx-size",
        "512",
        "--chunk",
        "64",
        "--max-resident-mem",
        "8GB",
        "--chunk-check",
        "7",
        "--chunk-check-prompt",
        prompt_name,
    ]);
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(out.contains("image-rows toy-img"), "{out}");
    assert!(out.contains("rel_rms 0.0000 (OK"), "{out}");
    assert!(out.contains("AGREE MET"), "{out}");
    assert!(out.contains("CHUNK CHECK PASS"), "{out}");
}

#[test]
fn n1_toy_defaults_to_f32_and_honors_explicit_dtype_overrides() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::Stdio;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use hrnax_format::AttnTier;
    use model_inkling2::toypack::{toy_n0_layout, write_toy_hrnax_v3_pack};

    struct Guard(std::process::Child);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let d = tempfile::tempdir().unwrap();
    let mut layout = toy_n0_layout();
    layout.attn_tiers.fill(AttnTier::Bf16);
    write_toy_hrnax_v3_pack(d.path(), 42, &layout, &[3]).unwrap();

    // 1. Preflight without flags defaults to F32 KV + F32 activations on N1 packs.
    let o = run(&[
        "preflight",
        "--model",
        p(d.path()),
        "--ctx-size",
        "512",
        "--slots",
        "2",
        "--max-resident-mem",
        "64GB",
        "--plan-only",
    ]);
    let (out, err) = text(&o);
    assert!(matches!(o.status.code(), Some(0) | Some(3)), "{out}{err}");
    assert!(out.contains("kv=f32 act=f32"), "{out}");
    assert!(
        out.contains("bill: family=inkling2 ctx 512 slots 2 kv=32 vision=billed drafter=none"),
        "{out}"
    );
    assert!(out.contains("F32"), "{out}");

    // 2. Explicit overrides downgrade to BF16 KV + F16 activations on the same N1 pack.
    let o_ov = run(&[
        "preflight",
        "--model",
        p(d.path()),
        "--ctx-size",
        "512",
        "--slots",
        "2",
        "--max-resident-mem",
        "64GB",
        "--plan-only",
        "--kv-dtype",
        "bf16",
        "--act-dtype",
        "f16",
    ]);
    let (out_ov, err_ov) = text(&o_ov);
    assert!(
        matches!(o_ov.status.code(), Some(0) | Some(3)),
        "{out_ov}{err_ov}"
    );
    assert!(out_ov.contains("kv=bf16 act=f16"), "{out_ov}");
    assert!(
        out_ov.contains("bill: family=inkling2 ctx 512 slots 2 kv=16 vision=billed drafter=none"),
        "{out_ov}"
    );

    // 2b. Explicit FP16 KV override (`--kv-dtype f16` + default `act=f32`) bills 16-bit F16 KV.
    let o_f16 = run(&[
        "preflight",
        "--model",
        p(d.path()),
        "--ctx-size",
        "512",
        "--slots",
        "2",
        "--max-resident-mem",
        "64GB",
        "--plan-only",
        "--kv-dtype",
        "f16",
    ]);
    let (out_f16, err_f16) = text(&o_f16);
    assert!(
        matches!(o_f16.status.code(), Some(0) | Some(3)),
        "{out_f16}{err_f16}"
    );
    assert!(out_f16.contains("kv=f16 act=f32"), "{out_f16}");
    assert!(
        out_f16.contains("bill: family=inkling2 ctx 512 slots 2 kv=16 vision=billed drafter=none"),
        "{out_f16}"
    );
    assert!(out_f16.contains("B F16"), "{out_f16}");

    // 3. `load` matches the F32 bill and slot state bytes exactly.
    let o_ld = run(&[
        "load",
        "--model",
        p(d.path()),
        "--ctx-size",
        "512",
        "--max-resident-mem",
        "8GB",
    ]);
    let (out_ld, err_ld) = text(&o_ld);
    assert_eq!(o_ld.status.code(), Some(0), "{out_ld}{err_ld}");
    assert!(err_ld.contains("kv=f32 act=f32"), "{err_ld}");
    assert!(err_ld.contains("kv=32"), "{err_ld}");
    assert!(err_ld.contains("billed exact (equal)"), "{err_ld}");

    // 4. `generate` runs cleanly under default Option A (kv=32 act=f32) and explicit bf16/f16.
    let g_f32 = generate(d.path(), &["--user", "Hi", "--greedy"]);
    assert_eq!(g_f32["nonfinite"], 0);
    assert!(
        g_f32["tag"].as_str().unwrap().contains("kv=32 act=f32"),
        "{g_f32}"
    );
    let g_f16 = generate(
        d.path(),
        &[
            "--user",
            "Hi",
            "--greedy",
            "--kv-dtype",
            "bf16",
            "--act-dtype",
            "f16",
        ],
    );
    assert_eq!(g_f16["nonfinite"], 0);
    assert!(
        g_f16["tag"].as_str().unwrap().contains("kv=16 act=f16"),
        "{g_f16}"
    );
    let g_kv_f16 = generate(d.path(), &["--user", "Hi", "--greedy", "--kv-dtype", "f16"]);
    assert_eq!(g_kv_f16["nonfinite"], 0);
    assert!(
        g_kv_f16["tag"].as_str().unwrap().contains("kv=16 act=f32"),
        "{g_kv_f16}"
    );

    // 5. `--serve` on N1 pack with `--prefix-cache-disk` boots with F32/F32 and answers 200 OK.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let home = tempfile::tempdir().unwrap();
    let cache_dir = home.path().join("disk-cache");
    let mut child = bin()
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
            &port.to_string(),
            "--ctx-size",
            "512",
            "--max-concurrent",
            "1",
            "--max-resident-mem",
            "8GB",
            "--prefix-cache-disk",
            "1GB",
            "--prefix-cache-disk-dir",
            p(&cache_dir),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --serve N1");
    let err_pipe = child.stderr.take().unwrap();
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let lines_bg = Arc::clone(&lines);
    std::thread::spawn(move || {
        for line in BufReader::new(err_pipe).lines().map_while(Result::ok) {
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
        "N1 server did not become ready:\n{}",
        stderr()
    );
    assert!(
        stderr().contains("precision: kv=f32 act=f32"),
        "expected precision log:\n{}",
        stderr()
    );
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4,
        "temperature": 0.0,
    })
    .to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    stream.write_all(req.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 200 "), "{raw}\n{}", stderr());
}

/// C-Cache-1 end-to-end `--serve`: default `--serve` enables `reuse_decode_prefix` (Turn 2
/// reuses Turn 1 prompt + committed response tokens in RAM and on disk), while
/// `--no-reuse-decode-prefix` and `--strict-prefill-prefix` restore strict X1 prefill-only reuse.
#[test]
fn serve_defaults_to_reuse_decode_prefix_and_no_reuse_opt_out_restores_x1() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::Stdio;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use chat::types::{Event, Finish, Next, Params};
    use serve::boot::{PackKind, load};
    use serve::cli::parse_serve_with_env;
    use serve::metrics::Metrics;
    use serve::sched::JobRequest;
    use serve::seam::{Chooser, CoreError, Row};
    use serve::turn::{OutputMachine, TurnEvent, TurnTimings};

    struct ArgmaxChooser;
    impl Chooser for ArgmaxChooser {
        fn choose(&self, _pos: u64, _prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
            row.argmax()
        }
    }

    struct CaptureOutput {
        ids: Arc<Mutex<Vec<u32>>>,
        ended: bool,
    }
    impl OutputMachine for CaptureOutput {
        fn next(&self) -> Next {
            if self.ended { Next::End } else { Next::Free }
        }
        fn push(&mut self, id: u32) -> Vec<Event> {
            if !self.ended {
                self.ids.lock().unwrap().push(id);
            }
            Vec::new()
        }
        fn finish(&mut self, finish: Finish) -> Vec<Event> {
            self.ended = true;
            vec![Event::End(finish)]
        }
        fn completion_tokens(&self) -> u64 {
            self.ids.lock().unwrap().len() as u64
        }
        fn reasoning_tokens(&self) -> u64 {
            0
        }
        fn ended(&self) -> bool {
            self.ended
        }
    }

    let d = toy(7);
    let rt = tokio::runtime::Runtime::new().unwrap();

    let run_boot_turns = |extra_args: &[&str],
                          disk_dir: Option<&Path>|
     -> (Vec<String>, u64, u64) {
        let mut argv: Vec<String> = vec![
            "--serve".into(),
            "--model".into(),
            p(d.path()).to_owned(),
            "--port".into(),
            "18080".into(),
            "--ctx-size".into(),
            "512".into(),
            "--max-concurrent".into(),
            "1".into(),
            "--max-resident-mem".into(),
            "8GB".into(),
        ];
        if let Some(dd) = disk_dir {
            argv.push("--prefix-cache-disk".into());
            argv.push("1GB".into());
            argv.push("--prefix-cache-disk-dir".into());
            argv.push(p(dd).to_owned());
        }
        for a in extra_args {
            argv.push((*a).to_owned());
        }
        let args = parse_serve_with_env(&argv, |_| None).expect("parse --serve args");
        let metrics = Arc::new(Metrics::new(512, 1));
        let mut ready = load(&args, PackKind::Inkling2, Arc::clone(&metrics)).expect("boot::load");
        let lines = ready.lines.clone();
        let sched = ready.engine.scheduler();

        let submit_turn = |prompt: Vec<u32>, budget: u32| -> (Vec<u32>, TurnTimings) {
            rt.block_on(async {
                let ids_out = Arc::new(Mutex::new(Vec::new()));
                let mut grant = sched
                    .submit(JobRequest {
                        id: "t".into(),
                        prompt,
                        media: Vec::new(),
                        budget,
                        chooser: Box::new(ArgmaxChooser),
                        output: Box::new(CaptureOutput {
                            ids: Arc::clone(&ids_out),
                            ended: false,
                        }),
                        enable_drafter: false,
                        collect_confidence: false,
                    })
                    .await
                    .expect("grant");
                let mut timings = None;
                while let Some(ev) = grant.recv().await {
                    match ev {
                        TurnEvent::Output(_) | TurnEvent::OutputLogprobs { .. } => {}
                        TurnEvent::Done { timings: t, .. } => {
                            grant.disarm();
                            timings = Some(t);
                            break;
                        }
                        TurnEvent::Error(e) => panic!("turn failed: {e:?}"),
                    }
                }
                let out = ids_out.lock().unwrap().clone();
                (out, timings.unwrap())
            })
        };

        let _ = Params::default();
        let p1: Vec<u32> = (0..12u32).map(|i| 40 + i * 3).collect();
        let (gen1, t1) = submit_turn(p1.clone(), 6);
        assert_eq!(t1.cached_n, 0);
        assert_eq!(gen1.len(), 6);

        let mut p2 = p1.clone();
        p2.extend_from_slice(&gen1);
        p2.extend_from_slice(&[90, 91, 92, 93]);
        let (_gen2, t2) = submit_turn(p2, 4);

        if disk_dir.is_some() {
            // Wait briefly for background disk staging of Turn 1 / Turn 2 to flush.
            let dl = Instant::now() + Duration::from_secs(10);
            while Instant::now() < dl {
                if metrics.snapshot().prefix_disk_saved_total >= 1 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        ready.engine.shutdown_and_join();
        (lines, t1.prompt_n, t2.cached_n)
    };

    // 1. Default `--serve`: Turn 2 reuses Turn 1 prompt (12) + 5 committed decode tokens = 17,
    //    and disk tier stages the decode-inclusive prefix.
    let disk_dir = tempfile::tempdir().unwrap();
    let (lines_def, p1_def, cached_def) = run_boot_turns(&[], Some(disk_dir.path()));
    assert!(
        lines_def
            .iter()
            .any(|l| l.contains("reuse-decode-prefix on")),
        "expected default reuse-decode-prefix on log: {lines_def:?}"
    );
    assert_eq!(
        cached_def,
        p1_def + 5,
        "default --serve must reuse Turn 1 prompt + committed response tokens"
    );

    // 2. `--no-reuse-decode-prefix` and `--strict-prefill-prefix`: strict X1 prefill-only reuse.
    for opt_out in ["--no-reuse-decode-prefix", "--strict-prefill-prefix"] {
        let (lines_off, p1_off, cached_off) = run_boot_turns(&[opt_out], None);
        assert!(
            lines_off
                .iter()
                .any(|l| l.contains("reuse-decode-prefix off")),
            "expected opt-out log for {opt_out}: {lines_off:?}"
        );
        assert_eq!(
            cached_off, p1_off,
            "{opt_out} must restrict Turn 2 reuse to prefill-only p1={p1_off}, got {cached_off}"
        );
    }

    // 3. Subprocess `--serve --strict-prefill-prefix` boots cleanly and logs opt-out line.
    struct Guard(std::process::Child);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let home = tempfile::tempdir().unwrap();
    let mut child = bin()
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
            &port.to_string(),
            "--ctx-size",
            "512",
            "--max-concurrent",
            "1",
            "--max-resident-mem",
            "8GB",
            "--strict-prefill-prefix",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --serve");
    let err = child.stderr.take().unwrap();
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let bg = Arc::clone(&lines);
    std::thread::spawn(move || {
        for line in BufReader::new(err).lines().map_while(Result::ok) {
            bg.lock().unwrap().push(line);
        }
    });
    let mut srv = Guard(child);
    let dl = Instant::now() + Duration::from_secs(60);
    while Instant::now() < dl {
        if lines
            .lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("model ready"))
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let stderr = lines.lock().unwrap().join("\n");
    assert!(stderr.contains("model ready"), "not ready:\n{stderr}");
    assert!(
        stderr.contains("reuse-decode-prefix off"),
        "expected opt-out log:\n{stderr}"
    );
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4,
        "temperature": 0.0,
    })
    .to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 200 "), "{raw}\n{stderr}");
    Command::new("/bin/kill")
        .args(["-TERM", &srv.0.id().to_string()])
        .status()
        .unwrap();
    let stop_dl = Instant::now() + Duration::from_secs(15);
    while Instant::now() < stop_dl {
        if let Some(st) = srv.0.try_wait().unwrap() {
            assert_eq!(st.code(), Some(0));
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}
