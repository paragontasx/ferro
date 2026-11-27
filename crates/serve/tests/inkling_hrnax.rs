//! Milestone H4 end-to-end `serve` conformance tests for `hrnax-v1` Inkling 2 packs
//! (`PLAN-hrnax-H4.md` §4), and the same for the toy `hrnax-v3` N0 pack (Plan N: native NVFP4 /
//! MXFP8 experts, auto-detected from `config.json`, no new flags):
//! - Auto-detection (`is_inkling`, `is_hrnax_config`), `open`, `bill_of`, `load_model_with_opts`
//!   (with toy `dflash2/` drafter) on both Cand A (all-`T4`) and Cand B (mixed `T8` layer 3);
//! - Exact memory bill parity (`weights.text` & `weights.vision`, bytes and buffer counts);
//! - `core_for_with_drafter` full roundtrip: prefill, decode, DFlash2 draft/verify (`Taps`),
//!   exact drafted == plain token identity, BF16 image media path, and `row_check` (1/2/7/15/16-row
//!   0-ULP tree verify + side-branch commit);
//! - Live `hivengine` CLI (`preflight`, `load`, `generate`, and `--serve` HTTP `/v1/chat/completions`
//!   streaming + drafter + multimodal PNG image + clean SIGTERM shutdown).

#![cfg(target_os = "macos")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use model_inkling2::toypack::{toy_n0_layout, write_toy_hrnax_pack, write_toy_hrnax_v3_pack};
use serde_json::Value;
use serve::inkling::{
    bill_of, core_for_with_drafter, is_hrnax_config, is_inkling, load_model_with_opts, open,
    row_check,
};
use serve::seam::{Argmax, Keep, MediaItem, Step, Walk, WalkNext, WalkStep};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_hivengine"))
}

fn run_bin(args: &[&str]) -> Output {
    bin().args(args).output().expect("hivengine runs")
}

fn out_text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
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

struct BudgetWalk {
    remaining: u32,
}

impl Walk for BudgetWalk {
    fn decided(&mut self, _id: u32) -> WalkNext {
        self.remaining = self.remaining.saturating_sub(1);
        if self.remaining == 0 {
            WalkNext::Stop
        } else {
            WalkNext::Free
        }
    }
    fn remaining_budget(&self) -> u32 {
        self.remaining
    }
}

fn fixture_png() -> (Vec<u8>, model_inkling2::vision::Rgb, u32) {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/inkling2/vision/images/png_rgb_41x79.png");
    let bytes = std::fs::read(&path).expect("fixture PNG");
    let rgb = model_inkling2::vision::decode(&bytes).expect("decode fixture PNG");
    let toks = model_inkling2::vision::image_tokens(rgb.height, rgb.width);
    (bytes, rgb, toks)
}

fn encode_b64(bytes: &[u8]) -> String {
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

#[test]
fn hrnax_open_bill_load_and_core_with_drafter_cand_a_and_cand_b() {
    let budget: u64 = 8 << 30;
    for (label, t8_layers) in [
        ("cand_a", Some(&[][..])),
        ("cand_b", Some(&[3u32][..])),
        ("n0_v3", None),
    ] {
        let d = tempfile::tempdir().unwrap();
        match t8_layers {
            Some(t8) => write_toy_hrnax_pack(d.path(), 91, t8).unwrap(),
            None => write_toy_hrnax_v3_pack(d.path(), 91, &toy_n0_layout(), &[3]).unwrap(),
        }
        write_toy_drafter(d.path(), 92);

        assert!(is_inkling(d.path()));
        assert!(is_hrnax_config(d.path()));

        let op = open(d.path()).unwrap();
        let b = bill_of(&op, 512, 2).unwrap();
        assert!(b.term("drafter.weights").unwrap().bytes > 0);
        drop(op);

        let loaded = load_model_with_opts(d.path(), 512, 2, budget, false).unwrap();
        let wt = loaded.bill.term("weights.text").unwrap();
        let wv = loaded.bill.term("weights.vision").unwrap();
        assert_eq!(loaded.report.weights_bytes, wt.exact, "{label}: text bytes");
        assert_eq!(loaded.report.buffers, wt.buffers, "{label}: text buffers");
        assert_eq!(
            loaded.report.vision_weights_bytes, wv.exact,
            "{label}: vision bytes"
        );
        assert_eq!(
            loaded.report.vision_buffers, wv.buffers,
            "{label}: vision buffers"
        );
        assert!(loaded.drafter.is_some(), "{label}: drafter must auto-load");

        // Verify full 1/2/7/15/16-row chain & tree verify + side-branch commit (0-ULP) via `row_check`.
        let mut rslot = loaded.model.new_slot(256).unwrap();
        let rc_ok = row_check(
            &loaded.model,
            &mut rslot,
            label,
            &[200_000, 10, 20, 30, 40],
            &[
                11, 22, 33, 44, 55, 66, 77, 88, 99, 101, 102, 103, 104, 105, 106, 107, 108,
            ],
            16,
        )
        .unwrap();
        assert!(rc_ok, "{label}: serve::inkling::row_check failed");
        drop(rslot);

        // Build InklingCore with DFlash2 drafter + BF16 vision tower.
        let mut core = core_for_with_drafter(
            loaded.model,
            loaded.vision,
            512,
            2,
            200_058,
            vec![200_006],
            loaded.drafter,
        )
        .unwrap();
        assert!(core.has_drafter());

        // Boot warm-up (prefill + DFlash2 walk + warm_spec_pipelines / warm_decode_rows_pipelines).
        let prompt = [200_000u32, 15, 25, 35, 45, 55];
        serve::boot::warm_up(core.as_mut(), &prompt).unwrap();

        // Drafted vs plain decode_walk: must emit identical greedy tokens and draft_n > 0!
        let run_seq = |core: &mut dyn serve::seam::Core, draft: bool| -> (Vec<u32>, u64) {
            core.begin(0, &prompt).unwrap();
            core.prefill(0, &prompt, true).unwrap();
            let mut out = Vec::new();
            let mut draft_n = 0u64;
            while out.len() < 10 {
                let mut walk = BudgetWalk {
                    remaining: (10 - out.len()) as u32,
                };
                let step = core
                    .decode_walk(
                        0,
                        WalkStep {
                            chooser: &Argmax,
                            prior: &out,
                            pos: out.len() as u64,
                            draft,
                            walk: &mut walk,
                        },
                    )
                    .unwrap();
                draft_n += step.spec.drafted;
                if step.run.is_empty() {
                    break;
                }
                out.extend(step.run);
            }
            core.end(0, Keep::Nothing).unwrap();
            (out, draft_n)
        };

        let (toks_draft, draft_n) = run_seq(core.as_mut(), true);
        let (toks_plain, plain_n) = run_seq(core.as_mut(), false);
        assert!(draft_n > 0, "{label}: expected draft_n > 0");
        assert_eq!(plain_n, 0);
        assert_eq!(
            toks_draft, toks_plain,
            "{label}: DFlash2 drafted tokens must match plain decode identically"
        );

        // BF16 vision media path through Core::media + prefill + decode.
        let (_png_bytes, rgb, img_toks_u32) = fixture_png();
        let img_toks = img_toks_u32 as usize;
        let mut img_prompt = vec![200_000u32];
        img_prompt.extend(std::iter::repeat_n(200_054u32, img_toks));
        img_prompt.push(17);
        let items = [MediaItem {
            first_pos: 1,
            rows: rgb.height,
            cols: rgb.width,
            pixels: rgb.data,
            sha256: [7u8; 32],
        }];
        core.begin_with_media(0, &img_prompt, &items).unwrap();
        core.prefill(0, &img_prompt, true).unwrap();
        let img_tok = core
            .decode(
                0,
                Step::Choose {
                    chooser: &Argmax,
                    prior: &[],
                    pos: 0,
                },
            )
            .unwrap();
        assert_eq!(img_tok.len(), 1);
        assert!(img_tok[0] < 200_058);
        core.end(0, Keep::Nothing).unwrap();
    }
}

#[test]
fn hrnax_v3_cli_preflight_load_and_generate() {
    let d = tempfile::tempdir().unwrap();
    write_toy_hrnax_v3_pack(d.path(), 96, &toy_n0_layout(), &[3]).unwrap();
    let p = d.path().to_str().unwrap();
    let o = run_bin(&[
        "preflight",
        "--model",
        p,
        "--ctx-size",
        "1024",
        "--slots",
        "2",
        "--max-resident-mem",
        "64GB",
    ]);
    let (out, err) = out_text(&o);
    assert!(matches!(o.status.code(), Some(0) | Some(3)), "{out}{err}");
    assert!(out.contains("format=hrnax-v3"), "{out}");
    assert!(out.contains("NVFP4 experts (2, layers [0, 1])"), "{out}");
    assert!(
        out.contains("MXFP8 experts (2, layers [2, 3], 2 rows with exponent span > 15"),
        "{out}"
    );
    let o = run_bin(&[
        "load",
        "--model",
        p,
        "--ctx-size",
        "512",
        "--max-resident-mem",
        "8GB",
    ]);
    let (out, err) = out_text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(
        err.lines()
            .any(|l| l.contains("weights.text") && l.contains("billed exact (equal)")),
        "{err}"
    );
    let run_gen = || -> Value {
        let o = run_bin(&[
            "generate",
            "--model",
            p,
            "--ctx-size",
            "256",
            "--max-resident-mem",
            "8GB",
            "--max-new",
            "6",
            "--user",
            "Hi there",
            "--greedy",
            "--json",
        ]);
        let (out, err) = out_text(&o);
        assert_eq!(o.status.code(), Some(0), "{out}{err}");
        serde_json::from_str(out.lines().last().unwrap()).expect("JSON report")
    };
    let (g1, g2) = (run_gen(), run_gen());
    assert_eq!(g1["ids"], g2["ids"]);
    assert_eq!(g1["nonfinite"], 0);
}

#[test]
fn hrnax_v3_bf16_attention_cli_preflight_load_and_generate() {
    // N1 toy: exact BF16 attention on layers 0-2, T8 on layer 3 (hrnax-n-dense).
    let d = tempfile::tempdir().unwrap();
    let mut layout = toy_n0_layout();
    for l in 0..3 {
        layout.attn_tiers[l] = hrnax_format::AttnTier::Bf16;
    }
    write_toy_hrnax_v3_pack(d.path(), 97, &layout, &[3]).unwrap();
    let p = d.path().to_str().unwrap();
    let o = run_bin(&[
        "preflight",
        "--model",
        p,
        "--ctx-size",
        "1024",
        "--slots",
        "2",
        "--max-resident-mem",
        "64GB",
    ]);
    let (out, err) = out_text(&o);
    assert!(matches!(o.status.code(), Some(0) | Some(3)), "{out}{err}");
    assert!(out.contains("format=hrnax-v3"), "{out}");
    assert!(out.contains("BF16 attn 18 (layers [0, 1, 2]"), "{out}");
    let o = run_bin(&[
        "load",
        "--model",
        p,
        "--ctx-size",
        "512",
        "--max-resident-mem",
        "8GB",
    ]);
    let (out, err) = out_text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(
        err.lines()
            .any(|l| l.contains("weights.text") && l.contains("billed exact (equal)")),
        "{err}"
    );
    let run_gen = || -> Value {
        let o = run_bin(&[
            "generate",
            "--model",
            p,
            "--ctx-size",
            "256",
            "--max-resident-mem",
            "8GB",
            "--max-new",
            "6",
            "--user",
            "Hi there",
            "--greedy",
            "--json",
        ]);
        let (out, err) = out_text(&o);
        assert_eq!(o.status.code(), Some(0), "{out}{err}");
        serde_json::from_str(out.lines().last().unwrap()).expect("JSON report")
    };
    let (g1, g2) = (run_gen(), run_gen());
    assert_eq!(g1["ids"], g2["ids"]);
    assert_eq!(g1["nonfinite"], 0);
}

#[test]
fn hrnax_cli_preflight_load_and_generate() {
    let d = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(d.path(), 95, &[3]).unwrap();
    let p = d.path().to_str().unwrap();

    // 1. preflight
    let o = run_bin(&[
        "preflight",
        "--model",
        p,
        "--ctx-size",
        "1024",
        "--slots",
        "2",
        "--max-resident-mem",
        "64GB",
    ]);
    let (out, err) = out_text(&o);
    assert!(matches!(o.status.code(), Some(0) | Some(3)), "{out}{err}");
    assert!(out.contains("format=hrnax-v1"), "{out}");
    assert!(out.contains("T8 experts (1, layers [3])"), "{out}");
    assert!(out.contains("weights.text"), "{out}");
    assert!(out.contains("weights.vision"), "{out}");

    // 2. load
    let o = run_bin(&[
        "load",
        "--model",
        p,
        "--ctx-size",
        "512",
        "--max-resident-mem",
        "8GB",
    ]);
    let (out, err) = out_text(&o);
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

    // 3. generate (--greedy deterministic, nonfinite == 0)
    let run_gen = || -> Value {
        let o = run_bin(&[
            "generate",
            "--model",
            p,
            "--ctx-size",
            "256",
            "--max-resident-mem",
            "8GB",
            "--max-new",
            "6",
            "--user",
            "Hi there",
            "--greedy",
            "--json",
        ]);
        let (out, err) = out_text(&o);
        assert_eq!(o.status.code(), Some(0), "{out}{err}");
        serde_json::from_str(out.lines().last().unwrap()).expect("JSON report")
    };
    let g1 = run_gen();
    let g2 = run_gen();
    assert_eq!(g1["ids"], g2["ids"]);
    assert_eq!(g1["nonfinite"], 0);
}

#[test]
fn hrnax_serve_http_streaming_drafter_and_vision_roundtrip() {
    serve_http_roundtrip(false);
}

#[test]
fn hrnax_v3_serve_http_streaming_drafter_and_vision_roundtrip() {
    serve_http_roundtrip(true);
}

fn serve_http_roundtrip(v3: bool) {
    struct Guard(Child);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let d = tempfile::tempdir().unwrap();
    if v3 {
        write_toy_hrnax_v3_pack(d.path(), 99, &toy_n0_layout(), &[3]).unwrap();
    } else {
        write_toy_hrnax_pack(d.path(), 99, &[3]).unwrap();
    }
    write_toy_drafter(d.path(), 100);
    let format = if v3 {
        "format=hrnax-v3"
    } else {
        "format=hrnax-v1"
    };

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let home = tempfile::tempdir().unwrap();
    let key = "hrnax-h4-serve-key";

    let mut child = bin()
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
        .env("HOME", home.path())
        .env("TMPDIR", home.path())
        .env("HIVENGINE_API_KEY", key)
        .args([
            "--serve",
            "--model",
            d.path().to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--api-key-env",
            "HIVENGINE_API_KEY",
            "--ctx-size",
            "512",
            "--max-concurrent",
            "2",
            "--max-resident-mem",
            "8GB",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn hivengine --serve");

    let err = child.stderr.take().unwrap();
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let lines_bg = Arc::clone(&lines);
    std::thread::spawn(move || {
        for line in BufReader::new(err).lines().map_while(Result::ok) {
            lines_bg.lock().unwrap().push(line);
        }
    });
    let mut srv = Guard(child);

    let deadline = Instant::now() + Duration::from_secs(60);
    let mut ready = false;
    while Instant::now() < deadline {
        if lines
            .lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("model ready"))
        {
            ready = true;
            break;
        }
        if srv.0.try_wait().unwrap().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    let stderr_now = || lines.lock().unwrap().join("\n");
    assert!(
        ready,
        "HR-NAX server did not become ready:\n{}",
        stderr_now()
    );
    assert!(stderr_now().contains(format), "{}", stderr_now());
    assert!(
        stderr_now().contains("hivengine: drafter: dflash2 2 layers"),
        "{}",
        stderr_now()
    );

    let send_post = |body: String| -> (String, String) {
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
        let (h, b) = raw.split_once("\r\n\r\n").expect("HTTP response");
        (h.to_owned(), b.to_owned())
    };

    // 1. Streaming SSE `/v1/chat/completions` roundtrip (drafting ON).
    let req_stream = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello HR-NAX"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": true,
    })
    .to_string();
    let (hs, bs) = send_post(req_stream);
    assert!(hs.starts_with("HTTP/1.1 200 "), "{hs}\n{bs}");
    assert!(bs.contains("data: [DONE]"), "missing SSE [DONE]:\n{bs}");
    let mut sse_chunks = 0usize;
    for line in bs.lines().filter_map(|l| l.strip_prefix("data: ")) {
        if line == "[DONE]" {
            continue;
        }
        let _: Value = serde_json::from_str(line).expect("valid SSE JSON chunk");
        sse_chunks += 1;
    }
    assert!(sse_chunks > 0, "expected >= 1 SSE chunk:\n{bs}");

    // 2. Non-streaming drafted vs plain (`enable_drafter: false`) match identically!
    let req_on = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
    })
    .to_string();
    let (h_on, b_on) = send_post(req_on);
    assert!(h_on.starts_with("HTTP/1.1 200 "), "{h_on}\n{b_on}");
    let v_on: Value = serde_json::from_str(&b_on).unwrap();
    assert!(
        v_on["usage"]["timings"]["draft_n"].as_u64().unwrap_or(0) > 0,
        "expected draft_n > 0: {v_on}"
    );

    let req_off = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "enable_drafter": false,
    })
    .to_string();
    let (h_off, b_off) = send_post(req_off);
    assert!(h_off.starts_with("HTTP/1.1 200 "), "{h_off}\n{b_off}");
    let v_off: Value = serde_json::from_str(&b_off).unwrap();
    assert_eq!(v_off["usage"]["timings"]["draft_n"], 0);
    assert_eq!(v_on["choices"], v_off["choices"], "drafted != plain");
    assert_eq!(
        v_on["usage"]["completion_tokens"],
        v_off["usage"]["completion_tokens"]
    );

    // 3. Multimodal BF16 image request over HTTP.
    let (png_bytes, _, _) = fixture_png();
    let data_url = format!("data:image/png;base64,{}", encode_b64(&png_bytes));
    let req_img = serde_json::json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": "Describe"},
            ]
        }],
        "max_tokens": 6,
        "temperature": 0.0,
    })
    .to_string();
    let (hi, bi) = send_post(req_img);
    assert!(hi.starts_with("HTTP/1.1 200 "), "{hi}\n{bi}");
    let vi: Value = serde_json::from_str(&bi).unwrap();
    assert!(
        vi["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0,
        "{vi}"
    );

    // 4. Clean SIGTERM shutdown exits 0.
    Command::new("/bin/kill")
        .args(["-TERM", &srv.0.id().to_string()])
        .status()
        .unwrap();
    let stop_deadline = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(st) = srv.0.try_wait().unwrap() {
            break st;
        }
        assert!(Instant::now() < stop_deadline, "server hung on SIGTERM");
        std::thread::sleep(Duration::from_millis(25));
    };
    assert_eq!(status.code(), Some(0), "SIGTERM status: {status:?}");
}
