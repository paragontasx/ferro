//! Inkling 2 capture and prompt-set tests (none loads a model):
//! - the capture writer of `tools/inkling_capture.py` (its standard-library `--selftest`) round-trips through
//!   this crate's reader, values included;
//! - the `ei-v1` prompt set's manifest: every request file and image matches its SHA-256;
//! - the synthetic image generator `tools/ei_images.py` is deterministic and reproduces the committed files.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use hrnax_eval::capture::Capture;
use hrnax_eval::metrics::argmax;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn python(args: &[&str]) {
    let out = Command::new("python3")
        .arg("-I")
        .args(args)
        .current_dir(repo_root())
        .output()
        .expect("python3 runs");
    assert!(
        out.status.success(),
        "python3 {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).expect("json reads")).expect("json parses")
}

// ---------------------------------------------------------------------------------------------------
// The writer round trip. The numbers mirror `selftest` / `selftest_row` in tools/inkling_capture.py.
// ---------------------------------------------------------------------------------------------------

const VOCAB: usize = 7;
const HIDDEN: usize = 4;
const TAPS: usize = 4;

fn selftest_row(prompt_index: usize, j: usize) -> (Vec<f32>, u32) {
    let best = (j + prompt_index) % VOCAB;
    let row = (0..VOCAB)
        .map(|v| {
            if v == best {
                10.0
            } else {
                0.25 * v as f32 - 0.5 * j as f32
            }
        })
        .collect();
    (row, best as u32)
}

fn selftest_capture() -> (TempDir, PathBuf) {
    let tmp = TempDir::new().expect("temp dir");
    let out = tmp.path().join("cap");
    python(&[
        "tools/inkling_capture.py",
        "--selftest",
        out.to_str().expect("utf-8 path"),
    ]);
    (tmp, out)
}

/// (name, kind, ids, generated, logits rows, stop, index in the selftest's order)
type Plan = (
    &'static str,
    &'static str,
    Vec<u32>,
    usize,
    usize,
    &'static str,
    usize,
);

fn check_capture(root: &Path, vision: bool, plans: &[Plan]) {
    let cap = Capture::open(root).unwrap_or_else(|e| panic!("{}: {e}", root.display()));
    let m = cap.manifest();
    assert_eq!(m.producer.engine, "mlx-lm");
    assert_eq!(m.settings.vision, vision);
    assert!(!m.settings.drafter);
    assert_eq!(m.settings.latent_bits, 16);
    assert_eq!(m.geometry.vocab as usize, VOCAB);
    assert_eq!(m.prompts.len(), plans.len());
    for (name, kind, ids, generated, rows, stop, index) in plans {
        let p = cap.prompt(name).expect("prompt record");
        assert_eq!(p.kind, *kind);
        assert_eq!(p.stop, *stop);
        assert!(!p.layers);
        assert_eq!(cap.read_ids(name).expect("ids"), *ids, "{name}");
        let generated_ids = cap.read_gen(name).expect("gen");
        assert_eq!(generated_ids.len(), *generated, "{name}");
        let logits = cap.read_logits(name).expect("logits");
        assert_eq!(logits.rows, *rows.min(generated), "{name}");
        for (j, &g) in generated_ids.iter().enumerate() {
            let (want, best) = selftest_row(*index, j);
            assert_eq!(g, best, "{name} gen[{j}]");
            if j < logits.rows {
                assert_eq!(logits.row(j), want.as_slice(), "{name} row {j}");
                assert_eq!(
                    cap.read_logits_row(name, j).expect("one row"),
                    want,
                    "{name} row {j}"
                );
                assert_eq!(
                    argmax(logits.row(j)) as u32,
                    g,
                    "{name}: gen[{j}] is its row's argmax"
                );
            }
        }
    }
}

#[test]
fn ei_capture_selftest_round_trips() {
    let (_tmp, out) = selftest_capture();
    check_capture(
        &out.join("text"),
        false,
        &[
            ("t-chat", "chat", vec![1, 2, 3], 4, 3, "budget", 0),
            ("t-raw", "raw", vec![4, 5], 2, 2, "eos", 1),
        ],
    );
    check_capture(
        &out.join("image"),
        true,
        &[("i-chat", "chat", vec![1, 200_054 % 7, 6], 3, 3, "budget", 2)],
    );

    // The extra folder: taps of every fed row (3 prompt + 4 generated), image rows, sizes from extra.json.
    let extra = out.join("extra");
    let doc = read_json(&extra.join("extra.json"));
    assert_eq!(doc["schema"], "hivengine-ei-extra-v1");
    assert_eq!(doc["complete"], true);
    assert_eq!(doc["hidden"].as_u64(), Some(HIDDEN as u64));
    assert_eq!(doc["taps"]["ids"], serde_json::json!([5, 23, 41, 48]));
    let taps = &doc["taps"]["prompts"]["t-chat"];
    let rows = taps["rows"].as_u64().expect("rows") as usize;
    assert_eq!(rows, 7);
    let bits = fs::read(extra.join(taps["file"].as_str().expect("file"))).expect("taps read");
    assert_eq!(bits.len(), rows * TAPS * HIDDEN * 2);
    for (i, c) in bits.as_chunks::<2>().0.iter().enumerate() {
        let (r, k) = (i / (TAPS * HIDDEN), i % (TAPS * HIDDEN));
        assert_eq!(u16::from_le_bytes(*c) as usize, r * 16 + k);
    }
    let img = &doc["images"]["prompts"]["i-chat"];
    assert_eq!(img["tokens"].as_u64(), Some(2));
    assert_eq!(img["first_pos"].as_u64(), Some(1));
    let rows_f32 = fs::read(extra.join(img["file"].as_str().expect("file"))).expect("rows read");
    let values: Vec<f32> = rows_f32
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        values,
        (0..2 * HIDDEN).map(|k| 0.5 * k as f32).collect::<Vec<_>>()
    );

    // No staging folder is left behind.
    for sub in ["text", "image", "extra"] {
        assert!(
            !out.join(format!("{sub}.partial")).exists(),
            "{sub}.partial left"
        );
    }
}

#[test]
fn ei_capture_vision_is_refused_for_other_producers() {
    let (_tmp, out) = selftest_capture();
    let manifest = out.join("image/manifest.json");
    let mut doc = read_json(&manifest);
    doc["producer"]["engine"] = Value::from("hivengine");
    fs::write(&manifest, serde_json::to_vec(&doc).expect("json")).expect("write");
    let err = Capture::open(&out.join("image"))
        .expect_err("a vision capture from a non-mlx-lm producer is refused");
    assert!(err.to_string().contains("settings.vision"), "{err}");
}

#[test]
fn ei_capture_refuses_to_overwrite() {
    let (_tmp, out) = selftest_capture();
    let run = Command::new("python3")
        .args(["-I", "tools/inkling_capture.py", "--selftest"])
        .arg(&out)
        .current_dir(repo_root())
        .output()
        .expect("python3 runs");
    assert!(
        !run.status.success(),
        "a second selftest into the same folder must refuse"
    );
}

// ---------------------------------------------------------------------------------------------------
// The prompt set.
// ---------------------------------------------------------------------------------------------------

/// Width, height and whether the PNG has an alpha channel (colour type 6), from its IHDR.
fn png_facts(png: &[u8]) -> (u64, u64, bool) {
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png[12..16], b"IHDR");
    let be = |a: usize| {
        u64::from(u32::from_be_bytes([
            png[a],
            png[a + 1],
            png[a + 2],
            png[a + 3],
        ]))
    };
    (be(16), be(20), png[25] == 6)
}

#[test]
fn ei_v1_manifest_hashes() {
    let base = repo_root().join("fixtures/prompts");
    let doc = read_json(&base.join("ei-v1.json"));
    assert_eq!(doc["schema"], "hivengine-prompts-ei-v1");
    let prompts = doc["prompts"].as_array().expect("prompts");
    assert_eq!(prompts.len(), 10, "7 text + 3 image prompts");

    let mut names = BTreeSet::new();
    let (mut text, mut image, mut taps) = (0, 0, Vec::new());
    let (mut odd_size, mut alpha) = (false, false);
    for p in prompts {
        let name = p["name"].as_str().expect("name");
        assert!(names.insert(name), "{name} twice");
        assert_eq!(p["new_tokens"].as_u64(), Some(128), "{name}");
        assert_eq!(p["logit_rows"].as_u64(), Some(128), "{name}");
        let kind = p["kind"].as_str().expect("kind");
        assert_eq!(
            kind,
            if name == "raw-code" { "raw" } else { "chat" },
            "{name}"
        );
        let request =
            fs::read(base.join(p["request"].as_str().expect("request"))).expect("request");
        assert_eq!(
            sha256_hex(&request),
            p["sha256"].as_str().expect("sha256"),
            "{name}: request file"
        );
        let req: Value = serde_json::from_slice(&request).expect("request parses");
        let images = p["images"].as_array().expect("images");
        if images.is_empty() {
            text += 1;
        } else {
            image += 1;
            assert_eq!(images.len(), 1, "{name}: one image per prompt");
            let parts = req["messages"][0]["content"].as_array().expect("parts");
            assert_eq!(
                parts[0]["type"], "image",
                "{name}: the image part comes first"
            );
        }
        if p["taps"].as_bool().expect("taps") {
            assert!(images.is_empty(), "{name}: taps are for text prompts");
            taps.push(name.to_owned());
        }
        for im in images {
            let png = fs::read(base.join(im["file"].as_str().expect("file"))).expect("png");
            assert_eq!(
                sha256_hex(&png),
                im["sha256"].as_str().expect("sha256"),
                "{name}: image"
            );
            let (w, h, a) = png_facts(&png);
            assert_eq!(Some(w), im["width"].as_u64(), "{name}");
            assert_eq!(Some(h), im["height"].as_u64(), "{name}");
            assert_eq!(Some(a), im["alpha"].as_bool(), "{name}");
            odd_size |= w % 40 != 0 || h % 40 != 0;
            alpha |= a;
        }
        if name == "chat-long" {
            let content = req["messages"][0]["content"]
                .as_str()
                .expect("chat-long content");
            assert!(
                content.len() >= 32_000,
                "chat-long must be long enough to cross 8,192 tokens ({} B)",
                content.len()
            );
        }
    }
    // Determinism check: regenerating into a temp dir reproduces the committed manifest & files byte-for-byte.
    let tmp = TempDir::new().expect("temp dir");
    let gen_dir = tmp.path().join("ei-v1");
    let gen_json = tmp.path().join("ei-v1.json");
    python(&[
        "tools/ei_prompts.py",
        "--out-dir",
        gen_dir.to_str().expect("utf-8"),
        "--out-json",
        gen_json.to_str().expect("utf-8"),
    ]);
    assert_eq!(
        fs::read(&gen_json).expect("gen json"),
        fs::read(base.join("ei-v1.json")).expect("committed json"),
        "ei-v1.json matches tools/ei_prompts.py output"
    );
    assert_eq!((text, image), (7, 3));
    assert_eq!(
        taps,
        ["chat-code", "chat-prose"],
        "two text prompts carry taps"
    );
    assert!(odd_size, "one image's size is not a multiple of 40 px");
    assert!(alpha, "one PNG has transparency");
    for want in [
        "chat-code",
        "chat-prose",
        "chat-maths",
        "chat-tool",
        "chat-long",
        "chat-greek",
        "raw-code",
        "img-digits",
        "img-blocks",
        "img-chart",
    ] {
        assert!(names.contains(want), "{want} missing");
    }
    // The tool turn: tools declared, the model's call, the tool's answer last.
    let tool: Value =
        serde_json::from_slice(&fs::read(base.join("ei-v1/chat-tool.json")).expect("read"))
            .expect("json");
    assert_eq!(tool["tools"].as_array().map(Vec::len), Some(1));
    let roles: Vec<&str> = tool["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .map(|m| m["role"].as_str().expect("role"))
        .collect();
    assert_eq!(roles, ["user", "assistant", "tool"]);
}

#[test]
fn ei_v1_images_are_deterministic() {
    let tmp = TempDir::new().expect("temp dir");
    let (a, b) = (tmp.path().join("a"), tmp.path().join("b"));
    for dir in [&a, &b] {
        python(&["tools/ei_images.py", "--out", dir.to_str().expect("utf-8")]);
    }
    let committed = repo_root().join("fixtures/prompts/ei-v1");
    for name in ["img-digits.png", "img-blocks.png", "img-chart.png"] {
        let first = fs::read(a.join(name)).expect("first");
        assert_eq!(
            first,
            fs::read(b.join(name)).expect("second"),
            "{name}: two runs differ"
        );
        assert_eq!(
            first,
            fs::read(committed.join(name)).expect("committed"),
            "{name}: differs from the committed file"
        );
    }
}
