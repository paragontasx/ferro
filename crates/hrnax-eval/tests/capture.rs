//! Capture format tests: round-trip through the writer and reader, plus strict error reporting for
//! missing, truncated, oversized, empty, or incomplete capture files.

use std::fs;
use std::path::Path;

use tempfile::TempDir;

use hrnax_eval::capture::{
    Capture, CaptureError, CaptureWriter, Geometry, Manifest, PackInfo, Producer, PromptRecord,
    SCHEMA, Settings, WalkRecord,
};

fn boundary_bits(layer: u32) -> Vec<u16> {
    assert!(layer <= 3);
    (0..5 * 2 * 4)
        .map(|i| 0x3800 + (i as u16) * 7 + (layer as u16) * 13)
        .collect()
}

fn row_bits(layer: u32, tag: u16) -> Vec<u16> {
    (0..5 * 4)
        .map(|i| tag + (i as u16) * 11 + (layer as u16) * 3)
        .collect()
}

fn dec_bits(tag: u16) -> Vec<u16> {
    (0..2 * 4).map(|i| tag + (i as u16) * 5).collect()
}

fn moe_ids() -> Vec<u32> {
    vec![0, 1, 1, 0, 0, 1, 1, 0, 0, 1]
}

fn dec_ids() -> Vec<u32> {
    vec![1, 0, 0, 1]
}

fn moe_w() -> Vec<f32> {
    vec![0.5; 10]
}

fn dec_w() -> Vec<f32> {
    vec![0.25; 4]
}

fn dec_rows() -> Vec<u32> {
    vec![3, 4]
}

fn write_walk_files(w: &mut CaptureWriter) {
    for layer in 0..=3u32 {
        w.append_boundary("walk", layer, &boundary_bits(layer))
            .expect("boundary rows");
    }
    for layer in [0u32, 1] {
        w.write_dense_x("walk", layer, &row_bits(layer, 0x3100))
            .expect("dense x");
        w.write_dense_y("walk", layer, &row_bits(layer, 0x3200))
            .expect("dense y");
    }
    w.write_moe_x("walk", 2, &row_bits(2, 0x4100))
        .expect("moe x");
    w.write_moe_ids("walk", 2, &moe_ids()).expect("moe ids");
    w.write_moe_w("walk", 2, &moe_w()).expect("moe w");
    w.write_moe_routed("walk", 2, &row_bits(2, 0x4300))
        .expect("routed");
    w.write_moe_shared("walk", 2, &row_bits(2, 0x4400))
        .expect("shared");
    w.write_moe_y("walk", 2, &row_bits(2, 0x4500)).expect("y");
    w.write_dec_rows("walk", 2, &dec_rows()).expect("dec rows");
    w.write_dec_ids("walk", 2, &dec_ids()).expect("dec ids");
    w.write_dec_w("walk", 2, &dec_w()).expect("dec w");
    w.write_dec_routed("walk", 2, &dec_bits(0x4580))
        .expect("dec routed");
    w.write_dec_shared("walk", 2, &dec_bits(0x45c0))
        .expect("dec shared");
    w.write_dec_y("walk", 2, &dec_bits(0x4600)).expect("dec y");
}

fn round_trip_manifest() -> Manifest {
    Manifest {
        schema: SCHEMA.to_owned(),
        producer: Producer {
            engine: "hivengine".to_owned(),
            version: "0.5.0".to_owned(),
            commit: "roundtrip".to_owned(),
            binary_sha256: "a".repeat(64),
        },
        pack: PackInfo {
            name: "test pack".to_owned(),
            config_sha256: "test".to_owned(),
        },
        settings: Settings {
            latent_bits: 16,
            drafter: false,
            vision: false,
            chunk: 2048,
            effort: "high".to_owned(),
        },
        geometry: Geometry {
            vocab: 4,
            hidden: 4,
            streams: 2,
            layers: 3,
            experts: 2,
            topk: 2,
        },
        prompts: vec![
            PromptRecord {
                name: "canary".to_owned(),
                kind: "raw".to_owned(),
                prompt_tokens: 3,
                generated: 4,
                logits_rows: 2,
                layers: false,
                masked_changes: 1,
                stop: "budget".to_owned(),
                cut_from: 0,
            },
            PromptRecord {
                name: "walk".to_owned(),
                kind: "raw".to_owned(),
                prompt_tokens: 5,
                generated: 2,
                logits_rows: 2,
                layers: true,
                masked_changes: 0,
                stop: "eos".to_owned(),
                cut_from: 0,
            },
        ],
        walks: vec![WalkRecord {
            name: "walk".to_owned(),
            moe_layers: 1,
            dense_layers: 2,
            walk_rows: 2,
            boundary_mismatches: 0,
        }],
        complete: true,
    }
}

fn write_canary(w: &mut CaptureWriter, gen_ids: &[u32], logit_rows: usize) {
    w.begin_prompt("canary", false).expect("begin canary");
    w.write_prompt_text("canary", "1 2 3").expect("prompt.txt");
    w.write_ids("canary", &[1, 2, 3]).expect("ids");
    for id in gen_ids {
        w.append_gen("canary", &[*id]).expect("gen");
    }
    for j in 0..logit_rows {
        let mut row = [0.0f32; 4];
        row[j] = 1.0;
        w.append_logits_row("canary", &row).expect("logits row");
    }
}

fn write_walk(w: &mut CaptureWriter) {
    w.begin_prompt("walk", true).expect("begin walk");
    w.write_prompt_text("walk", "1 2 3 0 1")
        .expect("prompt.txt");
    w.write_ids("walk", &[1, 2, 3, 0, 1]).expect("ids");
    for id in [2u32, 0] {
        w.append_gen("walk", &[id]).expect("gen");
    }
    w.append_logits_row("walk", &[0.0, 0.0, 3.0, 0.0])
        .expect("logits row 0");
    w.append_logits_row("walk", &[0.0, 1.0, 0.0, 0.0])
        .expect("logits row 1");
    write_walk_files(w);
}

fn write_fixture_capture(root: &Path) -> Manifest {
    let mut w = CaptureWriter::create(root).expect("create");
    write_canary(&mut w, &[1, 2, 0, 2], 2);
    write_walk(&mut w);
    let manifest = round_trip_manifest();
    w.finish(&manifest).expect("finish");
    manifest
}

#[test]
fn capture_round_trips() {
    let tmp = TempDir::new().expect("temp dir");
    let root = tmp.path().join("cap");
    let manifest = write_fixture_capture(&root);
    assert!(
        !tmp.path().join("cap.partial").exists(),
        "the staging folder is renamed away"
    );
    assert!(
        root.join("manifest.json").is_file(),
        "the manifest is there"
    );

    let capture = Capture::open(&root).expect("the capture reopens");
    assert_eq!(capture.manifest(), &manifest);
    assert_eq!(capture.read_ids("canary").unwrap(), vec![1, 2, 3]);
    assert_eq!(capture.read_gen("canary").unwrap(), vec![1, 2, 0, 2]);
    let logits = capture.read_logits("canary").unwrap();
    assert_eq!(logits.row(0), &[1.0, 0.0, 0.0, 0.0]);
    assert_eq!(logits.row(1), &[0.0, 1.0, 0.0, 0.0]);
    assert_eq!(capture.read_gen("walk").unwrap(), vec![2, 0]);
    for layer in 0..=3u32 {
        assert_eq!(
            capture.read_boundary("walk", layer).unwrap(),
            boundary_bits(layer),
            "b-{layer:02}"
        );
    }
    for layer in [0u32, 1] {
        assert_eq!(
            capture.read_dense_x("walk", layer).unwrap(),
            row_bits(layer, 0x3100)
        );
        assert_eq!(
            capture.read_dense_y("walk", layer).unwrap(),
            row_bits(layer, 0x3200)
        );
    }
    assert_eq!(capture.read_moe_x("walk", 2).unwrap(), row_bits(2, 0x4100));
    assert_eq!(capture.read_moe_ids("walk", 2).unwrap(), moe_ids());
    assert_eq!(capture.read_moe_w("walk", 2).unwrap(), moe_w());
    assert_eq!(
        capture.read_moe_routed("walk", 2).unwrap(),
        row_bits(2, 0x4300)
    );
    assert_eq!(
        capture.read_moe_shared("walk", 2).unwrap(),
        row_bits(2, 0x4400)
    );
    assert_eq!(capture.read_moe_y("walk", 2).unwrap(), row_bits(2, 0x4500));
    assert_eq!(capture.read_dec_rows("walk", 2).unwrap(), dec_rows());
    assert_eq!(capture.read_dec_ids("walk", 2).unwrap(), dec_ids());
    assert_eq!(capture.read_dec_w("walk", 2).unwrap(), dec_w());
    assert_eq!(
        capture.read_dec_routed("walk", 2).unwrap(),
        dec_bits(0x4580)
    );
    assert_eq!(
        capture.read_dec_shared("walk", 2).unwrap(),
        dec_bits(0x45c0)
    );
    assert_eq!(capture.read_dec_y("walk", 2).unwrap(), dec_bits(0x4600));

    assert!(matches!(
        CaptureWriter::create(&root).unwrap_err(),
        CaptureError::AlreadyExists(_)
    ));
    let partial = tmp.path().join("other.partial");
    fs::create_dir_all(&partial).unwrap();
    assert!(matches!(
        CaptureWriter::create(&tmp.path().join("other")).unwrap_err(),
        CaptureError::StagingExists(_)
    ));
    fs::remove_dir_all(&partial).unwrap();

    let bad = Manifest {
        prompts: manifest
            .prompts
            .iter()
            .map(|p| {
                let mut p = p.clone();
                if p.name == "canary" {
                    p.generated = 3;
                }
                p
            })
            .collect(),
        ..manifest.clone()
    };
    let bad_root = tmp.path().join("bad");
    let mut w = CaptureWriter::create(&bad_root).expect("create bad");
    write_canary(&mut w, &[1, 2, 0, 2], 1);
    write_walk(&mut w);
    let err = w.finish(&bad).expect_err("the gen count is wrong");
    assert!(
        err.to_string().contains("prompts/canary/gen.u32"),
        "the error names the file: {err}"
    );
    assert!(
        !bad_root.join("manifest.json").exists(),
        "the manifest is never written on a failed finish"
    );
    assert!(!bad_root.exists(), "nothing was renamed on a failed finish");
}

#[test]
fn truncated_or_missing_file_is_named() {
    let tmp = TempDir::new().expect("temp dir");
    let orig = tmp.path().join("orig");
    write_fixture_capture(&orig);
    let root = tmp.path().join("capture");
    copy_tree(&orig, &root);

    fs::remove_file(root.join("prompts/walk/moe/L02/routed.bf16")).expect("remove routed.bf16");
    let logits = root.join("prompts/canary/logits.f32");
    let bytes = fs::read(&logits).unwrap();
    fs::write(&logits, &bytes[..bytes.len() - 4]).unwrap();
    let gen_path = root.join("prompts/canary/gen.u32");
    let bytes = fs::read(&gen_path).unwrap();
    let mut extra = bytes.clone();
    extra.extend_from_slice(&[0, 0, 0, 0]);
    fs::write(&gen_path, extra).unwrap();
    fs::write(root.join("prompts/canary/prompt.txt"), b"").unwrap();

    let err = Capture::open(&root).expect_err("the capture is not complete");
    let text = err.to_string();
    assert!(
        text.contains("prompts/walk/moe/L02/routed.bf16") && text.contains("missing"),
        "the missing file is named: {text}"
    );
    assert!(
        text.contains("prompts/canary/logits.f32") && text.contains("truncated"),
        "the truncated file is named: {text}"
    );
    assert!(
        text.contains("prompts/canary/gen.u32") && text.contains("oversized"),
        "the oversized file is named: {text}"
    );
    assert!(
        text.contains("prompts/canary/prompt.txt") && text.contains("empty"),
        "the empty text is named: {text}"
    );

    fs::remove_file(root.join("manifest.json")).unwrap();
    let err = Capture::open(&root).expect_err("no manifest");
    assert!(
        err.to_string().contains("manifest.json") && err.to_string().contains("No such file"),
        "the missing manifest is named: {err}"
    );

    let mut incomplete = Manifest::read(&orig).unwrap();
    incomplete.complete = false;
    let partial = tmp.path().join("incomplete");
    fs::create_dir_all(partial.join("prompts")).unwrap();
    fs::write(
        partial.join("manifest.json"),
        serde_json::to_string_pretty(&incomplete).unwrap(),
    )
    .unwrap();
    let err = Capture::open(&partial).expect_err("complete is false");
    assert!(
        err.to_string().contains("complete is false"),
        "an incomplete manifest is refused: {err}"
    );
}

#[test]
fn accepts_torch_fp32_and_legacy_schema() {
    let tmp = TempDir::new().expect("temp dir");
    let orig = tmp.path().join("orig");
    write_fixture_capture(&orig);

    // PyTorch FP32 reference capture with 32-bit KV/latent opens cleanly.
    let fp32 = tmp.path().join("fp32");
    copy_tree(&orig, &fp32);
    let mut m = Manifest::read(&orig).unwrap();
    m.producer.engine = "torch-fp32".to_owned();
    m.settings.latent_bits = 32;
    fs::write(
        fp32.join("manifest.json"),
        serde_json::to_string_pretty(&m).unwrap(),
    )
    .unwrap();
    let cap = Capture::open(&fp32).expect("torch-fp32 + latent_bits 32 opens");
    assert_eq!(cap.manifest().producer.engine, "torch-fp32");
    assert_eq!(cap.manifest().settings.latent_bits, 32);

    // Pre-rename legacy schema string still opens cleanly.
    let legacy = tmp.path().join("legacy");
    copy_tree(&orig, &legacy);
    let mut m_leg = Manifest::read(&orig).unwrap();
    m_leg.schema = "hive-exl3-capture-v1".to_owned();
    fs::write(
        legacy.join("manifest.json"),
        serde_json::to_string_pretty(&m_leg).unwrap(),
    )
    .unwrap();
    let cap_leg = Capture::open(&legacy).expect("legacy hive-exl3-capture-v1 schema opens");
    assert_eq!(cap_leg.manifest().schema, "hive-exl3-capture-v1");
}

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).expect("create dir");
    for entry in fs::read_dir(from).expect("read dir") {
        let entry = entry.expect("dir entry");
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).expect("copy file");
        }
    }
}
