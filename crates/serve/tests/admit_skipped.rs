//! `hivengine admit` names a skipped `mtp.safetensors` in text and JSON.

use std::process::Command;

use safetensors_mmap::testkit::{write_index, write_shard};

const BIN: &str = env!("CARGO_BIN_EXE_hivengine");

#[test]
fn admit_reports_mtp_skipped() {
    let d = tempfile::tempdir().unwrap();
    let w = [0u8; 8];
    write_shard(
        &d.path().join("model-00001-of-00001.safetensors"),
        &[("m.norm.weight", "BF16", &[4], &w)],
        &[],
    );
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[("m.norm.weight", "model-00001-of-00001.safetensors")],
    );
    write_shard(
        &d.path().join("mtp.safetensors"),
        &[("mtp.a", "BF16", &[4], &w), ("mtp.b", "BF16", &[4], &w)],
        &[],
    );
    let dir = d.path().to_str().unwrap();

    let o = Command::new(BIN)
        .args(["admit", "--headers-only", dir])
        .output()
        .unwrap();
    let text = String::from_utf8(o.stdout).unwrap();
    assert!(o.status.success(), "{text}");
    assert!(
        text.contains("skipped  mtp.safetensors 2 tensors (built-in draft head)\n"),
        "{text}"
    );
    assert!(
        text.contains("unknown  0\n") && text.contains("refused  0\n"),
        "{text}"
    );

    let o = Command::new(BIN)
        .args(["admit", "--headers-only", "--json", dir])
        .output()
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["skipped"][0]["file"], "mtp.safetensors");
    assert_eq!(v["skipped"][0]["reason"], "built-in draft head");
    assert_eq!(v["skipped"][0]["tensors"], 2);
    assert_eq!(v["summary"]["skipped_files"], 1);
    assert_eq!(v["summary"]["tensors"], 1);
}
