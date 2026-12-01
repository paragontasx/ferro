use std::path::Path;
use std::process::{Command, Output};

use safetensors_mmap::testkit::{Broken, write_index, write_shard, write_shard_broken};
use serde_json::json;

const BIN: &str = env!("CARGO_BIN_EXE_hivengine");

fn run(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .output()
        .expect("run hivengine")
}

fn stdout(o: &Output) -> String {
    String::from_utf8(o.stdout.clone()).unwrap()
}

/// An `hrnax-v1` T8 dense group `m.layers.<l>.proj` (128 -> 256).
fn dense_t8(l: u32) -> Vec<(String, &'static str, Vec<u64>, Vec<u8>)> {
    let b = format!("m.layers.{l}.proj");
    vec![
        (
            format!("{b}.hrq_w"),
            "I8",
            vec![256, 128],
            vec![0; 256 * 128],
        ),
        (format!("{b}.hrq_s"), "F16", vec![256], ones_f16(256)),
        (format!("{b}.hrq_su"), "F16", vec![128], ones_f16(128)),
    ]
}

/// `n` F16 ones (scales and su must be finite and non-zero under value checks).
fn ones_f16(n: usize) -> Vec<u8> {
    0x3C00u16.to_le_bytes().repeat(n)
}

fn write_config(dir: &Path, int8_embed: bool) {
    let cfg = json!({
        "quantization_config": {
            "quant_method": "hrnax",
            "format_version": 1,
            "scale_granularity": "per_row",
            "block_size": null,
            "rotation": "h128_p_h128",
            "mid_riser": true,
            "act_dtype": "float16",
            "t8_expert_layers": [],
            "int8_embed": int8_embed
        }
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
}

fn write_pack(dir: &Path, tensors: &[(String, &'static str, Vec<u64>, Vec<u8>)]) {
    let specs: Vec<(&str, &str, &[u64], &[u8])> = tensors
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
        .collect();
    write_shard(&dir.join("model-00001-of-00001.safetensors"), &specs, &[]);
    let idx: Vec<(&str, &str)> = tensors
        .iter()
        .map(|t| (t.0.as_str(), "model-00001-of-00001.safetensors"))
        .collect();
    write_index(&dir.join("model.safetensors.index.json"), &idx);
    write_config(dir, false);
}

fn plain(
    name: &str,
    dtype: &'static str,
    n: u64,
    size: usize,
) -> (String, &'static str, Vec<u64>, Vec<u8>) {
    (name.to_string(), dtype, vec![n], vec![0; n as usize * size])
}

#[test]
fn admits_exit_0_and_prints_summary() {
    let d = tempfile::tempdir().unwrap();
    let mut t = dense_t8(0);
    t.push(plain("m.norm.weight", "BF16", 4, 2));
    t.push(plain("m.embed.weight", "F32", 4, 4));
    write_pack(d.path(), &t);
    let o = run(&["admit", d.path().to_str().unwrap()]);
    let s = stdout(&o);
    assert_eq!(o.status.code(), Some(0), "{s}");
    let lines: Vec<&str> = s.lines().collect();
    assert_eq!(lines[0], format!("pack     {}", d.path().display()));
    assert_eq!(
        lines[1],
        "mode     full (safetensors headers + config.json quantization_config + tensor values)"
    );
    assert_eq!(lines[2], "shards   1   tensors 5");
    assert_eq!(lines[3], "index    model.safetensors.index.json 5 names");
    assert!(
        lines[4].starts_with("hrnax    1 dense   0 expert banks (T4 0, T8 0)"),
        "{}",
        lines[4]
    );
    assert_eq!(lines[5], "plain    2 tensors   0.00 GiB");
    assert_eq!(lines[6], "         BF16 1   F32 1");
    assert_eq!(lines[7], "unknown  0");
    assert_eq!(lines[8], "refused  0");
    assert_eq!(lines[9], "ADMITTED");
    assert_eq!(lines.len(), 10);
}

#[test]
fn refused_exit_1_and_names_the_tensor() {
    let d = tempfile::tempdir().unwrap();
    let mut t = dense_t8(0);
    t.push(plain("m.table", "I32", 4, 4));
    t.push(("m.odd".into(), "F128", vec![1], vec![0; 16]));
    write_pack(d.path(), &t);
    let o = run(&["admit", d.path().to_str().unwrap()]);
    let s = stdout(&o);
    assert_eq!(o.status.code(), Some(1), "{s}");
    assert!(s.contains("\nunknown  1\nunknown m.odd F128\n"), "{s}");
    assert!(
        s.contains("\nrefused  1\nrefused UnsupportedPlainDtype m.table I32 [4]\n"),
        "{s}"
    );
    assert_eq!(s.lines().last(), Some("REFUSED"));
}

#[test]
fn broken_pack_exit_2() {
    let d = tempfile::tempdir().unwrap();
    let b = Broken {
        truncate: Some(20),
        ..Default::default()
    };
    write_shard_broken(
        &d.path().join("bad.safetensors"),
        &[("a", "U8", &[64], &[0; 64])],
        &[],
        &b,
    );
    let o = run(&["admit", d.path().to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(2));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("bad.safetensors"), "{err}");
    assert!(o.stdout.is_empty());
    let empty = tempfile::tempdir().unwrap();
    let o = run(&["admit", empty.path().to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("no *.safetensors"));
    let o = run(&[]);
    assert_eq!(o.status.code(), Some(2));
    let o = run(&["--serve"]);
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&o.stderr).trim(),
        "hivengine: bad value for --model"
    );
}

#[test]
fn json_lists_every_tensor() {
    let d = tempfile::tempdir().unwrap();
    let mut t = dense_t8(0);
    t.extend(dense_t8(1));
    t.push(plain("m.table", "I32", 4, 4));
    write_pack(d.path(), &t);
    let o = run(&["admit", d.path().to_str().unwrap(), "--json"]);
    assert_eq!(o.status.code(), Some(1));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["mode"], "full");
    let tensors = v["tensors"].as_array().unwrap();
    assert_eq!(tensors.len(), t.len());
    let names: Vec<&str> = tensors
        .iter()
        .map(|x| x["name"].as_str().unwrap())
        .collect();
    for (n, ..) in &t {
        assert!(names.contains(&n.as_str()), "{n}");
    }
    let table = tensors.iter().find(|x| x["name"] == "m.table").unwrap();
    assert_eq!(table["verdict"], "refused");
    assert_eq!(table["refusal"], "UnsupportedPlainDtype");
    assert_eq!(table["dtype"], "I32");
    assert_eq!(table["class"], "plain");
    let s = &v["summary"];
    assert_eq!(s["unknown"], 0);
    assert_eq!(s["refused_tensors"], 1);
    assert_eq!(s["dense_groups"], 2);
    assert_eq!(s["t8_weight_bytes"], 2 * 256 * 128);
    assert_eq!(s["scale_bytes"], 2 * 256 * 2);
    assert_eq!(s["su_bytes"], 2 * 128 * 2);
    assert_eq!(s["plain_bytes"], 0);
    assert_eq!(v["dense_groups"].as_array().unwrap().len(), 2);
    assert_eq!(v["dense_groups"][0]["base"], "m.layers.0.proj");
    assert_eq!(v["shards"].as_array().unwrap().len(), 1);
    assert_eq!(v["index"][0]["names"], t.len());
}

#[test]
fn headers_only_gates_config_but_reads_no_values() {
    // The version / policy gate applies in both modes.
    let d = tempfile::tempdir().unwrap();
    write_pack(d.path(), &dense_t8(0));
    write_config(d.path(), true); // `int8_embed: true` is refused
    for extra in [&[][..], &["--headers-only"][..]] {
        let mut a = vec!["admit", d.path().to_str().unwrap()];
        a.extend_from_slice(extra);
        let o = run(&a);
        assert_eq!(o.status.code(), Some(1), "{extra:?}");
        assert!(stdout(&o).contains("config   refused"), "{}", stdout(&o));
    }

    // A zero scale is a value error: full mode refuses it, headers-only reads no values.
    let d = tempfile::tempdir().unwrap();
    let mut t = dense_t8(0);
    t[1].3 = vec![0; 256 * 2];
    write_pack(d.path(), &t);
    let full = run(&["admit", d.path().to_str().unwrap()]);
    assert_eq!(full.status.code(), Some(1));
    assert!(
        stdout(&full).contains("refused BadScaleValue m.layers.0.proj.hrq_s"),
        "{}",
        stdout(&full)
    );
    let h = run(&["admit", d.path().to_str().unwrap(), "--headers-only"]);
    let s = stdout(&h);
    assert_eq!(h.status.code(), Some(0), "{s}");
    assert!(
        s.contains("mode     headers-only (safetensors headers + config.json; no tensor values)")
    );
    assert_eq!(s.lines().last(), Some("ADMITTED"));

    // A v3 config: format_version 3 needs per-layer tiers, in both modes.
    let cfg = json!({"quantization_config": {
        "quant_method": "hrnax", "format_version": 3, "scale_granularity": "per_row",
        "rotation": "h128_p_h128", "mid_riser": true, "act_dtype": "float16"}});
    std::fs::write(d.path().join("config.json"), cfg.to_string()).unwrap();
    let h = run(&["admit", d.path().to_str().unwrap(), "--headers-only"]);
    assert_eq!(h.status.code(), Some(1));
    assert!(stdout(&h).contains("config   refused"), "{}", stdout(&h));

    // Native expert tensors without any config.json: refused (storage-only cannot admit them).
    let d = tempfile::tempdir().unwrap();
    let mut t = dense_t8(0);
    t.push((
        "m.layers.0.mlp.experts.w13_weight".into(),
        "U8",
        vec![2, 256, 64],
        vec![0; 2 * 256 * 64],
    ));
    write_pack(d.path(), &t);
    std::fs::remove_file(d.path().join("config.json")).unwrap();
    let h = run(&["admit", d.path().to_str().unwrap(), "--headers-only"]);
    let s = stdout(&h);
    assert_eq!(h.status.code(), Some(1), "{s}");
    assert!(s.contains("no config.json: v1 classes only"), "{s}");
    assert!(
        s.contains("refused BadConfig m.layers.0.mlp.experts.w13_weight"),
        "{s}"
    );
}

#[test]
fn classes_collapses_digits() {
    let d = tempfile::tempdir().unwrap();
    let mut t = dense_t8(0);
    t.extend(dense_t8(11));
    t.push(plain("m.layers.0.norm.weight", "BF16", 4, 2));
    t.push(plain("m.layers.11.norm.weight", "BF16", 4, 2));
    write_pack(d.path(), &t);
    let o = run(&["admit", d.path().to_str().unwrap(), "--classes", "--names"]);
    let s = stdout(&o);
    assert_eq!(o.status.code(), Some(0), "{s}");
    assert!(s.contains("classes  dense (1 patterns)"), "{s}");
    assert!(
        s.contains("         m.layers.#.proj   128->256 (2)   T8 2"),
        "{s}"
    );
    assert!(
        s.contains("         m.layers.#.norm.weight   BF16 2"),
        "{s}"
    );
    assert!(!s.contains("m.layers.11.proj   "), "{s}");
    assert!(
        s.contains("admitted hrq-w-t8 I8 [256, 128] m.layers.11.proj.hrq_w"),
        "{s}"
    );
    assert_eq!(s.lines().last(), Some("ADMITTED"));
}

#[test]
fn admits_a_tiny_v3_native_pack() {
    use hrnax_format::testkit::{tiny_n0_layout, write_tiny_inkling_v3_pack};
    let d = tempfile::tempdir().unwrap();
    let mut layout = tiny_n0_layout();
    layout.attn_tiers[0] = hrnax_format::AttnTier::Bf16;
    write_tiny_inkling_v3_pack(d.path(), &layout, |_| {});
    let dir = d.path().to_str().unwrap();
    for mode in [&[][..], &["--headers-only"][..]] {
        let mut a = vec!["admit", dir, "--classes"];
        a.extend_from_slice(mode);
        let o = run(&a);
        let s = stdout(&o);
        assert_eq!(o.status.code(), Some(0), "{s}");
        assert!(
            s.contains("native   24 expert banks (NVFP4 20, MXFP8 4)"),
            "{s}"
        );
        assert!(s.contains("bf16     6 dense"), "{s}");
        assert!(
            s.contains(
                "model.llm.layers.#.mlp.experts   NVFP4 4x(128->128) (20), MXFP8 4x(128->128) (4)"
            ),
            "{s}"
        );
        assert_eq!(s.lines().last(), Some("ADMITTED"));
    }
    let o = run(&["admit", dir, "--json"]);
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["native_banks"].as_array().unwrap().len(), 24);
    assert_eq!(v["native_banks"][0]["values_checked"], true);
    assert_eq!(v["dense_bf16"].as_array().unwrap().len(), 6);
    assert_eq!(v["summary"]["nvfp4_expert_banks"], 20);
}

#[test]
fn serve_help_documents_max_body_mib_and_bad_values_exit_2() {
    let help = run(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    let out = stdout(&help);
    assert!(
        out.contains("--max-body-mib <N>") && out.contains("1..=1024") && out.contains("256"),
        "missing --max-body-mib in --help:\n{out}"
    );

    for bad in ["0", "1025", "abc"] {
        let o = run(&[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--max-body-mib",
            bad,
        ]);
        assert_eq!(o.status.code(), Some(2), "bad={bad}");
        assert_eq!(
            String::from_utf8_lossy(&o.stderr).trim(),
            "hivengine: bad value for --max-body-mib",
            "bad={bad}"
        );
    }
}
