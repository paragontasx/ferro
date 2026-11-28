//! Cross-language check: `tools/hrnax/native_pack.py` (Python, stdlib only) builds an `hrnax-v3`
//! pack from a toy v1 pack + a toy "release", and Rust `HrnaxPack::open` admits it with value
//! checks on. The pack must match `hrnax_ref::expected_manifest_v3` exactly and carry the release's
//! bytes unchanged.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use hrnax_format::testkit::{
    RawTensor, manifest_tensors, manifest_tensors_v3, tiny_inkling2_arch, tiny_inkling2_arch_v4,
    tiny_speed_v1_layout, write_pack,
};
use hrnax_format::{AttnTier, HrnaxPack, NativeFormat, QuantizationConfig, V3Layout};
use hrnax_ref::{
    PackOptions, SplitMix64, expected_manifest_v3, expected_manifest_v4, verify_manifest_names,
};
use tempfile::TempDir;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/hrnax/native_pack.py")
}

/// Deterministic bytes that pass admission value checks for the tensor `t`.
fn fill(t: &mut RawTensor, rng: &mut SplitMix64) {
    let n = t.name.as_str();
    let mut byte = || (rng.next_u64() & 0xFF) as u8;
    if n.ends_with("_weight_amax") {
        for c in t.bytes.as_chunks_mut::<4>().0 {
            let v = 0.5f32 + f32::from(byte()) / 64.0;
            c.copy_from_slice(&v.to_le_bytes());
        }
    } else if n.ends_with("_weight_outer_scale_denominator") {
        t.bytes.copy_from_slice(&2688.0f32.to_le_bytes());
    } else if n.ends_with("_weight_scale") && t.dtype == "U8" {
        // E8M0 within 120..=135 (span <= 15) ...
        for b in &mut t.bytes {
            *b = 120 + byte() % 16;
        }
    } else if ((n.ends_with("_weight") || n.ends_with("_weight_scale")) && n.contains(".experts."))
        || t.dtype == "F8_E4M3"
    {
        // Any byte except the E4M3 NaNs 0x7F / 0xFF.
        for b in &mut t.bytes {
            *b = byte() % 0x7F;
        }
    } else if n.ends_with(".hrq_s") || n.ends_with(".hrq_su") {
        // Already F16 ones from the testkit.
    } else {
        for b in &mut t.bytes {
            *b = byte();
        }
    }
}

fn file_bytes(hp: &HrnaxPack, name: &str) -> Vec<u8> {
    let id = hp.pack().find(name).unwrap_or_else(|| panic!("{name}"));
    hp.bytes(id).to_vec()
}

#[test]
fn python_written_v3_pack_admits_in_rust() {
    let arch = tiny_inkling2_arch();
    let opts = PackOptions::default();
    let tmp = TempDir::new().unwrap();
    let (rel_dir, base_dir, out_dir) = (
        tmp.path().join("release"),
        tmp.path().join("base"),
        tmp.path().join("n0"),
    );

    // Toy release: native experts (NVFP4 0..20, MXFP8 20..24), BF16 attention, BF16 head.
    let mut rel_layout = V3Layout::n0(24, 20);
    rel_layout.attn_tiers = vec![AttnTier::Bf16; 24];
    let mut rng = SplitMix64::new(0x006e_7061_636b);
    let mut release: Vec<RawTensor> = manifest_tensors_v3(&arch, &opts, &rel_layout)
        .into_iter()
        .filter(|t| !t.name.starts_with("model.llm.unembed.hrq_"))
        .collect();
    release.push(RawTensor::zeros(
        "model.llm.unembed.weight",
        "BF16",
        vec![arch.vocab_size, arch.hidden_size],
        2,
    ));
    for t in &mut release {
        fill(t, &mut rng);
    }
    // One MXFP8 row (layer 21 w2, row 5) with an exponent span of 16: a "wide" row.
    {
        let s = release
            .iter_mut()
            .find(|t| t.name == "model.llm.layers.21.mlp.experts.w2_weight_scale")
            .unwrap();
        s.bytes[5 * 4] = 110;
        s.bytes[5 * 4 + 1] = 126;
    }
    write_pack(&rel_dir, None, &release);

    // Toy v1 base pack: T8 attention/head, T4 experts, plain tensors identical to the release.
    let by_name: BTreeMap<&str, &RawTensor> =
        release.iter().map(|t| (t.name.as_str(), t)).collect();
    let mut base = manifest_tensors(&arch, &opts);
    for t in &mut base {
        if let Some(r) = by_name.get(t.name.as_str()) {
            t.bytes.clone_from(&r.bytes);
        } else if !t.name.contains(".hrq_s") {
            fill(t, &mut rng);
        }
    }
    write_pack(&base_dir, Some(&QuantizationConfig::default_v1()), &base);

    let o = Command::new("python3")
        .arg("-I")
        .arg(script())
        .args(["--release", rel_dir.to_str().unwrap()])
        .args(["--base", base_dir.to_str().unwrap()])
        .args(["--out", out_dir.to_str().unwrap()])
        .args(["--expect-tiers", "nvfp4:20,mxfp8:4", "--attn-bf16", "0-1"])
        .args(["--shard-gib", "0.0005"])
        .output()
        .expect("run python3 native_pack.py");
    assert!(
        o.status.success(),
        "native_pack failed:\n{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );

    let hp = HrnaxPack::open(&out_dir).expect("Rust admits the Python-written v3 pack");
    let s = hp.summary();
    assert!(s.shards > 1, "multi-shard pack");
    assert_eq!((s.nvfp4_expert_banks, s.mxfp8_expert_banks), (20, 4));
    assert_eq!(s.expert_banks, 0);
    assert_eq!(s.dense_bf16_groups, 12);
    assert_eq!(s.dense_groups, 1 + 6 * 22);
    assert_eq!(s.mxfp8_wide_rows, 1);
    let mx = hp.native_bank("model.llm.layers.21.mlp.experts").unwrap();
    assert_eq!(mx.format, NativeFormat::Mxfp8);
    assert_eq!(mx.w2_wide_rows.iter().collect::<Vec<_>>(), vec![5]);

    // Exactly the Rust v3 manifest (names, dtypes, shapes).
    let mut layout = V3Layout::n0(24, 20);
    layout.attn_tiers[0] = AttnTier::Bf16;
    layout.attn_tiers[1] = AttnTier::Bf16;
    let cfg = hp.config().unwrap();
    assert_eq!(cfg.raw.v3_layout().unwrap(), layout);
    assert_eq!(
        cfg.raw.source.as_ref().unwrap().repo,
        "thinkingmachines/Inkling-2-Mini"
    );
    let mut observed = BTreeMap::new();
    for id in hp.pack().ids() {
        let e = hp.entry(id);
        observed.insert(e.name.clone(), (e.dtype_raw.clone(), e.shape.clone()));
    }
    let (missing, unexpected, mismatched) =
        verify_manifest_names(&expected_manifest_v3(&arch, &opts, &layout), &observed);
    assert!(missing.is_empty(), "{missing:?}");
    assert!(unexpected.is_empty(), "{unexpected:?}");
    assert!(mismatched.is_empty(), "{mismatched:?}");

    // Release bytes unchanged; v1 hrq tensors from the base.
    for t in &release {
        if observed.contains_key(&t.name) {
            assert_eq!(file_bytes(&hp, &t.name), t.bytes, "{}", t.name);
        }
    }
    let base_by: BTreeMap<&str, &RawTensor> = base.iter().map(|t| (t.name.as_str(), t)).collect();
    for n in [
        "model.llm.unembed.hrq_w",
        "model.llm.layers.5.attn.wq_du.hrq_w",
        "model.llm.layers.23.attn.wo_ud.hrq_su",
    ] {
        assert_eq!(file_bytes(&hp, n), base_by[n].bytes, "{n}");
    }
    let (g13, _) = hp
        .native_bank("model.llm.layers.0.mlp.experts")
        .unwrap()
        .global_scales(hp.pack())
        .unwrap();
    let amax = &by_name["model.llm.layers.0.mlp.experts.w13_weight_amax"].bytes;
    let a0 = f32::from_le_bytes(amax[..4].try_into().unwrap());
    assert_eq!(g13[0].to_bits(), (a0 / 2688.0f32).to_bits());
    assert!(out_dir.join("SHA256SUMS.txt").is_file());
    assert!(out_dir.join("hrnax_v3_tensors.json").is_file());
}

#[test]
fn python_written_v4_pack_admits_in_rust() {
    let arch = tiny_inkling2_arch_v4();
    let opts = PackOptions::default();
    let tmp = TempDir::new().unwrap();
    let (base_dir, out_dir) = (tmp.path().join("v1_base"), tmp.path().join("v4_speed"));

    let base = manifest_tensors(&arch, &opts);
    write_pack(&base_dir, Some(&QuantizationConfig::default_v1()), &base);

    let root = repo_root();
    let o = Command::new("python3")
        .current_dir(&root)
        .env("PYTHONPATH", &root)
        .args(["-m", "tools.hrnax.cli", "convert-v4"])
        .args(["--src", base_dir.to_str().unwrap()])
        .args(["--dst", out_dir.to_str().unwrap()])
        .args(["--attn-t4-layers", "18,19,20,21,22,23"])
        .args(["--head-tier", "zipf_t8_t4"])
        .args(["--head-t8-rows", "128"])
        .args(["--max-shard-gb", "0.0005"])
        .output()
        .expect("run python3 -m tools.hrnax.cli convert-v4");
    assert!(
        o.status.success(),
        "convert-v4 failed:\n{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );

    let hp = HrnaxPack::open(&out_dir).expect("Rust admits Python-written v4 pack");
    let s = hp.summary();
    assert!(s.shards > 1, "multi-shard v4 pack");
    assert!(s.zipf_head);
    assert_eq!(s.zipf_head_t8_rows, 128);
    assert_eq!(s.t4_attn_groups, 36);
    assert_eq!(s.t4_expert_banks, 24);
    assert_eq!(s.dense_groups, 144);

    let layout = tiny_speed_v1_layout();
    let cfg = hp.config().unwrap();
    assert_eq!(cfg.raw.v4_layout().unwrap(), layout);
    let zipf = hp.zipf_head().expect("has zipf_head");
    assert_eq!(zipf.t8_rows, 128);
    assert_eq!(zipf.t4_rows, 128);
    assert_eq!(zipf.vocab_size, 256);

    let mut observed = BTreeMap::new();
    for id in hp.pack().ids() {
        let e = hp.entry(id);
        observed.insert(e.name.clone(), (e.dtype_raw.clone(), e.shape.clone()));
    }
    let (missing, unexpected, mismatched) =
        verify_manifest_names(&expected_manifest_v4(&arch, &opts, &layout), &observed);
    assert!(missing.is_empty(), "{missing:?}");
    assert!(unexpected.is_empty(), "{unexpected:?}");
    assert!(mismatched.is_empty(), "{mismatched:?}");
    assert!(out_dir.join("SHA256SUMS.txt").is_file());
}
