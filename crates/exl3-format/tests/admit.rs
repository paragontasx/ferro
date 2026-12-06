//! Unit tests for clean-room `exl3-format`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use exl3_format::{
    AdmitPolicy, RefusalCode, Side, admit_exl3, inspect_exlr8_dir, is_exlr8_dir,
    unpack_sign_bitfield,
};
use exl3_ref::{Codebook, MCG_MULT, MUL1_MULT};
use safetensors_mmap::Pack;
use tempfile::TempDir;

fn write_st(path: &Path, meta: &[(&str, &str)], tensors: &[(&str, &str, &[u64], &[u8])]) {
    let mut parts = Vec::new();
    if !meta.is_empty() {
        let m: Vec<String> = meta
            .iter()
            .map(|(k, v)| {
                format!(
                    "{}:{}",
                    serde_json::to_string(k).unwrap(),
                    serde_json::to_string(v).unwrap()
                )
            })
            .collect();
        parts.push(format!("\"__metadata__\":{{{}}}", m.join(",")));
    }
    let mut off = 0u64;
    for (name, dtype, shape, bytes) in tensors {
        let end = off + bytes.len() as u64;
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        parts.push(format!(
            "{}:{{\"dtype\":{},\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            serde_json::to_string(name).unwrap(),
            serde_json::to_string(dtype).unwrap(),
            shape_s.join(","),
            off,
            end
        ));
        off = end;
    }
    let mut hdr = format!("{{{}}}", parts.join(",")).into_bytes();
    while !hdr.len().is_multiple_of(8) {
        hdr.push(b' ');
    }
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hdr).unwrap();
    for (_, _, _, bytes) in tensors {
        f.write_all(bytes).unwrap();
    }
}

#[test]
fn admit_mul1_mcg_and_negative_cases() {
    let dir = TempDir::new().unwrap();
    let in_f = 128u64;
    let out_f = 128u64;
    let mut t_bytes = BTreeMap::<String, Vec<u8>>::new();

    for (base, k_bpw, mult) in [
        ("layer.0.q_proj", 8u64, MUL1_MULT),
        ("layer.0.gate_proj", 4u64, MUL1_MULT),
        ("layer.0.down_proj", 5u64, MCG_MULT),
    ] {
        let n = k_bpw * 16;
        let trellis = vec![0u8; ((in_f / 16) * (out_f / 16) * n * 2) as usize];
        let suh = vec![0u8; (in_f * 2) as usize];
        let svh = vec![0u8; (out_f * 2) as usize];
        t_bytes.insert(format!("{base}.trellis"), trellis);
        t_bytes.insert(format!("{base}.suh"), suh);
        t_bytes.insert(format!("{base}.svh"), svh);
        let leaf = if mult == MUL1_MULT { "mul1" } else { "mcg" };
        t_bytes.insert(format!("{base}.{leaf}"), mult.to_le_bytes().to_vec());
    }

    let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = t_bytes
        .iter()
        .map(|(name, b)| {
            if name.ends_with(".trellis") {
                let k_bpw = if name.contains("q_proj") {
                    8
                } else if name.contains("gate_proj") {
                    4
                } else {
                    5
                };
                (name.as_str(), "I16", vec![8, 8, k_bpw * 16], b.as_slice())
            } else if name.ends_with(".suh") || name.ends_with(".svh") {
                (name.as_str(), "F16", vec![128], b.as_slice())
            } else {
                (name.as_str(), "I32", vec![], b.as_slice())
            }
        })
        .collect();
    let refs: Vec<(&str, &str, &[u64], &[u8])> = tensors
        .iter()
        .map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d))
        .collect();
    write_st(&dir.path().join("model.safetensors"), &[], &refs);

    let pack = Pack::open(dir.path()).unwrap();
    let adm = admit_exl3(&pack, &AdmitPolicy::v1());
    assert!(adm.ok());
    assert_eq!(adm.groups.len(), 3);
    assert_eq!(adm.summary.groups_by_codebook.get("mul1"), Some(&2));
    assert_eq!(adm.summary.groups_by_codebook.get("mcg"), Some(&1));

    // Bad marker value should refuse in Value mode but pass PresenceOnly.
    let bad_dir = TempDir::new().unwrap();
    let trellis = vec![0u8; 8 * 8 * 64 * 2];
    let suh = vec![0u8; 128 * 2];
    let svh = vec![0u8; 128 * 2];
    let bad_mult = 0x1234_5678u32.to_le_bytes().to_vec();
    write_st(
        &bad_dir.path().join("model.safetensors"),
        &[],
        &[
            ("bad.trellis", "I16", &[8, 8, 64], &trellis),
            ("bad.suh", "F16", &[128], &suh),
            ("bad.svh", "F16", &[128], &svh),
            ("bad.mul1", "I32", &[], &bad_mult),
        ],
    );
    let bad_pack = Pack::open(bad_dir.path()).unwrap();
    let bad_val = admit_exl3(&bad_pack, &AdmitPolicy::v1());
    assert!(!bad_val.ok());
    assert!(bad_val.verdicts.iter().any(|v| {
        matches!(
            v.verdict,
            exl3_format::Verdict::Refused(RefusalCode::MarkerValue)
        )
    }));
    let bad_hdr = admit_exl3(&bad_pack, &AdmitPolicy::v1_headers_only());
    assert!(bad_hdr.ok());
    assert!(matches!(bad_hdr.groups[0].input, Side::Scale(_)));
    assert_eq!(bad_hdr.groups[0].codebook, Codebook::Mul1);
}

#[test]
fn sign_bitfield_and_exlr8_detector() {
    let words: [u16; 2] = [0b1010_0000_0000_0001, 0x0000];
    let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let signs = unpack_sign_bitfield(&raw, 32);
    assert_eq!(signs[0].to_f32(), -1.0);
    assert_eq!(signs[1].to_f32(), 1.0);
    assert_eq!(signs[13].to_f32(), -1.0);
    assert_eq!(signs[15].to_f32(), -1.0);
    assert_eq!(signs[16].to_f32(), 1.0);

    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("experts")).unwrap();
    let dummy = vec![0u8; 16];
    write_st(
        &dir.path().join("experts/exlr8-layer-000.index.safetensors"),
        &[("format", "exlr8-v4")],
        &[("signs.in", "I8", &[16], &dummy)],
    );
    assert!(is_exlr8_dir(dir.path()));
    let info = inspect_exlr8_dir(dir.path()).unwrap();
    assert_eq!(info.format, "exlr8-v4");
    assert_eq!(info.num_layers, 1);
}
