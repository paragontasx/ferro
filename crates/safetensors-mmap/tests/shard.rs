use std::path::Path;

use safetensors_mmap::testkit::{Broken, write_shard, write_shard_broken};
use safetensors_mmap::{Dtype, FormatError, Shard};

fn err_of(path: &Path) -> FormatError {
    let e = Shard::open(path).expect_err("shard must not open");
    let msg = e.to_string();
    let fname = path.file_name().unwrap().to_string_lossy();
    assert!(
        msg.contains(fname.as_ref()),
        "message `{msg}` does not name the file"
    );
    e
}

#[test]
fn dtype_table_sizes() {
    let want = [
        ("BOOL", 1),
        ("U8", 1),
        ("I8", 1),
        ("I16", 2),
        ("U16", 2),
        ("F16", 2),
        ("BF16", 2),
        ("I32", 4),
        ("U32", 4),
        ("F32", 4),
        ("F64", 8),
        ("I64", 8),
        ("U64", 8),
        ("F8_E4M3", 1),
        ("F8_E5M2", 1),
    ];
    assert_eq!(want.len(), Dtype::ALL.len());
    for (s, size) in want {
        let d = Dtype::parse(s).unwrap_or_else(|| panic!("{s} must parse"));
        assert_eq!(d.size(), size, "{s}");
        assert_eq!(d.name(), s);
    }
    assert_eq!(Dtype::parse("F128"), None);
}

#[test]
fn shard_reads_tensors_and_metadata() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("ok.safetensors");
    let w = vec![0x5Au8; 64];
    write_shard(
        &p,
        &[("w", "I8", &[8, 8], &w), ("s", "F16", &[8], &[0u8; 16])],
        &[("format", "hrnax-v1"), ("tier", "T8")],
    );
    let s = Shard::open(&p).unwrap();
    assert_eq!(s.tensors().len(), 2);
    let md: Vec<(&str, &str)> = s
        .metadata()
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    assert_eq!(md, vec![("format", "hrnax-v1"), ("tier", "T8")]);
    let t = s.tensors().iter().find(|t| t.name == "w").unwrap();
    assert_eq!(t.dtype, Some(Dtype::I8));
    assert_eq!(t.shape, vec![8, 8]);
    assert_eq!(t.len(), 64);
    assert_eq!(s.bytes(t), w.as_slice());
    assert_eq!(
        s.file_len(),
        8 + s.header_len() + s.tensors().iter().map(|t| t.len()).sum::<u64>()
    );
}

const B4: [u8; 4] = [1, 2, 3, 4];

#[test]
fn err_truncated() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("short.safetensors");
    std::fs::write(&p, [1u8, 2, 3]).unwrap();
    assert!(matches!(
        err_of(&p),
        FormatError::ShardTruncated { len: 3, .. }
    ));
}

#[test]
fn err_header_length() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("hl.safetensors");
    let b = Broken {
        header_len: Some(1 << 20),
        ..Default::default()
    };
    write_shard_broken(&p, &[("a", "U8", &[4], &B4)], &[], &b);
    assert!(matches!(
        err_of(&p),
        FormatError::HeaderLength {
            header_len: 1048576,
            ..
        }
    ));
    let p2 = d.path().join("huge.safetensors");
    let b = Broken {
        header_len: Some(200_000_000),
        ..Default::default()
    };
    write_shard_broken(&p2, &[("a", "U8", &[4], &B4)], &[], &b);
    assert!(matches!(err_of(&p2), FormatError::HeaderLength { .. }));
}

#[test]
fn err_header_json() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("json.safetensors");
    let b = Broken {
        raw_header: Some(b"{\"a\": [1, 2".to_vec()),
        ..Default::default()
    };
    write_shard_broken(&p, &[], &[], &b);
    assert!(matches!(err_of(&p), FormatError::HeaderJson { .. }));
    let p2 = d.path().join("field.safetensors");
    let b = Broken {
        raw_header: Some(b"{\"a\":{\"dtype\":\"U8\",\"shape\":[0]}}".to_vec()),
        ..Default::default()
    };
    write_shard_broken(&p2, &[], &[], &b);
    assert!(matches!(err_of(&p2), FormatError::HeaderJson { .. }));
}

#[test]
fn err_duplicate_name() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("dup.safetensors");
    write_shard(&p, &[("a", "U8", &[4], &B4), ("a", "U8", &[4], &B4)], &[]);
    match err_of(&p) {
        FormatError::DuplicateTensorName { tensor, other, .. } => {
            assert_eq!(tensor, "a");
            assert!(other.is_none());
        }
        e => panic!("{e:?}"),
    }
}

#[test]
fn err_out_of_bounds() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("oob.safetensors");
    let b = Broken {
        offsets: Some(vec![(4, 0)]),
        ..Default::default()
    };
    write_shard_broken(&p, &[("a", "U8", &[4], &B4)], &[], &b);
    match err_of(&p) {
        FormatError::TensorOutOfBounds {
            tensor,
            begin: 4,
            end: 0,
            ..
        } => assert_eq!(tensor, "a"),
        e => panic!("{e:?}"),
    }
}

#[test]
fn err_byte_length() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("len.safetensors");
    write_shard(&p, &[("a", "F16", &[3], &B4)], &[]);
    match err_of(&p) {
        FormatError::TensorByteLength {
            tensor,
            bytes: 4,
            expected: Some(6),
            ..
        } => assert_eq!(tensor, "a"),
        e => panic!("{e:?}"),
    }
    let p2 = d.path().join("ovf.safetensors");
    write_shard(&p2, &[("b", "F32", &[u64::MAX, 2], &B4)], &[]);
    assert!(matches!(
        err_of(&p2),
        FormatError::TensorByteLength { expected: None, .. }
    ));
}

#[test]
fn err_gap() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("gap.safetensors");
    let b = Broken {
        offsets: Some(vec![(0, 4), (6, 10)]),
        trailing: vec![0, 0],
        ..Default::default()
    };
    write_shard_broken(
        &p,
        &[("a", "U8", &[4], &B4), ("b", "U8", &[4], &B4)],
        &[],
        &b,
    );
    match err_of(&p) {
        FormatError::DataLayout {
            tensor, message, ..
        } => {
            assert_eq!(tensor, "b");
            assert!(message.contains("gap"), "{message}");
        }
        e => panic!("{e:?}"),
    }
    let p2 = d.path().join("start.safetensors");
    let b = Broken {
        offsets: Some(vec![(2, 6)]),
        trailing: vec![0, 0],
        ..Default::default()
    };
    write_shard_broken(&p2, &[("a", "U8", &[4], &B4)], &[], &b);
    assert!(matches!(err_of(&p2), FormatError::DataLayout { .. }));
}

#[test]
fn err_overlap() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("overlap.safetensors");
    let offsets = vec![(0, 4), (2, 6)];
    let tensors: [safetensors_mmap::testkit::TensorSpec<'_>; 2] =
        [("a", "U8", &[4], &B4), ("b", "U8", &[4], &B4)];
    let header = safetensors_mmap::testkit::header_json(&tensors, &[], Some(&offsets));
    let b = Broken {
        offsets: Some(offsets),
        truncate: Some(8 + header.len() as u64 + 6),
        ..Default::default()
    };
    write_shard_broken(
        &p,
        &[("a", "U8", &[4], &B4), ("b", "U8", &[4], &B4)],
        &[],
        &b,
    );
    match err_of(&p) {
        FormatError::DataLayout {
            tensor, message, ..
        } => {
            assert_eq!(tensor, "b");
            assert!(message.contains("overlap"), "{message}");
        }
        e => panic!("{e:?}"),
    }
}

#[test]
fn err_size_mismatch() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("cut.safetensors");
    let header = safetensors_mmap::testkit::header_json(&[("a", "U8", &[4], &B4)], &[], None);
    let b = Broken {
        truncate: Some(8 + header.len() as u64 + 2),
        ..Default::default()
    };
    write_shard_broken(&p, &[("a", "U8", &[4], &B4)], &[], &b);
    assert!(matches!(err_of(&p), FormatError::ShardSizeMismatch { .. }));
    let p2 = d.path().join("long.safetensors");
    let b = Broken {
        trailing: vec![9],
        ..Default::default()
    };
    write_shard_broken(&p2, &[("a", "U8", &[4], &B4)], &[], &b);
    assert!(matches!(err_of(&p2), FormatError::ShardSizeMismatch { .. }));
}

#[test]
fn scalar_shape_is_one_element() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("scalar.safetensors");
    write_shard(&p, &[("m", "I32", &[], &B4)], &[]);
    let s = Shard::open(&p).unwrap();
    assert_eq!(s.tensors()[0].shape, Vec::<u64>::new());
    assert_eq!(s.tensors()[0].elements(), Some(1));
    assert_eq!(s.bytes(&s.tensors()[0]), &B4);
}

#[test]
fn unknown_dtype_is_kept() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("unk.safetensors");
    write_shard(&p, &[("x", "F128", &[1], &[1, 2, 3])], &[]);
    let s = Shard::open(&p).unwrap();
    assert_eq!(s.tensors()[0].dtype, None);
    assert_eq!(s.tensors()[0].dtype_raw, "F128");
    assert_eq!(s.tensors()[0].len(), 3);
}

#[test]
fn tensors_are_in_offset_order() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("order.safetensors");
    let b = Broken {
        offsets: Some(vec![(4, 8), (0, 4)]),
        ..Default::default()
    };
    write_shard_broken(
        &p,
        &[("b", "U8", &[4], &B4), ("a", "U8", &[4], &B4)],
        &[],
        &b,
    );
    let s = Shard::open(&p).unwrap();
    let names: Vec<&str> = s.tensors().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, vec!["a", "b"]);
}

/// `"__metadata__": null` (what Python writers emit when metadata is absent) opens as empty.
#[test]
fn null_metadata_reads_as_empty() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("null_meta.safetensors");
    let header = br#"{"__metadata__":null,"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0u8; 8]);
    std::fs::write(&path, &bytes).unwrap();
    let s = Shard::open(&path).expect("null metadata opens");
    assert!(s.metadata().is_empty());
    assert_eq!(s.tensors().len(), 1);
}
