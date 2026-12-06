use std::borrow::Cow;
use std::path::Path;

use safetensors_mmap::testkit::{write_index, write_shard};
use safetensors_mmap::{FormatError, Pack};

const B4: [u8; 4] = [1, 2, 3, 4];

fn two_shards(dir: &Path) {
    write_shard(
        &dir.join("model-00001-of-00002.safetensors"),
        &[("a.weight", "U8", &[4], &B4), ("b.weight", "U8", &[4], &B4)],
        &[],
    );
    write_shard(
        &dir.join("model-00002-of-00002.safetensors"),
        &[("c.weight", "U8", &[4], &B4)],
        &[],
    );
}

const S1: &str = "model-00001-of-00002.safetensors";
const S2: &str = "model-00002-of-00002.safetensors";

fn err_of(dir: &Path) -> FormatError {
    Pack::open(dir).expect_err("pack must not open")
}

#[test]
fn pack_two_shards_and_index() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[("a.weight", S1), ("b.weight", S1), ("c.weight", S2)],
    );
    std::fs::write(d.path().join("config.json"), "not json at all").unwrap(); // never read
    let p = Pack::open(d.path()).unwrap();
    assert_eq!(p.shards().len(), 2);
    assert_eq!(p.len(), 3);
    assert_eq!(p.index_files().len(), 1);
    assert_eq!(p.index_files()[0].file_name, "model.safetensors.index.json");
    assert_eq!(p.index_files()[0].names, 3);
    let names: Vec<&str> = p.ids().map(|id| p.entry(id).name.as_str()).collect();
    assert_eq!(names, vec!["a.weight", "b.weight", "c.weight"]);
    let c = p.find("c.weight").unwrap();
    assert_eq!(c.shard, 1);
    assert_eq!(p.shard_of(c).file_name(), S2);
    assert_eq!(p.bytes(c), &B4);
    assert_eq!(p.file_offset(c), p.shard_of(c).data_start());
    assert_eq!(
        p.file_offset(p.find("b.weight").unwrap()),
        p.shards()[0].data_start() + 4
    );
    assert!(p.find("nope").is_none());
}

#[test]
fn pack_two_index_files() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[("a.weight", S1), ("b.weight", S1)],
    );
    write_index(
        &d.path().join("extra.safetensors.index.json"),
        &[("c.weight", S2)],
    );
    let p = Pack::open(d.path()).unwrap();
    let idx: Vec<(&str, usize)> = p
        .index_files()
        .iter()
        .map(|i| (i.file_name.as_str(), i.names))
        .collect();
    assert_eq!(
        idx,
        vec![
            ("extra.safetensors.index.json", 1),
            ("model.safetensors.index.json", 2)
        ]
    );
    assert_eq!(p.len(), 3);
}

#[test]
fn pack_without_index() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    let p = Pack::open(d.path()).unwrap();
    assert_eq!(p.len(), 3);
    assert!(p.index_files().is_empty());
}

#[test]
fn pack_follows_links_to_shards() {
    let d = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    write_shard(
        &store.path().join("real.safetensors"),
        &[("a", "U8", &[4], &B4)],
        &[],
    );
    std::os::unix::fs::symlink(
        store.path().join("real.safetensors"),
        d.path().join("x.safetensors"),
    )
    .unwrap();
    std::fs::create_dir(d.path().join("dir.safetensors")).unwrap();
    let p = Pack::open(d.path()).unwrap();
    assert_eq!(p.shards().len(), 1);
    assert_eq!(p.shards()[0].file_name(), "x.safetensors");
}

#[test]
fn err_no_shards() {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("config.json"), "{}").unwrap();
    assert!(matches!(err_of(d.path()), FormatError::NoShards { .. }));
}

#[test]
fn err_duplicate_across_shards() {
    let d = tempfile::tempdir().unwrap();
    write_shard(&d.path().join(S1), &[("a", "U8", &[4], &B4)], &[]);
    write_shard(&d.path().join(S2), &[("a", "U8", &[4], &B4)], &[]);
    let e = err_of(d.path());
    let msg = e.to_string();
    match e {
        FormatError::DuplicateTensorName {
            tensor,
            other: Some(o),
            file,
        } => {
            assert_eq!(tensor, "a");
            assert!(file.ends_with(S2) && o.ends_with(S1), "{msg}");
        }
        e => panic!("{e:?}"),
    }
}

#[test]
fn err_index_names_missing_tensor() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[
            ("a.weight", S1),
            ("b.weight", S1),
            ("c.weight", S2),
            ("ghost", S2),
        ],
    );
    match err_of(d.path()) {
        FormatError::IndexMismatch {
            tensor: Some(t),
            file,
            ..
        } => {
            assert_eq!(t, "ghost");
            assert!(file.ends_with("model.safetensors.index.json"));
        }
        e => panic!("{e:?}"),
    }
}

#[test]
fn err_tensor_not_indexed() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[("a.weight", S1), ("c.weight", S2)],
    );
    match err_of(d.path()) {
        FormatError::IndexMismatch {
            tensor: Some(t), ..
        } => assert_eq!(t, "b.weight"),
        e => panic!("{e:?}"),
    }
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[("a.weight", S1), ("b.weight", S1), ("c.weight", S2)],
    );
    write_index(
        &d.path().join("other.safetensors.index.json"),
        &[("c.weight", S2)],
    );
    match err_of(d.path()) {
        FormatError::IndexMismatch {
            tensor: Some(t), ..
        } => assert_eq!(t, "c.weight"),
        e => panic!("{e:?}"),
    }
}

#[test]
fn err_index_wrong_shard() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[("a.weight", S1), ("b.weight", S2), ("c.weight", S2)],
    );
    match err_of(d.path()) {
        FormatError::IndexMismatch {
            tensor: Some(t),
            message,
            ..
        } => {
            assert_eq!(t, "b.weight");
            assert!(message.contains(S1), "{message}");
        }
        e => panic!("{e:?}"),
    }
}

#[test]
fn err_index_json() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    std::fs::write(
        d.path().join("model.safetensors.index.json"),
        "{\"metadata\":{}}",
    )
    .unwrap();
    assert!(matches!(err_of(d.path()), FormatError::IndexJson { .. }));
}

#[test]
fn u16s_borrows_when_aligned_and_copies_when_not() {
    let d = tempfile::tempdir().unwrap();
    let words = [0x1234u16, 0xABCD, 0x0001];
    let wb = safetensors_mmap::testkit::u16_bytes(&words);
    write_shard(
        &d.path().join("a.safetensors"),
        &[("pad", "U8", &[1], &[7]), ("odd", "U16", &[3], &wb)],
        &[],
    );
    write_shard(
        &d.path().join("b.safetensors"),
        &[("even", "U16", &[3], &wb)],
        &[],
    );
    let p = Pack::open(d.path()).unwrap();
    let odd = p.u16s(p.find("odd").unwrap());
    let even = p.u16s(p.find("even").unwrap());
    assert!(matches!(odd, Cow::Owned(_)), "odd offset must copy");
    assert!(matches!(even, Cow::Borrowed(_)), "even offset must borrow");
    assert_eq!(&*odd, &words);
    assert_eq!(&*even, &words);
}

/// `mtp.safetensors` mapped by no index is not a shard; it is listed as skipped.
#[test]
fn pack_skips_unindexed_mtp() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    write_shard(
        &d.path().join("mtp.safetensors"),
        &[
            ("mtp.layers.0.w", "U8", &[4], &B4),
            ("c.weight", "U8", &[4], &B4),
        ],
        &[],
    );
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[("a.weight", S1), ("b.weight", S1), ("c.weight", S2)],
    );
    let p = Pack::open(d.path()).unwrap();
    assert_eq!(p.shards().len(), 2);
    assert_eq!(p.len(), 3);
    assert!(p.find("mtp.layers.0.w").is_none());
    let sk = p.skipped();
    assert_eq!(sk.len(), 1);
    assert_eq!(
        (sk[0].file_name.as_str(), sk[0].reason, sk[0].tensors),
        ("mtp.safetensors", "built-in draft head", 2)
    );
    assert_eq!(
        sk[0].file_len,
        std::fs::metadata(d.path().join("mtp.safetensors"))
            .unwrap()
            .len()
    );

    std::fs::remove_file(d.path().join("model.safetensors.index.json")).unwrap();
    let p = Pack::open(d.path()).unwrap();
    assert_eq!((p.len(), p.skipped().len()), (3, 1));

    let e = tempfile::tempdir().unwrap();
    write_shard(
        &e.path().join("mtp.safetensors"),
        &[("x", "U8", &[4], &B4)],
        &[],
    );
    assert!(matches!(err_of(e.path()), FormatError::NoShards { .. }));
}

/// An index that maps a tensor to `mtp.safetensors` makes it an ordinary shard.
#[test]
fn pack_indexed_mtp_is_a_shard() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    write_shard(
        &d.path().join("mtp.safetensors"),
        &[("m.weight", "U8", &[4], &B4)],
        &[],
    );
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[
            ("a.weight", S1),
            ("b.weight", S1),
            ("c.weight", S2),
            ("m.weight", "mtp.safetensors"),
        ],
    );
    let p = Pack::open(d.path()).unwrap();
    assert_eq!((p.shards().len(), p.len()), (3, 4));
    assert!(p.skipped().is_empty());
    assert!(p.find("m.weight").is_some());
}

#[test]
fn pack_skips_unindexed_rexl3_sidecars() {
    let d = tempfile::tempdir().unwrap();
    two_shards(d.path());
    write_shard(
        &d.path()
            .join("mtp_hyper_connection_mixer_patch.safetensors"),
        &[("mtp.patch", "U8", &[4], &B4)],
        &[],
    );
    write_shard(
        &d.path().join("ngram_embedding.safetensors"),
        &[("ngram.shard_0", "U8", &[4], &B4)],
        &[],
    );
    write_index(
        &d.path().join("model.safetensors.index.json"),
        &[("a.weight", S1), ("b.weight", S1), ("c.weight", S2)],
    );
    let p = Pack::open(d.path()).unwrap();
    assert_eq!(p.shards().len(), 2);
    assert_eq!(p.skipped().len(), 2);
    assert!(p.find("ngram.shard_0").is_none());
}
