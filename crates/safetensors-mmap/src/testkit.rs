//! A tiny safetensors writer for tests (cargo feature `testkit`). It writes the header text by hand, so it can also
//! write the broken files the hard-error tests need: duplicate names, wrong offsets, bad JSON, bad lengths.

use std::io::Write;
use std::path::Path;

/// One tensor to write: name, dtype string, shape, body bytes.
pub type TensorSpec<'a> = (&'a str, &'a str, &'a [u64], &'a [u8]);

/// Ways to break a shard on purpose. `Default` writes a valid file.
#[derive(Clone, Debug, Default)]
pub struct Broken {
    /// Data offsets to write instead of the real ones, one pair per tensor.
    pub offsets: Option<Vec<(u64, u64)>>,
    /// Header bytes to write instead of the generated JSON (no padding is added).
    pub raw_header: Option<Vec<u8>>,
    /// Value to write in the 8-byte length prefix instead of the real header length.
    pub header_len: Option<u64>,
    /// Extra bytes appended after the data.
    pub trailing: Vec<u8>,
    /// Truncate the file to this many bytes after writing.
    pub truncate: Option<u64>,
}

fn json_str(s: &str) -> String {
    serde_json::to_string(s).expect("string")
}

/// The header JSON for `tensors` with sequential (or overridden) offsets, padded with spaces to a multiple of 8.
pub fn header_json(
    tensors: &[TensorSpec<'_>],
    metadata: &[(&str, &str)],
    offsets: Option<&[(u64, u64)]>,
) -> Vec<u8> {
    let mut parts = Vec::new();
    if !metadata.is_empty() {
        let m: Vec<String> = metadata
            .iter()
            .map(|(k, v)| format!("{}:{}", json_str(k), json_str(v)))
            .collect();
        parts.push(format!("\"__metadata__\":{{{}}}", m.join(",")));
    }
    let mut cursor = 0u64;
    for (i, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
        let (b, e) = match offsets {
            Some(o) => o[i],
            None => (cursor, cursor + bytes.len() as u64),
        };
        cursor += bytes.len() as u64;
        let shape: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        parts.push(format!(
            "{}:{{\"dtype\":{},\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            json_str(name),
            json_str(dtype),
            shape.join(","),
            b,
            e
        ));
    }
    let mut h = format!("{{{}}}", parts.join(",")).into_bytes();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    h
}

/// Write a valid shard.
pub fn write_shard(path: &Path, tensors: &[TensorSpec<'_>], metadata: &[(&str, &str)]) {
    write_shard_broken(path, tensors, metadata, &Broken::default());
}

/// Write a shard, broken as `broken` says.
pub fn write_shard_broken(
    path: &Path,
    tensors: &[TensorSpec<'_>],
    metadata: &[(&str, &str)],
    broken: &Broken,
) {
    let header = match &broken.raw_header {
        Some(h) => h.clone(),
        None => header_json(tensors, metadata, broken.offsets.as_deref()),
    };
    let mut f = std::fs::File::create(path).expect("create shard");
    let len = broken.header_len.unwrap_or(header.len() as u64);
    f.write_all(&len.to_le_bytes()).expect("write");
    f.write_all(&header).expect("write");
    for (_, _, _, bytes) in tensors {
        f.write_all(bytes).expect("write");
    }
    f.write_all(&broken.trailing).expect("write");
    if let Some(n) = broken.truncate {
        f.set_len(n).expect("truncate");
    }
}

/// Write an index file: `{"metadata": {"total_size": 0}, "weight_map": {name: shard, ...}}`, entries in the given
/// order (duplicates are written as given).
pub fn write_index(path: &Path, entries: &[(&str, &str)]) {
    let m: Vec<String> = entries
        .iter()
        .map(|(k, v)| format!("{}:{}", json_str(k), json_str(v)))
        .collect();
    let body = format!(
        "{{\"metadata\":{{\"total_size\":0}},\"weight_map\":{{{}}}}}",
        m.join(",")
    );
    std::fs::write(path, body).expect("write index");
}

/// Little-endian bytes of u16 values.
pub fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Little-endian bytes of one u32.
pub fn u32_bytes(v: u32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}
