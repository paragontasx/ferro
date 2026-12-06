//! A pack: every shard of a directory plus its index files.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};

use serde::Deserializer;
use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, Visitor};

use crate::error::FormatError;
use crate::shard::{Shard, TensorEntry};

/// One tensor of a pack: shard index (file-name order) and tensor index (offset order inside the shard).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TensorId {
    pub shard: u32,
    pub tensor: u32,
}

/// An index file (`*.safetensors.index.json`) and how many names it maps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexFile {
    pub file_name: String,
    pub names: usize,
}

/// Files a pack may carry beside its model that the engine never reads, with the reason printed for each.
/// Only the header of such a file is read, to name it in the report.
pub const SKIPPED_FILES: &[(&str, &str)] = &[
    ("mtp.safetensors", "built-in draft head"),
    (
        "mtp_hyper_connection_mixer_patch.safetensors",
        "built-in MTP mixer patch",
    ),
    (
        "ngram_embedding.safetensors",
        "host-resident PLE n-gram sidecar",
    ),
];

/// A shard file that is not part of the pack: named in [`SKIPPED_FILES`] and mapped by no index file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkippedFile {
    pub file_name: String,
    pub reason: &'static str,
    /// Tensors in its header.
    pub tensors: usize,
    pub file_len: u64,
}

/// A native pack directory, opened. See the crate docs for the rules.
pub struct Pack {
    dir: PathBuf,
    shards: Vec<Shard>,
    index_files: Vec<IndexFile>,
    skipped: Vec<SkippedFile>,
    by_name: HashMap<String, TensorId>,
    len: usize,
}

impl fmt::Debug for Pack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pack")
            .field("dir", &self.dir)
            .field("shards", &self.shards.len())
            .field("index_files", &self.index_files)
            .field("skipped", &self.skipped)
            .field("tensors", &self.len)
            .finish()
    }
}

/// `weight_map` entries in file order, with the first duplicate name if any.
struct WeightMap {
    entries: Vec<(String, String)>,
    duplicate: Option<String>,
}

struct IndexSeed;

impl<'de> DeserializeSeed<'de> for IndexSeed {
    type Value = Option<WeightMap>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(IndexVisitor)
    }
}

struct IndexVisitor;

impl<'de> Visitor<'de> for IndexVisitor {
    type Value = Option<WeightMap>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an index object with a weight_map")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = None;
        while let Some(key) = map.next_key::<String>()? {
            if key == "weight_map" {
                if out.is_some() {
                    return Err(de::Error::custom("two weight_map keys"));
                }
                out = Some(map.next_value_seed(WeightMapSeed)?);
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(out)
    }
}

struct WeightMapSeed;

impl<'de> DeserializeSeed<'de> for WeightMapSeed {
    type Value = WeightMap;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(WeightMapVisitor)
    }
}

struct WeightMapVisitor;

impl<'de> Visitor<'de> for WeightMapVisitor {
    type Value = WeightMap;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a map of tensor name to shard file name")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut seen = HashSet::new();
        let mut entries = Vec::new();
        let mut duplicate = None;
        while let Some((k, v)) = map.next_entry::<String, String>()? {
            if !seen.insert(k.clone()) && duplicate.is_none() {
                duplicate = Some(k.clone());
            }
            entries.push((k, v));
        }
        Ok(WeightMap { entries, duplicate })
    }
}

fn read_index(path: &Path) -> Result<WeightMap, FormatError> {
    let bytes = std::fs::read(path).map_err(|e| FormatError::io(path, e))?;
    let json_err = |message: String| FormatError::IndexJson {
        file: path.into(),
        message,
    };
    let mut de = serde_json::Deserializer::from_slice(&bytes);
    let wm = IndexSeed
        .deserialize(&mut de)
        .map_err(|e| json_err(e.to_string()))?;
    de.end().map_err(|e| json_err(e.to_string()))?;
    let wm = wm.ok_or_else(|| json_err("no weight_map".into()))?;
    if let Some(d) = &wm.duplicate {
        return Err(FormatError::IndexMismatch {
            file: path.into(),
            tensor: Some(d.clone()),
            message: "name appears twice in weight_map".into(),
        });
    }
    Ok(wm)
}

impl Pack {
    /// Open every `*.safetensors` directly in `dir` (files or links to files), sorted by file name, and check
    /// them against every `*.safetensors.index.json` there. With no index file the shards alone define the pack.
    /// A file named in [`SKIPPED_FILES`] that no index file maps a tensor to is not a shard: its header is read
    /// and it is listed in [`Pack::skipped`].
    pub fn open(dir: &Path) -> Result<Pack, FormatError> {
        let mut shard_names = Vec::new();
        let mut index_names = Vec::new();
        for ent in std::fs::read_dir(dir).map_err(|e| FormatError::io(dir, e))? {
            let ent = ent.map_err(|e| FormatError::io(dir, e))?;
            let name = ent.file_name().to_string_lossy().into_owned();
            let is_shard = name.ends_with(".safetensors");
            let is_index = name.ends_with(".safetensors.index.json");
            if !is_shard && !is_index {
                continue;
            }
            // Follows links: a link to a file counts, a directory does not.
            let meta = std::fs::metadata(ent.path()).map_err(|e| FormatError::io(ent.path(), e))?;
            if !meta.is_file() {
                continue;
            }
            if is_shard {
                shard_names.push(name);
            } else {
                index_names.push(name);
            }
        }
        shard_names.sort();
        index_names.sort();
        if shard_names.is_empty() {
            return Err(FormatError::NoShards { dir: dir.into() });
        }

        let mut maps = Vec::with_capacity(index_names.len());
        for name in &index_names {
            maps.push(read_index(&dir.join(name))?);
        }
        let mut skipped = Vec::new();
        shard_names.retain(|name| {
            let Some((_, reason)) = SKIPPED_FILES.iter().find(|(f, _)| f == name) else {
                return true;
            };
            let indexed = maps
                .iter()
                .any(|wm: &WeightMap| wm.entries.iter().any(|(_, f)| f == name));
            if !indexed {
                skipped.push((name.clone(), *reason));
            }
            indexed
        });
        let skipped = skipped
            .into_iter()
            .map(|(name, reason)| {
                let s = Shard::open(&dir.join(&name))?;
                Ok(SkippedFile {
                    file_name: name,
                    reason,
                    tensors: s.tensors().len(),
                    file_len: s.file_len(),
                })
            })
            .collect::<Result<Vec<_>, FormatError>>()?;
        if shard_names.is_empty() {
            return Err(FormatError::NoShards { dir: dir.into() });
        }

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut by_name: HashMap<String, TensorId> = HashMap::new();
        let mut len = 0usize;
        for (si, name) in shard_names.iter().enumerate() {
            let shard = Shard::open(&dir.join(name))?;
            for (ti, t) in shard.tensors().iter().enumerate() {
                let id = TensorId {
                    shard: si as u32,
                    tensor: ti as u32,
                };
                if let Some(prev) = by_name.insert(t.name.clone(), id) {
                    return Err(FormatError::DuplicateTensorName {
                        file: shard.path().into(),
                        tensor: t.name.clone(),
                        other: Some(shards_path(&shards, prev)),
                    });
                }
            }
            len += shard.tensors().len();
            shards.push(shard);
        }

        let mut index_files = Vec::with_capacity(index_names.len());
        if !index_names.is_empty() {
            // name -> index file that named it
            let mut named_by: HashMap<&str, usize> = HashMap::with_capacity(len);
            for (ii, (iname, wm)) in index_names.iter().zip(&maps).enumerate() {
                let ipath = dir.join(iname);
                for (tensor, shard_file) in &wm.entries {
                    let mismatch = |message: String| FormatError::IndexMismatch {
                        file: ipath.clone(),
                        tensor: Some(tensor.clone()),
                        message,
                    };
                    if let Some(prev) = named_by.insert(tensor.as_str(), ii) {
                        return Err(mismatch(format!("also named by {}", index_names[prev])));
                    }
                    let Some(id) = by_name.get(tensor.as_str()) else {
                        return Err(mismatch(format!(
                            "indexed in {shard_file}, but no shard holds it"
                        )));
                    };
                    let holder = shards[id.shard as usize].file_name();
                    if holder != shard_file {
                        return Err(mismatch(format!(
                            "indexed in {shard_file}, but held by {holder}"
                        )));
                    }
                }
                index_files.push(IndexFile {
                    file_name: iname.clone(),
                    names: wm.entries.len(),
                });
            }
            for shard in &shards {
                for t in shard.tensors() {
                    if !named_by.contains_key(t.name.as_str()) {
                        return Err(FormatError::IndexMismatch {
                            file: shard.path().into(),
                            tensor: Some(t.name.clone()),
                            message: format!(
                                "held by {} but named by no index file",
                                shard.file_name()
                            ),
                        });
                    }
                }
            }
        }

        Ok(Pack {
            dir: dir.into(),
            shards,
            index_files,
            skipped,
            by_name,
            len,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    pub fn index_files(&self) -> &[IndexFile] {
        &self.index_files
    }

    /// Files of the directory that are not part of the pack (see [`SKIPPED_FILES`]).
    pub fn skipped(&self) -> &[SkippedFile] {
        &self.skipped
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Every tensor: shard order, then offset order.
    pub fn ids(&self) -> impl Iterator<Item = TensorId> + '_ {
        self.shards.iter().enumerate().flat_map(|(si, s)| {
            (0..s.tensors().len()).map(move |ti| TensorId {
                shard: si as u32,
                tensor: ti as u32,
            })
        })
    }

    pub fn find(&self, name: &str) -> Option<TensorId> {
        self.by_name.get(name).copied()
    }

    pub fn entry(&self, id: TensorId) -> &TensorEntry {
        &self.shards[id.shard as usize].tensors()[id.tensor as usize]
    }

    pub fn shard_of(&self, id: TensorId) -> &Shard {
        &self.shards[id.shard as usize]
    }

    /// The tensor's body from the mapping.
    pub fn bytes(&self, id: TensorId) -> &[u8] {
        self.shard_of(id).bytes(self.entry(id))
    }

    /// The body as little-endian u16s: borrowed when the bytes are 2-aligned in memory, copied otherwise.
    ///
    /// # Panics
    /// When the body has an odd number of bytes (not a 2-byte dtype).
    pub fn u16s(&self, id: TensorId) -> Cow<'_, [u16]> {
        let b = self.bytes(id);
        assert!(
            b.len().is_multiple_of(2),
            "u16s: tensor `{}` has {} bytes",
            self.entry(id).name,
            b.len()
        );
        match bytemuck::try_cast_slice::<u8, u16>(b) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(
                b.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect(),
            ),
        }
    }

    /// Absolute offset of the tensor's body in its shard file.
    pub fn file_offset(&self, id: TensorId) -> u64 {
        self.shard_of(id).data_start() + self.entry(id).begin
    }

    /// Advise the OS kernel to detach mapped pages across every shard in this pack.
    pub fn release_pages(&self) {
        for shard in &self.shards {
            shard.release_pages();
        }
    }
}

fn shards_path(shards: &[Shard], id: TensorId) -> PathBuf {
    shards[id.shard as usize].path().into()
}
