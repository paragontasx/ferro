//! One safetensors file, opened by mmap. Only the header is parsed; tensor bodies are read on demand.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::de::{self, DeserializeSeed, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::dtype::Dtype;
use crate::error::FormatError;

/// Largest header accepted, as in the safetensors reference reader.
pub const MAX_HEADER_LEN: u64 = 100_000_000;

/// One tensor of a shard header. Offsets are relative to the start of the data section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub dtype_raw: String,
    /// `None` when `dtype_raw` is not a known dtype; the byte length is then unchecked.
    pub dtype: Option<Dtype>,
    pub shape: Vec<u64>,
    pub begin: u64,
    pub end: u64,
}

impl TensorEntry {
    /// Bytes of the tensor body.
    pub fn len(&self) -> u64 {
        self.end - self.begin
    }

    /// True when the tensor has no bytes.
    pub fn is_empty(&self) -> bool {
        self.end == self.begin
    }

    /// Product of the shape (1 for a scalar), or `None` on overflow.
    pub fn elements(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }
}

/// An opened shard: header parsed, file mapped read-only.
pub struct Shard {
    path: PathBuf,
    file_name: String,
    file_len: u64,
    header_len: u64,
    metadata: BTreeMap<String, String>,
    tensors: Vec<TensorEntry>,
    mmap: Mmap,
}

impl fmt::Debug for Shard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shard")
            .field("path", &self.path)
            .field("file_len", &self.file_len)
            .field("header_len", &self.header_len)
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

#[derive(Deserialize)]
struct RawInfo {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: (u64, u64),
}

enum RawItem {
    Tensor(String, RawInfo),
    Metadata(BTreeMap<String, String>),
}

/// Walks the top-level header object in file order and refuses duplicate keys.
struct HeaderSeed;

impl<'de> DeserializeSeed<'de> for HeaderSeed {
    type Value = Result<Vec<RawItem>, String>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(HeaderVisitor)
    }
}

struct HeaderVisitor;

impl<'de> Visitor<'de> for HeaderVisitor {
    type Value = Result<Vec<RawItem>, String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a safetensors header object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut seen = HashSet::new();
        let mut items = Vec::new();
        let mut dup = None;
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) && dup.is_none() {
                dup = Some(key.clone());
            }
            if key == "__metadata__" {
                // `null` is what Python writers emit for "no metadata": read as empty.
                let m: Option<BTreeMap<String, String>> = map.next_value().map_err(|e| {
                    de::Error::custom(format!("__metadata__ must map strings to strings: {e}"))
                })?;
                items.push(RawItem::Metadata(m.unwrap_or_default()));
            } else {
                let info: RawInfo = map
                    .next_value()
                    .map_err(|e| de::Error::custom(format!("tensor `{key}`: {e}")))?;
                items.push(RawItem::Tensor(key, info));
            }
        }
        Ok(match dup {
            Some(d) => Err(d),
            None => Ok(items),
        })
    }
}

impl Shard {
    /// Open and validate a shard. Reads the 8-byte length and the header; never touches tensor bodies.
    pub fn open(path: &Path) -> Result<Shard, FormatError> {
        let file = File::open(path).map_err(|e| FormatError::io(path, e))?;
        let file_len = file.metadata().map_err(|e| FormatError::io(path, e))?.len();
        if file_len < 8 {
            return Err(FormatError::ShardTruncated {
                file: path.into(),
                len: file_len,
            });
        }
        // SAFETY: packs are read-only inputs; nothing in this process writes to the file while it is mapped, and
        // the engine's contract is that the pack directory is not modified while it is open. The mapping is never
        // handed out mutably.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| FormatError::io(path, e))?;
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Sequential);
        let header_len = u64::from_le_bytes(mmap[..8].try_into().expect("8 bytes"));
        if header_len > MAX_HEADER_LEN || header_len > file_len - 8 {
            return Err(FormatError::HeaderLength {
                file: path.into(),
                header_len,
                file_len,
            });
        }
        let header = &mmap[8..8 + header_len as usize];
        let json_err = |message: String| FormatError::HeaderJson {
            file: path.into(),
            message,
        };
        let mut de = serde_json::Deserializer::from_slice(header);
        let items = HeaderSeed
            .deserialize(&mut de)
            .map_err(|e| json_err(e.to_string()))?;
        de.end().map_err(|e| json_err(e.to_string()))?;
        let items = items.map_err(|tensor| FormatError::DuplicateTensorName {
            file: path.into(),
            tensor,
            other: None,
        })?;

        let data_len = file_len - 8 - header_len;
        let mut metadata = BTreeMap::new();
        let mut tensors = Vec::with_capacity(items.len());
        for item in items {
            let (name, info) = match item {
                RawItem::Metadata(m) => {
                    metadata = m;
                    continue;
                }
                RawItem::Tensor(n, i) => (n, i),
            };
            let (begin, end) = info.data_offsets;
            if begin > end {
                return Err(FormatError::TensorOutOfBounds {
                    file: path.into(),
                    tensor: name,
                    begin,
                    end,
                });
            }
            let dtype = Dtype::parse(&info.dtype);
            let entry = TensorEntry {
                name,
                dtype_raw: info.dtype,
                dtype,
                shape: info.shape,
                begin,
                end,
            };
            if let Some(d) = dtype {
                let expected = entry
                    .elements()
                    .and_then(|n| n.checked_mul(d.size() as u64));
                if expected != Some(entry.len()) {
                    return Err(FormatError::TensorByteLength {
                        file: path.into(),
                        bytes: entry.len(),
                        tensor: entry.name,
                        expected,
                    });
                }
            }
            tensors.push(entry);
        }

        // The data section must end exactly at the end of the file: a shorter file is a cut-short download, a
        // longer one has bytes no header names.
        let data_end = tensors.iter().map(|t| t.end).max().unwrap_or(0);
        let expected = 8u64
            .checked_add(header_len)
            .and_then(|v| v.checked_add(data_end));
        if expected != Some(file_len) {
            return Err(FormatError::ShardSizeMismatch {
                file: path.into(),
                file_len,
                expected: expected.unwrap_or(u64::MAX),
            });
        }
        // Every end is now <= data_len (the largest end equals it), so `TensorOutOfBounds` only means reversed
        // offsets, caught above.
        debug_assert!(tensors.iter().all(|t| t.end <= data_len));

        // Offset order; a stable sort keeps header order among zero-length tensors.
        tensors.sort_by_key(|t| (t.begin, t.end));
        let mut cursor = 0u64;
        for t in &tensors {
            let message = if t.begin > cursor {
                if cursor == 0 {
                    "first tensor does not start at offset 0".to_string()
                } else {
                    format!(
                        "gap of {} bytes before offset {}",
                        t.begin - cursor,
                        t.begin
                    )
                }
            } else if t.begin < cursor {
                format!(
                    "overlap: starts at {} but previous data ends at {}",
                    t.begin, cursor
                )
            } else {
                cursor = t.end;
                continue;
            };
            return Err(FormatError::DataLayout {
                file: path.into(),
                tensor: t.name.clone(),
                message,
            });
        }

        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(Shard {
            path: path.into(),
            file_name,
            file_len,
            header_len,
            metadata,
            tensors,
            mmap,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Length of the JSON header (without the 8-byte prefix).
    pub fn header_len(&self) -> u64 {
        self.header_len
    }

    /// Absolute file offset of the data section.
    pub fn data_start(&self) -> u64 {
        8 + self.header_len
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Tensors in offset order.
    pub fn tensors(&self) -> &[TensorEntry] {
        &self.tensors
    }

    /// The tensor's body, straight from the mapping. `t` must be one of this shard's entries.
    pub fn bytes(&self, t: &TensorEntry) -> &[u8] {
        let start = (self.data_start() + t.begin) as usize;
        let end = (self.data_start() + t.end) as usize;
        &self.mmap[start..end]
    }

    /// Advise the OS kernel that this process is done reading the mapped pages so file-backed PTEs detach from
    /// process `phys_footprint` immediately once weights have been uploaded to device buffers.
    pub fn release_pages(&self) {
        #[cfg(unix)]
        {
            // SAFETY: `self.mmap` is a read-only file mapping (`Mmap::map`); `DontNeed` (`MADV_DONTNEED`) on a
            // read-only file mapping only detaches resident pages from this task's page tables and faults them
            // back in from the file if ever read again.
            let _ = unsafe {
                self.mmap
                    .unchecked_advise(memmap2::UncheckedAdvice::DontNeed)
            };
        }
    }
}

impl Drop for Shard {
    fn drop(&mut self) {
        self.release_pages();
    }
}
