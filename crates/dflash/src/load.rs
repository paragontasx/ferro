//! Finding and admitting `<pack>/dflash2/`. The weights are mmapped through `safetensors-mmap`'s
//! shard reader; nothing is copied until a consumer asks for a tensor.

use std::io::Read;
use std::path::{Path, PathBuf};

use safetensors_mmap::Shard;
use sha2::{Digest, Sha256};

use crate::Refusal;
use crate::config::{DrafterConfig, Pin, admit_config};
use crate::manifest::{Found, Manifest, admit_tensors};
use crate::target::TargetFacts;

/// The drafter's folder inside a pack.
pub const DIR: &str = "dflash2";
pub const CONFIG: &str = "config.json";
pub const WEIGHTS: &str = "model.safetensors";
pub const HOT_VOCAB: &str = "hot_vocab.json";

/// Optional admitted hot-vocab token ID table (`<pack>/dflash2/hot_vocab.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotVocab {
    pub ids: Vec<u32>,
}

impl HotVocab {
    /// Parse and validate `hot_vocab.json` bytes: must be a JSON array of unique `u32` token IDs
    /// with `0 < len <= valid_vocab` and every ID `< valid_vocab`.
    pub fn admit(bytes: &[u8], valid_vocab: usize) -> Result<Self, Refusal> {
        let ids: Vec<u32> = serde_json::from_slice(bytes)
            .map_err(|e| Refusal::HotVocab(format!("not a JSON u32 array: {e}")))?;
        if ids.is_empty() {
            return Err(Refusal::HotVocab("must not be empty".into()));
        }
        if ids.len() > valid_vocab {
            return Err(Refusal::HotVocab(format!(
                "length {} exceeds valid_vocab {valid_vocab}",
                ids.len()
            )));
        }
        let mut seen = vec![false; valid_vocab];
        for &id in &ids {
            let idx = id as usize;
            if idx >= valid_vocab {
                return Err(Refusal::HotVocab(format!(
                    "token id {id} >= valid_vocab {valid_vocab}"
                )));
            }
            if seen[idx] {
                return Err(Refusal::HotVocab(format!("duplicate token id {id}")));
            }
            seen[idx] = true;
        }
        Ok(Self { ids })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}

/// What the pack offers (EI-D6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Discovery {
    /// `--no-drafter`: the folder is not opened.
    Off,
    /// No `dflash2/` in the pack: serve without.
    Absent,
    /// `dflash2/` exists: it must load, or the pack is refused.
    Present(PathBuf),
}

impl Discovery {
    /// The log line for `Off` and `Absent`; `None` for `Present` (its line is [`Loaded::log_line`]).
    pub fn log_line(&self) -> Option<&'static str> {
        match self {
            Discovery::Off => Some("hivengine: drafter: off (--no-drafter)"),
            Discovery::Absent => Some("hivengine: drafter: none (no dflash2/ in the pack)"),
            Discovery::Present(_) => None,
        }
    }
}

/// Look for `<pack>/dflash2/`. A `dflash2` that is not a directory counts as present (and is then refused).
pub fn discover(pack: &Path, no_drafter: bool) -> Discovery {
    if no_drafter {
        return Discovery::Off;
    }
    let dir = pack.join(DIR);
    if dir.symlink_metadata().is_ok() {
        Discovery::Present(dir)
    } else {
        Discovery::Absent
    }
}

/// An admitted drafter: config, manifest, identity, optional hot-vocab list, and the mapped weights.
pub struct Loaded {
    pub dir: PathBuf,
    pub config: DrafterConfig,
    pub manifest: Manifest,
    /// The first 8 hex digits of SHA-256 over `config.json` then the safetensors header (length prefix and JSON).
    pub id: String,
    pub hot_vocab: Option<HotVocab>,
    shard: Shard,
}

impl std::fmt::Debug for Loaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Loaded")
            .field("dir", &self.dir)
            .field("id", &self.id)
            .field("tensors", &self.manifest.tensors.len())
            .field("hot_vocab", &self.hot_vocab.as_ref().map(HotVocab::len))
            .finish()
    }
}

impl Loaded {
    /// The raw BF16 bytes of tensor `name` (admitted, so present).
    pub fn bf16(&self, name: &str) -> &[u8] {
        let t = self
            .shard
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("{name}: not in the admitted manifest"));
        self.shard.bytes(t)
    }

    /// Tensor `name` as `f32` values (exact BF16 values). For the twin and the reference; large for the real codebooks.
    pub fn f32(&self, name: &str) -> Vec<f32> {
        bf16_bytes_to_f32(self.bf16(name))
    }

    /// `hivengine: drafter: dflash2 5 layers, 0.92 GiB BF16, taps 5,23,41,48, id 1a2b3c4d`.
    pub fn log_line(&self) -> String {
        self.log_line_with(crate::forward::DrafterWeightDtype::Bf16)
    }

    /// Log line formatted for the chosen device weight dtype and optional hot-vocab head.
    pub fn log_line_with(&self, dtype: crate::forward::DrafterWeightDtype) -> String {
        let taps: Vec<String> = self.config.tap_ids.iter().map(u32::to_string).collect();
        let (dtype_label, gib_val) = match dtype {
            crate::forward::DrafterWeightDtype::Bf16 => {
                ("BF16", self.manifest.bytes as f64 / (1u64 << 30) as f64)
            }
            crate::forward::DrafterWeightDtype::Int8 => (
                "INT8",
                int8_manifest_bytes(&self.manifest) as f64 / (1u64 << 30) as f64,
            ),
        };
        let hot = match &self.hot_vocab {
            Some(hv) => format!(", hot {}", hv.len()),
            None => String::new(),
        };
        format!(
            "hivengine: drafter: dflash2 {} layers, {:.2} GiB {}{}, taps {}, id {}",
            self.config.num_layers,
            gib_val,
            dtype_label,
            hot,
            taps.join(","),
            self.id
        )
    }

    /// Exact device weight bytes uploaded for `dtype` (`Bf16` or per-row `Int8`).
    pub fn device_weight_bytes(&self, dtype: crate::forward::DrafterWeightDtype) -> u64 {
        match dtype {
            crate::forward::DrafterWeightDtype::Bf16 => self.manifest.bytes,
            crate::forward::DrafterWeightDtype::Int8 => int8_manifest_bytes(&self.manifest),
        }
    }

    /// Detach mapped safetensors pages from this process's resident page tables and consume the loader,
    /// returning the admitted [`DrafterConfig`].
    pub fn into_config_releasing_pages(self) -> DrafterConfig {
        self.into_parts_releasing_pages().0
    }

    /// Detach mapped safetensors pages and consume the loader, returning `(config, hot_vocab)`.
    pub fn into_parts_releasing_pages(self) -> (DrafterConfig, Option<HotVocab>) {
        self.shard.release_pages();
        (self.config, self.hot_vocab)
    }
}

fn int8_manifest_bytes(manifest: &Manifest) -> u64 {
    manifest
        .tensors
        .iter()
        .map(|e| {
            if crate::forward::is_quantized_tensor(&e.name) {
                (e.shape[0] * e.shape[1]).max(4) + (e.shape[0] * 2).max(4)
            } else {
                (2 * e.shape.iter().product::<u64>()).max(4)
            }
        })
        .sum()
}

/// BF16 little-endian bytes to their exact `f32` values.
pub fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
        .collect()
}

fn unreadable(file: &Path, why: impl std::fmt::Display) -> Refusal {
    Refusal::Unreadable {
        file: file.display().to_string(),
        why: why.to_string(),
    }
}

/// Admit and map the drafter in `dir` for `pin` and `target`.
pub fn load(dir: &Path, pin: &Pin, target: &TargetFacts) -> Result<Loaded, Refusal> {
    if !dir.is_dir() {
        return Err(unreadable(dir, "not a directory"));
    }
    let cfg_path = dir.join(CONFIG);
    let cfg_bytes = std::fs::read(&cfg_path).map_err(|e| unreadable(&cfg_path, e))?;
    let config = admit_config(&cfg_bytes, pin, target)?;

    let w_path = dir.join(WEIGHTS);
    let shard = Shard::open(&w_path).map_err(|e| unreadable(&w_path, e))?;
    let found: Vec<Found<'_>> = shard
        .tensors()
        .iter()
        .map(|t| Found {
            name: &t.name,
            dtype: &t.dtype_raw,
            shape: &t.shape,
        })
        .collect();
    let manifest = admit_tensors(&config, &found)?;
    if let Some(k) = shard.metadata().keys().find(|k| k.as_str() != "format") {
        return Err(Refusal::Tensor {
            name: format!("__metadata__.{k}"),
            why: "not expected (a quantised cache?)".into(),
        });
    }

    let mut header = vec![0u8; shard.data_start() as usize];
    std::fs::File::open(&w_path)
        .and_then(|mut f| f.read_exact(&mut header))
        .map_err(|e| unreadable(&w_path, e))?;
    let mut h = Sha256::new();
    h.update(&cfg_bytes);
    h.update(&header);
    let digest = h.finalize();
    let id: String = digest[..4].iter().map(|b| format!("{b:02x}")).collect();

    let hv_path = dir.join(HOT_VOCAB);
    let hot_vocab = if hv_path.symlink_metadata().is_ok() {
        let hv_bytes = std::fs::read(&hv_path).map_err(|e| unreadable(&hv_path, e))?;
        Some(HotVocab::admit(&hv_bytes, target.valid_vocab)?)
    } else {
        None
    };

    Ok(Loaded {
        dir: dir.to_path_buf(),
        config,
        manifest,
        id,
        hot_vocab,
        shard,
    })
}
