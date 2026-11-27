//! Reading and writing a capture of `hivengine-capture-v1`: reference teacher outputs — prompt ids,
//! the greedy continuation, the full FP32 logits row behind each recorded decision, and optional
//! per-layer boundary/intermediate dumps.
//!
//! Every file is raw little-endian with no header, the shapes live in `manifest.json` alone,
//! the manifest is written last into `<capture>.partial`, and the folder is renamed only when
//! complete. The reader validates the manifest (schema, producer, settings, geometry, the prompt
//! list and the walks) and then every file's presence and exact byte size, naming each truncated,
//! missing, oversized or unexpected file. The writer mirrors the layout and cross-checks what it
//! wrote against the manifest before the manifest is written and the rename happens.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The capture format this module reads and writes (the schema string the manifest must carry).
pub const SCHEMA: &str = "hivengine-capture-v1";

/// Legacy schema string accepted when reading captures produced prior to the `hivengine` rename.
const LEGACY_SCHEMA: &str = "hive-exl3-capture-v1";

/// The producer engines a v1 capture can come from: our own engine (`hivengine`), the mlx-lm
/// reference harness (`tools/inkling_capture.py`), and the PyTorch FP32 reference harness
/// (`torch-fp32`).
const KNOWN_ENGINES: [&str; 3] = ["hivengine", "mlx-lm", "torch-fp32"];

/// The producer whose captures may carry image prompts (`settings.vision`): the mlx-lm reference
/// capture of Inkling 2 image prompts.
const VISION_ENGINE: &str = "mlx-lm";

// ---------------------------------------------------------------------------
// The manifest: the only place shapes live.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: String,
    pub producer: Producer,
    pub pack: PackInfo,
    pub settings: Settings,
    pub geometry: Geometry,
    pub prompts: Vec<PromptRecord>,
    pub walks: Vec<WalkRecord>,
    pub complete: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Producer {
    pub engine: String,
    pub version: String,
    pub commit: String,
    pub binary_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackInfo {
    pub name: String,
    pub config_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub latent_bits: u32,
    pub drafter: bool,
    pub vision: bool,
    pub chunk: u32,
    pub effort: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    pub vocab: u32,
    pub hidden: u32,
    pub streams: u32,
    pub layers: u32,
    pub experts: u32,
    pub topk: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptRecord {
    pub name: String,
    pub kind: String,
    pub prompt_tokens: u32,
    pub generated: u32,
    pub logits_rows: u32,
    pub layers: bool,
    pub masked_changes: u32,
    pub stop: String,
    pub cut_from: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WalkRecord {
    pub name: String,
    pub moe_layers: u32,
    pub dense_layers: u32,
    pub walk_rows: u32,
    pub boundary_mismatches: u32,
}

impl Manifest {
    /// Reads and self-validates `<root>/manifest.json`. File validation happens in [`Capture::open`].
    pub fn read(root: &Path) -> Result<Manifest, CaptureError> {
        let path = root.join("manifest.json");
        let bytes = fs::read(&path).map_err(|e| CaptureError::Io(path.clone(), e))?;
        let manifest: Manifest = serde_json::from_slice(&bytes)
            .map_err(|e| CaptureError::Manifest(path.clone(), format!("not valid JSON: {e}")))?;
        let problems = validate_manifest(&manifest);
        if !problems.is_empty() {
            return Err(CaptureError::Manifest(path, problems.join("; ")));
        }
        Ok(manifest)
    }
}

// ---------------------------------------------------------------------------
// Errors: one manifest-level variant and a file-problem list that names paths.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProblemKind {
    /// The file does not exist.
    Missing,
    /// The file is shorter than the manifest's shape says.
    Truncated,
    /// The file is longer than the manifest's shape says.
    Oversized,
    /// A file or folder the format does not place here.
    Unexpected,
    /// `prompt.txt` is empty (the manifest says the prompt has tokens).
    Empty,
    /// A file or folder could not be read at all.
    Unreadable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileProblem {
    /// The file's path relative to the capture root, e.g. `prompts/walk/moe/L03/routed.bf16`.
    pub path: String,
    pub kind: ProblemKind,
    pub problem: String,
}

impl FileProblem {
    /// Present-count arithmetic for §8.6's `files <n> of <n>` line: unexpected entries are not
    /// part of the expected set, everything else marks an expected file that is not right.
    pub fn counts_against_expected(&self) -> bool {
        self.kind != ProblemKind::Unexpected
    }
}

impl std::fmt::Display for ProblemKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            ProblemKind::Missing => "missing",
            ProblemKind::Truncated => "truncated",
            ProblemKind::Oversized => "oversized",
            ProblemKind::Unexpected => "unexpected",
            ProblemKind::Empty => "empty",
            ProblemKind::Unreadable => "unreadable",
        };
        f.write_str(name)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    #[error("capture {0}: {1}")]
    Io(PathBuf, #[source] std::io::Error),
    #[error("manifest {0} is not a valid {SCHEMA} capture: {1}")]
    Manifest(PathBuf, String),
    #[error("capture {0} already exists")]
    AlreadyExists(PathBuf),
    #[error(
        "staging folder {0} already exists: an earlier capture run did not finish; remove it or pick another path"
    )]
    StagingExists(PathBuf),
    #[error("{path}: {problem}")]
    File { path: String, problem: String },
    #[error(
        "the capture is not complete, {} file{} wrong: {}",
        .0.len(),
        if .0.len() == 1 { "" } else { "s" },
        .0.iter().map(|p| format!("{} {}: {}", p.path, p.kind, p.problem)).collect::<Vec<_>>().join("; ")
    )]
    Files(Vec<FileProblem>),
}

fn size_problem(want: u64, got: u64) -> (ProblemKind, String) {
    if got < want {
        (
            ProblemKind::Truncated,
            format!("want {want} bytes, got {got}"),
        )
    } else {
        (
            ProblemKind::Oversized,
            format!("want {want} bytes, got {got}"),
        )
    }
}

// ---------------------------------------------------------------------------
// Manifest validation (§6.1's fixed fields).
// ---------------------------------------------------------------------------

fn validate_manifest(m: &Manifest) -> Vec<String> {
    let mut v = Vec::new();
    if m.schema != SCHEMA && m.schema != LEGACY_SCHEMA {
        v.push(format!(
            "schema is {:?}, want {SCHEMA:?} or {LEGACY_SCHEMA:?}",
            m.schema
        ));
    }
    if !m.complete {
        v.push("complete is false: the producer never finished its rename".to_owned());
    }
    if !KNOWN_ENGINES.contains(&m.producer.engine.as_str()) {
        v.push(format!(
            "producer.engine is {:?}, want one of {KNOWN_ENGINES:?}",
            m.producer.engine
        ));
    }
    for (field, value) in [
        ("producer.version", &m.producer.version),
        ("producer.commit", &m.producer.commit),
    ] {
        if value.is_empty() {
            v.push(format!("{field} is empty"));
        }
    }
    if !sha256_hex(&m.producer.binary_sha256) {
        v.push("producer.binary_sha256 is not 64 lowercase hex characters".to_owned());
    }
    if m.pack.name.is_empty() {
        v.push("pack.name is empty".to_owned());
    }
    if m.pack.config_sha256.is_empty() {
        v.push("pack.config_sha256 is empty".to_owned());
    }
    // Teacher captures use BF16 (16-bit) or FP32 (32-bit) KV/latent, drafter off; mlx-lm
    // reference captures may enable `vision` for image prompts.
    if m.settings.latent_bits != 16 && m.settings.latent_bits != 32 {
        v.push(format!(
            "settings.latent_bits is {}, want 16 or 32",
            m.settings.latent_bits
        ));
    }
    if m.settings.drafter {
        v.push("settings.drafter is true, want false".to_owned());
    }
    if m.settings.vision && m.producer.engine != VISION_ENGINE {
        v.push(format!(
            "settings.vision is true, want false (only {VISION_ENGINE:?} captures carry images)"
        ));
    }
    if m.settings.chunk == 0 {
        v.push("settings.chunk is 0".to_owned());
    }
    if m.settings.effort.is_empty() {
        v.push("settings.effort is empty".to_owned());
    }
    for (field, value) in [
        ("geometry.vocab", m.geometry.vocab),
        ("geometry.hidden", m.geometry.hidden),
        ("geometry.streams", m.geometry.streams),
        ("geometry.layers", m.geometry.layers),
        ("geometry.experts", m.geometry.experts),
        ("geometry.topk", m.geometry.topk),
    ] {
        if value == 0 {
            v.push(format!("{field} is 0"));
        }
    }
    if m.geometry.topk > m.geometry.experts {
        v.push(format!(
            "geometry.topk {} is above geometry.experts {}",
            m.geometry.topk, m.geometry.experts
        ));
    }
    if m.prompts.is_empty() {
        v.push("prompts is empty".to_owned());
    }
    let mut seen: Vec<&str> = Vec::new();
    for p in &m.prompts {
        if !prompt_name_ok(&p.name) {
            v.push(format!(
                "prompt name {:?} is not ASCII letters, digits, '-' or '_'",
                p.name
            ));
        }
        if seen.contains(&p.name.as_str()) {
            v.push(format!("prompt name {:?} appears twice", p.name));
        }
        seen.push(&p.name);
        if p.kind != "chat" && p.kind != "raw" {
            v.push(format!(
                "prompt {} kind is {:?}, want \"chat\" or \"raw\"",
                p.name, p.kind
            ));
        }
        if p.prompt_tokens == 0 {
            v.push(format!("prompt {} prompt_tokens is 0", p.name));
        }
        if p.generated == 0 {
            v.push(format!("prompt {} generated is 0", p.name));
        }
        if p.logits_rows == 0 {
            v.push(format!("prompt {} logits_rows is 0", p.name));
        }
        // Only the recorded rows can change under the mask: K = min(generated, logits_rows).
        if p.masked_changes > p.generated.min(p.logits_rows) {
            v.push(format!(
                "prompt {} masked_changes {} is above the recorded rows {}",
                p.name,
                p.masked_changes,
                p.generated.min(p.logits_rows)
            ));
        }
        if p.stop != "eos" && p.stop != "budget" {
            v.push(format!(
                "prompt {} stop is {:?}, want \"eos\" or \"budget\"",
                p.name, p.stop
            ));
        }
        // cut_from is the pre-cut token count, recorded only when the text was cut.
        if p.cut_from != 0 && p.cut_from < p.prompt_tokens {
            v.push(format!(
                "prompt {} cut_from {} is below prompt_tokens {}",
                p.name, p.cut_from, p.prompt_tokens
            ));
        }
    }
    // Walks: exactly one per `layers` prompt, none for the others, and no boundary mismatch —
    // the harness aborts on one, so any surviving record of it is a broken capture.
    for w in &m.walks {
        let record = m.prompts.iter().find(|p| p.name == w.name);
        match record {
            None => v.push(format!("walk {} has no prompt record", w.name)),
            Some(p) if !p.layers => {
                v.push(format!("walk {} is for a prompt without layers", w.name))
            }
            Some(_) => {}
        }
        if seen_walk_names(&m.walks, &w.name) > 1 {
            v.push(format!("walk {} appears twice", w.name));
        }
        if w.boundary_mismatches != 0 {
            v.push(format!(
                "walk {} records {} boundary mismatches; the harness aborts on any",
                w.name, w.boundary_mismatches
            ));
        }
        if w.walk_rows == 0 {
            v.push(format!("walk {} walk_rows is 0", w.name));
        }
        if w.moe_layers + w.dense_layers == 0 {
            v.push(format!("walk {} walked no layers", w.name));
        }
        if w.moe_layers + w.dense_layers > m.geometry.layers {
            v.push(format!(
                "walk {} counts {} layers, above the model's {}",
                w.name,
                w.moe_layers + w.dense_layers,
                m.geometry.layers
            ));
        }
    }
    for p in &m.prompts {
        if p.layers && !m.walks.iter().any(|w| w.name == p.name) {
            v.push(format!("prompt {} has layers but no walk record", p.name));
        }
    }
    v
}

fn seen_walk_names(walks: &[WalkRecord], name: &str) -> usize {
    walks.iter().filter(|w| w.name == name).count()
}

fn sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A prompt name is also a path component; the format's names are ASCII letters, digits, '-' and '_'
/// (§6.1's table: canary, chat-prose, chat-code, raw-code, raw-prose, long).
fn prompt_name_ok(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

// ---------------------------------------------------------------------------
// The capture: manifest in hand, every file validated against the shapes it gives.
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct Capture {
    root: PathBuf,
    manifest: Manifest,
    /// Every file the manifest describes, by path relative to the root, with its byte size.
    /// A want of 0 means "existence only" (`prompt.txt`); the map's length is §8.6's `<n>`.
    expected: BTreeMap<String, u64>,
    /// Which layers walked as MoE / dense per prompt, sorted (from the folder scan).
    moe_layers: BTreeMap<String, Vec<u32>>,
    dense_layers: BTreeMap<String, Vec<u32>>,
}

impl Capture {
    /// Opens the capture at `root`: reads and validates the manifest, then validates every file's
    /// presence and exact byte size, refusing at the first aggregate problem with each file named.
    pub fn open(root: &Path) -> Result<Capture, CaptureError> {
        let (capture, problems) = Self::open_reporting(root)?;
        if !problems.is_empty() {
            return Err(CaptureError::Files(problems));
        }
        Ok(capture)
    }

    /// Like [`Capture::open`], but hands back the capture with whatever file problems were found
    /// (the manifest must still be valid). `capture-info` uses this to print §8.6's counts even
    /// when files are wrong.
    pub fn open_reporting(root: &Path) -> Result<(Capture, Vec<FileProblem>), CaptureError> {
        let manifest = Manifest::read(root)?;
        let mut scan = PromptScan::default();
        let mut problems = Vec::new();
        scan_prompt_dirs(root, &manifest, &mut scan, &mut problems);
        let capture = Capture {
            root: root.to_owned(),
            manifest,
            expected: scan.expected,
            moe_layers: scan.moe,
            dense_layers: scan.dense,
        };
        Ok((capture, problems))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// §8.6's expected-file table: relative path → exact byte size (0 = existence only).
    pub fn expected_files(&self) -> &BTreeMap<String, u64> {
        &self.expected
    }

    pub fn prompt(&self, name: &str) -> Option<&PromptRecord> {
        self.manifest.prompts.iter().find(|p| p.name == name)
    }

    pub fn walk(&self, name: &str) -> Option<&WalkRecord> {
        self.manifest.walks.iter().find(|w| w.name == name)
    }

    /// The MoE layer indexes of a `layers` prompt, sorted (from the capture's own folder scan).
    pub fn moe_layers(&self, name: &str) -> Option<&[u32]> {
        self.moe_layers.get(name).map(|v| v.as_slice())
    }

    /// The dense layer indexes of a `layers` prompt, sorted.
    pub fn dense_layers(&self, name: &str) -> Option<&[u32]> {
        self.dense_layers.get(name).map(|v| v.as_slice())
    }

    pub fn read_ids(&self, name: &str) -> Result<Vec<u32>, CaptureError> {
        let p = self.prompt_or_err(name)?;
        self.read_u32s(&ids_rel(name), u64::from(p.prompt_tokens))
    }

    pub fn read_gen(&self, name: &str) -> Result<Vec<u32>, CaptureError> {
        let p = self.prompt_or_err(name)?;
        self.read_u32s(&gen_rel(name), u64::from(p.generated))
    }

    /// The whole logits matrix `[K][vocab]`, K = min(generated, logits_rows).
    pub fn read_logits(&self, name: &str) -> Result<F32Rows, CaptureError> {
        let (rel, k, vocab) = self.logits_spec(name)?;
        let bytes = self.read_file(&rel, k * u64::from(vocab) * 4)?;
        Ok(F32Rows {
            rows: k as usize,
            cols: vocab as usize,
            data: f32s(&bytes),
        })
    }

    /// One logits row (row `j` is the row `gen[j]` was the argmax of), without reading the rest —
    /// the real capture's logits are 0.52 GiB and the agreement run walks them row by row.
    pub fn read_logits_row(&self, name: &str, j: usize) -> Result<Vec<f32>, CaptureError> {
        let (rel, k, vocab) = self.logits_spec(name)?;
        if j >= k as usize {
            return Err(CaptureError::File {
                path: rel,
                problem: format!("row {j} is outside the {k} rows the manifest gives"),
            });
        }
        let path = self.root.join(&rel);
        let mut file = File::open(&path).map_err(|e| CaptureError::Io(path, e))?;
        let mut row = vec![0u8; vocab as usize * 4];
        file.seek(SeekFrom::Start(j as u64 * vocab as u64 * 4))
            .and_then(|_| file.read_exact(&mut row))
            .map_err(|e| CaptureError::File {
                path: rel.clone(),
                problem: format!("row {j}: {e}"),
            })?;
        Ok(f32s(&row))
    }

    pub fn read_boundary(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let p = self.prompt_or_err(name)?;
        if !p.layers {
            return Err(CaptureError::File {
                path: format!("prompts/{name}"),
                problem: "the prompt has no layers, so no boundary files".to_owned(),
            });
        }
        if layer > self.manifest.geometry.layers {
            return Err(CaptureError::File {
                path: boundary_rel(name, layer),
                problem: format!(
                    "layer {layer} is outside the model's {} layers",
                    self.manifest.geometry.layers
                ),
            });
        }
        let want = u64::from(p.prompt_tokens)
            * u64::from(self.manifest.geometry.streams)
            * u64::from(self.manifest.geometry.hidden);
        self.read_u16s(&boundary_rel(name, layer), want)
    }

    pub fn read_moe_x(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let rows = self.moe_rows(name, layer)?;
        self.read_u16s(&moe_rel(name, layer, "x.bf16"), rows * self.hidden())
    }

    pub fn read_moe_ids(&self, name: &str, layer: u32) -> Result<Vec<u32>, CaptureError> {
        let rows = self.moe_rows(name, layer)?;
        self.read_u32s(&moe_rel(name, layer, "ids.u32"), rows * self.topk())
    }

    pub fn read_moe_w(&self, name: &str, layer: u32) -> Result<Vec<f32>, CaptureError> {
        let rows = self.moe_rows(name, layer)?;
        self.read_f32s(&moe_rel(name, layer, "w.f32"), rows * self.topk())
    }

    pub fn read_moe_routed(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let rows = self.moe_rows(name, layer)?;
        self.read_u16s(&moe_rel(name, layer, "routed.bf16"), rows * self.hidden())
    }

    pub fn read_moe_shared(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let rows = self.moe_rows(name, layer)?;
        self.read_u16s(&moe_rel(name, layer, "shared.bf16"), rows * self.hidden())
    }

    pub fn read_moe_y(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let rows = self.moe_rows(name, layer)?;
        self.read_u16s(&moe_rel(name, layer, "y.bf16"), rows * self.hidden())
    }

    pub fn read_dec_rows(&self, name: &str, layer: u32) -> Result<Vec<u32>, CaptureError> {
        let walk_rows = self.walk_rows(name)?;
        self.read_u32s(&moe_rel(name, layer, "dec_rows.u32"), walk_rows)
    }

    pub fn read_dec_ids(&self, name: &str, layer: u32) -> Result<Vec<u32>, CaptureError> {
        let walk_rows = self.walk_rows(name)?;
        self.read_u32s(
            &moe_rel(name, layer, "dec_ids.u32"),
            walk_rows * self.topk(),
        )
    }

    pub fn read_dec_w(&self, name: &str, layer: u32) -> Result<Vec<f32>, CaptureError> {
        let walk_rows = self.walk_rows(name)?;
        self.read_f32s(&moe_rel(name, layer, "dec_w.f32"), walk_rows * self.topk())
    }

    pub fn read_dec_routed(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let walk_rows = self.walk_rows(name)?;
        self.read_u16s(
            &moe_rel(name, layer, "dec_routed.bf16"),
            walk_rows * self.hidden(),
        )
    }

    pub fn read_dec_shared(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let walk_rows = self.walk_rows(name)?;
        self.read_u16s(
            &moe_rel(name, layer, "dec_shared.bf16"),
            walk_rows * self.hidden(),
        )
    }

    pub fn read_dec_y(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let walk_rows = self.walk_rows(name)?;
        self.read_u16s(
            &moe_rel(name, layer, "dec_y.bf16"),
            walk_rows * self.hidden(),
        )
    }

    pub fn read_dense_x(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let rows = self.dense_rows(name, layer)?;
        self.read_u16s(&dense_rel(name, layer, "x.bf16"), rows * self.hidden())
    }

    pub fn read_dense_y(&self, name: &str, layer: u32) -> Result<Vec<u16>, CaptureError> {
        let rows = self.dense_rows(name, layer)?;
        self.read_u16s(&dense_rel(name, layer, "y.bf16"), rows * self.hidden())
    }

    // -- shared read helpers -------------------------------------------------

    fn prompt_or_err(&self, name: &str) -> Result<&PromptRecord, CaptureError> {
        self.prompt(name).ok_or_else(|| CaptureError::File {
            path: format!("prompts/{name}"),
            problem: "the prompt is not in the manifest".to_owned(),
        })
    }

    fn hidden(&self) -> u64 {
        u64::from(self.manifest.geometry.hidden)
    }

    fn topk(&self) -> u64 {
        u64::from(self.manifest.geometry.topk)
    }

    fn logits_spec(&self, name: &str) -> Result<(String, u64, u32), CaptureError> {
        let p = self.prompt_or_err(name)?;
        let k = p.generated.min(p.logits_rows);
        Ok((logits_rel(name), u64::from(k), self.manifest.geometry.vocab))
    }

    /// The row count of a MoE file of `prompt`/`layer`: prompt rows, and the layer must be one
    /// the folder scan saw.
    fn moe_rows(&self, name: &str, layer: u32) -> Result<u64, CaptureError> {
        self.walk_layer(name, layer, self.moe_layers.get(name), "moe")
    }

    fn dense_rows(&self, name: &str, layer: u32) -> Result<u64, CaptureError> {
        self.walk_layer(name, layer, self.dense_layers.get(name), "dense")
    }

    fn walk_layer(
        &self,
        name: &str,
        layer: u32,
        layers: Option<&Vec<u32>>,
        kind: &str,
    ) -> Result<u64, CaptureError> {
        let p = self.prompt_or_err(name)?;
        if !p.layers {
            return Err(CaptureError::File {
                path: format!("prompts/{name}"),
                problem: format!("the prompt has no layers, so no {kind} files"),
            });
        }
        match layers {
            None => Err(CaptureError::File {
                path: format!("prompts/{name}"),
                problem: format!("the prompt has no {kind} folders"),
            }),
            Some(list) if list.contains(&layer) => Ok(u64::from(p.prompt_tokens)),
            Some(list) => Err(CaptureError::File {
                path: format!("prompts/{name}/{kind}/L{layer:02}"),
                problem: format!("no {kind} folder for layer {layer} (walked: {list:?})"),
            }),
        }
    }

    /// The walk's row count for `name` (the [W] of the decode-form files).
    fn walk_rows(&self, name: &str) -> Result<u64, CaptureError> {
        self.walk(name)
            .map(|w| u64::from(w.walk_rows))
            .ok_or_else(|| CaptureError::File {
                path: format!("prompts/{name}"),
                problem: "the prompt has no walk record".to_owned(),
            })
    }

    fn read_file(&self, rel: &str, want: u64) -> Result<Vec<u8>, CaptureError> {
        let path = self.root.join(rel);
        let bytes = fs::read(&path).map_err(|e| CaptureError::File {
            path: rel.to_owned(),
            problem: format!("unreadable: {e}"),
        })?;
        if bytes.len() as u64 != want {
            let (kind, problem) = size_problem(want, bytes.len() as u64);
            return Err(CaptureError::File {
                path: format!("{rel} ({kind})"),
                problem,
            });
        }
        Ok(bytes)
    }

    fn read_u32s(&self, rel: &str, want_elements: u64) -> Result<Vec<u32>, CaptureError> {
        Ok(u32s(&self.read_file(rel, want_elements * 4)?))
    }

    fn read_f32s(&self, rel: &str, want_elements: u64) -> Result<Vec<f32>, CaptureError> {
        Ok(f32s(&self.read_file(rel, want_elements * 4)?))
    }

    fn read_u16s(&self, rel: &str, want_elements: u64) -> Result<Vec<u16>, CaptureError> {
        Ok(u16s(&self.read_file(rel, want_elements * 2)?))
    }
}

/// The whole logits matrix: `row(j)` is the FP32 row behind `gen[j]`.
pub struct F32Rows {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl F32Rows {
    pub fn row(&self, j: usize) -> &[f32] {
        &self.data[j * self.cols..(j + 1) * self.cols]
    }
}

fn ids_rel(name: &str) -> String {
    format!("prompts/{name}/ids.u32")
}

fn gen_rel(name: &str) -> String {
    format!("prompts/{name}/gen.u32")
}

fn logits_rel(name: &str) -> String {
    format!("prompts/{name}/logits.f32")
}

fn boundary_rel(name: &str, layer: u32) -> String {
    format!("prompts/{name}/boundary/b-{layer:02}.bf16")
}

fn moe_rel(name: &str, layer: u32, file: &str) -> String {
    format!("prompts/{name}/moe/L{layer:02}/{file}")
}

fn dense_rel(name: &str, layer: u32, file: &str) -> String {
    format!("prompts/{name}/dense/L{layer:02}/{file}")
}

fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

// ---------------------------------------------------------------------------
// The file scan: what the manifest's shapes say must be on disk, and nothing else.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct PromptScan {
    expected: BTreeMap<String, u64>,
    moe: BTreeMap<String, Vec<u32>>,
    dense: BTreeMap<String, Vec<u32>>,
}

fn scan_prompt_dirs(
    root: &Path,
    m: &Manifest,
    scan: &mut PromptScan,
    problems: &mut Vec<FileProblem>,
) {
    for p in &m.prompts {
        let dir = root.join("prompts").join(&p.name);
        let rel = |name: &str| format!("prompts/{}/{}", p.name, name);
        // The four files every prompt has. `prompt.txt` wants existence (and content), the rest
        // exact sizes from the manifest's shapes.
        let mut expected: BTreeMap<String, u64> = BTreeMap::new();
        expected.insert("prompt.txt".to_owned(), 0);
        expected.insert("ids.u32".to_owned(), u64::from(p.prompt_tokens) * 4);
        expected.insert("gen.u32".to_owned(), u64::from(p.generated) * 4);
        let k = u64::from(p.generated.min(p.logits_rows));
        expected.insert("logits.f32".to_owned(), k * u64::from(m.geometry.vocab) * 4);
        let mut checked: BTreeSet<String> = BTreeSet::new();
        let mut moe = Vec::new();
        let mut dense = Vec::new();
        let walk = m.walks.iter().find(|w| w.name == p.name);
        if p.layers && walk.is_none() {
            // The manifest validation refuses this too; recorded here so the file scan keeps
            // going without inventing sizes from a missing walk record.
            problems.push(FileProblem {
                path: rel(""),
                kind: ProblemKind::Missing,
                problem: "the prompt walks layers but the manifest has no walk record".to_owned(),
            });
        }
        // The three folders only a `layers` prompt has.
        if p.layers {
            let boundary_rows = u64::from(p.prompt_tokens)
                * u64::from(m.geometry.streams)
                * u64::from(m.geometry.hidden);
            let mut want_boundary: BTreeMap<String, u64> = BTreeMap::new();
            for layer in 0..=m.geometry.layers {
                want_boundary.insert(format!("b-{layer:02}.bf16"), boundary_rows * 2);
            }
            let entries = match fs::read_dir(dir.join("boundary")) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    problems.push(FileProblem {
                        path: rel("boundary"),
                        kind: ProblemKind::Missing,
                        problem: "the layers prompt has no boundary folder".to_owned(),
                    });
                    None
                }
                Err(e) => {
                    problems.push(FileProblem {
                        path: rel("boundary"),
                        kind: ProblemKind::Unreadable,
                        problem: format!("{e}"),
                    });
                    None
                }
                Ok(entries) => Some(entries),
            };
            if let Some(entries) = entries {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with('.') {
                        continue; // macOS metadata and friends are not capture files
                    }
                    match want_boundary.get(&name) {
                        None => problems.push(FileProblem {
                            path: format!("{}/{}", rel("boundary"), name),
                            kind: ProblemKind::Unexpected,
                            problem: "not a boundary file b-<LL>.bf16 of this model".to_owned(),
                        }),
                        Some(&want) => {
                            let file_rel = format!("{}/{}", rel("boundary"), name);
                            scan.expected.insert(file_rel.clone(), want);
                            check_file(&entry.path(), &file_rel, want, problems);
                        }
                    }
                }
                for (name, want) in &want_boundary {
                    let file_rel = format!("{}/{}", rel("boundary"), name);
                    if scan.expected.insert(file_rel.clone(), *want).is_none() {
                        // First registration: the folder walk has not seen this file, so it is
                        // missing (or unreadable) — check and name it.
                        check_file(&dir.join("boundary").join(name), &file_rel, *want, problems);
                    }
                }
            }
            // MoE and dense folders are discovered from the capture itself (the manifest gives
            // their counts through the walk record, not which layer indexes they are).
            let hidden = u64::from(m.geometry.hidden);
            let topk = u64::from(m.geometry.topk);
            for kind in ["moe", "dense"] {
                let files: Vec<(&str, u64)> = match kind {
                    "moe" => {
                        let w = walk.map(|w| u64::from(w.walk_rows)).unwrap_or(0);
                        vec![
                            ("x.bf16", u64::from(p.prompt_tokens) * hidden * 2),
                            ("ids.u32", u64::from(p.prompt_tokens) * topk * 4),
                            ("w.f32", u64::from(p.prompt_tokens) * topk * 4),
                            ("routed.bf16", u64::from(p.prompt_tokens) * hidden * 2),
                            ("shared.bf16", u64::from(p.prompt_tokens) * hidden * 2),
                            ("y.bf16", u64::from(p.prompt_tokens) * hidden * 2),
                            ("dec_rows.u32", w * 4),
                            ("dec_ids.u32", w * topk * 4),
                            ("dec_w.f32", w * topk * 4),
                            ("dec_routed.bf16", w * hidden * 2),
                            ("dec_shared.bf16", w * hidden * 2),
                            ("dec_y.bf16", w * hidden * 2),
                        ]
                    }
                    _ => vec![
                        ("x.bf16", u64::from(p.prompt_tokens) * hidden * 2),
                        ("y.bf16", u64::from(p.prompt_tokens) * hidden * 2),
                    ],
                };
                let kind_dir = dir.join(kind);
                match fs::read_dir(&kind_dir) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        problems.push(FileProblem {
                            path: rel(kind),
                            kind: ProblemKind::Missing,
                            problem: "the layers prompt has no such folder".to_owned(),
                        })
                    }
                    Err(e) => problems.push(FileProblem {
                        path: rel(kind),
                        kind: ProblemKind::Unreadable,
                        problem: format!("{e}"),
                    }),
                    Ok(entries) => {
                        let mut layers_seen: Vec<u32> = Vec::new();
                        for entry in entries.flatten() {
                            let name = entry.file_name().to_string_lossy().into_owned();
                            if name.starts_with('.') {
                                continue; // macOS metadata and friends are not capture files
                            }
                            let layer = match layer_of(&name) {
                                Some(l) => l,
                                None => {
                                    problems.push(FileProblem {
                                        path: format!("{}/{}", rel(kind), name),
                                        kind: ProblemKind::Unexpected,
                                        problem: "not a L<LL> layer folder".to_owned(),
                                    });
                                    continue;
                                }
                            };
                            if layer >= m.geometry.layers {
                                problems.push(FileProblem {
                                    path: format!("{}/{}", rel(kind), name),
                                    kind: ProblemKind::Unexpected,
                                    problem: format!(
                                        "layer {layer} is outside the model's {} layers",
                                        m.geometry.layers
                                    ),
                                });
                                continue;
                            }
                            if layers_seen.contains(&layer) {
                                continue; // impossible for a directory listing; keeps the counts honest
                            }
                            layers_seen.push(layer);
                            for (file, want) in &files {
                                scan.expected
                                    .insert(format!("{}/{name}/{file}", rel(kind)), *want);
                            }
                            check_files(
                                &entry.path(),
                                &format!("{}/{name}/", rel(kind)),
                                &files
                                    .iter()
                                    .map(|(f, want)| (*f, *want))
                                    .collect::<Vec<_>>(),
                                problems,
                            );
                            let list = match kind {
                                "moe" => &mut moe,
                                _ => &mut dense,
                            };
                            list.push(layer);
                        }
                        let list = match kind {
                            "moe" => &mut moe,
                            _ => &mut dense,
                        };
                        list.sort_unstable();
                        let counted = match walk {
                            Some(w) if kind == "moe" => w.moe_layers,
                            Some(w) => w.dense_layers,
                            None => 0,
                        };
                        if list.len() as u32 != counted {
                            problems.push(FileProblem {
                                path: rel(kind),
                                kind: ProblemKind::Unexpected,
                                problem: format!(
                                    "{} layer folders, the walk record counts {counted}",
                                    list.len()
                                ),
                            });
                        }
                    }
                }
            }
        }
        // Top-level entries: exactly the four files, plus the three folders for layers prompts.
        let mut allowed: Vec<String> = vec!["prompt.txt", "ids.u32", "gen.u32", "logits.f32"]
            .into_iter()
            .map(String::from)
            .collect();
        if p.layers {
            allowed.extend(["boundary", "moe", "dense"].map(String::from));
        }
        match fs::read_dir(&dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => problems.push(FileProblem {
                path: rel(""),
                kind: ProblemKind::Missing,
                problem: "the prompt folder is missing".to_owned(),
            }),
            Err(e) => problems.push(FileProblem {
                path: rel(""),
                kind: ProblemKind::Unreadable,
                problem: format!("{e}"),
            }),
            Ok(entries) => {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with('.') {
                        continue; // macOS metadata and friends are not capture files
                    }
                    if !allowed.contains(&name) {
                        problems.push(FileProblem {
                            path: rel(&name),
                            kind: ProblemKind::Unexpected,
                            problem: "the capture format does not place this here".to_owned(),
                        });
                        continue;
                    }
                    if entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                        if let Some(&want) = expected.get(&name) {
                            checked.insert(name.clone());
                            check_file(&entry.path(), &rel(&name), want, problems);
                        } else {
                            problems.push(FileProblem {
                                path: rel(&name),
                                kind: ProblemKind::Unexpected,
                                problem: "expected a directory here, found a file".to_owned(),
                            });
                        }
                    }
                }
            }
        }
        for (file, want) in &expected {
            let file_rel = rel(file);
            if !checked.contains(file) {
                // The folder walk did not see it (the folder may be missing entirely).
                check_file(&dir.join(file), &file_rel, *want, problems);
            }
            scan.expected.insert(file_rel, *want);
        }
        scan.moe.insert(p.name.clone(), moe);
        scan.dense.insert(p.name.clone(), dense);
    }
}

/// Parses `L<LL>` folder names into a layer index.
fn layer_of(name: &str) -> Option<u32> {
    name.strip_prefix('L').and_then(|rest| rest.parse().ok())
}

/// Checks the exact file set of one folder against `(name, want-bytes)` pairs.
fn check_files(
    dir: &Path,
    rel_prefix: &str,
    files: &[(&str, u64)],
    problems: &mut Vec<FileProblem>,
) {
    let mut seen = Vec::new();
    match fs::read_dir(dir) {
        Err(e) => problems.push(FileProblem {
            path: rel_prefix.trim_end_matches('/').to_owned(),
            kind: if e.kind() == std::io::ErrorKind::NotFound {
                ProblemKind::Missing
            } else {
                ProblemKind::Unreadable
            },
            problem: format!("{e}"),
        }),
        Ok(entries) => {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') {
                    continue; // macOS metadata and friends are not capture files
                }
                match files.iter().find(|(f, _)| *f == name) {
                    None => problems.push(FileProblem {
                        path: format!("{rel_prefix}{name}"),
                        kind: ProblemKind::Unexpected,
                        problem: "the capture format does not place this here".to_owned(),
                    }),
                    Some((f, want)) => {
                        seen.push(*f);
                        check_file(
                            &entry.path(),
                            &format!("{rel_prefix}{name}"),
                            *want,
                            problems,
                        );
                    }
                }
            }
        }
    }
    for (f, _) in files {
        if !seen.contains(f) {
            problems.push(FileProblem {
                path: format!("{rel_prefix}{f}"),
                kind: ProblemKind::Missing,
                problem: "the file is missing".to_owned(),
            });
        }
    }
}

/// One file: exists, and its byte size is exactly the manifest's shape-derived size.
fn check_file(path: &Path, rel: &str, want: u64, problems: &mut Vec<FileProblem>) {
    match fs::metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => problems.push(FileProblem {
            path: rel.to_owned(),
            kind: ProblemKind::Missing,
            problem: "the file is missing".to_owned(),
        }),
        Err(e) => problems.push(FileProblem {
            path: rel.to_owned(),
            kind: ProblemKind::Unreadable,
            problem: format!("{e}"),
        }),
        Ok(meta) => {
            if want == 0 {
                if meta.len() == 0 {
                    problems.push(FileProblem {
                        path: rel.to_owned(),
                        kind: ProblemKind::Empty,
                        problem: "prompt.txt is empty but the prompt has tokens".to_owned(),
                    });
                }
            } else if meta.len() != want {
                let (kind, problem) = size_problem(want, meta.len());
                problems.push(FileProblem {
                    path: rel.to_owned(),
                    kind,
                    problem,
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The writer: staging at `<capture>.partial`, manifest last, rename last of all.
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct PromptTally {
    layers: bool,
    prompt_text: bool,
    ids: Option<u64>,
    gen_ids: u64,
    logits_rows: u64,
    logits_vocab: u64,
    /// boundary layer → elements appended
    boundaries: BTreeMap<u32, u64>,
    moe: BTreeMap<u32, MoeTally>,
    dense: BTreeMap<u32, DenseTally>,
}

#[derive(Debug, Default)]
struct MoeTally {
    x: Option<u64>,
    ids: Option<u64>,
    w: Option<u64>,
    routed: Option<u64>,
    shared: Option<u64>,
    y: Option<u64>,
    dec_rows: Option<u64>,
    dec_ids: Option<u64>,
    dec_w: Option<u64>,
    dec_routed: Option<u64>,
    dec_shared: Option<u64>,
    dec_y: Option<u64>,
}

#[derive(Debug, Default)]
struct DenseTally {
    x: Option<u64>,
    y: Option<u64>,
}

/// Writes a capture: the folder is created as `<capture>.partial`, every file is placed in it, and
/// [`CaptureWriter::finish`] cross-checks what was written against the manifest, writes
/// `manifest.json` last, and renames `<capture>.partial` to `<capture>` — never the other way
/// round (§6.1: a half-written folder must never be mistaken for a capture).
#[derive(Debug)]
pub struct CaptureWriter {
    root: PathBuf,
    staging: PathBuf,
    tallies: BTreeMap<String, PromptTally>,
}

impl CaptureWriter {
    /// Begins a capture at `root`, refusing either `root` or `root.partial` already existing.
    pub fn create(root: &Path) -> Result<CaptureWriter, CaptureError> {
        if root.exists() {
            return Err(CaptureError::AlreadyExists(root.to_owned()));
        }
        let staging = staging_path(root);
        if staging.exists() {
            return Err(CaptureError::StagingExists(staging));
        }
        fs::create_dir_all(staging.join("prompts"))
            .map_err(|e| CaptureError::Io(staging.clone(), e))?;
        Ok(CaptureWriter {
            root: root.to_owned(),
            staging,
            tallies: BTreeMap::new(),
        })
    }

    /// Starts a prompt's folder `prompts/<name>/` (and remembers whether it walks layers).
    pub fn begin_prompt(&mut self, name: &str, layers: bool) -> Result<(), CaptureError> {
        if !prompt_name_ok(name) {
            return Err(CaptureError::File {
                path: name.to_owned(),
                problem: "not a safe prompt name (ASCII letters, digits, '-' or '_')".to_owned(),
            });
        }
        if self.tallies.contains_key(name) {
            return Err(CaptureError::File {
                path: format!("prompts/{name}"),
                problem: "the prompt was already begun".to_owned(),
            });
        }
        let dir = self.staging.join("prompts").join(name);
        fs::create_dir_all(&dir).map_err(|e| CaptureError::Io(dir, e))?;
        self.tallies.insert(
            name.to_owned(),
            PromptTally {
                layers,
                ..PromptTally::default()
            },
        );
        Ok(())
    }

    pub fn write_prompt_text(&mut self, name: &str, text: &str) -> Result<(), CaptureError> {
        let t = self.tally_mut(name)?;
        if t.prompt_text {
            return Err(dup("prompts", name, "prompt.txt"));
        }
        t.prompt_text = true;
        write_whole(
            &self.staging.join("prompts").join(name).join("prompt.txt"),
            text.as_bytes(),
        )
    }

    pub fn write_ids(&mut self, name: &str, ids: &[u32]) -> Result<(), CaptureError> {
        let t = self.tally_mut(name)?;
        if t.ids.is_some() {
            return Err(dup("prompts", name, "ids.u32"));
        }
        t.ids = Some(ids.len() as u64);
        write_whole(
            &self.staging.join("prompts").join(name).join("ids.u32"),
            &u32_bytes(ids),
        )
    }

    /// Appends greedy decisions to `gen.u32` (one per call or several).
    pub fn append_gen(&mut self, name: &str, ids: &[u32]) -> Result<(), CaptureError> {
        let t = self.tally_mut(name)?;
        t.gen_ids += ids.len() as u64;
        append_bytes(
            &self.staging.join("prompts").join(name).join("gen.u32"),
            &u32_bytes(ids),
        )
    }

    /// Appends one FP32 logits row (`row[j]` must be appended for `j = 0..` in order).
    pub fn append_logits_row(&mut self, name: &str, row: &[f32]) -> Result<(), CaptureError> {
        let t = self.tally_mut(name)?;
        if t.logits_vocab == 0 {
            t.logits_vocab = row.len() as u64;
        } else if t.logits_vocab != row.len() as u64 {
            return Err(CaptureError::File {
                path: format!("prompts/{name}/logits.f32"),
                problem: format!(
                    "row width {} differs from the earlier rows' {}",
                    row.len(),
                    t.logits_vocab
                ),
            });
        }
        t.logits_rows += 1;
        append_bytes(
            &self.staging.join("prompts").join(name).join("logits.f32"),
            &f32_bytes(row),
        )
    }

    /// Appends boundary rows for one layer index: `bits` holds `rows · streams · hidden` BF16
    /// patterns, appended in prefill order (a chunked prefill appends its window's rows in order).
    pub fn append_boundary(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        if !self.tallies.get(name).map(|t| t.layers).unwrap_or(false) {
            return Err(CaptureError::File {
                path: format!("prompts/{name}"),
                problem: if self.tallies.contains_key(name) {
                    "the prompt does not walk layers, so it takes no boundary files".to_owned()
                } else {
                    "begin_prompt was not called for it".to_owned()
                },
            });
        }
        let dir = self.staging.join("prompts").join(name).join("boundary");
        fs::create_dir_all(&dir).map_err(|e| CaptureError::Io(dir.clone(), e))?;
        let t = self.tally_mut(name)?;
        *t.boundaries.entry(layer).or_insert(0) += bits.len() as u64;
        append_bytes(&dir.join(format!("b-{layer:02}.bf16")), &u16_bytes(bits))
    }

    pub fn write_moe_x(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        self.write_moe(name, layer, "x.bf16", &u16_bytes(bits), bits.len(), |t| {
            &mut t.x
        })
    }

    pub fn write_moe_ids(
        &mut self,
        name: &str,
        layer: u32,
        ids: &[u32],
    ) -> Result<(), CaptureError> {
        self.write_moe(name, layer, "ids.u32", &u32_bytes(ids), ids.len(), |t| {
            &mut t.ids
        })
    }

    pub fn write_moe_w(&mut self, name: &str, layer: u32, w: &[f32]) -> Result<(), CaptureError> {
        self.write_moe(name, layer, "w.f32", &f32_bytes(w), w.len(), |t| &mut t.w)
    }

    pub fn write_moe_routed(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        self.write_moe(
            name,
            layer,
            "routed.bf16",
            &u16_bytes(bits),
            bits.len(),
            |t| &mut t.routed,
        )
    }

    pub fn write_moe_shared(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        self.write_moe(
            name,
            layer,
            "shared.bf16",
            &u16_bytes(bits),
            bits.len(),
            |t| &mut t.shared,
        )
    }

    pub fn write_moe_y(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        self.write_moe(name, layer, "y.bf16", &u16_bytes(bits), bits.len(), |t| {
            &mut t.y
        })
    }

    pub fn write_dec_rows(
        &mut self,
        name: &str,
        layer: u32,
        rows: &[u32],
    ) -> Result<(), CaptureError> {
        self.write_moe(
            name,
            layer,
            "dec_rows.u32",
            &u32_bytes(rows),
            rows.len(),
            |t| &mut t.dec_rows,
        )
    }

    pub fn write_dec_ids(
        &mut self,
        name: &str,
        layer: u32,
        ids: &[u32],
    ) -> Result<(), CaptureError> {
        self.write_moe(
            name,
            layer,
            "dec_ids.u32",
            &u32_bytes(ids),
            ids.len(),
            |t| &mut t.dec_ids,
        )
    }

    pub fn write_dec_w(&mut self, name: &str, layer: u32, w: &[f32]) -> Result<(), CaptureError> {
        self.write_moe(name, layer, "dec_w.f32", &f32_bytes(w), w.len(), |t| {
            &mut t.dec_w
        })
    }

    pub fn write_dec_routed(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        self.write_moe(
            name,
            layer,
            "dec_routed.bf16",
            &u16_bytes(bits),
            bits.len(),
            |t| &mut t.dec_routed,
        )
    }

    pub fn write_dec_shared(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        self.write_moe(
            name,
            layer,
            "dec_shared.bf16",
            &u16_bytes(bits),
            bits.len(),
            |t| &mut t.dec_shared,
        )
    }

    pub fn write_dec_y(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        self.write_moe(
            name,
            layer,
            "dec_y.bf16",
            &u16_bytes(bits),
            bits.len(),
            |t| &mut t.dec_y,
        )
    }

    pub fn write_dense_x(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        self.write_dense(name, layer, "x.bf16", &u16_bytes(bits), bits.len(), |t| {
            &mut t.x
        })
    }

    pub fn write_dense_y(
        &mut self,
        name: &str,
        layer: u32,
        bits: &[u16],
    ) -> Result<(), CaptureError> {
        self.write_dense(name, layer, "y.bf16", &u16_bytes(bits), bits.len(), |t| {
            &mut t.y
        })
    }

    fn write_moe(
        &mut self,
        name: &str,
        layer: u32,
        file: &str,
        bytes: &[u8],
        elements: usize,
        slot: impl FnOnce(&mut MoeTally) -> &mut Option<u64>,
    ) -> Result<(), CaptureError> {
        let t = self.tally_mut(name)?;
        if !t.layers {
            return Err(CaptureError::File {
                path: format!("prompts/{name}"),
                problem: "the prompt does not walk layers, so it takes no moe files".to_owned(),
            });
        }
        let slot = slot(t.moe.entry(layer).or_default());
        if slot.is_some() {
            return Err(dup("prompts", name, &format!("moe/L{layer:02}/{file}")));
        }
        *slot = Some(elements as u64);
        let dir = self
            .staging
            .join("prompts")
            .join(name)
            .join("moe")
            .join(format!("L{layer:02}"));
        fs::create_dir_all(&dir).map_err(|e| CaptureError::Io(dir.clone(), e))?;
        write_whole(&dir.join(file), bytes)
    }

    fn write_dense(
        &mut self,
        name: &str,
        layer: u32,
        file: &str,
        bytes: &[u8],
        elements: usize,
        slot: impl FnOnce(&mut DenseTally) -> &mut Option<u64>,
    ) -> Result<(), CaptureError> {
        let t = self.tally_mut(name)?;
        if !t.layers {
            return Err(CaptureError::File {
                path: format!("prompts/{name}"),
                problem: "the prompt does not walk layers, so it takes no dense files".to_owned(),
            });
        }
        let slot = slot(t.dense.entry(layer).or_default());
        if slot.is_some() {
            return Err(dup("prompts", name, &format!("dense/L{layer:02}/{file}")));
        }
        *slot = Some(elements as u64);
        let dir = self
            .staging
            .join("prompts")
            .join(name)
            .join("dense")
            .join(format!("L{layer:02}"));
        fs::create_dir_all(&dir).map_err(|e| CaptureError::Io(dir.clone(), e))?;
        write_whole(&dir.join(file), bytes)
    }

    fn tally_mut(&mut self, name: &str) -> Result<&mut PromptTally, CaptureError> {
        self.tallies
            .get_mut(name)
            .ok_or_else(|| CaptureError::File {
                path: format!("prompts/{name}"),
                problem: "begin_prompt was not called for it".to_owned(),
            })
    }

    /// Checks what was written against the manifest, writes `manifest.json` into the staging
    /// folder, and renames `<capture>.partial` to `<capture>`. On any mismatch the staging folder
    /// is left in place for inspection and nothing is renamed.
    pub fn finish(self, manifest: &Manifest) -> Result<(), CaptureError> {
        let problems = validate_manifest(manifest);
        if !problems.is_empty() {
            return Err(CaptureError::Manifest(
                self.staging.join("manifest.json"),
                problems.join("; "),
            ));
        }
        let mut manifest_names: Vec<&str> =
            manifest.prompts.iter().map(|p| p.name.as_str()).collect();
        let mut tally_names: Vec<&str> = self.tallies.keys().map(String::as_str).collect();
        manifest_names.sort_unstable();
        tally_names.sort_unstable();
        if manifest_names != tally_names {
            return Err(CaptureError::File {
                path: "prompts".to_owned(),
                problem: format!(
                    "the manifest names {manifest_names:?} but the writer wrote {tally_names:?}"
                ),
            });
        }
        for p in &manifest.prompts {
            self.check_prompt(p, manifest)?;
        }
        let json = serde_json::to_string_pretty(manifest).map_err(|e| CaptureError::File {
            path: "manifest.json".to_owned(),
            problem: format!("the manifest does not serialize: {e}"),
        })?;
        let path = self.staging.join("manifest.json");
        let mut file = File::create(&path).map_err(|e| CaptureError::Io(path.clone(), e))?;
        file.write_all(json.as_bytes())
            .and_then(|_| file.sync_all())
            .map_err(|e| CaptureError::Io(path.clone(), e))?;
        drop(file);
        fs::rename(&self.staging, &self.root)
            .map_err(|e| CaptureError::Io(self.root.clone(), e))?;
        Ok(())
    }

    fn check_prompt(&self, p: &PromptRecord, m: &Manifest) -> Result<(), CaptureError> {
        let t = &self.tallies[&p.name];
        let where_ = format!("prompts/{}", p.name);
        if t.layers != p.layers {
            return Err(CaptureError::File {
                path: where_,
                problem: format!(
                    "the writer began it with layers = {}, the manifest says {}",
                    t.layers, p.layers
                ),
            });
        }
        if t.ids != Some(u64::from(p.prompt_tokens)) {
            return Err(CaptureError::File {
                path: format!("{where_}/ids.u32"),
                problem: format!(
                    "wrote {:?} ids, the manifest says {}",
                    t.ids, p.prompt_tokens
                ),
            });
        }
        if t.gen_ids != u64::from(p.generated) {
            return Err(CaptureError::File {
                path: format!("{where_}/gen.u32"),
                problem: format!(
                    "appended {} gen ids, the manifest says {}",
                    t.gen_ids, p.generated
                ),
            });
        }
        let k = u64::from(p.generated.min(p.logits_rows));
        if t.logits_rows != k {
            return Err(CaptureError::File {
                path: format!("{where_}/logits.f32"),
                problem: format!(
                    "appended {} rows, the manifest gives {} = min(generated, logits_rows)",
                    t.logits_rows, k
                ),
            });
        }
        if t.logits_rows > 0 && t.logits_vocab != u64::from(m.geometry.vocab) {
            return Err(CaptureError::File {
                path: format!("{where_}/logits.f32"),
                problem: format!(
                    "rows are {} wide, the geometry says vocab {}",
                    t.logits_vocab, m.geometry.vocab
                ),
            });
        }
        if !t.prompt_text {
            return Err(CaptureError::File {
                path: format!("{where_}/prompt.txt"),
                problem: "never written".to_owned(),
            });
        }
        if p.layers {
            let want_boundary = u64::from(p.prompt_tokens)
                * u64::from(m.geometry.streams)
                * u64::from(m.geometry.hidden);
            let layers: Vec<u32> = t.boundaries.keys().copied().collect();
            let want_layers: Vec<u32> = (0..=m.geometry.layers).collect();
            if layers != want_layers {
                return Err(CaptureError::File {
                    path: format!("{where_}/boundary"),
                    problem: format!(
                        "boundary files for {:?}, want 0..={}",
                        layers, m.geometry.layers
                    ),
                });
            }
            for (layer, elements) in &t.boundaries {
                if *elements != want_boundary {
                    return Err(CaptureError::File {
                        path: boundary_rel(&p.name, *layer),
                        problem: format!(
                            "{elements} elements appended, want {want_boundary} = rows·streams·hidden"
                        ),
                    });
                }
            }
            let walk =
                m.walks
                    .iter()
                    .find(|w| w.name == p.name)
                    .ok_or_else(|| CaptureError::File {
                        path: where_.clone(),
                        problem: "the manifest has layers for it but no walk record".to_owned(),
                    })?;
            let walk_rows = u64::from(walk.walk_rows);
            let hidden = u64::from(m.geometry.hidden);
            let topk = u64::from(m.geometry.topk);
            let rows = u64::from(p.prompt_tokens);
            let mut moe_layers: Vec<u32> = t.moe.keys().copied().collect();
            let dense_layers: Vec<u32> = t.dense.keys().copied().collect();
            if moe_layers.len() as u32 != walk.moe_layers {
                return Err(CaptureError::File {
                    path: format!("{where_}/moe"),
                    problem: format!(
                        "{} moe layer folders written, the walk record counts {}",
                        moe_layers.len(),
                        walk.moe_layers
                    ),
                });
            }
            if dense_layers.len() as u32 != walk.dense_layers {
                return Err(CaptureError::File {
                    path: format!("{where_}/dense"),
                    problem: format!(
                        "{} dense layer folders written, the walk record counts {}",
                        dense_layers.len(),
                        walk.dense_layers
                    ),
                });
            }
            moe_layers.extend(&dense_layers);
            for layer in &moe_layers {
                if t.moe.contains_key(layer) && t.dense.contains_key(layer) {
                    return Err(CaptureError::File {
                        path: format!("{where_}/moe/L{layer:02}"),
                        problem: format!("layer {layer} also has a dense folder"),
                    });
                }
            }
            for (layer, tally) in &t.moe {
                let want = [
                    ("x.bf16", rows * hidden, tally.x),
                    ("ids.u32", rows * topk, tally.ids),
                    ("w.f32", rows * topk, tally.w),
                    ("routed.bf16", rows * hidden, tally.routed),
                    ("shared.bf16", rows * hidden, tally.shared),
                    ("y.bf16", rows * hidden, tally.y),
                    ("dec_rows.u32", walk_rows, tally.dec_rows),
                    ("dec_ids.u32", walk_rows * topk, tally.dec_ids),
                    ("dec_w.f32", walk_rows * topk, tally.dec_w),
                    ("dec_routed.bf16", walk_rows * hidden, tally.dec_routed),
                    ("dec_shared.bf16", walk_rows * hidden, tally.dec_shared),
                    ("dec_y.bf16", walk_rows * hidden, tally.dec_y),
                ];
                for (file, want_elements, got) in want {
                    if got != Some(want_elements) {
                        return Err(CaptureError::File {
                            path: moe_rel(&p.name, *layer, file),
                            problem: match got {
                                None => "never written".to_owned(),
                                Some(g) => format!("{g} elements written, want {want_elements}"),
                            },
                        });
                    }
                }
            }
            for (layer, tally) in &t.dense {
                for (file, want_elements, got) in [
                    ("x.bf16", rows * hidden, tally.x),
                    ("y.bf16", rows * hidden, tally.y),
                ] {
                    if got != Some(want_elements) {
                        return Err(CaptureError::File {
                            path: dense_rel(&p.name, *layer, file),
                            problem: match got {
                                None => "never written".to_owned(),
                                Some(g) => format!("{g} elements written, want {want_elements}"),
                            },
                        });
                    }
                }
            }
        } else {
            if !t.boundaries.is_empty() || !t.moe.is_empty() || !t.dense.is_empty() {
                return Err(CaptureError::File {
                    path: where_,
                    problem: "the prompt has no layers but layer files were written".to_owned(),
                });
            }
        }
        Ok(())
    }
}

fn staging_path(root: &Path) -> PathBuf {
    let mut os = root.as_os_str().to_os_string();
    os.push(".partial");
    PathBuf::from(os)
}

fn dup(under: &str, name: &str, file: &str) -> CaptureError {
    CaptureError::File {
        path: format!("{under}/{name}/{file}"),
        problem: "written twice".to_owned(),
    }
}

fn write_whole(path: &Path, bytes: &[u8]) -> Result<(), CaptureError> {
    let mut file = File::create(path).map_err(|e| CaptureError::Io(path.to_owned(), e))?;
    file.write_all(bytes)
        .map_err(|e| CaptureError::Io(path.to_owned(), e))
}

fn append_bytes(path: &Path, bytes: &[u8]) -> Result<(), CaptureError> {
    let mut file = OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)
        .map_err(|e| CaptureError::Io(path.to_owned(), e))?;
    file.write_all(bytes)
        .map_err(|e| CaptureError::Io(path.to_owned(), e))
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
