//! Disk prefix cache tier for Inkling 2 Mini (`HR-NAX F6`, clean-room Rust, zero `unsafe`).
//!
//! ```text
//! $HOME/.hivengine/prefix/v1-inkling/<fingerprint>/e<16 hex>/
//!     meta.json        schema 1, fingerprint parts, seg_grid, tokens, prefill_len, image_spans,
//!                      checkpoint positions, segment ranges, per-file length and CRC-32C,
//!                      created, last_used, its own CRC-32C; written last
//!     tokens.u32       prompt token ids [0, prefill_len), little-endian u32
//!     seg-<start>.bin  full-attention KV rows [start, end) (`Store::full_rows_to_host`); last may be short
//!     ck-<pos>.bin     envelope (`IKCF`) holding `Ckpt::to_host` (40 sliding rings + 48x4 conv tails)
//!                      plus optional DFlash2 `GpuRing::to_host`
//! ```
//!
//! Security & integrity invariants:
//! - Off by default unless `--prefix-cache-disk` is enabled.
//! - Directories created mode `0700`, files mode `0600` (`tokens.u32` holds prompt token IDs).
//! - Every file written atomically via `.name.tmp` -> `fsync` -> `rename` -> dir `fsync`, with
//!   `meta.json` updated last so an interrupted flush always leaves a valid shorter entry.
//! - Every file and `meta.json` is verified with CRC-32C (Castagnoli) and exact length/schema checks.
//!   Corrupt/truncated/unreadable entries are automatically deleted, counted, and requests proceed cold.
//! - `EI-D15`: `meta.json` records exact `ImageSpan` positions, lengths, and decoded pixel SHA-256
//!   hashes; image prefixes hit ONLY on identical span geometry and pixel hash.
//! - Strict `X1` invariance: by default only prefill-written checkpoints/rows are staged (never
//!   decode rows unless explicitly opted-in).
//! - Limits: depth-weighted byte-budget and `DISK_MAX_ENTRIES` eviction, `DISK_MIN_TOKENS`
//!   minimum prompt-length gate, `DISK_MAX_CKPTS_PER_ENTRY`, `DISK_MIN_FREE` volume guard, bounded
//!   `DISK_STAGE_MAX` staging queue; any write error disables the tier until restart without
//!   failing inference requests.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::thread::JoinHandle;

use model_inkling2::ckpt::{CKPT_GRID, INKLING_CKPT_SCHEMA, ImageSpan};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// `meta.json` schema version.
pub const SCHEMA: u32 = 1;

/// Bounded host staging queue size in bytes (512 MiB).
pub const DISK_STAGE_MAX: u64 = 512 << 20;

/// Stop writing when the volume would fall below this many free bytes (4 GiB).
pub const DISK_MIN_FREE: u64 = 4 << 30;

/// Minimum prompt/prefix length (in tokens) staged to the disk cache tier.
/// Shorter prompts re-prefill quickly and would otherwise churn disk I/O and entry slots.
pub const DISK_MIN_TOKENS: u32 = 2048;

/// Maximum entries retained per fingerprint folder.
pub const DISK_MAX_ENTRIES: usize = 256;

/// Age-decay step (seconds) for depth-weighted disk entry eviction.
pub const DISK_EVICTION_DECAY_SECS: u64 = 300;

/// Maximum checkpoints retained per entry.
pub const DISK_MAX_CKPTS_PER_ENTRY: usize = 40;

/// Depth-weighted eviction score for a disk cache entry holding `prefill_len` tokens whose last
/// use was `age_secs` seconds ago. Lowest score is evicted first:
/// `score = prefill_len / (1 + age_secs / 300)`.
///
/// - Protects deep sessions (`122K–422K`) from bursts of shorter prompts (`2K–3K`).
/// - Reduces strictly to pure LRU among equal-length entries when tie-broken by `last_used`.
/// - Lets long-idle deep entries yield gracefully to fresh deep entries.
pub fn disk_eviction_score(prefill_len: u64, age_secs: u64) -> u64 {
    prefill_len / 1u64.saturating_add(age_secs / DISK_EVICTION_DECAY_SECS)
}

/// Leading token ids kept in memory per entry to skip reading `tokens.u32` on early mismatches.
const HEAD: usize = 64;

const TOKENS: &str = "tokens.u32";
const META: &str = "meta.json";

const CK_FILE_MAGIC: [u8; 4] = *b"IKCF";
const CK_FILE_HEADER_BYTES: usize = 32;
const CK_FLAG_HAS_DRAFTER: u32 = 1;

/// Default Inkling disk cache base folder under `home`: `$HOME/.hivengine/prefix/v1-inkling`.
pub fn default_folder(home: &Path) -> PathBuf {
    home.join(".hivengine").join("prefix").join("v1-inkling")
}

/// CRC-32C (Castagnoli) checksum of `bytes`.
pub fn crc(bytes: &[u8]) -> u32 {
    crc32c::crc32c(bytes)
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode_32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    let raw = s.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(raw[2 * i])?;
        let lo = hex_nibble(raw[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// SHA-256 fingerprint isolating cache folders by model weights, config, engine build, KV width,
/// drafter identity, and checkpoint binary schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InklingFingerprint(pub [u8; 32]);

impl InklingFingerprint {
    pub fn hex(&self) -> String {
        hex_encode(&self.0)
    }
}

/// Components hashed into [`InklingFingerprint`] and recorded verbatim in every `meta.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InklingFingerprintParts {
    /// Hex SHA-256 of shard headers, shard contents (weights) and `config.json` ([`pack_digest`]).
    pub pack: String,
    /// `CARGO_PKG_VERSION`.
    pub version: String,
    /// `HIVENGINE_GIT_HASH`.
    pub commit: String,
    /// Full-visit KV width in bits (16 for BF16/F16, 8 for Q8, 32 for F32).
    pub kv_bits: u32,
    /// KV storage format (`"bf16"`, `"f16"`, `"f32"`, `"q8"`): isolates BF16 vs F16 (both 16-bit).
    pub kv_dtype: String,
    /// Activation precision (`"f16"` or `"f32"`): isolates prefix KV written under F16 vs F32 acts.
    pub act_dtype: String,
    /// Active DFlash2 drafter id (from `dflash::Loaded::id`), or `"none"`.
    pub drafter_id: String,
    /// `model_inkling2::ckpt::INKLING_CKPT_SCHEMA`.
    pub ckpt_schema: u32,
}

impl InklingFingerprintParts {
    /// Builds fingerprint parts for the HR-NAX pack at `pack_dir`.
    pub fn new(
        pack_dir: &Path,
        kv_bits: u32,
        kv_dtype: &str,
        act_dtype: &str,
        drafter_id: Option<&str>,
    ) -> io::Result<Self> {
        Ok(Self {
            pack: hex_encode(&pack_digest(pack_dir)?),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            commit: env!("HIVENGINE_GIT_HASH").to_owned(),
            kv_bits,
            kv_dtype: kv_dtype.to_owned(),
            act_dtype: act_dtype.to_owned(),
            drafter_id: drafter_id.unwrap_or("none").to_owned(),
            ckpt_schema: INKLING_CKPT_SCHEMA,
        })
    }

    /// SHA-256 of canonical compact JSON over all parts.
    pub fn fingerprint(&self) -> InklingFingerprint {
        let json = serde_json::to_vec(self).expect("plain fields serialize");
        let mut out = [0u8; 32];
        out.copy_from_slice(&Sha256::digest(&json));
        InklingFingerprint(out)
    }
}

/// Bytes per independently hashed piece of a shard in [`pack_digest`].
pub const PACK_DIGEST_CHUNK: u64 = 256 << 20;

/// Fingerprint of a pack's **weights**, so packs that differ only in tensor bytes (Q1, N0, N1, a
/// re-quantized pack with the same names, shapes and dtypes) never share prefix state.
///
/// SHA-256 over, for every safetensors shard in `safetensors_mmap::Pack::open` order:
/// the SHA-256 of its header (`8 + header_len` bytes), then its content digest = SHA-256 of the
/// concatenated SHA-256s of consecutive [`PACK_DIGEST_CHUNK`]-byte pieces of the whole file
/// (pieces hashed in parallel); and finally the SHA-256 of `config.json`.
pub fn pack_digest(dir: &Path) -> io::Result<[u8; 32]> {
    let pack = safetensors_mmap::Pack::open(dir).map_err(|e| io::Error::other(e.to_string()))?;
    let shards: Vec<(PathBuf, u64)> = pack
        .shards()
        .iter()
        .map(|s| (s.path().to_path_buf(), s.header_len()))
        .collect();
    pack.release_pages();
    let mut h = Sha256::new();
    for (path, header_len) in &shards {
        let mut header = vec![0u8; (8 + header_len) as usize];
        fs::File::open(path)?.read_exact(&mut header)?;
        h.update(Sha256::digest(&header));
        h.update(file_content_digest(path)?);
    }
    h.update(Sha256::digest(fs::read(dir.join("config.json"))?));
    let mut out = [0u8; 32];
    out.copy_from_slice(&h.finalize());
    Ok(out)
}

/// SHA-256 of the SHA-256s of `path`'s consecutive [`PACK_DIGEST_CHUNK`]-byte pieces.
fn file_content_digest(path: &Path) -> io::Result<[u8; 32]> {
    use std::os::unix::fs::FileExt;
    let file = fs::File::open(path)?;
    let len = file.metadata()?.len();
    let pieces = len.div_ceil(PACK_DIGEST_CHUNK).max(1) as usize;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let digests: Mutex<Vec<Option<[u8; 32]>>> = Mutex::new(vec![None; pieces]);
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 8)
        .min(pieces);
    std::thread::scope(|scope| -> io::Result<()> {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| -> io::Result<()> {
                    let mut buf = vec![0u8; 8 << 20];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= pieces {
                            return Ok(());
                        }
                        let start = i as u64 * PACK_DIGEST_CHUNK;
                        let end = (start + PACK_DIGEST_CHUNK).min(len);
                        let mut ph = Sha256::new();
                        let mut off = start;
                        while off < end {
                            let n = ((end - off) as usize).min(buf.len());
                            file.read_exact_at(&mut buf[..n], off)?;
                            ph.update(&buf[..n]);
                            off += n as u64;
                        }
                        let mut d = [0u8; 32];
                        d.copy_from_slice(&ph.finalize());
                        digests.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(d);
                    }
                })
            })
            .collect();
        for w in workers {
            w.join()
                .map_err(|_| io::Error::other("pack digest worker panicked"))??;
        }
        Ok(())
    })?;
    let mut h = Sha256::new();
    for d in digests.into_inner().unwrap_or_else(|e| e.into_inner()) {
        h.update(d.ok_or_else(|| io::Error::other("pack digest piece missing"))?);
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&h.finalize());
    Ok(out)
}

/// Serializable `ImageSpan` stored in `meta.json` to preserve strict `EI-D15` pixel-hash matching.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiskImageSpan {
    pub first: u64,
    pub len: u64,
    /// Hex-encoded 32-byte SHA-256 of decoded image pixels (`None` never matches any request).
    pub hash: Option<String>,
}

impl DiskImageSpan {
    pub fn from_span(s: &ImageSpan) -> Self {
        Self {
            first: s.first,
            len: s.len,
            hash: s.hash.as_ref().map(|h| hex_encode(h)),
        }
    }

    pub fn to_span(&self) -> Option<ImageSpan> {
        let hash = match &self.hash {
            Some(s) => Some(hex_decode_32(s)?),
            None => None,
        };
        Some(ImageSpan {
            first: self.first,
            len: self.len,
            hash,
        })
    }
}

/// Serializes `ck-<pos>.bin`: 32-byte `IKCF` header + target `Ckpt::to_host` bytes + optional
/// DFlash2 `GpuRing::to_host` bytes.
pub fn encode_ckpt_file(pos: u32, ckpt_bytes: &[u8], drafter_bytes: Option<&[u8]>) -> Vec<u8> {
    let flags = if drafter_bytes.is_some() {
        CK_FLAG_HAS_DRAFTER
    } else {
        0
    };
    let d_len = drafter_bytes.map_or(0usize, <[u8]>::len);
    let mut out = Vec::with_capacity(CK_FILE_HEADER_BYTES + ckpt_bytes.len() + d_len);
    out.extend_from_slice(&CK_FILE_MAGIC);
    out.extend_from_slice(&INKLING_CKPT_SCHEMA.to_le_bytes());
    out.extend_from_slice(&pos.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(ckpt_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&(d_len as u64).to_le_bytes());
    out.extend_from_slice(ckpt_bytes);
    if let Some(d) = drafter_bytes {
        out.extend_from_slice(d);
    }
    out
}

/// Validates and splits a `ck-<pos>.bin` payload into `(ckpt_bytes, Option<drafter_bytes>)`.
pub fn decode_ckpt_file(bytes: &[u8], expected_pos: u32) -> Option<(&[u8], Option<&[u8]>)> {
    if bytes.len() < CK_FILE_HEADER_BYTES || bytes[0..4] != CK_FILE_MAGIC {
        return None;
    }
    let schema = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if schema != INKLING_CKPT_SCHEMA {
        return None;
    }
    let pos = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    if pos != expected_pos {
        return None;
    }
    let flags = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    if (flags & !CK_FLAG_HAS_DRAFTER) != 0 {
        return None;
    }
    let has_drafter = (flags & CK_FLAG_HAS_DRAFTER) != 0;
    let ckpt_len = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().ok()?)).ok()?;
    let drafter_len = usize::try_from(u64::from_le_bytes(bytes[24..32].try_into().ok()?)).ok()?;
    if !has_drafter && drafter_len != 0 {
        return None;
    }
    let total = CK_FILE_HEADER_BYTES
        .checked_add(ckpt_len)?
        .checked_add(drafter_len)?;
    if bytes.len() != total {
        return None;
    }
    let ckpt_slice = &bytes[CK_FILE_HEADER_BYTES..CK_FILE_HEADER_BYTES + ckpt_len];
    if model_inkling2::ckpt::host_ckpt_pos(ckpt_slice) != Some(expected_pos) {
        return None;
    }
    let drafter_slice = has_drafter.then(|| &bytes[CK_FILE_HEADER_BYTES + ckpt_len..]);
    Some((ckpt_slice, drafter_slice))
}

/// One listed file in `meta.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileMeta {
    pub name: String,
    pub len: u64,
    pub crc: u32,
}

/// `meta.json` for one Inkling disk prefix cache entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Meta {
    pub schema: u32,
    pub fingerprint: String,
    pub parts: InklingFingerprintParts,
    /// Segment width in tokens (`CKPT_GRID = 8192` in production).
    pub seg_grid: u64,
    /// Token count in `tokens.u32` (= `prefill_len`).
    pub tokens: u64,
    pub prefill_len: u64,
    /// Image spans inside `[0, prefill_len)` with decoded pixel SHA-256 hashes (EI-D15).
    pub image_spans: Vec<DiskImageSpan>,
    /// Positions of listed `ck-<pos>.bin` files, ascending.
    pub checkpoints: Vec<u64>,
    /// `[start, end)` ranges of listed `seg-<start>.bin` files, ascending.
    pub segments: Vec<[u64; 2]>,
    pub files: Vec<FileMeta>,
    /// Nanoseconds since Unix epoch.
    pub created: u64,
    /// Nanoseconds since Unix epoch (updated on restore).
    pub last_used: u64,
    /// CRC-32C of this manifest's compact JSON with `crc = 0`.
    pub crc: u32,
}

impl Meta {
    fn to_bytes(&self) -> Vec<u8> {
        let mut m = self.clone();
        m.crc = 0;
        m.crc = crc(&serde_json::to_vec(&m).expect("plain fields serialize"));
        serde_json::to_vec(&m).expect("plain fields serialize")
    }

    /// Parses and validates canonical bytes, manifest CRC, schema, fingerprint, `seg_grid > 0`,
    /// and every `DiskImageSpan`'s hex hash.
    fn parse(bytes: &[u8], fingerprint: &str) -> Option<(Meta, Vec<ImageSpan>)> {
        let m: Meta = serde_json::from_slice(bytes).ok()?;
        if m.to_bytes() != bytes
            || m.schema != SCHEMA
            || m.fingerprint != fingerprint
            || m.seg_grid == 0
            || m.tokens != m.prefill_len
        {
            return None;
        }
        let spans: Option<Vec<ImageSpan>> =
            m.image_spans.iter().map(DiskImageSpan::to_span).collect();
        Some((m, spans?))
    }

    fn file(&self, name: &str) -> Option<&FileMeta> {
        self.files.iter().find(|f| f.name == name)
    }

    fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.len).sum()
    }

    /// Checkpoints that have `tokens.u32` and every covering segment `[0, c)` listed.
    pub fn usable_checkpoints(&self) -> Vec<u64> {
        if self.file(TOKENS).is_none() || self.seg_grid == 0 {
            return Vec::new();
        }
        let grid = self.seg_grid;
        self.checkpoints
            .iter()
            .copied()
            .filter(|&c| {
                c > 0
                    && c <= self.tokens
                    && (0..c.div_ceil(grid)).all(|k| {
                        let s = k * grid;
                        self.segments
                            .iter()
                            .any(|&[a, b]| a == s && b >= (s + grid).min(c))
                    })
            })
            .collect()
    }
}

/// Kind of one entry file staged to disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    Tokens,
    /// Full-attention KV rows `[start, end)`.
    Seg {
        start: u64,
        end: u64,
    },
    /// Checkpoint at `pos` (`Ckpt::to_host` + optional DFlash2 `GpuRing::to_host`).
    Ck {
        pos: u64,
    },
}

impl FileKind {
    pub fn name(&self) -> String {
        match *self {
            FileKind::Tokens => TOKENS.to_owned(),
            FileKind::Seg { start, .. } => format!("seg-{start}.bin"),
            FileKind::Ck { pos } => format!("ck-{pos}.bin"),
        }
    }
}

fn entry_name(id: u64) -> String {
    format!("e{id:016x}")
}

fn now_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

/// Free bytes of the volume holding a path, injectable for tests.
pub type FreeSpace = Arc<dyn Fn(&Path) -> Option<u64> + Send + Sync>;

/// Wall/monotonic timestamp source in Unix nanoseconds, injectable for tests.
pub type NowNanos = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Injectable options for [`InklingDiskTier::open`].
#[derive(Clone)]
pub struct DiskOpts {
    /// Replaces [`crate::mem::volume_free`].
    pub free_space: Option<FreeSpace>,
    /// Segment width in tokens (default: `CKPT_GRID = 8192`).
    pub seg_grid: u64,
    /// Bounded staging queue cap in bytes (default: `DISK_STAGE_MAX = 512 MiB`).
    pub stage_max: u64,
    /// Free space guard in bytes (default: `DISK_MIN_FREE = 4 GiB`).
    pub min_free: u64,
    /// Minimum prefix length in tokens staged to disk (default: `DISK_MIN_TOKENS = 2048`).
    pub min_tokens: u32,
    /// Maximum entries retained per fingerprint folder (default: `DISK_MAX_ENTRIES = 256`).
    pub max_entries: usize,
    /// Timestamp clock in Unix nanoseconds (default: system clock).
    pub now_nanos: Option<NowNanos>,
}

impl Default for DiskOpts {
    fn default() -> Self {
        Self {
            free_space: None,
            seg_grid: u64::from(CKPT_GRID),
            stage_max: DISK_STAGE_MAX,
            min_free: DISK_MIN_FREE,
            min_tokens: DISK_MIN_TOKENS,
            max_entries: DISK_MAX_ENTRIES,
            now_nanos: None,
        }
    }
}

/// Why the disk tier could not open.
#[derive(Debug, Error)]
pub enum DiskError {
    #[error("prefix cache folder is not writable")]
    NotWritable,
}

/// Snapshot of disk tier counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskStats {
    /// Successful disk prefix restores.
    pub hits: u64,
    /// Disk prefix lookups that did not restore from disk.
    pub misses: u64,
    /// Checkpoints written and committed to `meta.json`.
    pub saved: u64,
    /// Prompt tokens restored from disk.
    pub restored_tokens: u64,
    /// Entries deleted for CRC mismatch, truncation, bad schema, or unreadable manifest.
    pub corrupt: u64,
    /// Entries evicted by budget, max entries, or superseding.
    pub evicted: u64,
    /// Individual files written and committed.
    pub files_written: u64,
    /// Files dropped (budget, low space, tier disabled, or entry gone).
    pub files_dropped: u64,
    /// Files skipped because free volume space would fall under `min_free`.
    pub low_space: u64,
    /// Write errors encountered (first error disables the tier until restart).
    pub write_errors: u64,
}

#[derive(Default)]
struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    saved: AtomicU64,
    restored_tokens: AtomicU64,
    corrupt: AtomicU64,
    evicted: AtomicU64,
    files_written: AtomicU64,
    files_dropped: AtomicU64,
    low_space: AtomicU64,
    write_errors: AtomicU64,
}

impl Counters {
    fn snapshot(&self) -> DiskStats {
        let g = |a: &AtomicU64| a.load(Ordering::SeqCst);
        DiskStats {
            hits: g(&self.hits),
            misses: g(&self.misses),
            saved: g(&self.saved),
            restored_tokens: g(&self.restored_tokens),
            corrupt: g(&self.corrupt),
            evicted: g(&self.evicted),
            files_written: g(&self.files_written),
            files_dropped: g(&self.files_dropped),
            low_space: g(&self.low_space),
            write_errors: g(&self.write_errors),
        }
    }
}

fn bump(a: &AtomicU64) {
    a.fetch_add(1, Ordering::SeqCst);
}

#[derive(Clone, Debug)]
struct Entry {
    meta: Meta,
    spans: Vec<ImageSpan>,
    head: Vec<u32>,
}

#[derive(Default)]
struct Index {
    entries: BTreeMap<u64, Entry>,
    queued: u64,
    sent: u64,
    done: u64,
    pinned: Option<u64>,
    refused: BTreeSet<u64>,
}

struct Shared {
    index: Mutex<Index>,
    idle: Condvar,
    disabled: AtomicBool,
    counters: Counters,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Index> {
        self.index.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Summary of one listed disk entry (for diagnostics and tests).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryInfo {
    pub id: u64,
    pub dir: PathBuf,
    pub prefill_len: u64,
    pub image_spans: Vec<ImageSpan>,
    pub checkpoints: Vec<u64>,
    pub usable: Vec<u64>,
    pub files: Vec<String>,
    pub bytes: u64,
    pub last_used: u64,
}

enum Msg {
    File {
        entry: u64,
        /// `Some((prefill_len, spans))` on an entry's first file (`tokens.u32`).
        new: Option<(u64, Vec<ImageSpan>)>,
        kind: FileKind,
        bytes: Vec<u8>,
    },
    Finish {
        entry: u64,
    },
    Delete {
        entry: u64,
    },
    Touch {
        entry: u64,
    },
}

struct Job {
    slot: usize,
    entry: u64,
    tokens: Vec<u32>,
    spans: Vec<ImageSpan>,
    checkpoints: Vec<u64>,
    todo: VecDeque<FileKind>,
    started: bool,
}

/// Parts handed to a restore sink in order: every covering full-KV segment `[start, end)` below
/// `pos`, followed by the validated checkpoint (`ckpt_bytes`, optional `drafter_bytes`).
pub enum RestorePart<'a> {
    Seg {
        start: u64,
        end: u64,
        upto: u64,
        bytes: &'a [u8],
    },
    Ck {
        pos: u32,
        ckpt_bytes: &'a [u8],
        drafter_bytes: Option<&'a [u8]>,
    },
}

/// Outcome of [`InklingDiskTier::restore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Restored {
    Ok,
    /// Integrity/schema check failed: entry was deleted and `corrupt` incremented.
    Damaged,
    /// Sink refused (e.g., exceeds `--ctx-size`), tier disabled, or entry absent: not deleted.
    Failed,
}

/// Self-contained Inkling disk prefix cache tier (engine-thread handle + background writer thread).
pub struct InklingDiskTier {
    root: PathBuf,
    budget: u64,
    seg_grid: u64,
    stage_max: u64,
    min_tokens: u32,
    max_entries: usize,
    clock: NowNanos,
    fingerprint: InklingFingerprint,
    shared: Arc<Shared>,
    tx: Option<mpsc::Sender<Msg>>,
    writer: Option<JoinHandle<()>>,
    jobs: VecDeque<Job>,
    next_id: u64,
}

fn make_dir_0700(dir: &Path) -> io::Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
}

/// Verify `dir` can be created (mode `0700`) and written to (create + remove a `0600` probe file).
pub fn probe_writable(dir: &Path) -> Result<(), DiskError> {
    make_dir_0700(dir).map_err(|_| DiskError::NotWritable)?;
    let probe = dir.join(format!(".probe-{}", std::process::id()));
    let _ = fs::remove_file(&probe);
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&probe)
        .map_err(|_| DiskError::NotWritable)?;
    fs::remove_file(&probe).map_err(|_| DiskError::NotWritable)?;
    Ok(())
}

/// Atomically writes `bytes` to `dir/name` (mode `0600`): `.name.tmp` -> `write_all` -> `sync_all`
/// -> `rename` -> dir `sync_all`.
fn write_atomic(dir: &Path, name: &str, bytes: &[u8]) -> io::Result<()> {
    let tmp = dir.join(format!(".{name}.tmp"));
    let r = (|| {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, dir.join(name))?;
        fs::File::open(dir)?.sync_all()
    })();
    if r.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    r
}

fn read_checked(dir: &Path, f: &FileMeta) -> Option<Vec<u8>> {
    let bytes = fs::read(dir.join(&f.name)).ok()?;
    (bytes.len() as u64 == f.len && crc(&bytes) == f.crc).then_some(bytes)
}

fn ids_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn common_prefix_ids(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn apply_span_bounds(mut n: usize, a_spans: &[ImageSpan], b_spans: &[ImageSpan]) -> usize {
    let same = |a: &ImageSpan, b: &ImageSpan| a.hash.is_some() && a == b;
    for (mine, theirs) in [(a_spans, b_spans), (b_spans, a_spans)] {
        for s in mine {
            if s.first < n as u64 && !theirs.iter().any(|t| same(s, t)) {
                n = s.first as usize;
            }
        }
    }
    n
}

/// Common prefix length of `(a_ids, a_spans)` and `(b_ids, b_spans)` obeying `EI-D15`:
/// image spans match only with identical `(first, len)` and equal known SHA-256 pixel hash.
pub fn common_prefix_with_spans(
    a_ids: &[u32],
    a_spans: &[ImageSpan],
    b_ids: &[u32],
    b_spans: &[ImageSpan],
) -> usize {
    let n = common_prefix_ids(a_ids, b_ids);
    apply_span_bounds(n, a_spans, b_spans)
}

fn spans_match_upto(a: &[ImageSpan], b: &[ImageSpan], limit: u64) -> bool {
    let same = |x: &ImageSpan, y: &ImageSpan| x.hash.is_some() && x == y;
    let a_in: Vec<&ImageSpan> = a.iter().filter(|s| s.first < limit).collect();
    let b_in: Vec<&ImageSpan> = b.iter().filter(|s| s.first < limit).collect();
    a_in.len() == b_in.len()
        && a_in.iter().all(|s| b_in.iter().any(|t| same(s, t)))
        && b_in.iter().all(|s| a_in.iter().any(|t| same(s, t)))
}

impl InklingDiskTier {
    /// Opens (creating mode `0700`) `<base_dir>/<fingerprint>` with byte budget `budget`, scans
    /// existing manifests (deleting corrupt/truncated/unreadable entries), and starts the writer thread.
    pub fn open(
        base_dir: &Path,
        budget: u64,
        parts: InklingFingerprintParts,
        opts: DiskOpts,
    ) -> Result<Self, DiskError> {
        let seg_grid = opts.seg_grid.max(1);
        let stage_max = opts.stage_max.max(1);
        let max_entries = opts.max_entries.max(1);
        let clock: NowNanos = opts
            .now_nanos
            .unwrap_or_else(|| Arc::new(now_nanos) as NowNanos);
        let fingerprint = parts.fingerprint();
        make_dir_0700(base_dir).map_err(|_| DiskError::NotWritable)?;
        let root = base_dir.join(fingerprint.hex());
        probe_writable(&root)?;

        let shared = Arc::new(Shared {
            index: Mutex::new(Index::default()),
            idle: Condvar::new(),
            disabled: AtomicBool::new(false),
            counters: Counters::default(),
        });
        let entries = scan(&root, &fingerprint.hex(), &shared.counters);
        shared.lock().entries = entries;

        let (tx, rx) = mpsc::channel();
        let w = Writer {
            root: root.clone(),
            budget,
            seg_grid,
            min_free: opts.min_free,
            max_entries,
            clock: Arc::clone(&clock),
            parts,
            fingerprint: fingerprint.hex(),
            free: opts
                .free_space
                .unwrap_or_else(|| Arc::new(crate::mem::volume_free) as FreeSpace),
            shared: Arc::clone(&shared),
            pending: BTreeMap::new(),
            closed: Vec::new(),
        };
        let on_panic = Arc::clone(&shared);
        let writer = std::thread::Builder::new()
            .name("hivengine-inkling-disk".into())
            .spawn(move || {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.run(rx))).is_err() {
                    on_panic.disabled.store(true, Ordering::SeqCst);
                    let mut g = on_panic.lock();
                    g.queued = 0;
                    g.done = g.sent;
                    drop(g);
                    on_panic.idle.notify_all();
                }
            })
            .map_err(|_| DiskError::NotWritable)?;

        Ok(Self {
            root,
            budget,
            seg_grid,
            stage_max,
            min_tokens: opts.min_tokens,
            max_entries,
            clock,
            fingerprint,
            shared,
            tx: Some(tx),
            writer: Some(writer),
            jobs: VecDeque::new(),
            next_id: now_nanos() ^ (u64::from(std::process::id()) << 32),
        })
    }

    /// Builder override for the minimum prefix length (tokens) staged to disk.
    pub fn with_min_tokens(mut self, min_tokens: u32) -> Self {
        self.min_tokens = min_tokens;
        self
    }

    /// Updates the minimum prefix length (tokens) staged to disk.
    pub fn set_min_tokens(&mut self, min_tokens: u32) {
        self.min_tokens = min_tokens;
    }

    /// Configured minimum prefix length (tokens) required to stage an entry to disk.
    pub fn min_tokens(&self) -> u32 {
        self.min_tokens
    }

    /// Configured maximum number of entries retained per fingerprint folder.
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    pub fn seg_grid(&self) -> u64 {
        self.seg_grid
    }

    pub fn stage_max(&self) -> u64 {
        self.stage_max
    }

    pub fn fingerprint(&self) -> InklingFingerprint {
        self.fingerprint
    }

    pub fn stats(&self) -> DiskStats {
        self.shared.counters.snapshot()
    }

    /// Thread-safe live reader for `Metrics` (lock-free atomic counter snapshot).
    pub fn stats_reader(&self) -> Arc<dyn Fn() -> DiskStats + Send + Sync> {
        let shared = Arc::clone(&self.shared);
        Arc::new(move || shared.counters.snapshot())
    }

    /// Records a disk prefix lookup miss (when RAM won or disk had no matching valid entry).
    pub fn record_miss(&self) {
        bump(&self.shared.counters.misses);
    }

    pub fn disabled(&self) -> bool {
        self.shared.disabled.load(Ordering::SeqCst)
    }

    pub fn queued(&self) -> u64 {
        self.shared.lock().queued
    }

    /// Total bytes across all listed entries currently on disk.
    pub fn total_bytes(&self) -> u64 {
        self.shared
            .lock()
            .entries
            .values()
            .map(|e| e.meta.bytes())
            .sum()
    }

    /// Listed entries, ascending by id.
    pub fn entries(&self) -> Vec<EntryInfo> {
        self.shared
            .lock()
            .entries
            .iter()
            .map(|(&id, e)| EntryInfo {
                id,
                dir: self.root.join(entry_name(id)),
                prefill_len: e.meta.prefill_len,
                image_spans: e.spans.clone(),
                checkpoints: e.meta.checkpoints.clone(),
                usable: e.meta.usable_checkpoints(),
                files: e.meta.files.iter().map(|f| f.name.clone()).collect(),
                bytes: e.meta.bytes(),
                last_used: e.meta.last_used,
            })
            .collect()
    }

    /// Blocks until the writer thread has processed every message sent so far.
    pub fn sync(&self) {
        let mut g = self.shared.lock();
        while g.done < g.sent {
            g = self.shared.idle.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn send(&self, m: Msg) {
        let Some(tx) = &self.tx else { return };
        let bytes = match &m {
            Msg::File { bytes, .. } => bytes.len() as u64,
            _ => 0,
        };
        {
            let mut g = self.shared.lock();
            g.sent += 1;
            g.queued += bytes;
        }
        if tx.send(m).is_err() {
            let mut g = self.shared.lock();
            g.done += 1;
            g.queued = g.queued.saturating_sub(bytes);
        }
    }

    fn delete_corrupt(&self, entry: u64) {
        let gone = self.shared.lock().entries.remove(&entry).is_some();
        if gone {
            bump(&self.shared.counters.corrupt);
            self.send(Msg::Delete { entry });
        }
    }

    fn entry_tokens(&self, entry: u64) -> Option<Vec<u32>> {
        let meta = self.shared.lock().entries.get(&entry)?.meta.clone();
        let f = meta.file(TOKENS)?;
        match read_checked(&self.root.join(entry_name(entry)), f) {
            Some(b) if b.len() as u64 == meta.tokens * 4 => Some(ids_of(&b)),
            _ => {
                self.delete_corrupt(entry);
                None
            }
        }
    }

    /// Best disk entry `(entry_id, reach)` for `(prompt, spans)`: the highest usable checkpoint
    /// strictly below `prompt.len()` matching token IDs and `EI-D15` image spans (most recently
    /// used on ties). Returns `None` while disabled or if nothing matches.
    pub fn best(&self, prompt: &[u32], spans: &[ImageSpan]) -> Option<(u64, u64)> {
        if self.disabled() || prompt.len() <= 1 {
            return None;
        }
        let cands: Vec<(u64, Meta, Vec<ImageSpan>, Vec<u32>)> = {
            let g = self.shared.lock();
            g.entries
                .iter()
                .filter(|(id, _)| !g.refused.contains(id))
                .map(|(&id, e)| (id, e.meta.clone(), e.spans.clone(), e.head.clone()))
                .collect()
        };
        let mut best: Option<(u64, u64, u64)> = None; // (reach, last_used, id)
        for (id, meta, entry_spans, head) in cands {
            let cks = meta.usable_checkpoints();
            let Some(&top) = cks.last() else { continue };
            let cut = (prompt.len() as u64)
                .saturating_sub(1)
                .min(meta.prefill_len);
            let head_cp = common_prefix_ids(prompt, &head);
            let raw_bound = if head_cp < head.len() {
                (head_cp as u64).min(cut)
            } else {
                cut
            };
            let span_bound = apply_span_bounds(raw_bound as usize, &entry_spans, spans) as u64;
            if !cks.iter().any(|&c| c <= span_bound)
                || best.is_some_and(|b| b.0 > top.min(span_bound))
            {
                continue;
            }
            let u = if head_cp < head.len() {
                span_bound
            } else {
                match self.entry_tokens(id) {
                    Some(t) => {
                        let cp = common_prefix_with_spans(&t, &entry_spans, prompt, spans) as u64;
                        cp.min(cut)
                    }
                    None => continue,
                }
            };
            let Some(r) = cks.iter().copied().filter(|&c| c <= u).max() else {
                continue;
            };
            if best.is_none_or(|b| (r, meta.last_used) > (b.0, b.1)) {
                best = Some((r, meta.last_used, id));
            }
        }
        best.map(|(r, _, id)| (id, r))
    }

    /// Restores `entry` up to checkpoint `pos` for `(prompt, spans)`: verifies `tokens.u32` CRC +
    /// token/image-span match, every covering `seg-*.bin` CRC, and `ck-<pos>.bin` CRC + envelope +
    /// `host_ckpt_pos`, handing each part to `sink`. Any integrity failure deletes the entry and
    /// returns [`Restored::Damaged`].
    pub fn restore(
        &self,
        entry: u64,
        pos: u64,
        prompt: &[u32],
        spans: &[ImageSpan],
        mut sink: impl FnMut(RestorePart<'_>) -> Result<(), String>,
    ) -> Restored {
        if self.disabled() {
            return Restored::Failed;
        }
        let (meta, entry_spans) = {
            let mut g = self.shared.lock();
            let Some(e) = g.entries.get(&entry) else {
                return Restored::Failed;
            };
            let pair = (e.meta.clone(), e.spans.clone());
            g.pinned = Some(entry);
            pair
        };
        let mut refused = false;
        let mut checked = |p: RestorePart<'_>| {
            let r = sink(p);
            refused |= r.is_err();
            r
        };
        let r = self.restore_pinned(entry, &meta, &entry_spans, pos, prompt, spans, &mut checked);
        {
            let mut g = self.shared.lock();
            g.pinned = None;
            if r == Restored::Failed && refused {
                g.refused.insert(entry);
            }
        }
        match r {
            Restored::Ok => {
                bump(&self.shared.counters.hits);
                self.shared
                    .counters
                    .restored_tokens
                    .fetch_add(pos, Ordering::SeqCst);
                let now = (self.clock)();
                if let Some(e) = self.shared.lock().entries.get_mut(&entry) {
                    e.meta.last_used = now;
                }
                self.send(Msg::Touch { entry });
            }
            Restored::Damaged => self.delete_corrupt(entry),
            Restored::Failed => {}
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_pinned(
        &self,
        entry: u64,
        meta: &Meta,
        entry_spans: &[ImageSpan],
        pos: u64,
        prompt: &[u32],
        spans: &[ImageSpan],
        sink: &mut impl FnMut(RestorePart<'_>) -> Result<(), String>,
    ) -> Restored {
        let Ok(pos_u32) = u32::try_from(pos) else {
            return Restored::Failed;
        };
        let dir = self.root.join(entry_name(entry));
        if !meta.usable_checkpoints().contains(&pos) || prompt.len() as u64 <= pos {
            return Restored::Failed;
        }
        let Some(tokens_bytes) = meta.file(TOKENS).and_then(|f| read_checked(&dir, f)) else {
            return Restored::Damaged;
        };
        if tokens_bytes.len() as u64 != meta.tokens * 4 {
            return Restored::Damaged;
        }
        let entry_ids = ids_of(&tokens_bytes);
        if (common_prefix_with_spans(&entry_ids, entry_spans, prompt, spans) as u64) < pos {
            return Restored::Failed;
        }
        let grid = meta.seg_grid;
        for k in 0..pos.div_ceil(grid) {
            let start = k * grid;
            let Some(&[_, end]) = meta.segments.iter().find(|s| s[0] == start) else {
                return Restored::Damaged;
            };
            let name = FileKind::Seg { start, end }.name();
            let Some(bytes) = meta.file(&name).and_then(|f| read_checked(&dir, f)) else {
                return Restored::Damaged;
            };
            if sink(RestorePart::Seg {
                start,
                end,
                upto: pos,
                bytes: &bytes,
            })
            .is_err()
            {
                return Restored::Failed;
            }
        }
        let ck_name = FileKind::Ck { pos }.name();
        let Some(ck_bytes) = meta.file(&ck_name).and_then(|f| read_checked(&dir, f)) else {
            return Restored::Damaged;
        };
        let Some((ckpt_bytes, drafter_bytes)) = decode_ckpt_file(&ck_bytes, pos_u32) else {
            return Restored::Damaged;
        };
        match sink(RestorePart::Ck {
            pos: pos_u32,
            ckpt_bytes,
            drafter_bytes,
        }) {
            Ok(()) => Restored::Ok,
            Err(_) => Restored::Failed,
        }
    }

    /// Plans non-blocking idle staging for `slot`: `tokens.u32`, then ascending covering segments
    /// before each checkpoint, up to `DISK_MAX_CKPTS_PER_ENTRY` checkpoints. Replaces any prior job
    /// for `slot`.
    pub fn plan_stage(
        &mut self,
        slot: usize,
        tokens: &[u32],
        spans: &[ImageSpan],
        checkpoints: &[u64],
    ) {
        self.drop_stage(slot);
        if self.disabled() || tokens.len() < self.min_tokens as usize {
            return;
        }
        let mut cks: Vec<u64> = checkpoints
            .iter()
            .copied()
            .filter(|&c| c > 0 && c <= tokens.len() as u64)
            .collect();
        cks.sort_unstable();
        cks.dedup();
        if cks.len() > DISK_MAX_CKPTS_PER_ENTRY {
            cks.drain(..cks.len() - DISK_MAX_CKPTS_PER_ENTRY);
        }
        let Some(&top) = cks.last() else { return };
        let grid = self.seg_grid;
        let mut todo = VecDeque::from([FileKind::Tokens]);
        let mut next = 0u64;
        for &c in &cks {
            while next < c {
                todo.push_back(FileKind::Seg {
                    start: next,
                    end: (next + grid).min(top),
                });
                next += grid;
            }
            todo.push_back(FileKind::Ck { pos: c });
        }
        let kept_spans: Vec<ImageSpan> = spans
            .iter()
            .filter(|s| s.first < tokens.len() as u64)
            .cloned()
            .collect();
        self.next_id = self.next_id.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.jobs.push_back(Job {
            slot,
            entry: self.next_id,
            tokens: tokens.to_vec(),
            spans: kept_spans,
            checkpoints: cks,
            todo,
            started: false,
        });
    }

    /// Cancels any unstaged files for `slot`; files already handed to the writer stay a valid entry.
    pub fn drop_stage(&mut self, slot: usize) {
        let mut dropped = Vec::new();
        self.jobs.retain(|j| {
            if j.slot == slot {
                dropped.push((j.entry, j.started));
                false
            } else {
                true
            }
        });
        for (entry, started) in dropped {
            if started {
                self.send(Msg::Finish { entry });
            }
        }
    }

    fn already_listed(&self, job: &Job) -> bool {
        struct ListedCand {
            id: u64,
            cks: Vec<u64>,
            spans: Vec<ImageSpan>,
            head: Vec<u32>,
        }
        let top = *job.checkpoints.last().expect("job has checkpoint") as usize;
        let cands: Vec<ListedCand> = self
            .shared
            .lock()
            .entries
            .iter()
            .map(|(&id, e)| ListedCand {
                id,
                cks: e.meta.usable_checkpoints(),
                spans: e.spans.clone(),
                head: e.head.clone(),
            })
            .collect();
        cands.into_iter().any(|c| {
            job.checkpoints.iter().all(|ck| c.cks.contains(ck))
                && spans_match_upto(&job.spans, &c.spans, top as u64)
                && common_prefix_ids(&job.tokens, &c.head) >= c.head.len().min(top)
                && self
                    .entry_tokens(c.id)
                    .is_some_and(|t| t.len() >= top && t[..top] == job.tokens[..top])
        })
    }

    /// Next file to stage: `(slot, kind)`, or `None` when nothing remains.
    pub fn next_stage(&mut self) -> Option<(usize, FileKind)> {
        if self.disabled() {
            self.jobs.clear();
            return None;
        }
        loop {
            let job = self.jobs.front()?;
            if !job.started && self.already_listed(job) {
                self.jobs.pop_front();
                continue;
            }
            match job.todo.front() {
                Some(&k) => return Some((job.slot, k)),
                None => {
                    let j = self.jobs.pop_front().expect("front");
                    if j.started {
                        self.send(Msg::Finish { entry: j.entry });
                    }
                }
            }
        }
    }

    pub fn tokens_bytes(&self) -> Vec<u8> {
        self.jobs
            .front()
            .map(|j| j.tokens.iter().flat_map(|t| t.to_le_bytes()).collect())
            .unwrap_or_default()
    }

    /// Hands the front job's next file to the writer thread.
    pub fn submit(&mut self, bytes: Vec<u8>) {
        let Some(job) = self.jobs.front_mut() else {
            return;
        };
        let Some(kind) = job.todo.pop_front() else {
            return;
        };
        let new = (!job.started).then(|| (job.tokens.len() as u64, job.spans.clone()));
        job.started = true;
        let entry = job.entry;
        let finished = job.todo.is_empty();
        self.send(Msg::File {
            entry,
            new,
            kind,
            bytes,
        });
        if finished {
            self.jobs.pop_front();
            self.send(Msg::Finish { entry });
        }
    }

    /// Skips the front job's next file (if `Tokens` is skipped, the whole job is dropped).
    pub fn skip(&mut self) {
        let Some(job) = self.jobs.front_mut() else {
            return;
        };
        if job.todo.pop_front() == Some(FileKind::Tokens) {
            self.jobs.pop_front();
        } else if job.todo.is_empty() {
            let j = self.jobs.pop_front().expect("front");
            if j.started {
                self.send(Msg::Finish { entry: j.entry });
            }
        }
    }

    pub fn pending_slots(&self) -> Vec<usize> {
        self.jobs.iter().map(|j| j.slot).collect()
    }
}

impl Drop for InklingDiskTier {
    fn drop(&mut self) {
        self.jobs.clear();
        self.tx = None;
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

/// Scans `root` at startup: validates every manifest, file length, and `tokens.u32` length;
/// removes corrupt entries (incrementing `corrupt`) and unlisted/temp files.
fn scan(root: &Path, fingerprint: &str, counters: &Counters) -> BTreeMap<u64, Entry> {
    let mut out = BTreeMap::new();
    let Ok(rd) = fs::read_dir(root) else {
        return out;
    };
    for d in rd.flatten() {
        let name = d.file_name().to_string_lossy().into_owned();
        let path = d.path();
        let id = name
            .strip_prefix('e')
            .filter(|h| h.len() == 16)
            .and_then(|h| u64::from_str_radix(h, 16).ok());
        let Some(id) = id else {
            let _ = fs::remove_file(&path);
            continue;
        };
        let entry = (|| {
            let (meta, spans) = Meta::parse(&fs::read(path.join(META)).ok()?, fingerprint)?;
            for f in &meta.files {
                if fs::metadata(path.join(&f.name)).ok()?.len() != f.len {
                    return None;
                }
            }
            let tokens = fs::read(path.join(TOKENS)).ok()?;
            if tokens.len() as u64 != meta.tokens * 4 {
                return None;
            }
            let head = ids_of(&tokens[..tokens.len().min(HEAD * 4)]);
            Some(Entry { meta, spans, head })
        })();
        match entry {
            Some(e) => {
                if let Ok(files) = fs::read_dir(&path) {
                    for f in files.flatten() {
                        let n = f.file_name().to_string_lossy().into_owned();
                        if n != META && e.meta.file(&n).is_none() {
                            let _ = fs::remove_file(f.path());
                        }
                    }
                }
                out.insert(id, e);
            }
            None => {
                let _ = fs::remove_dir_all(&path);
                bump(&counters.corrupt);
            }
        }
    }
    out
}

struct PendingEntry {
    entry: Entry,
    tokens: Vec<u32>,
}

struct Writer {
    root: PathBuf,
    budget: u64,
    seg_grid: u64,
    min_free: u64,
    max_entries: usize,
    clock: NowNanos,
    parts: InklingFingerprintParts,
    fingerprint: String,
    free: FreeSpace,
    shared: Arc<Shared>,
    pending: BTreeMap<u64, PendingEntry>,
    closed: Vec<u64>,
}

impl Writer {
    fn run(mut self, rx: mpsc::Receiver<Msg>) {
        while let Ok(m) = rx.recv() {
            let bytes = match &m {
                Msg::File { bytes, .. } => bytes.len() as u64,
                _ => 0,
            };
            self.handle(m);
            let mut g = self.shared.lock();
            g.done += 1;
            g.queued = g.queued.saturating_sub(bytes);
            drop(g);
            self.shared.idle.notify_all();
        }
        for entry in self.pending.into_keys() {
            let _ = fs::remove_dir_all(self.root.join(entry_name(entry)));
        }
    }

    fn off(&self) -> bool {
        self.shared.disabled.load(Ordering::SeqCst)
    }

    fn fail(&self, what: &str, e: &io::Error) {
        bump(&self.shared.counters.write_errors);
        if !self.shared.disabled.swap(true, Ordering::SeqCst) {
            eprintln!(
                "hivengine: prefix disk tier disabled until restart: {what} failed under {} ({})",
                self.root.display(),
                e.kind()
            );
        }
    }

    fn handle(&mut self, m: Msg) {
        match m {
            Msg::File {
                entry,
                new,
                kind,
                bytes,
            } => {
                if !self.file(entry, new, kind, &bytes) {
                    bump(&self.shared.counters.files_dropped);
                    if !self.closed.contains(&entry) {
                        self.closed.push(entry);
                    }
                }
            }
            Msg::Finish { entry } => {
                self.finish(entry);
                self.closed.retain(|&e| e != entry);
            }
            Msg::Delete { entry } => {
                self.shared.lock().entries.remove(&entry);
                self.pending.remove(&entry);
                self.closed.retain(|&e| e != entry);
                let _ = fs::remove_dir_all(self.root.join(entry_name(entry)));
            }
            Msg::Touch { entry } => {
                if self.off() {
                    return;
                }
                let meta = self
                    .shared
                    .lock()
                    .entries
                    .get(&entry)
                    .map(|e| e.meta.clone());
                if let Some(meta) = meta
                    && let Err(e) =
                        write_atomic(&self.root.join(entry_name(entry)), META, &meta.to_bytes())
                {
                    self.fail("a manifest write", &e);
                }
            }
        }
    }

    fn evict(&mut self, entry: u64) {
        self.shared.lock().entries.remove(&entry);
        let _ = fs::remove_dir_all(self.root.join(entry_name(entry)));
        bump(&self.shared.counters.evicted);
    }

    fn file(
        &mut self,
        entry: u64,
        new: Option<(u64, Vec<ImageSpan>)>,
        kind: FileKind,
        bytes: &[u8],
    ) -> bool {
        if self.off() || self.closed.contains(&entry) {
            return false;
        }
        let is_pending = self.pending.contains_key(&entry);
        if new.is_none() && !is_pending {
            return false;
        }
        let len = bytes.len() as u64;
        if (self.free)(&self.root).is_none_or(|f| f < len.saturating_add(self.min_free)) {
            bump(&self.shared.counters.low_space);
            return false;
        }
        if new.is_some() {
            loop {
                let now = (self.clock)();
                let victim = {
                    let g = self.shared.lock();
                    if g.entries.len() + self.pending.len() < self.max_entries {
                        break;
                    }
                    eviction_victim(&g, entry, now)
                };
                match victim {
                    Some(v) => self.evict(v),
                    None => return false,
                }
            }
        }
        if let FileKind::Ck { .. } = kind {
            let n = self
                .pending
                .get(&entry)
                .map_or(0, |p| p.entry.meta.checkpoints.len());
            if n >= DISK_MAX_CKPTS_PER_ENTRY {
                return false;
            }
        }
        // Budget enforcement: evict lowest depth-weighted other entries first, then oldest grid
        // checkpoints of this one.
        loop {
            let now = (self.clock)();
            let (committed_total, victim) = {
                let g = self.shared.lock();
                let total: u64 = g.entries.values().map(|e| e.meta.bytes()).sum();
                (total, eviction_victim(&g, entry, now))
            };
            let pending_total: u64 = self.pending.values().map(|p| p.entry.meta.bytes()).sum();
            if committed_total
                .saturating_add(pending_total)
                .saturating_add(len)
                <= self.budget
            {
                break;
            }
            if let Some(v) = victim {
                self.evict(v);
                continue;
            }
            if !self.drop_oldest_grid_ckpt(entry) {
                return false;
            }
        }
        let dir = self.root.join(entry_name(entry));
        if let Some((prefill_len, spans)) = new {
            if let Err(e) = make_dir_0700(&dir) {
                self.fail("an entry folder", &e);
                return false;
            }
            let now = (self.clock)();
            let disk_spans: Vec<DiskImageSpan> =
                spans.iter().map(DiskImageSpan::from_span).collect();
            let meta = Meta {
                schema: SCHEMA,
                fingerprint: self.fingerprint.clone(),
                parts: self.parts.clone(),
                seg_grid: self.seg_grid,
                tokens: prefill_len,
                prefill_len,
                image_spans: disk_spans,
                checkpoints: Vec::new(),
                segments: Vec::new(),
                files: Vec::new(),
                created: now,
                last_used: now,
                crc: 0,
            };
            self.pending.insert(
                entry,
                PendingEntry {
                    entry: Entry {
                        meta,
                        spans,
                        head: ids_of(&bytes[..bytes.len().min(HEAD * 4)]),
                    },
                    tokens: ids_of(bytes),
                },
            );
        }
        let name = kind.name();
        if let Err(e) = write_atomic(&dir, &name, bytes) {
            self.fail("a file write", &e);
            self.pending.remove(&entry);
            let _ = fs::remove_dir_all(&dir);
            return false;
        }
        let Some(p) = self.pending.get_mut(&entry) else {
            return false;
        };
        let m = &mut p.entry.meta;
        m.files.retain(|f| f.name != name);
        m.files.push(FileMeta {
            name,
            len,
            crc: crc(bytes),
        });
        match kind {
            FileKind::Tokens => {}
            FileKind::Seg { start, end } => {
                m.segments.retain(|s| s[0] != start);
                m.segments.push([start, end]);
                m.segments.sort_unstable();
            }
            FileKind::Ck { pos } => {
                m.checkpoints.retain(|&c| c != pos);
                m.checkpoints.push(pos);
                m.checkpoints.sort_unstable();
            }
        }
        bump(&self.shared.counters.files_written);
        true
    }

    fn drop_oldest_grid_ckpt(&mut self, entry: u64) -> bool {
        let Some(p) = self.pending.get_mut(&entry) else {
            return false;
        };
        let grid = p.entry.meta.seg_grid;
        let Some(&pos) = p
            .entry
            .meta
            .checkpoints
            .iter()
            .find(|&&c| c.is_multiple_of(grid))
        else {
            return false;
        };
        let name = FileKind::Ck { pos }.name();
        p.entry.meta.checkpoints.retain(|&c| c != pos);
        p.entry.meta.files.retain(|f| f.name != name);
        let dir = self.root.join(entry_name(entry));
        let _ = fs::remove_file(dir.join(name));
        true
    }

    /// Commits `entry` atomically once all staged files for the batch have landed:
    /// writes `meta.json`, updates `shared.entries` (removing superseded entries), and only THEN
    /// increments `saved` (`prefix_disk_saved_total`). Entries with zero usable checkpoints are
    /// discarded cleanly.
    fn finish(&mut self, entry: u64) {
        let Some(p) = self.pending.remove(&entry) else {
            return;
        };
        let dir = self.root.join(entry_name(entry));
        if self.off() {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let my_cks = p.entry.meta.usable_checkpoints();
        if my_cks.is_empty() {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        if let Err(e) = write_atomic(&dir, META, &p.entry.meta.to_bytes()) {
            self.fail("a manifest write", &e);
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let others: Vec<(u64, Meta, Vec<ImageSpan>)> = {
            let g = self.shared.lock();
            g.entries
                .iter()
                .filter(|&(&id, _)| id != entry && g.pinned != Some(id))
                .map(|(&id, e)| (id, e.meta.clone(), e.spans.clone()))
                .collect()
        };
        let mut superseded = Vec::new();
        for (id, meta, their_spans) in others {
            let cks = meta.usable_checkpoints();
            let Some(&top) = cks.last() else { continue };
            if !cks.iter().all(|c| my_cks.contains(c))
                || (p.tokens.len() as u64) < top
                || !spans_match_upto(&p.entry.spans, &their_spans, top)
            {
                continue;
            }
            let other_dir = self.root.join(entry_name(id));
            let same = meta
                .file(TOKENS)
                .and_then(|f| read_checked(&other_dir, f))
                .is_some_and(|b| {
                    b.len() as u64 >= top * 4
                        && ids_of(&b[..top as usize * 4]) == p.tokens[..top as usize]
                });
            if same {
                superseded.push(id);
            }
        }
        let mut actually_evicted = Vec::with_capacity(superseded.len());
        {
            let mut g = self.shared.lock();
            for id in superseded {
                if g.pinned != Some(id) && g.entries.remove(&id).is_some() {
                    actually_evicted.push(id);
                }
            }
            g.entries.insert(entry, p.entry);
        }
        self.shared
            .counters
            .saved
            .fetch_add(my_cks.len() as u64, Ordering::SeqCst);
        for id in actually_evicted {
            let _ = fs::remove_dir_all(self.root.join(entry_name(id)));
            bump(&self.shared.counters.evicted);
        }
    }
}

fn eviction_victim(g: &Index, keep: u64, now_ns: u64) -> Option<u64> {
    g.entries
        .iter()
        .filter(|&(&id, _)| id != keep && g.pinned != Some(id))
        .min_by_key(|(id, e)| {
            let age_secs = now_ns.saturating_sub(e.meta.last_used) / 1_000_000_000;
            let score = disk_eviction_score(e.meta.prefill_len, age_secs);
            (score, e.meta.last_used, e.meta.prefill_len, **id)
        })
        .map(|(&id, _)| id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One shard with one `U8 [n]` tensor `w` filled with `fill`, plus `config.json`.
    fn write_one_tensor_pack(dir: &Path, n: usize, fill: u8) {
        let header =
            format!("{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{n}],\"data_offsets\":[0,{n}]}}}}");
        let mut h = header.into_bytes();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&h);
        bytes.extend(std::iter::repeat_n(fill, n));
        fs::write(dir.join("model.safetensors"), bytes).unwrap();
        fs::write(dir.join("config.json"), b"{}").unwrap();
    }

    #[test]
    fn pack_digest_covers_weight_bytes() {
        let (a, b, c) = (
            tempfile::tempdir().unwrap(),
            tempfile::tempdir().unwrap(),
            tempfile::tempdir().unwrap(),
        );
        write_one_tensor_pack(a.path(), 4096, 1);
        write_one_tensor_pack(b.path(), 4096, 1);
        write_one_tensor_pack(c.path(), 4096, 2); // same header, different weights
        let (da, db, dc) = (
            pack_digest(a.path()).unwrap(),
            pack_digest(b.path()).unwrap(),
            pack_digest(c.path()).unwrap(),
        );
        assert_eq!(da, db);
        assert_ne!(da, dc, "weights differ, headers equal: digest must differ");

        // One flipped weight byte (the last one) changes the digest too.
        let path = a.path().join("model.safetensors");
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x80;
        fs::write(&path, &bytes).unwrap();
        assert_ne!(pack_digest(a.path()).unwrap(), db);
    }

    fn test_parts(kv_bits: u32, drafter_id: &str) -> InklingFingerprintParts {
        let kv_dtype = match kv_bits {
            8 => "q8",
            32 => "f32",
            _ => "bf16",
        };
        InklingFingerprintParts {
            pack: "aa".repeat(32),
            version: "0.5.0".into(),
            commit: "abc1234".into(),
            kv_bits,
            kv_dtype: kv_dtype.into(),
            act_dtype: "f16".into(),
            drafter_id: drafter_id.into(),
            ckpt_schema: INKLING_CKPT_SCHEMA,
        }
    }

    fn fake_ckpt(pos: u32, fill: u8) -> Vec<u8> {
        let payload = vec![fill; 16];
        let mut out = Vec::with_capacity(28 + payload.len());
        out.extend_from_slice(b"IKCK");
        out.extend_from_slice(&INKLING_CKPT_SCHEMA.to_le_bytes());
        out.extend_from_slice(&pos.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn stage_entry(
        tier: &mut InklingDiskTier,
        slot: usize,
        tokens: &[u32],
        spans: &[ImageSpan],
        cks: &[u64],
        seg_fill: u8,
        drafter: Option<&[u8]>,
    ) {
        tier.plan_stage(slot, tokens, spans, cks);
        while let Some((_, kind)) = tier.next_stage() {
            let bytes = match kind {
                FileKind::Tokens => tier.tokens_bytes(),
                FileKind::Seg { start, end } => vec![seg_fill; ((end - start) * 8) as usize],
                FileKind::Ck { pos } => {
                    encode_ckpt_file(pos as u32, &fake_ckpt(pos as u32, seg_fill), drafter)
                }
            };
            tier.submit(bytes);
        }
        tier.sync();
    }

    #[test]
    fn crc_folder_and_fingerprint_isolation() {
        assert_eq!(crc(b"123456789"), 0xE306_9283);
        assert_eq!(
            default_folder(Path::new("/h")),
            PathBuf::from("/h/.hivengine/prefix/v1-inkling")
        );
        let base = test_parts(16, "none").fingerprint();
        assert_ne!(test_parts(8, "none").fingerprint(), base, "kv_bits differs");
        assert_ne!(
            test_parts(32, "none").fingerprint(),
            base,
            "kv_bits=32 differs"
        );
        let mut f16_kv = test_parts(16, "none");
        f16_kv.kv_dtype = "f16".into();
        assert_ne!(
            f16_kv.fingerprint(),
            base,
            "kv_dtype=f16 differs from bf16 even when both are 16-bit"
        );
        let mut f32_act = test_parts(16, "none");
        f32_act.act_dtype = "f32".into();
        assert_ne!(f32_act.fingerprint(), base, "act_dtype differs");
        assert_ne!(
            test_parts(16, "1a2b3c4d").fingerprint(),
            base,
            "drafter_id differs"
        );
        let mut p = test_parts(16, "none");
        p.ckpt_schema = 2;
        assert_ne!(p.fingerprint(), base, "schema differs");
        let mut p = test_parts(16, "none");
        p.pack = "bb".repeat(32);
        assert_ne!(p.fingerprint(), base, "pack differs");
    }

    #[test]
    fn permissions_0700_0600_and_corrupt_auto_evict() {
        let base = tempfile::tempdir().unwrap();
        let opts = DiskOpts {
            free_space: Some(Arc::new(|_| Some(100 << 30))),
            seg_grid: 8,
            min_tokens: 0,
            ..DiskOpts::default()
        };
        let parts = test_parts(16, "none");
        let mut tier =
            InklingDiskTier::open(base.path(), 1 << 20, parts.clone(), opts.clone()).unwrap();
        let prompt: Vec<u32> = (1..=16).collect();
        stage_entry(&mut tier, 0, &prompt, &[], &[8, 16], 0x5A, None);

        // Verify 0700 on fingerprint dir & entry dir, 0600 on every file.
        let root_mode = fs::metadata(tier.root()).unwrap().permissions().mode() & 0o777;
        assert_eq!(root_mode, 0o700);
        let entries = tier.entries();
        assert_eq!(entries.len(), 1);
        let ed = &entries[0].dir;
        assert_eq!(
            fs::metadata(ed).unwrap().permissions().mode() & 0o777,
            0o700
        );
        for name in [
            "meta.json",
            "tokens.u32",
            "seg-0.bin",
            "ck-8.bin",
            "ck-16.bin",
        ] {
            let m = fs::metadata(ed.join(name)).unwrap().permissions().mode() & 0o777;
            assert_eq!(m, 0o600, "{name} mode {m:o}");
        }
        assert_eq!(tier.stats().saved, 2);

        // Corrupt seg-0.bin: restore must detect CRC mismatch, delete entry, bump corrupt, no panic.
        let seg_path = ed.join("seg-0.bin");
        let mut seg_bytes = fs::read(&seg_path).unwrap();
        seg_bytes[0] ^= 0xFF;
        fs::write(&seg_path, &seg_bytes).unwrap();

        let ext: Vec<u32> = (1..=20).collect();
        let (eid, pos) = tier.best(&ext, &[]).unwrap();
        assert_eq!(pos, 16);
        let res = tier.restore(eid, pos, &ext, &[], |_| Ok(()));
        assert_eq!(res, Restored::Damaged);
        tier.sync();
        assert_eq!(tier.stats().corrupt, 1);
        assert!(tier.entries().is_empty());
        assert!(!ed.exists(), "corrupt entry folder must be deleted");

        // Re-stage, corrupt ck-16.bin, verify auto-evict too.
        stage_entry(&mut tier, 0, &prompt, &[], &[8, 16], 0x33, None);
        let ed2 = tier.entries()[0].dir.clone();
        let ck_path = ed2.join("ck-16.bin");
        let mut ck_bytes = fs::read(&ck_path).unwrap();
        let last = ck_bytes.len() - 1;
        ck_bytes[last] ^= 0x01;
        fs::write(&ck_path, &ck_bytes).unwrap();
        let (eid2, pos2) = tier.best(&ext, &[]).unwrap();
        assert_eq!(
            tier.restore(eid2, pos2, &ext, &[], |_| Ok(())),
            Restored::Damaged
        );
        tier.sync();
        assert_eq!(tier.stats().corrupt, 2);
        assert!(tier.entries().is_empty());

        // Reopen with foreign fingerprint -> isolated empty folder.
        drop(tier);
        let foreign =
            InklingDiskTier::open(base.path(), 1 << 20, test_parts(8, "none"), opts).unwrap();
        assert!(foreign.entries().is_empty());
    }

    #[test]
    fn byte_budget_lru_eviction_and_low_space_guard() {
        let base = tempfile::tempdir().unwrap();
        let opts = DiskOpts {
            free_space: Some(Arc::new(|_| Some(100 << 30))),
            seg_grid: 8,
            min_tokens: 0,
            ..DiskOpts::default()
        };
        // Each 8-token entry: tokens(32) + seg-0(64) + ck-8(32+28+16=76) = 172 bytes.
        // Budget 360 bytes holds 2 entries, forcing eviction on the 3rd!
        let mut tier =
            InklingDiskTier::open(base.path(), 360, test_parts(16, "none"), opts).unwrap();
        let p1: Vec<u32> = (10..18).collect();
        let p2: Vec<u32> = (20..28).collect();
        let p3: Vec<u32> = (30..38).collect();

        stage_entry(&mut tier, 0, &p1, &[], &[8], 1, None);
        std::thread::sleep(std::time::Duration::from_millis(2));
        stage_entry(&mut tier, 0, &p2, &[], &[8], 2, None);
        assert_eq!(tier.entries().len(), 2);

        // Touch p1 via restore so p2 becomes least-recently-used!
        let mut p1_ext = p1.clone();
        p1_ext.push(999);
        let (id1, pos1) = tier.best(&p1_ext, &[]).unwrap();
        assert_eq!(
            tier.restore(id1, pos1, &p1_ext, &[], |_| Ok(())),
            Restored::Ok
        );
        tier.sync();
        assert_eq!(tier.stats().hits, 1);
        assert_eq!(tier.stats().restored_tokens, 8);

        // Adding p3 must evict p2 (LRU) and keep p1 + p3!
        stage_entry(&mut tier, 0, &p3, &[], &[8], 3, None);
        assert_eq!(tier.entries().len(), 2);
        assert!(tier.stats().evicted >= 1);
        assert!(tier.best(&p1_ext, &[]).is_some(), "recently used p1 kept");
        let mut p2_ext = p2.clone();
        p2_ext.push(999);
        assert!(tier.best(&p2_ext, &[]).is_none(), "LRU p2 evicted");

        // Low-space guard blocks writes cleanly without disabling the tier.
        let base2 = tempfile::tempdir().unwrap();
        let low_opts = DiskOpts {
            free_space: Some(Arc::new(|_| Some(DISK_MIN_FREE - 1))),
            seg_grid: 8,
            min_tokens: 0,
            ..DiskOpts::default()
        };
        let mut low_tier =
            InklingDiskTier::open(base2.path(), 1 << 20, test_parts(16, "none"), low_opts).unwrap();
        stage_entry(&mut low_tier, 0, &p1, &[], &[8], 1, None);
        assert!(!low_tier.disabled());
        assert!(low_tier.stats().low_space >= 1);
        assert!(low_tier.entries().is_empty());
    }

    #[test]
    fn ei_d15_image_span_matching_on_disk() {
        let base = tempfile::tempdir().unwrap();
        let opts = DiskOpts {
            free_space: Some(Arc::new(|_| Some(100 << 30))),
            seg_grid: 8,
            min_tokens: 0,
            ..DiskOpts::default()
        };
        let mut tier =
            InklingDiskTier::open(base.path(), 1 << 20, test_parts(16, "none"), opts).unwrap();
        let prompt: Vec<u32> = (1..=16).collect();
        let span_a = ImageSpan {
            first: 2,
            len: 4,
            hash: Some([0xAA; 32]),
        };
        let span_b = ImageSpan {
            first: 2,
            len: 4,
            hash: Some([0xBB; 32]),
        };
        stage_entry(
            &mut tier,
            0,
            &prompt,
            std::slice::from_ref(&span_a),
            &[8, 16],
            7,
            None,
        );

        let mut ext = prompt.clone();
        ext.push(99);
        // Same pixel hash -> hits at 16.
        assert_eq!(
            tier.best(&ext, std::slice::from_ref(&span_a)).map(|x| x.1),
            Some(16)
        );
        // Different pixel hash with identical token IDs -> misses completely (first=2 < min ckpt 8)!
        assert_eq!(tier.best(&ext, std::slice::from_ref(&span_b)), None);
        // No image -> misses completely!
        assert_eq!(tier.best(&ext, &[]), None);
    }

    #[test]
    fn saved_and_visibility_wait_for_full_batch_and_meta() {
        let base = tempfile::tempdir().unwrap();
        let opts = DiskOpts {
            free_space: Some(Arc::new(|_| Some(100 << 30))),
            seg_grid: 8,
            min_tokens: 0,
            ..DiskOpts::default()
        };
        let mut tier =
            InklingDiskTier::open(base.path(), 1 << 20, test_parts(8, "none"), opts).unwrap();
        let prompt: Vec<u32> = (1..=24).collect();
        let mut ext = prompt.clone();
        ext.push(999);

        tier.plan_stage(0, &prompt, &[], &[8, 16, 24]);
        let mut steps = 0usize;
        while let Some((_, kind)) = tier.next_stage() {
            let bytes = match kind {
                FileKind::Tokens => tier.tokens_bytes(),
                FileKind::Seg { start, end } => vec![0x42; ((end - start) * 8) as usize],
                FileKind::Ck { pos } => {
                    encode_ckpt_file(pos as u32, &fake_ckpt(pos as u32, 0x42), None)
                }
            };
            let is_last = matches!(kind, FileKind::Ck { pos: 24 });
            tier.submit(bytes);
            steps += 1;
            if !is_last {
                tier.sync();
                assert_eq!(
                    tier.stats().saved,
                    0,
                    "step {steps} ({kind:?}): saved must not increment mid-batch"
                );
                assert!(
                    tier.entries().is_empty(),
                    "step {steps} ({kind:?}): partial entry must not be visible"
                );
                assert_eq!(
                    tier.best(&ext, &[]),
                    None,
                    "step {steps} ({kind:?}): best() must not see partial entry"
                );
            } else {
                // Spin-wait on `saved > 0` WITHOUT calling `sync()` or sleeping: the exact instant
                // `saved` increments, all checkpoints and `meta.json` must already be persisted and
                // restorable!
                let reader = tier.stats_reader();
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while reader().saved == 0 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out waiting for saved > 0"
                    );
                    std::hint::spin_loop();
                }
                assert_eq!(tier.stats().saved, 3);
                let (eid, reach) = tier.best(&ext, &[]).expect("entry immediately visible");
                assert_eq!(reach, 24);
                let mut seen_ck = false;
                let res = tier.restore(eid, reach, &ext, &[], |part| {
                    if let RestorePart::Ck { pos, .. } = part {
                        assert_eq!(pos, 24);
                        seen_ck = true;
                    }
                    Ok(())
                });
                assert_eq!(res, Restored::Ok);
                assert!(seen_ck);
            }
        }
        assert_eq!(steps, 7);

        // Partial job aborted before any checkpoint lands leaves zero partial dirs or entries.
        let prompt2: Vec<u32> = (101..=116).collect();
        tier.plan_stage(0, &prompt2, &[], &[8, 16]);
        let (_, k0) = tier.next_stage().unwrap();
        assert_eq!(k0, FileKind::Tokens);
        tier.submit(tier.tokens_bytes());
        let (_, k1) = tier.next_stage().unwrap();
        assert_eq!(k1, FileKind::Seg { start: 0, end: 8 });
        tier.submit(vec![0x11; 64]);
        tier.drop_stage(0);
        tier.sync();
        assert_eq!(tier.entries().len(), 1);
        assert_eq!(tier.stats().saved, 3);
        let dir_count = fs::read_dir(tier.root()).unwrap().count();
        assert_eq!(dir_count, 1, "checkpoint-less partial dir must be removed");
    }

    #[test]
    fn disk_min_tokens_gate_and_depth_weighted_eviction_score() {
        assert_eq!(DISK_MIN_TOKENS, 2048);
        assert_eq!(DISK_MAX_ENTRIES, 256);

        // Deep session vs short burst: 422K idle 10s >> 3K idle 1s; 122K idle 60s >> 3K idle 1s.
        assert_eq!(disk_eviction_score(422_000, 10), 422_000);
        assert_eq!(disk_eviction_score(122_000, 60), 122_000);
        assert_eq!(disk_eviction_score(3_000, 1), 3_000);
        assert!(disk_eviction_score(122_000, 60) > disk_eviction_score(3_000, 1));

        // Stale deep entry yields gracefully to a fresh deep entry after long age.
        assert_eq!(disk_eviction_score(122_000, 3_600), 122_000 / 13);
        assert!(disk_eviction_score(122_000, 3_600) < disk_eviction_score(50_000, 1));
        assert_eq!(disk_eviction_score(422_000, u64::MAX), 0);

        // Default tier skips < DISK_MIN_TOKENS cleanly (zero entry dirs, saved == 0).
        let base = tempfile::tempdir().unwrap();
        let opts = DiskOpts {
            free_space: Some(Arc::new(|_| Some(100 << 30))),
            seg_grid: 2048,
            ..DiskOpts::default()
        };
        let mut tier =
            InklingDiskTier::open(base.path(), 64 << 20, test_parts(8, "none"), opts).unwrap();
        assert_eq!(tier.min_tokens(), DISK_MIN_TOKENS);
        assert_eq!(tier.max_entries(), DISK_MAX_ENTRIES);

        let short: Vec<u32> = (1..=2047).collect();
        stage_entry(&mut tier, 0, &short, &[], &[2047], 1, None);
        assert_eq!(tier.stats().saved, 0);
        assert!(tier.entries().is_empty());
        assert_eq!(fs::read_dir(tier.root()).unwrap().count(), 0);

        // Exact threshold (2048 tokens) stages cleanly.
        let at_min: Vec<u32> = (1..=2048).collect();
        stage_entry(&mut tier, 0, &at_min, &[], &[2048], 2, None);
        assert_eq!(tier.stats().saved, 1);
        assert_eq!(tier.entries().len(), 1);
        assert_eq!(tier.entries()[0].prefill_len, 2048);
    }
}
