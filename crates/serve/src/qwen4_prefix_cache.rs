//! Hybrid DeltaNet + PLE + QSA prefix caching for `Qwen4Core` (`PL-1f`, clean-room Rust, zero `unsafe`).
//!
//! Two-tier architecture:
//! - **Tier 1 (default on, `0 B` extra GPU VRAM):**
//!   - In-slot exact-tip continuation (`0 B` copied, `0.00 ms`) & in-slot QSA KV reuse on rewind
//!     (only `~63.11 MiB` recurrent state + `~10 MiB` drafter ring restored).
//!   - Shared host-RAM LRU checkpoint pool ([`Qwen4RamPool`], default `2 GiB` cap) storing
//!     content-addressed `Arc`-shared QSA KV + indexer segments (`seg_grid = 2048` tokens,
//!     `~10.78 KiB/tok` Q8) paired with fixed-size recurrent snapshots (`63.11 MiB` DeltaNet `S` +
//!     `conv_state` + PLE `hash`/`conv_state` + QSA indexer tail) and optional DFlash2 `GpuRing`
//!     tails (`10 MiB`). Sharing immutable full-grid KV segments via `Arc` avoids duplicating KV
//!     across checkpoints on the same conversation.
//! - **Tier 2 (opt-in via `--prefix-cache-disk`):**
//!   - Persistent atomic CRC-32C disk cache ([`Qwen4DiskTier`]) under
//!     `$HOME/.hivengine/prefix/v1-qwen4/<fingerprint>/e<16 hex>/`, reusing the security,
//!     integrity, depth-weighted eviction, and metrics invariants of [`crate::inkling_prefix_disk`]:
//!     - `meta.json` (schema 1, `Qwen4FingerprintParts`, per-file length + CRC-32C, written last)
//!     - `tokens.u32` (little-endian prompt token IDs)
//!     - `seg-<start>.bin` (`Q4KV` QSA KV + compressed MQA indexer `k_groups` rows `[start, end)`)
//!     - `ck-<pos>.bin` (`Q4CF` envelope holding `Q4RC` recurrent state + optional `DFRG` drafter ring)

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::thread::JoinHandle;

use model_qwen4::{KvDtype as Qwen4KvDtype, QWEN4_CKPT_SCHEMA, host_recurrent_pos};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use crate::inkling_prefix_disk::{
    DISK_MAX_CKPTS_PER_ENTRY, DISK_MAX_ENTRIES, DISK_MIN_FREE, DISK_STAGE_MAX, DiskError,
    DiskStats, FileKind, FreeSpace, NowNanos, crc, disk_eviction_score, pack_digest,
    probe_writable,
};

/// Default prefill checkpoint grid in tokens for Qwen4 (`2,048` tokens, matching `QWEN4_CORE_CHUNK`).
pub const QWEN4_PREFIX_GRID: u32 = 2048;

/// Default host-RAM LRU checkpoint pool budget (`2 GiB`; lazily allocated, `0 B` GPU VRAM).
pub const DEFAULT_RAM_BUDGET_BYTES: u64 = 2 << 30;

/// Default maximum checkpoint entries retained in the host-RAM LRU pool.
pub const DEFAULT_MAX_RAM_CHECKPOINTS: usize = 32;

/// Minimum prefix length (tokens) before pinning an anchor boundary checkpoint by default.
pub const DEFAULT_MIN_ANCHOR_TOKENS: u32 = 256;

/// Default minimum prefix length (tokens) staged to the Qwen4 disk prefix cache tier.
pub const QWEN4_DISK_MIN_TOKENS: u32 = 2048;

/// `meta.json` schema version for Qwen4 disk cache entries.
pub const DISK_SCHEMA: u32 = 1;

/// Leading token IDs cached in RAM per disk/RAM entry for O(1) mismatch rejection.
const HEAD: usize = 64;

const TOKENS_FILE: &str = "tokens.u32";
const META_FILE: &str = "meta.json";

const CK_FILE_MAGIC: [u8; 4] = *b"Q4CF";
const CK_FILE_HEADER_BYTES: usize = 32;
const CK_FLAG_HAS_DRAFTER: u32 = 1;

/// Full-file hash threshold for external PLE files (`64 MiB`). Larger files (e.g., 39.3 GiB BF16
/// or 19.65 GiB Q8 PLE) fingerprint via safetensors header + size + 3 × 1 MiB data samples so boot
/// stays instantaneous (`< 5 ms`).
const PLE_FULL_HASH_LIMIT: u64 = 64 << 20;
const PLE_SAMPLE_BYTES: usize = 1 << 20;

/// Default Qwen4 disk prefix cache folder under `home`: `$HOME/.hivengine/prefix/v1-qwen4`.
pub fn default_folder(home: &Path) -> PathBuf {
    home.join(".hivengine").join("prefix").join("v1-qwen4")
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

fn now_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

fn entry_name(id: u64) -> String {
    format!("e{id:016x}")
}

fn make_dir_0700(dir: &Path) -> io::Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
}

/// Crash-safe atomic write (`0600`, temp file + `f.sync_all()` + rename + dir `sync_all()`)
/// for permanent Tier 2 disk cache entries under `e<16 hex>/`.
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

/// Atomic rename without `fsync` (`0600`, temp file + `write_all` + rename) for ephemeral
/// `.staging-s<slot>/ck-<pos>.bin` scratch files written on the engine thread during `prefill`.
/// These files are never persisted across restarts (cleaned by `scan()` on startup and `Drop` on
/// shutdown) and are CRC-32C verified on every read; skipping `sync_all()` avoids APFS flush
/// stalls during prefill while permanent `e<16 hex>/` entries keep full [`write_atomic`] durability.
fn write_staged_atomic(dir: &Path, name: &str, bytes: &[u8]) -> io::Result<()> {
    let tmp = dir.join(format!(".{name}.tmp"));
    let r = (|| {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(bytes)?;
        drop(f);
        fs::rename(&tmp, dir.join(name))
    })();
    if r.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    r
}

fn ids_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

// ---------------------------------------------------------------------------
// Image Spans & Exact Token+Media Prefix Matching (EI-D15)
// ---------------------------------------------------------------------------

/// One image placeholder span inside a Qwen4 prompt, carrying its decoded pixel SHA-256 (`EI-D15`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4ImageSpan {
    pub first: u64,
    pub len: u64,
    pub hash: Option<[u8; 32]>,
}

/// Serializable representation of [`Qwen4ImageSpan`] stored in `meta.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen4DiskImageSpan {
    pub first: u64,
    pub len: u64,
    pub hash: Option<String>,
}

impl Qwen4DiskImageSpan {
    pub fn from_span(s: &Qwen4ImageSpan) -> Self {
        Self {
            first: s.first,
            len: s.len,
            hash: s.hash.as_ref().map(|h| hex_encode(h)),
        }
    }

    pub fn to_span(&self) -> Option<Qwen4ImageSpan> {
        let hash = match &self.hash {
            Some(s) => Some(hex_decode_32(s)?),
            None => None,
        };
        Some(Qwen4ImageSpan {
            first: self.first,
            len: self.len,
            hash,
        })
    }
}

fn common_prefix_ids(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn apply_span_bounds(
    mut n: usize,
    a_spans: &[Qwen4ImageSpan],
    b_spans: &[Qwen4ImageSpan],
) -> usize {
    let same = |a: &Qwen4ImageSpan, b: &Qwen4ImageSpan| a.hash.is_some() && a == b;
    for (mine, theirs) in [(a_spans, b_spans), (b_spans, a_spans)] {
        for s in mine {
            if s.first < n as u64 && !theirs.iter().any(|t| same(s, t)) {
                n = s.first as usize;
            }
        }
    }
    n
}

/// Exact common prefix length of `(a_ids, a_spans)` and `(b_ids, b_spans)` obeying `EI-D15`:
/// image spans match ONLY on identical `(first, len)` and equal known SHA-256 pixel hash.
pub fn common_prefix_with_spans(
    a_ids: &[u32],
    a_spans: &[Qwen4ImageSpan],
    b_ids: &[u32],
    b_spans: &[Qwen4ImageSpan],
) -> usize {
    let n = common_prefix_ids(a_ids, b_ids);
    apply_span_bounds(n, a_spans, b_spans)
}

/// Returns `true` when every image span starting before `limit` matches identically on both sides.
pub fn spans_match_upto(a: &[Qwen4ImageSpan], b: &[Qwen4ImageSpan], limit: u64) -> bool {
    let same = |x: &Qwen4ImageSpan, y: &Qwen4ImageSpan| x.hash.is_some() && x == y;
    let a_in: Vec<&Qwen4ImageSpan> = a.iter().filter(|s| s.first < limit).collect();
    let b_in: Vec<&Qwen4ImageSpan> = b.iter().filter(|s| s.first < limit).collect();
    a_in.len() == b_in.len()
        && a_in.iter().all(|s| b_in.iter().any(|t| same(s, t)))
        && b_in.iter().all(|s| a_in.iter().any(|t| same(s, t)))
}

/// Returns `true` if `pos` lands strictly inside any image span (`span.first < pos < span.end`).
pub fn pos_splits_span(pos: u64, spans: &[Qwen4ImageSpan]) -> bool {
    spans
        .iter()
        .any(|s| s.first < pos && pos < s.first.saturating_add(s.len))
}

/// Filters `spans` to those completely inside `[0, limit)`.
pub fn spans_upto(spans: &[Qwen4ImageSpan], limit: u64) -> Vec<Qwen4ImageSpan> {
    spans
        .iter()
        .filter(|s| s.first.saturating_add(s.len) <= limit)
        .cloned()
        .collect()
}

/// Deterministic SHA-256 digest of `(kv_dtype, ids, spans_upto(ids.len()))` used to deduplicate
/// checkpoints and share immutable QSA KV segments across checkpoints on the same prefix.
pub fn prefix_digest(kv_dtype: Qwen4KvDtype, ids: &[u32], spans: &[Qwen4ImageSpan]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"Q4PFXv1");
    h.update([match kv_dtype {
        Qwen4KvDtype::Fp16 => 0u8,
        Qwen4KvDtype::Q8 => 1u8,
    }]);
    h.update((ids.len() as u64).to_le_bytes());
    for &id in ids {
        h.update(id.to_le_bytes());
    }
    let limit = ids.len() as u64;
    let mut active: Vec<&Qwen4ImageSpan> = spans.iter().filter(|s| s.first < limit).collect();
    active.sort_by_key(|s| (s.first, s.len));
    h.update((active.len() as u64).to_le_bytes());
    for s in active {
        h.update(s.first.to_le_bytes());
        h.update(s.len.to_le_bytes());
        match s.hash {
            Some(digest) => {
                h.update([1u8]);
                h.update(digest);
            }
            None => h.update([0u8]),
        }
    }
    h.finalize().into()
}

// ---------------------------------------------------------------------------
// Policy Configuration
// ---------------------------------------------------------------------------

/// Prefix-caching configuration for [`crate::qwen4::Qwen4Core`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4PrefixPolicy {
    /// Master switch for Tier 1 (in-slot + host-RAM LRU) prefix caching (default: `true`).
    pub enabled: bool,
    /// Prefill checkpoint spacing in tokens (default: `2048`; `0` disables grid checkpoints).
    pub grid: u32,
    /// Host-RAM byte cap for the shared LRU checkpoint pool (default: `2 GiB`, `0 B` GPU VRAM).
    pub ram_budget_bytes: u64,
    /// Maximum number of checkpoints kept in the host-RAM LRU pool (default: `32`).
    pub max_checkpoints: usize,
    /// Capture and reuse decoded (generated) tokens across turns (default: `true`; pass
    /// `--no-reuse-decode-prefix` for strict prefill-only X1 invariance).
    pub reuse_decode_prefix: bool,
    /// Multi-token sequence marking the start of the first user turn (e.g. `[<|im_start|>, "user\n"]`),
    /// pinning the entire leading system + tools + instructions block.
    pub anchor_user_pattern: Vec<u32>,
    /// `<|im_end|>` token ID used to optionally pin the end of a large leading system+tools block.
    pub im_end_token: Option<u32>,
    /// Minimum prefix length (tokens) required before pinning an anchor boundary.
    pub min_anchor_tokens: u32,
    /// Optional `(<think>, </think>)` token IDs for mid-decode checkpointing right after thinking.
    pub thinking_tokens: Option<(u32, u32)>,
}

impl Default for Qwen4PrefixPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            grid: QWEN4_PREFIX_GRID,
            ram_budget_bytes: DEFAULT_RAM_BUDGET_BYTES,
            max_checkpoints: DEFAULT_MAX_RAM_CHECKPOINTS,
            reuse_decode_prefix: true,
            anchor_user_pattern: Vec::new(),
            im_end_token: None,
            min_anchor_tokens: DEFAULT_MIN_ANCHOR_TOKENS,
            thinking_tokens: None,
        }
    }
}

impl Qwen4PrefixPolicy {
    /// Prefix caching completely disabled (`cached = 0` on every turn; used for cold baselines).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            grid: 0,
            ram_budget_bytes: 0,
            max_checkpoints: 0,
            reuse_decode_prefix: false,
            anchor_user_pattern: Vec::new(),
            im_end_token: None,
            min_anchor_tokens: DEFAULT_MIN_ANCHOR_TOKENS,
            thinking_tokens: None,
        }
    }

    /// Strict prefill-only prefix caching (`reuse_decode_prefix = false`).
    pub fn strict_prefill_only() -> Self {
        Self {
            reuse_decode_prefix: false,
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Tier 1: Shared Host-RAM LRU Checkpoint Pool (0 B extra GPU VRAM)
// ---------------------------------------------------------------------------

/// Content-addressed key for an immutable serialized QSA KV + indexer segment `[start..end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KvSegKey {
    pub prefix_hash_at_end: [u8; 32],
    pub start: u32,
    pub end: u32,
}

/// Immutable host-RAM QSA KV + compressed indexer segment covering `[start..end)`.
#[derive(Clone, Debug)]
pub struct KvSegEntry {
    pub key: KvSegKey,
    pub start: u32,
    pub end: u32,
    pub bytes: Vec<u8>,
}

/// One complete restorable Qwen4 checkpoint stored in host RAM (`0 B` GPU VRAM).
#[derive(Clone, Debug)]
pub struct Qwen4RamCheckpoint {
    pub id: u64,
    pub pos: u32,
    pub rope_pos: u32,
    pub tokens: Vec<u32>,
    pub head: Vec<u32>,
    pub spans: Vec<Qwen4ImageSpan>,
    pub prefix_hash: [u8; 32],
    pub recurrent_bytes: Vec<u8>,
    pub drafter_ring_bytes: Option<Vec<u8>>,
    /// Contiguous partition of `[0..pos)` into shared full-grid segments + optional tail segment.
    pub kv_segments: Vec<Arc<KvSegEntry>>,
    /// `true` iff every token in `[0..pos)` was written by prefill (strict X1 provenance).
    pub from_prefill: bool,
    /// `true` for pinned system+tools / user-boundary anchor checkpoints (evicted after non-pinned).
    pub pinned_anchor: bool,
    pub last_used: u64,
}

impl Qwen4RamCheckpoint {
    /// Non-shared host-RAM bytes owned exclusively by this checkpoint.
    pub fn own_bytes(&self) -> u64 {
        (self.recurrent_bytes.len() as u64)
            .saturating_add(
                self.drafter_ring_bytes
                    .as_ref()
                    .map_or(0, |b| b.len() as u64),
            )
            .saturating_add((self.tokens.len() as u64).saturating_mul(4))
    }
}

/// Inputs for inserting a new checkpoint into [`Qwen4RamPool`].
pub struct NewRamCheckpoint {
    pub pos: u32,
    pub rope_pos: u32,
    pub tokens: Vec<u32>,
    pub spans: Vec<Qwen4ImageSpan>,
    pub prefix_hash: [u8; 32],
    pub recurrent_bytes: Vec<u8>,
    pub drafter_ring_bytes: Option<Vec<u8>>,
    pub kv_segments: Vec<Arc<KvSegEntry>>,
    pub from_prefill: bool,
    pub pinned_anchor: bool,
}

/// Bounded host-RAM LRU checkpoint pool shared across all `Qwen4Core` slots (`0 B` GPU VRAM).
///
/// Immutable QSA KV segments (`seg_grid` tokens) are shared by `Arc` across checkpoints on the same
/// conversation prefix, avoiding `O(N^2)` KV duplication and tracking exact deduplicated byte usage.
pub struct Qwen4RamPool {
    budget_bytes: u64,
    max_checkpoints: usize,
    seg_grid: u32,
    clock: u64,
    next_id: u64,
    checkpoints: BTreeMap<u64, Qwen4RamCheckpoint>,
    by_digest: HashMap<(u32, [u8; 32]), u64>,
    live_segments: HashMap<KvSegKey, Arc<KvSegEntry>>,
    own_bytes_total: u64,
    seg_bytes_total: u64,
    evictions: u64,
}

impl Qwen4RamPool {
    pub fn new(budget_bytes: u64, max_checkpoints: usize, seg_grid: u32) -> Self {
        Self {
            budget_bytes,
            max_checkpoints,
            seg_grid,
            clock: 0,
            next_id: 1,
            checkpoints: BTreeMap::new(),
            by_digest: HashMap::new(),
            live_segments: HashMap::new(),
            own_bytes_total: 0,
            seg_bytes_total: 0,
            evictions: 0,
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn seg_grid(&self) -> u32 {
        self.seg_grid
    }

    /// Exact live host-RAM bytes held across all checkpoints and unique shared KV segments.
    pub fn total_bytes(&self) -> u64 {
        self.own_bytes_total.saturating_add(self.seg_bytes_total)
    }

    pub fn len(&self) -> usize {
        self.checkpoints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.checkpoints.is_empty()
    }

    pub fn live_segment_count(&self) -> usize {
        self.live_segments.len()
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn clear(&mut self) {
        self.checkpoints.clear();
        self.by_digest.clear();
        self.live_segments.clear();
        self.own_bytes_total = 0;
        self.seg_bytes_total = 0;
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    /// Returns an already-cached immutable QSA KV segment if present, avoiding GPU readback.
    pub fn get_segment(&self, key: &KvSegKey) -> Option<Arc<KvSegEntry>> {
        self.live_segments.get(key).cloned()
    }

    /// Inserts or updates a checkpoint, evicting LRU entries (non-pinned before pinned) to stay
    /// strictly within `budget_bytes` and `max_checkpoints`.
    ///
    /// Returns `(Some(id), newly_created)` on success, or `(None, false)` if the pool is disabled
    /// or the single checkpoint exceeds the entire `budget_bytes`.
    pub fn insert(&mut self, mut input: NewRamCheckpoint) -> (Option<u64>, bool) {
        if self.budget_bytes == 0 || self.max_checkpoints == 0 || input.pos == 0 {
            return (None, false);
        }
        let tick = self.next_tick();

        // Deduplicate by exact `(pos, prefix_hash)`.
        if let Some(&existing_id) = self.by_digest.get(&(input.pos, input.prefix_hash))
            && let Some(ck) = self.checkpoints.get_mut(&existing_id)
        {
            ck.last_used = tick;
            ck.pinned_anchor |= input.pinned_anchor;
            ck.from_prefill |= input.from_prefill;
            if ck.drafter_ring_bytes.is_none() && input.drafter_ring_bytes.is_some() {
                let old_own = ck.own_bytes();
                ck.drafter_ring_bytes = input.drafter_ring_bytes.take();
                let new_own = ck.own_bytes();
                self.own_bytes_total = self
                    .own_bytes_total
                    .saturating_sub(old_own)
                    .saturating_add(new_own);
                self.evict_to_budget(Some(existing_id));
            }
            return (Some(existing_id), false);
        }

        // Compute how many bytes this checkpoint needs on its own (own + all its segments).
        let own_bytes = (input.recurrent_bytes.len() as u64)
            .saturating_add(
                input
                    .drafter_ring_bytes
                    .as_ref()
                    .map_or(0, |b| b.len() as u64),
            )
            .saturating_add((input.tokens.len() as u64).saturating_mul(4));
        let mut unique_seg_keys = BTreeSet::new();
        let mut self_seg_bytes = 0u64;
        for seg in &input.kv_segments {
            let k = (seg.key.start, seg.key.end, seg.key.prefix_hash_at_end);
            if unique_seg_keys.insert(k) {
                self_seg_bytes = self_seg_bytes.saturating_add(seg.bytes.len() as u64);
            }
        }
        if own_bytes.saturating_add(self_seg_bytes) > self.budget_bytes {
            return (None, false);
        }

        // Canonicalize segments against `live_segments` so identical segments share one `Arc`.
        let mut canonical_segs = Vec::with_capacity(input.kv_segments.len());
        for seg in input.kv_segments {
            if let Some(existing) = self.live_segments.get(&seg.key) {
                canonical_segs.push(Arc::clone(existing));
            } else {
                self.seg_bytes_total = self.seg_bytes_total.saturating_add(seg.bytes.len() as u64);
                self.live_segments.insert(seg.key, Arc::clone(&seg));
                canonical_segs.push(seg);
            }
        }

        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let head = input.tokens[..input.tokens.len().min(HEAD)].to_vec();
        let ck = Qwen4RamCheckpoint {
            id,
            pos: input.pos,
            rope_pos: input.rope_pos,
            tokens: input.tokens,
            head,
            spans: input.spans,
            prefix_hash: input.prefix_hash,
            recurrent_bytes: input.recurrent_bytes,
            drafter_ring_bytes: input.drafter_ring_bytes,
            kv_segments: canonical_segs,
            from_prefill: input.from_prefill,
            pinned_anchor: input.pinned_anchor,
            last_used: tick,
        };
        self.own_bytes_total = self.own_bytes_total.saturating_add(ck.own_bytes());
        self.by_digest.insert((ck.pos, ck.prefix_hash), id);
        self.checkpoints.insert(id, ck);
        self.evict_to_budget(Some(id));
        (Some(id), true)
    }

    /// Removes checkpoint `id` (if present) and prunes any KV segments no longer referenced.
    pub fn remove(&mut self, id: u64) -> bool {
        let Some(ck) = self.checkpoints.remove(&id) else {
            return false;
        };
        self.by_digest.remove(&(ck.pos, ck.prefix_hash));
        self.own_bytes_total = self.own_bytes_total.saturating_sub(ck.own_bytes());
        let seg_keys: Vec<KvSegKey> = ck.kv_segments.iter().map(|s| s.key).collect();
        drop(ck);
        self.prune_segments(&seg_keys);
        true
    }

    fn prune_segments(&mut self, keys: &[KvSegKey]) {
        for key in keys {
            let unreferenced = self
                .live_segments
                .get(key)
                .is_some_and(|arc| Arc::strong_count(arc) == 1);
            if unreferenced && let Some(seg) = self.live_segments.remove(key) {
                self.seg_bytes_total = self.seg_bytes_total.saturating_sub(seg.bytes.len() as u64);
            }
        }
    }

    fn evict_to_budget(&mut self, keep_id: Option<u64>) {
        while self.total_bytes() > self.budget_bytes
            || self.checkpoints.len() > self.max_checkpoints
        {
            let victim = self
                .checkpoints
                .values()
                .filter(|c| Some(c.id) != keep_id)
                .min_by_key(|c| (c.pinned_anchor, c.last_used, c.pos, c.id))
                .map(|c| c.id);
            let Some(vid) = victim else {
                break;
            };
            if self.remove(vid) {
                self.evictions = self.evictions.saturating_add(1);
            }
        }
    }

    /// Finds the longest matching checkpoint `(id, pos)` strictly below `prompt.len()` and `<= max_ctx`.
    pub fn best_match(
        &self,
        prompt: &[u32],
        spans: &[Qwen4ImageSpan],
        max_ctx: u32,
        allow_decode: bool,
    ) -> Option<(u64, u32)> {
        if prompt.len() <= 1 || self.checkpoints.is_empty() {
            return None;
        }
        let limit = (prompt.len() - 1).min(max_ctx as usize);
        let mut best: Option<(u32, u64, u64)> = None; // (pos, last_used, id)
        for ck in self.checkpoints.values() {
            if !allow_decode && !ck.from_prefill {
                continue;
            }
            if ck.pos == 0 || (ck.pos as usize) > limit {
                continue;
            }
            if best.is_some_and(|(bp, blu, _)| (ck.pos, ck.last_used) <= (bp, blu)) {
                continue;
            }
            if pos_splits_span(u64::from(ck.pos), spans) {
                continue;
            }
            // Fast head prefilter before scanning full token slice.
            if !ck.head.is_empty() && prompt[..ck.head.len()] != ck.head[..] {
                continue;
            }
            let pos_us = ck.pos as usize;
            if ck.tokens.len() != pos_us || prompt[..pos_us] != ck.tokens[..] {
                continue;
            }
            if !spans_match_upto(&ck.spans, spans, u64::from(ck.pos)) {
                continue;
            }
            best = Some((ck.pos, ck.last_used, ck.id));
        }
        best.map(|(pos, _, id)| (id, pos))
    }

    pub fn get(&self, id: u64) -> Option<&Qwen4RamCheckpoint> {
        self.checkpoints.get(&id)
    }

    pub fn touch(&mut self, id: u64) {
        let tick = self.next_tick();
        if let Some(ck) = self.checkpoints.get_mut(&id) {
            ck.last_used = tick;
        }
    }

    /// All checkpoint positions currently matching `(tokens[..limit], spans)` in ascending order.
    pub fn matching_positions(
        &self,
        tokens: &[u32],
        spans: &[Qwen4ImageSpan],
        limit: u32,
        allow_decode: bool,
    ) -> Vec<(u32, u64)> {
        let mut out: Vec<(u32, u64)> = self
            .checkpoints
            .values()
            .filter(|ck| {
                (allow_decode || ck.from_prefill)
                    && ck.pos > 0
                    && ck.pos <= limit
                    && (ck.pos as usize) <= tokens.len()
                    && ck.tokens[..] == tokens[..ck.pos as usize]
                    && spans_match_upto(&ck.spans, spans, u64::from(ck.pos))
            })
            .map(|ck| (ck.pos, ck.id))
            .collect();
        out.sort_unstable_by_key(|&(pos, _)| pos);
        out.dedup_by_key(|x| x.0);
        out
    }

    /// All checkpoint positions stored in the pool, ascending (diagnostics/tests).
    pub fn positions(&self) -> Vec<u32> {
        let mut pos: Vec<u32> = self.checkpoints.values().map(|c| c.pos).collect();
        pos.sort_unstable();
        pos
    }
}

// ---------------------------------------------------------------------------
// Tier 2: Disk Prefix Cache (`--prefix-cache-disk`, CRC-32C + atomic commit)
// ---------------------------------------------------------------------------

/// SHA-256 fingerprint isolating Qwen4 disk cache folders by model weights, PLE table, engine
/// build, KV/activation dtypes, drafter identity, and checkpoint binary schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Qwen4Fingerprint(pub [u8; 32]);

impl Qwen4Fingerprint {
    pub fn hex(&self) -> String {
        hex_encode(&self.0)
    }
}

/// Components hashed into [`Qwen4Fingerprint`] and recorded verbatim in every `meta.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen4FingerprintParts {
    /// Hex SHA-256 of model shards + `config.json` ([`pack_digest`]).
    pub pack: String,
    /// Hex SHA-256 of external `--ple-path` safetensors file ([`ple_digest`]), or `"embedded"`.
    pub ple: String,
    /// `CARGO_PKG_VERSION`.
    pub version: String,
    /// `HIVENGINE_GIT_HASH`.
    pub commit: String,
    /// KV cache dtype (`"q8"` or `"f16"`).
    pub kv_dtype: String,
    /// Activation precision (`"bf16"` or `"f32"`).
    pub act_dtype: String,
    /// Active DFlash2 drafter id, or `"none"`.
    pub drafter_id: String,
    /// `model_qwen4::QWEN4_CKPT_SCHEMA`.
    pub ckpt_schema: u32,
}

impl Qwen4FingerprintParts {
    pub fn new(
        pack_dir: &Path,
        ple_path: Option<&Path>,
        kv_dtype: &str,
        act_dtype: &str,
        drafter_id: Option<&str>,
    ) -> io::Result<Self> {
        let ple = match ple_path {
            Some(p) => hex_encode(&ple_digest(p)?),
            None => "embedded".to_owned(),
        };
        Ok(Self {
            pack: hex_encode(&pack_digest(pack_dir)?),
            ple,
            version: env!("CARGO_PKG_VERSION").to_owned(),
            commit: env!("HIVENGINE_GIT_HASH").to_owned(),
            kv_dtype: kv_dtype.to_owned(),
            act_dtype: act_dtype.to_owned(),
            drafter_id: drafter_id.unwrap_or("none").to_owned(),
            ckpt_schema: QWEN4_CKPT_SCHEMA,
        })
    }

    /// SHA-256 of canonical compact JSON over all parts.
    pub fn fingerprint(&self) -> Qwen4Fingerprint {
        let json = serde_json::to_vec(self).expect("plain fields serialize");
        let mut out = [0u8; 32];
        out.copy_from_slice(&Sha256::digest(&json));
        Qwen4Fingerprint(out)
    }
}

/// Deterministic fingerprint of an external PLE safetensors file (`--ple-path`):
/// - For files `<= 64 MiB` (toy packs & small tables): full SHA-256 of the entire file.
/// - For large files (`> 64 MiB`, e.g., 39.3 GiB BF16 / 19.65 GiB Q8 PLE): SHA-256 of
///   `(file_len, safetensors_header, first 1 MiB, middle 1 MiB, last 1 MiB)` so boot never stalls
///   reading 39 GiB while still isolating BF16 vs Q8 vs re-cooked tables.
pub fn ple_digest(path: &Path) -> io::Result<[u8; 32]> {
    let mut file = fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut h = Sha256::new();
    h.update(b"Q4PLEv1");
    h.update(len.to_le_bytes());
    if len <= PLE_FULL_HASH_LIMIT {
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
    } else {
        let mut hdr_len_bytes = [0u8; 8];
        file.read_exact_at(&mut hdr_len_bytes, 0)?;
        let hdr_len = u64::from_le_bytes(hdr_len_bytes);
        h.update(hdr_len_bytes);
        let capped_hdr = hdr_len.min(16 << 20) as usize;
        if capped_hdr > 0 {
            let mut hdr = vec![0u8; capped_hdr];
            file.read_exact_at(&mut hdr, 8)?;
            h.update(&hdr);
        }
        let mut sample = vec![0u8; PLE_SAMPLE_BYTES];
        let offsets = [
            0u64,
            (len / 2).saturating_sub((PLE_SAMPLE_BYTES / 2) as u64),
            len.saturating_sub(PLE_SAMPLE_BYTES as u64),
        ];
        for off in offsets {
            let n = ((len - off) as usize).min(PLE_SAMPLE_BYTES);
            file.read_exact_at(&mut sample[..n], off)?;
            h.update(&sample[..n]);
        }
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&h.finalize());
    Ok(out)
}

/// Serializes `ck-<pos>.bin`: 32-byte `Q4CF` header + target `Q4RC` recurrent bytes + optional
/// DFlash2 `GpuRing::to_host` (`DFRG`) bytes.
pub fn encode_qwen4_ckpt_file(
    pos: u32,
    recurrent_bytes: &[u8],
    drafter_bytes: Option<&[u8]>,
) -> Vec<u8> {
    let flags = if drafter_bytes.is_some() {
        CK_FLAG_HAS_DRAFTER
    } else {
        0
    };
    let d_len = drafter_bytes.map_or(0usize, <[u8]>::len);
    let mut out = Vec::with_capacity(CK_FILE_HEADER_BYTES + recurrent_bytes.len() + d_len);
    out.extend_from_slice(&CK_FILE_MAGIC);
    out.extend_from_slice(&QWEN4_CKPT_SCHEMA.to_le_bytes());
    out.extend_from_slice(&pos.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(recurrent_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&(d_len as u64).to_le_bytes());
    out.extend_from_slice(recurrent_bytes);
    if let Some(d) = drafter_bytes {
        out.extend_from_slice(d);
    }
    out
}

/// Validates and splits a `ck-<pos>.bin` payload into `(recurrent_bytes, Option<drafter_bytes>)`.
pub fn decode_qwen4_ckpt_file(bytes: &[u8], expected_pos: u32) -> Option<(&[u8], Option<&[u8]>)> {
    if bytes.len() < CK_FILE_HEADER_BYTES || bytes[0..4] != CK_FILE_MAGIC {
        return None;
    }
    let schema = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if schema != QWEN4_CKPT_SCHEMA {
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
    let rec_len = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().ok()?)).ok()?;
    let drafter_len = usize::try_from(u64::from_le_bytes(bytes[24..32].try_into().ok()?)).ok()?;
    if !has_drafter && drafter_len != 0 {
        return None;
    }
    let total = CK_FILE_HEADER_BYTES
        .checked_add(rec_len)?
        .checked_add(drafter_len)?;
    if bytes.len() != total {
        return None;
    }
    let rec_slice = &bytes[CK_FILE_HEADER_BYTES..CK_FILE_HEADER_BYTES + rec_len];
    if host_recurrent_pos(rec_slice) != Some(expected_pos) {
        return None;
    }
    let drafter_slice = has_drafter.then(|| &bytes[CK_FILE_HEADER_BYTES + rec_len..]);
    Some((rec_slice, drafter_slice))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen4FileMeta {
    pub name: String,
    pub len: u64,
    pub crc: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen4DiskMeta {
    pub schema: u32,
    pub fingerprint: String,
    pub parts: Qwen4FingerprintParts,
    pub seg_grid: u64,
    pub tokens: u64,
    pub prefill_len: u64,
    pub image_spans: Vec<Qwen4DiskImageSpan>,
    pub checkpoints: Vec<u64>,
    pub segments: Vec<[u64; 2]>,
    pub files: Vec<Qwen4FileMeta>,
    pub created: u64,
    pub last_used: u64,
    pub crc: u32,
}

impl Qwen4DiskMeta {
    fn to_bytes(&self) -> Vec<u8> {
        let mut m = self.clone();
        m.crc = 0;
        m.crc = crc(&serde_json::to_vec(&m).expect("plain fields serialize"));
        serde_json::to_vec(&m).expect("plain fields serialize")
    }

    fn parse(bytes: &[u8], fingerprint: &str) -> Option<(Self, Vec<Qwen4ImageSpan>)> {
        let m: Self = serde_json::from_slice(bytes).ok()?;
        if m.to_bytes() != bytes
            || m.schema != DISK_SCHEMA
            || m.fingerprint != fingerprint
            || m.seg_grid == 0
            || m.tokens != m.prefill_len
        {
            return None;
        }
        let spans: Option<Vec<Qwen4ImageSpan>> = m
            .image_spans
            .iter()
            .map(Qwen4DiskImageSpan::to_span)
            .collect();
        Some((m, spans?))
    }

    fn file(&self, name: &str) -> Option<&Qwen4FileMeta> {
        self.files.iter().find(|f| f.name == name)
    }

    fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.len).sum()
    }

    pub fn usable_checkpoints(&self) -> Vec<u64> {
        if self.file(TOKENS_FILE).is_none() || self.seg_grid == 0 {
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

fn read_checked(dir: &Path, f: &Qwen4FileMeta) -> Option<Vec<u8>> {
    let bytes = fs::read(dir.join(&f.name)).ok()?;
    (bytes.len() as u64 == f.len && crc(&bytes) == f.crc).then_some(bytes)
}

/// Injectable options for [`Qwen4DiskTier::open`].
#[derive(Clone)]
pub struct Qwen4DiskOpts {
    pub free_space: Option<FreeSpace>,
    pub seg_grid: u64,
    pub stage_max: u64,
    pub min_free: u64,
    pub min_tokens: u32,
    pub max_entries: usize,
    pub now_nanos: Option<NowNanos>,
}

impl Default for Qwen4DiskOpts {
    fn default() -> Self {
        Self {
            free_space: None,
            seg_grid: u64::from(QWEN4_PREFIX_GRID),
            stage_max: DISK_STAGE_MAX,
            min_free: DISK_MIN_FREE,
            min_tokens: QWEN4_DISK_MIN_TOKENS,
            max_entries: DISK_MAX_ENTRIES,
            now_nanos: None,
        }
    }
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
struct DiskEntry {
    meta: Qwen4DiskMeta,
    spans: Vec<Qwen4ImageSpan>,
    head: Vec<u32>,
}

#[derive(Default)]
struct Index {
    entries: BTreeMap<u64, DiskEntry>,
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

/// Summary of one listed Qwen4 disk cache entry (for diagnostics and tests).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4DiskEntryInfo {
    pub id: u64,
    pub dir: PathBuf,
    pub prefill_len: u64,
    pub image_spans: Vec<Qwen4ImageSpan>,
    pub checkpoints: Vec<u64>,
    pub usable: Vec<u64>,
    pub files: Vec<String>,
    pub bytes: u64,
    pub last_used: u64,
}

enum Msg {
    File {
        entry: u64,
        new: Option<(u64, Vec<Qwen4ImageSpan>)>,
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

struct StageJob {
    slot: usize,
    entry: u64,
    tokens: Vec<u32>,
    spans: Vec<Qwen4ImageSpan>,
    checkpoints: Vec<u64>,
    todo: VecDeque<FileKind>,
    started: bool,
}

/// Parts delivered in order during [`Qwen4DiskTier::restore`].
pub enum Qwen4RestorePart<'a> {
    Seg {
        start: u64,
        end: u64,
        upto: u64,
        bytes: &'a [u8],
    },
    Ck {
        pos: u32,
        recurrent_bytes: &'a [u8],
        drafter_bytes: Option<&'a [u8]>,
    },
}

/// Outcome of [`Qwen4DiskTier::restore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4Restored {
    Ok,
    Damaged,
    Failed,
}

/// Lightweight in-memory metadata for a per-slot checkpoint staged directly to disk
/// (`<root>/.staging-s<slot>/ck-<pos>.bin`) when the host-RAM pool is disabled (`ram_budget = 0`).
#[derive(Clone, Debug)]
struct StagedSlotCkpt {
    prefix_hash: [u8; 32],
    from_prefill: bool,
    len: u64,
    crc: u32,
}

/// Persistent CRC-32C disk prefix cache tier for `Qwen4Core` (`--prefix-cache-disk`).
pub struct Qwen4DiskTier {
    root: PathBuf,
    budget: u64,
    seg_grid: u64,
    stage_max: u64,
    min_tokens: u32,
    max_entries: usize,
    clock: NowNanos,
    fingerprint: Qwen4Fingerprint,
    shared: Arc<Shared>,
    tx: Option<mpsc::Sender<Msg>>,
    writer: Option<JoinHandle<()>>,
    jobs: VecDeque<StageJob>,
    staged: BTreeMap<(usize, u32), StagedSlotCkpt>,
    next_id: u64,
}

impl Qwen4DiskTier {
    /// Opens `<base_dir>/<fingerprint>` (mode `0700`), scans existing manifests (deleting corrupt
    /// entries), and spawns the background atomic writer thread.
    pub fn open(
        base_dir: &Path,
        budget: u64,
        parts: Qwen4FingerprintParts,
        opts: Qwen4DiskOpts,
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
            .name("hivengine-qwen4-disk".into())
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
            staged: BTreeMap::new(),
            next_id: now_nanos() ^ (u64::from(std::process::id()) << 32),
        })
    }

    pub fn with_min_tokens(mut self, min_tokens: u32) -> Self {
        self.min_tokens = min_tokens;
        self
    }

    pub fn min_tokens(&self) -> u32 {
        self.min_tokens
    }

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

    pub fn fingerprint(&self) -> Qwen4Fingerprint {
        self.fingerprint
    }

    pub fn stats(&self) -> DiskStats {
        self.shared.counters.snapshot()
    }

    /// Thread-safe live reader compatible with [`crate::metrics::Metrics::attach_prefix_disk`].
    pub fn stats_reader(&self) -> Arc<dyn Fn() -> DiskStats + Send + Sync> {
        let shared = Arc::clone(&self.shared);
        Arc::new(move || shared.counters.snapshot())
    }

    pub fn record_miss(&self) {
        bump(&self.shared.counters.misses);
    }

    pub fn disabled(&self) -> bool {
        self.shared.disabled.load(Ordering::SeqCst)
    }

    pub fn queued(&self) -> u64 {
        self.shared.lock().queued
    }

    pub fn total_bytes(&self) -> u64 {
        self.shared
            .lock()
            .entries
            .values()
            .map(|e| e.meta.bytes())
            .sum()
    }

    pub fn entries(&self) -> Vec<Qwen4DiskEntryInfo> {
        self.shared
            .lock()
            .entries
            .iter()
            .map(|(&id, e)| Qwen4DiskEntryInfo {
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
        let f = meta.file(TOKENS_FILE)?;
        match read_checked(&self.root.join(entry_name(entry)), f) {
            Some(b) if b.len() as u64 == meta.tokens * 4 => Some(ids_of(&b)),
            _ => {
                self.delete_corrupt(entry);
                None
            }
        }
    }

    /// Best disk entry `(entry_id, reach)` strictly below `prompt.len()` matching tokens & spans.
    pub fn best(&self, prompt: &[u32], spans: &[Qwen4ImageSpan]) -> Option<(u64, u64)> {
        if self.disabled() || prompt.len() <= 1 {
            return None;
        }
        let cands: Vec<(u64, Qwen4DiskMeta, Vec<Qwen4ImageSpan>, Vec<u32>)> = {
            let g = self.shared.lock();
            g.entries
                .iter()
                .filter(|(id, _)| !g.refused.contains(id))
                .map(|(&id, e)| (id, e.meta.clone(), e.spans.clone(), e.head.clone()))
                .collect()
        };
        let mut best: Option<(u64, u64, u64)> = None;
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
            let Some(r) = cks
                .iter()
                .copied()
                .filter(|&c| c <= u && !pos_splits_span(c, spans))
                .max()
            else {
                continue;
            };
            if best.is_none_or(|b| (r, meta.last_used) > (b.0, b.1)) {
                best = Some((r, meta.last_used, id));
            }
        }
        best.map(|(r, _, id)| (id, r))
    }

    /// Verifies CRC-32C + exact tokens/spans + covering `seg-*.bin` + `ck-<pos>.bin` and streams
    /// each validated piece to `sink`. Deletes corrupt entries automatically.
    pub fn restore(
        &self,
        entry: u64,
        pos: u64,
        prompt: &[u32],
        spans: &[Qwen4ImageSpan],
        sink: impl FnMut(Qwen4RestorePart<'_>) -> Result<(), String>,
    ) -> Qwen4Restored {
        self.restore_with_opts(entry, pos, prompt, spans, false, sink)
    }

    /// Same as [`Self::restore`], optionally skipping `seg-*.bin` disk reads when `skip_kv` is
    /// `true` (used when the target slot already holds identical QSA KV `[0..pos)` in GPU VRAM).
    pub fn restore_with_opts(
        &self,
        entry: u64,
        pos: u64,
        prompt: &[u32],
        spans: &[Qwen4ImageSpan],
        skip_kv: bool,
        mut sink: impl FnMut(Qwen4RestorePart<'_>) -> Result<(), String>,
    ) -> Qwen4Restored {
        if self.disabled() {
            return Qwen4Restored::Failed;
        }
        let (meta, entry_spans) = {
            let mut g = self.shared.lock();
            let Some(e) = g.entries.get(&entry) else {
                return Qwen4Restored::Failed;
            };
            let pair = (e.meta.clone(), e.spans.clone());
            g.pinned = Some(entry);
            pair
        };
        let mut refused = false;
        let mut checked = |p: Qwen4RestorePart<'_>| {
            let r = sink(p);
            refused |= r.is_err();
            r
        };
        let r = self.restore_pinned(
            entry,
            &meta,
            &entry_spans,
            pos,
            prompt,
            spans,
            skip_kv,
            &mut checked,
        );
        {
            let mut g = self.shared.lock();
            g.pinned = None;
            if r == Qwen4Restored::Failed && refused {
                g.refused.insert(entry);
            }
        }
        match r {
            Qwen4Restored::Ok => {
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
            Qwen4Restored::Damaged => self.delete_corrupt(entry),
            Qwen4Restored::Failed => {}
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_pinned(
        &self,
        entry: u64,
        meta: &Qwen4DiskMeta,
        entry_spans: &[Qwen4ImageSpan],
        pos: u64,
        prompt: &[u32],
        spans: &[Qwen4ImageSpan],
        skip_kv: bool,
        sink: &mut impl FnMut(Qwen4RestorePart<'_>) -> Result<(), String>,
    ) -> Qwen4Restored {
        let Ok(pos_u32) = u32::try_from(pos) else {
            return Qwen4Restored::Failed;
        };
        let dir = self.root.join(entry_name(entry));
        if !meta.usable_checkpoints().contains(&pos) || prompt.len() as u64 <= pos {
            return Qwen4Restored::Failed;
        }
        let Some(tokens_bytes) = meta.file(TOKENS_FILE).and_then(|f| read_checked(&dir, f)) else {
            return Qwen4Restored::Damaged;
        };
        if tokens_bytes.len() as u64 != meta.tokens * 4 {
            return Qwen4Restored::Damaged;
        }
        let entry_ids = ids_of(&tokens_bytes);
        if (common_prefix_with_spans(&entry_ids, entry_spans, prompt, spans) as u64) < pos {
            return Qwen4Restored::Failed;
        }
        if !skip_kv {
            let grid = meta.seg_grid;
            for k in 0..pos.div_ceil(grid) {
                let start = k * grid;
                let Some(&[_, end]) = meta.segments.iter().find(|s| s[0] == start) else {
                    return Qwen4Restored::Damaged;
                };
                let name = FileKind::Seg { start, end }.name();
                let Some(bytes) = meta.file(&name).and_then(|f| read_checked(&dir, f)) else {
                    return Qwen4Restored::Damaged;
                };
                if sink(Qwen4RestorePart::Seg {
                    start,
                    end,
                    upto: pos,
                    bytes: &bytes,
                })
                .is_err()
                {
                    return Qwen4Restored::Failed;
                }
            }
        }
        let ck_name = FileKind::Ck { pos }.name();
        let Some(ck_bytes) = meta.file(&ck_name).and_then(|f| read_checked(&dir, f)) else {
            return Qwen4Restored::Damaged;
        };
        let Some((recurrent_bytes, drafter_bytes)) = decode_qwen4_ckpt_file(&ck_bytes, pos_u32)
        else {
            return Qwen4Restored::Damaged;
        };
        match sink(Qwen4RestorePart::Ck {
            pos: pos_u32,
            recurrent_bytes,
            drafter_bytes,
        }) {
            Ok(()) => Qwen4Restored::Ok,
            Err(_) => Qwen4Restored::Failed,
        }
    }

    fn staging_dir(&self, slot: usize) -> PathBuf {
        self.root.join(format!(".staging-s{slot}"))
    }

    /// Writes a single encoded `Q4CF` checkpoint (`ck-<pos>.bin`) directly to disk under
    /// `<root>/.staging-s<slot>/`, holding `0 B` of checkpoint payload in host RAM.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_slot_ckpt(
        &mut self,
        slot: usize,
        pos: u32,
        kv_dtype: Qwen4KvDtype,
        tokens: &[u32],
        spans: &[Qwen4ImageSpan],
        from_prefill: bool,
        encoded_ckpt: &[u8],
    ) {
        if self.disabled() || pos == 0 || tokens.len() < pos as usize {
            return;
        }
        let prefix_hash = prefix_digest(kv_dtype, &tokens[..pos as usize], spans);
        if let Some(existing) = self.staged.get_mut(&(slot, pos))
            && existing.prefix_hash == prefix_hash
        {
            existing.from_prefill |= from_prefill;
            return;
        }
        let dir = self.staging_dir(slot);
        if make_dir_0700(&dir).is_err() {
            return;
        }
        let name = FileKind::Ck {
            pos: u64::from(pos),
        }
        .name();
        if write_staged_atomic(&dir, &name, encoded_ckpt).is_err() {
            return;
        }
        self.staged.insert(
            (slot, pos),
            StagedSlotCkpt {
                prefix_hash,
                from_prefill,
                len: encoded_ckpt.len() as u64,
                crc: crc(encoded_ckpt),
            },
        );
    }

    /// Longest disk-staged checkpoint for `slot` whose prefix matches `(prompt, spans)` strictly
    /// `< prompt.len()` and `<= committed_tokens.len()`, enabling same-slot KV reuse + disk
    /// recurrent rewind with `0 B` host-RAM pool.
    #[allow(clippy::too_many_arguments)]
    pub fn best_staged_match(
        &self,
        slot: usize,
        kv_dtype: Qwen4KvDtype,
        committed_tokens: &[u32],
        committed_spans: &[Qwen4ImageSpan],
        prompt: &[u32],
        spans: &[Qwen4ImageSpan],
        max_ctx: u32,
        allow_decode: bool,
    ) -> Option<u32> {
        if self.disabled() || prompt.len() <= 1 {
            return None;
        }
        let common = common_prefix_with_spans(committed_tokens, committed_spans, prompt, spans);
        let max_pos = common
            .min(prompt.len().saturating_sub(1))
            .min(max_ctx as usize);
        if max_pos == 0 {
            return None;
        }
        let max_u32 = u32::try_from(max_pos).unwrap_or(u32::MAX);
        let mut best: Option<u32> = None;
        for (&(s, pos), meta) in self.staged.range((slot, 1)..=(slot, max_u32)) {
            if s != slot || pos > max_u32 || (!allow_decode && !meta.from_prefill) {
                continue;
            }
            if pos_splits_span(u64::from(pos), spans) {
                continue;
            }
            if prefix_digest(kv_dtype, &prompt[..pos as usize], spans) == meta.prefix_hash {
                best = Some(best.map_or(pos, |b| b.max(pos)));
            }
        }
        best
    }

    /// Reads and CRC-32C verifies a disk-staged `Q4CF` checkpoint file for `(slot, pos)`.
    pub fn read_staged_raw(&self, slot: usize, pos: u32) -> Option<Vec<u8>> {
        let meta = self.staged.get(&(slot, pos))?;
        let name = FileKind::Ck {
            pos: u64::from(pos),
        }
        .name();
        let bytes = fs::read(self.staging_dir(slot).join(name)).ok()?;
        (bytes.len() as u64 == meta.len && crc(&bytes) == meta.crc).then_some(bytes)
    }

    /// All disk-staged checkpoint positions `<= limit` for `slot` whose prefix matches
    /// `(tokens, spans)`.
    pub fn staged_positions_matching(
        &self,
        slot: usize,
        kv_dtype: Qwen4KvDtype,
        tokens: &[u32],
        spans: &[Qwen4ImageSpan],
        limit: u32,
        allow_decode: bool,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        let bound = limit.min(u32::try_from(tokens.len()).unwrap_or(u32::MAX));
        if bound == 0 {
            return out;
        }
        for (&(s, pos), meta) in self.staged.range((slot, 1)..=(slot, bound)) {
            if s != slot || pos > bound || (!allow_decode && !meta.from_prefill) {
                continue;
            }
            if pos_splits_span(u64::from(pos), spans) {
                continue;
            }
            if prefix_digest(kv_dtype, &tokens[..pos as usize], spans) == meta.prefix_hash {
                out.push(pos);
            }
        }
        out
    }

    /// Removes disk-staged checkpoints strictly above `max_pos` for `slot` (called on rewind).
    pub fn prune_staged_above(&mut self, slot: usize, max_pos: u32) {
        let drop_pos: Vec<u32> = self
            .staged
            .keys()
            .filter_map(|&(s, p)| (s == slot && p > max_pos).then_some(p))
            .collect();
        let dir = self.staging_dir(slot);
        for p in drop_pos {
            self.staged.remove(&(slot, p));
            let name = FileKind::Ck { pos: u64::from(p) }.name();
            let _ = fs::remove_file(dir.join(name));
        }
    }

    /// Removes all disk-staged checkpoints for `slot` and deletes `<root>/.staging-s<slot>`.
    pub fn clear_staged(&mut self, slot: usize) {
        self.staged.retain(|&(s, _), _| s != slot);
        let _ = fs::remove_dir_all(self.staging_dir(slot));
    }

    /// Removes all per-slot disk staging directories.
    pub fn clear_all_staged(&mut self) {
        let slots: BTreeSet<usize> = self.staged.keys().map(|&(s, _)| s).collect();
        self.staged.clear();
        for s in slots {
            let _ = fs::remove_dir_all(self.staging_dir(s));
        }
    }

    /// Plans non-blocking idle staging for `slot`: `tokens.u32`, then covering `seg-*.bin` before
    /// each checkpoint `ck-<pos>.bin`. Replaces any prior queued job for `slot`.
    pub fn plan_stage(
        &mut self,
        slot: usize,
        tokens: &[u32],
        spans: &[Qwen4ImageSpan],
        checkpoints: &[u64],
    ) {
        self.drop_stage(slot);
        if self.disabled() || tokens.len() < self.min_tokens as usize {
            return;
        }
        let mut cks: Vec<u64> = checkpoints
            .iter()
            .copied()
            .filter(|&c| c > 0 && c <= tokens.len() as u64 && !pos_splits_span(c, spans))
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
        let kept_spans = spans_upto(spans, tokens.len() as u64);
        self.next_id = self.next_id.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.jobs.push_back(StageJob {
            slot,
            entry: self.next_id,
            tokens: tokens.to_vec(),
            spans: kept_spans,
            checkpoints: cks,
            todo,
            started: false,
        });
    }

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

    fn already_listed(&self, job: &StageJob) -> bool {
        struct ListedCand {
            id: u64,
            cks: Vec<u64>,
            spans: Vec<Qwen4ImageSpan>,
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

    pub fn front_tokens_and_spans(&self) -> Option<(&[u32], &[Qwen4ImageSpan])> {
        self.jobs
            .front()
            .map(|j| (j.tokens.as_slice(), j.spans.as_slice()))
    }

    pub fn tokens_bytes(&self) -> Vec<u8> {
        self.jobs
            .front()
            .map(|j| j.tokens.iter().flat_map(|t| t.to_le_bytes()).collect())
            .unwrap_or_default()
    }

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
}

impl Drop for Qwen4DiskTier {
    fn drop(&mut self) {
        self.jobs.clear();
        self.tx = None;
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
        self.clear_all_staged();
    }
}

fn scan(root: &Path, fingerprint: &str, counters: &Counters) -> BTreeMap<u64, DiskEntry> {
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
            if name.starts_with(".staging-s") {
                let _ = fs::remove_dir_all(&path);
            } else {
                let _ = fs::remove_file(&path);
            }
            continue;
        };
        let entry = (|| {
            let (meta, spans) =
                Qwen4DiskMeta::parse(&fs::read(path.join(META_FILE)).ok()?, fingerprint)?;
            for f in &meta.files {
                if fs::metadata(path.join(&f.name)).ok()?.len() != f.len {
                    return None;
                }
            }
            let tokens = fs::read(path.join(TOKENS_FILE)).ok()?;
            if tokens.len() as u64 != meta.tokens * 4 {
                return None;
            }
            let head = ids_of(&tokens[..tokens.len().min(HEAD * 4)]);
            Some(DiskEntry { meta, spans, head })
        })();
        match entry {
            Some(e) => {
                if let Ok(files) = fs::read_dir(&path) {
                    for f in files.flatten() {
                        let n = f.file_name().to_string_lossy().into_owned();
                        if n != META_FILE && e.meta.file(&n).is_none() {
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
    entry: DiskEntry,
    tokens: Vec<u32>,
}

struct Writer {
    root: PathBuf,
    budget: u64,
    seg_grid: u64,
    min_free: u64,
    max_entries: usize,
    clock: NowNanos,
    parts: Qwen4FingerprintParts,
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
                "hivengine: qwen4 prefix disk tier disabled until restart: {what} failed under {} ({})",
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
                    && let Err(e) = write_atomic(
                        &self.root.join(entry_name(entry)),
                        META_FILE,
                        &meta.to_bytes(),
                    )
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
        new: Option<(u64, Vec<Qwen4ImageSpan>)>,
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
            let disk_spans: Vec<Qwen4DiskImageSpan> =
                spans.iter().map(Qwen4DiskImageSpan::from_span).collect();
            let meta = Qwen4DiskMeta {
                schema: DISK_SCHEMA,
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
                    entry: DiskEntry {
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
        m.files.push(Qwen4FileMeta {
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
        if let Err(e) = write_atomic(&dir, META_FILE, &p.entry.meta.to_bytes()) {
            self.fail("a manifest write", &e);
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let others: Vec<(u64, Qwen4DiskMeta, Vec<Qwen4ImageSpan>)> = {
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
                .file(TOKENS_FILE)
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

    fn fake_seg(
        kv: Qwen4KvDtype,
        tokens: &[u32],
        start: u32,
        end: u32,
        size: usize,
    ) -> Arc<KvSegEntry> {
        let key = KvSegKey {
            prefix_hash_at_end: prefix_digest(kv, &tokens[..end as usize], &[]),
            start,
            end,
        };
        Arc::new(KvSegEntry {
            key,
            start,
            end,
            bytes: vec![0xAB; size],
        })
    }

    #[test]
    fn ram_pool_shares_kv_segments_and_evicts_non_pinned_before_pinned() {
        let kv = Qwen4KvDtype::Q8;
        let tokens: Vec<u32> = (0..64).collect();
        let seg0 = fake_seg(kv, &tokens, 0, 16, 100);
        let seg1 = fake_seg(kv, &tokens, 16, 32, 100);
        let seg2 = fake_seg(kv, &tokens, 32, 48, 100);

        // Budget fits id1 (114 own) + id3 (242 own) + 3 shared segs (300) = 656 <= 680,
        // while id1 + id2 + id3 = 834 > 680 forces evicting non-pinned id2 first.
        let mut pool = Qwen4RamPool::new(680, 8, 16);

        // 1. Insert pinned anchor at pos=16 (own: 50 + 64 = 114, seg: 100 -> total 214).
        let (id1, created1) = pool.insert(NewRamCheckpoint {
            pos: 16,
            rope_pos: 16,
            tokens: tokens[..16].to_vec(),
            spans: vec![],
            prefix_hash: prefix_digest(kv, &tokens[..16], &[]),
            recurrent_bytes: vec![1; 50],
            drafter_ring_bytes: None,
            kv_segments: vec![Arc::clone(&seg0)],
            from_prefill: true,
            pinned_anchor: true,
        });
        assert!(id1.is_some() && created1);
        assert_eq!(pool.total_bytes(), 214);
        assert_eq!(pool.live_segment_count(), 1);

        // 2. Insert non-pinned at pos=32 sharing seg0 + adding seg1 (own: 50 + 128 = 178, new seg: 100 -> total 492).
        let (id2, _) = pool.insert(NewRamCheckpoint {
            pos: 32,
            rope_pos: 32,
            tokens: tokens[..32].to_vec(),
            spans: vec![],
            prefix_hash: prefix_digest(kv, &tokens[..32], &[]),
            recurrent_bytes: vec![2; 50],
            drafter_ring_bytes: None,
            kv_segments: vec![Arc::clone(&seg0), Arc::clone(&seg1)],
            from_prefill: true,
            pinned_anchor: false,
        });
        assert!(id2.is_some());
        assert_eq!(pool.total_bytes(), 492);
        assert_eq!(pool.live_segment_count(), 2);

        // 3. Insert non-pinned at pos=48 sharing seg0+seg1 + adding seg2 -> exceeds 560, must evict id2 (not pinned id1!).
        let (id3, _) = pool.insert(NewRamCheckpoint {
            pos: 48,
            rope_pos: 48,
            tokens: tokens[..48].to_vec(),
            spans: vec![],
            prefix_hash: prefix_digest(kv, &tokens[..48], &[]),
            recurrent_bytes: vec![3; 50],
            drafter_ring_bytes: None,
            kv_segments: vec![Arc::clone(&seg0), Arc::clone(&seg1), Arc::clone(&seg2)],
            from_prefill: true,
            pinned_anchor: false,
        });
        assert!(id3.is_some());
        assert!(
            pool.get(id1.unwrap()).is_some(),
            "pinned anchor survives eviction"
        );
        assert!(
            pool.get(id2.unwrap()).is_none(),
            "older non-pinned evicted first"
        );
        assert!(pool.get(id3.unwrap()).is_some());
        assert!(pool.total_bytes() <= 680);
        assert_eq!(pool.total_bytes(), 656);
        assert_eq!(pool.evictions(), 1);

        // Lookup strictly < prompt.len().
        let m = pool.best_match(&tokens[..49], &[], 128, true);
        assert_eq!(m, Some((id3.unwrap(), 48)));
        let m_exact = pool.best_match(&tokens[..48], &[], 128, true);
        assert_eq!(m_exact, Some((id1.unwrap(), 16)));
    }

    #[test]
    fn image_span_matching_enforces_hash_and_never_splits_span() {
        let a = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let b = vec![1, 2, 3, 4, 5, 6, 7, 9];
        let sp_a = vec![Qwen4ImageSpan {
            first: 2,
            len: 3,
            hash: Some([0x11; 32]),
        }];
        let sp_same = sp_a.clone();
        let sp_diff = vec![Qwen4ImageSpan {
            first: 2,
            len: 3,
            hash: Some([0x22; 32]),
        }];
        assert_eq!(common_prefix_with_spans(&a, &sp_a, &b, &sp_same), 7);
        assert_eq!(common_prefix_with_spans(&a, &sp_a, &b, &sp_diff), 2);
        assert!(!pos_splits_span(2, &sp_a));
        assert!(pos_splits_span(3, &sp_a));
        assert!(pos_splits_span(4, &sp_a));
        assert!(!pos_splits_span(5, &sp_a));
    }
}
